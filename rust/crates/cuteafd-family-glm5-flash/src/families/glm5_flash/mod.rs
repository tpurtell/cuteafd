//! GLM 5.3 Flash (glm5_next) on the generic engine: weights, the coordinator
//! programs' layer chain, and the golden comparison command.
mod graph_sites;
pub mod bms;
pub mod dspark;
#[cfg(test)]
mod draft_push_tests;
pub mod engine;
pub mod fitq2;
use cuteafd_loader_glm5_flash::families::glm5_flash::core_admission::check_decode;
pub use crate::shared::fp8_quant as fp8;
pub mod prefix;
pub mod serve;
pub mod media;
mod speculate;
mod expert_rows;
mod unit_check;
mod packed_check;
pub mod packing;
mod header;
pub mod head;
mod precision;
pub mod weights;
use cuteafd_loader_glm5_flash::families::glm5_flash::weight_layout;

pub fn normalize_head(args: &mut EngineArgs, native_head: bool) {
    if native_head && args.head_format != head::GlmfHeadFormat::Bf16 {
        tracing::warn!(requested = args.head_format.setting(), "--fp8-head does not apply to the metadata-selected native head");
    }
    args.head_format = args.head_format.resolve(native_head, 1 + usize::from(args.split_device.is_some()));
}

pub(super) fn publish_resolved(args: &EngineArgs) {
    for (name, value) in resolved_settings(args) { cuteafd_bench::context::set_resolved(name, &value); }
}

pub fn resolved_settings(args: &EngineArgs) -> Vec<(&'static str, String)> {
    vec![("kda-output-shard", args.kda_output_shard.to_string()),
        ("kda-prefill-expanded", args.kda_prefill_expanded.to_string()),
        ("kda-fp32-partials", args.kda_fp32_partials.to_string()),
        ("fp8-head", args.head_format.setting().into()),
        ("kda-fp8", match args.kda_fp8 { fp8::KdaFp8::Off => "off", fp8::KdaFp8::Channel => "channel", fp8::KdaFp8::Row128 => "row128" }.into()),
        ("kda-nvfp4-gate", args.kda_nvfp4_gate.clone().unwrap_or_else(|| "off".into())),
        ("fp8-prefill", args.fp8_prefill.to_string())]
}

/// Whether this launch's coordinator operands can join a push group: every
/// representation the push path records (BF16 operands, GPU FP8 copies,
/// native E4M3 blocks, token-row output shards). The NVFP4 numerics gate
/// (a measurement mode) loads through the mount.
fn dense_pushable(args: &EngineArgs) -> bool {
    args.kda_nvfp4_gate.is_none()
}

/// A BMS launch (#419 stage 1) decodes graphless and prefills one unit at a time: an unset
/// `--prefill-waves` resolves to 1 and decode graphs are switched off (no graph memory is
/// admitted for them). An explicit wider wave count, `--decode-graph-buckets on` or wide decode
/// stays as given, and the launch gate refuses it naming the setting.
fn resolve_bms(args: &mut EngineArgs) {
    if args.mla_kv_cache.is_bms() {
        if args.prefill_waves == 0 { args.prefill_waves = 1; }
        if args.decode_graphs {
            tracing::info!(record = %args.mla_kv_cache, "BMS latent pages decode without CUDA graphs");
            args.decode_graphs = false;
        }
    }
    cuteafd_bench::context::set_resolved("decode-graphs", if args.decode_graphs { "true" } else { "false" });
}

/// The launch facts the BMS engine's stage-1 gate reads ([`crate::shared::bms_mla::bms::Setup`]).
fn bms_setup(args: &EngineArgs) -> crate::shared::bms_mla::bms::Setup {
    crate::shared::bms_mla::bms::Setup { gpus: 1 + usize::from(args.split_device.is_some()), decode_graphs: args.decode_graphs,
        graph_buckets_on: args.decode_graph_buckets == crate::shared::decode_graph::DecodeGraphBuckets::On,
        prefill_waves: args.prefill_waves, drafter: args.draft.is_some() }
}

/// What GLM Flash's stage-1 BMS engine does not serve beyond [`crate::shared::bms_mla::bms::Setup`]: wide
/// decode (no `_m128` BMS writer or reader).
fn bms_flash_gap(args: &EngineArgs) -> Option<&'static str> {
    if args.resolved_decode_rows() > engine::DECODE_ROWS {
        Some("its BMS engine decodes at most 64 rows a step (no 128-row BMS writer): set DECODE_ROWS to 64 or auto")
    } else {
        None
    }
}

pub fn resolve_prefill(args: &mut EngineArgs, complete: bool) -> Result<()> {
    use cuteafd_loader_placement::serving_capacity::prefill_waves::{prefill_shape, PrefillOverrides};
    resolve_bms(args);
    let ranks = args.peers.as_deref().map_or(0, |peers| peers.split(',').count());
    cuteafd_loader_placement::placement::attention::parse(&args.attention_placement)
        .map_err(anyhow::Error::msg)?;
    let expert_world = if complete { ranks } else { 0 };
    let shape = prefill_shape(expert_world, cuteafd_loader_glm5_flash::plan::families::glm5_flash::flash_prefill_limits(expert_world), PrefillOverrides {
        unit_rows: (args.prefill_rows > 0).then_some(args.prefill_rows as u64),
        waves: (args.prefill_waves > 0).then_some(args.prefill_waves as u64),
        span_rows: (args.prefill_span_rows > 0).then_some(args.prefill_span_rows as u64),
        reserve_rows: None,
    })?;
    args.prefill_rows = usize::try_from(shape.unit_rows)?;
    args.prefill_waves = usize::try_from(shape.waves)?;
    args.prefill_span_rows = usize::try_from(shape.span_rows)?;
    cuteafd_bench::context::ResolvedSettings::prefill(shape).publish();
    Ok(())
}

use anyhow::{ensure, Context, Result};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::formats::fp8_experts::Fp8ExpertTensors;
use cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use std::path::PathBuf;
use std::time::Instant;

/// What every GLM 5.3 Flash command needs to stand up the engine.
#[derive(Debug, Clone, clap::Args)]
pub struct EngineArgs {
    #[command(flatten)]
    pub attention: crate::cli::CoreViewArgs,
    /// Bounded rank-local decode/verify graph replay; off runs decode eagerly and charges no reserve.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Zero-waste `*d_live_rows` decode/verify graph buckets (`auto` default, `on`, `off`):
    /// bucket ladder `[1, 4, 8, 16, 32, 48, 64]` (plus `[96, 128]` for wide decode).
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    /// Packed prefill arithmetic policy. Unset: unrestricted serving, exact --packed-check.
    #[arg(long, value_enum)]
    pub prefill_packing: Option<crate::shared::prefill_packing::PackingMode>,
    /// `DRAFT_KV_CACHE`: shared GQA drafter-ring storage (independent of weight precision).
    #[arg(long, default_value = "fp8", value_parser = cuteafd_core::GqaPlaneKvLayout::parse_float_draft)]
    pub draft_kv_cache: cuteafd_core::GqaPlaneKvLayout,
    /// `MLA_KV_CACHE`: the target's latent KV records, `i4m` included ([`select_launch`] refuses
    /// it while its programs are not exported).
    #[arg(long, default_value = "fp8", value_parser = cuteafd_core::MlaKvLayout::parse_with_bms)]
    pub mla_kv_cache: cuteafd_core::MlaKvLayout,
    /// Checkpoint snapshot (coordinator weights, config, tokenizer).
    #[arg(long)]
    pub snapshot: PathBuf,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")]
    pub native_lib: PathBuf,
    #[arg(long, default_value = "/opt/cuteafd/share/PROGRAMS.json")]
    pub manifest: PathBuf,
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Second GPU of a two-GPU head split: each GPU runs half the KDA and MLA heads (its
    /// KDA state) and half the dense and shared-expert intermediate; mHC, the MLA latent
    /// records and the DSA indexer are replicated; the partial sums meet over peer memory.
    /// Router replicas and admitted routed expert TP2 halves run on both GPUs;
    /// LM head and drafter stay on --device.
    #[arg(long)]
    pub split_device: Option<i32>,
    /// MLA attention over the two GPUs of a head split: auto (context where this build carries its
    /// programs), context (records and pool keys by 256-token unit on one GPU each, a q /
    /// candidate / partial exchange per MLA layer, the compact index cache), or heads (replicated
    /// latent and token keys, head-split attention), or explicit layers (complete MLA operands
    /// and caches on alternating owners, split FFNs). KDA layers are always head-split.
    #[arg(long, env = "CUTEAFD_ATTENTION_PLACEMENT", default_value = "auto")]
    pub attention_placement: String,
    /// Run only the first N layers (layers 0-2 are the dense ones).
    #[arg(long)]
    pub layers: Option<usize>,
    /// Served context: auto fits the admitted pool; a positive count pins it.
    #[arg(long = "max-context-tokens", default_value = "auto", value_parser = crate::shared::context::parse_tokens::<usize>)]
    pub max_context: usize,
    /// Tokens the MLA record pools hold across sequences.
    #[arg(long, default_value_t = 32_768)]
    pub pool_tokens: usize,
    /// Sequences with KDA state (136 MiB each; 68 MiB with --kda-state bf16).
    #[arg(long, default_value_t = 8)]
    pub slots: usize,
    /// The prefix mark arena the command allocates on every GPU (serve: its prefix cache;
    /// golden: the --resume-at check), counted on the layout the engine serves and reserved
    /// before an automatic pool is sized, by the planned admission and by the measured one alike.
    #[arg(skip)]
    pub mark_arena: prefix::ArenaMarks,
    /// Bytes of the drafter's rings in every prefix mark, on each GPU ([`Self::kept_ring_bytes`]).
    #[arg(skip)]
    pub prefix_rings: [u64; 2],
    /// Where prefix-cache snapshots keep their KDA state marks: `arena`, a device arena of
    /// 2C + 2 marks (147.6 MB each with FP32 state) beside the KV pool, or `pool`, units of
    /// the KV pool itself (49 per mark), taken at capture and evicted (to the host tier when
    /// it is on) like any snapshot's rows, with unit 0 reserved.
    #[arg(long, value_enum, env = "CUTEAFD_GLMF_PREFIX_MARKS", default_value = "arena")]
    pub prefix_marks: prefix::PrefixMarks,
    /// The DSA index cache: `keys` keeps every token's BF16 key | gate row beside its latent
    /// record (11,804 B per token over the 11 MLA layers); `compact` keeps only the pooled keys
    /// and each sequence's open pool (at most three rows), 6,172 B per token, with the same
    /// pooled keys bit for bit. A two-GPU head split keeps `keys`.
    #[arg(long, value_enum, env = "CUTEAFD_GLMF_INDEX_CACHE", default_value = "keys")]
    pub index_cache: engine::IndexCache,
    /// Rows per unit; 0 selects the shared topology policy (at most 4096).
    #[arg(long, default_value_t = 0)]
    pub prefill_rows: usize,
    /// Global decode/verify row budget (`DECODE_ROWS`): `auto` (64), or 1..=128 on one or two GPUs
    /// (steps above 64 rows run the wide `_m128` programs; steps up to 64 keep `_m64`).
    #[arg(long, default_value = "auto")]
    pub decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    /// Numerical decode/verify reduction rows, independent of execution capacity.
    #[arg(long, env = "CUTEAFD_ATTENTION_PLAN_ROWS")]
    pub attention_plan_rows: Option<usize>,
    /// Maximum live prefill units on one Spark transport (1 to 4).
    /// Units retain their own operands and share attention temporaries; long
    /// spans reuse slots continuously. --prefill-rows bounds each unit's rows.
    #[arg(long = "prefill-waves", default_value_t = 0,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(0..=engine::MAX_PREFILL_WAVES as u64))]
    pub prefill_waves: usize,
    /// Shared prefill span; 0 resolves to waves times per-unit rows.
    #[arg(long, default_value_t = 0)]
    pub prefill_span_rows: usize,
    /// Where the KDA speculative replay records live: `own`, their own allocation (321 MB with 64
    /// decode rows), or `shared`, the prefill lanes' scratch, which no decode step reads (782 MB with
    /// the 4,096-row KDA prefill programs). A record lives only from a speculative verify to its
    /// commit, with no prefill in between; a commit that would read records a prefill overwrote
    /// fails. Supported on one GPU with Spark experts, with either an automatic or an explicit
    /// pool; the step workspaces precede the KV pool.
    #[arg(long, value_enum, env = "CUTEAFD_GLMF_REPLAY_RECORDS", default_value = "own")]
    pub replay_records: engine::ReplayRecords,
    /// Spark ranks in TP order (HOST:PORT,...) serving the fp8 expert family.
    #[arg(long)]
    pub peers: Option<String>,
    /// Run the routed experts on this GPU: EXL3 checkpoints through the
    /// coordinator `exl3-glmf-k<tiers>/rtx-tp1` package, FP8 ones through the
    /// TP1 `fp8-glmf` package. `--experts-snapshot` names another checkpoint
    /// for the experts (the official FP8 one with EXL3 coordinator weights).
    #[arg(long)]
    pub local_experts: bool,
    /// Routed layer onboarding: auto (pool first), all (every routed-expert
    /// layer of the target model), or an exact N.
    #[arg(long, env = "RTX_EXPERT_LAYERS", value_parser = parse_onboard)]
    pub rtx_expert_layers: Option<cuteafd_loader_placement::placement::OnboardSetting>,
    /// Partial-layer expert cache swap boundary (`#1520` Step 2b/Step 3/Step 4): `off` (default, v10
    /// whole-layer placement), `static` (balanced static partial startup fill across remote layers
    /// overlapped with masked Spark decode waves; prefill remains unmasked on Sparks), or `on`
    /// (GLM-5.3-Flash FITQ 2.0 1×RTX + Sparks step-boundary online expert swapping over `#1518`
    /// pull with Option C3 pinned-map speculative drafting). Unknown values fail closed.
    #[arg(long, env = "EXPERT_SWAP_BOUNDARY", default_value = "off", value_parser = parse_expert_swap_boundary)]
    pub expert_swap_boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    /// Diagnostic test-only JSON map (`{"<layer_id>": [<expert_id>, ...]}`) supplying an independent
    /// per-layer expert preference permutation for `EXPERT_SWAP_BOUNDARY=static` upper-bound measurement.
    #[arg(long, hide = true, env = "CUTEAFD_EXPERT_STATIC_RANKING_JSON")]
    pub expert_static_ranking_json: Option<PathBuf>,
    /// Where `EXPERT_SWAP_BOUNDARY=on` saves the experts' decode use; from the server's `--usage-dir`.
    #[arg(skip)]
    pub saved_use: Option<cuteafd_loader_placement::placement::saved_use::SavedUseDir>,
    /// Diagnostic test-only byte cap on the `EXPERT_SWAP_BOUNDARY=static` partial expert cache arena
    /// (for exact card-budget-matched A/B comparisons).
    #[arg(long, hide = true, env = "CUTEAFD_EXPERT_STATIC_BUDGET_BYTES")]
    pub expert_static_budget_bytes: Option<u64>,
    #[arg(long)]
    pub experts_snapshot: Option<PathBuf>,
    /// TP1 FP8 package directory (default `<libdir>/fp8/fp8-glmf/tp1`).
    #[arg(long)]
    pub fp8_package: Option<PathBuf>,
    /// Diagnostic paging: keep only N local expert layers resident. By default
    /// all routed experts stay on the GPU; checkpoints that do not fit need Sparks.
    #[arg(long, requires = "local_experts")]
    pub expert_window: Option<usize>,
    /// GPU memory (GiB) kept free of local experts for step workspaces and
    /// prefix-cache state marks. Attention and recurrent pools are already allocated.
    #[arg(long, default_value_t = 12)]
    pub expert_reserve_gib: usize,
    /// KDA in/out projections: the checkpoint's BF16 (off), or E4M3 quantized
    /// per row x 128-K block (row128) or per row (channel) at load, then the
    /// only resident copy: decode rows up to 16 on the FP8 GEMV, wider verify
    /// steps and prefill W8A16 (W8A8 with --fp8-prefill kda-in/kda-o).
    /// Default off (the checkpoint's BF16, one copy). row128 is faster (1 RTX + 2
    /// Sparks, with the FP8 head and drafter: C4 code 113.8 -> 131.8 tok/s) but costs
    /// 3.4 points top-1 (89.1% -> 85.7%) and doubles verify-vs-decode rounding
    /// (6-row replay check: KL 0.0056 -> 0.0121 nat), enough to flip greedy
    /// output under speculation; opt-in.
    #[arg(long, value_enum, default_value = "off")]
    pub kda_fp8: fp8::KdaFp8,
    /// KDA recurrent state storage: `f32` (default), or `bf16`: computed in FP32 and rounded to
    /// nearest even after every decode, verify and commit row (after the row's read-out, so a
    /// verify committed at k rows stores the bits of k serial steps) and where each chunked-prefill
    /// window stores it; `bf16-tile` rounds the chunked prefill after every 16-row tile instead.
    /// Half the state and prefix-mark bytes (34 layers: 136 -> 68 MiB per sequence). Runs the
    /// BF16 or single-copy FP8 KDA projections on one GPU (no --split-device).
    #[arg(long, value_enum, default_value = "f32")]
    pub kda_state: engine::KdaState,
    /// Keep FP8 KDA output partials in FP32 until the two-GPU sum.
    #[arg(long, env = "CUTEAFD_GLMF_KDA_FP32_PARTIALS", default_value_t = false)]
    pub kda_fp32_partials: bool,
    /// Split KDA output token rows after sharing BF16 heads; round each output once.
    #[arg(long, env = "CUTEAFD_GLMF_KDA_OUTPUT_SHARD", default_value_t = false, conflicts_with = "kda_fp32_partials")]
    pub kda_output_shard: bool,
    /// Expand W8A16 prefill weights once in existing scratch.
    #[arg(long, env = "CUTEAFD_GLMF_KDA_PREFILL_EXPANDED", default_value_t = false)]
    pub kda_prefill_expanded: bool,
    /// The one resident LM head target logits and the drafter share. `false` (also `bf16`,
    /// `off`): the checkpoint's BF16 head. `true` (a bare `--fp8-head`; also `fp8`,
    /// `on`): only an E4M3 copy (per row x 128-K scales, quantized at load); every logits call
    /// (target, verify, prefill, DFlash drafts) runs the FP8 head program in 16-row spans.
    /// `packed`: only the exact 12-bit copy of the BF16 values (`shared::packed_head`), packed
    /// and verified at load, then the BF16 released: target logits read it exactly on its
    /// tensor-core GEMV, the drafter through its coarse plane; one GPU (no --split-device).
    /// `auto` (default): checkpoint BF16 on every topology; native heads stay native.
    #[arg(long = "fp8-head", default_value = "auto", num_args = 0..=1, default_missing_value = "true",
        action = clap::ArgAction::Set)]
    pub head_format: head::GlmfHeadFormat,
    /// The target's logits through the BF16 head (the shared route, `crate::shared::target_head`):
    /// `tensor`, a BF16 tensor-core GEMM with FP32 accumulation at every row count, or `exact`
    /// (diagnostic), the pedantic FP32 cuBLAS GEMM on CUDA cores. Unset: CUTEAFD_TARGET_HEAD
    /// (tensor by default). Unset with the FP8 or packed head, that head's own GEMV runs (an
    /// explicit `exact` is inert); an explicit `tensor` with either is refused.
    #[arg(long, value_enum, env = "CUTEAFD_GLMF_TARGET_HEAD")]
    pub target_head: Option<head::TargetHead>,
    /// Numerics gate only: round the KDA projections through NVFP4 (group 16,
    /// E4M3 scales) at load and run them as BF16: `rtn` (amax/6) or `search`.
    #[arg(long, hide = true)]
    pub kda_nvfp4_gate: Option<String>,
    /// Most EXL3 expert layers resident at once (about 3 GiB each; the free
    /// memory decides first).
    #[arg(long, default_value_t = 64)]
    pub exl3_window: usize,
    /// Prefill activation precision over resident FP8 weights: auto, off or projection groups.
    #[arg(long, env = "CUTEAFD_FP8_PREFILL", default_value = "auto")]
    pub fp8_prefill: cuteafd_loader_plan::plan::fp8_prefill::Policy,
    /// Int8 prefill of a FITQ checkpoint's core and routed experts: `auto` (the default) runs it, `exact`
    /// prefills at 16 bits, and `int8` refuses every other checkpoint. Decode and verify stay exact.
    #[arg(long = "exl3-prefill", env = "CUTEAFD_EXL3_PREFILL", default_value = "auto")]
    pub fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    /// INT8 decode of FITQ 2.0 checkpoints on RTX: `auto` (default) decodes the dense core and the experts in
    /// INT8, and either at 16 bits if this launch can't run it or the build has none of its programs. `core:int8`,
    /// `rtx:int8` and `int8` (both) run or are refused.
    #[arg(long = "exl3-decode", env = "CUTEAFD_EXL3_DECODE", default_value = "auto")]
    pub fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request,
    /// Profiling only: MoE layers run the router, the expert wire rows and the
    /// shared expert; the routed experts contribute nothing.
    #[arg(long, hide = true)]
    pub skip_experts: bool,
    /// Drafter snapshot: a dSpark checkpoint
    /// (RedHatAI/GLM-5.3-Flash-speculator.dspark-preview) or DFlash2
    /// (incoai/GLM-5.3-Flash-DFlash2), told apart by its config; taps the mHC
    /// stream mean after its target layers and drafts on this GPU.
    #[arg(long)]
    pub draft: Option<PathBuf>,
    /// Maximum members of one draft batch, independent of context slots.
    #[arg(long, default_value_t = cuteafd_loader_plan::draft_representation::DEFAULT_DRAFT_SEQUENCES,
        value_parser = clap::builder::RangedU64ValueParser::<usize>::new().range(1..))]
    pub draft_sequences: usize,
    /// Context slots: one ring per sequence under serve-glmf (--max-sequences; the draft batch
    /// then takes at most that many), max(20, draft_sequences) for glmf-golden. The target head
    /// is shared.
    #[arg(long)]
    pub draft_context_slots: Option<usize>,
    /// Explicit calibration-free E4M3 quantization of own drafter GEMMs.
    /// Unset/true: E4M3 single copy (measured faster); false keeps checkpoint BF16.
    #[arg(long, action = clap::ArgAction::Set)]
    pub draft_fp8: Option<bool>,
    /// Split GQA drafter heads, KV and MLP over the target's peer GPUs (default with two GPUs and DFlash2).
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub tp2_dflash: bool,

    /// Diagnostic drafter head arithmetic for golden/replay and --draft-modes: `exact` uses
    /// the target's FP32 path; `tensor` uses the legacy tensor route past one draft block.
    /// Serving always uses the shared BF16 tensor head at every row count. The target's own
    /// arithmetic and the FP8 head (--fp8-head) remain unchanged.
    #[arg(long, value_enum, env = "CUTEAFD_GLMF_DRAFT_HEAD", default_value = "exact")]
    pub draft_head: crate::shared::speculation::dflash::DraftHead,
    /// The FP8 drafter's GEMMs (DFlash2 and dSpark): `w8a16` (default: BF16 activations, exact
    /// in f16, on the W8A16 GEMV in passes of 64 rows), `wide` (the same bits in passes of 128
    /// rows: one read of the weights at 16 sequences), or `w8a8`: one draft block (8 rows) as
    /// `w8a16`, more as E4M3 activations per row and 128-wide K block (amax / 448) on FP8 tensor
    /// cores, half the MMAs, in passes of 128 rows. Drafts only: the target verifies every
    /// proposal. The BF16 drafter (--draft-fp8 false) ignores it.
    #[arg(long, value_enum, env = "CUTEAFD_GLMF_DRAFT_LINEAR", default_value = "w8a16")]
    pub draft_linear: crate::shared::fp8_linear::Fp8Rows,
    /// Scale rule of the FP8 copies made from BF16 weights at load (KDA
    /// projections, LM head, drafter): amax / 448, the smallest power of two
    /// >= it (pow2), or per block whichever of the two leaves the smaller
    /// error (best). pow2: 84-86% of the KDA q/k/v/o weights have at most
    /// E4M3's 3 mantissa bits and quantize exactly (relative RMS 2.4e-2 ->
    /// 4.5e-4); the decode-path gate passed (NLL 1.1443 -> 1.1429, KL 0.0443
    /// -> 0.0386).
    #[arg(long, value_enum, default_value_t = crate::shared::fp8_linear::Fp8Scales::Pow2)]
    pub fp8_scales: crate::shared::fp8_linear::Fp8Scales,
    #[command(flatten)]
    pub l2: crate::shared::l2_prefetch::L2PrefetchArgs,
    #[command(flatten)]
    pub token_io: crate::shared::token_io::TokenIoArgs,
    /// Serving-only policy used to reserve the complete graph set before KV allocation.
    #[arg(skip)]
    pub serving_graph_policy: Option<(usize, bool)>,
    #[arg(skip)]
    pub serving_prefix: Option<crate::shared::prefix::PrefixArgs>,
    #[arg(skip)]
    pub serving_media_bytes: u64,
    #[arg(skip)]
    pub serving_encoder: Option<cuteafd_loader_plan::plan::encoder::EncoderPlacement>,
    #[arg(skip)]
    pub serving_spark_peers: Vec<String>,
}

/// The wide `_m128` programs a launch with `--decode-rows > 64` runs (none with `<= 64`): every decode
/// program its steps launch, at 128 rows, for its KDA state, KDA projections and index cache, and the
/// replay commit over 128-row records. Start-up names the first one the build lacks.
pub fn wide_decode_programs(args: &EngineArgs, cfg: &GlmNextConfig) -> Vec<String> {
    if args.resolved_decode_rows() <= engine::DECODE_ROWS {
        return Vec::new();
    }
    let cap = format!("m{}", engine::WIDE_DECODE_ROWS);
    let compact = args.index_cache == engine::IndexCache::Compact;
    let mut names: Vec<String> = ["mhc_post_pre".to_string(), "mla_producer".into(), "o".into(),
        "sparse_mla_decode".into(), "index_producer".into(), "index_topk_decode".into(),
        format!("ffn_i{}", cfg.moe_intermediate), format!("ffn_i{}", cfg.dense_intermediate)]
        .into_iter().map(|name| format!("glmf_{name}_{cap}")).collect();
    names.push(format!("glmf_{}", if args.kda_fp8 == fp8::KdaFp8::Off { args.kda_state.program(&cap) }
        else { args.kda_state.w8_program(&cap) }));
    if compact {
        names.push(format!("glmf_index_producer_c_{cap}"));
    }
    let commit = if compact { args.kda_state.compact_commit_program() } else { args.kda_state.commit_program() };
    names.push(format!("glmf_{commit}_{cap}"));
    if args.split_device.is_some() {
        for name in ["mla_producer".to_string(), "o".into(), "sparse_mla_decode".into(),
            format!("ffn_i{}", cfg.moe_intermediate / 2), format!("ffn_i{}", cfg.dense_intermediate / 2)] {
            names.push(format!("glmf2_{name}_{cap}"));
        }
        let kda_split = if args.kda_fp8 == fp8::KdaFp8::Off {
            args.kda_state.program(&cap)
        } else if args.kda_output_shard {
            format!("kda_w8_norm_{cap}")
        } else if args.kda_fp32_partials {
            format!("kda_w8_f32_{cap}")
        } else {
            args.kda_state.w8_program(&cap)
        };
        names.push(format!("glmf2_{kda_split}"));
        names.push(format!("glmf2_{commit}_{cap}"));
    }
    names
}

/// Finish every loader before releasing its reusable staging; priming must not retain it.
fn finish_loading<S, T>(library: &NativeLibrary, state: &mut S,
    load: impl FnOnce(&mut S) -> Result<()>, prime: impl FnOnce(&mut S) -> Result<T>) -> Result<T> {
    load(state)?;
    crate::shared::memory_report::release_load_staging(library)?;
    prime(state)
}

/// One startup owner, before TP2 diagnostics and the serving/golden body.
fn with_startup_graphs<T>(tp2: bool, serving: bool,
    attach: impl FnOnce() -> Result<()>, check_tp2: impl FnOnce() -> Result<()>,
    body: impl FnOnce() -> Result<T>) -> Result<T> {
    if serving || tp2 { attach()?; }
    if tp2 { check_tp2()?; }
    body()
}

#[cfg(test)]
mod draft_cli_tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct Parse {
        #[command(flatten)]
        engine: EngineArgs,
    }

    fn staging_boundary(spark: bool, draft: bool) -> Result<()> {
        use crate::shared::memory::DeviceAllocation;
        use cuteafd_ffi::{memory_ledger::{self, Space}, native_library_lifetime_fixture::Fixture};

        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        let tag = format!("flash-load-staging/{}", fixture.directory().display());
        let _owner = memory_ledger::owner(&tag);
        let staging_bytes = || memory_ledger::snapshot().by_owner(Space::Pinned, -1)
            .get(tag.as_str()).copied().unwrap_or(0);
        let mut target = DeviceAllocation::new(&library, 512, crate::shared::memory::TEST)?;
        library.copy_h2d(target.buffer, &[1; 64])?;
        assert_eq!(staging_bytes(), 64);
        assert_eq!(fixture.events()?, "DAH");

        // The real production boundary runs these allocation-only load/prime stand-ins.
        // This checks lifetime ordering, not Flash's numerical kernels or Spark transport.
        finish_loading(&library, &mut target, |target| {
            if spark {
                library.copy_h2d(target.buffer, &[2; 128])?;
                assert_eq!(staging_bytes(), 128);
            }
            if draft {
                library.copy_h2d(target.buffer, &[3; 256])?;
                assert_eq!(staging_bytes(), 256);
            }
            library.copy_h2d(target.buffer, &[4; 512])?;
            assert_eq!(staging_bytes(), 512);
            assert!(fixture.events()?.ends_with('H'), "last load must still own staging");
            Ok(())
        }, |_| {
            assert_eq!(staging_bytes(), 0, "first prime must not retain loader staging");
            assert!(fixture.events()?.ends_with("HF"), "release must follow the last upload");
            let prime = DeviceAllocation::new(&library, 16, crate::shared::memory::TEST)?;
            drop(prime);
            with_startup_graphs(false, true, || {
                assert_eq!(staging_bytes(), 0);
                let warm = DeviceAllocation::new(&library, 16, crate::shared::memory::TEST)?;
                drop(warm);
                Ok(())
            }, || unreachable!("no TP2 diagnostics in this fixture"), || {
                assert_eq!(staging_bytes(), 0, "Ready must not retain loader staging");
                Ok(())
            })
        })?;
        let events = fixture.events()?;
        let expected = format!("DAH{}{}FAHFDdDd", if spark { "FAH" } else { "" },
            if draft { "FAH" } else { "" });
        assert_eq!(events, expected, "actual DSO alloc/upload/free chronology");
        assert_eq!(events.matches('A').count(), events.matches('F').count());
        assert_eq!(library.release_sync_h2d_staging()?, 0);
        drop(target);
        assert!(memory_ledger::snapshot().rows.iter().all(|row|
            row.key.owner != Some(tag.as_str()) || row.allocations == 0));
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn local_load_staging_is_released_before_prime_and_ready() -> Result<()> {
        for draft in [false, true] { staging_boundary(false, draft)?; }
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn spark_then_drafter_staging_is_released_before_prime_and_ready() -> Result<()> {
        staging_boundary(true, true)
    }

    #[test]
    fn serving_attaches_graphs_once_before_tp2_checks_and_the_body() {
        use std::cell::{Cell, RefCell};

        for (name, tp2) in [("tp2-zero-spark", true), ("tp2-spark-suffix", true), ("spark-only", false)] {
            let attachments = Cell::new(0);
            let events = RefCell::new(Vec::new());
            // The production with_engine sequence: one cache attachment, then TP2 diagnostics, then the body.
            with_startup_graphs(tp2, true, || {
                attachments.set(attachments.get() + 1);
                events.borrow_mut().push("attach");
                Ok(())
            }, || {
                assert_eq!(attachments.get(), 1, "{name}");
                events.borrow_mut().push("tp2-check");
                Ok(())
            }, || {
                assert_eq!(attachments.get(), 1, "{name}: serving must not own a second attachment");
                events.borrow_mut().push("body");
                Ok(())
            }).unwrap();
            assert_eq!(attachments.get(), 1, "{name}");
            assert_eq!(*events.borrow(), if tp2 { vec!["attach", "tp2-check", "body"] }
                else { vec!["attach", "body"] });
        }
        // Eager golden-only runs have no serving policy or TP2 diagnostics.
        with_startup_graphs(false, false,
            || unreachable!("golden without TP2 does not attach graphs"),
            || unreachable!("no TP2 diagnostics"), || Ok(())).unwrap();
        let serve = include_str!("serve.rs");
        assert!(!serve.contains("engine.configure_graph_cache("), "serving must not own a second attachment");
    }

    #[test]
    fn resolved_flash_capacity_and_flags_are_runtime_facts() {
        let mut args = Parse::try_parse_from(["test", "--snapshot", "/s", "--native-lib", "/l"]).unwrap().engine;
        crate::commands::bench::assert_resolved_family_seam("glm5_flash",
            &["max-context-tokens", "pool-tokens", "rtx-expert-layers", "prefix-marks", "split-device", "attention-plan-rows",
              "exl3-decode", "exl3-prefill"], || {
                crate::commands::bench::fixture_prefix().resolve_entries(16);
                serve::resolve_serving_capacity(&mut args, 16);
                serve::resolve_decode_rows(&mut args, 16, None)?;
                normalize_head(&mut args, false);
                publish_resolved(&args);
                resolve_prefill(&mut args, true)?;
                served_index_cache(args.index_cache, false,
                    cuteafd_loader_placement::placement::AttentionPlacement::Heads);
                Ok(())
            }).unwrap();
        assert_eq!(args.slots, 16);
        assert_eq!(served_index_cache(engine::IndexCache::Keys, true,
            cuteafd_loader_placement::placement::AttentionPlacement::Context), engine::IndexCache::Compact);
    }

    #[test]
    fn index_cache_defaults_to_keys_and_takes_compact() {
        let parse_cache = |extra: &[&str]| Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib",
            "/native"].into_iter().chain(extra.iter().copied())).map(|p| p.engine.index_cache);
        assert_eq!(parse_cache(&[]).unwrap(), engine::IndexCache::Keys);
        assert_eq!(parse_cache(&["--index-cache", "compact"]).unwrap(), engine::IndexCache::Compact);
        assert_eq!(parse_cache(&["--index-cache", "keys"]).unwrap(), engine::IndexCache::Keys);
        assert!(parse_cache(&["--index-cache", "tails"]).is_err());
    }

    /// Start-up loads GLM Flash's own programs, the head split's shares with a second GPU, the wide
    /// `_m128` decode programs only with `--decode-rows 128`, nothing of another family: the engine
    /// resolves programs only as `glmf_`/`glmf2_` (`run_on`) and the FP8 head's `glmf_head_fp8`.
    #[test]
    fn startup_loads_only_the_programs_a_glm_flash_engine_launches() {
        let names = ["glmf_kda_m64", "glmf_kda_s16_m4096", "glmf_kda_commit_c_s16", "glmf_index_producer_c_m64",
            "glmf_head_fp8", "glmf2_kda_m64", "glmf2_kda_m128", "glmf2_join_rows", "dsv4f_attention_m64", "dsv4p_compressor_m4096",
            "glm_mla_m64", "mimo_attention_m64", "qwen4_gdn_m64", "glmf_kda_m128", "glmf_kda_commit_c_s16_m128",
            "glmf_mla_producer_kvi8_m64", "glmf2_sparse_mla_prefill_kvbf16_m4096",
            "glmf_sparse_mla_decode_kvi4_m128", "glmf_paged_staging_gather_kv_kvi8"];
        let kept = |split: bool, wide: bool| -> Vec<&str> {
            names.iter().copied().filter(|n| glmf_startup_program(n, split, wide)).collect()
        };
        assert_eq!(kept(false, false), ["glmf_kda_m64", "glmf_kda_s16_m4096", "glmf_kda_commit_c_s16",
            "glmf_index_producer_c_m64", "glmf_head_fp8"]);
        assert_eq!(kept(true, false), ["glmf_kda_m64", "glmf_kda_s16_m4096", "glmf_kda_commit_c_s16",
            "glmf_index_producer_c_m64", "glmf_head_fp8", "glmf2_kda_m64", "glmf2_join_rows"]);
        // `--decode-rows 128` adds the wide programs, which no step of up to 64 rows launches.
        assert_eq!(kept(false, true), ["glmf_kda_m64", "glmf_kda_s16_m4096", "glmf_kda_commit_c_s16",
            "glmf_index_producer_c_m64", "glmf_head_fp8", "glmf_kda_m128", "glmf_kda_commit_c_s16_m128"]);
        assert_eq!(kept(true, true), ["glmf_kda_m64", "glmf_kda_s16_m4096", "glmf_kda_commit_c_s16",
            "glmf_index_producer_c_m64", "glmf_head_fp8", "glmf2_kda_m64", "glmf2_kda_m128", "glmf2_join_rows",
            "glmf_kda_m128", "glmf_kda_commit_c_s16_m128"]);
        assert_eq!(format!("_m{}", engine::WIDE_DECODE_ROWS), "_m128");
        // Every program lookup the engine makes: `run_on`'s prefix and the FP8 head (re-check the
        // predicate if another appears).
        let engine = include_str!("engine.rs");
        let engine = &engine[..engine.find("\n#[cfg(test)]\n").unwrap()];
        assert_eq!(engine.matches("programs.program(").count(), 1);
        assert!(engine.contains("let name = format!(\"{}_{name}\", if split { \"glmf2\" } else { \"glmf\" });"));
        let head = include_str!("head.rs");
        assert_eq!((head.matches("programs.program(").count(), head.matches("programs.program(\"glmf_head_fp8\"").count()),
            (1, 0));
    }

    #[test]
    fn drafter_defaults_are_checkpoint_bf16_with_independent_capacities() {
        let parsed = Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native"])
            .unwrap().engine;
        assert_eq!(parsed.draft_fp8, None);
        assert_eq!(parsed.draft_sequences, 16);
        assert_eq!(parsed.draft_context_slots.unwrap_or(20.max(parsed.draft_sequences)), 20);
    }

    #[test]
    fn explicit_fp8_option_and_context_batch_limits_are_forwarded() {
        for (value, expected) in [("true", true), ("false", false)] {
            let parsed = Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
                "--draft-fp8", value, "--draft-context-slots", "20", "--draft-sequences", "16"])
                .unwrap().engine;
            assert_eq!(parsed.draft_fp8, Some(expected));
            assert_eq!((parsed.draft_context_slots, parsed.draft_sequences), (Some(20), 16));
        }
        assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--draft-fp8", "auto"]).is_err());
    }
    pub(super) fn parse(extra: &[&str]) -> EngineArgs {
        let mut args = Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native"].into_iter()
            .chain(extra.iter().copied())).unwrap().engine;
        if args.attention_placement != "unknown" {
            resolve_prefill(&mut args, true).unwrap();
        }
        args
    }

    /// The names and geometry are constructed.
    #[test]
    fn one_selection_takes_the_requested_precision_and_record() {
        use cuteafd_core::{attention::AttentionPrecision, MlaKvLayout};
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("PROGRAMS.json");
        let (route, alternate) = ("glmf_sparse_mla_decode_m64", "glmf_sparse_mla_decode_m64_bf16");
        let (live, live_alternate) = ("glmf_sparse_mla_decode_m64_live", "glmf_sparse_mla_decode_m64_bf16_live");
        let raw = serde_json::json!({"programs": [
            {"name": route, "geometry": {"record_bytes": 528}},
            {"name": alternate, "geometry": {"attention_precision": "bf16"}},
            {"name": live, "geometry": {"record_bytes": 528, "live_rows": true}},
            {"name": live_alternate, "geometry": {"attention_precision": "bf16", "live_rows": true}},
        ]});
        std::fs::write(&path, raw.to_string()).unwrap();
        let manifest = path.to_str().unwrap();
        let check = || for (value, precision) in [("bf16", AttentionPrecision::Bf16), ("fp8", AttentionPrecision::Fp8)] {
            let args = parse(&["--manifest", manifest, "--attention-precision", value]);
            let launch = select_launch(&args, MlaKvLayout::Fp8).unwrap();
            assert_eq!((launch.launch().family, launch.launch().record, launch.launch().precision),
                ("glm5_flash", MlaKvLayout::Fp8, precision));
            let programs = launch.manifest()["programs"].as_array().unwrap();
            assert_eq!(programs.len(), 2, "{value}");
            for expected in [route, live] {
                let entry = programs.iter().find(|p| p["name"] == expected).expect(expected);
                assert_eq!(entry["geometry"]["attention_precision"] == "bf16", value == "bf16", "{value} {expected}");
            }
            assert_eq!(launch.raw(), &raw, "{value}");
        };
        check();
        // Without PROGRAMS.json, the old library's manifest is used.
        std::fs::rename(&path, directory.path().join("DSV4_PROGRAMS.json")).unwrap();
        check();
        std::fs::remove_file(directory.path().join("DSV4_PROGRAMS.json")).unwrap();
        let error = select_launch(&parse(&["--manifest", manifest]), MlaKvLayout::Fp8).unwrap_err();
        assert!(format!("{error:#}").starts_with(&format!("reading {manifest}")), "{error:#}");
        assert_eq!(parse(&[]).mla_kv_cache, MlaKvLayout::Fp8);
        // Flash's own switch decides these.
        for (value, record) in [("bf16", MlaKvLayout::Bf16), ("i8", MlaKvLayout::I8), ("i4", MlaKvLayout::I4)] {
            assert_eq!(parse(&["--mla-kv-cache", value]).mla_kv_cache, record);
            assert_eq!(record.glm_flash().is_ok(), cuteafd_core::GLM_FLASH_K2_MLA_KV_SERVING, "{value}");
        }
        // i4m (#419) parses and passes the record check; the launch is refused, naming the BMS
        // programs, while the manifest has none. Its RoPE value names a key Flash does not store.
        let record = parse(&["--mla-kv-cache", "i4m"]).mla_kv_cache;
        assert_eq!((record, record.glm_flash()), (MlaKvLayout::I4m, Ok(MlaKvLayout::I4m)));
        assert!(parse(&["--mla-kv-cache", "i4m:i8"]).mla_kv_cache.glm_flash().is_err());
        std::fs::write(&path, raw.to_string()).unwrap();
        let error = format!("{:#}", select_launch(&parse(&["--manifest", manifest]), record).unwrap_err());
        assert!(error.contains("glm5_flash MLA_KV_CACHE=i4m needs BMS kernels this build does not export")
            && error.contains("glmf_sparse_mla_decode_kvi4m_m64") && error.contains("glmf_mla_bms_open_write_kvi4m")
            && error.contains("glmf_mla_bms_seal_kvi4m"), "{error}");
        assert!(bms_programs(MlaKvLayout::I4).is_empty());
    }

    /// #419 stage 1: an i4m launch resolves graphless with one prefill wave (an explicit value
    /// stays and the gate names it), the gate reads one GPU from `--split-device`, and Flash
    /// refuses wide decode beyond the shared setup.
    #[test]
    fn bms_launches_resolve_to_the_stage_one_setup() {
        use cuteafd_core::MlaKvLayout;
        let parse = |extra: &[&str]| Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native"]
            .into_iter().chain(extra.iter().copied())).unwrap().engine;
        let mut args = parse(&["--mla-kv-cache", "i4m"]);
        assert!(args.decode_graphs, "decode graphs default on");
        resolve_bms(&mut args);
        assert!(!args.decode_graphs);
        assert_eq!(args.prefill_waves, 1);
        let setup = bms_setup(&args);
        assert_eq!((setup.gpus, setup.decode_graphs, setup.graph_buckets_on, setup.prefill_waves), (1, false, false, 1));
        assert_eq!(setup.unsupported(), None);
        assert_eq!(bms_flash_gap(&args), None);
        let mut wide = parse(&["--mla-kv-cache", "i4m", "--prefill-waves", "2"]);
        resolve_bms(&mut wide);
        assert_eq!(wide.prefill_waves, 2, "an explicit wave count stays for the gate to name");
        assert!(bms_setup(&wide).unsupported().is_some());
        let mut drafted = parse(&["--mla-kv-cache", "i4m", "--draft", "/drafter"]);
        resolve_bms(&mut drafted);
        assert!(bms_setup(&drafted).unsupported().unwrap().contains("SPECULATOR=off"));
        let mut other = parse(&[]);
        resolve_bms(&mut other);
        assert!(other.decode_graphs && other.prefill_waves == 0, "other records resolve as before");
        assert_eq!(other.mla_kv_cache, MlaKvLayout::Fp8);
        let mut decode = parse(&["--mla-kv-cache", "i4m", "--decode-rows", "128"]);
        resolve_bms(&mut decode);
        assert_eq!(decode.resolved_decode_rows(), 128);
        assert!(bms_flash_gap(&decode).unwrap().contains("DECODE_ROWS"));
    }

    #[test]
    fn exl3_decode_defaults_to_16_bits_and_selects_core_and_routed_independently() {
        use crate::shared::experts::rtx::RtxSelectionPolicy;
        use cuteafd_loader_io::Exl3Codebook;
        use cuteafd_loader_placement::plan::fitq_decode::Request;

        let default_args = parse(&[]);
        assert_eq!(default_args.fitq_decode, Request::AUTO);
        assert_eq!(rtx_selection(&default_args), RtxSelectionPolicy::CanonicalDecode);

        let routed_args = parse(&["--exl3-decode", "rtx:int8"]);
        assert_eq!(routed_args.fitq_decode.to_string(), "core:exact,rtx:int8");
        assert_eq!(rtx_selection(&routed_args), RtxSelectionPolicy::Int8Decode);
        let snap = std::path::Path::new("/hub/models--org--GLM-5.3-Flash-FITQ2/snapshots/abc");
        routed_args.fitq_decode.check_checkpoint(snap, "glm5_flash", Some(Exl3Codebook::FitqF32)).unwrap();
        for rows in [64, 65, 128] { check_decode(routed_args.fitq_decode, rows).unwrap(); }
        assert!(routed_args.fitq_decode.check_checkpoint(snap, "glm5_flash", Some(Exl3Codebook::Mul1)).is_err());

        for flag in ["int8", "core:int8"] {
            let dense_args = parse(&["--exl3-decode", flag]);
            dense_args.fitq_decode.check_checkpoint(snap, "glm5_flash", Some(Exl3Codebook::FitqF32)).unwrap();
            assert!(dense_args.fitq_decode.opt_in().core.dense());
            assert_eq!(rtx_selection(&dense_args) == RtxSelectionPolicy::Int8Decode, flag == "int8");
            for rows in [64, 128, 129] { assert_eq!(check_decode(dense_args.fitq_decode, rows).is_ok(), rows <= 128); }
        }
    }

    #[test]
    fn packed_mode_cli_preserves_default_and_accepts_both_values() {
        use crate::shared::prefill_packing::PackingMode;
        assert_eq!(parse(&[]).prefill_packing.unwrap_or_default(), PackingMode::Unrestricted);
        assert_eq!(parse(&["--prefill-packing", "exact"]).prefill_packing, Some(PackingMode::Exact));
        assert_eq!(parse(&["--prefill-packing", "unrestricted"]).prefill_packing, Some(PackingMode::Unrestricted));
    }

    #[test]
    fn coordinator_push_admits_primary_weights_and_token_row_sharding_but_not_the_nvfp4_gate() {
        assert!(dense_pushable(&parse(&[])));
        assert!(dense_pushable(&parse(&["--kda-fp8", "row128", "--kda-output-shard"])));
        assert!(!dense_pushable(&parse(&["--kda-fp8", "off", "--kda-nvfp4-gate", "rtn"])));
    }

    #[test]
    fn attention_plan_override_has_one_domain_for_narrow_and_wide_execution() {
        use cuteafd_loader_glm5_flash::placement::families::glm5_flash::target_attention_plan;
        for execution in ["64", "128"] {
            let args = parse(&["--decode-rows", execution]);
            assert_eq!(args.attention_plan_rows, None);
            for drafts in [None, Some(7), Some(15)] {
                assert_eq!(target_attention_plan(drafts, args.attention_plan_rows).unwrap().rows(), 8);
            }
            let args = parse(&["--decode-rows", execution, "--attention-plan-rows", "64"]);
            assert_eq!(target_attention_plan(Some(7), args.attention_plan_rows).unwrap().rows(), 64);
            for rows in [0, 65, 128] {
                assert!(target_attention_plan(Some(7), Some(rows)).is_err());
            }
        }
    }

    /// `--draft-linear`: w8a16 by default (today's W8A16 GEMV), wide or w8a8 on request.
    #[test]
    fn draft_linear_defaults_to_w8a16_and_takes_wide_and_w8a8() {
        use crate::shared::fp8_linear::Fp8Rows;
        assert_eq!(parse(&[]).draft_linear, Fp8Rows::W8a16);
        for (value, mode) in [("w8a16", Fp8Rows::W8a16), ("wide", Fp8Rows::Wide), ("w8a8", Fp8Rows::W8a8)] {
            assert_eq!(parse(&["--draft-linear", value]).draft_linear, mode);
        }
        assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--draft-linear", "w4a16"]).is_err());
    }

    /// `--draft-head`: exact by default (the target's own head route), tensor on request.
    #[test]
    fn draft_head_defaults_to_exact_and_takes_tensor() {
        use crate::shared::speculation::dflash::DraftHead;
        assert_eq!(parse(&[]).draft_head, DraftHead::Exact);
        assert_eq!(parse(&["--draft-head", "exact"]).draft_head, DraftHead::Exact);
        assert_eq!(parse(&["--draft-head", "tensor"]).draft_head, DraftHead::Tensor);
        assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--draft-head", "fp8"]).is_err());
    }

    #[test]
    fn decode_graph_buckets_defaults_to_auto_and_rejects_on_without_graphs() {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        assert_eq!(parse(&[]).decode_graph_buckets, DecodeGraphBuckets::Auto);
        for (value, expected) in [
            ("off", DecodeGraphBuckets::Off),
            ("auto", DecodeGraphBuckets::Auto),
            ("on", DecodeGraphBuckets::On),
        ] {
            let args = parse(&["--decode-graph-buckets", value]);
            assert_eq!(args.decode_graph_buckets, expected);
            check_options(&args).unwrap();
        }
        let on_without_graphs = parse(&["--decode-graphs", "false", "--decode-graph-buckets", "on"]);
        let err = check_options(&on_without_graphs).unwrap_err();
        assert!(err.to_string().contains("--decode-graphs true"), "{err:#}");
        for mode in ["off", "auto"] {
            let args = parse(&["--decode-graphs", "false", "--decode-graph-buckets", mode]);
            check_options(&args).unwrap();
        }
    }

    #[test]
    fn attention_selectors_fail_closed_before_checkpoint_or_cuda() {
        for mode in ["auto", "heads"] {
            for peer in [false, true] {
                let mut args = parse(&["--attention-placement", mode]);
                args.split_device = peer.then_some(1);
                check_options(&args).unwrap();
            }
        }
        // context and explicit owned layers need two GPUs; unknown modes are refused.
        let mut args = parse(&["--attention-placement", "context"]);
        args.split_device = Some(1);
        check_options(&args).unwrap();
        args.prefix_marks = prefix::PrefixMarks::Pool;
        assert!(check_options(&args).unwrap_err().to_string().contains("prefix marks"));
        let mut layers = parse(&["--attention-placement", "layers"]);
        layers.split_device = Some(1);
        check_options(&layers).unwrap();
        for (mode, peers) in [("context", &[false][..]), ("layers", &[false]), ("unknown", &[false, true])] {
            for &peer in peers {
                let mut args = parse(&["--attention-placement", mode]);
                args.split_device = peer.then_some(1);
                assert!(check_options(&args).unwrap_err().to_string().contains("attention placement"));
            }
        }
    }

    #[test]
    fn runtime_host_embedding_inventory_preserves_target_head_and_peer_weights() {
        use crate::shared::token_io::EmbedPlacement;
        use cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfRepresentation;
        use cuteafd_loader_placement::plan::checkpoint::CheckpointTensor;
        let config = cuteafd_loader_placement::plan::testing::glm5_flash_config(2);
        let cfg = GlmNextConfig::from_hf(&config).unwrap();
        let mut offset = 0;
        let mut tensors: Vec<CheckpointTensor> = cuteafd_loader_glm5_flash::plan::testing::glm5_flash_tensors(&config)
            .into_iter().map(|(name, dtype, shape)| {
                let (dtype, width) = match dtype {
                    "BF16" => (cuteafd_core::DType::Bf16, 2),
                    "F32" => (cuteafd_core::DType::F32, 4),
                    "F8_E4M3" => (cuteafd_core::DType::F8E4M3, 1),
                    other => panic!("unsupported fixture dtype {other}"),
                };
                let byte_length = shape.iter().product::<usize>() as u64 * width;
                let tensor = CheckpointTensor { shard: "fixture".into(),
                    meta: cuteafd_loader_io::SafetensorsTensorMetadata { name,
                        dtype, shape, byte_length, byte_offset: offset } };
                offset += byte_length;
                tensor
            }).collect();
        tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        let mut checkpoint = Checkpoint { view: None, snapshot: "fixture".into(), config, quantize_config: None,
            weight_map: Default::default(), tensors, missing_shards: vec![], shard_bytes: 0 };
        for ranks in [1, 2] {
            for head in [head::GlmfHeadFormat::Bf16, head::GlmfHeadFormat::Fp8, head::GlmfHeadFormat::Packed]
                .into_iter().filter(|&head| ranks == 1 || head != head::GlmfHeadFormat::Packed) {
                let representation = GlmfRepresentation { head, ..Default::default() };
                let gpu = runtime_resident_weights(&checkpoint, &cfg, cfg.layers, ranks, representation, EmbedPlacement::Gpu, Default::default()).unwrap();
                let host = runtime_resident_weights(&checkpoint, &cfg, cfg.layers, ranks, representation, EmbedPlacement::Host, Default::default()).unwrap();
                assert_eq!((gpu[0].embedding, host[0].embedding), (524_288, 0));
                assert!(gpu[0].weights > 0);
                assert_eq!(gpu.iter().map(|r| r.weights).collect::<Vec<_>>(), host.iter().map(|r| r.weights).collect::<Vec<_>>());
                if ranks == 2 { assert_eq!(host[1].embedding, 0); assert!(host[1].weights > 0); }
            }
        }
        for first_owner in [0, 1] {
            let attention = engine::GlmfAttention { mode: cuteafd_loader_placement::placement::AttentionPlacement::Layers,
                first_owner, ..Default::default() };
            let actual = runtime_resident_weights(&checkpoint, &cfg, cfg.layers, 2,
                Default::default(), EmbedPlacement::Gpu, attention).unwrap();
            let expected = cuteafd_loader_glm5_flash::families::glm5_flash::resident::resident_weights_placed(
                &checkpoint, &cfg, cfg.layers, 2, Default::default(), attention.mode, first_owner as usize).unwrap();
            assert_eq!(actual.iter().map(|r| (r.embedding, r.weights)).collect::<Vec<_>>(),
                expected.iter().map(|r| (r.embedding, r.weights)).collect::<Vec<_>>());
        }
        checkpoint.config["tie_word_embeddings"] = serde_json::json!(true);
        let error = runtime_resident_weights(&checkpoint, &cfg, 0, 2, Default::default(), EmbedPlacement::Host, Default::default()).unwrap_err();
        assert!(error.to_string().contains("tie_word_embeddings=true"));
        assert!(runtime_resident_weights(&checkpoint, &cfg, 0, 2, Default::default(), EmbedPlacement::Gpu, Default::default()).is_ok());
        checkpoint.config["tie_word_embeddings"] = serde_json::json!(false);
        checkpoint.tensors.iter_mut().find(|t| t.meta.name == "lm_head.weight").unwrap().meta.byte_offset = 0;
        let error = runtime_resident_weights(&checkpoint, &cfg, 0, 2, Default::default(), EmbedPlacement::Host, Default::default()).unwrap_err();
        assert!(error.to_string().contains("aliases its storage"));
    }

    #[test]
    fn served_index_cache_honors_requested_cache_on_heads_and_layers_and_forces_compact_on_context() {
        use cuteafd_loader_placement::{placement::AttentionPlacement::Context, placement::AttentionPlacement::Heads, placement::AttentionPlacement::Layers};
        use engine::IndexCache::{Compact, Keys};
        for requested in [Compact, Keys] {
            assert_eq!(served_index_cache(requested, true, Heads), requested);
            assert_eq!(served_index_cache(requested, true, Context), Compact);
            assert_eq!(served_index_cache(requested, true, Layers), requested);
            assert_eq!(served_index_cache(requested, false, Heads), requested);
        }
    }

    /// `--target-head`: unset follows the shared setting (tensor by default) and stays inert over
    /// the FP8 head; exact on request; an explicit tensor with the FP8 head is refused.
    #[test]
    fn target_head_defaults_to_the_shared_route_and_refuses_explicit_tensor_with_fp8() {
        use head::TargetHead::{Exact, Tensor};
        let unset = parse(&[]);
        assert_eq!(unset.target_head, None);
        assert_eq!(unset.resolved_target_head(), head::TargetHead::configured());
        check_options(&unset).unwrap();
        let fp8 = parse(&["--fp8-head"]);
        assert_eq!(fp8.target_head, None);
        check_options(&fp8).unwrap();
        assert_eq!(parse(&["--target-head", "exact"]).resolved_target_head(), Exact);
        let tensor = parse(&["--target-head", "tensor", "--fp8-head", "false"]);
        assert_eq!(tensor.resolved_target_head(), Tensor);
        check_options(&tensor).unwrap();
        assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--target-head", "fp8"]).is_err());
        let error = check_options(&parse(&["--target-head", "tensor", "--fp8-head"])).unwrap_err().to_string();
        assert!(error.contains("--target-head tensor") && error.contains("--fp8-head"), "{error}");
        check_options(&parse(&["--target-head", "exact", "--fp8-head"])).unwrap();
        // The packed head runs its own exact GEMV too: tensor is refused, exact inert.
        let error = check_options(&parse(&["--fp8-head", "packed", "--target-head", "tensor"])).unwrap_err().to_string();
        assert!(error.contains("--target-head tensor") && error.contains("--fp8-head packed"), "{error}");
        check_options(&parse(&["--fp8-head", "packed", "--target-head", "exact"])).unwrap();
    }

    #[test]
    fn native_k6_head_normalizes_before_conversion_only_refusals() {
        for extra in [
            &["--fp8-head", "packed", "--split-device", "1"][..],
            &["--fp8-head", "packed", "--target-head", "tensor"][..],
            &["--fp8-head", "true", "--target-head", "tensor"][..],
        ] {
            let mut args = parse(extra);
            normalize_head(&mut args, false);
            assert!(check_options(&args).is_err());
            normalize_head(&mut args, true);
            assert_eq!(args.head_format, head::GlmfHeadFormat::Bf16);
            check_options(&args).unwrap();
        }
    }

    /// `--fp8-head` keeps its boolean spellings (a bare flag is FP8) and adds `packed`, the exact
    /// 12-bit head, which serves one GPU: the head split is refused before any load.
    #[test]
    fn fp8_head_selects_bf16_fp8_or_the_packed_head_on_one_gpu() {
        use head::GlmfHeadFormat::{Bf16, Fp8, Packed};
        for (extra, format) in [(&[][..], head::GlmfHeadFormat::Auto), (&["--fp8-head"][..], Fp8), (&["--fp8-head", "true"][..], Fp8),
            (&["--fp8-head", "on"][..], Fp8), (&["--fp8-head", "false"][..], Bf16), (&["--fp8-head", "bf16"][..], Bf16),
            (&["--fp8-head", "packed"][..], Packed), (&["--fp8-head", "--kda-fp8", "row128"][..], Fp8)] {
            let args = parse(extra);
            assert_eq!(args.head_format, format, "{extra:?}");
            check_options(&args).unwrap();
            let settings: std::collections::BTreeMap<_, _> = resolved_settings(&args).into_iter().collect();
            assert_eq!(settings["fp8-head"], format.setting());
        }
        assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--fp8-head", "maybe"]).is_err());
        let error = check_options(&parse(&["--fp8-head", "packed", "--split-device", "1"])).unwrap_err().to_string();
        assert_eq!(error, "--fp8-head packed keeps one exact 12-bit head on one GPU; the two-GPU head split (--split-device) is not supported yet: use --fp8-head true or false");
        for format in ["true", "false"] {
            check_options(&parse(&["--fp8-head", format, "--split-device", "1"])).unwrap();
        }
        // A native checkpoint's own head ignores the setting.
        let mut native_args = parse(&["--fp8-head", "packed"]);
        normalize_head(&mut native_args, true);
        assert_eq!(native_args.head_format, Bf16);
    }

    #[test]
    fn fp8_prefill_defaults_to_w8a8_mla_ffn_and_kda_stays_opt_in() {
        assert!(!<Parse as clap::CommandFactory>::command().get_arguments().find(|arg| arg.get_id() == "exl3_window").unwrap().is_hide_set());
        let policy = |extra: &[&str], kda: bool| { let p = fp8_prefill_policy(&parse(extra), kda); (p.mla, p.ffn, p.kda_bits) };
        // Default (TJ 2026-11-13): FP8 weights are an explicit choice, so MLA and dense/shared FFN
        // prefill run W8A8 over them; KDA W8A8 stays opt-in even over FP8 KDA weights.
        assert_eq!(policy(&[], true), (true, true, 0));
        assert_eq!(policy(&[], false), (true, true, 0));
        // KDA FP8 conversion itself is never on by default (`auto` resolves to off in the launcher).
        assert_eq!(parse(&[]).kda_fp8, fp8::KdaFp8::Off);
        assert_eq!(policy(&["--fp8-prefill", "off"], true), (false, false, 0));
        assert_eq!(policy(&["--fp8-prefill", "ffn"], true), (false, true, 0));
        assert_eq!(policy(&["--fp8-prefill", "mla"], true), (true, false, 0));
        assert_eq!(policy(&["--fp8-prefill", "kda-in"], true), (false, false, 1));
        assert_eq!(policy(&["--fp8-prefill", "kda-o"], true), (false, false, 2));
        assert_eq!(policy(&["--fp8-prefill", "mla,ffn,kda-in,kda-o"], true), (true, true, 3));
        assert_eq!(policy(&["--fp8-prefill", "mla,ffn,kda-in,kda-o"], false), (true, true, 0));
        assert!(Parse::try_parse_from(["test", "--snapshot", "/s", "--native-lib", "/l", "--fp8-prefill", "all"]).is_err());
        // The fp8-compact (load-converted) core path and the legacy FP8 checkpoint path both read
        // the policy; no prefill launch hardcodes W8A8.
        let core = include_str!("engine/core.rs");
        let linear = core.split("fn core_linear(").nth(1).unwrap().split("fn core_stage(").next().unwrap();
        assert!(linear.contains("self.fp8_prefill.ffn") && linear.contains("self.fp8_prefill.mla")
            && linear.contains("self.fp8_prefill.kda_bits"), "fp8-compact core must follow the prefill toggles");
        assert!(linear.contains("is_decode(cap) || a8") && !linear.contains("is_decode(cap), true)"));
        let engine = include_str!("engine.rs");
        for (start, end, field) in [("fn ffn_on(", "fn index_parts(", "self.fp8_prefill.ffn"),
            ("fn mla_producer_into(", "fn index_producer_part(", "self.fp8_prefill.mla"),
            ("fn mla_output(", "fn ", "self.fp8_prefill.mla")] {
            let body = engine.split(start).nth(1).unwrap();
            let body = if end == "fn " { body.split("\n    fn ").next().unwrap() } else { body.split(end).next().unwrap() };
            assert!(body.contains(field), "{start} must read {field}");
        }
    }

    #[test]
    fn single_copy_fp8_options_are_accepted() {
        for extra in [&[][..], &["--kda-fp8", "row128"][..], &["--kda-fp8", "channel"][..], &["--fp8-head"][..],
            &["--kda-fp8", "row128", "--fp8-prefill", "kda-in,kda-o"][..], &["--fp8-prefill", "mla,ffn,kda-in,kda-o"][..],
            &["--kda-fp8", "channel", "--fp8-prefill", "mla,ffn,kda-in,kda-o", "--fp8-head"][..], &["--fp8-prefill", "off"][..]] {
            check_options(&parse(extra)).unwrap();
        }
    }

    #[test]
    fn kda_w8a8_prefill_leaves_bf16_weights_unchanged() {
        let defaults = parse(&[]);
        assert_eq!((defaults.kda_fp8, defaults.head_format, defaults.draft_fp8),
            (fp8::KdaFp8::Off, head::GlmfHeadFormat::Auto, None));
        for groups in ["kda-in", "mla,kda-o", "kda-o"] {
            let args = parse(&["--kda-fp8", "off", "--fp8-prefill", groups]);
            check_options(&args).unwrap();
            assert_eq!(fp8_prefill_policy(&args, false).kda_bits, 0);
        }
        assert!(Parse::try_parse_from(["test", "--snapshot", "/s", "--native-lib", "/l", "--fp8-prefill", "none,mla"]).is_err());
        assert!(check_options(&parse(&["--kda-fp8", "row128", "--kda-nvfp4-gate", "rtn"])).is_err());
    }

    /// `--replay-records shared` keeps the records in one GPU's prefill scratch.
    #[test]
    fn replay_records_take_shared_on_one_gpu() {
        assert_eq!(parse(&[]).replay_records, engine::ReplayRecords::Own);
        assert_eq!(parse(&["--replay-records", "shared"]).replay_records, engine::ReplayRecords::Shared);
        check_options(&parse(&["--replay-records", "shared"])).unwrap();
        check_options(&parse(&["--replay-records", "own", "--split-device", "1"])).unwrap();
        let error = check_options(&parse(&["--replay-records", "shared", "--split-device", "1"])).unwrap_err()
            .to_string();
        assert!(error.contains("--replay-records shared") && error.contains("--split-device"), "{error}");
        assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--replay-records", "host"]).is_err());
    }

    #[test]
    fn bf16_kda_state_runs_either_projection_storage_on_one_gpu() {
        assert_eq!(parse(&[]).kda_state, engine::KdaState::F32);
        for (value, state) in [("f32", engine::KdaState::F32), ("bf16", engine::KdaState::Bf16),
            ("bf16-tile", engine::KdaState::Bf16Tile)] {
            let args = parse(&["--kda-state", value]);
            assert_eq!((args.kda_state, args.kda_state.name()), (state, value));
            check_options(&args).unwrap();
        }
        for extra in [&["--kda-state", "bf16", "--kda-fp8", "row128"][..],
            &["--kda-state", "bf16-tile", "--kda-fp8", "channel"][..]] {
            check_options(&parse(extra)).unwrap();
        }
        for extra in [&["--kda-state", "bf16", "--split-device", "1"][..],
            &["--kda-state", "bf16", "--kda-fp8", "row128", "--split-device", "1"][..]] {
            let error = check_options(&parse(extra)).unwrap_err().to_string();
            assert!(error.contains("--kda-state bf16"), "{error}");
        }
        check_options(&parse(&["--kda-state", "f32", "--kda-fp8", "row128", "--split-device", "1"])).unwrap();
        // With the compact index cache too: its commit then rebuilds the index tails over the BF16 state.
        check_options(&parse(&["--kda-state", "bf16", "--index-cache", "compact"])).unwrap();
        assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--kda-state", "fp16"]).is_err());
    }

    /// `--decode-rows`: 64 by default (the `_m64` programs, nothing changes), 128 with the wide programs
    /// on one GPU; a head split is refused before any checkpoint or native work.
    #[test]
    fn decode_rows_default_to_64_and_take_128_on_one_gpu() {
        assert_eq!(parse(&[]).decode_rows, cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::AUTO);
        assert_eq!(parse(&[]).resolved_decode_rows(), engine::DECODE_ROWS);
        assert_eq!(parse(&["--decode-rows", "auto"]).decode_rows, cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::AUTO);
        let wide = parse(&["--decode-rows", "128"]);
        assert_eq!(wide.resolved_decode_rows(), engine::WIDE_DECODE_ROWS);
        check_options(&wide).unwrap();
        for (decode, capacity) in [("64", 64), ("96", 128), ("128", 128)] {
            let args = parse(&["--prefill-rows", "64", "--decode-rows", decode]);
            check_options(&args).unwrap();
            assert_eq!(args.expert_rows(), capacity);
        }
        check_options(&parse(&["--decode-rows", "96"])).unwrap();
        check_options(&parse(&["--decode-rows", "128", "--index-cache", "compact", "--kda-state", "bf16"])).unwrap();
        for rows in ["0", "wide", "-1"] {
            assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
                "--decode-rows", rows]).is_err(), "{rows}");
        }
        let over = check_options(&parse(&["--decode-rows", "256"])).unwrap_err().to_string();
        assert!(over.contains("glmf_*_m256"), "{over}");
        check_options(&parse(&["--decode-rows", "128", "--split-device", "1"])).unwrap();
        check_options(&parse(&["--decode-rows", "96", "--split-device", "1"])).unwrap();
        check_options(&parse(&["--decode-rows", "64", "--split-device", "1"])).unwrap();
    }

    /// The wide programs a launch needs follow its KDA state, KDA projections and index cache; 64 rows
    /// need none.
    #[test]
    fn wide_launches_name_the_wide_programs_of_their_configuration() {
        let cfg = GlmNextConfig { vocab_size: 154880, hidden: 4096, layers: 45,
            attention: vec![cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextAttention::Kda; 45], dense: vec![false; 45],
            dense_intermediate: 12288, experts: 288, topk: 8, moe_intermediate: 2048, routed_scale: 2.5,
            swiglu_limit: 10.0, rms_norm_eps: 1e-5, hc_mult: 4, kda_heads: 64, kda_head_dim: 128, heads: 64,
            q_lora_rank: 1536, kv_lora_rank: 512, qk_nope_dim: 256, v_head_dim: 256, index_topk: 2048,
            index_kpool: 4, eos: vec![], kv_cache: cuteafd_core::MlaKvLayout::Fp8 };
        assert!(wide_decode_programs(&parse(&[]), &cfg).is_empty());
        let base = ["glmf_mhc_post_pre_m128", "glmf_mla_producer_m128", "glmf_o_m128", "glmf_sparse_mla_decode_m128",
            "glmf_index_producer_m128", "glmf_index_topk_decode_m128", "glmf_ffn_i2048_m128", "glmf_ffn_i12288_m128"];
        let with = |extra: &[&str]| base.iter().chain(extra).map(|name| name.to_string()).collect::<Vec<_>>();
        assert_eq!(wide_decode_programs(&parse(&["--decode-rows", "128"]), &cfg),
            with(&["glmf_kda_m128", "glmf_kda_commit_m128"]));
        assert_eq!(wide_decode_programs(&parse(&["--decode-rows", "128", "--kda-fp8", "row128"]), &cfg),
            with(&["glmf_kda_w8_m128", "glmf_kda_commit_m128"]));
        assert_eq!(wide_decode_programs(&parse(&["--decode-rows", "128", "--kda-state", "bf16", "--index-cache",
            "compact"]), &cfg), with(&["glmf_kda_s16_m128", "glmf_index_producer_c_m128", "glmf_kda_commit_c_s16_m128"]));
        // Every name is one of the exporter's 16 wide stems.
        let stems = ["index_producer", "index_producer_c", "index_topk_decode", "mhc_post_pre", "kda", "kda_w8",
            "kda_s16", "kda_w8_s16", "mla_producer", "o", "sparse_mla_decode", "ffn_i2048", "ffn_i12288", "kda_commit",
            "kda_commit_s16", "kda_commit_c", "kda_commit_c_s16"].map(|stem| format!("glmf_{stem}_m128"));
        for flags in [&["--kda-fp8", "row128", "--index-cache", "compact"][..], &["--kda-state", "bf16-tile"][..],
            &["--kda-state", "bf16", "--kda-fp8", "row128"][..]] {
            let args = parse(&[&["--decode-rows", "128"][..], flags].concat());
            assert!(wide_decode_programs(&args, &cfg).iter().all(|name| stems.contains(name)), "{flags:?}");
        }
        // Start-up loads all 16 with 128 rows and none with 64 (`glmf_startup_program`).
        for name in &stems {
            assert!(glmf_startup_program(name, false, true) && !glmf_startup_program(name, false, false), "{name}");
            let live = format!("{name}_live");
            assert!(glmf_startup_program(&live, false, true) && !glmf_startup_program(&live, false, false), "{live}");
        }
        assert!(glmf_startup_program("glmf_kda_m64_live", false, false));
        assert!(glmf_startup_program("glmf_sparse_mla_decode_m64_bf16_live", false, false));
        assert!(!glmf_startup_program("glmf_sparse_mla_decode_m128_bf16", false, false));
        assert!(!glmf_startup_program("glmf_sparse_mla_decode_m128_bf16_live", false, false));
        assert!(glmf_startup_program("glmf_sparse_mla_decode_m128_bf16_live", false, true));
        assert!(glmf_startup_program("glmf2_kda_m64_live", true, false));
        assert!(!glmf_startup_program("glmf2_kda_m64_live", false, false));
        assert!(!glmf_startup_program("glmf2_kda_m128_live", true, false));
        assert!(glmf_startup_program("glmf2_kda_m128_live", true, true));
        assert!(!glmf_startup_program("glmf2_kda_m128_live", false, true));
        let split_wide = wide_decode_programs(&parse(&["--decode-rows", "128", "--split-device", "1", "--kda-fp8", "row128"]), &cfg);
        for stem in ["glmf2_mla_producer_m128", "glmf2_o_m128", "glmf2_sparse_mla_decode_m128",
            "glmf2_ffn_i1024_m128", "glmf2_ffn_i6144_m128", "glmf2_kda_w8_m128", "glmf2_kda_commit_m128"] {
            assert!(split_wide.iter().any(|name| name == stem), "missing {stem} in {split_wide:?}");
        }
        // Two-GPU wide decode with compact index cache requires the compact m128 producer and
        // both rank-1/rank-2 compact commit stems so startup fails closed if any export is absent.
        let split_wide_compact = wide_decode_programs(
            &parse(&["--decode-rows", "128", "--split-device", "1", "--index-cache", "compact"]), &cfg);
        for stem in ["glmf_index_producer_c_m128", "glmf_kda_commit_c_m128", "glmf2_kda_commit_c_m128"] {
            assert!(split_wide_compact.iter().any(|name| name == stem), "missing {stem} in {split_wide_compact:?}");
        }
        assert!(glmf_startup_program("glmf2_kda_commit_c", true, false));
        assert!(!glmf_startup_program("glmf2_kda_commit_c", false, false));
        assert!(glmf_startup_program("glmf2_kda_commit_c_m128", true, true));
        assert!(!glmf_startup_program("glmf2_kda_commit_c_m128", true, false));
        assert!(!glmf_startup_program("glmf_mla_producer_kvi8_m64_live", false, false));
        assert!(!glmf_startup_program("glmf_stage_rank_norm_kvbf16_m64_live", false, false));
        assert!(!glmf_startup_program("glmf_sparse_mla_decode_kvi4_m128_live", false, true));
    }

    /// The selector and sampler `--decode-rows 128` adds where the serving loop makes them after the pool:
    /// the loader's formula (which the planner charges) is the daemon's allocation, 3,209,984 B over 64 rows.
    #[test]
    fn the_wide_selector_reserve_is_what_the_selector_allocates() {
        use crate::shared::sampler::TargetSamplingWave;
        for rows in [engine::DECODE_ROWS, engine::WIDE_DECODE_ROWS] {
            assert_eq!(cuteafd_loader_glm5_flash::serving_capacity::glmf_selector_bytes(rows as u64, 154_880),
                (rows * 12 + TargetSamplingWave::device_bytes(rows.min(128), 154_880)) as u64);
        }
        let over = |rows: usize| cuteafd_loader_glm5_flash::serving_capacity::glmf_selector_bytes(rows as u64, 154_880);
        assert_eq!(over(engine::WIDE_DECODE_ROWS) - over(engine::DECODE_ROWS), 3_209_984);
    }

    /// `--prefill-rows 64 --decode-rows 128`: a 16-stream verify wave of long drafts fills the GPU's
    /// verify budget (127 rows on 170 SMs, 128 on 188) and runs every real row, more than the prefill
    /// lane's 64, through the experts; every expert resource holds the widest step's rows, and a
    /// planned admission charges the Spark intake planes' rows past the lane's.
    #[test]
    fn experts_hold_a_verify_wave_wider_than_the_prefill_lane() {
        for (flags, rows) in [(&[][..], 4096), (&["--decode-rows", "128"][..], 4096),
            (&["--prefill-rows", "64"][..], 64), (&["--prefill-rows", "64", "--decode-rows", "128"][..], 128),
            (&["--prefill-rows", "2048", "--decode-rows", "128"][..], 2048), (&["--prefill-rows", "64"][..], 64)] {
            assert_eq!(parse(flags).expert_rows(), rows, "{flags:?}");
        }
        let args = parse(&["--peers", "127.0.0.1:19441", "--prefill-rows", "64", "--decode-rows", "128"]);
        check_options(&args).unwrap();
        for (sms, budget) in [(170, 127), (188, 128)] {
            let verify_rows = engine::verify_budget(args.program_decode_rows(), sms).min(args.resolved_decode_rows());
            assert_eq!(verify_rows, budget);
            // The serving loop's limits at 16 sequences that can all draft past the even share.
            let sequences = 16;
            let room = (verify_rows / sequences).max(1) - 1;
            let mut limits = vec![room; sequences];
            engine::hand_out_remainder(&mut limits, room, verify_rows, |_| true);
            let real: usize = limits.iter().map(|limit| limit + 1).sum();
            assert_eq!(real, verify_rows);
            assert!(real > args.prefill_rows && real <= args.expert_rows(), "{real} rows at {sms} SMs");
        }
        // A whole reserve is one allocation per rank, even when a wider
        // verify step leaves its physical backing in the same allocation quantum.
        for waves in [3, 4] {
            let bytes = cuteafd_loader_placement::serving_capacity::prefill_return_bytes(waves, 64, 4, 4096);
            assert_eq!(bytes, 4 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(
                waves * 64 * 4096 * 2).unwrap());
        }
    }

    #[test]
    fn expert_capacity_reserves_layer_free_sessions_and_charges_wider_intake() -> Result<()> {
        let mut cfg = GlmNextConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_flash_config(8))?;
        cfg.dense = (0..8).map(|layer| layer < 3).collect();
        cfg.hidden = 64;
        for (prefill, decode, capacity) in [(32, 64, 64), (64, 128, 128), (128, 128, 128), (256, 64, 256)] {
            let mut args = parse(&["--peers", "127.0.0.1:19441"]);
            args.prefill_rows = prefill;
            args.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(decode as u32);
            args.prefill_waves = 3;
            assert_eq!(args.expert_rows(), capacity);
            for bf16 in [false, true] {
                let shape = engine::spark_session_shape(&cfg, args.expert_rows(), bf16)?;
                let stride = if bf16 { cfg.hidden * 2 } else { cfg.hidden + cfg.hidden / 32 };
                assert_eq!(shape.row_count as usize, capacity);
                assert_eq!(shape.route_count as usize, capacity * cfg.topk);
                assert_eq!(shape.hidden_payload_bytes as usize, capacity * stride);
            }
            for ranks in [1u64, 4] {
                use cuteafd_core::serving_capacity::spark_intake_allocation_bytes;
                use cuteafd_loader_placement::serving_capacity::prefill_return_bytes;
                let waves = args.prefill_waves as u64;
                let hidden = cfg.hidden as u64;
                let charged = |rows| prefill_return_bytes(waves, rows, ranks, hidden);
                let allocation = |rows| spark_intake_allocation_bytes(waves * rows * hidden * 2);
                assert_eq!(charged(capacity as u64) - charged(prefill as u64),
                    ranks * (allocation(capacity as u64)? - allocation(prefill as u64)?));
            }
        }
        Ok(())
    }

    #[test]
    fn precise_kda_partials_need_compatible_split_programs() {
        let defaults = parse(&[]);
        assert!(!defaults.kda_fp32_partials && !defaults.kda_output_shard && !defaults.kda_prefill_expanded);
        for option in ["--kda-fp32-partials", "--kda-output-shard", "--kda-prefill-expanded"] {
            assert!(check_options(&parse(&[option])).is_err());
            assert!(check_options(&parse(&["--kda-fp8", "row128", option])).is_err());
            check_options(&parse(&["--split-device", "1", "--kda-fp8", "row128", option])).unwrap();
        }
        for option in ["--kda-fp32-partials", "--kda-output-shard"] {
            for group in ["kda-o", "mla,ffn,kda-in,kda-o"] {
                assert!(check_options(&parse(&["--split-device", "1", "--kda-fp8", "row128",
                    option, "--fp8-prefill", group])).is_err());
            }
        }
        check_options(&parse(&["--split-device", "1", "--kda-fp8", "row128", "--kda-fp32-partials",
            "--kda-prefill-expanded", "--fp8-prefill", "kda-in"])).unwrap();
        assert_eq!(engine::fp32_partial_reserve(2, 4096, 4096), 369_623_040);
        assert_eq!(engine::fp32_partial_reserve(2, 32, 4096), 6_291_456);
        assert_eq!(engine::output_shard_reserve(2, 4096, 4096), 134_217_728);
        assert_eq!(engine::output_shard_reserve(2, 32, 4096), 2_097_152);
        // Four lanes of half the rows hold the same partial rows in flight.
        assert_eq!(engine::output_shard_reserve(4, 2048, 4096), engine::output_shard_reserve(2, 4096, 4096));
    }

    const SPARKS: [&str; 2] = ["--peers", "127.0.0.1:19441"];

    #[test]
    fn shared_admission_rejects_family_headroom_and_preserves_onboarding_options() {
        for removed in [&["--headroom-gib", "1"][..], &["--graph-budget-mib", "512"]] {
            assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native"].into_iter()
                .chain(removed.iter().copied())).is_err(), "{removed:?}");
        }
        for (option, expected) in [("auto", "auto"), ("all", "all"), ("3", "3")] {
            assert_eq!(parse(&["--rtx-expert-layers", option]).rtx_expert_layers.unwrap().to_string(), expected);
        }
        for option in ["max", "50%", "x"] {
            assert!(option.parse::<cuteafd_loader_placement::placement::OnboardSetting>().is_err(), "{option}");
        }
    }

    #[test]
    fn expert_swap_boundary_cli_and_option_validation() {
        use cuteafd_core::expert_cache::ExpertSwapBoundary;
        // Default is strictly Off (v10 bit-identical).
        assert_eq!(parse(&[]).expert_swap_boundary, ExpertSwapBoundary::Off);
        assert_eq!(parse(&["--expert-swap-boundary", "off"]).expert_swap_boundary, ExpertSwapBoundary::Off);
        for (flag, expected) in [
            ("static", ExpertSwapBoundary::Static),
            ("on", ExpertSwapBoundary::On),
        ] {
            let mode_args = parse(&["--expert-swap-boundary", flag, "--peers", "127.0.0.1:19441"]);
            assert_eq!(mode_args.expert_swap_boundary, expected);
            check_options(&mode_args).unwrap();
            // Both `static` and `on` require single GPU + Spark peers + active experts.
            assert!(check_options(&parse(&["--expert-swap-boundary", flag])).is_err());
            assert!(check_options(&parse(&["--expert-swap-boundary", flag, "--peers", "127.0.0.1:19441",
                "--split-device", "1"])).is_err());
            assert!(check_options(&parse(&["--expert-swap-boundary", flag, "--peers", "127.0.0.1:19441",
                "--skip-experts"])).is_err());
        }
        // Both `static` and `on` permit speculative drafting (`#1520` Step 4 Option C3, Decision #455).
        for mode in ["static", "on"] {
            assert!(check_options(&parse(&[
                "--expert-swap-boundary", mode, "--peers", "127.0.0.1:19441", "--draft", "/tmp/draft",
            ])).is_ok(), "mode {mode} must permit --draft");
        }
        // `on` fails closed on EP>1 Spark worlds (3 -> EP3xTP1, 6 -> EP3xTP2); `static` accepts them.
        for (sparks, split_tag) in [(3usize, "EP3xTP1"), (5, "EP5xTP1"), (6, "EP3xTP2"), (7, "EP7xTP1")] {
            let peers = (0..sparks)
                .map(|i| format!("127.0.0.1:{}", 19441 + i))
                .collect::<Vec<_>>()
                .join(",");
            let err = check_options(&parse(&["--expert-swap-boundary", "on", "--peers", &peers]))
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("EXPERT_SWAP_BOUNDARY=on") && err.contains(split_tag),
                "{sparks} Sparks on unexpected error: {err}"
            );
            check_options(&parse(&["--expert-swap-boundary", "static", "--peers", &peers]))
                .unwrap_or_else(|e| panic!("{sparks} Sparks static must pass check_options: {e}"));
        }
        // `cohort` and unknown values fail closed.
        for bad in ["cohort", "auto", "dynamic", ""] {
            assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
                "--expert-swap-boundary", bad]).is_err(), "{bad:?} must fail closed");
        }
        // Diagnostic overrides require `static` or `on` mode.
        assert!(check_options(&parse(&["--expert-static-budget-bytes", "1048576"])).is_err());
    }

    #[test]
    fn local_default_preserves_explicit_pins() {
        use cuteafd_loader_placement::placement::Onboard;
        let local = parse(&["--local-experts", "--split-device", "1"]);
        assert_eq!(runtime_onboard(&local, 42, 42), Onboard::Layers(42));
        for (option, expected) in [("auto", Onboard::Auto), ("all", Onboard::Layers(42)),
            ("3", Onboard::Layers(3))] {
            let args = parse(&["--local-experts", "--rtx-expert-layers", option]);
            assert_eq!(runtime_onboard(&args, 42, 42), expected);
        }
    }

    #[test]
    fn prefix_marks_default_to_the_arena_and_take_the_pool() {
        assert_eq!(parse(&[]).prefix_marks, prefix::PrefixMarks::Arena);
        assert_eq!(parse(&["--prefix-marks", "pool"]).prefix_marks, prefix::PrefixMarks::Pool);
        assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--prefix-marks", "host"]).is_err());
    }

    #[test]
    fn prefill_units_follow_shared_topology_and_preserve_explicit_pins() {
        for ranks in [0, 1, 2, 4, 5, 6, 8] {
            let peers = (0..ranks).map(|rank| format!("127.0.0.1:{}", 19441 + rank)).collect::<Vec<_>>().join(",");
            let args = if ranks == 0 { parse(&[]) } else { parse(&["--peers", &peers]) };
            let waves = cuteafd_loader_placement::serving_capacity::prefill_waves::depth(ranks, Default::default());
            assert_eq!((args.prefill_waves as u64, args.prefill_rows as u64),
                (waves, cuteafd_loader_placement::serving_capacity::prefill_waves::unit_rows(waves)));
        }
        let four = parse(&["--peers", SPARKS[1], "--prefill-waves", "4", "--prefill-rows", "2048"]);
        assert_eq!((four.prefill_waves, four.prefill_rows), (4, 2048));
        assert_eq!(parse(&["--prefill-rows", "2048"]).prefill_rows, 2048);
        for (peers, waves, rows) in [(None, 2, 4096), (Some(SPARKS[1]), 4, 4096)] {
            let mut args = parse(&[]);
            args.peers = peers.map(str::to_owned);
            args.prefill_waves = waves;
            args.prefill_rows = rows;
            assert!(resolve_prefill(&mut args, true).is_err());
        }
        assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--prefill-waves", "5"]).is_err());
    }

    #[test]
    fn layers_prefill_uses_shared_topology_and_pinned_waves() {
        use cuteafd_loader_placement::{serving_capacity::prefill_waves::unit_rows, serving_capacity::prefill_waves::PrefillError, serving_capacity::prefill_waves::MAX_WAVES};
        for complete in [false, true] {
            for ranks in 0..=8 {
                let peers = (0..ranks).map(|rank| format!("worker{rank}:1")).collect::<Vec<_>>().join(",");
                for requested in std::iter::once(None).chain((1..=MAX_WAVES).map(Some)) {
                    let wave_flag = requested.map(|waves| waves.to_string());
                    let mut argv = vec!["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
                        "--attention-placement", "layers", "--split-device", "1"];
                    if ranks > 0 { argv.extend(["--peers", peers.as_str()]); }
                    if let Some(value) = &wave_flag { argv.extend(["--prefill-waves", value.as_str()]); }
                    let mut args = Parse::try_parse_from(argv).unwrap().engine;
                    let waves = requested.unwrap_or_else(|| cuteafd_loader_placement::serving_capacity::prefill_waves::depth(if complete { ranks } else { 0 }, Default::default()));
                    let result = resolve_prefill(&mut args, complete);
                    if (!complete || ranks == 0) && waves > 1 {
                        assert!(matches!(result.unwrap_err().downcast_ref::<PrefillError>(),
                            Some(PrefillError::ExecutorCapacity { max_waves: 1, .. })));
                    } else {
                        result.unwrap();
                        let rows = unit_rows(waves);
                        assert_eq!((args.prefill_rows as u64, args.prefill_waves as u64, args.prefill_span_rows as u64),
                            (rows, waves, rows * waves), "complete={complete}, ranks={ranks}, requested={requested:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn prefill_span_is_exactly_the_shared_wave_extent() {
        assert_eq!(parse(&[]).prefill_span_rows, 4096);
        assert_eq!(parse(&["--prefill-span-rows", "4096"]).prefill_span_rows, 4096);
        let mut args = Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--prefill-span-rows", "16384"]).unwrap().engine;
        assert!(resolve_prefill(&mut args, true).is_err());
    }

    #[test]
    fn solved_spark_selection_excludes_dense_and_local_layers_and_keeps_absolute_ids() {
        use cuteafd_loader_placement::{placement::ExpertHome, placement::LayerAssignment, placement::LayerMode};
        let mut cfg = GlmNextConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_flash_config(2)).unwrap();
        cfg.layers = 45;
        cfg.dense = (0..45).map(|layer| layer < 3).collect();
        let mut assignments = vec![LayerAssignment { mode: LayerMode::HeadSplit, experts: ExpertHome::Spark }; 45];
        for assigned in &mut assignments[3..24] { assigned.experts = ExpertHome::RtxTp2; }
        assert_eq!(admitted_spark_layers(&cfg, &assignments, false).unwrap(), (24..45).collect::<Vec<_>>());
        assert!(admitted_spark_layers(&cfg, &assignments, true).unwrap().is_empty());
        for assigned in &mut assignments[24..] { assigned.experts = ExpertHome::RtxWhole { gpu: 0 }; }
        assert!(admitted_spark_layers(&cfg, &assignments, false).unwrap().is_empty());
        assert!(admitted_spark_layers(&cfg, &assignments[..3], false).unwrap().is_empty());
        assignments[24].experts = ExpertHome::Spark;
        assignments[26].experts = ExpertHome::Spark;
        assert_eq!(admitted_spark_layers(&cfg, &assignments, false).unwrap(), vec![24, 26]);
        assert_eq!(admitted_expert_layers(&cfg, &assignments, ExpertHome::RtxTp2, false).unwrap(),
            (3..24).collect::<Vec<_>>());
        assert_eq!(admitted_expert_layers(&cfg, &assignments, ExpertHome::RtxWhole { gpu: 0 }, false).unwrap(),
            (25..45).filter(|&layer| layer != 26).collect::<Vec<_>>());
        for invalid in [&[24, 24][..], &[26, 24], &[2], &[45]] {
            assert!(validate_expert_layers(&cfg, 45, invalid).is_err());
        }
        assert!(validate_expert_layers(&cfg, 26, &[24, 26]).is_err());
        validate_expert_layers(&cfg, 45, &[24, 26]).unwrap();
        assignments.push(assignments[0]);
        assert!(admitted_spark_layers(&cfg, &assignments, false).is_err());
    }

    #[test]
    fn whole_push_inventory_follows_solved_owners_and_keeps_dense_only_ranks() -> Result<()> {
        use cuteafd_loader_placement::{placement::ExpertHome, placement::LayerAssignment, placement::LayerMode};
        let mut cfg = GlmNextConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_flash_config(8))?;
        cfg.dense = (0..8).map(|layer| layer < 3).collect();
        for (gpus, owner) in [(1, 0), (2, 0), (2, 1)] {
            let mut assignments = vec![LayerAssignment { mode: LayerMode::HeadSplit, experts: ExpertHome::Spark }; 8];
            for layer in [1, 3, 6] { assignments[layer].experts = ExpertHome::RtxWhole { gpu: owner }; }
            let selected = admitted_whole_layers(&cfg, &assignments, gpus, false)?;
            assert_eq!(selected.len(), gpus);
            for (rank, layers) in selected.iter().enumerate() {
                assert_eq!(layers.as_slice(), if rank == usize::from(owner) { &[3, 6][..] } else { &[] });
            }
            assert!(admitted_whole_layers(&cfg, &assignments, gpus, true)?.iter().all(Vec::is_empty));
            assignments[6].experts = ExpertHome::RtxWhole { gpu: gpus as u8 };
            assert!(admitted_whole_layers(&cfg, &assignments, gpus, false).is_err());
        }
        Ok(())
    }

    #[test]
    fn step_experts_ignore_empty_rtx_ranges() -> Result<()> {
        use cuteafd_loader_placement::{placement::AttentionPlacement, placement::ExpertHome, placement::ExpertRange, placement::FfnMode, placement::LayerAssignment, placement::LayerMode, placement::Placement, placement::PoolLimits};
        let mut cfg = GlmNextConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_flash_config(45))?;
        cfg.dense = (0..45).map(|layer| layer < 3).collect();
        // The small-budget NVFP4 placement retains one empty range per RTX GPU.
        let mut placement = Placement {
            pool_tokens: 1 << 20, pool_limits: PoolLimits(vec![]), attention_placement: AttentionPlacement::Heads,
            attention_by_kind: vec![], peer_row_bytes: 0, onboard_layers: 0, max_pool_tokens_no_onboard: None,
            layers: (0..45).map(|layer| LayerAssignment {
                mode: LayerMode::Whole { gpu: 0, ffn: FfnMode::Owner },
                experts: if cfg.dense[layer] { ExpertHome::Dense } else { ExpertHome::Spark },
            }).collect(),
            movables: vec![], expert_ranges: vec![ExpertRange { first: 3, layers: 0, peak_bytes: 0 }],
            residual: vec![], hops: vec![], tp2: None, draft_experts: None, items: vec![],
        };
        assert_eq!(admitted_step_experts(&cfg, &placement, false, true)?,
            engine::StepExperts { local_fp8: false, spark: true, tp2: false });
        // Local buffers follow actual layer homes, not the catalog's format alone.
        placement.layers[3].experts = ExpertHome::RtxWhole { gpu: 0 };
        placement.expert_ranges[0].layers = 1;
        assert_eq!(admitted_step_experts(&cfg, &placement, false, true)?,
            engine::StepExperts { local_fp8: true, spark: true, tp2: false });
        assert_eq!(admitted_step_experts(&cfg, &placement, false, false)?,
            engine::StepExperts { local_fp8: false, spark: true, tp2: false });
        placement.layers[3].experts = ExpertHome::RtxTp2;
        assert_eq!(admitted_step_experts(&cfg, &placement, false, true)?,
            engine::StepExperts { local_fp8: false, spark: true, tp2: true });
        assert_eq!(admitted_step_experts(&cfg, &placement, true, true)?,
            engine::StepExperts { local_fp8: false, spark: false, tp2: false });
        assert_eq!(admitted_step_experts(&cfg, &Placement { layers: placement.layers[..3].to_vec(), ..placement }, false, true)?,
            engine::StepExperts { local_fp8: false, spark: false, tp2: false });
        Ok(())
    }

    #[test]
    fn sparse_admission_partitions_backends_without_loading_gaps() -> Result<()> {
        use crate::shared::placement::layers::{BackendLayers, ExpertRouting};
        use cuteafd_loader_placement::{placement::ExpertHome, placement::LayerAssignment, placement::LayerMode};
        let mut cfg = GlmNextConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_flash_config(18))?;
        cfg.dense = (0..18).map(|layer| layer < 3).collect();
        let mut assignments = vec![LayerAssignment { mode: LayerMode::HeadSplit, experts: ExpertHome::Spark }; 18];
        let local_home = ExpertHome::RtxWhole { gpu: 0 };
        for layer in [3, 7] { assignments[layer].experts = local_home; }
        for layer in [13, 15] { assignments[layer].experts = ExpertHome::RtxTp2; }
        let local = admitted_expert_layers(&cfg, &assignments, local_home, false)?;
        let tp2 = admitted_expert_layers(&cfg, &assignments, ExpertHome::RtxTp2, false)?;
        let spark = admitted_spark_layers(&cfg, &assignments, false)?;
        assert_eq!(local, vec![3, 7]);
        assert_eq!(tp2, vec![13, 15]);
        assert_eq!(spark, vec![4, 5, 6, 8, 9, 10, 11, 12, 14, 16, 17]);
        let bind = |tp2: &[usize]| ExpertRouting::bind(&assignments, &cfg.dense, &[
            BackendLayers { home: local_home, layers: &local },
            BackendLayers { home: ExpertHome::RtxTp2, layers: tp2 },
            BackendLayers { home: ExpertHome::Spark, layers: &spark },
        ]);
        let routes = bind(&tp2)?;
        assert_ne!(routes.route(13), routes.route(14));
        assert_eq!(routes.route(13), routes.route(15));
        assert!(bind(&[13]).is_err());
        assert!(bind(&[13, 14, 15]).is_err());
        for home in [local_home, ExpertHome::RtxTp2, ExpertHome::Spark] {
            assert!(admitted_expert_layers(&cfg, &assignments, home, true)?.is_empty());
        }
        Ok(())
    }

    /// Local onboarding and Spark transports coexist: the admitted layer home selects each.
    #[test]
    fn only_spark_experts_have_transports_to_warm() {
        assert!(parse(&["--local-experts"]).peers.is_none());
        assert!(Parse::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--local-experts", "--peers", "127.0.0.1:19441"]).is_ok());
        let spark = parse(&SPARKS);
        assert_eq!((spark.peers.as_deref(), spark.local_experts, spark.prefill_rows), (Some(SPARKS[1]), false, 2752));
    }
}

#[derive(Debug, clap::Args)]
pub struct GoldenArgs {
    #[command(flatten)]
    pub engine: EngineArgs,
    /// Directory with tokens.bin, layerNN.bin and logits.bin from the family reference;
    /// token-only diagnostics also accept the published Flash fidelity dataset's quick windows.
    #[arg(long)]
    pub golden: PathBuf,
    /// Prefill only the first N tokens, then feed the rest through decode
    /// steps of --step-rows rows (teacher-forced), comparing their rows.
    #[arg(long)]
    pub prefill: Option<usize>,
    #[arg(long, default_value_t = 1)]
    pub step_rows: usize,
    /// Decode steps run speculatively (KDA state untouched, replay rows
    /// recorded) and then commit every row: the verify-by-replay path.
    #[arg(long)]
    pub spec_steps: bool,
    /// Feed each layer the golden output of the previous one (prefill only),
    /// so every layer's cosine measures that layer alone.
    #[arg(long)]
    pub teacher_force: bool,
    /// Score every prefill row's logits against the golden (mean NLL, top-1).
    #[arg(long)]
    pub nll: bool,
    /// With --nll: also write tokens.bin and every prefill row's logits.bin (F32) to this
    /// directory, a golden for A/B runs between builds or numerics (with --skip-experts).
    #[arg(long, hide = true)]
    pub save_logits: Option<PathBuf>,
    /// Decode steps compare logits only (no per-layer downloads; graphs run).
    #[arg(long)]
    pub logits_only: bool,
    /// After the comparison, time this many greedy single-row decode steps
    /// (no layer downloads) from the prefilled sequence.
    #[arg(long, default_value_t = 0)]
    pub bench_decode: usize,
    /// Time this many more prefills of the golden prompt on fresh sequences,
    /// without layer downloads. With --draft, run after draft/decode and retain
    /// the drafter and its exchange state between requests.
    #[arg(long, default_value_t = 0)]
    pub bench_prefill: usize,
    /// Prompt length of --bench-prefill (the golden tokens repeated), in
    /// chunks of the engine's prefill capacity; default the golden prompt up
    /// to one chunk.
    #[arg(long)]
    pub bench_prefill_tokens: Option<usize>,
    /// With --draft: run only the drafter on the golden taps (the layers'
    /// stream means) and compare with python/reference/families/glm5/dflash2/reference.py's
    /// output directory.
    #[arg(long)]
    pub draft_oracle: Option<PathBuf>,
    /// With --draft: replay the drafter alone on the golden taps, drafting
    /// after every token from this position on, BF16 and FP8 (acceptance
    /// against the text and the golden greedy picks, draft time).
    #[arg(long)]
    pub draft_replay: Option<usize>,
    /// With --draft: after the --prefill tokens, decode N greedy tokens one row
    /// per step, drafting before each, and report how many drafts the target
    /// reproduced (0: teacher-forced on tokens.bin, scoring against it).
    #[arg(long)]
    pub generate: Option<usize>,
    /// With --draft: the draft-kernel A/B. After --prefill tokens (default 1024), windows of N
    /// consecutive anchors draft in one step of N sequences (8N rows) under every --draft-head
    /// and --draft-linear setting the drafter admits (load it with --draft-linear w8a8 for all
    /// three linear modes), and each anchor alone, on the same teacher-forced contexts; prints the
    /// drafts kept as a prefix of the text, identical drafts and step times per setting. Anchors
    /// end at position 2048 (the ring's length).
    #[arg(long)]
    pub draft_modes: Option<usize>,
    /// Verify-by-replay check: after --prefill tokens, for every kept count k
    /// in 1..=N, require identical kept logits, KDA state, MLA rows and next
    /// decode when only the rejected suffix of the same N-row verify changes.
    /// Serial single-row differences are reported separately (kernel geometry
    /// may reorder floating point). Also check full commit against plain N-row
    /// verify, then time spec + commit from identical recurrent state.
    #[arg(long)]
    pub replay_check: Option<usize>,
    /// Run --replay-check through serving's captured graphs and padded row buckets,
    /// N may include copy-extension rows beyond the neural draft window.
    #[arg(long, requires = "replay_check")]
    pub replay_production: bool,
    /// Replay a one-request speculation JSONL trace round by round against serial decode.
    #[arg(long, requires = "replay_production")]
    pub replay_trace: Option<PathBuf>,
    /// Private per-round logits/state/MLA dumps for same-width placement diagnostics.
    #[arg(long, requires = "replay_trace")]
    pub replay_dump: Option<PathBuf>,
    /// Continue private dump diagnostics across serial-geometry differences, never a correctness PASS.
    #[arg(long, requires = "replay_dump")]
    pub replay_dump_continue: bool,
    /// Diagnostic full-device drain before drafter launches and context updates.
    #[arg(long, requires = "replay_trace")]
    pub replay_draft_sync: bool,
    /// Compare queued multi-chunk prefill and decode replay with a drained reference, byte-for-byte.
    #[arg(long)]
    pub upload_check: bool,
    /// Isolate one real routed-expert layer with --local-experts: compare a
    /// fixed first row across m1/m16/m80 packages and require that changing
    /// later inputs in the same row geometry cannot change it. No backbone
    /// weights or drafter load; this checks expert compute, not model KL.
    #[arg(long)]
    pub expert_row_check: Option<usize>,
    /// Dump fixed-token serial and --step-rows-wide layer outputs and router
    /// inputs to this directory, then report their full-vocabulary KL.
    #[arg(long)]
    pub geometry_trace: Option<PathBuf>,
    /// Time verify steps of 1..=N rows per sequence (C sequences, see
    /// --bench-sequences) after --prefill tokens: the step cost by rows.
    #[arg(long)]
    pub bench_verify: Option<usize>,
    #[arg(long, default_value_t = 1)]
    pub bench_sequences: usize,
    /// Prefix-cache restore check at token P: prefill the first P tokens (of --prefill, default
    /// all), capture their snapshot (shared units, the copied tail unit, the KDA state mark),
    /// restore it into a second sequence, continue both (prefill in --prefill-chunk rows, then
    /// --resume-decode greedy steps) and compare every layer's rows, the logits, the paged rows,
    /// the KDA state and the mark round trip byte for byte (a restore must be exact).
    #[arg(long)]
    pub resume_at: Option<usize>,
    /// Prefill chunk rows of --resume-at (default the engine's prefill rows).
    #[arg(long)]
    pub prefill_chunk: Option<usize>,
    #[arg(long, default_value_t = 4)]
    pub resume_decode: usize,
    /// With --resume-at: prefill the second sequence cold on its own pages instead of
    /// restoring it (the floor: what page placement alone changes).
    #[arg(long, hide = true)]
    pub resume_cold: bool,
    /// --resume-at attempts on fresh sequences (all must be byte-identical).
    #[arg(long, default_value_t = 1)]
    pub resume_repeat: usize,
    /// Diagnostic for --resume-at with --prefix-marks pool: fill the reserved unit 0's first MLA
    /// record with 0xFF in every MLA layer before the continuations and report the non-finite
    /// logits instead of failing on them (non-zero: a kernel reads that record for masked
    /// candidates).
    #[arg(long, hide = true, requires = "resume_at")]
    pub resume_poison_unit0: bool,
    /// Compare executor N=1 and the admitted depth at identical cuts, including recycled slots:
    /// every row's logits, KDA state and paged bytes must be identical.
    #[arg(long)]
    pub unit_check: bool,
    /// Packed prefill against each sequence's own pass: N (2 to 10) sequences of mixed lengths cut
    /// from the golden prompt (the last resumed past the dense context) in one packed pass and
    /// each in its own pass; every sequence's last-row logits, KDA state and paged bytes must be
    /// identical. One GPU, every layer.
    #[arg(long)]
    pub packed_check: Option<usize>,
    /// Token I/O gate after the golden prompt (--prefill N truncates it), then
    /// stop: the resident embedding table against the shard, device against
    /// host greedy selection over this many decode steps, and device against
    /// host sampling.
    #[arg(long)]
    pub token_check: Option<usize>,
}

#[cfg(test)]
mod prefill_plan_tests {
    use super::{
        admit_glmf_with_local_fallback, build_glmf_admission_inputs, engine, fp8, resolve_prefill,
        EngineArgs,
    };
    use anyhow::Result;
    use clap::Parser;
    use cuteafd_loader_glm5_flash::{
        families::glm5_flash::{resident, GlmNextConfig},
        placement::families::glm5_flash as glmf,
        plan::testing::glm5_flash_vision_tensors,
        serving_capacity::{
            glmf_manifest_scratch, glmf_step_scratch, glmf_table_pages, GlmfScratchOptions,
            GlmfStepShape,
        },
    };
    use cuteafd_loader_placement::{
        placement::{self, Baseline, OnboardSetting},
        plan::{checkpoint::Checkpoint, testing},
        serving_capacity::prefill_waves::PrefillError,
    };
    use cuteafd_loader_plan::plan::{
        deployment::{DeploymentOptions, DeploymentSpec},
        encoder::EncoderKind,
        layout::LayoutOptions,
        testing::{plan_with_families, SimulatedHost},
        ExpertPlacement, MediaMode, PlanOptions,
    };
    use serde_json::json;

    fn plan_glmf(snapshot: &std::path::Path, options: &PlanOptions) -> cuteafd_loader_plan::plan::PlanReport {
        plan_with_families(snapshot, options, cuteafd_loader_glm5_flash::FAMILIES).unwrap()
    }

    #[derive(Parser)]
    struct Parse {
        #[command(flatten)]
        engine: EngineArgs,
    }

    #[test]
    fn fitq2_startup_prices_only_resident_bf16_heads_as_blas() -> Result<()> {
        use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::{generate_dense_checkpoint, store_head};
        use cuteafd_loader_placement::{placement::planner::serving::BlasHead, plan::checkpoint::{CheckpointView, CoreView}};
        for decoded in [None, Some(false), Some(true)] {
            let dir = tempfile::tempdir()?;
            generate_dense_checkpoint(dir.path())?;
            if let Some(encoded) = decoded { store_head(dir.path(), encoded); }
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            for (mode, blas) in [("tensor", BlasHead::TensorLt), ("exact", BlasHead::Gemm)] {
                let mut args = Parse::try_parse_from(["test", "--snapshot", dir.path().to_str().unwrap(),
                    "--native-lib", "/native", "--split-device", "1", "--fp8-head", "packed", "--target-head", mode])?.engine;
                super::normalize_checkpoint_head(&mut args, &view, &Default::default());
                super::check_options(&args)?;
                assert_eq!(super::fitq2::runtime::blas_head(&args, &view),
                    if decoded.is_some() { blas } else { BlasHead::Native });
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_warning_matches_plan_after_launch_resolves_auto() -> Result<()> {
        use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::{
            generate_dense_checkpoint, serving_warning, set_activation_block,
        };
        use cuteafd_loader_placement::plan::{checkpoint::{CheckpointView, CoreView}, fitq_decode, fitq_prefill};
        let dir = tempfile::tempdir()?;
        generate_dense_checkpoint(dir.path())?;
        let mut args = Parse::try_parse_from(["test", "--snapshot", dir.path().to_str().unwrap(),
            "--native-lib", "/native", "--split-device", "1", "--local-experts",
            "--decode-rows", "64", "--exl3-prefill", "auto", "--exl3-decode", "auto"])?.engine;
        // Without INT8 blocks `auto` asks for no programs. With them the whole package answers (`DecodeKit::settle`).
        for (block, prefill, asked) in [(128.into(), fitq_prefill::Request::Auto, &[fitq_decode::Request::EXACT][..]),
            (64.into(), fitq_prefill::Request::Exact, &[fitq_decode::Request::AUTO, fitq_decode::Request::EXACT]),
            (serde_json::Value::Null, fitq_prefill::Request::Exact, &[fitq_decode::Request::AUTO, fitq_decode::Request::EXACT])] {
            set_activation_block(dir.path(), Some(block))?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let manifest = view.fitq2().unwrap();
            let planned = serving_warning(manifest, 2, 0, 64, prefill, fitq_decode::Decode::EXACT);
            assert!(planned.format().starts_with("[UNQUALIFIED_WORK] area=fitq2_serving family=glm5_flash "));
            assert_eq!(planned.cell, format!("2xRTX+0xSpark/weights={}/rows=64/prefill={prefill}/decode=exact",
                manifest.weights_sha256));
            for &decode in asked {
                args.fitq_decode = decode;
                assert_eq!(super::serve::fitq2_serving_warning(&args, &view, 0)?, planned);
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_public_startup_requires_all_experts_on_two_cards_or_sparks_beside_one() -> Result<()> {
        let dir = tempfile::tempdir()?;
        cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::generate_dense_checkpoint(dir.path())?;
        let mut args = Parse::try_parse_from(["test", "--snapshot", dir.path().to_str().unwrap(),
            "--native-lib", "/native", "--split-device", "1"])?.engine;
        let refusal = |args: &EngineArgs| super::serve::open_serving(args, false).err().unwrap().to_string();
        assert!(refusal(&args).contains("requires all its experts"));
        args.local_experts = true;
        let sparks = EngineArgs { local_experts: false, peers: Some("127.0.0.1:1".into()), ..args.clone() };
        let one_card = EngineArgs { split_device: None, ..sparks.clone() };
        for args in [&args, &sparks, &one_card] {
            assert!(super::serve::open_serving(args, true).err().unwrap().to_string().contains("vision tower on a card"));
            assert!(!["requires all its experts", "TP2 target"].iter().any(|named| refusal(args).contains(named)));
        }
        // The same with a drafter, on both cards or on the first.
        let draft = tempfile::tempdir()?;
        cuteafd_loader_glm5_flash::plan::testing::write_dflash2(draft.path(), 8192);
        for (drafter, tp2_dflash) in [(None, false), (Some(draft.path().to_owned()), true), (Some(draft.path().to_owned()), false)] {
            let args = EngineArgs { draft: drafter, tp2_dflash, ..args.clone() };
            assert!(refusal(&EngineArgs { skip_experts: true, ..args.clone() }).contains("TP2 target"));
            assert!(refusal(&EngineArgs { decode_graphs: false, ..args.clone() }).contains("decode graphs"));
            assert!(refusal(&EngineArgs { split_device: None, ..args.clone() }).contains("TP2 target"));
            let mut host = args;
            host.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Host;
            assert!(refusal(&host).contains("GPU embedding"));
        }
        args.decode_rows = cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting::explicit(128);
        for block in [64.into(), serde_json::Value::Null] {
            cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::set_activation_block(dir.path(), Some(block))?;
            for (prefill, decode) in [("auto", "int8"), ("core:int8", "exact")] {
                args.fitq_prefill = prefill.parse().unwrap();
                args.fitq_decode = decode.parse().unwrap();
                let error = refusal(&args);
                assert!(error.contains("a8_block_size=128"), "{error}");
            }
        }
        args.split_device = None;
        assert!(refusal(&args).contains("TP2 target"));
        Ok(())
    }

    pub(super) fn build_k4_glmf_fixture(m4096_scratch_bytes: u64) -> (tempfile::TempDir, std::path::PathBuf, serde_json::Value) {
        let mut cfg = testing::glm5_flash_config(45);
        cfg["text_config"]["layer_types"] = json!((0..45).map(|l|
            if l % 4 == 3 { "deepseek_sparse_attention" } else { "linear_attention" }).collect::<Vec<_>>());
        cfg["text_config"]["mlp_layer_types"] = json!((0..45).map(|l| if l < 3 { "dense" } else { "sparse" }).collect::<Vec<_>>());
        cfg["quantization_config"] = json!({"quant_method":"exl3","format":"exl3","checkpoint_format":"exl3","bits":4.0});
        cfg["vision_config"] = json!({"depth":24,"hidden_size":1024,"intermediate_size":4096,
            "num_heads":16,"out_hidden_size":4096,"patch_size":14,"temporal_patch_size":2,
            "spatial_merge_size":2,"projection_intermediate_size":10240,"in_channels":3,
            "attention_bias":true,"hidden_act":"silu","rms_norm_eps":1e-5,"swiglu_limit":10.0});
        let mut tensors: Vec<_> = cuteafd_loader_glm5_flash::plan::testing::glm5_flash_tensors(&cfg).into_iter()
            .filter(|(name, ..)| !name.contains(".mlp.experts.")).collect();
        for layer in 3..45 {
            for expert in 0..288 {
                let stem = format!("model.language_model.layers.{layer}.mlp.experts.{expert}");
                tensors.extend(testing::exl3(&format!("{stem}.gate_proj"), 2048, 4096, 4));
                tensors.extend(testing::exl3(&format!("{stem}.up_proj"), 2048, 4096, 4));
                tensors.extend(testing::exl3(&format!("{stem}.down_proj"), 4096, 2048, 4));
            }
        }
        tensors.extend(glm5_flash_vision_tensors());
        let dir = tempfile::tempdir().unwrap();
        testing::write_snapshot(dir.path(), &cfg, &tensors, None);
        let manifest = testing::write_glm5_flash_workspaces(dir.path());
        let mut manifest_json: serde_json::Value = serde_json::from_slice(&std::fs::read(&manifest).unwrap()).unwrap();
        let programs = manifest_json["programs"].as_array_mut().unwrap();
        for name in [
            "glmf_scored_index_topk_decode_m64", "glmf_dsa_candidate_merge",
            "glmf_lse_combine2", "glmf_paged_staging_gather_kv",
            "glmf_paged_staging_gather_index", "glmf_index_expand_owned",
            "glmf2_kda_commit_c", "glmf_index_producer_c_m64", "glmf_index_producer_c_m4096",
            "glmf_sparse_mla_partial_h0_s1_m64", "glmf_sparse_mla_partial_h32_s1_m64",
        ] {
            programs.push(json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 4096}}));
        }
        std::fs::write(&manifest, manifest_json.to_string()).unwrap();
        for tp in [1usize, 2] {
            for capacity in placement::inventory::exl3_capacities(4096) {
                let pkg = dir.path().join(format!("share/exl3/exl3-glmf-k34/rtx-tp{tp}/m{capacity}"));
                std::fs::create_dir_all(&pkg).unwrap();
                let scratch_bytes = if capacity == 4096 { m4096_scratch_bytes } else { capacity * 64 };
                std::fs::write(pkg.join("v41_exl3.json"), json!({
                    "hidden": 4096, "intermediate": 2048 / tp, "experts": 288, "capacity": capacity,
                    "input_format": "e4m3_k32", "trellis_lut": {"bytes": 32},
                    "buffers": {
                        "scratch": {"bytes": scratch_bytes, "allocation": "scratch", "dtype": "f32", "zero_on_create": false},
                        "state": {"bytes": 256, "allocation": "state", "dtype": "i32", "zero_on_create": true}
                    }
                }).to_string()).unwrap();
            }
        }
        (dir, manifest, manifest_json)
    }

    /// A two-layer checkpoint with official FP8 (`None`) or EXL3 K4 routed experts of `codebook`.
    fn write_routed_snapshot(codebook: Option<&str>) -> Result<tempfile::TempDir> {
        let mut cfg = testing::glm5_flash_config(2);
        let mut tensors = cuteafd_loader_glm5_flash::plan::testing::glm5_flash_tensors(&cfg);
        if let Some(codebook) = codebook {
            cfg["quantization_config"] = json!({"quant_method": "exl3", "version": "0.0.43", "bits": 4, "head_bits": 16,
                "codebook": codebook, "scope": "glm53_routed_experts_only", "non_routed_dtype_policy": "official_source_native",
                "serving_reader_qualified": false});
            tensors.retain(|(name, ..)| !name.contains(".mlp.experts."));
            for expert in 0..288 {
                for (proj, n, k) in [("gate_proj", 2048, 4096), ("up_proj", 2048, 4096), ("down_proj", 4096, 2048)] {
                    let stem = format!("model.language_model.layers.1.mlp.experts.{expert}.{proj}");
                    tensors.extend(testing::exl3_codebook(&stem, n, k, 4, codebook));
                }
            }
        }
        let dir = tempfile::tempdir()?;
        testing::write_snapshot(dir.path(), &cfg, &tensors, None);
        Ok(dir)
    }

    /// The plan and engine resolve EXL3_PREFILL from the same RTX package (#898). MUL1 packages ship all,
    /// none or only some int8 programs. MCG stays exact. Both sides agree on workspace or refuse.
    /// GLM Flash MUL1 stays at 16 bits under auto even with a complete INT8 package.
    #[test]
    fn plan_and_engine_read_exl3_prefill_from_the_same_package() -> Result<()> {
        use anyhow::Context as _;
        use cuteafd_loader_placement::plan::{checkpoint::{CheckpointView, CoreView}, fitq_prefill::Policy};
        use crate::shared::experts::{exl3::{aot_layout_directory_for, execution::Exl3Prefill, local::LocalExperts}, rtx::exl3::Exl3Tp2};
        cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH).map_err(|g| anyhow::anyhow!("{g:?}"))?;
        for (codebook, a8) in [("mul1", "all"), ("mul1", "none"), ("mul1", "some"), ("mcg", "none")] {
            let dir = write_routed_snapshot(Some(codebook))?;
            let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(
                &CheckpointView::select(dir.path(), CoreView::Original)?, cuteafd_loader_glm5_flash::FAMILIES)?;
            let exl3 = catalog.exl3().context("EXL3 experts")?;
            let share = dir.path().join("share");
            let (native_lib, manifest) = (share.join("native.so"), share.join("PROGRAMS.json"));
            for tp in [1u64, 2] {
                let package = aot_layout_directory_for(&native_lib, exl3.decoder_tiers(), exl3.codebook(), &format!("rtx-tp{tp}"));
                for capacity in placement::inventory::exl3_capacities(4096) {
                    for int8 in [false, true] {
                        if int8 && (capacity <= 128 || a8 == "none" || (a8 == "some" && capacity > 256)) { continue; }
                        let export = package.join(format!("m{capacity}{}", if int8 { "-a8" } else { "" }));
                        std::fs::create_dir_all(&export)?;
                        let mut value = json!({"hidden": 4096, "intermediate": 2048 / tp, "experts": 288, "capacity": capacity,
                            "bits": exl3.decoder_tiers(), "decode_capacity": capacity <= 128, "tile": [64, 128, 64, 128], "input_format": "e4m3_k32",
                            "trellis_lut": {"bytes": 32}, "buffers": {
                                "scratch": {"bytes": capacity * if int8 { 4096 } else { 16384 }, "allocation": "scratch", "dtype": "f32", "zero_on_create": false},
                                "state": {"bytes": 256, "allocation": "state", "dtype": "i32", "zero_on_create": true}}});
                        if codebook == "mul1" { value["codebook"] = json!(codebook); }
                        if int8 {
                            value["activations"] = json!("a8");
                            value["a8_form"] = json!(cuteafd_loader_placement::plan::fitq_prefill::MUL1_A8_FORM);
                        }
                        std::fs::write(export.join("v41_exl3.json"), value.to_string())?;
                    }
                }
            }
            std::fs::write(&manifest, json!({"programs": []}).to_string())?;
            for mode in ["auto", "int8", "exact"] {
                let args = Parse::try_parse_from(["test", "--snapshot", dir.path().to_str().context("path")?, "--native-lib",
                    native_lib.to_str().context("path")?, "--manifest", manifest.to_str().context("path")?, "--exl3-prefill", mode])?.engine;
                let runs = match (codebook, a8, mode) {
                    ("mul1", "all", "int8") => Some(Policy::Int8),
                    (_, _, "int8") => None,
                    _ => Some(Policy::Exact),
                };
                let label = format!("{codebook} with {a8} int8 programs, {mode}");
                for tp in [1usize, 2] {
                    let planned = glmf::expert_workspace_for(&catalog, Some(&manifest), 4096, tp, args.fitq_prefill);
                    // The engine's own sizing of the exports it binds, at the mode it resolves.
                    let bound = super::rtx_prefill(&args, &catalog, tp).and_then(|policy| Ok((policy, if tp == 2 {
                        let package = aot_layout_directory_for(&native_lib, exl3.decoder_tiers(), exl3.codebook(), "rtx-tp2");
                        Exl3Tp2::workspace_bytes_for(&package, 4096, 4096, Exl3Prefill::from(policy))? as u64
                    } else {
                        let budget = 64usize << 30;
                        let (_, weights) = LocalExperts::exl3_selections(&native_lib, &catalog, 0, &[], 4096, budget, policy)?
                            .context("no whole-layer package")?;
                        (budget - weights) as u64
                    })));
                    match runs {
                        None => {
                            let (planned, bound) = (format!("{:#}", planned.unwrap_err()), format!("{:#}", bound.unwrap_err()));
                            assert!(planned.contains("EXL3_PREFILL") && (bound.contains("EXL3_PREFILL") || bound.contains("-a8")), "{label}, {tp} RTX: {planned}; {bound}");
                        }
                        Some(runs) => {
                            let (policy, bound) = bound.with_context(|| label.clone())?;
                            // For whole layers the plan counts the routed output in F32, the engine in BF16.
                            let output = if tp == 1 { 4096 * 4096 * 2 } else { 0 };
                            assert_eq!((policy, planned.with_context(|| label.clone())?), (runs, bound + output), "{label}, {tp} RTX");
                            // With nothing set the reported setting is its own default, so it is no changed option.
                            let reported = super::reported_prefill(&args, &Default::default(), Some(&catalog), Some(tp), false)?;
                            assert_eq!(reported.0, runs.to_string(), "{label}, {tp} RTX");
                            assert_eq!(reported.1, "exact", "{label}, {tp} RTX");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Official FP8 and MCG Spark admissions keep their original wire format (#830).
    #[test]
    fn fp8_and_mcg_never_seal_a_fitq_routed_prefill() -> Result<()> {
        use anyhow::Context as _;
        use cuteafd_loader_placement::{placement::SparkWorkingSet, plan::{checkpoint::{CheckpointView, CoreView}, fitq_prefill::Policy}};
        use cuteafd_transport::worker_selection::{ModelAdmission, WorkerSelection};
        for codebook in [None, Some("mcg")] {
            let dir = write_routed_snapshot(codebook)?;
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(
                &view, cuteafd_loader_glm5_flash::FAMILIES)?;
            assert_eq!(catalog.exl3().map(|exl3| exl3.codebook().marker()), codebook);
            for mode in [Policy::Int8, Policy::Exact] {
                let snapshot = dir.path().to_str().context("snapshot path")?;
                let args = Parse::try_parse_from(["test", "--snapshot", snapshot, "--native-lib", "/native",
                    "--exl3-prefill", &mode.to_string()])?.engine;
                let model = ModelAdmission::new(vec![cuteafd_core::SparkEndpoint { ring_depth: None, capacity: 2048,
                    ingress: cuteafd_core::SparkIngress::Fp8K32, partial_reply_bytes: None }],
                    crate::shared::placement::spark_rings(64 << 20)?,
                    cuteafd_loader_plan::plan::spark_executions::admit_family("glm5_flash",
                        &cuteafd_core::EXL3_CAPACITIES, None, 2048, 4)?)?;
                let admission = super::plan_spark_admission(&args, &view, cuteafd_core::ExpertGeometry::GLM5_FLASH, &catalog,
                    &SparkWorkingSet::default(), 2, model);
                if mode == Policy::Int8 {
                    let error = format!("{:#}", admission.err().context("int8 without int8 programs")?);
                    assert!(error.contains("EXL3_PREFILL=int8 needs int8 prefill programs"), "{error}");
                    continue;
                }
                let admission = admission?;
                let wire = serde_json::to_string(admission.selection_for_test())?;
                assert!(!wire.contains("fitq_prefill"), "{codebook:?} {mode}");
                assert_eq!(serde_json::from_str::<WorkerSelection>(&wire)?.fitq_prefill(), None, "{codebook:?}");
            }
        }
        Ok(())
    }

    fn run_engine_prefill(deployment: &DeploymentSpec<'_>, onboard_arg: Option<&str>) -> Result<EngineArgs> {
        let mut argv = vec![
            "test".to_string(),
            "--snapshot".into(), "/checkpoint".into(),
            "--native-lib".into(), "/native".into(),
            "--split-device".into(), "1".into(),
            "--prefill-rows".into(), deployment.prefill_unit_rows.to_string(),
            "--prefill-waves".into(), deployment.prefill_waves.to_string(),
            "--prefill-span-rows".into(), deployment.prefill_span_rows.to_string(),
        ];
        if !deployment.peers.is_empty() {
            argv.push("--peers".into());
            argv.push(deployment.peers.join(","));
        }
        if let Some(onboard) = onboard_arg {
            argv.push("--rtx-expert-layers".into());
            argv.push(onboard.into());
        }
        let mut args = Parse::try_parse_from(argv).unwrap().engine;
        resolve_prefill(&mut args, true)?;
        Ok(args)
    }

    fn run_engine_shared_admission_with_spark_candidates(
        snapshot: &std::path::Path,
        manifest: &std::path::Path,
        manifest_json: &serde_json::Value,
        engine_args: &EngineArgs,
        spark_caps: Vec<u64>,
        spark_candidates: Vec<Vec<u64>>,
    ) -> Result<glmf::admission::AdmittedGlmf, placement::planner::Refusal> {
        let checkpoint = Checkpoint::open(snapshot).unwrap();
        let cfg = GlmNextConfig::from_hf(&checkpoint.config).unwrap();
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(snapshot, cuteafd_loader_glm5_flash::FAMILIES).unwrap();
        let spark_ranks = engine_args.peers.as_deref().map_or(0, |p| p.split(',').filter(|s| !s.is_empty()).count());
        let lanes = engine_args.prefill_waves;
        let rows = engine_args.prefill_rows as u64;
        let lookup = glmf_manifest_scratch(manifest_json);
        let scratch = GlmfScratchOptions { split: true, index_compact: true, ..Default::default() };
        let decode = glmf_step_scratch(&lookup, &cfg, scratch, 64, true).unwrap();
        let prefill = glmf_step_scratch(&lookup, &cfg, scratch, rows, false).unwrap();
        let (table_pages, table_pool_pages) = glmf_table_pages(131_072);
        let shape = GlmfStepShape {
            lead: true, split: true, local_experts: false, tp2_experts: true,
            spark: spark_ranks > 0, partial_bytes: 2, output_shard: false,
            table_pages, table_pool_pages,
        };
        let attention = glmf::manifest_context_rows(manifest_json, 64).unwrap();
        let resident = resident::resident_weights_placed(
            &checkpoint, &cfg, cfg.layers, 2, Default::default(), attention.mode, 0,
        ).unwrap();
        let tp2_ws = glmf::expert_workspace(&catalog, Some(manifest), rows.max(64), 2).unwrap();
        let mut args = engine_args.clone();
        args.max_context = 131_072;
        args.slots = 16;
        args.index_cache = engine::IndexCache::Compact;
        args.kda_fp8 = fp8::KdaFp8::Off;
        let inputs = build_glmf_admission_inputs(
            &args, &cfg, None, cfg.layers, spark_ranks == 0,
            placement::planner::Context::resolve(131_072, None), attention,
            engine::IndexCache::Compact, 16,
            vec![(placement::inventory::PRO_TOTAL_BYTES, Baseline::Planned {
                context_bytes: placement::ArchContext::coordinator(placement::inventory::PRO_TOTAL_BYTES, None).context_bytes,
                loaded_bytes: 0,
            }); 2],
            vec![0; 2], Default::default(), placement::planner::serving::BlasHead::TensorLt,
            resident,
            glmf::step_workspace_demands(&cfg, lanes, rows, 64, shape, decode, prefill),
            glmf::step_workspace_demands(&cfg, lanes, rows, 64, GlmfStepShape { spark: false, ..shape }, decode, prefill),
            glmf::expert_costs(&catalog, true).unwrap(),
            0, [tp2_ws; 2], 0, Default::default(), vec![0; 2], None, None,
        ).map_err(|e| placement::planner::Refusal::InvalidFact(e.to_string()))?;
        let mut process = glmf::admission::ProcessOwners::new(
            SimulatedHost::raptor().host_ram, 8 << 30,
        ).with_spark_capacities(spark_caps);
        assert_eq!(glmf::admission::host_geometry_before_weights(&inputs)?,
            glmf::admission::host_geometry(&inputs)?);
        process.spark_candidates = spark_candidates;
        process.target(&checkpoint, &inputs).unwrap();
        process.serving(&inputs, 0, 0, 0, 0).unwrap();
        process.spark_link(&inputs, checkpoint.spark_input_is_bf16()).unwrap();
        glmf::admission::prepare(&inputs, 188, true, process)?.admit()
    }

    fn run_engine_shared_admission(
        snapshot: &std::path::Path,
        manifest: &std::path::Path,
        manifest_json: &serde_json::Value,
        engine_args: &EngineArgs,
    ) -> Result<glmf::admission::AdmittedGlmf, placement::planner::Refusal> {
        run_engine_shared_admission_with_spark_candidates(
            snapshot, manifest, manifest_json, engine_args,
            cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes(),
            Vec::new(),
        )
    }

    /// Item #840 Plan == Engine contract: pass the exact deployment shape planned by
    /// `cuteafd_loader::plan::plan` into GLM Flash's `resolve_prefill` and shared admission:
    /// 1. 2 RTX + 2 Sparks + VISION=auto + RTX_EXPERT_LAYERS unset -> `1 x 4096` accepted by engine.
    /// 2. Explicit `RTX_EXPERT_LAYERS=42` with Vision Sparks (N1): local step workspace,
    ///    `local_tp2_exl3` on 2 RTX, and exact RTX items/KV parity with 0-Spark local plan.
    /// 3. `Auto + PREFILL_WAVES=3` (I1/I2): feasible cell runs with remote Spark experts (`41` on RTX),
    ///    and engine shared admission solves the exact same `41` onboarded layers.
    /// 4. Explicit `RTX_EXPERT_LAYERS=42 + PREFILL_WAVES=3`: refused with cause & remedy in both.
    /// 5. Controls `RTX_EXPERT_LAYERS=0` and `RTX_EXPERT_LAYERS=21`: `3 x 2752` accepted by engine.
    #[test]
    fn planned_840_local_and_control_layouts_match_engine_resolve_prefill() {
        let (dir, manifest, manifest_json) = build_k4_glmf_fixture(4096 * 64);
        let plan_input = testing::within_cpu_limit(testing::PLAN_CPU_LIMIT, "open", || {
            cuteafd_loader_plan::plan::PlanInput::open_with_families(
                dir.path(),
                cuteafd_loader_glm5_flash::FAMILIES,
            )
        }).unwrap();
        let plan = |opts: &PlanOptions| {
            testing::within_cpu_limit(testing::PLAN_CPU_LIMIT, "plan", || plan_input.plan(opts)).unwrap()
        };
        let base = PlanOptions {
            placement: ExpertPlacement::Sparks { ranks: 2 },
            vision: MediaMode::Auto,
            audio: MediaMode::Auto,
            layout: Some(LayoutOptions {
                rtx_bytes: vec![placement::inventory::PRO_TOTAL_BYTES; 2],
                head_split: true,
                host_memory: Some(SimulatedHost::raptor().host_ram),
                workspace_manifest: Some(manifest.clone()),
                drafter_bytes: 256 << 20,
                pool_tokens: None,
                onboard: None,
                ..Default::default()
            }),
            ..Default::default()
        };
        let peers = vec!["127.0.0.1:19441".to_string(), "127.0.0.1:19442".to_string()];
        let deploy_opts = DeploymentOptions { rtx_gpus: 2, peers: peers.clone(), ..Default::default() };

        // 1. Exact #840: all 42 layers onboard, 1 Vision-only Spark, 0 expert peers -> 1 x 4096.
        let report = plan(&base);
        assert!(report.executable(), "{}", cuteafd_loader_plan::plan::render(&report));
        assert_eq!(report.onboard_layers, Some(42));
        assert_eq!(report.spark_expert_world(), 0);
        assert_eq!(report.encoder.as_ref().map(|e| &e.kind), Some(&EncoderKind::Spark { rank: 0 }));
        let deployment = DeploymentSpec::from_report(&report, &deploy_opts).unwrap();
        assert_eq!((deployment.spark_expert_world, deployment.spark_ranks), (0, 1));
        assert!(deployment.peers.is_empty());
        assert_eq!((deployment.prefill_unit_rows, deployment.prefill_waves, deployment.prefill_span_rows), (4096, 1, 4096));
        let engine_args = run_engine_prefill(&deployment, None).expect("engine must accept planned #840 shape");
        assert_eq!((engine_args.prefill_rows, engine_args.prefill_waves, engine_args.prefill_span_rows), (4096, 1, 4096));

        // 2. N1: explicit RTX_EXPERT_LAYERS=42 with Vision Sparks uses local `expert_world == 0`,
        //    `local_tp2_exl3` on 2 RTX, local step workspaces, and exact RTX items/KV parity with 0-Spark local.
        let mut explicit_all_opts = base.clone();
        explicit_all_opts.layout.as_mut().unwrap().onboard = Some(OnboardSetting::Layers(42));
        let explicit_all = plan(&explicit_all_opts);
        assert!(explicit_all.executable(), "{}", cuteafd_loader_plan::plan::render(&explicit_all));
        assert_eq!((explicit_all.onboard_layers, explicit_all.spark_expert_world()), (Some(42), 0));
        assert_eq!(explicit_all.encoder.as_ref().map(|e| &e.kind), Some(&EncoderKind::Spark { rank: 0 }));
        assert_eq!(
            (explicit_all.prefill_unit_rows, explicit_all.prefill_waves, explicit_all.prefill_span_rows, explicit_all.prefill_transports),
            (Some(4096), Some(1), Some(4096), Some(0))
        );
        let local_only = plan(&PlanOptions {
            placement: ExpertPlacement::Local,
            vision: MediaMode::Off,
            ..base.clone()
        });
        assert!(local_only.executable(), "{}", cuteafd_loader_plan::plan::render(&local_only));
        assert_eq!(explicit_all.solver_placement.as_ref().unwrap().pool_tokens,
            local_only.solver_placement.as_ref().unwrap().pool_tokens);
        assert_eq!(explicit_all.solver_placement.as_ref().unwrap().items,
            local_only.solver_placement.as_ref().unwrap().items);

        // 3. I1/I2: Auto + PREFILL_WAVES=3 with Sparks is feasible: planner AND engine shared
        //    admission both exclude all-onboarded (`42`) and solve `onboard_layers == 41`.
        let mut auto_3w = base.clone();
        auto_3w.layout.as_mut().unwrap().prefill_lanes = 3;
        auto_3w.layout.as_mut().unwrap().prefill_waves = 3;
        let auto_3w_report = plan(&auto_3w);
        assert!(auto_3w_report.executable(), "auto+3w: {}", cuteafd_loader_plan::plan::render(&auto_3w_report));
        assert_eq!((auto_3w_report.onboard_layers, auto_3w_report.spark_expert_world()), (Some(41), 2));
        let auto_3w_deploy = DeploymentSpec::from_report(&auto_3w_report, &deploy_opts).unwrap();
        assert_eq!((auto_3w_deploy.spark_expert_world, auto_3w_deploy.peers.len()), (2, 2));
        assert_eq!((auto_3w_deploy.prefill_unit_rows, auto_3w_deploy.prefill_waves, auto_3w_deploy.prefill_span_rows),
            (2752, 3, 8256));
        let engine_auto_3w = run_engine_prefill(&auto_3w_deploy, None).expect("engine must accept Auto+3w deployment");
        let engine_admitted = run_engine_shared_admission(dir.path(), &manifest, &manifest_json, &engine_auto_3w)
            .expect("engine shared admission must accept Auto+3w");
        assert_eq!(engine_admitted.placement.onboard_layers, 41);
        assert_eq!(engine_admitted.working.spark_ranks, 2);
        assert_eq!(engine_admitted.working.spark_layers.len(), 1);

        // 4. Explicit infeasible override: RTX_EXPERT_LAYERS=42 + PREFILL_WAVES=3 refuses with
        //    cause & remedy in both planner and engine.
        let mut bad_all = base.clone();
        bad_all.layout.as_mut().unwrap().onboard = Some(OnboardSetting::Layers(42));
        bad_all.layout.as_mut().unwrap().prefill_lanes = 3;
        bad_all.layout.as_mut().unwrap().prefill_waves = 3;
        let refused = plan(&bad_all);
        assert!(!refused.placement_supported && !refused.executable(), "{:?}", refused.hints);
        assert!(
            refused.hints.iter().any(|h| h.what.contains("unsupported prefill shape: 3 waves")
                && h.what.contains("executor supports at most 1 waves x 4096 rows")
                && h.what.contains("all 42 routed layers are onboarded")
                && h.how.contains("RTX_EXPERT_LAYERS") && h.how.contains("PREFILL_WAVES=1")),
            "{:?}", refused.hints
        );
        let mut engine_bad = Parse::try_parse_from([
            "test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--split-device", "1", "--prefill-rows", "2752", "--prefill-waves", "3",
        ]).unwrap().engine;
        let err = resolve_prefill(&mut engine_bad, true).unwrap_err();
        assert_eq!(
            err.downcast_ref::<PrefillError>(),
            Some(&PrefillError::ExecutorCapacity { unit_rows: 2752, waves: 3, max_unit_rows: 4096, max_waves: 1 })
        );
        // Even if `--peers` are passed directly with `--rtx-expert-layers 42 --prefill-waves 3`,
        // engine shared admission refuses with the same cause and remedy.
        let engine_all_peers = run_engine_prefill(&auto_3w_deploy, Some("42")).unwrap();
        let err = run_engine_shared_admission(dir.path(), &manifest, &manifest_json, &engine_all_peers)
            .err().unwrap().to_string();
        assert!(err.contains("unsupported prefill shape: 3 waves")
            && err.contains("all 42 routed layers are onboarded")
            && err.contains("RTX_EXPERT_LAYERS"), "{err}");

        // 5. Controls: RTX_EXPERT_LAYERS=0 and RTX_EXPERT_LAYERS=21 -> 2 expert peers, 3 x 2752 accepted.
        for layers in [0usize, 21] {
            let mut control = base.clone();
            control.layout.as_mut().unwrap().onboard = Some(OnboardSetting::Layers(layers));
            let control_report = plan(&control);
            assert!(control_report.executable(), "layers={layers}: {}", cuteafd_loader_plan::plan::render(&control_report));
            assert_eq!((control_report.onboard_layers, control_report.spark_expert_world()), (Some(layers), 2));
            let control_deploy = DeploymentSpec::from_report(&control_report, &deploy_opts).unwrap();
            assert_eq!((control_deploy.spark_expert_world, control_deploy.peers.len()), (2, 2));
            assert_eq!((control_deploy.prefill_unit_rows, control_deploy.prefill_waves, control_deploy.prefill_span_rows),
                (2752, 3, 8256));
            let engine_control = run_engine_prefill(&control_deploy, Some(&layers.to_string()))
                .expect("engine must accept planned control shape");
            assert_eq!((engine_control.prefill_rows, engine_control.prefill_waves, engine_control.prefill_span_rows),
                (2752, 3, 8256));
        }
    }

    /// I1 fallback parity: when `1 x 4096` local all-onboarded does not fit coordinator VRAM
    /// (here simulated by a large `m4096` expert scratch while `m2752` fits comfortably),
    /// planner falls back to Spark `3 x 2752` (`onboard_layers == 41`) and engine shared
    /// admission with the planned deployment solves the exact same `41` layers (never `42`).
    #[test]
    fn local_1x4096_oom_falls_back_to_spark_multiwave_with_engine_parity() {
        // 30 GiB m4096 scratch makes 42-layer local 1 x 4096 exceed 96 GiB per GPU, while
        // m2752 scratch (176 KiB) fits 41 layers + KV pool under 3 x 2752.
        let (dir, manifest, manifest_json) = build_k4_glmf_fixture(30u64 << 30);
        let opts = PlanOptions {
            placement: ExpertPlacement::Sparks { ranks: 2 },
            vision: MediaMode::Auto,
            audio: MediaMode::Auto,
            layout: Some(LayoutOptions {
                rtx_bytes: vec![placement::inventory::PRO_TOTAL_BYTES; 2],
                head_split: true,
                host_memory: Some(SimulatedHost::raptor().host_ram),
                workspace_manifest: Some(manifest.clone()),
                drafter_bytes: 0,
                glmf_drafter_disabled: true,
                pool_tokens: None,
                onboard: None,
                ..Default::default()
            }),
            ..Default::default()
        };
        let peers = vec!["127.0.0.1:19441".to_string(), "127.0.0.1:19442".to_string()];
        let deploy_opts = DeploymentOptions { rtx_gpus: 2, peers, ..Default::default() };

        let report = plan_glmf(dir.path(), &opts);
        assert!(report.executable(), "fallback: {}", cuteafd_loader_plan::plan::render(&report));
        assert_eq!(report.onboard_layers, Some(41));
        assert_eq!(report.spark_expert_world(), 2);
        assert_eq!(
            (report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows, report.prefill_transports),
            (Some(2752), Some(3), Some(8256), Some(1))
        );
        let deployment = DeploymentSpec::from_report(&report, &deploy_opts).unwrap();
        assert_eq!((deployment.spark_expert_world, deployment.peers.len()), (2, 2));
        assert_eq!((deployment.prefill_unit_rows, deployment.prefill_waves, deployment.prefill_span_rows),
            (2752, 3, 8256));

        // Engine receives the planned DeploymentSpec with Auto onboarding (`--rtx-expert-layers` unset):
        // shared admission sees `prefill_lanes == 3` and solves the exact same `41` onboarded layers.
        let engine_args = run_engine_prefill(&deployment, None).expect("engine accepts fallback 3 x 2752");
        let admitted = run_engine_shared_admission(dir.path(), &manifest, &manifest_json, &engine_args)
            .expect("engine shared admission matches planner fallback");
        assert_eq!(admitted.placement.onboard_layers, 41);
        assert_eq!(admitted.working.spark_ranks, 2);
        assert_eq!(admitted.working.spark_layers, vec![44]);

        // Direct engine launch with `--peers` and unset `--prefill-waves` also chooses 3 x 2752 (41 layers)
        // when local 1 x 4096 cannot fit VRAM.
        let raw_cli = Parse::try_parse_from([
            "test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--split-device", "1", "--peers", "127.0.0.1:19441,127.0.0.1:19442",
        ]).unwrap().engine;
        let mut resolved_cli = raw_cli.clone();
        resolve_prefill(&mut resolved_cli, true).unwrap();
        let spark_caps = cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes();
        let (chosen_args, chosen) = admit_glmf_with_local_fallback(
            &raw_cli, resolved_cli, true, true, &spark_caps[..2],
            |cand| run_engine_shared_admission(dir.path(), &manifest, &manifest_json, cand),
            |out| &out.solved,
        ).unwrap();
        assert_eq!((chosen_args.prefill_waves, chosen_args.prefill_rows), (3, 2752));
        assert_eq!((chosen.placement.onboard_layers, chosen.working.spark_ranks), (41, 2));
    }

    /// Item #1595 Step 3b: 2-GPU `ATTENTION_PLACEMENT=heads` + `IndexCache::Compact` keeps
    /// `ATTENTION_PLACEMENT=auto` -> `Context` unchanged, cuts replicated MLA KV by 47.72%
    /// (23.05 -> 12.05 GiB/GPU @ 2M; +6.03 GiB/GPU vs Context @ 2M, +1.51 GiB/GPU @ 512K),
    /// achieves exact Plan == Engine shared admission parity (`phase.opaque == 0`) on BOTH GPUs,
    /// and fails closed when compact commit or wide `m128` compact exports are absent.
    #[test]
    fn heads_compact_index_cache_cuts_replicated_kv_with_plan_engine_parity_and_fail_closed_wide() {
        use cuteafd_core::memory_layout::Category;
        use cuteafd_loader_placement::placement::AttentionPlacement;
        use cuteafd_loader_placement::serving_capacity::{GlmfIndexCache, GLMF_INDEX_TAIL_BYTES};

        let (dir, manifest, manifest_json) = build_k4_glmf_fixture(4096 * 64);
        let base_layout = LayoutOptions {
            rtx_bytes: vec![placement::inventory::PRO_TOTAL_BYTES; 2],
            head_split: true,
            host_memory: Some(SimulatedHost::raptor().host_ram),
            workspace_manifest: Some(manifest.clone()),
            drafter_bytes: 0,
            glmf_drafter_disabled: true,
            context_tokens: 131_072,
            pool_tokens: Some(2 << 20),
            onboard: Some(OnboardSetting::Layers(0)),
            ..Default::default()
        };

        // 1. Default `ATTENTION_PLACEMENT=auto` stays `Context` (unchanged default).
        let auto_report = plan_glmf(dir.path(), &PlanOptions {
            placement: ExpertPlacement::Sparks { ranks: 2 },
            vision: MediaMode::Off,
            audio: MediaMode::Off,
            layout: Some(base_layout.clone()),
            ..Default::default()
        });
        assert!(auto_report.executable(), "{}", cuteafd_loader_plan::plan::render(&auto_report));
        assert_eq!(auto_report.attention_placement, AttentionPlacement::Context);

        // 2. Explicit 2-GPU `Heads` + `Keys` vs `Compact` at 2M tokens.
        let plan_heads = |index: GlmfIndexCache, pool: u64, decode_rows: Option<u32>, manifest_path: &std::path::Path| {
            let mut layout = base_layout.clone();
            layout.glmf_index = index;
            layout.pool_tokens = Some(pool);
            layout.workspace_manifest = Some(manifest_path.to_path_buf());
            plan_glmf(dir.path(), &PlanOptions {
                placement: ExpertPlacement::Sparks { ranks: 2 },
                attention_placement: Some(AttentionPlacement::Heads),
                decode_rows,
                vision: MediaMode::Off,
                audio: MediaMode::Off,
                layout: Some(layout),
                ..Default::default()
            })
        };
        let keys_report = plan_heads(GlmfIndexCache::Keys, 2 << 20, Some(64), &manifest);
        let compact_report = plan_heads(GlmfIndexCache::Compact, 2 << 20, Some(64), &manifest);
        assert!(keys_report.executable(), "{}", cuteafd_loader_plan::plan::render(&keys_report));
        assert!(compact_report.executable(), "{}", cuteafd_loader_plan::plan::render(&compact_report));
        assert_eq!(keys_report.attention_placement, AttentionPlacement::Heads);
        assert_eq!(compact_report.attention_placement, AttentionPlacement::Heads);

        let keys_mem = keys_report.memory_layout.as_ref().unwrap();
        let compact_mem = compact_report.memory_layout.as_ref().unwrap();
        assert_eq!((keys_mem.pool_tokens, compact_mem.pool_tokens), (2 << 20, 2 << 20));

        // Exact replicated MLA KV bytes at 2M tokens (8,192 units):
        // Keys = 24,752,685,056 B (23.05 GiB/GPU), Compact = 12,941,524,992 B (12.05 GiB/GPU).
        let waste_bytes = |mem: &cuteafd_core::memory_layout::MemoryLayout| -> u64 {
            mem.waste.iter().map(|w| w.bytes).sum()
        };
        let keys_replicated = waste_bytes(keys_mem);
        let compact_replicated = waste_bytes(compact_mem);
        assert_eq!(keys_replicated, 11 * (256 * (528 + 512) + 64 * 132) * 8_192);
        assert_eq!(compact_replicated, 11 * (256 * 528 + 64 * 132) * 8_192);
        assert_eq!(keys_replicated - compact_replicated, 11_811_160_064);

        // Verify per-GPU KV pool & compact tail charges in Plan match Engine shared admission
        // with zero opaque/unowned slack across every solved phase (`other_bytes == 0`).
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        let cfg = GlmNextConfig::from_hf(&checkpoint.config).unwrap();
        let catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_with_families_snapshot(
            dir.path(), cuteafd_loader_glm5_flash::FAMILIES).unwrap();
        let lookup = glmf_manifest_scratch(&manifest_json);
        let scratch = GlmfScratchOptions { split: true, index_compact: true, ..Default::default() };
        let decode = glmf_step_scratch(&lookup, &cfg, scratch, 64, true).unwrap();
        let prefill = glmf_step_scratch(&lookup, &cfg, scratch, 2752, false).unwrap();
        let (table_pages, table_pool_pages) = glmf_table_pages(131_072);
        let shape = GlmfStepShape {
            lead: true, split: true, local_experts: false, tp2_experts: true,
            spark: true, partial_bytes: 2, output_shard: false, table_pages, table_pool_pages,
        };
        let heads_attention = glmf::GlmfAttention { mode: AttentionPlacement::Heads, ..Default::default() };
        let resident = resident::resident_weights_placed(
            &checkpoint, &cfg, cfg.layers, 2, Default::default(), AttentionPlacement::Heads, 0,
        ).unwrap();
        let tp2_ws = glmf::expert_workspace(&catalog, Some(&manifest), 2752, 2).unwrap();
        let mut engine_args = Parse::try_parse_from([
            "test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--split-device", "1", "--peers", "127.0.0.1:19441,127.0.0.1:19442",
            "--attention-placement", "heads", "--index-cache", "compact",
            "--rtx-expert-layers", "0", "--prefill-rows", "2752", "--prefill-waves", "3",
        ]).unwrap().engine;
        engine_args.max_context = 131_072;
        engine_args.slots = 16;
        engine_args.pool_tokens = 2 << 20;
        let served = super::served_index_cache(engine_args.index_cache, true, AttentionPlacement::Heads);
        assert_eq!(served, engine::IndexCache::Compact);
        let inputs = build_glmf_admission_inputs(
            &engine_args, &cfg, None, cfg.layers, false,
            placement::planner::Context::resolve(131_072, Some(131_072)), heads_attention,
            served, 2,
            vec![(placement::inventory::PRO_TOTAL_BYTES, Baseline::Planned {
                context_bytes: placement::ArchContext::coordinator(placement::inventory::PRO_TOTAL_BYTES, None).context_bytes,
                loaded_bytes: 0,
            }); 2],
            vec![0; 2], Default::default(), placement::planner::serving::BlasHead::TensorLt,
            resident,
            glmf::step_workspace_demands(&cfg, 3, 2752, 64, shape, decode, prefill),
            glmf::step_workspace_demands(&cfg, 3, 2752, 64, GlmfStepShape { spark: false, ..shape }, decode, prefill),
            glmf::expert_costs(&catalog, true).unwrap(),
            0, [tp2_ws; 2], 0, Default::default(), vec![0; 2], None, None,
        ).unwrap();
        let mut process = glmf::admission::ProcessOwners::new(
            SimulatedHost::raptor().host_ram, 8 << 30,
        ).with_spark_capacities(cuteafd_loader_placement::serving_capacity::spark_memory::serving_bytes());
        assert_eq!(glmf::admission::host_geometry_before_weights(&inputs).unwrap(),
            glmf::admission::host_geometry(&inputs).unwrap());
        process.target(&checkpoint, &inputs).unwrap();
        process.serving(&inputs, 0, 0, 0, 0).unwrap();
        process.spark_link(&inputs, checkpoint.spark_input_is_bf16()).unwrap();
        let admitted = glmf::admission::prepare(&inputs, 188, true, process).unwrap().admit().unwrap();
        assert_eq!(admitted.placement.attention_placement, AttentionPlacement::Heads);
        assert_eq!(admitted.placement.pool_tokens, 2 << 20);
        assert_eq!(admitted.placement.onboard_layers, 0);
        for gpu in 0..2 {
            let ids: std::collections::BTreeSet<&str> = admitted.solved.facts.allocations.iter()
                .filter(|a| a.location == placement::planner::Location::coordinator(gpu as u8))
                .map(|a| a.id.as_str()).collect();
            assert!(ids.contains(format!("glmf.pool.{gpu}.records").as_str()));
            assert!(ids.contains(format!("glmf.pool.{gpu}.pool-keys").as_str()));
            assert!(ids.contains(format!("glmf.pool.{gpu}.metadata").as_str()));
            assert!(!ids.contains(format!("glmf.pool.{gpu}.index-keys").as_str()));
            assert!(admitted.placement.items[gpu].iter().all(|item| item.group != "other"));
        }
        for phase in &admitted.solved.phases {
            assert!(phase.owned + phase.opaque <= phase.available, "phase exceeded budget: {phase:?}");
        }
        let expected_tails = 11 * GLMF_INDEX_TAIL_BYTES * 16 + 11 * 64 * 512;
        for gpu in 0..2 {
            let plan_rtx = &compact_mem.devices[gpu];
            let plan_kv: u64 = plan_rtx.items.iter()
                .filter(|i| i.category == Category::Kv && i.group == "KV pool").map(|i| i.bytes).sum();
            let eng_kv: u64 = admitted.placement.items[gpu].iter()
                .filter(|i| i.category == Category::Kv && i.group == "KV pool").map(|i| i.bytes).sum();
            assert_eq!(plan_kv, eng_kv, "GPU {gpu} KV pool bytes must match between Plan and Engine");
            let plan_tails: u64 = plan_rtx.items.iter()
                .filter(|i| i.group == "DSA index tails and replay").map(|i| i.bytes).sum();
            let eng_tails: u64 = admitted.placement.items[gpu].iter()
                .filter(|i| i.group == "DSA index tails and replay").map(|i| i.bytes).sum();
            assert_eq!((plan_tails, eng_tails), (expected_tails, expected_tails), "GPU {gpu} compact tails/replay");
        }

        // 3. Fail-closed checks:
        //    (a) DECODE_ROWS=128 + Compact on a manifest without m128 compact exports refuses.
        let wide_refused = plan_heads(GlmfIndexCache::Compact, 524_288, Some(128), &manifest);
        assert!(!wide_refused.placement_supported && !wide_refused.executable(),
            "DECODE_ROWS=128 + Compact without m128 exports must fail closed: {:?}", wide_refused.hints);
        //    (b) DECODE_ROWS=64 + 2-GPU Heads + Compact without glmf2_kda_commit_c refuses.
        let mut no_commit = manifest_json.clone();
        no_commit["programs"].as_array_mut().unwrap()
            .retain(|p| p["name"].as_str() != Some("glmf2_kda_commit_c"));
        let no_commit_path = dir.path().join("share/PROGRAMS_no_commit_c.json");
        std::fs::write(&no_commit_path, no_commit.to_string()).unwrap();
        let no_commit_refused = plan_heads(GlmfIndexCache::Compact, 524_288, Some(64), &no_commit_path);
        assert!(!no_commit_refused.placement_supported && !no_commit_refused.executable(),
            "2-GPU Heads + Compact without glmf2_kda_commit_c must fail closed: {:?}", no_commit_refused.hints);
        assert!(no_commit_refused.hints.iter().any(|h| h.what.contains("glmf2_kda_commit_c")),
            "{:?}", no_commit_refused.hints);
    }

    /// Review #3070 [IMPORTANT] parity: when `Auto` + Sparks + unset `PREFILL_WAVES` fails the
    /// remote Spark pass (e.g. tight valid `SPARK_MEMORY_CAP`), BOTH planner and direct-CLI engine
    /// attempt the local `1 x 4096` pass and adopt all-local; when BOTH fail, planner preserves
    /// both refusal reasons; when `SPARK_RESERVE > spark_bytes` (invalid Spark policy), planner
    /// fails closed without silently dropping Sparks.
    #[test]
    fn tight_spark_cap_fails_spark_pass_and_both_planner_and_engine_fall_back_local() {
        let (dir, manifest, manifest_json) = build_k4_glmf_fixture(4096 * 64);
        let base = PlanOptions {
            placement: ExpertPlacement::Sparks { ranks: 2 },
            vision: MediaMode::Auto,
            audio: MediaMode::Auto,
            layout: Some(LayoutOptions {
                rtx_bytes: vec![placement::inventory::PRO_TOTAL_BYTES; 2],
                spark_bytes: 128 << 30,
                head_split: true,
                host_memory: Some(SimulatedHost::raptor().host_ram),
                workspace_manifest: Some(manifest.clone()),
                drafter_bytes: 0,
                glmf_drafter_disabled: true,
                pool_tokens: None,
                onboard: None,
                ..Default::default()
            }),
            ..Default::default()
        };
        let peers = vec!["127.0.0.1:19441".to_string(), "127.0.0.1:19442".to_string()];
        let deploy_opts = DeploymentOptions { rtx_gpus: 2, peers, ..Default::default() };

        // 1. Tight valid SPARK_MEMORY_CAP (512 MiB < Spark expert/I/O footprint):
        //    Spark pass fails, local 1 x 4096 fits -> both planner and direct-CLI engine succeed all-local.
        let tight = cuteafd_core::memory_policy::MemoryPolicy {
            spark_cap: Some(512 << 20),
            ..Default::default()
        };
        tight.scoped(|| {
            let report = plan_glmf(dir.path(), &base);
            assert!(report.executable(), "tight SPARK_MEMORY_CAP must fall back local: {}",
                cuteafd_loader_plan::plan::render(&report));
            assert_eq!((report.onboard_layers, report.spark_expert_world()), (Some(42), 0));
            assert_eq!((report.prefill_unit_rows, report.prefill_waves, report.prefill_span_rows),
                (Some(4096), Some(1), Some(4096)));
            let deployment = DeploymentSpec::from_report(&report, &deploy_opts).unwrap();
            assert_eq!((deployment.spark_expert_world, deployment.prefill_waves, deployment.prefill_unit_rows),
                (0, 1, 4096));
            assert!(deployment.peers.is_empty());

            // Direct CLI launch with `--peers` present and `--prefill-waves` unset:
            // spark_candidates require 2 GiB on each Spark when any layer stays remote (> 512 MiB cap),
            // so the remote pass fails Capacity on spark0 and engine fallback admits all-local 1 x 4096.
            let raw_cli = Parse::try_parse_from([
                "test", "--snapshot", "/checkpoint", "--native-lib", "/native",
                "--split-device", "1", "--peers", "127.0.0.1:19441,127.0.0.1:19442",
            ]).unwrap().engine;
            let mut resolved_cli = raw_cli.clone();
            resolve_prefill(&mut resolved_cli, true).unwrap();
            assert_eq!((resolved_cli.prefill_waves, resolved_cli.prefill_rows), (3, 2752));
            let spark_caps = vec![128 << 30; 2];
            let spark_candidates = (0..=42).map(|count| {
                let bytes = if count == 42 { 0 } else { 2u64 << 30 };
                vec![bytes; 2]
            }).collect::<Vec<_>>();
            // Direct single-pass remote admission fails on spark0 under 512 MiB cap.
            let remote_err = run_engine_shared_admission_with_spark_candidates(
                dir.path(), &manifest, &manifest_json, &resolved_cli,
                spark_caps.clone(), spark_candidates.clone(),
            ).err().unwrap().to_string();
            assert!(remote_err.contains("spark0"), "expected spark0 capacity failure, got {remote_err}");
            // Real 2-pass engine fallback recovers cleanly to all-local 1 x 4096!
            let (chosen_args, chosen) = admit_glmf_with_local_fallback(
                &raw_cli, resolved_cli, true, true, &spark_caps,
                |cand| {
                    let cands = if cand.peers.is_some() { spark_candidates.clone() } else { Vec::new() };
                    run_engine_shared_admission_with_spark_candidates(
                        dir.path(), &manifest, &manifest_json, cand, spark_caps.clone(), cands,
                    )
                },
                |out| &out.solved,
            ).expect("direct engine launch must fall back local on tight SPARK_MEMORY_CAP");
            assert_eq!((chosen_args.prefill_waves, chosen_args.prefill_rows, chosen_args.peers.is_none()),
                (1, 4096, true));
            assert_eq!((chosen.placement.onboard_layers, chosen.working.spark_ranks), (42, 0));

            // 2. When BOTH remote and local fail (1 GiB RTX GPUs + 512 MiB Spark cap), planner preserves both reasons.
            let mut impossible = base.clone();
            impossible.layout.as_mut().unwrap().rtx_bytes = vec![1 << 30; 2];
            let refused = plan_glmf(dir.path(), &impossible);
            assert!(!refused.placement_supported && !refused.executable());
            assert!(
                refused.hints.iter().any(|h| h.what.contains("local 1-wave fallback also failed:")),
                "expected combined remote + local refusal hints, got {:?}", refused.hints
            );
        });
    }
}

#[cfg(test)]
mod replay_cli_tests {
    use super::GoldenArgs;
    use clap::Parser;

    #[derive(Parser)]
    struct Parse {
        #[command(flatten)]
        args: GoldenArgs,
    }

    #[test]
    fn unit_identity_is_a_golden_option_not_an_engine_key() {
        #[derive(Parser)]
        struct EngineOnly {
            #[command(flatten)]
            args: super::EngineArgs,
        }
        let golden = ["test", "--snapshot", "/checkpoint", "--native-lib", "/native", "--golden", "/golden"];
        assert!(Parse::try_parse_from(golden.into_iter().chain(["--unit-check"])).unwrap().args.unit_check);
        assert!(Parse::try_parse_from(golden.into_iter().chain(["--lane-check"])).is_err());
        assert!(EngineOnly::try_parse_from(["test", "--snapshot", "/checkpoint", "--native-lib", "/native",
            "--unit-check"]).is_err());
    }

    #[test]
    fn production_replay_requires_a_replay_width() {
        let base = ["test", "--snapshot", "/checkpoint", "--native-lib", "/native", "--golden", "/golden"];
        assert!(Parse::try_parse_from(base.into_iter().chain(["--replay-production"])).is_err());
        let parsed = Parse::try_parse_from(base.into_iter()
            .chain(["--replay-production", "--replay-check", "3"])).unwrap();
        assert!(parsed.args.replay_production);
        assert_eq!(parsed.args.replay_check, Some(3));
        let eager = Parse::try_parse_from(base.into_iter().chain(["--replay-check", "9"])).unwrap();
        assert!(!eager.args.replay_production);
        assert_eq!(eager.args.replay_check, Some(9));
        assert!(Parse::try_parse_from(base.into_iter().chain(["--replay-check", "9", "--replay-trace", "/trace"])).is_err());
        let trace = Parse::try_parse_from(base.into_iter().chain(["--replay-check", "9", "--replay-production",
            "--replay-trace", "/trace"])).unwrap();
        assert_eq!(trace.args.replay_trace.as_deref(), Some(std::path::Path::new("/trace")));
        assert!(trace.args.replay_dump.is_none() && !trace.args.replay_draft_sync && !trace.args.replay_dump_continue);
        for option in [vec!["--replay-dump", "/dump"], vec!["--replay-draft-sync"], vec!["--replay-dump-continue"]] {
            assert!(Parse::try_parse_from(base.into_iter().chain(option)).is_err());
        }
        let diagnostic = Parse::try_parse_from(base.into_iter().chain(["--replay-check", "6",
            "--replay-production", "--replay-trace", "/trace", "--replay-dump", "/dump",
            "--replay-draft-sync"])).unwrap();
        assert!(diagnostic.args.replay_draft_sync);
        assert_eq!(diagnostic.args.replay_dump.as_deref(), Some(std::path::Path::new("/dump")));
        assert!(Parse::try_parse_from(base.into_iter().chain(["--replay-check", "6", "--replay-production",
            "--replay-trace", "/trace", "--replay-dump-continue"])).is_err());
        let continuation = Parse::try_parse_from(base.into_iter().chain(["--replay-check", "6",
            "--replay-production", "--replay-trace", "/trace", "--replay-dump", "/dump",
            "--replay-dump-continue"])).unwrap();
        assert!(continuation.args.replay_dump_continue);
    }
}

/// The `memory_reconciliation_provenance` input the shared Ready and
/// first-request captures attach to every device row. Admission publishes it
/// once the placement is resolved; both captures early-return without it.
fn reconciliation_provenance(manifest: &std::path::Path, native_lib: &std::path::Path, layout: String,
    devices: &[cuteafd_loader_placement::placement::RuntimeSample], spark_world: usize,
    onboard_layers: &[Vec<usize>], prefill: &cuteafd_loader_placement::placement::planner::PrefillShape)
    -> Result<serde_json::Value> {
    use sha2::{Digest, Sha256};
    let hash = |path: &std::path::Path| -> Result<String> {
        let mut file = std::fs::File::open(path)
            .with_context(|| format!("memory reconciliation provenance input {}", path.display()))?;
        let mut digest = Sha256::new();
        std::io::copy(&mut file, &mut digest)?;
        Ok(format!("{:x}", digest.finalize()))
    };
    Ok(serde_json::json!({
        "schema_version": 1, "family": "glm5_flash", "source_commit": cuteafd_core::build_identity().commit(),
        "source_dirty": cuteafd_core::build_identity().dirty(), "toolchain": crate::shared::BUILD_TOOLCHAIN,
        "native_sha256": hash(native_lib)?, "programs_sha256": hash(manifest)?,
        "layout": layout, "devices": devices, "spark_world": spark_world,
        "onboard_layers": onboard_layers, "prefill": prefill,
        "graph_basis": "lag-8 exact-row working set, with rank-local lazy capture"
    }))
}

#[cfg(test)]
mod reconciliation_tests {
    use super::reconciliation_provenance;
    use anyhow::Context as _;

    fn sample(device: i32) -> cuteafd_loader_placement::placement::RuntimeSample {
        cuteafd_loader_placement::placement::RuntimeSample { device, total_bytes: 96 << 30, free_bytes: 90 << 30,
            context_bytes: 577 << 20, module_bytes: 12 << 20, sms: 188, arch: "sm_120".into(), driver: "test".into() }
    }

    #[test]
    fn admission_publishes_memory_reconciliation_provenance() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        let manifest = dir.path().join("PROGRAMS.json");
        let native = dir.path().join("libcuteafd.so");
        std::fs::write(&manifest, b"{\"families\":{}}")?;
        std::fs::write(&native, b"native")?;
        let prefill = cuteafd_loader_placement::placement::planner::PrefillShape { rows: 4096, waves: 1 };
        let value = reconciliation_provenance(&manifest, &native, "layout/test".into(),
            &[sample(0), sample(1)], 2, &[vec![0, 1], vec![2, 3]], &prefill)?;
        let _publications = crate::shared::memory_report::reconcile::test_remote_arena_lock();
        cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
            "memory_reconciliation_provenance": value }));
        let inputs = cuteafd_ffi::memory_ledger::fault::inputs();
        let published = inputs.get("memory_reconciliation_provenance").context("provenance input")?;
        assert_eq!(published["schema_version"], 1);
        assert_eq!(published["family"], "glm5_flash");
        assert_eq!(published["spark_world"], 2);
        assert_eq!(published["onboard_layers"], serde_json::json!([[0, 1], [2, 3]]));
        assert_eq!(published["prefill"], serde_json::to_value(&prefill)?);
        assert_eq!(published["devices"].as_array().map(Vec::len), Some(2));
        assert_eq!(published["devices"][1]["device"], 1);
        for key in ["native_sha256", "programs_sha256"] {
            let hash = published[key].as_str().context("hash string")?;
            assert_eq!(hash.len(), 64);
            assert!(hash.bytes().all(|byte| byte.is_ascii_hexdigit()));
        }
        Ok(())
    }
}

/// Resolve through the same policy and family groups used by offline admission.
fn fp8_prefill_policy(args: &EngineArgs, kda: bool) -> engine::Fp8Prefill {
    use cuteafd_loader_plan::{plan::fp8_prefill::resolve, plan::fp8_prefill::Mode, plan::fp8_prefill::GLMF_GROUPS};
    let enabled = |name, fp8| {
        let group = *GLMF_GROUPS.iter().find(|group| group.name == name).unwrap();
        resolve(&args.fp8_prefill, group, fp8, true, Some("GLMF prefill program scratch")).mode == Mode::W8a8
    };
    engine::Fp8Prefill { mla: enabled("mla", true), ffn: enabled("ffn", true),
        kda_bits: i32::from(enabled("kda-in", kda)) | (i32::from(enabled("kda-o", kda)) << 1) }
}

/// Count non-empty comma-separated Spark peer addresses consistently across option checks,
/// console layout, and runtime `[UNQUALIFIED_WORK]` warnings.
pub(crate) fn peer_count(peers: Option<&str>) -> usize {
    peers.map_or(0, |s| s.split(',').filter(|p| !p.trim().is_empty()).count())
}

/// Option combinations rejected before any checkpoint or native work.
fn check_options(args: &EngineArgs) -> Result<()> {
    let requested = cuteafd_loader_placement::placement::attention::parse(&args.attention_placement)
        .map_err(anyhow::Error::msg)?;
    let executor = cuteafd_loader_placement::placement::executor_modes::executor("glm5_flash").context("GLM Flash executor")?;
    executor.check_attention(requested, 1 + usize::from(args.split_device.is_some()), args.split_device.is_some())?;
    ensure!(requested != Some(cuteafd_loader_placement::placement::AttentionPlacement::Context)
        || args.prefix_marks == prefix::PrefixMarks::Arena,
        "--attention-placement context keeps prefix marks in the arena (--prefix-marks arena)");
    let precise = args.kda_fp32_partials || args.kda_output_shard;
    ensure!(!(precise || args.kda_prefill_expanded) ||
        (args.split_device.is_some() && args.kda_fp8 != fp8::KdaFp8::Off),
        "KDA partial/expanded options require --split-device and --kda-fp8 row128 or channel");
    ensure!(!precise || fp8_prefill_policy(args, true).kda_bits & 2 == 0,
        "KDA precise partials require W8A16 output (drop kda-o from --fp8-prefill)");
    ensure!(args.kda_nvfp4_gate.is_none() || args.kda_fp8 == fp8::KdaFp8::Off,
        "--kda-nvfp4-gate rounds the BF16 KDA projections; it takes --kda-fp8 off");
    ensure!(args.kda_state == engine::KdaState::F32 || args.split_device.is_none(),
        "--kda-state bf16 takes no --split-device (head-split BF16 state is not yet qualified)");
    ensure!(args.replay_records == engine::ReplayRecords::Own || args.split_device.is_none(),
        "--replay-records shared keeps the records in one GPU's prefill scratch: it takes no --split-device");
    let decode_rows = args.resolved_decode_rows();
    ensure!(decode_rows <= engine::WIDE_DECODE_ROWS,
        "--decode-rows {decode_rows} exceeds GLM 5.3 Flash's exported 128-row decode capacity (missing glmf_*_m256)");
    ensure!(args.target_head != Some(head::TargetHead::Tensor) || args.head_format == head::GlmfHeadFormat::Bf16,
        "--target-head tensor runs the BF16 head; the {} head (--fp8-head {}) has its own GEMV",
        args.head_format.name(), args.head_format.setting());
    ensure!(args.head_format != head::GlmfHeadFormat::Packed || args.split_device.is_none(),
        "--fp8-head packed keeps one exact 12-bit head on one GPU; the two-GPU head split (--split-device) \
         is not supported yet: use --fp8-head true or false");
    ensure!(args.decode_graph_buckets != crate::shared::decode_graph::DecodeGraphBuckets::On || args.decode_graphs,
        "--decode-graph-buckets on requires --decode-graphs true");
    if args.expert_swap_boundary.is_enabled() {
        let mode = args.expert_swap_boundary;
        ensure!(
            args.split_device.is_none(),
            "EXPERT_SWAP_BOUNDARY={mode} supports 1 coordinator GPU (drop --split-device)"
        );
        ensure!(
            args.peers.is_some() && !args.skip_experts,
            "EXPERT_SWAP_BOUNDARY={mode} requires Spark --peers and active routed experts"
        );
        if mode.is_online() {
            let peer_count = peer_count(args.peers.as_deref());
            if peer_count > 0 {
                cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::ensure_online_swap_world(
                    peer_count,
                    cuteafd_core::ExpertGeometry::GLM5_FLASH.intermediate as usize,
                )?;
            }
        }
    } else {
        ensure!(
            args.expert_static_ranking_json.is_none() && args.expert_static_budget_bytes.is_none(),
            "--expert-static-ranking-json / --expert-static-budget-bytes require EXPERT_SWAP_BOUNDARY=static or on"
        );
    }
    Ok(())
}

impl EngineArgs {
    /// What a mark holds of this launch's drafter on each GPU, if marks keep it.
    pub fn kept_ring_bytes(&self, keep: bool) -> Result<[u64; 2]> {
        let Some(path) = self.draft.as_ref().filter(|_| keep) else { return Ok([0; 2]) };
        cuteafd_loader_plan::draft_physical::prefix_ring_bytes(&serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?,
            self.draft_kv_cache, if self.tp2_dflash { 2 } else { 1 })
    }

    /// The target head's mode: explicit `--target-head`, else the shared setting (tensor by
    /// default). The FP8 head's own program ignores it.
    pub fn resolved_target_head(&self) -> head::TargetHead {
        head::resolve(self.target_head)
    }

    fn core_precision(&self) -> cuteafd_loader_placement::plan::fitq_prefill::CorePrecision {
        cuteafd_loader_placement::plan::fitq_prefill::CorePrecision {
            fitq_decode: self.fitq_decode.opt_in().core, ..self.fitq_prefill.core_prefill()
        }
    }

    /// Resolved verify-row budget (64 when `auto`/unset).
    pub fn resolved_decode_rows(&self) -> usize {
        self.decode_rows.as_option().map_or(engine::DECODE_ROWS, |rows| rows as usize)
    }

    /// Compiled coordinator decode program bucket covering `resolved_decode_rows()` (64 or 128).
    pub fn program_decode_rows(&self) -> usize {
        cuteafd_loader_glm5_flash::serving_capacity::glmf_program_decode_rows(self.resolved_decode_rows() as u64) as usize
    }

    /// The rows every routed-expert resource holds (the dense NVFP4 package, local FP8 or EXL3
    /// experts, the Spark transports and their intake planes): the widest step, a prefill lane of
    /// `--prefill-rows` or a decode or verify step of `--decode-rows` (with `--prefill-rows 64
    /// --decode-rows 128`, a verify step's 127 rows).
    pub fn expert_rows(&self) -> usize {
        cuteafd_loader_glm5_flash::serving_capacity::glmf_expert_rows(self.prefill_rows as u64, self.program_decode_rows() as u64) as usize
    }
}

/// The step settings these arguments give the engine (its step plan's inputs besides layers and experts),
/// with the DSA index cache `with_engine` resolved.
fn step_settings(args: &EngineArgs, index_cache: engine::IndexCache) -> engine::StepSettings {
    engine::StepSettings { target_head: args.resolved_target_head(), kda_fp32_partials: args.kda_fp32_partials, kda_output_shard: args.kda_output_shard,
        kda_prefill_expanded: args.kda_prefill_expanded, max_context: args.max_context, index_cache, kda_state: args.kda_state, replay_records: args.replay_records,
        decode_rows: args.program_decode_rows() }
}

/// Whether start-up loads program `name` for a GLM Flash engine: its own programs (`glmf_`), the
/// head split's `glmf2_` shares with a second GPU (rank 0 runs shares too), and the wide `_m128`
/// decode programs only with `--decode-rows 128` (`wide`: steps of up to 64 rows never launch them).
/// Programs of records other than the FP8 ones this engine stores are never loaded (admission
/// charges the same set, `ProgramSet`).
/// Every program a step can launch inside a decode graph capture is loaded; the engine launches no
/// other family's program.
pub fn glmf_startup_program(name: &str, split: bool, wide: bool) -> bool {
    let base = name.strip_suffix("_live").unwrap_or(name);
    let stem = base.strip_suffix("_bf16").unwrap_or(base);
    cuteafd_core::coordinator_programs::fp8_base_record(base) == cuteafd_core::MlaKvLayout::Fp8
        && ((stem.starts_with("glmf_") && (wide || !stem.ends_with("_m128")))
            || (split && stem.starts_with("glmf2_") && (wide || !stem.ends_with("_m128"))))
}

fn parse_onboard(text: &str) -> std::result::Result<cuteafd_loader_placement::placement::OnboardSetting, String> {
    text.parse()
}

fn parse_expert_swap_boundary(
    text: &str,
) -> std::result::Result<cuteafd_core::expert_cache::ExpertSwapBoundary, String> {
    text.parse()
        .map_err(|err: cuteafd_core::expert_cache::ExpertSwapBoundaryError| err.to_string())
}

fn load_expert_static_ranking(
    path: Option<&std::path::Path>,
) -> Result<Option<std::sync::Arc<std::collections::BTreeMap<usize, Vec<usize>>>>> {
    let Some(path) = path else { return Ok(None) };
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("reading --expert-static-ranking-json {}", path.display()))?;
    let map: std::collections::BTreeMap<String, Vec<usize>> = serde_json::from_str(&raw)
        .with_context(|| format!("parsing --expert-static-ranking-json {}", path.display()))?;
    let mut parsed = std::collections::BTreeMap::new();
    for (k, v) in map {
        let layer_id: usize = k
            .parse()
            .with_context(|| format!("invalid layer key {k:?} in {}", path.display()))?;
        parsed.insert(layer_id, v);
    }
    Ok(Some(std::sync::Arc::new(parsed)))
}

/// The workspace one RTX of a TP2 pair needs for the EXL3 routed experts of `catalog`, at the prefill [`rtx_prefill`]
/// and decode [`rtx_selection`] resolve.
fn exl3_tp2_workspace(args: &EngineArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog, hidden: usize) -> Result<u64> {
    use crate::shared::experts::{exl3::aot_layout_directory_for, rtx::exl3::Exl3Tp2};
    let exl3 = catalog.exl3().context("EXL3 inventory")?;
    let package = aot_layout_directory_for(&args.native_lib, exl3.decoder_tiers(), exl3.codebook(), "rtx-tp2");
    let geometry = cuteafd_core::expert_geometry();
    Ok(Exl3Tp2::workspace_bytes_for_selection(
        &package,
        hidden,
        args.expert_rows(),
        cuteafd_core::Exl3RowPolicy::for_geometry(geometry),
        rtx_selection(args),
        Exl3Tp2::input_format_for(geometry),
        rtx_prefill(args, catalog, 2)?.into(),
    )? as u64)
}

/// Build the shared `GlmfInputs` contract directly from resolved runtime `EngineArgs` and
/// measured/planned device inventories. Shared by `admit_candidate` and CPU parity tests.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_glmf_admission_inputs<'a>(
    args: &EngineArgs,
    cfg: &'a GlmNextConfig,
    native_core: Option<&'a cuteafd_loader_glm5_flash::families::glm5_flash::core_admission::CoreCharges>,
    layers: usize,
    local_tp2_exl3: bool,
    context: cuteafd_loader_placement::placement::planner::Context,
    attention: engine::GlmfAttention,
    index: engine::IndexCache,
    marks: usize,
    gpus: Vec<(u64, cuteafd_loader_placement::placement::Baseline)>,
    pending_code: Vec<u64>,
    representation: cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfRepresentation,
    blas_head: cuteafd_loader_placement::placement::planner::serving::BlasHead,
    resident: Vec<cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfResidentRank>,
    workspace: Vec<cuteafd_loader_glm5_flash::placement::families::glm5_flash::GlmfBufferDemand>,
    local_workspace: Vec<cuteafd_loader_glm5_flash::placement::families::glm5_flash::GlmfBufferDemand>,
    experts: Vec<cuteafd_loader_placement::placement::ExpertCost>,
    expert_workspace: u64,
    tp2_workspace: [u64; 2],
    drafter_bytes: u64,
    drafter_weights: cuteafd_loader_placement::placement::ResidentWeights,
    drafter_scratch: Vec<u64>,
    drafter_requests: Option<(Vec<Vec<u64>>, Vec<Vec<u64>>)>,
    drafter_bridge: Option<cuteafd_loader_placement::placement::MovableDemands>,
) -> Result<cuteafd_loader_glm5_flash::placement::families::glm5_flash::GlmfInputs<'a>> {
    use cuteafd_loader_glm5_flash::placement::families::glm5_flash as admission;
    let spark_ranks = args.peers.as_deref().map_or(0, |p| p.split(',').filter(|s| !s.is_empty()).count());
    let lanes = usize::try_from(admission::admitted_prefill_waves(attention.mode, args.prefill_waves as u64)?)?;
    let decode_program_rows = args.program_decode_rows();
    let (sequences, speculation) = args.serving_graph_policy.unwrap_or((16, args.draft.is_some()));
    let routed = cfg.dense.iter().filter(|dense| !**dense).count();
    let onboard = runtime_onboard(args, routed, experts.len());
    Ok(admission::GlmfInputs {
        native_core,
        decode_graphs: args.decode_graphs,
        target_pool_tokens: None,
        resident_weight_limit: Some(crate::shared::memory::budget::resident_weight_limit()),
        spark_reply_format: cuteafd_core::SparkReplyFormat::resolve(cuteafd_core::spark_reply::requested().prefill, false),
        context,
        attention,
        cfg,
        layers,
        local_tp2_exl3,
        gpus,
        pending_code,
        headroom_bytes: cuteafd_loader_placement::placement::reserve::gpu("glm5_flash"),
        spark_ranks,
        prefill_lanes: lanes as u64,
        prefill_rows: args.prefill_rows as u64,
        decode_rows: decode_program_rows as u64,
        partial_bytes: if args.kda_fp32_partials { 4 } else { 2 },
        max_context: args.max_context as u64,
        sequences: sequences.min(decode_program_rows) as u64,
        speculation,
        state_slots: args.slots as u64,
        mark_slots: marks as u64,
        mark_rings: args.prefix_rings,
        pool_marks: args.prefix_marks == prefix::PrefixMarks::Pool,
        index: index.into(),
        kda_state_bytes: args.kda_state.bytes() as u64,
        shared_replay: args.replay_records == engine::ReplayRecords::Shared,
        blas_head,
        representation,
        resident,
        workspace,
        local_workspace,
        experts,
        expert_workspace,
        tp2_workspace,
        drafter_bytes,
        drafter_weights,
        drafter_scratch,
        drafter_requests,
        drafter_bridge,
        requested_pool: (args.pool_tokens > 0).then_some(args.pool_tokens as u64),
        onboard,
        expert_swap_boundary: args.expert_swap_boundary,
        expert_static_ranking: load_expert_static_ranking(args.expert_static_ranking_json.as_deref())?,
        saved_use: args.saved_use.clone(),
        expert_static_budget_bytes: args.expert_static_budget_bytes,
    })
}

/// Mirror the planner's 2-pass remote/local decision rule at engine startup when `Auto` onboarding
/// is combined with Spark `--peers` and unset `--prefill-waves`: if the multi-wave Spark pass fails
/// (under valid Spark memory policy) or local `1 x <=4096` matches/beats its search-phase KV pool,
/// adopt the local 1-wave pass instead of failing with all-local excluded.
pub(crate) fn admit_glmf_with_local_fallback<T, E, F>(
    raw_args: &EngineArgs,
    resolved_remote: EngineArgs,
    complete: bool,
    auto_onboard: bool,
    spark_caps: &[u64],
    mut run_pass: F,
    solved_of: impl Fn(&T) -> &cuteafd_loader_placement::placement::planner::ResolvedPlan,
) -> Result<(EngineArgs, T)>
where
    E: std::fmt::Display,
    F: FnMut(&EngineArgs) -> std::result::Result<T, E>,
{
    if raw_args.prefill_waves > 0 || resolved_remote.peers.is_none() || !auto_onboard {
        let out = run_pass(&resolved_remote).map_err(|e| anyhow::anyhow!("{e}"))?;
        return Ok((resolved_remote, out));
    }
    let remote = run_pass(&resolved_remote);
    if remote.is_err() && cuteafd_loader_plan::plan::layout::has_invalid_spark_policy_caps(spark_caps) {
        return Err(anyhow::anyhow!("{}", remote.err().unwrap()));
    }
    let mut local_args = raw_args.clone();
    local_args.peers = None;
    resolve_prefill(&mut local_args, complete)?;
    local_args.max_context = resolved_remote.max_context;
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
        (Ok(remote_out), _) => Ok((resolved_remote, remote_out)),
    }
}

fn runtime_onboard(args: &EngineArgs, routed: usize, experts: usize)
    -> cuteafd_loader_placement::placement::Onboard {
    args.rtx_expert_layers.map(|setting| setting.resolve(routed)).unwrap_or_else(|| {
        if args.local_experts { cuteafd_loader_placement::placement::Onboard::Layers(experts) }
        else { cuteafd_loader_glm5_flash::placement::families::glm5_flash::default_onboard() }
    })
}

fn runtime_resident_weights(checkpoint: &Checkpoint, cfg: &GlmNextConfig, layers: usize, ranks: usize,
    representation: cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfRepresentation,
    embedding: crate::shared::token_io::EmbedPlacement, attention: engine::GlmfAttention)
    -> Result<Vec<cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfResidentRank>> {
    let mut resident = cuteafd_loader_glm5_flash::families::glm5_flash::resident::resident_weights_placed(
        checkpoint, cfg, layers, ranks, representation, attention.mode, attention.first_owner as usize).map_err(anyhow::Error::msg)?;
    if embedding == crate::shared::token_io::EmbedPlacement::Host {
        cuteafd_loader_glm5_flash::families::glm5_flash::resident::require_host_embedding(checkpoint)?;
        resident[0].embedding = 0;
    }
    Ok(resident)
}

fn validate_expert_layers(cfg: &GlmNextConfig, served: usize, layers: &[usize]) -> Result<()> {
    ensure!(served <= cfg.layers && cfg.dense.len() == cfg.layers
        && layers.windows(2).all(|ids| ids[0] < ids[1])
        && layers.iter().all(|&layer| layer < served && !cfg.dense[layer]),
        "GLM Flash expert inventory must contain ordered unique served routed layers: {layers:?}");
    Ok(())
}

fn admitted_expert_layers(cfg: &GlmNextConfig, assignments: &[cuteafd_loader_placement::placement::LayerAssignment],
    home: cuteafd_loader_placement::placement::ExpertHome, skip: bool) -> Result<Vec<usize>> {
    ensure!(assignments.len() <= cfg.layers && cfg.dense.len() == cfg.layers,
        "GLM Flash expert selection has invalid layer bounds");
    // Dense assignments may carry the solver's default Spark home but own no routed experts.
    let selected = assignments.iter().enumerate().filter_map(|(layer, assigned)|
        (!skip && !cfg.dense[layer] && assigned.experts == home).then_some(layer)).collect::<Vec<_>>();
    validate_expert_layers(cfg, assignments.len(), &selected)?;
    Ok(selected)
}

/// The launch's Spark admission: every rank's planned weights, and for a FITQ checkpoint the routed
/// prefill this launch asks for (`EXL3_PREFILL`), which the workers then run (#830).
fn plan_spark_admission(args: &EngineArgs, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    geometry: cuteafd_core::ExpertGeometry, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    working: &cuteafd_loader_placement::placement::SparkWorkingSet, world: usize,
    model: cuteafd_transport::worker_selection::ModelAdmission) -> Result<crate::shared::placement::SparkAdmission> {
    Ok(crate::shared::placement::SparkAdmission::plan_view(view, geometry, Some(catalog), working, world, model)?
        .with_fitq_prefill(Some(catalog), catalog.worker_prefill_by_codebook(args.fitq_prefill)?))
}

/// What the RTX routed experts prefill with under this launch's `EXL3_PREFILL`, by the rule the plan prices: the
/// installed package of `tp` ranks (1: whole layers, 2: the TP2 halves) decides.
fn rtx_prefill(args: &EngineArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog, tp: usize)
    -> Result<cuteafd_loader_placement::plan::fitq_prefill::Policy> {
    cuteafd_loader_placement::placement::rtx_onboard::exl3_routed_prefill(catalog, Some(&args.manifest), tp, args.fitq_prefill)
}

/// The RTX routed decode selection policy under this launch's `EXL3_DECODE`.
fn rtx_selection(args: &EngineArgs) -> crate::shared::experts::rtx::RtxSelectionPolicy {
    if args.fitq_decode.opt_in().routed == cuteafd_loader_placement::plan::fitq_prefill::Policy::Int8 {
        crate::shared::experts::rtx::RtxSelectionPolicy::Int8Decode
    } else {
        crate::shared::experts::rtx::RtxSelectionPolicy::CanonicalDecode
    }
}

/// Combined RTX routed prefill + decode policies for whole-layer EXL3 execution.
fn rtx_programs(args: &EngineArgs, catalog: &cuteafd_loader_placement::OfficialV41Catalog, tp: usize)
    -> Result<cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms> {
    Ok(cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
        prefill: rtx_prefill(args, catalog, tp)?,
        decode: args.fitq_decode.opt_in().routed,
        c6_decode: false,
    })
}

// FITQ owns the head representation, including when it decodes to BF16.
fn normalize_checkpoint_head(args: &mut EngineArgs, view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    core: &cuteafd_loader_glm5_flash::families::glm5_flash::core::CoreInventory) {
    normalize_head(args, view.fitq2().is_some()
        || core.get_weight("lm_head").is_some() || core.native.contains_key("lm_head"));
}

/// The reported `exl3-prefill` setting and its default: what the FITQ or MUL1 core, the RTX experts (`tp` ranks;
/// `None`: no routed layer there) and the Spark workers of this launch run.
fn reported_prefill(args: &EngineArgs, core: &cuteafd_loader_glm5_flash::families::glm5_flash::core::CoreInventory,
    catalog: Option<&cuteafd_loader_placement::OfficialV41Catalog>, tp: Option<usize>, sparks: bool) -> Result<(String, String)> {
    cuteafd_loader_placement::plan::fitq_prefill::reported(args.fitq_prefill, |request| {
        let mut parts = Vec::new();
        if core.runs_fitq() { parts.push(("core", request.fitq_core())); }
        else if core.runs_mul1() { parts.push(("core", request.mul1_core())); }
        if let Some(catalog) = catalog.filter(|catalog| catalog.exl3().is_some()) {
            if let Some(tp) = tp {
                parts.push(("rtx", rtx_prefill(&EngineArgs { fitq_prefill: request, ..args.clone() }, catalog, tp)?));
            }
            if sparks { parts.push(("sparks", catalog.worker_prefill_by_codebook(request)?)); }
        }
        Ok(parts)
    })
}

fn admitted_whole_layers(cfg: &GlmNextConfig, assignments: &[cuteafd_loader_placement::placement::LayerAssignment],
    gpus: usize, skip: bool) -> Result<Vec<Vec<usize>>> {
    ensure!((1..=2).contains(&gpus), "GLM Flash coordinator rank count");
    ensure!(skip || assignments.iter().enumerate().all(|(layer, assigned)|
        cfg.dense.get(layer).copied().unwrap_or(false)
            || !matches!(assigned.experts, cuteafd_loader_placement::placement::ExpertHome::RtxWhole { gpu } if usize::from(gpu) >= gpus)),
        "GLM Flash whole expert owner is outside the coordinator group");
    (0..gpus).map(|rank| admitted_expert_layers(cfg, assignments,
        cuteafd_loader_placement::placement::ExpertHome::RtxWhole { gpu: rank as u8 }, skip)).collect()
}

fn admitted_spark_layers(cfg: &GlmNextConfig, layers: &[cuteafd_loader_placement::placement::LayerAssignment],
    skip: bool) -> Result<Vec<usize>> {
    admitted_expert_layers(cfg, layers, cuteafd_loader_placement::placement::ExpertHome::Spark, skip)
}

fn admitted_step_experts(cfg: &GlmNextConfig, placement: &cuteafd_loader_placement::placement::Placement,
    skip: bool, fp8: bool) -> Result<engine::StepExperts> {
    Ok(engine::StepExperts {
        local_fp8: fp8 && !admitted_expert_layers(cfg, &placement.layers,
            cuteafd_loader_placement::placement::ExpertHome::RtxWhole { gpu: 0 }, skip)?.is_empty(),
        spark: !admitted_spark_layers(cfg, &placement.layers, skip)?.is_empty(),
        tp2: !admitted_expert_layers(cfg, &placement.layers,
            cuteafd_loader_placement::placement::ExpertHome::RtxTp2, skip)?.is_empty(),
    })
}

/// The checkpoint and native library, opened on the calling thread.
pub struct Opened {
    pub view: cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    pub expert_view: cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    pub checkpoint: Checkpoint,
    pub cfg: GlmNextConfig,
    pub library: std::sync::Arc<NativeLibrary>,
    /// The FP8 expert catalog for --local-experts.
    pub experts: Option<cuteafd_loader_placement::OfficialV41Catalog>,
}

impl Opened {
    fn fp8(&self) -> Option<&Fp8ExpertTensors> {
        self.experts.as_ref().and_then(|c| c.fp8())
    }
}

pub fn open(args: &EngineArgs) -> Result<Opened> {
    open_selected(args, false)
}

// Full serving and golden runs can bind a FITQ target. Standalone probes need a legacy catalog.
fn open_selected(args: &EngineArgs, allow_fitq2: bool) -> Result<Opened> {
    let view = args.attention.selected_view.clone().map(Ok)
        .unwrap_or_else(|| args.attention.select(&args.snapshot))?;
    let mut resolved = args.clone();
    let fitq2 = view.fitq2().is_some();
    if fitq2 {
        ensure!(allow_fitq2, "GLM Flash FITQ requires all its experts, on the cards or on Sparks, and the vision tower on a card");
        ensure!((args.split_device.is_some() || args.peers.is_some()) && !args.skip_experts
            && args.kda_nvfp4_gate.is_none() && args.decode_graphs,
            "GLM Flash FITQ requires a TP2 target, or one card with Sparks, and decode graphs");
        ensure!(args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Gpu,
            "GLM Flash FITQ requires a GPU embedding");
        fitq2::runtime::resolve_activations(&mut resolved, &view)?;
    } else {
        ensure!(
            !args.expert_swap_boundary.is_enabled(),
            "EXPERT_SWAP_BOUNDARY={} requires a FITQ 2.0 checkpoint",
            args.expert_swap_boundary
        );
    }
    let record = args.mla_kv_cache.glm_flash()?;
    let checkpoint = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_glm5_flash::FAMILIES, &view, false, false)?;
    let cfg = GlmNextConfig::from_hf(&checkpoint.config)?.with_kv_cache(record)?;
    let core = cuteafd_loader_glm5_flash::families::glm5_flash::core::CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
    normalize_checkpoint_head(&mut resolved, &view, &core);
    publish_resolved(&resolved);
    let args = &resolved;
    check_options(args)?;
    cuteafd_bench::context::set_family(cfg.family_id());
    if !fitq2 {
        header::check_kda_inputs(&checkpoint, &cfg, args.layers.unwrap_or(cfg.layers))?;
        precision::check_projection_inputs(&checkpoint, &cfg, args.layers.unwrap_or(cfg.layers))?;
    }
    if let Some(snapshot) = &args.draft {
        // A FITQ package's own mount checks its head, which it may store encoded and load as BF16.
        if !fitq2 && (core.get_weight("lm_head").is_none() && !core.native.contains_key("lm_head")) {
            let head = checkpoint.tensors.iter().find(|t| t.meta.name == "lm_head.weight")
                .context("DFlash target has no supported vocabulary head")?;
            crate::shared::speculation::dflash::check_target_head_source(&head.meta, cfg.hidden, cfg.vocab_size)?;
        }
        if dspark::is_dspark(snapshot)? {
            dspark::check_checkpoint(snapshot, cfg.hidden, cfg.vocab_size, cfg.layers)?;
        } else {
            crate::shared::speculation::dflash::check_checkpoint(snapshot, args.draft_fp8,
                args.draft_context_slots, args.draft_sequences)?;
        }
    }
    // The expert geometry is process-wide and must be fixed before the native
    // library loads (its expert helpers size rows from it).
    let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    ensure!(geometry.hidden as usize == cfg.hidden && geometry.experts as usize == cfg.experts
        && geometry.topk as usize == cfg.topk && geometry.intermediate as usize == cfg.moe_intermediate,
        "checkpoint experts do not match the GLM 5.3 Flash geometry");
    cuteafd_core::set_expert_geometry(geometry).map_err(|g| anyhow::anyhow!("expert geometry already {g:?}"))?;
    let expert_view = match args.experts_snapshot.as_deref() {
        Some(source) if source != args.snapshot => args.attention.select(source)?,
        _ => view.clone(),
    };
    let experts = if !fitq2 && args.layers.unwrap_or(cfg.layers) > cfg.dense.iter().take_while(|&&d| d).count() {
        let source = args.experts_snapshot.as_deref().unwrap_or(&args.snapshot);
        let mut catalog = cuteafd_loader_plan::plan::expert_catalog::read_expert_catalog_view_with_families(&expert_view, cuteafd_loader_glm5_flash::FAMILIES)?;
        cuteafd_loader_plan::plan::expert_catalog::select_catalog_draft_with_family(&mut catalog, &cuteafd_loader_glm5_flash::plan::families::glm5_flash::GLM5_FLASH, cuteafd_loader_plan::plan::spec::DraftOwnership::None)?;
        ensure!(catalog.fp8().is_some() || catalog.exl3().is_some(),
            "Flash experts need FP8 or EXL3; {} has none", source.display());
        Some(catalog)
    } else {
        None
    };
    let codebook = if fitq2 { Some(cuteafd_loader_io::Exl3Codebook::FitqF32) }
        else { experts.as_ref().and_then(|catalog| catalog.exl3()).map(|exl3| exl3.codebook()) };
    args.fitq_prefill.check_selected(&args.snapshot, cfg.family_id(), codebook, view.declared_view())?;
    args.fitq_decode.check_checkpoint(&args.snapshot, cfg.family_id(), codebook)?;
    if args.fitq_decode.int8() {
        check_decode(args.fitq_decode, args.resolved_decode_rows())?;
    }
    // SAFETY: the library is the cuteafd native shim built for this engine.
    let library = std::sync::Arc::new(unsafe { NativeLibrary::load(&args.native_lib) }?);
    library.cuda_set_device(args.device)?;
    crate::cli::publish_core_view(&view);
    let active_bytes: u64 = checkpoint.tensors.iter().map(|tensor| tensor.meta.byte_length).sum();
    tracing::info!(active_dense_source_bytes = active_bytes, "GLM Flash active dense source");
    Ok(Opened { view, expert_view, checkpoint, cfg, library, experts })
}

/// Context requires compact pools; heads and whole MLA owners serve whichever
/// index cache is requested (with compact tails replicated under heads and
/// owner-local under layers).
pub fn served_index_cache(requested: engine::IndexCache, _split: bool,
    attention: cuteafd_loader_placement::placement::AttentionPlacement) -> engine::IndexCache {
    use cuteafd_loader_placement::placement::AttentionPlacement;
    let cache = match attention {
        AttentionPlacement::Context => engine::IndexCache::Compact,
        AttentionPlacement::Heads | AttentionPlacement::Layers => requested,
    };
    cuteafd_bench::context::set_resolved("index-cache", match cache {
        engine::IndexCache::Keys => "keys", engine::IndexCache::Compact => "compact" });
    cache
}

/// The MLA placement an engine serves (`glm5_flash::resolve_attention` over the requested mode and
/// the build's context programs), with its programs' scratch.
fn resolve_attention(args: &EngineArgs, available: Option<engine::GlmfAttention>, split: bool)
    -> Result<engine::GlmfAttention> {
    let requested = cuteafd_loader_placement::placement::attention::parse(&args.attention_placement).map_err(anyhow::Error::msg)?;
    let attention = cuteafd_loader_glm5_flash::placement::families::glm5_flash::resolve_attention(requested,
        1 + usize::from(split), available)?;
    // Auto with pool marks keeps heads (context keeps marks in the arena).
    if requested.is_none() && args.prefix_marks == prefix::PrefixMarks::Pool {
        return Ok(engine::GlmfAttention { mode: cuteafd_loader_placement::placement::AttentionPlacement::Heads, ..attention });
    }
    Ok(attention)
}

/// This launch's program selection, from its only read of the manifest. The loaded programs, K6
/// admission and context all use it, so they can't use different records' programs.
/// A BMS record (`i4m`) is refused first, naming its absent programs, while the manifest lacks them,
/// then for every setup the stage-1 BMS engine does not serve ([`bms_setup`], [`bms_flash_gap`]).
fn select_launch(args: &EngineArgs, record: cuteafd_core::MlaKvLayout)
    -> Result<cuteafd_core::coordinator_programs::launch::SelectedManifest> {
    use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, RawManifest};
    let fallback = args.manifest.with_file_name("DSV4_PROGRAMS.json");
    let path = if !args.manifest.exists()
        && args.manifest.file_name() == Some("PROGRAMS.json".as_ref()) && fallback.exists() {
        &fallback
    } else { &args.manifest };
    let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    if record.is_bms() {
        crate::shared::bms_mla::bms::require_launchable("glm5_flash", record, &serde_json::from_slice(&bytes)?, &bms_programs(record),
            Some(bms_setup(args)))?;
        if let Some(gap) = bms_flash_gap(args) {
            return Err(cuteafd_core::BmsEngineNotWired { family: "glm5_flash", key: "MLA_KV_CACHE", choice: record.label(), gap }
                .into());
        }
    }
    Ok(launch_manifest(&RawManifest::from_manifest_bytes(&bytes)?, LaunchPrograms {
        family: "glm5_flash", record, precision: args.attention.attention_precision })?)
}

/// SparkInfer's open-page writer and seal of Flash's BMS NoPE latent pages (none for another record).
pub fn bms_programs(record: cuteafd_core::MlaKvLayout) -> Vec<crate::shared::bms_mla::bms::PageProgram> {
    crate::shared::bms_mla::bms::page_programs("glmf", record, [false])
}

impl Opened {
    /// The selected native core's charges on `devices` (rank order); their SM counts size its MUL1 prefill owners.
    fn core_admission(&self, args: &EngineArgs, layers: usize, devices: &[i32],
        attention: engine::GlmfAttention, manifest: &serde_json::Value) -> Result<Option<cuteafd_loader_glm5_flash::families::glm5_flash::core_admission::CoreCharges>> {
        use cuteafd_loader_glm5_flash::{families::glm5_flash::core::CoreInventory, families::glm5_flash::core_admission::CoreCharges, families::glm5_flash::GlmNextAttention};
        let headers = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_glm5_flash::FAMILIES, &self.view, false, false)?;
        let core = CoreInventory::for_decode(&self.cfg, &headers, args.fitq_decode.opt_in().core)?;
        core.check_decode_body(args.fitq_decode.opt_in().core)?;
        if core.projections.is_empty() && core.native.is_empty() { return Ok(None); }
        ensure!(args.kda_state == engine::KdaState::F32, "native K6 requires F32 KDA state programs");
        let owners = (attention.mode == cuteafd_loader_placement::placement::AttentionPlacement::Layers).then(|| {
            let mut next = attention.first_owner as u8;
            self.cfg.attention[..layers].iter().map(|kind| {
                let owner = next;
                if *kind == GlmNextAttention::Mla { next ^= 1; }
                owner
            }).collect::<Vec<_>>()
        });
        let draft_rows = args.draft.as_ref().map(|path| -> Result<usize> {
            let config = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
            Ok(cuteafd_loader_plan::draft_representation::flash_draft_capacity(&config,
                args.draft_context_slots, args.draft_sequences)?.block_rows)
        }).transpose()?;
        let sms = devices.iter().map(|&id| crate::shared::memory::device::Device { library: &self.library, id }
            .run(|| self.library.sm_count())).collect::<Result<Vec<_>>>()?;
        Ok(Some(CoreCharges::from_package(&self.cfg, &core, layers, devices.len(), owners.as_deref(),
            args.prefill_rows, args.prefill_waves, args.program_decode_rows(), draft_rows, args.kda_output_shard,
            args.core_precision(), &sms, manifest)?))
    }

    fn admission_inventory(&self, args: &EngineArgs, programs: &cuteafd_ffi::programs::Programs<'_>,
        layers: usize, peer: Option<i32>, attention: engine::GlmfAttention,
        selected: &cuteafd_core::coordinator_programs::launch::SelectedManifest)
        -> Result<crate::shared::inventory::RuntimeInventory> {
        let devices: Vec<_> = std::iter::once(args.device).chain(peer).collect();
        let split = devices.len() == 2;
        let core_charge = self.core_admission(args, layers, &devices, attention, selected.manifest())?;
        crate::shared::inventory::RuntimeInventory::measure(&self.library, &devices,
            crate::shared::inventory::InventoryPhase::PreWeight, |id| {
                programs.load_matching(|name| glmf_startup_program(name, split, args.resolved_decode_rows() > engine::DECODE_ROWS)
                    || core_charge.as_ref().is_some_and(|c| c.programs.iter().any(|n| n == name)))?;
                // Spark intake and the peer exchange load every registered native
                // module (`preload_native_modules` does this for every family inside
                // the same measured window); load the exchange and abort kernels
                // here too, before this device's sample, so admission sees their
                // exact occupancy (#1554). Lazy module code would otherwise land
                // after the baseline, uncharged.
                if let Some(other) = devices.iter().copied().find(|&other| other != id) {
                    self.library.cuda_enable_peer(other)?;
                    self.library.peer_exchange_initialize()?;
                    self.library.peer_abort_initialize()?;
                }
                Ok(())
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn admit_candidate<'s>(&'s self, args: &EngineArgs, programs: &cuteafd_ffi::programs::Programs<'_>, layers: usize,
        index: engine::IndexCache, marks: usize, peer: Option<i32>, context: cuteafd_loader_placement::placement::planner::Context,
        remote_draft: bool, attention: engine::GlmfAttention,
        inventory: &crate::shared::inventory::RuntimeInventory,
        selected: &cuteafd_core::coordinator_programs::launch::SelectedManifest)
        -> Result<(cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::AdmittedGlmf,
            Option<cuteafd_hostcache::config::Config>, Option<fitq2::runtime::Pending<'s>>)> {
        let fitq2 = self.view.fitq2().is_some();
        use cuteafd_loader_glm5_flash::placement::families::glm5_flash as admission;
        use cuteafd_loader_placement::placement;
        use cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfRepresentation;
        use cuteafd_loader_glm5_flash::{serving_capacity::glmf_core_step_scratch, serving_capacity::glmf_table_pages, serving_capacity::GlmfScratchOptions, serving_capacity::GlmfStepShape};
        ensure!(args.expert_window.is_none(), "solver admission does not support diagnostic expert paging");
        let devices: Vec<_> = std::iter::once(args.device).chain(peer).collect();
        let split = devices.len() == 2;
        let core_charge = self.core_admission(args, layers, &devices, attention, selected.manifest())?;
        let local_tp2_exl3 = split && args.peers.is_none() && !args.skip_experts
            && self.experts.as_ref().is_some_and(|c| c.exl3().is_some());
        let code_package = if local_tp2_exl3 { "exl3-tp2-local" } else { "*" };
        let mut program_set = placement::ProgramSet::from_names(&["glmf", "glmf2"][..], programs.names());
        if let Some(core) = &core_charge {
            program_set.names.extend(core.programs.iter().cloned());
            program_set.names.sort(); program_set.names.dedup();
        }
        let pending_code = inventory.gpus.iter().enumerate().map(|(rank, sample)| {
            let arch = placement::ArchContext::for_device(&sample.arch, sample.total_bytes);
            let code = placement::inventory::loaded_code_allowance(
                if core_charge.is_some() { "glmf-k6" } else { "glmf" }, code_package,
                split, rank as u8, arch, Some(&program_set));
            code.pending(sample.context_bytes, arch.context_bytes)
        }).collect();
        let headers = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_glm5_flash::FAMILIES, &self.view, false, false)?;
        let representation = GlmfRepresentation { kda_fp8: args.kda_fp8 != fp8::KdaFp8::Off,
            head: args.head_format, output_shard: args.kda_output_shard };
        let resident = if fitq2 {
            // FITQ constructs the embedding-home alternatives from DenseRank::prepared.
            Vec::new()
        } else {
            runtime_resident_weights(&headers, &self.cfg, layers, devices.len(), representation,
                args.token_io.embed_placement, attention)? };
        let spark_ranks = args.peers.as_deref().map_or(0, |p| p.split(',').count());
        let lanes = usize::try_from(admission::admitted_prefill_waves(attention.mode, args.prefill_waves as u64)?)?;
        let lookup = |name: &str| programs.spec(name).ok().map(|p| p.scratch.get("scratch").copied().unwrap_or(0));
        let scratch = GlmfScratchOptions { split, kda_w8: representation.kda_fp8,
            kda_fp32_partials: args.kda_fp32_partials, kda_output_shard: args.kda_output_shard,
            kda_prefill_expanded: args.kda_prefill_expanded, index_compact: index == engine::IndexCache::Compact,
            kda_state: args.kda_state.into() };
        let core = cuteafd_loader_glm5_flash::families::glm5_flash::core::CoreInventory::from_checkpoint(&self.cfg, &headers)?;
        let native = core.scratch_mask(&self.cfg, layers);
        let decode_program_rows = args.program_decode_rows();
        let decode = glmf_core_step_scratch(lookup, &self.cfg, scratch, decode_program_rows as u64, true, native)?;
        let mut prefill = glmf_core_step_scratch(lookup, &self.cfg, scratch, args.prefill_rows as u64, false, native)?;
        if args.replay_records == engine::ReplayRecords::Shared {
            prefill.programs = prefill.programs.max(cuteafd_loader_glm5_flash::serving_capacity::glm_flash_kda_replay_bytes_rows(
                &self.cfg, layers, devices.len(), decode_program_rows as u64)?);
        }
        let (table_pages, table_pool_pages) = glmf_table_pages(args.max_context as u64);
        let shape = GlmfStepShape { lead: true, split, local_experts: !args.skip_experts && !split && self.fp8().is_some(),
            tp2_experts: !args.skip_experts && split, spark: spark_ranks > 0, partial_bytes: if args.kda_fp32_partials { 4 } else { 2 },
            output_shard: args.kda_output_shard, table_pages, table_pool_pages };
        let workspaces = |spark, lanes| admission::step_workspace_demands(&self.cfg, lanes,
            args.prefill_rows as u64, decode_program_rows as u64, GlmfStepShape { spark, ..shape }, decode, prefill);
        let mut workspace = workspaces(spark_ranks > 0, lanes);
        let mut local_workspace = workspaces(false, lanes);
        if let Some(core) = &core_charge {
            let demands = core.workspace(self.cfg.hidden, "native K6 core")?;
            workspace.extend_from_slice(&demands);
            local_workspace.extend(demands);
        }
        let mut experts = self.experts.as_ref().map(|c| admission::expert_costs(c, split)).transpose()?.unwrap_or_default();
        experts.truncate(self.cfg.dense[..layers].iter().filter(|&&d| !d).count());
        if args.skip_experts { for cost in &mut experts { cost.whole = Default::default(); cost.half = Default::default(); } }
        let mut tp2_workspace = [0; 2];
        let mut expert_workspace = 0;
        if let Some(catalog) = self.experts.as_ref().filter(|_| !args.skip_experts) {
            if split {
                if let Some(tensors) = catalog.fp8() {
                    let package = args.fp8_package.clone().unwrap_or_else(|| crate::shared::experts::fp8::package_directory(
                        &args.native_lib, 2, tensors.format()));
                    for rank in 0..2 { tp2_workspace[rank] = crate::shared::experts::rtx::fp8moe::Fp8MoeTp2::plan(
                        tensors, &package, &[tensors.shape().first_layer], rank, args.expert_rows())?.workspace_bytes as u64; }
                } else {
                    tp2_workspace = [exl3_tp2_workspace(args, catalog, self.cfg.hidden)?; 2];
                }
            } else { expert_workspace = admission::expert_workspace_for_decode(catalog, Some(&args.manifest), args.expert_rows() as u64, 1,
                args.fitq_prefill, args.fitq_decode.opt_in())?; }
        }
        let sms = inventory.gpus[0].sms as usize;
        let draft_sms: Vec<_> = inventory.gpus.iter().map(|gpu| gpu.sms as u64).collect();
        let mut draft_tp2 = Vec::new();
        let (drafter_bytes, drafter_weights, drafter_scratch, drafter_requests, drafter_bridge) = args.draft.as_ref().map(|path| -> Result<_> {
            let config = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
            let capacity = cuteafd_loader_plan::draft_representation::flash_draft_capacity(&config,
                args.draft_context_slots, args.draft_sequences)?;
            let (slots, batch) = (capacity.context_slots, capacity.max_batch_sequences);
            if args.tp2_dflash {
                draft_tp2 = admission::drafter_tp2_inventory(path, capacity, &draft_sms,
                    cuteafd_loader_plan::draft_representation::GlmDraftRepresentation::from_fp8_option(args.draft_fp8),
                    args.draft_linear.code() as u8, args.draft_kv_cache)?;
                return Ok((0, placement::ResidentWeights::default(), vec![0; devices.len()], None, None));
            }
            let representation = cuteafd_loader_plan::draft_representation::GlmDraftRepresentation::from_fp8_option(args.draft_fp8);
            let (bytes, scratch) = admission::drafter_inventory(&config, slots, batch, &draft_sms,
                representation, args.draft_linear.code() as u8, args.draft_kv_cache)?;
            let requests = cuteafd_loader_plan::draft_physical::draft_device_requests(
                &config, slots, batch, &draft_sms, representation,
                args.draft_linear.code() as u8, args.draft_kv_cache)?;
            let bridge = if remote_draft { admission::drafter_bridge_inventory(&config, slots, batch)? }
                else { None };
            Ok((bytes.memory.resident, bytes.resident_weights, scratch, requests, bridge))
        }).transpose()?.unwrap_or_else(|| (0, placement::ResidentWeights::default(), vec![0; devices.len()], None, None));
        let blas_head = if fitq2 {
            fitq2::runtime::blas_head(args, &self.view)
        } else {
            args.resolved_target_head().blas_head(core.get_weight("lm_head").is_none()
                && !core.native.contains_key("lm_head") && representation.head == head::GlmfHeadFormat::Bf16)
        };
        let mut inputs = build_glmf_admission_inputs(
            args, &self.cfg, core_charge.as_ref(), layers, local_tp2_exl3 && core_charge.is_none(),
            context, attention, index, marks,
            inventory.gpus.iter().map(|gpu| (gpu.total_bytes, placement::Baseline::Measured {
                free_bytes: gpu.free_bytes })).collect(),
            pending_code, representation, blas_head, resident, workspace, local_workspace,
            experts, expert_workspace, tp2_workspace,
            drafter_bytes, drafter_weights, drafter_scratch, drafter_requests, drafter_bridge,
        )?;
        let host = cuteafd_loader_io::formats::mapped_preload::host_memory_before_process()?;
        let headroom = cuteafd_loader_placement::placement::reserve::host(host.0, args.serving_prefix.as_ref().map_or(cuteafd_loader_placement::placement::reserve::DEFAULT_HOST_FLOOR, |prefix| prefix.host_cache_headroom_bytes));
        let mut process = admission::admission::ProcessOwners::new(host, headroom);
        if !fitq2 && split && attention.mode == placement::AttentionPlacement::Layers
            && core_charge.is_none() {
            process.alternate_resident = Some(runtime_resident_weights(&headers, &self.cfg, layers, devices.len(),
                representation, args.token_io.embed_placement,
                engine::GlmfAttention { first_owner: attention.first_owner ^ 1, ..attention })?);
        }
        let geometry = if fitq2 {
            ensure!(core_charge.is_some(), "GLM Flash FITQ startup requires a selected core");
            inputs.representation.head = head::GlmfHeadFormat::Auto;
            let routed = self.cfg.dense[..layers].iter().filter(|&&dense| !dense).count();
            inputs.onboard = runtime_onboard(args, routed, routed);
            admission::admission::host_geometry_before_weights(&inputs)?
        } else {
            process.target(&headers, &inputs)?;
            admission::admission::host_geometry(&inputs)?
        };
        let (sequences, _) = args.serving_graph_policy.unwrap_or((16, args.draft.is_some()));
        let host_config = args.serving_prefix.as_ref().map(|prefix| {
            use cuteafd_engine::prefix::{FamilyLayout, MarkStore, PageOwners};
            prefix.resolve_host_config(FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::of(args.mla_kv_cache.is_bms(), true), page_rows: 256, pages: 0,
                page_bytes: usize::try_from(geometry.page_bytes)?, mark_bytes: usize::try_from(geometry.mark_bytes)?,
                draft_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT, mark_store: MarkStore::Arena,
                page_owners: if attention.mode == placement::AttentionPlacement::Context { PageOwners::Parity } else { PageOwners::Uniform }, draft_page_bytes: 0 },
                args.max_context, sequences)
        }).transpose()?.flatten();
        let host_embedding = if args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Host {
            cuteafd_loader_glm5_flash::families::glm5_flash::resident::embedding_bytes(&headers, &self.cfg)?
        } else { 0 };
        process.encoders = args.serving_encoder.iter().cloned().collect();
        process.physical_sparks = process.encoders.iter().flat_map(|encoder| encoder.spark_ranks())
            .max().map_or(0, |rank| rank + 1);
        let expert_peers = if args.serving_spark_peers.is_empty() {
            args.peers.as_deref().unwrap_or("").split(',')
                .filter(|peer| !peer.is_empty()).map(str::to_owned).collect::<Vec<_>>()
        } else { args.serving_spark_peers.clone() };
        process.spark_rank_caps = cuteafd_loader_placement::serving_capacity::spark_memory::runtime_physical_bytes(
            &expert_peers, process.physical_sparks.max(spark_ranks))?;
        process.media_cache_bytes = args.serving_media_bytes;
        process.serving(&inputs, host_config.as_ref().map_or(0, |c| c.bytes),
            host_config.as_ref().map_or(0, |c| c.chunk_bytes), host_embedding, 0)?;
        // FITQ admit_workers quotes and binds its own FP8-K32 link.
        if !fitq2 { process.spark_link(&inputs, self.checkpoint.spark_input_is_bf16())?; }
        process.push_required = crate::shared::experts::rtx::push::PushPolicy::for_snapshot(&headers.snapshot)?
            == crate::shared::experts::rtx::push::PushPolicy::Required;
        process.draft_tp2 = draft_tp2;
        if let Some(path) = &args.draft {
            process.draft(path,
                cuteafd_loader_plan::draft_representation::GlmDraftRepresentation::from_fp8_option(args.draft_fp8),
                devices.len(), args.tp2_dflash)?;
        }
        process.draft_push = self.draft_push(args)?;
        if !fitq2 && !process.push_required {
            process.mount_load = Some(admission::admission::mount_load(&headers, devices.len())?);
        }
        let (admitted, pending) = if fitq2 {
            let (admitted, pending) = fitq2::runtime::prepare_tp2(args, &self.view, inputs, sms, process)?;
            (admitted, Some(pending))
        } else {
            (admission::admission::prepare(&inputs, sms, true, process)?.admit()?, None)
        };
        // Under TP2_DFLASH auto both drafter candidates are admitted; each logs its breakdown.
        tracing::info!(target: "cuteafd::memory_policy", tp2_dflash = args.tp2_dflash, "GLM Flash admission candidate");
        cuteafd_loader_placement::placement::reserve::log_plan(&admitted.solved, "glm5_flash");
        tracing::info!(graph_reserve = ?admitted.graphs.charges(), prewarm_shapes = 0,
            phases = ?admitted.solved.phases, "GLM Flash admitted exact physical owners");
        let placement = &admitted.placement;
        ensure!(placement.movables.iter().all(|(id, gpu)| *gpu == 0 || *id == placement::MovableId::Drafter),
            "GLM Flash placement has no matching movable executor");
        cuteafd_loader_plan::placement::draft::require_home(placement, "GLM Flash",
            if remote_draft { &[0, 1] } else { &[0] })?;
        Ok((admitted, host_config, pending))
    }

    /// Builds the engine and hands it to `body`. Either KV admission keeps the prefix marks of
    /// `args.mark_arena` the caller allocates once the engine exists free, counted on the layout
    /// the engine serves (`engine.mark_slots`).
    pub fn with_engine<'s, T>(&'s self, args: &EngineArgs, body: impl FnOnce(&engine::GlmfEngine<'_>) -> Result<T>)
        -> Result<T> {
        self.with_engine_media(args, false, |_| Ok(Default::default()), body)
    }
    pub(super) fn with_engine_media<'s, T>(&'s self, args: &EngineArgs, serving: bool,
        prepare_media: impl FnOnce(Option<i32>) -> Result<crate::shared::experts::rtx::dense::Records>,
        body: impl FnOnce(&engine::GlmfEngine<'_>) -> Result<T>) -> Result<T> {
        // A head split whose GPUs lack peer access serves from --device alone, decided before any load or
        // admission. The arena is counted after both decisions (below), on the layout this engine serves:
        // each admitted GPU reserves its part of every mark (a lone GPU, the whole mark), as the prefix
        // cache then allocates.
        let probe_devices: Vec<_> = std::iter::once(args.device).chain(args.split_device).collect();
        let probe = |stage| crate::shared::inventory::startup_probe(&self.library, &probe_devices, stage, Default::default());
        let mut resolved = args.clone();
        if self.view.fitq2().is_some() {
            // Normalize before cloning any placement candidate or pricing the core.
            fitq2::runtime::resolve_activations(&mut resolved, &self.view)?.log(args.fitq_decode);
        }
        probe("contexts-before-peer")?;
        let layers = args.layers.unwrap_or(self.cfg.layers).min(self.cfg.layers);
        let core = cuteafd_loader_glm5_flash::families::glm5_flash::core::CoreInventory::from_checkpoint(&self.cfg, &self.checkpoint)?;
        if core.scratch_mask(&self.cfg, layers).kda {
            // Native K6 reduces unrotated F32 cores, not FP8 KDA partials.
            resolved.kda_fp8 = fp8::KdaFp8::Off;
            resolved.kda_fp32_partials = false;
            resolved.kda_output_shard = false;
            resolved.kda_prefill_expanded = false;
        }
        normalize_checkpoint_head(&mut resolved, &self.view, &core);
        if args.split_device.is_some()
            && crate::shared::peer_split::probed_device(&self.library, args.device, args.split_device)?.is_none() {
            resolved.split_device = None;
            resolved.kda_fp32_partials = false;
            resolved.kda_output_shard = false;
            resolved.kda_prefill_expanded = false;
        }
        probe("peer-enabled")?;
        publish_resolved(&resolved);
        cuteafd_bench::context::set_resolved("split-device", &resolved.split_device.map_or_else(|| "none".into(), |device| device.to_string()));
        let raw_args = resolved.clone();
        let args = &resolved;
        let requested_context = (args.max_context > 0).then_some(args.max_context as u64);
        let complete = args.layers.is_none_or(|n| n == self.cfg.layers);
        let mut context_args = args.clone();
        resolve_prefill(&mut context_args, complete)?;
        context_args.max_context = crate::shared::context::checkpoint_context_config(
            &self.checkpoint.config, &args.manifest, "glm5_flash", args.max_context)?;
        let args = &context_args;
        let layers = args.layers.unwrap_or(self.cfg.layers).min(self.cfg.layers);
        let active_drafts = args.draft.as_deref().map(|path| -> Result<usize> {
            let (hidden, vocab, taps, drafts) = if dspark::is_dspark(path)? {
                let cfg = dspark::DsparkConfig::read(path)?;
                (cfg.hidden, cfg.vocab, cfg.taps.clone(), cfg.drafts())
            } else {
                let cfg = crate::shared::speculation::dflash::DflashConfig::read(path)?;
                (cfg.hidden, cfg.vocab, cfg.taps.clone(), cfg.drafts())
            };
            ensure!(hidden == self.cfg.hidden && vocab == self.cfg.vocab_size && taps.iter().all(|&l| l < layers),
                "the provisional attention drafter does not fit this target");
            Ok(drafts)
        }).transpose()?;
        let attention_plan = cuteafd_loader_glm5_flash::placement::families::glm5_flash::target_attention_plan(
            active_drafts, args.attention_plan_rows)?;
        let launch = select_launch(args, self.cfg.kv_cache)?;
        let programs = self.library.programs()?.for_launch(&launch, Some(attention_plan), |name|
            glmf_startup_program(name, args.split_device.is_some(), args.resolved_decode_rows() > engine::DECODE_ROWS))?;
        programs.capacities().require_context("glm5_flash", args.max_context)?;
        // The single-copy FP8 consumers of the selected representations, before any weight loads.
        let mut needed = Vec::new();
        if args.kda_fp8 != fp8::KdaFp8::Off && args.kda_state == engine::KdaState::F32 {
            needed.extend(["glmf_kda_w8_m64", "glmf_kda_w8_m4096"]);
        }
        if core.native.get("lm_head").is_some_and(|head| head.fp8) {
            needed.push("glmf_head_block_fp8");
        } else if args.head_format == head::GlmfHeadFormat::Fp8 {
            needed.push("glmf_head_fp8");
        }
        if args.head_format == head::GlmfHeadFormat::Packed {
            // On the head's GPU: the native GEMV fixes its SM count at the first query.
            crate::shared::memory::device::Device { library: &self.library, id: args.device }.run(||
                self.library.packed_head_workspace(cuteafd_core::packed_head::PASS_ROWS as usize, self.cfg.hidden,
                    self.cfg.vocab_size)).context("--fp8-head packed needs the shared packed head kernels \
                (cuteafd_packed_head_*); this native library predates them")?;
        }
        let compact = args.index_cache == engine::IndexCache::Compact;
        if compact {
            needed.extend(["glmf_index_producer_c_m64", "glmf_index_producer_c_m4096"]);
        }
        if args.kda_state != engine::KdaState::F32 || compact {
            // The state's KDA programs and the commit a speculative verify runs: the state's, or with
            // the compact index cache the one that also rebuilds the tails (`kda_commit_c[_s16]`).
            let kda: Vec<String> = if args.kda_state == engine::KdaState::F32 { Vec::new() }
                else { ["m64", "m4096"].iter().map(|cap| if args.kda_fp8 == fp8::KdaFp8::Off { args.kda_state.program(cap) }
                    else { args.kda_state.w8_program(cap) }).collect() };
            let commit = if compact { args.kda_state.compact_commit_program() }
                else { args.kda_state.commit_program() };
            for name in kda.into_iter().chain([commit.to_string()]) {
                programs.spec(&format!("glmf_{name}")).with_context(|| format!("--kda-state {} with --index-cache {} \
                    needs program glmf_{name}; this native library predates it", args.kda_state.name(),
                    if compact { "compact" } else { "keys" }))?;
            }
        }
        if args.kda_fp32_partials {
            needed.extend(["glmf2_kda_w8_f32_m64", "glmf2_kda_w8_f32_m4096"]);
            needed.push("glmf2_add_fp32");
        }
        if args.kda_output_shard {
            ensure!(self.cfg.kda_heads * self.cfg.kda_head_dim == 2 * self.cfg.hidden && self.cfg.hidden % 2 == 0,
                "KDA output sharding needs KDA width=2*hidden and even hidden, got heads={} head_dim={} hidden={}",
                self.cfg.kda_heads, self.cfg.kda_head_dim, self.cfg.hidden);
            needed.extend(["glmf2_kda_w8_norm_m64", "glmf2_kda_w8_norm_m4096",
                "glmf2_kda_output_rows_m64", "glmf2_kda_output_rows_m4096",
                "glmf2_join_heads", "glmf2_join_rows"]);
        }
        if args.kda_prefill_expanded {
            let channel = args.kda_fp8 == fp8::KdaFp8::Channel;
            needed.push(if args.kda_output_shard {
                if channel { "glmf2_kda_w8_norm_expanded_channel_m4096" } else { "glmf2_kda_w8_norm_expanded_m4096" }
            } else if args.kda_fp32_partials { "glmf2_kda_w8_f32_expanded_m4096" }
            else if channel { "glmf2_kda_w8_expanded_channel_m4096" }
            else { "glmf2_kda_w8_expanded_m4096" });
            if args.kda_output_shard {
                needed.push(if channel { "glmf2_kda_output_rows_expanded_channel_m4096" }
                    else { "glmf2_kda_output_rows_expanded_m4096" });
            }
        }
        for name in needed {
            programs.spec(name).with_context(|| format!("--kda-fp8/--fp8-head/--index-cache compact need \
                program {name}; this native library predates it"))?;
        }
        // `--decode-rows > 64`: every wide program this configuration's steps and commits launch.
        for name in wide_decode_programs(args, &self.cfg) {
            programs.spec(&name).with_context(|| format!("--decode-rows {} needs program {name}; this build \
                exports no 128-row decode programs (build with CUTEAFD_GLMF_WIDE_DECODE_ROWS=128)", args.resolved_decode_rows()))?;
        }
        // GLM Flash's programs only (a release library carries every family's): the head split's
        // `glmf2_` share programs only with a second GPU, the wide `_m128` ones only with
        // `--decode-rows > 64`.
        let (loaded, skipped) = programs.load_matching(|name| glmf_startup_program(name, args.split_device.is_some(),
            args.resolved_decode_rows() > engine::DECODE_ROWS))?;
        tracing::info!(loaded, skipped, "GLM 5.3 Flash programs loaded on the coordinator GPU");
        // The exports behind this record's writers and readers (including `*_live` decode companions).
        let decode_cap = args.program_decode_rows();
        let decode_key = format!("glmf_sparse_mla_decode_m{decode_cap}");
        let decode_live_key = format!("{decode_key}_live");
        let producer_key = format!("glmf_mla_producer_m{decode_cap}");
        let producer_live_key = format!("{producer_key}_live");
        let rank_norm_key = format!("glmf_stage_rank_norm_m{decode_cap}");
        let rank_norm_live_key = format!("{rank_norm_key}_live");
        let precision_of = |key: &str| programs.spec(key).ok().and_then(|spec| {
            spec.geometry["attention_precision"].as_str()
                .or_else(|| (self.cfg.kv_cache == cuteafd_core::MlaKvLayout::Fp8).then_some("fp8"))
        });
        tracing::info!(record = %self.cfg.kv_cache, record_bytes = self.cfg.record_bytes(),
            attention_precision = %launch.launch().precision,
            producer = programs.export_name(&producer_key),
            producer_live = programs.export_name(&producer_live_key),
            decode = programs.export_name(&decode_key),
            decode_precision = precision_of(&decode_key),
            decode_live = programs.export_name(&decode_live_key),
            decode_live_precision = precision_of(&decode_live_key),
            prefill = programs.export_name("glmf_sparse_mla_prefill_m4096"),
            rank_norm = programs.export_name(&rank_norm_key),
            rank_norm_live = programs.export_name(&rank_norm_live_key), "GLM 5.3 Flash MLA KV records");
        probe("lead-programs")?;
        let stream_owner = std::rc::Rc::new(crate::shared::memory::device::Stream::new(
            crate::shared::memory::device::Device { library: &self.library, id: args.device })?);
        let stream = stream_owner.raw;
        // The head split's second GPU and its stream; a head split needs its share's programs
        // (`glmf2`) in this build.
        let split_device = match args.split_device {
            Some(device) if programs.spec("glmf2_kda_m64").is_ok() => Some(device),
            Some(device) => {
                tracing::info!(device, "no head-split programs (glmf2) in this build; serving from --device alone");
                None
            }
            None => None,
        };
        ensure!(!(args.kda_fp32_partials || args.kda_output_shard || args.kda_prefill_expanded)
            || split_device.is_some(),
            "KDA partial/expanded options require native head-split programs (missing glmf2_kda_m64)");
        // Resolve card-specific recipes before choosing cache and operand owners.
        let requested = cuteafd_loader_placement::placement::attention::parse(&args.attention_placement).map_err(anyhow::Error::msg)?;
        let available_manifest = if split_device.is_some() && !matches!(requested,
            Some(cuteafd_loader_placement::placement::AttentionPlacement::Heads | cuteafd_loader_placement::placement::AttentionPlacement::Layers))
            && !(requested.is_none() && args.prefix_marks == prefix::PrefixMarks::Pool) {
            Some(launch.manifest())
        } else { None };
        let available = available_manifest.map(|manifest| -> Result<_> {
            let sms = std::iter::once(args.device).chain(split_device).map(|device|
                crate::shared::peer_split::on_device(&self.library, device, || self.library.sm_count()))
                .collect::<Result<Vec<_>>>()?;
            cuteafd_loader_glm5_flash::placement::families::glm5_flash::manifest_context_for_cards_rows(
                manifest, self.cfg.heads, &sms, attention_plan, args.program_decode_rows() as u64)
        }).transpose()?.flatten();
        let attention = resolve_attention(args, available, split_device.is_some())?;
        let context_manifest = (attention.mode == cuteafd_loader_placement::placement::AttentionPlacement::Context)
            .then_some(available_manifest).flatten();
        let context_mode = (attention.mode == cuteafd_loader_placement::placement::AttentionPlacement::Context).then_some(attention);
        let index_cache = served_index_cache(args.index_cache, split_device.is_some(), attention.mode);
        if split_device.is_some() && index_cache == engine::IndexCache::Compact {
            let commit = args.kda_state.compact_commit_program();
            let name = format!("glmf2_{commit}");
            programs.spec(&name).with_context(|| format!(
                "--split-device with compact index cache needs program {name}; this native library predates it"))?;
        }
        if args.program_decode_rows() > engine::DECODE_ROWS && index_cache == engine::IndexCache::Compact {
            let cap = format!("m{}", engine::WIDE_DECODE_ROWS);
            let commit = args.kda_state.compact_commit_program();
            for name in [format!("glmf_index_producer_c_{cap}"), format!("glmf_{commit}_{cap}")]
                .into_iter().chain(split_device.is_some().then(|| format!("glmf2_{commit}_{cap}"))) {
                programs.spec(&name).with_context(|| format!(
                    "--decode-rows {} with compact index cache needs program {name}", args.resolved_decode_rows()))?;
            }
        }
        cuteafd_bench::context::set_resolved("attention-placement", &attention.mode.to_string());
        cuteafd_bench::context::set_resolved("index-cache", match index_cache { engine::IndexCache::Compact => "compact", engine::IndexCache::Keys => "keys" });
        let peer_stream_owner = match split_device {
            Some(device) => {
                ensure!(device != args.device, "--split-device must differ from --device");
                self.library.cuda_enable_peer(device)?;
                self.library.cuda_set_device(device)?;
                let peer_enabled = self.library.cuda_enable_peer(args.device);
                self.library.cuda_set_device(args.device)?;
                peer_enabled?;
                let owner = std::rc::Rc::new(crate::shared::memory::device::Stream::new(
                    crate::shared::memory::device::Device { library: &self.library, id: device })?);
                Some((device, owner))
            }
            None => None,
        };
        let peer_stream = peer_stream_owner.as_ref().map(|(device, owner)| (*device, owner.raw));
        let started = Instant::now();
        // The prefix mark arena on the layout this engine serves, its index cache resolved above:
        // both admissions reserve these marks, and `prefix_cache` allocates as many.
        let mark_slots = args.mark_arena.slots_on(&self.cfg, layers, index_cache, args.kda_state, args.prefix_rings)?;
        let loader = weights::GlmfLoader { arenas: Default::default(), library: &self.library, checkpoint: &self.checkpoint, stream,
            kda_fp8: args.kda_fp8, kda_output_shard: args.kda_output_shard,
            // A packed head lands as BF16 and packs once every operand has landed (below).
            fp8_head: args.head_format == head::GlmfHeadFormat::Fp8,
            packed_head: args.head_format == head::GlmfHeadFormat::Packed,
            kda_nvfp4: args.kda_nvfp4_gate.as_deref().map(|mode| mode == "search"),
            fp8_scales: args.fp8_scales, device: args.device,
            peers: peer_stream.iter().map(|&(device, stream)| crate::shared::peer_split::RankDevice { device, stream })
                .collect(), dense: std::rc::Rc::new(weights::DenseLoad::mount(&self.library)) };
        ensure!(!args.tp2_dflash || (split_device.is_some() && args.draft.as_ref()
            .is_some_and(|path| dspark::is_dspark(path).is_ok_and(|plain| !plain))),
            "TP2 DFlash requires two coordinator GPUs and a GQA DFlash2 checkpoint");
        // GPU1-whole has an unresolved cold-replay mismatch; keep it out of admission.
        let remote_draft = false;
        let inventory = self.admission_inventory(args, &programs, layers, split_device, attention, &launch)?;
        let routed = self.cfg.dense[..layers].iter().filter(|&&d| !d).count();
        let auto_onboard = !raw_args.expert_swap_boundary.is_enabled()
            && runtime_onboard(&raw_args, routed, routed)
                == cuteafd_loader_placement::placement::Onboard::Auto;
        let peer_list: Vec<String> = if args.serving_spark_peers.is_empty() {
            args.peers.as_deref().unwrap_or("").split(',')
                .filter(|peer| !peer.is_empty()).map(str::to_owned).collect()
        } else { args.serving_spark_peers.clone() };
        let spark_caps = cuteafd_loader_placement::serving_capacity::spark_memory::runtime_physical_bytes(
            &peer_list, peer_list.len())?;
        let admit_context = cuteafd_loader_placement::placement::planner::Context::resolve(args.max_context as u64, requested_context);
        let (admitted_args, admitted) = admit_glmf_with_local_fallback(
            &raw_args,
            context_args.clone(),
            complete,
            auto_onboard,
            &spark_caps,
            |cand| -> Result<_> {
                self.admit_candidate(cand, &programs, layers, index_cache, mark_slots,
                    split_device, admit_context, remote_draft, attention, &inventory, &launch)
            },
            |out| &out.0.solved,
        )?;
        let args = &admitted_args;
        cuteafd_bench::context::set_resolved("tp2-dflash", if args.tp2_dflash { "on" } else { "off" });
        let (mut admitted, admitted_host, mut fitq_pending) = admitted;
        let fitq2 = fitq_pending.is_some();
        if let Some(receipt) = admitted.mount_load.take() { loader.dense.admit_mount(receipt)?; }
        let (placement, admitted_graphs, working, admitted_plan) =
            (&admitted.placement, &admitted.graphs, &admitted.working, &admitted.solved);
        // The shared Ready and first-request reconciliation captures read this
        // input; without it both stages early-return as unavailable.
        cuteafd_ffi::memory_ledger::fault::set_inputs(serde_json::json!({
            "memory_reconciliation_provenance": reconciliation_provenance(&args.manifest, &args.native_lib,
                format!("snapshot/{}; draft/{:?}; context/{}; attention/{:?}; sparks/{}; prefill/{:?}",
                    self.checkpoint.snapshot.display(), args.draft, args.max_context, attention.mode,
                    working.spark_ranks, admitted_plan.decisions.prefill),
                &inventory.gpus, working.spark_ranks, &admitted_plan.decisions.onboard_layers,
                &admitted_plan.decisions.prefill)?
        }));
        let media = prepare_media(split_device)?;
        cuteafd_loader_placement::placement::executor_modes::GLM5_FLASH.check(placement)?;
        let attention = cuteafd_loader_glm5_flash::placement::families::glm5_flash::placed_attention(attention, placement);
        ensure!(placement.attention_placement == attention.mode,
            "GLM Flash admission placed {} attention, the engine serves {}",
            placement.attention_placement, attention.mode);
        tracing::info!(placement = %placement.summary(), spark_ranks = working.spark_ranks,
            prefill_lanes = working.prefill_lanes, spark_layers = ?working.spark_layers,
            attention_first_owner = attention.first_owner, "GLM Flash admission before weights");
        let devices: Vec<_> = placement.items.iter().zip(std::iter::once(args.device).chain(split_device))
            .enumerate().map(|(rank, (items, device))|
                serde_json::json!({"kind": "rtx", "index": rank, "device": device, "items": items})).collect();
        let (sequences, speculation) = args.serving_graph_policy.unwrap_or((16, args.draft.is_some()));
        tracing::info!(target: "cuteafd::placement", plan = %serde_json::json!({
            "memory_layout": {"devices": devices, "pool_tokens": placement.pool_tokens},
            "graph_shapes": 0,
            "graphs": admitted_graphs.executables,
            "speculation": speculation, "sequences": sequences,
            "attention_first_owner": attention.first_owner,
            "layer_modes": placement.layers.iter().map(|layer| layer.mode).collect::<Vec<_>>(),
        }), "GLM Flash startup plan");
        cuteafd_bench::context::set_rtx_expert_layers(placement.onboard_layers);
        let draft_gpu = cuteafd_loader_plan::placement::draft::home(placement).unwrap_or(0);
        let mut prepared_draft = if draft_gpu == 1 {
            ensure!(remote_draft, "remote drafter was not declared before admission");
            let path = args.draft.as_ref().context("admitted remote draft checkpoint")?;
            let (device, peer_stream) = peer_stream.context("remote draft needs the peer target stream")?;
            let config = serde_json::from_slice(&std::fs::read(path.join("config.json"))?)?;
            let capacity = cuteafd_loader_plan::draft_representation::flash_draft_capacity(&config,
                args.draft_context_slots, args.draft_sequences)?;
            let draft = crate::shared::speculation::dflash::DflashConfig::read(path)?;
            Some(crate::shared::draft::remote::Prepared::new(&self.library,
                crate::shared::peer_split::RankDevice { device: args.device, stream },
                crate::shared::peer_split::RankDevice { device, stream: peer_stream },
                0, "glmf-remote-dflash:taps,input,hidden,logits", crate::shared::draft::remote::decode_extent(
                    capacity.block_rows, draft.hidden, draft.vocab, 0)?)?)
        } else { None };
        probe("admission-programs")?;
        let mut selected_args = args.clone();
        selected_args.prefill_waves = usize::try_from(working.prefill_lanes)?;
        cuteafd_bench::context::ResolvedSettings::placement(placement).publish();
        cuteafd_bench::context::set_resolved("prefill-waves", &selected_args.prefill_waves.to_string());
        let args = &selected_args;

        let spark_layers = admitted_spark_layers(&self.cfg, &placement.layers, args.skip_experts)?;
        if !args.skip_experts {
            ensure!(spark_layers == working.spark_layers,
                "GLM Flash runtime Spark selection disagrees with admitted working set");
            let rtx_layers = placement.layers.iter().enumerate().filter_map(|(layer, assigned)|
                (!self.cfg.dense[layer] && matches!(assigned.experts,
                    cuteafd_loader_placement::placement::ExpertHome::RtxWhole { .. }
                    | cuteafd_loader_placement::placement::ExpertHome::RtxTp2)).then_some(layer)).collect::<Vec<_>>();
            ensure!(rtx_layers == working.rtx_layers,
                "GLM Flash runtime RTX selection disagrees with admitted working set");
        }
        let tp2_layers = admitted_expert_layers(&self.cfg, &placement.layers,
            cuteafd_loader_placement::placement::ExpertHome::RtxTp2, args.skip_experts)?;
        ensure!(tp2_layers.is_empty() || args.decode_graphs,
            "GLM Flash TP2 experts require the decode graph cache; use --decode-graphs true");
        let tp2_devices = || -> Result<[crate::shared::memory::device::Device<'_>; 2]> {
            let peer = peer_stream.context("TP2 placement without peer device")?;
            Ok([crate::shared::memory::device::Device { library: &self.library, id: args.device },
                crate::shared::memory::device::Device { library: &self.library, id: peer.0 }])
        };
        let tp2_budgets = || -> Result<[usize; 2]> {
            let budgets = placement.tp2.context("TP2 arena admission")?.peak_bytes;
            Ok([usize::try_from(budgets[0])?, usize::try_from(budgets[1])?])
        };
        let tp2_package = |manifest: &cuteafd_loader_placement::V41Exl3Manifest| crate::shared::experts::exl3::aot_layout_directory_for(
            &args.native_lib, manifest.decoder_tiers(), manifest.codebook(), "rtx-tp2");
        let execution = cuteafd_loader_placement::placement::LayerExecutionPlan::new(placement,
            cuteafd_loader_placement::placement::HopSpec {
                storage: cuteafd_loader_placement::placement::HopStorage::ReceiveSlots,
                row_bytes: 4 * self.cfg.hidden as u64 * 2,
                rows: args.prefill_rows.max(args.program_decode_rows()) as u64,
                lanes: working.prefill_lanes,
                entry_gpu: 0, head_gpu: 0,
                terminal: if peer_stream.is_some() { cuteafd_loader_placement::placement::TerminalHome::Replicated }
                    else { cuteafd_loader_placement::placement::TerminalHome::AttentionOwner },
            })?;
        use crate::shared::experts::rtx::push::{CoordinatorExperts, CoordinatorPush, PushedExperts, PushPolicy, WholeOwner};
        let push_policy = PushPolicy::for_snapshot(&args.snapshot)?;
        let embed = (!fitq2).then(|| self.embed_source()).transpose()?;
        let embedding_rank = cuteafd_loader_glm5_flash::placement::families::glm5_flash::embedding_home(placement) as usize;
        let embedding_device = crate::shared::memory::device::Device { library: &self.library,
            id: if embedding_rank == 0 { args.device } else { split_device.context("embedding peer GPU")? } };
        // Every dense rank participates, including ranks without routed experts.
        // Namespace identity alone selects push; planning cannot change that route.
        let gpus = 1 + usize::from(peer_stream.is_some());
        let whole_layers = admitted_whole_layers(&self.cfg, &placement.layers, gpus, args.skip_experts)?;
        ensure!(whole_layers.iter().skip(1).all(Vec::is_empty),
            "GLM Flash executor only binds whole experts on coordinator rank zero");
        let rtx_tp = if !tp2_layers.is_empty() { Some(2) } else { whole_layers.iter().any(|layers| !layers.is_empty()).then_some(1) };
        let (prefill, prefill_default) = if let Some(pending) = &fitq_pending {
            use cuteafd_loader_placement::placement::expert_cache::complete_layers;
            pending.reported_prefill(args, rtx_tp.is_some()
                || admitted.static_expert_cache.as_ref().is_some_and(|cache| complete_layers(&cache.plan).next().is_some()))?
        } else {
            reported_prefill(args, &core, self.experts.as_ref(), rtx_tp, !spark_layers.is_empty())?
        };
        cuteafd_bench::context::set_resolved_with_default("exl3-prefill", &prefill, &prefill_default);
        check_decode(args.fitq_decode, args.resolved_decode_rows())?;
        // The Sparks decode native FITQ 2.0 packages alone in INT8.
        if !fitq2 { args.fitq_decode.opt_in().check_spark_layers(!spark_layers.is_empty())?; }
        let (decode, decode_default) = if fitq2 { fitq2::runtime::reported_decode(args, &self.view) }
            else { (args.fitq_decode.opt_in().to_string(), "exact".into()) };
        cuteafd_bench::context::set_resolved_with_default("exl3-decode", &decode, &decode_default);
        let devices: Vec<_> = std::iter::once(args.device).chain(peer_stream.map(|(d, _)| d))
            .map(|id| crate::shared::memory::device::Device { library: &self.library, id }).collect();
        let layouts = if fitq2 { Vec::new() } else {
            let embedding = (args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Gpu)
                .then(|| embed.as_ref().context("Flash embedding source").and_then(|source|
                    source.allocation_request("embedding.table", cuteafd_loader_placement::placement::planner::EmbeddingHome::Device(embedding_rank as u8))))
                .transpose()?.map(|request| (embedding_rank, request.bytes as usize));
            weight_layout::target(&self.checkpoint, &self.cfg, execution.modes(), gpus, args.kda_fp8 != fp8::KdaFp8::Off,
                args.kda_output_shard, args.head_format, embedding)?
        };
        let arenas = layouts.into_iter().zip(&devices).map(|(layout, device)| {
            Ok((device.id, crate::shared::memory::weight_arena::DeviceWeightArena::new(*device, layout, cuteafd_core::memory_layout::ArenaTag::weights("glmf/target"))?))
        }).collect::<Result<std::collections::BTreeMap<_, _>>>()?;
        let loader = weights::GlmfLoader { arenas: std::rc::Rc::new(arenas), ..loader };
        let plan_dense = |sparks: usize| -> Result<_> {
            ensure!(dense_pushable(args), "GLM Flash NVFP4 measurement mode cannot record required push operands");
            let load = std::rc::Rc::new(weights::DenseLoad::push(&self.library));
            let planning = weights::GlmfLoader { dense: load.clone(), ..loader.clone() };
            let ((embedding, model), mut records) = crate::shared::experts::rtx::dense::recording(|| {
                embedding_device.run(|| crate::shared::token_io::TokenEmbedding::load_with(
                    &self.library, embed.as_ref().context("legacy Flash embedding source")?.clone(), args.token_io.embed_placement, || {
                        devices[0].run(|| planning.model(&self.cfg, &execution))
                    }, |name, bytes| planning.allocate(embedding_device.id, name, bytes)))
            })?;
            records.extend(load.sink.as_ref().context("push sink")?.take_all());
            records.extend(media.clone());
            let dense = crate::shared::experts::rtx::dense::plan_records(&args.snapshot, records, &devices, sparks)?;
            Ok((embedding, model, dense))
        };
        let expert_plan = || -> Result<Option<CoordinatorExperts>> {
            let catalog = self.experts.as_ref();
            if !tp2_layers.is_empty() {
                ensure!(placement.layers.iter().enumerate().all(|(layer, assigned)| self.cfg.dense[layer]
                    || !matches!(assigned.experts, cuteafd_loader_placement::placement::ExpertHome::RtxWhole { .. })),
                    "GLM Flash combined whole and TP2 expert push requires a mixed coordinator plan");
                let catalog = catalog.context("TP2 expert catalog")?;
                let budgets = tp2_budgets()?;
                let budgets = (0..2).map(|rank| {
                    let workspace = if let Some(manifest) = catalog.exl3() {
                        let geometry = cuteafd_core::expert_geometry();
                        crate::shared::experts::rtx::exl3::Exl3Tp2::workspace_bytes_for_selection(
                            &tp2_package(manifest),
                            self.cfg.hidden,
                            args.expert_rows(),
                            cuteafd_core::Exl3RowPolicy::for_geometry(geometry),
                            rtx_selection(args),
                            crate::shared::experts::rtx::exl3::Exl3Tp2::input_format_for(geometry),
                            rtx_prefill(args, catalog, 2)?.into(),
                        )?
                    } else {
                        let tensors = catalog.fp8().context("FP8 TP2 tensors")?;
                        let package = args.fp8_package.clone().unwrap_or_else(||
                            crate::shared::experts::fp8::package_directory(&args.native_lib, 2, tensors.format()));
                        crate::shared::experts::rtx::fp8moe::Fp8MoeTp2::plan(tensors, &package, &tp2_layers, rank,
                            args.expert_rows())?.workspace_bytes
                    };
                    budgets[rank].checked_sub(workspace).context("GLM Flash TP2 workspace exceeds admitted peak")
                }).collect::<Result<Vec<_>>>()?;
                return Ok(Some(CoordinatorExperts::Tp2 { layers: tp2_layers.clone(), budgets }));
            }
            let mut owners = Vec::new();
            for (rank, selected) in whole_layers.iter().enumerate() {
                if selected.is_empty() { continue; }
                let catalog = catalog.context("whole expert catalog")?;
                let peak = usize::try_from(placement.expert_ranges.get(rank).context("whole expert arena")?.peak_bytes)?;
                let selections = if catalog.exl3().is_some() {
                    let (selections, _) = crate::shared::experts::exl3::local::LocalExperts::exl3_selections(
                        &args.native_lib, catalog, 0, selected, args.expert_rows(), peak, rtx_programs(args, catalog, 1)?)?
                        .context("GLM Flash whole EXL3 package")?;
                    ensure!(selections.len() == selected.len(), "GLM Flash admitted whole EXL3 inventory does not fit");
                    selections
                } else {
                    selected.iter().map(|&layer| crate::shared::experts::layer::ExpertLayer::BackboneFull { layer }).collect()
                };
                let resident = if let Some(tensors) = catalog.fp8() {
                    let tensors = tensors.for_coordinator();
                    crate::shared::experts::fp8::Fp8Layer::bytes_for(&tensors, 1, 0, tensors.exact_slicing(1))?
                        .checked_mul(selected.len()).context("GLM Flash whole resident size overflow")?
                } else {
                    selections.iter().try_fold(0usize, |total, &selection| {
                        total.checked_add(crate::shared::experts::exl3::Exl3Weights::plan(catalog, selection)?.resident_bytes)
                            .context("GLM Flash whole resident size overflow")
                    })?
                };
                ensure!(resident <= peak, "GLM Flash whole expert residency exceeds admission");
                owners.push(WholeOwner { rank, selections, budget: resident });
            }
            Ok((!owners.is_empty()).then_some(CoordinatorExperts::Whole { owners }))
        };
        let mut coordinator_push = None;
        // Pushed Sparks start in the one group with the cards.
        let mut fitq_sparks = None;
        let admission = if let Some(pending) = fitq_pending.as_mut() {
            ensure!(pending.push.is_some() == (push_policy == PushPolicy::Required),
                "GLM Flash FITQ delivery policy changed after admission");
            if let Some(workers) = pending.workers.take() {
                let peers = args.peers.as_deref().context("missing FITQ Spark peers")?
                    .split(',').map(str::parse).collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?;
                ensure!(peers.len() == working.spark_ranks && workers.admitted().0 == spark_layers,
                    "FITQ worker selection differs from admission");
                cuteafd_loader_placement::plan::fitq_prefill::check_spark_replies(args.fitq_prefill,
                    Some(cuteafd_loader_io::Exl3Codebook::FitqF32), true,
                    cuteafd_core::spark_reply::requested().prefill(false))?;
                if push_policy == PushPolicy::Required {
                    fitq_sparks = Some((workers, peers));
                    None
                } else { Some(workers.start_with(&peers, None)?) }
            } else {
                ensure!(spark_layers.is_empty(), "missing GLM Flash FITQ Spark admission");
                None
            }
        } else if !working.spark_layers.is_empty() && args.peers.is_some() {
            let peers = args.peers.as_deref().context("worker placement handshake needs Spark peers")?
                .split(',').map(str::parse).collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?;
            let geometry = if let Some(catalog) = &self.experts { catalog.routed_experts().geometry()? }
                else { cuteafd_core::ExpertGeometry { hidden: u32::try_from(self.cfg.hidden)?,
                    experts: u32::try_from(self.cfg.experts)?, topk: u32::try_from(self.cfg.topk)?,
                    intermediate: u32::try_from(self.cfg.moe_intermediate)?, layers: u32::try_from(self.cfg.layers)?,
                    activation: cuteafd_core::ExpertActivation::SiluClamp10 } };
            let capacity = u32::try_from(args.expert_rows())?;
            let ingress = if self.checkpoint.spark_input_is_bf16() { cuteafd_core::SparkIngress::Bf16 }
                else { cuteafd_core::SparkIngress::Fp8K32 };
            let catalog = self.experts.as_ref().context("GLM Flash Spark admission requires routed expert headers")?;
            let backend = cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(catalog)?;
            let decode_handoff = backend.decode_handoff_rows(u32::try_from(args.resolved_decode_rows())?);
            let executions = cuteafd_loader_plan::plan::spark_executions::admit_family("glm5_flash",
                &backend.exports(), Some(decode_handoff), args.prefill_rows as u64, args.prefill_waves as u64)?;
            let model = cuteafd_transport::worker_selection::ModelAdmission::new(
                vec![cuteafd_core::SparkEndpoint { ring_depth: None, capacity, ingress, partial_reply_bytes: None }],
                crate::shared::placement::spark_rings(64 << 20)?, executions)?;
            let admission = plan_spark_admission(args, &self.expert_view, geometry, catalog, working, peers.len(), model)?;
            let ranks = push_policy.plan(|| {
                ensure!(admission.coordinator_pushes(), "GLM Flash Spark admission did not select required push");
                let experts = expert_plan()?;
                let planned = plan_dense(peers.len())?;
                let prepared = CoordinatorPush::prepare(&args.snapshot, self.experts.as_ref(), gpus, experts)?;
                Ok((prepared, planned))
            })?;
            let ranks = ranks.map(|((push, streams, ranks), planned)| {
                coordinator_push = Some((push, peers.len(), devices.clone(), planned));
                (streams, ranks)
            });
            Some(admission.start_with(&peers, ranks)?)
        } else {
            if !fitq2 {
                coordinator_push = push_policy.plan(|| {
                    let experts = expert_plan()?;
                    let planned = plan_dense(0)?;
                    let push = CoordinatorPush::prepare_alone_view(&self.view, self.experts.as_ref(), gpus, experts)?;
                    Ok((push, 0, devices.clone(), planned))
                })?;
            }
            None
        };
        // The admitted TP2 expert halves land inside the Spark admission window;
        // execution (modules, workspaces, routes) binds once the engine exists.
        let tp2_weights = |pushed: Option<Vec<PushedExperts<'s>>>| -> Result<crate::shared::experts::rtx::Tp2Weights<'_>> {
            let catalog = self.experts.as_ref().context("TP2 expert catalog")?;
            let (devices, budgets) = (tp2_devices()?, tp2_budgets()?);
            use crate::shared::experts::rtx::{exl3::Exl3Tp2, fp8moe::Fp8MoeTp2, Tp2Weights};
            Ok(if let Some(manifest) = catalog.exl3() {
                let package = tp2_package(manifest);
                let geometry = cuteafd_core::expert_geometry();
                // EXL3_PREFILL=int8: prefill capacities bind the FITQ WS A8 exports (#491).
                // EXL3_DECODE=rtx:int8: decode capacities bind the FITQ 2.0 routed INT8 decode exports (#1115).
                let prefill = crate::shared::experts::exl3::execution::Exl3Prefill::from(rtx_prefill(args, catalog, 2)?);
                let selection = rtx_selection(args);
                Tp2Weights::Exl3(match pushed {
                    Some(pushed) => Exl3Tp2::pushed_pair_weights(devices, catalog, geometry, [&package; 2],
                        tp2_layers.clone(), args.expert_rows(), budgets, selection, prefill,
                        pushed.into_iter().map(PushedExperts::exl3).collect::<Result<Vec<_>>>()?.try_into()
                            .map_err(|_| anyhow::anyhow!("two committed EXL3 coordinator ranks required"))?)?,
                    None => Exl3Tp2::load_pair_weights(devices, catalog, geometry, [&package; 2],
                        tp2_layers.clone(), args.expert_rows(), budgets, selection, prefill)?,
                })
            } else {
                let tensors = catalog.fp8().context("FP8 TP2 tensors")?;
                let package = args.fp8_package.clone().unwrap_or_else(||
                    crate::shared::experts::fp8::package_directory(&args.native_lib, 2, tensors.format()));
                Tp2Weights::Fp8(match pushed {
                    Some(pushed) => Fp8MoeTp2::pushed_pair_policy(devices, tensors, &package, tp2_layers.clone(),
                        args.expert_rows(), budgets, pushed.into_iter().map(PushedExperts::fp8)
                            .collect::<Result<Vec<_>>>()?.try_into()
                            .map_err(|_| anyhow::anyhow!("two committed FP8 coordinator ranks required"))?,Some(&args.fp8_prefill))?,
                    None => Fp8MoeTp2::load_pair_policy(devices, tensors, &package, tp2_layers.clone(),
                        args.expert_rows(), budgets,Some(&args.fp8_prefill))?,
                })
            })
        };
        // Gather reads the single admitted table over peer access when necessary.
        // The drafter read overlaps the committed target group.
        let draft_read = args.draft.as_deref().map(dspark::DraftRead::start).transpose()?;
        let mut pushed_whole = None;
        let mut fitq_lanes = Vec::new();
        let (embedding, ((model, mut shares), tp2)) = if let Some(pending) = fitq_pending {
            let loaded = crate::shared::placement::load_while_admitting(admission, ||
                pending.mount(&self.cfg, &admitted, &devices, media, fitq_sparks.take()))?;
            fitq_lanes = loaded.lanes;
            let shares = if peer_stream.is_some() { vec![loaded.peer] } else { Vec::new() };
            (loaded.embedding, ((loaded.model, shares), None))
        } else {
            crate::shared::placement::load_while_admitting(admission, || {
            let (pushed, loaded) = match coordinator_push.take() {
                Some((push, sparks, devices, (embedding, model, dense))) => {
                    let split = crate::shared::memory::load_timing::Split::start();
                    let (pushed, beside) = push.receive_with(devices, self.experts.as_ref(), sparks, Some(Ok(dense)), || Ok::<(), anyhow::Error>(()));
                    let pushed = push_policy.committed(pushed)?;
                    beside?;
                    split.log("glm5_flash dense push");
                    (pushed, (embedding, model))
                }
                None => (None, embedding_device.run(|| crate::shared::token_io::TokenEmbedding::load_with(&self.library,
                    embed.as_ref().context("legacy Flash embedding source")?.clone(),
                    args.token_io.embed_placement, || {
                        crate::shared::memory::device::Device { library: &self.library, id: args.device }
                            .run(|| loader.model(&self.cfg, &execution))
                    }, |name, bytes| loader.allocate(embedding_device.id, name, bytes)))?),
            };
            let tp2 = if tp2_layers.is_empty() { pushed_whole = pushed; None }
                else { Some(tp2_weights(pushed)?) };
            Ok((loaded.0, (loaded.1, tp2)))
            })?
        };
        embedding.validate_residency(embedding_device.id, admitted_plan.facts.allocations.iter()
            .filter(|owner| owner.location == cuteafd_loader_placement::placement::planner::Location::coordinator(embedding_rank as u8)
                && owner.category == cuteafd_core::memory_layout::Category::Embedding
                && owner.group == "embedding" && owner.view.is_some())
            .map(|owner| owner.bytes).sum::<u64>()).context("GLM Flash embedding admission")?;
        tracing::info!(rank = embedding_rank, device = embedding_device.id, bytes = embedding.device_bytes(),
            "GLM Flash embedding matches admission (peer-readable single residency)");
        // `--fp8-head packed`: every operand has landed (through the mount, or the committed push
        // group), so the BF16 head packs into its exact 12-bit copy and is released.
        let model = if args.head_format == head::GlmfHeadFormat::Packed {
            let weights::GlmfWeights { layers: body, norm, head } = model;
            let head = crate::shared::memory::device::Device { library: &self.library, id: args.device }.run(|| {
                let _memory_scope = cuteafd_ffi::memory_ledger::scope("weights");
                let _memory_format = cuteafd_ffi::memory_ledger::format("bf16-packed12");
                head.pack(&self.library, self.cfg.vocab_size, self.cfg.hidden, loader.arenas.get(&args.device))
            })?;
            weights::GlmfWeights { layers: body, norm, head }
        } else { model };
        let physical = devices.iter().map(|device| device.id).collect::<Vec<_>>();
        let receipt_devices = cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&physical)?;
        let mut weight_census = crate::shared::memory::receipts::Census::default();
        weight_census.owners(model.allocation_receipts(&shares, receipt_devices)?);
        weight_census.owners(embedding.allocation_receipts(receipt_devices, "glm5_flash.embedding")?);
        weight_census.normalize(cuteafd_loader_placement::placement::planner::PhaseOrder::TARGET_THEN_DRAFT)?;
        tracing::info!(owners = weight_census.receipts.iter().filter(|r| r.allocation.view.is_none()).count(),
            aliases = weight_census.receipts.iter().filter(|r| r.allocation.view.is_some()).count(),
            "GLM Flash retained weight arena census");
        probe("target-weights")?;
        let resident: usize = model.layers.iter().map(weights::GlmfLayer::bytes).sum();
        let peer_resident: usize = shares.iter().flatten().map(weights::GlmfLayer::bytes).sum();
        let single = model.check_single_residency(args.kda_fp8, args.head_format)?;
        // Header-only resident inventory uses the actual loader flags, not launcher defaults.
        if !fitq2 && args.kda_nvfp4_gate.is_none() {
            let headers = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(cuteafd_loader_glm5_flash::FAMILIES, &self.view, false, false)?;
            let expected = cuteafd_loader_glm5_flash::families::glm5_flash::resident::resident_weights_placed(
                &headers, &self.cfg, layers, 1 + usize::from(peer_stream.is_some()),
                cuteafd_loader_glm5_flash::families::glm5_flash::resident::GlmfRepresentation {
                    kda_fp8: args.kda_fp8 != fp8::KdaFp8::Off, head: args.head_format,
                    output_shard: args.kda_output_shard,
                }, attention.mode, attention.first_owner as usize).map_err(anyhow::Error::msg)?;
            let actual = resident + model.norm.buffer.bytes + model.head.bytes();
            let peer_expected = expected.get(1).map_or(0, |r| r.weights);
            ensure!(expected[0].weights == actual as u64 && peer_expected == peer_resident as u64,
                "GLM Flash uploaded weights differ from admission: lead {} versus {} bytes; peer {} versus {} bytes",
                actual, expected[0].weights, peer_resident, peer_expected);
            tracing::info!(planned_lead_bytes = expected[0].weights, resident_lead_bytes = actual,
                planned_peer_bytes = peer_expected, resident_peer_bytes = peer_resident,
                "GLM Flash shared resident inventory versus uploaded operands");
        }

        let mib = |bytes: usize| bytes as f64 / (1u64 << 20) as f64;
        tracing::info!(layers, gib = resident as f64 / (1u64 << 30) as f64,
            split_gib = peer_resident as f64 / (1u64 << 30) as f64,
            kda_fp8 = ?args.kda_fp8, fp8_prefill = %args.fp8_prefill, fitq_prefill = %args.fitq_prefill,
            fitq_decode = %args.fitq_decode.opt_in(),
            kda_bf16_mib = mib(single.kda_bf16), kda_fp8_mib = mib(single.kda_fp8),
            head = model.head.name(), head_mib = mib(single.head_bf16 + single.head_fp8 + single.head_packed),
            elapsed_ms = started.elapsed().as_millis() as u64,
            "GLM 5.3 Flash coordinator weights validated after Spark admission (one copy each; elapsed includes wait)");
        let moe = (0..layers).any(|l| !self.cfg.dense[l]);
        let reserved_units = if args.prefix_marks == prefix::PrefixMarks::Pool {
            cuteafd_loader_placement::serving_capacity::GLMF_POOL_MARK_RESERVED_UNITS } else { 0 };
        let pool_tokens = usize::try_from(placement.pool_tokens)?;
        let max_context = crate::shared::context::pool_context("glm5_flash", cuteafd_loader_placement::placement::planner::Context::resolve(args.max_context as u64, requested_context), pool_tokens)?;
        let step_experts = admitted_step_experts(&self.cfg, placement, args.skip_experts, self.fp8().is_some())?;
        let early_workspaces = if args.replay_records == engine::ReplayRecords::Shared {
            let mut settings = step_settings(args, index_cache);
            settings.max_context = max_context;
            let plan = engine::StepPlan::new(&self.library, &programs, &self.cfg, &model.layers, &model.head, step_experts, settings);
            let lanes = args.prefill_waves;
            Some(engine::StepWorkspaces::allocate(&plan, args.prefill_rows, lanes)?)
        } else { None };
        let records = early_workspaces.as_ref().map(|w| w.prefill_scratch()
            .context("shared replay records need prefill lanes")).transpose()?;
        let pages = (pool_tokens + reserved_units as usize * engine::UNIT_ROWS).div_ceil(engine::PAGE_ROWS);
        let mut engine = engine::GlmfEngine::new(&self.library, &programs, self.cfg.clone(), model, std::rc::Rc::clone(&stream_owner),
            max_context, args.prefill_rows, args.prefill_waves, args.prefill_span_rows, pages, args.slots, embedding, index_cache,
            args.kda_state, args.resolved_decode_rows(), attention_plan, records, context_mode,
            args.prefix_marks == prefix::PrefixMarks::Pool,
            &execution, step_experts)?;
        engine.set_decode_graphs(args.decode_graphs);
        probe("engine")?;
        engine.admitted_host = admitted_host;
        engine.max_pool_tokens_no_onboard = placement.max_pool_tokens_no_onboard;
        engine.spark_bf16 = self.checkpoint.spark_input_is_bf16();

        tracing::info!(index_cache = ?engine.index_cache, pool_tokens, reserved_units, "GLM 5.3 Flash DSA index cache");
        engine.kda_fp32_partials = args.kda_fp32_partials;
        engine.kda_output_shard = args.kda_output_shard;
        engine.kda_prefill_expanded = args.kda_prefill_expanded;
        engine.mark_slots = mark_slots;
        engine.target_head = args.resolved_target_head();
        // The route applies to the BF16 head only; the FP8 and packed heads run their own GEMVs.
        tracing::info!(target_head = ?engine.target_head, requested = ?args.target_head,
            fp8_head = args.head_format.setting(), head = engine.weights.head.name(),
            "GLM 5.3 Flash target head");
        if let Some((device, ref peer_owner)) = peer_stream_owner {
            engine.attach_peer(device, std::rc::Rc::clone(peer_owner), shares.pop().context("head-split shares")?, &execution)?;
            tracing::info!(device = args.device, split_device = device, attention = %attention.mode,
                "GLM 5.3 Flash head split over two GPUs");
        }
        probe("head-split")?;
        engine.fitq_prefill = args.core_precision().fitq;
        let devices = std::iter::once(args.device).chain(split_device).collect::<Vec<_>>();
        engine.bind_core(self.core_admission(args, layers, &devices, attention, launch.manifest())?)?;
        probe("core-bind")?;
        engine.validate_attention_homes(&execution)?;
        if attention.mode == cuteafd_loader_placement::placement::AttentionPlacement::Layers {
            engine.bind_layer_execution(execution)?;
        }
        if let Some(manifest) = context_manifest {
            // The solver charged selected partial scratch and full-extent staging.
            engine.attach_context(args.max_context, manifest)?;
        }
        probe("context-attach")?;
        probe("peer-exchanges")?;
        let kda = args.kda_fp8 != fp8::KdaFp8::Off || core.native.iter().any(|(stem, weight)|
            stem.contains(".self_attn.") && weight.fp8);
        engine.fp8_prefill = fp8_prefill_policy(args, kda);
        ensure!(fitq_lanes.is_empty() || tp2.is_none(), "duplicate GLM Flash TP2 lanes");
        // FITQ lanes: both ranks of a pair, or the whole layers of the one card.
        let mut whole_lane = None;
        let ranks = match (fitq_lanes.len(), tp2) {
            (0, weights) => weights.map(|weights| weights.execution()).transpose()?,
            (1, _) => { whole_lane = fitq_lanes.pop(); None }
            _ => Some(fitq_lanes.try_into().map_err(|_| anyhow::anyhow!("GLM Flash TP2 needs two lanes"))?),
        };
        if let Some(ranks) = ranks {
            probe("expert-packages")?;
            engine.install_tp2(ranks)?;
            probe("route-exchange")?;
        }
        // Spark links remain available for every layer whose admitted home is Spark.
        let spark = !spark_layers.is_empty();
        if moe {
            let local_layers = whole_layers[0].clone();
            let mut shared_fitq_lane: Option<std::rc::Rc<engine::LocalLane<'_>>> = None;
            if let Some(cache) = &admitted.static_expert_cache {
                let lane = whole_lane.take().context("missing FITQ static partial RTX lane")?;
                let shared = std::rc::Rc::new(engine::LocalLane::new(&self.library, lane)?);
                let spark_peers: Vec<std::net::SocketAddr> = args
                    .peers
                    .as_deref()
                    .unwrap_or("")
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(str::parse)
                    .collect::<std::result::Result<Vec<_>, _>>()?;
                engine.install_static_partial(
                    &self.library,
                    std::rc::Rc::clone(&shared),
                    cache,
                    &spark_peers,
                )?;
                if let Some(note) = admitted.workspace_note() { tracing::info!("GLM Flash {note}"); }
                shared_fitq_lane = Some(shared);
            }
            if !local_layers.is_empty() {
                let budget = usize::try_from(placement.expert_ranges.first().context("local expert arena admission")?.peak_bytes)?;
                let mut expert_args = args.clone();
                expert_args.local_experts = true;
                expert_args.peers = None;
                let experts = if let Some(shared) = shared_fitq_lane.take() {
                    engine::Experts::LocalNative(shared)
                } else if let Some(lane) = whole_lane.take() {
                    engine::Experts::LocalNative(std::rc::Rc::new(engine::LocalLane::new(&self.library, lane)?))
                } else {
                    let pushed = pushed_whole.take().map(|ranks| {
                        ensure!(ranks.len() == gpus, "GLM Flash committed whole rank count differs from admission");
                        let mut ranks = ranks.into_iter();
                        let owner = ranks.next().context("GLM Flash whole owner rank")?;
                        ensure!(ranks.all(|rank| rank.len() == 0), "GLM Flash dense-only ranks received unbound experts");
                        Ok(owner)
                    }).transpose()?;
                    self.experts_for_layers(&expert_args, &local_layers, Some(budget), pushed, None)?
                        .context("admitted local expert backend is missing")?
                };
                if let engine::Experts::LocalExl3(local) = &experts { local.ensure(local_layers[0], stream)?; }
                engine.install_local(local_layers, experts)?;
            }
            // The Spark workers run FITQ prefill units above 128 rows on the FITQ WS A8 fused
            // direct-reduce (#587), which replies BF16 token sums: it has no rotated FC2 rows for
            // the fused compressed reply. Refuse the combination here, before any unit is sent.
            if !fitq2 {
                cuteafd_loader_placement::plan::fitq_prefill::check_spark_replies(args.fitq_prefill,
                    self.experts.as_ref().and_then(|catalog| catalog.exl3()).map(|exl3| exl3.codebook()), spark,
                    cuteafd_core::spark_reply::requested().prefill(false))?;
            }
            if spark || args.skip_experts {
                let mut expert_args = args.clone();
                expert_args.local_experts = false;
                let route_observer = engine.route_observer();
                if let Some(experts) = self.experts_for_layers(&expert_args, &spark_layers, None, None, route_observer)? {
                    engine.set_experts(experts)?;
                }
            }
        }
        engine.bind_expert_homes(placement, &spark_layers, args.skip_experts)?;
        engine.log_input_rotations()?;
        finish_loading(&self.library, &mut engine, |engine| {
            engine.drafter = self.load_drafter(args, &programs, stream, &engine.embedding, prepared_draft.take(), draft_read,
                if args.tp2_dflash { Some(engine.draft_exchange()?) } else { None },
                crate::shared::speculation::dflash::TargetProjection::from_bf16(engine.weights.head.bf16().is_some()))?;
            engine.bind_draft_core_head()?;
            probe("draft-core")?;
            engine.attention_plan = attention_plan.validate_loaded(engine.drafter.as_ref().map(dspark::Drafter::drafts))?;
            cuteafd_bench::context::set_resolved("attention-plan-rows", &engine.attention_plan.rows().to_string());
            tracing::info!(plan_rows = engine.attention_plan.rows(), active_drafts = ?engine.attention_plan.active_drafts(),
                "GLM Flash immutable attention reduction plan");
            if let Some(dspark::Drafter::RemoteDflash(draft)) = &engine.drafter {
                let (device, stream) = peer_stream.context("remote draft lost its target producer")?;
                draft.validate_target_peer(crate::shared::peer_split::RankDevice { device, stream })?;
            }
            if let Some(dense) = self.load_dense(args, &engine.weights.layers)? { engine.set_dense_nvfp4(dense); }
            if let Some(budget) = args.l2.budget(&self.library, crate::shared::l2_prefetch::GLM_DEFAULT)? {
                engine.l2 = Some(crate::shared::l2_prefetch::L2Prefetch::new(&self.library, budget, &engine.decode_read_order())?);
                if engine.ranks() > 1 {
                    engine.attach_peer_l2(budget)?;
                }
            }
            probe("l2")?;
            if let Some(workspaces) = early_workspaces { engine.install_workspaces(workspaces)?; }
            probe("install-workspaces")?;
            if args.serving_graph_policy.is_some() { engine.prepare_serving_workspaces()?; }
            probe("serving-workspaces")?;
            probe("scoring-prefill")?;
            probe("workspaces")
        }, |engine| {
            engine.prime_tp2()?;
            if let Some(dspark::Drafter::RemoteDflash(draft)) = &engine.drafter {
                draft.prime(&engine.embedding, engine.draft_head())?;
            }
            probe("expert-prime")
        })?;
        if args.serving_graph_policy.is_some() {
            use crate::shared::draft::report::{self, Kind, Placement};
            let resolved = match &engine.drafter {
                None => None,
                Some(dspark::Drafter::Dflash2(draft)) => Some((Kind::Dflash2,
                    dflash_placement(draft.is_head_split()), 0)),
                Some(dspark::Drafter::RemoteDflash(draft)) => Some((Kind::Dflash2, Placement::Remote,
                    receipt_devices.logical_rank(draft.draft.device.id)?)),
                Some(dspark::Drafter::Dspark(_)) => Some((Kind::Dspark, Placement::Whole, 0)),
            };
            if let Some((kind, placement, lead)) = resolved {
                report::publish(report::from_plan(kind, placement, lead, &physical, admitted_plan,
                    |owner| owner.id.starts_with("glmf.draft."))?);
            }
        }
        engine.configure_packing(args.prefill_packing.unwrap_or_default())?;
        probe("packing")?;
        engine.set_decode_graph_buckets(args.decode_graph_buckets, &admitted_graphs.policies)?;
        // BMS latent pages (#419 stage 1): staging, launch rows, seal list and seal programs.
        engine.bind_bms()?;
        if let Some(dump) = crate::shared::selection_dump::shared("glm5_flash")? {
            engine.attach_selection_dump(dump)?;
        }
        let run = |engine: &engine::GlmfEngine<'_>| {
            let result = with_startup_graphs(engine.has_tp2(), args.serving_graph_policy.is_some(), || {
                engine.configure_graph_cache(admitted_graphs)?;
                for (rank, resolved) in admitted_graphs.policies.iter().enumerate() {
                    tracing::info!(rank, reserve = resolved.bytes, source = %resolved.source,
                        soft_cap = resolved.base_bytes, growth_headroom = ?resolved.growth_headroom,
                        executables = admitted_graphs.executables[rank], prewarm_shapes = 0,
                        bootstrap = admitted_graphs.bootstraps[rank], "GLM Flash graph reserve");
                }
                probe("graph-capture")
            }, || engine.check_tp2_routes(), || body(engine));
            if !self.library.is_quarantined_after_failed_drain() { probe("post-checks")?; }
            result
        };
        let result = if serving {
            engine.with_serving_owners(&self.library, run)
        } else {
            let result = run(&engine);
            drop(engine);
            result
        };
        // The retained engine still holds both Rc streams. Never try to
        // reclaim them, or mask the client-visible failure with a refcount error.
        if self.library.is_quarantined_after_failed_drain() { return result; }
        std::rc::Rc::into_inner(stream_owner).context("glm5_flash lead stream still referenced")?.destroy()?;
        if let Some((_, peer_owner)) = peer_stream_owner {
            std::rc::Rc::into_inner(peer_owner).context("glm5_flash peer stream still referenced")?.destroy()?;
        }
        result
    }

    /// The drafter `--draft` names, on `stream` (it reads only the mask token's embedding row).
    fn load_drafter<'s>(&'s self, args: &EngineArgs, programs: &'s cuteafd_ffi::programs::Programs<'s>, stream: *mut std::ffi::c_void,
        embedding: &crate::shared::token_io::TokenEmbedding<'_>, prepared: Option<crate::shared::draft::remote::Prepared<'s>>,
        read: Option<dspark::DraftRead>, exchange: Option<std::rc::Rc<crate::shared::peer_split::PeerExchange<'s>>>,
        target_projection: crate::shared::speculation::dflash::TargetProjection)
        -> Result<Option<dspark::Drafter<'s>>> {
        let Some(snapshot) = &args.draft else { return Ok(None) };
        let read = read.context("the drafter read was not started with --draft")?;
        let started = Instant::now();
        let representation = cuteafd_loader_plan::draft_representation::GlmDraftRepresentation
            ::from_fp8_option(args.draft_fp8);
        let config = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
        let capacity = cuteafd_loader_plan::draft_representation::flash_draft_capacity(&config,
            args.draft_context_slots, args.draft_sequences)?;
        let (slots, batch) = (capacity.context_slots, capacity.max_batch_sequences);
        // Admitted standalone push group of the drafter's own GPU, after the target
        // group committed; priming (RemoteDflash::new) reads only committed weights.
        let drafter = if let Some(exchange) = exchange {
            use crate::shared::speculation::dflash::{DflashConfig, DflashDrafter};
            ensure!(prepared.is_none(), "TP2 DFlash cannot use a remote single-home drafter");
            let cfg = DflashConfig::read(snapshot)?;
            ensure!(cfg.hidden == self.cfg.hidden && cfg.vocab == self.cfg.vocab_size
                && cfg.taps.iter().all(|&l| l < self.cfg.layers), "DFlash2 does not fit this target");
            let mask = embedding.host_rows(&[cfg.mask_token])?;
            let file = read.join_dflash()?;
            let devices = [args.device, exchange.device(1)].map(|id|
                crate::shared::memory::device::Device { library: &self.library, id });
            dspark::Drafter::Dflash2(crate::shared::experts::rtx::push::load_alone(snapshot,
                &devices, || {
                    let arenas = dspark::dflash_arenas(&self.library, snapshot, representation, &devices.map(|d| d.id))?;
                    DflashDrafter::load_tp2_with(&self.library, programs, target_projection, snapshot, file,
                        slots, batch, mask, true, representation, args.fp8_scales, args.draft_linear,
                        args.draft_kv_cache, exchange,
                        |device, name, bytes| dspark::draft_allocation(&self.library, &arenas, device, name, bytes))
                })?)
        } else if let Some(prepared) = prepared {
            use crate::shared::speculation::dflash::{DflashConfig, DflashDrafter};
            let cfg = DflashConfig::read(snapshot)?;
            ensure!(cfg.hidden == self.cfg.hidden && cfg.vocab == self.cfg.vocab_size
                && cfg.taps.iter().all(|&l| l < self.cfg.layers), "DFlash2 does not fit this target");
            let mask = embedding.host_rows(&[cfg.mask_token])?;
            let file = read.join_dflash()?;
            let device = prepared.stream.device;
            let draft = crate::shared::experts::rtx::push::load_alone(snapshot, &[device], ||
                device.own(|| {
                    let arenas = dspark::dflash_arenas(&self.library, snapshot, representation, &[device.id])?;
                    DflashDrafter::load_with(&self.library, programs, crate::shared::speculation::dflash::TargetProjection::Native, snapshot, file, prepared.stream.raw,
                        slots, batch, mask, true, representation, args.fp8_scales, args.draft_linear, args.draft_kv_cache,
                        |device, name, bytes| dspark::draft_allocation(&self.library, &arenas, device, name, bytes))
                }))?;
            dspark::Drafter::RemoteDflash(crate::shared::draft::remote_dflash::RemoteDflash::new(draft, prepared, target_projection)?)
        } else {
            let device = crate::shared::memory::device::Device { library: &self.library, id: args.device };
            crate::shared::experts::rtx::push::load_alone(snapshot, &[device], ||
                dspark::Drafter::load(&self.library, programs, target_projection, snapshot, stream, slots, batch,
                    embedding, self.cfg.hidden, self.cfg.vocab_size, self.cfg.layers, representation, args.fp8_scales,
                    args.draft_linear, args.draft_kv_cache, read))?
        };
        drafter.set_draft_head(args.draft_head);
        let mut physical = vec![args.device];
        if let Some(peer) = args.split_device { physical.push(peer); }
        if let dspark::Drafter::RemoteDflash(remote) = &drafter {
            if !physical.contains(&remote.draft.device.id) { physical.push(remote.draft.device.id); }
        }
        let mut census = crate::shared::memory::receipts::Census::default();
        census.owners(drafter.allocation_receipts(
            cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&physical)?)?);
        census.normalize(cuteafd_loader_placement::placement::planner::PhaseOrder::TARGET_THEN_DRAFT)?;
        tracing::info!(owners = census.receipts.iter().filter(|r| r.allocation.view.is_none()).count(),
            aliases = census.receipts.iter().filter(|r| r.allocation.view.is_some()).count(),
            "GLM Flash retained draft arena census");
        tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64, draft_head = ?args.draft_head,
            draft_linear = ?args.draft_linear, "{} drafter resident", drafter.name());
        Ok(Some(drafter))
    }

    /// The drafter's standalone push owners from its headers alone (None: no
    /// drafter, or a snapshot outside a push namespace, which mounts).
    fn draft_push(&self, args: &EngineArgs)
        -> Result<Option<cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::DraftPush>> {
        let Some(snapshot) = &args.draft else { return Ok(None) };
        cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::DraftPush::for_snapshot(snapshot,
            cuteafd_loader_plan::draft_representation::GlmDraftRepresentation::from_fp8_option(args.draft_fp8))?
            .map(|push| push.for_tp(if args.tp2_dflash { 2 } else { 1 })).transpose()
    }

    /// The one-expert NVFP4 package of ModelOpt NVFP4 dense MLPs, when `layers` have them.
    fn load_dense<'s>(&'s self, args: &EngineArgs, layers: &[weights::GlmfLayer<'_>])
        -> Result<Option<engine::DenseNvfp4<'s>>> {
        if !layers.iter().any(|layer| layer.has("nvfp4_w1")) {
            return Ok(None);
        }
        let directory = crate::shared::experts::fp8::dense_package_directory(&args.native_lib, "glmfdense");
        let dense = engine::DenseNvfp4::load(&self.library, &directory, &self.cfg, args.expert_rows())?;
        tracing::info!(package = %directory.display(), "NVFP4 dense MLPs on their own package");
        Ok(Some(dense))
    }

    fn experts_for_layers<'s>(&'s self, args: &EngineArgs, selected: &[usize], budget: Option<usize>,
        pushed: Option<crate::shared::experts::rtx::push::PushedExperts<'s>>,
        route_observer: Option<std::sync::Arc<crate::shared::experts::cache::WaveRouteObserver>>) -> Result<Option<engine::Experts<'s>>> {
        if args.skip_experts {
            return Ok(Some(engine::Experts::Skip));
        }
        let served = args.layers.unwrap_or(self.cfg.layers).min(self.cfg.layers);
        validate_expert_layers(&self.cfg, served, selected)?;
        if selected.is_empty() { return Ok(None); }
        if let Some(tensors) = self.fp8().filter(|_| args.local_experts) {
            let directory = args.fp8_package.clone()
                .unwrap_or_else(|| crate::shared::experts::fp8::package_directory(&args.native_lib, 1, tensors.format()));
            let budget = match budget { Some(bytes) => bytes, None => self.library.cuda_memory_info()?.0
                .saturating_sub(args.expert_reserve_gib.saturating_mul(1 << 30)) };
            ensure!(args.expert_window != Some(0), "--expert-window must be at least 1");
            let started = Instant::now();
            let experts = match pushed {
                Some(pushed) => crate::shared::experts::fp8::Fp8Experts::from_pushed_policy(&self.library, tensors,
                    &directory, selected, 1, 0, args.expert_rows(), budget, pushed.fp8()?, &args.fp8_prefill),
                None => crate::shared::experts::fp8::Fp8Experts::load_policy(&self.library, tensors, &directory,
                    selected, 1, 0, args.expert_rows(), budget, &args.fp8_prefill),
            }.context("local routed experts must fit with step and prefix-cache reservations; use --peers for Sparks, \
                or --expert-window N for diagnostic paging")?;
            let loads = experts.layers.len();
            tracing::info!(layers = loads, window = ?args.expert_window, elapsed_ms = started.elapsed().as_millis() as u64,
                "GLM 5.3 Flash routed experts resident on this GPU");
            return Ok(Some(engine::Experts::Local(engine::LocalExperts {
                library: &self.library, tensors, experts: std::cell::RefCell::new(experts),
                window: args.expert_window, loads: std::cell::RefCell::new(loads),
            })));
        }
        if let Some(catalog) = self.experts.as_ref().filter(|c| args.local_experts && c.exl3().is_some()) {
            let budget = match budget { Some(bytes) => bytes,
                None => self.library.cuda_memory_info()?.0.saturating_sub(12 << 30) };
            let programs = rtx_programs(args, catalog, 1)?;
            let resident = match pushed {
                Some(pushed) => {
                    let (selections, _) = crate::shared::experts::exl3::local::LocalExperts::exl3_selections(
                        &args.native_lib, catalog, 0, selected, args.expert_rows(), budget, programs)?
                        .context("GLM Flash whole EXL3 package")?;
                    ensure!(selections.len() == selected.len(), "committed EXL3 inventory exceeds admission");
                    let weights = pushed.exl3()?;
                    ensure!(weights.len() == selected.len() && weights.iter().zip(selected).all(|(weight, &layer)|
                        matches!(weight.layout.layer, cuteafd_loader_placement::V41Exl3Layer::Backbone(id) if id == layer)
                            && weight.layout.world == 1 && weight.layout.rank == 0),
                        "committed GLM Flash whole EXL3 payload differs from solved inventory");
                    let local = crate::shared::experts::exl3::local::LocalExperts::from_exl3_weights(
                        &self.library, &args.native_lib, catalog, &selections, weights, args.expert_rows(),
                        programs)?
                        .context("committed GLM Flash EXL3 backend is empty")?;
                    Some((selected.to_vec(), local))
                }
                None => None,
            };
            let loads = resident.as_ref().map_or(0, |(layers, _)| layers.len());
            return Ok(Some(engine::Experts::LocalExl3(engine::LocalExl3 {
                library: &self.library, native_lib: args.native_lib.clone(), catalog,
                resident: std::cell::RefCell::new(resident), window: selected.len(),
                layers: selected.to_vec(), max_rows: args.expert_rows(),
                budget, programs, loads: std::cell::RefCell::new(loads),
            })));
        }
        let Some(peers) = args.peers.as_deref() else { return Ok(None) };
        if selected.is_empty() { return Ok(None); }
        let peers = peers.split(',').map(str::parse).collect::<std::result::Result<Vec<std::net::SocketAddr>, _>>()?;
        let spark_world = cuteafd_transport::expert::SparkWorld::canonical(peers.len())?;
        // One link retains independent intake planes for every outstanding unit wave.
        let mut transport = crate::shared::spark_intake::SparkLink::new_waves(&self.library,
            spark_world, &peers, u32::try_from(args.expert_rows())?, cuteafd_transport::TcpTransportConfig { timing: cuteafd_transport::protocol_v2_timing_from_env(),
                timeout: std::time::Duration::from_secs(120), max_frame_bytes: 64 << 20 }, self.cfg.hidden * 2,
            args.prefill_waves, u32::try_from(args.prefill_rows)?)?;
        transport.enable_terminal_ownership(self.library.clone())?;
        if args.expert_swap_boundary.is_enabled() {
            transport.enable_masked_routes()?;
        }
        if let Some(observer) = route_observer {
            transport.set_route_observer(observer)?;
        }
        let shape = engine::spark_session_shape(&self.cfg, args.expert_rows(), self.checkpoint.spark_input_is_bf16())?;
        transport.bootstrap(&shape)?;
        let started = Instant::now();
        transport.warm_experts(&shape, selected[0], self.cfg.experts, cuteafd_transport::ExpertV2SourceKind::Prefill)?;
        tracing::info!(elapsed_ms = started.elapsed().as_millis() as u64, "Spark expert transport warm");
        let decode_handoff = match &self.experts {
            Some(catalog) => usize::try_from(
                cuteafd_loader_plan::plan::spark_executions::SparkBackend::for_catalog(catalog)?
                    .decode_handoff_rows(u32::try_from(args.resolved_decode_rows())?),
            )?,
            None => args.resolved_decode_rows(),
        };
        Ok(Some(engine::Experts::Spark { transport: std::cell::RefCell::new(transport), decode_handoff }))
    }
}

impl Opened {
    /// The checkpoint's `embed_tokens` (BF16 [vocab, hidden]).
    fn embed_source(&self) -> Result<crate::shared::token_io::EmbedSource> {
        let name = format!("{}embed_tokens.weight", weight_layout::PREFIX);
        let at = self.checkpoint.tensors.binary_search_by(|t| t.meta.name.as_str().cmp(&name))
            .map_err(|_| anyhow::anyhow!("checkpoint has no {name}"))?;
        let tensor = &self.checkpoint.tensors[at];
        crate::shared::token_io::EmbedSource::new(&self.checkpoint.snapshot, &tensor.shard, &tensor.meta,
            self.cfg.hidden)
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

pub async fn run_golden(mut args: GoldenArgs) -> Result<()> {
    if args.replay_production {
        // Attach exact-row decode graphs even when this fixed-token diagnostic has no drafter.
        args.engine.serving_graph_policy = Some((16, true));
    }
    // --resume-at captures into two arena marks (`prefix::resume_check`); pool marks take units.
    args.engine.mark_arena = if args.resume_at.is_some() && args.engine.prefix_marks == prefix::PrefixMarks::Arena {
        prefix::ArenaMarks::Slots(2) } else { prefix::ArenaMarks::None };
    args.engine.prefix_rings = args.engine.kept_ring_bytes(args.resume_at.is_some())?;
    tokio::task::spawn_blocking(move || golden(args)).await?
}

fn golden(mut args: GoldenArgs) -> Result<()> {
    args.engine.prefill_packing = Some(crate::shared::prefill_packing::PackingMode::resolve(
        args.engine.prefill_packing, args.packed_check.is_some()));
    // Golden qualification uses the same measured placement, admitted loads
    // and engine startup as serving. The standalone expert probe needs the
    // legacy catalog and does not run the target placement solver.
    if let Some(rows) = args.expert_row_check {
        let opened = open(&args.engine)?;
        return expert_rows::check(&args.engine, &opened, rows);
    }
    let opened = open_selected(&args.engine, true)?;
    opened.with_engine(&args.engine, |engine| golden_run(&args, &opened, engine))
}

/// Mean NLL of `logits` rows against the next tokens, and top-1 agreements.
/// Mean KL(golden || engine) over rows, in float64 (the golden's next-token
/// distribution against the engine's, as the published KL gates compute it).
pub use crate::shared::golden_scores::mean_kl;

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

/// Prints the per-program GPU times collected since the last read (`CUTEAFD_GLMF_PROFILE_OPS=1`; nothing
/// without it), per run of `runs`.
fn print_op_profile(engine: &engine::GlmfEngine<'_>, title: &str, runs: usize) -> Result<()> {
    let ops = engine.op_profile()?;
    if ops.is_empty() {
        return Ok(());
    }
    let runs = runs as f64;
    let total: f64 = ops.iter().filter(|(k, _)| !k.starts_with("host")).map(|(_, v)| v.0).sum();
    println!("{title} (GPU ms between events, {total:.1} ms total per {runs} runs):");
    let mut rows: Vec<_> = ops.into_iter().collect();
    rows.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
    for (label, (ms, count)) in rows {
        println!("  {label:44} {:9.2} ms  {:6.1}%  x{}", ms / runs, 100.0 * ms / total, count as f64 / runs);
    }
    Ok(())
}

fn golden_run(args: &GoldenArgs, opened: &Opened, engine: &engine::GlmfEngine<'_>) -> Result<()> {
    if engine.bms_pages() {
        // Stage 1 (#419) seals after every committed append; these tools draft, rewind, pack or
        // run several prefill waves over the target pages and stay refused until their BMS seals
        // are wired.
        let refused = [(args.draft_modes.is_some(), "--draft-modes"), (args.draft_oracle.is_some(), "--draft-oracle"),
            (args.draft_replay.is_some(), "--draft-replay"), (args.replay_check.is_some(), "--replay-check"),
            (args.geometry_trace.is_some(), "--geometry-trace"), (args.bench_verify.is_some(), "--bench-verify"),
            (args.unit_check, "--unit-check"), (args.packed_check.is_some(), "--packed-check"),
            (engine.drafter.is_some(), "a drafter (--draft)")];
        if let Some((_, tool)) = refused.iter().find(|(set, _)| *set) {
            anyhow::bail!("glm5_flash MLA_KV_CACHE={}: glmf-golden {tool} is not wired for BMS latent pages yet",
                engine.cfg.kv_cache);
        }
    }
    if let Some(sequences) = args.draft_modes {
        return speculate::draft_modes(args, engine, sequences);
    }
    if let Some(dir) = &args.draft_oracle {
        return speculate::draft_oracle(args, opened, engine, dir);
    }
    if let Some(start) = args.draft_replay {
        return speculate::draft_replay(args, opened, engine, start);
    }
    if let Some(rows) = args.replay_check {
        return speculate::replay_check(args, engine, rows);
    }
    if let Some(dir) = &args.geometry_trace {
        return speculate::geometry_trace(args, engine, dir);
    }
    if let Some(rows) = args.bench_verify {
        return speculate::bench_verify(args, engine, rows);
    }
    if args.upload_check {
        let tokens = unit_check::input_tokens(&args.golden, engine.cfg.vocab_size)?;
        let n = args.prefill.unwrap_or(tokens.len()).min(tokens.len());
        return prefix::upload_check(engine, &tokens[..n], args.prefill_chunk.unwrap_or(256));
    }
    if let Some(at) = args.resume_at {
        let tokens = unit_check::input_tokens(&args.golden, engine.cfg.vocab_size)?;
        let n = args.prefill.unwrap_or(tokens.len()).min(tokens.len());
        return prefix::resume_check(engine, &tokens, at, n,
            args.prefill_chunk.unwrap_or(engine.prefill_rows), args.resume_decode, args.resume_cold,
            args.resume_repeat, args.engine.prefix_marks, args.resume_poison_unit0);
    }
    if let Some(steps) = args.token_check {
        return token_check(args, opened, engine, steps);
    }
    if args.unit_check {
        let tokens = unit_check::input_tokens(&args.golden, engine.cfg.vocab_size)?;
        let n = args.prefill.unwrap_or(tokens.len()).min(tokens.len());
        return unit_check::unit_check(engine, &tokens[..n]);
    }
    if let Some(sequences) = args.packed_check {
        let tokens = unit_check::input_tokens(&args.golden, engine.cfg.vocab_size)?;
        return packed_check::packed_check(engine, &tokens, sequences);
    }
    if engine.drafter.is_some() {
        return speculate::draft_run(args, opened, engine);
    }
    let cfg = &opened.cfg;
    let layers = engine.weights.layers.len();
    let tokens: Vec<u32> = std::fs::read(args.golden.join("tokens.bin"))?
        .chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let mut placement = engine::Allocator::for_engine(engine).admit(tokens.len() + args.bench_decode)?;
    let row = cfg.hidden * 2;
    let stream_row = row * 4;
    let prefill = args.prefill.unwrap_or(tokens.len()).min(tokens.len());
    // Rows [first, first + n) of layer `layer`'s golden streams.
    let compare = |layer: usize, first: usize, streams: &[u8], worst: &mut Vec<f64>| -> Result<()> {
        let path = args.golden.join(format!("layer{layer:02}.bin"));
        if let Ok(golden) = std::fs::read(&path) {
            ensure!(golden.len() >= first * stream_row + streams.len(), "golden layer {layer} is short");
            let golden = &golden[first * stream_row..][..streams.len()];
            let (ours, theirs) = (bf16s(streams), bf16s(golden));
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
        }
        Ok(())
    };
    let mut worst = Vec::new();
    let started = Instant::now();
    let forced = |layer: usize| -> Option<Vec<u8>> {
        std::fs::read(args.golden.join(format!("layer{layer:02}.bin"))).ok().map(|rows| rows[..prefill * stream_row].to_vec())
    };
    // Prefill in chunks of the engine's prefill rows (teacher forcing needs one chunk).
    ensure!(!args.teacher_force || prefill <= engine.prefill_rows, "teacher forcing takes one prefill chunk");
    use std::io::Write;
    use std::hash::{Hash, Hasher};
    let reference = crate::shared::golden_scores::ReferenceRows::open(
        &args.golden.join("logits.bin"), tokens.len(), cfg.vocab_size, true)?;
    let mut metrics = crate::shared::golden_scores::RowMetrics::default();
    let mut digest = std::collections::hash_map::DefaultHasher::new();
    let mut saved_prefill = if args.nll {
        args.save_logits.as_ref().map(|dir| -> Result<_> {
            std::fs::create_dir_all(dir)?;
            std::fs::write(dir.join("tokens.bin"), tokens[..prefill].iter()
                .flat_map(|t| t.to_le_bytes()).collect::<Vec<_>>())?;
            Ok(std::io::BufWriter::new(std::fs::File::create(dir.join("logits.bin"))?))
        }).transpose()?
    } else { None };
    let mut raw_prefill = if args.nll {
        std::env::var_os("CUTEAFD_DUMP_PREFILL_LOGITS").map(|path|
            std::fs::File::create(path).map(std::io::BufWriter::new)).transpose()?
    } else { None };
    let mut logits: Option<Vec<f32>> = None;
    let mut done = 0;
    // --logits-only prefills without layer downloads (Spark prefill then runs
    // through continuous units, chunks up to the engine's prefill capacity).
    let chunk_rows = if args.logits_only && !args.teacher_force { engine.prefill_capacity() } else { engine.prefill_rows };
    while done < prefill {
        let n = chunk_rows.min(prefill - done);
        let first = done;
        let mut compare_layer = |layer, streams: &[u8]| compare(layer, first, streams, &mut worst);
        let on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>> =
            if args.logits_only && !args.teacher_force { None } else { Some(&mut compare_layer) };
        let forced = args.teacher_force.then_some(&forced as &dyn Fn(usize) -> Option<Vec<u8>>);
        if args.nll {
            let consumer = crate::shared::probe::CallbackRows::new(|position: usize, values: &[f32]| {
                let row = position.checked_sub(1).context("GLM Flash golden zero score position")?;
                ensure!(row == metrics.rows && values.len() == cfg.vocab_size,
                    "GLM Flash golden logits row order/shape differs");
                let theirs = reference.as_ref().map(|r| r.row(row)).transpose()?;
                metrics.push(values, theirs.as_deref(), tokens.get(row + 1).copied())?;
                values.iter().for_each(|v| v.to_bits().hash(&mut digest));
                for writer in [&mut saved_prefill, &mut raw_prefill].into_iter().flatten() {
                    for value in values { writer.write_all(&value.to_le_bytes())?; }
                }
                logits = Some(values.to_vec());
                Ok(())
            });
            engine.prefill_consumer(&mut placement, &tokens[done..done + n], on_layer, forced, None,
                crate::shared::probe::ScoringRows { consumer: &consumer, position: first + 1 })?
                .context("GLM Flash golden needs every target layer")?;
        } else {
            logits = engine.prefill_forced(&mut placement, &tokens[done..done + n], on_layer, forced, false)?;
        }
        done += n;
    }
    if args.nll { ensure!(metrics.rows == prefill, "GLM Flash golden prefill row coverage differs"); }
    for writer in [&mut saved_prefill, &mut raw_prefill].into_iter().flatten() { writer.flush()?; }
    let prefill_seconds = started.elapsed().as_secs_f64();
    let started = Instant::now();
    let mut decode_worst = Vec::new();
    let mut decode_logits: Vec<f32> = Vec::new();
    let mut position = prefill;
    while position < tokens.len() {
        // Over BMS pages a step never crosses a page end (the verify clamp).
        let n = bms_step_rows(engine, position, args.step_rows.min(tokens.len() - position));
        let first = position;
        let mut compare_layer = |layer, streams: &[u8]| compare(layer, first, streams, &mut decode_worst);
        let on_layer: Option<&mut dyn FnMut(usize, &[u8]) -> Result<()>> =
            if args.logits_only { None } else { Some(&mut compare_layer) };
        let step = &tokens[position..position + n];
        let logits = if args.spec_steps {
            let logits = engine.verify_spec(&mut [(&mut placement, n)], step)?;
            engine.commit(&[(placement.slot, 0, n)])?;
            logits
        } else {
            engine.verify(&mut [(&mut placement, n)], step, on_layer)?
        };
        if let Some(logits) = logits {
            decode_logits.extend(logits);
        }
        // Teacher-forced rows are committed: seal the BMS pages they completed.
        engine.seal_committed(&[(&placement, position)])?;
        position += n;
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
            let golden = reference.as_ref().context("decode diagnostics need golden logits")?;
            let mut metrics = crate::shared::golden_scores::RowMetrics::default();
            for (row, values) in decode_logits.chunks_exact(vocab).enumerate() {
                let theirs = golden.row(prefill + row)?;
                metrics.push(values, Some(&theirs), tokens.get(prefill + row + 1).copied())?;
            }
            println!("{}", metrics.context_only_line("decode"));
        }
    }
    if args.bench_prefill > 0 {
        *engine.profile.borrow_mut() = [0.0; 3];
        engine.op_profile()?;
        let n = args.bench_prefill_tokens.unwrap_or(prefill.min(engine.prefill_capacity()));
        let long: Vec<u32> = tokens.iter().copied().cycle().take(n).collect();
        let mut allocator = engine::Allocator::for_engine(engine);
        let _held = allocator.admit(tokens.len() + args.bench_decode)?;
        let mut times = Vec::new();
        for _ in 0..args.bench_prefill {
            let mut fresh = allocator.admit(n)?;
            let started = Instant::now();
            for chunk in long.chunks(engine.prefill_capacity()) {
                engine.prefill(&mut fresh, chunk, None)?;
            }
            times.push(started.elapsed().as_secs_f64());
            allocator.release(fresh);
        }
        times.sort_by(f64::total_cmp);
        let median = times[times.len() / 2];
        let phases = std::mem::take(&mut *engine.profile.borrow_mut());
        println!("prefill bench phases per prefill: GPU until the expert exchange {:.1} ms, Spark exchange {:.1} ms",
            1e3 * phases[0] / times.len() as f64, 1e3 * phases[1] / times.len() as f64);
        println!("prefill bench: {n} tokens through {layers} layers, median {:.1} ms ({:.0} tok/s), min {:.1} ms",
            1e3 * median, n as f64 / median, 1e3 * times[0]);
        print_op_profile(engine, "prefill ops per prefill", times.len())?;
    }
    if args.bench_decode > 0 {
        *engine.profile.borrow_mut() = [0.0; 3];
        engine.op_profile()?;
        let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i as u32);
        let mut token = tokens[placement.len.min(tokens.len() - 1)];
        let mut times = Vec::new();
        let mut produced = Vec::new();
        // FNV-1a over every step's logits bits (bit-identity checks between builds).
        let mut digest = 0xcbf2_9ce4_8422_2325u64;
        for _ in 0..args.bench_decode {
            let started = Instant::now();
            let before = placement.len;
            let logits = engine.verify(&mut [(&mut placement, 1)], &[token], None)?;
            engine.seal_committed(&[(&placement, before)])?;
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
        let steps = times.len() as f64;
        println!("decode bench: {} steps through {layers} layers, median {:.2} ms (min {:.2}, max {:.2}); \
            per step: GPU until the expert exchanges {:.2} ms, Spark exchanges {:.2} ms, head {:.2} ms; \
            logits digest {digest:016x}; tokens {:?}", times.len(),
            1e3 * times[times.len() / 2], 1e3 * times[0], 1e3 * times[times.len() - 1], 1e3 * profile[0] / steps,
            1e3 * profile[1] / steps, 1e3 * profile[2] / steps, &produced[..produced.len().min(16)]);
        print_op_profile(engine, "decode ops per step", times.len())?;
    }
    let loads = match engine.experts() {
        Some(engine::Experts::Local(local)) => format!(", {} FP8 expert layer loads", local.loads.borrow()),
        Some(engine::Experts::LocalExl3(local)) => format!(", {} EXL3 expert layer loads", local.loads.borrow()),
        _ => String::new(),
    };
    println!("prefill: {prefill} tokens through {layers} layers in {prefill_seconds:.2} s{loads}");
    if let (Some(dir), Some(logits), true) = (&args.save_logits, &logits, args.nll) {
        std::fs::create_dir_all(dir)?;
        std::fs::write(dir.join("attention.json"), serde_json::to_vec_pretty(&serde_json::json!({
            "mode": opened.view.mode(), "bundle_fingerprint": opened.view.fingerprint(),
            "config": opened.view.config_name(), "index": opened.view.index_name(),
            "fp8_recipe": (opened.view.mode() == cuteafd_loader_placement::plan::checkpoint::CoreView::Fp8Compact)
                .then_some(cuteafd_loader_placement::plan::checkpoint::view::FP8_RECIPE),
        }))?)?;
    }
    let Some(golden) = reference.as_ref() else {
        if args.nll {
            println!("prefill logits: {prefill} rows | mean NLL engine {:.4} | logits digest {:016x}",
                metrics.nll / metrics.scored.max(1) as f64, digest.finish());
        }
        return Ok(());
    };
    if let Some(logits) = logits {
        if args.nll {
            println!("{}", metrics.context_only_line("prefill"));
        }
        let last = golden.row(prefill - 1)?;
        let (cosine, _) = similarity(&logits, &last);
        let argmax = |l: &[f32]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(i, _)| i);
        println!("last-row logits: argmax engine {} golden {} cosine {cosine:.6}", argmax(&logits), argmax(&last));
    }
    Ok(())
}

/// Rows of a teacher-forced golden step at `position` of at most `rows`: over BMS pages it ends in
/// the page its first row opens ([`cuteafd_core::max_verify_drafts`]), so it commits and seals
/// that page before a later row stages; otherwise `rows`.
fn bms_step_rows(engine: &engine::GlmfEngine<'_>, position: usize, rows: usize) -> usize {
    if engine.bms_pages() { rows.min(cuteafd_core::max_verify_drafts(position) + 1) } else { rows }
}

/// `--token-check N`: prefill the golden prompt, then [`crate::shared::token_io::gate`]
/// over N greedy decode steps.
fn token_check(args: &GoldenArgs, opened: &Opened, engine: &engine::GlmfEngine<'_>, steps: usize) -> Result<()> {
    let mut tokens = unit_check::input_tokens(&args.golden, engine.cfg.vocab_size)?;
    if let Some(p) = args.prefill {
        tokens.truncate(p);
    }
    let mut allocator = engine::Allocator::for_engine(engine);
    let mut placement = allocator.admit(tokens.len() + steps + 1)?;
    let mut last = None;
    for chunk in tokens.chunks(engine.prefill_capacity()) {
        last = engine.prefill_device(&mut placement, chunk)?;
    }
    let last = last.ok_or_else(|| anyhow::anyhow!("--token-check needs every layer"))?.row_host(&opened.library, 0)?;
    let first = cuteafd_core::TargetSamplingParams::greedy().select_token(&last, None, 0)? as u32;
    let result = crate::shared::token_io::gate(&opened.library, &engine.embedding, first, steps, |token| {
        let start = placement.len;
        let logits = engine.verify_device(&mut [(&mut placement, 1)], &[token], false)?
            .ok_or_else(|| anyhow::anyhow!("decode needs every layer"))?;
        engine.seal_committed(&[(&placement, start)])?;
        Ok(logits)
    });
    allocator.release(placement);
    result
}

fn dflash_placement(head_split: bool) -> crate::shared::draft::report::Placement {
    use crate::shared::draft::report::Placement;
    if head_split { Placement::Split } else { Placement::Whole }
}

#[cfg(test)]
#[test]
fn drafter_report_matches_the_selected_head_split() -> anyhow::Result<()> {
    use crate::shared::draft::report::{self, Kind, Placement, Rank, tests::{owner, plan}};
    for split in [false, true] {
        let mut owners = vec![owner(0, 200)];
        if split { owners.push(owner(1, 130)); }
        let layout = report::admitted(Kind::Dflash2, dflash_placement(split), 0, &[4, 7], &plan(owners))?;
        assert_eq!(layout.placement, Some(if split { Placement::Split } else { Placement::Whole }));
        assert_eq!(layout.ranks, if split { vec![Rank::CudaRank(4), Rank::CudaRank(7)] } else { vec![Rank::CudaRank(4)] });
        assert_eq!(layout.lead, Some(Rank::CudaRank(4)));
    }
    Ok(())
}
