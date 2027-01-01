//! DeepSeek V4.1 CLI argument structs (`serve-native` / `v41-golden`).
use clap::Args;
use std::path::PathBuf;

pub use crate::shared::cli::EngramPlacementArg;

#[derive(Debug, Args)]
pub struct NativeServeArgs {
    /// Shared MLA quality tier, independent of KV storage.
    #[arg(long, default_value = "bf16")]
    pub attention_precision: cuteafd_core::attention::AttentionPrecision,
    /// Bounded decode/verify CUDA graph replay; false runs decode eagerly and charges no reserve.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub decode_graphs: bool,
    /// Zero-waste `*d_live_rows` decode/verify graph buckets (`auto`, `on`, `off`):
    /// bucket ladder `[1, 4, 8, 16, 32, 48, 64]` (plus `[96, 128]` for wide decode).
    /// `deepseek_v41` is qualified: `on` captures buckets (failing closed when `*_live` symbols
    /// or route thresholds are missing) and `auto` does the same but keeps exact-row graphs
    /// when anything is missing.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    /// Count executed backbone expert routes by phase (disable with =false).
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set, num_args = 0..=1,
        default_missing_value = "true", require_equals = true)]
    pub expert_usage: bool,
    #[arg(skip)]
    pub expert_usage_reader: cuteafd_core::expert_usage::Reader,
    /// V4.1 decode lanes: 1 or 2 (default 1 on 1× RTX, 2 on 2× RTX; one at concurrency 1).
    /// Serve replaces unset with the resolved count before any allocation.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=2))]
    pub decode_lanes: Option<u8>,
    /// Decode/verify row budget per lane: `auto` (64) or 1..=256 within
    /// concurrency * (max_draft + 1) (`DECODE_ROWS`). Serve resolves this once
    /// at boot before any allocation.
    #[arg(long, default_value = "auto")]
    pub decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    /// Host RAM preload policy for mapped tables: `auto` (default: applies an
    /// 8 GiB cap to preload ONLY separate split per-row scale tensors when
    /// mapped tables stay local, the host has at least 64 GB of RAM installed
    /// (`MemTotal >= 60 GiB`), and the scales fit after fixed host owners and
    /// local host cache; never preloads full row tables, never pushes
    /// `HOST_CACHE_PLACEMENT=auto` to Sparks, and lets `ENGRAM_PLACEMENT=auto`
    /// promote to Spark), `0` (disable preload), or a positive GiB cap (every
    /// table when all fit and the runtime preloads rows, else all separate
    /// per-row scales when they fit).
    #[arg(long, default_value = "auto", value_parser = crate::shared::cli::parse_scale_preload_gib)]
    pub mapped_scale_preload_gib: cuteafd_loader_plan::plan::ScalePreloadSetting,
    /// After readiness, read both Engram tables once into the page cache on a
    /// background thread (skipped unless available host memory holds them plus
    /// 16 GiB). For checkpoint stores with slow random reads.
    #[arg(long)]
    pub engram_warm: bool,
    /// V4.1 Engram table placement (`ENGRAM_PLACEMENT`): `auto`, `local`, or `spark` (default `auto`).
    /// `auto` is fit-driven across all Spark topologies (`SPARK_COUNT > 0`) with ABI-supported
    /// 264 B/row FP8/StridedPLE Engram tables: it uses `spark` whenever local preload leaves Engram
    /// bytes un-preloaded, `--engram-warm` is off, Spark leftovers fit after `remote-arena/kv`, all
    /// Spark peers share one coordinator RDMA endpoint, and every Spark commits (staying `local`
    /// naturally when Spark RAM or RDMA routing is unavailable, or falling back to mapped-only
    /// `local` if a Spark declines). Verified `1xRTX (96 GB) + 4xSpark` FP8/StridedPLE cells promote
    /// silently; unverified cells emit a structured `[UNQUALIFIED_WORK]` warning on live attach.
    /// `spark` refuses `--engram-warm` and explicit nonzero `--mapped-scale-preload-gib`.
    #[arg(long, value_enum, default_value_t = EngramPlacementArg::Auto)]
    pub engram_placement: EngramPlacementArg,
    /// Local device resolved from the global --vision flag before admission.
    #[arg(skip)]
    pub vision_gpu: u8,
    /// Checked Spark vision replicas; omitted for local RTX fallback.
    #[arg(long)]
    pub vision_peers: Option<String>,
    #[arg(long, requires = "vision_peers")]
    pub encoder_plan_hash: Option<String>,
    #[arg(long, requires = "vision_peers")]
    pub encoder_revision: Option<String>,
    /// Int8 prefill of the routed EXL3 experts: auto (once its quality is checked), int8 (refuses a package
    /// without int8 programs) or exact. The drafter stays exact.
    #[arg(long = "exl3-prefill", env = "CUTEAFD_EXL3_PREFILL", default_value = "auto")]
    pub fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    /// Opt in to native MUL1 routed decode with rtx:int8. Auto and exact use 16 bits.
    /// FITQ dense and routed decode selection for V4.1.
    #[arg(long = "exl3-decode", env = "CUTEAFD_EXL3_DECODE", default_value = "auto")]
    pub fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request,
    /// Embedding placement: pinned mapped RAM on <=32 GiB, GPU otherwise; explicit overrides win.
    #[arg(long, alias = "embed-placement", value_enum)]
    pub embedding_placement: Option<crate::shared::token_io::EmbedPlacement>,
    /// Force one RTX or the distributed two-RTX layout (automatic launcher selection is pending).
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=2))]
    pub rtx_gpus: u32,
    // Per-switch promotion/deletion evidence: https://github.com/tpurtell/cuteafd/issues/404.
    /// Experimental TP2 attention with replicated KV; requires two RTX GPUs.
    #[arg(long)]
    pub tp2_attention: bool,
    /// Experimental TP2 query-B projection; independent of TP2 attention, requires two RTX GPUs.
    #[arg(long)]
    pub tp2_query_projection: bool,
    /// Experimental TP2 output-B projection; independent of other TP2 switches, requires two RTX GPUs.
    #[arg(long)]
    pub tp2_output_projection: bool,
    /// Experimental native dSpark routed-expert TP2; requires --dspark and two RTX GPUs.
    #[arg(long)]
    pub tp2_dspark_experts: bool,

    /// Maximum tokens per prefill step. Storage rounds up to an AOT capacity
    /// (80, 256, 1024, or 4096); all expert peers must support that capacity.
    #[arg(long, default_value_t = 80, value_parser = clap::value_parser!(u32).range(80..=4096))]
    pub prefill_batch_tokens: u32,

    /// Pack queued cold short prompts; exact requires attested arithmetic routes.
    #[arg(long, default_value = "unrestricted")]
    pub prefill_packing: crate::shared::prefill_packing::PackingMode,

    /// Prefill units in flight (the deployment's prefill_waves): one slot
    /// pass each on the shared storage set.
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(1..=4))]
    pub prefill_waves: u8,
    /// The reserve the units are cut from (the deployment's
    /// prefill_reserve_rows: 8192, or the planner's fit cap below it).
    #[arg(long, default_value_t = 8192, value_parser = clap::value_parser!(u32).range(64..=8192))]
    pub prefill_reserve_rows: u32,

    /// Total prompt plus generated tokens; compressed cache is reserved at startup.
    #[arg(long, default_value = "auto", value_parser = crate::shared::context::parse_tokens::<u32>)]
    pub max_context_tokens: u32,

    #[command(flatten)]
    pub loop_abort: crate::shared::loop_abort::LoopAbortArgs,

    /// Exact global KV/index byte budget (B/MB/GB/MiB/GiB), rounded down to page groups.
    #[arg(long)]
    pub kv_pool_size: Option<crate::shared::memory::budget::ByteSize>,

    /// Aggregate logical KV tokens; 0 selects planner admission. Omit to keep
    /// the existing V4.1 pool policy. Cannot be combined with --kv-pool-size.
    #[arg(long, conflicts_with = "kv_pool_size")]
    pub pool_tokens: Option<u64>,

    /// Complete bottom-up RTX routed layers: auto fills available memory, or 0..40.
    #[arg(long, default_value = "auto")]
    pub rtx_expert_layers: crate::shared::memory::budget::LocalLayers,

    /// Opt-in `#1579` FITQ 2.0 partial/online RTX expert cache swap boundary:
    /// `off` (default), `static`, or `on` (1×RTX + 1..=8 Sparks, 1 decode lane, FITQ 2.0 only).
    #[arg(
        long,
        env = "EXPERT_SWAP_BOUNDARY",
        default_value = "off",
        value_parser = parse_v41_expert_swap_boundary
    )]
    pub expert_swap_boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,

    /// Hidden diagnostic cap (bytes) on the partial expert cache arena (`EXPERT_SWAP_BOUNDARY=static|on`).
    #[arg(long, hide = true)]
    pub expert_static_budget_bytes: Option<u64>,

    /// Hidden diagnostic JSON file mapping numeric layer IDs to preferred expert orderings.
    #[arg(long, hide = true)]
    pub expert_static_ranking_json: Option<PathBuf>,

    /// Where `EXPERT_SWAP_BOUNDARY=on` saves the experts' decode use; from the server's `--usage-dir`.
    #[arg(skip)]
    pub saved_use: Option<cuteafd_loader_placement::placement::saved_use::SavedUseDir>,


    /// Maximum active requests, shared by both execution lanes.
    #[arg(long, default_value_t = 16, value_parser = clap::value_parser!(u32).range(1..=64))]
    pub concurrency: u32,

    /// Buffered HTTP jobs; defaults to concurrency. At most this many additional callers wait.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=4096))]
    pub http_queue_depth: Option<u32>,

    /// Maximum wait for space in the HTTP job queue; zero rejects immediately.
    #[arg(long, default_value_t = 25000)]
    pub http_queue_wait_ms: u64,

    /// Prefix cache (`--prefix-cache-*`, `--host-cache-*`, `--prefix-point-*`) and the output
    /// limit and KV decode reservation (`--max-output-tokens`, `--kv-*`).
    #[command(flatten)]
    pub prefix: crate::shared::prefix::PrefixArgs,

    /// Immutable decode/verify attention reduction width; auto uses active draft limit + 1.
    #[arg(long, env = "CUTEAFD_ATTENTION_PLAN_ROWS")]
    pub attention_plan_rows: Option<usize>,

    /// Enable greedy RTX dSpark proposal generation and target verification.
    #[arg(long)] pub dspark: bool,
    #[command(flatten)]
    pub draft_length: crate::shared::draft::length::DraftLength,
    /// Compatibility spelling: decode lanes always advance independently.
    #[arg(long, hide = true)]
    pub independent_decode_lanes: bool,
    /// Let the live console at `/` show generated token text. Only viewers
    /// holding the console unlock cookie receive it (bench runs excepted).
    #[arg(long, env = "CUTEAFD_CONSOLE_TEXT", num_args = 0..=1, default_value = "true",
        default_missing_value = "true", value_parser = clap::builder::BoolishValueParser::new())]
    pub console_text: bool,
    // `--l2-prefetch` (off by default for V4.1): one-lane decode/verify passes
    // prefetch the next layer's weights into L2 while a layer's experts are out.
    #[command(flatten)]
    pub l2: crate::shared::l2_prefetch::L2PrefetchArgs,
    #[command(flatten)]
    pub api: crate::shared::api::ApiArgs,
    /// `--decode-share`: running requests keep this share of the time while
    /// prompts prefill a call at a time (0: whole prompts before the next step).
    #[command(flatten)]
    pub decode_share: crate::shared::prefill_share::DecodeShareArgs,

    #[arg(long)] pub snapshot: PathBuf,
    /// Checkpoint that supplies the Engram tables of an EXL3 `--snapshot`, which stores none; defaults to the
    /// pinned official checkpoint in the same hub cache.
    #[arg(long)] pub engram_snapshot: Option<PathBuf>,
    /// Checkpoint that supplies the dSpark drafter of a FITQ 2.0 `--snapshot`, whose own copy is BF16; only its
    /// drafter shards have to be present. Defaults to the pinned official checkpoint in the same hub cache.
    #[arg(long)] pub drafter_snapshot: Option<PathBuf>,
    /// Public model id; defaults to the snapshot's Hugging Face id.
    #[arg(long)] pub model_id: Option<String>,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")] pub native_lib: PathBuf,
    #[arg(long,value_delimiter=',',num_args=1..)] pub peers: Vec<std::net::SocketAddr>,
    #[arg(long,default_value="127.0.0.1:8000")] pub listen: String,
}

impl NativeServeArgs {
    pub fn resolve_vision_gpu(&mut self, vision: cuteafd_loader_plan::plan::MediaMode) -> anyhow::Result<()> {
        use cuteafd_loader_plan::plan::MediaMode;
        if let MediaMode::Rtx(rank) = vision {
            anyhow::ensure!(self.vision_peers.is_none(), "RTX vision conflicts with --vision-peers");
            let gpu = rank.unwrap_or(0);
            anyhow::ensure!(gpu < self.rtx_gpus as usize, "vision GPU {gpu} outside --rtx-gpus {}", self.rtx_gpus);
            self.vision_gpu = u8::try_from(gpu)?;
        }
        Ok(())
    }

    pub fn adaptive_dspark(&self) -> bool {
        self.dspark && self.draft_length.draft_length.is_none()
    }
    /// Resolved decode lanes: explicit `--decode-lanes`, else 1 when expert paging is enabled,
    /// else 1 on 1× RTX and 2 on 2× RTX (1 at C1).
    pub fn resolved_decode_lanes(&self) -> u8 {
        cuteafd_loader_plan::plan::resolve_decode_lanes_for_boundary(
            "deepseek_v41",
            self.decode_lanes,
            u64::from(self.concurrency),
            self.rtx_gpus as usize,
            self.expert_swap_boundary,
        )
        .unwrap_or_else(|_| {
            self.decode_lanes.unwrap_or(
                if self.rtx_gpus >= 2 && !self.expert_swap_boundary.is_enabled() {
                    2
                } else {
                    1
                },
            )
        })
    }
    /// Resolved decode/verify row budget (64 when `auto`/unset).
    pub fn resolved_decode_rows(&self) -> u32 {
        self.decode_rows.as_option().unwrap_or(cuteafd_core::V41_VERIFY_ROWS as u32)
    }
    /// Retained snapshots per bank: `--prefix-cache-entries`, or the concurrency-derived default.
    pub fn resolved_prefix_entries(&self) -> u32 {
        self.prefix.mark_rule(self.concurrency as usize).entries as u32
    }
    /// Parse `--expert-swap-boundary` and optional hidden diagnostic overrides into shared
    /// [`cuteafd_loader_placement::placement::expert_cache::ExpertSwapOptions`].
    pub fn expert_swap_options(
        &self,
    ) -> anyhow::Result<cuteafd_loader_placement::placement::expert_cache::ExpertSwapOptions> {
        let ranking = self
            .expert_static_ranking_json
            .as_deref()
            .map(cuteafd_loader_placement::placement::expert_cache::load_expert_static_ranking)
            .transpose()?;
        Ok(cuteafd_loader_placement::placement::expert_cache::ExpertSwapOptions {
            boundary: self.expert_swap_boundary,
            budget_bytes: self.expert_static_budget_bytes,
            ranking,
            saved_use: self.saved_use.clone(),
            prefill_on_card: cuteafd_core::expert_cache::ExpertPrefillOnCard::None,
        })
    }
}

fn parse_v41_expert_swap_boundary(
    s: &str,
) -> std::result::Result<cuteafd_core::expert_cache::ExpertSwapBoundary, String> {
    s.parse::<cuteafd_core::expert_cache::ExpertSwapBoundary>()
        .map_err(|_| {
            format!("invalid --expert-swap-boundary {s:?}: expected off, static, or on")
        })
}
