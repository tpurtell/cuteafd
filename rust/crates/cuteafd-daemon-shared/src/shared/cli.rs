//! Family-independent CLI argument types and shared parser helpers.
use clap::{Args, Parser, Subcommand};
use cuteafd_core::{DEFAULT_MODEL_ID, DS4_FLASH_HIDDEN_SIZE};
use std::path::PathBuf;

pub const DEFAULT_REAL_FULL_MAX_CONTEXT_TOKENS: usize = 128 * 1024;

pub fn tp2_dflash_default(family: &str, split: bool, draft: bool) -> bool {
    matches!(family, "glm5" | "mimo_v2" | "kimi_k3" | "glm5_flash" | "muse_spark" | "hy4_flash" | "hy4" | "ernie55_flash") && split && draft
}

/// Resolve the topology-dependent bool once, without losing an explicit false.
/// Plan settings the operator named (command line or environment), not clap defaults.
pub fn explicit_settings(matches: &clap::ArgMatches) -> std::collections::BTreeSet<String> {
    matches.ids().filter(|id| matches!(matches.value_source(id.as_str()),
        Some(clap::parser::ValueSource::CommandLine | clap::parser::ValueSource::EnvVariable)))
        .map(|id| id.to_string()).collect()
}



fn parse_size(text: &str) -> std::result::Result<u64, String> {
    text.parse::<cuteafd_core::memory_policy::Size>().map(|size| size.0).map_err(|error| error.to_string())
}

/// One device memory policy (`cuteafd_core::memory_policy`). Every size takes
/// B, MB, GB, MiB or GiB. Each device's cap holds weights, KV, workspaces and
/// the reserve; the layout is fixed for the KV target and the pool then grows
/// into what is left, up to the KV max.
#[derive(Debug, Clone, Copy, Default, clap::Args)]
pub struct MemoryArgs {
    /// Total per-GPU ceiling (default: the full device). Leaves SM count and L2 unchanged.
    #[arg(long, global = true, value_parser = parse_size)]
    pub gpu_memory_cap: Option<u64>,
    /// Total per-Spark ceiling (default: each host's idle MemAvailable).
    #[arg(long, global = true, value_parser = parse_size)]
    pub spark_memory_cap: Option<u64>,
    /// Whole GPU reserve; every built-in GPU reserve component becomes 0. Still inside the cap.
    #[arg(long, global = true, value_parser = parse_size)]
    pub gpu_reserve: Option<u64>,
    /// Whole Spark reserve; every built-in Spark reserve component becomes 0.
    #[arg(long, global = true, value_parser = parse_size)]
    pub spark_reserve: Option<u64>,
    /// Named per-GPU reserve added to the measured components (default: the family constant).
    #[arg(long, global = true, value_parser = parse_size)]
    pub family_reserve: Option<u64>,
    /// Per-GPU release allowance inside the cap (default 100MiB); GPU_RESERVE replaces it.
    #[arg(long, global = true, value_parser = parse_size)]
    pub memory_padding: Option<u64>,
    /// Graph node/executable padding: percentage (default 2.5%), bytes per coefficient, or rtx=VALUE,spark=VALUE; independent of GPU_RESERVE.
    #[arg(long, global = true)]
    pub graph_node_padding: Option<cuteafd_core::memory_policy::GraphNodePadding>,
    /// KV tokens the layout is sized for (default 2M on every card).
    #[arg(long, global = true)]
    pub kv_target_tokens: Option<u64>,
    /// Refuse the launch below this many KV tokens (default: min(256K, model context)).
    #[arg(long, global = true)]
    pub kv_min_tokens: Option<u64>,
    /// Cap pool growth after the layout is fixed (default: all remaining memory).
    #[arg(long, global = true)]
    pub kv_max_tokens: Option<u64>,
    /// Spark routed-expert weights in the GB10 display carveout lent by a
    /// validated spark-attic atticd (`SPARK_CARVEOUT`, default auto: used where
    /// present, fail-open); `off` never connects and plans without it.
    #[arg(long, global = true, value_enum)]
    pub spark_carveout: Option<SparkCarveout>,
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparkCarveout { Auto, Off }

/// CLI spelling for `ENGRAM_PLACEMENT=auto|local|spark` shared by Engram/PLE families.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum EngramPlacementArg {
    #[default]
    Auto,
    Local,
    Spark,
}

impl EngramPlacementArg {
    pub const fn into_mode(self) -> cuteafd_core::remote_arena::EngramPlacementMode {
        match self {
            Self::Auto => cuteafd_core::remote_arena::EngramPlacementMode::Auto,
            Self::Local => cuteafd_core::remote_arena::EngramPlacementMode::Local,
            Self::Spark => cuteafd_core::remote_arena::EngramPlacementMode::Spark,
        }
    }
}

impl MemoryArgs {
    /// The family argv wins key by key over the outer `serve`/`golden` argv.
    pub fn or(self, outer: Self) -> Self {
        Self {
            gpu_memory_cap: self.gpu_memory_cap.or(outer.gpu_memory_cap),
            spark_memory_cap: self.spark_memory_cap.or(outer.spark_memory_cap),
            gpu_reserve: self.gpu_reserve.or(outer.gpu_reserve),
            spark_reserve: self.spark_reserve.or(outer.spark_reserve),
            family_reserve: self.family_reserve.or(outer.family_reserve),
            memory_padding: self.memory_padding.or(outer.memory_padding),
            graph_node_padding: self.graph_node_padding.or(outer.graph_node_padding),
            kv_target_tokens: self.kv_target_tokens.or(outer.kv_target_tokens),
            kv_min_tokens: self.kv_min_tokens.or(outer.kv_min_tokens),
            kv_max_tokens: self.kv_max_tokens.or(outer.kv_max_tokens),
            spark_carveout: self.spark_carveout.or(outer.spark_carveout),
        }
    }

    pub fn policy(self) -> cuteafd_core::memory_policy::MemoryPolicy {
        cuteafd_core::memory_policy::MemoryPolicy {
            gpu_cap: self.gpu_memory_cap, spark_cap: self.spark_memory_cap,
            gpu_reserve: self.gpu_reserve, spark_reserve: self.spark_reserve,
            family_reserve: self.family_reserve, memory_padding: self.memory_padding, kv_target: self.kv_target_tokens,
            kv_min: self.kv_min_tokens, kv_max: self.kv_max_tokens,
            graph_node_padding: self.graph_node_padding.unwrap_or_default(),
            unsampled_cards: false,
        }
    }

    pub fn any_gpu(self) -> bool {
        self.gpu_memory_cap.is_some() || self.gpu_reserve.is_some() || self.family_reserve.is_some() || self.memory_padding.is_some() || self.graph_node_padding.is_some()
    }
}

/// A positive number of seconds (fractions allowed).
pub fn parse_idle_park(text: &str) -> std::result::Result<f64, String> {
    let seconds: f64 = text.parse().map_err(|_| format!("{text:?} is not a number of seconds"))?;
    if !(seconds.is_finite() && seconds > 0.0) { return Err(format!("idle park seconds must be positive, got {text}")); }
    Ok(seconds)
}

#[derive(Debug, Args)]
pub struct GlobalCliArgs {
    /// Per-rank idle MemAvailable samples from the launcher (JSON, boot-keyed).
    #[arg(long, global = true)]
    pub spark_memory_samples: Option<String>,
    /// Skip startup prewarm of rank-local graph sites; they capture lazily. Spanning sites always prewarm.
    #[arg(long, global = true)]
    pub graph_no_prewarm: bool,
    /// Prefer a cold compatible donor even below the graph soft cap.
    #[arg(long, global = true)]
    pub graph_donor_always: bool,
    /// Extra idle cycles required of below-soft-cap donors (requires donor-always when non-zero).
    #[arg(long, global = true, default_value_t = 0)]
    pub graph_donor_cold_lag: u64,
    /// Minimum physical GPU free bytes after graph capture (default MEMORY_PADDING/2); size or gpuN=size, 0 disables.
    #[arg(long, global = true)]
    pub graph_disable_low_mem: Option<String>,
    /// Spark prefill expert replies. Explicit selections apply even to small units.
    /// Omission keeps BF16 combined replies, Muse's split NVFP4 partial replies, and for Ergo
    /// i8, or i6 with mean when its EXL3 package has the reply_ref sidecar.
    #[arg(long, global = true, env = "CUTEAFD_SPARK_PREFILL_REPLY_FORMAT")]
    pub spark_prefill_reply_format: Option<cuteafd_core::SparkReplyFormat>,
    /// Spark decode and speculative verify replies (BF16 when omitted).
    #[arg(long, global = true, env = "CUTEAFD_SPARK_DECODE_REPLY_FORMAT")]
    pub spark_decode_reply_format: Option<cuteafd_core::SparkReplyFormat>,
    /// Ergo MXFP4 expert activations (`ERGO_EXPERT_ACTIVATIONS`): `a8` (the default;
    /// MXFP8 input and ReLU^2 intermediate) or `a4` (W4A4). The coordinator and every
    /// Spark worker read the same key.
    #[arg(long, global = true, env = "CUTEAFD_ERGO_EXPERT_ACTIVATIONS")]
    pub ergo_expert_activations: Option<cuteafd_ffi::ergo::ExpertActivations>,
    /// Ergo EXL3 Spark backend (`ERGO_SPARK_EXL3`): `grouped` (default on EXL3 TP6;
    /// shared K45 MUL1 grouped package + checked rotated BF16 partials) or `rank`
    /// (opt-out on TP6, automatic on MXFP4 or non-TP6 EXL3 worlds; legacy unit-major
    /// K4 `ergo_exl3_rank_*`). Coordinator and Spark workers read the same key.
    #[arg(long, global = true, env = "CUTEAFD_ERGO_SPARK_EXL3")]
    pub ergo_spark_exl3: Option<cuteafd_core::ErgoSparkExl3Mode>,
    /// Ergo Spark request rows (`ERGO_EXPERT_INPUT`): `fp8` (default, FP8 K32) or
    /// `bf16` (unquantized normed rows, about twice the request bytes; EXL3 only).
    #[arg(long, global = true, env = "CUTEAFD_ERGO_EXPERT_INPUT")]
    pub ergo_expert_input: Option<cuteafd_core::ErgoExpertInput>,
    /// Reference transform on compressed Spark partial replies: off, or mean for Ergo EXL3
    /// i6 and i8 prefill replies (svd is refused). Mean needs the package's reply_ref sidecar,
    /// and ERGO_SPARK_EXL3=grouped takes it with i6 only. Omission keeps off, except that Ergo
    /// EXL3 i6 prefill replies, explicit or by default, take mean; without a usable sidecar
    /// they are i8. With off, an omitted prefill format is i8.
    #[arg(long, global = true, env = "CUTEAFD_SPARK_REPLY_TRANSFORM")]
    pub spark_reply_transform: Option<cuteafd_core::spark_reply::SparkReplyTransform>,
    #[arg(long, global = true, env = "VISION")]
    pub vision: Option<cuteafd_loader_plan::plan::MediaMode>,
    #[arg(long, global = true, env = "AUDIO")]
    pub audio: Option<cuteafd_loader_plan::plan::MediaMode>,
    /// Generic-family per-image LM token cap (detail=low also caps at 256).
    #[arg(long, global = true, value_parser = clap::value_parser!(u32).range(1..=16384))]
    pub max_image_tokens: Option<u32>,
    /// Remote image URL policy; inline data URLs work in every mode.
    #[arg(long, global = true)]
    pub image_url_fetch: Option<cuteafd_api::openai::media::ImageUrlFetch>,
    /// Device caps, reserves and KV target/min/max (one memory policy for every family).
    #[command(flatten)]
    pub memory: MemoryArgs,
    /// Retained checkpoint weights per coordinator GPU, including drafter
    /// weights. Defaults to coordinator capacity after caps. Independent of KV and workspace.
    #[arg(long, global = true)]
    pub coordinator_weight_budget_gib: Option<f64>,
    /// How host threads wait while serving: `block` (default: each
    /// critical-path wait spins 10 ms, then sleeps; the Spark exchange worker
    /// spins as long, then paces its polling; a less loaded machine) or `spin` (spins throughout,
    /// one busy core per waiting thread). Spark workers read it too.
    #[arg(long, global = true, env = "CUTEAFD_HOST_WAIT", default_value = "block")]
    pub host_wait: cuteafd_transport::wait_policy::HostWait,
    /// Seconds without an active request after which every polling host thread
    /// parks (no CPU, no GPU work), in either wait mode; the next request
    /// wakes them. Spark workers read it too.
    #[arg(long, global = true, env = "CUTEAFD_IDLE_PARK_SECONDS", default_value_t = 30.0,
        value_parser = parse_idle_park)]
    pub idle_park_seconds: f64,
}

#[derive(Debug, Args)]
pub struct FabricArgs {
    #[arg(long)]
    pub json: bool,
    /// Native library for the GPU landing probe (default `$CUTEAFD_NATIVE_LIB`;
    /// without one the probe is skipped).
    #[arg(long)]
    pub native_lib: Option<PathBuf>,
    /// CUDA device the probe lands in.
    #[arg(long, default_value_t = 0)]
    pub device: i32,
    /// Run untimed host-to-device traffic before the landing probe.
    #[arg(long)]
    pub landing_warmup: bool,
    /// Run the landing probe this many times back to back (at most five).
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=5))]
    pub landing_repeats: u32,
    /// A Spark worker (host:port) whose route picks the landing probe's RDMA
    /// device and source GID. Needed when the host carries more than one
    /// RoCE v2 address (for example a management LAN on the rail's port).
    #[arg(long)]
    pub landing_peer: Option<std::net::SocketAddr>,
    /// Also measure GPU<->GPU peer transfers (copy engine, SM pull/push,
    /// pinned-host bounce; one-way, hops and two-way exchanges, eager and
    /// graph-captured) between the two `--p2p-devices`, idle and under
    /// host->GPU ingress (a proxy for NIC->GPU traffic on the same links).
    #[arg(long)]
    pub p2p: bool,
    #[arg(long, value_delimiter = ',', default_values_t = [0, 1])]
    pub p2p_devices: Vec<i32>,
    /// Transfer sizes in bytes (default: one 6144-wide BF16 row, 8 rows,
    /// 1 MiB and a 4096-row prefill chunk).
    #[arg(long, value_delimiter = ',', default_values_t = [12288usize, 98304, 1 << 20, 50331648])]
    pub p2p_bytes: Vec<usize>,
}

/// Parse `FITQ2_NATIVE_NON128` / `--fitq2-native-non128` values (`on`/`off` or
/// `true`/`false`), keeping clap's `SetTrue` default/missing values valid while
/// sharing one vocabulary between env and config-map parsing.
pub fn parse_fitq2_native_non128(text: &str) -> std::result::Result<bool, String> {
    match text {
        "on" | "true" => Ok(true),
        "off" | "false" => Ok(false),
        _ => Err("FITQ2_NATIVE_NON128 must be on or off (or true/false)".into()),
    }
}

/// Model-lifetime core selection shared by planner, serve and golden commands.
#[derive(Debug, Clone, Default, Args)]
pub struct CoreViewArgs {
    /// Attention quality tier, independent of weights and KV storage.
    #[arg(long, default_value = "bf16")]
    pub attention_precision: cuteafd_core::attention::AttentionPrecision,
    #[arg(skip)]
    pub selected_view: Option<cuteafd_loader_placement::plan::checkpoint::CheckpointView>,
    /// Select a complete dense-core view; compact widths require an MC checkpoint.
    #[arg(long, env = "CUTEAFD_CORE_VIEW", default_value = "original")]
    pub core_view: cuteafd_loader_placement::plan::checkpoint::CoreView,
    /// Opt-in `#1405` native packed GPU execution for FITQ 2.0 `kv_a` (`plain8 rot_out=64`)
    /// and `fq6` vision GEMMs (`rot_in in {16, 128}, rot_out=1`), eliminating load-time `Bf16Rows`
    /// decompression (fails closed if the build lacks the `--fitq2-non128` AOT programs).
    #[arg(
        long = "fitq2-native-non128",
        env = "FITQ2_NATIVE_NON128",
        action = clap::ArgAction::SetTrue,
        default_value_t = false,
        value_parser = parse_fitq2_native_non128,
    )]
    pub fitq2_native_non128: bool,
}
impl CoreViewArgs {
    pub fn mode(&self) -> cuteafd_loader_placement::plan::checkpoint::CoreView { self.core_view }
    pub fn validate_view(&self, _view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView) -> anyhow::Result<()> { Ok(()) }
    pub fn select(&self, snapshot: &std::path::Path) -> anyhow::Result<cuteafd_loader_placement::plan::checkpoint::CheckpointView> {
        cuteafd_loader_placement::plan::checkpoint::CheckpointView::select_with_native_non128(
            snapshot,
            self.mode(),
            self.fitq2_native_non128,
        )
    }
}

/// The served core identity a card and fidelity pairing read: `core-view`, its fingerprint,
/// the FP8 recipe and original dtype, published only when the checkpoint declares views
/// (MC). A plain checkpoint has only its own core, so every such record, the `--core-view`
/// launch default included, is withdrawn rather than reported as `original`.
pub fn publish_core_view(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView) {
    for (name, value) in core_view_settings(view) {
        match value {
            Some(value) => cuteafd_bench::context::set_resolved(name, &value),
            None => cuteafd_bench::context::withdraw(name),
        }
    }
    tracing::info!(core_view = view.declared_view().map(|v| v.name()), bundle = view.fingerprint(),
        fp8_recipe = view.fp8_recipe(), "selected immutable dense-core view");
}

pub fn core_view_settings(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView)
    -> [(&'static str, Option<String>); 4] {
    let declared = view.declared_view();
    [("core-view", declared.map(|v| v.name().to_owned())),
        ("core-view-fingerprint", declared.map(|_| view.fingerprint().to_owned())),
        ("core-fp8-recipe", declared.map(|_| view.fp8_recipe().unwrap_or("none").to_owned())),
        ("core-original-dtype", view.original_core_dtype().map(str::to_owned))]
}


#[derive(Debug, Args)]
pub struct DoctorArgs {
    #[arg(long, default_value = "coordinator")]
    pub role: String,
    #[arg(long, default_value = DEFAULT_MODEL_ID)]
    pub model_id: String,
    #[arg(long)]
    pub hf_home: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    pub json: bool,
}







#[derive(Debug, Args)]
#[command(group(clap::ArgGroup::new("spark_sidecar_snapshot").multiple(true)))]
pub struct NativeExpertDaemonArgs {
    #[command(flatten)]
    pub attention: CoreViewArgs,
    /// Load the checkpoint vision tower in this expert process.
    #[arg(long, conflicts_with = "encoder_only")]
    pub encoder: bool,
    /// Serve only vision, without reading or allocating routed experts.
    #[arg(long)]
    pub encoder_only: bool,
    #[arg(long, default_value = "0.0.0.0:9200")]
    pub encoder_listen: String,
    /// Coordinator's encoder placement SHA-256; checked in the TCP handshake.
    #[arg(long, required_if_eq_any = [("encoder", "true"), ("encoder_only", "true")])]
    pub encoder_plan_hash: Option<String>,
    /// Explicit checkpoint revision (defaults to snapshot directory name).
    #[arg(long)]
    pub encoder_revision: Option<String>,
    #[arg(long, default_value_t = 4096, value_parser = clap::value_parser!(u32).range(1..=16698))]
    pub encoder_max_tokens: u32,
    /// Load the checkpoint audio tower in this expert process.
    #[arg(long, conflicts_with = "audio_encoder_only")]
    pub audio_encoder: bool,
    /// Serve only audio, without routed experts; may also host vision.
    #[arg(long, conflicts_with = "encoder")]
    pub audio_encoder_only: bool,
    #[arg(long, default_value = "0.0.0.0:9300")]
    pub audio_encoder_listen: String,
    #[arg(long, required_if_eq_any = [("audio_encoder", "true"), ("audio_encoder_only", "true")])]
    pub audio_encoder_plan_hash: Option<String>,
    #[arg(long)]
    pub audio_encoder_revision: Option<String>,
    /// Official local snapshot directory, including all shard headers.
    /// Optional when `--sidecar-only` runs without bundled vision/audio encoders.
    #[arg(long, required_unless_present = "sidecar_only")]
    pub snapshot: Option<PathBuf>,
    /// Serve only Spark-hosted sidecars (and optional media encoders) without expert
    /// bootstrap or `WorkerSelection` (`experts == false && engram == false`).
    #[arg(long, requires = "spark_sidecar_snapshot")]
    pub sidecar_only: bool,
    /// Dedicated `<SPARK_r_LANE_A>:<sidecar_port>` bind address for `CAFDSC03` sidecar RPC.
    #[arg(long, requires = "spark_sidecar_snapshot")]
    pub sidecar_listen: Option<String>,
    /// Path to `0600` 32-byte HMAC secret file shared between coordinator and Spark worker.
    #[arg(long, requires = "spark_sidecar_snapshot")]
    pub sidecar_auth_file: Option<PathBuf>,
    /// Deterministic 64-lowercase-hex SHA-256 sidecar placement plan hash.
    #[arg(long, requires = "spark_sidecar_snapshot")]
    pub sidecar_plan_hash: Option<String>,
    /// Local snapshot directory for Spark-hosted `Qwen/Qwen3-ASR-0.6B` sidecar.
    #[arg(long, group = "spark_sidecar_snapshot")]
    pub sidecar_asr_snapshot: Option<PathBuf>,
    /// Public model ID advertised for Spark-hosted Qwen3-ASR (defaults to `Qwen/Qwen3-ASR-0.6B`).
    #[arg(long, requires = "sidecar_asr_snapshot")]
    pub sidecar_asr_model_id: Option<String>,
    /// Pinned BF16 KV pool token capacity for Spark-hosted Qwen3-ASR (default 8192 when ASR enabled).
    #[arg(long, requires = "sidecar_asr_snapshot")]
    pub sidecar_asr_pool_tokens: Option<u32>,
    /// Default output token cap per transcription chunk on Spark-hosted Qwen3-ASR (default 4096 when ASR enabled).
    #[arg(long, requires = "sidecar_asr_snapshot")]
    pub sidecar_asr_max_new_tokens: Option<usize>,
    /// Local snapshot directory for Spark-hosted `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice` sidecar.
    #[arg(long, group = "spark_sidecar_snapshot")]
    pub sidecar_tts_snapshot: Option<PathBuf>,
    /// Public model ID advertised for Spark-hosted Qwen3-TTS (defaults to `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`).
    #[arg(long, requires = "sidecar_tts_snapshot")]
    pub sidecar_tts_model_id: Option<String>,
    /// Default speaker or OpenAI voice alias for Spark-hosted Qwen3-TTS (default `vivian`).
    #[arg(long, requires = "sidecar_tts_snapshot")]
    pub sidecar_tts_default_voice: Option<String>,
    /// Spark-role native library built with V4.1 expert AOT kernels.
    #[arg(long)]
    pub native_lib: PathBuf,
    /// Override the native EXL3 rank directory containing m1, m16 and larger capacities.
    #[arg(long)]
    pub exl3_aot_dir: Option<PathBuf>,
    /// EXL3 decode schedule: default, or gb10 for the GLM 5.3 Flash TP4 decode exports
    /// (m1-gb10, m80-gb10): the same bits, with weight words staged L2 evict-first and, at
    /// m80, 64x128 tiles at two CTAs per SM.
    #[arg(long, value_enum, default_value_t = crate::shared::experts::exl3::execution::Exl3Schedule::Default)]
    pub exl3_schedule: crate::shared::experts::exl3::execution::Exl3Schedule,
    /// Override the FP8 expert package layout directory (`fp8-<family>/tp<world>`).
    #[arg(long)]
    pub fp8_package: Option<PathBuf>,
    #[arg(long, value_parser = clap::value_parser!(u32).range(0..8))]
    pub rank: u32,
    /// Spark tensor-parallel world; one rank supports whole Qwen EXL3 experts.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=8))]
    pub world: u32,
    /// Total device bytes allowed for resident weights, loading and execution.
    #[arg(long)]
    pub device_budget_bytes: usize,
    #[arg(long, default_value = "0.0.0.0:9100")]
    pub listen: String,
}

#[derive(Debug, Args)]
pub struct BenchRdmaArgs {
    #[arg(long)]
    pub peer: Option<String>,
    #[arg(long, default_value = "auto")]
    pub mode: String,
    #[arg(long, default_value_t = 18515)]
    pub port: u16,
    #[arg(long, default_value = "4096,8192,12288,16384,32768,65536")]
    pub payload_bytes: String,
    #[arg(long, default_value_t = 2)]
    pub duration_secs: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum RdmaSendMemory { Pinned, Device }

#[derive(Debug, Args)]
pub struct BenchRdmaRingArgs {
    #[arg(long, default_value = "server")]
    pub mode: String,
    #[arg(long, default_value = "0.0.0.0:18525")]
    pub listen: String,
    #[arg(long)]
    pub peer: Option<String>,
    #[arg(long)]
    pub peers: Option<String>,
    #[arg(long, default_value_t = 16 * 1024)]
    pub slot_bytes: usize,
    #[arg(long, default_value_t = 8)]
    pub depth: usize,
    #[arg(long, default_value_t = 100)]
    pub warmup_iterations: usize,
    #[arg(long, default_value_t = 1000)]
    pub iterations: usize,
    #[arg(long, default_value_t = 1)]
    pub window: usize,
    #[arg(long)]
    pub request_bytes: Option<usize>,
    #[arg(long)]
    pub response_bytes: Option<usize>,
    #[arg(long, default_value_t = 0)]
    pub compute_delay_us: u64,
    #[arg(long, default_value = "unspecified")]
    pub network_label: String,
    #[arg(long, default_value_t = false)]
    pub gpu_echo: bool,
    /// SEND payload storage for the basic client/server diagnostic.
    #[arg(long, value_enum, default_value = "pinned")]
    pub send_memory: RdmaSendMemory,
    #[arg(long, default_value = "fp8")]
    pub wire_codec: String,
    #[arg(long, default_value_t = 1)]
    pub rows: usize,
    /// Hidden-width partial carried by each TP rank in the reduction benchmark.
    #[arg(long, default_value_t = DS4_FLASH_HIDDEN_SIZE)]
    pub row_width: usize,
    #[arg(long, default_value_t = 1000)]
    pub kernel_iterations: usize,
    #[arg(long, default_value_t = 0)]
    pub reduction_rank: usize,
    #[arg(long, default_value_t = 3)]
    pub reduction_world_size: usize,
    #[arg(long)]
    pub native_lib: Option<PathBuf>,
    #[arg(long, default_value_t = 30_000)]
    pub timeout_ms: u64,
}

#[derive(Debug, Args)]
pub struct BenchRemoteArenaArgs {
    /// Execution role: `server` (Spark target) or `client` (RTX initiator).
    #[arg(long, default_value = "client")]
    pub mode: String,
    /// Server listen/bind address (`HOST:PORT`; defaults to loopback `127.0.0.1:18760`).
    #[arg(long, alias = "bind", default_value = "127.0.0.1:18760")]
    pub listen: String,
    /// Server Spark rank index (0..N-1).
    #[arg(long, default_value_t = 0)]
    pub rank: usize,
    /// Comma-separated Spark server `HOST:PORT` peers for client mode.
    #[arg(long)]
    pub peers: Option<String>,
    /// Server 2 MiB THP arena size in bytes (default: 1 GiB; use 33822867456 for 31.5 GiB).
    #[arg(long, default_value_t = 1 << 30)]
    pub arena_bytes: usize,
    /// G0 suites to run: `all` or comma-separated `decisive,write-congestion,write-inflight-ab,gpu-ro-ab`.
    #[arg(long, default_value = "all")]
    pub suites: String,
    /// CUDA device ordinal on the RTX initiator (0 = gpu0, 1 = gpu1).
    #[arg(long, default_value_t = 0)]
    pub cuda_device: i32,
    /// RC QPs per RemoteArena QP set (RFC §1 default: 4).
    #[arg(long, default_value_t = 4)]
    pub qps: u32,
    /// Send-queue WR window per QP (RFC §1 default: 256).
    #[arg(long, default_value_t = 256)]
    pub window: u32,
    /// Warmup trials excluded from reported timing statistics.
    #[arg(long, default_value_t = 1)]
    pub warmup: usize,
    /// Timed warm repetitions per cell/arm.
    #[arg(long, default_value_t = 5)]
    pub repeats: usize,
    /// Comma-separated Engram 264 B READ row counts per Spark (Suite 1).
    #[arg(long, default_value = "4,256,11008")]
    pub engram_batches: String,
    /// Comma-separated KV payload sizes in bytes (Suites 1-4).
    #[arg(long, default_value = "41984,91136")]
    pub kv_sizes: String,
    /// KV operations per Spark rank per trial (Suites 1-4).
    #[arg(long, default_value_t = 1024)]
    pub kv_batch: usize,
    /// Comma-separated concurrent Spark rank counts for Suites 2 & 3.
    #[arg(long, default_value = "1,2,6")]
    pub rank_counts: String,
    /// Comma-separated `max_inflight_write_bytes` limits for Suite 3 matched interleaved A/B.
    #[arg(long, default_value = "1048576,2097152,unbounded")]
    pub write_limits: String,
    /// Path to `libcuteafd_native.so` (or set `CUTEAFD_NATIVE_LIB`).
    #[arg(long)]
    pub native_lib: Option<PathBuf>,
    /// Optional explicit RDMA HCA device name (e.g. `mlx5_0`).
    #[arg(long)]
    pub rdma_device: Option<String>,
    /// Optional explicit RDMA port number (1-based).
    #[arg(long)]
    pub rdma_port: Option<u32>,
    /// Optional explicit RoCEv2 GID index.
    #[arg(long)]
    pub gid_index: Option<u32>,
    /// Sysfs root for InfiniBand/RoCE/netdev counter snapshots (default: `/sys`).
    #[arg(long, default_value = "/sys")]
    pub sysfs_root: PathBuf,
    /// Output directory for `results.json` and `REPORT.md`.
    #[arg(long, default_value = "remote-arena-g0-out")]
    pub output_dir: PathBuf,
    /// Control and RDMA barrier timeout in milliseconds.
    #[arg(long, default_value_t = 60_000)]
    pub timeout_ms: u64,
    /// Per-run shared authentication token for control-plane handshake (also read from
    /// `CUTEAFD_G0_AUTH_TOKEN`; required for non-loopback server binds).
    #[arg(long, env = "CUTEAFD_G0_AUTH_TOKEN", hide_env_values = true)]
    pub auth_token: Option<String>,
    /// Skip startup `gpu_landing_probe` loopback check.
    #[arg(long, default_value_t = false)]
    pub skip_gpu_probe: bool,
    /// Opt-in CPU loopback/mock mode driving real `RemoteArenaEngine` without RDMA/CUDA hardware.
    #[arg(long, default_value_t = false)]
    pub mock: bool,
    /// Simulated Spark rank count in `--mock` mode.
    #[arg(long, default_value_t = 6)]
    pub mock_ranks: usize,
    /// Simulated Spark arena bytes per rank in `--mock` mode (2 MiB-aligned).
    #[arg(long, default_value_t = 128 * 1024 * 1024)]
    pub mock_arena_bytes: usize,
}




#[derive(Debug, Args)]
pub struct TransportCapabilitiesArgs {
    #[arg(long)]
    pub benchmark_jsonl: Option<PathBuf>,
    #[arg(long)]
    pub out: Option<PathBuf>,
}




/// Retain a diagnostic for old launch configurations, never the old path.
pub fn reject_peer_expert_ranges(text: &str) -> Result<bool, String> {
    if text == "false" { return Ok(false); }
    Err("GPU1 whole-layer expert ranges were replaced by TP2 halves (v3 P4); drop --peer-expert-ranges".into())
}

pub fn parse_scale_preload_gib(value: &str) -> Result<f64, String> {
    let gib: f64 = value.parse::<f64>().map_err(|error| error.to_string())?;
    cuteafd_loader_plan::plan::mapped_scale_preload_bytes(gib).map_err(|error| error.to_string())?;
    Ok(gib)
}

#[cfg(any(test, feature = "test-support"))]
pub mod test_cli {
    use super::GlobalCliArgs;
    use clap::{Args, FromArgMatches};
    use std::ffi::OsString;

    /// Parse a single subcommand (`["cuteafd", subcommand_name, ...]`) together
    /// with global `Cli` options, returning `(GlobalCliArgs, T)`.
    pub fn parse_subcommand<T: Args>(
        subcommand: &'static str,
        argv: impl IntoIterator<Item = impl Into<OsString> + Clone>,
    ) -> clap::error::Result<(GlobalCliArgs, T)> {
        let (global, sub, _) = parse_subcommand_with_matches(subcommand, argv)?;
        Ok((global, sub))
    }

    /// Like [`parse_subcommand`], also returning the root `ArgMatches`.
    pub fn parse_subcommand_with_matches<T: Args>(
        subcommand: &'static str,
        argv: impl IntoIterator<Item = impl Into<OsString> + Clone>,
    ) -> clap::error::Result<(GlobalCliArgs, T, clap::ArgMatches)> {
        let cmd = GlobalCliArgs::augment_args(clap::Command::new("cuteafd"))
            .subcommand_required(true)
            .subcommand(T::augment_args(clap::Command::new(subcommand)));
        let matches = cmd.try_get_matches_from(argv)?;
        let global = GlobalCliArgs::from_arg_matches(&matches)?;
        let (_, sub_matches) = matches
            .subcommand()
            .expect("subcommand_required guarantees a subcommand");
        let sub = T::from_arg_matches(sub_matches)?;
        Ok((global, sub, matches))
    }

    /// Parse a subcommand with an optional alias (e.g. `serve-lfm3` / `lfm3-serve`).
    pub fn parse_subcommand_with_alias<T: Args>(
        subcommand: &'static str,
        alias: &'static str,
        argv: impl IntoIterator<Item = impl Into<OsString> + Clone>,
    ) -> clap::error::Result<(GlobalCliArgs, T)> {
        let sub = T::augment_args(clap::Command::new(subcommand))
            .visible_alias(alias);
        let cmd = GlobalCliArgs::augment_args(clap::Command::new("cuteafd"))
            .subcommand_required(true)
            .subcommand(sub);
        let matches = cmd.try_get_matches_from(argv)?;
        let global = GlobalCliArgs::from_arg_matches(&matches)?;
        let (_, sub_matches) = matches.subcommand().expect("subcommand");
        let parsed = T::from_arg_matches(sub_matches)?;
        Ok((global, parsed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Debug, Parser)]
    struct TestCli {
        #[command(flatten)]
        core_view: CoreViewArgs,
    }

    #[test]
    fn fitq2_native_non128_env_and_cli_share_vocabulary() {
        if let Ok(case) = std::env::var("FITQ2_NATIVE_NON128_TEST_CASE") {
            let cli_args: &[&str] = if case == "cli_overrides_off" {
                &["test", "--fitq2-native-non128"]
            } else {
                &["test"]
            };
            let parsed = TestCli::try_parse_from(cli_args);
            match case.as_str() {
                "on" | "true" | "cli_overrides_off" => {
                    assert!(parsed.unwrap().core_view.fitq2_native_non128);
                }
                "off" | "false" => {
                    assert!(!parsed.unwrap().core_view.fitq2_native_non128);
                }
                "invalid" => {
                    let err = parsed.unwrap_err().to_string();
                    assert!(err.contains("FITQ2_NATIVE_NON128 must be on or off"), "{err}");
                }
                other => panic!("unexpected case {other}"),
            }
            return;
        }

        // Bare CLI flag form stays valid without consuming following tokens.
        assert!(
            TestCli::try_parse_from(["test", "--fitq2-native-non128"])
                .unwrap()
                .core_view
                .fitq2_native_non128
        );
        assert!(
            !TestCli::try_parse_from(["test"])
                .unwrap()
                .core_view
                .fitq2_native_non128
        );

        // Exercise real clap process-env parsing in isolated child processes (no racy set_var).
        let exe = std::env::current_exe().unwrap();
        for (case, val) in [
            ("on", "on"),
            ("off", "off"),
            ("true", "true"),
            ("false", "false"),
            ("cli_overrides_off", "off"),
            ("invalid", "bogus"),
            ("invalid", "maybe"),
            ("invalid", "1"),
            ("invalid", "yes"),
        ] {
            let output = std::process::Command::new(&exe)
                .args([
                    "--exact",
                    "shared::cli::tests::fitq2_native_non128_env_and_cli_share_vocabulary",
                ])
                .env("FITQ2_NATIVE_NON128_TEST_CASE", case)
                .env("FITQ2_NATIVE_NON128", val)
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "env case {case}={val} failed: {}\nstdout: {}\nstderr: {}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            );
        }
    }
}
