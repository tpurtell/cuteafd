use clap::{Args, Parser, Subcommand};
use cuteafd_core::{DEFAULT_MODEL_ID, DS4_FLASH_HIDDEN_SIZE};
use std::path::PathBuf;

pub(crate) const DEFAULT_REAL_FULL_MAX_CONTEXT_TOKENS: usize = 128 * 1024;

pub(crate) fn tp2_dflash_default(family: &str, split: bool, draft: bool) -> bool {
    matches!(family, "glm5" | "mimo_v2" | "kimi_k3" | "glm5_flash" | "muse_spark" | "hy4_flash" | "hy4" | "ernie55_flash") && split && draft
}

/// Resolve the topology-dependent bool once, without losing an explicit false.
/// Plan settings the operator named (command line or environment), not clap defaults.
pub(crate) fn explicit_settings(matches: &clap::ArgMatches) -> std::collections::BTreeSet<String> {
    matches.ids().filter(|id| matches!(matches.value_source(id.as_str()),
        Some(clap::parser::ValueSource::CommandLine | clap::parser::ValueSource::EnvVariable)))
        .map(|id| id.to_string()).collect()
}

pub(crate) fn resolve_tp2_dflash(command: &mut Commands, matches: &clap::ArgMatches) -> anyhow::Result<()> {
    let explicit = matches.subcommand().is_some_and(|(_, sub)|
        sub.try_contains_id("tp2_dflash").is_ok_and(|present| present)
            && sub.value_source("tp2_dflash") == Some(clap::parser::ValueSource::CommandLine));
    let glmf = match command {
        Commands::ServeGlmf(args) => Some(&mut args.engine),
        Commands::GlmfGolden(args) => Some(&mut args.engine),
        _ => None,
    };
    if let Some(engine) = glmf {
        if !explicit {
            let dflash2 = engine.draft.as_ref().is_some_and(|path|
                crate::families::glm5_flash::dspark::is_dspark(path).is_ok_and(|dspark| !dspark));
            engine.tp2_dflash = tp2_dflash_default("glm5_flash", engine.split_device.is_some(), dflash2);
        }
        return Ok(());
    }
    if let Commands::ServeKimi(args) = command {
        if let Some(snapshot) = &args.draft {
            if !crate::shared::speculation::block_dspark::is_dspark(snapshot)? {
                args.tp2_dflash = cuteafd_loader::families::kimi_k3::draft::resolve_context_split(snapshot,
                    explicit.then_some(args.tp2_dflash), args.split_device.is_some())?;
                return Ok(());
            }
        }
    }
    if let Commands::ServeHy4f(args) = command {
        args.tp2_dflash_explicit = explicit;
        if !explicit {
            args.tp2_dflash = tp2_dflash_default("hy4_flash", args.split_device.is_some(), args.dfly2 == Some(true));
        }
        return Ok(());
    }
    if let Commands::ServeHy4(args) = command {
        args.tp2_dflash_explicit = explicit;
        if !explicit {
            args.tp2_dflash = tp2_dflash_default("hy4", args.split_device.is_some(), args.dfly2 == Some(true));
        }
        return Ok(());
    }
    let (enabled, family, split, draft) = match command {
        Commands::ServeGlm(args) => (&mut args.engine.tp2_dflash, "glm5", args.engine.split_device.is_some(), args.engine.draft.is_some() || args.engine.dspark),
        Commands::GlmGolden(args) => (&mut args.engine.tp2_dflash, "glm5", args.engine.split_device.is_some(), args.engine.draft.is_some() || args.engine.dspark),
        Commands::ServeMimo(args) => (&mut args.engine.tp2_dflash, "mimo_v2", args.engine.split_device.is_some(), args.engine.draft.is_some()),
        Commands::MimoGolden(args) => (&mut args.engine.tp2_dflash, "mimo_v2", args.engine.split_device.is_some(), args.engine.draft.is_some()),
        Commands::ServeKimi(args) => (&mut args.tp2_dflash, "kimi_k3", args.split_device.is_some(), args.draft.is_some()),
        Commands::ServeMuse(args) => (&mut args.tp2_dflash, "muse_spark", args.split_device.is_some(), args.draft.is_some()),
        Commands::Hy4fGolden(args) => (&mut args.tp2_dflash, "hy4_flash", args.split_device.is_some(), args.resume_dfly2),
        Commands::Hy4Golden(args) => (&mut args.tp2_dflash, "hy4", args.split_device.is_some(), args.resume_dfly2),
        _ => return Ok(()),
    };
    let Some((_, sub)) = matches.subcommand() else { return Ok(()) };
    if sub.value_source("tp2_dflash") != Some(clap::parser::ValueSource::CommandLine) {
        *enabled = tp2_dflash_default(family, split, draft);
    }
    Ok(())
}

fn parse_size(text: &str) -> std::result::Result<u64, String> {
    text.parse::<cuteafd_core::memory_policy::Size>().map(|size| size.0).map_err(|error| error.to_string())
}

/// One device memory policy (`cuteafd_core::memory_policy`). Every size takes
/// B, MB, GB, MiB or GiB. Each device's cap holds weights, KV, workspaces and
/// the reserve; the layout is fixed for the KV target and the pool then grows
/// into what is left, up to the KV max.
#[derive(Debug, Clone, Copy, Default, clap::Args)]
pub(crate) struct MemoryArgs {
    /// Total per-GPU ceiling (default: the full device). Leaves SM count and L2 unchanged.
    #[arg(long, global = true, value_parser = parse_size)]
    pub(crate) gpu_memory_cap: Option<u64>,
    /// Total per-Spark ceiling (default: each host's idle MemAvailable).
    #[arg(long, global = true, value_parser = parse_size)]
    pub(crate) spark_memory_cap: Option<u64>,
    /// Whole GPU reserve; every built-in GPU reserve component becomes 0. Still inside the cap.
    #[arg(long, global = true, value_parser = parse_size)]
    pub(crate) gpu_reserve: Option<u64>,
    /// Whole Spark reserve; every built-in Spark reserve component becomes 0.
    #[arg(long, global = true, value_parser = parse_size)]
    pub(crate) spark_reserve: Option<u64>,
    /// Named per-GPU reserve added to the measured components (default: the family constant).
    #[arg(long, global = true, value_parser = parse_size)]
    pub(crate) family_reserve: Option<u64>,
    /// Per-GPU release allowance inside the cap (default 100MiB); GPU_RESERVE replaces it.
    #[arg(long, global = true, value_parser = parse_size)]
    pub(crate) memory_padding: Option<u64>,
    /// Graph node/executable padding: percentage (default 2.5%), bytes per coefficient, or rtx=VALUE,spark=VALUE; independent of GPU_RESERVE.
    #[arg(long, global = true)]
    pub(crate) graph_node_padding: Option<cuteafd_core::memory_policy::GraphNodePadding>,
    /// KV tokens the layout is sized for (default 2M on every card).
    #[arg(long, global = true)]
    pub(crate) kv_target_tokens: Option<u64>,
    /// Refuse the launch below this many KV tokens (default: min(256K, model context)).
    #[arg(long, global = true)]
    pub(crate) kv_min_tokens: Option<u64>,
    /// Cap pool growth after the layout is fixed (default: all remaining memory).
    #[arg(long, global = true)]
    pub(crate) kv_max_tokens: Option<u64>,
    /// Spark routed-expert weights in the GB10 display carveout lent by a
    /// validated spark-attic atticd (`SPARK_CARVEOUT`, default auto: used where
    /// present, fail-open); `off` never connects and plans without it.
    #[arg(long, global = true, value_enum)]
    pub(crate) spark_carveout: Option<SparkCarveout>,
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SparkCarveout { Auto, Off }

impl MemoryArgs {
    /// The family argv wins key by key over the outer `serve`/`golden` argv.
    pub(crate) fn or(self, outer: Self) -> Self {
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

    pub(crate) fn policy(self) -> cuteafd_core::memory_policy::MemoryPolicy {
        cuteafd_core::memory_policy::MemoryPolicy {
            gpu_cap: self.gpu_memory_cap, spark_cap: self.spark_memory_cap,
            gpu_reserve: self.gpu_reserve, spark_reserve: self.spark_reserve,
            family_reserve: self.family_reserve, memory_padding: self.memory_padding, kv_target: self.kv_target_tokens,
            kv_min: self.kv_min_tokens, kv_max: self.kv_max_tokens,
            graph_node_padding: self.graph_node_padding.unwrap_or_default(),
        }
    }

    pub(crate) fn any_gpu(self) -> bool {
        self.gpu_memory_cap.is_some() || self.gpu_reserve.is_some() || self.family_reserve.is_some() || self.memory_padding.is_some() || self.graph_node_padding.is_some()
    }
}

/// A positive number of seconds (fractions allowed).
fn parse_idle_park(text: &str) -> std::result::Result<f64, String> {
    let seconds: f64 = text.parse().map_err(|_| format!("{text:?} is not a number of seconds"))?;
    if !(seconds.is_finite() && seconds > 0.0) { return Err(format!("idle park seconds must be positive, got {text}")); }
    Ok(seconds)
}

#[derive(Debug, Parser)]
#[command(name = "cuteafd", about = "CUTEAFD phase0 runtime CLI")]
pub(crate) struct Cli {
    /// Per-rank idle MemAvailable samples from the launcher (JSON, boot-keyed).
    #[arg(long, global = true)]
    pub(crate) spark_memory_samples: Option<String>,
    /// Skip startup prewarm of rank-local graph sites; they capture lazily. Spanning sites always prewarm.
    #[arg(long, global = true)]
    pub(crate) graph_no_prewarm: bool,
    /// Prefer a cold compatible donor even below the graph soft cap.
    #[arg(long, global = true)]
    pub(crate) graph_donor_always: bool,
    /// Extra idle cycles required of below-soft-cap donors (requires donor-always when non-zero).
    #[arg(long, global = true, default_value_t = 0)]
    pub(crate) graph_donor_cold_lag: u64,
    /// Minimum physical GPU free bytes after graph capture (default MEMORY_PADDING/2); size or gpuN=size, 0 disables.
    #[arg(long, global = true)]
    pub(crate) graph_disable_low_mem: Option<String>,
    /// Spark prefill expert replies. Explicit selections apply even to small units.
    /// Omission keeps BF16 combined replies and Muse's split NVFP4 partial replies.
    #[arg(long, global = true, env = "CUTEAFD_SPARK_PREFILL_REPLY_FORMAT")]
    pub(crate) spark_prefill_reply_format: Option<cuteafd_core::SparkReplyFormat>,
    /// Spark decode and speculative verify replies (BF16 when omitted).
    #[arg(long, global = true, env = "CUTEAFD_SPARK_DECODE_REPLY_FORMAT")]
    pub(crate) spark_decode_reply_format: Option<cuteafd_core::SparkReplyFormat>,
    /// Ergo MXFP4 expert activations (`ERGO_EXPERT_ACTIVATIONS`): `a8` (the default;
    /// MXFP8 input and ReLU^2 intermediate) or `a4` (W4A4). The coordinator and every
    /// Spark worker read the same key.
    #[arg(long, global = true, env = "CUTEAFD_ERGO_EXPERT_ACTIVATIONS")]
    pub(crate) ergo_expert_activations: Option<cuteafd_ffi::ergo::ExpertActivations>,
    /// Ergo EXL3 Spark backend (`ERGO_SPARK_EXL3`): `grouped` (default on EXL3 TP6;
    /// shared K45 MUL1 grouped package + checked rotated BF16 partials) or `rank`
    /// (opt-out on TP6, automatic on MXFP4 or non-TP6 EXL3 worlds; legacy unit-major
    /// K4 `ergo_exl3_rank_*`). Coordinator and Spark workers read the same key.
    #[arg(long, global = true, env = "CUTEAFD_ERGO_SPARK_EXL3")]
    pub(crate) ergo_spark_exl3: Option<cuteafd_core::ErgoSparkExl3Mode>,
    /// Reference transform on compressed Spark partial replies (off, mean, svd; default off).
    /// Everything but off is refused until the referenced reply kernels are bound.
    #[arg(long, global = true, env = "CUTEAFD_SPARK_REPLY_TRANSFORM")]
    pub(crate) spark_reply_transform: Option<cuteafd_core::spark_reply::SparkReplyTransform>,
    #[arg(long, global = true, env = "VISION")]
    pub(crate) vision: Option<cuteafd_loader::plan::MediaMode>,
    #[arg(long, global = true, env = "AUDIO")]
    pub(crate) audio: Option<cuteafd_loader::plan::MediaMode>,
    /// Generic-family per-image LM token cap (detail=low also caps at 256).
    #[arg(long, global = true, value_parser = clap::value_parser!(u32).range(1..=16384))]
    pub(crate) max_image_tokens: Option<u32>,
    /// Remote image URL policy; inline data URLs work in every mode.
    #[arg(long, global = true)]
    pub(crate) image_url_fetch: Option<cuteafd_api::openai::media::ImageUrlFetch>,
    /// Device caps, reserves and KV target/min/max (one memory policy for every family).
    #[command(flatten)]
    pub(crate) memory: MemoryArgs,
    /// Retained checkpoint weights per coordinator GPU, including drafter
    /// weights (plan: device capacity after caps; serve: 80 GiB); independent of KV and workspace.
    #[arg(long, global = true)]
    pub(crate) coordinator_weight_budget_gib: Option<f64>,
    /// How host threads wait while serving: `block` (default: each
    /// critical-path wait spins 10 ms, then sleeps; the Spark exchange worker
    /// spins as long, then paces its polling; a less loaded machine) or `spin` (spins throughout,
    /// one busy core per waiting thread). Spark workers read it too.
    #[arg(long, global = true, env = "CUTEAFD_HOST_WAIT", default_value = "block")]
    pub(crate) host_wait: cuteafd_transport::wait_policy::HostWait,
    /// Seconds without an active request after which every polling host thread
    /// parks (no CPU, no GPU work), in either wait mode; the next request
    /// wakes them. Spark workers read it too.
    #[arg(long, global = true, env = "CUTEAFD_IDLE_PARK_SECONDS", default_value_t = 30.0,
        value_parser = parse_idle_park)]
    pub(crate) idle_park_seconds: f64,
    #[command(subcommand)]
    pub(crate) command: Commands,
}

#[derive(Debug, Subcommand)]
pub(crate) enum Commands {
    /// Serve Anthropic Messages, OpenAI Responses and Realtime through an HTTP upstream (no GPUs).
    Gateway(crate::commands::gateway::GatewayArgs),
    /// Usage history: clear either tier, export metadata as CSV, or serve a synthetic demo.
    Usage(crate::commands::usage::UsageArgs),
    Doctor(DoctorArgs),
    /// Describe a checkpoint: family, placement, formats, and what this build lacks.
    Plan(PlanArgs),
    /// Report RDMA ports, link and PCIe rates, subnets and the rail plan.
    Fabric(FabricArgs),
    /// Validate a built library's program table against its PROGRAMS.json (WIP/release seal).
    #[command(hide = true)]
    ProgramsCheck(crate::commands::programs_check::ProgramsCheckArgs),
    /// Serve a checkpoint through the OpenAI API; the family comes from
    /// --snapshot's config.json (or --family). `serve --family ID --help` lists
    /// that family's options.
    Serve(crate::commands::family::FamilyArgs),
    /// Compare a family's coordinator layer by layer with its golden reference
    /// outputs (python/reference/families/<id>); --family or --snapshot picks it.
    Golden(crate::commands::family::FamilyArgs),
    /// Score a DeepSeek V4.1 golden prompt teacher-forced through the serving
    /// worker's scoring probe and compare its logits with golden.py's.
    #[command(hide = true)]
    V41Golden(crate::families::deepseek_v41::v41_golden::GoldenArgs),
    /// Prefill a DeepSeek V4 golden prompt and compare layers and logits.
    #[command(hide = true)]
    Dsv4Golden(crate::families::deepseek_v4::GoldenArgs),
    /// Run GLM 5.x layers through the exported programs and compare with golden.py outputs.
    #[command(hide = true)]
    GlmGolden(crate::families::glm5::GoldenArgs),
    /// Serve LFM3 text on one RTX or two RTX (heads split) through the shared scheduler.
    #[command(name = "serve-lfm3", alias = "lfm3-serve")]
    ServeLfm3(crate::families::lfm3::serve::Args),
    /// Score an LFM3 RTX target on exact vendor-generated positions.
    #[command(hide = true)]
    Lfm3Golden(crate::families::lfm3::golden::Args),
    /// Compare the MiMo V2 coordinator programs layer by layer with python/reference/families/mimo_v2/mimo_v2/golden.py outputs.
    #[command(hide = true)]
    MimoGolden(crate::families::mimo_v2::GoldenArgs),
    /// Serve MiMo V2 Flash (mimo_v2) through the OpenAI API with Spark FP8 experts.
    #[command(hide = true)]
    ServeMimo(crate::families::mimo_v2::serve::ServeArgs),
    /// Compare the GLM 5.3 Flash coordinator programs layer by layer with python/reference/families/glm5_flash/golden.py outputs.
    #[command(hide = true)]
    GlmfGolden(crate::families::glm5_flash::GoldenArgs),
    /// Compare the Qwen 3.8 Flash Next (qwen4_exp) engine layer by layer with
    /// python/reference/families/qwen4/golden.py outputs.
    #[command(hide = true)]
    Qwen4Golden(crate::families::qwen4::GoldenArgs),
    /// Qualify native dense Qwen3.5/3.8 execution against reference outputs.
    #[command(hide = true)]
    Qwen35Golden(crate::families::qwen3_5::GoldenArgs),
    /// Qualify a native Step-5 target prefix with real Spark experts.
    #[command(hide = true)]
    Step5Golden(crate::families::step5::golden::GoldenArgs),
    /// Compare a cold Kimi decoder prefix against a flagged residual state.
    #[command(hide = true)]
    KimiGolden(crate::families::kimi_k3::golden::GoldenArgs),
    /// Qualify native MiniMax full-model prefill with real Spark experts.
    #[command(hide = true)]
    MinimaxGolden(crate::families::minimax_m3::golden::GoldenArgs),
    /// Qualify a native coordinator-only Inkling target prefix.
    #[command(hide = true)]
    Inkling2Golden(crate::families::inkling2::golden::GoldenArgs),
    /// Qualify Inkling 2 Mini TP1 forward, NLL/logits, width invariance and graph parity.
    #[command(hide = true)]
    Inkling2MiniGolden(crate::families::inkling2_mini::golden::GoldenArgs),
    /// Qualify Hy4-flash coordinator text forward, NLL/logits, Engram FP8/BF16, and unit exactness.
    #[command(hide = true)]
    Hy4fGolden(crate::families::hy4_flash::golden::GoldenArgs),
    /// Serve Hy4-flash through the shared scheduler on 1x or 2x RTX (and Spark experts).
    #[command(hide = true)]
    ServeHy4f(crate::families::hy4_flash::serve::ServeArgs),
    /// Qualify Hy4 coordinator text forward, IndexCache sharing, pages-only prefix restore, and TP2.
    #[command(hide = true)]
    Hy4Golden(crate::families::hy4::golden::GoldenArgs),
    /// Serve Hy4 through the shared scheduler on 1x or 2x RTX and Spark experts.
    #[command(hide = true)]
    ServeHy4(crate::families::hy4::serve::ServeArgs),
    /// Serve Inkling through the shared scheduler on one RTX and Spark experts.
    #[command(hide = true)]
    ServeInkling2(crate::families::inkling2::serve::ServeArgs),
    /// Private Ergo native-runtime qualification endpoint.
    #[command(name = "serve-ergo", hide = true)]
    ServeErgo(crate::families::ergo::serve::ServeArgs),
    /// Qualify Ergo coordinator + expert forward, NLL/KL fidelity verdict, decode, and prefix restore.
    #[command(name = "ergo-golden", hide = true)]
    ErgoGolden(crate::families::ergo::golden::GoldenArgs),
    /// Ling-3.2-flash text serving through the shared scheduler (refuses until its routed-expert owners exist).
    #[command(name = "serve-ling3", hide = true)]
    ServeLing3(crate::families::ling3::serve::ServeArgs),
    /// Serve ERNIE 5.5 Flash text through the shared scheduler.
    #[command(name = "serve-ernie55f")]
    ServeErnie55f(crate::families::ernie55_flash::serve::ServeArgs),
    /// Serve Inkling 2 Mini TP1 locally on one RTX through the shared scheduler.
    #[command(hide = true)]
    ServeInkling2Mini(crate::families::inkling2_mini::serve::ServeArgs),
    /// Qualify MiniMax whole-rank serving on the shared scheduler.
    #[command(hide = true)]
    ServeMinimax(crate::families::minimax_m3::serve::ServeArgs),
    /// Serve Kimi K3 with TP2 attention and six real Spark expert ranks.
    #[command(hide = true)]
    ServeKimi(crate::families::kimi_k3::serve::ServeArgs),
    /// Serve an eager native Step-5 target with real Spark experts.
    #[command(hide = true)]
    ServeStep5(crate::families::step5::serve::ServeArgs),
    /// Admit Muse Spark (whole experts expert-parallel on the Sparks); the
    /// execution engine is not built yet, so startup stops after admission.
    #[command(hide = true)]
    ServeMuse(crate::families::muse_spark::serve::ServeArgs),
    /// Qualify Muse packed prefill against the immutable official reference.
    #[command(hide = true)]
    MuseGolden(crate::families::muse_spark::packed_check::GoldenArgs),
    /// Serve dense Qwen BF16 through the shared Qwen scheduler.
    #[command(hide = true)]
    ServeQwen35(crate::families::qwen3_5::serve::ServeArgs),
    /// Serve Qwen 3.8 Flash Next (qwen4_exp) through the OpenAI API on the qwen4 engine.
    #[command(hide = true)]
    ServeQwen4(crate::families::qwen4::serve::ServeArgs),
    /// Serve GLM 5.3 Flash (glm5_next) through the OpenAI API on the glmf engine.
    #[command(hide = true)]
    ServeGlmf(crate::families::glm5_flash::serve::ServeArgs),
    /// Serve a GLM 5.x checkpoint (OpenAI-compatible API) over the glm_* programs and Spark experts.
    #[command(hide = true)]
    ServeGlm(crate::families::glm5::serve::ServeArgs),
    /// Serve a DeepSeek V4 checkpoint (OpenAI API) with Spark experts.
    #[command(hide = true)]
    ServeDsv4(crate::families::deepseek_v4::serve::ServeArgs),
    /// Serve routed experts on a Spark rank over RoCE (every family).
    #[command(alias = "expertd-native")]
    Expertd(NativeExpertDaemonArgs),
    /// Serve the official V4.1 target text path.
    #[command(hide = true)]
    ServeNative(NativeServeArgs),
    /// Benchmark a running server (its own in-server runner), publish
    /// results, or run the release smoke matrix.
    Bench(crate::commands::bench::BenchArgs),
    BenchRdma(BenchRdmaArgs),
    BenchRdmaRing(BenchRdmaRingArgs),
    BenchRemoteArena(BenchRemoteArenaArgs),
    TransportCapabilities(TransportCapabilitiesArgs),
}

#[derive(Debug, Args)]
pub(crate) struct FabricArgs {
    #[arg(long)]
    pub(crate) json: bool,
    /// Native library for the GPU landing probe (default `$CUTEAFD_NATIVE_LIB`;
    /// without one the probe is skipped).
    #[arg(long)]
    pub(crate) native_lib: Option<PathBuf>,
    /// CUDA device the probe lands in.
    #[arg(long, default_value_t = 0)]
    pub(crate) device: i32,
    /// Run untimed host-to-device traffic before the landing probe.
    #[arg(long)]
    pub(crate) landing_warmup: bool,
    /// Run the landing probe this many times back to back (at most five).
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=5))]
    pub(crate) landing_repeats: u32,
    /// A Spark worker (host:port) whose route picks the landing probe's RDMA
    /// device and source GID. Needed when the host carries more than one
    /// RoCE v2 address (for example a management LAN on the rail's port).
    #[arg(long)]
    pub(crate) landing_peer: Option<std::net::SocketAddr>,
    /// Also measure GPU<->GPU peer transfers (copy engine, SM pull/push,
    /// pinned-host bounce; one-way, hops and two-way exchanges, eager and
    /// graph-captured) between the two `--p2p-devices`, idle and under
    /// host->GPU ingress (a proxy for NIC->GPU traffic on the same links).
    #[arg(long)]
    pub(crate) p2p: bool,
    #[arg(long, value_delimiter = ',', default_values_t = [0, 1])]
    pub(crate) p2p_devices: Vec<i32>,
    /// Transfer sizes in bytes (default: one 6144-wide BF16 row, 8 rows,
    /// 1 MiB and a 4096-row prefill chunk).
    #[arg(long, value_delimiter = ',', default_values_t = [12288usize, 98304, 1 << 20, 50331648])]
    pub(crate) p2p_bytes: Vec<usize>,
}

/// `a16|a8` for `--exlr8-prefill-activations` on `plan` and the engine: the loader owns the one
/// enum (the planner charges what admission charges), so clap lists its values via a parser.
pub(crate) fn exlr8_prefill_activations_parser()
    -> impl clap::builder::TypedValueParser<Value = cuteafd_loader::plan::exlr8::PrefillActivations> {
    use clap::builder::TypedValueParser;
    clap::builder::PossibleValuesParser::new(["a16", "a8"])
        .map(|name| name.parse().expect("clap admits only the listed values"))
}

/// Model-lifetime core selection shared by planner, serve and golden commands.
#[derive(Debug, Clone, Default, Args)]
pub(crate) struct CoreViewArgs {
    /// Attention quality tier, independent of weights and KV storage.
    #[arg(long, default_value = "bf16")]
    pub attention_precision: cuteafd_core::attention::AttentionPrecision,
    #[arg(skip)]
    pub selected_view: Option<cuteafd_loader::plan::checkpoint::CheckpointView>,
    /// Select a complete dense-core view; compact widths require an MC checkpoint.
    #[arg(long, env = "CUTEAFD_CORE_VIEW", default_value = "original")]
    pub core_view: cuteafd_loader::plan::checkpoint::CoreView,
}
impl CoreViewArgs {
    pub fn mode(&self) -> cuteafd_loader::plan::checkpoint::CoreView { self.core_view }
    pub fn validate_view(&self, _view: &cuteafd_loader::plan::checkpoint::CheckpointView) -> anyhow::Result<()> { Ok(()) }
    pub fn select(&self, snapshot: &std::path::Path) -> anyhow::Result<cuteafd_loader::plan::checkpoint::CheckpointView> {
        cuteafd_loader::plan::checkpoint::CheckpointView::select(snapshot, self.mode())
    }
    pub fn select_with_manifest(&self, snapshot: &std::path::Path, exlr8_manifest: Option<&str>)
        -> anyhow::Result<cuteafd_loader::plan::checkpoint::CheckpointView> {
        cuteafd_loader::plan::checkpoint::CheckpointView::select_with_manifest(
            snapshot, self.mode(), exlr8_manifest)
    }
}

/// The served core identity a card and fidelity pairing read: `core-view`, its fingerprint,
/// the FP8 recipe and original dtype, published only when the checkpoint declares views
/// (MC). A plain checkpoint has only its own core, so every such record, the `--core-view`
/// launch default included, is withdrawn rather than reported as `original`.
pub(crate) fn publish_core_view(view: &cuteafd_loader::plan::checkpoint::CheckpointView) {
    for (name, value) in core_view_settings(view) {
        match value {
            Some(value) => cuteafd_bench::context::set_resolved(name, &value),
            None => cuteafd_bench::context::withdraw(name),
        }
    }
    tracing::info!(core_view = view.declared_view().map(|v| v.name()), bundle = view.fingerprint(),
        fp8_recipe = view.fp8_recipe(), "selected immutable dense-core view");
}

pub(crate) fn core_view_settings(view: &cuteafd_loader::plan::checkpoint::CheckpointView)
    -> [(&'static str, Option<String>); 4] {
    let declared = view.declared_view();
    [("core-view", declared.map(|v| v.name().to_owned())),
        ("core-view-fingerprint", declared.map(|_| view.fingerprint().to_owned())),
        ("core-fp8-recipe", declared.map(|_| view.fp8_recipe().unwrap_or("none").to_owned())),
        ("core-original-dtype", view.original_core_dtype().map(str::to_owned))]
}

#[derive(Debug, Clone, Args)]
pub(crate) struct PlanArgs {
    #[arg(skip)]
    pub(crate) kimi_content_qualified: bool,
    #[arg(skip)]
    pub(crate) kimi_k3_target: bool,
    #[arg(skip)]
    pub(crate) explicit_settings: std::collections::BTreeSet<String>,
    /// The family's physical KV layouts, resolved from the four KV cache keys once the
    /// checkpoint names the family (`commands::plan::resolve_kv_config`).
    #[arg(skip)]
    pub(crate) kv: crate::commands::plan::PlanKv,
    #[cfg(test)]
    #[arg(skip)]
    pub(crate) test_host_memory: Option<(u64, u64)>,
    /// Activation precision over already-resident FP8 projections: auto, off or group list.
    #[arg(long, env = "CUTEAFD_FP8_PREFILL", default_value = "auto")]
    pub fp8_prefill: cuteafd_loader::plan::fp8_prefill::Policy,
    /// GLM Flash FITQ dense core prefill precision: int8 (A8 IMMA, default) or exact (A16).
    #[arg(long, env = "CUTEAFD_FITQ_PREFILL", default_value = "int8")]
    pub fitq_prefill: cuteafd_loader::plan::fitq_prefill::Policy,
    #[command(flatten)]
    pub attention: CoreViewArgs,
    /// Published EXLR8 manifest name (defaults to bit325).
    #[arg(long, env = "EXLR8_MANIFEST")]
    pub(crate) exlr8_manifest: Option<String>,
    /// Native EXLR8 trellis prefill activations the layout charges (default a16); a8 adds every
    /// prefill lane's MX8 records, as `serve-glm --exlr8-prefill-activations a8` admits them.
    #[arg(long, value_parser = exlr8_prefill_activations_parser())]
    pub(crate) exlr8_prefill_activations: Option<cuteafd_loader::plan::exlr8::PrefillActivations>,
    /// Host RAM cap for preloading mapped tables: every table (rows and scales)
    /// when all fit and the runtime preloads rows (V4.1 Engram), else all separate
    /// per-row scales when they fit; 0 keeps all mapped.
    #[arg(long, default_value_t = 0.0, value_parser = parse_scale_preload_gib)]
    pub mapped_scale_preload_gib: f64,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=8))]
    pub(crate) vision_replicas: u32,
    /// Vision policy (auto does not imply an implemented encoder).
    #[arg(skip = cuteafd_loader::plan::MediaMode::Auto)]
    pub(crate) vision: cuteafd_loader::plan::MediaMode,
    /// Auto enables qualified bundled audio towers, otherwise off.
    #[arg(skip = cuteafd_loader::plan::MediaMode::Auto)]
    pub(crate) audio: cuteafd_loader::plan::MediaMode,
    /// GLM 5.3 Flash's explicit vision template source, as serve-glmf takes it (not opened here).
    /// Without one, automatic vision plans text only when the checkpoint's own chat template
    /// cannot mark images, as serve-glmf serves it.
    #[arg(long)]
    pub(crate) chat_template_from: Option<String>,
    /// Override automatic placement of the untied token embedding.
    #[arg(long, alias = "embed-placement", value_enum)]
    pub(crate) embedding_placement: Option<crate::shared::token_io::EmbedPlacement>,
    /// Hugging Face model id (resolved under HF_HOME) or a snapshot directory.
    pub(crate) model: String,
    #[arg(long)]
    pub(crate) revision: Option<String>,
    #[arg(long)]
    pub(crate) hf_home: Option<PathBuf>,
    /// Exact Spark count (0 selects local-only). Unset uses all available Sparks.
    #[arg(long)]
    pub(crate) spark_ranks: Option<usize>,
    /// Spark inventory available to automatic selection.
    #[arg(long, default_value_t = 6)]
    pub(crate) available_sparks: usize,
    /// Header-only Spark count policy for both coordinator card columns.
    #[arg(long, conflicts_with_all = ["deployment", "files", "fetch", "role"])]
    pub(crate) spark_range: bool,
    /// Resolved global resident-weight ceiling, including drafter weights.
    #[arg(skip)]
    pub(crate) coordinator_weight_budget_gib: Option<f64>,
    /// Resolved global memory policy (caps, reserves, KV target/min/max).
    #[arg(skip)]
    pub(crate) memory: MemoryArgs,
    #[arg(long, default_value_t = false)]
    pub(crate) json: bool,
    /// Original Hugging Face identity when MODEL is a mounted snapshot path.
    #[arg(long, hide = true)]
    pub(crate) checkpoint_model_id: Option<String>,
    /// Resolve deterministic launch settings without computing placement.
    #[arg(long, hide = true)]
    pub(crate) resolve_settings_only: bool,
    /// Emit typed launch decisions; live artifact verification stays with the launcher.
    #[arg(long, conflicts_with_all = ["files", "fetch", "role", "file_layout"])]
    pub(crate) deployment: bool,
    /// Ordered endpoint inventory; selected ranks take its prefix.
    #[arg(long = "deployment-peers", requires = "deployment", value_delimiter = ',')]
    pub(crate) deployment_peers: Vec<String>,
    #[arg(skip)]
    pub(crate) spark_memory_samples: Option<String>,
    /// Preserve launch admission spelling; checked by the native admission parser.
    #[arg(long, requires = "deployment")]
    pub(crate) kv_pool_size: Option<String>,
    /// Emit snapshot-relative paths suitable for rsync --files-from.
    #[arg(long)]
    pub(crate) files: bool,
    /// Role whose headers/files to inspect (coordinator, sparkN, vision, audio, drafter).
    #[arg(long)]
    pub(crate) role: Option<String>,
    /// Select a host from --file-layout, or the destination host for --fetch.
    #[arg(long)]
    pub(crate) host: Option<String>,
    /// JSON host-to-role map, e.g. {"worker":["spark0","vision"]}.
    #[arg(long)]
    pub(crate) file_layout: Option<PathBuf>,
    /// Maximum concurrent transfers when fetching the whole host layout.
    #[arg(long, default_value_t = 2, value_parser = clap::value_parser!(u32).range(1..=16))]
    pub(crate) fetch_parallel: u32,
    /// Copy this role's missing files with rdmasync or rsync; never delete.
    #[arg(long, requires = "destination")]
    pub(crate) fetch: bool,
    /// Transfer source: a local snapshot path or HOST:/snapshot. MODEL supplies
    /// the local index/config used to inventory role requirements.
    #[arg(long, requires = "fetch")]
    pub(crate) source: Option<String>,
    /// Forward the SSH agent to a source peer for peer-to-target copies.
    #[arg(long, requires = "fetch")]
    pub(crate) forward_agent: bool,
    /// Snapshot destination directory. Plain files are valid HF snapshot entries.
    #[arg(long)]
    pub(crate) destination: Option<PathBuf>,
    /// Print the transfer command and bytes without copying.
    #[arg(long, requires = "fetch")]
    pub(crate) dry_run: bool,
    /// Replace matching-size files too.
    #[arg(long, requires = "fetch")]
    pub(crate) force: bool,
    /// Serving KEY=VALUE config whose speculator and media settings to inventory.
    #[arg(long)]
    pub(crate) config: Option<PathBuf>,
    /// Speculator to inventory (auto selects the family's release default).
    #[arg(long, default_value = "auto", value_parser = ["auto", "off", "mtp", "dflash2", "dspark", "dfly2"])]
    pub(crate) speculator: String,
    /// Explicitly include speculator inputs, even when the config disables them.
    #[arg(long, conflicts_with = "no_speculator")]
    pub(crate) include_speculator: bool,
    /// Inventory a slice served with speculation disabled.
    #[arg(long, conflicts_with_all = ["include_speculator", "drafter_snapshot"])]
    pub(crate) no_speculator: bool,
    /// Separately configured drafter checkpoint to include in JSON inventory.
    #[arg(long)]
    pub(crate) drafter_snapshot: Option<PathBuf>,
    /// Charge DFlash FP8 residency (GLM Flash defaults to FP8); explicit false uses BF16.
    #[arg(long, action = clap::ArgAction::Set)]
    pub(crate) draft_fp8: Option<bool>,
    /// GLM Flash FP8 drafter GEMM row mode.
    #[arg(long)]
    pub(crate) draft_linear: Option<crate::shared::fp8_linear::Fp8Rows>,
    /// Separately configured vision checkpoint to include in JSON inventory.
    #[arg(long)]
    pub(crate) vision_snapshot: Option<PathBuf>,
    /// Separately configured audio checkpoint to include in JSON inventory.
    #[arg(long)]
    pub(crate) audio_snapshot: Option<PathBuf>,
    /// Exit non-zero unless every part is servable.
    #[arg(long, default_value_t = false)]
    pub(crate) require_ready: bool,
    /// Lay out each device's memory: weights by group and format, KV pool,
    /// workspaces, runtime and Spark buffers.
    #[arg(long)]
    pub(crate) layout: bool,
    /// Coordinator GPUs for --layout (1 or 2; Qwen currently uses only the first).
    #[arg(long, default_value_t = 1)]
    pub(crate) rtx: usize,
    /// Attention placement: auto is the qualified family default (heads until decided).
    #[arg(long, default_value = "auto", value_parser = ["auto", "context", "layers", "heads"])]
    pub(crate) attention_placement: String,
    /// Explicit KV pool tokens for --layout (0 or omitted: automatic).
    #[arg(long)]
    pub(crate) pool_tokens: Option<u64>,
    /// `MLA_KV_CACHE` for --layout: MLA layers' `content[:rope]` (family default when omitted).
    #[arg(long)]
    pub(crate) mla_kv_cache: Option<cuteafd_core::MlaKvFormat>,
    /// `GQA_KV_CACHE` for --layout: full-attention GQA layers' `k[:v]` (family default when omitted).
    #[arg(long)]
    pub(crate) gqa_kv_cache: Option<cuteafd_core::GqaKvFormat>,
    /// `SWA_KV_CACHE` for --layout: main-model sliding-window layers (family default when omitted).
    #[arg(long)]
    pub(crate) swa_kv_cache: Option<cuteafd_core::KvPrecision>,
    /// Qwen projection residency for --layout.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub(crate) fp8_decode: bool,
    /// Qwen head residency for --layout.
    #[arg(long, default_value_t = false, action = clap::ArgAction::Set)]
    pub(crate) mtp_fp8_head: bool,
    /// GLM Flash KDA projection residency (default: native BF16).
    #[arg(long, value_enum, default_value = "off")]
    pub(crate) kda_fp8: crate::families::glm5_flash::fp8::KdaFp8,
    /// GLM Flash recurrent state storage for --layout.
    #[arg(long, value_enum, default_value = "f32")]
    pub(crate) kda_state: crate::families::glm5_flash::engine::KdaState,
    /// GLM Flash shared target/draft head residency: `auto` (packed TP1, FP8 TP2), `true` (also
    /// `fp8`), `false` (BF16; also `bf16`) or `packed` (the exact 12-bit copy, one GPU).
    #[arg(long = "fp8-head", default_value = "auto", action = clap::ArgAction::Set)]
    pub(crate) head_format: crate::families::glm5_flash::head::GlmfHeadFormat,
    /// GLM Flash BF16 target head arithmetic; FP8 and packed heads use their own GEMVs.
    #[arg(long, value_enum)]
    pub(crate) target_head: Option<crate::shared::target_head::TargetHead>,
    /// GLM Flash draft head arithmetic; it borrows the target's resident copy.
    #[arg(long, value_enum, default_value = "exact")]
    pub(crate) draft_head: crate::shared::speculation::dflash::DraftHead,
    /// Immutable GLM/Qwen attention scratch override.
    #[arg(long, env = "CUTEAFD_ATTENTION_PLAN_ROWS")]
    pub(crate) attention_plan_rows: Option<usize>,
    /// Checkpoint-resident drafter WEIGHT GiB for --layout, counted against the
    /// weight cap; no runtime storage is inferred. Actual drafter headers must agree.
    #[arg(long, default_value_t = 0.0)]
    pub(crate) drafter_gib: f64,
    /// Families on the shared placement solver (V4): `auto` (pool first),
    /// `all` (every routed-expert layer of the target model) or an exact
    /// layer count `N` (the KV pool is then the output).
    #[arg(long, value_parser = |text: &str| text.parse::<cuteafd_loader::placement::OnboardSetting>())]
    pub(crate) rtx_expert_layers: Option<cuteafd_loader::placement::OnboardSetting>,
    /// Removed whole-layer GPU1 placement flag.
    #[arg(long = "peer-expert-ranges", hide = true, value_parser = reject_peer_expert_ranges)]
    pub(crate) deprecated_peer_expert_ranges: bool,
    /// V4: force FP32 FFN exchange for prefill as well as decode.
    #[arg(long)]
    pub(crate) exchange_f32: bool,
    /// Served context: auto fits the admitted pool; a positive count pins it.
    #[arg(long = "max-context-tokens", value_parser = crate::shared::context::parse_tokens::<u64>)]
    pub(crate) context_tokens: Option<u64>,
    /// Prefill workspace capacity for --layout (0: family/image default; GLM 5.3 Flash: per lane).
    #[arg(long, default_value_t = 0)]
    pub(crate) prefill_rows: u64,
    /// Include executed-route telemetry owners in --layout (disable with =false).
    #[arg(long, action = clap::ArgAction::Set, num_args = 0..=1,
        default_missing_value = "true", require_equals = true)]
    pub(crate) expert_usage: Option<bool>,
    /// Prefill units in flight for --layout (0: the family default).
    #[arg(long, default_value_t = 0)]
    pub(crate) prefill_waves: u64,
    /// Decode views: V4.1 accepts 1 or 2 (default 1 on 1× RTX, 2 on 2× RTX; 1 at C1), other families require 1.
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=2))]
    pub(crate) decode_lanes: Option<u8>,
    /// Rows one continuous prefill call streams for --layout (0: the family
    /// default). Shared by every units-span family (launcher PREFILL_SPAN_ROWS).
    #[arg(long, default_value_t = 0)]
    pub(crate) prefill_span_rows: u64,
    /// Global decode/verify row budget for --layout: `auto` (64) or 1..=CONCURRENCY*(max_draft+1)
    /// within the family's exported program capacity (`DECODE_ROWS`).
    #[arg(long, default_value = "auto")]
    pub(crate) decode_rows: cuteafd_loader::plan::decode_rows::DecodeRowsSetting,
    /// Fixed draft length cap (`DRAFT_LENGTH`) for validating `DECODE_ROWS` demand in --layout.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=64))]
    pub(crate) draft_length: Option<u32>,
    /// GLM 5.3 Flash's DSA index storage for --layout (compact is single-GPU only).
    #[arg(long, value_enum)]
    pub(crate) index_cache: Option<crate::families::glm5_flash::engine::IndexCache>,
    /// GLM 5.3 Flash's replay records for --layout (`shared`: in the prefill scratch, one GPU;
    /// `auto`: `shared` on one GPU with an automatic pool and admitted Spark experts, else `own`).
    #[arg(long, value_enum)]
    pub(crate) replay_records: Option<PlanReplayRecords>,
    /// Concurrent sequences for --layout (0: family serving default; otherwise 8 at <=32 GiB, 16 above).
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u64).range(0..=64))]
    pub(crate) concurrency: u64,
    /// V4.1 native dSpark routed-expert TP2; requires --layout, --rtx 2 and dSpark.
    #[arg(long, requires = "layout")]
    pub(crate) tp2_dspark_experts: bool,
    /// Split GLM 5.3/MiMo/Kimi/GLM Flash/Muse DFlash over both target GPUs (explicit false wins over config).
    #[arg(long, action = clap::ArgAction::Set)]
    pub(crate) tp2_dflash: Option<bool>,
    /// Diagnostic recurrent-state slots for --layout; automatic serving storage equals concurrency.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) state_slots: Option<u64>,
    /// Diagnostic active-lane count for GLM Flash's budget-limited prefix mark arena.
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
    pub(crate) mark_lanes: Option<u64>,
    /// Prefix mark arena slots (0 disables marks).
    #[arg(long)]
    pub(crate) prefix_slots: Option<u64>,
    /// Pinned prompt-cache quota for --layout (auto: full-context KV for concurrency + 4,
    /// capped at min(32GiB, 25% host RAM); explicit bytes override both).
    #[arg(long, default_value_t = crate::shared::prefix::HostBudget::DEFAULT)]
    pub(crate) host_cache_bytes: crate::shared::prefix::HostBudget,
    /// Retained-prefix host tier placement (`auto`, `local`, or `spark`) for --layout.
    /// `auto` and `local` are accepted on every family; `spark` is DeepSeek V4.1 only.
    #[arg(long, env = "CUTEAFD_HOST_CACHE_PLACEMENT", value_enum, default_value_t = crate::shared::prefix::HostCachePlacementArg::Auto)]
    pub(crate) host_cache_placement: crate::shared::prefix::HostCachePlacementArg,
    /// V4.1 Engram table placement (`auto`, `local`, or `spark`) for --layout (RFC #425 R2 §5).
    /// `auto` selects Spark RemoteArena Engram (`spark (pending live commit)`) on the qualified
    /// `1xRTX + 4xSpark` FP8/StridedPLE cell when local preload leaves Engram bytes un-preloaded
    /// and Spark leftovers fit (keeping unqualified topologies/encodings `local` with an explicit
    /// reason); `spark` plans Spark RemoteArena Engram and refuses nonzero `--mapped-scale-preload-gib`.
    #[arg(long, value_enum, default_value_t = EngramPlacementArg::Auto)]
    pub(crate) engram_placement: EngramPlacementArg,
    /// V4.1 opt-in background Engram page-cache warming (`ENGRAM_WARM=on`) for --layout parity.
    /// Keeps `ENGRAM_PLACEMENT=auto` local and fails closed when combined with `--engram-placement spark`.
    #[arg(long)]
    pub(crate) engram_warm: bool,
    /// Host media embedding-cache quota for --layout (default min(8GiB, 5% RAM)).
    #[arg(long, value_parser = crate::shared::prefix::parse_bytes)]
    pub(crate) media_cache_bytes: Option<u64>,
    /// MiMo and GLM 5.3 Flash retained snapshots per bank for --layout (matches serving).
    #[arg(long)]
    pub(crate) prefix_cache_entries: Option<u64>,
    /// MiMo and GLM 5.3 Flash device positional-mark budget for --layout, MiB.
    #[arg(long, default_value_t = 2048)]
    pub(crate) prefix_cache_mark_mib: u64,
    /// Experimental MiMo warm DFlash prefix context marks (default off; qualification: https://github.com/tpurtell/cuteafd/issues/41).
    #[arg(long)]
    pub(crate) mimo_prefix_draft: bool,
    /// Experimental Qwen4 MoE exact external DFlash2 retained ring marks (default off).
    #[arg(long)]
    pub(crate) qwen4_moe_prefix_draft: bool,
    /// MiMo target ring count for --layout (at least concurrency).
    #[arg(long = "rings", default_value_t = 0)]
    pub(crate) mimo_rings: u64,
    /// MiMo Spark activation format for --layout (matches serve-mimo).
    #[arg(long, value_enum, default_value = "fp8")]
    pub(crate) expert_input: crate::families::mimo_v2::engine::ExpertInput,
    /// Drafter batch sequences for --layout (defaults to the family serving value).
    #[arg(long)]
    pub(crate) draft_sequences: Option<u64>,
    /// Drafter cache precision. The detected family resolves its physical ring layout.
    #[arg(long = "draft-kv-cache", id = "draft_kv_cache")]
    pub(crate) requested_draft_kv: Option<cuteafd_core::KvPrecision>,
    #[arg(skip = cuteafd_core::GqaPlaneKvLayout::Fp8)]
    pub(crate) draft_kv_cache: cuteafd_core::GqaPlaneKvLayout,
    /// Zero preserves the native drafter context; positive values bound it.
    #[arg(long, default_value_t = 0)]
    pub(crate) draft_context_window: usize,
    /// Muse Spark partial replies (serve-muse's flags): the per-request BF16 row cutoff.
    #[arg(long, default_value_t = cuteafd_loader::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS)]
    pub(crate) expert_partial_bf16_max_rows: usize,
    /// Explicit MiMo drafter context arena for --layout.
    #[arg(long)]
    pub(crate) draft_context_slots: Option<u64>,
    /// Coordinator decode/verify CUDA graphs for every family (matches serving's
    /// `--decode-graphs`; on by default). Off charges no graph reserve.
    #[arg(long, default_value = "on", value_parser = ["on", "off"])]
    pub(crate) decode_graphs: String,
    /// Zero-waste decode-graph buckets (matches serving's `--decode-graph-buckets`,
    /// `DECODE_GRAPH_BUCKETS`; default `auto`). V4.1 and GLM 5.3 / Mistral Large 4
    /// charge the graph working set of the mode their engines resolve this to.
    #[arg(long, value_enum, default_value_t = crate::shared::decode_graph::DecodeGraphBuckets::Auto)]
    pub(crate) decode_graph_buckets: crate::shared::decode_graph::DecodeGraphBuckets,
    /// Prefill arithmetic used by Qwen live-row qualification and placement.
    #[arg(long, value_enum, default_value_t = crate::shared::prefill_packing::PackingMode::default())]
    pub(crate) prefill_packing: crate::shared::prefill_packing::PackingMode,
    /// Physical coordinator SM count for memory-budget simulations.
    #[arg(long)]
    pub(crate) physical_sms: Option<u32>,
    /// Plan the bundled MiMo drafter without FP8 conversion.
    #[arg(long)]
    pub(crate) mimo_draft_bf16: bool,
    /// Plan GLM 5.3's DFlash2 drafter with native BF16 projections.
    #[arg(long)]
    pub(crate) glm5_draft_bf16: bool,
    /// MiMo native local expert package manifest.json for exact scratch.
    #[arg(long)]
    pub(crate) mimo_expert_manifest: Option<PathBuf>,
    /// GLM 5.3 Flash's prefix marks for --layout (`pool`: in pool units, no arena, one reserved
    /// unit beside the pool).
    #[arg(long, value_enum, default_value = "arena")]
    pub(crate) prefix_marks: crate::families::glm5_flash::prefix::PrefixMarks,
    /// Native drafter stages, 0 disables the native drafter.
    #[arg(long, default_value_t = 3)]
    pub(crate) native_mtp_layers: usize,
    /// Matching image PROGRAMS.json for exact V4 Flash/Pro workspaces.
    #[arg(long)]
    pub(crate) workspace_manifest: Option<PathBuf>,
    /// Local sealed coordinator artifact bundle, private ERNIE BF16 qualification only.
    #[arg(long, hide = true)]
    pub(crate) ernie_draft_qualification: Option<PathBuf>,
}

#[derive(clap::ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlanReplayRecords {
    Auto,
    Own,
    Shared,
}

#[derive(Debug, Args)]
pub(crate) struct DoctorArgs {
    #[arg(long, default_value = "coordinator")]
    pub(crate) role: String,
    #[arg(long, default_value = DEFAULT_MODEL_ID)]
    pub(crate) model_id: String,
    #[arg(long)]
    pub(crate) hf_home: Option<PathBuf>,
    #[arg(long, default_value_t = false)]
    pub(crate) json: bool,
}







#[derive(Debug, Args)]
pub(crate) struct NativeExpertDaemonArgs {
    #[command(flatten)]
    pub attention: CoreViewArgs,
    /// Load the checkpoint vision tower in this expert process.
    #[arg(long, conflicts_with = "encoder_only")]
    pub(crate) encoder: bool,
    /// Serve only vision, without reading or allocating routed experts.
    #[arg(long)]
    pub(crate) encoder_only: bool,
    #[arg(long, default_value = "0.0.0.0:9200")]
    pub(crate) encoder_listen: String,
    /// Coordinator's encoder placement SHA-256; checked in the TCP handshake.
    #[arg(long, required_if_eq_any = [("encoder", "true"), ("encoder_only", "true")])]
    pub(crate) encoder_plan_hash: Option<String>,
    /// Explicit checkpoint revision (defaults to snapshot directory name).
    #[arg(long)]
    pub(crate) encoder_revision: Option<String>,
    #[arg(long, default_value_t = 4096, value_parser = clap::value_parser!(u32).range(1..=16698))]
    pub(crate) encoder_max_tokens: u32,
    /// Load the checkpoint audio tower in this expert process.
    #[arg(long, conflicts_with = "audio_encoder_only")]
    pub(crate) audio_encoder: bool,
    /// Serve only audio, without routed experts; may also host vision.
    #[arg(long, conflicts_with = "encoder")]
    pub(crate) audio_encoder_only: bool,
    #[arg(long, default_value = "0.0.0.0:9300")]
    pub(crate) audio_encoder_listen: String,
    #[arg(long, required_if_eq_any = [("audio_encoder", "true"), ("audio_encoder_only", "true")])]
    pub(crate) audio_encoder_plan_hash: Option<String>,
    #[arg(long)]
    pub(crate) audio_encoder_revision: Option<String>,
    /// Official local snapshot directory, including all shard headers.
    #[arg(long)]
    pub(crate) snapshot: PathBuf,
    /// Published native EXLR8 manifest; binds the worker bootstrap identity.
    #[arg(long, env = "EXLR8_MANIFEST")]
    pub(crate) exlr8_manifest: Option<String>,
    /// Native EXLR8 routed expert prefill activations; decode (`rows <= 64`) always keeps A16.
    #[arg(long, value_parser = exlr8_prefill_activations_parser(), default_value_t = crate::shared::experts::exlr8::Exlr8PrefillActivations::A16)]
    pub(crate) exlr8_prefill_activations: crate::shared::experts::exlr8::Exlr8PrefillActivations,
    /// Spark-role native library built with V4.1 expert AOT kernels.
    #[arg(long)]
    pub(crate) native_lib: PathBuf,
    /// Override the native EXL3 rank directory containing m1, m16 and larger capacities.
    #[arg(long)]
    pub(crate) exl3_aot_dir: Option<PathBuf>,
    /// EXL3 decode schedule: default, or gb10 for the GLM 5.3 Flash TP4 decode exports
    /// (m1-gb10, m80-gb10): the same bits, with weight words staged L2 evict-first and, at
    /// m80, 64x128 tiles at two CTAs per SM.
    #[arg(long, value_enum, default_value_t = crate::shared::experts::exl3::execution::Exl3Schedule::Default)]
    pub(crate) exl3_schedule: crate::shared::experts::exl3::execution::Exl3Schedule,
    /// FITQ routed-expert prefill of this worker's EXL3 units above 128 rows (`FITQ_PREFILL`):
    /// `int8` (default) runs the `m<capacity>-a8` FITQ WS A8 exports of a FITQ checkpoint,
    /// `exact` the A16 ones. Decode and verify units always run A16; other codebooks ignore it.
    #[arg(long, env = cuteafd_loader::plan::fitq_prefill::ENV, default_value = "int8")]
    pub(crate) fitq_prefill: cuteafd_loader::plan::fitq_prefill::Policy,
    /// Override the FP8 expert package layout directory (`fp8-<family>/tp<world>`).
    #[arg(long)]
    pub(crate) fp8_package: Option<PathBuf>,
    #[arg(long, value_parser = clap::value_parser!(u32).range(0..8))]
    pub(crate) rank: u32,
    /// Spark tensor-parallel world; one rank supports whole Qwen EXL3 experts.
    #[arg(long, default_value_t = 4, value_parser = clap::value_parser!(u32).range(1..=8))]
    pub(crate) world: u32,
    /// Total device bytes allowed for resident weights, loading and execution.
    #[arg(long)]
    pub(crate) device_budget_bytes: usize,
    #[arg(long, default_value = "0.0.0.0:9100")]
    pub(crate) listen: String,
}

#[derive(Debug, Args)]
pub(crate) struct BenchRdmaArgs {
    #[arg(long)]
    pub(crate) peer: Option<String>,
    #[arg(long, default_value = "auto")]
    pub(crate) mode: String,
    #[arg(long, default_value_t = 18515)]
    pub(crate) port: u16,
    #[arg(long, default_value = "4096,8192,12288,16384,32768,65536")]
    pub(crate) payload_bytes: String,
    #[arg(long, default_value_t = 2)]
    pub(crate) duration_secs: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub(crate) enum RdmaSendMemory { Pinned, Device }

#[derive(Debug, Args)]
pub(crate) struct BenchRdmaRingArgs {
    #[arg(long, default_value = "server")]
    pub(crate) mode: String,
    #[arg(long, default_value = "0.0.0.0:18525")]
    pub(crate) listen: String,
    #[arg(long)]
    pub(crate) peer: Option<String>,
    #[arg(long)]
    pub(crate) peers: Option<String>,
    #[arg(long, default_value_t = 16 * 1024)]
    pub(crate) slot_bytes: usize,
    #[arg(long, default_value_t = 8)]
    pub(crate) depth: usize,
    #[arg(long, default_value_t = 100)]
    pub(crate) warmup_iterations: usize,
    #[arg(long, default_value_t = 1000)]
    pub(crate) iterations: usize,
    #[arg(long, default_value_t = 1)]
    pub(crate) window: usize,
    #[arg(long)]
    pub(crate) request_bytes: Option<usize>,
    #[arg(long)]
    pub(crate) response_bytes: Option<usize>,
    #[arg(long, default_value_t = 0)]
    pub(crate) compute_delay_us: u64,
    #[arg(long, default_value = "unspecified")]
    pub(crate) network_label: String,
    #[arg(long, default_value_t = false)]
    pub(crate) gpu_echo: bool,
    /// SEND payload storage for the basic client/server diagnostic.
    #[arg(long, value_enum, default_value = "pinned")]
    pub(crate) send_memory: RdmaSendMemory,
    #[arg(long, default_value = "fp8")]
    pub(crate) wire_codec: String,
    #[arg(long, default_value_t = 1)]
    pub(crate) rows: usize,
    /// Hidden-width partial carried by each TP rank in the reduction benchmark.
    #[arg(long, default_value_t = DS4_FLASH_HIDDEN_SIZE)]
    pub(crate) row_width: usize,
    #[arg(long, default_value_t = 1000)]
    pub(crate) kernel_iterations: usize,
    #[arg(long, default_value_t = 0)]
    pub(crate) reduction_rank: usize,
    #[arg(long, default_value_t = 3)]
    pub(crate) reduction_world_size: usize,
    #[arg(long)]
    pub(crate) native_lib: Option<PathBuf>,
    #[arg(long, default_value_t = 30_000)]
    pub(crate) timeout_ms: u64,
}

#[derive(Debug, Args)]
pub(crate) struct BenchRemoteArenaArgs {
    /// Execution role: `server` (Spark target) or `client` (RTX initiator).
    #[arg(long, default_value = "client")]
    pub(crate) mode: String,
    /// Server listen/bind address (`HOST:PORT`; defaults to loopback `127.0.0.1:18760`).
    #[arg(long, alias = "bind", default_value = "127.0.0.1:18760")]
    pub(crate) listen: String,
    /// Server Spark rank index (0..N-1).
    #[arg(long, default_value_t = 0)]
    pub(crate) rank: usize,
    /// Comma-separated Spark server `HOST:PORT` peers for client mode.
    #[arg(long)]
    pub(crate) peers: Option<String>,
    /// Server 2 MiB THP arena size in bytes (default: 1 GiB; use 33822867456 for 31.5 GiB).
    #[arg(long, default_value_t = 1 << 30)]
    pub(crate) arena_bytes: usize,
    /// G0 suites to run: `all` or comma-separated `decisive,write-congestion,write-inflight-ab,gpu-ro-ab`.
    #[arg(long, default_value = "all")]
    pub(crate) suites: String,
    /// CUDA device ordinal on the RTX initiator (0 = gpu0, 1 = gpu1).
    #[arg(long, default_value_t = 0)]
    pub(crate) cuda_device: i32,
    /// RC QPs per RemoteArena QP set (RFC §1 default: 4).
    #[arg(long, default_value_t = 4)]
    pub(crate) qps: u32,
    /// Send-queue WR window per QP (RFC §1 default: 256).
    #[arg(long, default_value_t = 256)]
    pub(crate) window: u32,
    /// Warmup trials excluded from reported timing statistics.
    #[arg(long, default_value_t = 1)]
    pub(crate) warmup: usize,
    /// Timed warm repetitions per cell/arm.
    #[arg(long, default_value_t = 5)]
    pub(crate) repeats: usize,
    /// Comma-separated Engram 264 B READ row counts per Spark (Suite 1).
    #[arg(long, default_value = "4,256,11008")]
    pub(crate) engram_batches: String,
    /// Comma-separated KV payload sizes in bytes (Suites 1-4).
    #[arg(long, default_value = "41984,91136")]
    pub(crate) kv_sizes: String,
    /// KV operations per Spark rank per trial (Suites 1-4).
    #[arg(long, default_value_t = 1024)]
    pub(crate) kv_batch: usize,
    /// Comma-separated concurrent Spark rank counts for Suites 2 & 3.
    #[arg(long, default_value = "1,2,6")]
    pub(crate) rank_counts: String,
    /// Comma-separated `max_inflight_write_bytes` limits for Suite 3 matched interleaved A/B.
    #[arg(long, default_value = "1048576,2097152,unbounded")]
    pub(crate) write_limits: String,
    /// Path to `libcuteafd_native.so` (or set `CUTEAFD_NATIVE_LIB`).
    #[arg(long)]
    pub(crate) native_lib: Option<PathBuf>,
    /// Optional explicit RDMA HCA device name (e.g. `mlx5_0`).
    #[arg(long)]
    pub(crate) rdma_device: Option<String>,
    /// Optional explicit RDMA port number (1-based).
    #[arg(long)]
    pub(crate) rdma_port: Option<u32>,
    /// Optional explicit RoCEv2 GID index.
    #[arg(long)]
    pub(crate) gid_index: Option<u32>,
    /// Sysfs root for InfiniBand/RoCE/netdev counter snapshots (default: `/sys`).
    #[arg(long, default_value = "/sys")]
    pub(crate) sysfs_root: PathBuf,
    /// Output directory for `results.json` and `REPORT.md`.
    #[arg(long, default_value = "remote-arena-g0-out")]
    pub(crate) output_dir: PathBuf,
    /// Control and RDMA barrier timeout in milliseconds.
    #[arg(long, default_value_t = 60_000)]
    pub(crate) timeout_ms: u64,
    /// Per-run shared authentication token for control-plane handshake (also read from
    /// `CUTEAFD_G0_AUTH_TOKEN`; required for non-loopback server binds).
    #[arg(long, env = "CUTEAFD_G0_AUTH_TOKEN", hide_env_values = true)]
    pub(crate) auth_token: Option<String>,
    /// Skip startup `gpu_landing_probe` loopback check.
    #[arg(long, default_value_t = false)]
    pub(crate) skip_gpu_probe: bool,
    /// Opt-in CPU loopback/mock mode driving real `RemoteArenaEngine` without RDMA/CUDA hardware.
    #[arg(long, default_value_t = false)]
    pub(crate) mock: bool,
    /// Simulated Spark rank count in `--mock` mode.
    #[arg(long, default_value_t = 6)]
    pub(crate) mock_ranks: usize,
    /// Simulated Spark arena bytes per rank in `--mock` mode (2 MiB-aligned).
    #[arg(long, default_value_t = 128 * 1024 * 1024)]
    pub(crate) mock_arena_bytes: usize,
}




#[derive(Debug, Args)]
pub(crate) struct TransportCapabilitiesArgs {
    #[arg(long)]
    pub(crate) benchmark_jsonl: Option<PathBuf>,
    #[arg(long)]
    pub(crate) out: Option<PathBuf>,
}



#[cfg(test)]
mod tests {
    #[test]
    fn core_view_is_reported_only_for_checkpoints_that_declare_views() -> anyhow::Result<()> {
        use cuteafd_loader::plan::{checkpoint::{CheckpointView, CoreView, view::FP8_RECIPE}, testing};
        let shapes = std::collections::BTreeMap::from([("lm_head.weight".to_owned(), vec![128, 128])]);
        let mc = tempfile::tempdir()?;
        testing::write_mc_snapshot(mc.path(), &serde_json::json!({}), &[], &shapes);
        for (mode, recipe) in [(CoreView::Original, "none"), (CoreView::K6Compact, "none"),
            (CoreView::K8Compact, "none"), (CoreView::Fp8Compact, FP8_RECIPE)] {
            let view = CheckpointView::select(mc.path(), mode)?;
            assert_eq!(super::core_view_settings(&view), [("core-view", Some(mode.name().to_owned())),
                ("core-view-fingerprint", Some(view.fingerprint().to_owned())),
                ("core-fp8-recipe", Some(recipe.to_owned())),
                ("core-original-dtype", Some("BF16".into()))]);
        }
        // A plain (K4/K6-core, vendor FP8 or BF16) checkpoint has no view to report.
        let plain = tempfile::tempdir()?;
        testing::write_snapshot(plain.path(), &testing::kimi_k3_config(), &testing::kimi_k3_tensors(false), None);
        let view = CheckpointView::select(plain.path(), CoreView::Original)?;
        assert_eq!(super::core_view_settings(&view),
            [("core-view", None), ("core-view-fingerprint", None), ("core-fp8-recipe", None), ("core-original-dtype", None)]);
        let mut context = cuteafd_bench::context::ServerContext { settings: vec![cuteafd_bench::report::Setting {
            name: "core-view".into(), value: Some("original".into()), default: Some("original".into()),
            source: "default".into() }], ..Default::default() };
        for (name, value) in super::core_view_settings(&view) {
            match value { Some(value) => context.resolve(name, &value), None => context.withdraw(name) }
        }
        assert!(context.report_settings().iter().all(|s| !s.name.starts_with("core-")));
        Ok(())
    }

    #[test]
    fn memory_policy_flags_parse_sizes_and_reject_percentages() {
        use clap::Parser;
        let cli = super::Cli::try_parse_from(["cuteafd", "--gpu-memory-cap", "32GiB", "--spark-memory-cap", "100GiB",
            "--gpu-reserve", "3GiB", "--spark-reserve", "512MiB", "--family-reserve", "2GB", "--memory-padding", "100MiB", "--graph-node-padding", "rtx=2.5%,spark=100", "--kv-target-tokens", "1048576",
            "--kv-min-tokens", "65536", "--kv-max-tokens", "4194304", "plan", "/model"]).unwrap();
        let policy = cli.memory.policy();
        assert_eq!(policy, cuteafd_core::memory_policy::MemoryPolicy { gpu_cap: Some(32 << 30), spark_cap: Some(100 << 30),
            gpu_reserve: Some(3 << 30), spark_reserve: Some(512 << 20), family_reserve: Some(2_000_000_000), memory_padding: Some(100 << 20),
            graph_node_padding: "rtx=2.5%,spark=100".parse().unwrap(), kv_target: Some(1 << 20), kv_min: Some(65_536), kv_max: Some(4 << 20) });
        assert!(policy.validate().is_ok());
        assert_eq!(super::Cli::try_parse_from(["cuteafd", "plan", "/model"]).unwrap().memory.policy(), Default::default());
        for (flag, value) in [("--gpu-memory-cap", "50%"), ("--gpu-reserve", "10%"), ("--spark-memory-cap", "1TB"),
            ("--family-reserve", "-1GiB"), ("--memory-padding", "10%"), ("--kv-max-tokens", "2M")] {
            assert!(super::Cli::try_parse_from(["cuteafd", flag, value, "plan", "/model"]).is_err(), "{flag} {value}");
        }
        // Family argv wins key by key over the outer argv.
        let outer = super::MemoryArgs { gpu_memory_cap: Some(1), family_reserve: Some(2), ..Default::default() };
        let inner = super::MemoryArgs { gpu_memory_cap: Some(3), ..Default::default() };
        assert_eq!((inner.or(outer).gpu_memory_cap, inner.or(outer).family_reserve), (Some(3), Some(2)));
    }

    #[test]
    fn graph_physical_floor_is_a_global_size_or_device_selection() {
        use clap::Parser;
        for argv in [vec!["cuteafd", "--graph-disable-low-mem", "gpu0=0,gpu1=50MiB", "plan", "/model"],
            vec!["cuteafd", "plan", "/model", "--graph-disable-low-mem", "gpu0=0,gpu1=50MiB"]] {
            let cli = super::Cli::try_parse_from(argv).unwrap();
            assert_eq!(cli.graph_disable_low_mem.as_deref(), Some("gpu0=0,gpu1=50MiB"));
        }
    }

    #[test]
    fn reply_phase_flags_are_independent_global_selections() {
        use clap::Parser;
        use cuteafd_core::SparkReplyFormat;
        for prefill in ["bf16", "fp8", "nvfp4"] {
            for decode in ["bf16", "fp8", "nvfp4"] {
                for argv in [vec!["cuteafd", "--spark-prefill-reply-format", prefill,
                        "--spark-decode-reply-format", decode, "plan", "/model"],
                    vec!["cuteafd", "plan", "/model", "--spark-prefill-reply-format", prefill,
                        "--spark-decode-reply-format", decode]] {
                    let cli = super::Cli::try_parse_from(argv).unwrap();
                    assert_eq!(cli.spark_prefill_reply_format, Some(prefill.parse::<SparkReplyFormat>().unwrap()));
                    assert_eq!(cli.spark_decode_reply_format, Some(decode.parse::<SparkReplyFormat>().unwrap()));
                }
            }
        }
    }

    #[test]
    fn reply_transform_is_a_global_selection_defaulting_to_none() {
        use clap::Parser;
        use cuteafd_core::spark_reply::SparkReplyTransform;
        let omitted = super::Cli::try_parse_from(["cuteafd", "plan", "/model"]).unwrap();
        assert_eq!(omitted.spark_reply_transform, None);
        for (text, value) in [("off", SparkReplyTransform::Off), ("mean", SparkReplyTransform::Mean),
            ("svd", SparkReplyTransform::Svd)] {
            for argv in [vec!["cuteafd", "--spark-reply-transform", text, "plan", "/model"],
                vec!["cuteafd", "plan", "/model", "--spark-reply-transform", text]] {
                assert_eq!(super::Cli::try_parse_from(argv).unwrap().spark_reply_transform, Some(value));
            }
        }
        assert!(super::Cli::try_parse_from(["cuteafd", "--spark-reply-transform", "on", "plan", "/model"]).is_err());
    }

    #[test]
    fn glm5_tp2_dflash_default_requires_split_and_draft_and_preserves_off() {
        use clap::{CommandFactory, FromArgMatches};
        for command in ["serve-glm", "glm-golden"] {
            for split in [false, true] {
                for draft in [false, true] {
                    for explicit in [None, Some("false"), Some("true")] {
                        let mut argv = vec!["cuteafd", command, "--snapshot", "/model", "--native-lib", "/native.so"];
                        if command == "glm-golden" { argv.extend(["--golden", "/golden"]); }
                        if split { argv.extend(["--split-device", "1"]); }
                        if draft { argv.extend(["--draft", "/draft"]); }
                        if let Some(value) = explicit { argv.extend(["--tp2-dflash", value]); }
                        let matches = super::Cli::command().try_get_matches_from(argv).unwrap();
                        let mut cli = super::Cli::from_arg_matches(&matches).unwrap();
                        super::resolve_tp2_dflash(&mut cli.command, &matches).unwrap();
                        let actual = match cli.command {
                            super::Commands::ServeGlm(args) => args.engine.tp2_dflash,
                            super::Commands::GlmGolden(args) => args.engine.tp2_dflash,
                            _ => panic!("expected GLM command"),
                        };
                        assert_eq!(actual, explicit.map(|v| v == "true").unwrap_or(split && draft),
                            "{command} split={split} draft={draft} explicit={explicit:?}");
                    }
                }
            }
        }
        // Bundled ML4 --dspark defaults TP2 on when split is active, preserves explicit false, and stays off on 1 GPU.
        for (split, explicit, expected) in [
            (false, None, false), (true, None, true), (true, Some("false"), false), (true, Some("true"), true),
        ] {
            let mut argv = vec!["cuteafd", "serve-glm", "--snapshot", "/model", "--native-lib", "/native.so", "--dspark"];
            if split { argv.extend(["--split-device", "1"]); }
            if let Some(value) = explicit { argv.extend(["--tp2-dflash", value]); }
            let matches = super::Cli::command().try_get_matches_from(argv).unwrap();
            let mut cli = super::Cli::from_arg_matches(&matches).unwrap();
            super::resolve_tp2_dflash(&mut cli.command, &matches).unwrap();
            let super::Commands::ServeGlm(args) = cli.command else { panic!("expected ServeGlm"); };
            assert_eq!(args.engine.tp2_dflash, expected, "dspark split={split} explicit={explicit:?}");
        }
    }

    #[test]
    fn glmf_tp2_dflash_default_requires_compatible_draft_and_preserves_off() {
        use clap::{CommandFactory, FromArgMatches};
        let draft = tempfile::tempdir().unwrap();
        for (config, compatible) in [("{}", true), (r#"{"speculators_model_type":"dspark"}"#, false)] {
            std::fs::write(draft.path().join("config.json"), config).unwrap();
            for split in [false, true] {
                for explicit in [None, Some("false"), Some("true")] {
                    let mut argv = vec!["cuteafd", "serve-glmf", "--snapshot", "/model", "--native-lib", "/native.so",
                        "--draft", draft.path().to_str().unwrap()];
                    if split { argv.extend(["--split-device", "1"]); }
                    if let Some(value) = explicit { argv.extend(["--tp2-dflash", value]); }
                    let matches = super::Cli::command().try_get_matches_from(argv).unwrap();
                    let mut cli = super::Cli::from_arg_matches(&matches).unwrap();
                    super::resolve_tp2_dflash(&mut cli.command, &matches).unwrap();
                    let super::Commands::ServeGlmf(args) = cli.command else { panic!("expected GLM Flash"); };
                    assert_eq!(args.engine.tp2_dflash, explicit.map_or(split && compatible, |v| v == "true"));
                }
            }
        }
    }

    #[test]
    fn native_serve_and_golden_commands_check_their_own_p3d_family_records() {
        use clap::Parser;
        for (family, commands) in [
            ("qwen4", ["serve-qwen4", "qwen4-golden"]),
            ("qwen3_5", ["serve-qwen35", "qwen35-golden"]),
            ("minimax_m3", ["serve-minimax", "minimax-golden"]),
            ("inkling2", ["serve-inkling2", "inkling2-golden"]),
            ("inkling2_mini", ["serve-inkling2-mini", "inkling2-mini-golden"]),
        ] {
            for command in commands {
                // Missing required startup arguments are reported after option values have been parsed.
                let parses = |option, value| {
                    match super::Cli::try_parse_from(["cuteafd", command, option, value]) {
                        Ok(_) => true,
                        Err(e) => e.kind() == clap::error::ErrorKind::MissingRequiredArgument,
                    }
                };
                for value in ["bf16", "fp8", "i8", "i8:i4", "i4"] {
                    assert!(parses("--gqa-kv-cache", value), "{command} {value}");
                }
                assert!(!parses("--gqa-kv-cache", "i4:i8"), "{command}");
                if family.starts_with("inkling") {
                    assert!(parses("--swa-kv-cache", "i8"), "{command}");
                    assert!(!parses("--swa-kv-cache", "i4"), "{command}");
                }
            }
        }
    }

    #[test]
    fn retained_draft_kv_defaults_to_fp8_and_preserves_explicit_bf16() {
        use clap::Parser;
        use cuteafd_core::GqaPlaneKvLayout;
        for (flags, expected) in [(vec![], GqaPlaneKvLayout::Fp8),
            (vec!["--draft-kv-cache", "bf16"], GqaPlaneKvLayout::Bf16),
            (vec!["--draft-kv-cache", "fp8"], GqaPlaneKvLayout::Fp8)] {
            let super::Commands::Plan(args) = super::Cli::try_parse_from(
                ["cuteafd", "plan", "/model"].into_iter().chain(flags.iter().copied()))
                .unwrap().command else { panic!("expected plan"); };
            assert_eq!(args.requested_draft_kv.map_or(args.draft_kv_cache.label(), |p| p.label()), expected.label());
            for command in ["serve-glm", "serve-glmf"] {
                let parsed = super::Cli::try_parse_from(
                    ["cuteafd", command, "--snapshot", "/model", "--native-lib", "/native.so"]
                        .into_iter().chain(flags.iter().copied())).unwrap();
                let actual = match parsed.command {
                    super::Commands::ServeGlm(args) => args.engine.draft_kv_cache.label(),
                    super::Commands::ServeGlmf(args) => args.engine.draft_kv_cache.label(),
                    _ => panic!("expected retained-ring family"),
                };
                assert_eq!(actual, expected.label(), "{command}");
            }
        }
        for (flags, expected) in [(vec![], cuteafd_core::WindowedPlaneKvLayout::I8),
            (vec!["--draft-kv-cache", "bf16"], cuteafd_core::WindowedPlaneKvLayout::Bf16),
            (vec!["--draft-kv-cache", "fp8"], cuteafd_core::WindowedPlaneKvLayout::Fp8),
            (vec!["--draft-kv-cache", "i8"], cuteafd_core::WindowedPlaneKvLayout::I8)] {
            let super::Commands::ServeMimo(args) = super::Cli::try_parse_from(
                ["cuteafd", "serve-mimo", "--snapshot", "/model", "--native-lib", "/native.so"]
                    .into_iter().chain(flags.iter().copied())).unwrap().command else {
                panic!("expected serve-mimo");
            };
            assert_eq!(args.engine.draft_kv_cache, expected);
        }
        for (flags, expected) in [(vec![], GqaPlaneKvLayout::Bf16), (vec!["--draft-kv-cache", "bf16"], GqaPlaneKvLayout::Bf16),
            (vec!["--draft-kv-cache", "fp8"], GqaPlaneKvLayout::Fp8)] {
            let super::Commands::ServeMinimax(args) = super::Cli::try_parse_from(
                ["cuteafd", "serve-minimax", "--snapshot", "/model", "--native-lib", "/native.so"]
                    .into_iter().chain(flags.iter().copied())).unwrap().command else {
                panic!("expected serve-minimax");
            };
            assert_eq!(args.draft_kv_cache, expected);
        }
        for (flags, expected) in [(vec![], GqaPlaneKvLayout::I8),
            (vec!["--draft", "/draft"], GqaPlaneKvLayout::I8),
            (vec!["--mtp", "1"], GqaPlaneKvLayout::Bf16),
            (vec!["--draft-kv-cache", "bf16"], GqaPlaneKvLayout::Bf16),
            (vec!["--draft-kv-cache", "fp8"], GqaPlaneKvLayout::Fp8),
            (vec!["--draft-kv-cache", "i8"], GqaPlaneKvLayout::I8),
            (vec!["--mtp", "1", "--draft-kv-cache", "fp8"], GqaPlaneKvLayout::Fp8),
            (vec!["--mtp", "1", "--draft-kv-cache", "i8"], GqaPlaneKvLayout::I8)] {
            let super::Commands::ServeQwen35(args) = super::Cli::try_parse_from(
                ["cuteafd", "serve-qwen35", "--snapshot", "/model", "--native-lib", "/native.so"]
                    .into_iter().chain(flags.iter().copied())).unwrap().command else {
                panic!("expected serve-qwen35");
            };
            assert_eq!(args.resolved_draft_kv_cache(), expected, "{flags:?}");
        }
        for command in ["serve-qwen35", "serve-minimax"] {
            assert!(super::Cli::try_parse_from([
                "cuteafd", command, "--snapshot", "/model", "--native-lib", "/native.so",
                "--draft-kv-cache", "i4"
            ]).is_err(), "{command} has no compiled i4 draft path");
        }
        for (flags, expected) in [(vec![], GqaPlaneKvLayout::I8),
            (vec!["--mtp-golden", "/ref"], GqaPlaneKvLayout::Bf16),
            (vec!["--packed-check", "2", "--packed-mtp"], GqaPlaneKvLayout::Bf16),
            (vec!["--draft-kv-cache", "bf16"], GqaPlaneKvLayout::Bf16),
            (vec!["--draft-kv-cache", "fp8"], GqaPlaneKvLayout::Fp8),
            (vec!["--draft-kv-cache", "i8"], GqaPlaneKvLayout::I8)] {
            let super::Commands::Qwen35Golden(args) = super::Cli::try_parse_from(
                ["cuteafd", "qwen35-golden", "--snapshot", "/model", "--native-lib", "/native.so"]
                    .into_iter().chain(flags.iter().copied())).unwrap().command else {
                panic!("expected qwen35-golden");
            };
            assert_eq!(args.resolved_draft_kv_cache(), expected, "{flags:?}");
        }
        // ML4's drafter has an i8 ring, so GLM's serve and golden parse i8, then check it against
        // the model before they load any weights (families::glm5::check_records).
        for command in ["serve-qwen35", "qwen35-golden", "serve-minimax", "serve-glm"] {
            for bad in ["int8", "i8", "i4", "fp8:fp8", "bf16:bf16"] {
                if bad == "i8" && command != "serve-minimax" { continue; }
                assert!(super::Cli::try_parse_from([
                    "cuteafd", command, "--snapshot", "/model", "--native-lib", "/native.so",
                    "--draft-kv-cache", bad
                ]).is_err(), "{command} {bad}");
            }
        }
    }

    #[test]
    fn fabric_landing_diagnostics_are_bounded_and_opt_in() {
        use clap::Parser;
        let super::Commands::Fabric(args) = super::Cli::try_parse_from(["cuteafd", "fabric"]).unwrap().command
            else { panic!("expected fabric"); };
        assert!(!args.landing_warmup);
        assert_eq!(args.landing_repeats, 1);
        let super::Commands::Fabric(args) = super::Cli::try_parse_from(
            ["cuteafd", "fabric", "--landing-warmup", "--landing-repeats", "3"]).unwrap().command
            else { panic!("expected fabric"); };
        assert!(args.landing_warmup);
        assert_eq!(args.landing_repeats, 3);
        for repeats in ["0", "6", "-1"] {
            assert!(super::Cli::try_parse_from(["cuteafd", "fabric", "--landing-repeats", repeats]).is_err());
        }
    }

    #[test]
    fn mapped_scale_cap_defaults_to_zero_and_accepts_a_cap() {
        use clap::Parser;
        for (flags, cap) in [(vec![], 0.0), (vec!["--mapped-scale-preload-gib", "8"], 8.0),
            (vec!["--mapped-scale-preload-gib", "0.5"], 0.5)] {
            let super::Commands::Plan(args) = super::Cli::try_parse_from(
                ["cuteafd", "plan", "/model"].into_iter().chain(flags)).unwrap().command
                else { panic!("expected plan"); };
            assert_eq!(args.mapped_scale_preload_gib, cap);
        }
        for value in ["-1", "NaN", "inf", "1e100", "invalid"] {
            assert!(super::Cli::try_parse_from(["cuteafd", "plan", "/model",
                "--mapped-scale-preload-gib", value]).is_err(), "{value}");
        }
        let super::Commands::ServeNative(args) = super::Cli::try_parse_from([
            "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--mapped-scale-preload-gib", "0"]).unwrap().command
            else { panic!("expected native serve"); };
        assert_eq!(args.mapped_scale_preload_gib, 0.0);
    }

    /// LD-01: the loop-abort run defaults to 512 (ON by default; the
    /// upstream-sync divergence is recorded in the slice RESULT).
    #[test]
    fn loop_abort_run_defaults_to_512() {
        use clap::Parser;
        let base = ["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so"];
        let super::Commands::ServeNative(args) = super::Cli::try_parse_from(base).unwrap().command
            else { panic!("expected native serving"); };
        assert_eq!(args.loop_abort.loop_abort_run, 512);
        assert_eq!(args.loop_abort.loop_abort_copies, 8);
        assert_eq!(args.loop_abort.loop_fast_span, 1024);
        assert_eq!(args.loop_abort.loop_fast_copies, 8);
    }

    /// LD-01/N4: `--loop-abort-run 0` disables rule R only; rule F is gated by
    /// `--loop-fast-span` independently. The full kill switch is both knobs at
    /// zero. The range is 0..=65536.
    #[test]
    fn loop_abort_run_zero_disables_rule_r_only() {
        use clap::Parser;
        let base = ["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so"];
        let super::Commands::ServeNative(args) = super::Cli::try_parse_from(
            base.iter().chain(["--loop-abort-run", "0"].iter())).unwrap().command else {
            panic!("expected native serving") };
        assert_eq!(args.loop_abort.loop_abort_run, 0);
        assert_eq!(args.loop_abort.loop_fast_span, 1024, "rule F stays on");
        assert!(super::Cli::try_parse_from(
            base.iter().chain(["--loop-abort-run", "65537"].iter())).is_err());
        assert!(super::Cli::try_parse_from(
            base.iter().chain(["--loop-abort-copies", "1"].iter())).is_err());
        assert!(super::Cli::try_parse_from(
            base.iter().chain(["--loop-fast-copies", "65"].iter())).is_err());
    }

    /// LD-01/N4: the full kill switch is both rule knobs at zero.
    #[test]
    fn loop_abort_both_rules_zero_is_the_kill_switch() {
        use clap::Parser;
        let base = ["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so"];
        let super::Commands::ServeNative(args) = super::Cli::try_parse_from(
            base.iter().chain(["--loop-abort-run", "0", "--loop-fast-span", "0"].iter()))
            .unwrap().command else { panic!("expected native serving") };
        let config = args.loop_abort.config();
        assert_eq!(config.run, 0);
        assert_eq!(config.fast_span, 0);
        let super::Commands::ServeNative(enabled_args) = super::Cli::try_parse_from(base)
            .unwrap().command else { panic!("expected native serving") };
        for period in [1, 300] {
            let detail = cuteafd_api::openai::FinishDetail::default();
            let mut abort = config.guard(detail.clone(), 1);
            let mut enabled = enabled_args.loop_abort.config()
                .guard(cuteafd_api::openai::FinishDetail::default(), 2);
            let mut enabled_aborted = false;
            for token in (0..if period == 1 { 2_000 } else { 3_000 }).map(|i| i % period) {
                assert!(!abort.push(token), "the disabled detector never aborts");
                if !enabled_aborted { enabled_aborted = enabled.push(token); }
            }
            assert!(enabled_aborted, "CLI defaults must abort period {period}");
            assert_eq!(detail.name(), None);
        }
    }

    #[test]
    fn engram_warm_is_an_opt_in_v41_switch_on_serve_and_plan() {
        use clap::Parser;
        let base = ["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so"];
        for (flags, warm) in [(vec![], false), (vec!["--engram-warm"], true)] {
            let super::Commands::ServeNative(args) = super::Cli::try_parse_from(base.into_iter().chain(flags))
                .unwrap().command else { panic!("expected native serve"); };
            assert_eq!(args.engram_warm, warm);
        }
        for (flags, warm) in [(vec![], false), (vec!["--engram-warm"], true)] {
            let super::Commands::Plan(args) = super::Cli::try_parse_from(
                ["cuteafd", "plan", "/model"].into_iter().chain(flags),
            )
            .unwrap()
            .command
            else {
                panic!("expected plan");
            };
            assert_eq!(args.engram_warm, warm);
        }
        // A switch, not a value.
        assert!(super::Cli::try_parse_from(base.into_iter().chain(["--engram-warm", "on"])).is_err());
        assert!(super::Cli::try_parse_from(["cuteafd", "plan", "/model", "--engram-warm", "on"]).is_err());
    }

    #[test]
    fn engram_placement_defaults_auto_and_accepts_local_or_spark() {
        use clap::Parser;
        use cuteafd_core::remote_arena::{EngramPlacementMode, HostCachePlacementMode};
        let base = ["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so"];
        for (flags, expected) in [
            (vec![], EngramPlacementMode::Auto),
            (vec!["--engram-placement", "auto"], EngramPlacementMode::Auto),
            (vec!["--engram-placement", "local"], EngramPlacementMode::Local),
            (vec!["--engram-placement", "spark"], EngramPlacementMode::Spark),
        ] {
            let super::Commands::ServeNative(args) = super::Cli::try_parse_from(base.into_iter().chain(flags))
                .unwrap().command else { panic!("expected native serve"); };
            assert_eq!(args.engram_placement.into_mode(), expected);
        }
        assert!(super::Cli::try_parse_from(base.into_iter().chain(["--engram-placement", "remote"])).is_err());

        // `cuteafd plan` accepts `--engram-placement` and `--host-cache-placement` with identical spelling.
        let plan_base = ["cuteafd", "plan", "/model"];
        for (flags, expected_engram, expected_hc) in [
            (vec![], EngramPlacementMode::Auto, HostCachePlacementMode::Auto),
            (vec!["--engram-placement", "auto", "--host-cache-placement", "auto"],
                EngramPlacementMode::Auto, HostCachePlacementMode::Auto),
            (vec!["--engram-placement", "local", "--host-cache-placement", "local"],
                EngramPlacementMode::Local, HostCachePlacementMode::Local),
            (vec!["--engram-placement", "spark", "--host-cache-placement", "spark"],
                EngramPlacementMode::Spark, HostCachePlacementMode::Spark),
        ] {
            let super::Commands::Plan(args) = super::Cli::try_parse_from(plan_base.into_iter().chain(flags))
                .unwrap().command else { panic!("expected plan"); };
            assert_eq!(args.engram_placement.into_mode(), expected_engram);
            assert_eq!(args.host_cache_placement.into_mode(), expected_hc);
        }
        assert!(super::Cli::try_parse_from(["cuteafd", "plan", "/model", "--engram-placement", "remote"]).is_err());
        assert!(super::Cli::try_parse_from(["cuteafd", "plan", "/model", "--host-cache-placement", "remote"]).is_err());
    }

    #[test]
    fn qwen4_moe_prefix_marks_are_explicit_and_default_off_in_both_commands() {
        use clap::Parser;
        for flag in [false, true] {
            let extra = flag.then_some("--qwen4-moe-prefix-draft");
            let super::Commands::Plan(plan) = super::Cli::try_parse_from(
                ["cuteafd", "plan", "/model"].into_iter().chain(extra))
                .unwrap().command else { panic!("expected plan"); };
            assert_eq!(plan.qwen4_moe_prefix_draft, flag);
            let super::Commands::ServeQwen4(serve) = super::Cli::try_parse_from(
                ["cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/native.so"]
                    .into_iter().chain(extra)).unwrap().command else { panic!("expected Qwen4 serve"); };
            assert_eq!(serve.qwen4_moe_prefix_draft, flag);
        }
    }

    #[test]
    fn plan_mimo_prefix_marks_stay_experimental_and_off() {
        use clap::{CommandFactory, Parser};
        let super::Commands::Plan(args) = super::Cli::try_parse_from(
            ["cuteafd", "plan", "/model"]).unwrap().command else { panic!("expected plan"); };
        assert!(!args.mimo_prefix_draft);
        let super::Commands::ServeNative(served) = super::Cli::try_parse_from(
            ["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so"])
            .unwrap().command else { panic!("expected native serve"); };
        assert!(!served.prefix.mimo_prefix_draft);
        let mut cli = super::Cli::command();
        let help = cli.find_subcommand_mut("plan").unwrap().render_long_help().to_string();
        assert!(help.contains("Experimental MiMo warm DFlash"), "{help}");
        assert!(help.contains("https://github.com/tpurtell/cuteafd/issues/41"), "{help}");
        assert!(!help.contains("off until qualified"), "{help}");
    }

    #[test]
    fn plan_kv_cache_flags_parse_each_kind_and_refuse_the_removed_flags() {
        use clap::Parser;
        use cuteafd_core::{GqaKvFormat, KvPrecision, MlaKvFormat};
        let base = ["cuteafd", "plan", "/model"];
        let parse = |flags: &[&str]| super::Cli::try_parse_from(base.iter().chain(flags).copied()).map(|cli| {
            let super::Commands::Plan(args) = cli.command else { panic!("expected plan") };
            (args.mla_kv_cache, args.gqa_kv_cache, args.swa_kv_cache, args.requested_draft_kv)
        });
        assert_eq!(parse(&[]).unwrap(), (None, None, None, None));
        // Composite values are logical choices; families resolve and refuse them.
        assert_eq!(parse(&["--mla-kv-cache", "fp8:bf16", "--gqa-kv-cache", "i8:i8", "--swa-kv-cache", "bf16"]).unwrap(),
            (Some(MlaKvFormat::content(KvPrecision::Fp8)), Some(GqaKvFormat::uniform(KvPrecision::I8)), Some(KvPrecision::Bf16), None));
        assert_eq!(parse(&["--mla-kv-cache", "fp8:i8"]).unwrap().0, Some(MlaKvFormat { content: KvPrecision::Fp8, rope: KvPrecision::I8 }));
        assert_eq!(parse(&["--draft-kv-cache", "i8"]).unwrap().3, Some(KvPrecision::I8));
        for flags in [&["--swa-kv-cache", "i8:i8"][..], &["--draft-kv-cache", "fp8:fp8"], &["--draft-kv-cache", "int8"],
            &["--gqa-kv-cache", "int8"], &["--kv-cache", "bf16"], &["--kv-format", "bf16"],
            &["--mimo-kv-cache", "i8"], &["--mimo-swa-kv-cache", "i8"]] {
            assert!(parse(flags).is_err(), "{flags:?}");
        }
    }

    #[test]
    fn dsv4_golden_saves_prefill_or_decode_logits() {
        use clap::Parser;
        let base = ["cuteafd", "dsv4-golden", "--snapshot", "/model", "--native-lib", "/native.so",
            "--golden", "/golden"];
        let super::Commands::Dsv4Golden(args) = super::Cli::try_parse_from(
            base.into_iter().chain(["--nll", "--save-logits", "/rows"])).unwrap().command else {
            panic!("expected DeepSeek V4 golden");
        };
        assert!(args.nll);
        assert_eq!(args.save_logits.as_deref(), Some(std::path::Path::new("/rows")));
        // Without --nll the decode/verify rows past --prefill are saved.
        let super::Commands::Dsv4Golden(args) = super::Cli::try_parse_from(
            base.into_iter().chain(["--prefill", "512", "--verify-rows", "8", "--save-logits", "/rows"])).unwrap().command else {
            panic!("expected DeepSeek V4 golden");
        };
        assert!(!args.nll && args.save_logits.is_some() && args.prefill == Some(512));
    }

    #[test]
    fn graph_donor_cold_lag_is_a_typed_cli_option() {
        use clap::Parser;
        let base = ["cuteafd", "bench-rdma-ring"];
        let defaults = super::Cli::try_parse_from(base).unwrap();
        assert!(!defaults.graph_donor_always);
        assert_eq!(defaults.graph_donor_cold_lag, 0);
        for lag in ["0", "16", "18446744073709551615"] {
            let cli = super::Cli::try_parse_from(base.into_iter().chain([
                "--graph-donor-always", "--graph-donor-cold-lag", lag])).unwrap();
            assert!(cli.graph_donor_always);
            assert_eq!(cli.graph_donor_cold_lag, lag.parse::<u64>().unwrap());
        }
        for lag in ["-1", "cold", "18446744073709551616"] {
            assert!(super::Cli::try_parse_from(base.into_iter().chain([
                "--graph-donor-cold-lag", lag])).is_err());
        }
    }

    #[test]
    fn qwen4_golden_saves_prefill_or_decode_logits() {
        use clap::Parser;
        let base = ["cuteafd", "qwen4-golden", "--snapshot", "/model", "--native-lib", "/native.so",
            "--golden", "/golden"];
        let super::Commands::Qwen4Golden(args) = super::Cli::try_parse_from(
            base.into_iter().chain(["--nll", "--save-logits", "/rows"])).unwrap().command else {
            panic!("expected Qwen 3.8 Flash Next golden");
        };
        assert!(args.nll);
        assert_eq!(args.save_logits.as_deref(), Some(std::path::Path::new("/rows")));
        // Without --nll the decode/verify rows past --prefill are saved.
        let super::Commands::Qwen4Golden(args) = super::Cli::try_parse_from(
            base.into_iter().chain(["--prefill", "512", "--step-rows", "8", "--save-logits", "/rows"])).unwrap().command else {
            panic!("expected Qwen 3.8 Flash Next golden");
        };
        assert!(!args.nll && args.save_logits.is_some() && args.prefill == Some(512));
    }

    #[test]
    fn dsv4_attention_plan_rows_default_auto_and_accept_a_row_count() {
        use clap::Parser;
        let base = ["cuteafd", "dsv4-golden", "--snapshot", "/model", "--native-lib", "/native.so", "--golden", "/golden"];
        let parse = |extra: &[&str]| super::Cli::try_parse_from(base.into_iter().chain(extra.iter().copied()));
        let rows = |extra: &[&str]| match parse(extra).unwrap().command {
            super::Commands::Dsv4Golden(args) => args.engine.attention_plan_rows.0,
            _ => panic!("expected DeepSeek V4 golden"),
        };
        assert_eq!(rows(&[]), None);
        assert_eq!(rows(&["--attention-plan-rows", "auto"]), None);
        assert_eq!(rows(&["--attention-plan-rows", "48"]), Some(48));
        assert!(parse(&["--attention-plan-rows", "0"]).is_err());
        assert!(parse(&["--attention-plan-rows", "wide"]).is_err());
    }

    #[test]
    fn dsv4_quantizer_defaults_to_device_geometry_and_keeps_tuning_optional() {
        use clap::Parser;
        let base = ["cuteafd", "serve-dsv4", "--snapshot", "/model", "--native-lib", "/native.so"];
        let super::Commands::ServeDsv4(defaults) = super::Cli::try_parse_from(base).unwrap().command else {
            panic!("expected DeepSeek V4 serving");
        };
        assert_eq!(defaults.engine.sms, None);
        let super::Commands::ServeDsv4(limited) = super::Cli::try_parse_from(
            base.into_iter().chain(["--sms", "73"])).unwrap().command else {
            panic!("expected DeepSeek V4 serving");
        };
        assert_eq!(limited.engine.sms, Some(73));
        assert!(super::Cli::try_parse_from(base.into_iter().chain(["--sms", "-1"])).is_err());
    }

    #[test]
    fn native_host_cache_accepts_auto_and_legacy_byte_counts() {
        use clap::Parser;
        use crate::shared::prefix::HostBudget;
        let base = ["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--peers", "127.0.0.1:19441"];
        for (value, bytes) in [("auto", None), ("0", Some(0)), ("1GiB", Some(1<<30)),
            ("4294967296", Some(1u64<<32))] {
            let super::Commands::ServeNative(args) = super::Cli::try_parse_from(
                base.into_iter().chain(["--host-cache-bytes", value])).unwrap().command else {
                panic!("expected native serving");
            };
            match (args.prefix.host_cache_bytes, bytes) {
                (HostBudget::Auto, None) => (),
                (HostBudget::Bytes(actual), Some(expected)) => assert_eq!(actual, expected),
                _ => panic!("incorrect host budget mode"),
            }
        }
        assert!(super::Cli::try_parse_from(base.into_iter()
            .chain(["--host-cache-bytes", "-1"])).is_err());
    }

    #[test]
    fn plan_and_every_serve_command_share_the_host_cache_default() {
        use clap::{CommandFactory, Parser};
        use crate::shared::prefix::HostBudget;
        // The host tier sets how many prefix marks stay on each device, so a different default
        // moves placement: the plan must admit what an unflagged serve command runs.
        let cli = Cli::command();
        let default = |name: &str| -> HostBudget {
            let command = cli.find_subcommand(name).unwrap_or_else(|| panic!("{name}: no such command"));
            let arg = command.get_arguments().find(|arg| arg.get_id() == "host_cache_bytes")
                .unwrap_or_else(|| panic!("{name}: no --host-cache-bytes"));
            assert!(arg.get_env().is_none(), "{name}: --host-cache-bytes reads the environment");
            let [value] = arg.get_default_values() else { panic!("{name}: no single default") };
            value.to_str().unwrap().parse().unwrap()
        };
        let super::Commands::Plan(plan) = Cli::try_parse_from(["cuteafd", "plan", "/model"]).unwrap().command else {
            panic!("expected plan");
        };
        assert_eq!((plan.host_cache_bytes, default("plan")), (HostBudget::DEFAULT, HostBudget::DEFAULT));
        for (family, serve, _) in crate::commands::family::FAMILIES {
            assert_eq!(default(serve), plan.host_cache_bytes, "{family}: {serve} and plan resolve different host tiers");
        }
    }

    #[test]
    fn plan_and_every_serve_command_share_context_syntax() {
        use clap::Parser;
        let mut commands = vec![vec!["cuteafd", "plan", "/model"]];
        for family in ["serve-native", "serve-dsv4", "serve-glm", "serve-glmf", "serve-mimo",
            "serve-qwen4", "serve-qwen35", "serve-kimi", "serve-step5", "serve-muse"] {
            let mut command = vec!["cuteafd", family, "--snapshot", "/model", "--native-lib", "/native.so"];
            if family != "serve-qwen35" { command.extend(["--peers", "127.0.0.1:19441"]); }
            commands.push(command);
        }
        for command in commands {
            for context in ["auto", "1", "634304", "1048576"] {
                assert!(Cli::try_parse_from(command.iter().copied()
                    .chain(["--max-context-tokens", context])).is_ok(), "{command:?}: {context}");
            }
            for context in ["0", "01", "-1", "+1", "1048577"] {
                assert!(Cli::try_parse_from(command.iter().copied()
                    .chain(["--max-context-tokens", context])).is_err(), "{command:?}: {context}");
            }
            for removed in ["--context-tokens", "--max-context"] {
                assert!(Cli::try_parse_from(command.iter().copied()
                    .chain([removed, "131072"])).is_err(), "{command:?}: {removed}");
            }
        }
    }

    #[test]
    fn native_limits_default_to_automatic_context_and_allow_pins() {
        use clap::Parser;
        let base = ["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--peers", "127.0.0.1:19441"];
        let super::Commands::ServeNative(args) = super::Cli::try_parse_from(base).unwrap().command else {
            panic!("expected native serving");
        };
        assert_eq!(args.max_context_tokens, 0);
        // HTTP limits are created after admission resolves the automatic extent.
        assert_eq!(args.prefix.reserve.limits(1_048_576).unwrap().output(), 131_072);
        assert_eq!(args.concurrency, 16);
        assert_eq!(args.resolved_prefix_entries(), 20);
        assert_eq!(args.draft_length.effective(7), 7);
        assert!(!args.adaptive_dspark()); // Target-only remains target-only.
        for (flags, adaptive) in [
            (vec!["--dspark"], true),
            (vec!["--dspark", "--independent-decode-lanes"], true),
            (vec!["--dspark", "--draft-length", "5"], false),
        ] {
            let super::Commands::ServeNative(args) = super::Cli::try_parse_from(
                base.into_iter().chain(flags)).unwrap().command else { panic!("expected native serving"); };
            assert_eq!(args.adaptive_dspark(), adaptive);
        }
        assert!(super::Cli::try_parse_from(base.into_iter().chain(["--draft-length", "5"])).is_ok());
        // The removed policies' flags are rejected rather than silently ignored.
        for removed in [["--dspark", "--dspark-adaptive"].as_slice(),
            &["--dspark", "--dspark-confidence-cutoff", "0.5"],
            &["--dspark", "--dspark-reuse-floor", "0.5"]] {
            assert!(super::Cli::try_parse_from(base.into_iter().chain(removed.iter().copied())).is_err());
        }
        // Unset verifies up to the drafter's native seven-token block.
        for (flags, expected) in [
            (vec!["--dspark"], 7),
            (vec!["--dspark", "--rtx-gpus", "1"], 7),
            (vec!["--dspark", "--rtx-gpus", "2"], 7),
            (vec!["--dspark", "--rtx-gpus", "2", "--draft-length", "5"], 5),
            (vec!["--dspark", "--draft-length", "5", "--rtx-gpus", "2"], 5),
            (vec!["--dspark", "--draft-length", "5"], 5),
            (vec!["--dspark", "--rtx-gpus", "2", "--draft-length", "7"], 7),
            (vec!["--dspark", "--draft-policy", "off"], 0),
        ] {
            let super::Commands::ServeNative(args) = super::Cli::try_parse_from(
                base.into_iter().chain(flags)).unwrap().command else { panic!("expected native serving"); };
            assert_eq!(args.draft_length.effective(cuteafd_core::MAX_DSPARK_PROPOSALS), expected);
        }
        for limit in ["1", "2", "3", "4", "5", "6", "7"] {
            assert!(super::Cli::try_parse_from(base.into_iter().chain(["--draft-length", limit])).is_ok());
        }
        for limit in ["0", "invalid"] {
            assert!(super::Cli::try_parse_from(base.into_iter().chain(["--draft-length", limit])).is_err());
        }
        for entries in ["0", "2", "24", "128"] {
            assert!(super::Cli::try_parse_from(base.into_iter().chain(["--prefix-cache-entries", entries])).is_ok());
        }
        assert!(super::Cli::try_parse_from(base.into_iter().chain(["--prefix-cache-entries", "160"])).is_ok());
        for concurrency in ["1", "2", "16", "17", "32", "64"] {
            assert!(super::Cli::try_parse_from(base.into_iter().chain(["--concurrency", concurrency, "--kv-pool-size", "1.5GiB", "--gpu-memory-cap", "87.5GiB"])).is_ok());
        }
        for concurrency in ["0", "65", "128"] {
            assert!(super::Cli::try_parse_from(base.into_iter().chain(["--concurrency", concurrency])).is_err());
        }
        // Sizes only: no percentage ceiling and no removed reservation key.
        assert!(super::Cli::try_parse_from(base.into_iter().chain(["--gpu-memory-cap", "87.5%"])).is_err());
        assert!(super::Cli::try_parse_from(base.into_iter().chain(["--memory-reservation", "87.5GiB"])).is_err());
        for (context, output, valid) in [("256", "128", true), ("auto", "128", true),
            ("1048577", "128", false), ("256", "0", true), ("256", "-1", true), ("256", "393217", true),
            ("256", "12k", false)] {
            let command = base.into_iter().chain(["--max-context-tokens", context, "--max-output-tokens", output]);
            assert_eq!(super::Cli::try_parse_from(command).is_ok(), valid);
        }
    }

    #[test]
    fn native_l2_prefetch_is_the_shared_opt_in_flag() {
        use clap::Parser;
        let base = ["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--peers", "127.0.0.1:19441"];
        if std::env::var_os("CUTEAFD_L2_PREFETCH").is_none() {
            let super::Commands::ServeNative(args) = super::Cli::try_parse_from(base).unwrap().command else {
                panic!("expected native serving");
            };
            // Unset falls back to the family default, which is off for V4.1.
            assert_eq!(args.l2.l2_prefetch, None);
            assert_eq!(crate::shared::l2_prefetch::OTHER_DEFAULT, "off");
        }
        for value in ["off", "auto", "48"] {
            let super::Commands::ServeNative(args) = super::Cli::try_parse_from(
                base.into_iter().chain(["--l2-prefetch", value])).unwrap().command else {
                panic!("expected native serving");
            };
            assert_eq!(args.l2.l2_prefetch.as_deref(), Some(value));
        }
    }
    use super::*;

    #[test]
    fn tp2_dflash_deployment_accepts_explicit_on_and_off_without_layout() {
        for mode in ["--deployment", "--layout", "--spark-range"] {
            for (value, expected) in [("false", false), ("true", true)] {
                let Commands::Plan(args) = Cli::try_parse_from([
                    "cuteafd", "plan", "model", mode, "--rtx", "2",
                    "--speculator", "dflash2", "--tp2-dflash", value,
                ]).unwrap().command else { panic!("expected plan command"); };
                assert_eq!(args.tp2_dflash, Some(expected));
            }
        }
    }


    #[test]
    fn mimo_graph_defaults_and_explicit_overrides_match_plan_and_serving() {
        for (plan_flags, serve_flags, expected) in [
            (vec![], vec![], true),
            (vec!["--decode-graphs", "on"], vec!["--decode-graphs", "true"], true),
            (vec!["--decode-graphs", "off"], vec!["--decode-graphs", "false"], false),
        ] {
            let Commands::Plan(plan) = Cli::try_parse_from(
                ["cuteafd", "plan", "model"].into_iter().chain(plan_flags)).unwrap().command
                else { panic!("plan"); };
            let Commands::ServeMimo(serve) = Cli::try_parse_from(
                ["cuteafd", "serve-mimo", "--snapshot", "/model", "--native-lib", "/native.so"]
                    .into_iter().chain(serve_flags)).unwrap().command else { panic!("serve-mimo"); };
            assert_eq!(plan.decode_graphs == "on", expected);
            assert_eq!(serve.engine.decode_graphs, expected);
        }
        assert!(cuteafd_loader::plan::layout::LayoutOptions::default().decode_graphs);
        for flags in [vec!["--decode-graphs"], vec!["--decode-graphs", "true"],
            vec!["--decode-graphs", "false"], vec!["--decode-graphs", "auto"],
            vec!["--mimo-decode-graphs", "on"], vec!["--step5-decode-graphs", "on"], vec!["--glm-decode-graphs", "on"]] {
            assert!(Cli::try_parse_from(["cuteafd", "plan", "model"].into_iter().chain(flags)).is_err());
        }
    }

    #[test]
    fn six_newly_wired_families_parse_typed_decode_graphs_flag_default_on() {
        for (plan_flags, serve_flags, expected) in [
            (vec![], vec![], true),
            (vec!["--decode-graphs", "on"], vec!["--decode-graphs", "true"], true),
            (vec!["--decode-graphs", "off"], vec!["--decode-graphs", "false"], false),
        ] {
            let Commands::Plan(plan) = Cli::try_parse_from(
                ["cuteafd", "plan", "model"].into_iter().chain(plan_flags)).unwrap().command
                else { panic!("plan"); };
            assert_eq!(plan.decode_graphs == "on", expected);
            let Commands::ServeDsv4(v4) = Cli::try_parse_from(
                ["cuteafd", "serve-dsv4", "--snapshot", "/model", "--native-lib", "/native.so"]
                    .into_iter().chain(serve_flags.iter().copied())).unwrap().command else { panic!("serve-dsv4"); };
            let Commands::ServeNative(v41) = Cli::try_parse_from(
                ["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so"]
                    .into_iter().chain(serve_flags.iter().copied())).unwrap().command else { panic!("serve-native"); };
            let Commands::ServeKimi(kimi) = Cli::try_parse_from(
                ["cuteafd", "serve-kimi", "--snapshot", "/model", "--native-lib", "/native.so"]
                    .into_iter().chain(serve_flags.iter().copied())).unwrap().command else { panic!("serve-kimi"); };
            let Commands::ServeMinimax(minimax) = Cli::try_parse_from(
                ["cuteafd", "serve-minimax", "--snapshot", "/model", "--native-lib", "/native.so"]
                    .into_iter().chain(serve_flags.iter().copied())).unwrap().command else { panic!("serve-minimax"); };
            let Commands::ServeHy4(hy4) = Cli::try_parse_from(
                ["cuteafd", "serve-hy4", "--snapshot", "/model", "--native-lib", "/native.so"]
                    .into_iter().chain(serve_flags.iter().copied())).unwrap().command else { panic!("serve-hy4"); };
            let Commands::ServeHy4f(hy4f) = Cli::try_parse_from(
                ["cuteafd", "serve-hy4f", "--snapshot", "/model", "--native-lib", "/native.so"]
                    .into_iter().chain(serve_flags.iter().copied())).unwrap().command else { panic!("serve-hy4f"); };
            assert_eq!(v4.engine.decode_graphs, expected);
            assert_eq!(v41.decode_graphs, expected);
            assert_eq!(kimi.decode_graphs, expected);
            assert_eq!(minimax.decode_graphs, expected);
            assert_eq!(hy4.decode_graphs, expected);
            assert_eq!(hy4f.decode_graphs, expected);
        }
    }

    #[test]
    fn decode_lane_cli_keeps_family_defaults_and_rejects_invalid_counts() {
        for (value, expected) in [("1", 1), ("2", 2)] {
            let Commands::Plan(args) = Cli::try_parse_from([
                "cuteafd", "plan", "model", "--decode-lanes", value]).unwrap().command else { panic!("plan"); };
            assert_eq!(args.decode_lanes, Some(expected));
        }
        for value in ["0", "3", "auto", "-1"] {
            assert!(Cli::try_parse_from(["cuteafd", "plan", "model", "--decode-lanes", value]).is_err());
        }
        let Commands::ServeNative(args) = Cli::try_parse_from([
            "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--peers", "127.0.0.1:19441"]).unwrap().command else { panic!("native"); };
        assert_eq!(args.decode_lanes, None);
        assert_eq!(args.resolved_decode_lanes(), 1);
        let Commands::ServeNative(args2) = Cli::try_parse_from([
            "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--peers", "127.0.0.1:19441", "--rtx-gpus", "2"]).unwrap().command else { panic!("native2"); };
        assert_eq!(args2.decode_lanes, None);
        assert_eq!(args2.resolved_decode_lanes(), 2);
    }

    #[test]
    fn plan_prefill_wave_option_has_no_lane_alias() {
        let Commands::Plan(args) = Cli::try_parse_from([
            "cuteafd", "plan", "model", "--prefill-waves", "2"]).unwrap().command else {
            panic!("expected plan command");
        };
        assert_eq!(args.prefill_waves, 2);
        assert!(Cli::try_parse_from(["cuteafd", "plan", "model", "--prefill-lanes", "2"]).is_err());
    }

    #[test]
    fn plan_prefill_span_rows_is_one_shared_option() {
        let span = |argv: &[&str]| match Cli::try_parse_from(argv).unwrap().command {
            Commands::Plan(args) => args.prefill_span_rows,
            _ => panic!("expected plan command"),
        };
        assert_eq!(span(&["cuteafd", "plan", "model"]), 0, "0 selects the family default");
        assert_eq!(span(&["cuteafd", "plan", "model", "--prefill-span-rows", "8192"]), 8192);
    }

    #[test]
    fn rdma_send_memory_parses_and_rejects_unknown_backing() {
        use super::RdmaSendMemory;
        for (flags, expected) in [(vec![], RdmaSendMemory::Pinned),
            (vec!["--send-memory", "pinned"], RdmaSendMemory::Pinned),
            (vec!["--send-memory", "device"], RdmaSendMemory::Device)] {
            let Commands::BenchRdmaRing(args) = Cli::try_parse_from(
                ["cuteafd", "bench-rdma-ring"].into_iter().chain(flags)).unwrap().command
                else { panic!("expected ring benchmark"); };
            assert_eq!(args.send_memory, expected);
        }
        assert!(Cli::try_parse_from(["cuteafd", "bench-rdma-ring", "--send-memory", "managed"]).is_err());
    }

    #[test]
    fn transport_benchmark_defaults_use_flash_geometry() {
        let cli = Cli::try_parse_from(["cuteafd", "bench-rdma-ring"]).unwrap();
        let Commands::BenchRdmaRing(args) = cli.command else {
            panic!("expected bench-rdma-ring command");
        };
        assert_eq!(args.row_width, DS4_FLASH_HIDDEN_SIZE);
    }

    #[test]
    fn worker_geometry_is_supplied_by_coordinator_not_launch_flags() {
        use clap::Parser;
        let base = ["cuteafd", "expertd-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--device-budget-bytes", "1000", "--rank", "0"];
        assert!(Cli::try_parse_from(base).is_ok());
        for flag in ["--rdma-endpoints", "--capacity", "--first-layer", "--last-layer", "--max-frame-bytes"] {
            assert!(Cli::try_parse_from(base.into_iter().chain([flag, "1"])).is_err());
        }
        for flag in ["--bf16-ingress", "--placement-handshake"] {
            assert!(Cli::try_parse_from(base.into_iter().chain([flag])).is_err());
        }
    }

    #[test]
    fn spark_topology_flags_are_gone_and_worker_world_is_range_checked() {
        use clap::Parser;
        let serve = ["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--peers", "127.0.0.1:19441"];
        let expert = ["cuteafd", "expertd-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--device-budget-bytes", "1000", "--rank", "0", "--world", "4"];
        for base in [&serve[..], &expert[..]] {
            Cli::try_parse_from(base).unwrap();
            for flag in ["--spark-tp", "--spark-ep"] {
                assert!(Cli::try_parse_from(base.iter().copied().chain([flag, "2"])).is_err(), "{flag}");
            }
        }
        // Whole-expert Qwen TP1 must reach the worker's family validation.
        let one = ["cuteafd", "expertd-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--device-budget-bytes", "1000", "--rank", "0", "--world"];
        let cli = Cli::try_parse_from(one.into_iter().chain(["1"])).unwrap();
        let Commands::Expertd(args) = cli.command else { panic!("expertd-native") };
        assert_eq!((args.rank, args.world), (0, 1));
        for invalid in ["0", "9"] {
            assert!(Cli::try_parse_from(one.into_iter().chain([invalid])).is_err());
        }
        let cli = Cli::try_parse_from(["cuteafd", "expertd-native", "--snapshot", "/model",
            "--native-lib", "/native.so", "--device-budget-bytes", "1000",
            "--rank", "7", "--world", "8"]).unwrap();
        let Commands::Expertd(args) = cli.command else { panic!("expertd-native") };
        assert_eq!((args.rank, args.world), (7, 8));
        let encoder=["cuteafd","expertd-native","--snapshot","/model","--native-lib","/native.so",
            "--device-budget-bytes","1000","--rank","0","--encoder-max-tokens"];
        for rows in ["1","4096","16698"] {
            let cli=Cli::try_parse_from(encoder.into_iter().chain([rows])).unwrap();
            let Commands::Expertd(args)=cli.command else{panic!("expertd-native")};
            assert_eq!(args.encoder_max_tokens,rows.parse::<u32>().unwrap());
        }
        for rows in ["0","16699"] {assert!(Cli::try_parse_from(encoder.into_iter().chain([rows])).is_err());}
    }

    #[test]
    fn serve_native_parses_shared_decode_graph_buckets_option() {
        use crate::shared::decode_graph::DecodeGraphBuckets;
        let base = ["cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so"];
        let Commands::ServeNative(default_args) = Cli::try_parse_from(base).unwrap().command else {
            panic!("expected serve-native");
        };
        assert_eq!(default_args.decode_graph_buckets, DecodeGraphBuckets::Auto);
        for (value, expected) in [
            ("auto", DecodeGraphBuckets::Auto),
            ("on", DecodeGraphBuckets::On),
            ("off", DecodeGraphBuckets::Off),
        ] {
            let Commands::ServeNative(args) = Cli::try_parse_from(
                base.into_iter().chain(["--decode-graph-buckets", value]),
            ).unwrap().command else {
                panic!("expected serve-native");
            };
            assert_eq!(args.decode_graph_buckets, expected);
        }
        for bogus in ["true", "false", "bogus"] {
            assert!(
                Cli::try_parse_from(base.into_iter().chain(["--decode-graph-buckets", bogus])).is_err(),
                "{bogus}"
            );
        }
    }
}

/// CLI spelling for V4.1 `ENGRAM_PLACEMENT=auto|local|spark` (RFC #425 R2 §5).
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

#[derive(Debug, Args)]
pub(crate) struct NativeServeArgs {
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
    pub decode_rows: cuteafd_loader::plan::decode_rows::DecodeRowsSetting,
    /// Host RAM cap for preloading mapped tables: every table (rows and scales)
    /// when all fit and the runtime preloads rows (V4.1 Engram), else all separate
    /// per-row scales when they fit; 0 keeps all mapped.
    #[arg(long, default_value_t = 0.0, value_parser = parse_scale_preload_gib)]
    pub mapped_scale_preload_gib: f64,
    /// After readiness, read both Engram tables once into the page cache on a
    /// background thread (skipped unless available host memory holds them plus
    /// 16 GiB). For checkpoint stores with slow random reads.
    #[arg(long)]
    pub engram_warm: bool,
    /// V4.1 Engram table placement (`ENGRAM_PLACEMENT`): `auto`, `local`, or `spark` (default `auto`).
    /// `auto` uses `spark` on the qualified `1xRTX + 4xSpark` FP8/StridedPLE cell when local preload
    /// leaves Engram bytes un-preloaded, `--engram-warm` is off, and every Spark commits (keeping
    /// unqualified topologies/encodings `local` with an explicit reason); `spark` refuses
    /// `--engram-warm` and nonzero `--mapped-scale-preload-gib`.
    #[arg(long, value_enum, default_value_t = EngramPlacementArg::Auto)]
    pub engram_placement: EngramPlacementArg,
    /// Checked Spark vision replicas; omitted for local RTX fallback.
    #[arg(long)]
    pub vision_peers: Option<String>,
    #[arg(long, requires = "vision_peers")]
    pub encoder_plan_hash: Option<String>,
    #[arg(long, requires = "vision_peers")]
    pub encoder_revision: Option<String>,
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
    /// Public model id; defaults to the snapshot's Hugging Face id.
    #[arg(long)] pub model_id: Option<String>,
    #[arg(long, env = "CUTEAFD_NATIVE_LIB")] pub native_lib: PathBuf,
    #[arg(long,value_delimiter=',',num_args=1..)] pub peers: Vec<std::net::SocketAddr>,
    #[arg(long,default_value="127.0.0.1:8000")] pub listen: String,
}

impl NativeServeArgs {
    pub fn adaptive_dspark(&self) -> bool {
        self.dspark && self.draft_length.draft_length.is_none()
    }
    /// Resolved decode lanes: explicit `--decode-lanes`, else 1 on 1× RTX and 2 on 2× RTX (1 at C1).
    pub(crate) fn resolved_decode_lanes(&self) -> u8 {
        cuteafd_loader::plan::resolve_decode_lanes(
            "deepseek_v41",
            self.decode_lanes,
            u64::from(self.concurrency),
            self.rtx_gpus as usize,
        )
        .unwrap_or_else(|_| self.decode_lanes.unwrap_or(if self.rtx_gpus >= 2 { 2 } else { 1 }))
    }
    /// Resolved decode/verify row budget (64 when `auto`/unset).
    pub(crate) fn resolved_decode_rows(&self) -> u32 {
        self.decode_rows.as_option().unwrap_or(cuteafd_core::V41_VERIFY_ROWS as u32)
    }
    /// Retained snapshots per bank: `--prefix-cache-entries`, or the concurrency-derived default.
    pub(crate) fn resolved_prefix_entries(&self) -> u32 {
        self.prefix.mark_rule(self.concurrency as usize).entries as u32
    }
}

/// Retain a diagnostic for old launch configurations, never the old path.
pub(crate) fn reject_peer_expert_ranges(text: &str) -> Result<bool, String> {
    if text == "false" { return Ok(false); }
    Err("GPU1 whole-layer expert ranges were replaced by TP2 halves (v3 P4); drop --peer-expert-ranges".into())
}

fn parse_scale_preload_gib(value: &str) -> Result<f64, String> {
    let gib: f64 = value.parse::<f64>().map_err(|error| error.to_string())?;
    cuteafd_loader::plan::mapped_scale_preload_bytes(gib).map_err(|error| error.to_string())?;
    Ok(gib)
}
