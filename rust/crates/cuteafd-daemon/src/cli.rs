use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

pub(crate) use crate::families::deepseek_v41::v41_cli::{EngramPlacementArg, NativeServeArgs};
pub(crate) use crate::shared::cli::*;

fn parse_plan_expert_swap_boundary(
    text: &str,
) -> std::result::Result<cuteafd_core::expert_cache::ExpertSwapBoundary, String> {
    text.parse()
        .map_err(|err: cuteafd_core::expert_cache::ExpertSwapBoundaryError| err.to_string())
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
                args.tp2_dflash = cuteafd_loader_kimi_k3::families::kimi_k3::draft::resolve_context_split(snapshot,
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
        Commands::ServeMuseGlimmer(args) => (&mut args.tp2_dflash, "muse_glimmer", args.split_device.is_some(), args.draft.is_some()),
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
    /// Omission keeps BF16 combined replies, Muse's split NVFP4 partial replies, and for Ergo
    /// i8, or i6 with mean when its EXL3 package has the reply_ref sidecar.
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
    /// Ergo Spark request rows (`ERGO_EXPERT_INPUT`): `fp8` (default, FP8 K32) or
    /// `bf16` (unquantized normed rows, about twice the request bytes; EXL3 only).
    #[arg(long, global = true, env = "CUTEAFD_ERGO_EXPERT_INPUT")]
    pub(crate) ergo_expert_input: Option<cuteafd_core::ErgoExpertInput>,
    /// Reference transform on compressed Spark partial replies: off, or mean for Ergo EXL3
    /// i6 and i8 prefill replies (svd is refused). Mean needs the package's reply_ref sidecar,
    /// and ERGO_SPARK_EXL3=grouped takes it with i6 only. Omission keeps off, except that Ergo
    /// EXL3 i6 prefill replies, explicit or by default, take mean; without a usable sidecar
    /// they are i8. With off, an omitted prefill format is i8.
    #[arg(long, global = true, env = "CUTEAFD_SPARK_REPLY_TRANSFORM")]
    pub(crate) spark_reply_transform: Option<cuteafd_core::spark_reply::SparkReplyTransform>,
    #[arg(long, global = true, env = "VISION")]
    pub(crate) vision: Option<cuteafd_loader_plan::plan::MediaMode>,
    #[arg(long, global = true, env = "AUDIO")]
    pub(crate) audio: Option<cuteafd_loader_plan::plan::MediaMode>,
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
    /// weights. Defaults to coordinator capacity after caps. Independent of KV and workspace.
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
        value_parser = crate::shared::cli::parse_idle_park)]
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
    /// Serve Mistral 5 NemoChonk text + native 3-step MoE MTP through the shared scheduler.
    #[command(name = "serve-nemochonk", hide = true)]
    ServeNemoChonk(crate::families::nemochonk::serve::ServeArgs),
    /// Qualify a NemoChonk launch: memory reconciliation, M0-GPU fidelity, bitwise MTP speculation, and exact prefix restore.
    #[command(name = "nemochonk-golden", hide = true)]
    NemoChonkGolden(crate::families::nemochonk::golden::GoldenArgs),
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
    /// Serve Muse Glimmer with a dense TP1 or TP2 target.
    #[command(hide = true)]
    ServeMuseGlimmer(crate::families::muse_glimmer::serve::ServeArgs),
    /// Qualify Muse Glimmer N=1 vs N bitwise logits and KV parity, decode graphs, and prefix restore.
    #[command(name = "muse-glimmer-golden", hide = true)]
    MuseGlimmerGolden(crate::families::muse_glimmer::golden::GoldenArgs),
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
    /// Serve GLM-5.4 (glm_loop) through the OpenAI API.
    #[command(hide = true)]
    ServeGlm54(crate::families::glm54::serve::ServeArgs),
    /// Compare a GLM-5.4 launch with itself: one request and a batch, prefill units, decode steps, snapshots.
    #[command(name = "glm54-golden", hide = true)]
    Glm54Golden(crate::families::glm54::golden::GoldenArgs),
    /// Serve Ling-3.3-flash (bailing_hybrid) through the OpenAI API.
    #[command(name = "serve-ling33", hide = true)]
    ServeLing33(crate::families::ling33::serve::ServeArgs),
    /// Compare a Ling-3.3-flash launch with itself: one request and a batch, prefill units, decode steps, proposed rows, reused slots.
    #[command(name = "ling33-golden", hide = true)]
    Ling33Golden(crate::families::ling33::golden::GoldenArgs),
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
    pub fp8_prefill: cuteafd_loader_plan::plan::fp8_prefill::Policy,
    /// Int8 prefill of EXL3 checkpoints: auto (where its quality is checked), int8 (refuses a package without it) or exact.
    #[arg(long = "exl3-prefill", env = "CUTEAFD_EXL3_PREFILL", default_value = "auto")]
    pub fitq_prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    /// Int8 decode of FITQ 2.0 checkpoints: auto (Qwen4 MoE runs it where the launch can), int8 (refused where it can't
    /// run) or exact.
    #[arg(long = "exl3-decode", env = "CUTEAFD_EXL3_DECODE", default_value = "auto")]
    pub fitq_decode: cuteafd_loader_placement::plan::fitq_decode::Request,
    #[command(flatten)]
    pub attention: CoreViewArgs,
    /// Host RAM preload policy for mapped tables: `auto` (default: applies an
    /// 8 GiB cap to preload ONLY separate split per-row scale tensors when
    /// mapped tables stay local, the host has at least 64 GB of RAM installed
    /// (`MemTotal >= 60 GiB`), and the scales fit after fixed host owners and
    /// local host cache; never preloads full row tables, never pushes
    /// `HOST_CACHE_PLACEMENT=auto` to Sparks, and lets `ENGRAM_PLACEMENT=auto`
    /// promote to Spark), `0` (disable preload), or a positive GiB cap (every
    /// table when all fit and the runtime preloads rows, else all separate
    /// per-row scales when they fit).
    #[arg(long, default_value = "auto", value_parser = parse_scale_preload_gib)]
    pub mapped_scale_preload_gib: cuteafd_loader_plan::plan::ScalePreloadSetting,
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u32).range(1..=8))]
    pub(crate) vision_replicas: u32,
    /// Vision policy (auto does not imply an implemented encoder).
    #[arg(skip = cuteafd_loader_plan::plan::MediaMode::Auto)]
    pub(crate) vision: cuteafd_loader_plan::plan::MediaMode,
    /// Auto enables qualified bundled audio towers, otherwise off.
    #[arg(skip = cuteafd_loader_plan::plan::MediaMode::Auto)]
    pub(crate) audio: cuteafd_loader_plan::plan::MediaMode,
    /// GLM 5.3 Flash's explicit vision template source, as serve-glmf takes it (not opened here).
    /// Without one, automatic vision plans text only when the checkpoint's own chat template
    /// cannot mark images, as serve-glmf serves it.
    #[arg(long)]
    pub(crate) chat_template_from: Option<String>,
    /// Kimi layout only. Match serve-kimi token selection for sampler memory.
    #[arg(long, value_enum, default_value_t = crate::shared::token_io::SelectPlacement::Device)]
    pub(crate) token_select: crate::shared::token_io::SelectPlacement,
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
    /// Include the static LFM3 sidecar and its optional single-card DFlash2 drafter.
    #[arg(long, requires = "deployment")]
    pub(crate) sidecar_lfm3_snapshot: Option<PathBuf>,
    #[arg(long, requires = "sidecar_lfm3_snapshot")]
    pub(crate) sidecar_lfm3_draft: Option<PathBuf>,
    /// Physical SM counts in logical coordinator order for DFlash2 sidecar placement.
    #[arg(long, requires = "sidecar_lfm3_draft", value_delimiter = ',')]
    pub(crate) sidecar_lfm3_sms: Vec<u32>,
    #[arg(long, requires = "sidecar_lfm3_snapshot")]
    pub(crate) sidecar_lfm3_pool_tokens: Option<u64>,
    #[arg(long, requires = "sidecar_lfm3_snapshot")]
    pub(crate) sidecar_lfm3_max_sequences: Option<usize>,
    #[arg(long, requires = "sidecar_lfm3_snapshot")]
    pub(crate) sidecar_lfm3_prefill_rows: Option<usize>,
    /// Include native Qwen3-ASR memory sizing for this KV capacity in the deployment.
    #[arg(long, requires = "deployment")]
    pub(crate) sidecar_asr_pool_tokens: Option<u32>,
    /// Include native Qwen3-TTS memory sizing (RTX + SM121 Spark) in the deployment.
    #[arg(long, requires = "deployment", default_value_t = false)]
    pub(crate) sidecar_tts: bool,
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
    /// Checkpoint a V4.1 EXL3 checkpoint takes its Engram tables from, or a Hy4-flash FITQ 2.0 one its FP8
    /// Engram tables and unencoded vision tower (default: the family's pinned one).
    #[arg(long)]
    pub(crate) engram_snapshot: Option<PathBuf>,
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
    /// Earlier-start server log supplying pre-weight coordinator card memory and pending code.
    #[arg(long, conflicts_with_all = ["spark_range", "files", "fetch", "role", "file_layout", "resolve_settings_only"])]
    pub(crate) card_memory_sample: Option<PathBuf>,
    /// User-facing host path to display for `--card-memory-sample` (set by containerized launchers).
    #[arg(long, hide = true, requires = "card_memory_sample")]
    pub(crate) card_memory_sample_label: Option<String>,
    /// Selected coordinator card(s) physical CUDA total_bytes (comma-separated, set by launchers) to reject cross-card samples.
    #[arg(long, hide = true, requires = "card_memory_sample", value_delimiter = ',')]
    pub(crate) card_memory_sample_total_bytes: Option<Vec<u64>>,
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
    #[arg(long, value_parser = |text: &str| text.parse::<cuteafd_loader_placement::placement::OnboardSetting>())]
    pub(crate) rtx_expert_layers: Option<cuteafd_loader_placement::placement::OnboardSetting>,
    /// Partial-layer expert cache swap boundary (`#1520` Step 2b/Step 3/Step 4, `#1567`, `#1570`, `#1572`, `#1574`, `#1576`, `#1579`):
    /// `off` (default), `static`, or `on` (GLM-5.3-Flash, GLM-5.4, Hy4-flash, NemoChonk, Ling-3.3-flash,
    /// Qwen4 MoE, and DeepSeek-V4.1-Flash FITQ 2.0 1×RTX + Spark launches; `on` supports speculative
    /// drafting under Option C3 per-step lossless pinned-map invariance; other families, non-FITQ2
    /// checkpoints, and unknown values fail closed).
    #[arg(long, env = "EXPERT_SWAP_BOUNDARY", default_value = "off", value_parser = parse_plan_expert_swap_boundary)]
    pub(crate) expert_swap_boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    /// Test switch: who computes an expert of a partially cached layer in prefill when card and Sparks hold it: `none` (the
    /// Sparks) or `all` (the card). NemoChonk, Ling-3.3-flash and GLM-5.4 with `EXPERT_SWAP_BOUNDARY=static|on`.
    #[arg(long, env = "EXPERT_PREFILL_ON_CARD", default_value = "none",
        value_parser = |text: &str| text.parse::<cuteafd_core::expert_cache::ExpertPrefillOnCard>())]
    pub(crate) expert_prefill_on_card: cuteafd_core::expert_cache::ExpertPrefillOnCard,
    /// The server's usage folder. With `EXPERT_SWAP_BOUNDARY=static|on` the decode use saved in it ranks the experts of
    /// partial layers, as in the server. Only read.
    #[arg(long, env = "CUTEAFD_USAGE_DIR")]
    pub(crate) usage_dir: Option<PathBuf>,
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
    pub(crate) decode_rows: cuteafd_loader_plan::plan::decode_rows::DecodeRowsSetting,
    /// Fixed draft length cap (`DRAFT_LENGTH`) for validating `DECODE_ROWS` demand in --layout.
    #[arg(long, value_parser = clap::value_parser!(u32).range(1..=64))]
    pub(crate) draft_length: Option<u32>,
    /// GLM 5.3 Flash's DSA index storage for --layout (`keys` or `compact`).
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
    /// `auto` and `local` are accepted on every family. On DeepSeek V4.1, `auto` prefers
    /// coordinator-local pinned RAM whenever host admission fits the quota and promotes to Spark
    /// `remote-arena/kv` (`spark (pending live commit)`) when host admission cannot fit the quota
    /// locally and Spark attic fits without starving `ENGRAM_PLACEMENT=auto` (emitting a
    /// structured `[UNQUALIFIED_WORK]` warning on promotion). `spark` is DeepSeek V4.1 only
    /// and reserves `remote-arena/kv` first per `SPARK_ADMISSION_ORDER`.
    #[arg(long, env = "CUTEAFD_HOST_CACHE_PLACEMENT", value_enum, default_value_t = crate::shared::prefix::HostCachePlacementArg::Auto)]
    pub(crate) host_cache_placement: crate::shared::prefix::HostCachePlacementArg,
    /// Opt-in `#1521` Landing 1 exclusive whole-page KV tiering (`off`, `spark`, `spark-ddr5`,
    /// or `host-ddr5`; default `off` leaves v10 plans, memory owners, and warnings completely
    /// unchanged).
    #[arg(long, env = "CUTEAFD_KV_TIER", value_enum, default_value_t = crate::shared::prefix::KvTierModeArg::Off)]
    pub(crate) kv_tier: crate::shared::prefix::KvTierModeArg,
    /// V4.1 Engram table placement (`auto`, `local`, or `spark`) for --layout (RFC #425 R2 §5).
    /// `auto` is fit-driven across all Spark topologies (`SPARK_COUNT > 0`) with ABI-supported
    /// 264 B/row FP8/StridedPLE Engram tables: it selects Spark RemoteArena Engram
    /// (`spark (pending live commit)`) whenever local preload leaves Engram bytes un-preloaded,
    /// `--engram-warm` is off, and Spark leftovers fit after `remote-arena/kv` (staying `local`
    /// naturally when Spark RAM is insufficient or the encoding is ABI-unsupported). Verified
    /// `1xRTX (96 GB) + 4xSpark` FP8/StridedPLE cells promote silently; unverified cells emit a
    /// structured `[UNQUALIFIED_WORK]` warning. `spark` plans Spark RemoteArena Engram and refuses
    /// `spark` refuses `--engram-warm` and explicit nonzero `--mapped-scale-preload-gib`.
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
    /// Device positional-mark budget for --layout, MiB (with host retention, explicit
    /// `local`/`spark` and `auto -> local` keep 2 staging marks; DeepSeek V4.1 `auto -> spark`
    /// reserves the full host-off mark count, at least 2, so live Spark fallback to `off` retains
    /// full GPU prefix snapshots). Without it the plan starts from 2048 and may give the marks up to
    /// a tenth of the KV pool more (a fifth where active requests need them); the server then gets
    /// the budget this plan resolved.
    #[arg(long)]
    pub(crate) prefix_cache_mark_mib: Option<u64>,
    /// Whether prefix marks hold the DFlash2 drafter's context for --layout (matches serving).
    #[arg(long, value_name = "auto|on|off", default_value_t)]
    pub(crate) prefix_draft: cuteafd_core::prefix::PrefixDraft,
    /// MiMo target ring count for --layout (at least concurrency).
    #[arg(long = "rings", default_value_t = 0)]
    pub(crate) mimo_rings: u64,
    /// MiMo Spark activation format for --layout (matches serve-mimo).
    #[arg(long, value_enum, default_value = "fp8")]
    pub(crate) expert_input: crate::families::mimo_v2::engine::ExpertInput,
    /// Drafter batch sequences for --layout (defaults to the family serving value).
    #[arg(long, value_parser = clap::value_parser!(u64).range(1..))]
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
    #[arg(long, default_value_t = cuteafd_loader_muse_spark::families::muse_spark::replies::DEFAULT_BF16_MAX_ROWS)]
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
    /// KV tokens a request reserves past its prompt at admission and per top-up
    /// (matches serving's `--kv-decode-reserve-chunk`, `KV_DECODE_RESERVE_CHUNK`;
    /// default 16384).
    #[arg(
        long,
        env = "CUTEAFD_KV_DECODE_RESERVE_CHUNK",
        default_value_t = cuteafd_core::prefix::DEFAULT_KV_DECODE_RESERVE_CHUNK as u64,
        value_parser = clap::value_parser!(u64).range(1..)
    )]
    pub(crate) kv_decode_reserve_chunk: u64,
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
    /// Internal coordinator preflight for a selected Stage A expert slice.
    #[arg(long, hide = true, conflicts_with_all = ["ernie_draft_qualification", "mimo_expert_manifest", "resolve_settings_only",
        "files", "fetch", "role", "file_layout"])]
    pub(crate) expert_aot_bundle: Option<PathBuf>,
    /// Internal V4.1 Stage A discovery, writing a replayable bundle after admission and resolution.
    #[arg(long, hide = true, requires = "layout", conflicts_with_all = ["expert_aot_bundle", "spark_range",
        "ernie_draft_qualification", "mimo_expert_manifest", "resolve_settings_only", "files", "fetch", "role", "file_layout"])]
    pub(crate) expert_aot_discover: Option<PathBuf>,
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


#[cfg(test)]
mod tests {
    #[test]
    fn core_view_is_reported_only_for_checkpoints_that_declare_views() -> anyhow::Result<()> {
        use cuteafd_loader::plan::testing;
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView, plan::checkpoint::view::FP8_RECIPE};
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
            graph_node_padding: "rtx=2.5%,spark=100".parse().unwrap(), kv_target: Some(1 << 20), kv_min: Some(65_536), kv_max: Some(4 << 20), unsampled_cards: false });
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
    fn glimmer_tp2_dflash_defaults_off_and_preserves_explicit_true() {
        use clap::{CommandFactory, FromArgMatches};
        for split in [false, true] {
            for draft in [false, true] {
                for explicit in [None, Some("false"), Some("true")] {
                    let mut argv = vec![
                        "cuteafd", "serve-muse-glimmer", "--snapshot", "/model", "--native-lib", "/native.so",
                    ];
                    if split { argv.extend(["--split-device", "1"]); }
                    if draft { argv.extend(["--draft", "/draft"]); }
                    if let Some(value) = explicit { argv.extend(["--tp2-dflash", value]); }
                    let matches = super::Cli::command().try_get_matches_from(argv).unwrap();
                    let mut cli = super::Cli::from_arg_matches(&matches).unwrap();
                    super::resolve_tp2_dflash(&mut cli.command, &matches).unwrap();
                    let super::Commands::ServeMuseGlimmer(args) = cli.command else {
                        panic!("expected ServeMuseGlimmer");
                    };
                    assert_eq!(args.tp2_dflash, explicit == Some("true"),
                        "split={split} draft={draft} explicit={explicit:?}");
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
    fn mapped_scale_cap_defaults_to_auto_and_accepts_zero_or_cap() {
        use clap::Parser;
        use cuteafd_loader_plan::plan::ScalePreloadSetting;
        for (flags, expected) in [
            (vec![], ScalePreloadSetting::Auto),
            (vec!["--mapped-scale-preload-gib", "auto"], ScalePreloadSetting::Auto),
            (vec!["--mapped-scale-preload-gib", "AUTO"], ScalePreloadSetting::Auto),
            (vec!["--mapped-scale-preload-gib", "0"], ScalePreloadSetting::Gib(0.0)),
            (vec!["--mapped-scale-preload-gib", "8"], ScalePreloadSetting::Gib(8.0)),
            (vec!["--mapped-scale-preload-gib", "0.5"], ScalePreloadSetting::Gib(0.5)),
            (vec!["--mapped-scale-preload-gib", "256"], ScalePreloadSetting::Gib(256.0)),
        ] {
            let super::Commands::Plan(args) = super::Cli::try_parse_from(
                ["cuteafd", "plan", "/model"].into_iter().chain(flags)).unwrap().command
                else { panic!("expected plan"); };
            assert_eq!(args.mapped_scale_preload_gib, expected);
        }
        for value in ["-1", "-0", "-0.0", "NaN", "inf", "-inf", "1e100", "invalid", ""] {
            assert!(super::Cli::try_parse_from(["cuteafd", "plan", "/model",
                "--mapped-scale-preload-gib", value]).is_err(), "{value}");
            assert!(super::Cli::try_parse_from([
                "cuteafd", "plan", "/model",
                &format!("--mapped-scale-preload-gib={value}"),
            ]).is_err(), "={value}");
        }
        let super::Commands::ServeNative(default_serve) = super::Cli::try_parse_from([
            "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
        ]).unwrap().command
            else { panic!("expected native serve"); };
        assert_eq!(default_serve.mapped_scale_preload_gib, ScalePreloadSetting::Auto);
        let super::Commands::ServeNative(args) = super::Cli::try_parse_from([
            "cuteafd", "serve-native", "--snapshot", "/model", "--native-lib", "/native.so",
            "--mapped-scale-preload-gib", "0"]).unwrap().command
            else { panic!("expected native serve"); };
        assert_eq!(args.mapped_scale_preload_gib, ScalePreloadSetting::Gib(0.0));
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
    fn the_plan_takes_the_servers_prefix_draft_option() {
        use clap::Parser;
        for value in ["auto", "on", "off"] {
            let super::Commands::Plan(plan) = super::Cli::try_parse_from(["cuteafd", "plan", "/model", "--prefix-draft", value])
                .unwrap().command else { panic!("expected plan"); };
            let super::Commands::ServeQwen4(serve) = super::Cli::try_parse_from(
                ["cuteafd", "serve-qwen4", "--snapshot", "/model", "--native-lib", "/native.so", "--prefix-draft", value])
                .unwrap().command else { panic!("expected Qwen4 serve"); };
            assert_eq!((plan.prefix_draft, plan.prefix_draft.to_string().as_str()), (serve.prefix.prefix_draft, value));
        }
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
    fn serve_host_cache_defaults_match_family_planning() {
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
            let expected = if *serve == "serve-nemochonk" { HostBudget::Bytes(0) } else { plan.host_cache_bytes };
            assert_eq!(default(serve), expected, "{family}: {serve} and plan resolve different host tiers");
        }
    }

    #[test]
    fn plan_and_every_serve_command_share_context_syntax() {
        use clap::Parser;
        let mut commands = vec![vec!["cuteafd", "plan", "/model"]];
        for family in ["serve-native", "serve-dsv4", "serve-glm", "serve-glmf", "serve-glm54", "serve-ling33", "serve-mimo",
            "serve-qwen4", "serve-qwen35", "serve-kimi", "serve-step5", "serve-muse", "serve-muse-glimmer"] {
            let mut command = vec!["cuteafd", family, "--snapshot", "/model", "--native-lib", "/native.so"];
            if !matches!(family, "serve-qwen35" | "serve-muse-glimmer") { command.extend(["--peers", "127.0.0.1:19441"]); }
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
        assert!(cuteafd_loader_plan::plan::layout::LayoutOptions::default().decode_graphs);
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
        assert_eq!(args.row_width, cuteafd_core::DS4_FLASH_HIDDEN_SIZE);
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

    #[test]
    fn muse_glimmer_golden_cli_parses_batch_kv_and_graph_flags() {
        use crate::families::muse_glimmer::golden::CompareRoute;
        let cli = Cli::try_parse_from([
            "cuteafd",
            "muse-glimmer-golden",
            "--snapshot",
            "/model",
            "--native-lib",
            "/native.so",
            "--split-device",
            "1",
            "--gqa-kv-cache",
            "i8:i4mr",
            "--swa-kv-cache",
            "fp8",
            "--decode-rows",
            "128",
            "--tokens",
            "/tokens.json",
            "--batch-widths",
            "4,17,64",
            "--route",
            "both",
            "--prefix-len",
            "2048",
            "--check-kv",
            "true",
            "--check-decode-graphs",
            "true",
            "--prefix-check-at",
            "2112",
            "--exl3-prefill",
            "int8",
            "--save-logits",
            "/out/logits",
        ])
        .unwrap();
        let Commands::MuseGlimmerGolden(args) = cli.command else {
            panic!("expected muse-glimmer-golden");
        };
        assert_eq!(args.devices(), vec![0, 1]);
        assert_eq!(args.resolved_decode_rows().unwrap(), 128);
        assert_eq!(args.batch_widths, vec![4, 17, 64]);
        assert_eq!(args.route, CompareRoute::Both);
        assert_eq!(args.prefix_len, 2048);
        assert_eq!(
            args.fitq_prefill,
            cuteafd_loader_placement::plan::fitq_prefill::Request::Int8
        );
        assert!(args.check_kv);
        assert!(args.check_decode_graphs);
        assert_eq!(args.prefix_check_at, Some(2112));
        assert_eq!(
            args.save_logits.as_deref(),
            Some(std::path::Path::new("/out/logits"))
        );
    }
}
