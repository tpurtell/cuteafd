mod commands;
mod companion_client;
mod spark_worker;

use anyhow::Result;
use clap::{Parser, Subcommand};
use commands::{
    run_generate, run_plan, run_verify_checkpoint, GenerateCliArgs, PlanCliArgs,
};
use spark_worker::{run_spark_worker, SparkWorkerArgs};

#[derive(Parser, Debug)]
#[command(
    name = "cuteafd-magi2",
    about = "Experimental #1605 MAGI-2 482B NVFP4 AFD Audio-Video Engine CLI (isolated exp/magi2)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Compute exact other_bytes==0 per-device memory ledger, head map, wave schedule, and RoCE/P2P estimates.
    Plan {
        /// Optional path to `DAGroup-PKU/RBA-MAGI-2-NVFP4` directory (validates real headers when provided).
        #[arg(long)]
        model: Option<String>,
        /// Number of coordinator RTX PRO 6000 GPUs (1 or 2).
        #[arg(long, default_value_t = 2)]
        rtx: u8,
        /// Number of resident GB10 Spark workers (4, 6, 8, or custom feasible count).
        #[arg(long, default_value_t = 6)]
        sparks: u8,
        /// Local RTX MoE head count: `auto`, `0`, `4`, `6`, ...
        #[arg(long, default_value = "auto")]
        heads_rtx: String,
        /// Shard 1 distribution mode on 2x RTX: `sp2` (replicated) or `tp2`.
        #[arg(long, default_value = "sp2")]
        shard1_mode: String,
        /// Companion placement: `spark0` (Spark 0 Qwen3.5 + Spark 1 VAEs) or `rtx0-staged`.
        #[arg(long, default_value = "spark0")]
        companion: String,
        /// Target resolution preset: `540p` or `720p`.
        #[arg(long, default_value = "720p")]
        resolution: String,
        /// Target aspect ratio: `16:9`, `9:16`, `4:3`, `3:4`, `1:1`, `21:9`.
        #[arg(long, default_value = "16:9")]
        aspect: String,
        /// Target frame rate: `12.5` or `25`.
        #[arg(long, default_value_t = 25.0)]
        fps: f64,
        /// Clip duration in seconds.
        #[arg(long, default_value_t = 10.0)]
        seconds: f64,
        /// Prompt text token count.
        #[arg(long, default_value_t = 512)]
        text_tokens: u32,
        /// Additional R2V reference token count.
        #[arg(long, default_value_t = 0)]
        ref_tokens: u32,
        /// Aggregate MoE wave row cap B (default 8192).
        #[arg(long, default_value_t = 8192)]
        wave_cap: u32,
        /// Omit unused FP32 router slices on all-remote (H_rtx == 0) RTX ranks.
        #[arg(long, default_value_t = false)]
        omit_unused_rtx_routers: bool,
        /// Emit machine-readable JSON output.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Validate `config.json`, `quant_config.json`, `model.safetensors.index.json`, and all 37 safetensors headers.
    VerifyCheckpoint {
        /// Path to `DAGroup-PKU/RBA-MAGI-2-NVFP4` directory.
        #[arg(long)]
        model: String,
        /// Allow missing shards while a checkpoint download is still in progress.
        #[arg(long, default_value_t = false)]
        allow_partial: bool,
        /// Emit machine-readable JSON output.
        #[arg(long, default_value_t = false)]
        json: bool,
    },
    /// Generate audio-video clips (T2V / I2V / R2V / masked StreamEdit) driving `magi2-companion` + `magi2-dit`.
    Generate {
        #[arg(long)]
        prompt: String,
        /// Generation mode: `t2v`, `i2v`, `r2v`, or `edit`.
        #[arg(long, default_value = "t2v")]
        mode: String,
        #[arg(long, default_value = "out.mp4")]
        output: String,
        /// Companion IPC endpoint (`unix:///tmp/magi2-companion.sock` or `tcp://spark0:7799`).
        #[arg(long)]
        companion_endpoint: Option<String>,
        #[arg(long, default_value = "540p")]
        resolution: String,
        #[arg(long, default_value = "16:9")]
        aspect: String,
        #[arg(long, default_value_t = 12.5)]
        fps: f64,
        #[arg(long, default_value_t = 4.0)]
        seconds: f64,
        #[arg(long, default_value_t = 16)]
        steps: usize,
        #[arg(long, default_value_t = 42)]
        seed: u64,
        #[arg(long, default_value_t = 1)]
        sp_ranks: usize,
        #[arg(long)]
        first_frame: Option<String>,
        #[arg(long)]
        source_video: Option<String>,
        #[arg(long)]
        source_audio: Option<String>,
        #[arg(long)]
        video_noise_mask: Option<String>,
        #[arg(long)]
        audio_noise_mask: Option<String>,
        #[arg(long, default_value_t = 0)]
        edit_feather_px: u32,
        /// Run compact 40-layer end-to-end CPU smoke pipeline without requiring GPUs.
        #[arg(long, default_value_t = false)]
        mock_cpu_smoke: bool,
    },
    /// Run the async HTTP server (`/v1/videos`, `/v1/videos/{id}`, `/v1/videos/{id}/content`, `/v1/videos/edits`).
    Serve {
        /// Listen address (e.g. `127.0.0.1:8090`).
        #[arg(long, default_value = "127.0.0.1:8090")]
        bind: String,
        /// Optional path to `DAGroup-PKU/RBA-MAGI-2-NVFP4` directory (required for production mode).
        #[arg(long)]
        model: Option<String>,
        /// Companion M2CP IPC endpoint (`unix:///tmp/magi2-companion.sock` or `tcp://spark0:7799`).
        #[arg(long)]
        companion_endpoint: Option<String>,
        /// Directory for generated MP4s and request-scoped uploads.
        #[arg(long, default_value = "/tmp/magi2-serve-storage")]
        storage_dir: String,
        /// Bounded async job queue capacity.
        #[arg(long, default_value_t = 16)]
        max_queued_jobs: usize,
        /// Coordinator RTX count (`1` or `2`).
        #[arg(long, default_value_t = 2)]
        rtx: u8,
        /// Spark worker count (default `6`).
        #[arg(long, default_value_t = 6)]
        sparks: u8,
        /// Local RTX MoE head count (`4` for `4+12`, `0` for `0+16`).
        #[arg(long, default_value_t = 4)]
        heads_rtx: u8,
        /// Optional Spark-distributed attention Q head count (`0`, `16`, `32`, `48`).
        #[arg(long, default_value_t = 0)]
        spark_attn_heads: u8,
        /// Default attention transport/compute precision (`bf16`, `fp8_e4m3`, `nvfp4`).
        #[arg(long, default_value = "fp8_e4m3")]
        attention_precision: String,
        /// Optional path to `MAGI2_PROGRAMS.json` SM120a/SM121a NVFP4 MoE cubin directory.
        #[arg(long)]
        programs: Option<String>,
        /// Comma-separated `magi2-sparkd` worker addresses (e.g. `spark0:9100,...,spark5:9105`).
        #[arg(long)]
        spark_endpoints: Option<String>,
        /// Explicit opt-in mock CPU/fabric backend for dev/smoke testing (NEVER enabled silently!).
        #[arg(long, default_value_t = false)]
        mock_fabric_backend: bool,
    },
    /// Run a resident GB10 Spark worker (`magi2-sparkd`) serving `M2AF` MoE & `M2AT` attention requests.
    SparkWorker(SparkWorkerArgs),
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let output = match cli.command {
        Commands::Plan {
            model,
            rtx,
            sparks,
            heads_rtx,
            shard1_mode,
            companion,
            resolution,
            aspect,
            fps,
            seconds,
            text_tokens,
            ref_tokens,
            wave_cap,
            omit_unused_rtx_routers,
            json,
        } => run_plan(&PlanCliArgs {
            model_dir: model,
            rtx,
            sparks,
            heads_rtx,
            shard1_mode,
            companion,
            resolution,
            aspect,
            fps,
            seconds,
            text_tokens,
            ref_tokens,
            wave_cap,
            omit_unused_rtx_routers,
            json,
        })?,
        Commands::VerifyCheckpoint {
            model,
            allow_partial,
            json,
        } => run_verify_checkpoint(&model, allow_partial, json)?,
        Commands::Generate {
            prompt,
            mode,
            output,
            companion_endpoint,
            resolution,
            aspect,
            fps,
            seconds,
            steps,
            seed,
            sp_ranks,
            first_frame,
            source_video,
            source_audio,
            video_noise_mask,
            audio_noise_mask,
            edit_feather_px,
            mock_cpu_smoke,
        } => run_generate(&GenerateCliArgs {
            prompt,
            mode,
            output,
            companion_endpoint,
            resolution,
            aspect,
            fps,
            seconds,
            steps,
            seed,
            sp_ranks,
            first_frame,
            source_video,
            source_audio,
            video_noise_mask,
            audio_noise_mask,
            edit_feather_px,
            mock_cpu_smoke,
        })?,
        Commands::Serve {
            bind,
            model,
            companion_endpoint,
            storage_dir,
            max_queued_jobs,
            rtx,
            sparks,
            heads_rtx,
            spark_attn_heads,
            attention_precision,
            programs,
            spark_endpoints,
            mock_fabric_backend,
        } => {
            let addr: std::net::SocketAddr = bind.parse()?;
            let prec = magi2_core::AttentionPrecision::parse_str(&attention_precision)?;
            let topo = magi2_fabric::ClusterTopology {
                rtx_count: rtx,
                spark_count: sparks,
                heads_rtx,
                spark_attn_heads,
                attention_precision: prec,
                wave_cap: magi2_core::memory_ledger::DEFAULT_WAVE_CAP,
            };
            let backend: std::sync::Arc<dyn magi2_serve::ServeBackend> = if mock_fabric_backend {
                std::sync::Arc::new(magi2_serve::MockFabricServeBackend::new(
                    topo,
                    companion_endpoint,
                ))
            } else if let (Some(model_dir), Some(programs_dir)) = (&model, &programs) {
                let eps: Vec<String> = spark_endpoints
                    .as_deref()
                    .unwrap_or("")
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToOwned::to_owned)
                    .collect();
                let rtx_devices: Vec<i32> = (0..i32::from(rtx)).collect();
                std::sync::Arc::new(magi2_serve::ProductionMagi2Backend::with_cuda_backend(
                    std::path::PathBuf::from(model_dir),
                    std::path::PathBuf::from(programs_dir),
                    companion_endpoint,
                    rtx_devices,
                    eps,
                    topo,
                    120,
                ))
            } else {
                std::sync::Arc::new(magi2_serve::ProductionMagi2Backend::new(
                    model.map(std::path::PathBuf::from),
                    companion_endpoint,
                    false,
                    topo,
                ))
            };
            let cfg = magi2_serve::ServeConfig {
                storage_dir: std::path::PathBuf::from(storage_dir),
                max_queued_jobs,
                default_attention_precision: prec,
            };
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(magi2_serve::serve_tcp(addr, cfg, backend))?;
            return Ok(());
        }
        Commands::SparkWorker(args) => {
            run_spark_worker(&args)?;
            return Ok(());
        }
    };
    println!("{output}");
    Ok(())
}
