mod commands;
mod companion_client;
mod spark_worker;
mod verify_cluster;

use anyhow::Result;
use clap::{Parser, Subcommand};
use commands::{
    parse_aspect, parse_resolution, resolve_cluster_spec, run_cluster_dry_run_plan, run_generate,
    run_plan, run_verify_checkpoint, GenerateCliArgs, PlanCliArgs,
};
use spark_worker::{run_spark_worker, SparkWorkerArgs};
use verify_cluster::{run_verify_cluster, VerifyClusterArgs};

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
    /// Generate audio-video clips (T2V / I2V / R2V) driving `M2CP` companion + `CudaMagi2Backend` + 6× `magi2-sparkd`.
    Generate {
        #[arg(long)]
        prompt: String,
        /// Generation mode: `t2v`, `i2v`, `r2v`, or `edit`.
        #[arg(long, default_value = "t2v")]
        mode: String,
        #[arg(long, default_value = "out.mp4")]
        output: String,
        /// Optional declarative cluster spec JSON (e.g. `exp/magi2/configs/raptor_2rtx_6sparks.json`).
        #[arg(long)]
        cluster_spec: Option<String>,
        /// Path to `DAGroup-PKU/RBA-MAGI-2-NVFP4` directory.
        #[arg(long)]
        model: Option<String>,
        /// Path to `MAGI2_PROGRAMS.json` SM120a/SM121a NVFP4 MoE cubin export directory.
        #[arg(long)]
        programs: Option<String>,
        /// Comma-separated `magi2-sparkd` endpoints (`spark0:9100,...,spark5:9105`).
        #[arg(long)]
        spark_endpoints: Option<String>,
        /// `M2AF` fabric transport mode: `tcp`, `roce`, or `auto`.
        #[arg(long, default_value = "auto")]
        transport: String,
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
        #[arg(long, default_value_t = 1.0)]
        guidance_scale: f32,
        #[arg(long, default_value = "flow_euler")]
        schedule: String,
        /// Attention compute/transport precision (`bf16`, `fp8`, `fp8_e4m3`, `nvfp4`; default `bf16`).
        #[arg(long, default_value = "bf16")]
        attention_precision: String,
        /// Record per-stage CUDA-event step timings (`MAGI2_PROFILE_STEP=1`; zero overhead when off).
        #[arg(long, env = "MAGI2_PROFILE_STEP", default_value_t = false)]
        profile_step: bool,
        #[arg(long, default_value_t = 1)]
        chunks: usize,
        #[arg(long, default_value_t = 2)]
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
        /// Verify exact 2×RTX + 6×Spark `other_bytes == 0` admission & arenas without GPU execution.
        #[arg(long, default_value_t = false)]
        dry_run_plan: bool,
        /// Run compact 40-layer end-to-end CPU smoke pipeline without requiring GPUs.
        #[arg(long, default_value_t = false)]
        mock_cpu_smoke: bool,
    },
    /// Native masked `StreamEdit` video+audio editing (zero extra checkpoint!).
    Edit {
        #[arg(long)]
        prompt: String,
        #[arg(long, default_value = "edited.mp4")]
        output: String,
        #[arg(long)]
        cluster_spec: Option<String>,
        #[arg(long)]
        model: Option<String>,
        #[arg(long)]
        programs: Option<String>,
        #[arg(long)]
        spark_endpoints: Option<String>,
        #[arg(long, default_value = "auto")]
        transport: String,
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
        #[arg(long, default_value_t = 1.0)]
        guidance_scale: f32,
        #[arg(long, default_value = "flow_euler")]
        schedule: String,
        /// Attention compute/transport precision (`bf16`, `fp8`, `fp8_e4m3`, `nvfp4`; default `bf16`).
        #[arg(long, default_value = "bf16")]
        attention_precision: String,
        /// Record per-stage CUDA-event step timings (`MAGI2_PROFILE_STEP=1`; zero overhead when off).
        #[arg(long, env = "MAGI2_PROFILE_STEP", default_value_t = false)]
        profile_step: bool,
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
        /// Verify exact 2×RTX + 6×Spark `other_bytes == 0` admission without GPU execution.
        #[arg(long, default_value_t = false)]
        dry_run_plan: bool,
        /// Run compact 40-layer end-to-end CPU smoke StreamEdit without requiring GPUs.
        #[arg(long, default_value_t = false)]
        mock_cpu_smoke: bool,
    },
    /// Run the async HTTP server (`/v1/videos`, `/v1/videos/{id}`, `/v1/videos/{id}/content`, `/v1/videos/edits`).
    Serve {
        /// Listen address (e.g. `127.0.0.1:8090`).
        #[arg(long, default_value = "127.0.0.1:8090")]
        bind: String,
        /// Optional declarative cluster spec JSON (`raptor` 2×RTX + 6×Sparks).
        #[arg(long)]
        cluster_spec: Option<String>,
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
        /// Default attention transport/compute precision (`bf16`, `fp8`, `fp8_e4m3`, `nvfp4`; default `bf16`).
        #[arg(long, default_value = "bf16")]
        attention_precision: String,
        /// Record per-stage CUDA-event step timings (`MAGI2_PROFILE_STEP=1`; zero overhead when off).
        #[arg(long, env = "MAGI2_PROFILE_STEP", default_value_t = false)]
        profile_step: bool,
        /// `M2AF` fabric transport mode: `tcp`, `roce`, or `auto`.
        #[arg(long, default_value = "auto")]
        transport: String,
        /// Optional path to `MAGI2_PROGRAMS.json` SM120a/SM121a NVFP4 MoE cubin directory.
        #[arg(long)]
        programs: Option<String>,
        /// Comma-separated `magi2-sparkd` worker addresses (e.g. `spark0:9100,...,spark5:9105`).
        #[arg(long)]
        spark_endpoints: Option<String>,
        /// Verify exact 2×RTX + 6×Spark `other_bytes == 0` admission & exit without binding HTTP.
        #[arg(long, default_value_t = false)]
        dry_run_plan: bool,
        /// Explicit opt-in mock CPU/fabric backend for dev/smoke testing (NEVER enabled silently!).
        #[arg(long, default_value_t = false)]
        mock_fabric_backend: bool,
    },
    /// Run a resident GB10 Spark worker (`magi2-sparkd`) serving `M2AF` MoE & `M2AT` attention requests.
    SparkWorker(SparkWorkerArgs),
    /// End-to-end cluster verification (offline 37-shard + 6-worker loopback M2AF + M2CP, or `--live-gpu`).
    VerifyCluster(VerifyClusterArgs),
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
            cluster_spec,
            model,
            programs,
            spark_endpoints,
            transport,
            companion_endpoint,
            resolution,
            aspect,
            fps,
            seconds,
            steps,
            seed,
            guidance_scale,
            schedule,
            attention_precision,
            profile_step,
            chunks,
            sp_ranks,
            first_frame,
            source_video,
            source_audio,
            video_noise_mask,
            audio_noise_mask,
            edit_feather_px,
            dry_run_plan,
            mock_cpu_smoke,
        } => run_generate(&GenerateCliArgs {
            prompt,
            mode,
            output,
            model,
            programs,
            cluster_spec,
            spark_endpoints,
            transport,
            companion_endpoint,
            resolution,
            aspect,
            fps,
            seconds,
            steps,
            seed,
            guidance_scale,
            schedule,
            attention_precision,
            profile_step,
            chunks,
            sp_ranks,
            first_frame,
            source_video,
            source_audio,
            video_noise_mask,
            audio_noise_mask,
            edit_feather_px,
            edit_region: None,
            dry_run_plan,
            mock_cpu_smoke,
        })?,
        Commands::Edit {
            prompt,
            output,
            cluster_spec,
            model,
            programs,
            spark_endpoints,
            transport,
            companion_endpoint,
            resolution,
            aspect,
            fps,
            seconds,
            steps,
            seed,
            guidance_scale,
            schedule,
            attention_precision,
            profile_step,
            source_video,
            source_audio,
            video_noise_mask,
            audio_noise_mask,
            edit_feather_px,
            dry_run_plan,
            mock_cpu_smoke,
        } => run_generate(&GenerateCliArgs {
            prompt,
            mode: "edit".into(),
            output,
            model,
            programs,
            cluster_spec,
            spark_endpoints,
            transport,
            companion_endpoint,
            resolution,
            aspect,
            fps,
            seconds,
            steps,
            seed,
            guidance_scale,
            schedule,
            attention_precision,
            profile_step,
            chunks: 1,
            sp_ranks: 2,
            first_frame: None,
            source_video,
            source_audio,
            video_noise_mask,
            audio_noise_mask,
            edit_feather_px,
            edit_region: None,
            dry_run_plan,
            mock_cpu_smoke,
        })?,
        Commands::Serve {
            bind,
            cluster_spec,
            model,
            companion_endpoint,
            storage_dir,
            max_queued_jobs,
            rtx,
            sparks,
            heads_rtx,
            spark_attn_heads,
            attention_precision,
            profile_step,
            transport,
            programs,
            spark_endpoints,
            dry_run_plan,
            mock_fabric_backend,
        } => {
            let spec = resolve_cluster_spec(
                cluster_spec.as_deref(),
                model.as_deref(),
                programs.as_deref(),
                companion_endpoint.as_deref(),
                spark_endpoints.as_deref(),
                Some(&transport),
                Some(&attention_precision),
                if cluster_spec.is_some() { None } else { Some(rtx) },
                if cluster_spec.is_some() { None } else { Some(sparks) },
                if cluster_spec.is_some() { None } else { Some(heads_rtx) },
                if cluster_spec.is_some() { None } else { Some(spark_attn_heads) },
            )?;
            if dry_run_plan {
                let workload = magi2_core::memory_ledger::WorkloadSpec {
                    resolution: parse_resolution("720p")?,
                    aspect_ratio: parse_aspect("16:9")?,
                    fps: 25.0,
                    seconds: 10.0,
                    text_tokens: 512,
                    ref_tokens: 0,
                    steps: 16,
                };
                println!("{}", run_cluster_dry_run_plan(&spec, workload)?);
                return Ok(());
            }
            let addr: std::net::SocketAddr = bind.parse()?;
            let topo = spec.to_topology();
            let backend: std::sync::Arc<dyn magi2_serve::ServeBackend> = if mock_fabric_backend {
                std::sync::Arc::new(magi2_serve::MockFabricServeBackend::new(
                    topo,
                    spec.companion_endpoint.clone(),
                ))
            } else {
                std::sync::Arc::new(
                    magi2_serve::ProductionMagi2Backend::from_cluster_spec(&spec)
                        .with_profile_step(profile_step),
                )
            };
            let cfg = magi2_serve::ServeConfig {
                storage_dir: std::path::PathBuf::from(storage_dir),
                max_queued_jobs,
                default_attention_precision: spec.attention_precision,
            };
            let rt = tokio::runtime::Runtime::new()?;
            rt.block_on(magi2_serve::serve_tcp(addr, cfg, backend))?;
            return Ok(());
        }
        Commands::SparkWorker(args) => {
            run_spark_worker(&args)?;
            return Ok(());
        }
        Commands::VerifyCluster(args) => run_verify_cluster(&args)?,
    };
    println!("{output}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use magi2_core::quant_attn::AttentionPrecision;

    #[test]
    fn cli_defaults_keep_bf16_attention_and_parse_fp8_and_profile_step() {
        let cli_def = Cli::try_parse_from(["cuteafd-magi2", "generate", "--prompt", "hi"]).unwrap();
        match cli_def.command {
            Commands::Generate {
                attention_precision,
                profile_step,
                ..
            } => {
                assert_eq!(attention_precision, "bf16");
                assert_eq!(
                    AttentionPrecision::parse_str(&attention_precision).unwrap(),
                    AttentionPrecision::Bf16
                );
                assert!(!profile_step);
            }
            _ => panic!("expected Generate"),
        }

        let cli_fp8 = Cli::try_parse_from([
            "cuteafd-magi2",
            "generate",
            "--prompt",
            "hi",
            "--attention-precision",
            "fp8",
            "--profile-step",
        ])
        .unwrap();
        match cli_fp8.command {
            Commands::Generate {
                attention_precision,
                profile_step,
                ..
            } => {
                assert_eq!(
                    AttentionPrecision::parse_str(&attention_precision).unwrap(),
                    AttentionPrecision::Fp8E4m3
                );
                assert!(profile_step);
            }
            _ => panic!("expected Generate"),
        }

        let cli_srv = Cli::try_parse_from(["cuteafd-magi2", "serve"]).unwrap();
        match cli_srv.command {
            Commands::Serve {
                attention_precision,
                profile_step,
                ..
            } => {
                assert_eq!(attention_precision, "bf16");
                assert!(!profile_step);
            }
            _ => panic!("expected Serve"),
        }
    }
}
