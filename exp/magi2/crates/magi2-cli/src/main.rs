mod commands;
mod companion_client;

use anyhow::Result;
use clap::{Parser, Subcommand};
use commands::{
    run_generate, run_plan, run_verify_checkpoint, GenerateCliArgs, PlanCliArgs,
};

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
    };
    println!("{output}");
    Ok(())
}
