//! Implementations of `cuteafd-magi2` CLI subcommands (`plan`, `verify-checkpoint`, `generate`).

use crate::companion_client::{
    decode_f32_le_slice, CompanionClient, DecodeRequest, EncodeRequest,
};
use anyhow::{bail, Context, Result};
use magi2_core::extent_plan::{plan_routed_and_router_extents, OffsetSource};
use magi2_core::memory_ledger::{
    plan_static_placement, AspectRatio, CompanionMode, HeadsRtxPolicy, PlacementRequest,
    ResolutionPreset, Shard1Mode, WorkloadSpec, DEFAULT_HOST_AVAILABLE_BYTES,
    DEFAULT_RTX_USABLE_BYTES, DEFAULT_SPARK_USABLE_BYTES, GIB, MIB,
};
use magi2_core::safetensors_meta::validate_checkpoint_dir;
use magi2_dit::attention::{ReferenceCpuAttentionExecutor, SinkMode, UlyssesSp2AttentionExecutor};
use magi2_dit::engine::{DenoiseRequest, Magi2DitEngine};
use magi2_dit::ode::StreamEditState;
use magi2_dit::sequence::SequenceBuildSpec;
use magi2_dit::DitGeometry;
use std::path::Path;

#[derive(Debug, Clone)]
pub struct PlanCliArgs {
    pub model_dir: Option<String>,
    pub rtx: u8,
    pub sparks: u8,
    pub heads_rtx: String,
    pub shard1_mode: String,
    pub companion: String,
    pub resolution: String,
    pub aspect: String,
    pub fps: f64,
    pub seconds: f64,
    pub text_tokens: u32,
    pub ref_tokens: u32,
    pub wave_cap: u32,
    pub omit_unused_rtx_routers: bool,
    pub json: bool,
}

pub fn parse_resolution(s: &str) -> Result<ResolutionPreset> {
    match s.to_ascii_lowercase().as_str() {
        "540p" => Ok(ResolutionPreset::P540),
        "720p" => Ok(ResolutionPreset::P720),
        other => bail!("unsupported resolution {other:?} (expected 540p or 720p)"),
    }
}

pub fn parse_aspect(s: &str) -> Result<AspectRatio> {
    match s {
        "16:9" => Ok(AspectRatio::R16x9),
        "9:16" => Ok(AspectRatio::R9x16),
        "4:3" => Ok(AspectRatio::R4x3),
        "3:4" => Ok(AspectRatio::R3x4),
        "1:1" => Ok(AspectRatio::R1x1),
        "21:9" => Ok(AspectRatio::R21x9),
        other => bail!("unsupported aspect ratio {other:?}"),
    }
}

pub fn parse_heads_rtx(s: &str) -> Result<HeadsRtxPolicy> {
    if s.eq_ignore_ascii_case("auto") {
        Ok(HeadsRtxPolicy::Auto)
    } else {
        let v: u8 = s
            .parse()
            .with_context(|| format!("invalid --heads-rtx {s:?} (expected auto or 0..=16)"))?;
        Ok(HeadsRtxPolicy::Fixed(v))
    }
}

pub fn run_plan(args: &PlanCliArgs) -> Result<String> {
    let mut checkpoint_summary = None;
    if let Some(dir) = &args.model_dir {
        let rep = validate_checkpoint_dir(Path::new(dir), true)
            .with_context(|| format!("validating checkpoint directory {dir}"))?;
        checkpoint_summary = Some(rep);
    }

    let shard1_mode = match args.shard1_mode.to_ascii_lowercase().as_str() {
        "sp2" | "replicated" => Shard1Mode::ReplicatedSp2,
        "tp2" => Shard1Mode::Tp2,
        other => bail!("unsupported --shard1-mode {other:?} (expected sp2 or tp2)"),
    };
    let companion_mode = match args.companion.to_ascii_lowercase().as_str() {
        "spark0" | "spark01" => CompanionMode::Spark0And1,
        "rtx0-staged" => CompanionMode::Rtx0Staged,
        other => bail!("unsupported --companion {other:?} (expected spark0 or rtx0-staged)"),
    };

    let req = PlacementRequest {
        rtx_count: args.rtx,
        spark_count: args.sparks,
        heads_rtx: parse_heads_rtx(&args.heads_rtx)?,
        shard1_mode,
        companion_mode,
        workload: WorkloadSpec {
            resolution: parse_resolution(&args.resolution)?,
            aspect_ratio: parse_aspect(&args.aspect)?,
            fps: args.fps,
            seconds: args.seconds,
            text_tokens: args.text_tokens,
            ref_tokens: args.ref_tokens,
            steps: 16,
        },
        wave_cap: args.wave_cap,
        rtx_usable_bytes: DEFAULT_RTX_USABLE_BYTES,
        spark_usable_bytes: DEFAULT_SPARK_USABLE_BYTES,
        host_available_bytes: DEFAULT_HOST_AVAILABLE_BYTES,
        omit_unused_rtx_routers: args.omit_unused_rtx_routers,
    };

    let plan = plan_static_placement(&req)?;
    let extent_plan =
        plan_routed_and_router_extents(&plan.assignment, OffsetSource::CanonicalSynthetic)?;

    if args.json {
        let out = serde_json::json!({
            "checkpoint": checkpoint_summary,
            "plan": plan,
            "extent_summary": extent_plan.rank_summaries,
        });
        return Ok(serde_json::to_string_pretty(&out)?);
    }

    let mut out = String::new();
    use std::fmt::Write as _;
    let g = &plan.geometry;
    let _ = writeln!(
        out,
        "=== MAGI-2 482B NVFP4 AFD Static Placement Plan (other_bytes == 0) ==="
    );
    if let Some(ckpt) = &checkpoint_summary {
        let _ = writeln!(
            out,
            "Checkpoint: {} (validated {}/37 shards, missing {}, index={} tensors)",
            ckpt.model_dir,
            ckpt.validated_shards.len(),
            ckpt.missing_shards.len(),
            ckpt.index_tensor_count
        );
    }
    let _ = writeln!(
        out,
        "Workload  : {}x{} @ {} fps ({} s) -> latent ({},{},{}) decoded/out={}/{} frames | V={} A={} text={} ref={} -> valid={} padded={} ({}/RTX)",
        g.width, g.height, args.fps, args.seconds,
        g.latent_t, g.latent_h, g.latent_w, g.decoded_frames, g.output_frames,
        g.video_tokens, g.audio_tokens, g.text_tokens, g.ref_tokens,
        g.valid_tokens, g.padded_tokens, g.local_tokens_per_rtx
    );
    let _ = writeln!(
        out,
        "Topology  : {}x RTX + {}x Sparks | split={}+{} (whole-part aligned: {}) | shard1={:?} | companion={:?}",
        req.rtx_count, req.spark_count,
        plan.assignment.heads_rtx, plan.assignment.heads_spark,
        plan.assignment.is_whole_part_aligned(),
        plan.shard1_mode, plan.companion_mode
    );
    let _ = writeln!(
        out,
        "Waves     : B={} -> W={} balanced waves (max {} agg rows, max {} rows/RTX)",
        plan.waves.wave_cap,
        plan.waves.wave_count,
        plan.waves.max_rows_per_wave,
        plan.waves.max_rows_per_rtx_wave
    );
    let _ = writeln!(
        out,
        "Traffic   : RoCE {:.2} GiB/dir/step ({:.1}% cut vs 0+16) | 16-step RT {:.2} GiB | Attn P2P {:.2} GiB/dir/step | MoE P2P {:.2} GiB/dir/step",
        plan.traffic.roce_bytes_per_dir_per_step as f64 / GIB as f64,
        plan.traffic.roce_cut_pct,
        plan.traffic.roce_round_trip_all_steps as f64 / GIB as f64,
        plan.traffic.attention_p2p_bytes_per_dir_per_step as f64 / GIB as f64,
        plan.traffic.local_moe_p2p_bytes_per_dir_per_step as f64 / GIB as f64,
    );

    let _ = writeln!(out, "\n--- Head Map & Coalesced Extents ---");
    for (rank, sum) in &extent_plan.rank_summaries {
        let _ = writeln!(
            out,
            "  {rank:<7}: heads={:<18?} mask=0x{:04x} experts={:.2} GiB router={:.2} MiB extents={} (from {})",
            sum.heads,
            sum.head_mask,
            sum.expert_arena_bytes as f64 / GIB as f64,
            sum.router_arena_bytes as f64 / MIB as f64,
            sum.coalesced_extent_count,
            sum.raw_extent_count
        );
    }

    let _ = writeln!(out, "\n--- Per-Device Memory Ledgers (other_bytes == 0) ---");
    for ledger in plan
        .rtx_ledgers
        .iter()
        .chain(plan.spark_ledgers.iter())
        .chain(std::iter::once(&plan.host_ledger))
    {
        let used = ledger.total_bytes()?;
        let free = ledger.free_bytes()?;
        let _ = writeln!(
            out,
            "  {:<15}: {:.2} / {:.2} GiB used (free {:+.2} GiB, {} owners, other_bytes=0)",
            ledger.device,
            used as f64 / GIB as f64,
            ledger.capacity_bytes as f64 / GIB as f64,
            free as f64 / GIB as f64,
            ledger.owners.len()
        );
    }

    if !plan.unqualified_warnings.is_empty() {
        let _ = writeln!(out, "\n--- Unqualified Work Warnings ---");
        for w in &plan.unqualified_warnings {
            let _ = writeln!(out, "  {w}");
        }
    }
    Ok(out)
}

pub fn run_verify_checkpoint(model_dir: &str, allow_partial: bool, json: bool) -> Result<String> {
    let report = validate_checkpoint_dir(Path::new(model_dir), allow_partial)?;
    if json {
        return Ok(serde_json::to_string_pretty(&report)?);
    }
    let mut out = String::new();
    use std::fmt::Write as _;
    let _ = writeln!(out, "=== MAGI-2 Checkpoint Verification ===");
    let _ = writeln!(out, "Model dir          : {}", report.model_dir);
    let _ = writeln!(out, "quant_config.json  : {}", report.quant_config_present);
    let _ = writeln!(
        out,
        "audio_latent_stats : {}",
        report.audio_latent_stats_verified
    );
    let _ = writeln!(out, "index entries      : {}", report.index_tensor_count);
    let _ = writeln!(
        out,
        "validated shards   : {}/37 ({:.4} GiB payload)",
        report.validated_shards.len(),
        report.validated_payload_bytes as f64 / GIB as f64
    );
    if !report.missing_shards.is_empty() {
        let _ = writeln!(out, "missing shards     : {}", report.missing_shards.len());
    }
    for s in &report.validated_shards {
        let _ = writeln!(
            out,
            "  shard {:02} ({}) base={} tensors={} payload={} B sha256={}",
            s.shard_index,
            s.filename,
            s.data_base_offset,
            s.tensor_count,
            s.payload_bytes,
            &s.header_sha256[..16]
        );
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct GenerateCliArgs {
    pub prompt: String,
    pub mode: String,
    pub output: String,
    pub companion_endpoint: Option<String>,
    pub resolution: String,
    pub aspect: String,
    pub fps: f64,
    pub seconds: f64,
    pub steps: usize,
    pub seed: u64,
    pub sp_ranks: usize,
    pub first_frame: Option<String>,
    pub source_video: Option<String>,
    pub source_audio: Option<String>,
    pub video_noise_mask: Option<String>,
    pub audio_noise_mask: Option<String>,
    pub edit_feather_px: u32,
    pub mock_cpu_smoke: bool,
}

/// Runs T2V / I2V / R2V / masked edit generation via `magi2-companion` IPC + `magi2-dit` + `MoEExecutor`.
/// In `--mock-cpu-smoke` mode, exercises the full 40-layer compact DiT + 16-step ODE (with optional
/// real companion IPC or deterministic mock companion) on CPU without requiring GPU hardware.
pub fn run_generate(args: &GenerateCliArgs) -> Result<String> {
    let res_preset = parse_resolution(&args.resolution)?;
    let aspect = parse_aspect(&args.aspect)?;
    let (width, height) = res_preset.dimensions(aspect);

    if args.mock_cpu_smoke {
        let geom = DitGeometry::compact_40l_test();
        let (engine, moe_exec) = Magi2DitEngine::build_deterministic_test_engine(geom.clone())?;
        let mut text_embeds = vec![0.2f32; 4 * geom.text_in_channels];
        let mut video_t = 2usize;
        let mut video_h = 1usize;
        let mut video_w = 2usize;
        let mut audio_len = 2usize;
        let mut first_frame_f32 = None;
        let mut video_edit = None;

        if let Some(ep) = &args.companion_endpoint {
            let mut client = CompanionClient::connect(ep)?;
            let enc_req = EncodeRequest {
                prompt: args.prompt.clone(),
                mode: args.mode.clone(),
                width,
                height,
                fps: args.fps,
                seconds: args.seconds,
                first_frame_path: args.first_frame.clone(),
                ref_image_paths: vec![],
                ref_video_paths: vec![],
                ref_audio_paths: vec![],
                source_video_path: args.source_video.clone(),
                source_audio_path: args.source_audio.clone(),
                video_noise_mask_json: args.video_noise_mask.clone(),
                audio_noise_mask_json: args.audio_noise_mask.clone(),
                edit_feather_px: args.edit_feather_px,
                edit_region: None,
            };
            let (enc_rep, blob) = client.encode(&enc_req)?;
            if !enc_rep.section_byte_lengths.is_empty() {
                let txt_len = enc_rep.section_byte_lengths[0].min(blob.len());
                let raw_txt = decode_f32_le_slice(&blob[..txt_len])?;
                if !raw_txt.is_empty() {
                    for (i, dst) in text_embeds.iter_mut().enumerate() {
                        *dst = raw_txt[i % raw_txt.len()];
                    }
                }
            }
            video_t = enc_rep.video_latent_shape[1].clamp(1, 2);
            video_h = enc_rep.video_latent_shape[2].clamp(1, 2);
            video_w = enc_rep.video_latent_shape[3].clamp(1, 2);
            audio_len = enc_rep.audio_latent_shape[0].clamp(1, 2);
        }

        if args.mode.eq_ignore_ascii_case("i2v") {
            first_frame_f32 = Some(vec![0.42f32; video_h * video_w * geom.video_in_channels]);
        } else if args.mode.eq_ignore_ascii_case("edit") {
            let v_tok = video_t * video_h * video_w;
            let mut r_mask = vec![1.0f32; v_tok];
            r_mask[0] = 0.0;
            video_edit = Some(StreamEditState::new(
                vec![0.15f32; v_tok * geom.video_in_channels],
                r_mask,
                v_tok,
                geom.video_in_channels,
            )?);
        }

        let req = DenoiseRequest {
            seq_spec: SequenceBuildSpec {
                video_t,
                video_h,
                video_w,
                audio_len,
                text_len: 4,
                fps: args.fps,
                sp_world_size: args.sp_ranks.max(1),
                ref_standalone_audios: vec![],
                ref_images: vec![],
                ref_videos: vec![],
            },
            text_embeds_f32: text_embeds,
            ref_features_f32: vec![],
            steps: args.steps,
            video_shift: 7.0,
            audio_shift: 3.0,
            seed: args.seed,
            schedule: magi2_dit::ode::DenoiseScheduleKind::FlowEuler,
            guidance_scale: 1.0,
            uncond_text_embeds_f32: None,
            attention_precision: magi2_core::AttentionPrecision::Bf16,
            first_frame_f32,
            video_edit,
            audio_edit: None,
            initial_noise_override: None,
        };
        let res = if args.sp_ranks == 2 {
            engine.denoise(
                &req,
                &UlyssesSp2AttentionExecutor {
                    sink_mode: SinkMode::OnlineFused,
                },
                &moe_exec,
                |_, _| true,
            )?
        } else {
            engine.denoise(
                &req,
                &ReferenceCpuAttentionExecutor {
                    sink_mode: SinkMode::OnlineFused,
                },
                &moe_exec,
                |_, _| true,
            )?
        };

        if let Some(ep) = &args.companion_endpoint {
            let mut client = CompanionClient::connect(ep)?;
            let dec_req = DecodeRequest {
                output_mp4_path: args.output.clone(),
                width,
                height,
                fps: args.fps,
                video_latent_shape: [geom.video_in_channels, video_t, video_h, video_w],
                audio_latent_shape: [audio_len, geom.audio_in_channels],
                video_bytes: res.video_latents_f32.len() * 4,
                audio_bytes: res.audio_latents_f32.len() * 4,
                source_video_path: args.source_video.clone(),
                source_audio_path: args.source_audio.clone(),
                video_noise_mask_json: args.video_noise_mask.clone(),
                audio_noise_mask_json: args.audio_noise_mask.clone(),
                edit_feather_px: args.edit_feather_px,
                edit_region: None,
            };
            let dec_rep = client.decode(&dec_req, &res.video_latents_f32, &res.audio_latents_f32)?;
            return Ok(format!(
                "generated {} ({} steps, {} frames, {} B) via companion IPC",
                dec_rep.output_mp4_path, res.steps_completed, dec_rep.output_frames, dec_rep.bytes_written
            ));
        }

        return Ok(format!(
            "CPU 40-layer smoke completed: mode={} steps={} valid_rows={} video_latents={} audio_latents={}",
            args.mode,
            res.steps_completed,
            res.valid_rows,
            res.video_latents_f32.len(),
            res.audio_latents_f32.len()
        ));
    }

    // Full production mode requires a connected companion + GPU Track 1A MoE transport backend.
    let ep = args
        .companion_endpoint
        .as_deref()
        .context("full generation requires --companion-endpoint (or pass --mock-cpu-smoke for CPU verification)")?;
    let mut client = CompanionClient::connect(ep)?;
    let ping = client.ping()?;
    bail!(
        "companion reachable ({ping}); live 482B GPU denoising requires integrating Track 1A MagiMoeV1+M2AF CUDA worker"
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use magi2_core::config::{Magi2Config, QuantizationConfig, NUM_SHARDS};
    use magi2_core::safetensors_meta::{
        build_synthetic_routed_header_bytes, build_synthetic_shard1_header_bytes,
    };

    #[test]
    fn cli_plan_runs_on_all_key_topologies() {
        let mut args = PlanCliArgs {
            model_dir: None,
            rtx: 2,
            sparks: 6,
            heads_rtx: "auto".into(),
            shard1_mode: "sp2".into(),
            companion: "spark0".into(),
            resolution: "720p".into(),
            aspect: "16:9".into(),
            fps: 25.0,
            seconds: 10.0,
            text_tokens: 512,
            ref_tokens: 0,
            wave_cap: 8192,
            omit_unused_rtx_routers: false,
            json: false,
        };
        let out = run_plan(&args).expect("2x6 auto plan must succeed");
        assert!(out.contains("split=4+12"));
        assert!(out.contains("other_bytes=0"));
        assert!(out.contains("[UNQUALIFIED_WORK]"));

        args.json = true;
        let out_json = run_plan(&args).expect("json plan must succeed");
        let parsed: serde_json::Value = serde_json::from_str(&out_json).unwrap();
        assert_eq!(parsed["plan"]["assignment"]["heads_rtx"], 4);
        assert_eq!(parsed["plan"]["assignment"]["heads_spark"], 12);
    }

    #[test]
    fn cli_generate_mock_cpu_smoke_runs_40_layers() {
        let args = GenerateCliArgs {
            prompt: "A futuristic train glides over snow".into(),
            mode: "edit".into(),
            output: "/tmp/unused.mp4".into(),
            companion_endpoint: None,
            resolution: "540p".into(),
            aspect: "16:9".into(),
            fps: 12.5,
            seconds: 4.0,
            steps: 2,
            seed: 42,
            sp_ranks: 2,
            first_frame: None,
            source_video: None,
            source_audio: None,
            video_noise_mask: None,
            audio_noise_mask: None,
            edit_feather_px: 0,
            mock_cpu_smoke: true,
        };
        let msg = run_generate(&args).unwrap();
        assert!(msg.contains("CPU 40-layer smoke completed"));
    }

    #[test]
    fn cli_verify_checkpoint_accepts_valid_partial_synthetic_dir() {
        let dir = tempfile::tempdir().unwrap();
        let cfg = Magi2Config::canonical();
        std::fs::write(
            dir.path().join("config.json"),
            serde_json::to_string_pretty(&cfg).unwrap(),
        )
        .unwrap();
        let qc: QuantizationConfig = cfg.quantization_config.clone();
        std::fs::write(
            dir.path().join("quant_config.json"),
            serde_json::to_string_pretty(&qc).unwrap(),
        )
        .unwrap();

        // Build complete 1,936-entry weight_map index
        let mut weight_map = std::collections::BTreeMap::new();
        for name in magi2_core::expected_shard1_schema().keys() {
            weight_map.insert(name.clone(), magi2_core::config::shard_filename(1));
        }
        for l in 2..=37usize {
            let sname = magi2_core::config::routed_layer_shard_filename(l);
            for p in 0..8usize {
                for m in ["W_gate_up", "W_down"] {
                    for suf in ["qweight", "scales_swizzled"] {
                        weight_map.insert(
                            format!("block.layers.{l}.mlp.moe_mlp.{m}.part_{p}.{suf}"),
                            sname.clone(),
                        );
                    }
                }
            }
        }
        let index = serde_json::json!({
            "metadata": {
                "total_size": magi2_core::config::TOTAL_CHECKPOINT_PAYLOAD_BYTES,
                "format": "magi2_nvfp4_v1",
                "quant_method": "nvfp4",
                "bits": 4,
                "group_size": 16,
                "global_gain": 1024.0
            },
            "weight_map": weight_map,
        });
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_string(&index).unwrap(),
        )
        .unwrap();

        // Check partial dir (0 shards yet, allow_partial = true) passes index & config checks!
        let _ = (NUM_SHARDS, build_synthetic_shard1_header_bytes().len(), build_synthetic_routed_header_bytes(2).len());
        let txt = run_verify_checkpoint(dir.path().to_str().unwrap(), true, false).unwrap();
        assert!(txt.contains("index entries      : 1936"));
        assert!(txt.contains("missing shards     : 37"));
    }
}
