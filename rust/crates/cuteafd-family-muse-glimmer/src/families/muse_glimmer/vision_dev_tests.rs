use super::*;
use crate::shared::vision::TowerSpec;
use cuteafd_loader_placement::plan::checkpoint::CoreView;

#[test]
#[ignore = "dev-tier: requires the official Muse-Glimmer snapshot in GLIMMER_SNAPSHOT"]
fn checkpoint_tower_and_markers() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var("GLIMMER_SNAPSHOT")?);
    let view = CheckpointView::select(&path, CoreView::Original)?;
    let binding = Binding::from_view(&view, 202048)?;
    let spec = TowerSpec::from_view(&view, 4096)?;
    assert_eq!(spec.processor_from_snapshot(&path)?.max_image_tokens, 4096);
    assert_eq!(spec.native.geometry_reserved, 1);
    assert_eq!(spec.native.output_width, WIDTH as u32);
    assert_eq!(spec.native.weight_bytes, 3_843_691_616);
    assert_eq!(spec.native.blocks.len(), 50);
    assert_eq!(
        spec.native.blocks.iter().filter(|b| b.window == 0).count(),
        13
    );
    assert_eq!(spec.native.norm_eps, 1e-5);
    assert_eq!(spec.native.inv_freq + 24 * 4, spec.native.weight_bytes);
    assert_eq!(binding.image_markers.placeholder, 200092);
    assert_eq!(binding.video, 200091);
    Ok(())
}

// Replay the exact eight RGB24 frames used by qualify-glimmer-video.py --rgb.
// Lossless packaging keeps this check independent of MPEG encoder versions.
#[tokio::test]
#[ignore = "dev-tier: requires GLIMMER_SNAPSHOT, GLIMMER_VIDEO_RGB and FFmpeg"]
async fn video_url_to_encoder_jobs() -> Result<()> {
    use axum::{body::Body, http::Request};
    use base64::{engine::general_purpose::STANDARD, Engine};
    use cuteafd_api::openai::{
        self,
        chat::muse::MuseEncoding,
        media::{ImageUrlFetch, MediaPreparer},
        ConsoleHub, ModelEncoding, ModelProfile,
    };
    use cuteafd_loader_io::media::EncoderId;
    use sha2::{Digest, Sha256};
    use std::{process::Command, sync::Arc, time::Duration};
    use tower::ServiceExt;

    let path = std::path::PathBuf::from(std::env::var("GLIMMER_SNAPSHOT")?);
    let view = CheckpointView::select(&path, CoreView::Original)?;
    let binding = Binding::from_view(&view, 202048)?;
    let config = TowerSpec::from_view(&view, 4096)?.processor_from_snapshot(&path)?;
    let preparer = MediaPreparer::new(config, EncoderId([1; 32]), ImageUrlFetch::Off, 1)?;
    let profile = ModelProfile::new(
        "glimmer",
        ModelEncoding::Muse(Arc::new(MuseEncoding::from_snapshot(&path)?)),
    )
    .with_tokenizer(&path)?
    .with_loaded_vision(Arc::new(preparer))
    .with_glimmer_video(&path)?;
    let (tx, mut rx) = tokio::sync::mpsc::channel(1);
    let router = openai::router_for_model(
        tx,
        Default::default(),
        Default::default(),
        Duration::from_secs(10),
        ConsoleHub::disabled(),
        profile,
    );

    let source = std::env::var("GLIMMER_VIDEO_RGB")?;
    let rgb = std::fs::read(&source)?;
    assert_eq!(
        format!("{:x}", Sha256::digest(&rgb)),
        "da4129622483cc9b9ab688aee26db385e500a53e19e1f271c1c3c195f5dc1eaf"
    );
    let clip = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "112x84",
            "-framerate",
            "4",
            "-i",
        ])
        .arg(source)
        .args([
            "-c:v", "ffv1", "-pix_fmt", "bgr0", "-f", "matroska", "pipe:1",
        ])
        .output()?;
    ensure!(
        clip.status.success(),
        "{}",
        String::from_utf8_lossy(&clip.stderr)
    );
    let url = format!(
        "data:video/matroska;base64,{}",
        STANDARD.encode(clip.stdout)
    );
    let body = serde_json::json!({"model":"glimmer","messages":[{"role":"user","content":[
        {"type":"video_url","video_url":{"url":url}},{"type":"text","text":"Describe the motion."}
    ]}]});
    let request = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))?;
    let job = tokio::select! {
        job = rx.recv() => job.context("worker queue closed")?,
        response = router.oneshot(request) => {
            let bytes = axum::body::to_bytes(response?.into_body(), 4096).await?;
            anyhow::bail!("request failed before submission: {}", String::from_utf8_lossy(&bytes))
        }
    };
    assert!(job.prompt.contains(
        "<|vid_start|>Time: 0.0s<|video|><|vid_frame_separator|>Time: 1.0s<|video|><|vid_end|>"
    ));
    let ids = cuteafd_loader_io::encode_tokenizer_prompt(&path, &job.prompt, &job.literal_spans)?;
    let (_, media, jobs) = binding.prepare(job, ids, 202048, WIDTH, 8192)?;
    assert_eq!(jobs.len(), 2);
    assert_eq!(media.spans().len(), 2);
    // Official processor at Transformers 62d7ebd7 selects [0,2,4,7], grid [2,6,8].
    let frames: Vec<_> = rgb.chunks_exact(112 * 84 * 3).collect();
    for (i, [a, b]) in [[0, 2], [4, 7]].into_iter().enumerate() {
        let span = media.spans()[i];
        assert_eq!(span.key, jobs[i].key);
        assert_eq!((span.len, jobs[i].tokens), (12, 12));
        let (grid, pixels) = jobs[i].image_input()?;
        assert_eq!(grid, [1, 6, 8]);
        ensure!(
            pixels.as_ref() == [frames[a], frames[b]].concat(),
            "wrong frames in job {i}"
        );
    }
    Ok(())
}
