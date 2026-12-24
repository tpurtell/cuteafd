//! Bounded CPU preparation; CUDA ownership remains on the serving worker.
use anyhow::{ensure, Context, Result};
use base64::{
    engine::general_purpose::{STANDARD, STANDARD_NO_PAD},
    Engine,
};
use deepseek_recipe_core::multimodal::ImageSource;
use cuteafd_loader_io::{V41Image, V41_MAX_IMAGES};
use std::{
    io::Read,
    sync::Arc,
    time::{Duration, Instant},
};
use tokio::sync::Semaphore;

const IMAGE_BYTES: usize = 32 << 20;
const TOTAL_BYTES: usize = 64 << 20;
pub(super) const BODY_BYTES: usize = 96 << 20;

const NESTED_OUTPUT_MEDIA_ERR: &str = "media inside nested tool-result output is not supported";

fn is_empty_unset_media_value(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Null | serde_json::Value::Bool(false) => true,
        serde_json::Value::String(s) => s.is_empty(),
        serde_json::Value::Array(a) => a.is_empty(),
        serde_json::Value::Object(m) => m.is_empty(),
        _ => false,
    }
}

fn sanitize_or_reject_keys(
    obj: &mut serde_json::Map<String, serde_json::Value>,
    keys: &[&str],
    err: &'static str,
) -> Result<(), &'static str> {
    for &key in keys {
        if let Some(value) = obj.get(key) {
            if is_empty_unset_media_value(value) {
                obj.remove(key);
            } else {
                return Err(err);
            }
        }
    }
    Ok(())
}

fn guard_part(
    part: &mut serde_json::Value,
    loaded: super::MediaCapabilities,
    nested_output: bool,
    allow_video: bool,
) -> Result<(), &'static str> {
    let Some(obj) = part.as_object_mut() else {
        return Ok(());
    };
    let kind = obj.get("type").and_then(serde_json::Value::as_str);
    let is_image = matches!(kind, Some("image_url" | "image" | "input_image"));
    let is_audio = matches!(kind, Some("input_audio" | "audio" | "audio_url"));
    let is_video = matches!(kind, Some("video" | "video_url" | "input_video"));
    if nested_output {
        if is_image || is_audio || is_video {
            return Err(NESTED_OUTPUT_MEDIA_ERR);
        }
        sanitize_or_reject_keys(
            obj,
            &[
                "image",
                "image_url",
                "video",
                "video_url",
                "audio",
                "audio_url",
                "input_audio",
            ],
            NESTED_OUTPUT_MEDIA_ERR,
        )?;
    } else {
        if is_image && !loaded.vision {
            return Err(loaded.vision_refusal.unwrap_or("this deployment has no image input; launch with VISION=auto"));
        }
        if is_audio && !loaded.audio {
            return Err("this deployment has no audio input; launch with AUDIO=auto");
        }
        if is_video && (!allow_video || kind != Some("video_url")) {
            return Err("video input is not supported");
        }
        if !is_image {
            sanitize_or_reject_keys(
                obj,
                &["image", "image_url"],
                "unexpected image field in non-image content part",
            )?;
        }
        if is_video {
            sanitize_or_reject_keys(obj, &["video"], "unexpected video field beside video_url")?;
        } else {
            sanitize_or_reject_keys(obj, &["video", "video_url"], "video input is not supported")?;
        }
        if !is_audio {
            sanitize_or_reject_keys(
                obj,
                &["audio", "audio_url", "input_audio"],
                "unexpected audio field in non-audio content part",
            )?;
        }
    }
    // Nested tool-output arrays (e.g. GLM/Hy4 `output`) are never extracted
    // by top-level media loaders, so they must not carry media parts/keys.
    if let Some(nested) = obj.get_mut("output").and_then(serde_json::Value::as_array_mut) {
        for item in nested {
            guard_part(item, loaded, true, false)?;
        }
    }
    Ok(())
}

#[cfg(test)]
fn guard_content(body: &mut serde_json::Value, loaded: super::MediaCapabilities) -> Result<(), &'static str> {
    guard_media(false, body, loaded)
}

pub(super) fn guard_media(
    allow_video: bool,
    body: &mut serde_json::Value,
    loaded: super::MediaCapabilities,
) -> Result<(), &'static str> {
    for message in body
        .get_mut("messages")
        .and_then(serde_json::Value::as_array_mut)
        .into_iter()
        .flatten()
    {
        for part in message
            .get_mut("content")
            .and_then(serde_json::Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            guard_part(part, loaded, false, allow_video)?;
        }
    }
    Ok(())
}

#[derive(Clone)]
pub(super) struct ImageDecoder {
    agent: ureq::Agent,
    pub slots: Arc<Semaphore>,
}
impl ImageDecoder {
    pub fn new(slots: usize) -> Self {
        Self {
            agent: ureq::AgentBuilder::new()
                .redirects(3)
                .timeout_connect(Duration::from_secs(10))
                .build(),
            slots: Arc::new(Semaphore::new(slots.clamp(1, 4))),
        }
    }
    pub fn decode(&self, sources: Vec<ImageSource>) -> Result<Vec<V41Image>> {
        ensure!(
            sources.len() <= V41_MAX_IMAGES,
            "at most 16 images are supported"
        );
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut remaining = TOTAL_BYTES;
        sources
            .into_iter()
            .map(|source| {
                let timeout = deadline
                    .checked_duration_since(Instant::now())
                    .context("image preparation deadline exceeded")?
                    .min(Duration::from_secs(30));
                let limit = remaining.min(IMAGE_BYTES);
                let bytes = match source {
                    ImageSource::Bytes { data, .. } => data,
                    ImageSource::DataUrl { data_url, .. } => data_url_bytes(&data_url, limit)?,
                    ImageSource::Url { url, .. } => {
                        let parsed = url::Url::parse(&url).context("invalid image URL")?;
                        ensure!(
                            matches!(parsed.scheme(), "http" | "https"),
                            "image URL must use HTTP or HTTPS"
                        );
                        ensure!(
                            parsed.username().is_empty() && parsed.password().is_none(),
                            "image URL must not contain credentials"
                        );
                        let response = self
                            .agent
                            .get(parsed.as_str())
                            .timeout(timeout)
                            .call()
                            .context("image download failed")?;
                        if let Some(length) = response.header("Content-Length") {
                            ensure!(
                                length
                                    .parse::<u64>()
                                    .context("invalid image Content-Length")?
                                    <= limit as u64,
                                "encoded image exceeds byte limit"
                            );
                        }
                        let mut bytes = Vec::new();
                        response
                            .into_reader()
                            .take(limit as u64 + 1)
                            .read_to_end(&mut bytes)
                            .context("image download body failed")?;
                        bytes
                    }
                };
                ensure!(
                    bytes.len() <= limit,
                    "encoded image exceeds byte limit (32 MiB each, 64 MiB total)"
                );
                remaining -= bytes.len();
                let image = V41Image::decode(&bytes)?;
                ensure!(
                    Instant::now() < deadline,
                    "image preparation deadline exceeded"
                );
                Ok(image)
            })
            .collect()
    }
}

pub(super) fn data_url_bytes(url: &str, limit: usize) -> Result<Vec<u8>> {
    media_data_url_bytes(url, limit, "image/")
}

pub(super) fn media_data_url_bytes(url: &str, limit: usize, mime: &str) -> Result<Vec<u8>> {
    let (header, body) = url
        .strip_prefix("data:")
        .context("invalid image data URL")?
        .split_once(',')
        .context("image data URL has no payload")?;
    ensure!(
        header.split(';').next().unwrap_or("").starts_with(mime),
        "data URL must contain a {mime} media type"
    );
    // Percent encoding can triple the base64 payload size. Bound before decoding.
    ensure!(
        body.len() <= limit.saturating_add(2).div_ceil(3).saturating_mul(12),
        "image data URL exceeds byte limit"
    );
    let decoded = percent_encoding::percent_decode_str(body).collect::<Vec<_>>();
    let bytes = if header
        .split(';')
        .any(|part| part.eq_ignore_ascii_case("base64"))
    {
        ensure!(
            decoded.len() <= limit.div_ceil(3) * 4,
            "base64 image exceeds byte limit"
        );
        STANDARD
            .decode(&decoded)
            .or_else(|_| STANDARD_NO_PAD.decode(&decoded))
            .context("invalid image base64")?
    } else {
        decoded
    };
    ensure!(bytes.len() <= limit, "encoded image exceeds byte limit");
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use deepseek_recipe_core::multimodal::ImageDetail;
    const PNG: &[u8] = include_bytes!("fixtures/black.png");

    #[test]
    fn data_formats_limits_and_recovery() {
        let decoder = ImageDecoder::new(1);
        let expected = V41Image::decode(PNG).unwrap();
        for url in [
            format!("data:image/png;base64,{}", STANDARD.encode(PNG)),
            format!("data:image/png;base64,{}", STANDARD_NO_PAD.encode(PNG)),
            format!(
                "data:image/png,{}",
                PNG.iter().map(|b| format!("%{b:02X}")).collect::<String>()
            ),
        ] {
            assert_eq!(data_url_bytes(&url, PNG.len()).unwrap(), PNG);
            assert!(data_url_bytes(&url, PNG.len() - 1).is_err());
            let images = decoder
                .decode(vec![ImageSource::DataUrl {
                    data_url: url,
                    detail: ImageDetail::High,
                }])
                .unwrap();
            assert_eq!(images[0].identity(), expected.identity());
        }
        for url in [
            "data:text/plain;base64,AAAA",
            "data:image/png;base64,!",
            "data:image/png",
        ] {
            assert!(data_url_bytes(url, 100).is_err());
        }
        for url in ["file:///etc/hosts", "http://user:password@localhost/image"] {
            assert!(decoder
                .decode(vec![ImageSource::Url {
                    url: url.into(),
                    detail: ImageDetail::High
                }])
                .is_err());
        }
        let source = ImageSource::Bytes {
            data: PNG.to_vec(),
            detail: ImageDetail::High,
        };
        assert!(decoder.decode(vec![source.clone(); 17]).is_err());
        assert_eq!(decoder.decode(vec![source; 16]).unwrap().len(), 16);
    }

    #[test]
    fn http_download_and_declared_and_streamed_bounds() {
        use std::{io::Write, net::TcpListener};
        for (headers, body, succeeds) in [
            (
                format!("Content-Length: {}\r\n", PNG.len()),
                PNG.to_vec(),
                true,
            ),
            (
                format!("Content-Length: {}\r\n", IMAGE_BYTES + 1),
                vec![],
                false,
            ),
            (String::new(), vec![0; IMAGE_BYTES + 1], false),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/image", listener.local_addr().unwrap());
            let server = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(5)))
                    .unwrap();
                let mut request = [0; 4096];
                stream.read(&mut request).unwrap();
                let _ = write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nConnection: close\r\n{headers}\r\n"
                );
                let _ = stream.write_all(&body);
            });
            let result = ImageDecoder::new(1).decode(vec![ImageSource::Url {
                url,
                detail: ImageDetail::High,
            }]);
            assert_eq!(result.is_ok(), succeeds, "{:?}", result.err());
            server.join().unwrap();
        }
    }

    #[tokio::test]
    async fn cancelled_download_holds_decoder_slot_until_reader_finishes() {
        use super::super::*;
        use std::{io::Write, net::TcpListener};
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/image", listener.local_addr().unwrap());
        let (started, waiting) = tokio::sync::oneshot::channel();
        let (release, released) = std::sync::mpsc::channel();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let mut request = [0; 4096];
            stream.read(&mut request).unwrap();
            started.send(()).unwrap();
            released.recv_timeout(Duration::from_secs(5)).unwrap();
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Length: {}\r\n\r\n",
                PNG.len()
            )
            .unwrap();
            stream.write_all(PNG).unwrap();
        });
        let (queue, mut receive) = mpsc::channel(1);
        let state = NativeState {
            queue,
            limits: NativeLimits::default(),
            images: ImageDecoder::new(1),
            tables: cuteafd_loader_io::MappedTableStatsReader::default(),
            admission: crate::openai::admission::Admission::new(1, Duration::from_millis(1)),
            recorded_health: Default::default(),
            stats: std::sync::Arc::new(std::sync::Mutex::new(serde_json::Value::Null)),
            profile: std::sync::Arc::new(crate::openai::ModelProfile::default()),
        };
        let body = |url: String| {
            json!({"model":MODEL,"messages":[{"role":"user","content":[
            {"type":"image_url","image_url":{"url":url}}]}],"max_tokens":1})
        };
        let copied = state.clone();
        let slow = body(url);
        let handler = tokio::spawn(async move { chat(crate::openai::ChatReceipt(None), State(copied), Default::default(), None, Json(slow)).await });
        tokio::time::timeout(Duration::from_secs(5), waiting)
            .await
            .unwrap()
            .unwrap();
        handler.abort();
        assert!(handler.await.unwrap_err().is_cancelled());
        assert_eq!(state.queue.capacity(), 1);
        assert_eq!(state.images.slots.available_permits(), 0);
        let immediate = body(format!("data:image/png;base64,{}", STANDARD.encode(PNG)));
        let copied = state.clone();
        let queued = tokio::spawn(async move { chat(crate::openai::ChatReceipt(None), State(copied), Default::default(), None, Json(immediate)).await });
        tokio::task::yield_now().await;
        assert_eq!(state.queue.capacity(), 0);
        assert!(!queued.is_finished());
        queued.abort();
        assert!(queued.await.unwrap_err().is_cancelled());
        assert_eq!(state.queue.capacity(), 1);
        release.send(()).unwrap();
        let permit = tokio::time::timeout(Duration::from_secs(5), state.images.slots.acquire())
            .await
            .unwrap()
            .unwrap();
        drop(permit);
        server.join().unwrap();
        assert!(receive.try_recv().is_err());
        assert_eq!(state.queue.capacity(), 1);
        assert_eq!(state.images.slots.available_permits(), 1);
    }

    #[tokio::test]
    async fn api_image_count_bad_input_and_saturation_recover() {
        use super::super::*;
        use tower::ServiceExt;
        let (tx, mut rx) = mpsc::channel::<NativeRequest>(1);
        let app = router_with_admission(tx.clone(), NativeLimits::default(), Arc::new(Mutex::new(Value::Null)), Duration::from_millis(1));
        let request = |count: usize, url: String| {
            let mut content = vec![json!({"type":"text","text":"Describe these images."})];
            content.extend((0..count).map(|_| json!({"type":"image_url","image_url":{"url":url}})));
            axum::http::Request::post("/v1/chat/completions").header("content-type", "application/json")
                .body(Body::from(json!({"model":MODEL,"messages":[{"role":"user","content":content}],"max_tokens":1}).to_string())).unwrap()
        };
        let url = format!("data:image/png;base64,{}", STANDARD.encode(PNG));
        for (count, value) in [(17, url.clone()), (1, "data:image/png;base64,AAAA".into())] {
            assert_eq!(
                app.clone()
                    .oneshot(request(count, value))
                    .await
                    .unwrap()
                    .status(),
                StatusCode::BAD_REQUEST
            );
            assert!(rx.try_recv().is_err());
            assert_eq!(tx.capacity(), 1);
        }
        let permit = tx.clone().try_reserve_owned().unwrap();
        assert_eq!(
            app.clone()
                .oneshot(request(1, url.clone()))
                .await
                .unwrap()
                .status(),
            StatusCode::TOO_MANY_REQUESTS
        );
        drop(permit);
        let worker = tokio::spawn(async move {
            let job = rx.recv().await.unwrap();
            assert_eq!(job.images.len(), 16);
            assert_eq!(job.prompt.matches("<｜deepseek_image｜>").count(), 16);
            assert!(!job.prompt.contains("<｜image｜>"));
            job.events
                .send(Ok(InferenceChunk::Ready {
                    system_fingerprint: None,
                    prompt_usage: PromptUsage {
                        prompt_tokens: 3000,
                        prompt_cache_hit_tokens: 0,
                    },
                }))
                
                .unwrap();
            job.events
                .send(Ok(InferenceChunk::Finish {
                    finish_reason: InferenceFinishReason::Length,
                }))
                
                .unwrap();
        });
        assert_eq!(
            app.oneshot(request(16, url)).await.unwrap().status(),
            StatusCode::OK
        );
        worker.await.unwrap();
    }
}

#[cfg(test)]
mod guard_tests {
    use super::*;
    use crate::openai::*;
    use axum::{body::{to_bytes, Body}, http::Request};
    use serde_json::json;
    use tokio::sync::mpsc;
    use tower::ServiceExt;

    /// GLM-5.4's official template would write video tags, so a loaded tower must
    /// not open the way for video: the request ends here, before rendering.
    #[tokio::test]
    async fn glm54_with_loaded_vision_refuses_video_by_name_and_takes_images() {
        use cuteafd_loader_io::media::{EncoderId, ImageFamily, ProcessorConfig};
        let preparer = media::MediaPreparer::for_loaded_encoder(
            ProcessorConfig::for_family(ImageFamily::Glm54), EncoderId([1; 32]), 1).unwrap();
        assert_eq!(preparer.config().max_image_tokens, 8000);
        let profile = ModelProfile::new("glm54", ModelEncoding::Glm(Arc::new(chat::glm5::fixtures::encoding())))
            .with_loaded_vision(Arc::new(preparer));
        let (queue, mut receive) = mpsc::channel(1);
        let app = router_for_model(queue, NativeLimits::default(), Arc::new(std::sync::Mutex::new(serde_json::Value::Null)),
            Duration::from_secs(1), ConsoleHub::disabled(), profile.clone());
        let clip = json!({"url":"data:video/mp4;base64,AA=="});
        for part in [json!({"type":"video_url","video_url":clip}), json!({"type":"video","video":clip}),
            json!({"type":"input_video","video_url":clip}), json!({"type":"text","text":"hi","video_url":clip})] {
            let body = json!({"model":"glm54","messages":[{"role":"user","content":[part, {"type":"text","text":"What is this?"}]}]});
            let response = app.clone().oneshot(Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
            assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST, "{part}");
            let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
            assert!(String::from_utf8_lossy(&bytes).contains("video input is not supported"), "{part}");
            assert!(receive.try_recv().is_err());
            // The front check alone refuses it; the source loader behind it, also before rendering, is the second line.
            let mut body = body;
            assert_eq!(guard_media(profile.glimmer_video, &mut body, profile.capabilities), Err("video input is not supported"), "{part}");
        }
        let mut image = json!({"messages":[{"content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]});
        assert!(guard_media(profile.glimmer_video, &mut image, profile.capabilities).is_ok());
        assert!(profile.with_glimmer_video(std::path::Path::new(".")).is_err());
    }

    #[tokio::test]
    async fn unavailable_media_is_rejected_before_rendering_for_every_family() {
        let profiles = [
            ModelProfile::new("deepseek-v4", ModelEncoding::DeepseekV4),
            ModelProfile::new("glm5", ModelEncoding::Glm(Arc::new(chat::glm5::fixtures::encoding()))),
            ModelProfile::new("glm5_flash", ModelEncoding::Glm(Arc::new(chat::glm5::fixtures::encoding()))),
            ModelProfile::new("qwen4", ModelEncoding::Qwen(Arc::new(chat::qwen4::fixtures::encoding()))),
            ModelProfile::new("mimo_v2", ModelEncoding::Qwen(Arc::new(chat::qwen4::fixtures::encoding()))),
        ];
        for profile in profiles {
            let (queue, mut receive) = mpsc::channel(1);
            let app = router_for_model(queue, NativeLimits::default(), Arc::new(std::sync::Mutex::new(serde_json::Value::Null)),
                Duration::from_secs(1), ConsoleHub::disabled(), profile.clone());
            for kind in ["image_url", "input_audio", "video_url"] {
                let body = json!({"model":profile.id,"messages":[{"role":"user","content":[{"type":kind}]}]});
                let response = app.clone().oneshot(Request::post("/v1/chat/completions")
                    .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap();
                assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST, "{} {kind}", profile.id);
                let bytes = to_bytes(response.into_body(), 4096).await.unwrap();
                let message = String::from_utf8(bytes.to_vec()).unwrap();
                assert!(message.contains(if kind == "image_url" { "VISION=auto" } else if kind == "input_audio" { "AUDIO=auto" } else { "video" }));
                assert!(receive.try_recv().is_err());
            }
            let response = app.oneshot(Request::get("/v1/models").body(Body::empty()).unwrap()).await.unwrap();
            let body: serde_json::Value = serde_json::from_slice(&to_bytes(response.into_body(), 4096).await.unwrap()).unwrap();
            assert_eq!(body["data"][0]["capabilities"],
                json!({"vision":false,"audio":false,"json_schema":true,"strict_tools":true}));
        }
        // A checkpoint without a tower says so: VISION=auto would not help.
        let refused = ModelProfile::default().without_vision(Some("no tower here")).capabilities;
        let image = || json!({"messages":[{"content":[{"type":"image_url"}]}]});
        assert!(guard_content(&mut image(), MediaCapabilities { vision: false, ..refused }).unwrap_err().contains("no tower here"));
        assert!(guard_content(&mut image(), MediaCapabilities::default()).unwrap_err().contains("VISION=auto"));
        let v41 = ModelProfile::default();
        assert!(v41.capabilities.vision);
        assert!(!v41.capabilities.audio);
        assert!(guard_content(&mut json!({"messages":[{"content":[{"type":"image_url"}]}]}), v41.capabilities).is_ok());
        assert!(guard_content(&mut json!({"messages":[{"content":[{"type":"input_audio"}]}]}), v41.capabilities).is_err());
        // Extra media-trigger keys with real values on non-owning parts must be rejected even when encoders are loaded.
        let both = MediaCapabilities { vision: true, audio: true, vision_refusal: None };
        for key in ["image", "image_url", "video", "video_url", "audio", "audio_url", "input_audio"] {
            for real in [json!("https://example.com/m"), json!({"url":"https://example.com/m"}), json!(true), json!([1]), json!(0)] {
                let mut text_part = json!({"messages":[{"content":[{"type":"text","text":"hi", key: real.clone()}]}]});
                assert!(guard_content(&mut text_part, both).is_err(), "text part with {key}={real}");
                let mut file_part = json!({"messages":[{"content":[{"type":"file","file_data":"data:text/plain;base64,aGk=", key: real.clone()}]}]});
                assert!(guard_content(&mut file_part, both).is_err(), "file part with {key}={real}");
            }
        }
        // Real non-owning media keys on media parts are still rejected.
        for (mut body, label) in [
            (json!({"messages":[{"content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"},"video_url":"https://example.com/v.mp4"}]}]}), "image_url+video_url"),
            (json!({"messages":[{"content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"},"audio_url":"https://example.com/a.wav"}]}]}), "image_url+audio_url"),
            (json!({"messages":[{"content":[{"type":"image_url","image_url":{"url":"https://example.com/a.png"},"input_audio":{"data":"AA==","format":"wav"}}]}]}), "image_url+input_audio"),
            (json!({"messages":[{"content":[{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"},"image_url":{"url":"https://example.com/a.png"}}]}]}), "input_audio+image_url"),
            (json!({"messages":[{"content":[{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"},"video_url":"https://example.com/v.mp4"}]}]}), "input_audio+video_url"),
        ] {
            assert!(guard_content(&mut body, both).is_err(), "{label}");
        }
        // Valid media parts and benign file parts with url/data remain allowed.
        assert!(guard_content(&mut json!({"messages":[{"content":[{"type":"input_audio","input_audio":{"data":"AA==","format":"wav"}}]}]}), both).is_ok());
        assert!(guard_content(&mut json!({"messages":[{"content":[{"type":"file","file_data":"data:text/plain;base64,aGk=","url":"https://example.com","data":"ok"}]}]}), both).is_ok());
    }

    #[test]
    fn unset_non_owning_media_keys_are_stripped_and_nested_output_media_reports_clear_error() {
        let none = MediaCapabilities::default();
        let both = MediaCapabilities { vision: true, audio: true, vision_refusal: None };
        let empty_values = [json!(null), json!(""), json!({}), json!([]), json!(false)];
        let media_keys = ["image", "image_url", "video", "video_url", "audio", "audio_url", "input_audio"];

        // 1. Unset values under non-owning media keys are stripped from text and file parts.
        for key in media_keys {
            for empty in &empty_values {
                for caps in [none, both] {
                    let mut text_body = json!({"messages":[{"role":"user","content":[{"type":"text","text":"ok", key: empty.clone()}]}]});
                    assert!(guard_content(&mut text_body, caps).is_ok(), "text {key}={empty}");
                    assert_eq!(text_body["messages"][0]["content"][0], json!({"type":"text","text":"ok"}));

                    let mut file_body = json!({"messages":[{"role":"user","content":[{"type":"file","filename":"a.png","file_data":"data:image/png;base64,AA==", key: empty.clone()}]}]});
                    assert!(guard_content(&mut file_body, caps).is_ok(), "file {key}={empty}");
                    assert_eq!(
                        file_body["messages"][0]["content"][0],
                        json!({"type":"file","filename":"a.png","file_data":"data:image/png;base64,AA=="})
                    );
                }
            }
        }

        // 2. Real image_url / input_audio parts keep owned payloads and strip unset non-owning media keys.
        let mut image_body = json!({"messages":[{"role":"user","content":[{
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,AA=="},
            "image": null,
            "text": null,
            "video_url": null,
            "video": {},
            "input_audio": null,
            "audio_url": "",
            "audio": false
        }]}]});
        assert!(guard_content(&mut image_body, both).is_ok());
        let image_part = image_body["messages"][0]["content"][0].as_object().unwrap();
        assert_eq!(image_part.get("image_url"), Some(&json!({"url": "data:image/png;base64,AA=="})));
        for stripped in ["video_url", "video", "input_audio", "audio_url", "audio"] {
            assert!(!image_part.contains_key(stripped), "image_url part retained {stripped}");
        }

        let mut audio_body = json!({"messages":[{"role":"user","content":[{
            "type": "input_audio",
            "input_audio": {"data": "AAAA", "format": "wav"},
            "image_url": null,
            "image": "",
            "video_url": [],
            "video": false
        }]}]});
        assert!(guard_content(&mut audio_body, both).is_ok());
        let audio_part = audio_body["messages"][0]["content"][0].as_object().unwrap();
        assert_eq!(audio_part.get("input_audio"), Some(&json!({"data": "AAAA", "format": "wav"})));
        for stripped in ["image_url", "image", "video_url", "video"] {
            assert!(!audio_part.contains_key(stripped), "input_audio part retained {stripped}");
        }

        // 3. Nested tool-result `output`: media parts and real media keys fail with the nested-output
        //    message (never VISION=auto/AUDIO=auto) even when vision & audio encoders are loaded,
        //    while unset media keys on nested items are stripped cleanly.
        for caps in [none, both] {
            for nested_item in [
                json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}),
                json!({"type": "image"}),
                json!({"type": "input_image"}),
                json!({"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}}),
                json!({"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}}),
                json!({"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}),
                json!({"title": "photo", "image": "https://example.com/a.png"}),
                json!({"type": "text", "text": "ok", "image_url": {"url": "https://example.com/a.png"}}),
                json!({"type": "text", "text": "ok", "video_url": "https://example.com/v.mp4"}),
                json!({"type": "text", "text": "ok", "input_audio": {"data": "AA=="}}),
            ] {
                let mut body = json!({"messages":[{"role":"tool","content":[{"type":"tool_result","output":[nested_item.clone()]}]}]});
                let err = guard_content(&mut body, caps).unwrap_err();
                assert_eq!(err, NESTED_OUTPUT_MEDIA_ERR, "nested {nested_item}");
                assert!(!err.contains("VISION=auto") && !err.contains("AUDIO=auto"));
            }

            let mut ok_nested = json!({"messages":[{"role":"tool","content":[{
                "type": "tool_result",
                "output": [{
                    "type": "text",
                    "text": "ok",
                    "image_url": null,
                    "image": "",
                    "video_url": {},
                    "video": [],
                    "audio": false,
                    "audio_url": null,
                    "input_audio": null
                }]
            }]}]});
            assert!(guard_content(&mut ok_nested, caps).is_ok());
            assert_eq!(
                ok_nested["messages"][0]["content"][0]["output"][0],
                json!({"type": "text", "text": "ok"})
            );
        }
    }
}
