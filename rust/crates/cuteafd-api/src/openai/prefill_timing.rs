//! Per-request clock for profiles that report first prefill dispatch.
//! Wall time comes from tracing. Interval fields always use the monotonic clock.
use super::{ModelProfile, NativeState};
use std::time::{Duration, Instant};

pub(super) struct Receipt {
    id: String,
    received: Instant,
}

impl Receipt {
    pub(super) fn start(profile: &ModelProfile, origin: &'static str) -> Option<Self> {
        profile.trace_prefill.then(|| {
            let received = Instant::now();
            // Same server-generated ID as the response, never a header or user field.
            let id = completion_id();
            tracing::info!(target: "cuteafd::prefill_timing", request_id = %id, origin, "request_received");
            Self { id, received }
        })
    }

    pub(super) fn id(&self) -> &str {
        &self.id
    }

    pub(super) fn enqueue(self, permit_wait: Duration) -> Box<PrefillTiming> {
        Box::new(PrefillTiming {
            receipt: self,
            permit_wait,
            queued: Instant::now(),
        })
    }
}

pub(super) fn completion_id() -> String {
    format!("chatcmpl-{}", uuid::Uuid::new_v4())
}

/// Parts extraction precedes reading/deserializing the JSON body.
pub(super) struct ChatReceipt(pub(super) Option<Receipt>);

#[axum::async_trait]
impl axum::extract::FromRequestParts<NativeState> for ChatReceipt {
    type Rejection = std::convert::Infallible;
    async fn from_request_parts(
        _: &mut axum::http::request::Parts,
        state: &NativeState,
    ) -> Result<Self, Self::Rejection> {
        Ok(Self(Receipt::start(&state.profile, "chat")))
    }
}

/// Moves through the same queue as the prompt. No global map or cleanup path.
pub struct PrefillTiming {
    receipt: Receipt,
    permit_wait: Duration,
    queued: Instant,
}

impl PrefillTiming {
    pub fn request_id(&self) -> &str {
        self.receipt.id()
    }

    pub fn received(&self) -> Instant {
        self.receipt.received
    }

    pub fn dequeued(&self) {
        let now = Instant::now();
        tracing::info!(target: "cuteafd::prefill_timing", request_id = %self.request_id(),
            permit_wait_us = self.permit_wait.as_micros() as u64,
            receipt_to_queue_us = (self.queued - self.received()).as_micros() as u64,
            queue_us = (now - self.queued).as_micros() as u64,
            receipt_to_dequeue_us = (now - self.received()).as_micros() as u64,
            "request_dequeued");
    }
}

/// Report the first actual engine dispatch for each new member, using one
/// common instant for a packed call. Continuations still count toward its size.
pub fn first_prefill<'a>(members: impl ExactSizeIterator<Item = (Option<&'a PrefillTiming>, usize)>) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_BATCH: AtomicU64 = AtomicU64::new(1);
    let batch_size = members.len();
    let mut batch = None;
    for member in members {
        let (Some(timing), 0) = member else { continue };
        let (now, batch_id) =
            *batch.get_or_insert_with(|| (Instant::now(), NEXT_BATCH.fetch_add(1, Ordering::Relaxed)));
        tracing::info!(target: "cuteafd::prefill_timing", request_id = %timing.request_id(),
            batch_id, batch_size, receipt_to_prefill_us = (now - timing.received()).as_micros() as u64,
            "prefill_start");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::{
        router_for_model, ConsoleHub, InferenceChunk, InferenceFinishReason, NativeLimits, PromptUsage, MODEL,
    };
    use axum::{body::Body, http::Request};
    use serde_json::{json, Value};
    use std::sync::{Arc, Mutex};
    use tokio::sync::mpsc;
    use tower::ServiceExt;

    #[derive(Clone)]
    struct Capture(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for Capture {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn queued_chat_receipts_follow_response_ids_into_one_packed_start() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let capture = Capture(log.clone());
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_writer(move || capture.clone())
            .finish();
        let _guard = cuteafd_core::test_tracing::set_default(subscriber);
        let mut profile = ModelProfile::default();
        assert!(Receipt::start(&profile, "chat").is_none());
        profile.trace_prefill = true;
        let (tx, mut rx) = mpsc::channel(1);
        let app = router_for_model(
            tx,
            NativeLimits::default(),
            Arc::new(Mutex::new(Value::Null)),
            Duration::from_secs(25),
            ConsoleHub::disabled(),
            profile,
        );
        // A malformed body reaches the route but never gets queued.
        let rejected = app
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from("PRIVATE_INVALID"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert!(rejected.status().is_client_error());
        assert!(rx.is_empty());
        let early = String::from_utf8(std::mem::take(&mut *log.lock().unwrap())).unwrap();
        assert!(early.contains("request_received"));
        assert!(!early.contains("request_dequeued") && !early.contains("prefill_start"));
        assert!(!early.contains("PRIVATE_"));
        let submit = || {
            let body = json!({"model":MODEL,"messages":[{"role":"user","content":"PRIVATE_PROMPT"}],
                "user":"PRIVATE_USER","thinking":{"type":"disabled"},"temperature":0,"max_tokens":16});
            app.clone().oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .header("x-request-id", "PRIVATE_HEADER")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
        };
        // Drive the real HTTP route without spawning tasks outside this subscriber.
        let mut first = Box::pin(submit());
        let mut second = Box::pin(submit());
        let delay = Duration::from_millis(5);
        assert!(tokio::time::timeout(delay, &mut first).await.is_err());
        assert_eq!(rx.len(), 1);
        assert!(tokio::time::timeout(delay, &mut second).await.is_err());
        assert_eq!(rx.len(), 1);
        assert_eq!(
            String::from_utf8_lossy(&log.lock().unwrap())
                .matches("request_received")
                .count(),
            2
        );
        let a = rx.recv().await.unwrap();
        let ta = a.prefill_timing.as_deref().unwrap();
        ta.dequeued();
        assert!(tokio::time::timeout(delay, &mut second).await.is_err());
        let b = rx.recv().await.unwrap();
        let tb = b.prefill_timing.as_deref().unwrap();
        tb.dequeued();
        assert!(tb.received() < tb.queued && tb.permit_wait > Duration::ZERO);
        assert_ne!(ta.request_id(), tb.request_id());
        first_prefill([(Some(ta), 0), (Some(tb), 0)].into_iter());
        first_prefill([(Some(ta), 1), (Some(tb), 1)].into_iter());
        for (job, response) in [(a, first), (b, second)] {
            let id = job.prefill_timing.as_ref().unwrap().request_id().to_owned();
            uuid::Uuid::parse_str(id.strip_prefix("chatcmpl-").unwrap()).unwrap();
            for event in [
                InferenceChunk::Ready {
                    system_fingerprint: None,
                    prompt_usage: PromptUsage {
                        prompt_tokens: 18,
                        prompt_cache_hit_tokens: 0,
                    },
                },
                InferenceChunk::Text {
                    content: "ok".into(),
                    content_tokens: 1,
                },
                InferenceChunk::Finish {
                    finish_reason: InferenceFinishReason::Stop,
                },
            ] {
                job.events.send(Ok(event)).unwrap();
            }
            drop(job);
            let response = response.await.unwrap();
            assert!(response.status().is_success());
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert_eq!(serde_json::from_slice::<Value>(&bytes).unwrap()["id"], id);
            let output = String::from_utf8(log.lock().unwrap().clone()).unwrap();
            let lines = output.lines().filter(|line| line.contains(&id)).collect::<Vec<_>>();
            assert_eq!(lines.len(), 3, "{lines:?}");
            assert!(lines[0].contains("request_received"));
            assert!(lines[1].contains("request_dequeued") && lines[1].contains("queue_us="));
            assert!(lines[2].contains("prefill_start") && lines[2].contains("batch_size=2"));
        }
        let output = String::from_utf8(log.lock().unwrap().clone()).unwrap();
        let ids = output
            .lines()
            .filter_map(|line| line.split_once("batch_id="))
            .map(|(_, tail)| tail.split_whitespace().next().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(ids.len(), 2);
        assert_eq!(ids[0], ids[1]);
        assert!(!output.contains("PRIVATE_"));
    }

    #[test]
    fn mixed_batch_counts_continuations_without_restarting_their_clock() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let capture = Capture(log.clone());
        let subscriber = tracing_subscriber::fmt()
            .without_time()
            .with_ansi(false)
            .with_writer(move || capture.clone())
            .finish();
        let _guard = cuteafd_core::test_tracing::set_default(subscriber);
        let mut profile = ModelProfile::default();
        profile.trace_prefill = true;
        let job = || {
            Receipt::start(&profile, "gateway_turn")
                .unwrap()
                .enqueue(Duration::ZERO)
        };
        let a = job();
        let b = job();
        first_prefill(std::iter::once((Some(&*a), 0)));
        first_prefill([(Some(&*a), 1), (Some(&*b), 0)].into_iter());
        let output = String::from_utf8(log.lock().unwrap().clone()).unwrap();
        let starts: Vec<_> = output.lines().filter(|l| l.contains("prefill_start")).collect();
        assert_eq!(starts.len(), 2);
        assert!(starts[0].contains(a.request_id()) && starts[0].contains("batch_size=1"));
        assert!(starts[1].contains(b.request_id()) && starts[1].contains("batch_size=2"));
        let batch = |line: &str| {
            line.split_once("batch_id=")
                .unwrap()
                .1
                .split_whitespace()
                .next()
                .unwrap()
                .parse::<u64>()
                .unwrap()
        };
        assert_ne!(batch(starts[0]), batch(starts[1]));
    }
}
