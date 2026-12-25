//! CPU-only loopback peer for scripts/sdk_course.py. Replace only the queue consumer.
use cuteafd_api::{gateway::ModelMap, openai::*};
use cuteafd_daemon_shared::shared::api::ApiArgs;
use std::{
    sync::{Arc, Mutex},
    time::Duration,
};
use tokio::sync::{Barrier, mpsc};

const CALL: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"weather\">\n<｜DSML｜ parameter name=\"city\" string=\"true\">台北</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>";

async fn replay(job: NativeRequest, pair: Arc<Barrier>) {
    let send = |chunk| job.events.send(Ok(chunk)).is_ok();
    if !send(InferenceChunk::Ready {
        system_fingerprint: None,
        prompt_usage: PromptUsage {
            prompt_tokens: 8,
            prompt_cache_hit_tokens: 0,
        },
    }) {
        return;
    }
    let text = |content: &str| {
        send(InferenceChunk::Text {
            content: content.into(),
            content_tokens: 1,
        })
    };
    // V4.1's rendered generation prompt either opens or closes reasoning.
    if !job.prompt.trim_end().ends_with("</think>") && !text("ok</think>") {
        return;
    }
    let cut_tool = job.prompt.contains("course-cut-tool");
    let wait_for_disconnect = || async {
        // No Finish. The SDK must release the live request before reconnecting.
        if tokio::time::timeout(Duration::from_secs(10), job.events.closed())
            .await
            .is_ok()
        {
            println!("cancelled");
        }
    };
    if job.prompt.contains("course-cancel") {
        if text("first") {
            wait_for_disconnect().await;
        }
        return;
    }
    let reply = if cut_tool || job.prompt.contains("course-tool") {
        CALL
    } else if job.prompt.contains("course-pair-blue") {
        "sky🌊"
    } else {
        "red🍎"
    };
    for ch in reply.chars() {
        // Force overlap all the way through the engine boundary on paired requests.
        if job.prompt.contains("course-pair-")
            && tokio::time::timeout(Duration::from_secs(6), pair.wait())
                .await
                .is_err()
        {
            return;
        }
        if !text(&ch.to_string()) {
            return;
        }
        if cut_tool && ch == '北' {
            wait_for_disconnect().await;
            return;
        }
    }
    send(InferenceChunk::Finish {
        finish_reason: InferenceFinishReason::Stop,
    });
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> anyhow::Result<()> {
    let pair = Arc::new(Barrier::new(2));
    let (tx, mut rx) = mpsc::channel(8);
    tokio::spawn(async move {
        while let Some(job) = rx.recv().await {
            tokio::spawn(replay(job, pair.clone()));
        }
    });
    let mut profile = ModelProfile::new("course", ModelEncoding::DeepseekV41);
    profile.gateway = Some(Arc::new(GatewayMount {
        models: ModelMap::single("course"),
        snapshot: None,
        search: None,
        transcriber: None,
        synthesizer: None,
        gate: None,
        origins: Default::default(),
    }));
    let hub = ConsoleHub::disabled();
    let router = router_for_model(
        tx,
        NativeLimits::default(),
        Arc::new(Mutex::new(serde_json::Value::Null)),
        Duration::from_secs(5),
        hub.clone(),
        profile,
    );
    let app = ApiArgs::default().load()?.app(router, hub);
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await?;
    println!("{}", listener.local_addr()?.port());
    axum::serve(listener, app).await?;
    Ok(())
}
