use super::super::{
    backend::{Backend, BackendCapabilities, ModelInfo, TurnStream},
    models::ModelMap,
    testing::Scripted,
    turn::Usage,
};
use super::*;
use futures::{future::BoxFuture, SinkExt, StreamExt};
use tokio_tungstenite::{
    connect_async_with_config,
    tungstenite::{client::IntoClientRequest, Message as ClientMessage},
    MaybeTlsStream, WebSocketStream,
};
type Client = WebSocketStream<MaybeTlsStream<tokio::net::TcpStream>>;
struct Server {
    url: String,
    task: tokio::task::JoinHandle<()>,
    gateway: Arc<Gateway>,
}
impl Drop for Server {
    fn drop(&mut self) {
        self.task.abort();
    }
}
async fn server(backend: Arc<dyn Backend>) -> Server {
    server_with_usage(backend, None).await
}
async fn server_with_usage(backend: Arc<dyn Backend>, sink: Option<Arc<crate::usage::tests::Sink>>) -> Server {
    let gateway = Arc::new(Gateway::new(backend, ModelMap::single("served-model")));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!(
        "ws://{}/v1/realtime?model=served-model",
        listener.local_addr().unwrap()
    );
    let mut router = super::super::router(gateway.clone());
    if let Some(sink) = sink { router = router.layer(axum::middleware::from_fn_with_state(crate::usage::Middleware::new(sink), crate::usage::track)); }
    let task = tokio::spawn(async move {
        axum::serve(listener, router).tcp_nodelay(true).await.unwrap();
    });
    Server { url, task, gateway }
}
async fn connect(s: &Server, beta: bool) -> Client {
    let mut request = s.url.clone().into_client_request().unwrap();
    request.headers_mut().insert(
        "sec-websocket-protocol",
        "realtime, openai-insecure-api-key.sk-test".parse().unwrap(),
    );
    if beta {
        request
            .headers_mut()
            .insert("openai-beta", "realtime=v1".parse().unwrap());
    }
    let (mut client, response) = connect_async_with_config(request, None, true).await.unwrap();
    assert_eq!(response.headers()["sec-websocket-protocol"], "realtime");
    assert_eq!(recv(&mut client).await["type"], "session.created");
    if beta {
        assert_eq!(recv(&mut client).await["type"], "conversation.created");
    }
    client
}
async fn recv(client: &mut Client) -> Value {
    loop {
        let frame = tokio::time::timeout(std::time::Duration::from_secs(5), client.next())
            .await
            .expect("event timeout")
            .unwrap()
            .unwrap();
        if let ClientMessage::Text(text) = frame {
            let v: Value = serde_json::from_str(&text).unwrap();
            assert!(v["event_id"].is_string());
            return v;
        }
    }
}
async fn emit(client: &mut Client, event: Value) {
    client
        .send(ClientMessage::Text(event.to_string()))
        .await
        .unwrap();
}
async fn until(client: &mut Client, kind: &str) -> Vec<Value> {
    let mut events = vec![];
    loop {
        let event = recv(client).await;
        let done = event["type"] == kind;
        events.push(event);
        if done {
            return events;
        }
        assert!(events.len() < 100);
    }
}
fn user(id: &str, text: &str) -> Value {
    json!({"type":"message","id":id,"role":"user","content":[{"type":"input_text","text":text}]})
}
async fn create(client: &mut Client, item: Value, previous: Value, beta: bool) {
    emit(
        client,
        json!({"type":"conversation.item.create","item":item,"previous_item_id":previous}),
    )
    .await;
    assert_eq!(
        recv(client).await["type"],
        if beta {
            "conversation.item.created"
        } else {
            "conversation.item.added"
        }
    );
    if !beta {
        assert_eq!(recv(client).await["type"], "conversation.item.done");
    }
}

#[tokio::test]
async fn ga_history_text_tools_and_out_of_band() {
    let backend = Scripted::new(vec![
        vec![
            TurnEvent::TextDelta {
                text: "Hello ".into(),
            },
            TurnEvent::TextDelta {
                text: "world".into(),
            },
            TurnEvent::Usage {
                usage: Usage {
                    input_tokens: 11,
                    output_tokens: 2,
                    cached_input_tokens: 3,
                    ..Default::default()
                },
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::ToolCallStart {
                index: 0,
                id: "call_1".into(),
                name: "weather".into(),
            },
            TurnEvent::ToolCallDelta {
                index: 0,
                arguments: "{\"city\":\"SF\"}".into(),
            },
            TurnEvent::ToolCallEnd { index: 0 },
            TurnEvent::Done {
                stop: StopReason::ToolUse,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "sunny".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "private".into(),
            },
            TurnEvent::Done {
                stop: StopReason::MaxTokens,
            },
        ],
    ]);
    let s = server(Arc::new(backend.clone())).await;
    let mut c = connect(&s, false).await;
    emit(&mut c,json!({"type":"session.update","session":{"instructions":"be brief","output_modalities":["text"],"tools":[{"type":"function","name":"weather","parameters":{"type":"object"}}],"tool_choice":"auto","audio":{"input":{"turn_detection":null}}}})).await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");
    create(&mut c, user("a", "first"), Value::Null, false).await;
    create(&mut c, user("b", "second"), Value::Null, false).await;
    create(&mut c, user("middle", "middle"), json!("a"), false).await;
    create(&mut c, user("root_item", "root"), json!("root"), false).await;
    for item_id in ["a", "middle", "root_item"] {
        emit(
            &mut c,
            json!({"type":"conversation.item.retrieve","item_id":item_id}),
        )
        .await;
        let event = recv(&mut c).await;
        assert_eq!(event["type"], "conversation.item.retrieved");
        assert_eq!(event["item"]["id"], item_id);
    }
    emit(
        &mut c,
        json!({"type":"conversation.item.delete","item_id":"b"}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "conversation.item.deleted");
    emit(&mut c, json!({"type":"response.create"})).await;
    let events = until(&mut c, "response.done").await;
    let kinds: Vec<_> = events.iter().map(|v| v["type"].as_str().unwrap()).collect();
    assert_eq!(
        kinds,
        vec![
            "response.created",
            "conversation.item.added",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "conversation.item.done",
            "response.done"
        ]
    );
    // GA content-part events use "text"/"audio" (openai-python
    // RealtimeServerEvent types); item content uses "output_text". Agents
    // Python rejected "output_text" here in a live run (2026-10-10).
    for event in events.iter().filter(|v| v["type"].as_str().is_some_and(|t| t.starts_with("response.content_part."))) {
        assert_eq!(event["part"]["type"], "text", "{event}");
    }
    let done = &events.last().unwrap()["response"];
    assert_eq!(done["status"], "completed");
    assert_eq!(done["usage"]["total_tokens"], 13);
    assert_eq!(done["output"][0]["content"][0]["type"], "output_text");
    assert_eq!(done["output"][0]["content"][0]["text"], "Hello world");
    let turn = &backend.turns()[0];
    assert_eq!(turn.system.as_deref(), Some("be brief"));
    assert_eq!(turn.items.len(), 3);
    assert!(
        matches!(&turn.items[0],Item::Message {content,..} if content==&vec![Part::text("root")])
    );
    emit(&mut c, json!({"type":"response.create"})).await;
    let events = until(&mut c, "response.done").await;
    assert!(events
        .iter()
        .any(|v| v["type"] == "response.function_call_arguments.delta"));
    assert_eq!(
        events.last().unwrap()["response"]["output"][0]["call_id"],
        "call_1"
    );
    create(
        &mut c,
        json!({"type":"function_call_output","id":"result","call_id":"call_1","output":"sunny"}),
        Value::Null,
        false,
    )
    .await;
    emit(&mut c, json!({"type":"response.create"})).await;
    until(&mut c, "response.done").await;
    emit(&mut c,json!({"type":"response.create","response":{"conversation":"none","input":[{"type":"item_reference","id":"a"}],"metadata":{"tag":"oob"}}})).await;
    let events = until(&mut c, "response.done").await;
    assert!(!events
        .iter()
        .any(|e| e["type"].as_str().unwrap().starts_with("conversation.")));
    let done = &events.last().unwrap()["response"];
    assert_eq!(done["status"], "incomplete");
    assert_eq!(done["metadata"]["tag"], "oob");
    assert!(done["conversation_id"].is_null());
    assert_eq!(backend.turns()[3].items.len(), 1);
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":done["output"][0]["id"]}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "error");
}

#[tokio::test]
async fn every_client_event_error_is_recoverable() {
    let s = server(Arc::new(Scripted::default())).await;
    let mut c = connect(&s, false).await;
    c.send(ClientMessage::Text("{".into())).await.unwrap();
    assert_eq!(recv(&mut c).await["error"]["code"], "invalid_json");
    let cases = vec![
        json!({"type":"unknown"}),
        json!({"type":"conversation.item.retrieve","item_id":"missing"}),
        json!({"type":"conversation.item.delete","item_id":"missing"}),
        json!({"type":"conversation.item.create","previous_item_id":"missing","item":user("bad","x")}),
        json!({"type":"conversation.item.truncate","item_id":"missing","content_index":0,"audio_end_ms":100}),
        json!({"type":"response.cancel"}),
        json!({"type":"output_audio_buffer.clear"}),
        json!({"type":"transcription_session.update","session":{}}),
        json!({"type":"input_audio_buffer.append","audio":"invalid!"}),
        json!({"type":"input_audio_buffer.commit"}),
        json!({"type":"session.update","session":{"output_modalities":["audio"]}}),
        json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"semantic_vad"}}}}}),
        json!({"type":"session.update","session":{"prompt":{"id":"p"}}}),
    ];
    for (i, mut event) in cases.into_iter().enumerate() {
        let id = format!("client_{i}");
        event["event_id"] = json!(id);
        emit(&mut c, event).await;
        let e = recv(&mut c).await;
        assert_eq!(e["type"], "error", "{e}");
        assert_eq!(e["error"]["event_id"], id);
    }
    create(&mut c, user("ok", "still open"), Value::Null, false).await;
    emit(
        &mut c,
        json!({"type":"conversation.item.create","item":user("ok","duplicate")}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "error");
    emit(&mut c, json!({"type":"input_audio_buffer.clear"})).await;
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.cleared");
}

#[tokio::test]
async fn manual_audio_vad_and_transcription_fail_honestly() {
    let s = server(Arc::new(Scripted::default())).await;
    let mut c = connect(&s, false).await;
    emit(&mut c,json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":null,"transcription":{"model":"whisper-1"}}}}})).await;
    recv(&mut c).await;
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0u8;4800])}),
    )
    .await;
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    let events = until(&mut c, "conversation.item.input_audio_transcription.failed").await;
    assert_eq!(
        events
            .iter()
            .map(|v| v["type"].as_str().unwrap())
            .collect::<Vec<_>>(),
        vec![
            "input_audio_buffer.committed",
            "conversation.item.added",
            "conversation.item.done",
            "conversation.item.input_audio_transcription.failed"
        ]
    );
    emit(&mut c, json!({"type":"response.create"})).await;
    let events = until(&mut c, "response.done").await;
    assert_eq!(events.last().unwrap()["response"]["status"], "failed");
    assert!(
        events.last().unwrap()["response"]["status_details"]["error"]["message"]
            .as_str()
            .unwrap()
            .contains("audio_in")
    );
    create(&mut c,json!({"type":"message","id":"direct_audio","role":"user","content":[{"type":"input_audio","audio":STANDARD.encode(vec![0u8;4800])}]}),Value::Null,false).await;
    let failure = recv(&mut c).await;
    assert_eq!(
        failure["type"],
        "conversation.item.input_audio_transcription.failed"
    );
    assert_eq!(failure["item_id"], "direct_audio");
    emit(&mut c,json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"server_vad","threshold":0.1,"prefix_padding_ms":20,"silence_duration_ms":30}}}}})).await;
    recv(&mut c).await;
    let bytes = [vec![0xff, 0x7f].repeat(2400), vec![0u8; 1440]].concat();
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(bytes)}),
    )
    .await;
    let events = until(&mut c, "response.done").await;
    assert_eq!(events[0]["type"], "input_audio_buffer.speech_started");
    assert_eq!(events[1]["type"], "input_audio_buffer.speech_stopped");
    assert_eq!(events[0]["item_id"], events[2]["item_id"]);
    assert_eq!(events.last().unwrap()["response"]["status"], "failed");
}

#[derive(Clone)]
struct Pending {
    dropped: Arc<std::sync::atomic::AtomicBool>,
}
struct DropStream(Arc<std::sync::atomic::AtomicBool>, bool);
impl futures::Stream for DropStream {
    type Item = Result<TurnEvent, GatewayError>;
    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if !self.1 {
            self.1 = true;
            return std::task::Poll::Ready(Some(Ok(TurnEvent::TextDelta {
                text: "partial".into(),
            })));
        }
        std::task::Poll::Pending
    }
}
impl Drop for DropStream {
    fn drop(&mut self) {
        self.0.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}
impl Backend for Pending {
    fn name(&self) -> &str {
        "pending"
    }
    fn capabilities(&self) -> BackendCapabilities {
        Default::default()
    }
    fn models(&self) -> Vec<ModelInfo> {
        vec![]
    }
    fn count_tokens(
        &self,
        _: super::super::TurnRequest,
    ) -> BoxFuture<'static, Result<u32, GatewayError>> {
        Box::pin(async { Ok(0) })
    }
    fn start(
        &self,
        _: super::super::TurnRequest,
    ) -> BoxFuture<'static, Result<TurnStream, GatewayError>> {
        let dropped = self.dropped.clone();
        Box::pin(async move { Ok(Box::pin(DropStream(dropped, false)) as TurnStream) })
    }
}
#[tokio::test]
async fn busy_cancel_and_disconnect_drop_backend() {
    let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let s = server(Arc::new(Pending {
        dropped: dropped.clone(),
    }))
    .await;
    let (mut c, _) = connect_async_with_config(&s.url, None, true).await.unwrap();
    let created = recv(&mut c).await;
    let session_id =
        super::super::session::SessionId(created["session"]["id"].as_str().unwrap().into());
    let session = s.gateway.sessions.get(&session_id).unwrap();
    emit(&mut c, json!({"type":"response.create"})).await;
    let first = recv(&mut c).await;
    assert_eq!(first["type"], "response.created");
    let delta = until(&mut c, "response.output_text.delta").await;
    let item_id = delta.last().unwrap()["item_id"].clone();
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":item_id}),
    )
    .await;
    assert_eq!(recv(&mut c).await["item"]["content"][0]["text"], "partial");
    emit(&mut c, json!({"type":"response.create","event_id":"busy"})).await;
    assert_eq!(
        recv(&mut c).await["error"]["code"],
        "conversation_already_has_active_response"
    );
    emit(
        &mut c,
        json!({"type":"response.cancel","response_id":first["response"]["id"]}),
    )
    .await;
    let events = until(&mut c, "response.done").await;
    assert_eq!(events.last().unwrap()["response"]["status"], "cancelled");
    assert_eq!(
        events.last().unwrap()["response"]["output"][0]["status"],
        "incomplete"
    );
    assert!(dropped.load(std::sync::atomic::Ordering::SeqCst));
    dropped.store(false, std::sync::atomic::Ordering::SeqCst);
    emit(&mut c, json!({"type":"response.create"})).await;
    recv(&mut c).await;
    until(&mut c, "response.output_text.delta").await;
    c.close(None).await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        while !dropped.load(std::sync::atomic::Ordering::SeqCst) {
            tokio::task::yield_now().await;
        }
        while s.gateway.sessions.get(&session_id).is_some() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    let session = session.lock().await;
    assert!(session.running.is_none());
    assert_eq!(session.revision, 5); // Two append/final edits and the explicit cancel operation.
    assert!(
        matches!(&session.items[1].item,Item::Message {content,..} if content==&vec![Part::text("partial")])
    );
}

#[tokio::test]
async fn audio_truncation_changes_shared_storage_and_http_gaps_are_explicit() {
    let s = server(Arc::new(Scripted::default())).await;
    let (mut c, _) = connect_async_with_config(&s.url, None, true).await.unwrap();
    let created = recv(&mut c).await;
    let session_id =
        super::super::session::SessionId(created["session"]["id"].as_str().unwrap().into());
    let session = s.gateway.sessions.get(&session_id).unwrap();
    session
        .lock()
        .await
        .apply_with_item_id(
            SessionOp::Append {
                items: vec![Item::Message {
                    role: Role::Assistant,
                    content: vec![Part::Audio {
                        format: "pcm16".into(),
                        data: STANDARD.encode(vec![0u8; 9600]),
                        transcript: None,
                    }],
                }],
            },
            "assistant_audio".into(),
        )
        .unwrap();
    emit(&mut c,json!({"type":"conversation.item.truncate","item_id":"assistant_audio","content_index":0,"audio_end_ms":100})).await;
    assert_eq!(recv(&mut c).await["type"], "conversation.item.truncated");
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":"assistant_audio"}),
    )
    .await;
    let retrieved = recv(&mut c).await;
    assert_eq!(
        STANDARD
            .decode(retrieved["item"]["content"][0]["audio"].as_str().unwrap())
            .unwrap()
            .len(),
        4800
    );
    emit(&mut c,json!({"type":"conversation.item.truncate","item_id":"assistant_audio","content_index":0,"audio_end_ms":101})).await;
    assert_eq!(recv(&mut c).await["type"], "error");
    for path in [
        "client_secrets",
        "sessions",
        "transcription_sessions",
        "calls",
    ] {
        use tower::ServiceExt;
        let response = super::super::router(s.gateway.clone())
            .oneshot(
                axum::http::Request::builder()
                    .method("POST")
                    .uri(format!("/v1/realtime/{path}"))
                    .body(axum::body::Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), axum::http::StatusCode::BAD_REQUEST);
        let body = axum::body::to_bytes(response.into_body(), 8192)
            .await
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&body).unwrap()["error"]["code"],
            "unsupported_value"
        );
    }
    c.close(None).await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        while s.gateway.sessions.get(&session_id).is_some() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn beta_mechanical_event_names_and_transcription_intent() {
    let backend = Scripted::new(vec![vec![
        TurnEvent::TextDelta {
            text: "beta".into(),
        },
        TurnEvent::Done {
            stop: StopReason::EndTurn,
        },
    ]]);
    let mut s = server(Arc::new(backend)).await;
    let mut c = connect(&s, true).await;
    emit(&mut c,json!({"type":"session.update","session":{"modalities":["text"],"turn_detection":null,"temperature":0.7}})).await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");
    create(&mut c, user("u", "hello"), Value::Null, true).await;
    emit(&mut c, json!({"type":"response.create"})).await;
    let events = until(&mut c, "response.done").await;
    assert!(events.iter().any(|v| v["type"] == "response.text.delta"));
    assert_eq!(
        events.last().unwrap()["response"]["output"][0]["content"][0]["type"],
        "text"
    );
    s.url.push_str("&intent=transcription");
    let mut request = s.url.clone().into_client_request().unwrap();
    request
        .headers_mut()
        .insert("openai-beta", "realtime=v1".parse().unwrap());
    let (mut t, _) = connect_async_with_config(request, None, true).await.unwrap();
    assert_eq!(recv(&mut t).await["type"], "transcription_session.created");
    assert_eq!(recv(&mut t).await["type"], "conversation.created");
    emit(&mut t,json!({"type":"transcription_session.update","session":{"turn_detection":null,"input_audio_transcription":{"model":"whisper-1"}}})).await;
    assert_eq!(recv(&mut t).await["type"], "transcription_session.updated");
    emit(
        &mut t,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0u8;4800])}),
    )
    .await;
    emit(&mut t, json!({"type":"input_audio_buffer.commit"})).await;
    until(&mut t, "conversation.item.input_audio_transcription.failed").await;
}

#[tokio::test]
async fn official_sdk_captured_first_frames_replay() {
    let captures = vec![
        (
            "openai-python",
            false,
            r###"[{"type":"session.update","session":{"type":"realtime","output_modalities":["text"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null}},"tools":[{"type":"function","name":"get_time","description":"Return a fixed test time.","parameters":{"type":"object","properties":{},"additionalProperties":false}}],"tool_choice":"auto"}},{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Say hello in one short sentence."}]}},{"type":"response.create","response":{"tool_choice":"none"}},{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Call get_time now."}]}},{"type":"response.create","response":{"tool_choice":{"type":"function","name":"get_time"}}},{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"call_mock","output":"{\"time\":\"2000-01-01T00:00:00Z\"}"}}]"###,
        ),
        (
            "openai-python-beta",
            true,
            r###"[{"type":"session.update","session":{"modalities":["text"],"input_audio_format":"pcm16","turn_detection":null,"tools":[{"type":"function","name":"get_time","description":"Return a fixed test time.","parameters":{"type":"object","properties":{},"additionalProperties":false}}],"tool_choice":"auto"}},{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Say hello in one short sentence."}]}},{"type":"response.create","response":{"tool_choice":"none"}},{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Call get_time now."}]}},{"type":"response.create","response":{"tool_choice":{"type":"function","name":"get_time"}}},{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"call_mock","output":"{\"time\":\"2000-01-01T00:00:00Z\"}"}}]"###,
        ),
        (
            "openai-node",
            false,
            r###"[{"type":"session.update","session":{"type":"realtime","output_modalities":["text"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null}},"tools":[{"type":"function","name":"get_time","description":"Return a fixed test time.","parameters":{"type":"object","properties":{},"additionalProperties":false}}],"tool_choice":"auto"}},{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Say hello in one short sentence."}]}},{"type":"response.create","response":{"tool_choice":"none"}},{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Call get_time now."}]}},{"type":"response.create","response":{"tool_choice":{"type":"function","name":"get_time"}}},{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"call_mock","output":"{\"time\":\"2000-01-01T00:00:00Z\"}"}}]"###,
        ),
        (
            "openai-node-native",
            false,
            r###"[{"type":"session.update","session":{"type":"realtime","output_modalities":["text"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null}},"tools":[{"type":"function","name":"get_time","description":"Return a fixed test time.","parameters":{"type":"object","properties":{},"additionalProperties":false}}],"tool_choice":"auto"}},{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Say hello in one short sentence."}]}},{"type":"response.create","response":{"tool_choice":"none"}},{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Call get_time now."}]}},{"type":"response.create","response":{"tool_choice":{"type":"function","name":"get_time"}}},{"type":"conversation.item.create","item":{"type":"function_call_output","call_id":"call_mock","output":"{\"time\":\"2000-01-01T00:00:00Z\"}"}}]"###,
        ),
        (
            "agents-js",
            false,
            r###"[{"type":"session.update","session":{"type":"realtime","instructions":"Answer briefly. Call get_time when requested.","model":"default","output_modalities":["text"],"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"noise_reduction":null,"transcription":null,"turn_detection":null},"output":{"format":{"type":"audio/pcm","rate":24000},"speed":1}},"tools":[{"type":"function","name":"get_time","description":"Return a fixed test time.","parameters":{"type":"object","properties":{},"additionalProperties":false,"required":[]}}]}},{"type":"session.update","session":{"type":"realtime","tracing":null}},{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Say hello in one short sentence."}]}},{"type":"response.create","response":{"tool_choice":"none"},"event_id":"agents_js_response_create_1"},{"type":"conversation.item.create","item":{"type":"message","role":"user","content":[{"type":"input_text","text":"Call get_time now."}]}},{"type":"response.create","response":{"tool_choice":{"type":"function","name":"get_time"}},"event_id":"agents_js_response_create_2"}]"###,
        ),
    ];
    for (client_name, beta, frames) in captures {
        let backend = Scripted::new(vec![
            vec![
                TurnEvent::TextDelta {
                    text: "hello".into(),
                },
                TurnEvent::Done {
                    stop: StopReason::EndTurn,
                },
            ],
            vec![
                TurnEvent::ToolCallStart {
                    index: 0,
                    id: "call_mock".into(),
                    name: "get_time".into(),
                },
                TurnEvent::ToolCallDelta {
                    index: 0,
                    arguments: "{}".into(),
                },
                TurnEvent::ToolCallEnd { index: 0 },
                TurnEvent::Done {
                    stop: StopReason::ToolUse,
                },
            ],
        ]);
        // The deployment aliases default through ModelMap; preserve echo of the alias.
        let mut map = ModelMap::single("served-model");
        map.accept_any = true;
        let gateway = Arc::new(Gateway::new(Arc::new(backend.clone()), map));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!(
            "ws://{}/v1/realtime?model=default",
            listener.local_addr().unwrap()
        );
        let router = super::super::router(gateway.clone());
        let task = tokio::spawn(async move {
            axum::serve(listener, router).tcp_nodelay(true).await.unwrap();
        });
        let s = Server { url, task, gateway };
        let mut c = connect(&s, beta).await;
        let frames: Vec<Value> = serde_json::from_str(frames).unwrap();
        let mut had_tools = false;
        for frame in frames {
            let kind = frame["type"].as_str().unwrap().to_owned();
            emit(&mut c, frame).await;
            match kind.as_str() {
                "session.update" => {
                    let event = recv(&mut c).await;
                    assert_eq!(event["type"], "session.updated", "{client_name}: {event}");
                    if had_tools {
                        assert_eq!(event["session"]["tools"][0]["name"], "get_time");
                    }
                    had_tools = event["session"]["tools"]
                        .as_array()
                        .is_some_and(|t| !t.is_empty());
                }
                "conversation.item.create" => {
                    assert_eq!(
                        recv(&mut c).await["type"],
                        if beta {
                            "conversation.item.created"
                        } else {
                            "conversation.item.added"
                        }
                    );
                    if !beta {
                        assert_eq!(recv(&mut c).await["type"], "conversation.item.done");
                    }
                }
                "response.create" => {
                    let events = until(&mut c, "response.done").await;
                    assert_eq!(
                        events.last().unwrap()["response"]["status"],
                        "completed",
                        "{client_name}"
                    );
                }
                _ => panic!("unexpected captured client event"),
            }
        }
        assert_eq!(
            backend.turns()[1].tool_choice,
            super::super::turn::ToolChoice::Named {
                name: "get_time".into()
            }
        );
        emit(
            &mut c,
            json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0u8;12000])}),
        )
        .await;
        emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
        until(
            &mut c,
            if beta {
                "conversation.item.created"
            } else {
                "conversation.item.done"
            },
        )
        .await;
        emit(&mut c, json!({"type":"response.create"})).await;
        let events = until(&mut c, "response.done").await;
        assert_eq!(events.last().unwrap()["response"]["status"], "failed");
    }
}

#[tokio::test]
async fn incomplete_tools_never_publish_completed_calls() {
    let stops = vec![
        StopReason::MaxTokens,
        StopReason::ContentFilter,
        StopReason::Refusal,
        StopReason::Cancelled,
    ];
    for stop in stops {
        let expected = if stop == StopReason::Cancelled {
            "cancelled"
        } else {
            "incomplete"
        };
        let backend = Scripted::new(vec![vec![
            TurnEvent::ToolCallStart {
                index: 0,
                id: "cut".into(),
                name: "get_time".into(),
            },
            TurnEvent::ToolCallDelta {
                index: 0,
                arguments: "{\"partial\":".into(),
            },
            TurnEvent::ToolCallEnd { index: 0 },
            TurnEvent::Done { stop: stop.clone() },
        ]]);
        let s = server(Arc::new(backend)).await;
        let mut c = connect(&s, false).await;
        emit(&mut c, json!({"type":"response.create"})).await;
        let events = until(&mut c, "response.done").await;
        assert_eq!(events.last().unwrap()["response"]["status"], expected);
        assert_eq!(
            events.last().unwrap()["response"]["output"][0]["status"],
            "incomplete"
        );
        assert!(!events.iter().any(
            |e| e["type"] == "response.output_item.done" && e["item"]["status"] == "completed"
        ));
        if stop == StopReason::MaxTokens {
            assert_eq!(
                events.last().unwrap()["response"]["status_details"]["reason"],
                "max_output_tokens"
            );
        }
    }
    for eof in [false, true] {
        let backend = Scripted::default();
        let mut script = vec![
            Ok(TurnEvent::ToolCallStart {
                index: 0,
                id: "cut".into(),
                name: "get_time".into(),
            }),
            Ok(TurnEvent::ToolCallDelta {
                index: 0,
                arguments: "{".into(),
            }),
            Ok(TurnEvent::ToolCallEnd { index: 0 }),
        ];
        if !eof {
            script.push(Err(GatewayError::upstream("test upstream failure")));
        }
        backend.scripts.lock().unwrap().push(script);
        let s = server(Arc::new(backend)).await;
        let mut c = connect(&s, false).await;
        emit(&mut c, json!({"type":"response.create"})).await;
        let events = until(&mut c, "response.done").await;
        assert_eq!(events.last().unwrap()["response"]["status"], "failed");
        assert_eq!(
            events.last().unwrap()["response"]["output"][0]["status"],
            "incomplete"
        );
    }
}

#[tokio::test]
async fn text_tool_text_order_and_agents_pipecat_wire_fields() {
    let backend = Scripted::new(vec![vec![
        TurnEvent::TextDelta {
            text: "before".into(),
        },
        TurnEvent::ToolCallStart {
            index: 0,
            id: "call_time".into(),
            name: "get_time".into(),
        },
        TurnEvent::ToolCallDelta {
            index: 0,
            arguments: "{}".into(),
        },
        TurnEvent::ToolCallEnd { index: 0 },
        TurnEvent::TextDelta {
            text: "after".into(),
        },
        TurnEvent::Done {
            stop: StopReason::EndTurn,
        },
    ]]);
    let s = server(Arc::new(backend.clone())).await;
    let (mut c, _) = connect_async_with_config(&s.url, None, true).await.unwrap();
    let initial = recv(&mut c).await;
    let sid = super::super::session::SessionId(initial["session"]["id"].as_str().unwrap().into());
    emit(&mut c,json!({"type":"session.update","session":{"tools":[{"type":"function","name":"get_time","parameters":{"type":"object","required":[]}}]}})).await;
    recv(&mut c).await;
    emit(
        &mut c,
        json!({"type":"response.create","response":{"tool_choice":"required"}}),
    )
    .await;
    let events = until(&mut c, "response.done").await;
    assert_eq!(
        backend.turns()[0].tool_choice,
        super::super::turn::ToolChoice::Named {
            name: "get_time".into()
        }
    );
    assert!(!events
        .iter()
        .any(|e| e["type"] == "conversation.item.created" || e["type"] == "response.text.delta"));
    let added = events
        .iter()
        .position(|e| {
            e["type"] == "conversation.item.added" && e["item"]["type"] == "function_call"
        })
        .unwrap();
    let args_done = events
        .iter()
        .position(|e| e["type"] == "response.function_call_arguments.done")
        .unwrap();
    assert!(added < args_done);
    assert_eq!(events[args_done]["name"], "get_time");
    let done = &events.last().unwrap()["response"];
    assert!(done.get("status_details").is_some());
    assert!(done["usage"]["input_token_details"].is_object());
    assert!(done["usage"]["output_token_details"].is_object());
    let output = done["output"].as_array().unwrap();
    assert_eq!(output.len(), 3);
    assert_eq!(output[0]["content"][0]["text"], "before");
    assert_eq!(output[0]["content"][0]["type"], "output_text");
    assert_eq!(output[1]["type"], "function_call");
    assert_eq!(output[2]["content"][0]["text"], "after");
    let session = s.gateway.sessions.get(&sid).unwrap();
    let session = session.lock().await;
    assert!(
        matches!(&session.items[0].item,Item::Message {content,..} if content==&vec![Part::text("before")])
    );
    assert!(matches!(&session.items[1].item, Item::ToolCall { .. }));
    assert!(
        matches!(&session.items[2].item,Item::Message {content,..} if content==&vec![Part::text("after")])
    );
}

#[tokio::test]
async fn streaming_history_revision_is_constant_not_per_delta() {
    let backend = Scripted::new(vec![[
        (0..2048)
            .map(|_| TurnEvent::TextDelta { text: "x".into() })
            .collect::<Vec<_>>(),
        vec![TurnEvent::Done {
            stop: StopReason::EndTurn,
        }],
    ]
    .concat()]);
    let s = server(Arc::new(backend)).await;
    let (mut c, _) = connect_async_with_config(&s.url, None, true).await.unwrap();
    let initial = recv(&mut c).await;
    let sid = super::super::session::SessionId(initial["session"]["id"].as_str().unwrap().into());
    emit(&mut c, json!({"type":"response.create"})).await;
    loop {
        if recv(&mut c).await["type"] == "response.done" {
            break;
        }
    }
    let session = s.gateway.sessions.get(&sid).unwrap();
    let session = session.lock().await;
    assert_eq!(
        session.revision, 2,
        "one append and one final edit, independent of delta count"
    );
    assert!(
        matches!(&session.items[0].item,Item::Message {content,..} if content==&vec![Part::text("x".repeat(2048))])
    );
}

#[tokio::test]
async fn idle_preserves_deadline_for_silence_and_drains_buffer() {
    let gateway = Arc::new(Gateway::new(
        Arc::new(Scripted::default()),
        ModelMap::single("served-model"),
    ));
    let session = gateway.sessions.create("sess");
    let mut config = protocol::defaults("served-model", false, false);
    config["audio"]["input"]["turn_detection"]["idle_timeout_ms"] = json!(6000);
    let mut c = Connection {
        gateway,
        session,
        session_id: "sess".into(),
        config,
        beta: false,
        transcription: false,
        conversation_id: "conv_test".into(),
        tape: Default::default(),
        audio: Default::default(),
        active: None,
        cancel: None,
        idle: None,
        usage: None,
        turn_usage: None,
        next_generation_id: 0,
        transcriptions: Default::default(),
        transcription_states: Default::default(),
        pending_vad_commits: Default::default(),
        pending_response: None,
        poll_cursor: 0,
    };
    c.arm_idle();
    let deadline = c.idle.unwrap();
    let silence = vec![0u8; 4800];
    for _ in 0..10 {
        c.client(&json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(&silence)}))
            .await
            .unwrap();
        assert_eq!(c.idle, Some(deadline));
    }
    let settings = audio::settings(&c.config, false).unwrap();
    let (item_id, audio, start, end) = c.audio.drain_idle(&settings);
    assert!(!audio.is_empty());
    assert_eq!((start, end), (700, 1000));
    let expected = audio.len();
    c.commit(item_id, audio).await.unwrap();
    assert!(c.audio.is_empty());
    let guard = c.session.lock().await;
    let Item::Message { content, .. } = &guard.items[0].item else {
        panic!()
    };
    let Part::Audio { data, .. } = &content[0] else {
        panic!()
    };
    assert_eq!(STANDARD.decode(data).unwrap().len(), expected);
    drop(guard);
    c.client(&json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0xff,0x7f].repeat(240))})).await.unwrap();
    assert!(c.idle.is_none(), "speech clears the idle deadline");
    c.arm_idle();
    assert!(
        c.idle.is_none(),
        "response completion cannot arm idle during speech"
    );
}

#[tokio::test(start_paused = true)]
async fn idle_timeout_survives_silent_websocket_frames_and_commits_audio() {
    tokio::time::resume();
    let s = server(Arc::new(Scripted::default())).await;
    let (mut c, _) = connect_async_with_config(&s.url, None, true).await.unwrap();
    let initial = recv(&mut c).await;
    let sid = super::super::session::SessionId(initial["session"]["id"].as_str().unwrap().into());
    emit(&mut c,json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":{"idle_timeout_ms":6000,"create_response":false}}}}})).await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");
    for _ in 0..64 {
        emit(
            &mut c,
            json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0u8;4800])}),
        )
        .await;
        tokio::task::yield_now().await;
        tokio::time::pause();
        tokio::time::advance(std::time::Duration::from_millis(100)).await;
        tokio::time::resume();
    }
    let timeout = recv(&mut c).await;
    assert_eq!(timeout["type"], "input_audio_buffer.timeout_triggered");
    assert!(
        timeout["audio_end_ms"].as_u64().unwrap() > timeout["audio_start_ms"].as_u64().unwrap()
    );
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.committed");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.added");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.done");
    let session = s.gateway.sessions.get(&sid).unwrap();
    let session = session.lock().await;
    let Item::Message { content, .. } = &session.items[0].item else {
        panic!()
    };
    let Part::Audio { data, .. } = &content[0] else {
        panic!()
    };
    assert_eq!(STANDARD.decode(data).unwrap(), vec![0u8; 14400]);
}

#[tokio::test]
async fn pipecat_default_vad_silence_manual_commit_and_empty_warmup() {
    let mut backend = Scripted::new(vec![
        vec![TurnEvent::Done {
            stop: StopReason::EndTurn,
        }],
        vec![
            TurnEvent::TextDelta {
                text: "hello".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
    ]);
    backend.capabilities.audio_in = true;
    let s = server(Arc::new(backend.clone())).await;
    let mut c = connect(&s, false).await;
    emit(&mut c,json!({"type":"session.update","session":{"output_modalities":["text"],"instructions":"Pipecat synthetic test"}})).await;
    let updated = recv(&mut c).await;
    assert_eq!(
        updated["session"]["audio"]["input"]["turn_detection"]["type"],
        "server_vad"
    );
    assert!(updated["session"]["audio"]["input"]["transcription"].is_null());
    emit(&mut c, json!({"type":"response.create"})).await;
    let warmup = until(&mut c, "response.done").await;
    assert_eq!(warmup.last().unwrap()["response"]["status"], "completed");
    assert!(backend.turns()[0].items.is_empty());
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0u8;4800])}),
    )
    .await;
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    // Any auto speech/response events would appear ahead of this explicit commit.
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.committed");
    let added = recv(&mut c).await;
    assert_eq!(added["type"], "conversation.item.added");
    assert_eq!(added["item"]["content"][0]["type"], "input_audio");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.done");
    create(&mut c, user("pipecat_text", "hello"), Value::Null, false).await;
    emit(&mut c, json!({"type":"response.create"})).await;
    let response = until(&mut c, "response.done").await;
    assert_eq!(response.last().unwrap()["response"]["status"], "completed");
    assert_eq!(backend.turns().len(), 2);
}

#[tokio::test(start_paused = true)]
async fn session_update_cancels_old_idle_deadline_without_committing() {
    tokio::time::resume();
    for turn_detection in [json!({"idle_timeout_ms":null}), Value::Null] {
        let s = server(Arc::new(Scripted::default())).await;
        let mut c = connect(&s, false).await;
        emit(&mut c,json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":{"idle_timeout_ms":6000,"create_response":false}}}}})).await;
        assert_eq!(recv(&mut c).await["type"], "session.updated");
        emit(
            &mut c,
            json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0u8;4800])}),
        )
        .await;
        emit(&mut c,json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":turn_detection}}}})).await;
        assert_eq!(recv(&mut c).await["type"], "session.updated");
        tokio::time::pause();
        tokio::time::advance(std::time::Duration::from_millis(6200)).await;
        tokio::time::resume();
        // A stale timeout would precede this explicit commit and consume the buffer.
        emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
        assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.committed");
        let added = recv(&mut c).await;
        assert_eq!(added["type"], "conversation.item.added");
        assert_eq!(
            STANDARD
                .decode(added["item"]["content"][0]["audio"].as_str().unwrap())
                .unwrap()
                .len(),
            4800
        );
        assert_eq!(recv(&mut c).await["type"], "conversation.item.done");
    }
}

#[tokio::test]
async fn session_update_rearms_changed_idle_timeout() {
    let gateway = Arc::new(Gateway::new(
        Arc::new(Scripted::default()),
        ModelMap::single("served-model"),
    ));
    let session = gateway.sessions.create("sess");
    let mut c = Connection {
        gateway,
        session,
        session_id: "sess".into(),
        config: protocol::defaults("served-model", false, false),
        beta: false,
        transcription: false,
        conversation_id: "conv_test".into(),
        tape: Default::default(),
        audio: Default::default(),
        active: None,
        cancel: None,
        idle: None,
        usage: None,
        turn_usage: None,
        next_generation_id: 0,
        transcriptions: Default::default(),
        transcription_states: Default::default(),
        pending_vad_commits: Default::default(),
        pending_response: None,
        poll_cursor: 0,
    };
    for ms in [6000, 30000, 6000] {
        let before = tokio::time::Instant::now();
        c.client(&json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":{"idle_timeout_ms":ms}}}}})).await.unwrap();
        let after = tokio::time::Instant::now();
        let deadline = c.idle.unwrap();
        assert!(deadline >= before + std::time::Duration::from_millis(ms));
        assert!(deadline <= after + std::time::Duration::from_millis(ms));
    }
}

#[tokio::test]
async fn usage_connection_and_turn_rows_are_independent() {
    let backend = Scripted::new(vec![vec![TurnEvent::TextDelta {text:"hello".into()},
        TurnEvent::Usage {usage: Usage {input_tokens:7,output_tokens:2,..Default::default()}},
        TurnEvent::Done {stop:StopReason::EndTurn}]]);
    let sink = Arc::new(crate::usage::tests::Sink::default());
    let s = server_with_usage(Arc::new(backend.clone()),Some(sink.clone())).await;
    let mut c = connect(&s,false).await;
    create(&mut c,user("u","hello"),Value::Null,false).await;
    emit(&mut c,json!({"type":"response.create"})).await;
    until(&mut c,"response.done").await;
    backend.seen.lock().unwrap().clear();
    tokio::time::timeout(std::time::Duration::from_secs(30),async {
        loop {
            if sink.0.lock().unwrap().iter().any(|r| r.protocol == "realtime") {break;}
            tokio::task::yield_now().await;
        }
    }).await.unwrap();
    let rows = sink.0.lock().unwrap();
    let row = rows.iter().find(|r| r.protocol == "realtime").unwrap();
    assert_eq!(row.tokens_in,Some(7));
    assert_eq!(row.tokens_out,Some(2));
    assert_eq!(row.outcome,"ok");
    assert_eq!(row.session_source.as_deref(),Some("explicit"));
    assert_eq!(row.stop_reason.as_deref(),Some("end_turn"));
    drop(rows);
    c.close(None).await.unwrap();
}

#[tokio::test]
async fn full_log_records_each_realtime_turn() {
    let backend = Scripted::new(vec![vec![TurnEvent::TextDelta {text:"hello".into()}, TurnEvent::Done {stop:StopReason::EndTurn}]]);
    let (sink, tape) = crate::usage::tests::logging_sink();
    let s = server_with_usage(Arc::new(backend.clone()), Some(sink)).await;
    let mut c = connect(&s, false).await;
    create(&mut c, user("u", "what time is it"), Value::Null, false).await;
    emit(&mut c, json!({"type":"response.create"})).await;
    until(&mut c, "response.done").await;
    backend.seen.lock().unwrap().clear();
    tokio::time::timeout(std::time::Duration::from_secs(30), async {
        loop {
            backend.seen.lock().unwrap().clear();
            if !tape.0.lock().unwrap().is_empty() { break; }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
    }).await.unwrap();
    let request = tape.request(0);
    assert_eq!(request["type"], "realtime.turn");
    assert!(request["items"].to_string().contains("what time is it"));
    assert!(tape.response_text(0).contains("hello"));
    assert_eq!(tape.0.lock().unwrap()[0].meta.protocol, "realtime");
    c.close(None).await.unwrap();
}

async fn server_with_audio(
    backend: Arc<dyn Backend>,
    transcriber: Option<Arc<dyn audio::Transcriber>>,
    synthesizer: Option<Arc<dyn audio::Synthesizer>>,
) -> Server {
    let mut gw = Gateway::new(backend, ModelMap::single("served-model"));
    if let Some(t) = transcriber {
        gw = gw.with_transcriber(t);
    }
    if let Some(s) = synthesizer {
        gw = gw.with_synthesizer(s);
    }
    let gateway = Arc::new(gw);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!(
        "ws://{}/v1/realtime?model=served-model",
        listener.local_addr().unwrap()
    );
    let router = super::super::router(gateway.clone());
    let task = tokio::spawn(async move {
        axum::serve(listener, router).tcp_nodelay(true).await.unwrap();
    });
    Server { url, task, gateway }
}

fn sine_pcm16_dbfs(dbfs: f64, duration_ms: usize) -> Vec<u8> {
    let rms = 10f64.powf(dbfs / 20.0);
    let peak = (rms * std::f64::consts::SQRT_2 * 32768.0).min(32767.0);
    let n_samples = duration_ms * 24;
    let mut out = Vec::with_capacity(n_samples * 2);
    for i in 0..n_samples {
        let t = i as f64 / 24_000.0;
        let sample = (peak * (2.0 * std::f64::consts::PI * 440.0 * t).sin()).round() as i16;
        out.extend_from_slice(&sample.to_le_bytes());
    }
    out
}

#[tokio::test]
async fn ws_calibrated_vad_and_300s_buffer_cap_enforced_over_websocket() {
    let mut backend = Scripted::default();
    backend.capabilities.audio_in = true;
    let s = server(Arc::new(backend)).await;
    let mut c = connect(&s, false).await;

    // Default threshold = 0.5 (-36 dBFS): silence (-50 dBFS) must NOT trigger speech,
    // conversational speech (-26 dBFS) followed by silence MUST trigger speech_started/stopped.
    emit(
        &mut c,
        json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"server_vad","prefix_padding_ms":20,"silence_duration_ms":40,"create_response":false}}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // Append quiet room noise (-50 dBFS) — no VAD events; follow with conversational speech (-26 dBFS) + silence.
    let quiet = sine_pcm16_dbfs(-50.0, 120);
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(&quiet)}),
    )
    .await;
    let spoken = [sine_pcm16_dbfs(-26.0, 120), sine_pcm16_dbfs(-50.0, 60)].concat();
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(&spoken)}),
    )
    .await;
    let started = recv(&mut c).await;
    assert_eq!(started["type"], "input_audio_buffer.speech_started");
    let stopped = recv(&mut c).await;
    assert_eq!(stopped["type"], "input_audio_buffer.speech_stopped");
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.committed");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.added");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.done");

    // Clear trailing silence prefix buffer before switching input audio format to G.711.
    emit(&mut c, json!({"type":"input_audio_buffer.clear"})).await;
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.cleared");

    // G.711 300 s cap (2,400,000 B): overflow returns structured error code AND retains buffer.
    emit(
        &mut c,
        json!({"type":"session.update","session":{"audio":{"input":{"format":{"type":"audio/pcmu"},"turn_detection":null}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    let half_g711 = vec![0x7fu8; audio::MAX_G711_BYTES / 2];
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(&half_g711)}),
    )
    .await;
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(&half_g711)}),
    )
    .await;
    // Exceed by 1 byte.
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","event_id":"g711_over","audio":STANDARD.encode([0x7fu8])}),
    )
    .await;
    let err = recv(&mut c).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["code"], audio::AUDIO_BUFFER_LIMIT_EXCEEDED);
    assert_eq!(err["error"]["event_id"], "g711_over");

    // Accumulated 300 s buffer is still intact and can be committed cleanly!
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.committed");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.added");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.done");

    // conversation.item.create with oversized G.711 audio also returns audio_buffer_limit_exceeded.
    let over_g711 = vec![0x7fu8; audio::MAX_G711_BYTES + 1];
    emit(
        &mut c,
        json!({"type":"conversation.item.create","event_id":"item_over","item":{"type":"message","role":"user","content":[{"type":"input_audio","audio":STANDARD.encode(&over_g711)}]}}),
    )
    .await;
    let err = recv(&mut c).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["code"], audio::AUDIO_BUFFER_LIMIT_EXCEEDED);
    assert_eq!(err["error"]["event_id"], "item_over");

    // PCM16 300 s cap (14,400,000 B): fill in 4 chunks, overflow by 2 bytes, retain & clear.
    emit(
        &mut c,
        json!({"type":"session.update","session":{"audio":{"input":{"format":{"type":"audio/pcm","rate":24000},"turn_detection":null}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");
    let quarter_pcm = vec![0u8; audio::MAX_PCM16_BYTES / 4];
    let quarter_b64 = STANDARD.encode(&quarter_pcm);
    for _ in 0..4 {
        emit(
            &mut c,
            json!({"type":"input_audio_buffer.append","audio":quarter_b64}),
        )
        .await;
    }
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","event_id":"pcm_over","audio":STANDARD.encode([0u8, 0u8])}),
    )
    .await;
    let err = recv(&mut c).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["code"], audio::AUDIO_BUFFER_LIMIT_EXCEEDED);
    assert_eq!(err["error"]["event_id"], "pcm_over");
    emit(&mut c, json!({"type":"input_audio_buffer.clear"})).await;
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.cleared");
}

#[tokio::test]
async fn streaming_asr_delivers_delta_before_completion_and_gates_dependent_response() {
    struct GatedTranscriber {
        gate: Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>>,
    }
    impl audio::Transcriber for GatedTranscriber {
        fn transcribe_stream(
            &self,
            _req: audio::TranscriptionRequest,
        ) -> BoxFuture<'static, Result<audio::TranscriptStream, GatewayError>> {
            let rx = self.gate.lock().unwrap().take().unwrap();
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    yield audio::TranscriptEvent::Delta("hello ".into());
                    let _ = rx.await;
                    yield audio::TranscriptEvent::Delta("world".into());
                    yield audio::TranscriptEvent::Completed {
                        text: "hello world".into(),
                        language: Some("en".into()),
                        truncated: false,
                    };
                };
                Ok(Box::pin(s) as audio::TranscriptStream)
            })
        }
    }

    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    let transcriber = Arc::new(GatedTranscriber {
        gate: Arc::new(std::sync::Mutex::new(Some(release_rx))),
    });
    let backend = Scripted::new(vec![vec![
        TurnEvent::TextDelta {
            text: "hi back".into(),
        },
        TurnEvent::Done {
            stop: StopReason::EndTurn,
        },
    ]]);
    let s = server_with_audio(Arc::new(backend.clone()), Some(transcriber), None).await;
    let mut c = connect(&s, false).await;

    emit(
        &mut c,
        json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":{"type":"server_vad","prefix_padding_ms":20,"silence_duration_ms":30,"create_response":true},"transcription":{"model":"qwen3-asr"}}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // Feed speech + silence -> VAD commits and queues PendingResponse without blocking socket.
    let clip = [sine_pcm16_dbfs(-24.0, 100), sine_pcm16_dbfs(-55.0, 40)].concat();
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(&clip)}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.speech_started");
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.speech_stopped");
    let committed = recv(&mut c).await;
    assert_eq!(committed["type"], "input_audio_buffer.committed");
    let item_id = committed["item_id"].as_str().unwrap().to_owned();
    assert_eq!(recv(&mut c).await["type"], "conversation.item.added");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.done");

    // Prove .delta arrives LIVE over WebSocket BEFORE completion gate is released!
    let delta1 = recv(&mut c).await;
    assert_eq!(
        delta1["type"],
        "conversation.item.input_audio_transcription.delta"
    );
    assert_eq!(delta1["item_id"], item_id);
    assert_eq!(delta1["delta"], "hello ");

    // Socket stays non-blocking while ASR is in flight: retrieve succeeds with transcript: null.
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":item_id}),
    )
    .await;
    let mid = recv(&mut c).await;
    assert_eq!(mid["type"], "conversation.item.retrieved");
    assert!(mid["item"]["content"][0]["transcript"].is_null());

    // Release completion -> second delta, completed, then gated PendingResponse launches!
    release_tx.send(()).unwrap();
    let delta2 = recv(&mut c).await;
    assert_eq!(
        delta2["type"],
        "conversation.item.input_audio_transcription.delta"
    );
    assert_eq!(delta2["delta"], "world");
    let completed = recv(&mut c).await;
    assert_eq!(
        completed["type"],
        "conversation.item.input_audio_transcription.completed"
    );
    assert_eq!(completed["transcript"], "hello world");

    let events = until(&mut c, "response.done").await;
    assert_eq!(events.last().unwrap()["response"]["status"], "completed");
    assert_eq!(
        events.last().unwrap()["response"]["output"][0]["content"][0]["text"],
        "hi back"
    );
    // Primary text-only backend received substituted Part::Text("hello world"), never Part::Audio.
    assert_eq!(
        backend.turns()[0].items,
        vec![Item::Message {
            role: Role::User,
            content: vec![Part::text("hello world")],
        }]
    );

    // Retrieve now shows populated transcript in wire_item!
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":item_id}),
    )
    .await;
    let after = recv(&mut c).await;
    assert_eq!(after["item"]["content"][0]["transcript"], "hello world");
}

#[tokio::test]
async fn failed_audio_isolation_explicit_ref_failure_and_same_session_recovery() {
    struct FailFirstTranscriber {
        calls: Arc<std::sync::atomic::AtomicUsize>,
        first_gate: Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>>,
    }
    impl audio::Transcriber for FailFirstTranscriber {
        fn transcribe_stream(
            &self,
            _req: audio::TranscriptionRequest,
        ) -> BoxFuture<'static, Result<audio::TranscriptStream, GatewayError>> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let gate = if n == 0 {
                self.first_gate.lock().unwrap().take()
            } else {
                None
            };
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    if let Some(rx) = gate {
                        let _ = rx.await;
                    }
                    if n == 0 {
                        Err(GatewayError::new(ErrorKind::Overloaded, "asr sidecar failed")
                            .with_code("sidecar_unavailable"))?;
                    } else {
                        yield audio::TranscriptEvent::Completed {
                            text: "healthy utterance".into(),
                            language: Some("en".into()),
                            truncated: false,
                        };
                    }
                };
                Ok(Box::pin(s) as audio::TranscriptStream)
            })
        }
    }

    let (fail_tx, fail_rx) = tokio::sync::oneshot::channel();
    let transcriber = Arc::new(FailFirstTranscriber {
        calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        first_gate: Arc::new(std::sync::Mutex::new(Some(fail_rx))),
    });
    let backend = Scripted::new(vec![
        vec![
            TurnEvent::TextDelta {
                text: "text reply".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "audio reply".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
    ]);
    let s = server_with_audio(Arc::new(backend.clone()), Some(transcriber), None).await;
    let mut c = connect(&s, false).await;
    emit(
        &mut c,
        json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":null,"transcription":{"model":"qwen3-asr"}}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // Commit audio item 1 (still pending) and send response.create depending on it.
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0u8; 4800])}),
    )
    .await;
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    let committed = recv(&mut c).await;
    let failed_id = committed["item_id"].as_str().unwrap().to_owned();
    assert_eq!(recv(&mut c).await["type"], "conversation.item.added");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.done");

    emit(&mut c, json!({"type":"response.create"})).await;
    // TCP ordering fence: retrieve proves serve() already processed response.create
    // and queued PendingResponse without blocking the WS loop before releasing failure!
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":failed_id}),
    )
    .await;
    let pending_ret = recv(&mut c).await;
    assert_eq!(pending_ret["type"], "conversation.item.retrieved");
    assert_eq!(pending_ret["item"]["id"], failed_id);
    // Release ASR failure -> emits .failed AND fails dependent PendingResponse!
    fail_tx.send(()).unwrap();
    let failed_ev = recv(&mut c).await;
    assert_eq!(
        failed_ev["type"],
        "conversation.item.input_audio_transcription.failed"
    );
    assert_eq!(failed_ev["item_id"], failed_id);
    assert_eq!(failed_ev["error"]["code"], "sidecar_unavailable");

    let dep_events = until(&mut c, "response.done").await;
    assert_eq!(dep_events.last().unwrap()["response"]["status"], "failed");
    assert_eq!(
        dep_events.last().unwrap()["response"]["status_details"]["error"]["code"],
        "sidecar_unavailable"
    );

    // Failed item stays visible to conversation.item.retrieve!
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":failed_id}),
    )
    .await;
    let retrieved = recv(&mut c).await;
    assert_eq!(retrieved["type"], "conversation.item.retrieved");
    assert_eq!(retrieved["item"]["id"], failed_id);
    assert!(retrieved["item"]["content"][0]["transcript"].is_null());

    // Explicit item_reference to the failed audio item MUST fail!
    emit(
        &mut c,
        json!({"type":"response.create","response":{"conversation":"none","input":[{"type":"item_reference","id":failed_id}]}}),
    )
    .await;
    let ref_events = until(&mut c, "response.done").await;
    assert_eq!(ref_events.last().unwrap()["response"]["status"], "failed");
    assert_eq!(
        ref_events.last().unwrap()["response"]["status_details"]["error"]["code"],
        "sidecar_unavailable"
    );

    // Same-session recovery (healthy text turn): implicit history OMITS failed_id!
    create(&mut c, user("ok_text", "hello anyway"), Value::Null, false).await;
    emit(&mut c, json!({"type":"response.create"})).await;
    let ok_events = until(&mut c, "response.done").await;
    assert_eq!(ok_events.last().unwrap()["response"]["status"], "completed");
    assert_eq!(
        backend.turns()[0].items,
        vec![Item::Message {
            role: Role::User,
            content: vec![Part::text("hello anyway")],
        }]
    );

    // Same-session recovery (healthy audio turn): implicit history still omits failed_id!
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0u8; 4800])}),
    )
    .await;
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    until(&mut c, "conversation.item.input_audio_transcription.completed").await;
    emit(&mut c, json!({"type":"response.create"})).await;
    let ok_audio = until(&mut c, "response.done").await;
    assert_eq!(ok_audio.last().unwrap()["response"]["status"], "completed");
    let last_items = &backend.turns()[1].items;
    assert_eq!(last_items.len(), 3);
    assert_eq!(
        last_items[2],
        Item::Message {
            role: Role::User,
            content: vec![Part::text("healthy utterance")],
        }
    );
}

#[tokio::test]
async fn asr_cancellation_on_delete_response_cancel_disconnect_and_audio_in_passthrough() {
    struct CancelTrackingTranscriber {
        events: Arc<std::sync::Mutex<Vec<Arc<std::sync::atomic::AtomicBool>>>>,
        dropped: Arc<std::sync::atomic::AtomicUsize>,
    }
    struct CancelDropGuard(Arc<std::sync::atomic::AtomicUsize>);
    impl Drop for CancelDropGuard {
        fn drop(&mut self) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    impl audio::Transcriber for CancelTrackingTranscriber {
        fn transcribe_stream(
            &self,
            mut req: audio::TranscriptionRequest,
        ) -> BoxFuture<'static, Result<audio::TranscriptStream, GatewayError>> {
            let saw_cancel = Arc::new(std::sync::atomic::AtomicBool::new(false));
            self.events.lock().unwrap().push(saw_cancel.clone());
            let dropped = self.dropped.clone();
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    let _guard = CancelDropGuard(dropped);
                    if *req.cancel.borrow() || req.cancel.changed().await.is_ok() {
                        saw_cancel.store(true, std::sync::atomic::Ordering::SeqCst);
                    }
                    std::future::pending::<()>().await;
                    #[allow(unreachable_code)]
                    {
                        yield audio::TranscriptEvent::Delta(String::new());
                    }
                };
                Ok(Box::pin(s) as audio::TranscriptStream)
            })
        }
    }

    let flags = Arc::new(std::sync::Mutex::new(Vec::new()));
    let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let transcriber = Arc::new(CancelTrackingTranscriber {
        events: flags.clone(),
        dropped: dropped.clone(),
    });
    let s = server_with_audio(Arc::new(Scripted::default()), Some(transcriber), None).await;
    let mut c = connect(&s, false).await;
    emit(
        &mut c,
        json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":null,"transcription":{"model":"qwen3-asr"}}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // 1) Cancellation via conversation.item.delete
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0u8; 4800])}),
    )
    .await;
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    let committed = recv(&mut c).await;
    let del_id = committed["item_id"].as_str().unwrap().to_owned();
    assert_eq!(recv(&mut c).await["type"], "conversation.item.added");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.done");
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while flags.lock().unwrap().len() < 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    emit(
        &mut c,
        json!({"type":"conversation.item.delete","item_id":del_id}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "conversation.item.deleted");
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while dropped.load(std::sync::atomic::Ordering::SeqCst) < 1 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    // 2) Cancellation via response.cancel on queued PendingResponse cancels ONLY the
    // response wait; the stored item's transcription keeps running until socket disconnect.
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0u8; 4800])}),
    )
    .await;
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.committed");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.added");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.done");
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while flags.lock().unwrap().len() < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    emit(&mut c, json!({"type":"response.create"})).await;
    emit(&mut c, json!({"type":"response.cancel"})).await;
    let cancel_events = until(&mut c, "response.done").await;
    assert_eq!(
        cancel_events.last().unwrap()["response"]["status"],
        "cancelled"
    );
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    assert_eq!(
        dropped.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "response.cancel must not abort stored item's ongoing transcription"
    );

    // 3) Cancellation via socket disconnect cleans up all surviving transcriptions (items 2 and 3)
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0u8; 4800])}),
    )
    .await;
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.committed");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.added");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.done");
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while flags.lock().unwrap().len() < 3 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    c.close(None).await.unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while dropped.load(std::sync::atomic::Ordering::SeqCst) < 3 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    // 4) caps.audio_in == true preserves native Part::Audio verbatim even with Transcriber configured!
    struct QuickTranscriber;
    impl audio::Transcriber for QuickTranscriber {
        fn transcribe_stream(
            &self,
            _req: audio::TranscriptionRequest,
        ) -> BoxFuture<'static, Result<audio::TranscriptStream, GatewayError>> {
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    yield audio::TranscriptEvent::Completed {
                        text: "transcribed text".into(),
                        language: Some("en".into()),
                        truncated: false,
                    };
                };
                Ok(Box::pin(s) as audio::TranscriptStream)
            })
        }
    }
    let mut audio_backend = Scripted::new(vec![vec![
        TurnEvent::TextDelta {
            text: "heard natively".into(),
        },
        TurnEvent::Done {
            stop: StopReason::EndTurn,
        },
    ]]);
    audio_backend.capabilities.audio_in = true;
    let s2 = server_with_audio(
        Arc::new(audio_backend.clone()),
        Some(Arc::new(QuickTranscriber)),
        None,
    )
    .await;
    let mut c2 = connect(&s2, false).await;
    emit(
        &mut c2,
        json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":null,"transcription":{"model":"qwen3-asr"}}}}}),
    )
    .await;
    assert_eq!(recv(&mut c2).await["type"], "session.updated");
    let raw_audio = vec![0x11u8; 4800];
    emit(
        &mut c2,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(&raw_audio)}),
    )
    .await;
    emit(&mut c2, json!({"type":"input_audio_buffer.commit"})).await;
    until(&mut c2, "conversation.item.input_audio_transcription.completed").await;
    emit(&mut c2, json!({"type":"response.create"})).await;
    let resp = until(&mut c2, "response.done").await;
    assert_eq!(resp.last().unwrap()["response"]["status"], "completed");
    match &audio_backend.turns()[0].items[0] {
        Item::Message {
            role: Role::User,
            content,
        } => match &content[0] {
            Part::Audio {
                format,
                data,
                transcript,
            } => {
                assert_eq!(format, "pcm16");
                assert_eq!(STANDARD.decode(data).unwrap(), raw_audio);
                assert_eq!(transcript.as_deref(), Some("transcribed text"));
            }
            other => panic!("expected native Part::Audio preserved verbatim, got {other:?}"),
        },
        other => panic!("unexpected item {other:?}"),
    }
}

#[tokio::test]
async fn tts_delayed_chunk_crossing_into_next_turn_is_discarded() {
    // Simulates a single-stream sidecar queue where a delayed chunk tagged with gen G
    // arrives onto gen G+1's audio stream after VAD barge-in!
    struct SharedQueueSynth {
        gen_tx: Arc<std::sync::Mutex<Vec<u64>>>,
        turn2_started: Arc<tokio::sync::Notify>,
        stale_release: Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>>,
    }
    impl audio::Synthesizer for SharedQueueSynth {
        fn synthesize_stream(
            &self,
            req: audio::SynthesisRequest,
            mut text_rx: tokio::sync::mpsc::Receiver<String>,
            mut cancel: tokio::sync::watch::Receiver<bool>,
        ) -> BoxFuture<'static, Result<audio::AudioChunkStream, GatewayError>> {
            let mut gens = self.gen_tx.lock().unwrap();
            let call_idx = gens.len();
            let prev_gen = gens.first().copied().unwrap_or(req.generation_id);
            gens.push(req.generation_id);
            let turn2_started = self.turn2_started.clone();
            let stale_release = if call_idx == 1 {
                self.stale_release.lock().unwrap().take()
            } else {
                None
            };
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    if call_idx == 0 {
                        // Drain first delta, emit gen G chunk 0, then wait for barge-in cancel.
                        let _ = text_rx.recv().await;
                        yield audio::AudioChunk {
                            generation_id: req.generation_id,
                            seq: 0,
                            bytes: b"TURN1_A!".to_vec(),
                            duration_ms: 10,
                        };
                        while !*cancel.borrow() {
                            if cancel.changed().await.is_err() {
                                break;
                            }
                        }
                    } else {
                        // Drain all text to EOF.
                        while text_rx.recv().await.is_some() {}
                        turn2_started.notify_one();
                        if let Some(rx) = stale_release {
                            let _ = rx.await;
                        }
                        // Late chunk from gen G crosses into gen G+1 stream!
                        yield audio::AudioChunk {
                            generation_id: prev_gen,
                            seq: 1,
                            bytes: b"STALE_G!".to_vec(),
                            duration_ms: 10,
                        };
                        // Genuine chunk for gen G+1.
                        yield audio::AudioChunk {
                            generation_id: req.generation_id,
                            seq: 0,
                            bytes: b"TURN2_OK".to_vec(),
                            duration_ms: 10,
                        };
                    }
                };
                Ok(Box::pin(s) as audio::AudioChunkStream)
            })
        }
    }

    let gens = Arc::new(std::sync::Mutex::new(Vec::new()));
    let turn2_started = Arc::new(tokio::sync::Notify::new());
    let (stale_tx, stale_rx) = tokio::sync::oneshot::channel();
    let synth = Arc::new(SharedQueueSynth {
        gen_tx: gens.clone(),
        turn2_started: turn2_started.clone(),
        stale_release: Arc::new(std::sync::Mutex::new(Some(stale_rx))),
    });
    struct QuickAsr;
    impl audio::Transcriber for QuickAsr {
        fn transcribe_stream(
            &self,
            _req: audio::TranscriptionRequest,
        ) -> BoxFuture<'static, Result<audio::TranscriptStream, GatewayError>> {
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    yield audio::TranscriptEvent::Completed {
                        text: "barge in".into(),
                        language: Some("en".into()),
                        truncated: false,
                    };
                };
                Ok(Box::pin(s) as audio::TranscriptStream)
            })
        }
    }
    let backend = Scripted::new(vec![
        vec![
            TurnEvent::TextDelta {
                text: "first turn".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "second turn".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
    ]);
    let s = server_with_audio(Arc::new(backend), Some(Arc::new(QuickAsr)), Some(synth)).await;
    let mut c = connect(&s, false).await;

    emit(
        &mut c,
        json!({"type":"session.update","session":{"output_modalities":["audio"],"audio":{"input":{"turn_detection":{"type":"server_vad","prefix_padding_ms":20,"silence_duration_ms":30,"create_response":true,"interrupt_response":true},"transcription":{"model":"qwen3-asr"}}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // Start Turn 1 and wait for its first audio delta.
    emit(&mut c, json!({"type":"response.create"})).await;
    let t1 = until(&mut c, "response.output_audio.delta").await;
    assert_eq!(
        STANDARD
            .decode(t1.last().unwrap()["delta"].as_str().unwrap())
            .unwrap(),
        b"TURN1_A!"
    );

    // VAD barge-in speech interrupts Turn 1 and starts Turn 2 (gen G+1).
    let barge = [sine_pcm16_dbfs(-22.0, 80), sine_pcm16_dbfs(-55.0, 40)].concat();
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(&barge)}),
    )
    .await;
    // Turn 1 gets cancelled on speech_started.
    let cancel_ev = until(&mut c, "response.done").await;
    assert_eq!(cancel_ev.last().unwrap()["response"]["status"], "cancelled");

    // Wait for Turn 2 to start synthesizing, then release the stale gen-G chunk!
    tokio::time::timeout(std::time::Duration::from_secs(5), turn2_started.notified())
        .await
        .unwrap();
    stale_tx.send(()).unwrap();

    let t2_events = until(&mut c, "response.done").await;
    let audio_deltas: Vec<Vec<u8>> = t2_events
        .iter()
        .filter(|e| e["type"] == "response.output_audio.delta")
        .map(|e| STANDARD.decode(e["delta"].as_str().unwrap()).unwrap())
        .collect();
    assert_eq!(
        audio_deltas,
        vec![b"TURN2_OK".to_vec()],
        "0 bytes from stale gen G may leak onto WS!"
    );
    let stored = STANDARD
        .decode(
            t2_events.last().unwrap()["response"]["output"][0]["content"][0]["audio"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
    assert_eq!(stored, b"TURN2_OK");
    let seen_gens = gens.lock().unwrap();
    assert_eq!(seen_gens.len(), 2);
    assert!(
        seen_gens[1] > seen_gens[0],
        "generation_id must strictly increase across barge-in: {seen_gens:?}"
    );
}

#[tokio::test]
async fn tts_delayed_response_done_waits_for_audio_eof_in_ga_and_beta() {
    for beta in [false, true] {
        struct DelayedAudioSynth {
            eof_seen: Arc<tokio::sync::Notify>,
            release: Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>>,
        }
        impl audio::Synthesizer for DelayedAudioSynth {
            fn synthesize_stream(
                &self,
                req: audio::SynthesisRequest,
                mut text_rx: tokio::sync::mpsc::Receiver<String>,
                _cancel: tokio::sync::watch::Receiver<bool>,
            ) -> BoxFuture<'static, Result<audio::AudioChunkStream, GatewayError>> {
                let eof_seen = self.eof_seen.clone();
                let release = self.release.lock().unwrap().take().unwrap();
                Box::pin(async move {
                    let s = async_stream::try_stream! {
                        let mut combined = String::new();
                        while let Some(part) = text_rx.recv().await {
                            combined.push_str(&part);
                        }
                        assert_eq!(combined, "Hello voice");
                        eof_seen.notify_one();
                        let _ = release.await;
                        yield audio::AudioChunk {
                            generation_id: req.generation_id,
                            seq: 0,
                            bytes: vec![0x22u8; 4800],
                            duration_ms: 100,
                        };
                    };
                    Ok(Box::pin(s) as audio::AudioChunkStream)
                })
            }
        }

        let eof_seen = Arc::new(tokio::sync::Notify::new());
        let (release_tx, release_rx) = tokio::sync::oneshot::channel();
        let synth = Arc::new(DelayedAudioSynth {
            eof_seen: eof_seen.clone(),
            release: Arc::new(std::sync::Mutex::new(Some(release_rx))),
        });
        let backend = Scripted::new(vec![vec![
            TurnEvent::TextDelta {
                text: "Hello ".into(),
            },
            TurnEvent::TextDelta {
                text: "voice".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ]]);
        let s = server_with_audio(Arc::new(backend), None, Some(synth)).await;
        let mut c = connect(&s, beta).await;
        let update = if beta {
            json!({"type":"session.update","session":{"modalities":["text","audio"],"turn_detection":null}})
        } else {
            json!({"type":"session.update","session":{"output_modalities":["audio"],"audio":{"input":{"turn_detection":null}}}})
        };
        emit(&mut c, update).await;
        assert_eq!(recv(&mut c).await["type"], "session.updated");

        emit(&mut c, json!({"type":"response.create"})).await;
        // Wait until LLM has completely finished and text_rx observed EOF!
        tokio::time::timeout(std::time::Duration::from_secs(5), eof_seen.notified())
            .await
            .unwrap();
        // Drain transcript deltas that arrived; prove response.done has NOT arrived yet!
        let transcript_delta_kind = if beta {
            "response.audio_transcript.delta"
        } else {
            "response.output_audio_transcript.delta"
        };
        let pre = until(&mut c, transcript_delta_kind).await;
        assert!(!pre.iter().any(|e| e["type"] == "response.done"));
        let second = recv(&mut c).await;
        assert_eq!(second["type"], transcript_delta_kind);
        assert!(
            tokio::time::timeout(std::time::Duration::from_millis(80), c.next())
                .await
                .is_err(),
            "response.done MUST NOT arrive before tts_rx EOF (beta={beta})"
        );

        // Now release TTS final audio chunk + EOF.
        release_tx.send(()).unwrap();
        let post = until(&mut c, "response.done").await;
        let kinds: Vec<&str> = post.iter().map(|e| e["type"].as_str().unwrap()).collect();
        let audio_delta = if beta {
            "response.audio.delta"
        } else {
            "response.output_audio.delta"
        };
        let audio_done = if beta {
            "response.audio.done"
        } else {
            "response.output_audio.done"
        };
        let transcript_done = if beta {
            "response.audio_transcript.done"
        } else {
            "response.output_audio_transcript.done"
        };
        let idx_delta = kinds.iter().position(|k| *k == audio_delta).unwrap();
        let idx_tdone = kinds.iter().position(|k| *k == transcript_done).unwrap();
        let idx_adone = kinds.iter().position(|k| *k == audio_done).unwrap();
        let idx_rdone = kinds.iter().position(|k| *k == "response.done").unwrap();
        assert!(idx_delta < idx_adone);
        assert!(idx_tdone < idx_rdone);
        assert!(idx_adone < idx_rdone);
        let done_resp = &post.last().unwrap()["response"];
        assert_eq!(done_resp["status"], "completed");
        assert_eq!(
            done_resp["output"][0]["content"][0]["type"],
            if beta { "audio" } else { "output_audio" }
        );
        assert_eq!(
            done_resp["output"][0]["content"][0]["transcript"],
            "Hello voice"
        );
    }
}

#[tokio::test]
async fn tts_truncate_validate_before_cancel_active_older_and_turn2_text_only_primary() {
    struct TwoChunkSynth {
        gates: Arc<std::sync::Mutex<Vec<tokio::sync::oneshot::Receiver<()>>>>,
        cancels: Arc<std::sync::Mutex<Vec<tokio::sync::watch::Receiver<bool>>>>,
    }
    impl audio::Synthesizer for TwoChunkSynth {
        fn synthesize_stream(
            &self,
            req: audio::SynthesisRequest,
            mut text_rx: tokio::sync::mpsc::Receiver<String>,
            cancel: tokio::sync::watch::Receiver<bool>,
        ) -> BoxFuture<'static, Result<audio::AudioChunkStream, GatewayError>> {
            let gate = self.gates.lock().unwrap().remove(0);
            self.cancels.lock().unwrap().push(cancel.clone());
            let first_len = if req.generation_id >= 3 { 9600 } else { 4800 };
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    while text_rx.recv().await.is_some() {}
                    yield audio::AudioChunk {
                        generation_id: req.generation_id,
                        seq: 0,
                        bytes: vec![0x33u8; first_len],
                        duration_ms: (first_len / 48) as u32,
                    };
                    let mut c = cancel.clone();
                    tokio::select! {
                        biased;
                        _ = wait_cancelled(&mut c) => return,
                        _ = gate => {}
                    }
                    yield audio::AudioChunk {
                        generation_id: req.generation_id,
                        seq: 1,
                        bytes: vec![0x44u8; 4800],
                        duration_ms: 100,
                    };
                };
                Ok(Box::pin(s) as audio::AudioChunkStream)
            })
        }
    }

    let (g1_tx, g1_rx) = tokio::sync::oneshot::channel();
    let (g2_tx, g2_rx) = tokio::sync::oneshot::channel();
    let (_g3_tx, g3_rx) = tokio::sync::oneshot::channel();
    let (g4_tx, g4_rx) = tokio::sync::oneshot::channel();
    let cancels = Arc::new(std::sync::Mutex::new(Vec::new()));
    let synth = Arc::new(TwoChunkSynth {
        gates: Arc::new(std::sync::Mutex::new(vec![g1_rx, g2_rx, g3_rx, g4_rx])),
        cancels: cancels.clone(),
    });
    // Text-only primary backend (caps.audio_in == false)!
    let backend = Scripted::new(vec![
        vec![
            TurnEvent::TextDelta {
                text: "Hello world!".into(), // 12 chars
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "Second reply".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "0123456789".into(), // 10 chars
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "Final turn".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
    ]);
    assert!(!backend.capabilities().audio_in);
    let s = server_with_audio(Arc::new(backend.clone()), None, Some(synth)).await;
    let mut c = connect(&s, false).await;
    emit(
        &mut c,
        json!({"type":"session.update","session":{"output_modalities":["audio"],"audio":{"input":{"turn_detection":null}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // --- Turn 1: Out-of-range active-item truncate MUST error AND leave TTS streaming intact! ---
    create(&mut c, user("u1", "hi"), Value::Null, false).await;
    emit(&mut c, json!({"type":"response.create"})).await;
    let chunk1 = until(&mut c, "response.output_audio.delta").await;
    let item1_id = chunk1.last().unwrap()["item_id"].as_str().unwrap().to_owned();
    // Only 100 ms (4800 B) streamed so far -> audio_end_ms: 150 is out of range!
    emit(
        &mut c,
        json!({"type":"conversation.item.truncate","event_id":"bad_trunc","item_id":item1_id,"content_index":0,"audio_end_ms":150}),
    )
    .await;
    let err = recv(&mut c).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["event_id"], "bad_trunc");
    assert_eq!(err["error"]["param"], "audio_end_ms");
    // TTS MUST NOT have been cancelled!
    assert!(!*cancels.lock().unwrap()[0].borrow());
    // Release chunk 2 -> streams cleanly and Turn 1 finishes completed with full 200 ms!
    g1_tx.send(()).unwrap();
    let t1_rest = until(&mut c, "response.done").await;
    assert!(t1_rest
        .iter()
        .any(|e| e["type"] == "response.output_audio.delta"));
    assert_eq!(t1_rest.last().unwrap()["response"]["status"], "completed");
    assert_eq!(
        STANDARD
            .decode(
                t1_rest.last().unwrap()["response"]["output"][0]["content"][0]["audio"]
                    .as_str()
                    .unwrap()
            )
            .unwrap()
            .len(),
        9600
    );

    // --- Turn 2 on text-only primary (caps.audio_in == false) AFTER spoken Turn 1! ---
    create(&mut c, user("u2", "follow up"), Value::Null, false).await;
    emit(&mut c, json!({"type":"response.create"})).await;
    let t2_c1 = until(&mut c, "response.output_audio.delta").await;
    let _item2_id = t2_c1.last().unwrap()["item_id"].as_str().unwrap().to_owned();
    // Primary backend saw Turn 1 assistant audio projected as Part::Text("Hello world!")!
    assert_eq!(
        backend.turns()[1].items[1],
        Item::Message {
            role: Role::Assistant,
            content: vec![Part::text("Hello world!")],
        }
    );

    // --- Older-item truncate (item1_id) WHILE Turn 2 is actively streaming! ---
    emit(
        &mut c,
        json!({"type":"conversation.item.truncate","item_id":item1_id,"content_index":0,"audio_end_ms":100}),
    )
    .await;
    let trunc_old = recv(&mut c).await;
    assert_eq!(trunc_old["type"], "conversation.item.truncated");
    assert_eq!(trunc_old["item_id"], item1_id);
    // Turn 2's active synthesis MUST stay running undisturbed!
    assert!(!*cancels.lock().unwrap()[1].borrow());
    // Release Turn 2's chunk 2 -> Turn 2 completes cleanly!
    g2_tx.send(()).unwrap();
    let t2_rest = until(&mut c, "response.done").await;
    assert!(t2_rest
        .iter()
        .any(|e| e["type"] == "response.output_audio.delta"));
    assert_eq!(t2_rest.last().unwrap()["response"]["status"], "completed");

    // Verify item1_id in history has BOTH trimmed audio (4800 B) AND proportionally trimmed transcript ("Hello ")!
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":item1_id}),
    )
    .await;
    let ret1 = recv(&mut c).await;
    assert_eq!(
        STANDARD
            .decode(ret1["item"]["content"][0]["audio"].as_str().unwrap())
            .unwrap()
            .len(),
        4800
    );
    assert_eq!(ret1["item"]["content"][0]["transcript"], "Hello ");

    // --- Turn 3: VALID active-item truncate -> cancels TTS, trims audio+transcript, ZERO resurrection! ---
    create(&mut c, user("u3", "count"), Value::Null, false).await;
    emit(&mut c, json!({"type":"response.create"})).await;
    let t3_c1 = until(&mut c, "response.output_audio.delta").await;
    let item3_id = t3_c1.last().unwrap()["item_id"].as_str().unwrap().to_owned();
    // 200 ms (9600 B) streamed -> truncate active item3 to 100 ms (4800 B, 5/10 chars = "01234").
    emit(
        &mut c,
        json!({"type":"conversation.item.truncate","item_id":item3_id,"content_index":0,"audio_end_ms":100}),
    )
    .await;
    let trunc_active = recv(&mut c).await;
    assert_eq!(trunc_active["type"], "conversation.item.truncated");
    assert_eq!(trunc_active["item_id"], item3_id);
    let t3_done = until(&mut c, "response.done").await;
    assert_eq!(t3_done.last().unwrap()["response"]["status"], "cancelled");
    assert!(*cancels.lock().unwrap()[2].borrow());
    // Zero resurrection in response.done output AND in retrieved session item!
    let done_item3 = &t3_done.last().unwrap()["response"]["output"][0]["content"][0];
    assert_eq!(
        STANDARD
            .decode(done_item3["audio"].as_str().unwrap())
            .unwrap()
            .len(),
        4800
    );
    assert_eq!(done_item3["transcript"], "01234");
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":item3_id}),
    )
    .await;
    let ret3 = recv(&mut c).await;
    assert_eq!(
        STANDARD
            .decode(ret3["item"]["content"][0]["audio"].as_str().unwrap())
            .unwrap()
            .len(),
        4800
    );
    assert_eq!(ret3["item"]["content"][0]["transcript"], "01234");

    // --- Turn 4 sees BOTH truncated transcripts ("Hello " and "01234") on text-only primary! ---
    g4_tx.send(()).unwrap();
    emit(&mut c, json!({"type":"response.create"})).await;
    let t4 = until(&mut c, "response.done").await;
    assert_eq!(t4.last().unwrap()["response"]["status"], "completed");
    let t4_items = &backend.turns()[3].items;
    assert!(t4_items.contains(&Item::Message {
        role: Role::Assistant,
        content: vec![Part::text("Hello ")],
    }));
    assert!(t4_items.contains(&Item::Message {
        role: Role::Assistant,
        content: vec![Part::text("01234")],
    }));
}

#[tokio::test]
async fn tts_bounded_backpressure_saturation_cancel_eof_permit_drop_and_text_only_unblocked() {
    struct CountingBackend {
        counts: Arc<std::sync::Mutex<Vec<usize>>>,
        pulled: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl Backend for CountingBackend {
        fn name(&self) -> &str {
            "counting"
        }
        fn capabilities(&self) -> BackendCapabilities {
            Default::default()
        }
        fn models(&self) -> Vec<ModelInfo> {
            vec![]
        }
        fn count_tokens(
            &self,
            _: super::super::TurnRequest,
        ) -> BoxFuture<'static, Result<u32, GatewayError>> {
            Box::pin(async { Ok(0) })
        }
        fn start(
            &self,
            _: super::super::TurnRequest,
        ) -> BoxFuture<'static, Result<TurnStream, GatewayError>> {
            let n = self.counts.lock().unwrap().remove(0);
            let pulled = self.pulled.clone();
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    for i in 0..n {
                        pulled.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        yield TurnEvent::TextDelta { text: format!("t{i} ") };
                    }
                    yield TurnEvent::Done { stop: StopReason::EndTurn };
                };
                Ok(Box::pin(s) as TurnStream)
            })
        }
    }

    struct BackpressureSynth {
        calls: Arc<std::sync::atomic::AtomicUsize>,
        drain_gate: Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>>,
        received_counts: Arc<std::sync::Mutex<Vec<usize>>>,
    }
    impl audio::Synthesizer for BackpressureSynth {
        fn synthesize_stream(
            &self,
            req: audio::SynthesisRequest,
            mut text_rx: tokio::sync::mpsc::Receiver<String>,
            mut cancel: tokio::sync::watch::Receiver<bool>,
        ) -> BoxFuture<'static, Result<audio::AudioChunkStream, GatewayError>> {
            let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let drain_gate = if call == 1 {
                self.drain_gate.lock().unwrap().take()
            } else {
                None
            };
            let received_counts = self.received_counts.clone();
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    if call == 0 {
                        // Never read text_rx -> saturate bounded cap=32 channel until cancelled!
                        wait_cancelled(&mut cancel).await;
                        drop(text_rx);
                    } else {
                        // Wait until saturation is reached, then drain ALL text until None (EOF).
                        // If OwnedPermit were not dropped on TurnEvent::Done, text_rx.recv() would deadlock!
                        if let Some(gate) = drain_gate {
                            let _ = gate.await;
                        }
                        let mut count = 0usize;
                        while text_rx.recv().await.is_some() {
                            count += 1;
                        }
                        received_counts.lock().unwrap().push(count);
                        yield audio::AudioChunk {
                            generation_id: req.generation_id,
                            seq: 0,
                            bytes: vec![0x55u8; 4800],
                            duration_ms: 100,
                        };
                    }
                };
                Ok(Box::pin(s) as audio::AudioChunkStream)
            })
        }
    }

    let pulled = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let backend = Arc::new(CountingBackend {
        counts: Arc::new(std::sync::Mutex::new(vec![64, 40, 100])),
        pulled: pulled.clone(),
    });
    let synth_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let received_counts = Arc::new(std::sync::Mutex::new(Vec::new()));
    let (drain_tx, drain_rx) = tokio::sync::oneshot::channel();
    let synth = Arc::new(BackpressureSynth {
        calls: synth_calls.clone(),
        drain_gate: Arc::new(std::sync::Mutex::new(Some(drain_rx))),
        received_counts: received_counts.clone(),
    });
    let s = server_with_audio(backend, None, Some(synth)).await;
    let mut c = connect(&s, false).await;

    emit(
        &mut c,
        json!({"type":"session.update","session":{"output_modalities":["audio"],"audio":{"input":{"turn_detection":null}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // 1) Backpressure saturation (cap=32) halts LLM pull AND keeps WS cancel immediately responsive!
    emit(&mut c, json!({"type":"response.create"})).await;
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while pulled.load(std::sync::atomic::Ordering::SeqCst) < TTS_TEXT_CHANNEL_CAP {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(30)).await;
    assert_eq!(
        pulled.load(std::sync::atomic::Ordering::SeqCst),
        TTS_TEXT_CHANNEL_CAP,
        "LLM polling must stop cleanly at bounded tts_tx cap={TTS_TEXT_CHANNEL_CAP}"
    );
    emit(&mut c, json!({"type":"response.cancel"})).await;
    let mut saw_cancelled = false;
    for _ in 0..200 {
        let ev = recv(&mut c).await;
        if ev["type"] == "response.done" {
            assert_eq!(ev["response"]["status"], "cancelled");
            saw_cancelled = true;
            break;
        }
    }
    assert!(saw_cancelled);

    // 2) Saturation -> drain -> EOF with OwnedPermit held MUST drop permit+sender with ZERO deadlock!
    pulled.store(0, std::sync::atomic::Ordering::SeqCst);
    emit(&mut c, json!({"type":"response.create"})).await;
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while pulled.load(std::sync::atomic::Ordering::SeqCst) < TTS_TEXT_CHANNEL_CAP {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    // Release synthesizer drain -> drains all 40 chunks, observes EOF cleanly, emits audio!
    drain_tx.send(()).unwrap();
    let mut saw_audio = false;
    let mut saw_done = false;
    for _ in 0..200 {
        let ev = recv(&mut c).await;
        if ev["type"] == "response.output_audio.delta" {
            saw_audio = true;
        }
        if ev["type"] == "response.done" {
            assert_eq!(ev["response"]["status"], "completed");
            saw_done = true;
            break;
        }
    }
    assert!(saw_audio && saw_done);
    assert_eq!(*received_counts.lock().unwrap(), vec![40]);
    assert_eq!(synth_calls.load(std::sync::atomic::Ordering::SeqCst), 2);

    // 3) Text-only turn on the SAME gateway is completely unaffected by tts_permit and never invokes TTS!
    emit(
        &mut c,
        json!({"type":"session.update","session":{"output_modalities":["text"]}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");
    emit(&mut c, json!({"type":"response.create"})).await;
    let mut text_deltas = 0usize;
    loop {
        let ev = recv(&mut c).await;
        if ev["type"] == "response.output_text.delta" {
            text_deltas += 1;
        }
        if ev["type"] == "response.done" {
            assert_eq!(ev["response"]["status"], "completed");
            break;
        }
    }
    assert_eq!(text_deltas, 100);
    assert_eq!(synth_calls.load(std::sync::atomic::Ordering::SeqCst), 2);
}

#[tokio::test]
async fn tts_sidecar_fault_and_eviction_emits_sidecar_unavailable_without_breaking_text_turns() {
    struct FaultingSynth {
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl audio::Synthesizer for FaultingSynth {
        fn synthesize_stream(
            &self,
            req: audio::SynthesisRequest,
            mut text_rx: tokio::sync::mpsc::Receiver<String>,
            _cancel: tokio::sync::watch::Receiver<bool>,
        ) -> BoxFuture<'static, Result<audio::AudioChunkStream, GatewayError>> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Box::pin(async move {
                if n == 0 {
                    // Fault immediately on startup (e.g. sidecar already faulted).
                    Err(GatewayError::new(
                        ErrorKind::Overloaded,
                        "tts sidecar faulted",
                    ))
                } else {
                    // Emit 1 chunk then simulate mid-stream eviction fault.
                    let s = async_stream::try_stream! {
                        let _ = text_rx.recv().await;
                        yield audio::AudioChunk {
                            generation_id: req.generation_id,
                            seq: 0,
                            bytes: vec![0x77u8; 480],
                            duration_ms: 10,
                        };
                        Err(GatewayError::new(
                            ErrorKind::Overloaded,
                            "tts sidecar evicted",
                        )
                        .with_code("sidecar_unavailable"))?;
                    };
                    Ok(Box::pin(s) as audio::AudioChunkStream)
                }
            })
        }
    }

    let backend = Scripted::new(vec![
        vec![
            TurnEvent::TextDelta {
                text: "text fallback 1".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "partial before eviction".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "text fallback 2".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
    ]);
    let synth = Arc::new(FaultingSynth {
        calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    });
    let s = server_with_audio(Arc::new(backend), None, Some(synth)).await;
    let mut c = connect(&s, false).await;

    emit(
        &mut c,
        json!({"type":"session.update","session":{"output_modalities":["audio"],"audio":{"input":{"turn_detection":null}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // 1) Startup sidecar fault emits WS sidecar_unavailable error + failed response.done.
    emit(&mut c, json!({"type":"response.create"})).await;
    let ev1 = until(&mut c, "response.done").await;
    assert!(ev1
        .iter()
        .any(|e| e["type"] == "error" && e["error"]["code"] == "sidecar_unavailable"));
    assert_eq!(ev1.last().unwrap()["response"]["status"], "failed");
    assert_eq!(
        ev1.last().unwrap()["response"]["status_details"]["error"]["code"],
        "sidecar_unavailable"
    );

    // Subsequent text turn succeeds cleanly!
    emit(
        &mut c,
        json!({"type":"response.create","response":{"output_modalities":["text"]}}),
    )
    .await;
    let ok1 = until(&mut c, "response.done").await;
    assert_eq!(ok1.last().unwrap()["response"]["status"], "completed");
    assert_eq!(
        ok1.last().unwrap()["response"]["output"][0]["content"][0]["text"],
        "text fallback 1"
    );

    // 2) Mid-stream sidecar eviction emits WS sidecar_unavailable error + failed response.done.
    emit(&mut c, json!({"type":"response.create"})).await;
    let ev2 = until(&mut c, "response.done").await;
    assert!(ev2
        .iter()
        .any(|e| e["type"] == "response.output_audio.delta"));
    assert!(ev2
        .iter()
        .any(|e| e["type"] == "error" && e["error"]["code"] == "sidecar_unavailable"));
    assert_eq!(ev2.last().unwrap()["response"]["status"], "failed");
    assert_eq!(
        ev2.last().unwrap()["response"]["status_details"]["error"]["code"],
        "sidecar_unavailable"
    );

    // Subsequent text turn STILL succeeds cleanly!
    emit(
        &mut c,
        json!({"type":"response.create","response":{"output_modalities":["text"]}}),
    )
    .await;
    let ok2 = until(&mut c, "response.done").await;
    assert_eq!(ok2.last().unwrap()["response"]["status"], "completed");
    assert_eq!(
        ok2.last().unwrap()["response"]["output"][0]["content"][0]["text"],
        "text fallback 2"
    );
}

#[tokio::test]
async fn cancelling_queued_response_preserves_item_transcription_for_reuse() {
    struct GatedSeqTranscriber {
        gates: Arc<std::sync::Mutex<Vec<(tokio::sync::oneshot::Receiver<()>, String)>>>,
    }
    impl audio::Transcriber for GatedSeqTranscriber {
        fn transcribe_stream(
            &self,
            _req: audio::TranscriptionRequest,
        ) -> BoxFuture<'static, Result<audio::TranscriptStream, GatewayError>> {
            let (gate, text) = self.gates.lock().unwrap().remove(0);
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    let _ = gate.await;
                    yield audio::TranscriptEvent::Completed {
                        text,
                        language: Some("en".into()),
                        truncated: false,
                    };
                };
                Ok(Box::pin(s) as audio::TranscriptStream)
            })
        }
    }

    let (g1_tx, g1_rx) = tokio::sync::oneshot::channel();
    let (g2_tx, g2_rx) = tokio::sync::oneshot::channel();
    let transcriber = Arc::new(GatedSeqTranscriber {
        gates: Arc::new(std::sync::Mutex::new(vec![
            (g1_rx, "preserved first clip".into()),
            (g2_rx, "preserved second clip".into()),
        ])),
    });
    let backend = Scripted::new(vec![
        vec![
            TurnEvent::TextDelta {
                text: "reply 1".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "reply 2".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "reply 3".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
    ]);
    let s = server_with_audio(Arc::new(backend.clone()), Some(transcriber), None).await;
    let mut c = connect(&s, false).await;
    emit(
        &mut c,
        json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":null,"transcription":{"model":"qwen3-asr"}}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // 1) Commit audio clip 1, queue response.create, cancel it -> transcription stays alive.
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0x11u8; 4800])}),
    )
    .await;
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    let committed1 = recv(&mut c).await;
    let item1_id = committed1["item_id"].as_str().unwrap().to_owned();
    assert_eq!(recv(&mut c).await["type"], "conversation.item.added");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.done");

    emit(&mut c, json!({"type":"response.create"})).await;
    emit(&mut c, json!({"type":"response.cancel"})).await;
    let cancelled = until(&mut c, "response.done").await;
    assert_eq!(cancelled.last().unwrap()["response"]["status"], "cancelled");
    assert!(!cancelled
        .iter()
        .any(|e| e["type"] == "conversation.item.input_audio_transcription.failed"));

    // Release clip 1 ASR -> item completes cleanly and updates stored transcript.
    g1_tx.send(()).unwrap();
    let comp1 = recv(&mut c).await;
    assert_eq!(
        comp1["type"],
        "conversation.item.input_audio_transcription.completed"
    );
    assert_eq!(comp1["item_id"], item1_id);
    assert_eq!(comp1["transcript"], "preserved first clip");

    // Subsequent implicit response.create reuses clip 1's transcript.
    emit(&mut c, json!({"type":"response.create"})).await;
    let r1 = until(&mut c, "response.done").await;
    assert_eq!(r1.last().unwrap()["response"]["status"], "completed");
    assert_eq!(
        backend.turns()[0].items,
        vec![Item::Message {
            role: Role::User,
            content: vec![Part::text("preserved first clip")],
        }]
    );

    // Explicit item_reference also reuses clip 1 cleanly.
    emit(
        &mut c,
        json!({"type":"response.create","response":{"conversation":"none","input":[{"type":"item_reference","id":item1_id}]}}),
    )
    .await;
    let r2 = until(&mut c, "response.done").await;
    assert_eq!(r2.last().unwrap()["response"]["status"], "completed");
    assert_eq!(
        backend.turns()[1].items,
        vec![Item::Message {
            role: Role::User,
            content: vec![Part::text("preserved first clip")],
        }]
    );

    // 2) Cancel queued response, then queue a NEW response BEFORE ASR finishes -> launches on completion.
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(vec![0x22u8; 4800])}),
    )
    .await;
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    let committed2 = recv(&mut c).await;
    let item2_id = committed2["item_id"].as_str().unwrap().to_owned();
    assert_eq!(recv(&mut c).await["type"], "conversation.item.added");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.done");

    emit(&mut c, json!({"type":"response.create"})).await;
    emit(&mut c, json!({"type":"response.cancel"})).await;
    let cancelled2 = until(&mut c, "response.done").await;
    assert_eq!(cancelled2.last().unwrap()["response"]["status"], "cancelled");

    emit(&mut c, json!({"type":"response.create"})).await;
    // Retrieve acts as TCP fence ensuring the second response.create is queued.
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":item2_id}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "conversation.item.retrieved");

    g2_tx.send(()).unwrap();
    let comp2 = recv(&mut c).await;
    assert_eq!(
        comp2["type"],
        "conversation.item.input_audio_transcription.completed"
    );
    assert_eq!(comp2["item_id"], item2_id);
    assert_eq!(comp2["transcript"], "preserved second clip");

    let r3 = until(&mut c, "response.done").await;
    assert_eq!(r3.last().unwrap()["response"]["status"], "completed");
    assert_eq!(
        backend.turns()[2].items.last().unwrap(),
        &Item::Message {
            role: Role::User,
            content: vec![Part::text("preserved second clip")],
        }
    );
}

#[tokio::test]
async fn streaming_audio_materializes_base64_lazily_without_quadratic_reencoding() {
    // 1) Direct Response unit test proving 0 full-buffer base64 encodes per chunk during
    // streaming, 1 on explicit snapshot, and 1 on finalization (never O(N^2)).
    let make_resp = || response::Response {
        id: "resp_lazy".into(),
        generation_id: 1,
        conversation_id: Some("conv_lazy".into()),
        metadata: Value::Null,
        output: vec![],
        usage: Default::default(),
        stream: Box::pin(futures::stream::empty()),
        llm_done: None,
        tts: None,
        audio_out: true,
        audio_format: "pcm16".into(),
        beta: false,
        previous_item_id: None,
        config: protocol::defaults("served-model", false, false),
    };

    let mut expected_raw = Vec::new();
    let mut r_direct = make_resp();
    r_direct.event_turn(TurnEvent::TextDelta {
        text: "chunked audio".into(),
    });
    for i in 0..64u8 {
        let bytes = vec![i.wrapping_mul(3).wrapping_add(1); 480];
        expected_raw.extend_from_slice(&bytes);
        r_direct.event_audio(audio::AudioChunk {
            generation_id: 1,
            seq: i as u64,
            bytes,
            duration_ms: 10,
        });
    }
    assert_eq!(
        r_direct.output[0]
            .full_audio_encodes
            .load(std::sync::atomic::Ordering::SeqCst),
        0,
        "streaming 64 chunks must perform zero full-buffer base64 encodes"
    );
    assert_eq!(r_direct.output[0].audio_bytes, expected_raw);
    let done_events = r_direct.finish_turn(Some(StopReason::EndTurn), None);
    assert_eq!(
        r_direct.output[0]
            .full_audio_encodes
            .load(std::sync::atomic::Ordering::SeqCst),
        1,
        "finalization must full-encode accumulated audio bytes exactly once"
    );
    assert!(
        r_direct.output[0].audio_bytes.is_empty(),
        "raw audio buffer must be released after finalization"
    );
    let done_b64 = done_events.last().unwrap()["response"]["output"][0]["content"][0]["audio"]
        .as_str()
        .unwrap();
    assert_eq!(done_b64, STANDARD.encode(&expected_raw));

    // With one explicit live snapshot (conversation.item.retrieve) mid-stream:
    let mut r_snap = make_resp();
    for i in 0..32u8 {
        r_snap.event_audio(audio::AudioChunk {
            generation_id: 1,
            seq: i as u64,
            bytes: vec![i; 480],
            duration_ms: 10,
        });
    }
    assert_eq!(
        r_snap.output[0]
            .full_audio_encodes
            .load(std::sync::atomic::Ordering::SeqCst),
        0
    );
    let snap = r_snap.output[0].snapshot_item();
    assert_eq!(
        r_snap.output[0]
            .full_audio_encodes
            .load(std::sync::atomic::Ordering::SeqCst),
        1
    );
    let Item::Message { content, .. } = snap else {
        panic!("expected message");
    };
    let Part::Audio { data, .. } = &content[0] else {
        panic!("expected audio");
    };
    assert_eq!(STANDARD.decode(data).unwrap().len(), 32 * 480);
    r_snap.finish_turn(Some(StopReason::EndTurn), None);
    assert_eq!(
        r_snap.output[0]
            .full_audio_encodes
            .load(std::sync::atomic::Ordering::SeqCst),
        2
    );

    // 2) End-to-end WebSocket multi-chunk streaming + live truncation check.
    struct MultiChunkSynth {
        gate: Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>>,
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl audio::Synthesizer for MultiChunkSynth {
        fn synthesize_stream(
            &self,
            req: audio::SynthesisRequest,
            mut text_rx: tokio::sync::mpsc::Receiver<String>,
            mut cancel: tokio::sync::watch::Receiver<bool>,
        ) -> BoxFuture<'static, Result<audio::AudioChunkStream, GatewayError>> {
            let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut gate = if call == 1 {
                self.gate.lock().unwrap().take()
            } else {
                None
            };
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    while text_rx.recv().await.is_some() {}
                    for i in 0..20u8 {
                        if call == 1 && i == 10 {
                            if let Some(rx) = gate.take() {
                                tokio::select! {
                                    biased;
                                    _ = wait_cancelled(&mut cancel) => return,
                                    _ = rx => {}
                                }
                            }
                            break;
                        }
                        yield audio::AudioChunk {
                            generation_id: req.generation_id,
                            seq: i as u64,
                            bytes: vec![i.wrapping_add(10); 480],
                            duration_ms: 10,
                        };
                    }
                };
                Ok(Box::pin(s) as audio::AudioChunkStream)
            })
        }
    }

    let (_trunc_gate_tx, trunc_gate_rx) = tokio::sync::oneshot::channel();
    let synth = Arc::new(MultiChunkSynth {
        gate: Arc::new(std::sync::Mutex::new(Some(trunc_gate_rx))),
        calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    });
    let backend = Scripted::new(vec![
        vec![
            TurnEvent::TextDelta {
                text: "twenty chunks".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "0123456789".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
    ]);
    let s = server_with_audio(Arc::new(backend), None, Some(synth)).await;
    let mut c = connect(&s, false).await;
    emit(
        &mut c,
        json!({"type":"session.update","session":{"output_modalities":["audio"],"audio":{"input":{"turn_detection":null}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // Full 20-chunk stream: concatenated deltas == response.done audio == retrieved audio.
    emit(&mut c, json!({"type":"response.create"})).await;
    let evs = until(&mut c, "response.done").await;
    let mut streamed = Vec::new();
    for ev in &evs {
        if ev["type"] == "response.output_audio.delta" {
            streamed.extend(STANDARD.decode(ev["delta"].as_str().unwrap()).unwrap());
        }
    }
    let expected_20: Vec<u8> = (0..20u8).flat_map(|i| vec![i + 10; 480]).collect();
    assert_eq!(streamed, expected_20);
    let item1 = &evs.last().unwrap()["response"]["output"][0];
    let item1_id = item1["id"].as_str().unwrap();
    assert_eq!(
        STANDARD
            .decode(item1["content"][0]["audio"].as_str().unwrap())
            .unwrap(),
        expected_20
    );
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":item1_id}),
    )
    .await;
    let ret1 = recv(&mut c).await;
    assert_eq!(
        STANDARD
            .decode(ret1["item"]["content"][0]["audio"].as_str().unwrap())
            .unwrap(),
        expected_20
    );

    // Live truncation after 10 chunks (100 ms = 4800 B) down to 50 ms (2400 B).
    emit(&mut c, json!({"type":"response.create"})).await;
    let mut seen_chunks = 0usize;
    let mut item2_id = String::new();
    while seen_chunks < 10 {
        let ev = recv(&mut c).await;
        if ev["type"] == "response.output_audio.delta" {
            seen_chunks += 1;
            item2_id = ev["item_id"].as_str().unwrap().to_owned();
        }
    }
    emit(
        &mut c,
        json!({"type":"conversation.item.truncate","item_id":item2_id,"content_index":0,"audio_end_ms":50}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "conversation.item.truncated");
    let done2 = until(&mut c, "response.done").await;
    assert_eq!(done2.last().unwrap()["response"]["status"], "cancelled");
    let expected_trunc: Vec<u8> = (0..5u8).flat_map(|i| vec![i + 10; 480]).collect();
    assert_eq!(
        STANDARD
            .decode(
                done2.last().unwrap()["response"]["output"][0]["content"][0]["audio"]
                    .as_str()
                    .unwrap()
            )
            .unwrap(),
        expected_trunc
    );
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":item2_id}),
    )
    .await;
    let ret2 = recv(&mut c).await;
    assert_eq!(
        STANDARD
            .decode(ret2["item"]["content"][0]["audio"].as_str().unwrap())
            .unwrap(),
        expected_trunc
    );
}

#[tokio::test]
async fn modalities_validation_matches_ga_and_beta_wire_contracts() {
    struct NoopSynth;
    impl audio::Synthesizer for NoopSynth {
        fn synthesize_stream(
            &self,
            req: audio::SynthesisRequest,
            mut text_rx: tokio::sync::mpsc::Receiver<String>,
            _cancel: tokio::sync::watch::Receiver<bool>,
        ) -> BoxFuture<'static, Result<audio::AudioChunkStream, GatewayError>> {
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    while text_rx.recv().await.is_some() {}
                    yield audio::AudioChunk {
                        generation_id: req.generation_id,
                        seq: 0,
                        bytes: vec![0x42u8; 480],
                        duration_ms: 10,
                    };
                };
                Ok(Box::pin(s) as audio::AudioChunkStream)
            })
        }
    }

    let backend = Scripted::new(vec![
        vec![
            TurnEvent::TextDelta { text: "ga".into() },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "beta".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
    ]);
    let s = server_with_audio(Arc::new(backend), None, Some(Arc::new(NoopSynth))).await;

    // GA rejects combined ["text","audio"] and ["audio","text"] even with a Synthesizer.
    let mut ga = connect(&s, false).await;
    for (ev_id, mods) in [
        ("ga_both_1", json!(["text", "audio"])),
        ("ga_both_2", json!(["audio", "text"])),
    ] {
        emit(
            &mut ga,
            json!({"type":"session.update","event_id":ev_id,"session":{"output_modalities":mods}}),
        )
        .await;
        let err = recv(&mut ga).await;
        assert_eq!(err["type"], "error");
        assert_eq!(err["error"]["event_id"], ev_id);
        assert_eq!(err["error"]["type"], "invalid_request_error");
        assert_eq!(err["error"]["param"], "output_modalities");
    }
    emit(
        &mut ga,
        json!({"type":"response.create","event_id":"ga_resp_both","response":{"output_modalities":["text","audio"]}}),
    )
    .await;
    let err = recv(&mut ga).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["event_id"], "ga_resp_both");
    assert_eq!(err["error"]["param"], "output_modalities");

    // GA accepts ["audio"] and emits output_audio + output_audio_transcript.
    emit(
        &mut ga,
        json!({"type":"session.update","session":{"output_modalities":["audio"],"audio":{"input":{"turn_detection":null}}}}),
    )
    .await;
    assert_eq!(recv(&mut ga).await["type"], "session.updated");
    emit(&mut ga, json!({"type":"response.create"})).await;
    let ga_events = until(&mut ga, "response.done").await;
    assert!(ga_events
        .iter()
        .any(|e| e["type"] == "response.output_audio.delta"));
    assert!(ga_events
        .iter()
        .any(|e| e["type"] == "response.output_audio_transcript.delta"));

    // Beta rejects ["audio"] alone and accepts ["audio","text"] (audio + audio_transcript).
    let mut beta = connect(&s, true).await;
    emit(
        &mut beta,
        json!({"type":"session.update","event_id":"beta_audio_only","session":{"modalities":["audio"]}}),
    )
    .await;
    let err = recv(&mut beta).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["event_id"], "beta_audio_only");
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert_eq!(err["error"]["param"], "modalities");

    emit(
        &mut beta,
        json!({"type":"response.create","event_id":"beta_resp_audio_only","response":{"modalities":["audio"]}}),
    )
    .await;
    let err = recv(&mut beta).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["event_id"], "beta_resp_audio_only");
    assert_eq!(err["error"]["param"], "modalities");

    emit(
        &mut beta,
        json!({"type":"session.update","session":{"modalities":["audio","text"],"turn_detection":null}}),
    )
    .await;
    assert_eq!(recv(&mut beta).await["type"], "session.updated");
    emit(&mut beta, json!({"type":"response.create"})).await;
    let beta_events = until(&mut beta, "response.done").await;
    assert!(beta_events
        .iter()
        .any(|e| e["type"] == "response.audio.delta"));
    assert!(beta_events
        .iter()
        .any(|e| e["type"] == "response.audio_transcript.delta"));

    // Without a Synthesizer: invalid combinations still return invalid_request_error,
    // while valid audio requests return unsupported_value.
    let s_no_tts = server(Arc::new(Scripted::default())).await;
    let mut ga_no_tts = connect(&s_no_tts, false).await;
    emit(
        &mut ga_no_tts,
        json!({"type":"session.update","event_id":"no_tts_both","session":{"output_modalities":["text","audio"]}}),
    )
    .await;
    let err = recv(&mut ga_no_tts).await;
    assert_eq!(err["error"]["type"], "invalid_request_error");
    assert_eq!(err["error"]["param"], "output_modalities");
    emit(
        &mut ga_no_tts,
        json!({"type":"session.update","event_id":"no_tts_audio","session":{"output_modalities":["audio"]}}),
    )
    .await;
    let err = recv(&mut ga_no_tts).await;
    assert_eq!(err["error"]["code"], "unsupported_value");
    assert_eq!(err["error"]["param"], "output_modalities");

    let mut beta_no_tts = connect(&s_no_tts, true).await;
    emit(
        &mut beta_no_tts,
        json!({"type":"session.update","event_id":"beta_no_tts_audio_only","session":{"modalities":["audio"]}}),
    )
    .await;
    let err = recv(&mut beta_no_tts).await;
    assert_eq!(err["error"]["type"], "invalid_request_error");
    emit(
        &mut beta_no_tts,
        json!({"type":"session.update","event_id":"beta_no_tts_both","session":{"modalities":["text","audio"]}}),
    )
    .await;
    let err = recv(&mut beta_no_tts).await;
    assert_eq!(err["error"]["code"], "unsupported_value");
    assert_eq!(err["error"]["param"], "modalities");
}

#[tokio::test]
async fn tts_init_runs_concurrently_without_deadlock_and_supports_cancel_while_pending() {
    struct InitDropGuard(Arc<std::sync::atomic::AtomicUsize>);
    impl Drop for InitDropGuard {
        fn drop(&mut self) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    struct ConcurrentInitSynth {
        calls: Arc<std::sync::atomic::AtomicUsize>,
        pending_init_entered: Arc<tokio::sync::Notify>,
        pending_init_dropped: Arc<std::sync::atomic::AtomicUsize>,
        pending_cancel_rx: Arc<std::sync::Mutex<Option<tokio::sync::watch::Receiver<bool>>>>,
    }
    impl audio::Synthesizer for ConcurrentInitSynth {
        fn synthesize_stream(
            &self,
            req: audio::SynthesisRequest,
            mut text_rx: tokio::sync::mpsc::Receiver<String>,
            cancel: tokio::sync::watch::Receiver<bool>,
        ) -> BoxFuture<'static, Result<audio::AudioChunkStream, GatewayError>> {
            let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let entered = self.pending_init_entered.clone();
            let dropped = self.pending_init_dropped.clone();
            let cancel_slot = self.pending_cancel_rx.clone();
            Box::pin(async move {
                if call == 0 {
                    // Blocks awaiting the FIRST text chunk BEFORE returning an AudioChunkStream!
                    // Synchronously awaiting synthesize_stream inside start_accounted would deadlock.
                    let first = text_rx
                        .recv()
                        .await
                        .expect("LLM must feed text_rx while synthesize_stream is initializing");
                    let s = async_stream::try_stream! {
                        let mut full = first;
                        while let Some(part) = text_rx.recv().await {
                            full.push_str(&part);
                        }
                        let mut bytes = full.into_bytes();
                        if bytes.len() % 2 != 0 {
                            bytes.push(b'!');
                        }
                        yield audio::AudioChunk {
                            generation_id: req.generation_id,
                            seq: 0,
                            bytes,
                            duration_ms: 10,
                        };
                    };
                    Ok(Box::pin(s) as audio::AudioChunkStream)
                } else {
                    // Hang inside synthesize_stream init until cancelled/dropped.
                    *cancel_slot.lock().unwrap() = Some(cancel);
                    let _guard = InitDropGuard(dropped);
                    entered.notify_one();
                    std::future::pending::<Result<audio::AudioChunkStream, GatewayError>>().await
                }
            })
        }
    }

    struct StallingSecondTurnBackend {
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl Backend for StallingSecondTurnBackend {
        fn name(&self) -> &str {
            "stalling"
        }
        fn capabilities(&self) -> BackendCapabilities {
            Default::default()
        }
        fn models(&self) -> Vec<ModelInfo> {
            vec![]
        }
        fn count_tokens(
            &self,
            _: super::super::TurnRequest,
        ) -> BoxFuture<'static, Result<u32, GatewayError>> {
            Box::pin(async { Ok(0) })
        }
        fn start(
            &self,
            _: super::super::TurnRequest,
        ) -> BoxFuture<'static, Result<TurnStream, GatewayError>> {
            let call = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    if call == 0 {
                        yield TurnEvent::TextDelta { text: "hello ".into() };
                        yield TurnEvent::TextDelta { text: "concurrent tts".into() };
                        yield TurnEvent::Done { stop: StopReason::EndTurn };
                    } else {
                        yield TurnEvent::TextDelta { text: "pending ".into() };
                        std::future::pending::<()>().await;
                    }
                };
                Ok(Box::pin(s) as TurnStream)
            })
        }
    }

    let entered = Arc::new(tokio::sync::Notify::new());
    let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let cancel_slot = Arc::new(std::sync::Mutex::new(None));
    let synth = Arc::new(ConcurrentInitSynth {
        calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        pending_init_entered: entered.clone(),
        pending_init_dropped: dropped.clone(),
        pending_cancel_rx: cancel_slot.clone(),
    });
    let backend = Arc::new(StallingSecondTurnBackend {
        calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
    });
    let s = server_with_audio(backend, None, Some(synth)).await;
    let mut c = connect(&s, false).await;
    emit(
        &mut c,
        json!({"type":"session.update","session":{"output_modalities":["audio"],"audio":{"input":{"turn_detection":null}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // 1) Provider awaiting first text chunk during init completes with zero deadlock.
    emit(&mut c, json!({"type":"response.create"})).await;
    let ev1 = tokio::time::timeout(std::time::Duration::from_secs(5), until(&mut c, "response.done"))
        .await
        .expect("must not deadlock when synthesizer init awaits first text delta");
    assert_eq!(ev1.last().unwrap()["response"]["status"], "completed");
    let audio_bytes = STANDARD
        .decode(
            ev1.last().unwrap()["response"]["output"][0]["content"][0]["audio"]
                .as_str()
                .unwrap(),
        )
        .unwrap();
    assert_eq!(audio_bytes, b"hello concurrent tts");
    assert_eq!(
        ev1.last().unwrap()["response"]["output"][0]["content"][0]["transcript"],
        "hello concurrent tts"
    );

    // 2) response.cancel works immediately while synthesize_stream init is still pending!
    emit(&mut c, json!({"type":"response.create"})).await;
    tokio::time::timeout(std::time::Duration::from_secs(2), entered.notified())
        .await
        .unwrap();
    emit(&mut c, json!({"type":"response.cancel"})).await;
    let ev2 = tokio::time::timeout(std::time::Duration::from_secs(2), until(&mut c, "response.done"))
        .await
        .expect("response.cancel must not block on pending synthesizer init");
    assert_eq!(ev2.last().unwrap()["response"]["status"], "cancelled");
    assert_eq!(
        dropped.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "pending synthesize_stream init future must be dropped on cancel"
    );
    let cancel_rx = cancel_slot.lock().unwrap().take().unwrap();
    assert!(
        *cancel_rx.borrow(),
        "cancel watch must flip to true when aborting pending synthesizer init"
    );
}

#[tokio::test]
async fn multi_audio_part_item_transcribes_and_projects_each_clip_independently() {
    struct PerClipTranscriber {
        clip2_gate: Arc<std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>>,
        delete_started: Arc<std::sync::atomic::AtomicUsize>,
        delete_dropped: Arc<std::sync::atomic::AtomicUsize>,
    }
    struct AsrDropGuard(Arc<std::sync::atomic::AtomicUsize>);
    impl Drop for AsrDropGuard {
        fn drop(&mut self) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    impl audio::Transcriber for PerClipTranscriber {
        fn transcribe_stream(
            &self,
            req: audio::TranscriptionRequest,
        ) -> BoxFuture<'static, Result<audio::TranscriptStream, GatewayError>> {
            let tag = req.audio.first().copied().unwrap_or(0);
            let gate = if tag == 0x22 {
                self.clip2_gate.lock().unwrap().take()
            } else {
                None
            };
            let delete_started = self.delete_started.clone();
            let delete_dropped = self.delete_dropped.clone();
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    match tag {
                        0x11 => {
                            yield audio::TranscriptEvent::Delta("alpha ".into());
                            yield audio::TranscriptEvent::Completed {
                                text: "alpha clip".into(),
                                language: Some("en".into()),
                                truncated: false,
                            };
                        }
                        0x22 => {
                            if let Some(rx) = gate {
                                let _ = rx.await;
                            }
                            yield audio::TranscriptEvent::Completed {
                                text: "beta clip".into(),
                                language: Some("en".into()),
                                truncated: false,
                            };
                        }
                        0x33 => {
                            Err(GatewayError::new(ErrorKind::Overloaded, "clip failed")
                                .with_code("sidecar_unavailable"))?;
                        }
                        0x44 | 0x55 => {
                            let _guard = AsrDropGuard(delete_dropped);
                            delete_started.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            std::future::pending::<()>().await;
                        }
                        other => panic!("unexpected audio tag {other:#x}"),
                    }
                };
                Ok(Box::pin(s) as audio::TranscriptStream)
            })
        }
    }

    let (clip2_tx, clip2_rx) = tokio::sync::oneshot::channel();
    let delete_started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let delete_dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let transcriber = Arc::new(PerClipTranscriber {
        clip2_gate: Arc::new(std::sync::Mutex::new(Some(clip2_rx))),
        delete_started: delete_started.clone(),
        delete_dropped: delete_dropped.clone(),
    });
    let backend = Scripted::new(vec![
        vec![
            TurnEvent::TextDelta {
                text: "heard both".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "partial ok".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
    ]);
    let s = server_with_audio(Arc::new(backend.clone()), Some(transcriber), None).await;
    let mut c = connect(&s, false).await;
    emit(
        &mut c,
        json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":null,"transcription":{"model":"qwen3-asr"}}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // 1) Item with two distinct audio parts separated by text: [audio(0x11), text(" plus "), audio(0x22)]
    create(
        &mut c,
        json!({
            "type": "message",
            "id": "multi_ok",
            "role": "user",
            "content": [
                {"type": "input_audio", "audio": STANDARD.encode(vec![0x11u8; 4800])},
                {"type": "input_text", "text": " plus "},
                {"type": "input_audio", "audio": STANDARD.encode(vec![0x22u8; 4800])}
            ]
        }),
        Value::Null,
        false,
    )
    .await;

    // Queue response.create while clip 2 (content_index 2) is still gated.
    emit(&mut c, json!({"type":"response.create"})).await;
    let comp0 = until(&mut c, "conversation.item.input_audio_transcription.completed").await;
    let comp0 = comp0.last().unwrap();
    assert_eq!(comp0["item_id"], "multi_ok");
    assert_eq!(comp0["content_index"], 0);
    assert_eq!(comp0["transcript"], "alpha clip");

    // Response must still be waiting for content_index 2 (not launched with repeated clip 0!).
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":"multi_ok"}),
    )
    .await;
    let mid = recv(&mut c).await;
    assert_eq!(mid["type"], "conversation.item.retrieved");
    assert_eq!(mid["item"]["content"][0]["transcript"], "alpha clip");
    assert!(mid["item"]["content"][2]["transcript"].is_null());

    // Release clip 2 -> completes content_index 2 and launches the gated response.
    clip2_tx.send(()).unwrap();
    let comp2 = recv(&mut c).await;
    assert_eq!(
        comp2["type"],
        "conversation.item.input_audio_transcription.completed"
    );
    assert_eq!(comp2["item_id"], "multi_ok");
    assert_eq!(comp2["content_index"], 2);
    assert_eq!(comp2["transcript"], "beta clip");

    let evs = until(&mut c, "response.done").await;
    assert_eq!(evs.last().unwrap()["response"]["status"], "completed");
    assert_eq!(
        backend.turns()[0].items,
        vec![Item::Message {
            role: Role::User,
            content: vec![
                Part::text("alpha clip"),
                Part::text(" plus "),
                Part::text("beta clip"),
            ],
        }]
    );

    // Retrieve shows both distinct transcripts populated at their exact indices.
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":"multi_ok"}),
    )
    .await;
    let after = recv(&mut c).await;
    assert_eq!(after["item"]["content"][0]["transcript"], "alpha clip");
    assert_eq!(after["item"]["content"][1]["text"], " plus ");
    assert_eq!(after["item"]["content"][2]["transcript"], "beta clip");

    // 2) Partial failure across two audio parts: part 0 succeeds, part 1 fails.
    create(
        &mut c,
        json!({
            "type": "message",
            "id": "multi_partial_fail",
            "role": "user",
            "content": [
                {"type": "input_audio", "audio": STANDARD.encode(vec![0x11u8; 4800])},
                {"type": "input_audio", "audio": STANDARD.encode(vec![0x33u8; 4800])}
            ]
        }),
        Value::Null,
        false,
    )
    .await;
    let mut saw_part0_ok = false;
    let mut saw_part1_fail = false;
    while !(saw_part0_ok && saw_part1_fail) {
        let ev = recv(&mut c).await;
        if ev["type"] == "conversation.item.input_audio_transcription.completed"
            && ev["item_id"] == "multi_partial_fail"
            && ev["content_index"] == 0
        {
            saw_part0_ok = true;
        }
        if ev["type"] == "conversation.item.input_audio_transcription.failed"
            && ev["item_id"] == "multi_partial_fail"
            && ev["content_index"] == 1
        {
            assert_eq!(ev["error"]["code"], "sidecar_unavailable");
            saw_part1_fail = true;
        }
    }
    // Explicit reference to the partially failed item fails with sidecar_unavailable.
    emit(
        &mut c,
        json!({"type":"response.create","response":{"conversation":"none","input":[{"type":"item_reference","id":"multi_partial_fail"}]}}),
    )
    .await;
    let ref_fail = until(&mut c, "response.done").await;
    assert_eq!(ref_fail.last().unwrap()["response"]["status"], "failed");
    assert_eq!(
        ref_fail.last().unwrap()["response"]["status_details"]["error"]["code"],
        "sidecar_unavailable"
    );
    // Implicit history replay keeps healthy part 0 ("alpha clip") and isolates failed part 1.
    emit(&mut c, json!({"type":"response.create"})).await;
    let implicit_ok = until(&mut c, "response.done").await;
    assert_eq!(implicit_ok.last().unwrap()["response"]["status"], "completed");
    assert_eq!(
        backend.turns()[1].items.last().unwrap(),
        &Item::Message {
            role: Role::User,
            content: vec![Part::text("alpha clip")],
        }
    );

    // 3) Deleting a multi-audio-part item cancels ALL of its in-flight transcription tasks.
    create(
        &mut c,
        json!({
            "type": "message",
            "id": "multi_del",
            "role": "user",
            "content": [
                {"type": "input_audio", "audio": STANDARD.encode(vec![0x44u8; 4800])},
                {"type": "input_audio", "audio": STANDARD.encode(vec![0x55u8; 4800])}
            ]
        }),
        Value::Null,
        false,
    )
    .await;
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while delete_started.load(std::sync::atomic::Ordering::SeqCst) < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    emit(
        &mut c,
        json!({"type":"conversation.item.delete","item_id":"multi_del"}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "conversation.item.deleted");
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while delete_dropped.load(std::sync::atomic::Ordering::SeqCst) < 2 {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn asr_bounds_audio_parts_per_item_and_inflight_transcriptions_and_single_pass_poll() {
    struct HoldingTranscriber {
        started: Arc<std::sync::atomic::AtomicUsize>,
        dropped: Arc<std::sync::atomic::AtomicUsize>,
    }
    struct DropCounter(Arc<std::sync::atomic::AtomicUsize>);
    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
    impl audio::Transcriber for HoldingTranscriber {
        fn transcribe_stream(
            &self,
            _req: audio::TranscriptionRequest,
        ) -> BoxFuture<'static, Result<audio::TranscriptStream, GatewayError>> {
            self.started.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let dropped = self.dropped.clone();
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    let _guard = DropCounter(dropped);
                    std::future::pending::<()>().await;
                    #[allow(unreachable_code)]
                    {
                        yield audio::TranscriptEvent::Delta(String::new());
                    }
                };
                Ok(Box::pin(s) as audio::TranscriptStream)
            })
        }
    }

    let started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let transcriber = Arc::new(HoldingTranscriber {
        started: started.clone(),
        dropped: dropped.clone(),
    });
    let s = server_with_audio(Arc::new(Scripted::default()), Some(transcriber), None).await;
    let mut c = connect(&s, false).await;
    emit(
        &mut c,
        json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":null,"transcription":{"model":"qwen3-asr"}}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    let audio_b64 = STANDARD.encode(vec![0u8; 4800]);
    // 1) Item exceeding MAX_AUDIO_PARTS_PER_ITEM is rejected before insertion and spawns nothing.
    let oversized_content: Vec<Value> = (0..=super::MAX_AUDIO_PARTS_PER_ITEM)
        .map(|_| json!({"type": "input_audio", "audio": audio_b64}))
        .collect();
    emit(
        &mut c,
        json!({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "id": "oversized_item",
                "role": "user",
                "content": oversized_content
            }
        }),
    )
    .await;
    let err = recv(&mut c).await;
    assert_eq!(err["type"], "error");
    assert_eq!(err["error"]["param"], "item.content");
    assert_eq!(started.load(std::sync::atomic::Ordering::SeqCst), 0);
    // Confirm the rejected item was NOT inserted into the session.
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":"oversized_item"}),
    )
    .await;
    let not_found = recv(&mut c).await;
    assert_eq!(not_found["type"], "error");
    assert_eq!(not_found["error"]["type"], "not_found_error");

    // 2) Fill exactly MAX_INFLIGHT_TRANSCRIPTIONS across batches of MAX_AUDIO_PARTS_PER_ITEM.
    let mut remaining = super::MAX_INFLIGHT_TRANSCRIPTIONS;
    let mut batch_idx = 0usize;
    while remaining > 0 {
        let count = remaining.min(super::MAX_AUDIO_PARTS_PER_ITEM);
        let content: Vec<Value> = (0..count)
            .map(|_| json!({"type": "input_audio", "audio": audio_b64}))
            .collect();
        create(
            &mut c,
            json!({
                "type": "message",
                "id": format!("batch_{batch_idx}"),
                "role": "user",
                "content": content
            }),
            Value::Null,
            false,
        )
        .await;
        remaining -= count;
        batch_idx += 1;
    }
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while started.load(std::sync::atomic::Ordering::SeqCst)
            < super::MAX_INFLIGHT_TRANSCRIPTIONS
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    // Another audio item creation must fail with too_many_transcriptions without inserting.
    emit(
        &mut c,
        json!({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "id": "over_cap_item",
                "role": "user",
                "content": [{"type": "input_audio", "audio": audio_b64}]
            }
        }),
    )
    .await;
    let over_err = recv(&mut c).await;
    assert_eq!(over_err["type"], "error");
    assert_eq!(over_err["error"]["code"], "too_many_transcriptions");
    emit(
        &mut c,
        json!({"type":"conversation.item.retrieve","item_id":"over_cap_item"}),
    )
    .await;
    assert_eq!(recv(&mut c).await["error"]["type"], "not_found_error");

    // input_audio_buffer.commit also enforces capacity without discarding buffered audio.
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":audio_b64}),
    )
    .await;
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    let commit_err = recv(&mut c).await;
    assert_eq!(commit_err["type"], "error");
    assert_eq!(commit_err["error"]["code"], "too_many_transcriptions");
    assert_eq!(
        started.load(std::sync::atomic::Ordering::SeqCst),
        super::MAX_INFLIGHT_TRANSCRIPTIONS
    );

    // Deleting batch_0 frees capacity; retrying commit immediately succeeds with preserved buffer.
    emit(
        &mut c,
        json!({"type":"conversation.item.delete","item_id":"batch_0"}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "conversation.item.deleted");
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.committed");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.added");
    assert_eq!(recv(&mut c).await["type"], "conversation.item.done");

    // 3) Direct single-pass wrap-around check on next_transcription.
    let mut map = std::collections::BTreeMap::new();
    let mut senders = Vec::new();
    for i in 0..4usize {
        let (tx, rx) = tokio::sync::mpsc::channel(4);
        let (cancel, _) = tokio::sync::watch::channel(false);
        let task = tokio::spawn(std::future::pending::<()>());
        map.insert(
            (format!("item_{i}"), 0),
            super::ActiveTranscription { rx, cancel, task },
        );
        senders.push(tx);
    }
    // Start cursor at index 2; make index 0 and index 3 ready -> index 3 must be served first,
    // advancing cursor to 0, then index 0 served next!
    senders[0]
        .send(Ok(audio::TranscriptEvent::Delta("zero".into())))
        .await
        .unwrap();
    senders[3]
        .send(Ok(audio::TranscriptEvent::Delta("three".into())))
        .await
        .unwrap();
    let mut cursor = 2usize;
    let (k1, ev1) = super::next_transcription(&mut map, &mut cursor).await;
    assert_eq!(k1, ("item_3".to_owned(), 0));
    assert!(matches!(ev1, Some(Ok(audio::TranscriptEvent::Delta(ref s))) if s == "three"));
    assert_eq!(cursor, 0);
    let (k2, ev2) = super::next_transcription(&mut map, &mut cursor).await;
    assert_eq!(k2, ("item_0".to_owned(), 0));
    assert!(matches!(ev2, Some(Ok(audio::TranscriptEvent::Delta(ref s))) if s == "zero"));
    assert_eq!(cursor, 1);
}

#[tokio::test]
async fn server_vad_retains_utterances_at_transcription_capacity_and_drains_on_slot_free() {
    struct SelectiveTranscriber {
        started: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl audio::Transcriber for SelectiveTranscriber {
        fn transcribe_stream(
            &self,
            req: audio::TranscriptionRequest,
        ) -> BoxFuture<'static, Result<audio::TranscriptStream, GatewayError>> {
            self.started.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let item_id = req.item_id;
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    if item_id.starts_with("hold_") {
                        std::future::pending::<()>().await;
                    } else {
                        yield audio::TranscriptEvent::Completed {
                            text: format!("vad:{item_id}"),
                            language: Some("en".into()),
                            truncated: false,
                        };
                    }
                };
                Ok(Box::pin(s) as audio::TranscriptStream)
            })
        }
    }

    let started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let transcriber = Arc::new(SelectiveTranscriber {
        started: started.clone(),
    });
    let backend = Arc::new(Scripted::new(vec![vec![
        TurnEvent::TextDelta {
            text: "vad ok".into(),
        },
        TurnEvent::Done {
            stop: StopReason::EndTurn,
        },
    ]]));
    let s = server_with_audio(backend.clone(), Some(transcriber), None).await;
    let mut c = connect(&s, false).await;
    // Enable server VAD with create_response=true and transcription enabled.
    emit(
        &mut c,
        json!({
            "type": "session.update",
            "session": {
                "output_modalities": ["text"],
                "audio": {
                    "input": {
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.5,
                            "prefix_padding_ms": 300,
                            "silence_duration_ms": 500,
                            "create_response": true,
                            "interrupt_response": true
                        },
                        "transcription": {"model": "qwen3-asr"}
                    }
                }
            }
        }),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // Fill all MAX_INFLIGHT_TRANSCRIPTIONS slots with holding items.
    let quiet_b64 = STANDARD.encode(vec![0u8; 4800]);
    let mut remaining = super::MAX_INFLIGHT_TRANSCRIPTIONS;
    let mut batch_idx = 0usize;
    while remaining > 0 {
        let count = remaining.min(super::MAX_AUDIO_PARTS_PER_ITEM);
        let content: Vec<Value> = (0..count)
            .map(|_| json!({"type": "input_audio", "audio": quiet_b64}))
            .collect();
        create(
            &mut c,
            json!({
                "type": "message",
                "id": format!("hold_{batch_idx}"),
                "role": "user",
                "content": content
            }),
            Value::Null,
            false,
        )
        .await;
        remaining -= count;
        batch_idx += 1;
    }
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while started.load(std::sync::atomic::Ordering::SeqCst)
            < super::MAX_INFLIGHT_TRANSCRIPTIONS
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    // Build a spoken + 500ms trailing silence PCM16 (24kHz) utterance that triggers server VAD.
    let loud_sample = 16000i16.to_le_bytes();
    let mut utterance = Vec::with_capacity(48 * (200 + 600));
    for _ in 0..(24 * 200) {
        utterance.extend_from_slice(&loud_sample);
    }
    utterance.extend(std::iter::repeat_n(0u8, 48 * 600));
    let utterance_b64 = STANDARD.encode(&utterance);

    // Send MAX_PENDING_VAD_COMMITS completed utterances while all active slots are full:
    // none may be dropped or error!
    let mut vad_item_ids = Vec::new();
    for _ in 0..super::MAX_PENDING_VAD_COMMITS {
        emit(
            &mut c,
            json!({"type": "input_audio_buffer.append", "audio": utterance_b64}),
        )
        .await;
        let started_ev = recv(&mut c).await;
        assert_eq!(started_ev["type"], "input_audio_buffer.speech_started");
        let stopped_ev = recv(&mut c).await;
        assert_eq!(stopped_ev["type"], "input_audio_buffer.speech_stopped");
        assert_eq!(stopped_ev["item_id"], started_ev["item_id"]);
        vad_item_ids.push(stopped_ev["item_id"].as_str().unwrap().to_owned());
    }
    assert_eq!(
        started.load(std::sync::atomic::Ordering::SeqCst),
        super::MAX_INFLIGHT_TRANSCRIPTIONS
    );

    // Next append while both active AND pending VAD slots are saturated rejects cleanly
    // before mutating the audio buffer.
    emit(
        &mut c,
        json!({"type": "input_audio_buffer.append", "audio": utterance_b64}),
    )
    .await;
    let sat_err = recv(&mut c).await;
    assert_eq!(sat_err["type"], "error");
    assert_eq!(sat_err["error"]["code"], "too_many_transcriptions");

    // Delete all holding items -> frees active capacity and automatically drains every retained
    // VAD utterance in exact FIFO order without losing a single utterance!
    for idx in 0..batch_idx {
        emit(
            &mut c,
            json!({"type": "conversation.item.delete", "item_id": format!("hold_{idx}")}),
        )
        .await;
    }
    let mut committed_ids = Vec::new();
    let mut completed_ids = Vec::new();
    let mut saw_response_done = false;
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while completed_ids.len() < vad_item_ids.len() || !saw_response_done {
            let ev = recv(&mut c).await;
            if ev["type"] == "input_audio_buffer.committed" {
                committed_ids.push(ev["item_id"].as_str().unwrap().to_owned());
            } else if ev["type"] == "conversation.item.input_audio_transcription.completed" {
                let id = ev["item_id"].as_str().unwrap().to_owned();
                assert_eq!(ev["transcript"], format!("vad:{id}"));
                completed_ids.push(id);
            } else if ev["type"] == "response.done" {
                assert_eq!(ev["response"]["status"], "completed");
                saw_response_done = true;
            }
        }
    })
    .await
    .unwrap();
    assert_eq!(committed_ids, vad_item_ids);
    for id in &vad_item_ids {
        assert!(completed_ids.contains(id));
    }

    // Verify Buffer::append_with_limit pauses cleanly without dropping audio when a single
    // chunk contains more completed utterances than max_stops, and drain_ready_vad finalizes
    // the held utterance once capacity opens.
    let mut cfg = protocol::defaults("served-model", false, false);
    cfg["audio"]["input"]["turn_detection"] = json!({
        "type": "server_vad",
        "threshold": 0.5,
        "prefix_padding_ms": 300,
        "silence_duration_ms": 500,
        "create_response": true,
        "interrupt_response": true
    });
    let vad_settings = audio::settings(&cfg, false).unwrap();
    let mut two_utterances = utterance.clone();
    two_utterances.extend_from_slice(&utterance);
    let mut buf = audio::Buffer::default();
    let (ev1, paused) = buf
        .append_with_limit(&STANDARD.encode(&two_utterances), &vad_settings, 1)
        .unwrap();
    assert!(paused);
    assert_eq!(
        ev1.iter()
            .filter(|a| matches!(a, audio::Activity::Stopped { .. }))
            .count(),
        1
    );
    let (ev2, paused2) = buf.drain_ready_vad(&vad_settings, 2);
    assert!(!paused2);
    assert_eq!(
        ev2.iter()
            .filter(|a| matches!(a, audio::Activity::Stopped { .. }))
            .count(),
        1
    );

    // Raising silence_duration_ms after a deferred stop must not recheck or merge new speech.
    let mut buf2 = audio::Buffer::default();
    let (_, paused_cap) = buf2
        .append_with_limit(&STANDARD.encode(&two_utterances), &vad_settings, 1)
        .unwrap();
    assert!(paused_cap);
    assert!(buf2.has_deferred_stop());
    let mut raised_cfg = cfg.clone();
    raised_cfg["audio"]["input"]["turn_detection"]["silence_duration_ms"] = json!(5000);
    let raised_settings = audio::settings(&raised_cfg, false).unwrap();
    let (ev_after_raise, _) = buf2.drain_ready_vad(&raised_settings, 2);
    assert_eq!(
        ev_after_raise
            .iter()
            .filter(|a| matches!(a, audio::Activity::Stopped { .. }))
            .count(),
        1
    );
}

#[tokio::test]
async fn server_vad_drain_gates_implicit_response_and_rearms_idle_timer() {
    struct GatedTranscriber {
        gate: Arc<tokio::sync::Notify>,
        started: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl audio::Transcriber for GatedTranscriber {
        fn transcribe_stream(
            &self,
            req: audio::TranscriptionRequest,
        ) -> BoxFuture<'static, Result<audio::TranscriptStream, GatewayError>> {
            self.started.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let gate = self.gate.clone();
            let item_id = req.item_id;
            Box::pin(async move {
                let s = async_stream::try_stream! {
                    if item_id.starts_with("gate_") {
                        gate.notified().await;
                        yield audio::TranscriptEvent::Completed {
                            text: format!("gated:{item_id}"),
                            language: Some("en".into()),
                            truncated: false,
                        };
                    } else if item_id.starts_with("hold_") {
                        std::future::pending::<()>().await;
                    } else {
                        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
                        yield audio::TranscriptEvent::Completed {
                            text: "queued_vad_speech".into(),
                            language: Some("en".into()),
                            truncated: false,
                        };
                    }
                };
                Ok(Box::pin(s) as audio::TranscriptStream)
            })
        }
    }

    let gate = Arc::new(tokio::sync::Notify::new());
    let started = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let backend = Arc::new(Scripted::new(vec![vec![
        TurnEvent::TextDelta {
            text: "saw both".into(),
        },
        TurnEvent::Done {
            stop: StopReason::EndTurn,
        },
    ]]));
    let s = server_with_audio(
        backend.clone(),
        Some(Arc::new(GatedTranscriber {
            gate: gate.clone(),
            started: started.clone(),
        })),
        None,
    )
    .await;
    let mut c = connect(&s, false).await;
    emit(
        &mut c,
        json!({
            "type": "session.update",
            "session": {
                "output_modalities": ["text"],
                "audio": {
                    "input": {
                        "turn_detection": {
                            "type": "server_vad",
                            "threshold": 0.5,
                            "prefix_padding_ms": 300,
                            "silence_duration_ms": 500,
                            "create_response": false,
                            "interrupt_response": false,
                            "idle_timeout_ms": 6000
                        },
                        "transcription": {"model": "qwen3-asr"}
                    }
                }
            }
        }),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // Fill 31 slots with held items (deleted below) + 1 gated item (32 total = full capacity).
    let quiet_b64 = STANDARD.encode(vec![0u8; 4800]);
    let hold_parts: Vec<Value> = (0..16)
        .map(|_| json!({"type": "input_audio", "audio": quiet_b64}))
        .collect();
    create(
        &mut c,
        json!({"type": "message", "id": "hold_0", "role": "user", "content": hold_parts}),
        Value::Null,
        false,
    )
    .await;
    let hold_parts_2: Vec<Value> = (0..15)
        .map(|_| json!({"type": "input_audio", "audio": quiet_b64}))
        .collect();
    create(
        &mut c,
        json!({"type": "message", "id": "hold_1", "role": "user", "content": hold_parts_2}),
        Value::Null,
        false,
    )
    .await;
    create(
        &mut c,
        json!({
            "type": "message",
            "id": "gate_0",
            "role": "user",
            "content": [{"type": "input_audio", "audio": quiet_b64}]
        }),
        Value::Null,
        false,
    )
    .await;
    tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while started.load(std::sync::atomic::Ordering::SeqCst)
            < super::MAX_INFLIGHT_TRANSCRIPTIONS
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    // Queue one completed VAD utterance while at full capacity.
    let loud_sample = 16000i16.to_le_bytes();
    let mut utterance = Vec::with_capacity(48 * (200 + 600));
    for _ in 0..(24 * 200) {
        utterance.extend_from_slice(&loud_sample);
    }
    utterance.extend(std::iter::repeat_n(0u8, 48 * 600));
    emit(
        &mut c,
        json!({"type": "input_audio_buffer.append", "audio": STANDARD.encode(&utterance)}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.speech_started");
    assert_eq!(recv(&mut c).await["type"], "input_audio_buffer.speech_stopped");

    // Request an implicit-history response, then delete hold_0 and hold_1 so only gate_0
    // remains, then release gate_0: the queued VAD utterance must drain BEFORE response
    // starts and be included in the turn's input!
    emit(&mut c, json!({"type": "response.create"})).await;
    emit(&mut c, json!({"type": "conversation.item.delete", "item_id": "hold_0"})).await;
    emit(&mut c, json!({"type": "conversation.item.delete", "item_id": "hold_1"})).await;
    gate.notify_waiters();

    let done = until(&mut c, "response.done").await;
    assert_eq!(done.last().unwrap()["response"]["status"], "completed");
    let turn_items = &backend.turns()[0].items;
    let texts: Vec<&str> = turn_items
        .iter()
        .filter_map(|item| match item {
            Item::Message { content, .. } => content.first().and_then(|p| match p {
                Part::Text { text: t } => Some(t.as_str()),
                _ => None,
            }),
            _ => None,
        })
        .collect();
    assert!(
        texts.contains(&"gated:gate_0") && texts.contains(&"queued_vad_speech"),
        "implicit response must include both gate_0 and drained VAD utterance, got {texts:?}"
    );

    // Direct check that drain_pending_vad_commits restores the idle deadline when
    // create_response=false and idle_timeout_ms is configured.
    let gateway = Arc::new(Gateway::new(
        Arc::new(Scripted::default()),
        ModelMap::single("served-model"),
    ));
    let session = gateway.sessions.create("sess_idle_drain");
    let mut cfg = protocol::defaults("served-model", false, false);
    cfg["audio"]["input"]["turn_detection"]["idle_timeout_ms"] = json!(6000);
    cfg["audio"]["input"]["turn_detection"]["create_response"] = json!(false);
    let mut conn = Connection {
        gateway,
        session,
        session_id: "sess_idle_drain".into(),
        config: cfg,
        beta: false,
        transcription: false,
        conversation_id: "conv_idle_drain".into(),
        tape: Default::default(),
        audio: Default::default(),
        active: None,
        cancel: None,
        idle: None,
        usage: None,
        turn_usage: None,
        next_generation_id: 0,
        transcriptions: Default::default(),
        transcription_states: Default::default(),
        pending_vad_commits: Default::default(),
        pending_response: None,
        poll_cursor: 0,
    };
    conn.pending_vad_commits.push_back(super::PendingVadCommit {
        item_id: "queued_idle_item".into(),
        format: "pcm16".into(),
        audio: vec![0u8; 4800],
        create_response: false,
    });
    assert!(conn.idle.is_none());
    let drained = conn.drain_pending_vad_commits().await;
    assert!(drained.iter().any(|e| e["type"] == "input_audio_buffer.committed"));
    assert!(
        conn.idle.is_some(),
        "drain_pending_vad_commits must restore idle timer when connection returns to idle"
    );

    // Direct check that draining a deferred stop with create_response=true while an implicit
    // pending_response already exists commits the audio cleanly without emitting a spurious
    // "conversation already has an active response" error.
    let mut cfg_defer = protocol::defaults("served-model", false, false);
    cfg_defer["audio"]["input"]["turn_detection"] = json!({
        "type": "server_vad",
        "threshold": 0.5,
        "prefix_padding_ms": 300,
        "silence_duration_ms": 500,
        "create_response": true,
        "interrupt_response": false
    });
    let defer_settings = audio::settings(&cfg_defer, false).unwrap();
    let gw_defer = Arc::new(Gateway::new(
        Arc::new(Scripted::default()),
        ModelMap::single("served-model"),
    ));
    let sess_defer = gw_defer.sessions.create("sess_defer_replay");
    let mut conn_defer = Connection {
        gateway: gw_defer,
        session: sess_defer,
        session_id: "sess_defer_replay".into(),
        config: cfg_defer,
        beta: false,
        transcription: false,
        conversation_id: "conv_defer_replay".into(),
        tape: Default::default(),
        audio: Default::default(),
        active: None,
        cancel: None,
        idle: None,
        usage: None,
        turn_usage: None,
        next_generation_id: 0,
        transcriptions: Default::default(),
        transcription_states: Default::default(),
        pending_vad_commits: Default::default(),
        pending_response: Some(super::PendingResponse {
            id: "resp_pending_implicit".into(),
            overrides: json!({}),
            required_transcriptions: vec![("existing".into(), 0)],
            explicit_input: false,
            from_vad: false,
        }),
        poll_cursor: 0,
    };
    let (_, paused) = conn_defer
        .audio
        .append_with_limit(&STANDARD.encode(&utterance), &defer_settings, 0)
        .unwrap();
    assert!(paused && conn_defer.audio.has_deferred_stop());
    let replayed = conn_defer.drain_pending_vad_commits().await;
    assert!(replayed.iter().any(|e| e["type"] == "input_audio_buffer.committed"));
    assert!(
        !replayed.iter().any(|e| e["type"] == "error"),
        "deferred replay with implicit pending_response must not emit spurious error: {replayed:?}"
    );
}

#[tokio::test]
async fn tts_elastic_eviction_emits_response_cancelled_and_drops_stale_generation_frames() {
    struct EvictingThenHealthySynth {
        calls: Arc<std::sync::atomic::AtomicUsize>,
        seen_gens: Arc<std::sync::Mutex<Vec<u64>>>,
    }
    impl audio::Synthesizer for EvictingThenHealthySynth {
        fn synthesize_stream(
            &self,
            req: audio::SynthesisRequest,
            mut text_rx: tokio::sync::mpsc::Receiver<String>,
            _cancel: tokio::sync::watch::Receiver<bool>,
        ) -> BoxFuture<'static, Result<audio::AudioChunkStream, GatewayError>> {
            let n = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut gens = self.seen_gens.lock().unwrap();
            let prev_gen = gens.first().copied().unwrap_or(req.generation_id);
            gens.push(req.generation_id);
            drop(gens);
            Box::pin(async move {
                match n {
                    0 => {
                        // Mid-stream eviction for primary KV reclaim.
                        let s = async_stream::try_stream! {
                            let _ = text_rx.recv().await;
                            yield audio::AudioChunk {
                                generation_id: req.generation_id,
                                seq: 0,
                                bytes: vec![0x11u8; 480],
                                duration_ms: 10,
                            };
                            Err(GatewayError::new(
                                ErrorKind::Overloaded,
                                "elastic tts evicted for primary KV",
                            )
                            .with_code("evicted_for_primary_kv"))?;
                        };
                        Ok(Box::pin(s) as audio::AudioChunkStream)
                    }
                    1 => {
                        // Cold wake stage timeout -> sidecar_busy.
                        Err(GatewayError::new(
                            ErrorKind::Overloaded,
                            "elastic tts stage timeout (500 ms)",
                        )
                        .with_code("sidecar_busy"))
                    }
                    _ => {
                        // Recovered turn: inject a stale-generation chunk from evicted turn 0
                        // before yielding the valid chunk for the current generation.
                        let s = async_stream::try_stream! {
                            let _ = text_rx.recv().await;
                            yield audio::AudioChunk {
                                generation_id: prev_gen,
                                seq: 99,
                                bytes: vec![0xEEu8; 480],
                                duration_ms: 10,
                            };
                            yield audio::AudioChunk {
                                generation_id: req.generation_id,
                                seq: 0,
                                bytes: vec![0x42u8; 480],
                                duration_ms: 10,
                            };
                        };
                        Ok(Box::pin(s) as audio::AudioChunkStream)
                    }
                }
            })
        }
    }

    let backend = Scripted::new(vec![
        vec![
            TurnEvent::TextDelta {
                text: "evicted turn".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "busy turn".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
        vec![
            TurnEvent::TextDelta {
                text: "recovered turn".into(),
            },
            TurnEvent::Done {
                stop: StopReason::EndTurn,
            },
        ],
    ]);
    let seen_gens = Arc::new(std::sync::Mutex::new(Vec::new()));
    let synth = Arc::new(EvictingThenHealthySynth {
        calls: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        seen_gens: Arc::clone(&seen_gens),
    });
    let s = server_with_audio(Arc::new(backend), None, Some(synth)).await;
    let mut c = connect(&s, false).await;

    emit(
        &mut c,
        json!({"type":"session.update","session":{"output_modalities":["audio"],"audio":{"input":{"turn_detection":null}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    // 1) Mid-stream elastic eviction emits `response.cancelled` with `reason: "evicted"`
    //    and `response_generation_id`, followed by cancelled `response.done`.
    emit(&mut c, json!({"type":"response.create"})).await;
    let ev1 = until(&mut c, "response.done").await;
    let cancelled = ev1
        .iter()
        .find(|e| e["type"] == "response.cancelled")
        .expect("eviction must emit response.cancelled");
    assert_eq!(cancelled["reason"], "evicted");
    let evicted_gen = cancelled["response_generation_id"]
        .as_u64()
        .expect("response_generation_id");
    assert_eq!(evicted_gen, seen_gens.lock().unwrap()[0]);
    let done1 = ev1.last().unwrap();
    assert_eq!(done1["response"]["status"], "cancelled");
    assert_eq!(done1["response"]["status_details"]["reason"], "evicted");

    // 2) Stage timeout emits `error` with `code: "sidecar_busy"` + failed `response.done`.
    emit(&mut c, json!({"type":"response.create"})).await;
    let ev2 = until(&mut c, "response.done").await;
    assert!(ev2
        .iter()
        .any(|e| e["type"] == "error" && e["error"]["code"] == "sidecar_busy"));
    assert_eq!(ev2.last().unwrap()["response"]["status"], "failed");
    assert_eq!(
        ev2.last().unwrap()["response"]["status_details"]["error"]["code"],
        "sidecar_busy"
    );

    // 3) Recovered turn strictly advances generation_id and drops stale-generation audio frames.
    emit(&mut c, json!({"type":"response.create"})).await;
    let ev3 = until(&mut c, "response.done").await;
    assert_eq!(ev3.last().unwrap()["response"]["status"], "completed");
    let deltas: Vec<Vec<u8>> = ev3
        .iter()
        .filter(|e| e["type"] == "response.output_audio.delta")
        .map(|e| STANDARD.decode(e["delta"].as_str().unwrap()).unwrap())
        .collect();
    assert_eq!(
        deltas,
        vec![vec![0x42u8; 480]],
        "stale audio frame from evicted generation must be dropped"
    );
    let gens = seen_gens.lock().unwrap().clone();
    assert_eq!(gens.len(), 3);
    assert!(
        gens[0] < gens[1] && gens[1] < gens[2],
        "generation_id must strictly advance across eviction and busy errors: {gens:?}"
    );
}

#[tokio::test]
async fn asr_elastic_sidecar_busy_propagates_code_in_realtime_transcription_failed() {
    struct BusyTranscriber;
    impl audio::Transcriber for BusyTranscriber {
        fn transcribe_stream(
            &self,
            _req: audio::TranscriptionRequest,
        ) -> BoxFuture<'static, Result<audio::TranscriptStream, GatewayError>> {
            Box::pin(async {
                Err(GatewayError::new(
                    ErrorKind::Overloaded,
                    "elastic asr stage timeout (500 ms)",
                )
                .with_code("sidecar_busy"))
            })
        }
    }

    let backend = Scripted::default();
    let s = server_with_audio(Arc::new(backend), Some(Arc::new(BusyTranscriber)), None).await;
    let mut c = connect(&s, false).await;

    emit(
        &mut c,
        json!({"type":"session.update","session":{"audio":{"input":{"turn_detection":null,"transcription":{"model":"qwen3-asr"}}}}}),
    )
    .await;
    assert_eq!(recv(&mut c).await["type"], "session.updated");

    let pcm = vec![0x10u8; 4800];
    emit(
        &mut c,
        json!({"type":"input_audio_buffer.append","audio":STANDARD.encode(&pcm)}),
    )
    .await;
    emit(&mut c, json!({"type":"input_audio_buffer.commit"})).await;
    let events = until(&mut c, "conversation.item.input_audio_transcription.failed").await;
    let failed = events.last().unwrap();
    assert_eq!(failed["error"]["code"], "sidecar_busy");
}
