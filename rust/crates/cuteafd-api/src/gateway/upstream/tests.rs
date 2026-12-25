use super::*;
use crate::gateway::turn::*;
use axum::{routing::{get, post}, Router, response::IntoResponse};
use futures::StreamExt;

fn backend(flavor: Flavor) -> Upstream {
    let mut config = UpstreamConfig::new("http://localhost/v1",flavor,"test-model");
    config.capabilities.json_schema = true;
    config.capabilities.strict_tools = true;
    Upstream::new(config).unwrap()
}
fn turn() -> TurnRequest { TurnRequest { model: "test-model".into(), items: vec![Item::Message { role: Role::User, content: vec![Part::text("hello")] }], ..Default::default() } }
#[test]
fn chat_mapping_preserves_reasoning_tools_images_and_controls() {
    let mut turn = turn();
    turn.system = Some("system".into());
    turn.items.extend([
        Item::Reasoning { text: "plan".into(), signature: None },
        Item::Message { role: Role::Assistant, content: vec![Part::text("checking")] },
        Item::ToolCall { id: "call_1".into(), name: "check".into(), arguments: "{}".into() },
        Item::ToolCall { id: "call_2".into(), name: "check".into(), arguments: "{}".into() },
        Item::ToolResult { call_id: "call_1".into(), content: vec![Part::text("yes")], is_error: false },
        Item::Message { role: Role::User, content: vec![Part::Image { source: ImageSource::Base64 { media_type:"image/png".into(), data:"abc".into() }, detail:Some("low".into()) }] },
    ]);
    turn.tools.push(ToolSpec { name:"check".into(), description:None, parameters:json!({"type":"object"}), strict:true });
    turn.parallel_tool_calls = Some(false);
    turn.sampling.temperature = Some(0.2);
    turn.max_output_tokens = Some(256);
    turn.response_format = Some(json!({"name":"test","schema":{"type":"object"},"strict":true}));
    let request = backend(Flavor::OpenaiChat).map_request(&turn).unwrap();
    assert_eq!(request["messages"][2]["reasoning_content"], "plan");
    assert_eq!(request["messages"][2]["tool_calls"].as_array().unwrap().len(), 2);
    assert_eq!(request["messages"][2]["content"], "checking");
    assert_eq!(request["messages"][4]["content"][0]["image_url"]["url"], "data:image/png;base64,abc");
    assert_eq!(request["stream_options"]["include_usage"], true);
    assert_eq!(request["response_format"]["type"], "json_schema");
    assert!(request.get("thinking").is_none());
}
#[tokio::test]
async fn strict_tools_use_configured_endpoint_without_silent_downgrade() {
    let (url,task) = server(Router::new().route("/beta/chat/completions",post(|| async {
        ([("content-type","text/event-stream")],"data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n")
    }))).await;
    let mut config = UpstreamConfig::new(url,Flavor::OpenaiChat,"test");
    config.thinking_toggle = true;
    config.capabilities.strict_tools = true;
    config.strict_tools_path = Some("/beta/chat/completions".into());
    let upstream = Upstream::new(config).unwrap();
    let mut turn = turn();
    turn.tools.push(ToolSpec { name:"check".into(),description:None,parameters:json!({"type":"object"}),strict:true });
    assert!(upstream.start(turn.clone()).await.is_ok());
    turn.response_format = Some(json!({"type":"json_schema","json_schema":{"schema":{"type":"object"}}}));
    let error = upstream.map_request(&turn).unwrap_err();
    assert_eq!(error.kind,ErrorKind::Unsupported);
    assert_eq!(error.param.as_deref(),Some("response_format"));
    turn.response_format = Some(json!({"type":"json_object"}));
    assert_eq!(upstream.map_request(&turn).unwrap()["response_format"]["type"],"json_object");
    task.abort();
}
#[test]
fn namespaced_tools_use_legal_wire_names_consistently() {
    let mut turn = turn();
    turn.tools.push(ToolSpec { name:"functions.apply_patch".into(),description:None,parameters:json!({"type":"object"}),strict:false });
    turn.tool_choice = ToolChoice::Named { name:"functions.apply_patch".into() };
    turn.items.push(Item::ToolCall { id:"call".into(),name:"functions.apply_patch".into(),arguments:"{}".into() });
    for flavor in [Flavor::OpenaiChat,Flavor::Anthropic] {
        let wire = backend(flavor).map_request(&turn).unwrap().to_string();
        assert!(!wire.contains("functions.apply_patch"));
        assert!(wire.contains("\"apply_patch\""), "unique local name goes on the wire: {wire}");
    }
}

/// Live Codex run (2026-10-09): Codex declares `functions.exec` (a custom
/// tool) and its prompt says "call exec". A hashed wire name made the model
/// call the undeclared `exec`, which then rendered as a plain function call
/// and Codex aborted with "incompatible payload".
#[test]
fn codex_namespaced_tools_round_trip_by_local_name() {
    let mut turn = turn();
    for name in ["functions.exec", "functions.wait", "collaboration.wait_agent", "clock.sleep", "web.wait"] {
        turn.tools.push(ToolSpec { name: name.into(), description: None, parameters: json!({"type":"object"}), strict: false });
    }
    let names = mapping::WireNames::new(&turn);
    assert_eq!(names.wire("functions.exec"), "exec");
    assert_eq!(names.wire("clock.sleep"), "sleep");
    assert_eq!(names.wire("functions.wait"), "functions__wait", "ambiguous local names stay qualified");
    assert_eq!(names.wire("web.wait"), "web__wait");
    for (sent, original) in [("exec", "functions.exec"), ("functions.exec", "functions.exec"), ("functions__wait", "functions.wait"),
        ("sleep", "clock.sleep"), ("wait_agent", "collaboration.wait_agent")] {
        assert_eq!(names.original(sent), original, "{sent}");
    }
    assert_eq!(names.original("wait"), "wait", "ambiguous local name is not guessed");
    let request = backend(Flavor::OpenaiChat).map_request(&turn).unwrap();
    let declared: Vec<&str> = request["tools"].as_array().unwrap().iter().map(|t| t["function"]["name"].as_str().unwrap()).collect();
    assert!(declared.contains(&"exec") && declared.iter().all(|n| !n.starts_with("cf_")));
}

#[test]
fn thinking_quirks_are_opt_in_and_reject_forced_thinking_tools() {
    let mut config = UpstreamConfig::new("http://localhost/v1", Flavor::OpenaiChat,"test-model");
    config.thinking_toggle = true;
    let upstream = Upstream::new(config).unwrap();
    let mut turn = turn();
    turn.tools.push(ToolSpec { name: "f".into(), description: None, parameters: json!({"type":"object"}), strict: false });
    turn.tool_choice = ToolChoice::Required;
    // Default thinking yields to a forced tool choice (live Realtime run, 2026-10-10).
    assert_eq!(upstream.map_request(&turn).unwrap()["thinking"]["type"], "disabled");
    turn.reasoning.enabled = Some(true);
    assert!(upstream.map_request(&turn).is_err(), "explicit thinking plus forced tool is refused");
    turn.reasoning.enabled = Some(false);
    assert_eq!(upstream.map_request(&turn).unwrap()["thinking"]["type"], "disabled");
}
#[test]
fn anthropic_mapping_groups_blocks_and_round_trips_thinking() {
    let mut turn = turn();
    turn.items.extend([
        Item::Reasoning { text:"plan".into(), signature:Some("signature".into()) },
        Item::ToolCall { id:"a".into(),name:"check".into(),arguments:"{}".into() },
        Item::ToolResult { call_id:"a".into(),content:vec![Part::text("ok")],is_error:true },
    ]);
    turn.reasoning.enabled = Some(true);
    turn.reasoning.effort = Some("high".into());
    let request = backend(Flavor::Anthropic).map_request(&turn).unwrap();
    assert_eq!(request["messages"][1]["content"][0]["signature"], "signature");
    assert_eq!(request["messages"][1]["content"][1]["type"], "tool_use");
    assert_eq!(request["messages"][2]["content"][0]["is_error"], true);
    assert_eq!(request["output_config"]["effort"], "high");
}
#[test]
fn sse_decoder_handles_split_utf8_crlf_multiline_comments_and_done() {
    let bytes = ": keepalive\r\ndata: {\r\ndata: \"text\":\"caf\u{e9}\"}\r\n\r\ndata: [DONE]\n\n".as_bytes();
    let mut decoder = sse::Decoder::default();
    let mut frames = Vec::new();
    for byte in bytes { frames.extend(decoder.feed(&[*byte]).unwrap()); }
    assert_eq!(frames, ["{\n\"text\":\"caf\u{e9}\"}", "[DONE]"]);
}
async fn parse(body: &str, flavor: Flavor) -> Result<Vec<TurnEvent>, GatewayError> {
    let stream = futures::stream::iter(body.as_bytes().chunks(3).map(|c| Ok::<_, ()>(bytes::Bytes::copy_from_slice(c))).collect::<Vec<_>>());
    sse::events(stream, flavor, Exchange::new(Tape::default(),flavor,json!({}),200)).collect::<Vec<_>>().await.into_iter().collect()
}
#[tokio::test]
async fn chat_sse_orders_sparse_tool_indices_and_usage_before_done() {
    let body = concat!(
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":3,\"id\":\"a\",\"function\":{\"name\":\"check\",\"arguments\":\"{\"}},{\"index\":0,\"id\":\"b\",\"function\":{\"name\":\"run\",\"arguments\":\"{}\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":3,\"function\":{\"arguments\":\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":100,\"completion_tokens\":20,\"prompt_cache_hit_tokens\":80,\"completion_tokens_details\":{\"reasoning_tokens\":10}}}\n\n",
        "data: [DONE]\n\n");
    let events = parse(body, Flavor::OpenaiChat).await.unwrap();
    assert_eq!(events[0], TurnEvent::ReasoningDelta { text:"plan".into() });
    assert!(events.contains(&TurnEvent::ToolCallStart { index:3,id:"a".into(),name:"check".into() }));
    assert_eq!(events.last(),Some(&TurnEvent::Done { stop:StopReason::ToolUse }));
    let usage = events.iter().filter_map(|e| if let TurnEvent::Usage { usage } = e { Some(*usage) } else { None }).last().unwrap();
    assert_eq!((usage.input_tokens,usage.cached_input_tokens,usage.reasoning_tokens),(100,80,10));
}
#[tokio::test]
async fn disconnect_and_stream_error_are_errors() {
    assert!(parse("data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n",Flavor::OpenaiChat).await.is_err());
    assert!(parse("data: {\"error\":{\"message\":\"secret\"}}\n\n",Flavor::OpenaiChat).await.is_err());
    assert!(parse("data: [DONE]\n\n",Flavor::OpenaiChat).await.is_err());
}
#[tokio::test]
async fn anthropic_sse_thinking_signature_cached_usage_and_pause() {
    let body = concat!(
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":5,\"cache_read_input_tokens\":10,\"cache_creation_input_tokens\":7}}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"plan\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"sig\"}}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"pause_turn\"},\"usage\":{\"output_tokens\":12,\"output_tokens_details\":{\"thinking_tokens\":9}}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n");
    let events = parse(body,Flavor::Anthropic).await.unwrap();
    assert!(events.contains(&TurnEvent::ReasoningSignature { signature:"sig".into() }));
    assert_eq!(events.last(),Some(&TurnEvent::Done { stop:StopReason::PauseTurn }));
    let TurnEvent::Usage { usage } = events[events.len()-2] else { panic!("usage missing") };
    assert_eq!((usage.input_tokens,usage.cached_input_tokens,usage.cache_creation_input_tokens,usage.reasoning_tokens),(22,10,7,9));
}
#[test]
fn errors_bound_and_do_not_echo_upstream_bodies() {
    assert_eq!(http_error(429).kind,ErrorKind::RateLimited);
    assert_eq!(http_error(503).kind,ErrorKind::Overloaded);
    assert_eq!(http_error(401).upstream_status,Some(401));
    assert!(Upstream::new(UpstreamConfig::new("https://user:secret@example.com",Flavor::OpenaiChat,"test")).is_err());
}
async fn server(app: Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(async move { axum::serve(listener,app).await.unwrap(); });
    (format!("http://{addr}"),task)
}
#[tokio::test]
async fn http_status_is_reported_before_start_returns() {
    for (header,kept) in [("7",true),("Fri, 25 Dec 2026 08:00:00 GMT",true),("99999999999",true),("soon",false),("-1",false),("+30",false)] {
        let (url, task) = server(Router::new().route("/chat/completions",post(move || async move { (axum::http::StatusCode::TOO_MANY_REQUESTS,[("retry-after",header)],"never expose this upstream body") }))).await;
        let upstream = Upstream::new(UpstreamConfig::new(url,Flavor::OpenaiChat,"test")).unwrap();
        let error = match upstream.start(turn()).await { Err(e) => e, Ok(_) => panic!("expected error") };
        assert_eq!(error.status(),429);
        assert_eq!(error.anthropic_response().headers().get("retry-after").map(|v| v.to_str().unwrap()),kept.then_some(header));
        assert!(!error.message.contains("expose"));
        task.abort();
    }
}
/// Prompt counts may come at the start, only in `message_delta`, or be corrected there in part.
#[tokio::test]
async fn anthropic_prompt_counts_merge_from_message_delta() {
    for (start,delta,expected) in [
        (json!({}),json!({"input_tokens":5,"cache_read_input_tokens":80,"cache_creation_input_tokens":7}),(92,80,7)),
        (json!({"input_tokens":5,"cache_read_input_tokens":80,"cache_creation_input_tokens":7}),json!({}),(92,80,7)),
        (json!({"input_tokens":5,"cache_read_input_tokens":80,"cache_creation_input_tokens":7}),json!({"cache_read_input_tokens":90}),(102,90,7)),
        (json!({"input_tokens":85,"cache_read_input_tokens":0}),json!({"input_tokens":5,"cache_read_input_tokens":80,"cache_creation_input_tokens":null}),(85,80,0)),
    ] {
        let mut delta = delta;
        delta["output_tokens"] = json!(12);
        let body = [json!({"type":"message_start","message":{"usage":start}}),
            json!({"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":delta}),json!({"type":"message_stop"})]
            .map(|event| format!("data: {event}\n\n")).concat();
        let events = parse(&body,Flavor::Anthropic).await.unwrap();
        let TurnEvent::Usage { usage } = events[events.len()-2] else { panic!("usage missing") };
        assert_eq!((usage.input_tokens,usage.cached_input_tokens,usage.cache_creation_input_tokens),expected);
        assert_eq!(usage.output_tokens,12);
    }
}
#[tokio::test]
async fn models_metadata_is_discovered_and_missing_listing_is_nonfatal() {
    let (url,task) = server(Router::new().route("/models",get(|| async { axum::Json(json!({"data":[{"id":"test","context_window":1000,"max_output_tokens":100,"input_modalities":["text","image"]}]})) }))).await;
    let upstream = Upstream::new(UpstreamConfig::new(url,Flavor::OpenaiChat,"test")).unwrap().discover().await;
    assert!(upstream.capabilities().vision);
    assert_eq!(upstream.models()[0].context_tokens,Some(1000));
    task.abort();
}
/// Explicit opt-in test capture: allowlisted endpoints/models, invented scratch prompts only.
#[tokio::test]
#[ignore = "paid provider capture; requires keys and scratch cases"]
async fn capture_scratch_fixtures() {
    use crate::gateway::record::{Sanitizer, TapeSink};
    #[derive(Default)]
    struct Collector(std::sync::Mutex<Vec<Value>>);
    impl TapeSink for Collector {
        fn record(&self, kind:&str, entry:Value) { self.0.lock().unwrap().push(json!({"kind":kind,"entry":entry})); }
    }
    fn merge(target:&mut Value, patch:&Value) {
        if let (Some(target),Some(patch)) = (target.as_object_mut(),patch.as_object()) {
            for (key,value) in patch { if value.is_object() && target.get(key).is_some_and(Value::is_object) { merge(target.get_mut(key).unwrap(),value); } else { target.insert(key.clone(),value.clone()); } }
        }
    }
    let cases:Vec<Value> = serde_json::from_slice(&std::fs::read(cuteafd_core::paths::builds_root().unwrap().join("api-gateway/scratch/upstream-cases.json")).unwrap()).unwrap();
    let directory = cuteafd_core::paths::crate_manifest_dir("cuteafd-api").join("tests/fixtures/gateway/upstream");
    std::fs::create_dir_all(&directory).unwrap();
    let sanitizer = Sanitizer::from_env([]);
    for case in cases {
        let flavor:Flavor = case["flavor"].as_str().unwrap().parse().unwrap();
        let mut value = serde_json::to_value(TurnRequest::default()).unwrap();
        merge(&mut value,&case["turn"]);
        let mut turn:TurnRequest = serde_json::from_value(value).unwrap();
        let collector = Arc::new(Collector::default());
        turn.tape = Tape(Some(collector.clone()));
        let provider = case["provider"].as_str().unwrap_or("deepseek");
        let (base,key_env) = match provider {
            "deepseek" => (match flavor { Flavor::OpenaiChat => "https://api.deepseek.com",Flavor::Anthropic => "https://api.deepseek.com/anthropic" }.to_string(),"DEEPSEEK_API_KEY"),
            "openrouter" => {
                assert!(turn.model.starts_with("xiaomi/") || turn.model.starts_with("qwen/"));
                ("https://openrouter.ai/api/v1".into(),"OPENROUTER_API_KEY")
            }
            "litellm" => {
                assert!(["claude/xiaomi/","claude/qwen/","claude/z-ai/","claude/moonshotai/","claude/deepseek/"].iter().any(|prefix| turn.model.starts_with(prefix)));
                (format!("{}/v1",std::env::var("LITELLM_BASE_URL").expect("private endpoint env required").trim_end_matches('/')),"LITELLM_API_KEY")
            }
            _ => panic!("provider not allowed by capture test"),
        };
        let mut config = UpstreamConfig::new(base,flavor,turn.model.clone());
        config.key = Some(std::env::var(key_env).expect("provider key must be set"));
        config.thinking_toggle = case["thinking"].as_bool().unwrap_or(false);
        config.capabilities.strict_tools = case["strict_tools"].as_bool().unwrap_or(false);
        config.capabilities.json_schema = case["json_schema"].as_bool().unwrap_or(false);
        config.strict_tools_path = case["strict_path"].as_str().map(str::to_string);
        let upstream = Upstream::new(config).unwrap();
        let result = match upstream.start(turn.clone()).await {
            Ok(stream) => stream.collect::<Vec<_>>().await.into_iter().collect::<Result<Vec<_>,_>>(),
            Err(error) => Err(error),
        };
        let mut fixture = json!({"version":1,"flavor":flavor.name(),"deepseek_thinking":case["thinking"],"strict_tools":case["strict_tools"],"json_schema":case["json_schema"],"turn":turn,
            "entries":collector.0.lock().unwrap().clone()});
        match result { Ok(events) => fixture["expected_events"] = json!(events), Err(error) => { fixture["expected_error_status"] = json!(error.status()); } }
        sanitizer.value(&mut fixture);
        std::fs::write(directory.join(format!("{}.json",case["name"].as_str().unwrap())),serde_json::to_vec_pretty(&fixture).unwrap()).unwrap();
        println!("captured {}",case["name"]);
        if case["expect_success"].as_bool() == Some(true) { assert!(fixture["expected_events"].is_array(),"provider probe failed; sanitized error fixture recorded"); }
        if let Some(expected) = case.get("expected_json") {
            let text = fixture["expected_events"].as_array().unwrap().iter().filter_map(|event| if event["event"] == "text_delta" { event["text"].as_str() } else { None }).collect::<String>();
            let actual = serde_json::from_str::<Value>(&text).unwrap();
            if case["expect_schema_violation"].as_bool() == Some(true) { assert_ne!(actual,*expected,"expected provider schema violation changed"); }
            else { assert_eq!(actual,*expected,"schema was not honored"); }
        }
        if let Some(expected) = case.get("expected_tool_arguments") {
            let arguments = fixture["expected_events"].as_array().unwrap().iter().filter_map(|event| if event["event"] == "tool_call_delta" { event["arguments"].as_str() } else { None }).collect::<String>();
            assert_eq!(serde_json::from_str::<Value>(&arguments).unwrap(),*expected,"strict tool schema was not honored");
        }
        if case["followup"].as_bool() == Some(true) {
            let mut reasoning = String::new();
            let mut text = String::new();
            let mut signature = None;
            let mut calls:std::collections::BTreeMap<usize,(String,String,String)> = Default::default();
            for event in fixture["expected_events"].as_array().expect("thinking tool turn must succeed") {
                let event:TurnEvent = serde_json::from_value(event.clone()).unwrap();
                match event {
                    TurnEvent::ReasoningDelta { text:t } => reasoning.push_str(&t),
                    TurnEvent::ReasoningSignature { signature:s } => signature=Some(s),
                    TurnEvent::TextDelta { text:t } => text.push_str(&t),
                    TurnEvent::ToolCallStart { index,id,name } => { calls.insert(index,(id,name,String::new())); },
                    TurnEvent::ToolCallDelta { index,arguments } => calls.get_mut(&index).unwrap().2.push_str(&arguments),
                    _ => {}
                }
            }
            assert!(!calls.is_empty(),"thinking tool turn must call a tool");
            if !reasoning.is_empty() { turn.items.push(Item::Reasoning { text:reasoning,signature }); }
            if !text.is_empty() { turn.items.push(Item::Message { role:Role::Assistant,content:vec![Part::text(text)] }); }
            for (id,name,arguments) in calls.values() { turn.items.push(Item::ToolCall { id:id.clone(),name:name.clone(),arguments:arguments.clone() }); }
            for (id,_,_) in calls.values() { turn.items.push(Item::ToolResult { call_id:id.clone(),content:vec![Part::text("Cloudvale: sunny, 20 C")],is_error:false }); }
            collector.0.lock().unwrap().clear();
            let events:Result<Vec<_>,_> = upstream.start(turn.clone()).await.unwrap().collect::<Vec<_>>().await.into_iter().collect();
            let mut followup = json!({"version":1,"flavor":flavor.name(),"deepseek_thinking":case["thinking"],"strict_tools":case["strict_tools"],"json_schema":case["json_schema"],"turn":turn,
                "entries":collector.0.lock().unwrap().clone(),"expected_events":events.unwrap()});
            sanitizer.value(&mut followup);
            std::fs::write(directory.join(format!("{}-followup.json",case["name"].as_str().unwrap())),serde_json::to_vec_pretty(&followup).unwrap()).unwrap();
            println!("captured {} followup",case["name"]);
        }
    }
}
#[tokio::test]
async fn dropping_turn_stream_closes_http_body() {
    use std::sync::atomic::{AtomicBool,Ordering};
    struct Guard(std::sync::Arc<AtomicBool>);
    impl Drop for Guard { fn drop(&mut self) { self.0.store(true,Ordering::SeqCst); } }
    let dropped = Arc::new(AtomicBool::new(false));
    let marker = dropped.clone();
    let (url,task) = server(Router::new().route("/chat/completions",post(move || {
        let guard = Guard(marker.clone());
        async move {
            let stream = async_stream::stream! {
                let _guard = guard;
                yield Ok::<_,std::io::Error>(bytes::Bytes::from_static(b"data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n"));
                futures::future::pending::<()>().await;
            };
            ([("content-type","text/event-stream")],axum::body::Body::from_stream(stream)).into_response()
        }
    }))).await;
    let upstream = Upstream::new(UpstreamConfig::new(url,Flavor::OpenaiChat,"test")).unwrap();
    let stream = upstream.start(turn()).await.unwrap();
    drop(stream);
    tokio::time::timeout(Duration::from_secs(30),async { while !dropped.load(Ordering::SeqCst) { tokio::time::sleep(Duration::from_millis(10)).await; } }).await.unwrap();
    task.abort();
}

#[test]
fn structured_capabilities_are_opt_in_and_pcm16_is_wrapped_as_wav() {
    use base64::{Engine, engine::general_purpose::STANDARD};
    let upstream = Upstream::new(UpstreamConfig::new("http://localhost",Flavor::OpenaiChat,"test")).unwrap();
    let mut turn = turn();
    turn.tools.push(ToolSpec { name:"f".into(),description:None,parameters:json!({"type":"object"}),strict:true });
    assert_eq!(upstream.map_request(&turn).unwrap_err().param.as_deref(),Some("tools"));
    turn.tools.clear();
    turn.items.push(Item::Message { role:Role::User,content:vec![Part::Audio { format:"pcm16".into(),data:STANDARD.encode([1,0,2,0]),transcript:None }] });
    let request = upstream.map_request(&turn).unwrap();
    let audio = &request["messages"][1]["content"][0]["input_audio"];
    assert_eq!(audio["format"],"wav");
    let wav = STANDARD.decode(audio["data"].as_str().unwrap()).unwrap();
    assert_eq!(&wav[..4],b"RIFF");
    assert_eq!(&wav[8..16],b"WAVEfmt ");
    assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()),24000);
    assert_eq!(&wav[44..],&[1,0,2,0]);
    turn.items.push(Item::Message { role:Role::User,content:vec![Part::Audio { format:"pcm16".into(),data:STANDARD.encode([1]),transcript:None }] });
    assert_eq!(upstream.map_request(&turn).unwrap_err().param.as_deref(),Some("audio"));
}
#[tokio::test]
async fn nested_model_metadata_resolves_served_model_capabilities() {
    let (url,task) = server(Router::new().route("/models",get(|| async { axum::Json(json!({"data":[
        {"id":"other","architecture":{"input_modalities":["text"]}},
        {"id":"test","context_length":1050000,"top_provider":{"max_completion_tokens":131072},
         "architecture":{"input_modalities":["text","image","audio"]},"supported_parameters":["structured_outputs","tools","reasoning"]}
    ]})) }))).await;
    let upstream = Upstream::new(UpstreamConfig::new(url,Flavor::OpenaiChat,"test")).unwrap().discover().await;
    let caps = upstream.capabilities();
    assert!(caps.vision && caps.audio_in && caps.json_schema);
    assert!(!caps.strict_tools,"tools metadata alone is not a strict schema guarantee");
    assert_eq!(upstream.models()[0].context_tokens,Some(1050000));
    let mut turn = turn();turn.response_format=Some(json!({"type":"json_schema","json_schema":{"name":"test","schema":{"type":"object"},"strict":true}}));
    assert!(upstream.map_request(&turn).is_ok());
    task.abort();
}

#[test]
fn thinking_tool_loops_echo_reasoning_even_when_empty() {
    // Live Claude Code run (2026-10-09): the second tool round had no
    // reasoning, and the thinking-mode upstream rejected the follow-up.
    let mut turn = turn();
    turn.items.extend([
        Item::Reasoning { text: "look first".into(), signature: None },
        Item::ToolCall { id: "a".into(), name: "Read".into(), arguments: "{}".into() },
        Item::ToolResult { call_id: "a".into(), content: vec![Part::text("x")], is_error: false },
        Item::Message { role: Role::Assistant, content: vec![Part::text("editing")] },
        Item::ToolCall { id: "b".into(), name: "Edit".into(), arguments: "{}".into() },
        Item::ToolResult { call_id: "b".into(), content: vec![Part::text("ok")], is_error: false },
    ]);
    let mut config = UpstreamConfig::new("http://localhost/v1", Flavor::OpenaiChat, "test-model");
    config.thinking_toggle = true;
    let upstream = Upstream::new(config).unwrap();
    let request = upstream.map_request(&turn).unwrap();
    let assistants: Vec<&serde_json::Value> = request["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "assistant").collect();
    assert_eq!(assistants[0]["reasoning_content"], "look first");
    assert_eq!(assistants[1]["reasoning_content"], "");
    turn.reasoning.enabled = Some(false);
    let request = upstream.map_request(&turn).unwrap();
    assert!(request["messages"].as_array().unwrap().iter().all(|m| m.get("reasoning_content").is_none() || m["reasoning_content"] != ""));
    let plain = backend(Flavor::OpenaiChat).map_request(&turn).unwrap();
    assert!(plain["messages"].as_array().unwrap().iter().all(|m| m["reasoning_content"] != ""), "off without the switch");
}

#[tokio::test]
async fn chat_reasoning_alias_streams_without_double_counting() {
    let events = parse("data: {\"choices\":[{\"delta\":{\"reasoning\":\"plan\",\"reasoning_content\":\"plan\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n",Flavor::OpenaiChat).await.unwrap();
    assert_eq!(events.iter().filter(|e| matches!(e,TurnEvent::ReasoningDelta { .. })).count(),1);
}

#[tokio::test]
async fn responses_frontend_normalizes_flat_schema_for_chat_upstream() {
    use tower::ServiceExt;
    let seen = Arc::new(std::sync::Mutex::new(None));
    let captured = seen.clone();
    let (url,task) = server(Router::new().route("/chat/completions",post(move |axum::Json(request):axum::Json<Value>| {
        *captured.lock().unwrap() = Some(request);
        async { "data: {\"choices\":[{\"delta\":{\"content\":\"{}\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n" }
    }))).await;
    let mut config = UpstreamConfig::new(url,Flavor::OpenaiChat,"test");config.capabilities.json_schema=true;
    let app = crate::gateway::router(Arc::new(crate::gateway::Gateway::new(Arc::new(Upstream::new(config).unwrap()),crate::gateway::ModelMap::single("test"))));
    let format = json!({"type":"json_schema","name":"shape","schema":{"type":"object","additionalProperties":false},"strict":true});
    let request = axum::http::Request::builder().method("POST").uri("/v1/responses").header("content-type","application/json")
        .body(axum::body::Body::from(json!({"model":"test","input":"hello","text":{"format":format}}).to_string())).unwrap();
    let response = app.oneshot(request).await.unwrap();assert_eq!(response.status(),200);
    let mapped = seen.lock().unwrap().clone().unwrap();
    assert_eq!(mapped["response_format"],json!({"type":"json_schema","json_schema":{"name":"shape","schema":{"type":"object","additionalProperties":false},"strict":true}}));
    task.abort();
}
#[tokio::test]
async fn sse_errors_are_typed_before_and_after_first_output_without_provider_message() {
    for (flavor,error,kind) in [
        (Flavor::Anthropic,json!({"type":"error","error":{"type":"overloaded_error","message":"opaque-secret"}}),ErrorKind::Overloaded),
        (Flavor::Anthropic,json!({"type":"error","error":{"type":"rate_limit_error","message":"opaque-secret"}}),ErrorKind::RateLimited),
        (Flavor::OpenaiChat,json!({"error":{"code":429,"message":"opaque-secret"}}),ErrorKind::RateLimited),
        (Flavor::OpenaiChat,json!({"error":{"status":503,"message":"opaque-secret"}}),ErrorKind::Overloaded),
        (Flavor::OpenaiChat,json!({"error":{"code":"rate_limit_exceeded","message":"opaque-secret"}}),ErrorKind::RateLimited),
    ] {
        for output in [false,true] {
            let prefix = if !output { String::new() } else if flavor == Flavor::OpenaiChat {
                "data: {\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n".into()
            } else { "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hello\"}}\n\n".into() };
            let body = format!("{prefix}data: {error}\n\n");
            let (url,task) = server(Router::new().fallback(post(move || { let body=body.clone();async { body } }))).await;
            let upstream = Upstream::new(UpstreamConfig::new(url,flavor,"test")).unwrap();
            let error = match upstream.start(turn()).await {
                Err(error) => { assert!(!output); error },
                Ok(mut stream) => { assert!(output); assert!(matches!(stream.next().await.unwrap().unwrap(),TurnEvent::TextDelta { .. })); stream.next().await.unwrap().unwrap_err() },
            };
            assert_eq!(error.kind,kind);assert!(!error.message.contains("opaque-secret"));task.abort();
        }
    }
}

/// Live Pipecat run (2026-10-10): its warm-up response.create on an empty
/// conversation reached the upstream as a system-only prompt, rejected with
/// "Input must have at least 1 token".
#[test]
fn empty_conversation_gets_a_stand_in_user_turn() {
    let mut turn = turn();
    turn.items.clear();
    turn.system = Some("be brief".into());
    let chat = backend(Flavor::OpenaiChat).map_request(&turn).unwrap();
    let roles: Vec<&str> = chat["messages"].as_array().unwrap().iter().map(|m| m["role"].as_str().unwrap()).collect();
    assert_eq!(roles, ["system", "user"]);
    let anthropic = backend(Flavor::Anthropic).map_request(&turn).unwrap();
    assert_eq!(anthropic["messages"].as_array().unwrap().len(), 1);
    let normal = backend(Flavor::OpenaiChat).map_request(&self::turn()).unwrap();
    assert_eq!(normal["messages"].as_array().unwrap().len(), 1, "real turns are untouched");
}

#[test]
fn chat_tool_choice_none_omits_tools() {
    let mut turn = turn();
    turn.tools.push(ToolSpec { name: "f".into(), description: None, parameters: json!({"type":"object"}), strict: false });
    turn.tool_choice = ToolChoice::None;
    let chat = backend(Flavor::OpenaiChat).map_request(&turn).unwrap();
    assert!(chat.get("tools").is_none() && chat.get("tool_choice").is_none());
    turn.tool_choice = ToolChoice::Auto;
    assert_eq!(backend(Flavor::OpenaiChat).map_request(&turn).unwrap()["tools"].as_array().unwrap().len(), 1);
}

#[test]
fn no_forced_tool_choice_sends_the_named_tool_alone_with_auto() {
    let mut config = UpstreamConfig::new("http://localhost/v1", Flavor::OpenaiChat, "test-model");
    config.no_forced_tool_choice = true;
    let upstream = Upstream::new(config).unwrap();
    let mut turn = turn();
    for name in ["get_time", "other"] {
        turn.tools.push(ToolSpec { name: name.into(), description: None, parameters: json!({"type":"object"}), strict: false });
    }
    turn.tool_choice = ToolChoice::Named { name: "get_time".into() };
    let request = upstream.map_request(&turn).unwrap();
    assert_eq!(request["tool_choice"], "auto");
    let names: Vec<&str> = request["tools"].as_array().unwrap().iter().map(|t| t["function"]["name"].as_str().unwrap()).collect();
    assert_eq!(names, ["get_time"]);
    turn.tool_choice = ToolChoice::Required;
    let request = upstream.map_request(&turn).unwrap();
    assert_eq!(request["tool_choice"], "auto");
    assert_eq!(request["tools"].as_array().unwrap().len(), 2);
}

#[test]
fn ignore_eos_and_min_tokens_forward_to_openai_and_refuse_anthropic_upstream() {
    let mut turn = turn();
    turn.sampling.ignore_eos = true;
    turn.sampling.min_tokens = Some(12);

    let openai = Upstream::new(UpstreamConfig::new("http://localhost/v1", Flavor::OpenaiChat, "m")).unwrap();
    let req = openai.map_request(&turn).unwrap();
    assert_eq!(req["ignore_eos"], true);
    assert_eq!(req["min_tokens"], 12);

    let anthropic = Upstream::new(UpstreamConfig::new("http://localhost/v1", Flavor::Anthropic, "m")).unwrap();
    assert!(anthropic.map_request(&turn).is_err());

    turn.sampling.ignore_eos = false;
    assert!(anthropic.map_request(&turn).is_err());

    turn.sampling.min_tokens = Some(0);
    assert!(anthropic.map_request(&turn).is_ok());
}

#[test]
fn loaded_tools_map_to_each_upstream() {
    let tool = |name: &str| ToolSpec { name: name.into(), description: None, parameters: json!({"type":"object"}), strict: false };
    let mut turn = turn();
    turn.tools = vec![tool("find"), tool("weather")];
    turn.head_tools = Some(vec![tool("find"), tool("gone")]);
    turn.items.extend([
        Item::ToolCall { id: "c".into(), name: "find".into(), arguments: "{}".into() },
        Item::ToolResult { call_id: "c".into(), content: vec![Part::ToolAdded { tool: tool("weather") }], is_error: false },
        Item::Message { role: Role::System, content: vec![Part::ToolRemoved { name: "gone".into() }] },
    ]);
    let request = backend(Flavor::Anthropic).map_request(&turn).unwrap();
    let result = request["messages"].as_array().unwrap().last().unwrap();
    assert_eq!(result["content"][0]["content"], json!([{"type":"tool_reference","tool_name":"weather"}]));
    assert_eq!(request["tools"].as_array().unwrap().iter().map(|t| (t["name"].as_str().unwrap(), t["defer_loading"] == true)).collect::<Vec<_>>(),
        [("find", false), ("weather", true)]);
    assert!(request.get("system").is_none());
    let request = backend(Flavor::OpenaiChat).map_request(&turn).unwrap();
    let messages = request["messages"].as_array().unwrap();
    assert_eq!(messages[messages.len() - 2]["content"], "Tool \"weather\" is now available.\n");
    assert_eq!(messages[messages.len() - 1]["content"], "Tool \"gone\" is no longer available.\n");
    assert_eq!(request["tools"].as_array().unwrap().len(), 2);
}
