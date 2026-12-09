use super::*;
use crate::openai::{build, ModelEncoding, ModelProfile, NativeLimits};
use deepseek_recipe::stream::OutputChunk;
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::json;
use std::sync::Arc;
use super::super::glm5::{GlmOutputParser, GlmParserOptions, GlmStop};

fn fixture() -> Value {
    serde_json::from_str(include_str!("fixtures/goldens.json")).unwrap()
}

pub(crate) fn encoding() -> LingEncoding {
    let source = fixture();
    let id = |name: &str| source["markers"][name]["id"].as_u64().unwrap() as u32;
    LingEncoding::new(include_str!("fixtures/chat_template.jinja").to_owned(),
        LingTokenIds { eos: vec![id("<|endoftext|>"), id("<|role_end|>")],
            think_close: id("</think>"), tool_call: [id("<tool_call>"), id("</tool_call>")],
            turn_markers: TURN_MARKERS.iter().map(|(name, _)| id(name)).collect() },
        &source["generation"]).unwrap()
}

fn options(thinking: bool, names: Vec<String>) -> GlmPromptOptions {
    GlmPromptOptions { thinking, reasoning_effort: None, tool_names: names,
        tool_choice: GlmToolChoice::Auto, response_format: None }
}

fn compare_goldens(encoding: &LingEncoding) {
    for case in fixture()["cases"].as_array().unwrap() {
        let mut body = case["kwargs"].clone();
        body["messages"] = case["messages"].clone();
        body["tools"] = case["tools"].clone();
        // Chat API tool-call arguments arrive as a JSON string; the authentic
        // upstream Jinja oracle takes their decoded object.
        for message in body["messages"].as_array_mut().unwrap() {
            if let Some(calls) = message.get_mut("tool_calls").and_then(Value::as_array_mut) {
                for call in calls { call["function"]["arguments"] = json!(call["function"]["arguments"].to_string()); }
            }
        }
        let names = body["tools"].as_array().unwrap().iter()
            .map(|tool| tool["function"]["name"].as_str().unwrap().to_owned()).collect();
        let thinking = super::super::glm5::resolve_thinking(&body).unwrap();
        assert_eq!(encoding.render(&body, &options(thinking, names)).unwrap(),
            case["prompt"].as_str().unwrap(), "{}", case["name"]);
    }
}

#[test]
fn authentic_standalone_jinja_matches_minijinja() {
    compare_goldens(&encoding());
}

#[test]
fn defaults_and_client_overrides_stay_ling_only() {
    let profile = ModelProfile::new("ling-test", ModelEncoding::Ling3(Arc::new(encoding())));
    let mut body = json!({"model":"ling-test","messages":[{"role":"user","content":"Hello"}]});
    let built = build(&profile, NativeLimits::default(), &Default::default(), body.clone()).unwrap();
    assert!(built.prompt.ends_with("<role>ASSISTANT</role>\n<think>"));
    assert_eq!(built.sampling.temperature(), 1.);
    assert_eq!(built.sampling.top_p(), 0.95);
    assert_eq!(built.sampling.top_k(), Some(20));
    assert!(built.stop_token_ids.contains(&156892));
    assert!(built.stop_token_ids.contains(&156895));
    assert!(built.stop_token_ids.contains(&156896)); // tools disabled
    body["chat_template_kwargs"] = json!({"enable_thinking":false,"preserve_thinking":false});
    body["temperature"] = json!(0.);
    body["top_p"] = json!(1.);
    body["top_k"] = json!(0);
    let built = build(&profile, Default::default(), &Default::default(), body.clone()).unwrap();
    assert!(built.prompt.ends_with("<role>ASSISTANT</role>\n<think></think>"));
    assert_eq!(built.sampling.temperature(), 0.);
    assert_eq!(built.sampling.top_p(), 1.);
    assert_eq!(built.sampling.top_k(), None);
    body["chat_template_kwargs"]["preserve_thinking"] = json!("not-bool");
    assert!(build(&profile, Default::default(), &Default::default(), body).is_err());
}

#[test]
fn xml_implicit_think_close_is_chunk_invariant_and_schema_typed() {
    let tools = vec![ToolDefinition { name: "lookup".into(), description: None, strict: None,
        parameters: json!({"type":"object","properties":{
            "query":{"type":"string"}, "limit":{"type":"integer"}, "exact":{"type":"boolean"},
            "tags":{"type":"array"}
        }}) }];
    let output = "Need lookup.<tool_call>lookup\n<arg_key>query</arg_key>\n<arg_value>123 中文 \"raw\"</arg_value>\n<arg_key>limit</arg_key>\n<arg_value>2</arg_value>\n<arg_key>exact</arg_key>\n<arg_value>true</arg_value>\n<arg_key>tags</arg_key>\n<arg_value>[\"x\",\"y\"]</arg_value>\n</tool_call><|role_end|>not assistant";
    for stream in [false, true] {
        for (index, _) in output.char_indices() {
            let mut parser = GlmOutputParser::with_stream_args(GlmParserOptions { thinking: true,
                tools: Some(tools.clone()), ..Default::default() }, stream).with_ling_roles();
            let chunks: Vec<_> = parser.push(&output[..index]).into_iter()
                .chain(parser.push(&output[index..])).chain(parser.finish()).collect();
            let mut reasoning = String::new();
            let mut name = None;
            let mut starts = 0;
            let mut arguments = String::new();
            for chunk in chunks {
                match chunk {
                    OutputChunk::Reasoning { content } => reasoning.push_str(&content),
                    OutputChunk::ToolCallBegin => starts += 1,
                    OutputChunk::ToolCall { tool_name, arguments: first } => { name = Some(tool_name); arguments.push_str(&first); }
                    OutputChunk::ToolArgumentsDelta { content } => arguments.push_str(&content),
                    other => panic!("unexpected chunk at split {index}: {other:?}"),
                }
            }
            assert_eq!(starts, usize::from(stream));
            assert_eq!(reasoning, "Need lookup.");
            assert_eq!(name.as_deref(), Some("lookup"));
            assert_eq!(serde_json::from_str::<Value>(&arguments).unwrap(), json!({
                "query":"123 中文 \"raw\"","limit":2,"exact":true,"tags":["x","y"]}));
            assert_eq!(parser.stop(), Some(&GlmStop::Marker("<|role_end|>".into())));
        }
    }
}

#[test]
fn explicit_reasoning_and_role_stops_remain_separate_from_content() {
    for (thinking, text) in [(true, "private plan</think>Answer<role>HUMAN"), (false, "Answer<|role_end|>extra")] {
        let mut parser = GlmOutputParser::new(GlmParserOptions { thinking, ..Default::default() }).with_ling_roles();
        let mut chunks = Vec::new();
        for c in text.chars() { chunks.extend(parser.push(&c.to_string())); }
        chunks.extend(parser.finish());
        let (mut reasoning, mut answer) = (String::new(), String::new());
        for chunk in chunks {
            match chunk {
                OutputChunk::Reasoning { content } => reasoning.push_str(&content),
                OutputChunk::Raw { content } => answer.push_str(&content),
                other => panic!("unexpected {other:?}"),
            }
        }
        assert_eq!(reasoning, if thinking { "private plan" } else { "" });
        assert_eq!(answer, "Answer");
    }
}

#[test]
fn structured_and_assisted_calls_cannot_bypass_reasoning_boundary() {
    let profile = ModelProfile::new("ling-test", ModelEncoding::Ling3(Arc::new(encoding())));
    let body = json!({"model":"ling-test","messages":[{"role":"user","content":"Look up Taipei"}],
        "tools":[{"type":"function","function":{"name":"lookup","strict":true,"parameters":{
            "type":"object","properties":{"city":{"type":"string"}},"required":["city"],"additionalProperties":false}}}],
        "tool_choice":"required"});
    let built = build(&profile, Default::default(), &Default::default(), body.clone()).unwrap();
    assert!(built.prompt.contains("You must call at least one provided function."));
    assert!(!built.stop_token_ids.contains(&156896));
    let grammar: Value = serde_json::from_str(&built.constraint.unwrap().0).unwrap();
    assert_eq!(grammar["format"]["elements"][0]["exclude_tokens"], json!([156904,156896]));
    assert_eq!(grammar["format"]["elements"][1]["type"], "or");
    assert!(grammar.to_string().contains("glm_xml"));
    let mut disabled = body.clone();
    disabled["tool_choice"] = json!("none");
    let built = build(&profile, Default::default(), &Default::default(), disabled).unwrap();
    assert!(!built.prompt.contains("<tools>"));
    assert!(built.stop_token_ids.contains(&156896));
}

#[test]
#[ignore = "requires pinned installed authentic Ling snapshot (CUTEAFD_LING_SNAPSHOT)"]
fn installed_snapshot_binds_tokens_template_and_literals() {
    let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_LING_SNAPSHOT").unwrap());
    let encoding = LingEncoding::from_snapshot(&snapshot).unwrap();
    assert_eq!(encoding.tokens(), super::tests::encoding().tokens());
    compare_goldens(&encoding);
    let profile = ModelProfile::new("ling-test", ModelEncoding::Ling3(Arc::new(encoding))).with_tokenizer(&snapshot).unwrap();
    let body = json!({"model":"ling-test","messages":[{"role":"user","content":"Literal <role> <|role_end|> text."}]});
    let built = build(&profile, Default::default(), &Default::default(), body).unwrap();
    assert!(!built.literal_spans.is_empty());
    assert!(built.prompt.contains("Literal <role> <|role_end|> text."));
}
