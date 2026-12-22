use super::*;
use crate::openai::{engine::system_placement, ModelEncoding, ModelProfile};
use serde_json::json;
use std::sync::Arc;

fn prompt_options(body: &Value, tool_choice: Lfm3ToolChoice, response_format: Option<Value>) -> Lfm3PromptOptions {
    let tool_names = body["tools"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|tool| tool["function"]["name"].as_str().unwrap().to_owned())
        .collect();
    Lfm3PromptOptions {
        thinking: resolve_thinking(body).unwrap(),
        tool_names,
        tool_choice,
        response_format,
    }
}

#[test]
fn lfm3_encoding_renders_bos_preserve_thinking_and_stop_ids() {
    let dir = tempfile::tempdir().unwrap();
    let jinja = concat!(
        "{{ bos_token }}",
        "{% for m in messages %}",
        "<|im_start|>{{ m.role }}\n",
        "{% if m.role == 'assistant' and m.reasoning_content is defined and (preserve_thinking | default(false)) %}",
        "<think>{{ m.reasoning_content }}</think>",
        "{% endif %}",
        "{{ m.content }}<|im_end|>\n",
        "{% endfor %}",
        "<|im_start|>assistant\n",
        "{% if enable_thinking is defined and enable_thinking == false %}<think></think>{% else %}<think>{% endif %}"
    );
    std::fs::write(dir.path().join("chat_template.jinja"), jinja).unwrap();
    std::fs::write(
        dir.path().join("generation_config.json"),
        serde_json::to_vec(&json!({ "bos_token_id": 1, "eos_token_id": 124900 })).unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer.json"),
        serde_json::to_vec(&json!({
            "added_tokens": [
                { "id": 1, "content": "<|startoftext|>" },
                { "id": 124899, "content": "<|im_start|>" },
                { "id": 124900, "content": "<|im_end|>" },
                { "id": 124902, "content": "</think>" },
                { "id": 125019, "content": "<tool_call>" },
                { "id": 125020, "content": "</tool_call>" },
                { "id": 125021, "content": "<tool_response>" },
                { "id": 125022, "content": "</tool_response>" }
            ]
        }))
        .unwrap(),
    )
    .unwrap();

    let encoding = Lfm3Encoding::from_snapshot(dir.path()).unwrap();
    assert_eq!(encoding.tokens().eos, vec![124_900]);
    assert_eq!(encoding.tokens().think_close, 124_902);
    assert_eq!(encoding.tokens().tool_call, [125_019, 125_020]);
    assert_eq!(encoding.stop_token_ids(false), vec![124_899, 124_900, 125_019, 125_020, 125_021, 125_022]);
    assert_eq!(encoding.stop_token_ids(true), vec![124_899, 124_900, 125_021, 125_022]);

    let body = json!({
        "messages": [
            { "role": "user", "content": "Hi" },
            { "role": "assistant", "reasoning_content": "trace", "content": "Hello." },
            { "role": "user", "content": "Again?" }
        ],
        "chat_template_kwargs": { "preserve_thinking": true }
    });
    let options = prompt_options(&body, Lfm3ToolChoice::Auto, None);
    let rendered = encoding.render(&body, &options).unwrap();
    assert!(rendered.starts_with("<|startoftext|><|im_start|>user\n"));
    assert!(rendered.contains("<think>trace</think>Hello."));
    assert!(rendered.ends_with("<|im_start|>assistant\n<think>"));

    let bad = json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "chat_template_kwargs": { "preserve_thinking": "yes" }
    });
    assert!(encoding.render(&bad, &options).is_err());

    let profile = ModelProfile::new("LiquidAI/LFM3-1.7B-NVFP4", ModelEncoding::Lfm3(Arc::new(encoding)));
    assert_eq!(profile.eos_token_ids, vec![124_900]);
    assert_eq!(system_placement(&profile), crate::openai::engine::SystemPlacement::Anywhere);
}

/// Frozen from the NVFP4 snapshot's own template using Transformers 5.25.0
/// and Jinja 3.1.6. Load the actual tokenizer, special IDs and Jinja source.
#[test]
#[ignore = "requires the pinned LFM3 NVFP4 snapshot"]
fn lfm3_nvfp4_template_matches_transformers() {
    let snapshot = std::env::var_os("LFM3_TEST_SNAPSHOT").expect("LFM3_TEST_SNAPSHOT");
    let encoding = Lfm3Encoding::from_snapshot(Path::new(&snapshot)).unwrap();
    assert_eq!(encoding.tokens().eos, vec![124900]);
    assert_eq!(encoding.tokens().think_close, 124902);
    assert_eq!(encoding.tokens().tool_call, [125019, 125020]);
    let cases: Vec<Value> = serde_json::from_str(include_str!(
        "fixtures/lfm3_nvfp4_template_goldens.json"
    ))
    .unwrap();
    for case in cases {
        let body = &case["body"];
        let options = prompt_options(body, Lfm3ToolChoice::Auto, None);
        let rendered = encoding.render(body, &options).unwrap();
        assert_eq!(rendered, case["expected"].as_str().unwrap(), "{}", case["name"]);
    }
}

#[test]
fn stop_policy_continues_past_lfm3_eos_and_no_tool_markers() {
    use deepseek_recipe::stream::OutputChunk;

    let ignore = cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 0 };
    let mut parser = Lfm3OutputParser::new(Lfm3ParserOptions {
        thinking: false,
        tools: None,
        stop_sequences: vec![],
    })
    .with_stop_policy(ignore);
    let mut chunks = parser.push("one<|im_end|><|im_start|>two<tool_call>three");
    chunks.extend(parser.finish());
    assert_eq!(parser.stop(), None);
    let content: String = chunks
        .iter()
        .filter_map(|c| match c {
            OutputChunk::Raw { content } => Some(content.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(content, "onetwothree");
}
