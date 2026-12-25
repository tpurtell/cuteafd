use super::{fixtures, Hy4OutputParser, Hy4ParserOptions, Hy4PromptOptions};
use crate::openai::chat::glm5::TextParser;
use deepseek_recipe::stream::OutputChunk;
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::json;

#[test]
fn hy4_template_renders_thinking_and_no_think_modes() {
    let enc = fixtures::encoding();
    let body = json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "reasoning_effort": "high"
    });
    let prompt = enc.render(&body, &Hy4PromptOptions::default()).unwrap();
    assert!(prompt.contains("<｜hy_start:opensource｜>system<｜hy_middle:opensource｜>"));
    assert!(prompt.contains("reasoning_effort:high"));
    assert!(prompt.ends_with("<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource>"));

    let off = json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "reasoning_effort": "no_think"
    });
    let off_prompt = enc.render(&off, &Hy4PromptOptions::default()).unwrap();
    assert!(off_prompt.contains("reasoning_effort:no_think"));
    assert!(off_prompt.ends_with("<｜hy_start:opensource｜>assistant<｜hy_middle:opensource｜><think:opensource></think:opensource>"));
}

/// Hy4.1-flash's template refuses `max`, so a request for it thinks at `high`; Hy4-flash's knows it.
#[test]
fn max_effort_becomes_high_where_the_template_has_no_max() {
    let hy41 = fixtures::TEMPLATE
        .replace("not in ['max', 'high', 'no_think']", "not in ['no_think', 'high']")
        .replace("should be no_think/high/max", "should be no_think/high");
    assert!(!hy41.contains("max'"));
    for (template, rendered) in [(fixtures::TEMPLATE, "max"), (hy41.as_str(), "high")] {
        let enc = super::Hy4Encoding::new(template, super::Hy4TokenIds::hy4_flash()).unwrap();
        for effort in ["max", "xhigh"] {
            let body = json!({"messages": [{"role": "user", "content": "Hello"}], "reasoning_effort": effort});
            let prompt = enc.render(&body, &Hy4PromptOptions::default()).unwrap();
            assert!(prompt.contains(&format!("reasoning_effort:{rendered}<")), "{effort}: {prompt}");
        }
    }
}

#[test]
fn hy4_template_renders_tools_and_multi_turn_tool_calls() {
    let enc = fixtures::encoding();
    let body = json!({
        "tools": [{
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read a file",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}
            }
        }],
        "messages": [
            {"role": "user", "content": "Check main.rs"},
            {"role": "assistant", "content": "", "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "read_file", "arguments": "{\"path\":\"main.rs\",\"limit\":50}"}
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "fn main() {}"}
        ]
    });
    let opts = Hy4PromptOptions { tool_names: vec!["read_file".into()] };
    let prompt = enc.render(&body, &opts).unwrap();
    assert!(prompt.contains("<tools>"));
    assert!(prompt.contains("<tool_calls:opensource><tool_call:opensource>read_file"));
    assert!(prompt.contains("<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>main.rs</arg_value:opensource>"));
    assert!(prompt.contains("<tool_response:opensource>fn main() {}</tool_response:opensource>"));
}

#[test]
fn hy4_parser_splits_reasoning_content_and_parallel_tool_calls_across_arbitrary_chunks() {
    let tool = ToolDefinition {
        name: "read_file".into(),
        description: Some("Read".into()),
        parameters: json!({
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "limit": {"type": "integer"}
            }
        }),
        strict: None,
    };
    let text = "Need to inspect.</think:opensource>Checking now.<tool_calls:opensource>\
<tool_call:opensource>read_file<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>a.rs</arg_value:opensource>\
<arg_key:opensource>limit</arg_key:opensource><arg_value:opensource>42</arg_value:opensource></tool_call:opensource>\
<tool_call:opensource>read_file<arg_key:opensource>path</arg_key:opensource><arg_value:opensource>b.rs</arg_value:opensource></tool_call:opensource>\
</tool_calls:opensource><｜hy_end:opensource｜>";

    for step in [1usize, 3, 7, 1000] {
        let mut p = Hy4OutputParser::new(Hy4ParserOptions {
            thinking: true,
            tools: Some(vec![tool.clone()]),
            stop_sequences: Vec::new(),
            id: "req1".into(),
        });
        let mut chunks = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for win in chars.chunks(step) {
            let s: String = win.iter().collect();
            chunks.extend(p.push(&s));
        }
        chunks.extend(p.finish());
        assert_eq!(p.tool_calls(), 2, "step={step}");
        let reasoning: String = chunks.iter().filter_map(|c| match c { OutputChunk::Reasoning { content } => Some(content.as_str()), _ => None }).collect();
        let content: String = chunks.iter().filter_map(|c| match c { OutputChunk::Raw { content } => Some(content.as_str()), _ => None }).collect();
        assert_eq!(reasoning, "Need to inspect.");
        assert_eq!(content, "Checking now.");
        let args: Vec<serde_json::Value> = chunks.iter().filter_map(|c| match c {
            OutputChunk::ToolCall { arguments, .. } => Some(serde_json::from_str(arguments).unwrap()),
            _ => None,
        }).collect();
        assert_eq!(args, vec![json!({"path": "a.rs", "limit": 42}), json!({"path": "b.rs"})]);
    }
}

#[test]
fn hy4_from_snapshot_resolves_all_eight_tool_tokens_and_fails_closed_when_missing() {
    use super::{
        Hy4Encoding, ARG_KEY_CLOSE, ARG_KEY_OPEN, ARG_VALUE_CLOSE, ARG_VALUE_OPEN, HY_END,
        HY_MIDDLE, HY_START, THINK_CLOSE, THINK_OPEN, TOOL_CALLS_CLOSE, TOOL_CALLS_OPEN,
        TOOL_CALL_CLOSE, TOOL_CALL_OPEN, TOOL_RESPONSE_CLOSE, TOOL_RESPONSE_OPEN,
    };

    let all_added = [
        (200_000u32, HY_START),
        (200_001, HY_MIDDLE),
        (200_025, HY_END),
        (200_029, THINK_OPEN),
        (200_030, THINK_CLOSE),
        (200_033, TOOL_CALL_OPEN),
        (200_034, TOOL_CALL_CLOSE),
        (200_035, TOOL_CALLS_OPEN),
        (200_036, TOOL_CALLS_CLOSE),
        (200_037, TOOL_RESPONSE_OPEN),
        (200_038, TOOL_RESPONSE_CLOSE),
        (200_040, ARG_KEY_OPEN),
        (200_041, ARG_KEY_CLOSE),
        (200_042, ARG_VALUE_OPEN),
        (200_043, ARG_VALUE_CLOSE),
    ];

    let write_snapshot = |dir: &std::path::Path, omit: Option<&str>| {
        std::fs::write(dir.join("chat_template.jinja"), fixtures::TEMPLATE).unwrap();
        let added: Vec<_> = all_added
            .iter()
            .filter(|&&(_, content)| omit != Some(content))
            .map(|&(id, content)| {
                json!({
                    "id": id,
                    "content": content,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": false
                })
            })
            .collect();
        std::fs::write(
            dir.join("tokenizer.json"),
            json!({"added_tokens": added}).to_string(),
        )
        .unwrap();
    };

    let dir = tempfile::tempdir().unwrap();
    write_snapshot(dir.path(), None);
    let enc = Hy4Encoding::from_snapshot(dir.path()).unwrap();
    assert_eq!(
        enc.tokens().tools,
        super::Hy4ToolTokens {
            tool_calls: [200_035, 200_036],
            tool_call: [200_033, 200_034],
            arg_key: [200_040, 200_041],
            arg_value: [200_042, 200_043],
        }
    );

    for required_tag in [
        TOOL_CALLS_OPEN,
        TOOL_CALLS_CLOSE,
        TOOL_CALL_OPEN,
        TOOL_CALL_CLOSE,
        ARG_KEY_OPEN,
        ARG_KEY_CLOSE,
        ARG_VALUE_OPEN,
        ARG_VALUE_CLOSE,
    ] {
        write_snapshot(dir.path(), Some(required_tag));
        let err = Hy4Encoding::from_snapshot(dir.path())
            .expect_err(&format!("missing {required_tag} must fail closed"));
        assert!(
            format!("{err:#}").contains(required_tag),
            "error should name {required_tag}: {err:#}"
        );
    }
}

#[test]
fn hy4_json_answer_preserves_literal_xml_and_client_stops() {
    use crate::openai::chat::glm5::parser::GlmStop;
    let tool = ToolDefinition {
        name: "read_file".into(),
        description: None,
        strict: None,
        parameters: json!({"type":"object","properties":{}}),
    };
    let call = "<tool_calls:opensource><tool_call:opensource>read_file</tool_call:opensource></tool_calls:opensource>";
    let mut real = Hy4OutputParser::new(Hy4ParserOptions {
        thinking: true, tools: Some(vec![tool.clone()]), ..Default::default()
    }).with_json_answer(true);
    let mut chunks = Vec::new();
    for ch in format!("Plan{}{call}", super::THINK_CLOSE).chars() {
        chunks.extend(real.push(&ch.to_string()));
    }
    chunks.extend(real.finish());
    assert_eq!(real.tool_calls(), 1);
    assert!(chunks.iter().any(|chunk| matches!(chunk, OutputChunk::ToolCall { tool_name, arguments }
        if tool_name == "read_file" && arguments == "{}")));
    // json_schema also permits non-object roots. Split on every character
    // boundary, including inside the escaped quote and the explicit stop.
    for value in [json!({"a":super::TOOL_CALLS_OPEN}), json!([call, super::THINK_OPEN]),
        json!(format!("中文 \"{call}\" {}", super::TOOL_RESPONSE_OPEN))] {
        let answer = format!("  {value}");
        let wire = format!("{answer}ENDignored");
        for (cut, _) in wire.char_indices() {
            let mut parser = Hy4OutputParser::new(Hy4ParserOptions {
                tools: Some(vec![tool.clone()]), stop_sequences: vec!["END".into()], ..Default::default()
            }).with_json_answer(true);
            let mut chunks = parser.push(&wire[..cut]);
            chunks.extend(parser.push(&wire[cut..]));
            chunks.extend(parser.finish());
            let mut text = String::new();
            for chunk in chunks {
                let OutputChunk::Raw { content } = chunk else { panic!("unexpected XML routing at {cut}") };
                text.push_str(&content);
            }
            assert_eq!(text, answer, "split at {cut}");
            assert_eq!(parser.tool_calls(), 0);
            assert!(matches!(parser.stop(), Some(GlmStop::Sequence(seq)) if seq == "END"));
        }
    }
}

#[test]
fn stop_policy_continues_past_hy4_eos_and_no_tool_markers() {
    use super::{HY_END, HY_START, THINK_CLOSE, TOOL_CALL_OPEN};
    use crate::openai::chat::glm5::TextParser;
    use deepseek_recipe::stream::OutputChunk;

    let ignore = cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 0 };
    let wire = format!("plan{HY_END}{THINK_CLOSE}one{HY_END}{HY_START}two{TOOL_CALL_OPEN}three");
    let mut parser = Hy4OutputParser::new(Hy4ParserOptions {
        thinking: true,
        tools: None,
        stop_sequences: vec![],
        id: "hy4".into(),
    })
    .with_stop_policy(ignore);
    let mut chunks = parser.push(&wire);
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
