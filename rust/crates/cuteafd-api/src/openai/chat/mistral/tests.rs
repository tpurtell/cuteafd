use super::{fixtures::{encoding, GOLDENS}, *};
use crate::openai::chat::glm5::processor::TextParser;
use deepseek_recipe::stream::OutputChunk;
use deepseek_recipe_core::tools::ToolDefinition;
use serde_json::{json, Value};

fn options(body: &Value) -> MistralPromptOptions {
    MistralPromptOptions { tool_names: body["tools"].as_array().into_iter().flatten()
        .map(|tool| tool["function"]["name"].as_str().unwrap().to_owned()).collect(),
        response_format: body.get("response_format").cloned() }
}

#[test]
fn own_template_matches_transformers_and_mistral_common_goldens() {
    let goldens: Vec<Value> = serde_json::from_str(GOLDENS).unwrap();
    assert!(goldens.len() >= 12 && goldens.iter().filter(|c| c["name"].as_str().unwrap().contains("image")).count() == 3);
    for case in goldens {
        let body = &case["request"];
        assert_eq!(encoding().render(body, &options(body)).unwrap(), case["expected"].as_str().unwrap(), "{}", case["name"]);
    }
}

#[test]
fn empty_assistant_in_history_is_dropped_while_reasoning_and_trailing_stay_strict() {
    let settings_head = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";
    let user = |text: &str| json!({"role": "user", "content": text});
    let system = |text: &str| json!({"role": "system", "content": text});
    let call_msg = |ids: &[&str]| json!({"role": "assistant", "content": null, "tool_calls": ids.iter()
        .map(|id| json!({"id": id, "type": "function", "function": {"name": "f", "arguments": "{}"}}))
        .collect::<Vec<_>>()});
    let tool_msg = |id: &str, text: &str| json!({"role": "tool", "tool_call_id": id, "content": text});
    let img = json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}});

    let empty_forms = [
        ("empty_str", json!({"role": "assistant", "content": ""})),
        ("null", json!({"role": "assistant", "content": null})),
        ("missing_content", json!({"role": "assistant"})),
        ("empty_array", json!({"role": "assistant", "content": []})),
        ("empty_text_chunk", json!({"role": "assistant", "content": [{"type": "text", "text": ""}]})),
        ("empty_thinking_chunk", json!({"role": "assistant", "content": [{"type": "thinking", "thinking": ""}]})),
        ("empty_thinking_list_chunk", json!({"role": "assistant", "content": [{"type": "thinking", "thinking": [{"type": "text", "text": ""}]}, {"type": "text", "text": ""}]})),
        ("empty_reasoning_content", json!({"role": "assistant", "content": "", "reasoning_content": ""})),
        ("empty_reasoning_and_calls", json!({"role": "assistant", "content": null, "reasoning": "", "reasoning_content": null, "tool_calls": []})),
    ];

    for (kind, enc) in [("template", encoding()), ("tekken", fixtures::tekken_encoding())] {
        let render = |messages: &[Value]| {
            let body = json!({"messages": messages});
            enc.render_prompt(&body, &options(&body))
        };

        // 1. Reasoning-only assistant turns (empty/null/chunked content, no tool calls) are never dropped.
        for (name, msg) in [
            ("empty_str+reasoning_content", json!({"role": "assistant", "content": "", "reasoning_content": "Let me check"})),
            ("null+reasoning_content", json!({"role": "assistant", "content": null, "reasoning_content": "Let me check"})),
            ("empty_str+reasoning", json!({"role": "assistant", "content": "", "reasoning": "Let me check"})),
            ("null+reasoning", json!({"role": "assistant", "content": null, "reasoning": "Let me check"})),
            ("empty_array+reasoning_content", json!({"role": "assistant", "content": [], "reasoning_content": "Let me check"})),
            ("empty_text_chunk+reasoning_content", json!({"role": "assistant", "content": [{"type": "text", "text": ""}], "reasoning_content": "Let me check"})),
            ("thinking_chunk", json!({"role": "assistant", "content": [{"type": "thinking", "thinking": "Let me check"}]})),
        ] {
            let (prompt, _) = render(&[user("Reply OK"), msg, user("Next")])
                .unwrap_or_else(|e| panic!("{kind}/{name}: {e}"));
            assert_eq!(
                prompt,
                format!("{settings_head}[INST]Reply OK[/INST][THINK]Let me check[/THINK]</s>[INST]Next[/INST]"),
                "{kind}/{name}"
            );
        }

        // 2. Truly empty non-trailing assistant turns drop cleanly across every history shape.
        for (form_name, empty) in &empty_forms {
            let (prompt, spans) = render(&[user("Reply OK"), empty.clone(), user("Next")])
                .unwrap_or_else(|e| panic!("{kind}/{form_name}: {e}"));
            assert_eq!(prompt, format!("{settings_head}[INST]Reply OK\n\nNext[/INST]"), "{kind}/{form_name}");
            if let Some(spans) = spans {
                let merged = "Reply OK\n\nNext";
                let at = prompt.find(merged).unwrap();
                assert!(spans.iter().any(|r| r.start <= at && r.end >= at + merged.len()),
                    "{kind}/{form_name}: merged user text must stay one literal span: {spans:?}");
            }
        }

        let empty = json!({"role": "assistant", "content": ""});
        for (name, history, expected) in [
            ("system+user+empty+user",
                vec![system("Be terse."), user("Q1"), empty.clone(), user("Q2")],
                "<s>[SYSTEM_PROMPT]Be terse.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Q1\n\nQ2[/INST]".to_owned()),
            ("system+empty+user",
                vec![system("Be terse."), empty.clone(), user("Q1")],
                "<s>[SYSTEM_PROMPT]Be terse.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Q1[/INST]".to_owned()),
            ("leading_empty+user",
                vec![empty.clone(), user("Q1")],
                format!("{settings_head}[INST]Q1[/INST]")),
            ("multiple_consecutive_empty",
                vec![user("Q1"), empty.clone(), json!({"role": "assistant", "content": null}), user("Q2")],
                format!("{settings_head}[INST]Q1\n\nQ2[/INST]")),
            ("after_tool_result",
                vec![user("Q1"), call_msg(&["a"]), tool_msg("a", "ok"), empty.clone(), user("Q2")],
                format!("{settings_head}[INST]Q1[/INST][TOOL_CALLS]f[ARGS]{{}}</s>[TOOL_RESULTS]ok[/TOOL_RESULTS][INST]Q2[/INST]")),
            ("before_system_after_user",
                vec![user("Q1"), empty.clone(), system("Note"), user("Q2")],
                format!("{settings_head}[INST]Q1[/INST][SYSTEM_PROMPT]Note[/SYSTEM_PROMPT][INST]Q2[/INST]")),
            ("before_system_after_tool",
                vec![user("Q1"), call_msg(&["a"]), tool_msg("a", "ok"), empty.clone(), system("Note"), user("Q2")],
                format!("{settings_head}[INST]Q1[/INST][TOOL_CALLS]f[ARGS]{{}}</s>[TOOL_RESULTS]ok[/TOOL_RESULTS][INST][/INST][SYSTEM_PROMPT]Note[/SYSTEM_PROMPT][INST]Q2[/INST]")),
            ("adjacent_after_nonempty_assistant",
                vec![user("Q1"), json!({"role": "assistant", "content": "A1"}), empty.clone(), user("Q2")],
                format!("{settings_head}[INST]Q1[/INST]A1</s>[INST]Q2[/INST]")),
            ("adjacent_before_nonempty_assistant",
                vec![user("Q1"), empty.clone(), json!({"role": "assistant", "content": "A1"}), user("Q2")],
                format!("{settings_head}[INST]Q1[/INST]A1</s>[INST]Q2[/INST]")),
            ("multimodal_user_then_empty_then_user",
                vec![json!({"role": "user", "content": [img.clone(), {"type": "text", "text": "Q1"}]}), empty.clone(), user("Q2")],
                format!("{settings_head}[INST][IMG]Q1\n\nQ2[/INST]")),
            ("whitespace_only_preserved",
                vec![user("Q1"), json!({"role": "assistant", "content": "   "}), user("Q2")],
                format!("{settings_head}[INST]Q1[/INST]   </s>[INST]Q2[/INST]")),
            ("tool_calls_with_empty_content_unchanged",
                vec![user("Q1"), json!({"role": "assistant", "content": "", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}), tool_msg("a", "ok")],
                format!("{settings_head}[INST]Q1[/INST][TOOL_CALLS]f[ARGS]{{}}</s>[TOOL_RESULTS]ok[/TOOL_RESULTS]")),
        ] {
            let (prompt, _) = render(&history).unwrap_or_else(|e| panic!("{kind}/{name}: {e}"));
            assert_eq!(prompt, expected, "{kind}/{name}");
        }

        // 3. Trailing empty assistant turns stay rejected (no silent prefill or acceptance).
        for (name, history) in [
            ("trailing_empty_str", vec![user("Q1"), empty.clone()]),
            ("trailing_null", vec![user("Q1"), json!({"role": "assistant", "content": null})]),
            ("trailing_double_empty", vec![user("Q1"), empty.clone(), empty.clone()]),
            ("only_empty_assistant", vec![empty.clone()]),
            ("trailing_empty_after_tool", vec![user("Q1"), call_msg(&["a"]), tool_msg("a", "ok"), empty.clone()]),
            // Empty assistant between tool results of one call batch is refused, not dropped.
            ("between_parallel_tool_results", vec![user("Q1"), call_msg(&["a", "b"]), tool_msg("a", "1"), empty.clone(), tool_msg("b", "2"), user("Q2")]),
            ("before_orphan_tool_result", vec![user("Q1"), empty.clone(), tool_msg("a", "1")]),
            // Malformed assistant messages must still fail closed.
            ("assistant_image_url", vec![user("Q1"), json!({"role": "assistant", "content": [img.clone()]}), user("Q2")]),
            ("assistant_non_string_content", vec![user("Q1"), json!({"role": "assistant", "content": 42}), user("Q2")]),
            ("assistant_bad_tool_calls", vec![user("Q1"), json!({"role": "assistant", "content": "", "tool_calls": "bad"}), user("Q2")]),
        ] {
            assert!(render(&history).is_err(), "{kind}/{name} must be rejected");
        }
    }

    // Tekken keeps strict rejection on trailing non-empty assistant and reasoning conflict.
    let tekken = fixtures::tekken_encoding();
    for (name, history) in [
        ("trailing_nonempty", vec![user("Q1"), json!({"role": "assistant", "content": "Hello"})]),
        ("trailing_nonempty_plus_empty", vec![user("Q1"), json!({"role": "assistant", "content": "Hello"}), json!({"role": "assistant", "content": ""})]),
        ("reasoning_conflict_empty_content", vec![user("Q1"), json!({"role": "assistant", "content": "", "reasoning": "hi", "reasoning_content": "bye"}), user("Q2")]),
        ("assistant_bad_thinking_chunk", vec![user("Q1"), json!({"role": "assistant", "content": [{"type": "thinking", "thinking": 42}]}), user("Q2")]),
    ] {
        let body = json!({"messages": history});
        assert!(tekken.render(&body, &options(&body)).is_err(), "tekken/{name} must be rejected");
    }
}

#[test]
fn openai_build_accepts_historical_empty_and_reasoning_only_assistants_for_all_mistral_renderers() {
    use crate::openai::{build, ModelEncoding, ModelProfile, NativeLimits};
    use cuteafd_loader_io::LoadedTokenizer;
    use std::sync::Arc;

    // Build a portable Tekken v15 tokenizer from the loader fixture to verify exact control-token IDs.
    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../../cuteafd-loader-io/src/tokenizer/tekken_v15_prefix.json"
    ))
    .unwrap();
    let base = fixture["config"]["default_num_special_tokens"].as_u64().unwrap() as usize;
    let mut names: Vec<_> = (0..base).map(|id| format!("<SPECIAL_{id}>")).collect();
    for (name, rank) in fixture["controls"].as_object().unwrap() {
        names[rank.as_u64().unwrap() as usize] = name.clone();
    }
    let specials: Vec<_> = names
        .iter()
        .enumerate()
        .map(|(rank, name)| json!({"rank": rank, "token_str": name}))
        .collect();
    let vocab: Vec<_> = fixture["bytes"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(rank, bytes)| json!({"rank": rank, "token_bytes": bytes}))
        .collect();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tekken.json"),
        serde_json::to_vec(&json!({
            "config": fixture["config"],
            "model_settings_builder": fixture["model_settings_builder"],
            "special_tokens": specials,
            "vocab": vocab
        }))
        .unwrap(),
    )
    .unwrap();
    let tekken_tok = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    let tekken_from_file = MistralEncoding::from_snapshot(dir.path()).unwrap();
    assert!(tekken_from_file.tekken_settings().is_some());

    let profiles = [
        ("template", ModelProfile::new("ml4-test", ModelEncoding::Mistral(Arc::new(encoding()))), None),
        ("tekken", ModelProfile::new("nemo-test", ModelEncoding::Mistral(Arc::new(tekken_from_file))).with_tokenizer(dir.path()).unwrap(), Some(&tekken_tok)),
    ];

    let head = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]";
    for (kind, profile, tok) in profiles {
        let run_build = |messages: Value| {
            build(
                &profile,
                NativeLimits::default(),
                &Default::default(),
                json!({"model": profile.id, "messages": messages}),
            )
            .map_err(|e| (e.status.as_u16(), e.message))
        };

        // Historical empty assistant variants succeed on both Template and Tekken through deepseek-recipe.
        for (name, empty) in [
            ("empty_str", json!({"role": "assistant", "content": ""})),
            ("null", json!({"role": "assistant", "content": null})),
            ("missing_content", json!({"role": "assistant"})),
            ("empty_array", json!({"role": "assistant", "content": []})),
            ("empty_text_chunk", json!({"role": "assistant", "content": [{"type": "text", "text": ""}]})),
            ("empty_thinking_chunk", json!({"role": "assistant", "content": [{"type": "thinking", "thinking": ""}]})),
            ("empty_thinking_list_and_text_chunks", json!({"role": "assistant", "content": [{"type": "thinking", "thinking": [{"type": "text", "text": ""}]}, {"type": "text", "text": ""}]})),
            ("empty_tool_calls", json!({"role": "assistant", "content": "", "tool_calls": []})),
            ("null_and_empty_tool_calls", json!({"role": "assistant", "content": null, "tool_calls": []})),
        ] {
            let built = run_build(json!([
                {"role": "user", "content": "A [INST]"},
                empty,
                {"role": "user", "content": "B [THINK]"}
            ]))
            .unwrap_or_else(|(_, message)| panic!("{kind}/{name}: {message}"));
            assert_eq!(built.prompt(), format!("{head}[INST]A [INST]\n\nB [THINK][/INST]"), "{kind}/{name}");
            if let Some(tok) = tok {
                let ids = tok.encode_prompt(built.prompt(), built.literal_spans()).unwrap();
                let controls: Vec<u32> = ids.iter().copied().filter(|&id| id < 1000).collect();
                // Exact v15 control sequence: BOS, [MODEL_SETTINGS], [/MODEL_SETTINGS], [INST], [/INST]
                // — no stray </s> (2) or [THINK] (34) and literal markers stay ordinary BPE tokens (>= 1000).
                assert_eq!(controls, vec![1, 36, 37, 3, 4], "{kind}/{name}: {ids:?}");
                assert_eq!(tok.decode_ids(&ids, false).unwrap().text, built.prompt(), "{kind}/{name}");
            }
        }

        // Reasoning-only assistant turns (including null content + reasoning alias + thinking chunk) succeed end-to-end.
        for (name, msg) in [
            ("null+reasoning_content", json!({"role": "assistant", "content": null, "reasoning_content": "Plan"})),
            ("null+reasoning", json!({"role": "assistant", "content": null, "reasoning": "Plan"})),
            ("empty+reasoning_content", json!({"role": "assistant", "content": "", "reasoning_content": "Plan"})),
            ("thinking_chunk", json!({"role": "assistant", "content": [{"type": "thinking", "thinking": "Plan"}]})),
        ] {
            let built = run_build(json!([
                {"role": "user", "content": "A"},
                msg,
                {"role": "user", "content": "B"}
            ]))
            .unwrap_or_else(|(_, message)| panic!("{kind}/{name}: {message}"));
            assert_eq!(built.prompt(), format!("{head}[INST]A[/INST][THINK]Plan[/THINK]</s>[INST]B[/INST]"), "{kind}/{name}");
            if let Some(tok) = tok {
                let ids = tok.encode_prompt(built.prompt(), built.literal_spans()).unwrap();
                let controls: Vec<u32> = ids.iter().copied().filter(|&id| id < 1000).collect();
                assert_eq!(controls, vec![1, 36, 37, 3, 4, 34, 35, 2, 3, 4], "{kind}/{name}: {ids:?}");
            }
        }

        // Whitespace-only assistant turn is preserved verbatim.
        let built = run_build(json!([
            {"role": "user", "content": "A"},
            {"role": "assistant", "content": "   "},
            {"role": "user", "content": "B"}
        ]))
        .unwrap_or_else(|(_, message)| panic!("{kind}/whitespace: {message}"));
        assert_eq!(built.prompt(), format!("{head}[INST]A[/INST]   </s>[INST]B[/INST]"), "{kind}/whitespace");

        // Trailing empty assistant still returns 400.
        for (name, trailing) in [
            ("trailing_empty", json!({"role": "assistant", "content": ""})),
            ("trailing_null", json!({"role": "assistant", "content": null})),
        ] {
            let (status, message) = run_build(json!([{"role": "user", "content": "A"}, trailing]))
                .err()
                .unwrap_or_else(|| panic!("{kind}/{name} must be rejected"));
            assert_eq!(status, 400, "{kind}/{name}: {message}");
        }
    }
}

#[test]
#[ignore = "manual archive check, install retired mistralai/Mistral-Large-4-1T-A52B@f12dabdc"]
fn served_snapshot_is_recognized_and_matches_the_fixture_when_present() {
    let snapshot = std::path::PathBuf::from(std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required")).join("hub/models--mistralai--Mistral-Large-4-1T-A52B/snapshots/f12dabdc0c1e99e7f7924461a6f308859b05af4d");
    assert!(snapshot.exists(), "required installed snapshot missing: {}", snapshot.display());
    assert!(MistralEncoding::recognizes(&snapshot).unwrap());
    assert_eq!(std::fs::read_to_string(snapshot.join("chat_template.jinja")).unwrap(), fixtures::TEMPLATE);
    assert_eq!(MistralEncoding::from_snapshot(&snapshot).unwrap().tokens(), encoding().tokens());
}

#[test]
fn synthetic_mistral_large4_snapshot_matches_fixture_tokens() {
    let dir = tempfile::tempdir().unwrap();
    let controls = [
        (1, "<s>"), (2, "</s>"), (3, "[INST]"), (4, "[/INST]"), (5, "[AVAILABLE_TOOLS]"),
        (6, "[/AVAILABLE_TOOLS]"), (7, "[TOOL_RESULTS]"), (8, "[/TOOL_RESULTS]"), (9, "[TOOL_CALLS]"),
        (17, "[SYSTEM_PROMPT]"), (18, "[/SYSTEM_PROMPT]"), (32, "[ARGS]"),
        (34, "[THINK]"), (35, "[/THINK]"), (36, "[MODEL_SETTINGS]"), (37, "[/MODEL_SETTINGS]"),
    ];
    std::fs::write(dir.path().join("chat_template.jinja"), fixtures::TEMPLATE).unwrap();
    std::fs::write(dir.path().join("tokenizer_config.json"),
        json!({"bos_token": "<s>", "eos_token": "</s>"}).to_string()).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), json!({"added_tokens": controls.into_iter()
        .map(|(id, content)| json!({"id": id, "content": content, "special": true})).collect::<Vec<_>>()}).to_string()).unwrap();
    assert!(MistralEncoding::recognizes(dir.path()).unwrap());
    assert_eq!(MistralEncoding::from_snapshot(dir.path()).unwrap().tokens(), encoding().tokens());
}

#[test]
fn recognition_reads_the_checkpoint_not_a_family_switch() {
    let dir = tempfile::tempdir().unwrap();
    let added = |names: &[&str]| json!({"added_tokens": names.iter().enumerate()
        .map(|(id, name)| json!({"id": id, "content": name, "special": true})).collect::<Vec<_>>()});
    std::fs::write(dir.path().join("chat_template.jinja"), fixtures::TEMPLATE).unwrap();
    std::fs::write(dir.path().join("tokenizer.json"), added(&["<s>", "</s>", "[INST]", "[/INST]", "[TOOL_CALLS]",
        "[ARGS]", "[THINK]", "[/THINK]"]).to_string()).unwrap();
    assert!(MistralEncoding::recognizes(dir.path()).unwrap());
    // A GLM-style tokenizer under the same template is not this contract.
    std::fs::write(dir.path().join("tokenizer.json"), added(&["<think>", "</think>", "<tool_call>"]).to_string()).unwrap();
    assert!(!MistralEncoding::recognizes(dir.path()).unwrap());
    // Nor is a Mistral tokenizer whose template never emits the call grammar.
    std::fs::write(dir.path().join("tokenizer.json"), added(&["[INST]", "[/INST]", "[TOOL_CALLS]", "[ARGS]",
        "[THINK]", "[/THINK]"]).to_string()).unwrap();
    std::fs::write(dir.path().join("chat_template.jinja"), "{{ bos_token }}[INST]{{ messages[0].content }}[/INST]").unwrap();
    assert!(!MistralEncoding::recognizes(dir.path()).unwrap());
}

#[test]
fn effort_and_stops_follow_the_checkpoint_contract() {
    let tokens = encoding();
    assert!(tokens.supports_thinking_off());
    let body = json!({"messages": [{"role": "user", "content": "Hi"}]});
    assert_eq!(tokens.render(&body, &options(&body)).unwrap(),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]Hi[/INST]");
    let mut low = body.clone();
    low["chat_template_kwargs"] = json!({"reasoning_effort": "LOW"});
    assert!(tokens.render(&low, &options(&low)).unwrap().contains("\"reasoning_effort\": \"low\""));
    let expected_off =
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK][/THINK]";
    for extra in [
        json!({"enable_thinking": false}),
        json!({"thinking": {"type": "disabled"}}),
        json!({"thinking": "disabled"}),
        json!({"chat_template_kwargs": {"enable_thinking": false}}),
        json!({"chat_template_kwargs": {"thinking": false}}),
        json!({"reasoning_effort": "none"}),
        json!({"chat_template_kwargs": {"reasoning_effort": "none"}}),
        json!({"thinking": {"type": "disabled"}, "reasoning_effort": "high"}),
        json!({"thinking": {"type": "disabled"}, "reasoning_effort": "max"}),
    ] {
        let mut request = body.clone();
        request.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        assert_eq!(tokens.render(&request, &options(&request)).unwrap(), expected_off, "{extra}");
    }
    for extra in [
        json!({"reasoning_effort": "minimal"}),
        json!({"reasoning_effort": "max"}),
        json!({"thinking": {"type": "enabled"}, "reasoning_effort": "none"}),
    ] {
        let mut request = body.clone();
        request.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        assert!(tokens.render(&request, &options(&request)).is_err(), "{extra}");
    }
    let without = tokens.stop_token_ids(false);
    let with = tokens.stop_token_ids(true);
    for id in [2, 3, 4, 7, 17, 36] { assert!(without.contains(&id) && with.contains(&id), "{id}"); }
    assert!(without.contains(&9) && without.contains(&32));
    assert!(!with.contains(&9) && !with.contains(&32) && !with.contains(&34) && !with.contains(&35));
}

#[test]
fn tekken_thinking_off_emits_control_think_tokens_outside_literal_spans() {
    use crate::openai::{build, ModelEncoding, ModelProfile, NativeLimits};
    use cuteafd_loader_io::LoadedTokenizer;
    use std::sync::Arc;

    let fixture: Value = serde_json::from_str(include_str!(
        "../../../../../cuteafd-loader-io/src/tokenizer/tekken_v15_prefix.json"
    ))
    .unwrap();
    let base = fixture["config"]["default_num_special_tokens"].as_u64().unwrap() as usize;
    let mut names: Vec<_> = (0..base).map(|id| format!("<SPECIAL_{id}>")).collect();
    for (name, rank) in fixture["controls"].as_object().unwrap() {
        names[rank.as_u64().unwrap() as usize] = name.clone();
    }
    let specials: Vec<_> = names
        .iter()
        .enumerate()
        .map(|(rank, name)| json!({"rank": rank, "token_str": name}))
        .collect();
    let vocab: Vec<_> = fixture["bytes"]
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
        .map(|(rank, bytes)| json!({"rank": rank, "token_bytes": bytes}))
        .collect();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(
        dir.path().join("tekken.json"),
        serde_json::to_vec(&json!({
            "config": fixture["config"],
            "model_settings_builder": fixture["model_settings_builder"],
            "special_tokens": specials,
            "vocab": vocab
        }))
        .unwrap(),
    )
    .unwrap();
    let tok = LoadedTokenizer::from_snapshot(dir.path()).unwrap();
    let enc = MistralEncoding::from_snapshot(dir.path()).unwrap();
    assert!(enc.supports_thinking_off());
    let profile = ModelProfile::new("nemo-test", ModelEncoding::Mistral(Arc::new(enc)))
        .with_tokenizer(dir.path())
        .unwrap();
    assert!(profile.encoding.supports_thinking_off());

    let expected_prompt =
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi [THINK][/INST][THINK][/THINK]";
    for extra in [
        json!({"thinking": {"type": "disabled"}}),
        json!({"thinking": "disabled"}),
        json!({"enable_thinking": false}),
        json!({"chat_template_kwargs": {"enable_thinking": false}}),
        json!({"chat_template_kwargs": {"thinking": false}}),
        json!({"reasoning_effort": "none"}),
        json!({"chat_template_kwargs": {"reasoning_effort": "none"}}),
        json!({"thinking": {"type": "disabled"}, "reasoning_effort": "max"}),
        json!({"thinking": {"type": "disabled"}, "reasoning_effort": "medium"}),
    ] {
        let mut body = json!({
            "model": "nemo-test",
            "messages": [{"role": "user", "content": "Hi [THINK]"}]
        });
        body.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
        let built = build(&profile, NativeLimits::default(), &Default::default(), body)
            .unwrap_or_else(|e| panic!("tekken off {extra}: {}", e.message));
        assert_eq!(built.prompt(), expected_prompt, "{extra}");
        let ids = tok.encode_prompt(built.prompt(), built.literal_spans()).unwrap();
        assert!(ids.ends_with(&[4, 34, 35]), "{extra}: expected [..., 4, 34, 35], got {ids:?}");
        let controls: Vec<u32> = ids.iter().copied().filter(|&id| id < 1000).collect();
        // Exact control sequence: <s>(1), [MODEL_SETTINGS](36), [/MODEL_SETTINGS](37),
        // [INST](3), [/INST](4), [THINK](34), [/THINK](35). Literal "[THINK]" stays BPE (>= 1000).
        assert_eq!(controls, vec![1, 36, 37, 3, 4, 34, 35], "{extra}: {ids:?}");
        assert_eq!(tok.decode_ids(&ids, false).unwrap().text, built.prompt(), "{extra}");
    }

    // Tool-result turn with thinking off also ends with control IDs [..., 8, 34, 35].
    let tool_body = json!({
        "model": "nemo-test",
        "thinking": {"type": "disabled"},
        "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        "messages": [
            {"role": "user", "content": "Run f"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
            ]},
            {"role": "tool", "tool_call_id": "c1", "content": "ok"}
        ]
    });
    let built = build(&profile, NativeLimits::default(), &Default::default(), tool_body).unwrap();
    assert!(built.prompt().ends_with("[TOOL_RESULTS]ok[/TOOL_RESULTS][THINK][/THINK]"));
    let ids = tok.encode_prompt(built.prompt(), built.literal_spans()).unwrap();
    assert!(ids.ends_with(&[8, 34, 35]), "tool turn must end with [..., 8, 34, 35]: {ids:?}");

    // Settings without "low" fall back to the template default when thinking is off.
    let no_low_settings = serde_json::from_value(json!({
        "reasoning_effort": {
            "type": "enum",
            "accepts_none": false,
            "default": "medium",
            "values": ["medium", "high"]
        },
        "json_schema": {"type": "json_schema"}
    }))
    .unwrap();
    let no_low_enc = MistralEncoding { renderer: Renderer::Tekken(no_low_settings), tokens: encoding().tokens };
    let off_body = json!({"messages": [{"role": "user", "content": "Hi"}], "thinking": {"type": "disabled"}});
    assert_eq!(
        no_low_enc.render(&off_body, &options(&off_body)).unwrap(),
        "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"medium\"}[/MODEL_SETTINGS][INST]Hi[/INST][THINK][/THINK]"
    );
}

fn weather() -> ToolDefinition {
    ToolDefinition { name: "get_weather".into(), description: None, strict: None,
        parameters: json!({"type": "object", "properties": {"city": {"type": "string"}}}) }
}

fn run(text: &str, tools: bool, split: usize) -> (String, String, Vec<(String, String)>, usize) {
    let mut parser = MistralOutputParser::new(MistralParserOptions {
        tools: tools.then(|| vec![weather()]), stop_sequences: Vec::new() });
    let mut chunks = parser.push(&text[..split]);
    chunks.extend(parser.push(&text[split..]));
    chunks.extend(parser.finish());
    let (mut reasoning, mut content, mut calls) = (String::new(), String::new(), Vec::new());
    for chunk in chunks {
        match chunk {
            OutputChunk::Reasoning { content: text } => reasoning.push_str(&text),
            OutputChunk::Raw { content: text } => content.push_str(&text),
            OutputChunk::ToolCall { tool_name, arguments } => calls.push((tool_name, arguments)),
            OutputChunk::ToolArgumentsDelta { content: text } => calls.last_mut().unwrap().1.push_str(&text),
            OutputChunk::ToolCallBegin => {}
            other => panic!("unexpected {other:?}"),
        }
    }
    (reasoning, content, calls, parser.tool_calls())
}

fn splits(text: &str) -> impl Iterator<Item = usize> + '_ {
    text.char_indices().map(|(index, _)| index).chain([text.len()])
}

#[test]
fn reasoning_content_and_calls_are_independent_of_chunking() {
    let text = "[THINK]Need é weather.[/THINK]Checking.[TOOL_CALLS]get_weather[ARGS]{\"city\": \"台北\", \"n\": [1, {\"a\": \"}\"}]}[TOOL_CALLS]get_weather[ARGS]{}";
    for split in splits(text) {
        let (reasoning, content, calls, count) = run(text, true, split);
        assert_eq!(reasoning, "Need é weather.");
        assert_eq!(content, "Checking.");
        assert_eq!(calls, [("get_weather".into(), "{\"city\": \"台北\", \"n\": [1, {\"a\": \"}\"}]}".into()),
            ("get_weather".into(), "{}".into())], "split {split}");
        assert_eq!(count, 2);
    }
}

#[test]
fn answers_without_thinking_start_as_content() {
    for split in splits("Just 4.") {
        let (reasoning, content, calls, _) = run("Just 4.", true, split);
        assert_eq!((reasoning.as_str(), content.as_str(), calls.len()), ("", "Just 4.", 0));
    }
}

#[test]
fn unreadable_calls_return_as_content_and_never_count() {
    for (text, expected) in [
        ("A [TOOL_CALLS]get_weather{\"city\": 1}", "A [TOOL_CALLS]get_weather{\"city\": 1}"),
        ("A [TOOL_CALLS][ARGS]{}", "A [TOOL_CALLS][ARGS]{}"),
        ("A [TOOL_CALLS]get_weather[ARGS]not json", "A [TOOL_CALLS]get_weather[ARGS]not json"),
        ("A [TOOL_CALLS]get_weather[ARGS]{\"city\": \"x\"", "A [TOOL_CALLS]get_weather[ARGS]{\"city\": \"x\""),
        ("A [TOOL_CALLS]get_weather[ARGS][1]", "A [TOOL_CALLS]get_weather[ARGS][1]"),
    ] {
        for split in splits(text) {
            let (_, content, calls, count) = run(text, true, split);
            assert_eq!((content.as_str(), calls.len(), count), (expected, 0, 0), "{text} @ {split}");
        }
    }
}

#[test]
fn undeclared_tools_and_turn_markers_end_the_output() {
    let mut parser = MistralOutputParser::new(MistralParserOptions { tools: None, stop_sequences: vec!["STOP".into()] });
    let chunks = parser.push("Answer[TOOL_CALLS]get_weather[ARGS]{}");
    assert!(matches!(parser.stop(), Some(crate::openai::chat::glm5::parser::GlmStop::Marker(m)) if m == TOOL_CALLS));
    assert!(matches!(&chunks[..], [OutputChunk::Raw { content }] if content == "Answer"));
    let mut parser = MistralOutputParser::new(MistralParserOptions { tools: Some(vec![weather()]), stop_sequences: vec!["STOP".into()] });
    let chunks = parser.push("[THINK]no STOP here[/THINK]ok STOP more");
    assert!(matches!(parser.stop(), Some(crate::openai::chat::glm5::parser::GlmStop::Sequence(s)) if s == "STOP"));
    assert_eq!(chunks.iter().filter(|c| matches!(c, OutputChunk::Raw { .. })).count(), 1);
}

#[test]
fn text_after_a_parsed_call_is_dropped() {
    let text = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"x\"} trailing words";
    for split in splits(text) {
        let (_, content, calls, count) = run(text, true, split);
        assert_eq!((content.as_str(), calls.len(), count), ("", 1, 1), "{split}");
    }
}

// ------------------------------------------------------- streamed args

mod streamed_args {
    use super::*;

    /// The assembled arguments of a parse: the `ToolCall` opener's bytes plus
    /// every `ToolArgumentsDelta`, exactly as a client concatenates them.
    fn assembled(chunks: &[OutputChunk]) -> String {
        let mut text = String::new();
        for chunk in chunks {
            match chunk {
                OutputChunk::ToolCall { arguments, .. } => text.push_str(arguments),
                OutputChunk::ToolArgumentsDelta { content } => text.push_str(content),
                _ => {}
            }
        }
        text
    }

    fn parse_streaming(text: &str, streaming: bool) -> (Vec<OutputChunk>, usize) {
        let mut parser = MistralOutputParser::with_stream_args(MistralParserOptions {
            tools: Some(vec![weather()]), stop_sequences: Vec::new() }, streaming);
        let mut chunks = Vec::new();
        for character in text.chars() {
            chunks.extend(parser.push(&character.to_string()));
        }
        chunks.extend(parser.finish());
        (chunks, parser.tool_calls())
    }

    /// Every two-way split, including one inside the closing brace, must stream
    /// the same bytes the hold path assembles.
    fn assert_streamed_matches_hold(shape: &str, text: &str) {
        let (hold, hold_calls) = parse_streaming(text, false);
        let (streamed, streamed_calls) = parse_streaming(text, true);
        assert_eq!((hold_calls, streamed_calls), (1, 1), "{shape}");
        assert_eq!(assembled(&streamed), assembled(&hold), "{shape}: streamed == held, byte for byte");
        for split in text.char_indices().map(|(index, _)| index).chain([text.len()]) {
            let mut parser = MistralOutputParser::with_stream_args(MistralParserOptions {
                tools: Some(vec![weather()]), stop_sequences: Vec::new() }, true);
            let mut chunks = parser.push(&text[..split]);
            chunks.extend(parser.push(&text[split..]));
            chunks.extend(parser.finish());
            assert_eq!(assembled(&chunks), assembled(&hold), "{shape}: split at {split}");
        }
        // A buffering constructor would pass every check above; prove a delta
        // actually arrives before the call closes.
        let close = text.rfind('}').expect("the object closes");
        let mut parser = MistralOutputParser::with_stream_args(MistralParserOptions {
            tools: Some(vec![weather()]), stop_sequences: Vec::new() }, true);
        let mut saw_delta_before_close = false;
        for (index, character) in text.char_indices() {
            let chunks = parser.push(&character.to_string());
            if index < close
                && chunks.iter().any(|chunk| matches!(chunk, OutputChunk::ToolArgumentsDelta { .. }))
            {
                saw_delta_before_close = true;
            }
        }
        parser.finish();
        assert!(saw_delta_before_close, "{shape}: a delta must arrive before the call closes");
    }

    #[test]
    fn arguments_stream_byte_for_byte() {
        assert_streamed_matches_hold("one call", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Taipei\"}");
    }

    /// The whitespace between `[ARGS]` and `{` is not part of the arguments in
    /// hold mode, so it must not be streamed either.
    #[test]
    fn whitespace_before_the_object_is_not_streamed() {
        let text = "[TOOL_CALLS]get_weather[ARGS]   {\"city\": \"Oslo\"}";
        assert_streamed_matches_hold("leading whitespace", text);
        let (streamed, _) = parse_streaming(text, true);
        assert_eq!(assembled(&streamed), "{\"city\": \"Oslo\"}");
    }

    #[test]
    fn a_chunk_boundary_inside_the_closing_brace_does_not_leak() {
        assert_streamed_matches_hold("split close", "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"台北\"}");
    }

    /// A call cut off before its object closes is content in hold mode; the
    /// streamed call is counted and left incomplete.
    #[test]
    fn a_truncated_call_fails_the_streamed_call() {
        let text = "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Oslo\"";
        let (hold, hold_calls) = parse_streaming(text, false);
        assert_eq!(hold_calls, 0);
        assert!(hold.iter().any(|chunk| matches!(chunk, OutputChunk::Raw { .. })));
        let (streamed, streamed_calls) = parse_streaming(text, true);
        assert_eq!(streamed_calls, 1);
        assert!(serde_json::from_str::<Value>(&assembled(&streamed)).is_err());
    }
}

#[test]
fn stop_policy_continues_past_mistral_tool_markers_without_tools() {
    use crate::openai::chat::glm5::TextParser;
    use deepseek_recipe::stream::OutputChunk;

    let ignore = cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 0 };
    let mut parser = MistralOutputParser::new(MistralParserOptions {
        tools: None,
        stop_sequences: vec![],
    })
    .with_stop_policy(ignore);
    let mut chunks = parser.push(&format!("alpha{TOOL_CALLS}beta{ARGS}gamma"));
    chunks.extend(parser.finish());
    assert_eq!(parser.stop(), None);
    let content: String = chunks
        .iter()
        .filter_map(|c| match c {
            OutputChunk::Raw { content } => Some(content.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(content, "alphabetagamma");
}

#[test]
fn late_system_messages_keep_their_own_tokens_and_the_cached_prefix() {
    let settings = serde_json::from_value(json!({"reasoning_effort": {"type": "enum", "accepts_none": false,
        "default": "high", "values": ["low", "high", "max"]}, "json_schema": {"type": "json_schema"}})).unwrap();
    let tekken = MistralEncoding { renderer: Renderer::Tekken(settings), tokens: encoding().tokens };
    let user = json!({"role": "user", "content": "Go"});
    let answer = json!({"role": "assistant", "content": "Done"});
    let system = |text: &str| json!({"role": "system", "content": text});
    let calls = |ids: &[&str]| json!({"role": "assistant", "content": "", "tool_calls": ids.iter()
        .map(|id| json!({"id": id, "type": "function", "function": {"name": "f", "arguments": "{}"}})).collect::<Vec<_>>()});
    let result = |id: &str| json!({"role": "tool", "tool_call_id": id, "content": id});
    for encoding in [encoding(), tekken] {
        let render = |messages: &[Value]| {
            let body = json!({"messages": messages});
            encoding.render(&body, &options(&body))
        };
        for (name, history, tail) in [
            ("user", vec![user.clone(), system("S")], "[INST]Go[/INST][SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"),
            ("answer", vec![user.clone(), answer.clone(), system("S")], "Done</s>[INST][/INST][SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"),
            ("tool result", vec![user.clone(), calls(&["a"]), result("a"), system("S")],
                "[TOOL_RESULTS]a[/TOOL_RESULTS][INST][/INST][SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"),
            ("two in a row", vec![user.clone(), calls(&["a"]), result("a"), system("S"), system("T")],
                "[TOOL_RESULTS]a[/TOOL_RESULTS][INST][/INST][SYSTEM_PROMPT]S[/SYSTEM_PROMPT][SYSTEM_PROMPT]T[/SYSTEM_PROMPT]"),
            ("parallel results", vec![user.clone(), calls(&["a", "b"]), result("a"), result("b"), system("S")],
                "[TOOL_RESULTS]a[/TOOL_RESULTS][TOOL_RESULTS]b[/TOOL_RESULTS][INST][/INST][SYSTEM_PROMPT]S[/SYSTEM_PROMPT]"),
        ] {
            let prompt = render(&history).unwrap();
            assert!(prompt.ends_with(tail), "{name}: {prompt}");
            for next in [vec![answer.clone(), user.clone()], vec![calls(&["c"]), result("c"), system("U")], vec![user.clone()]] {
                let longer = render(&[history.clone(), next].concat()).unwrap();
                assert!(longer.starts_with(&prompt), "{name}: {longer}");
            }
        }
        assert!(render(&[user.clone(), calls(&["a", "b"]), result("a"), system("S"), result("b")]).is_err(),
            "a system message between the results of one call batch is refused, not dropped");
    }
}
