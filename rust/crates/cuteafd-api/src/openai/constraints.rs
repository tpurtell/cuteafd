use super::chat::{glm5::GlmOutputParser, hy4_flash};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};

/// Serialized structural grammar; worker compilation is bounded and cached.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct NativeConstraint(pub String);

/// Match the parser's actual input. Text parsers see a delimiter even when
/// BPE spells it in pieces. ID parsers keep such prose in the reasoning.
pub(super) enum ReasoningClose {
    Text(u32, &'static str),
    Token(u32),
    Glm(u32, bool),
    Hy4(u32),
}

/// Compose the answer format, tool calls and optional reasoning prefix.
pub(super) fn response_constraint(format: Option<Value>, tools: Option<&super::tools::ToolConstraints>,
    close: Option<ReasoningClose>) -> Result<Option<NativeConstraint>> {
    let content = match format.as_ref().and_then(|v| v.get("type")).and_then(Value::as_str) {
        None if format.is_none() => None,
        Some("text") => None,
        Some("json_object") => Some(json!({"type":"ds41_json_schema", "strict":false,
            "json_schema":{"type":"object", "additionalProperties":true}})),
        Some("json_schema") => {
            let definition = format.as_ref().unwrap().get("json_schema").context("response_format.json_schema is required")?;
            let schema = definition.get("schema").context("response_format.json_schema.schema is required")?;
            ensure!(schema.is_object() || schema.is_boolean(), "JSON schema must be an object or boolean");
            compile_schema(schema)?;
            let strict = match definition.get("strict") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(strict)) => *strict,
                _ => anyhow::bail!("response_format.json_schema.strict must be boolean"),
            };
            Some(json!({"type":"ds41_json_schema", "strict":strict, "json_schema":schema}))
        }
        Some("regex") => {
            let regex = format.as_ref().unwrap().get("regex").and_then(Value::as_str).context("response_format.regex must be a string")?;
            Some(json!({"type":"regex", "pattern":regex}))
        }
        _ => anyhow::bail!("unsupported response_format type"),
    };
    let calls = |tools: &super::tools::ToolConstraints| {
        let calls = tools.format.clone().expect("filtered");
        // Without reasoning the prompt already ends with the gap.
        if close.is_none() || tools.after_reasoning.is_empty() { return calls; }
        json!({"type":"sequence", "elements":[{"type":"const_string", "value":tools.after_reasoning}, calls]})
    };
    let content = match (content, tools.filter(|t| t.format.is_some())) {
        (Some(answer), Some(tools)) if !tools.required => json!({"type":"or", "elements":[answer, calls(tools)]}),
        (_, Some(tools)) if tools.required => calls(tools),
        (None, Some(tools)) => tools.triggered.clone().expect("tool formats come in pairs"),
        (Some(answer), _) => answer,
        (None, None) => return Ok(None),
    };
    let format = if let Some(close) = close {
        // Only the canonical token may cross into the constrained answer.
        let (token, reasoning) = match close {
            ReasoningClose::Text(id, text) => (id, json!({"type":"any_text", "excludes":[text]})),
            ReasoningClose::Glm(id, declared) => (id, json!({"type":"any_text",
                "excludes":GlmOutputParser::reasoning_excludes(false, declared)})),
            ReasoningClose::Hy4(id) => (id, json!({"type":"any_text",
                "excludes":hy4_flash::Hy4OutputParser::reasoning_excludes()})),
            ReasoningClose::Token(id) => (id, json!({"type":"any_tokens", "exclude_tokens":[id]})),
        };
        json!({"type":"sequence", "elements":[reasoning, {"type":"token", "token":token}, content]})
    } else { content };
    Ok(Some(NativeConstraint(serde_json::to_string(&json!({"type":"structural_tag", "format":format}))?)))
}

/// Ling permits a tool call to terminate reasoning implicitly. The reasoning
/// wildcard excludes both delimiters, so an assisted call cannot hide inside
/// unconstrained reasoning and evade its tool schema.
pub(super) fn ling_response_constraint(format: Option<Value>, thinking: bool,
    tools: Option<&super::tools::ToolConstraints>, think_close: u32)
    -> Result<Option<NativeConstraint>> {
    let Some(constraint) = response_constraint(format, tools, None)? else { return Ok(None) };
    if !thinking { return Ok(Some(constraint)); }
    let content = serde_json::from_str::<Value>(&constraint.0)?["format"].take();
    let close = json!({"type":"sequence","elements":[{"type":"token","token":think_close},content]});
    let continuation = match tools.and_then(|tools| tools.format.as_ref()) {
        Some(calls) => json!({"type":"or","elements":[close,calls]}),
        None => close,
    };
    let format = json!({"type":"sequence","elements":[
        {"type":"any_text","excludes":GlmOutputParser::reasoning_excludes(true, tools.is_some())},continuation]});
    Ok(Some(NativeConstraint(serde_json::to_string(&json!({"type":"structural_tag","format":format}))?)))
}

/// Mistral output: an optional `[THINK]…[/THINK]` block (token-delimited; the
/// template never forces one), then the answer, tools or both, composed as for
/// the other families.
pub(super) fn mistral_response_constraint(format: Option<Value>, tools: Option<&super::tools::ToolConstraints>,
    think: [u32; 2]) -> Result<Option<NativeConstraint>> {
    let Some(constraint) = response_constraint(format, tools, None)? else { return Ok(None) };
    let content = serde_json::from_str::<Value>(&constraint.0)?["format"].take();
    let reasoning = json!({"type":"optional", "content":{"type":"sequence", "elements":[
        {"type":"token", "token":think[0]},
        {"type":"any_tokens", "exclude_tokens":[think[1]]},
        {"type":"token", "token":think[1]}]}});
    let format = json!({"type":"sequence", "elements":[reasoning, content]});
    Ok(Some(NativeConstraint(serde_json::to_string(&json!({"type":"structural_tag", "format":format}))?)))
}

/// Inkling starts at a message boundary, not inside another family's thinking
/// prefix. Each reasoning/text/call channel closes independently; EOS ends the turn.
pub(super) fn inkling_response_constraint(format: Option<Value>, tools: Option<&super::tools::ToolConstraints>)
    -> Result<Option<NativeConstraint>> {
    let answer = response_constraint(format, None, None)?
        .map(|constraint| serde_json::from_str::<Value>(&constraint.0).map(|mut v| v["format"].take()))
        .transpose()?;
    let tools = tools.filter(|tools| tools.format.is_some());
    if answer.is_none() && tools.is_none() { return Ok(None); }
    let text = |value: &str| json!({"type":"const_string", "value":value});
    let channel = |kind: &str, content: Value| json!({"type":"tag",
        "begin":format!("<|message_model|><|content_{kind}|>"), "content":content, "end":"<|end_message|>"});
    let free = json!({"type":"any_text", "excludes":["<|end_message|>"]});
    let reasoning = channel("thinking", free.clone());
    let plain = channel("text", answer.unwrap_or(free.clone()));
    let body = if let Some(tools) = tools {
        let calls = json!({"type":"sequence", "elements":[
            {"type":"star", "content":channel("text", free)}, tools.format]});
        if tools.required { calls } else { json!({"type":"or", "elements":[plain, calls]}) }
    } else { plain };
    Ok(Some(NativeConstraint(json!({"type":"structural_tag", "format":{
        "type":"sequence", "elements":[{"type":"star", "content":reasoning}, body,
            {"type":"optional", "content":text("<|content_model_end_sampling|>")}]}}).to_string())))
}

/// MiniMax adaptively emits reasoning, a bare close prefix or neither.
pub(super) fn minimax_response_constraint(format: Option<Value>, tools: Option<&super::tools::ToolConstraints>,
    think: [u32; 2]) -> Result<Option<NativeConstraint>> {
    let Some(constraint) = response_constraint(format, tools, None)? else { return Ok(None) };
    let content = serde_json::from_str::<Value>(&constraint.0)?["format"].take();
    let reasoning = json!({"type":"optional", "content":{"type":"or", "elements":[
        {"type":"token", "token":think[1]},
        {"type":"sequence", "elements":[{"type":"token", "token":think[0]},
            {"type":"any_tokens", "exclude_tokens":[think[1]]}, {"type":"token", "token":think[1]}]}]}});
    Ok(Some(NativeConstraint(json!({"type":"structural_tag", "format":{
        "type":"sequence", "elements":[reasoning, content]}}).to_string())))
}

/// XTML starts inside think/response. Match the entire multi-token channel
/// boundary as a string; `<|close|>` alone also closes arguments and calls.
pub(super) fn kimi_response_constraint(format: Option<Value>, thinking: bool,
    tools: Option<&super::tools::ToolConstraints>) -> Result<Option<NativeConstraint>> {
    let answer = response_constraint(format, None, None)?
        .map(|constraint| serde_json::from_str::<Value>(&constraint.0).map(|mut v| v["format"].take()))
        .transpose()?;
    let tools = tools.filter(|tools| tools.format.is_some());
    if answer.is_none() && tools.is_none() { return Ok(None); }
    let close_response = "<|close|>response<|sep|>";
    let response = answer.clone().unwrap_or_else(|| json!({"type":"any_text", "excludes":[close_response]}));
    let text = |value: &str| json!({"type":"const_string", "value":value});
    let plain = json!({"type":"sequence", "elements":[response, text(close_response)]});
    let body = if let Some(tools) = tools {
        let call_response = json!({"type":"any_text", "excludes":[close_response]});
        let calls = json!({"type":"sequence", "elements":[call_response, text(close_response), tools.format]});
        if tools.required { calls } else { json!({"type":"or", "elements":[plain, calls]}) }
    } else { plain };
    let wire = if thinking {
        let begin = "<|close|>think<|sep|><|open|>response<|sep|>";
        // Required triggered_tags starts at its tag, not at preceding free text.
        json!({"type":"sequence", "elements":[
            {"type":"any_text", "excludes":["<|close|>think<|sep|>"]},
            {"type":"tag", "begin":begin, "content":body, "end":"<|close|>message<|sep|>"}]})
    } else { json!({"type":"sequence", "elements":[body, text("<|close|>message<|sep|>")]}) };
    Ok(Some(NativeConstraint(json!({"type":"structural_tag", "format":wire}).to_string())))
}

/// Muse's recipient-addressed turn, from after `<|start|>assistant`: its
/// private reasoning (` to=self`), optional commentary, then the constrained
/// part: a ` to=user` answer in the requested format, or the tool messages
/// (`tools.format`, `<|eom|>`-joined). The turn's `<|eot|>` is a stop token,
/// accepted where the grammar completes. Without a constraint, `Ok(None)`.
pub(super) fn muse_response_constraint(format: Option<Value>, tools: Option<&super::tools::ToolConstraints>)
    -> Result<Option<NativeConstraint>> {
    let answer = response_constraint(format, None, None)?
        .map(|constraint| serde_json::from_str::<Value>(&constraint.0).map(|mut v| v["format"].take()))
        .transpose()?;
    let tools = tools.filter(|tools| tools.format.is_some());
    if answer.is_none() && tools.is_none() { return Ok(None); }
    let text = |value: &str| json!({"type":"const_string", "value":value});
    let message_text = json!({"type":"any_text", "excludes":["<|eom|>", "<|eot|>", "<|start|>"]});
    let next = "<|eom|><|start|>assistant";
    // Reasoning first (the template always reasons), then any commentary messages.
    let reasoning = json!({"type":"sequence", "elements":[text(" to=self<|message|>"), message_text.clone(), text(next)]});
    let commentary = json!({"type":"star", "content":{"type":"sequence", "elements":[
        text(" to=commentary<|message|>"), message_text.clone(), text(next)]}});
    let reply = json!({"type":"sequence", "elements":[text(" to=user<|message|>"),
        answer.unwrap_or_else(|| message_text.clone())]});
    let body = match tools {
        Some(tools) if tools.required => tools.format.clone().expect("filtered"),
        Some(tools) => json!({"type":"or", "elements":[reply, tools.format.clone().expect("filtered")]}),
        None => reply,
    };
    let turn = json!({"type":"sequence", "elements":[reasoning, commentary, body]});
    Ok(Some(NativeConstraint(json!({"type":"structural_tag", "format":turn}).to_string())))
}

pub(super) fn response_validator(format: Option<&Value>) -> Result<Option<jsonschema::JSONSchema>> {
    let Some(format) = format else { return Ok(None); };
    let schema = match format.get("type").and_then(Value::as_str) {
        Some("json_schema") => format.get("json_schema").and_then(|v| v.get("schema"))
            .context("response_format.json_schema.schema is required")?.clone(),
        Some("json_object") => json!({"type":"object"}),
        _ => return Ok(None),
    };
    compile_schema(&schema).map(Some)
}

pub(super) fn compile_schema(schema: &Value) -> Result<jsonschema::JSONSchema> {
    let mut options = jsonschema::JSONSchema::options();
    // Match modern prefixItems/$defs schemas unless the caller declares an
    // older dialect. HTTP/file resolution remains disabled by crate features.
    if schema.get("$schema").is_none() { options.with_draft(jsonschema::Draft::Draft202012); }
    options.compile(schema).map_err(|error| anyhow::anyhow!("invalid JSON schema: {error}"))
}

pub(super) fn validate_complete(validator: &jsonschema::JSONSchema, content: &str) -> Result<()> {
    let value: Value = serde_json::from_str(content).context("native response is not complete JSON")?;
    ensure!(validator.is_valid(&value), "native response does not satisfy the requested JSON schema");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn schema_survives_conversion_and_reasoning_wrap() {
        let schema = json!({"type":"object", "properties":{"value":{"const":"allowed"}}, "required":["value"]});
        for thinking in [false, true] {
            let result = response_constraint(Some(json!({"type":"json_schema", "json_schema":{"schema":schema,"strict":false}})), None,
                thinking.then_some(ReasoningClose::Text(128822, "</think>"))).unwrap().unwrap();
            let encoded: Value = serde_json::from_str(&result.0).unwrap();
            let content = if thinking { &encoded["format"]["elements"][2] } else { &encoded["format"] };
            assert_eq!(content["json_schema"], schema);
            assert_eq!(content["strict"], false);
        }
        assert!(response_constraint(Some(json!({"type":"json_schema"})), None, None).is_err());
        assert!(response_constraint(Some(json!({"type":"json_schema","json_schema":{"schema":{"type":"invalid"}}})), None, None).is_err());
    }
    #[test]
    fn validation_respects_modern_and_declared_legacy_tuple_dialects() {
        for schema in [
            json!({"type":"array", "prefixItems":[{"const":true},{"const":null}], "items":false,"minItems":2}),
            json!({"$schema":"http://json-schema.org/draft-07/schema#", "type":"array", "items":[{"const":true},{"const":null}], "additionalItems":false,"minItems":2}),
        ] {
            let validator = compile_schema(&schema).unwrap();
            assert!(validate_complete(&validator, "[true,null]").is_ok());
            assert!(validate_complete(&validator, "[true,null,1]").is_err());
            assert!(validate_complete(&validator, "[null,true]").is_err());
        }
    }
    #[tokio::test]
    async fn invalid_completed_schema_output_is_never_successful() {
        use crate::openai::*;
        use axum::{body::{Body, to_bytes}, http::{Request, StatusCode}};
        use tower::ServiceExt;
        for streaming in [false, true] {
            let (send, mut receive) = tokio::sync::mpsc::channel::<NativeRequest>(1);
            let worker = tokio::spawn(async move {
                let job = receive.recv().await.unwrap();
                assert!(job.constraint.is_some());
                for event in [
                    InferenceChunk::Ready { system_fingerprint:None, prompt_usage:PromptUsage { prompt_tokens:1, prompt_cache_hit_tokens:0 } },
                    InferenceChunk::Text { content:"{\"wrong\":true}".into(), content_tokens:5 },
                    InferenceChunk::Finish { finish_reason:InferenceFinishReason::Stop },
                ] { if job.events.send(Ok(event)).is_err() { break; } }
            });
            let body = json!({"model":MODEL,"messages":[{"role":"user","content":"Return JSON."}],
                "thinking":{"type":"disabled"},"stream":streaming,
                "response_format":{"type":"json_schema","json_schema":{"schema":{"const":{"correct":true}}}}});
            let request = Request::post("/v1/chat/completions").header("content-type","application/json")
                .body(Body::from(body.to_string())).unwrap();
            let response = router(send).oneshot(request).await.unwrap();
            if streaming {
                assert_eq!(response.status(), StatusCode::OK);
                let bytes = to_bytes(response.into_body(), 1<<20).await.unwrap();
                let error = crate::openai::tests::terminal_sse_error(&bytes);
                assert!(error["error"]["message"].as_str().unwrap().contains("does not satisfy"));
            }
            else { assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR); }
            worker.await.unwrap();
        }
    }

}
