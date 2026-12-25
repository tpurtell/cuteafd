use std::collections::HashSet;

use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};

use crate::gateway::{
    turn::{ImageSource, Item, Part, Role, ToolChoice, ToolSpec, TurnRequest, WebSearchSpec},
    GatewayError,
};

pub(super) fn parse(value: &Value, require_max: bool) -> Result<(TurnRequest, bool), GatewayError> {
    if !value.is_object() {
        return Err(GatewayError::invalid("request must be a JSON object"));
    }
    let mut turn = TurnRequest {
        requested_model: string(value, "model")?,
        ..Default::default()
    };
    turn.max_output_tokens = number(value, "max_tokens")?;
    if require_max && turn.max_output_tokens.is_none() {
        return Err(GatewayError::invalid("max_tokens is required"));
    }
    if let Some(system) = field(value, "system") {
        turn.system = Some(
            parts(system)?
                .into_iter()
                .filter_map(|p| match p {
                    // Claude Code's per-request billing metadata line (its hash
                    // changes within a session) is not an instruction; at the
                    // head of the prompt it would defeat prefix caching. Only
                    // that line goes; any text after it in the block stays.
                    Part::Text { text } if text.starts_with("x-anthropic-billing-header:") => {
                        let rest = text.split_once('\n').map_or("", |(_, rest)| rest);
                        (!rest.is_empty()).then(|| rest.to_owned())
                    }
                    Part::Text { text } => Some(text),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("\n"),
        );
    }
    let messages = value
        .get("messages")
        .and_then(Value::as_array)
        .ok_or_else(|| GatewayError::invalid("messages must be an array"))?;
    let mut tools = Tools::declared(field(value, "tools"), messages)?;
    for message in messages {
        let role = match string(message, "role")?.as_str() {
            "user" => Role::User,
            "assistant" => Role::Assistant,
            "system" => Role::System,
            _ => {
                return Err(GatewayError::invalid(
                    "message role must be user, assistant or system",
                ))
            }
        };
        let content = message
            .get("content")
            .ok_or_else(|| GatewayError::invalid("message content is required"))?;
        if let Some(text) = content.as_str() {
            turn.items.push(Item::Message {
                role,
                content: vec![Part::text(text)],
            });
            continue;
        }
        let blocks = content.as_array().ok_or_else(|| {
            GatewayError::invalid("message content must be a string or block array")
        })?;
        let mut pending = Vec::new();
        for block in blocks {
            let item = match string(block, "type")?.as_str() {
                "tool_use" => {
                    let name = string(block, "name")?;
                    tools.called.insert(name.clone());
                    Some(Item::ToolCall {
                        id: string(block, "id")?,
                        name,
                        arguments: object(block, "input")?.to_string(),
                    })
                }
                "tool_result" => Some(Item::ToolResult {
                    call_id: string(block, "tool_use_id")?,
                    content: field(block, "content")
                        .map(|content| tools.result(content))
                        .transpose()?
                        .unwrap_or_default(),
                    is_error: boolean(block, "is_error")?.unwrap_or(false),
                }),
                "thinking" => {
                    let text = string(block, "thinking")?;
                    let signature = optional_string(block, "signature")?
                        .filter(|signature| !edited_own_thinking(&text, signature));
                    Some(Item::Reasoning { text, signature })
                }
                // Preserve opaque replay material without treating it as readable reasoning.
                "redacted_thinking" => Some(Item::Reasoning {
                    text: String::new(),
                    signature: Some(format!("redacted:{}", string(block, "data")?)),
                }),
                "server_tool_use" => Some(Item::ServerToolCall {
                    id: string(block, "id")?,
                    name: string(block, "name")?,
                    input: object(block, "input")?,
                }),
                "web_search_tool_result" => Some(Item::ServerToolResult {
                    call_id: string(block, "tool_use_id")?,
                    name: "web_search".into(),
                    output: search_output(block.get("content").unwrap_or(&Value::Null)),
                }),
                "tool_addition" | "tool_removal" => {
                    pending.extend(tools.change(block)?);
                    None
                }
                _ => {
                    pending.extend(part(block)?);
                    None
                }
            };
            if let Some(item) = item {
                if !pending.is_empty() {
                    turn.items.push(Item::Message {
                        role,
                        content: std::mem::take(&mut pending),
                    });
                }
                turn.items.push(item);
            }
        }
        if !pending.is_empty() {
            turn.items.push(Item::Message {
                role,
                content: pending,
            });
        }
    }
    tools.finish(&mut turn);
    if let Some(choice) = field(value, "tool_choice") {
        turn.tool_choice = match string(choice, "type")?.as_str() {
            "auto" => ToolChoice::Auto,
            "none" => ToolChoice::None,
            "any" => ToolChoice::Required,
            "tool" => ToolChoice::Named {
                name: string(choice, "name")?,
            },
            _ => return Err(GatewayError::invalid("unknown tool_choice.type")),
        };
        turn.parallel_tool_calls = boolean(choice, "disable_parallel_tool_use")?.map(|v| !v);
    }
    turn.sampling.stop = strings(value, "stop_sequences")?;
    turn.sampling.temperature = float(value, "temperature")?;
    turn.sampling.top_p = float(value, "top_p")?;
    turn.sampling.top_k = number(value, "top_k")?;
    turn.sampling.ignore_eos = boolean(value, "ignore_eos")?.unwrap_or(false);
    turn.sampling.min_tokens = number(value, "min_tokens")?;
    if let Some(thinking) = field(value, "thinking") {
        let kind = string(thinking, "type")?;
        turn.reasoning.enabled = Some(match kind.as_str() {
            "enabled" | "adaptive" => true,
            "disabled" | "between_tools" => false,
            _ => return Err(GatewayError::invalid("unknown thinking.type")),
        });
        if turn.reasoning.enabled == Some(false) && field(thinking, "display").is_some() {
            return Err(GatewayError::invalid(format!(
                "thinking.display is not allowed with thinking.type {kind}"
            )));
        }
        // Anthropic: no thinking up front, though thinking blocks may still come.
        turn.reasoning.off_if_possible = kind == "between_tools";
        turn.reasoning.budget_tokens = number(thinking, "budget_tokens")?;
        turn.reasoning.return_text =
            thinking.get("display").and_then(Value::as_str) != Some("omitted");
    } else {
        // A request without the field (Claude Code's title, quota and web
        // search calls) must not reason where the model can do without.
        turn.reasoning.enabled = Some(false);
        turn.reasoning.off_if_possible = true;
        turn.reasoning.return_text = true;
    }
    let output = field(value, "output_config");
    turn.reasoning.effort = output
        .map(|v| optional_string(v, "effort"))
        .transpose()?
        .flatten()
        .or(optional_string(value, "effort")?);
    turn.response_format = output
        .and_then(|v| field(v, "format"))
        .or_else(|| field(value, "output_format"))
        .cloned();
    Ok((turn, boolean(value, "stream")?.unwrap_or(false)))
}

const ONE_SEARCH: &str = "only one hosted web search tool is supported";

/// The tools of a conversation, followed through its messages. The model finds
/// a definition in the head of the prompt when `tools` offers it from the start
/// and otherwise where the conversation adds it, so that adding one leaves
/// everything before it, and its place in the prefix cache, as it was.
#[derive(Default)]
struct Tools {
    /// Every definition known so far, in `tools` order; the latest of a name.
    known: Vec<ToolSpec>,
    /// Names the model may call at this point.
    active: HashSet<String>,
    /// `tools` without the entries marked `defer_loading`.
    head: Vec<ToolSpec>,
    /// The names in `tools`, marked or not.
    declared: Vec<String>,
    /// Whether the conversation holds a `tool_addition` or `tool_removal`.
    changed: bool,
    /// Whether any definition is marked `defer_loading`. Without one, a
    /// `tool_reference` in a tool result says nothing new and is skipped.
    deferring: bool,
    /// Names called so far.
    called: HashSet<String>,
    /// Names a tool result loaded before the model ever called them.
    loaded: HashSet<String>,
    /// The first definition the conversation added.
    first: Option<ToolSpec>,
    search: Option<WebSearchSpec>,
    /// Hosted searches taken out of the one active slot, kept for a later reference.
    searches: Vec<WebSearchSpec>,
}

impl Tools {
    fn declared(tools: Option<&Value>, messages: &[Value]) -> Result<Self, GatewayError> {
        let mut out = Self::default();
        let Some(tools) = tools else { return Ok(out) };
        let tools = tools
            .as_array()
            .ok_or_else(|| GatewayError::invalid("tools must be an array"))?;
        let mut deferred = 0;
        for tool in tools {
            let defer = boolean(tool, "defer_loading")?.unwrap_or(false);
            deferred += usize::from(defer);
            let Some(spec) = out.define(tool)? else { continue };
            if !defer {
                out.active.insert(spec.name.clone());
                out.head.push(spec.clone());
            }
            out.declared.push(spec.name.clone());
            out.known.push(spec);
        }
        out.deferring = deferred > 0;
        let adds = |message: &Value| {
            let blocks = message["content"].as_array().into_iter().flatten();
            blocks.into_iter().any(|block| block["type"] == "tool_addition")
        };
        if deferred > 0 && deferred == tools.len() && !messages.iter().any(adds) {
            return Err(GatewayError::invalid(
                "At least one tool must have defer_loading=false. All tools cannot be deferred.",
            ));
        }
        Ok(out)
    }

    /// Read one definition: a client tool, or `None` for a hosted search, which
    /// takes the active slot.
    fn define(&mut self, tool: &Value) -> Result<Option<ToolSpec>, GatewayError> {
        let kind = optional_string(tool, "type")?.unwrap_or_else(|| "custom".into());
        if !kind.starts_with("web_search_") {
            return client_tool(tool, &kind).map(Some);
        }
        if self.search.is_some() {
            return Err(GatewayError::invalid(ONE_SEARCH));
        }
        let allowed_domains = strings(tool, "allowed_domains")?;
        let blocked_domains = strings(tool, "blocked_domains")?;
        if !allowed_domains.is_empty() && !blocked_domains.is_empty() {
            return Err(GatewayError::invalid(
                "web search accepts allowed_domains or blocked_domains, not both",
            ));
        }
        self.search = Some(WebSearchSpec {
            name: string(tool, "name")?,
            max_uses: number(tool, "max_uses")?,
            allowed_domains,
            blocked_domains,
            user_location: field(tool, "user_location").cloned(),
        });
        Ok(None)
    }

    /// Offer `tool` from this point on.
    fn add(&mut self, tool: ToolSpec) -> Part {
        self.active.insert(tool.name.clone());
        self.first.get_or_insert_with(|| tool.clone());
        Part::ToolAdded { tool }
    }

    /// Tool result content, with the definition of each tool it loads.
    fn result(&mut self, content: &Value) -> Result<Vec<Part>, GatewayError> {
        let Some(blocks) = content.as_array().filter(|_| self.deferring) else {
            return parts(content);
        };
        let mut out = Vec::new();
        for block in blocks {
            if block["type"] != "tool_reference" {
                out.extend(part(block)?);
                continue;
            }
            let name = string(block, "tool_name")?;
            if let Some(tool) = self.known.iter().find(|tool| tool.name == name).cloned() {
                if !self.called.contains(&name) {
                    self.loaded.insert(name);
                }
                out.push(self.add(tool));
            } else if self.search.as_ref().is_none_or(|search| search.name != name) {
                return Err(GatewayError::invalid(format!(
                    "Tool reference '{name}' not found in available tools"
                )));
            }
        }
        Ok(out)
    }

    /// Apply one `tool_addition` or `tool_removal` block. The part, if any,
    /// tells the model; a hosted search changes the head of the prompt instead.
    fn change(&mut self, change: &Value) -> Result<Option<Part>, GatewayError> {
        self.changed = true;
        let tool = object(change, "tool")?;
        let add = change["type"] == "tool_addition";
        match string(&tool, "type")?.as_str() {
            "tool_definition" if add => {
                let definition = object(&tool, "definition")?;
                let name = string(&definition, "name")?;
                self.search.take_if(|search| search.name == name);
                self.searches.retain(|search| search.name != name);
                let at = self.known.iter().position(|tool| tool.name == name);
                let Some(spec) = self.define(&definition)? else {
                    let replaced = at.map(|at| self.known.remove(at).name);
                    return Ok(replaced.filter(|name| self.active.remove(name)).map(|name| Part::ToolRemoved { name }));
                };
                let same = at.is_some_and(|at| self.known[at] == spec);
                match at {
                    Some(at) => self.known[at] = spec.clone(),
                    None => self.known.push(spec.clone()),
                }
                if boolean(&definition, "defer_loading")?.unwrap_or(false) {
                    self.deferring = true;
                    return Ok(self.active.remove(&name).then_some(Part::ToolRemoved { name }));
                }
                Ok((!same || !self.active.contains(&name)).then(|| self.add(spec)))
            }
            "tool_reference" => {
                let name = string(&tool, "name")?;
                if let Some(at) = self.searches.iter().position(|search| search.name == name) {
                    if add {
                        if self.search.is_some() {
                            return Err(GatewayError::invalid(ONE_SEARCH));
                        }
                        self.search = Some(self.searches.remove(at));
                    }
                    return Ok(None);
                }
                if self.search.as_ref().is_some_and(|search| search.name == name) {
                    if !add {
                        self.searches.extend(self.search.take());
                    }
                    return Ok(None);
                }
                let Some(spec) = self.known.iter().find(|tool| tool.name == name).cloned() else {
                    return Err(GatewayError::invalid(format!(
                        "tool reference '{name}' is not declared in tools"
                    )));
                };
                if add {
                    return Ok((!self.active.contains(&name)).then(|| self.add(spec)));
                }
                Ok(self.active.remove(&name).then_some(Part::ToolRemoved { name }))
            }
            kind => Err(GatewayError::unsupported(format!(
                "{} of a {kind} is not supported",
                string(change, "type")?
            ))),
        }
    }

    /// What the model is offered at the end of the conversation.
    fn finish(self, turn: &mut TurnRequest) {
        let Self { known, active, mut head, loaded, first, search, .. } = self;
        if self.deferring || self.changed { turn.declared_names = Some(self.declared); }
        turn.tools = known.into_iter().filter(|tool| active.contains(&tool.name)).collect();
        // Claude Code may drop the mark of a tool it has loaded. The result that
        // loaded it still says where its definition belongs.
        if head.iter().any(|tool| !loaded.contains(&tool.name)) || search.is_some() {
            head.retain(|tool| !loaded.contains(&tool.name));
        }
        // Templates explain how to call a tool only next to a definition in the
        // head, so the first tool of a conversation without any goes there too.
        if head.is_empty() && search.is_none() {
            head.extend(first);
        }
        turn.head_tools = (head != turn.tools).then_some(head);
        turn.hosted.web_search = search;
    }
}

/// Read the definition of a tool the client runs.
fn client_tool(tool: &Value, kind: &str) -> Result<ToolSpec, GatewayError> {
    let mut parameters = if kind == "custom" {
        object(tool, "input_schema")?
    } else {
        client_schema(kind).ok_or_else(|| GatewayError::unsupported(format!("Input tag '{kind}': unsupported Anthropic tool type; supply a custom tool with input_schema")))?
    };
    let mut description = optional_string(tool, "description")?.or_else(|| (kind != "custom").then(|| format!("Anthropic client tool {kind}; execute the requested command on the client.")));
    if kind.starts_with("computer_") {
        let width = number(tool, "display_width_px")?
            .filter(|v| *v > 0)
            .ok_or_else(|| GatewayError::invalid("display_width_px must be positive"))?;
        let height = number(tool, "display_height_px")?
            .filter(|v| *v > 0)
            .ok_or_else(|| GatewayError::invalid("display_height_px must be positive"))?;
        let display = number(tool, "display_number")?;
        let zoom = boolean(tool, "enable_zoom")?.unwrap_or(false);
        if !zoom {
            if let Some(actions) = parameters["properties"]["action"]["enum"].as_array_mut()
            {
                actions.retain(|v| v != "zoom");
            }
            parameters["properties"]
                .as_object_mut()
                .unwrap()
                .remove("region");
        }
        let details = format!("Display: {width}x{height} pixels; display_number={display:?}; enable_zoom={zoom}. Coordinates are [x,y] pixels.");
        description = Some(format!("{} {details}", description.unwrap_or_default()));
    }
    Ok(ToolSpec {
        name: string(tool, "name")?,
        description,
        parameters,
        strict: boolean(tool, "strict")?.unwrap_or(false),
    })
}

/// An optional field: JSON `null` is the same as leaving it out.
fn field<'a>(v: &'a Value, key: &str) -> Option<&'a Value> {
    v.get(key).filter(|v| !v.is_null())
}
fn string(v: &Value, key: &str) -> Result<String, GatewayError> {
    v.get(key)
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| GatewayError::invalid(format!("{key} must be a string")))
}
fn optional_string(v: &Value, key: &str) -> Result<Option<String>, GatewayError> {
    field(v, key).map(|_| string(v, key)).transpose()
}
fn object(v: &Value, key: &str) -> Result<Value, GatewayError> {
    v.get(key)
        .filter(|v| v.is_object())
        .cloned()
        .ok_or_else(|| GatewayError::invalid(format!("{key} must be an object")))
}
fn number(v: &Value, key: &str) -> Result<Option<u32>, GatewayError> {
    field(v, key)
        .map(|n| {
            n.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| {
                    GatewayError::invalid(format!("{key} must be an unsigned 32-bit integer"))
                })
        })
        .transpose()
}
fn boolean(v: &Value, key: &str) -> Result<Option<bool>, GatewayError> {
    field(v, key)
        .map(|n| {
            n.as_bool()
                .ok_or_else(|| GatewayError::invalid(format!("{key} must be boolean")))
        })
        .transpose()
}
fn float(v: &Value, key: &str) -> Result<Option<f32>, GatewayError> {
    field(v, key)
        .map(|n| {
            n.as_f64()
                .filter(|n| (0.0..=1.0).contains(n))
                .map(|n| n as f32)
                .ok_or_else(|| {
                    GatewayError::invalid(format!("{key} must be a number between 0 and 1"))
                })
        })
        .transpose()
}
fn strings(v: &Value, key: &str) -> Result<Vec<String>, GatewayError> {
    match field(v, key) {
        None => Ok(Vec::new()),
        Some(v) => v
            .as_array()
            .ok_or_else(|| GatewayError::invalid(format!("{key} must be a string array")))?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| GatewayError::invalid(format!("{key} must contain strings")))
            })
            .collect(),
    }
}
fn parts(v: &Value) -> Result<Vec<Part>, GatewayError> {
    if let Some(text) = v.as_str() {
        return Ok(vec![Part::text(text)]);
    }
    v.as_array()
        .ok_or_else(|| GatewayError::invalid("content must be a string or block array"))?
        .iter()
        .try_fold(Vec::new(), |mut out, b| {
            out.extend(part(b)?);
            Ok(out)
        })
}
fn part(block: &Value) -> Result<Vec<Part>, GatewayError> {
    Ok(match string(block, "type")?.as_str() {
        "text" => vec![Part::text(string(block, "text")?)],
        "image" => {
            let source = block
                .get("source")
                .ok_or_else(|| GatewayError::invalid("image source is required"))?;
            let source = match string(source, "type")?.as_str() {
                "base64" => ImageSource::Base64 {
                    media_type: string(source, "media_type")?,
                    data: string(source, "data")?,
                },
                "url" => ImageSource::Url {
                    url: string(source, "url")?,
                },
                kind => {
                    return Err(GatewayError::unsupported(format!(
                        "image source {kind} is not supported"
                    )))
                }
            };
            vec![Part::Image {
                source,
                detail: None,
            }]
        }
        "document" => {
            let source = block
                .get("source")
                .ok_or_else(|| GatewayError::invalid("document source is required"))?;
            let mut out = Vec::new();
            if let Some(context) = optional_string(block, "context")? {
                out.push(Part::text(context));
            }
            match string(source, "type")?.as_str() {
                "text" => out.push(Part::text(string(source, "data")?)),
                "content" => out.extend(parts(source.get("content").ok_or_else(|| {
                    GatewayError::invalid("document source.content is required")
                })?)?),
                "base64" if source["media_type"] == "text/plain" => {
                    let bytes = STANDARD.decode(string(source, "data")?).map_err(|_| {
                        GatewayError::invalid("text document data is invalid base64")
                    })?;
                    out.push(Part::text(String::from_utf8(bytes).map_err(|_| {
                        GatewayError::invalid("text document must be UTF-8")
                    })?));
                }
                // No backend reads these. Refusing one would refuse every later
                // turn of the conversation too, so the model is told instead.
                kind @ ("base64" | "url") => {
                    string(source, if kind == "url" { "url" } else { "data" })?;
                    let title = optional_string(block, "title")?
                        .map(|title| format!(" {title:?}"))
                        .unwrap_or_default();
                    let format = optional_string(source, "media_type")?
                        .map(|format| format!(" ({format})"))
                        .unwrap_or_default();
                    out.push(Part::text(format!(
                        "[Document{title}{format}: not readable. This server cannot read this kind of document, so none of its content is included here.]"
                    )));
                }
                "file" => {
                    return Err(GatewayError::unsupported(
                        "document file_id requires a Files API store; use text or base64",
                    ))
                }
                kind => {
                    return Err(GatewayError::unsupported(format!(
                        "document source {kind} is not supported"
                    )))
                }
            }
            out
        }
        "search_result" => {
            let mut out = Vec::new();
            if let Some(title) = block.get("title").and_then(Value::as_str) {
                out.push(Part::text(title));
            }
            if let Some(source) = block.get("source").and_then(Value::as_str) {
                out.push(Part::text(source));
            }
            if let Some(content) = block.get("content") {
                out.extend(parts(content)?);
            }
            out
        }
        kind if matches!(kind, "input_audio" | "audio" | "video")
            || kind.ends_with("tool_result") =>
        {
            return Err(GatewayError::unsupported(format!(
                "content block {kind} is not supported"
            )));
        }
        // Forward-compatible content such as container_upload is not
        // executable input. Preserve readable text if provided, otherwise skip.
        _ => block
            .get("text")
            .and_then(Value::as_str)
            .map(|s| vec![Part::text(s)])
            .unwrap_or_default(),
    })
}

fn search_output(content: &Value) -> Value {
    if let Some(hits) = content.as_array() {
        json!({"results": hits.iter().map(|hit| {
            let text = hit.get("encrypted_content").and_then(Value::as_str).and_then(|v| STANDARD.decode(v).ok()).and_then(|v| String::from_utf8(v).ok()).unwrap_or_default();
            json!({"url": hit["url"], "title": hit["title"], "content": text, "published": hit.get("page_age")})
        }).collect::<Vec<_>>()})
    } else {
        json!({"error": content.get("error_code").and_then(Value::as_str).unwrap_or("unavailable")})
    }
}

// Schemas derive from the documented commands for these schema-less client
// tools. Unknown versions are rejected rather than silently inventing a schema.
fn client_schema(kind: &str) -> Option<Value> {
    if matches!(kind, "bash_20241022" | "bash_20250124") {
        return Some(
            json!({"type":"object","properties":{"command":{"type":"string"},"restart":{"type":"boolean"}},"additionalProperties":false}),
        );
    }
    if matches!(
        kind,
        "text_editor_20241022"
            | "text_editor_20250124"
            | "text_editor_20250429"
            | "text_editor_20250728"
            | "memory_20250818"
    ) {
        let mut commands = vec!["view", "create", "str_replace", "insert"];
        if kind == "memory_20250818" {
            commands.extend(["delete", "rename"]);
        } else if matches!(kind, "text_editor_20241022" | "text_editor_20250124") {
            commands.push("undo_edit");
        }
        return Some(json!({"type":"object","properties":{
            "command":{"type":"string","enum":commands},"path":{"type":"string"},
            "file_text":{"type":"string"},"old_str":{"type":"string"},"new_str":{"type":"string"},
            "insert_line":{"type":"integer"},"insert_text":{"type":"string"},
            "view_range":{"type":"array","items":{"type":"integer"},"minItems":2,"maxItems":2},
            "old_path":{"type":"string"},"new_path":{"type":"string"}},"required":["command"],"additionalProperties":false}));
    }
    if matches!(
        kind,
        "computer_20241022" | "computer_20250124" | "computer_20251124"
    ) {
        // Official anthropic-quickstarts computer.py defines these versioned
        // action vocabularies and handler input fields.
        let mut actions = vec![
            "key",
            "type",
            "mouse_move",
            "left_click",
            "left_click_drag",
            "right_click",
            "middle_click",
            "double_click",
            "screenshot",
            "cursor_position",
        ];
        if kind != "computer_20241022" {
            actions.extend([
                "left_mouse_down",
                "left_mouse_up",
                "scroll",
                "hold_key",
                "wait",
                "triple_click",
            ]);
        }
        if kind == "computer_20251124" {
            actions.push("zoom");
        }
        let coordinate = json!({"type":"array","items":{"type":"integer","minimum":0},"minItems":2,"maxItems":2});
        return Some(json!({"type":"object","properties":{
            "action":{"type":"string","enum":actions},"text":{"type":"string"},
            "coordinate":coordinate,"start_coordinate":coordinate,
            "scroll_direction":{"type":"string","enum":["up","down","left","right"]},
            "scroll_amount":{"type":"integer","minimum":0},"duration":{"type":"number","minimum":0},
            "region":{"type":"array","items":{"type":"integer","minimum":0},"minItems":4,"maxItems":4}
        },"required":["action"],"additionalProperties":false}));
    }
    None
}

/// A signature this gateway synthesized that no longer matches its thinking
/// text: the client edited the block, so the stale signature is dropped and the
/// edit goes on unsigned. Foreign signatures are left for their issuer to check.
fn edited_own_thinking(text: &str, signature: &str) -> bool {
    let own = STANDARD
        .decode(signature)
        .is_ok_and(|raw| raw.starts_with(super::render::THINKING_SIGNATURE_PREFIX.as_bytes()));
    own && signature != super::render::thinking_signature(text)
}
