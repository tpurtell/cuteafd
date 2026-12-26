//! Response event lifecycle; one actor owns socket, turn stream, and optional TTS stream.
use super::{
    super::turn::{Item, Part, Role, StopReason, TurnEvent, Usage},
    audio,
    protocol::{id, wire_item},
};
use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};

pub type ReserveFuture = std::pin::Pin<
    Box<
        dyn std::future::Future<
                Output = Result<
                    tokio::sync::mpsc::OwnedPermit<String>,
                    tokio::sync::mpsc::error::SendError<()>,
                >,
            > + Send,
    >,
>;

pub type SynthInitFuture = futures::future::BoxFuture<
    'static,
    Result<audio::AudioChunkStream, super::super::GatewayError>,
>;

pub struct ActiveTts {
    pub tx: Option<tokio::sync::mpsc::Sender<String>>,
    pub permit: Option<tokio::sync::mpsc::OwnedPermit<String>>,
    pub reserve: Option<ReserveFuture>,
    pub init: Option<SynthInitFuture>,
    pub rx: Option<audio::AudioChunkStream>,
    pub cancel: tokio::sync::watch::Sender<bool>,
    pub audio_done: bool,
}

impl ActiveTts {
    /// Drop `permit`, any pending `reserve_owned` future (which holds a cloned
    /// `Sender`), and `tx` so the synthesizer observes EOF immediately with
    /// zero deadlock.
    pub fn close_input(&mut self) {
        self.permit = None;
        self.reserve = None;
        self.tx = None;
    }

    /// Cooperatively cancel and drop all TTS input/output handles, including
    /// any pending stream initialization future.
    pub fn abort(&mut self) {
        let _ = self.cancel.send(true);
        self.close_input();
        self.init = None;
        self.rx = None;
        self.audio_done = true;
    }

    /// Begin acquiring the next bounded-channel `OwnedPermit` if input is still
    /// open and no permit or in-flight reservation exists.
    pub fn ensure_reserve(&mut self) {
        if self.permit.is_none() && self.reserve.is_none() {
            if let Some(tx) = &self.tx {
                self.reserve = Some(Box::pin(tx.clone().reserve_owned()));
            }
        }
    }
}

impl Drop for ActiveTts {
    fn drop(&mut self) {
        self.abort();
    }
}

pub struct Output {
    pub id: String,
    pub item: Item,
    /// Accumulated raw bytes for assistant `Part::Audio` items (materialized to
    /// base64 lazily on retrieve, truncation, or finalization).
    pub audio_bytes: Vec<u8>,
    #[cfg(test)]
    pub full_audio_encodes: std::sync::atomic::AtomicUsize,
    pub finished: bool,
    pub tool_index: Option<usize>,
    pub published: bool,
    pub status: &'static str,
    pub synced_final: bool,
    tool_ended: bool,
}

impl Output {
    fn encode_full_audio(&self, raw: &[u8]) -> String {
        #[cfg(test)]
        self.full_audio_encodes
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        STANDARD.encode(raw)
    }

    /// Materialize a snapshot of this item for explicit retrieval or response
    /// serialization without mutating the live byte buffer.
    pub fn snapshot_item(&self) -> Item {
        let mut item = self.item.clone();
        if let Item::Message { content, .. } = &mut item {
            if let Some(Part::Audio { data, .. }) = content.get_mut(0) {
                if !self.finished && !self.audio_bytes.is_empty() {
                    *data = self.encode_full_audio(&self.audio_bytes);
                }
            }
        }
        item
    }
}

pub struct Response {
    pub id: String,
    pub generation_id: u64,
    pub conversation_id: Option<String>,
    pub metadata: Value,
    pub output: Vec<Output>,
    pub usage: Usage,
    pub stream: super::super::TurnStream,
    pub llm_done: Option<StopReason>,
    pub tts: Option<ActiveTts>,
    pub audio_out: bool,
    pub audio_format: String,
    pub beta: bool,
    pub previous_item_id: Option<String>,
    pub config: Value,
}

impl Response {
    pub fn object(&self, status: &str, details: Value) -> Value {
        let mut object = json!({"id":self.id,"object":"realtime.response","status":status,"status_details":details,
            "output":self.output.iter().map(|o|wire_item(&o.id,&o.snapshot_item(),o.status,self.beta)).collect::<Vec<_>>(),
            "conversation_id":self.conversation_id,"metadata":self.metadata,
            "usage":if status=="in_progress" {Value::Null} else {json!({"total_tokens":self.usage.input_tokens.saturating_add(self.usage.output_tokens),"input_tokens":self.usage.input_tokens,"output_tokens":self.usage.output_tokens,"input_token_details":{"cached_tokens":self.usage.cached_input_tokens,"text_tokens":self.usage.input_tokens,"audio_tokens":0,"cached_tokens_details":{"text_tokens":self.usage.cached_input_tokens,"audio_tokens":0}},"output_token_details":{"text_tokens":self.usage.output_tokens,"audio_tokens":0}})}});
        let modalities = if self.beta {
            "modalities"
        } else {
            "output_modalities"
        };
        let max = if self.beta {
            "max_response_output_tokens"
        } else {
            "max_output_tokens"
        };
        object[modalities] = self.config[modalities].clone();
        object[max] = self.config[max].clone();
        object
    }
    fn fields(&self, index: usize) -> Value {
        json!({"response_id":self.id,"item_id":self.output[index].id,"output_index":index})
    }
    fn event(&self, index: usize, kind: &str, extra: Value) -> Value {
        let mut event = self.fields(index);
        event["type"] = json!(kind);
        for (k, v) in extra.as_object().unwrap() {
            event[k] = v.clone();
        }
        event
    }
    fn add(&mut self, item: Item, tool_index: Option<usize>) -> Vec<Value> {
        let is_audio = matches!(
            &item,
            Item::Message { content, .. } if matches!(content.first(), Some(Part::Audio { .. }))
        );
        let index = self.output.len();
        self.output.push(Output {
            id: id("item"),
            item,
            audio_bytes: Vec::new(),
            #[cfg(test)]
            full_audio_encodes: std::sync::atomic::AtomicUsize::new(0),
            finished: false,
            tool_index,
            published: false,
            status: "in_progress",
            synced_final: false,
            tool_ended: false,
        });
        let mut events = vec![];
        if self.conversation_id.is_some() {
            let previous_item_id = self
                .output
                .get(index.wrapping_sub(1))
                .map(|o| o.id.clone())
                .or_else(|| self.previous_item_id.clone());
            events.push(json!({"type":if self.beta {"conversation.item.created"} else {"conversation.item.added"},"previous_item_id":previous_item_id,"item":wire_item(&self.output[index].id,&self.output[index].item ,"in_progress",self.beta)}));
        }
        events.push(self.event(
            index,
            "response.output_item.added",
            json!({"item":wire_item(&self.output[index].id,&self.output[index].item ,"in_progress",self.beta)}),
        ));
        if tool_index.is_none() {
            let part = if is_audio {
                json!({"type": "audio", "transcript": ""})
            } else {
                json!({"type": "text", "text": ""})
            };
            events.push(self.event(
                index,
                "response.content_part.added",
                json!({"content_index": 0, "part": part}),
            ));
        }
        events
    }
    fn ensure_audio_item(&mut self, events: &mut Vec<Value>) -> usize {
        if let Some(i) = self.output.iter().position(|o| {
            o.tool_index.is_none()
                && !o.finished
                && matches!(&o.item, Item::Message { content, .. } if matches!(content.first(), Some(Part::Audio { .. })))
        }) {
            return i;
        }
        let format = self.audio_format.clone();
        events.extend(self.add(
            Item::Message {
                role: Role::Assistant,
                content: vec![Part::Audio {
                    format,
                    data: String::new(),
                    transcript: Some(String::new()),
                }],
            },
            None,
        ));
        self.output.len() - 1
    }
    fn finish(&mut self, index: usize, completed: bool) -> Vec<Value> {
        if self.output[index].finished {
            return vec![];
        }
        // Materialize accumulated raw audio bytes into Part::Audio.data once.
        let is_audio = matches!(
            &self.output[index].item,
            Item::Message { content, .. } if matches!(content.first(), Some(Part::Audio { .. }))
        );
        if is_audio {
            let raw = std::mem::take(&mut self.output[index].audio_bytes);
            let encoded = if raw.is_empty() {
                String::new()
            } else {
                self.output[index].encode_full_audio(&raw)
            };
            if let Item::Message { content, .. } = &mut self.output[index].item {
                if let Some(Part::Audio { data, .. }) = content.get_mut(0) {
                    *data = encoded;
                }
            }
        }
        let mut events = vec![];
        match &self.output[index].item {
            Item::Message { content, .. } => match &content[0] {
                Part::Text { text } => {
                    events.push(self.event(
                        index,
                        if self.beta {
                            "response.text.done"
                        } else {
                            "response.output_text.done"
                        },
                        json!({"content_index":0,"text":text}),
                    ));
                    events.push(self.event(
                        index,
                        "response.content_part.done",
                        json!({"content_index":0,"part":{"type":"text","text":text}}),
                    ));
                }
                Part::Audio { transcript, .. } => {
                    let transcript = transcript.as_deref().unwrap_or("");
                    events.push(self.event(
                        index,
                        if self.beta {
                            "response.audio_transcript.done"
                        } else {
                            "response.output_audio_transcript.done"
                        },
                        json!({"content_index":0,"transcript":transcript}),
                    ));
                    events.push(self.event(
                        index,
                        if self.beta {
                            "response.audio.done"
                        } else {
                            "response.output_audio.done"
                        },
                        json!({"content_index":0}),
                    ));
                    events.push(self.event(
                        index,
                        "response.content_part.done",
                        json!({"content_index":0,"part":{"type":"audio","transcript":transcript}}),
                    ));
                }
                _ => {}
            },
            Item::ToolCall {
                arguments,
                id: call_id,
                name,
            } => events.push(self.event(
                index,
                "response.function_call_arguments.done",
                json!({"call_id":call_id,"name":name,"arguments":arguments}),
            )),
            _ => {}
        }
        self.output[index].finished = true;
        self.output[index].status = if completed { "completed" } else { "incomplete" };
        events.push(self.event(
            index,
            "response.output_item.done",
            json!({"item":wire_item(&self.output[index].id,&self.output[index].item ,self.output[index].status,self.beta)}),
        ));
        if !self.beta && self.conversation_id.is_some() {
            events.push(json!({"type":"conversation.item.done","item":wire_item(&self.output[index].id,&self.output[index].item ,self.output[index].status,self.beta)}));
        }
        events
    }
    pub fn event_audio(&mut self, chunk: audio::AudioChunk) -> Vec<Value> {
        if chunk.bytes.is_empty() {
            return vec![];
        }
        let mut events = vec![];
        let index = self.ensure_audio_item(&mut events);
        self.output[index].audio_bytes.extend_from_slice(&chunk.bytes);
        events.push(self.event(
            index,
            if self.beta {
                "response.audio.delta"
            } else {
                "response.output_audio.delta"
            },
            json!({"content_index": 0, "delta": STANDARD.encode(&chunk.bytes)}),
        ));
        events
    }
    pub fn event_turn(&mut self, event: TurnEvent) -> Vec<Value> {
        let mut events = vec![];
        match event {
            TurnEvent::TextDelta { text } => {
                // Validated by `protocol::updated`: `audio_out` is enabled only for
                // GA `output_modalities: ["audio"]` and Beta `modalities: ["text", "audio"]`,
                // both of which stream audio + audio_transcript events (never separate
                // `text` content parts).
                if self.audio_out {
                    if let Some(tts) = self.tts.as_mut() {
                        if let Some(permit) = tts.permit.take() {
                            permit.send(text.clone());
                        }
                    }
                    let index = self.ensure_audio_item(&mut events);
                    if let Item::Message { content, .. } = &mut self.output[index].item {
                        if let Some(Part::Audio { transcript, .. }) = content.get_mut(0) {
                            transcript.get_or_insert_with(String::new).push_str(&text);
                        }
                    }
                    events.push(self.event(
                        index,
                        if self.beta {
                            "response.audio_transcript.delta"
                        } else {
                            "response.output_audio_transcript.delta"
                        },
                        json!({"content_index": 0, "delta": text}),
                    ));
                } else {
                    let index = match self
                        .output
                        .iter()
                        .position(|o| o.tool_index.is_none() && !o.finished)
                    {
                        Some(i) => i,
                        None => {
                            events.extend(self.add(
                                Item::Message {
                                    role: Role::Assistant,
                                    content: vec![Part::text("")],
                                },
                                None,
                            ));
                            self.output.len() - 1
                        }
                    };
                    if let Item::Message { content, .. } = &mut self.output[index].item {
                        if let Part::Text { text: all } = &mut content[0] {
                            all.push_str(&text);
                        }
                    }
                    events.push(self.event(
                        index,
                        if self.beta {
                            "response.text.delta"
                        } else {
                            "response.output_text.delta"
                        },
                        json!({"content_index":0,"delta":text}),
                    ));
                }
            }
            TurnEvent::ToolCallStart {
                index,
                id: call_id,
                name,
            } => {
                // A later text segment belongs after this call, not in an earlier message.
                if !self.audio_out {
                    if let Some(i) = self
                        .output
                        .iter()
                        .rposition(|o| o.tool_index.is_none() && !o.finished)
                    {
                        events.extend(self.finish(i, true));
                    }
                }
                events.extend(self.add(
                    Item::ToolCall {
                        id: call_id,
                        name,
                        arguments: String::new(),
                    },
                    Some(index),
                ));
            }
            TurnEvent::ToolCallDelta { index, arguments } => {
                if let Some(i) = self.output.iter().position(|o| o.tool_index == Some(index)) {
                    if let Item::ToolCall { arguments: all, .. } = &mut self.output[i].item {
                        all.push_str(&arguments);
                    }
                    let Item::ToolCall { id: call_id, .. } = &self.output[i].item else {
                        unreachable!()
                    };
                    events.push(self.event(
                        i,
                        "response.function_call_arguments.delta",
                        json!({"call_id":call_id,"delta":arguments}),
                    ));
                }
            }
            // Upstreams flush ToolCallEnd even for length-truncated calls. Only
            // the terminal stop reason establishes whether the call is executable.
            TurnEvent::ToolCallEnd { index } => {
                if let Some(output) = self.output.iter_mut().find(|o| o.tool_index == Some(index)) {
                    output.tool_ended = true;
                }
            }
            TurnEvent::Usage { usage } => self.usage = usage,
            // Realtime has no reasoning/server-tool extension events.
            _ => {}
        }
        events
    }
    pub fn finish_turn(
        &mut self,
        stop: Option<StopReason>,
        error: Option<super::super::GatewayError>,
    ) -> Vec<Value> {
        let mut events = vec![];
        let completed = error.is_none()
            && !matches!(
                stop,
                Some(
                    StopReason::Cancelled
                        | StopReason::MaxTokens
                        | StopReason::Refusal
                        | StopReason::ContentFilter
                )
            );
        for i in 0..self.output.len() {
            let item_completed =
                completed && (self.output[i].tool_index.is_none() || self.output[i].tool_ended);
            events.extend(self.finish(i, item_completed));
        }
        let (status, details) = if let Some(e) = error {
            let code = e.code.as_deref().unwrap_or("backend_error");
            (
                "failed",
                json!({"type":"failed","error":{"type":e.openai_type(),"code":code,"message":e.message}}),
            )
        } else {
            match stop {
                Some(StopReason::Cancelled) => (
                    "cancelled",
                    json!({"type":"cancelled","reason":"client_cancelled"}),
                ),
                Some(StopReason::MaxTokens) => (
                    "incomplete",
                    json!({"type":"incomplete","reason":"max_output_tokens"}),
                ),
                Some(StopReason::Refusal | StopReason::ContentFilter) => (
                    "incomplete",
                    json!({"type":"incomplete","reason":"content_filter"}),
                ),
                _ => ("completed", Value::Null),
            }
        };
        events.push(json!({"type":"response.done","response":self.object(status,details)}));
        events
    }

    /// Finalize an active voice response whose elastic TTS sidecar was
    /// preempted for urgent primary KV reclamation (`reason: "evicted"`).
    pub fn finish_turn_evicted(&mut self) -> Vec<Value> {
        let mut events = vec![];
        for i in 0..self.output.len() {
            events.extend(self.finish(i, false));
        }
        let details = json!({"type":"cancelled","reason":"evicted"});
        events.push(json!({"type":"response.done","response":self.object("cancelled", details)}));
        events
    }
}
