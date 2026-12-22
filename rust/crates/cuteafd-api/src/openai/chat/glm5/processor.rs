//! Backend inference chunks -> protocol chunks through a family's text parser
//! (GLM, Qwen).
//!
//! Mirrors `deepseek_recipe::stream::StreamProcessor`: the same start, usage
//! and finish contract, driving the same protocol `ChunkGenerator`, so the
//! OpenAI response path (SSE, JSON aggregation, validation) is shared.
use deepseek_recipe::stream::{
    ChunkGenerator, CompletionUsage, FinishReason, InferenceChunk, InferenceFinishReason, OutputChunk,
    PromptUsage, StreamError,
};
use futures::{Stream, StreamExt};

use super::parser::{GlmOutputParser, GlmStop};
use crate::openai::chat::stream_args::held_prefix;

/// An incremental generated-text parser the stream processor drives.
pub trait TextParser: Send {
    fn push(&mut self, text: &str) -> Vec<OutputChunk>;
    fn push_token(&mut self, _token_id: u32) -> Option<Vec<OutputChunk>> { None }
    fn finish(&mut self) -> Vec<OutputChunk>;
    fn finish_length(&mut self) -> Vec<OutputChunk> { self.finish() }
    fn stop(&self) -> Option<&GlmStop>;
    fn tool_calls(&self) -> usize;
    /// A native parser may reject malformed or truncated protocol output.
    fn error(&self) -> Option<String> { None }
    /// Update whether model stop/EOS markers are currently suppressed for the
    /// next token/chunk (`ignore_eos = true` or `generated < min_tokens`).
    fn set_stop_suppressed(&mut self, _suppressed: bool) {}
}

impl TextParser for GlmOutputParser {
    fn push(&mut self, text: &str) -> Vec<OutputChunk> { GlmOutputParser::push(self, text) }
    fn finish(&mut self) -> Vec<OutputChunk> { GlmOutputParser::finish(self) }
    fn stop(&self) -> Option<&GlmStop> { GlmOutputParser::stop(self) }
    fn tool_calls(&self) -> usize { GlmOutputParser::tool_calls(self) }
    fn set_stop_suppressed(&mut self, suppressed: bool) { GlmOutputParser::set_stop_suppressed(self, suppressed) }
}

/// Incremental client stop-sequence matcher applied to visible `OutputChunk::Raw`
/// text once `min_tokens` has been satisfied.
///
/// Active only when `min_tokens > 0` and non-empty client `stop` strings were
/// requested (for `min_tokens == 0`, each family parser matches `stop_sequences`
/// directly as before, preserving every dialect's existing tie-breaking rules).
struct ClientStopFilter {
    stops: Vec<String>,
    pending: String,
    matched: Option<String>,
}

impl ClientStopFilter {
    fn new(mut stops: Vec<String>) -> Self {
        stops.retain(|s| !s.is_empty());
        Self { stops, pending: String::new(), matched: None }
    }

    fn enabled(&self) -> bool {
        !self.stops.is_empty()
    }

    fn matched(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// Feed visible text while client stop matching is active (`generated >= min_tokens`).
    /// Returns `(visible_prefix_to_emit, matched_stop_now)`.
    fn push(&mut self, text: &str) -> (String, bool) {
        if self.matched.is_some() || text.is_empty() {
            return (String::new(), self.matched.is_some());
        }
        self.pending.push_str(text);
        if let Some((at, stop)) = self
            .stops
            .iter()
            .filter_map(|s| self.pending.find(s.as_str()).map(|at| (at, s)))
            .min_by(|a, b| a.0.cmp(&b.0).then(b.1.len().cmp(&a.1.len())))
        {
            let before: String = self.pending.drain(..at).collect();
            self.matched = Some(stop.clone());
            self.pending.clear();
            return (before, true);
        }
        let hold = self
            .stops
            .iter()
            .map(|s| held_prefix(&self.pending, s.as_str()))
            .max()
            .unwrap_or(0);
        let emit = self.pending.len() - hold;
        let out = if emit > 0 { self.pending.drain(..emit).collect() } else { String::new() };
        (out, false)
    }

    /// Flush any held non-matching prefix (before a non-visible chunk or at EOF).
    fn flush_pending(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

pub struct GlmStreamProcessor<G, P = GlmOutputParser> {
    generator: G,
    parser: P,
    stop_policy: cuteafd_core::StopPolicy,
    client_stops: Vec<String>,
}

impl<G: ChunkGenerator, P: TextParser> GlmStreamProcessor<G, P> {
    pub fn new(generator: G, parser: P) -> Self {
        Self {
            generator,
            parser,
            stop_policy: cuteafd_core::StopPolicy::default(),
            client_stops: Vec::new(),
        }
    }

    /// Attach request-level stop suppression (`ignore_eos` / `min_tokens`) and,
    /// when `min_tokens > 0`, the client `stop` sequences deferred until
    /// `min_tokens` tokens have been generated.
    pub fn with_stop_policy(
        mut self,
        stop_policy: cuteafd_core::StopPolicy,
        client_stops: Vec<String>,
    ) -> Self {
        self.stop_policy = stop_policy;
        self.client_stops = client_stops;
        self
    }

    /// Consume inference chunks until a finish chunk, a turn marker or client
    /// stop sequence in the text, or EOF. Completion usage sums the
    /// `content_tokens` of every processed text chunk. A stop by marker or
    /// backend `Stop` after a parsed tool call finishes with `tool_calls`; a
    /// call returned as content does not count.
    /// Token-aware parsers receive original token IDs; text parsers reject token-only events.
    pub fn process(
        self,
        inference: impl Stream<Item = InferenceChunk> + Send,
    ) -> impl Stream<Item = Result<G::Chunk, StreamError>> + Send
    where
        G::Chunk: Send,
    {
        let Self { mut generator, mut parser, stop_policy, client_stops } = self;
        let mut stop_filter = ClientStopFilter::new(client_stops);
        async_stream::stream! {
            futures::pin_mut!(inference);
            let mut started = false;
            let mut prompt_usage = PromptUsage::default();
            let mut completion_usage = CompletionUsage::default();
            let mut backend_finish = None;
            while let Some(chunk) = inference.next().await {
                let (outputs, stops_active) = match chunk {
                    InferenceChunk::Ready { system_fingerprint, prompt_usage: usage } => {
                        prompt_usage = usage;
                        if !started {
                            started = true;
                            for out in generator.generate(OutputChunk::Start { system_fingerprint, usage }).await {
                                yield Ok(out);
                            }
                        }
                        continue;
                    }
                    InferenceChunk::Finish { finish_reason } => {
                        backend_finish = Some(finish_reason);
                        break;
                    }
                    InferenceChunk::Token { token_id } => {
                        let generated_before = completion_usage.completion_tokens;
                        parser.set_stop_suppressed(stop_policy.eos_stop_suppressed(generated_before));
                        let Some(outputs) = parser.push_token(token_id) else {
                            yield Err(StreamError::MissingTokenizer);
                            return;
                        };
                        completion_usage.completion_tokens += 1;
                        let stops_active = stop_policy.min_tokens == 0
                            || generated_before >= stop_policy.min_tokens;
                        (outputs, stops_active)
                    }
                    InferenceChunk::Text { content, content_tokens } => {
                        let total_after = completion_usage.completion_tokens + content_tokens;
                        let suppressed = stop_policy.ignore_eos
                            || (stop_policy.min_tokens > 0 && total_after <= stop_policy.min_tokens);
                        let stops_active = stop_policy.min_tokens == 0
                            || total_after > stop_policy.min_tokens;
                        parser.set_stop_suppressed(suppressed);
                        completion_usage.completion_tokens = total_after;
                        (parser.push(&content), stops_active)
                    }
                };
                if let Some(detail) = parser.error() {
                    yield Err(StreamError::Decode { detail });
                    return;
                }
                if !started {
                    started = true;
                    for out in generator.generate(OutputChunk::Start { system_fingerprint: None, usage: prompt_usage }).await {
                        yield Ok(out);
                    }
                }
                for output in outputs {
                    if stop_filter.enabled() {
                        match output {
                            OutputChunk::Raw { content } if stops_active => {
                                let (emit, hit) = stop_filter.push(&content);
                                if !emit.is_empty() {
                                    for out in generator.generate(OutputChunk::Raw { content: emit }).await {
                                        yield Ok(out);
                                    }
                                }
                                if hit {
                                    break;
                                }
                            }
                            OutputChunk::Raw { content } => {
                                for out in generator.generate(OutputChunk::Raw { content }).await {
                                    yield Ok(out);
                                }
                            }
                            other => {
                                let flushed = stop_filter.flush_pending();
                                if !flushed.is_empty() {
                                    for out in generator.generate(OutputChunk::Raw { content: flushed }).await {
                                        yield Ok(out);
                                    }
                                }
                                for out in generator.generate(other).await {
                                    yield Ok(out);
                                }
                            }
                        }
                    } else {
                        for out in generator.generate(output).await { yield Ok(out); }
                    }
                }
                if stop_filter.matched().is_some() || parser.stop().is_some() { break; }
            }
            if !started {
                for out in generator.generate(OutputChunk::Start { system_fingerprint: None, usage: prompt_usage }).await {
                    yield Ok(out);
                }
            }
            if stop_filter.matched().is_none() {
                let suppressed_at_finish = stop_policy.ignore_eos
                    || (stop_policy.min_tokens > 0 && completion_usage.completion_tokens <= stop_policy.min_tokens);
                parser.set_stop_suppressed(suppressed_at_finish);
                let outputs = if matches!(backend_finish, Some(InferenceFinishReason::Length)) {
                    parser.finish_length()
                } else { parser.finish() };
                if let Some(detail) = parser.error() {
                    yield Err(StreamError::Decode { detail });
                    return;
                }
                let stops_active = stop_policy.min_tokens == 0
                    || completion_usage.completion_tokens > stop_policy.min_tokens;
                for output in outputs {
                    if stop_filter.enabled() {
                        match output {
                            OutputChunk::Raw { content } if stops_active => {
                                let (emit, hit) = stop_filter.push(&content);
                                if !emit.is_empty() {
                                    for out in generator.generate(OutputChunk::Raw { content: emit }).await {
                                        yield Ok(out);
                                    }
                                }
                                if hit {
                                    break;
                                }
                            }
                            OutputChunk::Raw { content } => {
                                for out in generator.generate(OutputChunk::Raw { content }).await {
                                    yield Ok(out);
                                }
                            }
                            other => {
                                let flushed = stop_filter.flush_pending();
                                if !flushed.is_empty() {
                                    for out in generator.generate(OutputChunk::Raw { content: flushed }).await {
                                        yield Ok(out);
                                    }
                                }
                                for out in generator.generate(other).await {
                                    yield Ok(out);
                                }
                            }
                        }
                    } else {
                        for out in generator.generate(output).await { yield Ok(out); }
                    }
                }
                if stop_filter.enabled() && stop_filter.matched().is_none() {
                    let tail = stop_filter.flush_pending();
                    if !tail.is_empty() {
                        for out in generator.generate(OutputChunk::Raw { content: tail }).await {
                            yield Ok(out);
                        }
                    }
                }
            }
            let calls = parser.tool_calls() > 0;
            let (reason, stop_sequence) = if let Some(sequence) = stop_filter.matched() {
                (FinishReason::StopSequence, Some(sequence.to_owned()))
            } else {
                match parser.stop() {
                    Some(GlmStop::Sequence(sequence)) => (FinishReason::StopSequence, Some(sequence.clone())),
                    Some(GlmStop::Marker(_)) => (if calls { FinishReason::ToolCalls } else { FinishReason::Stop }, None),
                    None => (match backend_finish {
                        Some(InferenceFinishReason::Stop) if calls => FinishReason::ToolCalls,
                        Some(InferenceFinishReason::Stop) => FinishReason::Stop,
                        Some(InferenceFinishReason::Length) => FinishReason::Length,
                        Some(InferenceFinishReason::ContentFilter) => FinishReason::ContentFilter,
                        None => FinishReason::EndOfStream,
                    }, None),
                }
            };
            let finish = OutputChunk::Finish { reason, stop_sequence, usage: completion_usage };
            for out in generator.generate(finish).await { yield Ok(out); }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai::chat::glm5::parser::GlmParserOptions;

    struct Echo;
    impl ChunkGenerator for Echo {
        type Chunk = OutputChunk;
        async fn generate(&mut self, chunk: OutputChunk) -> Vec<OutputChunk> { vec![chunk] }
    }

    async fn run_stream(
        policy: cuteafd_core::StopPolicy,
        stops: Vec<String>,
        tokens: &[&str],
        backend_finish: InferenceFinishReason,
    ) -> (String, FinishReason, Option<String>, usize) {
        let parser_stops = if policy.min_tokens > 0 { Vec::new() } else { stops.clone() };
        let processor_stops = if policy.min_tokens > 0 { stops } else { Vec::new() };
        let parser = GlmOutputParser::new(GlmParserOptions {
            thinking: false,
            tools: None,
            stop_sequences: parser_stops,
            id: "test".into(),
        })
        .with_stop_policy(policy);
        let mut chunks = vec![InferenceChunk::Ready {
            system_fingerprint: None,
            prompt_usage: PromptUsage::default(),
        }];
        for &tok in tokens {
            chunks.push(InferenceChunk::Text { content: tok.to_owned(), content_tokens: 1 });
        }
        chunks.push(InferenceChunk::Finish { finish_reason: backend_finish });
        let out: Vec<OutputChunk> = GlmStreamProcessor::new(Echo, parser)
            .with_stop_policy(policy, processor_stops)
            .process(futures::stream::iter(chunks))
            .map(|r| r.expect("no stream error"))
            .collect()
            .await;
        let mut text = String::new();
        let mut finish = None;
        for chunk in out {
            match chunk {
                OutputChunk::Raw { content } => text.push_str(&content),
                OutputChunk::Finish { reason, stop_sequence, usage } => {
                    finish = Some((reason, stop_sequence, usage.completion_tokens));
                }
                _ => {}
            }
        }
        let (reason, stop_seq, count) = finish.expect("finish chunk");
        (text, reason, stop_seq, count)
    }

    #[tokio::test]
    async fn client_stop_strings_are_suppressed_below_min_tokens_and_active_at_or_above() {
        // min_tokens=3: stop string "STOP" on tokens 0, 1, 2 (indices < 3) is emitted as text
        // and does NOT terminate; "STOP" on token 4 (index >= 3) terminates cleanly.
        let policy = cuteafd_core::StopPolicy { ignore_eos: false, min_tokens: 3 };
        let (text, reason, stop_seq, count) = run_stream(
            policy,
            vec!["STOP".into()],
            &["a ", "STOP", " b ", "ok ", "ST", "OP", " tail"],
            InferenceFinishReason::Stop,
        )
        .await;
        assert_eq!(text, "a STOP b ok ");
        assert_eq!(reason, FinishReason::StopSequence);
        assert_eq!(stop_seq.as_deref(), Some("STOP"));
        assert_eq!(count, 6);

        // min_tokens=3 == max_tokens=3: "STOP" on token 2 (index 2 < 3) does NOT turn Length
        // into StopSequence.
        let (text, reason, stop_seq, count) = run_stream(
            policy,
            vec!["STOP".into()],
            &["x ", "y ", "STOP"],
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(text, "x y STOP");
        assert_eq!(reason, FinishReason::Length);
        assert_eq!(stop_seq, None);
        assert_eq!(count, 3);

        // ignore_eos=true + min_tokens=2: EOS marker <|endoftext|> is suppressed everywhere,
        // client stop "STOP" is suppressed on tokens 0..2, and terminates at index >= 2!
        let both = cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 2 };
        let (text, reason, stop_seq, count) = run_stream(
            both,
            vec!["STOP".into()],
            &["STOP", "<|endoftext|>", " after ", "<|endoftext|>", "STOP", " ignored"],
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(text, "STOP after ");
        assert_eq!(reason, FinishReason::StopSequence);
        assert_eq!(stop_seq.as_deref(), Some("STOP"));
        assert_eq!(count, 5);

        // ignore_eos=true + min_tokens=0: explicit client stop still terminates immediately
        // (GlmOutputParser trims trailing held whitespace at halt).
        let ignore_only = cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 0 };
        let (text, reason, stop_seq, count) = run_stream(
            ignore_only,
            vec!["STOP".into()],
            &["hi ", "STOP", " more"],
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(text, "hi");
        assert_eq!(reason, FinishReason::StopSequence);
        assert_eq!(stop_seq.as_deref(), Some("STOP"));
        assert_eq!(count, 2);
    }
}
