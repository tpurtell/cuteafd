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
    /// True only after an unsuppressed EOS ID whose scheduler sends Finish
    /// immediately after the token. A stop parsed from text has no such guarantee.
    fn expects_eos_finish(&self) -> bool { false }
    fn tool_calls(&self) -> usize;
    /// A native parser may reject malformed or truncated protocol output.
    fn error(&self) -> Option<String> { None }
    /// Update whether model stop/EOS markers are currently suppressed for the
    /// next token/chunk (`ignore_eos = true` or `generated < min_tokens`).
    fn set_stop_suppressed(&mut self, _suppressed: bool) {}
    /// Notify the parser that a model stop/EOS token (or finished grammar) was
    /// suppressed earlier in the stream. Returns any pre-EOS buffered chunks
    /// that must flush before post-stop continuation text is parsed; after this
    /// point, parsers ignore subsequent tool-call markers so unconstrained
    /// post-EOS output cannot violate `CompletionValidator`.
    fn on_suppressed_stop(&mut self) -> Vec<OutputChunk> { Vec::new() }
}

impl TextParser for GlmOutputParser {
    fn push(&mut self, text: &str) -> Vec<OutputChunk> { GlmOutputParser::push(self, text) }
    fn finish(&mut self) -> Vec<OutputChunk> { GlmOutputParser::finish(self) }
    fn stop(&self) -> Option<&GlmStop> { GlmOutputParser::stop(self) }
    fn tool_calls(&self) -> usize { GlmOutputParser::tool_calls(self) }
    fn set_stop_suppressed(&mut self, suppressed: bool) { GlmOutputParser::set_stop_suppressed(self, suppressed) }
    fn on_suppressed_stop(&mut self) -> Vec<OutputChunk> { GlmOutputParser::on_suppressed_stop(self) }
}

/// Incremental client stop-sequence matcher applied to visible `OutputChunk::Raw`
/// text once `min_tokens` has been satisfied.
///
/// Active only when `min_tokens > 0` and non-empty client `stop` strings were
/// requested (for `min_tokens == 0`, each family parser matches `stop_sequences`
/// directly as before, preserving every dialect's existing tie-breaking rules).
///
/// While below `min_tokens`, visible text streams immediately without holding
/// bytes back, while retaining up to `max(stop.len()) - 1` trailing bytes in
/// `context` so a stop string that straddles the `min_tokens` boundary matches
/// as soon as its suffix arrives at or after `min_tokens` without ever
/// double-emitting pre-boundary bytes or spuriously matching a stop string that
/// completed entirely before `min_tokens`.
struct ClientStopFilter {
    stops: Vec<String>,
    max_context: usize,
    context: String,
    pending: String,
    matched: Option<String>,
}

impl ClientStopFilter {
    fn new(mut stops: Vec<String>) -> Self {
        stops.retain(|s| !s.is_empty());
        let max_context = stops
            .iter()
            .map(String::len)
            .max()
            .unwrap_or(0)
            .saturating_sub(1);
        Self {
            stops,
            max_context,
            context: String::new(),
            pending: String::new(),
            matched: None,
        }
    }

    fn enabled(&self) -> bool {
        !self.stops.is_empty()
    }

    fn matched(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    /// Observe visible text that was already emitted while `stops_active == false`
    /// (`generated < min_tokens`), keeping at most `max_context` trailing UTF-8
    /// bytes as straddle-match context.
    fn observe_inactive(&mut self, text: &str) {
        if self.matched.is_some() || self.max_context == 0 || text.is_empty() {
            return;
        }
        self.context.push_str(text);
        if self.context.len() > self.max_context {
            let mut drop = self.context.len() - self.max_context;
            while drop < self.context.len() && !self.context.is_char_boundary(drop) {
                drop += 1;
            }
            self.context.drain(..drop);
        }
    }

    /// Feed visible text while client stop matching is active (`generated >= min_tokens`).
    /// Returns `(visible_prefix_to_emit, matched_stop_now)`.
    fn push(&mut self, text: &str) -> (String, bool) {
        if self.matched.is_some() || text.is_empty() {
            return (String::new(), self.matched.is_some());
        }
        let ctx_len = self.context.len();
        let mut combined = String::with_capacity(ctx_len + self.pending.len() + text.len());
        combined.push_str(&self.context);
        combined.push_str(&self.pending);
        combined.push_str(text);
        // Only matches that end strictly after `ctx_len` cross into (or occur
        // within) the active window; a stop string that completed entirely
        // before `min_tokens` has `at + s.len() <= ctx_len` and is ignored.
        if let Some((at, stop)) = self
            .stops
            .iter()
            .filter_map(|s| {
                combined
                    .match_indices(s.as_str())
                    .find(|&(at, _)| at + s.len() > ctx_len)
                    .map(|(at, _)| (at, s))
            })
            .min_by(|a, b| a.0.cmp(&b.0).then(b.1.len().cmp(&a.1.len())))
        {
            let before = if at > ctx_len {
                combined[ctx_len..at].to_owned()
            } else {
                String::new()
            };
            self.matched = Some(stop.clone());
            self.context.clear();
            self.pending.clear();
            return (before, true);
        }
        let hold = self
            .stops
            .iter()
            .map(|s| held_prefix(&combined, s.as_str()))
            .max()
            .unwrap_or(0);
        let keep_start = combined.len() - hold;
        if keep_start <= ctx_len {
            self.context = combined[keep_start..ctx_len].to_owned();
            self.pending = combined[ctx_len..].to_owned();
            (String::new(), false)
        } else {
            let out = combined[ctx_len..keep_start].to_owned();
            self.context.clear();
            self.pending = combined[keep_start..].to_owned();
            (out, false)
        }
    }

    /// Flush any held non-matching prefix (before a non-visible chunk or at EOF).
    /// Already-emitted pre-`min_tokens` `context` is cleared, never re-emitted.
    fn flush_pending(&mut self) -> String {
        self.context.clear();
        std::mem::take(&mut self.pending)
    }
}

pub struct GlmStreamProcessor<G, P = GlmOutputParser> {
    generator: G,
    parser: P,
    stop_policy: cuteafd_core::StopPolicy,
    client_stops: Vec<String>,
    finish_detail: crate::openai::FinishDetail,
}

impl<G: ChunkGenerator, P: TextParser> GlmStreamProcessor<G, P> {
    pub fn new(generator: G, parser: P) -> Self {
        Self {
            generator,
            parser,
            stop_policy: cuteafd_core::StopPolicy::default(),
            client_stops: Vec::new(),
            finish_detail: crate::openai::FinishDetail::default(),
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

    /// Attach the shared request `FinishDetail` handle so scheduler-side
    /// suppressed stop/EOS tokens notify text parsers in token-index order.
    pub fn with_finish_detail(mut self, finish_detail: crate::openai::FinishDetail) -> Self {
        self.finish_detail = finish_detail;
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
        let Self { mut generator, mut parser, stop_policy, client_stops, finish_detail } = self;
        let mut stop_filter = ClientStopFilter::new(client_stops);
        async_stream::stream! {
            futures::pin_mut!(inference);
            let mut started = false;
            let mut prompt_usage = PromptUsage::default();
            let mut completion_usage = CompletionUsage::default();
            let mut backend_finish = None;
            let mut notified_suppressed_stop = false;
            while let Some(chunk) = inference.next().await {
                let token_event = matches!(chunk, InferenceChunk::Token { .. });
                let (pre_outputs, pre_stops_active, outputs, stops_active) = match chunk {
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
                        let mut pre_outputs = Vec::new();
                        if !notified_suppressed_stop
                            && finish_detail.first_suppressed_stop().is_some_and(|at| generated_before > at)
                        {
                            notified_suppressed_stop = true;
                            pre_outputs = parser.on_suppressed_stop();
                        }
                        let Some(mut outputs) = parser.push_token(token_id) else {
                            yield Err(StreamError::MissingTokenizer);
                            return;
                        };
                        completion_usage.completion_tokens += 1;
                        if !notified_suppressed_stop
                            && finish_detail.first_suppressed_stop().is_some_and(|at| completion_usage.completion_tokens > at)
                        {
                            notified_suppressed_stop = true;
                            outputs.extend(parser.on_suppressed_stop());
                        }
                        let stops_active = stop_policy.min_tokens == 0
                            || generated_before >= stop_policy.min_tokens;
                        (pre_outputs, stops_active, outputs, stops_active)
                    }
                    InferenceChunk::Text { content, content_tokens } => {
                        let before_tokens = completion_usage.completion_tokens;
                        let total_after = before_tokens + content_tokens;
                        let suppressed = stop_policy.ignore_eos
                            || (stop_policy.min_tokens > 0 && total_after <= stop_policy.min_tokens);
                        let pre_stops_active = stop_policy.min_tokens == 0
                            || before_tokens > stop_policy.min_tokens;
                        let stops_active = stop_policy.min_tokens == 0
                            || total_after > stop_policy.min_tokens;
                        parser.set_stop_suppressed(suppressed);
                        let mut pre_outputs = Vec::new();
                        if !notified_suppressed_stop
                            && finish_detail.first_suppressed_stop().is_some_and(|at| total_after > at)
                        {
                            notified_suppressed_stop = true;
                            pre_outputs = parser.on_suppressed_stop();
                        }
                        completion_usage.completion_tokens = total_after;
                        (pre_outputs, pre_stops_active, parser.push(&content), stops_active)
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
                for (batch, active) in [(pre_outputs, pre_stops_active), (outputs, stops_active)] {
                    for output in batch {
                        if stop_filter.enabled() {
                            match output {
                                OutputChunk::Raw { content } if active => {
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
                                    stop_filter.observe_inactive(&content);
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
                    if stop_filter.matched().is_some() { break; }
                }
                // A client stop or decoded text marker can occur mid-generation,
                // even mid-chunk. Close immediately: waiting could stall the client
                // or let the engine cache unseen output past the requested stop.
                // Text schedulers suppress the EOS ID and flush through Finish.
                if stop_filter.matched().is_some() { break; }
                if parser.stop().is_some() {
                    // An explicit token EOS is different. Keep the receiver alive for
                    // its paired Finish so the scheduler can commit the final row.
                    if token_event && parser.expects_eos_finish() {
                        let Some(InferenceChunk::Finish { finish_reason }) = inference.next().await else {
                            yield Err(StreamError::Decode { detail: "expected native finish after EOS token".into() });
                            return;
                        };
                        backend_finish = Some(finish_reason);
                    }
                    break;
                }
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
                let mut outputs = Vec::new();
                if !notified_suppressed_stop
                    && finish_detail.first_suppressed_stop().is_some_and(|at| completion_usage.completion_tokens > at)
                {
                    outputs.extend(parser.on_suppressed_stop());
                }
                outputs.extend(if matches!(backend_finish, Some(InferenceFinishReason::Length)) {
                    parser.finish_length()
                } else { parser.finish() });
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
                                stop_filter.observe_inactive(&content);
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
                    Some(GlmStop::Marker(_)) if !parser.expects_eos_finish() =>
                        (if calls { FinishReason::ToolCalls } else { FinishReason::Stop }, None),
                    Some(GlmStop::Marker(_)) | None => (match backend_finish {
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
    async fn text_markers_and_client_stops_do_not_request_another_chunk() {
        for (min_tokens, marker, expected) in [
            (0, "<|endoftext|>", FinishReason::Stop),
            (0, "STOP", FinishReason::StopSequence),
            (1, "STOP", FinishReason::StopSequence),
        ] {
            let policy = cuteafd_core::StopPolicy { ignore_eos: false, min_tokens };
            let parser = GlmOutputParser::new(GlmParserOptions {
                thinking: false, tools: None, id: "test".into(),
                stop_sequences: if min_tokens == 0 { vec!["STOP".into()] } else { Vec::new() },
            }).with_stop_policy(policy);
            let stops = if min_tokens > 0 { vec!["STOP".into()] } else { Vec::new() };
            let input = futures::stream::iter([
                InferenceChunk::Text { content: "hello".into(), content_tokens: 1 },
                InferenceChunk::Text { content: format!("{marker}unseen"), content_tokens: 1 },
            ]).chain(futures::stream::poll_fn(|_| panic!("polled past a parser stop")));
            let mut out = Box::pin(GlmStreamProcessor::new(Echo, parser)
                .with_stop_policy(policy, stops).process(input));
            let mut visible = String::new();
            let mut finishes = Vec::new();
            while let Some(chunk) = out.next().await {
                match chunk.unwrap() {
                    OutputChunk::Raw { content } => visible.push_str(&content),
                    OutputChunk::Finish { reason, .. } => finishes.push(reason),
                    _ => {}
                }
            }
            assert_eq!(visible, "hello");
            assert_eq!(finishes, [expected]);
        }
    }

    #[tokio::test]
    async fn token_client_stop_does_not_request_another_chunk() {
        use crate::openai::chat::qwen4_moe::{fixtures, output::OutputParser};
        let parser = OutputParser::new(&fixtures::encoding(), false, vec!["STOP".into()]);
        let input = futures::stream::iter(b"STOP".map(|id| InferenceChunk::Token { token_id: id.into() }))
            .chain(futures::stream::poll_fn(|_| panic!("polled past client stop")));
        let mut out = Box::pin(GlmStreamProcessor::new(Echo, parser).process(input));
        let mut finishes = Vec::new();
        while let Some(chunk) = out.next().await {
            if let OutputChunk::Finish { reason, .. } = chunk.unwrap() { finishes.push(reason); }
        }
        assert_eq!(finishes, [FinishReason::StopSequence]);
    }

    #[tokio::test]
    async fn token_eos_preserves_the_native_finish_reason() {
        use crate::openai::chat::qwen4_moe::{fixtures, output::OutputParser};
        for (finish_reason, expected) in [
            (InferenceFinishReason::Length, FinishReason::Length),
            (InferenceFinishReason::ContentFilter, FinishReason::ContentFilter),
        ] {
            let parser = OutputParser::new(&fixtures::encoding(), false, Vec::new());
            let input = futures::stream::iter([
                InferenceChunk::Token { token_id: 248046 },
                InferenceChunk::Finish { finish_reason },
            ]).chain(futures::stream::poll_fn(|_| panic!("polled past native finish")));
            let mut out = Box::pin(GlmStreamProcessor::new(Echo, parser).process(input));
            let mut finishes = Vec::new();
            while let Some(chunk) = out.next().await {
                if let OutputChunk::Finish { reason, .. } = chunk.unwrap() { finishes.push(reason); }
            }
            assert_eq!(finishes, [expected]);
        }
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

    #[tokio::test]
    async fn client_stop_straddling_min_tokens_boundary_matches_without_double_emit_or_false_positives() {
        // 1. Exact straddle from review #4116: min_tokens=3, stop="STOP", pieces a, b, ST, OP.
        //    "ST" is emitted while below min_tokens, retained as context, and "OP" at index 3
        //    triggers StopSequence immediately without double-emitting "ST".
        let policy = cuteafd_core::StopPolicy { ignore_eos: false, min_tokens: 3 };
        let (text, reason, stop_seq, count) = run_stream(
            policy,
            vec!["STOP".into()],
            &["a", "b", "ST", "OP", "tail"],
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(text, "abST");
        assert_eq!(reason, FinishReason::StopSequence);
        assert_eq!(stop_seq.as_deref(), Some("STOP"));
        assert_eq!(count, 4);

        // 2. Multi-token straddle: "ST" before min_tokens, then "O", then "P" after min_tokens.
        let (text, reason, stop_seq, count) = run_stream(
            policy,
            vec!["STOP".into()],
            &["a", "b", "ST", "O", "P", "tail"],
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(text, "abST");
        assert_eq!(reason, FinishReason::StopSequence);
        assert_eq!(stop_seq.as_deref(), Some("STOP"));
        assert_eq!(count, 5);

        // 3. Non-straddling stop completed entirely before min_tokens must NOT spuriously match.
        let (text, reason, stop_seq, count) = run_stream(
            policy,
            vec!["STOP".into()],
            &["STOP", "a", "b", "c"],
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(text, "STOPabc");
        assert_eq!(reason, FinishReason::Length);
        assert_eq!(stop_seq, None);
        assert_eq!(count, 4);

        // 4. Multiple stop lengths: shorter stop "AB" completed inside max_context of "ABCDEF"
        //    before min_tokens=2 must NOT match on "Y", while a subsequent "AB" MUST match.
        let policy2 = cuteafd_core::StopPolicy { ignore_eos: false, min_tokens: 2 };
        let (text, reason, stop_seq, count) = run_stream(
            policy2,
            vec!["ABCDEF".into(), "AB".into()],
            &["AB", "X", "Y"],
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(text, "ABXY");
        assert_eq!(reason, FinishReason::Length);
        assert_eq!(stop_seq, None);
        assert_eq!(count, 3);

        let (text, reason, stop_seq, count) = run_stream(
            policy2,
            vec!["ABCDEF".into(), "AB".into()],
            &["AB", "X", "AB", "Z"],
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(text, "ABX");
        assert_eq!(reason, FinishReason::StopSequence);
        assert_eq!(stop_seq.as_deref(), Some("AB"));
        assert_eq!(count, 3);

        // 5. Straddling false-alarm prefix ("ST" then "AR", and "ST" then "O" then "R"):
        //    must never double-emit "ST" and must preserve all bytes.
        let (text, reason, stop_seq, count) = run_stream(
            policy,
            vec!["STOP".into()],
            &["a", "b", "ST", "AR"],
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(text, "abSTAR");
        assert_eq!(reason, FinishReason::Length);
        assert_eq!(stop_seq, None);
        assert_eq!(count, 4);

        let (text, reason, stop_seq, count) = run_stream(
            policy,
            vec!["STOP".into()],
            &["a", "b", "ST", "O", "R"],
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(text, "abSTOR");
        assert_eq!(reason, FinishReason::Length);
        assert_eq!(stop_seq, None);
        assert_eq!(count, 5);

        // 6. Multi-byte UTF-8 boundary safety when trimming trailing context and straddling.
        let (text, reason, stop_seq, count) = run_stream(
            policy2,
            vec!["😀!".into()],
            &["あいう", "😀", "!", "tail"],
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(text, "あいう😀");
        assert_eq!(reason, FinishReason::StopSequence);
        assert_eq!(stop_seq.as_deref(), Some("😀!"));
        assert_eq!(count, 3);

        let (text, reason, stop_seq, count) = run_stream(
            policy,
            vec!["日本語".into()],
            &["あいうえお", "かきくけこ", "日本", "語", "尾"],
            InferenceFinishReason::Length,
        )
        .await;
        assert_eq!(text, "あいうえおかきくけこ日本");
        assert_eq!(reason, FinishReason::StopSequence);
        assert_eq!(stop_seq.as_deref(), Some("日本語"));
        assert_eq!(count, 4);
    }
}
