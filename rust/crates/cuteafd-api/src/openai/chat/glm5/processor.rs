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
}

impl TextParser for GlmOutputParser {
    fn push(&mut self, text: &str) -> Vec<OutputChunk> { GlmOutputParser::push(self, text) }
    fn finish(&mut self) -> Vec<OutputChunk> { GlmOutputParser::finish(self) }
    fn stop(&self) -> Option<&GlmStop> { GlmOutputParser::stop(self) }
    fn tool_calls(&self) -> usize { GlmOutputParser::tool_calls(self) }
}

pub struct GlmStreamProcessor<G, P = GlmOutputParser> {
    generator: G,
    parser: P,
}

impl<G: ChunkGenerator, P: TextParser> GlmStreamProcessor<G, P> {
    pub fn new(generator: G, parser: P) -> Self {
        Self { generator, parser }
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
        let Self { mut generator, mut parser } = self;
        async_stream::stream! {
            futures::pin_mut!(inference);
            let mut started = false;
            let mut prompt_usage = PromptUsage::default();
            let mut completion_usage = CompletionUsage::default();
            let mut backend_finish = None;
            while let Some(chunk) = inference.next().await {
                let outputs = match chunk {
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
                        let Some(outputs) = parser.push_token(token_id) else {
                            yield Err(StreamError::MissingTokenizer);
                            return;
                        };
                        completion_usage.completion_tokens += 1;
                        outputs
                    }
                    InferenceChunk::Text { content, content_tokens } => {
                        completion_usage.completion_tokens += content_tokens;
                        parser.push(&content)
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
                    for out in generator.generate(output).await { yield Ok(out); }
                }
                if parser.stop().is_some() { break; }
            }
            if !started {
                for out in generator.generate(OutputChunk::Start { system_fingerprint: None, usage: prompt_usage }).await {
                    yield Ok(out);
                }
            }
            let outputs = if matches!(backend_finish, Some(InferenceFinishReason::Length)) {
                parser.finish_length()
            } else { parser.finish() };
            if let Some(detail) = parser.error() {
                yield Err(StreamError::Decode { detail });
                return;
            }
            for output in outputs {
                for out in generator.generate(output).await { yield Ok(out); }
            }
            let calls = parser.tool_calls() > 0;
            let (reason, stop_sequence) = match parser.stop() {
                Some(GlmStop::Sequence(sequence)) => (FinishReason::StopSequence, Some(sequence.clone())),
                Some(GlmStop::Marker(_)) => (if calls { FinishReason::ToolCalls } else { FinishReason::Stop }, None),
                None => (match backend_finish {
                    Some(InferenceFinishReason::Stop) if calls => FinishReason::ToolCalls,
                    Some(InferenceFinishReason::Stop) => FinishReason::Stop,
                    Some(InferenceFinishReason::Length) => FinishReason::Length,
                    Some(InferenceFinishReason::ContentFilter) => FinishReason::ContentFilter,
                    None => FinishReason::EndOfStream,
                }, None),
            };
            let finish = OutputChunk::Finish { reason, stop_sequence, usage: completion_usage };
            for out in generator.generate(finish).await { yield Ok(out); }
        }
    }
}
