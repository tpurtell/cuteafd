//! A prompt that does not fit the serving context, with its numbers.
use std::fmt;

/// `Display` is the text of the check that refused the prompt. Protocols with
/// their own wording (Anthropic Messages) build it from the numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptTooLong {
    /// Prompt tokens after media expansion.
    pub tokens: usize,
    /// The longest prompt the server accepts, as far as the check knows.
    pub maximum: usize,
    detail: String,
}

impl PromptTooLong {
    pub fn new(tokens: usize, maximum: usize, detail: impl Into<String>) -> Self {
        Self { tokens, maximum, detail: detail.into() }
    }
    /// Refuse `tokens` that do not fit in a context of `context` rows.
    pub fn check(tokens: usize, context: usize, detail: &str) -> Result<(), Self> {
        if tokens <= context { Ok(()) } else { Err(Self::new(tokens, context.saturating_sub(1), detail)) }
    }
    /// A sequence may hold only `rows` rows, and a prompt leaves room for one output token.
    pub fn within(self, rows: usize) -> Self { Self { maximum: self.maximum.min(rows.saturating_sub(1)), ..self } }
    /// The same limit, reported with the text of an enclosing error.
    pub fn with_detail(self, detail: impl Into<String>) -> Self { Self { detail: detail.into(), ..self } }
}

impl fmt::Display for PromptTooLong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(&self.detail) }
}
impl std::error::Error for PromptTooLong {}
