//! A prompt that does not fit the serving context, with its numbers.
use std::fmt;

/// `Display` is the text of the check that refused the prompt. Protocols with
/// their own wording (Anthropic Messages) build it from the numbers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptTooLong {
    /// Prompt tokens after media expansion. A check that stops early reports
    /// the tokens it had counted by then, which already exceed `maximum`.
    pub tokens: usize,
    /// The longest prompt the check would have let through; below `tokens`.
    pub maximum: usize,
    detail: String,
}

impl PromptTooLong {
    pub fn new(tokens: usize, maximum: usize, detail: impl Into<String>) -> Self {
        Self { tokens, maximum: maximum.min(tokens.saturating_sub(1)), detail: detail.into() }
    }
    /// The same limit, reported with the text of an enclosing error.
    pub fn with_detail(self, detail: impl Into<String>) -> Self { Self { detail: detail.into(), ..self } }
}

impl fmt::Display for PromptTooLong {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(&self.detail) }
}
impl std::error::Error for PromptTooLong {}
