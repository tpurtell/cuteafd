use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};

static TOKENIZER_CACHE: OnceLock<RwLock<HashMap<PathBuf, Arc<LoadedTokenizer>>>> = OnceLock::new();

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerEncodingSummary {
    pub tokenizer_path: String,
    pub text: String,
    pub add_special_tokens: bool,
    pub token_count: usize,
    pub first_token_id: Option<u32>,
    pub last_token_id: Option<u32>,
    pub token_ids: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerDecodeSummary {
    pub tokenizer_path: String,
    pub token_ids: Vec<u32>,
    pub skip_special_tokens: bool,
    pub text: String,
}

pub struct LoadedTokenizer {
    tokenizer_path: String,
    tokenizer: tokenizers::Tokenizer,
    tekken: Option<tekken::Settings>,
    /// Long texts by pieces between added tokens; `None` when this tokenizer does not extract
    /// its added tokens by content alone.
    pieces: Option<pieces::Pieces>,
    /// Bounded LRU cache of long encoded pieces, keyed separately for normal vs literal runs.
    kept: pieces::PieceCache,
    literal: OnceLock<tokenizers::Tokenizer>,
}

/// Byte ranges in a rendered prompt originating from literal token spellings.
pub type LiteralSpans = Vec<std::ops::Range<usize>>;

/// The loaded tokenizer could not encode request text (not a load or span error).
#[derive(Debug, thiserror::Error)]
#[error("prompt tokenization: {0}")]
pub struct PromptEncodingError(String);

/// Whether an added token is a media marker a user or tool must not materialize
/// from text. Each family's spellings (checked against its checkpoint's tokenizer):
/// `<|image|>`/`<|vision_pad|>`/`<|audio_pad|>`/`<|video_pad|>` words (GLM, Qwen, MiMo,
/// Muse, V4.1 `<｜deepseek_image｜>`), Mistral `[IMG]`/`[IMG_BREAK]`/`[IMG_END]`, Muse
/// `<|vid_start|>`/`<|vid_frame_separator|>`/`<|patch|>`, Kimi `<|media_begin|>`..`<|media_pad|>`,
/// Step `<im_start>`/`<im_patch>`/`<im_end>`/`<patch_start>`/`<patch_newline>`/`<patch_end>`,
/// DeepSeek V4 `<|place_holder_mm_span_NNNN|>`. Chat tokens (`<|im_start|>`) are not media.
pub fn is_media_marker(token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    ["image", "audio", "video", "vision", "<|vid_", "<|media_", "mm_span", "<|patch|>", "<patch_", "<im_patch>"]
        .iter().any(|word| lower.contains(word))
        || token.starts_with("[IMG")
        || matches!(token, "<im_start>" | "<im_end>")
}

/// Checkpoint spellings that must not become control tokens in message text.
pub struct LiteralTokens {
    all: Option<daachorse::DoubleArrayAhoCorasick<u32>>,
    media: Option<daachorse::DoubleArrayAhoCorasick<u32>>,
}

impl std::fmt::Debug for LiteralTokens {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LiteralTokens").finish_non_exhaustive()
    }
}

impl LiteralTokens {
    pub fn from_snapshot(snapshot: &Path) -> Result<Self> {
        let tokenizer = cached_tokenizer(snapshot)?;
        Ok(Self::new(tokenizer.tokenizer.get_added_tokens_decoder().into_values()
            .map(|token| token.content)))
    }

    pub fn new(tokens: impl IntoIterator<Item = String>) -> Self {
        // Whitespace-only added tokens (such as Ergo's `\n` and `\t` runs)
        // carry no control structure; shielding them both breaks JSON escaping
        // and splits tab runs (`\t\t` -> two single tabs) in ordinary text.
        let mut tokens: Vec<_> = tokens
            .into_iter()
            .filter(|token| !token.is_empty() && !token.chars().all(char::is_whitespace))
            .collect();
        // The recipe's protocol placeholder is not in the checkpoint vocabulary.
        tokens.push("<｜image｜>".into());
        tokens.sort();
        tokens.dedup();
        let matcher = |tokens: Vec<String>| {
            if tokens.is_empty() { return None; }
            Some(daachorse::DoubleArrayAhoCorasickBuilder::new()
                .match_kind(daachorse::MatchKind::LeftmostLongest).build(tokens)
                .expect("nonempty distinct literal token spellings"))
        };
        let media = tokens.iter().filter(|token| is_media_marker(token)).cloned().collect();
        Self { all: matcher(tokens), media: matcher(media) }
    }

    pub fn spans(&self, text: &str, media_only: bool) -> LiteralSpans {
        let matcher = if media_only { &self.media } else { &self.all };
        matcher.as_ref().map_or_else(Vec::new, |matcher| matcher.leftmost_find_iter(text)
            .map(|found| found.start()..found.end()).collect())
    }
}

/// Stateful decoder for token-by-token generation.
///
/// Byte-level BPE tokenizers can split one UTF-8 scalar across multiple token
/// IDs. Decoding each ID independently turns every partial scalar into U+FFFD.
/// This keeps the bounded prefix state used by `tokenizers::DecodeStream`
/// without borrowing the tokenizer, so it can live for an API request.
pub struct StreamingTokenDecoder {
    tokenizer: Arc<LoadedTokenizer>,
    skip_special_tokens: bool,
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
}

impl StreamingTokenDecoder {
    pub fn step(&mut self, token_id: u32) -> Result<Option<String>> {
        tokenizers::tokenizer::step_decode_stream(
            &self.tokenizer.tokenizer,
            vec![token_id],
            self.skip_special_tokens,
            &mut self.ids,
            &mut self.prefix,
            &mut self.prefix_index,
        )
        .map_err(|err| anyhow::anyhow!("stream-decoding tokenizer token {token_id}: {err}"))
    }

    /// Flush the terminal suffix using the tokenizer's ordinary decode policy.
    /// DecodeStream waits whenever the current text ends in U+FFFD: it may be
    /// an incomplete UTF-8 scalar, or a literal replacement character. At EOS
    /// or a token limit no later bytes can resolve that ambiguity.
    pub fn finish(&mut self) -> Result<Option<String>> {
        let decoded = self.tokenizer.tokenizer.decode(&self.ids, self.skip_special_tokens)
            .map_err(|err| anyhow::anyhow!("finishing tokenizer stream: {err}"))?;
        let remaining = decoded.strip_prefix(&self.prefix)
            .ok_or_else(|| anyhow::anyhow!("terminal tokenizer stream prefix differs"))?;
        let result = (!remaining.is_empty()).then(|| remaining.to_owned());
        self.ids.clear();
        self.prefix.clear();
        self.prefix_index = 0;
        Ok(result)
    }
}

impl LoadedTokenizer {
    pub fn from_snapshot(snapshot_path: &Path) -> Result<Self> {
        let path = snapshot_path.join("tokenizer.json");
        if tekken::present(snapshot_path) {
            let (tokenizer, settings) = tekken::load(snapshot_path)?;
            let mut loaded = Self::from_tokenizer(&snapshot_path.join("tekken.json"), tokenizer);
            loaded.tekken = Some(settings);
            return Ok(loaded);
        }
        if !path.is_file() && tiktoken::present(snapshot_path) {
            return Self::from_tiktoken_snapshot(snapshot_path);
        }
        if !path.is_file() && qwen2_bpe::present(snapshot_path) {
            let tokenizer = qwen2_bpe::load(snapshot_path)?;
            return Ok(Self::from_tokenizer(&snapshot_path.join("vocab.json"), tokenizer));
        }
        Self::from_file(&path)
    }

    /// Load the checkpoint-native BPE, including when a compatibility tokenizer is also present.
    pub fn from_tiktoken_snapshot(snapshot_path: &Path) -> Result<Self> {
        let tokenizer_path = snapshot_path.join("tiktoken.model");
        let tokenizer = tiktoken::load(snapshot_path)?;
        Ok(Self::from_tokenizer(&tokenizer_path, tokenizer))
    }

    /// Load an explicitly named tokenizer document through the same tokenizer representation.
    pub fn from_file(path: &Path) -> Result<Self> {
        let tokenizer = tokenizers::Tokenizer::from_file(path)
            .map_err(|error| anyhow::anyhow!("loading tokenizer {}: {error}", path.display()))?;
        Ok(Self::from_tokenizer(path, tokenizer))
    }

    fn from_tokenizer(path: &Path, tokenizer: tokenizers::Tokenizer) -> Self {
        let pieces = pieces::Pieces::new(&tokenizer);
        Self {
            tokenizer_path: path.display().to_string(),
            tokenizer,
            tekken: None,
            pieces,
            kept: pieces::PieceCache::default(),
            literal: OnceLock::new(),
        }
    }

    /// Validated settings from the same document as the loaded byte ranks.
    pub fn tekken_settings(&self) -> Option<&tekken::Settings> {
        self.tekken.as_ref()
    }

    /// The loaded vocabulary and byte-decoder metadata consumed by native grammar compilation.
    pub fn grammar_tokenizer_json(&self) -> Result<String> {
        self.tokenizer.to_string(false)
            .map_err(|error| anyhow::anyhow!("serializing grammar tokenizer: {error}"))
    }

    /// Resolve only explicitly added token spellings, preserving the caller's order.
    /// Ordinary vocabulary entries must not become message-boundary markers.
    pub fn added_token_ids(&self, spellings: &[&str]) -> Vec<u32> {
        let added = self.tokenizer.get_added_tokens_decoder();
        spellings.iter().filter_map(|spelling| added.iter()
            .find_map(|(&id, token)| (token.content == *spelling).then_some(id))).collect()
    }

    /// `text`'s token ids without special tokens, byte-identical to the tokenizer's own
    /// encoding. A long text goes by its pieces between added tokens, and a long piece seen
    /// before keeps its ids (module `pieces`): a repeated or growing long prompt encodes only
    /// what is new.
    pub fn encode_ids(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        match &self.pieces {
            Some(pieces) if text.len() >= pieces::LONG_TEXT =>
                pieces.encode(&self.kept, text, None, |piece| self.encode_whole(piece), &mut ids)?,
            _ => ids = self.encode_whole(text)?,
        }
        Ok(ids)
    }

    fn encode_whole(&self, text: &str) -> Result<Vec<u32>> {
        Ok(self
            .tokenizer
            .encode_fast(text, false)
            .map_err(|err| PromptEncodingError(err.to_string()))?
            .get_ids()
            .to_vec())
    }

    /// Keep the tokens the model wrote after `prompt` (as [`Self::encode_prompt`] returned it)
    /// where it split a text differently than the tokenizer does: Hy4 often writes `.` and a
    /// paragraph break as two tokens, the tokenizer as one. [`Self::encode_prompt`] repeats the
    /// model's split, so that the next turn matches the cached rows.
    pub fn keep_reply(&self, prompt: &[u32], reply: &[u32]) -> Result<()> {
        // Only a byte-level decoder returns the exact text of a few tokens.
        let (Some(pieces), Some(tokenizers::DecoderWrapper::ByteLevel(_))) = (&self.pieces, self.tokenizer.get_decoder())
            else { return Ok(()) };
        // The reply's first piece may start in the prompt.
        let mut start = prompt.iter().rposition(|&id| pieces.splits(id)).map_or(0, |at| at + 1);
        let tokens = [prompt, reply].concat();
        let mut before = pieces::Before::default();
        for piece in tokens[start..].split(|&id| pieces.splits(id)) {
            let text = self.tokenizer.decode(piece, false)
                .map_err(|error| anyhow::anyhow!("decoding a reply: {error}"))?;
            let end = start + piece.len();
            // Not what the prompt alone holds, no control token the split leaves in a piece (a
            // literal text may spell it), and no replacement character, which may stand for
            // bytes of a character the reply never finished.
            if end > prompt.len() && !piece.iter().any(|&id| pieces.normalized(id))
                && !text.contains(char::REPLACEMENT_CHARACTER) && self.encode_whole(&text)? != piece {
                self.kept.keep_reply(&mut before, &tokens[..start], &text, piece);
                // Qwen4 MoE renders the newline after <tool_call> as protocol and the
                // function body as a separate literal. Keep that split too, but only
                // at an actual token boundary and with the newline in the prefix key.
                if let Some(body) = text.strip_prefix('\n').filter(|body| !body.is_empty()) {
                    if self.tokenizer.decode(&piece[..1], false).is_ok_and(|token| token == "\n") {
                        self.kept.keep_reply(&mut before, &tokens[..start + 1], body, &piece[1..]);
                    }
                }
            }
            start = end + 1;
        }
        Ok(())
    }

    /// Tokenize one checkpoint encoder data segment; an added-token spelling is ordinary text here.
    pub fn encode_ordinary(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        self.encode_literal_into(text, &mut ids)?;
        Ok(ids)
    }

    fn ordinary_tokenizer(&self) -> &tokenizers::Tokenizer {
        self.literal.get_or_init(|| {
            let mut tokenizer = self.tokenizer.clone();
            tokenizer.with_added_vocabulary(tokenizers::AddedVocabulary::new());
            tokenizer
        })
    }

    fn encode_literal_into(&self, text: &str, ids: &mut Vec<u32>) -> Result<()> {
        if text.is_empty() {
            return Ok(());
        }
        let literal = self.ordinary_tokenizer();
        self.kept.encode_piece(
            pieces::PieceKind::Literal,
            text,
            |slice| {
                Ok(literal
                    .encode_fast(slice, false)
                    .map_err(|error| PromptEncodingError(error.to_string()))?
                    .get_ids()
                    .to_vec())
            },
            ids,
        )
    }

    /// Encode template control tokens normally, and literal spans with no added
    /// vocabulary. `add_special_tokens=false` only disables BOS/EOS insertion;
    /// it still recognizes added tokens, including GLM's non-special image token.
    /// Long literal runs keep their ids in the shared LRU cache under a distinct
    /// literal key so repeated or growing isolated prompts reuse cached runs
    /// without colliding with normal-piece lookups. What the model wrote earlier in this
    /// conversation keeps the model's own tokens ([`Self::keep_reply`]).
    pub fn encode_prompt(&self, text: &str, literals: &[std::ops::Range<usize>]) -> Result<Vec<u32>> {
        let mut ids = Vec::new();
        let mut before = pieces::Before::default();
        let rendered = |text: &str, before: &mut pieces::Before, ids: &mut Vec<u32>| {
            match &self.pieces {
                Some(pieces) => pieces.encode(&self.kept, text, Some(before), |piece| self.encode_whole(piece), ids),
                None => { ids.extend(self.encode_whole(text)?); Ok(()) }
            }
        };
        let mut end = 0;
        for span in literals {
            anyhow::ensure!(span.start >= end && span.end >= span.start && text.get(span.clone()).is_some(),
                "invalid literal prompt span");
            rendered(&text[end..span.start], &mut before, &mut ids)?;
            let literal = &text[span.clone()];
            if !self.kept.reply(&mut before, literal, &mut ids) { self.encode_literal_into(literal, &mut ids)?; }
            end = span.end;
        }
        rendered(&text[end..], &mut before, &mut ids)?;
        Ok(ids)
    }

    pub fn encode_text(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<TokenizerEncodingSummary> {
        let token_ids = if add_special_tokens {
            self.tokenizer
                .encode(text.to_owned(), true)
                .map_err(|err| PromptEncodingError(err.to_string()))?
                .get_ids()
                .to_vec()
        } else {
            self.encode_ids(text)?
        };
        Ok(TokenizerEncodingSummary {
            tokenizer_path: self.tokenizer_path.clone(),
            text: text.to_owned(),
            add_special_tokens,
            token_count: token_ids.len(),
            first_token_id: token_ids.first().copied(),
            last_token_id: token_ids.last().copied(),
            token_ids,
        })
    }

    pub fn decode_ids(
        &self,
        token_ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<TokenizerDecodeSummary> {
        let text = self
            .tokenizer
            .decode(token_ids, skip_special_tokens)
            .map_err(|err| anyhow::anyhow!("decoding tokenizer ids: {err}"))?;
        Ok(TokenizerDecodeSummary {
            tokenizer_path: self.tokenizer_path.clone(),
            token_ids: token_ids.to_vec(),
            skip_special_tokens,
            text,
        })
    }
}

pub fn cached_tokenizer(snapshot_path: &Path) -> Result<Arc<LoadedTokenizer>> {
    let cache = TOKENIZER_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    let key = snapshot_path.to_path_buf();
    if let Some(tokenizer) = cache
        .read()
        .map_err(|_| anyhow::anyhow!("tokenizer cache read lock is poisoned"))?
        .get(&key)
        .cloned()
    {
        return Ok(tokenizer);
    }

    // Hold the write lock while constructing the first tokenizer for this snapshot.
    // Otherwise a simultaneous C4 admission can redundantly parse tokenizer.json four
    // times before any caller populates the cache.
    let mut cache = cache
        .write()
        .map_err(|_| anyhow::anyhow!("tokenizer cache write lock is poisoned"))?;
    if let Some(tokenizer) = cache.get(&key).cloned() {
        return Ok(tokenizer);
    }
    let tokenizer = Arc::new(LoadedTokenizer::from_snapshot(snapshot_path)?);
    cache.insert(key, Arc::clone(&tokenizer));
    Ok(tokenizer)
}

pub fn encode_tokenizer_text(
    snapshot_path: &Path,
    text: &str,
    add_special_tokens: bool,
) -> Result<TokenizerEncodingSummary> {
    cached_tokenizer(snapshot_path)?.encode_text(text, add_special_tokens)
}

pub fn encode_tokenizer_prompt(snapshot: &Path, text: &str, literals: &[std::ops::Range<usize>]) -> Result<Vec<u32>> {
    cached_tokenizer(snapshot)?.encode_prompt(text, literals)
}

pub fn decode_tokenizer_ids(
    snapshot_path: &Path,
    token_ids: &[u32],
    skip_special_tokens: bool,
) -> Result<TokenizerDecodeSummary> {
    cached_tokenizer(snapshot_path)?.decode_ids(token_ids, skip_special_tokens)
}

pub fn streaming_token_decoder(
    snapshot_path: &Path,
    skip_special_tokens: bool,
) -> Result<StreamingTokenDecoder> {
    Ok(cached_tokenizer(snapshot_path)?.stream_decoder(skip_special_tokens))
}

impl LoadedTokenizer {
    pub fn stream_decoder(self: &Arc<Self>, skip_special_tokens: bool) -> StreamingTokenDecoder {
        StreamingTokenDecoder {
            tokenizer: Arc::clone(self),
            skip_special_tokens,
            ids: Vec::new(),
            prefix: String::new(),
            prefix_index: 0,
        }
    }
}

mod pieces;
pub mod qwen2_bpe;
#[doc(hidden)]
pub mod testing;
pub mod tekken;
pub mod tiktoken;

#[cfg(test)]
mod tests;
