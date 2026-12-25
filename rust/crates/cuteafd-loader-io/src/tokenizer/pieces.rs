//! Long texts by pieces. A Hugging Face tokenizer extracts its added tokens from the raw text
//! first, by content and leftmost-longest, and encodes the text between them independently: no
//! normalizer, pre-tokenizer or model state crosses an added token. A long text's ids are its
//! added tokens' ids and its pieces' ids in order, so a long piece seen before keeps its ids.
//! Chat templates put added tokens between messages: a repeated prompt, or a conversation that
//! grows, encodes only what is new.
//!
//! That holds for tokenizers whose added tokens match by content alone (no `single_word`,
//! `lstrip` or `rstrip`), that extract special tokens (`encode_special_tokens` off) and that
//! neither truncate nor pad; any other tokenizer encodes whole. The matcher is the tokenizer's
//! own (daachorse, leftmost-longest over the added tokens it does not normalize); a normalized
//! added token is left to the tokenizer within its piece, as it does itself.
use anyhow::Result;
use daachorse::{DoubleArrayAhoCorasick, DoubleArrayAhoCorasickBuilder, MatchKind};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::{Arc, Mutex, MutexGuard};

/// Texts shorter than this encode whole.
pub(super) const LONG_TEXT: usize = 64 << 10;
/// Pieces at least this long keep their ids.
pub(super) const KEPT_PIECE: usize = 4 << 10;
/// Kept pieces' bytes before the least recently used goes.
const KEPT_BYTES: usize = 256 << 20;
/// What one kept piece takes beside its text and ids: both maps' entries and the allocations.
const ENTRY_BYTES: usize = 256;

/// Distinguishes pieces encoded with the tokenizer's added vocabulary from
/// literal runs encoded with no added vocabulary so identical text containing
/// added-token spellings can never collide in the cache, and both from the
/// model's own split of a piece it wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum PieceKind {
    Normal,
    Literal,
    Reply,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct CacheKey {
    kind: PieceKind,
    hash: u64,
}

#[derive(Default)]
pub(super) struct PieceCache {
    kept: Mutex<Kept>,
}

impl PieceCache {
    pub(super) fn encode_piece(
        &self,
        kind: PieceKind,
        piece: &str,
        whole: impl FnOnce(&str) -> Result<Vec<u32>>,
        ids: &mut Vec<u32>,
    ) -> Result<()> {
        if piece.len() < KEPT_PIECE {
            if !piece.is_empty() {
                ids.extend(whole(piece)?);
            }
            return Ok(());
        }
        let cache_key = CacheKey { kind, hash: key(piece) };
        if let Some(kept) = self.kept().get(cache_key, piece) {
            ids.extend_from_slice(&kept);
            return Ok(());
        }
        let encoded: Arc<[u32]> = whole(piece)?.into();
        ids.extend_from_slice(&encoded);
        self.kept().insert(cache_key, piece, encoded);
        Ok(())
    }

    /// Keep `ids`, the tokens the model wrote for `piece` after `prefix`.
    pub(super) fn keep_reply(&self, before: &mut Before, prefix: &[u32], piece: &str, ids: &[u32]) {
        self.kept().insert(before.key(prefix, piece), piece, ids.into());
    }

    /// Append the tokens the model wrote for `piece` after `ids`, if it did write it there.
    pub(super) fn reply(&self, before: &mut Before, piece: &str, ids: &mut Vec<u32>) -> bool {
        if piece.is_empty() { return false; }
        let Some(kept) = self.kept().get(before.key(ids, piece), piece) else { return false };
        ids.extend_from_slice(&kept);
        true
    }

    fn kept(&self) -> MutexGuard<'_, Kept> {
        self.kept.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[cfg(test)]
    pub(super) fn limited(limit: usize) -> Self {
        Self { kept: Mutex::new(Kept { limit, ..Default::default() }) }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.kept().pieces.len()
    }

    #[cfg(test)]
    pub(super) fn count_kind(&self, kind: PieceKind) -> usize {
        self.kept().pieces.keys().filter(|k| k.kind == kind).count()
    }
}

pub(super) struct Pieces {
    added: DoubleArrayAhoCorasick<u32>,
    ids: HashSet<u32>,
    normalized: HashSet<u32>,
}

impl Pieces {
    /// `None` when `tokenizer` does not extract its added tokens by content alone.
    pub(super) fn new(tokenizer: &tokenizers::Tokenizer) -> Option<Self> {
        if tokenizer.get_truncation().is_some() || tokenizer.get_padding().is_some()
            || tokenizer.get_encode_special_tokens() {
            return None;
        }
        let tokens = tokenizer.get_added_tokens_decoder();
        if tokens.values().any(|token| token.single_word || token.lstrip || token.rstrip) {
            return None;
        }
        let normalized = tokens.iter().filter(|(_, token)| token.normalized).map(|(&id, _)| id).collect();
        let patterns: Vec<(String, u32)> = tokens.into_iter().filter(|(_, token)| !token.normalized)
            .map(|(id, token)| (token.content, id)).collect();
        let ids = patterns.iter().map(|(_, id)| *id).collect();
        let added = DoubleArrayAhoCorasickBuilder::new().match_kind(MatchKind::LeftmostLongest)
            .build_with_values(patterns).ok()?;
        Some(Self { added, ids, normalized })
    }

    /// Whether `id` ends a piece.
    pub(super) fn splits(&self, id: u32) -> bool {
        self.ids.contains(&id)
    }

    /// Whether `id` is an added token that stays within a piece.
    pub(super) fn normalized(&self, id: u32) -> bool {
        self.normalized.contains(&id)
    }

    /// Append `text`'s ids: each added token's id, and each piece's ids, kept or from `whole`.
    /// With `replies`, a piece the model wrote after the same ids keeps the model's own tokens.
    pub(super) fn encode(
        &self,
        cache: &PieceCache,
        text: &str,
        mut replies: Option<&mut Before>,
        whole: impl Fn(&str) -> Result<Vec<u32>>,
        ids: &mut Vec<u32>,
    ) -> Result<()> {
        let mut piece = |piece: &str, ids: &mut Vec<u32>| {
            if replies.as_mut().is_some_and(|before| cache.reply(before, piece, ids)) { return Ok(()); }
            cache.encode_piece(PieceKind::Normal, piece, &whole, ids)
        };
        let mut start = 0;
        for found in self.added.leftmost_find_iter(text) {
            piece(&text[start..found.start()], ids)?;
            ids.push(found.value());
            start = found.end();
        }
        piece(&text[start..], ids)
    }
}

/// A running hash of all ids before a piece. A reply's split helps only where everything before
/// it is the same, so its key holds the whole prefix; each id is hashed once per prompt.
#[derive(Default)]
pub(super) struct Before {
    hasher: std::collections::hash_map::DefaultHasher,
    hashed: usize,
}

impl Before {
    fn key(&mut self, prefix: &[u32], piece: &str) -> CacheKey {
        for &id in &prefix[self.hashed..] { self.hasher.write_u32(id); }
        self.hashed = prefix.len();
        let mut hasher = self.hasher.clone();
        piece.hash(&mut hasher);
        CacheKey { kind: PieceKind::Reply, hash: hasher.finish() }
    }
}

fn key(piece: &str) -> u64 {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    piece.hash(&mut hasher);
    hasher.finish()
}

/// Kept pieces by key: the text (a hit compares it whole), the ids and the last use, with the
/// uses in order for least-recently-used eviction.
struct Kept {
    pieces: HashMap<CacheKey, (Box<str>, Arc<[u32]>, u64)>,
    uses: BTreeMap<u64, CacheKey>,
    bytes: usize,
    limit: usize,
    clock: u64,
}

impl Default for Kept {
    fn default() -> Self {
        Self { pieces: HashMap::new(), uses: BTreeMap::new(), bytes: 0, limit: KEPT_BYTES, clock: 0 }
    }
}

impl Kept {
    fn get(&mut self, key: CacheKey, piece: &str) -> Option<Arc<[u32]>> {
        let (text, ids, used) = self.pieces.get_mut(&key)?;
        if **text != *piece {
            return None;
        }
        self.uses.remove(used);
        self.clock += 1;
        *used = self.clock;
        self.uses.insert(self.clock, key);
        Some(Arc::clone(ids))
    }

    fn insert(&mut self, key: CacheKey, piece: &str, ids: Arc<[u32]>) {
        let size = size(piece, &ids);
        if size > self.limit {
            return;
        }
        // A colliding key, or the same piece kept meanwhile: the newest stays.
        self.remove(key);
        self.clock += 1;
        self.pieces.insert(key, (piece.into(), ids, self.clock));
        self.uses.insert(self.clock, key);
        self.bytes += size;
        while self.bytes > self.limit {
            let Some((_, &oldest)) = self.uses.first_key_value() else { break };
            self.remove(oldest);
        }
    }

    fn remove(&mut self, key: CacheKey) {
        if let Some((text, ids, used)) = self.pieces.remove(&key) {
            self.uses.remove(&used);
            self.bytes -= size(&text, &ids);
        }
    }
}

fn size(text: &str, ids: &[u32]) -> usize {
    ENTRY_BYTES + text.len() + std::mem::size_of_val(ids)
}
