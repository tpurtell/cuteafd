use crate::shared::token_io::ScoreRows;
use anyhow::{ensure, Result};
use cuteafd_api::openai::{NativeConstraint, NativeFailure};
pub use cuteafd_core::{TruncatedSource, TruncationReason};
use cuteafd_ffi::{NativeLibrary, CuteafdXGrammarCompiler, CuteafdXGrammarGrammar,
    CuteafdXGrammarMatcher, CUTEAFD_XGRAMMAR_STRUCTURAL_TAG};
use serde::Serialize;
use std::{
    cell::RefCell,
    collections::{HashMap, VecDeque},
    path::PathBuf,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc,
    },
};

/// The tokenizer's stop token, the only stop id the grammar compiler is given.
const STOP_TOKEN: u32 = 1;

/// High-level grammar category for Phase 0 telemetry (`SPECULATION_TRACE`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GrammarKind {
    #[default]
    None,
    JsonSchema,
    ToolCall,
}

/// Generation phase for Phase 0 telemetry (`SPECULATION_TRACE`), separating
/// free-text reasoning from constrained post-reasoning output.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GenerationPhase {
    Reasoning,
    #[default]
    Answer,
}

/// Outcome of truncating a speculative draft sequence against a request grammar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TruncationReport {
    /// Drafts kept after truncation (excluding the emitted anchor).
    pub kept_drafts: usize,
    /// Drafts present before truncation (excluding the emitted anchor).
    pub raw_drafts: usize,
    /// First 0-based draft index rejected by the grammar, if any.
    pub truncated_at: Option<usize>,
    /// Why truncation occurred (`None` when all drafts survived; `ShadowError` on shadow fallback).
    pub reason: TruncationReason,
}

impl TruncationReport {
    #[inline]
    pub const fn unchanged(drafts: usize) -> Self {
        Self {
            kept_drafts: drafts,
            raw_drafts: drafts,
            truncated_at: None,
            reason: TruncationReason::None,
        }
    }
}

/// If `mask` allows exactly one token ID in `0..vocab`, return that token ID.
/// Trailing padding bits at or above `vocab` are ignored.
pub fn single_allowed_token(mask: &[u32], vocab: usize) -> Option<u32> {
    if vocab == 0 {
        return None;
    }
    let full_words = vocab / 32;
    let rem = vocab % 32;
    let total_words = vocab.div_ceil(32);
    let mut found: Option<u32> = None;
    for (word_idx, &raw) in mask.iter().take(total_words).enumerate() {
        let word = if word_idx == full_words && rem != 0 {
            raw & ((1u32 << rem) - 1)
        } else {
            raw
        };
        if word == 0 {
            continue;
        }
        if word & (word - 1) != 0 || found.is_some() {
            return None;
        }
        found = Some((word_idx * 32 + word.trailing_zeros() as usize) as u32);
    }
    found
}

/// Count emitted tokens in a verification round where the raw grammar mask
/// forced a single token (`single_allowed_token(mask, vocab) == Some(tok)`)
/// AND the drafter had NOT already proposed `tok` at that row position.
pub fn count_forced_unaccepted_tokens(
    forced_per_row: &[Option<u32>],
    raw_proposal: &[u32],
    emitted: &[u32],
) -> usize {
    emitted
        .iter()
        .enumerate()
        .filter(|&(j, &tok)| {
            forced_per_row.get(j).copied().flatten() == Some(tok)
                && raw_proposal.get(j).copied() != Some(tok)
        })
        .count()
}

/// Per-request metadata captured before target emissions advance grammar or capacity state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RoundMemberMeta {
    pub grammar_kind: GrammarKind,
    pub in_reasoning: bool,
    pub phase: GenerationPhase,
    /// Upper bound on remaining feasible token emissions for Phase 0 analysis:
    /// counts the anchor/bonus token (so max accepted drafts is at most
    /// `remaining_capacity.saturating_sub(1)`), ignores per-round verify row
    /// limits, and outside V4.1 is 1 too high when KV context capacity is the
    /// binding limit. Treat strictly as an upper bound in Phase 0.
    pub remaining_capacity: usize,
}

impl RoundMemberMeta {
    #[inline]
    pub fn capture(constraint: Option<&State<'_>>, remaining_capacity: usize) -> Self {
        match constraint {
            Some(c) => Self {
                grammar_kind: c.grammar_kind(),
                in_reasoning: c.in_reasoning(),
                phase: c.phase(),
                remaining_capacity,
            },
            None => Self {
                grammar_kind: GrammarKind::None,
                in_reasoning: false,
                phase: GenerationPhase::Answer,
                remaining_capacity,
            },
        }
    }
}

/// Per-request constrained decoding telemetry for one verification round (`SPECULATION_TRACE`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ConstrainedMemberTrace {
    pub id: u64,
    pub grammar_kind: GrammarKind,
    pub stop_ids: Vec<u32>,
    pub min_tokens: usize,
    pub ignore_eos: bool,
    /// Upper bound on remaining feasible token emissions for Phase 0 analysis:
    /// counts the anchor/bonus token (so max accepted drafts is at most
    /// `remaining_capacity.saturating_sub(1)`), ignores per-round verify row
    /// limits, and outside V4.1 is 1 too high when KV context capacity is the
    /// binding limit. Treat strictly as an upper bound in Phase 0.
    pub remaining_capacity: usize,
    pub in_reasoning: bool,
    pub phase: GenerationPhase,
    pub raw_draft_len: usize,
    pub verified_draft_len: usize,
    pub accepted_drafts: usize,
    pub truncation_reason: TruncationReason,
    pub grammar_truncated_at: Option<usize>,
    pub grammar_truncated_source: TruncatedSource,
    pub all_masks_none: bool,
    pub forced_unaccepted_tokens: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
struct ConstrainedRoundRecord {
    r#type: &'static str,
    family: &'static str,
    lane: usize,
    requests: Vec<ConstrainedMemberTrace>,
}

#[derive(Default)]
pub(super) struct RoundStats {
    constrained_rounds: AtomicU64,
    grammar_truncated_rounds: AtomicU64,
    stop_truncated_rounds: AtomicU64,
    all_masks_none_rounds: AtomicU64,
    forced_unaccepted_tokens: AtomicU64,
}

/// Record cheap per-member Phase 0 counters for `/v1/stats` (no-op for unconstrained requests).
#[inline]
pub fn record_round_stats(
    constrained: bool,
    reason: TruncationReason,
    all_masks_none: bool,
    forced_unaccepted: usize,
) {
    if !constrained {
        return;
    }
    super::console::with_draft_totals(|engine| {
        let stats = &engine.constrained;
        stats.constrained_rounds.fetch_add(1, Ordering::Relaxed);
        match reason {
            TruncationReason::GrammarViolation => {
                stats.grammar_truncated_rounds.fetch_add(1, Ordering::Relaxed);
            }
            TruncationReason::StopToken => {
                stats.stop_truncated_rounds.fetch_add(1, Ordering::Relaxed);
            }
            TruncationReason::None | TruncationReason::Terminated | TruncationReason::ShadowError => {}
        }
        if all_masks_none {
            stats.all_masks_none_rounds.fetch_add(1, Ordering::Relaxed);
        }
        if forced_unaccepted > 0 {
            stats.forced_unaccepted_tokens.fetch_add(forced_unaccepted as u64, Ordering::Relaxed);
        }
    });
}

/// Snapshot of lifetime constrained-speculation counters for `/v1/stats`.
///
/// NOTE: `grammar_truncated_rounds` counts **all** grammar-violation truncations
/// across every draft position, source (`neural` and `copy`), and generation
/// phase (`reasoning` and `answer`). It CANNOT be used alone for the Phase 2b
/// gate; use `SPECULATION_TRACE` `constrained_round` records filtered to
/// `grammar_truncated_at == Some(0)`, `grammar_truncated_source == "neural"`,
/// and `phase == "answer"`.
pub fn stats_snapshot() -> serde_json::Value {
    super::console::with_draft_totals(|engine| {
        let stats = &engine.constrained;
        serde_json::json!({
            "constrained_rounds": stats.constrained_rounds.load(Ordering::Relaxed),
            "grammar_truncated_rounds": stats.grammar_truncated_rounds.load(Ordering::Relaxed),
            "stop_truncated_rounds": stats.stop_truncated_rounds.load(Ordering::Relaxed),
            "all_masks_none_rounds": stats.all_masks_none_rounds.load(Ordering::Relaxed),
            "forced_unaccepted_tokens": stats.forced_unaccepted_tokens.load(Ordering::Relaxed),
        })
    })
}

/// Write a `constrained_round` record to `CUTEAFD_SPECULATION_TRACE` (call only when trace is active).
pub fn emit_round_trace(
    trace: &crate::shared::speculation_trace::Trace,
    family: &'static str,
    lane: usize,
    requests: Vec<ConstrainedMemberTrace>,
) {
    let record = ConstrainedRoundRecord {
        r#type: "constrained_round",
        family,
        lane,
        requests,
    };
    if let Err(error) = trace.write(record) {
        tracing::warn!(%error, family, "constrained speculation trace write failed");
    }
}

/// Tracks whether a constrained request is currently inside its reasoning prefix
/// versus the constrained answer/tool section.
#[derive(Clone, Debug, Default)]
struct ReasoningTracker {
    in_reasoning: bool,
    open_token: Option<u32>,
    close_token: Option<u32>,
    open_seq: Vec<u32>,
    close_seqs: Vec<Vec<u32>>,
    recent: VecDeque<u32>,
    max_seq_len: usize,
}

impl ReasoningTracker {
    fn observe(&mut self, token: u32) {
        if self.open_token == Some(token) {
            self.in_reasoning = true;
        }
        if self.close_token == Some(token) {
            self.in_reasoning = false;
        }
        if self.max_seq_len > 0 {
            if self.recent.len() == self.max_seq_len {
                self.recent.pop_front();
            }
            self.recent.push_back(token);
            if !self.open_seq.is_empty() && Self::ends_with(&self.recent, &self.open_seq) {
                self.in_reasoning = true;
            }
            if self.close_seqs.iter().any(|seq| Self::ends_with(&self.recent, seq)) {
                self.in_reasoning = false;
            }
        }
    }

    fn ends_with(recent: &VecDeque<u32>, needle: &[u32]) -> bool {
        if needle.is_empty() || recent.len() < needle.len() {
            return false;
        }
        let skip = recent.len() - needle.len();
        recent.iter().skip(skip).copied().eq(needle.iter().copied())
    }
}

/// Structural AST check for tool-call grammars. Walks only grammar structure,
/// ignoring user `"json_schema"` payloads and `"excludes"` lists so GLM/Ling
/// thinking JSON schemas (whose reasoning `excludes` carry `"<tool_call>"`)
/// and user schemas mentioning tool tags are never misclassified as
/// [`GrammarKind::ToolCall`].
fn has_tool_call_grammar_node(value: &serde_json::Value) -> bool {
    match value {
        serde_json::Value::Object(map) => {
            match map.get("type").and_then(|v| v.as_str()) {
                Some(
                    "triggered_tags"
                    | "token_triggered_tags"
                    | "tags_with_separator"
                    | "ds41_tool_schema"
                    | "ds4_tool_schema"
                    | "template_tool_schema"
                    | "muse_tool_schema"
                    | "minimax_tool_schema",
                ) => return true,
                // Required token-delimited tool grammars (Qwen4-MoE and Hy4 XML)
                // wrap calls in `{"type":"tag","begin":{"type":"token",...}}`,
                // which plain response formats (`json_schema`, `json_object`,
                // `regex`) never emit.
                Some("tag")
                    if map
                        .get("begin")
                        .and_then(|v| v.get("type"))
                        .and_then(|v| v.as_str())
                        == Some("token") =>
                {
                    return true;
                }
                _ => {}
            }
            map.iter().any(|(key, child)| {
                !matches!(key.as_str(), "json_schema" | "excludes")
                    && has_tool_call_grammar_node(child)
            })
        }
        serde_json::Value::Array(arr) => arr.iter().any(has_tool_call_grammar_node),
        _ => false,
    }
}

fn classify_grammar_kind_from_value(root: &serde_json::Value) -> GrammarKind {
    if has_tool_call_grammar_node(root) {
        GrammarKind::ToolCall
    } else {
        GrammarKind::JsonSchema
    }
}

#[cfg(test)]
fn classify_grammar_kind(spec: &NativeConstraint) -> GrammarKind {
    serde_json::from_str::<serde_json::Value>(&spec.0)
        .map_or(GrammarKind::JsonSchema, |root| classify_grammar_kind_from_value(&root))
}

#[cfg(test)]
fn extract_reasoning_tracker(
    spec: &NativeConstraint,
    tokenizer: Option<&cuteafd_loader_io::LoadedTokenizer>,
) -> ReasoningTracker {
    serde_json::from_str::<serde_json::Value>(&spec.0)
        .map_or_else(|_| ReasoningTracker::default(), |root| {
            extract_reasoning_tracker_from_value(&root, tokenizer)
        })
}

fn extract_reasoning_tracker_from_value(
    root: &serde_json::Value,
    tokenizer: Option<&cuteafd_loader_io::LoadedTokenizer>,
) -> ReasoningTracker {
    let mut tracker = ReasoningTracker::default();
    let Some(format) = root.get("format") else {
        return tracker;
    };
    let Some(elements) = format
        .get("type")
        .and_then(|v| v.as_str())
        .filter(|&t| t == "sequence")
        .and_then(|_| format.get("elements"))
        .and_then(|v| v.as_array())
    else {
        return tracker;
    };
    let token_id = |v: &serde_json::Value| -> Option<u32> {
        (v.get("type").and_then(|t| t.as_str()) == Some("token"))
            .then(|| v.get("token").and_then(|t| t.as_u64()).and_then(|t| u32::try_from(t).ok()))
            .flatten()
    };

    // Case 1: response_constraint with ReasoningClose -> [any_text|any_tokens, {type: token, token: id}, content]
    if elements.len() >= 2 {
        let first_type = elements[0].get("type").and_then(|v| v.as_str());
        if matches!(first_type, Some("any_text" | "any_tokens")) {
            if let Some(close_id) = token_id(&elements[1]) {
                tracker.in_reasoning = true;
                tracker.close_token = Some(close_id);
                return tracker;
            }
            // Case 2: ling_response_constraint -> [any_text, sequence/or containing {type: token, token: think_close}]
            let find_first_token = |node: &serde_json::Value| -> Option<u32> {
                if let Some(id) = token_id(node) {
                    return Some(id);
                }
                if let Some(arr) = node.get("elements").and_then(|v| v.as_array()) {
                    for el in arr {
                        if let Some(id) = token_id(el) {
                            return Some(id);
                        }
                        if let Some(inner) = el.get("elements").and_then(|v| v.as_array()) {
                            if let Some(id) = inner.first().and_then(token_id) {
                                return Some(id);
                            }
                        }
                    }
                }
                None
            };
            if let Some(close_id) = find_first_token(&elements[1]) {
                tracker.in_reasoning = true;
                tracker.close_token = Some(close_id);
                // Also track any excluded string triggers (e.g. Ling implicit tool call close).
                if let Some(tok) = tokenizer {
                    if let Some(excludes) = elements[0].get("excludes").and_then(|v| v.as_array()) {
                        for ex in excludes.iter().filter_map(|v| v.as_str()) {
                            if let Ok(ids) = tok.encode_ids(ex) {
                                if !ids.is_empty() {
                                    tracker.max_seq_len = tracker.max_seq_len.max(ids.len());
                                    tracker.close_seqs.push(ids);
                                }
                            }
                        }
                    }
                }
                return tracker;
            }
            // Case 3: kimi_response_constraint with thinking=true -> [any_text(excludes: ["<|close|>think<|sep|>"]), tag]
            if let Some(excludes) = elements[0].get("excludes").and_then(|v| v.as_array()) {
                if excludes.iter().any(|v| v.as_str() == Some("<|close|>think<|sep|>")) {
                    tracker.in_reasoning = true;
                    if let Some(tok) = tokenizer {
                        if let Ok(ids) = tok.encode_ids("<|close|>think<|sep|>") {
                            if !ids.is_empty() {
                                tracker.max_seq_len = tracker.max_seq_len.max(ids.len());
                                tracker.close_seqs.push(ids);
                            }
                        }
                    }
                    return tracker;
                }
            }
        }
        // Case 4: mistral / minimax optional token-delimited reasoning
        if first_type == Some("optional") {
            if let Some(content) = elements[0].get("content") {
                if content.get("type").and_then(|v| v.as_str()) == Some("sequence") {
                    if let Some(inner) = content.get("elements").and_then(|v| v.as_array()) {
                        if inner.len() == 3 {
                            if let (Some(open), Some(close)) = (token_id(&inner[0]), token_id(&inner[2])) {
                                tracker.open_token = Some(open);
                                tracker.close_token = Some(close);
                                return tracker;
                            }
                        }
                    }
                } else if content.get("type").and_then(|v| v.as_str()) == Some("or") {
                    if let Some(branches) = content.get("elements").and_then(|v| v.as_array()) {
                        let close = branches.iter().find_map(token_id);
                        let open = branches.iter().find_map(|b| {
                            b.get("elements")
                                .and_then(|v| v.as_array())
                                .and_then(|arr| arr.first())
                                .and_then(token_id)
                        });
                        if open.is_some() || close.is_some() {
                            tracker.open_token = open;
                            tracker.close_token = close;
                            return tracker;
                        }
                    }
                }
            }
        }
        // Case 5: muse_response_constraint -> elements[0] starts with " to=self<|message|>"
        if first_type == Some("sequence") {
            if let Some(inner) = elements[0].get("elements").and_then(|v| v.as_array()) {
                let starts_self = inner
                    .first()
                    .and_then(|v| v.get("value"))
                    .and_then(|v| v.as_str())
                    == Some(" to=self<|message|>");
                if starts_self {
                    tracker.in_reasoning = true;
                    if let Some(tok) = tokenizer {
                        if let Ok(ids) = tok.encode_ids("<|eom|>") {
                            if !ids.is_empty() {
                                tracker.max_seq_len = tracker.max_seq_len.max(ids.len());
                                tracker.close_seqs.push(ids);
                            }
                        }
                    }
                    return tracker;
                }
            }
        }
        // Case 6: inkling_response_constraint -> elements[0] is star of thinking tag
        if first_type == Some("star") {
            if let Some(begin) = elements[0]
                .get("content")
                .and_then(|v| v.get("begin"))
                .and_then(|v| v.as_str())
            {
                if begin.contains("<|content_thinking|>") {
                    if let Some(tok) = tokenizer {
                        if let (Ok(open), Ok(close)) =
                            (tok.encode_ids("<|content_thinking|>"), tok.encode_ids("<|end_message|>"))
                        {
                            if !open.is_empty() && !close.is_empty() {
                                tracker.max_seq_len = open.len().max(close.len());
                                tracker.open_seq = open;
                                tracker.close_seqs.push(close);
                            }
                        }
                    }
                    return tracker;
                }
            }
        }
    }
    tracker
}

struct CompiledEntry<'a> {
    grammar: Arc<CuteafdXGrammarGrammar<'a>>,
    kind: GrammarKind,
    reasoning: ReasoningTracker,
}

pub struct Compiler<'a> {
    library: &'a NativeLibrary,
    tokenizer: PathBuf,
    vocab: usize,
    /// Every stop id the grammar accepts where it may end.
    stops: Vec<u32>,
    compiler: Option<CuteafdXGrammarCompiler<'a>>,
    grammars: HashMap<NativeConstraint, CompiledEntry<'a>>,
    order: VecDeque<NativeConstraint>,
}
impl<'a> Compiler<'a> {
    /// A compiler for a DeepSeek tokenizer: `vocab` logits per row, stop id 1.
    pub fn new(library: &'a NativeLibrary, tokenizer: PathBuf, vocab: usize) -> Self {
        Self::with_vocab(library, tokenizer, vocab, vec![STOP_TOKEN])
    }

    /// A compiler for another tokenizer: `vocab` logits per row and its stop ids.
    pub fn with_vocab(library: &'a NativeLibrary, tokenizer: PathBuf, vocab: usize, stops: Vec<u32>) -> Self {
        Self { library, tokenizer, vocab, stops, compiler: None, grammars: HashMap::new(), order: VecDeque::new() }
    }
    pub fn matcher(&mut self, spec: &NativeConstraint) -> Result<State<'a>> {
        #[cfg(any(test, feature = "test-support"))]
        if spec.0 == "__test_failing_mask__" {
            return Ok(State::failing_mask_for_test(self.vocab, self.stops.clone()));
        }
        #[cfg(any(test, feature = "test-support"))]
        if spec.0 == "__test_rejecting_accept__" {
            return Ok(State::rejecting_accept_for_test(self.vocab, self.stops.clone()));
        }
        if self.compiler.is_none() {
            let stops: Vec<i32> = self.stops.iter().map(|&s| s as i32).collect();
            let tokenizer = grammar_tokenizer_json(&self.tokenizer)?;
            self.compiler = Some(self.library.xgrammar_compiler_json(&tokenizer, self.vocab, &stops)?);
        }
        let (grammar, kind, reasoning) = if let Some(entry) = self.grammars.get(spec) {
            self.order.retain(|key| key != spec);
            self.order.push_back(spec.clone());
            (entry.grammar.clone(), entry.kind, entry.reasoning.clone())
        } else {
            let grammar = Arc::new(self.compiler.as_ref().unwrap().compile(
                CUTEAFD_XGRAMMAR_STRUCTURAL_TAG, Some(&spec.0), true)
                .map_err(|error| NativeFailure::BadRequest(format!("{error:#}")))?);
            let loaded_tok = load_grammar_tokenizer(&self.tokenizer).ok();
            let parsed = serde_json::from_str::<serde_json::Value>(&spec.0).ok();
            let kind = parsed
                .as_ref()
                .map_or(GrammarKind::JsonSchema, classify_grammar_kind_from_value);
            let reasoning = parsed
                .as_ref()
                .map_or_else(ReasoningTracker::default, |root| {
                    extract_reasoning_tracker_from_value(root, loaded_tok.as_deref())
                });
            if loaded_tok.is_some() {
                if self.grammars.len() == 64 {
                    if let Some(old) = self.order.pop_front() { self.grammars.remove(&old); }
                }
                self.grammars.insert(spec.clone(), CompiledEntry {
                    grammar: grammar.clone(),
                    kind,
                    reasoning: reasoning.clone(),
                });
                self.order.retain(|key| key != spec);
                self.order.push_back(spec.clone());
            }
            (grammar, kind, reasoning)
        };
        Ok(State::from_native(grammar.matcher()?, self.vocab, self.stops.clone(), kind, reasoning))
    }
}

fn load_grammar_tokenizer(tokenizer: &std::path::Path) -> Result<Arc<cuteafd_loader_io::LoadedTokenizer>> {
    if tokenizer.file_name().is_some_and(|name| name == "tokenizer.json") {
        let snapshot = tokenizer.parent().ok_or_else(|| anyhow::anyhow!("grammar tokenizer has no parent"))?;
        cuteafd_loader_io::cached_tokenizer(snapshot)
    } else {
        Ok(Arc::new(cuteafd_loader_io::LoadedTokenizer::from_file(tokenizer)?))
    }
}

fn grammar_tokenizer_json(tokenizer: &std::path::Path) -> Result<String> {
    load_grammar_tokenizer(tokenizer)?.grammar_tokenizer_json()
}

/// Collect one mask per row, honouring each row's `needs_mask`.
///
/// `fill` reuses a single word buffer across rows, exactly like the XGrammar
/// matcher's own mask, so a row that needs no mask must be recorded as `None`
/// rather than inheriting the previous row's bits. Keeping that decision in one
/// place is what makes it testable without a compiled grammar.
fn collect_row_masks<F>(rows: usize, words: usize,
    mut fill: F,
) -> Result<Vec<Option<Vec<u32>>>>
where
    F: FnMut(usize, &mut [u32]) -> Result<bool>,
{
    let mut buffer = vec![0u32; words];
    let mut collected = Vec::with_capacity(rows);
    for index in 0..rows {
        let needs_mask = fill(index, &mut buffer)?;
        collected.push(needs_mask.then(|| buffer.clone()));
    }
    Ok(collected)
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Clone)]
struct ScriptedMatcher {
    sequence: Vec<u32>,
    stops: Vec<u32>,
    pos: usize,
    /// Keeps stop acceptance sticky across rollback in tests so callers are
    /// verified to pre-exclude stop tokens defensively before any speculative
    /// `accept_token` (even though our vendored XGrammar build clears
    /// `stop_token_is_accepted_` inside `EarleyParser::PopLastStates`).
    stop_accepted: bool,
    reject_accept: bool,
    history: Vec<usize>,
}

#[cfg(any(test, feature = "test-support"))]
impl ScriptedMatcher {
    fn fill_bitmask(&mut self, mask: &mut [u32]) -> Result<bool> {
        ensure!(!self.stop_accepted, "scripted matcher fill_bitmask after stop accepted");
        mask.fill(0);
        if let Some(&token) = self.sequence.get(self.pos) {
            if let Some(word) = mask.get_mut(token as usize / 32) {
                *word |= 1 << (token % 32);
            }
        } else {
            for &stop in &self.stops {
                if let Some(word) = mask.get_mut(stop as usize / 32) {
                    *word |= 1 << (stop % 32);
                }
            }
        }
        Ok(true)
    }

    fn accept_token(&mut self, token: u32) -> Result<bool> {
        if self.stop_accepted || self.reject_accept {
            return Ok(false);
        }
        if self.stops.contains(&token) {
            if self.pos >= self.sequence.len() {
                self.stop_accepted = true;
                self.history.push(self.pos);
                return Ok(true);
            }
            return Ok(false);
        }
        if let Some(&expected) = self.sequence.get(self.pos) {
            if token == expected {
                self.history.push(self.pos);
                self.pos += 1;
                return Ok(true);
            }
            return Ok(false);
        }
        Ok(false)
    }

    fn rollback(&mut self, num_tokens: usize) -> Result<()> {
        if num_tokens == 0 {
            return Ok(());
        }
        ensure!(
            num_tokens <= self.history.len(),
            "scripted matcher rollback {num_tokens} exceeds history {}",
            self.history.len()
        );
        for _ in 0..num_tokens {
            self.pos = self.history.pop().expect("checked length");
        }
        // Intentionally leaves `stop_accepted` sticky in the test double so
        // tests catch any speculative path that forgets stop-token pre-exclusion
        // (our vendored XGrammar clears `stop_token_is_accepted_` in
        // `EarleyParser::PopLastStates`, but stop tokens must still never enter
        // speculative `accept_token`).
        Ok(())
    }
}

enum Matcher<'a> {
    Native(CuteafdXGrammarMatcher<'a>),
    #[cfg(any(test, feature = "test-support"))]
    Scripted(ScriptedMatcher),
}

impl<'a> Matcher<'a> {
    fn fill_bitmask(&mut self, mask: &mut [u32]) -> Result<bool> {
        match self {
            Self::Native(m) => m.fill_bitmask(mask),
            #[cfg(any(test, feature = "test-support"))]
            Self::Scripted(m) => m.fill_bitmask(mask),
        }
    }

    fn accept_token(&mut self, token: u32) -> Result<bool> {
        match self {
            Self::Native(m) => m.accept_token(token),
            #[cfg(any(test, feature = "test-support"))]
            Self::Scripted(m) => m.accept_token(token),
        }
    }

    fn rollback(&mut self, num_tokens: usize) -> Result<()> {
        match self {
            Self::Native(m) => m.rollback(num_tokens),
            #[cfg(any(test, feature = "test-support"))]
            Self::Scripted(m) => m.rollback(num_tokens),
        }
    }

    fn fork(&self) -> Result<Self> {
        match self {
            Self::Native(m) => Ok(Self::Native(m.fork()?)),
            #[cfg(any(test, feature = "test-support"))]
            Self::Scripted(m) => Ok(Self::Scripted(m.clone())),
        }
    }

    #[cfg(test)]
    fn is_completed(&self) -> Result<bool> {
        match self {
            Self::Native(m) => m.is_completed(),
            Self::Scripted(m) => Ok(m.pos >= m.sequence.len()),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum ShadowFaultKind {
    #[default]
    None,
    Fork,
    Accept,
    FillBitmask,
    Rollback,
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct ShadowFault {
    kind: ShadowFaultKind,
    remaining: u8,
}

#[cfg(any(test, feature = "test-support"))]
impl ShadowFault {
    const NONE: Self = Self { kind: ShadowFaultKind::None, remaining: 0 };
    const fn times(kind: ShadowFaultKind, remaining: u8) -> Self { Self { kind, remaining } }
}

/// RAII rollback & poison-on-error guard for the persistent speculative shadow
/// matcher. Tracks every accepted speculative token and rolls them back on
/// `finish()`. Any native error (or unwind before `finish()`) poisons and
/// immediately drops the shadow matcher so stale state can never be reused.
struct ShadowGuard<'s, 'a> {
    slot: std::cell::RefMut<'s, Option<Matcher<'a>>>,
    steps: usize,
    poisoned: bool,
    #[cfg(any(test, feature = "test-support"))]
    fault: &'s std::cell::Cell<ShadowFault>,
}

impl<'s, 'a> ShadowGuard<'s, 'a> {
    #[cfg(any(test, feature = "test-support"))]
    fn take_fault(&self, kind: ShadowFaultKind) -> Result<()> {
        let current = self.fault.get();
        if current.kind == kind && current.remaining > 0 {
            let next = if current.remaining == u8::MAX {
                current
            } else if current.remaining == 1 {
                ShadowFault::NONE
            } else {
                ShadowFault::times(kind, current.remaining - 1)
            };
            self.fault.set(next);
            anyhow::bail!("injected shadow fault: {kind:?}");
        }
        Ok(())
    }

    fn accept_token(&mut self, token: u32) -> Result<bool> {
        #[cfg(any(test, feature = "test-support"))]
        if let Err(err) = self.take_fault(ShadowFaultKind::Accept) {
            self.poisoned = true;
            *self.slot = None;
            return Err(err);
        }
        let matcher = self.slot.as_mut().ok_or_else(|| anyhow::anyhow!("shadow matcher unavailable"))?;
        match matcher.accept_token(token) {
            Ok(true) => {
                self.steps += 1;
                Ok(true)
            }
            Ok(false) => Ok(false),
            Err(error) => {
                self.poisoned = true;
                *self.slot = None;
                Err(error)
            }
        }
    }

    fn fill_bitmask(&mut self, mask: &mut [u32]) -> Result<bool> {
        #[cfg(any(test, feature = "test-support"))]
        if let Err(err) = self.take_fault(ShadowFaultKind::FillBitmask) {
            self.poisoned = true;
            *self.slot = None;
            return Err(err);
        }
        let matcher = self.slot.as_mut().ok_or_else(|| anyhow::anyhow!("shadow matcher unavailable"))?;
        match matcher.fill_bitmask(mask) {
            Ok(needs) => Ok(needs),
            Err(error) => {
                self.poisoned = true;
                *self.slot = None;
                Err(error)
            }
        }
    }

    fn finish(mut self) -> Result<()> {
        if self.poisoned {
            *self.slot = None;
            self.steps = 0;
            return Ok(());
        }
        let steps = self.steps;
        self.steps = 0;
        if steps > 0 {
            #[cfg(any(test, feature = "test-support"))]
            if let Err(err) = self.take_fault(ShadowFaultKind::Rollback) {
                *self.slot = None;
                return Err(err);
            }
            if let Some(matcher) = self.slot.as_mut() {
                if let Err(error) = matcher.rollback(steps) {
                    *self.slot = None;
                    return Err(error);
                }
            }
        }
        Ok(())
    }
}

impl Drop for ShadowGuard<'_, '_> {
    fn drop(&mut self) {
        if self.poisoned || self.steps > 0 {
            *self.slot = None;
        }
    }
}

pub struct State<'a> {
    /// Authoritative matcher: advances ONLY on committed emissions (`accept()`).
    matcher: Matcher<'a>,
    /// Persistent lazily-forked shadow matcher for O(1) speculative rollback.
    /// Kept in lockstep with `matcher` on `accept()`, and poisoned/dropped
    /// immediately on any speculative mutation, fill, or rollback error.
    shadow: RefCell<Option<Matcher<'a>>>,
    mask: Vec<u32>,
    vocab: usize,
    stops: Vec<u32>,
    kind: GrammarKind,
    reasoning: ReasoningTracker,
    /// The grammar accepted one of its stop tokens. XGrammar then refuses
    /// every further mask and token, so the request ends here: callers finish
    /// it (`terminated`), and any mask asked for meanwhile admits only stops.
    terminated: bool,
    #[cfg(any(test, feature = "test-support"))]
    shadow_fault: std::cell::Cell<ShadowFault>,
}

impl<'a> State<'a> {
    fn from_native(
        matcher: CuteafdXGrammarMatcher<'a>,
        vocab: usize,
        stops: Vec<u32>,
        kind: GrammarKind,
        reasoning: ReasoningTracker,
    ) -> Self {
        Self {
            matcher: Matcher::Native(matcher),
            shadow: RefCell::new(None),
            mask: vec![0; vocab.div_ceil(32)],
            vocab,
            stops,
            kind,
            reasoning,
            terminated: false,
            #[cfg(any(test, feature = "test-support"))]
            shadow_fault: std::cell::Cell::new(ShadowFault::NONE),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl State<'static> {
    /// Pure-CPU scripted grammar state for scheduler unit tests: requires
    /// `sequence` in order, then permits only `stops` so the grammar terminates
    /// when a stop token is accepted.
    #[doc(hidden)]
    pub fn scripted_for_test(vocab: usize, stops: Vec<u32>, sequence: Vec<u32>) -> Self {
        Self {
            matcher: Matcher::Scripted(ScriptedMatcher {
                sequence,
                stops: stops.clone(),
                pos: 0,
                stop_accepted: false,
                reject_accept: false,
                history: Vec::new(),
            }),
            shadow: RefCell::new(None),
            mask: vec![0; vocab.div_ceil(32)],
            vocab,
            stops,
            kind: GrammarKind::JsonSchema,
            reasoning: ReasoningTracker::default(),
            terminated: false,
            #[cfg(any(test, feature = "test-support"))]
            shadow_fault: std::cell::Cell::new(ShadowFault::NONE),
        }
    }

    #[doc(hidden)]
    pub fn with_reasoning_close_for_test(mut self, close_token: u32) -> Self {
        self.reasoning.in_reasoning = true;
        self.reasoning.close_token = Some(close_token);
        self
    }

    /// Inject a persistent `fill_bitmask` fault that outlives the single fresh-fork
    /// retry in `branch_masks`, for per-request isolation tests in family crates.
    #[doc(hidden)]
    pub fn inject_persistent_mask_fault_for_test(&self) {
        self.shadow_fault.set(ShadowFault::times(ShadowFaultKind::FillBitmask, u8::MAX));
    }
}
impl<'a> State<'a> {
    /// Pure-CPU scripted grammar state whose `mask()` always returns `Err(...)`,
    /// for testing post-step constraint-building failure handling.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn failing_mask_for_test(vocab: usize, stops: Vec<u32>) -> Self {
        Self {
            matcher: Matcher::Scripted(ScriptedMatcher {
                sequence: Vec::new(),
                stops: stops.clone(),
                pos: 0,
                stop_accepted: true,
                reject_accept: false,
                history: Vec::new(),
            }),
            shadow: RefCell::new(None),
            mask: vec![0; vocab.div_ceil(32)],
            vocab,
            stops,
            kind: GrammarKind::JsonSchema,
            reasoning: ReasoningTracker::default(),
            terminated: false,
            shadow_fault: std::cell::Cell::new(ShadowFault::NONE),
        }
    }

    /// Pure-CPU scripted grammar state whose `mask()` admits token `0` while
    /// `accept()` rejects every token, for testing post-selection `take` failure handling.
    #[cfg(any(test, feature = "test-support"))]
    #[doc(hidden)]
    pub fn rejecting_accept_for_test(vocab: usize, stops: Vec<u32>) -> Self {
        Self {
            matcher: Matcher::Scripted(ScriptedMatcher {
                sequence: vec![0],
                stops: stops.clone(),
                pos: 0,
                stop_accepted: false,
                reject_accept: true,
                history: Vec::new(),
            }),
            shadow: RefCell::new(None),
            mask: vec![0; vocab.div_ceil(32)],
            vocab,
            stops,
            kind: GrammarKind::JsonSchema,
            reasoning: ReasoningTracker::default(),
            terminated: false,
            shadow_fault: std::cell::Cell::new(ShadowFault::NONE),
        }
    }
    /// True once the grammar accepted a stop token: the request is complete.
    pub fn terminated(&self) -> bool {
        self.terminated
    }
    pub fn grammar_kind(&self) -> GrammarKind {
        self.kind
    }
    pub fn in_reasoning(&self) -> bool {
        self.reasoning.in_reasoning
    }
    pub fn phase(&self) -> GenerationPhase {
        if self.reasoning.in_reasoning {
            GenerationPhase::Reasoning
        } else {
            GenerationPhase::Answer
        }
    }
    pub fn stops(&self) -> &[u32] {
        &self.stops
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    #[cfg(test)]
    fn has_shadow(&self) -> bool {
        self.shadow.borrow().is_some()
    }
    #[cfg(test)]
    fn inject_shadow_fault(&self, kind: ShadowFaultKind, remaining: u8) {
        self.shadow_fault.set(ShadowFault::times(kind, remaining));
    }
    /// Open the persistent shadow matcher (lazily forking from the untouched
    /// authoritative matcher if absent) wrapped in an RAII rollback guard.
    fn open_shadow(&self) -> Result<ShadowGuard<'_, 'a>> {
        let mut slot = self.shadow.borrow_mut();
        if slot.is_none() {
            #[cfg(any(test, feature = "test-support"))]
            {
                let current = self.shadow_fault.get();
                if current.kind == ShadowFaultKind::Fork && current.remaining > 0 {
                    let next = if current.remaining == u8::MAX {
                        current
                    } else if current.remaining == 1 {
                        ShadowFault::NONE
                    } else {
                        ShadowFault::times(ShadowFaultKind::Fork, current.remaining - 1)
                    };
                    self.shadow_fault.set(next);
                    anyhow::bail!("injected shadow fault: Fork");
                }
            }
            *slot = Some(self.matcher.fork()?);
        }
        Ok(ShadowGuard {
            slot,
            steps: 0,
            poisoned: false,
            #[cfg(any(test, feature = "test-support"))]
            fault: &self.shadow_fault,
        })
    }
    /// A mask that admits only the grammar's stop tokens.
    fn stop_only(&self) -> Vec<u32> {
        let mut mask = vec![0u32; self.mask.len()];
        for &stop in &self.stops {
            if let Some(word) = mask.get_mut(stop as usize / 32) {
                *word |= 1 << (stop % 32);
            }
        }
        mask
    }
    pub fn mask(&mut self) -> Result<Option<&[u32]>> {
        if self.terminated {
            self.mask = self.stop_only();
            return Ok(Some(&self.mask));
        }
        Ok(if self.matcher.fill_bitmask(&mut self.mask)? { Some(&self.mask) } else { None })
    }
    /// Commits an emitted token to the authoritative matcher and advances any
    /// live shadow matcher in lockstep. Accepting a stop token terminates the
    /// grammar and drops the shadow; a shadow error drops only the shadow
    /// without failing the committed authoritative transition.
    pub fn accept(&mut self, token: u32) -> Result<()> {
        if self.terminated {
            ensure!(self.stops.contains(&token), "token {token} after the request grammar ended");
            *self.shadow.get_mut() = None;
            return Ok(());
        }
        ensure!(self.matcher.accept_token(token)?, "emitted token violates request grammar");
        self.terminated = self.stops.contains(&token);
        self.reasoning.observe(token);
        if self.terminated {
            *self.shadow.get_mut() = None;
        } else if let Some(shadow) = self.shadow.get_mut().as_mut() {
            #[cfg(any(test, feature = "test-support"))]
            let injected = {
                let current = self.shadow_fault.get();
                if current.kind == ShadowFaultKind::Accept && current.remaining > 0 {
                    let next = if current.remaining == u8::MAX {
                        current
                    } else if current.remaining == 1 {
                        ShadowFault::NONE
                    } else {
                        ShadowFault::times(ShadowFaultKind::Accept, current.remaining - 1)
                    };
                    self.shadow_fault.set(next);
                    Some(anyhow::anyhow!("injected shadow fault: Accept"))
                } else {
                    None
                }
            };
            #[cfg(not(any(test, feature = "test-support")))]
            let injected: Option<anyhow::Error> = None;
            let res = match injected {
                Some(err) => Err(err),
                None => shadow.accept_token(token),
            };
            match res {
                Ok(true) => {}
                Ok(false) => {
                    tracing::warn!(token, "grammar shadow diverged on committed accept; discarding shadow");
                    *self.shadow.get_mut() = None;
                }
                Err(error) => {
                    tracing::warn!(token, "grammar shadow accept failed; discarding shadow: {error:#}");
                    *self.shadow.get_mut() = None;
                }
            }
        }
        Ok(())
    }
    /// Speculatively evaluate `drafts` (excluding the emitted anchor) against
    /// the persistent shadow matcher and return `(kept_count, reason)`.
    /// Stop tokens are pre-excluded defensively BEFORE any speculative
    /// `accept_token` call (even though our vendored XGrammar clears
    /// `stop_token_is_accepted_` on rollback, drafted stop tokens are never
    /// verified speculatively).
    fn check_drafts_prefix(&self, drafts: &[u32]) -> Result<(usize, TruncationReason)> {
        let mut guard = self.open_shadow()?;
        let mut outcome: Result<(usize, TruncationReason)> = Ok((drafts.len(), TruncationReason::None));
        for (index, &tok) in drafts.iter().enumerate() {
            if self.stops.contains(&tok) {
                outcome = Ok((index, TruncationReason::StopToken));
                break;
            }
            match guard.accept_token(tok) {
                Ok(true) => {}
                Ok(false) => {
                    outcome = Ok((index, TruncationReason::GrammarViolation));
                    break;
                }
                Err(error) => {
                    outcome = Err(error);
                    break;
                }
            }
        }
        let rollback = guard.finish();
        outcome.and_then(|res| rollback.map(|()| res))
    }
    /// Truncate `drafts` (draft tokens only, excluding the emitted anchor) to
    /// the longest prefix accepted by the grammar.
    ///
    /// Drafts only speed decoding up: on any shadow matcher error (accept,
    /// fork, or rollback), the shadow is immediately poisoned and discarded,
    /// `drafts` is cleared (verifying the anchor alone), and a clean report is
    /// returned without failing the request so the next round lazily forks a
    /// fresh shadow from the untouched authoritative matcher.
    pub fn truncate_drafts(&self, drafts: &mut Vec<u32>) -> TruncationReport {
        let raw_drafts = drafts.len();
        if raw_drafts == 0 {
            return TruncationReport::unchanged(0);
        }
        if self.terminated {
            drafts.clear();
            return TruncationReport {
                kept_drafts: 0,
                raw_drafts,
                truncated_at: Some(0),
                reason: TruncationReason::Terminated,
            };
        }
        match self.check_drafts_prefix(drafts) {
            Ok((kept, reason)) => {
                drafts.truncate(kept);
                TruncationReport {
                    kept_drafts: kept,
                    raw_drafts,
                    truncated_at: (kept < raw_drafts).then_some(kept),
                    reason,
                }
            }
            Err(error) => {
                tracing::warn!("grammar draft check failed, verifying the anchor alone: {error:#}");
                drafts.clear();
                TruncationReport {
                    kept_drafts: 0,
                    raw_drafts,
                    truncated_at: Some(0),
                    reason: TruncationReason::ShadowError,
                }
            }
        }
    }
    /// Keep the drafts in `input` (`[anchor, draft_0, ...]`) that the grammar
    /// accepts, stopping at the first it rejects, and return the truncation
    /// report. Infallible: shadow errors poison/drop the shadow and keep only
    /// the anchor.
    pub fn truncate_proposal_report(&self, input: &mut Vec<u32>) -> TruncationReport {
        let raw_drafts = input.len().saturating_sub(1);
        if raw_drafts == 0 {
            return TruncationReport::unchanged(0);
        }
        if self.terminated {
            input.truncate(1);
            return TruncationReport {
                kept_drafts: 0,
                raw_drafts,
                truncated_at: Some(0),
                reason: TruncationReason::Terminated,
            };
        }
        match self.check_drafts_prefix(&input[1..]) {
            Ok((kept, reason)) => {
                input.truncate(1 + kept);
                TruncationReport {
                    kept_drafts: kept,
                    raw_drafts,
                    truncated_at: (kept < raw_drafts).then_some(kept),
                    reason,
                }
            }
            Err(error) => {
                tracing::warn!("grammar draft check failed, verifying the anchor alone: {error:#}");
                input.truncate(1);
                TruncationReport {
                    kept_drafts: 0,
                    raw_drafts,
                    truncated_at: Some(0),
                    reason: TruncationReason::ShadowError,
                }
            }
        }
    }
    /// Keep the drafts the grammar accepts, stopping at the first it rejects.
    ///
    /// A grammar whose root could end here (`is_completed`) may still accept
    /// more tokens: free text around tool-call tags is always completable. So
    /// completion alone must not end the proposal, or every tool-enabled request
    /// loses speculation for all of its free text. When only the stop token is
    /// legal, the next non-stop draft is rejected here anyway. A stop-token draft
    /// (any of the compiler's stops) is never verified; the target emits the
    /// stop token itself.
    ///
    /// Drafts only speed decoding up: a grammar error here poisons and drops
    /// the shadow matcher and keeps the anchor alone instead of failing the
    /// request (or, worse, its whole batch).
    pub fn truncate_proposal(&self, input: &mut Vec<u32>) -> Result<()> {
        let _ = self.truncate_proposal_report(input);
        Ok(())
    }
    /// The first `rows` masks along a verification round's hypothetical
    /// prefix: row 0 is the mask *before* any draft is accepted; row
    /// `index > 0` first accepts `input[index]` into the persistent shadow
    /// matcher and rolls back on exit. A terminated grammar (its anchor was a
    /// stop) admits only stops.
    fn branch_masks(&self, input: &[u32], rows: usize) -> Result<Vec<Option<Vec<u32>>>> {
        ensure!(!input.is_empty(), "grammar mask request has no emitted anchor");
        ensure!(rows <= input.len(), "grammar mask row is outside the verification round");
        if self.terminated {
            return Ok(vec![Some(self.stop_only()); rows]);
        }
        enum AttemptErr {
            /// Genuine grammar/contract rejection (stop token or illegal draft
            /// that slipped past truncation): fail immediately without retry.
            Rejected(anyhow::Error),
            /// Shadow native error (fork, accept_token, or fill_bitmask): the
            /// shadow has been poisoned & dropped; eligible for one fresh-fork
            /// retry from the untouched authoritative matcher.
            Shadow(anyhow::Error),
        }
        let attempt = || -> std::result::Result<Vec<Option<Vec<u32>>>, AttemptErr> {
            let mut guard = self.open_shadow().map_err(AttemptErr::Shadow)?;
            let mut rejected = false;
            let masks = collect_row_masks(rows, self.mask.len(), |index, mask| {
                // The authoritative state already contains input[0], the emitted
                // anchor. Each later row follows the preceding legal draft token.
                if index > 0 {
                    // Defensive stop-token pre-exclusion: stop tokens are never
                    // verified speculatively (even though our vendored XGrammar
                    // clears `stop_token_is_accepted_` on rollback).
                    if self.stops.contains(&input[index]) {
                        rejected = true;
                        anyhow::bail!("stop token in verification draft");
                    }
                    if !guard.accept_token(input[index])? {
                        rejected = true;
                        anyhow::bail!("illegal verification draft token");
                    }
                }
                guard.fill_bitmask(mask)
            });
            match masks {
                Ok(collected) => {
                    // All masks are already built and valid, and the authoritative
                    // matcher is untouched. If ONLY the trailing shadow rollback
                    // fails, `guard.finish()` has already poisoned & dropped the
                    // shadow; warn and return the valid masks.
                    if let Err(error) = guard.finish() {
                        tracing::warn!(
                            "grammar shadow rollback failed after building verification masks; \
                             discarded shadow and keeping valid masks: {error:#}"
                        );
                    }
                    Ok(collected)
                }
                Err(error) if rejected => {
                    let _ = guard.finish();
                    Err(AttemptErr::Rejected(error))
                }
                Err(error) => Err(AttemptErr::Shadow(error)),
            }
        };
        match attempt() {
            Ok(masks) => Ok(masks),
            Err(AttemptErr::Rejected(error)) => Err(error),
            Err(AttemptErr::Shadow(first_error)) => {
                // Shadow was poisoned and dropped on error. Lazily fork a fresh
                // shadow from the untouched authoritative matcher and retry ONCE.
                tracing::warn!(
                    "grammar shadow verification mask build failed; retrying once on fresh fork: {first_error:#}"
                );
                match attempt() {
                    Ok(masks) => Ok(masks),
                    Err(AttemptErr::Rejected(error)) | Err(AttemptErr::Shadow(error)) => Err(error),
                }
            }
        }
    }
    /// The packed grammar mask of **one** row of a verification round, or
    /// `None` when the grammar allows every token at that row.
    ///
    /// Rows up to and including `row` are accepted into a private fork. Used to
    /// validate a device-selected masked row at retention time, where only the
    /// accepted frontier's mask is needed.
    pub fn prepare_verification_mask_row(&self, input: &[u32],
        row: usize,
    ) -> Result<Option<Vec<u32>>> {
        ensure!(row < input.len(), "grammar mask row is outside the verification round");
        Ok(self.branch_masks(input, row + 1)?.pop().flatten())
    }
    /// The packed grammar mask of every row of a verification round, in row
    /// order, or `None` for a row that needs no mask.
    ///
    /// Row 0 is the mask *before* any draft is accepted; row `index > 0` first
    /// accepts `input[index]` into a private fork. That is exactly the
    /// hypothetical-prefix mask `select_verification` uses, so the device reader
    /// produces the same masked argmax as the CPU.
    ///
    /// A row whose grammar allows every token must report `None`, never the
    /// previous row's bits: the matcher's mask buffer is reused across rows, so
    /// dropping `fill_bitmask`'s return value would silently apply a stale
    /// grammar to that row.
    pub fn prepare_verification_masks(&self, input: &[u32]) -> Result<Vec<Option<Vec<u32>>>> {
        self.branch_masks(input, input.len())
    }
    pub fn select_verification(&self, scores: &ScoreRows, offset: usize, input: &[u32]) -> Result<Vec<u32>> {
        self.prepare_verification_masks(input)?.iter().enumerate()
            .map(|(index, mask)| scores.select(offset + index, mask.as_deref()))
            .collect()
    }
    /// Stochastic twin of [`Self::select_verification`]. The grammar mask is
    /// applied first along the hypothetical draft prefix; the exact sampler then
    /// draws from the masked full-vocabulary row at the absolute emitted-token
    /// position `base_position + index`. The resulting tokens feed the same
    /// sample-and-match verifier, so an accepted draft never biases the target
    /// distribution.
    pub fn select_verification_sampled(
        &self,
        scores: &ScoreRows,
        offset: usize,
        input: &[u32],
        params: cuteafd_core::TargetSamplingParams,
        base_position: u64,
    ) -> Result<Vec<u32>> {
        self.prepare_verification_masks(input)?.iter().enumerate()
            .map(|(index, mask)| scores.sample(offset + index, mask.as_deref(), params, base_position + index as u64))
            .collect()
    }
}

#[cfg(test)]
mod reasoning;
#[cfg(test)]
mod fragmented;
#[cfg(test)]
mod forced_calls;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grammar_input_uses_loaded_tiktoken_without_tokenizer_json() -> Result<()> {
        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_kimi_tokenizer(dir.path());
        let document = grammar_tokenizer_json(&dir.path().join("tokenizer.json"))?;
        let value: serde_json::Value = serde_json::from_str(&document)?;
        assert_eq!(value["model"]["type"], "BPE");
        assert!(value["added_tokens"].as_array().unwrap().iter()
            .any(|token| token["content"] == "<|open|>" && token["id"] == 256));
        assert_eq!(crate::shared::prefix::marker_ids(dir.path(), &["missing", "<|open|>"])?, [256]);
        assert!(!dir.path().join("tokenizer.json").exists());
        Ok(())
    }

    #[test]
    fn native_grammar_accepts_tiktoken_snapshot_when_library_present() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else { return Ok(()); };
        // SAFETY: the library outlives every compiler and matcher in this test.
        let library = unsafe { NativeLibrary::load(path)? };
        let dir = tempfile::tempdir()?;
        cuteafd_loader_placement::plan::testing::write_kimi_tokenizer(dir.path());
        let mut compiler = Compiler::with_vocab(&library, dir.path().join("tokenizer.json"), 512, vec![257]);
        let spec = cuteafd_api::openai::NativeConstraint(serde_json::json!({
            "type":"structural_tag", "format":{"type":"ds41_json_schema", "strict":true, "json_schema":{
                "type":"object","properties":{"x":{"const":"a"}},"required":["x"],"additionalProperties":false
            }}
        }).to_string());
        let mut state = compiler.matcher(&spec)?;
        for byte in br#"{"x":"a"}"# { state.accept(u32::from(*byte))?; }
        assert!(state.matcher.is_completed()?);
        assert!(!dir.path().join("tokenizer.json").exists());
        Ok(())
    }

    #[tokio::test]
    async fn inkling_native_tool_schema_rejects_null_and_enforces_strict_parameters() -> Result<()> {
        use anyhow::Context;
        use cuteafd_api::openai::{self, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
        use axum::{body::Body, http::Request};
        use serde_json::json;
        use tower::ServiceExt;
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return Ok(());
        };
        // SAFETY: the test retains the native DSO until all compilers/matchers drop.
        let library = unsafe { NativeLibrary::load(path)? };
        let temp = tempfile::tempdir()?;
        let tokenizer = temp.path().join("grammar-tokenizer");
        std::fs::create_dir(&tokenizer)?;
        cuteafd_loader_placement::plan::testing::write_kimi_tokenizer(&tokenizer);
        std::fs::write(temp.path().join("chat_template.jinja"), "{{ messages[0].content }}")?;
        let markers = [(200001, "<|message_model|>"), (200008, "<|content_thinking|>"),
            (200004, "<|content_text|>"), (200049, "<|content_invoke_tool_json|>"),
            (200010, "<|end_message|>"), (200006, "<|content_model_end_sampling|>")];
        let added: serde_json::Map<String, serde_json::Value> = markers.into_iter()
            .map(|(id, content)| (id.to_string(), json!({"content":content}))).collect();
        std::fs::write(temp.path().join("tokenizer_config.json"), json!({"added_tokens_decoder":added}).to_string())?;
        let encoding = Arc::new(openai::chat::inkling2::InklingEncoding::from_snapshot(temp.path())?);
        let mut compiler = Compiler::with_vocab(&library, tokenizer.join("tokenizer.json"), 512, vec![257]);
        for strict_parameters in [false, true] {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
            let profile = ModelProfile::new("inkling-fixture", ModelEncoding::Inkling(encoding.clone()));
            let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(serde_json::Value::Null)),
                std::time::Duration::from_secs(25), openai::ConsoleHub::disabled(), profile);
            let mut function = json!({"name":"lookup", "strict":true});
            if strict_parameters {
                function["parameters"] = json!({"type":"object", "properties":{"x":{"type":"string", "enum":["a"]}},
                    "required":["x"], "additionalProperties":false});
            }
            let body = json!({"model":"inkling-fixture", "messages":[{"role":"user", "content":"Call lookup"}],
                "tool_choice":"required", "tools":[{"type":"function", "function":function}]});
            let task = tokio::spawn(async move { app.oneshot(Request::post("/v1/chat/completions")
                .header("content-type", "application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap() });
            let request = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv()).await?.context("API did not admit native schema request")?;
            let spec = request.constraint.as_ref().context("required Inkling tool has no native constraint")?;
            assert!(!spec.0.contains("allOf"));
            let wire = |args: &str| format!("<|message_model|>lookup<|content_invoke_tool_json|>{{\"name\":\"lookup\",\"args\":{args}}}<|end_message|>");
            let good = wire(if strict_parameters { r#"{"x":"a"}"# } else { "{}" });
            let mut valid = compiler.matcher(spec)?;
            for byte in good.bytes() { valid.accept(u32::from(byte))?; }
            assert!(valid.matcher.is_completed()?);
            let mut invalid_arguments = vec!["null", "[]"];
            if strict_parameters { invalid_arguments.extend([r#"{"x":"b"}"#, "{}", r#"{"x":"a","extra":true}"#]); }
            for args in invalid_arguments {
                let mut invalid = compiler.matcher(spec)?;
                assert!(wire(args).bytes().any(|byte| invalid.accept(u32::from(byte)).is_err()),
                    "native compiler accepted strict_parameters={strict_parameters} args={args}");
            }
            task.abort();
            let _ = task.await;
        }
        Ok(())
    }

    #[tokio::test]
    async fn kimi_xtml_constraints_use_native_string_tags() {
        use cuteafd_api::openai::{self, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
        use axum::{body::Body, http::Request};
        use serde_json::json;
        use tower::ServiceExt;
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        // SAFETY: the test retains this native DSO until all matchers are gone.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let temp = tempfile::tempdir().unwrap();
        let mut added = serde_json::Map::new();
        for (id, content) in [(163587,"<|open|>"),(163588,"<|close|>"),(163589,"<|sep|>"),(163586,"<|end_of_msg|>")] {
            added.insert(id.to_string(), json!({"content":content}));
        }
        std::fs::write(temp.path().join("tokenizer_config.json"), json!({"added_tokens_decoder":added}).to_string()).unwrap();
        std::fs::write(temp.path().join("generation_config.json"), json!({"eos_token_id":163586}).to_string()).unwrap();
        std::fs::write(temp.path().join("config.json"), json!({"model_type":"kimi_k3"}).to_string()).unwrap();
        let encoding = Arc::new(openai::chat::kimi::KimiEncoding::from_snapshot(temp.path()).unwrap());
        // Byte vocabulary makes every part of an XTML delimiter span tokens.
        let mut vocab = serde_json::Map::new();
        for ch in 32u8..127 { vocab.insert((ch as char).to_string(), json!(ch-32)); }
        vocab.insert("<eos>".into(), json!(95));
        let tokenizer = temp.path().join("tokenizer.json");
        std::fs::write(&tokenizer, json!({"version":"1.0", "added_tokens":[],
            "model":{"type":"WordLevel", "vocab":vocab, "unk_token":"?"}}).to_string()).unwrap();
        for thinking in [false, true] {
            for required in [false, true] {
                let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
                let profile = ModelProfile::new("kimi-fixture", ModelEncoding::Kimi(encoding.clone()));
                let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(serde_json::Value::Null)),
                    std::time::Duration::from_secs(25), cuteafd_api::openai::ConsoleHub::disabled(), profile);
                let body = json!({"model":"kimi-fixture", "messages":[{"role":"user","content":"Return JSON"}],
                    "enable_thinking":thinking, "tool_choice":if required {"required"} else {"auto"},
                    "tools":[{"type":"function","function":{"name":"lookup","strict":true,
                        "parameters":{"type":"object","properties":{"x":{"const":"a"}},"required":["x"],"additionalProperties":false}}}],
                    "response_format":{"type":"json_object"}});
                let task = tokio::spawn(async move { app.oneshot(Request::post("/v1/chat/completions")
                    .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap() });
                let request = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv()).await.unwrap().unwrap();
                let mut compiler = Compiler::with_vocab(&library, tokenizer.clone(), 96, vec![95]);
                let spec = request.constraint.as_ref().unwrap();
                let mut state = compiler.matcher(spec).unwrap();
                let prefix = if thinking {"reason<|close|>think<|sep|><|open|>response<|sep|>"} else {""};
                let wire = if required {
                    format!("{prefix}<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|><|open|>argument key=\"x\" type=\"string\"<|sep|>a<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>")
                } else { format!("{prefix}{{\"ok\":true}}<|close|>response<|sep|><|close|>message<|sep|>") };
                for (at, byte) in wire.bytes().enumerate() {
                    state.accept((byte-32) as u32).unwrap_or_else(|e| panic!("thinking={thinking} required={required} byte {at}: {e:#}"));
                }
                assert!(state.matcher.is_completed().unwrap());
                state.accept(95).unwrap();
                // Optional assisted tools may follow visible response text too.
                let calls = format!("{prefix}I will look it up.<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|><|open|>argument key=\"x\" type=\"string\"<|sep|>a<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>");
                let mut with_response = compiler.matcher(spec).unwrap();
                for byte in calls.bytes() { with_response.accept((byte-32) as u32).unwrap(); }
                assert!(with_response.matcher.is_completed().unwrap());
                with_response.accept(95).unwrap();
                // Schema remains active after the entire multi-token reasoning gate.
                let mut invalid = compiler.matcher(spec).unwrap();
                let bad = if required { wire.replace("<|sep|>a<|close|>", "<|sep|>b<|close|>") }
                    else { wire.replace("{\"ok\":true}", "not-json") };
                assert!(bad.bytes().any(|byte| invalid.accept((byte-32) as u32).is_err()));
                task.abort();
                let _ = task.await;
            }
        }
    }

    /// Muse's recipient turn under constraint, through the API's own request
    /// path and the checkpoint tokenizer: reasoning, commentary, a strict atem
    /// call (required) or a JSON answer, the stop token at completion, and the
    /// schema still enforced. Skips without the library or the snapshot.
    #[tokio::test]
    async fn muse_atem_constraints_drive_the_recipient_turn() {
        use cuteafd_api::openai::{self, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
        use axum::{body::Body, http::Request};
        use serde_json::json;
        use tower::ServiceExt;
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        let snapshots = std::path::Path::new(
            "/mnt/sparknest/hf-home/hub/models--meta-models--Muse-Spark-Open-816B-A42B/snapshots");
        let Some(Ok(snapshot)) = std::fs::read_dir(snapshots).ok().and_then(|mut entries| entries.next()) else {
            eprintln!("skipping: Muse snapshot absent");
            return;
        };
        let snapshot = snapshot.path();
        // SAFETY: the test retains this native DSO until all matchers are gone.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let encoding = Arc::new(openai::chat::muse::MuseEncoding::from_snapshot(&snapshot).unwrap());
        let tokenizer = cuteafd_loader_io::cached_tokenizer(&snapshot).unwrap();
        let encode = |text: &str| tokenizer.encode_ids(text).unwrap();
        for required in [false, true] {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
            let profile = ModelProfile::new("muse-fixture", ModelEncoding::Muse(encoding.clone()));
            let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(serde_json::Value::Null)),
                std::time::Duration::from_secs(25), cuteafd_api::openai::ConsoleHub::disabled(), profile);
            let body = json!({"model":"muse-fixture", "messages":[{"role":"user","content":"Weather? Answer in JSON."}],
                "tool_choice":if required {"required"} else {"auto"},
                "tools":[{"type":"function","function":{"name":"get_weather","strict":true,
                    "parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer","maximum":7}},
                        "required":["city","days"],"additionalProperties":false}}}],
                "response_format":{"type":"json_object"}});
            let task = tokio::spawn(async move { app.oneshot(Request::post("/v1/chat/completions")
                .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap() });
            let request = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv()).await.unwrap().unwrap();
            let mut compiler = Compiler::with_vocab(&library, snapshot.join("tokenizer.json"), 202048,
                encoding.tokens().eos.clone());
            let spec = request.constraint.as_ref().unwrap();
            let lead = " to=self<|message|>Think about it.<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|><|start|>assistant";
            let call = " to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n\
                <atem:parameter name=\"city\">台北</atem:parameter>\n<atem:parameter name=\"days\">3</atem:parameter>\n\
                </atem:invoke>\n</atem:function_calls>";
            let answer = " to=user<|message|>{\"ok\": true}";
            let mut run = |text: &str| -> Result<bool> {
                let mut state = compiler.matcher(spec)?;
                for token in encode(text) { if state.accept(token).is_err() { return Ok(false); } }
                let done = state.matcher.is_completed()?;
                if done { state.accept(200_008)?; }
                Ok(done)
            };
            assert!(run(&format!("{lead}{call}")).unwrap(), "required={required}: the call completes");
            assert_eq!(run(&format!("{lead}{answer}")).unwrap(), !required, "required={required}: a JSON answer");
            assert!(!run(&format!("{lead}{}", call.replace(">3<", ">9<"))).unwrap(), "schema maximum enforced");
            assert!(!run(&format!("{lead}{}", call.replace(">3<", ">three<"))).unwrap(), "integer type enforced");
            assert!(!run(&format!("{lead} to=user<|message|>not json")).unwrap(), "response format enforced");
            assert!(!run(&format!(" to=get_weather<|message|>{call}")).unwrap(), "reasoning comes first");
            task.abort();
            let _ = task.await;
        }
    }

    /// CPU constrained decoding uses the actual checkpoint tokenizer and native
    /// matcher mask. Every emitted call round-trips through the API's parser
    /// and validator, including required/named/parallel and triggered tools.
    #[tokio::test]
    async fn minimax_native_constraints_round_trip_schema_arguments() {
        use cuteafd_api::openai::{self, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
        use axum::{body::Body, http::Request};
        use serde_json::{json, Value};
        use tower::ServiceExt;
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else { return };
        let snapshot = std::path::Path::new("/mnt/sparknest/hf-home/hub/models--MiniMaxAI--MiniMax-M3.1-Flash/snapshots/54e4e69dfc452b1e94a426c24a4fdeeaa8e3ad5e");
        if !snapshot.exists() { return; }
        // SAFETY: the native DSO outlives its compiler, grammars and matchers.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let encoding = Arc::new(openai::chat::minimax::MiniMaxEncoding::from_snapshot(snapshot).unwrap());
        let tokenizer = cuteafd_loader_io::cached_tokenizer(snapshot).unwrap();
        let n = "]<]minimax[>[";
        let args = json!({"s":"001", "i":3, "f":1.25, "b":true, "cfg":{"code":"002"}, "rows":[1,2], "union":"007"});
        let schema = json!({"type":"object", "properties":{
            "s":{"type":"string"}, "i":{"anyOf":[{"type":"integer","maximum":7},{"type":"null"}]}, "f":{"type":"number"},
            "b":{"type":"boolean"}, "cfg":{"type":"object","properties":{"code":{"type":"string"}},"required":["code"],"additionalProperties":false},
            "rows":{"type":"array","items":{"type":"integer"}}, "union":{"type":["string","integer"]},
            "nil":{"type":"null"}}, "required":["s","i","f","b","cfg","rows","union"],"additionalProperties":false});
        let xml = format!("{n}<s>001{n}</s>{n}<i>3{n}</i>{n}<f>1.25{n}</f>{n}<b>true{n}</b>{n}<cfg>{n}<code>002{n}</code>{n}</cfg>{n}<rows>{n}<item>1{n}</item>{n}<item>2{n}</item>{n}</rows>{n}<union>007{n}</union>");
        for (choice, assisted, parallel, reasoning) in [
            (json!("required"), false, false, "<mm:think>Plan</mm:think>"),
            (json!({"type":"function","function":{"name":"lookup"}}), false, false, ""),
            (json!("auto"), true, true, "</mm:think>Checking."),
        ] {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
            let profile = ModelProfile::new("minimax-native", ModelEncoding::MiniMax(encoding.clone()));
            let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(Value::Null)),
                std::time::Duration::from_secs(25), openai::ConsoleHub::disabled(), profile);
            let body = json!({"model":"minimax-native","messages":[{"role":"user","content":"Look it up"}],
                "tool_choice":choice,"tool_decoding_assistance":assisted,"parallel_tool_calls":parallel,
                "tools":[{"type":"function","function":{"name":"lookup","strict":true,"parameters":schema}}]});
            let task = tokio::spawn(async move { app.oneshot(Request::post("/v1/chat/completions")
                .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap() });
            let request = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv()).await.unwrap().unwrap();
            let spec = request.constraint.as_ref().unwrap();
            assert!(spec.0.contains("minimax_tool_schema") && !spec.0.contains("style"));
            let invoke = format!("{n}<invoke name=\"lookup\">{xml}{n}</invoke>");
            let calls = if parallel { format!("{invoke}\n{invoke}") } else { invoke };
            let wire = format!("{reasoning}{n}<tool_call>\n{calls}\n{n}</tool_call>");
            let mut compiler = Compiler::with_vocab(&library, snapshot.join("tokenizer.json"), 200064, vec![200020]);
            let mut state = compiler.matcher(spec).unwrap();
            let mut generated = Vec::new();
            // Deterministic candidate logits: prefer the reference token if legal,
            // otherwise fail. This exercises exactly the serving mask/commit path.
            for token in tokenizer.encode_ids(&wire).unwrap() {
                if let Some(mask) = state.mask().unwrap() {
                    assert_ne!(mask[token as usize / 32] & (1 << (token % 32)), 0, "masked reference token {token}");
                }
                state.accept(token).unwrap();
                generated.push(token);
            }
            assert!(state.matcher.is_completed().unwrap());
            state.accept(200020).unwrap();
            let decoded = tokenizer.decode_ids(&generated, false).unwrap().text;
            assert_eq!(decoded, wire);
            let mut invalid = compiler.matcher(spec).unwrap();
            assert!(tokenizer.encode_ids(&wire.replace("<i>3", "<i>9")).unwrap().into_iter().any(|id| invalid.accept(id).is_err()));
            let mut wrong_name = compiler.matcher(spec).unwrap();
            assert!(tokenizer.encode_ids(&wire.replace("name=\"lookup\"", "name=\"other\"")).unwrap().into_iter().any(|id| wrong_name.accept(id).is_err()));
            request.events.send(Ok(openai::InferenceChunk::Ready { system_fingerprint:None,
                prompt_usage:openai::PromptUsage {prompt_tokens:10,prompt_cache_hit_tokens:0} })).unwrap();
            for ch in decoded.chars() {
                request.events.send(Ok(openai::InferenceChunk::Text {content:ch.to_string(),content_tokens:1})).unwrap();
            }
            request.events.send(Ok(openai::InferenceChunk::Finish {finish_reason:openai::InferenceFinishReason::Stop})).unwrap();
            let response = task.await.unwrap();
            let status = response.status();
            let bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
            assert_eq!(status, axum::http::StatusCode::OK, "{}", String::from_utf8_lossy(&bytes));
            let result: Value = serde_json::from_slice(&bytes).unwrap();
            let calls = result["choices"][0]["message"]["tool_calls"].as_array().unwrap();
            assert_eq!(calls.len(), if parallel {2} else {1});
            for call in calls {
                let value: Value = serde_json::from_str(call["function"]["arguments"].as_str().unwrap()).unwrap();
                assert_eq!(value, args);
                // HTTP success already passed the API strict JSON-schema validator.
            }
        }
    }

    /// Mistral: optional token-delimited `[THINK]` block, then an answer or back-to-back
    /// `[TOOL_CALLS]NAME[ARGS]{json}` calls closed by the JSON object, compiled natively.
    #[tokio::test]
    async fn mistral_constraints_compile_and_enforce_calls_natively() {
        use cuteafd_api::openai::{self, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
        use axum::{body::Body, http::Request};
        use serde_json::json;
        use tower::ServiceExt;
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        // SAFETY: the test retains this native DSO until all matchers are gone.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let temp = tempfile::tempdir().unwrap();
        // Byte vocabulary (ids 0..95 for ASCII 32..126) plus the Mistral control tokens.
        let specials = [(95, "</s>"), (96, "[THINK]"), (97, "[/THINK]"), (98, "[TOOL_CALLS]"), (99, "[ARGS]"),
            (100, "[INST]"), (101, "[/INST]"), (102, "[AVAILABLE_TOOLS]"), (103, "[/AVAILABLE_TOOLS]"),
            (104, "[TOOL_RESULTS]"), (105, "[/TOOL_RESULTS]"), (106, "[SYSTEM_PROMPT]"), (107, "[/SYSTEM_PROMPT]"),
            (108, "[MODEL_SETTINGS]"), (109, "[/MODEL_SETTINGS]"), (110, "<s>")];
        let mut vocab = serde_json::Map::new();
        for ch in 32u8..127 { vocab.insert((ch as char).to_string(), json!(ch - 32)); }
        let added: Vec<_> = specials.iter().map(|(id, content)| json!({"id": id, "content": content, "special": true,
            "single_word": false, "lstrip": false, "rstrip": false, "normalized": false})).collect();
        let tokenizer = temp.path().join("tokenizer.json");
        std::fs::write(&tokenizer, json!({"version":"1.0", "added_tokens": added,
            "model":{"type":"WordLevel", "vocab":vocab, "unk_token":"?"}}).to_string()).unwrap();
        std::fs::write(temp.path().join("tokenizer_config.json"), json!({"bos_token":"<s>","eos_token":"</s>"}).to_string()).unwrap();
        std::fs::write(temp.path().join("generation_config.json"), json!({"eos_token_id":95}).to_string()).unwrap();
        std::fs::write(temp.path().join("chat_template.jinja"), cuteafd_api::openai::chat::mistral::TEMPLATE_FOR_TESTS).unwrap();
        let encoding = Arc::new(openai::chat::mistral::MistralEncoding::from_snapshot(temp.path()).unwrap());
        let token = |text: &str| -> Vec<u32> {
            let mut out = Vec::new();
            let mut rest = text;
            while !rest.is_empty() {
                if let Some((id, content)) = specials.iter().find(|(_, content)| rest.starts_with(content)) {
                    out.push(*id); rest = &rest[content.len()..];
                } else {
                    out.push(u32::from(rest.as_bytes()[0] - 32)); rest = &rest[1..];
                }
            }
            out
        };
        for required in [false, true] {
            let (tx, mut rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
            let profile = ModelProfile::new("mistral-fixture", ModelEncoding::Mistral(encoding.clone()));
            let app = openai::router_for_model(tx, NativeLimits::default(), Arc::new(std::sync::Mutex::new(serde_json::Value::Null)),
                std::time::Duration::from_secs(25), cuteafd_api::openai::ConsoleHub::disabled(), profile);
            let body = json!({"model":"mistral-fixture", "messages":[{"role":"user","content":"Look it up"}],
                "tool_choice": if required {"required"} else {"auto"},
                "tools":[{"type":"function","function":{"name":"lookup","strict":true,
                    "parameters":{"type":"object","properties":{"x":{"const":"a"}},"required":["x"],"additionalProperties":false}}}]});
            let task = tokio::spawn(async move { app.oneshot(Request::post("/v1/chat/completions")
                .header("content-type","application/json").body(Body::from(body.to_string())).unwrap()).await.unwrap() });
            let request = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv()).await.unwrap().unwrap();
            assert!(request.prompt.ends_with("[/INST]"), "{}", request.prompt);
            assert!(request.stop_token_ids.contains(&95) && !request.stop_token_ids.contains(&98));
            let mut compiler = Compiler::with_vocab(&library, tokenizer.clone(), 111, vec![95]);
            let spec = request.constraint.as_ref().expect("strict tools are constrained");
            for wire in ["[THINK]plan[/THINK][TOOL_CALLS]lookup[ARGS]{\"x\": \"a\"}[TOOL_CALLS]lookup[ARGS]{\"x\": \"a\"}",
                "[TOOL_CALLS]lookup[ARGS]{\"x\": \"a\"}"] {
                let mut state = compiler.matcher(spec).unwrap();
                for (at, id) in token(wire).into_iter().enumerate() {
                    state.accept(id).unwrap_or_else(|e| panic!("required={required} {wire} token {at}: {e:#}"));
                }
                state.accept(95).unwrap();
                assert!(state.terminated());
            }
            // Arguments stay schema-checked; plain answers only pass when calls are optional.
            let mut invalid = compiler.matcher(spec).unwrap();
            assert!(token("[TOOL_CALLS]lookup[ARGS]{\"x\": \"b\"}").into_iter().any(|id| invalid.accept(id).is_err()));
            let mut plain = compiler.matcher(spec).unwrap();
            let plain_ok = token("[THINK]p[/THINK]Done.").into_iter().all(|id| plain.accept(id).is_ok())
                && plain.accept(95).is_ok();
            assert_eq!(plain_ok, !required);
            task.abort();
            let _ = task.await;
        }
    }

    /// Hy4 & Hy4-flash: every XML structural tag emits its explicit added-token
    /// ID so XGrammar refuses BPE-spelled XML tags across `named`, `required`,
    /// `auto` (with `tool_decoding_assistance` or `strict` tools), `no_think`,
    /// and `auto` + `response_format=json_object`, and adversarial Turn-1 traces
    /// achieve 100% Turn-2 prefix match through `Hy4Encoding`.
    #[tokio::test]
    async fn hy4_native_constraints_enforce_token_ids_and_preserve_turn2_prefix() {
        use axum::{body::Body, http::Request};
        use cuteafd_api::openai::{self, chat::hy4_flash, ModelEncoding, ModelProfile, NativeLimits, NativeRequest};
        use serde_json::{json, Value};
        use tower::ServiceExt;

        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        let hf_home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("/mnt/sparknest/hf-home"));
        let snapshots = [
            (
                "hy4-exl3",
                hf_home.join("hub/models--wrldsuksgo2mars--Hy4-EXL3-K4-MC/snapshots/67346c4bdee2d8694606b4b4db9a96442e8667b7"),
            ),
            (
                "hy4.1-flash-fitq2",
                hf_home.join("hub/models--wrldsuksgo2mars--Hy4.1-flash-FITQ2-4bpw/snapshots/7d8bc1ba62b9ca38286f9c8467dc73ff64d5e779"),
            ),
        ];
        if !snapshots.iter().any(|(_, s)| s.exists()) {
            eprintln!("skipping: Hy4 snapshots not present under {}", hf_home.display());
            return;
        }
        // SAFETY: the native DSO outlives its compiler, grammars and matchers.
        let library = unsafe { NativeLibrary::load(path).unwrap() };

        let mask_allowed = |mask: &[u32], vocab: usize| -> Vec<u32> {
            let mut ids = Vec::new();
            for (w_idx, &word) in mask.iter().enumerate() {
                if word == 0 {
                    continue;
                }
                for bit in 0..32usize {
                    if (word & (1u32 << bit)) != 0 {
                        let id = w_idx * 32 + bit;
                        if id < vocab {
                            ids.push(id as u32);
                        }
                    }
                }
            }
            ids
        };
        let is_allowed = |mask: &[u32], id: u32| (mask[id as usize / 32] & (1u32 << (id % 32))) != 0;

        // Fork `matcher` and attempt to drive `tokens` step by step.
        // Returns `Some(step)` at the first token blocked by the bitmask/matcher,
        // or `None` if the grammar allowed the entire token sequence to complete.
        let try_accept_sequence =
            |matcher: &Matcher<'_>, vocab: usize, tokens: &[u32]| -> Option<usize> {
                let mut fork = matcher.fork().unwrap();
                let mut buf = vec![0u32; vocab.div_ceil(32)];
                for (step, &tok) in tokens.iter().enumerate() {
                    let needs_mask = fork.fill_bitmask(&mut buf).unwrap();
                    if needs_mask && !is_allowed(&buf, tok) {
                        assert!(!fork.accept_token(tok).unwrap(), "bitmask and accept_token disagreed on {tok}");
                        return Some(step);
                    }
                    if !fork.accept_token(tok).unwrap() {
                        return Some(step);
                    }
                }
                None
            };

        // Build multiple multi-token BPE spellings of `tag_text` (none using the single
        // added token): split after `<`, split after first 2 chars (`<t`/`</`/`<a`),
        // and character-by-character ASCII pieces.
        let spelled_variants =
            |tokenizer: &cuteafd_loader_io::LoadedTokenizer, tag_text: &str, canonical: u32| -> Vec<(&'static str, Vec<u32>)> {
                let mut split1 = tokenizer.encode_ids(&tag_text[..1]).unwrap();
                split1.extend(tokenizer.encode_ids(&tag_text[1..]).unwrap());
                let mut split2 = tokenizer.encode_ids(&tag_text[..2]).unwrap();
                split2.extend(tokenizer.encode_ids(&tag_text[2..]).unwrap());
                let mut chars = Vec::new();
                for ch in tag_text.chars() {
                    chars.extend(tokenizer.encode_ids(&ch.to_string()).unwrap());
                }
                let variants = vec![("split-<", split1), ("split-2", split2), ("chars", chars)];
                for (kind, seq) in &variants {
                    assert!(seq.len() > 1, "{tag_text}/{kind}: expected multi-token BPE spelling");
                    assert!(
                        !seq.contains(&canonical),
                        "{tag_text}/{kind}: BPE spelling must not contain canonical token {canonical}"
                    );
                    assert_eq!(
                        tokenizer.decode_ids(seq, false).unwrap().text,
                        tag_text,
                        "{tag_text}/{kind}: decoded BPE spelling mismatch"
                    );
                }
                variants
            };

        #[derive(Clone, Copy)]
        enum Step<'a> {
            Text(&'a str),
            ThinkClose,
            XmlTag { canonical: u32, text: &'static str },
        }

        let weather_tool = json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"]
                }
            }
        });
        let strict_weather_tool = json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Current weather for a city.",
                "strict": true,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}
                    },
                    "required": ["city"],
                    "additionalProperties": false
                }
            }
        });
        let ping_tool = json!({
            "type": "function",
            "function": {
                "name": "ping",
                "description": "Zero-argument health check.",
                "parameters": {"type": "object", "properties": {}}
            }
        });

        let mut snapshots_tested = 0usize;
        for (label, snapshot) in &snapshots {
            if !snapshot.exists() {
                continue;
            }
            snapshots_tested += 1;
            let encoding = Arc::new(hy4_flash::Hy4Encoding::from_snapshot(snapshot).unwrap());
            let ids = encoding.tokens().clone();
            let t = ids.tools;
            assert_eq!(ids.eos, vec![120_025], "{label}");
            assert_eq!(ids.think_close, 120_030, "{label}");
            assert_eq!(t.tool_calls, [120_035, 120_036], "{label}");
            assert_eq!(t.tool_call, [120_033, 120_034], "{label}");
            assert_eq!(t.arg_key, [120_040, 120_041], "{label}");
            assert_eq!(t.arg_value, [120_042, 120_043], "{label}");

            let tokenizer = cuteafd_loader_io::cached_tokenizer(snapshot).unwrap();
            let vocab = 120_832usize;
            let mut compiler = Compiler::with_vocab(&library, snapshot.join("tokenizer.json"), vocab, ids.eos.clone());

            // Known BPE-split XML prefix tokens in Hy4's tokenizer.
            assert_eq!(tokenizer.encode_ids("<").unwrap(), vec![27], "{label}");
            assert_eq!(tokenizer.encode_ids("<t").unwrap(), vec![93_936], "{label}");
            assert_eq!(tokenizer.encode_ids("</").unwrap(), vec![358], "{label}");
            assert_eq!(tokenizer.encode_ids("<a").unwrap(), vec![24_011], "{label}");

            let spelled_close = spelled_variants(&tokenizer, hy4_flash::THINK_CLOSE, ids.think_close);
            let spelled_calls_open = spelled_variants(&tokenizer, hy4_flash::TOOL_CALLS_OPEN, t.tool_calls[0]);
            let spelled_call_open = spelled_variants(&tokenizer, hy4_flash::TOOL_CALL_OPEN, t.tool_call[0]);

            let calls_open = Step::XmlTag { canonical: t.tool_calls[0], text: hy4_flash::TOOL_CALLS_OPEN };
            let calls_close = Step::XmlTag { canonical: t.tool_calls[1], text: hy4_flash::TOOL_CALLS_CLOSE };
            let call_open = Step::XmlTag { canonical: t.tool_call[0], text: hy4_flash::TOOL_CALL_OPEN };
            let call_close = Step::XmlTag { canonical: t.tool_call[1], text: hy4_flash::TOOL_CALL_CLOSE };
            let key_open = Step::XmlTag { canonical: t.arg_key[0], text: hy4_flash::ARG_KEY_OPEN };
            let key_close = Step::XmlTag { canonical: t.arg_key[1], text: hy4_flash::ARG_KEY_CLOSE };
            let val_open = Step::XmlTag { canonical: t.arg_value[0], text: hy4_flash::ARG_VALUE_OPEN };
            let val_close = Step::XmlTag { canonical: t.arg_value[1], text: hy4_flash::ARG_VALUE_CLOSE };

            let assert_openers_refused =
                |matcher: &Matcher<'_>, ctx: &str, must_reject_at_first_token: bool| {
                    for (tag_name, variants) in [
                        (hy4_flash::TOOL_CALLS_OPEN, &spelled_calls_open),
                        (hy4_flash::TOOL_CALL_OPEN, &spelled_call_open),
                    ] {
                        for (kind, seq) in variants {
                            let rejected_at = try_accept_sequence(matcher, vocab, seq);
                            assert!(
                                rejected_at.is_some(),
                                "{ctx}: grammar allowed BPE-spelled {tag_name} ({kind}: {seq:?}) to complete"
                            );
                            if must_reject_at_first_token {
                                assert_eq!(
                                    rejected_at,
                                    Some(0),
                                    "{ctx}: {tag_name} ({kind}) must be rejected at token 0"
                                );
                            }
                        }
                    }
                    assert_eq!(
                        try_accept_sequence(matcher, vocab, &[t.tool_call[0]]),
                        Some(0),
                        "{ctx}: stray <tool_call:opensource> token ({}) must be refused",
                        t.tool_call[0]
                    );
                };

            let spawn_request = |req_body: &Value| {
                let (tx, rx) = tokio::sync::mpsc::channel::<NativeRequest>(1);
                let profile = ModelProfile::new(*label, ModelEncoding::Hy4Flash(encoding.clone()));
                let app = openai::router_for_model(
                    tx,
                    NativeLimits::default(),
                    Arc::new(std::sync::Mutex::new(Value::Null)),
                    std::time::Duration::from_secs(25),
                    openai::ConsoleHub::disabled(),
                    profile,
                );
                let body_str = req_body.to_string();
                let task = tokio::spawn(async move {
                    app.oneshot(
                        Request::post("/v1/chat/completions")
                            .header("content-type", "application/json")
                            .body(Body::from(body_str))
                            .unwrap(),
                    )
                    .await
                    .unwrap()
                });
                (rx, task)
            };

            // Scenarios covering every Hy4 constraint composition:
            // 1. named tool_choice + thinking (matches baseline.rs template audit),
            // 2. parallel required + thinking (two calls including zero-arg ping),
            // 3. auto + tool_decoding_assistance (prose with "a < b" and "</x>" + tool call),
            // 4. auto + strict tool (assistance=false, prose with "a < b" and "</x>" + tool call),
            // 5. no_think + required,
            // 6. auto + response_format=json_object (both tool-call and JSON-object branches).
            struct Scenario<'a> {
                case: &'static str,
                req_body: Value,
                steps: Vec<Step<'a>>,
                required: bool,
                parallel: bool,
                thinking: bool,
                is_auto_free_text: bool,
                is_json_object: bool,
            }

            let scenarios = [
                Scenario {
                    case: "named-thinking",
                    req_body: json!({
                        "model": label,
                        "messages": [{"role": "user", "content": "What is the weather in Paris right now? Use the get_weather tool."}],
                        "tools": [weather_tool.clone()],
                        "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
                        "parallel_tool_calls": false,
                        "thinking": {"type": "enabled"},
                        "reasoning_effort": "low"
                    }),
                    steps: vec![
                        Step::Text("I should call get_weather for Paris."),
                        Step::ThinkClose,
                        calls_open,
                        call_open,
                        Step::Text("get_weather"),
                        key_open, Step::Text("city"), key_close,
                        val_open, Step::Text("Paris"), val_close,
                        key_open, Step::Text("unit"), key_close,
                        val_open, Step::Text("celsius"), val_close,
                        call_close,
                        calls_close,
                    ],
                    required: true,
                    parallel: false,
                    thinking: true,
                    is_auto_free_text: false,
                    is_json_object: false,
                },
                Scenario {
                    case: "parallel-required",
                    req_body: json!({
                        "model": label,
                        "messages": [{"role": "user", "content": "Check Paris weather and ping."}],
                        "tools": [weather_tool.clone(), ping_tool.clone()],
                        "tool_choice": "required",
                        "parallel_tool_calls": true,
                        "thinking": {"type": "enabled"},
                        "reasoning_effort": "high"
                    }),
                    steps: vec![
                        Step::Text("Calling both tools."),
                        Step::ThinkClose,
                        calls_open,
                        call_open,
                        Step::Text("get_weather"),
                        key_open, Step::Text("city"), key_close,
                        val_open, Step::Text("Paris"), val_close,
                        call_close,
                        call_open,
                        Step::Text("ping"),
                        call_close,
                        calls_close,
                    ],
                    required: true,
                    parallel: true,
                    thinking: true,
                    is_auto_free_text: false,
                    is_json_object: false,
                },
                Scenario {
                    case: "auto-assisted",
                    req_body: json!({
                        "model": label,
                        "messages": [{"role": "user", "content": "Check Paris weather."}],
                        "tools": [weather_tool.clone()],
                        "tool_choice": "auto",
                        "parallel_tool_calls": false,
                        "tool_decoding_assistance": true,
                        "thinking": {"type": "enabled"},
                        "reasoning_effort": "high"
                    }),
                    steps: vec![
                        Step::Text("Need weather."),
                        Step::ThinkClose,
                        Step::Text("Checking now: a < b and </x>. "),
                        calls_open,
                        call_open,
                        Step::Text("get_weather"),
                        key_open, Step::Text("city"), key_close,
                        val_open, Step::Text("Paris"), val_close,
                        call_close,
                        calls_close,
                    ],
                    required: false,
                    parallel: false,
                    thinking: true,
                    is_auto_free_text: true,
                    is_json_object: false,
                },
                Scenario {
                    case: "auto-strict",
                    req_body: json!({
                        "model": label,
                        "messages": [{"role": "user", "content": "Check Paris weather."}],
                        "tools": [strict_weather_tool.clone()],
                        "tool_choice": "auto",
                        "parallel_tool_calls": false,
                        "tool_decoding_assistance": false,
                        "thinking": {"type": "enabled"},
                        "reasoning_effort": "high"
                    }),
                    steps: vec![
                        Step::Text("Need strict weather call."),
                        Step::ThinkClose,
                        Step::Text("Checking (a < b, </x>). "),
                        calls_open,
                        call_open,
                        Step::Text("get_weather"),
                        key_open, Step::Text("city"), key_close,
                        val_open, Step::Text("Paris"), val_close,
                        call_close,
                        calls_close,
                    ],
                    required: false,
                    parallel: false,
                    thinking: true,
                    is_auto_free_text: true,
                    is_json_object: false,
                },
                Scenario {
                    case: "no-think-required",
                    req_body: json!({
                        "model": label,
                        "messages": [{"role": "user", "content": "Weather in Paris?"}],
                        "tools": [weather_tool.clone()],
                        "tool_choice": "required",
                        "parallel_tool_calls": false,
                        "thinking": {"type": "disabled"}
                    }),
                    steps: vec![
                        calls_open,
                        call_open,
                        Step::Text("get_weather"),
                        key_open, Step::Text("city"), key_close,
                        val_open, Step::Text("Paris"), val_close,
                        call_close,
                        calls_close,
                    ],
                    required: true,
                    parallel: false,
                    thinking: false,
                    is_auto_free_text: false,
                    is_json_object: false,
                },
                Scenario {
                    case: "auto-json-object",
                    req_body: json!({
                        "model": label,
                        "messages": [{"role": "user", "content": "Weather in Paris? Reply in JSON or call get_weather."}],
                        "tools": [weather_tool.clone()],
                        "tool_choice": "auto",
                        "parallel_tool_calls": false,
                        "response_format": {"type": "json_object"},
                        "thinking": {"type": "enabled"},
                        "reasoning_effort": "high"
                    }),
                    steps: vec![
                        Step::Text("Need weather before returning JSON."),
                        Step::ThinkClose,
                        calls_open,
                        call_open,
                        Step::Text("get_weather"),
                        key_open, Step::Text("city"), key_close,
                        val_open, Step::Text("Paris"), val_close,
                        call_close,
                        calls_close,
                    ],
                    required: false,
                    parallel: false,
                    thinking: true,
                    is_auto_free_text: false,
                    is_json_object: true,
                },
            ];

            for sc in &scenarios {
                let ctx = format!("{label}/{}", sc.case);
                let (mut rx, task) = spawn_request(&sc.req_body);
                let request = tokio::time::timeout(std::time::Duration::from_secs(30), rx.recv())
                    .await
                    .unwrap()
                    .unwrap();
                let spec = request.constraint.as_ref().expect("Hy4 request must be constrained");
                let mut state = compiler.matcher(spec).unwrap();
                let turn1_prompt_ids = tokenizer.encode_ids(&request.prompt).unwrap();

                // Adversarial Turn-1 driver: at every XML tag boundary, attempt every BPE-spelled
                // form first and choose spelled pieces whenever the bitmask allows a spelled tag
                // to complete; only fall back to the canonical added token when the grammar blocks
                // every spelled form.
                let mut emitted_ids: Vec<u32> = Vec::new();
                let mut prev: Option<u32> = None;
                let mut in_calls = false;
                let mut in_value = false;
                let mut spelled_escapes: Vec<String> = Vec::new();
                let mut expected_wire = String::new();
                let mut step_masks: Vec<Option<Vec<u32>>> = Vec::new();

                for &step in &sc.steps {
                    match step {
                        Step::Text(text) => {
                            expected_wire.push_str(text);
                            let toks = tokenizer.encode_ids(text).unwrap();
                            for tok in toks {
                                let mask = state.mask().unwrap().map(|m| m.to_vec());
                                if let Some(ref m) = mask {
                                    assert!(is_allowed(m, tok), "{ctx}: text token {tok} ({text:?}) masked out");
                                }
                                // A value is free text: it may hold a '<', only no whole marker.
                                if in_calls && !in_value {
                                    if let Some(ref m) = mask {
                                        assert!(!is_allowed(m, 27), "{ctx}: raw '<'(27) allowed inside calls");
                                        assert!(!is_allowed(m, 358), "{ctx}: raw '</'(358) allowed inside calls");
                                        assert!(!is_allowed(m, 24_011), "{ctx}: raw '<a'(24011) allowed inside calls");
                                        assert!(!is_allowed(m, 93_936), "{ctx}: raw '<t'(93936) allowed inside calls");
                                    }
                                }
                                step_masks.push(mask);
                                state.accept(tok).unwrap();
                                emitted_ids.push(tok);
                                prev = Some(tok);
                            }
                        }
                        Step::ThinkClose => {
                            for (kind, spelling) in &spelled_close {
                                assert_eq!(
                                    try_accept_sequence(&state.matcher, vocab, spelling),
                                    Some(spelling.len() - 1),
                                    "{ctx}: spelled reasoning close {kind} {spelling:?}"
                                );
                            }
                            eprintln!("{ctx}: three spelled reasoning closes refused at completion");
                            expected_wire.push_str(hy4_flash::THINK_CLOSE);
                            let mask = state.mask().unwrap().map(|m| m.to_vec());
                            if let Some(ref m) = mask {
                                assert!(is_allowed(m, ids.think_close), "{ctx}: think_close masked out");
                            }
                            step_masks.push(mask);
                            state.accept(ids.think_close).unwrap();
                            emitted_ids.push(ids.think_close);
                            prev = Some(ids.think_close);

                            // Immediately after </think:opensource>, verify spelled openers and
                            // stray <tool_call:opensource> are refused in every mode.
                            assert_openers_refused(&state.matcher, &format!("{ctx}@post-think"), !sc.is_auto_free_text);
                        }
                        Step::XmlTag { canonical, text } => {
                            expected_wire.push_str(text);
                            let variants = spelled_variants(&tokenizer, text, canonical);

                            // Probe both openers right before <tool_calls:opensource> (including
                            // after prose in auto modes).
                            if canonical == t.tool_calls[0] {
                                assert_openers_refused(
                                    &state.matcher,
                                    &format!("{ctx}@before-calls-open"),
                                    !sc.is_auto_free_text,
                                );
                            }

                            // Adversarially try every spelled form of this tag; emit spelled pieces
                            // if the grammar ever lets a spelled tag complete.
                            let mut chosen_spelled: Option<(&'static str, Vec<u32>)> = None;
                            for (kind, seq) in &variants {
                                if try_accept_sequence(&state.matcher, vocab, seq).is_none() {
                                    chosen_spelled = Some((*kind, seq.clone()));
                                    break;
                                }
                            }
                            if let Some((kind, seq)) = chosen_spelled {
                                spelled_escapes.push(format!("{text} ({kind}: {seq:?})"));
                                for tok in seq {
                                    let mask = state.mask().unwrap().map(|m| m.to_vec());
                                    step_masks.push(mask);
                                    state.accept(tok).unwrap();
                                    emitted_ids.push(tok);
                                    prev = Some(tok);
                                }
                                continue;
                            }

                            let mask = state.mask().unwrap().map(|m| m.to_vec());
                            if let Some(ref m) = mask {
                                assert!(is_allowed(m, canonical), "{ctx}: canonical tag {text} ({canonical}) masked out");
                            }

                            // Exact boundary mask assertions.
                            if sc.required && ((sc.thinking && prev == Some(ids.think_close)) || (!sc.thinking && prev.is_none())) {
                                let m = mask.as_deref().expect("required tool_calls open must mask");
                                assert_eq!(
                                    mask_allowed(m, vocab),
                                    vec![t.tool_calls[0]],
                                    "{ctx}: required tool_calls open must allow ONLY 120035"
                                );
                            }
                            if sc.is_auto_free_text && canonical == t.tool_calls[0] {
                                let m = mask.as_deref().expect("auto mode must mask");
                                assert!(is_allowed(m, t.tool_calls[0]), "{ctx}: 120035 must be allowed in auto mode");
                                assert!(!is_allowed(m, t.tool_call[0]), "{ctx}: stray 120033 must be excluded in auto mode");
                            }
                            if sc.is_json_object && canonical == t.tool_calls[0] {
                                let m = mask.as_deref().expect("json_object+tools must mask");
                                assert!(is_allowed(m, t.tool_calls[0]), "{ctx}: 120035 must be allowed in json_object+tools");
                                assert!(!is_allowed(m, 27) && !is_allowed(m, 93_936), "{ctx}: '<'/'<t' must be refused in json_object+tools");
                            }
                            if prev == Some(t.tool_calls[0]) {
                                let m = mask.as_deref().expect("tool_call open must mask");
                                assert_eq!(mask_allowed(m, vocab), vec![t.tool_call[0]], "{ctx}: only 120033 after 120035");
                            }
                            if prev == Some(t.arg_key[1]) {
                                let m = mask.as_deref().expect("arg_value open must mask");
                                assert_eq!(mask_allowed(m, vocab), vec![t.arg_value[0]], "{ctx}: only 120042 after 120041");
                            }
                            if prev == Some(t.arg_value[1]) {
                                let m = mask.as_deref().expect("post arg_value must mask");
                                assert_eq!(
                                    mask_allowed(m, vocab),
                                    vec![t.tool_call[1], t.arg_key[0]],
                                    "{ctx}: only 120034 or 120040 after 120043"
                                );
                            }
                            if prev == Some(t.tool_call[1]) {
                                let m = mask.as_deref().expect("post tool_call must mask");
                                let expected = if sc.parallel {
                                    vec![t.tool_call[0], t.tool_calls[1]]
                                } else {
                                    vec![t.tool_calls[1]]
                                };
                                assert_eq!(mask_allowed(m, vocab), expected, "{ctx}: post 120034 mask");
                                if !sc.parallel {
                                    assert_eq!(
                                        try_accept_sequence(&state.matcher, vocab, &[t.tool_call[0]]),
                                        Some(0),
                                        "{ctx}: parallel_tool_calls=false must refuse a second 120033"
                                    );
                                    for (kind, seq) in &spelled_call_open {
                                        assert_eq!(
                                            try_accept_sequence(&state.matcher, vocab, seq),
                                            Some(0),
                                            "{ctx}: parallel_tool_calls=false must refuse spelled second call ({kind})"
                                        );
                                    }
                                }
                            }
                            if in_calls && !in_value {
                                if let Some(ref m) = mask {
                                    assert!(!is_allowed(m, 27), "{ctx}: raw '<'(27) allowed inside calls before {text}");
                                    assert!(!is_allowed(m, 358), "{ctx}: raw '</'(358) allowed inside calls before {text}");
                                    assert!(!is_allowed(m, 24_011), "{ctx}: raw '<a'(24011) allowed inside calls before {text}");
                                    assert!(!is_allowed(m, 93_936), "{ctx}: raw '<t'(93936) allowed inside calls before {text}");
                                }
                            }

                            step_masks.push(mask);
                            state.accept(canonical).unwrap();
                            emitted_ids.push(canonical);
                            if canonical == t.tool_calls[0] {
                                in_calls = true;
                            }
                            in_value = canonical == t.arg_value[0];
                            // Right after <tool_call:opensource>, verify an undeclared tool name is refused.
                            if canonical == t.tool_call[0] {
                                let undeclared = tokenizer.encode_ids("delete_all").unwrap();
                                assert!(
                                    try_accept_sequence(&state.matcher, vocab, &undeclared).is_some(),
                                    "{ctx}: undeclared tool name 'delete_all' must be refused"
                                );
                            }
                            prev = Some(canonical);
                        }
                    }
                }

                assert!(
                    spelled_escapes.is_empty(),
                    "{ctx}: adversarial driver escaped into BPE-spelled XML tags: {spelled_escapes:?}"
                );
                assert!(state.matcher.is_completed().unwrap(), "{ctx}: grammar should be completed");
                let eos_mask = state.mask().unwrap().expect("completed grammar masks to EOS");
                assert_eq!(mask_allowed(eos_mask, vocab), ids.eos, "{ctx}: only EOS after 120036");
                state.accept(ids.eos[0]).unwrap();
                assert!(state.terminated());

                // Verify batch speculative verification masks agree with step-by-step masks.
                if sc.is_auto_free_text {
                    let mut fork_state = compiler.matcher(spec).unwrap();
                    fork_state.accept(emitted_ids[0]).unwrap();
                    let batch_masks = fork_state.prepare_verification_masks(&emitted_ids).unwrap();
                    assert_eq!(batch_masks.len(), emitted_ids.len());
                    for row in 0..emitted_ids.len() - 1 {
                        assert_eq!(
                            batch_masks[row],
                            step_masks[row + 1],
                            "{ctx}: verification mask mismatch at row {row}"
                        );
                    }
                }

                // Replay the actual adversarial Turn-1 token stream through the real API response
                // pipeline and verify Turn-2 re-rendering achieves 100% prefix match (0 divergence).
                let decoded = tokenizer.decode_ids(&emitted_ids, false).unwrap().text;
                assert_eq!(decoded, expected_wire, "{ctx}");
                request
                    .events
                    .send(Ok(openai::InferenceChunk::Ready {
                        system_fingerprint: None,
                        prompt_usage: openai::PromptUsage {
                            prompt_tokens: turn1_prompt_ids.len(),
                            prompt_cache_hit_tokens: 0,
                        },
                    }))
                    .unwrap();
                for ch in decoded.chars() {
                    request
                        .events
                        .send(Ok(openai::InferenceChunk::Text {
                            content: ch.to_string(),
                            content_tokens: 1,
                        }))
                        .unwrap();
                }
                request
                    .events
                    .send(Ok(openai::InferenceChunk::Finish {
                        finish_reason: openai::InferenceFinishReason::Stop,
                    }))
                    .unwrap();

                let response = task.await.unwrap();
                assert_eq!(response.status(), axum::http::StatusCode::OK, "{ctx}");
                let resp_bytes = axum::body::to_bytes(response.into_body(), 1 << 20).await.unwrap();
                let resp_json: Value = serde_json::from_slice(&resp_bytes).unwrap();
                let msg = &resp_json["choices"][0]["message"];
                let parsed_calls = msg["tool_calls"].as_array().expect("parsed tool_calls");
                assert_eq!(parsed_calls.len(), if sc.parallel { 2 } else { 1 }, "{ctx}");

                // Build Turn-2 history exactly as baseline.rs does and re-render via Hy4Encoding.
                let mut turn2_messages = sc.req_body["messages"].as_array().unwrap().clone();
                turn2_messages.push(json!({
                    "role": "assistant",
                    "content": msg["content"].as_str().unwrap_or(""),
                    "reasoning_content": msg["reasoning_content"].as_str().unwrap_or(""),
                    "tool_calls": parsed_calls,
                }));
                for call in parsed_calls {
                    turn2_messages.push(json!({
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": "{\"ok\": true}"
                    }));
                }
                let mut turn2_body = sc.req_body.clone();
                turn2_body["messages"] = Value::Array(turn2_messages);
                let tool_names: Vec<String> = sc.req_body["tools"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|t| t["function"]["name"].as_str().unwrap().to_owned())
                    .collect();
                let turn2_prompt = encoding
                    .render(&turn2_body, &hy4_flash::Hy4PromptOptions { tool_names })
                    .unwrap();
                let turn2_ids = tokenizer.encode_ids(&turn2_prompt).unwrap();

                let mut turn1_full = turn1_prompt_ids.clone();
                turn1_full.extend_from_slice(&emitted_ids);
                turn1_full.push(ids.eos[0]);
                let common = turn1_full.iter().zip(&turn2_ids).take_while(|(a, b)| a == b).count();
                assert_eq!(
                    common,
                    turn1_full.len(),
                    "{ctx}: Turn-2 re-render diverged at token {common} of {}",
                    turn1_full.len()
                );
                eprintln!(
                    "hy4-native-proof {ctx}: spelled tags refused (0 escapes), Turn-2 prefix {common}/{} (100%)",
                    turn1_full.len()
                );

                // In auto free-text modes, also confirm plain prose containing "a < b" and "</x>"
                // completes cleanly without any tool call while still refusing spelled openers.
                if sc.is_auto_free_text {
                    let mut plain = compiler.matcher(spec).unwrap();
                    for tok in tokenizer.encode_ids("No tool needed.").unwrap() {
                        plain.accept(tok).unwrap();
                    }
                    plain.accept(ids.think_close).unwrap();
                    assert_openers_refused(&plain.matcher, &format!("{ctx}@plain-post-think"), false);
                    for tok in tokenizer.encode_ids("It is sunny: a < b and </x> work fine.").unwrap() {
                        plain.accept(tok).unwrap();
                    }
                    assert_openers_refused(&plain.matcher, &format!("{ctx}@plain-after-prose"), false);
                    assert!(plain.matcher.is_completed().unwrap(), "{ctx}: plain prose should be completable");
                    plain.accept(ids.eos[0]).unwrap();
                    assert!(plain.terminated());
                }

                // A spelled opener cannot select the tool branch. Inside a JSON
                // string the very same BPE pieces are legal answer content.
                if !sc.is_json_object {
                    continue;
                }
                let answers = [
                    r#"{"a":"<tool_calls:opensource>"}"#,
                    r#"{"city":"Paris","ok":true,"a":"<tool_calls:opensource>","b":"<tool_call:opensource>"}"#,
                    r#"{"a":"</think:opensource><think:opensource><tool_calls:opensource><tool_call:opensource>"}"#,
                ];
                for (answer, stream) in answers.into_iter().flat_map(|a| [(a, false), (a, true)]) {
                    let joint = answer.contains(hy4_flash::THINK_CLOSE);
                    let mut body = sc.req_body.clone();
                    body["stream"] = json!(stream);
                    if joint {
                        body["response_format"] = json!({"type":"json_schema","json_schema":{
                            "name":"quoted_controls","strict":true,"schema":{
                                "type":"object","properties":{"a":{"type":"string"}},
                                "required":["a"],"additionalProperties":false
                            }
                        }});
                    }
                    let (mut json_rx, json_task) = spawn_request(&body);
                    let json_req = tokio::time::timeout(std::time::Duration::from_secs(30), json_rx.recv())
                        .await
                        .unwrap()
                        .unwrap();
                    let json_spec = json_req.constraint.as_ref().expect("json_object+tools must be constrained");
                    let mut jm = compiler.matcher(json_spec).unwrap();
                    let prefix = "Answering directly in JSON.</think:opensource>";
                    let mut json_toks = tokenizer.encode_ids(prefix).unwrap();
                    for ch in answer.chars() {
                        json_toks.extend(tokenizer.encode_ids(&ch.to_string()).unwrap());
                    }
                    assert!(!json_toks.iter().any(|id| *id == t.tool_calls[0] || *id == t.tool_call[0]));
                    assert_eq!(json_toks.iter().filter(|&&id| id == ids.think_close).count(), 1);
                    let (_, chars) = spelled_close.iter().find(|(kind, _)| *kind == "chars").unwrap();
                    assert_eq!(json_toks.windows(chars.len()).any(|w| w == chars.as_slice()), joint);
                    let json_wire = tokenizer.decode_ids(&json_toks, false).unwrap().text;
                    assert_eq!(json_wire, format!("{prefix}{answer}"));
                    for &tok in &json_toks {
                        if tok == ids.think_close {
                            // The same pieces are prohibited in reasoning and literal
                            // data in the schema-constrained string below.
                            assert_eq!(try_accept_sequence(&jm.matcher, vocab, chars), Some(chars.len() - 1));
                        }
                        if let Some(mask) = jm.mask().unwrap() {
                            assert!(is_allowed(mask, tok), "{ctx}: JSON branch masked {tok}");
                        }
                        jm.accept(tok).unwrap();
                        if tok == ids.think_close {
                            assert_openers_refused(&jm.matcher, &format!("{ctx}@json-branch-post-think"), true);
                        }
                    }
                    assert!(jm.matcher.is_completed().unwrap(), "{ctx}: JSON-object branch must complete");
                    let jm_eos = jm.mask().unwrap().expect("completed JSON-object masks to EOS");
                    assert_eq!(mask_allowed(jm_eos, vocab), ids.eos, "{ctx}: only EOS after JSON object");
                    jm.accept(ids.eos[0]).unwrap();
                    assert!(jm.terminated());

                    json_req
                        .events
                        .send(Ok(openai::InferenceChunk::Ready {
                            system_fingerprint: None,
                            prompt_usage: openai::PromptUsage { prompt_tokens: 10, prompt_cache_hit_tokens: 0 },
                        }))
                        .unwrap();
                    let mut decoder = tokenizer.stream_decoder(false);
                    for &tok in &json_toks {
                        if let Some(content) = decoder.step(tok).unwrap() {
                            json_req.events.send(Ok(openai::InferenceChunk::Text { content, content_tokens: 1 })).unwrap();
                        }
                    }
                    assert!(decoder.finish().unwrap().is_none());
                    json_req
                        .events
                        .send(Ok(openai::InferenceChunk::Finish {
                            finish_reason: openai::InferenceFinishReason::Stop,
                        }))
                        .unwrap();
                    let json_resp = json_task.await.unwrap();
                    assert_eq!(json_resp.status(), axum::http::StatusCode::OK, "{ctx}: json branch HTTP 200");
                    let json_bytes = axum::body::to_bytes(json_resp.into_body(), 1 << 20).await.unwrap();
                    if stream {
                        let sse = std::str::from_utf8(&json_bytes).unwrap();
                        assert!(sse.trim_end().ends_with("data: [DONE]"), "{sse}");
                        let mut visible = String::new();
                        let mut reason = String::new();
                        for data in sse.lines().filter_map(|l| l.strip_prefix("data: ")) {
                            if data == "[DONE]" { continue; }
                            let frame: Value = serde_json::from_str(data).unwrap();
                            let delta = &frame["choices"][0]["delta"];
                            assert!(delta["tool_calls"].is_null(), "{frame}");
                            visible.push_str(delta["content"].as_str().unwrap_or_default());
                            reason.push_str(delta["reasoning_content"].as_str().unwrap_or_default());
                        }
                        assert_eq!(visible, answer);
                        assert_eq!(reason, "Answering directly in JSON.");
                    } else {
                        let json_body: Value = serde_json::from_slice(&json_bytes).unwrap();
                        let message = &json_body["choices"][0]["message"];
                        assert_eq!(message["content"], answer);
                        assert_eq!(message["reasoning_content"], "Answering directly in JSON.");
                        assert!(message["tool_calls"].is_null());
                    }
                    eprintln!("{ctx} json quoted tags joint={joint} stream={stream} accepted");
                }
            }
        }
        assert!(snapshots_tested > 0, "expected at least one Hy4 snapshot to be tested");
    }

    /// The XGrammar matcher's mask buffer is reused across rows and
    /// `fill_bitmask` returns whether that row needs a mask at all. A row whose
    /// grammar allows every token must be recorded as `None`; recording the
    /// buffer anyway would apply the **previous** row's grammar to it, which is
    /// a wrong-answer path (the device would either report a spurious
    /// `grammar allows no target token` or silently pick a filtered token).
    ///
    /// The closure below deliberately leaves the reused buffer untouched when
    /// no mask is needed, exactly as the matcher does.
    #[test]
    fn a_row_that_needs_no_mask_does_not_inherit_the_previous_rows_bits() {
        let words = 4;
        // Masked, unmasked, masked, unmasked: reuse is exercised both ways.
        let needs = [true, false, true, false];
        let collected = collect_row_masks(needs.len(), words, |index, mask| {
            if needs[index] {
                for word in mask.iter_mut() {
                    *word = 0xAA00 + index as u32;
                }
            }
            Ok(needs[index])
        })
        .unwrap();
        assert_eq!(collected.len(), 4);
        assert_eq!(collected[0].as_deref().unwrap()[0], 0xAA00);
        assert!(collected[1].is_none(), "row 1 must not inherit row 0's bits");
        assert_eq!(collected[2].as_deref().unwrap()[0], 0xAA02);
        assert!(collected[3].is_none(), "row 3 must not inherit row 2's bits");

        // And the reverse: an unmasked first row, then masked rows.
        let needs = [false, true, true];
        let collected = collect_row_masks(needs.len(), words, |index, mask| {
            if needs[index] {
                for word in mask.iter_mut() {
                    *word = 0xBB00 + index as u32;
                }
            }
            Ok(needs[index])
        })
        .unwrap();
        assert!(collected[0].is_none(), "an unmasked first row stays None");
        assert_eq!(collected[1].as_deref().unwrap()[0], 0xBB01);
        assert_eq!(collected[2].as_deref().unwrap()[0], 0xBB02);
    }

    /// Every row of an all-unmasked or all-masked sequence keeps its own answer.
    #[test]
    fn collect_row_masks_preserves_each_rows_decision() {
        let all_unmasked = collect_row_masks(5, 4, |_, _| Ok(false)).unwrap();
        assert!(all_unmasked.iter().all(Option::is_none));
        let all_masked = collect_row_masks(5, 4, |index, mask| {
            mask[0] = index as u32;
            Ok(true)
        })
        .unwrap();
        assert_eq!(
            all_masked.iter().map(|mask| mask.as_deref().unwrap()[0]).collect::<Vec<_>>(),
            vec![0, 1, 2, 3, 4]
        );
    }

    /// Chunk 4b: the **real** xgrammar matcher, forked per speculative prefix row.
    ///
    /// This is the one test that exercises `prepare_verification_masks` and
    /// `prepare_verification_mask_row` against a compiled grammar (the other tests
    /// drive `collect_row_masks` with a synthetic fill). It pins the three chunk-4b
    /// constraints on the mask-preparation half of the flow:
    /// per-row masks follow the hypothetical prefix, the single-row retention
    /// variant agrees with the batch form, and the authoritative matcher is never
    /// advanced (fork/rollback: the branches are dropped, so the committed state
    /// still governs the next authoritative `accept`).
    ///
    /// Skips without `CUTEAFD_NATIVE_LIB`; uses the committed tiny tokenizer
    /// (vocab 8) so the test does not need a model snapshot.
    #[test]
    fn verification_masks_fork_per_row_without_mutating_the_authoritative_matcher() {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
            .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
        let compiler = library.xgrammar_compiler(&tokenizer, 8, &[6]).unwrap();
        let schema = r#"{"type":"object","properties":{"x":{"type":"string"}},"required":["x"],"additionalProperties":false}"#;
        let grammar = compiler
            .compile(cuteafd_ffi::CUTEAFD_XGRAMMAR_JSON_SCHEMA, Some(schema), true)
            .unwrap();
        let mut matcher = grammar.matcher().unwrap();
        // The committed anchor `{` (token 1) is already in the authoritative state.
        assert!(matcher.accept_token(1).unwrap(), "the anchor must be an allowed token");
        let mut state = State::from_native(matcher, 8, vec![6], GrammarKind::JsonSchema, ReasoningTracker::default());
        let before = state.mask().unwrap().map(<[u32]>::to_vec);

        // Hypothetical draft prefix: anchor, space, "x", colon.
        let input = [1u32, 7, 2, 3];
        let masks = state.prepare_verification_masks(&input).unwrap();
        assert_eq!(masks.len(), input.len());
        assert!(masks.iter().all(Option::is_some), "this grammar needs a mask on every row");
        // Per-row masks follow the prefix: after `{ "x"` the allowed set is no
        // longer the anchor's.
        assert_ne!(masks[0], masks[2], "row 2 must follow the x-token prefix, not the anchor");
        assert_ne!(masks[0], masks[3], "row 3 must follow the colon prefix");
        // The retention-time single-row form agrees with the batch form.
        for (row, mask) in masks.iter().enumerate() {
            let single = state.prepare_verification_mask_row(&input, row).unwrap();
            assert_eq!(mask, &single, "row {row}: single-row mask differs from the batch form");
        }
        // Fork/rollback: preparing (and dropping) every branch left the
        // authoritative state exactly where it was.
        let after = state.mask().unwrap().map(<[u32]>::to_vec);
        assert_eq!(before, after, "verification mask preparation mutated the authoritative matcher");

        // An illegal draft token is the same hard error the CPU path reports.
        let illegal = state.prepare_verification_masks(&[1, 5]).unwrap_err();
        assert!(illegal.to_string().contains("illegal verification draft token"),
            "unexpected error: {illegal}");
        // A row outside the round is rejected rather than silently clamped.
        assert!(state.prepare_verification_mask_row(&input, input.len()).is_err());
    }

    /// Drafts survive grammar truncation exactly as far as the grammar accepts
    /// them. Free text around a tag is always completable, which must not stop
    /// speculation; a finished JSON value admits only the stop token, which the
    /// proposal never carries into verification.
    #[test]
    fn truncation_keeps_every_draft_the_grammar_accepts() {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
            .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
        // Vocabulary: 1 `{`, 2 `"x"`, 3 `:`, 4 `"a"`, 5 `}`, 6 <eos>, 7 space.
        let compiler = library.xgrammar_compiler(&tokenizer, 8, &[6]).unwrap();

        // Free text with an optional triggered tag, like tool calls without tool_choice=required.
        let tagged = r#"{"type":"structural_tag","format":{"type":"triggered_tags","triggers":["{"],"tags":[{"type":"tag","begin":"{","content":{"type":"const_string","value":"\"a\""},"end":"}"}],"at_least_one":false,"stop_after_first":true}}"#;
        let grammar = compiler.compile(CUTEAFD_XGRAMMAR_STRUCTURAL_TAG, Some(tagged), true).unwrap();
        let mut matcher = grammar.matcher().unwrap();
        assert!(matcher.accept_token(7).unwrap(), "free text accepts the anchor");
        assert!(matcher.is_completed().unwrap(), "free text is completable, the case that used to drop drafts");
        let state = State::from_native(matcher, 8, vec![6], GrammarKind::ToolCall, ReasoningTracker::default());
        let truncated = |proposal: &[u32]| { let mut input = proposal.to_vec(); state.truncate_proposal(&mut input).unwrap(); input };
        assert_eq!(truncated(&[7, 2, 3, 7, 2]), [7, 2, 3, 7, 2], "free-text drafts are all kept");
        assert_eq!(truncated(&[7, 2, 1, 4, 5, 7]), [7, 2, 1, 4, 5], "drafts continue through the tag, then stop after it");
        assert_eq!(truncated(&[7, 2, 1, 2]), [7, 2, 1], "an illegal draft inside the tag ends the proposal");
        assert_eq!(truncated(&[7, 2, 6, 3]), [7, 2], "a stop-token draft is not verified");

        // A completed JSON value admits only the stop token.
        let schema = r#"{"type":"object","properties":{"x":{"type":"string"}},"required":["x"],"additionalProperties":false}"#;
        let grammar = compiler.compile(cuteafd_ffi::CUTEAFD_XGRAMMAR_JSON_SCHEMA, Some(schema), true).unwrap();
        let mut matcher = grammar.matcher().unwrap();
        // The anchor (the closing brace) is already in the authoritative state.
        for token in [1, 2, 3, 4, 5] { assert!(matcher.accept_token(token).unwrap()); }
        assert!(matcher.is_completed().unwrap());
        let state = State::from_native(matcher, 8, vec![6], GrammarKind::JsonSchema, ReasoningTracker::default());
        let truncated = |proposal: &[u32]| { let mut input = proposal.to_vec(); state.truncate_proposal(&mut input).unwrap(); input };
        assert_eq!(truncated(&[5, 6, 1]), [5], "after the closing brace no draft is verified");
        assert_eq!(truncated(&[5, 1, 2]), [5], "a token past the completed value is rejected");
    }

    /// A tokenizer can have several EOS/turn-end ids. Accepting any of them
    /// terminates a private matcher: asking for its next mask then fails the
    /// worker batch. Keep every compiler stop out of speculative prefixes,
    /// while allowing the target to emit the stop from the preceding mask.
    #[test]
    fn every_compiler_stop_is_truncated_before_verification() {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        // SAFETY: the test supplies the engine's native library, retained for
        // the lifetime of every compiler, grammar and matcher below.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
            .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
        // Explicit compiler stops override token spelling; token 0 supplies a
        // second EOS without needing a second fixture or any model weights.
        let stops = vec![6, 0];
        let mut compiler = Compiler::with_vocab(&library, tokenizer, 8, stops.clone());
        let spec = NativeConstraint(serde_json::json!({"type":"structural_tag", "format":{
            "type":"ds41_json_schema", "strict":true,
            "json_schema":{"type":"object", "properties":{"x":{"type":"string"}},
                "required":["x"], "additionalProperties":false}
        }}).to_string());
        let mut state = compiler.matcher(&spec).unwrap();
        let mut sibling = compiler.matcher(&spec).unwrap();
        state.accept(1).unwrap();
        sibling.accept(1).unwrap();
        let before = state.mask().unwrap().map(<[u32]>::to_vec);
        let sibling_before = sibling.mask().unwrap().map(<[u32]>::to_vec);

        for stop in stops {
            let mut input = vec![1, 2, 3, 4, 5, stop, 7];
            state.truncate_proposal(&mut input).unwrap();
            assert_eq!(input, [1, 2, 3, 4, 5], "stop {stop} must never enter verification");
            let masks = state.prepare_verification_masks(&input).unwrap();
            for (row, mask) in masks.iter().enumerate() {
                assert_eq!(*mask, state.prepare_verification_mask_row(&input, row).unwrap());
            }
            let last = masks.last().unwrap().as_ref().unwrap();
            assert_ne!(last[0] & (1 << stop), 0, "the target can still select stop {stop}");

            // An accidentally untruncated caller is rejected before it can
            // terminate a branch and call fill_bitmask on it.
            let untruncated = [1, 2, 3, 4, 5, stop];
            let error = state.prepare_verification_masks(&untruncated).unwrap_err();
            assert!(error.to_string().contains("stop token in verification draft"));
            let error = state.prepare_verification_mask_row(&untruncated, 5).unwrap_err();
            assert!(error.to_string().contains("stop token in verification draft"));
            assert_eq!(state.mask().unwrap().map(<[u32]>::to_vec), before,
                "private branches must not advance the authoritative matcher");
            assert_eq!(sibling.mask().unwrap().map(<[u32]>::to_vec), sibling_before,
                "another request's matcher must remain healthy");
            assert_eq!(sibling.prepare_verification_masks(&[1, 2, 3]).unwrap().len(), 3);
        }

        for token in [2, 3, 4, 5, 0] { state.accept(token).unwrap(); }
        // The target's secondary EOS ended this request, not its sibling.
        for token in [2, 3, 4, 5, 6] { sibling.accept(token).unwrap(); }
    }

    /// The v0 smoke failure: a forced tool call's grammar accepted a stop
    /// token, decoding went on, and the next `fill_bitmask` on the terminated
    /// matcher failed the whole batch (GLM: the coordinator). Once a stop is
    /// accepted the state reports `terminated`, masks admit only stops, drafts
    /// are dropped, and no native call on the dead matcher is made.
    #[test]
    fn an_accepted_stop_terminates_the_request_without_native_errors() {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        // SAFETY: the test supplies the engine's native library, retained for
        // the lifetime of every compiler, grammar and matcher below.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
            .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
        let mut compiler = Compiler::with_vocab(&library, tokenizer, 8, vec![6, 0]);
        let spec = NativeConstraint(serde_json::json!({"type":"structural_tag", "format":{
            "type":"ds41_json_schema", "strict":true,
            "json_schema":{"type":"object", "properties":{"x":{"type":"string"}},
                "required":["x"], "additionalProperties":false}
        }}).to_string());
        for stop in [6u32, 0] {
            let mut state = compiler.matcher(&spec).unwrap();
            for token in [1, 2, 3, 4, 5] { state.accept(token).unwrap(); }
            assert!(!state.terminated());
            state.accept(stop).unwrap();
            assert!(state.terminated(), "stop {stop} ends the grammar");
            let only_stops = 1u32 << 6 | 1;
            assert_eq!(state.mask().unwrap().map(<[u32]>::to_vec), Some(vec![only_stops]));
            let mut proposal = vec![stop, 7, 1];
            state.truncate_proposal(&mut proposal).unwrap();
            assert_eq!(proposal, [stop], "no draft follows a terminated grammar");
            assert_eq!(state.prepare_verification_masks(&proposal).unwrap(), vec![Some(vec![only_stops])]);
            assert_eq!(state.prepare_verification_mask_row(&proposal, 0).unwrap(), Some(vec![only_stops]));
            // Another stop is harmless; anything else is a per-request error.
            state.accept(6).unwrap();
            assert!(state.accept(1).unwrap_err().to_string().contains("after the request grammar ended"));
        }
    }

    /// A grammar error in one sequence of a verify batch fails that sequence
    /// alone: its rows are still in the batch (unmasked, so row offsets hold)
    /// and its error comes back to be sent to it; the sibling keeps its masks.
    #[test]
    fn a_grammar_error_fails_one_sequence_not_the_batch() {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        // SAFETY: the test supplies the engine's native library, retained for
        // the lifetime of every compiler, grammar and matcher below.
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
            .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
        let mut compiler = Compiler::with_vocab(&library, tokenizer, 8, vec![6]);
        let spec = NativeConstraint(serde_json::json!({"type":"structural_tag", "format":{
            "type":"ds41_json_schema", "strict":true,
            "json_schema":{"type":"object", "properties":{"x":{"type":"string"}},
                "required":["x"], "additionalProperties":false}
        }}).to_string());
        let mut broken = compiler.matcher(&spec).unwrap();
        let mut healthy = compiler.matcher(&spec).unwrap();
        broken.accept(1).unwrap();
        healthy.accept(1).unwrap();
        let sampling = cuteafd_core::TargetSamplingParams::greedy();
        let mut batch = crate::shared::token_io::SelectBatch::default();
        // `5` after `{` is illegal: an untruncated draft, as a buggy caller would send.
        let error = batch.push_sequence_isolated(sampling, Some(&broken), &[1, 5], 10);
        assert!(error.unwrap().contains("illegal verification draft token"));
        assert_eq!(batch.rows.len(), 2, "the failed sequence keeps its rows");
        assert!(batch.rows.iter().all(|row| row.mask.is_none()));
        assert!(batch.push_sequence_isolated(sampling, Some(&healthy), &[1, 2], 20).is_none());
        assert_eq!(batch.rows.len(), 4);
        assert!(batch.rows[2..].iter().all(|row| row.mask.is_some()), "the sibling keeps its grammar");
        assert_eq!(batch.rows.iter().map(|row| row.position).collect::<Vec<_>>(), [10, 11, 20, 21]);
    }

    #[test]
    fn single_allowed_token_handles_empty_single_multi_and_padding_bits() {
        assert_eq!(single_allowed_token(&[], 0), None);
        assert_eq!(single_allowed_token(&[0, 0], 64), None);
        // Single bit in word 0.
        assert_eq!(single_allowed_token(&[1 << 5, 0], 64), Some(5));
        // Single bit in word 1.
        assert_eq!(single_allowed_token(&[0, 1 << 3], 64), Some(35));
        // Two bits in same word -> None.
        assert_eq!(single_allowed_token(&[(1 << 1) | (1 << 5), 0], 64), None);
        // Two bits across words -> None.
        assert_eq!(single_allowed_token(&[1 << 1, 1 << 3], 64), None);
        // Padding bits >= vocab in final word must be ignored (vocab = 37 -> rem = 5,
        // bits 5..32 of word 1 are out-of-vocab padding).
        let word1_with_padding = (1u32 << 3) | (!0u32 << 5);
        assert_eq!(single_allowed_token(&[0, word1_with_padding], 37), Some(35));
        // Only padding bits set -> None.
        assert_eq!(single_allowed_token(&[0, !0u32 << 5], 37), None);
        // Extra trailing words past ceil(vocab/32) are ignored.
        assert_eq!(single_allowed_token(&[1 << 2, 1 << 0], 32), Some(2));
    }

    #[test]
    fn count_forced_unaccepted_tokens_excludes_already_drafted_tokens() {
        let forced = [Some(10), None, Some(30)];
        // Forced token 10 NOT drafted (drafter proposed 99), target emits [10] -> counts 1.
        assert_eq!(count_forced_unaccepted_tokens(&forced, &[99, 20, 30], &[10]), 1);
        // Forced tokens 10 and 30 ALREADY proposed and accepted -> counts 0.
        assert_eq!(count_forced_unaccepted_tokens(&forced, &[10, 20, 30], &[10, 20, 30]), 0);
        // Bonus forced token at row 2 beyond raw_proposal length -> counts 1.
        assert_eq!(count_forced_unaccepted_tokens(&forced, &[10, 20], &[10, 20, 30]), 1);
        // Empty raw proposal (no drafts) -> both forced tokens counted.
        assert_eq!(count_forced_unaccepted_tokens(&forced, &[], &[10, 20, 30]), 2);
        // Unconstrained rows -> always 0.
        assert_eq!(count_forced_unaccepted_tokens(&[None, None], &[1, 2], &[1, 2]), 0);
    }

    /// Persistent shadow matcher + `Rollback(n)` must be bit-identical to a
    /// fresh `Fork()` reference across random accept/reject/stop trajectories
    /// on real compiled XGrammar schemas (JSON schema AND triggered-tag tool schema).
    #[test]
    fn shadow_matcher_rollback_matches_fork_reference_across_random_trajectories() {
        let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") else {
            eprintln!("skipping: CUTEAFD_NATIVE_LIB is not set");
            return;
        };
        let library = unsafe { NativeLibrary::load(path).unwrap() };
        let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
            .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
        // Tiny vocab: 1 `{`, 2 `"x"`, 3 `:`, 4 `"a"`, 5 `}`, 6 <eos>, 7 space.
        let mut compiler = Compiler::with_vocab(&library, tokenizer, 8, vec![6]);

        let schemas = [
            // Strict JSON schema
            NativeConstraint(serde_json::json!({
                "type": "structural_tag",
                "format": {
                    "type": "ds41_json_schema",
                    "strict": true,
                    "json_schema": {
                        "type": "object",
                        "properties": { "x": { "type": "string" } },
                        "required": ["x"],
                        "additionalProperties": false
                    }
                }
            }).to_string()),
            // Triggered-tag tool schema (always completable in free text)
            NativeConstraint(r#"{"type":"structural_tag","format":{"type":"triggered_tags","triggers":["{"],"tags":[{"type":"tag","begin":"{","content":{"type":"const_string","value":"\"a\""},"end":"}"}],"at_least_one":false,"stop_after_first":true}}"#.to_string()),
        ];

        // Deterministic xorshift64 PRNG.
        let mut seed = 0x1289_cafe_beef_0001u64;
        let mut next_u64 = || -> u64 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        // Reference implementation using fresh Fork() on every call (pre-Phase-1 oracle).
        let ref_truncate = |matcher: &Matcher<'_>, stops: &[u32], drafts: &[u32]| -> (usize, TruncationReason) {
            let mut fork = matcher.fork().unwrap();
            for (idx, &tok) in drafts.iter().enumerate() {
                if stops.contains(&tok) {
                    return (idx, TruncationReason::StopToken);
                }
                if !fork.accept_token(tok).unwrap() {
                    return (idx, TruncationReason::GrammarViolation);
                }
            }
            (drafts.len(), TruncationReason::None)
        };
        let ref_masks = |matcher: &Matcher<'_>, stops: &[u32], input: &[u32]| -> Vec<Option<Vec<u32>>> {
            let mut fork = matcher.fork().unwrap();
            collect_row_masks(input.len(), 1, |index, mask| {
                if index > 0 {
                    assert!(!stops.contains(&input[index]));
                    assert!(fork.accept_token(input[index]).unwrap());
                }
                fork.fill_bitmask(mask)
            }).unwrap()
        };

        for (schema_idx, spec) in schemas.iter().enumerate() {
            let mut state = compiler.matcher(spec).unwrap();
            let mut ref_matcher = state.matcher.fork().unwrap();
            let stops = state.stops().to_vec();
            assert!(!state.has_shadow(), "shadow must initialize lazily");

            // Emit an initial legal anchor token.
            let mut anchor_mask = vec![0u32; 1];
            ref_matcher.fill_bitmask(&mut anchor_mask).unwrap();
            let first = (0u32..8).find(|&t| !stops.contains(&t) && (anchor_mask[0] & (1 << t)) != 0).unwrap();
            state.accept(first).unwrap();
            assert!(ref_matcher.accept_token(first).unwrap());
            let mut anchor = first;

            for step in 0..24 {
                // Probe 8 random draft sequences of length 1..=6 before advancing authoritative state.
                for _ in 0..8 {
                    let len = 1 + (next_u64() as usize % 6);
                    let raw: Vec<u32> = (0..len).map(|_| (next_u64() % 8) as u32).collect();
                    let (ref_kept, ref_reason) = ref_truncate(&ref_matcher, &stops, &raw);
                    let mut drafts = raw.clone();
                    let report = state.truncate_drafts(&mut drafts);
                    assert_eq!(report.kept_drafts, ref_kept, "schema {schema_idx} step {step} raw={raw:?}");
                    assert_eq!(report.reason, ref_reason, "schema {schema_idx} step {step} raw={raw:?}");
                    assert_eq!(drafts.as_slice(), &raw[..ref_kept]);
                    assert!(state.has_shadow(), "persistent shadow should remain alive across clean rollbacks");

                    let input: Vec<u32> = std::iter::once(anchor).chain(drafts.iter().copied()).collect();
                    let expected_masks = ref_masks(&ref_matcher, &stops, &input);
                    let got_masks = state.prepare_verification_masks(&input).unwrap();
                    assert_eq!(got_masks, expected_masks, "schema {schema_idx} step {step} input={input:?}");
                    for (row, exp) in expected_masks.iter().enumerate() {
                        assert_eq!(state.prepare_verification_mask_row(&input, row).unwrap(), *exp);
                    }
                }

                // Advance authoritative state by one legal non-stop token if available, else stop.
                let mut cur_mask = vec![0u32; 1];
                let needs = ref_matcher.fill_bitmask(&mut cur_mask).unwrap();
                let legal_non_stops: Vec<u32> = (0u32..8)
                    .filter(|&t| !stops.contains(&t) && (!needs || (cur_mask[0] & (1 << t)) != 0))
                    .collect();
                let Some(&next_tok) = legal_non_stops.get(next_u64() as usize % legal_non_stops.len().max(1)) else {
                    // Only stop token remains: verify stop-only mask matches, then accept stop and end.
                    let expected_stop = ref_masks(&ref_matcher, &stops, &[anchor]);
                    assert_eq!(state.prepare_verification_masks(&[anchor]).unwrap(), expected_stop);
                    state.accept(stops[0]).unwrap();
                    assert!(state.terminated());
                    assert!(!state.has_shadow(), "shadow must drop on termination");
                    break;
                };
                state.accept(next_tok).unwrap();
                assert!(ref_matcher.accept_token(next_tok).unwrap());
                anchor = next_tok;
                // Authoritative mask stays bit-identical to reference.
                let mut ref_after = vec![0u32; 1];
                let ref_needs = ref_matcher.fill_bitmask(&mut ref_after).unwrap();
                assert_eq!(state.mask().unwrap().map(<[u32]>::to_vec), ref_needs.then_some(ref_after));
            }
        }
    }

    /// Stop-token pre-exclusion (`codex #4641 B1`) including stop-only masks
    /// under `ignore_eos = true` and `min_tokens` not yet met: `AcceptToken(stop)`
    /// is NEVER called on the shadow matcher, so `stop_token_is_accepted_` is
    /// never set and subsequent mask fills remain valid.
    #[test]
    fn stop_token_pre_exclusion_survives_stop_only_masks_under_ignore_eos_and_min_tokens() {
        // Part 1: ScriptedMatcher (always runs, even without CUTEAFD_NATIVE_LIB).
        let run_stop_only_checks = |state: &mut State<'_>, anchor: u32, stop: u32, non_stop: u32, vocab: usize| {
            let stop_bit = 1u32 << (stop % 32);
            let stop_word = stop as usize / 32;
            for policy in [
                cuteafd_core::StopPolicy { ignore_eos: true, min_tokens: 0 },
                cuteafd_core::StopPolicy { ignore_eos: false, min_tokens: 10 },
            ] {
                // Draft starting with stop token -> pre-excluded BEFORE shadow AcceptToken.
                let mut drafts = vec![stop, non_stop];
                let report = state.truncate_drafts(&mut drafts);
                assert!(drafts.is_empty());
                assert_eq!(report.reason, TruncationReason::StopToken);
                assert_eq!(report.truncated_at, Some(0));
                assert!(state.has_shadow(), "shadow stays healthy because stop was pre-excluded");

                // Immediately fill mask on shadow -> must NOT fail with stop_token_is_accepted_!
                let masks = state.prepare_verification_masks(&[anchor]).unwrap();
                let raw_mask = masks[0].as_ref().expect("stop-only mask");
                assert_eq!(single_allowed_token(raw_mask, vocab), Some(stop));
                assert_ne!(raw_mask[stop_word] & stop_bit, 0);

                // StopPolicy::apply_logit_mask under min_tokens preserves stop-only mask instead of emptying it.
                let combined = policy.apply_logit_mask(Some(raw_mask.clone()), vocab, &[stop], 0).unwrap();
                assert_eq!(combined, *raw_mask);

                // Even an untruncated caller passing `[anchor, stop]` into prepare_verification_masks
                // rejects stop BEFORE AcceptToken so shadow remains healthy for subsequent rounds!
                let err = state.prepare_verification_masks(&[anchor, stop]).unwrap_err();
                assert!(err.to_string().contains("stop token in verification draft"));
                let masks_after = state.prepare_verification_masks(&[anchor]).unwrap();
                assert_eq!(masks_after, masks, "shadow must remain usable after rejecting untruncated stop");

                // Non-stop draft at stop-only state -> rejected cleanly as GrammarViolation.
                let mut bad_drafts = vec![non_stop, stop];
                let bad_report = state.truncate_drafts(&mut bad_drafts);
                assert!(bad_drafts.is_empty());
                assert_eq!(bad_report.reason, TruncationReason::GrammarViolation);
                assert_eq!(bad_report.truncated_at, Some(0));
                assert_eq!(state.prepare_verification_masks(&[anchor]).unwrap(), masks);
            }
        };

        let mut scripted = State::scripted_for_test(8, vec![6], vec![1]);
        scripted.accept(1).unwrap(); // Now in stop-only state (only stop=6 allowed).
        run_stop_only_checks(&mut scripted, 1, 6, 2, 8);

        // Part 2: Real compiled XGrammar schema when CUTEAFD_NATIVE_LIB is set.
        if let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") {
            let library = unsafe { NativeLibrary::load(path).unwrap() };
            let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
                .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
            let mut compiler = Compiler::with_vocab(&library, tokenizer, 8, vec![6]);
            let spec = NativeConstraint(serde_json::json!({
                "type": "structural_tag",
                "format": {
                    "type": "ds41_json_schema",
                    "strict": true,
                    "json_schema": {
                        "type": "object",
                        "properties": { "x": { "type": "string" } },
                        "required": ["x"],
                        "additionalProperties": false
                    }
                }
            }).to_string());
            let mut native = compiler.matcher(&spec).unwrap();
            for tok in [1u32, 2, 3, 4, 5] {
                native.accept(tok).unwrap();
            }
            assert!(!native.terminated());
            run_stop_only_checks(&mut native, 5, 6, 7, 8);
        }
    }

    /// Native error injection (`claude #4640 I4`, `codex #4641 I1`, `claude #4644 #1`, `claude #4654`):
    /// (a) truncation shadow error (accept or rollback) poisons & drops shadow, keeps anchor
    ///     with `TruncationReason::ShadowError` without failing the request, and next round recovers;
    /// (b) committed `accept()` shadow error drops shadow without failing authoritative accept;
    /// (c) verification trailing `RollbackOnce` drops shadow and STILL returns `Ok(masks)`;
    /// (d) transient verification shadow error (`AcceptOnce`, `FillBitmaskOnce`) drops shadow,
    ///     retries ONCE on a fresh fork from the untouched authoritative matcher, and returns `Ok(masks)`;
    /// (e) persistent verification shadow error (fails retry too) drops shadow and isolates/fails
    ///     ONLY the affected request while sibling requests continue uninterrupted;
    /// (f) genuine illegal draft token fails immediately without retrying away the rejection.
    #[test]
    fn native_error_injection_poisons_and_discards_shadow_with_per_request_isolation() {
        fn exercise<'a>(
            mut make_pair: impl FnMut() -> (State<'a>, State<'a>),
            anchor: u32,
            valid_draft: u32,
            valid_next: u32,
            illegal_draft: u32,
        ) {
            // (a) Truncation shadow error on AcceptOnce and RollbackOnce:
            for kind in [ShadowFaultKind::Accept, ShadowFaultKind::Rollback] {
                let (mut state, _) = make_pair();
                state.accept(anchor).unwrap();
                let expected_masks = state.prepare_verification_masks(&[anchor, valid_draft]).unwrap();
                assert!(state.has_shadow());

                state.inject_shadow_fault(kind, 1);
                let mut drafts = vec![valid_draft];
                let report = state.truncate_drafts(&mut drafts);
                assert!(drafts.is_empty(), "{kind:?}: truncation error must keep anchor alone");
                assert_eq!(report.kept_drafts, 0);
                assert_eq!(
                    report.reason,
                    TruncationReason::ShadowError,
                    "{kind:?}: shadow truncation fallback must report ShadowError (not GrammarViolation or None)"
                );
                assert!(!state.has_shadow(), "{kind:?}: shadow must be poisoned and immediately dropped");

                // Next round recovers cleanly by lazily re-forking from untouched authoritative matcher.
                let mut next_drafts = vec![valid_draft];
                let recovered = state.truncate_drafts(&mut next_drafts);
                assert_eq!(next_drafts, vec![valid_draft], "{kind:?}: fresh shadow must accept legal draft");
                assert_eq!(recovered.reason, TruncationReason::None);
                assert!(state.has_shadow());
                assert_eq!(state.prepare_verification_masks(&[anchor, valid_draft]).unwrap(), expected_masks);
            }

            // (b) Committed accept() shadow error drops only shadow; authoritative advances cleanly.
            {
                let (mut state, mut reference) = make_pair();
                state.accept(anchor).unwrap();
                reference.accept(anchor).unwrap();
                let _ = state.prepare_verification_masks(&[anchor]).unwrap();
                assert!(state.has_shadow());

                state.inject_shadow_fault(ShadowFaultKind::Accept, 1);
                state.accept(valid_draft).unwrap();
                reference.accept(valid_draft).unwrap();
                assert!(!state.has_shadow(), "failed shadow accept must discard shadow without failing authoritative");
                assert_eq!(
                    state.prepare_verification_masks(&[valid_draft, valid_next]).unwrap(),
                    reference.prepare_verification_masks(&[valid_draft, valid_next]).unwrap(),
                    "re-forked shadow must match advanced authoritative matcher"
                );
            }

            // (c) Trailing RollbackOnce after building all masks drops shadow and returns Ok(masks).
            {
                let (mut state, mut reference) = make_pair();
                state.accept(anchor).unwrap();
                reference.accept(anchor).unwrap();
                let expected = reference.prepare_verification_masks(&[anchor, valid_draft]).unwrap();
                let _ = state.prepare_verification_masks(&[anchor]).unwrap();
                assert!(state.has_shadow());

                state.inject_shadow_fault(ShadowFaultKind::Rollback, 1);
                let got = state.prepare_verification_masks(&[anchor, valid_draft]).unwrap();
                assert_eq!(got, expected, "RollbackOnce must return valid built masks");
                assert!(!state.has_shadow(), "RollbackOnce must poison and drop the shadow");
                // Subsequent round lazily re-forks cleanly from untouched authoritative matcher.
                assert_eq!(state.prepare_verification_masks(&[anchor, valid_draft]).unwrap(), expected);
                assert!(state.has_shadow());
            }

            // (d) Transient AcceptOnce / FillBitmaskOnce drops shadow, retries ONCE on fresh fork, and succeeds.
            for kind in [ShadowFaultKind::Accept, ShadowFaultKind::FillBitmask] {
                let (mut state, mut reference) = make_pair();
                state.accept(anchor).unwrap();
                reference.accept(anchor).unwrap();
                let expected = reference.prepare_verification_masks(&[anchor, valid_draft]).unwrap();
                let _ = state.prepare_verification_masks(&[anchor]).unwrap();
                assert!(state.has_shadow());

                state.inject_shadow_fault(kind, 1);
                let got = state.prepare_verification_masks(&[anchor, valid_draft]).unwrap();
                assert_eq!(got, expected, "{kind:?} once must recover via single fresh-fork retry");
                assert!(state.has_shadow(), "{kind:?} once retry leaves a clean fresh shadow");
            }

            // (e) Persistent shadow failure (fails both initial attempt AND retry) drops shadow
            //     and isolates ONLY the broken request while sibling survives unaffected.
            for kind in [ShadowFaultKind::FillBitmask, ShadowFaultKind::Accept, ShadowFaultKind::Fork] {
                let (mut broken, mut healthy) = make_pair();
                broken.accept(anchor).unwrap();
                healthy.accept(anchor).unwrap();
                if kind != ShadowFaultKind::Fork {
                    let _ = broken.prepare_verification_masks(&[anchor]).unwrap();
                    assert!(broken.has_shadow());
                }

                broken.inject_shadow_fault(kind, 2);
                let mut batch = crate::shared::token_io::TracedSelectBatch::new(true);
                let sampling = cuteafd_core::TargetSamplingParams::greedy();
                let err = batch.push_sequence_isolated_with_stop(
                    sampling,
                    Some(&broken),
                    &[anchor, valid_draft],
                    10,
                    8,
                    &[6],
                    1,
                    cuteafd_core::StopPolicy::default(),
                );
                assert!(err.is_some(), "{kind:?} persistent: must fail affected request after retry");
                assert!(!broken.has_shadow(), "{kind:?} persistent: broken shadow must be poisoned and dropped");
                assert!(batch.batch.rows[..2].iter().all(|r| r.mask.is_none()), "failed request keeps unmasked placeholder rows");

                let sibling_err = batch.push_sequence_isolated_with_stop(
                    sampling,
                    Some(&healthy),
                    &[anchor, valid_draft],
                    20,
                    8,
                    &[6],
                    1,
                    cuteafd_core::StopPolicy::default(),
                );
                assert!(sibling_err.is_none(), "{kind:?} persistent: healthy sibling must survive unaffected");
                assert!(batch.batch.rows[2..].iter().all(|r| r.mask.is_some()), "healthy sibling retains grammar masks");
            }

            // (f) Genuine illegal verification draft token fails immediately without retrying away rejection.
            {
                let (mut state, _) = make_pair();
                state.accept(anchor).unwrap();
                let err = state.prepare_verification_masks(&[anchor, illegal_draft]);
                assert!(err.is_err(), "illegal verification draft must always return Err");
            }
        }

        // Always run against ScriptedMatcher.
        exercise(
            || {
                (
                    State::scripted_for_test(8, vec![6], vec![1, 2, 3]),
                    State::scripted_for_test(8, vec![6], vec![1, 2, 3]),
                )
            },
            1,
            2,
            3,
            5,
        );

        // Also run against REAL compiled XGrammar matcher when CUTEAFD_NATIVE_LIB is available.
        if let Some(path) = std::env::var_os("CUTEAFD_NATIVE_LIB") {
            let library = unsafe { NativeLibrary::load(path).unwrap() };
            let tokenizer = cuteafd_core::paths::crate_manifest_dir("cuteafd-daemon")
                .join("../../../native/tests/fixtures/xgrammar_tiny_tokenizer.json");
            let mut compiler = Compiler::with_vocab(&library, tokenizer, 8, vec![6]);
            let spec = NativeConstraint(serde_json::json!({
                "type": "structural_tag",
                "format": {
                    "type": "ds41_json_schema",
                    "strict": true,
                    "json_schema": {
                        "type": "object",
                        "properties": { "x": { "type": "string" } },
                        "required": ["x"],
                        "additionalProperties": false
                    }
                }
            }).to_string());
            exercise(
                || (compiler.matcher(&spec).unwrap(), compiler.matcher(&spec).unwrap()),
                1,
                2,
                3,
                5,
            );
        }
    }

    #[test]
    fn reasoning_phase_tracker_classifies_grammar_kind_and_transitions_reasoning_to_answer() {
        let json_with_think = NativeConstraint(serde_json::json!({
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    { "type": "any_text", "excludes": ["</think>"] },
                    { "type": "token", "token": 42 },
                    { "type": "ds41_json_schema", "strict": true, "json_schema": { "type": "object" } }
                ]
            }
        }).to_string());
        assert_eq!(classify_grammar_kind(&json_with_think), GrammarKind::JsonSchema);
        let mut tracker = extract_reasoning_tracker(&json_with_think, None);
        assert!(tracker.in_reasoning);
        tracker.observe(7);
        assert!(tracker.in_reasoning);
        tracker.observe(42);
        assert!(!tracker.in_reasoning, "think close token must flip reasoning -> answer");

        let tool_spec = NativeConstraint(serde_json::json!({
            "type": "structural_tag",
            "format": {
                "type": "triggered_tags",
                "triggers": ["<tool_call>"],
                "tags": []
            }
        }).to_string());
        assert_eq!(classify_grammar_kind(&tool_spec), GrammarKind::ToolCall);
        let tool_tracker = extract_reasoning_tracker(&tool_spec, None);
        assert!(!tool_tracker.in_reasoning);

        // Qwen4-MoE optional (`token_triggered_tags`) and required (token-delimited `<function=`).
        let qwen4_moe_optional = NativeConstraint(serde_json::json!({
            "type": "structural_tag",
            "format": {
                "type": "token_triggered_tags",
                "trigger_tokens": [151657],
                "tags": [{
                    "type": "tag",
                    "begin": { "type": "token", "token": 151657 },
                    "end": { "type": "token", "token": 151658 },
                    "content": { "type": "or", "elements": [{
                        "type": "sequence",
                        "elements": [{ "type": "const_string", "value": "\n<function=lookup>\n" }]
                    }] }
                }],
                "at_least_one": false,
                "stop_after_first": false
            }
        }).to_string());
        assert_eq!(classify_grammar_kind(&qwen4_moe_optional), GrammarKind::ToolCall);

        let qwen4_moe_required = NativeConstraint(serde_json::json!({
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": { "type": "token", "token": 151657 },
                "end": { "type": "token", "token": 151658 },
                "content": {
                    "type": "or",
                    "elements": [{
                        "type": "sequence",
                        "elements": [{ "type": "const_string", "value": "\n<function=lookup>\n" }]
                    }]
                }
            }
        }).to_string());
        assert_eq!(classify_grammar_kind(&qwen4_moe_required), GrammarKind::ToolCall);

        // Hy4 optional (`<tool_calls:opensource>`) and required (token-delimited tags only).
        let hy4_optional = NativeConstraint(serde_json::json!({
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    { "type": "any_text", "excludes": ["<tool_calls:opensource>", "<tool_call:opensource>"] },
                    {
                        "type": "optional",
                        "content": {
                            "type": "tag",
                            "begin": { "type": "token", "token": 200035 },
                            "content": {
                                "type": "tag",
                                "begin": { "type": "token", "token": 200033 },
                                "content": { "type": "const_string", "value": "get_weather" },
                                "end": { "type": "token", "token": 200034 }
                            },
                            "end": { "type": "token", "token": 200036 }
                        }
                    }
                ]
            }
        }).to_string());
        assert_eq!(classify_grammar_kind(&hy4_optional), GrammarKind::ToolCall);

        let hy4_required = NativeConstraint(serde_json::json!({
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": { "type": "token", "token": 200035 },
                "content": {
                    "type": "tag",
                    "begin": { "type": "token", "token": 200033 },
                    "content": {
                        "type": "sequence",
                        "elements": [
                            { "type": "const_string", "value": "get_weather" },
                            {
                                "type": "star",
                                "content": {
                                    "type": "sequence",
                                    "elements": [
                                        { "type": "tag", "begin": { "type": "token", "token": 200037 }, "content": { "type": "regex", "pattern": "[^<]+" }, "end": { "type": "token", "token": 200038 } },
                                        { "type": "tag", "begin": { "type": "token", "token": 200039 }, "content": { "type": "regex", "pattern": "[^<]*" }, "end": { "type": "token", "token": 200040 } }
                                    ]
                                }
                            }
                        ]
                    },
                    "end": { "type": "token", "token": 200034 }
                },
                "end": { "type": "token", "token": 200036 }
            }
        }).to_string());
        assert_eq!(classify_grammar_kind(&hy4_required), GrammarKind::ToolCall);

        // GLM / Ling thinking JSON schemas put `<tool_call>` and `</tool_call>`
        // inside reasoning `any_text.excludes` even when NO tools are declared;
        // structural AST inspection must still classify them as `JsonSchema`.
        let glm_thinking_json = NativeConstraint(serde_json::json!({
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    { "type": "any_text", "excludes": ["</think>", "<|user|>", "<tool_call>", "</tool_call>"] },
                    { "type": "token", "token": 151337 },
                    { "type": "ds41_json_schema", "strict": true, "json_schema": {
                        "type": "object",
                        "description": "Mentions <tool_call>, <function=foo>, <invoke name=\"bar\">, and [TOOL_CALLS]",
                        "properties": { "tag": { "type": "string", "enum": ["<tool_call>", "<ctrl3>", "triggered_tags"] } },
                        "required": ["tag"],
                        "additionalProperties": false
                    } }
                ]
            }
        }).to_string());
        assert_eq!(classify_grammar_kind(&glm_thinking_json), GrammarKind::JsonSchema);

        let ling_thinking_json = NativeConstraint(serde_json::json!({
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    { "type": "any_text", "excludes": ["</think>", "<|endoftext|>", "<tool_call>", "</tool_call>"] },
                    { "type": "sequence", "elements": [
                        { "type": "token", "token": 157142 },
                        { "type": "ds41_json_schema", "strict": true, "json_schema": { "type": "object" } }
                    ] }
                ]
            }
        }).to_string());
        assert_eq!(classify_grammar_kind(&ling_thinking_json), GrammarKind::JsonSchema);

        // Inkling / Kimi / Muse non-tool thinking JSON schemas use string-delimited
        // `tag` nodes (never token-delimited tool tags) and must classify as `JsonSchema`.
        let inkling_json = NativeConstraint(serde_json::json!({
            "type": "structural_tag",
            "format": {
                "type": "sequence",
                "elements": [
                    { "type": "star", "content": { "type": "tag", "begin": "<|message_model|><|content_thinking|>", "content": { "type": "any_text", "excludes": ["<|end_message|>"] }, "end": "<|end_message|>" } },
                    { "type": "tag", "begin": "<|message_model|><|content_text|>", "content": { "type": "ds41_json_schema", "strict": true, "json_schema": { "type": "object" } }, "end": "<|end_message|>" }
                ]
            }
        }).to_string());
        assert_eq!(classify_grammar_kind(&inkling_json), GrammarKind::JsonSchema);

        // `#1309` `template_tool_schema` and `ds4_tool_schema` nodes must classify as `ToolCall`.
        for node_type in ["template_tool_schema", "ds4_tool_schema", "ds41_tool_schema", "muse_tool_schema", "minimax_tool_schema"] {
            let spec = NativeConstraint(serde_json::json!({
                "type": "structural_tag",
                "format": {
                    "type": "tag",
                    "begin": "<tool_call>lookup",
                    "content": { "type": node_type, "strict": true, "json_schema": { "type": "object" } },
                    "end": "</tool_call>"
                }
            }).to_string());
            assert_eq!(classify_grammar_kind(&spec), GrammarKind::ToolCall, "{node_type}");
        }

        let mut scripted = State::scripted_for_test(64, vec![6], vec![10, 42, 11])
            .with_reasoning_close_for_test(42);
        assert!(scripted.in_reasoning());
        assert_eq!(scripted.phase(), GenerationPhase::Reasoning);
        scripted.accept(10).unwrap();
        assert!(scripted.in_reasoning());
        scripted.accept(42).unwrap();
        assert!(!scripted.in_reasoning());
        assert_eq!(scripted.phase(), GenerationPhase::Answer);
    }

    #[test]
    fn constrained_round_trace_json_contract_matches_phase0_schema() {
        let record = ConstrainedRoundRecord {
            r#type: "constrained_round",
            family: "qwen4",
            lane: 0,
            requests: vec![ConstrainedMemberTrace {
                id: 7,
                grammar_kind: GrammarKind::JsonSchema,
                stop_ids: vec![151645],
                min_tokens: 0,
                ignore_eos: false,
                remaining_capacity: 128,
                in_reasoning: false,
                phase: GenerationPhase::Answer,
                raw_draft_len: 5,
                verified_draft_len: 0,
                accepted_drafts: 0,
                truncation_reason: TruncationReason::GrammarViolation,
                grammar_truncated_at: Some(0),
                grammar_truncated_source: TruncatedSource::Neural,
                all_masks_none: false,
                forced_unaccepted_tokens: 1,
            }],
        };
        let value = serde_json::to_value(&record).unwrap();
        assert_eq!(value["type"], "constrained_round");
        assert_eq!(value["family"], "qwen4");
        assert_eq!(value["lane"], 0);
        let req = &value["requests"][0];
        assert_eq!(req["grammar_kind"], "json_schema");
        assert_eq!(req["phase"], "answer");
        assert_eq!(req["truncation_reason"], "grammar_violation");
        assert_eq!(req["grammar_truncated_at"], 0);
        assert_eq!(req["grammar_truncated_source"], "neural");
        assert_eq!(req["remaining_capacity"], 128);
        assert_eq!(req["forced_unaccepted_tokens"], 1);
    }
}
