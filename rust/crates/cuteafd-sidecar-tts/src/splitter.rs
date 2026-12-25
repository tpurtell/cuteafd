//! Sentence-boundary text splitter and per-piece `max_frames` safety cap (`#1293` RFC §2.1).
//!
//! Splits long inputs into pieces targeting <= ~20 s (~250 frames; max ~220 text chars/piece)
//! so single utterances remain bounded inside the decoder workspace and runaway missed-EOS
//! loops are structurally impossible.

pub const MAX_PIECE_CHARS: usize = 220;
pub const MIN_CLAUSE_FLUSH_CHARS: usize = 80;
pub const MIN_PIECE_FRAMES: u32 = 64;
pub const MAX_PIECE_FRAMES: u32 = 400;

/// Exact per-piece `max_frames` cap from RFC §2.1:
/// `min(400, max(64, ceil(piece_text_tokens * 6.0) + 48))`.
pub fn piece_max_frames(piece_text_tokens: usize) -> u32 {
    let scaled = ((piece_text_tokens as f64) * 6.0).ceil() as u64;
    let raw = scaled.saturating_add(48);
    raw.clamp(u64::from(MIN_PIECE_FRAMES), u64::from(MAX_PIECE_FRAMES)) as u32
}

fn is_sentence_terminator(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '。' | '！' | '？' | '\n')
}

fn is_closing_punct(c: char) -> bool {
    matches!(
        c,
        '"' | '\'' | ')' | ']' | '}' | '”' | '’' | '»' | '》' | '」' | '』' | '）' | '】'
    )
}

fn is_clause_separator(c: char) -> bool {
    matches!(c, ';' | ':' | ',' | '；' | '：' | '，' | '、' | '—' | '–')
}

/// Split `input` at sentence boundaries into pieces of at most `max_chars` Unicode
/// scalar values, merging short adjacent sentences so prosody stays natural while
/// falling back cleanly to clause punctuation, whitespace, or char boundaries on
/// very long punctuation-free clauses.
pub fn split_text_into_pieces(input: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(1);
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.chars().count() <= max_chars {
        return vec![trimmed.to_owned()];
    }

    let raw_spans = split_sentence_spans(trimmed);
    let mut pieces = Vec::new();
    let mut cur_range: Option<(usize, usize)> = None;

    let flush = |range: &mut Option<(usize, usize)>, out: &mut Vec<String>| {
        if let Some((start, end)) = range.take() {
            let s = trimmed[start..end].trim();
            if !s.is_empty() {
                out.push(s.to_owned());
            }
        }
    };

    for (s_start, s_end) in raw_spans {
        let s = &trimmed[s_start..s_end];
        let s_chars = s.chars().count();
        if s_chars <= max_chars {
            match cur_range {
                None => {
                    cur_range = Some((s_start, s_end));
                }
                Some((cs, _ce)) => {
                    // Preserve the exact original separator between adjacent spans
                    // (e.g. zero-width separator on CJK or internal punctuation, or original whitespace).
                    if trimmed[cs..s_end].chars().count() <= max_chars {
                        cur_range = Some((cs, s_end));
                    } else {
                        flush(&mut cur_range, &mut pieces);
                        cur_range = Some((s_start, s_end));
                    }
                }
            }
        } else {
            flush(&mut cur_range, &mut pieces);
            for sub in split_long_sentence(s, max_chars) {
                let sub_t = sub.trim();
                if !sub_t.is_empty() {
                    pieces.push(sub_t.to_owned());
                }
            }
        }
    }
    flush(&mut cur_range, &mut pieces);
    pieces
}

/// Split `input` on sentence boundaries without coalescing separate sentences
/// into a single `max_chars` block (used for incremental `response_format=pcm`
/// streaming so chunk 0 starts streaming as soon as sentence 0 decodes).
/// Individual sentences exceeding `max_chars` still split on clause/word/char
/// boundaries.
pub fn split_sentences(input: &str, max_chars: usize) -> Vec<String> {
    let max_chars = max_chars.max(1);
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let raw_spans = split_sentence_spans(trimmed);
    let mut pieces = Vec::new();
    for (s_start, s_end) in raw_spans {
        let s = trimmed[s_start..s_end].trim();
        if s.is_empty() {
            continue;
        }
        if s.chars().count() <= max_chars {
            pieces.push(s.to_owned());
        } else {
            for sub in split_long_sentence(s, max_chars) {
                let sub_t = sub.trim();
                if !sub_t.is_empty() {
                    pieces.push(sub_t.to_owned());
                }
            }
        }
    }
    pieces
}

fn is_orphan_closing_only(text: &str) -> bool {
    !text.is_empty() && text.chars().all(|c| is_closing_punct(c) || c.is_whitespace())
}

/// Incremental sentence/clause splitter for streaming LLM text deltas
/// (`/v1/realtime` `Synthesizer`).
///
/// Emits complete sentences immediately on sentence terminators while:
/// - deferring a trailing `.` after an ASCII letter or digit (`"3."`, `"api."`)
///   until the next delta arrives (or [`Self::finish`]) so decimals (`"3.14"`),
///   versions (`"v2.0"`), and hostnames (`"api.example.com"`) never split
///   across token boundaries;
/// - preserving internal periods (`"api.example.com"`, `"v2.0"`) and numeric
///   thousands commas (`"1,000"`);
/// - flushing long sentences early on clause separators once buffered length
///   reaches [`MIN_CLAUSE_FLUSH_CHARS`], or on word/char boundaries at
///   `max_chars`;
/// - skipping stray closing-punctuation-only fragments after an emitted piece.
#[derive(Debug, Clone)]
pub struct StreamingSentenceSplitter {
    max_chars: usize,
    clause_flush_chars: usize,
    buf: String,
    emitted_any: bool,
}

impl StreamingSentenceSplitter {
    pub fn new(max_chars: usize) -> Self {
        let max_chars = max_chars.max(1);
        Self {
            max_chars,
            clause_flush_chars: MIN_CLAUSE_FLUSH_CHARS.min(max_chars).max(1),
            buf: String::new(),
            emitted_any: false,
        }
    }

    pub fn push(&mut self, delta: &str) -> Vec<String> {
        if delta.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(delta);
        let mut out = Vec::new();
        self.drain_ready(&mut out);
        out
    }

    pub fn finish(&mut self) -> Vec<String> {
        let rem = std::mem::take(&mut self.buf);
        let mut out = Vec::new();
        for piece in split_sentences(&rem, self.max_chars) {
            if self.emitted_any && is_orphan_closing_only(&piece) {
                continue;
            }
            self.emitted_any = true;
            out.push(piece);
        }
        out
    }

    /// True when the pending buffer ends with an ASCII-alphanumeric period
    /// (`"First sentence."`, `"api."`) deferred strictly for cross-delta
    /// decimal/hostname disambiguation.
    pub fn has_pending_period(&self) -> bool {
        let trimmed = self.buf.trim_end();
        let mut iter = trimmed.chars().rev();
        matches!(
            (iter.next(), iter.next()),
            (Some('.'), Some(prev)) if prev.is_ascii_alphanumeric()
        )
    }

    /// Flush a deferred trailing-period sentence after an idle lookahead
    /// timeout (e.g. a generation pause in `/v1/realtime` after `"First sentence."`)
    /// so first audio is not stalled waiting for the next token or EOF.
    pub fn flush_pending_period(&mut self) -> Vec<String> {
        if !self.has_pending_period() {
            return Vec::new();
        }
        self.finish()
    }

    fn emit_chunk(&mut self, raw: &str, out: &mut Vec<String>) {
        let trimmed = raw.trim();
        if trimmed.is_empty() || (self.emitted_any && is_orphan_closing_only(trimmed)) {
            return;
        }
        if trimmed.chars().count() <= self.max_chars {
            self.emitted_any = true;
            out.push(trimmed.to_owned());
        } else {
            for sub in split_long_sentence(trimmed, self.max_chars) {
                let sub_t = sub.trim();
                if sub_t.is_empty() || (self.emitted_any && is_orphan_closing_only(sub_t)) {
                    continue;
                }
                self.emitted_any = true;
                out.push(sub_t.to_owned());
            }
        }
    }

    fn drain_ready(&mut self, out: &mut Vec<String>) {
        loop {
            let lead_ws = self.buf.len() - self.buf.trim_start().len();
            if lead_ws > 0 {
                self.buf.drain(..lead_ws);
            }
            if self.buf.is_empty() {
                break;
            }
            let chars: Vec<(usize, char)> = self.buf.char_indices().collect();
            let mut sentence_cut: Option<usize> = None;
            let mut defer_trailing_decimal = false;
            for i in 0..chars.len() {
                let c = chars[i].1;
                if !is_sentence_terminator(c) {
                    continue;
                }
                if c == '.' {
                    if i > 0
                        && i + 1 < chars.len()
                        && chars[i - 1].1.is_ascii_alphanumeric()
                        && chars[i + 1].1.is_ascii_alphanumeric()
                    {
                        continue;
                    }
                    if i + 1 == chars.len() && i > 0 && chars[i - 1].1.is_ascii_alphanumeric() {
                        defer_trailing_decimal = true;
                        break;
                    }
                }
                let mut end_i = i + 1;
                while end_i < chars.len()
                    && (is_sentence_terminator(chars[end_i].1) || is_closing_punct(chars[end_i].1))
                {
                    if chars[end_i].1 == '\n' && c != '\n' {
                        break;
                    }
                    end_i += 1;
                }
                let end_byte = if end_i < chars.len() {
                    chars[end_i].0
                } else {
                    self.buf.len()
                };
                sentence_cut = Some(end_byte);
                break;
            }
            if let Some(end_byte) = sentence_cut {
                let head = self.buf[..end_byte].to_owned();
                self.buf.drain(..end_byte);
                self.emit_chunk(&head, out);
                continue;
            }
            if defer_trailing_decimal && chars.len() < self.max_chars {
                break;
            }

            // Flush long clauses early at clause punctuation once buffer reaches
            // `clause_flush_chars` (avoiding numeric thousands commas like "1,000").
            if chars.len() >= self.clause_flush_chars {
                let min_idx = (self.clause_flush_chars / 2).max(1);
                let upper = chars.len().min(self.max_chars);
                let mut clause_cut: Option<usize> = None;
                for idx in (min_idx..upper).rev() {
                    let c = chars[idx].1;
                    if !is_clause_separator(c) {
                        continue;
                    }
                    if c == ',' && idx > 0 && chars[idx - 1].1.is_ascii_digit() {
                        if idx + 1 >= chars.len() || chars[idx + 1].1.is_ascii_digit() {
                            continue;
                        }
                    }
                    let end_i = idx + 1;
                    clause_cut = Some(if end_i < chars.len() {
                        chars[end_i].0
                    } else {
                        self.buf.len()
                    });
                    break;
                }
                if let Some(cut_byte) = clause_cut {
                    let head = self.buf[..cut_byte].to_owned();
                    self.buf.drain(..cut_byte);
                    self.emit_chunk(&head, out);
                    continue;
                }
            }

            // Hard bound at `max_chars` when no sentence or clause break exists.
            if chars.len() >= self.max_chars {
                let mut cut_idx = None;
                for idx in (1..=self.max_chars).rev() {
                    let c = if idx < chars.len() { chars[idx].1 } else { ' ' };
                    if c.is_whitespace() {
                        cut_idx = Some(idx);
                        break;
                    }
                }
                let cut_idx = cut_idx.unwrap_or(self.max_chars).min(chars.len());
                let cut_byte = if cut_idx < chars.len() {
                    chars[cut_idx].0
                } else {
                    self.buf.len()
                };
                let head = self.buf[..cut_byte].to_owned();
                self.buf.drain(..cut_byte);
                self.emit_chunk(&head, out);
                continue;
            }

            break;
        }
    }
}

fn trim_span_bounds(text: &str, start: usize, end: usize) -> Option<(usize, usize)> {
    let slice = &text[start..end];
    let trimmed_start = slice.trim_start();
    if trimmed_start.is_empty() {
        return None;
    }
    let lead = slice.len() - trimmed_start.len();
    let trimmed_both = trimmed_start.trim_end();
    let s = start + lead;
    let e = s + trimmed_both.len();
    Some((s, e))
}

fn split_sentence_spans(text: &str) -> Vec<(usize, usize)> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;

    while i < chars.len() {
        let (_byte_idx, c) = chars[i];
        if is_sentence_terminator(c) {
            // Avoid splitting decimal numbers ("3.14"), version strings ("v2.0"),
            // or internal domain/identifier periods ("example.com").
            if c == '.' && i > 0 && i + 1 < chars.len() {
                let prev = chars[i - 1].1;
                let next = chars[i + 1].1;
                if prev.is_ascii_alphanumeric() && next.is_ascii_alphanumeric() {
                    i += 1;
                    continue;
                }
            }
            // Absorb repeated terminators ("...", "?!") and trailing closing quotes/brackets
            let mut end_i = i + 1;
            while end_i < chars.len()
                && (is_sentence_terminator(chars[end_i].1) || is_closing_punct(chars[end_i].1))
            {
                if chars[end_i].1 == '\n' && c != '\n' {
                    break;
                }
                end_i += 1;
            }
            let end_byte = if end_i < chars.len() {
                chars[end_i].0
            } else {
                text.len()
            };
            if let Some(span) = trim_span_bounds(text, start, end_byte) {
                out.push(span);
            }
            start = end_byte;
            i = end_i;
            continue;
        }
        i += 1;
    }

    if start < text.len() {
        if let Some(span) = trim_span_bounds(text, start, text.len()) {
            out.push(span);
        }
    }
    out
}

fn split_long_sentence(text: &str, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text.trim();
    while !rest.is_empty() {
        let chars: Vec<(usize, char)> = rest.char_indices().collect();
        if chars.len() <= max_chars {
            out.push(rest.to_owned());
            break;
        }
        // Prefer splitting at the last clause separator inside [max_chars/3 .. max_chars],
        // else last whitespace inside (0 .. max_chars], else exact char boundary max_chars.
        let min_clause = max_chars / 3;
        let mut split_at = None;
        for idx in (min_clause..max_chars).rev() {
            if is_clause_separator(chars[idx].1) {
                split_at = Some(idx + 1);
                break;
            }
        }
        if split_at.is_none() {
            for idx in (1..=max_chars).rev() {
                let c = if idx < chars.len() { chars[idx].1 } else { ' ' };
                if c.is_whitespace() {
                    split_at = Some(idx);
                    break;
                }
            }
        }
        let cut_idx = split_at.unwrap_or(max_chars).min(chars.len());
        let cut_byte = if cut_idx < chars.len() {
            chars[cut_idx].0
        } else {
            rest.len()
        };
        let head = rest[..cut_byte].trim();
        if !head.is_empty() {
            out.push(head.to_owned());
        }
        rest = rest[cut_byte..].trim();
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn piece_max_frames_matches_rfc_formula_exactly() {
        assert_eq!(piece_max_frames(0), 64);
        assert_eq!(piece_max_frames(1), 64);
        assert_eq!(piece_max_frames(2), 64);
        assert_eq!(piece_max_frames(3), 66); // ceil(18) + 48 = 66
        assert_eq!(piece_max_frames(10), 108);
        assert_eq!(piece_max_frames(50), 348);
        assert_eq!(piece_max_frames(58), 396);
        assert_eq!(piece_max_frames(59), 400); // min(400, 354 + 48 = 402)
        assert_eq!(piece_max_frames(500), 400);
    }

    #[test]
    fn splits_multisentence_and_preserves_decimals_and_cjk() {
        // Short text stays a single piece.
        let short = "Pi is 3.14159! That is exact.";
        assert_eq!(split_text_into_pieces(short, MAX_PIECE_CHARS), vec![short]);

        // Multi-sentence > 220 chars splits cleanly on sentence boundaries, not inside 3.14.
        let s1 = "In 2026, the measured ratio was 3.14159 across every benchmark run on the cluster.";
        let s2 = "The second sentence explains why sentence-boundary splitting keeps pieces under twenty seconds.";
        let s3 = "Finally, the third sentence verifies that long multi-sentence passages concatenate cleanly without truncation.";
        let combined = format!("{s1} {s2} {s3}");
        assert!(combined.chars().count() > MAX_PIECE_CHARS);
        let pieces = split_text_into_pieces(&combined, MAX_PIECE_CHARS);
        assert_eq!(pieces.len(), 2);
        assert!(pieces.iter().all(|p| p.chars().count() <= MAX_PIECE_CHARS));
        assert!(pieces[0].contains("3.14159"));
        assert!(pieces[0].ends_with('.'));
        assert_eq!(pieces[1], s3);

        // CJK sentence punctuation
        let cjk = format!(
            "{}。{}！{}？",
            "今天天气很好我们去公园散步吧".repeat(8),
            "明天还会继续出太阳".repeat(8),
            "后天可能会下一点小雨".repeat(8)
        );
        let cjk_pieces = split_text_into_pieces(&cjk, MAX_PIECE_CHARS);
        assert!(cjk_pieces.len() >= 2);
        assert!(cjk_pieces.iter().all(|p| p.chars().count() <= MAX_PIECE_CHARS));
    }

    #[test]
    fn splits_very_long_clause_without_terminators_on_clause_or_space_boundary() {
        let clause = format!(
            "{}, {}, {}",
            "alpha beta gamma delta".repeat(6),
            "epsilon zeta eta theta".repeat(6),
            "iota kappa lambda mu".repeat(6)
        );
        let pieces = split_text_into_pieces(&clause, MAX_PIECE_CHARS);
        assert!(pieces.len() >= 2);
        assert!(pieces.iter().all(|p| !p.is_empty() && p.chars().count() <= MAX_PIECE_CHARS));

        // Pure unspaced string falls back to exact char count without panicking on UTF-8.
        let dense = "你".repeat(500);
        let dense_pieces = split_text_into_pieces(&dense, MAX_PIECE_CHARS);
        assert_eq!(dense_pieces.len(), 3);
        assert_eq!(dense_pieces[0].chars().count(), 220);
        assert_eq!(dense_pieces[1].chars().count(), 220);
        assert_eq!(dense_pieces[2].chars().count(), 60);
    }

    #[test]
    fn preserves_internal_periods_and_original_separators_in_long_inputs() {
        // Internal periods like example.com and sub.domain.org must never become "example. com".
        let s1 = "Check https://api.example.com and docs.sub.domain.org for full v2.0 release notes.";
        let s2 = "The second sentence adds enough length so the overall input crosses the 220-character splitting threshold.";
        let s3 = "The third sentence confirms merging keeps exact separators without inserting spaces where none existed.";
        let combined = format!("{s1} {s2} {s3}");
        assert!(combined.chars().count() > MAX_PIECE_CHARS);
        let pieces = split_text_into_pieces(&combined, MAX_PIECE_CHARS);
        assert_eq!(pieces.len(), 2);
        assert!(pieces[0].contains("https://api.example.com"), "got {:?}", pieces[0]);
        assert!(pieces[0].contains("docs.sub.domain.org"), "got {:?}", pieces[0]);
        assert!(!pieces[0].contains("example. com"), "got {:?}", pieces[0]);
        assert_eq!(pieces[0], format!("{s1} {s2}"));
        assert_eq!(pieces[1], s3);

        // Zero-whitespace boundaries (e.g. "Alpha!Beta" or CJK "你好。世界") must keep their
        // original zero-width separator when merged into the same piece.
        let no_space_long = format!(
            "Alpha!Beta?Gamma. {} {} {}",
            "Padding sentence one ensures total length crosses two hundred twenty characters cleanly.",
            "Padding sentence two ensures a second piece is emitted after the first piece fills up.",
            "Padding sentence three confirms the multi-piece path actually ran across boundaries."
        );
        assert!(no_space_long.chars().count() > MAX_PIECE_CHARS);
        let no_space_pieces = split_text_into_pieces(&no_space_long, MAX_PIECE_CHARS);
        assert!(no_space_pieces.len() >= 2);
        assert!(
            no_space_pieces[0].starts_with("Alpha!Beta?Gamma."),
            "zero-width separator was corrupted: {:?}",
            no_space_pieces[0]
        );

        let cjk_merged = format!(
            "你好。世界！{}。{}",
            "今天天气很好我们去公园散步吧".repeat(10),
            "明天还会继续出太阳我们再去爬山".repeat(10)
        );
        let cjk_pieces = split_text_into_pieces(&cjk_merged, MAX_PIECE_CHARS);
        assert!(cjk_pieces.len() >= 2);
        assert!(
            cjk_pieces[0].starts_with("你好。世界！"),
            "CJK merge must not inject ASCII spaces: {:?}",
            cjk_pieces[0]
        );
    }

    #[test]
    fn split_sentences_emits_each_sentence_without_coalescing_and_protects_decimals() {
        let short_multi = "Hello world. Pi is 3.14159! Visit api.example.com now?";
        assert_eq!(
            split_sentences(short_multi, MAX_PIECE_CHARS),
            vec![
                "Hello world.",
                "Pi is 3.14159!",
                "Visit api.example.com now?",
            ]
        );
        let cjk = "今天天气很好。明天去公园！";
        assert_eq!(
            split_sentences(cjk, MAX_PIECE_CHARS),
            vec!["今天天气很好。", "明天去公园！"]
        );
        assert!(split_sentences("   \n\t ", MAX_PIECE_CHARS).is_empty());
    }

    #[test]
    fn streaming_sentence_splitter_handles_deltas_decimals_clauses_cjk_and_orphans() {
        // 1. Token-by-token English with split decimal ("3" + "." + "14")
        let mut s = StreamingSentenceSplitter::new(MAX_PIECE_CHARS);
        assert!(s.push("Pi").is_empty());
        assert!(s.push(" is 3").is_empty());
        assert!(s.push(".").is_empty(), "must defer trailing dot after digit");
        assert!(s.push("14").is_empty(), "3.14 must stay intact");
        assert_eq!(s.push("!"), vec!["Pi is 3.14!"]);
        assert!(s.push(" Second").is_empty());
        assert!(
            s.push(" sentence.").is_empty(),
            "ambiguous ASCII letter period waits one char or EOF for disambiguation"
        );
        assert_eq!(s.push("\""), vec!["Second sentence.\""]);
        assert!(s.finish().is_empty());

        // 1b. Hostname split across deltas at a period ("api." + "example.com") stays intact,
        // while a period followed by whitespace flushes immediately, and an idle timeout
        // flushes a pending trailing period cleanly without flushing non-period partials.
        let mut host = StreamingSentenceSplitter::new(MAX_PIECE_CHARS);
        assert!(
            host.push("Visit api.").is_empty(),
            "must defer trailing period after ASCII letter"
        );
        assert!(host.has_pending_period());
        assert_eq!(
            host.push("example.com now?"),
            vec!["Visit api.example.com now?"]
        );
        assert!(!host.has_pending_period());
        assert!(host.push("Done.").is_empty());
        assert!(host.has_pending_period());
        assert_eq!(host.push(" Next"), vec!["Done."]);
        assert!(!host.has_pending_period());
        assert!(
            host.flush_pending_period().is_empty(),
            "non-period partial must not flush on idle period timeout"
        );
        assert_eq!(host.finish(), vec!["Next"]);

        let mut idle = StreamingSentenceSplitter::new(MAX_PIECE_CHARS);
        assert!(idle.push("First sentence.").is_empty());
        assert!(idle.has_pending_period());
        assert_eq!(idle.flush_pending_period(), vec!["First sentence."]);
        assert!(!idle.has_pending_period());
        assert!(idle.finish().is_empty());

        // 1c. Orphan closing quote after an already-emitted exclamation is skipped.
        let mut orphan = StreamingSentenceSplitter::new(MAX_PIECE_CHARS);
        assert_eq!(orphan.push("He shouted \"hi!"), vec!["He shouted \"hi!"]);
        assert!(orphan.push("\"").is_empty());
        assert!(
            orphan.finish().is_empty(),
            "orphan closing quote after emitted sentence must be skipped"
        );

        // 2. Trailing decimal at EOF flushes cleanly on finish()
        let mut s2 = StreamingSentenceSplitter::new(MAX_PIECE_CHARS);
        assert!(s2.push("The answer is 3.").is_empty());
        assert_eq!(s2.finish(), vec!["The answer is 3."]);

        // 3. CJK streaming emits immediately on '。' while retaining tail
        let mut s3 = StreamingSentenceSplitter::new(MAX_PIECE_CHARS);
        assert!(s3.push("今天天气很好").is_empty());
        assert_eq!(s3.push("。明天"), vec!["今天天气很好。"]);
        assert_eq!(s3.finish(), vec!["明天"]);

        // 4. Long clause flushes early at comma once >= MIN_CLAUSE_FLUSH_CHARS,
        // without splitting numeric thousands commas ("1,000").
        let mut s4 = StreamingSentenceSplitter::new(MAX_PIECE_CHARS);
        let long_clause = format!(
            "We measured 1,000 samples across the entire cluster {}, and latency dropped sharply",
            "with steady utilization"
        );
        assert!(long_clause.chars().count() >= MIN_CLAUSE_FLUSH_CHARS);
        let emitted = s4.push(&long_clause);
        assert_eq!(emitted.len(), 1);
        assert!(emitted[0].contains("1,000"), "got {:?}", emitted[0]);
        assert!(emitted[0].ends_with(','), "got {:?}", emitted[0]);
        assert_eq!(s4.finish(), vec!["and latency dropped sharply"]);

        // 5. Long unpunctuated stream flushes at word boundary <= max_chars.
        let mut s5 = StreamingSentenceSplitter::new(MAX_PIECE_CHARS);
        let unpunctuated = "alpha beta gamma delta ".repeat(15);
        let first = s5.push(&unpunctuated);
        assert!(!first.is_empty());
        assert!(first.iter().all(|p| p.chars().count() <= MAX_PIECE_CHARS));
        let rest = s5.finish();
        assert!(rest.iter().all(|p| p.chars().count() <= MAX_PIECE_CHARS));

        // 6. Pure whitespace produces zero pieces.
        let mut s6 = StreamingSentenceSplitter::new(MAX_PIECE_CHARS);
        assert!(s6.push("  \t ").is_empty());
        assert!(s6.finish().is_empty());
    }
}
