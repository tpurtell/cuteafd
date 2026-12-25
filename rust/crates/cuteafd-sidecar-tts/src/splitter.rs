//! Sentence-boundary text splitter and per-piece `max_frames` safety cap (`#1293` RFC §2.1).
//!
//! Splits long inputs into pieces targeting <= ~20 s (~250 frames; max ~220 text chars/piece)
//! so single utterances remain bounded inside the decoder workspace and runaway missed-EOS
//! loops are structurally impossible.

pub const MAX_PIECE_CHARS: usize = 220;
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

    let raw_sentences = split_sentences(trimmed);
    let mut pieces = Vec::new();
    let mut current = String::new();
    let mut current_chars = 0usize;

    let flush = |cur: &mut String, cur_chars: &mut usize, out: &mut Vec<String>| {
        let s = cur.trim();
        if !s.is_empty() {
            out.push(s.to_owned());
        }
        cur.clear();
        *cur_chars = 0;
    };

    for sentence in raw_sentences {
        let s = sentence.trim();
        if s.is_empty() {
            continue;
        }
        let s_chars = s.chars().count();
        if s_chars <= max_chars {
            if current_chars == 0 {
                current.push_str(s);
                current_chars = s_chars;
            } else if current_chars + 1 + s_chars <= max_chars {
                current.push(' ');
                current.push_str(s);
                current_chars += 1 + s_chars;
            } else {
                flush(&mut current, &mut current_chars, &mut pieces);
                current.push_str(s);
                current_chars = s_chars;
            }
        } else {
            flush(&mut current, &mut current_chars, &mut pieces);
            for sub in split_long_sentence(s, max_chars) {
                let sub_t = sub.trim();
                if !sub_t.is_empty() {
                    pieces.push(sub_t.to_owned());
                }
            }
        }
    }
    flush(&mut current, &mut current_chars, &mut pieces);
    pieces
}

fn split_sentences(text: &str) -> Vec<String> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;

    while i < chars.len() {
        let (byte_idx, c) = chars[i];
        if is_sentence_terminator(c) {
            // Avoid splitting decimal numbers like "3.14" or "v2.0"
            if c == '.' && i > 0 && i + 1 < chars.len() {
                let prev = chars[i - 1].1;
                let next = chars[i + 1].1;
                if prev.is_ascii_digit() && next.is_ascii_digit() {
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
            let slice = text[start..end_byte].trim();
            if !slice.is_empty() {
                out.push(slice.to_owned());
            }
            start = end_byte;
            i = end_i;
            continue;
        }
        let _ = byte_idx;
        i += 1;
    }

    if start < text.len() {
        let tail = text[start..].trim();
        if !tail.is_empty() {
            out.push(tail.to_owned());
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
}
