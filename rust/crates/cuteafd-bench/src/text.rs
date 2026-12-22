//! Deterministic real prompt material and unique tags for cold prefixes.
use std::sync::OnceLock;

pub const PROMPT_CONTENT: &str = "realistic-v1";
const CHUNK_TOKENS: usize = 32;

// Prompt construction is synchronous, before requests fan out to workers.
// Scope the entire check so shared helpers inherit the caller's stream.
tokio::task_local! {
    static STREAM: (String, std::cell::Cell<u64>);
}

#[derive(Default)]
struct NonceStreams(std::sync::Mutex<std::collections::BTreeMap<&'static str, u64>>);

impl NonceStreams {
    fn run<T>(&self, seed: &str, name: &'static str, f: impl FnOnce() -> T) -> T {
        // Repeated passes on a server must remain cold, even after cancellation.
        let attempt = {
            let mut counts = self.0.lock().expect("nonce stream counters");
            let count = counts.entry(name).or_default();
            *count += 1;
            *count
        };
        let prefix = prompt_sha256(&format!("{seed}/{name}/{attempt}"));
        STREAM.sync_scope((prefix, std::cell::Cell::new(0)), f)
    }
}

/// Optional checks (in particular spec_lossless) cannot advance another
/// check's seeded prompts. Names are static benchmark IDs, never run IDs.
pub(crate) fn with_nonce_stream<T>(name: &'static str, f: impl FnOnce() -> T) -> T {
    static STREAMS: NonceStreams = NonceStreams(std::sync::Mutex::new(std::collections::BTreeMap::new()));
    match std::env::var("CUTEAFD_BENCH_NONCE_SEED") {
        Ok(seed) if !seed.is_empty() => STREAMS.run(&seed, name, f),
        _ => f(),
    }
}

/// A short unique tag for one request.
pub fn nonce() -> String {
    if let Ok(tag) = STREAM.try_with(|(prefix, count)| {
        let i = count.get();
        count.set(i + 1);
        format!("{}-{i:010}", &prefix[..16])
    }) {
        return tag;
    }
    // Standalone requests outside the in-server panel runner (e.g. sweep).
    if let Ok(seed) = std::env::var("CUTEAFD_BENCH_NONCE_SEED") {
        if !seed.is_empty() {
            static SEQUENCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let index = SEQUENCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return format!("{seed}-{index:010}");
        }
    }
    uuid::Uuid::new_v4().simple().to_string()[..10].to_string()
}

/// The fixed decode prompt set behind [`decode_nonce`]. Bump it with any change
/// to the derivation, to the labels callers pass or to the prompt text behind
/// them: decode rates measured under different sets are not comparable.
pub const DECODE_PROMPTS: &str = "decode-fixed-v1";

/// The tag of one timed decode request (or its warm-up), named by `label`.
///
/// A greedy decode's text follows its prompt, and its draft acceptance follows
/// the text, so a random [`nonce`] moved single-stream decode rates by up to
/// half between launches. This tag is the same in every launch and version (of
/// [`DECODE_PROMPTS`]) and deliberately ignores `CUTEAFD_BENCH_NONCE_SEED`.
/// Distinct labels still give distinct prompts, so no two requests of one
/// server instance share a cached prefix as long as callers scope labels by
/// measurement, attempt and pass. The tag keeps the random nonce's form (ten
/// lowercase hex digits), so prompts tokenize alike.
pub fn decode_nonce(label: &str) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(format!("{DECODE_PROMPTS}/{label}").as_bytes()))[..10].to_string()
}

/// SHA-256 of one exact request text: the prompt identity a card records.
pub fn prompt_sha256(text: &str) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(text.as_bytes()))
}

/// SHA-256 over a wave's exact request texts, in stream order: one text's
/// [`prompt_sha256`] for a single stream, else over the length-prefixed texts.
pub fn prompts_sha256(texts: &[String]) -> String {
    use sha2::{Digest, Sha256};
    if let [text] = texts { return prompt_sha256(text); }
    let mut hash = Sha256::new();
    for text in texts {
        hash.update((text.len() as u64).to_le_bytes());
        hash.update(text.as_bytes());
    }
    format!("{:x}", hash.finalize())
}

/// SHA-256 over a wave's exact generated outputs `(content, reasoning)`, in
/// stream order, length-prefixed so boundary shifts cannot collide.
pub fn outputs_sha256(outputs: &[(&str, &str)]) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update((outputs.len() as u64).to_le_bytes());
    for (content, reasoning) in outputs {
        hash.update((content.len() as u64).to_le_bytes());
        hash.update(content.as_bytes());
        hash.update((reasoning.len() as u64).to_le_bytes());
        hash.update(reasoning.as_bytes());
    }
    format!("{:x}", hash.finalize())
}

struct Bank {
    text: &'static str,
    offsets: Vec<usize>,
}

fn banks() -> &'static [Bank; 3] {
    static BANKS: OnceLock<[Bank; 3]> = OnceLock::new();
    BANKS.get_or_init(|| {
        [
            (include_str!("../assets/corpus/code.txt"), include_str!("../assets/corpus/code.offsets.json")),
            (include_str!("../assets/corpus/agentic.txt"), include_str!("../assets/corpus/agentic.offsets.json")),
            (include_str!("../assets/corpus/prose.txt"), include_str!("../assets/corpus/prose.offsets.json")),
        ].map(|(text, offsets)| Bank {
            text, offsets: serde_json::from_str(offsets).expect("embedded corpus offsets"),
        })
    })
}

/// About `tokens` reference tokens of literal source code, tool transcripts or
/// technical prose. Consecutive seeds rotate the initial kind; the remaining
/// seed bits choose a starting chunk. Each bank is exhausted once before moving
/// to the next kind. Very long contexts repeat only after all three banks.
///
/// Fixed reference-token byte boundaries normalize density across kinds while
/// retaining the server's existing two-point length fit for its own tokenizer.
pub fn corpus(seed: u64, tokens: usize) -> String {
    let mut remaining = tokens.div_ceil(CHUNK_TOKENS);
    let mut kind = (seed % 3) as usize;
    let offset = (seed / 3).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    let mut out = String::with_capacity(tokens.saturating_mul(4));
    while remaining > 0 {
        let bank = &banks()[kind];
        let chunks = bank.offsets.len() - 1;
        let start = (offset % chunks as u64) as usize;
        let take = remaining.min(chunks);
        let tail = take.min(chunks - start);
        out.push_str(&bank.text[bank.offsets[start]..bank.offsets[start + tail]]);
        if tail < take {
            out.push_str(&bank.text[..bank.offsets[take - tail]]);
        }
        remaining -= take;
        kind = (kind + 1) % 3;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::{Digest, Sha256};

    #[test]
    fn corpus_is_deterministic_and_nonce_is_unique() {
        assert_eq!(corpus(7, 8192), corpus(7, 8192));
        assert_ne!(corpus(7, 8192), corpus(10, 8192));
        assert_ne!(nonce(), nonce());
        assert!(corpus(0, 0).is_empty());
    }

    #[test]
    fn seeded_panel_prompts_match_with_and_without_speculation() {
        use crate::panels::{catalog, speed::{distinct_texts, CONTENT}};

        let arm = |drafts, seed: &str| {
            let streams = NonceStreams::default();
            let mut prompts = Vec::new();
            streams.run(seed, "baseline.card", || {
                let _ = nonce();
                streams.run(seed, "spec_lossless", || {
                    if drafts { let _ = nonce(); }
                });
                for check in ["template", "c1_c4"] {
                    prompts.push(streams.run(seed, check, nonce));
                }
                prompts.push(nonce());
            });
            for panel in catalog() {
                for _ in 0..2 {
                    streams.run(seed, panel.id(), || match panel.id() {
                        "decode_content" => prompts.extend(CONTENT.map(|(_, text)| format!("[{}] {text}", nonce()))),
                        "concurrency" => {
                            for wave in [1, 0] {
                                prompts.extend(distinct_texts(8, wave, |_| nonce()));
                            }
                        }
                        _ => prompts.push(nonce()),
                    });
                }
            }
            prompts
        };
        let off = arm(false, "pair-a");
        assert_eq!(off, arm(true, "pair-a"));
        assert_ne!(off, arm(false, "pair-b"));
        assert_eq!(off.iter().collect::<std::collections::HashSet<_>>().len(), off.len());
    }

    #[test]
    fn decode_nonces_are_fixed_distinct_and_shaped_like_random_nonces() {
        // Pinned: a change here changes every decode prompt, so it must bump DECODE_PROMPTS.
        assert_eq!(DECODE_PROMPTS, "decode-fixed-v1");
        let expected = format!("{:x}", Sha256::digest(b"decode-fixed-v1/card/a0/decode/code"))[..10].to_string();
        assert_eq!(decode_nonce("card/a0/decode/code"), expected);
        assert_eq!(decode_nonce("card/a0/decode/code"), decode_nonce("card/a0/decode/code"));
        assert_ne!(decode_nonce("card/a0/decode/code"), decode_nonce("card/a1/decode/code"));
        // The random nonce's form: ten lowercase hex digits.
        let fixed = decode_nonce("x");
        assert_eq!(fixed.len(), uuid::Uuid::new_v4().simple().to_string()[..10].len());
        assert!(fixed.chars().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()));
        assert_eq!(prompt_sha256("a"), format!("{:x}", Sha256::digest(b"a")));
        // Length-prefixed: moving a boundary between streams changes the wave digest.
        assert_ne!(prompts_sha256(&["ab".into(), "c".into()]), prompts_sha256(&["a".into(), "bc".into()]));
        assert_eq!(prompts_sha256(&["a".into()]), prompt_sha256("a"));
        assert_eq!(outputs_sha256(&[("hi", "")]), outputs_sha256(&[("hi", "")]));
        assert_ne!(outputs_sha256(&[("ab", "c")]), outputs_sha256(&[("a", "bc")]));
        assert_ne!(outputs_sha256(&[("a", ""), ("b", "")]), outputs_sha256(&[("ab", "")]));
    }

    #[test]
    fn seeds_rotate_kinds_and_offsets() {
        for seed in 0u64..9 {
            let bank = &banks()[(seed % 3) as usize];
            let text = corpus(seed, 256);
            assert!(bank.text.contains(&text), "seed {seed}");
            assert_eq!(text, corpus(seed, 256));
        }
        assert_ne!(corpus(0, 256), corpus(3, 256));
    }

    #[test]
    fn length_targeting_uses_reference_token_chunks() {
        for seed in 0u64..9 {
            let bank = &banks()[(seed % 3) as usize];
            let chunks = bank.offsets.len() - 1;
            let offset = (seed / 3).wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let start = (offset % chunks as u64) as usize;
            for tokens in [1usize, 256, 1024, 8192] {
                let take = tokens.div_ceil(CHUNK_TOKENS);
                let tail = take.min(chunks - start);
                let mut expected = bank.text[bank.offsets[start]..bank.offsets[start + tail]].to_string();
                if tail < take { expected.push_str(&bank.text[..bank.offsets[take - tail]]); }
                assert_eq!(corpus(seed, tokens), expected);
            }
        }
    }

    #[test]
    fn exhausts_distinct_banks_before_repeating_and_supports_long_context() {
        let total_chunks: usize = banks().iter().map(|b| b.offsets.len() - 1).sum();
        for seed in 0..3 {
            let first = corpus(seed, total_chunks * CHUNK_TOKENS);
            for bank in banks() {
                // Every byte appears once per bank cycle, including a rotated bank's two pieces.
                assert!(first.len() >= bank.text.len());
            }
            assert_eq!(first.len(), banks().iter().map(|b| b.text.len()).sum::<usize>());
            assert_eq!(corpus(seed, 2 * total_chunks * CHUNK_TOKENS), first.repeat(2));
            assert!(corpus(seed, 1 << 20).len() > first.len());
        }
    }

    #[test]
    fn manifest_attests_embedded_banks_and_minimum_distinct_size() {
        let manifest: serde_json::Value = serde_json::from_str(include_str!("../assets/corpus/manifest.json")).unwrap();
        assert_eq!(manifest["version"], PROMPT_CONTENT);
        for (i, bank) in banks().iter().enumerate() {
            let record = &manifest["banks"][i];
            assert!(record["reference_tokens"].as_u64().unwrap() >= 32768);
            assert_eq!(record["sha256"], format!("{:x}", Sha256::digest(bank.text.as_bytes())));
            assert_eq!(bank.offsets[0], 0);
            assert_eq!(bank.offsets.last(), Some(&bank.text.len()));
            assert!(bank.offsets.windows(2).all(|w| w[0] < w[1] && bank.text.is_char_boundary(w[1])));
        }
    }
}
