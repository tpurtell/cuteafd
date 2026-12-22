//! Request-level stop suppression (`ignore_eos` and `min_tokens`), shared by
//! every family scheduler and speculative verifier.
//!
//! Semantics match vLLM:
//! - `min_tokens`: while `generated_before < min_tokens` (0-based emitted token
//!   index), model stop/EOS token IDs are masked out of the logits before
//!   sampling (`-inf` / bit 0 in the allowed-token bitmask) and cannot trigger
//!   an EOS stop.
//! - `ignore_eos`: model stop/EOS token IDs never trigger an EOS stop (they are
//!   not masked out of logits unless `min_tokens` also masks that position).
//! - With defaults (`ignore_eos = false`, `min_tokens = 0`), every predicate is
//!   false and every mask helper returns the input mask unchanged with zero
//!   allocations.

use std::borrow::Cow;

/// Per-request EOS / minimum-length stop suppression policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StopPolicy {
    pub ignore_eos: bool,
    pub min_tokens: usize,
}

impl StopPolicy {
    /// Whether model stop/EOS token IDs must be masked out of the logits when
    /// selecting the token at 0-based emitted index `generated_before`.
    ///
    /// - `generated_before = 0` is the very first generated token (after prefill).
    /// - `min_tokens = 0` never masks.
    /// - `min_tokens = 3` masks indices `0, 1, 2` (ensuring at least 3 non-stop
    ///   tokens before EOS can be sampled at index `3`).
    #[inline]
    pub const fn eos_logit_masked(self, generated_before: usize) -> bool {
        generated_before < self.min_tokens
    }

    /// Whether a model stop/EOS token emitted at 0-based index `generated_before`
    /// is suppressed from terminating the request with `FinishReason::Stop`.
    #[inline]
    pub const fn eos_stop_suppressed(self, generated_before: usize) -> bool {
        self.ignore_eos || generated_before < self.min_tokens
    }

    /// Whether any row `j in 0..rows` of a verification step starting at
    /// `generated_before` needs `min_tokens` logit masking.
    #[inline]
    pub const fn any_row_logit_masked(self, generated_before: usize, rows: usize) -> bool {
        rows > 0 && generated_before < self.min_tokens
    }

    /// Combine `existing` (an optional grammar allowed-token bitmask) with the
    /// `min_tokens` stop-token exclusion mask for 0-based index `generated_before`.
    ///
    /// - Returns `existing` unchanged (zero allocations) when `!eos_logit_masked`,
    ///   when `vocab == 0`, or when `stop_token_ids` contains no in-vocab IDs.
    /// - When a grammar mask is present and clearing `stop_token_ids` would leave
    ///   zero allowed tokens (e.g. a completed strict schema where only EOS is
    ///   grammar-legal), keeps `existing` intact rather than producing an
    ///   unsolvable `EmptyCandidates` mask.
    /// - Clears all padding bits `>= vocab` in the final mask word.
    pub fn apply_logit_mask(
        self,
        existing: Option<Vec<u32>>,
        vocab: usize,
        stop_token_ids: &[u32],
        generated_before: usize,
    ) -> Option<Vec<u32>> {
        if !self.eos_logit_masked(generated_before)
            || vocab == 0
            || !stop_token_ids.iter().any(|&id| (id as usize) < vocab)
        {
            return existing;
        }
        let words = vocab.div_ceil(32);
        match existing {
            Some(base) => {
                if base.len() != words {
                    return Some(base);
                }
                let mut masked = base.clone();
                clear_stop_bits(&mut masked, vocab, stop_token_ids);
                if masked.iter().any(|&w| w != 0) {
                    Some(masked)
                } else {
                    Some(base)
                }
            }
            None => {
                let mut masked = vec![u32::MAX; words];
                clear_stop_bits(&mut masked, vocab, stop_token_ids);
                if masked.iter().any(|&w| w != 0) {
                    Some(masked)
                } else {
                    None
                }
            }
        }
    }

    /// Borrowed-mask twin of [`Self::apply_logit_mask`] for single-row host
    /// selection (`RetainedScores::sample`, host prefix hits). Allocates only
    /// when `min_tokens` actively masks at `generated_before`.
    pub fn apply_logit_mask_cow<'a>(
        self,
        existing: Option<&'a [u32]>,
        vocab: usize,
        stop_token_ids: &[u32],
        generated_before: usize,
    ) -> Option<Cow<'a, [u32]>> {
        if !self.eos_logit_masked(generated_before)
            || vocab == 0
            || !stop_token_ids.iter().any(|&id| (id as usize) < vocab)
        {
            return existing.map(Cow::Borrowed);
        }
        let words = vocab.div_ceil(32);
        match existing {
            Some(base) => {
                if base.len() != words {
                    return Some(Cow::Borrowed(base));
                }
                let mut masked = base.to_vec();
                clear_stop_bits(&mut masked, vocab, stop_token_ids);
                if masked.iter().any(|&w| w != 0) {
                    Some(Cow::Owned(masked))
                } else {
                    Some(Cow::Borrowed(base))
                }
            }
            None => {
                let mut masked = vec![u32::MAX; words];
                clear_stop_bits(&mut masked, vocab, stop_token_ids);
                if masked.iter().any(|&w| w != 0) {
                    Some(Cow::Owned(masked))
                } else {
                    None
                }
            }
        }
    }
}

fn clear_stop_bits(mask: &mut [u32], vocab: usize, stop_token_ids: &[u32]) {
    let rem = vocab % 32;
    if rem != 0 {
        if let Some(last) = mask.last_mut() {
            *last &= (1u32 << rem) - 1;
        }
    }
    for &id in stop_token_ids {
        let idx = id as usize;
        if idx < vocab {
            mask[idx / 32] &= !(1u32 << (idx % 32));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TargetSamplingParams;

    #[test]
    fn default_policy_is_inert_and_never_allocates_a_mask() {
        let policy = StopPolicy::default();
        for pos in 0..=8 {
            assert!(!policy.eos_logit_masked(pos));
            assert!(!policy.eos_stop_suppressed(pos));
            assert!(!policy.any_row_logit_masked(pos, 8));
            assert_eq!(policy.apply_logit_mask(None, 64, &[1, 2], pos), None);
            assert!(policy.apply_logit_mask_cow(None, 64, &[1, 2], pos).is_none());
        }
    }

    #[test]
    fn ignore_eos_suppresses_stop_without_masking_logits() {
        let policy = StopPolicy { ignore_eos: true, min_tokens: 0 };
        for pos in 0..=8 {
            assert!(!policy.eos_logit_masked(pos));
            assert!(policy.eos_stop_suppressed(pos));
            assert!(!policy.any_row_logit_masked(pos, 8));
            assert_eq!(policy.apply_logit_mask(None, 64, &[1], pos), None);
        }
    }

    #[test]
    fn min_tokens_masks_exact_prefix_and_clears_tail_bits() {
        let policy = StopPolicy { ignore_eos: false, min_tokens: 3 };
        // Non-multiple-of-32 vocab (37 tokens -> 2 words, top 27 bits of word 1 must be 0).
        let vocab = 37;
        let stops = [1, 35, 999]; // out-of-range id 999 is ignored
        for pos in 0..3 {
            assert!(policy.eos_logit_masked(pos));
            assert!(policy.eos_stop_suppressed(pos));
            let mask = policy.apply_logit_mask(None, vocab, &stops, pos).expect("masked");
            assert_eq!(mask.len(), 2);
            assert_eq!(mask[0], u32::MAX & !(1u32 << 1));
            let expected_word1 = ((1u32 << 5) - 1) & !(1u32 << (35 - 32));
            assert_eq!(mask[1], expected_word1);
        }
        assert!(!policy.eos_logit_masked(3));
        assert!(!policy.eos_stop_suppressed(3));
        assert_eq!(policy.apply_logit_mask(None, vocab, &stops, 3), None);
    }

    #[test]
    fn grammar_intersection_preserves_grammar_when_only_stop_tokens_are_legal() {
        let policy = StopPolicy { ignore_eos: false, min_tokens: 4 };
        let vocab = 64;
        // Grammar allows tokens {1, 5}: clearing stop token 1 leaves {5}.
        let mut grammar = vec![0u32; 2];
        grammar[0] = (1 << 1) | (1 << 5);
        let combined = policy.apply_logit_mask(Some(grammar.clone()), vocab, &[1], 0).unwrap();
        assert_eq!(combined[0], 1 << 5);
        assert_eq!(combined[1], 0);

        // Grammar allows ONLY stop token {1}: clearing it would empty candidates,
        // so the original grammar mask is preserved.
        let mut stop_only = vec![0u32; 2];
        stop_only[0] = 1 << 1;
        let preserved = policy.apply_logit_mask(Some(stop_only.clone()), vocab, &[1], 0).unwrap();
        assert_eq!(preserved, stop_only);

        // Borrowed twin matches owned behavior exactly.
        let cow_combined = policy.apply_logit_mask_cow(Some(&grammar), vocab, &[1], 0).unwrap();
        assert_eq!(&*cow_combined, &combined[..]);
        let cow_preserved = policy.apply_logit_mask_cow(Some(&stop_only), vocab, &[1], 0).unwrap();
        assert_eq!(&*cow_preserved, &stop_only[..]);
    }

    #[test]
    fn min_tokens_mask_forces_non_eos_selection_in_greedy_and_stochastic_sampling() {
        let policy = StopPolicy { ignore_eos: false, min_tokens: 2 };
        let mut logits = vec![0.0f32; 35];
        logits[1] = 100.0; // EOS dominates
        logits[7] = 5.0;   // best non-EOS
        logits[9] = 4.5;

        for sampling in [
            TargetSamplingParams::greedy(),
            TargetSamplingParams::new(0.8, 0.95, Some(16), 0.0, 42).unwrap(),
        ] {
            for pos in 0..2 {
                let mask = policy.apply_logit_mask(None, logits.len(), &[1], pos);
                let token = sampling.select_token(&logits, mask.as_deref(), pos as u64).unwrap();
                assert_ne!(token, 1, "EOS must not be selected before min_tokens at pos {pos}");
            }
            // At pos == min_tokens, EOS is unmasked and wins greedy (and overwhelmingly wins sampled).
            let unmasked = policy.apply_logit_mask(None, logits.len(), &[1], 2);
            assert!(unmasked.is_none());
            assert_eq!(sampling.select_token(&logits, unmasked.as_deref(), 2).unwrap(), 1);
        }
    }
}
