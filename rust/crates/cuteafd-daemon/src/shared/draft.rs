//! Speculative drafting shared by every family's serve loop.
//!
//! [`history`] is the one draft policy: per-position acceptance history with
//! exploration (`cuteafd_core::DraftHistory`), its launch configuration
//! ([`length`]), trace records and stats. A drafter declares its native block
//! and, where it has a trained confidence head, a raw score per position;
//! nothing else. [`copy`] finds the history copies the policy may verify past
//! an agreeing neural draft. [`clock`] and [`timing`] are profiling only; the
//! policy reads no device signal.
pub(crate) mod clock;
pub(crate) mod copy;
pub(crate) mod history;
pub(crate) mod length;
pub(crate) mod remote;
pub(crate) mod remote_dflash;
pub(crate) mod report;
pub(crate) mod timing;

/// Explicit device timing profiles.
pub(crate) fn timing_profile() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| ["CUTEAFD_DRAFT_TIMING", "CUTEAFD_PROTOCOL_V2_TCP_TIMING"].iter()
        .any(|name| std::env::var(name).is_ok_and(|v| matches!(v.as_str(), "1" | "on" | "true"))))
}

/// Leading proposal positions the target may verify: ids inside `vocab` and,
/// for a scored drafter, probabilities that are finite and in `0..=1`.
///
/// A drafter that read a non-finite state (#492: an ERNIE long prefill whose
/// taps went NaN) or returned a corrupt id loses speculation from its first
/// bad position, for that member alone: the target verifies the anchor and
/// whatever precedes it, exactly as for a short proposal. A bad proposal is a
/// value, never a scheduler fault; the device work that produced it completed.
pub(crate) fn valid_proposal_len(ids: &[u32], vocab: usize, probabilities: Option<&[f32]>) -> usize {
    ids.iter().enumerate().take_while(|&(i, &id)| (id as usize) < vocab
        && probabilities.is_none_or(|p| p.get(i).is_some_and(|&p| (0.0..=1.0).contains(&p))))
        .count()
}

/// Records one member's proposal cut by [`valid_proposal_len`]. Logs the
/// first cut and then every power of two, so a poisoned drafter slot that
/// keeps proposing garbage cannot flood the log.
pub(crate) fn note_invalid_proposal(family: &str, slot: usize, valid: usize, returned: usize) {
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let total = CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    if total.is_power_of_two() {
        tracing::warn!(family, slot, valid, returned, total,
            "draft proposal invalid (non-finite score or id outside vocabulary); verifying its valid prefix only");
    }
}

/// BF16 drafter proposals use tensor cores at every row count, borrowing the
/// target's only resident head and the drafter's admitted handle/workspace.
/// Target and diagnostic projections keep their own arithmetic.
///
/// # Safety
/// `input` [rows, hidden] BF16, `weight` [vocab, hidden] BF16 and `logits`
/// [rows, vocab] FP32 are live on `stream`'s device until it drains. `head`
/// was created for this geometry and at least `rows` rows.
pub(crate) unsafe fn launch_bf16_head(head: &cuteafd_ffi::programs::VocabularyHead<'_>,
    input: *const u16, weight: *const u16, logits: *mut f32, rows: usize,
    stream: *mut std::ffi::c_void) -> anyhow::Result<()> {
    let rows = u32::try_from(rows).map_err(|_| anyhow::anyhow!("drafter head row count exceeds u32"))?;
    // SAFETY: the caller retains the checked geometry, buffers and workspace.
    unsafe { head.launch_tensor_op(input, weight, logits, rows, stream) }
}

#[cfg(test)]
mod tests {
    use super::valid_proposal_len;

    #[test]
    fn invalid_proposals_keep_only_their_valid_prefix() {
        let ids = [3, 4, 5, 6];
        assert_eq!(valid_proposal_len(&ids, 10, None), 4);
        assert_eq!(valid_proposal_len(&ids, 10, Some(&[0.9, 1.0, 0.0, 0.5])), 4);
        // An id outside the vocabulary ends the proposal at that position.
        assert_eq!(valid_proposal_len(&[3, 10, 5], 10, None), 1);
        assert_eq!(valid_proposal_len(&[u32::MAX, 1], 10, None), 0);
        // So does any non-finite or out-of-range probability (#492: NaN draft taps).
        assert_eq!(valid_proposal_len(&ids, 10, Some(&[0.9, f32::NAN, 0.5, 0.5])), 1);
        assert_eq!(valid_proposal_len(&ids, 10, Some(&[f32::INFINITY, 0.5, 0.5, 0.5])), 0);
        assert_eq!(valid_proposal_len(&ids, 10, Some(&[0.9, 0.8, -0.1, 0.5])), 2);
        assert_eq!(valid_proposal_len(&ids, 10, Some(&[0.9, 0.8, 0.5, 1.5])), 3);
        // Missing scores for a scored drafter verify nothing past them.
        assert_eq!(valid_proposal_len(&ids, 10, Some(&[0.9, 0.8])), 2);
        assert_eq!(valid_proposal_len(&[], 10, Some(&[])), 0);
    }
}
