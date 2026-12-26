//! Intermediate snapshot points (off by default), so a request that shares only part of a retained prompt still
//! restores (byte-exactly) close to where it diverges: the deepest retained point whose tokens
//! are a prefix of it wins (`ReuseRule::EXACT` selection).
//!
//! Two sources, planned before a prompt's prefill:
//! - message boundaries of the rendered prompt (the template's message-start token): agent
//!   turns share everything up to the last message they did not re-render, and a chat
//!   template that drops old reasoning still shares everything before the assistant turn;
//! - periodic points every `gap` tokens at chunk boundaries of a long prefill
//!   (hughmadden/glm53f-afd's `branch_gap_tokens`).
//!
//! A point that the family can still capture from the state at a chunk end (within
//! `capture_reach` rows) costs nothing but its mark; a boundary further back splits the chunk.
//! At most `per_request` points per prompt, the deepest kept, so a 100K prompt does not flood
//! the banks; the prompt-end snapshot is separate.
//!
//! One more point is there for a family that names its user header ([`plan_shared`]), on by default
//! where it has run on hardware: the start of the first user message, i.e. the end of the tools and system prompt that
//! separate conversations of one client share.
use serde::Serialize;

/// Shortest shared start worth a snapshot; a shorter one is as quick to prefill again.
pub const SHARED_START_MIN_TOKENS: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct PointPolicy {
    /// Tokens between periodic points (0: none).
    pub gap: usize,
    /// Message boundaries to keep, counted back from the prompt end (0: none).
    pub boundaries: usize,
    /// Most points per prompt (the deepest kept).
    pub per_request: usize,
}

impl Default for PointPolicy {
    /// Off: agentic sessions hit prompt-end and turn-end snapshots exactly; intermediate points
    /// serve long shared prefixes with varying suffixes (e.g. gap 8192, 2 boundaries).
    fn default() -> Self {
        Self { gap: 0, boundaries: 0, per_request: 4 }
    }
}

/// A prefill schedule: chunk ends, and after each chunk the points to capture from it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PointPlan {
    /// Chunk ends in order; the last is the prompt length.
    pub chunks: Vec<usize>,
    /// (chunk index, point) in point order: capture `point` after chunk `index`.
    pub points: Vec<(usize, usize)>,
}

/// Plan the prefill of `tokens[resume..len]` in chunks of at most `chunk` rows with the points
/// `policy` asks for. `boundaries` are message-start positions; `reach` is how far behind a
/// chunk end the family can capture; points below `min_tokens` or at or before `resume` are
/// skipped (they are, or cannot beat, what was restored).
pub fn plan(resume: usize, len: usize, chunk: usize, boundaries: &[usize], reach: usize, min_tokens: usize,
    policy: PointPolicy) -> PointPlan {
    assert!(chunk > 0 && resume <= len);
    let floor = resume.max(min_tokens.saturating_sub(1));
    let mut wanted: Vec<usize> = boundaries
        .iter()
        .copied()
        .filter(|&b| b > floor && b < len)
        .collect();
    wanted.sort_unstable();
    wanted.dedup();
    let keep_boundaries = wanted.len().saturating_sub(policy.boundaries);
    wanted.drain(..keep_boundaries);
    // Regular chunk ends, then split chunks for boundaries a chunk end cannot reach.
    let regular = |from: usize| (1..).map(move |i| (from + i * chunk).min(len)).take_while(move |&e| e < len);
    let mut ends: Vec<usize> = regular(resume).collect();
    ends.push(len);
    for &b in &wanted {
        let end = *ends.iter().find(|&&e| e >= b).expect("the last end is len");
        if end - b > reach {
            ends.push(b);
            ends.sort_unstable();
        }
    }
    ends.dedup();
    // Periodic points at chunk ends (never the prompt end: that snapshot is separate).
    if policy.gap > 0 {
        let mut last = resume;
        for &e in &ends[..ends.len() - 1] {
            if e - last >= policy.gap {
                if e > floor {
                    wanted.push(e);
                }
                last = e;
            }
        }
    }
    wanted.sort_unstable();
    wanted.dedup();
    let excess = wanted.len().saturating_sub(policy.per_request);
    wanted.drain(..excess);
    let points = wanted
        .into_iter()
        .map(|p| (ends.iter().position(|&e| e >= p).expect("the last end is len"), p))
        .collect();
    PointPlan { chunks: ends, points }
}

/// Media-aware schedule. Ordinary prefill chunks may cross image rows, but every snapshot
/// point rounds to the image start. Split there if the rounded point would leave mark reach.
/// An empty span list is exactly the text-only schedule.
pub fn plan_media(resume: usize, len: usize, chunk: usize, boundaries: &[usize], reach: usize,
    min_tokens: usize, policy: PointPolicy, media: &[cuteafd_core::MediaSpan]) -> PointPlan {
    if media.is_empty() { return plan(resume, len, chunk, boundaries, reach, min_tokens, policy); }
    let resume = crate::media::round_frontier(resume, media);
    let boundaries: Vec<_> = boundaries.iter().map(|&p| crate::media::round_frontier(p, media)).collect();
    let mut schedule = plan(resume, len, chunk, &boundaries, reach, min_tokens, policy);
    let mut points: Vec<_> = schedule.points.iter().map(|&(_, p)| crate::media::round_frontier(p, media))
        .filter(|&p| p > resume && p >= min_tokens && p < len).collect();
    points.sort_unstable();
    points.dedup();
    for &point in &points {
        let end = *schedule.chunks.iter().find(|&&end| end >= point).expect("last chunk ends at len");
        if end - point > reach { schedule.chunks.push(point); schedule.chunks.sort_unstable(); }
    }
    schedule.chunks.dedup();
    schedule.points = points.into_iter().map(|p| (schedule.chunks.iter().position(|&end| end >= p).unwrap(), p)).collect();
    schedule
}

/// Position of the first message that opens with `header` (a role's control token and name).
pub fn first_header(tokens: &[u32], header: &[u32]) -> Option<usize> {
    if header.is_empty() { return None; }
    tokens.windows(header.len()).position(|window| window == header)
}

/// [`plan_media`] plus a point at `shared`, the end of what separate conversations share. The
/// prefill is always cut there, whatever the family's `reach`, and the chunk grid restarts: a
/// prefill that restores this point and one that computes it run the same chunks after it.
/// `chunk` gives the most rows per chunk for a stretch of that many rows, so a family that sizes its
/// chunks by what is left to compute does that on each side of the cut. A stretch starts where
/// [`plan_media`] starts it, in front of an image that `resume` lies in, and has at least one row.
/// The point takes one of the `per_request` places; the deepest others share the rest.
/// Without a `shared` worth keeping (short, already restored, no place) this is exactly
/// [`plan_media`].
#[allow(clippy::too_many_arguments)]
pub fn plan_shared(resume: usize, len: usize, chunk: impl Fn(usize) -> usize, boundaries: &[usize], shared: Option<usize>,
    reach: usize, min_tokens: usize, policy: PointPolicy, media: &[cuteafd_core::MediaSpan]) -> PointPlan {
    let shared = shared.filter(|&at| policy.per_request > 0 && at >= min_tokens.max(SHARED_START_MIN_TOKENS)
        && at > resume && at < len && crate::media::round_frontier(at, media) == at);
    let chunk = |from: usize, to: usize| chunk((to - crate::media::round_frontier(from, media)).max(1));
    let Some(at) = shared else {
        return plan_media(resume, len, chunk(resume, len), boundaries, reach, min_tokens, policy, media);
    };
    let others = policy.per_request - 1;
    let tail = plan_media(at, len, chunk(at, len), boundaries, reach, min_tokens,
        PointPolicy { per_request: others, ..policy }, media);
    // Before the point only periodic ones are left to take, in the places the deeper ones leave.
    let before = PointPolicy { boundaries: 0, per_request: others - tail.points.len(), ..policy };
    let mut schedule = plan_media(resume, at, chunk(resume, at), &[], reach, min_tokens, before, media);
    let offset = schedule.chunks.len();
    schedule.points.push((offset - 1, at));
    schedule.chunks.extend(tail.chunks);
    schedule.points.extend(tail.points.into_iter().map(|(index, point)| (index + offset, point)));
    schedule
}

#[cfg(test)]
mod tests {
    use super::*;

    const OFF: PointPolicy = PointPolicy { gap: 0, boundaries: 0, per_request: 4 };

    #[test]
    fn a_long_shared_start_gets_a_point_and_restarts_the_chunks() {
        let cold = plan_shared(0, 11_643, |_| 4096, &[], Some(9261), 0, 64, OFF, &[]);
        assert_eq!(cold.chunks, vec![4096, 8192, 9261, 11_643]);
        assert_eq!(cold.points, vec![(2, 9261)]);
        // Restored or computed, the chunks after the point are the same.
        for (len, resume) in [(11_643, 0), (24_354, 0), (24_354, 64), (24_354, 5000)] {
            let cold = plan_shared(resume, len, |_| 4096, &[], Some(9261), 0, 64, OFF, &[]);
            let restored = plan_shared(9261, len, |_| 4096, &[], Some(9261), 0, 64, OFF, &[]);
            let after: Vec<_> = cold.chunks.iter().copied().filter(|&end| end > 9261).collect();
            assert_eq!((after, vec![]), (restored.chunks, restored.points), "{len} from {resume}");
        }
    }

    /// DeepSeek V4 cuts a prompt into equal chunks.
    #[test]
    fn chunk_rows_depend_on_the_side_of_the_cut() {
        let equal = |rows: usize| rows.div_ceil(rows.div_ceil(4096));
        for resume in [0, 64, 5000] {
            let cold = plan_shared(resume, 15_000, equal, &[], Some(9261), 0, 64, OFF, &[]);
            let restored = plan_shared(9261, 15_000, equal, &[], Some(9261), 0, 64, OFF, &[]);
            assert_eq!(restored.chunks, vec![12_131, 15_000]);
            assert!(cold.chunks.ends_with(&[9261, 12_131, 15_000]), "{resume}: {:?}", cold.chunks);
        }
        assert_eq!(plan_shared(0, 9000, equal, &[], None, 0, 64, OFF, &[]).chunks, vec![3000, 6000, 9000]);
    }

    #[test]
    fn a_fully_restored_prompt_never_asks_for_a_chunk_of_nothing() {
        let equal = |rows: usize| rows.div_ceil(rows.div_ceil(4096));
        let media = [cuteafd_core::MediaSpan { start: 2000, len: 600, key: crate::media::ImageKey([1; 32]).into() }];
        let policy = PointPolicy { gap: 2048, boundaries: 2, per_request: 4 };
        for media in [&[][..], &media[..]] {
            for shared in [None, Some(5000), Some(9000)] {
                let p = plan_shared(9000, 9000, equal, &[0, 5000, 8990], shared, 0, 64, policy, media);
                assert_eq!(p, plan_media(9000, 9000, 4096, &[0, 5000, 8990], 0, 64, policy, media));
                assert_eq!((p.chunks, p.points), (vec![9000], vec![]));
            }
        }
    }

    #[test]
    fn chunks_are_sized_from_the_start_of_an_image_that_was_partly_restored() {
        let equal = |rows: usize| rows.div_ceil(rows.div_ceil(4096));
        let media = [cuteafd_core::MediaSpan { start: 2000, len: 600, key: crate::media::ImageKey([1; 32]).into() }];
        // 8,200 rows from 2,000 on need three chunks; the 7,800 behind row 2,400 would need two.
        let p = plan_shared(2400, 10_200, equal, &[], None, 0, 64, OFF, &media);
        assert_eq!(p.chunks, vec![4734, 7468, 10_200]);
        let p = plan_shared(2400, 12_000, equal, &[], Some(10_200), 0, 64, OFF, &media);
        assert_eq!((p.chunks, p.points), (vec![4734, 7468, 10_200, 12_000], vec![(2, 10_200)]));
        // A constant chunk size gives the same plan as before.
        assert_eq!(plan_shared(2400, 10_200, |_| 4096, &[], None, 0, 64, OFF, &media),
            plan_media(2400, 10_200, 4096, &[], 0, 64, OFF, &media));
    }

    #[test]
    fn prompts_without_a_long_shared_start_keep_their_chunks_and_points() {
        for policy in [OFF, PointPolicy { boundaries: 1, ..OFF }, PointPolicy { gap: 2048, boundaries: 2, per_request: 3 }] {
            for resume in [0, 700, 9261, 9300] {
                for len in [9400, 11_643, 40_000] {
                    let boundaries = [0, 900, 9261, len - 90, len - 5];
                    let today = plan(resume, len, 4096, &boundaries, 7, 64, policy);
                    // None named, below the minimum, at the end, and (follow-up turns) already restored.
                    for shared in [None, Some(0), Some(SHARED_START_MIN_TOKENS - 1), Some(len), Some(resume)] {
                        assert_eq!(plan_shared(resume, len, |_| 4096, &boundaries, shared, 7, 64, policy, &[]), today);
                    }
                    if resume >= 9261 {
                        assert_eq!(plan_shared(resume, len, |_| 4096, &boundaries, Some(9261), 7, 64, policy, &[]), today);
                    }
                }
            }
        }
        // A cache minimum above the shared start would refuse the snapshot: no cut for nothing.
        assert_eq!(plan_shared(0, 9400, |_| 4096, &[], Some(2000), 0, 3000, OFF, &[]), plan(0, 9400, 4096, &[], 0, 3000, OFF));
        let edge = plan_shared(0, 9400, |_| 4096, &[], Some(SHARED_START_MIN_TOKENS), 0, 64, OFF, &[]);
        assert_eq!(edge.points, vec![(0, SHARED_START_MIN_TOKENS)]);
    }

    #[test]
    fn the_shared_start_takes_one_place_of_the_limit() {
        // Periodic points at 2048, 4096, then 7048 .. 19,336 from the shared start; the message
        // in front of the answer at 19,990.
        let points = |per_request| {
            let policy = PointPolicy { gap: 2048, boundaries: 1, per_request };
            let p = plan_shared(0, 20_000, |_| 2048, &[0, 5000, 19_990], Some(5000), 0, 64, policy, &[]);
            assert!(p.points.iter().all(|&(index, point)| p.chunks[index] == point));
            assert!(p.chunks.windows(2).all(|w| w[0] < w[1] && w[1] - w[0] <= 2048));
            (p.points.iter().map(|&(_, point)| point).collect::<Vec<_>>(), p.chunks)
        };
        assert_eq!(points(1).0, vec![5000]);
        assert_eq!(points(4).0, vec![5000, 17_288, 19_336, 19_990]);
        assert_eq!(points(10).0, vec![4096, 5000, 7048, 9096, 11_144, 13_192, 15_240, 17_288, 19_336, 19_990]);
        // None at all: today's plan, without the cut.
        let none = PointPolicy { gap: 2048, boundaries: 1, per_request: 0 };
        let today = plan(0, 20_000, 2048, &[0, 5000, 19_990], 0, 64, none);
        assert_eq!(points(0), (vec![], today.chunks));
    }

    #[test]
    fn the_shared_start_is_cut_even_within_the_familys_reach() {
        // Chunk ends 4096 and 8192 could reach back to 8000; the cut is there all the same.
        let p = plan_shared(0, 9000, |_| 4096, &[], Some(8000), 4096, 64, OFF, &[]);
        assert_eq!((p.chunks, p.points), (vec![4096, 8000, 9000], vec![(1, 8000)]));
    }

    #[test]
    fn the_shared_start_keeps_image_rules() {
        let media = [cuteafd_core::MediaSpan { start: 2000, len: 600, key: crate::media::ImageKey([1; 32]).into() }];
        let p = plan_shared(0, 9000, |_| 4096, &[], Some(1500), 0, 64, OFF, &media);
        assert_eq!((p.chunks, p.points), (vec![1500, 5596, 9000], vec![(0, 1500)]));
        // Never inside an image.
        assert_eq!(plan_shared(0, 9000, |_| 4096, &[], Some(2100), 0, 64, OFF, &media),
            plan_media(0, 9000, 4096, &[], 0, 64, OFF, &media));
    }

    #[test]
    fn the_first_header_is_a_whole_id_sequence() {
        // 7 opens a message, 3 is "user", 5 another role; a 3 on its own is text.
        assert_eq!(first_header(&[7, 5, 3, 7, 5, 7, 3, 9, 7, 3], &[7, 3]), Some(5));
        assert_eq!(first_header(&[7, 5, 3], &[7, 3]), None);
        assert_eq!(first_header(&[7], &[7, 3]), None);
        assert_eq!(first_header(&[7, 3], &[]), None);
    }

    #[test]
    fn boundaries_near_the_end_ride_on_the_last_chunk_and_far_ones_split_it() {
        let policy = PointPolicy { gap: 0, boundaries: 2, per_request: 4 };
        // A 10,000-token prompt from 0 in 4096-row chunks; messages start at 3000, 9000, 9995.
        let p = plan(0, 10_000, 4096, &[0, 3000, 9000, 9995], 124, 64, policy);
        // 9995 is 5 rows before the end: captured after the last chunk. 9000 is 1000 back: split.
        assert_eq!(p.chunks, vec![4096, 8192, 9000, 10_000]);
        assert_eq!(p.points, vec![(2, 9000), (3, 9995)]);
        // Points at or before the restored length are skipped.
        let p = plan(9500, 10_000, 4096, &[3000, 9000, 9995], 124, 64, policy);
        assert_eq!((p.chunks, p.points), (vec![10_000], vec![(0, 9995)]));
    }

    #[test]
    fn periodic_points_follow_the_gap_and_the_cap_keeps_the_deepest() {
        let policy = PointPolicy { gap: 8192, boundaries: 1, per_request: 4 };
        let p = plan(0, 100_000, 4096, &[99_990], 124, 64, policy);
        assert_eq!(p.chunks.len(), 25);
        // Periodic every 8192 up to 98304, the boundary at 99,990: the four deepest kept.
        let points: Vec<usize> = p.points.iter().map(|&(_, point)| point).collect();
        assert_eq!(points, vec![81_920, 90_112, 98_304, 99_990]);
        for &(chunk, point) in &p.points {
            assert!(p.chunks[chunk] >= point && p.chunks[chunk] - point <= 124);
        }
        // A resumed prefill counts the gap from where it resumed.
        let p = plan(40_000, 60_000, 4096, &[], 124, 64, PointPolicy { boundaries: 0, ..policy });
        assert_eq!(p.points.iter().map(|&(_, x)| x).collect::<Vec<_>>(), vec![48_192, 56_384]);
        // Nothing asked, nothing planned; a single short chunk.
        let p = plan(0, 300, 4096, &[], 124, 64, PointPolicy { gap: 0, boundaries: 0, per_request: 4 });
        assert_eq!((p.chunks, p.points), (vec![300], vec![]));
    }
}
