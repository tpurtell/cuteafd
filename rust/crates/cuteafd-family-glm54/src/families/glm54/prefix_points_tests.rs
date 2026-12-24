//! Where the shared planner puts snapshots when many requests start with the same system prompt. A window of the
//! second cycle can only be captured at the end of a unit, so the reach is 0.
use cuteafd_engine::prefix::{plan_points, PointPolicy};

const UNIT: usize = 2752;

/// Rows a second request computes again out of `shared` common ones, and the units the first one needed.
fn again(shared: usize, len: usize, boundaries: &[usize], policy: PointPolicy) -> (usize, usize) {
    let plan = plan_points(0, len, UNIT, boundaries, 0, 64, policy);
    let deepest = plan.points.iter().map(|&(_, point)| point).filter(|&point| point <= shared).max().unwrap_or(0);
    assert!(plan.points.iter().all(|&(unit, point)| plan.chunks[unit] == point), "captured at a unit end");
    (shared - deepest, plan.chunks.len())
}

#[test]
fn requests_behind_one_system_prompt_find_a_snapshot() {
    let off = PointPolicy::default();
    let messages = PointPolicy { boundaries: 2, ..off };
    let gap = PointPolicy { gap: 8192, ..off };
    // System prompt, then a question; the last message start is the answer's, two tokens before the end.
    for (system, question) in [(20_000, 500), (20_000, 60_000), (300, 50)] {
        let len = system + question;
        let starts = [2, system, len - 2];
        let (nothing, units) = again(system, len, &starts, off);
        assert_eq!(nothing, system);
        // The start of the user's message is the end of the system prompt: nothing is computed twice.
        let (rows, split) = again(system, len, &starts, messages);
        assert_eq!(rows, 0);
        assert!(split <= units + 2);
    }
    // Points by distance: fine while little follows the shared part, useless behind a long document, since only the
    // four deepest are kept.
    assert_eq!(again(20_000, 20_500, &[], gap).0, 20_000 - 6 * UNIT);
    assert_eq!(again(20_000, 80_000, &[], gap).0, 20_000);
    let more = PointPolicy { per_request: 16, ..gap };
    assert_eq!(again(20_000, 80_000, &[], more).0, 20_000 - 6 * UNIT);
}
