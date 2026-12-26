//! Where the shared planner puts snapshots when many requests start with the same system prompt. A window of the
//! second cycle can only be captured at the end of a unit, so the reach is 0.
use cuteafd_engine::prefix::{plan_points, plan_shared_points, PointPolicy};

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

/// A Claude Code session (#1304): tools and system prompt, the question, a second system message, the answer's start.
/// The lengths are those of a recorded one. Both message boundaries lie behind the question.
#[test]
fn a_new_session_goes_on_from_the_end_of_tools_and_system_prompt() {
    const SPAN: usize = 3 * UNIT;
    let (user, len) = (9173, 11_523);
    let starts = [2, 9, 7635, user, 9340, len - 2];
    let plan = |resume, start, boundaries| plan_shared_points(resume, len, |_| SPAN, &starts, start, 0, 64, PointPolicy { boundaries, ..PointPolicy::default() }, &[]);
    let points = |boundaries, start| plan(0, start, boundaries).points.into_iter().map(|(_, point)| point).collect::<Vec<_>>();
    assert_eq!(points(2, None), [9340, len - 2], "nothing that another question shares");
    assert_eq!(points(2, Some(user)), [user, 9340, len - 2]);
    assert_eq!(points(1, Some(user)), [user, len - 2]);
    assert_eq!(points(0, Some(user)), [user]);
    // Every point ends a unit of its own.
    assert_eq!([0, 1, 2].map(|boundaries| plan(0, Some(user), boundaries).chunks.len()), [3, 4, 5]);
    // From the snapshot on, a request has the units of one without a hit, and takes the point no second time.
    for (boundaries, left) in [(1, &[len - 2][..]), (2, &[9340, len - 2])] {
        let restored = plan(user, Some(user), boundaries);
        assert_eq!(restored.chunks, plan(0, Some(user), boundaries).chunks[2..]);
        assert_eq!(restored.points.iter().map(|&(_, point)| point).collect::<Vec<_>>(), left);
    }
}
