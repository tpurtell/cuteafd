//! Drafting while the expert map changes (`EXPERT_SWAP_BOUNDARY=on`): the rows that a verify step keeps must be the bits of
//! plain decode, one row per step, on the map that was live in that step (Ask #455). Two runs may still write different
//! texts, because their swaps come at other times.
//!
//! Every prompt runs in three sequences. `verify` drafts and verifies, together with the other prompts of its group.
//! `serial` decodes the kept tokens one by one while the map is still held. `control` decodes them once more after the swaps
//! that follow the round. It counts only in the first round behind which the map has changed: up to there its state is
//! compared with `serial`'s, so nothing but the map can make its bits differ. Without such a difference the map did not
//! reach the logits, and equal rows would prove nothing.
//!
//! The last runs also change, in the middle of every second round, which residents the card computes in decode (#1718). Every
//! second of these changes comes at a boundary without swaps, and only there a control may differ: in all other rounds it
//! decodes on the held map, like `serial`. So a difference comes from the share, whatever the swaps do.
//!
//! Behind them the rule of a server decides on the share (#1722), beside the swaps and in every second round at a boundary
//! without them. Its controls end as those before, so a difference comes from a set of the rule. The rule decides for the
//! requests still active in the verify step, even when serial steps follow it. It begins with every second resident on the card,
//! so that it has something to decide wherever card and Sparks stand, and the groups run again until it has (#1791). If it
//! changed no set by then, nothing is shown about its sets, which is neither a pass nor a fault.
use super::*;
use crate::shared::experts::cache::{OnlineCacheTelemetry, OnlineStepDriver, Ruled};

/// The groups under the rule run again at most until each has had this many rounds for every row it decodes.
const RULED_ROUNDS_PER_ROW: usize = 4;

/// A launch with a drafter whose expert map changes between steps.
pub trait Drafting: Runner {
    /// What a sequence keeps for its next draft.
    type Draft: Default;
    /// Prefills a whole prompt as the server does, after which `draft` can go on: the logits of its last row.
    fn prefill_drafting(&mut self, s: &mut Self::Sequence, draft: &mut Self::Draft, prompt: &[u32]) -> Result<Vec<f32>>;
    /// The most tokens that the next step may propose for `s`.
    fn draft_room(&self, s: &Self::Sequence) -> Result<usize>;
    /// Proposals for every sequence, at most the number beside it.
    fn draft(&mut self, s: &mut [(&Self::Sequence, &mut Self::Draft, usize)]) -> Result<Vec<Vec<u32>>>;
    /// One step over rows that may be rejected: the logits of every row, in the order of the sequences.
    fn verify(&mut self, s: &mut [(&mut Self::Sequence, &[u32])]) -> Result<Rows>;
    /// Of the rows of the last [`Self::verify`], the first ones of each sequence become final, and `next` follows them.
    fn commit_kept(&mut self, s: &mut [Kept<'_, Self::Sequence, Self::Draft>]) -> Result<()>;
    /// Holds the map as it is, or lets it go. A swap that is ready waits.
    fn hold_map(&mut self, hold: bool) -> Result<()>;
    /// Asks for [`share`] `turn` of the residents of every swapped layer as what the card computes in decode. Like a swap that
    /// is ready it waits for the boundary. See [`ask_share`].
    fn ask_share(&mut self, turn: usize) -> Result<()>;
    /// A boundary at which only the share changes the map, as asked for or as the rule decides. Swaps that are ready wait for
    /// the next one.
    fn take_share(&mut self) -> Result<OnlineCacheTelemetry>;
    /// What the rule for the share has done. With `start` it decides from now on, beginning with every second resident on the card.
    /// There is no way back, so the runs that ask for shares come before. See [`rule`].
    fn rule(&mut self, start: bool) -> Result<Ruled>;
    /// The swap counters. With `commit`, after the boundary of a step, where the swaps that are ready change the map.
    fn swaps(&mut self, commit: bool) -> Result<OnlineCacheTelemetry>;
}

/// What [`Drafting::ask_share`] does on the driver of a launch.
pub fn ask_share(online: &mut OnlineStepDriver<'_>, turn: usize) -> Result<()> {
    for &layer in online.observer().layer_ids() {
        let wanted = share(turn, online.placement(layer).context("a swapped layer without a map")?.resident);
        online.set_decode_on_card(layer, &wanted)?;
    }
    Ok(())
}

/// [`Drafting::rule`] for the driver of the expert map.
pub fn rule(online: &mut OnlineStepDriver<'_>, start: bool) -> Result<Ruled> {
    if start { online.start_decode_share(|resident| share(1, resident))?; }
    online.ruled().context("no rule decides on the share")
}

fn log_by_layer(ruled: &Ruled) {
    for (layer, s) in &ruled.diagnostics {
        tracing::info!(target: "cuteafd::map_lossless", layer, valid = s.valid,
            no_spark_route = s.no_spark_route, cleared_on_group_change = s.cleared_on_group_change,
            fully_resident_turns = s.fully_resident_turns, peak_window = s.peak_window,
            too_few = s.too_few, within_error = s.within_error, decisions = s.decisions,
            positive_slack_at_full_share = s.positive_slack_at_full_share,
            min_slack_us = s.min_slack_us, max_slack_us = s.max_slack_us, last_kept_use = s.last_kept_use,
            "multi-row verify share rule");
    }
}

/// Of the residents of a layer in turn none, those with an even number, all, and those with an odd number.
fn share(turn: usize, resident: &[u64]) -> Vec<u64> {
    let kept = [0, 0x5555_5555_5555_5555, u64::MAX, 0xaaaa_aaaa_aaaa_aaaa][turn % 4];
    resident.iter().map(|word| word & kept).collect()
}

/// What becomes of a sequence's rows of a verify step.
pub struct Kept<'s, S, D> {
    pub sequence: &'s mut S,
    pub draft: &'s mut D,
    pub rows: &'s [u32],
    pub keep: usize,
    pub next: u32,
}

/// The first of the largest logits.
pub fn most_likely(row: &[f32]) -> Result<u32> {
    ensure!(!row.is_empty() && row.iter().all(|logit| logit.is_finite()), "a row of {} logits that are not all finite", row.len());
    let best = (1..row.len()).fold(0, |best, at| if row[at] > row[best] { at } else { best });
    Ok(u32::try_from(best)?)
}

struct Lane<S, D> {
    verify: S,
    serial: S,
    /// Until the map has changed once; with a share that changes, until that alone has changed a bit.
    control: Option<S>,
    draft: D,
    /// Of `serial`, behind its last row.
    state: Vec<Part>,
    next: u32,
    /// Rows still to decode.
    left: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Count { rounds: usize, rows: usize, widest: usize, drafted: usize, accepted: usize, changes: usize, alone: usize, controls: usize, different: usize }

impl Count {
    fn add(&mut self, other: Count) {
        for (sum, more) in [(&mut self.rounds, other.rounds), (&mut self.rows, other.rows), (&mut self.drafted, other.drafted),
            (&mut self.accepted, other.accepted), (&mut self.changes, other.changes), (&mut self.alone, other.alone),
            (&mut self.controls, other.controls), (&mut self.different, other.different)] { *sum += more; }
        self.widest = self.widest.max(other.widest);
    }
}

impl std::fmt::Display for Count {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} kept rows of {} rounds of up to {} rows, {} of {} drafts accepted, map changed after {} rounds, {} of them by the share alone, other bits on the changed map in {} of {} comparisons",
            self.rows, self.rounds, self.widest, self.accepted, self.drafted, self.changes, self.alone, self.different, self.controls)
    }
}

/// Who decides what the card computes in decode.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Share { All, Asked, Rule }

/// Decodes `rows` rows behind every prompt: each prompt alone, then in groups of `group`, and in groups twice more, with a
/// changing share and with the rule for it. A launch needs three slots for
/// each sequence of a group.
pub fn map_lossless<R: Drafting>(runner: &mut R, prompts: &[Vec<u32>], rows: usize, group: usize, report: &mut Report) -> Result<()> {
    ensure!(!prompts.is_empty() && prompts.iter().all(|prompt| !prompt.is_empty()) && rows > 1 && group > 0, "nothing to draft for");
    runner.swaps(true)?;
    // Each kind has to show by itself that it had something to find: a step over several sequences takes paths that a single
    // one never does.
    let alone = prompts.chunks(1).collect::<Vec<_>>();
    let grouped = prompts.chunks(group).filter(|group| group.len() > 1).collect::<Vec<_>>();
    let shared = prompts.chunks(group).collect::<Vec<_>>();
    for (kind, groups, share) in [("single", alone, Share::All), ("grouped", grouped, Share::All), ("changing-share", shared.clone(), Share::Asked),
        ("rule", shared, Share::Rule)] {
        let (alone, ruled) = (share != Share::All, share == Share::Rule);
        // It begins with its first sets, from this boundary on.
        let began = if ruled { runner.rule(true)? } else { Ruled::default() };
        if ruled { runner.swaps(true)?; }
        let (before, mut all) = (runner.swaps(false)?, Count::default());
        let most = if ruled { RULED_ROUNDS_PER_ROW * rows } else { usize::MAX };
        let mut runs = groups.iter().map(|_| (Count::default(), Vec::new())).collect::<Vec<_>>();
        loop {
            for (prompts, (count, found)) in groups.iter().zip(&mut runs).filter(|(_, (count, _))| count.rounds < most) {
                *found = together(runner, prompts, rows, share, most, count)?;
            }
            if !ruled || runs.iter().any(|(_, found)| !found.is_empty()) || runs.iter().all(|(count, _)| count.rounds >= most) { break; }
            let now = runner.rule(false)?;
            let shown = now.sets == 0 || runs.iter().any(|(count, _)| count.different > 0);
            if now.trip_known && 2 * now.decided > now.layers && shown { break; }
        }
        let differs = runs.iter().any(|(_, found)| !found.is_empty());
        for (prompts, (count, found)) in groups.iter().zip(runs) {
            let lengths = prompts.iter().map(|prompt| prompt.len().to_string()).collect::<Vec<_>>().join(", ");
            report.push(format!("drafting on a changing map equals serial decode on the map of each step, {kind} prompts of {lengths} tokens: {count}"), true, found);
            all.add(count);
        }
        let after = runner.swaps(false)?;
        let swaps = after.swaps_committed - before.swaps_committed;
        // Where the Sparks are last anyway, the rule has nothing to do.
        let (split, last) = (after.split_waves - before.split_waves, after.sparks_last - before.sparks_last);
        let changed = after.decode_shares_committed - before.decode_shares_committed;
        let now = if ruled { runner.rule(false)? } else { Ruled::default() };
        log_by_layer(&now);
        let idle = ruled && now.sets == 0;
        let mut missing = Vec::new();
        if groups.is_empty() { missing.push(format!("no {kind} run: nothing {kind} was checked")); } else {
            for (is_there, what) in [(all.accepted > 0, "no draft was kept"), (all.accepted < all.drafted, "no draft was rejected"),
                (swaps > 0, "no swap was committed"), (all.changes > 0, "the map never changed"),
                (alone || all.different > 0, "a changed map never changed a bit"), (alone || changed == 0, "the share changed unasked"),
                (!alone || idle || all.alone > 0, "the share never changed alone"),
                (!alone || idle || all.different > 0, "the share alone never changed a bit")] {
                if !is_there { missing.push(what.to_owned()); }
            }
        }
        let trip = if now.trip_known { "known" } else { "unknown" };
        let rule = if ruled { format!(", {} sets changed by the rule beside {} held rounds, {:.2} of the residents' use kept on the card at first and {:.2} at the end, length of a trip to the Sparks {trip}, {} of {} layers decided with it",
            now.sets, all.rounds, began.kept, now.kept, now.decided, now.layers) } else { String::new() };
        let name = format!("the {kind} runs had something to find: {all}, {swaps} swaps, {} held back by a round, {changed} other shares, Sparks last in {last} of {split} split waves ({:.1} %){rule}",
            after.swaps_deferred_by_pin - before.swaps_deferred_by_pin, 100.0 * last as f64 / split.max(1) as f64);
        // A difference or something else that is missing says more than an idle rule.
        if !idle || differs || !missing.is_empty() {
            if idle { missing.push("the rule changed no set".to_owned()); }
            report.push(name, true, missing);
        } else if now.decided > 0 {
            report.not_shown(name, format!("the rule had nothing to decide: it decided on {} of {} layers and changed no set", now.decided, now.layers));
        } else {
            report.not_shown(name, format!("the rule decided on no layer within {most} rounds for each group, with the length of a trip to the Sparks {trip}"));
        }
    }
    Ok(())
}

/// `run` on a held map, which is let go after an error too. The first error is returned.
fn held<R: Drafting, T>(runner: &mut R, run: impl FnOnce(&mut R) -> Result<T>) -> Result<T> {
    runner.hold_map(true)?;
    let result = run(runner);
    let released = runner.hold_map(false);
    result.and_then(|value| released.map(|()| value))
}

/// One group until every sequence has its rows, `most` rounds are counted or something differs, which is returned. Every sequence
/// is closed, after an error too, and the first error is returned.
fn together<R: Drafting>(runner: &mut R, prompts: &[Vec<u32>], rows: usize, share: Share, most: usize, count: &mut Count) -> Result<Vec<String>> {
    let (mut lanes, mut starting) = (Vec::new(), Vec::new());
    let mut result = compared(runner, prompts, rows, share, most, count, &mut lanes, &mut starting);
    let started = lanes.into_iter().flat_map(|lane| [Some(lane.verify), Some(lane.serial), lane.control]).flatten();
    for s in started.chain(starting) {
        let closed = runner.close(s);
        result = result.and_then(|found| closed.map(|()| found));
    }
    result
}

/// `starting` has the sequences of a prompt that is not in `lanes` yet.
#[allow(clippy::too_many_arguments)]
fn compared<R: Drafting>(runner: &mut R, prompts: &[Vec<u32>], rows: usize, share: Share, most: usize, count: &mut Count, lanes: &mut Vec<Lane<R::Sequence, R::Draft>>,
    starting: &mut Vec<R::Sequence>) -> Result<Vec<String>> {
    let (width, mut found) = (prompts.len(), Vec::new());
    for (n, prompt) in prompts.iter().enumerate() {
        // The end of a prefill may commit swaps, and a prefill with experts on the card computes on the map (#1645): the
        // three copies need the same one.
        let [(draft, ours), (_, plain), (_, again)] = held(runner, |runner| {
            let map = runner.swaps(false)?.current_epoch;
            let mut start = |slot: usize| -> Result<(R::Draft, Outcome)> {
                starting.push(runner.open(slot, prompt.len() + rows)?);
                let (s, mut draft) = (starting.last_mut().context("no sequence")?, R::Draft::default());
                let last = runner.prefill_drafting(s, &mut draft, prompt)?;
                Ok((draft, Outcome { rows: vec![last], state: runner.state(s)? }))
            };
            let runs = [start(n)?, start(width + n)?, start(2 * width + n)?];
            if runner.swaps(false)?.current_epoch != map { found.push(format!("sequence {n}: the map changed while it was held for the prefills")); }
            Ok(runs)
        })?;
        for run in [&ours, &again] { found.extend(named(format!("sequence {n}, the same prefill again"), differences(run, &plain))); }
        let next = most_likely(&plain.rows[0])?;
        let mut copies = starting.drain(..);
        let (Some(verify), Some(serial), control) = (copies.next(), copies.next(), copies.next()) else { anyhow::bail!("three sequences for each prompt") };
        lanes.push(Lane { verify, serial, control, draft, next, state: plain.state, left: rows });
    }
    while found.is_empty() && count.rounds < most && lanes.iter().any(|lane| lane.left > 0) { round(runner, lanes, share, count, &mut found)?; }
    Ok(found)
}

fn named(what: String, differences: Vec<String>) -> impl Iterator<Item = String> {
    differences.into_iter().map(move |difference| format!("{what}: {difference}"))
}

/// `tokens` one row per step.
fn one_by_one<R: Runner>(runner: &mut R, s: &mut R::Sequence, tokens: &[u32]) -> Result<Outcome> {
    let rows = decode(runner, s, tokens, 1, Route::Served)?;
    Ok(Outcome { rows, state: runner.state(s)? })
}

/// The tokens of a round once more on every control: whether its logits differ from those of `serial`, and all that differs.
fn again_on_controls<R: Drafting>(runner: &mut R, lanes: &mut [(usize, &mut Lane<R::Sequence, R::Draft>)], serial: &[(Vec<u32>, Outcome)])
    -> Result<Vec<Option<(bool, Vec<String>)>>> {
    lanes.iter_mut().zip(serial).map(|((_, lane), (tokens, plain))| {
        let Some(control) = &mut lane.control else { return Ok(None) };
        let run = one_by_one(runner, control, tokens)?;
        Ok(Some((!row_differences(&run.rows, &plain.rows).is_empty(), differences(&run, plain))))
    }).collect()
}

fn round<R: Drafting>(runner: &mut R, lanes: &mut [Lane<R::Sequence, R::Draft>], share: Share, count: &mut Count, found: &mut Vec<String>) -> Result<()> {
    let at = count.rounds;
    count.rounds += 1;
    // Whether this round ends at a boundary for the share alone, and whether the controls go on behind the boundary.
    let alone = match share { Share::All => false, Share::Asked => at % 4 == 1, Share::Rule => at % 2 == 1 };
    let behind = alone || share == Share::All;
    let mut lanes = lanes.iter_mut().enumerate().filter(|(_, lane)| lane.left > 0).collect::<Vec<_>>();
    let (map, serial, in_step) = held(runner, |runner| {
        // The steps of this round must go on with the old share.
        if share == Share::Asked && at % 2 == 1 { runner.ask_share(at / 2)?; }
        let (map, serial) = drafted(runner, &mut lanes, at, count, found)?;
        let in_step = if behind || !found.is_empty() { Vec::new() } else { again_on_controls(runner, &mut lanes, &serial)? };
        Ok((map, serial, in_step))
    })?;
    let swaps = runner.swaps(false)?.swaps_committed;
    // A set of the rule counts if it decided on it, not if it came back with another number of requests.
    let decided = |runner: &mut R| if share == Share::Rule && alone { Ok(Some(runner.rule(false)?.sets)) } else { anyhow::Ok(None) };
    let sets = decided(runner)?;
    let now = if alone { runner.take_share()? } else { runner.swaps(true)? };
    ensure!(!now.transport_down, "the transport of the expert swaps is down");
    let changed = now.current_epoch != map;
    count.changes += usize::from(changed);
    let counts = sets.is_none() || decided(runner)? > sets;
    count.alone += usize::from(changed && alone && counts);
    if alone && now.swaps_committed != swaps { found.push(format!("round {at}: a swap came with the share")); }
    if !found.is_empty() { return Ok(()); }

    // Held again, so that all rows of a control run on one map.
    let runs = if behind { held(runner, |runner| again_on_controls(runner, &mut lanes, &serial))? } else { in_step };
    for ((n, lane), run) in lanes.iter_mut().zip(runs) {
        let Some((other_bits, differences)) = run else { continue };
        if behind && changed {
            count.controls += usize::from(counts);
            count.different += usize::from(other_bits && counts);
            // A control without any difference still stands where `serial` does, and can meet the next share.
            if share != Share::All && differences.is_empty() { continue; }
            if let Some(control) = lane.control.take() { runner.close(control)?; }
        } else {
            // With this it stands where `serial` does when the map changes.
            found.extend(named(format!("sequence {n}, round {at}, again on the same map {map}"), differences));
        }
    }
    Ok(())
}

/// The drafts of a round, their verify step and the serial decode of what it keeps, all on the held map: its number, and of
/// every sequence the kept tokens and their serial decode.
fn drafted<R: Drafting>(runner: &mut R, lanes: &mut [(usize, &mut Lane<R::Sequence, R::Draft>)], at: usize, count: &mut Count, found: &mut Vec<String>)
    -> Result<(u64, Vec<(Vec<u32>, Outcome)>)> {
    let map = runner.swaps(false)?.current_epoch;
    let mut asks = Vec::with_capacity(lanes.len());
    for (_, lane) in lanes.iter_mut() {
        let depth = runner.draft_room(&lane.verify)?.min(lane.left - 1);
        asks.push((&lane.verify, &mut lane.draft, depth));
    }
    let drafts = runner.draft(&mut asks)?;
    ensure!(drafts.len() == asks.len() && drafts.iter().zip(&asks).all(|(draft, (_, _, depth))| draft.len() <= *depth), "drafts nobody asked for");
    let inputs = lanes.iter().zip(drafts).map(|((_, lane), draft)| [vec![lane.next], draft].concat()).collect::<Vec<_>>();
    let logits = runner.verify(&mut lanes.iter_mut().zip(&inputs).map(|((_, lane), rows)| (&mut lane.verify, rows.as_slice())).collect::<Vec<_>>())?;
    ensure!(logits.len() == inputs.iter().map(Vec::len).sum::<usize>(), "a verify step returned {} logits rows", logits.len());
    count.widest = count.widest.max(logits.len());

    let (mut logits, mut verified, mut kept) = (logits.into_iter(), Vec::with_capacity(lanes.len()), Vec::with_capacity(lanes.len()));
    for ((_, lane), rows) in lanes.iter_mut().zip(&inputs) {
        let mut own = logits.by_ref().take(rows.len()).collect::<Vec<_>>();
        let mut keep = 1;
        while keep < rows.len() && most_likely(&own[keep - 1])? == rows[keep] { keep += 1; }
        own.truncate(keep);
        lane.next = most_likely(&own[keep - 1])?;
        lane.left -= keep;
        count.rows += keep;
        count.drafted += rows.len() - 1;
        count.accepted += keep - 1;
        verified.push(own);
        kept.push(Kept { sequence: &mut lane.verify, draft: &mut lane.draft, rows, keep, next: lane.next });
    }
    runner.commit_kept(&mut kept)?;
    let mut again = Vec::with_capacity(lanes.len());
    for (((n, lane), rows), own) in lanes.iter_mut().zip(&inputs).zip(&verified) {
        let tokens = &rows[..own.len()];
        let ours = Outcome { rows: own.clone(), state: runner.state(&lane.verify)? };
        let plain = one_by_one(runner, &mut lane.serial, tokens)?;
        found.extend(named(format!("sequence {n}, round {at}, map {map}"), differences(&ours, &plain)));
        lane.state.clone_from(&plain.state);
        again.push((tokens.to_vec(), plain));
    }
    if runner.swaps(false)?.current_epoch != map { found.push(format!("round {at}: the map changed while it was held")); }
    Ok((map, again))
}

#[cfg(test)]
#[path = "map_lossless_tests.rs"]
mod tests;
