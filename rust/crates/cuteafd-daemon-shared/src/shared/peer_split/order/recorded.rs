//! What a run on the CPU stand-in library queued, and which queued step is
//! guaranteed to run after which other one. The stand-in runs copies at once, so
//! a missing wait never shows in the bytes; it shows here.
//!
//! A step follows another when it is later on the same stream, or when a chain of
//! event records and waits, or of peer pushes and waits, leads from the other
//! step to it. The order in which the host queued two steps orders nothing.
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{native_library_lifetime_fixture::{Fixture, RecordedProgramLaunch}, NativeLibrary};
use std::collections::HashMap;

#[derive(Debug, Clone)]
pub enum Kind {
    EventRecord,
    EventWait,
    PeerPush,
    PeerWait,
    Launch(RecordedProgramLaunch),
}

#[derive(Debug, Clone)]
pub struct Step { pub stream: usize, pub kind: Kind }

/// Per stream, how many of its steps have run.
type Clock = HashMap<usize, usize>;

/// Every step the stand-in recorded, in host order.
pub struct Recorded { pub steps: Vec<Step>, seen: Vec<Clock> }

impl Recorded {
    /// `streams` names the stream each device's program launches run on, by device id. Launches need
    /// [`Fixture::record_program_launches`] and [`Fixture::trace_program_launches`] from the start.
    ///
    /// Fails when a peer wait has no push yet (a fence over both GPUs must not be queued then) and when the streams
    /// wait for each other in a circle.
    pub fn read(fixture: &Fixture, library: &NativeLibrary, streams: &[*mut std::ffi::c_void]) -> Result<Self> {
        let mut events = fixture.stream_events(library)?.into_iter();
        let mut peers = fixture.peer_operations(library)?.into_iter().filter(|op| op.flag != 0);
        let mut launches = fixture.program_launches(library)?.into_iter();
        // A wait on an event waits for its last record before the wait; the n-th wait on a flag for the n-th push to it,
        // which the host may queue later.
        let mut recorded: HashMap<usize, usize> = HashMap::new();
        let mut flags: HashMap<usize, [Vec<usize>; 2]> = HashMap::new();
        let mut last: HashMap<usize, usize> = HashMap::new();
        let (mut steps, mut after): (Vec<Step>, Vec<Vec<usize>>) = (Vec::new(), Vec::new());
        for letter in fixture.events()?.chars() {
            let at = steps.len();
            let mut follows = Vec::new();
            let (stream, kind) = match letter {
                'R' | 'W' => {
                    let op = events.next().context("a CUDA event step without its record")?;
                    ensure!(op.is_wait == (letter == 'W'), "CUDA event steps out of order");
                    if op.is_wait { follows.extend(recorded.get(&op.event)); } else { recorded.insert(op.event, at); }
                    (op.stream, if op.is_wait { Kind::EventWait } else { Kind::EventRecord })
                }
                'p' | 'w' => {
                    let op = peers.next().context("a peer step without its record")?;
                    flags.entry(op.flag).or_default()[usize::from(letter == 'w')].push(at);
                    (op.stream, if letter == 'w' { Kind::PeerWait } else { Kind::PeerPush })
                }
                'k' => {
                    let launch = launches.next().context("a launch without its record")?;
                    let stream = *streams.get(usize::try_from(launch.device)?).context("a launch on an unnamed device")?;
                    (stream as usize, Kind::Launch(launch))
                }
                _ => continue,
            };
            follows.extend(last.insert(stream, at));
            after.push(follows);
            steps.push(Step { stream, kind });
        }
        for [pushes, waits] in flags.values() {
            ensure!(waits.len() <= pushes.len(), "a peer wait without its push");
            for (&wait, &push) in waits.iter().zip(pushes) { after[wait].push(push); }
        }
        let mut seen: Vec<Option<Clock>> = vec![None; steps.len()];
        let mut open: Vec<usize> = (0..steps.len()).collect();
        while !open.is_empty() {
            let count = open.len();
            open.retain(|&at| {
                if after[at].iter().any(|&earlier| seen[earlier].is_none()) { return true; }
                let mut clock = Clock::new();
                for (&stream, &count) in after[at].iter().filter_map(|&earlier| seen[earlier].as_ref()).flatten() {
                    let own = clock.entry(stream).or_default();
                    *own = (*own).max(count);
                }
                *clock.entry(steps[at].stream).or_default() += 1;
                seen[at] = Some(clock);
                false
            });
            ensure!(open.len() < count, "the streams wait for each other, from step {} on", open[0]);
        }
        Ok(Self { steps, seen: seen.into_iter().flatten().collect() })
    }

    /// The last step queued on `stream` before step `before`.
    pub fn last_on(&self, stream: *mut std::ffi::c_void, before: usize) -> Option<usize> {
        self.steps[..before].iter().rposition(|step| step.stream == stream as usize)
    }

    /// Whether step `later` runs after step `earlier` at any relative speed of the streams.
    pub fn follows(&self, later: usize, earlier: usize) -> bool {
        let stream = self.steps[earlier].stream;
        let need = self.seen[earlier][&stream];
        later != earlier && self.seen[later].get(&stream).is_some_and(|&count| count >= need)
    }
}

/// Queues an event record on `reader`, where a gather's launch would stand; its step.
pub fn mark(fixture: &Fixture, library: &NativeLibrary, reader: &crate::shared::memory::device::Stream<'_>) -> Result<usize> {
    crate::shared::memory::device::Event::new(reader.device)?.record(reader)?;
    let run = fixture.events()?;
    Ok(run.chars().filter(|letter| "RWpwk".contains(*letter)).count() - 1)
}

/// The two orders a prefix copy needs against a gather on either GPU, for real caches without an engine: `copy` queues
/// copies on `copies`, and every stream of `readers` marks a gather before and after it. The orders that are missing.
pub fn unfenced(fixture: &Fixture, library: &NativeLibrary, readers: &[&crate::shared::memory::device::Stream<'_>],
    copies: *mut std::ffi::c_void, copy: impl FnOnce() -> Result<()>) -> Result<Vec<String>> {
    let marks = || readers.iter().map(|reader| mark(fixture, library, reader)).collect::<Result<Vec<_>>>();
    let before = marks()?;
    let start = before.iter().max().context("no reader")? + 1;
    copy()?;
    let after = marks()?;
    let run = Recorded::read(fixture, library, &[])?;
    // The fence's waits open the copies' queue and its `landed` record closes it.
    let landed = run.last_on(copies, after[0]).filter(|&at| at >= start).context("nothing was copied")?;
    let missing = |read: usize, copy: &str| {
        let device = readers.iter().find(|reader| reader.raw as usize == run.steps[read].stream).map(|reader| reader.device.id);
        format!("GPU {}'s gather {copy}", device.unwrap_or(-1))
    };
    Ok(before.iter().filter(|&&read| !run.follows(landed, read)).map(|&read| missing(read, "may still run during the copy"))
        .chain(after.iter().filter(|&&read| !run.follows(read, landed)).map(|&read| missing(read, "may run before the copy has landed")))
        .collect())
}
