//! Startup-only weight transaction. No inference socket or placement seal changes
//! until every rank has initialized, or discarded, its unpublished candidate.
#[cfg(test)]
mod tests;

use super::{read, write};
use anyhow::{ensure, Context, Result};
use cuteafd_core::RoutedSparkSlice;
pub use cuteafd_loader_placement::push_load::Credentials;
use serde::{Deserialize, Serialize};
use std::net::TcpStream;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Placement {
    pub slice: RoutedSparkSlice,
    pub fingerprint: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Offer {
    pub rank: usize,
    pub host: String,
    pub arena_bytes: u64,
    pub placement: Vec<Placement>,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "message", rename_all = "snake_case", deny_unknown_fields)]
enum Frame {
    /// `reason` says why a rank offers no push (absent `offer`).
    Offer { offer: Option<Offer>, #[serde(default)] reason: Option<String> },
    /// This rank's part of the group, or (absent `credentials`) why the
    /// group did not open.
    Begin { credentials: Option<Credentials>, #[serde(default)] reason: Option<String> },
    /// `reason` is the rank's own cause when it could not join or initialize.
    Joined { success: bool, #[serde(default)] reason: Option<String> },
    Completed { success: bool, #[serde(default)] reason: Option<String> },
    Commit { success: bool },
    Drained,
    Mount,
}

/// The coordinator validates all offers before opening the optional group.
/// Failed optional setup sends one mount decision, without device allocations.
pub fn coordinate(streams: &mut [TcpStream],
    prepare: impl FnOnce(&[Offer]) -> Result<cuteafd_loader_placement::push_load::PushGroup>) -> Result<()> {
    coordinate_outcome(streams, prepare).map(|_| ())
}

/// [`coordinate`], returning the group's outcome (also kept for `/v1/stats`).
pub fn coordinate_outcome(streams: &mut [TcpStream],
    prepare: impl FnOnce(&[Offer]) -> Result<cuteafd_loader_placement::push_load::PushGroup>) -> Result<Outcome> {
    let result = coordinate_inner(streams, prepare);
    match &result {
        Ok(outcome) => cuteafd_core::push_outcome::record(outcome.clone()),
        Err(error) => {
            tracing::warn!(error = %format!("{error:#}"), "weight push driver failed; shutting down rank control streams");
            cuteafd_core::push_outcome::record(Outcome::Fallback { group: None,
                failures: vec![(None, format!("driver: {error:#}"))] });
            for stream in streams { let _ = stream.shutdown(std::net::Shutdown::Both); }
        }
    }
    result
}

use cuteafd_core::push_outcome::Outcome;

/// The group as a whole: every failing rank's own cause (rank `None` for the
/// driver), logged at WARN. Each rank then loads through the mount, or refuses
/// where its namespace forbids the mount.
fn fell_back(group: Option<u64>, failures: Vec<(Option<usize>, String)>) -> Outcome {
    for (rank, reason) in &failures {
        tracing::warn!(group, rank, %reason, "weight push group failed; ranks fall back to the mount where allowed");
    }
    Outcome::Fallback {
        group,
        failures,
    }
}

/// A Begin cause stays well inside one control frame.
fn bounded(mut reason: String) -> String {
    const LIMIT: usize = 4096;
    if reason.len() > LIMIT {
        let mut end = LIMIT;
        while !reason.is_char_boundary(end) { end -= 1; }
        reason.truncate(end);
        reason.push_str(" …");
    }
    reason
}

/// A worker may already have rejected its candidate while the hub continues
/// reporting progress from other ranks. Inspect only complete control lines:
/// a partial reply must neither block delivery nor change the socket mode.
/// Leave every reply queued for the normal completion and drain barriers.
fn pending_rejection(streams: &[TcpStream], buf: &mut [u8]) -> Result<Option<usize>> {
    use rustix::net::{recv, RecvFlags};
    for (rank, stream) in streams.iter().enumerate() {
        let len = match recv(stream, &mut *buf, RecvFlags::PEEK | RecvFlags::DONTWAIT) {
            Ok((_, len)) => len,
            Err(rustix::io::Errno::AGAIN | rustix::io::Errno::INTR) => continue,
            Err(error) => return Err(error).with_context(|| format!("push rank {rank} completion")),
        };
        ensure!(len > 0, "push rank {rank} closed before completion");
        let Some(end) = buf[..len].iter().position(|&b| b == b'\n') else {
            ensure!(len < buf.len(), "push rank {rank} exceeded the control frame limit");
            continue;
        };
        match super::parse_control::<Frame>(&buf[..=end])? {
            Frame::Completed { success: false, .. } => return Ok(Some(rank)),
            Frame::Completed { success: true, .. } => {}
            _ => anyhow::bail!("expected initialized push result from rank {rank}"),
        }
    }
    Ok(None)
}

fn coordinate_inner(streams: &mut [TcpStream],
    prepare: impl FnOnce(&[Offer]) -> Result<cuteafd_loader_placement::push_load::PushGroup>) -> Result<Outcome> {
    let mut offers = Vec::new();
    let mut failures = Vec::new();
    let mut at = std::time::Instant::now();
    // The time since the step before, over all ranks: a rank's own steps are in its own log.
    let mut step = |step: &'static str| {
        tracing::info!(step, elapsed_ms = at.elapsed().as_millis() as u64, "weight push step");
        at = std::time::Instant::now();
    };
    for (rank, stream) in streams.iter().enumerate() {
        match read(stream)? {
            Frame::Offer { offer: Some(offer), .. } => {
                ensure!(offer.rank == rank, "push placement rank differs from admission");
                offers.push(offer);
            }
            Frame::Offer { offer: None, reason } =>
                failures.push((Some(rank), format!("no push offer: {}", reason.as_deref().unwrap_or("unavailable")))),
            _ => anyhow::bail!("expected push placement offer"),
        }
    }
    step("group: every rank has offered");
    let group = if failures.is_empty() {
        match prepare(&offers) {
            Ok(group) if (0..streams.len()).all(|rank| group.credentials(rank).is_some()) => Some(group),
            Ok(_) => { failures.push((None, "push setup: the hub groups do not cover every rank".into())); None }
            Err(error) => { failures.push((None, format!("push setup: {error:#}"))); None }
        }
    } else { None };
    step("group: prepared");
    let Some(mut group) = group else {
        // Every rank learns the real cause: one that may not mount must name it.
        let reason = Some(bounded(failures.iter().map(|(rank, cause)| match rank {
            Some(rank) => format!("rank {rank}: {cause}"),
            None => cause.clone(),
        }).collect::<Vec<_>>().join("; ")));
        for stream in streams.iter_mut() { write(stream, &Frame::Begin { credentials: None, reason: reason.clone() })?; }
        return Ok(fell_back(None, failures));
    };
    for (rank, stream) in streams.iter_mut().enumerate() {
        write(stream, &Frame::Begin { credentials: group.credentials(rank), reason: None })?;
    }
    let (id, hub_groups) = (Some(group.id()), group.groups());
    for (rank, stream) in streams.iter().enumerate() {
        match read(stream)? {
            Frame::Joined { success, reason } => if !success {
                failures.push((Some(rank), format!("join: {}", reason.as_deref().unwrap_or("failed"))));
            },
            _ => anyhow::bail!("expected push join result"),
        }
    }
    let mut rejected = None;
    step("group: every rank has joined");
    if failures.is_empty() {
        let delivered = (|| -> Result<()> {
            group.start()?;
            step("group: SparkNest has started");
            let mut buf = vec![0; super::CONTROL_LIMIT];
            while !matches!(group.next()?, cuteafd_loader_placement::push_load::proto::Event::Done) {
                rejected = pending_rejection(streams, &mut buf)?;
                if let Some(rank) = rejected {
                    tracing::warn!(group = id, rank, "rank rejected push during delivery; cancelling all hub groups");
                    break;
                }
            }
            Ok(())
        })();
        if let Err(error) = delivered {
            failures.push((None, format!("delivery: {error:#}")));
        }
    }
    step("group: SparkNest has delivered");
    // On failure, cancel before waiting for consumers. On success, retain the
    // hub until every rank has consumed its own Done and initialized its arena.
    let group = if failures.is_empty() && rejected.is_none() { Some(group) } else { drop(group); None };
    for (rank, stream) in streams.iter().enumerate() {
        match read(stream).with_context(|| format!("push group {} rank {rank} completion", id.unwrap_or_default()))? {
            Frame::Completed { success: initialized, reason } => if !initialized {
                failures.push((Some(rank), format!("initialize: {}", reason.as_deref().unwrap_or("failed"))));
            },
            _ => anyhow::bail!("expected initialized push result"),
        }
    }
    drop(group);
    step("group: every rank has finished");
    let success = failures.is_empty() && rejected.is_none();
    // A control frame requires its newline. Stage every body first so a
    // broken rank cannot release an earlier candidate during this pass.
    // The final delimiters are still independent TCP writes. A late error
    // aborts admission and closes every stream, never retries or mounts.
    use std::io::Write;
    let decision = serde_json::to_vec(&Frame::Commit { success })?;
    for (phase, bytes) in [("body", decision.as_slice()), ("delimiter", &b"\n"[..])] {
        for (rank, stream) in streams.iter_mut().enumerate() {
            #[cfg(test)]
            tests::inject_commit_failure(phase, rank, stream)?;
            stream.write_all(bytes).with_context(|| format!(
                "push group {} rank {rank} commit decision {phase}", id.unwrap_or_default()))?;
        }
    }
    let outcome = if success {
        tracing::info!(group = id, ranks = streams.len(), hub_groups, "weight push commit sent to every initialized rank");
        Outcome::Committed { group: id.unwrap_or_default(), ranks: streams.len() }
    } else {
        fell_back(id, failures)
    };
    if !success {
        for stream in streams.iter() {
            ensure!(matches!(read::<Frame>(stream)?, Frame::Drained), "expected discarded push owner");
        }
        // No mount allocation may overlap another rank's failed push owner.
        for stream in streams.iter_mut() { write(stream, &Frame::Mount)?; }
    }
    Ok(outcome)
}

/// The coordinator's decision for one rank's offer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Begin {
    /// Join this part of the group.
    Join(Credentials),
    /// The group did not open, for this cause.
    Declined(String),
}

impl Begin {
    pub fn credentials(self) -> Option<Credentials> {
        match self { Self::Join(credentials) => Some(credentials), Self::Declined(_) => None }
    }
}

pub fn offer(stream: &mut TcpStream, offer: Option<Offer>) -> Result<Begin> {
    offer_with(stream, offer.ok_or_else(|| "unavailable".to_string()))
}

/// Offer this rank, or say why it cannot push.
pub fn offer_with(stream: &mut TcpStream, offer: std::result::Result<Offer, String>) -> Result<Begin> {
    let mut frame = match offer {
        Ok(offer) => Frame::Offer { offer: Some(offer), reason: None },
        Err(reason) => Frame::Offer { offer: None, reason: Some(reason) },
    };
    // Oversized optional metadata must select mount, not leave a partial frame
    // that desynchronizes the admission stream used by the normal loader.
    if serde_json::to_vec(&frame)?.len() >= super::CONTROL_LIMIT {
        frame = Frame::Offer { offer: None, reason: Some("push offer exceeds the control frame limit".into()) };
    }
    write(stream, &frame)?;
    match read(stream)? {
        Frame::Begin { credentials: Some(credentials), .. } => Ok(Begin::Join(credentials)),
        Frame::Begin { credentials: None, reason } =>
            Ok(Begin::Declined(reason.unwrap_or_else(|| "the coordinator gave no cause".into()))),
        _ => anyhow::bail!("expected push begin decision"),
    }
}

pub fn joined(stream: &mut TcpStream, success: bool) -> Result<()> {
    joined_with(stream, if success { Ok(()) } else { Err("failed".into()) })
}

/// Report the join, with this rank's cause on failure.
pub fn joined_with(stream: &mut TcpStream, result: std::result::Result<(), String>) -> Result<()> {
    write(stream, &Frame::Joined { success: result.is_ok(), reason: result.err() })
}

/// A false result obligates the caller to drop its candidate before `drained`.
pub fn completed(stream: &mut TcpStream, success: bool) -> Result<bool> {
    completed_with(stream, if success { Ok(()) } else { Err("failed".into()) })
}

/// [`completed`] carrying this rank's cause on failure.
pub fn completed_with(stream: &mut TcpStream, result: std::result::Result<(), String>) -> Result<bool> {
    let initialized = result.is_ok();
    write(stream, &Frame::Completed { success: initialized, reason: result.err() })?;
    match read(stream)? {
        Frame::Commit { success } => {
            ensure!(!success || initialized, "coordinator committed a rejected push candidate");
            Ok(success)
        }
        _ => anyhow::bail!("expected whole-group push commit"),
    }
}

pub fn drained(stream: &mut TcpStream) -> Result<()> {
    write(stream, &Frame::Drained)?;
    ensure!(matches!(read::<Frame>(stream)?, Frame::Mount), "expected whole-group mount barrier");
    Ok(())
}
