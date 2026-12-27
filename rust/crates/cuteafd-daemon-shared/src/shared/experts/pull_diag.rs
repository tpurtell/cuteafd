//! Expert pull (#1518), for the hardware test only: a driver that asks for experts in turn and
//! checks every delivered share against the Sparks' checksum tables (`pull_check`).
//!
//! Runs when `CUTEAFD_DIAG_EXPERT_PULL` names a directory (and `EXPERT_PULL=on`; the Spark
//! workers need `CUTEAFD_DIAG_EXPERT_PULL=1` to build their tables). The file `control` in
//! that directory holds `run`, `cancel` (as `run`, and every fourth ticket is cancelled once
//! its first piece has landed) or anything else to pause. `status.json` is rewritten every
//! second; a wrong share is appended to `wrong.txt`; an error ends the driver with `failed`.
use super::pull::{ExpertKey, State};
use super::pull_attach;
use crate::shared::memory::device::Device;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::Arc;
use std::time::{Duration, Instant};

pub const ENV: &str = "CUTEAFD_DIAG_EXPERT_PULL";
/// Per card; the largest covered expert over all Sparks has to fit.
const AREA: usize = 256 << 20;
const TICKET: Duration = Duration::from_secs(120);

pub struct Driver { stop: Arc<AtomicBool>, thread: Option<std::thread::JoinHandle<()>> }
impl Drop for Driver {
    fn drop(&mut self) {
        self.stop.store(true, Release);
        if let Some(thread) = self.thread.take() { let _ = thread.join(); }
    }
}

/// Starts the driver; `None` without the variable.
pub fn spawn(library: &Arc<NativeLibrary>, peers: &[std::net::SocketAddr], gpus: &[i32]) -> Result<Option<Driver>> {
    let Some(dir) = std::env::var_os(ENV).map(PathBuf::from) else {
        if pull_attach::enabled()? { tracing::info!("EXPERT_PULL=on: nothing requests experts yet (#1520), so nothing is attached"); }
        return Ok(None);
    };
    ensure!(pull_attach::enabled()?, "{ENV} needs EXPERT_PULL=on");
    let (stop, library, peers, gpus) = (Arc::new(AtomicBool::new(false)), Arc::clone(library), peers.to_vec(), gpus.to_vec());
    let stopping = Arc::clone(&stop);
    let thread = std::thread::Builder::new().name("expert-pull-test".into()).spawn(move || {
        if let Err(error) = run(&library, &peers, &gpus, &dir, &stopping) {
            tracing::error!("expert pull test driver failed: {error:#}");
            let _ = std::fs::write(dir.join("failed"), format!("{error:#}\n"));
        }
    }).context("starting the expert pull test driver")?;
    Ok(Some(Driver { stop, thread: Some(thread) }))
}

#[derive(Default, serde::Serialize)]
struct Status { tickets: u64, complete: u64, cancelled: u64, failed: u64, shares_compared: u64, pieces_compared: u64, wrong: u64, bytes: u64,
    pieces: u64, discarded: u64, skipped: u64, late: u64, idle_late: u64, refused: u64 }

fn publish(dir: &Path, status: &Status) -> Result<()> {
    std::fs::write(dir.join("status.json.tmp"), serde_json::to_vec(status)?)?;
    Ok(std::fs::rename(dir.join("status.json.tmp"), dir.join("status.json"))?)
}

fn run(library: &Arc<NativeLibrary>, peers: &[std::net::SocketAddr], gpus: &[i32], dir: &Path, stop: &AtomicBool) -> Result<()> {
    let (pulls, tables) = pull_attach::attach(library, peers, gpus, AREA, true)?;
    // What every Spark that holds an expert also covers with sums.
    let covered: Vec<ExpertKey> = tables[0].covered().map(|(layer, expert)| ExpertKey { layer, expert }).filter(|&key| {
        pulls.shares(key).is_ok_and(|shares| shares.iter().all(|share| tables[share.rank as usize].covered().any(|held| held == (key.layer, key.expert)))
            && shares.iter().map(|share| share.bytes as usize).sum::<usize>() <= AREA)
    }).collect();
    ensure!(!covered.is_empty(), "no expert is covered by every Spark's checksum table");
    let leases = (0..gpus.len()).map(|card| pulls.area(card as u8)).collect::<Result<Vec<_>, _>>()?;
    let (mut host, mut status, mut published) = (vec![0u8; AREA], Status::default(), Instant::now());
    tracing::info!(covered = covered.len(), cards = gpus.len(), "expert pull test driver ready");
    while !stop.load(Acquire) {
        let mode = std::fs::read_to_string(dir.join("control")).unwrap_or_default();
        let mode = mode.trim();
        if published.elapsed() >= Duration::from_secs(1) {
            let counts = pulls.counts();
            (status.pieces, status.discarded, status.skipped, status.late, status.idle_late, status.refused) =
                (counts.pieces, counts.discarded, counts.skipped, counts.late, counts.idle_late, counts.refused);
            publish(dir, &status)?;
            published = Instant::now();
        }
        if mode != "run" && mode != "cancel" {
            std::thread::sleep(Duration::from_millis(20));
            continue;
        }
        let (key, card) = (covered[status.tickets as usize % covered.len()], (status.tickets as usize % gpus.len()) as u8);
        let cancel = mode == "cancel" && status.tickets % 4 == 3;
        // Always the same range: what a cancelled ticket left there must not reach the next one.
        let ticket = pulls.request(key, card, 0)?;
        let (since, mut sent) = (Instant::now(), false);
        let state = loop {
            let state = pulls.state(ticket);
            if state.ended() { break state; }
            if !sent && (stop.load(Acquire) || (cancel && state == State::Landing)) {
                pulls.cancel(ticket);
                sent = true;
            }
            ensure!(since.elapsed() < TICKET, "a ticket for layer {} expert {} is {state:?} after {TICKET:?}", key.layer, key.expert);
            std::thread::sleep(Duration::from_micros(200));
        };
        status.tickets += 1;
        match state {
            State::Complete => {
                let shares = pulls.shares(key)?;
                let total: usize = shares.iter().map(|share| share.bytes as usize).sum();
                let area = leases[card as usize].buffer();
                Device { library, id: gpus[card as usize] }.run(|| library.copy_d2h_quiescent(&mut host[..total], CuteafdDeviceBuffer { bytes: total, ..area }))?;
                let mut at = 0;
                for share in shares {
                    match tables[share.rank as usize].verify(share.rank, key.layer, key.expert, &host[at..at + share.bytes as usize]) {
                        Ok(pieces) => status.pieces_compared += pieces as u64,
                        Err(error) => {
                            status.wrong += 1;
                            tracing::error!("expert pull test: {error:#}");
                            writeln!(std::fs::OpenOptions::new().create(true).append(true).open(dir.join("wrong.txt"))?, "ticket {}: {error:#}", status.tickets)?;
                        }
                    }
                    at += share.bytes as usize;
                }
                (status.complete, status.shares_compared, status.bytes) = (status.complete + 1, status.shares_compared + shares.len() as u64, status.bytes + total as u64);
            }
            State::Cancelled => status.cancelled += 1,
            other => {
                status.failed += 1;
                publish(dir, &status)?;
                anyhow::bail!("a ticket for layer {} expert {} ended {other:?}", key.layer, key.expert);
            }
        }
        pulls.close(ticket);
    }
    publish(dir, &status)
}
