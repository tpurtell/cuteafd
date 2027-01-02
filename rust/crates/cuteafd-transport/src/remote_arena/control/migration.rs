//! One RACT request per connection. Only the thread owning the loaded rank
//! can turn an accepted request into a receipt.
use super::*;
use rustix::{
    event::{eventfd, poll, EventfdFlags, PollFd, PollFlags, Timespec},
    io::{read, retry_on_intr, write, Errno},
};
use std::{
    io,
    os::fd::{AsFd, BorrowedFd, OwnedFd},
    sync::{atomic::AtomicBool, mpsc},
};

/// The only image starts at byte zero. Never include the ready word or THP tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Transaction {
    pub promotion_id: u64,
    pub epoch: u64,
    pub layer: usize,
    pub promote: usize,
    pub victim: usize,
    pub slot_generation: u64,
    pub stride: u64,
    pub bytes: u64,
}

/// The endpoint order is the rank's ModelAdmission order, never an RTX
/// lane number. An idle, registered endpoint proves Some(0). A missing
/// endpoint has no cutoff. Only the coordinator validates actual replies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cutoff {
    pub published_epoch: u64,
    pub last_replies: [Option<u64>; 8],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Operation {
    Ready,
    Reserve(Transaction),
    Drain(Transaction, Cutoff),
    Apply(Transaction, Cutoff),
    Commit(Transaction),
    Status(Transaction),
    Cancel(Transaction),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Request {
    pub protocol_version: u32,
    pub worker_session_id: u64,
    pub rank: usize,
    pub selection_digest: String,
    pub mr_generation: u64,
    pub operation: Operation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Receipt {
    Ready,
    Reserved,
    Drained(Cutoff),
    Applied(Cutoff),
    Committed(Cutoff),
    Cancelled,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Refusal {
    Mismatch,
    Busy,
    Unavailable,
}

/// Level-triggered across both admission and migration. Producers publish
/// before signalling. The owner clears only before its next queue sweep.
#[derive(Clone)]
pub struct OwnerWake(Arc<OwnedFd>);

impl OwnerWake {
    pub fn new() -> io::Result<Self> {
        Ok(Self(Arc::new(eventfd(
            0,
            EventfdFlags::NONBLOCK | EventfdFlags::CLOEXEC,
        )?)))
    }

    pub fn signal(&self) -> io::Result<()> {
        match retry_on_intr(|| write(&*self.0, &1u64.to_ne_bytes())) {
            Ok(_) | Err(Errno::AGAIN) => Ok(()), // Saturation is already readable.
            Err(error) => Err(error.into()),
        }
    }

    pub fn drain(&self) -> io::Result<()> {
        match retry_on_intr(|| read(&*self.0, &mut [0u8; 8])) {
            Ok(_) | Err(Errno::AGAIN) => Ok(()),
            Err(error) => Err(error.into()),
        }
    }

    /// No connected QP. Bound the wait for sidecar health and listener exit.
    pub fn wait(&self, window: Duration) -> io::Result<()> {
        let mut fds = [PollFd::new(&*self.0, PollFlags::IN)];
        let timeout = Timespec::try_from(window).map_err(|_| io::ErrorKind::InvalidInput)?;
        match poll(&mut fds, Some(&timeout)) {
            Ok(0) | Err(Errno::INTR) => Ok(()),
            Ok(_) => self.drain(),
            Err(error) => Err(error.into()),
        }
    }
}

impl AsFd for OwnerWake {
    fn as_fd(&self) -> BorrowedFd<'_> {
        self.0.as_fd()
    }
}

pub(super) struct Route {
    digest: String,
    sender: mpsc::SyncSender<Pending>,
    releases: mpsc::SyncSender<Release>,
    busy: Arc<AtomicBool>,
    wake: OwnerWake,
}

// A sealed rank has exactly one committed export and one writeback. Notify
// its GPU owner under the slot lock, before either mapping can disappear.
// Only a successful release AND a written ACK complete the notification.
struct Release {
    owner: RemoteArenaOwner,
    acknowledged: mpsc::Receiver<()>,
}

impl Route {
    pub(super) fn releasing(&self, owner: RemoteArenaOwner) -> mpsc::Sender<()> {
        let (done, acknowledged) = mpsc::channel();
        let _ = self.releases.try_send(Release {
            owner,
            acknowledged,
        });
        done
    }
}

// A socket timeout does not free the rank if the GPU owner still holds the
// request. Conversely the owner may finish before the handler sends its ack.
struct Permit(Arc<AtomicBool>);

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

pub struct Inbox {
    receiver: mpsc::Receiver<Pending>,
    releases: mpsc::Receiver<Release>,
    pub wake: OwnerWake,
}

pub struct Pending {
    request: Request,
    deadline: Instant,
    result: mpsc::SyncSender<Result<Receipt, Refusal>>,
    permit: Arc<Permit>,
}

impl Inbox {
    pub fn try_next(&self) -> Option<Pending> {
        self.receiver.try_recv().ok()
    }

    /// Terminal only. The listener stays up while the second owner is
    /// released. An unsolicited disconnect cannot start a graceful exit.
    pub fn finish_releases(&self) -> Result<(), RemoteArenaControlError> {
        self.wait_releases(RELEASE_IN_PROGRESS_DEADLINE)
    }

    fn wait_releases(&self, timeout: Duration) -> Result<(), RemoteArenaControlError> {
        let deadline = Instant::now() + timeout;
        let remaining = || deadline.saturating_duration_since(Instant::now());
        let missing = |owner| {
            RemoteArenaControlError::UnexpectedResponse(format!(
                "missing committed {owner:?} release acknowledgement"
            ))
        };
        for owner in [
            RemoteArenaOwner::ExpertExport,
            RemoteArenaOwner::ExpertWriteback,
        ] {
            let release = if owner == RemoteArenaOwner::ExpertExport {
                self.releases.try_recv().map_err(|_| missing(owner))?
            } else {
                self.releases
                    .recv_timeout(remaining())
                    .map_err(|_| missing(owner))?
            };
            if release.owner != owner {
                return Err(missing(owner));
            }
            release
                .acknowledged
                .recv_timeout(remaining())
                .map_err(|_| missing(owner))?;
        }
        Ok(())
    }
}

impl Pending {
    pub fn respond(self, run: impl FnOnce(&Request) -> Result<Receipt, Refusal>) {
        let Self { request, deadline, result, permit } = self;
        if Instant::now() < deadline {
            let outcome = run(&request);
            // The handler can publish the reply as soon as we send it.
            drop(permit);
            let _ = result.try_send(outcome);
        }
    }
}

impl<D: RemoteArenaResponderDriver> SparkRemoteArenaHost<D> {
    /// Install once, after local assignment and before exposing the host.
    pub fn bind_migration_owner(
        &self,
        digest: &str,
        wake: OwnerWake,
    ) -> Result<Inbox, RemoteArenaControlError> {
        let (sender, receiver) = mpsc::sync_channel(1);
        let (releases, retired) = mpsc::sync_channel(2);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if self.expert_export_generation() != 0
            || !matches!(state.expert_export, OwnerSlot::Empty)
            || !state.writeback.armed()
            || state.writeback.migration.is_some()
            || digest.len() != 64
            || !digest
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(RemoteArenaControlError::InvalidArgument(
                "invalid or repeated Spark migration owner".into(),
            ));
        }
        state.writeback.migration = Some(Arc::new(Route {
            digest: digest.to_owned(),
            sender,
            releases,
            busy: Arc::new(AtomicBool::new(false)),
            wake: wake.clone(),
        }));
        Ok(Inbox {
            receiver,
            releases: retired,
            wake,
        })
    }

    fn migration_route(
        &self,
        request: &Request,
        acknowledging: bool,
    ) -> Result<Arc<Route>, Refusal> {
        if request.protocol_version != REMOTE_ARENA_CONTROL_VERSION
            || request.worker_session_id != self.worker_session_id
            || request.rank != self.rank
            || request.mr_generation == 0
        {
            return Err(Refusal::Mismatch);
        }
        let state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let wb = &state.writeback;
        let route = wb.migration.as_ref().ok_or(Refusal::Unavailable)?;
        let OwnerSlot::Committed(slot) = &wb.slot else {
            return Err(Refusal::Unavailable);
        };
        if request.selection_digest != route.digest || request.mr_generation != slot.mr_generation {
            return Err(Refusal::Mismatch);
        }
        if acknowledging && !wb.pinned() {
            return Err(Refusal::Unavailable);
        }
        Ok(Arc::clone(route))
    }

    pub(super) fn handle_migration(
        &self,
        stream: &mut TcpStream,
        request: Request,
    ) -> Result<(), RemoteArenaControlError> {
        let deadline = Instant::now() + self.timeout;
        let mut held = None;
        let result = (|| {
            let route = self.migration_route(&request, false)?;
            if route.busy.swap(true, Ordering::AcqRel) {
                return Err(Refusal::Busy);
            }
            let permit = held.insert(Arc::new(Permit(Arc::clone(&route.busy))));
            let (result, reply) = mpsc::sync_channel(1);
            let pending = Pending {
                request: request.clone(),
                deadline,
                result,
                permit: Arc::clone(permit),
            };
            route
                .sender
                .try_send(pending)
                .map_err(|_| Refusal::Unavailable)?;
            route.wake.signal().map_err(|_| Refusal::Unavailable)?;
            let receipt = reply
                .recv_timeout(deadline.saturating_duration_since(Instant::now()))
                .map_err(|_| Refusal::Unavailable)??;
            // Release may have torn down the QPs while the owner was working.
            self.migration_route(&request, true)?;
            Ok(receipt)
        })();
        // Never block a Status probe behind a socket write. A timed-out
        // request still executing on the owner retains its own permit.
        drop(held);
        write_len_frame_until(
            stream,
            &RemoteArenaControlResponse::ExpertMigration { request, result },
            deadline,
        )
    }
}

impl<B: RemoteArenaBackend> ExpertWritebackAttachment<B> {
    /// Bind to this attachment's original session and MR, including on retry.
    /// Recover ambiguous results with Status for the same transaction.
    pub fn migrate(
        &self,
        rank: usize,
        selection_digest: &str,
        operation: Operation,
        deadline: Instant,
    ) -> Result<Receipt, RemoteArenaControlError> {
        // Only the client that completed this attachment's ordered readback
        // may issue Apply. Commit additionally needs Apply on every rank.
        if matches!(operation, Operation::Apply(..) | Operation::Commit(_)) {
            return Err(RemoteArenaControlError::MigrationRefused(
                Refusal::Unavailable,
            ));
        }
        let require_unposted = matches!(
            operation,
            Operation::Reserve(_) | Operation::Cancel(_) | Operation::Drain(..)
        );
        self.target(rank, selection_digest, require_unposted)?
            .exchange(operation, deadline)
    }

    fn target(
        &self,
        rank: usize,
        selection_digest: &str,
        require_unposted: bool,
    ) -> Result<Target, RemoteArenaControlError> {
        let invalid = || RemoteArenaControlError::InvalidArgument("unknown migration rank".into());
        let peer = self
            .peers
            .iter()
            .find(|p| p.rank == rank)
            .ok_or_else(invalid)?;
        let attached = self
            .ranks
            .iter()
            .find(|r| r.rank == rank)
            .ok_or_else(invalid)?;
        if require_unposted && (!self.unposted(rank) || attached.engine.is_terminal()) {
            return Err(RemoteArenaControlError::MigrationRefused(
                Refusal::Unavailable,
            ));
        }
        Ok(Target {
            peer: *peer,
            digest: selection_digest.to_owned(),
            mr_generation: attached.mr_generation,
        })
    }

    /// The exact transaction and exchange cutoff travel with this client
    /// from the first Drain through the final Status, including lost replies.
    pub fn drain_client(
        &self,
        rank: usize,
        digest: &str,
        tx: Transaction,
        cutoff: Cutoff,
    ) -> Result<RankClient, RemoteArenaControlError> {
        Ok(RankClient {
            target: self.target(rank, digest, true)?,
            attachment: Arc::clone(&self.identity),
            tx,
            cutoff,
            phase: Phase::Drain,
        })
    }

    /// Admit Commit only as a group. Individual clients cannot skip the
    /// all-rank Apply barrier or mix replies from two return transactions.
    pub fn begin_commits(&self, clients: &mut [RankClient]) -> Result<(), RemoteArenaControlError> {
        self.check_group(clients, Phase::Applied)?;
        for client in clients {
            client.phase = Phase::Commit;
        }
        Ok(())
    }

    /// Return the exact transactions acknowledged by these physical ranks.
    /// A partial group never supplies even one retirement proof to the caller.
    pub fn committed_transactions(
        &self,
        clients: &[RankClient],
    ) -> Result<Vec<Transaction>, RemoteArenaControlError> {
        self.check_group(clients, Phase::Committed)?;
        Ok(clients.iter().map(|c| c.tx).collect())
    }

    fn check_group(
        &self,
        clients: &[RankClient],
        phase: Phase,
    ) -> Result<(), RemoteArenaControlError> {
        let mismatch = || RemoteArenaControlError::MigrationRefused(Refusal::Mismatch);
        let first = clients.first().ok_or_else(mismatch)?;
        if clients.len() != self.ranks.len() {
            return Err(mismatch());
        }
        for (rank, client) in clients.iter().enumerate() {
            // Rank-local extents, future slot generations and endpoint
            // sequences can differ. Each already matched its own reply.
            let tx = Transaction {
                bytes: client.tx.bytes,
                slot_generation: client.tx.slot_generation,
                ..first.tx
            };
            if !matches!(
                (&client.phase, &phase),
                (Phase::Applied, Phase::Applied) | (Phase::Committed, Phase::Committed)
            ) || !Arc::ptr_eq(&self.identity, &client.attachment)
                || client.tx != tx
                || client.target.peer.rank != rank
                || !self.peers.contains(&client.target.peer)
                || client.target.digest != first.target.digest
                || client.cutoff.published_epoch != first.cutoff.published_epoch
                || !self.ranks.iter().any(|r| {
                    r.rank == rank
                        && r.mr_generation == client.target.mr_generation
                        && !r.engine.is_terminal()
                })
            {
                return Err(mismatch());
            }
        }
        Ok(())
    }
}

enum Phase {
    Drain,
    Writing(Option<super::writeback::Cursor>),
    Apply,
    Applied,
    Commit,
    Committed,
    Failed,
}

/// Neither a Drained response by itself nor a successfully posted WRITE
/// can authorize Apply. The sole ordered image and its CQ progress belong
/// to the client across nonblocking engine ticks.
pub struct RankClient {
    target: Target,
    attachment: Arc<()>,
    tx: Transaction,
    cutoff: Cutoff,
    phase: Phase,
}

impl RankClient {
    /// Called off the engine thread. Return false only when Status proved
    /// the previous operation is still needed. A timeout must query Status.
    pub fn request(
        &mut self,
        status: bool,
        deadline: Instant,
    ) -> Result<bool, RemoteArenaControlError> {
        let (operation, before, after) = match self.phase {
            Phase::Drain => (
                Operation::Drain(self.tx, self.cutoff),
                Receipt::Reserved,
                Receipt::Drained(self.cutoff),
            ),
            Phase::Apply => (
                Operation::Apply(self.tx, self.cutoff),
                Receipt::Drained(self.cutoff),
                Receipt::Applied(self.cutoff),
            ),
            Phase::Commit => (
                Operation::Commit(self.tx),
                Receipt::Applied(self.cutoff),
                Receipt::Committed(self.cutoff),
            ),
            _ => return Err(RemoteArenaControlError::MigrationRefused(Refusal::Mismatch)),
        };
        let receipt = self.target.exchange(
            if status {
                Operation::Status(self.tx)
            } else {
                operation
            },
            deadline,
        )?;
        if status && receipt == before {
            return Ok(false);
        }
        if receipt != after {
            return Err(RemoteArenaControlError::UnexpectedResponse(
                "conflicting Spark migration status".into(),
            ));
        }
        self.phase = match self.phase {
            Phase::Drain => Phase::Writing(None),
            Phase::Apply => Phase::Applied,
            Phase::Commit => Phase::Committed,
            _ => unreachable!(),
        };
        Ok(true)
    }

    /// Bind the source's immutable reservation again before every submission.
    /// A failed or abandoned cursor is terminal, including after a partial post.
    pub fn advance_image<B: RemoteArenaBackend, E: From<RemoteArenaError>>(
        &mut self,
        attachment: &mut ExpertWritebackAttachment<B>,
        rank: usize,
        digest: &str,
        tx: Transaction,
        run: impl FnOnce(&mut WritebackImage<'_, B>) -> Result<(), E>,
    ) -> Result<bool, E> {
        let Phase::Writing(mut cursor) = std::mem::replace(&mut self.phase, Phase::Failed) else {
            return Err(
                RemoteArenaError::InvalidArgument("Spark image is not writable".into()).into(),
            );
        };
        if !Arc::ptr_eq(&attachment.identity, &self.attachment)
            || self.tx != tx
            || self.target.digest != digest
            || self.target.peer.rank != rank
            || !attachment.peers.contains(&self.target.peer)
            || !attachment
                .ranks
                .iter()
                .any(|r| r.rank == rank && r.mr_generation == self.target.mr_generation)
        {
            return Err(RemoteArenaError::InvalidArgument(
                "foreign Spark return reservation".into(),
            )
            .into());
        }
        let sealed = attachment.advance_return(rank, tx, &mut cursor, run)?;
        self.phase = if sealed {
            Phase::Apply
        } else {
            Phase::Writing(cursor)
        };
        Ok(sealed)
    }
}

struct Target {
    peer: SparkControlPeer,
    digest: String,
    mr_generation: u64,
}

impl Target {
    fn exchange(
        &self,
        operation: Operation,
        deadline: Instant,
    ) -> Result<Receipt, RemoteArenaControlError> {
        let request = Request {
            protocol_version: REMOTE_ARENA_CONTROL_VERSION,
            worker_session_id: self.peer.worker_session_id,
            rank: self.peer.rank,
            selection_digest: self.digest.clone(),
            mr_generation: self.mr_generation,
            operation,
        };
        let mut stream = TcpStream::connect_timeout(&self.peer.addr, remaining_until(deadline)?)?;
        stream.set_nodelay(true)?;
        write_all_until(&mut stream, &REMOTE_ARENA_CONTROL_MAGIC, deadline)?;
        write_len_frame_until(
            &mut stream,
            &RemoteArenaControlRequest::ExpertMigration(request.clone()),
            deadline,
        )?;
        if let RemoteArenaControlResponse::ExpertMigration {
            request: echoed,
            result,
        } = read_len_frame_until(&mut stream, deadline)?
        {
            if request == echoed {
                let receipt = result.map_err(RemoteArenaControlError::MigrationRefused)?;
                if matches!(
                    (request.operation, receipt),
                    (Operation::Ready, Receipt::Ready)
                        | (
                            Operation::Reserve(_) | Operation::Status(_),
                            Receipt::Reserved
                        )
                        | (
                            Operation::Status(_),
                            Receipt::Drained(_) | Receipt::Applied(_)
                        )
                        | (
                            Operation::Commit(_) | Operation::Status(_),
                            Receipt::Committed(_)
                        )
                        | (
                            Operation::Cancel(_) | Operation::Status(_),
                            Receipt::Cancelled
                        )
                ) || matches!((request.operation, receipt),
                    (Operation::Drain(_, expected), Receipt::Drained(actual))
                    | (Operation::Apply(_, expected), Receipt::Applied(actual)) if expected == actual)
                {
                    return Ok(receipt);
                }
            }
        }
        Err(RemoteArenaControlError::UnexpectedResponse(
            "mismatched Spark migration receipt".into(),
        ))
    }
}

#[cfg(test)]
#[test]
fn writeback_shutdown_needs_both_committed_release_acks_in_order() -> anyhow::Result<()> {
    use RemoteArenaOwner::{ExpertExport, ExpertWriteback};
    let (releases, retired) = mpsc::sync_channel(2);
    let route = Route {
        digest: "ab".repeat(32),
        sender: mpsc::sync_channel(1).0,
        releases,
        busy: Arc::new(AtomicBool::new(false)),
        wake: OwnerWake::new()?,
    };
    let inbox = Inbox {
        receiver: mpsc::sync_channel(1).1,
        releases: retired,
        wake: route.wake.clone(),
    };
    // EOF alone, writeback first, a missing second release, and an
    // unsuccessful handler (dropped completion) all remain terminal errors.
    assert!(inbox.finish_releases().is_err());
    route.releasing(ExpertWriteback).send(())?;
    assert!(inbox.finish_releases().is_err());
    route.releasing(ExpertExport).send(())?;
    assert!(inbox.wait_releases(Duration::ZERO).is_err());
    route.releasing(ExpertExport).send(())?;
    drop(route.releasing(ExpertWriteback));
    assert!(inbox.finish_releases().is_err());

    let first = route.releasing(ExpertExport);
    std::thread::scope(|scope| -> anyhow::Result<()> {
        let worker = scope.spawn(move || inbox.wait_releases(Duration::from_secs(5)));
        first.send(())?;
        route.releasing(ExpertWriteback).send(())?;
        worker.join().expect("release waiter")?;
        Ok(())
    })
}

#[cfg(test)]
#[test]
fn writeback_rpc_uses_one_owner_and_rechecks_release_before_ack() -> anyhow::Result<()> {
    use super::test_fabric::{
        synthetic_writeback_landing, LoopbackSparkControlServer, MockControlFabric,
    };
    use crate::remote_arena::{mock::thp_lifecycle_test_guard, port_budget::Limits};
    let _guard = thp_lifecycle_test_guard();
    let fabric = MockControlFabric::new();
    let host = Arc::new(SparkRemoteArenaHost::new(
        0,
        42,
        fabric.responder_driver(0, true),
        None,
    ));
    let wake = OwnerWake::new()?;
    let digest = "ab".repeat(32);
    assert!(host.bind_migration_owner(&digest, wake.clone()).is_err());
    let bytes = REMOTE_ARENA_THP_BYTES;
    host.arm_expert_writeback(42, 0, bytes, synthetic_writeback_landing(bytes))
        .map_err(|(error, _)| error)?;
    let inbox = host.bind_migration_owner(&digest, wake.clone())?;
    assert!(host.bind_migration_owner(&digest, wake).is_err());
    let server = LoopbackSparkControlServer::spawn(Arc::clone(&host));
    let peer = SparkControlPeer {
        rank: 0,
        addr: server.addr,
        worker_session_id: 42,
    };
    let client = RemoteArenaClusterClient::new(fabric.initiator_driver());
    let attached = client.attach_expert_writeback(
        &[peer],
        bytes,
        EngineConfig::default(),
        &PortBudget::new(Limits::IDLE),
    )?;
    let request = Request {
        protocol_version: REMOTE_ARENA_CONTROL_VERSION,
        worker_session_id: 42,
        rank: 0,
        selection_digest: digest,
        mr_generation: attached.ranks()[0].mr_generation,
        operation: Operation::Ready,
    };
    let timeout = Duration::from_secs(5);
    let send = |req| -> anyhow::Result<TcpStream> {
        let mut stream = TcpStream::connect(peer.addr)?;
        configure_control_stream(&stream, timeout)?;
        stream.write_all(&REMOTE_ARENA_CONTROL_MAGIC)?;
        write_len_frame(
            &mut stream,
            &RemoteArenaControlRequest::ExpertMigration(req),
        )?;
        Ok(stream)
    };
    let refused = |mut stream, expected| -> anyhow::Result<()> {
        let response: RemoteArenaControlResponse = read_len_frame(&mut stream)?;
        assert!(
            matches!(response, RemoteArenaControlResponse::ExpertMigration {
            result: Err(reason), ..
        } if reason == expected),
            "{response:?}"
        );
        Ok(())
    };
    for stale in [
        Request {
            protocol_version: request.protocol_version - 1,
            ..request.clone()
        },
        Request {
            worker_session_id: 41,
            ..request.clone()
        },
        Request {
            rank: 1,
            ..request.clone()
        },
        Request {
            selection_digest: "cd".repeat(32),
            ..request.clone()
        },
        Request {
            mr_generation: request.mr_generation + 1,
            ..request.clone()
        },
    ] {
        refused(send(stale)?, Refusal::Mismatch)?;
    }
    assert!(inbox.try_next().is_none());
    let pending = send(request.clone())?;
    inbox.wake.wait(timeout)?;
    let job = inbox.try_next().expect("owner wake");
    // Even with the channel empty, the outstanding job excludes another.
    refused(send(request.clone())?, Refusal::Busy)?;
    assert!(inbox.try_next().is_none());
    let pin = host.pin_expert_writeback().expect("live writeback");
    let mut published = false;
    assert!(pin.publish_if_committed(|| published = true));
    assert!(published);
    attached.release("release during migration")?;
    assert_eq!(fabric.live_remote_mr_count(), 0);
    assert!(
        inbox.finish_releases().is_err(),
        "writeback without an export release"
    );
    assert!(!pin.publish_if_committed(|| panic!("published after Release")));
    job.respond(|actual| {
        assert_eq!(*actual, request);
        Ok(Receipt::Ready)
    });
    refused(pending, Refusal::Unavailable)?;
    refused(send(request)?, Refusal::Unavailable)?;
    // SAFETY: the responder retired this mapping and CUDA never used it.
    unsafe { pin.unpin() };
    Ok(())
}
