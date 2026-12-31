//! Optional SparkNest push loading. The mount remains the authoritative fallback.
//!
//! A caller stages an entire group's load inside `push`, including its rank
//! completion barrier, and publishes only the returned value. On any error it
//! must drain outstanding copies and close all group sockets before returning;
//! `load_group` then invokes the existing mount loader once for the whole group.
//! Arena/ring integration is deliberately separate from this client boundary.

use crate::formats::fitq2::{RoutedPushSource, SparkPoolLayout};
use std::{io, path::Path, time::Duration};

use nest_push::{
    client::{Coordinator, Rank},
    proto::{Event, Forecast, RankSpec, SOCKET},
};

pub use nest_push::{client::{JoinArgs, Poll, Conn, Listener}, plan, proto, slot};
pub mod builder;
pub mod native;
pub mod setup;

/// One plan entry's destination shape: `run` bytes at each point of
/// `dims` (outermost first, `(count, dst_stride)`, unit and dense axes folded).
pub struct PushDestinationShape {
    pub dst_base: u64,
    pub dst_len: u64,
    pub packed_base: u64,
    pub run: u64,
    pub dims: Vec<(u64, u64)>,
}

/// Deterministic mount order. Host high-water admission and the shared loader
/// traverse the same rank-specific permutation of the selected layer slots.
pub fn rank_load_order(layers: usize, rank: usize) -> Vec<usize> {
    let mut order: Vec<_> = (0..layers).collect();
    let mut state = 0x6a09_e667_f3bc_c909u64.wrapping_add(rank as u64);
    for end in (1..order.len()).rev() {
        // SplitMix64 and rejection sampling make a reproducible Fisher-Yates
        // permutation without a process-global RNG or modulo bias.
        let bound = (end + 1) as u64;
        let threshold = bound.wrapping_neg() % bound;
        let slot = loop {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut value = state;
            value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            value ^= value >> 31;
            if value >= threshold { break (value % bound) as usize; }
        };
        order.swap(end, slot);
    }
    order
}

/// An existing non-SparkNest directory permits mount loading. Namespace errors
/// (including missing files or malformed identity) must propagate to the caller.
pub fn required_namespace(snapshot: &Path, namespace: io::Result<(std::path::PathBuf, String)>)
    -> io::Result<Option<(std::path::PathBuf, String)>> {
    match namespace {
        Ok(value) => Ok(Some(value)),
        Err(error) if error.kind() == io::ErrorKind::NotFound && error.raw_os_error().is_none()
            && snapshot.exists() => Ok(None),
        Err(error) => Err(error),
    }
}

/// What a Spark takes besides its arena while it loads FITQ 2.0 layers, and has given back when it serves.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Fitq2SparkLoad {
    /// Reused from layer to layer.
    pub scratch: u64,
    /// Held for every layer until all have landed.
    pub held: u64,
}

impl Fitq2SparkLoad {
    pub fn with(self, next: Self) -> Self {
        Self { scratch: self.scratch.max(next.scratch), held: self.held.saturating_add(next.held) }
    }

    pub fn bytes(self) -> u64 { self.scratch.saturating_add(self.held) }
}

type Fitq2SparkReceiver = fn(&Path, RoutedPushSource<'_>) -> anyhow::Result<Fitq2SparkLoad>;
static FITQ2_SPARK_RECEIVER: std::sync::OnceLock<Fitq2SparkReceiver> = std::sync::OnceLock::new();

/// The receiver lives in a crate that depends on this one. The daemon installs its price at startup.
pub fn register_fitq2_spark_receiver(price: Fitq2SparkReceiver) {
    FITQ2_SPARK_RECEIVER.get_or_init(|| price);
}

/// The push receiver's memory for `layers` of a snapshot in SparkNest, else the mounted reader's.
pub fn fitq2_spark_load(snapshot: &Path, layers: &[&crate::formats::fitq2::RoutedLayerStaging])
    -> anyhow::Result<Fitq2SparkLoad> {
    if layers.is_empty() { return Ok(Fitq2SparkLoad::default()); }
    if required_namespace(snapshot, namespace(snapshot))?.is_none() {
        let scratch = crate::formats::fitq2::resident_accounting(&[], &[], layers)?.peak_transient_staging_bytes;
        return Ok(Fitq2SparkLoad { scratch, held: 0 });
    }
    price_receiver(snapshot, RoutedPushSource::new(layers))
}

/// Check the complete rank footprint before admitting a capped push. The
/// receiver needs the whole rank to deduplicate shared rotation records.
pub fn fitq2_pool_push_load(pool: &SparkPoolLayout) -> anyhow::Result<Option<Fitq2SparkLoad>> {
    let snapshot = pool.snapshot();
    if required_namespace(snapshot, namespace(snapshot))?.is_none() {
        return Ok(None);
    }
    price_receiver(snapshot, RoutedPushSource::pool(pool)).map(Some)
}

fn price_receiver(snapshot: &Path, source: RoutedPushSource<'_>) -> anyhow::Result<Fitq2SparkLoad> {
    use anyhow::Context;
    FITQ2_SPARK_RECEIVER.get().context("a plan of FITQ push loading to Sparks requires the daemon's receiver")?(snapshot, source)
}

/// [`fitq2_spark_load`] in bytes of the last `n` of `layers`, by `n`, from one price per layer. A layer that can't be
/// loaded rules out every `n` that has it, and no other.
pub fn fitq2_spark_load_suffixes(snapshot: &Path, layers: &[&crate::formats::fitq2::RoutedLayerStaging])
    -> Vec<Result<u64, String>> {
    let mut sum = Ok(Fitq2SparkLoad::default());
    let mut loads = vec![Ok(0)];
    for layer in layers.iter().rev() {
        sum = sum.and_then(|sum: Fitq2SparkLoad| match fitq2_spark_load(snapshot, &[*layer]) {
            Ok(load) => Ok(sum.with(load)),
            Err(error) => Err(format!("{}: {error:#}", layer.layer_prefix)),
        });
        loads.push(sum.clone().map(Fitq2SparkLoad::bytes));
    }
    loads
}

/// Concurrent H2D streams per push destination; admission shares this count.
pub const COPY_STREAMS: usize = 4;

/// Peak post-Done native expert validation scratch. Layers execute serially;
/// gate/up input checks coexist, while widening and row expansion reuse storage.
pub fn fp8_host_scratch(widen: impl IntoIterator<Item = usize>,
    scalars: impl IntoIterator<Item = usize>, inputs: Option<[usize; 2]>,
    expand: impl IntoIterator<Item = (usize, usize)>)
    -> Result<usize, crate::placement::planner::Refusal> {
    use crate::placement::planner::Refusal;
    let overflow = || Refusal::Overflow("native push validation scratch");
    let widening = widen.into_iter().try_fold(0, |peak: usize, bytes| {
        let bytes = bytes.min(1024 * 1024);
        Ok(peak.max(bytes.checked_add(bytes / 2).ok_or_else(overflow)?))
    })?;
    let scalar = scalars.into_iter().max().unwrap_or(0);
    let inputs = match inputs {
        Some([gate, up]) => gate.checked_add(up).ok_or_else(overflow)?,
        None => 0,
    };
    let expanding = expand.into_iter().try_fold(0, |peak: usize, (width, pitch)| {
        if pitch == 0 { return Err(Refusal::InvalidFact("zero native push scale pitch".into())); }
        let bytes = (1024 * 1024 / pitch).max(1)
            .checked_mul(width.checked_add(pitch).ok_or_else(overflow)?).ok_or_else(overflow)?;
        Ok(peak.max(bytes))
    })?;
    Ok(widening.max(scalar).max(inputs).max(expanding))
}

// Applied by nest-push as SO_RCVTIMEO/SO_SNDTIMEO for each blocking I/O,
// not a wall-clock load limit: every received progress event renews the wait.
pub const PUSH_IDLE_TIMEOUT: Duration = Duration::from_secs(30);
/// A joined rank's wait for its group's first event: the hub runs nothing (and
/// sends no Progress) until every rank has joined, and a peer rank may first
/// allocate a large arena. The idle deadline applies once the group runs.
pub const PUSH_START_TIMEOUT: Duration = Duration::from_secs(1200);
const HOSTS_XATTR: &str = "user.sparknest.hosts";

/// A SparkNest file a push source can stream: the hosts attribute is present.
/// Since SparkNest 0.6.5 (ADR-069) an archive-only file (empty hosts) is
/// pushable too: the hub streams it from the archive. Missing/unsupported
/// attributes, access errors and oversized values mean the mount path.
/// Follows HF snapshot symlinks like the tensor reader.
pub fn is_push_shard(shard: &Path) -> bool {
    let mut value = [0u8; 65536];
    rustix::fs::getxattr(shard, HOSTS_XATTR, &mut value[..]).is_ok()
}

/// Discover the namespace root and this host from ADR-064, never from a
/// container hostname or a coordinator-side address-to-host guess.
pub fn namespace(path: &Path) -> io::Result<(std::path::PathBuf, String)> {
    namespace_with(path, |root, bytes| {
        rustix::fs::getxattr(root, "user.sparknest.cluster", bytes).map_err(Into::into)
    })
}

fn namespace_with(path: &Path, mut read: impl FnMut(&Path, &mut [u8]) -> io::Result<usize>)
    -> io::Result<(std::path::PathBuf, String)> {
    let path = path.canonicalize()?;
    let mut bytes = vec![0; 65536];
    for root in path.ancestors() {
        let size = match read(root, &mut bytes) {
            Ok(size) => size,
            Err(error) if matches!(error.raw_os_error(), Some(code) if
                code == rustix::io::Errno::NODATA.raw_os_error()
                    || code == rustix::io::Errno::NOTSUP.raw_os_error()) => continue,
            Err(error) => return Err(error),
        };
        let value: serde_json::Value = serde_json::from_slice(&bytes[..size])?;
        let host = value["me"].as_str().filter(|host| !host.is_empty())
            .ok_or_else(|| io::Error::other("SparkNest cluster has no local host"))?;
        return Ok((root.into(), host.into()));
    }
    Err(io::Error::new(io::ErrorKind::NotFound, "not a SparkNest namespace"))
}

#[derive(Debug)]
pub enum LoadRoute {
    Push,
    Mount { reason: MountReason },
}

#[derive(Debug)]
pub enum MountReason {
    NoPushShard,
    PushFailed(io::Error),
}

#[derive(Debug)]
pub struct GroupLoad<T> {
    pub value: T,
    pub route: LoadRoute,
}

/// One transaction, never a mix of pushed ranks and pulled ranks. In particular,
/// a failure after partial delivery restarts the *entire* mount loader, not just
/// the missing entries. The mount loader's own error is preserved unchanged.
pub fn load_group<T, E>(
    shards: &[impl AsRef<Path>],
    push: impl FnOnce(&PushClient) -> io::Result<T>,
    mount: impl FnOnce() -> Result<T, E>,
) -> Result<GroupLoad<T>, E> {
    load_group_with_client(shards, &PushClient::default(), push, mount)
}

fn load_group_with_client<T, E>(
    shards: &[impl AsRef<Path>],
    client: &PushClient,
    push: impl FnOnce(&PushClient) -> io::Result<T>,
    mount: impl FnOnce() -> Result<T, E>,
) -> Result<GroupLoad<T>, E> {
    let reason = if shards.is_empty() || !shards.iter().all(|p| is_push_shard(p.as_ref())) {
        MountReason::NoPushShard
    } else {
        match push(client) {
            Ok(value) => {
                return Ok(GroupLoad {
                    value,
                    route: LoadRoute::Push,
                })
            }
            Err(error) => MountReason::PushFailed(error),
        }
    };
    tracing::debug!(?reason, "loading complete weight group through mount");
    mount().map(|value| GroupLoad {
        value,
        route: LoadRoute::Mount { reason },
    })
}

/// Linux reserves one pathname byte for NUL; abstract addresses use that byte
/// for the leading NUL represented by `@` in the configured endpoint.
#[derive(Debug, thiserror::Error)]
#[error("{setting}: socket {kind} is {bytes} bytes > {limit} bytes")]
pub struct SocketEndpointError {
    pub setting: &'static str,
    pub kind: &'static str,
    pub bytes: usize,
    pub limit: usize,
}

fn validate_endpoint(socket: &str, setting: &'static str) -> io::Result<()> {
    let (kind, bytes) = match socket.strip_prefix('@') {
        Some(name) => ("abstract name", name.len()),
        None => ("path", socket.len()),
    };
    if bytes > 107 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput,
            SocketEndpointError { setting, kind, bytes, limit: 107 }));
    }
    Ok(())
}

/// Validate before binding an isolated fake-source endpoint, without creating
/// directories, removing socket paths, or silently renaming the endpoint.
pub fn validate_socket_endpoint(socket: &str) -> io::Result<()> {
    validate_endpoint(socket, "push socket")
}

/// Uses the shared protocol implementation, including deadlines from the first
/// Create/Join send. No optional accelerator may hang normal model loading.
pub struct PushClient {
    socket: String,
    timeout: Duration,
    setting: &'static str,
}

impl Default for PushClient {
    fn default() -> Self {
        Self::configured(std::env::var("CUTEAFD_PUSH_SOCKET").ok())
    }
}

impl PushClient {
    fn configured(socket: Option<String>) -> Self {
        Self { socket: socket.filter(|name| !name.is_empty()).unwrap_or_else(|| SOCKET.into()),
            timeout: PUSH_IDLE_TIMEOUT, setting: "CUTEAFD_PUSH_SOCKET" }
    }

    /// Explicit endpoint for embedding and isolated startup protocol fixtures.
    pub fn at(socket: String, timeout: Duration) -> io::Result<Self> {
        if socket.is_empty() || timeout.is_zero() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid push endpoint or timeout"));
        }
        validate_socket_endpoint(&socket)?;
        Ok(Self { socket, timeout, setting: "push socket" })
    }

    /// Whether the configured SparkNest push endpoint is present on this host
    /// (abstract `@...` endpoints are treated as available; filesystem paths must exist).
    pub fn socket_available(&self) -> bool {
        self.socket.starts_with('@') || Path::new(&self.socket).exists()
    }

    /// Open the hub group(s) for `plan` and upload it. A plan whose `Create`
    /// request would pass the push message limit is split by rank into
    /// several hub groups (see [`setup`]); each rank joins its own part. A
    /// part whose manifest alone passes the limit sends it in `Files`.
    pub fn create(&self, ranks: Vec<RankSpec>, plan: &plan::Plan) -> io::Result<PushGroup> {
        self.create_plan(ranks, std::borrow::Cow::Borrowed(plan))
    }

    /// Consume a completed producer plan so a whole-group upload keeps its original storage.
    pub fn create_owned(&self, ranks: Vec<RankSpec>, plan: plan::Plan) -> io::Result<PushGroup> {
        self.create_plan(ranks, std::borrow::Cow::Owned(plan))
    }

    fn create_plan(&self, ranks: Vec<RankSpec>, plan: std::borrow::Cow<'_, plan::Plan>) -> io::Result<PushGroup> {
        validate_endpoint(&self.socket, self.setting)?;
        let files = plan.files.len();
        let parts = setup::split_plan(ranks, plan, proto::MAX_MSG)?;
        let mut opened = Vec::with_capacity(parts.len());
        for setup::Part { ranks, specs, plan } in parts {
            let coordinator = self.open(specs, plan.files)?;
            // nest-push batches internally. Report the part's item count, never
            // infer a failed frame size or replace the socket error (including errno).
            let upload_failure = |operation: &str, items: usize, error: &io::Error| {
                tracing::warn!(operation, group = coordinator.group, ranks = ?ranks, items,
                    message_limit_bytes = proto::MAX_MSG, errno = error.raw_os_error(), %error,
                    "SparkNest push plan upload failed");
            };
            let patterns = plan.patterns.len();
            if patterns > 0 {
                coordinator.patterns(plan.patterns).inspect_err(|e| upload_failure("Patterns", patterns, e))?;
            }
            let entries = plan.entries.len();
            if entries > 0 {
                coordinator.entries(plan.entries).inspect_err(|e| upload_failure("Entries", entries, e))?;
            }
            opened.push(Part { coordinator, ranks });
        }
        if opened.len() > 1 {
            tracing::info!(groups = opened.len(), files,
                "push setup split by rank to fit the SparkNest push message limit");
        }
        Ok(PushGroup { parts: opened, waiting: 0 })
    }

    /// One hub group. EMSGSIZE names the request size it refused.
    fn open(&self, specs: Vec<RankSpec>, files: Vec<String>) -> io::Result<Coordinator> {
        let (bytes, count) = (setup::create_bytes(&specs, &files), files.len());
        let ranks = specs.len();
        Coordinator::create(&self.socket, specs, files, Some(self.timeout)).map_err(|error| {
            // This call includes connecting, receiving Created and any Files batches.
            tracing::warn!(operation = "Create", ranks, files = count, unsplit_create_bytes = bytes,
                batched_files = bytes > proto::MAX_MSG, message_limit_bytes = proto::MAX_MSG,
                errno = error.raw_os_error(), %error, "SparkNest push group setup failed");
            if error.raw_os_error() != Some(rustix::io::Errno::MSGSIZE.raw_os_error()) { return error; }
            io::Error::new(error.kind(), format!("SparkNest push socket refused the {bytes}-byte Create \
                request ({count} files; push message limit {} bytes) with EMSGSIZE: {error}", proto::MAX_MSG))
        })
    }

    pub fn join(&self, args: JoinArgs) -> io::Result<PushRank> {
        validate_endpoint(&self.socket, self.setting)?;
        Rank::join(&self.socket, args, Some(self.timeout)).map(|rank| PushRank { rank })
    }
}

/// What one rank joins: its hub group, and its rank within that group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Credentials {
    pub group: u64,
    pub token: u64,
    pub rank: u32,
}

/// One push transaction. It is one hub group unless its setup had to be split
/// (see [`setup`]); then it commits only when every part is Done, and dropping
/// it closes, and so cancels, every part.
pub struct PushGroup {
    parts: Vec<Part>,
    /// The first part not yet Done (one consumer: `next` takes `&mut self`).
    waiting: usize,
}

struct Part {
    coordinator: Coordinator,
    /// Group-wide rank of each of the part's ranks.
    ranks: Vec<u32>,
}

impl PushGroup {
    /// The first hub group's id, for logs and the push outcome.
    pub fn id(&self) -> u64 {
        self.parts.first().map_or(0, |part| part.coordinator.group)
    }

    /// The hub groups this transaction opened.
    pub fn groups(&self) -> usize {
        self.parts.len()
    }

    /// What group-wide `rank` joins; `None` if no part holds it.
    pub fn credentials(&self, rank: usize) -> Option<Credentials> {
        self.parts.iter().find_map(|part| {
            let local = part.ranks.iter().position(|&member| member as usize == rank)?;
            Some(Credentials { group: part.coordinator.group, token: part.coordinator.token,
                rank: u32::try_from(local).ok()? })
        })
    }

    /// Start every part; the forecast covers all of them, by group-wide rank.
    pub fn start(&self) -> io::Result<Forecast> {
        let mut forecast = Forecast::default();
        for part in &self.parts {
            let planned = part.coordinator.start()?;
            forecast.streams.extend(planned.streams);
            forecast.millis = forecast.millis.max(planned.millis);
            for (&rank, bytes) in part.ranks.iter().zip(planned.rank_bytes) {
                let rank = rank as usize;
                if forecast.rank_bytes.len() <= rank { forecast.rank_bytes.resize(rank + 1, 0); }
                forecast.rank_bytes[rank] = bytes;
            }
        }
        Ok(forecast)
    }

    /// Progress from any part, then Done once every part is Done. Parts are
    /// read in order; a later part's events wait in its socket meanwhile.
    pub fn next(&mut self) -> io::Result<Event> {
        loop {
            let waiting = self.waiting;
            let last = self.parts.len().saturating_sub(1);
            let part = self.parts.get(waiting.min(last))
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "push group has no hub group"))?;
            match checked_event(part.coordinator.next()?)? {
                event @ Event::Progress { .. } => return Ok(event),
                Event::Done if waiting < last => self.waiting = waiting + 1,
                Event::Done => return Ok(Event::Done),
                other => return Err(unexpected(other)),
            }
        }
    }
}

pub struct PushRank {
    rank: Rank,
}

impl PushRank {
    /// Borrow the landing-event socket for a shared blocking completion wake.
    pub fn fd(&self) -> std::os::fd::BorrowedFd<'_> { self.rank.fd() }

    pub fn try_next(&self) -> io::Result<Poll> {
        match self.rank.try_next()? {
            Poll::Ready(event) => {
                let event = checked_event(Some(event))?;
                match event {
                    event @ (Event::Filled { .. } | Event::Progress { .. } | Event::Done) => Ok(Poll::Ready(event)),
                    other => Err(unexpected(other)),
                }
            }
            other => Ok(other),
        }
    }
    pub fn next(&self) -> io::Result<Event> {
        match checked_event(self.rank.next()?)? {
            event @ (Event::Filled { .. } | Event::Progress { .. } | Event::Done) => Ok(event),
            other => Err(unexpected(other)),
        }
    }

    /// The group's first event, waited for up to `start` (every rank joining,
    /// then planning); afterwards `next` keeps the idle deadline `idle`.
    pub fn first(&self, start: Duration, idle: Duration) -> io::Result<Event> {
        self.rank.set_timeout(Some(start))?;
        let event = self.next();
        self.rank.set_timeout(Some(idle))?;
        event
    }

    /// Only after the slot's copy event completes (ring consumer owns this).
    pub fn release(&self, slot: u32) -> io::Result<()> {
        self.rank.release(slot)
    }
}

// Preserve the original Display for the control protocol. Worker logs need the
// event kind without exposing the peer's free-form reason.
#[derive(Debug, thiserror::Error)]
#[error("{reason}")]
struct PeerRejection {
    event: &'static str,
    reason: String,
}

pub fn peer_rejection_event(error: &io::Error) -> Option<&'static str> {
    error.get_ref()?.downcast_ref::<PeerRejection>().map(|cause| cause.event)
}

fn checked_event(event: Option<Event>) -> io::Result<Event> {
    match event {
        Some(Event::Failed { reason, .. }) => Err(io::Error::other(PeerRejection {
            event: "SparkNest push failed",
            reason,
        })),
        Some(Event::Refused(reason)) => Err(io::Error::other(PeerRejection {
            event: "SparkNest push refused",
            reason,
        })),
        Some(event) => Ok(event),
        None => Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "push socket closed before Done",
        )),
    }
}

fn unexpected(event: Event) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("unexpected push event: {event:?}"),
    )
}

#[cfg(test)]
mod tests;
