//! Physical peer-exchange backings, shared with the native allocation path.
use anyhow::{ensure, Context, Result};

/// The private peer-wait diagnostic (`CUTEAFD_DIAG_PEER_WAIT=1`): per-issue push/wait
/// progress records and both ranks' frontier dumps on a timed-out wait. The launcher
/// forwards every `CUTEAFD_DIAG_*` variable to the coordinator (`wip-cards --arm-env`).
pub const PEER_WAIT_DIAGNOSTIC: &str = "CUTEAFD_DIAG_PEER_WAIT";
pub const DROP_PEER_PUSH_FAULT: &str = "CUTEAFD_DIAG_FAULT_DROP_PEER_PUSH";

/// Whether the peer-wait diagnostic is on in this process.
pub fn peer_wait_diagnostics() -> bool {
    std::env::var(PEER_WAIT_DIAGNOSTIC).is_ok_and(|value| value == "1")
}

/// Whether a dev-feature build has armed the host-injected peer-push fault.
pub fn drop_peer_push_fault_armed() -> bool {
    drop_peer_push_fault_armed_with(|| std::env::var(DROP_PEER_PUSH_FAULT).ok())
}

fn drop_peer_push_fault_armed_with(read: impl FnOnce() -> Option<String>) -> bool {
    cfg!(feature = "dev-fault-hooks")
        && read().and_then(|value| value.parse::<u32>().ok()).is_some_and(|nth| nth > 0)
}

/// TP2 stays eager under host-side peer hooks. Graph replay would reuse baked
/// diagnostic issue ordinals and bypass fault injection on host pushes.
pub fn peer_graph_host_hooks() -> bool {
    peer_wait_diagnostics() || drop_peer_push_fault_armed()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PeerStorageLayout {
    pub receive_bytes: usize,
    pub control_bytes: usize,
    pub progress_bytes: usize,
}

impl PeerStorageLayout {
    pub fn new(slots: usize, receive_bytes: usize, diagnostics: bool) -> Result<Self> {
        ensure!(slots > 0 && receive_bytes > 0, "empty peer storage shape");
        let flags = slots.checked_add(1).context("peer control count overflow")?;
        Ok(Self {
            receive_bytes: receive_bytes.max(256),
            control_bytes: flags.checked_mul(16).context("peer control size overflow")?.max(256),
            progress_bytes: if diagnostics {
                flags.checked_mul(std::mem::size_of::<cuteafd_ffi::peer_exchange::PeerProgress>())
                    .context("peer progress size overflow")?.max(256)
            } else { 0 },
        })
    }
}

/// One rank of `PeerExchange::new_sized`, in allocation order. Receives can
/// differ in size. Control and optional diagnostic storage follow the slots.
/// The abort publisher, when present, owns a separate word.
pub fn peer_exchange_requests(sizes: &[usize], diagnostics: bool) -> Result<Vec<u64>> {
    ensure!(sizes.iter().all(|&bytes| bytes > 0 && bytes % 16 == 0), "peer slots require nonzero 16-byte rows");
    let storage = PeerStorageLayout::new(sizes.len(), sizes.iter().copied().max().unwrap_or(0), diagnostics)?;
    Ok(sizes.iter().map(|&bytes| bytes.max(256))
        .chain([storage.control_bytes, storage.progress_bytes]).filter(|&bytes| bytes > 0)
        .map(|bytes| bytes as u64).collect())
}

/// Shared packed-route ABI used by the actual pair allocation and its planner.
#[derive(Debug, Clone, Copy)]
pub struct PackedRoutes { pub section: usize, pub weights: usize, pub bytes: usize }
impl PackedRoutes {
    pub fn new(rows: usize, topk: usize) -> Self {
        let section = rows * topk * 4;
        let weights = section.next_multiple_of(16);
        Self { section, weights, bytes: (weights + section).next_multiple_of(16) }
    }
    pub fn with_input_bytes(rows: usize, topk: usize, input_row_bytes: usize) -> usize {
        Self::new(rows, topk).bytes + rows * input_row_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn peer_push_fault_respects_the_dev_feature_and_positive_count() {
        for value in [None, Some(""), Some("0"), Some("-1"), Some("invalid")] {
            assert!(!drop_peer_push_fault_armed_with(|| value.map(str::to_owned)));
        }
        let read = std::cell::Cell::new(false);
        assert_eq!(
            drop_peer_push_fault_armed_with(|| {
                read.set(true);
                Some("2".to_owned())
            }),
            cfg!(feature = "dev-fault-hooks")
        );
        assert_eq!(read.get(), cfg!(feature = "dev-fault-hooks"));
    }

    #[test]
    fn peer_requests_keep_unequal_slots_and_optional_progress() {
        let slots = [16, 512, 4096];
        assert_eq!(peer_exchange_requests(&slots, false).unwrap(), [256, 512, 4096, 256]);
        let progress = PeerStorageLayout::new(3, 4096, true).unwrap().progress_bytes as u64;
        assert_eq!(peer_exchange_requests(&slots, true).unwrap(), [256, 512, 4096, 256, progress]);
        assert!(peer_exchange_requests(&[], true).is_err());
        assert!(peer_exchange_requests(&[16, 0], false).is_err());
        assert!(peer_exchange_requests(&[17], false).is_err());
    }

    #[test]
    fn charges_flags_once_and_diagnostics_only_when_enabled() {
        let plain = PeerStorageLayout::new(8, 3, false).unwrap();
        assert_eq!((plain.receive_bytes, plain.control_bytes, plain.progress_bytes), (256, 256, 0));
        let diagnostic = PeerStorageLayout::new(32, 4096, true).unwrap();
        assert_eq!(diagnostic.control_bytes, 33 * 16);
        assert_eq!(diagnostic.progress_bytes, (33 * std::mem::size_of::<cuteafd_ffi::peer_exchange::PeerProgress>()).max(256));
        assert!(PeerStorageLayout::new(0, 1, false).is_err());
        assert!(PeerStorageLayout::new(1, 0, false).is_err());
        assert!(PeerStorageLayout::new(usize::MAX, 1, true).is_err());
    }
}
