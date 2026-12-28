//! Deterministic in-memory mock backend & registrar + comprehensive pure-CPU unit tests
//! for RemoteArena M2a (RFC #425 R2 §§ 1–3, G1, B2–B4, I1, I2, I4, I7).

use crate::remote_arena::engine::RemoteArenaBackend;
use crate::remote_arena::error::{BackendPostError, RemoteArenaError};
use crate::remote_arena::lifecycle::{ArenaRegistrar, RegisteredMr};
use crate::remote_arena::window::parse_drain_marker_wr_id;
use cuteafd_ffi::remote_arena::{
    CuteafdRemoteArenaOp, CuteafdRemoteArenaWc, RemoteArenaAccess, RemoteArenaOpcode,
    CUTEAFD_REMOTE_ARENA_OP_READ, CUTEAFD_REMOTE_ARENA_OP_WRITE, CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
    CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
};
use std::collections::{BTreeMap, VecDeque};
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

/// Programmable fault injected into [`MockRemoteArenaBackend`].
#[derive(Debug, Clone)]
pub enum MockFault {
    /// Fail the next `post` on `qp_idx` after accepting exactly `posted` prefix WRs into the SQ.
    PartialPost { qp_idx: usize, posted: u32 },
    /// On `qp_idx`, deliver an error CQE (`status`, garbage `opcode`) on the `fail_index`-th
    /// WR in the next posted chain (even if unsignaled!) and `WR_FLUSH_ERR` on all trailing WRs.
    MidChainError {
        qp_idx: usize,
        fail_index: usize,
        status: u32,
        garbage_opcode: u32,
    },
    /// Coalesce completions on `qp_idx`: emit only the tail CQE for a multi-WR READ chain
    /// (proving in-order RC retirement of all WRs `<= s`).
    CoalesceReadChain { qp_idx: usize },
    /// Inject an extra bogus CQE directly into the CQ.
    InjectCqe(CuteafdRemoteArenaWc),
    /// Hold back `drain_qp` marker flushes on `qp_idx` to test bounded drain timeout.
    DropMarkerFlush { qp_idx: usize },
    /// Fail `drain_qp(qp_idx)` to test unproven-quiescence hold retention.
    FailDrainQp { qp_idx: usize },
    /// Fail `destroy_set()` to test unproven-quiescence hold retention.
    FailDestroySet,
}

#[derive(Debug, Clone)]
struct MockSqEntry {
    wr_id: u64,
    opcode: RemoteArenaOpcode,
    signaled: bool,
    local_region: u32,
    local_offset: usize,
    remote_offset: usize,
    bytes: usize,
}

#[derive(Debug)]
struct MockQp {
    qp_num: u32,
    errored: bool,
    sq: VecDeque<MockSqEntry>,
    drop_marker_flush: bool,
    fail_drain_qp: bool,
}

#[derive(Debug, Clone)]
struct MockLocalRegion {
    bytes: Vec<u8>,
    /// True for RO=1 read-source-only MRs (restricted to RDMA_WRITE source reads per RFC §1).
    relaxed_read_source: bool,
}

/// Shared in-memory local device region store for multi-rank CPU tests (models multiple Spark
/// rank QP sets sharing one coordinator HCA protection domain over GPU VRAM).
#[derive(Clone, Default)]
pub struct MockLocalMemory {
    regions: Arc<Mutex<BTreeMap<u32, MockLocalRegion>>>,
    /// Optional aliasing map: maps an RO=1 region ID to its backing RO=0 region ID so writes from
    /// an RO=1 alias read the exact same simulated GPU VRAM bytes as the RO=0 landing region!
    aliases: Arc<Mutex<BTreeMap<u32, (u32, bool)>>>,
}

impl MockLocalMemory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_region(&self, region_id: u32, bytes: usize) {
        self.regions.lock().unwrap().insert(
            region_id,
            MockLocalRegion {
                bytes: vec![0u8; bytes],
                relaxed_read_source: false,
            },
        );
    }

    /// Registers an RO=1 read-source alias over an existing `backing_region_id`.
    pub fn insert_ro1_alias(&self, alias_region_id: u32, backing_region_id: u32) {
        self.aliases
            .lock()
            .unwrap()
            .insert(alias_region_id, (backing_region_id, true));
    }

    pub fn write(&self, region_id: u32, offset: usize, data: &[u8]) {
        let mut map = self.regions.lock().unwrap();
        let region = map.get_mut(&region_id).expect("mock shared local region");
        region.bytes[offset..offset + data.len()].copy_from_slice(data);
    }

    pub fn read(&self, region_id: u32, offset: usize, len: usize) -> Vec<u8> {
        let map = self.regions.lock().unwrap();
        let region = map.get(&region_id).expect("mock shared local region");
        region.bytes[offset..offset + len].to_vec()
    }

    fn resolve_access(&self, region_id: u32) -> Option<(u32, bool)> {
        if let Some(&(backing, ro1)) = self.aliases.lock().unwrap().get(&region_id) {
            return Some((backing, ro1));
        }
        self.regions
            .lock()
            .unwrap()
            .get(&region_id)
            .map(|r| (region_id, r.relaxed_read_source))
    }
}

/// Pure-CPU in-memory one-sided RDMA mock backend that copies real bytes between local
/// host regions and a remote arena buffer while deterministically modeling SQ ordering,
/// partial posts, coalesced completions, unsignaled WRITE chains, mid-chain errors,
/// garbage error opcodes, and `ib_drain_sq` marker flushes.
pub struct MockRemoteArenaBackend {
    qps: Vec<MockQp>,
    window_per_qp: usize,
    max_msg_sz: u32,
    local_regions: BTreeMap<u32, Vec<u8>>,
    shared_local: Option<MockLocalMemory>,
    remote_arena: Vec<u8>,
    remote_rkey: u32,
    cq: VecDeque<CuteafdRemoteArenaWc>,
    faults: VecDeque<MockFault>,
    pub trace: Arc<Mutex<Vec<String>>>,
    pub auto_execute_on_post: bool,
    pub destroyed: bool,
    fail_destroy_set: bool,
    pub posted_local_regions: Vec<(RemoteArenaOpcode, u32)>,
    rdma_port: Option<(String, u32)>,
}

impl MockRemoteArenaBackend {
    pub fn new(
        num_qps: usize,
        window_per_qp: usize,
        local_bytes: usize,
        remote_bytes: usize,
    ) -> Self {
        let mut local_regions = BTreeMap::new();
        local_regions.insert(0, vec![0u8; local_bytes]);
        let qps = (0..num_qps)
            .map(|i| MockQp {
                qp_num: 1000 + i as u32,
                errored: false,
                sq: VecDeque::new(),
                drop_marker_flush: false,
                fail_drain_qp: false,
            })
            .collect();
        Self {
            qps,
            window_per_qp,
            max_msg_sz: 64 * 1024 * 1024,
            local_regions,
            shared_local: None,
            remote_arena: vec![0u8; remote_bytes],
            remote_rkey: 0x55aa_0001,
            cq: VecDeque::new(),
            faults: VecDeque::new(),
            trace: Arc::new(Mutex::new(Vec::new())),
            auto_execute_on_post: true,
            destroyed: false,
            fail_destroy_set: false,
            posted_local_regions: Vec::new(),
            rdma_port: None,
        }
    }

    /// Creates a mock backend backed by a shared [`MockLocalMemory`] across multiple Spark ranks.
    pub fn with_shared_local(
        num_qps: usize,
        window_per_qp: usize,
        shared_local: MockLocalMemory,
        remote_bytes: usize,
        remote_rkey: u32,
    ) -> Self {
        let qps = (0..num_qps)
            .map(|i| MockQp {
                qp_num: 1000 + i as u32,
                errored: false,
                sq: VecDeque::new(),
                drop_marker_flush: false,
                fail_drain_qp: false,
            })
            .collect();
        Self {
            qps,
            window_per_qp,
            max_msg_sz: 64 * 1024 * 1024,
            local_regions: BTreeMap::new(),
            shared_local: Some(shared_local),
            remote_arena: vec![0u8; remote_bytes],
            remote_rkey,
            cq: VecDeque::new(),
            faults: VecDeque::new(),
            trace: Arc::new(Mutex::new(Vec::new())),
            auto_execute_on_post: true,
            destroyed: false,
            fail_destroy_set: false,
            posted_local_regions: Vec::new(),
            rdma_port: None,
        }
    }

    pub fn set_rdma_port(&mut self, device: impl Into<String>, port: u32) {
        self.rdma_port = Some((device.into(), port));
    }

    pub fn remote_rkey(&self) -> u32 {
        self.remote_rkey
    }

    pub fn local_region_mut(&mut self, region: u32) -> &mut [u8] {
        self.local_regions.get_mut(&region).expect("mock local region")
    }

    pub fn local_region(&self, region: u32) -> &[u8] {
        self.local_regions.get(&region).expect("mock local region")
    }

    pub fn remote_arena_mut(&mut self) -> &mut [u8] {
        &mut self.remote_arena
    }

    pub fn remote_arena(&self) -> &[u8] {
        &self.remote_arena
    }

    pub fn push_fault(&mut self, fault: MockFault) {
        match fault {
            MockFault::InjectCqe(wc) => self.cq.push_back(wc),
            MockFault::DropMarkerFlush { qp_idx } => {
                if let Some(qp) = self.qps.get_mut(qp_idx) {
                    qp.drop_marker_flush = true;
                }
            }
            MockFault::FailDrainQp { qp_idx } => {
                if let Some(qp) = self.qps.get_mut(qp_idx) {
                    qp.fail_drain_qp = true;
                }
            }
            MockFault::FailDestroySet => {
                self.fail_destroy_set = true;
            }
            other => self.faults.push_back(other),
        }
    }

    pub fn cq_len(&self) -> usize {
        self.cq.len()
    }

    /// Manually completes all queued SQ WRs on `qp_idx` (when `auto_execute_on_post == false`).
    pub fn complete_qp(&mut self, qp_idx: usize, coalesce: bool) {
        let mut drained = Vec::new();
        while let Some(entry) = self.qps[qp_idx].sq.pop_front() {
            self.execute_copy(&entry);
            drained.push(entry);
        }
        let qp_num = self.qps[qp_idx].qp_num;
        if coalesce {
            if let Some(last) = drained.iter().rev().find(|e| e.signaled) {
                self.cq.push_back(CuteafdRemoteArenaWc {
                    wr_id: last.wr_id,
                    status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
                    opcode: match last.opcode {
                        RemoteArenaOpcode::Read => CUTEAFD_REMOTE_ARENA_OP_READ,
                        RemoteArenaOpcode::Write => CUTEAFD_REMOTE_ARENA_OP_WRITE,
                    },
                    qp_num,
                    vendor_err: 0,
                });
            }
        } else {
            for entry in drained {
                if entry.signaled {
                    self.cq.push_back(CuteafdRemoteArenaWc {
                        wr_id: entry.wr_id,
                        status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
                        opcode: match entry.opcode {
                            RemoteArenaOpcode::Read => CUTEAFD_REMOTE_ARENA_OP_READ,
                            RemoteArenaOpcode::Write => CUTEAFD_REMOTE_ARENA_OP_WRITE,
                        },
                        qp_num,
                        vendor_err: 0,
                    });
                }
            }
        }
    }

    fn execute_copy(&mut self, entry: &MockSqEntry) {
        if let Some(shared) = &self.shared_local {
            let (backing_id, _ro1) = shared
                .resolve_access(entry.local_region)
                .expect("valid shared mock local region");
            let mut regions = shared.regions.lock().unwrap();
            let local = &mut regions.get_mut(&backing_id).expect("backing local region").bytes;
            match entry.opcode {
                RemoteArenaOpcode::Write => {
                    self.remote_arena[entry.remote_offset..entry.remote_offset + entry.bytes]
                        .copy_from_slice(&local[entry.local_offset..entry.local_offset + entry.bytes]);
                }
                RemoteArenaOpcode::Read => {
                    local[entry.local_offset..entry.local_offset + entry.bytes].copy_from_slice(
                        &self.remote_arena[entry.remote_offset..entry.remote_offset + entry.bytes],
                    );
                }
            }
            return;
        }
        let local = self
            .local_regions
            .get_mut(&entry.local_region)
            .expect("valid mock local region");
        match entry.opcode {
            RemoteArenaOpcode::Write => {
                self.remote_arena[entry.remote_offset..entry.remote_offset + entry.bytes]
                    .copy_from_slice(&local[entry.local_offset..entry.local_offset + entry.bytes]);
            }
            RemoteArenaOpcode::Read => {
                local[entry.local_offset..entry.local_offset + entry.bytes].copy_from_slice(
                    &self.remote_arena[entry.remote_offset..entry.remote_offset + entry.bytes],
                );
            }
        }
    }

    fn take_fault(&mut self, pred: impl Fn(&MockFault) -> bool) -> Option<MockFault> {
        let idx = self.faults.iter().position(pred)?;
        self.faults.remove(idx)
    }
}

impl RemoteArenaBackend for MockRemoteArenaBackend {
    fn num_qps(&self) -> usize {
        self.qps.len()
    }

    fn qp_nums(&self) -> Vec<u32> {
        self.qps.iter().map(|q| q.qp_num).collect()
    }

    fn window_per_qp(&self) -> usize {
        self.window_per_qp
    }

    fn max_msg_sz(&self) -> u32 {
        self.max_msg_sz
    }

    fn rdma_port(&self) -> Option<(&str, u32)> {
        self.rdma_port
            .as_ref()
            .map(|(device, port)| (device.as_str(), *port))
    }

    fn post(
        &mut self,
        qp_idx: usize,
        opcode: RemoteArenaOpcode,
        ops: &[CuteafdRemoteArenaOp],
    ) -> Result<u32, BackendPostError> {
        let requested = ops.len() as u32;
        if self.destroyed || self.qps[qp_idx].errored {
            return Err(BackendPostError {
                posted: 0,
                requested,
                detail: "mock QP destroyed or in ERR state".into(),
            });
        }
        if let Some(shared) = &self.shared_local {
            for op in ops {
                let Some((_, ro1)) = shared.resolve_access(op.local_region) else {
                    return Err(BackendPostError {
                        posted: 0,
                        requested,
                        detail: format!("unknown shared local region {}", op.local_region),
                    });
                };
                // RFC §1 / remote_arena.cc:385: RO=1 read-source regions are restricted to WRITE only.
                if ro1 && opcode == RemoteArenaOpcode::Read {
                    return Err(BackendPostError {
                        posted: 0,
                        requested,
                        detail: format!(
                            "RO=1 region {} cannot be used as RDMA_READ landing",
                            op.local_region
                        ),
                    });
                }
            }
        }

        // Check partial post fault first.
        if let Some(MockFault::PartialPost { posted, .. }) =
            self.take_fault(|f| matches!(f, MockFault::PartialPost { qp_idx: q, .. } if *q == qp_idx))
        {
            let prefix = (posted as usize).min(ops.len());
            for (i, op) in ops[..prefix].iter().enumerate() {
                if self.shared_local.is_some() {
                    self.posted_local_regions.push((opcode, op.local_region));
                }
                // RFC B3: in a WRITE chain, only original index ops.len()-1 was signaled,
                // so a partial prefix 0..prefix has ZERO signaled WRs!
                let signaled =
                    opcode == RemoteArenaOpcode::Read || (i + 1 == ops.len());
                self.qps[qp_idx].sq.push_back(MockSqEntry {
                    wr_id: op.wr_id,
                    opcode,
                    signaled,
                    local_region: op.local_region,
                    local_offset: op.local_offset as usize,
                    remote_offset: op.remote_offset as usize,
                    bytes: op.bytes as usize,
                });
            }
            self.trace
                .lock()
                .unwrap()
                .push(format!("partial_post(qp={qp_idx},posted={prefix}/{requested})"));
            return Err(BackendPostError {
                posted: prefix as u32,
                requested,
                detail: "injected bad_wr partial post".into(),
            });
        }

        // Check mid-chain error fault.
        let mid_err = self.take_fault(
            |f| matches!(f, MockFault::MidChainError { qp_idx: q, .. } if *q == qp_idx),
        );
        let coalesce = self
            .take_fault(
                |f| matches!(f, MockFault::CoalesceReadChain { qp_idx: q } if *q == qp_idx),
            )
            .is_some();

        for (i, op) in ops.iter().enumerate() {
            if self.shared_local.is_some() {
                self.posted_local_regions.push((opcode, op.local_region));
            }
            let signaled = opcode == RemoteArenaOpcode::Read || (i + 1 == ops.len());
            self.qps[qp_idx].sq.push_back(MockSqEntry {
                wr_id: op.wr_id,
                opcode,
                signaled,
                local_region: op.local_region,
                local_offset: op.local_offset as usize,
                remote_offset: op.remote_offset as usize,
                bytes: op.bytes as usize,
            });
        }

        if let Some(MockFault::MidChainError {
            fail_index,
            status,
            garbage_opcode,
            ..
        }) = mid_err
        {
            // Model exact IB verbs hardware behavior from Review B3:
            // WRs 0..fail_index succeed (unsignaled WRITEs emit zero CQEs),
            // WR fail_index emits an error CQE (even if unsignaled!) with undefined/garbage opcode,
            // WRs fail_index+1..n emit WR_FLUSH_ERR CQEs with undefined/garbage opcode.
            let qp_num = self.qps[qp_idx].qp_num;
            let mut idx = 0usize;
            while let Some(entry) = self.qps[qp_idx].sq.pop_front() {
                if idx < fail_index {
                    self.execute_copy(&entry);
                    if entry.signaled {
                        self.cq.push_back(CuteafdRemoteArenaWc {
                            wr_id: entry.wr_id,
                            status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
                            opcode: match entry.opcode {
                                RemoteArenaOpcode::Read => CUTEAFD_REMOTE_ARENA_OP_READ,
                                RemoteArenaOpcode::Write => CUTEAFD_REMOTE_ARENA_OP_WRITE,
                            },
                            qp_num,
                            vendor_err: 0,
                        });
                    }
                } else if idx == fail_index {
                    self.qps[qp_idx].errored = true;
                    self.cq.push_back(CuteafdRemoteArenaWc {
                        wr_id: entry.wr_id,
                        status,
                        opcode: garbage_opcode,
                        qp_num,
                        vendor_err: 0xab,
                    });
                } else {
                    self.cq.push_back(CuteafdRemoteArenaWc {
                        wr_id: entry.wr_id,
                        status: CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
                        opcode: garbage_opcode ^ 0x5555,
                        qp_num,
                        vendor_err: 0,
                    });
                }
                idx += 1;
            }
        } else if self.auto_execute_on_post {
            self.complete_qp(qp_idx, coalesce);
        }

        Ok(requested)
    }

    fn poll(&mut self, out: &mut [CuteafdRemoteArenaWc]) -> Result<usize, RemoteArenaError> {
        let mut n = 0usize;
        while n < out.len() {
            let Some(wc) = self.cq.pop_front() else {
                break;
            };
            out[n] = wc;
            n += 1;
        }
        Ok(n)
    }

    fn drain_qp(&mut self, qp_idx: usize, marker_wr_id: u64) -> Result<(), RemoteArenaError> {
        let qp = self.qps.get_mut(qp_idx).ok_or_else(|| {
            RemoteArenaError::InvalidArgument(format!("mock drain_qp invalid qp_idx {qp_idx}"))
        })?;
        if qp.fail_drain_qp {
            self.trace
                .lock()
                .unwrap()
                .push(format!("drain_qp_failed({qp_idx})"));
            return Err(RemoteArenaError::Backend(format!(
                "injected drain_qp failure on qp {qp_idx}"
            )));
        }
        qp.errored = true;
        self.trace
            .lock()
            .unwrap()
            .push(format!("drain_qp({qp_idx})"));
        let qp_num = qp.qp_num;
        // Flush any uncompleted SQ WRs with WR_FLUSH_ERR and garbage opcode.
        while let Some(entry) = qp.sq.pop_front() {
            self.cq.push_back(CuteafdRemoteArenaWc {
                wr_id: entry.wr_id,
                status: CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
                opcode: 0xbad0_cafe,
                qp_num,
                vendor_err: 0,
            });
        }
        // Emit the signaled 0-byte marker's flush CQE (unless fault drops it).
        if !qp.drop_marker_flush {
            debug_assert_eq!(parse_drain_marker_wr_id(marker_wr_id), Some(qp_idx));
            self.cq.push_back(CuteafdRemoteArenaWc {
                wr_id: marker_wr_id,
                status: CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR,
                opcode: 0xfeed_face,
                qp_num,
                vendor_err: 0,
            });
        }
        Ok(())
    }

    fn destroy_set(&mut self) -> Result<(), RemoteArenaError> {
        if self.destroyed {
            return Ok(());
        }
        if self.fail_destroy_set {
            self.trace
                .lock()
                .unwrap()
                .push("destroy_set_failed".into());
            return Err(RemoteArenaError::Backend(
                "injected destroy_set failure".into(),
            ));
        }
        self.destroyed = true;
        self.trace.lock().unwrap().push("destroy_set".into());
        Ok(())
    }
}

/// Deterministic in-memory MR registrar tracking live regions, rkeys, access flags, and failures.
#[derive(Default)]
pub struct MockArenaRegistrar {
    state: Mutex<MockRegistrarState>,
}

#[derive(Default)]
struct MockRegistrarState {
    next_region: u32,
    next_rkey: u32,
    live: BTreeMap<u32, (usize, usize, RemoteArenaAccess, bool)>,
    fail_next_register: Option<String>,
    last_failed_ptr: Option<usize>,
    deregister_count: usize,
    register_history: Vec<(u32, RemoteArenaAccess, bool)>,
}

impl MockArenaRegistrar {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(MockRegistrarState {
                next_region: 1,
                next_rkey: 0x1000,
                ..Default::default()
            }),
        })
    }

    pub fn fail_next_register(&self, msg: impl Into<String>) {
        self.state.lock().unwrap().fail_next_register = Some(msg.into());
    }

    pub fn last_failed_ptr(&self) -> Option<usize> {
        self.state.lock().unwrap().last_failed_ptr
    }

    pub fn live_count(&self) -> usize {
        self.state.lock().unwrap().live.len()
    }

    pub fn deregister_count(&self) -> usize {
        self.state.lock().unwrap().deregister_count
    }

    pub fn history(&self) -> Vec<(u32, RemoteArenaAccess, bool)> {
        self.state.lock().unwrap().register_history.clone()
    }
}

impl ArenaRegistrar for MockArenaRegistrar {
    unsafe fn register_host(
        &self,
        ptr: *mut c_void,
        bytes: usize,
        access: RemoteArenaAccess,
        iova_zero: bool,
    ) -> Result<RegisteredMr, RemoteArenaError> {
        let mut st = self.state.lock().unwrap();
        if let Some(msg) = st.fail_next_register.take() {
            st.last_failed_ptr = Some(ptr as usize);
            return Err(RemoteArenaError::Backend(msg));
        }
        let region = st.next_region;
        st.next_region += 1;
        let rkey = st.next_rkey;
        st.next_rkey += 1;
        let lkey = rkey ^ 0x8000_0000;
        st.live.insert(region, (ptr as usize, bytes, access, iova_zero));
        st.register_history.push((region, access, iova_zero));
        Ok(RegisteredMr {
            region,
            lkey,
            rkey,
            access,
        })
    }

    fn deregister(&self, region: u32) -> Result<(), RemoteArenaError> {
        let mut st = self.state.lock().unwrap();
        if st.live.remove(&region).is_none() {
            return Err(RemoteArenaError::DeregisterFailed {
                detail: format!("region {region} not registered"),
            });
        }
        st.deregister_count += 1;
        Ok(())
    }
}

pub(crate) fn thp_lifecycle_test_guard() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::remote_arena::engine::{
        EngineConfig, RemoteArenaEngine, TerminalState, TransferHold, TransferOp,
    };
    use crate::remote_arena::lifecycle::{
        resolve_cluster_two_phase, CommittedRemoteArena, StagedRemoteArena,
    };
    use crate::remote_arena::window::{pack_wr_id, unpack_wr_id, SEQ40_MAX};
    use cuteafd_core::remote_arena::{
        dmabuf_interior_range, dmabuf_overalloc_bytes, RemoteArenaDecision, RemoteArenaGrant,
        RemoteArenaOwner, RemoteArenaRefusal, OWNER_REMOTE_ARENA_ENGRAM,
        OWNER_REMOTE_ARENA_REGISTRATION, REMOTE_ARENA_DRAIN_BOUND_MS, REMOTE_ARENA_THP_BYTES,
    };
    use cuteafd_ffi::memory_ledger;
    use cuteafd_ffi::thp_arena::{unregistered_thp_bytes, ThpArenaError, ThpSystem};
    use std::time::{Duration, Instant};

    struct DropRecorder {
        label: String,
        trace: Arc<Mutex<Vec<String>>>,
    }
    impl Drop for DropRecorder {
        fn drop(&mut self) {
            self.trace.lock().unwrap().push(self.label.clone());
        }
    }

    fn test_sink(trace: Arc<Mutex<Vec<String>>>) -> crate::remote_arena::engine::FailureSink {
        Arc::new(move |reason: &str| {
            trace
                .lock()
                .unwrap()
                .push(format!("health_record_failure:{reason}"));
        })
    }

    #[test]
    fn multi_transfer_read_write_roundtrip_and_direct_cq_wait_barrier() {
        // Exercise 4 QPs, small window=8 so 64 ops require window sliding across multiple chains!
        let mut backend = MockRemoteArenaBackend::new(4, 8, 64 * 1024, 64 * 1024);
        for (i, byte) in backend.local_region_mut(0)[..32 * 1024].iter_mut().enumerate() {
            *byte = ((i * 131 + 17) & 0xff) as u8;
        }
        let rkey = backend.remote_rkey();
        let trace = Arc::clone(&backend.trace);
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig::default(),
            test_sink(Arc::clone(&trace)),
        )
        .unwrap();

        // Submit 2 concurrent WRITE transfers (32 ops * 512 B each = 16 KiB each).
        let w1_ops: Vec<TransferOp> = (0..32)
            .map(|i| TransferOp {
                local_region: 0,
                local_offset: (i * 512) as u64,
                remote_offset: (i * 512) as u64,
                rkey,
                bytes: 512,
            })
            .collect();
        let w2_ops: Vec<TransferOp> = (32..64)
            .map(|i| TransferOp {
                local_region: 0,
                local_offset: (i * 512) as u64,
                remote_offset: (i * 512) as u64,
                rkey,
                bytes: 512,
            })
            .collect();

        let h1: TransferHold = Box::new(DropRecorder {
            label: "hold_w1_released".into(),
            trace: Arc::clone(&trace),
        });
        let h2: TransferHold = Box::new(DropRecorder {
            label: "hold_w2_released".into(),
            trace: Arc::clone(&trace),
        });

        let t1 = engine.submit(RemoteArenaOpcode::Write, w1_ops, Some(h1)).unwrap();
        let t2 = engine.submit(RemoteArenaOpcode::Write, w2_ops, Some(h2)).unwrap();

        // RFC I1: `wait` and `release_barrier` poll CQ directly without any external `tick()`.
        assert!(engine.wait(t1, Duration::from_secs(1)).unwrap());
        assert!(engine.wait(t2, Duration::from_secs(1)).unwrap());
        engine.release_barrier(Duration::from_secs(1)).unwrap();
        assert_eq!(engine.in_flight_wrs(), 0);
        assert_eq!(engine.live_table_len(), 0);
        assert_eq!(engine.in_flight_write_bytes(), 0);

        // Verify exact remote arena bytes written.
        assert_eq!(
            &engine.backend().remote_arena()[..32 * 1024],
            &engine.backend().local_region(0)[..32 * 1024]
        );

        // Now RDMA_READ those 32 KiB back into the upper half [32 KiB .. 64 KiB) of local region 0.
        let r_ops: Vec<TransferOp> = (0..64)
            .map(|i| TransferOp {
                local_region: 0,
                local_offset: (32 * 1024 + i * 512) as u64,
                remote_offset: (i * 512) as u64,
                rkey,
                bytes: 512,
            })
            .collect();
        let tr = engine.submit(RemoteArenaOpcode::Read, r_ops, None).unwrap();
        // `completed` polls CQ directly too.
        while !engine.completed(tr).unwrap() {}
        assert_eq!(
            &engine.backend().local_region(0)[32 * 1024..64 * 1024],
            &engine.backend().local_region(0)[..32 * 1024]
        );
        let events = trace.lock().unwrap();
        assert!(events.iter().any(|e| e == "hold_w1_released"));
        assert!(events.iter().any(|e| e == "hold_w2_released"));
    }

    #[test]
    fn coalesced_rc_cqe_retires_all_preceding_wrs_in_fifo_order() {
        let mut backend = MockRemoteArenaBackend::new(1, 32, 16 * 1024, 16 * 1024);
        backend.push_fault(MockFault::CoalesceReadChain { qp_idx: 0 });
        let rkey = backend.remote_rkey();
        let trace = Arc::clone(&backend.trace);
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig::default(),
            test_sink(trace),
        )
        .unwrap();

        let ops: Vec<TransferOp> = (0..12)
            .map(|i| TransferOp {
                local_region: 0,
                local_offset: (i * 256) as u64,
                remote_offset: (i * 256) as u64,
                rkey,
                bytes: 256,
            })
            .collect();
        let tid = engine.submit(RemoteArenaOpcode::Read, ops, None).unwrap();
        // Only 1 coalesced CQE was placed in the CQ for all 12 READ WRs.
        assert_eq!(engine.backend().cq_len(), 1);
        assert_eq!(engine.in_flight_wrs(), 12);
        assert!(engine.completed(tid).unwrap());
        assert_eq!(engine.in_flight_wrs(), 0);
        assert_eq!(engine.live_table_len(), 0);
    }

    #[test]
    fn partial_post_records_prefix_drains_all_qps_and_enforces_408_order() {
        // RFC B3: WRITE chain of 8 WRs fails at bad_wr=&chain[5] -> WRs 0..5 entered SQ with
        // ZERO signaled WRs! Engine must record 0..5, run #408 drain (drain_qp -> marker flush ->
        // destroy_set -> release holds -> health::record_failure), and reject future posts.
        let mut backend = MockRemoteArenaBackend::new(2, 16, 16 * 1024, 16 * 1024);
        backend.auto_execute_on_post = false;
        backend.push_fault(MockFault::PartialPost { qp_idx: 0, posted: 5 });
        let rkey = backend.remote_rkey();
        let trace = Arc::clone(&backend.trace);
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig::default(),
            test_sink(Arc::clone(&trace)),
        )
        .unwrap();

        let hold: TransferHold = Box::new(DropRecorder {
            label: "hold_released".into(),
            trace: Arc::clone(&trace),
        });
        let ops: Vec<TransferOp> = (0..8)
            .map(|i| TransferOp {
                local_region: 0,
                local_offset: (i * 256) as u64,
                remote_offset: (i * 256) as u64,
                rkey,
                bytes: 256,
            })
            .collect();

        let err = engine
            .submit(RemoteArenaOpcode::Write, ops, Some(hold))
            .unwrap_err();
        assert!(matches!(
            err,
            RemoteArenaError::PostFailed {
                qp_idx: 0,
                posted: 5,
                requested: 8,
                ..
            }
        ));
        assert!(engine.is_terminal());
        assert_eq!(engine.terminal_state(), Some(TerminalState::Quiescent));
        assert_eq!(engine.in_flight_wrs(), 0);
        assert_eq!(engine.live_table_len(), 0);
        assert!(engine.backend().destroyed);

        // Verify strict #408 ordering: partial_post -> drain_qp(0) -> drain_qp(1) -> destroy_set -> hold_released -> health_record_failure.
        let events = trace.lock().unwrap().clone();
        let pos = |prefix: &str| {
            events
                .iter()
                .position(|e| e.starts_with(prefix))
                .unwrap_or_else(|| panic!("missing `{prefix}` in {events:?}"))
        };
        assert!(pos("partial_post") < pos("drain_qp(0)"));
        assert!(pos("drain_qp(0)") < pos("destroy_set"));
        assert!(pos("drain_qp(1)") < pos("destroy_set"));
        assert!(pos("destroy_set") < pos("hold_released"));
        assert!(pos("hold_released") < pos("health_record_failure:"));

        // Subsequent submissions are cleanly rejected (no silent reconnect, RFC I2).
        let retry_op = vec![TransferOp {
            local_region: 0,
            local_offset: 0,
            remote_offset: 0,
            rkey,
            bytes: 256,
        }];
        assert!(matches!(
            engine.submit(RemoteArenaOpcode::Read, retry_op, None),
            Err(RemoteArenaError::Terminal { .. })
        ));
    }

    #[test]
    fn mid_chain_unsignaled_write_error_ignores_garbage_opcode_and_flushes_cleanly() {
        // Exact Review B3 Defect #1 scenario:
        // 16-WR WRITE chain on QP 0: WRs 0..5 succeed unsignaled (0 CQEs), WR 6 (unsignaled!)
        // fails with status=12 (IBV_WC_RETRY_EXC_ERR) and garbage opcode 0xdeadbeef, WRs 7..15
        // emit WR_FLUSH_ERR with garbage opcode. ib_drain_sq marker flushes every residual WR.
        let mut backend = MockRemoteArenaBackend::new(1, 32, 32 * 1024, 32 * 1024);
        backend.push_fault(MockFault::MidChainError {
            qp_idx: 0,
            fail_index: 6,
            status: 12,
            garbage_opcode: 0xdead_beef,
        });
        let rkey = backend.remote_rkey();
        let trace = Arc::clone(&backend.trace);
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig::default(),
            test_sink(Arc::clone(&trace)),
        )
        .unwrap();

        let hold: TransferHold = Box::new(DropRecorder {
            label: "write_hold_released".into(),
            trace: Arc::clone(&trace),
        });
        let ops: Vec<TransferOp> = (0..16)
            .map(|i| TransferOp {
                local_region: 0,
                local_offset: (i * 512) as u64,
                remote_offset: (i * 512) as u64,
                rkey,
                bytes: 512,
            })
            .collect();

        let tid = engine
            .submit(RemoteArenaOpcode::Write, ops, Some(hold))
            .unwrap();
        let err = engine.wait(tid, Duration::from_secs(1)).unwrap_err();
        assert!(matches!(
            err,
            RemoteArenaError::CompletionError { status: 12, .. }
        ));
        assert!(engine.is_terminal());
        assert_eq!(engine.terminal_state(), Some(TerminalState::Quiescent));
        assert_eq!(engine.in_flight_wrs(), 0);
        assert_eq!(engine.live_table_len(), 0);
        assert_eq!(engine.in_flight_write_bytes(), 0);
        assert!(engine.backend().destroyed);

        let events = trace.lock().unwrap().clone();
        let destroy_idx = events.iter().position(|e| e == "destroy_set").unwrap();
        let hold_idx = events.iter().position(|e| e == "write_hold_released").unwrap();
        let health_idx = events
            .iter()
            .position(|e| e.starts_with("health_record_failure:"))
            .unwrap();
        assert!(destroy_idx < hold_idx && hold_idx < health_idx);
    }

    #[test]
    fn inflight_write_byte_bound_paces_400g_to_100g_writes() {
        // RFC I7: bound per-rank in-flight WRITE bytes (e.g. 2 KiB cap on 1 KiB ops).
        let mut backend = MockRemoteArenaBackend::new(2, 16, 16 * 1024, 16 * 1024);
        backend.auto_execute_on_post = false;
        let rkey = backend.remote_rkey();
        let trace = Arc::clone(&backend.trace);
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig {
                drain_timeout: Duration::from_millis(500),
                max_inflight_write_bytes: Some(2048),
            },
            test_sink(trace),
        )
        .unwrap();

        let ops: Vec<TransferOp> = (0..6)
            .map(|i| TransferOp {
                local_region: 0,
                local_offset: (i * 1024) as u64,
                remote_offset: (i * 1024) as u64,
                rkey,
                bytes: 1024,
            })
            .collect();
        let tid = engine.submit(RemoteArenaOpcode::Write, ops, None).unwrap();
        assert_eq!(engine.in_flight_write_bytes(), 2048);
        assert_eq!(engine.in_flight_wrs(), 2);
        assert_eq!(engine.pending_ops_len(), 4);

        // Complete QPs and poll until all 6 WRs slide through the 2 KiB cap.
        for _ in 0..3 {
            engine.backend_mut().complete_qp(0, false);
            engine.backend_mut().complete_qp(1, false);
            engine.poll_once().unwrap();
        }
        assert!(engine.completed(tid).unwrap());
        assert_eq!(engine.in_flight_write_bytes(), 0);
    }

    #[test]
    fn duplicate_and_unknown_cqe_triggers_terminal_drain() {
        let mut backend = MockRemoteArenaBackend::new(1, 16, 4096, 4096);
        let trace = Arc::clone(&backend.trace);
        // Inject a bogus SUCCESS CQE for a sequence never posted.
        backend.push_fault(MockFault::InjectCqe(CuteafdRemoteArenaWc {
            wr_id: pack_wr_id(42, 0).unwrap(),
            status: CUTEAFD_REMOTE_ARENA_WC_SUCCESS,
            opcode: CUTEAFD_REMOTE_ARENA_OP_READ,
            qp_num: 1000,
            vendor_err: 0,
        }));
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig::default(),
            test_sink(trace),
        )
        .unwrap();

        let err = engine.poll_once().unwrap_err();
        assert!(matches!(err, RemoteArenaError::ProtocolViolation { .. }));
        assert!(engine.is_terminal());
        assert!(engine.backend().destroyed);
    }

    #[test]
    fn cancel_then_drain_408_releases_holds_only_after_set_destroy() {
        let mut backend = MockRemoteArenaBackend::new(4, 16, 16 * 1024, 16 * 1024);
        backend.auto_execute_on_post = false;
        let rkey = backend.remote_rkey();
        let trace = Arc::clone(&backend.trace);
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig::default(),
            test_sink(Arc::clone(&trace)),
        )
        .unwrap();

        let hold: TransferHold = Box::new(DropRecorder {
            label: "cancelled_hold_released".into(),
            trace: Arc::clone(&trace),
        });
        let ops: Vec<TransferOp> = (0..8)
            .map(|i| TransferOp {
                local_region: 0,
                local_offset: (i * 256) as u64,
                remote_offset: (i * 256) as u64,
                rkey,
                bytes: 256,
            })
            .collect();
        let _tid = engine
            .submit(RemoteArenaOpcode::Read, ops, Some(hold))
            .unwrap();
        assert_eq!(engine.in_flight_wrs(), 8);

        let err = engine.fail_and_drain("peer rank died mid-burst");
        assert!(matches!(err, RemoteArenaError::Terminal { .. }));
        assert_eq!(engine.in_flight_wrs(), 0);
        assert_eq!(engine.live_table_len(), 0);
        assert!(engine.backend().destroyed);

        let events = trace.lock().unwrap().clone();
        let destroy_pos = events.iter().position(|e| e == "destroy_set").unwrap();
        let hold_pos = events
            .iter()
            .position(|e| e == "cancelled_hold_released")
            .unwrap();
        assert!(destroy_pos < hold_pos);
    }

    struct SyntheticThpSystem;
    impl ThpSystem for SyntheticThpSystem {
        fn base_page_size(&self) -> Result<usize, ThpArenaError> {
            Ok(4096)
        }
        fn read_thp_enabled(&self) -> Result<String, ThpArenaError> {
            Ok("always [madvise] never\n".into())
        }
        fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> {
            Ok(REMOTE_ARENA_THP_BYTES as u64)
        }
        fn read_meminfo(&self) -> Result<String, ThpArenaError> {
            Ok("\
MemTotal:       196608000 kB\n\
MemFree:        100000000 kB\n\
MemAvailable:   120000000 kB\n\
Inactive(file):  30000000 kB\n\
CommitLimit:     98304000 kB\n\
Committed_AS:    10000000 kB\n"
                .into())
        }
        fn read_zoneinfo(&self) -> Result<String, ThpArenaError> {
            Ok("  low 31\n  high 48\n".into())
        }
        fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> {
            Ok(0)
        }
        fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> {
            Ok(None)
        }
        fn read_self_smaps(&self) -> Result<String, ThpArenaError> {
            unreachable!("allocate_with_system calls read_self_smaps_for")
        }
        fn read_self_smaps_for(&self, start: usize, bytes: usize) -> Result<String, ThpArenaError> {
            let kib = bytes / 1024;
            Ok(format!(
                "{start:x}-{:x} rw-p 00000000 00:00 0\n\
Size:               {kib} kB\n\
KernelPageSize:        4 kB\n\
MMUPageSize:           4 kB\n\
Rss:                {kib} kB\n\
AnonHugePages:      {kib} kB\n\
VmFlags: rd wr mr mw me ac sd hg\n",
                start + bytes
            ))
        }
        unsafe fn collapse_huge_pages(
            &self,
            _ptr: *mut c_void,
            _bytes: usize,
        ) -> Result<(), ThpArenaError> {
            Ok(())
        }
    }

    #[test]
    fn two_phase_cluster_abort_deregisters_and_unmaps_every_allocated_rank_zero_leaks() {
        // RFC B4: 3 ranks requested; ranks 0 & 1 succeed (2 MiB THP + MR registered),
        // rank 2 returns Refused(ThpUnavailable). Coordinator aborts all ranks:
        // ranks 0 & 1 MUST deregister their MRs, munmap, and clear memory_ledger!
        let _lifecycle = thp_lifecycle_test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        let registrar = MockArenaRegistrar::new();
        let grant = RemoteArenaGrant {
            owner: RemoteArenaOwner::Kv,
            bytes: REMOTE_ARENA_THP_BYTES,
        };

        let r0 = StagedRemoteArena::allocate_with_system(
            grant.owner,
            grant.bytes,
            &SyntheticThpSystem,
            Arc::clone(&registrar),
        )
        .expect("rank 0 2 MiB THP staged");
        let r1 = StagedRemoteArena::allocate_with_system(
            grant.owner,
            grant.bytes,
            &SyntheticThpSystem,
            Arc::clone(&registrar),
        )
        .expect("rank 1 2 MiB THP staged");
        assert!(r0.is_mr_registered());
        assert!(r1.is_mr_registered());
        assert_eq!(unregistered_thp_bytes(), 0);
        let ptr0 = r0.ptr();
        let ptr1 = r1.ptr();
        assert_eq!(ptr0 % REMOTE_ARENA_THP_BYTES, 0);
        assert_eq!(ptr1 % REMOTE_ARENA_THP_BYTES, 0);
        assert_eq!(memory_ledger::tag_of(ptr0), Some(RemoteArenaOwner::Kv.tag()));
        assert_eq!(memory_ledger::tag_of(ptr1), Some(RemoteArenaOwner::Kv.tag()));
        assert_eq!(registrar.live_count(), 2);

        let rank_outcomes = vec![
            (0, Ok(r0)),
            (1, Ok(r1)),
            (
                2,
                Err(RemoteArenaRefusal::ThpUnavailable {
                    detail: "simulated rank 2 THP disabled".into(),
                }),
            ),
        ];

        let err = resolve_cluster_two_phase(grant, 3, rank_outcomes)
            .err()
            .expect("partial refusal must abort cluster");
        assert!(matches!(err.0, RemoteArenaDecision::Abort { .. }));
        assert!(err.1.is_empty(), "zero abort errors expected");
        // Every MR deregistered and every memory_ledger entry retired!
        assert_eq!(registrar.live_count(), 0);
        assert_eq!(registrar.deregister_count(), 2);
        assert_eq!(memory_ledger::tag_of(ptr0), None);
        assert_eq!(memory_ledger::tag_of(ptr1), None);
        assert_eq!(unregistered_thp_bytes(), 0);
    }

    #[test]
    fn two_phase_engram_prepopulated_readonly_commit_and_accounting() {
        // RFC §1, §2, §4b: Engram adopts a Spark-prepopulated 2 MiB THP arena directly as
        // ENGRAM_SERVING (REMOTE_READ only), reports named owners (`remote-arena/engram` +
        // `remote-arena/registration`, 0 other_bytes), and restores unregistered accounting on abort.
        let _lifecycle = thp_lifecycle_test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        let registrar = MockArenaRegistrar::new();
        let grant = RemoteArenaGrant {
            owner: RemoteArenaOwner::Engram,
            bytes: REMOTE_ARENA_THP_BYTES,
        };
        let prepop = cuteafd_ffi::thp_arena::ThpHostArena::allocate_spark_remote_arena_with_system(
            grant.owner.tag(),
            grant.bytes,
            &SyntheticThpSystem,
        )
        .expect("prepopulated Engram ThpHostArena must succeed");
        assert_eq!(unregistered_thp_bytes(), REMOTE_ARENA_THP_BYTES as u64);

        let staged = StagedRemoteArena::from_prepopulated_thp(
            grant.owner,
            prepop,
            RemoteArenaAccess::ENGRAM_SERVING,
            Arc::clone(&registrar),
        )
        .map_err(|(refusal, _)| refusal)
        .expect("Engram staged adoption must succeed");
        assert!(staged.is_mr_registered());
        assert_eq!(unregistered_thp_bytes(), 0);
        let ptr = staged.ptr();
        let serving_mr = staged.mr();
        assert_eq!(serving_mr.access, RemoteArenaAccess::ENGRAM_SERVING);

        let mut committed = resolve_cluster_two_phase(grant, 1, vec![(0, Ok(staged))])
            .expect("single-rank commit should succeed");
        let (_, engram_arena): (usize, CommittedRemoteArena<_>) = committed.pop().unwrap();
        assert!(engram_arena.is_mr_registered());
        assert_eq!(unregistered_thp_bytes(), 0);
        let acc = engram_arena.accounting();
        assert_eq!(acc.other_bytes(), 0);
        assert_eq!(acc.engram_bytes, REMOTE_ARENA_THP_BYTES as u64);
        assert!(acc.registration_bytes > 0);
        let names: Vec<&str> = acc.named_entries().into_iter().map(|(n, _, _)| n).collect();
        assert_eq!(
            names,
            vec![OWNER_REMOTE_ARENA_ENGRAM, OWNER_REMOTE_ARENA_REGISTRATION]
        );

        engram_arena.release().unwrap();
        assert_eq!(registrar.live_count(), 0);
        assert_eq!(registrar.deregister_count(), 1);
        assert_eq!(memory_ledger::tag_of(ptr), None);
        assert_eq!(unregistered_thp_bytes(), 0);

        // If registration fails while adopting a prepopulated arena, it is returned untouched
        // with `unregistered_thp_bytes` preserved until dropped so RLIMIT_MEMLOCK never undercounts.
        let prepop2 = cuteafd_ffi::thp_arena::ThpHostArena::allocate_spark_remote_arena_with_system(
            grant.owner.tag(),
            grant.bytes,
            &SyntheticThpSystem,
        )
        .unwrap();
        registrar.fail_next_register("simulated serving register ENOMEM");
        let (refusal, returned) = StagedRemoteArena::from_prepopulated_thp(
            grant.owner,
            prepop2,
            RemoteArenaAccess::ENGRAM_SERVING,
            Arc::clone(&registrar),
        )
        .err()
        .expect("injected registration failure must return prepopulated arena");
        assert!(matches!(refusal, RemoteArenaRefusal::RegistrationFailed { .. }));
        assert!(!returned.is_mr_registered());
        assert_eq!(unregistered_thp_bytes(), REMOTE_ARENA_THP_BYTES as u64);
        drop(returned);
        assert_eq!(unregistered_thp_bytes(), 0);
    }

    #[test]
    fn registration_failure_during_stage_unmaps_immediately_with_zero_leaks() {
        let _lifecycle = thp_lifecycle_test_guard();
        assert_eq!(unregistered_thp_bytes(), 0);
        let registrar = MockArenaRegistrar::new();
        registrar.fail_next_register("simulated ibv_reg_mr ENOMEM");
        let err = StagedRemoteArena::allocate_with_system(
            RemoteArenaOwner::Kv,
            REMOTE_ARENA_THP_BYTES,
            &SyntheticThpSystem,
            Arc::clone(&registrar),
        )
        .err()
        .expect("injected registration failure must refuse");
        assert!(matches!(err, RemoteArenaRefusal::RegistrationFailed { .. }));
        assert_eq!(registrar.live_count(), 0);
        assert_eq!(unregistered_thp_bytes(), 0);
        let failed_ptr = registrar
            .last_failed_ptr()
            .expect("registrar observed the arena pointer before failing");
        assert_eq!(failed_ptr % REMOTE_ARENA_THP_BYTES, 0);
        assert_eq!(
            memory_ledger::tag_of(failed_ptr),
            None,
            "failed registration must immediately munmap and retire memory_ledger entry"
        );
    }

    #[test]
    fn transport_verifies_dmabuf_alignment_and_wr_id_contract_together() {
        // Cross-check B2 + B3 together cleanly in transport test suite.
        let raw_bytes = dmabuf_overalloc_bytes(2_720_064, 4096).unwrap();
        let interior = dmabuf_interior_range(0x500100, raw_bytes, 2_720_064, 4096).unwrap();
        assert_eq!(interior.interior_ptr, 0x501000);
        assert_eq!(interior.interior_bytes, 2_723_840);

        let wid = pack_wr_id(SEQ40_MAX, 123).unwrap();
        assert_eq!(unpack_wr_id(wid), (SEQ40_MAX, 123));
        assert_eq!(parse_drain_marker_wr_id(wid), None);
    }

    #[test]
    fn non_thp_system_is_refused_cleanly_at_stage_boundary() {
        struct DisabledThp;
        impl ThpSystem for DisabledThp {
            fn base_page_size(&self) -> Result<usize, ThpArenaError> { Ok(4096) }
            fn read_thp_enabled(&self) -> Result<String, ThpArenaError> {
                Ok("always madvise [never]\n".into())
            }
            fn read_hpage_pmd_size(&self) -> Result<u64, ThpArenaError> {
                Ok(REMOTE_ARENA_THP_BYTES as u64)
            }
            fn read_meminfo(&self) -> Result<String, ThpArenaError> { unreachable!() }
            fn read_zoneinfo(&self) -> Result<String, ThpArenaError> { unreachable!() }
            fn read_overcommit_memory(&self) -> Result<i32, ThpArenaError> { unreachable!() }
            fn memlock_limit_bytes(&self) -> Result<Option<u64>, ThpArenaError> { unreachable!() }
            fn read_self_smaps(&self) -> Result<String, ThpArenaError> { unreachable!() }
            unsafe fn collapse_huge_pages(
                &self,
                _ptr: *mut c_void,
                _bytes: usize,
            ) -> Result<(), ThpArenaError> {
                unreachable!()
            }
        }
        let registrar = MockArenaRegistrar::new();
        let err = StagedRemoteArena::allocate_with_system(
            RemoteArenaOwner::Kv,
            REMOTE_ARENA_THP_BYTES,
            &DisabledThp,
            Arc::clone(&registrar),
        )
        .err()
        .expect("THP [never] must refuse with no 4 KiB fallback");
        assert!(matches!(err, RemoteArenaRefusal::ThpUnavailable { .. }));
        assert_eq!(registrar.live_count(), 0);
    }

    #[test]
    fn bounded_drain_timeout_retains_holds_when_quiescence_unproven_and_records_terminal_failure() {
        let mut backend = MockRemoteArenaBackend::new(2, 16, 4096, 4096);
        backend.auto_execute_on_post = false;
        backend.push_fault(MockFault::DropMarkerFlush { qp_idx: 1 });
        let rkey = backend.remote_rkey();
        let trace = Arc::clone(&backend.trace);
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig {
                drain_timeout: Duration::from_millis(10),
                max_inflight_write_bytes: None,
            },
            test_sink(Arc::clone(&trace)),
        )
        .unwrap();

        let hold: TransferHold = Box::new(DropRecorder {
            label: "timeout_hold_released".into(),
            trace: Arc::clone(&trace),
        });
        let ops = vec![
            TransferOp {
                local_region: 0,
                local_offset: 0,
                remote_offset: 0,
                rkey,
                bytes: 256,
            },
            TransferOp {
                local_region: 0,
                local_offset: 256,
                remote_offset: 256,
                rkey,
                bytes: 256,
            },
        ];
        let _tid = engine
            .submit(RemoteArenaOpcode::Read, ops, Some(hold))
            .unwrap();
        let err = engine.fail_and_drain("simulated unresponsive HCA during drain");
        assert!(matches!(
            err,
            RemoteArenaError::DrainIncomplete {
                pending_markers: 1,
                failed_drain_qps: 0,
                ..
            }
        ));
        assert!(engine.is_terminal());
        assert_eq!(engine.terminal_state(), Some(TerminalState::Unproven));
        assert_eq!(engine.in_flight_wrs(), 0);
        assert_eq!(engine.live_table_len(), 0);
        assert_eq!(engine.in_flight_transfers_len(), 0);
        assert!(engine.backend().destroyed);
        let events = trace.lock().unwrap().clone();
        // Review #1217 Finding #5: marker-poll timeout leaves DMA quiescence unproven, so
        // TransferHold MUST NOT be dropped (buffers must not recycle under live DMA).
        assert!(
            !events.iter().any(|e| e == "timeout_hold_released"),
            "TransferHold must be retained (mem::forget) when drain marker poll times out: {events:?}"
        );
        assert!(events
            .iter()
            .any(|e| e.starts_with("health_record_failure:")));
    }

    #[test]
    fn unproven_quiescence_on_drain_qp_and_destroy_set_failures_retains_holds() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }

        // Case A: drain_qp fails on qp 0 -> quiescence unproven -> hold MUST NOT drop.
        {
            let mut backend = MockRemoteArenaBackend::new(2, 16, 4096, 4096);
            backend.auto_execute_on_post = false;
            backend.push_fault(MockFault::FailDrainQp { qp_idx: 0 });
            let rkey = backend.remote_rkey();
            let trace = Arc::clone(&backend.trace);
            let mut engine = RemoteArenaEngine::with_failure_sink(
                backend,
                EngineConfig::default(),
                test_sink(trace),
            )
            .unwrap();
            let dropped = Arc::new(AtomicBool::new(false));
            let hold: TransferHold = Box::new(DropFlag(Arc::clone(&dropped)));
            let _tid = engine
                .submit(
                    RemoteArenaOpcode::Read,
                    vec![TransferOp {
                        local_region: 0,
                        local_offset: 0,
                        remote_offset: 0,
                        rkey,
                        bytes: 256,
                    }],
                    Some(hold),
                )
                .unwrap();
            let err = engine.fail_and_drain("drain_qp failure test");
            assert!(matches!(
                err,
                RemoteArenaError::DrainIncomplete {
                    pending_markers: 0,
                    failed_drain_qps: 1,
                    ..
                }
            ));
            assert!(engine.is_terminal());
            assert!(
                !dropped.load(Ordering::SeqCst),
                "TransferHold must NOT drop when drain_qp fails"
            );
        }

        // Case B: destroy_set fails -> quiescence unproven -> hold MUST NOT drop.
        {
            let mut backend = MockRemoteArenaBackend::new(2, 16, 4096, 4096);
            backend.auto_execute_on_post = false;
            backend.push_fault(MockFault::FailDestroySet);
            let rkey = backend.remote_rkey();
            let trace = Arc::clone(&backend.trace);
            let mut engine = RemoteArenaEngine::with_failure_sink(
                backend,
                EngineConfig::default(),
                test_sink(trace),
            )
            .unwrap();
            let dropped = Arc::new(AtomicBool::new(false));
            let hold: TransferHold = Box::new(DropFlag(Arc::clone(&dropped)));
            let _tid = engine
                .submit(
                    RemoteArenaOpcode::Read,
                    vec![TransferOp {
                        local_region: 0,
                        local_offset: 0,
                        remote_offset: 0,
                        rkey,
                        bytes: 256,
                    }],
                    Some(hold),
                )
                .unwrap();
            let err = engine.fail_and_drain("destroy_set failure test");
            assert!(matches!(err, RemoteArenaError::Terminal { .. }));
            assert!(engine.is_terminal());
            assert!(!engine.backend().destroyed);
            assert!(
                !dropped.load(Ordering::SeqCst),
                "TransferHold must NOT drop when destroy_set fails"
            );
        }

        // Case C: quiescent drain + destroy_set succeeds -> hold MUST drop.
        {
            let mut backend = MockRemoteArenaBackend::new(2, 16, 4096, 4096);
            backend.auto_execute_on_post = false;
            let rkey = backend.remote_rkey();
            let trace = Arc::clone(&backend.trace);
            let mut engine = RemoteArenaEngine::with_failure_sink(
                backend,
                EngineConfig::default(),
                test_sink(trace),
            )
            .unwrap();
            let dropped = Arc::new(AtomicBool::new(false));
            let hold: TransferHold = Box::new(DropFlag(Arc::clone(&dropped)));
            let _tid = engine
                .submit(
                    RemoteArenaOpcode::Read,
                    vec![TransferOp {
                        local_region: 0,
                        local_offset: 0,
                        remote_offset: 0,
                        rkey,
                        bytes: 256,
                    }],
                    Some(hold),
                )
                .unwrap();
            let err = engine.fail_and_drain("clean quiescent drain test");
            assert!(matches!(err, RemoteArenaError::Terminal { .. }));
            assert!(engine.backend().destroyed);
            assert!(
                dropped.load(Ordering::SeqCst),
                "TransferHold MUST drop once drain and destroy_set prove quiescence"
            );
        }
    }

    #[test]
    fn an_attached_port_budget_closes_on_an_unproven_drain_and_gets_its_credits_back_on_a_proven_one() {
        use crate::remote_arena::port_budget::{Class, Limits, PortBudget};

        for proven in [true, false] {
            let mut backend = MockRemoteArenaBackend::new(2, 16, 4096, 4096);
            backend.auto_execute_on_post = false;
            if !proven {
                backend.push_fault(MockFault::FailDrainQp { qp_idx: 0 });
            }
            let rkey = backend.remote_rkey();
            let trace = Arc::clone(&backend.trace);
            let mut engine = RemoteArenaEngine::with_failure_sink(
                backend,
                EngineConfig::default(),
                test_sink(trace),
            )
            .unwrap();
            assert!(engine.port_budget().is_none());
            let budget = PortBudget::new(Limits::IDLE);
            engine.attach_port_budget(Arc::clone(&budget)).unwrap();
            let credit = engine
                .port_budget()
                .unwrap()
                .try_read(Class::Pull, 0, 0, 256)
                .unwrap();
            engine
                .submit(
                    RemoteArenaOpcode::Read,
                    vec![TransferOp {
                        local_region: 0,
                        local_offset: 0,
                        remote_offset: 0,
                        rkey,
                        bytes: 256,
                    }],
                    Some(Box::new(credit)),
                )
                .unwrap();
            let _ = engine.fail_and_drain("port budget drain test");
            assert_eq!(budget.closed(), !proven);
            assert_eq!(budget.drain(0), proven, "the read keeps its card");
            budget.resume(0);
            // The other card and a higher class get a read only when the drain was proven.
            assert_eq!(budget.try_read(Class::Miss, 1, 1, 4096).is_some(), proven);
        }
    }

    #[test]
    fn transfers_map_does_not_leak_across_barrier_dropped_ids_and_failed_transfers() {
        use crate::remote_arena::window::TransferId;

        let backend = MockRemoteArenaBackend::new(2, 16, 8192, 8192);
        let rkey = backend.remote_rkey();
        let trace = Arc::clone(&backend.trace);
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig::default(),
            test_sink(trace),
        )
        .unwrap();

        let single_op = || {
            vec![TransferOp {
                local_region: 0,
                local_offset: 0,
                remote_offset: 0,
                rkey,
                bytes: 256,
            }]
        };

        // 1) Synchronize strictly through release_barrier (never call completed/wait): zero leak.
        for _ in 0..50 {
            let _id = engine
                .submit(RemoteArenaOpcode::Write, single_op(), None)
                .unwrap();
        }
        engine.release_barrier(Duration::from_secs(1)).unwrap();
        assert_eq!(engine.in_flight_transfers_len(), 0);

        // 2) Drop TransferIds and only poll_once(): zero leak.
        for _ in 0..50 {
            let _id = engine
                .submit(RemoteArenaOpcode::Read, single_op(), None)
                .unwrap();
            engine.poll_once().unwrap();
        }
        assert_eq!(engine.in_flight_transfers_len(), 0);

        // 3) Idempotent completed-ID re-query while active: repeated completed(retired_id) returns
        //    Ok(true) while never-submitted IDs return Err(UnknownTransfer).
        let t_done = engine
            .submit(RemoteArenaOpcode::Read, single_op(), None)
            .unwrap();
        engine.poll_once().unwrap();
        assert_eq!(engine.in_flight_transfers_len(), 0);
        assert!(engine.completed(t_done).unwrap());
        assert!(engine.completed(t_done).unwrap());
        assert!(matches!(
            engine.completed(TransferId(0)),
            Err(RemoteArenaError::UnknownTransfer(TransferId(0)))
        ));
        assert!(matches!(
            engine.completed(TransferId(999_999)),
            Err(RemoteArenaError::UnknownTransfer(TransferId(999_999)))
        ));

        // 4) Terminal failure drains transfers map AND makes TransferFailed reachable before Terminal.

        engine.backend_mut().auto_execute_on_post = false;
        let t_fail_1 = engine
            .submit(RemoteArenaOpcode::Read, single_op(), None)
            .unwrap();
        let t_fail_2 = engine
            .submit(RemoteArenaOpcode::Read, single_op(), None)
            .unwrap();
        assert_eq!(engine.in_flight_transfers_len(), 2);

        let _ = engine.fail_and_drain("simulated peer reset");
        assert_eq!(engine.in_flight_transfers_len(), 0);
        assert_eq!(engine.failed_transfers_len(), 2);

        // Querying in-flight-at-crash IDs returns TransferFailed and retires each entry!
        assert!(matches!(
            engine.completed(t_fail_1),
            Err(RemoteArenaError::TransferFailed { transfer_id, .. }) if transfer_id == t_fail_1
        ));
        assert_eq!(engine.failed_transfers_len(), 1);
        assert!(matches!(
            engine.completed(t_fail_1),
            Err(RemoteArenaError::Terminal { .. })
        ));
        assert!(matches!(
            engine.completed(t_fail_2),
            Err(RemoteArenaError::TransferFailed { transfer_id, .. }) if transfer_id == t_fail_2
        ));
        assert_eq!(engine.failed_transfers_len(), 0);

        // Already-completed transfer queried after terminal returns Terminal; unknown IDs return UnknownTransfer.
        assert!(matches!(
            engine.completed(t_done),
            Err(RemoteArenaError::Terminal { .. })
        ));
        assert!(matches!(
            engine.completed(TransferId(0)),
            Err(RemoteArenaError::UnknownTransfer(TransferId(0)))
        ));
        assert!(matches!(
            engine.completed(TransferId(999_999)),
            Err(RemoteArenaError::UnknownTransfer(TransferId(999_999)))
        ));
    }

    #[test]
    fn wait_and_release_barrier_accept_duration_max_without_overflow_panic() {
        let backend = MockRemoteArenaBackend::new(2, 16, 4096, 4096);
        let rkey = backend.remote_rkey();
        let trace = Arc::clone(&backend.trace);
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig::default(),
            test_sink(trace),
        )
        .unwrap();

        let tid = engine
            .submit(
                RemoteArenaOpcode::Write,
                vec![TransferOp {
                    local_region: 0,
                    local_offset: 0,
                    remote_offset: 0,
                    rkey,
                    bytes: 256,
                }],
                None,
            )
            .unwrap();
        assert!(engine.wait(tid, Duration::MAX).unwrap());
        engine.release_barrier(Duration::MAX).unwrap();
    }

    #[test]
    fn fail_and_drain_clamps_duration_max_timeout_to_drain_bound() {
        let mut backend = MockRemoteArenaBackend::new(2, 16, 4096, 4096);
        backend.auto_execute_on_post = false;
        backend.push_fault(MockFault::DropMarkerFlush { qp_idx: 0 });
        let trace = Arc::clone(&backend.trace);
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig {
                drain_timeout: Duration::MAX,
                max_inflight_write_bytes: None,
            },
            test_sink(trace),
        )
        .unwrap();

        assert_eq!(engine.terminal_state(), None);
        let started = Instant::now();
        let err = engine.fail_and_drain("Duration::MAX drain bound regression");
        let elapsed = started.elapsed();

        assert!(matches!(
            err,
            RemoteArenaError::DrainIncomplete {
                pending_markers: 1,
                failed_drain_qps: 0,
                ..
            }
        ));
        assert!(engine.is_terminal());
        assert_eq!(engine.terminal_state(), Some(TerminalState::Unproven));
        assert!(
            elapsed >= Duration::from_millis(REMOTE_ARENA_DRAIN_BOUND_MS),
            "clamped drain should wait up to REMOTE_ARENA_DRAIN_BOUND_MS, elapsed={elapsed:?}"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "Duration::MAX drain_timeout must clamp to bounded deadline and not hang, elapsed={elapsed:?}"
        );
    }

    #[test]
    fn mock_posted_local_regions_records_only_validated_and_actually_posted_ops() {
        let shared = MockLocalMemory::new();
        shared.insert_region(0, 4096);
        shared.insert_ro1_alias(1, 0);
        let mut backend = MockRemoteArenaBackend::with_shared_local(2, 16, shared, 4096, 0x55);
        let mk_op = |wr_id: u64, local_region: u32| CuteafdRemoteArenaOp {
            wr_id,
            local_region,
            local_offset: 0,
            remote_offset: 0,
            rkey: 0x55,
            bytes: 64,
        };

        // 1. Batch whose second op violates RO=1 on READ rejects the whole batch with zero entries recorded.
        let bad_batch = [mk_op(1, 0), mk_op(2, 1)];
        let err = backend
            .post(0, RemoteArenaOpcode::Read, &bad_batch)
            .unwrap_err();
        assert_eq!(err.posted, 0);
        assert!(
            backend.posted_local_regions.is_empty(),
            "rejected batch must not pollute posted_local_regions: {:?}",
            backend.posted_local_regions
        );

        // 2. PartialPost fault records strictly the posted prefix, not unposted tail ops.
        backend.push_fault(MockFault::PartialPost {
            qp_idx: 0,
            posted: 1,
        });
        let partial_batch = [mk_op(3, 1), mk_op(4, 0), mk_op(5, 1)];
        let err = backend
            .post(0, RemoteArenaOpcode::Write, &partial_batch)
            .unwrap_err();
        assert_eq!(err.posted, 1);
        assert_eq!(
            backend.posted_local_regions,
            vec![(RemoteArenaOpcode::Write, 1)],
            "PartialPost must record only the posted prefix"
        );
    }

    #[test]
    fn set_max_inflight_write_bytes_updates_when_idle_and_rejects_inflight_or_terminal() {
        let mut backend = MockRemoteArenaBackend::new(2, 16, 4096, 4096);
        backend.auto_execute_on_post = false;
        let rkey = backend.remote_rkey();
        let trace = Arc::clone(&backend.trace);
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig::default(),
            test_sink(trace),
        )
        .unwrap();

        assert_eq!(engine.config().max_inflight_write_bytes, None);
        engine.set_max_inflight_write_bytes(Some(1_048_576)).unwrap();
        assert_eq!(engine.config().max_inflight_write_bytes, Some(1_048_576));
        engine.set_max_inflight_write_bytes(Some(2_097_152)).unwrap();
        assert_eq!(engine.config().max_inflight_write_bytes, Some(2_097_152));
        engine.set_max_inflight_write_bytes(None).unwrap();
        assert_eq!(engine.config().max_inflight_write_bytes, None);

        // Submit an op without completing it -> update must fail closed while in flight.
        engine
            .submit(
                RemoteArenaOpcode::Write,
                vec![TransferOp {
                    local_region: 0,
                    local_offset: 0,
                    remote_offset: 0,
                    rkey,
                    bytes: 256,
                }],
                None,
            )
            .unwrap();
        assert!(matches!(
            engine.set_max_inflight_write_bytes(Some(1_048_576)),
            Err(RemoteArenaError::InvalidArgument(_))
        ));

        // Drain to terminal -> update must fail closed with Terminal.
        let _ = engine.fail_and_drain("test terminal");
        assert!(matches!(
            engine.set_max_inflight_write_bytes(Some(1_048_576)),
            Err(RemoteArenaError::Terminal { .. })
        ));
    }

    #[test]
    fn fail_and_drain_emits_structured_drain_ms_telemetry_and_preserves_408_ordering() {
        struct CaptureWriter {
            buf: Arc<Mutex<Vec<u8>>>,
            scanned: Arc<Mutex<usize>>,
            trace: Option<Arc<Mutex<Vec<String>>>>,
        }
        impl std::io::Write for CaptureWriter {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                let mut buf = self.buf.lock().unwrap();
                buf.extend_from_slice(bytes);
                if let Some(trace) = &self.trace {
                    let mut scanned = self.scanned.lock().unwrap();
                    while let Some(rel_nl) = buf[*scanned..].iter().position(|&b| b == b'\n') {
                        let line_end = *scanned + rel_nl;
                        if let Ok(line) = std::str::from_utf8(&buf[*scanned..line_end]) {
                            if line.contains("RemoteArena terminal failure drain complete") {
                                trace.lock().unwrap().push("drain_log_emitted".into());
                            }
                        }
                        *scanned = line_end + 1;
                    }
                }
                Ok(bytes.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        fn strip_ansi(input: &str) -> String {
            let mut out = String::with_capacity(input.len());
            let mut chars = input.chars().peekable();
            while let Some(c) = chars.next() {
                if c == '\x1b' && chars.peek() == Some(&'[') {
                    let _ = chars.next();
                    for esc in chars.by_ref() {
                        if esc.is_ascii_alphabetic() {
                            break;
                        }
                    }
                } else {
                    out.push(c);
                }
            }
            out
        }

        fn extract_drain_ms(line: &str) -> f64 {
            let start = line
                .find("drain_ms=")
                .expect("line must contain drain_ms= field")
                + "drain_ms=".len();
            let raw = line[start..]
                .split_whitespace()
                .next()
                .expect("drain_ms value missing");
            let parts: Vec<&str> = raw.split('.').collect();
            assert_eq!(
                parts.len(),
                2,
                "drain_ms must be fixed-point decimal (no scientific notation/quotes): raw={raw:?} line={line:?}"
            );
            assert!(
                !parts[0].is_empty() && parts[0].bytes().all(|b| b.is_ascii_digit()),
                "invalid integer part in drain_ms={raw:?}"
            );
            assert_eq!(
                parts[1].len(),
                3,
                "drain_ms must have 3 fractional digits (sub-ms precision): raw={raw:?}"
            );
            assert!(
                parts[1].bytes().all(|b| b.is_ascii_digit()),
                "invalid fractional part in drain_ms={raw:?}"
            );
            let parsed: f64 = raw.parse().expect("drain_ms must parse as f64");
            assert!(
                parsed.is_finite() && parsed >= 0.0,
                "drain_ms must be finite and >= 0.0, got {parsed}"
            );
            parsed
        }

        // 1. Clean quiescent drain: verify #408 ordering (destroy_set < hold release < drain log < failure_sink),
        //    exact tracing_subscriber::fmt() fields, and idempotency on second fail_and_drain call.
        {
            let mut backend = MockRemoteArenaBackend::new(4, 16, 16 * 1024, 16 * 1024);
            backend.auto_execute_on_post = false;
            let rkey = backend.remote_rkey();
            let trace = Arc::clone(&backend.trace);
            let mut engine = RemoteArenaEngine::with_failure_sink(
                backend,
                EngineConfig::default(),
                test_sink(Arc::clone(&trace)),
            )
            .unwrap();

            let hold: TransferHold = Box::new(DropRecorder {
                label: "cancelled_hold_released".into(),
                trace: Arc::clone(&trace),
            });
            let _tid = engine
                .submit(
                    RemoteArenaOpcode::Read,
                    vec![TransferOp {
                        local_region: 0,
                        local_offset: 0,
                        remote_offset: 0,
                        rkey,
                        bytes: 256,
                    }],
                    Some(hold),
                )
                .unwrap();

            let captured = Arc::new(Mutex::new(Vec::new()));
            let scanned = Arc::new(Mutex::new(0usize));
            let buf_for_writer = Arc::clone(&captured);
            let scanned_for_writer = Arc::clone(&scanned);
            let trace_for_writer = Arc::clone(&trace);
            let subscriber = tracing_subscriber::fmt()
                .with_ansi(false)
                .with_writer(move || CaptureWriter {
                    buf: Arc::clone(&buf_for_writer),
                    scanned: Arc::clone(&scanned_for_writer),
                    trace: Some(Arc::clone(&trace_for_writer)),
                })
                .finish();

            let (err1, err2) = cuteafd_core::test_tracing::with_default(subscriber, || {
                let first = engine.fail_and_drain("peer rank died mid-burst");
                let second = engine.fail_and_drain("duplicate call must not re-emit drain log");
                (first, second)
            });
            assert!(matches!(err1, RemoteArenaError::Terminal { .. }));
            assert!(matches!(err2, RemoteArenaError::Terminal { .. }));
            assert_eq!(engine.terminal_state(), Some(TerminalState::Quiescent));

            let events = trace.lock().unwrap().clone();
            let destroy_pos = events.iter().position(|e| e == "destroy_set").unwrap();
            let hold_pos = events
                .iter()
                .position(|e| e == "cancelled_hold_released")
                .unwrap();
            let log_pos = events.iter().position(|e| e == "drain_log_emitted").unwrap();
            let sink_pos = events
                .iter()
                .position(|e| e.starts_with("health_record_failure:"))
                .unwrap();
            assert!(
                destroy_pos < hold_pos && hold_pos < log_pos && log_pos < sink_pos,
                "unexpected #408 event order: {events:?}"
            );

            let output = String::from_utf8(captured.lock().unwrap().clone()).unwrap();
            let drain_lines: Vec<&str> = output
                .lines()
                .filter(|line| line.contains("RemoteArena terminal failure drain complete"))
                .collect();
            assert_eq!(
                drain_lines.len(),
                1,
                "expected exactly one drain complete line (no duplicate on second call): {output:?}"
            );
            let line = drain_lines[0];
            assert!(line.contains(" ERROR "), "expected ERROR level: {line:?}");
            let drain_ms = extract_drain_ms(line);
            assert!(drain_ms >= 0.0, "unexpected drain_ms={drain_ms}");
            for token in [
                "quiescent=true",
                "failed_drain_qps=0",
                "unflushed_markers=0",
                "reason=peer rank died mid-burst",
            ] {
                assert!(line.contains(token), "missing {token:?} in {line:?}");
            }
            assert!(
                line.find("drain_ms=").unwrap() < line.find("reason=").unwrap(),
                "drain_ms must precede reason on log line: {line:?}"
            );
        }

        // 2. Unproven-quiescence timeout drain: real elapsed drain_ms (>= 15 ms), quiescent=false,
        //    unflushed_markers=1, failed_drain_qps=0, and ANSI-formatted output survives ANSI stripping.
        {
            let mut backend = MockRemoteArenaBackend::new(2, 16, 4096, 4096);
            backend.auto_execute_on_post = false;
            backend.push_fault(MockFault::DropMarkerFlush { qp_idx: 0 });
            let trace = Arc::clone(&backend.trace);
            let mut engine = RemoteArenaEngine::with_failure_sink(
                backend,
                EngineConfig {
                    drain_timeout: Duration::from_millis(20),
                    max_inflight_write_bytes: None,
                },
                test_sink(trace),
            )
            .unwrap();

            let captured = Arc::new(Mutex::new(Vec::new()));
            let scanned = Arc::new(Mutex::new(0usize));
            let buf_for_writer = Arc::clone(&captured);
            let scanned_for_writer = Arc::clone(&scanned);
            let subscriber = tracing_subscriber::fmt()
                .with_ansi(true)
                .with_writer(move || CaptureWriter {
                    buf: Arc::clone(&buf_for_writer),
                    scanned: Arc::clone(&scanned_for_writer),
                    trace: None,
                })
                .finish();

            let err = cuteafd_core::test_tracing::with_default(subscriber, || {
                engine.fail_and_drain("simulated unresponsive HCA")
            });
            assert!(matches!(
                err,
                RemoteArenaError::DrainIncomplete {
                    pending_markers: 1,
                    failed_drain_qps: 0,
                    ..
                }
            ));
            assert_eq!(engine.terminal_state(), Some(TerminalState::Unproven));

            let raw_output = String::from_utf8(captured.lock().unwrap().clone()).unwrap();
            let clean = strip_ansi(&raw_output);
            let line = clean
                .lines()
                .find(|l| l.contains("RemoteArena terminal failure drain complete"))
                .expect("missing drain complete line after ANSI strip");
            let drain_ms = extract_drain_ms(line);
            assert!(
                drain_ms >= 15.0,
                "expected timeout drain_ms >= 15.0 ms, got {drain_ms} in {line:?}"
            );
            for token in [
                "quiescent=false",
                "failed_drain_qps=0",
                "unflushed_markers=1",
                "reason=simulated unresponsive HCA",
            ] {
                assert!(line.contains(token), "missing {token:?} in {line:?}");
            }
        }

        // 3. Failed drain_qp: quiescent=false, failed_drain_qps=1, unflushed_markers=0.
        {
            let mut backend = MockRemoteArenaBackend::new(2, 16, 4096, 4096);
            backend.auto_execute_on_post = false;
            backend.push_fault(MockFault::FailDrainQp { qp_idx: 1 });
            let trace = Arc::clone(&backend.trace);
            let mut engine = RemoteArenaEngine::with_failure_sink(
                backend,
                EngineConfig::default(),
                test_sink(trace),
            )
            .unwrap();

            let captured = Arc::new(Mutex::new(Vec::new()));
            let scanned = Arc::new(Mutex::new(0usize));
            let buf_for_writer = Arc::clone(&captured);
            let scanned_for_writer = Arc::clone(&scanned);
            let subscriber = tracing_subscriber::fmt()
                .with_ansi(false)
                .with_writer(move || CaptureWriter {
                    buf: Arc::clone(&buf_for_writer),
                    scanned: Arc::clone(&scanned_for_writer),
                    trace: None,
                })
                .finish();

            let err = cuteafd_core::test_tracing::with_default(subscriber, || {
                engine.fail_and_drain("drain_qp failure")
            });
            assert!(matches!(
                err,
                RemoteArenaError::DrainIncomplete {
                    pending_markers: 0,
                    failed_drain_qps: 1,
                    ..
                }
            ));
            assert_eq!(engine.terminal_state(), Some(TerminalState::Unproven));

            let output = String::from_utf8(captured.lock().unwrap().clone()).unwrap();
            let line = output
                .lines()
                .find(|l| l.contains("RemoteArena terminal failure drain complete"))
                .expect("missing drain complete line for FailDrainQp");
            let _ = extract_drain_ms(line);
            for token in [
                "quiescent=false",
                "failed_drain_qps=1",
                "unflushed_markers=0",
                "reason=drain_qp failure",
            ] {
                assert!(line.contains(token), "missing {token:?} in {line:?}");
            }
        }
    }

    #[test]
    fn a_port_budget_attaches_only_to_engines_on_its_port() {
        let dev = format!("mock-ra-budget-{}", std::process::id());
        let engine = |port: u32| {
            let mut backend = MockRemoteArenaBackend::new(1, 4, 65_536, 65_536);
            backend.set_rdma_port(dev.clone(), port);
            RemoteArenaEngine::with_failure_sink(backend, EngineConfig::default(), Arc::new(|_| {})).unwrap()
        };
        let budget = crate::remote_arena::port_budget::PortBudget::for_port(&dev, 1);
        assert_eq!(budget.port(), Some((dev.as_str(), 1)));
        engine(1).attach_port_budget(Arc::clone(&budget)).unwrap();
        let mut other = engine(2);
        assert!(matches!(other.attach_port_budget(Arc::clone(&budget)), Err(RemoteArenaError::InvalidArgument(_))));
        assert!(other.port_budget().is_none(), "another port's engine took the budget");
    }

    #[test]
    fn a_port_budget_is_not_attached_while_transfers_are_pending() {
        let mut backend = MockRemoteArenaBackend::new(1, 4, 65_536, 65_536);
        backend.auto_execute_on_post = false;
        let mut engine = RemoteArenaEngine::with_failure_sink(backend, EngineConfig::default(), Arc::new(|_| {})).unwrap();
        let op = TransferOp { local_region: 0, local_offset: 0, remote_offset: 0, rkey: 1, bytes: 256 };
        engine.submit(RemoteArenaOpcode::Read, vec![op], None).unwrap();
        // The read out holds no credit: a budget attached now would not count it.
        let budget = crate::remote_arena::port_budget::PortBudget::new(crate::remote_arena::port_budget::Limits::IDLE);
        assert!(matches!(engine.attach_port_budget(Arc::clone(&budget)), Err(RemoteArenaError::InvalidArgument(_))));
        assert!(engine.port_budget().is_none());
        for qp in 0..engine.backend().num_qps() { engine.backend_mut().complete_qp(qp, false); }
        engine.poll_once().unwrap();
        engine.attach_port_budget(budget).unwrap();
    }

    #[test]
    fn remote_arena_engine_accounts_own_port_write_and_read_posted_vs_completed_bytes() {
        let dev = format!("mock-ra-own-{}", std::process::id());
        let mut backend = MockRemoteArenaBackend::new(2, 16, 65_536, 65_536);
        backend.auto_execute_on_post = false;
        backend.set_rdma_port(dev.clone(), 1);
        let rkey = backend.remote_rkey();
        let mut engine = RemoteArenaEngine::with_failure_sink(
            backend,
            EngineConfig::default(),
            Arc::new(|_| {}),
        )
        .unwrap();

        let before = crate::traffic::local_port_own_bytes(&dev, 1);
        assert_eq!(before, crate::traffic::LocalPortOwnBytes::default());

        // Write posts immediately increment tx_bytes only.
        let write_id = engine
            .submit(
                RemoteArenaOpcode::Write,
                vec![TransferOp {
                    local_region: 0,
                    local_offset: 0,
                    remote_offset: 0,
                    rkey,
                    bytes: 4096,
                }],
                None,
            )
            .unwrap();
        let after_write_post = crate::traffic::local_port_own_bytes(&dev, 1);
        assert_eq!(after_write_post.tx_bytes, 4096);
        assert_eq!(after_write_post.rx_posted_bytes, 0);
        assert_eq!(after_write_post.rx_completed_bytes, 0);

        for qp in 0..engine.backend().num_qps() {
            engine.backend_mut().complete_qp(qp, false);
        }
        assert!(engine.completed(write_id).unwrap());

        // Read posts increment rx_posted_bytes before CQE retirement, and rx_completed_bytes after.
        let read_id = engine
            .submit(
                RemoteArenaOpcode::Read,
                vec![TransferOp {
                    local_region: 0,
                    local_offset: 4096,
                    remote_offset: 0,
                    rkey,
                    bytes: 8192,
                }],
                None,
            )
            .unwrap();
        let after_read_post = crate::traffic::local_port_own_bytes(&dev, 1);
        assert_eq!(after_read_post.tx_bytes, 4096);
        assert_eq!(after_read_post.rx_posted_bytes, 8192);
        assert_eq!(after_read_post.rx_completed_bytes, 0);

        for qp in 0..engine.backend().num_qps() {
            engine.backend_mut().complete_qp(qp, false);
        }
        assert!(engine.completed(read_id).unwrap());
        let after_read_done = crate::traffic::local_port_own_bytes(&dev, 1);
        assert_eq!(after_read_done.tx_bytes, 4096);
        assert_eq!(after_read_done.rx_posted_bytes, 8192);
        assert_eq!(after_read_done.rx_completed_bytes, 8192);
    }
}
