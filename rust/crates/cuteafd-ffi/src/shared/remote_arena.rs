//! Appendix A FFI bindings for one-sided RC RDMA RemoteArena (RFC #425 R2).
//!
//! Kept strictly separate from `CuteafdRdmaRcEndpointHandle` so RemoteArena QP
//! sets can be created, drained, and destroyed independently of MoE/exchange QPs.

use crate::{memory_ledger, CuteafdStatus, NativeLibrary, CUTEAFD_STATUS_OK};
use anyhow::{bail, ensure, Context, Result};
use std::ffi::{c_int, c_void, CString};
use thiserror::Error;

pub const CUTEAFD_REMOTE_ARENA_ROLE_INITIATOR: u32 = 0;
pub const CUTEAFD_REMOTE_ARENA_ROLE_RESPONDER: u32 = 1;

pub const CUTEAFD_REMOTE_ARENA_OP_UNKNOWN: u32 = 0;
pub const CUTEAFD_REMOTE_ARENA_OP_READ: u32 = 1;
pub const CUTEAFD_REMOTE_ARENA_OP_WRITE: u32 = 2;

pub const CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE: u32 = 1 << 0;
pub const CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ: u32 = 1 << 1;
pub const CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE: u32 = 1 << 2;

pub const CUTEAFD_REMOTE_ARENA_MTU_256: u32 = 1;
pub const CUTEAFD_REMOTE_ARENA_MTU_512: u32 = 2;
pub const CUTEAFD_REMOTE_ARENA_MTU_1024: u32 = 3;
pub const CUTEAFD_REMOTE_ARENA_MTU_2048: u32 = 4;
pub const CUTEAFD_REMOTE_ARENA_MTU_4096: u32 = 5;

pub const CUTEAFD_REMOTE_ARENA_MAX_CHAIN: usize = 16;
pub const CUTEAFD_REMOTE_ARENA_MAX_POLL: usize = 32;
pub const CUTEAFD_REMOTE_ARENA_MAX_QPS_PER_SET: u32 = 16;

pub const CUTEAFD_REMOTE_ARENA_WC_SUCCESS: u32 = 0;
pub const CUTEAFD_REMOTE_ARENA_WC_WR_FLUSH_ERR: u32 = 5;

/// Role of a RemoteArena QP set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RemoteArenaRole {
    Initiator = CUTEAFD_REMOTE_ARENA_ROLE_INITIATOR,
    Responder = CUTEAFD_REMOTE_ARENA_ROLE_RESPONDER,
}

/// Single-opcode wire verb for a batched RemoteArena chain (RFC B3).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum RemoteArenaOpcode {
    Read = CUTEAFD_REMOTE_ARENA_OP_READ,
    Write = CUTEAFD_REMOTE_ARENA_OP_WRITE,
}

impl RemoteArenaOpcode {
    pub const fn as_raw(self) -> u32 {
        self as u32
    }

    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            CUTEAFD_REMOTE_ARENA_OP_READ => Some(Self::Read),
            CUTEAFD_REMOTE_ARENA_OP_WRITE => Some(Self::Write),
            _ => None,
        }
    }
}

/// Host MR access flags with RFC §1 / B3 named presets and fail-closed validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RemoteArenaAccess(u32);

impl RemoteArenaAccess {
    /// Coordinator host landing buffers (e.g. RowCache backing, staging).
    pub const COORDINATOR_LANDING: Self = Self(CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE);
    /// Spark KV arena: `LOCAL_WRITE | REMOTE_READ | REMOTE_WRITE` (RFC B3).
    pub const KV_ARENA: Self = Self(
        CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE
            | CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ
            | CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE,
    );
    /// Dedicated expert landing. The initiator reads the ready word after payload writes.
    pub const EXPERT_WRITEBACK: Self = Self(
        CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE
            | CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ
            | CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE,
    );
    /// Immutable Spark Engram serving MR (`REMOTE_READ` only, RFC §1, §4b).
    pub const ENGRAM_SERVING: Self = Self(CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ);

    pub const fn from_bits(bits: u32) -> Option<Self> {
        let allowed = CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE
            | CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ
            | CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE;
        if bits == 0 || (bits & !allowed) != 0 {
            return None;
        }
        // RFC B3: Linux ib_uverbs_reg_mr requires LOCAL_WRITE whenever REMOTE_WRITE is set.
        if (bits & CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE) != 0
            && (bits & CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE) == 0
        {
            return None;
        }
        Some(Self(bits))
    }

    pub const fn bits(self) -> u32 {
        self.0
    }

    pub const fn has_local_write(self) -> bool {
        (self.0 & CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE) != 0
    }

    pub const fn has_remote_read(self) -> bool {
        (self.0 & CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ) != 0
    }

    pub const fn has_remote_write(self) -> bool {
        (self.0 & CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE) != 0
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CuteafdRemoteArenaCaps {
    pub max_qp_rd_atom: u32,
    pub max_qp_init_rd_atom: u32,
    pub max_qp_wr: u32,
    pub max_cqe: u32,
    pub active_mtu: u32,
    pub max_msg_sz: u32,
    pub max_mr_size: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CuteafdRemoteArenaQp {
    pub qpn: u32,
    pub psn: u32,
    pub mtu: u32,
    pub cap: u32,
    pub gid: [u8; 16],
    pub lid: u16,
    pub reserved: u16,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CuteafdRemoteArenaOp {
    pub local_region: u32,
    pub rkey: u32,
    pub bytes: u32,
    pub local_offset: u64,
    pub remote_offset: u64,
    pub wr_id: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CuteafdRemoteArenaWc {
    pub wr_id: u64,
    pub status: u32,
    /// Valid ONLY when `status == CUTEAFD_REMOTE_ARENA_WC_SUCCESS` (RFC B3).
    pub opcode: u32,
    pub qp_num: u32,
    pub vendor_err: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CuteafdRemoteArenaRegion {
    pub region: u32,
    pub lkey: u32,
    pub rkey: u32,
}

/// Error returned by `remote_arena_post`, preserving the exact `posted` prefix count
/// that entered the hardware SQ before `bad_wr` (RFC B3).
#[derive(Debug, Error)]
#[error("cuteafd_remote_arena_post failed after posting {posted}/{requested} WRs: {source:#}")]
pub struct RemoteArenaPostError {
    pub posted: u32,
    pub requested: u32,
    #[source]
    pub source: anyhow::Error,
}

impl NativeLibrary {
    /// Opens a RemoteArena RDMA context (device + PD + queried caps).
    pub fn remote_arena_open(
        &self,
        device: &str,
        port: u32,
        gid_index: u32,
    ) -> Result<(CuteafdRemoteArenaCaps, *mut c_void)> {
        let open_fn = self.cuteafd_remote_arena_open()?;
        let dev = CString::new(device).context("RemoteArena RDMA device name contains NUL")?;
        let mut caps = CuteafdRemoteArenaCaps::default();
        let mut ctx: *mut c_void = std::ptr::null_mut();
        // SAFETY: `dev`, `caps`, and `ctx` remain valid for the synchronous native call.
        let status = unsafe { open_fn(dev.as_ptr(), port, gid_index, &mut caps, &mut ctx) };
        self.status_to_result("cuteafd_remote_arena_open", status)?;
        ensure!(!ctx.is_null(), "cuteafd_remote_arena_open succeeded with null context");
        Ok((caps, ctx))
    }

    /// Registers a host memory range on `ctx`.
    ///
    /// # Safety
    /// `ctx` must be a live handle returned by [`Self::remote_arena_open`], and `[ptr, ptr+bytes)`
    /// must remain mapped and valid until deregistered via [`Self::remote_arena_deregister`] or
    /// [`Self::remote_arena_close`].
    pub unsafe fn remote_arena_register_host(
        &self,
        ctx: *mut c_void,
        ptr: *mut c_void,
        bytes: usize,
        access: RemoteArenaAccess,
        iova_zero: bool,
    ) -> Result<CuteafdRemoteArenaRegion> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let reg_fn = self.cuteafd_remote_arena_register_host()?;
        let (mut region, mut lkey, mut rkey) = (0u32, 0u32, 0u32);
        // SAFETY: caller upholds `ctx` and `[ptr, ptr+bytes)` lifetime; output pointers are valid.
        let status = unsafe {
            reg_fn(
                ctx,
                ptr,
                bytes,
                access.bits(),
                c_int::from(iova_zero),
                &mut region,
                &mut lkey,
                &mut rkey,
            )
        };
        self.status_to_result("cuteafd_remote_arena_register_host", status)?;
        Ok(CuteafdRemoteArenaRegion { region, lkey, rkey })
    }

    /// Registers a host-page-aligned GPUDirect dma-buf device range on `ctx`.
    ///
    /// When `relaxed_read_source` is false (RO=0), the region uses strict PCIe ordering and
    /// supports `RDMA_READ` landings and `RDMA_WRITE` sources. When true (RO=1), native
    /// restricts the region to `RDMA_WRITE` source reads only.
    ///
    /// # Safety
    /// `ctx` must be a live RemoteArena context, and `[dev_ptr, dev_ptr+bytes)` must be a live,
    /// dma-buf exportable, host-page-aligned GPU range retained until deregistered.
    pub unsafe fn remote_arena_register_device(
        &self,
        ctx: *mut c_void,
        dev_ptr: *mut c_void,
        bytes: usize,
        relaxed_read_source: bool,
    ) -> Result<(u32, u32)> {
        let _failure_boundary = memory_ledger::fault::boundary();
        let reg_fn = self.cuteafd_remote_arena_register_device()?;
        let (mut region, mut lkey) = (0u32, 0u32);
        // SAFETY: caller upholds `ctx` and device allocation lifetime; outputs are valid.
        let status = unsafe {
            reg_fn(
                ctx,
                dev_ptr,
                bytes,
                c_int::from(relaxed_read_source),
                &mut region,
                &mut lkey,
            )
        };
        self.status_to_result("cuteafd_remote_arena_register_device", status)?;
        Ok((region, lkey))
    }

    /// Deregisters a previously registered host or device region on `ctx`.
    ///
    /// # Safety
    /// `ctx` must be a live RemoteArena context and no active QP may still perform DMA on `region`.
    pub unsafe fn remote_arena_deregister(&self, ctx: *mut c_void, region: u32) -> Result<()> {
        let dereg_fn = self.cuteafd_remote_arena_deregister()?;
        // SAFETY: caller guarantees `ctx` is live and DMA on `region` has quiesced.
        let status = unsafe { dereg_fn(ctx, region) };
        self.status_to_result("cuteafd_remote_arena_deregister", status)
    }

    /// Creates an independent RC QP set (`qps` QPs sharing one CQ, SQ sized `window + 1`).
    ///
    /// # Safety
    /// `ctx` must be a live RemoteArena context that outlives the returned QP set handle.
    pub unsafe fn remote_arena_create_set(
        &self,
        ctx: *mut c_void,
        role: RemoteArenaRole,
        qps: u32,
        window: u32,
    ) -> Result<(*mut c_void, Vec<CuteafdRemoteArenaQp>)> {
        ensure!(
            qps >= 1 && qps <= CUTEAFD_REMOTE_ARENA_MAX_QPS_PER_SET,
            "RemoteArena QP count {qps} out of range 1..={CUTEAFD_REMOTE_ARENA_MAX_QPS_PER_SET}"
        );
        let create_fn = self.cuteafd_remote_arena_create_set()?;
        let mut set: *mut c_void = std::ptr::null_mut();
        let mut descriptors = vec![CuteafdRemoteArenaQp::default(); qps as usize];
        // SAFETY: `ctx` is live and `descriptors` has exact length `qps`.
        let status = unsafe {
            create_fn(
                ctx,
                role as u32,
                qps,
                window,
                &mut set,
                descriptors.as_mut_ptr(),
            )
        };
        self.status_to_result("cuteafd_remote_arena_create_set", status)?;
        ensure!(!set.is_null(), "cuteafd_remote_arena_create_set succeeded with null set");
        Ok((set, descriptors))
    }

    /// Connects one QP in `set` to `peer`, negotiating `path_mtu = min` and `depth` and
    /// verifying the resulting RTS state via `ibv_query_qp`.
    ///
    /// # Safety
    /// `set` must be a live handle returned by [`Self::remote_arena_create_set`].
    pub unsafe fn remote_arena_connect(
        &self,
        set: *mut c_void,
        qp: u32,
        peer: &CuteafdRemoteArenaQp,
        depth: u32,
    ) -> Result<()> {
        let connect_fn = self.cuteafd_remote_arena_connect()?;
        // SAFETY: `set` is live and `peer` lives through the synchronous call.
        let status = unsafe { connect_fn(set, qp, peer as *const _, depth) };
        self.status_to_result("cuteafd_remote_arena_connect", status)
    }

    /// Posts a single-opcode chain (`1..=16` WRs) on `qp`. Returns the exact `posted` prefix
    /// count even on failure (RFC B3).
    ///
    /// # Safety
    /// `set` must be a live initiator QP set; every referenced local region and remote buffer
    /// must remain valid until the posted WRs complete or the QP is drained.
    pub unsafe fn remote_arena_post(
        &self,
        set: *mut c_void,
        qp: u32,
        opcode: RemoteArenaOpcode,
        ops: &[CuteafdRemoteArenaOp],
    ) -> std::result::Result<u32, RemoteArenaPostError> {
        let requested = u32::try_from(ops.len()).unwrap_or(u32::MAX);
        if ops.is_empty() || ops.len() > CUTEAFD_REMOTE_ARENA_MAX_CHAIN {
            return Err(RemoteArenaPostError {
                posted: 0,
                requested,
                source: anyhow::anyhow!(
                    "RemoteArena post chain length {} must be in 1..={CUTEAFD_REMOTE_ARENA_MAX_CHAIN}",
                    ops.len()
                ),
            });
        }
        let post_fn = match self.cuteafd_remote_arena_post() {
            Ok(f) => f,
            Err(source) => {
                return Err(RemoteArenaPostError {
                    posted: 0,
                    requested,
                    source,
                });
            }
        };
        let mut posted: u32 = 0;
        // SAFETY: `set` is live, `ops` has length `requested`, and `posted` is writable.
        let status: CuteafdStatus = unsafe {
            post_fn(
                set,
                qp,
                opcode.as_raw(),
                ops.as_ptr(),
                requested,
                &mut posted,
            )
        };
        if status == CUTEAFD_STATUS_OK {
            Ok(posted)
        } else {
            let source = self
                .status_to_result("cuteafd_remote_arena_post", status)
                .expect_err("non-OK status must map to Err");
            Err(RemoteArenaPostError {
                posted,
                requested,
                source,
            })
        }
    }

    /// Polls up to `out.len().min(32)` completions from `set`'s shared CQ.
    ///
    /// # Safety
    /// `set` must be a live QP set handle.
    pub unsafe fn remote_arena_poll(
        &self,
        set: *mut c_void,
        out: &mut [CuteafdRemoteArenaWc],
    ) -> Result<usize> {
        if out.is_empty() {
            bail!("RemoteArena poll output slice must be non-empty");
        }
        let poll_fn = self.cuteafd_remote_arena_poll()?;
        let max = u32::try_from(out.len().min(CUTEAFD_REMOTE_ARENA_MAX_POLL))?;
        let mut count: u32 = 0;
        // SAFETY: `set` is live and `out` has capacity >= `max`.
        let status = unsafe { poll_fn(set, out.as_mut_ptr(), max, &mut count) };
        self.status_to_result("cuteafd_remote_arena_poll", status)?;
        Ok(count as usize)
    }

    /// Transitions `qp` to `IBV_QPS_ERR` and posts a signaled 0-byte drain marker (`ib_drain_sq`).
    ///
    /// # Safety
    /// `set` must be a live QP set handle.
    pub unsafe fn remote_arena_drain_qp(
        &self,
        set: *mut c_void,
        qp: u32,
        marker_wr_id: u64,
    ) -> Result<()> {
        let drain_fn = self.cuteafd_remote_arena_drain_qp()?;
        // SAFETY: `set` is live.
        let status = unsafe { drain_fn(set, qp, marker_wr_id) };
        self.status_to_result("cuteafd_remote_arena_drain_qp", status)
    }

    /// Destroys only `set` (its QPs and CQ), leaving all MRs on the parent context intact.
    ///
    /// # Safety
    /// `set` must be a live handle (or null) that is not used concurrently or after this call.
    pub unsafe fn remote_arena_destroy_set(&self, set: *mut c_void) -> Result<()> {
        let destroy_fn = self.cuteafd_remote_arena_destroy_set()?;
        // SAFETY: caller transfers exclusive ownership of `set`.
        let status = unsafe { destroy_fn(set) };
        self.status_to_result("cuteafd_remote_arena_destroy_set", status)
    }

    /// Closes `ctx` after all QP sets have been destroyed, deregistering any remaining MRs.
    ///
    /// # Safety
    /// `ctx` must be a live handle (or null) with no live QP sets and no subsequent use.
    pub unsafe fn remote_arena_close(&self, ctx: *mut c_void) -> Result<()> {
        let close_fn = self.cuteafd_remote_arena_close()?;
        // SAFETY: caller transfers exclusive ownership of `ctx`.
        let status = unsafe { close_fn(ctx) };
        self.status_to_result("cuteafd_remote_arena_close", status)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn access_flag_validation_enforces_rfc_b3() {
        assert_eq!(RemoteArenaAccess::from_bits(0), None);
        assert_eq!(
            RemoteArenaAccess::from_bits(CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE),
            None
        );
        assert_eq!(
            RemoteArenaAccess::from_bits(
                CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ
                    | CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE
            ),
            None
        );
        assert_eq!(
            RemoteArenaAccess::from_bits(1 << 8),
            None
        );
        assert_eq!(
            RemoteArenaAccess::from_bits(CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ),
            Some(RemoteArenaAccess::ENGRAM_SERVING)
        );
        assert_eq!(
            RemoteArenaAccess::from_bits(
                CUTEAFD_REMOTE_ARENA_ACCESS_LOCAL_WRITE
                    | CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_READ
                    | CUTEAFD_REMOTE_ARENA_ACCESS_REMOTE_WRITE
            ),
            Some(RemoteArenaAccess::KV_ARENA)
        );
        assert!(RemoteArenaAccess::KV_ARENA.has_local_write());
        assert!(RemoteArenaAccess::KV_ARENA.has_remote_read());
        assert!(RemoteArenaAccess::KV_ARENA.has_remote_write());
        assert!(!RemoteArenaAccess::ENGRAM_SERVING.has_remote_write());
    }

    #[test]
    fn ffi_struct_layouts_match_c_abi() {
        // Explicit repr(C) size/alignment checks matching cuteafd_remote_arena.h.
        assert_eq!(size_of::<CuteafdRemoteArenaCaps>(), 32);
        assert_eq!(align_of::<CuteafdRemoteArenaCaps>(), 8);
        assert_eq!(size_of::<CuteafdRemoteArenaQp>(), 36);
        assert_eq!(align_of::<CuteafdRemoteArenaQp>(), 4);
        assert_eq!(std::mem::offset_of!(CuteafdRemoteArenaQp, gid), 16);
        assert_eq!(std::mem::offset_of!(CuteafdRemoteArenaQp, lid), 32);
        assert_eq!(std::mem::offset_of!(CuteafdRemoteArenaQp, reserved), 34);
        assert_eq!(size_of::<CuteafdRemoteArenaOp>(), 40);
        assert_eq!(align_of::<CuteafdRemoteArenaOp>(), 8);
        assert_eq!(size_of::<CuteafdRemoteArenaWc>(), 24);
        assert_eq!(align_of::<CuteafdRemoteArenaWc>(), 8);
    }

    #[test]
    fn native_dso_resolves_and_validates_all_remote_arena_ffi_exports() {
        let Ok(path) = std::env::var("CUTEAFD_REMOTE_ARENA_NATIVE_LIB")
            .or_else(|_| std::env::var("CUTEAFD_NATIVE_LIB"))
        else {
            return;
        };
        // SAFETY: `CUTEAFD_NATIVE_LIB` points to a freshly built `libcuteafd_native.so`.
        let lib = unsafe { NativeLibrary::load(&path) }.expect("load libcuteafd_native.so");

        // All 11 Appendix A symbols must resolve cleanly and enforce fail-closed validation.
        assert!(lib.remote_arena_open("", 1, 0).is_err());
        assert!(lib
            .remote_arena_open("mlx5_nonexistent_test_dev", 1, 0)
            .is_err());
        // SAFETY: null handles exercise native null-argument checks without touching hardware.
        unsafe {
            assert!(lib
                .remote_arena_register_host(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    4096,
                    RemoteArenaAccess::KV_ARENA,
                    true,
                )
                .is_err());
            assert!(lib
                .remote_arena_register_device(
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    4096,
                    false,
                )
                .is_err());
            assert!(lib.remote_arena_deregister(std::ptr::null_mut(), 0).is_err());
            assert!(lib
                .remote_arena_create_set(std::ptr::null_mut(), RemoteArenaRole::Initiator, 4, 256)
                .is_err());
            let peer = CuteafdRemoteArenaQp::default();
            assert!(lib
                .remote_arena_connect(std::ptr::null_mut(), 0, &peer, 1)
                .is_err());
            let op = CuteafdRemoteArenaOp::default();
            let post_err = lib
                .remote_arena_post(
                    std::ptr::null_mut(),
                    0,
                    RemoteArenaOpcode::Read,
                    &[op],
                )
                .expect_err("null set post must fail");
            assert_eq!(post_err.posted, 0);
            assert_eq!(post_err.requested, 1);
            let mut wc = [CuteafdRemoteArenaWc::default(); 4];
            assert!(lib
                .remote_arena_poll(std::ptr::null_mut(), &mut wc)
                .is_err());
            assert!(lib
                .remote_arena_drain_qp(std::ptr::null_mut(), 0, 1)
                .is_err());
            assert!(lib.remote_arena_destroy_set(std::ptr::null_mut()).is_ok());
            assert!(lib.remote_arena_close(std::ptr::null_mut()).is_ok());
        }
    }
}
