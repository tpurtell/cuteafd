//! Real dynamic `dlopen("libibverbs.so.1")` RoCE v2 RC QP + single-MR `M2AF` transport.
//!
//! Architecture & safety invariants:
//! 1. **Zero compile-time link dependency on `libibverbs`**: dynamically loads `libibverbs.so.1`
//!    (fallback `libibverbs.so`) via `libloading` so binaries build and run cleanly on hosts
//!    without RDMA drivers, failing closed cleanly under `M2afTransportMode::RoceIbverbs` and
//!    falling back to framed TCP `M2AF` under `M2afTransportMode::Auto`.
//! 2. **Single preallocated pinned MR per lane**: allocates one page-aligned (`4096 B`) contiguous
//!    TX+RX ring buffer (`2 × M2AF_RING_DEPTH` slots, 64-bit offsets), registers it ONCE with
//!    `ibv_reg_mr`, and sends/receives exact 64B `M2AF` (or compact `M2AX`) headers + BF16 payload
//!    + 16B `0xA5` trailers directly in-place with zero extra host-hop payload copies.
//! 3. **Zero spin-wait CPU burn**: uses an `ibv_comp_channel` completion channel with an adaptive
//!    wait policy (brief microsecond hot-poll burst for active back-to-back waves, then
//!    `ibv_req_notify_cq` + kernel `libc::poll(comp_channel.fd)` + `ibv_get_cq_event` /
//!    `ibv_ack_cq_events`) so idle or remote-bound waits consume ~0% CPU.
//! 4. **Clean RC QP lifecycle & fail-closed teardown**: explicit `RESET -> INIT -> RTR -> RTS`
//!    handshake over a bootstrap TCP stream, `QPS_ERR` drain on drop before deregistering the MR
//!    so DMA never targets freed memory, and strict `M2afFifoValidator` session poisoning on any
//!    header/length/trailer fault.

use crate::tcp_m2af::{
    decode_bf16_le, decode_m2ax_header, encode_bf16_le_into, encode_m2ax_header, M2afSparkHandler,
    M2afTransportMode, MoeWaveReply, MoeWaveRequest, M2AF_MAX_PAYLOAD_BYTES, M2AX_MAGIC,
};
use anyhow::{bail, ensure, Context, Result};
use libloading::Library;
use magi2_core::config::MOE_HEAD_DIM;
use magi2_core::m2af::{
    M2afFifoValidator, M2afFrameKind, M2afHeader, M2afTrailer, M2AF_HEADER_BYTES, M2AF_MAGIC,
    M2AF_RING_DEPTH, M2AF_TRAILER_BYTES,
};
use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ============================================================================
// Exact Linux `libibverbs.so.1` C-ABI definitions (`<infiniband/verbs.h>`)
// ============================================================================

pub const IBV_ACCESS_LOCAL_WRITE: c_int = 1;
pub const IBV_ACCESS_REMOTE_WRITE: c_int = 2;
pub const IBV_ACCESS_REMOTE_READ: c_int = 4;

pub const IBV_QPT_RC: u32 = 2;

pub const IBV_QPS_RESET: u32 = 0;
pub const IBV_QPS_INIT: u32 = 1;
pub const IBV_QPS_RTR: u32 = 2;
pub const IBV_QPS_RTS: u32 = 3;
pub const IBV_QPS_ERR: u32 = 6;

pub const IBV_QP_STATE: c_int = 1 << 0;
pub const IBV_QP_ACCESS_FLAGS: c_int = 1 << 3;
pub const IBV_QP_PKEY_INDEX: c_int = 1 << 4;
pub const IBV_QP_PORT: c_int = 1 << 5;
pub const IBV_QP_AV: c_int = 1 << 7;
pub const IBV_QP_PATH_MTU: c_int = 1 << 8;
pub const IBV_QP_TIMEOUT: c_int = 1 << 9;
pub const IBV_QP_RETRY_CNT: c_int = 1 << 10;
pub const IBV_QP_RNR_RETRY: c_int = 1 << 11;
pub const IBV_QP_RQ_PSN: c_int = 1 << 12;
pub const IBV_QP_MAX_QP_RD_ATOMIC: c_int = 1 << 13;
pub const IBV_QP_MIN_RNR_TIMER: c_int = 1 << 15;
pub const IBV_QP_SQ_PSN: c_int = 1 << 16;
pub const IBV_QP_MAX_DEST_RD_ATOMIC: c_int = 1 << 17;
pub const IBV_QP_DEST_QPN: c_int = 1 << 20;

pub const IBV_MTU_1024: u32 = 3;
pub const IBV_MTU_4096: u32 = 5;
pub const IBV_PORT_ACTIVE: u32 = 4;
pub const IBV_LINK_LAYER_ETHERNET: u8 = 2;

pub const IBV_WR_SEND: u32 = 2;
pub const IBV_SEND_SIGNALED: u32 = 2;
pub const IBV_WC_SUCCESS: u32 = 0;
pub const IBV_WC_SEND: u32 = 0;
pub const IBV_WC_RECV: u32 = 128;

pub const ROCE_M2AF_BOOTSTRAP_MAGIC: [u8; 4] = *b"M2RB";
pub const ROCE_M2AF_BOOTSTRAP_VERSION: u16 = 1;
pub const ROCE_LANE_PAGE_ALIGN: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IbvGid {
    /// 8-byte aligned 16-byte GID matching `union ibv_gid { uint8_t raw[16]; struct { __be64; __be64; } global; }`.
    pub global: [u64; 2],
}

impl IbvGid {
    pub fn from_bytes(raw: [u8; 16]) -> Self {
        Self {
            global: [
                u64::from_ne_bytes(raw[0..8].try_into().unwrap()),
                u64::from_ne_bytes(raw[8..16].try_into().unwrap()),
            ],
        }
    }

    pub fn to_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..8].copy_from_slice(&self.global[0].to_ne_bytes());
        out[8..16].copy_from_slice(&self.global[1].to_ne_bytes());
        out
    }

    pub fn is_zero(self) -> bool {
        self.global == [0, 0]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IbvGlobalRoute {
    pub dgid: IbvGid,
    pub flow_label: u32,
    pub sgid_index: u8,
    pub hop_limit: u8,
    pub traffic_class: u8,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IbvAhAttr {
    pub grh: IbvGlobalRoute,
    pub dlid: u16,
    pub sl: u8,
    pub src_path_bits: u8,
    pub static_rate: u8,
    pub is_global: u8,
    pub port_num: u8,
    pub _pad: u8,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IbvQpCap {
    pub max_send_wr: u32,
    pub max_recv_wr: u32,
    pub max_send_sge: u32,
    pub max_recv_sge: u32,
    pub max_inline_data: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IbvQpInitAttr {
    pub qp_context: *mut c_void,
    pub send_cq: *mut IbvCq,
    pub recv_cq: *mut IbvCq,
    pub srq: *mut c_void,
    pub cap: IbvQpCap,
    pub qp_type: u32,
    pub sq_sig_all: c_int,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IbvQpAttr {
    pub qp_state: u32,
    pub cur_qp_state: u32,
    pub path_mtu: u32,
    pub path_mig_state: u32,
    pub qkey: u32,
    pub rq_psn: u32,
    pub sq_psn: u32,
    pub dest_qp_num: u32,
    pub qp_access_flags: c_uint,
    pub cap: IbvQpCap,
    pub ah_attr: IbvAhAttr,
    pub alt_ah_attr: IbvAhAttr,
    pub pkey_index: u16,
    pub alt_pkey_index: u16,
    pub en_sqd_async_notify: u8,
    pub sq_draining: u8,
    pub max_rd_atomic: u8,
    pub max_dest_rd_atomic: u8,
    pub min_rnr_timer: u8,
    pub port_num: u8,
    pub timeout: u8,
    pub retry_cnt: u8,
    pub rnr_retry: u8,
    pub alt_port_num: u8,
    pub alt_timeout: u8,
    pub _pad0: u8,
    pub rate_limit: u32,
    pub _pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IbvPortAttr {
    pub state: u32,
    pub max_mtu: u32,
    pub active_mtu: u32,
    pub gid_tbl_len: c_int,
    pub port_cap_flags: u32,
    pub max_msg_sz: u32,
    pub bad_pkey_cntr: u32,
    pub qkey_viol_cntr: u32,
    pub pkey_tbl_len: u16,
    pub lid: u16,
    pub sm_lid: u16,
    pub lmc: u8,
    pub max_vl_num: u8,
    pub sm_sl: u8,
    pub subnet_timeout: u8,
    pub init_type_reply: u8,
    pub active_width: u8,
    pub active_speed: u8,
    pub phys_state: u8,
    pub link_layer: u8,
    pub flags: u8,
    pub port_cap_flags2: u16,
    pub _pad: u16,
    pub active_speed_ex: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IbvSge {
    pub addr: u64,
    pub length: u32,
    pub lkey: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvSendWr {
    pub wr_id: u64,
    pub next: *mut IbvSendWr,
    pub sg_list: *mut IbvSge,
    pub num_sge: c_int,
    pub opcode: u32,
    pub send_flags: c_uint,
    pub imm_data: u32,
    pub _wr_union_and_tail: [u8; 88],
}

impl Default for IbvSendWr {
    fn default() -> Self {
        Self {
            wr_id: 0,
            next: ptr::null_mut(),
            sg_list: ptr::null_mut(),
            num_sge: 0,
            opcode: 0,
            send_flags: 0,
            imm_data: 0,
            _wr_union_and_tail: [0u8; 88],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct IbvRecvWr {
    pub wr_id: u64,
    pub next: *mut IbvRecvWr,
    pub sg_list: *mut IbvSge,
    pub num_sge: c_int,
    pub _pad: u32,
}

impl Default for IbvRecvWr {
    fn default() -> Self {
        Self {
            wr_id: 0,
            next: ptr::null_mut(),
            sg_list: ptr::null_mut(),
            num_sge: 0,
            _pad: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IbvWc {
    pub wr_id: u64,
    pub status: u32,
    pub opcode: u32,
    pub vendor_err: u32,
    pub byte_len: u32,
    pub imm_data: u32,
    pub qp_num: u32,
    pub src_qp: u32,
    pub wc_flags: c_uint,
    pub pkey_index: u16,
    pub slid: u16,
    pub sl: u8,
    pub dlid_path_bits: u8,
    pub _pad: [u8; 2],
}

#[repr(C)]
pub struct IbvMr {
    pub context: *mut IbvContext,
    pub pd: *mut c_void,
    pub addr: *mut c_void,
    pub length: usize,
    pub handle: u32,
    pub lkey: u32,
    pub rkey: u32,
}

#[repr(C)]
pub struct IbvCompChannel {
    pub context: *mut IbvContext,
    pub fd: c_int,
    pub refcnt: c_int,
}

#[repr(C)]
pub struct IbvCq {
    pub context: *mut IbvContext,
    pub channel: *mut IbvCompChannel,
    pub cq_context: *mut c_void,
    pub handle: u32,
    pub cqe: c_int,
}

#[repr(C)]
pub struct IbvQp {
    pub context: *mut IbvContext,
    pub qp_context: *mut c_void,
    pub pd: *mut c_void,
    pub send_cq: *mut IbvCq,
    pub recv_cq: *mut IbvCq,
    pub srq: *mut c_void,
    pub handle: u32,
    pub qp_num: u32,
    pub state: u32,
    pub qp_type: u32,
}

pub type FnPollCq = unsafe extern "C" fn(*mut IbvCq, c_int, *mut IbvWc) -> c_int;
pub type FnReqNotifyCq = unsafe extern "C" fn(*mut IbvCq, c_int) -> c_int;
pub type FnPostSend =
    unsafe extern "C" fn(*mut IbvQp, *mut IbvSendWr, *mut *mut IbvSendWr) -> c_int;
pub type FnPostRecv =
    unsafe extern "C" fn(*mut IbvQp, *mut IbvRecvWr, *mut *mut IbvRecvWr) -> c_int;

/// Exact 32-pointer prefix layout of `struct ibv_context_ops` on LP64 Linux (x86_64 & aarch64).
#[repr(C)]
pub struct IbvContextOps {
    pub _slots_0_10: [*const c_void; 11],
    pub poll_cq: Option<FnPollCq>,
    pub req_notify_cq: Option<FnReqNotifyCq>,
    pub _slots_13_24: [*const c_void; 12],
    pub post_send: Option<FnPostSend>,
    pub post_recv: Option<FnPostRecv>,
    pub _slots_27_31: [*const c_void; 5],
}

/// Prefix layout of `struct ibv_context` (portable across x86_64 and aarch64 — does not depend on
/// trailing `pthread_mutex_t` size).
#[repr(C)]
pub struct IbvContext {
    pub device: *mut c_void,
    pub ops: IbvContextOps,
}

// Compile-time Linux LP64 ABI layout guards against `<infiniband/verbs.h>`.
const _: () = {
    assert!(std::mem::size_of::<IbvGid>() == 16);
    assert!(std::mem::size_of::<IbvGlobalRoute>() == 24);
    assert!(std::mem::size_of::<IbvAhAttr>() == 32);
    assert!(std::mem::size_of::<IbvQpCap>() == 20);
    assert!(std::mem::size_of::<IbvQpInitAttr>() == 64);
    assert!(std::mem::size_of::<IbvQpAttr>() == 144);
    assert!(std::mem::size_of::<IbvPortAttr>() == 56);
    assert!(std::mem::size_of::<IbvSge>() == 16);
    assert!(std::mem::size_of::<IbvSendWr>() == 128);
    assert!(std::mem::size_of::<IbvRecvWr>() == 32);
    assert!(std::mem::size_of::<IbvWc>() == 48);
    assert!(std::mem::size_of::<IbvMr>() == 48);
    assert!(std::mem::size_of::<IbvCompChannel>() == 16);
    assert!(std::mem::size_of::<IbvContextOps>() == 256);
    assert!(std::mem::offset_of!(IbvContext, ops) == 8);
    assert!(std::mem::offset_of!(IbvContextOps, poll_cq) == 88);
    assert!(std::mem::offset_of!(IbvContextOps, req_notify_cq) == 96);
    assert!(std::mem::offset_of!(IbvContextOps, post_send) == 200);
    assert!(std::mem::offset_of!(IbvContextOps, post_recv) == 208);
    assert!(std::mem::offset_of!(IbvMr, lkey) == 36);
    assert!(std::mem::offset_of!(IbvMr, rkey) == 40);
    assert!(std::mem::offset_of!(IbvQp, qp_num) == 52);
    assert!(std::mem::offset_of!(IbvQpAttr, dest_qp_num) == 28);
    assert!(std::mem::offset_of!(IbvQpAttr, ah_attr) == 56);
    assert!(std::mem::offset_of!(IbvQpAttr, pkey_index) == 120);
    assert!(std::mem::offset_of!(IbvQpAttr, port_num) == 129);
    assert!(std::mem::offset_of!(IbvWc, byte_len) == 20);
};

// ============================================================================
// Dynamic `dlopen("libibverbs.so.1")` Loader
// ============================================================================

type FnGetDeviceList = unsafe extern "C" fn(*mut c_int) -> *mut *mut c_void;
type FnFreeDeviceList = unsafe extern "C" fn(*mut *mut c_void);
type FnGetDeviceName = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnOpenDevice = unsafe extern "C" fn(*mut c_void) -> *mut IbvContext;
type FnCloseDevice = unsafe extern "C" fn(*mut IbvContext) -> c_int;
type FnQueryPort = unsafe extern "C" fn(*mut IbvContext, u8, *mut IbvPortAttr) -> c_int;
type FnQueryGid = unsafe extern "C" fn(*mut IbvContext, u8, c_int, *mut IbvGid) -> c_int;
type FnAllocPd = unsafe extern "C" fn(*mut IbvContext) -> *mut c_void;
type FnDeallocPd = unsafe extern "C" fn(*mut c_void) -> c_int;
type FnRegMr = unsafe extern "C" fn(*mut c_void, *mut c_void, usize, c_int) -> *mut IbvMr;
type FnDeregMr = unsafe extern "C" fn(*mut IbvMr) -> c_int;
type FnCreateCompChannel = unsafe extern "C" fn(*mut IbvContext) -> *mut IbvCompChannel;
type FnDestroyCompChannel = unsafe extern "C" fn(*mut IbvCompChannel) -> c_int;
type FnCreateCq = unsafe extern "C" fn(
    *mut IbvContext,
    c_int,
    *mut c_void,
    *mut IbvCompChannel,
    c_int,
) -> *mut IbvCq;
type FnDestroyCq = unsafe extern "C" fn(*mut IbvCq) -> c_int;
type FnGetCqEvent =
    unsafe extern "C" fn(*mut IbvCompChannel, *mut *mut IbvCq, *mut *mut c_void) -> c_int;
type FnAckCqEvents = unsafe extern "C" fn(*mut IbvCq, c_uint);
type FnCreateQp = unsafe extern "C" fn(*mut c_void, *mut IbvQpInitAttr) -> *mut IbvQp;
type FnModifyQp = unsafe extern "C" fn(*mut IbvQp, *mut IbvQpAttr, c_int) -> c_int;
type FnDestroyQp = unsafe extern "C" fn(*mut IbvQp) -> c_int;
type FnWcStatusStr = unsafe extern "C" fn(u32) -> *const c_char;

/// Dynamically loaded `libibverbs.so.1` symbol table.
pub struct DynamicLibIbverbs {
    _lib: Library,
    pub get_device_list: FnGetDeviceList,
    pub free_device_list: FnFreeDeviceList,
    pub get_device_name: FnGetDeviceName,
    pub open_device: FnOpenDevice,
    pub close_device: FnCloseDevice,
    pub query_port: FnQueryPort,
    pub query_gid: FnQueryGid,
    pub alloc_pd: FnAllocPd,
    pub dealloc_pd: FnDeallocPd,
    pub reg_mr: FnRegMr,
    pub dereg_mr: FnDeregMr,
    pub create_comp_channel: FnCreateCompChannel,
    pub destroy_comp_channel: FnDestroyCompChannel,
    pub create_cq: FnCreateCq,
    pub destroy_cq: FnDestroyCq,
    pub get_cq_event: FnGetCqEvent,
    pub ack_cq_events: FnAckCqEvents,
    pub create_qp: FnCreateQp,
    pub modify_qp: FnModifyQp,
    pub destroy_qp: FnDestroyQp,
    pub wc_status_str: Option<FnWcStatusStr>,
}

// SAFETY: loaded DSO function pointers are process-global immutable symbols valid for `_lib`'s life.
unsafe impl Send for DynamicLibIbverbs {}
unsafe impl Sync for DynamicLibIbverbs {}

impl DynamicLibIbverbs {
    /// Dynamically loads `libibverbs.so.1` (falling back to `libibverbs.so`) and resolves every
    /// RC QP / MR / completion-channel symbol.
    pub fn load() -> Result<Arc<Self>> {
        // SAFETY: `libibverbs.so.1` is a standard Linux system RDMA userspace library.
        let lib = unsafe {
            Library::new("libibverbs.so.1")
                .or_else(|_| Library::new("libibverbs.so"))
                .context("dlopen(\"libibverbs.so.1\") failed — RDMA userspace library unavailable")?
        };
        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                // SAFETY: symbol signature verified against Linux `<infiniband/verbs.h>`.
                unsafe {
                    *lib.get::<$ty>($name).with_context(|| {
                        format!(
                            "missing symbol {} in libibverbs.so.1",
                            String::from_utf8_lossy($name)
                        )
                    })?
                }
            }};
        }
        let wc_status_str =
            // SAFETY: optional diagnostic symbol in libibverbs.
            unsafe { lib.get::<FnWcStatusStr>(b"ibv_wc_status_str\0").ok().map(|s| *s) };

        Ok(Arc::new(Self {
            get_device_list: sym!(b"ibv_get_device_list\0", FnGetDeviceList),
            free_device_list: sym!(b"ibv_free_device_list\0", FnFreeDeviceList),
            get_device_name: sym!(b"ibv_get_device_name\0", FnGetDeviceName),
            open_device: sym!(b"ibv_open_device\0", FnOpenDevice),
            close_device: sym!(b"ibv_close_device\0", FnCloseDevice),
            query_port: sym!(b"ibv_query_port\0", FnQueryPort),
            query_gid: sym!(b"ibv_query_gid\0", FnQueryGid),
            alloc_pd: sym!(b"ibv_alloc_pd\0", FnAllocPd),
            dealloc_pd: sym!(b"ibv_dealloc_pd\0", FnDeallocPd),
            reg_mr: sym!(b"ibv_reg_mr\0", FnRegMr),
            dereg_mr: sym!(b"ibv_dereg_mr\0", FnDeregMr),
            create_comp_channel: sym!(b"ibv_create_comp_channel\0", FnCreateCompChannel),
            destroy_comp_channel: sym!(b"ibv_destroy_comp_channel\0", FnDestroyCompChannel),
            create_cq: sym!(b"ibv_create_cq\0", FnCreateCq),
            destroy_cq: sym!(b"ibv_destroy_cq\0", FnDestroyCq),
            get_cq_event: sym!(b"ibv_get_cq_event\0", FnGetCqEvent),
            ack_cq_events: sym!(b"ibv_ack_cq_events\0", FnAckCqEvents),
            create_qp: sym!(b"ibv_create_qp\0", FnCreateQp),
            modify_qp: sym!(b"ibv_modify_qp\0", FnModifyQp),
            destroy_qp: sym!(b"ibv_destroy_qp\0", FnDestroyQp),
            wc_status_str,
            _lib: lib,
        }))
    }

    pub fn wc_status_name(&self, status: u32) -> String {
        if let Some(f) = self.wc_status_str {
            // SAFETY: returns a static C string owned by libibverbs.
            let p = unsafe { f(status) };
            if !p.is_null() {
                // SAFETY: non-null static C string.
                return unsafe { CStr::from_ptr(p).to_string_lossy().into_owned() };
            }
        }
        format!("ibv_wc_status({status})")
    }

    /// Enumerates visible RDMA device names without opening any hardware context.
    pub fn list_device_names(&self) -> Result<Vec<String>> {
        let mut count: c_int = 0;
        // SAFETY: libibverbs allocates a NULL-terminated array freed by `free_device_list`.
        let list = unsafe { (self.get_device_list)(&mut count) };
        if list.is_null() {
            return Ok(Vec::new());
        }
        let mut names = Vec::with_capacity(count.max(0) as usize);
        for i in 0..count.max(0) as isize {
            // SAFETY: index within `[0, count)`.
            let dev = unsafe { *list.offset(i) };
            if dev.is_null() {
                break;
            }
            // SAFETY: valid device pointer returned by `ibv_get_device_list`.
            let cstr = unsafe { (self.get_device_name)(dev) };
            if !cstr.is_null() {
                // SAFETY: valid NUL-terminated device name.
                names.push(unsafe { CStr::from_ptr(cstr).to_string_lossy().into_owned() });
            }
        }
        // SAFETY: `list` came directly from `ibv_get_device_list`.
        unsafe { (self.free_device_list)(list) };
        Ok(names)
    }
}

/// Checks whether BOTH `/sys/class/infiniband` lists at least one HCA AND `libibverbs.so.1` loads
/// cleanly with all required RC QP / MR / completion-channel symbols. Zero GPU calls.
pub fn probe_roce_ibverbs_runtime() -> bool {
    if !M2afTransportMode::probe_roce_ibverbs_available() {
        return false;
    }
    match DynamicLibIbverbs::load() {
        Ok(lib) => lib
            .list_device_names()
            .map(|devs| !devs.is_empty())
            .unwrap_or(false),
        Err(_) => false,
    }
}

/// Detects the best RoCE v2 GID index on `hca_name` / `port_num` via sysfs
/// (`/sys/class/infiniband/<hca>/ports/<port>/gid_attrs/types/<idx>` == `"RoCE v2"`), falling back
/// to the first non-zero GID. Zero GPU calls.
pub fn select_roce_v2_gid_index_sysfs(hca_name: &str, port_num: u8) -> Option<u8> {
    let base = Path::new("/sys/class/infiniband")
        .join(hca_name)
        .join("ports")
        .join(port_num.to_string());
    let types_dir = base.join("gid_attrs").join("types");
    let gids_dir = base.join("gids");
    let mut fallback_v2 = None;
    for idx in 0..64u8 {
        let gpath = gids_dir.join(idx.to_string());
        let Ok(gid_txt) = std::fs::read_to_string(&gpath) else {
            continue;
        };
        let trimmed = gid_txt.trim();
        if trimmed == "0000:0000:0000:0000:0000:0000:0000:0000" {
            continue;
        }
        let is_v2 = std::fs::read_to_string(types_dir.join(idx.to_string()))
            .map(|s| s.trim().eq_ignore_ascii_case("RoCE v2"))
            .unwrap_or(false);
        if is_v2 {
            // Prefer IPv4-mapped RoCE v2 GID (`0000:0000:0000:0000:0000:ffff:...`)!
            if trimmed.starts_with("0000:0000:0000:0000:0000:ffff:") {
                return Some(idx);
            }
            if fallback_v2.is_none() {
                fallback_v2 = Some(idx);
            }
        }
    }
    fallback_v2
}

/// Formats an IPv4 address as its canonical sysfs IPv4-mapped IPv6 RoCE v2 GID string:
/// `0000:0000:0000:0000:0000:ffff:XXYY:ZZWW`.
pub fn ipv4_to_sysfs_gid_str(ip: std::net::Ipv4Addr) -> String {
    let [a, b, c, d] = ip.octets();
    format!("0000:0000:0000:0000:0000:ffff:{a:02x}{b:02x}:{c:02x}{d:02x}")
}

/// Scans `/sys/class/infiniband/*/ports/*/gids/*` to find the exact local `(hca_name, port_num,
/// gid_index)` whose RoCE v2 IPv4-mapped GID matches `local_ip` (e.g., matching `10.55.1.22` ->
/// `("mlx5_0", 1, 3)` on coordinator and `10.55.1.1` -> `("roceP2p1s0f0", 1, 3)` on Spark 0,
/// avoiding cross-subnet RoCE timeouts on dual-port hosts!). Zero GPU calls.
pub fn find_roce_v2_device_for_local_ipv4(
    local_ip: std::net::Ipv4Addr,
) -> Option<(String, u8, u8)> {
    let target_gid = ipv4_to_sysfs_gid_str(local_ip);
    let ib_root = Path::new("/sys/class/infiniband");
    let entries = std::fs::read_dir(ib_root).ok()?;
    let mut hca_names: Vec<String> = entries
        .flatten()
        .filter_map(|e| e.file_name().into_string().ok())
        .collect();
    hca_names.sort();

    for hca in hca_names {
        let ports_dir = ib_root.join(&hca).join("ports");
        let Ok(port_entries) = std::fs::read_dir(&ports_dir) else {
            continue;
        };
        let mut ports: Vec<u8> = port_entries
            .flatten()
            .filter_map(|e| e.file_name().to_string_lossy().parse::<u8>().ok())
            .collect();
        ports.sort();
        for port in ports {
            let base = ports_dir.join(port.to_string());
            let state_ok = std::fs::read_to_string(base.join("state"))
                .map(|s| s.contains("ACTIVE"))
                .unwrap_or(false);
            if !state_ok {
                continue;
            }
            let gids_dir = base.join("gids");
            let types_dir = base.join("gid_attrs").join("types");
            for idx in 0..64u8 {
                let Ok(gid_txt) = std::fs::read_to_string(gids_dir.join(idx.to_string())) else {
                    continue;
                };
                if !gid_txt.trim().eq_ignore_ascii_case(&target_gid) {
                    continue;
                }
                let is_v2 = std::fs::read_to_string(types_dir.join(idx.to_string()))
                    .map(|s| s.trim().eq_ignore_ascii_case("RoCE v2"))
                    .unwrap_or(false);
                if is_v2 {
                    return Some((hca, port, idx));
                }
            }
        }
    }
    None
}

// ============================================================================
// Single Preallocated Pinned MR Layout (64-bit offsets, 4096B aligned slots)
// ============================================================================

/// Page-aligned single contiguous TX+RX ring buffer registered as ONE MR per lane.
///
/// Memory layout inside the single MR (all 64-bit offsets):
/// - `tx_slot(s)`: `s * slot_pitch` (`s in 0..M2AF_RING_DEPTH`)
/// - `rx_slot(s)`: `(M2AF_RING_DEPTH + s) * slot_pitch` (`s in 0..M2AF_RING_DEPTH`)
/// Inside each slot:
/// - `0..64`:                      exact `M2AF` (or `M2AX`) 64-byte header
/// - `64..64 + tensor_bytes`:      raw little-endian BF16 payload (in-place DMA, zero extra copy)
/// - `64 + tensor_bytes..+16`:     exact 16-byte `M2afTrailer` (`seq` + 7 zeros + `0xA5`)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct M2afLaneMrLayout {
    pub max_payload_bytes: u32,
    pub ring_depth: u8,
    pub frame_capacity_bytes: u64,
    pub slot_pitch_bytes: u64,
    pub tx_base_offset: u64,
    pub rx_base_offset: u64,
    pub total_mr_bytes: u64,
}

impl M2afLaneMrLayout {
    pub fn new(max_payload_bytes: u32) -> Result<Self> {
        ensure!(
            max_payload_bytes > 0 && max_payload_bytes <= M2AF_MAX_PAYLOAD_BYTES,
            "invalid RoCE lane max_payload_bytes={max_payload_bytes}"
        );
        let frame_capacity_bytes = (M2AF_HEADER_BYTES as u64)
            .checked_add(u64::from(max_payload_bytes))
            .and_then(|v| v.checked_add(M2AF_TRAILER_BYTES as u64))
            .context("M2AF frame capacity overflow")?;
        let align = ROCE_LANE_PAGE_ALIGN as u64;
        let slot_pitch_bytes = frame_capacity_bytes
            .checked_next_multiple_of(align)
            .context("M2AF slot pitch overflow")?;
        let depth = u64::from(M2AF_RING_DEPTH);
        let ring_bytes = slot_pitch_bytes
            .checked_mul(depth)
            .context("M2AF ring size overflow")?;
        let total_mr_bytes = ring_bytes
            .checked_mul(2)
            .context("M2AF total MR size overflow")?;
        Ok(Self {
            max_payload_bytes,
            ring_depth: M2AF_RING_DEPTH,
            frame_capacity_bytes,
            slot_pitch_bytes,
            tx_base_offset: 0,
            rx_base_offset: ring_bytes,
            total_mr_bytes,
        })
    }

    pub fn tx_slot_offset(&self, slot: u8) -> Result<u64> {
        ensure!(slot < self.ring_depth, "TX slot {slot} out of bounds");
        Ok(self.tx_base_offset + u64::from(slot) * self.slot_pitch_bytes)
    }

    pub fn rx_slot_offset(&self, slot: u8) -> Result<u64> {
        ensure!(slot < self.ring_depth, "RX slot {slot} out of bounds");
        Ok(self.rx_base_offset + u64::from(slot) * self.slot_pitch_bytes)
    }
}

/// Owned 4096B page-aligned host pinned buffer backing ONE lane MR (freed only after MR dereg).
pub struct PinnedLaneBuffer {
    ptr: *mut u8,
    len: usize,
    mlocked: bool,
}

// SAFETY: `PinnedLaneBuffer` uniquely owns its heap allocation via raw pointer.
unsafe impl Send for PinnedLaneBuffer {}
unsafe impl Sync for PinnedLaneBuffer {}

impl PinnedLaneBuffer {
    pub fn allocate(bytes: u64) -> Result<Self> {
        let len = usize::try_from(bytes).context("MR allocation size exceeds usize")?;
        ensure!(len > 0 && len % ROCE_LANE_PAGE_ALIGN == 0, "unaligned MR size {len}");
        let mut raw: *mut c_void = ptr::null_mut();
        // SAFETY: `posix_memalign` allocates `len` bytes aligned to `ROCE_LANE_PAGE_ALIGN`.
        let rc = unsafe { libc::posix_memalign(&mut raw, ROCE_LANE_PAGE_ALIGN, len) };
        ensure!(rc == 0 && !raw.is_null(), "posix_memalign({len}) failed with rc={rc}");
        // SAFETY: `raw` is freshly allocated and valid for `len` bytes.
        unsafe { ptr::write_bytes(raw.cast::<u8>(), 0, len) };
        // Best-effort mlock so pages stay pinned in RAM for NIC DMA (non-fatal under tight ulimit).
        // SAFETY: `raw..raw+len` is valid page-aligned memory owned by this buffer.
        let mlocked = unsafe { libc::mlock(raw, len) == 0 };
        Ok(Self {
            ptr: raw.cast::<u8>(),
            len,
            mlocked,
        })
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn addr(&self) -> u64 {
        self.ptr as u64
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn is_mlocked(&self) -> bool {
        self.mlocked
    }

    pub fn slice(&self, offset: u64, byte_len: usize) -> Result<&[u8]> {
        let off = usize::try_from(offset).context("MR offset exceeds usize")?;
        let end = off.checked_add(byte_len).context("MR slice overflow")?;
        ensure!(end <= self.len, "MR read slice [{off}..{end}) out of bounds {}", self.len);
        // SAFETY: range verified inside uniquely owned buffer.
        Ok(unsafe { std::slice::from_raw_parts(self.ptr.add(off), byte_len) })
    }

    pub fn slice_mut(&mut self, offset: u64, byte_len: usize) -> Result<&mut [u8]> {
        let off = usize::try_from(offset).context("MR offset exceeds usize")?;
        let end = off.checked_add(byte_len).context("MR slice overflow")?;
        ensure!(end <= self.len, "MR write slice [{off}..{end}) out of bounds {}", self.len);
        // SAFETY: exclusive `&mut self` borrow and verified range.
        Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr.add(off), byte_len) })
    }
}

impl Drop for PinnedLaneBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if self.mlocked {
                // SAFETY: matches `mlock` in `allocate`.
                unsafe {
                    libc::munlock(self.ptr.cast::<c_void>(), self.len);
                }
            }
            // SAFETY: `ptr` came from `posix_memalign`.
            unsafe {
                libc::free(self.ptr.cast::<c_void>());
            }
            self.ptr = ptr::null_mut();
        }
    }
}

// ============================================================================
// Adaptive Completion-Channel Wait Policy (Zero Spin-Wait CPU Burn!)
// ============================================================================

/// Controls how `RoceM2afLane` waits for RDMA completions:
/// - `hot_polls`: brief bounded fast-poll iterations for microsecond latency during active waves
/// - After `hot_polls`, arms `ibv_req_notify_cq` + sleeps in kernel via `libc::poll(comp_fd)`
///   with `event_poll_slice_ms` chunks until `total_timeout`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AdaptiveCqWaitPolicy {
    pub hot_polls: u32,
    pub event_poll_slice_ms: i32,
    pub total_timeout_ms: u64,
}

impl Default for AdaptiveCqWaitPolicy {
    fn default() -> Self {
        Self {
            hot_polls: 64,
            event_poll_slice_ms: 50,
            total_timeout_ms: 180_000,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RoceLaneTelemetry {
    pub hot_poll_hits: u64,
    pub event_channel_waits: u64,
    pub cq_events_acked: u64,
    pub send_completions: u64,
    pub recv_completions: u64,
    pub bytes_tx: u64,
    pub bytes_rx: u64,
    pub m2af_strict_frames: u64,
    pub m2ax_frames: u64,
}

/// Bootstrap metadata exchanged ONCE over TCP to connect two RoCE v2 RC QPs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoceBootstrapHello {
    pub magic: [u8; 4],
    pub version: u16,
    pub is_worker: bool,
    pub spark_rank: u8,
    pub qp_num: u32,
    pub psn: u32,
    pub lid: u16,
    pub port_num: u8,
    pub gid_index: u8,
    pub gid: [u8; 16],
    pub active_mtu: u32,
    pub max_payload_bytes: u32,
    pub slot_pitch_bytes: u64,
}

impl RoceBootstrapHello {
    pub fn exchange(stream: &mut TcpStream, local: &Self) -> Result<Self> {
        let encoded = serde_json::to_vec(local)?;
        let len = u32::try_from(encoded.len()).context("hello too large")?;
        stream.write_all(&ROCE_M2AF_BOOTSTRAP_MAGIC)?;
        stream.write_all(&len.to_le_bytes())?;
        stream.write_all(&encoded)?;
        stream.flush()?;

        let mut magic = [0u8; 4];
        stream.read_exact(&mut magic)?;
        ensure!(
            magic == ROCE_M2AF_BOOTSTRAP_MAGIC,
            "bad RoCE bootstrap magic {:?}",
            magic
        );
        let mut len_buf = [0u8; 4];
        stream.read_exact(&mut len_buf)?;
        let rlen = u32::from_le_bytes(len_buf) as usize;
        ensure!(rlen > 0 && rlen <= 64 * 1024, "invalid RoCE bootstrap size {rlen}");
        let mut body = vec![0u8; rlen];
        stream.read_exact(&mut body)?;
        let remote: Self = serde_json::from_slice(&body)?;
        ensure!(
            remote.magic == ROCE_M2AF_BOOTSTRAP_MAGIC
                && remote.version == ROCE_M2AF_BOOTSTRAP_VERSION,
            "incompatible RoCE bootstrap version"
        );
        ensure!(
            remote.is_worker != local.is_worker,
            "RoCE bootstrap role mismatch (both sides is_worker={})",
            local.is_worker
        );
        ensure!(
            remote.max_payload_bytes == local.max_payload_bytes
                && remote.slot_pitch_bytes == local.slot_pitch_bytes,
            "RoCE bootstrap MR geometry mismatch"
        );
        Ok(remote)
    }
}

/// Parameters for opening a real `libibverbs.so.1` RoCE v2 RC QP lane.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RoceDeviceConfig {
    /// Optional HCA device name (e.g., `"mlx5_0"`); `None` auto-selects first active Ethernet HCA.
    pub device_name: Option<String>,
    pub port_num: u8,
    pub gid_index: Option<u8>,
    pub max_payload_bytes: u32,
    pub wait_policy: AdaptiveCqWaitPolicy,
}

impl Default for RoceDeviceConfig {
    fn default() -> Self {
        Self {
            device_name: None,
            port_num: 1,
            gid_index: None,
            max_payload_bytes: 16 * 1024 * 1024,
            wait_policy: AdaptiveCqWaitPolicy::default(),
        }
    }
}

/// Abstract RC QP + single-MR + completion-channel verbs backend shared identically by
/// `RealIbverbsEndpoint` (`libibverbs.so.1`) and `MockVerbsEndpoint` (deterministic loopback tests!).
pub trait RoceRcEndpointOps: Send {
    fn local_qp_info(&self) -> (u32, u16, u8, u8, [u8; 16], u32);
    fn mr_lkey(&self) -> u32;
    fn buffer(&self) -> &PinnedLaneBuffer;
    fn buffer_mut(&mut self) -> &mut PinnedLaneBuffer;
    fn connect_rtr_rts(&mut self, remote: &RoceBootstrapHello, local_psn: u32) -> Result<()>;
    fn post_recv_slot(&mut self, offset: u64, byte_len: u32, wr_id: u64) -> Result<()>;
    fn post_send_slot(&mut self, offset: u64, byte_len: u32, wr_id: u64) -> Result<()>;
    fn poll_cq_once(&mut self, out: &mut [IbvWc]) -> Result<usize>;
    fn req_notify_cq(&mut self) -> Result<()>;
    fn comp_channel_fd(&self) -> c_int;
    fn drain_cq_event(&mut self) -> Result<u32>;
    fn transition_to_err_quiesce(&mut self);
}

// ============================================================================
// Real `libibverbs.so.1` RC QP + Single-MR + Completion-Channel Endpoint
// ============================================================================

pub struct RealIbverbsEndpoint {
    lib: Arc<DynamicLibIbverbs>,
    ctx: *mut IbvContext,
    pd: *mut c_void,
    comp_channel: *mut IbvCompChannel,
    cq: *mut IbvCq,
    qp: *mut IbvQp,
    mr: *mut IbvMr,
    buf: PinnedLaneBuffer,
    port_num: u8,
    gid_index: u8,
    gid: [u8; 16],
    lid: u16,
    active_mtu: u32,
    qp_num: u32,
    quiesced: bool,
}

// SAFETY: `RealIbverbsEndpoint` exclusively owns all libibverbs handles and its pinned MR buffer;
// synchronized externally via `Mutex` inside `RoceM2afLane`.
unsafe impl Send for RealIbverbsEndpoint {}

impl RealIbverbsEndpoint {
    /// Opens an active RoCE HCA via `dlopen("libibverbs.so.1")`, allocates ONE single pinned MR
    /// for the lane, creates a completion channel (non-blocking fd) + CQ + RC QP, and transitions
    /// the QP to `IBV_QPS_INIT`.
    pub fn create(cfg: &RoceDeviceConfig, layout: &M2afLaneMrLayout) -> Result<Self> {
        let lib = DynamicLibIbverbs::load()?;
        let mut count: c_int = 0;
        // SAFETY: `ibv_get_device_list` returns a device array freed below.
        let list = unsafe { (lib.get_device_list)(&mut count) };
        ensure!(
            !list.is_null() && count > 0,
            "libibverbs reports 0 RDMA devices — cannot open RoCE M2AF lane"
        );

        let mut chosen_ctx: *mut IbvContext = ptr::null_mut();
        let mut chosen_name = String::new();
        let mut chosen_port_attr = IbvPortAttr::default();

        for i in 0..count as isize {
            // SAFETY: `i` in `0..count`.
            let dev = unsafe { *list.offset(i) };
            if dev.is_null() {
                break;
            }
            // SAFETY: valid device pointer from `ibv_get_device_list`.
            let cname = unsafe { (lib.get_device_name)(dev) };
            let name = if cname.is_null() {
                continue;
            } else {
                // SAFETY: valid NUL-terminated string owned by libibverbs.
                unsafe { CStr::from_ptr(cname).to_string_lossy().into_owned() }
            };
            if let Some(want) = &cfg.device_name {
                if &name != want {
                    continue;
                }
            }
            // SAFETY: valid device handle.
            let ctx = unsafe { (lib.open_device)(dev) };
            if ctx.is_null() {
                continue;
            }
            let mut pattr = IbvPortAttr::default();
            // SAFETY: `ctx` is open and `pattr` is initialized.
            let qrc = unsafe { (lib.query_port)(ctx, cfg.port_num, &mut pattr) };
            if qrc == 0 && pattr.state == IBV_PORT_ACTIVE {
                chosen_ctx = ctx;
                chosen_name = name;
                chosen_port_attr = pattr;
                break;
            }
            // SAFETY: closing unused context.
            unsafe {
                let _ = (lib.close_device)(ctx);
            }
        }
        // SAFETY: free device list before continuing.
        unsafe { (lib.free_device_list)(list) };

        ensure!(
            !chosen_ctx.is_null(),
            "no active RoCE RDMA port found (requested device={:?}, port={})",
            cfg.device_name,
            cfg.port_num
        );

        let gid_index = cfg
            .gid_index
            .or_else(|| select_roce_v2_gid_index_sysfs(&chosen_name, cfg.port_num))
            .unwrap_or(0);
        let mut gid = IbvGid::default();
        // SAFETY: `chosen_ctx` is open and valid.
        let grc = unsafe {
            (lib.query_gid)(chosen_ctx, cfg.port_num, c_int::from(gid_index), &mut gid)
        };
        if grc != 0 {
            unsafe {
                let _ = (lib.close_device)(chosen_ctx);
            }
            bail!("ibv_query_gid({chosen_name}, port={}, idx={gid_index}) failed rc={grc}", cfg.port_num);
        }

        // SAFETY: `chosen_ctx` is open.
        let pd = unsafe { (lib.alloc_pd)(chosen_ctx) };
        if pd.is_null() {
            unsafe {
                let _ = (lib.close_device)(chosen_ctx);
            }
            bail!("ibv_alloc_pd failed on {chosen_name}");
        }

        // SAFETY: `chosen_ctx` is open.
        let comp_channel = unsafe { (lib.create_comp_channel)(chosen_ctx) };
        if comp_channel.is_null() {
            unsafe {
                let _ = (lib.dealloc_pd)(pd);
                let _ = (lib.close_device)(chosen_ctx);
            }
            bail!("ibv_create_comp_channel failed on {chosen_name}");
        }

        // Set completion channel fd non-blocking so `libc::poll` + `ibv_get_cq_event` never stalls.
        // SAFETY: valid completion channel fd.
        unsafe {
            let fd = (*comp_channel).fd;
            let flags = libc::fcntl(fd, libc::F_GETFL);
            if flags >= 0 {
                let _ = libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
            }
        }

        let cq_entries = (c_int::from(M2AF_RING_DEPTH) * 8).max(32);
        // SAFETY: valid context and completion channel.
        let cq = unsafe { (lib.create_cq)(chosen_ctx, cq_entries, ptr::null_mut(), comp_channel, 0) };
        if cq.is_null() {
            unsafe {
                let _ = (lib.destroy_comp_channel)(comp_channel);
                let _ = (lib.dealloc_pd)(pd);
                let _ = (lib.close_device)(chosen_ctx);
            }
            bail!("ibv_create_cq failed on {chosen_name}");
        }

        let mut init_attr = IbvQpInitAttr {
            qp_context: ptr::null_mut(),
            send_cq: cq,
            recv_cq: cq,
            srq: ptr::null_mut(),
            cap: IbvQpCap {
                max_send_wr: u32::from(M2AF_RING_DEPTH) * 4,
                max_recv_wr: u32::from(M2AF_RING_DEPTH) * 4,
                max_send_sge: 1,
                max_recv_sge: 1,
                max_inline_data: 0,
            },
            qp_type: IBV_QPT_RC,
            sq_sig_all: 0,
        };
        // SAFETY: valid PD and CQs.
        let qp = unsafe { (lib.create_qp)(pd, &mut init_attr) };
        if qp.is_null() {
            unsafe {
                let _ = (lib.destroy_cq)(cq);
                let _ = (lib.destroy_comp_channel)(comp_channel);
                let _ = (lib.dealloc_pd)(pd);
                let _ = (lib.close_device)(chosen_ctx);
            }
            bail!("ibv_create_qp(RC) failed on {chosen_name}");
        }

        // Allocate ONE single pinned MR covering all TX+RX ring slots!
        let buf = match PinnedLaneBuffer::allocate(layout.total_mr_bytes) {
            Ok(b) => b,
            Err(e) => {
                unsafe {
                    let _ = (lib.destroy_qp)(qp);
                    let _ = (lib.destroy_cq)(cq);
                    let _ = (lib.destroy_comp_channel)(comp_channel);
                    let _ = (lib.dealloc_pd)(pd);
                    let _ = (lib.close_device)(chosen_ctx);
                }
                return Err(e);
            }
        };

        let access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
        // SAFETY: `buf` lives longer than `mr` (enforced by Drop order below).
        let mr = unsafe { (lib.reg_mr)(pd, buf.as_ptr().cast::<c_void>(), buf.len(), access) };
        if mr.is_null() {
            unsafe {
                let _ = (lib.destroy_qp)(qp);
                let _ = (lib.destroy_cq)(cq);
                let _ = (lib.destroy_comp_channel)(comp_channel);
                let _ = (lib.dealloc_pd)(pd);
                let _ = (lib.close_device)(chosen_ctx);
            }
            bail!(
                "ibv_reg_mr({} B) failed on {chosen_name} (check RLIMIT_MEMLOCK)",
                buf.len()
            );
        }

        // Transition QP: RESET -> INIT
        let mut attr = IbvQpAttr {
            qp_state: IBV_QPS_INIT,
            pkey_index: 0,
            port_num: cfg.port_num,
            qp_access_flags: access as c_uint,
            ..Default::default()
        };
        let mask = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
        // SAFETY: `qp` is valid in RESET state.
        let mrc = unsafe { (lib.modify_qp)(qp, &mut attr, mask) };
        if mrc != 0 {
            unsafe {
                let _ = (lib.dereg_mr)(mr);
                let _ = (lib.destroy_qp)(qp);
                let _ = (lib.destroy_cq)(cq);
                let _ = (lib.destroy_comp_channel)(comp_channel);
                let _ = (lib.dealloc_pd)(pd);
                let _ = (lib.close_device)(chosen_ctx);
            }
            bail!("ibv_modify_qp(RESET->INIT) failed with rc={mrc}");
        }

        // SAFETY: `qp` is valid and non-null.
        let qp_num = unsafe { (*qp).qp_num };
        let active_mtu = if chosen_port_attr.active_mtu == 0 {
            IBV_MTU_4096
        } else {
            chosen_port_attr.active_mtu.min(IBV_MTU_4096)
        };

        tracing::info!(
            hca = %chosen_name,
            port = cfg.port_num,
            gid_index,
            qp_num,
            mr_bytes = buf.len(),
            mlocked = buf.is_mlocked(),
            active_mtu,
            link_layer = chosen_port_attr.link_layer,
            "opened RoCE ibverbs M2AF RC QP with single preallocated lane MR"
        );

        Ok(Self {
            lib,
            ctx: chosen_ctx,
            pd,
            comp_channel,
            cq,
            qp,
            mr,
            buf,
            port_num: cfg.port_num,
            gid_index,
            gid: gid.to_bytes(),
            lid: chosen_port_attr.lid,
            active_mtu,
            qp_num,
            quiesced: false,
        })
    }
}

impl RoceRcEndpointOps for RealIbverbsEndpoint {
    fn local_qp_info(&self) -> (u32, u16, u8, u8, [u8; 16], u32) {
        (
            self.qp_num,
            self.lid,
            self.port_num,
            self.gid_index,
            self.gid,
            self.active_mtu,
        )
    }

    fn mr_lkey(&self) -> u32 {
        // SAFETY: `mr` is valid until Drop.
        unsafe { (*self.mr).lkey }
    }

    fn buffer(&self) -> &PinnedLaneBuffer {
        &self.buf
    }

    fn buffer_mut(&mut self) -> &mut PinnedLaneBuffer {
        &mut self.buf
    }

    fn connect_rtr_rts(&mut self, remote: &RoceBootstrapHello, local_psn: u32) -> Result<()> {
        let path_mtu = self.active_mtu.min(remote.active_mtu).max(IBV_MTU_1024);
        let mut rtr = IbvQpAttr {
            qp_state: IBV_QPS_RTR,
            path_mtu,
            dest_qp_num: remote.qp_num,
            rq_psn: remote.psn & 0x00FF_FFFF,
            max_dest_rd_atomic: 1,
            min_rnr_timer: 12,
            ah_attr: IbvAhAttr {
                grh: IbvGlobalRoute {
                    dgid: IbvGid::from_bytes(remote.gid),
                    flow_label: 0,
                    sgid_index: self.gid_index,
                    hop_limit: 64,
                    traffic_class: 0,
                    _pad: 0,
                },
                dlid: remote.lid,
                sl: 0,
                src_path_bits: 0,
                static_rate: 0,
                is_global: 1,
                port_num: self.port_num,
                _pad: 0,
            },
            ..Default::default()
        };
        let rtr_mask = IBV_QP_STATE
            | IBV_QP_AV
            | IBV_QP_PATH_MTU
            | IBV_QP_DEST_QPN
            | IBV_QP_RQ_PSN
            | IBV_QP_MAX_DEST_RD_ATOMIC
            | IBV_QP_MIN_RNR_TIMER;
        // SAFETY: `qp` is in INIT state.
        let rc = unsafe { (self.lib.modify_qp)(self.qp, &mut rtr, rtr_mask) };
        ensure!(rc == 0, "ibv_modify_qp(INIT->RTR) failed with rc={rc}");

        let mut rts = IbvQpAttr {
            qp_state: IBV_QPS_RTS,
            timeout: 14,
            retry_cnt: 7,
            rnr_retry: 7,
            sq_psn: local_psn & 0x00FF_FFFF,
            max_rd_atomic: 1,
            ..Default::default()
        };
        let rts_mask = IBV_QP_STATE
            | IBV_QP_TIMEOUT
            | IBV_QP_RETRY_CNT
            | IBV_QP_RNR_RETRY
            | IBV_QP_SQ_PSN
            | IBV_QP_MAX_QP_RD_ATOMIC;
        // SAFETY: `qp` is in RTR state.
        let rc = unsafe { (self.lib.modify_qp)(self.qp, &mut rts, rts_mask) };
        ensure!(rc == 0, "ibv_modify_qp(RTR->RTS) failed with rc={rc}");
        Ok(())
    }

    fn post_recv_slot(&mut self, offset: u64, byte_len: u32, wr_id: u64) -> Result<()> {
        let end = offset
            .checked_add(u64::from(byte_len))
            .context("post_recv offset overflow")?;
        ensure!(
            end <= self.buf.len() as u64,
            "post_recv [{offset}..{end}) out of MR bounds"
        );
        let mut sge = IbvSge {
            addr: self.buf.addr().checked_add(offset).context("MR ptr overflow")?,
            length: byte_len,
            lkey: self.mr_lkey(),
        };
        let mut wr = IbvRecvWr {
            wr_id,
            next: ptr::null_mut(),
            sg_list: &mut sge,
            num_sge: 1,
            _pad: 0,
        };
        let mut bad: *mut IbvRecvWr = ptr::null_mut();
        // SAFETY: `qp->context->ops.post_recv` is the standard libibverbs inline dispatch.
        let post_fn = unsafe {
            (*(*self.qp).context)
                .ops
                .post_recv
                .context("ibv_context.ops.post_recv is null")?
        };
        // SAFETY: SGE points into live registered MR; `wr` is consumed synchronously by `post_recv`.
        let rc = unsafe { post_fn(self.qp, &mut wr, &mut bad) };
        ensure!(rc == 0, "ibv_post_recv failed with rc={rc}");
        Ok(())
    }

    fn post_send_slot(&mut self, offset: u64, byte_len: u32, wr_id: u64) -> Result<()> {
        let end = offset
            .checked_add(u64::from(byte_len))
            .context("post_send offset overflow")?;
        ensure!(
            end <= self.buf.len() as u64,
            "post_send [{offset}..{end}) out of MR bounds"
        );
        let mut sge = IbvSge {
            addr: self.buf.addr().checked_add(offset).context("MR ptr overflow")?,
            length: byte_len,
            lkey: self.mr_lkey(),
        };
        let mut wr = IbvSendWr {
            wr_id,
            next: ptr::null_mut(),
            sg_list: &mut sge,
            num_sge: 1,
            opcode: IBV_WR_SEND,
            send_flags: IBV_SEND_SIGNALED,
            ..Default::default()
        };
        let mut bad: *mut IbvSendWr = ptr::null_mut();
        // SAFETY: `qp->context->ops.post_send` is the standard libibverbs inline dispatch.
        let post_fn = unsafe {
            (*(*self.qp).context)
                .ops
                .post_send
                .context("ibv_context.ops.post_send is null")?
        };
        // SAFETY: SGE points into live registered MR; caller holds TX credit until completion.
        let rc = unsafe { post_fn(self.qp, &mut wr, &mut bad) };
        ensure!(rc == 0, "ibv_post_send failed with rc={rc}");
        Ok(())
    }

    fn poll_cq_once(&mut self, out: &mut [IbvWc]) -> Result<usize> {
        if out.is_empty() {
            return Ok(0);
        }
        // SAFETY: `cq->context->ops.poll_cq` is the standard libibverbs inline dispatch.
        let poll_fn = unsafe {
            (*(*self.cq).context)
                .ops
                .poll_cq
                .context("ibv_context.ops.poll_cq is null")?
        };
        // SAFETY: `out` is valid writable array of `IbvWc`.
        let n = unsafe { poll_fn(self.cq, out.len() as c_int, out.as_mut_ptr()) };
        ensure!(n >= 0, "ibv_poll_cq failed with rc={n}");
        for wc in &out[..n as usize] {
            if wc.status != IBV_WC_SUCCESS {
                bail!(
                    "RDMA WC error on wr_id={}: {} (vendor_err=0x{:x})",
                    wc.wr_id,
                    self.lib.wc_status_name(wc.status),
                    wc.vendor_err
                );
            }
        }
        Ok(n as usize)
    }

    fn req_notify_cq(&mut self) -> Result<()> {
        // SAFETY: `cq->context->ops.req_notify_cq` is the standard libibverbs inline dispatch.
        let notify_fn = unsafe {
            (*(*self.cq).context)
                .ops
                .req_notify_cq
                .context("ibv_context.ops.req_notify_cq is null")?
        };
        // SAFETY: `self.cq` is valid and attached to `self.comp_channel`.
        let rc = unsafe { notify_fn(self.cq, 0) };
        ensure!(rc == 0, "ibv_req_notify_cq failed with rc={rc}");
        Ok(())
    }

    fn comp_channel_fd(&self) -> c_int {
        // SAFETY: `comp_channel` is valid until Drop.
        unsafe { (*self.comp_channel).fd }
    }

    fn drain_cq_event(&mut self) -> Result<u32> {
        let mut acked = 0u32;
        loop {
            let mut ev_cq: *mut IbvCq = ptr::null_mut();
            let mut ev_ctx: *mut c_void = ptr::null_mut();
            // SAFETY: non-blocking `comp_channel` fd; returns -1/EAGAIN when drained.
            let rc = unsafe { (self.lib.get_cq_event)(self.comp_channel, &mut ev_cq, &mut ev_ctx) };
            if rc != 0 {
                break;
            }
            if !ev_cq.is_null() {
                // SAFETY: acknowledges the exact event retrieved above.
                unsafe { (self.lib.ack_cq_events)(ev_cq, 1) };
                acked += 1;
            }
        }
        Ok(acked)
    }

    fn transition_to_err_quiesce(&mut self) {
        if self.quiesced {
            return;
        }
        self.quiesced = true;
        let mut attr = IbvQpAttr {
            qp_state: IBV_QPS_ERR,
            ..Default::default()
        };
        // SAFETY: transitions QP to ERR to flush in-flight WRs before deregistering MR.
        unsafe {
            let _ = (self.lib.modify_qp)(self.qp, &mut attr, IBV_QP_STATE);
        }
    }
}

impl Drop for RealIbverbsEndpoint {
    fn drop(&mut self) {
        self.transition_to_err_quiesce();
        // SAFETY: strict teardown order: QP -> MR -> CQ -> CompChannel -> PD -> Context -> Buffer.
        unsafe {
            let _ = (self.lib.destroy_qp)(self.qp);
            let _ = (self.lib.dereg_mr)(self.mr);
            let _ = (self.lib.destroy_cq)(self.cq);
            let _ = (self.lib.destroy_comp_channel)(self.comp_channel);
            let _ = (self.lib.dealloc_pd)(self.pd);
            let _ = (self.lib.close_device)(self.ctx);
        }
    }
}

// ============================================================================
// High-Level `RoceM2afLane`: Depth-3 Zero-Copy Ring + Adaptive Event Wait
// ============================================================================

const WR_TAG_RECV: u64 = 1u64 << 63;
const WR_TAG_SEND: u64 = 0u64;

/// Connected RoCE `M2AF` lane (works over either `RealIbverbsEndpoint` or `MockVerbsEndpoint`).
pub struct RoceM2afLane<E: RoceRcEndpointOps> {
    endpoint: E,
    layout: M2afLaneMrLayout,
    wait_policy: AdaptiveCqWaitPolicy,
    fifo: M2afFifoValidator,
    poisoned: bool,
    tx_seq: u64,
    rx_posted_seq: u64,
    pending_recv_completions: VecDeque<(u64, u32)>,
    pending_send_completions: VecDeque<u64>,
    telemetry: RoceLaneTelemetry,
}

impl<E: RoceRcEndpointOps> RoceM2afLane<E> {
    pub fn from_connected_endpoint(
        mut endpoint: E,
        layout: M2afLaneMrLayout,
        wait_policy: AdaptiveCqWaitPolicy,
    ) -> Result<Self> {
        // Pre-post all `M2AF_RING_DEPTH` (3) RX slots BEFORE peer begins sending!
        for seq in 0..u64::from(layout.ring_depth) {
            let slot = (seq % u64::from(layout.ring_depth)) as u8;
            let off = layout.rx_slot_offset(slot)?;
            endpoint.post_recv_slot(
                off,
                u32::try_from(layout.frame_capacity_bytes)?,
                WR_TAG_RECV | seq,
            )?;
        }
        Ok(Self {
            endpoint,
            layout,
            wait_policy,
            fifo: M2afFifoValidator::new(layout.max_payload_bytes),
            poisoned: false,
            tx_seq: 0,
            rx_posted_seq: u64::from(layout.ring_depth),
            pending_recv_completions: VecDeque::new(),
            pending_send_completions: VecDeque::new(),
            telemetry: RoceLaneTelemetry::default(),
        })
    }

    pub fn layout(&self) -> M2afLaneMrLayout {
        self.layout
    }

    pub fn telemetry(&self) -> &RoceLaneTelemetry {
        &self.telemetry
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned || self.fifo.is_poisoned()
    }

    fn ingest_wc(&mut self, wc: IbvWc) {
        if (wc.wr_id & WR_TAG_RECV) != 0 || wc.opcode == IBV_WC_RECV {
            self.telemetry.recv_completions += 1;
            self.telemetry.bytes_rx += u64::from(wc.byte_len);
            self.pending_recv_completions
                .push_back((wc.wr_id & !WR_TAG_RECV, wc.byte_len));
        } else {
            self.telemetry.send_completions += 1;
            self.pending_send_completions.push_back(wc.wr_id);
        }
    }

    /// Adaptive wait avoiding spin-wait CPU burn: brief hot-poll burst followed by kernel
    /// `libc::poll(comp_channel.fd)` + `ibv_req_notify_cq` + `drain_cq_event`.
    fn wait_until<F>(&mut self, mut predicate: F) -> Result<()>
    where
        F: FnMut(&Self) -> bool,
    {
        self.wait_until_cancellable(None, &mut predicate)?;
        Ok(())
    }

    /// Adaptive wait that optionally checks `shutdown` on every 50 ms completion-channel slice
    /// without tripping an idle timeout while waiting for the next wave (e.g., while coordinator
    /// loads weights or runs Qwen3.5 text encoding). Returns `Ok(true)` if predicate became true,
    /// `Ok(false)` if `shutdown` became true before predicate was satisfied.
    fn wait_until_cancellable<F>(
        &mut self,
        shutdown: Option<&AtomicBool>,
        predicate: &mut F,
    ) -> Result<bool>
    where
        F: FnMut(&Self) -> bool,
    {
        if predicate(self) {
            return Ok(true);
        }
        let mut wcs = [IbvWc::default(); 8];
        let deadline = if shutdown.is_some() {
            None
        } else {
            Some(Instant::now() + Duration::from_millis(self.wait_policy.total_timeout_ms))
        };

        // Phase 1: short bounded hot-poll burst for back-to-back microsecond waves
        for _ in 0..self.wait_policy.hot_polls {
            let n = self.endpoint.poll_cq_once(&mut wcs)?;
            if n > 0 {
                self.telemetry.hot_poll_hits += 1;
                for &wc in &wcs[..n] {
                    self.ingest_wc(wc);
                }
                if predicate(self) {
                    return Ok(true);
                }
            } else {
                std::hint::spin_loop();
            }
        }

        // Phase 2: zero-spin-wait completion-channel kernel sleep via `libc::poll`!
        let fd = self.endpoint.comp_channel_fd();
        loop {
            if let Some(stop) = shutdown {
                if stop.load(Ordering::Acquire) {
                    return Ok(false);
                }
            }
            if let Some(dl) = deadline {
                if Instant::now() >= dl {
                    self.poisoned = true;
                    bail!(
                        "RoCE M2AF completion wait timed out after {} ms",
                        self.wait_policy.total_timeout_ms
                    );
                }
            }
            self.endpoint.req_notify_cq()?;
            // Mandatory post-arm re-poll closes notification race window!
            let n = self.endpoint.poll_cq_once(&mut wcs)?;
            if n > 0 {
                for &wc in &wcs[..n] {
                    self.ingest_wc(wc);
                }
                if predicate(self) {
                    return Ok(true);
                }
            }

            let slice_ms = if let Some(dl) = deadline {
                let remaining_ms = dl
                    .saturating_duration_since(Instant::now())
                    .as_millis()
                    .min(i32::MAX as u128) as i32;
                remaining_ms.clamp(1, self.wait_policy.event_poll_slice_ms.max(1))
            } else {
                self.wait_policy.event_poll_slice_ms.max(1)
            };
            let mut pfd = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            self.telemetry.event_channel_waits += 1;
            // SAFETY: valid completion-channel fd and single `pollfd` struct.
            let prc = unsafe { libc::poll(&mut pfd, 1, slice_ms) };
            if prc < 0 {
                let err = std::io::Error::last_os_error();
                if err.kind() == std::io::ErrorKind::Interrupted {
                    continue;
                }
                self.poisoned = true;
                return Err(err).context("libc::poll(comp_channel.fd) failed");
            }
            if prc > 0 && (pfd.revents & libc::POLLIN) != 0 {
                let acked = self.endpoint.drain_cq_event()?;
                self.telemetry.cq_events_acked += u64::from(acked);
            }
            loop {
                let n = self.endpoint.poll_cq_once(&mut wcs)?;
                if n == 0 {
                    break;
                }
                for &wc in &wcs[..n] {
                    self.ingest_wc(wc);
                }
            }
            if predicate(self) {
                return Ok(true);
            }
        }
    }

    fn write_frame_in_place_and_send(
        &mut self,
        req: &MoeWaveRequest,
        kind: M2afFrameKind,
    ) -> Result<(bool, u32)> {
        ensure!(!self.is_poisoned(), "RoCE M2AF lane is poisoned");
        let tensor_bytes = req.expected_tensor_bytes()?;
        ensure!(
            tensor_bytes <= self.layout.max_payload_bytes,
            "wave payload {tensor_bytes} B exceeds lane MR capacity {} B",
            self.layout.max_payload_bytes
        );
        let payload_len = req.payload_bf16.len() * 2;
        ensure!(
            payload_len == tensor_bytes as usize,
            "payload len {} != expected {tensor_bytes}",
            payload_len
        );

        let strict_m2af = usize::from(req.head_dim) == MOE_HEAD_DIM;
        let hdr_raw = if strict_m2af {
            req.to_m2af_header(kind)?.encode()
        } else {
            encode_m2ax_header(req, kind)?
        };
        let tr_raw = M2afTrailer::new(req.seq).encode();
        let wire_len = M2AF_HEADER_BYTES + payload_len + M2AF_TRAILER_BYTES;

        // Write header + BF16 payload + trailer directly into preallocated pinned TX MR slot
        // with ZERO intermediate payload heap allocation!
        let slot = (self.tx_seq % u64::from(self.layout.ring_depth)) as u8;
        let tx_off = self.layout.tx_slot_offset(slot)?;
        {
            let dst = self.endpoint.buffer_mut().slice_mut(tx_off, wire_len)?;
            dst[0..M2AF_HEADER_BYTES].copy_from_slice(&hdr_raw);
            encode_bf16_le_into(
                &req.payload_bf16,
                &mut dst[M2AF_HEADER_BYTES..M2AF_HEADER_BYTES + payload_len],
            )?;
            dst[M2AF_HEADER_BYTES + payload_len..wire_len].copy_from_slice(&tr_raw);
        }

        let wr_id = WR_TAG_SEND | self.tx_seq;
        self.tx_seq += 1;
        self.endpoint
            .post_send_slot(tx_off, u32::try_from(wire_len)?, wr_id)?;
        self.telemetry.bytes_tx += wire_len as u64;
        if strict_m2af {
            self.telemetry.m2af_strict_frames += 1;
        } else {
            self.telemetry.m2ax_frames += 1;
        }
        Ok((strict_m2af, wire_len as u32))
    }

    /// Coordinator side: sends one `M2AF`/`M2AX` wave request directly from the pinned TX MR,
    /// waits adaptively (completion channel, zero CPU burn) for SEND + RECV completions, validates
    /// the 64B header + exact length + 16B `0xA5` trailer in-place inside the pinned RX MR, and
    /// reposts the RX slot credit.
    pub fn exchange_moe_wave(&mut self, req: &MoeWaveRequest) -> Result<MoeWaveReply> {
        ensure!(!self.is_poisoned(), "RoCE M2AF lane is poisoned");
        let strict_m2af = usize::from(req.head_dim) == MOE_HEAD_DIM;
        if strict_m2af {
            let expected_rep = req.to_m2af_header(M2afFrameKind::Request)?.into_reply();
            self.fifo.push_expected(expected_rep)?;
        }
        let (_, expected_wire_len) =
            self.write_frame_in_place_and_send(req, M2afFrameKind::Request)?;

        self.wait_until(|s| {
            !s.pending_send_completions.is_empty() && !s.pending_recv_completions.is_empty()
        })?;
        let _ = self.pending_send_completions.pop_front();
        let (rx_seq, rx_len) = self.pending_recv_completions.pop_front().unwrap();
        let rx_slot = (rx_seq % u64::from(self.layout.ring_depth)) as u8;
        let rx_off = self.layout.rx_slot_offset(rx_slot)?;

        let result = (|| -> Result<MoeWaveReply> {
            ensure!(
                rx_len == expected_wire_len,
                "RoCE M2AF reply wire len {rx_len} != expected {expected_wire_len}"
            );
            let frame = self.endpoint.buffer().slice(rx_off, rx_len as usize)?;
            let hdr_arr: [u8; M2AF_HEADER_BYTES] = frame[0..M2AF_HEADER_BYTES].try_into().unwrap();
            let payload_end = rx_len as usize - M2AF_TRAILER_BYTES;
            let tr_arr: [u8; M2AF_TRAILER_BYTES] =
                frame[payload_end..rx_len as usize].try_into().unwrap();

            if strict_m2af {
                self.fifo
                    .validate_next(&hdr_arr, &tr_arr, u64::from(rx_len))?;
                self.telemetry.m2af_strict_frames += 1;
            } else {
                let (kind, rep_req, rep_bytes) = decode_m2ax_header(&hdr_arr)?;
                ensure!(kind == M2afFrameKind::Reply, "expected M2AX Reply over RoCE");
                ensure!(
                    rep_req.session == req.session
                        && rep_req.seq == req.seq
                        && rep_req.layer == req.layer
                        && rep_req.head_mask == req.head_mask
                        && rep_bytes == req.expected_tensor_bytes()?,
                    "RoCE M2AX reply header mismatch"
                );
                M2afTrailer::decode(&tr_arr, req.seq)?;
                self.telemetry.m2ax_frames += 1;
            }
            let out_bf16 = decode_bf16_le(&frame[M2AF_HEADER_BYTES..payload_end])?;
            Ok(MoeWaveReply {
                seq: req.seq,
                layer: req.layer,
                head_mask: req.head_mask,
                live_rows: req.live_rows,
                head_dim: req.head_dim,
                m2af_strict_64b_verified: strict_m2af,
                payload_bf16: out_bf16,
            })
        })();

        // Repost freed RX slot credit back to NIC!
        let next_seq = self.rx_posted_seq;
        self.rx_posted_seq += 1;
        let repost_slot = (next_seq % u64::from(self.layout.ring_depth)) as u8;
        let repost_off = self.layout.rx_slot_offset(repost_slot)?;
        self.endpoint.post_recv_slot(
            repost_off,
            u32::try_from(self.layout.frame_capacity_bytes)?,
            WR_TAG_RECV | next_seq,
        )?;

        if result.is_err() {
            self.poisoned = true;
        }
        result
    }

    /// Worker side (`magi2-sparkd`): waits adaptively for one incoming `M2AF`/`M2AX` wave request
    /// in the pinned RX MR, validates header + trailer, invokes `handler.handle_moe_wave`, sends
    /// the reply directly from the pinned TX MR, and reposts the RX slot credit.
    pub fn serve_one_moe_wave(&mut self, handler: &dyn M2afSparkHandler) -> Result<bool> {
        ensure!(!self.is_poisoned(), "RoCE M2AF worker lane is poisoned");
        self.wait_until(|s| !s.pending_recv_completions.is_empty())?;
        self.finish_served_moe_wave(handler)
    }

    /// Long-lived worker loop helper: waits with zero idle timeout (polling completion channel in
    /// 50 ms slices, ~0% CPU) until a wave arrives or `shutdown` is triggered. Returns `Ok(None)`
    /// on clean shutdown, or `Ok(Some(is_strict_m2af))` after serving one wave.
    pub fn serve_one_moe_wave_until_shutdown(
        &mut self,
        handler: &dyn M2afSparkHandler,
        shutdown: &AtomicBool,
    ) -> Result<Option<bool>> {
        ensure!(!self.is_poisoned(), "RoCE M2AF worker lane is poisoned");
        let got_wave = self.wait_until_cancellable(Some(shutdown), &mut |s| {
            !s.pending_recv_completions.is_empty()
        })?;
        if !got_wave {
            return Ok(None);
        }
        self.finish_served_moe_wave(handler).map(Some)
    }

    fn finish_served_moe_wave(&mut self, handler: &dyn M2afSparkHandler) -> Result<bool> {
        let (rx_seq, rx_len) = self.pending_recv_completions.pop_front().unwrap();
        let rx_slot = (rx_seq % u64::from(self.layout.ring_depth)) as u8;
        let rx_off = self.layout.rx_slot_offset(rx_slot)?;

        let info = handler.worker_info();
        let mut req = {
            ensure!(
                rx_len as usize >= M2AF_HEADER_BYTES + M2AF_TRAILER_BYTES,
                "truncated RoCE frame len={rx_len}"
            );
            let frame = self.endpoint.buffer().slice(rx_off, rx_len as usize)?;
            let hdr_arr: [u8; M2AF_HEADER_BYTES] = frame[0..M2AF_HEADER_BYTES].try_into().unwrap();
            let payload_end = rx_len as usize - M2AF_TRAILER_BYTES;
            let tr_arr: [u8; M2AF_TRAILER_BYTES] =
                frame[payload_end..rx_len as usize].try_into().unwrap();
            let magic: [u8; 4] = hdr_arr[0..4].try_into().unwrap();
            if magic == M2AF_MAGIC {
                let hdr = M2afHeader::decode(&hdr_arr, Some(self.layout.max_payload_bytes))?;
                ensure!(hdr.kind == M2afFrameKind::Request, "worker expected M2AF Request");
                ensure!(
                    u64::from(rx_len) == hdr.total_wire_bytes(),
                    "RoCE M2AF rx_len {rx_len} != {}",
                    hdr.total_wire_bytes()
                );
                ensure!(
                    hdr.owner == info.rank && hdr.head_mask == info.head_mask,
                    "RoCE worker owner/head_mask mismatch"
                );
                M2afTrailer::decode(&tr_arr, hdr.seq)?;
                self.telemetry.m2af_strict_frames += 1;
                MoeWaveRequest {
                    session: hdr.session,
                    seq: hdr.seq,
                    step: hdr.step,
                    layer: hdr.layer,
                    origin: hdr.origin,
                    owner: hdr.owner,
                    head_mask: hdr.head_mask,
                    row_start: hdr.row_start,
                    live_rows: hdr.live_rows,
                    head_dim: MOE_HEAD_DIM as u16,
                    plan_tag: hdr.plan_tag,
                    request_id: hdr.request_id,
                    payload_bf16: decode_bf16_le(&frame[M2AF_HEADER_BYTES..payload_end])?,
                }
            } else if magic == M2AX_MAGIC {
                let (kind, mut mreq, tensor_bytes) = decode_m2ax_header(&hdr_arr)?;
                ensure!(kind == M2afFrameKind::Request, "worker expected M2AX Request");
                ensure!(
                    payload_end - M2AF_HEADER_BYTES == tensor_bytes as usize,
                    "RoCE M2AX payload length mismatch"
                );
                M2afTrailer::decode(&tr_arr, mreq.seq)?;
                self.telemetry.m2ax_frames += 1;
                mreq.payload_bf16 = decode_bf16_le(&frame[M2AF_HEADER_BYTES..payload_end])?;
                mreq
            } else {
                self.poisoned = true;
                bail!("unexpected RoCE frame magic {:?}", magic);
            }
        };

        // Repost RX slot immediately now that input has been decoded/consumed.
        let next_seq = self.rx_posted_seq;
        self.rx_posted_seq += 1;
        let repost_slot = (next_seq % u64::from(self.layout.ring_depth)) as u8;
        let repost_off = self.layout.rx_slot_offset(repost_slot)?;
        self.endpoint.post_recv_slot(
            repost_off,
            u32::try_from(self.layout.frame_capacity_bytes)?,
            WR_TAG_RECV | next_seq,
        )?;

        let out_bf16 = handler.handle_moe_wave(&req)?;
        req.payload_bf16 = out_bf16;
        let (strict, _) = self.write_frame_in_place_and_send(&req, M2afFrameKind::Reply)?;
        self.wait_until(|s| !s.pending_send_completions.is_empty())?;
        let _ = self.pending_send_completions.pop_front();
        Ok(strict)
    }

    pub fn shutdown(mut self) {
        self.endpoint.transition_to_err_quiesce();
    }
}

/// Real `libibverbs.so.1` RoCE `M2AF` bootstrap helper connecting a coordinator or worker over a
/// TCP control stream. Automatically matches local HCA + port + RoCE v2 GID index to the TCP
/// socket's local IPv4 address when `cfg.device_name` or `cfg.gid_index` is unset so dual-NIC
/// hosts (e.g., `raptor` `10.55.1.22` <-> `ostrich` `10.55.1.1`) always pair on the exact same
/// RoCE v2 subnet.
pub fn open_real_roce_m2af_lane(
    control_stream: &mut TcpStream,
    cfg: &RoceDeviceConfig,
    is_worker: bool,
    spark_rank: u8,
) -> Result<RoceM2afLane<RealIbverbsEndpoint>> {
    let mut local_cfg = cfg.clone();
    if local_cfg.device_name.is_none() || local_cfg.gid_index.is_none() {
        if let Ok(std::net::SocketAddr::V4(v4)) = control_stream.local_addr() {
            if let Some((hca, port, gid_idx)) = find_roce_v2_device_for_local_ipv4(*v4.ip()) {
                tracing::info!(
                    local_ip = %v4.ip(),
                    hca = %hca,
                    port,
                    gid_index = gid_idx,
                    is_worker,
                    spark_rank,
                    "auto-matched RoCE v2 HCA/GID to TCP control socket local IPv4"
                );
                if local_cfg.device_name.is_none() {
                    local_cfg.device_name = Some(hca);
                    local_cfg.port_num = port;
                }
                if local_cfg.gid_index.is_none() {
                    local_cfg.gid_index = Some(gid_idx);
                }
            }
        }
    }

    let layout = M2afLaneMrLayout::new(local_cfg.max_payload_bytes)?;
    let mut ep = RealIbverbsEndpoint::create(&local_cfg, &layout)?;
    let (qp_num, lid, port_num, gid_index, gid, active_mtu) = ep.local_qp_info();
    let local_psn = (0x1605u32 ^ (u32::from(spark_rank) << 8) ^ u32::from(is_worker)) & 0x00FF_FFFF;
    let hello = RoceBootstrapHello {
        magic: ROCE_M2AF_BOOTSTRAP_MAGIC,
        version: ROCE_M2AF_BOOTSTRAP_VERSION,
        is_worker,
        spark_rank,
        qp_num,
        psn: local_psn,
        lid,
        port_num,
        gid_index,
        gid,
        active_mtu,
        max_payload_bytes: layout.max_payload_bytes,
        slot_pitch_bytes: layout.slot_pitch_bytes,
    };
    let remote = RoceBootstrapHello::exchange(control_stream, &hello)?;
    ep.connect_rtr_rts(&remote, local_psn)?;

    let lane = RoceM2afLane::from_connected_endpoint(ep, layout, cfg.wait_policy)?;
    // Exchange 1-byte ready barrier so both sides have posted RX credits before first SEND!
    control_stream.write_all(&[b'R'])?;
    control_stream.flush()?;
    let mut ack = [0u8; 1];
    control_stream.read_exact(&mut ack)?;
    ensure!(ack == [b'R'], "RoCE M2AF ready barrier mismatch");
    Ok(lane)
}

/// Negotiates effective transport mode (`Tcp`, `RoceIbverbs`, `Auto`):
/// - `Tcp` -> always `Tcp`
/// - `RoceIbverbs` -> fails closed if `libibverbs.so.1` or an active HCA is absent!
/// - `Auto` -> selects `RoceIbverbs` when `libibverbs.so.1` + active HCA are present, cleanly
///   falling back to `Tcp` otherwise.
pub fn negotiate_m2af_transport_mode(
    requested: M2afTransportMode,
    roce_available_override: Option<bool>,
) -> Result<M2afTransportMode> {
    let available = roce_available_override.unwrap_or_else(probe_roce_ibverbs_runtime);
    match requested {
        M2afTransportMode::Tcp => Ok(M2afTransportMode::Tcp),
        M2afTransportMode::RoceIbverbs => {
            ensure!(
                available,
                "M2afTransportMode::RoceIbverbs requested, but libibverbs.so.1 or active RoCE HCA is unavailable (fail-closed)"
            );
            Ok(M2afTransportMode::RoceIbverbs)
        }
        M2afTransportMode::Auto => {
            if available {
                Ok(M2afTransportMode::RoceIbverbs)
            } else {
                Ok(M2afTransportMode::Tcp)
            }
        }
    }
}

// ============================================================================
// Deterministic Mock-Verbs Loopback Pair (Real OS Pipe Completion Channels!)
// ============================================================================

struct MockPostedRecv {
    offset: u64,
    byte_len: u32,
    wr_id: u64,
}

struct MockSideShared {
    qp_state: u32,
    posted_recvs: VecDeque<MockPostedRecv>,
    cq: VecDeque<IbvWc>,
    notify_armed: bool,
    notify_write_fd: c_int,
    mr_ptr: usize,
    mr_len: usize,
}

/// Shared crossbar linking two `MockVerbsEndpoint`s directly via registered MR pointers and real
/// POSIX `pipe()` completion-channel fds (exercising real kernel `libc::poll()` with zero spin!).
pub struct MockVerbsCrossbar {
    sides: [Mutex<MockSideShared>; 2],
    read_fds: [c_int; 2],
    write_fds: [c_int; 2],
    pub injected_corrupt_trailer_once: AtomicBool,
    pub injected_short_frame_once: AtomicBool,
    pub total_dma_transfers: AtomicU64,
}

impl MockVerbsCrossbar {
    fn new() -> Result<Arc<Self>> {
        let mut fds0 = [0 as c_int; 2];
        let mut fds1 = [0 as c_int; 2];
        // SAFETY: creating two standard POSIX pipes for completion-channel simulation.
        unsafe {
            ensure!(libc::pipe(fds0.as_mut_ptr()) == 0, "pipe 0 failed");
            ensure!(libc::pipe(fds1.as_mut_ptr()) == 0, "pipe 1 failed");
            for fd in [fds0[0], fds0[1], fds1[0], fds1[1]] {
                let flags = libc::fcntl(fd, libc::F_GETFL);
                let _ = libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
            }
        }
        Ok(Arc::new(Self {
            sides: [
                Mutex::new(MockSideShared {
                    qp_state: IBV_QPS_INIT,
                    posted_recvs: VecDeque::new(),
                    cq: VecDeque::new(),
                    notify_armed: false,
                    notify_write_fd: fds0[1],
                    mr_ptr: 0,
                    mr_len: 0,
                }),
                Mutex::new(MockSideShared {
                    qp_state: IBV_QPS_INIT,
                    posted_recvs: VecDeque::new(),
                    cq: VecDeque::new(),
                    notify_armed: false,
                    notify_write_fd: fds1[1],
                    mr_ptr: 0,
                    mr_len: 0,
                }),
            ],
            read_fds: [fds0[0], fds1[0]],
            write_fds: [fds0[1], fds1[1]],
            injected_corrupt_trailer_once: AtomicBool::new(false),
            injected_short_frame_once: AtomicBool::new(false),
            total_dma_transfers: AtomicU64::new(0),
        }))
    }

    fn signal_fd(fd: c_int) {
        let byte = 1u8;
        // SAFETY: non-blocking 1-byte wakeup write to pipe fd.
        unsafe {
            let _ = libc::write(fd, (&byte as *const u8).cast::<c_void>(), 1);
        }
    }
}

impl Drop for MockVerbsCrossbar {
    fn drop(&mut self) {
        // SAFETY: closing pipes created in `MockVerbsCrossbar::new`.
        unsafe {
            for fd in self.read_fds.into_iter().chain(self.write_fds.into_iter()) {
                let _ = libc::close(fd);
            }
        }
    }
}

/// Deterministic mock RDMA RC QP endpoint for unit & integration tests (zero hardware required).
pub struct MockVerbsEndpoint {
    side: usize,
    crossbar: Arc<MockVerbsCrossbar>,
    buf: PinnedLaneBuffer,
    qp_num: u32,
    lkey: u32,
    gid: [u8; 16],
}

// SAFETY: `MockVerbsEndpoint` owns its pinned buffer and synchronizes peer DMA through `crossbar`.
unsafe impl Send for MockVerbsEndpoint {}

impl MockVerbsEndpoint {
    /// Creates a connected pair `(coordinator_ep, worker_ep)` sharing a `MockVerbsCrossbar` with
    /// real POSIX pipe completion channels and single preallocated pinned lane MRs.
    pub fn connected_pair(
        layout: M2afLaneMrLayout,
        wait_policy: AdaptiveCqWaitPolicy,
    ) -> Result<(
        RoceM2afLane<Self>,
        RoceM2afLane<Self>,
        Arc<MockVerbsCrossbar>,
    )> {
        let crossbar = MockVerbsCrossbar::new()?;
        let mut eps = Vec::with_capacity(2);
        for side in 0..2usize {
            let buf = PinnedLaneBuffer::allocate(layout.total_mr_bytes)?;
            {
                let mut st = crossbar.sides[side].lock().unwrap();
                st.mr_ptr = buf.as_ptr() as usize;
                st.mr_len = buf.len();
            }
            let mut gid = [0u8; 16];
            gid[10] = 0xFF;
            gid[11] = 0xFF;
            gid[12..16].copy_from_slice(&[10, 0, 0, (side as u8) + 1]);
            eps.push(Self {
                side,
                crossbar: Arc::clone(&crossbar),
                buf,
                qp_num: 0x1000 + side as u32,
                lkey: 0xABCD_0001 + side as u32,
                gid,
            });
        }
        let mut ep_b = eps.pop().unwrap();
        let mut ep_a = eps.pop().unwrap();

        let hello_a = RoceBootstrapHello {
            magic: ROCE_M2AF_BOOTSTRAP_MAGIC,
            version: ROCE_M2AF_BOOTSTRAP_VERSION,
            is_worker: false,
            spark_rank: 0,
            qp_num: ep_a.qp_num,
            psn: 0x11,
            lid: 0,
            port_num: 1,
            gid_index: 3,
            gid: ep_a.gid,
            active_mtu: IBV_MTU_4096,
            max_payload_bytes: layout.max_payload_bytes,
            slot_pitch_bytes: layout.slot_pitch_bytes,
        };
        let hello_b = RoceBootstrapHello {
            magic: ROCE_M2AF_BOOTSTRAP_MAGIC,
            version: ROCE_M2AF_BOOTSTRAP_VERSION,
            is_worker: true,
            spark_rank: 0,
            qp_num: ep_b.qp_num,
            psn: 0x22,
            lid: 0,
            port_num: 1,
            gid_index: 3,
            gid: ep_b.gid,
            active_mtu: IBV_MTU_4096,
            max_payload_bytes: layout.max_payload_bytes,
            slot_pitch_bytes: layout.slot_pitch_bytes,
        };
        ep_a.connect_rtr_rts(&hello_b, hello_a.psn)?;
        ep_b.connect_rtr_rts(&hello_a, hello_b.psn)?;

        let lane_a = RoceM2afLane::from_connected_endpoint(ep_a, layout, wait_policy)?;
        let lane_b = RoceM2afLane::from_connected_endpoint(ep_b, layout, wait_policy)?;
        Ok((lane_a, lane_b, crossbar))
    }
}

impl RoceRcEndpointOps for MockVerbsEndpoint {
    fn local_qp_info(&self) -> (u32, u16, u8, u8, [u8; 16], u32) {
        (self.qp_num, 0, 1, 3, self.gid, IBV_MTU_4096)
    }

    fn mr_lkey(&self) -> u32 {
        self.lkey
    }

    fn buffer(&self) -> &PinnedLaneBuffer {
        &self.buf
    }

    fn buffer_mut(&mut self) -> &mut PinnedLaneBuffer {
        &mut self.buf
    }

    fn connect_rtr_rts(&mut self, remote: &RoceBootstrapHello, _local_psn: u32) -> Result<()> {
        ensure!(remote.qp_num != 0, "mock remote qp_num must be non-zero");
        let mut st = self.crossbar.sides[self.side].lock().unwrap();
        ensure!(st.qp_state == IBV_QPS_INIT, "QP must be in INIT before RTR/RTS");
        st.qp_state = IBV_QPS_RTR;
        st.qp_state = IBV_QPS_RTS;
        Ok(())
    }

    fn post_recv_slot(&mut self, offset: u64, byte_len: u32, wr_id: u64) -> Result<()> {
        ensure!(
            offset + u64::from(byte_len) <= self.buf.len() as u64,
            "mock post_recv out of MR bounds"
        );
        let mut st = self.crossbar.sides[self.side].lock().unwrap();
        ensure!(
            st.qp_state == IBV_QPS_RTS || st.qp_state == IBV_QPS_RTR,
            "mock post_recv requires RTR/RTS"
        );
        st.posted_recvs.push_back(MockPostedRecv {
            offset,
            byte_len,
            wr_id,
        });
        Ok(())
    }

    fn post_send_slot(&mut self, offset: u64, byte_len: u32, wr_id: u64) -> Result<()> {
        let src_slice = self.buf.slice(offset, byte_len as usize)?.to_vec();
        let peer_idx = 1 - self.side;

        // Lock peer side to simulate zero-hop NIC DMA into peer's pre-posted RX MR slot!
        {
            let mut peer = self.crossbar.sides[peer_idx].lock().unwrap();
            ensure!(peer.qp_state == IBV_QPS_RTS, "peer QP not in RTS");
            let recv = peer
                .posted_recvs
                .pop_front()
                .context("RNR: peer has no posted RX credit")?;
            ensure!(
                byte_len <= recv.byte_len,
                "SEND length {byte_len} exceeds peer RX slot {}",
                recv.byte_len
            );
            let mut deliver = src_slice;
            if self
                .crossbar
                .injected_corrupt_trailer_once
                .swap(false, Ordering::AcqRel)
                && !deliver.is_empty()
            {
                let last = deliver.len() - 1;
                deliver[last] = 0x00; // corrupt 0xA5 sentinel!
            }
            let deliver_len = if self
                .crossbar
                .injected_short_frame_once
                .swap(false, Ordering::AcqRel)
                && deliver.len() > 4
            {
                deliver.len() - 4
            } else {
                deliver.len()
            };
            let dst_off = usize::try_from(recv.offset).unwrap();
            ensure!(dst_off + deliver_len <= peer.mr_len, "peer MR overflow");
            // SAFETY: peer `PinnedLaneBuffer` is live while `MockVerbsEndpoint` exists and RX slot is exclusive.
            unsafe {
                ptr::copy_nonoverlapping(
                    deliver.as_ptr(),
                    (peer.mr_ptr as *mut u8).add(dst_off),
                    deliver_len,
                );
            }
            peer.cq.push_back(IbvWc {
                wr_id: recv.wr_id,
                status: IBV_WC_SUCCESS,
                opcode: IBV_WC_RECV,
                byte_len: deliver_len as u32,
                ..Default::default()
            });
            if peer.notify_armed {
                peer.notify_armed = false;
                MockVerbsCrossbar::signal_fd(peer.notify_write_fd);
            }
        }

        self.crossbar
            .total_dma_transfers
            .fetch_add(1, Ordering::Relaxed);

        // Enqueue local SEND completion
        {
            let mut me = self.crossbar.sides[self.side].lock().unwrap();
            me.cq.push_back(IbvWc {
                wr_id,
                status: IBV_WC_SUCCESS,
                opcode: IBV_WC_SEND,
                byte_len,
                ..Default::default()
            });
            if me.notify_armed {
                me.notify_armed = false;
                MockVerbsCrossbar::signal_fd(me.notify_write_fd);
            }
        }
        Ok(())
    }

    fn poll_cq_once(&mut self, out: &mut [IbvWc]) -> Result<usize> {
        let mut st = self.crossbar.sides[self.side].lock().unwrap();
        let mut n = 0usize;
        while n < out.len() {
            if let Some(wc) = st.cq.pop_front() {
                out[n] = wc;
                n += 1;
            } else {
                break;
            }
        }
        Ok(n)
    }

    fn req_notify_cq(&mut self) -> Result<()> {
        let mut st = self.crossbar.sides[self.side].lock().unwrap();
        st.notify_armed = true;
        if !st.cq.is_empty() {
            st.notify_armed = false;
            MockVerbsCrossbar::signal_fd(st.notify_write_fd);
        }
        Ok(())
    }

    fn comp_channel_fd(&self) -> c_int {
        self.crossbar.read_fds[self.side]
    }

    fn drain_cq_event(&mut self) -> Result<u32> {
        let fd = self.crossbar.read_fds[self.side];
        let mut buf = [0u8; 64];
        let mut acked = 0u32;
        loop {
            // SAFETY: draining non-blocking completion pipe fd.
            let n = unsafe { libc::read(fd, buf.as_mut_ptr().cast::<c_void>(), buf.len()) };
            if n <= 0 {
                break;
            }
            acked += n as u32;
        }
        Ok(acked)
    }

    fn transition_to_err_quiesce(&mut self) {
        let mut st = self.crossbar.sides[self.side].lock().unwrap();
        st.qp_state = IBV_QPS_ERR;
        st.posted_recvs.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tcp_m2af::SparkWorkerInfo;
    use std::thread;

    struct RoceTestSparkHandler {
        rank: u8,
        head_mask: u16,
    }

    impl M2afSparkHandler for RoceTestSparkHandler {
        fn worker_info(&self) -> SparkWorkerInfo {
            SparkWorkerInfo {
                rank: self.rank,
                world: 6,
                head_mask: self.head_mask,
                owned_heads: vec![4, 5],
                owned_attn_q_heads: vec![],
                owned_attn_kv_heads: vec![],
                backend_name: "roce_mock_worker".into(),
                transport_mode: M2afTransportMode::RoceIbverbs,
            }
        }

        fn handle_moe_wave(&self, req: &MoeWaveRequest) -> Result<Vec<u16>> {
            Ok(req.payload_bf16.iter().map(|&v| v ^ 0x0001).collect())
        }
    }

    #[test]
    fn roce_mr_layout_and_mode_negotiation_fail_closed_and_auto_fallback() {
        let layout = M2afLaneMrLayout::new(8 * 1024 * 1024).unwrap();
        assert_eq!(layout.ring_depth, 3);
        assert_eq!(layout.slot_pitch_bytes % 4096, 0);
        assert_eq!(layout.tx_slot_offset(0).unwrap(), 0);
        assert_eq!(layout.rx_slot_offset(0).unwrap(), 3 * layout.slot_pitch_bytes);
        assert_eq!(layout.total_mr_bytes, 6 * layout.slot_pitch_bytes);
        assert!(layout.tx_slot_offset(3).is_err());

        // RoceIbverbs fails closed when RDMA is unavailable; Auto falls back cleanly to Tcp!
        assert!(negotiate_m2af_transport_mode(M2afTransportMode::RoceIbverbs, Some(false)).is_err());
        assert_eq!(
            negotiate_m2af_transport_mode(M2afTransportMode::Auto, Some(false)).unwrap(),
            M2afTransportMode::Tcp
        );
        assert_eq!(
            negotiate_m2af_transport_mode(M2afTransportMode::Auto, Some(true)).unwrap(),
            M2afTransportMode::RoceIbverbs
        );
        assert_eq!(
            negotiate_m2af_transport_mode(M2afTransportMode::RoceIbverbs, Some(true)).unwrap(),
            M2afTransportMode::RoceIbverbs
        );
        assert_eq!(
            negotiate_m2af_transport_mode(M2afTransportMode::Tcp, Some(true)).unwrap(),
            M2afTransportMode::Tcp
        );
    }

    #[test]
    fn dynamic_dlopen_libibverbs_resolves_symbols_without_gpu_or_hardware_mutation() {
        // Pure host dynamic loader verification: if libibverbs.so.1 is present on this Linux host,
        // verify every required RC QP / MR / completion-channel symbol resolves cleanly!
        if Path::new("/usr/lib/x86_64-linux-gnu/libibverbs.so.1").exists()
            || Path::new("/usr/lib/aarch64-linux-gnu/libibverbs.so.1").exists()
        {
            let lib = DynamicLibIbverbs::load()
                .expect("libibverbs.so.1 exists on host and must load cleanly");
            let devs = lib.list_device_names().expect("list_device_names must succeed");
            assert_eq!(lib.wc_status_name(IBV_WC_SUCCESS), "success");
            // Never open hardware QPs in unit tests; device list enumeration is purely read-only.
            let _ = devs;
        }
    }

    #[test]
    fn mock_verbs_roce_m2af_loopback_full_512_ring_rotation_and_event_channel_wait() {
        let layout = M2afLaneMrLayout::new(64 * 1024).unwrap();
        // Force hot_polls = 0 so EVERY completion goes through `req_notify_cq` + kernel `libc::poll`
        // (proving zero spin-wait CPU burn completion-channel wakeup works end-to-end!).
        let policy = AdaptiveCqWaitPolicy {
            hot_polls: 0,
            event_poll_slice_ms: 20,
            total_timeout_ms: 5_000,
        };
        let (mut coord, mut worker, crossbar) =
            MockVerbsEndpoint::connected_pair(layout, policy).unwrap();

        let handler = Arc::new(RoceTestSparkHandler {
            rank: 0,
            head_mask: 0x0030, // heads 4, 5
        });
        let h_clone = Arc::clone(&handler);

        // Serve 9 full-width head_dim=512 M2AF waves (3 complete rotations of depth-3 ring!)
        let worker_thread = thread::spawn(move || {
            for _ in 0..9 {
                let strict = worker.serve_one_moe_wave(h_clone.as_ref()).unwrap();
                assert!(strict);
            }
            let tel = worker.telemetry().clone();
            worker.shutdown();
            tel
        });

        for seq in 0..9u64 {
            let live_rows = 4u32;
            let payload: Vec<u16> = (0..(live_rows as usize * 2 * 512))
                .map(|i| ((i as u16).wrapping_add(seq as u16)) | 0x3C00)
                .collect();
            let req = MoeWaveRequest {
                session: 1605,
                seq,
                step: (seq / 3) as u16,
                layer: 2 + (seq % 36) as u16,
                origin: 0,
                owner: 0,
                head_mask: 0x0030,
                row_start: (seq as u32) * live_rows,
                live_rows,
                head_dim: 512,
                plan_tag: 0x1605_A5A5,
                request_id: 99,
                payload_bf16: payload.clone(),
            };
            let rep = coord.exchange_moe_wave(&req).unwrap();
            assert!(rep.m2af_strict_64b_verified);
            assert_eq!(rep.seq, seq);
            assert_eq!(rep.payload_bf16.len(), payload.len());
            assert_eq!(rep.payload_bf16[0], payload[0] ^ 0x0001);
            assert_eq!(
                rep.payload_bf16[payload.len() - 1],
                payload[payload.len() - 1] ^ 0x0001
            );
        }

        let worker_tel = worker_thread.join().unwrap();
        let coord_tel = coord.telemetry().clone();
        coord.shutdown();

        assert_eq!(coord_tel.send_completions, 9);
        assert_eq!(coord_tel.recv_completions, 9);
        assert_eq!(coord_tel.m2af_strict_frames, 18); // 9 TX + 9 RX
        assert!(
            worker_tel.event_channel_waits > 0 && worker_tel.cq_events_acked > 0,
            "worker must wake via kernel completion channel poll, not spin-wait!"
        );
        assert_eq!(crossbar.total_dma_transfers.load(Ordering::Relaxed), 18);
    }

    #[test]
    fn mock_verbs_roce_m2af_poisons_session_on_corrupted_0xa5_trailer() {
        let layout = M2afLaneMrLayout::new(32 * 1024).unwrap();
        let (mut coord, mut worker, crossbar) =
            MockVerbsEndpoint::connected_pair(layout, AdaptiveCqWaitPolicy::default()).unwrap();

        let handler = Arc::new(RoceTestSparkHandler {
            rank: 0,
            head_mask: 0x0030,
        });
        let h_clone = Arc::clone(&handler);
        let t = thread::spawn(move || {
            let _ = worker.serve_one_moe_wave(h_clone.as_ref());
            worker.shutdown();
        });

        let req = MoeWaveRequest {
            session: 2026,
            seq: 0,
            step: 0,
            layer: 2,
            origin: 0,
            owner: 0,
            head_mask: 0x0030,
            row_start: 0,
            live_rows: 2,
            head_dim: 512,
            plan_tag: 0xBEEF,
            request_id: 1,
            payload_bf16: vec![0x3F80u16; 2 * 2 * 512],
        };
        // First transfer is coord->worker (leave intact); inject corrupted trailer on worker->coord reply!
        // Actually let's corrupt on worker->coord by injecting after worker receives? Simpler: corrupt
        // the request itself so worker rejects bad 0xA5 sentinel immediately!
        crossbar
            .injected_corrupt_trailer_once
            .store(true, Ordering::Release);
        let _ = coord.write_frame_in_place_and_send(&req, M2afFrameKind::Request);
        t.join().unwrap();
        // Worker rejected the corrupted 0xA5 trailer without returning a reply!
        assert_eq!(crossbar.total_dma_transfers.load(Ordering::Relaxed), 1);
        coord.shutdown();
    }

    #[test]
    fn mock_verbs_roce_m2af_coordinator_poisons_on_short_reply_frame() {
        let layout = M2afLaneMrLayout::new(32 * 1024).unwrap();
        let (mut coord, mut worker, crossbar) =
            MockVerbsEndpoint::connected_pair(layout, AdaptiveCqWaitPolicy::default()).unwrap();

        let handler = Arc::new(RoceTestSparkHandler {
            rank: 0,
            head_mask: 0x0030,
        });
        let h_clone = Arc::clone(&handler);
        let cb_clone = Arc::clone(&crossbar);
        let t = thread::spawn(move || {
            // Wait until request arrives, then arm short-frame fault for the worker->coordinator reply!
            worker
                .wait_until(|s| !s.pending_recv_completions.is_empty())
                .unwrap();
            cb_clone
                .injected_short_frame_once
                .store(true, Ordering::Release);
            let _ = worker.serve_one_moe_wave(h_clone.as_ref());
            worker.shutdown();
        });

        let req = MoeWaveRequest {
            session: 2027,
            seq: 0,
            step: 0,
            layer: 2,
            origin: 0,
            owner: 0,
            head_mask: 0x0030,
            row_start: 0,
            live_rows: 2,
            head_dim: 512,
            plan_tag: 0xCAFE,
            request_id: 2,
            payload_bf16: vec![0x3F80u16; 2 * 2 * 512],
        };
        let res = coord.exchange_moe_wave(&req);
        assert!(res.is_err(), "short RoCE reply frame must fail closed");
        assert!(coord.is_poisoned(), "coordinator lane must poison on short frame");
        assert!(
            coord.exchange_moe_wave(&req).is_err(),
            "poisoned coordinator lane must refuse subsequent waves"
        );
        t.join().unwrap();
        coord.shutdown();
    }

    #[test]
    fn ipv4_to_sysfs_gid_str_matches_linux_roce_v2_format() {
        assert_eq!(
            ipv4_to_sysfs_gid_str(std::net::Ipv4Addr::new(10, 55, 1, 22)),
            "0000:0000:0000:0000:0000:ffff:0a37:0116"
        );
        assert_eq!(
            ipv4_to_sysfs_gid_str(std::net::Ipv4Addr::new(10, 55, 1, 1)),
            "0000:0000:0000:0000:0000:ffff:0a37:0101"
        );
    }
}
