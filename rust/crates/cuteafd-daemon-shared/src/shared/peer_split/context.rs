//! The token-split (`context`) attention exchange between the two coordinator
//! GPUs (PLAN.md "v3 attention placement without latent replication", section
//! 1; K2).
//!
//! **Page owners.** Page `j` of every sequence lives on GPU `j mod 2` by its
//! logical index ([`page_owner`]). The prefix cache's parity pool hands it an
//! id of the same parity, and the id's local index on that GPU is `id >> 1`
//! ([`local_pages`]).
//!
//! **Exchanges.** Three per context layer, each with its own flag per
//! (layer parity, lane) slot ([`slot`]). Every one is an SM push into the
//! peer's receive buffer that publishes a device-side sequence, matched by a
//! spinning acquire wait on the receiving stream, as [`super::PeerExchange`]
//! does. So there is no host round trip and no event, and the exchanges
//! replay inside per-device decode graphs.
//! - **Query.** Each GPU produces its own heads' absorbed query `[R, H/2, D]`.
//!   [`ContextExchange::push_query`] writes it into this GPU's half of the
//!   assembled `[R, H, D]` buffer (GPU0's heads first) and into the same half
//!   of the peer's buffer, in one launch. [`ContextExchange::wait_query`]
//!   returns the assembled buffer the partial kernel reads.
//! - **Candidates** (indexer layers). Each GPU's scored top-k over its own
//!   pages (FP32 scores and global logical indices, `[R, K]` each) goes into
//!   its half of the assembled `[R, 2K]` score and index lists, GPU0's run
//!   first, which is what `dsa_candidate_merge` reads.
//! - **Partial.** Each GPU computes all heads over its local selection, then
//!   pushes the normalized BF16 partial and FP32 base-2 LSE of the peer's heads
//!   (`[R, H/2, 512]` + `[R, H/2]`). [`ContextExchange::wait_partial`] returns
//!   the peer's partial of this GPU's heads, and [`combine_order`] puts the
//!   operands of `lse_combine2` in the fixed order: GPU0's partial, then
//!   GPU1's.
//!
//! **Order.** A wait is queued only after this GPU queued every push the peer
//! needs before it can produce what the wait expects (`order::fixtures`
//! checks the context decode schedule). Buffers alternate by layer parity, so
//! a push never lands on rows the receiver may still read. The receiver
//! consumes slot `s` before its own next push on slot `s`, and the sender's
//! next push on `s` waits behind its own wait on that slot two layers later.
//!
//! **Storage.** One allocation per GPU, laid out by
//! [`ContextExchangeLayout`]: exactly the solver's "context exchange"
//! demand.
//!
//! **Lifetime.** The owner drains both streams before dropping this. Terminal
//! abort reuses the head split's words ([`super::PeerExchange::abort_word`]),
//! so the owning `PeerExchange` must outlive this exchange: drop this first.
use super::{on_device, RankDevice};
use crate::shared::memory::DeviceAllocation;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::peer_exchange::PeerPlane;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::{placement::ContextBuffers, placement::ContextExchangeLayout, placement::CONTEXT_EXCHANGES};
use std::ffi::c_void;
use crate::shared::memory::Tag;

/// The GPU that owns logical page `page` of any sequence.
pub fn page_owner(page: usize) -> usize {
    page % 2
}

/// The (context ordinal parity, lane) slot on decode lane `lane`. Count only
/// context layers when they interleave with other attention kinds.
pub fn slot(context_index: usize, lane: usize) -> usize {
    2 * lane + context_index % 2
}

/// `rank`'s compact half table of a sequence: the local page index of each
/// logical page it owns (`j = rank, rank + 2, ...`), as the scored top-k
/// (`page_stride` 2, `page_offset` rank), the candidate merge and the staging
/// gather read it.
pub fn local_pages(pages: &[u32], rank: usize) -> Result<Vec<u32>> {
    pages.iter().enumerate().skip(rank).step_by(2).map(|(j, &id)| {
        ensure!(id as usize & 1 == page_owner(j), "logical page {j} has page id {id} of the wrong parity");
        Ok(id >> 1)
    }).collect()
}

/// Rows of a sequence's first `len` rows that live on `rank`'s pages.
pub fn shard_rows(len: usize, page_rows: usize, rank: usize) -> usize {
    let (full, tail) = (len / page_rows, len % page_rows);
    let full_mine = if rank == 0 { full.div_ceil(2) } else { full / 2 };
    full_mine * page_rows + if tail > 0 && page_owner(full) == rank { tail } else { 0 }
}

/// The operands of `lse_combine2` on `rank` for its heads: GPU0's partial
/// first, then GPU1's, whichever GPU runs the combine.
pub fn combine_order<T>(rank: usize, own: T, received: T) -> [T; 2] {
    if rank == 0 { [own, received] } else { [received, own] }
}


/// One cache plane within an ownership unit. Its row coordinates can differ
/// from token coordinates (pooled index keys use one row per four tokens).
#[derive(Debug, Clone, Copy)]
pub struct CommitPlane {
    pub first: usize,
    pub rows: usize,
    pub rows_per_unit: usize,
    pub row_bytes: usize,
    pub base: usize,
    pub unit_bytes: usize,
}

/// Staging-to-pool copies, one `[source | destination | bytes]` list per plane.
/// All lists are zero-padded to `limit`, and counts may differ between planes.
#[derive(Clone)]
pub struct CommitBlocks {
    pub table: Vec<u64>,
    pub counts: Vec<usize>,
}

/// Ownership and offset arithmetic shared by every gathered context prefill.
/// `pages` are parity pool IDs at logical unit positions, never physical IDs
/// guessed from a sequence. Callers upload once after draining table users.
pub fn commit_blocks(rank: usize, pages: &[u32], planes: &[CommitPlane], limit: usize)
    -> Result<CommitBlocks> {
    ensure!(rank < 2 && limit > 0, "commit needs rank 0/1 and positive capacity");
    let mut table = Vec::new();
    let mut counts = Vec::new();
    for plane in planes {
        ensure!(plane.rows_per_unit > 0 && plane.row_bytes > 0, "zero commit plane geometry");
        let end = plane.first.checked_add(plane.rows).context("commit rows overflow")?;
        let payload = plane.rows_per_unit.checked_mul(plane.row_bytes)
            .and_then(|n| plane.base.checked_add(n)).context("commit plane overflow")?;
        ensure!(payload <= plane.unit_bytes, "commit plane extends past its unit");
        ensure!(end.div_ceil(plane.rows_per_unit) <= pages.len(), "commit past the sequence's units");
        let mut lists: [Vec<u64>; 3] = Default::default();
        if plane.rows > 0 {
            for unit in (plane.first / plane.rows_per_unit..end.div_ceil(plane.rows_per_unit))
                .filter(|&unit| page_owner(unit) == rank) {
                let id = pages[unit];
                ensure!(id as usize % 2 == rank, "logical unit {unit} has id {id} of the wrong parity");
                let start = unit * plane.rows_per_unit;
                let first = plane.first.max(start) - start;
                let count = end.min(start.saturating_add(plane.rows_per_unit)) - start - first;
                let offset = plane.base.checked_add(first.checked_mul(plane.row_bytes).context("commit offset overflow")?)
                    .context("commit offset overflow")?;
                let address = |unit: usize| unit.checked_mul(plane.unit_bytes).and_then(|n| n.checked_add(offset))
                    .context("commit address overflow");
                lists[0].push(address(unit)? as u64);
                lists[1].push(address((id >> 1) as usize)? as u64);
                lists[2].push(count.checked_mul(plane.row_bytes).context("commit size overflow")? as u64);
            }
        }
        let count = lists[0].len();
        ensure!(count <= limit, "{count} commit units past {limit}");
        counts.push(count);
        table.extend(lists.into_iter().flat_map(|list| {
            let padding = limit - list.len();
            list.into_iter().chain(std::iter::repeat_n(0, padding))
        }));
    }
    Ok(CommitBlocks { table, counts })
}

/// Geometry of a contiguous-record context cache. Gather tables retain whole
/// tail pages so a restored prefix can append inside its last owned page.
#[derive(Debug, Clone, Copy)]
pub struct GatheredPrefill {
    pub page_rows: usize,
    pub row_bytes: usize,
    pub extent: usize,
}

#[derive(Clone)]
pub struct GatheredUnit {
    /// Compact owner tables; gather scatters them at stride two, offset owner.
    pub tables: [Vec<u32>; 2],
    pub history_pages: usize,
    pub commit: CommitBlocks,
}

impl GatheredPrefill {
    pub fn unit(&self, rank: usize, pages: &[u32], history: usize, first: usize,
        rows: usize, commit_limit: usize) -> Result<GatheredUnit> {
        ensure!(rank < 2 && self.page_rows > 0 && self.row_bytes > 0 && self.extent > 0,
            "invalid gathered context geometry/rank");
        let end = first.checked_add(rows).context("gathered context frontier overflow")?;
        ensure!(history <= first && first <= self.extent && end <= self.extent,
            "gathered context history/frontier exceeds admitted extent");
        let history_pages = history.div_ceil(self.page_rows);
        ensure!(end.div_ceil(self.page_rows) <= pages.len(), "gathered context lacks sequence pages");
        let tables = [local_pages(&pages[..history_pages], 0)?, local_pages(&pages[..history_pages], 1)?];
        let page_bytes = self.page_rows.checked_mul(self.row_bytes).context("gathered page extent overflow")?;
        let commit = commit_blocks(rank, pages, &[CommitPlane { first, rows,
            rows_per_unit: self.page_rows, row_bytes: self.row_bytes, base: 0,
            unit_bytes: page_bytes }], commit_limit)?;
        Ok(GatheredUnit { tables, history_pages, commit })
    }
}

/// Eager multiquery arithmetic on logical staging; persistent pages stay owned.
/// Families bind kernels, while the recording backend uses this same sequence.
pub trait GatheredKernels {
    fn gather(&mut self, owner: usize) -> Result<()>;
    fn produce(&mut self) -> Result<()>;
    fn attention(&mut self) -> Result<()>;
    fn commit(&mut self) -> Result<()>;
    fn output(&mut self) -> Result<()>;
}

/// Runs one gathered prefill unit: both owners' history in, then produce, attention, commit and output.
///
/// Nothing makes `commit` wait for the other GPU's `gather` of the page both
/// touch when a unit starts inside it. That is safe for records whose scales lie
/// inside each row: the commit writes only the unit's rows, and the gathering GPU
/// overwrites its staged copy of those rows in `produce`, before any read. A
/// format that rewrites other bytes of a page (BMS block headers) must order the
/// two itself, as Hy4's seam page does. Rows before the unit's start are not
/// covered by this: a restore's copy of them is ordered by `PrefixCopies::pair`.
pub fn gathered_prefill_with(kernels: &mut impl GatheredKernels) -> Result<()> {
    for owner in 0..2 { kernels.gather(owner)?; }
    kernels.produce()?;
    kernels.attention()?;
    kernels.commit()?;
    kernels.output()
}

/// Partial value width (the latent's 512 BF16 values per head).
pub const PARTIAL_DIM: usize = 512;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Exchange {
    Query = 0,
    Candidates = 1,
    Partial = 2,
}

/// A slot's receive buffers on one GPU.
#[derive(Clone, Copy, Debug)]
pub struct SlotBuffers {
    /// Assembled query `[rows, 2, query_half]` (GPU0's heads first).
    pub query: *mut c_void,
    /// Assembled candidate scores `[rows, 2K]` f32, then indices `[rows, 2K]` i32.
    pub scores: *mut c_void,
    pub indices: *mut c_void,
    /// The peer's partial of this GPU's heads: BF16 `[rows, H/2, 512]`, then
    /// FP32 LSE `[rows, H/2]`.
    pub partial: *mut c_void,
    pub lse: *mut c_void,
}

pub struct ContextExchange<'a> {
    library: &'a NativeLibrary,
    ranks: [RankDevice; 2],
    layout: ContextExchangeLayout,
    /// One allocation per GPU: the slots' buffers, then the control words.
    storage: [DeviceAllocation<'a>; 2],
    /// Preloaded SM row-copy handles per rank for zero-waste `*live_rows_ptr` pushes,
    /// preserving any per-rank initialization diagnostic so fixed-row mode still starts
    /// cleanly while live Context admission fails closed with the real cause.
    row_copy: [std::result::Result<cuteafd_ffi::DeviceRowCopy<'a>, String>; 2],
    /// Whether the loaded native library exports single-launch fused
    /// `cuteafd_peer_push_planes_live` (resolved once in [`Self::new`]).
    has_fused_live: bool,
    /// Terminal abort words of the owning head split, per rank.
    abort: Option<[*const u32; 2]>,
}

impl<'a> ContextExchange<'a> {
    pub fn allocation_buffers(&self) -> [cuteafd_ffi::CuteafdDeviceBuffer; 2] {
        self.storage.each_ref().map(|owner| owner.buffer)
    }

    /// Allocates the exchange `buffers` describes on both GPUs (zeroed),
    /// enabling peer access both ways; `ranks[0]`'s device must be current,
    /// and is again on return. `abort`: the head split's terminal abort words
    /// ([`super::PeerExchange::abort_word`]), which waits then honor.
    pub fn new(library: &'a NativeLibrary, ranks: [RankDevice; 2], buffers: &ContextBuffers,
        abort: Option<[*const u32; 2]>) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("context-exchange");
        ensure!(ranks[0].device != ranks[1].device, "a context split exchanges between two GPUs");
        let layout = ContextExchangeLayout::new(buffers);
        ensure!(layout.slots > 0 && layout.rows > 0, "context exchange needs decode rows and a lane");
        ensure!(layout.query_bytes % 16 == 0 && layout.candidate_bytes % 16 == 0 && layout.partial_bytes % 16 == 0,
            "context exchange rows must be 16-byte multiples");
        ensure!(layout.candidate_bytes % 8 == 0, "a candidate is an FP32 score and an i32 index");
        let heads = layout.partial_bytes / (PARTIAL_DIM as u64 * 2 + 4);
        ensure!(heads > 0 && heads * (PARTIAL_DIM as u64 * 2 + 4) == layout.partial_bytes && heads % 4 == 0,
            "partial rows of {} B are not [H, 512] BF16 + [H] FP32", layout.partial_bytes);
        let bytes = usize::try_from(layout.bytes().context("context exchange bytes overflow")?)?;
        let side = |rank: usize| -> Result<(DeviceAllocation<'a>, std::result::Result<cuteafd_ffi::DeviceRowCopy<'a>, String>)> {
            on_device(library, ranks[rank].device, || {
                library.cuda_enable_peer(ranks[1 - rank].device)?;
                library.peer_exchange_initialize()?;
                let row_copy = library.device_row_copy().map_err(|error| format!("{error:#}"));
                let allocation = DeviceAllocation::new(library, bytes, Tag::transport("shared/context-exchange"))?;
                library.cuda_zero_bytes(allocation.buffer, bytes)?;
                Ok((allocation, row_copy))
            })
        };
        let (storage0, copy0) = side(0)?;
        let (storage1, copy1) = side(1)?;
        let has_fused_live = library.has_peer_push_planes_live();
        Ok(Self {
            library,
            ranks,
            layout,
            storage: [storage0, storage1],
            row_copy: [copy0, copy1],
            has_fused_live,
            abort,
        })
    }

    /// Verify that both ranks can issue zero-waste `*live_rows_ptr` Context pushes
    /// (preferring fused `cuteafd_peer_push_planes_live`, preloaded by `peer_exchange_initialize`
    /// in [`Self::new`], and falling back to per-rank SM `row_copy` handles otherwise).
    pub fn check_live_ready(&self) -> Result<()> {
        if self.has_fused_live {
            return Ok(());
        }
        check_live_row_copy_handles(&self.row_copy, cuteafd_ffi::DeviceRowCopy::has_live)
    }

    /// Bytes allocated on each GPU (the solver charged exactly this).
    pub fn bytes(&self) -> usize {
        self.storage[0].buffer.bytes
    }

    pub fn layout(&self) -> ContextExchangeLayout {
        self.layout
    }

    /// Heads per GPU (`H/2`).
    pub fn heads(&self) -> usize {
        (self.layout.partial_bytes / (PARTIAL_DIM as u64 * 2 + 4)) as usize
    }

    /// Candidates per GPU (`K`).
    pub fn topk(&self) -> usize {
        (self.layout.candidate_bytes / 8) as usize
    }

    fn slot_stride(&self) -> usize {
        let [q, c, p] = self.layout.slot_bytes().expect("checked in new");
        (q + c + p) as usize
    }

    fn base(&self, rank: usize, slot: usize) -> Result<*mut u8> {
        ensure!(rank < 2 && (slot as u64) < self.layout.slots, "context slot {slot} of {} on rank {rank}", self.layout.slots);
        // SAFETY: the offset stays inside the allocation sized by the layout.
        Ok(unsafe { self.storage[rank].buffer.ptr.cast::<u8>().add(slot * self.slot_stride()) })
    }

    /// Rank `rank`'s receive buffers of `slot`.
    pub fn buffers(&self, rank: usize, slot: usize) -> Result<SlotBuffers> {
        let base = self.base(rank, slot)?;
        let rows = self.layout.rows as usize;
        let [q, c, _] = self.layout.slot_bytes().expect("checked in new").map(|b| b as usize);
        let half_lists = rows * 2 * self.topk() * 4;
        let partial_values = rows * self.heads() * PARTIAL_DIM * 2;
        debug_assert_eq!(c, 2 * half_lists);
        // SAFETY: every offset lies inside this slot's region (layout).
        unsafe {
            Ok(SlotBuffers {
                query: base.cast(),
                scores: base.add(q).cast(),
                indices: base.add(q + half_lists).cast(),
                partial: base.add(q + c).cast(),
                lse: base.add(q + c + partial_values).cast(),
            })
        }
    }

    /// Control words of (`slot`, `exchange`) on `rank`: `[0]` the sequence the
    /// peer publishes, `[1..3]` this GPU's send state, `[3]` its receive state.
    fn control(&self, rank: usize, slot: usize, exchange: Exchange) -> *mut u32 {
        let words = self.slot_stride() * self.layout.slots as usize;
        let index = slot * CONTEXT_EXCHANGES as usize + exchange as usize;
        // SAFETY: the control block follows the slots inside the allocation (layout).
        unsafe { self.storage[rank].buffer.ptr.cast::<u8>().add(words + index * 16).cast() }
    }

    fn check_rows(&self, rows: usize) -> Result<()> {
        ensure!(rows > 0 && rows as u64 <= self.layout.rows, "context exchange of {rows} rows (capacity {})", self.layout.rows);
        Ok(())
    }

    /// Queues `planes` on `from`'s stream, then the next sequence of (`slot`,
    /// `exchange`) into the peer's flag.
    fn push(&self, from: usize, slot: usize, exchange: Exchange, planes: &[PeerPlane]) -> Result<()> {
        let to = 1 - from;
        let link = (self.control(to, slot, exchange), self.control(from, slot, exchange).wrapping_add(1));
        // SAFETY: peer access is enabled both ways (new); every plane's source is
        // final on this stream and unchanged until later work on it; local and
        // peer destinations are this exchange's buffers, read by their GPU only
        // after the matching wait (local ones are stream-ordered after the push).
        on_device(self.library, self.ranks[from].device, || unsafe {
            self.library.peer_push_planes(planes, Some(link), 0, self.ranks[from].stream)
        })
    }

    fn validate_live_plane(&self, dst_rank: usize, plane: PeerPlane, live_addr: usize) -> Result<ValidatedLivePlane> {
        ensure!(dst_rank < 2, "context live-row destination rank {dst_rank} out of bounds");
        validate_live_plane_bounds(self.storage[dst_rank].buffer, plane, live_addr)
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::push`]: copies only rows
    /// `0..min(rows, *live_rows_ptr)` for each plane and publishes the exact same
    /// (`slot`, `exchange`) sequence flag. Uses the single-launch fused
    /// `cuteafd_peer_push_planes_live` kernel when available, falling back to
    /// `cuteafd_peer_copy_rows_live_async` + a 0-row signal push on older libraries.
    ///
    /// # Safety
    /// `live_rows_ptr` must be a non-null, 4-byte aligned, initialized device `u32` on
    /// `from`'s device whose producer is ordered before this push, disjoint from exchange
    /// destinations, with no concurrent writes through completion and every CUDA graph replay.
    unsafe fn push_live(
        &self,
        from: usize,
        slot: usize,
        exchange: Exchange,
        planes: &[(usize, PeerPlane)],
        live_rows_ptr: *const u32,
    ) -> Result<()> {
        ensure!(!live_rows_ptr.is_null(), "context live-row push requires non-null live_rows_ptr");
        let live_addr = live_rows_ptr as usize;
        ensure!(live_addr.is_multiple_of(4) && live_addr.checked_add(4).is_some(),
            "context live-row push live_rows_ptr alignment/overflow");
        let to = 1 - from;
        let link = (self.control(to, slot, exchange), self.control(from, slot, exchange).wrapping_add(1));
        if self.has_fused_live && (1..=cuteafd_ffi::peer_exchange::PEER_MAX_PLANES).contains(&planes.len()) {
            let mut raw_planes = Vec::with_capacity(planes.len());
            for &(dst_rank, plane) in planes {
                let _ = self.validate_live_plane(dst_rank, plane, live_addr)?;
                raw_planes.push(plane);
            }
            // SAFETY: peer access is enabled both ways (`new`); every plane destination lies
            // inside this exchange's persistent storage and is disjoint from `live_rows_ptr`;
            // sources and `live_rows_ptr` are stream-ordered and live through replay.
            return on_device(self.library, self.ranks[from].device, || unsafe {
                self.library.peer_push_planes_live(&raw_planes, Some(link), 0, live_rows_ptr, self.ranks[from].stream)
            });
        }
        let copy = match &self.row_copy[from] {
            Ok(copy) => copy,
            Err(error) => anyhow::bail!(
                "context live-row push rank {from} device_row_copy initialization failed: {error}"
            ),
        };
        ensure!(copy.has_live(), "native library lacks cuteafd_peer_copy_rows_live_async");
        const SIGNAL_ONLY: [PeerPlane; 1] = [PeerPlane {
            destination: std::ptr::null_mut(),
            source: std::ptr::null(),
            rows: 0,
            row_bytes: 0,
            destination_pitch: 0,
            source_pitch: 0,
        }];
        on_device(self.library, self.ranks[from].device, || {
            let stream = self.ranks[from].stream;
            for &(dst_rank, plane) in planes {
                let validated = self.validate_live_plane(dst_rank, plane, live_addr)?;
                let dst_buf = cuteafd_ffi::CuteafdDeviceBuffer {
                    ptr: plane.destination,
                    bytes: validated.dst_bytes,
                    device_id: self.ranks[dst_rank].device,
                    flags: 0,
                };
                let src_buf = cuteafd_ffi::CuteafdDeviceBuffer {
                    ptr: plane.source.cast_mut(),
                    bytes: validated.src_bytes,
                    device_id: self.ranks[from].device,
                    flags: 0,
                };
                // SAFETY: peer access is enabled both ways (`new`); `dst_buf` lies inside
                // this exchange's persistent storage; `src_buf` and `live_rows_ptr` are
                // stream-ordered and live through completion and every graph replay.
                unsafe {
                    copy.launch_rows_live(
                        dst_buf, src_buf, validated.width, validated.rows,
                        validated.dst_pitch, validated.src_pitch, live_rows_ptr, stream,
                    )?;
                }
            }
            // SAFETY: every prior `launch_rows_live` into the peer executes `__threadfence_system()`
            // before completing on this exact stream (planes kept on this device are read only here); this 0-row signal launch publishes the sequence
            // to `flag` with system-scope release semantics on the same link as `push`.
            unsafe {
                self.library.peer_push_planes(&SIGNAL_ONLY, Some(link), 1, stream)
            }
        })
    }

    /// Queues on `at`'s stream: wait for the peer's next push of (`slot`, `exchange`).
    fn wait(&self, at: usize, slot: usize, exchange: Exchange) -> Result<()> {
        let flag = self.control(at, slot, exchange);
        let recv_state = flag.wrapping_add(3);
        // SAFETY: this GPU's control words; the matching push is queued by the
        // peer before or after, in the order `order::fixtures` checks.
        on_device(self.library, self.ranks[at].device, || unsafe {
            match self.abort {
                Some(words) => self.library.peer_wait_abortable(flag, recv_state, words[at], self.ranks[at].stream),
                None => self.library.peer_wait(flag, recv_state, self.ranks[at].stream),
            }
        })
    }

    /// Plane of `rows` rows of `width` bytes from `source` (`pitch` apart) into
    /// column `column` of rows `row_pitch` apart at `destination`.
    fn plane(destination: *mut c_void, column: usize, row_pitch: usize, source: *const c_void, pitch: usize,
        rows: usize, width: usize) -> PeerPlane {
        PeerPlane {
            // SAFETY (pointer arithmetic only): inside the destination row.
            destination: unsafe { destination.cast::<u8>().add(column) }.cast(),
            source,
            rows: rows as u64,
            row_bytes: width as u64,
            destination_pitch: row_pitch as u64,
            source_pitch: pitch as u64,
        }
    }

    /// Queues on `rank`'s stream: this GPU's query half `[rows, H/2, D]`
    /// (`source`, rows `pitch` apart) into its half of both GPUs' assembled
    /// query, then the query flag. When `source` already is this GPU's half
    /// of its own assembled buffer (the producer wrote it there), only the
    /// peer copy runs.
    pub fn push_query(&self, rank: usize, slot: usize, source: *const c_void, pitch: usize, rows: usize) -> Result<()> {
        self.check_rows(rows)?;
        let (own, peer) = (self.buffers(rank, slot)?.query, self.buffers(1 - rank, slot)?.query);
        let planes = query_planes(rank, own, peer, source, pitch, rows, self.layout.query_bytes as usize);
        self.push(rank, slot, Exchange::Query, &planes)
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::push_query`].
    ///
    /// # Safety
    /// As [`Self::push_query`], plus when `live_rows_ptr` is non-null it must point to an
    /// initialized 4-byte aligned device `u32` on `rank`'s device whose producer is ordered
    /// before the push, disjoint from exchange destinations, with no concurrent writes through
    /// completion and every CUDA graph replay.
    pub unsafe fn push_query_live(&self, rank: usize, slot: usize, source: *const c_void, pitch: usize,
        rows: usize, live_rows_ptr: *const u32) -> Result<()> {
        if live_rows_ptr.is_null() {
            return self.push_query(rank, slot, source, pitch, rows);
        }
        self.check_rows(rows)?;
        let (own, peer) = (self.buffers(rank, slot)?.query, self.buffers(1 - rank, slot)?.query);
        let planes = query_plane_targets(rank, own, peer, source, pitch, rows, self.layout.query_bytes as usize);
        // SAFETY: caller upholds `live_rows_ptr` ordering, lifetime, and disjointness.
        unsafe { dispatch_context_push(self, rank, slot, Exchange::Query, &planes, Some(live_rows_ptr)) }
    }

    /// [`Self::push_query`] of a layer whose half is `half` bytes per row (at most the
    /// exchange's): the assembled query is `[rows, H, D]` contiguous at that layer's width.
    pub fn push_query_width(&self, rank: usize, slot: usize, source: *const c_void, pitch: usize, rows: usize,
        half: usize) -> Result<()> {
        self.check_rows(rows)?;
        ensure!(half > 0 && half <= self.layout.query_bytes as usize && half % 16 == 0 && pitch >= half,
            "query half of {half} B outside the exchange's {} B", self.layout.query_bytes);
        let (own, peer) = (self.buffers(rank, slot)?.query, self.buffers(1 - rank, slot)?.query);
        let planes = query_planes(rank, own, peer, source, pitch, rows, half);
        self.push(rank, slot, Exchange::Query, &planes)
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::push_query_width`].
    ///
    /// # Safety
    /// As [`Self::push_query_live`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn push_query_width_live(&self, rank: usize, slot: usize, source: *const c_void, pitch: usize,
        rows: usize, half: usize, live_rows_ptr: *const u32) -> Result<()> {
        if live_rows_ptr.is_null() {
            return self.push_query_width(rank, slot, source, pitch, rows, half);
        }
        self.check_rows(rows)?;
        ensure!(half > 0 && half <= self.layout.query_bytes as usize && half % 16 == 0 && pitch >= half,
            "query half of {half} B outside the exchange's {} B", self.layout.query_bytes);
        let (own, peer) = (self.buffers(rank, slot)?.query, self.buffers(1 - rank, slot)?.query);
        let planes = query_plane_targets(rank, own, peer, source, pitch, rows, half);
        // SAFETY: caller upholds `live_rows_ptr` ordering, lifetime, and disjointness.
        unsafe { dispatch_context_push(self, rank, slot, Exchange::Query, &planes, Some(live_rows_ptr)) }
    }

    /// Queues the wait for the peer's query half on `rank`'s stream; returns
    /// the assembled `[rows, H, D]` query, valid on that stream after the wait.
    pub fn wait_query(&self, rank: usize, slot: usize) -> Result<*mut c_void> {
        self.wait(rank, slot, Exchange::Query)?;
        Ok(self.buffers(rank, slot)?.query)
    }

    /// Queues on `rank`'s stream: this GPU's scored candidates (`scores` f32
    /// and `indices` i32, `[rows, K]` each, rows contiguous) into its half of
    /// both GPUs' assembled `[rows, 2K]` lists (GPU0's run first), then the
    /// candidate flag.
    pub fn push_candidates(&self, rank: usize, slot: usize, scores: *const c_void, indices: *const c_void,
        rows: usize) -> Result<()> {
        self.check_rows(rows)?;
        let list = self.topk() * 4;
        let (own, peer) = (self.buffers(rank, slot)?, self.buffers(1 - rank, slot)?);
        let planes = candidate_plane_targets(rank, own, peer, scores, indices, rows, list)
            .map(|(_, plane)| plane);
        self.push(rank, slot, Exchange::Candidates, &planes)
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::push_candidates`].
    ///
    /// # Safety
    /// As [`Self::push_query_live`].
    pub unsafe fn push_candidates_live(&self, rank: usize, slot: usize, scores: *const c_void,
        indices: *const c_void, rows: usize, live_rows_ptr: *const u32) -> Result<()> {
        if live_rows_ptr.is_null() {
            return self.push_candidates(rank, slot, scores, indices, rows);
        }
        self.check_rows(rows)?;
        let list = self.topk() * 4;
        let (own, peer) = (self.buffers(rank, slot)?, self.buffers(1 - rank, slot)?);
        let planes = candidate_plane_targets(rank, own, peer, scores, indices, rows, list);
        // SAFETY: caller upholds `live_rows_ptr` ordering, lifetime, and disjointness.
        unsafe { dispatch_context_push(self, rank, slot, Exchange::Candidates, &planes, Some(live_rows_ptr)) }
    }

    /// Queues the wait for the peer's candidates on `rank`'s stream; returns
    /// the assembled (scores, indices) lists the candidate merge reads.
    pub fn wait_candidates(&self, rank: usize, slot: usize) -> Result<(*mut c_void, *mut c_void)> {
        self.wait(rank, slot, Exchange::Candidates)?;
        let buffers = self.buffers(rank, slot)?;
        Ok((buffers.scores, buffers.indices))
    }

    /// Queues on `rank`'s stream: its partial of the peer's heads (`partial`
    /// BF16 `[rows, H/2, 512]`, `lse` FP32 `[rows, H/2]`, both contiguous) into
    /// the peer's receive buffer, then the partial flag.
    pub fn push_partial(&self, rank: usize, slot: usize, partial: *const c_void, lse: *const c_void, rows: usize)
        -> Result<()> {
        self.check_rows(rows)?;
        let peer = self.buffers(1 - rank, slot)?;
        let planes = partial_plane_targets(rank, peer, partial, lse, rows, self.heads(), false)
            .map(|(_, plane)| plane);
        self.push(rank, slot, Exchange::Partial, &planes)
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::push_partial`]: uses row-wise
    /// partial (`[rows, H/2, 512]`) and LSE (`[rows, H/2]`) copies instead of flattening
    /// the bucket so inactive tail rows `>= *live_rows_ptr` are never copied.
    ///
    /// # Safety
    /// As [`Self::push_query_live`].
    pub unsafe fn push_partial_live(&self, rank: usize, slot: usize, partial: *const c_void, lse: *const c_void,
        rows: usize, live_rows_ptr: *const u32) -> Result<()> {
        if live_rows_ptr.is_null() {
            return self.push_partial(rank, slot, partial, lse, rows);
        }
        self.check_rows(rows)?;
        let peer = self.buffers(1 - rank, slot)?;
        let planes = partial_plane_targets(rank, peer, partial, lse, rows, self.heads(), true);
        // SAFETY: caller upholds `live_rows_ptr` ordering, lifetime, and disjointness.
        unsafe { dispatch_context_push(self, rank, slot, Exchange::Partial, &planes, Some(live_rows_ptr)) }
    }

    /// Queues the wait for the peer's partial of `rank`'s heads; returns
    /// (partial, lse), valid on that stream after the wait. Combine them with
    /// this GPU's own in [`combine_order`].
    pub fn wait_partial(&self, rank: usize, slot: usize) -> Result<(*mut c_void, *mut c_void)> {
        self.wait(rank, slot, Exchange::Partial)?;
        let buffers = self.buffers(rank, slot)?;
        Ok((buffers.partial, buffers.lse))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ValidatedLivePlane {
    rows: usize,
    width: usize,
    dst_pitch: usize,
    src_pitch: usize,
    dst_bytes: usize,
    src_bytes: usize,
}

fn validate_live_plane_bounds(
    storage: cuteafd_ffi::CuteafdDeviceBuffer,
    plane: PeerPlane,
    live_addr: usize,
) -> Result<ValidatedLivePlane> {
    let live_end = live_addr.checked_add(4)
        .context("context live-row push live_rows_ptr overflow")?;
    let rows = usize::try_from(plane.rows)?;
    let width = usize::try_from(plane.row_bytes)?;
    let dst_pitch = usize::try_from(plane.destination_pitch)?;
    let src_pitch = usize::try_from(plane.source_pitch)?;
    ensure!(rows > 0 && width > 0 && dst_pitch >= width && src_pitch >= width,
        "context live-row push invalid plane geometry");
    let dst_bytes = (rows - 1).checked_mul(dst_pitch).and_then(|n| n.checked_add(width))
        .context("context live-row destination extent overflow")?;
    let src_bytes = (rows - 1).checked_mul(src_pitch).and_then(|n| n.checked_add(width))
        .context("context live-row source extent overflow")?;
    ensure!(!plane.source.is_null(), "context live-row push requires non-null source");
    (plane.source as usize).checked_add(src_bytes)
        .context("context live-row source end overflow")?;
    let storage_start = storage.ptr as usize;
    let storage_end = storage_start.checked_add(storage.bytes)
        .context("context exchange storage end overflow")?;
    let dst_start = plane.destination as usize;
    let dst_end = dst_start.checked_add(dst_bytes)
        .context("context live-row destination end overflow")?;
    ensure!(dst_start >= storage_start && dst_end <= storage_end,
        "context live-row destination outside exchange storage");
    ensure!(dst_end <= live_addr || live_end <= dst_start,
        "context live-row push live_rows_ptr overlaps destination");
    Ok(ValidatedLivePlane { rows, width, dst_pitch, src_pitch, dst_bytes, src_bytes })
}

fn check_live_row_copy_handles<T>(
    handles: &[std::result::Result<T, String>; 2],
    has_live: impl Fn(&T) -> bool,
) -> Result<()> {
    let mut errors = Vec::new();
    for (rank, handle) in handles.iter().enumerate() {
        match handle {
            Ok(copy) if has_live(copy) => {}
            Ok(_) => errors.push(format!(
                "rank {rank}: native library lacks cuteafd_peer_copy_rows_live_async"
            )),
            Err(error) => errors.push(format!(
                "rank {rank}: device_row_copy initialization failed: {error}"
            )),
        }
    }
    ensure!(
        errors.is_empty(),
        "context exchange live row-copy unavailable: {}",
        errors.join("; ")
    );
    Ok(())
}

trait ContextPushSink {
    fn push_fixed(&self, from: usize, slot: usize, exchange: Exchange, planes: &[PeerPlane]) -> Result<()>;
    unsafe fn push_live(&self, from: usize, slot: usize, exchange: Exchange,
        planes: &[(usize, PeerPlane)], live_rows_ptr: *const u32) -> Result<()>;
}

impl ContextPushSink for ContextExchange<'_> {
    fn push_fixed(&self, from: usize, slot: usize, exchange: Exchange, planes: &[PeerPlane]) -> Result<()> {
        self.push(from, slot, exchange, planes)
    }
    unsafe fn push_live(&self, from: usize, slot: usize, exchange: Exchange,
        planes: &[(usize, PeerPlane)], live_rows_ptr: *const u32) -> Result<()> {
        // SAFETY: forwarded from `dispatch_context_push`.
        unsafe { ContextExchange::push_live(self, from, slot, exchange, planes, live_rows_ptr) }
    }
}

unsafe fn dispatch_context_push(
    sink: &impl ContextPushSink,
    from: usize,
    slot: usize,
    exchange: Exchange,
    planes: &[(usize, PeerPlane)],
    live_rows_ptr: Option<*const u32>,
) -> Result<()> {
    match live_rows_ptr.filter(|ptr| !ptr.is_null()) {
        Some(ptr) => {
            // SAFETY: caller guarantees `ptr` ordering, lifetime, and non-aliasing.
            unsafe { sink.push_live(from, slot, exchange, planes, ptr) }
        }
        None => {
            let fixed: Vec<PeerPlane> = planes.iter().map(|&(_, plane)| plane).collect();
            sink.push_fixed(from, slot, exchange, &fixed)
        }
    }
}

/// The copies assembling `rank`'s query half (`half` bytes per row of `source`, rows `pitch`
/// apart) into both GPUs' `[rows, 2 * half]` assembled queries `own` and `peer`; the own copy
/// is skipped when the producer already wrote it in place.
fn query_plane_targets(rank: usize, own: *mut c_void, peer: *mut c_void, source: *const c_void, pitch: usize,
    rows: usize, half: usize) -> Vec<(usize, PeerPlane)> {
    let row = 2 * half;
    let column = rank * half;
    let in_place = std::ptr::eq(source, own.cast::<u8>().wrapping_add(column).cast()) && pitch == row;
    let mut planes = vec![(1 - rank, ContextExchange::plane(peer, column, row, source, pitch, rows, half))];
    if !in_place {
        planes.push((rank, ContextExchange::plane(own, column, row, source, pitch, rows, half)));
    }
    planes
}

fn query_planes(rank: usize, own: *mut c_void, peer: *mut c_void, source: *const c_void, pitch: usize,
    rows: usize, half: usize) -> Vec<PeerPlane> {
    query_plane_targets(rank, own, peer, source, pitch, rows, half)
        .into_iter().map(|(_, plane)| plane).collect()
}

fn candidate_plane_targets(rank: usize, own: SlotBuffers, peer: SlotBuffers, scores: *const c_void,
    indices: *const c_void, rows: usize, list: usize) -> [(usize, PeerPlane); 4] {
    let column = rank * list;
    [
        (1 - rank, ContextExchange::plane(peer.scores, column, 2 * list, scores, list, rows, list)),
        (1 - rank, ContextExchange::plane(peer.indices, column, 2 * list, indices, list, rows, list)),
        (rank, ContextExchange::plane(own.scores, column, 2 * list, scores, list, rows, list)),
        (rank, ContextExchange::plane(own.indices, column, 2 * list, indices, list, rows, list)),
    ]
}

fn partial_plane_targets(rank: usize, peer: SlotBuffers, partial: *const c_void, lse: *const c_void,
    rows: usize, heads: usize, live: bool) -> [(usize, PeerPlane); 2] {
    let peer_rank = 1 - rank;
    if live {
        let partial_row = heads * PARTIAL_DIM * 2;
        let lse_row = heads * 4;
        [
            (peer_rank, ContextExchange::plane(peer.partial, 0, partial_row, partial, partial_row, rows, partial_row)),
            (peer_rank, ContextExchange::plane(peer.lse, 0, lse_row, lse, lse_row, rows, lse_row)),
        ]
    } else {
        let values = rows * heads * PARTIAL_DIM * 2;
        let lse_bytes = rows * heads * 4;
        [
            (peer_rank, ContextExchange::plane(peer.partial, 0, values, partial, values, 1, values)),
            (peer_rank, ContextExchange::plane(peer.lse, 0, lse_bytes, lse, lse_bytes, 1, lse_bytes)),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The query copies before per-layer widths existed (dev 3aa884aae, verbatim): the
    /// reference every existing family's exchange must still produce.
    fn legacy_query_planes(rank: usize, own: *mut c_void, peer: *mut c_void, source: *const c_void,
        pitch: usize, rows: usize, query_bytes: usize) -> Vec<PeerPlane> {
        let half = query_bytes;
        let row = 2 * half;
        let column = rank * half;
        let in_place = std::ptr::eq(source, own.cast::<u8>().wrapping_add(column).cast()) && pitch == row;
        let mut planes = vec![ContextExchange::plane(peer, column, row, source, pitch, rows, half)];
        if !in_place {
            planes.push(ContextExchange::plane(own, column, row, source, pitch, rows, half));
        }
        planes
    }

    fn fields(planes: &[PeerPlane]) -> Vec<[u64; 6]> {
        planes.iter().map(|p| [p.destination as u64, p.source as u64, p.rows, p.row_bytes,
            p.destination_pitch, p.source_pitch]).collect()
    }

    /// GLM 5.3, GLM 5.3 Flash and DeepSeek V4 (the families passing no width) get byte-for-byte
    /// the copies they had before the per-layer width: same destinations, sources, rows, widths
    /// and pitches, in place or not, on both ranks. Mistral Large 4's NoPE width assembles its
    /// own contiguous [rows, 64, 512] query inside the same buffer.
    #[test]
    fn default_query_width_is_the_previous_exchange_for_every_family() {
        // Per-rank query half bytes: GLM 32 x 576, GLM Flash 32 x 512, V4 Flash 32 x 512, V4 Pro 64 x 512.
        for half in [32 * 576 * 2, 32 * 512 * 2, 64 * 512 * 2] {
            let (own, peer) = (0x10_0000_0000usize as *mut c_void, 0x20_0000_0000usize as *mut c_void);
            for rank in 0..2 {
                for rows in [1, 7, 64] {
                    for (source, pitch) in [(0x30_0000_0000usize as *const c_void, half),
                        (own.cast::<u8>().wrapping_add(rank * half).cast_const().cast(), 2 * half)] {
                        assert_eq!(fields(&query_planes(rank, own, peer, source, pitch, rows, half)),
                            fields(&legacy_query_planes(rank, own, peer, source, pitch, rows, half)),
                            "half {half} rank {rank} rows {rows} pitch {pitch}");
                    }
                }
            }
        }
        // A narrower layer (ML4 NoPE) writes its own row layout, inside the widest buffer.
        let (wide, narrow) = (32 * 576 * 2, 32 * 512 * 2);
        let planes = query_planes(1, 0x1000usize as *mut c_void, 0x9000_0000usize as *mut c_void,
            0x5000_0000usize as *const c_void, narrow, 64, narrow);
        assert!(fields(&planes).iter().all(|p| p[3] == narrow as u64 && p[4] == 2 * narrow as u64));
        assert_eq!(planes[0].destination as usize, 0x9000_0000 + narrow);
        assert!(64 * 2 * narrow <= 64 * 2 * wide);
    }

    #[test]
    fn compact_pool_commit_planes_cover_each_owned_row_once() {
        // GLM Flash: 256 tokens per unit, 64 pooled index rows. Open tails
        // live in per-sequence state and are not committed as completed pools.
        let pages = [4u32, 9, 6, 11];
        let first = 253;
        let end = 773;
        let planes = [CommitPlane { first, rows: end - first, rows_per_unit: 256,
            row_bytes: 528, base: 0, unit_bytes: 256 * 528 },
            CommitPlane { first: first / 4, rows: end / 4 - first / 4, rows_per_unit: 64,
                row_bytes: 128, base: 0, unit_bytes: 64 * 132 },
            CommitPlane { first: first / 4, rows: end / 4 - first / 4, rows_per_unit: 64,
                row_bytes: 4, base: 64 * 128, unit_bytes: 64 * 132 }];
        let mut coverage = [vec![0; end], vec![0; end / 4], vec![0; end / 4]];
        for rank in 0..2 {
            let blocks = commit_blocks(rank, &pages, &planes, 3).unwrap();
            assert_eq!(blocks.table.len(), 27);
            for (kind, plane) in planes.iter().enumerate() {
                let lists = &blocks.table[kind * 9..][..9];
                for i in 0..blocks.counts[kind] {
                    let source = lists[i] as usize;
                    let unit = source / plane.unit_bytes;
                    let local_first = (source % plane.unit_bytes - plane.base) / plane.row_bytes;
                    let count = lists[6 + i] as usize / plane.row_bytes;
                    assert_eq!(page_owner(unit), rank);
                    assert_eq!(lists[3 + i] as usize, (pages[unit] >> 1) as usize * plane.unit_bytes
                        + plane.base + local_first * plane.row_bytes);
                    for row in unit * plane.rows_per_unit + local_first..unit * plane.rows_per_unit + local_first + count {
                        coverage[kind][row] += 1;
                    }
                }
            }
        }
        for (plane, coverage) in planes.iter().zip(coverage) {
            assert!(coverage[..plane.first].iter().all(|&n| n == 0));
            assert!(coverage[plane.first..].iter().all(|&n| n == 1));
        }
        assert!(commit_blocks(0, &[5], &planes[..1], 1).is_err());
        assert!(commit_blocks(0, &pages, &planes, 1).is_err());
        assert!(commit_blocks(2, &pages, &planes, 3).is_err());
    }

    #[test]
    fn partial_variants_follow_the_family_prefix_and_decode_rows() {
        // V4 Pro's second head range (h64) at 64 decode rows, beside a GLM and an m128 variant.
        let manifest = serde_json::json!({"programs": [
            {"name": "dsv4p_sparse_mla_partial_h64_s2_m64", "params": {"device_sm_counts": [170, 188],
                "row_caps": {"170": [64], "188": [64]}}},
            {"name": "dsv4p_sparse_mla_partial_h64_s16_m64", "params": {"device_sm_counts": [170, 188],
                "row_caps": {"170": [1, 8], "188": [1, 8]}}},
            {"name": "dsv4p_sparse_mla_partial_h64_s4_m128", "params": {"device_sm_counts": [188]}},
            {"name": "glm_sparse_mla_partial_h64_s4_m64", "params": {"device_sm_counts": [188]}},
            {"name": "dsv4p2_sparse_mla_partial_h64_s4_m64", "params": {"device_sm_counts": [188]}}]});
        let plans = cuteafd_core::coordinator_programs::attention_partial_programs(&manifest, "dsv4p", "", 64, 64, 188).unwrap();
        assert_eq!(plans, [(1, "dsv4p_sparse_mla_partial_h64_s16_m64".to_string()),
            (8, "dsv4p_sparse_mla_partial_h64_s16_m64".to_string()), (64, "dsv4p_sparse_mla_partial_h64_s2_m64".to_string())]);
        // Another row count selects only its own variants.
        assert_eq!(cuteafd_core::coordinator_programs::attention_partial_programs(&manifest, "dsv4p", "", 64, 128, 188).unwrap(),
            [(128, "dsv4p_sparse_mla_partial_h64_s4_m128".to_string())]);
        assert!(cuteafd_core::coordinator_programs::attention_partial_programs(&manifest, "dsv4p", "", 64, 128, 170).is_ok(), "the one variant serves any SM count");
        assert!(cuteafd_core::coordinator_programs::attention_partial_programs(&manifest, "dsv4p", "", 0, 64, 188).is_err(), "no head-0 variant");
        assert!(cuteafd_core::coordinator_programs::attention_partial_programs(&manifest, "dsv4f", "", 64, 64, 188).is_err(), "family prefixes do not cross");
        for (drafts, chosen) in [(None, "dsv4p_sparse_mla_partial_h64_s16_m64"),
            (Some(7), "dsv4p_sparse_mla_partial_h64_s16_m64"),
            (Some(8), "dsv4p_sparse_mla_partial_h64_s2_m64")] {
            let plan = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(64, drafts, None).unwrap();
            assert_eq!(cuteafd_core::coordinator_programs::attention_partial_program(&manifest, "dsv4p", "", 64, 64, 188, &plan).unwrap(), chosen);
        }
        let wide = cuteafd_core::coordinator_programs::AttentionReductionPlan::new(128, None, None).unwrap();
        assert!(cuteafd_core::coordinator_programs::attention_partial_program(&manifest, "dsv4p", "", 64, 64, 188, &wide).is_err());
    }

    #[test]
    fn commit_planes_allow_empty_frontiers_and_reject_bad_geometry() {
        let plane = CommitPlane { first: 4, rows: 0, rows_per_unit: 4, row_bytes: 2,
            base: 0, unit_bytes: 8 };
        let blocks = commit_blocks(1, &[4], &[plane], 2).unwrap();
        assert_eq!(blocks.counts, [0]);
        assert_eq!(blocks.table, [0; 6]);
        assert!(commit_blocks(0, &[5], &[CommitPlane { first: 0, rows: 1, ..plane }], 1).is_err());
        assert!(commit_blocks(0, &[4], &[CommitPlane { first: usize::MAX, rows: 1, ..plane }], 1).is_err());
        assert!(commit_blocks(0, &[4], &[CommitPlane { base: 1, ..plane }], 1).is_err());
        assert!(commit_blocks(0, &[4], &[CommitPlane { rows_per_unit: 0, ..plane }], 1).is_err());
        assert!(commit_blocks(0, &[4], &[plane], 0).is_err());
    }

    #[test]
    fn owners_follow_the_logical_page_and_shards_split_rows() {
        assert_eq!((0..6).map(page_owner).collect::<Vec<_>>(), [0, 1, 0, 1, 0, 1]);
        assert_eq!((slot(0, 0), slot(1, 0), slot(2, 0), slot(7, 1)), (0, 1, 0, 3));
        // Ids from a parity pool: logical page j has parity j.
        let pages = [4u32, 9, 0, 3, 6];
        assert_eq!(local_pages(&pages, 0).unwrap(), [2, 0, 3]);
        assert_eq!(local_pages(&pages, 1).unwrap(), [4, 1]);
        assert!(local_pages(&[4, 6], 1).is_err(), "page 1 of parity 0 is refused");
        // 64-row pages: 200 rows = pages 0, 1, 2 full and 8 rows on page 3 (GPU1).
        assert_eq!((shard_rows(200, 64, 0), shard_rows(200, 64, 1)), (128, 72));
        assert_eq!((shard_rows(130, 64, 0), shard_rows(130, 64, 1)), (66, 64));
        assert_eq!((shard_rows(0, 64, 0), shard_rows(0, 64, 1)), (0, 0));
        assert_eq!((shard_rows(5, 64, 0), shard_rows(5, 64, 1)), (5, 0));
        for len in 0..1000 {
            assert_eq!(shard_rows(len, 64, 0) + shard_rows(len, 64, 1), len);
        }
        assert_eq!(combine_order(0, "own", "peer"), ["own", "peer"]);
        assert_eq!(combine_order(1, "own", "peer"), ["peer", "own"]);
    }

    #[test]
    fn gathered_prefill_maps_tail_history_and_commits_each_record_once() {
        let pages = [4, 9, 0, 3, 6];
        for row_bytes in [656, 1152] {
            let geometry = GatheredPrefill { page_rows: 64, row_bytes, extent: 320 };
            let mut total = 0;
            for rank in 0..2 {
                let unit = geometry.unit(rank, &pages, 65, 65, 128, 3).unwrap();
                assert_eq!(unit.history_pages, 2);
                assert_eq!(unit.tables, [vec![2], vec![4]]);
                let n = unit.commit.counts[0];
                total += unit.commit.table[6..6 + n].iter().sum::<u64>();
            }
            assert_eq!(total, (128 * row_bytes) as u64);
            assert!(geometry.unit(2, &pages, 0, 0, 1, 1).is_err());
            assert!(geometry.unit(0, &pages, 66, 65, 1, 1).is_err());
            assert!(geometry.unit(0, &pages, 0, 319, 2, 1).is_err());
            assert!(geometry.unit(0, &[4, 6], 65, 65, 1, 1).is_err());
            let empty = geometry.unit(0, &[], 0, 0, 0, 1).unwrap();
            assert!(empty.tables.iter().all(Vec::is_empty));
            assert_eq!(empty.commit.counts, [0]);
        }
    }

    /// A unit that starts inside a page gathers that page whole while the page's owner may already be committing the
    /// unit's rows into it. Those are the only bytes the two share: rows from the unit's start to its end, in every
    /// plane (records with their scales inside, index keys, index scales). The gathered copy of exactly those rows is
    /// overwritten by the reader's own producer before anything reads it, so what the race leaves in them is lost.
    #[test]
    fn a_boundary_page_gather_shares_only_the_units_own_rows_with_the_commit() {
        const RECORD: usize = 656;
        let pages: Vec<u32> = vec![4, 9, 0, 3, 6, 11, 2];
        // (row bytes, base in the unit, unit bytes, pool): one page's records, then its index keys and key scales.
        let planes = [(RECORD, 0, 64 * RECORD, 0), (128, 0, 64 * 132, 1), (4, 64 * 128, 64 * 132, 1)];
        for start in 0..200usize {
            for rows in [1usize, 7, 63, 64, 65, 200] {
                let end = start + rows;
                let gathered = GatheredPrefill { page_rows: 64, row_bytes: RECORD, extent: 448 }
                    .unit(0, &pages, start, start, rows, 8).unwrap().history_pages;
                let mut shared = std::collections::BTreeSet::new();
                for owner in 0..2 {
                    let commits = planes.map(|(row_bytes, base, unit_bytes, _)| CommitPlane { first: start, rows,
                        rows_per_unit: 64, row_bytes, base, unit_bytes });
                    let blocks = commit_blocks(owner, &pages, &commits, 8).unwrap();
                    for (plane, &(row_bytes, base, unit_bytes, _)) in planes.iter().enumerate() {
                        for block in 0..blocks.counts[plane] {
                            let at = |part: usize| blocks.table[(plane * 3 + part) * 8 + block] as usize;
                            let (to, bytes) = (at(1), at(2));
                            let (local, inside) = (to / unit_bytes, to % unit_bytes);
                            let page = pages.iter().enumerate().position(|(j, &id)| j % 2 == owner && id as usize / 2 == local).unwrap();
                            assert_eq!(((inside - base) % row_bytes, bytes % row_bytes), (0, 0), "whole rows only");
                            let first = page * 64 + (inside - base) / row_bytes;
                            assert!(first >= start && first + bytes / row_bytes <= end, "rows {first}.. outside {start}..{end}");
                            if page < gathered { shared.extend((first..first + bytes / row_bytes).map(|row| (plane, row))); }
                        }
                    }
                }
                let boundary = start..end.min(start.next_multiple_of(64));
                let expected: std::collections::BTreeSet<_> = (0..planes.len())
                    .flat_map(|plane| boundary.clone().map(move |row| (plane, row))).collect();
                assert_eq!(shared, expected, "start {start}, {rows} rows");
            }
        }
    }

    #[test]
    fn gathered_callbacks_stop_at_the_first_failed_operation() -> Result<()> {
        struct Recording { steps: Vec<usize>, fail: Option<usize> }
        impl Recording {
            fn step(&mut self, step: usize) -> Result<()> {
                self.steps.push(step);
                ensure!(self.fail != Some(step), "injected gathered failure");
                Ok(())
            }
        }
        impl GatheredKernels for Recording {
            fn gather(&mut self, owner: usize) -> Result<()> { self.step(owner) }
            fn produce(&mut self) -> Result<()> { self.step(2) }
            fn attention(&mut self) -> Result<()> { self.step(3) }
            fn commit(&mut self) -> Result<()> { self.step(4) }
            fn output(&mut self) -> Result<()> { self.step(5) }
        }
        for fail in 0..6 {
            let mut recording = Recording { steps: Vec::new(), fail: Some(fail) };
            assert!(gathered_prefill_with(&mut recording).is_err());
            assert_eq!(recording.steps, (0..=fail).collect::<Vec<_>>());
        }
        let mut recording = Recording { steps: Vec::new(), fail: None };
        gathered_prefill_with(&mut recording)?;
        assert_eq!(recording.steps, (0..6).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn the_layout_is_the_solver_charge() {
        let buffers = ContextBuffers { query_row_bytes: 36_864, partial_row_bytes: 32_896, candidate_row_bytes: 16_384,
            decode_rows: 64, lanes: 1, ..Default::default() };
        let layout = ContextExchangeLayout::new(&buffers);
        assert_eq!(layout.bytes(), Some(2 * 64 * (2 * 36_864 + 32_896 + 2 * 16_384) + 2 * 3 * 16));
        let demands = buffers.demands().unwrap();
        assert_eq!(demands[1].bytes, layout.bytes().unwrap());
        assert_eq!(32_896 / (PARTIAL_DIM as u64 * 2 + 4), 32);
    }

    #[test]
    fn live_context_push_uses_row_wise_copies_and_fixed_keeps_flattened_partial() -> Result<()> {
        use std::cell::RefCell;

        #[derive(Debug, PartialEq, Eq)]
        enum PushEvent {
            Fixed { from: usize, slot: usize, exchange: Exchange, planes: Vec<[u64; 6]> },
            Live { from: usize, slot: usize, exchange: Exchange, live_ptr: usize, planes: Vec<(usize, [u64; 6])> },
        }

        struct Sink(RefCell<Vec<PushEvent>>);
        impl ContextPushSink for Sink {
            fn push_fixed(&self, from: usize, slot: usize, exchange: Exchange, planes: &[PeerPlane]) -> Result<()> {
                self.0.borrow_mut().push(PushEvent::Fixed { from, slot, exchange, planes: fields(planes) });
                Ok(())
            }
            unsafe fn push_live(&self, from: usize, slot: usize, exchange: Exchange,
                planes: &[(usize, PeerPlane)], live_rows_ptr: *const u32) -> Result<()> {
                let recorded = planes.iter().map(|&(dst, p)| (dst, [
                    p.destination as u64, p.source as u64, p.rows, p.row_bytes,
                    p.destination_pitch, p.source_pitch,
                ])).collect();
                self.0.borrow_mut().push(PushEvent::Live {
                    from, slot, exchange, live_ptr: live_rows_ptr as usize, planes: recorded,
                });
                Ok(())
            }
        }

        let own = SlotBuffers {
            query: 0x1000_0000usize as *mut c_void,
            scores: 0x1100_0000usize as *mut c_void,
            indices: 0x1200_0000usize as *mut c_void,
            partial: 0x1300_0000usize as *mut c_void,
            lse: 0x1400_0000usize as *mut c_void,
        };
        let peer = SlotBuffers {
            query: 0x2000_0000usize as *mut c_void,
            scores: 0x2100_0000usize as *mut c_void,
            indices: 0x2200_0000usize as *mut c_void,
            partial: 0x2300_0000usize as *mut c_void,
            lse: 0x2400_0000usize as *mut c_void,
        };
        let src_q = 0x3000_0000usize as *const c_void;
        let src_s = 0x3100_0000usize as *const c_void;
        let src_i = 0x3200_0000usize as *const c_void;
        let src_p = 0x3300_0000usize as *const c_void;
        let src_l = 0x3400_0000usize as *const c_void;
        let live_ptr = 0x4000_0000usize as *const u32;

        let rows = 8usize;
        let heads = 48usize;
        let half = heads * 576 * 2;
        let list = 2048 * 4;
        let partial_row = heads * PARTIAL_DIM * 2;
        let lse_row = heads * 4;

        let q_targets = query_plane_targets(1, own.query, peer.query, src_q, half, rows, half);
        let c_targets = candidate_plane_targets(1, own, peer, src_s, src_i, rows, list);
        let p_live = partial_plane_targets(1, peer, src_p, src_l, rows, heads, true);
        let p_fixed = partial_plane_targets(1, peer, src_p, src_l, rows, heads, false);

        // Live partial planes are row-wise (`rows = 8`), never flattened into 1 giant row.
        assert_eq!(p_live[0].0, 0);
        assert_eq!((p_live[0].1.rows, p_live[0].1.row_bytes, p_live[0].1.destination_pitch, p_live[0].1.source_pitch),
            (rows as u64, partial_row as u64, partial_row as u64, partial_row as u64));
        assert_eq!(p_live[1].0, 0);
        assert_eq!((p_live[1].1.rows, p_live[1].1.row_bytes, p_live[1].1.destination_pitch, p_live[1].1.source_pitch),
            (rows as u64, lse_row as u64, lse_row as u64, lse_row as u64));

        // Exact-row partial planes preserve the existing flattened single-row layout.
        assert_eq!((p_fixed[0].1.rows, p_fixed[0].1.row_bytes), (1, (rows * partial_row) as u64));
        assert_eq!((p_fixed[1].1.rows, p_fixed[1].1.row_bytes), (1, (rows * lse_row) as u64));

        let sink = Sink(RefCell::new(Vec::new()));
        // SAFETY: synthetic sink records descriptors without dereferencing device pointers.
        unsafe {
            dispatch_context_push(&sink, 1, 0, Exchange::Query, &q_targets, Some(live_ptr))?;
            dispatch_context_push(&sink, 1, 0, Exchange::Candidates, &c_targets, Some(live_ptr))?;
            dispatch_context_push(&sink, 1, 0, Exchange::Partial, &p_live, Some(live_ptr))?;
            dispatch_context_push(&sink, 1, 0, Exchange::Query, &q_targets, None)?;
            dispatch_context_push(&sink, 1, 0, Exchange::Candidates, &c_targets, Some(std::ptr::null()))?;
            dispatch_context_push(&sink, 1, 0, Exchange::Partial, &p_fixed, None)?;
        }

        let events = sink.0.borrow();
        assert_eq!(events.len(), 6);
        assert!(matches!(&events[0], PushEvent::Live { from: 1, slot: 0, exchange: Exchange::Query, live_ptr: p, planes }
            if *p == live_ptr as usize && planes.len() == 2 && planes[0].0 == 0 && planes[1].0 == 1
                && planes.iter().all(|(_, f)| f[2] == rows as u64 && f[3] == half as u64)));
        assert!(matches!(&events[1], PushEvent::Live { from: 1, slot: 0, exchange: Exchange::Candidates, live_ptr: p, planes }
            if *p == live_ptr as usize && planes.len() == 4
                && planes[..2].iter().all(|(dst, _)| *dst == 0)
                && planes[2..].iter().all(|(dst, _)| *dst == 1)
                && planes.iter().all(|(_, f)| f[2] == rows as u64 && f[3] == list as u64)));
        assert!(matches!(&events[2], PushEvent::Live { from: 1, slot: 0, exchange: Exchange::Partial, live_ptr: p, planes }
            if *p == live_ptr as usize && planes.len() == 2
                && planes[0].0 == 0 && planes[0].1[2] == rows as u64 && planes[0].1[3] == partial_row as u64
                && planes[1].0 == 0 && planes[1].1[2] == rows as u64 && planes[1].1[3] == lse_row as u64));
        assert!(matches!(&events[3], PushEvent::Fixed { from: 1, slot: 0, exchange: Exchange::Query, planes }
            if planes.len() == 2));
        assert!(matches!(&events[4], PushEvent::Fixed { from: 1, slot: 0, exchange: Exchange::Candidates, planes }
            if planes.len() == 4));
        assert!(matches!(&events[5], PushEvent::Fixed { from: 1, slot: 0, exchange: Exchange::Partial, planes }
            if planes.len() == 2 && planes[0][2] == 1 && planes[0][3] == (rows * partial_row) as u64
                && planes[1][2] == 1 && planes[1][3] == (rows * lse_row) as u64));
        Ok(())
    }

    #[test]
    fn context_live_ready_verifies_both_ranks_and_preserves_init_diagnostics() {
        // Both ranks initialized with live symbol -> ready.
        assert!(check_live_row_copy_handles(&[Ok(true), Ok(true)], |&live| live).is_ok());

        // Rank 0 init failed while rank 1 succeeded -> surfaces rank 0 diagnostic.
        let err0 = check_live_row_copy_handles(
            &[Err("cudaFuncGetAttributes failed on gpu0".into()), Ok(true)],
            |&live| live,
        ).unwrap_err().to_string();
        assert!(err0.contains("rank 0") && err0.contains("cudaFuncGetAttributes failed on gpu0"), "{err0}");

        // Rank 0 succeeded while rank 1 init failed -> surfaces rank 1 diagnostic.
        let err1 = check_live_row_copy_handles(
            &[Ok(true), Err("peer copy initialization failed on gpu1".into())],
            |&live| live,
        ).unwrap_err().to_string();
        assert!(err1.contains("rank 1") && err1.contains("peer copy initialization failed on gpu1"), "{err1}");

        // Both ranks failed -> preserves diagnostics from both ranks.
        let err_both = check_live_row_copy_handles::<bool>(
            &[Err("gpu0 init err".into()), Err("gpu1 init err".into())],
            |&live| live,
        ).unwrap_err().to_string();
        assert!(err_both.contains("rank 0") && err_both.contains("gpu0 init err")
            && err_both.contains("rank 1") && err_both.contains("gpu1 init err"), "{err_both}");

        // Initialized handle without live symbol on either rank -> fails closed.
        let err_sym = check_live_row_copy_handles(&[Ok(true), Ok(false)], |&live| live)
            .unwrap_err().to_string();
        assert!(err_sym.contains("rank 1") && err_sym.contains("cuteafd_peer_copy_rows_live_async"), "{err_sym}");
    }

    #[test]
    fn validate_live_plane_bounds_enforces_geometry_storage_and_disjoint_counter() -> Result<()> {
        let storage = cuteafd_ffi::CuteafdDeviceBuffer {
            ptr: 0x1000_0000usize as *mut c_void,
            bytes: 4096,
            device_id: 0,
            flags: 0,
        };
        let valid = PeerPlane {
            destination: 0x1000_0100usize as *mut c_void,
            source: 0x2000_0000usize as *const c_void,
            rows: 4,
            row_bytes: 64,
            destination_pitch: 128,
            source_pitch: 64,
        };
        let live_addr = 0x3000_0000usize;
        let out = validate_live_plane_bounds(storage, valid, live_addr)?;
        assert_eq!(out, ValidatedLivePlane {
            rows: 4,
            width: 64,
            dst_pitch: 128,
            src_pitch: 64,
            dst_bytes: 3 * 128 + 64,
            src_bytes: 3 * 64 + 64,
        });

        // Bad geometry (zero rows/width or pitch < width).
        assert!(validate_live_plane_bounds(storage, PeerPlane { rows: 0, ..valid }, live_addr).is_err());
        assert!(validate_live_plane_bounds(storage, PeerPlane { row_bytes: 0, ..valid }, live_addr).is_err());
        assert!(validate_live_plane_bounds(storage, PeerPlane { destination_pitch: 32, ..valid }, live_addr).is_err());
        assert!(validate_live_plane_bounds(storage, PeerPlane { source_pitch: 32, ..valid }, live_addr).is_err());
        // Null or overflowing source.
        assert!(validate_live_plane_bounds(storage, PeerPlane { source: std::ptr::null(), ..valid }, live_addr).is_err());
        assert!(validate_live_plane_bounds(storage, PeerPlane { source: (usize::MAX - 16) as *const c_void, ..valid }, live_addr).is_err());
        // Destination outside storage.
        assert!(validate_live_plane_bounds(storage, PeerPlane { destination: 0x0fff_fff0usize as *mut c_void, ..valid }, live_addr).is_err());
        assert!(validate_live_plane_bounds(storage, PeerPlane { destination: 0x1000_0f00usize as *mut c_void, ..valid }, live_addr).is_err());
        // live_rows_ptr overlapping destination.
        assert!(validate_live_plane_bounds(storage, valid, 0x1000_0100).is_err());
        assert!(validate_live_plane_bounds(storage, valid, 0x1000_0100 + out.dst_bytes - 4).is_err());
        // Immediately adjacent non-overlapping counter passes.
        validate_live_plane_bounds(storage, valid, 0x1000_0100 - 4)?;
        validate_live_plane_bounds(storage, valid, 0x1000_0100 + out.dst_bytes)?;
        Ok(())
    }
}

#[cfg(test)]
#[path = "context_cuda_tests.rs"]
mod cuda_tests;
