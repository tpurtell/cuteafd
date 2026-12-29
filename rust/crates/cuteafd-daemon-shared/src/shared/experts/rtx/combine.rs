//! How a TP2 layer's two routed halves meet.
//!
//! Fused combine numerics (PLAN section 2): each rank forms
//! `p_r = dtype(FP32(routed_r) + FP32(shared_r))`, the FFN exchange carries
//! `p_r` to the other GPU, and both GPUs compute `BF16(FP32(p_0) + FP32(p_1))`
//! in rank order, so both hold the same bits. Spark reduction instead sums
//! routed planes first and adds shared after; this is a numerics change with
//! its own fidelity gate per format.
//!
//! A shared half that is itself FP32 ([`SharedHalf::F32`]) is added before anything is rounded, so
//! a BF16 link rounds `p_r` once and an FP32 link not at all.
use super::{PartialDtype, PartialLayout};
use crate::shared::memory::device::{Allocation, Device, Event, PeerTransfer, Stream};
use anyhow::{ensure, Result};
use cuteafd_ffi::{
    CuteafdDeviceBuffer, F32Add, NativeLibrary, RtxPartialDtype, RtxTp2Combine, V41Tp2ExpertReducer,
};
use std::ffi::c_void;
use crate::shared::memory::Tag;

/// The dtype of the FFN exchange payload under [`Combine::FusedAllReduce`].
pub type ExchangeDtype = RtxPartialDtype;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Combine {
    /// HeadSplit / `Whole{ffn: Split}` layers: each rank adds its routed
    /// partial to its shared/dense half, then the existing FFN slot exchange
    /// sums the two in rank order on both GPUs.
    FusedAllReduce { exchange: ExchangeDtype },
    /// `Whole{ffn: Owner}` layers (V4.1): inputs and routes broadcast, routed
    /// then shared reduced in rank order onto the owner, added in BF16.
    OwnerReduce { owner: u8 },
}

impl Combine {
    /// `CUTEAFD_TP2_EXCHANGE=bf16|f32` overrides the fused exchange dtype.
    pub fn fused_from_env(default: ExchangeDtype) -> Result<Self> {
        let exchange = match std::env::var("CUTEAFD_TP2_EXCHANGE").ok().as_deref() {
            None | Some("") => default,
            Some("bf16") => ExchangeDtype::Bf16,
            Some("f32") => ExchangeDtype::F32,
            Some(other) => anyhow::bail!("CUTEAFD_TP2_EXCHANGE must be bf16 or f32, got {other:?}"),
        };
        Ok(Self::FusedAllReduce { exchange })
    }
}

/// One rank's shared or dense half, the operand its routed partial is added to.
#[derive(Debug, Clone, Copy)]
pub enum SharedHalf {
    /// BF16 rows, or null for a layer without a shared half: its routed partials go out as they are.
    Bf16(*const u16),
    /// FP32 rows, for a backend with FP32 or BF16 routed partials. `sum` is scratch of the same extent; only a
    /// BF16 link with FP32 routed partials uses it, between this rank's addition and its rounding to BF16. It overlaps neither
    /// the payload, the inputs nor anything else in use, keeps its address for every graph replay,
    /// and is free again once the rounding has run in stream order.
    F32 { half: CuteafdDeviceBuffer, sum: CuteafdDeviceBuffer },
}

/// The fused all-reduce's two kernels on one rank.
pub struct FusedCombine<'a> {
    kernels: RtxTp2Combine<'a>,
    pub exchange: ExchangeDtype,
}

impl<'a> FusedCombine<'a> {
    pub fn new(library: &'a NativeLibrary, exchange: ExchangeDtype) -> Result<Self> {
        Ok(Self {
            kernels: library.rtx_tp2_combine()?,
            exchange,
        })
    }

    /// Host-memory stand-ins matching `native/shared/cuda/route_reduce.cu` (`rtx_tp2_partial`
    /// and `rtx_tp2_sum`), for CPU tests of wrappers built on [`FusedCombine`].
    /// # Safety
    /// Callers must pass live, disjoint host-memory pointers for every operand, as the CPU
    /// lifetime fixture allocates.
    #[cfg(any(test, feature = "test-support"))]
    pub unsafe fn from_host_kernels_for_tests(library: &'a NativeLibrary, exchange: ExchangeDtype) -> Self {
        Self {
            kernels: RtxTp2Combine::from_host_kernels_for_tests(
                library,
                host_kernels::partial,
                host_kernels::sum,
                Some(host_kernels::partial_live),
                Some(host_kernels::sum_live),
            ),
            exchange,
        }
    }

    /// Bytes of one rank's exchange payload for `rows` rows of `hidden`.
    pub fn payload_bytes(&self, rows: usize, hidden: usize) -> usize {
        rows * hidden * self.exchange.element_bytes()
    }

    /// This rank's payload: its routed partial (FP32, or null for a layer
    /// whose routed experts are not RTX-resident) plus its shared half.
    /// # Safety
    /// As [`RtxTp2Combine::partial`], on the current device.
    pub unsafe fn partial(
        &self,
        routed: *const f32,
        shared: *const u16,
        out: *mut c_void,
        rows: usize,
        hidden: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            self.kernels
                .partial(routed, shared, out, rows * hidden, self.exchange, stream)
        }
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::partial`].
    ///
    /// # Safety
    /// As [`Self::partial`], plus `live_rows_ptr` (when non-null) points to a live 4-byte aligned `u32`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn partial_live(
        &self,
        routed: *const f32,
        shared: *const u16,
        out: *mut c_void,
        rows: usize,
        hidden: usize,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if live_rows_ptr.is_null() {
            return unsafe { self.partial(routed, shared, out, rows, hidden, stream) };
        }
        unsafe {
            self.kernels.partial_live(
                routed,
                shared,
                out,
                rows,
                hidden,
                self.exchange,
                live_rows_ptr,
                stream,
            )
        }
    }

    /// As [`Self::partial`] for an FP32 shared half: `out = dtype(routed + shared)`, rounded at most
    /// once. A BF16 link keeps the FP32 sum in `sum`; an FP32 link writes it straight to `out`.
    /// # Safety
    /// As [`F32Add::launch`] and [`RtxTp2Combine::partial`], on the current device.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn partial_f32(
        &self,
        add: &F32Add<'_>,
        routed: CuteafdDeviceBuffer,
        shared: CuteafdDeviceBuffer,
        sum: CuteafdDeviceBuffer,
        out: *mut c_void,
        rows: usize,
        hidden: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            match self.exchange {
                ExchangeDtype::F32 => {
                    let out = CuteafdDeviceBuffer { ptr: out, bytes: self.payload_bytes(rows, hidden), ..routed };
                    add.launch(routed, shared, out, rows * hidden, stream)
                }
                ExchangeDtype::Bf16 => {
                    add.launch(routed, shared, sum, rows * hidden, stream)?;
                    self.partial(sum.ptr.cast(), std::ptr::null(), out, rows, hidden, stream)
                }
            }
        }
    }

    /// Both payloads summed in rank order into BF16 `out`.
    /// # Safety
    /// As [`RtxTp2Combine::sum`], on the current device.
    pub unsafe fn sum(
        &self,
        rank0: *const c_void,
        rank1: *const c_void,
        out: *mut u16,
        rows: usize,
        hidden: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe {
            self.kernels
                .sum(rank0, rank1, out, rows * hidden, self.exchange, stream)
        }
    }

    /// Zero-waste `*live_rows_ptr` variant of [`Self::sum`] (#309): `rows` is the bucket,
    /// `*live_rows_ptr` bounds the rows read and stored. Each live row's rank-order sum is
    /// the exact-row sum. A null `live_rows_ptr` is [`Self::sum`].
    ///
    /// # Safety
    /// As [`Self::sum`], plus `live_rows_ptr` (when non-null) points to a live 4-byte aligned `u32`
    /// on the current device, kept alive through every graph replay.
    #[allow(clippy::too_many_arguments)]
    #[allow(dead_code)] // Bound by the family bucket rollouts (#300 W1/W2).
    pub unsafe fn sum_live(
        &self,
        rank0: *const c_void,
        rank1: *const c_void,
        out: *mut u16,
        rows: usize,
        hidden: usize,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> Result<()> {
        if live_rows_ptr.is_null() {
            return unsafe { self.sum(rank0, rank1, out, rows, hidden, stream) };
        }
        ensure!(live_rows_ptr as usize % 4 == 0, "unaligned live_rows_ptr for TP2 combine sum");
        unsafe {
            self.kernels.sum_live(
                rank0,
                rank1,
                out,
                rows,
                hidden,
                self.exchange,
                live_rows_ptr,
                stream,
            )
        }
    }
}

/// One-way FP32 token-partial reduction into an existing owner's BF16 plane.
/// Bind once per lane and retain through graph retirement. This borrows the
/// ordinary hidden receive slot; shared FFN planes never enter this reduction.
#[allow(dead_code)] // Bound by families as their owner-only front ends land.
pub struct TokenOwnerReduce<'a> {
    exchange_streams: [std::rc::Rc<Stream<'a>>; 2],
    received: [*mut c_void; 2],
    capacity: usize,
    streams: [std::rc::Rc<Stream<'a>>; 2],
    produced: [Event<'a>; 2],
    completed: [Event<'a>; 2],
    kernels: RtxTp2Combine<'a>,
    slot: usize,
    rows: usize,
    width: usize,
}

#[allow(dead_code)]
impl<'a> TokenOwnerReduce<'a> {
    pub fn new(exchange: &crate::shared::peer_split::PeerExchange<'a>,
        exchange_streams: [std::rc::Rc<Stream<'a>>; 2],
        streams: [std::rc::Rc<Stream<'a>>; 2], slot: usize, rows: usize, width: usize) -> Result<Self> {
        exchange.require_live()?;
        let library = streams[0].device.library;
        ensure!(std::ptr::eq(library, streams[1].device.library)
            && streams.iter().enumerate().all(|(rank, stream)| stream.device.id == exchange.device(rank)),
            "token owner reducer lane devices differ from exchange");
        ensure!(exchange_streams.iter().enumerate().all(|(rank, stream)|
            std::ptr::eq(library, stream.device.library) && stream.device.id == exchange.device(rank)
                && stream.raw == exchange.stream(rank)), "token owner reducer exchange streams differ");
        ensure!(slot != crate::shared::peer_split::DIRECT, "token owner reducer needs a receive slot");
        let received = [exchange.recv(0, slot)?, exchange.recv(1, slot)?];
        let bytes = token_extent(rows, width)?.1;
        ensure!(bytes <= exchange.slot_bytes(), "token owner reducer exceeds admitted receive slot");
        for rank in 0..2 {
            token_range(CuteafdDeviceBuffer { ptr: received[rank], bytes: exchange.slot_bytes(),
                device_id: exchange.device(rank), flags: 0 }, bytes, exchange.device(rank), 16)?;
        }
        let devices = streams.each_ref().map(|stream| stream.device);
        Ok(Self { exchange_streams, received, capacity: exchange.slot_bytes(), streams,
            produced: [Event::new(devices[0])?, Event::new(devices[1])?],
            completed: [Event::new(devices[0])?, Event::new(devices[1])?],
            kernels: library.rtx_tp2_combine()?, slot, rows, width })
    }

    /// # Safety
    /// All planes remain live through the enclosing submission/graph lifetime.
    /// Each FP32 partial is final on this binding's exact lane stream. Subsequent
    /// consumers and all other users of the borrowed slot follow those streams;
    /// the binding outlives graph replay and is dropped only after terminal abort
    /// on failure. No caller may enqueue a competing use between these operations.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn reduce(&mut self, scope: &super::pair::SubmissionScope<'_>,
        exchange: &crate::shared::peer_split::PeerExchange<'a>, owner: usize,
        rows: usize, partials: [CuteafdDeviceBuffer; 2], output: CuteafdDeviceBuffer,
        dtype: PartialDtype, layout: PartialLayout) -> Result<()> {
        ensure!(rows <= self.rows, "token owner reducer exceeds admitted rows");
        ensure!(exchange.slot_bytes() == self.capacity, "token owner reducer exchange capacity changed");
        for rank in 0..2 {
            ensure!(exchange.device(rank) == self.exchange_streams[rank].device.id
                && exchange.stream(rank) == self.exchange_streams[rank].raw
                && exchange.recv(rank, self.slot)? == self.received[rank],
                "token owner reducer exchange binding changed");
        }
        let width = self.width;
        token_owner_with(scope, &mut TokenOwnerBinding { reducer: self, exchange },
            owner, rows, width, partials, output, dtype, layout)
    }
}

impl Drop for TokenOwnerReduce<'_> {
    fn drop(&mut self) {
        // Binding teardown only: graph nodes may still name these events.
        for stream in self.streams.iter().chain(&self.exchange_streams) {
            stream.drain_or_abort("token owner reducer binding");
        }
    }
}

struct TokenOwnerBinding<'b, 'a> {
    reducer: &'b mut TokenOwnerReduce<'a>,
    exchange: &'b crate::shared::peer_split::PeerExchange<'a>,
}

trait TokenOwnerProtocol {
    fn require_live(&self) -> Result<()>;
    fn device(&self, rank: usize) -> i32;
    fn capacity(&self) -> usize;
    fn received(&self, rank: usize) -> Result<*mut c_void>;
    fn producers(&mut self) -> Result<()>;
    fn narrow(&self, rank: usize, src_f32: CuteafdDeviceBuffer, dst_bf16: CuteafdDeviceBuffer, count: usize) -> Result<()>;
    fn publish(&self, remote: usize, source: *const c_void, bytes: usize) -> Result<()>;
    fn land(&self, owner: usize) -> Result<()>;
    fn sum(&self, owner: usize, ranks: [*const c_void; 2], output: *mut u16, count: usize) -> Result<()>;
    fn consumers(&mut self, owner: usize) -> Result<()>;
}

impl TokenOwnerProtocol for TokenOwnerBinding<'_, '_> {
    fn require_live(&self) -> Result<()> { self.exchange.require_live() }
    fn device(&self, rank: usize) -> i32 { self.exchange.device(rank) }
    fn capacity(&self) -> usize { self.exchange.slot_bytes() }
    fn received(&self, rank: usize) -> Result<*mut c_void> { self.exchange.recv(rank, self.reducer.slot) }
    fn producers(&mut self) -> Result<()> {
        for rank in 0..2 { self.reducer.produced[rank].record(&self.reducer.streams[rank])?; }
        // Both exact lane streams include their previous slot consumers. Join
        // both before either exchange can publish into that slot again.
        for at in 0..2 {
            for event in &self.reducer.produced {
                self.exchange.on(at, || {
                    // SAFETY: retained event was recorded on the exact producer.
                    unsafe { self.reducer.streams[at].device.library.cuda_stream_wait_event(self.exchange.stream(at), event.raw) }
                })?;
            }
        }
        Ok(())
    }
    fn narrow(&self, rank: usize, src_f32: CuteafdDeviceBuffer, dst_bf16: CuteafdDeviceBuffer, count: usize) -> Result<()> {
        self.exchange.narrow_partial(rank, src_f32, dst_bf16, count)
    }
    fn publish(&self, remote: usize, source: *const c_void, bytes: usize) -> Result<()> {
        self.exchange.push(remote, self.reducer.slot, source, bytes)
    }
    fn land(&self, owner: usize) -> Result<()> { self.exchange.wait(owner, self.reducer.slot) }
    fn sum(&self, owner: usize, ranks: [*const c_void; 2], output: *mut u16, count: usize) -> Result<()> {
        self.exchange.on(owner, || {
            // SAFETY: validated disjoint BF16 wire planes; producer joins, narrowing
            // and peer landing precede the rank-ordered BF16->F32 sum on this stream.
            unsafe { self.reducer.kernels.sum(ranks[0], ranks[1], output, count,
                RtxPartialDtype::Bf16, self.exchange.stream(owner)) }
        })
    }
    fn consumers(&mut self, owner: usize) -> Result<()> {
        let event = &self.reducer.completed[owner];
        self.exchange.on(owner, || {
            // SAFETY: this event belongs to the chosen owner and survives replay.
            unsafe { self.reducer.streams[owner].device.library.cuda_event_record(event.raw, self.exchange.stream(owner)) }
        })?;
        for stream in &self.reducer.streams {
            stream.device.run(|| {
                // SAFETY: both exact consumers follow this reduction. The remote
                // join also orders the next sender after the owner's last read.
                unsafe { stream.device.library.cuda_stream_wait_event(stream.raw, event.raw) }
            })?;
        }
        Ok(())
    }
}

fn token_extent(rows: usize, width: usize) -> Result<(usize, usize)> {
    let count = rows.checked_mul(width).filter(|&count| rows > 0 && width > 0 && count > 0)
        .ok_or_else(|| anyhow::anyhow!("invalid token owner reduction extent"))?;
    let bytes = count.checked_mul(4).ok_or_else(|| anyhow::anyhow!("token partial extent overflows"))?;
    ensure!(count <= 4096 * 16384 && bytes % 16 == 0, "token reduction extent violates native ABI");
    Ok((count, bytes))
}

fn token_range(buffer: CuteafdDeviceBuffer, bytes: usize, device: i32, alignment: usize) -> Result<(usize, usize)> {
    ensure!(!buffer.ptr.is_null() && buffer.bytes >= bytes && buffer.device_id == device,
        "token owner reduction plane extent/device mismatch");
    let start = buffer.ptr as usize;
    ensure!(start % alignment == 0, "token owner reduction plane alignment");
    Ok((start, start.checked_add(bytes).ok_or_else(|| anyhow::anyhow!("token plane address overflows"))?))
}

fn token_disjoint(a: (usize, usize), b: (usize, usize)) -> Result<()> {
    ensure!(a.1 <= b.0 || b.1 <= a.0, "token owner reduction planes overlap");
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn token_owner_with(_scope: &super::pair::SubmissionScope<'_>, protocol: &mut impl TokenOwnerProtocol,
    owner: usize, rows: usize, width: usize, partials: [CuteafdDeviceBuffer; 2],
    output: CuteafdDeviceBuffer, dtype: PartialDtype, layout: PartialLayout) -> Result<()> {
    protocol.require_live()?;
    ensure!(owner < 2 && dtype == PartialDtype::F32 && layout == PartialLayout::Tokens,
        "token owner reduction requires FP32 token sums and a valid owner");
    ensure!(protocol.device(0) != protocol.device(1), "token owner reduction needs distinct devices");
    let (count, f32_bytes) = token_extent(rows, width)?;
    let bf16_bytes = count * 2;
    ensure!(bf16_bytes % 16 == 0, "token BF16 partial extent violates native ABI");
    ensure!(f32_bytes <= protocol.capacity(), "token owner reduction exceeds receive slot");
    let local = token_range(partials[owner], f32_bytes, protocol.device(owner), 16)?;
    let remote = 1 - owner;
    let remote_range = token_range(partials[remote], f32_bytes, protocol.device(remote), 16)?;
    let out = token_range(output, bf16_bytes, protocol.device(owner), 2)?;
    let received = protocol.received(owner)?;
    let staging = token_range(CuteafdDeviceBuffer { ptr: received, bytes: protocol.capacity(),
        device_id: protocol.device(owner), flags: 0 }, f32_bytes, protocol.device(owner), 16)?;
    token_disjoint(local, out)?;
    token_disjoint(local, staging)?;
    token_disjoint(out, staging)?;
    let remote_ptr = protocol.received(remote)?;
    let remote_bf16 = CuteafdDeviceBuffer { ptr: remote_ptr, bytes: bf16_bytes,
        device_id: protocol.device(remote), flags: 0 };
    let remote_staging = token_range(remote_bf16, bf16_bytes, protocol.device(remote), 16)?;
    token_disjoint(remote_range, remote_staging)?;
    protocol.producers()?;
    protocol.narrow(remote, partials[remote], remote_bf16, count)?;
    protocol.publish(remote, remote_bf16.ptr, bf16_bytes)?;
    protocol.land(owner)?;
    let owner_bf16 = CuteafdDeviceBuffer {
        ptr: received.wrapping_byte_add(bf16_bytes),
        bytes: bf16_bytes,
        device_id: protocol.device(owner),
        flags: 0,
    };
    protocol.narrow(owner, partials[owner], owner_bf16, count)?;
    let mut ranks = [std::ptr::null(); 2];
    ranks[owner] = owner_bf16.ptr.cast_const();
    ranks[remote] = received.cast_const();
    protocol.sum(owner, ranks, output.ptr.cast(), count)?;
    protocol.consumers(owner)
}

/// Owner-side routed reduction. Shared contributions remain a separate reduction;
/// the caller adds the two BF16 results only after both complete.
pub struct OwnerReduce<'a> {
    transfer: PeerTransfer<'a>,
    local_ready: Event<'a>,
    staging: Allocation<'a>,
    output: Allocation<'a>,
    reducer: V41Tp2ExpertReducer<'a>,
    capacity: u32,
    /// Planes per row the staging was admitted for.
    planes: usize,
    local_rank: u8,
    geometry: cuteafd_core::ExpertGeometry,
}

impl<'a> OwnerReduce<'a> {
    /// Peer staging planes per row of the widest partial these ranks hand over.
    fn staged_planes(geometry: cuteafd_core::ExpertGeometry, widest: PartialLayout) -> Result<usize> {
        match widest {
            PartialLayout::Tokens => Ok(1),
            PartialLayout::Routes { topk } => {
                ensure!(topk == geometry.topk as usize, "owner route planes differ from admitted geometry");
                Ok(topk)
            }
        }
    }

    pub fn workspace_bytes(
        capacity: u32,
        geometry: cuteafd_core::ExpertGeometry,
        widest: PartialLayout,
    ) -> Result<usize> {
        V41Tp2ExpertReducer::require_owner_geometry(geometry)?;
        ensure!(
            (1..=4096).contains(&capacity),
            "invalid owner reduction capacity"
        );
        Ok(usize::try_from(cuteafd_loader_deepseek::placement::families::deepseek_v41::owner_workspace(
            capacity as u64, geometry.hidden as u64, Self::staged_planes(geometry, widest)? as u64)?
            .iter().sum::<u64>())?)
    }

    pub(super) fn allocation_sizes(capacity: u32, geometry: cuteafd_core::ExpertGeometry,
        widest: PartialLayout) -> Result<[usize; 2]> {
        Self::workspace_bytes(capacity, geometry, widest)?;
        Ok([capacity as usize * geometry.hidden as usize * Self::staged_planes(geometry, widest)? * 4,
            capacity as usize * geometry.hidden as usize * 2])
    }

    pub fn new(
        devices: [Device<'a>; 2],
        policy: Combine,
        capacity: u32,
        geometry: cuteafd_core::ExpertGeometry,
        widest: PartialLayout,
    ) -> Result<Self> {
        Self::workspace_bytes(capacity, geometry, widest)?;
        let Combine::OwnerReduce { owner } = policy else {
            anyhow::bail!("owner reducer requires explicit OwnerReduce policy")
        };
        ensure!(
            owner < 2
                && devices[0].id != devices[1].id
                && std::ptr::eq(devices[0].library, devices[1].library),
            "invalid owner reduction devices"
        );
        let local = devices[owner as usize];
        let [staging_bytes, output_bytes] = Self::allocation_sizes(capacity, geometry, widest)?;
        Ok(Self {
            transfer: PeerTransfer::new(devices[1 - owner as usize], local)?,
            local_ready: Event::new(local)?,
            staging: Allocation::new(local, staging_bytes, Tag::transport("experts/tp2-combine"))?,
            output: Allocation::new(local, output_bytes, Tag::workspace("experts/tp2-combine"))?,
            reducer: local.run(|| local.library.v41_tp2_expert_reducer())?,
            capacity,
            planes: Self::staged_planes(geometry, widest)?,
            local_rank: owner,
            geometry,
        })
    }

    /// # Safety
    /// Both rank outputs are immutable, live and ordered on their producer
    /// streams through completion or cancellation drainage. Deferred callers
    /// retain them until the enclosing stage chain completes.
    pub async unsafe fn reduce(
        &mut self,
        local: &Allocation<'a>,
        remote: &Allocation<'a>,
        local_producer: &Stream<'a>,
        remote_producer: &Stream<'a>,
        rows: u32,
        dtype: PartialDtype,
        layout: PartialLayout,
    ) -> Result<CuteafdDeviceBuffer> {
        ensure!(
            (1..=self.capacity).contains(&rows),
            "owner reduction exceeds capacity"
        );
        let columns = Self::staged_planes(self.geometry, layout)?;
        ensure!(columns <= self.planes, "owner reduction got {columns} planes per row, admitted for {}", self.planes);
        ensure!(
            dtype != PartialDtype::Bf16 || matches!(layout, PartialLayout::Routes { .. }),
            "BF16 owner reduction requires route planes"
        );
        let bytes = rows as usize
            * self.geometry.hidden as usize
            * columns
            * if dtype == PartialDtype::F32 { 4 } else { 2 };
        ensure!(bytes <= self.staging.buffer.bytes, "owner reduction partial exceeds its admitted staging");
        ensure!(
            local.device.id == self.output.device.id
                && local.buffer.bytes >= bytes
                && local_producer.device.id == local.device.id
                && std::ptr::eq(local.device.library, self.output.device.library)
                && std::ptr::eq(local_producer.device.library, self.output.device.library),
            "owner reduction local output/producer mismatch"
        );
        let started = tracing::enabled!(target: "cuteafd::timing", tracing::Level::DEBUG)
            .then(std::time::Instant::now);
        if !crate::shared::memory::chain::deferred() {
            remote_producer.wait().await?;
        }
        let producer_us = started.map(|start| start.elapsed().as_micros() as u64);
        self.local_ready.record(local_producer)?;
        let ready = &self.local_ready;
        let output = &self.output;
        let reducer = &self.reducer;
        let local_rank = self.local_rank;
        // SAFETY: the caller retains rank outputs; transfer retains the callback
        // and drains copy/reduction on any partial enqueue or cancellation.
        unsafe {
            self.transfer
                .copy_then(
                    remote,
                    &mut self.staging,
                    remote_producer,
                    bytes,
                    |peer, stream| {
                        output
                            .device
                            .library
                            .cuda_stream_wait_event(stream, ready.raw)?;
                        let (rank0, rank1) = if local_rank == 0 {
                            (local.buffer, peer)
                        } else {
                            (peer, local.buffer)
                        };
                        if dtype == PartialDtype::Bf16 {
                            reducer.reduce_bf16_routes(rank0, rank1, output.buffer, rows, stream)
                        } else {
                            reducer.reduce(
                                rank0,
                                rank1,
                                output.buffer,
                                rows,
                                layout == PartialLayout::Tokens,
                                stream,
                            )
                        }
                    },
                )
                .await?;
        }
        if let Some(started) = started {
            tracing::debug!(target: "cuteafd::timing", rows, token_sums=layout == PartialLayout::Tokens,
                ?layout, producer_us=producer_us.unwrap(),
                copy_reduce_us=started.elapsed().as_micros() as u64-producer_us.unwrap(),
                "TP2 routed completion");
        }
        let mut output = self.output.buffer;
        output.bytes = rows as usize * self.geometry.hidden as usize * 2;
        Ok(output)
    }
}

#[cfg(test)]
mod token_owner_tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use crate::shared::experts::rtx::pair::{submit_scoped, StepFailure};

    struct Protocol {
        owner: usize,
        capacity: usize,
        calls: RefCell<Vec<&'static str>>,
        fail: Option<usize>,
        retired: Cell<bool>,
        operands: [Vec<f32>; 2],
        result: RefCell<Vec<u16>>,
    }

    impl Protocol {
        fn new(owner: usize) -> Self {
            Self { owner, capacity: 64, calls: RefCell::new(Vec::new()), fail: None,
                retired: Cell::new(false),
                operands: [
                    vec![1.00390625, -2.0, 3.0, -0.5, 0.25, -4.0, 1.5, 0.125],
                    vec![0.00390625, 0.5, -1.0, 0.25, 0.75, 2.0, -0.5, 0.375],
                ],
                result: RefCell::new(Vec::new()) }
        }
        fn call(&self, name: &'static str) -> Result<()> {
            let index = self.calls.borrow().len();
            self.calls.borrow_mut().push(name);
            ensure!(self.fail != Some(index), "injected token reduction failure");
            Ok(())
        }
        fn inputs(&self) -> [CuteafdDeviceBuffer; 2] {
            std::array::from_fn(|rank| CuteafdDeviceBuffer { ptr: (0x1000 + rank * 0x1000) as *mut c_void,
                bytes: self.capacity, device_id: self.device(rank), flags: 0 })
        }
        fn output(&self) -> CuteafdDeviceBuffer {
            CuteafdDeviceBuffer { ptr: 0x4000usize as *mut c_void, bytes: self.capacity,
                device_id: self.device(self.owner), flags: 0 }
        }
    }

    impl TokenOwnerProtocol for Protocol {
        fn require_live(&self) -> Result<()> { ensure!(!self.retired.get(), "retired reducer"); Ok(()) }
        fn device(&self, rank: usize) -> i32 { [3, 7][rank] }
        fn capacity(&self) -> usize { self.capacity }
        fn received(&self, rank: usize) -> Result<*mut c_void> {
            Ok((0x3000 + rank * 0x100) as *mut c_void)
        }
        fn producers(&mut self) -> Result<()> { self.call("join both exact lane producers") }
        fn narrow(&self, rank: usize, src: CuteafdDeviceBuffer, dst: CuteafdDeviceBuffer, count: usize) -> Result<()> {
            assert_eq!(src.device_id, self.device(rank));
            assert_eq!(dst.device_id, self.device(rank));
            assert!(src.bytes >= count * 4 && dst.bytes >= count * 2);
            self.call("narrow partial to BF16")
        }
        fn publish(&self, remote: usize, source: *const c_void, bytes: usize) -> Result<()> {
            assert_eq!(remote, 1 - self.owner);
            assert_eq!(source, (0x3000 + remote * 0x100) as *const c_void);
            assert_eq!(bytes, self.operands[remote].len() * 2);
            self.call("remote-only push")
        }
        fn land(&self, owner: usize) -> Result<()> {
            assert_eq!(owner, self.owner);
            self.call("owner wait")
        }
        fn sum(&self, owner: usize, ranks: [*const c_void; 2], output: *mut u16, count: usize) -> Result<()> {
            assert_eq!(owner, self.owner);
            assert_eq!(output, self.output().ptr.cast());
            let recv_owner = 0x3000 + owner * 0x100;
            let mut expected = [std::ptr::null(); 2];
            expected[owner] = (recv_owner + count * 2) as *const c_void;
            expected[1 - owner] = recv_owner as *const c_void;
            assert_eq!(ranks, expected, "BF16 wire operands must remain rank0 then rank1");
            self.call("rank-ordered BF16->FP32 sum")?;
            self.result.replace((0..count).map(|i| {
                let a = f32::from_bits((bf16(self.operands[0][i]) as u32) << 16);
                let b = f32::from_bits((bf16(self.operands[1][i]) as u32) << 16);
                bf16(a + b)
            }).collect());
            Ok(())
        }
        fn consumers(&mut self, owner: usize) -> Result<()> {
            assert_eq!(owner, self.owner);
            self.call("join both exact lane consumers")
        }
    }

    fn bf16(value: f32) -> u16 {
        let bits = value.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }

    fn reduce(protocol: &mut Protocol) -> Result<()> {
        let inputs = protocol.inputs();
        let output = protocol.output();
        let owner = protocol.owner;
        submit_scoped(|| Ok(()), || Ok(()), |scope|
            token_owner_with(scope, protocol, owner, 1, 8, inputs, output,
                PartialDtype::F32, PartialLayout::Tokens))
    }

    #[test]
    fn token_sum_is_one_way_fixed_rank_bf16_wire_with_f32_accumulation() -> Result<()> {
        for owner in 0..2 {
            let mut protocol = Protocol::new(owner);
            reduce(&mut protocol)?;
            assert_eq!(*protocol.calls.borrow(), [
                "join both exact lane producers",
                "narrow partial to BF16",
                "remote-only push",
                "owner wait",
                "narrow partial to BF16",
                "rank-ordered BF16->FP32 sum",
                "join both exact lane consumers",
            ]);
            let expected: Vec<u16> = (0..8).map(|i| {
                let a = f32::from_bits((bf16(protocol.operands[0][i]) as u32) << 16);
                let b = f32::from_bits((bf16(protocol.operands[1][i]) as u32) << 16);
                bf16(a + b)
            }).collect();
            assert_eq!(*protocol.result.borrow(), expected);
        }
        assert_eq!(token_extent(4096, 3584)?.1, 4096 * 7168 * 2,
            "Kimi FP32 latent payload borrows the existing BF16 hidden slot exactly");
        Ok(())
    }

    #[test]
    fn token_reduction_rejects_invalid_planes_before_any_enqueue() {
        for case in 0..20 {
            let mut protocol = Protocol::new(0);
            let mut inputs = protocol.inputs();
            let mut output = protocol.output();
            let (mut owner, mut rows, mut width) = (0, 1, 8);
            let (mut dtype, mut layout) = (PartialDtype::F32, PartialLayout::Tokens);
            match case {
                0 => owner = 2,
                1 => rows = 0,
                2 => width = 0,
                3 => width = usize::MAX,
                4 => dtype = PartialDtype::Bf16,
                5 => layout = PartialLayout::Routes { topk: 16 },
                6 => inputs[0].bytes = 31,
                7 => inputs[1].device_id = 3,
                8 => inputs[1].ptr = std::ptr::null_mut(),
                9 => output.ptr = inputs[0].ptr,
                10 => output.ptr = 0x3000usize as *mut c_void,
                11 => output.bytes = 15,
                12 => protocol.capacity = 31,
                13 => inputs[0].ptr = (usize::MAX - 15) as *mut c_void,
                14 => inputs[1].ptr = 0x2004usize as *mut c_void,
                15 => width = 2,
                16 => { width = 4096 * 16384 + 8; protocol.capacity = usize::MAX; },
                17 => inputs[0].ptr = 0x1004usize as *mut c_void,
                18 => width = 4, // bf16_bytes = 8 violates 16-byte wire ABI
                _ => output.ptr = 0x4001usize as *mut c_void,
            }
            let result = submit_scoped(|| Ok(()), || Ok(()), |scope|
                token_owner_with(scope, &mut protocol, owner, rows, width, inputs, output,
                    dtype, layout));
            assert!(result.is_err(), "case {case}");
            assert!(protocol.calls.borrow().is_empty(), "case {case} queued work");
        }
    }

    #[test]
    fn token_reduction_slot_reuse_is_ordered_across_owners_and_requests() -> Result<()> {
        use crate::shared::peer_split::order::{check_submission_faults, Schedule};
        let mut schedule = Schedule::default();
        for _request in 0..3 {
            for owner in [0, 1, 1, 0] {
                let mut protocol = Protocol::new(owner);
                for _ in 0..3 { reduce(&mut protocol)?; }
                // This checker covers balanced native publication generations,
                // not CUDA event edges (covered by the four-stream model below).
                schedule.push(1 - owner, "token-partial", 0, "FP32 token push");
                schedule.wait(owner, "token-partial", 0, "owner landing before sum/consumer joins");
            }
            schedule.end_request();
        }
        check_submission_faults(&schedule).unwrap();
        Ok(())
    }

    #[test]
    fn token_reduction_event_joins_prevent_early_slot_and_sender_reuse() {
        #[derive(Clone, Copy)]
        enum Op { Produce(usize), WaitProduced(usize, usize), Push(usize), Land(usize),
            Sum(usize), Complete(usize), WaitComplete(usize) }
        #[derive(Clone, Default)]
        struct State {
            at: [usize; 4], produced: [[bool; 2]; 4], complete: [bool; 4],
            published: [bool; 4], landed: [bool; 4], consumed: [bool; 4],
        }
        fn visit(queues: &[Vec<Op>; 4], state: State, seen: &mut std::collections::HashSet<[usize; 4]>) {
            if !seen.insert(state.at) { return; }
            let mut progressed = false;
            for stream in 0..4 {
                let Some(op) = queues[stream].get(state.at[stream]) else { continue };
                let mut next = state.clone();
                match *op {
                    Op::Produce(step) => {
                        assert!(step == 0 || next.consumed[step - 1], "sender reused before owner sum");
                        next.produced[step][stream] = true;
                    }
                    Op::WaitProduced(step, rank) => if !next.produced[step][rank] { continue },
                    Op::Push(step) => {
                        assert!(step == 0 || next.consumed[step - 1], "receive slot overwritten before owner sum");
                        next.published[step] = true;
                    }
                    Op::Land(step) => {
                        if !next.published[step] { continue }
                        next.landed[step] = true;
                    }
                    Op::Sum(step) => {
                        assert!(next.landed[step] && next.produced[step] == [true; 2]);
                        next.consumed[step] = true;
                    }
                    Op::Complete(step) => { assert!(next.consumed[step]); next.complete[step] = true; }
                    Op::WaitComplete(step) => if !next.complete[step] { continue },
                }
                next.at[stream] += 1;
                progressed = true;
                visit(queues, next, seen);
            }
            assert!(progressed || (0..4).all(|stream| state.at[stream] == queues[stream].len()),
                "event graph deadlocked");
        }
        // Re-recorded CUDA events bind waits to the generation current at host
        // enqueue. Enumerate every legal device interleaving, including across
        // request boundaries, for both repeated and alternating owners.
        for owners in [[0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1], [1, 0, 1, 0]] {
            let mut queues: [Vec<Op>; 4] = std::array::from_fn(|_| Vec::new());
            for (step, owner) in owners.into_iter().enumerate() {
                for rank in 0..2 {
                    queues[rank].extend([Op::Produce(step), Op::WaitComplete(step)]);
                    queues[rank + 2].extend([Op::WaitProduced(step, 0), Op::WaitProduced(step, 1)]);
                }
                queues[3 - owner].push(Op::Push(step));
                queues[2 + owner].extend([Op::Land(step), Op::Sum(step), Op::Complete(step)]);
            }
            visit(&queues, State::default(), &mut std::collections::HashSet::new());
        }
    }

    #[test]
    fn token_reduction_enqueue_failures_and_cancellation_use_submission_teardown() {
        for owner in 0..2 {
            for failure in 0..7 {
                for cancel in [false, true] {
                    let protocol = RefCell::new(Protocol::new(owner));
                    protocol.borrow_mut().fail = Some(failure);
                    let drained = Cell::new(0);
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| submit_scoped(
                        || protocol.borrow().require_live(),
                        || { protocol.borrow().retired.set(true); drained.set(drained.get() + 1); Ok(()) },
                        |scope| {
                            let mut protocol = protocol.borrow_mut();
                            let inputs = protocol.inputs();
                            let output = protocol.output();
                            let result = token_owner_with(scope, &mut *protocol, owner, 1, 8,
                                inputs, output, PartialDtype::F32, PartialLayout::Tokens);
                            if cancel { panic!("injected cancellation after enqueue prefix"); }
                            result
                        })));
                    if cancel { assert!(result.is_err()); }
                    else { assert!(StepFailure::is_terminal(&result.unwrap().unwrap_err())); }
                    assert_eq!(drained.get(), 1);
                    assert!(protocol.borrow().retired.get());
                    assert!(submit_scoped(|| protocol.borrow().require_live(),
                        || panic!("retired submission drained twice"), |_| Ok(())).is_err());
                }
            }
        }
    }
}

#[cfg(test)]
mod owner_tests {
    use super::*;
    use cuteafd_core::ExpertGeometry;

    #[test]
    fn token_sum_reducer_refuses_route_planes_that_would_fit_its_staging() -> Result<()> {
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let mut reducer = OwnerReduce::new(devices, Combine::OwnerReduce { owner: 0 }, 80, geometry, PartialLayout::Tokens)?;
        let partials = [0, 1].map(|rank| Allocation::new(devices[rank], 6 * 5120 * 4, crate::shared::memory::TEST));
        let [local, remote] = partials;
        let (local, remote) = (local?, remote?);
        let producers = [Stream::new(devices[0])?, Stream::new(devices[1])?];
        for dtype in [PartialDtype::F32, PartialDtype::Bf16] {
            // SAFETY: every plane outlives this call, which returns before any launch.
            let refused = tokio::runtime::Builder::new_current_thread().build()?.block_on(unsafe {
                reducer.reduce(&local, &remote, &producers[0], &producers[1], 1, dtype, PartialLayout::Routes { topk: 6 })
            });
            assert!(refused.unwrap_err().to_string().contains("6 planes per row, admitted for 1"), "{dtype:?}");
        }
        Ok(())
    }

    #[test]
    fn owner_workspace_matches_native_abi_and_rejects_unsupported_geometry() -> Result<()> {
        let geometry = ExpertGeometry::DEEPSEEK_V41;
        let routes = PartialLayout::Routes { topk: 6 };
        assert_eq!(
            OwnerReduce::workspace_bytes(16, geometry, routes)?,
            16 * 5120 * (6 * 4 + 2)
        );
        // Ranks that only ever sum per token stage one plane, not one per route.
        assert_eq!(OwnerReduce::workspace_bytes(16, geometry, PartialLayout::Tokens)?, 16 * 5120 * (4 + 2));
        assert_eq!(OwnerReduce::allocation_sizes(16, geometry, PartialLayout::Tokens)?, [16 * 5120 * 4, 16 * 5120 * 2]);
        assert!(OwnerReduce::workspace_bytes(16, geometry, PartialLayout::Routes { topk: 3 }).is_err());
        for unsupported in [
            ExpertGeometry::DEEPSEEK_V4_FLASH,
            ExpertGeometry::GLM5,
            ExpertGeometry {
                topk: 3,
                ..geometry
            },
        ] {
            assert!(OwnerReduce::workspace_bytes(16, unsupported, PartialLayout::Tokens).is_err());
        }
        assert!(OwnerReduce::workspace_bytes(0, geometry, routes).is_err());
        assert!(OwnerReduce::workspace_bytes(4097, geometry, routes).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod fused_sum_live_tests {
    use super::*;
    use std::sync::Mutex;

    /// (kernel, rank0, rank1, out, first extent, hidden, dtype, live_rows_ptr) per host "launch".
    type Call = (&'static str, usize, usize, usize, u64, u32, u32, usize);
    static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());

    unsafe extern "C" fn partial(_: *const f32, _: *const u16, _: *mut c_void, _: u64, _: u32, _: *mut c_void) -> i32 {
        CALLS.lock().unwrap().push(("partial", 0, 0, 0, 0, 0, 0, 0));
        0
    }
    unsafe extern "C" fn sum(a: *const c_void, b: *const c_void, out: *mut u16, count: u64, dtype: u32,
        _: *mut c_void) -> i32 {
        CALLS.lock().unwrap().push(("sum", a as usize, b as usize, out as usize, count, 0, dtype, 0));
        0
    }
    unsafe extern "C" fn sum_live(a: *const c_void, b: *const c_void, out: *mut u16, rows: u32, hidden: u32,
        dtype: u32, live: *const u32, _: *mut c_void) -> i32 {
        CALLS.lock().unwrap().push(("sum_live", a as usize, b as usize, out as usize, u64::from(rows), hidden,
            dtype, live as usize));
        0
    }

    #[test]
    fn sum_live_forwards_bucket_rows_and_live_pointer_and_never_falls_back() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let (rank0, rank1, out) = (0x1000usize as *const c_void, 0x2000usize as *const c_void, 0x3000usize as *mut u16);
        let live_word = 5u32;
        let live: *const u32 = &live_word;
        for exchange in [ExchangeDtype::Bf16, ExchangeDtype::F32] {
            CALLS.lock().unwrap().clear();
            // SAFETY: the functions only record their arguments.
            let combine = FusedCombine { kernels: unsafe { RtxTp2Combine::from_host_kernels_for_tests(
                &library, partial, sum, None, Some(sum_live)) }, exchange };
            // SAFETY: host functions only record their arguments; no pointer is dereferenced.
            unsafe {
                combine.sum_live(rank0, rank1, out, 8, 6144, std::ptr::null(), std::ptr::null_mut())?;
                combine.sum_live(rank0, rank1, out, 8, 6144, live, std::ptr::null_mut())?;
            }
            let calls = CALLS.lock().unwrap().clone();
            // Null live pointer: the exact-row sum over rows * hidden elements.
            assert_eq!(calls[0], ("sum", 0x1000, 0x2000, 0x3000, 8 * 6144, 0, exchange as u32, 0));
            // Live pointer: bucket rows and hidden forwarded separately with the device bound.
            assert_eq!(calls[1], ("sum_live", 0x1000, 0x2000, 0x3000, 8, 6144, exchange as u32, live as usize));
            assert_eq!(calls.len(), 2);

            let unaligned = (live as usize + 1) as *const u32;
            // SAFETY: rejected before any host function runs.
            let err = unsafe { combine.sum_live(rank0, rank1, out, 8, 6144, unaligned, std::ptr::null_mut()) }
                .unwrap_err();
            assert!(err.to_string().contains("unaligned"), "{err:#}");

            // SAFETY: as above.
            let without_live = FusedCombine { kernels: unsafe { RtxTp2Combine::from_host_kernels_for_tests(
                &library, partial, sum, None, None) }, exchange };
            // SAFETY: rejected before any host function runs.
            let err = unsafe { without_live.sum_live(rank0, rank1, out, 8, 6144, live, std::ptr::null_mut()) }
                .unwrap_err();
            assert!(err.to_string().contains("cuteafd_rtx_tp2_sum_live_async"), "{err:#}");
            assert_eq!(CALLS.lock().unwrap().len(), 2, "a bucketed sum must never fall back to the exact-row sum");
        }
        Ok(())
    }
}

/// Host stand-ins for `native/shared/cuda/route_reduce.cu` (`rtx_tp2_partial`, `rtx_tp2_sum`)
/// used by CPU tests on host-memory device fixtures.
#[cfg(any(test, feature = "test-support"))]
pub mod host_kernels {
    use super::{ExchangeDtype, FusedCombine};
    use cuteafd_ffi::{F32Add, NativeLibrary, RtxTp2Combine};
    use std::ffi::c_void;

    pub fn f32_of(bits: u16) -> f32 {
        f32::from_bits(u32::from(bits) << 16)
    }

    /// Nearest BF16, ties to even, matching `__float2bfloat16_rn` (both CUDA
    /// `cuda_bf16.hpp` `__internal_float2bfloat16` and SM120 `cvt.rn.bf16.f32`
    /// canonicalize every NaN, regardless of sign or payload, to `0x7fff`).
    pub fn bf16_of(value: f32) -> u16 {
        if value.is_nan() {
            return 0x7fff;
        }
        let bits = value.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }

    /// The planes of one [`sum`]: its stream, both inputs and the output, each as (address, bytes).
    #[derive(Debug, Clone, Copy)]
    pub struct Sum { pub stream: usize, pub inputs: [(usize, usize); 2], pub output: (usize, usize) }
    type Emitter = unsafe extern "C" fn(std::ffi::c_char);
    thread_local! { static TRACE: std::cell::RefCell<(Option<Emitter>, Vec<Sum>)> = const { std::cell::RefCell::new((None, Vec::new())) }; }
    /// From here on every [`sum`] of this thread is kept for [`take_sums`] and is the event `+`. `None` ends that.
    pub fn trace_sums(emit: Option<Emitter>) { TRACE.set((emit, Vec::new())); }
    pub fn take_sums() -> Vec<Sum> { TRACE.with_borrow_mut(|(_, sums)| std::mem::take(sums)) }

    /// Host counterpart of `cuteafd_f32_add_async` (`residual.cu`).
    /// # Safety
    /// All three pointers must address `count` host elements.
    pub unsafe extern "C" fn add(a: *const f32, b: *const f32, out: *mut f32, count: usize, stream: *mut c_void) -> i32 {
        let bytes = count * 4;
        let emit = TRACE.with_borrow_mut(|(emit, sums)| {
            if emit.is_some() {
                sums.push(Sum { stream: stream as usize, inputs: [(a as usize, bytes), (b as usize, bytes)], output: (out as usize, bytes) });
            }
            *emit
        });
        // SAFETY: the test keeps the emitter's library loaded until it ends the trace.
        if let Some(emit) = emit { unsafe { emit(b'+' as _) }; }
        for i in 0..count { unsafe { *out.add(i) = *a.add(i) + *b.add(i) }; }
        0
    }

    /// Host counterpart of `cuteafd_rtx_tp2_partial_async` (`route_reduce.cu:615-636`).
    /// Either `routed` or `shared` may be null; `out` and `count > 0` are required.
    /// # Safety
    /// Non-null pointers must address `count` initialized (or writable) host elements.
    pub unsafe extern "C" fn partial(
        routed: *const f32,
        shared: *const u16,
        out: *mut c_void,
        count: u64,
        dtype: u32,
        stream: *mut c_void,
    ) -> i32 {
        if count == 0 || dtype > 1 || out.is_null() {
            return 1;
        }
        let in0 = if routed.is_null() { (0, 0) } else { (routed as usize, count as usize * 4) };
        let in1 = if shared.is_null() { (0, 0) } else { (shared as usize, count as usize * 2) };
        let out_bytes = count as usize * if dtype == 1 { 4 } else { 2 };
        let emit = TRACE.with_borrow_mut(|(emit, sums)| {
            if emit.is_some() {
                sums.push(Sum { stream: stream as usize, inputs: [in0, in1], output: (out as usize, out_bytes) });
            }
            *emit
        });
        // SAFETY: the test keeps the emitter's library loaded until it ends the trace.
        if let Some(emit) = emit { unsafe { emit(b'+' as _) }; }
        for i in 0..count as usize {
            // SAFETY: caller's host-memory fixture buffers cover `count` elements.
            unsafe {
                let mut value = if routed.is_null() { 0.0 } else { *routed.add(i) };
                if !shared.is_null() {
                    value += f32_of(*shared.add(i));
                }
                if dtype == 1 {
                    *out.cast::<f32>().add(i) = value;
                } else {
                    *out.cast::<u16>().add(i) = bf16_of(value);
                }
            }
        }
        0
    }

    /// Host counterpart of `cuteafd_rtx_tp2_partial_live_async`.
    /// # Safety
    /// Non-null pointers must address at least `min(rows, *live_rows_ptr) * hidden` host elements.
    pub unsafe extern "C" fn partial_live(
        routed: *const f32,
        shared: *const u16,
        out: *mut c_void,
        rows: u32,
        hidden: u32,
        dtype: u32,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> i32 {
        if live_rows_ptr.is_null() {
            return 1;
        }
        let live = unsafe { *live_rows_ptr }.min(rows);
        if live == 0 {
            return 0;
        }
        unsafe { partial(routed, shared, out, u64::from(live) * u64::from(hidden), dtype, stream) }
    }

    /// Host counterpart of `cuteafd_rtx_tp2_sum_live_async`.
    /// # Safety
    /// All operand pointers must address at least `min(rows, *live_rows_ptr) * hidden` host elements.
    pub unsafe extern "C" fn sum_live(
        rank0: *const c_void,
        rank1: *const c_void,
        out: *mut u16,
        rows: u32,
        hidden: u32,
        dtype: u32,
        live_rows_ptr: *const u32,
        stream: *mut c_void,
    ) -> i32 {
        if live_rows_ptr.is_null() {
            return 1;
        }
        let live = unsafe { *live_rows_ptr }.min(rows);
        if live == 0 {
            return 0;
        }
        unsafe { sum(rank0, rank1, out, u64::from(live) * u64::from(hidden), dtype, stream) }
    }

    /// Host counterpart of `cuteafd_rtx_tp2_sum_async` (`route_reduce.cu:638-658`).
    /// # Safety
    /// All three pointers must address `count` host elements of the selected dtype.
    pub unsafe extern "C" fn sum(
        rank0: *const c_void,
        rank1: *const c_void,
        out: *mut u16,
        count: u64,
        dtype: u32,
        stream: *mut c_void,
    ) -> i32 {
        if count == 0 || dtype > 1 || rank0.is_null() || rank1.is_null() || out.is_null() {
            return 1;
        }
        let input = count as usize * if dtype == 1 { 4 } else { 2 };
        // Called outside the borrow: a panic in here would abort the process.
        let emit = TRACE.with_borrow_mut(|(emit, sums)| {
            if emit.is_some() {
                sums.push(Sum { stream: stream as usize, inputs: [(rank0 as usize, input), (rank1 as usize, input)], output: (out as usize, count as usize * 2) });
            }
            *emit
        });
        // SAFETY: the test keeps the emitter's library loaded until it ends the trace.
        if let Some(emit) = emit { unsafe { emit(b'+' as _) }; }
        for i in 0..count as usize {
            // SAFETY: caller's host-memory fixture buffers cover `count` elements.
            unsafe {
                let a = if dtype == 1 {
                    *rank0.cast::<f32>().add(i)
                } else {
                    f32_of(*rank0.cast::<u16>().add(i))
                };
                let b = if dtype == 1 {
                    *rank1.cast::<f32>().add(i)
                } else {
                    f32_of(*rank1.cast::<u16>().add(i))
                };
                *out.add(i) = bf16_of(a + b);
            }
        }
        0
    }

    pub fn load(library: &NativeLibrary, exchange: ExchangeDtype) -> (FusedCombine<'_>, F32Add<'_>) {
        // SAFETY: each function touches exactly the elements its kernel would.
        unsafe {
            (FusedCombine {
                kernels: RtxTp2Combine::from_host_kernels_for_tests(
                    library, partial, sum, Some(partial_live), Some(sum_live),
                ),
                exchange,
            },
                F32Add::from_host_kernel_for_tests(library, add))
        }
    }
}

#[cfg(test)]
mod host_kernel_tests {
    use super::host_kernels::{bf16_of, f32_of, partial, sum};
    use std::ffi::c_void;

    #[test]
    fn bf16_of_canonicalizes_nans_without_overflow_including_negative_nan() {
        for bits in [
            0xffff_ffffu32,
            0x7fff_ffff,
            0x7f80_0001,
            0xff80_0001,
            0x7fc0_0000,
            0xffc0_0000,
        ] {
            let out = bf16_of(f32::from_bits(bits));
            assert_eq!(out, 0x7fff, "expected NVIDIA canonical BF16 NaN 0x7fff for {bits:#010x}");
            assert!(f32_of(out).is_nan());
        }
        assert_eq!(bf16_of(f32::INFINITY), 0x7f80);
        assert_eq!(bf16_of(f32::NEG_INFINITY), 0xff80);
        assert_eq!(bf16_of(-f32::MAX), 0xff80);
        assert_eq!(bf16_of(0.0), 0x0000);
        assert_eq!(bf16_of(-0.0), 0x8000);
        assert_eq!(bf16_of(1.0), 0x3f80);

        let neg_nan = f32::from_bits(0xffff_ffff);
        let mut out_partial = 0u16;
        let mut out_sum = 0u16;
        // SAFETY: local scalar pointers address 1 initialized/writable element.
        unsafe {
            assert_eq!(
                partial(
                    &neg_nan,
                    std::ptr::null(),
                    (&mut out_partial as *mut u16).cast::<c_void>(),
                    1,
                    0,
                    std::ptr::null_mut(),
                ),
                0
            );
            assert_eq!(
                sum(
                    (&neg_nan as *const f32).cast::<c_void>(),
                    (&neg_nan as *const f32).cast::<c_void>(),
                    &mut out_sum,
                    1,
                    1,
                    std::ptr::null_mut(),
                ),
                0
            );
        }
        assert_eq!(out_partial, 0x7fff);
        assert_eq!(out_sum, 0x7fff);
    }
}

#[cfg(test)]
mod shared_half_tests {
    use super::{host_kernels::{bf16_of, f32_of}, *};

    fn buffer(values: &mut [f32]) -> CuteafdDeviceBuffer {
        CuteafdDeviceBuffer { ptr: values.as_mut_ptr().cast(), bytes: values.len() * 4, device_id: 0, flags: 0 }
    }

    /// One rank's payload as bits (BF16 payloads in the low half); `sum` comes back too.
    fn payload(combine: &FusedCombine<'_>, add: &F32Add<'_>, routed: &[f32], shared: &[f32], hidden: usize)
        -> Result<(Vec<u32>, Vec<f32>)> {
        let (mut routed, mut shared) = (routed.to_vec(), shared.to_vec());
        let (mut sum, mut out) = (vec![f32::NAN; routed.len()], vec![0u32; routed.len()]);
        let rows = routed.len() / hidden;
        // SAFETY: the host kernels read and write the four live, disjoint vectors.
        unsafe { combine.partial_f32(add, buffer(&mut routed), buffer(&mut shared), buffer(&mut sum),
            out.as_mut_ptr().cast(), rows, hidden, std::ptr::null_mut())?; }
        Ok((out, sum))
    }

    #[test]
    fn an_fp32_shared_half_is_rounded_once_for_a_bf16_link_and_never_for_an_fp32_link() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        const HIDDEN: usize = 8;
        // 1 + 2^-8 + 2^-20 lies just above a BF16 tie; a shared half rounded first lands on the tie.
        let edge = 2f32.powi(-8) + 2f32.powi(-20);
        assert_eq!((bf16_of(1.0 + edge), bf16_of(1.0 + f32_of(bf16_of(edge)))), (0x3f81, 0x3f80));
        let mut state = 0x863u64;
        let mut plane = |scale: f32| (0..64 * HIDDEN).map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 40) as f32 / (1u64 << 23) as f32 - 1.0) * scale
        }).collect::<Vec<f32>>();
        let mut halves = [(plane(1.0), plane(3.0)), (plane(1.0), plane(0.3))];
        (halves[0].0[0], halves[0].1[0]) = (1.0, edge);
        for exchange in [ExchangeDtype::Bf16, ExchangeDtype::F32] {
            let (combine, add) = host_kernels::load(&library, exchange);
            let mut whole = Vec::new();
            for (routed, shared) in &halves {
                let (out, scratch) = payload(&combine, &add, routed, shared, HIDDEN)?;
                for i in 0..routed.len() {
                    let exact = routed[i] + shared[i];
                    let sent = if exchange == ExchangeDtype::F32 { out[i] } else {
                        u32::from((out[i / 2] >> (16 * (i % 2))) as u16) };
                    assert_eq!(sent, if exchange == ExchangeDtype::F32 { exact.to_bits() } else { bf16_of(exact).into() });
                    // An FP32 link leaves the scratch alone, so a caller need not have any.
                    assert!(if exchange == ExchangeDtype::F32 { scratch[i].is_nan() } else { scratch[i] == exact });
                }
                whole.push(out);
            }
            // Each row count gives the first rows of the 64-row payloads and of their rank-order sum.
            let total = |a: &[u32], b: &[u32], rows: usize| -> Result<Vec<u16>> {
                let mut out = vec![0u16; rows * HIDDEN];
                // SAFETY: host kernels over live vectors.
                unsafe { combine.sum(a.as_ptr().cast(), b.as_ptr().cast(), out.as_mut_ptr(), rows, HIDDEN, std::ptr::null_mut())?; }
                Ok(out)
            };
            let full = total(&whole[0], &whole[1], 64)?;
            for rows in 1..=64 {
                let parts = halves.iter().map(|(routed, shared)| payload(&combine, &add, &routed[..rows * HIDDEN],
                    &shared[..rows * HIDDEN], HIDDEN).map(|p| p.0)).collect::<Result<Vec<_>>>()?;
                let words = combine.payload_bytes(rows, HIDDEN) / 4;
                assert!((0..2).all(|rank| parts[rank][..words] == whole[rank][..words]), "{exchange:?} {rows} rows");
                assert_eq!(total(&parts[0], &parts[1], rows)?, full[..rows * HIDDEN], "{exchange:?} {rows} rows");
            }
        }
        Ok(())
    }
}
