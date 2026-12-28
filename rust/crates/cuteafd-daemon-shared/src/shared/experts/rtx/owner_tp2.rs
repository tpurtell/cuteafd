//! Routed TP2 halves broadcast from and reduce onto the whole-layer owner.
use crate::shared::memory::device::{Allocation, Device};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{expert_usage::UsagePhase, NativeLibrary};
use std::ffi::c_void;

#[derive(Debug, Clone, Copy)]
struct Tp2Rows {
    input: usize,
    ids: usize,
    weights: usize,
    bytes: usize,
    partial_bytes: usize,
    reduction_bytes: usize,
    exchange_slot_bytes: usize,
}

impl Tp2Rows {
    fn transfer_bytes(&self) -> usize { self.bytes.max(self.partial_bytes) }

    fn new(hidden: usize, topk: usize, rows: usize, wire: bool,
        partial: crate::shared::experts::rtx::PartialDtype) -> Result<Self> {
        use crate::shared::experts::rtx::PartialDtype;
        let element_bytes = match partial { PartialDtype::F32 => 4, PartialDtype::Bf16 => 2 };
        let layout = cuteafd_loader_placement::serving_capacity::OwnerTp2Rows::with_partial(
            hidden as u64, topk as u64, rows as u64, wire, element_bytes)?;
        Ok(Self { input: usize::try_from(layout.input)?, ids: usize::try_from(layout.ids)?,
            weights: usize::try_from(layout.weights)?, bytes: usize::try_from(layout.bytes)?,
            partial_bytes: usize::try_from(layout.partial_bytes)?,
            reduction_bytes: usize::try_from(layout.reduction_bytes)?,
            exchange_slot_bytes: usize::try_from(layout.exchange_slot_bytes)? })
    }
}

#[derive(Clone, Copy)]
enum Destination {
    Routed(*mut c_void),
    Shared { shared: *const c_void, output: *mut c_void },
}
impl Destination {
    fn reduction(self, scratch: *mut c_void) -> *mut c_void {
        match self { Self::Routed(output) => output, Self::Shared { .. } => scratch }
    }
    fn shared_add(self) -> Option<(*const c_void, *mut c_void)> {
        match self { Self::Routed(_) => None, Self::Shared { shared, output } => Some((shared, output)) }
    }
}

/// TP2 routed halves reduce only onto the whole-attention owner. The next
/// broadcast cannot overtake that owner's sum, so both rank workspaces are
/// serialized without a host synchronization on the request path.
pub struct OwnerTp2<'a> {
    library: &'a NativeLibrary,
    ranks: [Device<'a>; 2],
    pub experts: std::mem::ManuallyDrop<[Box<dyn crate::shared::experts::rtx::RtxExpertLayer + 'a>; 2]>,
    pub exchange: std::mem::ManuallyDrop<crate::shared::peer_split::PeerExchange<'a>>,
    combine: [cuteafd_ffi::RtxTp2Combine<'a>; 2],
    send: [Allocation<'a>; 2],
    reduced: [Allocation<'a>; 2],
    hidden: usize,
    topk: usize,
    max_rows: usize,
    pub wire: bool,
}

impl<'a> OwnerTp2<'a> {
    pub fn new(library: &'a NativeLibrary, ranks: [crate::shared::peer_split::RankDevice; 2],
        experts: [Box<dyn crate::shared::experts::rtx::RtxExpertLayer + 'a>; 2],
        hidden: usize, topk: usize, max_rows: usize, decode_rows: usize, wire: bool, tag_prefix: &str) -> Result<Self> {
        use crate::shared::experts::rtx::{prime_programs, RtxShard};
        ensure!(!tag_prefix.is_empty() && decode_rows > 0 && decode_rows <= max_rows,
            "invalid owner TP2 tag or decode extent");
        ensure!(experts.iter().all(|expert| expert.uses_fp8_input() == wire),
            "owner TP2 input ABI differs from selected experts");
        ensure!(experts[0].partial() == experts[1].partial()
            && experts[0].layers() == experts[1].layers(), "owner TP2 halves disagree");
        for rank in 0..2 {
            ensure!(experts[rank].shard() == RtxShard::Tp2 { rank: rank as u8 }
                && experts[rank].device() == ranks[rank].device, "owner TP2 rank ownership mismatch");
        }
        let layout = Tp2Rows::new(hidden, topk, max_rows, wire, experts[0].partial())?;
        let devices = ranks.map(|rank| Device { library, id: rank.device });
        let zero = |rank: usize, bytes, tag| -> Result<Allocation<'a>> {
            let allocation = Allocation::new(devices[rank], bytes, tag)?;
            devices[rank].run(|| library.cuda_zero_bytes(allocation.buffer, bytes))?;
            Ok(allocation)
        };
        let _scope = devices[0].enter()?;
        let exchange = crate::shared::peer_split::PeerExchange::new_abortable(library, ranks, 2,
            layout.exchange_slot_bytes, {
                let decode = Tp2Rows::new(hidden, topk, decode_rows, wire, experts[0].partial())?;
                decode.transfer_bytes()
            })?;
        let combine = [devices[0].run(|| library.rtx_tp2_combine())?, devices[1].run(|| library.rtx_tp2_combine())?];
        // Local wire-packing scratch for this rank's routed rows, and the reduce output of both
        // ranks' partials. The exchange's own landing slots are the transport backing.
        let send_tag = crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace,
            &format!("{tag_prefix}/tp2-send"));
        let reduce_tag = crate::shared::memory::tag(crate::shared::memory::MemoryKind::Workspace,
            &format!("{tag_prefix}/tp2-reduce"));
        let send = [zero(0, layout.bytes, send_tag)?, zero(1, layout.bytes, send_tag)?];
        let reduced = [zero(0, layout.reduction_bytes, reduce_tag)?, zero(1, layout.reduction_bytes, reduce_tag)?];
        let mut tp2 = Self { library, ranks: devices, experts: std::mem::ManuallyDrop::new(experts),
            exchange: std::mem::ManuallyDrop::new(exchange), combine, send, reduced,
            hidden, topk, max_rows, wire };
        // Every program runs once before any peer wait: CUDA may load one at its first launch and wait for the device to
        // idle, which it never does behind a peer flag that is not published yet.
        for rank in 0..2 {
            let input = tp2.input(tp2.send[rank].buffer.ptr);
            let routes = tp2.routes(tp2.send[rank].buffer.ptr, layout);
            let stream = tp2.exchange.stream(rank);
            devices[rank].run(|| {
                // SAFETY: zeroed input/routes cover max_rows and stay until the drain, and no peer waits exist yet.
                unsafe {
                    prime_programs(&mut *tp2.experts[rank], input, routes, max_rows, stream)?;
                    library.cuda_stream_synchronize(stream)?;
                }
                let partial = cuteafd_ffi::CuteafdDeviceBuffer { ptr: tp2.experts[rank].output(),
                    bytes: layout.partial_bytes, device_id: devices[rank].id, ..Default::default() };
                library.cuda_zero_bytes(partial, partial.bytes)?;
                // Before waits exist, an admitted receive slot is idle scratch.
                let shared = tp2.exchange.recv(rank, 0)?;
                // SAFETY: initialize geometry-generic BF16->F32 sum and add on disjoint retained buffers.
                unsafe {
                    tp2.combine[rank].sum(shared, shared, tp2.reduced[rank].buffer.ptr.cast(),
                        max_rows * hidden, cuteafd_ffi::RtxPartialDtype::Bf16, stream)?;
                    library.peer_add_bf16(tp2.reduced[rank].buffer.ptr, tp2.reduced[rank].buffer.ptr,
                        shared, max_rows * hidden, stream)?;
                    library.cuda_stream_synchronize(stream)?;
                }
                Ok(())
            })?;
        }
        Ok(tp2)
    }

    pub fn allocation_receipts(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        prefix: &str) -> Result<()> {
        for rank in 0..2 {
            self.experts[rank].allocation_receipts(inventory, &format!("{prefix}.{rank}.experts"))?;
            self.send[rank].inventory(inventory, &format!("{prefix}.{rank}.send"))?;
            self.reduced[rank].inventory(inventory, &format!("{prefix}.{rank}.reduced"))?;
        }
        for (rank, name, buffer) in self.exchange.allocation_buffers() {
            inventory.device(&format!("{prefix}.{rank}.{name}"), buffer)?;
        }
        Ok(())
    }

    pub fn transport_buffers(&self) -> Vec<(usize, String, cuteafd_ffi::CuteafdDeviceBuffer)> {
        let mut buffers = self.exchange.allocation_buffers();
        for rank in 0..2 {
            buffers.push((rank, "send".into(), self.send[rank].buffer));
            buffers.push((rank, "reduced".into(), self.reduced[rank].buffer));
        }
        buffers
    }

    fn input(&self, ptr: *mut c_void) -> crate::shared::experts::rtx::ExpertInput {
        if self.wire { crate::shared::experts::rtx::ExpertInput::Fp8K32(ptr) }
        else { crate::shared::experts::rtx::ExpertInput::Bf16(ptr) }
    }

    fn routes(&self, ptr: *mut c_void, layout: Tp2Rows) -> crate::shared::experts::rtx::Routes {
        crate::shared::experts::rtx::Routes { ids: ptr.cast::<u8>().wrapping_add(layout.ids).cast(),
            weights: ptr.cast::<u8>().wrapping_add(layout.weights).cast() }
    }

    /// A decode or verify step's experts and shared add, on the ranks' decode programs.
    ///
    /// # Safety
    /// Input/routes/shared/output belong to owner, cover rows, are disjoint
    /// except the read-only operands, and stay live until both streams drain.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue(&mut self, owner: usize, layer: usize, rows: usize, input: *const c_void,
        routes: crate::shared::experts::rtx::Routes, shared: *const c_void, output: *mut c_void) -> Result<()> {
        // SAFETY: forwards the retained input/output and ordering contract.
        unsafe { self.enqueue_destination(Some(UsagePhase::Decode), owner, layer, rows, input, routes, Destination::Shared { shared, output }) }
    }

    /// [`Self::enqueue`] for a prefill step, on the ranks' prefill programs.
    ///
    /// # Safety
    /// As [`Self::enqueue`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn enqueue_prefill(&mut self, owner: usize, layer: usize, rows: usize, input: *const c_void,
        routes: crate::shared::experts::rtx::Routes, shared: *const c_void, output: *mut c_void) -> Result<()> {
        // SAFETY: forwards the retained input/output and ordering contract.
        unsafe { self.enqueue_destination(Some(UsagePhase::Prefill), owner, layer, rows, input, routes, Destination::Shared { shared, output }) }
    }

    /// Routed-only reduction; the family owns its single shared add and residual update.
    /// Its steps name no phase, so the ranks' lanes must pick a program that holds any admitted rows.
    ///
    /// # Safety
    /// Input/routes/output belong to owner, cover rows and are disjoint. All
    /// operands stay live until both exchange streams drain; order their producer
    /// and consumer against exchange.stream(owner).
    pub unsafe fn enqueue_routed(&mut self, owner: usize, layer: usize, rows: usize,
        input: *const c_void, routes: crate::shared::experts::rtx::Routes, output: *mut c_void) -> Result<()> {
        // SAFETY: forwards the same retained operands without a shared-add operand.
        unsafe { self.enqueue_destination(None, owner, layer, rows, input, routes, Destination::Routed(output)) }
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn enqueue_destination(&mut self, phase: Option<UsagePhase>, owner: usize, layer: usize, rows: usize, input: *const c_void,
        routes: crate::shared::experts::rtx::Routes, destination: Destination) -> Result<()> {
        self.exchange.require_live()?;
        // SAFETY: caller retains and orders the selected reduction/add destination.
        let result = unsafe { self.enqueue_live(phase, owner, layer, rows, input, routes, destination) };
        if result.is_err() {
            // Publish independently, but the whole-engine boundary owns drainage.
            crate::shared::decode_graph::fatal_drain(self.exchange.publish_abort(), "owner RTX enqueue abort");
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn enqueue_live(&mut self, phase: Option<UsagePhase>, owner: usize, layer: usize, rows: usize, input: *const c_void,
        routes: crate::shared::experts::rtx::Routes, destination: Destination) -> Result<()> {
        use crate::shared::experts::rtx::PartialDtype;
        ensure!(owner < 2 && (1..=self.max_rows).contains(&rows), "invalid owner TP2 owner/rows");
        let peer = 1 - owner;
        let extent = Tp2Rows::new(self.hidden, self.topk, rows, self.wire, self.experts[owner].partial())?;
        let ptr = self.send[owner].buffer.ptr;
        let stream = self.exchange.stream(owner);
        self.ranks[owner].run(|| {
            for (source, offset, bytes) in [(input, 0, extent.input), (routes.ids.cast_const(), extent.ids, rows * self.topk * 4),
                (routes.weights.cast_const(), extent.weights, rows * self.topk * 4)] {
                let dst = cuteafd_ffi::CuteafdDeviceBuffer { ptr: ptr.cast::<u8>().wrapping_add(offset).cast(),
                    bytes, device_id: self.ranks[owner].id, ..Default::default() };
                let src = cuteafd_ffi::CuteafdDeviceBuffer { ptr: source.cast_mut(), ..dst };
                // SAFETY: documented owner inputs are live and destination spans are nonoverlapping.
                unsafe { crate::shared::memory::device::copy_device_ordered(self.library, dst, src, bytes, stream)?; }
            }
            Ok(())
        })?;
        self.exchange.push(owner, 0, ptr, extent.bytes)?;
        self.exchange.wait(peer, 0)?;
        let local_input = self.input(ptr);
        let local_routes = self.routes(ptr, extent);
        let peer_ptr = self.exchange.recv(peer, 0)?;
        let peer_input = self.input(peer_ptr);
        let peer_routes = self.routes(peer_ptr, extent);
        let exchange = &*self.exchange;
        let home = &self.ranks[0];
        let mut abort = || crate::shared::decode_graph::fatal_drain(home.run(|| exchange.publish_abort()),
            "owner TP2 RTX enqueue abort");
        for (rank, input, routes) in [(owner, local_input, local_routes), (peer, peer_input, peer_routes)] {
            let (expert, stream) = (&mut self.experts[rank], exchange.stream(rank));
            // SAFETY: broadcast is ordered before the peer and owner input packing before local work.
            // A failed rank launch publishes both abort words from the home device
            // before returning, so no queued peer wait outlives its producer.
            unsafe {
                match phase {
                    Some(phase) => expert.enqueue_phase(phase, layer, rows, input, routes, stream, &mut abort)?,
                    None => expert.enqueue(layer, rows, input, routes, stream, &mut abort)?,
                }
            }
        }
        let elems = rows * self.hidden;
        let f32_producer = self.experts[owner].partial() == PartialDtype::F32;
        if f32_producer {
            let peer_f32 = cuteafd_ffi::CuteafdDeviceBuffer {
                ptr: self.experts[peer].output(),
                bytes: extent.partial_bytes,
                device_id: self.ranks[peer].id,
                flags: 0,
            };
            self.exchange.push_partial(peer, 1, peer_f32, self.reduced[peer].buffer, elems)?;
        } else {
            self.exchange.push(peer, 1, self.experts[peer].output(), extent.partial_bytes)?;
        }
        self.exchange.wait(owner, 1)?;
        let mine = if f32_producer {
            let owner_f32 = cuteafd_ffi::CuteafdDeviceBuffer {
                ptr: self.experts[owner].output(),
                bytes: extent.partial_bytes,
                device_id: self.ranks[owner].id,
                flags: 0,
            };
            // Slot 0 on `owner` is idle once `peer` consumed its broadcast and published slot 1.
            let owner_bf16 = cuteafd_ffi::CuteafdDeviceBuffer {
                ptr: self.exchange.recv(owner, 0)?,
                bytes: elems * 2,
                device_id: self.ranks[owner].id,
                flags: 0,
            };
            self.exchange.narrow_partial(owner, owner_f32, owner_bf16, elems)?;
            owner_bf16.ptr
        } else {
            self.experts[owner].output()
        };
        let theirs = self.exchange.recv(owner, 1)?;
        let [rank0, rank1] = if owner == 0 { [mine, theirs] } else { [theirs, mine] };
        self.ranks[owner].run(|| {
            // SAFETY: rank BF16 partials arrived on owner; reduction/output storage is disjoint and retained.
            unsafe {
                let reduced = destination.reduction(self.reduced[owner].buffer.ptr);
                self.combine[owner].sum(rank0, rank1, reduced.cast(), elems,
                    cuteafd_ffi::RtxPartialDtype::Bf16, stream)?;
                if let Some((shared, output)) = destination.shared_add() {
                    self.library.peer_add_bf16(reduced, shared, output, elems, stream)?;
                }
                Ok(())
            }
        })
    }
}

impl Drop for OwnerTp2<'_> {
    fn drop(&mut self) {
        use crate::shared::peer_split::TerminalState;
        let complete = match self.exchange.terminal_state() {
            TerminalState::Drained => true,
            // Publish abort before draining: a failed enqueue can leave a peer
            // wait queued whose producer was never reached. An owner an error
            // path already aborted (but no engine terminal finished) drains too.
            TerminalState::Active | TerminalState::Aborting => {
                let aborted = self.exchange.publish_abort();
                let drained = aborted.as_ref().map_err(|_| anyhow::anyhow!("abort unpublished"))
                    .and_then(|()| self.exchange.drain_compute());
                let complete = aborted.is_ok() && drained.is_ok();
                self.exchange.finish_terminal(complete);
                if !complete { tracing::error!(?aborted, ?drained, "owner TP2 streams failed to drain"); }
                complete
            }
            TerminalState::Retained => false,
        };
        if !complete {
            self.library.quarantine_module_after_failed_drain();
            return;
        }
        // SAFETY: both compute streams drained; each retained component drops exactly once.
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.experts);
            std::mem::ManuallyDrop::drop(&mut self.exchange);
        }
    }
}

#[cfg(test)]
#[path = "owner_tp2/prime_tests.rs"]
mod prime_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routed_destination_is_direct_and_never_adds_the_shared_expert() {
        let scratch = 16usize as *mut c_void;
        let output = 32usize as *mut c_void;
        let shared = 48usize as *const c_void;
        let routed = Destination::Routed(output);
        assert_eq!(routed.reduction(scratch), output);
        assert!(routed.shared_add().is_none());
        let combined = Destination::Shared { shared, output };
        assert_eq!(combined.reduction(scratch), scratch);
        assert_eq!(combined.shared_add(), Some((shared, output)));
    }

    #[test]
    fn tp2_payloads_pad_routes_and_check_extents() -> Result<()> {
        use crate::shared::experts::rtx::PartialDtype;
        for wire in [false, true] {
            for rows in [1, 3, 64, 4096] {
                let partial = if wire { PartialDtype::F32 } else { PartialDtype::Bf16 };
                let p = Tp2Rows::new(2560, 10, rows, wire, partial)?;
                let planned = cuteafd_loader_placement::serving_capacity::OwnerTp2Rows::new(
                    2560, 10, rows as u64, wire)?;
                assert_eq!(p.exchange_slot_bytes as u64, planned.exchange_slot_bytes);
                assert_eq!(p.reduction_bytes as u64, planned.reduction_bytes);
                assert_eq!(p.ids % 16, 0);
                assert_eq!(p.weights % 16, 0);
                assert_eq!(p.bytes % 16, 0);
                assert!(p.ids >= p.input && p.weights >= p.ids + rows * 40);
                assert_eq!(p.partial_bytes, rows * 2560 * if wire { 4 } else { 2 });
            }
        }
        assert!(Tp2Rows::new(usize::MAX, 10, 64, false, PartialDtype::F32).is_err());
        assert!(Tp2Rows::new(2561, 10, 64, true, PartialDtype::F32).is_err());
        for (wire, partial, element) in [(false, PartialDtype::F32, 4), (true, PartialDtype::Bf16, 2)] {
            let actual = Tp2Rows::new(2560, 10, 64, wire, partial)?;
            let planned = cuteafd_loader_placement::serving_capacity::OwnerTp2Rows::with_partial(2560, 10, 64, wire, element)?;
            assert_eq!(actual.partial_bytes as u64, planned.partial_bytes);
            assert_eq!(actual.exchange_slot_bytes as u64, planned.exchange_slot_bytes);
        }
        Ok(())
    }

    #[test]
    fn decode_extent_matches_admitted_owner_transport() -> Result<()> {
        use crate::shared::experts::rtx::PartialDtype;
        for wire in [true, false] {
            for hidden in [4096, 5120, 6144] {
                for rows in [1, 16, 64] {
                    let partial = if wire { PartialDtype::F32 } else { PartialDtype::Bf16 };
                    let actual = Tp2Rows::new(hidden, 8, rows, wire, partial)?;
                    let planned = cuteafd_loader_placement::serving_capacity::OwnerTp2Rows::new(
                        hidden as u64, 8, rows as u64, wire)?;
                    assert_eq!(actual.transfer_bytes() as u64, planned.bytes.max(planned.partial_bytes));
                    assert!(actual.transfer_bytes() as u64 <= planned.exchange_slot_bytes);
                }
            }
        }
        Ok(())
    }
}
