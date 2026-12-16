//! Capture-compatible draft expert fork/join on the caller-selected owner.
use super::{
    rank::{Wave, Weights},
    Layout,
};
use crate::shared::experts::{
    exl3::execution::Exl3Modules,
    rtx::{exl3::{Exl3Tp2, Exl3Tp2Weights}, ExpertInput, Routes, RtxExpertLayer, RtxShard},
};
use crate::shared::memory::device::{Allocation, Device, Event, Stream};
use anyhow::{ensure, Result};
use cuteafd_ffi::{
    Bf16Add, CuteafdDeviceBuffer, NativeLibrary, V41ExpertInputQuantizer, V41PeerCopy, V41RouteReducer,
    V41Tp2ExpertReducer,
};
use std::{ffi::c_void, rc::Rc};
use crate::shared::memory::Tag;

/// One rank's routed experts over every draft stage.
enum Rank<'a> {
    Native(Wave<'a>),
    Exl3(Exl3Tp2<'a>),
}
impl Rank<'_> {
    /// Inputs and stream belong to this rank; the returned partial is FP32, one plane per
    /// route (native) or the token sum (EXL3), valid until this rank's next enqueue.
    unsafe fn enqueue(&mut self, stage: usize, rows: u32, inputs: [CuteafdDeviceBuffer; 3],
        stream: *mut c_void) -> Result<CuteafdDeviceBuffer> {
        match self {
            // SAFETY: the pair's own enqueue contract, checked per rank.
            Self::Native(wave) => unsafe { wave.enqueue(stage, rows, inputs, stream) },
            Self::Exl3(experts) => {
                // SAFETY: as above; a pair has no peer exchange to abort.
                unsafe {
                    experts.enqueue(stage, rows as usize, ExpertInput::Fp8K32(inputs[0].ptr),
                        Routes { ids: inputs[1].ptr, weights: inputs[2].ptr }, stream, &mut || {})?;
                }
                Ok(experts.output_rows(rows as usize))
            }
        }
    }
}

/// How the two ranks' partials become BF16 rows on the owner.
enum Join<'a> {
    Routes(V41RouteReducer<'a>),
    /// Token sums: `summed` holds the rounded routed rows until the shared contribution joins.
    Tokens { reducer: V41Tp2ExpertReducer<'a>, add: Bf16Add<'a>, summed: Allocation<'a> },
}

pub struct Pair<'a> {
    // The caller destroys its graphs and drains the external root stream first, and destroys
    // that stream only after this owner.
    ready: Event<'a>,
    done: Event<'a>,
    ranks: [Rank<'a>; 2],
    wire: Allocation<'a>,
    peer_inputs: [Allocation<'a>; 3],
    peer_output: Allocation<'a>,
    output: Allocation<'a>,
    copy: V41PeerCopy<'a>,
    quantizer: V41ExpertInputQuantizer<'a>,
    join: Join<'a>,
    owner: Device<'a>,
    capacity: u32,
    layout: Layout,
    // Last: a rank that failed to record its completion drains this stream itself.
    peer: Rc<Stream<'a>>,
}
impl Drop for Pair<'_> {
    fn drop(&mut self) {
        // Before any allocation the peer's work references.
        self.peer.drain_or_abort("draft expert peer");
    }
}
impl<'a> Pair<'a> {
    pub fn device_bytes(
        library: &NativeLibrary,
        capacity: u32,
        layout: Layout,
    ) -> Result<[usize; 2]> {
        layout.validate()?;
        Ok(Self::rank_bytes(Wave::device_bytes(library, capacity, layout)?, capacity, layout, false))
    }
    /// [`Self::device_bytes`] of EXL3 halves whose workspace and FP32 token sums take
    /// `experts` bytes on each rank ([`Exl3Tp2Weights`] admitted at `capacity` rows).
    pub fn exl3_device_bytes(experts: usize, capacity: u32, layout: Layout) -> Result<[usize; 2]> {
        layout.validate()?;
        Ok(Self::rank_bytes(experts, capacity, layout, true))
    }
    fn rank_bytes(experts: usize, capacity: u32, layout: Layout, exl3: bool) -> [usize; 2] {
        let rows = capacity as usize;
        let widths = layout.input_bytes();
        let bf16 = layout.geometry.row_bytes() as usize;
        let pad = cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD;
        let mut bytes = [experts; 2];
        bytes[1 - layout.owner] += rows * widths.iter().sum::<usize>() + pad;
        bytes[layout.owner] += rows * (widths[0] + layout.partial_bytes(exl3) + bf16 + if exl3 { bf16 } else { 0 }) + pad;
        bytes
    }
    pub fn new(weights: [Rc<Weights<'a>>; 2], capacity: u32, layout: Layout) -> Result<Self> {
        layout.validate()?;
        let devices = weights.each_ref().map(|w| w.device);
        ensure!(
            devices[0].id != devices[1].id
                && std::ptr::eq(devices[0].library, devices[1].library)
                && weights.iter().all(|w| w.layout == layout),
            "invalid draft TP2 weights/layout"
        );
        Self::bind(devices, capacity, layout, false, || {
            let [left, right] = weights;
            Ok([Rank::Native(Wave::new(left, capacity)?), Rank::Native(Wave::new(right, capacity)?)])
        })
    }
    /// The same fork and join over EXL3 halves holding every draft stage as layers `0..stages`.
    pub fn new_exl3(weights: [&Exl3Tp2Weights<'a>; 2], modules: [Option<Vec<Exl3Modules<'a>>>; 2],
        capacity: u32, layout: Layout) -> Result<Self> {
        layout.validate()?;
        let devices = weights.map(|w| w.device());
        ensure!(devices[0].id != devices[1].id && std::ptr::eq(devices[0].library, devices[1].library)
            && weights.iter().all(|w| w.layers().iter().copied().eq(0..layout.stages)),
            "invalid draft EXL3 TP2 weights/layout");
        Self::bind(devices, capacity, layout, true, || {
            let [left, right] = modules;
            let rank = |index: usize, modules| -> Result<Rank<'a>> {
                let experts = weights[index].with_max_rows(capacity as usize)?.execution_with_modules(modules)?;
                ensure!(experts.shard() == RtxShard::Tp2 { rank: index as u8 } && experts.uses_fp8_input(),
                    "draft EXL3 rank {index} holds another shard or input contract");
                Ok(Rank::Exl3(experts))
            };
            Ok([rank(0, left)?, rank(1, right)?])
        })
    }
    fn bind(devices: [Device<'a>; 2], capacity: u32, layout: Layout, exl3: bool,
        ranks: impl FnOnce() -> Result<[Rank<'a>; 2]>) -> Result<Self> {
        let owner = devices[layout.owner];
        let peer = devices[1 - layout.owner];
        for (rank, device) in devices.iter().enumerate() {
            device.run(|| device.library.cuda_enable_peer(devices[1 - rank].id))?;
        }
        let copy = peer.run(|| owner.library.v41_peer_copy())?;
        let quantizer = owner.run(|| owner.library.v41_expert_input_quantizer())?;
        let rows = capacity as usize;
        let widths = layout.input_bytes();
        let bf16 = rows * layout.geometry.row_bytes() as usize;
        let join = if exl3 {
            Join::Tokens { reducer: owner.library.v41_tp2_expert_reducer()?, add: owner.library.bf16_add()?,
                summed: Allocation::new(owner, bf16, Tag::drafter_workspace("experts/draft-pair"))? }
        } else {
            Join::Routes(owner.library.v41_route_reducer()?)
        };
        let ranks = ranks()?;
        Ok(Self {
            peer: Rc::new(Stream::new(peer)?),
            ready: Event::new(owner)?,
            done: Event::new(peer)?,
            ranks,
            wire: Allocation::aligned_64k(owner, rows * widths[0], Tag::drafter_workspace("experts/draft-pair"))?,
            peer_inputs: [
                Allocation::aligned_64k(peer, rows * widths[0], Tag::transport("experts/draft-pair"))?,
                Allocation::new(peer, rows * widths[1], Tag::transport("experts/draft-pair"))?,
                Allocation::new(peer, rows * widths[2], Tag::transport("experts/draft-pair"))?,
            ],
            peer_output: Allocation::new(owner, rows * layout.partial_bytes(exl3), Tag::transport("experts/draft-pair"))?,
            output: Allocation::new(owner, bf16, Tag::drafter_workspace("experts/draft-pair"))?,
            copy,
            quantizer,
            join,
            owner,
            capacity,
            layout,
        })
    }
    pub fn output(&self) -> CuteafdDeviceBuffer {
        self.output.buffer
    }
    /// Quantize once on the owner, fork the peer, then join its FP32 contributions
    /// before the ordered reduction. No allocations or host waits here.
    ///
    /// # Safety
    /// Caller owns the owner stream and all inputs/shared through completion and
    /// graph lifetime. Prior use of this pair must precede this enqueue. On any
    /// failure, end/abort capture as appropriate and drain both streams before
    /// freeing or reusing any inputs. Graph destruction precedes dropping Pair.
    pub unsafe fn enqueue(
        &mut self,
        stage: usize,
        rows: u32,
        inputs: [CuteafdDeviceBuffer; 3],
        shared: Option<CuteafdDeviceBuffer>,
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            stage < self.layout.stages && rows > 0 && rows <= self.capacity,
            "invalid draft TP2 stage/rows"
        );
        for (buffer, width) in inputs.iter().zip([
            self.layout.geometry.row_bytes() as usize,
            self.layout.geometry.topk as usize * 4,
            self.layout.geometry.topk as usize * 4,
        ]) {
            ensure!(
                buffer.device_id == self.owner.id && buffer.bytes >= rows as usize * width,
                "draft TP2 root input device or size differs"
            );
        }
        if let Some(buffer) = shared {
            ensure!(
                buffer.device_id == self.owner.id
                    && buffer.bytes >= rows as usize * self.layout.geometry.row_bytes() as usize,
                "draft TP2 shared output device or size differs"
            );
        }
        let library = self.owner.library;
        self.owner.run(|| unsafe {
            self.quantizer
                .launch(inputs[0], self.wire.buffer, rows, stream)?;
            library.cuda_event_record(self.ready.raw, stream)
        })?;
        let encoded = [self.wire.buffer, inputs[1], inputs[2]];
        self.peer.device.run(|| unsafe {
            library.cuda_stream_wait_event(self.peer.raw, self.ready.raw)?;
            for ((destination, source), width) in self
                .peer_inputs
                .iter()
                .zip(encoded)
                .zip(self.layout.input_bytes())
            {
                self.copy.launch(
                    destination.buffer,
                    source,
                    rows as usize * width,
                    self.peer.raw,
                )?;
            }
            let output = self.ranks[1 - self.layout.owner].enqueue(
                stage,
                rows,
                self.peer_inputs.each_ref().map(|v| v.buffer),
                self.peer.raw,
            )?;
            // Push completed FP32 partials from their producer; the owner's join
            // covers the peer write as well as its expert kernels.
            self.copy.launch(
                self.peer_output.buffer,
                output,
                rows as usize * self.layout.partial_bytes(matches!(self.join, Join::Tokens { .. })),
                self.peer.raw,
            )?;
            library.cuda_event_record(self.done.raw, self.peer.raw)
        })?;
        self.owner.run(|| unsafe {
            let local = self.ranks[self.layout.owner].enqueue(stage, rows, encoded, stream)?;
            library.cuda_stream_wait_event(stream, self.done.raw)?;
            match &self.join {
                Join::Routes(reducer) => {
                    let mut planes = [std::ptr::null(); 4];
                    planes[self.layout.owner] = local.ptr.cast();
                    planes[1 - self.layout.owner] = self.peer_output.buffer.ptr.cast();
                    reducer.launch(
                        planes,
                        shared.map_or(std::ptr::null(), |v| v.ptr.cast()),
                        self.output.buffer.ptr.cast(),
                        rows,
                        2,
                        self.layout.geometry.topk,
                        stream,
                    )
                }
                Join::Tokens { reducer, add, summed } => {
                    let local = CuteafdDeviceBuffer { bytes: rows as usize * self.layout.token_bytes(), ..local };
                    let (rank0, rank1) = if self.layout.owner == 0 { (local, self.peer_output.buffer) }
                        else { (self.peer_output.buffer, local) };
                    match shared {
                        Some(shared) => {
                            reducer.reduce(rank0, rank1, summed.buffer, rows, true, stream)?;
                            add.launch(summed.buffer, shared, self.output.buffer,
                                rows as usize * self.layout.geometry.hidden as usize, stream)
                        }
                        None => reducer.reduce(rank0, rank1, self.output.buffer, rows, true, stream),
                    }
                }
            }
        })
    }
    /// Keep the peer alive in submission guards, including before a join exists.
    pub fn peer_stream(&self) -> Rc<Stream<'a>> {
        Rc::clone(&self.peer)
    }
    /// Used after ending a failed capture or after root completion on error.
    pub fn drain_peer(&self) -> Result<()> {
        self.peer.drain()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn peer_stream_outlives_a_failed_completion_record() -> Result<()> {
        use crate::shared::experts::rtx::exl3::assert_drains_before_stream_destruction;
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?; // Admits the peer copy; nothing launches here.
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let layout = Layout {
            geometry: cuteafd_core::ExpertGeometry { experts: 128, topk: 3, layers: 3,
                ..cuteafd_core::ExpertGeometry::DEEPSEEK_V41 },
            stages: 3,
            owner: 1,
        };
        // The drafter's chain owns the root stream, which outlives the pair.
        let root = Stream::new(devices[1])?;
        let mut pair = Pair::bind(devices, 1, layout, true, || Ok([
            Rank::Exl3(Exl3Tp2::failed_record_for_test(devices[0], std::ptr::null_mut())?),
            Rank::Exl3(Exl3Tp2::failed_record_for_test(devices[1], root.raw)?),
        ]))?;
        pair.ranks[0] = Rank::Exl3(Exl3Tp2::failed_record_for_test(devices[0], pair.peer.raw)?);
        assert_drains_before_stream_destruction(&fixture, pair)
    }

    #[test]
    fn exl3_halves_cross_one_token_sum_where_native_halves_cross_three_routes() {
        let layout = Layout {
            geometry: cuteafd_core::ExpertGeometry { experts: 128, topk: 3, layers: 3,
                ..cuteafd_core::ExpertGeometry::DEEPSEEK_V41 },
            stages: 3,
            owner: 1,
        };
        for (capacity, owner) in [(16, 1), (80, 1), (256, 0)] {
            let layout = Layout { owner, ..layout };
            let rows = capacity as usize;
            let native = Pair::rank_bytes(1000, capacity, layout, false);
            let exl3 = Pair::exl3_device_bytes(1000, capacity, layout).unwrap();
            let pad = cuteafd_core::aligned_device::DEVICE_ALIGN_64K_PAD;
            // The peer receives the same FP8 rows and routes either way (64 KiB-aligned FP8 wire + peer input).
            assert_eq!([native[1 - owner], exl3[1 - owner]], [1000 + rows * (5280 + 24) + pad; 2]);
            assert_eq!(native[owner], 1000 + rows * (5280 + 61440 + 10240) + pad);
            // Wire rows, the peer's sums, the rounded sums and the finished rows.
            assert_eq!(exl3[owner], 1000 + rows * (5280 + 20480 + 10240 + 10240) + pad);
        }
    }
}
