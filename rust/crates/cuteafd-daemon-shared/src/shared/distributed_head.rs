//! A vocabulary head over two cards, without its shape or weights: the event-ordered handoff used by V4.1
//! ([`Handoff`]), and equal halves over the step's own flag exchange ([`HalfHeads`]).
use super::memory::{device::{Allocation, Device, Event, Stream}, Tag};
use super::peer_split::PeerExchange;
use super::prefix::view;
use super::token_io::{DeviceLogits, EngineGreedy};
use anyhow::{ensure, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, V41PeerCopy};
use cuteafd_loader_io::shared::vocabulary::HalfHeadLayout;
use std::{cell::RefCell, rc::Rc};

pub struct Handoff<'a> {
    lead: Rc<Stream<'a>>,
    peer: Rc<Stream<'a>>,
    ready: RefCell<Event<'a>>,
    finished: RefCell<Event<'a>>,
    acquired: RefCell<Event<'a>>,
    copy: V41PeerCopy<'a>,
}
impl<'a> Handoff<'a> {
    pub fn new(lead: Rc<Stream<'a>>, peer: Rc<Stream<'a>>) -> Result<Self> {
        let (a,b) = (lead.device,peer.device);
        ensure!(a.id != b.id && std::ptr::eq(a.library,b.library), "head handoff requires peer devices");
        for (d, other) in [(a,b), (b,a)] { d.run(|| d.library.cuda_enable_peer(other.id))?; }
        let copy = b.run(|| b.library.v41_peer_copy())?;
        Ok(Self { lead, peer, ready: RefCell::new(Event::new(a)?), finished: RefCell::new(Event::new(b)?),
            acquired: RefCell::new(Event::new(a)?), copy })
    }

    pub fn streams(&self) -> [&Stream<'a>; 2] { [&self.lead, &self.peer] }

    /// Both streams complete the current exchange reads before either reuses its receive slot.
    pub fn barrier(&self) -> Result<()> {
        self.ready.borrow_mut().record(&self.lead)?;
        self.finished.borrow_mut().record(&self.peer)?;
        // SAFETY: both event generations were recorded before either wait. The handoff retains their streams.
        self.lead.device.run(|| unsafe { self.lead.device.library.cuda_stream_wait_event(self.lead.raw, self.finished.borrow().raw) })?;
        self.peer.device.run(|| unsafe { self.peer.device.library.cuda_stream_wait_event(self.peer.raw, self.ready.borrow().raw) })
    }

    /// Queue both projections against the same input, followed by a gather on
    /// the lead stream. Its next event also protects peer scratch from reuse.
    pub fn project(&self, input: Buffer, remote_input: Buffer, local: impl FnOnce() -> Result<()>,
        remote: impl FnOnce() -> Result<()>, gather: impl FnOnce() -> Result<()>) -> Result<()> {
        let (lead,peer) = (&self.lead,&self.peer);
        let lib = lead.device.library;
        self.ready.borrow_mut().record(lead)?;
        peer.device.run(|| {
            // SAFETY: the input is published by the lead stream; all buffers
            // remain owned through the gather and the subsequent release edge.
            unsafe {
                lib.cuda_stream_wait_event(peer.raw, self.ready.borrow().raw)?;
                self.copy.launch(remote_input,input,input.bytes,peer.raw)?;
            }
            remote()
        })?;
        self.finished.borrow_mut().record(peer)?;
        lead.device.run(|| {
            local()?;
            // SAFETY: the peer records completion behind all shard writes.
            unsafe { lib.cuda_stream_wait_event(lead.raw,self.finished.borrow().raw)?; }
            gather()
        })?;
        self.acquired.borrow_mut().record(lead)?;
        peer.device.run(|| {
            // SAFETY: the next peer producer may only reuse scratch once the
            // lead's pitched read completes. The event wait is device-side.
            unsafe { lib.cuda_stream_wait_event(peer.raw,self.acquired.borrow().raw)?; }
            Ok(())
        })
    }

    pub fn copy_columns(&self, dst: Buffer, src: Buffer, rows: usize,
        dst_pitch: usize, src_pitch: usize, width: usize) -> Result<()> {
        ensure!(dst.device_id == self.lead.device.id, "head gather destination must be on lead");
        // SAFETY: caller invokes from the gather closure after the peer event;
        // checked views retain the source and destination through the release.
        unsafe { self.copy.launch_rows(dst,src,width,rows,dst_pitch,src_pitch,self.lead.raw) }?;
        Ok(())
    }
}

/// The exchange slots one [`HalfHeads::run`] uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadSlot {
    /// Card 1's hidden rows for card 0.
    Hidden,
    /// Card 0's winners for card 1.
    Winners,
}

/// One thing a head pass over two cards does, in host order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadStep {
    Push { from: usize, slot: HeadSlot },
    Wait { at: usize, slot: HeadSlot },
    Signal { from: usize, slot: HeadSlot },
    /// Card `card` projects the hidden rows to its half and picks its winners.
    Half { card: usize },
    /// Card 1 joins both cards' winners.
    Join,
}

/// The whole pass. Card 0's push of its winners follows its read of the hidden rows, and the last pair follows
/// card 1's read of the winners, so both receive slots are free again afterwards.
pub const HEAD_STEPS: [HeadStep; 9] = [
    HeadStep::Push { from: 1, slot: HeadSlot::Hidden },
    HeadStep::Wait { at: 0, slot: HeadSlot::Hidden },
    HeadStep::Half { card: 0 },
    HeadStep::Push { from: 0, slot: HeadSlot::Winners },
    HeadStep::Half { card: 1 },
    HeadStep::Wait { at: 1, slot: HeadSlot::Winners },
    HeadStep::Join,
    HeadStep::Signal { from: 1, slot: HeadSlot::Winners },
    HeadStep::Wait { at: 0, slot: HeadSlot::Winners },
];

/// Card 1's stream, the whole-row buffer on it and the joined selection of one pass.
#[derive(Debug, Clone, Copy)]
pub struct HeadOutput {
    /// Room for whole rows, filled only when somebody reads them ([`EngineGreedy::halves`]).
    pub logits: Buffer,
    pub ids: Buffer,
    pub statuses: Buffer,
}

/// Both cards' workspaces ([`HalfHeadLayout`]) of a head split into equal halves. The hidden rows start on
/// card 1, which also selects.
pub struct HalfHeads<'a> {
    owners: [Allocation<'a>; 2],
    layouts: [HalfHeadLayout; 2],
}

impl<'a> HalfHeads<'a> {
    pub fn new(devices: [Device<'a>; 2], rows: usize, vocab: usize, tags: [Tag; 2]) -> Result<Self> {
        let layouts = [HalfHeadLayout::new(rows, vocab, false)?, HalfHeadLayout::new(rows, vocab, true)?];
        // Card 1 copies card 0's half when whole rows are read; its first launch may not happen inside a capture.
        devices[1].run(|| devices[1].library.device_row_copy())?;
        Ok(Self {
            owners: [
                Allocation::new(devices[0], layouts[0].bytes(), tags[0])?,
                Allocation::new(devices[1], layouts[1].bytes(), tags[1])?,
            ],
            layouts,
        })
    }

    fn part(&self, card: usize, range: std::ops::Range<usize>) -> Result<Buffer> {
        view(self.owners[card].buffer, range.start, range.len())
    }

    /// Card `card`'s half of `rows` logits rows.
    pub fn logits(&self, card: usize, rows: usize) -> Result<Buffer> {
        ensure!(rows > 0 && rows <= self.layouts[card].rows, "split head of {rows} rows");
        self.part(card, self.layouts[card].logits(rows))
    }

    /// Where the target's joined tokens and statuses go; a drafter has its own planes for them.
    pub fn joined(&self, rows: usize) -> Result<[Buffer; 2]> {
        let both = self.part(1, self.layouts[1].joined(rows))?;
        Ok([view(both, 0, rows * 4)?, view(both, rows * 4, rows * 4)?])
    }

    /// Picks card `card`'s winners from its half, on the card's current `stream`.
    ///
    /// # Safety
    /// `stream` belongs to `card`, whose device is current, and is ordered after the half's projection.
    pub unsafe fn pick(&self, card: usize, rows: usize, stream: *mut std::ffi::c_void) -> Result<()> {
        let winners = self.part(card, self.layouts[card].winners(rows))?;
        let library = self.owners[card].device.library;
        // SAFETY: disjoint live regions of this card's workspace; ordering is the caller's.
        unsafe {
            library.cuda_logits_argmax_checked_f32_async(self.logits(card, rows)?, view(winners, 0, rows * 4)?,
                view(winners, rows * 4, rows * 4)?, rows, self.layouts[card].half, stream)
        }
    }

    /// One pass over [`HEAD_STEPS`]: `project(card, hidden)` writes the card's half ([`Self::logits`]) and picks
    /// its winners ([`Self::pick`]). `warming` records graphs only: nothing crosses and nothing is joined.
    ///
    /// # Safety
    /// `streams` are the exchange's; `hidden` and `out` are live on card 1, and `out` stays untouched until the
    /// rows are consumed. `slots` (hidden, winners) are free on both cards.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn run(&self, peer: &PeerExchange<'_>, slots: [usize; 2], stream: *mut std::ffi::c_void, rows: usize,
        hidden: Buffer, out: HeadOutput, warming: bool,
        mut project: impl FnMut(usize, Buffer) -> Result<()>) -> Result<DeviceLogits> {
        let winners = |card: usize| self.part(card, self.layouts[card].winners(rows));
        let received = |card: usize, slot: HeadSlot, bytes: usize| view(peer.recv_buffer(card, slots[slot as usize])?, 0, bytes);
        for step in HEAD_STEPS {
            match step {
                HeadStep::Half { card } => {
                    project(card, if card == 0 { received(0, HeadSlot::Hidden, hidden.bytes)? } else { hidden })?;
                }
                _ if warming => {}
                HeadStep::Push { from, slot } => {
                    let sent = if slot == HeadSlot::Hidden { hidden } else { winners(from)? };
                    peer.push(from, slots[slot as usize], sent.ptr, sent.bytes)?;
                }
                HeadStep::Wait { at, slot } => peer.wait(at, slots[slot as usize])?,
                HeadStep::Signal { from, slot } => peer.signal(from, slots[slot as usize])?,
                HeadStep::Join => {
                    let theirs = received(1, HeadSlot::Winners, rows * 8)?;
                    let ours = winners(1)?;
                    let split = |both: Buffer| -> Result<_> {
                        Ok((both.ptr.cast_const(), view(both, rows * 4, rows * 4)?.ptr.cast_const()))
                    };
                    ensure!(out.ids.bytes >= rows * 4 && out.statuses.bytes >= rows * 4, "joined selection of {rows} rows");
                    let device = self.owners[1].device;
                    device.run(|| {
                        // SAFETY: the wait above ordered card 0's winners on `stream`, which also wrote card 1's.
                        unsafe {
                            device.library.cuda_greedy_join_f32_async([split(theirs)?, split(ours)?], rows,
                                self.layouts[1].half, out.ids.ptr, out.statuses.ptr, stream)
                        }
                    })?;
                }
            }
        }
        let vocab = self.layouts[1].half * 2;
        ensure!(out.logits.bytes >= rows * vocab * 4, "no room for {rows} whole logits rows");
        Ok(DeviceLogits {
            ptr: out.logits.ptr,
            rows,
            vocab,
            stride: vocab,
            stream,
            greedy: Some(EngineGreedy {
                ids: out.ids.ptr,
                statuses: out.statuses.ptr,
                halves: Some([self.logits(0, rows)?, self.logits(1, rows)?]),
            }),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::{peer_split::RankDevice,
        token_io::{RowSelect, SelectBatch, SelectPlacement, TokenSelector}};
    use cuteafd_core::TargetSamplingParams;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;

    const VOCAB: usize = 32;

    fn bytes(rows: &[f32]) -> Vec<u8> {
        rows.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    /// Whole logits rows that a split could get wrong: ties inside and across the halves, signed zeros, the best
    /// token at either end, and non-finite values in either half.
    fn cases() -> Vec<Vec<f32>> {
        let row = |values: &[(usize, f32)]| {
            let mut row = (0..VOCAB).map(|i| -10.0 - i as f32).collect::<Vec<_>>();
            for &(i, v) in values { row[i] = v; }
            row
        };
        vec![
            row(&[(3, 2.0), (20, 2.0)]),
            row(&[(20, 2.0), (25, 2.0)]),
            row(&[(15, 1.0), (16, 1.0)]),
            row(&[(9, -0.0), (17, 0.0)]),
            row(&[(9, 0.0), (17, -0.0)]),
            row(&[(0, 5.0)]),
            row(&[(VOCAB - 1, 5.0)]),
            row(&[(2, 1.0), (30, 1.5)]),
            row(&[(2, f32::NAN), (30, 1.5)]),
            row(&[(2, 1.0), (30, f32::NAN)]),
            row(&[(2, f32::INFINITY), (30, 1.5)]),
            row(&[(2, 1.0), (30, f32::NEG_INFINITY)]),
        ]
    }

    /// The hidden rows are the logits rows themselves, and a "projection" copies its card's columns, queued like
    /// every other operation. A pass that lets a card read too early, or reuses a slot too soon, shows up as
    /// values of another pass.
    #[test]
    fn a_split_pass_selects_and_reads_back_exactly_the_whole_rows() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for id in 0..2 { fixture.configure_memory(&library, id, 1 << 30)?; }
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.split_head_model(&library)?;
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
        let ranks = [0, 1].map(|r| RankDevice { device: r as i32, stream: streams[r].raw });
        let (capacity, row_bytes) = (cases().len(), VOCAB * 4);
        let peer = PeerExchange::new_abortable(&library, ranks, 2, capacity * row_bytes, capacity * row_bytes)?;
        let tag = || Tag::workspace("test/split-head");
        let heads = HalfHeads::new(devices, capacity, VOCAB, [tag(), tag()])?;
        let hidden = Allocation::new(devices[1], capacity * row_bytes, tag())?;
        let logits = Allocation::new(devices[1], capacity * row_bytes, tag())?;
        let copy = devices[0].run(|| library.device_row_copy())?;
        let mut selector = devices[1].run(|| TokenSelector::new(&library, SelectPlacement::Device, VOCAB, capacity))?;

        // One row, an odd count, then all: neighbouring passes hold different values in the same buffers.
        for picked in [vec![7], vec![0, 3, 1], (0..capacity).collect::<Vec<_>>(), vec![4]] {
            let rows = picked.iter().map(|&i| cases()[i].clone()).collect::<Vec<_>>();
            let whole = bytes(&rows.concat());
            let n = rows.len();
            devices[1].run(|| {
                library.copy_h2d(view(hidden.buffer, 0, whole.len())?, &whole)?;
                library.copy_h2d(view(logits.buffer, 0, whole.len())?, &vec![0xee; whole.len()])
            })?;
            let joined = heads.joined(n)?;
            // SAFETY: fixture host memory; every buffer outlives the drained streams.
            let out = unsafe {
                heads.run(&peer, [0, 1], streams[1].raw, n, view(hidden.buffer, 0, whole.len())?,
                    HeadOutput { logits: logits.buffer, ids: joined[0], statuses: joined[1] }, false, |card, input| {
                    devices[card].run(|| {
                        let columns = view(input, card * row_bytes / 2, input.bytes - card * row_bytes / 2)?;
                        copy.launch_rows(heads.logits(card, n)?, columns, row_bytes / 2, n, row_bytes / 2, row_bytes,
                            streams[card].raw)?;
                        heads.pick(card, n, streams[card].raw)
                    })
                })?
            };
            for stream in &streams { stream.drain()?; }

            let batch = |logprob: bool| SelectBatch { rows: (0..n).map(|i| RowSelect {
                sampling: TargetSamplingParams::greedy(), position: i as u64, mask: None, logprob }).collect() };
            let selected = devices[1].run(|| selector.select(&out, &batch(false)))?;
            for (i, (row, got)) in rows.iter().zip(&selected).enumerate() {
                match TargetSamplingParams::greedy().select_token(row, None, i as u64) {
                    Ok(token) => assert_eq!(got.as_ref().unwrap().token as usize, token as usize, "case {}", picked[i]),
                    Err(error) => assert_eq!(got.as_ref().unwrap_err().to_string(), error.to_string()),
                }
            }
            // Rows somebody reads are the whole head's bytes, and only those are brought together.
            let last = devices[1].run(|| out.row_host(&library, n - 1))?;
            assert_eq!(bytes(&last), bytes(&rows[n - 1]));
            let untouched = |at: usize| {
                let mut row = vec![0; row_bytes];
                devices[1].run(|| library.copy_d2h_quiescent(&mut row, view(logits.buffer, at * row_bytes, row_bytes)?))
                    .map(|()| row)
            };
            if n == 3 { assert_eq!(untouched(1)?, vec![0xee; row_bytes]); }
            assert_eq!(bytes(&out.last_row(&library)?.to_host(&library)?), bytes(&rows[n - 1]));
            assert_eq!(bytes(&out.to_host(&library)?), whole);
            let plain = out.without_greedy(&library)?;
            assert!(plain.greedy.is_none());
            assert_eq!(bytes(&plain.to_host(&library)?), whole);
        }
        peer.publish_abort()?;
        peer.drain_compute()?;
        peer.finish_terminal(true);
        Ok(())
    }

    /// Two passes with an embedding exchange between them, as a draft step has, all queued before anything runs.
    /// Whichever card runs ahead, each pass joins its own winners: both slots stay untouched until they are read.
    #[test]
    fn queued_passes_keep_their_slots_when_one_card_runs_ahead() -> Result<()> {
        for ahead in 0..2 {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            for id in 0..2 { fixture.configure_memory(&library, id, 1 << 30)?; }
            fixture.configure_device_flags(&library, 0)?;
            fixture.peer_ordering_model(&library)?;
            fixture.split_head_model(&library)?;
            let devices = [0, 1].map(|id| Device { library: &library, id });
            let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
            fixture.peer_runs_ahead(&library, streams[ahead].raw)?;
            let ranks = [0, 1].map(|r| RankDevice { device: r as i32, stream: streams[r].raw });
            const ROWS: usize = 4;
            let row_bytes = VOCAB * 4;
            let peer = PeerExchange::new_abortable(&library, ranks, 2, ROWS * row_bytes, ROWS * row_bytes)?;
            let tag = || Tag::workspace("test/split-head");
            let heads = HalfHeads::new(devices, ROWS, VOCAB, [tag(), tag()])?;
            let logits = Allocation::new(devices[1], ROWS * row_bytes, tag())?;
            let embedded = Allocation::new(devices[0], ROWS * row_bytes, tag())?;
            devices[0].run(|| library.copy_h2d(embedded.buffer, &vec![0x7f; ROWS * row_bytes]))?;
            let copy = devices[0].run(|| library.device_row_copy())?;
            let passes = [[0, 1, 5, 7], [6, 2, 7, 3]].map(|picked| picked.map(|i| cases()[i].clone()));
            let hidden = passes.iter().map(|rows| {
                let owner = Allocation::new(devices[1], ROWS * row_bytes, tag())?;
                devices[1].run(|| library.copy_h2d(owner.buffer, &bytes(&rows.concat())))?;
                Ok(owner)
            }).collect::<Result<Vec<_>>>()?;
            let selected = [Allocation::new(devices[1], ROWS * 8, tag())?, Allocation::new(devices[1], ROWS * 8, tag())?];
            for (pass, (hidden, selected)) in hidden.iter().zip(&selected).enumerate() {
                if pass > 0 {
                    peer.push(0, 1, embedded.buffer.ptr, ROWS * row_bytes)?;
                    peer.wait(1, 1)?;
                    peer.signal(1, 1)?;
                    peer.wait(0, 1)?;
                }
                let out = HeadOutput { logits: logits.buffer, ids: view(selected.buffer, 0, ROWS * 4)?,
                    statuses: view(selected.buffer, ROWS * 4, ROWS * 4)? };
                // SAFETY: fixture host memory; every buffer outlives the drained streams.
                unsafe {
                    heads.run(&peer, [0, 1], streams[1].raw, ROWS, hidden.buffer, out, false, |card, input| {
                        devices[card].run(|| {
                            let columns = view(input, card * row_bytes / 2, input.bytes - card * row_bytes / 2)?;
                            copy.launch_rows(heads.logits(card, ROWS)?, columns, row_bytes / 2, ROWS, row_bytes / 2,
                                row_bytes, streams[card].raw)?;
                            heads.pick(card, ROWS, streams[card].raw)
                        })
                    })?;
                }
            }
            for stream in &streams { stream.drain()?; }
            for (rows, selected) in passes.iter().zip(&selected) {
                let mut host = vec![0u8; ROWS * 8];
                devices[1].run(|| library.copy_d2h_quiescent(&mut host, selected.buffer))?;
                let got = host.chunks_exact(4).map(|v| u32::from_le_bytes(v.try_into().unwrap())).collect::<Vec<_>>();
                let want = rows.iter().map(|row| TargetSamplingParams::greedy().select_token(row, None, 0).unwrap() as u32)
                    .chain([0; ROWS]).collect::<Vec<_>>();
                assert_eq!(got, want, "card {ahead} ahead");
            }
            peer.publish_abort()?;
            peer.drain_compute()?;
            peer.finish_terminal(true);
        }
        Ok(())
    }

    #[test]
    fn warming_records_both_halves_and_sends_nothing() -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for id in 0..2 { fixture.configure_memory(&library, id, 1 << 30)?; }
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.split_head_model(&library)?;
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];
        let ranks = [0, 1].map(|r| RankDevice { device: r as i32, stream: streams[r].raw });
        let peer = PeerExchange::new_abortable(&library, ranks, 2, 256, 256)?;
        let tag = || Tag::workspace("test/split-head");
        let heads = HalfHeads::new(devices, 1, VOCAB, [tag(), tag()])?;
        let hidden = Allocation::new(devices[1], 128, tag())?;
        let logits = Allocation::new(devices[1], VOCAB * 4, tag())?;
        let joined = heads.joined(1)?;
        let mut seen = Vec::new();
        // SAFETY: fixture host memory; nothing is launched while warming.
        unsafe {
            heads.run(&peer, [0, 1], streams[1].raw, 1, hidden.buffer,
                HeadOutput { logits: logits.buffer, ids: joined[0], statuses: joined[1] }, true, |card, input| {
                seen.push((card, input.ptr as usize));
                Ok(())
            })?;
        }
        assert_eq!(seen, [(0, peer.recv_buffer(0, 0)?.ptr as usize), (1, hidden.buffer.ptr as usize)]);
        assert!(fixture.peer_operations(&library)?.is_empty());
        peer.publish_abort()?;
        peer.drain_compute()?;
        peer.finish_terminal(true);
        Ok(())
    }
}
