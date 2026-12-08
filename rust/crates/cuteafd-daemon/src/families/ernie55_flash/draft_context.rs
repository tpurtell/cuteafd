//! Target taps, staged draft KV and committed rings on a serialized rank stream.
use super::draft::DraftWeights;
use crate::shared::memory::{HostAllocation, Tag, device::{Device, Stream}, weight_arena::{DeviceArena, workspace_arena}};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::{ArenaTag, arena_class};
use cuteafd_core::DsparkRingKvLayout;
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, DsparkRingView, V41DsparkCache, V41KvWrite};
use cuteafd_loader::serving_capacity::WeightArenaLayout;
use std::{ops::Range, rc::Rc};

const STAGES: usize = DsparkRingKvLayout::STAGES;
/// Rows each physical ring keeps per slot (the drafter's SWA window).
const WINDOW: usize = DsparkRingKvLayout::ROWS;

#[derive(Clone, Copy)]
pub(super) struct Append {
    pub slot: usize,
    pub start: u64,
    pub first: usize,
    pub rows: usize,
}

struct Writes {
    descriptors: Vec<V41KvWrite>,
    next: Vec<Option<u64>>,
}
impl Writes {
    /// A span continues its slot's frontier, or (cold) starts at zero or
    /// covers at least one full window; the writer keeps each span's last 128.
    fn plan(frontiers: &[Option<u64>], capacity: usize, source_rows: usize, appends: &[Append]) -> Result<Self> {
        let slots = frontiers.len();
        V41DsparkCache::descriptor_bytes(slots)?;
        ensure!((1..=capacity.min(4096)).contains(&source_rows) && appends.len() <= slots, "ERNIE tap write extent");
        let mut next = frontiers.to_vec();
        let mut descriptors = vec![V41KvWrite::default(); slots];
        let mut seen = 0u64;
        let mut source_end = 0;
        for a in appends {
            ensure!(a.slot < slots && a.rows > 0 && a.first >= source_end
                && a.first.checked_add(a.rows).is_some_and(|end| end <= source_rows), "ERNIE tap write interval");
            let bit = 1u64 << a.slot;
            ensure!(seen & bit == 0, "ERNIE duplicate draft slot");
            seen |= bit;
            ensure!(match next[a.slot] { Some(end) => a.start == end, None => a.start == 0 || a.rows >= WINDOW },
                "ERNIE draft cache gap at slot {}", a.slot);
            next[a.slot] = Some(a.start.checked_add(a.rows as u64).context("ERNIE draft frontier overflow")?);
            descriptors[a.slot] = V41KvWrite { position: a.start, source_row: a.first as u32, token_count: a.rows as u32,
                slot: a.slot as u32, reserved: 0 };
            source_end = a.first + a.rows;
        }
        Ok(Self { descriptors, next })
    }
    fn encode(&self, out: &mut [u8]) -> Result<()> {
        ensure!(out.len() == V41DsparkCache::descriptor_bytes(self.descriptors.len())?, "ERNIE write descriptor bank extent");
        for (w, dst) in self.descriptors.iter().zip(out.chunks_exact_mut(24)) {
            dst[..8].copy_from_slice(&w.position.to_ne_bytes());
            for (field, bytes) in [w.source_row, w.token_count, w.slot, w.reserved].into_iter().zip(dst[8..].chunks_exact_mut(4)) {
                bytes.copy_from_slice(&field.to_ne_bytes());
            }
        }
        Ok(())
    }
}

pub(super) struct DraftContext<'a> {
    device: Device<'a>,
    stream: Rc<Stream<'a>>,
    scratch: DeviceArena<'a, arena_class::ReadWrite>,
    rings: DeviceArena<'a, arena_class::FixedPool>,
    /// Admitted tap rows: one whole target intake unit per tap slot.
    capacity: usize,
    write_host: HostAllocation<'a>,
    writer: V41DsparkCache<'a>,
    ring_layout: DsparkRingKvLayout,
    frontiers: Vec<Option<u64>>,
    poisoned: bool,
    flights: Flights,
    /// Ring writes queued by an ordered commit whose completion has not been observed.
    unsettled: bool,
    /// Fences the pinned descriptor image: an ordered commit's upload is
    /// awaited by event before the image is rewritten, never by a stream drain.
    upload_fence: super::UploadFence<'a>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Flight {
    #[default] Idle,
    Capturing { rows: usize, positions: usize, next: [usize; STAGES] },
    Projected(usize),
}

/// One flight per admitted prefill wave. A unit's taps and positions stay in
/// its own slot from capture until its commit; nothing in flight is shared.
/// The projection and KV staging is single and belongs to the one slot being
/// committed, so at most one flight is projected at a time.
#[derive(Debug)]
struct Flights(Vec<Flight>);
impl Flights {
    fn new(slots: usize) -> Self { Self(vec![Flight::Idle; slots]) }
    fn idle(&self) -> bool { self.0.iter().all(|flight| *flight == Flight::Idle) }
    fn reset(&mut self) { self.0.fill(Flight::Idle); }
    fn get(&mut self, slot: usize) -> Result<&mut Flight> {
        self.0.get_mut(slot).context("ERNIE tap slot exceeds the admitted prefill waves")
    }
    fn begin(&mut self, slot: usize, rows: usize, capacity: usize) -> Result<()> {
        let flight = self.get(slot)?;
        ensure!(*flight == Flight::Idle && (1..=capacity).contains(&rows), "ERNIE tap capacity or staging ownership");
        *flight = Flight::Capturing { rows, positions: 0, next: [0; STAGES] };
        Ok(())
    }
    /// The slot rows receiving the next contiguous positions.
    fn positions(&mut self, slot: usize, first: usize, rows: usize) -> Result<Range<usize>> {
        let Flight::Capturing { rows: total, positions, .. } = self.get(slot)? else { anyhow::bail!("ERNIE no open tap capture"); };
        let end = first.checked_add(rows).context("ERNIE target tap extent")?;
        ensure!(rows > 0 && first == *positions && end <= *total, "ERNIE target tap position order");
        *positions = end;
        Ok(first..end)
    }
    /// The slot rows receiving tap `index`: after their positions and the earlier taps.
    fn tap(&mut self, slot: usize, index: usize, first: usize, rows: usize) -> Result<Range<usize>> {
        let Flight::Capturing { rows: total, positions, next } = self.get(slot)? else { anyhow::bail!("ERNIE no open tap capture"); };
        let end = first.checked_add(rows).context("ERNIE target tap extent")?;
        ensure!(rows > 0 && index < STAGES && first == next[index] && end <= *total && *positions >= end
            && (index == 0 || next[index - 1] >= end), "ERNIE target tap wave order");
        next[index] = end;
        Ok(first..end)
    }
    /// Complete rows of `slot`, with the shared projection staging free.
    fn captured(&mut self, slot: usize) -> Result<usize> {
        ensure!(!self.0.iter().any(|flight| matches!(flight, Flight::Projected(_))),
            "ERNIE draft projection staging belongs to an uncommitted unit");
        let Flight::Capturing { rows, positions, next } = *self.get(slot)? else { anyhow::bail!("ERNIE no open target taps"); };
        ensure!(positions == rows && next == [rows; STAGES], "ERNIE incomplete target taps");
        Ok(rows)
    }
    fn project(&mut self, slot: usize) -> Result<()> {
        let rows = self.captured(slot)?;
        *self.get(slot)? = Flight::Projected(rows);
        Ok(())
    }
    fn staged(&mut self, slot: usize) -> Result<usize> {
        let Flight::Projected(rows) = *self.get(slot)? else { anyhow::bail!("ERNIE draft KV has not been projected"); };
        Ok(rows)
    }
    fn publish(&mut self, slot: usize) -> Result<()> {
        self.staged(slot)?;
        *self.get(slot)? = Flight::Idle;
        Ok(())
    }
}
pub(super) struct Commit<'p, 'a> { ctx: &'p mut DraftContext<'a>, slot: usize, rows: usize, writes: Writes }

fn subview(buffer: Buffer, range: Range<usize>) -> Result<Buffer> {
    ensure!(range.start < range.end && range.end <= buffer.bytes, "ERNIE tap row view");
    Ok(Buffer { ptr: buffer.ptr.wrapping_byte_add(range.start), bytes: range.len(), ..buffer })
}

fn cursor_image(end: u64) -> [u8; DsparkRingKvLayout::CURSOR_BYTES] {
    let mut image = [0; DsparkRingKvLayout::CURSOR_BYTES];
    image[..8].copy_from_slice(&end.to_le_bytes());
    image[8..12].copy_from_slice(&(end.min(WINDOW as u64) as u32).to_le_bytes());
    image[12..].copy_from_slice(&((end % WINDOW as u64) as u32).to_le_bytes());
    image
}

impl<'a> DraftContext<'a> {
    pub fn new(stream: Rc<Stream<'a>>, rank: usize, context: &WeightArenaLayout, ring_plan: &WeightArenaLayout, ring_layout: DsparkRingKvLayout, descriptors: usize, state_slots: usize) -> Result<Self> {
        use cuteafd_loader::families::ernie55_flash::fit::{draft_context_arena, draft_ring_arena};
        let device = stream.device;
        let capacity = context.view("positions.0").context("ERNIE tap positions plane")?.bytes() / 4;
        let slots = (0..).take_while(|slot| context.view(&format!("positions.{slot}")).is_some()).count();
        ensure!(*ring_plan == draft_ring_arena(rank, state_slots, ring_layout)? && *context == draft_context_arena(rank, capacity, slots, state_slots)?,
            "ERNIE tap/ring admission differs from its physical plan");
        let writer = device.library.ernie_dspark_cache(ring_layout)?;
        ensure!(descriptors == V41DsparkCache::descriptor_bytes(state_slots)?, "ERNIE pinned descriptor size");
        let upload_fence = super::UploadFence::new(device)?;
        device.run(|| {
            let scratch = workspace_arena(device.library, context.clone(), ArenaTag::drafter_workspace("ernie55_flash/dspark-taps"))?;
            let rings = DeviceArena::new(device, ring_plan.clone(), ArenaTag::drafter_kv("ernie55_flash/dspark-rings"))?;
            let write_host = HostAllocation::new(device.library, descriptors, Tag::staging("ernie55_flash/dspark-write-descriptors"))?;
            let mut out = Self { device, stream, scratch, rings, capacity, write_host, writer, ring_layout, frontiers: vec![None; state_slots], poisoned: false,
                flights: Flights::new(slots), unsettled: false, upload_fence };
            for stage in 0..STAGES {
                let ring = out.ring(stage)?;
                // SAFETY: cold and restored physical images include every byte, even invalid ring rows.
                unsafe { device.library.zero_pitched_async(ring, ring.bytes, ring.bytes, 1, out.stream.raw)?; }
            }
            out.stream.drain()?;
            out.upload_fence.clear();
            Ok(out)
        })
    }
    pub fn state_slots(&self) -> usize { self.frontiers.len() }
    pub fn stream(&self) -> *mut std::ffi::c_void { self.stream.raw }
    pub fn ring(&self, stage: usize) -> Result<Buffer> {
        ensure!(!self.poisoned && stage < STAGES, "ERNIE draft ring unavailable");
        Ok(self.rings.view(&format!("ring.{stage}"), self.ring_layout.stage_bytes(self.state_slots()).context("ERNIE ring extent")?)?.buffer)
    }
    pub fn ring_layout(&self) -> DsparkRingKvLayout { self.ring_layout }
    pub fn ring_view(&self, stage: usize) -> Result<DsparkRingView> {
        Ok(DsparkRingView { buffer: self.ring(stage)?, layout: self.ring_layout, slots: self.state_slots() })
    }
    fn plane(&self, name: &str) -> Result<Buffer> {
        Ok(self.scratch.view(name, self.scratch.layout().view(name).context("ERNIE tap operand")?.bytes())?.buffer)
    }
    pub fn frontier(&self, slot: usize) -> Result<Option<u64>> {
        ensure!(!self.poisoned && slot < self.state_slots(), "ERNIE draft slot unavailable");
        Ok(self.frontiers[slot])
    }
    pub fn device_id(&self) -> i32 { self.device.id }

    pub fn reset_slot(&mut self, slot: usize) -> Result<()> {
        self.frontier(slot)?;
        let stream = self.stream.raw;
        let device = self.device;
        let result = device.run(|| {
            for stage in 0..STAGES {
                let ring = self.slot_image(stage, slot)?;
                // SAFETY: exclusive retirement/reset on the retained context stream.
                unsafe { device.library.cuda_zero_bytes_async(ring, ring.bytes, stream)?; }
            }
            self.stream.drain()
        });
        self.finish_copy(result)?;
        self.frontiers[slot] = None;
        Ok(())
    }

    fn slot_image(&self, stage: usize, slot: usize) -> Result<Buffer> {
        let range = self.ring_layout.slot_span(slot, self.state_slots()).context("ERNIE physical ring slot")?;
        subview(self.ring(stage)?, range)
    }

    /// The outcome of a drain of this context's stream: either way no
    /// descriptor upload is still in flight.
    fn finish_copy(&mut self, result: Result<()>) -> Result<()> {
        if result.is_err() {
            self.poisoned = true;
            self.stream.drain_or_abort("ERNIE draft prefix transfer");
        }
        self.upload_fence.clear();
        result
    }

    /// The host mark includes a physical image of all three rings, including
    /// invalid rows, and an explicit end/valid-length/cursor record. Prefix
    /// readers and writers share this same stream; returns after its drain.
    pub fn transfer_mark(&mut self, slot: usize, end: u64, mark: Buffer, capture: bool) -> Result<()> {
        ensure!(self.flights.idle(), "ERNIE draft prefix during staged writes");
        // The transfer reuses the pinned descriptor image and reads the rings.
        self.settle()?;
        if let Err(error) = self.upload_fence.wait_before_reuse() {
            self.poisoned = true;
            self.stream.drain_or_abort("ERNIE draft staging upload fence");
            self.upload_fence.clear();
            return Err(error);
        }
        let current = self.frontier(slot)?;
        let header = cursor_image(end);
        let ring_bytes = self.ring_layout.slot_bytes();
        let header_start = self.ring_layout.rank_ring_bytes(STAGES, 1).context("ERNIE draft mark extent")?;
        ensure!(mark.device_id == self.device.id && Some(mark.bytes) == self.ring_layout.mark_bytes(STAGES)
            && if capture { current == Some(end) } else { current.is_none() }, "ERNIE draft prefix frontier or storage");
        let meta = subview(mark, header_start..mark.bytes)?;
        let device = self.device;
        let stream = self.stream.raw;
        if !capture {
            // A failed transport still poisons and drains. A stale cursor is a
            // read-only validation failure before any live ring is modified.
            let header_read = device.run(|| unsafe {
                device.library.copy_d2h_async(&mut self.write_host.bytes_mut()[..header.len()], meta, stream)?;
                self.stream.drain()
            });
            self.finish_copy(header_read)?;
            ensure!(self.write_host.bytes()[..header.len()] == header, "ERNIE draft prefix cursor mismatch");
        }
        let result = device.run(|| unsafe {
            for stage in 0..STAGES {
                let saved = subview(mark, stage * ring_bytes..(stage + 1) * ring_bytes)?;
                let live = self.slot_image(stage, slot)?;
                let (out, input) = if capture { (saved, live) } else { (live, saved) };
                device.library.copy_d2d_async(out, input, ring_bytes, stream)?;
            }
            if capture {
                self.write_host.bytes_mut()[..header.len()].copy_from_slice(&header);
                device.library.copy_h2d_async(meta, &self.write_host.bytes()[..header.len()], stream)?;
            }
            self.stream.drain()
        });
        self.finish_copy(result)?;
        if !capture { self.frontiers[slot] = Some(end); }
        Ok(())
    }

    /// Admitted tap slots: the prefill waves that may be in flight.
    pub fn slots(&self) -> usize { self.flights.0.len() }

    pub fn begin(&mut self, slot: usize, rows: usize) -> Result<()> {
        ensure!(!self.poisoned, "ERNIE draft staging poisoned");
        self.flights.begin(slot, rows, self.capacity)
    }

    pub fn cancel_staging(&mut self) -> Result<()> {
        ensure!(!self.poisoned, "ERNIE draft staging poisoned");
        let result = self.stream.drain();
        self.finish_copy(result)?;
        self.unsettled = false;
        self.flights.reset();
        Ok(())
    }

    /// Observe the completion of ring writes queued by ordered commits. A
    /// failure poisons the rank: its host frontiers already name those writes.
    pub fn settle(&mut self) -> Result<()> {
        ensure!(!self.poisoned, "ERNIE draft staging poisoned");
        if !self.unsettled { return Ok(()); }
        let drained = self.stream.drain();
        self.settled(drained)
    }

    /// Record a drain of this context's stream that its owner already
    /// observed, instead of draining it again: every ordered commit queued
    /// before that drain completed with it, or failed with it and poisons.
    pub fn settled(&mut self, drained: Result<()>) -> Result<()> {
        ensure!(!self.poisoned, "ERNIE draft staging poisoned");
        self.finish_copy(drained)?;
        self.unsettled = false;
        Ok(())
    }

    /// # Safety
    /// The position vector of this physical wave is retained on the context
    /// stream, ordered before any later rewrite, until the read finishes.
    pub unsafe fn capture_positions(&mut self, slot: usize, positions: Buffer, first: usize, rows: usize) -> Result<()> {
        ensure!(!self.poisoned && positions.device_id == self.device.id && positions.bytes >= rows.saturating_mul(4),
            "ERNIE target tap position device or extent");
        let saved = self.plane(&format!("positions.{slot}"))?;
        let range = self.flights.positions(slot, first, rows)?;
        let saved = subview(saved, range.start * 4..range.end * 4)?;
        // SAFETY: disjoint slot-owned destination and the caller's retained source on this stream.
        self.device.run(|| unsafe { self.device.library.copy_d2d_async(saved, positions, rows * 4, self.stream.raw) })
    }

    /// # Safety
    /// A complete target residual for this physical wave is retained on the
    /// context stream until the read finishes. Its positions were captured.
    pub unsafe fn capture(&mut self, slot: usize, layer: usize, residual: Buffer, first: usize, rows: usize) -> Result<()> {
        ensure!(!self.poisoned && (40..=42).contains(&layer) && rows > 0, "ERNIE target tap layer");
        let index = layer - 40;
        let source = subview(residual, 0..rows * 4 * 4096 * 2)?;
        ensure!(source.device_id == self.device.id, "ERNIE target tap device");
        let taps = self.plane(&format!("taps.{slot}"))?;
        let range = self.flights.tap(slot, index, first, rows)?;
        let dst = subview(taps, range.start * 3 * 4096 * 2..range.end * 3 * 4096 * 2)?;
        self.device.run(|| unsafe {
            self.device.library.glm_dflash_tap_mean(source.ptr, dst.ptr, rows, 4096, 4, 3 * 4096, index * 4096, self.stream.raw)
        })
    }

    /// # Safety
    /// All target tap sources of `slot` and the borrowed plain 8M MLA phase
    /// table are ordered on the context stream.
    pub unsafe fn project(&mut self, slot: usize, weights: &DraftWeights<'a>, plain_phase: Buffer) -> Result<()> {
        ensure!(!self.poisoned && plain_phase.bytes.is_multiple_of(256), "ERNIE draft staging poisoned or phase extent");
        let rows = self.flights.captured(slot)?;
        let ctx = self;
        let phase_rows = plain_phase.bytes / 256;
        let positions = ctx.plane(&format!("positions.{slot}"))?;
        let taps = ctx.plane(&format!("taps.{slot}"))?;
        let w = &weights.projections;
        let scratch = weights.projection_scratch.as_ref();
        ctx.device.run(|| unsafe {
            let raw = ctx.plane("projection")?;
            let main = ctx.plane("main_x")?;
            w.project("model.mtp.feature_projection", rows, super::StepPhase::Prefill, taps, raw, scratch, &ctx.stream)?;
            ctx.device.library.cuda_ds4_rmsnorm_bf16_rne_async(raw, w.tensor("model.mtp.feature_norm.weight")?,
                main, rows as i32, 4096, 1e-6, ctx.stream.raw)?;
            let projection = ctx.plane("kv_projection")?;
            for stage in 0..STAGES {
                let attn = format!("model.mtp.{stage}.self_attn");
                w.project(&format!("{attn}.linear_kv_proj"), rows, super::StepPhase::Prefill, main, projection, scratch, &ctx.stream)?;
                weights.attention.kv(projection, w.tensor(&format!("{attn}.kv_layernorm.weight"))?, positions,
                    plain_phase, ctx.plane(&format!("kv.{stage}"))?, rows, phase_rows, ctx.stream.raw)?;
            }
            Ok(())
        })?;
        ctx.flights.project(slot)
    }

    pub fn prepare(&mut self, slot: usize, appends: &[Append]) -> Result<Commit<'_, 'a>> {
        ensure!(!self.poisoned, "ERNIE draft KV staging poisoned");
        let rows = self.flights.staged(slot)?;
        let writes = Writes::plan(&self.frontiers, self.capacity, rows, appends)?;
        let descriptors = self.plane("write_descriptors")?;
        for stage in 0..STAGES {
            self.writer.validate_ernie(self.plane(&format!("kv.{stage}"))?, descriptors,
                self.ring_view(stage)?, rows)?;
        }
        Ok(Commit { ctx: self, slot, rows, writes })
    }
}

impl Commit<'_, '_> {
    /// Queues all three stage cursors on the context stream without draining
    /// and publishes the frontiers: every ring reader, the next projection
    /// and the prefix transfer run on this same stream, after the writes, so
    /// commits made in unit order are applied in unit order. The host staging
    /// descriptor buffer is event-fenced against reuse; an error poisons and
    /// drains the rank. A prefill owner settles before its submission's
    /// frontier becomes visible.
    pub fn publish(self) -> Result<()> {
        let ctx = self.ctx;
        let device = ctx.device;
        let result = (|| {
            ctx.upload_fence.wait_before_reuse()?;
            device.run(|| {
                let descriptors = ctx.plane("write_descriptors")?;
                // SAFETY: `upload_fence` proves any earlier H2D finished; queued kernel reads remain stream-ordered.
                unsafe {
                    self.writes.encode(ctx.write_host.bytes_mut())?;
                    ctx.device.library.copy_h2d_async(descriptors, ctx.write_host.bytes(), ctx.stream.raw)?;
                    ctx.upload_fence.record(&ctx.stream)?;
                    for stage in 0..STAGES {
                        ctx.writer.launch_ernie(ctx.plane(&format!("kv.{stage}"))?, descriptors, ctx.ring_view(stage)?,
                            self.rows, ctx.stream.raw)?;
                    }
                }
                Ok(())
            })
        })();
        if let Err(error) = result {
            ctx.poisoned = true;
            ctx.stream.drain_or_abort("ERNIE draft partial cache commit");
            ctx.upload_fence.clear();
            return Err(error);
        }
        ctx.frontiers = self.writes.next;
        ctx.unsettled = true;
        ctx.flights.publish(self.slot)
    }
}

impl Drop for DraftContext<'_> {
    fn drop(&mut self) { self.stream.drain_or_abort("ERNIE draft tap and ring retirement"); }
}

#[cfg(test)]
mod tests {
    const SLOTS: usize = 64;
    use super::*;

    #[test]
    fn ernie_physical_prefix_restores_all_rings_and_validates_cursor() -> Result<()> {
        use crate::shared::memory::device::Allocation;
        use cuteafd_loader::families::ernie55_flash::fit::{draft_context_arena, draft_ring_arena};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = Device { id: 0, library: &library };
        for (layout, slots) in [DsparkRingKvLayout::Fp8, DsparkRingKvLayout::Bf16].into_iter().flat_map(|layout| [1, 4, 16, 17, 32, SLOTS].into_iter().map(move |slots| (layout, slots))) {
            let last = slots - 1;
            let mut ctx = DraftContext::new(Rc::new(Stream::new(device)?), 0, &draft_context_arena(0, 128, 1, slots)?,
                &draft_ring_arena(0, slots, layout)?, layout, V41DsparkCache::descriptor_bytes(slots)?, slots)?;
            let payload = layout.rank_ring_bytes(STAGES, 1).unwrap();
            let source = Allocation::new(device, payload + 16, Tag::prefix("ernie55_flash/test-ring-source"))?;
            let captured = Allocation::new(device, payload + 16, Tag::prefix("ernie55_flash/test-ring-result"))?;
            // The checkpoint config supplies distinct bytes for this copy test; it does not exercise attention.
            let seed = include_bytes!("../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json");
            for end in [126,127,128,254,255,256] {
                let mut bytes = seed.iter().cycle().skip(end as usize).take(payload).copied().collect::<Vec<_>>();
                bytes.extend(cursor_image(end));
                library.copy_h2d(source.buffer, &bytes)?;
                ctx.reset_slot(last)?;
                ctx.transfer_mark(last, end, source.buffer, false)?;
                assert_eq!(ctx.frontier(last)?, Some(end));
                ctx.transfer_mark(last, end, captured.buffer, true)?;
                let mut actual = vec![0; bytes.len()];
                library.copy_d2h_quiescent(&mut actual, captured.buffer)?;
                assert_eq!(actual, bytes);
            }
            if slots > 1 {
                ctx.reset_slot(last-1)?;
                ctx.transfer_mark(last-1, 256, source.buffer, false)?;
            }
            ctx.reset_slot(last)?;
            assert!(ctx.transfer_mark(last, 257, source.buffer, false).is_err());
            assert_eq!(ctx.frontier(last)?, None);
            if slots > 1 { assert_eq!(ctx.frontier(last-1)?, Some(256)); }
            assert!(ctx.frontier(slots).is_err());
            // The same rank accepts the genuine saved cursor immediately after a
            // stale one. No other live slot was quarantined by the read-only error.
            ctx.transfer_mark(last, 256, source.buffer, false)?;
            assert_eq!(ctx.frontier(last)?, Some(256));
            // Wrong format width refuses before copy, without moving the frontier.
            ctx.reset_slot(last)?;
            let other = if layout == DsparkRingKvLayout::Fp8 { DsparkRingKvLayout::Bf16 } else { DsparkRingKvLayout::Fp8 };
            let wrong = Allocation::new(device, other.mark_bytes(STAGES).unwrap(), Tag::prefix("ernie55_flash/test-wrong-mark"))?;
            assert!(ctx.transfer_mark(last, 256, wrong.buffer, false).is_err());
            assert_eq!(ctx.frontier(last)?, None);
        }
        Ok(())
    }

    #[test]
    fn sized_descriptor_banks_cover_last_live_slot_and_reject_outside() -> Result<()> {
        for slots in [1, 4, 16, 17, 32, 64] {
            let frontiers = vec![None; slots];
            let append = Append { slot: slots - 1, start: 0, first: 0, rows: 1 };
            let writes = Writes::plan(&frontiers, 128, 1, &[append])?;
            assert_eq!(writes.next.len(), slots);
            assert_eq!(writes.next[slots - 1], Some(1));
            let mut image = vec![0; V41DsparkCache::descriptor_bytes(slots)?];
            writes.encode(&mut image)?;
            assert_eq!(image.len(), slots * 24);
            assert_eq!(u32::from_ne_bytes(image[(slots-1)*24+16..(slots-1)*24+20].try_into()?), (slots-1) as u32);
            assert!(Writes::plan(&frontiers, 128, 1, &[Append { slot: slots, ..append }]).is_err());
            assert!(writes.encode(&mut vec![0; image.len()+24]).is_err());
        }
        for slots in [0,65] { assert!(Writes::plan(&vec![None; slots], 128, 1, &[]).is_err()); }
        Ok(())
    }

    #[test]
    fn invalid_descriptor_bank_does_not_upload_or_publish() -> Result<()> {
        use cuteafd_loader::families::ernie55_flash::fit::{draft_context_arena, draft_ring_arena};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { id: 0, library: &library };
        let layout = DsparkRingKvLayout::Bf16;
        let mut ctx = DraftContext::new(Rc::new(Stream::new(device)?), 0, &draft_context_arena(0, 128, 1, 4)?,
            &draft_ring_arena(0, 4, layout)?, layout, V41DsparkCache::descriptor_bytes(4)?, 4)?;
        ctx.flights.0[0] = Flight::Projected(16);
        let ok = Append { slot: 0, start: 0, first: 0, rows: 1 };
        let next = Append { slot: 1, start: 0, first: 1, rows: 1 };
        let before = fixture.events()?;
        for bad in [Append { slot: 4, ..next }, Append { slot: 0, ..next },
            Append { rows: 0, ..next }, Append { first: usize::MAX, ..next },
            Append { first: 0, ..next }, Append { rows: 16, ..next },
            Append { start: 1, ..next }, Append { start: u64::MAX, ..next }] {
            assert!(ctx.prepare(0, &[ok, bad]).is_err());
            assert_eq!(fixture.events()?, before);
            assert!(ctx.frontiers.iter().all(Option::is_none));
            assert!(!ctx.unsettled && !ctx.upload_fence.is_pending());
        }
        ctx.prepare(0, &[ok, next])?.publish()?;
        assert_eq!(ctx.frontier(0)?, Some(1));
        assert_eq!(ctx.frontier(1)?, Some(1));
        Ok(())
    }

    #[test]
    fn accepted_draft_windows_keep_private_suffixes_out_of_all_three_rings() -> Result<()> {
        let mut frontiers = vec![None; SLOTS];
        frontiers[63] = Some(126);
        frontiers[2] = Some(254);
        let spans = [Append { slot: 63, start: 126, first: 0, rows: 2 },
            Append { slot: 2, start: 254, first: 8, rows: 3 }];
        let w = Writes::plan(&frontiers, 128, 16, &spans)?;
        assert_eq!((w.next[63], w.next[2]), (Some(128), Some(257)));
        let mut bytes = [0u8; cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES];
        w.encode(&mut bytes)?;
        for (i, chunk) in bytes.chunks_exact(24).enumerate() {
            let field = |j| u32::from_ne_bytes(chunk[j..j+4].try_into().unwrap());
            if i == 63 || i == 2 {
                let s = &spans[usize::from(i == 2)];
                assert_eq!(u64::from_ne_bytes(chunk[..8].try_into()?), s.start);
                assert_eq!([field(8), field(12), field(16), field(20)], [s.first as u32, s.rows as u32, i as u32, 0]);
            } else { assert!(chunk.iter().all(|b| *b == 0)); }
        }
        assert_eq!(frontiers[2], Some(254));
        assert!(Writes::plan(&frontiers, 128, 16, &[spans[0], spans[0]]).is_err());
        assert!(Writes::plan(&frontiers, 128, 16, &[Append { start: 127, ..spans[0] }]).is_err());
        let large = u32::MAX as u64 + 1024;
        let warm = Append { slot: 0, start: large, first: 0, rows: 128 };
        assert_eq!(Writes::plan(&frontiers, 128, 128, &[warm])?.next[0], Some(large + 128));
        assert!(Writes::plan(&frontiers, 128, 128, &[Append { rows: 127, ..warm }]).is_err());
        assert!(Writes::plan(&frontiers, 128, 128, &[Append { start: u64::MAX, ..warm }]).is_err());
        // Source rows never exceed the admitted unit.
        assert!(Writes::plan(&frontiers, 128, 129, &[warm]).is_err());
        Ok(())
    }

    /// Each prefill wave owns a tap slot from capture to its ordered commit.
    #[test]
    fn tap_slots_fly_independently_and_commit_one_projection_at_a_time() -> Result<()> {
        let mut flights = Flights::new(3);
        assert!(flights.idle());
        for (slot, rows) in [(0, 2752), (1, 2752), (2, 2688)] { flights.begin(slot, rows, 2752)?; }
        // A busy slot, an unadmitted slot and an oversized unit are refused.
        assert!(flights.begin(0, 128, 2752).is_err());
        assert!(flights.begin(3, 128, 2752).is_err());
        assert!(Flights::new(1).begin(0, 2816, 2752).is_err());
        // Interleaved capture in schedule order: unit k taps layer L before unit k+1.
        for index in 0..STAGES {
            for (slot, rows) in [(0, 2752), (1, 2752), (2, 2688)] {
                if index == 0 {
                    // A tap never precedes its positions.
                    assert!(flights.tap(slot, 0, 0, rows).is_err());
                    assert_eq!(flights.positions(slot, 0, rows)?, 0..rows);
                    assert!(flights.positions(slot, 0, rows).is_err());
                }
                assert!(flights.tap(slot, index, 0, rows + 64).is_err());
                if index + 1 < STAGES { assert!(flights.tap(slot, index + 1, 0, rows).is_err()); }
                assert_eq!(flights.tap(slot, index, 0, rows)?, 0..rows);
                assert!(flights.tap(slot, index, 0, rows).is_err());
            }
            // Nothing is committed while a later tap is outstanding.
            if index + 1 < STAGES { assert!(flights.captured(0).is_err()); }
        }
        assert!(flights.staged(0).is_err());
        flights.project(0)?;
        // The single projection staging belongs to slot 0 until it publishes.
        assert!(flights.project(1).is_err() && flights.captured(2).is_err());
        assert!(flights.publish(1).is_err());
        assert_eq!(flights.staged(0)?, 2752);
        flights.publish(0)?;
        // The freed slot takes the next unit while the other two are still in flight.
        flights.begin(0, 64, 2752)?;
        assert_eq!(flights.0[1], Flight::Capturing { rows: 2752, positions: 2752, next: [2752; STAGES] });
        flights.project(1)?;
        flights.publish(1)?;
        flights.project(2)?;
        assert_eq!(flights.staged(2)?, 2688);
        flights.publish(2)?;
        assert!(!flights.idle());
        flights.reset();
        assert!(flights.idle());
        // Verify waves append into one slot, positions with the first tap.
        let mut verify = Flights::new(1);
        verify.begin(0, 24, 128)?;
        for (first, rows) in [(0, 8), (8, 16)] {
            assert_eq!(verify.positions(0, first, rows)?, first..first + rows);
            for index in 0..STAGES { verify.tap(0, index, first, rows)?; }
        }
        verify.project(0)?;
        Ok(())
    }

    /// Commits publish in unit order: a later unit of a sequence cannot write
    /// the ring before its predecessor, whichever slot holds its taps.
    #[test]
    fn slot_commits_extend_each_frontier_only_in_unit_order() -> Result<()> {
        let frontiers = [None; SLOTS];
        let units = [Append { slot: 7, start: 0, first: 0, rows: 2752 },
            Append { slot: 7, start: 2752, first: 0, rows: 2752 },
            Append { slot: 7, start: 5504, first: 0, rows: 2688 }];
        // Out of order: unit 2 first is a cold mid-sequence window, then unit 1 is a gap.
        let early = Writes::plan(&frontiers, 2752, 2688, &[units[2]])?.next;
        assert!(Writes::plan(&early, 2752, 2752, &[units[1]]).is_err());
        assert!(Writes::plan(&early, 2752, 2752, &[units[0]]).is_err());
        let mut next = frontiers.to_vec();
        for (unit, rows) in units.iter().zip([2752, 2752, 2688]) {
            next = Writes::plan(&next, 2752, rows, &[*unit])?.next;
        }
        assert_eq!(next[7], Some(8192));
        Ok(())
    }

    /// The commit keeps the pinned descriptor image behind its upload fence,
    /// never a stream drain, and leaves the final completion to `settle`.
    #[test]
    fn commit_fences_its_descriptor_upload_and_the_transfer_settles_first() {
        let source = include_str!("draft_context.rs").split("#[cfg(test)]").next().unwrap();
        let publish = source.split("pub fn publish(self)").nth(1).unwrap();
        let order = ["ctx.upload_fence.wait_before_reuse()", "self.writes.encode(ctx.write_host.bytes_mut())",
            "copy_h2d_async(descriptors", "ctx.upload_fence.record(&ctx.stream)", "ctx.writer.launch_ernie(",
            "ctx.frontiers = self.writes.next", "ctx.unsettled = true", "ctx.flights.publish(self.slot)"];
        let mut rest = publish;
        for step in order { rest = rest.split_once(step).unwrap_or_else(|| panic!("missing or misordered {step}")).1; }
        let transfer = source.split("pub fn transfer_mark(").nth(1).unwrap().split("pub fn begin(").next().unwrap();
        assert!(transfer.find("self.flights.idle()").unwrap() < transfer.find("self.settle()?").unwrap());
        assert!(transfer.find("self.settle()?").unwrap() < transfer.find("write_host").unwrap());
    }

    /// A wider admitted unit stages taps for the whole unit. Each slot's span
    /// continues its frontier exactly as consecutive 128-row units would, the
    /// writer keeps only the final window, and a cold span needs a full window.
    #[test]
    fn wide_units_continue_frontiers_and_keep_the_final_window() -> Result<()> {
        let mut frontiers = vec![None; SLOTS];
        frontiers[5] = Some(1024);
        let spans = [Append { slot: 0, start: 0, first: 0, rows: 1500 },
            Append { slot: 5, start: 1024, first: 1500, rows: 548 }];
        let w = Writes::plan(&frontiers, 2048, 2048, &spans)?;
        assert_eq!((w.next[0], w.next[5]), (Some(1500), Some(1572)));
        assert_eq!((w.descriptors[0].token_count, w.descriptors[5].source_row), (1500, 1500));
        // The same prompt cut in 128-row units reaches the same frontiers.
        let mut narrow = vec![None; SLOTS];
        narrow[5] = Some(1024);
        for unit in (0..2048).step_by(128) {
            let appends = spans.iter().filter_map(|a| {
                let (lo, hi) = (a.first.max(unit), (a.first + a.rows).min(unit + 128));
                (lo < hi).then(|| Append { slot: a.slot, start: a.start + (lo - a.first) as u64, first: lo - unit, rows: hi - lo })
            }).collect::<Vec<_>>();
            narrow = Writes::plan(&narrow, 128, 128, &appends)?.next;
        }
        assert_eq!(narrow, w.next);
        // A cold slot may start mid-sequence only with at least one full window.
        let cold = Append { slot: 9, start: 4000, first: 0, rows: 300 };
        assert_eq!(Writes::plan(&[None; SLOTS], 2048, 300, &[cold])?.next[9], Some(4300));
        assert!(Writes::plan(&[None; SLOTS], 2048, 300, &[Append { rows: 127, ..cold }]).is_err());
        // A gap after a live frontier is never accepted, even with a full window.
        assert!(Writes::plan(&frontiers, 2048, 2048, &[Append { start: 1025, ..spans[1] }]).is_err());
        assert!(Writes::plan(&frontiers, 2048, 2049, &spans).is_err());
        Ok(())
    }

    #[test]
    fn ernie_draft_commit_publish_skips_stream_drain_and_fences_host_descriptors() -> Result<()> {
        use cuteafd_loader::families::ernie55_flash::fit::{draft_context_arena, draft_ring_arena};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { id: 0, library: &library };
        let mut ctx = DraftContext::new(Rc::new(Stream::new(device)?), 0, &draft_context_arena(0, 128, 1, SLOTS)?,
            &draft_ring_arena(0, SLOTS, DsparkRingKvLayout::Fp8)?, DsparkRingKvLayout::Fp8, cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES, SLOTS)?;
        let before_s = fixture.events()?.matches('S').count();
        let before_l = fixture.events()?.matches('L').count();
        for step in 0..2u64 {
            ctx.flights.0[0] = Flight::Projected(16);
            let spans: Vec<_> = (0..16).map(|slot| Append {
                slot, start: step, first: slot, rows: 1,
            }).collect();
            ctx.prepare(0, &spans)?.publish()?;
            assert!(ctx.upload_fence.is_pending());
            for slot in 0..16 {
                assert_eq!(ctx.frontier(slot)?, Some(step + 1));
            }
            if step == 0 {
                // First publish emits zero syncs (no stream.drain()).
                assert_eq!(fixture.events()?.matches('S').count(), before_s);
            }
        }
        // Second publish fenced ONLY step 0's pending deferred upload via event sync ('SL').
        assert_eq!(fixture.events()?.matches('S').count(), before_s + 1);
        assert_eq!(fixture.events()?.matches('L').count(), before_l + 1);
        ctx.upload_fence.wait_before_reuse()?;
        assert_eq!(fixture.events()?.matches('S').count(), before_s + 2);
        assert_eq!(fixture.events()?.matches('L').count(), before_l + 2);
        let mut descriptors = vec![0u8; cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES];
        library.copy_d2h_quiescent(&mut descriptors, ctx.plane("write_descriptors")?)?;
        for (slot, chunk) in descriptors.chunks_exact(24).enumerate() {
            let pos = u64::from_ne_bytes(chunk[..8].try_into()?);
            let source_row = u32::from_ne_bytes(chunk[8..12].try_into()?);
            let token_count = u32::from_ne_bytes(chunk[12..16].try_into()?);
            if slot < 16 {
                assert_eq!((pos, source_row, token_count), (1, slot as u32, 1));
            } else {
                assert!(chunk.iter().all(|&b| b == 0));
            }
        }
        // When H2D has already retired when queried, repeated publish calls emit zero syncs.
        fixture.immediate_copies(&library)?;
        let ready_s = fixture.events()?.matches('S').count();
        for step in 2..4u64 {
            ctx.flights.0[0] = Flight::Projected(16);
            let spans: Vec<_> = (0..16).map(|slot| Append {
                slot, start: step, first: slot, rows: 1,
            }).collect();
            ctx.prepare(0, &spans)?.publish()?;
        }
        ctx.upload_fence.wait_before_reuse()?;
        assert_eq!(fixture.events()?.matches('S').count(), ready_s);
        Ok(())
    }

    /// One prompt stream cut into units of `width` rows. Each member is a
    /// (slot, first position, rows) span appended in stream order; a unit
    /// carries the parts of every member inside it (mixed member spans).
    fn cut(members: &[(usize, u64, usize)], width: usize) -> Vec<Vec<Append>> {
        let total: usize = members.iter().map(|m| m.2).sum();
        let mut units = Vec::new();
        for unit in (0..total).step_by(width) {
            let end = (unit + width).min(total);
            let mut base = 0;
            let mut appends = Vec::new();
            for &(slot, start, rows) in members {
                let (lo, hi) = (base.max(unit), (base + rows).min(end));
                if lo < hi {
                    appends.push(Append { slot, start: start + (lo - base) as u64, first: lo - unit, rows: hi - lo });
                }
                base += rows;
            }
            units.push(appends);
        }
        units
    }

    /// Deterministic finite BF16 KV row for (slot, position): identical bytes
    /// whatever unit carries the row.
    fn kv_row(slot: usize, position: u64) -> Vec<u8> {
        (0..512u64).flat_map(|col| {
            let mut x = (slot as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ position.wrapping_mul(0xBF58_476D_1CE4_E5B9) ^ col;
            x ^= x >> 31; x = x.wrapping_mul(0x94D0_49BB_1331_11EB); x ^= x >> 29;
            let value = ((x % 4001) as f32 - 2000.0) / 512.0;
            ((value.to_bits() >> 16) as u16).to_ne_bytes()
        }).collect()
    }

    /// Hardware ring proof (#217): the native FP8 ring writer leaves the same
    /// physical ring bytes and frontiers for wide units as for 128-row units,
    /// including wrap, mixed member spans, partial tails, live continuation
    /// and a cold mid-sequence start of at least one full window.
    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and a GPU"]
    fn native_ring_bytes_match_across_unit_widths() -> Result<()> {
        use crate::shared::memory::device::Allocation;
        // SAFETY: the runner supplies the sealed native library of this build.
        let library = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let device = Device { id: 0, library: &library };
        let stream = Stream::new(device)?;
        let writer = device.run(|| library.ernie_dspark_cache(DsparkRingKvLayout::Fp8))?;
        let ring_bytes = SLOTS * V41DsparkCache::SLOT_BYTES;
        let source = Allocation::new(device, 4096 * 1024, Tag::prefix("ernie55_flash/test-ring-proof-source"))?;
        let descriptors = Allocation::new(device, cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES, Tag::prefix("ernie55_flash/test-ring-proof-writes"))?;
        let ring = Allocation::new(device, ring_bytes, Tag::prefix("ernie55_flash/test-ring-proof-ring"))?;
        // (members, live frontiers before the prompt)
        let cases: Vec<(Vec<(usize, u64, usize)>, Vec<(usize, u64)>)> = vec![
            (vec![(0, 0, 8192 + 39)], vec![]),                                  // partial tail
            (vec![(3, 1000, 300)], vec![(3, 1000)]),                            // live continuation, wrap
            (vec![(1, 0, 1500), (7, 0, 77), (9, 0, 900), (2, 0, 128)], vec![]), // mixed member spans
            (vec![(5, 256, 3000), (6, 64, 70)], vec![(5, 256), (6, 64)]),       // live, short live member
            (vec![(11, 5000, 300)], vec![]),                                    // cold mid-sequence, >= one window
            (vec![(12, 777, 128)], vec![]),                                     // cold exactly one window
        ];
        let run = |members: &[(usize, u64, usize)], live: &[(usize, u64)], width: usize| -> Result<(Vec<u8>, Vec<Option<u64>>)> {
            let mut frontiers = vec![None; SLOTS];
            for &(slot, end) in live { frontiers[slot] = Some(end); }
            library.copy_h2d(ring.buffer, &vec![0u8; ring_bytes])?;
            for appends in cut(members, width) {
                let rows = appends.iter().map(|a| a.first + a.rows).max().unwrap();
                let mut bytes = vec![0u8; rows * 1024];
                for a in &appends {
                    for r in 0..a.rows {
                        bytes[(a.first + r) * 1024..(a.first + r + 1) * 1024].copy_from_slice(&kv_row(a.slot, a.start + r as u64));
                    }
                }
                library.copy_h2d(source.buffer, &bytes)?;
                let writes = Writes::plan(&frontiers, width.max(128), rows, &appends)?;
                let mut encoded = vec![0u8; cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES];
                writes.encode(&mut encoded)?;
                library.copy_h2d(descriptors.buffer, &encoded)?;
                device.run(|| unsafe { writer.launch(source.buffer, descriptors.buffer, ring.buffer, rows as u32, SLOTS as u32, stream.raw) })?;
                stream.drain()?;
                frontiers = writes.next;
            }
            let mut image = vec![0u8; ring_bytes];
            library.copy_d2h_quiescent(&mut image, ring.buffer)?;
            Ok((image, frontiers))
        };
        for (members, live) in &cases {
            let (narrow, narrow_frontiers) = run(members, live, 128)?;
            assert!(narrow.iter().any(|b| *b != 0), "{members:?}: ring writer wrote nothing");
            for width in [256, 512, 1024, 2048, 2752, 4096] {
                let (wide, wide_frontiers) = run(members, live, width)?;
                assert_eq!(wide_frontiers, narrow_frontiers, "{members:?} width {width}: frontiers");
                let first = wide.iter().zip(&narrow).position(|(a, b)| a != b);
                assert!(first.is_none(), "{members:?} width {width}: ring byte {first:?} differs");
            }
            eprintln!("ring proof {members:?}: equal at 128/256/512/1024/2048/2752/4096");
        }
        // Live gaps are refused before any write, at every width.
        let mut frontiers = vec![None; SLOTS];
        frontiers[3] = Some(1000);
        for width in [128, 4096] {
            assert!(Writes::plan(&frontiers, width, 128, &[Append { slot: 3, start: 1001, first: 0, rows: 128 }]).is_err());
        }
        Ok(())
    }
}
