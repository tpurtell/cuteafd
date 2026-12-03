//! Target taps, staged draft KV and committed rings on a serialized rank stream.
use super::draft::DraftWeights;
use crate::shared::memory::{HostAllocation, Tag, device::{Device, Stream}, weight_arena::{DeviceArena, workspace_arena}};
use anyhow::{Context, Result, ensure};
use cuteafd_core::memory_layout::{ArenaTag, arena_class};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, V41DsparkCache, V41KvWrite};
use cuteafd_loader::serving_capacity::WeightArenaLayout;
use std::{ops::Range, rc::Rc};

const SLOTS: usize = 64;
const STAGES: usize = 3;
/// Rows each physical ring keeps per slot (the drafter's SWA window).
const WINDOW: usize = 128;

#[derive(Clone, Copy)]
pub(super) struct Append {
    pub slot: usize,
    pub start: u64,
    pub first: usize,
    pub rows: usize,
}

struct Writes {
    descriptors: [V41KvWrite; SLOTS],
    next: [Option<u64>; SLOTS],
}
impl Writes {
    /// A span continues its slot's frontier, or (cold) starts at zero or
    /// covers at least one full window; the writer keeps each span's last 128.
    fn plan(frontiers: &[Option<u64>; SLOTS], capacity: usize, source_rows: usize, appends: &[Append]) -> Result<Self> {
        ensure!((1..=capacity).contains(&source_rows) && appends.len() <= SLOTS, "ERNIE tap write extent");
        let mut next = *frontiers;
        let mut descriptors = [V41KvWrite::default(); SLOTS];
        let mut seen = 0u64;
        let mut source_end = 0;
        for a in appends {
            ensure!(a.slot < SLOTS && a.rows > 0 && a.first >= source_end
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
        ensure!(out.len() == cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES, "ERNIE write descriptor bank extent");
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
    /// Admitted tap rows: one whole target intake unit.
    capacity: usize,
    write_host: HostAllocation<'a>,
    upload_fence: super::UploadFence<'a>,
    writer: V41DsparkCache<'a>,
    frontiers: [Option<u64>; SLOTS],
    poisoned: bool,
    flight: Flight,
}

#[derive(Default)]
enum Flight {
    #[default] Idle,
    Capturing { rows: usize, next: [usize; STAGES] },
    Projected(usize),
}
pub(super) struct Commit<'p, 'a> { ctx: &'p mut DraftContext<'a>, rows: usize, writes: Writes }

fn subview(buffer: Buffer, range: Range<usize>) -> Result<Buffer> {
    ensure!(range.start < range.end && range.end <= buffer.bytes, "ERNIE tap row view");
    Ok(Buffer { ptr: buffer.ptr.wrapping_byte_add(range.start), bytes: range.len(), ..buffer })
}

fn cursor_image(end: u64) -> [u8; 16] {
    let mut image = [0; 16];
    image[..8].copy_from_slice(&end.to_le_bytes());
    image[8..12].copy_from_slice(&(end.min(128) as u32).to_le_bytes());
    image[12..].copy_from_slice(&((end % 128) as u32).to_le_bytes());
    image
}

impl<'a> DraftContext<'a> {
    pub fn new(stream: Rc<Stream<'a>>, rank: usize, context: &WeightArenaLayout, ring_layout: &WeightArenaLayout, descriptors: usize) -> Result<Self> {
        use cuteafd_loader::families::ernie55_flash::fit::{draft_context_arena, draft_ring_arena};
        let device = stream.device;
        let capacity = context.view("positions").context("ERNIE tap positions plane")?.bytes() / 4;
        ensure!(*ring_layout == draft_ring_arena(rank)? && *context == draft_context_arena(rank, capacity)?,
            "ERNIE tap/ring admission differs from its physical plan");
        device.run(|| {
            let scratch = workspace_arena(device.library, context.clone(), ArenaTag::drafter_workspace("ernie55_flash/dspark-taps"))?;
            let rings = DeviceArena::new(device, ring_layout.clone(), ArenaTag::drafter_kv("ernie55_flash/dspark-rings"))?;
            let writer = device.library.v41_dspark_cache()?;
            ensure!(descriptors == cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES, "ERNIE pinned descriptor size");
            let write_host = HostAllocation::new(device.library, descriptors, Tag::staging("ernie55_flash/dspark-write-descriptors"))?;
            let upload_fence = super::UploadFence::new(device)?;
            let mut out = Self { device, stream, scratch, rings, capacity, write_host, upload_fence, writer, frontiers: [None; SLOTS], poisoned: false, flight: Flight::Idle };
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
    pub fn stream(&self) -> *mut std::ffi::c_void { self.stream.raw }
    pub fn ring(&self, stage: usize) -> Result<Buffer> {
        ensure!(!self.poisoned && stage < STAGES, "ERNIE draft ring unavailable");
        Ok(self.rings.view(&format!("ring.{stage}"), SLOTS * V41DsparkCache::SLOT_BYTES)?.buffer)
    }
    fn plane(&self, name: &str) -> Result<Buffer> {
        Ok(self.scratch.view(name, self.scratch.layout().view(name).context("ERNIE tap operand")?.bytes())?.buffer)
    }
    pub fn frontier(&self, slot: usize) -> Result<Option<u64>> {
        ensure!(!self.poisoned && slot < SLOTS, "ERNIE draft slot unavailable");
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
        self.upload_fence.clear();
        self.frontiers[slot] = None;
        Ok(())
    }

    fn slot_image(&self, stage: usize, slot: usize) -> Result<Buffer> {
        let width = V41DsparkCache::SLOT_BYTES;
        ensure!(slot < SLOTS, "ERNIE physical ring slot");
        subview(self.ring(stage)?, slot * width..(slot + 1) * width)
    }

    fn finish_copy(&mut self, result: Result<()>) -> Result<()> {
        if result.is_err() {
            self.poisoned = true;
            self.stream.drain_or_abort("ERNIE draft prefix transfer");
            self.upload_fence.clear();
        }
        result
    }

    /// The host mark includes a physical image of all three rings, including
    /// invalid rows, and an explicit end/valid-length/cursor record. Prefix
    /// readers and writers share this same stream; returns after its drain.
    pub fn transfer_mark(&mut self, slot: usize, end: u64, mark: Buffer, capture: bool) -> Result<()> {
        ensure!(matches!(self.flight, Flight::Idle), "ERNIE draft prefix during staged writes");
        let current = self.frontier(slot)?;
        let header = cursor_image(end);
        let ring_bytes = V41DsparkCache::SLOT_BYTES;
        let header_start = STAGES * ring_bytes;
        ensure!(mark.device_id == self.device.id && mark.bytes == header_start + header.len()
            && if capture { current == Some(end) } else { current.is_none() }, "ERNIE draft prefix frontier or storage");
        let meta = subview(mark, header_start..mark.bytes)?;
        let device = self.device;
        let stream = self.stream.raw;
        if let Err(error) = self.upload_fence.wait_before_reuse() {
            self.poisoned = true;
            self.stream.drain_or_abort("ERNIE draft staging upload fence");
            self.upload_fence.clear();
            return Err(error);
        }
        if !capture {
            // A failed transport still poisons and drains. A stale cursor is a
            // read-only validation failure before any live ring is modified.
            let header_read = device.run(|| unsafe {
                device.library.copy_d2h_async(&mut self.write_host.bytes_mut()[..header.len()], meta, stream)?;
                self.stream.drain()
            });
            self.finish_copy(header_read)?;
            self.upload_fence.clear();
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
        self.upload_fence.clear();
        if !capture { self.frontiers[slot] = Some(end); }
        Ok(())
    }

    pub fn begin(&mut self, rows: usize) -> Result<()> {
        ensure!(!self.poisoned && matches!(self.flight, Flight::Idle) && (1..=self.capacity).contains(&rows),
            "ERNIE tap capacity or staging ownership");
        self.flight = Flight::Capturing { rows, next: [0; STAGES] };
        Ok(())
    }

    pub fn cancel_staging(&mut self) -> Result<()> {
        ensure!(!self.poisoned, "ERNIE draft staging poisoned");
        let result = self.stream.drain();
        self.finish_copy(result)?;
        self.upload_fence.clear();
        self.flight = Flight::Idle;
        Ok(())
    }

    /// # Safety
    /// A complete target residual for this physical wave and its position
    /// vector are retained on the context stream until both reads finish.
    pub unsafe fn capture(&mut self, layer: usize, residual: Buffer, positions: Buffer,
        first: usize, rows: usize) -> Result<()> {
        ensure!(!self.poisoned && (40..=42).contains(&layer) && rows > 0, "ERNIE target tap layer");
        let index = layer - 40;
        let Flight::Capturing { rows: total, next } = &self.flight else { anyhow::bail!("ERNIE no open tap capture"); };
        let end = first.checked_add(rows).context("ERNIE target tap extent")?;
        ensure!(first == next[index] && end <= *total && (index == 0 || next[index-1] >= end),
            "ERNIE target tap wave order");
        let source = subview(residual, 0..rows * 4 * 4096 * 2)?;
        let dst = subview(self.plane("taps")?, first * 3 * 4096 * 2..end * 3 * 4096 * 2)?;
        ensure!(source.device_id == self.device.id && positions.device_id == self.device.id && positions.bytes >= rows * 4,
            "ERNIE target tap device or extent");
        self.device.run(|| unsafe {
            if index == 0 {
                let saved = subview(self.plane("positions")?, first*4..end*4)?;
                self.device.library.copy_d2d_async(saved, positions, rows * 4, self.stream.raw)?;
            }
            self.device.library.glm_dflash_tap_mean(source.ptr, dst.ptr, rows, 4096, 4, 3 * 4096, index * 4096, self.stream.raw)
        })?;
        if let Flight::Capturing { next, .. } = &mut self.flight { next[index] = end; }
        Ok(())
    }

    /// # Safety
    /// All target tap sources and the borrowed plain 8M MLA phase table
    /// are ordered on the context stream.
    pub unsafe fn project(&mut self, weights: &DraftWeights<'a>, plain_phase: Buffer) -> Result<()> {
        let Flight::Capturing { rows, next } = self.flight else { anyhow::bail!("ERNIE no open target taps"); };
        ensure!(!self.poisoned && next == [rows; STAGES] && plain_phase.bytes.is_multiple_of(256),
            "ERNIE incomplete target taps or phase");
        let ctx = self;
        let phase_rows = plain_phase.bytes / 256;
        let positions = ctx.plane("positions")?;
        let w = &weights.projections;
        let scratch = weights.projection_scratch.as_ref();
        ctx.device.run(|| unsafe {
            let raw = ctx.plane("projection")?;
            let main = ctx.plane("main_x")?;
            w.project("model.mtp.feature_projection", rows, ctx.plane("taps")?, raw, scratch, &ctx.stream)?;
            ctx.device.library.cuda_ds4_rmsnorm_bf16_rne_async(raw, w.tensor("model.mtp.feature_norm.weight")?,
                main, rows as i32, 4096, 1e-6, ctx.stream.raw)?;
            let projection = ctx.plane("kv_projection")?;
            for stage in 0..STAGES {
                let attn = format!("model.mtp.{stage}.self_attn");
                w.project(&format!("{attn}.linear_kv_proj"), rows, main, projection, scratch, &ctx.stream)?;
                weights.attention.kv(projection, w.tensor(&format!("{attn}.kv_layernorm.weight"))?, positions,
                    plain_phase, ctx.plane(&format!("kv.{stage}"))?, rows, phase_rows, ctx.stream.raw)?;
            }
            Ok(())
        })?;
        ctx.flight = Flight::Projected(rows);
        Ok(())
    }

    pub fn prepare(&mut self, appends: &[Append]) -> Result<Commit<'_, 'a>> {
        let Flight::Projected(rows) = self.flight else { anyhow::bail!("ERNIE draft KV has not been projected"); };
        ensure!(!self.poisoned, "ERNIE draft KV staging poisoned");
        let writes = Writes::plan(&self.frontiers, self.capacity, rows, appends)?;
        Ok(Commit { ctx: self, rows, writes })
    }
}

impl Commit<'_, '_> {
    /// Queues all three stage cursors on the context stream without draining.
    /// The host staging descriptor buffer is event-fenced against reuse; an error
    /// poisons and drains the rank.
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
                        ctx.writer.launch(ctx.plane(&format!("kv.{stage}"))?, descriptors, ctx.ring(stage)?,
                            self.rows as u32, SLOTS as u32, ctx.stream.raw)?;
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
        ctx.flight = Flight::Idle;
        Ok(())
    }
}

impl Drop for DraftContext<'_> {
    fn drop(&mut self) { self.stream.drain_or_abort("ERNIE draft tap and ring retirement"); }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ernie_physical_prefix_restores_all_rings_and_validates_cursor() -> Result<()> {
        use crate::shared::memory::device::Allocation;
        use cuteafd_loader::families::ernie55_flash::fit::{draft_context_arena, draft_ring_arena};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = Device { id: 0, library: &library };
        let mut ctx = DraftContext::new(Rc::new(Stream::new(device)?), 0, &draft_context_arena(0, 128)?,
            &draft_ring_arena(0)?, cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES)?;
        let payload = STAGES * V41DsparkCache::SLOT_BYTES;
        let source = Allocation::new(device, payload + 16, Tag::prefix("ernie55_flash/test-ring-source"))?;
        let captured = Allocation::new(device, payload + 16, Tag::prefix("ernie55_flash/test-ring-result"))?;
        // The checkpoint config supplies distinct bytes for this copy test; it does not exercise attention.
        let seed = include_bytes!("../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json");
        for end in [126,127,128,254,255,256] {
            let mut bytes = seed.iter().cycle().skip(end as usize).take(payload).copied().collect::<Vec<_>>();
            bytes.extend(cursor_image(end));
            library.copy_h2d(source.buffer, &bytes)?;
            ctx.reset_slot(63)?;
            ctx.transfer_mark(63, end, source.buffer, false)?;
            assert_eq!(ctx.frontier(63)?, Some(end));
            ctx.transfer_mark(63, end, captured.buffer, true)?;
            let mut actual = vec![0; bytes.len()];
            library.copy_d2h_quiescent(&mut actual, captured.buffer)?;
            assert_eq!(actual, bytes);
        }
        ctx.reset_slot(62)?;
        ctx.transfer_mark(62, 256, source.buffer, false)?;
        ctx.reset_slot(63)?;
        assert!(ctx.transfer_mark(63, 257, source.buffer, false).is_err());
        assert_eq!(ctx.frontier(63)?, None);
        assert_eq!(ctx.frontier(62)?, Some(256));
        // The same rank accepts the genuine saved cursor immediately after a
        // stale one. No other live slot was quarantined by the read-only error.
        ctx.transfer_mark(63, 256, source.buffer, false)?;
        assert_eq!(ctx.frontier(63)?, Some(256));
        Ok(())
    }

    #[test]
    fn accepted_draft_windows_keep_private_suffixes_out_of_all_three_rings() -> Result<()> {
        let mut frontiers = [None; SLOTS];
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

    /// A wider admitted unit stages taps for the whole unit. Each slot's span
    /// continues its frontier exactly as consecutive 128-row units would, the
    /// writer keeps only the final window, and a cold span needs a full window.
    #[test]
    fn wide_units_continue_frontiers_and_keep_the_final_window() -> Result<()> {
        let mut frontiers = [None; SLOTS];
        frontiers[5] = Some(1024);
        let spans = [Append { slot: 0, start: 0, first: 0, rows: 1500 },
            Append { slot: 5, start: 1024, first: 1500, rows: 548 }];
        let w = Writes::plan(&frontiers, 2048, 2048, &spans)?;
        assert_eq!((w.next[0], w.next[5]), (Some(1500), Some(1572)));
        assert_eq!((w.descriptors[0].token_count, w.descriptors[5].source_row), (1500, 1500));
        // The same prompt cut in 128-row units reaches the same frontiers.
        let mut narrow = [None; SLOTS];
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
        let mut ctx = DraftContext::new(Rc::new(Stream::new(device)?), 0, &draft_context_arena(0, 128)?,
            &draft_ring_arena(0)?, cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES)?;
        let before_s = fixture.events()?.matches('S').count();
        let before_l = fixture.events()?.matches('L').count();
        for step in 0..2u64 {
            ctx.flight = Flight::Projected(16);
            let spans: Vec<_> = (0..16).map(|slot| Append {
                slot, start: step, first: slot, rows: 1,
            }).collect();
            ctx.prepare(&spans)?.publish()?;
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
            ctx.flight = Flight::Projected(16);
            let spans: Vec<_> = (0..16).map(|slot| Append {
                slot, start: step, first: slot, rows: 1,
            }).collect();
            ctx.prepare(&spans)?.publish()?;
        }
        ctx.upload_fence.wait_before_reuse()?;
        assert_eq!(fixture.events()?.matches('S').count(), ready_s);
        Ok(())
    }
}
