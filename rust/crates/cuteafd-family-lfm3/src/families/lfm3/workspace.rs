//! One admitted row workspace per rank. Conv and GQA reuse a projection plane.
use super::batch::Tables;
use crate::shared::{
    memory::{device::Stream, receipts::Inventory, weight_arena::DeviceArena},
    prefix::view,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{arena_class::ReadWrite, ArenaTag};
use cuteafd_ffi::CuteafdDeviceBuffer as B;
use cuteafd_loader_lfm3::{families::lfm3::bms_admission::RankCandidate, families::lfm3::bms_admission::RequestShape, families::lfm3::cache::KvFormats, families::lfm3::workspace::bms_candidate_workspace_layout, families::lfm3::workspace::workspace_id, families::lfm3::workspace::workspace_layout, families::lfm3::workspace::BMS_STAGING_SLOTS, families::lfm3::workspace::ORDERED_UPLOADS, families::lfm3::workspace::STEP_HEADER_BYTES, families::lfm3::workspace::STEP_HEADER_PLANE};
use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;

/// CPU-only bounds check for the signed host positions before any BMS upload.
fn bms_positions_in_context(positions: &[i64], context: usize) -> bool {
    positions.iter().all(|&position| usize::try_from(position).is_ok_and(|p| p < context))
}

pub struct Workspace<'a> {
    _arena: DeviceArena<'a, ReadWrite>,
    pub capacity: usize,
    pub context: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_rows: usize,
    pub hidden: B,
    pub norm: B,
    pub projection: B,
    pub op: B,
    pub delta: B,
    pub gate: B,
    pub step: B,
    pub scratch: B,
    pub ids: B,
    pub probabilities: B,
    pub global_cos: B,
    pub global_sin: B,
    pub sliding_cos: B,
    pub sliding_sin: B,
    pub tokens: B,
    pub positions: B,
    pub full_slots: B,
    pub ring_slots: B,
    pub state_slots: B,
    pub first: B,
    pub pages: B,
    pub step_slots: B,
    pub logits: B,
    pub(super) bms_staging_slots: Option<B>,
    /// This rank's `DecodeStepHeader`; its first word is the `*d_live_rows`
    /// a bucketed decode step's `*_live` twins read (#322).
    pub step_header: B,
}

impl<'a> Workspace<'a> {
    pub fn inventory(&self, inv: &mut Inventory<'_>, rank: usize) -> Result<()> {
        self._arena.allocation().inventory(inv, &workspace_id(rank))
    }
    pub fn new(
        stream: &Stream<'a>,
        rank: usize,
        ranks: usize,
        rows: usize,
        context: usize,
        head_rows: usize,
        formats: KvFormats,
        scratch: usize,
    ) -> Result<Self> {
        let layout = workspace_layout(rank, ranks, rows, context, head_rows, formats, scratch)?;
        Self::new_with_layout(stream, ranks, rows, context, head_rows, layout)
    }

    pub(super) fn matches_candidate(&self, candidate: &RankCandidate) -> bool {
        self._arena.layout() == &candidate.workspace && self.bms_staging_slots.is_some()
    }

    /// Private startup constructor from the explicit candidate plan. The
    /// public engine remains refused before selecting this path.
    pub(super) fn new_bms_candidate(
        stream: &Stream<'a>,
        rank: usize,
        ranks: usize,
        shape: RequestShape,
        formats: KvFormats,
        scratch: usize,
        candidate: &RankCandidate,
    ) -> Result<Self> {
        let layout = bms_candidate_workspace_layout(
            rank,
            ranks,
            shape.rows,
            shape.context,
            shape.head_rows,
            formats,
            scratch,
        )?;
        ensure!(
            layout == candidate.workspace,
            "LFM3 BMS workspace differs from admission"
        );
        Self::new_with_layout(
            stream,
            ranks,
            shape.rows,
            shape.context,
            shape.head_rows,
            layout,
        )
    }

    fn new_with_layout(
        stream: &Stream<'a>,
        ranks: usize,
        rows: usize,
        context: usize,
        head_rows: usize,
        layout: WeightArenaLayout,
    ) -> Result<Self> {
        let arena = DeviceArena::new(stream.device, layout, ArenaTag::workspace("lfm3/workspace"))?;
        Self::finish_with_arena(stream, ranks, rows, context, head_rows, arena, true)
    }

    /// Construct an LFM3 workspace over a fixed slice inside `sidecar_va["lfm3"]` (zero GPU
    /// allocation). When `init_device_now == false` (elastic `Cold` boot), reserves ordered H2D
    /// pinned staging keyed by the invariant VA pointers without touching GPU memory; callers
    /// MUST invoke [`Self::init_constants`] (alongside `Rank::initialize_rope`) under `LaunchGate`
    /// before transitioning `Waking -> Resident`.
    #[allow(clippy::too_many_arguments)]
    pub fn from_external_backing(
        stream: &Stream<'a>,
        backing: std::rc::Rc<crate::shared::memory::device::Allocation<'a>>,
        ranks: usize,
        rows: usize,
        context: usize,
        head_rows: usize,
        layout: WeightArenaLayout,
        init_device_now: bool,
    ) -> Result<Self> {
        let arena = DeviceArena::from_external_backing(
            stream.device,
            backing,
            layout,
            ArenaTag::workspace("lfm3/workspace"),
        )?;
        Self::finish_with_arena(stream, ranks, rows, context, head_rows, arena, init_device_now)
    }

    fn finish_with_arena(
        stream: &Stream<'a>,
        ranks: usize,
        rows: usize,
        context: usize,
        head_rows: usize,
        arena: DeviceArena<'a, ReadWrite>,
        init_device_now: bool,
    ) -> Result<Self> {
        let plane = |name: &str| -> Result<B> {
            let bytes = arena
                .layout()
                .view(name)
                .context("missing LFM3 workspace plane")?
                .bytes();
            Ok(arena.view(name, bytes)?.buffer)
        };
        let ids = plane("expert_ids")?;
        let probabilities = plane("probabilities")?;
        let bms_staging_slots = arena
            .layout()
            .view(BMS_STAGING_SLOTS)
            .map(|_| plane(BMS_STAGING_SLOTS))
            .transpose()?;
        stream.device.run(|| {
            for name in ORDERED_UPLOADS {
                let destination = plane(name)?;
                // SAFETY: the admitted arena (or VA-invariant elastic arena) and this stream
                // outlive every ordered upload. `reserve_h2d_ordered` only allocates pinned
                // host staging and never dereferences GPU memory.
                unsafe {
                    stream
                        .device
                        .library
                        .reserve_h2d_ordered(destination, stream.raw)?;
                }
            }
            if let Some(destination) = bms_staging_slots {
                // SAFETY: same stable destination/stream lifetime as ORDERED_UPLOADS.
                unsafe {
                    stream
                        .device
                        .library
                        .reserve_h2d_ordered(destination, stream.raw)?
                };
            }
            Ok(())
        })?;
        let ws = Self {
            capacity: rows,
            context,
            heads: 16 / ranks,
            kv_heads: 4 / ranks,
            head_rows,
            hidden: plane("hidden")?,
            norm: plane("norm")?,
            projection: plane("projection")?,
            op: plane("operator")?,
            delta: plane("delta")?,
            gate: plane("gate")?,
            step: plane("step")?,
            scratch: plane("scratch")?,
            ids,
            probabilities,
            global_cos: plane("global_cos")?,
            global_sin: plane("global_sin")?,
            sliding_cos: plane("sliding_cos")?,
            sliding_sin: plane("sliding_sin")?,
            tokens: plane("tokens")?,
            positions: plane("positions")?,
            full_slots: plane("full_slots")?,
            ring_slots: plane("ring_slots")?,
            state_slots: plane("state_slots")?,
            first: plane("first")?,
            pages: plane("pages")?,
            step_slots: plane("step_slots")?,
            logits: plane("logits")?,
            bms_staging_slots,
            step_header: plane(STEP_HEADER_PLANE)?,
            _arena: arena,
        };
        if init_device_now {
            ws.init_constants(stream)?;
        }
        Ok(ws)
    }

    /// Initialize LFM3's immutable workspace constant planes (`expert_ids` = 0 and
    /// `probabilities` = `1.0f32` across `capacity` rows; `workspace.rs:154-166`).
    /// Run at normal boot AND on every elastic VMM `Waking -> Resident` transition under `LaunchGate`.
    pub fn init_constants(&self, stream: &Stream<'a>) -> Result<()> {
        stream.device.run(|| {
            // SAFETY: these immutable constants occupy distinct admitted device planes. The ordered copies
            // finish consuming their temporary host inputs before returning.
            unsafe {
                stream
                    .device
                    .library
                    .cuda_zero_bytes_async(self.ids, self.ids.bytes, stream.raw)?;
                stream.device.library.copy_h2d_reserved(
                    self.probabilities,
                    &1f32.to_le_bytes().repeat(self.capacity),
                    stream.raw,
                )?;
            }
            Ok(())
        })
    }

    pub fn upload(&self, stream: &Stream<'a>, tables: &Tables, tokens: &[u32]) -> Result<()> {
        let rows = tables.positions.len();
        ensure!(
            rows > 0
                && rows <= self.capacity
                && rows == tokens.len()
                && tokens.iter().all(|&t| t < 128000)
                && tables.positions.iter().all(|&p| p < self.context as i64),
            "LFM3 unit exceeds the admitted token bounds"
        );
        let i32s = |v: &[i32]| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>();
        let i64s = |v: &[i64]| v.iter().flat_map(|n| n.to_le_bytes()).collect::<Vec<_>>();
        stream.device.run(|| {
            for (dst, bytes) in [
                (
                    self.tokens,
                    tokens.iter().flat_map(|n| n.to_le_bytes()).collect(),
                ),
                (self.positions, i64s(&tables.positions)),
                (self.full_slots, i64s(&tables.full_slots)),
                (self.ring_slots, i64s(&tables.ring_slots)),
                (self.step_slots, i64s(&tables.step_slots)),
                (self.state_slots, i32s(&tables.state_slots)),
                (self.first, i32s(&tables.first)),
                (self.pages, i32s(&tables.pages)),
            ] {
                ensure!(
                    dst.device_id == stream.device.id && bytes.len() <= dst.bytes,
                    "LFM3 table exceeds admitted workspace"
                );
                // SAFETY: stream-ordered upload retains or consumes host bytes and validates destination bounds.
                unsafe {
                    stream
                        .device
                        .library
                        .copy_h2d_reserved(dst, &bytes, stream.raw)?
                };
            }
            Ok(())
        })
    }

    /// Pure CPU validation of every private unit upload on this rank before
    /// all-rank seal planning and any guarded device issue.
    pub(super) fn validate_bms_uploads(&self, stream: &Stream<'a>, tables: &Tables,
        tokens: &[u32], slots: &[i32], admitted_slots: usize) -> Result<()> {
        let rows = tables.positions.len();
        ensure!(rows > 0 && rows <= self.capacity && tokens.len() == rows
            && tokens.iter().all(|&t| t < 128000)
            && bms_positions_in_context(&tables.positions, self.context)
            && slots.len() == rows
            && slots.iter().all(|&slot| slot == -1 || (slot >= 0 && (slot as usize) < admitted_slots)),
            "invalid LFM3 BMS unit upload");
        let stage = self.bms_staging_slots.context("LFM3 BMS staging slot view absent")?;
        for (dst, count, bytes) in [(self.tokens, tokens.len(), 4),
            (self.positions, tables.positions.len(), 8), (self.full_slots, tables.full_slots.len(), 8),
            (self.ring_slots, tables.ring_slots.len(), 8), (self.step_slots, tables.step_slots.len(), 8),
            (self.state_slots, tables.state_slots.len(), 4), (self.first, tables.first.len(), 4),
            (self.pages, tables.pages.len(), 4), (stage, slots.len(), 4)] {
            ensure!(dst.device_id == stream.device.id &&
                count.checked_mul(bytes).is_some_and(|n| n <= dst.bytes),
                "LFM3 BMS metadata exceeds its admitted upload backing");
        }
        Ok(())
    }

    /// Immutable metadata for the candidate writer, on the same ordered
    /// stream as the full row table and rank sealer.
    pub(super) fn upload_bms_slots(
        &self,
        stream: &Stream<'a>,
        slots: &[i32],
        admitted_slots: usize,
    ) -> Result<()> {
        let dst = self
            .bms_staging_slots
            .context("LFM3 BMS staging slot view absent")?;
        ensure!(
            !slots.is_empty()
                && slots.len() <= self.capacity
                && dst.device_id == stream.device.id
                && slots
                    .iter()
                    .all(|&slot| slot == -1 || (slot >= 0 && (slot as usize) < admitted_slots)),
            "invalid LFM3 BMS staging slots"
        );
        let bytes = slots
            .iter()
            .flat_map(|slot| slot.to_le_bytes())
            .collect::<Vec<_>>();
        ensure!(
            bytes.len() <= dst.bytes,
            "LFM3 BMS slot table exceeds admitted backing"
        );
        stream.device.run(|| {
            // SAFETY: destination, arena and ordered source are retained on the write stream.
            unsafe {
                stream
                    .device
                    .library
                    .copy_h2d_reserved(dst, &bytes, stream.raw)
            }
        })
    }

    /// Orders `header` on `stream` before every later launch of the step. The
    /// next step's upload follows this step's kernels on the same stream, so a
    /// replay never reads another step's live count.
    pub fn upload_header(&self, stream: &Stream<'a>, header: &cuteafd_ffi::DecodeStepHeader) -> Result<()> {
        ensure!(
            self.step_header.device_id == stream.device.id
                && self.step_header.bytes == STEP_HEADER_BYTES
                && self.step_header.ptr as usize % 16 == 0,
            "LFM3 step header plane differs from the decode step ABI"
        );
        stream.device.run(|| {
            // SAFETY: rank-local admitted plane reserved at allocation; the
            // ordered upload retains its source until the stream reaches it.
            unsafe {
                stream
                    .device
                    .library
                    .copy_h2d_reserved(self.step_header, header.as_bytes(), stream.raw)
            }
        })
    }

    /// Disjoint `[qkvg, query]` views inside the shared `projection` plane
    /// (`3 * channels` BF16 values per row). `qkvg_width < 2 * channels` for both
    /// TP1 (`3088 < 4096`) and TP2 (`1544 < 2048`), keeping zero extra GPU bytes.
    pub fn qkvg_and_query(&self, rows: usize) -> Result<[B; 2]> {
        qkvg_and_query_views(self.projection, self.heads, self.kv_heads, rows)
    }
}

fn qkvg_and_query_views(
    projection: B,
    heads: usize,
    kv_heads: usize,
    rows: usize,
) -> Result<[B; 2]> {
    let channels = heads * 128;
    let qkvg_width = (heads + 2 * kv_heads) * 128 + heads;
    let qkvg_bytes = rows * qkvg_width * 2;
    let query_offset = rows * 2 * channels * 2;
    let query_bytes = rows * channels * 2;
    debug_assert!(qkvg_bytes <= query_offset);
    Ok([
        view(projection, 0, qkvg_bytes)?,
        view(projection, query_offset, query_bytes)?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfm3_bms_positions_require_nonnegative_in_context_values() {
        assert!(bms_positions_in_context(&[0, 63, 64, 8191], 8192));
        assert!(!bms_positions_in_context(&[-1, 0], 8192));
        assert!(!bms_positions_in_context(&[8192], 8192));
        assert!(!bms_positions_in_context(&[i64::MIN], 8192));
        assert!(!bms_positions_in_context(&[i64::MAX], 8192));
        assert!(!bms_positions_in_context(&[0], 0));
    }

    #[test]
    fn qkvg_and_query_views_are_disjoint_aligned_and_zero_overhead() -> Result<()> {
        for ranks in [1usize, 2] {
            let heads = 16 / ranks;
            let kv_heads = 4 / ranks;
            let layout =
                workspace_layout(0, ranks, 4096, 32768, 64, KvFormats::default(), 39_924_736)?;
            let proj_bytes = layout.view("projection").unwrap().bytes();
            let proj = B {
                ptr: 0x1000_0000usize as *mut std::ffi::c_void,
                bytes: proj_bytes,
                device_id: 0,
                flags: 0,
            };
            for rows in [1usize, 7, 64, 4096] {
                let [qkvg, query] = qkvg_and_query_views(proj, heads, kv_heads, rows)?;
                let base = proj.ptr as usize;
                let qkvg_end = (qkvg.ptr as usize - base) + qkvg.bytes;
                let query_start = query.ptr as usize - base;
                let query_end = query_start + query.bytes;
                assert!(qkvg_end <= query_start, "ranks={ranks} rows={rows}");
                assert!(query_end <= proj.bytes, "ranks={ranks} rows={rows}");
                assert_eq!(qkvg.bytes, rows * cuteafd_ffi::lfm3::qkvg_width(ranks) * 2);
                assert_eq!(query.bytes, rows * heads * 128 * 2);
                assert_eq!((query.ptr as usize) % 256, 0);
            }
        }
        Ok(())
    }
}
