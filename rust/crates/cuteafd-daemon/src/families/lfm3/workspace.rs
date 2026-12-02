//! One admitted row workspace per lane. Conv and GQA reuse a projection plane.
use super::batch::Tables;
use crate::shared::{
    memory::{device::Stream, weight_arena::DeviceArena},
    prefix::view,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{arena_class::ReadWrite, ArenaTag};
use cuteafd_ffi::CuteafdDeviceBuffer as B;
use cuteafd_loader::{families::lfm3::cache::KvFormats, serving_capacity::WeightArenaLayout};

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
}

/// One pinned source per stable destination and stream, retained by NativeLibrary.
pub(crate) const ORDERED_UPLOADS: [&str; 9] = [
    "tokens",
    "positions",
    "full_slots",
    "ring_slots",
    "step_slots",
    "state_slots",
    "first",
    "pages",
    "probabilities",
];

impl<'a> Workspace<'a> {
    pub fn layout(
        name: &str,
        ranks: usize,
        rows: usize,
        context: usize,
        head_rows: usize,
        formats: KvFormats,
        scratch: usize,
    ) -> Result<WeightArenaLayout> {
        ensure!(
            matches!(ranks, 1 | 2)
                && rows > 0
                && head_rows > 0
                && head_rows <= rows
                && context > 0
                && context <= 262144
                && scratch > 0,
            "invalid LFM3 workspace geometry"
        );
        let bytes = |rows: usize, width: usize, element: usize| {
            rows.checked_mul(width)
                .and_then(|n| n.checked_mul(element))
                .context("LFM3 workspace extent overflow")
        };
        let (channels, heads, kv_heads) = (2048 / ranks, 16 / ranks, 4 / ranks);
        let h = bytes(rows, 2048, 2)?;
        let table = bytes(context, 64, 2)?;
        let i32s = bytes(rows, 1, 4)?;
        let i64s = bytes(rows, 1, 8)?;
        WeightArenaLayout::new(
            name,
            [
                ("hidden", h),
                ("norm", h),
                ("projection", bytes(rows, 3 * channels, 2)?),
                ("operator", bytes(rows, channels, 2)?),
                ("delta", h),
                ("gate", bytes(rows, heads, 2)?),
                (
                    "step",
                    bytes(rows, formats.sliding().record_bytes(kv_heads, 128), 1)?,
                ),
                ("scratch", scratch),
                ("expert_ids", i32s),
                ("probabilities", i32s),
                ("global_cos", table),
                ("global_sin", table),
                ("sliding_cos", table),
                ("sliding_sin", table),
                ("tokens", i32s),
                ("positions", i64s),
                ("full_slots", i64s),
                ("ring_slots", i64s),
                ("state_slots", i32s),
                ("first", i32s),
                ("pages", bytes(rows, context.div_ceil(64), 4)?),
                ("step_slots", i64s),
                ("logits", bytes(head_rows, 128000 / ranks, 2)?),
            ]
            .map(|(name, n)| (name.to_owned(), n)),
        )
    }

    pub fn new(
        stream: &Stream<'a>,
        lane: usize,
        ranks: usize,
        rows: usize,
        context: usize,
        head_rows: usize,
        formats: KvFormats,
        scratch: usize,
    ) -> Result<Self> {
        let layout = Self::layout(
            &format!("lfm3.workspace.gpu{}.lane{lane}", stream.device.id),
            ranks,
            rows,
            context,
            head_rows,
            formats,
            scratch,
        )?;
        let arena = DeviceArena::new(stream.device, layout, ArenaTag::workspace("lfm3/workspace"))?;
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
        stream.device.run(|| {
            for name in ORDERED_UPLOADS {
                let destination = plane(name)?;
                // SAFETY: the admitted arena and this stream outlive every ordered upload.
                unsafe {
                    stream
                        .device
                        .library
                        .reserve_h2d_ordered(destination, stream.raw)?;
                }
            }
            // SAFETY: these immutable constants occupy distinct admitted device planes. The ordered copies
            // finish consuming their temporary host inputs before returning.
            unsafe {
                stream
                    .device
                    .library
                    .cuda_zero_bytes_async(ids, ids.bytes, stream.raw)?;
                stream.device.library.copy_h2d_ordered(
                    probabilities,
                    &1f32.to_le_bytes().repeat(rows),
                    stream.raw,
                )?;
            }
            Ok(())
        })?;
        Ok(Self {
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
            _arena: arena,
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

    pub fn qkv(&self, rows: usize) -> Result<[B; 3]> {
        let q = rows * self.heads * 128 * 2;
        let kv = rows * self.kv_heads * 128 * 2;
        Ok([
            view(self.projection, 0, q)?,
            view(self.projection, q, kv)?,
            view(self.projection, q + kv, kv)?,
        ])
    }
}
