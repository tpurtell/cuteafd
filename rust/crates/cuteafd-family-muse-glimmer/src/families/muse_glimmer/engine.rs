//! A rank owns stable addresses for one lane. TP2 splits at the two
//! reductions per layer and the final vocabulary gather. Every rank is
//! submitted before a consumer waits, including during graph startup.
use super::{
    draft::GlimmerDraft,
    graphs::{Graphs, Key, SITE},
    weights::Weights,
};
use crate::shared::{
    decode_graph::{self, device::Cycle},
    memory::{
        device::{Allocation, Device, Event, Stream},
        Tag,
    },
    rht128::Rht128SignArena,
    speculation::dflash::TAP_ROWS,
};
use anyhow::{ensure, Result};
use cuteafd_core::GqaRowServingLayout as Format;
use cuteafd_ffi::{
    muse_glimmer::{Batch, Op, Row},
    CuteafdDeviceBuffer as Buffer,
};
use cuteafd_loader_muse_glimmer::families::muse_glimmer::{Config, KvLayout, Layer, MuseKvFormats};
use std::{ffi::c_void, ptr::null_mut, rc::Rc};

type Ptr = *mut c_void;

// MuseGlimmerTextRotaryEmbedding computes the power and reciprocal in
// separate CPU F32 operations. One ulp of device powf error is observable
// after multiplying by a long position. Full layers skip rotation entirely.
static INV_FREQ: std::sync::LazyLock<[f32; 64]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|i| 1.0 / Config::ROPE_THETA.powf((2 * i) as f32 / 128.0))
});

fn format_id(format: Format) -> i32 {
    match format {
        Format::Bf16 => 0,
        Format::Fp8 => 1,
        Format::I8 => 2,
        Format::I4 => 3,
        Format::I8I4 => 4,
        Format::I4m => 5,
        Format::I8I4m => 6,
        Format::I4mr => 7,
        Format::I8I4mr => 8,
    }
}

pub(super) fn view(b: Buffer, offset: usize, bytes: usize) -> Result<Buffer> {
    ensure!(
        offset <= b.bytes && bytes <= b.bytes - offset,
        "Glimmer view exceeds allocation"
    );
    Ok(Buffer {
        ptr: b.ptr.wrapping_byte_add(offset),
        bytes,
        ..b
    })
}

pub struct Kv<'a> {
    pub pool: Rc<Allocation<'a>>,
    pub staging: Option<Allocation<'a>>,
    signs: Rht128SignArena<'a>,
    pub rings: Allocation<'a>,
    pub layers: Vec<Buffer>,
    pub layout: KvLayout,
    pub formats: MuseKvFormats,
    pub pages: usize,
    pub slots: usize,
}

impl<'a> Kv<'a> {
    pub fn new(
        device: Device<'a>,
        cfg: &Config,
        ranks: usize,
        formats: MuseKvFormats,
        width: usize,
        pages: usize,
        slots: usize,
    ) -> Result<Self> {
        ensure!(
            pages > 0 && slots > 0,
            "Glimmer needs page and slot capacity"
        );
        let layout = KvLayout::new(cfg, ranks, formats, width as u64)?;
        let full = usize::try_from(
            layout
                .page_bytes
                .checked_mul(pages as u64)
                .ok_or_else(|| anyhow::anyhow!("pool overflow"))?,
        )?;
        let ring = usize::try_from(
            layout
                .ring
                .rows
                .checked_mul(layout.sliding_record_bytes)
                .and_then(|n| n.checked_mul(slots as u64))
                .ok_or_else(|| anyhow::anyhow!("ring overflow"))?,
        )?;
        let count = cfg
            .layer_types
            .iter()
            .filter(|&&k| k == Layer::FullAttention)
            .count();
        let bytes = |n: usize, k: usize| {
            n.checked_mul(k)
                .ok_or_else(|| anyhow::anyhow!("Glimmer KV overflow"))
        };
        let pool = Rc::new(Allocation::new(
            device,
            bytes(full, count)?,
            Tag::kv("glimmer/pool"),
        )?);
        let rings = Allocation::new(
            device,
            bytes(ring, cfg.num_hidden_layers - count)?,
            Tag::kv("glimmer/rings"),
        )?;
        let staging = layout
            .open_page
            .map(|segment| {
                Allocation::new(
                    device,
                    bytes(slots, segment.bytes())?,
                    Tag::kv("glimmer/open"),
                )
            })
            .transpose()?;
        let signs = Rht128SignArena::load(device, layout.signs.clone())?;
        let mut layers = Vec::new();
        let (mut a, mut b) = (0, 0);
        for &layer in &cfg.layer_types {
            layers.push(if layer == Layer::FullAttention {
                let v = view(pool.buffer, a, full)?;
                a += full;
                v
            } else {
                let v = view(rings.buffer, b, ring)?;
                b += ring;
                v
            });
        }
        Ok(Self {
            pool,
            rings,
            staging,
            signs,
            layers,
            layout,
            formats,
            pages,
            slots,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StepRow<'a> {
    pub token: u32,
    pub position: usize,
    pub slot: usize,
    pub pages: &'a [u32],
    /// One host-cached, normalized BF16 vision row.
    pub media: Option<&'a [u8]>,
}

fn metadata(
    input: &[StepRow<'_>],
    rank: usize,
    width: usize,
    slots: usize,
    pages: usize,
    context: usize,
    vocab: usize,
) -> Result<(Vec<Row>, Vec<u32>)> {
    ensure!(input.len() <= width && rank < 2, "invalid Glimmer step");
    let mut slots_seen = std::collections::BTreeMap::new();
    let mut table = Vec::new();
    let mut rows = vec![Row::PAD; width];
    for (dst, r) in rows.iter_mut().zip(input) {
        ensure!(
            (r.token as usize) < vocab
                && r.slot < slots
                && r.slot < u32::MAX as usize
                && r.position < context
                && r.pages.len() <= context.div_ceil(64)
                && r.position / 64 < r.pages.len(),
            "invalid Glimmer row"
        );
        let (offset, last, ids) = slots_seen.entry(r.slot).or_insert_with(|| {
            let start = table.len();
            table.extend_from_slice(r.pages);
            (start, None, r.pages)
        });
        ensure!(
            *ids == r.pages && last.is_none_or(|last: usize| last + 1 == r.position),
            "inconsistent Glimmer step positions or pages"
        );
        *last = Some(r.position);
        *dst = Row {
            token: r.token,
            position: r.position.try_into()?,
            slot: r.slot.try_into()?,
            page_offset: (*offset).try_into()?,
            media: std::ptr::null(),
        };
    }
    ensure!(
        table.iter().all(|&p| (p as usize) < pages),
        "Glimmer page out of range"
    );
    Ok((rows, table))
}

/// Relative ranges into one prefill strip and the physical page (if any)
/// to seal immediately after attending the range. A restored strip may
/// complete its first page with just one row.
fn page_pieces<'a>(
    rows: &'a [StepRow<'_>],
) -> impl Iterator<Item = (std::ops::Range<usize>, Option<(usize, u32)>)> + 'a {
    let start = rows[0].position;
    crate::shared::bms_seal::append_pieces(start..start + rows.len(), true).map(move |piece| {
        let end = piece.end - start;
        let seal = (piece.end % 64 == 0).then(|| {
            let last = &rows[end - 1];
            (last.slot, last.pages[last.position / 64])
        });
        (piece.start - start..end, seal)
    })
}

pub struct Rank<'a> {
    // Stream drops (and drains) first, then graphs, then their operands.
    pub stream: Rc<Stream<'a>>,
    graphs: Graphs<'a>,
    event: Event<'a>,
    pub kv: Rc<Kv<'a>>,
    weights: Rc<Weights<'a>>,
    work: Allocation<'a>,
    rows: Allocation<'a>,
    table: Allocation<'a>,
    partial: Allocation<'a>,
    gathered: Option<Allocation<'a>>,
    peer: Option<Allocation<'a>>,
    rank: usize,
    ranks: usize,
    width: usize,
    capacity: usize,
    context: usize,
    cfg: Rc<Config>,
}

impl<'a> Rank<'a> {
    pub fn new(
        device: Device<'a>,
        cfg: Rc<Config>,
        kv: Rc<Kv<'a>>,
        weights: Rc<Weights<'a>>,
        rank: usize,
        ranks: usize,
        context: usize,
        reserve: u64,
        prefill: usize,
    ) -> Result<Self> {
        let width = kv.layout.ring.step as usize;
        ensure!(
            rank < ranks
                && ranks == kv.layout.geometry.ranks.len()
                && context > 0
                && context <= cfg.max_position_embeddings,
            "invalid Glimmer rank geometry"
        );
        // The CUDA attention and RoPE tables specialize D=128, GQA 16:1.
        ensure!(
            matches!(ranks, 1 | 2)
                && cfg.head_dim == 128
                && cfg.num_key_value_heads == 2
                && cfg.num_attention_heads == 16 * cfg.num_key_value_heads
                && cfg.intermediate_size.is_multiple_of(ranks)
                && cfg.vocab_size.is_multiple_of(ranks),
            "invalid Glimmer kernel geometry"
        );
        let stream = Rc::new(Stream::new(device)?);
        let graphs = Graphs::new(&stream, reserve)?;
        let event = Event::new(device)?;
        let alloc = |bytes, name| Allocation::new(device, bytes, Tag::workspace(name));
        let capacity = width.max(prefill);
        let h = cfg.hidden_size;
        let work = alloc(
            2 * capacity * (3 * h + 2 * cfg.intermediate_size / ranks),
            "glimmer/lane",
        )?;
        let rows = alloc(capacity * size_of::<Row>(), "glimmer/rows")?;
        let table = alloc(kv.slots * context.div_ceil(64) * 4, "glimmer/pages")?;
        // TP reductions reuse the logits shard before vocabulary projection.
        let reduction = if ranks == 2 { capacity * h * 4 } else { 0 };
        let partial = alloc(
            reduction.max(width * cfg.vocab_size * 4 / ranks),
            "glimmer/logits",
        )?;
        let gathered = (ranks == 2 && rank == 0)
            .then(|| alloc(width * cfg.vocab_size * 4, "glimmer/gather"))
            .transpose()?;
        let peer = (ranks == 2)
            .then(|| alloc(capacity * h * 2, "glimmer/peer"))
            .transpose()?;
        // No pinned staging creation inside a live step or a peer wait.
        device.run(|| {
            // SAFETY: all upload destinations and this stream are owned by Rank.
            for dst in [
                rows.buffer,
                table.buffer,
                view(work.buffer, capacity * h * 2, capacity * h * 2)?,
            ] {
                unsafe {
                    device.library.reserve_h2d_ordered(dst, stream.raw)?;
                }
            }
            Ok(())
        })?;
        Ok(Self {
            stream,
            graphs,
            event,
            kv,
            weights,
            work,
            rows,
            table,
            partial,
            gathered,
            peer,
            rank,
            ranks,
            width,
            capacity,
            context,
            cfg,
        })
    }

    pub(super) fn upload(&self, input: &[StepRow<'_>], count: usize) -> Result<()> {
        ensure!(count <= self.capacity, "Glimmer upload exceeds lane");
        let (mut rows, table) = metadata(
            input,
            self.rank,
            count,
            self.kv.slots,
            self.kv.pages,
            self.context,
            self.cfg.vocab_size,
        )?;
        // The normalization plane is dead until after the embedding kernel.
        // Reuse it for the device-side contiguous media rows.
        let h = self.cfg.hidden_size;
        let plane = self.plane(h, h)?;
        let mut features = Vec::new();
        for (dst, src) in rows.iter_mut().zip(input) {
            if let Some(feature) = src.media {
                ensure!(feature.len() == 2 * h, "invalid Glimmer media row");
                dst.media = plane.ptr.wrapping_byte_add(features.len());
                features.extend_from_slice(feature);
            }
        }
        let d = self.stream.device;
        d.run(|| {
            // SAFETY: Row has no padding (four u32 and one pointer); ordered
            // uploads retain their own copy before these local vectors drop.
            unsafe {
                if !features.is_empty() {
                    d.library
                        .copy_h2d_reserved(plane, &features, self.stream.raw)?;
                }
                d.library.copy_h2d_reserved(
                    self.rows.buffer,
                    std::slice::from_raw_parts(rows.as_ptr().cast(), rows.len() * size_of::<Row>()),
                    self.stream.raw,
                )?;
                if !table.is_empty() {
                    d.library.copy_h2d_reserved(
                        self.table.buffer,
                        std::slice::from_raw_parts(table.as_ptr().cast(), table.len() * 4),
                        self.stream.raw,
                    )?;
                }
            }
            Ok(())
        })
    }

    fn plane(&self, start: usize, n: usize) -> Result<Buffer> {
        view(
            self.work.buffer,
            start * self.capacity * 2,
            n * self.capacity * 2,
        )
    }
    fn batch(&self, layer: usize) -> Result<Batch> {
        let c = &self.cfg;
        let sliding = c.layer_types[layer] == Layer::SlidingAttention;
        let signs = self.kv.signs.layer_ptrs(layer)?;
        let (staged, slot_elements) = match (&self.kv.staging, self.kv.layout.open_page) {
            (Some(arena), Some(segment)) if !sliding => {
                let ordinal = c.layer_types[..layer]
                    .iter()
                    .filter(|&&v| v == Layer::FullAttention)
                    .count();
                let bytes = segment.bytes() / segment.layers;
                (
                    view(arena.buffer, ordinal * bytes, bytes)?.ptr,
                    (segment.bytes() / 2) as u64,
                )
            }
            _ => (null_mut(), 0),
        };
        Ok(Batch {
            staged,
            slot_elements,
            k_signs: signs.k_signs.unwrap_or(0) as *const u32,
            v_signs: signs.v_signs.unwrap_or(0) as *const u32,
            rows: self.rows.buffer.ptr.cast(),
            pages: self.table.buffer.ptr.cast(),
            count: self.width as i32,
            kv_heads: (c.num_key_value_heads / self.ranks).try_into()?,
            hidden: c.hidden_size.try_into()?,
            local_intermediate: (c.intermediate_size / self.ranks).try_into()?,
            local_vocab: (c.vocab_size / self.ranks).try_into()?,
            ring: self.kv.layout.ring.rows as i32,
            window: if sliding { c.sliding_window as i32 } else { 0 },
            format: format_id(if sliding {
                self.kv.formats.sliding
            } else {
                self.kv.formats.full
            }),
            record_bytes: if sliding {
                self.kv.layout.sliding_record_bytes
            } else {
                self.kv.layout.record_bytes
            }
            .try_into()?,
            inv_freq: *INV_FREQ,
            eps: c.rms_norm_eps as f32,
            post_eps: c.post_norm_eps as f32,
            q_scale: c.qk_scale_factor as f32,
            multiplier: c.output_multiplier as f32,
            cap: c.final_logit_softcapping as f32,
        })
    }

    fn seal(&self, layer: usize, slot: usize, page: u32) -> Result<()> {
        let b = self.batch(layer)?;
        ensure!(
            !b.staged.is_null() && slot < self.kv.slots && (page as usize) < self.kv.pages,
            "invalid Glimmer seal"
        );
        let src = b
            .staged
            .wrapping_byte_add(slot * b.slot_elements as usize * 2);
        let bytes = self.kv.layout.page_bytes as usize;
        let dst = view(self.kv.layers[layer], page as usize * bytes, bytes)?;
        // SAFETY: validated private page and staged layer, both on the lane stream.
        unsafe {
            self.stream.device.library.glimmer_text(
                &b,
                Op::Seal,
                src,
                null_mut(),
                null_mut(),
                null_mut(),
                dst.ptr,
                self.stream.raw,
            )
        }
    }

    fn section(
        &self,
        key: Key,
        prefill: &[StepRow<'_>],
        heads: &[usize],
        draft: Option<&GlimmerDraft<'a>>,
        taps: &[(usize, usize, usize)],
    ) -> Result<()> {
        let lib = self.stream.device.library;
        let stream = self.stream.raw;
        let layer = match key {
            Key::Attention(i) | Key::FeedForward(i) => i,
            Key::Head => self.cfg.num_hidden_layers,
            Key::Whole => unreachable!(),
        };
        let count = if prefill.is_empty() {
            self.width
        } else {
            prefill.len()
        };
        let mut b = self.batch(layer.min(self.cfg.num_hidden_layers - 1))?;
        b.count = count.try_into()?;
        let h = self.cfg.hidden_size;
        let hidden = self.plane(0, h)?;
        let norm = self.plane(h, h)?;
        let delta = self.plane(2 * h, h)?;
        let run = |op, x: Ptr, w: Ptr, y: Ptr| {
            // SAFETY: internal section uses disjoint validated rank-local planes,
            // with in-place residual or activation only where the op requires it.
            unsafe { lib.glimmer_text(&b, op, x, w, y, null_mut(), null_mut(), stream) }
        };
        if key == Key::Attention(0) {
            run(
                Op::Embed,
                self.weights.tensor(
                    "model.language_model.embed_tokens.weight",
                    self.cfg.vocab_size * h,
                )?,
                null_mut(),
                hidden.ptr,
            )?;
        } else {
            let (idx, kind) = if matches!(key, Key::FeedForward(_)) {
                (layer, "attention")
            } else {
                (layer - 1, "feedforward")
            };
            let weight = self.weights.tensor(
                &format!("model.language_model.layers.{idx}.post_{kind}_layernorm.weight"),
                h,
            )?;
            let branch = if let Some(peer) = &self.peer {
                // At the TP boundary norm and delta form one FP32 partial.
                // The dead QKV/MLP planes hold the peer partial; this rank's
                // logits shard is free for the sum until the final head.
                let local = self.plane(h, 2 * h)?;
                let remote = self.plane(3 * h, 2 * h)?;
                let inputs = if self.rank == 0 {
                    [local, remote]
                } else {
                    [remote, local]
                };
                let projection = if kind == "attention" {
                    "self_attn.o_proj"
                } else {
                    "mlp.down_proj"
                };
                self.weights.reduce(
                    &format!("model.language_model.layers.{idx}.{projection}"),
                    count,
                    h,
                    inputs,
                    view(self.partial.buffer, 0, count * h * 4)?,
                    peer.buffer,
                    stream,
                )?;
                peer.buffer
            } else {
                delta
            };
            run(Op::PostAdd, branch.ptr, weight, hidden.ptr)?;
            // Layer `idx`'s true completed output exists immediately after its
            // deferred feedforward `Op::PostAdd` (start of Attention(idx+1) or Head).
            // Decode/verify always taps fixed `self.width` rows inside graph capture
            // (zero live-row dependence -> strict bitwise spec == decode invariance).
            if kind == "feedforward" && self.rank == 0 {
                if let Some(draft) = draft {
                    if prefill.is_empty() {
                        draft.tap(idx, hidden, 0, self.width, 0)?;
                    } else if !taps.is_empty() {
                        for &(first, n, to) in taps {
                            draft.tap(idx, hidden, first, n, to)?;
                        }
                    } else {
                        let n = count.min(TAP_ROWS);
                        draft.tap(idx, hidden, count - n, n, 0)?;
                    }
                }
            }
        }
        if key == Key::Head {
            if !prefill.is_empty() && heads.is_empty() {
                // Non-terminal prefill chunk invoked Head only to finalize/tap the
                // last target layer when `num_hidden_layers - 1` is tapped.
                return Ok(());
            }
            // Keep logits bounded by decode width. Packed requests select
            // one terminal hidden row each, in scheduler order.
            let (source, count) = if prefill.is_empty() {
                (hidden, count)
            } else {
                ensure!(
                    !heads.is_empty()
                        && heads.len() <= self.width
                        && heads.iter().all(|&i| i < count),
                    "invalid Glimmer head rows"
                );
                let bytes = h * 2;
                if heads.windows(2).all(|w| w[0] + 1 == w[1]) {
                    (
                        view(hidden, heads[0] * bytes, heads.len() * bytes)?,
                        heads.len(),
                    )
                } else {
                    let regions = heads
                        .iter()
                        .enumerate()
                        .map(|(dst, &src)| {
                            (
                                delta.ptr.wrapping_byte_add(dst * bytes),
                                hidden.ptr.wrapping_byte_add(src * bytes).cast_const(),
                                bytes as u64,
                            )
                        })
                        .collect::<Vec<_>>();
                    for copies in regions.chunks(64) {
                        // SAFETY: checked indices above, delta is dead after PostAdd.
                        unsafe { lib.sm_copy_regions(copies, stream)? };
                    }
                    (delta, heads.len())
                }
            };
            let mut head_batch = b;
            head_batch.count = count.try_into()?;
            let weight = self.weights.tensor("model.language_model.norm.weight", h)?;
            // SAFETY: selected hidden rows fit the norm plane and logits allocation.
            unsafe {
                lib.glimmer_text(
                    &head_batch,
                    Op::Final,
                    source.ptr,
                    weight,
                    norm.ptr,
                    null_mut(),
                    null_mut(),
                    stream,
                )?
            };
            self.weights.partial(
                "lm_head",
                count,
                norm,
                self.partial.buffer,
                h,
                self.cfg.vocab_size / self.ranks,
                false,
                stream,
            )?;
            // SAFETY: same shard and row extent as the head projection.
            return unsafe {
                lib.glimmer_text(
                    &head_batch,
                    Op::Logits,
                    self.partial.buffer.ptr,
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    null_mut(),
                    stream,
                )
            };
        }
        let prefix = format!("model.language_model.layers.{layer}");
        let name = if matches!(key, Key::Attention(_)) {
            "input"
        } else {
            "pre_feedforward"
        };
        run(
            Op::Pre,
            hidden.ptr,
            self.weights
                .tensor(&format!("{prefix}.{name}_layernorm.weight"), h)?,
            norm.ptr,
        )?;
        let is_prefill = !prefill.is_empty();
        let project = |stem: &str, x, y, k, n| {
            if n == h && self.ranks == 2 {
                return self.weights.partial(
                    &format!("{prefix}.{stem}_proj"),
                    count,
                    x,
                    self.plane(h, 2 * h)?,
                    k,
                    n,
                    is_prefill,
                    stream,
                );
            }
            self.weights.project(
                &format!("{prefix}.{stem}_proj"),
                count,
                x,
                y,
                k,
                n,
                is_prefill,
                stream,
            )
        };
        let start = 3 * h;
        if matches!(key, Key::Attention(_)) {
            let q = self.cfg.num_attention_heads / self.ranks * self.cfg.head_dim;
            let k = self.cfg.num_key_value_heads / self.ranks * self.cfg.head_dim;
            let query = self.plane(start, q)?;
            let key = self.plane(start + q, k)?;
            let value = self.plane(start + q + k, k)?;
            let gate = self.plane(start + q + 2 * k, q)?;
            for (name, out, n) in [
                ("self_attn.q", query, q),
                ("self_attn.k", key, k),
                ("self_attn.v", value, k),
                ("self_attn.gate", gate, q),
            ] {
                project(name, norm, out, h, n)?;
            }
            let attention = |start: usize, count: usize| {
                let mut part = b;
                part.rows = b.rows.wrapping_add(start);
                part.count = count.try_into()?;
                let offset = |buf: Buffer, n| buf.ptr.wrapping_byte_add(start * n * 2);
                // SAFETY: each piece is within the projected width. Positions
                // name private records, and gate becomes this piece's output.
                unsafe {
                    lib.glimmer_text(
                        &part,
                        Op::Attention,
                        offset(query, q),
                        offset(key, k),
                        offset(value, k),
                        offset(gate, q),
                        self.kv.layers[layer].ptr,
                        stream,
                    )
                }
            };
            if !b.staged.is_null() && !prefill.is_empty() {
                // A pack can contain different restored page offsets.
                let mut offset = 0;
                for member in prefill.chunk_by(|a, b| a.slot == b.slot) {
                    for (piece, seal) in page_pieces(member) {
                        attention(offset + piece.start, piece.len())?;
                        if let Some((slot, page)) = seal {
                            self.seal(layer, slot, page)?;
                        }
                    }
                    offset += member.len();
                }
            } else if b.window != 0 {
                // The append precedes attention on the same stream. No later
                // strip can overwrite an earlier query's visible window.
                for strip in sliding_strips(count, self.width) {
                    attention(strip.start, strip.len())?;
                }
            } else {
                attention(0, count)?;
            }
            project("self_attn.o", gate, delta, q, h)
        } else {
            let i = self.cfg.intermediate_size / self.ranks;
            let gate = self.plane(start, i)?;
            let up = self.plane(start + i, i)?;
            project("mlp.gate", norm, gate, h, i)?;
            project("mlp.up", norm, up, h, i)?;
            run(Op::SwiGlu, gate.ptr, up.ptr, null_mut())?;
            project("mlp.down", gate, delta, i, h)
        }
    }
}

fn sliding_strips(count: usize, width: usize) -> impl Iterator<Item = std::ops::Range<usize>> {
    (0..count)
        .step_by(width)
        .map(move |start| start..count.min(start + width))
}

fn sections(n: usize) -> impl Iterator<Item = Key> {
    (0..n)
        .flat_map(|l| [Key::Attention(l), Key::FeedForward(l)])
        .chain([Key::Head])
}

// Decode/verify graphs consume full-width reductions. Only the final gather
// can discard padding: metadata packs live rows first, and no graph reads
// the gathered buffer. Keep full-width first touch during startup.
fn exchange_rows(key: Key, cycle: Cycle, width: usize, rows: usize, heads: usize) -> usize {
    match (cycle, key) {
        (Cycle::Prefill, Key::Head) => heads,
        (Cycle::Prefill, _) | (Cycle::Decode | Cycle::Verify, Key::Head) => rows,
        _ => width,
    }
}

fn require_prewarm(
    rank: usize,
    world: usize,
    layers: usize,
    cached: impl Fn(&Key) -> bool,
) -> Result<()> {
    let check = |key: Key| {
        ensure!(
            cached(&key),
            "Glimmer graph prewarm missing {key:?} on rank {rank} after capture and drain"
        );
        Ok(())
    };
    if world == 1 {
        check(Key::Whole)
    } else {
        sections(layers).try_for_each(check)
    }
}

pub struct Engine<'a> {
    // Drop order is critical: `Engine::drop` drains all streams, then `ranks`
    // drops (destroying CUDA graphs referencing `draft.drafter.taps`), while
    // `draft` keeps cloned `Rc<Stream>` handles alive until `DflashDrafter`
    // and its TP2 `PeerExchange` drop afterwards.
    ranks: Vec<Rank<'a>>,
    draft: Option<Rc<GlimmerDraft<'a>>>,
}
impl<'a> Engine<'a> {
    pub fn new(ranks: Vec<Rank<'a>>) -> Result<Self> {
        Self::new_with_draft(ranks, None)
    }

    pub fn new_with_draft(
        ranks: Vec<Rank<'a>>,
        draft: Option<Rc<GlimmerDraft<'a>>>,
    ) -> Result<Self> {
        ensure!(
            (1..=2).contains(&ranks.len())
                && ranks.iter().enumerate().all(|(i, r)| r.rank == i
                    && r.ranks == ranks.len()
                    && r.width == ranks[0].width
                    && r.capacity == ranks[0].capacity
                    && r.context == ranks[0].context
                    && r.kv.pages == ranks[0].kv.pages
                    && r.kv.slots == ranks[0].kv.slots
                    && r.kv.formats == ranks[0].kv.formats),
            "mismatched Glimmer ranks"
        );
        if ranks.len() == 2 {
            for i in 0..2 {
                let d = ranks[i].stream.device;
                d.run(|| d.library.cuda_enable_peer(ranks[1 - i].stream.device.id))?;
            }
        }
        Ok(Self { ranks, draft })
    }

    pub fn draft(&self) -> Option<Rc<GlimmerDraft<'a>>> {
        self.draft.as_ref().map(Rc::clone)
    }

    pub(super) fn taps_last_layer(&self) -> bool {
        self.draft.as_ref().is_some_and(|d| d.taps_last_layer)
    }

    pub(super) fn embed_tokens_buffer(&self) -> Result<Buffer> {
        let r = &self.ranks[0];
        r.weights.buffer(
            "model.language_model.embed_tokens.weight",
            r.cfg.vocab_size * r.cfg.hidden_size,
        )
    }

    /// Maximum rows `project_draft_head` can project in one `lm_head` + `Op::Logits`
    /// launch without extra head scratch: bounded by the exported static head program's
    /// `capacity_rows` (`128` today -> 2 passes at 240 rows vs 4; `256+` -> 1 pass),
    /// `Op::Logits`'s `int32` element ceiling (`8192` rows / `(INT32_MAX - 255) / local_vocab`),
    /// and on TP2 the already-admitted `rank.partial` and `r1.plane(h, h)` capacities.
    fn draft_head_chunk_rows(
        ranks: usize,
        program_cap: usize,
        partial_bytes: usize,
        r1_capacity: usize,
        local_vocab: usize,
    ) -> usize {
        if local_vocab == 0 || program_cap == 0 {
            return 0;
        }
        let logits_op_cap = 8192usize.min((i32::MAX as usize - 255) / local_vocab);
        let cap = program_cap.min(logits_op_cap);
        if ranks == 1 {
            cap
        } else {
            let partial_rows = partial_bytes / (local_vocab * 4);
            cap.min(partial_rows).min(r1_capacity)
        }
    }

    pub(super) fn project_draft_head(
        &self,
        x: *const c_void,
        logits: *mut f32,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        let r0 = &self.ranks[0];
        ensure!(
            stream == r0.stream.raw,
            "Glimmer draft head launched on unexpected stream"
        );
        let h = r0.cfg.hidden_size;
        let vocab = r0.cfg.vocab_size;
        let local_vocab = vocab / self.ranks.len();
        let program_cap = r0.weights.f32_capacity(h, local_vocab)?;
        let (partial_bytes, r1_capacity) = if self.ranks.len() == 1 {
            (0, 0)
        } else {
            let min_partial = self
                .ranks
                .iter()
                .map(|r| r.partial.buffer.bytes)
                .min()
                .unwrap_or(0);
            (min_partial, self.ranks[1].capacity)
        };
        let chunk = Self::draft_head_chunk_rows(
            self.ranks.len(),
            program_cap,
            partial_bytes,
            r1_capacity,
            local_vocab,
        );
        ensure!(rows > 0 && chunk > 0, "invalid Glimmer draft head rows");
        for offset in (0..rows).step_by(chunk) {
            let n = chunk.min(rows - offset);
            let x_slice = Buffer {
                ptr: x.cast_mut().wrapping_byte_add(offset * h * 2),
                bytes: n * h * 2,
                device_id: r0.stream.device.id,
                flags: 0,
            };
            let logits_slice = Buffer {
                ptr: logits.cast::<c_void>().wrapping_byte_add(offset * vocab * 4),
                bytes: n * vocab * 4,
                device_id: r0.stream.device.id,
                flags: 0,
            };
            if self.ranks.len() == 1 {
                r0.stream.device.run(|| {
                    let mut head_batch = r0.batch(r0.cfg.num_hidden_layers - 1)?;
                    head_batch.count = n.try_into()?;
                    r0.weights.partial(
                        "lm_head",
                        n,
                        x_slice,
                        logits_slice,
                        h,
                        vocab,
                        false,
                        stream,
                    )?;
                    // SAFETY: logits_slice holds n * vocab FP32 values on rank 0's stream.
                    unsafe {
                        r0.stream.device.library.glimmer_text(
                            &head_batch,
                            Op::Logits,
                            logits_slice.ptr,
                            null_mut(),
                            null_mut(),
                            null_mut(),
                            null_mut(),
                            stream,
                        )
                    }
                })?;
            } else {
                let r1 = &self.ranks[1];
                let local_vocab = vocab / 2;
                let r1_in = r1.plane(h, h)?;
                r0.stream.device.run(|| {
                    // SAFETY: peer access is enabled; x_slice fits r1's norm plane (capacity >= width >= n).
                    unsafe {
                        r0.stream.device.library.sm_copy_regions(
                            &[(r1_in.ptr, x_slice.ptr.cast_const(), (n * h * 2) as u64)],
                            r0.stream.raw,
                        )
                    }
                })?;
                self.join()?;
                for (rank, input) in [(r0, x_slice), (r1, r1_in)] {
                    rank.stream.device.run(|| {
                        let mut head_batch = rank.batch(rank.cfg.num_hidden_layers - 1)?;
                        head_batch.count = n.try_into()?;
                        rank.weights.partial(
                            "lm_head",
                            n,
                            input,
                            rank.partial.buffer,
                            h,
                            local_vocab,
                            false,
                            rank.stream.raw,
                        )?;
                        // SAFETY: partial holds n * local_vocab FP32 values on rank's stream.
                        unsafe {
                            rank.stream.device.library.glimmer_text(
                                &head_batch,
                                Op::Logits,
                                rank.partial.buffer.ptr,
                                null_mut(),
                                null_mut(),
                                null_mut(),
                                null_mut(),
                                rank.stream.raw,
                            )
                        }
                    })?;
                }
                self.join()?;
                let half_bytes = local_vocab * 4;
                let mut regions = Vec::with_capacity(2 * n);
                for row in 0..n {
                    for rank in &self.ranks {
                        regions.push((
                            logits_slice
                                .ptr
                                .wrapping_byte_add((row * 2 + rank.rank) * half_bytes),
                            rank.partial
                                .buffer
                                .ptr
                                .wrapping_byte_add(row * half_bytes)
                                .cast_const(),
                            half_bytes as u64,
                        ));
                    }
                }
                r0.stream.device.run(|| {
                    for copies in regions.chunks(64) {
                        // SAFETY: peer mappings are enabled and both halves are joined above.
                        unsafe {
                            r0.stream.device.library.sm_copy_regions(copies, r0.stream.raw)?;
                        }
                    }
                    Ok(())
                })?;
                self.join()?;
            }
        }
        Ok(())
    }

    pub fn width(&self) -> usize {
        self.ranks[0].width
    }
    pub fn config(&self) -> &Config {
        &self.ranks[0].cfg
    }
    pub fn layers(&self) -> usize {
        self.config().num_hidden_layers
    }
    pub fn context(&self) -> usize {
        self.ranks[0].context
    }
    pub fn ranks(&self) -> &[Rank<'a>] {
        &self.ranks
    }
    pub fn logits(&self) -> Buffer {
        let r = &self.ranks[0];
        r.gathered.as_ref().unwrap_or(&r.partial).buffer
    }
    fn join(&self) -> Result<()> {
        for r in &self.ranks {
            // SAFETY: event and stream share the same owning device and live through drain.
            r.stream.device.run(|| unsafe {
                r.stream
                    .device
                    .library
                    .cuda_event_record(r.event.raw, r.stream.raw)
            })?;
        }
        for i in 0..2 {
            let s = &self.ranks[i].stream;
            // SAFETY: event recorded on peer above. Both streams and events live through drain.
            s.device.run(|| unsafe {
                s.device
                    .library
                    .cuda_stream_wait_event(s.raw, self.ranks[1 - i].event.raw)
            })?;
        }
        Ok(())
    }

    fn exchange(&mut self, key: Key, count: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.join()?;
        for (i, r) in self.ranks.iter().enumerate() {
            let d = r.stream.device;
            let other = &self.ranks[1 - i];
            let h = r.cfg.hidden_size;
            if key == Key::Head {
                if i != 0 {
                    continue;
                }
                let bytes = r.cfg.vocab_size * 4 / r.ranks;
                let mut regions = Vec::with_capacity(2 * count);
                for row in 0..count {
                    for rank in &self.ranks {
                        regions.push((
                            self.logits()
                                .ptr
                                .wrapping_byte_add((row * 2 + rank.rank) * bytes),
                            rank.partial
                                .buffer
                                .ptr
                                .wrapping_byte_add(row * bytes)
                                .cast_const(),
                            bytes as u64,
                        ));
                    }
                }
                for copies in regions.chunks(64) {
                    // SAFETY: peer mappings are enabled and both source shards
                    // are protected against overwrite between the two joins.
                    d.run(|| unsafe { d.library.sm_copy_regions(copies, r.stream.raw) })?;
                }
            } else {
                let src = other.plane(h, 2 * h)?;
                let dst = r.plane(3 * h, 2 * h)?;
                // SAFETY: same ordering as the vocabulary gather.
                d.run(|| unsafe {
                    d.library.sm_copy_regions(
                        &[(dst.ptr, src.ptr.cast_const(), (count * h * 4) as u64)],
                        r.stream.raw,
                    )
                })?;
            }
        }
        self.join()
    }

    /// # Safety
    /// The scheduler owns every page and slot and has joined prior users.
    pub unsafe fn enqueue(&mut self, input: &[StepRow<'_>], cycle: Cycle) -> Result<()> {
        ensure!(!input.is_empty(), "empty Glimmer batch");
        self.forward(input, cycle, matches!(cycle, Cycle::Decode | Cycle::Verify))
    }
    fn forward(&mut self, input: &[StepRow<'_>], cycle: Cycle, capture: bool) -> Result<()> {
        for rank in &self.ranks {
            rank.upload(input, rank.width)?;
        }
        let layers = self.ranks[0].cfg.num_hidden_layers;
        if self.ranks.len() == 1 {
            let r = &self.ranks[0];
            let draft = self.draft.as_deref();
            return r.stream.device.run(|| {
                r.graphs.run(&r.stream, cycle, capture, Key::Whole, || {
                    sections(layers).try_for_each(|key| r.section(key, &[], &[], draft, &[]))
                })
            });
        }
        for key in sections(layers) {
            self.dispatch(key, cycle, capture, input, &[], &[])?;
        }
        Ok(())
    }

    pub(super) fn dispatch(
        &mut self,
        key: Key,
        cycle: Cycle,
        capture: bool,
        input: &[StepRow<'_>],
        heads: &[usize],
        taps: &[(usize, usize, usize)],
    ) -> Result<()> {
        // Rank-local replay geometry must never depend on live decode rows.
        let prefill = if cycle == Cycle::Prefill { input } else { &[] };
        let draft = self.draft.as_deref();
        for r in &self.ranks {
            r.stream.device.run(|| {
                r.graphs.run(&r.stream, cycle, capture, key, || {
                    r.section(key, prefill, heads, draft, taps)
                })
            })?;
        }
        if self.ranks.len() == 2 {
            let count = exchange_rows(key, cycle, self.width(), input.len(), heads.len());
            self.exchange(key, count)?;
        }
        Ok(())
    }

    pub(super) fn seal_committed(&self, seals: &[crate::shared::bms_seal::BmsSeal]) -> Result<()> {
        for r in &self.ranks {
            r.stream.device.run(|| {
                for seal in seals {
                    ensure!(
                        seal.row == 0 && seal.start == crate::shared::bms_seal::FROM_STAGING,
                        "invalid Glimmer commit seal"
                    );
                    for (i, kind) in r.cfg.layer_types.iter().enumerate() {
                        if *kind == Layer::FullAttention {
                            r.seal(i, seal.slot.try_into()?, seal.unit)?;
                        }
                    }
                }
                Ok(())
            })?;
        }
        Ok(())
    }

    pub(super) fn require_decode_graphs_resident(&self) -> Result<usize> {
        // A capture refusal can fall back to eager execution. Check residency
        // after draining all ranks so early keys evicted during warmup or
        // runtime fail loudly too.
        for rank in &self.ranks {
            let bank = rank.graphs.0.borrow();
            require_prewarm(rank.rank, rank.ranks, rank.cfg.num_hidden_layers, |key| {
                bank.contains(key)
            })?;
        }
        Ok(if self.ranks.len() == 1 {
            1
        } else {
            2 * self.ranks[0].cfg.num_hidden_layers + 1
        })
    }

    pub fn prewarm(&mut self, decode_graphs: bool) -> Result<()> {
        // Eager first touch initializes lazy native bindings.
        // Padding doesn't read the page table or change the KV pool.
        self.forward(&[], Cycle::Other, false)?;
        self.finish()?;
        if decode_graphs && decode_graph::prewarm_enabled() {
            self.forward(&[], Cycle::Other, true)?;
            self.finish()?;
            self.require_decode_graphs_resident()?;
        }
        Ok(())
    }

    pub fn finish(&self) -> Result<()> {
        for r in &self.ranks {
            r.stream.drain()?;
        }
        self.observe()
    }
    pub(super) fn observe(&self) -> Result<()> {
        // SAFETY: called after scheduler selection has joined the rank streams,
        // or after the explicit startup drain.
        unsafe {
            decode_graph::device::observe_completed(self.ranks[0].stream.device.library, |visit| {
                for r in &self.ranks {
                    visit(
                        r.stream.device.id,
                        SITE,
                        false,
                        &mut *r.graphs.0.borrow_mut(),
                    )?;
                }
                Ok(())
            })
        }
    }
}

impl Drop for Engine<'_> {
    fn drop(&mut self) {
        // Even after partial submission, peer reads must retire before rank 0 drops.
        for r in &self.ranks {
            r.stream.drain_or_abort("Glimmer peer retirement");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn full_prefill_and_tail_preserve_sliding_history() -> Result<()> {
        use cuteafd_loader_muse_glimmer::families::muse_glimmer::GLIMMER_DEFAULT_KV;
        let cfg = Config::parse(&serde_json::from_str(include_str!(
            "../../../../cuteafd-loader-muse-glimmer/tests/4bc2b405-config.json"
        ))?)?;
        for width in [1, 16, 63, 64, 128] {
            let ring = KvLayout::new(&cfg, 2, GLIMMER_DEFAULT_KV, width)?.ring;
            assert_eq!(ring.step as usize, width as usize);
            let stride = ring.rows as usize;
            let mut records = vec![None; 2 * stride];
            let mut history = [Vec::new(), Vec::new()];
            // A full unit, then a packed tail. The member boundary falls
            // inside a strip and slot 0 continues through its second wrap.
            for members in [vec![(0usize, 4096)], vec![(1, 65), (0, 513)]] {
                let mut rows = Vec::new();
                for (slot, count) in members {
                    let start = history[slot].len();
                    rows.extend((start..start + count).map(|pos| (slot, pos)));
                }
                let mut next = 0;
                for strip in sliding_strips(rows.len(), ring.step as usize) {
                    assert_eq!(strip.start, next);
                    assert!((1..=ring.step as usize).contains(&strip.len()));
                    next = strip.end;
                    let queries = &rows[strip];
                    // text.cu appends the whole strip via record() before
                    // attend() reads each query's causal window.
                    for &(slot, pos) in queries {
                        records[slot * stride + pos % stride] = Some((slot, pos));
                        history[slot].push(Some((slot, pos)));
                    }
                    for &(slot, pos) in queries {
                        let expected = &history[slot][pos.saturating_sub(2047)..=pos];
                        let mut seen = 0;
                        for run in ring.visible((pos + 1) as u64) {
                            let start = slot * stride + run.slot as usize;
                            let len = run.rows as usize;
                            assert_eq!(
                                records[start..start + len],
                                expected[seen..seen + len],
                                "width={width} slot={slot} pos={pos}"
                            );
                            seen += len;
                        }
                        assert_eq!(seen, expected.len());
                    }
                }
                assert_eq!(next, rows.len());
            }
        }
        Ok(())
    }

    #[test]
    fn long_rope_matches_vendor_cpu() {
        use sha2::{Digest, Sha256};
        // Transformers modeling_muse_glimmer.py e69eb21d6efd, torch 2.14 CPU,
        // 4bc2b405 text config. Hash LE inv_freq and the first 64 (cos, sin)
        // BF16 pairs per position from MuseGlimmerTextRotaryEmbedding.forward.
        let mut frequencies = Sha256::new();
        for inv in *INV_FREQ {
            frequencies.update(inv.to_le_bytes());
        }
        assert_eq!(
            format!("{:x}", frequencies.finalize()),
            "dde15c31724177356ae954d6e11fb337e6fccef56e4520a905cac3f0d9885b34"
        );
        let mut pairs = Sha256::new();
        for position in [100000, 131071, 262143, 524287, 1048575] {
            for inv in *INV_FREQ {
                let angle = position as f32 * inv;
                for value in [angle.cos(), angle.sin()] {
                    let bits = value.to_bits();
                    let bf16 = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16;
                    pairs.update(bf16.to_le_bytes());
                }
            }
        }
        assert_eq!(
            format!("{:x}", pairs.finalize()),
            "bf05c47898a0eaddcaaf708202b4bd5ce0200baf13a8cd5f3015af12dc9240eb"
        );
    }

    #[test]
    fn decode_and_verify_share_metadata_and_do_not_write_padding() -> Result<()> {
        let pages = [3, 9, 10];
        let row = StepRow {
            token: 200000,
            position: 63,
            slot: 0,
            pages: &pages,
            media: None,
        };
        let many = (0..128)
            .map(|i| StepRow {
                position: 63 + i,
                ..row
            })
            .collect::<Vec<_>>();
        assert!(metadata(&[row], 0, 128, 1, 12, 192, 200000).is_err());
        let (full, table) = metadata(&many, 0, 128, 1, 12, 192, 200001)?;
        let (single, one) = metadata(&[row], 0, 128, 1, 12, 192, 200001)?;
        assert_eq!(table, one);
        assert_eq!(one, pages);
        assert_eq!(single[0].position, full[0].position);
        assert!(single[1..].iter().all(|r| r.slot == u32::MAX));
        assert_eq!(full[127].position, 190);
        assert!(metadata(&[row, row], 0, 128, 1, 12, 192, 200001).is_err());
        assert!(metadata(&[row], 0, 128, 1, 10, 192, 200001).is_err());
        Ok(())
    }
    #[test]
    fn restored_prefill_seals_after_last_open_query() {
        let pages = [11, 2, 25];
        let rows = (63..191)
            .map(|position| StepRow {
                token: 7,
                position,
                slot: 3,
                pages: &pages,
                media: None,
            })
            .collect::<Vec<_>>();
        assert_eq!(
            page_pieces(&rows).collect::<Vec<_>>(),
            vec![
                (0..1, Some((3, 11))),
                (1..65, Some((3, 2))),
                (65..128, None)
            ]
        );
        assert_eq!(
            page_pieces(&rows[1..65]).collect::<Vec<_>>(),
            vec![(0..64, Some((3, 2)))]
        );
    }

    #[test]
    fn interleaved_slots_wrap_without_overwriting_the_visible_window() -> Result<()> {
        for width in [64, 128] {
            let stride = 2048 + width;
            let pages = [
                (0..40).collect::<Vec<u32>>(),
                (40..80).collect::<Vec<u32>>(),
            ];
            let input = (0..width)
                .map(|i| StepRow {
                    token: 200000,
                    position: stride - 1 + i / 2,
                    slot: i % 2,
                    pages: &pages[i % 2],
                    media: None,
                })
                .collect::<Vec<_>>();
            let (rows, table) = metadata(&input, 1, width, 2, 80, 2560, 200001)?;
            let mut writes = std::collections::BTreeSet::new();
            for row in rows {
                let pos = row.position as usize;
                let slot = row.slot as usize;
                assert_eq!(
                    table[row.page_offset as usize + pos / 64],
                    pages[slot][pos / 64]
                );
                let addr = slot * stride + pos % stride;
                assert!(writes.insert(addr));
                assert!((stride - 1 - 2048..stride - 1).all(|p| p % stride != pos % stride));
            }
        }
        Ok(())
    }
    #[test]
    fn prewarm_requires_every_resident_decode_key() {
        require_prewarm(0, 1, 52, |k| *k == Key::Whole).unwrap();
        assert!(require_prewarm(0, 1, 52, |k| *k != Key::Whole).is_err());
        require_prewarm(1, 2, 52, |k| *k != Key::Whole).unwrap();
        for missing in sections(52) {
            let err = require_prewarm(1, 2, 52, |k| *k != missing).unwrap_err();
            assert!(err.to_string().contains(&format!("{missing:?} on rank 1")));
        }
    }

    #[test]
    fn tp2_gathers_only_live_logits_after_fixed_width_reductions() {
        for cycle in [Cycle::Decode, Cycle::Verify] {
            for live in [1, 17, 32, 33, 64] {
                for key in sections(52) {
                    let expected = if key == Key::Head { live } else { 64 };
                    assert_eq!(exchange_rows(key, cycle, 64, live, 0), expected);
                }
            }
        }
        assert_eq!(exchange_rows(Key::Head, Cycle::Other, 64, 0, 0), 64);
        assert_eq!(exchange_rows(Key::Head, Cycle::Prefill, 64, 4096, 3), 3);
        assert_eq!(
            exchange_rows(Key::FeedForward(0), Cycle::Prefill, 64, 4096, 3),
            4096
        );
    }

    #[test]
    fn sections_cover_all_reductions() {
        let keys = sections(52).collect::<Vec<_>>();
        assert_eq!(keys.len(), 105);
        assert_eq!(
            &keys[102..],
            &[Key::Attention(51), Key::FeedForward(51), Key::Head]
        );
    }

    #[test]
    fn draft_head_chunk_uses_admitted_program_and_partial_capacity() {
        // TP1: bounded by exported static head program capacity (128 today -> 2 passes at 240
        // rows vs 4 with width=64; 256+ -> 1 single pass for all 240/256 rows).
        assert_eq!(Engine::draft_head_chunk_rows(1, 128, 0, 0, 202_048), 128);
        assert_eq!(Engine::draft_head_chunk_rows(1, 256, 0, 0, 202_048), 256);
        assert_eq!(Engine::draft_head_chunk_rows(1, 4096, 0, 0, 202_048), 4096);
        // TP2 at serving prefill=4096: partial holds 4096 * 6656 * 4 = 109,051,904 bytes -> 269 rows
        // of local_vocab=101,024 FP32 logits with zero extra allocations.
        let serving_partial = 4096 * 6656 * 4;
        assert_eq!(
            Engine::draft_head_chunk_rows(2, 128, serving_partial, 4096, 101_024),
            128
        );
        assert_eq!(
            Engine::draft_head_chunk_rows(2, 256, serving_partial, 4096, 101_024),
            256
        );
        assert_eq!(
            Engine::draft_head_chunk_rows(2, 4096, serving_partial, 4096, 101_024),
            269
        );
        // Small prefill lane (e.g. width=64, prefill=64): gracefully stays within partial buffer.
        let small_partial = 64 * 101_024 * 4;
        assert_eq!(
            Engine::draft_head_chunk_rows(2, 256, small_partial, 64, 101_024),
            64
        );
        assert_eq!(Engine::draft_head_chunk_rows(1, 0, 0, 0, 202_048), 0);
    }
}
