//! A rank owns stable addresses for one lane. Attention, QK-norm/RoPE, SWA ring
//! commit, attention output gate, and BMS page sealing run through SparkInfer
//! Stage B AOT programs (`PROGRAMS.json`, `glimmer` / `glimmer2`); embedding,
//! RMSNorm / fused residual-norm, SwiGLU, and logit softcap stay in `text.cu`.
//! TP2 splits at the two reductions per layer and the final vocabulary gather.
//! Every rank is submitted before a consumer waits, including during graph startup.
use super::{
    draft::GlimmerDraft,
    graphs::{bucket_keys, expected_keys, keys_per_step, Graphs, Key, SITE},
    live_rows,
    programs::AttentionPrograms,
    weights::Weights,
};
use crate::shared::{
    bms_kernels::{self, CommitSeals, SealPlane, WaveSeals},
    bms_seal::{BmsSeal, PrefillSealer, FROM_STAGING},
    decode_graph::{self, device::Cycle},
    memory::{
        device::{Allocation, Device, Event, Stream},
        Tag,
    },
    rht128::Rht128SignArena,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    BmsStaging, GqaRowServingLayout as Format, KV_BMS_LAUNCH_ROWS_OWNER, KV_BMS_SEAL_LIST_OWNER,
};
use cuteafd_ffi::{
    muse_glimmer::{Batch, Op, Row},
    programs::{Programs, Scalar},
    CuteafdDeviceBuffer as Buffer, DecodeStepHeader, DecodeStepHeaderDeviceRef,
    DecodeStepStripeHeader,
};
use cuteafd_loader_muse_glimmer::{
    families::muse_glimmer::{
        attention_scratch_bytes, Config, KvLayout, Layer, MuseKvFormats, RankWorkspace,
        DECODE_MAX_SPLITS, PAGE_ROWS, ROPE_HALF_DIM, SWA_DECODE_MAX_SPLITS,
    },
    plan::admission,
};
use cuteafd_loader_placement::serving_capacity::decode_graph_key::decode_page_stride;
use std::{cell::RefCell, ffi::c_void, ops::Range, ptr::null_mut, rc::Rc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Stage {
    Attention(usize),
    FeedForward(usize),
    Head,
}

impl Stage {
    fn graph_key(self, layer_types: &[Layer], bucket_rows: usize, table_stride: usize) -> Key {
        match self {
            Self::Attention(layer) => {
                let stride = if layer_types[layer] == Layer::FullAttention {
                    table_stride
                } else {
                    0
                };
                Key::Attention(layer, bucket_rows, stride)
            }
            Self::FeedForward(layer) => Key::FeedForward(layer, bucket_rows),
            Self::Head => unreachable!("vocabulary head runs outside bucketed body graphs"),
        }
    }
}

type Ptr = *mut c_void;

// MuseGlimmerTextRotaryEmbedding computes the power and reciprocal in
// separate CPU F32 operations. One ulp of device powf error is observable
// after multiplying by a long position. Full layers skip rotation entirely.
static INV_FREQ: std::sync::LazyLock<[f32; ROPE_HALF_DIM]> = std::sync::LazyLock::new(|| {
    std::array::from_fn(|i| 1.0 / Config::ROPE_THETA.powf((2 * i) as f32 / 128.0))
});

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn fill_rope_cos_sin(input: &[StepRow<'_>], cos: &mut Vec<u16>, sin: &mut Vec<u16>) {
    cos.clear();
    sin.clear();
    cos.reserve(input.len() * ROPE_HALF_DIM);
    sin.reserve(input.len() * ROPE_HALF_DIM);
    for row in input {
        let pos = row.position as f32;
        for &inv in INV_FREQ.iter() {
            let angle = pos * inv;
            cos.push(f32_to_bf16_bits(angle.cos()));
            sin.push(f32_to_bf16_bits(angle.sin()));
        }
    }
}

fn as_bytes<T>(slice: &[T]) -> &[u8] {
    // SAFETY: caller only passes POD integer/Row slices without uninitialized padding.
    unsafe { std::slice::from_raw_parts(slice.as_ptr().cast(), std::mem::size_of_val(slice)) }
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

#[derive(Debug, Clone)]
struct PrefillMember {
    rows: Range<usize>,
    table_byte_offset: usize,
    table_bytes: usize,
}

#[derive(Debug)]
struct DecodeStepMeta {
    rows: Vec<Row>,
    positions: Vec<i64>,
    full_slots: Vec<i64>,
    ring_slots: Vec<i64>,
    step_slots: Vec<i64>,
    seq_first: Vec<i32>,
    staging_slots: Option<Vec<i32>>,
    table: Vec<i32>,
    table_stride: usize,
}

fn build_decode_meta(
    input: &[StepRow<'_>],
    bucket_rows: usize,
    slots: usize,
    pages: usize,
    context: usize,
    vocab: usize,
    ring_rows: usize,
    bms: bool,
) -> Result<DecodeStepMeta> {
    ensure!(input.len() <= bucket_rows, "invalid Glimmer decode step");
    let max_pages = context.div_ceil(PAGE_ROWS as usize);
    let max_used = input.iter().map(|r| r.pages.len()).max().unwrap_or(1);
    ensure!(max_used <= max_pages, "Glimmer page table exceeds context");
    let table_stride = decode_page_stride(max_used, pages.max(max_used), max_pages);

    let mut rows = vec![Row::PAD; bucket_rows];
    let mut positions = vec![-1i64; bucket_rows];
    let mut full_slots = vec![-1i64; bucket_rows];
    let mut ring_slots = vec![-1i64; bucket_rows];
    let mut step_slots = vec![-1i64; bucket_rows];
    let mut seq_first = vec![0i32; bucket_rows];
    let mut staging_slots = bms.then(|| vec![-1i32; bucket_rows]);
    let mut table = if input.is_empty() {
        Vec::new()
    } else {
        vec![-1i32; bucket_rows * table_stride]
    };

    let mut seen_slots = std::collections::BTreeSet::new();
    let mut row_idx = 0usize;
    for group in input.chunk_by(|a, b| a.slot == b.slot) {
        let slot = group[0].slot;
        ensure!(
            slot < slots && slot < u32::MAX as usize && seen_slots.insert(slot),
            "invalid or non-contiguous Glimmer decode slot {slot}"
        );
        let group_pages = group[0].pages;
        ensure!(
            group_pages.len() <= max_pages && group_pages.iter().all(|&p| (p as usize) < pages),
            "Glimmer page out of range"
        );
        let first_i32 = i32::try_from(row_idx)?;
        let ring_base = (slot * ring_rows) as i64;
        let slot_i32 = i32::try_from(slot)?;
        let mut prev_pos: Option<usize> = None;
        for r in group {
            ensure!(
                (r.token as usize) < vocab
                    && r.position < context
                    && r.pages == group_pages
                    && r.position / (PAGE_ROWS as usize) < group_pages.len()
                    && prev_pos.is_none_or(|p| p + 1 == r.position),
                "inconsistent Glimmer decode row"
            );
            prev_pos = Some(r.position);
            let page = group_pages[r.position / (PAGE_ROWS as usize)];
            rows[row_idx] = Row {
                token: r.token,
                slot: u32::try_from(slot)?,
                media: std::ptr::null(),
            };
            positions[row_idx] = i64::try_from(r.position)?;
            full_slots[row_idx] =
                i64::from(page) * (PAGE_ROWS as i64) + (r.position % (PAGE_ROWS as usize)) as i64;
            ring_slots[row_idx] = ring_base + (r.position % ring_rows) as i64;
            step_slots[row_idx] = i64::try_from(row_idx)?;
            seq_first[row_idx] = first_i32;
            if let Some(stg) = &mut staging_slots {
                stg[row_idx] = slot_i32;
            }
            let dst = &mut table[row_idx * table_stride..row_idx * table_stride + group_pages.len()];
            for (d, &p) in dst.iter_mut().zip(group_pages) {
                *d = i32::try_from(p)?;
            }
            row_idx += 1;
        }
    }
    Ok(DecodeStepMeta {
        rows,
        positions,
        full_slots,
        ring_slots,
        step_slots,
        seq_first,
        staging_slots,
        table,
        table_stride,
    })
}

struct PrefillStepMeta {
    rows: Vec<Row>,
    positions: Vec<i64>,
    full_slots: Vec<i64>,
    ring_slots: Vec<i64>,
    step_slots: Vec<i64>,
    seq_first: Vec<i32>,
    staging_slots: Option<Vec<i32>>,
    table: Vec<i32>,
    members: Vec<PrefillMember>,
    sealer: Option<PrefillSealer>,
}

fn build_prefill_meta(
    input: &[StepRow<'_>],
    call_ends: &[(usize, usize)],
    slots: usize,
    pages: usize,
    context: usize,
    vocab: usize,
    ring_rows: usize,
    bms: bool,
) -> Result<PrefillStepMeta> {
    let count = input.len();
    ensure!(count > 0, "empty Glimmer prefill unit");
    let max_pages = context.div_ceil(PAGE_ROWS as usize);
    let mut rows = Vec::with_capacity(count);
    let mut positions = Vec::with_capacity(count);
    let mut full_slots = Vec::with_capacity(count);
    let mut ring_slots = Vec::with_capacity(count);
    let mut step_slots = Vec::with_capacity(count);
    // Each prefill member executes sliced to its contiguous range, so within
    // the slice `seq_first` is identically 0.
    let seq_first = vec![0i32; count];
    let mut staging_slots = bms.then(|| Vec::with_capacity(count));
    let mut table = Vec::new();
    let mut members = Vec::new();
    let mut sealer = bms.then(PrefillSealer::default);
    let mut seen_slots = std::collections::BTreeSet::new();

    let mut member_idx = 0usize;
    let mut row_idx = 0usize;
    for group in input.chunk_by(|a, b| a.slot == b.slot) {
        let slot = group[0].slot;
        ensure!(
            slot < slots && slot < u32::MAX as usize && seen_slots.insert(slot),
            "invalid or non-contiguous Glimmer prefill slot {slot}"
        );
        let group_pages = group[0].pages;
        ensure!(
            group_pages.len() <= max_pages && group_pages.iter().all(|&p| (p as usize) < pages),
            "Glimmer prefill page out of range"
        );
        let start_row = row_idx;
        let start_pos = group[0].position;
        let end_pos = start_pos + group.len();
        let call_end = if bms {
            let &(end_slot, end) = call_ends
                .get(member_idx)
                .context("missing BMS prefill member call_end")?;
            ensure!(
                end_slot == slot && end_pos <= end,
                "Glimmer BMS prefill member {slot} ({start_pos}..{end_pos}) exceeds call_end {end}"
            );
            end
        } else {
            end_pos
        };
        let table_byte_offset = table.len() * 4;
        for &p in group_pages {
            table.push(i32::try_from(p)?);
        }
        let table_bytes = group_pages.len() * 4;
        let ring_base = (slot * ring_rows) as i64;
        let slot_i32 = i32::try_from(slot)?;
        let unit = start_pos..end_pos;
        let mut prev_pos: Option<usize> = None;
        for r in group {
            ensure!(
                (r.token as usize) < vocab
                    && r.position < context
                    && r.pages == group_pages
                    && r.position / (PAGE_ROWS as usize) < group_pages.len()
                    && prev_pos.is_none_or(|p| p + 1 == r.position),
                "inconsistent Glimmer prefill row"
            );
            prev_pos = Some(r.position);
            let page = group_pages[r.position / (PAGE_ROWS as usize)];
            rows.push(Row {
                token: r.token,
                slot: u32::try_from(slot)?,
                media: std::ptr::null(),
            });
            positions.push(i64::try_from(r.position)?);
            full_slots.push(
                i64::from(page) * (PAGE_ROWS as i64) + (r.position % (PAGE_ROWS as usize)) as i64,
            );
            ring_slots.push(ring_base + (r.position % ring_rows) as i64);
            step_slots.push(i64::try_from(row_idx)?);
            if let Some(stg) = &mut staging_slots {
                stg.push(
                    if cuteafd_core::prefill_stages(r.position, &unit, call_end) {
                        slot_i32
                    } else {
                        -1
                    },
                );
            }
            row_idx += 1;
        }
        if let Some(s) = &mut sealer {
            s.member(
                slot_i32,
                group_pages,
                PAGE_ROWS as usize,
                unit,
                call_end,
                start_row,
            )?;
        }
        members.push(PrefillMember {
            rows: start_row..row_idx,
            table_byte_offset,
            table_bytes,
        });
        member_idx += 1;
    }
    ensure!(
        !bms || member_idx == call_ends.len(),
        "Glimmer BMS prefill member count disagrees with call_ends"
    );
    Ok(PrefillStepMeta {
        rows,
        positions,
        full_slots,
        ring_slots,
        step_slots,
        seq_first,
        staging_slots,
        table,
        members,
        sealer,
    })
}

struct RankBms<'a> {
    launch_rows: Allocation<'a>,
    _seal_banks: Allocation<'a>,
    prefill_seal_bank: Buffer,
    commit_seal_bank: Buffer,
    staging_slots: Allocation<'a>,
    staging_layout: BmsStaging,
    staging_slot_stride: i64,
    full_layer_staging: Vec<Buffer>,
    full_layer_planes: Vec<Vec<SealPlane>>,
}

#[derive(Default)]
struct PrefillState {
    members: Vec<PrefillMember>,
    wave_seals: Option<WaveSeals>,
}

pub struct Rank<'a> {
    // Stream drops (and drains) first, then graphs, then their operands.
    pub stream: Rc<Stream<'a>>,
    graphs: Graphs<'a>,
    event: Event<'a>,
    pub kv: Rc<Kv<'a>>,
    weights: Rc<Weights<'a>>,
    attention: AttentionPrograms<'a>,
    work: Allocation<'a>,
    attn_scratch: Allocation<'a>,
    kv_step: Allocation<'a>,
    rope_cos: Allocation<'a>,
    rope_sin: Allocation<'a>,
    rows: Allocation<'a>,
    positions: Allocation<'a>,
    full_slots: Allocation<'a>,
    ring_slots: Allocation<'a>,
    step_slots: Allocation<'a>,
    seq_first: Allocation<'a>,
    table: Allocation<'a>,
    step_header: Allocation<'a>,
    bms: Option<RankBms<'a>>,
    partial: Allocation<'a>,
    gathered: Option<Allocation<'a>>,
    peer: Option<Allocation<'a>>,
    full_ordinals: Vec<Option<usize>>,
    prefill_state: RefCell<PrefillState>,
    rank: usize,
    ranks: usize,
    width: usize,
    capacity: usize,
    context: usize,
    cfg: Rc<Config>,
}

impl<'a> Rank<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        device: Device<'a>,
        cfg: Rc<Config>,
        kv: Rc<Kv<'a>>,
        weights: Rc<Weights<'a>>,
        programs: &'a Programs<'a>,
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
        ensure!(
            matches!(ranks, 1 | 2)
                && cfg.head_dim == 128
                && cfg.num_key_value_heads == 2
                && cfg.num_attention_heads == 16 * cfg.num_key_value_heads
                && cfg.intermediate_size.is_multiple_of(ranks)
                && cfg.vocab_size.is_multiple_of(ranks),
            "invalid Glimmer kernel geometry"
        );
        let capacity = width.max(prefill);
        let ws = RankWorkspace::new(&cfg, &kv.layout, ranks, width, capacity, kv.slots, context)?;
        let attention = AttentionPrograms::bind(
            device,
            programs,
            &cfg,
            ranks,
            &kv.layout,
            kv.formats,
            width,
            capacity,
        )?;
        let stream = Rc::new(Stream::new(device)?);
        let graphs = Graphs::new(&stream, reserve)?;
        let event = Event::new(device)?;
        let alloc = |bytes, name| Allocation::new(device, bytes, Tag::workspace(name));
        let h = cfg.hidden_size;
        let work = alloc(ws.lane_bytes, "glimmer/lane")?;
        let attn_scratch = alloc(ws.attn_scratch_bytes, "glimmer/attn-scratch")?;
        let kv_step = alloc(ws.kv_step_bytes, "glimmer/kv-step")?;
        let rope_cos = alloc(ws.rope_cos_bytes, "glimmer/rope-cos")?;
        let rope_sin = alloc(ws.rope_sin_bytes, "glimmer/rope-sin")?;
        let rows = alloc(ws.metadata_bytes, "glimmer/rows")?;
        let positions = alloc(ws.positions_bytes, "glimmer/positions")?;
        let full_slots = alloc(ws.full_slots_bytes, "glimmer/full-slots")?;
        let ring_slots = alloc(ws.ring_slots_bytes, "glimmer/ring-slots")?;
        let step_slots = alloc(ws.step_slots_bytes, "glimmer/step-slots")?;
        let seq_first = alloc(ws.seq_first_bytes, "glimmer/seq-first")?;
        let table = alloc(ws.pages_bytes, "glimmer/pages")?;
        let step_header = alloc(ws.step_header_bytes, "glimmer/step-header")?;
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

        let mut full_ordinals = Vec::with_capacity(cfg.num_hidden_layers);
        let mut ord = 0usize;
        for &kind in &cfg.layer_types {
            if kind == Layer::FullAttention {
                full_ordinals.push(Some(ord));
                ord += 1;
            } else {
                full_ordinals.push(None);
            }
        }

        let bms = match ws.bms {
            Some(bms_ws) => {
                let staging_arena = kv
                    .staging
                    .as_ref()
                    .context("Glimmer BMS rank missing open-page staging allocation")?;
                let seals = attention
                    .bms_seals
                    .as_ref()
                    .context("Glimmer BMS rank missing bound seal programs")?;
                let launch_rows = alloc(bms_ws.launch_rows_bytes, KV_BMS_LAUNCH_ROWS_OWNER)?;
                let seal_banks =
                    alloc(usize::try_from(bms_ws.seal_banks.bytes()?)?, KV_BMS_SEAL_LIST_OWNER)?;
                let prefill_bytes = usize::try_from(bms_ws.seal_banks.prefill_bytes)?;
                let commit_bytes = usize::try_from(bms_ws.seal_banks.commit_bytes)?;
                let prefill_seal_bank = view(seal_banks.buffer, 0, prefill_bytes)?;
                let commit_seal_bank = view(seal_banks.buffer, prefill_bytes, commit_bytes)?;
                let staging_slots =
                    alloc(bms_ws.staging_slots_bytes, "glimmer/bms-staging-slots")?;
                let staging_slot_stride = bms_kernels::staging_slot_stride(bms_ws.staging)?;
                let layer_bytes = bms_ws.staging.layer_bytes()?;
                let mut full_layer_staging = Vec::with_capacity(ord);
                let mut full_layer_planes = Vec::with_capacity(ord);
                for (layer_idx, &opt_ord) in full_ordinals.iter().enumerate() {
                    if let Some(full_ord) = opt_ord {
                        let stg_off = full_ord * layer_bytes;
                        // View spans from this layer's slot-0 offset to the end of staging
                        // so `slot * staging_slot_stride` addresses every slot cleanly.
                        let stg_buf = view(
                            staging_arena.buffer,
                            stg_off,
                            staging_arena.buffer.bytes - stg_off,
                        )?;
                        let planes = seals.owner.layer_planes(
                            stg_buf.ptr,
                            launch_rows.buffer.ptr,
                            &[kv.layers[layer_idx]],
                        )?;
                        full_layer_staging.push(stg_buf);
                        full_layer_planes.push(planes);
                    }
                }
                Some(RankBms {
                    launch_rows,
                    _seal_banks: seal_banks,
                    prefill_seal_bank,
                    commit_seal_bank,
                    staging_slots,
                    staging_layout: bms_ws.staging,
                    staging_slot_stride,
                    full_layer_staging,
                    full_layer_planes,
                })
            }
            None => None,
        };

        // Zero lane buffer once so padded rows in bucketed live-row steps never
        // carry uninitialized garbage, and reserve all pinned upload mirrors.
        device.run(|| {
            // SAFETY: all upload destinations and this stream are owned by Rank.
            unsafe {
                device
                    .library
                    .cuda_zero_bytes_async(work.buffer, work.buffer.bytes, stream.raw)?;
                for dst in [
                    rows.buffer,
                    view(work.buffer, 2 * capacity * h * 2, capacity * h * 2)?,
                    rope_cos.buffer,
                    rope_sin.buffer,
                    positions.buffer,
                    full_slots.buffer,
                    ring_slots.buffer,
                    step_slots.buffer,
                    seq_first.buffer,
                    table.buffer,
                    step_header.buffer,
                ] {
                    device.library.reserve_h2d_ordered(dst, stream.raw)?;
                }
                if let Some(bms) = &bms {
                    for dst in [
                        bms.prefill_seal_bank,
                        bms.commit_seal_bank,
                        bms.staging_slots.buffer,
                    ] {
                        device.library.reserve_h2d_ordered(dst, stream.raw)?;
                    }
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
            attention,
            work,
            attn_scratch,
            kv_step,
            rope_cos,
            rope_sin,
            rows,
            positions,
            full_slots,
            ring_slots,
            step_slots,
            seq_first,
            table,
            step_header,
            bms,
            partial,
            gathered,
            peer,
            full_ordinals,
            prefill_state: RefCell::new(PrefillState::default()),
            rank,
            ranks,
            width,
            capacity,
            context,
            cfg,
        })
    }

    pub(super) fn missing_live_programs(&self) -> Vec<String> {
        let mut missing = self.attention.missing_live().to_vec();
        missing.extend(self.weights.missing_live_programs().iter().cloned());
        missing.sort();
        missing.dedup();
        missing
    }

    fn initial_decode_stride(&self) -> usize {
        decode_page_stride(1, self.kv.pages, self.context.div_ceil(PAGE_ROWS as usize))
    }

    fn upload_decode(
        &self,
        input: &[StepRow<'_>],
        bucket_rows: usize,
        live_rows: usize,
        cycle: Cycle,
        write_header: bool,
    ) -> Result<usize> {
        ensure!(bucket_rows <= self.width, "Glimmer decode upload exceeds width");
        let mut meta = build_decode_meta(
            input,
            bucket_rows,
            self.kv.slots,
            self.kv.pages,
            self.context,
            self.cfg.vocab_size,
            self.kv.layout.ring.rows as usize,
            self.bms.is_some(),
        )?;
        let h = self.cfg.hidden_size;
        let plane = self.plane(2 * h, h)?;
        let mut features = Vec::new();
        for (dst, src) in meta.rows.iter_mut().zip(input) {
            if let Some(feature) = src.media {
                ensure!(feature.len() == 2 * h, "invalid Glimmer media row");
                dst.media = plane.ptr.wrapping_byte_add(features.len());
                features.extend_from_slice(feature);
            }
        }
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        if !input.is_empty() {
            fill_rope_cos_sin(input, &mut cos, &mut sin);
        }
        let header_bytes: Option<Vec<u8>> = if write_header {
            if self.width > 128 {
                Some(
                    DecodeStepStripeHeader::new(live_rows, bucket_rows, cycle == Cycle::Verify)?
                        .as_bytes()
                        .to_vec(),
                )
            } else {
                Some(
                    DecodeStepHeader::new(live_rows, bucket_rows, cycle == Cycle::Verify)?
                        .as_bytes()
                        .to_vec(),
                )
            }
        } else {
            None
        };
        let d = self.stream.device;
        d.run(|| {
            // SAFETY: all upload destinations were reserved at startup on this stream.
            unsafe {
                if !features.is_empty() {
                    d.library
                        .copy_h2d_reserved(plane, &features, self.stream.raw)?;
                }
                d.library
                    .copy_h2d_reserved(self.rows.buffer, as_bytes(&meta.rows), self.stream.raw)?;
                d.library.copy_h2d_reserved(
                    self.positions.buffer,
                    as_bytes(&meta.positions),
                    self.stream.raw,
                )?;
                d.library.copy_h2d_reserved(
                    self.full_slots.buffer,
                    as_bytes(&meta.full_slots),
                    self.stream.raw,
                )?;
                d.library.copy_h2d_reserved(
                    self.ring_slots.buffer,
                    as_bytes(&meta.ring_slots),
                    self.stream.raw,
                )?;
                d.library.copy_h2d_reserved(
                    self.step_slots.buffer,
                    as_bytes(&meta.step_slots),
                    self.stream.raw,
                )?;
                d.library.copy_h2d_reserved(
                    self.seq_first.buffer,
                    as_bytes(&meta.seq_first),
                    self.stream.raw,
                )?;
                if !meta.table.is_empty() {
                    d.library.copy_h2d_reserved(
                        self.table.buffer,
                        as_bytes(&meta.table),
                        self.stream.raw,
                    )?;
                }
                if !cos.is_empty() {
                    d.library.copy_h2d_reserved(
                        self.rope_cos.buffer,
                        as_bytes(&cos),
                        self.stream.raw,
                    )?;
                    d.library.copy_h2d_reserved(
                        self.rope_sin.buffer,
                        as_bytes(&sin),
                        self.stream.raw,
                    )?;
                }
                if let (Some(bms), Some(stg)) = (&self.bms, &meta.staging_slots) {
                    d.library.copy_h2d_reserved(
                        bms.staging_slots.buffer,
                        as_bytes(stg),
                        self.stream.raw,
                    )?;
                }
                if let Some(hdr) = &header_bytes {
                    d.library.copy_h2d_reserved(
                        self.step_header.buffer,
                        hdr,
                        self.stream.raw,
                    )?;
                }
            }
            Ok(())
        })?;
        Ok(meta.table_stride)
    }

    pub(super) fn upload_prefill(
        &self,
        input: &[StepRow<'_>],
        call_ends: &[(usize, usize)],
    ) -> Result<()> {
        ensure!(
            !input.is_empty() && input.len() <= self.capacity,
            "Glimmer prefill upload exceeds lane"
        );
        let mut meta = build_prefill_meta(
            input,
            call_ends,
            self.kv.slots,
            self.kv.pages,
            self.context,
            self.cfg.vocab_size,
            self.kv.layout.ring.rows as usize,
            self.bms.is_some(),
        )?;
        let h = self.cfg.hidden_size;
        let plane = self.plane(2 * h, h)?;
        let mut features = Vec::new();
        for (dst, src) in meta.rows.iter_mut().zip(input) {
            if let Some(feature) = src.media {
                ensure!(feature.len() == 2 * h, "invalid Glimmer media row");
                dst.media = plane.ptr.wrapping_byte_add(features.len());
                features.extend_from_slice(feature);
            }
        }
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        fill_rope_cos_sin(input, &mut cos, &mut sin);

        let prepared_seals = match (&self.bms, &meta.sealer) {
            (Some(bms), Some(sealer)) if !sealer.is_empty() => Some(WaveSeals::prepare(
                sealer,
                bms.prefill_seal_bank,
                self.kv.slots,
                self.kv.pages,
                input.len(),
            )?),
            _ => None,
        };

        let d = self.stream.device;
        d.run(|| {
            // SAFETY: all destinations were reserved at startup on this stream.
            unsafe {
                if !features.is_empty() {
                    d.library
                        .copy_h2d_reserved(plane, &features, self.stream.raw)?;
                }
                d.library
                    .copy_h2d_reserved(self.rows.buffer, as_bytes(&meta.rows), self.stream.raw)?;
                d.library.copy_h2d_reserved(
                    self.positions.buffer,
                    as_bytes(&meta.positions),
                    self.stream.raw,
                )?;
                d.library.copy_h2d_reserved(
                    self.full_slots.buffer,
                    as_bytes(&meta.full_slots),
                    self.stream.raw,
                )?;
                d.library.copy_h2d_reserved(
                    self.ring_slots.buffer,
                    as_bytes(&meta.ring_slots),
                    self.stream.raw,
                )?;
                d.library.copy_h2d_reserved(
                    self.step_slots.buffer,
                    as_bytes(&meta.step_slots),
                    self.stream.raw,
                )?;
                d.library.copy_h2d_reserved(
                    self.seq_first.buffer,
                    as_bytes(&meta.seq_first),
                    self.stream.raw,
                )?;
                if !meta.table.is_empty() {
                    d.library.copy_h2d_reserved(
                        self.table.buffer,
                        as_bytes(&meta.table),
                        self.stream.raw,
                    )?;
                }
                d.library.copy_h2d_reserved(
                    self.rope_cos.buffer,
                    as_bytes(&cos),
                    self.stream.raw,
                )?;
                d.library.copy_h2d_reserved(
                    self.rope_sin.buffer,
                    as_bytes(&sin),
                    self.stream.raw,
                )?;
                if let (Some(bms), Some(stg)) = (&self.bms, &meta.staging_slots) {
                    d.library.copy_h2d_reserved(
                        bms.staging_slots.buffer,
                        as_bytes(stg),
                        self.stream.raw,
                    )?;
                }
                if let (Some(bms), Some((_, bytes))) = (&self.bms, &prepared_seals) {
                    if !bytes.is_empty() {
                        d.library.copy_h2d_reserved(
                            bms.prefill_seal_bank,
                            bytes,
                            self.stream.raw,
                        )?;
                    }
                }
            }
            Ok(())
        })?;
        *self.prefill_state.borrow_mut() = PrefillState {
            members: meta.members,
            wave_seals: prepared_seals.map(|(w, _)| w),
        };
        Ok(())
    }

    fn plane(&self, start: usize, n: usize) -> Result<Buffer> {
        view(
            self.work.buffer,
            start * self.capacity * 2,
            n * self.capacity * 2,
        )
    }

    fn text_batch(&self, count: usize) -> Result<Batch> {
        let c = &self.cfg;
        Ok(Batch {
            rows: self.rows.buffer.ptr.cast(),
            count: count.try_into()?,
            hidden: c.hidden_size.try_into()?,
            local_intermediate: (c.intermediate_size / self.ranks).try_into()?,
            local_vocab: (c.vocab_size / self.ranks).try_into()?,
            eps: c.rms_norm_eps as f32,
            post_eps: c.post_norm_eps as f32,
            multiplier: c.output_multiplier as f32,
            cap: c.final_logit_softcapping as f32,
        })
    }

    fn sign_buffer(&self, ptr: u64, bytes: usize) -> Result<Buffer> {
        ensure!(
            ptr != 0 && bytes > 0,
            "Glimmer RHT-128 sign pointer is null or empty"
        );
        Ok(Buffer {
            ptr: ptr as Ptr,
            bytes,
            device_id: self.stream.device.id,
            flags: 0,
        })
    }

    fn seal_commit(&self, seals: &[BmsSeal]) -> Result<()> {
        if seals.is_empty() {
            return Ok(());
        }
        let bms = self
            .bms
            .as_ref()
            .context("Glimmer commit seal on non-BMS rank")?;
        let programs = self
            .attention
            .bms_seals
            .as_ref()
            .context("Glimmer commit seal missing bound seal programs")?;
        for s in seals {
            ensure!(
                s.row == 0 && s.start == FROM_STAGING,
                "invalid Glimmer commit seal"
            );
        }
        let (commit, bytes) =
            CommitSeals::prepare(seals, bms.commit_seal_bank, self.kv.slots, self.kv.pages)?;
        let d = self.stream.device;
        d.run(|| {
            // SAFETY: commit bank was reserved at startup and planes outlive stream work.
            unsafe {
                if !bytes.is_empty() {
                    d.library
                        .copy_h2d_reserved(bms.commit_seal_bank, &bytes, self.stream.raw)?;
                }
                commit.launch(
                    programs,
                    &bms.full_layer_planes,
                    bms.staging_slot_stride,
                    self.stream.raw,
                )
            }
        })
    }

    fn reduce_branch(
        &self,
        idx: usize,
        kind: &str,
        count: usize,
        delta: Buffer,
        step_header: Option<DecodeStepHeaderDeviceRef>,
    ) -> Result<Buffer> {
        let h = self.cfg.hidden_size;
        let stream = self.stream.raw;
        if let Some(peer) = &self.peer {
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
                step_header,
                stream,
            )?;
            Ok(peer.buffer)
        } else {
            Ok(delta)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_attention(
        &self,
        layer: usize,
        count: usize,
        is_prefill: bool,
        table_stride: usize,
        live_rows_ptr: Option<Ptr>,
        query: Buffer,
        key: Buffer,
        value: Buffer,
        gate: Buffer,
        attn_out: Buffer,
    ) -> Result<()> {
        let stream = self.stream.raw;
        let count_i32 = i32::try_from(count)?;
        let heads = self.cfg.num_attention_heads / self.ranks;
        let q_stride_bytes = heads * self.cfg.head_dim * 2;
        let swa_rec_bytes = usize::try_from(self.kv.layout.sliding_record_bytes)?;
        let is_full = self.cfg.layer_types[layer] == Layer::FullAttention;

        if is_full {
            let signs = self.kv.signs.layer_ptrs(layer)?;
            let full_ord = self.full_ordinals[layer]
                .context("full attention layer missing full ordinal")?;
            let is_rht = matches!(self.kv.formats.full, Format::I4mr | Format::I8I4mr);
            let rotates_k = matches!(self.kv.formats.full, Format::I4mr);

            // 1. Weightless D128 QK-norm (+3.87 Q scale, optional RHT-128) + full KV write.
            let mut qk_bufs = vec![
                query,
                key,
                value,
                self.positions.buffer,
                self.rope_cos.buffer,
                self.rope_sin.buffer,
                self.full_slots.buffer,
                query,
                self.kv.layers[layer],
            ];
            let mut qk_scalars = vec![Scalar::I32(count_i32)];
            if let Some(bms) = &self.bms {
                qk_bufs.extend([
                    bms.full_layer_staging[full_ord],
                    bms.staging_slots.buffer,
                    bms.launch_rows.buffer,
                ]);
                if rotates_k {
                    qk_bufs.push(self.sign_buffer(signs.require_k(layer)?, signs.k_bytes)?);
                }
                if is_rht {
                    qk_bufs.push(self.sign_buffer(signs.require_v(layer)?, signs.v_bytes)?);
                }
                qk_scalars.extend(bms_kernels::writer_scalars(bms.staging_layout, is_prefill)?);
            }
            // SAFETY: all buffers live on this rank's device through stream retirement;
            // in-place `q_out == q_raw` is warp-private per (row, head).
            unsafe {
                self.attention.launch_qk_norm_nope_full(
                    &qk_bufs,
                    &qk_scalars,
                    live_rows_ptr,
                    stream,
                )?;
            }

            // 2. Full causal attention (wrapped with BMS WaveSeals on prefill).
            let run_full_attn = || -> Result<()> {
                if is_prefill {
                    let state = self.prefill_state.borrow();
                    ensure!(!state.members.is_empty(), "Glimmer prefill missing members");
                    for member in &state.members {
                        let seg_rows = member.rows.len();
                        let q_seg =
                            view(query, member.rows.start * q_stride_bytes, seg_rows * q_stride_bytes)?;
                        let out_seg = view(
                            attn_out,
                            member.rows.start * q_stride_bytes,
                            seg_rows * q_stride_bytes,
                        )?;
                        let pos_seg = view(
                            self.positions.buffer,
                            member.rows.start * 8,
                            seg_rows * 8,
                        )?;
                        let tbl_seg =
                            view(self.table.buffer, member.table_byte_offset, member.table_bytes)?;
                        let mut bufs = vec![
                            q_seg,
                            self.kv.layers[layer],
                            pos_seg,
                            tbl_seg,
                            out_seg,
                            self.attn_scratch.buffer,
                        ];
                        if is_rht {
                            bufs.push(self.sign_buffer(signs.require_v(layer)?, signs.v_bytes)?);
                        }
                        // SAFETY: disjoint member slices and validated page table row (`table_stride = 0`).
                        unsafe {
                            self.attention.launch_attention_full_prefill(
                                &bufs,
                                i32::try_from(seg_rows)?,
                                0,
                                stream,
                            )?;
                        }
                    }
                    Ok(())
                } else {
                    let needed = attention_scratch_bytes(heads, count, DECODE_MAX_SPLITS)?;
                    ensure!(
                        self.attn_scratch.buffer.bytes >= needed,
                        "Glimmer attention scratch {} B below required {needed} B",
                        self.attn_scratch.buffer.bytes
                    );
                    let mut bufs = vec![
                        query,
                        self.kv.layers[layer],
                        self.positions.buffer,
                        self.table.buffer,
                        attn_out,
                        self.attn_scratch.buffer,
                    ];
                    if is_rht {
                        bufs.push(self.sign_buffer(signs.require_v(layer)?, signs.v_bytes)?);
                    }
                    // SAFETY: all operands and split-K scratch are validated for `count` rows.
                    unsafe {
                        self.attention.launch_attention_full_decode(
                            &bufs,
                            count_i32,
                            i32::try_from(table_stride)?,
                            live_rows_ptr,
                            stream,
                        )
                    }
                }
            };

            if is_prefill {
                let state = self.prefill_state.borrow();
                if let (Some(bms), Some(wave), Some(seals)) =
                    (&self.bms, &state.wave_seals, &self.attention.bms_seals)
                {
                    let planes = bms.full_layer_planes[full_ord].clone();
                    // SAFETY: `wave` bank bytes were uploaded in `upload_prefill` on this stream.
                    unsafe {
                        wave.around_attention(
                            seals,
                            planes,
                            bms.staging_slot_stride,
                            stream,
                            run_full_attn,
                        )?;
                    }
                } else {
                    run_full_attn()?;
                }
            } else {
                run_full_attn()?;
            }
        } else {
            // SWA layer: QK-norm + split-half RoPE (using step-local cos/sin indexed by step_slots) -> kv_step.
            let qk_bufs = [
                query,
                key,
                value,
                self.step_slots.buffer,
                self.rope_cos.buffer,
                self.rope_sin.buffer,
                self.step_slots.buffer,
                query,
                self.kv_step.buffer,
            ];
            // SAFETY: step_slots indexes [0..live) in rope_cos/rope_sin/kv_step and -1 for pad.
            unsafe {
                self.attention.launch_qk_norm_rope_swa(
                    &qk_bufs,
                    count_i32,
                    live_rows_ptr,
                    stream,
                )?;
            }

            if is_prefill {
                // Multi-token prefill CTA requires one contiguous sequence per launch.
                let state = self.prefill_state.borrow();
                ensure!(!state.members.is_empty(), "Glimmer SWA prefill missing members");
                for member in &state.members {
                    let seg_rows = member.rows.len();
                    let seg_i32 = i32::try_from(seg_rows)?;
                    let q_seg =
                        view(query, member.rows.start * q_stride_bytes, seg_rows * q_stride_bytes)?;
                    let out_seg = view(
                        attn_out,
                        member.rows.start * q_stride_bytes,
                        seg_rows * q_stride_bytes,
                    )?;
                    let kv_seg = view(
                        self.kv_step.buffer,
                        member.rows.start * swa_rec_bytes,
                        seg_rows * swa_rec_bytes,
                    )?;
                    let pos_seg =
                        view(self.positions.buffer, member.rows.start * 8, seg_rows * 8)?;
                    let ring_seg =
                        view(self.ring_slots.buffer, member.rows.start * 8, seg_rows * 8)?;
                    let first_seg =
                        view(self.seq_first.buffer, member.rows.start * 4, seg_rows * 4)?;
                    // SAFETY: member slices cover one contiguous sequence; ring commit follows attention.
                    unsafe {
                        self.attention.launch_attention_swa_prefill(
                            &[
                                q_seg,
                                kv_seg,
                                self.kv.layers[layer],
                                pos_seg,
                                ring_seg,
                                first_seg,
                                out_seg,
                                self.attn_scratch.buffer,
                            ],
                            seg_i32,
                            stream,
                        )?;
                        self.attention.launch_swa_commit(
                            &[kv_seg, self.kv.layers[layer], ring_seg, first_seg],
                            seg_i32,
                            None,
                            stream,
                        )?;
                    }
                }
            } else {
                let needed = attention_scratch_bytes(heads, count, SWA_DECODE_MAX_SPLITS)?;
                ensure!(
                    self.attn_scratch.buffer.bytes >= needed,
                    "Glimmer SWA scratch {} B below required {needed} B",
                    self.attn_scratch.buffer.bytes
                );
                // SAFETY: decode CTA uses tokens=1; handles multi-sequence batches via seq_first.
                unsafe {
                    self.attention.launch_attention_swa_decode(
                        &[
                            query,
                            self.kv_step.buffer,
                            self.kv.layers[layer],
                            self.positions.buffer,
                            self.ring_slots.buffer,
                            self.seq_first.buffer,
                            attn_out,
                            self.attn_scratch.buffer,
                        ],
                        count_i32,
                        live_rows_ptr,
                        stream,
                    )?;
                    self.attention.launch_swa_commit(
                        &[
                            self.kv_step.buffer,
                            self.kv.layers[layer],
                            self.ring_slots.buffer,
                            self.seq_first.buffer,
                        ],
                        count_i32,
                        live_rows_ptr,
                        stream,
                    )?;
                }
            }
        }

        // 3. Elementwise BF16 sigmoid attention output gate (`gate = attn_out * sigmoid(gate)`).
        // SAFETY: `_AttnGate` reads both inputs into registers before writing `gate` in-place.
        unsafe {
            self.attention
                .launch_attn_gate(&[attn_out, gate, gate], count_i32, live_rows_ptr, stream)
        }
    }

    fn emit_rank0_tap(
        &self,
        draft: Option<&GlimmerDraft<'a>>,
        completed_layer: usize,
        hidden: Buffer,
        count: usize,
        is_prefill: bool,
        taps: &[(usize, usize, usize)],
    ) -> Result<()> {
        emit_rank0_tap_into(self.rank, draft, completed_layer, hidden, count, is_prefill, taps)
    }

    #[allow(clippy::too_many_arguments)]
    fn section(
        &self,
        stage: Stage,
        count: usize,
        is_prefill: bool,
        table_stride: usize,
        live_rows_ptr: Option<Ptr>,
        heads: &[usize],
        head_dst_row: usize,
        fuse_final: bool,
        draft: Option<&GlimmerDraft<'a>>,
        taps: &[(usize, usize, usize)],
    ) -> Result<()> {
        let lib = self.stream.device.library;
        let stream = self.stream.raw;
        let layers = self.cfg.num_hidden_layers;
        let layer = match stage {
            Stage::Attention(i) | Stage::FeedForward(i) => i,
            Stage::Head => layers,
        };
        let b = self.text_batch(count)?;
        let h = self.cfg.hidden_size;
        let hidden = self.plane(0, h)?;
        let norm = self.plane(h, h)?;
        let delta = self.plane(2 * h, h)?;
        let run = |op, x: Ptr, w: Ptr, y: Ptr, gate: Ptr, pool: Ptr| {
            // SAFETY: internal section uses disjoint validated rank-local planes,
            // with in-place residual or activation only where the op requires it.
            unsafe { lib.glimmer_text(&b, op, x, w, y, gate, pool, stream) }
        };
        let step_header = live_rows_ptr
            .map(|_| DecodeStepHeaderDeviceRef::from_buffer(self.step_header.buffer))
            .transpose()?;
        if stage == Stage::Head {
            let last = layers - 1;
            let weight = self.weights.tensor(
                &format!("model.language_model.layers.{last}.post_feedforward_layernorm.weight"),
                h,
            )?;
            let branch = self.reduce_branch(last, "feedforward", count, delta, None)?;
            run(
                Op::PostAdd,
                branch.ptr,
                weight,
                hidden.ptr,
                null_mut(),
                null_mut(),
            )?;
            self.emit_rank0_tap(draft, last, hidden, count, is_prefill, taps)?;
            if is_prefill && heads.is_empty() {
                // Non-terminal prefill unit invoked Head solely to finalize/tap the
                // last target layer when `num_hidden_layers - 1` is tapped.
                return Ok(());
            }
            ensure!(
                !heads.is_empty()
                    && head_dst_row + heads.len() <= self.width
                    && heads.iter().all(|&i| i < count),
                "invalid Glimmer head rows"
            );
            let bytes = h * 2;
            let source = if heads.windows(2).all(|w| w[0] + 1 == w[1]) {
                view(hidden, heads[0] * bytes, heads.len() * bytes)?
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
                delta
            };
            let head_rows = heads.len();
            let head_batch = self.text_batch(head_rows)?;
            let final_w = self.weights.tensor("model.language_model.norm.weight", h)?;
            // SAFETY: selected hidden rows fit the norm plane and logits allocation.
            unsafe {
                lib.glimmer_text(
                    &head_batch,
                    Op::Final,
                    source.ptr,
                    final_w,
                    norm.ptr,
                    null_mut(),
                    null_mut(),
                    stream,
                )?
            };
            let local_vocab = self.cfg.vocab_size / self.ranks;
            let program_cap = self.weights.f32_capacity(h, local_vocab)?;
            let logits_op_cap = 8192usize.min((i32::MAX as usize - 255) / local_vocab);
            let chunk_cap = program_cap.min(logits_op_cap);
            ensure!(chunk_cap > 0, "Glimmer lm_head capacity is zero");
            for first in (0..head_rows).step_by(chunk_cap) {
                let chunk_rows = chunk_cap.min(head_rows - first);
                let norm_chunk = view(norm, first * h * 2, chunk_rows * h * 2)?;
                let logits_dst = view(
                    self.partial.buffer,
                    (head_dst_row + first) * local_vocab * 4,
                    chunk_rows * local_vocab * 4,
                )?;
                self.weights.partial(
                    "lm_head",
                    chunk_rows,
                    norm_chunk,
                    logits_dst,
                    h,
                    local_vocab,
                    false,
                    None,
                    stream,
                )?;
                let chunk_batch = self.text_batch(chunk_rows)?;
                // SAFETY: same shard and row extent as the head projection chunk.
                unsafe {
                    lib.glimmer_text(
                        &chunk_batch,
                        Op::Logits,
                        logits_dst.ptr,
                        null_mut(),
                        null_mut(),
                        null_mut(),
                        null_mut(),
                        stream,
                    )?;
                }
            }
            return Ok(());
        }
        let prefix = format!("model.language_model.layers.{layer}");
        if stage == Stage::Attention(0) {
            run(
                Op::EmbedPre,
                self.weights.tensor(
                    "model.language_model.embed_tokens.weight",
                    self.cfg.vocab_size * h,
                )?,
                self.weights
                    .tensor(&format!("{prefix}.input_layernorm.weight"), h)?,
                hidden.ptr,
                norm.ptr,
                null_mut(),
            )?;
        } else {
            let (idx, kind, next_name) = if matches!(stage, Stage::FeedForward(_)) {
                (layer, "attention", "pre_feedforward")
            } else {
                (layer - 1, "feedforward", "input")
            };
            let post_w = self.weights.tensor(
                &format!("model.language_model.layers.{idx}.post_{kind}_layernorm.weight"),
                h,
            )?;
            let next_w = self
                .weights
                .tensor(&format!("{prefix}.{next_name}_layernorm.weight"), h)?;
            let branch = self.reduce_branch(idx, kind, count, delta, step_header)?;
            execute_post_add_pre_and_tap(
                stage,
                self.rank,
                branch,
                post_w,
                hidden,
                next_w,
                norm,
                count,
                is_prefill,
                draft,
                taps,
                run,
            )?;
        }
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
                    step_header,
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
                step_header,
                stream,
            )
        };
        let start = 3 * h;
        if matches!(stage, Stage::Attention(_)) {
            let q = self.cfg.num_attention_heads / self.ranks * self.cfg.head_dim;
            let k = self.cfg.num_key_value_heads / self.ranks * self.cfg.head_dim;
            let query = self.plane(start, q)?;
            let key = self.plane(start + q, k)?;
            let value = self.plane(start + q + k, k)?;
            let gate = self.plane(start + q + 2 * k, q)?;
            let attn_out = self.plane(start + 2 * q + 2 * k, q)?;
            if is_prefill || !self.weights.project_attention_stack(
                &prefix, count, norm, [query, key, value, gate], step_header, stream,
            )? {
                for (name, out, n) in [
                    ("self_attn.q", query, q),
                    ("self_attn.k", key, k),
                    ("self_attn.v", value, k),
                    ("self_attn.gate", gate, q),
                ] {
                    project(name, norm, out, h, n)?;
                }
            }
            self.launch_attention(
                layer,
                count,
                is_prefill,
                table_stride,
                live_rows_ptr,
                query,
                key,
                value,
                gate,
                attn_out,
            )?;
            project("self_attn.o", gate, delta, q, h)
        } else {
            let i = self.cfg.intermediate_size / self.ranks;
            let gate = self.plane(start, i)?;
            let up = self.plane(start + i, i)?;
            project("mlp.gate", norm, gate, h, i)?;
            project("mlp.up", norm, up, h, i)?;
            run(
                Op::SwiGlu,
                gate.ptr,
                up.ptr,
                null_mut(),
                null_mut(),
                null_mut(),
            )?;
            project("mlp.down", gate, delta, i, h)?;
            if let Some(completed_layer) =
                tap_layer_after_fused_final(stage, layers, self.ranks, fuse_final)
            {
                let post_w = self.weights.tensor(
                    &format!("{prefix}.post_feedforward_layernorm.weight"),
                    h,
                )?;
                let final_w = self.weights.tensor("model.language_model.norm.weight", h)?;
                run(
                    Op::PostAddFinal,
                    delta.ptr,
                    post_w,
                    hidden.ptr,
                    final_w,
                    norm.ptr,
                )?;
                self.emit_rank0_tap(draft, completed_layer, hidden, count, is_prefill, taps)?;
            }
            Ok(())
        }
    }

    fn head_live(&self, live_rows: usize, draft: Option<&GlimmerDraft<'a>>) -> Result<()> {
        ensure!(
            live_rows > 0 && live_rows <= self.width,
            "invalid Glimmer live head rows {live_rows} (width={})",
            self.width
        );
        let lib = self.stream.device.library;
        let stream = self.stream.raw;
        let last = self.cfg.num_hidden_layers - 1;
        let b = self.text_batch(live_rows)?;
        let h = self.cfg.hidden_size;
        let hidden = self.plane(0, h)?;
        let norm = self.plane(h, h)?;
        let delta = self.plane(2 * h, h)?;
        if let Some(completed_layer) =
            tap_layer_in_head_live(self.cfg.num_hidden_layers, self.peer.is_some())
        {
            let branch = self.reduce_branch(last, "feedforward", live_rows, delta, None)?;
            let post_w = self.weights.tensor(
                &format!("model.language_model.layers.{last}.post_feedforward_layernorm.weight"),
                h,
            )?;
            let final_w = self.weights.tensor("model.language_model.norm.weight", h)?;
            // SAFETY: branch (peer), hidden (plane 0), and norm (plane 1) are disjoint.
            unsafe {
                lib.glimmer_text(
                    &b,
                    Op::PostAddFinal,
                    branch.ptr,
                    post_w,
                    hidden.ptr,
                    final_w,
                    norm.ptr,
                    stream,
                )?
            };
            self.emit_rank0_tap(draft, completed_layer, hidden, live_rows, false, &[])?;
        }
        self.weights.partial(
            "lm_head",
            live_rows,
            norm,
            self.partial.buffer,
            h,
            self.cfg.vocab_size / self.ranks,
            false,
            None,
            stream,
        )?;
        // SAFETY: partial holds [live_rows, local_vocab] F32 logits on this stream.
        unsafe {
            lib.glimmer_text(
                &b,
                Op::Logits,
                self.partial.buffer.ptr,
                null_mut(),
                null_mut(),
                null_mut(),
                null_mut(),
                stream,
            )
        }
    }

    pub(super) fn route_thresholds(&self, max_rows: usize) -> Result<(Vec<usize>, Vec<usize>)> {
        self.weights.route_thresholds(max_rows)
    }
}

trait DraftTapSink {
    fn tap(
        &self,
        layer: usize,
        source: Buffer,
        first: usize,
        rows: usize,
        to: usize,
    ) -> Result<()>;
}

impl DraftTapSink for GlimmerDraft<'_> {
    fn tap(
        &self,
        layer: usize,
        source: Buffer,
        first: usize,
        rows: usize,
        to: usize,
    ) -> Result<()> {
        GlimmerDraft::tap(self, layer, source, first, rows, to)
    }
}

fn emit_rank0_tap_into<D: DraftTapSink>(
    rank: usize,
    draft: Option<&D>,
    completed_layer: usize,
    hidden: Buffer,
    count: usize,
    is_prefill: bool,
    taps: &[(usize, usize, usize)],
) -> Result<()> {
    if rank != 0 {
        return Ok(());
    }
    let Some(draft) = draft else {
        return Ok(());
    };
    if !is_prefill {
        // Decode / verify / score_eager: capture `count` rows (`bucket_rows`
        // inside bucketed CUDA graphs, `live_rows` in eager `score_eager`,
        // `self.width` when unbucketed) — never unconditionally `self.width`.
        draft.tap(completed_layer, hidden, 0, count, 0)?;
    } else {
        // Prefill (single-unit, multi-unit BMS, or packed): each tuple is
        // already projected onto this unit's rows with call-relative tap offset.
        for &(first, n, to) in taps {
            draft.tap(completed_layer, hidden, first, n, to)?;
        }
    }
    Ok(())
}

/// Production `Op::PostAddPre` + immediate rank-0 drafter tap execution shared by `Rank::section`.
#[allow(clippy::too_many_arguments)]
fn execute_post_add_pre_and_tap<D: DraftTapSink>(
    stage: Stage,
    rank: usize,
    branch: Buffer,
    post_w: Ptr,
    hidden: Buffer,
    next_w: Ptr,
    norm: Buffer,
    count: usize,
    is_prefill: bool,
    draft: Option<&D>,
    taps: &[(usize, usize, usize)],
    mut run_op: impl FnMut(Op, Ptr, Ptr, Ptr, Ptr, Ptr) -> Result<()>,
) -> Result<()> {
    run_op(
        Op::PostAddPre,
        branch.ptr,
        post_w,
        hidden.ptr,
        next_w,
        norm.ptr,
    )?;
    // Layer `layer - 1`'s true completed output now sits in `hidden` (before
    // the fused `input_layernorm` written into `norm`). Tap `layer - 1` here.
    if let Some(completed_layer) = tap_layer_after_post_add_pre(stage) {
        emit_rank0_tap_into(rank, draft, completed_layer, hidden, count, is_prefill, taps)?;
    }
    Ok(())
}

fn tap_layer_after_post_add_pre(stage: Stage) -> Option<usize> {
    match stage {
        Stage::Attention(layer) if layer > 0 => Some(layer - 1),
        _ => None,
    }
}

fn tap_layer_after_fused_final(
    stage: Stage,
    layers: usize,
    ranks: usize,
    fuse_final: bool,
) -> Option<usize> {
    match stage {
        Stage::FeedForward(layer) if fuse_final && ranks == 1 && layer + 1 == layers => Some(layer),
        _ => None,
    }
}

fn tap_layer_in_head_live(layers: usize, has_peer: bool) -> Option<usize> {
    has_peer.then_some(layers - 1)
}

fn body_stages(n: usize) -> impl Iterator<Item = Stage> {
    (0..n).flat_map(|l| [Stage::Attention(l), Stage::FeedForward(l)])
}

fn exchange_rows(
    stage: Stage,
    cycle: Cycle,
    layers: usize,
    bucket_rows: usize,
    live_rows: usize,
    heads: usize,
) -> usize {
    match (cycle, stage) {
        (Cycle::Prefill, Stage::Head) => heads,
        (Cycle::Prefill, _) => live_rows,
        (_, Stage::Head) => live_rows,
        (Cycle::Decode | Cycle::Verify, Stage::FeedForward(l)) if l + 1 == layers => live_rows,
        (Cycle::Decode | Cycle::Verify, _) => bucket_rows,
        (Cycle::Other | Cycle::Wave, _) => bucket_rows,
    }
}

fn require_keys(rank: usize, keys: &[Key], cached: impl Fn(&Key) -> bool) -> Result<()> {
    for &key in keys {
        ensure!(
            cached(&key),
            "Glimmer graph prewarm missing {key:?} on rank {rank} after capture and drain"
        );
    }
    Ok(())
}

pub struct Engine<'a> {
    // Drop order is critical: `Engine::drop` drains all streams, then `ranks`
    // drops (destroying CUDA graphs referencing `draft.drafter.taps`), while
    // `draft` keeps cloned `Rc<Stream>` handles alive until `DflashDrafter`
    // and its TP2 `PeerExchange` drop afterwards.
    ranks: Vec<Rank<'a>>,
    draft: Option<Rc<GlimmerDraft<'a>>>,
    bucketed: bool,
}

impl<'a> Engine<'a> {
    pub fn new(ranks: Vec<Rank<'a>>, bucketed: bool) -> Result<Self> {
        Self::new_with_draft(ranks, bucketed, None)
    }

    pub fn new_with_draft(
        ranks: Vec<Rank<'a>>,
        bucketed: bool,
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
        Ok(Self {
            ranks,
            draft,
            bucketed,
        })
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
                    let head_batch = r0.text_batch(n)?;
                    r0.weights.partial(
                        "lm_head",
                        n,
                        x_slice,
                        logits_slice,
                        h,
                        vocab,
                        false,
                        None,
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
                        let head_batch = rank.text_batch(n)?;
                        rank.weights.partial(
                            "lm_head",
                            n,
                            input,
                            rank.partial.buffer,
                            h,
                            local_vocab,
                            false,
                            None,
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
    pub fn bucketed(&self) -> bool {
        self.bucketed
    }
    pub fn verify_bucket_rows(&self, rows: usize) -> usize {
        live_rows::bucket_rows(rows, self.width(), self.bucketed)
    }
    pub fn prewarm_rungs(&self) -> Vec<usize> {
        admission::decode_graph_rungs(self.width(), self.bucketed)
    }
    pub fn keys_per_step(&self) -> usize {
        keys_per_step(self.ranks.len(), self.layers())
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

    fn exchange(&self, stage: Stage, count: usize, head_dst_row: usize) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        self.join()?;
        for (i, r) in self.ranks.iter().enumerate() {
            let d = r.stream.device;
            let other = &self.ranks[1 - i];
            let h = r.cfg.hidden_size;
            if stage == Stage::Head {
                if i != 0 {
                    continue;
                }
                let bytes = r.cfg.vocab_size * 4 / r.ranks;
                let mut regions = Vec::with_capacity(2 * count);
                for row in 0..count {
                    let abs_row = head_dst_row + row;
                    for rank in &self.ranks {
                        regions.push((
                            self.logits()
                                .ptr
                                .wrapping_byte_add((abs_row * 2 + rank.rank) * bytes),
                            rank.partial
                                .buffer
                                .ptr
                                .wrapping_byte_add(abs_row * bytes)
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

    /// Graphed decode/verify step: captures/replays the body at `(bucket_rows, table_stride)`
    /// (passing `*live_rows_ptr` when `bucketed` is active) and executes the vocabulary head
    /// outside capture at exact `live_rows = input.len()`.
    ///
    /// # Safety
    /// The scheduler owns every page and slot and has joined prior users.
    pub unsafe fn enqueue(&mut self, input: &[StepRow<'_>], cycle: Cycle) -> Result<()> {
        ensure!(
            !input.is_empty() && input.len() <= self.width(),
            "invalid Glimmer decode batch"
        );
        ensure!(
            matches!(cycle, Cycle::Decode | Cycle::Verify),
            "Glimmer graphed enqueue requires Cycle::Decode or Cycle::Verify"
        );
        let live_rows = input.len();
        let bucket_rows = self.verify_bucket_rows(live_rows);
        self.forward_body(input, bucket_rows, live_rows, cycle, true)?;
        self.run_head_live(live_rows)
    }

    /// Eager decode-shaped scoring step (`Backend::score_device` contract):
    /// never touches the decode graph bank and executes both body and vocabulary
    /// head eagerly at exact `live_rows`.
    ///
    /// # Safety
    /// The scheduler owns every page and slot and has joined prior users.
    pub unsafe fn score_eager(&mut self, input: &[StepRow<'_>]) -> Result<()> {
        ensure!(
            !input.is_empty() && input.len() <= self.width(),
            "invalid Glimmer score batch"
        );
        let live_rows = input.len();
        let mut table_stride = 0usize;
        for rank in &self.ranks {
            table_stride = rank.upload_decode(input, live_rows, live_rows, Cycle::Other, false)?;
        }
        let layers = self.layers();
        let draft = self.draft.as_deref();
        if self.ranks.len() == 1 {
            let r = &self.ranks[0];
            r.stream.device.run(|| {
                body_stages(layers).try_for_each(|stage| {
                    r.section(
                        stage,
                        live_rows,
                        false,
                        table_stride,
                        None,
                        &[],
                        0,
                        true,
                        draft,
                        &[],
                    )
                })
            })?;
        } else {
            for stage in body_stages(layers) {
                for r in &self.ranks {
                    r.stream.device.run(|| {
                        r.section(
                            stage,
                            live_rows,
                            false,
                            table_stride,
                            None,
                            &[],
                            0,
                            false,
                            draft,
                            &[],
                        )
                    })?;
                }
                self.exchange(stage, live_rows, 0)?;
            }
        }
        self.run_head_live(live_rows)
    }

    fn forward_body(
        &mut self,
        input: &[StepRow<'_>],
        bucket_rows: usize,
        live_rows: usize,
        cycle: Cycle,
        capture: bool,
    ) -> Result<()> {
        let mut table_stride = 0usize;
        for rank in &self.ranks {
            table_stride =
                rank.upload_decode(input, bucket_rows, live_rows, cycle, self.bucketed)?;
        }
        let layers = self.layers();
        let draft = self.draft.as_deref();
        if self.ranks.len() == 1 {
            let r = &self.ranks[0];
            let live_ptr = self.bucketed.then_some(r.step_header.buffer.ptr);
            return r.stream.device.run(|| {
                r.graphs.run(
                    &r.stream,
                    cycle,
                    capture,
                    Key::Body(bucket_rows, table_stride),
                    || {
                        body_stages(layers).try_for_each(|stage| {
                            r.section(
                                stage,
                                bucket_rows,
                                false,
                                table_stride,
                                live_ptr,
                                &[],
                                0,
                                true,
                                draft,
                                &[],
                            )
                        })
                    },
                )
            });
        }
        for stage in body_stages(layers) {
            let key = stage.graph_key(&self.ranks[0].cfg.layer_types, bucket_rows, table_stride);
            for r in &self.ranks {
                let live_ptr = self.bucketed.then_some(r.step_header.buffer.ptr);
                r.stream.device.run(|| {
                    r.graphs.run(&r.stream, cycle, capture, key, || {
                        r.section(
                            stage,
                            bucket_rows,
                            false,
                            table_stride,
                            live_ptr,
                            &[],
                            0,
                            false,
                            draft,
                            &[],
                        )
                    })
                })?;
            }
            let count = exchange_rows(stage, cycle, layers, bucket_rows, live_rows, 0);
            self.exchange(stage, count, 0)?;
        }
        Ok(())
    }

    fn run_head_live(&mut self, live_rows: usize) -> Result<()> {
        let draft = self.draft.as_deref();
        for r in &self.ranks {
            r.stream.device.run(|| r.head_live(live_rows, draft))?;
        }
        if self.ranks.len() == 2 {
            self.exchange(Stage::Head, live_rows, 0)?;
        }
        Ok(())
    }

    pub(super) fn dispatch_prefill(
        &mut self,
        stage: Stage,
        count: usize,
        heads: &[usize],
        head_dst_row: usize,
        taps: &[(usize, usize, usize)],
    ) -> Result<()> {
        let draft = self.draft.as_deref();
        for r in &self.ranks {
            r.stream.device.run(|| {
                r.section(
                    stage,
                    count,
                    true,
                    0,
                    None,
                    heads,
                    head_dst_row,
                    false,
                    draft,
                    taps,
                )
            })?;
        }
        if self.ranks.len() == 2 {
            let xfer =
                exchange_rows(stage, Cycle::Prefill, self.layers(), count, count, heads.len());
            self.exchange(stage, xfer, head_dst_row)?;
        }
        Ok(())
    }

    pub(super) fn seal_committed(&self, seals: &[BmsSeal]) -> Result<()> {
        for r in &self.ranks {
            r.seal_commit(seals)?;
        }
        Ok(())
    }

    pub(super) fn require_decode_graphs_resident(&self) -> Result<usize> {
        let rungs = self.prewarm_rungs();
        let stride = self.ranks[0].initial_decode_stride();
        let keys = expected_keys(
            self.ranks.len(),
            &self.config().layer_types,
            &rungs,
            stride,
        );
        for rank in &self.ranks {
            let bank = rank.graphs.0.borrow();
            require_keys(rank.rank, &keys, |key| bank.contains(key))?;
        }
        Ok(keys.len())
    }

    pub(super) fn require_decode_graph_bucket_resident(&self, bucket_rows: usize) -> Result<usize> {
        let stride = self.ranks[0].initial_decode_stride();
        let keys = bucket_keys(
            self.ranks.len(),
            &self.config().layer_types,
            bucket_rows,
            stride,
        );
        for rank in &self.ranks {
            let bank = rank.graphs.0.borrow();
            require_keys(rank.rank, &keys, |key| bank.contains(key))?;
        }
        Ok(keys.len())
    }

    pub fn prewarm(&mut self, decode_graphs: bool) -> Result<()> {
        let rungs = self.prewarm_rungs();
        for &rung in &rungs {
            self.forward_body(&[], rung, rung, Cycle::Other, false)?;
        }
        self.run_head_live(1)?;
        self.finish()?;
        if decode_graphs && decode_graph::prewarm_enabled() {
            for &rung in &rungs {
                self.forward_body(&[], rung, rung, Cycle::Other, true)?;
            }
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

    fn test_layers() -> Vec<Layer> {
        (0..52)
            .map(|i| {
                if (i + 1) % 4 == 0 {
                    Layer::FullAttention
                } else {
                    Layer::SlidingAttention
                }
            })
            .collect()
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
        let pages = [0u32; 16384];
        let rows: Vec<StepRow<'_>> = [100000, 131071, 262143, 524287, 1048575]
            .into_iter()
            .map(|position| StepRow {
                token: 1,
                position,
                slot: 0,
                pages: &pages,
                media: None,
            })
            .collect();
        let mut cos = Vec::new();
        let mut sin = Vec::new();
        fill_rope_cos_sin(&rows, &mut cos, &mut sin);
        let mut pairs = Sha256::new();
        for r in 0..rows.len() {
            for i in 0..ROPE_HALF_DIM {
                pairs.update(cos[r * ROPE_HALF_DIM + i].to_le_bytes());
                pairs.update(sin[r * ROPE_HALF_DIM + i].to_le_bytes());
            }
        }
        assert_eq!(
            format!("{:x}", pairs.finalize()),
            "bf05c47898a0eaddcaaf708202b4bd5ce0200baf13a8cd5f3015af12dc9240eb"
        );
    }

    #[test]
    fn decode_and_verify_share_metadata_and_do_not_write_padding() -> Result<()> {
        let pages = [3u32, 9, 10];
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
        assert!(build_decode_meta(&[row], 128, 1, 12, 192, 200000, 2176, false).is_err());
        let full = build_decode_meta(&many, 128, 1, 12, 192, 200001, 2176, false)?;
        let single = build_decode_meta(&[row], 128, 1, 12, 192, 200001, 2176, false)?;
        assert_eq!(single.table_stride, full.table_stride);
        assert_eq!(&single.table[..3], &[3, 9, 10]);
        assert_eq!(single.positions[0], full.positions[0]);
        assert_eq!(single.full_slots[0], 3 * 64 + 63);
        assert!(single.rows[1..].iter().all(|r| r.slot == u32::MAX));
        assert!(single.positions[1..].iter().all(|&p| p == -1));
        assert!(single.full_slots[1..].iter().all(|&s| s == -1));
        assert!(single.ring_slots[1..].iter().all(|&s| s == -1));
        assert!(single.step_slots[1..].iter().all(|&s| s == -1));
        assert_eq!(full.positions[127], 190);
        assert!(build_decode_meta(&[row, row], 128, 1, 12, 192, 200001, 2176, false).is_err());
        assert!(build_decode_meta(&[row], 128, 1, 10, 192, 200001, 2176, false).is_err());
        Ok(())
    }

    #[test]
    fn grouped_multi_sequence_decode_sets_seq_first_and_rejects_interleaving() -> Result<()> {
        for width in [64usize, 128] {
            let stride = 2048 + width;
            let pages = [
                (0..40).collect::<Vec<u32>>(),
                (40..80).collect::<Vec<u32>>(),
            ];
            let half = width / 2;
            let mut input = Vec::with_capacity(width);
            for slot in 0..2 {
                for i in 0..half {
                    input.push(StepRow {
                        token: 200000,
                        position: stride - 1 + i,
                        slot,
                        pages: &pages[slot],
                        media: None,
                    });
                }
            }
            let meta = build_decode_meta(&input, width, 2, 80, 2560, 200001, stride, true)?;
            assert!(meta.seq_first[..half].iter().all(|&f| f == 0));
            assert!(meta.seq_first[half..].iter().all(|&f| f == half as i32));
            let stg = meta.staging_slots.as_ref().unwrap();
            assert!(stg[..half].iter().all(|&s| s == 0));
            assert!(stg[half..].iter().all(|&s| s == 1));
            let mut writes = std::collections::BTreeSet::new();
            for r in 0..width {
                let pos = meta.positions[r] as usize;
                let slot = meta.rows[r].slot as usize;
                assert_eq!(
                    meta.table[r * meta.table_stride + pos / 64],
                    pages[slot][pos / 64] as i32
                );
                assert!(writes.insert(meta.ring_slots[r]));
                assert!((stride - 1 - 2048..stride - 1).all(|p| p % stride != pos % stride));
            }
            // Non-contiguous interleaved slots fail closed so seq_first stays exact.
            let interleaved = vec![input[0], input[half], input[1]];
            assert!(
                build_decode_meta(&interleaved, width, 2, 80, 2560, 200001, stride, false).is_err()
            );
        }
        Ok(())
    }

    #[test]
    fn bms_prefill_meta_stages_only_open_and_resumed_pages() -> Result<()> {
        let pages = [11u32, 2, 25];
        // Unit 0: resumed mid-page (63..64) completes page 0 -> staged, seals after/before.
        let lead = vec![StepRow {
            token: 7,
            position: 63,
            slot: 3,
            pages: &pages,
            media: None,
        }];
        let m0 = build_prefill_meta(&lead, &[(3, 191)], 4, 30, 512, 100, 2112, true)?;
        assert_eq!(m0.staging_slots.as_deref(), Some(&[3][..]));
        let s0 = m0.sealer.as_ref().unwrap();
        assert!(!s0.is_empty() && s0.resumes_page());

        // Unit 1: page-aligned 64..191 (call_end=191) -> page 1 (64..128) seals from launch_rows
        // (staging_slots == -1), while open tail page 2 (128..191) stages into slot 3.
        let rest: Vec<_> = (64..191)
            .map(|position| StepRow {
                token: 7,
                position,
                slot: 3,
                pages: &pages,
                media: None,
            })
            .collect();
        let m1 = build_prefill_meta(&rest, &[(3, 191)], 4, 30, 512, 100, 2112, true)?;
        let stg1 = m1.staging_slots.as_ref().unwrap();
        assert!(stg1[..64].iter().all(|&s| s == -1));
        assert!(stg1[64..].iter().all(|&s| s == 3));
        let s1 = m1.sealer.as_ref().unwrap();
        assert!(!s1.is_empty() && !s1.resumes_page());
        Ok(())
    }

    #[test]
    fn prewarm_requires_every_resident_decode_key_across_buckets() {
        let layers = test_layers();
        let tp1_fixed = expected_keys(1, &layers, &[64], 64);
        require_keys(0, &tp1_fixed, |k| *k == Key::Body(64, 64)).unwrap();
        assert!(require_keys(0, &tp1_fixed, |k| *k != Key::Body(64, 64)).is_err());

        let rungs = admission::decode_graph_rungs(64, true);
        let tp1_bucketed = expected_keys(1, &layers, &rungs, 64);
        assert_eq!(tp1_bucketed.len(), 7);
        require_keys(0, &tp1_bucketed, |k| tp1_bucketed.contains(k)).unwrap();
        for &missing in &tp1_bucketed {
            let err = require_keys(0, &tp1_bucketed, |k| *k != missing).unwrap_err();
            assert!(err.to_string().contains(&format!("{missing:?} on rank 0")));
        }

        let tp2_single = bucket_keys(2, &layers, 16, 64);
        assert_eq!(tp2_single.len(), 104);
        require_keys(1, &tp2_single, |k| tp2_single.contains(k)).unwrap();
        for &missing in &[Key::Attention(0, 16, 0), Key::Attention(3, 16, 64), Key::FeedForward(51, 16)] {
            let err = require_keys(1, &tp2_single, |k| *k != missing).unwrap_err();
            assert!(err.to_string().contains(&format!("{missing:?} on rank 1")));
        }
    }

    #[test]
    fn tp2_exchanges_bucket_body_and_live_tail_and_head_rows() {
        for cycle in [Cycle::Decode, Cycle::Verify] {
            for (live, bucket) in [(1, 1), (5, 8), (17, 32), (33, 48), (64, 64)] {
                for stage in body_stages(52).chain([Stage::Head]) {
                    let expected = match stage {
                        Stage::Head => live,
                        Stage::FeedForward(51) => live,
                        _ => bucket,
                    };
                    assert_eq!(
                        exchange_rows(stage, cycle, 52, bucket, live, 0),
                        expected,
                        "cycle={cycle:?} stage={stage:?} live={live} bucket={bucket}"
                    );
                }
            }
        }
        assert_eq!(exchange_rows(Stage::Head, Cycle::Other, 52, 64, 1, 0), 1);
        assert_eq!(
            exchange_rows(Stage::FeedForward(51), Cycle::Other, 52, 16, 16, 0),
            16
        );
        assert_eq!(exchange_rows(Stage::Head, Cycle::Prefill, 52, 64, 4096, 3), 3);
        assert_eq!(
            exchange_rows(Stage::FeedForward(0), Cycle::Prefill, 52, 64, 4096, 3),
            4096
        );
    }

    #[test]
    fn body_stages_cover_all_52_layers_without_head() {
        let stages = body_stages(52).collect::<Vec<_>>();
        assert_eq!(stages.len(), 104);
        assert_eq!(stages[0], Stage::Attention(0));
        assert_eq!(
            &stages[102..],
            &[Stage::Attention(51), Stage::FeedForward(51)]
        );
        assert!(stages.iter().all(|&s| s != Stage::Head));
    }

    #[test]
    fn stage_b_post_add_pre_and_final_tap_schedule_covers_all_layers_and_dflash_targets() {
        let layers = 52usize;
        // Trace every completed layer tap emitted by Stage B across TP1/TP2 decode/verify
        // (body_stages + head_live) and prefill (body_stages + Stage::Head).
        for (label, ranks, is_prefill) in [
            ("tp1_decode", 1usize, false),
            ("tp2_decode", 2, false),
            ("tp1_prefill", 1, true),
            ("tp2_prefill", 2, true),
        ] {
            let fuse_final = !is_prefill && ranks == 1;
            let mut tapped: Vec<(Stage, usize)> = Vec::new();
            for stage in body_stages(layers) {
                if let Some(l) = tap_layer_after_post_add_pre(stage) {
                    tapped.push((stage, l));
                }
                if let Some(l) = tap_layer_after_fused_final(stage, layers, ranks, fuse_final) {
                    tapped.push((stage, l));
                }
            }
            if is_prefill {
                // Prefill runs `Stage::Head` (`Op::PostAdd` on layer `layers - 1`).
                tapped.push((Stage::Head, layers - 1));
            } else if let Some(l) = tap_layer_in_head_live(layers, ranks == 2) {
                tapped.push((Stage::Head, l));
            }
            let tapped_layers: Vec<usize> = tapped.iter().map(|&(_, l)| l).collect();
            let expected: Vec<usize> = (0..layers).collect();
            assert_eq!(
                tapped_layers, expected,
                "{label}: every layer 0..{layers} must be tapped exactly once in order"
            );
            // Explicitly verify official DFlash-2 targets `[1, 13, 25, 37, 49]` plus layer 0
            // tap immediately after the next layer's `Op::PostAddPre`.
            for target in [0usize, 1, 13, 25, 37, 49] {
                assert!(
                    tapped.contains(&(Stage::Attention(target + 1), target)),
                    "{label}: layer {target} must be tapped at Stage::Attention({}) after Op::PostAddPre",
                    target + 1
                );
            }
            // Verify final layer (51) taps after fused PostAddFinal (TP1 decode),
            // head_live PostAddFinal (TP2 decode), or Stage::Head PostAdd (prefill).
            let final_stage = if !is_prefill && ranks == 1 {
                Stage::FeedForward(layers - 1)
            } else {
                Stage::Head
            };
            assert!(
                tapped.contains(&(final_stage, layers - 1)),
                "{label}: final layer {} missing at {final_stage:?}",
                layers - 1
            );
        }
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

    #[test]
    fn post_add_pre_emits_rank0_drafter_tap_from_hidden_after_op() -> Result<()> {
        #[derive(Debug, PartialEq, Eq)]
        enum TraceEvent {
            PostAddPre {
                branch: usize,
                hidden: usize,
                norm: usize,
            },
            Tap {
                layer: usize,
                source: usize,
                first: usize,
                rows: usize,
                to: usize,
            },
        }

        struct RecordingDraft<'t>(&'t RefCell<Vec<TraceEvent>>);
        impl DraftTapSink for RecordingDraft<'_> {
            fn tap(
                &self,
                layer: usize,
                source: Buffer,
                first: usize,
                rows: usize,
                to: usize,
            ) -> Result<()> {
                self.0.borrow_mut().push(TraceEvent::Tap {
                    layer,
                    source: source.ptr as usize,
                    first,
                    rows,
                    to,
                });
                Ok(())
            }
        }

        let buf = |addr: usize| Buffer {
            ptr: std::ptr::without_provenance_mut(addr),
            bytes: 64 * 6656 * 2,
            device_id: 0,
            flags: 0,
        };
        let hidden = buf(0x1000_0000);
        let norm = buf(0x2000_0000);
        let branch = buf(0x3000_0000);
        let post_w = std::ptr::without_provenance_mut(0x4000_0000);
        let next_w = std::ptr::without_provenance_mut(0x5000_0000);

        // 1. Rank 0 decode (`is_prefill = false`, `count = 16`): every `Stage::Attention(l)`
        //    for `l in 1..52` must invoke `Op::PostAddPre` FIRST and immediately tap `l - 1`
        //    from `hidden` (NOT `norm` or `branch`) with `(0, 16, 0)`; `Stage::FeedForward(_)`
        //    must invoke `Op::PostAddPre` with zero taps.
        let mut tapped_layers = Vec::new();
        for stage in body_stages(52).skip(1) {
            let log = RefCell::new(Vec::new());
            let draft = RecordingDraft(&log);
            execute_post_add_pre_and_tap(
                stage,
                0,
                branch,
                post_w,
                hidden,
                next_w,
                norm,
                16,
                false,
                Some(&draft),
                &[],
                |op, x, w, y, g, p| {
                    assert_eq!((op, w, g), (Op::PostAddPre, post_w, next_w));
                    log.borrow_mut().push(TraceEvent::PostAddPre {
                        branch: x as usize,
                        hidden: y as usize,
                        norm: p as usize,
                    });
                    Ok(())
                },
            )?;
            let events = log.into_inner();
            let op_event = TraceEvent::PostAddPre {
                branch: branch.ptr as usize,
                hidden: hidden.ptr as usize,
                norm: norm.ptr as usize,
            };
            match stage {
                Stage::Attention(layer) => {
                    assert_eq!(
                        events,
                        vec![
                            op_event,
                            TraceEvent::Tap {
                                layer: layer - 1,
                                source: hidden.ptr as usize,
                                first: 0,
                                rows: 16,
                                to: 0,
                            },
                        ],
                        "Stage::Attention({layer}) must emit drafter tap for layer {} from hidden immediately after Op::PostAddPre",
                        layer - 1
                    );
                    tapped_layers.push(layer - 1);
                }
                Stage::FeedForward(_) => {
                    assert_eq!(events, vec![op_event], "{stage:?} must not tap after PostAddPre");
                }
                Stage::Head => unreachable!(),
            }
        }
        assert_eq!(tapped_layers, (0..51).collect::<Vec<_>>());
        for target in [1usize, 13, 25, 37, 49] {
            assert!(tapped_layers.contains(&target));
        }

        // 2. Rank 0 prefill (`is_prefill = true`): emits each `(first, n, to)` slice in order
        //    from `hidden` strictly after `Op::PostAddPre`.
        let prefill_slices = [(2usize, 4usize, 0usize), (9, 3, 4)];
        let log = RefCell::new(Vec::new());
        let draft = RecordingDraft(&log);
        execute_post_add_pre_and_tap(
            Stage::Attention(14),
            0,
            branch,
            post_w,
            hidden,
            next_w,
            norm,
            32,
            true,
            Some(&draft),
            &prefill_slices,
            |op, x, _, y, _, p| {
                assert_eq!(op, Op::PostAddPre);
                log.borrow_mut().push(TraceEvent::PostAddPre {
                    branch: x as usize,
                    hidden: y as usize,
                    norm: p as usize,
                });
                Ok(())
            },
        )?;
        assert_eq!(
            log.into_inner(),
            vec![
                TraceEvent::PostAddPre {
                    branch: branch.ptr as usize,
                    hidden: hidden.ptr as usize,
                    norm: norm.ptr as usize,
                },
                TraceEvent::Tap {
                    layer: 13,
                    source: hidden.ptr as usize,
                    first: 2,
                    rows: 4,
                    to: 0,
                },
                TraceEvent::Tap {
                    layer: 13,
                    source: hidden.ptr as usize,
                    first: 9,
                    rows: 3,
                    to: 4,
                },
            ]
        );

        // 3. Rank 1 (non-lead TP2 rank) and `draft = None` both run `Op::PostAddPre` with zero taps.
        for (rank, with_draft) in [(1usize, true), (0, false)] {
            let log = RefCell::new(Vec::new());
            let draft = RecordingDraft(&log);
            execute_post_add_pre_and_tap(
                Stage::Attention(2),
                rank,
                branch,
                post_w,
                hidden,
                next_w,
                norm,
                16,
                false,
                with_draft.then_some(&draft),
                &[],
                |op, x, _, y, _, p| {
                    assert_eq!(op, Op::PostAddPre);
                    log.borrow_mut().push(TraceEvent::PostAddPre {
                        branch: x as usize,
                        hidden: y as usize,
                        norm: p as usize,
                    });
                    Ok(())
                },
            )?;
            assert_eq!(
                log.into_inner(),
                vec![TraceEvent::PostAddPre {
                    branch: branch.ptr as usize,
                    hidden: hidden.ptr as usize,
                    norm: norm.ptr as usize,
                }],
                "rank={rank} with_draft={with_draft}"
            );
        }
        Ok(())
    }
}
