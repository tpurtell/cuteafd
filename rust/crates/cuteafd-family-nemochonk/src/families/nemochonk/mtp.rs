//! Native 1-layer MoE MTP executor for NemoChonk (`mtp_layers.0`, `depth=1..=3`).
//!
//! Architecture (training-true, matching M0-GPU parity & RFC §2.1):
//! - Glue: `residual = mtp_linear(cat(rmsnorm(embed, mtp_norm_e), rmsnorm(hidden, mtp_norm_h)))`
//! - Pre-attention shortcut (Nano `shortcut_moe=true`): `shortcut = residual` (saved BEFORE
//!   attention residual add; never aliased post-attention!).
//! - Attention: `attn_out = DSA_Sparse_MQA(rmsnorm(residual, attention_norm))` (NoPE, topk=2048,
//!   132 B planar FP8 indexer cache, `bf16` or `fp8` draft KV cache).
//! - Post-attention: `residual += attn_out; ffn_in = rmsnorm(residual, ffn_norm)`.
//! - LatentMoE (`shared::latent_moe::run_latent_moe_layer` over `mtp_layers.0.experts.*`):
//!   `routed_in = rmsnorm(shortcut, shortcut_moe_pre_norm)` when `shortcut_moe=true` else `ffn_in`,
//!   `shared_in = ffn_in`, combined in FP32 via `add_rmsnorm(has_extra_delta=true, residual,
//!   routed_out, shared_out, mtp_norm)` -> `x` (also fed back on draft steps `1..depth`).
//! - Head: target FP32 `lm_head` (`output.weight`).
//!
//! Cache protocol reuses `shared::speculation::nextn::{NextnCache, NextnPages}` verbatim so
//! catch-up, provisional rollback, and exact prefix-cache snapshots match the target byte-for-byte.
use super::{
    experts::RoutedExperts,
    graphs::{JoinedGraphs, Key, Route, MTP_DRAFT_STEP_SECTION, MTP_RECORDS_SECTION},
    layers::{
        project_linear, run_dsa_attention, run_dsa_records_only, upload_rotated_inputs, DsaBatch,
        LocalLatentCoord, SLOT_EH_IN,
    },
    programs::{MtpPrograms, PhasePrograms},
    state::indexer_page_slices,
    weights::{MtpCoreWeights, RankWeights},
    workspace::Workspace,
};
use crate::shared::{
    decode_graph::GraphGeometry,
    memory::{
        device::{copy_device_ordered, copy_device_ordered_batch, Allocation, Device, Stream},
        Tag,
    },
    peer_split::PeerExchange,
    prefix::view,
    speculation::nextn::{Chain, Hidden, NextnCache, NextnPages, PageOrder, Row, Update},
    token_io::{DeviceLogits, TokenEmbedding},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{DraftRecords, DraftSpecies, GqaPlaneKvLayout, GqaRowKvLayout, KvRecords};
use cuteafd_engine::prefix::{DraftPageAttachment, DraftPageId, TailCopy};
use cuteafd_ffi::{
    nemochonk::{AddRmsNormBatch, NemoChonkProjectionOutput},
    CuteafdDeviceBuffer as Buffer, NativeLibrary,
};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_nemochonk::families::nemochonk::{cache, config::NemoChonkConfig};
use cuteafd_loader_placement::serving_capacity::decode_graph_key::decode_page_stride;
use std::{ffi::c_void, rc::Rc};

/// Maximum native MTP chain depth (`params.json: mtp.depth = 3`).
pub const DRAFTS: usize = 3;

const PAGE: usize = cache::PAGE_ROWS as usize;

/// Where an MTP catch-up update reads its target final-normed hidden rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    /// Prefill hidden capture plane (`ws.plane("capture")`).
    Prefill,
    /// Target decode workspace final-normed hidden rows (`x`) from the last verify/decode step.
    Verify,
}

/// One sequence's canonical catch-up: target rows `start..start + tokens.len()`, whose
/// final-normed hidden rows begin at row `first` of `Source`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Catchup {
    pub slot: usize,
    pub start: usize,
    pub tokens: Vec<u32>,
    pub first: usize,
}

/// One sequence's draft chain proposal: `depth` drafts after `anchor` at committed `frontier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Propose {
    pub slot: usize,
    pub frontier: usize,
    pub anchor: u32,
    pub depth: usize,
}

/// Split catch-ups into capacity-bounded launches `(catchup_index, offset, rows)`.
pub fn blocks(catchups: &[Catchup], capacity: usize) -> Vec<Vec<(usize, usize, usize)>> {
    let mut out: Vec<Vec<(usize, usize, usize)>> = Vec::new();
    let mut open: Vec<(usize, usize, usize)> = Vec::new();
    let mut rows = 0;
    for (index, c) in catchups.iter().enumerate() {
        for offset in (0..c.tokens.len()).step_by(capacity) {
            let n = capacity.min(c.tokens.len() - offset);
            if rows + n > capacity {
                out.push(std::mem::take(&mut open));
                rows = 0;
            }
            open.push((index, offset, n));
            rows += n;
        }
    }
    if !open.is_empty() {
        out.push(open);
    }
    out
}

/// Per-row independent MTP launch tables: every row has its own DSA page-table row
/// (`request_ids[i] = i`, `cache_seqlens[i] = position + 1`) at power-of-two `width`,
/// preserving row-count-independent arithmetic.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct MtpTables {
    pub tokens: Vec<u32>,
    pub slots: Vec<i64>,
    pub request_ids: Vec<i32>,
    pub page_table: Vec<i32>,
    pub width: usize,
    pub seqlens: Vec<i32>,
}

impl MtpTables {
    pub fn build(rows: &[(Row, &[i32])], pool_pages: usize, table_pages: usize) -> Result<Self> {
        ensure!(!rows.is_empty(), "NemoChonk MTP launch without rows");
        let longest = rows
            .iter()
            .map(|(row, _)| (row.position + 1).div_ceil(PAGE))
            .max()
            .unwrap_or(1);
        let width = decode_page_stride(longest, pool_pages, table_pages);
        ensure!(
            width >= longest,
            "NemoChonk MTP row of {longest} pages exceeds its {width}-page table"
        );
        let mut t = Self {
            width,
            ..Self::default()
        };
        for (index, (row, pages)) in rows.iter().enumerate() {
            let used = (row.position + 1).div_ceil(PAGE);
            ensure!(
                used <= pages.len(),
                "NemoChonk MTP row {} past its {} draft pages",
                row.position,
                pages.len()
            );
            t.tokens.push(row.token);
            t.slots.push(row.destination);
            t.request_ids.push(i32::try_from(index)?);
            t.page_table.extend_from_slice(&pages[..used]);
            t.page_table.extend(std::iter::repeat_n(0, width - used));
            t.seqlens.push(i32::try_from(row.position + 1)?);
        }
        Ok(t)
    }

    fn encoded(&self) -> [(&'static str, Vec<u8>); 4] {
        let i32s = |v: &[i32]| {
            let mut out = Vec::with_capacity(v.len() * 4);
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        };
        let i64s = |v: &[i64]| {
            let mut out = Vec::with_capacity(v.len() * 8);
            for &x in v {
                out.extend_from_slice(&x.to_le_bytes());
            }
            out
        };
        [
            ("dsa.slots", i64s(&self.slots)),
            ("request_ids", i32s(&self.request_ids)),
            ("page_table", i32s(&self.page_table)),
            ("seqlens", i32s(&self.seqlens)),
        ]
    }
}

/// Single device backing (`nemochonk.mtp.pages`) holding:
/// `[pages * kv_page_bytes | pages * indexer_page_bytes | pages * sidecar_bytes]`.
pub struct Backing<'a> {
    allocation: Rc<Allocation<'a>>,
    pages: usize,
    kv_page: usize,
    indexer_page: usize,
    sidecar: usize,
    library: &'a NativeLibrary,
    stream: Rc<Stream<'a>>,
}

impl Backing<'_> {
    fn kv_page(&self, page: usize) -> Result<Buffer> {
        ensure!(page < self.pages, "NemoChonk MTP KV page {page} outside pool");
        view(self.allocation.buffer, page * self.kv_page, self.kv_page)
    }

    fn kv_page_rows(&self, page: usize, rows: usize) -> Result<Buffer> {
        ensure!(
            (1..=PAGE).contains(&rows),
            "NemoChonk MTP KV page {page} rows {rows} outside 1..={PAGE}"
        );
        let kv_row = self.kv_page / PAGE;
        view(self.kv_page(page)?, 0, rows * kv_row)
    }

    fn indexer_page(&self, page: usize) -> Result<Buffer> {
        ensure!(page < self.pages, "NemoChonk MTP indexer page {page} outside pool");
        let base = self.pages * self.kv_page + page * self.indexer_page;
        view(self.allocation.buffer, base, self.indexer_page)
    }

    fn indexer_page_rows(&self, page: usize, rows: usize) -> Result<Vec<Buffer>> {
        indexer_page_slices(self.indexer_page(page)?, rows)
    }

    fn sidecar(&self, page: usize) -> Result<Buffer> {
        ensure!(page < self.pages, "NemoChonk MTP sidecar page {page} outside pool");
        let base = self.pages * (self.kv_page + self.indexer_page) + page * self.sidecar;
        view(self.allocation.buffer, base, self.sidecar)
    }
}

impl PageOrder for Backing<'_> {
    /// Copy `copy.rows` KV rows, both planar FP8 indexer slices (`[0..rows*128]` and
    /// `[8192..8192+rows*4]`), and the pending-hidden sidecar in stream order.
    fn enqueue(&self, copies: &[TailCopy]) -> Result<()> {
        for copy in copies {
            ensure!(
                copy.owner.is_none() && copy.from != copy.to && copy.rows <= PAGE,
                "NemoChonk MTP tail copy {copy:?}"
            );
            let (from, to) = (copy.from as usize, copy.to as usize);
            let kv_src = self.kv_page_rows(from, copy.rows)?;
            let kv_dst = self.kv_page_rows(to, copy.rows)?;
            let idx_src = self.indexer_page_rows(from, copy.rows)?;
            let idx_dst = self.indexer_page_rows(to, copy.rows)?;
            let sc_src = self.sidecar(from)?;
            let sc_dst = self.sidecar(to)?;
            // SAFETY: pool retains all source & destination pages until drain; one stream orders copies.
            unsafe {
                copy_device_ordered(self.library, kv_dst, kv_src, kv_src.bytes, self.stream.raw)?;
                for (d, s) in idx_dst.into_iter().zip(idx_src) {
                    copy_device_ordered(self.library, d, s, s.bytes, self.stream.raw)?;
                }
                copy_device_ordered(self.library, sc_dst, sc_src, self.sidecar, self.stream.raw)?;
            }
        }
        Ok(())
    }

    fn drain(&self) -> Result<()> {
        self.stream.drain()
    }
}

/// Map the NemoChonk draft KV CLI option (`GqaPlaneKvLayout`) onto the row-packed
/// DSA KV layout (`GqaRowKvLayout`) actually written by `NemoChonkKvCacheWrite` and
/// copied as contiguous row prefixes in `Backing::enqueue`.
pub fn draft_kv_row_layout(draft_kv: GqaPlaneKvLayout) -> Result<GqaRowKvLayout> {
    match draft_kv {
        GqaPlaneKvLayout::Bf16 => Ok(GqaRowKvLayout::Bf16),
        GqaPlaneKvLayout::Fp8 => Ok(GqaRowKvLayout::Fp8),
        other => anyhow::bail!(
            "NemoChonk MTP draft KV layout {} unsupported in prefix identity (expected bf16 or fp8)",
            other.label()
        ),
    }
}

/// Published prefix-cache draft identity for NemoChonk native MTP (row-packed DSA KV).
pub fn draft_records_for(cfg: &NemoChonkConfig, draft_kv: GqaPlaneKvLayout) -> Result<DraftRecords> {
    Ok(DraftRecords::new(
        DraftSpecies::NativeMtp,
        KvRecords::GqaRows {
            layout: draft_kv_row_layout(draft_kv)?,
            kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
        },
    ))
}

/// Shared NextN draft page pool over `Backing<'a>` (shared between `NemoChonkMtp` and `NemoChonkPrefix`).
pub struct MtpPages<'a> {
    cache: NextnCache<Backing<'a>>,
    draft_row: GqaRowKvLayout,
}

impl<'a> MtpPages<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &NemoChonkConfig,
        draft_kv: GqaPlaneKvLayout,
        pool_pages: usize,
        slots: usize,
        context: usize,
        step_rows: usize,
        stream: Rc<Stream<'a>>,
    ) -> Result<Self> {
        let draft_row = draft_kv_row_layout(draft_kv)?;
        let planned = cache::MtpPages::new(cfg, draft_kv)?
            .context("NemoChonk MTP pages requested without mtp config in params.json")?;
        let kv_page = usize::try_from(planned.kv_page_bytes())?;
        let indexer_page = usize::try_from(planned.indexer_page_bytes())?;
        let sidecar = usize::try_from(planned.sidecar_bytes)?;
        let page = usize::try_from(planned.page_bytes())?;
        ensure!(
            kv_page + indexer_page + sidecar == page,
            "NemoChonk MTP page extent differs from loader charge"
        );
        let bytes = pool_pages
            .checked_mul(page)
            .context("NemoChonk MTP pages bytes overflow")?;
        let device = stream.device;
        let allocation = Rc::new(Allocation::new(
            device,
            bytes,
            Tag::drafter_kv("nemochonk.mtp.pages"),
        )?);
        let table = NextnPages::new(
            pool_pages * PAGE,
            slots,
            context,
            layout_identity(cfg, draft_row, pool_pages),
            DRAFTS,
            step_rows,
        )?;
        ensure!(
            table.capacity() == pool_pages,
            "NemoChonk MTP pool pages {} != target {pool_pages}",
            table.capacity()
        );
        let backing = Backing {
            allocation,
            pages: pool_pages,
            kv_page,
            indexer_page,
            sidecar,
            library: device.library,
            stream,
        };
        Ok(Self {
            cache: NextnCache::new(table, backing),
            draft_row,
        })
    }

    fn backing(&self) -> &Backing<'a> {
        self.cache.order()
    }
    pub fn table(&self) -> std::cell::RefMut<'_, NextnPages> {
        self.cache.table()
    }
    pub fn stream(&self) -> &Rc<Stream<'a>> {
        &self.backing().stream
    }
    pub fn pages(&self) -> usize {
        self.backing().pages
    }
    pub fn page_bytes(&self) -> usize {
        let b = self.backing();
        b.kv_page + b.indexer_page + b.sidecar
    }

    /// Contiguous KV cache operand (`[pages, kv_page]`).
    pub fn kv_cache(&self) -> Result<Buffer> {
        let b = self.backing();
        view(b.allocation.buffer, 0, b.pages * b.kv_page)
    }

    /// Contiguous planar FP8 indexer cache operand (`[pages, 8448]`).
    pub fn indexer_cache(&self) -> Result<Buffer> {
        let b = self.backing();
        view(
            b.allocation.buffer,
            b.pages * b.kv_page,
            b.pages * b.indexer_page,
        )
    }

    /// Leading `rows` (`1..=64`) KV rows in draft physical `page`.
    pub fn kv_page_rows(&self, page: usize, rows: usize) -> Result<Buffer> {
        self.backing().kv_page_rows(page, rows)
    }

    /// Leading `rows` (`1..=64`) planar FP8 indexer views (`[0..rows*128]` E4M3 keys +
    /// `[8192..8192+rows*4]` FP32 scales when `rows < 64`) in draft physical `page`.
    pub fn indexer_page_rows(&self, page: usize, rows: usize) -> Result<Vec<Buffer>> {
        self.backing().indexer_page_rows(page, rows)
    }

    pub fn sidecar(&self, page: usize) -> Result<Buffer> {
        self.backing().sidecar(page)
    }

    pub fn draft_records(&self, cfg: &NemoChonkConfig) -> DraftRecords {
        DraftRecords::new(
            DraftSpecies::NativeMtp,
            KvRecords::GqaRows {
                layout: self.draft_row,
                kv_heads: cfg.n_kv_heads,
                head_dim: cfg.head_dim,
            },
        )
    }

    pub fn reset(&self, slot: usize) -> Result<()> {
        self.cache.reset(slot)
    }
    pub fn discard(&self, slot: usize) -> Result<()> {
        self.cache.discard(slot)
    }
    pub fn capture(&self, slot: usize, len: usize) -> Result<DraftPageAttachment> {
        self.cache.capture(slot, len)
    }
    pub fn restore(&self, slot: usize, saved: &DraftPageAttachment, frontier: usize) -> Result<()> {
        self.cache.restore(slot, saved, frontier)
    }
    pub fn release(&self, saved: &DraftPageAttachment) -> Result<()> {
        self.cache.release(saved)
    }

    pub fn segments(&self, page: DraftPageId) -> Result<Vec<DeviceRange>> {
        let p = page.index as usize;
        Ok(vec![
            crate::shared::prefix::cuda_copy::range(self.backing().kv_page(p)?),
            crate::shared::prefix::cuda_copy::range(self.backing().indexer_page(p)?),
            crate::shared::prefix::cuda_copy::range(self.sidecar(p)?),
        ])
    }

    pub fn owner(&self) -> Rc<Allocation<'a>> {
        self.backing().allocation.clone()
    }
}

fn layout_identity(cfg: &NemoChonkConfig, draft_row: GqaRowKvLayout, pool_pages: usize) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    (
        "nemochonk_mtp_v1",
        draft_row.label(),
        cfg.dim,
        cfg.n_heads,
        cfg.head_dim,
        pool_pages,
    )
        .hash(&mut hasher);
    hasher.finish()
}

/// Where MTP fetches token embeddings: locally on 1×RTX (`head_rank == 0`), or via
/// device-driven P2P from rank 0's `tok_embeddings` onto `head_rank` (rank 1) on 2×RTX.
pub enum TargetEmbed<'r, 'a> {
    Local(&'r TokenEmbedding<'a>),
    Peer {
        rank0_device: Device<'a>,
        rank0_stream: *mut c_void,
        rank0_ws: &'r Workspace<'a>,
        embedding: &'r TokenEmbedding<'a>,
        peer: &'r PeerExchange<'a>,
        attn_slot: usize,
        ffn_slot: usize,
    },
}

/// Target resources borrowed by one MTP call on the head GPU (`0` on 1×RTX, `1` on 2×RTX).
pub struct Target<'r, 'a> {
    pub library: &'a NativeLibrary,
    pub head_rank: usize,
    pub decode_phase: &'r PhasePrograms<'a>,
    pub embedding: TargetEmbed<'r, 'a>,
    pub head_weight: Buffer,
    pub logits: Buffer,
    pub vocab: usize,
    /// Target decode workspace final-normed hidden rows (`x`) from the last verify/decode step.
    pub verify: Buffer,
    pub sm_count: usize,
    pub graphs: Option<&'r JoinedGraphs<'a>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Input {
    Sidecar(u32),
    Source(usize),
    Feedback(usize),
}

fn gather(inputs: &[Input]) -> Vec<(Input, usize, usize)> {
    let mut copies: Vec<(Input, usize, usize)> = Vec::new();
    for (index, &input) in inputs.iter().enumerate() {
        if let Some((first, _, count)) = copies.last_mut() {
            let next = match *first {
                Input::Source(n) => Some(Input::Source(n + *count)),
                Input::Feedback(n) => Some(Input::Feedback(n + *count)),
                Input::Sidecar(_) => None,
            };
            if next == Some(input) {
                *count += 1;
                continue;
            }
        }
        copies.push((input, index, 1));
    }
    copies
}

/// Native 1-layer MoE MTP executor mounted on GPU 0.
pub struct NemoChonkMtp<'a> {
    pub pages: Rc<MtpPages<'a>>,
    _weights: RankWeights<'a>,
    core: MtpCoreWeights,
    progs: MtpPrograms<'a>,
    ws: Workspace<'a>,
    cfg: NemoChonkConfig,
    context: usize,
}

impl<'a> NemoChonkMtp<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &NemoChonkConfig,
        weights: RankWeights<'a>,
        progs: MtpPrograms<'a>,
        decode_phase: &PhasePrograms<'a>,
        pages: Rc<MtpPages<'a>>,
        decode_rows: usize,
        capture_rows: usize,
        context: usize,
    ) -> Result<Self> {
        let core = weights.mtp_core(cfg)?;
        let device = pages.stream().device;
        let ws = Workspace::mtp(device, cfg, context, decode_rows, capture_rows)?;
        ws.require_scratch("mtp_index_topk", decode_phase.index_topk.layout.scratch_bytes)?;
        ws.require_scratch("mtp_sparse_mqa", progs.sparse_mqa.layout.scratch_bytes)?;
        device.run(|| {
            // SAFETY: MTP stream is live and idle on this device.
            unsafe { ws.reserve_mtp_uploads(device.library, pages.stream().raw) }
        })?;
        Ok(Self {
            pages,
            _weights: weights,
            core,
            progs,
            ws,
            cfg: cfg.clone(),
            context,
        })
    }

    pub fn capture_rows(&self, first: usize, rows: usize) -> Result<Buffer> {
        let row = self.cfg.dim * 2;
        view(self.ws.plane("capture")?, first * row, rows * row)
    }

    pub fn capture_capacity(&self) -> Result<usize> {
        Ok(self.ws.plane("capture")?.bytes / (self.cfg.dim * 2))
    }

    pub fn workspace(&self) -> &Workspace<'a> {
        &self.ws
    }

    fn stage_host_or_device(
        &self,
        t: &Target<'_, 'a>,
        tables: &MtpTables,
        inputs: &[Input],
        source: Option<Buffer>,
        device_prev_rows: Option<usize>,
        gather_index: Option<&[u32]>,
    ) -> Result<()> {
        let (lib, stream, d) = (t.library, self.pages.stream().raw, self.cfg.dim);
        let rows = tables.tokens.len();
        ensure!(
            rows == inputs.len() && rows <= self.ws.rows,
            "NemoChonk MTP launch of {rows} rows exceeds {}",
            self.ws.rows
        );
        for (plane, data) in tables.encoded() {
            // SAFETY: MTP workspace plane ordered on MTP stream behind previous readers.
            unsafe { self.ws.upload(lib, plane, &data, stream)? };
        }
        if t.decode_phase.mxfp8.is_some() {
            let mtp_cfg = self.cfg.mtp.as_ref().context("missing mtp config")?;
            // SAFETY: MTP rotated_inputs uploaded once for this launch's `rows`.
            unsafe {
                upload_rotated_inputs(lib, &self.ws, &self.cfg, mtp_cfg.dsa.n_heads, rows, stream)?;
            }
        }
        let dst_embed = self.ws.rows("residual", 0, rows, d, 2)?;
        match device_prev_rows {
            None => match &t.embedding {
                TargetEmbed::Local(embedding) => {
                    embedding.embed(
                        &tables.tokens,
                        self.ws.rows("tokens", 0, rows, 1, 4)?,
                        1,
                        dst_embed,
                        stream,
                    )?;
                }
                TargetEmbed::Peer {
                    rank0_device,
                    rank0_stream,
                    rank0_ws,
                    embedding,
                    peer,
                    ffn_slot,
                    ..
                } => {
                    let bytes = rows * d * 2;
                    let r0_tokens = rank0_ws.rows("tokens", 0, rows, 1, 4)?;
                    let r0_embed = rank0_ws.rows("delta", 0, rows, d, 2)?;
                    rank0_device.run(|| {
                        embedding.embed(&tables.tokens, r0_tokens, 1, r0_embed, *rank0_stream)
                    })?;
                    peer.push(0, *ffn_slot, r0_embed.ptr, bytes)?;
                    peer.wait(1, *ffn_slot)?;
                    let recv = view(peer.recv_buffer(1, *ffn_slot)?, 0, bytes)?;
                    // SAFETY: peer wait ordered `recv` on head rank's stream; `dst_embed` is disjoint.
                    unsafe { copy_device_ordered(lib, dst_embed, recv, bytes, stream)? };
                    peer.signal(1, *ffn_slot)?;
                    peer.wait(0, *ffn_slot)?;
                }
            },
            Some(prev_rows) => {
                ensure!(
                    prev_rows > 0 && prev_rows <= self.ws.rows,
                    "NemoChonk MTP device-id previous row count {prev_rows} out of bounds"
                );
                let argmax_plane = self.ws.plane("draft.argmax")?;
                match &t.embedding {
                    TargetEmbed::Local(embedding) => {
                        let prev_ids = view(argmax_plane, 0, prev_rows * 4)?;
                        let idx_arg = if let Some(idx) = gather_index {
                            ensure!(idx.len() == rows, "MTP gather index length mismatch");
                            let bytes: Vec<u8> =
                                idx.iter().flat_map(|x| x.to_le_bytes()).collect();
                            // SAFETY: `draft.index` is ordered on `stream` before `embed_device_ids`.
                            unsafe { self.ws.upload(lib, "draft.index", &bytes, stream)? };
                            let buf = self.ws.rows("draft.index", 0, rows, 1, 4)?;
                            Some((buf.ptr.cast_const(), idx))
                        } else {
                            None
                        };
                        // SAFETY: `prev_ids` was produced by the previous step's `cuda_logits_greedy_f32_async`
                        // on `stream`; `dst_embed` is disjoint and live through stream completion.
                        unsafe {
                            embedding.embed_device_ids(
                                prev_ids, idx_arg, rows, 1, None, dst_embed, stream,
                            )?;
                        }
                    }
                    TargetEmbed::Peer {
                        rank0_device,
                        rank0_stream,
                        rank0_ws,
                        embedding,
                        peer,
                        attn_slot,
                        ffn_slot,
                    } => {
                        // 16-byte aligned push of previous step's device `draft.argmax` (rank 1 -> rank 0).
                        let push_bytes = (prev_rows * 4).next_multiple_of(16);
                        ensure!(
                            push_bytes <= argmax_plane.bytes,
                            "MTP argmax peer push {push_bytes} B exceeds plane {} B",
                            argmax_plane.bytes
                        );
                        peer.push(1, *attn_slot, argmax_plane.ptr, push_bytes)?;
                        peer.wait(0, *attn_slot)?;
                        let bytes = rows * d * 2;
                        let r0_embed = rank0_ws.rows("delta", 0, rows, d, 2)?;
                        let recv0_ids = view(peer.recv_buffer(0, *attn_slot)?, 0, prev_rows * 4)?;
                        rank0_device.run(|| {
                            let idx_arg = if let Some(idx) = gather_index {
                                ensure!(idx.len() == rows, "MTP TP2 gather index length mismatch");
                                let idx_bytes: Vec<u8> =
                                    idx.iter().flat_map(|x| x.to_le_bytes()).collect();
                                // SAFETY: `rank0_ws.tokens` is unused on device-id steps and ordered on `rank0_stream`.
                                unsafe { rank0_ws.upload(lib, "tokens", &idx_bytes, *rank0_stream)? };
                                let buf = rank0_ws.rows("tokens", 0, rows, 1, 4)?;
                                Some((buf.ptr.cast_const(), idx))
                            } else {
                                None
                            };
                            // SAFETY: `recv0_ids` is ordered by `peer.wait(0, attn_slot)` on `rank0_stream`.
                            unsafe {
                                embedding.embed_device_ids(
                                    recv0_ids,
                                    idx_arg,
                                    rows,
                                    1,
                                    None,
                                    r0_embed,
                                    *rank0_stream,
                                )
                            }
                        })?;
                        peer.push(0, *ffn_slot, r0_embed.ptr, bytes)?;
                        peer.wait(1, *ffn_slot)?;
                        let recv1 = view(peer.recv_buffer(1, *ffn_slot)?, 0, bytes)?;
                        // SAFETY: `recv1` is ordered by `peer.wait(1, ffn_slot)` on `stream`.
                        unsafe { copy_device_ordered(lib, dst_embed, recv1, bytes, stream)? };
                        peer.signal(1, *ffn_slot)?;
                        peer.wait(0, *ffn_slot)?;
                    }
                }
            }
        }
        let (row_b, x, delta) = (d * 2, self.ws.plane("x")?, self.ws.plane("delta")?);
        let copies = gather(inputs)
            .into_iter()
            .map(|(input, first, count)| {
                let from = match input {
                    Input::Sidecar(page) => view(self.pages.sidecar(page as usize)?, 0, row_b)?,
                    Input::Source(n) => view(
                        source.context("NemoChonk MTP target row without source")?,
                        n * row_b,
                        count * row_b,
                    )?,
                    // Read previous step's `x` BEFORE `glue` overwrites `x`!
                    Input::Feedback(n) => view(x, n * row_b, count * row_b)?,
                };
                Ok((view(delta, first * row_b, count * row_b)?, from, count * row_b))
            })
            .collect::<Result<Vec<_>>>()?;
        // SAFETY: disjoint rows of `delta` copied from live device buffers in stream order.
        unsafe { copy_device_ordered_batch(lib, &copies, stream) }
    }

    /// Glue `[embed, hidden]` -> `residual`, save pre-attention `shortcut` (Nano), and
    /// write `x = rmsnorm(residual, attention_norm)`.
    fn glue(&self, t: &Target<'_, 'a>, rows: usize) -> Result<()> {
        let (lib, stream, d) = (t.library, self.pages.stream().raw, self.cfg.dim);
        let eps = self.cfg.norm_eps as f32;
        let mtp_cfg = self.cfg.mtp.as_ref().context("missing mtp config")?;
        let residual = self.ws.rows("residual", 0, rows, d, 2)?;
        let delta = self.ws.rows("delta", 0, rows, d, 2)?;
        let x = self.ws.rows("x", 0, rows, d, 2)?;
        let extra = self.ws.rows("extra", 0, rows, d, 2)?;
        let eh_in = self.ws.rows("eh_in", 0, rows, 2 * d, 2)?;
        let pitch = d * 2;
        let eh_right = view(eh_in, pitch, eh_in.bytes - pitch)?;
        unsafe {
            // e_normed -> x, h_normed -> extra
            t.decode_phase
                .rmsnorm_hidden
                .launch(rows, eps, residual, self.core.norm_e, x, stream)?;
            t.decode_phase
                .rmsnorm_hidden
                .launch(rows, eps, delta, self.core.norm_h, extra, stream)?;
            // Exact `[e, h]` concatenation into `eh_in` (`[rows, 2*D]`)
            lib.copy_d2d_2d_async(eh_in, 2 * pitch, x, pitch, pitch, rows, stream)?;
            lib.copy_d2d_2d_async(eh_right, 2 * pitch, extra, pitch, pitch, rows, stream)?;
            project_linear(
                t.decode_phase,
                &self.ws,
                rows,
                t.sm_count,
                self.core.linear,
                eh_in,
                SLOT_EH_IN,
                residual,
                false,
                stream,
            )?;
            // Training-true pre-attention shortcut on Nano (`mtp.shortcut_moe == true`)!
            if mtp_cfg.shortcut_moe {
                let shortcut = self.ws.rows("shortcut", 0, rows, d, 2)?;
                copy_device_ordered(lib, shortcut, residual, rows * pitch, stream)?;
            }
            t.decode_phase.rmsnorm_hidden.launch(
                rows,
                eps,
                residual,
                self.core.attention_norm,
                x,
                stream,
            )?;
        }
        Ok(())
    }

    fn dsa_batch(&self, rows: usize, width: usize) -> Result<DsaBatch> {
        Ok(DsaBatch {
            kv_cache: self.pages.kv_cache()?,
            indexer_cache: Some(self.pages.indexer_cache()?),
            pool_pages: self.pages.pages(),
            table_batch: rows,
            table_width: width,
            table_stride: width,
        })
    }

    fn records_body(&self, t: &Target<'_, 'a>, rows: usize, width: usize) -> Result<()> {
        self.glue(t, rows)?;
        let mtp_cfg = self.cfg.mtp.as_ref().context("missing mtp config")?;
        let batch = self.dsa_batch(rows, width)?;
        unsafe {
            run_dsa_records_only(
                &self.cfg,
                t.decode_phase,
                &self.progs.kv_write,
                &self.ws,
                &self.core.dsa,
                batch,
                mtp_cfg.dsa.n_heads,
                mtp_cfg.dsa.norm_eps as f32,
                rows,
                t.sm_count,
                self.pages.stream().raw,
            )
        }
    }

    fn run_records_body(&self, t: &Target<'_, 'a>, rows: usize, width: usize) -> Result<()> {
        let stream = self.pages.stream().raw;
        match t.graphs {
            Some(graphs) => {
                let key = Key {
                    section: MTP_RECORDS_SECTION,
                    rows,
                    route: Route::DraftRecords,
                    geometry: GraphGeometry::unused(),
                };
                // SAFETY: rank-local MTP records over persistent MTP workspace, weights, and pages.
                unsafe {
                    graphs.run(
                        t.head_rank,
                        key,
                        stream,
                        &mut (),
                        |_| (),
                        |_| self.records_body(t, rows, width),
                        |_, ()| (),
                    )
                }
            }
            None => self.records_body(t, rows, width),
        }
    }

    fn records(
        &self,
        t: &Target<'_, 'a>,
        tables: &MtpTables,
        inputs: &[Input],
        source: Option<Buffer>,
    ) -> Result<()> {
        self.stage_host_or_device(t, tables, inputs, source, None, None)?;
        let rows = tables.tokens.len();
        self.run_records_body(t, rows, tables.width)
    }

    /// Rank-local MTP step body: `glue -> DSA+indexer -> add_rmsnorm -> LatentMoE (MtpExperts) ->
    /// add_rmsnorm_extra -> lm_head -> cuda_logits_greedy_f32_async` into fixed `draft.argmax` /
    /// `draft.argmax_status` planes so ALL 3 draft steps share ONE `DraftStep` CUDA graph per `(rows, width)`.
    fn forward_body(
        &self,
        t: &Target<'_, 'a>,
        experts: &mut RoutedExperts<'a>,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        let stream = self.pages.stream().raw;
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps as f32;
        let mtp_cfg = self.cfg.mtp.as_ref().context("missing mtp config")?;

        self.glue(t, rows)?;
        let batch = self.dsa_batch(rows, width)?;
        let residual = self.ws.rows("residual", 0, rows, d, 2)?;
        let x = self.ws.rows("x", 0, rows, d, 2)?;
        let delta = self.ws.rows("delta", 0, rows, d, 2)?;
        let extra = self.ws.rows("extra", 0, rows, d, 2)?;

        unsafe {
            run_dsa_attention(
                &self.cfg,
                t.decode_phase,
                &self.progs.kv_write,
                &self.progs.sparse_mqa,
                &self.ws,
                &self.core.dsa,
                batch,
                0,
                0,
                mtp_cfg.dsa.n_heads,
                mtp_cfg.dsa.norm_eps as f32,
                mtp_cfg.dsa.topk,
                rows,
                t.sm_count,
                delta,
                stream,
            )?;
            // residual = residual + attn_out; x = rmsnorm(residual, ffn_norm)
            self.progs.add_rmsnorm.launch(
                AddRmsNormBatch {
                    rows,
                    eps,
                    residual,
                    delta,
                    extra_delta: None,
                    weight: self.core.ffn_norm,
                    normed: x,
                },
                stream,
            )?;
        }

        let routed_in = if mtp_cfg.shortcut_moe {
            let shortcut = self.ws.rows("shortcut", 0, rows, d, 2)?;
            let sc_norm = self
                .core
                .moe
                .shortcut_norm
                .context("MTP shortcut_moe=true lacks shortcut_moe_pre_norm")?;
            unsafe {
                t.decode_phase
                    .rmsnorm_hidden
                    .launch(rows, eps, shortcut, sc_norm, shortcut, stream)?;
            }
            shortcut
        } else {
            x
        };

        let add_extra = &self.progs.add_rmsnorm_extra;
        let mtp_norm = self.core.final_norm;
        let shared_w = self.cfg.moe.expert_hidden_dim * self.cfg.moe.num_shared_experts;
        LocalLatentCoord::run(
            &self.cfg,
            t.decode_phase,
            &self.progs.clamped_relu2_shared,
            shared_w,
            &self.ws,
            self.core.moe,
            experts,
            true,
            cuteafd_transport::ExpertV2SourceKind::Decode,
            None,
            self.cfg.n_layers,
            routed_in,
            x,
            delta,
            Some(extra),
            rows,
            t.sm_count,
            stream,
            |routed_out, shared_out| {
                // Single FP32 residual + routed + shared combine -> mtp_norm into `x`
                // (`x` feeds BOTH the target FP32 lm_head AND next draft step feedback!).
                unsafe {
                    add_extra.launch(
                        AddRmsNormBatch {
                            rows,
                            eps,
                            residual,
                            delta: routed_out,
                            extra_delta: Some(shared_out),
                            weight: mtp_norm,
                            normed: x,
                        },
                        stream,
                    )?;
                }
                Ok(())
            },
        )?;

        ensure!(
            t.logits.bytes >= rows * t.vocab * 4,
            "NemoChonk MTP logits buffer smaller than {rows} x {}",
            t.vocab
        );
        let head = t
            .decode_phase
            .bf16(d, t.vocab, NemoChonkProjectionOutput::F32)?;
        let draft_argmax = self.ws.rows("draft.argmax", 0, rows, 1, 4)?;
        let draft_status = self.ws.rows("draft.argmax_status", 0, rows, 1, 4)?;
        unsafe {
            head.launch(rows, x, t.head_weight, t.logits, stream)?;
            t.library.cuda_logits_greedy_f32_async(
                t.logits.ptr,
                rows,
                t.vocab,
                t.vocab,
                draft_argmax.ptr,
                std::ptr::null_mut(),
                draft_status.ptr,
                stream,
            )?;
        }
        Ok(())
    }

    fn run_forward_body(
        &self,
        t: &Target<'_, 'a>,
        experts: &mut RoutedExperts<'a>,
        rows: usize,
        width: usize,
    ) -> Result<DeviceLogits> {
        let stream = self.pages.stream().raw;
        match t.graphs {
            Some(graphs) => {
                let key = Key {
                    section: MTP_DRAFT_STEP_SECTION,
                    rows,
                    route: Route::DraftStep,
                    geometry: GraphGeometry::paged(width, width, true),
                };
                // SAFETY: rank-local MTP step over persistent workspace, weights, pages, logits, and MtpExperts.
                unsafe {
                    graphs.run(
                        t.head_rank,
                        key,
                        stream,
                        experts,
                        |_| self.ws.last_indexer_block(),
                        |experts| self.forward_body(t, experts, rows, width),
                        |_, saved| self.ws.restore_last_indexer_block(saved),
                    )?;
                }
            }
            None => self.forward_body(t, experts, rows, width)?,
        }
        let argmax = self.ws.plane("draft.argmax")?;
        let status = self.ws.plane("draft.argmax_status")?;
        Ok(DeviceLogits {
            ptr: t.logits.ptr,
            rows,
            vocab: t.vocab,
            stride: t.vocab,
            stream,
            greedy: Some((argmax.ptr, status.ptr)),
        })
    }

    /// Startup capture-only prewarm for head-rank MTP `DraftRecords` and `DraftStep`.
    pub fn prewarm(
        &self,
        t: &Target<'_, 'a>,
        experts: &mut RoutedExperts<'a>,
        rows: usize,
        width: usize,
        record_catchup: bool,
        record_step: bool,
    ) -> Result<()> {
        if record_catchup {
            self.run_records_body(t, rows, width)?;
        }
        if record_step {
            let _ = self.run_forward_body(t, experts, rows, width)?;
        }
        Ok(())
    }

    fn forward(
        &self,
        t: &Target<'_, 'a>,
        experts: &mut RoutedExperts<'a>,
        tables: &MtpTables,
        inputs: &[Input],
    ) -> Result<DeviceLogits> {
        self.ws.reset_step_state();
        self.stage_host_or_device(t, tables, inputs, None, None, None)?;
        let rows = tables.tokens.len();
        self.run_forward_body(t, experts, rows, tables.width)
    }

    pub fn update(&self, t: &Target<'_, 'a>, source: Source, catchups: &[Catchup]) -> Result<()> {
        let plane = match source {
            Source::Prefill => self.ws.plane("capture")?,
            Source::Verify => t.verify,
        };
        let row_b = self.cfg.dim * 2;
        catch_up(
            &self.pages.cache,
            catchups,
            self.ws.rows,
            &mut |rows, inputs, pending| {
                if !rows.is_empty() {
                    let tables =
                        MtpTables::build(rows, self.pages.pages(), self.context.div_ceil(PAGE))?;
                    self.records(t, &tables, inputs, Some(plane))?;
                }
                let copies = pending
                    .iter()
                    .map(|&(page, row)| {
                        Ok((
                            self.pages.sidecar(page as usize)?,
                            view(plane, row * row_b, row_b)?,
                            row_b,
                        ))
                    })
                    .collect::<Result<Vec<_>>>()?;
                // SAFETY: source rows copied into each slot's sidecar in stream order.
                unsafe { copy_device_ordered_batch(t.library, &copies, self.pages.stream().raw) }
            },
        )
    }

    /// Zero-host-round-trip device-side MTP drafting (`#3372` / `#989`):
    /// enqueues all `1..=depth` steps on GPU using `cuda_logits_greedy_f32_async` inside the
    /// graphed `DraftStep` + `embed_device_ids` between steps, performing ONE single stream-ordered
    /// D2H download of all drafted IDs and finite-status words at the end of the round.
    pub fn draft_device(
        &self,
        t: &Target<'_, 'a>,
        experts: &mut RoutedExperts<'a>,
        proposals: &[Propose],
    ) -> Result<Vec<Vec<u32>>> {
        let lib = t.library;
        let stream = self.pages.stream().raw;
        let argmax = self.ws.plane("draft.argmax")?;
        let argmax_status = self.ws.plane("draft.argmax_status")?;
        let ids_plane = self.ws.plane("draft.ids")?;
        let status_plane = self.ws.plane("draft.status")?;
        let total_rows = std::cell::Cell::new(0usize);

        draft_chains_device(
            &self.pages.cache,
            proposals,
            &mut |_step, rows, inputs, prev_rows, gather_index| {
                let n = rows.len();
                let tables =
                    MtpTables::build(rows, self.pages.pages(), self.context.div_ceil(PAGE))?;
                self.ws.reset_step_state();
                self.stage_host_or_device(t, &tables, inputs, None, prev_rows, gather_index)?;
                let _ = self.run_forward_body(t, experts, n, tables.width)?;
                let bytes = n * 4;
                let off = total_rows.get();
                let dst_ids = view(ids_plane, off * 4, bytes)?;
                let dst_status = view(status_plane, off * 4, bytes)?;
                let src_ids = view(argmax, 0, bytes)?;
                let src_status = view(argmax_status, 0, bytes)?;
                // SAFETY: `argmax` and `argmax_status` were just written on `stream`; destinations
                // are disjoint slices inside `draft.ids` and `draft.status`.
                unsafe {
                    copy_device_ordered(lib, dst_ids, src_ids, bytes, stream)?;
                    copy_device_ordered(lib, dst_status, src_status, bytes, stream)?;
                }
                total_rows.set(off + n);
                Ok(())
            },
            &mut |expected_total| {
                let got_rows = total_rows.get();
                ensure!(
                    got_rows == expected_total,
                    "NemoChonk MTP device draft row tally mismatch ({got_rows} != {expected_total})"
                );
                if expected_total == 0 {
                    return Ok(Vec::new());
                }
                self.pages.stream().drain()?;
                crate::shared::spark_waves::healthy()?;
                let bytes = expected_total * 4;
                let mut host_ids = vec![0u8; bytes];
                let mut host_status = vec![0u8; bytes];
                lib.copy_d2h_quiescent(&mut host_ids, view(ids_plane, 0, bytes)?)?;
                lib.copy_d2h_quiescent(&mut host_status, view(status_plane, 0, bytes)?)?;
                let mut out = Vec::with_capacity(expected_total);
                for (i, (id_b, st_b)) in host_ids
                    .chunks_exact(4)
                    .zip(host_status.chunks_exact(4))
                    .enumerate()
                {
                    let status = u32::from_le_bytes(st_b.try_into().unwrap());
                    ensure!(
                        status == 0,
                        "NemoChonk MTP device greedy selection row {i} encountered non-finite logits (status={status})"
                    );
                    let tok = u32::from_le_bytes(id_b.try_into().unwrap());
                    ensure!(
                        (tok as usize) < t.vocab,
                        "NemoChonk MTP device greedy token {tok} outside vocab {}",
                        t.vocab
                    );
                    out.push(tok);
                }
                Ok(out)
            },
        )
    }

    pub fn draft(
        &self,
        t: &Target<'_, 'a>,
        experts: &mut RoutedExperts<'a>,
        proposals: &[Propose],
        select: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>,
    ) -> Result<Vec<Vec<u32>>> {
        draft_chains(&self.pages.cache, proposals, &mut |rows, inputs| {
            let tables =
                MtpTables::build(rows, self.pages.pages(), self.context.div_ceil(PAGE))?;
            let logits = self.forward(t, experts, &tables, inputs)?;
            let positions: Vec<u64> = rows.iter().map(|(r, _)| (r.position + 1) as u64).collect();
            select(&logits, &positions)
        })
    }
}

pub(super) fn catch_up<O: PageOrder>(
    cache: &NextnCache<O>,
    catchups: &[Catchup],
    capacity: usize,
    launch: &mut dyn FnMut(&[(Row, &[i32])], &[Input], &[(u32, usize)]) -> Result<()>,
) -> Result<()> {
    for c in catchups.iter().filter(|c| c.start == 0) {
        let fresh = cache.table().frontier(c.slot).ok() == Some(0);
        if !fresh {
            cache.reset(c.slot)?;
        }
    }
    for block in blocks(catchups, capacity) {
        let mut planned: Vec<(Update, usize)> = Vec::with_capacity(block.len());
        let result = (|| -> Result<()> {
            for &(index, offset, rows) in &block {
                let c = &catchups[index];
                let update = cache
                    .table()
                    .update(c.slot, c.start + offset, &c.tokens[offset..offset + rows])?;
                planned.push((update, c.first + offset));
            }
            let rows: Vec<(Row, &[i32])> = planned
                .iter()
                .flat_map(|(u, _)| u.rows.iter().map(move |row| (*row, u.pages.as_slice())))
                .collect();
            let inputs: Vec<Input> = planned
                .iter()
                .flat_map(|(u, first)| {
                    u.rows.iter().map(move |row| match row.hidden {
                        Hidden::Sidecar(page) => Input::Sidecar(page),
                        Hidden::Target(n) => Input::Source(first + n),
                        Hidden::Feedback => unreachable!("catch-up updates never read feedback"),
                    })
                })
                .collect();
            let pending: Vec<(u32, usize)> = planned
                .iter()
                .map(|(u, first)| (u.pending.page, first + u.pending.source))
                .collect();
            launch(&rows, &inputs, &pending)
        })();
        let ok = result.is_ok();
        for (update, _) in planned {
            cache.table().finish(update, ok)?;
        }
        result?;
    }
    Ok(())
}

/// Pure chain scheduler for zero-host-round-trip device-side MTP drafting: enqueues all
/// `0..max_depth` steps (supplying `prev_rows` and optional shrinking `gather_index` for
/// `embed_device_ids`), then downloads all `total` selected token IDs once and unpacks them
/// per proposal. Always rewinds provisional chain allocations before returning.
#[allow(clippy::type_complexity)]
pub(super) fn draft_chains_device<O: PageOrder>(
    cache: &NextnCache<O>,
    proposals: &[Propose],
    enqueue_step: &mut dyn FnMut(
        usize,
        &[(Row, &[i32])],
        &[Input],
        Option<usize>,
        Option<&[u32]>,
    ) -> Result<()>,
    download_all: &mut dyn FnMut(usize) -> Result<Vec<u32>>,
) -> Result<Vec<Vec<u32>>> {
    let mut out = vec![Vec::new(); proposals.len()];
    let mut chains: Vec<(usize, Chain)> = Vec::new();
    let result = (|| -> Result<()> {
        for (index, p) in proposals.iter().enumerate().filter(|(_, p)| p.depth > 0) {
            chains.push((
                index,
                cache.table().chain(p.slot, p.frontier, p.anchor, p.depth)?,
            ));
        }
        let depth = chains.iter().map(|(_, c)| c.depth()).max().unwrap_or(0);
        if depth == 0 {
            return Ok(());
        }
        let mut previous: Vec<Option<usize>> = vec![None; chains.len()];
        let mut prev_rows: Option<usize> = None;
        let mut step_live: Vec<Vec<usize>> = Vec::with_capacity(depth);
        let mut total_rows = 0usize;

        for step in 0..depth {
            let mut rows: Vec<(Row, &[i32])> = Vec::new();
            let mut inputs = Vec::new();
            let mut live = Vec::new();
            let mut gather_indices: Vec<u32> = Vec::new();
            for (k, (_, chain)) in chains
                .iter()
                .enumerate()
                .filter(|(_, (_, c))| c.depth() > step)
            {
                let row = if step == 0 {
                    chain.first
                } else {
                    // Device-side selection supplies the real token ID on GPU via `embed_device_ids`;
                    // `Chain::row` uses `token` only to populate `Row.token`.
                    chain.row(step, 0)?
                };
                match row.hidden {
                    Hidden::Sidecar(page) => inputs.push(Input::Sidecar(page)),
                    Hidden::Feedback => {
                        let prev = previous[k].context("MTP feedback without previous step")?;
                        inputs.push(Input::Feedback(prev));
                        gather_indices.push(u32::try_from(prev)?);
                    }
                    Hidden::Target(_) => unreachable!("draft chains never read target rows"),
                }
                rows.push((row, chain.pages.as_slice()));
                live.push(k);
            }
            let identity_gather = step == 0
                || gather_indices
                    .iter()
                    .enumerate()
                    .all(|(i, &idx)| idx as usize == i);
            let gather_slice = (!identity_gather).then_some(gather_indices.as_slice());
            enqueue_step(step, &rows, &inputs, prev_rows, gather_slice)?;
            prev_rows = Some(live.len());
            total_rows += live.len();
            for (row, &k) in live.iter().enumerate() {
                previous[k] = Some(row);
            }
            step_live.push(live);
        }

        let tokens = download_all(total_rows)?;
        ensure!(
            tokens.len() == total_rows,
            "NemoChonk MTP device download returned {} tokens for {total_rows} drafted rows",
            tokens.len()
        );
        let mut cursor = 0usize;
        for live in step_live {
            for k in live {
                out[chains[k].0].push(tokens[cursor]);
                cursor += 1;
            }
        }
        Ok(())
    })();
    let mut table = cache.table();
    for (_, chain) in chains {
        table.rewind(chain)?;
    }
    result.map(|()| out)
}

pub(super) fn draft_chains<O: PageOrder>(
    cache: &NextnCache<O>,
    proposals: &[Propose],
    forward: &mut dyn FnMut(&[(Row, &[i32])], &[Input]) -> Result<Vec<u32>>,
) -> Result<Vec<Vec<u32>>> {
    let mut out = vec![Vec::new(); proposals.len()];
    let mut chains: Vec<(usize, Chain)> = Vec::new();
    let result = (|| -> Result<()> {
        for (index, p) in proposals.iter().enumerate().filter(|(_, p)| p.depth > 0) {
            chains.push((
                index,
                cache.table().chain(p.slot, p.frontier, p.anchor, p.depth)?,
            ));
        }
        let depth = chains.iter().map(|(_, c)| c.depth()).max().unwrap_or(0);
        let mut previous: Vec<Option<usize>> = vec![None; chains.len()];
        for step in 0..depth {
            let mut rows: Vec<(Row, &[i32])> = Vec::new();
            let mut inputs = Vec::new();
            let mut live = Vec::new();
            for (k, (index, chain)) in chains
                .iter()
                .enumerate()
                .filter(|(_, (_, c))| c.depth() > step)
            {
                let row = if step == 0 {
                    chain.first
                } else {
                    chain.row(step, *out[*index].last().context("MTP chain token")?)?
                };
                inputs.push(match row.hidden {
                    Hidden::Sidecar(page) => Input::Sidecar(page),
                    Hidden::Feedback => {
                        Input::Feedback(previous[k].context("MTP feedback without previous step")?)
                    }
                    Hidden::Target(_) => unreachable!("draft chains never read target rows"),
                });
                rows.push((row, chain.pages.as_slice()));
                live.push(k);
            }
            let tokens = forward(&rows, &inputs)?;
            ensure!(
                tokens.len() == live.len(),
                "NemoChonk MTP selection length differs from live chains"
            );
            for (row, (&k, token)) in live.iter().zip(tokens).enumerate() {
                out[chains[k].0].push(token);
                previous[k] = Some(row);
            }
        }
        Ok(())
    })();
    let mut table = cache.table();
    for (_, chain) in chains {
        table.rewind(chain)?;
    }
    result.map(|()| out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(position: usize, destination: i64) -> Row {
        Row {
            slot: 0,
            position,
            token: 42,
            hidden: Hidden::Feedback,
            destination,
        }
    }

    #[test]
    fn mtp_tables_are_per_row_independent() -> Result<()> {
        let (a, b) = ([5, 9, 11], [3]);
        let t = MtpTables::build(&[(row(130, 11 * 64 + 2), &a), (row(0, 3 * 64), &b)], 2048, 4096)?;
        assert_eq!(t.width, 64);
        assert_eq!(t.request_ids, [0, 1]);
        assert_eq!(t.seqlens, [131, 1]);
        assert_eq!(t.page_table[..4], [5, 9, 11, 0]);
        assert_eq!(t.page_table[64..66], [3, 0]);
        assert_eq!(t.slots, [11 * 64 + 2, 3 * 64]);
        let encoded = t.encoded();
        assert_eq!(
            encoded.map(|(k, _)| k),
            ["dsa.slots", "request_ids", "page_table", "seqlens"]
        );
        Ok(())
    }

    #[test]
    fn gather_merges_adjacent_runs() {
        use Input::{Feedback, Sidecar, Source};
        assert_eq!(
            gather(&[Sidecar(4), Source(0), Source(1), Feedback(3), Feedback(4)]),
            [(Sidecar(4), 0, 1), (Source(0), 1, 2), (Feedback(3), 3, 2)]
        );
    }

    #[test]
    fn draft_records_publish_row_packed_gqa_rows_identity() -> Result<()> {
        let cfg = crate::families::nemochonk::options::tests::nano_config();
        let bf16 = draft_records_for(&cfg, GqaPlaneKvLayout::Bf16)?;
        assert_eq!(
            bf16,
            DraftRecords::new(
                DraftSpecies::NativeMtp,
                KvRecords::GqaRows {
                    layout: GqaRowKvLayout::Bf16,
                    kv_heads: cfg.n_kv_heads,
                    head_dim: cfg.head_dim,
                },
            )
        );
        let fp8 = draft_records_for(&cfg, GqaPlaneKvLayout::Fp8)?;
        assert_eq!(
            fp8,
            DraftRecords::new(
                DraftSpecies::NativeMtp,
                KvRecords::GqaRows {
                    layout: GqaRowKvLayout::Fp8,
                    kv_heads: cfg.n_kv_heads,
                    head_dim: cfg.head_dim,
                },
            )
        );
        assert_ne!(bf16, fp8);
        assert_eq!(bf16.to_string(), "native_mtp:gqa_rows-bf16-v1[1x256]");
        assert_eq!(fp8.to_string(), "native_mtp:gqa_rows-fp8-v1[1x256]");
        assert!(!bf16.to_string().contains("gqa_planes"), "got {bf16}");
        assert!(
            draft_records_for(&cfg, GqaPlaneKvLayout::I8).is_err(),
            "unsupported i8 draft KV must fail closed"
        );
        Ok(())
    }

    struct NoopOrder;
    impl PageOrder for NoopOrder {
        fn enqueue(&self, _: &[TailCopy]) -> Result<()> {
            Ok(())
        }
        fn drain(&self) -> Result<()> {
            Ok(())
        }
    }

    #[test]
    fn draft_chains_device_batches_heterogeneous_depths_with_one_download_and_rewinds_on_error()
        -> Result<()>
    {
        let table = NextnPages::new(16 * PAGE, 4, 4 * PAGE, 0x1234, DRAFTS, 64)?;
        let cache = NextnCache::new(table, NoopOrder);
        // Seed committed frontiers for slots 0, 1, 2.
        for slot in 0..3 {
            cache.table().reset(slot)?;
            cache.table().admit(slot, 64)?;
            let update = cache.table().update(slot, 0, &[10, 11, 12, 13])?;
            cache.table().finish(update, true)?;
        }
        let proposals = [
            Propose { slot: 0, frontier: 4, anchor: 100, depth: 2 },
            Propose { slot: 1, frontier: 4, anchor: 200, depth: 1 },
            Propose { slot: 2, frontier: 4, anchor: 300, depth: 3 },
            Propose { slot: 3, frontier: 0, anchor: 0, depth: 0 },
        ];
        let mut recorded_steps: Vec<(usize, usize, Option<usize>, Option<Vec<u32>>)> = Vec::new();
        let mut downloads = 0usize;
        let out = draft_chains_device(
            &cache,
            &proposals,
            &mut |step, rows, _inputs, prev_rows, gather_index| {
                recorded_steps.push((
                    step,
                    rows.len(),
                    prev_rows,
                    gather_index.map(|s| s.to_vec()),
                ));
                Ok(())
            },
            &mut |total| {
                downloads += 1;
                assert_eq!(total, 6);
                // Step 0: [s0_d0, s1_d0, s2_d0]; Step 1: [s0_d1, s2_d1]; Step 2: [s2_d2]
                Ok(vec![101, 201, 301, 102, 302, 303])
            },
        )?;
        assert_eq!(downloads, 1, "device-side MTP must download all steps in ONE round-trip");
        assert_eq!(
            recorded_steps,
            vec![
                (0, 3, None, None),
                (1, 2, Some(3), Some(vec![0, 2])),
                (2, 1, Some(2), Some(vec![1])),
            ]
        );
        assert_eq!(out, vec![vec![101, 102], vec![201], vec![301, 302, 303], vec![]]);

        // Homogeneous depths use identity gather (`None`, zero index upload).
        let homo = [
            Propose { slot: 0, frontier: 4, anchor: 100, depth: 3 },
            Propose { slot: 1, frontier: 4, anchor: 200, depth: 3 },
        ];
        let mut homo_indices = Vec::new();
        let out_h = draft_chains_device(
            &cache,
            &homo,
            &mut |_, _, _, _, idx| {
                homo_indices.push(idx.map(|s| s.to_vec()));
                Ok(())
            },
            &mut |total| Ok((0..total as u32).map(|x| 500 + x).collect()),
        )?;
        assert_eq!(homo_indices, vec![None, None, None]);
        assert_eq!(out_h, vec![vec![500, 502, 504], vec![501, 503, 505]]);

        // Failure rewinds provisional chain pages so subsequent proposals still succeed.
        let err = draft_chains_device(
            &cache,
            &homo,
            &mut |step, _, _, _, _| {
                if step == 1 {
                    anyhow::bail!("injected step-1 failure");
                }
                Ok(())
            },
            &mut |_| unreachable!(),
        );
        assert!(err.is_err());
        assert_eq!(cache.table().frontier(0)?, 4);
        assert_eq!(cache.table().frontier(1)?, 4);
        Ok(())
    }
}
