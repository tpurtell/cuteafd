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
        rank0_tokens: Buffer,
        rank0_embed: Buffer,
        embedding: &'r TokenEmbedding<'a>,
        peer: &'r PeerExchange<'a>,
        slot: usize,
    },
}

/// Target resources borrowed by one MTP call on the head GPU (`0` on 1×RTX, `1` on 2×RTX).
pub struct Target<'r, 'a> {
    pub library: &'a NativeLibrary,
    pub decode_phase: &'r PhasePrograms<'a>,
    pub embedding: TargetEmbed<'r, 'a>,
    pub head_weight: Buffer,
    pub logits: Buffer,
    pub vocab: usize,
    /// Target decode workspace final-normed hidden rows (`x`) from the last verify/decode step.
    pub verify: Buffer,
    pub sm_count: usize,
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

    fn stage(
        &self,
        t: &Target<'_, 'a>,
        tables: &MtpTables,
        inputs: &[Input],
        source: Option<Buffer>,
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
        match &t.embedding {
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
                rank0_tokens,
                rank0_embed,
                embedding,
                peer,
                slot,
            } => {
                let bytes = rows * d * 2;
                let r0_tokens = view(*rank0_tokens, 0, rows * 4)?;
                let r0_embed = view(*rank0_embed, 0, bytes)?;
                rank0_device.run(|| {
                    embedding.embed(&tables.tokens, r0_tokens, 1, r0_embed, *rank0_stream)
                })?;
                peer.push(0, *slot, r0_embed.ptr, bytes)?;
                peer.wait(1, *slot)?;
                let recv = view(peer.recv_buffer(1, *slot)?, 0, bytes)?;
                // SAFETY: peer wait ordered `recv` on head rank's stream; `dst_embed` is disjoint.
                unsafe { copy_device_ordered(lib, dst_embed, recv, bytes, stream)? };
                peer.signal(1, *slot)?;
                peer.wait(0, *slot)?;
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
        // SAFETY: `residual`, `delta`, `x`, `extra`, `eh_in`, `eh_right`, and optional `shortcut`
        // are bounds-checked `[rows, *]` BF16 views of `self.ws` on `stream`'s device; all weight
        // handles live in `self.core` on the same device and every op is ordered on `stream`.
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

    fn records(
        &self,
        t: &Target<'_, 'a>,
        tables: &MtpTables,
        inputs: &[Input],
        source: Option<Buffer>,
    ) -> Result<()> {
        self.stage(t, tables, inputs, source)?;
        let rows = tables.tokens.len();
        self.glue(t, rows)?;
        let mtp_cfg = self.cfg.mtp.as_ref().context("missing mtp config")?;
        let batch = self.dsa_batch(rows, tables.width)?;
        // SAFETY: `self.stage` and `self.glue` populated `self.ws` on `stream`; `self.ws`,
        // `self.core.dsa`, and `self.pages` caches reside on `stream`'s device and outlive work.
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

    fn forward(
        &self,
        t: &Target<'_, 'a>,
        experts: &mut RoutedExperts<'a>,
        tables: &MtpTables,
        inputs: &[Input],
    ) -> Result<DeviceLogits> {
        self.ws.reset_step_state();
        self.stage(t, tables, inputs, None)?;
        let rows = tables.tokens.len();
        let stream = self.pages.stream().raw;
        let d = self.cfg.dim;
        let eps = self.cfg.norm_eps as f32;
        let mtp_cfg = self.cfg.mtp.as_ref().context("missing mtp config")?;

        self.glue(t, rows)?;
        let batch = self.dsa_batch(rows, tables.width)?;
        let residual = self.ws.rows("residual", 0, rows, d, 2)?;
        let x = self.ws.rows("x", 0, rows, d, 2)?;
        let delta = self.ws.rows("delta", 0, rows, d, 2)?;
        let extra = self.ws.rows("extra", 0, rows, d, 2)?;

        // SAFETY: `self.stage` and `self.glue` populated `self.ws` on `stream`; `residual`, `x`,
        // and `delta` are bounds-checked `[rows, d]` BF16 views of `self.ws` on `stream`'s device
        // and `self.pages` / `self.core` retain all cache and weight buffers through completion.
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
            // SAFETY: `shortcut` is a bounds-checked `[rows, d]` BF16 view of `self.ws` populated
            // by `self.glue` on `stream`, and `sc_norm` is resident on the same device.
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
        let combine = |routed_out, shared_out| {
            // Single FP32 residual + routed + shared combine -> mtp_norm into `x`
            // (`x` feeds BOTH the target FP32 lm_head AND next draft step feedback!).
            // SAFETY: `residual`, `routed_out` (`"delta"`), `shared_out` (`"extra"`), and
            // `x` (`normed`) are disjoint `[rows, d]` BF16 views on distinct named planes
            // of `self.ws`; `LocalLatentCoord::run` invokes `combine` on `stream` strictly
            // after `routed_in`/`shared_in` are last read and after `routed_out`/
            // `shared_out` are populated (so overwriting `x` and in-place `residual` is
            // ordered on `stream`), and `mtp_norm` is resident on this device.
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
        };
        // SAFETY: `routed_in` (`"shortcut"` when `mtp_cfg.shortcut_moe`, else read-only alias of
        // `x`), `shared_in` (`x`, matching `SLOT_X` in `rotated_inputs` populated by `self.stage`),
        // `routed_out` (`delta`), and `shared_out_override` (`Some(extra)`) are bounds-checked
        // `[rows, d]` BF16 views on distinct named planes of `self.ws`, all disjoint from
        // `self.ws`'s `"stage"`, `"scratch"`, and `"rotated_inputs"` planes; `self.ws` is
        // exclusively ordered on MTP `stream` (no concurrent stream writing live reads or touching
        // its outputs/scratch), and `self.core.moe` and `experts` own resident MTP weights on
        // `stream`'s active device and outlive queued work.
        unsafe {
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
                combine,
            )?;
        }

        ensure!(
            t.logits.bytes >= rows * t.vocab * 4,
            "NemoChonk MTP logits buffer smaller than {rows} x {}",
            t.vocab
        );
        let head = t
            .decode_phase
            .bf16(d, t.vocab, NemoChonkProjectionOutput::F32)?;
        // SAFETY: `t.logits.bytes >= rows * t.vocab * 4` was checked above; `x` is a live
        // `[rows, d]` BF16 view in `self.ws` and `t.head_weight` is resident on `stream`'s device.
        unsafe { head.launch(rows, x, t.head_weight, t.logits, stream)? };
        Ok(DeviceLogits {
            ptr: t.logits.ptr,
            rows,
            vocab: t.vocab,
            stride: t.vocab,
            stream,
            greedy: None,
        })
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
}
