//! Native 1-layer MoE MTP executor for NemoChonk (`mtp_layers.0`, `depth=1..=3`).
//!
//! Architecture (training-true, matching M0-GPU parity & RFC §2.1):
//! - Glue: `residual = mtp_linear(cat(rmsnorm(embed, mtp_norm_e), rmsnorm(hidden, mtp_norm_h)))`
//! - Pre-attention shortcut (Nano `shortcut_moe=true`): `shortcut = residual` (saved BEFORE
//!   attention residual add; never aliased post-attention!).
//! - Attention: `attn_out = DSA_Sparse_MQA(rmsnorm(residual, attention_norm))` (NoPE, topk=2048,
//!   132 B planar FP8 indexer cache, `bf16`, `fp8` or `i8` draft KV cache).
//! - Post-attention: `residual += attn_out; ffn_in = rmsnorm(residual, ffn_norm)`.
//! - LatentMoE (`shared::latent_moe::run_latent_moe_layer` over `mtp_layers.0.experts.*`):
//!   `routed_in = rmsnorm(shortcut, shortcut_moe_pre_norm)` when `shortcut_moe=true` else `ffn_in`,
//!   `shared_in = ffn_in`, combined in FP32 via `add_rmsnorm(has_extra_delta=true, residual,
//!   routed_out, shared_out, mtp_norm)` -> `x` (also fed back on draft steps `1..depth`).
//! - Head: target FP32 `lm_head` (`output.weight`).
//!
//! Cache protocol reuses `shared::speculation::nextn::{NextnCache, NextnPages}` verbatim so
//! catch-up, provisional rollback, and exact prefix-cache snapshots match the target byte-for-byte.
pub use crate::shared::speculation::nextn::driver::{Catchup, Propose, Source};
pub(super) use crate::shared::speculation::nextn::driver::{catch_up, draft_chains, Input};
use crate::shared::speculation::nextn::driver::gather;
use super::{
    experts::RoutedExperts,
    graphs::{JoinedGraphs, Key, Route, MTP_DRAFT_STEP_SECTION, MTP_RECORDS_SECTION},
    layers::{
        project_head, project_linear, rotated_inputs_bytes, run_dsa_attention,
        run_dsa_records_only, CompactOverrides, DsaBatch, LocalLatentCoord, SLOT_EH_IN,
    },
    programs::{MtpPrograms, PhasePrograms},
    split_head::{HeadInput, SplitHead},
    state::{indexer_page_slices, KvRows},
    weights::{LinearWeight, MtpCoreWeights, RankWeights},
    workspace::{MtpDraftStaging, Workspace},
};
use crate::shared::{
    decode_graph::GraphGeometry,
    memory::{
        device::{copy_device_ordered, copy_device_ordered_batch, Allocation, Device, Stream},
        Tag,
    },
    peer_split::PeerExchange,
    prefix::view,
    speculation::nextn::{Chain, Hidden, NextnCache, NextnPages, PageOrder, Row},
    token_io::{DeviceLogits, TokenEmbedding},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{DraftRecords, DraftSpecies, GqaPlaneKvLayout, GqaRowServingLayout, KvRecords};
use cuteafd_engine::{
    media::{MediaChunk, RequestMedia},
    prefix::{DraftPageAttachment, DraftPageId, TailCopy},
};
use cuteafd_ffi::{
    nemochonk::AddRmsNormBatch, CuteafdDeviceBuffer as Buffer, NativeLibrary,
};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader_nemochonk::families::nemochonk::{cache, config::NemoChonkConfig};
use cuteafd_loader_placement::serving_capacity::decode_graph_key::decode_page_stride;
use std::{ffi::c_void, rc::Rc};

/// Maximum native MTP chain depth (`params.json: mtp.depth = 3`).
pub const DRAFTS: usize = 3;

const PAGE: usize = cache::PAGE_ROWS as usize;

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
    kv: KvRows,
    indexer_page: usize,
    sidecar: usize,
    library: &'a NativeLibrary,
    stream: Rc<Stream<'a>>,
}

impl Backing<'_> {
    fn indexer_page(&self, page: usize) -> Result<Buffer> {
        ensure!(page < self.kv.pages(), "NemoChonk MTP indexer page {page} outside pool");
        let base = self.kv.bytes() + page * self.indexer_page;
        view(self.allocation.buffer, base, self.indexer_page)
    }

    fn indexer_page_rows(&self, page: usize, rows: usize) -> Result<Vec<Buffer>> {
        indexer_page_slices(self.indexer_page(page)?, rows)
    }

    fn sidecar(&self, page: usize) -> Result<Buffer> {
        ensure!(page < self.kv.pages(), "NemoChonk MTP sidecar page {page} outside pool");
        let base = self.kv.bytes() + self.kv.pages() * self.indexer_page + page * self.sidecar;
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
            let kv_src = self.kv.prefix(from, copy.rows)?;
            let kv_dst = self.kv.prefix(to, copy.rows)?;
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

/// Published prefix identity uses the same row layout as the draft loader.
pub fn draft_records_for(cfg: &NemoChonkConfig, draft_kv: GqaPlaneKvLayout) -> DraftRecords {
    DraftRecords::new(
        DraftSpecies::NativeMtp,
        KvRecords::gqa_serving_rows(cache::mtp_kv_row_layout(draft_kv), cfg.n_kv_heads, cfg.head_dim),
    )
}

/// Shared NextN draft page pool over `Backing<'a>` (shared between `NemoChonkMtp` and `NemoChonkPrefix`).
pub struct MtpPages<'a> {
    cache: NextnCache<Backing<'a>>,
    records: DraftRecords,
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
        let draft_row = cache::mtp_kv_row_layout(draft_kv);
        let planned = cache::MtpPages::new(cfg, draft_kv)?
            .context("NemoChonk MTP pages requested without mtp config in params.json")?;
        let kv_page = usize::try_from(planned.kv_page_bytes())?;
        let program = super::programs::kv_format_draft(draft_kv)?;
        ensure!(
            kv_page == program.page_bytes(PAGE)?,
            "NemoChonk MTP loader page {kv_page} B differs from {} writer/reader ABI",
            program.as_str()
        );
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
            kv: KvRows::new(program, pool_pages, view(allocation.buffer, 0, pool_pages * kv_page)?)?,
            allocation,
            indexer_page,
            sidecar,
            library: device.library,
            stream,
        };
        Ok(Self {
            cache: NextnCache::new(table, backing),
            records: draft_records_for(cfg, draft_kv),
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
        self.backing().kv.pages()
    }
    pub fn page_bytes(&self) -> usize {
        let b = self.backing();
        b.kv.page_bytes() + b.indexer_page + b.sidecar
    }

    /// Contiguous planar FP8 indexer cache operand (`[pages, 8448]`).
    pub fn indexer_cache(&self) -> Result<Buffer> {
        let b = self.backing();
        view(
            b.allocation.buffer,
            b.kv.bytes(),
            b.kv.pages() * b.indexer_page,
        )
    }

    /// Leading `rows` (`1..=64`) KV rows in draft physical `page`.
    pub fn kv_page_rows(&self, page: usize, rows: usize) -> Result<Buffer> {
        self.backing().kv.prefix(page, rows)
    }

    /// Leading `rows` (`1..=64`) planar FP8 indexer views (`[0..rows*128]` E4M3 keys +
    /// `[8192..8192+rows*4]` FP32 scales when `rows < 64`) in draft physical `page`.
    pub fn indexer_page_rows(&self, page: usize, rows: usize) -> Result<Vec<Buffer>> {
        self.backing().indexer_page_rows(page, rows)
    }

    pub fn sidecar(&self, page: usize) -> Result<Buffer> {
        self.backing().sidecar(page)
    }

    pub fn draft_records(&self) -> DraftRecords {
        self.records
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
            crate::shared::prefix::cuda_copy::range(self.backing().kv.prefix(p, PAGE)?),
            crate::shared::prefix::cuda_copy::range(self.backing().indexer_page(p)?),
            crate::shared::prefix::cuda_copy::range(self.sidecar(p)?),
        ])
    }

    pub fn owner(&self) -> Rc<Allocation<'a>> {
        self.backing().allocation.clone()
    }
}

fn layout_identity(cfg: &NemoChonkConfig, draft_row: GqaRowServingLayout, pool_pages: usize) -> u64 {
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

/// The target's vocabulary head, which the drafter borrows.
pub enum TargetHead<'r, 'a> {
    /// Whole on the head GPU, with room for its logits.
    Whole { weight: LinearWeight, logits: Buffer },
    /// Half on each GPU.
    Split(SplitHead<'r, 'a>),
}

/// Target resources borrowed by one MTP call on the head GPU (`0` on 1×RTX, `1` on 2×RTX).
pub struct Target<'r, 'a> {
    pub library: &'a NativeLibrary,
    pub head_rank: usize,
    pub decode_phase: &'r PhasePrograms<'a>,
    pub target_weights: &'r RankWeights<'a>,
    pub embedding: TargetEmbed<'r, 'a>,
    pub head: TargetHead<'r, 'a>,
    pub vocab: usize,
    /// Target decode workspace final-normed hidden rows (`x`) from the last verify/decode step.
    pub verify: Buffer,
    pub sm_count: usize,
    pub graphs: Option<&'r JoinedGraphs<'a>>,
}

/// Slice shifted prompt vision embeddings (`position + 1`) for an MTP catch-up batch.
///
/// Each MTP catch-up row at `position` pairs target hidden state `h[position]` with the
/// input embedding of prompt token `position + 1`. Rows past `media.prompt_len()` (decode
/// tokens) or text-only slots contribute no vision rows.
pub(super) fn shifted_media_chunk(
    rows: &[(Row, &[i32])],
    slot_media: &[Option<RequestMedia>],
) -> Result<MediaChunk> {
    let mut out = MediaChunk::default();
    let mut single = MediaChunk::default();
    for (idx, (row, _)) in rows.iter().enumerate() {
        let Some(media) = slot_media.get(row.slot).and_then(Option::as_ref) else {
            continue;
        };
        if media.spans().is_empty() {
            continue;
        }
        let pos = row.position + 1;
        if pos >= media.prompt_len() {
            continue;
        }
        media.write_chunk(pos, pos + 1, &mut single)?;
        if !single.indices.is_empty() {
            out.indices.push(u32::try_from(idx)?);
            out.features.extend_from_slice(&single.features);
        }
    }
    Ok(out)
}

/// Native 1-layer MoE MTP executor mounted on the head GPU.
pub struct NemoChonkMtp<'a> {
    pub pages: Rc<MtpPages<'a>>,
    weights: RankWeights<'a>,
    core: MtpCoreWeights,
    progs: MtpPrograms<'a>,
    ws: Workspace<'a>,
    draft_staging: MtpDraftStaging<'a>,
    draft_in_use: std::cell::Cell<bool>,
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
        let draft_staging = MtpDraftStaging::allocate(device.library, cfg, context, decode_rows)?;
        device.run(|| {
            // SAFETY: MTP stream is live and idle on this device.
            unsafe { ws.reserve_mtp_uploads(device.library, pages.stream().raw) }
        })?;
        Ok(Self {
            pages,
            weights,
            core,
            progs,
            ws,
            draft_staging,
            draft_in_use: std::cell::Cell::new(false),
            cfg: cfg.clone(),
            context,
        })
    }

    fn compact(&self) -> CompactOverrides<'_, 'a> {
        CompactOverrides {
            trellis: self.progs.trellis.as_ref(),
            block_fp8: self.progs.block_fp8.as_ref(),
        }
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

    pub fn draft_staging(&self) -> &MtpDraftStaging<'a> {
        &self.draft_staging
    }

    #[allow(clippy::too_many_arguments)]
    fn stage_host_or_device(
        &self,
        t: &Target<'_, 'a>,
        tables: &MtpTables,
        inputs: &[Input],
        source: Option<Buffer>,
        device_prev_rows: Option<usize>,
        gather_index: Option<&[u32]>,
        draft_step: Option<usize>,
        media: &MediaChunk,
    ) -> Result<()> {
        let (lib, stream, d) = (t.library, self.pages.stream().raw, self.cfg.dim);
        let rows = tables.tokens.len();
        ensure!(
            rows == inputs.len() && rows <= self.ws.rows,
            "NemoChonk MTP launch of {rows} rows exceeds {}",
            self.ws.rows
        );
        let mtp_cfg = self.cfg.mtp.as_ref().context("missing mtp config")?;
        // SAFETY: head-rank MTP workspace planes are ordered on `stream` behind previous readers;
        // when `draft_step == Some(step)`, disjoint per-step pinned staging avoids any inter-step wait.
        unsafe {
            stage_mtp_table_uploads(
                lib,
                &self.ws,
                &self.cfg,
                mtp_cfg.dsa.n_heads,
                tables,
                t.decode_phase.mxfp8.is_some(),
                draft_step.map(|step| (&self.draft_staging, step)),
                stream,
            )?;
        }
        let dst_embed = self.ws.rows("residual", 0, rows, d, 2)?;
        match device_prev_rows {
            None => match &t.embedding {
                TargetEmbed::Local(embedding) => {
                    if let Some(step) = draft_step {
                        ensure!(
                            tables.tokens.iter().all(|&tok| (tok as usize) < t.vocab),
                            "NemoChonk MTP token id outside vocab {}",
                            t.vocab
                        );
                        let tok_bytes: Vec<u8> =
                            tables.tokens.iter().flat_map(|x| x.to_le_bytes()).collect();
                        // SAFETY: step-0 disjoint pinned staging writes `ws.tokens` before gather on `stream`.
                        unsafe {
                            self.draft_staging.upload(
                                lib,
                                step,
                                "tokens",
                                self.ws.plane("tokens")?,
                                &tok_bytes,
                                stream,
                            )?;
                            embedding.embed_device_ids(
                                self.ws.rows("tokens", 0, rows, 1, 4)?,
                                None,
                                rows,
                                1,
                                None,
                                dst_embed,
                                stream,
                            )?;
                        }
                    } else {
                        embedding.embed(
                            &tables.tokens,
                            self.ws.rows("tokens", 0, rows, 1, 4)?,
                            1,
                            dst_embed,
                            stream,
                        )?;
                    }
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
                    if let Some(step) = draft_step {
                        ensure!(
                            tables.tokens.iter().all(|&tok| (tok as usize) < t.vocab),
                            "NemoChonk MTP TP2 token id outside vocab {}",
                            t.vocab
                        );
                        let tok_bytes: Vec<u8> =
                            tables.tokens.iter().flat_map(|x| x.to_le_bytes()).collect();
                        let r0_tokens_plane = rank0_ws.plane("tokens")?;
                        rank0_device.run(|| {
                            // SAFETY: portable pinned staging step 0 -> `rank0_ws.tokens` ordered on `rank0_stream`.
                            unsafe {
                                self.draft_staging.upload(
                                    lib,
                                    step,
                                    "tokens",
                                    r0_tokens_plane,
                                    &tok_bytes,
                                    *rank0_stream,
                                )?;
                                embedding.embed_device_ids(
                                    r0_tokens,
                                    None,
                                    rows,
                                    1,
                                    None,
                                    r0_embed,
                                    *rank0_stream,
                                )
                            }
                        })?;
                    } else {
                        rank0_device.run(|| {
                            embedding.embed(&tables.tokens, r0_tokens, 1, r0_embed, *rank0_stream)
                        })?;
                    }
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
                            // SAFETY: per-step disjoint staging writes `draft.index` on `stream` before gather.
                            unsafe {
                                stage_mtp_gather_index(
                                    lib,
                                    self.ws.plane("draft.index")?,
                                    idx,
                                    draft_step.map(|step| (&self.draft_staging, step)),
                                    stream,
                                )?;
                            }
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
                                // SAFETY: `rank0_ws.tokens` is unused on device-id steps and ordered on
                                // `rank0_stream`; per-step portable pinned staging avoids inter-step wait.
                                unsafe {
                                    stage_mtp_gather_index(
                                        lib,
                                        rank0_ws.plane("tokens")?,
                                        idx,
                                        draft_step.map(|step| (&self.draft_staging, step)),
                                        *rank0_stream,
                                    )?;
                                }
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
        if !media.indices.is_empty() {
            // `eh_in` (`[rows, 2*d]` BF16) and `stage` are unused until `glue` / DSA records.
            let features = view(self.ws.plane("eh_in")?, 0, rows * d * 2)?;
            let indices = view(self.ws.plane("stage")?, 0, rows * 4)?;
            crate::shared::vision::still::inject(
                self.pages.stream(),
                media,
                features,
                indices,
                dst_embed,
                rows,
                d,
            )?;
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
                &self.weights,
                self.compact(),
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

    fn dsa_batch(&self, rows: usize, width: usize) -> Result<DsaBatch<'_>> {
        Ok(DsaBatch {
            kv: super::layers::DsaKv::rows(self.pages.backing().kv, &self.progs.kv_write, &self.progs.sparse_mqa)?,
            indexer_cache: Some(self.pages.indexer_cache()?),
            table_batch: rows,
            table_width: width,
            table_stride: width,
            segments: &[],
        })
    }

    fn records_body(&self, t: &Target<'_, 'a>, rows: usize, width: usize) -> Result<()> {
        self.glue(t, rows)?;
        let mtp_cfg = self.cfg.mtp.as_ref().context("missing mtp config")?;
        let batch = self.dsa_batch(rows, width)?;
        // SAFETY: `self.stage` and `self.glue` populated `self.ws` on `stream`; `self.ws`,
        // `self.core.dsa`, and `self.pages` caches reside on `stream`'s device and outlive work.
        unsafe {
            run_dsa_records_only(
                &self.cfg,
                t.decode_phase,
                &self.weights,
                self.compact(),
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
        media: &MediaChunk,
    ) -> Result<()> {
        self.stage_host_or_device(t, tables, inputs, source, None, None, None, media)?;
        let rows = tables.tokens.len();
        self.run_records_body(t, rows, tables.width)
    }

    /// Rank-local MTP step body: `glue -> DSA+indexer -> add_rmsnorm -> LatentMoE (MtpExperts) ->
    /// add_rmsnorm_extra -> lm_head -> cuda_logits_greedy_f32_async` into fixed `draft.argmax` /
    /// `draft.argmax_status` planes (after the body, in [`SplitHead`], when the head is split) so ALL 3 draft steps
    /// share ONE `DraftStep` CUDA graph per `(rows, width)`.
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

        // SAFETY: `self.stage` and `self.glue` populated `self.ws` on `stream`; `residual`, `x`,
        // and `delta` are bounds-checked `[rows, d]` BF16 views of `self.ws` on `stream`'s device
        // and `self.pages` / `self.core` retain all cache and weight buffers through completion.
        unsafe {
            run_dsa_attention(
                &self.cfg,
                t.decode_phase,
                &self.weights,
                self.compact(),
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
            // of `self.ws`; `LocalLatentCoord::with_coord` invokes `combine` on `stream` strictly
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
            LocalLatentCoord::with_coord(
                &self.cfg,
                t.decode_phase,
                &self.progs.clamped_relu2_shared,
                shared_w,
                &self.weights,
                self.compact(),
                &self.ws,
                self.core.moe,
                experts,
                true,
                cuteafd_transport::ExpertV2SourceKind::Decode,
                None,
                |coord| crate::shared::latent_moe::run_latent_moe_layer(coord, self.cfg.n_layers, |_| Ok(())),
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

        // A split head runs after this body: its halves are graphs of their own on both cards.
        let TargetHead::Whole { weight, logits } = t.head else { return Ok(()) };
        ensure!(
            logits.bytes >= rows * t.vocab * 4,
            "NemoChonk MTP logits buffer smaller than {rows} x {}",
            t.vocab
        );
        let draft_argmax = self.ws.rows("draft.argmax", 0, rows, 1, 4)?;
        let draft_status = self.ws.rows("draft.argmax_status", 0, rows, 1, 4)?;
        // SAFETY: `logits.bytes >= rows * t.vocab * 4` was checked above; `x`, `draft_argmax`,
        // and `draft_status` are live bounds-checked views in `self.ws` and `weight` is
        // resident on `stream`'s device.
        unsafe {
            project_head(
                t.decode_phase,
                t.target_weights,
                &self.ws,
                rows,
                weight,
                x,
                logits,
                stream,
            )?;
            t.library.cuda_logits_greedy_f32_async(
                logits.ptr,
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
        match &t.head {
            TargetHead::Whole { logits, .. } => Ok(DeviceLogits {
                ptr: logits.ptr,
                rows,
                vocab: t.vocab,
                stride: t.vocab,
                stream,
                greedy: Some((argmax.ptr.cast_const(), status.ptr.cast_const()).into()),
            }),
            TargetHead::Split(head) => {
                let x = self.ws.rows("x", 0, rows, self.cfg.dim, 2)?;
                // SAFETY: the body above ordered `x` on `stream`, the head card's lane stream; this step's
                // embedding exchange released both decode-lane slots.
                unsafe { head.run(HeadInput::Draft, rows, x, Some([argmax, status])) }
            }
        }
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
        self.stage_host_or_device(
            t,
            tables,
            inputs,
            None,
            None,
            None,
            None,
            &MediaChunk::default(),
        )?;
        let rows = tables.tokens.len();
        self.run_forward_body(t, experts, rows, tables.width)
    }

    pub fn update(
        &self,
        t: &Target<'_, 'a>,
        source: Source,
        catchups: &[Catchup],
        slot_media: &[Option<RequestMedia>],
    ) -> Result<()> {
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
                    let media = shifted_media_chunk(rows, slot_media)?;
                    self.records(t, &tables, inputs, Some(plane), &media)?;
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
    /// enqueues all `1..=depth` steps asynchronously on GPU using disjoint per-step pinned host
    /// staging (`nemochonk.mtp.draft.staging`, zero inter-step `cudaEventSynchronize` waits) +
    /// `cuda_logits_greedy_f32_async` inside the graphed `DraftStep` + `embed_device_ids` between
    /// steps, performing ONE stream drain + ONE single D2H copy of the packed `draft.result` plane
    /// (`[ids | status]`) at the end of the round.
    ///
    /// On any error before the happy-path drain completes, this method does NOT drain `head` or
    /// `rank 0` directly: `MtpDraftStaging` stays unreleased (`Dirty`) and the error propagates up
    /// to `NemoChonkExecution::terminal_teardown`, which publishes peer abort and quiesces Spark
    /// before draining compute streams (or retaining/quarantining pinned staging on drain failure).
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
        let result_plane = self.ws.plane("draft.result")?;
        let max_draft_rows = DRAFTS * self.ws.rows;
        let half_bytes = max_draft_rows * 4;
        let is_peer = matches!(t.embedding, TargetEmbed::Peer { .. });

        run_device_draft_round(
            &self.pages.cache,
            &self.draft_staging,
            &self.draft_in_use,
            self.pages.stream(),
            is_peer,
            proposals,
            |step, off, rows, inputs, prev_rows, gather_index| {
                let n = rows.len();
                let tables =
                    MtpTables::build(rows, self.pages.pages(), self.context.div_ceil(PAGE))?;
                self.ws.reset_step_state();
                self.stage_host_or_device(
                    t,
                    &tables,
                    inputs,
                    None,
                    prev_rows,
                    gather_index,
                    Some(step),
                    &MediaChunk::default(),
                )?;
                let _ = self.run_forward_body(t, experts, n, tables.width)?;
                let bytes = n * 4;
                let dst_ids = view(result_plane, off * 4, bytes)?;
                let dst_status = view(result_plane, half_bytes + off * 4, bytes)?;
                let src_ids = view(argmax, 0, bytes)?;
                let src_status = view(argmax_status, 0, bytes)?;
                // SAFETY: `argmax` and `argmax_status` were just written on `stream`; destinations
                // are disjoint slices inside `draft.result`'s `[ids | status]` halves.
                unsafe {
                    copy_device_ordered(lib, dst_ids, src_ids, bytes, stream)?;
                    copy_device_ordered(lib, dst_status, src_status, bytes, stream)?;
                }
                Ok(())
            },
            |expected_total| {
                crate::shared::spark_waves::healthy()?;
                read_draft_results(lib, result_plane, max_draft_rows, expected_total, t.vocab)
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

/// Device-side MTP draft round lifecycle shared between [`NemoChonkMtp::draft_device`] and CPU
/// failure-injection fixture tests:
/// - Fails closed unless `draft_staging` is `Idle` and no round is already in progress.
/// - On happy path, drains `head_stream` once, verifies no TP2 abortable wait timed out (so
///   `head_stream`'s drain causally follows rank 0's staging H2D copies), marks `draft_staging`
///   `Idle`, and downloads results.
/// - On ANY error or unwind before happy-path drain succeeds, NEVER drains compute streams here:
///   seals any in-flight `draft_staging` as `Dirty` and propagates the error to the execution
///   owner (`NemoChonkExecution::terminal_teardown`) for strict peer-abort -> Spark-quiesce ->
///   stream-drain ordering.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_device_draft_round<O: PageOrder>(
    cache: &NextnCache<O>,
    draft_staging: &MtpDraftStaging<'_>,
    draft_in_use: &std::cell::Cell<bool>,
    head_stream: &Stream<'_>,
    is_peer: bool,
    proposals: &[Propose],
    mut enqueue_step: impl FnMut(
        usize,
        usize,
        &[(Row, &[i32])],
        &[Input],
        Option<usize>,
        Option<&[u32]>,
    ) -> Result<()>,
    mut finish_drained: impl FnMut(usize) -> Result<Vec<u32>>,
) -> Result<Vec<Vec<u32>>> {
    draft_staging.ensure_idle()?;
    ensure!(
        !draft_in_use.replace(true),
        "NemoChonk MTP draft_device re-entered while per-step staging is in use"
    );
    struct DraftRoundGuard<'m, 'a> {
        in_use: &'m std::cell::Cell<bool>,
        staging: &'m MtpDraftStaging<'a>,
    }
    impl Drop for DraftRoundGuard<'_, '_> {
        fn drop(&mut self) {
            self.staging.mark_unreleased_on_error();
            self.in_use.set(false);
        }
    }
    let _round_guard = DraftRoundGuard {
        in_use: draft_in_use,
        staging: draft_staging,
    };
    let total_rows = std::cell::Cell::new(0usize);
    draft_chains_device(
        cache,
        proposals,
        &mut |step, rows, inputs, prev_rows, gather_index| {
            let off = total_rows.get();
            enqueue_step(step, off, rows, inputs, prev_rows, gather_index)?;
            total_rows.set(off + rows.len());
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
            head_stream.drain()?;
            if is_peer {
                head_stream.device.library.check_peer_wait_timeout()?;
            }
            // Happy-path head drain completed all head H2D copies and (with no peer wait timeout)
            // causally follows rank 0's `peer.push(0, ffn_slot)` -> rank 1's `peer.wait(1, ffn_slot)`,
            // so all per-step pinned staging slices on both ranks are now quiescent.
            draft_staging.mark_drained()?;
            finish_drained(expected_total)
        },
    )
}

/// Upload MTP table planes (`dsa.slots`, `request_ids`, `page_table`, `seqlens`) and optional
/// `rotated_inputs` into `ws` on `stream`. When `staged == Some((draft_staging, step))`, all
/// uploads copy from step `step`'s disjoint pinned slice via `copy_host_buffer_h2d_async`
/// directly into the fixed graphed operands (zero `cudaEventSynchronize` waits across steps);
/// otherwise uses `ws.upload` (`copy_h2d_reserved`, for catch-up / single-step oracle calls).
///
/// # Safety
/// `ws` and `stream` belong to the current device; prior readers of `ws` are ordered on `stream`.
/// When `staged` is `Some`, step `step`'s slice must have no live concurrent GPU reader.
#[allow(clippy::too_many_arguments)]
unsafe fn stage_mtp_table_uploads(
    lib: &NativeLibrary,
    ws: &Workspace<'_>,
    cfg: &NemoChonkConfig,
    idx_heads: usize,
    tables: &MtpTables,
    mxfp8: bool,
    staged: Option<(&MtpDraftStaging<'_>, usize)>,
    stream: *mut c_void,
) -> Result<()> {
    for (plane, data) in tables.encoded() {
        match staged {
            Some((draft_staging, step)) => {
                // SAFETY: caller ensures `ws`/`stream` belong to the current device and step's
                // staging slice has no live concurrent GPU reader.
                unsafe {
                    draft_staging.upload(lib, step, plane, ws.plane(plane)?, &data, stream)?;
                }
            }
            None => {
                // SAFETY: caller ensures `ws`/`stream` belong to the current device with prior
                // readers ordered on `stream`.
                unsafe {
                    ws.upload(lib, plane, &data, stream)?;
                }
            }
        }
    }
    if mxfp8 {
        let bytes = rotated_inputs_bytes(ws, cfg, idx_heads, tables.tokens.len())?;
        match staged {
            Some((draft_staging, step)) => {
                // SAFETY: caller ensures `ws`/`stream` belong to the current device and step's
                // `rotated_inputs` staging slice has no live concurrent GPU reader.
                unsafe {
                    draft_staging.upload(
                        lib,
                        step,
                        "rotated_inputs",
                        ws.plane("rotated_inputs")?,
                        &bytes,
                        stream,
                    )?;
                }
            }
            None => {
                // SAFETY: caller ensures `ws`/`stream` belong to the current device with prior
                // readers ordered on `stream`.
                unsafe {
                    ws.upload(lib, "rotated_inputs", &bytes, stream)?;
                }
            }
        }
    }
    Ok(())
}

/// Upload a shrinking-gather index vector into `dst` on `stream` (from step `step`'s disjoint
/// pinned staging slice when `staged == Some`, else `copy_h2d_reserved`).
///
/// # Safety
/// `dst` and `stream` belong to the current device; prior readers of `dst` are ordered on `stream`.
unsafe fn stage_mtp_gather_index(
    lib: &NativeLibrary,
    dst: Buffer,
    idx: &[u32],
    staged: Option<(&MtpDraftStaging<'_>, usize)>,
    stream: *mut c_void,
) -> Result<()> {
    let bytes: Vec<u8> = idx.iter().flat_map(|x| x.to_le_bytes()).collect();
    match staged {
        Some((draft_staging, step)) => {
            // SAFETY: caller ensures `dst`/`stream` belong to the current device and step's
            // `draft.index` staging slice has no live concurrent GPU reader.
            unsafe { draft_staging.upload(lib, step, "draft.index", dst, &bytes, stream) }
        }
        None => {
            // SAFETY: caller ensures `dst`/`stream` belong to the current device with prior
            // readers ordered on `stream`.
            unsafe { lib.copy_h2d_reserved(dst, &bytes, stream) }
        }
    }
}

/// Download and validate `expected_total` drafted `(id, status)` pairs packed in `draft.result`
/// (`[ids (max_rows * 4 B) | status (max_rows * 4 B)]`) with ONE single quiescent D2H copy.
fn read_draft_results(
    lib: &NativeLibrary,
    result_plane: Buffer,
    max_rows: usize,
    expected_total: usize,
    vocab: usize,
) -> Result<Vec<u32>> {
    if expected_total == 0 {
        return Ok(Vec::new());
    }
    ensure!(
        expected_total <= max_rows,
        "NemoChonk MTP draft result count {expected_total} exceeds capacity {max_rows}"
    );
    let half_bytes = max_rows
        .checked_mul(4)
        .context("NemoChonk MTP draft result half overflow")?;
    let bytes = expected_total * 4;
    let copy_bytes = half_bytes
        .checked_add(bytes)
        .context("NemoChonk MTP draft result copy overflow")?;
    ensure!(
        result_plane.bytes >= half_bytes * 2,
        "NemoChonk MTP draft.result plane {} B smaller than {} B",
        result_plane.bytes,
        half_bytes * 2
    );
    let mut host = vec![0u8; copy_bytes];
    lib.copy_d2h_quiescent(&mut host, view(result_plane, 0, copy_bytes)?)?;
    let host_ids = &host[..bytes];
    let host_status = &host[half_bytes..half_bytes + bytes];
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
            (tok as usize) < vocab,
            "NemoChonk MTP device greedy token {tok} outside vocab {vocab}"
        );
        out.push(tok);
    }
    Ok(out)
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
    fn k1_draft_tail_copy_retains_row_metadata_and_planar_indexer_boundaries() -> Result<()> {
        use cuteafd_ffi::nemochonk::NemoChonkKvFormat;
        let cfg = crate::families::nemochonk::options::tests::nano_config();
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Rc::new(Stream::new(device)?);
        let pages = MtpPages::new(&cfg, GqaPlaneKvLayout::I8, 16, 4, 4 * PAGE, 64, stream.clone())?;
        let backing = pages.backing();
        let kv = backing.kv.operand(NemoChonkKvFormat::I8, None)?;
        assert_eq!(kv.bytes, 16 * PAGE * 544);
        assert_eq!(pages.indexer_cache()?.ptr as usize, kv.ptr as usize + kv.bytes);
        assert!(backing.kv.operand(NemoChonkKvFormat::Fp8, None).is_err());
        let rows = 13;
        let kv_full = PAGE * 544;
        let idx_full = PAGE * 132;
        let sidecar = cfg.dim * 2;
        let regions = [
            (pages.kv_page_rows(0, PAGE)?, pages.kv_page_rows(15, PAGE)?, kv_full, vec![0..rows * 544]),
            (backing.indexer_page(0)?, backing.indexer_page(15)?, idx_full,
                vec![0..rows * 128, PAGE * 128..PAGE * 128 + rows * 4]),
            (pages.sidecar(0)?, pages.sidecar(15)?, sidecar, vec![0..sidecar]),
        ];
        for (src, dst, bytes, _) in &regions {
            assert_eq!((src.bytes, dst.bytes), (*bytes, *bytes));
            library.copy_h2d(*src, &vec![0x35; *bytes])?;
            library.copy_h2d(*dst, &vec![0xac; *bytes])?;
        }
        backing.enqueue(&[TailCopy { from: 0, to: 15, rows, owner: None }])?;
        for (_, dst, bytes, copied) in regions {
            let mut actual = vec![0; bytes];
            stream.copy_d2h(&mut actual, dst)?;
            let mut expected = vec![0xac; bytes];
            for range in copied {
                expected[range].fill(0x35);
            }
            assert!(actual == expected, "incorrect tail copy for {bytes}-byte region");
        }
        Ok(())
    }

    #[test]
    fn draft_records_publish_row_packed_gqa_rows_identity() -> Result<()> {
        use cuteafd_core::GqaRowKvLayout;
        let cfg = crate::families::nemochonk::options::tests::nano_config();
        let bf16 = draft_records_for(&cfg, GqaPlaneKvLayout::Bf16);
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
        let fp8 = draft_records_for(&cfg, GqaPlaneKvLayout::Fp8);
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
        let i8 = draft_records_for(&cfg, GqaPlaneKvLayout::I8);
        assert_eq!(i8.to_string(), "native_mtp:gqa_rows-i8-v1[1x256]");
        assert_ne!(i8, fp8);
        assert_ne!(i8, bf16);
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

    #[test]
    fn depth_3_draft_staging_enqueues_with_zero_inter_step_host_waits_including_shrinking_gathers()
        -> Result<()>
    {
        use crate::families::nemochonk::workspace::DraftStagingState;
        use cuteafd_loader_nemochonk::families::nemochonk::workspace as loader_ws;

        let cfg = crate::families::nemochonk::options::tests::nano_config();
        let mtp_cfg = cfg.mtp.as_ref().context("nano config has mtp")?;
        let context = 4 * PAGE;
        let decode_rows = 8usize;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let peer_stream = Stream::new(device)?;
        let ws = Workspace::mtp(device, &cfg, context, decode_rows, decode_rows)?;
        let rank0_ws = Workspace::mtp(device, &cfg, context, decode_rows, decode_rows)?;
        // Separate `MtpDraftStaging` allocations for 1×RTX local vs 2×RTX TP2 phases so each
        // `(step, plane)` slice is uploaded at most once per round across distinct payloads.
        let local_staging = MtpDraftStaging::allocate(&library, &cfg, context, decode_rows)?;
        let tp2_staging = MtpDraftStaging::allocate(&library, &cfg, context, decode_rows)?;
        let expected_staging =
            loader_ws::mtp_draft_staging_bytes(&cfg, decode_rows as u64, context as u64)?;
        assert_eq!(local_staging.total_bytes() as u64, expected_staging);
        assert_eq!(tp2_staging.total_bytes() as u64, expected_staging);
        // SAFETY: fixture device 0 owns `ws`, `rank0_ws`, `stream`, and `peer_stream` for the
        // duration of this test.
        unsafe {
            ws.reserve_mtp_uploads(&library, stream.raw)?;
            rank0_ws.reserve_mtp_uploads(&library, peer_stream.raw)?;
        }

        // Negative control: reusing `ws.upload` (`copy_h2d_reserved`) twice without a drain MUST
        // trigger `cudaEventSynchronize` ('S' + 'L') in the fixture, proving this test detects waits.
        let before_ctrl = fixture.events()?;
        // SAFETY: `ws` and `stream` are live on fixture device 0; `stream.drain()` follows below.
        unsafe {
            ws.upload(&library, "seqlens", &1i32.to_le_bytes(), stream.raw)?;
            ws.upload(&library, "seqlens", &2i32.to_le_bytes(), stream.raw)?;
        }
        let ctrl_issued = &fixture.events()?[before_ctrl.len()..];
        assert!(
            ctrl_issued.contains('S') && ctrl_issued.contains('L'),
            "expected reserved H2D reuse without drain to trigger cudaEventSynchronize, got: {ctrl_issued}"
        );
        stream.drain()?;

        // Seed 4 slots (slot 3 has frontier 5 so Phase 2 tables differ from Phase 1 as well).
        let table = NextnPages::new(16 * PAGE, 4, context, 0x5678, DRAFTS, decode_rows)?;
        let cache = NextnCache::new(table, NoopOrder);
        for slot in 0..4 {
            cache.table().reset(slot)?;
            cache.table().admit(slot, 64)?;
            let seed: &[u32] = if slot == 3 {
                &[10, 11, 12, 13, 14]
            } else {
                &[10, 11, 12, 13]
            };
            let update = cache.table().update(slot, 0, seed)?;
            cache.table().finish(update, true)?;
        }

        // Phase 1 (1×RTX local): un-drained `mtp_update` on reserved planes immediately followed by
        // depth-3 shrinking-gather draft round (`depths = [2, 1, 3]`, anchors `[100, 200, 300]`,
        // gathers `[None, Some([0, 2]), Some([1])]`) via production `run_device_draft_round`.
        let catchup_tables = MtpTables::build(&[(row(3, 3), &[0])], 16, context / PAGE)?;
        // SAFETY: `ws` and `stream` are live on fixture device 0 and drained at the end of Phase 1.
        unsafe {
            stage_mtp_table_uploads(
                &library,
                &ws,
                &cfg,
                mtp_cfg.dsa.n_heads,
                &catchup_tables,
                true,
                None,
                stream.raw,
            )?;
            ws.upload(&library, "tokens", &99u32.to_le_bytes(), stream.raw)?;
        }

        let local_proposals = [
            Propose { slot: 0, frontier: 4, anchor: 100, depth: 2 },
            Propose { slot: 1, frontier: 4, anchor: 200, depth: 1 },
            Propose { slot: 2, frontier: 4, anchor: 300, depth: 3 },
        ];
        let mut local_tables: Vec<MtpTables> = Vec::new();
        let mut local_gathers: Vec<Option<Vec<u32>>> = Vec::new();
        let local_in_use = std::cell::Cell::new(false);

        let before_local = fixture.events()?;
        let _ = run_device_draft_round(
            &cache,
            &local_staging,
            &local_in_use,
            &stream,
            false,
            &local_proposals,
            |step, _off, rows, _inputs, prev_rows, gather_index| {
                let tables = MtpTables::build(rows, 16, context / PAGE)?;
                // SAFETY: each `(step, plane)` slice in `local_staging` is disjoint and drained by
                // `run_device_draft_round` before release.
                unsafe {
                    stage_mtp_table_uploads(
                        &library,
                        &ws,
                        &cfg,
                        mtp_cfg.dsa.n_heads,
                        &tables,
                        true,
                        Some((&local_staging, step)),
                        stream.raw,
                    )?;
                    if prev_rows.is_none() {
                        let tok_bytes: Vec<u8> =
                            tables.tokens.iter().flat_map(|x| x.to_le_bytes()).collect();
                        local_staging.upload(
                            &library,
                            step,
                            "tokens",
                            ws.plane("tokens")?,
                            &tok_bytes,
                            stream.raw,
                        )?;
                    } else if let Some(idx) = gather_index {
                        stage_mtp_gather_index(
                            &library,
                            ws.plane("draft.index")?,
                            idx,
                            Some((&local_staging, step)),
                            stream.raw,
                        )?;
                    }
                }
                assert_eq!(local_staging.state(), DraftStagingState::InFlight);
                // No host synchronization may occur during any of the 3 enqueue steps.
                let issued_so_far = &fixture.events()?[before_local.len()..];
                assert_eq!(
                    issued_so_far.matches('S').count(),
                    0,
                    "local step {step} must not synchronize stream before final drain: {issued_so_far}"
                );
                assert_eq!(
                    issued_so_far.matches('L').count(),
                    0,
                    "local step {step} must not trigger cudaEventSynchronize: {issued_so_far}"
                );
                local_tables.push(tables);
                local_gathers.push(gather_index.map(|s| s.to_vec()));
                Ok(())
            },
            |total| {
                // `run_device_draft_round` just ran the single final drain and released staging.
                assert_eq!(local_staging.state(), DraftStagingState::Idle);
                let issued_after_drain = &fixture.events()?[before_local.len()..];
                assert_eq!(
                    issued_after_drain.matches('L').count(),
                    0,
                    "local round must never trigger cudaEventSynchronize: {issued_after_drain}"
                );
                assert_eq!(
                    issued_after_drain.matches('S').count(),
                    1,
                    "local round must run exactly one final stream drain: {issued_after_drain}"
                );
                assert_eq!(
                    issued_after_drain.matches('Q').count(),
                    18,
                    "expected 3x5 table/rotated + 1 tokens + 2 gather async H2D copies: {issued_after_drain}"
                );
                Ok((0..total as u32).map(|x| 10 + x).collect())
            },
        )?;
        assert_eq!(local_staging.state(), DraftStagingState::Idle);
        assert_eq!(local_tables.len(), 3);
        assert_eq!(local_gathers, vec![None, Some(vec![0, 2]), Some(vec![1])]);

        // Phase 2 (2×RTX TP2): completely separate `tp2_staging` allocation + distinct per-step
        // payloads (`depths = [1, 2, 2, 3]`, anchors `[401, 502, 603, 704]`, non-identity gathers
        // `[None, Some([1, 2, 3]), Some([2])]`), staging head tables on `stream` and rank-0 tokens /
        // gather indices ONLY once per `(step, plane)` on `peer_stream`.
        // SAFETY: `ws`, `rank0_ws`, `stream`, and `peer_stream` are live on fixture device 0 and
        // drained after Phase 2 below.
        unsafe {
            stage_mtp_table_uploads(
                &library,
                &ws,
                &cfg,
                mtp_cfg.dsa.n_heads,
                &catchup_tables,
                true,
                None,
                stream.raw,
            )?;
            rank0_ws.upload(&library, "tokens", &77u32.to_le_bytes(), peer_stream.raw)?;
        }

        let tp2_proposals = [
            Propose { slot: 0, frontier: 4, anchor: 401, depth: 1 },
            Propose { slot: 1, frontier: 4, anchor: 502, depth: 2 },
            Propose { slot: 2, frontier: 4, anchor: 603, depth: 2 },
            Propose { slot: 3, frontier: 5, anchor: 704, depth: 3 },
        ];
        let mut tp2_tables: Vec<MtpTables> = Vec::new();
        let mut tp2_gathers: Vec<Option<Vec<u32>>> = Vec::new();

        let before_tp2 = fixture.events()?;
        let _ = draft_chains_device(
            &cache,
            &tp2_proposals,
            &mut |step, rows, _inputs, prev_rows, gather_index| {
                let tables = MtpTables::build(rows, 16, context / PAGE)?;
                // SAFETY: each `(step, plane)` slice in `tp2_staging` is disjoint and drained
                // before `tp2_staging` is released at the end of Phase 2.
                unsafe {
                    stage_mtp_table_uploads(
                        &library,
                        &ws,
                        &cfg,
                        mtp_cfg.dsa.n_heads,
                        &tables,
                        true,
                        Some((&tp2_staging, step)),
                        stream.raw,
                    )?;
                    if prev_rows.is_none() {
                        let tok_bytes: Vec<u8> =
                            tables.tokens.iter().flat_map(|x| x.to_le_bytes()).collect();
                        tp2_staging.upload(
                            &library,
                            step,
                            "tokens",
                            rank0_ws.plane("tokens")?,
                            &tok_bytes,
                            peer_stream.raw,
                        )?;
                        // Negative control: attempting to reuse `(step=0, "tokens")` on another
                        // undrained stream before drain MUST fail closed even with identical bytes.
                        let dup_err = tp2_staging
                            .upload(
                                &library,
                                step,
                                "tokens",
                                ws.plane("tokens")?,
                                &tok_bytes,
                                stream.raw,
                            )
                            .unwrap_err();
                        assert!(
                            dup_err.to_string().contains("already in flight before drain"),
                            "expected double-use of step-0 tokens slice to fail closed, got: {dup_err:#}"
                        );
                    } else if let Some(idx) = gather_index {
                        stage_mtp_gather_index(
                            &library,
                            rank0_ws.plane("tokens")?,
                            idx,
                            Some((&tp2_staging, step)),
                            peer_stream.raw,
                        )?;
                        // Negative control: reusing `(step, "draft.index")` before drain MUST fail closed.
                        let dup_err = stage_mtp_gather_index(
                            &library,
                            ws.plane("draft.index")?,
                            idx,
                            Some((&tp2_staging, step)),
                            stream.raw,
                        )
                        .unwrap_err();
                        assert!(
                            dup_err.to_string().contains("already in flight before drain"),
                            "expected double-use of step-{step} draft.index slice to fail closed, got: {dup_err:#}"
                        );
                    }
                }
                tp2_tables.push(tables);
                tp2_gathers.push(gather_index.map(|s| s.to_vec()));
                Ok(())
            },
            &mut |total| {
                let issued_before_drain = &fixture.events()?[before_tp2.len()..];
                assert_eq!(
                    issued_before_drain.matches('S').count(),
                    0,
                    "TP2 depth-3 MTP enqueue must not synchronize host before final drain: {issued_before_drain}"
                );
                assert_eq!(
                    issued_before_drain.matches('L').count(),
                    0,
                    "TP2 depth-3 MTP enqueue must not trigger cudaEventSynchronize: {issued_before_drain}"
                );
                assert_eq!(
                    issued_before_drain.matches('Q').count(),
                    18,
                    "expected 3x5 head tables + 1 rank0 tokens + 2 rank0 gather async H2D copies: {issued_before_drain}"
                );

                // Drain both streams before marking `tp2_staging` quiescent.
                stream.drain()?;
                peer_stream.drain()?;
                tp2_staging.mark_drained()?;
                let issued_after_drain = &fixture.events()?[before_tp2.len()..];
                assert_eq!(
                    issued_after_drain.matches('L').count(),
                    0,
                    "no event synchronizations should occur across TP2 final drain: {issued_after_drain}"
                );
                assert_eq!(
                    issued_after_drain.matches('S').count(),
                    2,
                    "expected only the two explicit TP2 final stream drains: {issued_after_drain}"
                );
                Ok((0..total as u32).map(|x| 50 + x).collect())
            },
        )?;
        assert_eq!(tp2_staging.state(), DraftStagingState::Idle);
        assert_eq!(tp2_tables.len(), 3);
        assert_eq!(tp2_gathers, vec![None, Some(vec![1, 2, 3]), Some(vec![2])]);

        // Verify Phase 1 (`local_staging`) and Phase 2 (`tp2_staging`) retained distinct,
        // uncorrupted disjoint per-step pinned payloads across all 3 steps.
        let local_tok0: Vec<u8> =
            local_tables[0].tokens.iter().flat_map(|x| x.to_le_bytes()).collect();
        let tp2_tok0: Vec<u8> =
            tp2_tables[0].tokens.iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_ne!(local_tok0, tp2_tok0);
        assert_eq!(local_staging.slice(0, "tokens", local_tok0.len())?, local_tok0);
        assert_eq!(tp2_staging.slice(0, "tokens", tp2_tok0.len())?, tp2_tok0);
        for (staging, tables, label) in [
            (&local_staging, &local_tables, "local"),
            (&tp2_staging, &tp2_tables, "tp2"),
        ] {
            for (step, t) in tables.iter().enumerate() {
                for (plane, expected) in t.encoded() {
                    assert_eq!(
                        staging.slice(step, plane, expected.len())?,
                        expected,
                        "{label} step {step} plane {plane} pinned staging corrupted"
                    );
                }
            }
        }
        let local_g1: Vec<u8> = [0u32, 2].iter().flat_map(|x| x.to_le_bytes()).collect();
        let local_g2: Vec<u8> = [1u32].iter().flat_map(|x| x.to_le_bytes()).collect();
        let tp2_g1: Vec<u8> = [1u32, 2, 3].iter().flat_map(|x| x.to_le_bytes()).collect();
        let tp2_g2: Vec<u8> = [2u32].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert_eq!(local_staging.slice(1, "draft.index", local_g1.len())?, local_g1);
        assert_eq!(local_staging.slice(2, "draft.index", local_g2.len())?, local_g2);
        assert_eq!(tp2_staging.slice(1, "draft.index", tp2_g1.len())?, tp2_g1);
        assert_eq!(tp2_staging.slice(2, "draft.index", tp2_g2.len())?, tp2_g2);

        // Verify deferred FIFO copies landed each phase's distinct step-2 payload into its own
        // device plane (`ws.draft.index` still holds Phase 1's `[1]`; `rank0_ws.tokens` holds
        // Phase 2's `[2]`; `ws.seqlens` holds Phase 2's step-2 seqlen).
        let mut landed_local_idx = vec![0u8; local_g2.len()];
        library.copy_d2h_quiescent(&mut landed_local_idx, ws.rows("draft.index", 0, 1, 1, 4)?)?;
        assert_eq!(landed_local_idx, local_g2);
        let mut landed_tp2_idx = vec![0u8; tp2_g2.len()];
        library.copy_d2h_quiescent(&mut landed_tp2_idx, rank0_ws.rows("tokens", 0, 1, 1, 4)?)?;
        assert_eq!(landed_tp2_idx, tp2_g2);
        let mut landed_seq = vec![0u8; 4];
        library.copy_d2h_quiescent(&mut landed_seq, ws.rows("seqlens", 0, 1, 1, 4)?)?;
        assert_eq!(landed_seq, tp2_tables[2].seqlens[0].to_le_bytes());

        Ok(())
    }

    #[test]
    fn read_draft_results_downloads_packed_ids_and_status_in_one_d2h_copy_and_validates()
        -> Result<()>
    {
        let cfg = crate::families::nemochonk::options::tests::nano_config();
        let decode_rows = 4usize;
        let max_rows = DRAFTS * decode_rows;
        let half_bytes = max_rows * 4;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 0 };
        let ws = Workspace::mtp(device, &cfg, 4 * PAGE, decode_rows, decode_rows)?;
        let result_plane = ws.plane("draft.result")?;
        assert_eq!(result_plane.bytes, half_bytes * 2);

        // Pack 6 drafted tokens across shrinking steps (3 + 2 + 1) with status = 0.
        let ids: [u32; 6] = [101, 201, 301, 102, 302, 303];
        let statuses: [u32; 6] = [0; 6];
        let ids_bytes: Vec<u8> = ids.iter().flat_map(|x| x.to_le_bytes()).collect();
        let st_bytes: Vec<u8> = statuses.iter().flat_map(|x| x.to_le_bytes()).collect();
        library.copy_h2d(view(result_plane, 0, ids_bytes.len())?, &ids_bytes)?;
        library.copy_h2d(view(result_plane, half_bytes, st_bytes.len())?, &st_bytes)?;
        assert_eq!(
            read_draft_results(&library, result_plane, max_rows, ids.len(), 1000)?,
            ids
        );

        // Non-finite status word must fail closed.
        library.copy_h2d(view(result_plane, half_bytes + 4 * 4, 4)?, &1u32.to_le_bytes())?;
        let err = read_draft_results(&library, result_plane, max_rows, ids.len(), 1000)
            .unwrap_err();
        assert!(err.to_string().contains("non-finite logits"), "{err:#}");

        // Out-of-vocab token ID must fail closed.
        library.copy_h2d(view(result_plane, half_bytes + 4 * 4, 4)?, &0u32.to_le_bytes())?;
        library.copy_h2d(view(result_plane, 2 * 4, 4)?, &1000u32.to_le_bytes())?;
        let err = read_draft_results(&library, result_plane, max_rows, ids.len(), 1000)
            .unwrap_err();
        assert!(err.to_string().contains("outside vocab"), "{err:#}");
        Ok(())
    }

    #[test]
    fn shifted_media_chunk_maps_mtp_positions_to_next_prompt_token() -> Result<()> {
        use cuteafd_core::{ImageKey, MediaKey, MediaSpan};
        use cuteafd_engine::media::EmbeddingCache;
        let hidden = 4;
        let key = MediaKey::Image(ImageKey([9u8; 32]));
        // Prompt length 6: text[0..2], image span[2..4] (2 rows of 8 bytes), text[4..6].
        let mut media = RequestMedia::new(
            vec![MediaSpan {
                start: 2,
                len: 2,
                key,
            }],
            hidden,
            6,
        )?;
        let feat: Vec<u8> = (0u8..16).collect();
        let mut cache = EmbeddingCache::new(4096);
        let _reserved = cache.reserve(key, feat.len())?;
        cache.complete(key, std::sync::Arc::from(feat.clone()))?;
        let lease = cache.get(key).context("completed media lease")?;
        media.attach(lease)?;
        let slot_media = vec![Some(media), None];
        let pages = [0i32];
        // MTP rows at positions 0, 1, 2, 3, 5 (pos+1 = 1, 2, 3, 4, 6 -> only batch indices 1 and 2 hit span 2..4).
        let rows = vec![
            (row(0, 0), pages.as_slice()),
            (row(1, 1), pages.as_slice()),
            (row(2, 2), pages.as_slice()),
            (row(3, 3), pages.as_slice()),
            (row(5, 5), pages.as_slice()),
        ];
        let chunk = shifted_media_chunk(&rows, &slot_media)?;
        assert_eq!(chunk.indices, vec![1, 2]);
        assert_eq!(chunk.features, feat);
        Ok(())
    }
}
