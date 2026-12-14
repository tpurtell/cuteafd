//! Native NextN executor for Ling's MTP layer 72 (L10a, PLAN 2.8):
//! `h = eh_proj(cat(enorm(embed(token)), hnorm(main)))`, one gated-MLA decoder
//! layer with the 512-expert MoE and its shared expert, `final_layernorm`, and
//! the target's own head. `main` is the target's final-normed hidden (L1b-10).
//!
//! Independent owners, each in its source dtypes (never a blanket FP8): the
//! `ling3.mtp.weights` arena (BF16 `eh_proj` without a scale, BF16 norms and
//! router, FP8 block MLA, head gate and shared expert, fused exactly like a
//! target MLA layer), its own MLA records and pending-hidden sidecars in the
//! `ling3.mtp.pages` draft pool, and the `ling3.mtp.scratch` step workspace.
//! Its routed experts are layer 72 of the shared routed seam, FP8 and whole on
//! the head GPU beside any backbone. The block runs the target's own [`Layer`]
//! code (`LingMlaRole::MtpLayer72`) and, but for the FP8 gate, its programs.
//!
//! The cache protocol is the shared NextN one ([`nextn`]): accepted target rows
//! update it canonically (records only: a catch-up row never needs its output);
//! chains resolve the pending row with the anchor and run drafts 2..=depth in a
//! provisional reservation that is rolled back every round. `k = 0`, partial
//! and full acceptance therefore all leave the teacher-forced cache, and its
//! prefix captures and restores (device and host) are exact.
//!
//! A chain step after the first feeds back the previous step's `final_layernorm`
//! output (the features its head read), matching the final-normed target hidden
//! the cache is built from; the feedback plane is the one acceptance knob L10b
//! may revisit, and it never reaches the committed cache.
//!
//! One coordinator GPU: on a pair the drafter's home is the head GPU while the
//! embedding and the Spark link live on rank 0, which [`MtpError::Pair`] names.
use super::{
    experts::RoutedExperts,
    graphs::{self, JoinedGraphs, Route},
    layers::{Kernels, Layer, MlaBatch},
    plan::Local,
    programs::{self, MtpPrograms},
    rope,
    weights::{NextnWeights, RankWeights},
    workspace::Workspace,
};
use crate::shared::{
    decode_graph::GraphGeometry,
    memory::device::{copy_device_ordered, copy_device_ordered_batch, Allocation, Stream},
    prefix::view,
    speculation::nextn::{Chain, Hidden, NextnCache, NextnPages, PageOrder, Row, Update},
    target_head::{self, TargetHead},
    token_io::{DeviceLogits, TokenEmbedding},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_engine::prefix::{DraftPageAttachment, DraftPageId, TailCopy};
use cuteafd_ffi::{
    programs::{Program, Programs, VocabularyHead},
    CuteafdDeviceBuffer as Buffer, NativeLibrary,
};
use cuteafd_hostcache::copy::DeviceRange;
use cuteafd_loader::{families::ling3::{cache, Ling3Config}, serving_capacity::decode_graph_key::decode_page_stride};
use std::{ffi::c_void, rc::Rc};

/// Chained drafts per round: the family's native NextN block (`plan` `decode_rows`).
pub(crate) const DRAFTS: usize = 3;

const PAGE: usize = cache::PAGE_ROWS as usize;

#[derive(Debug, thiserror::Error)]
pub(crate) enum MtpError {
    #[error("Ling native MTP runs on one coordinator GPU: on a pair its home is the head GPU while the token \
        embedding and the Spark link live on rank 0 (a cross-GPU embedding hop and a head-rank Spark lane are \
        not wired)")]
    Pair,
    #[error("Ling native MTP needs row-addressed MLA records; MLA_KV_CACHE {0} (BMS) pages stage and seal open \
        pages, which the NextN layer does not wire")]
    Bms(MlaKvLayout),
    #[error("Ling checkpoint has no NextN layer {0}")]
    Absent(usize),
}

/// Refuse, before any owner, a drafter launch this executor does not run.
pub(crate) fn check_launch(ranks: usize, record: MlaKvLayout) -> Result<(), MtpError> {
    if ranks != 1 { return Err(MtpError::Pair); }
    if record.is_bms() { return Err(MtpError::Bms(record)); }
    Ok(())
}

/// Where an update's target hidden rows are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Source {
    /// The prefill capture (`capture` plane), row `n` = chunk row `n`.
    Prefill,
    /// The decode workspace's final-normed rows of the last verify, row `n` = step row `n`.
    Verify,
}

/// One sequence's canonical catch-up: target rows `start..start + tokens.len()` (their input
/// tokens), whose hidden rows begin at row `first` of the source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Catchup {
    pub slot: usize,
    pub start: usize,
    pub tokens: Vec<u32>,
    pub first: usize,
}

/// One sequence's chain: `depth` drafts after `anchor` at the committed frontier `frontier`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Propose {
    pub slot: usize,
    pub frontier: usize,
    pub anchor: u32,
    pub depth: usize,
}

/// Split catch-ups into launches of at most `capacity` rows, sequences whole when they fit
/// and long ones (a prefill chunk) in consecutive blocks: `(catchup index, offset, rows)`.
pub(crate) fn blocks(catchups: &[Catchup], capacity: usize) -> Vec<Vec<(usize, usize, usize)>> {
    let mut out: Vec<Vec<(usize, usize, usize)>> = Vec::new();
    let mut open: Vec<(usize, usize, usize)> = Vec::new();
    let mut rows = 0;
    for (index, c) in catchups.iter().enumerate() {
        for offset in (0..c.tokens.len()).step_by(capacity) {
            let n = capacity.min(c.tokens.len() - offset);
            if rows + n > capacity { out.push(std::mem::take(&mut open)); rows = 0; }
            open.push((index, offset, n));
            rows += n;
        }
    }
    if !open.is_empty() { out.push(open); }
    out
}

/// The attention and record tables of one NextN launch: every row is its own MLA batch entry
/// over its sequence's draft pages (cache length `position + 1`), at the power-of-two stride
/// of the longest row, so a row's operands never depend on the rows sharing its launch.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct Tables {
    pub tokens: Vec<u32>,
    pub slots: Vec<i64>,
    pub positions: Vec<i64>,
    pub page_table: Vec<i32>,
    pub width: usize,
    pub seqlens: Vec<i32>,
    pub cu_seqlens: Vec<i32>,
}

impl Tables {
    pub(crate) fn build(rows: &[(Row, &[i32])], pool_pages: usize, table_pages: usize) -> Result<Self> {
        ensure!(!rows.is_empty(), "Ling MTP launch without rows");
        let longest = rows.iter().map(|(row, _)| (row.position + 1).div_ceil(PAGE)).max().unwrap_or(1);
        let width = decode_page_stride(longest, pool_pages, table_pages);
        ensure!(width >= longest, "Ling MTP row of {longest} pages exceeds its {width}-page table");
        let mut t = Self { width, cu_seqlens: vec![0], ..Self::default() };
        for (index, (row, pages)) in rows.iter().enumerate() {
            let used = (row.position + 1).div_ceil(PAGE);
            ensure!(used <= pages.len(), "Ling MTP row {} past its {} draft pages", row.position, pages.len());
            t.tokens.push(row.token);
            t.slots.push(row.destination);
            t.positions.extend(rope::text_positions(row.position, 1)?);
            t.page_table.extend_from_slice(&pages[..used]);
            t.page_table.extend(std::iter::repeat_n(0, width - used));
            t.seqlens.push(i32::try_from(row.position + 1)?);
            t.cu_seqlens.push(i32::try_from(index + 1)?);
        }
        Ok(t)
    }

    fn encoded(&self) -> [(&'static str, Vec<u8>); 5] {
        let bytes = |v: Vec<[u8; 8]>| v.concat();
        [("mla.slots", bytes(self.slots.iter().map(|v| v.to_le_bytes()).collect())),
            ("positions", bytes(self.positions.iter().map(|v| v.to_le_bytes()).collect())),
            ("page_table", self.page_table.iter().flat_map(|v| v.to_le_bytes()).collect()),
            ("seqlens", self.seqlens.iter().flat_map(|v| v.to_le_bytes()).collect()),
            ("cu_seqlens", self.cu_seqlens.iter().flat_map(|v| v.to_le_bytes()).collect())]
    }
}

/// The one device backing of the NextN pages (every page's records, then every page's
/// sidecar) and the drafter's stream that orders its copies.
pub(crate) struct Backing<'a> {
    allocation: Rc<Allocation<'a>>,
    pages: usize,
    record_page: usize,
    sidecar: usize,
    library: &'a NativeLibrary,
    stream: Rc<Stream<'a>>,
}

impl Backing<'_> {
    fn page_records(&self, page: usize) -> Result<Buffer> {
        ensure!(page < self.pages, "Ling MTP page {page} outside the pool");
        view(self.allocation.buffer, page * self.record_page, self.record_page)
    }

    fn sidecar(&self, page: usize) -> Result<Buffer> {
        ensure!(page < self.pages, "Ling MTP page {page} outside the pool");
        view(self.allocation.buffer, self.pages * self.record_page + page * self.sidecar, self.sidecar)
    }
}

impl PageOrder for Backing<'_> {
    /// Each copy's record rows and its sidecar, on the drafter stream.
    fn enqueue(&self, copies: &[TailCopy]) -> Result<()> {
        let row = self.record_page / PAGE;
        for copy in copies {
            ensure!(copy.owner.is_none() && copy.from != copy.to && copy.rows <= PAGE, "Ling MTP tail copy {copy:?}");
            let (from, to) = (copy.from as usize, copy.to as usize);
            let source = view(self.page_records(from)?, 0, copy.rows * row)?;
            let destination = view(self.page_records(to)?, 0, copy.rows * row)?;
            // SAFETY: the pool retains both pages until the cache proves the drain; one stream
            // orders them.
            unsafe {
                copy_device_ordered(self.library, destination, source, source.bytes, self.stream.raw)?;
                copy_device_ordered(self.library, self.sidecar(to)?, self.sidecar(from)?, self.sidecar, self.stream.raw)?;
            }
        }
        Ok(())
    }

    fn drain(&self) -> Result<()> { self.stream.drain() }
}

/// The NextN draft pool over its device backing, ordered on the drafter's stream
/// ([`NextnCache`]). Shared by the executor and the prefix family.
pub(crate) struct MtpPages<'a> {
    cache: NextnCache<Backing<'a>>,
    record: MlaKvLayout,
}

impl<'a> MtpPages<'a> {
    /// `pool_pages` pages (the target's KV pool) for `slots` requests up to `context` rows,
    /// chains of [`DRAFTS`], updates of `step_rows`.
    pub(crate) fn new(cfg: &Ling3Config, record: MlaKvLayout, pool_pages: usize, slots: usize, context: usize,
        step_rows: usize, stream: Rc<Stream<'a>>) -> Result<Self> {
        ensure!(!record.is_bms(), MtpError::Bms(record));
        let record_page = usize::try_from(cache::MlaPages::new(cfg, 0, 1, record).layer_page_bytes())?;
        let sidecar = usize::try_from(cache::mtp_sidecar_bytes(cfg))?;
        let page = usize::try_from(cache::mtp_page_bytes(cfg, record))?;
        ensure!(record_page + sidecar == page, "Ling MTP page differs from its charge");
        let bytes = pool_pages.checked_mul(page).context("Ling MTP pages overflow")?;
        let device = stream.device;
        let allocation = Rc::new(Allocation::new(device, bytes,
            crate::shared::memory::Tag::drafter_kv("ling3.mtp.pages"))?);
        let table = NextnPages::new(pool_pages * PAGE, slots, context, layout_identity(cfg, record, pool_pages),
            DRAFTS, step_rows)?;
        ensure!(table.capacity() == pool_pages, "Ling MTP pool pages differ from the target's");
        let backing = Backing { allocation, pages: pool_pages, record_page, sidecar, library: device.library, stream };
        Ok(Self { cache: NextnCache::new(table, backing), record })
    }

    fn backing(&self) -> &Backing<'a> { self.cache.order() }
    pub(crate) fn table(&self) -> std::cell::RefMut<'_, NextnPages> { self.cache.table() }
    pub(crate) fn stream(&self) -> &Rc<Stream<'a>> { &self.backing().stream }
    pub(crate) fn pages(&self) -> usize { self.backing().pages }
    pub(crate) fn page_bytes(&self) -> usize { self.backing().record_page + self.backing().sidecar }

    /// Every page's records: the MLA cache operand of the NextN layer.
    pub(crate) fn records(&self) -> Result<Buffer> {
        let b = self.backing();
        view(b.allocation.buffer, 0, b.pages * b.record_page)
    }

    pub(crate) fn sidecar(&self, page: usize) -> Result<Buffer> { self.backing().sidecar(page) }

    /// The NextN records' identity in a prefix snapshot.
    pub(crate) fn draft_records(&self, cfg: &Ling3Config) -> cuteafd_core::DraftRecords {
        cuteafd_core::DraftRecords::new(cuteafd_core::DraftSpecies::NativeMtp, cuteafd_core::KvRecords::Mla {
            layout: self.record, latent: cfg.kv_lora_rank, rope: cfg.qk_rope_dim })
    }

    pub(crate) fn reset(&self, slot: usize) -> Result<()> { self.cache.reset(slot) }
    pub(crate) fn discard(&self, slot: usize) -> Result<()> { self.cache.discard(slot) }
    pub(crate) fn capture(&self, slot: usize, len: usize) -> Result<DraftPageAttachment> { self.cache.capture(slot, len) }
    pub(crate) fn restore(&self, slot: usize, saved: &DraftPageAttachment, frontier: usize) -> Result<()> {
        self.cache.restore(slot, saved, frontier)
    }
    pub(crate) fn release(&self, saved: &DraftPageAttachment) -> Result<()> { self.cache.release(saved) }

    /// A page's host-offload segments: its records, then its sidecar.
    pub(crate) fn segments(&self, page: DraftPageId) -> Result<Vec<DeviceRange>> {
        let page = page.index as usize;
        Ok(vec![crate::shared::prefix::cuda_copy::range(self.backing().page_records(page)?),
            crate::shared::prefix::cuda_copy::range(self.sidecar(page)?)])
    }

    /// The one backing a host copy engine registers.
    pub(crate) fn owner(&self) -> Rc<Allocation<'a>> { self.backing().allocation.clone() }
}

/// The pool identity: record format, page geometry and pool size.
fn layout_identity(cfg: &Ling3Config, record: MlaKvLayout, pool_pages: usize) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    ("ling3_mtp", record.label(), cache::mtp_page_bytes(cfg, record), cfg.hidden, cfg.kv_lora_rank, cfg.qk_rope_dim,
        pool_pages).hash(&mut hasher);
    hasher.finish()
}

/// What one NextN call borrows from the target on the one coordinator GPU.
pub(crate) struct Target<'r, 'a> {
    pub library: &'a NativeLibrary,
    pub stream: *mut c_void,
    pub embedding: &'r TokenEmbedding<'a>,
    pub head: &'r VocabularyHead<'a>,
    pub head_weight: Buffer,
    pub logits: Buffer,
    pub vocab: usize,
    /// The decode workspace's final-normed rows (the last verify's hidden).
    pub verify: Buffer,
    /// The joined graph bank, when a decode/verify cycle is open.
    pub graphs: Option<&'r JoinedGraphs<'a>>,
}

/// One launch row's hidden input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Input {
    Sidecar(u32),
    /// Row of the source plane.
    Source(usize),
    /// Row of the previous step's features (`x` after `final_layernorm`).
    Feedback(usize),
}

/// The launch rows' hidden inputs as copies `(first input, destination row, rows)`: adjacent
/// rows of one plane move together, so a prefill block is one copy.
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

/// The NextN executor on the head GPU.
pub(crate) struct LingMtp<'a> {
    pub(crate) pages: Rc<MtpPages<'a>>,
    weights: RankWeights<'a>,
    nextn: NextnWeights,
    kernels: Kernels<'a>,
    eh_proj: Program<'a>,
    ws: Workspace<'a>,
    cfg: Ling3Config,
    rope_mscale: f32,
    context: usize,
}

impl<'a> LingMtp<'a> {
    /// Bind the drafter over its mounted arena, its pages and the target's decode programs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(programs: &'a Programs<'a>, cfg: &Ling3Config, decode: &programs::Phase, names: &MtpPrograms,
        weights: RankWeights<'a>, pages: Rc<MtpPages<'a>>, decode_rows: usize, capture_rows: usize, context: usize,
        rope_mscale: f32, inv_freq: &[u8]) -> Result<Self> {
        ensure!(decode.ffn_activation.len() == cfg.mtp_layer(), "Ling MTP layer follows every decoder layer");
        let phase = names.phase(decode);
        let kernels = Kernels::bind(programs, cfg, &phase, decode_rows, true, false, 1, true)?;
        let eh_proj = programs.program(names.eh_proj.name(), &["x", "w", "out"])?;
        let device = pages.stream().device;
        let ws = Workspace::mtp(device, cfg, context, decode_rows, capture_rows)?;
        for (name, needed) in kernels.scratch_needs(cfg)? { ws.require_scratch(&name, needed)?; }
        device.run(|| {
            device.library.copy_h2d(ws.plane("inv_freq")?, inv_freq)?;
            // SAFETY: the drafter's stream is live and idle on this device.
            unsafe { ws.reserve_mtp_uploads(device.library, pages.stream().raw) }
        })?;
        let nextn = weights.nextn(cfg)?;
        Ok(Self { pages, weights, nextn, kernels, eh_proj, ws, cfg: cfg.clone(), rope_mscale, context })
    }

    fn layer(&self, library: &'a NativeLibrary, rows: usize, width: usize) -> Result<Layer<'_, 'a>> {
        Ok(Layer { cfg: &self.cfg, k: &self.kernels, w: &self.weights, ws: &self.ws, library,
            stream: self.pages.stream().raw, rows, live: std::ptr::null(), kda: None,
            mla: Some(MlaBatch { cache: self.pages.records()?, cache_pages: self.pages.pages(), batch: rows,
                page_table_width: width, rope_mscale: self.rope_mscale }), peer: None })
    }

    /// The prefill capture of `rows` final-normed rows starting at chunk row `first`.
    pub(crate) fn capture_rows(&self, first: usize, rows: usize) -> Result<Buffer> {
        let row = self.cfg.hidden * 2;
        view(self.ws.plane("capture")?, first * row, rows * row)
    }

    pub(crate) fn capture_capacity(&self) -> Result<usize> { Ok(self.ws.plane("capture")?.bytes / (self.cfg.hidden * 2)) }

    /// Upload the tables and tokens, embed and gather the hidden inputs of one launch.
    fn stage(&self, t: &Target<'_, 'a>, tables: &Tables, inputs: &[Input], source: Option<Buffer>) -> Result<()> {
        let (lib, stream, h) = (t.library, self.pages.stream().raw, self.cfg.hidden);
        let rows = tables.tokens.len();
        ensure!(rows == inputs.len() && rows <= self.ws.rows, "Ling MTP launch of {rows} rows");
        for (plane, data) in tables.encoded() {
            // SAFETY: the drafter's own plane, ordered on its stream behind its previous readers.
            unsafe { self.ws.upload(lib, plane, &data, stream)? };
        }
        t.embedding.embed(&tables.tokens, self.ws.rows("tokens", 0, rows, 1, 4)?, 1,
            self.ws.rows("hidden", 0, rows, h, 2)?, stream)?;
        let (row, x, delta) = (h * 2, self.ws.plane("x")?, self.ws.plane("delta")?);
        let copies = gather(inputs).into_iter().map(|(input, first, count)| {
            let from = match input {
                Input::Sidecar(page) => view(self.pages.sidecar(page as usize)?, 0, row)?,
                Input::Source(n) => view(source.context("Ling MTP target row without a source")?, n * row, count * row)?,
                // Read before this launch's norms rewrite `x`.
                Input::Feedback(n) => view(x, n * row, count * row)?,
            };
            Ok((view(delta, first * row, count * row)?, from, count * row))
        }).collect::<Result<Vec<_>>>()?;
        // SAFETY: disjoint rows of `delta` from live owners of this device, in stream order.
        unsafe { copy_device_ordered_batch(lib, &copies, stream) }
    }

    /// `run` a section through the graph bank when a cycle is open, else eagerly.
    fn section(&self, t: &Target<'_, 'a>, route: Route, rows: usize, width: usize,
        run: &mut dyn FnMut() -> Result<()>) -> Result<()> {
        match t.graphs {
            None => run(),
            Some(graphs) => {
                // Each draft route is one section. Only the attention block
                // reads the page table; catch-up writes via per-row slots.
                let key = graphs::Key { layer: self.cfg.mtp_layer(), op: 0, rows, route,
                    geometry: GraphGeometry::paged(width, width, route == Route::DraftBlock) };
                let mut section = |_: &mut ()| run();
                // SAFETY: a section holds only the drafter's own launches on its stream; every
                // operand is a plane of its workspace, its page backing or a weight, fixed for the
                // launch; shapes and scalars are functions of `key`. Tables, tokens and gathered
                // hidden rows were enqueued outside, on this stream.
                unsafe { graphs.run(0, key, self.pages.stream().raw, &mut (), |_| (), &mut section, |_, ()| ()) }
            }
        }
    }

    /// The NextN input of a staged launch: `hidden = eh_proj(cat(enorm(embed), hnorm(main)))`,
    /// then the layer's input norm into `x`.
    fn glue(&self, l: &Layer<'_, 'a>) -> Result<()> {
        let (h, rows) = (self.cfg.hidden, l.rows);
        let plane = |name: &'static str| self.ws.rows(name, 0, rows, h, 2);
        l.norm_with(plane("hidden")?, self.nextn.enorm, plane("x")?)?;
        l.norm_with(plane("delta")?, self.nextn.hnorm, plane("update")?)?;
        let pitch = h * 2;
        let concat = view(self.ws.plane("stage")?, 0, rows * 2 * pitch)?;
        let second = view(concat, pitch, concat.bytes - pitch)?;
        // SAFETY: `stage` holds `[rows, 2 x hidden]` BF16; the two pitched halves are disjoint
        // and keep the release's `[embedding, hidden]` order.
        unsafe {
            l.library.copy_d2d_2d_async(concat, 2 * pitch, plane("x")?, pitch, pitch, rows, l.stream)?;
            l.library.copy_d2d_2d_async(second, 2 * pitch, plane("update")?, pitch, pitch, rows, l.stream)?;
        }
        l.bf16(&self.eh_proj, concat, self.nextn.eh_proj, plane("hidden")?)?;
        l.run(self.cfg.mtp_layer(), Local::NormIn)
    }

    /// Records of catch-up rows: glue, input norm, `qkv_a` and the record pack.
    fn records(&self, t: &Target<'_, 'a>, tables: &Tables, inputs: &[Input], source: Option<Buffer>) -> Result<()> {
        self.stage(t, tables, inputs, source)?;
        let rows = tables.tokens.len();
        let l = self.layer(t.library, rows, tables.width)?;
        self.record_section(t, &l, rows, tables.width)
    }

    fn record_section(&self, t: &Target<'_, 'a>, l: &Layer<'_, 'a>, rows: usize, width: usize) -> Result<()> {
        self.section(t, Route::DraftRecords, rows, width, &mut || {
            self.glue(l)?;
            l.mla_records(self.cfg.mtp_layer())
        })
    }

    fn block_section(&self, t: &Target<'_, 'a>, l: &Layer<'_, 'a>, rows: usize, width: usize) -> Result<()> {
        let layer = self.cfg.mtp_layer();
        self.section(t, Route::DraftBlock, rows, width, &mut || {
            self.glue(l)?;
            // The target's MLA and MoE layer order (`plan`): the routed experts join after.
            for local in [Local::Mla, Local::ResidualAttn, Local::NormPost, Local::Router, Local::Shared] {
                l.run(layer, local)?;
            }
            Ok(())
        })
    }

    fn tail_section(&self, t: &Target<'_, 'a>, l: &Layer<'_, 'a>, rows: usize) -> Result<()> {
        self.section(t, Route::DraftTail, rows, 0, &mut || {
            l.run(self.cfg.mtp_layer(), Local::ResidualFfn)?;
            let x = self.ws.rows("x", 0, rows, self.cfg.hidden, 2)?;
            l.norm_with(self.ws.rows("hidden", 0, rows, self.cfg.hidden, 2)?, self.nextn.final_norm, x)?;
            ensure!(t.logits.bytes >= rows * t.vocab * 4, "Ling MTP head rows exceed the logits owner");
            // SAFETY: features, target head weight and logits outlive the stream and its graph.
            unsafe { target_head::launch(TargetHead::configured(), t.head, x.ptr, t.head_weight.ptr,
                t.logits.ptr.cast(), rows, l.stream) }
        })
    }

    pub(crate) fn prewarm(&self, t: &Target<'_, 'a>, rows: usize, width: usize, draft: bool) -> Result<()> {
        ensure!(t.graphs.is_some_and(JoinedGraphs::warming), "Ling NextN prewarm outside startup");
        let l = self.layer(t.library, rows, width)?;
        if draft {
            self.block_section(t, &l, rows, width)?;
            self.tail_section(t, &l, rows)
        } else {
            self.record_section(t, &l, rows, width)
        }
    }

    /// The full NextN step: records, the layer's output, its MoE, `final_layernorm` and the head.
    fn forward(&self, t: &Target<'_, 'a>, experts: &mut RoutedExperts<'a>, tables: &Tables, inputs: &[Input],
        source: Option<Buffer>) -> Result<DeviceLogits> {
        self.stage(t, tables, inputs, source)?;
        let (layer, rows, width) = (self.cfg.mtp_layer(), tables.tokens.len(), tables.width);
        let l = self.layer(t.library, rows, width)?;
        self.block_section(t, &l, rows, width)?;
        let (ids, weights) = l.routes()?;
        let input = l.input()?;
        // SAFETY: input, routes and the shared output were written on this stream; `x` is free
        // as the F32 narrowing target once the owner read its rows (stream order).
        unsafe { experts.local(l.library, &l.k.add, layer, rows, input, (ids, weights), l.shared_output()?,
            l.delta()?, input, self.cfg.hidden, l.stream)? };
        self.tail_section(t, &l, rows)?;
        Ok(DeviceLogits { ptr: t.logits.ptr, rows, vocab: t.vocab, stride: t.vocab, stream: l.stream, greedy: None })
    }

    /// The canonical catch-up of `catchups`, whose hidden rows are in `source`'s plane.
    pub(crate) fn update(&self, t: &Target<'_, 'a>, source: Source, catchups: &[Catchup]) -> Result<()> {
        let plane = match source {
            Source::Prefill => self.ws.plane("capture")?,
            Source::Verify => t.verify,
        };
        let h = self.cfg.hidden * 2;
        catch_up(&self.pages.cache, catchups, self.ws.rows, &mut |rows, inputs, pending| {
            if !rows.is_empty() {
                let tables = Tables::build(rows, self.pages.pages(), self.context.div_ceil(PAGE))?;
                self.records(t, &tables, inputs, Some(plane))?;
            }
            // The new pending hidden, after every record that read the old sidecar.
            let copies = pending.iter().map(|&(page, row)| Ok((self.pages.sidecar(page as usize)?,
                view(plane, row * h, h)?, h))).collect::<Result<Vec<_>>>()?;
            // SAFETY: source rows into each slot's own sidecar, in stream order.
            unsafe { copy_device_ordered_batch(t.library, &copies, self.pages.stream().raw) }
        })
    }

    /// Draft every proposal's chain; `select` turns a step's logits (one row per live chain,
    /// with its draw position) into tokens.
    pub(crate) fn draft(&self, t: &Target<'_, 'a>, experts: &mut RoutedExperts<'a>, proposals: &[Propose],
        select: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>) -> Result<Vec<Vec<u32>>> {
        draft_chains(&self.pages.cache, proposals, &mut |rows, inputs| {
            let tables = Tables::build(rows, self.pages.pages(), self.context.div_ceil(PAGE))?;
            let logits = self.forward(t, experts, &tables, inputs, None)?;
            select(&logits, &rows.iter().map(|(row, _)| (row.position + 1) as u64).collect::<Vec<_>>())
        })
    }
}

/// Run `catchups` in launches of at most `capacity` rows. `launch` takes the record rows with
/// their attention pages, each row's hidden input, and the pending rows `(page, source row)`
/// whose hidden follows into the sidecars. A sequence at frontier 0 starts a fresh cache; a
/// failed launch publishes nothing.
pub(super) fn catch_up<O: PageOrder>(cache: &NextnCache<O>, catchups: &[Catchup], capacity: usize,
    launch: &mut dyn FnMut(&[(Row, &[i32])], &[Input], &[(u32, usize)]) -> Result<()>) -> Result<()> {
    for c in catchups.iter().filter(|c| c.start == 0) {
        let fresh = cache.table().frontier(c.slot).ok() == Some(0);
        if !fresh { cache.reset(c.slot)?; }
    }
    for block in blocks(catchups, capacity) {
        let mut planned: Vec<(Update, usize)> = Vec::with_capacity(block.len());
        let result = (|| -> Result<()> {
            for &(index, offset, rows) in &block {
                let c = &catchups[index];
                let update = cache.table().update(c.slot, c.start + offset, &c.tokens[offset..offset + rows])?;
                planned.push((update, c.first + offset));
            }
            let rows: Vec<(Row, &[i32])> = planned.iter()
                .flat_map(|(u, _)| u.rows.iter().map(move |row| (*row, u.pages.as_slice()))).collect();
            let inputs: Vec<Input> = planned.iter().flat_map(|(u, first)| u.rows.iter().map(move |row| match row.hidden {
                Hidden::Sidecar(page) => Input::Sidecar(page),
                Hidden::Target(n) => Input::Source(first + n),
                Hidden::Feedback => unreachable!("updates never read feedback"),
            })).collect();
            let pending: Vec<(u32, usize)> = planned.iter().map(|(u, first)| (u.pending.page, first + u.pending.source))
                .collect();
            launch(&rows, &inputs, &pending)
        })();
        let ok = result.is_ok();
        for (update, _) in planned { cache.table().finish(update, ok)?; }
        result?;
    }
    Ok(())
}

/// Draft every proposal's chain, step by step across sequences; `forward` runs one step (a row
/// per live chain) and returns a token per row. Every chain's provisional rows are rolled back
/// before returning, on success or error.
pub(super) fn draft_chains<O: PageOrder>(cache: &NextnCache<O>, proposals: &[Propose],
    forward: &mut dyn FnMut(&[(Row, &[i32])], &[Input]) -> Result<Vec<u32>>) -> Result<Vec<Vec<u32>>> {
    let mut out = vec![Vec::new(); proposals.len()];
    let mut chains: Vec<(usize, Chain)> = Vec::new();
    let result = (|| -> Result<()> {
        for (index, p) in proposals.iter().enumerate().filter(|(_, p)| p.depth > 0) {
            chains.push((index, cache.table().chain(p.slot, p.frontier, p.anchor, p.depth)?));
        }
        let depth = chains.iter().map(|(_, c)| c.depth()).max().unwrap_or(0);
        // Row of each chain in the previous step (its feedback row).
        let mut previous: Vec<Option<usize>> = vec![None; chains.len()];
        for step in 0..depth {
            let mut rows: Vec<(Row, &[i32])> = Vec::new();
            let mut inputs = Vec::new();
            let mut live = Vec::new();
            for (k, (index, chain)) in chains.iter().enumerate().filter(|(_, (_, c))| c.depth() > step) {
                let row = if step == 0 { chain.first } else { chain.row(step, *out[*index].last().context("chain token")?)? };
                inputs.push(match row.hidden {
                    Hidden::Sidecar(page) => Input::Sidecar(page),
                    Hidden::Feedback => Input::Feedback(previous[k].context("Ling MTP feedback without a step")?),
                    Hidden::Target(_) => unreachable!("chains never read target rows"),
                });
                rows.push((row, chain.pages.as_slice()));
                live.push(k);
            }
            let tokens = forward(&rows, &inputs)?;
            ensure!(tokens.len() == live.len(), "Ling MTP selection differs from its rows");
            for (row, (&k, token)) in live.iter().zip(tokens).enumerate() {
                out[chains[k].0].push(token);
                previous[k] = Some(row);
            }
        }
        Ok(())
    })();
    let mut table = cache.table();
    for (_, chain) in chains { table.rewind(chain)?; }
    result.map(|()| out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::speculation::nextn::Hidden;

    fn row(position: usize, destination: i64) -> Row {
        Row { slot: 0, position, token: 7, hidden: Hidden::Feedback, destination }
    }

    /// Each row is its own MLA entry over its own pages at the longest row's power-of-two stride.
    #[test]
    fn tables_give_every_row_its_own_entry() -> Result<()> {
        let (a, b) = ([5, 9, 11], [3]);
        let t = Tables::build(&[(row(130, 11 * 64 + 2), &a), (row(0, 3 * 64), &b)], 2048, 4096)?;
        assert_eq!((t.width, t.seqlens.as_slice(), t.cu_seqlens.as_slice()), (64, &[131, 1][..], &[0, 1, 2][..]));
        assert_eq!(t.page_table[..4], [5, 9, 11, 0]);
        assert_eq!(t.page_table[64..66], [3, 0]);
        assert_eq!(t.positions, [130, 130, 130, 0, 0, 0]);
        assert_eq!(t.slots, [11 * 64 + 2, 3 * 64]);
        // A row's operands do not depend on the rows beside it.
        let alone = Tables::build(&[(row(0, 3 * 64), &b)], 2048, 4096)?;
        assert_eq!((alone.page_table[..1].to_vec(), alone.seqlens[0], alone.width), (vec![3], 1, 64));
        assert!(Tables::build(&[(row(200, 0), &a)], 2048, 4096).is_err(), "a row past its pages");
        assert!(Tables::build(&[], 2048, 4096).is_err());
        let encoded = t.encoded();
        // The tokens, then these: the planes the startup reserves and the placement charges.
        assert_eq!(encoded.clone().map(|(plane, _)| plane),
            cuteafd_loader::families::ling3::workspace::MTP_UPLOADS[1..]);
        assert_eq!(encoded[0].1[..8], (11i64 * 64 + 2).to_le_bytes());
        Ok(())
    }

    /// Every launch row keeps its own input; only adjacent rows of one plane share a copy.
    #[test]
    fn the_hidden_gather_copies_runs_and_moves_every_row_once() {
        use Input::{Feedback, Sidecar, Source};
        assert_eq!(gather(&(0..64).map(|n| Source(n + 128)).collect::<Vec<_>>()), [(Source(128), 0, 64)]);
        // Two sequences: a pending sidecar then kept rows, the second from its own packed rows.
        let inputs = [Sidecar(4), Source(0), Source(1), Sidecar(5), Sidecar(9), Source(4), Source(6), Feedback(7), Feedback(8)];
        let copies = gather(&inputs);
        assert_eq!(copies, [(Sidecar(4), 0, 1), (Source(0), 1, 2), (Sidecar(5), 3, 1), (Sidecar(9), 4, 1),
            (Source(4), 5, 1), (Source(6), 6, 1), (Feedback(7), 7, 2)]);
        let moved = copies.iter().flat_map(|&(first, row, count)| (0..count).map(move |n| (row + n, match first {
            Source(at) => Source(at + n), Feedback(at) => Feedback(at + n), sidecar => sidecar }))).collect::<Vec<_>>();
        assert_eq!(moved, inputs.iter().copied().enumerate().collect::<Vec<_>>());
        // A chain that ended leaves a gap in the previous step's rows.
        assert_eq!(gather(&[Feedback(0), Feedback(2)]), [(Feedback(0), 0, 1), (Feedback(2), 1, 1)]);
        assert!(gather(&[]).is_empty());
    }

    /// Catch-ups pack into launches of at most the step capacity; long ones split in order.
    #[test]
    fn catchups_pack_into_capacity_bounded_launches() {
        let c = |slot, n| Catchup { slot, start: 10, tokens: vec![1; n], first: 0 };
        assert_eq!(blocks(&[c(0, 3), c(1, 1), c(2, 4)], 64), [vec![(0, 0, 3), (1, 0, 1), (2, 0, 4)]]);
        assert_eq!(blocks(&[c(0, 150)], 64), [vec![(0, 0, 64)], vec![(0, 64, 64)], vec![(0, 128, 22)]]);
        assert_eq!(blocks(&[c(0, 60), c(1, 10)], 64), [vec![(0, 0, 60)], vec![(1, 0, 10)]]);
        assert!(blocks(&[], 64).is_empty());
    }

    #[test]
    fn launch_refusals_name_the_missing_piece() {
        assert!(check_launch(1, MlaKvLayout::Fp8).is_ok());
        assert!(MtpError::Pair.to_string().contains("head GPU"));
        assert!(matches!(check_launch(2, MlaKvLayout::Fp8), Err(MtpError::Pair)));
        assert!(matches!(check_launch(1, MlaKvLayout::I4m), Err(MtpError::Bms(_))));
        assert_eq!(DRAFTS, 3);
    }
}
