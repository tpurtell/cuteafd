//! Device [`Execution`] for NemoChonk on 1× RTX coordinator GPU:
//! - Prefill units run eagerly on the lane stream via `shared::prefill_pipeline::run_prefill_units`.
//! - Decode / speculative verify run row-count-independent decode kernels at `DECODE_ROWS`
//!   capacity (`request_ids[i] = i`, power-of-two `decode_page_stride`), guaranteeing
//!   100% bitwise `spec == decode` invariance!
//! - Speculative verify leaves committed Rank-3 GDP `(S, conv)` immutable while writing
//!   `replay`; `accept` validates `[3, sequences]` via `shared::qwen::validate_commit_table`
//!   and launches `NemoChonkGdpCommit` across all 32 GDP layers in parallel.
use super::{
    experts::{RoutedExperts, SparkWave},
    layers::{init_wide_residual, upload_rotated_inputs, DsaBatch, GdpBatch, StepCtx},
    mtp::{Catchup, MtpPages, NemoChonkMtp, Propose, Source, Target},
    options::Resolved,
    prefix::Placement,
    programs::{self, MtpPrograms, PhasePrograms},
    scheduler::{Execution, Kept, Step, VerifyMode},
    state::{DsaBank, GdpBank},
    weights::RankWeights,
    workspace::{self, Workspace},
};
use crate::shared::{
    decode_graph::census::LaunchCoverage,
    memory::{
        device::{copy_device_ordered, Allocation, Stream},
        Tag,
    },
    prefill_pipeline::{FfnRoute, Unit},
    prefix::view,
    qwen::validate_commit_table,
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_engine::media::{MediaChunk, RequestMedia};
use cuteafd_ffi::{
    nemochonk::{GdpCommitBatch, NemoChonkGdpCommit, NemoChonkMqaMode},
    programs::Programs,
    CuteafdDeviceBuffer as Buffer, NativeLibrary,
};
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache::{GdpLayout, PAGE_ROWS},
    config::{BlockFfn, BlockMixer, NemoChonkConfig},
    workspace::{Phase, RankStep},
};
use cuteafd_loader_placement::serving_capacity::decode_graph_key::decode_page_stride;
use cuteafd_transport::ExpertV2SourceKind;
use std::{ops::Range, rc::Rc};

const PAGE: usize = PAGE_ROWS as usize;

/// Everything startup mounts for one coordinator rank.
pub struct Mount<'a> {
    pub programs: &'a Programs<'a>,
    pub weights: RankWeights<'a>,
    pub gdp: Rc<GdpBank<'a>>,
    pub dsa: Rc<DsaBank<'a>>,
    pub stream: Rc<Stream<'a>>,
}

#[derive(Debug, Clone, Copy)]
struct UnitState {
    rows: usize,
    pages: usize,
}

/// Host step tables encoded and uploaded into `Workspace` before each prefill unit or decode step.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Tables {
    pub gdp_slots: Vec<i32>,
    pub gdp_first: Vec<i32>,
    pub dsa_slots: Vec<i64>,
    pub request_ids: Vec<i32>,
    pub page_table: Vec<i32>,
    pub table_batch: usize,
    pub table_width: usize,
    pub table_stride: usize,
    pub seqlens: Vec<i32>,
    pub fresh: Vec<usize>,
}

impl Tables {
    /// Single-sequence prefill unit tables (`table_batch = 1`, 1D `page_table[used]`, `table_stride = 0`,
    /// per-row causal `seqlens = [start + 1 ..= start + rows]`).
    pub fn prefill(slot: usize, start: usize, pages: &[u32], rows: usize) -> Result<Self> {
        ensure!(rows > 0, "NemoChonk prefill unit without rows");
        let end = start.checked_add(rows).context("NemoChonk prefill frontier overflow")?;
        let used = end.div_ceil(PAGE);
        ensure!(
            used <= pages.len(),
            "NemoChonk prefill {start}..{end} exceeds {} admitted pages",
            pages.len()
        );
        let mut t = Self {
            table_batch: 1,
            table_width: used,
            table_stride: 0,
            ..Self::default()
        };
        let slot_i32 = i32::try_from(slot)?;
        for pos in start..end {
            t.gdp_slots.push(slot_i32);
            t.gdp_first.push(0);
            t.dsa_slots
                .push(i64::from(pages[pos / PAGE]) * PAGE as i64 + (pos % PAGE) as i64);
            t.request_ids.push(0);
            t.seqlens.push(i32::try_from(pos + 1)?);
        }
        for &p in &pages[..used] {
            t.page_table.push(i32::try_from(p)?);
        }
        if start == 0 {
            t.fresh.push(slot);
        }
        Ok(t)
    }

    /// Decode / verify tables: EVERY row is its own DSA entry (`request_ids[i] = i`,
    /// `seqlens[i] = pos + 1`, 2D `page_table[rows, width]` at power-of-two `decode_page_stride`),
    /// while rows of the same sequence share `gdp_first` so speculative verify chains step
    /// sequentially over immutable committed GDP state.
    pub fn decode(
        sequences: &[(usize, usize, &[u32], usize)],
        pool_pages: usize,
        table_pages: usize,
    ) -> Result<Self> {
        ensure!(!sequences.is_empty(), "NemoChonk decode step without sequences");
        let mut t = Self::default();
        let mut entries: Vec<&[u32]> = Vec::new();
        let mut longest = 1usize;
        for &(slot, start, pages, rows) in sequences {
            ensure!(rows > 0, "NemoChonk decode sequence without rows");
            let end = start.checked_add(rows).context("NemoChonk decode frontier overflow")?;
            let max_used = end.div_ceil(PAGE);
            ensure!(
                max_used <= pages.len(),
                "NemoChonk decode {start}..{end} exceeds {} admitted pages",
                pages.len()
            );
            let first = i32::try_from(t.gdp_slots.len())?;
            let slot_i32 = i32::try_from(slot)?;
            for pos in start..end {
                let row_idx = i32::try_from(t.request_ids.len())?;
                let used = (pos + 1).div_ceil(PAGE);
                t.gdp_slots.push(slot_i32);
                t.gdp_first.push(first);
                t.dsa_slots
                    .push(i64::from(pages[pos / PAGE]) * PAGE as i64 + (pos % PAGE) as i64);
                t.request_ids.push(row_idx);
                t.seqlens.push(i32::try_from(pos + 1)?);
                entries.push(&pages[..used]);
                longest = longest.max(used);
            }
            if start == 0 {
                t.fresh.push(slot);
            }
        }
        let width = decode_page_stride(longest, pool_pages, table_pages);
        ensure!(
            width >= longest,
            "NemoChonk decode of {longest} pages exceeds its {width}-page table"
        );
        t.table_batch = entries.len();
        t.table_width = width;
        t.table_stride = width;
        for pages in entries {
            for &p in pages {
                t.page_table.push(i32::try_from(p)?);
            }
            t.page_table.extend(std::iter::repeat_n(0, width - pages.len()));
        }
        Ok(t)
    }

    pub fn rows(&self) -> usize {
        self.gdp_slots.len()
    }

    fn encoded(&self) -> [(&'static str, Vec<u8>); 6] {
        let i32s = |v: &[i32]| le_bytes(v, i32::to_le_bytes);
        let i64s = |v: &[i64]| le_bytes(v, i64::to_le_bytes);
        [
            ("gdp.slots", i32s(&self.gdp_slots)),
            ("gdp.first", i32s(&self.gdp_first)),
            ("dsa.slots", i64s(&self.dsa_slots)),
            ("request_ids", i32s(&self.request_ids)),
            ("page_table", i32s(&self.page_table)),
            ("seqlens", i32s(&self.seqlens)),
        ]
    }
}

fn le_bytes<T: Copy, const N: usize>(values: &[T], encode: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * N);
    for &value in values {
        out.extend_from_slice(&encode(value));
    }
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Terminal {
    Live,
    Retiring,
    Drained,
    Failed(String),
}

impl Terminal {
    fn retire(&mut self) -> Option<Result<()>> {
        match self {
            Self::Live => {
                *self = Self::Retiring;
                None
            }
            Self::Drained => Some(Ok(())),
            Self::Retiring => Some(Err(anyhow::anyhow!(
                "NemoChonk terminal teardown did not complete"
            ))),
            Self::Failed(error) => Some(Err(anyhow::anyhow!(
                "NemoChonk terminal teardown failed: {error}"
            ))),
        }
    }

    fn finish(&mut self, result: Result<()>) -> Result<()> {
        *self = match &result {
            Ok(()) => Self::Drained,
            Err(error) => Self::Failed(format!("{error:#}")),
        };
        result
    }
}

struct Rank<'a> {
    stream: Rc<Stream<'a>>,
    sm_count: usize,
    weights: RankWeights<'a>,
    decode: PhasePrograms<'a>,
    prefill: PhasePrograms<'a>,
    commit: Option<NemoChonkGdpCommit<'a>>,
    gdp: Rc<GdpBank<'a>>,
    dsa: Rc<DsaBank<'a>>,
    decode_ws: Workspace<'a>,
    units: Vec<Workspace<'a>>,
    gdp_scratch: Allocation<'a>,
}

/// Optional per-block hook invoked on the lane stream after each trunk block finishes
/// (used strictly by offline golden bisection; `None` during all serving).
pub type BlockDumpHook<'h> = &'h mut dyn FnMut(usize, Buffer, usize) -> Result<()>;

/// In-flight Spark prefill ticket binding one unit slot and block to its `SparkWave`.
pub struct Ticket {
    slot: usize,
    block_idx: usize,
    wave: SparkWave,
}

pub struct NemoChonkExecution<'a> {
    experts: RoutedExperts<'a>,
    cfg: NemoChonkConfig,
    resolved: Resolved,
    library: &'a NativeLibrary,
    rank: Rank<'a>,
    logits: Allocation<'a>,
    selector_owners: Vec<cuteafd_loader_placement::placement::planner::Allocation>,
    mtp: Option<NemoChonkMtp<'a>>,
    unit_state: Vec<Option<UnitState>>,
    verified: Option<usize>,
    terminal: Terminal,
}

impl<'a> NemoChonkExecution<'a> {
    pub fn new(
        cfg: &NemoChonkConfig,
        resolved: &Resolved,
        mount: Mount<'a>,
        experts: RoutedExperts<'a>,
        selector_owners: Vec<cuteafd_loader_placement::placement::planner::Allocation>,
    ) -> Result<Self> {
        ensure!(resolved.ranks() == 1, "NemoChonk executes on 1 coordinator GPU");
        let moe_sublayers: Vec<usize> = cfg
            .moe_blocks()
            .into_iter()
            .map(|b| cfg.blocks[b].mixer_sublayer)
            .collect();
        experts.validate_trunk(&moe_sublayers)?;

        let Mount {
            programs,
            weights,
            gdp,
            dsa,
            stream,
        } = mount;
        weights.validate_trunk(cfg)?;
        let device = stream.device;
        let library = device.library;
        let sm_count = device.run(|| library.sm_count())? as usize;
        let geom = programs::geometry(cfg, 1)?;
        let decode_rows = resolved.decode_rows;
        let unit_rows = usize::try_from(resolved.prefill.unit_rows)?;
        let waves = usize::try_from(resolved.prefill.waves)?;

        let decode = PhasePrograms::bind(programs, geom, resolved, NemoChonkMqaMode::Decode)?;
        let prefill = PhasePrograms::bind(programs, geom, resolved, NemoChonkMqaMode::Prefill)?;
        let drafter = gdp.commit_operands().is_ok();
        let commit = drafter
            .then(|| programs::bind_gdp_commit(programs, cfg, geom, &decode.gdp_core, decode_rows))
            .transpose()?;

        let step = RankStep {
            cfg,
            gdp: GdpLayout::new(cfg, 1)?,
            ranks: 1,
            has_dsa: true,
            context: resolved.context as u64,
            drafter,
        };
        let decode_ws = Workspace::allocate(device, 0, "decode", &step, Phase::Decode, decode_rows)?;
        let units = (0..waves)
            .map(|w| {
                Workspace::allocate(
                    device,
                    0,
                    &format!("unit.{w}"),
                    &step,
                    Phase::Prefill,
                    unit_rows,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        for (name, needed) in decode.scratch_needs() {
            decode_ws.require_scratch(name, needed)?;
        }
        for (name, needed) in prefill.scratch_needs() {
            for unit in &units {
                unit.require_scratch(name, needed)?;
            }
        }
        let gdp_scratch = workspace::gdp_scratch(
            device,
            0,
            &step,
            decode_rows,
            decode.gdp_core.layout.scratch_bytes,
        )?;
        device.run(|| {
            for ws in std::iter::once(&decode_ws).chain(&units) {
                // SAFETY: lane stream is live and idle on this device.
                unsafe { ws.reserve_uploads(library, stream.raw)? };
            }
            Ok(())
        })?;

        let logits = Allocation::new(
            device,
            decode_rows * cfg.vocab_size * 4,
            Tag::workspace("nemochonk.head.logits"),
        )?;
        let rank = Rank {
            stream,
            sm_count,
            weights,
            decode,
            prefill,
            commit,
            gdp,
            dsa,
            decode_ws,
            units,
            gdp_scratch,
        };
        Ok(Self {
            experts,
            cfg: cfg.clone(),
            resolved: resolved.clone(),
            library,
            rank,
            logits,
            selector_owners,
            mtp: None,
            unit_state: vec![None; waves],
            verified: None,
            terminal: Terminal::Live,
        })
    }

    pub fn mount_mtp(
        &mut self,
        programs: &'a Programs<'a>,
        weights: RankWeights<'a>,
        pages: Rc<MtpPages<'a>>,
    ) -> Result<()> {
        ensure!(self.mtp.is_none(), "NemoChonk MTP drafter mounted twice");
        ensure!(
            self.rank.commit.is_some(),
            "NemoChonk MTP requires GDP replay records and gdp_commit"
        );
        ensure!(
            self.experts.has_mtp(),
            "NemoChonk MTP requires mounted mtp_layers.0 MXFP4 routed experts"
        );
        ensure!(
            Rc::ptr_eq(pages.stream(), &self.rank.stream),
            "NemoChonk MTP pages must share rank 0's lane stream"
        );
        ensure!(
            pages.pages() == self.rank.dsa.layout().pages(),
            "NemoChonk MTP page pool differs from target DSA page pool"
        );
        let geom = programs::geometry(&self.cfg, 1)?;
        let mtp_progs = MtpPrograms::bind(programs, geom, &self.resolved)?;
        let capture = usize::try_from(self.resolved.prefill.unit_rows * self.resolved.prefill.waves)?;
        self.mtp = Some(NemoChonkMtp::new(
            &self.cfg,
            weights,
            mtp_progs,
            &self.rank.decode,
            pages,
            self.resolved.decode_rows,
            capture,
            self.resolved.context,
        )?);
        Ok(())
    }

    fn upload_tables(&self, ws: &Workspace<'a>, tables: &Tables, mxfp8: bool) -> Result<()> {
        ws.reset_step_state();
        let lib = self.library;
        let stream = self.rank.stream.raw;
        self.rank.stream.device.run(|| {
            for (plane, data) in tables.encoded() {
                // SAFETY: workspace plane ordered on rank 0 lane stream.
                unsafe { ws.upload(lib, plane, &data, stream)? };
            }
            if mxfp8 {
                unsafe {
                    upload_rotated_inputs(lib, ws, &self.cfg, self.cfg.dsa.n_heads, tables.rows(), stream)?;
                }
            }
            for &slot in &tables.fresh {
                for block in self.cfg.gdp_blocks() {
                    for region in self.rank.gdp.slot(block, slot)? {
                        // SAFETY: fresh request slot zeroed in stream order before block 0 reads it.
                        unsafe { lib.cuda_zero_bytes_async(region, region.bytes, stream)? };
                    }
                }
            }
            Ok(())
        })
    }

    fn embed_wide(&self, ws: &Workspace<'a>, tokens: &[u32], media: &MediaChunk) -> Result<()> {
        let lib = self.library;
        let stream = self.rank.stream.raw;
        let embedding = self
            .rank
            .weights
            .embedding
            .as_ref()
            .context("NemoChonk rank 0 lacks tok_embeddings")?;
        let rows = tokens.len();
        let ids = ws.rows("tokens", 0, rows, 1, 4)?;
        let embed = ws.rows("delta", 0, rows, self.cfg.dim, 2)?;
        let wide = ws.rows(
            "wide_residual",
            0,
            rows,
            self.cfg.wide_residual.num_residuals * self.cfg.dim,
            2,
        )?;
        self.rank.stream.device.run(|| {
            embedding.embed(tokens, ids, 1, embed, stream)?;
            if !media.indices.is_empty() {
                // `x` (`[rows, dim]` BF16) and `stage` are unused until block 0.
                let features = ws.rows("x", 0, rows, self.cfg.dim, 2)?;
                let indices = view(ws.plane("stage")?, 0, rows * 4)?;
                crate::shared::vision::still::inject(
                    &self.rank.stream,
                    media,
                    features,
                    indices,
                    embed,
                    rows,
                    self.cfg.dim,
                )?;
            }
            // SAFETY: `embed` (`delta`) and `wide_residual` are disjoint step planes.
            unsafe { init_wide_residual(lib, &self.cfg, embed, wide, rows, stream) }
        })
    }

    fn gdp_batch(&self, block_idx: usize, decode: bool, speculative: bool) -> Result<GdpBatch> {
        let layer = self.rank.gdp.layer(block_idx)?;
        let replay = if decode {
            let buf = match layer.replay {
                Some(r) => r,
                None if speculative => bail!("NemoChonk speculative verify requires GDP replay buffer"),
                None => self.rank.decode_ws.plane("gdp.replay")?,
            };
            Some(buf)
        } else {
            None
        };
        let scratch = if decode {
            self.rank.gdp_scratch.buffer
        } else {
            // Prefill unit passes its own unit scratch; caller overrides when needed.
            self.rank.decode_ws.plane("scratch")?
        };
        Ok(GdpBatch {
            state: layer.state,
            conv_state: layer.conv,
            replay,
            scratch,
            state_slots: self.rank.gdp.layout().slots(),
            speculative,
        })
    }

    fn dsa_batch(
        &self,
        block_idx: usize,
        has_indexer: bool,
        table_batch: usize,
        table_width: usize,
        table_stride: usize,
    ) -> Result<DsaBatch> {
        let layer = self.rank.dsa.layer(block_idx)?;
        Ok(DsaBatch {
            kv_cache: layer.kv,
            indexer_cache: has_indexer.then_some(layer.indexer).flatten(),
            pool_pages: self.rank.dsa.layout().pages(),
            table_batch,
            table_width,
            table_stride,
        })
    }

    fn unit_info(&self, unit: &Unit) -> Result<UnitState> {
        let st = self
            .unit_state
            .get(unit.slot)
            .copied()
            .flatten()
            .with_context(|| format!("NemoChonk unit {} slot {} was not begun", unit.index, unit.slot))?;
        ensure!(
            st.rows == unit.rows.len(),
            "NemoChonk unit {} rows differ from begin",
            unit.index
        );
        Ok(st)
    }

    fn target(&self) -> Result<Target<'_, 'a>> {
        let embedding = self
            .rank
            .weights
            .embedding
            .as_ref()
            .context("NemoChonk MTP requires tok_embeddings on rank 0")?;
        Ok(Target {
            library: self.library,
            decode_phase: &self.rank.decode,
            embedding,
            head_weight: self.rank.weights.head()?,
            logits: self.logits.buffer,
            vocab: self.cfg.vocab_size,
            verify: self.rank.decode_ws.plane("x")?,
            sm_count: self.rank.sm_count,
        })
    }

    /// Run a single-sequence prefill or decode forward with an optional per-block wide_residual dump
    /// hook (used strictly by `nemochonk-golden --bisect-layers` for M0-GPU layer bisection).
    pub fn run_prefill_with_block_dump(
        &mut self,
        p: &Placement,
        tokens: &[u32],
        mut on_block: Option<BlockDumpHook<'_>>,
    ) -> Result<Vec<f32>> {
        self.require_live()?;
        let rows = tokens.len();
        ensure!(rows > 0 && rows <= self.rank.units[0].rows, "bisect rows {rows} out of unit range");
        let tables = Tables::prefill(p.slot, p.len, &p.pages, rows)?;
        let ws = &self.rank.units[0];
        self.upload_tables(ws, &tables, self.rank.prefill.mxfp8.is_some())?;
        self.embed_wide(ws, tokens, &MediaChunk::default())?;
        let unit_scratch = ws.plane("scratch")?;
        for block_idx in 0..self.cfg.blocks.len() {
            let block = self.cfg.blocks[block_idx];
            let (gdp, dsa) = match block.mixer {
                BlockMixer::Gdp => {
                    let mut b = self.gdp_batch(block_idx, false, false)?;
                    b.scratch = unit_scratch;
                    (Some(b), None)
                }
                BlockMixer::Dsa { has_indexer, .. } => (
                    None,
                    Some(self.dsa_batch(block_idx, has_indexer, 1, tables.table_width, 0)?),
                ),
            };
            let ctx = StepCtx {
                cfg: &self.cfg,
                phase: &self.rank.prefill,
                weights: &self.rank.weights,
                ws: &self.rank.units[0],
                library: self.library,
                stream: self.rank.stream.raw,
                rows,
                sm_count: self.rank.sm_count,
            };
            self.rank.stream.device.run(|| unsafe {
                ctx.run_mixer(block_idx, gdp, dsa)?;
                ctx.run_ffn(block_idx, ExpertV2SourceKind::Prefill, Some(0), &mut self.experts)
            })?;
            if let Some(hook) = on_block.as_deref_mut() {
                self.drain_and_check_spark()?;
                let wr = self.rank.units[0].rows(
                    "wide_residual",
                    0,
                    rows,
                    self.cfg.wide_residual.num_residuals * self.cfg.dim,
                    2,
                )?;
                hook(block_idx, wr, rows)?;
            }
        }
        let ctx = StepCtx {
            cfg: &self.cfg,
            phase: &self.rank.prefill,
            weights: &self.rank.weights,
            ws: &self.rank.units[0],
            library: self.library,
            stream: self.rank.stream.raw,
            rows,
            sm_count: self.rank.sm_count,
        };
        let last_x = self.rank.units[0].rows("x", rows - 1, 1, self.cfg.dim, 2)?;
        let out_logits = view(self.logits.buffer, 0, self.cfg.vocab_size * 4)?;
        self.rank.stream.device.run(|| unsafe {
            ctx.readout_final()?;
            ctx.lm_head(1, last_x, out_logits)
        })?;
        self.drain_and_check_spark()?;
        let mut host = vec![0u8; self.cfg.vocab_size * 4];
        self.rank
            .stream
            .device
            .run(|| self.library.copy_d2h_quiescent(&mut host, out_logits))?;
        Ok(host
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    /// Drain the rank stream and immediately check `spark_waves::healthy()` before reading
    /// device state or emitting bisect dumps / logits (a failed remote Spark wave can release
    /// device waits over invalid data; `shared/spark_waves.rs`).
    fn drain_and_check_spark(&self) -> Result<()> {
        drain_then_check_spark(
            || self.rank.stream.drain(),
            self.experts.has_spark(),
            crate::shared::spark_waves::healthy,
        )
    }

    fn terminal_teardown(&mut self) -> Result<()> {
        let device = self.rank.stream.device;
        if let Some(spark) = self.experts.spark.as_mut() {
            device.run(|| spark.link().terminal_quiesce())?;
        }
        self.drain()?;
        if let Some(spark) = self.experts.spark.as_mut() {
            let link = spark.link();
            device.run(|| {
                link.terminal_drain_copies()?;
                link.terminal_release()
            })?;
        }
        Ok(())
    }

    fn drain(&self) -> Result<()> {
        self.rank.stream.drain()
    }
}

impl Drop for NemoChonkExecution<'_> {
    fn drop(&mut self) {
        // Quiesce QPs, drain streams/copies, and release Spark registrations before any
        // `RequestPlane` backing allocation or workspace can drop.
        crate::shared::decode_graph::fatal_drain(
            self.shutdown(),
            "NemoChonk execution owner drop",
        );
    }
}

fn drain_then_check_spark(
    drain: impl FnOnce() -> Result<()>,
    has_spark: bool,
    check_healthy: impl FnOnce() -> Result<()>,
) -> Result<()> {
    drain()?;
    if has_spark {
        check_healthy()?;
    }
    Ok(())
}

impl<'a> Execution<'a> for NemoChonkExecution<'a> {
    type Ticket = Ticket;

    fn library(&self) -> &'a NativeLibrary {
        self.library
    }

    fn require_live(&self) -> Result<()> {
        ensure!(
            self.terminal == Terminal::Live,
            "NemoChonk execution is no longer live ({:?})",
            self.terminal
        );
        if self.experts.has_spark() {
            crate::shared::spark_waves::healthy()?;
        }
        Ok(())
    }

    fn shutdown(&mut self) -> Result<()> {
        if let Some(outcome) = self.terminal.retire() {
            return outcome;
        }
        let result = self.terminal_teardown();
        self.terminal.finish(result)
    }

    fn selector_ready(&mut self, selector: &mut TokenSelector<'a>) -> Result<()> {
        super::ready::selector_ready(selector, &self.resolved.devices, &self.selector_owners)
    }

    fn route(&self, block_idx: usize) -> FfnRoute {
        match self.cfg.blocks.get(block_idx).map(|b| b.ffn) {
            Some(BlockFfn::Moe { sublayer }) if !self.experts.has_trunk(sublayer) => FfnRoute::Spark,
            _ => FfnRoute::Local,
        }
    }

    fn verify_bucket_rows(&self, rows: usize) -> usize {
        rows
    }

    fn verify_explore_bucket(&self, _rows: usize) -> Option<usize> {
        None
    }

    fn coverage(&self) -> Option<Rc<LaunchCoverage>> {
        None
    }

    fn begin_prefill_unit(
        &mut self,
        unit: &Unit,
        p: &Placement,
        tokens: &[u32],
        media: &MediaChunk,
    ) -> Result<()> {
        ensure!(
            unit.slot < self.rank.units.len(),
            "NemoChonk unit slot {} outside admitted waves",
            unit.slot
        );
        let rows = tokens.len();
        ensure!(rows == unit.rows.len(), "NemoChonk unit token count mismatch");
        let start = p.len + unit.rows.start;
        let tables = Tables::prefill(p.slot, start, &p.pages, rows)?;
        let ws = &self.rank.units[unit.slot];
        self.upload_tables(ws, &tables, self.rank.prefill.mxfp8.is_some())?;
        self.embed_wide(ws, tokens, media)?;
        self.unit_state[unit.slot] = Some(UnitState {
            rows,
            pages: tables.table_width,
        });
        Ok(())
    }

    fn attention(&mut self, block_idx: usize, unit: &Unit) -> Result<()> {
        let st = self.unit_info(unit)?;
        let ws = &self.rank.units[unit.slot];
        let block = self
            .cfg
            .blocks
            .get(block_idx)
            .with_context(|| format!("NemoChonk block {block_idx} out of range"))?;
        let (gdp, dsa) = match block.mixer {
            BlockMixer::Gdp => {
                let mut b = self.gdp_batch(block_idx, false, false)?;
                b.scratch = ws.plane("scratch")?;
                (Some(b), None)
            }
            BlockMixer::Dsa { has_indexer, .. } => (
                None,
                Some(self.dsa_batch(block_idx, has_indexer, 1, st.pages, 0)?),
            ),
        };
        let ctx = StepCtx {
            cfg: &self.cfg,
            phase: &self.rank.prefill,
            weights: &self.rank.weights,
            ws,
            library: self.library,
            stream: self.rank.stream.raw,
            rows: st.rows,
            sm_count: self.rank.sm_count,
        };
        self.rank
            .stream
            .device
            .run(|| unsafe { ctx.run_mixer(block_idx, gdp, dsa) })
    }

    fn local_ffn(&mut self, block_idx: usize, unit: &Unit) -> Result<()> {
        let st = self.unit_info(unit)?;
        let ctx = StepCtx {
            cfg: &self.cfg,
            phase: &self.rank.prefill,
            weights: &self.rank.weights,
            ws: &self.rank.units[unit.slot],
            library: self.library,
            stream: self.rank.stream.raw,
            rows: st.rows,
            sm_count: self.rank.sm_count,
        };
        self.rank.stream.device.run(|| unsafe {
            ctx.run_ffn(block_idx, ExpertV2SourceKind::Prefill, Some(unit.slot), &mut self.experts)
        })
    }

    fn send_experts(&mut self, block_idx: usize, unit: &Unit) -> Result<Ticket> {
        let st = self.unit_info(unit)?;
        let ctx = StepCtx {
            cfg: &self.cfg,
            phase: &self.rank.prefill,
            weights: &self.rank.weights,
            ws: &self.rank.units[unit.slot],
            library: self.library,
            stream: self.rank.stream.raw,
            rows: st.rows,
            sm_count: self.rank.sm_count,
        };
        let wave = self
            .rank
            .stream
            .device
            .run(|| unsafe { ctx.send_spark_ffn(block_idx, unit.slot, &mut self.experts) })?;
        Ok(Ticket {
            slot: unit.slot,
            block_idx,
            wave,
        })
    }

    fn land_experts(&mut self, block_idx: usize, unit: &Unit, ticket: Ticket) -> Result<()> {
        if ticket.slot != unit.slot || ticket.block_idx != block_idx {
            self.experts.abort_spark(ticket.wave);
            bail!(
                "NemoChonk Spark wave (slot={}, block={}) landed on (slot={}, block={block_idx})",
                ticket.slot,
                ticket.block_idx,
                unit.slot
            );
        }
        let st = self.unit_info(unit)?;
        let ctx = StepCtx {
            cfg: &self.cfg,
            phase: &self.rank.prefill,
            weights: &self.rank.weights,
            ws: &self.rank.units[unit.slot],
            library: self.library,
            stream: self.rank.stream.raw,
            rows: st.rows,
            sm_count: self.rank.sm_count,
        };
        self.rank.stream.device.run(|| unsafe {
            ctx.land_spark_ffn(block_idx, &mut self.experts, ticket.wave)
        })
    }

    fn end_unit(&mut self, unit: &Unit) -> Result<()> {
        let st = self.unit_info(unit)?;
        let ws = &self.rank.units[unit.slot];
        let ctx = StepCtx {
            cfg: &self.cfg,
            phase: &self.rank.prefill,
            weights: &self.rank.weights,
            ws,
            library: self.library,
            stream: self.rank.stream.raw,
            rows: st.rows,
            sm_count: self.rank.sm_count,
        };
        self.rank.stream.device.run(|| unsafe { ctx.readout_final() })?;
        if let Some(mtp) = &self.mtp {
            let unit_rows = usize::try_from(self.resolved.prefill.unit_rows)?;
            let offset = unit.slot * unit_rows;
            ensure!(
                offset + st.rows <= mtp.capture_capacity()?,
                "NemoChonk prefill capture {} exceeds MTP capture capacity {}",
                offset + st.rows,
                mtp.capture_capacity()?
            );
            let src = ws.rows("x", 0, st.rows, self.cfg.dim, 2)?;
            let dst = mtp.capture_rows(offset, st.rows)?;
            self.rank.stream.device.run(|| unsafe {
                copy_device_ordered(self.library, dst, src, src.bytes, self.rank.stream.raw)
            })?;
        }
        Ok(())
    }

    fn head(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits> {
        let st = self.unit_info(unit)?;
        let count = rows.len();
        ensure!(
            count > 0 && rows.end <= st.rows && count <= self.resolved.decode_rows,
            "NemoChonk head rows {rows:?} out of bounds (unit={}, decode_rows={})",
            st.rows,
            self.resolved.decode_rows
        );
        let ws = &self.rank.units[unit.slot];
        let x_rows = ws.rows("x", rows.start, count, self.cfg.dim, 2)?;
        let out_logits = view(self.logits.buffer, 0, count * self.cfg.vocab_size * 4)?;
        let ctx = StepCtx {
            cfg: &self.cfg,
            phase: &self.rank.prefill,
            weights: &self.rank.weights,
            ws,
            library: self.library,
            stream: self.rank.stream.raw,
            rows: st.rows,
            sm_count: self.rank.sm_count,
        };
        self.rank
            .stream
            .device
            .run(|| unsafe { ctx.lm_head(count, x_rows, out_logits) })?;
        Ok(DeviceLogits {
            ptr: out_logits.ptr,
            rows: count,
            vocab: self.cfg.vocab_size,
            stride: self.cfg.vocab_size,
            stream: self.rank.stream.raw,
            greedy: None,
        })
    }

    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        if let Some(slot) = self.unit_state.get_mut(unit.slot) {
            *slot = None;
        }
        Ok(())
    }

    fn verify(
        &mut self,
        sequences: &[(&mut Placement, &[u32])],
        step: Step,
        media: &MediaChunk,
    ) -> Result<DeviceLogits> {
        ensure!(
            self.verified.is_none(),
            "NemoChonk speculative verify started before previous verify accepted"
        );
        ensure!(
            step.rows > 0 && step.rows <= self.resolved.decode_rows && step.capacity == self.resolved.decode_rows,
            "NemoChonk decode/verify step {step:?} exceeds DECODE_ROWS {}",
            self.resolved.decode_rows
        );
        let speculative = step.mode == VerifyMode::Verify;
        let seq_args: Vec<(usize, usize, &[u32], usize)> = sequences
            .iter()
            .map(|(p, toks)| (p.slot, p.len, p.pages.as_slice(), toks.len()))
            .collect();
        let tables = Tables::decode(
            &seq_args,
            self.rank.dsa.layout().pages(),
            self.resolved.context.div_ceil(PAGE),
        )?;
        ensure!(tables.rows() == step.rows, "NemoChonk verify row count mismatch");
        let tokens: Vec<u32> = sequences
            .iter()
            .flat_map(|(_, toks)| toks.iter().copied())
            .collect();
        self.upload_tables(&self.rank.decode_ws, &tables, self.rank.decode.mxfp8.is_some())?;
        self.embed_wide(&self.rank.decode_ws, &tokens, media)?;

        let expert_kind = if speculative {
            ExpertV2SourceKind::MtpVerify
        } else {
            ExpertV2SourceKind::Decode
        };
        for block_idx in 0..self.cfg.blocks.len() {
            let block = self.cfg.blocks[block_idx];
            let (gdp, dsa) = match block.mixer {
                BlockMixer::Gdp => (Some(self.gdp_batch(block_idx, true, speculative)?), None),
                BlockMixer::Dsa { has_indexer, .. } => (
                    None,
                    Some(self.dsa_batch(
                        block_idx,
                        has_indexer,
                        tables.table_batch,
                        tables.table_width,
                        tables.table_stride,
                    )?),
                ),
            };
            let ctx = StepCtx {
                cfg: &self.cfg,
                phase: &self.rank.decode,
                weights: &self.rank.weights,
                ws: &self.rank.decode_ws,
                library: self.library,
                stream: self.rank.stream.raw,
                rows: step.rows,
                sm_count: self.rank.sm_count,
            };
            self.rank.stream.device.run(|| unsafe {
                ctx.run_mixer(block_idx, gdp, dsa)?;
                ctx.run_ffn(block_idx, expert_kind, None, &mut self.experts)
            })?;
        }

        let x_rows = self.rank.decode_ws.rows("x", 0, step.rows, self.cfg.dim, 2)?;
        let out_logits = view(self.logits.buffer, 0, step.rows * self.cfg.vocab_size * 4)?;
        let ctx = StepCtx {
            cfg: &self.cfg,
            phase: &self.rank.decode,
            weights: &self.rank.weights,
            ws: &self.rank.decode_ws,
            library: self.library,
            stream: self.rank.stream.raw,
            rows: step.rows,
            sm_count: self.rank.sm_count,
        };
        self.rank.stream.device.run(|| unsafe {
            ctx.readout_final()?;
            ctx.lm_head(step.rows, x_rows, out_logits)
        })?;

        if speculative {
            self.verified = Some(step.rows);
        }
        Ok(DeviceLogits {
            ptr: out_logits.ptr,
            rows: step.rows,
            vocab: self.cfg.vocab_size,
            stride: self.cfg.vocab_size,
            stream: self.rank.stream.raw,
            greedy: None,
        })
    }

    fn accept(&mut self, kept: &[Kept]) -> Result<()> {
        let verified_rows = self
            .verified
            .take()
            .context("NemoChonk accept without active speculative verify")?;
        let active: Vec<&Kept> = kept
            .iter()
            .filter(|k| k.kept.is_some_and(|n| n > 0))
            .collect();
        if active.is_empty() {
            return Ok(());
        }
        let commit = self
            .rank
            .commit
            .as_ref()
            .context("NemoChonk accept without bound gdp_commit program")?;
        let [state, conv_state, replay] = self.rank.gdp.commit_operands()?;
        let seqs = active.len();
        let mut table = Vec::with_capacity(seqs * 3);
        for k in &active {
            table.push(i32::try_from(k.slot)?);
        }
        for k in &active {
            table.push(i32::try_from(k.first_row)?);
        }
        for k in &active {
            let keep = k.kept.unwrap_or(0);
            ensure!(
                k.first_row + keep <= verified_rows,
                "NemoChonk gdp_commit keep range exceeds verified rows"
            );
            table.push(i32::try_from(keep)?);
        }
        validate_commit_table(
            &table,
            seqs,
            self.rank.gdp.layout().slots(),
            commit.layout.replay_rows,
        )?;
        let bytes = le_bytes(&table, i32::to_le_bytes);
        let tables_buf = view(self.rank.decode_ws.plane("gdp.tables")?, 0, bytes.len())?;
        self.rank.stream.device.run(|| unsafe {
            self.rank
                .decode_ws
                .upload(self.library, "gdp.tables", &bytes, self.rank.stream.raw)?;
            commit.launch(
                GdpCommitBatch {
                    sequences: seqs,
                    layers: self.rank.gdp.layout().layers(),
                    slots: self.rank.gdp.layout().slots(),
                    state,
                    conv_state,
                    replay,
                    tables: tables_buf,
                },
                self.rank.stream.raw,
            )?;
            Ok(())
        })
    }

    fn cancel(&mut self, _p: &Placement) -> Result<()> {
        self.verified = None;
        Ok(())
    }

    fn complete(&mut self) -> Result<()> {
        Ok(())
    }

    fn drafter(&self) -> usize {
        if self.mtp.is_some() {
            self.resolved.mtp
        } else {
            0
        }
    }

    fn mtp_update(
        &mut self,
        source: Source,
        catchups: &[Catchup],
        slot_media: &[Option<RequestMedia>],
    ) -> Result<()> {
        let target = self.target()?;
        let mtp = self
            .mtp
            .as_ref()
            .context("NemoChonk mtp_update without mounted drafter")?;
        self.rank
            .stream
            .device
            .run(|| mtp.update(&target, source, catchups, slot_media))
    }

    fn mtp_draft(
        &mut self,
        proposals: &[Propose],
        select: &mut dyn FnMut(&DeviceLogits, &[u64]) -> Result<Vec<u32>>,
    ) -> Result<Vec<Vec<u32>>> {
        let embedding = self
            .rank
            .weights
            .embedding
            .as_ref()
            .context("NemoChonk MTP draft requires tok_embeddings")?;
        let target = Target {
            library: self.library,
            decode_phase: &self.rank.decode,
            embedding,
            head_weight: self.rank.weights.head()?,
            logits: self.logits.buffer,
            vocab: self.cfg.vocab_size,
            verify: self.rank.decode_ws.plane("x")?,
            sm_count: self.rank.sm_count,
        };
        let mtp = self
            .mtp
            .as_ref()
            .context("NemoChonk mtp_draft without mounted drafter")?;
        let experts = &mut self.experts;
        self.rank
            .stream
            .device
            .run(|| mtp.draft(&target, experts, proposals, select))
    }

    fn mtp_discard(&mut self, slot: usize) -> Result<()> {
        if let Some(mtp) = &self.mtp {
            mtp.pages.discard(slot)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decode_tables_are_row_independent_and_share_sequence_gdp_first() -> Result<()> {
        let p0 = [3u32, 7];
        let p1 = [11u32];
        // Sequence 0 verifies 3 rows starting at pos 63 (crosses page 0 -> page 1); seq 1 decodes 1 row at pos 5.
        let t = Tables::decode(&[(0, 63, &p0, 3), (1, 5, &p1, 1)], 1024, 2048)?;
        assert_eq!(t.rows(), 4);
        assert_eq!(t.gdp_slots, [0, 0, 0, 1]);
        assert_eq!(t.gdp_first, [0, 0, 0, 3]);
        assert_eq!(t.request_ids, [0, 1, 2, 3]);
        assert_eq!(t.seqlens, [64, 65, 66, 6]);
        assert_eq!(t.table_batch, 4);
        assert_eq!(t.table_width, 64);
        assert_eq!(t.table_stride, 64);
        assert_eq!(t.page_table[0..2], [3, 0]);
        assert_eq!(t.page_table[64..66], [3, 7]);
        assert_eq!(t.page_table[128..130], [3, 7]);
        assert_eq!(t.page_table[192..194], [11, 0]);
        assert_eq!(t.dsa_slots, [3 * 64 + 63, 7 * 64, 7 * 64 + 1, 11 * 64 + 5]);
        Ok(())
    }

    #[test]
    fn prefill_tables_use_1d_page_table_and_causal_seqlens() -> Result<()> {
        let pages = [4u32, 9];
        let t = Tables::prefill(2, 62, &pages, 4)?;
        assert_eq!(t.table_batch, 1);
        assert_eq!(t.table_width, 2);
        assert_eq!(t.table_stride, 0);
        assert_eq!(t.page_table, [4, 9]);
        assert_eq!(t.request_ids, [0, 0, 0, 0]);
        assert_eq!(t.seqlens, [63, 64, 65, 66]);
        assert_eq!(t.gdp_slots, [2, 2, 2, 2]);
        assert_eq!(t.gdp_first, [0, 0, 0, 0]);
        assert!(t.fresh.is_empty());
        Ok(())
    }

    #[test]
    fn post_drain_spark_health_check_fails_closed_before_emitting_dumps_or_logits() -> Result<()> {
        // When a remote Spark wave fails, stream drain can complete after waits are released
        // over invalid data; `drain_then_check_spark` must fail closed before reading outputs.
        let mut drained = false;
        let err = drain_then_check_spark(
            || {
                drained = true;
                Ok(())
            },
            true,
            || Err(anyhow::anyhow!("Spark wave failed: peer disconnected")),
        )
        .unwrap_err();
        assert!(drained, "drain must execute before health check");
        assert!(err.to_string().contains("peer disconnected"), "{err:#}");

        // Healthy Spark link passes cleanly.
        assert!(drain_then_check_spark(|| Ok(()), true, || Ok(())).is_ok());
        // Local 0-Spark execution does not invoke Spark health check.
        assert!(drain_then_check_spark(
            || Ok(()),
            false,
            || Err(anyhow::anyhow!("must not be called without Sparks")),
        )
        .is_ok());

        // Real `cuteafd_transport::health::record_failure` + `spark_waves::healthy()` subprocess check
        // (isolated in a child test process so process-global transport health is not poisoned here).
        const CHILD_ENV: &str = "CUTEAFD_TEST_NEMOCHONK_POST_DRAIN_SPARK_FAIL";
        if std::env::var_os(CHILD_ENV).is_some() {
            cuteafd_transport::health::record_failure("injected remote Spark wave failure");
            let err = drain_then_check_spark(
                || Ok(()),
                true,
                crate::shared::spark_waves::healthy,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("injected remote Spark wave failure"),
                "expected failed remote wave to fail post-drain health check: {err:#}"
            );
            return Ok(());
        }
        let exe = std::env::current_exe()?;
        let out = std::process::Command::new(exe)
            .arg("--exact")
            .arg("families::nemochonk::execution::tests::post_drain_spark_health_check_fails_closed_before_emitting_dumps_or_logits")
            .arg("--nocapture")
            .env(CHILD_ENV, "1")
            .output()?;
        ensure!(
            out.status.success(),
            "post-drain spark health subprocess failed: status={:?}, stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stderr)
        );
        Ok(())
    }
}
