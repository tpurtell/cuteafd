//! Rank-local projection and mathematical chain. The shared scheduler owns
//! transport, rank-ordered reductions, cache slots and row workspaces; this
//! object never resolves a new program or allocates a new buffer in a round.
use crate::shared::dense_trellis::mul1_prefill::{self, Mul1Prefill, Mul1PrefillScratch};
use cuteafd_transport::ExpertV2SourceKind;
use super::weights::{Layer, Projection as Weight, RankWeights};
use crate::shared::{
    dense_trellis::{self, CoreWeights, Projection, ProjectionLayout, ProjectionScratch},
    memory::{
        Tag,
        device::{Allocation, Device},
    },
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::GqaRowServingLayout as KvLayout;
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer, F32Add, F32Bf16Narrow,
    dense_trellis::{TrellisDType, TrellisRoute},
    draft_projection::{ProjectionOutput as NativeOutput, ProjectionSchedule},
    ergo::{
        NormBatch, QkvPostBatch,
        core_ops::{AttentionOps, BranchBatch, CoreOps, RouteBatch, SharedBatch},
    },
    native_attention::Fp8Projections,
    programs::Programs,
};
use cuteafd_loader_ergo::{families::ergo::ErgoConfig, families::ergo::weight_layout::GlobalLayout, families::ergo::weight_layout::ProjectionKey, families::ergo::weight_layout::ProjectionOutput, families::ergo::weight_layout::RankProjections};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_placement::placement::planner::native_attention::NativeResolution;
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::c_void,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectionId {
    Qkv,
    AttentionOut,
    DenseUp,
    DenseDown,
    SharedUp,
    SharedDown,
    Head,
}

impl ProjectionId {
    fn key(self) -> &'static str {
        match self {
            Self::Qkv => "attn.wqkv",
            Self::AttentionOut => "attn.wo",
            Self::DenseUp => "ffn.up",
            Self::DenseDown => "ffn.down",
            Self::SharedUp => "moe.shared_up",
            Self::SharedDown => "moe.shared_down",
            Self::Head => "global.head",
        }
    }

    fn shape(self, cfg: &ErgoConfig, ranks: usize) -> (usize, usize) {
        let h = cfg.hidden;
        match self {
            Self::Qkv => (h, (cfg.heads + 2 * cfg.kv_heads) * cfg.head_dim / ranks),
            Self::AttentionOut => (cfg.heads * cfg.head_dim / ranks, h),
            Self::DenseUp => (h, cfg.dense_intermediate / ranks),
            Self::DenseDown => (cfg.dense_intermediate / ranks, h),
            Self::SharedUp => (h, cfg.shared_intermediate / ranks),
            Self::SharedDown => (cfg.shared_intermediate / ranks, h),
            Self::Head => (h, cfg.vocab_size),
        }
    }

    pub fn partial(self, ranks: usize) -> bool {
        ranks == 2
            && matches!(
                self,
                Self::AttentionOut | Self::DenseDown | Self::SharedDown
            )
    }

    fn dtype(self, ranks: usize) -> ProjectionOutput {
        if self.partial(ranks) || self == Self::Head {
            ProjectionOutput::F32
        } else {
            ProjectionOutput::Bf16
        }
    }

    fn weight<'w, 'a>(self, w: &'w RankWeights<'a>, layer: usize) -> Result<&'w Weight<'a>> {
        if self == Self::Head {
            return w
                .head
                .as_ref()
                .context("Ergo vocabulary head is not owned by this rank");
        }
        w.layers
            .get(layer)
            .context("Ergo layer index")?
            .matrices
            .get(self.key())
            .with_context(|| format!("Ergo layer {layer} has no {}", self.key()))
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Branch {
    Attention,
    Ffn,
}
impl Branch {
    fn pre(self) -> &'static str {
        match self {
            Self::Attention => "norm.attention",
            Self::Ffn => "norm.ffn",
        }
    }
    fn post(self) -> (&'static str, &'static str, &'static str) {
        match self {
            Self::Attention => (
                "norm.post_attention",
                "gate.attention.b",
                "gate.attention.r",
            ),
            Self::Ffn => ("norm.post_ffn", "gate.ffn.b", "gate.ffn.r"),
        }
    }
}

fn layer<'w, 'a>(w: &'w RankWeights<'a>, index: usize) -> Result<&'w Layer<'a>> {
    w.layers.get(index).context("Ergo layer index")
}
fn operand(w: &Layer<'_>, name: &str) -> Result<Buffer> {
    Ok(w.operands
        .get(name)
        .with_context(|| format!("Ergo owner {name} absent"))?
        .buffer)
}

fn key(w: &CoreWeights<'_>) -> ProjectionKey {
    (
        w.shape[1],
        w.shape[0],
        if w.side == TrellisSide::Input { 2 } else { 1 },
        dense_trellis::codebook(w),
        w.bits,
    )
}
fn trellis_dtype(output: ProjectionOutput) -> TrellisDType {
    match output {
        ProjectionOutput::Bf16 => TrellisDType::Bf16,
        ProjectionOutput::F32 => TrellisDType::F32,
    }
}
fn native_dtype(output: ProjectionOutput) -> NativeOutput {
    match output {
        ProjectionOutput::Bf16 => NativeOutput::Bf16,
        ProjectionOutput::F32 => NativeOutput::F32,
    }
}

/// A rank-local owner. The two projection arenas are the exact E1 charges.
/// Native BF16 and compact programs bind only the shapes in this rank's plan.
pub struct RankCore<'a> {
    device: Device<'a>,
    stream: *mut c_void,
    rank: usize,
    ranks: usize,
    rows: usize,
    head_rows: usize,
    cfg: ErgoConfig,
    pub attention: AttentionOps<'a>,
    math: CoreOps<'a>,
    add: F32Add<'a>,
    narrow: F32Bf16Narrow<'a>,
    trellis: BTreeMap<(ProjectionKey, ProjectionOutput), Projection<'a>>,
    projection_scratch: Option<ProjectionScratch<'a>>,
    prefill: Option<Mul1Prefill<'a>>,
    fp8: Fp8Projections<'a>,
    fp8_f32: Fp8Projections<'a>,
    fp8_head: Option<Fp8Projections<'a>>,
    fp8_scratch: Option<Allocation<'a>>,
}

impl<'a> RankCore<'a> {
    #[allow(clippy::too_many_arguments)]
    fn bind(
        programs: &'a Programs<'a>,
        device: Device<'a>,
        cfg: &ErgoConfig,
        global: &GlobalLayout,
        rank: usize,
        ranks: usize,
        admitted: &RankProjections,
        full: KvLayout,
        sliding: KvLayout,
    ) -> Result<(Self, Option<ProjectionLayout>, usize)> {
        ensure!(
            matches!(ranks, 1 | 2)
                && rank < ranks
                && cfg.heads % ranks == 0
                && (1..=4096).contains(&admitted.native_rows)
                && admitted.native_programs.resolution == NativeResolution::Exact,
            "Ergo rank needs exact resolved projection admission"
        );
        let rows = admitted.native_rows;
        let head_rows = admitted.head_rows;
        let shapes = |fp8, output| {
            admitted
                .native
                .iter()
                .filter(|r| r.layout.fp8 == fp8 && r.output == output)
                .map(|r| (r.layout.shape[1], r.layout.shape[0]))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect::<Vec<_>>()
        };
        let mut bf16_f32 = shapes(false, ProjectionOutput::F32);
        bf16_f32.push((cfg.hidden, cfg.experts)); // replicated router owner, never compressed
        let head_owner = rank + 1 == ranks;
        ensure!(
            admitted.native_head.as_ref()
                == if head_owner {
                    global.head_native.as_ref()
                } else {
                    None
                },
            "Ergo admitted native head differs from owning rank"
        );
        let head_bf16 = head_owner
            && (global.head_bf16 > 0 || global.head_native.as_ref().is_some_and(|h| !h.fp8));
        let math = CoreOps::load_selected(
            programs,
            ranks,
            rank,
            rows,
            head_rows,
            &shapes(false, ProjectionOutput::Bf16),
            &bf16_f32,
            head_bf16,
        )?;

        let mut required = 0;
        let mut bind_fp8 =
            |geometry: &[(usize, usize)], output, capacity| -> Result<Fp8Projections<'a>> {
                let p = Fp8Projections::load_scheduled(
                    programs,
                    geometry,
                    capacity,
                    output,
                    ProjectionSchedule::Static,
                )?;
                for &(k, n) in geometry {
                    required = required.max(p.scratch_bytes(k, n)?);
                }
                Ok(p)
            };
        let fp8 = bind_fp8(
            &shapes(true, ProjectionOutput::Bf16),
            NativeOutput::Bf16,
            rows,
        )?;
        let fp8_f32 = bind_fp8(
            &shapes(true, ProjectionOutput::F32),
            NativeOutput::F32,
            rows,
        )?;
        let fp8_head = admitted
            .native_head
            .as_ref()
            .filter(|h| h.fp8)
            .map(|h| -> Result<Fp8Projections<'a>> {
                let p = Fp8Projections::load_static_decode(
                    programs,
                    &[(h.shape[1], h.shape[0])],
                    head_rows,
                    NativeOutput::F32,
                )?;
                required = required.max(p.scratch_bytes(h.shape[1], h.shape[0])?);
                Ok(p)
            })
            .transpose()?;
        ensure!(
            u64::try_from(required)? == admitted.native_programs.fp8_scratch_bytes,
            "Ergo native FP8 workspace differs from exact plan"
        );
        let bound = math
            .projection_program_names()
            .chain(fp8.program_names())
            .chain(fp8_f32.program_names())
            .chain(fp8_head.iter().flat_map(|p| p.program_names()))
            .collect::<BTreeSet<_>>();
        ensure!(
            bound
                == admitted
                    .native_programs
                    .programs
                    .iter()
                    .map(String::as_str)
                    .collect(),
            "Ergo native bound program inventory differs from exact plan"
        );

        let mut projection_layout: Option<ProjectionLayout> = None;
        let mut trellis = BTreeMap::new();
        for (&((k, n, side, book, bits), output), &capacity) in &admitted.programs {
            let program = Projection::load_geometry_bits_static(
                programs,
                k,
                n,
                side,
                bits,
                book,
                capacity,
                trellis_dtype(output),
            )?;
            let route = if side == 2 {
                TrellisRoute::Core
            } else {
                TrellisRoute::Local
            };
            ensure!(
                program
                    .program
                    .decode_route_thresholds(route, capacity)?
                    .is_empty(),
                "Ergo compact projection ({k},{n},{side},{bits}) requires a native row-independent route"
            );
            let mut layout = ProjectionLayout::new(&program.program, capacity)?;
            layout.rows = admitted.chain_rows();
            match &mut projection_layout {
                Some(layouts) => layouts.merge(&layout)?,
                None => projection_layout = Some(layout),
            }
            trellis.insert(((k, n, side, book, bits), output), program);
        }
        let bound_trellis = trellis.values().flat_map(|p| {
            let policy = p.program.policy();
            [&policy.native_input, &policy.native, &policy.output_program]
        }).map(String::as_str).collect::<BTreeSet<_>>();
        ensure!(bound_trellis == admitted.trellis_programs.iter().map(String::as_str).collect(),
            "Ergo static trellis bound inventory differs from exact plan");
        ensure!(
            projection_layout.is_some() == admitted.scratch.is_some(),
            "Ergo trellis scratch owner missing"
        );
        if let (Some(actual), Some(expected)) = (&projection_layout, &admitted.scratch) {
            ensure!(
                actual.rows == expected.rows && actual.extents == expected.extents,
                "Ergo trellis projection workspace differs from exact plan"
            );
        }
        let attention = AttentionOps::load(programs, cfg.heads / ranks, full, sliding)?;
        let add = device.library.f32_add()?;
        let narrow = device.library.f32_bf16_narrow()?;
        Ok((
            Self {
                device,
                stream: std::ptr::null_mut(),
                rank,
                ranks,
                rows,
                head_rows,
                cfg: cfg.clone(),
                attention,
                math,
                add,
                narrow,
                trellis,
                projection_scratch: None,
                prefill: None,
                fp8,
                fp8_f32,
                fp8_head,
                fp8_scratch: None,
            },
            projection_layout,
            required,
        ))
    }

    /// Load modules before the measured baseline; no lane storage is allocated.
    #[allow(clippy::too_many_arguments)]
    pub fn preload(
        programs: &'a Programs<'a>,
        device: Device<'a>,
        cfg: &ErgoConfig,
        global: &GlobalLayout,
        rank: usize,
        ranks: usize,
        admitted: &RankProjections,
        full: KvLayout,
        sliding: KvLayout,
    ) -> Result<()> {
        device.run(|| {
            if let Some(owner) = admitted.prefill() {
                ensure!(ranks == 1 && owner.sms == device.library.sm_count()?,
                    "Ergo prefill owner does not match the physical TP1 device");
                let names = owner.programs();
                let (loaded, _) = programs.load_matching(|name| name.strip_prefix(mul1_prefill::PREFIX)
                    .is_some_and(|stem| names.contains(stem)))?;
                ensure!(loaded == names.len(), "Ergo target MUL1 prefill package incomplete");
            }
            Self::bind(
                programs, device, cfg, global, rank, ranks, admitted, full, sliding,
            )
            .map(|_| ())
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load(
        programs: &'a Programs<'a>,
        device: Device<'a>,
        cfg: &ErgoConfig,
        global: &GlobalLayout,
        rank: usize,
        ranks: usize,
        admitted: &RankProjections,
        full: KvLayout,
        sliding: KvLayout,
        stream: *mut c_void,
    ) -> Result<Self> {
        device.run(|| {
            let (mut core, layout, fp8_bytes) = Self::bind(
                programs, device, cfg, global, rank, ranks, admitted, full, sliding,
            )?;
            // SAFETY: startup supplies this rank's live lane stream, owned
            // by the scheduler until the bound projection scratch retires.
            ensure!(
                !stream.is_null()
                    && unsafe { device.library.cuda_stream_device(stream)? } == device.id,
                "Ergo rank scratch requires its live lane stream"
            );
            core.stream = stream;
            core.projection_scratch = layout
                .map(|s| s.allocate(device, Tag::workspace("ergo/native-projection")))
                .transpose()?;
            core.prefill = admitted.prefill().map(|owner| {
                ensure!(ranks == 1 && owner.capacity == core.rows, "Ergo target prefill rank geometry");
                // The static chain also serves the F32 head with its own row limit.
                let scratch = Mul1PrefillScratch::allocate(device, owner, None, Tag::workspace("ergo/mul1-prefill"))?;
                Mul1Prefill::new(programs, scratch)
            }).transpose()?;
            core.fp8_scratch = (fp8_bytes > 0)
                .then(|| Allocation::new(device, fp8_bytes, Tag::workspace("ergo/native-fp8")))
                .transpose()?;
            Ok(core)
        })
    }

    /// Why this rank's admitted core has no zero-waste decode route, if it has none.
    /// Only the BF16 core projections have `_live` twins: the static FP8
    /// (fp8-compact) and static trellis (MC K6/K8) routes take no `live_rows_ptr`.
    pub fn live_ineligible(&self) -> Vec<String> {
        let mut reasons = Vec::new();
        if self.fp8.program_names().chain(self.fp8_f32.program_names()).next().is_some() {
            reasons.push(format!("rank {}: static FP8 core projections (fp8-compact view) have no *_live route", self.rank));
        }
        if !self.trellis.is_empty() {
            reasons.push(format!("rank {}: static trellis core projections (MC K6/K8 view) have no *_live route", self.rank));
        }
        reasons
    }

    /// `*_live` programs and native entry points this rank's bucketed decode
    /// sections launch and the package or library lacks. Probes the manifest
    /// only; nothing loads.
    pub fn missing_live(&self) -> Vec<String> {
        let mut missing = self.math.missing_live();
        missing.extend(self.attention.missing_live());
        missing
    }

    /// Loads this rank's `_live` twins, on its device, once bucketed decode resolves active.
    pub fn bind_live(&mut self) -> Result<()> {
        self.math.bind_live()?;
        self.attention.bind_live()
    }

    fn bound_stream(&self, stream: *mut c_void) -> Result<()> {
        ensure!(
            stream == self.stream,
            "Ergo rank uses a single admitted lane stream"
        );
        Ok(())
    }

    fn check(&self, rows: usize, buffers: &[Buffer]) -> Result<()> {
        ensure!(
            (1..=self.rows).contains(&rows)
                && buffers.iter().all(|b| b.device_id == self.device.id
                    && b.flags == 0
                    && !b.ptr.is_null()
                    && b.ptr as usize % 16 == 0),
            "Ergo rank rows or device operand differ from admission"
        );
        Ok(())
    }

    fn disjoint(operands: &[(Buffer, usize)]) -> Result<()> {
        for (i, &(buf, bytes)) in operands.iter().enumerate() {
            ensure!(buf.bytes >= bytes, "Ergo projection operand is short");
            let start = buf.ptr as usize;
            let end = start
                .checked_add(bytes)
                .context("Ergo projection operand overflow")?;
            for &(previous, extent) in &operands[..i] {
                let lower = previous.ptr as usize;
                let upper = lower
                    .checked_add(extent)
                    .context("Ergo projection operand overflow")?;
                ensure!(
                    end <= lower || upper <= start,
                    "Ergo native projection operands overlap"
                );
            }
        }
        Ok(())
    }

    fn trellis(
        &self,
        w: &CoreWeights<'_>,
        dtype: ProjectionOutput,
    ) -> Result<(&Projection<'a>, &ProjectionScratch<'a>)> {
        let key = key(w);
        Ok((
            self.trellis
                .get(&(key, dtype))
                .with_context(|| format!("Ergo unbound trellis shape {key:?} {dtype:?}"))?,
            self.projection_scratch
                .as_ref()
                .context("Ergo rank has no trellis workspace")?,
        ))
    }

    /// The last rank's head uses F32 output. TP2 K-split projection IDs yield raw
    /// F32 partials. No H128/svh or narrowing occurs until reduce() has both.
    #[allow(clippy::too_many_arguments)]
    pub fn project(
        &self,
        kind: ExpertV2SourceKind,
        weights: &RankWeights<'_>,
        layer: usize,
        id: ProjectionId,
        rows: usize,
        x: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        self.bound_stream(stream)?;
        let (k, n) = id.shape(&self.cfg, self.ranks);
        let dtype = id.dtype(self.ranks);
        self.check(rows, &[x, out])?;
        ensure!(
            x.bytes >= rows * k * 2
                && out.bytes >= rows * n * native_dtype(dtype).bytes()
                && (id != ProjectionId::Head || (self.rank + 1 == self.ranks && rows <= self.head_rows)),
            "Ergo projection activation or destination extent"
        );
        let weight = id.weight(weights, layer)?;
        let live = super::live_rows::current();
        self.device.run(|| match weight {
            Weight::Bf16(w) if id == ProjectionId::Head => {
                // SAFETY: typed rank buffers and lifetime supplied by scheduler.
                unsafe { self.math.logits_live(x, w.buffer, out, rows, live, stream) }
            }
            Weight::Bf16(w) => {
                // SAFETY: checked by selected projection and stream ordered.
                unsafe {
                    self.math.project_selected_live(
                        x,
                        w.buffer,
                        out,
                        rows,
                        k,
                        n,
                        native_dtype(dtype),
                        live,
                        stream,
                    )
                }
            }
            Weight::BlockFp8 { values, scales } => {
                let scratch = self
                    .fp8_scratch
                    .as_ref()
                    .context("Ergo native FP8 scratch absent")?
                    .buffer;
                ensure!(
                    values.buffer.bytes >= n * k
                        && scales.buffer.bytes >= n / 128 * (k / 128) * 4
                        && [values.buffer, scales.buffer]
                            .iter()
                            .all(|b| b.device_id == self.device.id),
                    "Ergo FP8 values/scale extent or device"
                );
                self.check(rows, &[values.buffer, scales.buffer, scratch])?;
                Self::disjoint(&[
                    (x, rows * k * 2),
                    (values.buffer, n * k),
                    (scales.buffer, n / 128 * (k / 128) * 4),
                    (out, rows * n * native_dtype(dtype).bytes()),
                    (scratch, scratch.bytes),
                ])?;
                let p = if id == ProjectionId::Head {
                    self.fp8_head
                        .as_ref()
                        .context("Ergo native head not admitted")?
                } else if dtype == ProjectionOutput::F32 {
                    &self.fp8_f32
                } else {
                    &self.fp8
                };
                // SAFETY: resident weights and lane buffers retained by caller through stream completion.
                // A non-null live word requires the shape's `_live` twin (never a fallback).
                unsafe {
                    p.launch_live(
                        x.ptr,
                        values.buffer.ptr,
                        scales.buffer.ptr,
                        out,
                        scratch,
                        rows,
                        k,
                        n,
                        live,
                        stream,
                    )?;
                }
                Ok(())
            }
            Weight::Trellis(w) => {
                ensure!(w.shape == [n, k], "Ergo trellis weight geometry");
                ensure!(live.is_null(), "Ergo static trellis core has no zero-waste route (refusing exact-row fallback)");
                if let (ExpertV2SourceKind::Prefill, Some(owner)) = (kind, &self.prefill) {
                    use cuteafd_loader_placement::formats::mul1_prefill::{Output, Precision};
                    ensure!(id != ProjectionId::Head && dtype == ProjectionOutput::Bf16,
                        "Ergo prefill requires a TP1 body projection");
                    let dense = mul1_prefill::matrix(w, Output::Bf16).context("Ergo MUL1 prefill geometry")?;
                    if owner.runs(dense, rows) {
                        // SAFETY: bound_stream serializes all waves using this rank's
                        // owner. Lane activations and weights live until the drain.
                        return unsafe { owner.launch(dense, rows, x, w, out, stream) };
                    }
                    ensure!(owner.precision() == Precision::A16, "Ergo A8 prefill cannot fall back to the chain");
                }
                let (p, scratch) = self.trellis(w, dtype)?;
                if id.partial(self.ranks) {
                    p.core_into(rows, x, w, scratch, out, stream)
                } else {
                    p.local(rows, x, w, scratch, out, stream)
                }
            }
        })
    }

    /// Both rank buffers are now resident on this device in rank-0, rank-1
    /// order. Trellis pairs add in transformed F32 space before one egress;
    /// native pairs add in canonical F32 space. Narrow exactly once to BF16.
    #[allow(clippy::too_many_arguments)]
    pub fn reduce(
        &self,
        weights: &RankWeights<'_>,
        layer: usize,
        id: ProjectionId,
        rows: usize,
        rank0: Buffer,
        rank1: Buffer,
        reduced: Buffer,
        egress: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        self.bound_stream(stream)?;
        ensure!(
            id.partial(self.ranks),
            "Ergo reduce requires a TP2 input split"
        );
        let (_, n) = id.shape(&self.cfg, self.ranks);
        self.check(rows, &[rank0, rank1, reduced, out])?;
        let count = rows * n;
        ensure!(
            rank0.bytes >= count * 4
                && rank1.bytes >= count * 4
                && reduced.bytes >= count * 4
                && out.bytes >= count * 2,
            "Ergo TP2 partial extent mismatch"
        );
        let weight = id.weight(weights, layer)?;
        let source = if matches!(weight, Weight::Trellis(_)) {
            egress
        } else {
            reduced
        };
        self.check(rows, &[source])?;
        ensure!(source.bytes >= count * 4, "Ergo TP2 egress extent");
        let source_start = source.ptr as usize;
        let out_start = out.ptr as usize;
        ensure!(
            source_start
                .checked_add(count * 4)
                .is_some_and(|e| e <= out_start)
                || out_start
                    .checked_add(count * 2)
                    .is_some_and(|e| e <= source_start),
            "Ergo TP2 narrow aliases source"
        );
        let live = super::live_rows::current();
        self.device.run(|| {
            match weight {
                Weight::Trellis(w) => {
                    ensure!(live.is_null(), "Ergo static trellis K-split meet has no zero-waste route");
                    let (p, _) = self.trellis(w, ProjectionOutput::F32)?;
                    p.reduced_f32(&self.add, rows, rank0, rank1, reduced, w, egress, stream)?;
                }
                _ => {
                    // SAFETY: checked typed ordered F32 spans, caller retains both until completion;
                    // a bucketed section adds and narrows only the rows below the live count.
                    unsafe {
                        self.add.launch_live(rank0, rank1, reduced, rows, n, live, stream)?;
                    }
                }
            }
            if live.is_null() {
                // SAFETY: same active device, typed disjoint source/output spans checked above.
                unsafe { self.narrow.launch(source.ptr, out.ptr, count, stream) }
            } else {
                // SAFETY: as above; the rank's step header outlives every replay.
                unsafe { self.narrow.launch_live(source.ptr, out.ptr, rows, n, live, stream) }
            }
        })
    }

    pub fn embed(
        &self,
        w: &RankWeights<'_>,
        rows: usize,
        ids: Buffer,
        residual: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        self.bound_stream(stream)?;
        ensure!(self.rank == 0, "Ergo embedding only resides on rank zero");
        let table = w
            .embedding
            .as_ref()
            .context("Ergo embedding owner absent")?
            .buffer();
        self.device.run(|| {
            // SAFETY: rank-owned device or mapped host table, scheduler retains IDs and output.
            unsafe { self.math.embed(table, ids, residual, rows, stream) }
        })
    }

    pub fn pre_norm(
        &self,
        w: &RankWeights<'_>,
        index: usize,
        branch: Branch,
        rows: usize,
        residual: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        self.bound_stream(stream)?;
        let weight = operand(layer(w, index)?, branch.pre())?;
        self.check(rows, &[residual, out])?;
        let live = super::live_rows::current();
        self.device.run(|| {
            // SAFETY: FFI validates typed spans, retained by caller.
            unsafe {
                self.math.pre_norm.launch_live(
                    &NormBatch {
                        rows,
                        x: residual,
                        weight,
                        out,
                    },
                    live,
                    stream,
                )
            }
        })
    }

    pub fn final_norm(
        &self,
        w: &RankWeights<'_>,
        rows: usize,
        residual: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        self.bound_stream(stream)?;
        self.check(rows, &[residual, out])?;
        let live = super::live_rows::current();
        self.device.run(|| {
            // SAFETY: this rank's final norm weight is retained, output distinct from F32 residual.
            unsafe {
                self.math.pre_norm.launch_live(
                    &NormBatch {
                        rows,
                        x: residual,
                        weight: w.final_norm.buffer,
                        out,
                    },
                    live,
                    stream,
                )
            }
        })
    }

    pub fn qkv_post(
        &self,
        w: &RankWeights<'_>,
        index: usize,
        rows: usize,
        qkv: Buffer,
        positions: Buffer,
        cos: Buffer,
        sin: Buffer,
        slots: Buffer,
        query: Buffer,
        cache: Buffer,
    ) -> Result<QkvPostBatch> {
        let l = layer(w, index)?;
        Ok(QkvPostBatch {
            rows,
            qkv,
            q_weight: operand(l, "attn.q_norm")?,
            k_weight: operand(l, "attn.k_norm")?,
            positions,
            cos,
            sin,
            slots,
            query,
            cache,
        })
    }

    pub fn relu_squared(
        &self,
        rows: usize,
        id: ProjectionId,
        activation: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        self.bound_stream(stream)?;
        ensure!(
            matches!(id, ProjectionId::DenseUp | ProjectionId::SharedUp),
            "Ergo ReLU2 requires up projection"
        );
        let (_, n) = id.shape(&self.cfg, self.ranks);
        self.check(rows, &[activation])?;
        self.device.run(|| {
            // SAFETY: graph-stable lane activation, same active stream.
            unsafe { self.math.relu_squared_live(rows, n, activation, super::live_rows::current(), stream) }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn route(
        &self,
        w: &RankWeights<'_>,
        index: usize,
        rows: usize,
        x: Buffer,
        scores: Buffer,
        ids: Buffer,
        weights: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        self.bound_stream(stream)?;
        let l = layer(w, index)?;
        self.device.run(|| {
            // SAFETY: validated route shape and lane-owned buffers, replicated BF16 router weight.
            // A bucketed section routes with the live selector: padded rows get
            // ids = UINT32_MAX and weights = 0, which every consumer skips.
            unsafe {
                self.math.route_live(
                    &RouteBatch {
                        rows,
                        x,
                        gate: operand(l, "moe.router")?,
                        bias: operand(l, "moe.router_bias")?,
                        scores,
                        ids,
                        weights,
                    },
                    super::live_rows::current(),
                    stream,
                )
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_shared(
        &self,
        w: &RankWeights<'_>,
        index: usize,
        rows: usize,
        shared: Buffer,
        routed: Buffer,
        normalized_f32: Buffer,
        normalized_bf16: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        self.bound_stream(stream)?;
        let scale = operand(layer(w, index)?, "moe.shared_expert_output_norm")?;
        self.device.run(|| {
            // SAFETY: caller ordered both completed BF16 branches; FFI validates spans.
            unsafe {
                self.math.add_shared_live(
                    &SharedBatch {
                        rows,
                        shared,
                        scale,
                        routed,
                        normalized_f32,
                        normalized_bf16,
                        out,
                    },
                    super::live_rows::current(),
                    stream,
                )
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn finish_branch(
        &self,
        w: &RankWeights<'_>,
        index: usize,
        kind: Branch,
        rows: usize,
        branch: Buffer,
        residual: Buffer,
        normalized: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        self.bound_stream(stream)?;
        let l = layer(w, index)?;
        let (norm, b, r) = kind.post();
        self.device.run(|| {
            // SAFETY: normalized scratch distinct; FFI allows in-place residual only.
            unsafe {
                self.math.finish_branch_live(
                    &BranchBatch {
                        rows,
                        branch,
                        norm: operand(l, norm)?,
                        b: operand(l, b)?,
                        r: operand(l, r)?,
                        residual,
                        normalized,
                    },
                    super::live_rows::current(),
                    stream,
                )
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires official Ergo checkpoint headers"]
    fn rank_chain_projected_operands_follow_installed_admission() -> Result<()> {
        use cuteafd_loader_ergo::{families::ergo::core::CoreInventory, families::ergo::weight_layout::LayerLayout};
        use cuteafd_loader_placement::plan::Checkpoint;
        let snapshot = std::path::PathBuf::from(std::env::var("ERGO_MXFP4_SNAPSHOT")?);
        let cfg = ErgoConfig::read(&snapshot)?;
        let cp = Checkpoint::open(&snapshot)?;
        let core = CoreInventory::from_checkpoint(&cfg, &cp)?;
        let ids = [
            ProjectionId::Qkv,
            ProjectionId::AttentionOut,
            ProjectionId::DenseUp,
            ProjectionId::DenseDown,
            ProjectionId::SharedUp,
            ProjectionId::SharedDown,
        ];
        for ranks in [1, 2] {
            for i in 0..cfg.layers {
                for l in LayerLayout::ranks(&cfg, i, ranks, &core)? {
                    for id in ids {
                        if let Some(weight) = l.native.get(id.key()) {
                            let (k, n) = id.shape(&cfg, ranks);
                            assert_eq!(weight.shape, [n, k]);
                            assert_eq!(
                                ProjectionOutput::F32 == id.dtype(ranks),
                                ranks == 2
                                    && weight.split
                                        == cuteafd_loader_ergo::families::ergo::core::CoreSplit::Input
                            );
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
