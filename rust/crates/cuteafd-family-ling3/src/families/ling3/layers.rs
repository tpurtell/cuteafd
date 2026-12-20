//! One Ling decoder layer on one coordinator rank, in the frozen reference
//! order (`python/reference/families/ling3/model.py::block_forward`; ARCH
//! sections 2-5): input RMSNorm -> KDA or gated MLA -> residual add -> post
//! RMSNorm -> dense FFN or MoE (routed + shared) -> residual add; the final
//! norm feeds the head. The residual stays BF16 like the reference; adds never
//! alias (`hidden + delta -> update`, then `update + delta -> hidden`).
//!
//! [`super::plan`] fixes the order as [`Local`] launches between host joins;
//! [`Layer::run`] is their device implementation over [`Kernels`] bound by
//! name through [`super::programs`]. Kernel choice depends only on the phase
//! capacity (`DECODE_ROWS` or the 4096-row prefill programs), never on live
//! rows. A bucketed decode section launches the `*_live` twins at its rung
//! with the step header as `live_rows_ptr` ([`Layer::live`]).
//!
//! On a pair every split output projection (KDA `o_proj`, dense and shared
//! `down_proj`) emits this rank's F32 partial; [`Local::ReduceDelta`] and
//! [`Local::ReduceShared`] add both ranks' partials in rank order in F32 and
//! round once to BF16, so both ranks hold the same bits.
use super::{plan::Local, programs::{Gate, Phase as Names}, weights::{Fp8, FfnWeights, GateWeights, KdaWeights, MlaWeights, RankWeights,
    RouterWeights}, workspace::Workspace};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    draft_projection::ProjectionOutput,
    ling3::{fp8_schedule, DenseMlaBatch, GateUvFp8Batch, LingDenseMla, LingMlaGateUvFp8, LingMlaQAbsorbFp8, LingMlaRankNormPack,
        LingQkvAFp8, QAbsorbFp8Batch, QkvAFp8Batch, RankNormPackBatch},
    native_attention::Fp8Projections,
    programs::{Program, Programs, Scalar},
    projected_kda::{self, ProjectedKda},
    CuteafdDeviceBuffer as Buffer, NativeLibrary,
};
use cuteafd_loader_ling3::families::ling3::Ling3Config;
use std::{collections::BTreeMap, ffi::c_void};

/// MLA heads (whole-owned layers) and the fused `qkv_a` row stride.
const MLA_HEADS: usize = 64;
const QKV_A_STRIDE: usize = cuteafd_ffi::ling3::QKV_A_STRIDE;
const NORM: &[&str] = &["x", "weight", "bias", "cos", "sin", "positions", "out"];
const PROJECTION: &[&str] = &["x", "w", "out"];
const LIVE: &str = "live_rows_ptr";

/// Which RMSNorm of a layer (or the final norm).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Norm {
    Input(usize),
    Post(usize),
    Final,
}

/// Where one layer's FFN runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ffn {
    /// Dense SwiGLU (`0..first_dense`).
    Dense,
    /// Routed experts on this coordinator (RTX-onboarded) plus the shared expert.
    Local,
    /// Routed experts on the Spark ranks plus the shared expert.
    Spark,
}

/// Row byte widths of the KDA stage: q, k, v, f, g, the core output (`[rows, d]`) and beta.
pub fn kda_stage(cfg: &Ling3Config, ranks: usize) -> Vec<usize> {
    let d = cfg.kda_width() / ranks;
    let mut widths = vec![d * 2; 6];
    widths.push(cfg.heads / ranks * 2);
    widths
}

/// Row byte widths of the MLA stage: qkv_a, q_resid, q, query, attn, lse, gate logits, uv.
pub fn mla_stage(cfg: &Ling3Config) -> Vec<usize> {
    let h = MLA_HEADS;
    vec![QKV_A_STRIDE * 2, cfg.q_lora_rank * 2, h * cfg.q_head_dim() * 2, h * cuteafd_ffi::ling3::LATENT_DIM * 2,
        h * cfg.kv_lora_rank * 2, h * 4, h * 2, h * cfg.v_head_dim * 2]
}

/// The widest dense/shared FFN width on a rank (the loader's `RankStep::ffn_width`).
pub fn ffn_width(cfg: &Ling3Config, ranks: usize) -> usize {
    let dense = if cfg.first_dense > 0 { cfg.dense_intermediate } else { 0 };
    cfg.shared_intermediate.max(dense) / ranks
}

/// Row byte widths of the FFN stage: gate, up, act, shared output, router logits, ids, weights.
pub fn ffn_stage(cfg: &Ling3Config, ranks: usize) -> Vec<usize> {
    let w = ffn_width(cfg, ranks);
    vec![w * 2, w * 2, w * 2, cfg.hidden * 2, cfg.experts * 4, cfg.topk * 4, cfg.topk * 4]
}

/// Indices into [`ffn_stage`].
pub const SHARED: usize = 3;
pub const IDS: usize = 5;
pub const WEIGHTS: usize = 6;

/// The MLA programs of a rank that owns MLA layers.
pub struct MlaKernels<'a> {
    qkv_a: LingQkvAFp8<'a>,
    pack: LingMlaRankNormPack<'a>,
    absorb: LingMlaQAbsorbFp8<'a>,
    pub attention: LingDenseMla<'a>,
    /// The BF16 head gate; `None` runs the native FP8 one of `projections`.
    gate: Option<Program<'a>>,
    gate_uv: LingMlaGateUvFp8<'a>,
}

/// Every program one phase of one rank launches, bound once by name.
pub struct Kernels<'a> {
    pub decode: bool,
    /// `*_live` twins: launches take the rung as `rows` and a trailing `live_rows_ptr`.
    pub live: bool,
    /// Coordinator ranks (1 or 2): KDA heads and FFN neurons divide by it.
    pub ranks: usize,
    norm: Program<'a>,
    projections: Fp8Projections<'a>,
    /// A pair's F32-output `o_proj` / `down_proj` partial projections.
    partials: Option<Fp8Projections<'a>>,
    pub kda: ProjectedKda<'a>,
    beta: Program<'a>,
    pub mla: Option<MlaKernels<'a>>,
    router: Program<'a>,
    /// The distinct dense FFN / shared expert SwiGLU programs and, per decoder layer, its index.
    activations: Vec<Program<'a>>,
    activation_of: Vec<usize>,
    pub add: cuteafd_ffi::Bf16Add<'a>,
    /// A pair's rank-ordered F32 reduce and its one BF16 rounding.
    reduce: Option<(cuteafd_ffi::F32Add<'a>, cuteafd_ffi::F32Bf16Narrow<'a>)>,
}

/// The BF16-output and (on a pair) F32-partial FP8 projection shapes `(K, N)` of one rank.
pub fn projection_shapes(cfg: &Ling3Config, ranks: usize, mla: bool) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
    let (h, d) = (cfg.hidden, cfg.kda_width() / ranks);
    let mut whole = vec![(h, d), (h, cfg.shared_intermediate / ranks)];
    let mut outputs = vec![(d, h), (cfg.shared_intermediate / ranks, h)];
    if cfg.first_dense > 0 {
        whole.push((h, cfg.dense_intermediate / ranks));
        outputs.push((cfg.dense_intermediate / ranks, h));
    }
    if mla {
        whole.extend([(cfg.q_lora_rank, MLA_HEADS * cfg.q_head_dim()), (MLA_HEADS * cfg.v_head_dim, h)]);
    }
    if ranks == 1 {
        whole.append(&mut outputs);
    }
    (whole, outputs)
}

impl<'a> Kernels<'a> {
    /// Bind `names` (one phase of [`super::programs::programs`]) for one rank of `ranks`;
    /// `mla`: the rank owns MLA layers; `live`: `names` are the `*_live` twins.
    pub fn bind(programs: &'a Programs<'a>, cfg: &Ling3Config, names: &Names, capacity: usize, decode: bool,
        live: bool, ranks: usize, mla: bool) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && (!live || decode), "Ling binds one or two ranks; live twins are decode only");
        let (mut whole, outputs) = projection_shapes(cfg, ranks, mla);
        if matches!(names.mla_gate, Gate::Fp8(_)) { whole.push((cfg.hidden, MLA_HEADS)); }
        let load = |shapes: &[(usize, usize)], output| -> Result<Fp8Projections<'a>> {
            let mut projections = if decode { Fp8Projections::load_decode_base_only(programs, shapes, capacity, output)? }
                else { Fp8Projections::load_scheduled_base_only(programs, shapes, capacity, output, fp8_schedule(capacity))? };
            if live {
                let missing = projections.bind_live(programs);
                ensure!(missing.is_empty(), "Ling bucketed decode lacks live FP8 projections: {}", missing.join(", "));
            }
            Ok(projections)
        };
        let projections = load(&whole, ProjectionOutput::Bf16)?;
        let partials = (ranks == 2).then(|| load(&outputs, ProjectionOutput::F32)).transpose()?;
        let pointers = |base: &[&'static str]| -> Vec<&'static str> {
            let mut pointers = base.to_vec();
            if live { pointers.push(LIVE); }
            pointers
        };
        let mut bound: BTreeMap<String, usize> = BTreeMap::new();
        let mut distinct = Vec::new();
        let mut activations = Vec::new();
        for program in &names.ffn_activation {
            let index = *bound.entry(program.name().to_owned()).or_insert_with(|| {
                distinct.push(program.name().to_owned());
                distinct.len() - 1
            });
            activations.push(index);
        }
        let distinct = distinct.iter().map(|name| {
            let base: &[&'static str] = if name.contains("_post_silu_split_") { &["gate", "up", "out"] }
                else { &["gate", "up", "hidden"] };
            programs.program(name, &pointers(base))
        }).collect::<Result<Vec<_>, _>>()?;
        let mla = mla.then(|| -> Result<MlaKernels<'a>> {
            let qkv_a = if decode { LingQkvAFp8::load_decode(programs, capacity)? } else { LingQkvAFp8::load_prefill(programs)? };
            ensure!(LingQkvAFp8::program_name(capacity, live) == names.mla_qkv_a.name(),
                "Ling qkv_a binding differs from its program name");
            ensure!(!live || qkv_a.has_live(), "Ling bucketed decode lacks {}", names.mla_qkv_a.name());
            Ok(MlaKernels {
                qkv_a,
                pack: LingMlaRankNormPack::bind(programs, names.mla_rank_norm_pack.name())?,
                absorb: LingMlaQAbsorbFp8::bind(programs, names.mla_q_absorb.name())?,
                attention: LingDenseMla::bind(programs, names.mla_attention.name())?,
                gate: match &names.mla_gate {
                    Gate::Bf16(program) => Some(programs.program(program.name(), &pointers(PROJECTION))?),
                    Gate::Fp8(_) => None,
                },
                gate_uv: LingMlaGateUvFp8::bind(programs, names.mla_gate_uv.name())?,
            })
        }).transpose()?;
        if !decode {
            // One route per prefill unit size (#1023): every program that would otherwise branch
            // on its live rows attests exact rows through the phase capacity.
            let exact = projections.program_names().chain(partials.iter().flat_map(Fp8Projections::program_names))
                .chain([names.kda_core.name()]).chain(mla.is_some().then(|| names.mla_qkv_a.name()));
            crate::shared::decode_graph::require_exact_prefill_rows(programs, exact, capacity)?;
            require_chunked_kda(names.kda_core.name(), &programs.spec(names.kda_core.name())?.geometry)?;
        }
        let library = programs.library();
        Ok(Self {
            decode,
            live,
            ranks,
            norm: programs.program(names.norm.name(), &pointers(NORM))?,
            projections,
            partials,
            kda: ProjectedKda::bind(programs, names.kda_core.name())?,
            beta: programs.program(names.kda_beta.name(), &pointers(PROJECTION))?,
            mla,
            router: programs.program(names.router.name(), &pointers(PROJECTION))?,
            activations: distinct,
            activation_of: activations,
            add: library.bf16_add()?,
            reduce: if ranks == 2 { Some((library.f32_add()?, library.f32_bf16_narrow()?)) } else { None },
        })
    }

    /// The widest manifest scratch the phase workspace's shared plane serves.
    pub fn scratch_needs(&self, cfg: &Ling3Config) -> Result<Vec<(String, usize)>> {
        let mut needs = Vec::new();
        let (whole, outputs) = projection_shapes(cfg, self.ranks, self.mla.is_some());
        for &(k, n) in &whole {
            needs.push((format!("native FP8 n{n} k{k}"), self.projections.scratch_bytes(k, n)?));
        }
        if let Some(partials) = &self.partials {
            for &(k, n) in &outputs {
                needs.push((format!("native FP8 n{n} k{k} f32"), partials.scratch_bytes(k, n)?));
            }
        }
        if let Some(mla) = &self.mla {
            needs.push(("qkv_a".into(), mla.qkv_a.scratch_bytes()?));
            needs.push(("dense MLA".into(), mla.attention.layout.scratch));
            if mla.gate.is_none() {
                needs.push(("FP8 head gate".into(), self.projections.scratch_bytes(cfg.hidden, MLA_HEADS)?));
            }
        }
        if !self.decode {
            needs.push(("chunked KDA core".into(), self.kda.layout.scratch));
        }
        Ok(needs)
    }
}

/// KDA recurrent operands of one layer and the step's sequence tables.
#[derive(Debug, Clone, Copy)]
pub struct KdaBatch {
    pub state: Buffer,
    pub conv: Buffer,
    pub replay: Buffer,
    /// Decode core scratch (`kda.scratch`); prefill uses the unit's scratch plane.
    pub scratch: Buffer,
    pub sequences: usize,
    pub state_slots: usize,
    pub speculative: bool,
}

/// MLA page backing and the step's attention tables.
#[derive(Debug, Clone, Copy)]
pub struct MlaBatch {
    pub bms: Option<super::bms::Binding>,
    pub cache: Buffer,
    pub cache_pages: usize,
    pub batch: usize,
    pub page_table_width: usize,
    /// Single validated `rope_mscale` scalar shared by both `pack` (K) and `absorb` (Q).
    pub rope_mscale: f32,
}

/// What a rank of a pair reads from its peer in this lane: its two receive slots (`plan::Slot`).
#[derive(Debug, Clone, Copy)]
pub struct PeerView {
    pub rank: usize,
    pub attention: Buffer,
    pub ffn: Buffer,
}

/// One layer step on one rank: kernels, weights, the workspace and its stream.
pub struct Layer<'s, 'a> {
    pub cfg: &'s Ling3Config,
    pub k: &'s Kernels<'a>,
    pub w: &'s RankWeights<'a>,
    pub ws: &'s Workspace<'a>,
    pub library: &'a NativeLibrary,
    pub stream: *mut c_void,
    /// Launch rows: the step's (or unit's) rows, or a bucketed section's rung.
    pub rows: usize,
    /// The step header a bucketed section launches with (`k.live`); null: exact rows.
    pub live: *const u32,
    pub kda: Option<KdaBatch>,
    pub mla: Option<MlaBatch>,
    pub peer: Option<PeerView>,
}

/// BF16 elementwise add: exact `rows * hidden` when `live` is null, live-row guarded otherwise.
fn add_bf16(add: &cuteafd_ffi::Bf16Add<'_>, a: Buffer, b: Buffer, out: Buffer, rows: usize, hidden: usize,
    live: *const u32, stream: *mut c_void) -> Result<()> {
    // SAFETY: three disjoint `[rows, hidden]` planes ordered on this stream.
    unsafe {
        if live.is_null() { add.launch(a, b, out, rows * hidden, stream) }
        else { add.launch_live(a, b, out, rows, hidden, live, stream) }
    }
}

/// Copy the peer's landed BF16 rows in `recv` into `ws`'s `plane`: live rows only
/// in bucketed decode (`copy_rows_live_async`), and SM-ordered on decode-sized payloads.
#[allow(clippy::too_many_arguments)]
fn adopt_plane(library: &NativeLibrary, ws: &Workspace<'_>, hidden: usize, rows: usize, live: *const u32,
    stream: *mut c_void, recv: Buffer, plane: &'static str) -> Result<()> {
    let dst = ws.rows(plane, 0, rows, hidden, 2)?;
    let src = crate::shared::prefix::view(recv, 0, dst.bytes)?;
    // SAFETY: the rows landed before this stream's matching wait; the receive slot and the
    // plane are disjoint owners of this rank's device, ordered on its stream, and a non-null
    // live step header lives on this device for every replay of its capture.
    unsafe {
        crate::shared::memory::device::copy_device_rows_ordered(
            library, dst, src, hidden * 2, rows, live, stream,
        )
    }
}

/// Rank-0 local FFN reduction: `(delta + peer.ffn) -> x`, then `(x + shared_output) -> delta`,
/// updating only live rows when `live` is non-null.
#[allow(clippy::too_many_arguments)]
fn reduce_local_ffn(cfg: &Ling3Config, ranks: usize, ws: &Workspace<'_>, peer: PeerView,
    add: &cuteafd_ffi::Bf16Add<'_>, rows: usize, live: *const u32, stream: *mut c_void) -> Result<()> {
    ensure!(peer.rank == 0, "Ling ReduceLocalFfn runs on rank 0");
    let h = cfg.hidden;
    let routed_peer = crate::shared::prefix::view(peer.ffn, 0, rows * h * 2)?;
    let delta = ws.rows("delta", 0, rows, h, 2)?;
    let scratch = ws.rows("x", 0, rows, h, 2)?;
    let stage = ws.stage(rows, &ffn_stage(cfg, ranks))?;
    let shared = crate::shared::prefix::view(stage[SHARED], 0, rows * h * 2)?;
    add_bf16(add, delta, routed_peer, scratch, rows, h, live, stream)?;
    add_bf16(add, scratch, shared, delta, rows, h, live, stream)
}

/// Rank-1 FFN residual from peer's landed delta: `(update + peer.ffn) -> hidden`,
/// updating only live rows when `live` is non-null.
#[allow(clippy::too_many_arguments)]
fn residual_ffn_peer(cfg: &Ling3Config, ws: &Workspace<'_>, peer: PeerView,
    add: &cuteafd_ffi::Bf16Add<'_>, rows: usize, live: *const u32, stream: *mut c_void) -> Result<()> {
    let h = cfg.hidden;
    let delta = crate::shared::prefix::view(peer.ffn, 0, rows * h * 2)?;
    let update = ws.rows("update", 0, rows, h, 2)?;
    let hidden = ws.rows("hidden", 0, rows, h, 2)?;
    add_bf16(add, update, delta, hidden, rows, h, live, stream)
}

impl<'a> Layer<'_, 'a> {
    fn plane(&self, name: &'static str, width: usize, element: usize) -> Result<Buffer> {
        self.ws.rows(name, 0, self.rows, width, element)
    }

    fn hidden(&self, name: &'static str) -> Result<Buffer> { self.plane(name, self.cfg.hidden, 2) }

    fn scratch(&self) -> Result<Buffer> { self.ws.plane("scratch") }

    fn rows_of(&self, buffer: Buffer, width: usize, element: usize) -> Result<Buffer> {
        crate::shared::prefix::view(buffer, 0, self.rows * width * element)
    }

    fn row_count(&self) -> Result<[Scalar; 1]> { Ok([Scalar::I32(i32::try_from(self.rows)?)]) }

    /// A row program (`rows` scalar), with the trailing `live_rows_ptr` in a bucketed section.
    fn launch(&self, program: &Program<'a>, pointers: &[*mut c_void]) -> Result<()> {
        ensure!(self.live.is_null() != self.k.live, "Ling live launch and bound programs differ");
        let rows = self.row_count()?;
        // SAFETY (callers): every operand is a live owner of this rank's device that outlives
        // the stream's queued work and any replay; the manifest fixes the operand shapes.
        unsafe {
            if self.live.is_null() { program.launch(pointers, &rows, self.stream)?; }
            else {
                let mut pointers = pointers.to_vec();
                pointers.push(self.live.cast_mut().cast());
                program.launch(&pointers, &rows, self.stream)?;
            }
        }
        Ok(())
    }

    /// `out [rows, n] = x [rows, k] @ w^T` through the native FP8 projection of `set`.
    fn project_with(&self, set: &Fp8Projections<'a>, x: Buffer, w: Fp8, out: Buffer, k: usize, n: usize) -> Result<()> {
        // SAFETY: the arena weights and the step workspace outlive the stream's queued work;
        // input and output are disjoint planes of this rank's device.
        unsafe { set.launch_live(x.ptr, w.values.ptr, w.scales.ptr, out, self.scratch()?, self.rows, k, n, self.live,
            self.stream)? };
        Ok(())
    }

    fn project(&self, x: Buffer, w: Fp8, out: Buffer, k: usize, n: usize) -> Result<()> {
        let (x, out) = (self.rows_of(x, k, 2)?, self.rows_of(out, n, 2)?);
        self.project_with(&self.k.projections, x, w, out, k, n)
    }

    /// A split output projection: BF16 into `out` on one GPU, this rank's F32 partial on a pair.
    fn project_output(&self, x: Buffer, w: Fp8, out: Buffer, k: usize) -> Result<()> {
        let h = self.cfg.hidden;
        match &self.k.partials {
            None => self.project(x, w, out, k, h),
            Some(partials) => self.project_with(partials, self.rows_of(x, k, 2)?, w, self.plane("partial", h, 4)?, k, h),
        }
    }

    /// A BF16 projection program (`[x, w, out]`).
    fn bf16_projection(&self, program: &Program<'a>, x: Buffer, w: Buffer, out: Buffer) -> Result<()> {
        self.launch(program, &[x.ptr, w.ptr, out.ptr])
    }

    /// A BF16 projection `program` (`[x, w, out]`) at the step's rows: the NextN `eh_proj`.
    pub fn bf16(&self, program: &Program<'a>, x: Buffer, w: Buffer, out: Buffer) -> Result<()> {
        self.bf16_projection(program, x, w, out)
    }

    fn add(&self, a: Buffer, b: Buffer, out: Buffer) -> Result<()> {
        add_bf16(&self.k.add, a, b, out, self.rows, self.cfg.hidden, self.live, self.stream)
    }

    /// The dense FFN or shared expert of `layer` at this rank's `width` neurons into `out`
    /// (this rank's F32 partial on a pair).
    fn ffn(&self, layer: usize, w: FfnWeights, width: usize, out: Buffer) -> Result<()> {
        let width = width / self.k.ranks;
        let s = self.ws.stage(self.rows, &ffn_stage(self.cfg, self.k.ranks))?;
        let h = self.cfg.hidden;
        let x = self.hidden("x")?;
        self.project(x, w.gate, s[0], h, width)?;
        self.project(x, w.up, s[1], h, width)?;
        let activation = self.k.activation_of.get(layer).and_then(|&index| self.k.activations.get(index))
            .context("Ling FFN activation program")?;
        let [gate, up, act] = [s[0], s[1], s[2]].map(|b| self.rows_of(b, width, 2));
        // gate/up/act are disjoint stage sub-planes of `rows x width` BF16.
        self.launch(activation, &[gate?.ptr, up?.ptr, act?.ptr])?;
        self.project_output(s[2], w.down, out, width)
    }

    /// The routed selection of this step's rows: `ids [rows, topk]` U32 and F32 weights.
    pub fn routes(&self) -> Result<(Buffer, Buffer)> {
        let s = self.ws.stage(self.rows, &ffn_stage(self.cfg, self.k.ranks))?;
        Ok((self.rows_of(s[IDS], self.cfg.topk, 4)?, self.rows_of(s[WEIGHTS], self.cfg.topk, 4)?))
    }

    /// The shared expert's output rows (BF16 `[rows, hidden]`).
    pub fn shared_output(&self) -> Result<Buffer> {
        let s = self.ws.stage(self.rows, &ffn_stage(self.cfg, self.k.ranks))?;
        self.rows_of(s[SHARED], self.cfg.hidden, 2)
    }

    pub fn input(&self) -> Result<Buffer> { self.hidden("x") }
    pub fn delta(&self) -> Result<Buffer> { self.hidden("delta") }

    fn peer(&self) -> Result<PeerView> { self.peer.context("Ling pair launch without its peer view") }

    /// `out = bf16(f32(rank 0 partial) + f32(rank 1 partial))`: this rank's `partial` plane and
    /// the peer's in `recv`, added in rank order into `sum`, rounded once.
    fn reduce(&self, recv: Buffer, out: Buffer) -> Result<()> {
        let peer = self.peer()?;
        let (add, narrow) = self.k.reduce.as_ref().context("Ling reduce on one coordinator rank")?;
        let h = self.cfg.hidden;
        let count = self.rows * h;
        let (own, sum) = (self.plane("partial", h, 4)?, self.plane("sum", h, 4)?);
        let theirs = crate::shared::prefix::view(recv, 0, count * 4)?;
        let (a, b) = if peer.rank == 0 { (own, theirs) } else { (theirs, own) };
        // SAFETY: the peer's partial landed before this stream's matching wait; `partial`,
        // the receive slot, `sum` and `out` are disjoint owners of this rank's device.
        unsafe {
            if self.live.is_null() {
                add.launch(a, b, sum, count, self.stream)?;
                narrow.launch(sum.ptr.cast_const(), out.ptr, count, self.stream)
            } else {
                add.launch_live(a, b, sum, self.rows, h, self.live, self.stream)?;
                narrow.launch_live(sum.ptr.cast_const(), out.ptr, self.rows, h, self.live, self.stream)
            }
        }
    }

    /// Copy the peer's landed BF16 rows in `recv` into this rank's `plane`: live rows only
    /// in bucketed decode (`copy_rows_live_async`), and SM-ordered on decode-sized payloads.
    fn adopt(&self, recv: Buffer, plane: &'static str) -> Result<()> {
        adopt_plane(self.library, self.ws, self.cfg.hidden, self.rows, self.live, self.stream, recv, plane)
    }
}

/// Slice only row-indexed operands. State and convolution remain full banks indexed
/// by physical slot, and the upload has rebased each member's first-row table.
fn kda_member(core: projected_kda::Batch, rows: std::ops::Range<usize>, d: usize, heads: usize)
    -> Result<projected_kda::Batch> {
    ensure!(!rows.is_empty() && rows.end <= core.rows && !core.speculative,
        "Ling KDA member outside prefill rows");
    let slice = |b, stride| crate::shared::prefix::view(b, rows.start * stride, rows.len() * stride);
    Ok(projected_kda::Batch {
        rows: rows.len(), sequences: 1,
        q: slice(core.q, d * 2)?, k: slice(core.k, d * 2)?, v: slice(core.v, d * 2)?,
        decay: slice(core.decay, d * 2)?, gate: slice(core.gate, d * 2)?, beta: slice(core.beta, heads * 2)?,
        slots: slice(core.slots, 4)?, first: slice(core.first, 4)?, output: slice(core.output, d * 2)?,
        ..core
    })
}

/// The device launches of [`Local`] (the routed experts' owners are host joins).
impl Layer<'_, '_> {
    pub fn run(&self, layer: usize, local: Local) -> Result<()> {
        match local {
            Local::AdoptHidden => self.adopt(self.peer()?.ffn, "hidden"),
            Local::NormIn => self.norm(Norm::Input(layer)),
            Local::Kda => self.kda(layer, &[]),
            Local::Mla => self.mla(layer, None),
            Local::ReduceDelta(slot) => {
                let peer = self.peer()?;
                self.reduce(match slot { super::plan::Slot::Attention => peer.attention, super::plan::Slot::Ffn => peer.ffn },
                    self.delta()?)
            }
            Local::AdoptUpdate => self.adopt(self.peer()?.attention, "update"),
            Local::ResidualAttn => self.residual(false),
            Local::NormPost => self.norm(Norm::Post(layer)),
            Local::Dense => self.dense(layer),
            Local::Shared => self.shared(layer),
            Local::ReduceShared => self.reduce(self.peer()?.ffn, self.shared_output()?),
            Local::ReduceLocalFfn => reduce_local_ffn(self.cfg, self.k.ranks, self.ws, self.peer()?, &self.k.add,
                self.rows, self.live, self.stream),
            Local::Router => self.router(layer),
            Local::ResidualFfn => self.residual(true),
            Local::ResidualFfnPeer => residual_ffn_peer(self.cfg, self.ws, self.peer()?, &self.k.add,
                self.rows, self.live, self.stream),
            Local::NormFinal => self.norm(Norm::Final),
        }
    }

    pub fn norm(&self, norm: Norm) -> Result<()> {
        let (input, weight) = match norm {
            Norm::Input(layer) => (self.hidden("hidden")?, self.w.input_norm(layer)?),
            Norm::Post(layer) => (self.hidden("update")?, self.w.post_norm(layer)?),
            Norm::Final => (self.hidden("hidden")?, self.w.final_norm()?),
        };
        self.norm_with(input, weight, self.hidden("x")?)
    }

    /// The hidden RMSNorm of `input` rows with `weight` into `out` (disjoint `[rows, hidden]` planes).
    pub fn norm_with(&self, input: Buffer, weight: Buffer, out: Buffer) -> Result<()> {
        // The ignored operands take the weight pointer.
        self.launch(&self.k.norm, &[input.ptr, weight.ptr, weight.ptr, weight.ptr, weight.ptr, weight.ptr, out.ptr])
    }

    /// The KDA mixer over this rank's heads: `delta`, or this rank's F32 `partial` on a pair.
    pub fn kda(&self, layer: usize, segments: &[crate::shared::prefill_pipeline::UnitSegment]) -> Result<()> {
        let KdaWeights { members, o, beta, conv, a_log, dt_bias, norm } = self.w.kda(self.cfg, layer)?;
        let batch = self.kda.context("Ling KDA step lacks its state tables")?;
        let ranks = self.k.ranks;
        let (h, d, heads) = (self.cfg.hidden, self.cfg.kda_width() / ranks, self.cfg.heads / ranks);
        let s = self.ws.stage(self.rows, &kda_stage(self.cfg, ranks))?;
        let x = self.hidden("x")?;
        for (member, out) in members.into_iter().zip(&s[..5]) {
            self.project(x, member, *out, h, d)?;
        }
        self.bf16_projection(&self.k.beta, x, beta, s[6])?;
        let view = |b: Buffer, width: usize| self.rows_of(b, width, 2);
        let core = projected_kda::Batch { rows: self.rows, sequences: batch.sequences, state_slots: batch.state_slots,
            speculative: batch.speculative, q: view(s[0], d)?, k: view(s[1], d)?, v: view(s[2], d)?,
            decay: view(s[3], d)?, gate: view(s[4], d)?, beta: view(s[6], heads)?, conv_state: batch.conv,
            state: batch.state, slots: self.plane("kda.slots", 1, 4)?, first: self.plane("kda.first", 1, 4)?,
            output: view(s[5], d)?, replay: batch.replay, scratch: batch.scratch };
        let weights = projected_kda::Weights { convolution: conv, a_log, dt_bias, norm };
        // SAFETY: the step's slot/first tables address admitted, disjoint state slots of this
        // rank's bank (a masked row addresses none); every operand outlives the queued work.
        unsafe {
            if !segments.is_empty() {
                ensure!(self.live.is_null() && self.k.kda.layout.chunked_all_rows
                    && segments.len() == core.sequences, "Ling packed KDA needs one segment per prefill sequence");
                // The active unit checked the complete partition before upload. Serialize on
                // this rank stream so each member can reuse the full scratch and replay planes.
                for segment in segments {
                    let member = kda_member(core, segment.rows.clone(), d, heads)?;
                    self.k.kda.launch(weights, member, self.stream)?;
                }
            } else if self.live.is_null() { self.k.kda.launch(weights, core, self.stream)?; }
            else { self.k.kda.launch_live(weights, core, self.live, self.stream)?; }
        }
        self.project_output(s[5], o, self.hidden("delta")?, d)
    }

    /// The MLA layer's record writes alone: `qkv_a`, then the rank norm/RoPE pack into the
    /// cache. A NextN catch-up row needs only its record, never the layer's output.
    pub fn mla_records(&self, layer: usize) -> Result<()> {
        let MlaWeights { qkv_a, q_norm, kv_norm, .. } = self.w.mla(self.cfg, layer)?;
        let batch = self.mla.context("Ling MLA step lacks its page tables")?;
        let k = self.k.mla.as_ref().context("Ling MLA layer on a rank that owns none")?;
        let rows = self.rows;
        let s = self.ws.stage(rows, &mla_stage(self.cfg))?;
        let widths = mla_stage(self.cfg);
        let v = |i: usize| crate::shared::prefix::view(s[i], 0, rows * widths[i]);
        let (positions, inv_freq) = (self.plane("positions", 3, 8)?, self.ws.plane("inv_freq")?);
        let qkv = QkvAFp8Batch { rows, x: self.hidden("x")?, w_qkv_a: qkv_a.values, s_qkv_a: qkv_a.scales, qkv_a: v(0)?,
            scratch: crate::shared::prefix::view(self.scratch()?, 0, k.qkv_a.scratch_bytes()?)? };
        let pack = RankNormPackBatch { rows, cache_pages: batch.cache_pages, qkv_a: v(0)?, q_norm, kv_norm,
            slots: self.plane("mla.slots", 1, 8)?, positions, inv_freq, q_resid: v(1)?, kv_cache: batch.cache,
            rope_mscale: batch.rope_mscale };
        ensure!(self.live.is_null(), "Ling MLA records run at exact rows");
        // SAFETY: weights, the page backing and workspace planes are live owners of this rank's
        // device and outlive the stream; outputs are disjoint planes and the rows' own records.
        unsafe {
            k.qkv_a.launch(qkv, self.stream)?;
            k.pack.launch(pack, self.stream)?;
        }
        Ok(())
    }

    pub(super) fn mla(&self, layer: usize, prefill: Option<super::bms::PrefillLaunch<'_, '_>>) -> Result<()> {
        let MlaWeights { qkv_a, q_norm, kv_norm, q_b, uk, uv, gate, dense } = self.w.mla(self.cfg, layer)?;
        let batch = self.mla.context("Ling MLA step lacks its page tables")?;
        let k = self.k.mla.as_ref().context("Ling MLA layer on a rank that owns none")?;
        ensure!(batch.bms.is_some_and(|b| b.launch_stride > 0) == prefill.is_some(),
            "Ling BMS prefill writer and seal plan must run together");
        if let Some(launch) = &prefill {
            ensure!(self.live.is_null() && launch.plan.rows == self.rows, "Ling BMS prefill needs exact launch rows");
        }
        let cfg = self.cfg;
        let rows = self.rows;
        let s = self.ws.stage(rows, &mla_stage(cfg))?;
        let widths = mla_stage(cfg);
        let v = |i: usize| crate::shared::prefix::view(s[i], 0, rows * widths[i]);
        let x = self.hidden("x")?;
        let scratch = self.scratch()?;
        let (positions, inv_freq) = (self.plane("positions", 3, 8)?, self.ws.plane("inv_freq")?);
        let (live, stream) = (self.live, self.stream);
        let qkv = QkvAFp8Batch { rows, x, w_qkv_a: qkv_a.values, s_qkv_a: qkv_a.scales, qkv_a: v(0)?,
            scratch: crate::shared::prefix::view(scratch, 0, k.qkv_a.scratch_bytes()?)? };
        let pack = RankNormPackBatch { rows, cache_pages: batch.cache_pages, qkv_a: v(0)?, q_norm, kv_norm,
            slots: self.plane("mla.slots", 1, 8)?, positions, inv_freq, q_resid: v(1)?, kv_cache: batch.cache,
            rope_mscale: batch.rope_mscale };
        // SAFETY (every launch below): weights, page backing and workspace planes are live
        // owners of this rank's device and outlive the stream; outputs are disjoint planes.
        unsafe {
            if live.is_null() {
                k.qkv_a.launch(qkv, stream)?;
                match batch.bms {
                    Some(binding) => k.pack.launch_bms(binding.writer(pack)?, stream)?,
                    None => k.pack.launch(pack, stream)?,
                }
            } else {
                k.qkv_a.launch_live(qkv, live, stream)?;
                match batch.bms {
                    Some(binding) => k.pack.launch_bms_live(binding.writer(pack)?, live, stream)?,
                    None => k.pack.launch_live(pack, live, stream)?,
                }
            }
        }
        self.project(s[1], q_b, s[2], cfg.q_lora_rank, MLA_HEADS * cfg.q_head_dim())?;
        let absorb = QAbsorbFp8Batch { rows, q_raw: v(2)?, w_uk: uk.values, s_uk: uk.scales, positions, inv_freq,
            query: v(3)?, rope_mscale: batch.rope_mscale };
        let attention = DenseMlaBatch { rows, batch: batch.batch, cache_pages: batch.cache_pages,
            page_table_width: batch.page_table_width,
            // Every split of the program: the reduction depends on the program, never the batch.
            active_splits: k.attention.layout.num_splits, query: v(3)?, kv_cache: batch.cache,
            page_table: crate::shared::prefix::view(self.ws.plane("page_table")?, 0,
                batch.batch * batch.page_table_width * 4)?,
            cache_seqlens: crate::shared::prefix::view(self.ws.plane("seqlens")?, 0, batch.batch * 4)?,
            cu_seqlens_q: crate::shared::prefix::view(self.ws.plane("cu_seqlens")?, 0, (batch.batch + 1) * 4)?,
            attn: v(4)?, lse: v(5)?, scratch };
        unsafe {
            if live.is_null() {
                k.absorb.launch(absorb, stream)?;
                // The fused pack wrote both open records and BF16 rows. Seal
                // interior pages now, but preserve the final open page for attention.
                if let Some(launch) = prefill {
                    launch.plan.attention(|list| launch.launch(list, batch, self.library, stream),
                        || Ok(k.attention.launch(attention, stream)?))?;
                } else {
                    k.attention.launch(attention, stream)?;
                }
            } else {
                k.absorb.launch_live(absorb, live, stream)?;
                k.attention.launch_live(attention, live, stream)?;
            }
        }
        match (&k.gate, gate) {
            (Some(program), GateWeights::Bf16(weight)) => self.bf16_projection(program, x, weight, s[6])?,
            (None, GateWeights::Fp8(weight)) => self.project(x, weight, s[6], cfg.hidden, MLA_HEADS)?,
            _ => anyhow::bail!("Ling layer {layer} g_proj is stored in another dtype than its bound program reads"),
        }
        let gate_uv = GateUvFp8Batch { rows, attn: v(4)?, w_uv: uv.values, s_uv: uv.scales, g_logits: v(6)?, out: v(7)? };
        unsafe {
            if live.is_null() { k.gate_uv.launch(gate_uv, stream)?; }
            else { k.gate_uv.launch_live(gate_uv, live, stream)?; }
        }
        self.project(s[7], dense, self.hidden("delta")?, MLA_HEADS * cfg.v_head_dim, cfg.hidden)
    }

    pub fn residual(&self, after_ffn: bool) -> Result<()> {
        let (from, to) = if after_ffn { ("update", "hidden") } else { ("hidden", "update") };
        self.add(self.hidden(from)?, self.hidden("delta")?, self.hidden(to)?)
    }

    /// The dense FFN: `delta`, or this rank's F32 `partial` on a pair.
    pub fn dense(&self, layer: usize) -> Result<()> {
        ensure!(layer < self.cfg.first_dense, "Ling layer {layer} is MoE");
        self.ffn(layer, self.w.ffn(self.cfg, layer)?, self.cfg.dense_intermediate, self.hidden("delta")?)
    }

    /// The shared expert: the stage's shared plane, or this rank's F32 `partial` on a pair.
    pub fn shared(&self, layer: usize) -> Result<()> {
        ensure!(self.cfg.is_moe(layer) || layer == self.cfg.mtp_layer(), "Ling layer {layer} has no shared expert");
        let out = self.shared_output()?;
        self.ffn(layer, self.w.ffn(self.cfg, layer)?, self.cfg.shared_intermediate, out)
    }

    pub fn router(&self, layer: usize) -> Result<()> {
        let RouterWeights { weight, bias } = self.w.router(layer)?;
        let cfg = self.cfg;
        let s = self.ws.stage(self.rows, &ffn_stage(cfg, self.k.ranks))?;
        let logits = self.rows_of(s[4], cfg.experts, 4)?;
        self.bf16_projection(&self.k.router, self.hidden("x")?, weight, logits)?;
        let (ids, weights) = self.routes()?;
        // SAFETY: F32 logits (rewritten in place), the F32 bias and the U32/F32 route planes are
        // disjoint, 4-byte aligned owners of this device, live until the stream drains. The
        // live form masks rows past the live count before reading their logits.
        unsafe { self.library.router_select_grouped_live(logits.ptr, bias.ptr, ids.ptr, weights.ptr, self.rows,
            cfg.experts, cfg.topk, cfg.n_group, cfg.topk_group, cfg.routed_scaling as f32, true, self.live, self.stream)? };
        Ok(())
    }
}

/// Ling's prefill KDA core must attest the chunked recurrence at every row count (#1023). An
/// exact row cap alone does not prove the route: the FFI keeps the 64-row token-sequential
/// switch for other KDA callers, so Ling refuses a core without the flag where it binds it.
fn require_chunked_kda(name: &str, geometry: &serde_json::Value) -> Result<()> {
    ensure!(geometry.get("chunked_all_rows").and_then(serde_json::Value::as_bool) == Some(true),
        "{name} does not attest chunked_all_rows: true: its short prefill units would take the token-sequential \
         KDA route (re-export it with the chunked recurrence at every row count)");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_kda_slices_projected_rows_and_retains_slot_banks() -> Result<()> {
        for ranks in [1, 2] {
            let (heads, d) = (64 / ranks, 8192 / ranks);
            let plane = |index: usize| Buffer { ptr: (index * 0x200000) as *mut _, bytes: 0x200000,
                device_id: 0, flags: 0 };
            let core = projected_kda::Batch { rows: 64, sequences: 2, state_slots: 6, speculative: false,
                q: plane(1), k: plane(2), v: plane(3), decay: plane(4), gate: plane(5), beta: plane(6),
                slots: plane(7), first: plane(8), output: plane(9), state: plane(10), conv_state: plane(11),
                replay: plane(12), scratch: plane(13) };
            let m = kda_member(core, 63..64, d, heads)?;
            assert_eq!((m.rows, m.sequences, m.state_slots), (1, 1, 6));
            for (i, b) in [m.q, m.k, m.v, m.decay, m.gate, m.beta, m.slots, m.first, m.output].into_iter().enumerate() {
                let stride = match i { 5 => heads * 2, 6 | 7 => 4, _ => d * 2 };
                assert_eq!((b.ptr as usize, b.bytes), (plane(i + 1).ptr as usize + 63 * stride, stride));
            }
            for (i, b) in [m.state, m.conv_state, m.replay, m.scratch].into_iter().enumerate() {
                assert_eq!((b.ptr, b.bytes), (plane(i + 10).ptr, plane(i + 10).bytes));
            }
            assert!(kda_member(core, 64..65, d, heads).is_err());
        }
        Ok(())
    }

    /// #1023 review #3643: the prefill KDA core binds only with `chunked_all_rows: true`; an exact
    /// row cap with the flag missing or false is refused by name.
    #[test]
    fn prefill_kda_core_requires_the_chunked_route_flag() {
        use serde_json::json;
        let name = "ling3_kda_core_m4096";
        require_chunked_kda(name, &json!({"exact_row_cap": 4096, "chunked_all_rows": true})).unwrap();
        for geometry in [json!({"exact_row_cap": 4096}), json!({"exact_row_cap": 4096, "chunked_all_rows": false}),
            json!({"exact_row_cap": 4096, "chunked_all_rows": "true"})] {
            let error = require_chunked_kda(name, &geometry).unwrap_err().to_string();
            assert!(error.contains(name) && error.contains("chunked_all_rows"), "{error}");
        }
    }

    #[test]
    fn stage_widths_match_the_kernel_operands() {
        let cfg = super::super::options::tests::config();
        assert_eq!(kda_stage(&cfg, 1), [16384, 16384, 16384, 16384, 16384, 16384, 128]);
        assert_eq!(mla_stage(&cfg), [4352, 3072, 64 * 192 * 2, 64 * 576 * 2, 64 * 512 * 2, 256, 128, 64 * 128 * 2]);
        assert_eq!(ffn_stage(&cfg, 1), [20480, 20480, 20480, 8192, 2048, 32, 32]);
        assert_eq!(ffn_width(&cfg, 2), 5120);
        assert_eq!(kda_stage(&cfg, 2), [8192, 8192, 8192, 8192, 8192, 8192, 64]);
    }

    /// One GPU projects every output in BF16; a pair keeps the split outputs (KDA `o_proj`,
    /// dense and shared `down_proj`) as F32 partials and the whole-owned MLA output in BF16.
    #[test]
    fn a_pair_binds_split_outputs_as_f32_partials() {
        let cfg = super::super::options::tests::config();
        let (whole, outputs) = projection_shapes(&cfg, 1, true);
        assert!(outputs.iter().all(|shape| whole.contains(shape)));
        assert!(whole.contains(&(4096, 8192)) && whole.contains(&(8192, 4096)) && whole.contains(&(1536, 12288)));
        let (whole, outputs) = projection_shapes(&cfg, 2, true);
        assert_eq!(outputs, [(4096, 4096), (640, 4096), (5120, 4096)]);
        assert_eq!(whole, [(4096, 4096), (4096, 640), (4096, 5120), (1536, 12288), (8192, 4096)]);
        // A rank that owns no MLA layer binds no MLA projection.
        assert!(!projection_shapes(&cfg, 2, false).0.contains(&(1536, 12288)));
    }

    fn bf16_to_f32(bits: u16) -> f32 { f32::from_bits(u32::from(bits) << 16) }

    fn f32_to_bf16_rn(value: f32) -> u16 {
        let bits = value.to_bits();
        if (bits & 0x7fff_ffff) > 0x7f80_0000 { return ((bits >> 16) | 0x0040) as u16; }
        let lsb = (bits >> 16) & 1;
        (bits.wrapping_add(0x7fff + lsb) >> 16) as u16
    }

    fn bf16_add_rn(a: u16, b: u16) -> u16 { f32_to_bf16_rn(bf16_to_f32(a) + bf16_to_f32(b)) }

    fn encode_bf16(values: &[u16]) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(values.len() * 2);
        for &v in values { bytes.extend_from_slice(&v.to_le_bytes()); }
        bytes
    }

    fn decode_bf16(bytes: &[u8]) -> Vec<u16> {
        bytes.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect()
    }

    /// Deterministic non-zero BF16 pattern with distinct per-row and per-column values
    /// (including non-zero values in padded tail rows so accidental full-bucket writes corrupt sentinels).
    fn row_pattern(rows: usize, hidden: usize, salt: u32) -> Vec<u16> {
        (0..rows).flat_map(|row| (0..hidden).map(move |col| {
            let signed = ((row as u32 * 31 + col as u32 * 7 + salt) % 29) as i32 - 14;
            let value = if signed == 0 { 0.5f32 } else { signed as f32 * 0.25 };
            f32_to_bf16_rn(value)
        })).collect()
    }

    fn sentinel_pattern(rows: usize, hidden: usize, base: u16) -> Vec<u16> {
        (0..rows).flat_map(|row| (0..hidden).map(move |col| {
            base ^ ((row as u16) << 8) ^ (col as u16 & 0x00ff)
        })).collect()
    }

    fn assert_live_and_sentinel(actual: &[u16], expected_live: &[u16], sentinel: &[u16], live: usize, hidden: usize,
        label: &str) {
        let split = live * hidden;
        assert_eq!(&actual[..split], &expected_live[..split], "{label}: live rows 0..{live} mismatch");
        assert_eq!(&actual[split..], &sentinel[split..], "{label}: padded tail rows {live}.. corrupted");
    }

    /// TP2 peer adoption (`AdoptHidden` / `AdoptUpdate`) and peer FFN reductions must never copy
    /// or overwrite padded bucket tails: verify both production dispatch wiring and real live-row
    /// execution with sentinel-filled padded tails on CPU across varying live counts on one rung.
    #[test]
    fn tp2_adoption_and_local_ffn_reduction_honor_live_rows_contract() -> Result<()> {
        use crate::shared::memory::{device::{Allocation, Device, Stream}, Tag};
        use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, DecodeStepHeader};
        use cuteafd_loader_ling3::families::ling3::{cache::{KdaLayout, KdaState}, workspace::{Phase, RankStep}};
        use std::cell::RefCell;

        // 1. Verify `Layer::run` routes every TP2 adoption and FFN reduction op through the shared helpers.
        let source = include_str!("layers.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        let run = source.split("pub fn run(&self,").nth(1).unwrap().split("\n    pub fn norm(").next().unwrap();
        assert!(run.contains("Local::AdoptHidden => self.adopt(self.peer()?.ffn, \"hidden\")"));
        assert!(run.contains("Local::AdoptUpdate => self.adopt(self.peer()?.attention, \"update\")"));
        assert!(run.contains("Local::ReduceLocalFfn => reduce_local_ffn("));
        assert!(run.contains("Local::ResidualFfnPeer => residual_ffn_peer("));

        // 2. Execute the exact production helpers (`adopt_plane`, `reduce_local_ffn`, `residual_ffn_peer`)
        //    on a real Ling TP2 decode `Workspace` + CPU fixture (`cuteafd_peer_copy_rows_live_async` +
        //    instrumented live BF16 add) across non-monotonic live counts on one fixed bucket rung.
        thread_local! {
            static LIVE_ADD_CALLS: RefCell<Vec<(u32, u32, usize)>> = const { RefCell::new(Vec::new()) };
            static EXACT_ADD_CALLS: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
        }
        unsafe extern "C" fn spy_bf16_add_live(a: *const u16, b: *const u16, out: *mut u16, rows: u32, hidden: u32,
            live_rows_ptr: *const u32, _stream: *mut c_void) -> i32 {
            LIVE_ADD_CALLS.with(|calls| calls.borrow_mut().push((rows, hidden, live_rows_ptr as usize)));
            if live_rows_ptr.is_null() { return 1; }
            let live = unsafe { *live_rows_ptr }.min(rows) as usize;
            let count = live * hidden as usize;
            for i in 0..count {
                unsafe { *out.add(i) = bf16_add_rn(*a.add(i), *b.add(i)); }
            }
            0
        }
        unsafe extern "C" fn spy_bf16_add_exact(a: *const u16, b: *const u16, out: *mut u16, count: usize,
            _stream: *mut c_void) -> i32 {
            EXACT_ADD_CALLS.with(|calls| calls.borrow_mut().push(count));
            for i in 0..count {
                unsafe { *out.add(i) = bf16_add_rn(*a.add(i), *b.add(i)); }
            }
            0
        }

        const RUNG: usize = 8;
        let cfg = super::super::options::tests::config();
        let h = cfg.hidden;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 64 << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let step = RankStep { cfg: &cfg, kda: KdaLayout::new(&cfg, 2, KdaState::F32)?, ranks: 2, mla: true,
            context: 262_144, drafter: false };
        let ws = Workspace::allocate(device, 0, "decode", &step, Phase::Decode, 64)?;
        // SAFETY: test-owned workspace and stream on the CPU fixture.
        unsafe { ws.reserve_uploads(&library, stream.raw)? };
        let peer_attn = Allocation::new(device, RUNG * h * 2, Tag::workspace("test/ling-peer-attn"))?;
        let peer_ffn = Allocation::new(device, RUNG * h * 2, Tag::workspace("test/ling-peer-ffn"))?;
        let peer0 = PeerView { rank: 0, attention: peer_attn.buffer, ffn: peer_ffn.buffer };
        let peer1 = PeerView { rank: 1, attention: peer_attn.buffer, ffn: peer_ffn.buffer };
        let mut add = library.bf16_add()?;
        add.with_live_for_test(spy_bf16_add_live);
        add.with_launch_for_test(spy_bf16_add_exact);

        let header_ptr = ws.plane("step_header")?.ptr.cast_const().cast::<u32>();
        let stage = ws.stage(RUNG, &ffn_stage(&cfg, 2))?;
        let shared_buf = crate::shared::prefix::view(stage[SHARED], 0, RUNG * h * 2)?;

        // Rank-1 ReduceLocalFfn must fail closed.
        assert!(reduce_local_ffn(&cfg, 2, &ws, peer1, &add, RUNG, header_ptr, stream.raw).is_err());

        for (step_idx, live) in [1usize, 3, 5, 8, 2].into_iter().enumerate() {
            let salt = (step_idx as u32 + 1) * 101;
            let src_ffn = row_pattern(RUNG, h, salt);
            let src_attn = row_pattern(RUNG, h, salt + 17);
            let init_delta = row_pattern(RUNG, h, salt + 37);
            let shared_vals = row_pattern(RUNG, h, salt + 59);
            let init_update = row_pattern(RUNG, h, salt + 83);
            let sent_hidden = sentinel_pattern(RUNG, h, 0xbee1);
            let sent_update = sentinel_pattern(RUNG, h, 0xbee2);
            let sent_x = sentinel_pattern(RUNG, h, 0xbee3);
            let sent_delta = sentinel_pattern(RUNG, h, 0xbee4);

            // Rank-0 step: AdoptHidden, AdoptUpdate, ReduceLocalFfn (delta + peer.ffn -> x; x + shared -> delta).
            let mut delta_input = init_delta.clone();
            delta_input[live * h..].copy_from_slice(&sent_delta[live * h..]);
            library.copy_h2d(peer_ffn.buffer, &encode_bf16(&src_ffn))?;
            library.copy_h2d(peer_attn.buffer, &encode_bf16(&src_attn))?;
            library.copy_h2d(ws.rows("hidden", 0, RUNG, h, 2)?, &encode_bf16(&sent_hidden))?;
            library.copy_h2d(ws.rows("update", 0, RUNG, h, 2)?, &encode_bf16(&sent_update))?;
            library.copy_h2d(ws.rows("x", 0, RUNG, h, 2)?, &encode_bf16(&sent_x))?;
            library.copy_h2d(ws.rows("delta", 0, RUNG, h, 2)?, &encode_bf16(&delta_input))?;
            library.copy_h2d(shared_buf, &encode_bf16(&shared_vals))?;

            let header = DecodeStepHeader::new(live, RUNG, false)?;
            // SAFETY: reserved step_header plane on the test stream.
            unsafe { ws.upload(&library, "step_header", header.as_bytes(), stream.raw)? };

            LIVE_ADD_CALLS.with(|calls| calls.borrow_mut().clear());
            EXACT_ADD_CALLS.with(|calls| calls.borrow_mut().clear());
            adopt_plane(&library, &ws, h, RUNG, header_ptr, stream.raw, peer0.ffn, "hidden")?;
            adopt_plane(&library, &ws, h, RUNG, header_ptr, stream.raw, peer0.attention, "update")?;
            reduce_local_ffn(&cfg, 2, &ws, peer0, &add, RUNG, header_ptr, stream.raw)?;

            let live_calls = LIVE_ADD_CALLS.with(|calls| calls.borrow().clone());
            assert_eq!(live_calls, vec![(RUNG as u32, h as u32, header_ptr as usize); 2],
                "ReduceLocalFfn live={live} must dispatch both BF16 adds with rung and step_header");
            assert!(EXACT_ADD_CALLS.with(|calls| calls.borrow().is_empty()));

            let read_plane = |name: &'static str| -> Result<Vec<u16>> {
                let mut bytes = vec![0u8; RUNG * h * 2];
                library.copy_d2h_quiescent(&mut bytes, ws.rows(name, 0, RUNG, h, 2)?)?;
                Ok(decode_bf16(&bytes))
            };
            let exp_x: Vec<u16> = init_delta.iter().zip(&src_ffn).map(|(&a, &b)| bf16_add_rn(a, b)).collect();
            let exp_delta: Vec<u16> = exp_x.iter().zip(&shared_vals).map(|(&a, &b)| bf16_add_rn(a, b)).collect();
            assert_live_and_sentinel(&read_plane("hidden")?, &src_ffn, &sent_hidden, live, h, "AdoptHidden");
            assert_live_and_sentinel(&read_plane("update")?, &src_attn, &sent_update, live, h, "AdoptUpdate");
            assert_live_and_sentinel(&read_plane("x")?, &exp_x, &sent_x, live, h, "ReduceLocalFfn(x)");
            assert_live_and_sentinel(&read_plane("delta")?, &exp_delta, &sent_delta, live, h, "ReduceLocalFfn(delta)");

            // Rank-1 step: ResidualFfnPeer (update + peer.ffn -> hidden).
            library.copy_h2d(ws.rows("update", 0, RUNG, h, 2)?, &encode_bf16(&init_update))?;
            library.copy_h2d(ws.rows("hidden", 0, RUNG, h, 2)?, &encode_bf16(&sent_hidden))?;
            LIVE_ADD_CALLS.with(|calls| calls.borrow_mut().clear());
            residual_ffn_peer(&cfg, &ws, peer1, &add, RUNG, header_ptr, stream.raw)?;
            assert_eq!(LIVE_ADD_CALLS.with(|calls| calls.borrow().clone()),
                vec![(RUNG as u32, h as u32, header_ptr as usize)],
                "ResidualFfnPeer live={live} must dispatch live BF16 add");
            let exp_hidden: Vec<u16> = init_update.iter().zip(&src_ffn).map(|(&a, &b)| bf16_add_rn(a, b)).collect();
            assert_live_and_sentinel(&read_plane("hidden")?, &exp_hidden, &sent_hidden, live, h, "ResidualFfnPeer");
        }

        // Exact-row mode (null live pointer) updates every row in the rung.
        let src_exact = row_pattern(RUNG, h, 777);
        let upd_exact = row_pattern(RUNG, h, 888);
        library.copy_h2d(peer_ffn.buffer, &encode_bf16(&src_exact))?;
        library.copy_h2d(ws.rows("update", 0, RUNG, h, 2)?, &encode_bf16(&upd_exact))?;
        library.copy_h2d(ws.rows("hidden", 0, RUNG, h, 2)?, &encode_bf16(&sentinel_pattern(RUNG, h, 0xcafe)))?;
        EXACT_ADD_CALLS.with(|calls| calls.borrow_mut().clear());
        residual_ffn_peer(&cfg, &ws, peer1, &add, RUNG, std::ptr::null(), stream.raw)?;
        assert_eq!(EXACT_ADD_CALLS.with(|calls| calls.borrow().clone()), vec![RUNG * h]);
        let mut bytes = vec![0u8; RUNG * h * 2];
        library.copy_d2h_quiescent(&mut bytes, ws.rows("hidden", 0, RUNG, h, 2)?)?;
        let exp_exact: Vec<u16> = upd_exact.iter().zip(&src_exact).map(|(&a, &b)| bf16_add_rn(a, b)).collect();
        assert_eq!(decode_bf16(&bytes), exp_exact, "exact-row ResidualFfnPeer must update all rung rows");

        fixture.finish_ordered_uploads(&library)
    }

    /// Genuine CUDA-graph bucket-replay regression for TP2 adoption (`AdoptHidden`, `AdoptUpdate`)
    /// and local FFN reductions (`ReduceLocalFfn`, `ResidualFfnPeer`): captures fixed-rung bucket
    /// graphs once against `step_header` (`live_rows_ptr`), replays the SAME captured graphs across
    /// multiple live row counts, and verifies both exact live BF16 outputs and bitwise preservation
    /// of sentinel-filled padded tails.
    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and CUDA (optional CUTEAFD_LING_DEVICE)"]
    fn tp2_bucketed_decode_replay_preserves_live_ffn_and_sentinel_tails_on_gpu() -> Result<()> {
        use crate::shared::memory::{device::{Allocation, Device, Stream}, Tag};
        use cuteafd_ffi::DecodeStepHeader;
        use cuteafd_loader_ling3::families::ling3::{cache::{KdaLayout, KdaState}, workspace::{Phase, RankStep}};

        struct GraphExec<'a> {
            library: &'a NativeLibrary,
            stream: &'a Stream<'a>,
            raw: *mut c_void,
        }
        impl Drop for GraphExec<'_> {
            fn drop(&mut self) {
                let _ = self.stream.drain();
                if !self.raw.is_null() {
                    // SAFETY: stream drained above; handle came from cuda_graph_end_capture_for_test.
                    let _ = unsafe { self.library.cuda_graph_exec_destroy(self.raw) };
                }
            }
        }

        const RUNG: usize = 8;
        let native_lib = std::env::var("CUTEAFD_NATIVE_LIB").context("CUTEAFD_NATIVE_LIB is required")?;
        let device_id: i32 = std::env::var("CUTEAFD_LING_DEVICE").ok().map(|v| v.parse()).transpose()?.unwrap_or(0);
        // SAFETY: operator-selected native library outlives every CUDA owner below.
        let library = unsafe { NativeLibrary::load(&native_lib)? };
        library.cuda_set_device(device_id)?;
        let device = Device { library: &library, id: device_id };
        let stream = Stream::new(device)?;
        let cfg = super::super::options::tests::config();
        let h = cfg.hidden;
        let step = RankStep { cfg: &cfg, kda: KdaLayout::new(&cfg, 2, KdaState::F32)?, ranks: 2, mla: true,
            context: 262_144, drafter: false };
        let ws = Workspace::allocate(device, 0, "decode", &step, Phase::Decode, 64)?;
        // SAFETY: workspace and stream belong to `device_id`.
        unsafe { ws.reserve_uploads(&library, stream.raw)? };
        let peer_attn = Allocation::new(device, RUNG * h * 2, Tag::workspace("test/ling-gpu-peer-attn"))?;
        let peer_ffn = Allocation::new(device, RUNG * h * 2, Tag::workspace("test/ling-gpu-peer-ffn"))?;
        let peer0 = PeerView { rank: 0, attention: peer_attn.buffer, ffn: peer_ffn.buffer };
        let peer1 = PeerView { rank: 1, attention: peer_attn.buffer, ffn: peer_ffn.buffer };
        let add = library.bf16_add()?;
        let header_ptr = ws.plane("step_header")?.ptr.cast_const().cast::<u32>();
        let stage = ws.stage(RUNG, &ffn_stage(&cfg, 2))?;
        let shared_buf = crate::shared::prefix::view(stage[SHARED], 0, RUNG * h * 2)?;

        // Prime step_header before capture so any lazy driver init runs cleanly.
        let init_header = DecodeStepHeader::new(RUNG, RUNG, false)?;
        // SAFETY: reserved upload on idle test stream.
        unsafe { ws.upload(&library, "step_header", init_header.as_bytes(), stream.raw)? };
        stream.drain()?;

        // Capture Graph 1 (rank 0): AdoptHidden + AdoptUpdate + ReduceLocalFfn at fixed bucket RUNG.
        let rank0_graph = {
            // SAFETY: stream is idle and exclusively owned by this test during capture.
            unsafe { library.cuda_graph_begin_capture(stream.raw)? };
            let captured = adopt_plane(&library, &ws, h, RUNG, header_ptr, stream.raw, peer0.ffn, "hidden")
                .and_then(|()| adopt_plane(&library, &ws, h, RUNG, header_ptr, stream.raw, peer0.attention, "update"))
                .and_then(|()| reduce_local_ffn(&cfg, 2, &ws, peer0, &add, RUNG, header_ptr, stream.raw));
            // SAFETY: ends the capture started immediately above.
            let raw = unsafe { library.cuda_graph_end_capture_for_test(stream.raw) };
            captured?;
            GraphExec { library: &library, stream: &stream, raw: raw? }
        };

        // Capture Graph 2 (rank 1): ResidualFfnPeer at the same fixed bucket RUNG.
        let rank1_graph = {
            // SAFETY: stream is idle and exclusively owned by this test during capture.
            unsafe { library.cuda_graph_begin_capture(stream.raw)? };
            let captured = residual_ffn_peer(&cfg, &ws, peer1, &add, RUNG, header_ptr, stream.raw);
            // SAFETY: ends the capture started immediately above.
            let raw = unsafe { library.cuda_graph_end_capture_for_test(stream.raw) };
            captured?;
            GraphExec { library: &library, stream: &stream, raw: raw? }
        };

        let read_plane = |name: &'static str| -> Result<Vec<u16>> {
            let mut bytes = vec![0u8; RUNG * h * 2];
            stream.copy_d2h(&mut bytes, ws.rows(name, 0, RUNG, h, 2)?)?;
            Ok(decode_bf16(&bytes))
        };

        // Replay BOTH captured bucket graphs across varying live row counts, changing only step_header.
        for (step_idx, live) in [1usize, 3, 5, 8, 2].into_iter().enumerate() {
            let salt = (step_idx as u32 + 1) * 131;
            let src_ffn = row_pattern(RUNG, h, salt);
            let src_attn = row_pattern(RUNG, h, salt + 19);
            let init_delta = row_pattern(RUNG, h, salt + 41);
            let shared_vals = row_pattern(RUNG, h, salt + 67);
            let init_update = row_pattern(RUNG, h, salt + 97);
            let sent_hidden = sentinel_pattern(RUNG, h, 0xdead);
            let sent_update = sentinel_pattern(RUNG, h, 0xbeef);
            let sent_x = sentinel_pattern(RUNG, h, 0xcafe);
            let sent_delta = sentinel_pattern(RUNG, h, 0xa55a);

            // Replay Graph 1 (rank 0).
            stream.drain()?;
            let mut delta_input = init_delta.clone();
            delta_input[live * h..].copy_from_slice(&sent_delta[live * h..]);
            library.copy_h2d(peer_ffn.buffer, &encode_bf16(&src_ffn))?;
            library.copy_h2d(peer_attn.buffer, &encode_bf16(&src_attn))?;
            library.copy_h2d(ws.rows("hidden", 0, RUNG, h, 2)?, &encode_bf16(&sent_hidden))?;
            library.copy_h2d(ws.rows("update", 0, RUNG, h, 2)?, &encode_bf16(&sent_update))?;
            library.copy_h2d(ws.rows("x", 0, RUNG, h, 2)?, &encode_bf16(&sent_x))?;
            library.copy_h2d(ws.rows("delta", 0, RUNG, h, 2)?, &encode_bf16(&delta_input))?;
            library.copy_h2d(shared_buf, &encode_bf16(&shared_vals))?;
            let header = DecodeStepHeader::new(live, RUNG, false)?;
            // SAFETY: reserved step_header upload precedes the graph replay on the same stream.
            unsafe {
                ws.upload(&library, "step_header", header.as_bytes(), stream.raw)?;
                library.cuda_graph_launch(rank0_graph.raw, stream.raw)?;
            }
            stream.drain()?;

            let exp_x: Vec<u16> = init_delta.iter().zip(&src_ffn).map(|(&a, &b)| bf16_add_rn(a, b)).collect();
            let exp_delta: Vec<u16> = exp_x.iter().zip(&shared_vals).map(|(&a, &b)| bf16_add_rn(a, b)).collect();
            assert_live_and_sentinel(&read_plane("hidden")?, &src_ffn, &sent_hidden, live, h, "GPU AdoptHidden");
            assert_live_and_sentinel(&read_plane("update")?, &src_attn, &sent_update, live, h, "GPU AdoptUpdate");
            assert_live_and_sentinel(&read_plane("x")?, &exp_x, &sent_x, live, h, "GPU ReduceLocalFfn(x)");
            assert_live_and_sentinel(&read_plane("delta")?, &exp_delta, &sent_delta, live, h, "GPU ReduceLocalFfn(delta)");

            // Replay Graph 2 (rank 1): ResidualFfnPeer on the same step_header live count.
            library.copy_h2d(ws.rows("update", 0, RUNG, h, 2)?, &encode_bf16(&init_update))?;
            library.copy_h2d(ws.rows("hidden", 0, RUNG, h, 2)?, &encode_bf16(&sent_hidden))?;
            // SAFETY: operands are uploaded above and step_header already holds `live`.
            unsafe { library.cuda_graph_launch(rank1_graph.raw, stream.raw)?; }
            stream.drain()?;

            let exp_hidden: Vec<u16> = init_update.iter().zip(&src_ffn).map(|(&a, &b)| bf16_add_rn(a, b)).collect();
            assert_live_and_sentinel(&read_plane("hidden")?, &exp_hidden, &sent_hidden, live, h, "GPU ResidualFfnPeer");
        }

        drop(rank1_graph);
        drop(rank0_graph);
        stream.destroy()?;
        Ok(())
    }
}
