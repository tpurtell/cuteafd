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
use super::{plan::Local, programs::Phase as Names, weights::{Fp8, FfnWeights, KdaWeights, MlaWeights, RankWeights,
    RouterWeights}, workspace::Workspace};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    draft_projection::ProjectionOutput,
    ling3::{DenseMlaBatch, GateUvFp8Batch, LingDenseMla, LingMlaGateUvFp8, LingMlaQAbsorbFp8, LingMlaRankNormPack,
        LingQkvAFp8, QAbsorbFp8Batch, QkvAFp8Batch, RankNormPackBatch},
    native_attention::Fp8Projections,
    programs::{Program, Programs, Scalar},
    projected_kda::{self, ProjectedKda},
    CuteafdDeviceBuffer as Buffer, NativeLibrary,
};
use cuteafd_loader::families::ling3::Ling3Config;
use std::{collections::BTreeMap, ffi::c_void};

/// MLA heads (whole-owned layers) and the fused `qkv_a` row stride.
const MLA_HEADS: usize = 64;
const QKV_A_STRIDE: usize = cuteafd_ffi::ling3::QKV_A_STRIDE;
const NORM: &[&str] = &["x", "weight", "bias", "cos", "sin", "positions", "out"];
const PROJECTION: &[&str] = &["x", "w", "out"];
const LIVE: &str = "live_rows_ptr";

/// Which RMSNorm of a layer (or the final norm).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Norm {
    Input(usize),
    Post(usize),
    Final,
}

/// Where one layer's FFN runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Ffn {
    /// Dense SwiGLU (`0..first_dense`).
    Dense,
    /// Routed experts on this coordinator (RTX-onboarded) plus the shared expert.
    Local,
    /// Routed experts on the Spark ranks plus the shared expert.
    Spark,
}

/// Row byte widths of the KDA stage: q, k, v, f, g, the core output (`[rows, d]`) and beta.
pub(crate) fn kda_stage(cfg: &Ling3Config, ranks: usize) -> Vec<usize> {
    let d = cfg.kda_width() / ranks;
    let mut widths = vec![d * 2; 6];
    widths.push(cfg.heads / ranks * 2);
    widths
}

/// Row byte widths of the MLA stage: qkv_a, q_resid, q, query, attn, lse, gate logits, uv.
pub(crate) fn mla_stage(cfg: &Ling3Config) -> Vec<usize> {
    let h = MLA_HEADS;
    vec![QKV_A_STRIDE * 2, cfg.q_lora_rank * 2, h * cfg.q_head_dim() * 2, h * cuteafd_ffi::ling3::LATENT_DIM * 2,
        h * cfg.kv_lora_rank * 2, h * 4, h * 2, h * cfg.v_head_dim * 2]
}

/// The widest dense/shared FFN width on a rank (the loader's `RankStep::ffn_width`).
pub(crate) fn ffn_width(cfg: &Ling3Config, ranks: usize) -> usize {
    let dense = if cfg.first_dense > 0 { cfg.dense_intermediate } else { 0 };
    cfg.shared_intermediate.max(dense) / ranks
}

/// Row byte widths of the FFN stage: gate, up, act, shared output, router logits, ids, weights.
pub(crate) fn ffn_stage(cfg: &Ling3Config, ranks: usize) -> Vec<usize> {
    let w = ffn_width(cfg, ranks);
    vec![w * 2, w * 2, w * 2, cfg.hidden * 2, cfg.experts * 4, cfg.topk * 4, cfg.topk * 4]
}

/// Indices into [`ffn_stage`].
pub(crate) const SHARED: usize = 3;
pub(crate) const IDS: usize = 5;
pub(crate) const WEIGHTS: usize = 6;

/// The MLA programs of a rank that owns MLA layers.
pub(crate) struct MlaKernels<'a> {
    qkv_a: LingQkvAFp8<'a>,
    pack: LingMlaRankNormPack<'a>,
    absorb: LingMlaQAbsorbFp8<'a>,
    pub attention: LingDenseMla<'a>,
    gate: Program<'a>,
    gate_uv: LingMlaGateUvFp8<'a>,
}

/// Every program one phase of one rank launches, bound once by name.
pub(crate) struct Kernels<'a> {
    pub capacity: usize,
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
pub(crate) fn projection_shapes(cfg: &Ling3Config, ranks: usize, mla: bool) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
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
    pub(crate) fn bind(programs: &'a Programs<'a>, cfg: &Ling3Config, names: &Names, capacity: usize, decode: bool,
        live: bool, ranks: usize, mla: bool) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && (!live || decode), "Ling binds one or two ranks; live twins are decode only");
        let (whole, outputs) = projection_shapes(cfg, ranks, mla);
        let load = |shapes: &[(usize, usize)], output| -> Result<Fp8Projections<'a>> {
            let mut projections = if decode { Fp8Projections::load_decode_base_only(programs, shapes, capacity, output)? }
                else { Fp8Projections::load_base_only(programs, shapes, capacity, output)? };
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
                gate: programs.program(names.mla_gate.name(), &pointers(PROJECTION))?,
                gate_uv: LingMlaGateUvFp8::bind(programs, names.mla_gate_uv.name())?,
            })
        }).transpose()?;
        let library = programs.library();
        Ok(Self {
            capacity,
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
    pub(crate) fn scratch_needs(&self, cfg: &Ling3Config) -> Result<Vec<(String, usize)>> {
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
        }
        if !self.decode {
            needs.push(("chunked KDA core".into(), self.kda.layout.scratch));
        }
        Ok(needs)
    }
}

/// KDA recurrent operands of one layer and the step's sequence tables.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KdaBatch {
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
pub(crate) struct MlaBatch {
    pub cache: Buffer,
    pub cache_pages: usize,
    pub batch: usize,
    pub page_table_width: usize,
    /// Single validated `rope_mscale` scalar shared by both `pack` (K) and `absorb` (Q).
    pub rope_mscale: f32,
}

/// What a rank of a pair reads from its peer in this lane: its two receive slots (`plan::Slot`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct PeerView {
    pub rank: usize,
    pub attention: Buffer,
    pub ffn: Buffer,
}

/// One layer step on one rank: kernels, weights, the workspace and its stream.
pub(crate) struct Layer<'s, 'a> {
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
    pub(crate) fn bf16(&self, program: &Program<'a>, x: Buffer, w: Buffer, out: Buffer) -> Result<()> {
        self.bf16_projection(program, x, w, out)
    }

    fn add(&self, a: Buffer, b: Buffer, out: Buffer) -> Result<()> {
        let h = self.cfg.hidden;
        // SAFETY: three disjoint `[rows, hidden]` planes ordered on this stream.
        unsafe {
            if self.live.is_null() { self.k.add.launch(a, b, out, self.rows * h, self.stream) }
            else { self.k.add.launch_live(a, b, out, self.rows, h, self.live, self.stream) }
        }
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
    pub(crate) fn routes(&self) -> Result<(Buffer, Buffer)> {
        let s = self.ws.stage(self.rows, &ffn_stage(self.cfg, self.k.ranks))?;
        Ok((self.rows_of(s[IDS], self.cfg.topk, 4)?, self.rows_of(s[WEIGHTS], self.cfg.topk, 4)?))
    }

    /// The shared expert's output rows (BF16 `[rows, hidden]`).
    pub(crate) fn shared_output(&self) -> Result<Buffer> {
        let s = self.ws.stage(self.rows, &ffn_stage(self.cfg, self.k.ranks))?;
        self.rows_of(s[SHARED], self.cfg.hidden, 2)
    }

    pub(crate) fn input(&self) -> Result<Buffer> { self.hidden("x") }
    pub(crate) fn delta(&self) -> Result<Buffer> { self.hidden("delta") }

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
        let dst = self.hidden(plane)?;
        let src = crate::shared::prefix::view(recv, 0, dst.bytes)?;
        // SAFETY: the rows landed before this stream's matching wait; the receive slot and the
        // plane are disjoint owners of this rank's device, ordered on its stream, and a non-null
        // live step header lives on this device for every replay of its capture.
        unsafe {
            crate::shared::memory::device::copy_device_rows_ordered(
                self.library, dst, src, self.cfg.hidden * 2, self.rows, self.live, self.stream,
            )
        }
    }
}

/// The device launches of [`Local`] (the routed experts' owners are host joins).
impl Layer<'_, '_> {
    pub(crate) fn run(&self, layer: usize, local: Local) -> Result<()> {
        match local {
            Local::AdoptHidden => self.adopt(self.peer()?.ffn, "hidden"),
            Local::NormIn => self.norm(Norm::Input(layer)),
            Local::Kda => self.kda(layer),
            Local::Mla => self.mla(layer),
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
            Local::ReduceLocalFfn => {
                let peer = self.peer()?;
                ensure!(peer.rank == 0, "Ling ReduceLocalFfn runs on rank 0");
                let routed_peer = crate::shared::prefix::view(peer.ffn, 0, self.rows * self.cfg.hidden * 2)?;
                let scratch = self.hidden("x")?;
                self.add(self.delta()?, routed_peer, scratch)?;
                self.add(scratch, self.shared_output()?, self.delta()?)
            }
            Local::Router => self.router(layer),
            Local::ResidualFfn => self.residual(true),
            Local::ResidualFfnPeer => {
                let delta = crate::shared::prefix::view(self.peer()?.ffn, 0, self.rows * self.cfg.hidden * 2)?;
                self.add(self.hidden("update")?, delta, self.hidden("hidden")?)
            }
            Local::NormFinal => self.norm(Norm::Final),
        }
    }

    pub(crate) fn norm(&self, norm: Norm) -> Result<()> {
        let (input, weight) = match norm {
            Norm::Input(layer) => (self.hidden("hidden")?, self.w.input_norm(layer)?),
            Norm::Post(layer) => (self.hidden("update")?, self.w.post_norm(layer)?),
            Norm::Final => (self.hidden("hidden")?, self.w.final_norm()?),
        };
        self.norm_with(input, weight, self.hidden("x")?)
    }

    /// The hidden RMSNorm of `input` rows with `weight` into `out` (disjoint `[rows, hidden]` planes).
    pub(crate) fn norm_with(&self, input: Buffer, weight: Buffer, out: Buffer) -> Result<()> {
        // The ignored operands take the weight pointer.
        self.launch(&self.k.norm, &[input.ptr, weight.ptr, weight.ptr, weight.ptr, weight.ptr, weight.ptr, out.ptr])
    }

    /// The KDA mixer over this rank's heads: `delta`, or this rank's F32 `partial` on a pair.
    pub(crate) fn kda(&self, layer: usize) -> Result<()> {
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
            if self.live.is_null() { self.k.kda.launch(weights, core, self.stream)?; }
            else { self.k.kda.launch_live(weights, core, self.live, self.stream)?; }
        }
        self.project_output(s[5], o, self.hidden("delta")?, d)
    }

    /// The MLA layer's record writes alone: `qkv_a`, then the rank norm/RoPE pack into the
    /// cache. A NextN catch-up row needs only its record, never the layer's output.
    pub(crate) fn mla_records(&self, layer: usize) -> Result<()> {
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

    pub(crate) fn mla(&self, layer: usize) -> Result<()> {
        let MlaWeights { qkv_a, q_norm, kv_norm, q_b, uk, uv, gate, dense } = self.w.mla(self.cfg, layer)?;
        let batch = self.mla.context("Ling MLA step lacks its page tables")?;
        let k = self.k.mla.as_ref().context("Ling MLA layer on a rank that owns none")?;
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
                k.pack.launch(pack, stream)?;
            } else {
                k.qkv_a.launch_live(qkv, live, stream)?;
                k.pack.launch_live(pack, live, stream)?;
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
                k.attention.launch(attention, stream)?;
            } else {
                k.absorb.launch_live(absorb, live, stream)?;
                k.attention.launch_live(attention, live, stream)?;
            }
        }
        self.bf16_projection(&k.gate, x, gate, s[6])?;
        let gate_uv = GateUvFp8Batch { rows, attn: v(4)?, w_uv: uv.values, s_uv: uv.scales, g_logits: v(6)?, out: v(7)? };
        unsafe {
            if live.is_null() { k.gate_uv.launch(gate_uv, stream)?; }
            else { k.gate_uv.launch_live(gate_uv, live, stream)?; }
        }
        self.project(s[7], dense, self.hidden("delta")?, MLA_HEADS * cfg.v_head_dim, cfg.hidden)
    }

    pub(crate) fn residual(&self, after_ffn: bool) -> Result<()> {
        let (from, to) = if after_ffn { ("update", "hidden") } else { ("hidden", "update") };
        self.add(self.hidden(from)?, self.hidden("delta")?, self.hidden(to)?)
    }

    /// The dense FFN: `delta`, or this rank's F32 `partial` on a pair.
    pub(crate) fn dense(&self, layer: usize) -> Result<()> {
        ensure!(layer < self.cfg.first_dense, "Ling layer {layer} is MoE");
        self.ffn(layer, self.w.ffn(self.cfg, layer)?, self.cfg.dense_intermediate, self.hidden("delta")?)
    }

    /// The shared expert: the stage's shared plane, or this rank's F32 `partial` on a pair.
    pub(crate) fn shared(&self, layer: usize) -> Result<()> {
        ensure!(self.cfg.is_moe(layer) || layer == self.cfg.mtp_layer(), "Ling layer {layer} has no shared expert");
        let out = self.shared_output()?;
        self.ffn(layer, self.w.ffn(self.cfg, layer)?, self.cfg.shared_intermediate, out)
    }

    pub(crate) fn router(&self, layer: usize) -> Result<()> {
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

#[cfg(test)]
mod tests {
    use super::*;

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

    /// TP2 peer adoption (`AdoptHidden` / `AdoptUpdate`) and peer FFN reductions must never copy
    /// padded bucket tails: `adopt` routes through `copy_device_rows_ordered` (live-row copy in
    /// bucketed decode, SM-ordered copy on exact decode), and `ReduceLocalFfn`/`ResidualFfnPeer`
    /// launch through `self.add` (`launch_live` when bucketed).
    #[test]
    fn tp2_adoption_and_local_ffn_reduction_honor_live_rows_contract() {
        let source = include_str!("layers.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        let adopt = source.split("fn adopt(&self,").nth(1).unwrap().split("\n    }\n").next().unwrap();
        assert!(adopt.contains("copy_device_rows_ordered("), "adopt must use ordered live-row copy");
        assert!(!adopt.contains("copy_d2d_async("), "adopt must not perform full-rung D2D copies");
        assert!(adopt.contains("self.cfg.hidden * 2, self.rows, self.live, self.stream"));
        let reduce_local = source.split("Local::ReduceLocalFfn => {").nth(1).unwrap().split("\n            }\n").next().unwrap();
        assert!(reduce_local.contains("self.add(self.delta()?, routed_peer, scratch)?"));
        assert!(reduce_local.contains("self.add(scratch, self.shared_output()?, self.delta()?)"));
        let residual_peer = source.split("Local::ResidualFfnPeer => {").nth(1).unwrap().split("\n            }\n").next().unwrap();
        assert!(residual_peer.contains("self.add(self.hidden(\"update\")?, delta, self.hidden(\"hidden\")?)"));
    }
}
