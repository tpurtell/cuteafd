//! Inkling 2 Mini TP1 looped forward arithmetic matching authoritative precision `f1940f40eb`.
//!
//! Precision contract (`f1940f40eb`):
//! - BF16 compute: embedding & layer state, dense projections (`Q/K/V/R/gate/wo/rel_proj`),
//!   QK & PV GEMMs, controller `down_proj` and its `rank` output.
//! - F32 compute: `attn_res` queries & mixing, cross-pass queries & retrieval, norms/L2/log-scale
//!   internals, controller `forget`/`gain` GEMMs + `tanh` + blend, short-conv internals, router
//!   logits/scores/gamma, combined main+sink softmax, output gate sigmoid & multiply, vocabulary head.
use super::{experts::Dispatcher, owners::UnitBuffers, weights::MiniTargetWeights};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{
    draft_projection::{DraftProjections, ProjectionOutput},
    inkling2::producers::Precision,
    inkling2_mini::{
        producers::{Op, Producer},
        Attention, Batch, Global, Kind, Local, Route,
    },
    programs::Programs,
    CuteafdDeviceBuffer as Buffer,
};
use cuteafd_loader::families::inkling2_mini::{execution::{residual_site, DECODE_TILE_ROWS, PREFILL_TILE_ROWS}, Inkling2MiniConfig, LoopVisit};
use cuteafd_core::GqaRowServingLayout;
use std::collections::BTreeMap;

const HIDDEN: usize = 2304;
const HEADS: usize = 24;
const KV_HEADS: usize = 8;
const HEAD_DIM: usize = 128;
const Q_WIDTH: usize = HEADS * HEAD_DIM; // 3072
const KV_WIDTH: usize = KV_HEADS * HEAD_DIM; // 1024
const REL_WIDTH: usize = HEADS * 16; // 384
const GATE_RANK: usize = 64;

pub(crate) struct MiniKernels<'a> {
    pub projections_bf16: DraftProjections<'a>,
    pub projections_f32: DraftProjections<'a>,
    pub local: Attention<'a>,
    pub global: Attention<'a>,
    local_decode: Attention<'a>,
    local_decode_128: Option<Attention<'a>>,
    global_decode: Attention<'a>,
    global_decode_128: Option<Attention<'a>>,
    kv_format: GqaRowServingLayout,
    swa_format: GqaRowServingLayout,
    bms_writer:Option<cuteafd_ffi::inkling2::bms::Writer<'a>>,
    producers: BTreeMap<String, Producer<'a>>,
    strided: BTreeMap<(usize, bool), cuteafd_ffi::fir_strided::Convolution<'a>>,
    replay: BTreeMap<(usize, bool), cuteafd_ffi::fir_replay::Convolution<'a>>,
    replay_128: Option<BTreeMap<(usize, bool), cuteafd_ffi::fir_replay::Convolution<'a>>>,
    pub add: cuteafd_ffi::F32Add<'a>,
    pub narrow: cuteafd_ffi::F32Bf16Narrow<'a>,
    copy: cuteafd_ffi::DeviceRowCopy<'a>,
    widen_add: cuteafd_ffi::Bf16F32Add<'a>,
    quant: cuteafd_ffi::programs::Program<'a>,
    sms: usize,
    /// The `*_live` twin of `quant`, bound only for bucketed decode ([`MiniKernels::bind_live`]).
    quant_live: Option<cuteafd_ffi::programs::Program<'a>>,
    /// The decode owner's step header while a bucketed graph step records or runs eagerly
    /// ([`MiniKernels::section`]); `None` everywhere else, so every launch is the exact program.
    live: std::cell::Cell<Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>>,
}

/// Deterministic export capacity for runtime decode/verify kernels (`<= 64 -> m64`, `> 64 -> m128`).
pub(crate) fn select_decode_capacity(rows: usize) -> usize {
    cuteafd_loader::families::inkling2_mini::execution::replay_capacity(rows)
}

impl<'a> MiniKernels<'a> {
    pub fn bind(programs: &'a Programs<'a>, kv_format: GqaRowServingLayout) -> Result<Self> {
        Self::bind_rows(programs, kv_format, 64)
    }

    pub fn bind_rows(programs: &'a Programs<'a>, kv_format: GqaRowServingLayout, decode_rows: usize) -> Result<Self> {
        Self::bind_formats(programs, kv_format, cuteafd_loader::families::inkling2::execution::RING_LAYOUT, decode_rows)
    }
    pub fn bind_formats(programs: &'a Programs<'a>, kv_format: GqaRowServingLayout,
        swa_format: GqaRowServingLayout, decode_rows: usize) -> Result<Self> {
        ensure!(kv_format.bms_layout().is_none(),"Mini BMS kernel binding requires solved candidate plan");
        Self::bind_formats_inner(programs,kv_format,swa_format,decode_rows)
    }

    pub(crate) fn bind_bms_candidate(programs:&'a Programs<'a>,rank:&cuteafd_loader::families::inkling2::bms_admission::RankCandidate)->Result<Self> {
        ensure!(rank.mini && rank.parts==1 && rank.shape.decode_rows<=64 && rank.shape.prefill_waves==1,"Mini BMS candidate geometry");
        rank.require_linked_programs(programs)?;
        Self::bind_formats_inner(programs,rank.serving_format()?,rank.swa_format,rank.shape.decode_rows)
    }
    fn bind_formats_inner(programs:&'a Programs<'a>,kv_format:GqaRowServingLayout,
        swa_format:GqaRowServingLayout,decode_rows:usize)->Result<Self> {
        cuteafd_loader::families::inkling2::execution::validate_swa_format(swa_format)?;
        let load_128 = select_decode_capacity(decode_rows) == 128;
        let fir = [(HIDDEN, false), (KV_WIDTH, false), (KV_WIDTH, true)];
        let mut ops = Vec::new();
        for precision in [Precision::Bf16, Precision::F32] {
            for (width, dynamic) in fir {
                ops.push(Op::Convolution { width, dynamic, precision });
            }
            for (relative, key, global) in [
                (false, false, false),
                (false, true, false),
                (true, false, false),
                (false, false, true),
                (true, false, true),
            ] {
                ops.push(Op::Clip {
                    relative,
                    key,
                    global,
                    precision,
                });
            }
            ops.push(Op::Gate { precision });
            for value in [false, true] {
                ops.push(Op::Norm { value, precision });
            }
            ops.push(Op::KvPack { precision, format: swa_format });
            if kv_format != swa_format && kv_format.bms_layout().is_none() {
                ops.push(Op::KvPack { precision, format: kv_format });
            }
        }
        for (queries, max_candidates) in [(1, 5), (3, 5), (4, 2)] {
            for addend in [false, true] {
                ops.push(Op::Residual {
                    queries,
                    max_candidates,
                    addend,
                });
            }
        }
        for (slots, broadcast_dest, broadcast_weight) in [
            (1, false, false),
            (3, true, true),
            (3, false, false),
        ] {
            ops.push(Op::LoopPairNorm { slots, broadcast_dest });
            ops.push(Op::LoopBlendNorm {
                slots,
                broadcast_dest,
                broadcast_weight,
            });
            ops.push(Op::LoopBlendNormFast {
                slots,
                broadcast_dest,
                broadcast_weight,
            });
        }
        ops.extend([
            Op::Router,
            Op::FastRouter,
            Op::FastNorm,
            Op::ResidualNorm { queries: 1 },
            Op::ResidualNorm { queries: 3 },
            Op::ResidualPairNorm,
            Op::AttnCrossPairNorm { broadcast_dest: true },
            Op::AttnCrossPairNorm { broadcast_dest: false },
        ]);
        let global_fp8 = kv_format == GqaRowServingLayout::Fp8;
        for replay in [true, false] {
            if swa_format == GqaRowServingLayout::Bf16 {
                ops.push(Op::AttnPrep { local: true, fp8: false, replay });
            }
            if kv_format.legacy().is_some() {
                ops.push(Op::AttnPrep {
                    local: false,
                    fp8: global_fp8,
                    replay,
                });
            }
            for starts_block in [true, false] {
                ops.push(Op::PostAttnConv { starts_block, replay });
            }
            ops.push(Op::PostMlpConvResidual { replay });
        }
        ops.extend([Op::ControllerDown, Op::ControllerUp]);
        ops.extend([Op::AttnInProjLocal, Op::AttnInProjGlobal]);
        let mut producers = BTreeMap::new();
        for op in ops {
            producers.insert(op.name()?, Producer::load(programs, op)?);
        }

        let bms_writer=kv_format.bms_layout().map(|layout|
            cuteafd_ffi::inkling2::bms::Writer::load(programs,cuteafd_ffi::inkling2::bms::WriterPlan::new(
                true,1,layout,Precision::Bf16)?)).transpose()?;
        let quant = programs.program(
            "inkling2_mini_expert_input_quant",
            &["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"],
        )?;
        let spec = quant.spec();
        ensure!(
            spec.capacity_rows == 4096
                && spec.scalar_kinds == b"ii"
                && spec.scratch.is_empty()
                && spec.geometry["hidden"] == HIDDEN
                && spec.geometry["row_bytes"] == 2376
                && spec.geometry["amax_floor"] == 0.0,
            "Inkling 2 Mini MXFP8 wire quantizer ABI/geometry differs"
        );

        let strided = fir
            .into_iter()
            .map(|g| Ok((g, cuteafd_ffi::fir_strided::Convolution::load(programs, g.0, g.1)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        let replay = fir
            .into_iter()
            .map(|g| Ok((g, cuteafd_ffi::fir_replay::Convolution::load_rows(programs, g.0, g.1, 64)?)))
            .collect::<Result<BTreeMap<_, _>>>()?;
        let replay_128 = if load_128 {
            Some(
                fir.into_iter()
                    .map(|g| Ok((g, cuteafd_ffi::fir_replay::Convolution::load_rows(programs, g.0, g.1, 128)?)))
                    .collect::<Result<BTreeMap<_, _>>>()?,
            )
        } else {
            None
        };

        let projections_bf16 = DraftProjections::load_with_output(
            programs,
            &[
                (Q_WIDTH, HIDDEN),
                (64, 1024),
            ],
            4096,
            ProjectionOutput::Bf16,
        )?;
        let projections_f32 = DraftProjections::load_with_output(
            programs,
            &[(HIDDEN, 128)], // router mlp.gate -> F32 logits
            4096,
            ProjectionOutput::F32,
        )?;

        Ok(Self {
            projections_bf16,
            projections_f32,
            local: Attention::load(programs, Kind::Local, Route::Prefill, swa_format)?,
            global: Attention::load(programs, Kind::Global, Route::Prefill, kv_format)?,
            local_decode: Attention::load_rows(programs, Kind::Local, Route::Decode, swa_format, 64)?,
            local_decode_128: if load_128 {
                Some(Attention::load_rows(programs, Kind::Local, Route::Decode, swa_format, 128)?)
            } else {
                None
            },
            global_decode: Attention::load_rows(programs, Kind::Global, Route::Decode, kv_format, 64)?,
            global_decode_128: if load_128 {
                Some(Attention::load_rows(programs, Kind::Global, Route::Decode, kv_format, 128)?)
            } else {
                None
            },
            kv_format,
            swa_format,
            bms_writer,
            producers,
            strided,
            replay,
            replay_128,
            add: programs.library().f32_add()?,
            narrow: programs.library().f32_bf16_narrow()?,
            copy: programs.library().device_row_copy()?,
            widen_add: programs.library().bf16_f32_add()?,
            quant,
            sms: programs.library().sm_count()? as usize,
            quant_live: None,
            live: std::cell::Cell::new(None),
        })
    }

    fn decode_attention(&self, local: bool, rows: usize) -> Result<&Attention<'a>> {
        if select_decode_capacity(rows) == 128 {
            let attn = if local {
                self.local_decode_128.as_ref()
            } else {
                self.global_decode_128.as_ref()
            };
            attn.context("Mini 128-row decode attention not bound")
        } else {
            Ok(if local { &self.local_decode } else { &self.global_decode })
        }
    }

    fn decode_replay(
        &self,
        width: usize,
        global: bool,
        rows: usize,
    ) -> Result<&cuteafd_ffi::fir_replay::Convolution<'a>> {
        let map = if select_decode_capacity(rows) == 128 {
            self.replay_128.as_ref().context("Mini 128-row replay conv not bound")?
        } else {
            &self.replay
        };
        map.get(&(width, global)).context("Mini replay conv not bound")
    }

    fn producer(&self, op: Op) -> Result<&Producer<'a>> {
        self.producers
            .get(&op.name()?)
            .with_context(|| format!("Inkling 2 Mini producer not bound: {op:?}"))
    }

    /// One producer launch: the exact program, or its `*_live` twin inside a bucketed step.
    ///
    /// # Safety
    /// As [`Producer::launch`].
    unsafe fn produce(&self, op: Op, buffers: &[Buffer], rows: usize, residual: Option<(usize, usize)>,
        stream: *mut std::ffi::c_void) -> Result<()> {
        let producer = self.producer(op)?;
        // SAFETY: forwarded caller contract; the step header outlives every replay.
        unsafe { match self.live_ptr() {
            None => producer.launch(buffers, rows, residual, stream),
            Some(live) => producer.launch_live(buffers, rows, residual, live, stream),
        } }
    }

    pub fn widen_zero(&self, owner: &impl UnitBuffers<'a>, src: Buffer, dst: Buffer, rows: usize, width: usize) -> Result<()> {
        let stream = owner.stream();
        let count = rows * width;
        // SAFETY: disjoint retained planes; +0 sum preserves exact BF16 values in F32.
        unsafe {
            if let Some(live) = self.live_ptr() {
                ensure!(owner.decode_attention(), "Inkling 2 Mini bucketed widen outside the decode owner");
                self.widen_add.launch_live(owner.buffer("decode_zero_bf16")?, src, dst, rows, width, live, stream.raw)
            } else if owner.decode_attention() {
                self.widen_add
                    .launch(owner.buffer("decode_zero_bf16")?, src, dst, count, stream.raw)
            } else {
                stream.device.library.cuda_zero_bytes_async(dst, count * 4, stream.raw)?;
                stream
                    .device
                    .library
                    .cuda_accumulate_bf16_to_f32_async(src, dst, count, stream.raw)
            }
        }
    }

    /// Rounds an F32 plane to exact BF16 and widens back to F32 (matches `.to(bf16).float()`).
    pub fn round_bf16_f32(
        &self,
        owner: &impl UnitBuffers<'a>,
        src_f32: Buffer,
        scratch_bf16: Buffer,
        dst_f32: Buffer,
        rows: usize,
        width: usize,
    ) -> Result<()> {
        self.narrow_rows(owner, src_f32, scratch_bf16, rows, width)?;
        self.widen_zero(owner, scratch_bf16, dst_f32, rows, width)
    }

    /// F32 -> BF16 narrow of `rows` x `width` (the live twin inside a bucketed step).
    fn narrow_rows(&self, owner: &impl UnitBuffers<'a>, src: Buffer, dst: Buffer, rows: usize, width: usize) -> Result<()> {
        let stream = owner.stream().raw;
        // SAFETY: the unit retains disjoint typed source and destination planes on its stream.
        unsafe { match self.live_ptr() {
            None => self.narrow.launch(src.ptr, dst.ptr, rows * width, stream),
            Some(live) => self.narrow.launch_live(src.ptr, dst.ptr, rows, width, live, stream),
        } }
    }

    /// F32 `a + b` over `rows` x `width` (the live twin inside a bucketed step).
    fn add_rows(&self, owner: &impl UnitBuffers<'a>, a: Buffer, b: Buffer, output: Buffer, rows: usize, width: usize) -> Result<()> {
        let stream = owner.stream().raw;
        // SAFETY: the unit retains the three F32 planes on its stream; output is disjoint.
        unsafe { match self.live_ptr() {
            None => self.add.launch(a, b, output, rows * width, stream),
            Some(live) => self.add.launch_live(a, b, output, rows, width, live, stream),
        } }
    }

    fn copy_residual(&self, owner: &impl UnitBuffers<'a>, dst: Buffer, src: Buffer, rows: usize, row_bytes: usize) -> Result<()> {
        let stream = owner.stream();
        let bytes = rows * row_bytes;
        // SAFETY: disjoint retained F32 arena planes.
        unsafe {
            if let Some(live) = self.live_ptr() {
                ensure!(owner.decode_attention(), "Inkling 2 Mini bucketed residual copy outside the decode owner");
                self.copy.launch_rows_live(dst, src, row_bytes, rows, row_bytes, row_bytes, live, stream.raw)
            } else if owner.decode_attention() {
                self.copy.launch_rows(dst, src, bytes, 1, bytes, bytes, stream.raw)
            } else {
                stream.device.library.copy_d2d_async(dst, src, bytes, stream.raw)
            }
        }
    }

    pub fn norm(
        &self,
        owner: &impl UnitBuffers<'a>,
        input: Buffer,
        weight: Buffer,
        output: Buffer,
        value: bool,
        precision: Precision,
        rows: usize,
    ) -> Result<()> {
        let op = if !value && precision == Precision::Bf16 {
            Op::FastNorm
        } else {
            Op::Norm { value, precision }
        };
        // SAFETY: disjoint typed planes on retained stream.
        unsafe { self.produce(op, &[input, weight, output], rows, None, owner.stream().raw) }
    }

    pub fn residual_norm(
        &self,
        owner: &impl UnitBuffers<'a>,
        arena: Buffer,
        query: Buffer,
        weight: Buffer,
        output: Buffer,
        rows: usize,
        queries: usize,
        candidates: usize,
    ) -> Result<()> {
        // SAFETY: arena has pitch owner.layout().rows, out has live-row pitch rows.
        unsafe {
            self.produce(
                Op::ResidualNorm { queries },
                &[arena, query, weight, output],
                rows,
                Some((owner.layout().rows, candidates)),
                owner.stream().raw,
            )
        }
    }

    pub fn convolution(
        &self,
        owner: &impl UnitBuffers<'a>,
        input: Buffer,
        weight: Buffer,
        dynamic: Buffer,
        output: Buffer,
        history: &str,
        width: usize,
        global: bool,
        rows: usize,
    ) -> Result<()> {
        if let Some((slot_stride, lag_stride, slots)) = owner.convolution_strides() {
            if let Some((replay, replay_stride)) = owner.convolution_replay(history)? {
                let program = self.decode_replay(width, global, rows)?;
                let buffers = [input, weight, dynamic, owner.buffer(history)?, owner.buffer("first")?,
                    owner.buffer("conv_slots")?, output, replay];
                // SAFETY: retained verify replay owner covers packed rows; capacity selects m64 <= 64, m128 > 64.
                return unsafe { match self.live_ptr() {
                    None => program.launch(buffers, rows, slots, slot_stride, lag_stride, replay_stride, owner.stream().raw),
                    Some(live) => program.launch_live(buffers, rows, slots, slot_stride, lag_stride, replay_stride, live,
                        owner.stream().raw),
                } };
            }
            let program = self.strided.get(&(width, global)).context("Mini strided conv not bound")?;
            let buffers = [input, weight, dynamic, owner.buffer(history)?, owner.buffer("first")?,
                owner.buffer("conv_slots")?, output];
            // SAFETY: strided views of the contiguous 48-slot FIR backing.
            return unsafe { match self.live_ptr() {
                None => program.launch(buffers, rows, slots, slot_stride, lag_stride, owner.stream().raw),
                Some(live) => program.launch_live(buffers, rows, slots, slot_stride, lag_stride, live, owner.stream().raw),
            } };
        }
        ensure!(self.live.get().is_none(), "Inkling 2 Mini standalone convolution has no bucketed route");
        // SAFETY: cold standalone conv history.
        unsafe {
            self.producer(Op::Convolution {
                width,
                dynamic: global,
                precision: Precision::F32,
            })?
            .launch(
                &[
                    input,
                    weight,
                    dynamic,
                    owner.buffer(history)?,
                    owner.buffer("first")?,
                    owner.buffer("conv_slots")?,
                    output,
                ],
                rows,
                None,
                owner.stream().raw,
            )
        }
    }

    pub fn residual(
        &self,
        owner: &impl UnitBuffers<'a>,
        arena: Buffer,
        query: Buffer,
        addend: Buffer,
        output: Buffer,
        rows: usize,
        queries: usize,
        max_candidates: usize,
        candidates: usize,
        add: bool,
    ) -> Result<()> {
        ensure!(self.live.get().is_none(), "Inkling 2 Mini stock residual mix has no bucketed route");
        // SAFETY: arena has pitch owner.layout().rows, out has live-row pitch rows.
        unsafe {
            self.producer(Op::Residual {
                queries,
                max_candidates,
                addend: add,
            })?
            .launch(
                &[arena, addend, query, output],
                rows,
                Some((owner.layout().rows, candidates)),
                owner.stream().raw,
            )
        }
    }

    pub fn project_bf16(
        &self,
        owner: &impl UnitBuffers<'a>,
        input: Buffer,
        weight: Buffer,
        output: Buffer,
        rows: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        ensure!(
            input.bytes >= rows * k * 2 && weight.bytes >= n * k * 2 && output.bytes >= rows * n * 2,
            "Mini BF16 projection exceeds admitted views ({rows}x{k}->{n})"
        );
        // SAFETY: checked BF16 input/weight/output extents on retained stream.
        unsafe { match self.live_ptr() {
            None => self.projections_bf16.launch_checked(input.ptr, weight.ptr, output, rows, k, n, owner.stream().raw)?,
            Some(live) => self.projections_bf16.launch_live(input.ptr, weight.ptr, output, rows, k, n, live,
                owner.stream().raw)?,
        } }
        Ok(())
    }

    /// The exact ordered-K16 BF16 program at `rows`, even inside a bucketed step: only the
    /// relative-bias projection ([`begin_visit`]) uses it. See its documented exception.
    fn project_bf16_exact(
        &self,
        owner: &impl UnitBuffers<'a>,
        input: Buffer,
        weight: Buffer,
        output: Buffer,
        rows: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        ensure!(
            input.bytes >= rows * k * 2 && weight.bytes >= n * k * 2 && output.bytes >= rows * n * 2,
            "Mini BF16 projection exceeds admitted views ({rows}x{k}->{n})"
        );
        // SAFETY: as `project_bf16`.
        unsafe {
            self.projections_bf16
                .launch_checked(input.ptr, weight.ptr, output, rows, k, n, owner.stream().raw)?;
        }
        Ok(())
    }

    pub fn project_f32(
        &self,
        owner: &impl UnitBuffers<'a>,
        input: Buffer,
        weight: Buffer,
        output: Buffer,
        rows: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        ensure!(
            input.bytes >= rows * k * 2 && weight.bytes >= n * k * 2 && output.bytes >= rows * n * 4,
            "Mini F32 projection exceeds admitted views ({rows}x{k}->{n})"
        );
        // SAFETY: checked BF16 input/weight and F32 output extents on retained stream.
        unsafe { match self.live_ptr() {
            None => self.projections_f32.launch_checked(input.ptr, weight.ptr, output, rows, k, n, owner.stream().raw)?,
            Some(live) => self.projections_f32.launch_live(input.ptr, weight.ptr, output, rows, k, n, live,
                owner.stream().raw)?,
        } }
        Ok(())
    }

    /// The step header's `live_rows` word inside a bucketed step.
    pub(crate) fn live_ptr(&self) -> Option<*const u32> {
        self.live.get().map(cuteafd_ffi::DecodeStepHeaderDeviceRef::live_rows_ptr)
    }

    /// Run `body` (one monolithic step's recording or eager issue) with every launch on its
    /// `*_live` twin bound by `header`; `None` keeps the exact programs. Restores the
    /// previous state even when `body` fails.
    pub(crate) fn section<R>(&self, header: Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>, body: impl FnOnce() -> R) -> R {
        struct Restore<'c>(&'c std::cell::Cell<Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>>,
            Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>);
        impl Drop for Restore<'_> {
            fn drop(&mut self) { self.0.set(self.1); }
        }
        let _restore = Restore(&self.live, self.live.replace(header));
        body()
    }

    /// Bind every family `*_live` twin a bucketed step launches for the bound formats
    /// ([`super::live::section_ops`]): producers, the integer-KV FIR, both decode attentions,
    /// the expert-input quantizer and the BF16 projections' twins (never the relative-bias
    /// projection's). Fails closed naming every missing or malformed twin.
    pub(crate) fn bind_live(&mut self, programs: &'a Programs<'a>) -> Result<()> {
        let mut issues = Vec::new();
        for op in super::live::section_ops(self.kv_format, self.swa_format) {
            let name = op.name()?;
            match self.producers.get_mut(&name) {
                Some(producer) => if let Err(error) = producer.bind_live(programs) { issues.push(format!("{error:#}")); },
                None => issues.push(format!("{name} is not bound")),
            }
        }
        for (width, global) in super::live::section_convolutions(self.kv_format, self.swa_format) {
            for result in [self.strided.get_mut(&(width, global)).map(|p| p.bind_live(programs)),
                self.replay.get_mut(&(width, global)).map(|p| p.bind_live(programs))] {
                match result {
                    Some(Ok(())) => (),
                    Some(Err(error)) => issues.push(format!("{error:#}")),
                    None => issues.push(format!("Mini h{width} convolution is not bound")),
                }
            }
        }
        for attention in [&mut self.local_decode, &mut self.global_decode] {
            if let Err(error) = attention.bind_live(programs) { issues.push(format!("{error:#}")); }
        }
        let quant = cuteafd_ffi::live_program_name(&self.quant.spec().name);
        match programs.spec_optional(&quant) {
            Ok(Some(spec)) => match cuteafd_ffi::validate_live_twin(self.quant.spec(), spec, &[]).and_then(|()|
                programs.program(&quant, &["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr", cuteafd_ffi::LIVE_ROWS_POINTER])) {
                Ok(program) => self.quant_live = Some(program),
                Err(error) => issues.push(format!("{quant}: {error:#}")),
            },
            Ok(None) => issues.push(quant),
            Err(error) => issues.push(format!("{quant}: {error:#}")),
        }
        let relative = cuteafd_ffi::live_program_name(&ProjectionOutput::Bf16.program_name(64, 1024));
        issues.extend(self.projections_bf16.bind_live(programs).into_iter().filter(|issue| !issue.starts_with(&relative)));
        issues.extend(self.projections_f32.bind_live(programs));
        ensure!(issues.is_empty(), "Inkling 2 Mini bucketed decode lacks zero-waste programs: {}", issues.join(", "));
        Ok(())
    }

    /// Row-count route edges a bucket may never straddle: the BF16 projections' and the
    /// controller up's row tiles, the fused attention-input projections' small-row kernel
    /// limit, and the fixed controller-down and attention-input stock tile limits
    /// ([`super::live::static_edges`]). The relative-bias projection runs its exact program
    /// at `rows * heads` and is exempt (ordered-K16 keeps every row's bits on every tile).
    pub(crate) fn route_edges(&self, programs: &Programs<'a>, max_rows: usize)
        -> Result<Vec<crate::shared::decode_graph::ProjectionThreshold>> {
        use crate::shared::decode_graph::ProjectionThreshold;
        let mut edges = super::live::static_edges();
        for (k, n, output) in super::live::SECTION_PROJECTIONS {
            let spec = programs.spec(&output.program_name(k, n))?;
            edges.extend(super::live::tile_edges(spec, max_rows).into_iter()
                .map(|skinny_rows| ProjectionThreshold { name: "Inkling 2 Mini BF16 projection tile", skinny_rows }));
        }
        let up = programs.spec(&Op::ControllerUp.name()?)?;
        edges.extend(super::live::tile_edges(up, max_rows).into_iter()
            .map(|skinny_rows| ProjectionThreshold { name: "Inkling 2 Mini controller up tile", skinny_rows }));
        for op in [Op::AttnInProjLocal, Op::AttnInProjGlobal] {
            let spec = programs.spec(&op.name()?)?;
            let small = spec.geometry["small_row_max"].as_u64().and_then(|rows| usize::try_from(rows).ok())
                .context("Inkling 2 Mini attention-input projection lacks small_row_max")?;
            edges.push(ProjectionThreshold { name: "Inkling 2 Mini attention-input small-row kernel", skinny_rows: small });
        }
        Ok(edges)
    }
}

fn slice(buffer: Buffer, offset: usize, bytes: usize) -> Result<Buffer> {
    ensure!(
        offset.checked_add(bytes).is_some_and(|end| end <= buffer.bytes),
        "Inkling 2 Mini view exceeds owner"
    );
    Ok(Buffer {
        ptr: buffer.ptr.cast::<u8>().wrapping_add(offset).cast(),
        bytes,
        ..buffer
    })
}

/// Executes attention + post-attention residual + MLP input preparation for one loop visit.
pub(crate) fn begin_visit<'a>(
    k: &MiniKernels<'a>,
    owner: &impl UnitBuffers<'a>,
    target: &MiniTargetWeights<'_>,
    cfg: &Inkling2MiniConfig,
    visit: LoopVisit,
    rows: usize,
) -> Result<()> {
    let layer = visit.layer;
    let local = visit.local;
    let site = residual_site(cfg, layer)?;
    let prefix = format!("model.llm.layers.{layer}");
    let w = |name: &str| -> Result<Buffer> { Ok(target.operand(&format!("{prefix}.{name}"))?.buffer) };
    let b = |name: &str| owner.buffer(name);

    // 1 & 2. Attention input AttnRes + cross-pass controller (pass > 0) or fused AttnRes+Norm (pass == 0).
    let (xq, xk, xv) = if visit.pass > 0 {
        ensure!(visit.in_core && layer > 0, "cross-pass controllers only run inside looped core");
        let query = target.operand(&format!("model.llm.attn_res.attn_queries.{}", layer - 1))?.buffer;
        let dest = b(if local { "mixed" } else { "global_mixes" })?;
        let paired = b("ctrl_paired")?;
        let rank = b("ctrl_rank")?;
        let fg = b("ctrl_fg")?;
        let out = b("ctrl_out")?;
        // SAFETY: fused AttnRes(dest) + CrossPass(4 queries) + LoopPairNorm(slots=3) in one launch.
        unsafe {
            k.produce(Op::AttnCrossPairNorm { broadcast_dest: local },
                &[
                    b("residual_arena")?,
                    query,
                    b("prev_pass_arena")?,
                    w("cross_pass_queries")?,
                    dest,
                    b("cross_pass_msg")?,
                    paired,
                ],
                rows,
                Some((owner.layout().rows, site.attention_candidates)),
                owner.stream().raw,
            )?;
        }
        for (slot, stream_name) in [(0usize, "attn"), (1, "k"), (2, "v")] {
            let p_slot = slice(paired, slot * rows * 2 * HIDDEN * 2, rows * 2 * HIDDEN * 2)?;
            let r_slot = slice(rank, slot * rows * GATE_RANK * 2, rows * GATE_RANK * 2)?;
            let fg_slot = slice(fg, slot * rows * 2 * HIDDEN * 4, rows * 2 * HIDDEN * 4)?;
            // SAFETY: each slot's dense views and the reusable split-K owner survive the stream.
            unsafe {
                k.produce(Op::ControllerDown,
                    &[p_slot, w(&format!("controllers.{stream_name}.down_weight"))?, r_slot, b("ctrl_down_partial")?],
                    rows, None, owner.stream().raw)?;
                k.produce(Op::ControllerUp,
                    &[r_slot, w(&format!("controllers.{stream_name}.forget_gain_weight"))?, fg_slot],
                    rows, None, owner.stream().raw)?;
            }
        }
        let msg3 = slice(b("cross_pass_msg")?, 0, 3 * rows * HIDDEN * 4)?;
        let norm_w = w(if local { "attn_norm.weight" } else { "qkv_input_norm.weight" })?;
        // SAFETY: fast 768-thread weight-preloaded F32 tanh blend + weighted RMSNorm -> BF16 [3, rows, 2304].
        unsafe {
            k.produce(Op::LoopBlendNormFast {
                slots: 3,
                broadcast_dest: local,
                broadcast_weight: local,
            }, &[dest, msg3, fg, norm_w, out], rows, None, owner.stream().raw)?;
        }
        (
            slice(out, 0, rows * HIDDEN * 2)?,
            slice(out, rows * HIDDEN * 2, rows * HIDDEN * 2)?,
            slice(out, 2 * rows * HIDDEN * 2, rows * HIDDEN * 2)?,
        )
    } else if layer == 0 {
        k.norm(owner, b("partial")?, w("attn_norm.weight")?, b("projection_input")?, false, Precision::Bf16, rows)?;
        let x = b("projection_input")?;
        (x, x, x)
    } else if local {
        let query = target.operand(&format!("model.llm.attn_res.attn_queries.{}", layer - 1))?.buffer;
        k.residual_norm(
            owner,
            b("residual_arena")?,
            query,
            w("attn_norm.weight")?,
            b("projection_input")?,
            rows,
            1,
            site.attention_candidates,
        )?;
        let x = b("projection_input")?;
        (x, x, x)
    } else {
        let query = target.operand(&format!("model.llm.attn_res.attn_queries.{}", layer - 1))?.buffer;
        let out = b("ctrl_out")?;
        k.residual_norm(
            owner,
            b("residual_arena")?,
            query,
            w("qkv_input_norm.weight")?,
            out,
            rows,
            3,
            site.attention_candidates,
        )?;
        (
            slice(out, 0, rows * HIDDEN * 2)?,
            slice(out, rows * HIDDEN * 2, rows * HIDDEN * 2)?,
            slice(out, 2 * rows * HIDDEN * 2, rows * HIDDEN * 2)?,
        )
    };

    // 3..7. Fused Q/R/Gate/Sinks/K/V projections + fused decode/verify AttnPrep (or parallel prefill path).
    ensure!(owner.layout().kv_format == k.kv_format && owner.layout().swa_format == k.swa_format,
        "Inkling Mini unit/cache record layout differs from bound kernels");
    if let Some((_, cache, _, _)) = owner.packed() {
        ensure!(cache.layout.kv_format == k.kv_format && cache.layout.swa_format == k.swa_format,
            "Inkling Mini persistent cache record layout differs from bound kernels");
    }
    let fp8 = !local && k.kv_format == GqaRowServingLayout::Fp8;
    // 3. Fused attention-input projections: Q / R / Gate / K / V (BF16) and Sinks [+ k/v dynamic] (F32).
    if local {
        // SAFETY: disjoint retained input, weight, and output planes on ordered stream.
        unsafe {
            k.produce(Op::AttnInProjLocal,
                &[
                    xq, xk, xv,
                    w("attn.wq_du.weight")?, w("attn.wr_du.weight")?, w("attn.gate_attn.weight")?,
                    w("attn.attn_sink_proj.weight")?, w("attn.wk_dv.weight")?, w("attn.wv_dv.weight")?,
                    b("q")?, b("r")?, b("gate")?, b("sinks")?, b("k_bf16")?, b("v_bf16")?,
                ],
                rows, None, owner.stream().raw,
            )?;
        }
    } else {
        // SAFETY: disjoint retained input, weight, and output planes on ordered stream.
        unsafe {
            k.produce(Op::AttnInProjGlobal,
                &[
                    xq, xk, xv,
                    w("attn.wq_du.weight")?, w("attn.wr_du.weight")?, w("attn.gate_attn.weight")?,
                    w("attn.attn_sink_proj.weight")?, w("attn.wk_dv.weight")?, w("attn.wv_dv.weight")?,
                    w("attn.k_sconv.weight_proj")?, w("attn.v_sconv.weight_proj")?,
                    b("q")?, b("r")?, b("gate")?, b("sinks")?, b("k_bf16")?, b("v_bf16")?,
                    b("k_dynamic")?, b("v_dynamic")?,
                ],
                rows, None, owner.stream().raw,
            )?;
        }
    }


    if rows <= 64 && owner.decode_attention() && owner.convolution_strides().is_some()
        && (if local { k.swa_format == GqaRowServingLayout::Bf16 } else { k.kv_format.legacy().is_some() }) {
        let (slot_stride, lag_stride, _slots) = owner.convolution_strides().unwrap();
        let k_rep = owner.convolution_replay("k_conv_history")?;
        let v_rep = owner.convolution_replay("v_conv_history")?;
        let (replay, k_replay_buf, v_replay_buf, replay_stride) = match (k_rep, v_rep) {
            (Some((kr, ks)), Some((vr, vs))) => {
                ensure!(ks == vs, "Mini K/V replay strides differ");
                (true, kr, vr, ks)
            }
            (None, None) => (false, b("k_f32")?, b("v_f32")?, 0),
            _ => anyhow::bail!("Mini K/V replay availability disagrees"),
        };
        let w_suffix = if local { "weight" } else { "static_w" };
        let prep = k.producer(Op::AttnPrep { local, fp8, replay })?;
        // SAFETY: fused Q/R clip + R zero-pad + K/V conv/commit/clip/norm/pack in one launch.
        unsafe {
            let buffers = [
                    b("q")?,
                    w("attn.q_l2_clip.scale")?,
                    b("r")?,
                    w("attn.rel_l2_clip.scale")?,
                    b("positions")?,
                    b("q_clipped")?,
                    b("relative_input")?,
                    b("k_bf16")?,
                    w(&format!("attn.k_sconv.{w_suffix}"))?,
                    b("k_dynamic")?,
                    b("k_conv_history")?,
                    b("v_bf16")?,
                    w(&format!("attn.v_sconv.{w_suffix}"))?,
                    b("v_dynamic")?,
                    b("v_conv_history")?,
                    b("first")?,
                    b("conv_slots")?,
                    b("cache_slots")?,
                    if local { b("kv_step")? } else { b("global_cache")? },
                    k_replay_buf,
                    v_replay_buf,
                ];
            match k.live_ptr() {
                None => prep.launch_attn_prep(&buffers, rows, slot_stride, lag_stride, replay_stride, owner.stream().raw)?,
                Some(live) => prep.launch_attn_prep_live(&buffers, rows, slot_stride, lag_stride, replay_stride, live,
                    owner.stream().raw)?,
            }
        }
        // Relative-bias exception (#650, not zero-waste): inside a bucketed step the 64->1024
        // BF16 projection runs its exact program over all `rows * heads` bucket rows. It is
        // row-independent (a padded row only rewrites its own `relative` rows from stale
        // `relative_input`, which padded attention tiles never read) and ordered-K16 keeps every
        // row's bits at every width, so a live row keeps the bits of an exact-row launch.
        let mut first = 0;
        while first < rows * HEADS {
            let count = (rows * HEADS - first).min(4096);
            k.project_bf16_exact(
                owner,
                slice(b("relative_input")?, first * 64 * 2, count * 64 * 2)?,
                w("attn.rel_logits_proj.padded")?,
                slice(b("relative")?, first * 1024 * 2, count * 1024 * 2)?,
                count,
                64,
                1024,
            )?;
            first += count;
        }
    } else {
        // 4. K & V short-convolution (BF16 -> F32 conv -> BF16).
        for (branch, bf16_name, f32_name, conv_name, history) in [
            ("k", "k_bf16", "k_f32", "conv_k", "k_conv_history"),
            ("v", "v_bf16", "v_f32", "conv_v", "v_conv_history"),
        ] {
            k.widen_zero(owner, b(bf16_name)?, b(f32_name)?, rows, KV_WIDTH)?;
            let dynamic = if local {
                b(f32_name)?
            } else {
                b(&format!("{branch}_dynamic"))?
            };
            k.convolution(
                owner,
                b(f32_name)?,
                w(&format!("attn.{branch}_sconv.{}", if local { "weight" } else { "static_w" }))?,
                dynamic,
                b(conv_name)?,
                history,
                KV_WIDTH,
                !local,
                rows,
            )?;
            // Exact `.to(bf16)` at model.py:245; disjoint conv_k/conv_v (F32) and k_bf16/v_bf16 (BF16).
            k.narrow_rows(owner, b(conv_name)?, b(bf16_name)?, rows, KV_WIDTH)?;
        }

        // 5. L2 clip on Q, R, K (BF16 I/O, F32 internals) and unweighted RMSNorm on V (F32 input -> BF16).
        for (source, output, scale_name, relative, key) in [
            ("q", "q_clipped", Some("attn.q_l2_clip.scale"), false, false),
            ("r", "r_clipped", Some("attn.rel_l2_clip.scale"), true, false),
            ("k_bf16", "k_clipped", None, false, true),
        ] {
            let scale = match scale_name {
                Some(name) => w(name)?,
                None => b(source)?,
            };
            // SAFETY: BF16 I/O clip producers with F32 norm/scale/log-scale internals.
            unsafe {
                k.produce(Op::Clip {
                    relative,
                    key,
                    global: !local && !key,
                    precision: Precision::Bf16,
                },
                    &[b(source)?, scale, b("positions")?, b(output)?],
                    rows,
                    None,
                    owner.stream().raw,
                )?;
            }
        }
        // Op::Norm reads F32; widen exact BF16-rounded conv_v into v_f32 first.
        k.widen_zero(owner, b("v_bf16")?, b("v_f32")?, rows, KV_WIDTH)?;
        k.norm(owner, b("v_f32")?, b("v_f32")?, b("v_norm")?, true, Precision::Bf16, rows)?;

        // 6. Pad R to K=64 and compute BF16 relative bias `[rows * 24, 1024]`.
        // Relative-bias exception (#650, not zero-waste): inside a bucketed step the pad copy
        // and the 64->1024 BF16 projection run their exact programs over all `rows * heads`
        // bucket rows, as in the fused branch above. Both are row-independent and padded
        // attention tiles never read their rows, so a live row keeps its bits.
        let lib = owner.stream().device.library;
        ensure!(k.live.get().is_none() || owner.decode_attention(),
            "Inkling 2 Mini bucketed relative pad outside the decode owner");
        // SAFETY: disjoint retained unit buffers on the same ordered stream.
        unsafe {
            if owner.decode_attention() {
                k.copy
                    .launch_rows(b("relative_input")?, b("r_clipped")?, 16 * 2, rows * HEADS, 64 * 2, 16 * 2, owner.stream().raw)?;
            } else {
                lib.cuda_zero_bytes_async(b("relative_input")?, rows * HEADS * 64 * 2, owner.stream().raw)?;
                lib.copy_d2d_2d_async(
                    b("relative_input")?,
                    64 * 2,
                    b("r_clipped")?,
                    16 * 2,
                    16 * 2,
                    rows * HEADS,
                    owner.stream().raw,
                )?;
            }
        }
        let mut first = 0;
        while first < rows * HEADS {
            let count = (rows * HEADS - first).min(4096);
            k.project_bf16_exact(
                owner,
                slice(b("relative_input")?, first * 64 * 2, count * 64 * 2)?,
                w("attn.rel_logits_proj.padded")?,
                slice(b("relative")?, first * 1024 * 2, count * 1024 * 2)?,
                count,
                64,
                1024,
            )?;
            first += count;
        }

        // 7. Pack KV.
        // SAFETY: disjoint k_clipped, v_norm, slots, and target cache plane.
        if local || k.kv_format.bms_layout().is_none() {
        unsafe {
            k.produce(Op::KvPack {
                precision: Precision::Bf16,
                format: if local { k.swa_format } else { k.kv_format },
            },
                &[
                    b("k_clipped")?,
                    b("v_norm")?,
                    b("cache_slots")?,
                    if local { b("kv_step")? } else { b("global_cache")? },
                ],
                rows,
                None,
                owner.stream().raw,
            )?;
        }
        }
    }
    let decode = owner.decode_attention();
    let tile_rows = if decode { DECODE_TILE_ROWS } else { PREFILL_TILE_ROWS };
    let (tiles, tables, table_width, ring_stride_records) = if let Some((unit, cache, _, members)) = owner.packed() {
        (
            members.iter().map(|m| m.rows.len().div_ceil(tile_rows)).sum(),
            members.len(),
            unit.layout.metadata.page_table_width,
            cache.layout.ring_stride_records(),
        )
    } else {
        (rows.div_ceil(tile_rows), 1, owner.layout().metadata.page_table_width, 1088)
    };
    // A bucketed decode step attends every bucket row as its own tile (padded tiles exit on
    // the header): the captured `tiles` scalar is the bucket, never the live count.
    let tiles = if k.live.get().is_some() { rows } else { tiles };
    let batch = Batch {
        rows,
        tiles,
        tile_rows: b("tile_rows")?,
        q: b("q_clipped")?,
        kv: if local { b("kv_step")? } else { b("global_cache")? },
        positions: b("positions")?,
        relative: b("relative")?,
        sinks: b("sinks")?,
        output: b("attended")?,
        scratch: b("attention_scratch")?,
    };
    if local {
        let attention = if decode { k.decode_attention(true, rows)? } else { &k.local };
        let local = Local { ring: b("ring")?, ring_stride_records, ring_slots: b("ring_slots")?, first: b("first")? };
        match k.live_ptr() {
            None => attention.local(batch, local, owner.stream().raw)?,
            // SAFETY: `live` is the decode owner's admitted step header (`UnitOwner::step_header`)
            // on its device, uploaded on this stream before the step and before every replay,
            // with live <= rows; the decode owner keeps it resident for the graph bank's lifetime.
            Some(live) => unsafe { attention.local_live(batch, local, live, owner.stream().raw)? },
        }
    } else {
        let attention = if decode { k.decode_attention(false, rows)? } else { &k.global };
        let cache_buffer=b("global_cache")?;
        let stride=k.kv_format.page_bytes(KV_HEADS,HEAD_DIM,64);
        ensure!(cache_buffer.bytes%stride==0,"Mini global pool is not whole physical pages");
        let global=Global {pages:cache_buffer.bytes/stride,page_table:b("page_table")?,table_width,tables,
            table_indices:b("table_indices")?,first:b("first")?};
        if k.kv_format.bms_layout().is_some() {
            ensure!(k.live.get().is_none(), "Inkling 2 Mini BMS pages have no bucketed route");
            let (unit,cache,cache_slot,members)=owner.packed().context("Mini BMS requires a prepared packed unit")?;
            ensure!(cache_slot==visit.cache_slot,"Mini BMS logical visit mismatch");
            let rank=cache.bms().context("Mini BMS rank owner absent")?;
            rank.require_stream(owner.stream())?;
            let writer=k.bms_writer.as_ref().context("Mini BMS writer was not bound")?;
            let (staging,launch_rows)=rank.writer_buffers(cache_slot)?;
            unit.with_bms_launch(cache,members,rows,|prepared|prepared.global_layer(cache_slot,rank.sealer(),|| {
                let args=cuteafd_ffi::inkling2::bms::WriteBatch {
                    rows,pages:global.pages,k:b("k_clipped")?,v:b("v_norm")?,slots:b("cache_slots")?,
                    cache:cache_buffer,staging,staging_slots:b("bms_staging_slots")?,launch_rows};
                // SAFETY: validated packed member page/slot metadata and one
                // rank stream; all inputs and persistent owners survive drain.
                unsafe {writer.launch(args,rank.plan.staging,!decode,owner.stream().raw)}
            },||attention.global(batch,global,owner.stream().raw)))?;
        } else { match k.live_ptr() {
            None => attention.global(batch,global,owner.stream().raw)?,
            // SAFETY: as the local launch above (the same admitted step header and stream).
            Some(live) => unsafe { attention.global_live(batch, global, live, owner.stream().raw)? },
        } }
    }

    // 8 & 9. Output gate, wo_ud, fused post-attn conv+residual update, and MLP input (AttnRes+Norm or controller).
    // SAFETY: disjoint BF16 attended/gate/gated buffers.
    unsafe {
        k.produce(Op::Gate { precision: Precision::Bf16 },
            &[b("attended")?, b("gate")?, b("gate")?, b("gated")?], rows, None, owner.stream().raw)?;
    }
    k.project_bf16(owner, b("gated")?, w("attn.wo_ud.weight")?, b("branch_bf16")?, rows, Q_WIDTH, HIDDEN)?;
    let partial = b("partial")?;
    let arena = b("residual_arena")?;
    let stride = owner.layout().rows * HIDDEN * 4;
    if rows <= 64 && owner.decode_attention() && owner.convolution_strides().is_some() {
        let (slot_stride, lag_stride, _slots) = owner.convolution_strides().unwrap();
        ensure!(
            !site.starts_block || site.attention_candidates + 1 == site.mlp_candidates,
            "Inkling 2 Mini block-start candidate indices differ"
        );
        let (replay, rep_buf, rep_stride) = match owner.convolution_replay("attn_conv_history")? {
            Some((buf, s)) => (true, buf, s),
            None => (false, b("mixed")?, 0),
        };
        let out_base = if site.starts_block { b("attention")? } else { b("branch")? };
        let conv = k.producer(Op::PostAttnConv {
            starts_block: site.starts_block,
            replay,
        })?;
        // SAFETY: fused BF16->attn_sconv->commit->BF16-round->add/copy->arena update in one launch.
        unsafe {
            let buffers = [
                    b("branch_bf16")?,
                    w("attn_sconv.weight")?,
                    b("attn_conv_history")?,
                    b("first")?,
                    b("conv_slots")?,
                    partial,
                    arena,
                    out_base,
                    rep_buf,
                ];
            match k.live_ptr() {
                None => conv.launch_post_conv(&buffers, rows, owner.layout().rows, site.mlp_candidates - 1,
                    slot_stride, lag_stride, rep_stride, owner.stream().raw)?,
                Some(live) => conv.launch_post_conv_live(&buffers, rows, owner.layout().rows, site.mlp_candidates - 1,
                    slot_stride, lag_stride, rep_stride, live, owner.stream().raw)?,
            }
        }
    } else {
        k.widen_zero(owner, b("branch_bf16")?, b("branch")?, rows, HIDDEN)?;
        k.convolution(
            owner,
            b("branch")?,
            w("attn_sconv.weight")?,
            b("branch")?,
            b("mixed")?,
            "attn_conv_history",
            HIDDEN,
            false,
            rows,
        )?;
        // Exact `conv = short_conv(attn, attn_sconv).to(bf16); out = conv.float()`.
        k.round_bf16_f32(owner, b("mixed")?, b("branch_bf16")?, b("attention")?, rows, HIDDEN)?;
        if site.starts_block {
            k.copy_residual(owner, slice(arena, (site.attention_candidates - 1) * stride, rows * HIDDEN * 4)?, partial, rows, HIDDEN * 4)?;
            k.copy_residual(owner, slice(arena, (site.mlp_candidates - 1) * stride, rows * HIDDEN * 4)?, b("attention")?, rows, HIDDEN * 4)?;
        } else {
            // partial + attention -> branch (F32, unrounded per model.py:328).
            k.add_rows(owner, partial, b("attention")?, b("branch")?, rows, HIDDEN)?;
            k.copy_residual(owner, slice(arena, (site.mlp_candidates - 1) * stride, rows * HIDDEN * 4)?, b("branch")?, rows, HIDDEN * 4)?;
        }
    }
    let mlp_query = target.operand(&format!("model.llm.attn_res.mlp_queries.{layer}"))?.buffer;
    if visit.pass > 0 {
        let msg_mlp = slice(b("cross_pass_msg")?, 3 * rows * HIDDEN * 4, rows * HIDDEN * 4)?;
        let p0 = slice(b("ctrl_paired")?, 0, rows * 2 * HIDDEN * 2)?;
        let r0 = slice(b("ctrl_rank")?, 0, rows * GATE_RANK * 2)?;
        let fg0 = slice(b("ctrl_fg")?, 0, rows * 2 * HIDDEN * 4)?;
        // SAFETY: fused MLP AttnRes + LoopPairNorm(slots=1) in one launch.
        unsafe {
            k.produce(Op::ResidualPairNorm,
                &[arena, mlp_query, msg_mlp, b("mixed")?, p0],
                rows,
                Some((owner.layout().rows, site.mlp_candidates)),
                owner.stream().raw,
            )?;
        }
        // SAFETY: retained dense MLP controller views and unit-owned split-K workspace.
        unsafe {
            k.produce(Op::ControllerDown,
                &[p0, w("controllers.mlp.down_weight")?, r0, b("ctrl_down_partial")?], rows, None, owner.stream().raw)?;
            k.produce(Op::ControllerUp,
                &[r0, w("controllers.mlp.forget_gain_weight")?, fg0], rows, None, owner.stream().raw)?;
        }
        // SAFETY: fast weight-preloaded F32 tanh blend + weighted RMSNorm on retained planes.
        unsafe {
            k.produce(Op::LoopBlendNormFast {
                slots: 1,
                broadcast_dest: false,
                broadcast_weight: false,
            },
                &[b("mixed")?, msg_mlp, fg0, w("mlp_norm.weight")?, b("projection_input")?],
                rows,
                None,
                owner.stream().raw,
            )?;
        }
    } else {
        k.residual_norm(
            owner,
            arena,
            mlp_query,
            w("mlp_norm.weight")?,
            b("projection_input")?,
            rows,
            1,
            site.mlp_candidates,
        )?;
    }
    Ok(())
}

/// Computes F32 router logits/ids/weights and optional MXFP8 wire quantization (layers 20..24).
pub(crate) fn prepare_routes<'a>(
    k: &MiniKernels<'a>,
    owner: &impl UnitBuffers<'a>,
    target: &MiniTargetWeights<'_>,
    experts: &dyn Dispatcher,
    layer: usize,
    rows: usize,
) -> Result<()> {
    let prefix = format!("model.llm.layers.{layer}");
    // Stock ordered-K16 F32 projection at every row count: decode and copy-extended
    // verify (up to 1 + 7 + 32 rows) must pick the same experts (#2903).
    k.project_f32(
        owner,
        owner.buffer("projection_input")?,
        target.operand(&format!("{prefix}.mlp.gate.weight"))?.buffer,
        owner.buffer("route_logits")?,
        rows,
        HIDDEN,
        128,
    )?;
    // SAFETY: F32 router logits/bias -> I32 ids + F32 weights.
    // Keep stock 128-thread router at decode/verify rows (faster at M=1..64 than single-warp).
    let router_op = if rows > 64 { Op::FastRouter } else { Op::Router };
    unsafe {
        k.produce(router_op,
            &[
                owner.buffer("route_logits")?,
                target.operand(&format!("{prefix}.mlp.gate.bias"))?.buffer,
                owner.buffer("route_ids")?,
                owner.buffer("route_weights")?,
            ],
            rows,
            None,
            owner.stream().raw,
        )?;
    }
    if experts.wire_input() {
        let wire = owner.buffer("expert_wire")?;
        let grid = (rows * (HIDDEN / 32).div_ceil(8)).div_ceil(8).min(k.sms * 4).max(1);
        let mut pointers = vec![owner.buffer("projection_input")?.ptr, wire.ptr,
            wire.ptr.cast::<u8>().wrapping_add(HIDDEN).cast(), wire.ptr];
        let scalars = [cuteafd_ffi::programs::Scalar::I32(rows as i32), cuteafd_ffi::programs::Scalar::I32(grid as i32)];
        // SAFETY: MXFP8 wire quantizer writes 2304 E4M3 + 72 UE8M0 bytes per row; a bucketed
        // step's twin also reads the decode owner's retained step header.
        unsafe { match k.live_ptr() {
            None => k.quant.launch(&pointers, &scalars, owner.stream().raw)?,
            Some(live) => {
                pointers.push(live.cast_mut().cast());
                k.quant_live.as_ref().context("bucketed decode requires the bound inkling2_mini_expert_input_quant_live")?
                    .launch(&pointers, &scalars, owner.stream().raw)?
            }
        } }
    }
    Ok(())
}

pub(crate) fn dispatch_experts<'a>(
    owner: &impl UnitBuffers<'a>,
    experts: &dyn Dispatcher,
    rows: usize,
) -> Result<Buffer> {
    let input = owner.buffer(if experts.wire_input() {
        "expert_wire"
    } else {
        "projection_input"
    })?;
    experts.enqueue(
        input,
        owner.buffer("route_ids")?,
        owner.buffer("route_weights")?,
        owner.buffer("expert_output")?,
        rows,
        owner.stream(),
    )
}

/// Applies `mlp_sconv`, rounds layer output to exact BF16 state, updates `residual_arena`,
/// and performs loop boundary save/restart at visits 5, 17, and 29.
pub(crate) fn join_visit<'a>(
    k: &MiniKernels<'a>,
    owner: &impl UnitBuffers<'a>,
    target: &MiniTargetWeights<'_>,
    cfg: &Inkling2MiniConfig,
    visit: LoopVisit,
    expert_output: Buffer,
    rows: usize,
) -> Result<()> {
    let layer = visit.layer;
    let site = residual_site(cfg, layer)?;
    let b = |name: &str| owner.buffer(name);
    let arena = b("residual_arena")?;
    let stride = owner.layout().rows * HIDDEN * 4;
    let partial = b("partial")?;
    let base = if site.starts_block { b("attention")? } else { b("branch")? };

    if rows <= 64 && owner.decode_attention() && owner.convolution_strides().is_some() {
        let (slot_stride, lag_stride, _slots) = owner.convolution_strides().unwrap();
        let (replay, rep_buf, rep_stride) = match owner.convolution_replay("mlp_conv_history")? {
            Some((buf, s)) => (true, buf, s),
            None => (false, b("mixed")?, 0),
        };
        let conv = k.producer(Op::PostMlpConvResidual { replay })?;
        // SAFETY: fused BF16 expert_output -> mlp_sconv -> commit -> BF16 round -> add base -> BF16 round -> partial & arena.
        unsafe {
            let buffers = [
                    expert_output,
                    target.operand(&format!("model.llm.layers.{layer}.mlp_sconv.weight"))?.buffer,
                    b("mlp_conv_history")?,
                    b("first")?,
                    b("conv_slots")?,
                    base,
                    partial,
                    arena,
                    rep_buf,
                ];
            match k.live_ptr() {
                None => conv.launch_post_conv(&buffers, rows, owner.layout().rows, site.mlp_candidates - 1,
                    slot_stride, lag_stride, rep_stride, owner.stream().raw)?,
                Some(live) => conv.launch_post_conv_live(&buffers, rows, owner.layout().rows, site.mlp_candidates - 1,
                    slot_stride, lag_stride, rep_stride, live, owner.stream().raw)?,
            }
        }
    } else {
        k.widen_zero(owner, expert_output, b("mlp")?, rows, HIDDEN)?;
        k.convolution(
            owner,
            b("mlp")?,
            target.operand(&format!("model.llm.layers.{layer}.mlp_sconv.weight"))?.buffer,
            b("mlp")?,
            b("mixed")?,
            "mlp_conv_history",
            HIDDEN,
            false,
            rows,
        )?;
        // Exact `mlp = short_conv(moe, mlp_sconv).to(bf16)`.
        k.round_bf16_f32(owner, b("mixed")?, b("branch_bf16")?, b("mlp")?, rows, HIDDEN)?;

        // Exact `return (out + mlp.float()).to(bf16), blocks` (model.py:340):
        // base + mlp -> mixed (F32), then round BF16 -> partial (F32 holding exact BF16).
        k.add_rows(owner, base, b("mlp")?, b("mixed")?, rows, HIDDEN)?;
        k.round_bf16_f32(owner, b("mixed")?, b("branch_bf16")?, partial, rows, HIDDEN)?;
        k.copy_residual(
            owner,
            slice(arena, (site.mlp_candidates - 1) * stride, rows * HIDDEN * 4)?,
            partial,
            rows,
            HIDDEN * 4,
        )?;
    }

    // Loop boundary bookkeeping (exact reference/model.py:367-375):
    let row_bytes = rows * HIDDEN * 4;
    let width = HIDDEN * 4;
    if !visit.in_core && layer + 1 == cfg.loop_cfg.core_start {
        // End of prelude (visit 5, layer 5): save pre-core (partial = h_after_L5, block0 = embed_normed).
        k.copy_residual(owner, b("pre_core_partial")?, partial, rows, width)?;
        k.copy_residual(owner, b("pre_core_blocks")?, slice(arena, 0, row_bytes)?, rows, width)?;
    } else if visit.in_core && layer + 1 == cfg.loop_cfg.core_end && visit.pass + 1 < cfg.loop_cfg.num_passes {
        // End of core pass 0 (visit 17) or pass 1 (visit 29):
        // Save prev_pass_arena = [h_after_L11 (arena[2]), h_after_L17 (partial)], then restart core!
        let prev = b("prev_pass_arena")?;
        k.copy_residual(owner, slice(prev, 0, row_bytes)?, slice(arena, 2 * stride, row_bytes)?, rows, width)?;
        k.copy_residual(owner, slice(prev, stride, row_bytes)?, partial, rows, width)?;
        k.copy_residual(owner, partial, b("pre_core_partial")?, rows, width)?;
        k.copy_residual(owner, slice(arena, 0, row_bytes)?, b("pre_core_blocks")?, rows, width)?;
        k.copy_residual(owner, slice(arena, stride, row_bytes)?, b("pre_core_partial")?, rows, width)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn runtime_decode_capacity_selects_64_at_8_rows_and_128_at_80_rows() {
        for rows in [1usize, 8, 16, 64] {
            assert_eq!(select_decode_capacity(rows), 64, "rows={rows} must select m64");
        }
        for rows in [65usize, 80, 96, 128] {
            assert_eq!(select_decode_capacity(rows), 128, "rows={rows} must select m128");
        }
    }
}
