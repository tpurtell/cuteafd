//! Official checkpoint BF16 core. All weights are mounted [output,input] by the loader.
//! Device transfers, TP2 reductions and cache retirement are ordered by the caller.
use super::*;
use crate::{
    draft_projection::{DraftProjections, ProjectionOutput, ProjectionSchedule},
    Bf16Add, F32Bf16Narrow, NativeLibrary,
};

pub const VOCAB: usize = 262144;
pub const DENSE_INTERMEDIATE: usize = 32768;
pub const HEAD_MAX_ROWS: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ffn {
    Dense,
    Shared,
}

impl Ffn {
    fn width(self, ranks: usize) -> usize {
        (match self {
            Self::Dense => DENSE_INTERMEDIATE,
            Self::Shared => HIDDEN,
        }) / ranks
    }
}

type ReluSquared = unsafe extern "C" fn(*mut u16, usize, *mut c_void) -> i32;
type Router =
    unsafe extern "C" fn(*mut f32, *const f32, *mut u32, *mut f32, i32, *mut c_void) -> i32;
type Embed =
    unsafe extern "C" fn(*const f32, *const u32, *mut f32, usize, usize, usize, *mut c_void) -> i32;

pub struct CoreOps<'a> {
    library: &'a NativeLibrary,
    bf16: DraftProjections<'a>,
    f32: DraftProjections<'a>,
    head: Option<DraftProjections<'a>>,
    embedding: Embed,
    relu_squared: ReluSquared,
    router: Router,
    pub pre_norm: Norm<'a>,
    post_norm: Norm<'a>,
    gate: ResidualGate<'a>,
    narrow: F32Bf16Narrow<'a>,
    shared_add: Bf16Add<'a>,
    ranks: usize,
    max_rows: usize,
    head_rows: usize,
}

impl<'a> CoreOps<'a> {
    pub fn load(
        programs: &'a Programs<'a>,
        ranks: usize,
        rank: usize,
        max_rows: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2) && rank < ranks && (1..=MAX_ROWS).contains(&max_rows),
            "invalid Ergo rank or unit row capacity"
        );
        let mut bf16 = vec![(HIDDEN, 10240 / ranks)];
        let mut f32 = vec![(HIDDEN, EXPERTS)];
        for ffn in [Ffn::Dense, Ffn::Shared] {
            let width = ffn.width(ranks);
            bf16.push((HIDDEN, width));
            if ranks == 1 {
                bf16.push((width, HIDDEN));
            } else {
                f32.push((width, HIDDEN));
            }
        }
        // wo and shared_down share [8192,8192/ranks] and the same output contract.
        Self::load_selected(programs, ranks, rank, max_rows, max_rows.min(64), &bf16, &f32, rank + 1 == ranks)
    }

    /// Bind only the BF16 shapes selected by the admitted rank's inventory.
    /// Compact projections are supplied by the caller's native FP8 or trellis registry.
    #[allow(clippy::too_many_arguments)]
    pub fn load_selected(
        programs: &'a Programs<'a>, ranks: usize, rank: usize, max_rows: usize, head_rows: usize,
        bf16: &[(usize, usize)], f32: &[(usize, usize)], head_bf16: bool,
    ) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2) && rank < ranks
            && (1..=MAX_ROWS).contains(&max_rows)
            && (1..=HEAD_MAX_ROWS).contains(&head_rows) && head_rows <= max_rows
            && (!head_bf16 || rank + 1 == ranks)
            && f32.contains(&(HIDDEN, EXPERTS)), "invalid admitted Ergo core inventory");
        let library = programs.library();
        let head = head_bf16
            .then(|| {
                DraftProjections::load_scheduled(
                    programs,
                    &[(HIDDEN, VOCAB)],
                    head_rows,
                    ProjectionOutput::F32,
                    ProjectionSchedule::Static,
                )
            })
            .transpose()?;
        // SAFETY: these three native symbols use the signatures in cuteafd_native.h and cuteafd_router.h.
        let (embedding, relu_squared, router) = unsafe {
            (
                *library
                    .lib
                    .get(b"cuteafd_cuda_embedding_lookup_f32_async")?,
                *library
                    .lib
                    .get(b"cuteafd_cuda_relu_squared_bf16_inplace_async")?,
                *library.lib.get(b"cuteafd_ergo_router_select")?,
            )
        };
        Ok(Self {
            library,
            bf16: DraftProjections::load_scheduled(
                programs,
                bf16,
                max_rows,
                ProjectionOutput::Bf16,
                ProjectionSchedule::Static,
            )?,
            f32: DraftProjections::load_scheduled(
                programs,
                f32,
                max_rows,
                ProjectionOutput::F32,
                ProjectionSchedule::Static,
            )?,
            head,
            embedding,
            relu_squared,
            router,
            pre_norm: Norm::load(programs, NormKind::Pre)?,
            post_norm: Norm::load(programs, NormKind::Post)?,
            gate: ResidualGate::load(programs)?,
            narrow: library.f32_bf16_narrow()?,
            shared_add: library.bf16_add()?,
            ranks,
            max_rows,
            head_rows,
        })
    }

    pub fn projection_program_names(&self) -> impl Iterator<Item = &str> {
        self.bf16.program_names().chain(self.f32.program_names())
            .chain(self.head.iter().flat_map(|h| h.program_names()))
    }

    /// # Safety
    /// Same rank device and live, disjoint buffers through stream completion.
    pub unsafe fn project_selected(&self, x: Buffer, weight: Buffer, out: Buffer, rows: usize,
        k: usize, n: usize, dtype: ProjectionOutput, stream: *mut c_void) -> Result<()> {
        self.check_rows(rows)?;
        let p = match dtype {
            ProjectionOutput::Bf16 => &self.bf16,
            ProjectionOutput::F32 => &self.f32,
        };
        // SAFETY: the projection validates all typed extents/aliases.
        unsafe { project(p, x, weight, out, rows, k, n, stream) }
    }

    /// Apply the native BF16 squared ReLU to a rank-owned dense/shared up activation.
    /// # Safety
    /// Activation storage and stream stay live and are on the current device.
    pub unsafe fn relu_squared(&self, rows: usize, width: usize, activation: Buffer,
        stream: *mut c_void) -> Result<()> {
        self.check_rows(rows)?;
        ensure!([Ffn::Dense.width(self.ranks), Ffn::Shared.width(self.ranks)].contains(&width),
            "Ergo ReLU2 activation width differs from rank");
        validate_program_operands(&self.pre_norm.program, "Ergo BF16 ReLU2", &[OperandCheck::inout(activation, rows * width * 2, 16)])?;
        // SAFETY: exact in-place BF16 active span and caller-owned stream.
        let rc = unsafe { (self.relu_squared)(activation.ptr.cast(), rows * width, stream) };
        self.library.status_to_result("Ergo BF16 squared ReLU", rc)
    }

    fn check_rows(&self, rows: usize) -> Result<()> {
        ensure!(
            (1..=self.max_rows).contains(&rows),
            "Ergo rows exceed unit capacity"
        );
        Ok(())
    }

    /// # Safety
    /// Every operand and stream must belong to the active device. Owners survive graph replay.
    pub unsafe fn embed(
        &self,
        table: Buffer,
        ids: Buffer,
        residual: Buffer,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        self.check_rows(rows)?;
        validate_program_operands(&self.pre_norm.program,
            "Ergo FP32 embedding",
            &[
                OperandCheck::read(table, VOCAB * HIDDEN * 4, 4).allow_mapped_host(),
                OperandCheck::read(ids, rows * 4, 4),
                OperandCheck::write(residual, rows * HIDDEN * 4, 4),
            ],
        )?;
        // SAFETY: the descriptor checks cover each device span; the caller owns its lifetime.
        let rc = unsafe {
            (self.embedding)(
                table.ptr.cast(),
                ids.ptr.cast(),
                residual.ptr.cast(),
                rows,
                VOCAB,
                HIDDEN,
                stream,
            )
        };
        self.library.status_to_result("Ergo FP32 embedding", rc)
    }

    /// # Safety
    /// Buffers must be disjoint and live on the current device/stream through all launches.
    pub unsafe fn qkv(
        &self,
        x: Buffer,
        weight: Buffer,
        out: Buffer,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        self.check_rows(rows)?;
        // SAFETY: project checks the extents, dtype, device identity and disjointness.
        unsafe {
            project(
                &self.bf16,
                x,
                weight,
                out,
                rows,
                HIDDEN,
                10240 / self.ranks,
                stream,
            )
        }
    }

    /// # Safety
    /// As for qkv. The TP2 result is FP32 and must be reduced on both ranks before narrowing.
    pub unsafe fn attention_out(
        &self,
        x: Buffer,
        weight: Buffer,
        out: Buffer,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        self.check_rows(rows)?;
        // SAFETY: current stream and lifetime are supplied by caller.
        unsafe {
            project(
                self.down(),
                x,
                weight,
                out,
                rows,
                HIDDEN / self.ranks,
                HIDDEN,
                stream,
            )
        }
    }

    fn down(&self) -> &DraftProjections<'a> {
        if self.ranks == 1 {
            &self.bf16
        } else {
            &self.f32
        }
    }

    /// # Safety
    /// Buffers must be disjoint and live through both projections. TP2 leaves the down result in F32.
    pub unsafe fn ffn(&self, branch: Ffn, b: &FfnBatch, stream: *mut c_void) -> Result<()> {
        self.check_rows(b.rows)?;
        let width = branch.width(self.ranks);
        let values = b.rows * width;
        let ops = [
                OperandCheck::read(b.x, b.rows * HIDDEN * 2, 16),
                OperandCheck::read(b.up, HIDDEN * width * 2, 16),
                OperandCheck::read(b.down, HIDDEN * width * 2, 16),
                OperandCheck::write(b.activation, values * 2, 16),
                OperandCheck::write(b.out, b.rows * HIDDEN * self.down().output().bytes(), 16),
            ];
        validate_program_operands(self.bf16.admitted_program(HIDDEN, width)?, "Ergo FFN up", &ops)?;
        validate_program_operands(self.down().admitted_program(width, HIDDEN)?, "Ergo FFN down", &ops)?;
        // SAFETY: all spans were checked together, including scratch aliases with later operands.
        unsafe {
            self.bf16.launch_checked(
                b.x.ptr,
                b.up.ptr,
                b.activation,
                b.rows,
                HIDDEN,
                width,
                stream,
            )?;
            let rc = (self.relu_squared)(b.activation.ptr.cast(), values, stream);
            self.library
                .status_to_result("Ergo BF16 squared ReLU", rc)?;
            self.down().launch_checked(
                b.activation.ptr,
                b.down.ptr,
                b.out,
                b.rows,
                width,
                HIDDEN,
                stream,
            )?;
        }
        Ok(())
    }

    /// # Safety
    /// Inputs are finite device tensors. All owners outlive execution on the caller's stream.
    pub unsafe fn route(&self, b: &RouteBatch, stream: *mut c_void) -> Result<()> {
        self.check_rows(b.rows)?;
        validate_program_operands(self.f32.admitted_program(HIDDEN, EXPERTS)?,
            "Ergo router",
            &[
                OperandCheck::read(b.x, b.rows * HIDDEN * 2, 16),
                OperandCheck::read(b.gate, EXPERTS * HIDDEN * 2, 16),
                OperandCheck::read(b.bias, EXPERTS * 4, 4),
                OperandCheck::write(b.scores, b.rows * EXPERTS * 4, 16),
                OperandCheck::write(b.ids, b.rows * TOPK * 4, 4),
                OperandCheck::write(b.weights, b.rows * TOPK * 4, 4),
            ],
        )?;
        // SAFETY: the shared projection and selector are stream ordered, with checked disjoint buffers.
        unsafe {
            self.f32.launch_checked(
                b.x.ptr, b.gate.ptr, b.scores, b.rows, HIDDEN, EXPERTS, stream,
            )?;
            let rc = (self.router)(
                b.scores.ptr.cast(),
                b.bias.ptr.cast(),
                b.ids.ptr.cast(),
                b.weights.ptr.cast(),
                b.rows as i32,
                stream,
            );
            self.library.status_to_result("Ergo sigmoid router", rc)
        }
    }

    /// Apply the direct FP32 shared scale, round the normalized branch, and add to the BF16 routed result.
    /// On TP2, `shared` is the BF16-rounded sum of both FP32 shared_down partials.
    /// # Safety
    /// The caller orders preceding TP combine and reduction on this stream and retains all buffers.
    pub unsafe fn add_shared(&self, b: &SharedBatch, stream: *mut c_void) -> Result<()> {
        self.check_rows(b.rows)?;
        let n = b.rows * HIDDEN;
        validate_program_operands(&self.post_norm.program,
            "Ergo shared add",
            &[
                OperandCheck::read(b.shared, n * 2, 16),
                OperandCheck::read(b.scale, HIDDEN * 4, 16),
                OperandCheck::read(b.routed, n * 2, 16),
                OperandCheck::write(b.normalized_f32, n * 4, 16),
                OperandCheck::write(b.normalized_bf16, n * 2, 16),
                OperandCheck::write(b.out, n * 2, 16),
            ],
        )?;
        // SAFETY: graph-stable, disjoint storage; all three kernels run in stream order.
        unsafe {
            self.post_norm.launch(
                &NormBatch {
                    rows: b.rows,
                    x: b.shared,
                    weight: b.scale,
                    out: b.normalized_f32,
                },
                stream,
            )?;
            self.narrow
                .launch(b.normalized_f32.ptr, b.normalized_bf16.ptr, n, stream)?;
            self.shared_add
                .launch(b.routed, b.normalized_bf16, b.out, n, stream)
        }
    }

    /// # Safety
    /// All owners survive the launches. `residual` holds the F32 state and is updated in place.
    pub unsafe fn finish_branch(&self, b: &BranchBatch, stream: *mut c_void) -> Result<()> {
        self.check_rows(b.rows)?;
        let n = b.rows * HIDDEN;
        let ops = [
                OperandCheck::read(b.branch, n * 2, 16),
                OperandCheck::read(b.norm, HIDDEN * 4, 16),
                OperandCheck::read(b.b, HIDDEN * 4, 16),
                OperandCheck::read(b.r, HIDDEN * 4, 16),
                OperandCheck::inout(b.residual, n * 4, 16),
                OperandCheck::write(b.normalized, n * 4, 16),
            ];
        validate_program_operands(&self.post_norm.program, "Ergo gated residual norm", &ops)?;
        validate_program_operands(&self.gate.program, "Ergo gated residual gate", &ops)?;
        // SAFETY: normalized is temporary F32 storage. Only the documented residual alias is used.
        unsafe {
            self.post_norm.launch(
                &NormBatch {
                    rows: b.rows,
                    x: b.branch,
                    weight: b.norm,
                    out: b.normalized,
                },
                stream,
            )?;
            self.gate.launch(
                &ResidualGateBatch {
                    rows: b.rows,
                    branch: b.normalized,
                    residual: b.residual,
                    b: b.b,
                    r: b.r,
                    out: b.residual,
                },
                stream,
            )
        }
    }

    /// # Safety
    /// Normalized BF16 rows and the mounted BF16 vocabulary head outlive the ordered FP32 output.
    pub unsafe fn logits(
        &self,
        x: Buffer,
        weight: Buffer,
        out: Buffer,
        rows: usize,
        stream: *mut c_void,
    ) -> Result<()> {
        self.check_rows(rows)?;
        ensure!(
            rows <= self.head_rows,
            "head unit exceeds {} selected logits rows",
            self.head_rows
        );
        let head = self
            .head
            .as_ref()
            .context("vocabulary head lives on the last RTX")?;
        // SAFETY: verifies every device span before launching.
        unsafe { project(head, x, weight, out, rows, HIDDEN, VOCAB, stream) }
    }
}

unsafe fn project(
    op: &DraftProjections<'_>,
    x: Buffer,
    weight: Buffer,
    out: Buffer,
    rows: usize,
    k: usize,
    n: usize,
    stream: *mut c_void,
) -> Result<()> {
    validate_program_operands(op.admitted_program(k, n)?,
        "Ergo projection",
        &[
            OperandCheck::read(x, rows * k * 2, 16),
            OperandCheck::read(weight, n * k * 2, 16),
            OperandCheck::write(out, rows * n * op.output().bytes(), 16),
        ],
    )?;
    // SAFETY: callers use bounded checkpoint shapes and rows; all spans including output dtype checked.
    Ok(unsafe { op.launch_checked(x.ptr, weight.ptr, out, rows, k, n, stream)? })
}

pub struct FfnBatch {
    pub rows: usize,
    pub x: Buffer,
    pub up: Buffer,
    pub down: Buffer,
    pub activation: Buffer,
    pub out: Buffer,
}
pub struct RouteBatch {
    pub rows: usize,
    pub x: Buffer,
    pub gate: Buffer,
    pub bias: Buffer,
    pub scores: Buffer,
    pub ids: Buffer,
    pub weights: Buffer,
}
pub struct SharedBatch {
    pub rows: usize,
    pub shared: Buffer,
    pub scale: Buffer,
    pub routed: Buffer,
    pub normalized_f32: Buffer,
    pub normalized_bf16: Buffer,
    pub out: Buffer,
}
pub struct BranchBatch {
    pub rows: usize,
    pub branch: Buffer,
    pub norm: Buffer,
    pub b: Buffer,
    pub r: Buffer,
    pub residual: Buffer,
    pub normalized: Buffer,
}

/// Per-rank GQA programs. Full layers address the paged pool, sliding layers read
/// the old ring and the current step. The caller commits only the accepted step.
pub struct AttentionOps<'a> {
    full_post: QkvPost<'a>,
    full: AttentionFull<'a>,
    swa_post: QkvPost<'a>,
    swa: AttentionSwa<'a>,
    pub commit: SwaCommit<'a>,
}

impl<'a> AttentionOps<'a> {
    pub fn load(
        programs: &'a Programs<'a>,
        heads: usize,
        full: KvLayout,
        sliding: KvLayout,
    ) -> Result<Self> {
        Ok(Self {
            full_post: QkvPost::load(programs, heads, AttentionKind::Full, full)?,
            full: AttentionFull::load(programs, heads, full)?,
            swa_post: QkvPost::load(programs, heads, AttentionKind::Swa, sliding)?,
            swa: AttentionSwa::load(programs, heads, sliding)?,
            commit: SwaCommit::load(programs, heads, sliding)?,
        })
    }

    /// Validate an [`AttentionFullBatch`] against native operand rules without launching.
    pub fn validate_full(&self, batch: &AttentionFullBatch) -> Result<()> {
        self.full.validate_launch(batch)
    }

    /// Launch only `full_post` across all packed or single-sequence rows so
    /// per-segment [`Self::full_attention`] calls can follow on the same stream.
    ///
    /// # Safety
    /// Same as [`Self::full`]; callers must follow with ordered
    /// [`Self::full_attention`] launches covering the populated rows.
    pub unsafe fn full_post_only(&self, post: &QkvPostBatch, stream: *mut c_void) -> Result<()> {
        // SAFETY: caller ensures stream and device lifetimes match Self::load.
        unsafe { self.full_post.launch(post, stream) }
    }

    /// Launch only `ergo_attention_gqa_*_full_*` over one contiguous row span.
    ///
    /// # Safety
    /// Same as [`Self::full`]; all operands stay live through `stream` completion.
    pub unsafe fn full_attention(
        &self,
        batch: &AttentionFullBatch,
        stream: *mut c_void,
    ) -> Result<()> {
        // SAFETY: AttentionFull::launch validates extents, alignments, and disjointness.
        unsafe { self.full.launch(batch, stream) }
    }

    /// # Safety
    /// Each position, page-table or pool index must be valid and all device owners
    /// survive capture and replay. QKV-post writes exactly the slots consumed by GQA.
    pub unsafe fn full(
        &self,
        post: &QkvPostBatch,
        pages: Buffer,
        table_stride: usize,
        shared_page_table: bool,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let batch = AttentionFullBatch {
            rows: post.rows,
            table_stride,
            shared_page_table,
            q: post.query,
            kv: post.cache,
            positions: post.positions,
            page_table: pages,
            out,
        };
        // Validate both launches before mutating the pool.
        self.full.validate_launch(&batch)?;
        // SAFETY: both kernels run in order on the caller-owned stream and pool.
        unsafe {
            self.full_post.launch(post, stream)?;
            self.full.launch(&batch, stream)
        }
    }

    /// # Safety
    /// Ring slot indices, sequence boundaries and step slots are supplied by the
    /// scheduler. The step backing is separate from the ring until accepted/committed.
    pub unsafe fn sliding(
        &self,
        post: &QkvPostBatch,
        ring: Buffer,
        ring_slots: Buffer,
        seq_first: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let batch = AttentionSwaBatch {
            rows: post.rows,
            q: post.query,
            kv_step: post.cache,
            ring,
            positions: post.positions,
            ring_slots,
            seq_first,
            out,
        };
        self.swa.validate_launch(&batch)?;
        // SAFETY: the post writes the step keys/values read by the SWA kernel on the same stream.
        unsafe {
            self.swa_post.launch(post, stream)?;
            self.swa.launch(&batch, stream)
        }
    }
}
