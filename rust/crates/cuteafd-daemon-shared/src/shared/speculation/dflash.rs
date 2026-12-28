//! Shared DFlash2 block runtime, currently used by GLM 5.3 (incoai/GLM-5.3-DFlash2: six layers,
//! 64 query heads) and GLM 5.3 Flash (incoai/GLM-5.3-Flash-DFlash2: five
//! layers, 32 query heads over 8 KV heads).
//!
//! Every target step taps the outputs of the `target_layer_ids` layers
//! (GLM 5.3: 5, 19, 33, 47, 61, 75; Flash: 5, 14, 24, 33, 42, where the tap is
//! the mean of the four mHC streams, [`DflashDrafter::tap_streams`]) into
//! [`DflashDrafter::taps`]. Once a
//! step's rows are committed, [`DflashDrafter::update`] projects their taps
//! (`hidden_norm(fc(taps))`) into every draft layer's context K/V, a ring of
//! the sequence's last 2048 positions. [`DflashDrafter::draft`] then runs the
//! Qwen3-style layers (two-tap dynamic convolutions around attention and
//! MLP) over the block `[anchor, mask x 7]` at the anchor's position,
//! against the ring (block rows see each other unless the checkpoint is causal), takes the top 16 of the target head's
//! logits per drafted row and walks the candidate selector greedily, all on
//! the device. Drafts only steer speculation; the verify step keeps output
//! identical to plain greedy decoding.
//!
//! The checkpoint BF16 GEMMs stay BF16 by default. Explicit FP8 convenience
//! quantization selects one E4M3 representation at load, with FP32 scales
//! per output row and 128-wide K block. The existing W8A16 kernel covers
//! every draft/context row count; no BF16 fallback or packed head copy is
//! retained. Both modes borrow the target's one resident head
//! ([`TargetHead`]): its BF16 matrix, or its own launcher (GLM 5.3 Flash's
//! FP8-only head). The target verifies every proposal. After Hugh Madden's
//! glm53f-afd (MIT, v1.1.0 16de2a6).
use crate::shared::memory::Tag;
use crate::shared::fp8_linear;
use crate::shared::memory::DeviceAllocation;
use crate::shared::memory::device::{Allocation, Device, DeviceOwner};
use crate::shared::peer_split::{PeerExchange, DIRECT};
use super::gqa_tp2::GqaHeadSplit;
use std::rc::Rc;
use crate::shared::token_io::TokenEmbedding;
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_ffi::programs::{VocabularyHead, VOCABULARY_HEAD_WORKSPACE};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_io::SafetensorsTensorMetadata;
use cuteafd_loader_plan::draft_representation::{
    GlmDraftCapacity, GlmDraftRepresentation,
};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;

pub type Dev<'a> = DeviceAllocation<'a>;

#[path = "dflash_allocation.rs"]
mod allocation;
#[path = "dflash_context.rs"]
pub mod context_split;
#[path = "dflash_ling33.rs"]
mod ling33;
pub use ling33::ling33_push_staging;
#[cfg(any(test, feature = "test-support"))]
#[path = "dflash_physical_fixtures.rs"]
pub mod physical_tests;

/// The drafters' exact vocabulary head (`--draft-head exact`) of `rows` rows: 2..=24 rows on the
/// few-row FP32 kernel (one read of the head per 8 rows), others on the pedantic cuBLAS head;
/// CUTEAFD_GLM_HEAD=cublas keeps every row count on cuBLAS. Target logits take
/// [`crate::shared::target_head`] instead.
///
/// # Safety
/// `x` [rows, width] BF16, `weight` [vocab, width] BF16 and `logits` [rows,
/// vocab] FP32 are live device buffers on `stream`'s device; `head` was
/// created for at least `rows` rows of this width and vocabulary.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_head(library: &NativeLibrary, head: &cuteafd_ffi::programs::VocabularyHead<'_>,
    x: *const c_void, weight: *const c_void, logits: *mut f32, rows: usize, width: usize, vocab: usize,
    stream: *mut c_void) -> Result<()> {
    static CUBLAS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let cublas = *CUBLAS.get_or_init(|| std::env::var("CUTEAFD_GLM_HEAD").is_ok_and(|v| v == "cublas"));
    if head_route(DraftHead::Exact, rows, cublas) == HeadRoute::FewRows {
        // SAFETY: the caller's contract.
        return unsafe { library.vocab_head_rows(x, weight, logits, rows, width, vocab, stream) };
    }
    // SAFETY: the caller's contract.
    unsafe { head.launch(x.cast(), weight.cast(), logits, rows as u32, stream) }
}

/// Diagnostic drafter head arithmetic (GLM 5.3 Flash's golden/replay `--draft-head`).
/// Serving uses the shared tensor head independently of this diagnostic selection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum DraftHead {
    /// As the target's head ([`launch_head`]): the few-row FP32 kernel for 2..=24 rows, one read
    /// of the head per 8 rows, and the pedantic FP32 cuBLAS GEMM (CUDA cores) past them.
    #[default]
    Exact,
    /// The few-row FP32 kernel for one draft block (up to 8 rows, one read of the head), and from
    /// [`DRAFT_HEAD_TENSOR_ROWS`] rows a BF16 tensor-core GEMM with FP32 accumulation that reads
    /// the head once for every row count.
    Tensor,
}

/// Rows from which [`DraftHead::Tensor`] takes tensor cores: past one pass of the few-row kernel
/// (two draft blocks and more; DFlash2 and dSpark blocks are 8 rows).
pub const DRAFT_HEAD_TENSOR_ROWS: usize = cuteafd_ffi::VOCAB_HEAD_ROWS_PASS + 1;

/// The kernel a vocabulary head of `rows` rows runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HeadRoute {
    /// `vocab_head_rows`: FP32 products and accumulation, one read of the head per 8 rows.
    FewRows,
    /// cuBLAS with pedantic FP32 accumulation on CUDA cores.
    Pedantic,
    /// cuBLAS BF16 tensor cores with FP32 accumulation.
    TensorCores,
}

/// The route [`launch_head`] (`mode` [`DraftHead::Exact`]) or [`launch_draft_head`] takes for
/// `rows` rows (`cublas`: CUTEAFD_GLM_HEAD=cublas, every exact row count on cuBLAS).
pub fn head_route(mode: DraftHead, rows: usize, cublas: bool) -> HeadRoute {
    if mode == DraftHead::Tensor && rows >= DRAFT_HEAD_TENSOR_ROWS {
        HeadRoute::TensorCores
    } else if !cublas && (2..=cuteafd_ffi::VOCAB_HEAD_ROWS_MAX).contains(&rows) {
        HeadRoute::FewRows
    } else {
        HeadRoute::Pedantic
    }
}

/// A drafter's vocabulary head of `rows` rows under `mode` ([`DraftHead`]); [`DraftHead::Exact`]
/// is [`launch_head`].
///
/// # Safety
/// As [`launch_head`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_draft_head(library: &NativeLibrary, head: &cuteafd_ffi::programs::VocabularyHead<'_>,
    x: *const c_void, weight: *const c_void, logits: *mut f32, rows: usize, width: usize, vocab: usize,
    stream: *mut c_void, mode: DraftHead) -> Result<()> {
    if head_route(mode, rows, false) == HeadRoute::TensorCores {
        // SAFETY: the caller's contract.
        return unsafe { head.launch_tensor_op(x.cast(), weight.cast(), logits, rows as u32, stream) };
    }
    // SAFETY: the caller's contract.
    unsafe { launch_head(library, head, x, weight, logits, rows, width, vocab, stream) }
}

#[cfg(test)]
mod draft_head_tests {
    use super::*;

    /// The exact route is the target's: one row and past 24 rows on pedantic cuBLAS, 2..=24 on
    /// the few-row kernel, everything on cuBLAS under CUTEAFD_GLM_HEAD=cublas.
    #[test]
    fn the_exact_route_is_the_target_heads() {
        for rows in [2, 8, 9, 16, 24] {
            assert_eq!(head_route(DraftHead::Exact, rows, false), HeadRoute::FewRows, "{rows}");
        }
        for rows in [1, 25, 64, 127, 128] {
            assert_eq!(head_route(DraftHead::Exact, rows, false), HeadRoute::Pedantic, "{rows}");
        }
        for rows in [1, 8, 24, 128] {
            assert_eq!(head_route(DraftHead::Exact, rows, true), HeadRoute::Pedantic, "{rows}");
        }
    }

    /// One draft block keeps the exact route (C1 drafts do not change); two blocks and more take
    /// tensor cores, which read the head once for every row count.
    #[test]
    fn tensor_drafts_take_tensor_cores_from_two_draft_blocks() {
        assert_eq!(DRAFT_HEAD_TENSOR_ROWS, 9);
        for rows in 1..DRAFT_HEAD_TENSOR_ROWS {
            for cublas in [false, true] {
                assert_eq!(head_route(DraftHead::Tensor, rows, cublas), head_route(DraftHead::Exact, rows, cublas));
            }
        }
        assert_eq!(head_route(DraftHead::Tensor, 8, false), HeadRoute::FewRows);
        for rows in [9, 16, 24, 25, 32, 64, 127, 128] {
            for cublas in [false, true] {
                assert_eq!(head_route(DraftHead::Tensor, rows, cublas), HeadRoute::TensorCores, "{rows}");
            }
        }
    }
}


pub use cuteafd_loader_plan::draft_physical::{GlmDflashConfig as DflashConfig, RING, TAP_ROWS};

/// Exactly one immutable resident representation of a GEMM.
pub use super::weights::Weight as DraftWeight;

pub struct DraftLayer<'a> {
    input_norm: Dev<'a>,
    post_norm: Dev<'a>,
    body: LayerBody<'a>,
    pub attention: DraftAttention<'a>,
    gate_up: DraftWeight<'a>,
    down: DraftWeight<'a>,
}

/// What surrounds a draft layer's attention and MLP: DFlash2's two-tap grouped
/// dynamic convolutions, or (mtp_dspark) plain pre-norm residual blocks.
enum LayerBody<'a> {
    Dflash { attn_conv: DraftWeight<'a>, attn_base: Dev<'a>, mlp_conv: DraftWeight<'a>, mlp_base: Dev<'a> },
    Plain,
}

/// The drafted rows' head after the target's vocabulary head: DFlash2's top-16
/// candidate selector, or mtp_dspark's soft cap and recurrent Markov head.
pub enum DraftHeadOps<'a> {
    Peer,
    /// The head of the drafter's [`DraftSteps`].
    Steps,
    Selector { projection: DraftWeight<'a>, predecessor: Dev<'a>, successor: Dev<'a> },
    RnnMarkov { softcap: f32, embedding: Dev<'a>, joint_w: Dev<'a>, joint_b: Dev<'a>, output: Dev<'a>,
        norms: Dev<'a>, rank: usize },
}

/// The kernels of a kind that brings its own, in four steps. The drafter keeps what every kind shares: the rings and
/// their pages, the window marks, the staged taps, the block's input rows, the bridge to another card, the landing and
/// the timing. It also keeps the weights its structs have a place for (the FC and its norm, the layers' norms and
/// attention weights, the final norm); a kind's steps hold its programs and what is left of its weights.
///
/// Ling-3.3's drafter is the first user (#1396). DFlash2 and Mistral Large 4's block drafter still run through the arms
/// in this file; each of them has the same four steps.
pub trait DraftSteps<'a> {
    /// What the head leaves beside its tokens.
    fn score(&self) -> cuteafd_core::HeadScore;
    /// Fuse: `fused_norm` rows `0..rows` from the tapped rows `first..first + rows`.
    fn fuse(&self, drafter: &DflashDrafter<'a>, first: usize, rows: usize) -> Result<()>;
    /// Write context: the ring records of layer `layer` for the fused rows `0..rows`. The drafter has staged their ring
    /// rows for this layer in the context's `slots` (I64, -1 writes nothing) and their rotary positions on three axes in
    /// its `context_positions` (I64 `[rows, 3]`).
    fn write_context(&self, drafter: &DflashDrafter<'a>, context: &MlaContext<'a>, layer: usize, rows: usize) -> Result<()>;
    /// What [`Self::layer`] would refuse, before anything of the round is launched.
    fn check_layer(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, layer: usize,
        chunk: &cuteafd_loader_plan::formats::dflash::MlaDraftCacheBatch) -> Result<()>;
    /// One layer over the block rows of `chunk`: from the stream `h` to the stream `h`, attention over ring and block and
    /// the body. The first layer starts from the block's input in `h`; the last one leaves the final norm's rows in `n`.
    fn layer(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, layer: usize,
        chunk: &cuteafd_loader_plan::formats::dflash::MlaDraftCacheBatch) -> Result<()>;
    /// Head: the tokens of `sequences` blocks into the head workspace's `tokens`, from the target's logits in its
    /// `logits`, the rows in `n` and the anchors. Returns the buffer of the scores, one F32 for each token, if
    /// [`Self::score`] has any.
    fn head(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, sequences: usize) -> Result<Option<CuteafdDeviceBuffer>>;
    /// The weights and workspaces the steps hold themselves, by name, for the receipts of the drafter's memory.
    fn owners(&self) -> Vec<(String, &Dev<'a>)>;
}

/// The rotary positions of a context update on three axes: the rows' places in the sequence on every axis, or what the
/// caller gave. In tap-row order from `first`, as the ring rows.
fn rotary_axes(positions: &[i64], first: usize, rows: &[ContextRow], rotary: Option<&[Rotary]>) -> Result<Vec<Rotary>> {
    let mut staged = positions.iter().map(|&at| [at; 3]).collect::<Vec<_>>();
    let Some(rotary) = rotary else { return Ok(staged) };
    ensure!(rotary.len() == rows.len(), "{} rotary positions for {} context rows", rotary.len(), rows.len());
    for (row, at) in rows.iter().zip(rotary) {
        *staged.get_mut(row.tap_row.wrapping_sub(first)).context("rotary position outside the update's tap rows")? = *at;
    }
    Ok(staged)
}

#[allow(dead_code)]
pub enum DraftAttention<'a> {
    Gqa(GqaAttention<'a>),
    Mla(MlaAttention<'a>),
}

impl<'a> DraftAttention<'a> {
    pub fn gqa(&self) -> Result<&GqaAttention<'a>> {
        match self {
            Self::Gqa(attention) => Ok(attention),
            Self::Mla(_) => anyhow::bail!("MLA draft context/forward binding is not installed"),
        }
    }
}

pub struct GqaAttention<'a> {
    /// q | k | v rows; the context update reads the k | v rows.
    qkv: DraftWeight<'a>,
    q_norm: Dev<'a>,
    k_norm: Dev<'a>,
    o: DraftWeight<'a>,
    pub k_ring: Dev<'a>,
    pub v_ring: Dev<'a>,
}

#[allow(dead_code)]
pub struct MlaAttention<'a> {
    /// None for a kind that launches its attention in its [`DraftSteps`].
    program: Option<cuteafd_ffi::mla_draft::MlaDraft<'a>>,
    qkv_a: Dev<'a>, q_norm: Dev<'a>, kv_norm: Dev<'a>,
    q_b: Dev<'a>, uk: Dev<'a>, uv: Dev<'a>, output: Dev<'a>,
    pub fp8_scales: Option<[Dev<'a>; 5]>,
    cache: Dev<'a>, page_table: Dev<'a>,
}

impl<'a> MlaAttention<'a> {
    fn program(&self) -> Result<&cuteafd_ffi::mla_draft::MlaDraft<'a>> {
        self.program.as_ref().context("this drafter launches its attention in its steps")
    }

    fn weights(&self) -> cuteafd_ffi::mla_draft::MlaDraftWeights {
        cuteafd_ffi::mla_draft::MlaDraftWeights { qkv_a: self.qkv_a.buffer,
            q_a_norm: self.q_norm.buffer, kv_a_norm: self.kv_norm.buffer,
            q_b: self.q_b.buffer, uk: self.uk.buffer, uv: self.uv.buffer, output: self.output.buffer,
            fp8_scales: self.fp8_scales.as_ref().map(|scales| cuteafd_ffi::mla_draft::MlaDraftScales {
                qkv_a: scales[0].buffer, q_b: scales[1].buffer, uk: scales[2].buffer,
                uv: scales[3].buffer, output: scales[4].buffer }) }
    }
}

/// Admitted native MLA arenas, consumed into the common executor's owners.
/// This storage has no independent forward/head path and owns no target weights.
#[allow(dead_code)]
pub struct MlaDraftStorage<'a> {
    layout: cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
    buffers: Vec<Dev<'a>>,
}

#[allow(dead_code)]
impl<'a> MlaDraftStorage<'a> {
    /// The caller must first admit `layout.demands(target_gpu)` and validate the
    /// native programs. All native size queries finish before the first allocation.
    pub fn allocate(library: &'a NativeLibrary,
        layout: cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout) -> Result<Self> {
        Self::allocate_with(library, layout,
            &mut |device, name, bytes| super::weights::standalone(library, device, name, bytes))
    }

    pub fn allocate_with(library: &'a NativeLibrary,
        layout: cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
        allocate: &mut super::weights::WeightAllocator<'a, '_>) -> Result<Self> {
        ensure!(library.sm_count()? == layout.sm_count(), "MLA draft layout belongs to another SM count");
        let expected = |name: &str| -> Result<usize> {
            layout.buffers().iter().find(|b| b.name == name).map(|b| b.bytes)
                .with_context(|| format!("MLA draft missing admitted {name}"))
        };
        if layout.has_head() {
            ensure!(expected("head_workspace")? == VOCABULARY_HEAD_WORKSPACE,
                "MLA draft vocabulary workspace disagrees with admission");
        }
        let selector_bytes = layout.selector_workspace_bytes()?;
        if layout.parts().selector_top_k > 0 {
            ensure!(selector_bytes == expected("topk_workspace")?,
                "MLA draft top-k workspace disagrees with admission");
            let drafted = layout.capacity().block_rows - layout.capacity().max_batch_sequences;
            let native_bytes = if layout.kind() == cuteafd_core::coordinator_programs::MlaDraftKind::CausalDflash2 {
                library.dflash_topk_workspace_width(drafted, layout.kind().selector_top_k())?
            } else { library.glm_dflash_topk_workspace(drafted)? };
            ensure!(native_bytes.max(256) == selector_bytes,
                "MLA draft native top-k workspace disagrees with admission");
        }
        if let Some(scratch) = layout.fp8_scratch() {
            let mut bytes = 256;
            for shape in &scratch.shapes {
                let (k, n) = (usize::try_from(shape.k)?, usize::try_from(shape.n)?);
                for mode in 0..=layout.fp8_mode() {
                    let queried = if mode == 0 { library.fp8_w8a16_workspace(scratch.rows, k, n)? }
                        else { library.fp8_linear_workspace(scratch.rows, k, n, i32::from(mode))? };
                    bytes = bytes.max(queried);
                }
            }
            ensure!(bytes == expected("fp8_scratch")?, "MLA draft FP8 workspace disagrees with admission");
        }
        let buffers = Self::recipes(&layout)?.iter().map(|b| {
            if layout.is_immutable_buffer(&b.name) {
                super::weights::checked_allocation(library, &b.name, b.bytes, allocate)
            } else {
                // The recipe states each buffer's kind (MlaDraftBuffer::kind_of).
                DeviceAllocation::new(library, b.bytes, crate::shared::memory::tag(b.kind, &format!("shared/mla-draft/{}", b.name)))
            }
        }).collect::<Result<Vec<_>>>()?;
        Ok(Self { layout, buffers })
    }

    fn recipes(layout: &cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout)
        -> Result<Vec<cuteafd_loader_plan::formats::dflash::MlaDraftBuffer>> {
        let mut recipes = layout.common_device_buffers();
        if layout.context_split() {
            recipes.extend(layout.context_layout()?.buffers[1].iter()
                .filter(|buffer| buffer.name.starts_with("layer.")).cloned());
        }
        Ok(recipes)
    }

    pub fn buffer(&self, name: &str) -> Result<CuteafdDeviceBuffer> {
        let index = Self::recipes(&self.layout)?.iter().position(|b| b.name == name)
            .with_context(|| format!("MLA draft unknown admitted buffer {name}"))?;
        Ok(self.buffers[index].buffer)
    }

    fn into_owners(self) -> Result<AdmittedBuffers<Dev<'a>>> {
        let recipes = Self::recipes(&self.layout)?;
        for (recipe, owner) in recipes.iter().zip(&self.buffers) {
            ensure!(owner.buffer.bytes == recipe.bytes, "MLA draft {} extent differs from admission", recipe.name);
        }
        AdmittedBuffers::new(&recipes, self.buffers)
    }
}

/// Move, never alias or reallocate, each named admitted owner exactly once.
#[allow(dead_code)]
struct AdmittedBuffers<T> {
    owners: HashMap<String, T>,
}

#[allow(dead_code)]
impl<T> AdmittedBuffers<T> {
    fn new(recipes: &[cuteafd_loader_plan::formats::dflash::MlaDraftBuffer], owners: Vec<T>) -> Result<Self> {
        ensure!(recipes.len() == owners.len(), "MLA draft owner count differs from admission");
        let mut named = HashMap::with_capacity(owners.len());
        for (recipe, owner) in recipes.iter().zip(owners) {
            ensure!(!named.contains_key(&recipe.name), "MLA draft duplicate admitted owner {}", recipe.name);
            named.insert(recipe.name.clone(), owner);
        }
        Ok(Self { owners: named })
    }

    fn take(&mut self, name: &str) -> Result<T> {
        self.owners.remove(name).with_context(|| format!("MLA draft owner {name} missing or already consumed"))
    }

    fn finish(self) -> Result<()> {
        ensure!(self.owners.is_empty(), "MLA draft admitted owners were not consumed: {:?}", self.owners.keys());
        Ok(())
    }
}

pub enum DraftContext<'a> {
    Gqa(GqaContext<'a>),
    Mla(MlaContext<'a>),
}

pub struct GqaContext<'a> {
    kv: Dev<'a>,
    slots: Dev<'a>,
    kv_cache: cuteafd_core::WindowedPlaneKvLayout,
    spans: RingSpans,
}

/// The rows of its sequence that a slot's rings have an unbroken run of: the first and the end.
pub type RingSpan = Option<(usize, usize)>;

/// What the rings of each of a drafter's slots hold.
pub struct RingSpans {
    /// Rows of one ring.
    rows: usize,
    spans: RefCell<Vec<RingSpan>>,
}

impl RingSpans {
    pub fn new(slots: usize, rows: usize) -> Self { Self { rows, spans: RefCell::new(vec![None; slots]) } }

    /// The part of the run up to row `len`, for a mark there: `None` if the rings have no row before it, or end earlier.
    pub fn until(&self, slot: usize, len: usize) -> RingSpan {
        let (first, end) = self.spans.borrow()[slot]?;
        let first = first.max(end.saturating_sub(self.rows));
        (first < len && len <= end).then_some((first, len))
    }

    pub fn set(&self, slot: usize, span: RingSpan) { self.spans.borrow_mut()[slot] = span; }

    /// `rows` (slot and position) are about to be written: what the rings hold then, for [`Self::written`]. A row that does
    /// not follow starts a new run. If the update fails, nobody knows what the rings of its slots hold.
    pub fn writing(&self, rows: impl Iterator<Item = (usize, usize)>) -> Vec<RingSpan> {
        let mut spans = self.spans.borrow().clone();
        for (slot, position) in rows {
            let follows = spans[slot].filter(|&(_, end)| end == position);
            spans[slot] = Some((follows.map_or(position, |(first, _)| first), position + 1));
            self.set(slot, None);
        }
        spans
    }

    pub fn written(&self, spans: Vec<RingSpan>) { *self.spans.borrow_mut() = spans; }

    /// `slot` goes on from a mark whose rings hold the rows of `span`; `copy` restores it. If that fails, nobody knows
    /// what the rings hold, so they count as empty until it is done.
    pub fn restore<E>(&self, slot: usize, span: RingSpan, copy: impl FnOnce() -> Result<(), E>) -> Result<(), E> {
        self.set(slot, None);
        copy()?;
        self.set(slot, span);
        Ok(())
    }
}

/// For a family's restore check: `restore` puts what a mark at row `at` has into the rings `planes`, which are zeros before.
/// They then have to be full and those of the request that wrote the mark (`wrote`: its record and its ring bytes, `rows`
/// of them a ring). `record` is what the drafter says of `planes` afterwards.
pub fn restore_into_zeros(copies: &crate::shared::prefix::PrefixCopies<'_>, at: usize, rows: usize, wrote: &(RingSpan, Vec<u8>),
    planes: &[CuteafdDeviceBuffer], restore: impl FnOnce() -> Result<()>, record: impl FnOnce() -> Result<RingSpan>) -> Result<()> {
    // SAFETY: the planes are a live drafter's, whose streams `copies` is fenced against, and `read` drains the copies.
    unsafe { copies.zero(planes)? };
    restore()?;
    check_restored_rings(at, rows, (wrote.0, &wrote.1), (record()?, &copies.read(planes)?))
}

/// Empty rings fail on either side, however equal they are.
fn check_restored_rings(at: usize, rows: usize, wrote: (RingSpan, &[u8]), restored: (RingSpan, &[u8])) -> Result<()> {
    let full = Some((at.saturating_sub(rows), at));
    ensure!(wrote.0 == full, "the drafter's rings at row {at} hold {:?} before the restore, not {full:?}", wrote.0);
    ensure!(restored.0 == full, "the drafter's rings at row {at} hold {:?} after the restore, not {full:?}", restored.0);
    ensure!(wrote.1.iter().any(|&byte| byte != 0), "the drafter's rings at row {at} are zeros");
    ensure!(wrote.1 == restored.1, "the drafter's restored rings at row {at} differ from those the mark was made of");
    Ok(())
}

// Keep exhaustion downcastable across the family adapter's boxed error boundary.
fn box_draft_page_error(error: anyhow::Error) -> cuteafd_engine::prefix::BoxError {
    match error.downcast::<cuteafd_engine::prefix::DraftPageError>() {
        Ok(error) => Box::new(error),
        Err(error) => error.into(),
    }
}

pub struct MlaPagedState {
    pub rings: cuteafd_loader_plan::formats::dflash::MlaDraftCacheState,
    pub pool: cuteafd_engine::prefix::DraftPagePool,
    pub bindings: Vec<Option<cuteafd_engine::prefix::DraftBinding>>,
}

impl MlaPagedState {
    fn new(layout: &cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout) -> Result<Self> {
        use std::hash::{Hash, Hasher};
        let mut identity = std::collections::hash_map::DefaultHasher::new();
        (layout.program().context, layout.target_hidden(), layout.target_vocab(), layout.target_taps(),
            layout.cache_format(), layout.paged_cache().target_tokens, layout.paged_cache().record_bytes).hash(&mut identity);
        for layer in &layout.cache().layers { layer.window().hash(&mut identity); }
        Ok(Self { rings: cuteafd_loader_plan::formats::dflash::MlaDraftCacheState::new(layout.cache().clone())?,
            pool: cuteafd_engine::prefix::DraftPagePool::new(layout.paged_cache().target_tokens,
                layout.capacity().context_slots, layout.program().context, identity.finish())?,
            bindings: vec![None; layout.capacity().context_slots] })
    }

    fn reset(&mut self, slot: usize, origin: usize) -> Result<()> {
        // Validate the ring geometry before dropping the previous request's ownership.
        let mut rings = self.rings.clone();
        rings.reset(slot, origin)?;
        self.discard(slot)?;
        self.bindings[slot] = Some(self.pool.bind(slot, origin)?);
        self.rings = rings;
        Ok(())
    }

    /// The rings of `slot` at a saved frontier `(origin, end)`, validated before any ownership
    /// changes (a restore commits them only after its copies retire).
    fn restored_rings(&self, slot: usize, origin: usize, end: usize)
        -> Result<cuteafd_loader_plan::formats::dflash::MlaDraftCacheState> {
        let mut rings = self.rings.clone();
        rings.restore_frontier(slot, origin, end)?;
        Ok(rings)
    }

    /// A window-ring drafter's slot at the canonical frontier `(0, frontier)`: its rings carry
    /// the saved windows, its (pageless) binding resumes producers at `frontier`.
    fn restore_windows(&mut self, slot: usize, frontier: usize) -> Result<()> {
        let rings = self.restored_rings(slot, 0, frontier)?;
        self.discard(slot)?;
        self.bindings[slot] = Some(self.pool.bind(slot, frontier)?);
        self.rings = rings;
        Ok(())
    }

    fn discard(&mut self, slot: usize) -> Result<()> {
        let binding = self.bindings.get_mut(slot).context("MLA draft slot outside capacity")?.take();
        if let Some(binding) = binding { self.pool.release(binding)?; }
        self.rings.discard(slot)?;
        Ok(())
    }

    fn block_batches(&self, layer: usize,
        requests: &[cuteafd_loader_plan::formats::dflash::MlaDraftCacheRequest],
        reservations: &[cuteafd_engine::prefix::DraftReservation],
        full: bool) -> Result<Vec<cuteafd_loader_plan::formats::dflash::MlaDraftCacheBatch>> {
        let mut batches = self.rings.block_batches(layer, requests)?;
        if !full { return Ok(batches); }
        for batch in &mut batches {
            batch.slots.clear();
            batch.page_table.clear();
            for index in batch.first_sequence..batch.first_sequence + batch.lengths.len() {
                batch.slots.extend(self.pool.destinations(reservations[index])?);
                let pages = self.pool.page_table(reservations[index])?;
                ensure!(pages.len() <= batch.page_table_width, "MLA draft pooled table exceeds context view");
                batch.page_table.extend_from_slice(&pages);
                batch.page_table.resize(batch.page_table.len() + batch.page_table_width - pages.len(), 0);
            }
        }
        Ok(batches)
    }

    fn reserve_proposals(&mut self, layout: &cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
        sequences: &[DraftSeq], block: usize, reservations: &mut Vec<cuteafd_engine::prefix::DraftReservation>) -> Result<()> {
        let mut seen = std::collections::BTreeSet::new();
        for seq in sequences {
            ensure!(seen.insert(seq.slot) && self.rings.frontier(seq.slot)? == (seq.valid_from, seq.position),
                "MLA draft request differs from bound origin/frontier");
        }
        if layout.paged_cache().full_layers > 0 {
            for seq in sequences { reservations.push(self.reserve(seq.slot, seq.position, block)?); }
        }
        Ok(())
    }

    fn reserve(&mut self, slot: usize, start: usize, rows: usize)
        -> Result<cuteafd_engine::prefix::DraftReservation> {
        let binding = self.bindings.get(slot).copied().flatten().context("MLA draft unbound slot")?;
        Ok(self.pool.reserve(binding, start, rows)?)
    }
}

/// A failed enqueue cannot recycle any destinations until the owned stream retires.
struct MlaPageLease<'c, 'a> {
    context: &'c MlaContext<'a>,
    library: &'a NativeLibrary,
    stream: *mut c_void,
    reservations: Vec<cuteafd_engine::prefix::DraftReservation>,
}

impl MlaPageLease<'_, '_> {
    fn commit(mut self) -> Result<()> {
        let mut state = self.context.state.borrow_mut();
        while let Some(&reservation) = self.reservations.last() {
            state.pool.commit(reservation, reservation.end() - reservation.start())?;
            self.reservations.pop();
        }
        Ok(())
    }
}

impl Drop for MlaPageLease<'_, '_> {
    fn drop(&mut self) {
        if self.reservations.is_empty() { return; }
        // SAFETY: this lease retains its destinations on the drafter's live owned stream.
        if unsafe { self.library.cuda_stream_synchronize(self.stream) }
            .and_then(|()| self.context.split.as_ref().map_or(Ok(()), |split| split.drain())).is_err() {
            // Failed retirement deliberately retains ownership: never reuse live storage.
            return;
        }
        let mut state = self.context.state.borrow_mut();
        for reservation in self.reservations.drain(..) {
            let _ = state.pool.commit(reservation, 0);
        }
    }
}

/// Ensures any async H2D/D2H touching `HeadWorkspace::landing` retires on
/// `stream` before `draft_from_rank` returns on an error path, so pinned
/// `landing` bytes are never overwritten or freed while queued DMA reads or
/// writes them. On the normal path, `disarm()` runs immediately after
/// `round.wait(stream)` succeeds (zero steady-state overhead).
struct LandingDmaGuard<'a> {
    library: &'a NativeLibrary,
    stream: *mut c_void,
    armed: bool,
}

impl<'a> LandingDmaGuard<'a> {
    fn new(library: &'a NativeLibrary, stream: *mut c_void) -> Self {
        Self { library, stream, armed: false }
    }
    fn arm(&mut self) { self.armed = true; }
    fn disarm(&mut self) { self.armed = false; }
}

impl Drop for LandingDmaGuard<'_> {
    fn drop(&mut self) {
        if !self.armed { return; }
        // SAFETY: `self.stream` is the drafter's live owned stream and `w.head.landing`
        // stays borrowed until after this guard drops (declared after `slot`).
        if unsafe { self.library.cuda_stream_synchronize(self.stream) }.is_err() {
            self.library.quarantine_module_after_failed_drain();
        }
    }
}

/// Stage packed per-sequence draft offsets into the already-admitted pinned
/// `head.landing` buffer and enqueue an asynchronous H2D copy into dead
/// `head.ids` on `stream` without calling `copy_h2d_ordered` (which would
/// wait on the per-destination event recorded by the step's earlier embedding
/// ID upload and stall the host mid-step).
fn stage_packed_offsets(
    library: &NativeLibrary,
    head: &mut HeadWorkspace<'_>,
    offsets: &[u32],
    stream: *mut c_void,
    landing_guard: &mut LandingDmaGuard<'_>,
) -> Result<()> {
    let offsets_bytes = bytes_of(offsets);
    ensure!(!offsets_bytes.is_empty(), "packed selector offsets cannot be empty");
    ensure!(
        !library.is_quarantined_after_failed_drain(),
        "packed selector offsets upload refused: native library is quarantined"
    );
    ensure!(
        offsets_bytes.len() <= head.ids.buffer.bytes,
        "packed selector offsets ({} B) exceed ids buffer ({} B)",
        offsets_bytes.len(),
        head.ids.buffer.bytes
    );
    ensure!(
        offsets_bytes.len() <= head.landing.buffer.bytes,
        "packed selector offsets ({} B) exceed pinned landing buffer ({} B)",
        offsets_bytes.len(),
        head.landing.buffer.bytes
    );
    head.landing.bytes_mut()[..offsets_bytes.len()].copy_from_slice(offsets_bytes);
    let src = cuteafd_ffi::CuteafdHostBuffer {
        bytes: offsets_bytes.len(),
        ..head.landing.buffer
    };
    landing_guard.arm();
    // SAFETY: `head.landing` is pinned and idle (retired by the prior step's
    // `round.wait(stream)`), stays borrowed/drained through `landing_guard` or
    // this step's `round.wait(stream)`, and precedes the step's D2H into
    // `head.landing` on the same stream; `head.ids` is dead once the initial
    // embedding lookup ran earlier on `stream`.
    unsafe { library.copy_host_buffer_h2d_async(head.ids.buffer, src, offsets_bytes.len(), stream) }
}

pub struct MlaContext<'a> {
    cfg: cuteafd_loader_plan::formats::dflash::MlaDflashConfig,
    layout: cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
    pub state: RefCell<MlaPagedState>,
    split: Option<context_split::ContextOwner<'a>>,
    slots: Dev<'a>,
}

/// Buffers of one draft step for up to `sequences` sequences.
pub struct Workspace<'a> {
    sequences: usize,
    h: Dev<'a>,
    pub n: Dev<'a>,
    dflash: Option<DflashWorkspace<'a>>,
    attention: AttentionWorkspace<'a>,
    delta: Dev<'a>,
    gate_up: Dev<'a>,
    act: Dev<'a>,
    positions: Dev<'a>,
    pub head: Option<HeadWorkspace<'a>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetProjection {
    Bf16,
    Native,
}

impl TargetProjection {
    pub fn from_bf16(bf16: bool) -> Self {
        if bf16 { Self::Bf16 } else { Self::Native }
    }
}

pub struct HeadWorkspace<'a> {
    logits: Dev<'a>, anchors: Dev<'a>, ids: Dev<'a>, tokens: Dev<'a>,
    landing: crate::shared::memory::HostAllocation<'a>,
    head: Option<VocabularyHead<'a>>, _head_workspace: Dev<'a>,
    unary: Option<Dev<'a>>, candidates: Option<Dev<'a>>, projected: Option<Dev<'a>>,
    features: Option<Dev<'a>>, topk_workspace: Option<Dev<'a>>,
}

struct DflashWorkspace<'a> {
    conv: Dev<'a>, dynamic: Dev<'a>,
}

#[allow(dead_code)]
enum AttentionWorkspace<'a> {
    Gqa(GqaWorkspace<'a>),
    Mla(MlaWorkspace<'a>),
}

impl<'a> AttentionWorkspace<'a> {
    fn gqa(&self) -> Result<&GqaWorkspace<'a>> {
        match self {
            Self::Gqa(workspace) => Ok(workspace),
            Self::Mla(_) => anyhow::bail!("MLA draft context/forward binding is not installed"),
        }
    }
}

struct GqaWorkspace<'a> {
    qkv: Dev<'a>, q: Dev<'a>, k: Dev<'a>, v: Dev<'a>, attn: Dev<'a>,
    tables: Dev<'a>, scratch: Dev<'a>,
}

#[allow(dead_code)]
struct MlaWorkspace<'a> {
    query: Dev<'a>, q_residual: Option<Dev<'a>>, attention: Dev<'a>, lse: Dev<'a>,
    scratch: Dev<'a>, lengths: Dev<'a>, query_offsets: Dev<'a>,
    slots: Dev<'a>, positions: Dev<'a>, inverse_frequencies: Dev<'a>,
}

impl MlaWorkspace<'_> {
    #[allow(clippy::too_many_arguments)]
    fn batch(&self, context: &MlaContext<'_>, layer: &MlaAttention<'_>, rows: usize,
        requests: usize, page_table_width: usize, x: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer,
        slots: CuteafdDeviceBuffer, positions: CuteafdDeviceBuffer) -> Result<cuteafd_ffi::mla_draft::MlaDraftBatch> {
        let program = layer.program()?;
        Ok(cuteafd_ffi::mla_draft::MlaDraftBatch { rows, requests, page_table_width,
            cache_pages: layer.cache.buffer.bytes / (64 * program.cache_format().record_bytes()), active_splits: program.splits(),
            rotary_factor: context.cfg.rotary.attention_factor, attention_scale: context.cfg.attention_scale(),
            x, slots, positions, inv_freq: self.inverse_frequencies.buffer, cache: layer.cache.buffer,
            page_table: layer.page_table.buffer, lengths: self.lengths.buffer, query_offsets: self.query_offsets.buffer,
            query: self.query.buffer, q_resid: self.q_residual.as_ref().map_or_else(Default::default, |b| b.buffer),
            attention: self.attention.buffer,
            lse: self.lse.buffer, output, producer_scratch: self.scratch.buffer,
            attention_scratch: self.scratch.buffer, output_scratch: self.scratch.buffer })
    }
}

impl<'a> Workspace<'a> {
    fn head(&self) -> Result<&HeadWorkspace<'a>> {
        self.head.as_ref().context("peer drafter has no selector/head workspace")
    }
    fn head_mut(&mut self) -> Result<&mut HeadWorkspace<'a>> {
        self.head.as_mut().context("peer drafter has no selector/head workspace")
    }
    fn dflash(&self) -> Result<&DflashWorkspace<'a>> {
        self.dflash.as_ref().context("DFlash-only workspace requested by plain drafter")
    }

    fn admitted_mla(library: &'a NativeLibrary, cfg: &DflashConfig, sequences: usize, target_projection: TargetProjection,
        layout: &cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
        owners: &mut AdmittedBuffers<Dev<'a>>) -> Result<Self> {
        let parts = layout.parts();
        let selector = parts.selector_top_k > 0;
        let head = if layout.has_head() {
            let head_workspace = owners.take("head_workspace")?;
            let head = if target_projection == TargetProjection::Bf16 {
                // SAFETY: the admitted head workspace outlives this borrowed native handle.
                Some(unsafe { library.vocabulary_head_rows(head_workspace.buffer.ptr,
                    cfg.hidden as u32, (sequences * cfg.block) as u32, cfg.vocab as u32,
                    cuteafd_ffi::programs::HeadMode::Gemm)? })
            } else { None };
            let landing_bytes = if parts.host_landing { layout.host_owner("host.landing")?.bytes }
                else { sequences * cfg.drafts() * 20 };
            Some(HeadWorkspace { head, _head_workspace: head_workspace, logits: owners.take("logits")?,
                anchors: owners.take("anchors")?, ids: owners.take("ids")?, tokens: owners.take("tokens")?,
                landing: crate::shared::memory::HostAllocation::new(library, landing_bytes, Tag::staging("shared/dflash-landing"))?,
                unary: if selector { Some(owners.take("unary")?) } else { None },
                candidates: if selector { Some(owners.take("candidates")?) } else { None },
                projected: if selector { Some(owners.take("projected")?) } else { None },
                features: if selector { Some(owners.take("features")?) } else { None },
                topk_workspace: if selector { Some(owners.take("topk_workspace")?) } else { None },
            })
        } else { None };
        let dflash = if parts.convolved { Some(DflashWorkspace {
            conv: owners.take("conv")?, dynamic: owners.take("dynamic")?,
        }) } else { None };
        Ok(Self { sequences, dflash,
            h: owners.take("h")?, n: owners.take("n")?, delta: owners.take("delta")?,
            gate_up: owners.take("gate_up")?, act: owners.take("act")?,
            head,
            positions: owners.take("positions")?,
            attention: AttentionWorkspace::Mla(MlaWorkspace {
                query: owners.take("query")?,
                q_residual: if parts.q_residual { Some(owners.take("q_residual")?) } else { None },
                attention: owners.take("attention")?, lse: owners.take("lse")?,
                scratch: owners.take("native_scratch")?, lengths: owners.take("lengths")?,
                query_offsets: owners.take("query_offsets")?, slots: owners.take("native_slots")?,
                positions: owners.take("native_positions")?, inverse_frequencies: owners.take("inverse_frequencies")?,
            }),
        })
    }
}

fn bind_draft_view(buffer: CuteafdDeviceBuffer, view: &cuteafd_loader_plan::formats::dflash::MlaDraftView)
    -> Result<CuteafdDeviceBuffer> {
    draft_view(buffer, view.offset, view.bytes)
        .with_context(|| format!("MLA draft view {} backing {}", view.id, view.backing))
}

fn block_input(w: &Workspace<'_>, view: &cuteafd_loader_plan::formats::dflash::MlaDraftView)
    -> Result<CuteafdDeviceBuffer> {
    let owner = match view.backing.as_str() {
        "n" => w.n.buffer,
        "conv" => w.dflash()?.conv.buffer,
        _ => anyhow::bail!("MLA block view names an unsupported body input"),
    };
    bind_draft_view(owner, view)
}

pub fn draft_view(buffer: CuteafdDeviceBuffer, offset: usize, bytes: usize) -> Result<CuteafdDeviceBuffer> {
    ensure!(offset.checked_add(bytes).is_some_and(|end| end <= buffer.bytes),
        "MLA draft view exceeds admitted owner");
    // Non-owning descriptor; the retained allocation remains responsible for lifetime.
    let address = (buffer.ptr as usize).checked_add(offset).context("MLA draft view address overflow")?;
    ensure!(address.checked_add(bytes).is_some(), "MLA draft view end address overflow");
    Ok(CuteafdDeviceBuffer { ptr: buffer.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..buffer })
}

/// One sequence to draft for: its ring slot, the token at `position` whose
/// target step has not run yet, `position` itself (the context length), and
/// the first position whose context entry the ring holds for this sequence
/// (`context_valid_from`: 0 after a full prefill; a prefix-cache restore at
/// `P` starts the drafter cold at `P`, and ring entries before it belong to
/// the slot's previous sequence).
#[derive(Debug, Clone, Copy)]
pub struct DraftSeq {
    pub slot: usize,
    pub anchor: u32,
    pub position: usize,
    pub valid_from: usize,
}

/// One committed tapped row: its row in the last step's taps, the sequence's
/// ring slot and the row's position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContextRow {
    pub tap_row: usize,
    pub slot: usize,
    pub position: usize,
}

/// Where a row stands for the rotary embedding, on the axes T, H and W, when that is not its place in the sequence:
/// behind a picture a model's positions run ahead of or behind its rows. The place in the sequence (`position` of a
/// [`ContextRow`] or a [`DraftSeq`]) alone decides the ring row; a rotary position never does.
pub type Rotary = [i64; 3];

/// The positions a producer with one rotary axis reads for a context update: the rows' places in the sequence
/// (`positions`, in tap-row order from `first`), or their rotary positions where the caller gives them.
fn rotary_positions(positions: &[i64], first: usize, rows: &[ContextRow], rotary: Option<&[Rotary]>) -> Result<Vec<i64>> {
    let mut staged = positions.to_vec();
    let Some(rotary) = rotary else { return Ok(staged) };
    ensure!(rotary.len() == rows.len(), "{} rotary positions for {} context rows", rotary.len(), rows.len());
    for (row, at) in rows.iter().zip(rotary) {
        ensure!(at[0] == at[1] && at[1] == at[2], "this drafter has one rotary axis, and row {} has {at:?}", row.tap_row);
        *staged.get_mut(row.tap_row.wrapping_sub(first)).context("rotary position outside the update's tap rows")? = at[0];
    }
    Ok(staged)
}

/// A drafter split over two cards stages one set of positions for both halves and has no rotary positions apart from
/// the rows' places: `rotary` (some were given) is refused for it, whichever entry point they came through.
fn refuse_rotary_when_split(split: bool, rotary: bool) -> Result<()> {
    ensure!(!(split && rotary), "a drafter split over two cards takes no rotary positions");
    Ok(())
}

/// Moves the rotary positions of each sequence's block rows by that sequence's shift (`first`: the sequence of
/// the first block in `positions`). Ring rows, page tables and lengths are not touched.
fn shift_block_positions(positions: &mut [i64], first: usize, block: usize, shifts: Option<&[i64]>) -> Result<()> {
    let Some(shifts) = shifts else { return Ok(()) };
    for (sequence, rows) in positions.chunks_mut(block).enumerate() {
        let shift = *shifts.get(first + sequence).context("a block without a rotary shift")?;
        for position in rows {
            *position = position.checked_add(shift).filter(|&at| at >= 0).context("rotary shift leaves the positions")?;
        }
    }
    Ok(())
}

pub struct MlaContextUpdate {
    first: usize,
    positions: Vec<i64>,
    slots: Vec<Vec<i64>>,
    pub next: cuteafd_loader_plan::formats::dflash::MlaDraftCacheState,
}

impl MlaContextUpdate {
    pub fn checked_paged(state: &mut MlaPagedState,
        layout: &cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout, rows: &[ContextRow])
        -> Result<(Self, Vec<cuteafd_engine::prefix::DraftReservation>)> {
        let mut plan = Self::checked(&state.rings, layout.cache().layers.len(), rows)?;
        // Window rings own every destination; only full-context layers consume pooled pages.
        if layout.paged_cache().full_layers == 0 { return Ok((plan, Vec::new())); }
        let mut reservations = Vec::new();
        let result = (|| -> Result<()> {
            let mut grouped = std::collections::BTreeMap::<usize, Vec<&ContextRow>>::new();
            for row in rows { grouped.entry(row.slot).or_default().push(row); }
            for (slot, mut group) in grouped {
                group.sort_unstable_by_key(|r| r.position);
                let start = state.rings.frontier(slot)?.1;
                let finish = group[0].position + group.len();
                let reservation = state.reserve(slot, start, finish - start)?;
                reservations.push(reservation);
                let physical = state.pool.destinations(reservation)?;
                for (layer, destinations) in plan.slots.iter_mut().enumerate() {
                    if layout.cache().layers[layer].window().is_some() { continue; }
                    for (row, &physical) in group.iter().zip(&physical) {
                        destinations[row.tap_row - plan.first] = physical;
                    }
                }
            }
            Ok(())
        })();
        if let Err(error) = result {
            for reservation in reservations { state.pool.commit(reservation, 0)?; }
            return Err(error);
        }
        Ok((plan, reservations))
    }

    fn checked(state: &cuteafd_loader_plan::formats::dflash::MlaDraftCacheState,
        layers: usize, rows: &[ContextRow]) -> Result<Self> {
        ensure!(!rows.is_empty(), "MLA draft empty context update");
        let first = rows.iter().map(|r| r.tap_row).min().unwrap();
        let last = rows.iter().map(|r| r.tap_row).max().unwrap();
        ensure!(last < TAP_ROWS, "MLA draft tap row {last} past {TAP_ROWS}");
        let mut positions = vec![0; last - first + 1];
        let mut seen = std::collections::BTreeSet::new();
        let mut grouped = std::collections::BTreeMap::<usize, Vec<&ContextRow>>::new();
        for row in rows {
            ensure!(seen.insert(row.tap_row), "MLA draft duplicate tap row {}", row.tap_row);
            positions[row.tap_row - first] = i64::try_from(row.position)?;
            grouped.entry(row.slot).or_default().push(row);
        }
        let mut slots = vec![vec![-1; positions.len()]; layers];
        let mut next = state.clone();
        for (slot, mut group) in grouped {
            group.sort_unstable_by_key(|r| r.position);
            let start = group[0].position;
            ensure!(group.iter().enumerate().all(|(i, row)| start.checked_add(i) == Some(row.position)),
                "MLA draft context rows are not a contiguous append");
            for (layer, destinations) in slots.iter_mut().enumerate() {
                let physical = state.context_rows(layer, slot, start, group.len())?;
                for (row, physical) in group.iter().zip(physical) { destinations[row.tap_row - first] = physical; }
            }
            next.commit_context(slot, start, group.len())?;
        }
        Ok(Self { first, positions, slots, next })
    }
}

/// The drafted tokens after one anchor and the selector's per-token
/// diagnostic features (margin, best probability, entropy, rank among the 16).
/// The policy scores are either selector probability or a trained head score,
/// as declared by the drafter's `HeadScore`.
#[derive(Debug, Clone, Default)]
pub struct Draft {
    pub tokens: Vec<u32>,
    pub features: Vec<[f32; 4]>,
    pub confidence: Vec<f32>,
}

/// A drafter computes whole blocks. With an `end` of the context it can draft only for sequences that have a block's rows
/// left before it: `draft` gets those and their places in `sequences`, the others get an empty draft and go on without.
/// They are taken out here, before there is a batch, because a drafter that finds one in its batch refuses all of it.
pub(super) fn draft_whole_blocks(sequences: &[DraftSeq], block: usize, end: Option<usize>,
    draft: impl FnOnce(&[DraftSeq], &[usize]) -> Result<Vec<Draft>>) -> Result<Vec<Draft>> {
    let fits = |seq: &DraftSeq| end.is_none_or(|end| seq.position.checked_add(block).is_some_and(|last| last <= end));
    let (places, kept): (Vec<usize>, Vec<DraftSeq>) = sequences.iter().copied().enumerate().filter(|(_, seq)| fits(seq)).unzip();
    let mut all = vec![Draft::default(); sequences.len()];
    if kept.is_empty() && !sequences.is_empty() { return Ok(all); }
    let drafts = draft(&kept, &places)?;
    ensure!(drafts.len() == kept.len(), "{} drafts for {} sequences", drafts.len(), kept.len());
    for (place, draft) in places.into_iter().zip(drafts) { all[place] = draft; }
    Ok(all)
}

/// The part of `values` for the sequences at `places`; `values` holds equally much for each of `sequences` in order.
pub(super) fn values_at<T: Copy>(values: &[T], sequences: usize, places: &[usize]) -> Result<Vec<T>> {
    ensure!(sequences > 0 && values.len() % sequences == 0, "{} values for {sequences} sequences", values.len());
    let each = values.len() / sequences;
    Ok(places.iter().flat_map(|&place| &values[place * each..][..each]).copied().collect())
}

/// FP32 logits `[rows, vocab]` of BF16 rows `[rows, hidden]` on a stream: `(x, logits, rows, stream)`.
pub type HeadLaunch<'h> = Box<dyn Fn(*const c_void, *mut f32, usize, *mut c_void) -> Result<()> + 'h>;

/// Populate BF16 draft input rows on the supplied stream. A remote target
/// gathers on its own device and lands the rows before this stream consumes them.
/// The callback retains every source/transport buffer until the queued copy completes.
pub type InputLaunch<'h> = dyn Fn(&[u32], CuteafdDeviceBuffer, *mut c_void) -> Result<()> + 'h;

/// The target's vocabulary head a draft step borrows: its only resident copy,
/// never duplicated or repacked by the drafter.
pub enum TargetHead<'h> {
    /// The target's checkpoint BF16 `[vocab, hidden]`.
    Bf16(&'h Dev<'h>),
    /// A scoped borrow from a device-aware target owner, retained through the draft drain.
    Bf16Buffer(&'h CuteafdDeviceBuffer),
    /// A target-owned launcher over another representation (GLM 5.3 Flash's
    /// FP8-only head in 16-row spans); the drafter's head workspace is unused.
    Launch(HeadLaunch<'h>),
}

/// A resolved [`TargetHead`] inside a draft step.
enum HeadCall<'h> {
    Bf16(*const c_void),
    Launch(&'h HeadLaunch<'h>),
}

fn draft_input_ids(sequences: &[DraftSeq], mask_token: u32, block: usize) -> Vec<u32> {
    sequences.iter().flat_map(|seq| std::iter::once(seq.anchor)
        .chain(std::iter::repeat_n(mask_token, block - 1))).collect()
}

/// Where a draft step's input rows come from.
#[derive(Clone, Copy)]
enum DraftInput<'r, 'e> {
    /// The anchors' embedding rows (host BF16); the mask rows are the drafter's own copy.
    Rows(&'r [u8]),
    /// Gathered on the device from the target's embedding table by token id.
    Table(&'r TokenEmbedding<'e>),
    /// Gathered directly from a target-owned device BF16 embedding table without
    /// applying an input norm (Muse-Glimmer DFlash-2 embeds raw token rows).
    RawTable(CuteafdDeviceBuffer),
    NormalizedTable { table: CuteafdDeviceBuffer, norm: CuteafdDeviceBuffer, eps: f32 },
    /// A device-ordered gather/transport bridge owned by the target.
    Launch(&'r InputLaunch<'r>),
}

#[cfg(any(test, feature = "test-support"))]
#[derive(Debug, PartialEq, Eq)]
pub struct MlaReadback {
    pub frontier: (usize, usize),
    pub layers: Vec<Vec<u8>>,
    pub window_owners: Vec<Vec<u8>>,
    pub taps: Vec<u8>,
}

pub struct DflashDrafter<'a> {
    pub library: &'a NativeLibrary,
    timing: crate::shared::draft::timing::DraftTiming<'a>,
    pub cfg: DflashConfig,
    valid_vocab: usize,
    stream: *mut c_void,
    /// The draft round's host wait (`--host-wait`).
    round: std::cell::RefCell<crate::shared::memory::BlockingWait<'a>>,
    /// Ring slots (sequences with a drafter context).
    pub slots: usize,
    max_sequences: usize,
    fc: DraftWeight<'a>,
    projections: cuteafd_ffi::draft_projection::DraftProjections<'a>,
    nvfp4_linear: Option<cuteafd_ffi::nvfp4_w4a16_linear::Nvfp4W4a16Linear<'a>>,
    context_fc: Option<cuteafd_ffi::mla_draft::Ml4ContextProjection<'a>>,
    physical: Option<cuteafd_loader_plan::draft_physical::GlmDflashPhysicalLayout>,
    pub head_split: Option<GqaHeadSplit<'a,DflashDrafter<'a>>>,
    hidden_norm: Dev<'a>,
    norm: Dev<'a>,
    pub head_ops: DraftHeadOps<'a>,
    /// The kernels of a kind that brings its own; None for the kinds that run through the arms in this file.
    steps: Option<Box<dyn DraftSteps<'a> + 'a>>,
    pub layers: Vec<DraftLayer<'a>>,
    /// [TAP_ROWS, taps * hidden] BF16: the last step's tapped rows.
    pub taps: Dev<'a>,
    /// Context update scratch: [TAP_ROWS, hidden] twice, [TAP_ROWS, 2 kv] and the tables.
    fused: Dev<'a>,
    fused_norm: Dev<'a>,
    context_positions: Dev<'a>,
    pub context: DraftContext<'a>,
    /// The mask token's embedding row.
    mask_row: Vec<u8>,
    /// Position-specific mask rows [block - 1, hidden] BF16 (mtp_dspark); None
    /// for drafters with one mask token.
    mask_rows: Option<Dev<'a>>,
    /// The recurrent Markov head's workspace (mtp_dspark).
    markov_workspace: Option<Dev<'a>>,
    target_projection: TargetProjection,
    pub workspace: RefCell<Option<Workspace<'a>>>,
    startup_primed: Cell<bool>,
    /// The speculation trace is open: serving rounds also land the selector
    /// features for the trace (diagnostic only; no decision reads them).
    trace_features: Cell<bool>,
    policy_scores: Cell<bool>,
    representation: GlmDraftRepresentation,
    fp8_workspace: Option<Dev<'a>>,
    /// How the borrowed BF16 head runs past one draft block ([`DraftHead`]; GLM 5.3
    /// Flash's --draft-head). [`DraftHead::Exact`] unless the target sets it.
    head_mode: Cell<DraftHead>,
    /// How the FP8 GEMMs run (GLM 5.3 Flash's --draft-linear), and the latest mode the FP8
    /// scratch was admitted for.
    fp8_rows: Cell<fp8_linear::Fp8Rows>,
    fp8_admitted: fp8_linear::Fp8Rows,
}


fn at(dev: &Dev<'_>, bytes: usize) -> *mut c_void {
    // SAFETY: callers stay inside the allocation.
    unsafe { dev.buffer.ptr.cast::<u8>().add(bytes) }.cast()
}

fn bytes_of<T: Copy>(values: &[T]) -> &[u8] {
    // SAFETY: plain-old-data slices viewed as bytes for host->device copies.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

struct Checkpoint {
    data: Vec<u8>,
    tensors: HashMap<String, SafetensorsTensorMetadata>,
}

/// Reads the drafter's safetensors file on a thread (while the target loads).
pub fn prefetch(snapshot: &Path) -> std::thread::JoinHandle<std::io::Result<Vec<u8>>> {
    let path = snapshot.join("model.safetensors");
    std::thread::spawn(move || {
        tracing::info!("drafter checkpoint read started");
        let started = std::time::Instant::now();
        let result = std::fs::read(path);
        let seconds = started.elapsed().as_secs_f64();
        let bytes = result.as_ref().map_or(0, Vec::len);
        tracing::info!(bytes, elapsed_ms = seconds * 1000.0,
            gb_per_second = bytes as f64 / seconds.max(f64::MIN_POSITIVE) / 1e9,
            success = result.is_ok(), "drafter checkpoint read finished");
        result
    })
}

impl Checkpoint {
    fn bytes(&self, name: &str, shape: &[usize]) -> Result<&[u8]> {
        let t = self.tensors.get(name).with_context(|| format!("DFlash2 checkpoint has no {name}"))?;
        ensure!(t.dtype == DType::Bf16, "{name}: DFlash2 weights must be BF16, found {:?}", t.dtype);
        let bytes = shape.iter().try_fold(2usize, |n, &d| n.checked_mul(d))
            .with_context(|| format!("{name}: BF16 tensor byte count overflow"))?;
        ensure!(t.shape == shape && usize::try_from(t.byte_length)? == bytes,
            "{name}: shape {:?}, expected BF16 {shape:?}", t.shape);
        let first = usize::try_from(t.byte_offset)?;
        let end = first.checked_add(bytes).with_context(|| format!("{name}: tensor range overflow"))?;
        let range = first..end;
        self.data.get(range).with_context(|| format!("{name} lies past the file"))
    }

    fn loaded(&self, name: &str) -> Result<cuteafd_loader_io::LoadedTensor> {
        let t = self.tensors.get(name).with_context(|| format!("DFlash2 checkpoint has no {name}"))?;
        Ok(cuteafd_loader_io::LoadedTensor {
            info: cuteafd_core::TensorInfo { name: name.into(), file: "model.safetensors".into(),
                dtype: t.dtype.clone(), shape: t.shape.clone(), byte_offset: t.byte_offset, byte_length: t.byte_length,
                role: cuteafd_core::TensorRole::Other, layer_id: None, expert_id: None,
                is_quantization_metadata: false },
            source_path: "model.safetensors".into(), bytes: self.bytes(name, &t.shape)?.to_vec(),
            elapsed_micros: 0, sha256: String::new(),
        })
    }

    /// Validate every owned tensor before the first drafter device allocation.
    /// Native FP8 checkpoint input needs a direct fragment packer/exporter;
    /// the BF16 convenience quantizer does not implicitly widen those values.
    fn validate(&self, cfg: &DflashConfig) -> Result<()> {
        for (name, shape) in cfg.tensor_shapes() {
            self.bytes(&name, &shape)?;
        }
        Ok(())
    }
}

/// Header-only admission before native modules or target/drafter allocation.
pub fn check_checkpoint(snapshot: &Path, fp8: Option<bool>, context_slots: Option<usize>,
    max_batch_sequences: usize) -> Result<()> {
    let raw: serde_json::Value = serde_json::from_slice(&std::fs::read(snapshot.join("config.json"))?)?;
    let cfg = DflashConfig::from_value(&raw)?;
    let mode = GlmDraftRepresentation::resolve_from_config(&raw, fp8)?;
    let capacity = GlmDraftCapacity::new(context_slots.unwrap_or(20.max(max_batch_sequences)),
        max_batch_sequences, cfg.block)?;
    cfg.runtime_layout(mode, capacity)?;
    cuteafd_loader_plan::draft_physical::validate_gqa_checkpoint_headers(snapshot, &cfg, mode)
}

/// Admit the target's single resident BF16 head or native trellis launcher before allocation.
pub fn check_snapshot_target_head(snapshot: &Path, head_stem: &str, hidden: usize, vocab: usize,
    explicit_fp8_head: bool) -> Result<()> {
    let prefix = format!("{head_stem}.");
    let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open_for_role(snapshot, "DFlash target head",
        |name| name.starts_with(&prefix))?;
    check_checkpoint_target_head(&checkpoint, head_stem, hidden, vocab, explicit_fp8_head)
}

pub fn check_view_target_head(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
    head_stem: &str, hidden: usize, vocab: usize, explicit_fp8_head: bool) -> Result<()> {
    let prefix = format!("{head_stem}.");
    let checkpoint = cuteafd_loader_placement::plan::Checkpoint::open_view_for_role(view, "DFlash selected target head",
        |name| name.starts_with(&prefix))?;
    check_checkpoint_target_head(&checkpoint, head_stem, hidden, vocab, explicit_fp8_head)
}

fn check_checkpoint_target_head(checkpoint: &cuteafd_loader_placement::plan::Checkpoint, head_stem: &str,
    hidden: usize, vocab: usize, explicit_fp8_head: bool) -> Result<()> {
    use cuteafd_loader_placement::{formats::trellis_core::read_projections, formats::trellis_core::CoreContract, formats::trellis_core::CoreSplit};
    use std::collections::BTreeMap;
    ensure!(!head_stem.is_empty(), "DFlash target head stem must be explicit");
    let prefix = format!("{head_stem}.");
    let weight = format!("{prefix}weight");
    let expected = BTreeMap::from([(weight.clone(), vec![vocab, hidden])]);
    let family = cuteafd_loader::plan::family_registry::detect(checkpoint)
        .context("DFlash target head has no recognized checkpoint family")?;
    let native = read_projections(&checkpoint, &expected, |name| name.starts_with(&prefix),
        |stem| (stem == head_stem).then_some(CoreContract {
            family: family.id(), widths: family.native_head_widths(),
            split: CoreSplit::Whole, view_varying: true, padded_outputs: false,
        }))?;
    if native.contains_key(head_stem) {
        ensure!(!explicit_fp8_head, "{head_stem}: --fp8-head cannot replace the shared native trellis target head");
        return Ok(());
    }
    ensure!(!checkpoint.tensor_names().any(|name| name.starts_with(&prefix) && name != weight),
        "DFlash target {head_stem} has incomplete or unsupported native storage");
    let head = checkpoint.tensors.iter().find(|t| t.meta.name == weight)
        .with_context(|| format!("DFlash target checkpoint has no supported {head_stem}"))?;
    check_target_bf16_head(&head.meta, hidden, vocab, explicit_fp8_head)
}

pub fn check_target_bf16_head(t: &SafetensorsTensorMetadata, hidden: usize, vocab: usize,
    explicit_fp8_head: bool) -> Result<()> {
    ensure!(!explicit_fp8_head,
        "{}: --fp8-head with this DFlash target is unsupported: its head has no shared FP8 launcher; \
         retaining a BF16 head beside an FP8 target copy is not supported", t.name);
    check_target_head_source(t, hidden, vocab)
}

/// The checkpoint head the target loads (BF16, or quantized from it to the
/// target's one FP8 head) and the drafter borrows: BF16 `[vocab, hidden]`.
pub fn check_target_head_source(t: &SafetensorsTensorMetadata, hidden: usize, vocab: usize) -> Result<()> {
    ensure!(t.dtype == DType::Bf16,
        "{}: shared DFlash head requires checkpoint BF16, found {:?}; add a source-native compact \
         target/drafter head consumer instead of widening or copying the checkpoint", t.name, t.dtype);
    let bytes = vocab.checked_mul(hidden).and_then(|n| n.checked_mul(2))
        .context("DFlash borrowed BF16 head byte count overflow")?;
    ensure!(t.shape == [vocab, hidden] && t.byte_length == bytes as u64,
        "{}: shared BF16 head shape {:?}/{} bytes, expected [{vocab}, {hidden}]/{bytes} bytes",
        t.name, t.shape, t.byte_length);
    Ok(())
}

impl<'a> DflashDrafter<'a> {
    pub fn is_head_split(&self) -> bool { self.head_split.is_some() }

    fn load_projections(programs: &'a cuteafd_ffi::programs::Programs<'a>, cfg: &DflashConfig,
        representation: GlmDraftRepresentation, mla: bool, ml4: bool, sequences: usize)
        -> Result<cuteafd_ffi::draft_projection::DraftProjections<'a>> {
        let h = cfg.hidden;
        let mut shapes = Vec::new();
        match representation {
            GlmDraftRepresentation::Bf16Only => {
                if !mla && !ml4 {
                    shapes.extend(cfg.projection_shapes());
                } else {
                    shapes.extend([(h, 2 * cfg.intermediate), (cfg.intermediate, h)]);
                    if !ml4 {
                        shapes.extend([(h * cfg.taps.len(), h), (h, cfg.conv_width()), (h, cfg.rank)]);
                    }
                }
            }
            GlmDraftRepresentation::Fp8Only => {}
            GlmDraftRepresentation::Nvfp4W4a16 => {
                ensure!(!mla && !ml4, "NVFP4 W4A16 drafter requires standard GQA DFlash2");
                shapes.extend(cfg.bf16_projection_shapes(representation));
            }
        }
        Ok(cuteafd_ffi::draft_projection::DraftProjections::load(programs, &shapes,
            cuteafd_ffi::draft_projection::batch_rows(TAP_ROWS, cfg.block, sequences,
                programs.capacities().decode_rows.unwrap_or(0)))?)
    }

    fn load_nvfp4_linear(programs: &'a cuteafd_ffi::programs::Programs<'a>, cfg: &DflashConfig,
        representation: GlmDraftRepresentation, mla: bool, ml4: bool, sequences: usize)
        -> Result<Option<cuteafd_ffi::nvfp4_w4a16_linear::Nvfp4W4a16Linear<'a>>> {
        if representation != GlmDraftRepresentation::Nvfp4W4a16 {
            return Ok(None);
        }
        ensure!(!mla && !ml4, "NVFP4 W4A16 drafter requires standard GQA DFlash2");
        let max_rows = cuteafd_ffi::draft_projection::batch_rows(
            TAP_ROWS,
            cfg.block,
            sequences,
            programs.capacities().decode_rows.unwrap_or(0),
        );
        Ok(Some(cuteafd_ffi::nvfp4_w4a16_linear::Nvfp4W4a16Linear::load(programs, max_rows)?))
    }

    /// Whether NVFP4 W4A16 body projections have their zero-waste `*_live` twin bound
    /// (including peer rank when head-split for TP2).
    pub fn has_nvfp4_live(&self) -> bool {
        self.nvfp4_linear.as_ref().is_some_and(|p| p.has_live())
            && self.head_split.as_ref().is_none_or(|split| split.peer.has_nvfp4_live())
    }

    /// Bind `nvfp4_w4a16_linear_bf16_live` on demand for bucketed draft CUDA graphs
    /// (propagating to peer rank when head-split for TP2).
    pub fn bind_nvfp4_live(&mut self, programs: &'a cuteafd_ffi::programs::Programs<'a>) -> Result<()> {
        if let Some(linear) = &mut self.nvfp4_linear {
            linear.bind_live(programs)?;
        }
        if let Some(split) = &mut self.head_split {
            split.peer.bind_nvfp4_live(programs)?;
        }
        Ok(())
    }

    /// The keyed selector prior (`family/dflash2/numerics`), or the generic
    /// GLM-5.3 fit when the drafter ships none for this key.
    /// Drafts carry no per-token evidence (mtp_dspark's Markov head): the
    /// draft policy uses the pooled request-history prior.
    pub fn token_only(&self) -> bool { matches!(self.head_ops, DraftHeadOps::RnnMarkov { .. }) }

    pub fn max_batch_sequences(&self) -> usize { self.max_sequences }
    /// Loads the drafter's weights from `file` (its safetensors bytes, see
    /// [`prefetch`]) and allocates `slots` ring contexts; draft steps take up
    /// to `max_sequences` sequences. `mask_row` is the target embedding of
    /// the mask token. `fp8_rows` is how the FP8 GEMMs run (their scratch serves
    /// it and the modes before it, see [`Self::set_draft_linear`]).
    #[allow(clippy::too_many_arguments)]
    pub fn load(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection, snapshot: &Path, file: Vec<u8>, stream: *mut c_void, slots: usize,
        max_sequences: usize, mask_row: Vec<u8>, row_window: bool, representation: GlmDraftRepresentation,
        scales: fp8_linear::Fp8Scales, fp8_rows: fp8_linear::Fp8Rows, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>) -> Result<Self> {
        Self::load_with(library, programs, target_projection, snapshot, file, stream, slots, max_sequences, mask_row,
            row_window, representation, scales, fp8_rows, kv_cache,
            |device, name, bytes| super::weights::standalone(library, device, name, bytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        snapshot: &Path, file: Vec<u8>, stream: *mut c_void, slots: usize, max_sequences: usize,
        mask_row: Vec<u8>, row_window: bool, representation: GlmDraftRepresentation,
        scales: fp8_linear::Fp8Scales, fp8_rows: fp8_linear::Fp8Rows,
        kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        let config = DflashConfig::read(snapshot)?;
        Self::load_with_config(library, programs, target_projection, snapshot, &config, file, stream, slots,
            max_sequences, mask_row, row_window, representation, scales, fp8_rows, kv_cache, allocate)
    }

    /// A caller that already selected its programs and owner budget from this config
    /// must not reload config.json when installing the actual executor.
    #[allow(clippy::too_many_arguments)]
    pub fn load_with_config(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>,
        target_projection: TargetProjection, snapshot: &Path, config: &DflashConfig, file: Vec<u8>,
        stream: *mut c_void, slots: usize, max_sequences: usize, mask_row: Vec<u8>, row_window: bool,
        representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales, fp8_rows: fp8_linear::Fp8Rows,
        kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        mut allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        Self::load_rank(library, programs, target_projection, snapshot, config, Some(Rc::new(file)), stream,
            slots, max_sequences, mask_row, row_window, representation, scales, fp8_rows, kv_cache.into(), 0, 1, &mut allocate)
    }

    /// Header-only requests use the same immutable-weight traversal as `load_with`.
    /// `devices` are physical exchange devices; logical selector rank zero follows the head.
    pub fn arena_requests(snapshot: &Path, representation: GlmDraftRepresentation,
        devices: &[i32], head_rank: usize) -> Result<std::collections::BTreeMap<i32, Vec<(String, usize)>>> {
        ensure!(matches!(devices.len(), 1 | 2) && head_rank < devices.len()
            && devices.iter().all(|&id| id >= 0)
            && (devices.len() == 1 || devices[0] != devices[1]), "invalid DFlash arena devices/head rank");
        let mut requests = std::collections::BTreeMap::new();
        for rank in 0..devices.len() {
            let exchange_rank = if rank == 0 { head_rank } else { 1 - head_rank };
            requests.insert(devices[exchange_rank],
                super::weights::gqa_arena_requests(snapshot, representation, rank, devices.len())?);
        }
        Ok(requests)
    }

    /// Shared header-only MLA requests; all immutable weights live on the head
    /// device even when the mutable context cache is split across two devices.
    pub fn mla_arena_requests(snapshot: &Path, representation: GlmDraftRepresentation,
        device: i32) -> Result<std::collections::BTreeMap<i32, Vec<(String, usize)>>> {
        ensure!(device >= 0, "invalid MLA DFlash arena device");
        Ok(std::collections::BTreeMap::from([(device,
            super::weights::mla_arena_requests(snapshot, representation)?)]))
    }

    /// Reuses the target's peer exchange and cooperative streams; no extra transport owners.
    #[allow(clippy::too_many_arguments)]
    pub fn load_tp2(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        snapshot: &Path, file: Vec<u8>, slots: usize, max_sequences: usize, mask_row: Vec<u8>,
        row_window: bool, representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        exchange: Rc<PeerExchange<'a>>) -> Result<Self> {
        Self::load_tp2_on(library, programs, target_projection, snapshot, file, slots, max_sequences, mask_row,
            row_window, representation, scales, fp8_rows, kv_cache, exchange, 0)
    }

    /// The target head may live on either exchange rank; keep its selector local.
    #[allow(clippy::too_many_arguments)]
    pub fn load_tp2_on(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        snapshot: &Path, file: Vec<u8>, slots: usize, max_sequences: usize, mask_row: Vec<u8>,
        row_window: bool, representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        exchange: Rc<PeerExchange<'a>>, head_rank: usize) -> Result<Self> {
        Self::load_tp2_on_with(library, programs, target_projection, snapshot, file, slots, max_sequences, mask_row,
            row_window, representation, scales, fp8_rows, kv_cache, exchange, head_rank,
            |device, name, bytes| super::weights::standalone(library, device, name, bytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_tp2_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        snapshot: &Path, file: Vec<u8>, slots: usize, max_sequences: usize, mask_row: Vec<u8>,
        row_window: bool, representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        exchange: Rc<PeerExchange<'a>>,
        allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        Self::load_tp2_on_with(library, programs, target_projection, snapshot, file, slots, max_sequences, mask_row,
            row_window, representation, scales, fp8_rows, kv_cache, exchange, 0, allocate)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_tp2_on_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        snapshot: &Path, file: Vec<u8>, slots: usize, max_sequences: usize, mask_row: Vec<u8>,
        row_window: bool, representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, kv_cache: impl Into<cuteafd_core::WindowedPlaneKvLayout>,
        exchange: Rc<PeerExchange<'a>>, head_rank: usize,
        mut allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        let kv_cache = kv_cache.into();
        ensure!(head_rank < 2 && library.cuda_get_device()? == exchange.device(head_rank),
            "invalid DFlash head rank or current device");
        let config = DflashConfig::read(snapshot)?;
        let file = Rc::new(file);
        let mut lead = Self::load_rank(library, programs, target_projection, snapshot, &config, Some(file.clone()), exchange.stream(head_rank), slots,
            max_sequences, mask_row.clone(), row_window, representation, scales, fp8_rows, kv_cache, 0, 2, &mut allocate)?;
        let device = Device { library, id: exchange.device(1 - head_rank) };
        let peer = device.own(|| Self::load_rank(library, programs, target_projection, snapshot, &config, Some(file), exchange.stream(1 - head_rank), slots,
            max_sequences, mask_row, row_window, representation, scales, fp8_rows, kv_cache, 1, 2, &mut allocate).map(Box::new))?;
        let bytes = max_sequences * lead.cfg.block * lead.cfg.hidden * 2;
        lead.head_split = Some(GqaHeadSplit::new(peer,exchange,head_rank,bytes,
            [Tag::drafter_workspace("shared/dflash-reduce"),Tag::transport("shared/dflash-reduce")])?);
        Ok(lead)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_rank(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection, snapshot: &Path,
        config: &DflashConfig, file: Option<Rc<Vec<u8>>>, stream: *mut c_void, slots: usize, max_sequences: usize, mask_row: Vec<u8>,
        row_window: bool, representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, kv_cache: cuteafd_core::WindowedPlaneKvLayout,
        rank: usize, ranks: usize, allocate: &mut super::weights::WeightAllocator<'a, '_>) -> Result<Self> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("drafter");
        let source_cfg = DflashConfig { row_window, ..config.clone() };
        if target_projection == TargetProjection::Bf16 {
            source_cfg.require_bf16_head_supported()?;
        }
        let cfg = source_cfg.for_tp(ranks)?;
        let projections = Self::load_projections(programs, &cfg, representation, false, false, max_sequences)?;
        let nvfp4_linear = Self::load_nvfp4_linear(programs, &cfg, representation, false, false, max_sequences)?;
        let capacity = GlmDraftCapacity::new(slots, max_sequences, cfg.block)?;
        let layout = cfg.runtime_layout(representation, capacity)?;
        let physical = cuteafd_loader_plan::draft_physical::GlmDflashPhysicalLayout::read_tp_with_config(
            snapshot, &source_cfg, representation, capacity, library.sm_count()?, fp8_rows.code() as u8, kv_cache, rank, ranks)?;
        tracing::info!(rank, ranks, resident_bytes = physical.owners().iter()
            .map(|owner| owner.bytes).sum::<u64>(), resident_weight_bytes = physical.resident_weights().0,
            kv_cache = kv_cache.label(), "DFlash shared readiness inventory");
        ensure!(mask_row.len() == cfg.hidden * 2, "DFlash BF16 mask row has wrong hidden width");
        let checkpoint = match file {
            Some(file) => super::weights::Load::with_shared_prefetched_file(library, &snapshot.join("model.safetensors"), file)?,
            None => super::weights::Load::open(library, snapshot)?,
        }.with_allocator(allocate);
        checkpoint.validate_gqa(&source_cfg, representation)?;
        let zeroed = |id: &str, tag: Tag| -> Result<Dev<'a>> {
            let allocation = DeviceAllocation::new(library, physical.owner_bytes(id)?, tag)?;
            library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?;
            Ok(allocation)
        };
        let fp8_workspace = layout.fp8_scratch.as_ref().map(|scratch| {
            let shapes: Vec<_> = scratch.shapes.iter().map(|shape|
                Ok((usize::try_from(shape.k)?, usize::try_from(shape.n)?))).collect::<Result<_>>()?;
            fp8_linear::scratch_rows(library, scratch.rows, &shapes, fp8_rows)
        }).transpose()?;
        let weights = super::weights::gqa_weight_recipe_with_kind(&source_cfg, rank, ranks,
            |name, shape| checkpoint.tensor(name, shape),
            |parts, cols, axis, kind| {
                let storage = cuteafd_loader_plan::draft_representation::gqa_matrix_storage(representation, kind);
                checkpoint.matrix_with_storage(parts, cols, axis, rank, ranks, storage, scales, stream)
            })?;
        let layers = weights.layers.into_iter().enumerate().map(|(l, weight)| -> Result<DraftLayer<'a>> {
            Ok(DraftLayer {
                input_norm: weight.input_norm, post_norm: weight.post_norm,
                body: LayerBody::Dflash { attn_conv: weight.attn_conv, attn_base: weight.attn_base,
                    mlp_conv: weight.mlp_conv, mlp_base: weight.mlp_base },
                attention: DraftAttention::Gqa(GqaAttention { qkv: weight.qkv,
                    q_norm: weight.q_norm, k_norm: weight.k_norm, o: weight.o,
                    k_ring: zeroed(&format!("layer.{l}.k_ring"), Tag::drafter_kv("shared/dflash-rings"))?,
                    v_ring: zeroed(&format!("layer.{l}.v_ring"), Tag::drafter_kv("shared/dflash-rings"))?,
                }), gate_up: weight.gate_up, down: weight.down,
            })
        }).collect::<Result<Vec<_>>>()?;
        tracing::info!(?representation, context_slots = slots, max_batch_sequences = max_sequences,
            own_weight_bytes = physical.resident_weights().0, max_load_staging = layout.weights.max_load_staging,
            "DFlash single-copy storage admitted; vocabulary head borrowed from target");
        Ok(Self {
            library,
            stream,
            slots,
            max_sequences,
            fc: weights.fc, context_fc: None, steps: None, projections, nvfp4_linear,
            hidden_norm: weights.hidden_norm, norm: weights.norm,
            head_ops: match weights.selector {
                Some((projection, predecessor, successor)) => DraftHeadOps::Selector { projection, predecessor, successor },
                None => DraftHeadOps::Peer,
            },
            layers,
            taps: zeroed("taps", Tag::drafter_workspace("shared/dflash-taps"))?,
            fused: zeroed("fused", Tag::drafter_workspace("shared/dflash-context-update"))?,
            fused_norm: zeroed("fused_norm", Tag::drafter_workspace("shared/dflash-context-update"))?,
            context_positions: zeroed("context_positions", Tag::drafter_workspace("shared/dflash-context-update"))?,
            context: DraftContext::Gqa(GqaContext {
                kv: zeroed("context.kv", Tag::drafter_workspace("shared/dflash-context-update"))?,
                slots: zeroed("context.slots", Tag::drafter_workspace("shared/dflash-context-update"))?,
                kv_cache,
                spans: RingSpans::new(slots, RING),
            }),
            mask_row,
            mask_rows: None,
            markov_workspace: None,
            target_projection, workspace: RefCell::new(None),
            startup_primed: Cell::new(false), trace_features: Cell::new(false), policy_scores: Cell::new(false),
            representation,
            fp8_workspace,
            timing: crate::shared::draft::timing::DraftTiming::from_env(library, "glm-dflash")?,
            round: std::cell::RefCell::new(crate::shared::memory::BlockingWait::new(library)),
            head_mode: Cell::new(DraftHead::Exact),
            fp8_rows: Cell::new(fp8_rows),
            fp8_admitted: fp8_rows,
            physical: Some(physical), head_split: None,
            valid_vocab: cfg.vocab,
            cfg,
        })
    }

    /// Called inside the one admitted `device.own` callback, before target weights.
    /// Programs and headers are checked before the exact arenas are allocated.
    #[allow(clippy::too_many_arguments, dead_code)]
    pub fn load_mla(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        program_namespace: &str, snapshot: &Path, stream: *mut c_void,
        layout: cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
        representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows,
        split: Option<context_split::ContextOwner<'a>>) -> Result<Self> {
        Self::load_mla_with(library, programs, target_projection, program_namespace, snapshot, stream, layout,
            representation, scales, fp8_rows, split,
            |device, name, bytes| super::weights::standalone(library, device, name, bytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_mla_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        program_namespace: &str, snapshot: &Path, stream: *mut c_void,
        layout: cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
        representation: GlmDraftRepresentation, scales: fp8_linear::Fp8Scales,
        fp8_rows: fp8_linear::Fp8Rows, split: Option<context_split::ContextOwner<'a>>,
        mut allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        use cuteafd_ffi::mla_draft::{MlaDraft, MlaDraftWindow};
        use cuteafd_loader_plan::formats::dflash::MlaDflashConfig;
        let _scope = cuteafd_ffi::memory_ledger::scope("drafter");
        let native = MlaDflashConfig::read(snapshot)?;
        let admitted_source = if layout.complete_fp8_body() {
            ensure!(representation == GlmDraftRepresentation::Fp8Only, "complete MLA body requires FP8 representation");
            native.complete_fp8_runtime_layout(layout.capacity(), layout.program().context,
                layout.paged_cache().target_tokens, library.sm_count()?, fp8_rows.code() as u8, layout.cache_format())?
        } else {
            native.runtime_layout(representation, layout.capacity(), layout.program().context,
                layout.paged_cache().target_tokens, library.sm_count()?, fp8_rows.code() as u8, layout.cache_format())?
        };
        ensure!(admitted_source.with_context_split(layout.context_split())? == layout && layout.context_split() == split.is_some(),
            "MLA draft checkpoint/runtime differs from admitted immutable layout");
        let cfg = DflashConfig::mla(&native);
        let projections = Self::load_projections(programs, &cfg, representation, true, false, layout.capacity().max_batch_sequences)?;
        let load = super::weights::Load::open(library, snapshot)?.with_allocator(&mut allocate);
        load.validate(native.tensor_shapes())?;
        let programs = native.windows.iter().map(|window| -> Result<_> {
            let window = match window { Some(1024) => MlaDraftWindow::CausalSliding1024,
                Some(4096) => MlaDraftWindow::Sliding4096, None => MlaDraftWindow::Full,
                _ => anyhow::bail!("unsupported checkpoint MLA draft window") };
            let program = if layout.complete_fp8_body() {
                MlaDraft::load_fp8_weights(programs, program_namespace, window, layout.cache_format())?
            } else { MlaDraft::load(programs, program_namespace, window, layout.cache_format())? };
            ensure!(program.max_context() >= layout.program().context
                && program.splits() == layout.program().splits
                && program.scratch_bytes() == layout.program().scratch,
                "MLA draft program differs from admitted scratch/context");
            Ok(program)
        }).collect::<Result<Vec<_>>>()?;
        let mut owners = MlaDraftStorage::allocate(library, layout.clone())?.into_owners()?;
        use super::weights::MlaMatrix;
        let weights = cuteafd_loader_plan::draft_physical::mla_weight_recipe_with_attention(&native,
            |parts| load.tensor_parts(parts),
            |parts, cols| load.matrix(parts, cols, representation == GlmDraftRepresentation::Fp8Only, scales, stream),
            |parts, cols| if layout.complete_fp8_body() {
                load.mla_fp8_matrix(parts, cols, scales, stream).map(MlaMatrix::Fp8)
            } else { load.concat(parts, cols).map(MlaMatrix::Bf16) },
            |name| if layout.complete_fp8_body() {
                let (uk, uv) = load.mla_fp8_absorb(name, native.mla.heads, native.mla.nope,
                    native.mla.value, native.mla.kv_rank, scales, stream)?;
                Ok((MlaMatrix::Fp8(uk), MlaMatrix::Fp8(uv)))
            } else {
                let (uk, uv) = load.absorb(name, native.mla.heads, native.mla.nope,
                    native.mla.value, native.mla.kv_rank, stream)?;
                Ok((MlaMatrix::Bf16(uk), MlaMatrix::Bf16(uv)))
            })?;
        drop(load);
        let mut layers = Vec::with_capacity(cfg.layers);
        for (index, (program, weight)) in programs.into_iter().zip(weights.layers).enumerate() {
            let (qkv_a, sqkv) = weight.qkv_a.into_parts();
            let (q_b, sqb) = weight.q_b.into_parts();
            let (uk, suk) = weight.uk.into_parts();
            let (uv, suv) = weight.uv.into_parts();
            let (output, so) = weight.output.into_parts();
            let fp8_scales = if layout.complete_fp8_body() {
                Some([sqkv.context("MLA qkv scale missing")?, sqb.context("MLA query scale missing")?,
                    suk.context("MLA UK scale missing")?, suv.context("MLA UV scale missing")?, so.context("MLA output scale missing")?])
            } else { None };
            layers.push(DraftLayer {
                input_norm: weight.input_norm, post_norm: weight.post_norm,
                body: LayerBody::Dflash { attn_conv: weight.attn_conv, attn_base: weight.attn_base,
                    mlp_conv: weight.mlp_conv, mlp_base: weight.mlp_base },
                attention: DraftAttention::Mla(MlaAttention { program: Some(program), qkv_a,
                    q_norm: weight.q_norm, kv_norm: weight.kv_norm, q_b,
                    uk, uv, output, fp8_scales,
                    cache: owners.take(&format!("layer.{index}.cache"))?,
                    page_table: owners.take(&format!("layer.{index}.page_table"))?,
                }),
                gate_up: weight.gate_up, down: weight.down,
            });
        }
        let workspace = Workspace::admitted_mla(library, &cfg, layout.capacity().max_batch_sequences, target_projection, &layout, &mut owners)?;
        let AttentionWorkspace::Mla(attention) = &workspace.attention else { unreachable!() };
        library.copy_h2d(draft_view(attention.inverse_frequencies.buffer, 0,
            native.rotary.inv_freq.len() * 4)?, bytes_of(&native.rotary.inv_freq))?;
        let result = Self { library, stream, slots: layout.capacity().context_slots,
            max_sequences: layout.capacity().max_batch_sequences,
            fc: weights.fc, context_fc: None, steps: None, physical: None, head_split: None, projections, nvfp4_linear: None,
            hidden_norm: weights.hidden_norm, norm: weights.norm,
            head_ops: DraftHeadOps::Selector { projection: weights.selector.0,
                predecessor: weights.selector.1, successor: weights.selector.2 }, layers,
            taps: owners.take("taps")?, fused: owners.take("fused")?, fused_norm: owners.take("fused_norm")?,
            context_positions: owners.take("context_positions")?,
            context: DraftContext::Mla(MlaContext { cfg: native, state: RefCell::new(MlaPagedState::new(&layout)?),
                split, layout, slots: owners.take("context_slots")? }),
            mask_row: Vec::new(), mask_rows: None, markov_workspace: None, target_projection, workspace: RefCell::new(Some(workspace)), startup_primed: Cell::new(false), trace_features: Cell::new(false), policy_scores: Cell::new(false), representation,
            fp8_workspace: if representation == GlmDraftRepresentation::Fp8Only { Some(owners.take("fp8_scratch")?) } else { None },
            head_mode: Cell::new(DraftHead::Exact), fp8_rows: Cell::new(fp8_rows), fp8_admitted: fp8_rows,
            timing: crate::shared::draft::timing::DraftTiming::from_env(library, "mla-dflash")?, valid_vocab: cfg.vocab, cfg,
            round: std::cell::RefCell::new(crate::shared::memory::BlockingWait::new(library)),
        };
        owners.finish()?;
        Ok(result)
    }

    /// Mistral Large 4's bundled mtp_dspark on the shared MLA block-draft path,
    /// called inside the admitted `device.own` callback like [`Self::load_mla`].
    /// `source(name)` selects a BF16 rectangle of the target checkpoint (the drafter
    /// ships under `mtp_dspark.*`); `embedding`/head stay the target's. Plain
    /// pre-norm layers (attention_norm, MLA, ffn_norm, SwiGLU), position-specific
    /// mask rows, the target's soft-capped head and the RNN Markov head.
    #[allow(clippy::too_many_arguments)]
    pub fn load_ml4(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        native: cuteafd_loader_plan::formats::dflash::MlaDflashConfig,
        target: &cuteafd_loader_glm5::families::mistral_large4::Ml4Config, softcap: f32, stream: *mut c_void,
        layout: cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
        source: &dyn Fn(&str, &[usize]) -> Result<crate::shared::experts::rtx::dense::Rect>) -> Result<Self> {
        Self::load_ml4_with(library, programs, target_projection, native, target, softcap, stream, layout, source,
            |device, name, bytes| super::weights::standalone(library, device, name, bytes))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_ml4_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        native: cuteafd_loader_plan::formats::dflash::MlaDflashConfig,
        target: &cuteafd_loader_glm5::families::mistral_large4::Ml4Config, softcap: f32, stream: *mut c_void,
        layout: cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
        source: &dyn Fn(&str, &[usize]) -> Result<crate::shared::experts::rtx::dense::Rect>,
        mut allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        let (drafter, reduced) = Self::load_ml4_rank(library, programs, target_projection, native, target, softcap,
            stream, layout, source, &mut allocate)?;
        ensure!(reduced.is_none(), "whole mtp_dspark must not allocate a TP2 reduction buffer");
        Ok(drafter)
    }

    /// Two-GPU tensor-parallel mtp_dspark (32 heads and half dense FFN per rank,
    /// RNN Markov head and masks on GPU0, reusing the target's peer exchange).
    #[allow(clippy::too_many_arguments)]
    pub fn load_ml4_tp2_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        native: cuteafd_loader_plan::formats::dflash::MlaDflashConfig,
        target: &cuteafd_loader_glm5::families::mistral_large4::Ml4Config, softcap: f32,
        layouts: [cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout; 2],
        source: &dyn Fn(&str, &[usize]) -> Result<crate::shared::experts::rtx::dense::Rect>,
        exchange: Rc<PeerExchange<'a>>,
        mut allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        ensure!(native.kind == cuteafd_core::coordinator_programs::MlaDraftKind::Ml4DsparkTp2
            && library.cuda_get_device()? == exchange.device(0),
            "load_ml4_tp2 requires Ml4DsparkTp2 on the lead exchange device");
        let [lead_layout, peer_layout] = layouts;
        let (mut lead, lead_reduced) = Self::load_ml4_rank(library, programs, target_projection, native.clone(),
            target, softcap, exchange.stream(0), lead_layout, source, &mut allocate)?;
        let lead_reduced = lead_reduced.context("ML4 TP2 lead reduced buffer missing")?;
        let device = Device { library, id: exchange.device(1) };
        let peer_pair = device.own(|| {
            let (peer, reduced) = Self::load_ml4_rank(library, programs, target_projection, native,
                target, softcap, exchange.stream(1), peer_layout, source, &mut allocate)?;
            Ok((Box::new(peer), reduced.context("ML4 TP2 peer reduced buffer missing")?))
        })?;
        let (peer_box, peer_red) = peer_pair.into_inner();
        let peer_reduced = device.own(|| Ok(peer_red))?;
        let peer = device.own(|| Ok(peer_box))?;
        lead.head_split = Some(GqaHeadSplit::from_buffers(peer, exchange, 0, lead_reduced, peer_reduced)?);
        Ok(lead)
    }

    #[allow(clippy::too_many_arguments)]
    fn load_ml4_rank(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>, target_projection: TargetProjection,
        native: cuteafd_loader_plan::formats::dflash::MlaDflashConfig,
        target: &cuteafd_loader_glm5::families::mistral_large4::Ml4Config, softcap: f32, stream: *mut c_void,
        layout: cuteafd_loader_plan::formats::dflash::MlaDraftRuntimeLayout,
        source: &dyn Fn(&str, &[usize]) -> Result<crate::shared::experts::rtx::dense::Rect>,
        allocate: &mut super::weights::WeightAllocator<'a, '_>) -> Result<(Self, Option<Dev<'a>>)> {
        use cuteafd_core::coordinator_programs::MlaDraftKind;
        use cuteafd_ffi::mla_draft::MlaDraft;
        use cuteafd_loader_plan::formats::dflash::MlaDraftPacking;
        use crate::shared::experts::rtx::dense::{DenseLoad, Finish};
        let _scope = cuteafd_ffi::memory_ledger::scope("drafter");
        ensure!(native.kind == layout.kind() && native.kind.is_ml4(),
            "load_ml4 takes the mtp_dspark draft kind");
        let tp2 = layout.kind() == MlaDraftKind::Ml4DsparkTp2;
        let expected_layout = match layout.tp2_rank() {
            Some(rank) => native.ml4_tp2_runtime_layout(rank, layout.capacity(), layout.program().context,
                layout.paged_cache().target_tokens, library.sm_count()?, layout.cache_format())?,
            None => native.runtime_layout(GlmDraftRepresentation::Bf16Only, layout.capacity(), layout.program().context,
                layout.paged_cache().target_tokens, library.sm_count()?, 0, layout.cache_format())?,
        };
        ensure!(expected_layout == layout,
            "mtp_dspark checkpoint/runtime differs from admitted immutable layout");
        let cfg = DflashConfig::mla(&native);
        let projections = Self::load_projections(programs, &cfg, GlmDraftRepresentation::Bf16Only, true, true,
            layout.capacity().max_batch_sequences)?;
        let context_fc = cuteafd_ffi::mla_draft::Ml4ContextProjection::load(programs)?;
        let mut owners = MlaDraftStorage::allocate_with(library, layout.clone(), allocate)?.into_owners()?;
        let dense = DenseLoad::mount(library);
        // Destination owners and source rectangles both come from the admitted recipe.
        for weight in layout.weight_destinations().iter().filter(|w| w.packing == MlaDraftPacking::UnitScale) {
            let owner = owners.owners.get(&weight.owner).context("draft weight owner missing")?;
            library.copy_h2d(owner.buffer, &weight.pack(&mut |_, _| unreachable!("synthetic unit scale"))?)?;
        }
        super::weights::mla_weights_into(&dense, layout.weight_destinations(), &native.mla,
            |name| Ok(owners.owners.get(name).context("draft weight owner missing")?.buffer), source, stream)?;
        let tensor = |owners: &mut AdmittedBuffers<Dev<'a>>, name: &str, shape: &[usize]| -> Result<Dev<'a>> {
            let id = format!("weight.{name}");
            let recipe = layout.weight_destinations().iter().find(|w| w.owner == id)
                .context("draft tensor destination missing")?;
            ensure!(recipe.shape == shape, "draft tensor shape differs from recipe: {name}");
            owners.take(&id)
        };
        let (h, inter, heads) = (cfg.hidden, cfg.intermediate, native.mla.heads);
        let (nope, v, c) = (native.mla.nope, native.mla.value, native.mla.kv_rank);
        let mut layers = Vec::with_capacity(cfg.layers);
        for index in 0..cfg.layers {
            let p = format!("backbone.layers.{index}");
            let a = format!("{p}.attention");
            let program = if tp2 { MlaDraft::load_ml4_tp2(programs, layout.cache_format())? }
                else { MlaDraft::load_ml4(programs, layout.cache_format())? };
            ensure!(program.max_context() >= layout.program().context && program.splits() == layout.program().splits
                && program.scratch_bytes() == layout.program().scratch,
                "mtp_dspark draft program differs from admitted scratch/context");
            layers.push(DraftLayer {
                input_norm: tensor(&mut owners, &format!("{p}.attention_norm.weight"), &[h])?,
                post_norm: tensor(&mut owners, &format!("{p}.ffn_norm.weight"), &[h])?,
                body: LayerBody::Plain,
                attention: DraftAttention::Mla(MlaAttention { program: Some(program),
                    qkv_a: tensor(&mut owners, &format!("{a}.wq.weight"), &[heads * (nope + native.mla.rope), h])?,
                    q_norm: owners.take(&format!("weight.{a}.unit_scale"))?,
                    kv_norm: tensor(&mut owners, &format!("{a}.kv_a_norm.weight"), &[c])?,
                    q_b: tensor(&mut owners, &format!("{a}.wkv_a_with_mqa.weight"), &[c + native.mla.rope, h])?,
                    uk: owners.take(&format!("weight.{a}.wkv_b.weight.uk"))?,
                    uv: owners.take(&format!("weight.{a}.wkv_b.weight.uv"))?,
                    output: tensor(&mut owners, &format!("{a}.wo.weight"), &[h, heads * v])?,
                    fp8_scales: None,
                    cache: owners.take(&format!("layer.{index}.cache"))?,
                    page_table: owners.take(&format!("layer.{index}.page_table"))?,
                }),
                gate_up: DraftWeight::Bf16(owners.take(&format!("weight.{p}.feed_forward.w1.weight.gate_up"))?),
                down: DraftWeight::Bf16(tensor(&mut owners, &format!("{p}.feed_forward.w2.weight"), &[h, inter])?),
            });
        }
        let reduced = if tp2 { Some(owners.take("reduced")?) } else { None };
        let workspace = Workspace::admitted_mla(library, &cfg, layout.capacity().max_batch_sequences, target_projection, &layout, &mut owners)?;
        let AttentionWorkspace::Mla(attention) = &workspace.attention else { unreachable!() };
        // The draft's FP32 cos|sin table (YaRN, no LeRoPE) in the producer's rotary slot.
        let table = target.rope_table(&vec![0.0; native.mla.rope / 2], layout.program().context)?;
        library.copy_h2d(draft_view(attention.inverse_frequencies.buffer, 0, table.len() * 4)?, bytes_of(&table))?;
        let (head_ops, masks, markov_workspace) = if layout.has_head() {
            let rank = native.markov_rank;
            let output = tensor(&mut owners, "autoregressive_head.output.weight", &[cfg.vocab, rank])?;
            let norms = owners.take("markov_norms")?;
            dense.finish(Finish::RowNorms { source: output.buffer, norms: norms.buffer, rows: cfg.vocab, cols: rank }, stream)?;
            let markov_workspace = owners.take("markov_workspace")?;
            ensure!(markov_workspace.buffer.bytes >= library.ml4_dspark_markov_workspace(
                layout.capacity().max_batch_sequences, cfg.block)?, "mtp_dspark Markov workspace below its native size");
            let masks = tensor(&mut owners, "backbone.mask_embedding", &[cfg.block - 1, h])?;
            (DraftHeadOps::RnnMarkov { softcap,
                embedding: tensor(&mut owners, "autoregressive_head.embedding.weight", &[cfg.vocab, rank])?,
                joint_w: tensor(&mut owners, "autoregressive_head.joint_proj.weight", &[3 * rank, h + 2 * rank])?,
                joint_b: tensor(&mut owners, "autoregressive_head.joint_proj.bias", &[3 * rank])?,
                output, norms, rank }, Some(masks), Some(markov_workspace))
        } else {
            (DraftHeadOps::Peer, None, None)
        };
        let result = Self { library, stream,
            slots: layout.capacity().context_slots, max_sequences: layout.capacity().max_batch_sequences,
            fc: DraftWeight::Bf16(tensor(&mut owners, "backbone.target_projection.weight", &[h, cfg.taps.len() * h])?),
            context_fc: Some(context_fc), steps: None, physical: None, head_split: None, projections, nvfp4_linear: None,
            hidden_norm: tensor(&mut owners, "backbone.target_norm.weight", &[h])?,
            norm: tensor(&mut owners, "backbone.final_norm.weight", &[h])?,
            head_ops,
            layers,
            taps: owners.take("taps")?, fused: owners.take("fused")?, fused_norm: owners.take("fused_norm")?,
            context_positions: owners.take("context_positions")?,
            context: DraftContext::Mla(MlaContext { cfg: native, state: RefCell::new(MlaPagedState::new(&layout)?),
                split: None, layout, slots: owners.take("context_slots")? }),
            mask_row: Vec::new(), mask_rows: masks, markov_workspace,
            target_projection, workspace: RefCell::new(Some(workspace)), startup_primed: Cell::new(false), trace_features: Cell::new(false), policy_scores: Cell::new(false),
            representation: GlmDraftRepresentation::Bf16Only, fp8_workspace: None,
            head_mode: Cell::new(DraftHead::Exact), fp8_rows: Cell::new(fp8_linear::Fp8Rows::default()),
            fp8_admitted: fp8_linear::Fp8Rows::default(),
            timing: crate::shared::draft::timing::DraftTiming::from_env(library, "ml4-dspark")?, valid_vocab: cfg.vocab, cfg,
            round: std::cell::RefCell::new(crate::shared::memory::BlockingWait::new(library)),
        };
        // SAFETY: absorption/norms launches were queued on this live stream above.
        unsafe { library.cuda_stream_synchronize(stream)?; }
        owners.finish()?;
        Ok((result, reduced))
    }

    /// How the FP8 GEMMs run from now on: the load's mode or one before it (whose scratch the
    /// load's covers). A BF16 drafter ignores it.
    pub fn set_draft_linear(&self, mode: fp8_linear::Fp8Rows) -> Result<()> {
        ensure!(mode <= self.fp8_admitted, "the DFlash2 FP8 scratch was admitted for {:?}, not {mode:?}",
            self.fp8_admitted);
        if let Some(split) = &self.head_split { split.peer.set_draft_linear(mode)?; }
        self.fp8_rows.set(mode);
        Ok(())
    }

    /// How draft steps run the borrowed BF16 head from now on (a target's FP8 head launcher
    /// ignores it).
    pub fn set_draft_head(&self, mode: DraftHead) {
        self.head_mode.set(mode);
    }

    /// Land selector features for diagnostics and/or candidate probabilities for history.
    /// Restrict candidate IDs to the target's true vocabulary without changing
    /// the checkpoint's stored head/codebook stride or physical allocation.
    pub fn set_valid_vocab(&mut self, vocab: usize) -> Result<()> {
        ensure!((16..=self.cfg.vocab).contains(&vocab), "invalid DFlash target vocabulary");
        self.valid_vocab = vocab;
        Ok(())
    }

    pub fn set_selector_readback(&self, traced: bool, scored: bool) {
        self.trace_features.set(traced);
        self.policy_scores.set(scored);
    }

    pub fn score_source(&self) -> cuteafd_core::HeadScore {
        match self.head_ops {
            DraftHeadOps::Selector { .. } => cuteafd_core::HeadScore::CandidateProbability,
            DraftHeadOps::RnnMarkov { .. } | DraftHeadOps::Peer => cuteafd_core::HeadScore::None,
            DraftHeadOps::Steps => self.steps.as_ref().map_or(cuteafd_core::HeadScore::None, |steps| steps.score()),
        }
    }

    pub fn draft_head_mode(&self) -> DraftHead {
        self.head_mode.get()
    }

    /// `out` [rows,n] = `x` [rows,k] @ selected weight rows. This loaded
    /// matrix owns one representation for every row count.
    ///
    /// # Safety
    /// Input/output pointers hold the documented shapes on this stream.
    #[allow(clippy::too_many_arguments)]
    unsafe fn linear(&self, x: *const c_void, weight: &DraftWeight<'_>, first: usize, out: *mut c_void,
        rows: usize, k: usize, n: usize) -> Result<()> {
        // SAFETY: forwarded caller contract with null `live_rows_ptr` (exact-row dispatch).
        unsafe { self.linear_live(x, weight, first, out, rows, k, n, std::ptr::null()) }
    }

    /// Bucketed live-row counterpart of [`Self::linear`]: dispatches exact-row kernels when
    /// `live_rows_ptr` is null and `*_live` twins (`draft_bf16_*_live` / `nvfp4_w4a16_linear_bf16_live`)
    /// when `live_rows_ptr` is non-null.
    ///
    /// # Safety
    /// As [`Self::linear`], plus any non-null `live_rows_ptr` points to a 4-byte-aligned
    /// device `u32 <= rows` surviving all queued/graphed replays.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn linear_live(&self, x: *const c_void, weight: &DraftWeight<'_>, first: usize,
        out: *mut c_void, rows: usize, k: usize, n: usize, live_rows_ptr: *const u32) -> Result<()> {
        match weight {
            DraftWeight::Bf16(w) => {
                if live_rows_ptr.is_null() {
                    // SAFETY: source rows first..first+n lie in this matrix;
                    // the caller supplies its selected width and live output.
                    unsafe { Ok(self.projections.launch(x, at(w, first * k * 2), out, rows, k, n, self.stream)?) }
                } else {
                    let out_buf = CuteafdDeviceBuffer {
                        ptr: out,
                        bytes: rows.checked_mul(n).and_then(|v| v.checked_mul(2)).context("BF16 draft out overflow")?,
                        device_id: w.buffer.device_id,
                        flags: 0,
                    };
                    // SAFETY: caller retains input/output, weight rows, and `live_rows_ptr`.
                    unsafe {
                        Ok(self.projections.launch_live(
                            x, at(w, first * k * 2), out_buf, rows, k, n, live_rows_ptr, self.stream,
                        )?)
                    }
                }
            }
            DraftWeight::Fp8(w) => {
                ensure!(live_rows_ptr.is_null(), "FP8 DFlash linear has no live_rows_ptr twin");
                let scratch = self.fp8_workspace.as_ref().context("FP8 DFlash scratch was not admitted")?;
                // SAFETY: scratch covers every selected matrix and up to
                // max(TAP_ROWS, max_batch_sequences*block) input rows in this
                // mode (set_draft_linear keeps it within the admitted one).
                unsafe { w.apply_rows(self.library, x, out, false, rows, first, n, scratch, self.stream,
                    self.fp8_rows.get()) }
            }
            DraftWeight::Nvfp4(w) => {
                let program = self.nvfp4_linear.as_ref().context("NVFP4 W4A16 linear program was not admitted")?;
                // SAFETY: input/output spans satisfy the caller's contract; `apply_rows` shifts
                // both packed `weight` (`first * k/2`) and `weight_scale` (`first * k/16`) with
                // unchanged `weight_scale_2` (or per-sibling slice + `out_stride` when unfused).
                unsafe { w.apply_rows(program, x, first, out, rows, k, n, live_rows_ptr, self.stream) }
            }
        }
    }

    fn project_context(&self, first: usize, rows: usize) -> Result<()> {
        ensure!(rows > 0 && first.checked_add(rows).is_some_and(|end| end <= TAP_ROWS),
            "draft context projection tap extent");
        let (h, width) = (self.cfg.hidden, self.cfg.taps.len() * self.cfg.hidden);
        let x = draft_view(self.taps.buffer, first * width * 2, rows * width * 2)?;
        let out = draft_view(self.fused.buffer, 0, rows * h * 2)?;
        if let Some(program) = &self.context_fc {
            let DraftWeight::Bf16(weight) = &self.fc else { anyhow::bail!("ML4 context FC requires BF16 weights") };
            program.launch(x, weight.buffer, out, rows, self.stream)?;
        } else {
            // SAFETY: checked tap/output views and the immutable loaded FC shape.
            unsafe { self.linear(x.ptr, &self.fc, 0, out.ptr, rows, width, h)?; }
        }
        Ok(())
    }

    /// Index of `layer` among the tapped target layers.
    pub fn tap_index(&self, layer: usize) -> Option<usize> {
        self.cfg.taps.iter().position(|&l| l == layer)
    }

    /// Copies target layer output rows `[first, first + n)` of `hidden`
    /// ([rows, hidden] BF16) into tap rows `0..n` when `layer` is tapped.
    pub fn tap(&self, layer: usize, hidden: *const c_void, first: usize, n: usize) -> Result<()> {
        self.tap_at(layer, hidden, first, n, 0)
    }

    /// [`Self::tap`] into tap rows `to..to + n`.
    pub fn tap_at(&self, layer: usize, hidden: *const c_void, first: usize, n: usize, to: usize) -> Result<()> {
        let Some(index) = self.tap_index(layer) else { return Ok(()) };
        let (h, width) = (self.cfg.hidden, self.cfg.taps.len() * self.cfg.hidden);
        ensure!(to + n <= TAP_ROWS, "tap rows {to}..{} exceed {TAP_ROWS}", to + n);
        // SAFETY: `hidden` holds first + n rows; the tap buffer TAP_ROWS rows.
        unsafe {
            self.library.glm_dflash_tap(hidden.cast::<u8>().add(first * h * 2).cast(),
                self.taps.buffer.ptr.cast::<u8>().add(to * width * 2).cast(), n, h, width, index * h, self.stream)
        }
    }

    /// Taps the mean of the `hc` streams of rows `[first, first + n)` of
    /// `streams` ([rows, hc, hidden] BF16) into tap rows `0..n` when `layer`
    /// is tapped (GLM 5.3 Flash: the mHC contraction upstream captures).
    pub fn tap_streams(&self, layer: usize, streams: *const c_void, hc: usize, first: usize, n: usize) -> Result<()> {
        self.tap_streams_at(layer, streams, hc, first, n, 0)
    }

    /// [`Self::tap_streams`] into tap rows `to..to + n`.
    pub fn tap_streams_at(&self, layer: usize, streams: *const c_void, hc: usize, first: usize, n: usize, to: usize)
        -> Result<()> {
        // SAFETY: the drafter's own stream, on its device.
        unsafe { self.tap_streams_on(layer, streams, hc, first, n, to, self.stream) }
    }

    /// [`Self::tap_streams_at`] queued on `stream`, which may belong to a layer owner on
    /// another GPU than the drafter's (whole-layer splits): the kernel reads `streams`
    /// there and writes the drafter's tap rows over peer access.
    ///
    /// # Safety
    /// `stream`'s device is current and holds `streams`; when it is not the drafter's
    /// device, peer access to the drafter's device is enabled, the write is ordered after
    /// every earlier drafter read of these tap rows, and the drafter's stream joins
    /// `stream` (a residual hop it lands) before it reads them.
    pub unsafe fn tap_streams_on(&self, layer: usize, streams: *const c_void, hc: usize, first: usize, n: usize,
        to: usize, stream: *mut c_void) -> Result<()> {
        let Some(index) = self.tap_index(layer) else { return Ok(()) };
        let (h, width) = (self.cfg.hidden, self.cfg.taps.len() * self.cfg.hidden);
        ensure!(to + n <= TAP_ROWS, "tap rows {to}..{} exceed {TAP_ROWS}", to + n);
        // SAFETY: `streams` holds first + n rows of hc streams; the tap buffer TAP_ROWS rows;
        // the caller orders a foreign `stream` against the drafter's.
        unsafe {
            self.library.glm_dflash_tap_mean(streams.cast::<u8>().add(first * hc * h * 2).cast(),
                self.taps.buffer.ptr.cast::<u8>().add(to * width * 2).cast(), n, h, hc, width, index * h, stream)
        }
    }

    /// Mutable owners for the opt-in GLM Flash replay alias diagnostic.
    pub fn replay_write_ranges(&self) -> Vec<(String, CuteafdDeviceBuffer)> {
        let mut ranges = Vec::new();
        for (name, buffer) in [("taps", &self.taps), ("fused", &self.fused),
            ("fused_norm", &self.fused_norm), ("context_positions", &self.context_positions)] {
            ranges.push((format!("drafter/{name}"), buffer.buffer));
        }
        match &self.context {
            DraftContext::Gqa(context) => {
                ranges.push(("drafter/context_kv".into(), context.kv.buffer));
                ranges.push(("drafter/context_slots".into(), context.slots.buffer));
            }
            DraftContext::Mla(context) => {
                ranges.push(("drafter/context_slots".into(), context.slots.buffer));
                if let Some(split) = &context.split {
                    ranges.extend(split.buffers().map(|(rank, name, buffer)|
                        (format!("drafter/context/{rank}/{name}"), buffer)));
                }
            }
        }
        for (layer, buffers) in self.layers.iter().enumerate() {
            match &buffers.attention {
                DraftAttention::Gqa(a) => {
                    ranges.push((format!("drafter/layer{layer}/k_ring"), a.k_ring.buffer));
                    ranges.push((format!("drafter/layer{layer}/v_ring"), a.v_ring.buffer));
                }
                DraftAttention::Mla(a) => {
                    ranges.push((format!("drafter/layer{layer}/cache"), a.cache.buffer));
                    ranges.push((format!("drafter/layer{layer}/page_table"), a.page_table.buffer));
                }
            }
        }
        if let Some(buffer) = &self.fp8_workspace {
            ranges.push(("drafter/fp8_workspace".into(), buffer.buffer));
        }
        if let Some(w) = self.workspace.borrow().as_ref() {
            if let Some(d) = &w.dflash {
                for (name, buffer) in [("conv", &d.conv), ("dynamic", &d.dynamic)] {
                    ranges.push((format!("drafter/step/{name}"), buffer.buffer));
                }
            }
            for (name, buffer) in [("h", &w.h), ("n", &w.n), ("delta", &w.delta), ("gate_up", &w.gate_up),
                ("act", &w.act), ("positions", &w.positions)] {
                ranges.push((format!("drafter/step/{name}"), buffer.buffer));
            }
            if let Some(head) = &w.head {
                for (name, buffer) in [("logits", &head.logits), ("anchors", &head.anchors),
                    ("ids", &head.ids), ("tokens", &head.tokens), ("head_workspace", &head._head_workspace)] {
                    ranges.push((format!("drafter/step/{name}"), buffer.buffer));
                }
                for (name, buffer) in [("unary", &head.unary), ("candidates", &head.candidates),
                    ("projected", &head.projected), ("features", &head.features), ("topk_workspace", &head.topk_workspace)] {
                    if let Some(buffer) = buffer { ranges.push((format!("drafter/step/{name}"), buffer.buffer)); }
                }
            }
            let attention = match &w.attention {
                AttentionWorkspace::Gqa(a) => vec![("qkv", &a.qkv), ("q", &a.q), ("k", &a.k),
                    ("v", &a.v), ("attn", &a.attn), ("tables", &a.tables), ("attention_workspace", &a.scratch)],
                AttentionWorkspace::Mla(a) => {
                    let mut buffers = vec![("query", &a.query), ("attention", &a.attention),
                        ("lse", &a.lse), ("native_scratch", &a.scratch), ("lengths", &a.lengths),
                        ("query_offsets", &a.query_offsets), ("native_slots", &a.slots), ("native_positions", &a.positions)];
                    if let Some(q) = &a.q_residual { buffers.push(("q_residual", q)); }
                    buffers
                },
            };
            ranges.extend(attention.into_iter().map(|(name, buffer)| (format!("drafter/step/{name}"), buffer.buffer)));
        }
        if let Some(split) = &self.head_split {
            ranges.push(("drafter/reduced".into(), split.reduced.buffer));
            ranges.push(("drafter/peer/reduced".into(), split.peer_reduced.buffer));
            ranges.extend(split.peer.replay_write_ranges().into_iter()
                .map(|(name, buffer)| (format!("drafter/peer/{name}"), buffer)));
        }
        ranges
    }

    /// What a slot's rings hold, for a mark of its first `len` rows: `None` if they do not reach there.
    pub fn context_span(&self, slot: usize, len: usize) -> Result<RingSpan> {
        ensure!(slot < self.slots, "DFlash context outside admitted slots");
        Ok(match &self.context {
            DraftContext::Gqa(context) => context.spans.until(slot, len),
            DraftContext::Mla(_) => Some(self.mla_frontier(slot)?).filter(|&(first, end)| first < end && end == len),
        })
    }

    /// `slot` goes on from a mark that `copy` restores, with the rows of `span` in its rings ([`Self::gqa_window_planes`]).
    pub fn restore_context(&self, slot: usize, span: RingSpan, copy: impl FnOnce() -> Result<()>) -> Result<()> {
        ensure!(slot < self.slots, "DFlash context outside admitted slots");
        let DraftContext::Gqa(context) = &self.context else { anyhow::bail!("ring planes require GQA context") };
        context.spans.restore(slot, span, copy)
    }

    /// The streams that write and read the rings, each with its card: the drafter's own, and that of the other half.
    pub fn context_readers(&self) -> Result<Vec<crate::shared::prefix::Reader>> {
        let own = crate::shared::prefix::Reader { device: self.taps.buffer.device_id, stream: self.stream };
        let mut readers = vec![own];
        if let Some(split) = &self.head_split { readers.extend(split.peer.context_readers()?); }
        Ok(readers)
    }

    /// The ring planes of one sequence, in layer/K/V order: this card's, then those of the other half of a split
    /// drafter. Each says which card it is on.
    pub fn gqa_window_planes(&self, slot: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        ensure!(slot < self.slots, "DFlash context outside admitted slots");
        let DraftContext::Gqa(gqa) = &self.context else { anyhow::bail!("GQA window planes require GQA context"); };
        let bytes = cuteafd_loader_plan::draft_physical::ring_plane_bytes(gqa.kv_cache, self.cfg.kv_heads, self.cfg.head_dim);
        let mut planes = Vec::new();
        for layer in &self.layers {
            let layer = layer.attention.gqa()?;
            for plane in [&layer.k_ring, &layer.v_ring] {
                planes.push(draft_view(plane.buffer, slot * bytes, bytes)?);
            }
        }
        if let Some(split) = &self.head_split { planes.extend(split.peer.gqa_window_planes(slot)?); }
        Ok(planes)
    }

    /// Ingest already-packed target features. The producer and drafter share the stream.
    pub fn append_gqa_features(&self, slot: usize, start: usize, features: CuteafdDeviceBuffer,
        rows: usize) -> Result<()> {
        let bytes = rows * self.cfg.taps.len() * self.cfg.hidden * 2;
        ensure!(rows <= TAP_ROWS && features.bytes >= bytes && slot < self.slots,
            "GQA feature update outside admitted extent");
        // SAFETY: both retained owners share the stream, with nonoverlapping extents.
        unsafe { self.library.copy_d2d_async(self.taps.buffer, features, bytes, self.stream)?; }
        self.update(&(0..rows).map(|tap_row| ContextRow { tap_row, slot, position: start + tap_row }).collect::<Vec<_>>())
    }

    /// Ingest a multi-sequence batch of target feature spans in one `update` pass.
    /// Packs only kept rows into `self.taps` via coalesced device copies so rejected
    /// verify rows are never projected.
    pub fn append_gqa_batch(&self, features: CuteafdDeviceBuffer,
        spans: &[super::recurrent_cache::ContextSpan]) -> Result<()> {
        if spans.is_empty() {
            return Ok(());
        }
        let pitch = self.cfg.taps.len() * self.cfg.hidden * 2;
        if let &[span] = spans {
            let end_row = span.first_row.checked_add(span.rows).context("GQA feature span overflow")?;
            ensure!(end_row.checked_mul(pitch).is_some_and(|end| end <= features.bytes),
                "GQA feature span outside admitted extent");
            let slice = CuteafdDeviceBuffer {
                ptr: features.ptr.wrapping_byte_add(span.first_row * pitch),
                bytes: span.rows * pitch,
                ..features
            };
            return self.append_gqa_features(span.slot, span.start, slice, span.rows);
        }
        let mut total_rows = 0usize;
        let mut seen_slots = std::collections::BTreeSet::new();
        for span in spans {
            ensure!(span.rows > 0, "GQA context append span is empty");
            ensure!(span.slot < self.slots && seen_slots.insert(span.slot),
                "GQA context append slot aliases or exceeds admission");
            ensure!(span.rows <= RING, "batched GQA context span exceeds ring window");
            let end_row = span.first_row.checked_add(span.rows).context("GQA context span overflow")?;
            ensure!(end_row.checked_mul(pitch).is_some_and(|end| end <= features.bytes),
                "GQA context feature span outside admitted owner");
            total_rows = total_rows.checked_add(span.rows).context("GQA context batch row overflow")?;
        }
        ensure!(total_rows > 0 && total_rows <= TAP_ROWS, "GQA batched context exceeds TAP_ROWS");
        let (a0, b0) = (features.ptr as usize, self.taps.buffer.ptr as usize);
        let (a1, b1) = (a0.saturating_add(features.bytes), b0.saturating_add(self.taps.buffer.bytes));
        ensure!(features.device_id != self.taps.buffer.device_id || a1 <= b0 || b1 <= a0,
            "GQA batched feature source aliases self.taps");
        let mut dst_row = 0usize;
        let mut i = 0usize;
        while i < spans.len() {
            let src_first = spans[i].first_row;
            let mut run_rows = spans[i].rows;
            let mut j = i + 1;
            while j < spans.len() && spans[j].first_row == src_first + run_rows {
                run_rows += spans[j].rows;
                j += 1;
            }
            let bytes = run_rows * pitch;
            // SAFETY: validated disjoint source and retained self.taps on the shared stream.
            unsafe {
                self.library.copy_d2d_async(
                    draft_view(self.taps.buffer, dst_row * pitch, bytes)?,
                    draft_view(features, src_first * pitch, bytes)?,
                    bytes,
                    self.stream,
                )?;
            }
            dst_row += run_rows;
            i = j;
        }
        let mut rows = Vec::with_capacity(total_rows);
        let mut tap_row = 0usize;
        for span in spans {
            for offset in 0..span.rows {
                rows.push(ContextRow { tap_row, slot: span.slot, position: span.start + offset });
                tap_row += 1;
            }
        }
        self.update(&rows)
    }

    /// Writes the context K/V of committed tapped rows (in tap-row order).
    pub fn update(&self, rows: &[ContextRow]) -> Result<()> {
        let Some(split) = &self.head_split else { return self.update_with(rows, || Ok(())); };
        if rows.is_empty() { return Ok(()); }
        self.checked_head_split(|| self.update_tp2(rows, split))
    }

    fn update_tp2(&self, rows: &[ContextRow], split: &GqaHeadSplit<'_,DflashDrafter<'_>>) -> Result<()> {
        let first = rows.iter().map(|row| row.tap_row).min().context("draft tap span")?;
        let last = rows.iter().map(|row| row.tap_row).max().context("draft tap span")?;
        ensure!(last < TAP_ROWS, "draft tap span exceeds admitted rows");
        let bytes = self.cfg.taps.len() * self.cfg.hidden * 2;
        split.peer.device.run(|| split.peer.update_with(rows, || {
            split.exchange.push_to(split.lead, DIRECT, at(&self.taps, first * bytes),
                at(&split.peer.taps, first * bytes), (last - first + 1) * bytes)?;
            split.exchange.wait(1 - split.lead, DIRECT)
        }))?;
        split.exchange.signal(1 - split.lead, DIRECT)?;
        self.update_with(rows, || Ok(()))?;
        split.exchange.wait(split.lead, DIRECT)
    }

    /// Upload metadata before a remote tap wait is enqueued. `ready` orders
    /// the tap producer before the first context reader on this stream.
    pub fn update_with(&self, rows: &[ContextRow], ready: impl FnOnce() -> Result<()>) -> Result<()> {
        self.update_at(rows, None, ready)
    }

    /// [`Self::update`] for rows whose rotary positions (`rotary`, one for each of `rows`) are not their places in
    /// the sequence. The ring rows follow `rows` alone.
    pub fn update_rotary(&self, rows: &[ContextRow], rotary: &[Rotary]) -> Result<()> {
        self.update_at(rows, Some(rotary), || Ok(()))
    }

    /// [`Self::update_with`], with the rows' rotary positions where they differ from their places in the sequence.
    pub fn update_at(&self, rows: &[ContextRow], rotary: Option<&[Rotary]>, ready: impl FnOnce() -> Result<()>) -> Result<()> {
        refuse_rotary_when_split(self.head_split.is_some(), rotary.is_some())?;
        if rows.is_empty() {
            return Ok(());
        }
        if let DraftContext::Mla(context) = &self.context {
            return self.update_mla(context, rows, rotary, ready);
        }
        let DraftContext::Gqa(context) = &self.context else { unreachable!() };
        let (first, last) = (rows.iter().map(|r| r.tap_row).min().unwrap(), rows.iter().map(|r| r.tap_row).max().unwrap());
        let n = last - first + 1;
        ensure!(last < TAP_ROWS, "tap row {last} past {TAP_ROWS}");
        let (mut positions, mut slots) = (vec![0i64; n], vec![-1i32; n]);
        for row in rows {
            ensure!(row.slot < self.slots, "ring slot {} of {}", row.slot, self.slots);
            positions[row.tap_row - first] = row.position as i64;
            slots[row.tap_row - first] = (row.slot * RING + row.position % RING) as i32;
        }
        let spans = context.spans.writing(rows.iter().map(|row| (row.slot, row.position)));
        let positions = rotary_positions(&positions, first, rows, rotary)?;
        self.put(&self.context_positions, bytes_of(&positions))?;
        self.put(&context.slots, bytes_of(&slots))?;
        ready()?;
        let (h, kv) = (self.cfg.hidden, self.cfg.kv_width());
        let width = self.cfg.taps.len() * h;
        let s = self.stream;
        let context_span = self.timing.begin("context", None, n, s)?;
        // SAFETY: every buffer holds TAP_ROWS rows of its width; the stream orders the chain.
        unsafe {
            self.linear(at(&self.taps, first * width * 2), &self.fc, 0,
                self.fused.buffer.ptr, n, width, h)?;
            self.library.glm_dflash_rmsnorm(self.fused.buffer.ptr, self.hidden_norm.buffer.ptr,
                self.fused_norm.buffer.ptr, n, h, self.cfg.eps, s)?;
            for layer in &self.layers {
                let layer = layer.attention.gqa()?;
                let q_rows = self.cfg.heads * self.cfg.head_dim;
                self.linear(self.fused_norm.buffer.ptr, &layer.qkv, q_rows,
                    context.kv.buffer.ptr, n, h, 2 * kv)?;
                self.library.glm_dflash_qk_rope(context.kv.buffer.ptr, layer.q_norm.buffer.ptr,
                    layer.k_norm.buffer.ptr, self.context_positions.buffer.ptr, context.slots.buffer.ptr,
                    std::ptr::null_mut(), layer.k_ring.buffer.ptr, layer.v_ring.buffer.ptr, n, 0, self.cfg.kv_heads,
                    self.cfg.theta, self.cfg.eps, context.kv_cache,
                    self.cfg.head_dim, s)?;
            }
        }
        context.spans.written(spans);
        self.timing.end(context_span, s)?;
        Ok(())
    }

    /// Isolate context FC/norm arithmetic from cache placement and the m64 KV producer.
    #[cfg(any(test, feature = "test-support"))]
    pub fn mla_context_projection_readback(&self, first: usize, rows: usize) -> Result<[Vec<u8>; 2]> {
        ensure!(first + rows <= TAP_ROWS && rows > 0, "MLA projection diagnostic tap extent");
        let h = self.cfg.hidden;
        // SAFETY: the fixed tap span and both output arenas are admitted for TAP_ROWS.
        unsafe {
            self.project_context(first, rows)?;
            self.library.glm_dflash_rmsnorm(self.fused.buffer.ptr, self.hidden_norm.buffer.ptr,
                self.fused_norm.buffer.ptr, rows, h, self.cfg.eps, self.stream)?;
            self.library.cuda_stream_synchronize(self.stream)?;
        }
        let read = |buffer| -> Result<Vec<u8>> {
            let mut bytes = vec![0; rows * h * 2];
            self.library.copy_d2h_quiescent(&mut bytes, draft_view(buffer, 0, rows * h * 2)?)?;
            Ok(bytes)
        };
        Ok([read(self.fused.buffer)?, read(self.fused_norm.buffer)?])
    }

    /// Read only reachable committed records and explicitly initialized tap rows.
    #[cfg(any(test, feature = "test-support"))]
    pub fn mla_readback(&self, slot: usize, tap_rows: usize) -> Result<MlaReadback> {
        let DraftContext::Mla(context) = &self.context else { anyhow::bail!("MLA readback needs MLA context"); };
        ensure!(tap_rows <= TAP_ROWS, "MLA readback tap extent");
        let frontier @ (origin, end) = context.state.borrow().rings.frontier(slot)?;
        let (snapshot, copies, pages) = {
            let mut state = context.state.borrow_mut();
            let binding = state.bindings[slot].context("MLA readback slot is not bound")?;
            let (snapshot, copies) = state.pool.capture(binding)?;
            let pages = state.pool.attachment(snapshot)?.pages;
            (snapshot, copies, pages)
        };
        self.copy_mla_pages(&copies)?;
        // SAFETY: test-only readback retains all operands and their producing stream.
        self.drain_mla()?;
        let cache = context.layout.cache();
        let record_bytes = context.layout.paged_cache().record_bytes;
        let mut layers = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let DraftAttention::Mla(attention) = &layer.attention else { anyhow::bail!("mixed MLA layers"); };
            let bound = cache.layers[index].bind(slot, origin)?;
            let start = context.cfg.windows[index].map_or(origin, |window| origin.max(end.saturating_sub(window)));
            let mut bytes = Vec::with_capacity((end - start) * record_bytes);
            for position in start..end {
                let row = if context.cfg.windows[index].is_some() { bound.row(position)? } else {
                    let relative = position - origin;
                    pages[relative / 64].index as usize * 64 + relative % 64
                };
                let view = if let Some(split) = &context.split {
                    draft_view(split.cache(index, attention.cache.buffer, row / 64 % 2)?,
                        (row / 128 * 64 + row % 64) * record_bytes, record_bytes)?
                } else { draft_view(attention.cache.buffer, row * record_bytes, record_bytes)? };
                let mut row = vec![0; record_bytes];
                crate::shared::memory::device::Device { library: self.library, id: view.device_id }
                    .run(|| self.library.copy_d2h_quiescent(&mut row, view))?;
                bytes.extend(row);
            }
            layers.push(bytes);
        }
        let count = tap_rows * self.cfg.taps.len() * self.cfg.hidden * 2;
        let mut taps = vec![0; count];
        if count > 0 {
            self.library.copy_d2h_quiescent(&mut taps, crate::shared::prefix::view(self.taps.buffer, 0, count)?)?;
        }
        let mut window_owners = Vec::new();
        for (index, layout) in cache.layers.iter().enumerate() {
            if layout.window().is_none() { continue; }
            let mut bytes = Vec::new();
            for view in self.mla_window_layer_buffers(index, slot)? {
                let mut part = vec![0; view.bytes];
                crate::shared::memory::device::Device { library: self.library, id: view.device_id }
                    .run(|| self.library.copy_d2h_quiescent(&mut part, view))?;
                bytes.extend(part);
            }
            window_owners.push(bytes);
        }
        context.state.borrow_mut().pool.release_snapshot(snapshot)?;
        Ok(MlaReadback { frontier, layers, window_owners, taps })
    }

    pub fn drain_mla(&self) -> Result<()> {
        // SAFETY: request/turn barriers retain the common stream and all Context owners.
        unsafe { self.library.cuda_stream_synchronize(self.stream)?; }
        if let Some(split) = &self.head_split {
            split.peer.device.run(|| split.peer.drain_mla())?;
        }
        if let DraftContext::Mla(context) = &self.context {
            if let Some(split) = &context.split { split.drain()?; }
        }
        Ok(())
    }

    pub fn reset_context(&self, slot: usize, origin: usize) -> Result<()> {
        ensure!(slot < self.slots, "DFlash reset outside admitted slots");
        if let DraftContext::Gqa(context) = &self.context { context.spans.set(slot, None); }
        if let DraftContext::Mla(context) = &self.context {
            // SAFETY: rebind retires the old request before its pooled destinations are released.
            self.drain_mla()?;
            context.state.borrow_mut().reset(slot, origin)?;
            self.canonicalize_mla_windows(context, &[slot], &context.state.borrow().rings)?;
            if let Some(split) = &self.head_split {
                split.peer.device.run(|| split.peer.reset_context(slot, origin))?;
            }
        }
        Ok(())
    }

    fn canonicalize_mla_windows(&self, context: &MlaContext<'_>, slots: &[usize],
        rings: &cuteafd_loader_plan::formats::dflash::MlaDraftCacheState) -> Result<()> {
        let record = context.layout.paged_cache().record_bytes;
        for &slot in slots {
            for (index, layer) in self.layers.iter().enumerate() {
                let DraftAttention::Mla(layer) = &layer.attention else { anyhow::bail!("MLA draft layer mismatch"); };
                for rows in rings.window_slack(index, slot)? {
                    if let Some(split) = &context.split {
                        split.zero(&split.segments(index, layer.cache.buffer, rows)?)?;
                    } else {
                        let view = draft_view(layer.cache.buffer, rows.start * record, rows.len() * record)?;
                        // SAFETY: slack excludes retained rows; the owned stream retires prior readers first.
                        unsafe { self.library.cuda_zero_bytes_async(view, view.bytes, self.stream)?; }
                    }
                }
            }
        }
        Ok(())
    }

    /// No-copy host-only quarantine includes provisional suffix destinations.
    pub fn quarantine_mla_pages(&self, slot: usize) {
        if let DraftContext::Mla(context) = &self.context {
            let mut state = context.state.borrow_mut();
            if let Some(binding) = state.bindings.get(slot).copied().flatten() {
                state.pool.quarantine(binding).expect("live MLA binding belongs to its pool");
            }
        }
    }

    pub fn discard_context(&self, slot: usize) -> Result<()> {
        ensure!(slot < self.slots, "DFlash discard outside admitted slots");
        if let DraftContext::Mla(context) = &self.context {
            // SAFETY: cancellation cannot recycle pages still addressed by queued work.
            self.drain_mla()?;
            context.state.borrow_mut().discard(slot)?;
            if let Some(split) = &self.head_split {
                split.peer.device.run(|| split.peer.discard_context(slot))?;
            }
        }
        Ok(())
    }

    pub fn mla_frontier(&self, slot: usize) -> Result<(usize, usize)> {
        let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
        Ok(context.state.borrow().rings.frontier(slot)?)
    }

    pub fn mla_snapshot_buffers(&self) -> Result<Vec<CuteafdDeviceBuffer>> {
        let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
        let mut buffers = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            let DraftAttention::Mla(layer) = &layer.attention else { anyhow::bail!("MLA draft layer mismatch") };
            buffers.push(layer.cache.buffer);
            if let Some(split) = &context.split { buffers.push(split.cache(index, layer.cache.buffer, 0)?); }
        }
        Ok(buffers)
    }

    pub fn mla_draft_page_bytes(&self) -> usize {
        let DraftContext::Mla(context) = &self.context else { return 0 };
        context.layout.paged_cache().page_bytes()
    }

    pub fn copy_mla_windows(&self, slot: usize, marks: &[CuteafdDeviceBuffer], capture: bool) -> Result<()> {
        let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
        let windows = self.mla_window_buffers(slot)?;
        ensure!(windows.len() == marks.len(), "MLA window mark layer count");
        for (live, mark) in windows.into_iter().zip(marks) {
            ensure!(live.bytes == mark.bytes, "MLA window mark byte count");
            let (dst, src) = if capture { (*mark, live) } else { (live, *mark) };
            if let Some(split) = &context.split { split.copy(dst, src)?; }
            else {
                // SAFETY: family retains both window and mark owners until its drafter drain.
                unsafe { self.library.copy_d2d_async(dst, src, src.bytes, self.stream)?; }
            }
        }
        if !capture {
            if let Some(split) = &self.head_split {
                let peer_windows = split.peer.mla_window_buffers(slot)?;
                ensure!(peer_windows.len() == marks.len(), "TP2 MLA window mark layer count");
                for (peer_live, mark) in peer_windows.into_iter().zip(marks) {
                    ensure!(peer_live.bytes == mark.bytes, "TP2 MLA window mark byte count");
                    split.exchange.push_to(split.lead, DIRECT, mark.ptr, peer_live.ptr, mark.bytes)?;
                    split.exchange.wait(1 - split.lead, DIRECT)?;
                }
            }
        }
        Ok(())
    }

    /// Typed full-context attachment. The caller's existing positional mark must also
    /// retain `mla_window_segments(slot)`; a pages-only attachment is not a warm snapshot.
    pub fn capture_mla_pages(&self, slot: usize, frontier: usize, write_frontier: usize)
        -> std::result::Result<cuteafd_engine::prefix::DraftPageAttachment, cuteafd_engine::prefix::BoxError> {
        (|| -> Result<cuteafd_engine::prefix::DraftPageAttachment> {
            let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
            // SAFETY: the owned stream retires producers before snapshotting their canonical rows.
            self.drain_mla()?;
            let mut state = context.state.borrow_mut();
            let binding = state.bindings.get(slot).copied().flatten().context("unbound MLA draft slot")?;
            ensure!(state.pool.frontier(binding)?.1 == frontier, "MLA snapshot differs from committed frontier");
            let (snapshot, copies) = state.pool.capture_writable(binding, write_frontier)?;
            let attachment = state.pool.attachment(snapshot)?;
            drop(state);
            if let Err(error) = self.copy_mla_pages(&copies) {
                // A failed copy may have queued work. Do not release its destinations unless drained.
                // SAFETY: all copies use this drafter's owned stream.
                if self.drain_mla().is_ok() {
                    context.state.borrow_mut().pool.release_snapshot(snapshot)?;
                }
                return Err(error);
            }
            Ok(attachment)
        })().map_err(box_draft_page_error)
    }

    pub fn release_mla_pages(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<()> {
            let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
        // SAFETY: the family also retires its host-copy stream before calling this hook.
        self.drain_mla()?;
        let mut state = context.state.borrow_mut();
        state.pool.check_attachment(attachment)?;
        Ok(state.pool.release_snapshot(attachment.snapshot)?)
    }

    pub fn mla_pages_valid(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool {
        let DraftContext::Mla(context) = &self.context else { return false };
        context.state.borrow().pool.check_attachment(attachment).is_ok()
    }

    pub fn mla_pages_revocable(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> bool {
        let DraftContext::Mla(context) = &self.context else { return false };
        context.state.borrow().pool.snapshot_revocable(attachment.snapshot)
    }

    pub fn retain_mla_pages(&self, attachment: &cuteafd_engine::prefix::DraftPageAttachment) -> Result<()> {
            let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
        let mut state = context.state.borrow_mut();
        state.pool.check_attachment(attachment)?;
        Ok(state.pool.retain_snapshot(attachment.snapshot)?)
    }

    /// The slot's live draft page reservation (`None` for windowed drafters).
    pub fn mla_reservation(&self, slot: usize) -> Option<cuteafd_engine::reserve::DraftDemand> {
        let DraftContext::Mla(context) = &self.context else { return None };
        let state = context.state.borrow();
        let binding = state.bindings.get(slot).copied().flatten()?;
        state.pool.reservation(binding, self.cfg.block).ok()
    }
    pub fn mla_lifetime_rows(&self) -> Option<usize> {
        let DraftContext::Mla(context) = &self.context else { return None };
        Some(context.state.borrow().pool.lifetime_rows(self.cfg.block))
    }
    pub fn mla_reservable(&self) -> Option<usize> {
        let DraftContext::Mla(context) = &self.context else { return None };
        Some(context.state.borrow().pool.reservable())
    }
    pub fn mla_admission(&self, origin: usize) -> Option<cuteafd_engine::reserve::DraftDemand> {
        matches!(self.context, DraftContext::Mla(_)).then(|| cuteafd_engine::reserve::DraftDemand {
            origin, headroom: self.cfg.block.div_ceil(cuteafd_engine::prefix::DRAFT_PAGE_ROWS) + 1, held: 0 })
    }

    pub fn admit_mla_pages(&self, slot: usize, capacity: usize) -> std::result::Result<(), cuteafd_engine::prefix::BoxError> {
        (|| -> Result<()> {
            let DraftContext::Mla(context) = &self.context else { return Ok(()) };
            let mut state = context.state.borrow_mut();
            let binding = state.bindings.get(slot).copied().flatten().context("unbound MLA draft slot")?;
            Ok(state.pool.admit(binding, capacity, self.cfg.block)?)
        })().map_err(box_draft_page_error)
    }

    pub fn promote_mla_pages(&self, saved: &cuteafd_engine::prefix::DraftPageAttachment)
        -> std::result::Result<cuteafd_engine::prefix::DraftPageAttachment, cuteafd_engine::prefix::BoxError> {
        (|| -> Result<cuteafd_engine::prefix::DraftPageAttachment> {
            let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
            Ok(context.state.borrow_mut().pool.promote(saved)?)
        })().map_err(box_draft_page_error)
    }

    /// Caller restores window segments from its positional mark before publishing the binding.
    pub fn restore_mla_pages(&self, slot: usize,
        attachment: &cuteafd_engine::prefix::DraftPageAttachment, write_frontier: usize) -> std::result::Result<(), cuteafd_engine::prefix::BoxError> {
        (|| -> Result<()> {
            let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
            // SAFETY: retire the previous request before replacing its ownership.
            self.drain_mla()?;
            let mut state = context.state.borrow_mut();
            state.pool.check_attachment(attachment)?;
            let rings = state.restored_rings(slot, attachment.origin, attachment.frontier)?;
            state.discard(slot)?;
            state.pool.pin_snapshot(attachment.snapshot)?;
            let (binding, copies) = match state.pool.restore_writable(slot, attachment.snapshot,
                attachment.frontier, write_frontier) {
                Ok(restored) => restored,
                Err(error) => { state.pool.unpin_snapshot(attachment.snapshot)?; return Err(error.into()); }
            };
            state.bindings[slot] = Some(binding);
            drop(state);
            let copied = self.copy_mla_pages(&copies);
            // SAFETY: retain the source pin and live destinations until every restore copy retires.
            // A failed drain deliberately leaves the pin/ownership quarantined in the pool.
            self.drain_mla()?;
            context.state.borrow_mut().pool.unpin_snapshot(attachment.snapshot)?;
            copied?;
            context.state.borrow_mut().rings = rings;
            Ok(())
        })().map_err(box_draft_page_error)
    }

    /// Binds `slot` at the canonical frontier `(0, frontier)` of a drafter whose every layer is a
    /// window ring (no pooled pages): the caller has already copied the saved window rows back
    /// ([`Self::copy_mla_windows`]); producers resume at `frontier`. A drafter with pooled pages
    /// restores through [`Self::restore_mla_pages`], which validates its rings the same way.
    pub fn restore_mla_windows(&self, slot: usize, frontier: usize) -> Result<()> {
        let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
        ensure!(context.layout.paged_cache().full_layers == 0,
            "a drafter with pooled pages restores through its page attachment");
        // SAFETY: retire the previous request and the window copies before rebinding the slot.
        self.drain_mla()?;
        context.state.borrow_mut().restore_windows(slot, frontier)?;
        if let Some(split) = &self.head_split {
            split.peer.device.run(|| split.peer.restore_mla_windows(slot, frontier))?;
        }
        Ok(())
    }

    /// Inkling Mini binds a whole GQA DFlash body, with per-layer K and V rings.
    pub fn golden_gqa_owners(&self) -> Vec<crate::shared::golden_kv::Owner> {
        assert!(matches!(&self.context, DraftContext::Gqa(_)) && self.head_split.is_none());
        (0..self.layers.len()).map(|layer| crate::shared::golden_kv::owner(
            0, "window", layer, "whole", self.draft_records())).collect()
    }

    /// The state a prefix snapshot retains for this drafter: MLA latents, or GQA K and V planes.
    pub fn draft_records(&self) -> cuteafd_core::DraftRecords {
        let kv = match &self.context {
            DraftContext::Mla(context) => cuteafd_core::KvRecords::Mla { layout: context.layout.cache_format(),
                latent: context.cfg.mla.kv_rank, rope: context.cfg.mla.rope },
            DraftContext::Gqa(context) => cuteafd_core::KvRecords::gqa_serving_planes(context.kv_cache.planes(), self.cfg.kv_heads, self.cfg.head_dim),
        };
        cuteafd_core::DraftRecords::new(cuteafd_core::DraftSpecies::Dflash, kv)
    }

    /// Whether this is an MLA drafter whose every layer is a window ring (its warm state is the
    /// rings and frontier, carried in a prefix mark, not pooled pages).
    pub fn mla_windows_only(&self) -> bool {
        matches!(&self.context, DraftContext::Mla(context) if context.layout.paged_cache().full_layers == 0)
    }

    pub fn mla_page_segments(&self, page: cuteafd_engine::prefix::DraftPageId)
        -> Result<Vec<cuteafd_hostcache::copy::DeviceRange>> {
            let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
        let page_bytes = context.layout.paged_cache().page_rows * context.layout.paged_cache().record_bytes;
        ensure!((page.index as usize) < context.layout.paged_cache().pages, "MLA draft page outside pool");
        self.layers.iter().zip(&context.layout.cache().layers).enumerate()
            .filter(|(_, (_, layout))| layout.window().is_none())
            .map(|(index, (layer, _))| {
                let DraftAttention::Mla(layer) = &layer.attention else { anyhow::bail!("MLA draft layer mismatch") };
                let buffer = if let Some(split) = &context.split {
                    draft_view(split.cache(index, layer.cache.buffer, page.index as usize % 2)?,
                        page.index as usize / 2 * page_bytes, page_bytes)?
                } else { draft_view(layer.cache.buffer, page.index as usize * page_bytes, page_bytes)? };
                Ok(cuteafd_hostcache::copy::DeviceRange { addr: buffer.ptr as u64, bytes: buffer.bytes })
            }).collect()
    }

    fn mla_window_layer_buffers(&self, index: usize, slot: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
        let DraftAttention::Mla(layer) = &self.layers[index].attention else { anyhow::bail!("MLA draft layer mismatch") };
        let view = context.layout.window_view(index, slot)?;
        if let Some(split) = &context.split {
            let record = context.layout.paged_cache().record_bytes;
            let mut buffers = Vec::new();
            // Marks use logical page order, not owner order. Odd-sized windows
            // change starting owner between slots, but must keep the same wire layout.
            for first in (view.offset / record..(view.offset + view.bytes) / record).step_by(64) {
                buffers.extend(split.segments(index, layer.cache.buffer, first..first + 64)?);
            }
            Ok(buffers)
        } else { Ok(vec![bind_draft_view(layer.cache.buffer, &view)?]) }
    }

    pub fn mla_window_buffers(&self, slot: usize) -> Result<Vec<CuteafdDeviceBuffer>> {
        let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
        ensure!(slot < self.slots, "MLA draft window slot outside capacity");
        let mut buffers = Vec::new();
        for (index, layout) in context.layout.cache().layers.iter().enumerate() {
            if layout.window().is_some() { buffers.extend(self.mla_window_layer_buffers(index, slot)?); }
        }
        Ok(buffers)
    }

    pub fn mla_window_segments(&self, slot: usize)
        -> Result<Vec<cuteafd_hostcache::copy::DeviceRange>> {
        Ok(self.mla_window_buffers(slot)?.into_iter().map(|buffer|
            cuteafd_hostcache::copy::DeviceRange { addr: buffer.ptr as u64, bytes: buffer.bytes }).collect())
    }

    fn copy_mla_pages(&self, copies: &[cuteafd_engine::prefix::TailCopy]) -> Result<()> {
            let DraftContext::Mla(context) = &self.context else { anyhow::bail!("not an MLA drafter") };
        let bytes_per_row = context.layout.paged_cache().record_bytes;
        let page_bytes = context.layout.paged_cache().page_rows * bytes_per_row;
        for copy in copies {
            for (index, (layer, layout)) in self.layers.iter().zip(&context.layout.cache().layers).enumerate() {
                if layout.window().is_some() { continue; }
                let DraftAttention::Mla(layer) = &layer.attention else { anyhow::bail!("MLA draft layer mismatch") };
                let bytes = copy.rows * bytes_per_row;
                if let Some(split) = &context.split {
                    let from = draft_view(split.cache(index, layer.cache.buffer, copy.from as usize % 2)?,
                        copy.from as usize / 2 * page_bytes, bytes)?;
                    let to = draft_view(split.cache(index, layer.cache.buffer, copy.to as usize % 2)?,
                        copy.to as usize / 2 * page_bytes, bytes)?;
                    split.copy(to, from)?;
                } else {
                    let from = draft_view(layer.cache.buffer, copy.from as usize * page_bytes, bytes)?;
                    let to = draft_view(layer.cache.buffer, copy.to as usize * page_bytes, bytes)?;
                    // SAFETY: allocator owns both checked ranges until the family's retirement barrier.
                    unsafe { self.library.copy_d2d_async(to, from, bytes, self.stream)?; }
                }
            }
        }
        Ok(())
    }

    /// The end of a context update whose launches are queued: the windows' canonical copies, the pages and the rings.
    fn finish_update(&self, context: &MlaContext<'_>, rows: &[ContextRow], plan: MlaContextUpdate, lease: MlaPageLease<'_, '_>)
        -> Result<()> {
        let slots = rows.iter().map(|row| row.slot).collect::<std::collections::BTreeSet<_>>()
            .into_iter().collect::<Vec<_>>();
        self.canonicalize_mla_windows(context, &slots, &plan.next)?;
        lease.commit()?;
        context.state.borrow_mut().rings = plan.next;
        Ok(())
    }

    fn update_mla(&self, context: &MlaContext<'a>, rows: &[ContextRow], rotary: Option<&[Rotary]>,
        ready: impl FnOnce() -> Result<()>) -> Result<()> {
        let (plan, reservations) = MlaContextUpdate::checked_paged(&mut context.state.borrow_mut(), &context.layout, rows)?;
        // From here on a refusal gives the reserved pages back.
        let lease = MlaPageLease { context, library: self.library, stream: self.stream, reservations };
        if let Some(steps) = &self.steps {
            let positions = rotary_axes(&plan.positions, plan.first, rows, rotary)?;
            let n = positions.len();
            ensure!(self.context_positions.buffer.bytes >= n * 24, "the drafter's context positions have one axis");
            // As below: the rows' positions and the first layer's ring rows are staged before the taps are waited for.
            self.put(&self.context_positions, bytes_of(&positions))?;
            self.put(&context.slots, bytes_of(&plan.slots[0]))?;
            ready()?;
            let span = self.timing.begin("context", None, n, self.stream)?;
            steps.fuse(self, plan.first, n)?;
            for layer in 0..self.layers.len() {
                if layer > 0 { self.put(&context.slots, bytes_of(&plan.slots[layer]))?; }
                steps.write_context(self, context, layer, n)?;
            }
            self.timing.end(span, self.stream)?;
            return self.finish_update(context, rows, plan, lease);
        }
        let positions = rotary_positions(&plan.positions, plan.first, rows, rotary)?;
        let workspace = self.workspace.borrow();
        let w = workspace.as_ref().context("MLA draft requires admitted workspace")?;
        let AttentionWorkspace::Mla(attention) = &w.attention else { anyhow::bail!("MLA draft workspace mismatch") };
        let n = plan.positions.len();
        let h = self.cfg.hidden;
        // Preflight every layer and m64 chunk before the first cache mutation.
        let mut batches = Vec::with_capacity(self.layers.len());
        for layer in &self.layers {
            let DraftAttention::Mla(layer) = &layer.attention else { anyhow::bail!("MLA draft layer mismatch") };
            let mut chunks = Vec::new();
            for offset in (0..n).step_by(64) {
                let rows = (n - offset).min(64);
                let views = context.layout.context_views(offset, rows)?;
                let b = attention.batch(context, layer, rows, 0, 0,
                    bind_draft_view(self.fused_norm.buffer, &views[0])?, w.delta.buffer,
                    bind_draft_view(context.slots.buffer, &views[1])?,
                    bind_draft_view(self.context_positions.buffer, &views[2])?)?;
                let b = if let Some(split) = &context.split { split.producer(b)? } else { b };
                layer.program()?.check_produce(layer.weights(), b)?;
                chunks.push(b);
            }
            batches.push(chunks);
        }
        self.put(&self.context_positions, bytes_of(&positions))?;
        self.put(&context.slots, bytes_of(&plan.slots[0]))?;
        ready()?;
        let span = self.timing.begin("context", None, n, self.stream)?;
        // SAFETY: checked tap span and admitted full-sized common arenas; one ordered stream.
        unsafe {
            self.project_context(plan.first, n)?;
            self.library.glm_dflash_rmsnorm(self.fused.buffer.ptr, self.hidden_norm.buffer.ptr,
                self.fused_norm.buffer.ptr, n, h, self.cfg.eps, self.stream)?;
        }
        for (index, (layer, chunks)) in self.layers.iter().zip(batches).enumerate() {
            let DraftAttention::Mla(layer) = &layer.attention else { unreachable!() };
            if index > 0 {
                // ordered copy fence, not a compute drain; the staging owner retains its bytes.
                self.put(&context.slots, bytes_of(&plan.slots[index]))?;
            }
            for (chunk, batch) in chunks.into_iter().enumerate() {
                if let Some(split) = &context.split { split.producer_slots(batch.rows)?; }
                layer.program()?.produce(layer.weights(), batch, self.stream)?;
                if let Some(split) = &context.split {
                    split.scatter_update(index, layer.cache.buffer,
                        &plan.slots[index][chunk * 64..chunk * 64 + batch.rows], &self.timing)?;
                }
            }
        }
        self.timing.end(span, self.stream)?;
        self.finish_update(context, rows, plan, lease)
    }

    fn put(&self, dev: &Dev<'_>, bytes: &[u8]) -> Result<()> {
        ensure!(bytes.len() <= dev.buffer.bytes, "table exceeds its buffer");
        // SAFETY: metadata consumers and overwrites share the owned drafter
        // stream; pinned staging survives through the upload completion event.
        unsafe { self.library.copy_h2d_ordered(dev.buffer, bytes, self.stream) }
    }

    pub fn require_live(&self) -> Result<()> {
        self.head_split.as_ref().map_or(Ok(()), |split| split.exchange.require_live())
    }

    pub fn publish_abort_head_split(&self) -> Result<()> {
        match &self.head_split {
            Some(split) if split.exchange.terminal_state() == crate::shared::peer_split::TerminalState::Active => {
                split.exchange.publish_abort()
            }
            _ => Ok(()),
        }
    }

    fn checked_head_split<T>(&self, work: impl FnOnce() -> Result<T>) -> Result<T> {
        self.require_live()?;
        let result = work();
        if result.is_err() {
            if let Some(split) = &self.head_split {
                // Unmatched peer waits must observe abort before the family drains or releases owners.
                if split.exchange.terminal_state() == crate::shared::peer_split::TerminalState::Active {
                    if let Err(error) = split.exchange.publish_abort() {
                        self.library.quarantine_module_after_failed_drain();
                        return Err(error.context("TP2 DFlash abort publication failed"));
                    }
                }
            }
        }
        result
    }

    fn forward_tp2(&self, w: &Workspace<'a>, split: &GqaHeadSplit<'a,DflashDrafter<'a>>, positions: &[i64],
        tables: &[i32], sequences: usize, max_keys: usize) -> Result<()> {
        let rows = sequences * self.cfg.block;
        let h = self.cfg.hidden;
        let peer_work = split.peer.workspace.borrow();
        let pw = peer_work.as_ref().context("TP2 draft workspace not primed")?;
        split.peer.device.run(|| {
            split.peer.put(&pw.positions, bytes_of(positions))?;
            split.peer.put(&pw.attention.gqa()?.tables, bytes_of(tables))
        })?;
        split.exchange.push_to(split.lead, DIRECT, w.h.buffer.ptr, pw.h.buffer.ptr, rows * h * 2)?;
        split.exchange.wait(1 - split.lead, DIRECT)?;
        split.peer.device.run(|| {
            // SAFETY: peer residual and normalized arenas cover this admitted block.
            unsafe { self.library.glm_dflash_rmsnorm(pw.h.buffer.ptr, split.peer.layers[0].input_norm.buffer.ptr,
                pw.n.buffer.ptr, rows, h, self.cfg.eps, split.peer.stream) }
        })?;
        for index in 0..self.layers.len() {
            self.gqa_attention_partial(w, index, sequences, max_keys)?;
            split.peer.device.run(|| split.peer.gqa_attention_partial(pw, index, sequences, max_keys))?;
            Self::reduce_gqa(split, [w, pw], rows * h)?;
            self.gqa_ffn_partial(w, index, rows, split.reduced.buffer.ptr)?;
            split.peer.device.run(|| split.peer.gqa_ffn_partial(pw, index, rows, split.peer_reduced.buffer.ptr))?;
            Self::reduce_gqa(split, [w, pw], rows * h)?;
            self.gqa_finish_layer(w, index, rows, split.reduced.buffer.ptr)?;
            split.peer.device.run(|| split.peer.gqa_finish_layer(pw, index, rows, split.peer_reduced.buffer.ptr))?;
        }
        split.exchange.signal(1 - split.lead, DIRECT)?;
        split.exchange.wait(split.lead, DIRECT)
    }

    fn gqa_attention_partial(&self, w: &Workspace<'_>, index: usize, sequences: usize, max_keys: usize) -> Result<()> {
        let c = &self.cfg;
        let rows = sequences * c.block;
        let layer = &self.layers[index];
        let a = layer.attention.gqa()?;
        let attention = w.attention.gqa()?;
        let LayerBody::Dflash { attn_conv, attn_base, .. } = &layer.body else {
            anyhow::bail!("head-split GQA requires the DFlash block body");
        };
        let DraftContext::Gqa(gqa) = &self.context else { anyhow::bail!("head-split GQA requires GQA context"); };
        let d = w.dflash()?;
        // SAFETY: rank-local projections and KV share the checked local geometry.
        unsafe {
            self.linear(w.n.buffer.ptr, attn_conv, 0, d.dynamic.buffer.ptr, rows, c.hidden, c.conv_width())?;
            self.library.glm_dflash_conv(w.n.buffer.ptr, d.dynamic.buffer.ptr, attn_base.buffer.ptr,
                d.conv.buffer.ptr, rows, c.block, c.hidden, c.group, self.stream)?;
            self.linear(d.conv.buffer.ptr, &a.qkv, 0, attention.qkv.buffer.ptr, rows, c.hidden, c.qkv_width())?;
            self.library.glm_dflash_qk_rope(attention.qkv.buffer.ptr, a.q_norm.buffer.ptr, a.k_norm.buffer.ptr,
                w.positions.buffer.ptr, std::ptr::null(), attention.q.buffer.ptr, attention.k.buffer.ptr,
                attention.v.buffer.ptr, rows, c.heads, c.kv_heads, c.theta, c.eps, cuteafd_core::WindowedPlaneKvLayout::Bf16, c.head_dim, self.stream)?;
            self.library.glm_dflash_attention(attention.q.buffer.ptr, attention.k.buffer.ptr, attention.v.buffer.ptr,
                a.k_ring.buffer.ptr, a.v_ring.buffer.ptr, attention.tables.buffer.ptr,
                at(&attention.tables, sequences * 4), at(&attention.tables, sequences * 8),
                attention.attn.buffer.ptr, attention.scratch.buffer.ptr, sequences, c.block, c.heads, c.kv_heads,
                RING, max_keys, if c.row_window { c.window } else { 0 }, c.causal, 1.0 / (c.head_dim as f32).sqrt(),
                gqa.kv_cache, c.head_dim, self.stream)?;
            self.linear(attention.attn.buffer.ptr, &a.o, 0, w.delta.buffer.ptr, rows, c.heads * c.head_dim, c.hidden)
        }
    }

    fn gqa_ffn_partial(&self, w: &Workspace<'_>, index: usize, rows: usize, delta: *const c_void) -> Result<()> {
        let c = &self.cfg;
        let layer = &self.layers[index];
        let LayerBody::Dflash { attn_base, mlp_conv, mlp_base, .. } = &layer.body else {
            anyhow::bail!("head-split GQA requires the DFlash block body");
        };
        let d = w.dflash()?;
        // SAFETY: reduced full-hidden attention feeds replicated convolution and rank-local MLP.
        unsafe {
            self.library.glm_dflash_conv_residual_norm(delta, d.dynamic.buffer.ptr, attn_base.buffer.ptr,
                w.h.buffer.ptr, layer.post_norm.buffer.ptr, w.h.buffer.ptr, w.n.buffer.ptr,
                rows, c.block, c.hidden, c.group, c.eps, self.stream)?;
            self.linear(w.n.buffer.ptr, mlp_conv, 0, d.dynamic.buffer.ptr, rows, c.hidden, c.conv_width())?;
            self.library.glm_dflash_conv(w.n.buffer.ptr, d.dynamic.buffer.ptr, mlp_base.buffer.ptr, d.conv.buffer.ptr,
                rows, c.block, c.hidden, c.group, self.stream)?;
            self.linear(d.conv.buffer.ptr, &layer.gate_up, 0, w.gate_up.buffer.ptr, rows, c.hidden, 2 * c.intermediate)?;
            self.library.glm_dflash_silu_mul(w.gate_up.buffer.ptr, w.act.buffer.ptr, rows, c.intermediate, self.stream)?;
            self.linear(w.act.buffer.ptr, &layer.down, 0, w.delta.buffer.ptr, rows, c.intermediate, c.hidden)
        }
    }

    fn gqa_finish_layer(&self, w: &Workspace<'_>, index: usize, rows: usize, delta: *const c_void) -> Result<()> {
        let c = &self.cfg;
        let LayerBody::Dflash { mlp_base, .. } = &self.layers[index].body else {
            anyhow::bail!("head-split GQA requires the DFlash block body");
        };
        let next = self.layers.get(index + 1).map_or(self.norm.buffer.ptr, |layer| layer.input_norm.buffer.ptr);
        // SAFETY: reduced full-hidden MLP and replicated residual/norm have matching extents.
        unsafe { self.library.glm_dflash_conv_residual_norm(delta, w.dflash()?.dynamic.buffer.ptr, mlp_base.buffer.ptr,
            w.h.buffer.ptr, next, w.h.buffer.ptr, w.n.buffer.ptr, rows, c.block, c.hidden, c.group, c.eps, self.stream) }
    }

    fn reduce_gqa(split: &GqaHeadSplit<'_,DflashDrafter<'_>>, work: [&Workspace<'_>; 2], elements: usize) -> Result<()> {
        split.reduce([work[0].delta.buffer,work[1].delta.buffer],elements)
    }

    fn forward_mla_tp2(&self, w: &Workspace<'a>, split: &GqaHeadSplit<'a, DflashDrafter<'a>>,
        context: &MlaContext<'a>, lead_batches: &[Vec<cuteafd_loader_plan::formats::dflash::MlaDraftCacheBatch>],
        sequences: &[DraftSeq]) -> Result<()> {
        let rows = sequences.len() * self.cfg.block;
        let h = self.cfg.hidden;
        let peer_work = split.peer.workspace.borrow();
        let pw = peer_work.as_ref().context("TP2 MLA draft workspace not primed")?;
        let DraftContext::Mla(peer_context) = &split.peer.context else {
            anyhow::bail!("TP2 MLA peer has non-MLA context");
        };
        let AttentionWorkspace::Mla(peer_attention) = &pw.attention else {
            anyhow::bail!("TP2 MLA peer has non-MLA workspace");
        };
        // Preflight peer frontiers and every layer/chunk before mutating either cache.
        let requests = sequences.iter().map(|seq| cuteafd_loader_plan::formats::dflash::MlaDraftCacheRequest {
            slot: seq.slot, position: seq.position, valid_from: seq.valid_from }).collect::<Vec<_>>();
        let peer_batches = {
            let state = peer_context.state.borrow();
            let mut all = Vec::with_capacity(split.peer.layers.len());
            for (index, layer) in split.peer.layers.iter().enumerate() {
                let DraftAttention::Mla(layer) = &layer.attention else { anyhow::bail!("TP2 MLA peer layer mismatch") };
                let chunks = state.block_batches(index, &requests, &[], false)?;
                for chunk in &chunks {
                    let chunk_rows = chunk.positions.len();
                    let views = peer_context.layout.block_views(chunk.first_sequence, chunk_rows)?;
                    let batch = peer_attention.batch(peer_context, layer, chunk_rows, chunk.lengths.len(),
                        chunk.page_table_width, block_input(pw, &views[0])?, bind_draft_view(pw.delta.buffer, &views[1])?,
                        peer_attention.slots.buffer, peer_attention.positions.buffer)?;
                    layer.program()?.check_launch(layer.weights(), batch)?;
                }
                all.push(chunks);
            }
            all
        };
        split.exchange.push_to(split.lead, DIRECT, w.h.buffer.ptr, pw.h.buffer.ptr, rows * h * 2)?;
        split.exchange.wait(1 - split.lead, DIRECT)?;
        split.peer.device.run(|| {
            // SAFETY: peer residual and normalized arenas cover this admitted block.
            unsafe { self.library.glm_dflash_rmsnorm(pw.h.buffer.ptr, split.peer.layers[0].input_norm.buffer.ptr,
                pw.n.buffer.ptr, rows, h, self.cfg.eps, split.peer.stream) }
        })?;
        for index in 0..self.layers.len() {
            let layer_span = self.timing.begin("layer", Some(index), rows, self.stream)?;
            self.mla_attention_layer(w, context, index, &lead_batches[index])?;
            split.peer.device.run(|| split.peer.mla_attention_layer(pw, peer_context, index, &peer_batches[index]))?;
            Self::reduce_gqa(split, [w, pw], rows * h)?;
            self.plain_ffn_partial(w, index, rows, split.reduced.buffer.ptr)?;
            split.peer.device.run(|| split.peer.plain_ffn_partial(pw, index, rows, split.peer_reduced.buffer.ptr))?;
            Self::reduce_gqa(split, [w, pw], rows * h)?;
            self.plain_finish_layer(w, index, rows, split.reduced.buffer.ptr)?;
            split.peer.device.run(|| split.peer.plain_finish_layer(pw, index, rows, split.peer_reduced.buffer.ptr))?;
            self.timing.end(layer_span, self.stream)?;
        }
        split.exchange.signal(1 - split.lead, DIRECT)?;
        split.exchange.wait(split.lead, DIRECT)
    }

    fn mla_attention_layer(&self, w: &Workspace<'_>, context: &MlaContext<'_>, index: usize,
        chunks: &[cuteafd_loader_plan::formats::dflash::MlaDraftCacheBatch]) -> Result<()> {
        let DraftAttention::Mla(a) = &self.layers[index].attention else { anyhow::bail!("MLA draft layer mismatch") };
        let AttentionWorkspace::Mla(attention) = &w.attention else { anyhow::bail!("MLA draft workspace mismatch") };
        for chunk in chunks {
            self.put(&attention.positions, bytes_of(&chunk.positions))?;
            self.put(&attention.slots, bytes_of(&chunk.slots))?;
            self.put(&attention.lengths, bytes_of(&chunk.lengths))?;
            self.put(&attention.query_offsets, bytes_of(&chunk.query_offsets))?;
            self.put(&a.page_table, bytes_of(&chunk.page_table))?;
            let chunk_rows = chunk.positions.len();
            let views = context.layout.block_views(chunk.first_sequence, chunk_rows)?;
            let batch = attention.batch(context, a, chunk_rows, chunk.lengths.len(), chunk.page_table_width,
                block_input(w, &views[0])?, bind_draft_view(w.delta.buffer, &views[1])?,
                attention.slots.buffer, attention.positions.buffer)?;
            a.program()?.launch(a.weights(), batch, self.stream)?;
        }
        Ok(())
    }

    fn plain_ffn_partial(&self, w: &Workspace<'_>, index: usize, rows: usize, delta: *const c_void) -> Result<()> {
        let c = &self.cfg;
        let layer = &self.layers[index];
        // SAFETY: reduced full-hidden attention feeds replicated residual/norm and rank-local SwiGLU MLP.
        unsafe {
            self.library.glmf_dspark_add_rmsnorm(w.h.buffer.ptr, delta, layer.post_norm.buffer.ptr,
                w.h.buffer.ptr, w.n.buffer.ptr, rows, c.hidden, c.eps, self.stream)?;
            self.linear(w.n.buffer.ptr, &layer.gate_up, 0, w.gate_up.buffer.ptr, rows, c.hidden, 2 * c.intermediate)?;
            self.library.glm_dflash_silu_mul(w.gate_up.buffer.ptr, w.act.buffer.ptr, rows, c.intermediate, self.stream)?;
            self.linear(w.act.buffer.ptr, &layer.down, 0, w.delta.buffer.ptr, rows, c.intermediate, c.hidden)
        }
    }

    fn plain_finish_layer(&self, w: &Workspace<'_>, index: usize, rows: usize, delta: *const c_void) -> Result<()> {
        let c = &self.cfg;
        let next = self.layers.get(index + 1).map_or(self.norm.buffer.ptr, |layer| layer.input_norm.buffer.ptr);
        // SAFETY: reduced full-hidden MLP and replicated residual/norm have matching extents.
        unsafe { self.library.glmf_dspark_add_rmsnorm(w.h.buffer.ptr, delta, next,
            w.h.buffer.ptr, w.n.buffer.ptr, rows, c.hidden, c.eps, self.stream) }
    }

    /// Shared startup path for every serving DFlash family; diagnostics may
    /// still allocate their GQA workspace lazily. Priming never borrows a target.
    pub fn prepare_workspace(&self) -> Result<()> {
        self.prime_remote()
    }

    /// Prime common and typed attention compute before any bridge wait. Only
    /// startup uses zero inputs/logits; all cache bindings return to cold state.
    pub fn prime_remote(&self) -> Result<()> {
        if self.startup_primed.get() { return Ok(()); }
        let result = self.prime_isolated();
        if result.is_err() {
            // Startup still owns all operands, including both Context exchange streams.
            if self.drain_mla().is_err() {
                self.library.quarantine_module_after_failed_drain();
            }
        }
        result
    }

    fn prime_isolated(&self) -> Result<()> {
        self.prime_rank(true)
    }

    fn prime_rank(&self, paired: bool) -> Result<()> {
        if paired {
            if let Some(split) = &self.head_split {
                // First-use module loading may synchronize a context: warm both
                // ranks independently before either can enqueue a peer wait.
                self.prime_rank(false)?;
                self.startup_primed.set(false);
                split.peer.device.run(|| split.peer.prime_remote())?;
                for (rank, owner) in [self, &*split.peer].iter().enumerate() {
                    let workspace = owner.workspace.borrow();
                    let work = workspace.as_ref().context("TP2 startup workspace missing")?;
                    let reduced = if rank == 0 { &split.reduced } else { &*split.peer_reduced };
                    split.exchange.add(rank ^ split.lead, work.delta.buffer.ptr, work.h.buffer.ptr, reduced.buffer.ptr, 128)?;
                }
                self.drain_mla()?;
            }
        }
        if self.workspace.borrow().is_none() {
            ensure!(matches!(self.context, DraftContext::Gqa(_)), "MLA draft lost its admitted workspace");
            *self.workspace.borrow_mut() = Some(self.workspace(self.max_sequences)?);
        }
        self.prime_metadata()?;
        // A window's worth of context and one block behind it, or what a shorter compiled context holds. A context of
        // exactly one block holds no row before it: one row is written and dropped again, and the block starts at 0.
        let primed = match &self.context {
            DraftContext::Mla(context) => {
                let compiled = context.layout.program().context;
                ensure!(compiled >= self.cfg.block, "the drafter's context of {compiled} rows holds no block of {}", self.cfg.block);
                TAP_ROWS.min(compiled - self.cfg.block)
            }
            DraftContext::Gqa(_) => TAP_ROWS,
        };
        if matches!(self.context, DraftContext::Mla(_)) { self.reset_context(0, 0)?; }
        self.library.cuda_zero_bytes(self.taps.buffer, self.taps.buffer.bytes)?;
        let context_rows = (0..primed.max(1)).map(|tap_row| ContextRow { tap_row, slot: 0,
            position: tap_row }).collect::<Vec<_>>();
        if paired { self.update(&context_rows)?; }
        else { self.update_with(&context_rows, || Ok(()))?; }
        if matches!(self.context, DraftContext::Mla(_)) {
            for slot in 0..self.slots { self.reset_context(slot, primed)?; }
        }
        // SAFETY: this drafter owns its live startup stream.
        unsafe { self.library.cuda_stream_synchronize(self.stream)?; }
        let input = |_: &[u32], out: CuteafdDeviceBuffer, stream: *mut c_void| {
            // SAFETY: the draft workspace and its startup stream are live.
            unsafe { self.library.cuda_zero_bytes_async(out, out.bytes, stream) }
        };
        for count in 1..=self.max_sequences {
            let sequences = (0..count).map(|slot| DraftSeq { slot, anchor: self.cfg.mask_token,
                position: primed, valid_from: primed }).collect::<Vec<_>>();
            let head = |_: *const c_void, out: *mut f32, rows: usize, stream: *mut c_void| {
                let bytes = rows * self.cfg.vocab * 4;
                // SAFETY: initialized scratch logits precede selection on this stream.
                unsafe { self.library.cuda_zero_bytes_async(CuteafdDeviceBuffer { ptr: out.cast(), bytes,
                    ..Default::default() }, bytes, stream) }
            };
            let head: HeadLaunch<'_> = Box::new(head);
            self.draft_from_rank(&sequences, None, DraftInput::Launch(&input), HeadCall::Launch(&head), true, paired)?;
        }
        if matches!(self.head_ops, DraftHeadOps::Selector { .. }) {
            // Prime packed head compaction, top-k, and candidate-selection CUDA kernels
            // (`sm_copy_regions`, `dflash_topk_packed`, `dflash_select_packed`) and small/max-M
            // selector projection tiles at startup so the first live request never lazy-loads.
            let mut packed_counts = vec![1usize];
            if self.max_sequences > 1 {
                packed_counts.push(self.max_sequences);
            }
            for count in packed_counts {
                let sequences = (0..count).map(|slot| DraftSeq { slot, anchor: self.cfg.mask_token,
                    position: primed, valid_from: primed }).collect::<Vec<_>>();
                let depth = if count == 1 { 1 } else { self.cfg.drafts() };
                let depths = vec![depth; count];
                let head = |_: *const c_void, out: *mut f32, rows: usize, stream: *mut c_void| {
                    let bytes = rows * self.cfg.vocab * 4;
                    // SAFETY: initialized scratch logits precede packed selection on this stream.
                    unsafe { self.library.cuda_zero_bytes_async(CuteafdDeviceBuffer { ptr: out.cast(), bytes,
                        ..Default::default() }, bytes, stream) }
                };
                let head: HeadLaunch<'_> = Box::new(head);
                self.draft_from_rank(&sequences, Some(&depths), DraftInput::Launch(&input), HeadCall::Launch(&head), true, paired)?;
            }
        }
        for layer in &self.layers {
            if let DraftAttention::Gqa(layer) = &layer.attention {
                for ring in [&layer.k_ring, &layer.v_ring] {
                    self.library.cuda_zero_bytes(ring.buffer, ring.buffer.bytes)?;
                }
            }
        }
        if let Some(split) = &self.head_split {
            split.peer.device.run(|| {
                for layer in &split.peer.layers {
                    if let DraftAttention::Gqa(layer) = &layer.attention {
                        for ring in [&layer.k_ring, &layer.v_ring] {
                            self.library.cuda_zero_bytes(ring.buffer, ring.buffer.bytes)?;
                        }
                    }
                }
                Ok(())
            })?;
        }
        for slot in 0..self.slots { self.discard_context(slot)?; }
        self.startup_primed.set(true);
        Ok(())
    }

    pub fn prime_metadata(&self) -> Result<()> {
        let workspace = self.workspace.borrow();
        let w = workspace.as_ref().context("DFlash startup workspace missing")?;
        let mut buffers = vec![&self.context_positions, &w.positions];
        if let Some(head) = &w.head { buffers.extend([&head.anchors, &head.ids]); }
        match (&self.context, &w.attention) {
            (DraftContext::Gqa(context), AttentionWorkspace::Gqa(attention)) => {
                buffers.extend([&context.slots, &attention.tables]);
            }
            (DraftContext::Mla(context), AttentionWorkspace::Mla(attention)) => {
                buffers.extend([&context.slots, &attention.positions, &attention.slots,
                    &attention.lengths, &attention.query_offsets]);
                for layer in &self.layers {
                    let DraftAttention::Mla(layer) = &layer.attention else { anyhow::bail!("MLA startup layer mismatch") };
                    buffers.push(&layer.page_table);
                }
            }
            _ => anyhow::bail!("DFlash startup context/workspace mismatch"),
        }
        for buffer in buffers {
            // Startup reserves each full pinned entry: ordered copy fence, not a compute drain.
            self.put(buffer, &vec![0; buffer.buffer.bytes])?;
        }
        // SAFETY: startup owns every destination and its stream; no peer waits exist yet.
        unsafe { self.library.cuda_stream_synchronize(self.stream) }
    }

    pub fn workspace(&self, sequences: usize) -> Result<Workspace<'a>> {
        let _memory_scope = cuteafd_ffi::memory_ledger::scope("drafter/workspace");
        let c = &self.cfg;
        ensure!(sequences == self.max_sequences, "GQA draft workspace must use admitted capacity");
        let rows = sequences * c.block;
        let drafted = sequences * c.drafts();
        let physical = self.physical.as_ref().context("GQA draft has no physical layout")?;
        let has_head = !matches!(self.head_ops, DraftHeadOps::Peer);
        if has_head {
        ensure!(physical.owner_bytes("workspace.head")? == VOCABULARY_HEAD_WORKSPACE,
            "native vocabulary head scratch differs from layout");
        ensure!(self.library.glm_dflash_topk_workspace(drafted)?.max(256) == physical.owner_bytes("workspace.dflash.topk")?, "native DFlash selector scratch differs from layout");
        }
        let alloc = |id: &str| DeviceAllocation::new(self.library, physical.owner_bytes(&format!("workspace.{id}"))?, Tag::drafter_workspace("shared/dflash-workspace"));
        let head = if has_head {
            let head_workspace = alloc("head")?;
            let head = if self.target_projection == TargetProjection::Bf16 {
                // SAFETY: the retained scratch outlives this borrowed handle.
                Some(unsafe { self.library.vocabulary_head_rows(head_workspace.buffer.ptr, c.hidden as u32,
                    rows as u32, c.vocab as u32, cuteafd_ffi::programs::HeadMode::Gemm)? })
            } else { None };
            Some(HeadWorkspace { head, _head_workspace: head_workspace,
                logits: alloc("logits")?, anchors: alloc("anchors")?, ids: alloc("ids")?, tokens: alloc("tokens")?,
                landing: crate::shared::memory::HostAllocation::new(self.library, physical.owner_bytes("workspace.landing")?, Tag::staging("shared/dflash-landing"))?,
                unary: Some(alloc("dflash.unary")?), candidates: Some(alloc("dflash.candidates")?),
                projected: Some(alloc("dflash.projected")?), features: Some(alloc("dflash.features")?),
                topk_workspace: Some(alloc("dflash.topk")?),
            })
        } else { None };
        let attention_workspace = {
            let _scope = cuteafd_ffi::memory_ledger::scope("workspace/draft-attention");
            let bytes = self.library.glm_dflash_attention_workspace(sequences, c.kv_heads, RING + c.block, c.head_dim)?;
            ensure!(bytes.max(256) == physical.owner_bytes("workspace.attention.scratch")?, "native DFlash attention scratch differs from layout");
            alloc("attention.scratch")?
        };
        Ok(Workspace {
            sequences,
            h: alloc("h")?,
            n: alloc("n")?,
            dflash: Some(DflashWorkspace {
                conv: alloc("dflash.conv")?, dynamic: alloc("dflash.dynamic")?,

            }),
            attention: AttentionWorkspace::Gqa(GqaWorkspace {
                qkv: alloc("attention.qkv")?,
                q: alloc("attention.q")?,
                k: alloc("attention.k")?,
                v: alloc("attention.v")?,
                attn: alloc("attention.attn")?,
                tables: alloc("attention.tables")?,
                scratch: attention_workspace,
            }),
            delta: alloc("delta")?,
            gate_up: alloc("gate_up")?,
            act: alloc("act")?,
            positions: alloc("positions")?,
            head,

        })
    }

    /// Drafts `block - 1` tokens after each sequence's anchor. `anchor_rows`
    /// holds the anchors' embedding rows; `head` is the target's vocabulary head.
    pub fn draft(&self, sequences: &[DraftSeq], anchor_rows: &[u8], head: TargetHead<'_>) -> Result<Vec<Draft>> {
        self.draft_from(sequences, None, DraftInput::Rows(anchor_rows), self.head_call(&head)?, false)
    }

    /// [`Self::draft`] projecting and selecting only `depths[i]` (`1..=block - 1`) live draft
    /// positions per sequence (bit-identical prefix for fixed-route heads; row-dependent heads
    /// such as cuBLAS/trellis may vary at rounding ULP across row counts while verified target
    /// outputs remain unaffected).
    #[cfg(test)]
    pub fn draft_depths(&self, sequences: &[DraftSeq], depths: &[usize], anchor_rows: &[u8], head: TargetHead<'_>)
        -> Result<Vec<Draft>> {
        self.draft_from(sequences, Some(depths), DraftInput::Rows(anchor_rows), self.head_call(&head)?, false)
    }

    /// [`Self::draft`] with the block's input rows gathered from the target's
    /// embedding table by token id: each anchor, then the mask token (the
    /// drafter's mask row is that table row).
    pub fn draft_device(&self, sequences: &[DraftSeq], embedding: &TokenEmbedding<'_>, head: TargetHead<'_>)
        -> Result<Vec<Draft>> {
        self.draft_from(sequences, None, DraftInput::Table(embedding), self.head_call(&head)?, true)
    }

    /// Serving [`Self::draft_device`] compacting `lm_head`, top-k, and candidate selection
    /// to only the `depths[i]` live draft positions per sequence (bit-identical prefix for
    /// fixed-route heads; row-dependent heads like Qwen4's BF16 `launch_tensor_op` or trellis
    /// heads may vary at rounding ULP across row counts while target verification is unaffected).
    pub fn draft_device_depths(&self, sequences: &[DraftSeq], depths: &[usize], embedding: &TokenEmbedding<'_>,
        head: TargetHead<'_>) -> Result<Vec<Draft>> {
        self.draft_from(sequences, Some(depths), DraftInput::Table(embedding), self.head_call(&head)?, true)
    }

    /// Borrow the target's raw un-normalized BF16 embedding table directly (no RMSNorm).
    pub fn draft_raw_table(&self, sequences: &[DraftSeq], table: CuteafdDeviceBuffer, head: TargetHead<'_>) -> Result<Vec<Draft>> {
        ensure!(table.bytes == self.cfg.vocab * self.cfg.hidden * 2 && table.device_id == self.library.cuda_get_device()?, "DFlash raw target table geometry");
        self.draft_from(sequences, None, DraftInput::RawTable(table), self.head_call(&head)?, true)
    }

    /// Serving [`Self::draft_raw_table`] compacting `lm_head`, top-k, and candidate selection
    /// to only the `depths[i]` live draft positions per sequence (bit-identical prefix for
    /// fixed-route heads such as Muse-Glimmer's static ordered-K16 head).
    pub fn draft_raw_table_depths(&self, sequences: &[DraftSeq], depths: &[usize], table: CuteafdDeviceBuffer,
        head: TargetHead<'_>) -> Result<Vec<Draft>> {
        ensure!(table.bytes == self.cfg.vocab * self.cfg.hidden * 2 && table.device_id == self.library.cuda_get_device()?, "DFlash raw target table geometry");
        self.draft_from(sequences, Some(depths), DraftInput::RawTable(table), self.head_call(&head)?, true)
    }

    /// Borrow the target BF16 embedding and apply its RMSNorm to the full block.
    pub fn draft_normalized_table(&self, sequences: &[DraftSeq], table: CuteafdDeviceBuffer, norm: CuteafdDeviceBuffer, eps: f32, head: TargetHead<'_>) -> Result<Vec<Draft>> {
        ensure!(table.bytes == self.cfg.vocab * self.cfg.hidden * 2 && table.device_id == self.library.cuda_get_device()?, "DFlash raw target table geometry");
        self.draft_from(sequences, None, DraftInput::NormalizedTable { table, norm, eps }, self.head_call(&head)?, true)
    }

    /// Diagnostic device-input replay retains the explicit head arithmetic selection.
    pub fn draft_device_diagnostic(&self, sequences: &[DraftSeq], embedding: &TokenEmbedding<'_>,
        head: TargetHead<'_>) -> Result<Vec<Draft>> {
        self.draft_from(sequences, None, DraftInput::Table(embedding), self.head_call(&head)?, false)
    }

    /// Device input bridge for a drafter on another GPU. Existing same-device
    /// callers keep `draft_device`; the bridge must order input writes before
    /// returning and keep its owners alive through the draft's stream drain.
    /// [`Self::draft_device_with`] for sequences whose block rows stand `shifts` ahead of their places in the sequence
    /// for the rotary embedding.
    pub fn draft_device_with_rotary(&self, sequences: &[DraftSeq], shifts: &[i64], input: &InputLaunch<'_>,
        head: TargetHead<'_>) -> Result<Vec<Draft>> {
        self.draft_whole(sequences, Some(shifts), None, DraftInput::Launch(input), self.head_call(&head)?, true)
    }

    /// [`Self::draft_device`], with rotary shifts as [`Self::draft_device_with_rotary`].
    pub fn draft_device_rotary(&self, sequences: &[DraftSeq], shifts: &[i64], embedding: &TokenEmbedding<'_>,
        head: TargetHead<'_>) -> Result<Vec<Draft>> {
        self.draft_whole(sequences, Some(shifts), None, DraftInput::Table(embedding), self.head_call(&head)?, true)
    }

    pub fn draft_device_with(&self, sequences: &[DraftSeq], input: &InputLaunch<'_>, head: TargetHead<'_>)
        -> Result<Vec<Draft>> {
        self.draft_from(sequences, None, DraftInput::Launch(input), self.head_call(&head)?, true)
    }

    /// Serving [`Self::draft_device_with`] compacting `lm_head`, top-k, and candidate selection
    /// to only the `depths[i]` live draft positions per sequence (bit-identical prefix for
    /// fixed-route heads; row-dependent heads may vary at rounding ULP across row counts while
    /// verified target outputs remain unaffected).
    pub fn draft_device_with_depths(&self, sequences: &[DraftSeq], depths: &[usize], input: &InputLaunch<'_>,
        head: TargetHead<'_>) -> Result<Vec<Draft>> {
        self.draft_from(sequences, Some(depths), DraftInput::Launch(input), self.head_call(&head)?, true)
    }

    fn head_call<'h>(&self, head: &'h TargetHead<'h>) -> Result<HeadCall<'h>> {
        Ok(match head {
            TargetHead::Bf16(owner) => {
                self.cfg.require_bf16_head_supported()?;
                HeadCall::Bf16(self.borrowed_head(owner.buffer)?)
            }
            TargetHead::Bf16Buffer(buffer) => {
                self.cfg.require_bf16_head_supported()?;
                ensure!(buffer.device_id == self.library.cuda_get_device()?, "draft head borrow on wrong device");
                HeadCall::Bf16(self.borrowed_head(**buffer)?)
            }
            TargetHead::Launch(launch) => HeadCall::Launch(launch),
        })
    }

    fn borrowed_head(&self, owner: CuteafdDeviceBuffer) -> Result<*const c_void> {
        let bytes = self.cfg.vocab.checked_mul(self.cfg.hidden).and_then(|n| n.checked_mul(2))
            .context("DFlash borrowed BF16 head byte count overflow")?;
        ensure!(!owner.ptr.is_null() && owner.bytes == bytes,
            "DFlash requires the target-owned BF16 head [{}, {}] ({bytes} bytes); compact target-head \
             consumer is unsupported, no private head copy will be allocated", self.cfg.vocab, self.cfg.hidden);
        Ok(owner.ptr)
    }

    fn draft_from(&self, sequences: &[DraftSeq], depths: Option<&[usize]>, input: DraftInput<'_, '_>,
        head: HeadCall<'_>, serving: bool) -> Result<Vec<Draft>> {
        self.draft_whole(sequences, None, depths, input, head, serving)
    }

    /// The way of every request into [`Self::draft_at`]: [`draft_whole_blocks`], where `shifts` and `depths` go with their
    /// sequences.
    fn draft_whole(&self, sequences: &[DraftSeq], shifts: Option<&[i64]>, depths: Option<&[usize]>, input: DraftInput<'_, '_>,
        head: HeadCall<'_>, serving: bool) -> Result<Vec<Draft>> {
        refuse_rotary_when_split(self.head_split.is_some(), shifts.is_some())?;
        // The rings of a GQA drafter go round and have no end; an MLA drafter's layers all end with its context.
        let end = match &self.context {
            DraftContext::Gqa(_) => None,
            DraftContext::Mla(context) => Some(context.layout.cache().layers[0].context()),
        };
        ensure!(depths.is_none_or(|depths| depths.len() == sequences.len()), "draft depths are one for each sequence");
        ensure!(shifts.is_none_or(|shifts| shifts.len() == sequences.len()), "rotary shifts are one for each sequence");
        // Host rows (`DraftInput::Rows`) need no selection: only a GQA drafter takes them, and it keeps every sequence.
        let count = sequences.len();
        draft_whole_blocks(sequences, self.cfg.block, end, |sequences, places| {
            let depths = depths.map(|depths| values_at(depths, count, places)).transpose()?;
            let shifts = shifts.map(|shifts| values_at(shifts, count, places)).transpose()?;
            self.draft_at(sequences, shifts.as_deref(), depths.as_deref(), input, head, serving, true)
        })
    }

    fn draft_from_rank(&self, sequences: &[DraftSeq], depths: Option<&[usize]>, input: DraftInput<'_, '_>,
        head: HeadCall<'_>, serving: bool, paired: bool) -> Result<Vec<Draft>> {
        self.draft_at(sequences, None, depths, input, head, serving, paired)
    }

    /// `shifts`: for each sequence, what its block rows' rotary positions are ahead of their places in the sequence.
    #[allow(clippy::too_many_arguments)]
    fn draft_at(&self, sequences: &[DraftSeq], shifts: Option<&[i64]>, depths: Option<&[usize]>, input: DraftInput<'_, '_>,
        head: HeadCall<'_>, serving: bool, paired: bool) -> Result<Vec<Draft>> {
        if matches!(head, HeadCall::Bf16(_)) {
            self.cfg.require_bf16_head_supported()?;
        }
        ensure!(!matches!(head, HeadCall::Bf16(p) if p.is_null()), "DFlash has no borrowed target head");
        let selector = self.score_source() == cuteafd_core::HeadScore::CandidateProbability;
        let trace_features = selector && (!serving || self.trace_features.get());
        let policy_scores = selector && self.policy_scores.get();
        let read_features = trace_features || policy_scores;
        let c = &self.cfg;
        let (s_count, block, h) = (sequences.len(), c.block, c.hidden);
        ensure!(!matches!((&self.context, input), (DraftContext::Mla(_), DraftInput::Rows(_))),
            "MLA draft borrows the target device embedding; host mask-row fallback is not admitted");
        let rows_ok = match input {
            DraftInput::Rows(r) => r.len() == s_count * h * 2,
            DraftInput::Table(_) | DraftInput::RawTable(_) | DraftInput::NormalizedTable { .. } | DraftInput::Launch(_) => true,
        };
        ensure!(s_count > 0 && s_count <= self.max_sequences && rows_ok, "draft step of {s_count} sequences");
        let packed_offsets: Option<Vec<u32>> = match depths {
            Some(depths) => {
                ensure!(depths.len() == s_count, "draft depths count {} differs from {s_count} sequences", depths.len());
                let mut offsets = Vec::with_capacity(s_count + 1);
                offsets.push(0u32);
                let mut total = 0usize;
                for &d in depths {
                    ensure!((1..=c.drafts()).contains(&d), "draft depth {d} outside 1..={}", c.drafts());
                    total = total.checked_add(d).context("draft depth sum overflow")?;
                    offsets.push(u32::try_from(total)?);
                }
                matches!(self.head_ops, DraftHeadOps::Selector { .. }).then_some(offsets)
            }
            None => None,
        };
        let rows = s_count * block;
        let mut slot = self.workspace.borrow_mut();
        if slot.as_ref().is_none_or(|w| w.sequences < s_count) {
            ensure!(matches!(self.context, DraftContext::Gqa(_)), "MLA draft exceeded its admitted workspace");
            *slot = None;
            *slot = Some(self.workspace(self.max_sequences)?);
        }
        let w = slot.as_mut().context("draft workspace")?;
        let mut mla_lease = match &self.context {
            DraftContext::Gqa(_) => None,
            DraftContext::Mla(context) => Some(MlaPageLease { context, library: self.library,
                stream: self.stream, reservations: Vec::new() }),
        };
        if let Some(lease) = &mut mla_lease {
            let mut state = lease.context.state.borrow_mut();
            // Validate every frontier even when window rings need no pooled destinations.
            state.reserve_proposals(&lease.context.layout, sequences, block, &mut lease.reservations)?;
        }
        let mla_batches = match (&self.context, &w.attention) {
            (DraftContext::Gqa(_), AttentionWorkspace::Gqa(_)) => {
                for layer in &self.layers { layer.attention.gqa()?; }
                None
            }
            (DraftContext::Mla(context), AttentionWorkspace::Mla(attention)) => {
                let requests = sequences.iter().map(|seq| cuteafd_loader_plan::formats::dflash::MlaDraftCacheRequest {
                    slot: seq.slot, position: seq.position, valid_from: seq.valid_from }).collect::<Vec<_>>();
                let state = context.state.borrow();
                let mut all = Vec::with_capacity(self.layers.len());
                for (index, layer) in self.layers.iter().enumerate() {
                    let DraftAttention::Mla(layer) = &layer.attention else { anyhow::bail!("MLA draft layer mismatch") };
                    let mut chunks = state.block_batches(index, &requests,
                        &mla_lease.as_ref().expect("MLA lease").reservations,
                        context.layout.cache().layers[index].window().is_none())?;
                    for chunk in &mut chunks { shift_block_positions(&mut chunk.positions, chunk.first_sequence, block, shifts)?; }
                    if let Some(steps) = &self.steps {
                        for chunk in &chunks { steps.check_layer(self, w, index, chunk)?; }
                        all.push(chunks);
                        continue;
                    }
                    for chunk in &chunks {
                        let chunk_rows = chunk.positions.len();
                        let views = context.layout.block_views(chunk.first_sequence, chunk_rows)?;
                        let batch = attention.batch(context, layer, chunk_rows, chunk.lengths.len(), chunk.page_table_width,
                            block_input(w, &views[0])?, bind_draft_view(w.delta.buffer, &views[1])?,
                            attention.slots.buffer, attention.positions.buffer)?;
                        if let Some(split) = &context.split {
                            split.preflight(index, layer, attention, chunk, context.cfg.windows[index],
                                context.layout.paged_cache().layer_bytes[index] / (64 * context.layout.paged_cache().record_bytes),
                                context.cfg.attention_scale())?;
                            layer.program()?.check_produce(layer.weights(), split.producer(batch)?)?;
                            layer.program()?.check_output(layer.weights(), batch)?;
                        } else {
                            layer.program()?.check_launch(layer.weights(), batch)?;
                        }
                    }
                    all.push(chunks);
                }
                Some(all)
            }
            _ => anyhow::bail!("DFlash context/workspace mismatch"),
        };
        let mut positions = Vec::with_capacity(rows);
        let mut tables = vec![0i32; 3 * s_count];
        for (i, seq) in sequences.iter().enumerate() {
            ensure!(seq.slot < self.slots, "ring slot {} of {}", seq.slot, self.slots);
            positions.extend((seq.position..seq.position + block).map(|p| p as i64));
            tables[i] = seq.slot as i32;
            tables[s_count + i] = seq.position.saturating_sub(seq.valid_from).min(RING) as i32;
            tables[2 * s_count + i] = seq.position as i32;
        }
        shift_block_positions(&mut positions, 0, block, shifts)?;
        // Eager per-round launch: keep the arena capacity-sized, not this work bound.
        // A future graph path must read changing lengths on-device instead.
        let max_keys = tables[s_count..2 * s_count].iter().copied().max().unwrap() as usize + block;
        self.put(&w.positions, bytes_of(&positions))?;
        if let AttentionWorkspace::Gqa(attention) = &w.attention {
            self.put(&attention.tables, bytes_of(&tables))?;
        }
        let anchors: Vec<u32> = sequences.iter().map(|s| s.anchor).collect();
        if let Some(head) = &w.head { self.put(&head.anchors, bytes_of(&anchors))?; }
        match input {
            DraftInput::Rows(anchor_rows) => {
                let mut embed = Vec::with_capacity(rows * h * 2);
                for i in 0..s_count {
                    embed.extend_from_slice(&anchor_rows[i * h * 2..(i + 1) * h * 2]);
                    for _ in 1..block {
                        embed.extend_from_slice(&self.mask_row);
                    }
                }
                self.put(&w.h, &embed)?;
            }
            DraftInput::Table(embedding) => {
                let ids = draft_input_ids(sequences, c.mask_token, block);
                embedding.embed(&ids, w.head()?.ids.buffer, 1, w.h.buffer, self.stream)?;
            }
            DraftInput::RawTable(table) => {
                let ids = draft_input_ids(sequences, c.mask_token, block);
                self.put(&w.head()?.ids, bytes_of(&ids))?;
                // SAFETY: disjoint admitted ids, target embedding table, and w.h share the drafter stream.
                unsafe {
                    self.library.cuda_embedding_lookup_bf16_async(table, w.head()?.ids.buffer,
                        w.h.buffer, rows, c.vocab, h, self.stream)?;
                }
            }
            DraftInput::NormalizedTable { table, norm, eps } => {
                let ids = draft_input_ids(sequences, c.mask_token, block);
                self.put(&w.head()?.ids, bytes_of(&ids))?;
                // Inkling get_input_embeddings normalizes every token, including masks.
                // SAFETY: disjoint admitted scratch and residual owners share the stream.
                unsafe {
                    self.library.cuda_embedding_lookup_bf16_async(table, w.head()?.ids.buffer,
                        w.n.buffer, rows, c.vocab, h, self.stream)?;
                    self.library.cuda_ds4_rmsnorm_bf16_rne_async(w.n.buffer, norm, w.h.buffer,
                        i32::try_from(rows)?, i32::try_from(h)?, eps, self.stream)?;
                }
            }
            DraftInput::Launch(input) => {
                let ids = draft_input_ids(sequences, c.mask_token, block);
                input(&ids, w.h.buffer, self.stream)?;
            }
        }
        if let Some(masks) = &self.mask_rows {
            // Position-specific masks (mtp_dspark): block row k > 0 of every sequence is
            // mask_embedding[k - 1], replacing the placeholder token's embedding.
            let bytes = (block - 1) * h * 2;
            for i in 0..s_count {
                let DraftContext::Mla(context) = &self.context else { anyhow::bail!("position-specific masks require MLA") };
                let to = bind_draft_view(w.h.buffer, &context.layout.mask_view(i)?)?;
                // SAFETY: both ranges are checked views of live owners; the drafter stream orders them.
                unsafe { self.library.copy_d2d_async(to, masks.buffer, bytes, self.stream)?; }
            }
        }
        let (s, l) = (self.stream, self.library);
        let mut landing_guard = LandingDmaGuard::new(l, s);
        let (eps, group, inter) = (c.eps, c.group, c.intermediate);
        let attention_width = c.heads * c.head_dim;
        let forward_span = self.timing.begin("forward", None, rows, s)?;
        // SAFETY: every workspace buffer holds `rows` rows of its width and the
        // weights their checkpoint shapes; the stream orders the chain.
        unsafe {
            if let Some(steps) = &self.steps {
                // Layer by layer as below, so that a layer's block rows are in every ring before the next one reads them.
                for (index, chunks) in mla_batches.as_ref().context("the steps of a drafter without rings")?.iter().enumerate() {
                    let layer_span = self.timing.begin("layer", Some(index), rows, s)?;
                    for chunk in chunks { steps.layer(self, w, index, chunk)?; }
                    self.timing.end(layer_span, s)?;
                }
            } else {
            l.glm_dflash_rmsnorm(w.h.buffer.ptr, self.layers[0].input_norm.buffer.ptr, w.n.buffer.ptr, rows, h, eps, s)?;
            if let Some(split) = self.head_split.as_ref().filter(|_| paired) {
                match &self.context {
                    DraftContext::Gqa(_) => self.checked_head_split(||
                        self.forward_tp2(w, split, &positions, &tables, s_count, max_keys))?,
                    DraftContext::Mla(context) => self.checked_head_split(||
                        self.forward_mla_tp2(w, split, context,
                            mla_batches.as_ref().context("MLA draft checked batches missing")?, sequences))?,
                }
            } else {
            for (index, layer) in self.layers.iter().enumerate() {
                let layer_span = self.timing.begin("layer", Some(index), rows, s)?;
                // The attention input: DFlash2's convolved rows, or (plain) the normed rows.
                let attention_input = match &layer.body {
                    LayerBody::Dflash { attn_conv, attn_base, .. } => {
                        self.linear(w.n.buffer.ptr, attn_conv, 0, w.dflash()?.dynamic.buffer.ptr,
                            rows, h, c.conv_width())?;
                        l.glm_dflash_conv(w.n.buffer.ptr, w.dflash()?.dynamic.buffer.ptr, attn_base.buffer.ptr, w.dflash()?.conv.buffer.ptr,
                            rows, block, h, group, s)?;
                        w.dflash()?.conv.buffer
                    }
                    LayerBody::Plain => w.n.buffer,
                };
                match (&layer.attention, &w.attention, &self.context) {
                    (DraftAttention::Gqa(a), AttentionWorkspace::Gqa(attention), DraftContext::Gqa(gqa)) => {
                        self.linear(w.dflash()?.conv.buffer.ptr, &a.qkv, 0, attention.qkv.buffer.ptr, rows, h, c.qkv_width())?;
                        l.glm_dflash_qk_rope(attention.qkv.buffer.ptr, a.q_norm.buffer.ptr, a.k_norm.buffer.ptr,
                            w.positions.buffer.ptr, std::ptr::null(), attention.q.buffer.ptr, attention.k.buffer.ptr, attention.v.buffer.ptr,
                            rows, c.heads, c.kv_heads, c.theta, eps, cuteafd_core::WindowedPlaneKvLayout::Bf16, c.head_dim, s)?;
                        l.glm_dflash_attention(attention.q.buffer.ptr, attention.k.buffer.ptr, attention.v.buffer.ptr,
                            a.k_ring.buffer.ptr, a.v_ring.buffer.ptr, attention.tables.buffer.ptr,
                            at(&attention.tables, s_count * 4), at(&attention.tables, 2 * s_count * 4),
                            attention.attn.buffer.ptr, attention.scratch.buffer.ptr, s_count, block, c.heads, c.kv_heads, RING,
                            max_keys, if c.row_window { c.window } else { 0 }, c.causal, 1.0 / (c.head_dim as f32).sqrt(), gqa.kv_cache, c.head_dim, s)?;
                        self.linear(attention.attn.buffer.ptr, &a.o, 0, w.delta.buffer.ptr, rows, attention_width, h)?;
                    }
                    (DraftAttention::Mla(a), AttentionWorkspace::Mla(attention), DraftContext::Mla(context)) => {
                        for chunk in &mla_batches.as_ref().context("MLA draft checked batches missing")?[index] {
                            // ordered copy fence, not a compute drain; m64 scratch is reused after each ordered launch.
                            self.put(&attention.positions, bytes_of(&chunk.positions))?;
                            self.put(&attention.slots, bytes_of(&chunk.slots))?;
                            self.put(&attention.lengths, bytes_of(&chunk.lengths))?;
                            self.put(&attention.query_offsets, bytes_of(&chunk.query_offsets))?;
                            self.put(&a.page_table, bytes_of(&chunk.page_table))?;
                            let chunk_rows = chunk.positions.len();
                            let views = context.layout.block_views(chunk.first_sequence, chunk_rows)?;
                            ensure!(block_input(w, &context.layout.block_views(0, 1)?[0])?.ptr == attention_input.ptr,
                                "MLA draft body differs from admitted input backing");
                            let batch = attention.batch(context, a, chunk_rows, chunk.lengths.len(), chunk.page_table_width,
                                block_input(w, &views[0])?, bind_draft_view(w.delta.buffer, &views[1])?,
                                attention.slots.buffer, attention.positions.buffer)?;
                            if let Some(split) = &context.split {
                                split.producer_slots(chunk_rows)?;
                                a.program()?.produce(a.weights(), split.producer(batch)?, s)?;
                                split.attend(index, a, attention, chunk, context.cfg.windows[index],
                                    context.layout.paged_cache().layer_bytes[index] / (64 * context.layout.paged_cache().record_bytes),
                                    context.cfg.attention_scale(), &self.timing)?;
                                a.program()?.output(a.weights(), batch, s)?;
                            } else {
                                a.program()?.launch(a.weights(), batch, s)?;
                            }
                        }
                    }
                    _ => anyhow::bail!("DFlash layer/workspace mismatch"),
                }
                let next = self.layers.get(index + 1).map_or(self.norm.buffer.ptr, |n| n.input_norm.buffer.ptr);
                match &layer.body {
                    LayerBody::Dflash { attn_base, mlp_conv, mlp_base, .. } => {
                        l.glm_dflash_conv_residual_norm(w.delta.buffer.ptr, w.dflash()?.dynamic.buffer.ptr, attn_base.buffer.ptr,
                            w.h.buffer.ptr, layer.post_norm.buffer.ptr, w.h.buffer.ptr, w.n.buffer.ptr, rows, block, h, group, eps, s)?;
                        self.linear(w.n.buffer.ptr, mlp_conv, 0, w.dflash()?.dynamic.buffer.ptr,
                            rows, h, c.conv_width())?;
                        l.glm_dflash_conv(w.n.buffer.ptr, w.dflash()?.dynamic.buffer.ptr, mlp_base.buffer.ptr, w.dflash()?.conv.buffer.ptr,
                            rows, block, h, group, s)?;
                        self.linear(w.dflash()?.conv.buffer.ptr, &layer.gate_up, 0, w.gate_up.buffer.ptr,
                            rows, h, 2 * inter)?;
                        l.glm_dflash_silu_mul(w.gate_up.buffer.ptr, w.act.buffer.ptr, rows, inter, s)?;
                        self.linear(w.act.buffer.ptr, &layer.down, 0, w.delta.buffer.ptr, rows,
                            inter, h)?;
                        l.glm_dflash_conv_residual_norm(w.delta.buffer.ptr, w.dflash()?.dynamic.buffer.ptr, mlp_base.buffer.ptr,
                            w.h.buffer.ptr, next, w.h.buffer.ptr, w.n.buffer.ptr, rows, block, h, group, eps, s)?;
                    }
                    LayerBody::Plain => {
                        // h += attn; n = ffn_norm(h); h += w2(silu(w1 n) * w3 n); n = next norm(h).
                        l.glmf_dspark_add_rmsnorm(w.h.buffer.ptr, w.delta.buffer.ptr, layer.post_norm.buffer.ptr,
                            w.h.buffer.ptr, w.n.buffer.ptr, rows, h, eps, s)?;
                        self.linear(w.n.buffer.ptr, &layer.gate_up, 0, w.gate_up.buffer.ptr, rows, h, 2 * inter)?;
                        l.glm_dflash_silu_mul(w.gate_up.buffer.ptr, w.act.buffer.ptr, rows, inter, s)?;
                        self.linear(w.act.buffer.ptr, &layer.down, 0, w.delta.buffer.ptr, rows, inter, h)?;
                        l.glmf_dspark_add_rmsnorm(w.h.buffer.ptr, w.delta.buffer.ptr, next,
                            w.h.buffer.ptr, w.n.buffer.ptr, rows, h, eps, s)?;
                    }
                }
                self.timing.end(layer_span, s)?;
            }
            }
            }
            self.timing.end(forward_span, s)?;
            if matches!(self.head_ops, DraftHeadOps::Peer) {
                return Ok(Vec::new());
            }
            // The scores of a head that leaves them in a buffer of its own.
            let mut scores = None;
            let drafted = if let Some(offsets) = &packed_offsets {
                let total_drafted = *offsets.last().unwrap() as usize;
                // Upload packed offsets asynchronously via pinned `head.landing` into dead
                // `head.ids` before `head_topk`/`selector_confidence` (zero `copy_h2d_ordered`
                // event sync on `head.ids`, which was already written at step entry for embed IDs).
                stage_packed_offsets(l, w.head_mut()?, offsets, s, &mut landing_guard)?;
                let head_span = self.timing.begin("head_topk", None, total_drafted, s)?;
                // Compact only the live draft positions `1..=depth` per sequence from `w.n` into
                // dead `w.delta` (zero anchor rows, zero discarded tail rows; bit-identical to
                // full-block head/topk/select for fixed-route heads on positions `1..=depth`).
                let row_bytes = h * 2;
                let mut regions = Vec::with_capacity(s_count);
                for seq_idx in 0..s_count {
                    let first = offsets[seq_idx] as usize;
                    let count = offsets[seq_idx + 1] as usize - first;
                    regions.push((
                        w.delta.buffer.ptr.wrapping_byte_add(first * row_bytes),
                        w.n.buffer.ptr.wrapping_byte_add((seq_idx * block + 1) * row_bytes).cast_const(),
                        (count * row_bytes) as u64,
                    ));
                }
                for chunk in regions.chunks(cuteafd_ffi::peer_exchange::SM_COPY_MAX_REGIONS) {
                    l.sm_copy_regions(chunk, s)?;
                }
                match &head {
                    HeadCall::Bf16(weight) if serving => crate::shared::draft::launch_bf16_head(
                        w.head()?.head.as_ref().context("BF16 draft projection was not prepared before serving")?,
                        w.delta.buffer.ptr.cast(), weight.cast(), w.head()?.logits.buffer.ptr.cast(), total_drafted, s)?,
                    HeadCall::Bf16(weight) => launch_draft_head(
                        l, w.head()?.head.as_ref().context("BF16 draft projection was not prepared before serving")?,
                        w.delta.buffer.ptr, *weight, w.head()?.logits.buffer.ptr.cast(), total_drafted, h, c.vocab, s, self.head_mode.get())?,
                    HeadCall::Launch(launch) => launch(w.delta.buffer.ptr.cast_const(), w.head()?.logits.buffer.ptr.cast(), total_drafted, s)?,
                }
                let DraftHeadOps::Selector { projection, predecessor, successor } = &self.head_ops else {
                    unreachable!("packed_offsets is only populated for Selector head ops");
                };
                let top_k = match &self.context { DraftContext::Mla(context) => context.cfg.selector_top_k, _ => 16 };
                let (logits, unary, candidates, scratch) = (w.head()?.logits.buffer.ptr,
                    w.head()?.unary.as_ref().context("selector workspace missing")?.buffer.ptr,
                    w.head()?.candidates.as_ref().context("selector workspace missing")?.buffer.ptr,
                    w.head()?.topk_workspace.as_ref().context("selector workspace missing")?.buffer.ptr);
                l.dflash_topk_packed(logits, unary, candidates, scratch, total_drafted, self.valid_vocab, c.vocab, top_k, s)?;
                self.timing.end(head_span, s)?;
                let select_span = self.timing.begin("selector_confidence", None, total_drafted, s)?;
                self.linear(w.delta.buffer.ptr, projection, 0,
                    w.head()?.projected.as_ref().context("selector workspace missing")?.buffer.ptr, total_drafted, h, c.rank)?;
                let (projected, anchors, tokens, features) = (
                    w.head()?.projected.as_ref().context("selector workspace missing")?.buffer.ptr,
                    w.head()?.anchors.buffer.ptr, w.head()?.tokens.buffer.ptr,
                    w.head()?.features.as_ref().context("selector workspace missing")?.buffer.ptr);
                l.dflash_select_packed(predecessor.buffer.ptr, successor.buffer.ptr, projected,
                    candidates, unary, anchors, w.head()?.ids.buffer.ptr, tokens, features,
                    s_count, c.rank, top_k, c.post_selector_softcap, s)?;
                self.timing.end(select_span, s)?;
                total_drafted
            } else {
                let head_span = self.timing.begin("head_topk", None, rows, s)?;
                match &head {
                    HeadCall::Bf16(weight) if serving => crate::shared::draft::launch_bf16_head(w.head()?.head.as_ref().context("BF16 draft projection was not prepared before serving")?,
                        w.n.buffer.ptr.cast(), weight.cast(), w.head()?.logits.buffer.ptr.cast(), rows, s)?,
                    HeadCall::Bf16(weight) => launch_draft_head(l, w.head()?.head.as_ref().context("BF16 draft projection was not prepared before serving")?, w.n.buffer.ptr, *weight,
                        w.head()?.logits.buffer.ptr.cast(), rows, h, c.vocab, s, self.head_mode.get())?,
                    HeadCall::Launch(launch) => launch(w.n.buffer.ptr.cast_const(), w.head()?.logits.buffer.ptr.cast(), rows, s)?,
                }
                match &self.head_ops {
                    DraftHeadOps::Peer => anyhow::bail!("peer drafter cannot launch selection"),
                    DraftHeadOps::Steps => {
                        self.timing.end(head_span, s)?;
                        let steps_span = self.timing.begin("steps_head", None, rows, s)?;
                        scores = self.steps.as_ref().context("a head in steps without steps")?.head(self, w, s_count)?;
                        self.timing.end(steps_span, s)?;
                    }
                    DraftHeadOps::Selector { projection, predecessor, successor } => {
                        let top_k = match &self.context { DraftContext::Mla(context) => context.cfg.selector_top_k, _ => 16 };
                        let (logits, unary, candidates, scratch) = (w.head()?.logits.buffer.ptr,
                            w.head()?.unary.as_ref().context("selector workspace missing")?.buffer.ptr,
                            w.head()?.candidates.as_ref().context("selector workspace missing")?.buffer.ptr,
                            w.head()?.topk_workspace.as_ref().context("selector workspace missing")?.buffer.ptr);
                        if self.valid_vocab == c.vocab {
                            l.dflash_topk_width(logits, unary, candidates, scratch, s_count, block, c.drafts(), c.vocab, top_k, s)?;
                        } else {
                            l.dflash_topk_valid(logits, unary, candidates, scratch, s_count, block, c.drafts(), self.valid_vocab, c.vocab, top_k, s)?;
                        }
                        self.timing.end(head_span, s)?;
                        let select_span = self.timing.begin("selector_confidence", None, rows, s)?;
                        self.linear(w.n.buffer.ptr, projection, 0,
                            w.head()?.projected.as_ref().context("selector workspace missing")?.buffer.ptr, rows, h, c.rank)?;
                        let (projected, anchors, tokens, features) = (
                            w.head()?.projected.as_ref().context("selector workspace missing")?.buffer.ptr,
                            w.head()?.anchors.buffer.ptr, w.head()?.tokens.buffer.ptr,
                            w.head()?.features.as_ref().context("selector workspace missing")?.buffer.ptr);
                        if let Some(cap) = c.post_selector_softcap {
                            l.dflash_select_post_softcap(predecessor.buffer.ptr, successor.buffer.ptr, projected,
                                candidates, unary, anchors, tokens, features, s_count, block, c.drafts(), c.rank, top_k, cap, s)?;
                        } else {
                            l.dflash_select_width(predecessor.buffer.ptr, successor.buffer.ptr, projected,
                                candidates, unary, anchors, tokens, features, s_count, block, c.drafts(), c.rank, top_k, s)?;
                        }
                        self.timing.end(select_span, s)?;
                    }
                    DraftHeadOps::RnnMarkov { softcap, embedding, joint_w, joint_b, output, norms, rank } => {
                        // The target's soft cap on the base logits, then the recurrent Markov
                        // head draws every block row greedily (its bias is not capped).
                        l.cuda_logits_softcap_f32_async(w.head()?.logits.buffer.ptr, rows, c.vocab, c.vocab, *softcap, s)?;
                        self.timing.end(head_span, s)?;
                        let markov_span = self.timing.begin("markov", None, rows, s)?;
                        let workspace = self.markov_workspace.as_ref().context("mtp_dspark Markov workspace")?;
                        l.ml4_dspark_markov(w.head()?.logits.buffer.ptr, w.n.buffer.ptr, embedding.buffer.ptr,
                            joint_w.buffer.ptr, joint_b.buffer.ptr, output.buffer.ptr, norms.buffer.ptr,
                            w.head()?.anchors.buffer.ptr, w.head()?.tokens.buffer.ptr, workspace.buffer.ptr, s_count, block, c.vocab,
                            *rank, h, s)?;
                        self.timing.end(markov_span, s)?;
                    }
                }
                s_count * c.drafts()
            };
            // The round's results download on its stream; one host wait then
            // covers the round and both copies (no second, synchronous drain).
            // SAFETY: the device buffers hold `drafted` rows; the landing is
            // pinned, owned by the workspace and read only after the wait.
            let host = w.head()?.landing.buffer;
            let landing = |offset: usize, bytes: usize| cuteafd_ffi::CuteafdHostBuffer {
                ptr: host.ptr.cast::<u8>().add(offset).cast(), bytes, ..host };
            let token_buffer = if let DraftContext::Mla(context) = &self.context {
                if context.layout.parts().host_landing {
                    let views = context.layout.result_views(s_count)?;
                    ensure!(views[1].offset + views[1].bytes <= w.head()?.landing.buffer.bytes,
                        "draft landing differs from admitted host view");
                    bind_draft_view(w.head()?.tokens.buffer, &views[0])?
                } else { draft_view(w.head()?.tokens.buffer, 0, drafted * 4)? }
            } else { draft_view(w.head()?.tokens.buffer, 0, drafted * 4)? };
            landing_guard.arm();
            l.copy_d2h_host_buffer_async(landing(0, drafted * 4), token_buffer, drafted * 4, s)?;
            if let Some(scores) = scores {
                ensure!(scores.bytes >= drafted * 4 && host.bytes >= drafted * 8, "the head's scores or their landing are short");
                l.copy_d2h_host_buffer_async(landing(drafted * 4, drafted * 4),
                    CuteafdDeviceBuffer { bytes: drafted * 4, ..scores }, drafted * 4, s)?;
            }
            if read_features {
                // Four interleaved fields; a single contiguous DMA avoids a gather
                // kernel or a per-row copy. No additional stream wait.
                let span = self.timing.begin("candidate_features_d2h", None, drafted, s)?;
                l.copy_d2h_host_buffer_async(landing(drafted * 4, drafted * 16),
                    CuteafdDeviceBuffer { bytes: drafted * 16, ..w.head()?.features.as_ref().context("selector workspace missing")?.buffer }, drafted * 16, s)?;
                self.timing.end(span, s)?;
            }
            self.round.borrow_mut().wait(s)?;
            landing_guard.disarm();
        }
        if let Some(mut lease) = mla_lease.take() {
            let mut state = lease.context.state.borrow_mut();
            while let Some(&reservation) = lease.reservations.last() {
                state.pool.commit(reservation, 0)?;
                lease.reservations.pop();
            }
            let slots = sequences.iter().map(|seq| seq.slot).collect::<Vec<_>>();
            self.canonicalize_mla_windows(lease.context, &slots, &state.rings)?;
            if paired {
                if let Some(split) = &self.head_split {
                    split.peer.device.run(|| {
                        let DraftContext::Mla(peer_context) = &split.peer.context else { return Ok(()); };
                        let peer_state = peer_context.state.borrow();
                        split.peer.canonicalize_mla_windows(peer_context, &slots, &peer_state.rings)
                    })?;
                }
            }
        }
        self.timing.publish_completed()?;
        self.timing.dump_head_input(w.n.buffer, rows, h, s)?;
        let drafted = packed_offsets.as_ref().map_or(s_count * c.drafts(), |offsets| *offsets.last().unwrap() as usize);
        // Behind the tokens: the selector's four fields a token, or a steps head's one score a token.
        let steps_scores = self.steps.is_some() && self.score_source() != cuteafd_core::HeadScore::None;
        let landing_bytes = drafted * if read_features { 20 } else if steps_scores { 8 } else { 4 };
        let (tokens, features) = w.head()?.landing.bytes()[..landing_bytes].split_at(drafted * 4);
        let word = |b: &[u8], i: usize| u32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
        Ok((0..s_count).map(|i| {
            let (first, count) = match (&packed_offsets, depths) {
                (Some(offsets), _) => (offsets[i] as usize, (offsets[i + 1] - offsets[i]) as usize),
                (None, Some(depths)) => (i * c.drafts(), depths[i]),
                (None, None) => (i * c.drafts(), c.drafts()),
            };
            Draft {
                tokens: (first..first + count).map(|row| word(tokens, row)).collect(),
                // A token-only drafter (mtp_dspark) carries no selector features.
                features: if !trace_features { Vec::new() } else { (first..first + count).map(|row| {
                    let n = row * 4;
                    [0, 1, 2, 3].map(|k| f32::from_bits(word(features, n + k)))
                }).collect() },
                confidence: if policy_scores { (first..first + count).map(|row| {
                    f32::from_bits(word(features, row * 4 + 1))
                }).collect() } else if steps_scores {
                    (first..first + count).map(|row| f32::from_bits(word(features, row))).collect()
                } else { Vec::new() },
            }
        }).collect())
    }

    /// The last draft step's final-norm rows [sequences * block, hidden] BF16.
    pub fn last_hidden(&self, sequences: usize) -> Result<Vec<u8>> {
        let slot = self.workspace.borrow();
        let w = slot.as_ref().context("no draft step ran")?;
        let bytes = sequences * self.cfg.block * self.cfg.hidden * 2;
        let mut out = vec![0u8; bytes];
        // SAFETY: `self.stream` produced `w.n` and remains live on this device.
        unsafe { self.library.copy_d2h(&mut out, CuteafdDeviceBuffer { bytes, ..w.n.buffer }, self.stream)?; }
        Ok(out)
    }

    /// Retained vocabulary-head rows before selection (`sequences * block`,
    /// including the anchor row, after an uncompacted draft call; after a
    /// packed `depths` draft call only the leading `sum(depths)` packed draft
    /// rows were overwritten).
    pub fn last_logits(&self, sequences: usize) -> Result<Vec<f32>> {
        let slot = self.workspace.borrow();
        let w = slot.as_ref().context("no draft step ran")?;
        let bytes = sequences.checked_mul(self.cfg.block).and_then(|n| n.checked_mul(self.cfg.vocab))
            .and_then(|n| n.checked_mul(4)).context("draft logit readback overflow")?;
        ensure!(sequences > 0 && bytes <= w.head()?.logits.buffer.bytes, "draft logit readback exceeds workspace");
        let mut out = vec![0u8; bytes];
        // SAFETY: `self.stream` produced `w.head()?.logits` and remains live on this device.
        unsafe { self.library.copy_d2h(&mut out, CuteafdDeviceBuffer { bytes, ..w.head()?.logits.buffer }, self.stream)?; }
        Ok(out.chunks_exact(4).map(|value| f32::from_le_bytes(value.try_into().unwrap())).collect())
    }

    /// Copies BF16 tap rows (host, [n, taps * hidden]) into the tap buffer.
    pub fn put_taps(&self, rows: &[u8]) -> Result<()> {
        self.put(&self.taps, rows)
    }
}

/// Teacher-forced drafter replay on a golden sequence (after Hugh Madden's
/// glm53f-afd draft_record / draft_replay): the drafter's context follows
/// the golden taps one row at a time and it drafts after every token from
/// `start` on through the actual immutable resident mode. Legacy dual-copy
/// implementors retain their diagnostic modes. Prints the drafts accepted as a prefix of
/// the text and of the target's greedy picks (`greedy[p]`: the argmax of
/// the golden logits after token p; a draft past a miss of the text is not
/// scored against them), the first draft's greedy agreement and the draft
/// time; then how often the two modes drafted the same tokens.
/// `taps(first, n)` returns tap rows [n, taps * hidden] BF16.
/// What [`replay`] needs of a block drafter (GLM DFlash2, MiMo DFlash).
pub trait ReplayDrafter {
    fn block(&self) -> usize;
    /// Tokens one draft proposes (DFlash: the block's mask rows).
    fn drafts(&self) -> usize {
        self.block() - 1
    }
    /// Sequences a draft step takes (and ring slots).
    fn sequences(&self) -> usize;
    /// Only block dSpark exposes a uniformly windowed per-position context.
    fn context_window(&self) -> Option<usize> { None }
    /// Legacy dual-format implementations may retain their diagnostic arms.
    fn has_fp8(&self) -> bool { false }
    fn set_fp8(&self, _on: bool) {}
    /// New immutable implementations report one resident arithmetic mode,
    /// without asking replay to switch precision or weight storage.
    fn resident_modes(&self) -> Vec<ReplayMode> {
        if self.has_fp8() {
            vec![ReplayMode { name: "BF16", legacy_fp8: Some(false) },
                ReplayMode { name: "FP8", legacy_fp8: Some(true) }]
        } else {
            vec![ReplayMode { name: "BF16", legacy_fp8: None }]
        }
    }
    /// Ring context of slot 0 from tap rows [n, taps * hidden] at positions `first..first + n`.
    fn context(&self, taps: &[u8], first: usize) -> Result<()>;
    /// Draft tokens after each (slot, anchor, position).
    fn draft_tokens(&self, seqs: &[(usize, u32, usize)], anchor_rows: &[u8], head: *const c_void)
        -> Result<Vec<Vec<u32>>>;
    /// Longest context update one call takes.
    fn tap_rows(&self) -> usize;
    /// The last draft step's final-norm rows [sequences * block, hidden] BF16.
    fn last_hidden(&self, sequences: usize) -> Result<Vec<u8>>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReplayMode {
    pub name: &'static str,
    pub legacy_fp8: Option<bool>,
}

fn activate_replay_mode(drafter: &(impl ReplayDrafter + ?Sized), mode: ReplayMode) {
    if let Some(on) = mode.legacy_fp8 { drafter.set_fp8(on); }
}

impl ReplayDrafter for DflashDrafter<'_> {
    fn block(&self) -> usize {
        self.cfg.block
    }

    fn sequences(&self) -> usize {
        self.max_sequences.min(self.slots)
    }

    fn resident_modes(&self) -> Vec<ReplayMode> {
        vec![ReplayMode { name: self.representation.name(), legacy_fp8: None }]
    }

    fn context(&self, taps: &[u8], first: usize) -> Result<()> {
        let n = taps.len() / (self.cfg.taps.len() * self.cfg.hidden * 2);
        self.put_taps(taps)?;
        self.update(&(0..n).map(|r| ContextRow { tap_row: r, slot: 0, position: first + r }).collect::<Vec<_>>())?;
        // SAFETY: diagnostic replay owns this stream. Complete the reads of
        // taps and metadata before the next context call overwrites them.
        unsafe { self.library.cuda_stream_synchronize(self.stream) }
    }

    fn draft_tokens(&self, seqs: &[(usize, u32, usize)], anchor_rows: &[u8], head: *const c_void)
        -> Result<Vec<Vec<u32>>> {
        let seqs: Vec<DraftSeq> = seqs.iter().map(|&(slot, anchor, position)| DraftSeq { slot, anchor, position, valid_from: 0 }).collect();
        // Replay's caller keeps the target BF16 head owner live throughout.
        Ok(self.draft_from(&seqs, None, DraftInput::Rows(anchor_rows), HeadCall::Bf16(head), false)?.into_iter()
            .map(|d| d.tokens).collect())
    }

    fn tap_rows(&self) -> usize {
        TAP_ROWS
    }

    fn last_hidden(&self, sequences: usize) -> Result<Vec<u8>> {
        DflashDrafter::last_hidden(self, sequences)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn replay(drafter: &(impl ReplayDrafter + ?Sized), tokens: &[u32], greedy: &[u32],
    taps: &dyn Fn(usize, usize) -> Result<Vec<u8>>, embed: &dyn Fn(&[u32]) -> Result<Vec<u8>>, head: *const c_void,
    start: usize) -> Result<()> {
    replay_with(drafter, tokens, greedy, taps, embed, &|sequences, rows| {
        let sequences: Vec<_> = sequences.iter().map(|s| (s.slot, s.anchor, s.position)).collect();
        drafter.draft_tokens(&sequences, rows, head)
    }, start)
}

/// Diagnostic replay through a caller-owned draft path. A remote drafter can
/// scope its device and borrow the target head through its transport callback,
/// rather than treating a raw head pointer as resident on the draft device.
#[allow(clippy::too_many_arguments)]
pub fn replay_with(drafter: &(impl ReplayDrafter + ?Sized), tokens: &[u32], greedy: &[u32],
    taps: &dyn Fn(usize, usize) -> Result<Vec<u8>>, embed: &dyn Fn(&[u32]) -> Result<Vec<u8>>,
    draft: &dyn Fn(&[DraftSeq], &[u8]) -> Result<Vec<Vec<u32>>>, start: usize) -> Result<()> {
    let (block, drafts) = (drafter.block(), drafter.drafts());
    ensure!(tokens.len() > start + block && greedy.len() >= tokens.len(), "replay needs more than {} tokens", start + block);
    let anchors: Vec<usize> = (start..tokens.len() - block).collect();
    let modes = drafter.resident_modes();
    let mut outputs: Vec<Vec<Vec<u32>>> = Vec::new();
    // Final-norm rows of the first 64 anchors per mode.
    let mut hidden: Vec<Vec<Vec<f32>>> = Vec::new();
    for &mode in &modes {
        activate_replay_mode(drafter, mode);
        let (mut done, mut seconds) = (0usize, Vec::with_capacity(anchors.len()));
        let mut out = Vec::with_capacity(anchors.len());
        let mut rows_seen = Vec::new();
        let (mut text, mut greedy_ok, mut first) = (0usize, 0usize, 0usize);
        for &p in &anchors {
            while done < p {
                let n = (p - done).min(drafter.tap_rows());
                if super::retain_context_chunk(drafter.context_window(), done..done + n, p) {
                    drafter.context(&taps(done, n)?, done)?;
                }
                done += n;
            }
            let rows = embed(&[tokens[p]])?;
            let timer = std::time::Instant::now();
            let draft = draft(&[DraftSeq { slot: 0, anchor: tokens[p], position: p, valid_from: 0 }], &rows)?.remove(0);
            seconds.push(timer.elapsed().as_secs_f64());
            ensure!(draft.len() >= drafts, "no whole draft at anchor {p}: the drafter's context ends before the replay does");
            if rows_seen.len() < 64 {
                rows_seen.push(drafter.last_hidden(1)?.chunks_exact(2)
                    .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)).collect::<Vec<f32>>());
            }
            text += draft.iter().zip(&tokens[p + 1..]).take_while(|(d, t)| d == t).count();
            let mut kept = 0;
            while kept < drafts && draft[kept] == greedy[p + kept] && (kept == 0 || draft[kept - 1] == tokens[p + kept]) {
                kept += 1;
            }
            greedy_ok += kept;
            first += usize::from(draft[0] == greedy[p]);
            out.push(draft);
        }
        seconds.sort_by(f64::total_cmp);
        let n = anchors.len() as f64;
        println!("draft replay {}: {} anchors, accepted vs text {:.3}, vs greedy {:.3} of {drafts}, first draft = \
            greedy {:.1}%, draft median {:.3} ms (p10 {:.3}, p90 {:.3})", mode.name,
            anchors.len(), text as f64 / n, greedy_ok as f64 / n, 100.0 * first as f64 / n,
            1e3 * seconds[seconds.len() / 2], 1e3 * seconds[seconds.len() / 10], 1e3 * seconds[seconds.len() * 9 / 10]);
        outputs.push(out);
        hidden.push(rows_seen);
        // Draft steps of several sequences (slot i drafts at the last anchor's position).
        let p = *anchors.last().unwrap();
        let mut line = String::new();
        for count in [1usize, 2, 4, 8, 16].into_iter().filter(|&c| c <= drafter.sequences()) {
            let seqs: Vec<DraftSeq> = (0..count)
                .map(|slot| DraftSeq { slot, anchor: tokens[p], position: p, valid_from: 0 }).collect();
            let rows = embed(&vec![tokens[p]; count])?;
            let mut times = Vec::new();
            for run in 0..9 {
                let timer = std::time::Instant::now();
                draft(&seqs, &rows)?;
                if run >= 2 {
                    times.push(timer.elapsed().as_secs_f64());
                }
            }
            times.sort_by(f64::total_cmp);
            line += &format!(" {count}: {:.2}", 1e3 * times[times.len() / 2]);
        }
        println!("draft replay {} step ms by sequences (median of 7):{line}", mode.name);
    }
    if let [bf16, fp8] = &outputs[..] {
        let same = bf16.iter().zip(fp8).filter(|(a, b)| a == b).count();
        let prefix: usize = bf16.iter().zip(fp8).map(|(a, b)| a.iter().zip(b).take_while(|(x, y)| x == y).count()).sum();
        let cosine = |a: &[f32], b: &[f32]| {
            let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * f64::from(*y)).sum();
            let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
            dot / (norm(a) * norm(b)).max(1e-30)
        };
        let worst = hidden[0].iter().zip(&hidden[1]).map(|(a, b)| cosine(a, b)).fold(1f64, f64::min);
        println!("draft replay BF16 vs FP8: identical drafts {same}/{} ({:.1}%), common prefix {:.2} of {drafts}, \
            worst final-norm cosine over the first {} anchors {worst:.6}", bf16.len(), 100.0 * same as f64 / bf16.len() as f64,
            prefix as f64 / bf16.len() as f64, hidden[0].len());
    }
    if modes.iter().any(|mode| mode.legacy_fp8.is_some()) { drafter.set_fp8(true); }
    Ok(())
}

/// The golden sequence and its greedy picks (the argmax of each row of
/// `logits.bin`, [tokens, vocab] F32) from a golden directory.
pub fn golden_sequence(dir: &Path, vocab: usize) -> Result<(Vec<u32>, Vec<u32>)> {
    use std::io::Read;
    let tokens: Vec<u32> = std::fs::read(dir.join("tokens.bin"))?.chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
    let path = dir.join("logits.bin");
    let mut file = std::io::BufReader::with_capacity(1 << 24, std::fs::File::open(&path)?);
    let mut row = vec![0u8; vocab * 4];
    let mut greedy = Vec::with_capacity(tokens.len());
    for index in 0..tokens.len() {
        file.read_exact(&mut row)?;
        let values = row.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        crate::shared::golden_scores::check_reference_row(&path, index, &values)?;
        let (mut best, mut value) = (0u32, f32::NEG_INFINITY);
        for (i, &v) in values.iter().enumerate() {
            if v > value {
                (best, value) = (i as u32, v);
            }
        }
        greedy.push(best);
    }
    Ok((tokens, greedy))
}

#[cfg(test)]
mod checkpoint_header_tests {
    use super::*;

    #[test]
    fn native_pool_exhaustion_survives_context_and_the_boxed_family_boundary() {
        use cuteafd_engine::prefix::{DraftPageError, PoolExhausted};
        let pages = PoolExhausted { needed: 4, free: 2, capacity: 8 };
        let native = anyhow::Error::new(DraftPageError::Exhausted(pages)).context("MLA reservation");
        let boxed = box_draft_page_error(native);
        assert!(matches!(boxed.downcast_ref::<DraftPageError>(),
            Some(DraftPageError::Exhausted(actual)) if *actual == pages));
    }

    struct HeaderSnapshot(std::path::PathBuf);
    impl Drop for HeaderSnapshot {
        fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
    }

    fn expert_only_snapshot() -> HeaderSnapshot {
        use std::io::Write;
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let root = std::env::var_os("CARGO_TARGET_DIR").map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from("target"));
        let path = root.join("header-test-fixtures").join(format!("dflash-{}-{}", std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)));
        std::fs::create_dir_all(&path).unwrap();
        let fixture = HeaderSnapshot(path);
        let config = serde_json::json!({
            "model_type": "glm_moe_dsa", "architectures": ["GlmMoeDsaForCausalLM"],
            "quantization_config": {"quant_method": "fp8"},
            "vocab_size": 16, "hidden_size": 128, "num_hidden_layers": 1,
            "num_attention_heads": 1, "q_lora_rank": 128, "kv_lora_rank": 128,
            "qk_nope_head_dim": 128, "qk_rope_head_dim": 64, "v_head_dim": 128,
            "index_n_heads": 1, "index_head_dim": 128, "index_topk": 1,
            "first_k_dense_replace": 0, "intermediate_size": 128, "n_routed_experts": 1,
            "num_experts_per_tok": 1, "moe_intermediate_size": 128, "n_shared_experts": 1,
            "routed_scaling_factor": 1.0, "scoring_func": "sigmoid", "topk_method": "noaux_tc",
            "rms_norm_eps": 1e-5, "rope_theta": 10000.0,
        });
        std::fs::write(fixture.0.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        let mut headers = serde_json::Map::new();
        let mut index = serde_json::Map::new();
        let mut offset = 0usize;
        for (name, dtype, shape, bytes) in [
            ("lm_head.weight".to_owned(), "BF16", vec![16, 128], 4096),
            ("model.layers.0.mlp.experts.0.gate_proj.weight".into(), "F8_E4M3", vec![128, 128], 16384),
            ("model.layers.0.mlp.experts.0.up_proj.weight".into(), "F8_E4M3", vec![128, 128], 16384),
            ("model.layers.0.mlp.experts.0.down_proj.weight".into(), "F8_E4M3", vec![128, 128], 16384),
            ("model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv".into(), "F32", vec![1, 1], 4),
            ("model.layers.0.mlp.experts.0.up_proj.weight_scale_inv".into(), "F32", vec![1, 1], 4),
            ("model.layers.0.mlp.experts.0.down_proj.weight_scale_inv".into(), "F32", vec![1, 1], 4),
        ] {
            headers.insert(name.clone(), serde_json::json!({"dtype": dtype, "shape": shape,
                "data_offsets": [offset, offset + bytes]}));
            index.insert(name, serde_json::Value::String("weights.safetensors".into()));
            offset += bytes;
        }
        let header = serde_json::to_vec(&headers).unwrap();
        let mut file = std::fs::File::create(fixture.0.join("weights.safetensors")).unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        file.write_all(&header).unwrap();
        file.set_len((8 + header.len() + offset) as u64).unwrap();
        std::fs::write(fixture.0.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map": index})).unwrap()).unwrap();
        fixture
    }

    #[test]
    fn target_head_guard_checks_checkpoint_independently_of_catalog_headers() {
        let fixture = expert_only_snapshot();
        let catalog = cuteafd_loader::read_expert_catalog(&fixture.0).unwrap();
        assert!(catalog.fp8().is_some());
        assert_eq!(catalog.tensors().len(), 1);
        assert_eq!(catalog.tensor("lm_head.weight").unwrap().metadata.dtype, DType::Bf16);
        check_snapshot_target_head(&fixture.0, "lm_head", 128, 16, false).unwrap();
        assert!(check_snapshot_target_head(&fixture.0, "lm_head", 128, 16, true).is_err());
        assert!(check_snapshot_target_head(&fixture.0, "lm_head", 128, 32, false).is_err());
        let index_path = fixture.0.join("model.safetensors.index.json");
        let mut index = cuteafd_loader_placement::plan::checkpoint::read_json(&index_path).unwrap();
        index["weight_map"]["lm_head.weight"] = "missing.safetensors".into();
        std::fs::write(index_path, serde_json::to_vec(&index).unwrap()).unwrap();
        assert!(check_snapshot_target_head(&fixture.0, "lm_head", 128, 16, false).is_err());
    }

    fn native_head_snapshot(bits: usize) -> HeaderSnapshot {
        native_head_snapshot_named(bits, "lm_head")
    }

    fn native_head_snapshot_named(bits: usize, stem: &str) -> HeaderSnapshot {
        use std::io::Write;
        let fixture = expert_only_snapshot();
        let index_path = fixture.0.join("model.safetensors.index.json");
        let mut index = cuteafd_loader_placement::plan::checkpoint::read_json(&index_path).unwrap();
        let map = index["weight_map"].as_object_mut().unwrap();
        map.remove("lm_head.weight");
        // Published K6 head storage, split across indexed shards to cover every companion.
        for (shard, tensors) in [
            ("head.safetensors", vec![("trellis", "I16", vec![8, 16, 16 * bits], 128 * 256 * bits / 8)]),
            ("head-vectors.safetensors", vec![("suh", "F16", vec![128], 256),
                ("svh", "F16", vec![256], 512), ("mcg", "I32", vec![], 4)]),
        ] {
            let mut headers = serde_json::Map::new();
            let mut offset = 0;
            for (suffix, dtype, shape, bytes) in tensors {
                let name = format!("{stem}.{suffix}");
                headers.insert(name.clone(), serde_json::json!({"dtype": dtype, "shape": shape,
                    "data_offsets": [offset, offset + bytes]}));
                map.insert(name, shard.into());
                offset += bytes;
            }
            let header = serde_json::to_vec(&headers).unwrap();
            let mut file = std::fs::File::create(fixture.0.join(shard)).unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            file.write_all(&header).unwrap();
            file.set_len((8 + header.len() + offset) as u64).unwrap();
        }
        std::fs::write(index_path, serde_json::to_vec(&index).unwrap()).unwrap();
        fixture
    }

    #[test]
    fn dflash_target_resolves_indexed_native_k6_head_without_bf16_or_side_metadata() {
        let fixture = native_head_snapshot(6);
        check_snapshot_target_head(&fixture.0, "lm_head", 128, 256, false).unwrap();
        assert!(check_snapshot_target_head(&fixture.0, "lm_head", 128, 256, true).is_err());
        assert!(check_snapshot_target_head(&fixture.0, "lm_head", 128, 128, false).is_err());
        assert!(check_snapshot_target_head(&fixture.0, "lm_head", 256, 256, false).is_err());
    }

    #[test]
    fn target_head_widths_follow_the_checkpoint_family_not_the_tensor_stem() {
        for (architecture, model_type, stem, widths) in [
            ("GlmMoeDsaForCausalLM", "glm_moe_dsa", "lm_head", &[6, 8][..]),
            ("Glm5NextForConditionalGeneration", "glm5_next", "lm_head", &[4, 6, 8][..]),
            ("KimiK3ForConditionalGeneration", "kimi_k3", "language_model.lm_head", &[4, 6, 8][..]),
            ("MistralLarge4ForConditionalGeneration", "mistral_large4", "output", &[6][..]),
        ] {
            for bits in [4, 6, 8] {
                let fixture = native_head_snapshot_named(bits, stem);
                let path = fixture.0.join("config.json");
                let mut config = cuteafd_loader_placement::plan::checkpoint::read_json(&path).unwrap();
                config["architectures"] = serde_json::json!([architecture]);
                config["model_type"] = model_type.into();
                std::fs::write(path, serde_json::to_vec(&config).unwrap()).unwrap();
                let result = check_snapshot_target_head(&fixture.0, stem, 128, 256, false);
                assert_eq!(result.is_ok(), widths.contains(&bits), "{architecture} K{bits}: {result:?}");
                if let Err(error) = result {
                    assert!(error.to_string().contains(&format!("shipping widths {widths:?}")), "{error}");
                }
            }
        }
    }

    #[test]
    fn ml4_target_resolves_real_consolidated_output_bf16_headers() {
        use std::io::Write;
        let fixture = expert_only_snapshot();
        let publication: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/tests/fixtures/ml4-published-native-headers.json")).unwrap();
        let headers = publication["headers"].as_object().unwrap().iter()
            .filter(|(name, _)| name.starts_with("output.")).map(|(name, header)| (name.clone(), header.clone()))
            .collect::<serde_json::Map<_, _>>();
        assert_eq!(headers.len(), 1);
        assert_eq!(headers["output.weight"]["dtype"], "BF16");
        assert_eq!(headers["output.weight"]["shape"], serde_json::json!([204800, 6144]));
        let extent = headers.values().map(|h| h["data_offsets"][1].as_u64().unwrap()).max().unwrap();
        let bytes = serde_json::to_vec(&headers).unwrap();
        let mut shard = std::fs::File::create(fixture.0.join("model-00073-of-00073.safetensors")).unwrap();
        shard.write_all(&(bytes.len() as u64).to_le_bytes()).unwrap();
        shard.write_all(&bytes).unwrap();
        // Sparse extent only: the guard reads the real headers, never the head payload.
        shard.set_len(8 + bytes.len() as u64 + extent).unwrap();
        let map = headers.keys().map(|name| (name.clone(), serde_json::json!("model-00073-of-00073.safetensors")))
            .collect::<serde_json::Map<_, _>>();
        let mut config = cuteafd_loader_placement::plan::testing::mistral_large4_config();
        config["quantization_config"] = serde_json::json!({"quant_method":"exl3"});
        std::fs::write(fixture.0.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();
        std::fs::remove_file(fixture.0.join("model.safetensors.index.json")).unwrap();
        std::fs::write(fixture.0.join("consolidated.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({"weight_map":map})).unwrap()).unwrap();
        let cfg = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&config).unwrap();
        check_snapshot_target_head(&fixture.0, cfg.head(), cfg.hidden, cfg.vocab_size, false).unwrap();
        assert!(check_snapshot_target_head(&fixture.0, "lm_head", cfg.hidden, cfg.vocab_size, false).is_err());
        assert!(check_snapshot_target_head(&fixture.0, "", cfg.hidden, cfg.vocab_size, false).is_err());
        assert!(check_snapshot_target_head(&fixture.0, cfg.head(), cfg.hidden, cfg.vocab_size, true).is_err());
    }

    #[test]
    fn target_head_guard_requires_the_explicit_output_stem() {
        let fixture = native_head_snapshot_named(6, "output");
        check_snapshot_target_head(&fixture.0, "output", 128, 256, false).unwrap();
        assert!(check_snapshot_target_head(&fixture.0, "lm_head", 128, 256, false).is_err());
        assert!(check_snapshot_target_head(&fixture.0, "", 128, 256, false).is_err());
        assert!(check_snapshot_target_head(&fixture.0, "output", 128, 256, true).is_err());
    }

    #[test]
    fn dflash_target_rejects_missing_k6_companions_duplicate_bf16_and_wrong_bits() {
        for suffix in ["trellis", "suh", "svh", "mcg"] {
            let fixture = native_head_snapshot(6);
            let path = fixture.0.join("model.safetensors.index.json");
            let mut index = cuteafd_loader_placement::plan::checkpoint::read_json(&path).unwrap();
            index["weight_map"].as_object_mut().unwrap().remove(&format!("lm_head.{suffix}"));
            std::fs::write(path, serde_json::to_vec(&index).unwrap()).unwrap();
            assert!(check_snapshot_target_head(&fixture.0, "lm_head", 128, 256, false).is_err(), "missing {suffix}");
        }
        let fixture = native_head_snapshot(6);
        let path = fixture.0.join("model.safetensors.index.json");
        let mut index = cuteafd_loader_placement::plan::checkpoint::read_json(&path).unwrap();
        index["weight_map"]["lm_head.weight"] = "weights.safetensors".into();
        std::fs::write(path, serde_json::to_vec(&index).unwrap()).unwrap();
        assert!(check_snapshot_target_head(&fixture.0, "lm_head", 128, 256, false).is_err());
        let fixture = native_head_snapshot(4);
        let error = check_snapshot_target_head(&fixture.0, "lm_head", 128, 256, false).unwrap_err().to_string();
        assert!(error.contains("unsupported dense core width K4") && error.contains("shipping widths [6, 8]"), "{error}");
    }

    #[test]
    fn dflash_target_rejects_malformed_or_unreadable_indexed_k6_companions() {
        use std::io::{Read, Seek, SeekFrom, Write};
        for (member, field, value) in [
            ("lm_head.suh", "dtype", serde_json::json!("BF16")),
            ("lm_head.svh", "shape", serde_json::json!([128])),
            ("lm_head.mcg", "dtype", serde_json::json!("F32")),
        ] {
            let fixture = native_head_snapshot(6);
            let path = fixture.0.join("head-vectors.safetensors");
            let mut file = std::fs::OpenOptions::new().read(true).write(true).open(path).unwrap();
            let mut size = [0; 8];
            file.read_exact(&mut size).unwrap();
            let mut bytes = vec![0; u64::from_le_bytes(size) as usize];
            file.read_exact(&mut bytes).unwrap();
            let mut header: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            header[member][field] = value;
            let header = serde_json::to_vec(&header).unwrap();
            file.seek(SeekFrom::Start(0)).unwrap();
            file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
            file.write_all(&header).unwrap();
            file.set_len((8 + header.len() + 772) as u64).unwrap();
            assert!(check_snapshot_target_head(&fixture.0, "lm_head", 128, 256, false).is_err(), "{member} {field}");
        }
        let fixture = native_head_snapshot(6);
        std::fs::remove_file(fixture.0.join("head-vectors.safetensors")).unwrap();
        assert!(check_snapshot_target_head(&fixture.0, "lm_head", 128, 256, false).is_err());
    }

    #[test]
    fn installed_glm_k6_index_resolves_a_dflash_target_head() {
        let home = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_HF_HOME").map(std::path::PathBuf::from).expect("CUTEAFD_DEPLOYMENT_TEST_HF_HOME is required");
        // The standalone Core-K6 checkpoint is retired; its core is the MC checkpoint's k6-compact view.
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
        let snapshot = home.join("hub/models--wrldsuksgo2mars--GLM-5.3-EXL3-K4-MC/snapshots")
            .join("2e42b53e61f0f59f664c915fe2424ce9c9fa5f8e");
        let view = CheckpointView::select(&snapshot, CoreView::K6Compact)
            .expect("required installed MC k6-compact view missing");
        assert!(view.index_path().is_file(), "required installed K6 index missing");
        let index = cuteafd_loader_placement::plan::checkpoint::read_json(&view.index_path()).unwrap();
        assert!(index["weight_map"].get("lm_head.weight").is_none());
        assert!(index["weight_map"].get("lm_head.trellis").is_some());
        check_view_target_head(&view, "lm_head", 6144, 154880, false).unwrap();
    }

    fn fixture(dtype: DType) -> Checkpoint {
        Checkpoint { data: vec![0x80, 0x3f, 0, 0x40, 0x40, 0x40, 0x80, 0x40],
            tensors: HashMap::from([("fc.weight".into(), SafetensorsTensorMetadata {
                name: "fc.weight".into(), dtype, shape: vec![2, 2], byte_offset: 0, byte_length: 8,
            })]) }
    }

    #[test]
    fn bf16_payload_is_read_without_conversion() {
        let checkpoint = fixture(DType::Bf16);
        assert_eq!(checkpoint.bytes("fc.weight", &[2, 2]).unwrap(), checkpoint.data);
    }

    #[test]
    fn equal_width_other_dtypes_cannot_be_reinterpreted_as_bf16() {
        for dtype in [DType::F16, DType::I16] {
            let checkpoint = fixture(dtype.clone());
            let error = checkpoint.bytes("fc.weight", &[2, 2]).unwrap_err().to_string();
            assert!(error.contains("fc.weight") && error.contains("must be BF16"));
            assert!(error.contains(&format!("{dtype:?}")));
        }
    }

    #[test]
    fn bf16_dtype_does_not_bypass_shape_or_storage_guards() {
        let mut checkpoint = fixture(DType::Bf16);
        assert!(checkpoint.bytes("fc.weight", &[4, 1]).is_err());
        checkpoint.tensors.get_mut("fc.weight").unwrap().byte_length = 6;
        assert!(checkpoint.bytes("fc.weight", &[2, 2]).is_err());
    }

    #[test]
    fn admitted_buffers_move_once_and_drop_partial_failures_without_retry() {
        use cuteafd_loader_plan::formats::dflash::MlaDraftBuffer;
        use std::rc::Rc;
        struct Owner(Rc<Cell<usize>>);
        impl Drop for Owner { fn drop(&mut self) { self.0.set(self.0.get() + 1); } }
        let dropped = Rc::new(Cell::new(0));
        let recipes = [MlaDraftBuffer { name: "h".into(), bytes: 256, kind: cuteafd_core::memory_layout::MemoryKind::DrafterWorkspace },
            MlaDraftBuffer { name: "native_scratch".into(), bytes: 1024, kind: cuteafd_core::memory_layout::MemoryKind::DrafterWorkspace }];
        let make = || Owner(dropped.clone());
        let mut buffers = AdmittedBuffers::new(&recipes, vec![make(), make()]).unwrap();
        let common = buffers.take("h").unwrap();
        assert!(buffers.take("h").is_err());
        let typed = buffers.take("native_scratch").unwrap();
        buffers.finish().unwrap();
        assert_eq!(dropped.get(), 0);
        drop((common, typed));
        assert_eq!(dropped.get(), 2);
        let mut buffers = AdmittedBuffers::new(&recipes, vec![make(), make()]).unwrap();
        let common = buffers.take("h").unwrap();
        assert!(buffers.finish().is_err());
        assert_eq!(dropped.get(), 3);
        drop(common);
        assert_eq!(dropped.get(), 4);
        assert!(AdmittedBuffers::new(&recipes, vec![make()]).is_err());
        assert_eq!(dropped.get(), 5);
        let duplicates = [recipes[0].clone(), recipes[0].clone()];
        assert!(AdmittedBuffers::new(&duplicates, vec![make(), make()]).is_err());
        assert_eq!(dropped.get(), 7);
    }

    /// The rule that all block drafters share: who gets into a batch, with what beside it, and where the drafts go (#1471).
    #[test]
    fn only_sequences_with_a_blocks_rows_left_get_into_a_batch() -> Result<()> {
        let (block, end) = (8, 100);
        let sequence = |slot, position| DraftSeq { slot, anchor: 0, position, valid_from: 0 };
        let run = |positions: &[usize], end| -> Result<(Vec<usize>, Vec<Vec<u32>>)> {
            let sequences = positions.iter().enumerate().map(|(slot, &position)| sequence(slot, position)).collect::<Vec<_>>();
            let mut batch = Vec::new();
            let drafts = draft_whole_blocks(&sequences, block, end, |kept, places| {
                assert!(kept.iter().zip(places).all(|(seq, &place)| seq.slot == place));
                batch = places.to_vec();
                Ok(kept.iter().map(|seq| Draft { tokens: vec![seq.slot as u32], ..Default::default() }).collect())
            })?;
            Ok((batch, drafts.into_iter().map(|draft| draft.tokens).collect()))
        };
        assert_eq!(run(&[end - 8, 5], Some(end))?, (vec![0, 1], vec![vec![0], vec![1]]), "a whole block still fits");
        assert_eq!(run(&[end - 7, 5, end - 3, 9, end], Some(end))?, (vec![1, 3], vec![vec![], vec![1], vec![], vec![3], vec![]]));
        assert_eq!(run(&[end - 5, end - 3], Some(end))?, (vec![], vec![vec![], vec![]]), "no batch at all");
        assert_eq!(run(&[end - 3, end + 50], None)?, (vec![0, 1], vec![vec![0], vec![1]]), "rings without an end");
        assert_eq!(run(&[usize::MAX], Some(end))?, (vec![], vec![vec![]]));
        // What a caller gives for every sequence is taken by place too.
        assert_eq!(values_at(&[10, 11, 20, 21, 30, 31], 3, &[1, 2])?, [20, 21, 30, 31]);
        assert_eq!(values_at(&[10, 11, 20, 21, 30, 31], 3, &[0, 1, 2])?, [10, 11, 20, 21, 30, 31]);
        assert!(values_at(&[1, 2, 3], 2, &[0]).is_err() && values_at::<u8>(&[], 0, &[]).is_err());
        assert!(draft_whole_blocks(&[], block, Some(end), |_, _| anyhow::bail!("as before")).is_err(), "an empty request still reaches the drafter");
        Ok(())
    }

    #[test]
    fn mla_sequence_at_the_end_of_the_context_goes_on_without_drafts() -> Result<()> {
        physical_tests::with_mla_fixture(false, false, true, |fixture, library, drafter, _, _|
            physical_tests::only_whole_blocks_are_drafted(fixture, library, drafter))
    }

    fn mla_config() -> cuteafd_loader_plan::formats::dflash::MlaDflashConfig {
        use cuteafd_loader_io::formats::mla::MlaGeometry;
        use cuteafd_loader_plan::{formats::dflash::MlaDflashConfig, formats::block_dspark::DsparkRotaryPlan};
        let cfg = MlaDflashConfig { hidden_stream: Default::default(), mla: MlaGeometry { hidden: 7168, heads: 64,
            q_rank: 1536, kv_rank: 512, nope: 128, rope: 64, value: 128 },
            intermediate: 14336, eps: 1e-5, block: 8, group: 16, selector_rank: 256,
            selector_top_k: 16, taps: vec![19, 37, 66, 78, 90], vocab: 163840,
            mask_token: 163592, max_context: 1048576, windows: vec![Some(4096), None],
            rotary: DsparkRotaryPlan { inv_freq: vec![1.; 32], attention_factor: 1., softmax_factor: 1. },
            kind: cuteafd_core::coordinator_programs::MlaDraftKind::Dflash2, markov_rank: 0 };
        cfg
    }

    fn mla_cache_state() -> cuteafd_loader_plan::formats::dflash::MlaDraftCacheState {
        cuteafd_loader_plan::formats::dflash::MlaDraftCacheState::new(
            mla_config().cache_layout(2, 262144, cuteafd_core::MlaKvLayout::Bf16).unwrap()).unwrap()
    }

    /// The page restore's ring step is the shared `restored_rings` (Kimi's path, unchanged): the
    /// rings it returns equal the clone-and-restore it replaced, and leave the live rings alone.
    #[test]
    fn restored_rings_is_the_page_restores_old_ring_step() {
        use cuteafd_loader_plan::draft_representation::{GlmDraftCapacity, GlmDraftRepresentation};
        let layout = mla_config().runtime_layout(GlmDraftRepresentation::Fp8Only,
            GlmDraftCapacity::new(2, 2, 8).unwrap(), 262144, 128, 188, 2, cuteafd_core::MlaKvLayout::Bf16).unwrap();
        let mut state = MlaPagedState::new(&layout).unwrap();
        state.reset(0, 513).unwrap();
        for (origin, end) in [(0, 0), (0, 4100), (513, 9000), (0, 262144)] {
            let mut old = state.rings.clone();
            old.restore_frontier(1, origin, end).unwrap();
            let new = state.restored_rings(1, origin, end).unwrap();
            assert_eq!(new.frontier(1).unwrap(), old.frontier(1).unwrap());
            assert_eq!(new.frontier(0).unwrap(), old.frontier(0).unwrap());
            assert_eq!(state.rings.frontier(0).unwrap(), (513, 513), "live rings untouched");
        }
        assert!(state.restored_rings(1, 9, 8).is_err());
        assert!(state.restored_rings(1, 0, 262145).is_err());
    }

    /// A window-ring drafter's restore (mtp_dspark): rings at the canonical `(0, F)`, a pageless
    /// binding that resumes producers at `F`, and the same slot later rebinds cold.
    #[test]
    fn window_restore_binds_the_canonical_frontier_and_resumes_at_it() {
        use cuteafd_loader_plan::draft_representation::{GlmDraftCapacity, GlmDraftRepresentation};
        let mut cfg = mla_config();
        cfg.windows = vec![Some(4096), Some(4096)];
        let layout = cfg.runtime_layout(GlmDraftRepresentation::Fp8Only,
            GlmDraftCapacity::new(2, 2, 8).unwrap(), 262144, 128, 188, 2, cuteafd_core::MlaKvLayout::Bf16).unwrap();
        assert_eq!(layout.paged_cache().full_layers, 0);
        let mut state = MlaPagedState::new(&layout).unwrap();
        state.reset(0, 0).unwrap();
        state.restore_windows(0, 5000).unwrap();
        assert_eq!(state.rings.frontier(0).unwrap(), (0, 5000));
        let binding = state.bindings[0].unwrap();
        assert_eq!(state.pool.frontier(binding).unwrap(), (5000, 5000));
        let proposal = state.reserve(0, 5000, 8).unwrap();
        state.pool.commit(proposal, 0).unwrap();
        assert!(state.reserve(0, 4999, 8).is_err(), "producers resume only at the restored frontier");
        assert!(state.restore_windows(0, 262145).is_err());
        assert_eq!(state.rings.frontier(0).unwrap(), (0, 5000), "a refused restore changes nothing");
        state.reset(0, 6000).unwrap();
        assert_eq!(state.rings.frontier(0).unwrap(), (6000, 6000));
    }

    #[test]
    fn mla_window_slots_at_context_boundary_never_reserve_full_context_pages() {
        use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, draft_representation::GlmDraftRepresentation};
        use cuteafd_loader_plan::formats::dflash::MlaDraftCacheRequest;
        let mut cfg = mla_config();
        cfg.kind = cuteafd_core::coordinator_programs::MlaDraftKind::Ml4Dspark;
        cfg.mla = cuteafd_loader_io::formats::mla::MlaGeometry { hidden: 6144, heads: 64,
            q_rank: 0, kv_rank: 512, nope: 64, rope: 64, value: 128 };
        cfg.block = 3;
        cfg.intermediate = 24576;
        cfg.group = 0;
        cfg.selector_rank = 512;
        cfg.selector_top_k = 0;
        cfg.markov_rank = 512;
        cfg.vocab = 204800;
        cfg.taps = vec![1, 18, 36, 54, 71];
        cfg.windows = vec![Some(2048); 3];
        let layout = cfg.runtime_layout(GlmDraftRepresentation::Bf16Only,
            GlmDraftCapacity::new(3, 3, cfg.block).unwrap(), 4096, 4096, 188, 0,
            cuteafd_core::MlaKvLayout::Fp8).unwrap();
        assert_eq!(layout.paged_cache().full_layers, 0);
        let mut state = MlaPagedState::new(&layout).unwrap();
        for start in [TAP_ROWS + 19, 4096 - cfg.block] {
            let origin = start - TAP_ROWS;
            let mut sequences = Vec::new();
            for slot in 0..3 {
                state.reset(slot, origin).unwrap();
                let rows = (0..TAP_ROWS).map(|tap_row| ContextRow {
                    tap_row, slot, position: origin + tap_row }).collect::<Vec<_>>();
                let (plan, reservations) = MlaContextUpdate::checked_paged(&mut state, &layout, &rows).unwrap();
                assert!(reservations.is_empty());
                state.rings = plan.next;
                sequences.push(DraftSeq { slot, anchor: 0, position: start, valid_from: origin });
            }
            for _ in 0..9 {
                let mut reservations = Vec::new();
                state.reserve_proposals(&layout, &sequences, cfg.block, &mut reservations).unwrap();
                assert!(reservations.is_empty());
                let requests = sequences.iter().map(|seq| MlaDraftCacheRequest {
                    slot: seq.slot, position: seq.position, valid_from: seq.valid_from }).collect::<Vec<_>>();
                for layer in 0..cfg.windows.len() {
                    state.block_batches(layer, &requests, &reservations, false).unwrap();
                }
                assert_eq!(state.pool.free(), state.pool.capacity());
            }
            let mut invalid = sequences.clone();
            invalid[1].valid_from += 1;
            assert!(state.reserve_proposals(&layout, &invalid, cfg.block, &mut Vec::new()).is_err());
            invalid = sequences.clone();
            invalid[1].slot = invalid[0].slot;
            assert!(state.reserve_proposals(&layout, &invalid, cfg.block, &mut Vec::new()).is_err());
            assert_eq!(state.rings.frontier(2).unwrap(), (origin, start));
        }
    }

    #[test]
    fn mla_full_layer_proposals_still_reserve_and_release_pool_pages() {
        use cuteafd_loader_plan::draft_representation::{GlmDraftCapacity, GlmDraftRepresentation};
        let cfg = mla_config();
        let layout = cfg.runtime_layout(GlmDraftRepresentation::Fp8Only,
            GlmDraftCapacity::new(2, 2, cfg.block).unwrap(), 4096, 4096, 188, 2,
            cuteafd_core::MlaKvLayout::Fp8).unwrap();
        assert_eq!(layout.paged_cache().full_layers, 1);
        let mut state = MlaPagedState::new(&layout).unwrap();
        let mut sequences = Vec::new();
        for slot in 0..2 {
            state.reset(slot, 19).unwrap();
            let rows = (0..64).map(|tap_row| ContextRow { tap_row, slot, position: 19 + tap_row }).collect::<Vec<_>>();
            let (plan, reservations) = MlaContextUpdate::checked_paged(&mut state, &layout, &rows).unwrap();
            assert_eq!(reservations.len(), 1);
            state.pool.commit(reservations[0], 64).unwrap();
            state.rings = plan.next;
            sequences.push(DraftSeq { slot, anchor: 0, position: 83, valid_from: 19 });
        }
        assert_eq!(state.pool.free(), 62);
        let mut reservations = Vec::new();
        state.reserve_proposals(&layout, &sequences, cfg.block, &mut reservations).unwrap();
        assert_eq!(reservations.len(), 2);
        assert_eq!(state.pool.free(), 60);
        for reservation in reservations {
            assert_eq!((reservation.start(), reservation.end()), (83, 83 + cfg.block));
            assert_eq!(state.pool.destinations(reservation).unwrap().len(), cfg.block);
            state.pool.commit(reservation, 0).unwrap();
        }
        assert_eq!(state.pool.free(), 62);
    }

    #[test]
    fn mla_pooled_producers_and_proposals_share_only_the_admitted_budget() {
        use cuteafd_loader_plan::{draft_representation::GlmDraftCapacity, draft_representation::GlmDraftRepresentation};
        use cuteafd_loader_plan::formats::dflash::MlaDraftCacheRequest;
        let layout = mla_config().runtime_layout(GlmDraftRepresentation::Fp8Only,
            GlmDraftCapacity::new(2, 2, 8).unwrap(), 262144, 128, 188, 2, cuteafd_core::MlaKvLayout::Bf16).unwrap();
        let mut state = MlaPagedState::new(&layout).unwrap();
        assert_eq!(state.pool.capacity(), 2);
        state.reset(0, 513).unwrap();
        state.reset(1, 17000).unwrap();
        let rows = (0..64).flat_map(|i| [
            ContextRow { tap_row: 2 * i, slot: 0, position: 513 + i },
            ContextRow { tap_row: 2 * i + 1, slot: 1, position: 17000 + i },
        ]).collect::<Vec<_>>();
        let (plan, reservations) = MlaContextUpdate::checked_paged(&mut state, &layout, &rows).unwrap();
        assert_eq!(state.pool.free(), 0);
        let full: std::collections::BTreeSet<_> = plan.slots[1].iter().copied().collect();
        assert_eq!(full.len(), 128);
        assert!(full.iter().all(|&row| (0..128).contains(&row)));
        assert_eq!(plan.slots[0][1], state.rings.context_rows(0, 1, 17000, 1).unwrap()[0]);
        for reservation in reservations { state.pool.commit(reservation, 64).unwrap(); }
        state.rings = plan.next;
        // Exhaustion is transactional, including the ring frontier and existing destinations.
        assert!(state.reserve(0, 577, 8).is_err());
        assert_eq!(state.rings.frontier(0).unwrap(), (513, 577));
        state.discard(1).unwrap();
        let proposal = state.reserve(0, 577, 8).unwrap();
        let request = [MlaDraftCacheRequest { slot: 0, position: 577, valid_from: 513 }];
        let batches = state.block_batches(1, &request, &[proposal], true).unwrap();
        assert_eq!(batches[0].slots, state.pool.destinations(proposal).unwrap());
        assert_eq!(&batches[0].page_table[..2], state.pool.page_table(proposal).unwrap());
        state.pool.commit(proposal, 0).unwrap();
        assert_eq!(state.pool.free(), 1);
        // Rebinding is a zero-page cold(P), even after fragmented/interleaved ownership.
        state.reset(0, 100001).unwrap();
        assert_eq!(state.pool.free(), state.pool.capacity());
        assert_eq!(state.rings.frontier(0).unwrap(), (100001, 100001));
        let (_, reservations) = MlaContextUpdate::checked_paged(&mut state, &layout,
            &[ContextRow { tap_row: 0, slot: 0, position: 100001 }]).unwrap();
        assert_eq!(state.pool.destinations(reservations[0]).unwrap()[0] % 64, 0);
        state.pool.commit(reservations[0], 0).unwrap();
        state.discard(0).unwrap();
        assert_eq!(state.pool.free(), state.pool.capacity());
    }

    #[test]
    fn mla_long_prefill_tail_matches_contiguous_canonical_owners_and_frontiers() {
        use cuteafd_loader_plan::{formats::dflash::MlaDraftCacheRequest, formats::dflash::MlaDraftCacheState};
        let mut cfg = mla_config();
        cfg.block = 3;
        cfg.windows = vec![Some(RING); 3];
        let layout = cfg.cache_layout(1, 1 << 20, cuteafd_core::MlaKvLayout::Fp8).unwrap();
        for length in [8192usize, 8332] {
            let mut contiguous = MlaDraftCacheState::new(layout.clone()).unwrap();
            contiguous.reset(0, 0).unwrap();
            let mut records: Vec<_> = layout.layers.iter().map(|layer| vec![0u64; layer.rows_per_slot()]).collect();
            for start in (0..length).step_by(256) {
                let rows = (0..(length - start).min(256)).map(|tap_row| ContextRow {
                    tap_row, slot: 0, position: start + tap_row }).collect::<Vec<_>>();
                let plan = MlaContextUpdate::checked(&contiguous, 3, &rows).unwrap();
                for (layer, physical) in plan.slots.iter().enumerate() {
                    for (&position, &row) in plan.positions.iter().zip(physical) {
                        records[layer][row as usize] = position as u64 + 1;
                    }
                }
                contiguous = plan.next;
                for (layer, owner) in records.iter_mut().enumerate() {
                    for slack in contiguous.window_slack(layer, 0).unwrap() { owner[slack].fill(0); }
                }
                assert_eq!(contiguous.frontier(0).unwrap(), (0, start + rows.len()));
            }
            let tail_start = length - TAP_ROWS;
            let tail = (0..TAP_ROWS).map(|tap_row| ContextRow {
                tap_row, slot: 0, position: tail_start + tap_row }).collect::<Vec<_>>();
            let mut cold = MlaDraftCacheState::new(layout.clone()).unwrap();
            cold.reset(0, 0).unwrap();
            let plan = MlaContextUpdate::checked(&cold, 3, &tail).unwrap();
            let mut tail_records: Vec<_> = layout.layers.iter().map(|layer| vec![u64::MAX; layer.rows_per_slot()]).collect();
            for (layer, owner) in tail_records.iter_mut().enumerate() {
                for (&position, &row) in plan.positions.iter().zip(&plan.slots[layer]) {
                    owner[row as usize] = position as u64 + 1;
                }
                for slack in plan.next.window_slack(layer, 0).unwrap() { owner[slack].fill(0); }
            }
            assert_eq!(records, tail_records, "entire owners, including private/padding rows");
            assert_eq!(contiguous, plan.next);
            assert_eq!(plan.positions, (tail_start..length).map(|p| p as i64).collect::<Vec<_>>());
            assert_eq!(cold.frontier(0).unwrap(), (0, 0), "preflight is transactional");
            cold = plan.next;
            let request = [MlaDraftCacheRequest { slot: 0, position: length, valid_from: 0 }];
            for (index, layer) in layout.layers.iter().enumerate() {
                let bound = layer.bind(0, 0).unwrap();
                for position in tail_start..length {
                    assert_eq!(records[index][bound.row(position).unwrap()], position as u64 + 1);
                }
                assert_eq!(contiguous.block_batches(index, &request).unwrap(), cold.block_batches(index, &request).unwrap());
                assert_eq!(contiguous.block_batches(index, &request).unwrap()[0].positions,
                    (length..length + cfg.block).map(|p| p as i64).collect::<Vec<_>>());
            }
            // GQA's absolute modulo ring already accepts the shared caller's tail-only update.
            let mut full_gqa = vec![0u64; RING];
            let mut tail_gqa = full_gqa.clone();
            for position in 0..length { full_gqa[position % RING] = position as u64 + 1; }
            for position in tail_start..length { tail_gqa[position % RING] = position as u64 + 1; }
            assert_eq!(full_gqa, tail_gqa);
            println!("prefill {length}: full/tail entire canonical owners, frontier (0,{length}) and proposal metadata identical; GQA full/tail equal");
        }
    }

    #[test]
    fn mla_tail_gap_preserves_pooled_frontier_and_rejects_live_missing_rows() {
        use cuteafd_loader_plan::draft_representation::{GlmDraftCapacity, GlmDraftRepresentation};
        for windows in [vec![Some(RING); 3], vec![Some(RING), Some(RING + 1)], vec![Some(RING), None]] {
            let mut cfg = mla_config();
            cfg.windows = windows.clone();
            if windows.iter().any(|&window| window != Some(RING)) {
                let mut rings = cuteafd_loader_plan::formats::dflash::MlaDraftCacheState::new(
                    cfg.cache_layout(2, 262144, cuteafd_core::MlaKvLayout::Fp8).unwrap()).unwrap();
                rings.reset(0, 0).unwrap();
                assert!(rings.context_rows(0, 0, 8332 - RING, RING).is_err());
                assert_eq!(rings.frontier(0).unwrap(), (0, 0));
                continue;
            }
            cfg.kind = cuteafd_core::coordinator_programs::MlaDraftKind::Ml4Dspark;
            cfg.mla = cuteafd_loader_io::formats::mla::MlaGeometry { hidden: 6144, heads: 64,
                q_rank: 0, kv_rank: 512, nope: 64, rope: 64, value: 128 };
            cfg.block = 3;
            cfg.intermediate = 24576;
            cfg.group = 0;
            cfg.selector_rank = 512;
            cfg.selector_top_k = 0;
            cfg.markov_rank = 512;
            cfg.vocab = 204800;
            cfg.taps = vec![1,18,36,54,71];
            let layout = cfg.runtime_layout(GlmDraftRepresentation::Bf16Only,
                GlmDraftCapacity::new(2, 2, cfg.block).unwrap(), 262144, 16384, 188, 2,
                cuteafd_core::MlaKvLayout::Fp8).unwrap();
            let mut state = MlaPagedState::new(&layout).unwrap();
            state.reset(0, 0).unwrap();
            state.reset(1, 513).unwrap();
            let tail = (0..TAP_ROWS).map(|tap_row| ContextRow {
                tap_row, slot: 0, position: 8332 - TAP_ROWS + tap_row }).collect::<Vec<_>>();
            let valid = windows.iter().all(|&window| window == Some(RING));
            let planned = MlaContextUpdate::checked_paged(&mut state, &layout, &tail);
            if valid {
                let (plan, reservations) = planned.unwrap();
                assert!(reservations.is_empty());
                assert_eq!(state.pool.free(), state.pool.capacity());
                state.rings = plan.next;
                assert_eq!(state.rings.frontier(0).unwrap(), (0, 8332));
                assert_eq!(state.pool.frontier(state.bindings[0].unwrap()).unwrap(), (0, 0));
                assert_eq!(state.rings.frontier(1).unwrap(), (513, 513));
                assert!(state.rings.context_rows(0, 0, 8333, RING - 1).is_err());
                assert!(state.rings.context_rows(0, 0, 8331, RING).is_err());
            } else {
                assert!(planned.is_err(), "a missing live row or full-context layer must fail");
                assert_eq!(state.rings.frontier(0).unwrap(), (0, 0));
                assert_eq!(state.pool.frontier(state.bindings[0].unwrap()).unwrap(), (0, 0));
                assert_eq!(state.pool.free(), state.pool.capacity());
            }
        }
    }

    /// A family whose marks are nothing but the drafter's rings, and whose copy can fail.
    struct Marked { spans: RingSpans, broken: std::cell::Cell<bool> }

    #[derive(Debug, Clone)]
    struct Placed { pages: Vec<u32>, slot: usize, len: usize }

    impl cuteafd_engine::prefix::PrefixFamily<RingSpan> for Marked {
        type Placement = Placed;
        fn layout(&self) -> cuteafd_engine::prefix::FamilyLayout {
            use cuteafd_engine::prefix::{FamilyLayout, MarkStore, PageOwners};
            FamilyLayout { open_page: cuteafd_core::prefix::OpenPageRows::NoBmsPages, page_rows: 64, pages: 16, page_bytes: 64,
                mark_bytes: 64, draft_bytes: 0, draft_page_bytes: 0, rule: cuteafd_core::prefix::ReuseRule::EXACT,
                mark_store: MarkStore::Arena, page_owners: PageOwners::Uniform }
        }
        fn pages<'p>(&self, placement: &'p Placed) -> &'p [u32] { &placement.pages }
        fn commit_point(&self, placement: &Placed) -> usize { placement.len }
        fn capture_meta(&self, placement: &Placed, len: usize) -> Result<RingSpan, cuteafd_engine::prefix::BoxError> {
            Ok(self.spans.until(placement.slot, len))
        }
        fn capture(&self, _: cuteafd_engine::prefix::MarkSlot, _: &Placed, _: usize) -> Result<(), cuteafd_engine::prefix::BoxError> { Ok(()) }
        fn restore_with(&self, _: Option<&cuteafd_engine::prefix::Mark>, saved: Option<&RingSpan>, placement: &mut Placed,
            plan: &cuteafd_engine::prefix::RestorePlan, _: &cuteafd_engine::prefix::RestoreContext<'_>)
            -> Result<(), cuteafd_engine::prefix::BoxError> {
            self.spans.restore(placement.slot, saved.copied().flatten(), || {
                if self.broken.get() { Err("the copy failed") } else { Ok(()) }
            })?;
            placement.len = plan.resume();
            Ok(())
        }
        fn restore(&self, _: Option<cuteafd_engine::prefix::MarkSlot>, _: &mut Placed, _: usize)
            -> Result<(), cuteafd_engine::prefix::BoxError> { unreachable!("the snapshot has metadata") }
        fn copy_rows(&self, _: cuteafd_engine::prefix::TailCopy) -> Result<(), cuteafd_engine::prefix::BoxError> { Ok(()) }
        fn drain(&self) -> Result<(), cuteafd_engine::prefix::BoxError> { Ok(()) }
        fn page_segments(&self, _: u32) -> Vec<cuteafd_hostcache::copy::DeviceRange> { Vec::new() }
        fn mark_segments(&self, _: cuteafd_engine::prefix::MarkSlot) -> Vec<cuteafd_hostcache::copy::DeviceRange> { Vec::new() }
    }

    #[test]
    fn a_failed_copy_leaves_an_empty_ring_and_a_cold_request() {
        use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, PrefixFamily, SnapshotKind};
        let family = Marked { spans: RingSpans::new(1, RING), broken: Default::default() };
        let config = PrefixConfig { entries: 4, mark_slots: 2, keep_logits: false, min_tokens: 1 };
        let mut cache: PrefixCache<cuteafd_hostcache::copy::StubCopyEngine, RingSpan> =
            PrefixCache::new(family.layout(), config, None).unwrap();
        let feed = |rows: std::ops::Range<usize>| family.spans.written(family.spans.writing(rows.map(|row| (0, row))));
        let prompt: Vec<u32> = (0..200).collect();
        let placed = |pages| Placed { pages, slot: 0, len: 0 };
        let mut first = cache.admit(&family, &prompt[..128], 192, false, placed).unwrap().placement;
        feed(0..128);
        first.len = 128;
        cache.capture(&family, SnapshotKind::Prompt, &prompt[..128], &first, After::default()).unwrap();
        cache.release(&family, &first.pages).unwrap();
        for broken in [true, false] {
            // Another request had the slot in between.
            feed(0..150);
            let free = cache.pool().free();
            family.broken.set(broken);
            let admitted = cache.admit(&family, &prompt, 256, false, placed).unwrap();
            let expected = if broken { (0, 0, 1, None) } else { (128, 128, 1, Some((0, 128))) };
            assert_eq!((admitted.resume, admitted.placement.len, cache.stats().restore_failures, family.spans.until(0, 128)), expected);
            assert!((1..=150).all(|len| !broken || family.spans.until(0, len).is_none()));
            cache.release(&family, &admitted.placement.pages).unwrap();
            assert_eq!(cache.pool().free(), free, "the failed placement holds nothing");
        }
    }

    #[test]
    fn a_restore_check_fails_on_empty_rings() {
        let (full, bytes) = (Some((0, 700)), [0u8, 3, 0, 7]);
        let check = |wrote, restored| check_restored_rings(700, RING, wrote, restored);
        check((full, &bytes), (full, &bytes)).unwrap();
        check_restored_rings(3000, RING, (Some((952, 3000)), &bytes), (Some((952, 3000)), &bytes)).unwrap();
        for (wrote, restored) in [((None, &bytes), (None, &bytes)), ((full, &bytes), (None, &bytes)), ((None, &bytes), (full, &bytes)),
            ((full, &[0; 4]), (full, &[0; 4])), ((full, &bytes), (full, &[0; 4])), ((Some((690, 700)), &bytes), (Some((690, 700)), &bytes))] {
            assert!(check((wrote.0, wrote.1.as_slice()), (restored.0, restored.1.as_slice())).is_err(), "{wrote:?} {restored:?}");
        }
    }

    #[test]
    fn a_context_span_is_an_unbroken_run_of_rows() {
        let spans = RingSpans::new(2, RING);
        let feed = |rows: std::ops::Range<usize>| spans.written(spans.writing(rows.map(|position| (1, position))));
        // Two chunks and a verify's rows follow each other; the ring keeps the last of them.
        feed(0..1000);
        feed(1000..1500);
        feed(1500..1503);
        assert_eq!(spans.until(1, 1503), Some((0, 1503)));
        feed(1503..2060);
        assert_eq!(spans.until(1, 2060), Some((2060 - RING, 2060)));
        // A mark a few rows back has what is left of its rows; one further on has none.
        assert_eq!((spans.until(1, 2050), spans.until(1, 2061), spans.until(1, 12)), (Some((12, 2050)), None, None));
        // A skipped chunk starts a new run, and so do rows that are written again.
        feed(9000..11048);
        assert_eq!(spans.until(1, 11048), Some((9000, 11048)));
        feed(11046..11049);
        assert_eq!(spans.until(1, 11049), Some((11046, 11049)));
        // A request that goes on cold from row 700, and one that goes on with what its snapshot had.
        for (saved, first) in [(None, 700), (Some((0, 700)), 0)] {
            spans.set(1, saved);
            feed(700..900);
            assert_eq!(spans.until(1, 900), Some((first, 900)));
        }
        // An update that failed.
        let _ = spans.writing([(1, 900)].into_iter());
        assert_eq!((spans.until(1, 900), spans.until(0, 900)), (None, None));
    }

    #[test]
    fn glm_gqa_cold_restore_excludes_old_ring_rows_until_canonical_producers_replace_them() {
        for frontier in [63usize, 64, 65, 2047, 2048, 2049, 4097] {
            let mut reused = vec![u64::MAX; 2 * RING];
            let mut cold = vec![0u64; 2 * RING];
            let slot = 1;
            for count in 0..=RING + 1 {
                let position = frontier + count;
                let length = position.saturating_sub(frontier).min(RING);
                for p in position - length..position {
                    assert_eq!(reused[slot * RING + p % RING], cold[slot * RING + p % RING]);
                }
                let at = slot * RING + position % RING;
                reused[at] = position as u64 + 1;
                cold[at] = position as u64 + 1;
                assert!(reused[..RING].iter().all(|&row| row == u64::MAX));
            }
        }
    }

    /// Rotary positions change what the producer reads as positions and nothing else: the ring rows and the next
    /// frontier of an update are those of the rows' places in the sequence. Without them the staged positions are
    /// the plan's own.
    #[test]
    fn rotary_positions_never_move_a_ring_row() {
        let mut state = mla_cache_state();
        state.reset(0, 0).unwrap();
        state.reset(1, 0).unwrap();
        // Tap rows 3 and 5 of slot 0, row 4 of slot 1: an update with a hole per slot.
        let rows = [ContextRow { tap_row: 3, slot: 0, position: 0 }, ContextRow { tap_row: 5, slot: 0, position: 1 },
            ContextRow { tap_row: 4, slot: 1, position: 0 }];
        let plan = MlaContextUpdate::checked(&state, 2, &rows).unwrap();
        assert_eq!(rotary_positions(&plan.positions, plan.first, &rows, None).unwrap(), plan.positions);
        let rotary = [[40; 3], [41; 3], [7; 3]];
        assert_eq!(rotary_positions(&plan.positions, plan.first, &rows, Some(&rotary)).unwrap(), [40, 7, 41]);
        let again = MlaContextUpdate::checked(&state, 2, &rows).unwrap();
        assert_eq!((&again.slots, again.next.frontier(0).unwrap(), again.next.frontier(1).unwrap()),
            (&plan.slots, (0, 2), (0, 1)));
        // One axis only, and one position for each row.
        assert!(rotary_positions(&plan.positions, plan.first, &rows, Some(&[[40, 40, 41], [41; 3], [7; 3]])).is_err());
        assert!(rotary_positions(&plan.positions, plan.first, &rows, Some(&rotary[..2])).is_err());
    }

    /// Rotary positions and a drafter split over two cards exclude each other; either alone is fine.
    #[test]
    fn a_split_drafter_refuses_rotary_positions() {
        for (split, rotary) in [(false, false), (false, true), (true, false)] { refuse_rotary_when_split(split, rotary).unwrap(); }
        assert!(refuse_rotary_when_split(true, true).unwrap_err().to_string().contains("split over two cards"));
    }

    /// A shift moves the block rows of its own sequence, also in a later chunk, and is refused if it leaves the
    /// positions or is missing.
    #[test]
    fn a_rotary_shift_moves_only_its_sequences_block() {
        let block: Vec<i64> = vec![100, 101, 102, 200, 201, 202];
        let mut positions = block.clone();
        shift_block_positions(&mut positions, 0, 3, None).unwrap();
        assert_eq!(positions, block);
        shift_block_positions(&mut positions, 0, 3, Some(&[0, -17])).unwrap();
        assert_eq!(positions, [100, 101, 102, 183, 184, 185]);
        let mut later = block.clone();
        shift_block_positions(&mut later, 2, 3, Some(&[9, 9, 1, 2])).unwrap();
        assert_eq!(later, [101, 102, 103, 202, 203, 204]);
        assert!(shift_block_positions(&mut block.clone(), 0, 3, Some(&[0, -201])).is_err());
        assert!(shift_block_positions(&mut block.clone(), 1, 3, Some(&[0, 0])).is_err());
    }

    #[test]
    fn glm_dflash_cache_hit_cold_origin_is_request_local_and_exact() {
        for frontier in [1usize, 63, 64, 65, 255, 256, 257, 511, 512, 513, 1492] {
            let mut restored = mla_cache_state();
            let mut fresh = mla_cache_state();
            restored.reset(0, 0).unwrap();
            let old: Vec<_> = (0..4).map(|i| ContextRow { tap_row: i, slot: 0, position: i }).collect();
            restored = MlaContextUpdate::checked(&restored, 2, &old).unwrap().next;
            restored.reset(0, frontier).unwrap();
            fresh.reset(0, frontier).unwrap();
            // Interleaved no-spec work has its own slot and never alters the
            // drafting request's cold origin or its context address mapping.
            restored.reset(1, 0).unwrap();
            let probe: Vec<_> = (0..3).map(|i| ContextRow { tap_row: i, slot: 1, position: i }).collect();
            restored = MlaContextUpdate::checked(&restored, 2, &probe).unwrap().next;
            for offset in 0..3 {
                let rows = [ContextRow { tap_row: 2, slot: 0, position: frontier + offset }];
                let hit = MlaContextUpdate::checked(&restored, 2, &rows).unwrap();
                let cold = MlaContextUpdate::checked(&fresh, 2, &rows).unwrap();
                assert_eq!(hit.positions, cold.positions);
                assert_eq!(hit.slots, cold.slots);
                assert_eq!(hit.next.frontier(0).unwrap(), cold.next.frontier(0).unwrap());
                assert_eq!(hit.next.frontier(1).unwrap(), (0, 3));
                restored = hit.next;
                fresh = cold.next;
            }
        }
    }

    #[test]
    fn mla_context_preflight_preserves_holes_origins_and_all_slot_frontiers() {
        let mut state = mla_cache_state();
        state.reset(0, 4093).unwrap();
        state.reset(1, 17000).unwrap();
        let rows = (0..65).flat_map(|i| [
            ContextRow { tap_row: 3 * i, slot: 0, position: 4093 + i },
            ContextRow { tap_row: 3 * i + 2, slot: 1, position: 17000 + i },
        ]).collect::<Vec<_>>();
        let plan = MlaContextUpdate::checked(&state, 2, &rows).unwrap();
        assert_eq!(plan.first, 0);
        assert_eq!(plan.positions.len(), 195);
        assert_eq!(state.frontier(0).unwrap(), (4093, 4093));
        assert_eq!(state.frontier(1).unwrap(), (17000, 17000));
        assert_eq!(plan.next.frontier(0).unwrap(), (4093, 4158));
        assert_eq!(plan.next.frontier(1).unwrap(), (17000, 17065));
        for (layer, physical) in plan.slots.iter().enumerate() {
            let left = state.context_rows(layer, 0, 4093, 65).unwrap();
            let right = state.context_rows(layer, 1, 17000, 65).unwrap();
            for i in 0..65 {
                assert_eq!(physical[3 * i], left[i]);
                assert_eq!(physical[3 * i + 1], -1);
                assert_eq!(physical[3 * i + 2], right[i]);
            }
        }
        assert_eq!(plan.positions.chunks(64).map(|c| c.len()).collect::<Vec<_>>(), [64, 64, 64, 3]);
        let mut bad = rows.clone();
        bad.last_mut().unwrap().position += 1;
        assert!(MlaContextUpdate::checked(&state, 2, &bad).is_err());
        bad = rows.clone();
        bad.last_mut().unwrap().tap_row = 0;
        assert!(MlaContextUpdate::checked(&state, 2, &bad).is_err());
        bad = rows.clone();
        bad.last_mut().unwrap().slot = 2;
        assert!(MlaContextUpdate::checked(&state, 2, &bad).is_err());
        bad = rows.clone();
        bad.last_mut().unwrap().tap_row = TAP_ROWS;
        assert!(MlaContextUpdate::checked(&state, 2, &bad).is_err());
        assert_eq!(state.frontier(0).unwrap(), (4093, 4093));
        assert_eq!(state.frontier(1).unwrap(), (17000, 17000));
    }

    #[test]
    fn mla_draft_views_are_checked_nonowning_and_preserve_device() {
        let buffer = CuteafdDeviceBuffer { ptr: 0x1000usize as *mut c_void, bytes: 512, device_id: 1,
            ..Default::default() };
        let view = draft_view(buffer, 128, 256).unwrap();
        assert_eq!(view.ptr as usize, 0x1080);
        assert_eq!((view.bytes, view.device_id), (256, 1));
        let recipe = cuteafd_loader_plan::formats::dflash::MlaDraftView {
            id: "test".into(), backing: "owner".into(), offset: 128, bytes: 256 };
        let bound = bind_draft_view(buffer, &recipe).unwrap();
        assert_eq!((bound.ptr, bound.bytes, bound.device_id), (view.ptr, view.bytes, view.device_id));
        assert!(draft_view(buffer, 256, 257).is_err());
        assert!(draft_view(buffer, usize::MAX, 2).is_err());
    }

    #[test]
    fn device_input_bridge_keeps_anchor_then_mask_row_order() {
        let seqs = [DraftSeq { slot: 1, anchor: 42, position: 7, valid_from: 0 },
            DraftSeq { slot: 0, anchor: 9, position: 13, valid_from: 0 }];
        assert_eq!(draft_input_ids(&seqs, 17, 3), [42, 17, 17, 9, 17, 17]);
        assert_eq!(draft_input_ids(&seqs, 17, 1), [42, 9]);
        assert!(draft_input_ids(&[], 17, 8).is_empty());
    }

    fn small_config_json(nvfp4: bool) -> serde_json::Value {
        let mut raw = serde_json::json!({
            "hidden_size": 128,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "sliding_window": RING,
            "vocab_size": 16,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 0,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [0]
            }
        });
        if nvfp4 {
            raw["quantization_config"] = serde_json::json!({
                "quant_method": "modelopt",
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16
            });
        }
        raw
    }

    fn write_bf16_fixture(snapshot: &Path, raw: &serde_json::Value,
        mutate: impl FnOnce(&mut Vec<(String, &'static str, Vec<usize>)>)) -> Result<u64> {
        use cuteafd_loader_placement::plan::testing::{t, write_safetensors};
        std::fs::write(snapshot.join("config.json"), serde_json::to_vec(raw)?)?;
        let cfg = DflashConfig::from_value(raw)?;
        let mut specs: Vec<(String, &'static str, Vec<usize>)> = cfg
            .tensor_shapes()
            .into_iter()
            .map(|(name, shape)| (name, "BF16", shape))
            .collect();
        mutate(&mut specs);
        let st = snapshot.join("model.safetensors");
        let entries: Vec<_> = specs.iter().map(|(n, dt, s)| t(n, dt, s)).collect();
        write_safetensors(&st, &entries);
        Ok(std::fs::metadata(&st)?.len())
    }

    fn write_nvfp4_fixture(snapshot: &Path, raw: &serde_json::Value,
        mutate: impl FnOnce(&mut Vec<(String, &'static str, Vec<usize>)>)) -> Result<u64> {
        use cuteafd_loader_plan::{
            draft_physical::gqa_weight_recipe_with_kind,
            draft_representation::{gqa_matrix_storage, GqaMatrixStorage},
        };
        use cuteafd_loader_placement::plan::testing::{t, write_safetensors};
        std::fs::write(snapshot.join("config.json"), serde_json::to_vec(raw)?)?;
        let cfg = DflashConfig::from_value(raw)?;
        let specs = std::cell::RefCell::new(Vec::<(String, &'static str, Vec<usize>)>::new());
        gqa_weight_recipe_with_kind(
            &cfg, 0, 1,
            |name, shape| { specs.borrow_mut().push((name.to_owned(), "BF16", shape.to_vec())); Ok(()) },
            |parts, cols, _axis, kind| {
                match gqa_matrix_storage(GlmDraftRepresentation::Nvfp4W4a16, kind) {
                    GqaMatrixStorage::Bf16 => {
                        for &(name, rows) in parts {
                            specs.borrow_mut().push((name.to_owned(), "BF16", vec![rows, cols]));
                        }
                    }
                    GqaMatrixStorage::Nvfp4W4a16 => {
                        for &(name, rows) in parts {
                            let stem = name.strip_suffix(".weight").unwrap();
                            specs.borrow_mut().push((name.to_owned(), "U8", vec![rows, cols / 2]));
                            specs.borrow_mut().push((format!("{stem}.weight_scale"), "F8_E4M3", vec![rows, cols / 16]));
                            specs.borrow_mut().push((format!("{stem}.weight_scale_2"), "F32", vec![]));
                        }
                    }
                    GqaMatrixStorage::Fp8 => unreachable!(),
                }
                Ok(())
            },
        )?;
        let mut specs = specs.into_inner();
        mutate(&mut specs);
        let st = snapshot.join("model.safetensors");
        let entries: Vec<_> = specs.iter().map(|(n, dt, s)| t(n, dt, s)).collect();
        write_safetensors(&st, &entries);
        Ok(std::fs::metadata(&st)?.len())
    }

    #[test]
    fn all_checkpoint_headers_are_validated_without_device_allocation() -> Result<()> {
        // Regression (#4091 Finding #3): exercise production `check_checkpoint` directly on
        // on-disk fixtures across BF16, FP8, and NVFP4 instead of a duplicate test-only copy.
        let dir = tempfile::tempdir()?;
        let bf16_raw = small_config_json(false);
        write_bf16_fixture(dir.path(), &bf16_raw, |_| {})?;
        for fp8 in [None, Some(false), Some(true)] {
            check_checkpoint(dir.path(), fp8, Some(4), 2)?;
        }
        let name = "layers.1.self_attn.o_proj.weight";
        write_bf16_fixture(dir.path(), &bf16_raw, |specs| {
            specs.iter_mut().find(|(n, _, _)| n == name).unwrap().1 = "F8_E4M3";
        })?;
        for fp8 in [None, Some(false), Some(true)] {
            let error = check_checkpoint(dir.path(), fp8, Some(4), 2).unwrap_err().to_string();
            assert!(error.contains(name) && error.contains("BF16"), "fp8={fp8:?}: {error}");
        }

        let nvfp4_dir = tempfile::tempdir()?;
        let nvfp4_raw = small_config_json(true);
        write_nvfp4_fixture(nvfp4_dir.path(), &nvfp4_raw, |_| {})?;
        check_checkpoint(nvfp4_dir.path(), None, Some(4), 2)?;
        write_nvfp4_fixture(nvfp4_dir.path(), &nvfp4_raw, |specs| {
            specs.iter_mut().find(|(n, _, _)| n == name).unwrap().1 = "BF16";
        })?;
        let error = check_checkpoint(nvfp4_dir.path(), None, Some(4), 2).unwrap_err().to_string();
        assert!(error.contains(name) && error.contains("U8"), "{error}");
        Ok(())
    }

    #[test]
    fn later_checkpoint_shape_missing_and_truncated_inputs_are_named() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let bf16_raw = small_config_json(false);
        let name = "layers.1.mlp.down_proj.weight";
        write_bf16_fixture(dir.path(), &bf16_raw, |specs| {
            specs.iter_mut().find(|(n, _, _)| n == name).unwrap().2 = vec![64, 256];
        })?;
        for fp8 in [None, Some(false), Some(true)] {
            let error = check_checkpoint(dir.path(), fp8, Some(4), 2).unwrap_err().to_string();
            assert!(error.contains(name) && error.contains("shape"), "fp8={fp8:?}: {error}");
        }
        write_bf16_fixture(dir.path(), &bf16_raw, |specs| {
            specs.retain(|(n, _, _)| n != name);
        })?;
        for fp8 in [None, Some(false), Some(true)] {
            let error = check_checkpoint(dir.path(), fp8, Some(4), 2).unwrap_err().to_string();
            assert!(error.contains(name), "fp8={fp8:?}: {error}");
        }
        let file_bytes = write_bf16_fixture(dir.path(), &bf16_raw, |_| {})?;
        std::fs::OpenOptions::new().write(true).open(dir.path().join("model.safetensors"))?
            .set_len(file_bytes - 1)?;
        for fp8 in [None, Some(false), Some(true)] {
            let error = check_checkpoint(dir.path(), fp8, Some(4), 2).unwrap_err().to_string();
            assert!(
                error.contains(name) && (error.contains("beyond") || error.contains("past")),
                "fp8={fp8:?}: {error}"
            );
        }

        // Same malformed-header coverage on production NVFP4 admission.
        let nvfp4_dir = tempfile::tempdir()?;
        let nvfp4_raw = small_config_json(true);
        write_nvfp4_fixture(nvfp4_dir.path(), &nvfp4_raw, |specs| {
            specs.iter_mut().find(|(n, _, _)| n == name).unwrap().2 = vec![64, 128];
        })?;
        let error = check_checkpoint(nvfp4_dir.path(), None, Some(4), 2).unwrap_err().to_string();
        assert!(error.contains(name) && error.contains("shape"), "{error}");
        write_nvfp4_fixture(nvfp4_dir.path(), &nvfp4_raw, |specs| {
            specs.retain(|(n, _, _)| n != "layers.1.mlp.down_proj.weight_scale_2");
        })?;
        assert!(
            check_checkpoint(nvfp4_dir.path(), None, Some(4), 2)
                .unwrap_err()
                .to_string()
                .contains("layers.1.mlp.down_proj.weight_scale_2")
        );
        let nvfp4_bytes = write_nvfp4_fixture(nvfp4_dir.path(), &nvfp4_raw, |_| {})?;
        std::fs::OpenOptions::new().write(true).open(nvfp4_dir.path().join("model.safetensors"))?
            .set_len(nvfp4_bytes - 1)?;
        let nvfp4_trunc = check_checkpoint(nvfp4_dir.path(), None, Some(4), 2).unwrap_err().to_string();
        assert!(nvfp4_trunc.contains("beyond") || nvfp4_trunc.contains("past"), "{nvfp4_trunc}");
        Ok(())
    }

    #[test]
    fn shared_target_head_preserves_source_bf16_and_rejects_dual_or_compact_input() {
        let mut head = SafetensorsTensorMetadata { name: "lm_head.weight".into(), dtype: DType::Bf16,
            shape: vec![16, 128], byte_offset: 0, byte_length: 4096 };
        check_target_bf16_head(&head, 128, 16, false).unwrap();
        let error = check_target_bf16_head(&head, 128, 16, true).unwrap_err().to_string();
        assert!(error.contains("lm_head.weight") && error.contains("--fp8-head") && error.contains("unsupported"));
        head.dtype = DType::F8E4M3;
        head.byte_length = 2048;
        let error = check_target_bf16_head(&head, 128, 16, false).unwrap_err().to_string();
        assert!(error.contains("source-native compact") && error.contains("lm_head.weight"));
        head.dtype = DType::Bf16;
        head.byte_length = 4096;
        head.shape = vec![128, 16];
        assert!(check_target_bf16_head(&head, 128, 16, false).is_err());
    }
}

#[cfg(test)]
mod replay_mode_tests {
    use super::*;

    struct Probe {
        immutable: Option<GlmDraftRepresentation>,
        setters: RefCell<Vec<bool>>,
    }

    impl ReplayDrafter for Probe {
        fn block(&self) -> usize { 8 }
        fn sequences(&self) -> usize { 16 }
        fn has_fp8(&self) -> bool { self.immutable.is_none() }
        fn set_fp8(&self, on: bool) { self.setters.borrow_mut().push(on); }
        fn resident_modes(&self) -> Vec<ReplayMode> {
            match self.immutable {
                Some(mode) => vec![ReplayMode { name: mode.name(), legacy_fp8: None }],
                None => vec![ReplayMode { name: "BF16", legacy_fp8: Some(false) },
                    ReplayMode { name: "FP8", legacy_fp8: Some(true) }],
            }
        }
        fn context(&self, _: &[u8], _: usize) -> Result<()> { unreachable!() }
        fn draft_tokens(&self, _: &[(usize, u32, usize)], _: &[u8], _: *const c_void)
            -> Result<Vec<Vec<u32>>> { unreachable!() }
        fn tap_rows(&self) -> usize { TAP_ROWS }
        fn last_hidden(&self, _: usize) -> Result<Vec<u8>> { unreachable!() }
    }

    struct LegacyProbe(RefCell<Vec<bool>>);
    impl ReplayDrafter for LegacyProbe {
        fn block(&self) -> usize { 8 }
        fn sequences(&self) -> usize { 16 }
        fn has_fp8(&self) -> bool { true }
        fn set_fp8(&self, on: bool) { self.0.borrow_mut().push(on); }
        // resident_modes deliberately uses the unchanged default trait seam.
        fn context(&self, _: &[u8], _: usize) -> Result<()> { unreachable!() }
        fn draft_tokens(&self, _: &[(usize, u32, usize)], _: &[u8], _: *const c_void)
            -> Result<Vec<Vec<u32>>> { unreachable!() }
        fn tap_rows(&self) -> usize { TAP_ROWS }
        fn last_hidden(&self, _: usize) -> Result<Vec<u8>> { unreachable!() }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum ReplayEvent {
        Mode(bool),
        Taps(usize, usize),
        Context(usize, Vec<u8>),
        Embed(Vec<u32>),
        Draft(Vec<(usize, u32, usize, usize)>, Vec<u8>),
        Hidden(usize),
    }

    struct ReplayProbe {
        legacy: bool,
        forbid_raw_head: bool,
        events: RefCell<Vec<ReplayEvent>>,
    }

    impl ReplayProbe {
        fn record_draft(&self, seqs: &[DraftSeq], rows: &[u8]) -> Result<Vec<Vec<u32>>> {
            self.events.borrow_mut().push(ReplayEvent::Draft(seqs.iter()
                .map(|s| (s.slot, s.anchor, s.position, s.valid_from)).collect(), rows.to_vec()));
            Ok(vec![vec![0; 3]; seqs.len()])
        }
    }

    impl ReplayDrafter for ReplayProbe {
        fn block(&self) -> usize { 4 }
        fn sequences(&self) -> usize { 4 }
        fn has_fp8(&self) -> bool { self.legacy }
        fn set_fp8(&self, on: bool) { self.events.borrow_mut().push(ReplayEvent::Mode(on)); }
        fn resident_modes(&self) -> Vec<ReplayMode> {
            if self.legacy {
                vec![ReplayMode { name: "BF16", legacy_fp8: Some(false) },
                    ReplayMode { name: "FP8", legacy_fp8: Some(true) }]
            } else {
                vec![ReplayMode { name: "FP8", legacy_fp8: None }]
            }
        }
        fn context(&self, taps: &[u8], first: usize) -> Result<()> {
            self.events.borrow_mut().push(ReplayEvent::Context(first, taps.to_vec()));
            Ok(())
        }
        fn draft_tokens(&self, seqs: &[(usize, u32, usize)], rows: &[u8], head: *const c_void)
            -> Result<Vec<Vec<u32>>> {
            assert!(!self.forbid_raw_head, "callback replay must not invoke the raw-head path");
            assert!(head.is_null());
            self.record_draft(&seqs.iter().map(|&(slot, anchor, position)|
                DraftSeq { slot, anchor, position, valid_from: 0 }).collect::<Vec<_>>(), rows)
        }
        fn tap_rows(&self) -> usize { 2 }
        fn last_hidden(&self, sequences: usize) -> Result<Vec<u8>> {
            self.events.borrow_mut().push(ReplayEvent::Hidden(sequences));
            Ok(vec![0, 0])
        }
    }

    fn expected_replay_events(legacy: bool) -> Vec<ReplayEvent> {
        let mut events = Vec::new();
        for mode in if legacy { vec![Some(false), Some(true)] } else { vec![None] } {
            if let Some(on) = mode { events.push(ReplayEvent::Mode(on)); }
            let mut done = 0;
            for position in 3..8 {
                while done < position {
                    let n = (position - done).min(2);
                    events.push(ReplayEvent::Taps(done, n));
                    events.push(ReplayEvent::Context(done, (done..done + n).map(|r| r as u8).collect()));
                    done += n;
                }
                events.push(ReplayEvent::Embed(vec![position as u32]));
                events.push(ReplayEvent::Draft(vec![(0, position as u32, position, 0)], vec![position as u8]));
                events.push(ReplayEvent::Hidden(1));
            }
            for count in [1, 2, 4] {
                events.push(ReplayEvent::Embed(vec![7; count]));
                for _ in 0..9 {
                    events.push(ReplayEvent::Draft((0..count).map(|slot| (slot, 7, 7, 0)).collect(), vec![7; count]));
                }
            }
        }
        if legacy { events.push(ReplayEvent::Mode(true)); }
        events
    }

    #[test]
    fn callback_replay_preserves_single_wide_context_order_and_valid_from() {
        let tokens: Vec<u32> = (0..12).collect();
        for legacy in [false, true] {
            for callback in [false, true] {
                let p = ReplayProbe { legacy, forbid_raw_head: callback, events: RefCell::new(Vec::new()) };
                let taps = |first: usize, n: usize| {
                    p.events.borrow_mut().push(ReplayEvent::Taps(first, n));
                    Ok((first..first + n).map(|r| r as u8).collect())
                };
                let embed = |ids: &[u32]| {
                    p.events.borrow_mut().push(ReplayEvent::Embed(ids.to_vec()));
                    Ok(ids.iter().map(|&id| id as u8).collect())
                };
                if callback {
                    replay_with(&p, &tokens, &[0; 12], &taps, &embed,
                        &|seqs, rows| p.record_draft(seqs, rows), 3).unwrap();
                } else {
                    replay(&p, &tokens, &[0; 12], &taps, &embed, std::ptr::null(), 3).unwrap();
                }
                assert_eq!(*p.events.borrow(), expected_replay_events(legacy));
            }
        }
    }

    #[test]
    fn callback_replay_stops_at_draft_error_without_hidden_or_wide_reads() {
        let p = ReplayProbe { legacy: false, forbid_raw_head: true, events: RefCell::new(Vec::new()) };
        let error = replay_with(&p, &[0; 12], &[0; 12], &|_, n| Ok(vec![0; n]), &|_| Ok(vec![0]),
            &|seqs, rows| {
                p.record_draft(seqs, rows)?;
                anyhow::bail!("injected remote draft failure")
            }, 3).unwrap_err();
        assert_eq!(error.to_string(), "injected remote draft failure");
        assert_eq!(*p.events.borrow(), [ReplayEvent::Context(0, vec![0; 2]),
            ReplayEvent::Context(2, vec![0]), ReplayEvent::Draft(vec![(0, 0, 3, 0)], vec![0])]);
    }

    #[test]
    fn immutable_fp8_replay_reports_actual_mode_and_never_calls_a_setter() {
        let p = Probe { immutable: Some(GlmDraftRepresentation::Fp8Only), setters: RefCell::new(Vec::new()) };
        let modes = p.resident_modes();
        assert_eq!(modes, [ReplayMode { name: "FP8", legacy_fp8: None }]);
        for mode in modes { activate_replay_mode(&p, mode); }
        assert!(p.setters.borrow().is_empty());
    }

    #[test]
    fn legacy_replay_modes_keep_existing_arithmetic_selection() {
        let p = LegacyProbe(RefCell::new(Vec::new()));
        let modes = p.resident_modes();
        assert_eq!(modes.iter().map(|m| m.name).collect::<Vec<_>>(), ["BF16", "FP8"]);
        for mode in modes { activate_replay_mode(&p, mode); }
        assert_eq!(*p.0.borrow(), [false, true]);
    }

    #[test]
    fn nvfp4_dflash_drafter_loads_and_reconciles_with_zero_other_bytes() -> Result<()> {
        use crate::shared::memory::{
            device::{Device, Stream},
            weight_arena::DeviceWeightArena,
        };
        use cuteafd_loader_plan::{
            draft_physical::{
                gqa_checkpoint_arena_requests_with_config, gqa_weight_recipe_with_kind,
                GlmDflashPhysicalLayout,
            },
            draft_representation::{gqa_matrix_storage, GqaMatrixStorage},
        };
        use cuteafd_loader_placement::{
            plan::testing::{t, write_safetensors},
            placement::planner::{CoordinatorDevices, Location},
            serving_capacity::WeightArenaLayout,
        };
        use std::os::unix::fs::FileExt;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.extent_only(&library)?;
        fixture.quiet_events(&library, true)?;
        fixture.configure_memory(&library, 1, 16usize << 30)?;
        let device = Device { library: &library, id: 1 };
        let root = tempfile::tempdir_in(fixture.directory())?;
        let snapshot = root.path();

        let raw_cfg = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": 256,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "vocab_size": 32,
            "sliding_window": 2048,
            "is_causal": false,
            "dflash_config": {
                "block_size": 8,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 0,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [0, 1]
            },
            "quantization_config": {
                "quant_method": "modelopt",
                "quant_algo": "W4A16_NVFP4",
                "group_size": 16
            }
        });
        std::fs::write(snapshot.join("config.json"), serde_json::to_vec(&raw_cfg)?)?;
        let cfg = DflashConfig::from_value(&raw_cfg)?;

        let header_entries = std::cell::RefCell::new(Vec::new());
        gqa_weight_recipe_with_kind(
            &cfg, 0, 1,
            |name, shape| { header_entries.borrow_mut().push(t(name, "BF16", shape)); Ok(()) },
            |parts, cols, _axis, kind| {
                match gqa_matrix_storage(GlmDraftRepresentation::Nvfp4W4a16, kind) {
                    GqaMatrixStorage::Bf16 => {
                        for &(name, rows) in parts { header_entries.borrow_mut().push(t(name, "BF16", &[rows, cols])); }
                    }
                    GqaMatrixStorage::Nvfp4W4a16 => {
                        for &(name, rows) in parts {
                            let stem = name.strip_suffix(".weight").unwrap();
                            header_entries.borrow_mut().push(t(name, "U8", &[rows, cols / 2]));
                            header_entries.borrow_mut().push(t(format!("{stem}.weight_scale"), "F8_E4M3", &[rows, cols / 16]));
                            header_entries.borrow_mut().push(t(format!("{stem}.weight_scale_2"), "F32", &[]));
                        }
                    }
                    GqaMatrixStorage::Fp8 => unreachable!(),
                }
                Ok(())
            },
        )?;
        let st_path = snapshot.join("model.safetensors");
        write_safetensors(&st_path, &header_entries.into_inner());
        // Write valid finite weight_scale_2 values (identical across siblings).
        let file = std::fs::OpenOptions::new().write(true).open(&st_path)?;
        for meta in cuteafd_loader_io::read_safetensors_metadata(&st_path)? {
            if meta.name.ends_with(".weight_scale_2") {
                file.write_all_at(&0.00025f32.to_le_bytes(), meta.byte_offset)?;
            }
        }

        check_checkpoint(snapshot, None, Some(4), 2)?;
        assert!(check_checkpoint(snapshot, Some(true), Some(4), 2).is_err());
        assert!(check_checkpoint(snapshot, Some(false), Some(4), 2).is_err());

        // Real SM120 exported nvfp4_w4a16_linear manifest + BF16 conv/selector projections ONLY!
        let mut manifest: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/nvfp4_w4a16_linear_sm120.json"
        ))?;
        for (k, n) in cfg.bf16_projection_shapes(GlmDraftRepresentation::Nvfp4W4a16) {
            manifest["programs"].as_array_mut().unwrap().push(serde_json::json!({
                "name": format!("draft_bf16_k{k}_n{n}"),
                "pointers": [{"name": "x"}, {"name": "w"}, {"name": "out"}],
                "scalars": [{"name": "rows", "type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "capacity_rows": TAP_ROWS,
                "geometry": {
                    "width": k, "outputs": n, "output_dtype": "torch.bfloat16",
                    "reduction": "ordered_k16", "tiles_by_rows": [[16, 1, 4, 16, 64, 6]]
                }
            }));
        }
        let entries = manifest["programs"].as_array().unwrap();
        fixture.register_programs(&library, entries)?;
        let manifest_path = snapshot.join("programs.json");
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&manifest_path)?;

        // Verify TP1 and TP2 (rank 0 and rank 1) arena loading and exact receipt reconciliation (`other_bytes == 0`).
        for (ranks, rank) in [(1usize, 0usize), (2, 0), (2, 1)] {
            let reqs = gqa_checkpoint_arena_requests_with_config(
                snapshot, &cfg, GlmDraftRepresentation::Nvfp4W4a16, rank, ranks,
            )?;
            let planned = WeightArenaLayout::new("test/nvfp4", reqs.clone())?;
            let arena = DeviceWeightArena::new(device, planned.clone(), crate::shared::memory::TEST_ARENA)?;
            let stream = Stream::new(device)?;
            let mut allocate = |physical: i32, name: &str, bytes: usize| {
                assert_eq!(physical, 1);
                arena.view(name, bytes)
            };
            let drafter = device.run(|| {
                DflashDrafter::load_rank(
                    &library, &programs, TargetProjection::Native, snapshot, &cfg, None, stream.raw,
                    4, 2, vec![0u8; cfg.hidden * 2], false, GlmDraftRepresentation::Nvfp4W4a16,
                    fp8_linear::Fp8Scales::Best, fp8_linear::Fp8Rows::W8a16,
                    cuteafd_core::WindowedPlaneKvLayout::Fp8, rank, ranks, &mut allocate,
                )
            })?;
            assert!(drafter.has_nvfp4_live(), "nvfp4_w4a16_linear_bf16_live must bind");
            assert!(drafter.fp8_workspace.is_none(), "NVFP4 drafter has zero FP8 scratch");
            drop(arena);
            device.run(|| {
                *drafter.workspace.borrow_mut() = Some(drafter.workspace(2)?);
                drafter.prime_metadata()
            })?;

            // Reconcile EVERY receipt against GlmDflashPhysicalLayout + WeightArenaLayout (`other_bytes == 0`).
            let cap = GlmDraftCapacity::new(4, 2, cfg.block)?;
            let physical = GlmDflashPhysicalLayout::read_tp_with_config(
                snapshot, &cfg, GlmDraftRepresentation::Nvfp4W4a16, cap, library.sm_count()?, 0,
                cuteafd_core::WindowedPlaneKvLayout::Fp8, rank, ranks,
            )?;
            let receipts = device.run(|| {
                drafter.allocation_receipts(CoordinatorDevices::new(&[1])?, "draft")
            })?;
            let expected_weights: std::collections::BTreeMap<String, (Location, u64, cuteafd_core::memory_layout::Category)> = physical
                .weight_owners()
                .map(|a| (format!("draft.{}", a.id), (Location::coordinator(0), a.bytes, a.category)))
                .collect();
            let mut actual_weights = std::collections::BTreeMap::new();
            let mut backing = Vec::new();
            let mut actual_remaining = std::collections::BTreeMap::new();
            for r in &receipts {
                if let Some(view) = &r.allocation.view {
                    assert_eq!(
                        view.backing,
                        planned.id(),
                        "TP{ranks} rank {rank}: weight view {} points to unexpected backing {}",
                        r.allocation.id,
                        view.backing
                    );
                    assert!(
                        actual_weights
                            .insert(
                                r.allocation.id.clone(),
                                (r.allocation.location, r.allocation.bytes, r.allocation.category),
                            )
                            .is_none(),
                        "duplicate weight view receipt {}",
                        r.allocation.id
                    );
                } else if r.allocation.id == planned.id() {
                    backing.push(r);
                } else {
                    assert!(
                        actual_remaining
                            .insert(
                                r.allocation.id.clone(),
                                (r.allocation.location, r.allocation.bytes, r.allocation.category),
                            )
                            .is_none(),
                        "duplicate non-view receipt {}",
                        r.allocation.id
                    );
                }
            }
            assert_eq!(actual_weights, expected_weights, "TP{ranks} rank {rank} weight receipts");
            // Regression (#4091 Finding #4): assert EXACTLY ONE non-view backing receipt with
            // expected ID, device location, and arena size, and reconcile every remaining receipt
            // against the physical plan to prove zero unexplained/extra bytes.
            assert_eq!(backing.len(), 1, "TP{ranks} rank {rank} must have exactly one backing arena receipt");
            assert!(backing[0].allocation.view.is_none());
            assert_eq!(backing[0].allocation.id, planned.id());
            assert_eq!(backing[0].allocation.location, Location::coordinator(0));
            assert_eq!(backing[0].allocation.bytes, planned.bytes() as u64);
            let expected_remaining: std::collections::BTreeMap<String, (Location, u64, cuteafd_core::memory_layout::Category)> = physical
                .allocations("draft", Location::coordinator(0))
                .into_iter()
                .filter(|a| !expected_weights.contains_key(&a.id))
                // `load_rank` is called directly without `load_tp2`'s `GqaHeadSplit`, which owns `workspace.reduced`.
                .filter(|a| !(ranks == 2 && a.id == "draft.workspace.reduced"))
                .map(|a| (a.id, (a.location, a.bytes, a.category)))
                .collect();
            assert_eq!(
                actual_remaining, expected_remaining,
                "TP{ranks} rank {rank} non-weight receipts must match physical layout with zero extra bytes"
            );
            assert_eq!(
                actual_weights.len() + backing.len() + actual_remaining.len(),
                receipts.len(),
                "every receipt must be accounted for"
            );
            assert_eq!(
                expected_weights.values().map(|(_, b, _)| *b).sum::<u64>(),
                planned.payload_bytes() as u64,
                "TP{ranks} rank {rank} resident weights match WeightArenaLayout"
            );
            stream.drain()?;
            drop(drafter);
            fixture.finish_ordered_uploads(&library)?;
            assert_eq!(fixture.mapped_bytes(&library)?, 0);
        }

        // Regression (#4091 Finding #8): verify runtime fail-closed enforcement for non-unit
        // `dflash_config.output_multiplier` on the shared BF16 head path (and acceptance on the
        // target-owned `TargetProjection::Native` + `TargetHead::Launch` path), plus the exact
        // selector-score divergence prevented by rejecting unscaled BF16 head logits.
        {
            let mut scaled_raw = raw_cfg.clone();
            scaled_raw["dflash_config"]["output_multiplier"] = serde_json::json!(0.19611614);
            let scaled_cfg = DflashConfig::from_value(&scaled_raw)?;
            assert_eq!(scaled_cfg.head_logit_multiplier, Some(0.19611614));

            let mut unit_raw = raw_cfg.clone();
            unit_raw["dflash_config"]["output_multiplier"] = serde_json::json!(1.0);
            let unit_cfg = DflashConfig::from_value(&unit_raw)?;
            assert_eq!(unit_cfg.head_logit_multiplier, Some(1.0));

            let reqs = gqa_checkpoint_arena_requests_with_config(
                snapshot, &scaled_cfg, GlmDraftRepresentation::Nvfp4W4a16, 0, 1,
            )?;
            let planned = WeightArenaLayout::new("test/nvfp4-mult", reqs)?;
            let stream = Stream::new(device)?;

            // 1. `TargetProjection::Bf16` rejects non-unit `output_multiplier` at load time.
            let arena_reject = DeviceWeightArena::new(device, planned.clone(), crate::shared::memory::TEST_ARENA)?;
            let mut alloc_reject = |physical: i32, name: &str, bytes: usize| {
                assert_eq!(physical, 1);
                arena_reject.view(name, bytes)
            };
            let bf16_err = device.run(|| {
                DflashDrafter::load_rank(
                    &library, &programs, TargetProjection::Bf16, snapshot, &scaled_cfg, None, stream.raw,
                    4, 2, vec![0u8; scaled_cfg.hidden * 2], false, GlmDraftRepresentation::Nvfp4W4a16,
                    fp8_linear::Fp8Scales::Best, fp8_linear::Fp8Rows::W8a16,
                    cuteafd_core::WindowedPlaneKvLayout::Fp8, 0, 1, &mut alloc_reject,
                )
            });
            let err_msg = bf16_err.err().expect("non-unit output_multiplier must fail on TargetProjection::Bf16").to_string();
            assert!(err_msg.contains("output_multiplier") && err_msg.contains("TargetHead::Launch"), "{err_msg}");
            drop(arena_reject);

            // 2. Unit `output_multiplier = 1.0` IS accepted on `TargetProjection::Bf16`.
            let arena_unit = DeviceWeightArena::new(device, planned.clone(), crate::shared::memory::TEST_ARENA)?;
            let mut alloc_unit = |physical: i32, name: &str, bytes: usize| {
                assert_eq!(physical, 1);
                arena_unit.view(name, bytes)
            };
            let unit_drafter = device.run(|| {
                DflashDrafter::load_rank(
                    &library, &programs, TargetProjection::Bf16, snapshot, &unit_cfg, None, stream.raw,
                    4, 2, vec![0u8; unit_cfg.hidden * 2], false, GlmDraftRepresentation::Nvfp4W4a16,
                    fp8_linear::Fp8Scales::Best, fp8_linear::Fp8Rows::W8a16,
                    cuteafd_core::WindowedPlaneKvLayout::Fp8, 0, 1, &mut alloc_unit,
                )
            })?;
            drop(arena_unit);
            drop(unit_drafter);

            // 3. Non-unit `output_multiplier` loads on `TargetProjection::Native`, rejects
            // `TargetHead::Bf16Buffer` / `ReplayDrafter::draft_tokens` (BF16 head path), and
            // admits `TargetHead::Launch` so the target head applies its multiplier before top-k.
            let arena_native = DeviceWeightArena::new(device, planned, crate::shared::memory::TEST_ARENA)?;
            let mut alloc_native = |physical: i32, name: &str, bytes: usize| {
                assert_eq!(physical, 1);
                arena_native.view(name, bytes)
            };
            let native_drafter = device.run(|| {
                DflashDrafter::load_rank(
                    &library, &programs, TargetProjection::Native, snapshot, &scaled_cfg, None, stream.raw,
                    4, 2, vec![0u8; scaled_cfg.hidden * 2], false, GlmDraftRepresentation::Nvfp4W4a16,
                    fp8_linear::Fp8Scales::Best, fp8_linear::Fp8Rows::W8a16,
                    cuteafd_core::WindowedPlaneKvLayout::Fp8, 0, 1, &mut alloc_native,
                )
            })?;
            drop(arena_native);
            let dummy_head = CuteafdDeviceBuffer {
                ptr: 256usize as *mut c_void,
                bytes: scaled_cfg.vocab * scaled_cfg.hidden * 2,
                device_id: 1,
                flags: 0,
            };
            let seqs = [DraftSeq { slot: 0, anchor: 1, position: 0, valid_from: 0 }];
            let anchor_rows = vec![0u8; scaled_cfg.hidden * 2];
            device.run(|| {
                let err = native_drafter
                    .draft(&seqs, &anchor_rows, TargetHead::Bf16Buffer(&dummy_head))
                    .unwrap_err()
                    .to_string();
                assert!(err.contains("output_multiplier"), "TargetHead::Bf16Buffer must fail closed: {err}");
                let replay_err = ReplayDrafter::draft_tokens(
                    &native_drafter,
                    &[(0, 1, 0)],
                    &anchor_rows,
                    dummy_head.ptr,
                )
                .unwrap_err()
                .to_string();
                assert!(replay_err.contains("output_multiplier"), "ReplayDrafter BF16 head must fail closed: {replay_err}");
                assert!(native_drafter.head_call(&TargetHead::Launch(Box::new(|_, _, _, _| Ok(())))).is_ok());
                Ok(())
            })?;
            // Demonstrate the exact selector scoring difference guarded by this check:
            // raw unary logits [10.0, 6.0] + learned selector corrections [0.0, 1.5]
            // choose token 0 without `output_multiplier = 0.19611614` (10.0 > 7.5),
            // whereas multiplying unary logits first yields [1.961, 2.677] -> token 1.
            let mult = scaled_cfg.head_logit_multiplier.unwrap();
            let raw_unary = [10.0f32, 6.0f32];
            let selector_corr = [0.0f32, 1.5f32];
            let unscaled_scores = [raw_unary[0] + selector_corr[0], raw_unary[1] + selector_corr[1]];
            let scaled_scores = [raw_unary[0] * mult + selector_corr[0], raw_unary[1] * mult + selector_corr[1]];
            assert!(unscaled_scores[0] > unscaled_scores[1]);
            assert!(scaled_scores[1] > scaled_scores[0]);

            stream.drain()?;
            drop(native_drafter);
            fixture.finish_ordered_uploads(&library)?;
            assert_eq!(fixture.mapped_bytes(&library)?, 0);
        }

        // Real Muse-Glimmer-1.5-30B-NVFP4-assistant checkpoint check when mounted on host.
        let real = Path::new(
            "/mnt/sparknest/hf-home/hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant/snapshots/29586efd3008f8df8f0c6fd573ec283e3cd85e43",
        );
        if real.join("model.safetensors").is_file() {
            check_checkpoint(real, None, Some(20), 16)?;
            assert!(check_checkpoint(real, Some(true), Some(20), 16).is_err());
            assert!(check_checkpoint(real, Some(false), Some(20), 16).is_err());
            let tp1 = DflashDrafter::arena_requests(real, GlmDraftRepresentation::Nvfp4W4a16, &[0], 0)?;
            assert_eq!(WeightArenaLayout::new("tp1", tp1[&0].clone())?.bytes(), 1_870_212_864);
            let tp2 = DflashDrafter::arena_requests(real, GlmDraftRepresentation::Nvfp4W4a16, &[0, 1], 0)?;
            assert_eq!(WeightArenaLayout::new("tp2-r0", tp2[&0].clone())?.bytes(), 1_213_665_024);
            assert_eq!(WeightArenaLayout::new("tp2-r1", tp2[&1].clone())?.bytes(), 1_003_360_000);
        }
        Ok(())
    }

    #[test]
    fn compacted_draft_depths_matches_full_block_bit_exact_on_tp1_and_tp2() -> Result<()> {
        use crate::shared::{
            memory::device::{Device, Stream},
            peer_split::{PeerExchange, RankDevice},
        };
        use cuteafd_loader_placement::plan::testing::{t, write_safetensors};
        use std::os::unix::fs::FileExt;

        let f32_to_bf16 = |v: f32| -> u16 {
            let mut bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            bits = bits.wrapping_add(0x7FFF + lsb);
            (bits >> 16) as u16
        };
        let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits(u32::from(h) << 16) };
        let hash_val = |seed: u64, idx: usize| -> f32 {
            let mut x = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            x ^= x >> 30;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            ((x & 0x3FF) as f32 - 512.0) / 1536.0
        };

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.peer_immediate(&library)?;
        fixture.execute_bf16_linear(&library)?;
        fixture.quiet_events(&library, true)?;
        for id in 0..2 {
            fixture.configure_memory(&library, id, 16usize << 30)?;
        }
        let root = tempfile::tempdir_in(fixture.directory())?;

        // Build deterministic BF16 target head weight [vocab=40, hidden=128].
        let (hidden, vocab, block, seq_count) = (128usize, 40usize, 16usize, 16usize);
        let head_w: Vec<f32> = (0..vocab * hidden)
            .map(|i| hash_val(0x4EAD_1234, i) * 3.0)
            .collect();
        let make_head = |recorded_rows: Rc<std::cell::Cell<usize>>| -> TargetHead<'_> {
            let head_w = head_w.clone();
            TargetHead::Launch(Box::new(move |x, logits, rows, _stream| {
                recorded_rows.set(rows);
                // SAFETY: host-memory fixture buffers cover `rows * hidden` BF16 and `rows * vocab` F32.
                let (xs, out) = unsafe {
                    (
                        std::slice::from_raw_parts(x.cast::<u16>(), rows * hidden),
                        std::slice::from_raw_parts_mut(logits, rows * vocab),
                    )
                };
                for r in 0..rows {
                    let xr = &xs[r * hidden..(r + 1) * hidden];
                    for v in 0..vocab {
                        let wv = &head_w[v * hidden..(v + 1) * hidden];
                        let mut acc = 0.0f32;
                        for j in 0..hidden {
                            acc += bf16_to_f32(xr[j]) * wv[j];
                        }
                        // Put larger scores on padded tail tokens >= 32 so `valid_vocab = 32` is non-trivial.
                        if v >= 32 {
                            acc += 12.0;
                        }
                        out[r * vocab + v] = acc;
                    }
                }
                Ok(())
            }))
        };

        // Register BF16 linear program shapes covering both TP1 and TP2 geometries.
        let mut all_shapes = std::collections::BTreeSet::new();
        for (k, n) in [
            (256, 128), (128, 32), (128, 768), (128, 512), (256, 128), (128, 256), (128, 128),
            (128, 384), (128, 256), (64, 128),
        ] {
            all_shapes.insert((k, n));
        }
        let mut manifest = serde_json::json!({ "programs": [] });
        for (k, n) in all_shapes {
            manifest["programs"].as_array_mut().unwrap().push(serde_json::json!({
                "name": format!("draft_bf16_k{k}_n{n}"),
                "pointers": [{"name": "x"}, {"name": "w"}, {"name": "out"}],
                "scalars": [{"name": "rows", "type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "capacity_rows": TAP_ROWS,
                "geometry": {
                    "width": k, "outputs": n, "output_dtype": "torch.bfloat16",
                    "reduction": "ordered_k16", "tiles_by_rows": [[16, 1, 4, 16, 64, 6]]
                }
            }));
        }
        fixture.register_programs(&library, manifest["programs"].as_array().unwrap())?;
        let manifest_path = root.path().join("programs.json");
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&manifest_path)?;

        let devices = [0, 1].map(|id| Device { library: &library, id });
        let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];

        for (case_idx, (ranks, head_rank, valid_vocab, post_softcap)) in [
            (1usize, 0usize, 40usize, None),
            (1, 0, 32, Some(20.0f32)),
            (2, 0, 40, None),
            (2, 1, 32, Some(20.0f32)),
        ]
        .into_iter()
        .enumerate()
        {
            let snap_dir = root.path().join(format!("snap-{case_idx}"));
            std::fs::create_dir_all(&snap_dir)?;
            let mut raw_cfg = serde_json::json!({
                "architectures": ["DFlash2DraftModel"],
                "hidden_size": hidden,
                "intermediate_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "head_dim": 128,
                "rms_norm_eps": 1e-5,
                "rope_theta": 500000.0,
                "vocab_size": vocab,
                "sliding_window": RING,
                "is_causal": false,
                "dflash_config": {
                    "block_size": block,
                    "conv_group_size": 16,
                    "conv_kernel_size": 2,
                    "mask_token_id": 0,
                    "selector_rank": 256,
                    "selector_top_k": 16,
                    "target_layer_ids": [0, 1]
                }
            });
            if let Some(cap) = post_softcap {
                raw_cfg["dflash_config"]["post_selector_softcap"] = serde_json::json!(cap);
            }
            std::fs::write(snap_dir.join("config.json"), serde_json::to_vec(&raw_cfg)?)?;
            let cfg = DflashConfig::from_value(&raw_cfg)?;
            let entries: Vec<_> = cfg
                .tensor_shapes()
                .into_iter()
                .map(|(name, shape)| t(&name, "BF16", &shape))
                .collect();
            let st_path = snap_dir.join("model.safetensors");
            write_safetensors(&st_path, &entries);
            let file = std::fs::OpenOptions::new().write(true).open(&st_path)?;
            for (t_idx, meta) in cuteafd_loader_io::read_safetensors_metadata(&st_path)?.into_iter().enumerate() {
                let byte_len = meta.byte_length as usize;
                let count = byte_len / 2;
                let is_norm = meta.name.contains("norm") && !meta.name.contains("fc");
                let mut buf = Vec::with_capacity(byte_len);
                for j in 0..count {
                    let v = if is_norm {
                        1.0 + 0.15 * hash_val(0x1000 + t_idx as u64, j)
                    } else {
                        hash_val(0x2000 + t_idx as u64, j)
                    };
                    buf.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
                }
                file.write_all_at(&buf, meta.byte_offset)?;
            }
            let st_bytes = std::fs::read(&st_path)?;
            let mask_row: Vec<u8> = (0..hidden)
                .flat_map(|j| f32_to_bf16(hash_val(0x9999, j)).to_le_bytes())
                .collect();

            let lead_device = devices[head_rank];
            let mut drafter = lead_device.run(|| {
                if ranks == 2 {
                    let exchange = Rc::new(PeerExchange::new_abortable(
                        &library,
                        [0, 1].map(|rank| RankDevice { device: rank as i32, stream: streams[rank].raw }),
                        1,
                        1 << 20,
                        1 << 20,
                    )?);
                    DflashDrafter::load_tp2_on_with(
                        &library, &programs, TargetProjection::Native, &snap_dir, st_bytes,
                        seq_count, seq_count, mask_row, true, GlmDraftRepresentation::Bf16Only,
                        fp8_linear::Fp8Scales::Amax, fp8_linear::Fp8Rows::W8a16,
                        cuteafd_core::WindowedPlaneKvLayout::Bf16, exchange, head_rank,
                        |id, _name, bytes| Allocation::new(Device { library: &library, id }, bytes, crate::shared::memory::TEST),
                    )
                } else {
                    DflashDrafter::load_with(
                        &library, &programs, TargetProjection::Native, &snap_dir, st_bytes,
                        streams[head_rank].raw, seq_count, seq_count, mask_row, true,
                        GlmDraftRepresentation::Bf16Only, fp8_linear::Fp8Scales::Amax,
                        fp8_linear::Fp8Rows::W8a16, cuteafd_core::WindowedPlaneKvLayout::Bf16,
                        |id, _name, bytes| Allocation::new(Device { library: &library, id }, bytes, crate::shared::memory::TEST),
                    )
                }
            })?;
            drafter.set_valid_vocab(valid_vocab)?;
            drafter.set_selector_readback(true, true);
            lead_device.run(|| drafter.prepare_workspace())?;

            // Populate non-zero taps and commit all 16 slots in ONE batched update with rejection gaps.
            let tap_width = cfg.taps.len() * hidden;
            let tap_rows = seq_count * 4;
            let mut taps = Vec::with_capacity(tap_rows * tap_width * 2);
            for idx in 0..tap_rows * tap_width {
                taps.extend_from_slice(&f32_to_bf16(hash_val(0x5555, idx)).to_le_bytes());
            }
            lead_device.run(|| drafter.put_taps(&taps))?;
            let mut context_rows = Vec::new();
            for s in 0..seq_count {
                // Leave gaps between sequences (every 4th tap row rejected, slot 7 keeps 1 row).
                let keep = if s == 7 { 1 } else { 2 + (s % 2) };
                for r in 0..keep {
                    context_rows.push(ContextRow { tap_row: s * 4 + r, slot: s, position: r });
                }
            }
            lead_device.run(|| drafter.update(&context_rows))?;

            let seqs: Vec<DraftSeq> = (0..seq_count)
                .map(|s| DraftSeq {
                    slot: s,
                    anchor: (s * 3 + 1) as u32 % valid_vocab as u32,
                    position: if s == 7 { 1 } else { 2 + (s % 2) },
                    valid_from: 0,
                })
                .collect();
            let mut anchor_rows = Vec::with_capacity(seq_count * hidden * 2);
            for s in 0..seq_count {
                for j in 0..hidden {
                    anchor_rows.extend_from_slice(&f32_to_bf16(hash_val(0x7700 + s as u64, j)).to_le_bytes());
                }
            }

            // 1. Full-block baseline: 16 * 16 = 256 head rows.
            let full_head_rows = Rc::new(std::cell::Cell::new(0usize));
            let full = lead_device.run(|| {
                drafter.draft(&seqs, &anchor_rows, make_head(full_head_rows.clone()))
            })?;
            assert_eq!(full_head_rows.get(), seq_count * block);
            assert_eq!(full.len(), seq_count);
            for d in &full {
                assert_eq!(d.tokens.len(), block - 1);
                assert_eq!(d.confidence.len(), block - 1);
                assert_eq!(d.features.len(), block - 1);
                assert!(d.tokens.iter().all(|&tok| (tok as usize) < valid_vocab));
            }
            let distinct_tokens: std::collections::BTreeSet<u32> =
                full.iter().flat_map(|d| d.tokens.iter().copied()).collect();
            assert!(distinct_tokens.len() >= 4, "draft outputs must be non-trivial: {distinct_tokens:?}");

            // 2. Compacted C16 D64 uniform depths = 3 (48 head rows vs 256) AND ragged depths (sum = 60).
            let uniform_depths = [3usize; 16];
            let ragged_depths = [3, 1, 5, 2, 15, 1, 4, 3, 2, 6, 1, 3, 2, 7, 1, 4];
            for depths in [&uniform_depths[..], &ragged_depths[..]] {
                let expected_head_rows: usize = depths.iter().sum();
                let compacted_head_rows = Rc::new(std::cell::Cell::new(0usize));
                let compacted = lead_device.run(|| {
                    drafter.draft_depths(&seqs, depths, &anchor_rows, make_head(compacted_head_rows.clone()))
                })?;
                assert_eq!(
                    compacted_head_rows.get(),
                    expected_head_rows,
                    "TP{ranks} lead={head_rank}: head must run only {expected_head_rows} live rows, not {}",
                    seq_count * block
                );
                assert_eq!(compacted.len(), seq_count);
                for s in 0..seq_count {
                    let d = depths[s];
                    assert_eq!(
                        compacted[s].tokens,
                        full[s].tokens[..d],
                        "TP{ranks} lead={head_rank} seq={s} depth={d}: tokens must be bit-identical"
                    );
                    assert_eq!(
                        compacted[s].confidence.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        full[s].confidence[..d].iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                        "TP{ranks} lead={head_rank} seq={s} depth={d}: confidence must be bit-identical"
                    );
                    assert_eq!(
                        compacted[s].features.iter().map(|f| f.map(f32::to_bits)).collect::<Vec<_>>(),
                        full[s].features[..d].iter().map(|f| f.map(f32::to_bits)).collect::<Vec<_>>(),
                        "TP{ranks} lead={head_rank} seq={s} depth={d}: selector features must be bit-identical"
                    );
                }
            }

            // 3. Fail-closed depth validation.
            let dummy_rows = Rc::new(std::cell::Cell::new(0usize));
            assert!(lead_device.run(|| drafter.draft_depths(&seqs, &[3; 15], &anchor_rows, make_head(dummy_rows.clone()))).is_err());
            let mut zero_depth = [3usize; 16];
            zero_depth[5] = 0;
            assert!(lead_device.run(|| drafter.draft_depths(&seqs, &zero_depth, &anchor_rows, make_head(dummy_rows.clone()))).is_err());
            let mut over_depth = [3usize; 16];
            over_depth[5] = block;
            assert!(lead_device.run(|| drafter.draft_depths(&seqs, &over_depth, &anchor_rows, make_head(dummy_rows.clone()))).is_err());

            drop(drafter);
            fixture.finish_ordered_uploads(&library)?;
            assert_eq!(fixture.mapped_bytes(&library)?, 0);
        }
        Ok(())
    }

    /// Direct byte-for-byte ring K/V equivalence proof (Review #4135 [IMPORTANT] 3):
    /// compares EVERY byte of every layer's `k_ring` and `v_ring` on BOTH 1 card (TP1)
    /// and 2 cards (TP2 lead=0 and lead=1) after per-request `drafter.update` vs ONE
    /// single batched `drafter.update` with partial rejection gaps, a cancelled middle
    /// request, and ring wrap (`position = RING - 1 -> RING`). Pre-poisoning rings with
    /// `0xA5` also proves gap rows (`slot = -1`) never touch any unkept slot or position.
    #[test]
    fn batched_context_update_with_gaps_matches_per_request_ring_kv_byte_for_byte_tp1_and_tp2() -> Result<()> {
        use crate::shared::{
            memory::device::{Device, Stream},
            peer_split::{PeerExchange, RankDevice},
        };
        use cuteafd_loader_placement::plan::testing::{t, write_safetensors};
        use std::os::unix::fs::FileExt;

        let f32_to_bf16 = |v: f32| -> u16 {
            let mut bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            bits = bits.wrapping_add(0x7FFF + lsb);
            (bits >> 16) as u16
        };
        let hash_val = |seed: u64, idx: usize| -> f32 {
            let mut x = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            x ^= x >> 30;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            ((x & 0x3FF) as f32 - 512.0) / 1536.0
        };

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.peer_immediate(&library)?;
        fixture.execute_bf16_linear(&library)?;
        fixture.quiet_events(&library, true)?;
        for id in 0..2 {
            fixture.configure_memory(&library, id, 16usize << 30)?;
        }
        let root = tempfile::tempdir_in(fixture.directory())?;

        let (hidden, vocab, block, slots) = (128usize, 40usize, 8usize, 4usize);
        let mut all_shapes = std::collections::BTreeSet::new();
        for (k, n) in [
            (256, 128), (128, 32), (128, 768), (128, 512), (128, 256), (128, 128), (128, 384), (64, 128),
        ] {
            all_shapes.insert((k, n));
        }
        let mut manifest = serde_json::json!({ "programs": [] });
        for (k, n) in all_shapes {
            manifest["programs"].as_array_mut().unwrap().push(serde_json::json!({
                "name": format!("draft_bf16_k{k}_n{n}"),
                "pointers": [{"name": "x"}, {"name": "w"}, {"name": "out"}],
                "scalars": [{"name": "rows", "type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "capacity_rows": TAP_ROWS,
                "geometry": {
                    "width": k, "outputs": n, "output_dtype": "torch.bfloat16",
                    "reduction": "ordered_k16", "tiles_by_rows": [[16, 1, 4, 16, 64, 6]]
                }
            }));
        }
        fixture.register_programs(&library, manifest["programs"].as_array().unwrap())?;
        let manifest_path = root.path().join("programs.json");
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&manifest_path)?;

        let snap_dir = root.path().join("snap");
        std::fs::create_dir_all(&snap_dir)?;
        let raw_cfg = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": hidden,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "vocab_size": vocab,
            "sliding_window": RING,
            "is_causal": false,
            "dflash_config": {
                "block_size": block,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 0,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [0, 1]
            }
        });
        std::fs::write(snap_dir.join("config.json"), serde_json::to_vec(&raw_cfg)?)?;
        let cfg = DflashConfig::from_value(&raw_cfg)?;
        let entries: Vec<_> = cfg.tensor_shapes().into_iter().map(|(n, s)| t(&n, "BF16", &s)).collect();
        let st_path = snap_dir.join("model.safetensors");
        write_safetensors(&st_path, &entries);
        let file = std::fs::OpenOptions::new().write(true).open(&st_path)?;
        for (t_idx, meta) in cuteafd_loader_io::read_safetensors_metadata(&st_path)?.into_iter().enumerate() {
            let byte_len = meta.byte_length as usize;
            let is_norm = meta.name.contains("norm") && !meta.name.contains("fc");
            let mut buf = Vec::with_capacity(byte_len);
            for j in 0..byte_len / 2 {
                let v = if is_norm { 1.0 + 0.15 * hash_val(0x3000 + t_idx as u64, j) } else { hash_val(0x4000 + t_idx as u64, j) };
                buf.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            file.write_all_at(&buf, meta.byte_offset)?;
        }
        let st_bytes = std::fs::read(&st_path)?;
        let mask_row: Vec<u8> = (0..hidden).flat_map(|j| f32_to_bf16(hash_val(0x8888, j)).to_le_bytes()).collect();
        let tap_width = cfg.taps.len() * hidden;
        let taps: Vec<u8> = (0..24 * tap_width).flat_map(|i| f32_to_bf16(hash_val(0x6666, i)).to_le_bytes()).collect();

        // Request 0: partial rejection (kept 2 of 4 at tap 0..2, slot 0 pos 10..12) -> gap at 2..4.
        // Request 1: cancelled/zero-kept in middle (tap 4..7, slot 1) -> gap at 4..7; slot 1 MUST stay 0xA5!
        // Request 2: partial rejection (kept 3 of 5 at tap 7..10, slot 2 pos 50..53) -> gap at 10..12.
        // Request 3: ring-wrapping keep (kept 2 of 4 at tap 12..14, slot 3 pos RING-1..RING+1).
        let req0 = [
            ContextRow { tap_row: 0, slot: 0, position: 10 },
            ContextRow { tap_row: 1, slot: 0, position: 11 },
        ];
        let req2 = [
            ContextRow { tap_row: 7, slot: 2, position: 50 },
            ContextRow { tap_row: 8, slot: 2, position: 51 },
            ContextRow { tap_row: 9, slot: 2, position: 52 },
        ];
        let req3 = [
            ContextRow { tap_row: 12, slot: 3, position: RING - 1 },
            ContextRow { tap_row: 13, slot: 3, position: RING },
        ];
        let mut batched = Vec::new();
        batched.extend_from_slice(&req0);
        batched.extend_from_slice(&req2);
        batched.extend_from_slice(&req3);

        let devices = [0, 1].map(|id| Device { library: &library, id });
        let streams = [Stream::new(devices[0])?, Stream::new(devices[1])?];

        for (ranks, head_rank) in [(1usize, 0usize), (2, 0), (2, 1)] {
            let lead_device = devices[head_rank];
            let drafter = lead_device.run(|| {
                if ranks == 2 {
                    let exchange = Rc::new(PeerExchange::new_abortable(
                        &library,
                        [0, 1].map(|rank| RankDevice { device: rank as i32, stream: streams[rank].raw }),
                        1, 1 << 20, 1 << 20,
                    )?);
                    DflashDrafter::load_tp2_on_with(
                        &library, &programs, TargetProjection::Native, &snap_dir, st_bytes.clone(),
                        slots, slots, mask_row.clone(), true, GlmDraftRepresentation::Bf16Only,
                        fp8_linear::Fp8Scales::Amax, fp8_linear::Fp8Rows::W8a16,
                        cuteafd_core::WindowedPlaneKvLayout::Bf16, exchange, head_rank,
                        |id, _name, bytes| Allocation::new(Device { library: &library, id }, bytes, crate::shared::memory::TEST),
                    )
                } else {
                    DflashDrafter::load_with(
                        &library, &programs, TargetProjection::Native, &snap_dir, st_bytes.clone(),
                        streams[head_rank].raw, slots, slots, mask_row.clone(), true,
                        GlmDraftRepresentation::Bf16Only, fp8_linear::Fp8Scales::Amax,
                        fp8_linear::Fp8Rows::W8a16, cuteafd_core::WindowedPlaneKvLayout::Bf16,
                        |id, _name, bytes| Allocation::new(Device { library: &library, id }, bytes, crate::shared::memory::TEST),
                    )
                }
            })?;
            lead_device.run(|| drafter.prepare_workspace())?;
            lead_device.run(|| drafter.put_taps(&taps))?;

            let poison_rings = |drafter: &DflashDrafter<'_>| -> Result<()> {
                let fill_owner = |owner: &DflashDrafter<'_>, dev: Device<'_>| -> Result<()> {
                    dev.run(|| {
                        for layer in &owner.layers {
                            let a = layer.attention.gqa()?;
                            for ring in [&a.k_ring, &a.v_ring] {
                                let poison = vec![0xA5u8; ring.buffer.bytes];
                                library.copy_h2d(ring.buffer, &poison)?;
                            }
                        }
                        Ok(())
                    })
                };
                fill_owner(drafter, lead_device)?;
                if let Some(split) = &drafter.head_split {
                    fill_owner(&split.peer, split.peer.device)?;
                }
                Ok(())
            };
            let snapshot_rings = |drafter: &DflashDrafter<'_>| -> Result<Vec<Vec<u8>>> {
                let mut out = Vec::new();
                let read_owner = |owner: &DflashDrafter<'_>, dev: Device<'_>, out: &mut Vec<Vec<u8>>| -> Result<()> {
                    dev.run(|| {
                        for layer in &owner.layers {
                            let a = layer.attention.gqa()?;
                            for ring in [&a.k_ring, &a.v_ring] {
                                let mut bytes = vec![0u8; ring.buffer.bytes];
                                library.copy_d2h_quiescent(&mut bytes, ring.buffer)?;
                                out.push(bytes);
                            }
                        }
                        Ok(())
                    })
                };
                read_owner(drafter, lead_device, &mut out)?;
                if let Some(split) = &drafter.head_split {
                    read_owner(&split.peer, split.peer.device, &mut out)?;
                }
                Ok(out)
            };

            let poison_peer_taps = |drafter: &DflashDrafter<'_>| -> Result<()> {
                if let Some(split) = &drafter.head_split {
                    split.peer.device.run(|| {
                        let poison = vec![0x5Au8; split.peer.taps.buffer.bytes];
                        library.copy_h2d(split.peer.taps.buffer, &poison)
                    })?;
                }
                Ok(())
            };

            // 1. Per-request updates from poisoned rings and poisoned peer taps.
            poison_rings(&drafter)?;
            poison_peer_taps(&drafter)?;
            lead_device.run(|| {
                drafter.update(&req0)?;
                drafter.update(&req2)?;
                drafter.update(&req3)
            })?;
            let per_request_rings = snapshot_rings(&drafter)?;

            // 2. Single batched update with gaps from identical poisoned rings and re-poisoned peer taps
            //    (proving the batched call itself pushes the lead taps to the peer rank).
            poison_rings(&drafter)?;
            poison_peer_taps(&drafter)?;
            lead_device.run(|| drafter.update(&batched))?;
            let batched_rings = snapshot_rings(&drafter)?;

            assert_eq!(batched_rings.len(), per_request_rings.len());
            assert_eq!(batched_rings.len(), ranks * cfg.layers * 2);
            for (idx, (actual, expected)) in batched_rings.iter().zip(&per_request_rings).enumerate() {
                assert_eq!(
                    actual, expected,
                    "TP{ranks} lead={head_rank} ring#{idx}: batched update with gaps must match per-request K/V byte-for-byte"
                );
                // Slot 1 was cancelled/zero-kept in the middle: its entire ring extent MUST stay 0xA5.
                let slot_bytes = actual.len() / slots;
                assert!(
                    actual[slot_bytes..2 * slot_bytes].iter().all(|&b| b == 0xA5),
                    "TP{ranks} lead={head_rank} ring#{idx}: cancelled middle slot 1 must remain untouched"
                );
                // Kept slots (0, 2, 3) must contain non-poison written data.
                assert!(
                    actual[..slot_bytes].iter().any(|&b| b != 0xA5),
                    "TP{ranks} lead={head_rank} ring#{idx}: kept slot 0 must have written ring bytes"
                );
            }

            drop(drafter);
            fixture.finish_ordered_uploads(&library)?;
            assert_eq!(fixture.mapped_bytes(&library)?, 0);
        }
        Ok(())
    }

    /// Regression for #1113 Track A (`#32518` 1.14 ms host stall in `selector_confidence`):
    /// proves that `draft_raw_table_depths` (which uploads embedding token IDs to `head.ids`
    /// at step entry via `copy_h2d_ordered` and then stages packed selector offsets via pinned
    /// `head.landing` + `copy_host_buffer_h2d_async`) emits ZERO mid-step `cuda_event_synchronize`
    /// or `cuda_stream_synchronize` calls between embedding lookup and end-of-step D2H, stays
    /// bit-identical to full-block `draft_raw_table` across back-to-back steps with changing
    /// depths, and drains `self.stream` via `LandingDmaGuard` when an error occurs mid-step.
    #[test]
    fn packed_offsets_upload_via_landing_avoids_mid_step_event_sync_and_drains_on_error() -> Result<()> {
        use crate::shared::memory::device::{Device, Stream};
        use cuteafd_loader_placement::plan::testing::{t, write_safetensors};
        use std::os::unix::fs::FileExt;

        let f32_to_bf16 = |v: f32| -> u16 {
            let mut bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            bits = bits.wrapping_add(0x7FFF + lsb);
            (bits >> 16) as u16
        };
        let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits(u32::from(h) << 16) };
        let hash_val = |seed: u64, idx: usize| -> f32 {
            let mut x = seed ^ (idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            x ^= x >> 30;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x ^= x >> 27;
            x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^= x >> 31;
            ((x & 0x3FF) as f32 - 512.0) / 1536.0
        };

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.peer_immediate(&library)?;
        fixture.execute_bf16_linear(&library)?;
        fixture.quiet_events(&library, true)?;
        fixture.configure_memory(&library, 0, 16usize << 30)?;
        let root = tempfile::tempdir_in(fixture.directory())?;

        let (hidden, vocab, block, seq_count) = (128usize, 40usize, 8usize, 8usize);
        let head_w: Vec<f32> = (0..vocab * hidden).map(|i| hash_val(0x51A1, i) * 3.0).collect();
        let make_head = |fail: bool| -> TargetHead<'_> {
            let head_w = head_w.clone();
            TargetHead::Launch(Box::new(move |x, logits, rows, _stream| {
                if fail {
                    anyhow::bail!("injected head launch failure after stage_packed_offsets");
                }
                // SAFETY: host-memory fixture buffers cover `rows * hidden` BF16 and `rows * vocab` F32.
                let (xs, out) = unsafe {
                    (
                        std::slice::from_raw_parts(x.cast::<u16>(), rows * hidden),
                        std::slice::from_raw_parts_mut(logits, rows * vocab),
                    )
                };
                for r in 0..rows {
                    let xr = &xs[r * hidden..(r + 1) * hidden];
                    for v in 0..vocab {
                        let wv = &head_w[v * hidden..(v + 1) * hidden];
                        let mut acc = 0.0f32;
                        for j in 0..hidden {
                            acc += bf16_to_f32(xr[j]) * wv[j];
                        }
                        out[r * vocab + v] = acc;
                    }
                }
                Ok(())
            }))
        };

        let mut all_shapes = std::collections::BTreeSet::new();
        for (k, n) in [(256, 128), (128, 32), (128, 768), (128, 512), (128, 256), (128, 128)] {
            all_shapes.insert((k, n));
        }
        let mut manifest = serde_json::json!({ "programs": [] });
        for (k, n) in all_shapes {
            manifest["programs"].as_array_mut().unwrap().push(serde_json::json!({
                "name": format!("draft_bf16_k{k}_n{n}"),
                "pointers": [{"name": "x"}, {"name": "w"}, {"name": "out"}],
                "scalars": [{"name": "rows", "type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "capacity_rows": TAP_ROWS,
                "geometry": {
                    "width": k, "outputs": n, "output_dtype": "torch.bfloat16",
                    "reduction": "ordered_k16", "tiles_by_rows": [[16, 1, 4, 16, 64, 6]]
                }
            }));
        }
        fixture.register_programs(&library, manifest["programs"].as_array().unwrap())?;
        let manifest_path = root.path().join("programs.json");
        std::fs::write(&manifest_path, serde_json::to_vec(&manifest)?)?;
        let programs = library.programs()?.with_manifest(&manifest_path)?;

        let snap_dir = root.path().join("snap");
        std::fs::create_dir_all(&snap_dir)?;
        let raw_cfg = serde_json::json!({
            "architectures": ["DFlash2DraftModel"],
            "hidden_size": hidden,
            "intermediate_size": 128,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "vocab_size": vocab,
            "sliding_window": RING,
            "is_causal": false,
            "dflash_config": {
                "block_size": block,
                "conv_group_size": 16,
                "conv_kernel_size": 2,
                "mask_token_id": 0,
                "selector_rank": 256,
                "selector_top_k": 16,
                "target_layer_ids": [0, 1]
            }
        });
        std::fs::write(snap_dir.join("config.json"), serde_json::to_vec(&raw_cfg)?)?;
        let cfg = DflashConfig::from_value(&raw_cfg)?;
        let entries: Vec<_> = cfg.tensor_shapes().into_iter().map(|(n, s)| t(&n, "BF16", &s)).collect();
        let st_path = snap_dir.join("model.safetensors");
        write_safetensors(&st_path, &entries);
        let file = std::fs::OpenOptions::new().write(true).open(&st_path)?;
        for (t_idx, meta) in cuteafd_loader_io::read_safetensors_metadata(&st_path)?.into_iter().enumerate() {
            let byte_len = meta.byte_length as usize;
            let is_norm = meta.name.contains("norm") && !meta.name.contains("fc");
            let mut buf = Vec::with_capacity(byte_len);
            for j in 0..byte_len / 2 {
                let v = if is_norm { 1.0 + 0.15 * hash_val(0x1100 + t_idx as u64, j) } else { hash_val(0x2200 + t_idx as u64, j) };
                buf.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            file.write_all_at(&buf, meta.byte_offset)?;
        }
        let st_bytes = std::fs::read(&st_path)?;

        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        // Populate a deterministic BF16 raw embedding table [vocab, hidden] on device 0.
        let embed_bytes: Vec<u8> = (0..vocab * hidden)
            .flat_map(|i| f32_to_bf16(hash_val(0x9001, i)).to_le_bytes())
            .collect();
        let embed_table = device.run(|| {
            let alloc = DeviceAllocation::new(&library, embed_bytes.len(), crate::shared::memory::TEST)?;
            library.copy_h2d(alloc.buffer, &embed_bytes)?;
            Ok(alloc)
        })?;
        let mask_row = embed_bytes[..hidden * 2].to_vec();

        let drafter = device.run(|| {
            DflashDrafter::load_with(
                &library, &programs, TargetProjection::Native, &snap_dir, st_bytes,
                stream.raw, seq_count, seq_count, mask_row.clone(), true,
                GlmDraftRepresentation::Bf16Only, fp8_linear::Fp8Scales::Amax,
                fp8_linear::Fp8Rows::W8a16, cuteafd_core::WindowedPlaneKvLayout::Bf16,
                |id, _name, bytes| Allocation::new(Device { library: &library, id }, bytes, crate::shared::memory::TEST),
            )
        })?;
        drafter.set_selector_readback(true, true);
        device.run(|| drafter.prepare_workspace())?;

        let tap_width = cfg.taps.len() * hidden;
        let taps: Vec<u8> = (0..seq_count * 2 * tap_width)
            .flat_map(|i| f32_to_bf16(hash_val(0x7331, i)).to_le_bytes())
            .collect();
        device.run(|| drafter.put_taps(&taps))?;
        let context_rows: Vec<_> = (0..seq_count)
            .flat_map(|s| (0..2).map(move |r| ContextRow { tap_row: s * 2 + r, slot: s, position: r }))
            .collect();
        device.run(|| drafter.update(&context_rows))?;

        let seqs_a: Vec<DraftSeq> = (0..seq_count)
            .map(|s| DraftSeq { slot: s, anchor: ((s * 3 + 1) % vocab) as u32, position: 2, valid_from: 0 })
            .collect();
        let seqs_b: Vec<DraftSeq> = (0..seq_count)
            .map(|s| DraftSeq { slot: s, anchor: ((s * 5 + 3) % vocab) as u32, position: 2, valid_from: 0 })
            .collect();

        let full_a = device.run(|| drafter.draft_raw_table(&seqs_a, embed_table.buffer, make_head(false)))?;
        let full_b = device.run(|| drafter.draft_raw_table(&seqs_b, embed_table.buffer, make_head(false)))?;

        // 1. Steady-state `draft_raw_table_depths`: ZERO mid-step sync between embedding gather ('G')
        //    and end-of-step D2H ('J'), with async H2D ('Q') of packed offsets from pinned `landing`.
        let depths_a = [3, 1, 7, 2, 5, 1, 4, 6];
        fixture.quiet_events(&library, false)?;
        let before = fixture.events()?.len();
        let packed_a = device.run(|| {
            drafter.draft_raw_table_depths(&seqs_a, &depths_a, embed_table.buffer, make_head(false))
        })?;
        let after = fixture.events()?;
        let step_events = &after[before..];
        let g_pos = step_events.find('G').expect("embedding lookup must emit 'G'");
        let j_pos = step_events.find('J').expect("end-of-step token D2H must emit 'J'");
        assert!(g_pos < j_pos, "embedding lookup must precede D2H: {step_events}");
        let mid_step = &step_events[g_pos + 1..j_pos];
        assert!(
            mid_step.contains('Q'),
            "packed offsets must enqueue an async H2D ('Q') after embedding lookup: {mid_step}"
        );
        assert!(
            !mid_step.contains('S')
                && !mid_step.contains('s')
                && !mid_step.contains('L')
                && !mid_step.contains('R'),
            "packed offsets upload must NOT trigger mid-step event/stream sync or ordered record: {mid_step}"
        );
        assert_eq!(
            &step_events[j_pos..],
            "JJR",
            "step must finish with token D2H ('J'), feature D2H ('J'), and one round.wait(s) record ('R'): {}",
            &step_events[j_pos..]
        );

        for s in 0..seq_count {
            let d = depths_a[s];
            assert_eq!(packed_a[s].tokens, full_a[s].tokens[..d]);
            assert_eq!(
                packed_a[s].confidence.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                full_a[s].confidence[..d].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                packed_a[s].features.iter().map(|f| f.map(f32::to_bits)).collect::<Vec<_>>(),
                full_a[s].features[..d].iter().map(|f| f.map(f32::to_bits)).collect::<Vec<_>>()
            );
        }

        // 2. Error-path safety: when `TargetHead::Launch` fails AFTER `stage_packed_offsets` armed
        //    `LandingDmaGuard`, Drop must synchronize `self.stream` ('S') before returning Err,
        //    leave `head.landing` intact (no early overwrite), and keep a subsequent healthy call
        //    with different anchors & depths bit-identical.
        let before_err = fixture.events()?.len();
        let err = device
            .run(|| drafter.draft_raw_table_depths(&seqs_b, &[2; 8], embed_table.buffer, make_head(true)))
            .unwrap_err()
            .to_string();
        assert!(err.contains("injected head launch failure"), "{err}");
        let after_err = fixture.events()?;
        let err_events = &after_err[before_err..];
        let g_err = err_events.find('G').expect("embedding lookup ran before head failure");
        let after_g = &err_events[g_err + 1..];
        let q_err = after_g.find('Q').expect("packed offsets H2D ran before head failure");
        assert!(
            after_g[q_err + 1..].contains('s') || after_g[q_err + 1..].contains('S'),
            "LandingDmaGuard must synchronize stream on mid-step error after staging landing H2D: {after_g}"
        );
        {
            let expected_err_offsets: [u32; 9] = [0, 2, 4, 6, 8, 10, 12, 14, 16];
            let expected_err_bytes = bytes_of(&expected_err_offsets);
            let slot = drafter.workspace.borrow();
            let head = slot.as_ref().unwrap().head()?;
            assert_eq!(
                &head.landing.bytes()[..expected_err_bytes.len()],
                expected_err_bytes,
                "head.landing must retain packed offsets untouched through mid-step error drain"
            );
        }
        fixture.quiet_events(&library, true)?;

        let depths_b = [1, 6, 2, 7, 3, 5, 2, 4];
        let packed_b = device.run(|| {
            drafter.draft_raw_table_depths(&seqs_b, &depths_b, embed_table.buffer, make_head(false))
        })?;
        for s in 0..seq_count {
            let d = depths_b[s];
            assert_eq!(packed_b[s].tokens, full_b[s].tokens[..d]);
            assert_eq!(
                packed_b[s].confidence.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                full_b[s].confidence[..d].iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            );
            assert_eq!(
                packed_b[s].features.iter().map(|f| f.map(f32::to_bits)).collect::<Vec<_>>(),
                full_b[s].features[..d].iter().map(|f| f.map(f32::to_bits)).collect::<Vec<_>>()
            );
        }

        // 3. Deferred-copy fixture (`immediate_copies == 0`): async H2D reads `head.landing` only
        //    at `cuda_stream_synchronize` / `cuda_event_synchronize`, so any host overwrite of
        //    `head.landing` before `LandingDmaGuard` drop or `round.wait` visibly corrupts
        //    `head.ids` and fails this test.
        {
            let def_fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
            let def_lib = def_fixture.load()?;
            def_fixture.execute_bf16_linear(&def_lib)?;
            def_fixture.quiet_events(&def_lib, true)?;
            def_fixture.configure_memory(&def_lib, 0, 16usize << 30)?;
            def_fixture.register_programs(&def_lib, manifest["programs"].as_array().unwrap())?;
            let def_programs = def_lib.programs()?.with_manifest(&manifest_path)?;
            let def_device = Device { library: &def_lib, id: 0 };
            let def_stream = Stream::new(def_device)?;
            let def_drafter = def_device.run(|| {
                DflashDrafter::load_with(
                    &def_lib, &def_programs, TargetProjection::Native, &snap_dir,
                    std::fs::read(&st_path)?, def_stream.raw, seq_count, seq_count,
                    mask_row.clone(), true, GlmDraftRepresentation::Bf16Only,
                    fp8_linear::Fp8Scales::Amax, fp8_linear::Fp8Rows::W8a16,
                    cuteafd_core::WindowedPlaneKvLayout::Bf16,
                    |id, _name, bytes| Allocation::new(Device { library: &def_lib, id }, bytes, crate::shared::memory::TEST),
                )
            })?;
            let def_ws = def_device.run(|| def_drafter.workspace(seq_count))?;
            *def_drafter.workspace.borrow_mut() = Some(def_ws);

            // 3a. Fail-closed bounds + deferred-copy `LandingDmaGuard` drain proof.
            {
                let mut slot = def_drafter.workspace.borrow_mut();
                let head = slot.as_mut().unwrap().head_mut()?;
                let mut guard = LandingDmaGuard::new(&def_lib, def_stream.raw);

                assert!(stage_packed_offsets(&def_lib, head, &[], def_stream.raw, &mut guard).is_err());
                assert!(!guard.armed, "empty offsets failure must not arm LandingDmaGuard");

                let too_many_ids = vec![0u32; head.ids.buffer.bytes / 4 + 1];
                let err_ids = stage_packed_offsets(&def_lib, head, &too_many_ids, def_stream.raw, &mut guard)
                    .unwrap_err()
                    .to_string();
                assert!(err_ids.contains("exceed ids buffer"), "{err_ids}");
                assert!(!guard.armed, "ids overflow failure must not arm LandingDmaGuard");

                let tiny_landing = crate::shared::memory::HostAllocation::new(
                    &def_lib, 8, crate::shared::memory::TEST,
                )?;
                let old_landing = std::mem::replace(&mut head.landing, tiny_landing);
                let err_landing = stage_packed_offsets(&def_lib, head, &[0, 1, 2], def_stream.raw, &mut guard)
                    .unwrap_err()
                    .to_string();
                assert!(err_landing.contains("exceed pinned landing buffer"), "{err_landing}");
                assert!(!guard.armed, "landing overflow failure must not arm LandingDmaGuard");

                // Poison `head.ids`, stage `[0, 7]` into `tiny_landing`, prove the copy is still
                // deferred before drain, then drop armed `guard` (drains stream), immediately
                // clobber and drop `tiny_landing`, resync, and assert exact `[0, 7]` landed.
                let sentinel = bytes_of(&[0xDEAD_BEEFu32, 0xCAFE_BABEu32]).to_vec();
                def_device.run(|| {
                    def_lib.copy_h2d(CuteafdDeviceBuffer { bytes: 8, ..head.ids.buffer }, &sentinel)
                })?;
                stage_packed_offsets(&def_lib, head, &[0, 7], def_stream.raw, &mut guard)?;
                assert!(guard.armed);

                let mut before_drain = [0u8; 8];
                def_device.run(|| {
                    def_lib.copy_d2h_quiescent(
                        &mut before_drain,
                        CuteafdDeviceBuffer { bytes: 8, ..head.ids.buffer },
                    )
                })?;
                assert_eq!(
                    before_drain.as_slice(),
                    sentinel.as_slice(),
                    "deferred-copy fixture must keep head.ids unchanged until stream/event sync"
                );

                drop(guard);
                head.landing.bytes_mut().fill(0xEE);
                head.landing = old_landing; // drops `tiny_landing`
                // SAFETY: `def_stream` is a live fixture stream; resync catches any undrained copy.
                unsafe { def_lib.cuda_stream_synchronize(def_stream.raw)?; }
                let mut after_drain = [0u8; 8];
                def_device.run(|| {
                    def_lib.copy_d2h_quiescent(
                        &mut after_drain,
                        CuteafdDeviceBuffer { bytes: 8, ..head.ids.buffer },
                    )
                })?;
                assert_eq!(after_drain, bytes_of(&[0u32, 7u32]));

                // 3b. Deferred-copy normal completion path: `round.wait(stream)` flushes before
                //     `guard.disarm()` and subsequent host reuse of `head.landing`.
                let sentinel_b = bytes_of(&[0x1122_3344u32, 0x5566_7788u32]).to_vec();
                def_device.run(|| {
                    def_lib.copy_h2d(CuteafdDeviceBuffer { bytes: 8, ..head.ids.buffer }, &sentinel_b)
                })?;
                let mut guard_b = LandingDmaGuard::new(&def_lib, def_stream.raw);
                stage_packed_offsets(&def_lib, head, &[3, 11], def_stream.raw, &mut guard_b)?;
                assert!(guard_b.armed);

                let mut before_wait = [0u8; 8];
                def_device.run(|| {
                    def_lib.copy_d2h_quiescent(
                        &mut before_wait,
                        CuteafdDeviceBuffer { bytes: 8, ..head.ids.buffer },
                    )
                })?;
                assert_eq!(before_wait.as_slice(), sentinel_b.as_slice());

                // SAFETY: `def_stream` is this drafter's live owned stream.
                unsafe { def_drafter.round.borrow_mut().wait(def_stream.raw)?; }
                guard_b.disarm();
                head.landing.bytes_mut()[..8].fill(0xCC);
                // SAFETY: `def_stream` is a live fixture stream; resync catches any undrained copy.
                unsafe { def_lib.cuda_stream_synchronize(def_stream.raw)?; }
                let mut after_wait = [0u8; 8];
                def_device.run(|| {
                    def_lib.copy_d2h_quiescent(
                        &mut after_wait,
                        CuteafdDeviceBuffer { bytes: 8, ..head.ids.buffer },
                    )
                })?;
                assert_eq!(after_wait, bytes_of(&[3u32, 11u32]));
            }

            // 3c. End-to-end `draft_depths` in deferred-copy mode: `stage_packed_offsets` queues
            //     a deferred H2D from `head.landing` to `head.ids`, the next op (`sm_copy_regions`)
            //     errors on the deferred-copy fixture, and `LandingDmaGuard::drop` drains the
            //     deferred copy before returning `Err`. Immediately overwriting `head.landing`
            //     after `Err` must NOT corrupt the offsets that landed in `head.ids`.
            let mut expected_offsets = Vec::with_capacity(seq_count + 1);
            expected_offsets.push(0u32);
            for &d in &depths_a {
                expected_offsets.push(*expected_offsets.last().unwrap() + d as u32);
            }
            let expected_bytes = bytes_of(&expected_offsets).to_vec();
            {
                let slot = def_drafter.workspace.borrow();
                let head = slot.as_ref().unwrap().head()?;
                let poison = vec![0xA5u8; expected_bytes.len()];
                def_device.run(|| {
                    def_lib.copy_h2d(
                        CuteafdDeviceBuffer { bytes: expected_bytes.len(), ..head.ids.buffer },
                        &poison,
                    )
                })?;
            }
            let anchor_rows: Vec<u8> = (0..seq_count)
                .flat_map(|s| {
                    let tok = seqs_a[s].anchor as usize;
                    embed_bytes[tok * hidden * 2..(tok + 1) * hidden * 2].iter().copied()
                })
                .collect();
            let def_err = def_device
                .run(|| def_drafter.draft_depths(&seqs_a, &depths_a, &anchor_rows, make_head(false)))
                .unwrap_err()
                .to_string();
            assert!(
                def_err.contains("SM region copy failed"),
                "expected deferred-copy sm_copy_regions error after stage_packed_offsets, got: {def_err}"
            );
            {
                let mut slot = def_drafter.workspace.borrow_mut();
                let head = slot.as_mut().unwrap().head_mut()?;
                head.landing.bytes_mut().fill(0xCC);
                // SAFETY: `def_stream` is a live fixture stream; resync exposes any undrained copy.
                unsafe { def_lib.cuda_stream_synchronize(def_stream.raw)?; }
                let mut landed = vec![0u8; expected_bytes.len()];
                def_device.run(|| {
                    def_lib.copy_d2h_quiescent(
                        &mut landed,
                        CuteafdDeviceBuffer { bytes: expected_bytes.len(), ..head.ids.buffer },
                    )
                })?;
                assert_eq!(
                    landed, expected_bytes,
                    "deferred-copy drain must transfer untouched packed offsets before landing reuse"
                );
            }

            drop(def_drafter);
            def_fixture.finish_ordered_uploads(&def_lib)?;
            assert_eq!(def_fixture.mapped_bytes(&def_lib)?, 0);
        }

        drop(embed_table);
        drop(drafter);
        fixture.finish_ordered_uploads(&library)?;
        assert_eq!(fixture.mapped_bytes(&library)?, 0);
        Ok(())
    }
}
