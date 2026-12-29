//! Mixed FP8 window / FP4 paged-source attention with private proposal overlays.
use crate::{CuteafdDeviceBuffer, NativeLibrary, V41Kv};
use anyhow::{ensure, Context, Result};
use std::ffi::c_void;
#[repr(C)]
#[derive(Clone, Copy)]
struct RawView {
    values: [*const u8; 4],
    scales: [*const u8; 4],
    window_end: *const u64,
    pages: *const u32,
    source_end: *const u64,
    window_proposal_capacity: u64,
    source_capacity: u64,
    source_proposal_capacity: u64,
    page_stride: u32,
    compressed: u32,
}
const _: [(); 120] = [(); std::mem::size_of::<RawView>()];
pub struct V41SparseSource {
    // Architectural compressed E2M1 values and E4M3 group-16 scales.
    pub values: CuteafdDeviceBuffer,
    pub scales: CuteafdDeviceBuffer,
    pub proposals: CuteafdDeviceBuffer,
    pub proposal_scales: CuteafdDeviceBuffer,
    pub pages: CuteafdDeviceBuffer,
    pub end: CuteafdDeviceBuffer,
    pub capacity: usize,
    pub proposal_capacity: usize,
    pub page_stride: usize,
}
pub struct V41SparseWindow {
    pub values: CuteafdDeviceBuffer,
    pub scales: CuteafdDeviceBuffer,
    pub proposals: CuteafdDeviceBuffer,
    pub proposal_scales: CuteafdDeviceBuffer,
    pub end: CuteafdDeviceBuffer,
    pub proposal_capacity: usize,
    /// Optional device U64 [rows] lower bounds for bounded decoder SWA replay.
    pub replay_begins: Option<CuteafdDeviceBuffer>,
}
type Launch = unsafe extern "C" fn(
    *const u16,
    *const f32,
    *const u64,
    *const i32,
    *mut u16,
    i32,
    i32,
    *const RawView,
    *mut c_void,
) -> i32;
type SplitLaunch = unsafe extern "C" fn(
    *const u16,
    *const f32,
    *const u64,
    *const i32,
    *mut u16,
    i32,
    i32,
    *const RawView,
    *mut c_void,
    *mut f32,
    u64,
    i32,
) -> i32;
type BoundedLaunch = unsafe extern "C" fn(
    *const u16, *const f32, *const u64, *const i32, *mut u16, i32, i32,
    *const RawView, *mut c_void, *const u64, *mut f32, u64, i32,
) -> i32;
type BatchValidate = unsafe extern "C" fn(
    *const u16, *const f32, *const u64, *const i32, *mut u16, i32,
    *const RawView, *const RawView, *const u64, *mut f32, u64, i32, i32,
) -> i32;
type BatchLaunch = unsafe extern "C" fn(
    *const u16, *const f32, *const u64, *const i32, *mut u16, i32,
    *const RawView, *mut c_void, *const u64, *mut f32, i32, i32,
) -> i32;
/// Fixed launch geometry, not validated request descriptors or a cache lease.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct V41SparseBatchRecipe {
    rows: usize,
    compressed: i32,
    aot: bool,
    heads: usize,
}
impl V41SparseBatchRecipe {
    /// Include in captured graph identity alongside exact rows and stable owners.
    pub fn backend_key(&self) -> usize { usize::from(self.aot) | (usize::from(self.heads == 32) << 1) }
}
/// Host-validated row descriptors. They do not own any referenced allocations.
pub struct V41SparseBatch {
    views: Vec<RawView>,
    recipe: V41SparseBatchRecipe,
}
impl V41SparseBatch {
    /// Include in captured graph identity: device descriptors may change their
    /// alignment/format eligibility between replays without changing shape.
    pub fn backend_key(&self) -> usize { self.recipe.backend_key() }
    pub fn bytes(&self) -> &[u8] {
        // repr(C), 120 bytes with no padding, all fields initialized by checked_view.
        unsafe { std::slice::from_raw_parts(self.views.as_ptr().cast(), self.views.len() * 120) }
    }
}
#[repr(C)]
struct SparsePrefill {
    sink: *const f32,
    metadata: *const u64,
    selected: *const i32,
    view: *const RawView,
    begins: *const u64,
    attention: *mut u16,
    projection_input: *mut u16,
}
const _: [(); 56] = [(); std::mem::size_of::<SparsePrefill>()];
type GroupedLaunch = unsafe extern "C" fn(*const SparsePrefill, *mut c_void, *const u16,
    *const f32, *const u8, *const u8, *mut c_void, u64, *const f32, *mut u16, i32, *mut c_void) -> i32;

/// Fused single-pass producer. The projection queues attention (writing both
/// BF16 planes) and grouped WO-A on one stream.
pub struct V41GroupedPrefill<'a> {
    library: &'a NativeLibrary,
    launch: GroupedLaunch,
    query: CuteafdDeviceBuffer,
    rows: usize,
    view: RawView,
    inputs: SparsePrefill,
}
impl V41GroupedPrefill<'_> {
    /// # Safety
    /// The validated attention inputs and all projection buffers remain live
    /// for this stream and graph. Both BF16 planes, scratch and output are
    /// exclusive and disjoint from one another and all inputs.
    pub unsafe fn project(&self, plan: &crate::V41Fp8Plan<'_>,
        projection_input: CuteafdDeviceBuffer, frequencies: CuteafdDeviceBuffer,
        weight: CuteafdDeviceBuffer, scales: CuteafdDeviceBuffer, scratch: CuteafdDeviceBuffer,
        alpha: CuteafdDeviceBuffer, output: CuteafdDeviceBuffer, rows: u32, stream: *mut c_void) -> Result<()> {
        let (kernel, offset) = plan.select(rows)?;
        let info = kernel.info();
        ensure!(std::ptr::eq(self.library, kernel._library) && self.rows == rows as usize
            && (info.input_dim, info.output_dim) == (32768, 8192), "grouped prefill plan mismatch");
        let scratch = plan.scratch_slice(scratch, kernel, *offset)?;
        let scale_bytes = usize::try_from(info.packed_weight_scale_bytes)?;
        // WO-A stores eight independent FP8 projections from 4096 to 1024 channels.
        let groups = super::v41_fp8::groups(info.input_dim, info.output_dim);
        let weight_bytes = usize::try_from(u64::from(info.input_dim) * u64::from(info.output_dim) / groups)?;
        for (b, n) in [(projection_input,self.rows*65536), (frequencies,self.rows*256),
            (weight,weight_bytes), (scales,scale_bytes),
            (alpha,4), (output,self.rows*16384), (scratch,usize::try_from(info.scratch_bytes)?)] {
            ensure!(b.device_id == self.query.device_id && !b.ptr.is_null() && b.bytes >= n,
                "invalid grouped prefill projection buffer");
        }
        let inputs = SparsePrefill { view: &self.view, projection_input: projection_input.ptr.cast(), ..self.inputs };
        // SAFETY: the native call consumes the host descriptor by value before returning.
        let status = unsafe { (self.launch)(&inputs, kernel.handle.as_ptr(), self.query.ptr.cast(),
            frequencies.ptr.cast(), weight.ptr.cast(), scales.ptr.cast(), scratch.ptr, scratch.bytes as u64,
            alpha.ptr.cast(), output.ptr.cast(), rows as i32, stream) };
        crate::cuda_status_to_result("grouped prefill projection", status)
    }
}

pub struct V41SparseAttention<'a> {
    _library: &'a NativeLibrary,
    heads: usize,
    grouped: Option<GroupedLaunch>,
    launch: Option<Launch>,
    split_launch: Option<SplitLaunch>,
    bounded_launch: Option<BoundedLaunch>,
    batch_validate: Option<BatchValidate>,
    batch_launch: Option<BatchLaunch>,
    batch_aot_launch: Option<BatchLaunch>,
}
impl NativeLibrary {
    pub fn v41_sparse_attention(&self) -> Result<V41SparseAttention<'_>> {
        let initialize = unsafe {
            *self
                .lib
                .get::<unsafe extern "C" fn() -> i32>(b"cuteafd_v41_sparse_attention_initialize")?
        };
        let status = unsafe { initialize() };
        ensure!(
            status == 0,
            "sparse attention initialization status {status}"
        );
        Ok(V41SparseAttention {
            _library: self,
            heads: 64,
            // SAFETY: the single-pass symbol requires both BF16 destinations.
            // Libraries built without V4.1 FP8 AOT omit it and fall back cleanly.
            grouped: unsafe { self.lib.get(b"cuteafd_v41_grouped_prefill").ok().map(|symbol| *symbol) },
            launch: Some(unsafe { *self.lib.get(b"cuteafd_v41_sparse_attention")? }),
            split_launch: Some(unsafe { *self.lib.get(b"cuteafd_v41_sparse_attention_split")? }),
            batch_validate: unsafe { self.lib.get(b"cuteafd_v41_sparse_attention_batch_validate").ok().map(|symbol| *symbol) },
            batch_launch: unsafe { self.lib.get(b"cuteafd_v41_sparse_attention_batch").ok().map(|symbol| *symbol) },
            batch_aot_launch: unsafe { self.lib.get(b"cuteafd_v41_sparse_attention_batch_aot").ok().map(|symbol| *symbol) },
            bounded_launch: unsafe { self.lib.get(b"cuteafd_v41_sparse_attention_bounded").ok().map(|symbol| *symbol) },
        })
    }
    /// Prepare compact local-head attention on the current device before capture.
    /// Single-request launches require replay_begins (zeros allow the full window).
    pub fn v41_sparse_attention_heads32(&self) -> Result<V41SparseAttention<'_>> {
        let initialize = unsafe {
            *self.lib.get::<unsafe extern "C" fn() -> i32>(b"cuteafd_v41_sparse_attention_heads32_initialize")?
        };
        ensure!(unsafe { initialize() } == 0, "compact sparse attention initialization failed");
        Ok(V41SparseAttention {
            _library: self,
            heads: 32,
            grouped: None,
            launch: None,
            split_launch: None,
            bounded_launch: Some(unsafe { *self.lib.get(b"cuteafd_v41_sparse_attention_heads32_bounded")? }),
            batch_validate: Some(unsafe { *self.lib.get(b"cuteafd_v41_sparse_attention_heads32_batch_validate")? }),
            batch_launch: Some(unsafe { *self.lib.get(b"cuteafd_v41_sparse_attention_heads32_batch")? }),
            batch_aot_launch: unsafe { self.lib.get(b"cuteafd_v41_sparse_attention_heads32_batch_aot").ok().map(|symbol| *symbol) },
        })
    }

}
fn planned_backend(plan: cuteafd_core::coordinator_programs::AttentionReductionPlan,
    rows: usize, heads: usize, compressed: bool, aot_available: bool, aligned: bool) -> Result<bool> {
    ensure!((1..=plan.capacity_rows()).contains(&rows), "sparse rows exceed admitted execution capacity");
    let recipe = plan.sparse_recipe(compressed);
    let aot = recipe.backend == cuteafd_core::coordinator_programs::SparseAttentionBackend::NativeBf16Aot;
    ensure!(!aot || (aot_available && aligned),
        "V4.1 admitted BF16 AOT attention shape rows={rows} heads={heads} requires an aligned view and loaded AOT kernel; refusing backend switch");
    Ok(aot)
}

impl V41SparseAttention<'_> {
    pub fn supports_grouped_prefill(&self) -> bool { self.grouped.is_some() }

    pub fn grouped_prefill(&self, query: CuteafdDeviceBuffer, sink: CuteafdDeviceBuffer,
        metadata: CuteafdDeviceBuffer, selected: CuteafdDeviceBuffer, window: &V41SparseWindow,
        source: &V41SparseSource, output: CuteafdDeviceBuffer, rows: usize) -> Result<V41GroupedPrefill<'_>> {
        ensure!(self.heads == 64 && rows > cuteafd_core::V41_VOCAB_ROWS, "invalid grouped prefill");
        let view = Self::checked_view(query, sink, metadata, Some(selected), window, Some(source), output, rows, 0, self.heads)?;
        if let Some(b) = window.replay_begins {
            ensure!(!b.ptr.is_null() && b.device_id == query.device_id && b.bytes >= rows*8, "invalid replay bounds");
        }
        Ok(V41GroupedPrefill { library: self._library, launch: self.grouped.context("grouped prefill kernel absent")?,
            query, rows, view, inputs: SparsePrefill { sink: sink.ptr.cast(), metadata: metadata.ptr.cast(),
                selected: selected.ptr.cast(), view: std::ptr::null(),
                begins: window.replay_begins.map_or(std::ptr::null(), |b| b.ptr.cast()),
                attention: output.ptr.cast(), projection_input: std::ptr::null_mut() } })
    }

    pub fn heads(&self) -> usize { self.heads }

    /// Required split workspace for this prepared local-head geometry.
    pub fn scratch_bytes(&self, rows: usize, parts: usize) -> Result<usize> {
        Self::scratch_bytes_for_heads(rows, parts, self.heads)
    }

    /// Compatibility helper for the original 64-head path.
    pub fn split_scratch_bytes(rows: usize, parts: usize) -> Result<usize> {
        Self::scratch_bytes_for_heads(rows, parts, 64)
    }

    fn scratch_bytes_for_heads(rows: usize, parts: usize, heads: usize) -> Result<usize> {
        ensure!(heads == 32 || heads == 64, "invalid sparse attention head count");
        ensure!(
            (1..=4096).contains(&rows) && (1..=10).contains(&parts),
            "invalid sparse attention split shape"
        );
        Ok(rows * parts * heads * 514 * 4)
    }

    fn checked_view(
        query: CuteafdDeviceBuffer, sink: CuteafdDeviceBuffer, metadata: CuteafdDeviceBuffer,
        selected: Option<CuteafdDeviceBuffer>, window: &V41SparseWindow,
        source: Option<&V41SparseSource>, output: CuteafdDeviceBuffer,
        rows: usize, window_width: usize, heads: usize,
    ) -> Result<RawView> {
        ensure!(
            (1..=4096).contains(&rows) && window_width <= 128 && (heads == 32 || heads == 64),
            "invalid sparse attention shape"
        );
        ensure!(
            (1..=4096).contains(&window.proposal_capacity),
            "invalid window proposal capacity"
        );
        ensure!(
            source.is_some() == selected.is_some(),
            "source and selection must be paired"
        );
        let check = |b: CuteafdDeviceBuffer, n: usize| -> Result<()> {
            ensure!(
                !b.ptr.is_null() && b.bytes >= n && b.device_id == query.device_id,
                "sparse attention buffer is null, undersized or on another device"
            );
            Ok(())
        };
        for (b, n) in [
            (query, rows * heads * 1024),
            (sink, heads * 4),
            (metadata, rows * 80),
            (output, rows * heads * 1024),
            (window.values, 128 * 512),
            (window.scales, 128 * 16),
            (window.end, 8),
            (window.proposals, window.proposal_capacity * 512),
            (window.proposal_scales, window.proposal_capacity * 16),
        ] {
            check(b, n)?;
        }
        let mut view = RawView {
            values: [
                window.values.ptr.cast(),
                window.proposals.ptr.cast(),
                std::ptr::null(),
                std::ptr::null(),
            ],
            scales: [
                window.scales.ptr.cast(),
                window.proposal_scales.ptr.cast(),
                std::ptr::null(),
                std::ptr::null(),
            ],
            window_end: window.end.ptr.cast(),
            pages: std::ptr::null(),
            source_end: std::ptr::null(),
            window_proposal_capacity: window.proposal_capacity as u64,
            source_capacity: 0,
            source_proposal_capacity: 0,
            page_stride: 0,
            compressed: 0,
        };
        if let Some(s) = source {
            ensure!(
                (1..=67108864).contains(&s.capacity)
                    && (1..=4096).contains(&s.proposal_capacity)
                    && (1..=4096).contains(&s.page_stride),
                "invalid sparse source shape"
            );
            for (b, n) in [
                (s.values, s.capacity * V41Kv::COMPRESSED_VALUE_BYTES),
                (s.scales, s.capacity * V41Kv::COMPRESSED_SCALE_BYTES),
                (s.proposals, s.proposal_capacity * V41Kv::COMPRESSED_VALUE_BYTES),
                (s.proposal_scales, s.proposal_capacity * V41Kv::COMPRESSED_SCALE_BYTES),
                (s.pages, s.page_stride * 4),
                (s.end, 8),
                (
                    selected.expect("checked paired source selection"),
                    rows * 2048,
                ),
            ] {
                check(b, n)?;
            }
            view.values[2] = s.values.ptr.cast();
            view.values[3] = s.proposals.ptr.cast();
            view.scales[2] = s.scales.ptr.cast();
            view.scales[3] = s.proposal_scales.ptr.cast();
            view.pages = s.pages.ptr.cast();
            view.source_end = s.end.ptr.cast();
            view.source_capacity = s.capacity as u64;
            view.source_proposal_capacity = s.proposal_capacity as u64;
            view.page_stride = s.page_stride as u32;
            view.compressed = 2;
        }
        Ok(view)
    }
    pub fn supports_batch(&self) -> bool {
        self.batch_validate.is_some() && self.batch_launch.is_some()
    }
    pub fn batch_descriptor_bytes(rows: usize) -> Result<usize> {
        ensure!((1..=cuteafd_core::V41_VOCAB_ROWS).contains(&rows), "invalid sparse batch rows");
        Ok(rows * 120)
    }
    /// Resolve required symbols at load, before any graph capture or readiness.
    pub fn validate_plan(&self, plan: cuteafd_core::coordinator_programs::AttentionReductionPlan,
        buffers: &[CuteafdDeviceBuffer]) -> Result<()> {
        ensure!(plan.capacity_rows() <= cuteafd_core::V41_VOCAB_ROWS && self.supports_batch()
            && self.batch_aot_launch.is_some(),
            "V4.1 attention plan rows={} capacity={} heads={} requires BF16 AOT ten-part and native FP32 two-part batch kernels",
            plan.rows(), plan.capacity_rows(), self.heads);
        for buffer in buffers {
            ensure!(!buffer.ptr.is_null() && buffer.ptr as usize % 16 == 0,
                "V4.1 attention plan rows={} capacity={} heads={}: {}-byte workspace on GPU {} is not 16-byte aligned",
                plan.rows(), plan.capacity_rows(), self.heads, buffer.bytes, buffer.device_id);
        }
        Ok(())
    }

    /// Validate the complete batch before descriptor upload and EVERY graph replay.
    /// Host descriptor preparation does not read device memory or enqueue work.
    pub fn prepare_batch(
        &self, query: CuteafdDeviceBuffer, sink: CuteafdDeviceBuffer,
        metadata: CuteafdDeviceBuffer, selected: Option<CuteafdDeviceBuffer>,
        requests: &[(&V41SparseWindow, Option<&V41SparseSource>, usize)],
        output: CuteafdDeviceBuffer, descriptors: CuteafdDeviceBuffer,
        bounds: CuteafdDeviceBuffer, scratch: CuteafdDeviceBuffer,
    ) -> Result<V41SparseBatch> {
        self.prepare_batch_inner(query, sink, metadata, selected, requests, output, descriptors,
            bounds, scratch, None)
    }
    pub fn prepare_batch_planned(
        &self, query: CuteafdDeviceBuffer, sink: CuteafdDeviceBuffer,
        metadata: CuteafdDeviceBuffer, selected: Option<CuteafdDeviceBuffer>,
        requests: &[(&V41SparseWindow, Option<&V41SparseSource>, usize)],
        output: CuteafdDeviceBuffer, descriptors: CuteafdDeviceBuffer,
        bounds: CuteafdDeviceBuffer, scratch: CuteafdDeviceBuffer,
        plan: cuteafd_core::coordinator_programs::AttentionReductionPlan,
    ) -> Result<V41SparseBatch> {
        self.prepare_batch_inner(query, sink, metadata, selected, requests, output, descriptors,
            bounds, scratch, Some(plan))
    }
    fn prepare_batch_inner(
        &self, query: CuteafdDeviceBuffer, sink: CuteafdDeviceBuffer,
        metadata: CuteafdDeviceBuffer, selected: Option<CuteafdDeviceBuffer>,
        requests: &[(&V41SparseWindow, Option<&V41SparseSource>, usize)],
        output: CuteafdDeviceBuffer, descriptors: CuteafdDeviceBuffer,
        bounds: CuteafdDeviceBuffer, scratch: CuteafdDeviceBuffer,
        plan: Option<cuteafd_core::coordinator_programs::AttentionReductionPlan>,
    ) -> Result<V41SparseBatch> {
        ensure!(!requests.is_empty() && requests.len() <= cuteafd_core::V41_MAX_REQUESTS, "invalid sparse batch requests");
        let limit = plan.map_or(16, |p| p.capacity_rows());
        ensure!(requests.iter().all(|(_, _, n)| (1..=limit).contains(n)), "sparse batch requires split rows");
        let rows: usize = requests.iter().map(|(_, _, n)| n).sum();
        let descriptor_bytes = Self::batch_descriptor_bytes(rows)?;
        let compressed = if selected.is_some() { 2 } else { 0 };
        let parts = if compressed != 0 { 10 } else { 2 };
        for (buffer, bytes) in [(descriptors, descriptor_bytes), (bounds, rows * 8),
            (scratch, self.scratch_bytes(rows, parts)?)] {
            ensure!(!buffer.ptr.is_null() && buffer.bytes >= bytes && buffer.device_id == query.device_id,
                "sparse batch buffer is null, undersized or on another device");
        }
        let mut views = Vec::with_capacity(rows);
        for &(window, source, count) in requests {
            let view = Self::checked_view(query, sink, metadata, selected, window, source, output, rows, 0, self.heads)?;
            views.extend(std::iter::repeat(view).take(count));
        }
        let validate = self.batch_validate.context("native library lacks sparse batch validation")?;
        let status = unsafe { validate(query.ptr.cast(), sink.ptr.cast(), metadata.ptr.cast(),
            selected.map_or(std::ptr::null(), |b| b.ptr.cast()), output.ptr.cast(), rows as i32,
            views.as_ptr(), descriptors.ptr.cast(), bounds.ptr.cast(), scratch.ptr.cast(),
            scratch.bytes as u64, parts as i32, compressed) };
        crate::cuda_status_to_result("native sparse batch validation", status)?;
        let aligned = scratch.ptr as usize % 16 == 0
            && views.iter().all(|view| view.values.iter().chain(view.scales.iter())
                .all(|pointer| *pointer as usize % 16 == 0));
        let aot = if let Some(plan) = plan {
            let recipe = plan.sparse_recipe(compressed != 0);
            ensure!(parts == recipe.parts, "sparse attention plan split differs");
            planned_backend(plan, rows, self.heads, compressed != 0, self.batch_aot_launch.is_some(), aligned)?
        } else { self.batch_aot_launch.is_some() && compressed == 2 && aligned };
        Ok(V41SparseBatch { views, recipe: V41SparseBatchRecipe { rows, compressed, aot, heads: self.heads } })
    }

    /// Describe a startup graph without constructing request descriptors or leases.
    /// `aligned` describes the eventual bound KV planes as well as split scratch;
    /// every replay must still use prepare_batch_planned to validate real requests.
    pub fn startup_batch_recipe(
        &self, plan: cuteafd_core::coordinator_programs::AttentionReductionPlan,
        rows: usize, compressed: bool, aligned: bool,
    ) -> Result<V41SparseBatchRecipe> {
        let aot = planned_backend(plan, rows, self.heads, compressed,
            self.batch_aot_launch.is_some(), aligned)?;
        ensure!(if aot { self.batch_aot_launch.is_some() } else { self.batch_launch.is_some() },
            "native library lacks selected sparse batch attention");
        Ok(V41SparseBatchRecipe { rows, compressed: if compressed { 2 } else { 0 }, aot, heads: self.heads })
    }
    /// # Safety
    /// All buffers and dimensions must match prepare_batch; upload batch.bytes()
    /// to descriptors on this stream first. Hold every referenced allocation live
    /// and immutable through completion/replay. Revalidate current descriptors
    /// and bindings on EVERY graph replay; the graph does not validate for you.
    pub unsafe fn launch_batch(
        &self, batch: &V41SparseBatch, query: CuteafdDeviceBuffer, sink: CuteafdDeviceBuffer,
        metadata: CuteafdDeviceBuffer, selected: Option<CuteafdDeviceBuffer>,
        output: CuteafdDeviceBuffer, descriptors: CuteafdDeviceBuffer,
        bounds: CuteafdDeviceBuffer, scratch: CuteafdDeviceBuffer, stream: *mut c_void,
    ) -> Result<()> {
        // SAFETY: the caller uploaded the validated descriptors and retains their owners.
        unsafe { self.launch_batch_recipe(&batch.recipe, query, sink, metadata, selected,
            output, descriptors, bounds, scratch, stream) }
    }

    /// Record the same launch as launch_batch without executing a synthetic request.
    /// # Safety
    /// `stream` must be in capture mode; never call this to execute uninitialized
    /// descriptor storage. All planes must have the recipe's capacity/device and
    /// remain alive through graph destruction. Before EVERY replay, validate live
    /// requests with prepare_batch_planned, require matching recipe/backend, and
    /// upload descriptors, bounds, metadata and selections outside the graph.
    pub unsafe fn record_startup_batch(
        &self, recipe: &V41SparseBatchRecipe, query: CuteafdDeviceBuffer, sink: CuteafdDeviceBuffer,
        metadata: CuteafdDeviceBuffer, selected: Option<CuteafdDeviceBuffer>,
        output: CuteafdDeviceBuffer, descriptors: CuteafdDeviceBuffer,
        bounds: CuteafdDeviceBuffer, scratch: CuteafdDeviceBuffer, stream: *mut c_void,
    ) -> Result<()> {
        // SAFETY: the caller guarantees capture-only recording and stable device planes.
        unsafe { self.launch_batch_recipe(recipe, query, sink, metadata, selected,
            output, descriptors, bounds, scratch, stream) }
    }

    unsafe fn launch_batch_recipe(
        &self, recipe: &V41SparseBatchRecipe, query: CuteafdDeviceBuffer, sink: CuteafdDeviceBuffer,
        metadata: CuteafdDeviceBuffer, selected: Option<CuteafdDeviceBuffer>,
        output: CuteafdDeviceBuffer, descriptors: CuteafdDeviceBuffer,
        bounds: CuteafdDeviceBuffer, scratch: CuteafdDeviceBuffer, stream: *mut c_void,
    ) -> Result<()> {
        // SAFETY: both entry points require live stable planes and correctly ordered uploads or capture.
        unsafe { dispatch_batch_recipe(self.heads, self.batch_launch, self.batch_aot_launch, recipe,
            query, sink, metadata, selected, output, descriptors, bounds, scratch, stream) }
    }

    /// # Safety
    /// Rotated BF16 queries [rows,heads(),512], finite FP32 sinks [heads()], U64 metadata
    /// [rows,10] and optional I32 source IDs [rows,512] follow the native header.
    /// FP8 window and FP4 source KV dequantize to finite BF16. Caller binds every row to one request's
    /// live window/source leases and proposal snapshots; causal source lengths
    /// and unique IDs are correct. Inputs remain immutable on the initialized
    /// stream device through completion/replay, with disjoint BF16 output.
    /// Width zero derives each query's own causal window length, keeping its
    /// softmax tiles independent of other rows in the launch. Optional
    /// split scratch is disjoint from all inputs/output and remains live through
    /// replay; partitions alter softmax rounding and require separate qualification.
    pub unsafe fn launch(
        &self,
        query: CuteafdDeviceBuffer,
        sink: CuteafdDeviceBuffer,
        metadata: CuteafdDeviceBuffer,
        selected: Option<CuteafdDeviceBuffer>,
        window: &V41SparseWindow,
        source: Option<&V41SparseSource>,
        output: CuteafdDeviceBuffer,
        rows: usize,
        window_width: usize,
        split: Option<(CuteafdDeviceBuffer, usize)>,
        stream: *mut c_void,
    ) -> Result<()> {
        let view = Self::checked_view(query, sink, metadata, selected, window, source, output, rows, window_width, self.heads)?;
        let check = |b: CuteafdDeviceBuffer, n: usize| -> Result<()> {
            ensure!(!b.ptr.is_null() && b.bytes >= n && b.device_id == query.device_id,
                "sparse attention buffer is null, undersized or on another device");
            Ok(())
        };
        let status = if let Some(bounds) = window.replay_begins {
            check(bounds, rows * 8)?;
            let launch = self.bounded_launch.context("native library lacks bounded decoder attention")?;
            let (partial, bytes, parts) = if let Some((scratch, parts)) = split {
                check(scratch, self.scratch_bytes(rows, parts)?)?;
                (scratch.ptr.cast(), scratch.bytes as u64, parts as i32)
            } else {
                (std::ptr::null_mut(), 0, 1)
            };
            unsafe {
                launch(query.ptr.cast(), sink.ptr.cast(), metadata.ptr.cast(),
                    selected.map_or(std::ptr::null(), |b| b.ptr.cast()), output.ptr.cast(),
                    rows as i32, window_width as i32, &view, stream, bounds.ptr.cast(),
                    partial, bytes, parts)
            }
        } else if let Some((scratch, parts)) = split {
            check(scratch, self.scratch_bytes(rows, parts)?)?;
            unsafe {
                (self.split_launch.context("compact attention requires replay bounds")?)(
                    query.ptr.cast(),
                    sink.ptr.cast(),
                    metadata.ptr.cast(),
                    selected.map_or(std::ptr::null(), |b| b.ptr.cast()),
                    output.ptr.cast(),
                    rows as i32,
                    window_width as i32,
                    &view,
                    stream,
                    scratch.ptr.cast(),
                    scratch.bytes as u64,
                    parts as i32,
                )
            }
        } else {
            unsafe {
                (self.launch.context("compact attention requires replay bounds")?)(
                    query.ptr.cast(),
                    sink.ptr.cast(),
                    metadata.ptr.cast(),
                    selected.map_or(std::ptr::null(), |b| b.ptr.cast()),
                    output.ptr.cast(),
                    rows as i32,
                    window_width as i32,
                    &view,
                    stream,
                )
            }
        };
        crate::cuda_status_to_result("native sparse attention", status)?;
        Ok(())
    }
}

unsafe fn dispatch_batch_recipe(
    heads: usize, native: Option<BatchLaunch>, aot: Option<BatchLaunch>,
    recipe: &V41SparseBatchRecipe, query: CuteafdDeviceBuffer, sink: CuteafdDeviceBuffer,
    metadata: CuteafdDeviceBuffer, selected: Option<CuteafdDeviceBuffer>,
    output: CuteafdDeviceBuffer, descriptors: CuteafdDeviceBuffer,
    bounds: CuteafdDeviceBuffer, scratch: CuteafdDeviceBuffer, stream: *mut c_void,
) -> Result<()> {
    ensure!(recipe.heads == heads, "sparse batch head geometry differs from prepared kernel");
    ensure!(selected.is_some() == (recipe.compressed != 0), "sparse batch selection differs from recipe");
    let launch = if recipe.aot { aot } else { native }
        .context("native library lacks selected sparse batch attention")?;
    // SAFETY: the enclosing launch/capture API requires stable, correctly sized planes.
    let status = unsafe { launch(query.ptr.cast(), sink.ptr.cast(), metadata.ptr.cast(),
        selected.map_or(std::ptr::null(), |b| b.ptr.cast()), output.ptr.cast(), recipe.rows as i32,
        descriptors.ptr.cast(), stream, bounds.ptr.cast(), scratch.ptr.cast(),
        if recipe.compressed != 0 { 10 } else { 2 }, recipe.compressed) };
    crate::cuda_status_to_result("native sparse batch", status)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn buffer(bytes: usize) -> CuteafdDeviceBuffer {
        CuteafdDeviceBuffer { ptr: 0x1000usize as *mut c_void, bytes, device_id: 0, flags: 0 }
    }

    thread_local! {
        static BATCH_CALLS: std::cell::RefCell<Vec<Vec<usize>>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    unsafe extern "C" fn record_batch(
        query: *const u16, sink: *const f32, metadata: *const u64, selected: *const i32,
        output: *mut u16, rows: i32, descriptors: *const RawView, stream: *mut c_void,
        bounds: *const u64, scratch: *mut f32, parts: i32, compressed: i32,
    ) -> i32 {
        BATCH_CALLS.with(|calls| calls.borrow_mut().push(vec![query as usize, sink as usize,
            metadata as usize, selected as usize, output as usize, rows as usize,
            descriptors as usize, stream as usize, bounds as usize, scratch as usize,
            parts as usize, compressed as usize]));
        0
    }
    #[test]
    fn startup_and_validated_batch_share_exact_native_dispatch() -> Result<()> {
        for heads in [32, 64] { for rows in 1..=64 { for compressed in [0, 2] {
            let recipe = V41SparseBatchRecipe { rows, compressed, aot: compressed == 2, heads };
            // No descriptors are dereferenced: startup records stable device pointers only.
            let batch = V41SparseBatch { views: Vec::new(), recipe };
            let selected = (compressed != 0).then(|| buffer(rows * 2048));
            BATCH_CALLS.with(|calls| calls.borrow_mut().clear());
            for same_recipe in [&recipe, &batch.recipe] {
                // SAFETY: the mock records arguments only; it never accesses device storage.
                unsafe { dispatch_batch_recipe(heads, Some(record_batch), Some(record_batch), same_recipe,
                    buffer(rows * heads * 1024), buffer(heads * 4), buffer(rows * 80), selected,
                    buffer(rows * heads * 1024), buffer(rows * 120), buffer(rows * 8),
                    buffer(rows * 10 * heads * 514 * 4), std::ptr::null_mut())?; }
            }
            BATCH_CALLS.with(|calls| {
                let calls = calls.borrow();
                assert_eq!(calls.len(), 2);
                assert_eq!(calls[0], calls[1]);
                assert_eq!(calls[0][5], rows);
                assert_eq!(calls[0][10], if compressed == 0 { 2 } else { 10 });
                assert_eq!(calls[0][11], compressed as usize);
            });
            // Backend/geometry failures must not silently choose another kernel.
            // SAFETY: every selected mock only records arguments.
            unsafe {
                assert!(dispatch_batch_recipe(96, Some(record_batch), Some(record_batch), &recipe,
                    buffer(1), buffer(1), buffer(1), selected, buffer(1), buffer(1), buffer(1), buffer(1),
                    std::ptr::null_mut()).is_err());
                assert!(dispatch_batch_recipe(heads, None, None, &recipe,
                    buffer(1), buffer(1), buffer(1), selected, buffer(1), buffer(1), buffer(1), buffer(1),
                    std::ptr::null_mut()).is_err());
            }
        }}}
        Ok(())
    }

    #[test]
    fn planned_backend_never_changes_with_live_width_or_request_packing() -> Result<()> {
        use cuteafd_core::coordinator_programs::AttentionReductionPlan;
        for plan_rows in 1..=64 {
            let plan = AttentionReductionPlan::new(64, Some(5), Some(plan_rows))?;
            for heads in [32, 64] {
                for rows in 1..=64 {
                    assert!(planned_backend(plan, rows, heads, true, true, true)?);
                    assert!(!planned_backend(plan, rows, heads, false, true, true)?);
                    assert!(planned_backend(plan, rows, heads, true, false, true).is_err());
                    assert!(planned_backend(plan, rows, heads, true, true, false).is_err());
                    // Unequal request packing preserves every plane's alignment.
                    for stride in [512, 16, 256, 32, heads*1024] {
                        assert_eq!((0x1000 + rows*stride) % 16, 0);
                    }
                    assert_eq!((0x1000 + rows*120) % 8, 0);
                }
            }
            assert!(planned_backend(plan, 0, 64, true, true, true).is_err());
            assert!(planned_backend(plan, 65, 64, true, true, true).is_err());
        }
        Ok(())
    }

    #[test]
    fn compact_geometry_validates_exact_extents_and_device_ownership() {
        let window = V41SparseWindow {
            values: buffer(128*512), scales: buffer(128*16),
            proposals: buffer(512), proposal_scales: buffer(16), end: buffer(8),
            proposal_capacity: 1, replay_begins: None,
        };
        let check = |query, sink, output, heads| {
            V41SparseAttention::checked_view(query, sink, buffer(80), None,
                &window, None, output, 1, 0, heads)
        };
        assert!(check(buffer(32768), buffer(128), buffer(32768), 32).is_ok());
        assert!(check(buffer(32768), buffer(128), buffer(32768), 64).is_err());
        assert!(check(buffer(32767), buffer(128), buffer(32768), 32).is_err());
        assert!(check(buffer(32768), buffer(127), buffer(32768), 32).is_err());
        assert!(check(buffer(32768), buffer(128), buffer(32767), 32).is_err());
        let mut other_device = buffer(32768);
        other_device.device_id = 1;
        assert!(check(buffer(32768), buffer(128), other_device, 32).is_err());
        assert!(check(buffer(65536), buffer(256), buffer(65536), 64).is_ok());
        assert!(check(buffer(65536), buffer(256), buffer(65536), 16).is_err());
    }

    #[test]
    fn scratch_and_graph_identity_distinguish_local_heads() -> Result<()> {
        for rows in [1, 16, 64, 4096] {
            let full = V41SparseAttention::split_scratch_bytes(rows, 10)?;
            assert_eq!(V41SparseAttention::scratch_bytes_for_heads(rows, 10, 32)?, full/2);
        }
        assert!(V41SparseAttention::scratch_bytes_for_heads(4097, 10, 32).is_err());
        assert!(V41SparseAttention::scratch_bytes_for_heads(64, 11, 32).is_err());
        let mut keys = Vec::new();
        for heads in [64, 32] { for aot in [false, true] {
            let recipe = V41SparseBatchRecipe { rows: 1, compressed: 2, aot, heads };
            let batch = V41SparseBatch { views: Vec::new(), recipe };
            assert_eq!(batch.backend_key(), recipe.backend_key());
            keys.push(batch.backend_key());
        }}
        assert_eq!(keys, [0, 1, 2, 3]);
        Ok(())
    }
}
