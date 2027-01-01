//! Reusable backbone execution storage; request caches and index selections live outside the lane.
use crate::families::deepseek_v41::v41_core_matrix::Step;
use crate::families::deepseek_v41::v41_attention_binding::QueryBinding;
use crate::families::deepseek_v41::v41_attention_output::{AttentionOutputWave, AttentionOutputWeights};
use crate::families::deepseek_v41::v41_attention_query::{AttentionQueryOutput, AttentionQueryWave, AttentionQueryWeights};
use crate::families::deepseek_v41::v41_backbone_hc::BackboneHcWeights;
use crate::families::deepseek_v41::v41_backbone_router::{BackboneRouterWave, BackboneRouterWeights, ExpertRow};
use crate::families::deepseek_v41::v41_backbone_shared::{BackboneSharedWave, BackboneSharedWeights, SharedOutput};
use crate::families::deepseek_v41::v41_block::{BackboneBlockWave, BlockOutput, FfnInput, PreparedBlockInput};
use crate::families::deepseek_v41::v41_engram::{layer::EngramGate, EngramDeviceView};
use crate::families::deepseek_v41::v41_experts::coordinator::{NativeFfnOutput, NativeTp4Wave};
use crate::families::deepseek_v41::v41_index_selection::IndexSelectionOutput;
use crate::families::deepseek_v41::v41_sparse_attention::{
    AttentionRequest, SparseAttentionStorage, SparseAttentionWave, dual::{DualAttentionStorage, DualAttentionWave},
};
use std::rc::Rc;
use crate::families::deepseek_v41::v41_target_embedding::TargetEmbedding;
use anyhow::{ensure, Context, Result};
use crate::families::deepseek_v41::v41_backbone_cache::CachePlacement;
use crate::shared::draft::clock::LayerClock;
use crate::shared::memory::device::{Device, DeviceOwner};
mod placement;
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::OfficialV41Catalog;

struct LayerWeights<'a> {
    hc: BackboneHcWeights<'a>,
    query: AttentionQueryWeights<'a>,
    projection: AttentionOutputWeights<'a>,
    shared: Option<BackboneSharedWeights<'a>>,
    router: BackboneRouterWeights<'a>,
}

/// All 40 layers' mHC, query, output, shared-expert and router weights. This
/// excludes window/compressor/index weights, engram, vision and dSpark.
pub struct BackboneLaneWeights<'a> {
    library: &'a NativeLibrary,
    layers: Vec<DeviceOwner<'a, LayerWeights<'a>>>,
    placement: Option<CachePlacement>,
    split_query_b: bool,
    split_output_b: bool,
}
impl<'a> BackboneLaneWeights<'a> {
    /// Every layer's router writes the rows that experts of `format` read.
    pub fn check_expert_rows(&self, format: crate::families::deepseek_v41::v41_experts::ExpertFormat) -> Result<()> {
        self.layers.iter().try_for_each(|layer|
            crate::families::deepseek_v41::v41_experts::check_router_rows(layer.router.request_nvfp4(), format.is_nvfp4()))
    }
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        for layer in &self.layers {
            layer.hc.inventory(inventory)?;
            layer.query.inventory(inventory)?;
            layer.projection.inventory(inventory)?;
            if let Some(shared) = &layer.shared { shared.inventory(inventory)?; }
            layer.router.inventory(inventory)?;
        }
        Ok(())
    }
    fn layer_bytes(
        library: &NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer: usize,
    ) -> Result<[usize; 5]> {
        Self::layer_bytes_with_split(library,catalog,layer,false,false)
    }
    fn layer_bytes_with_split(library:&NativeLibrary,catalog:&OfficialV41Catalog,layer:usize,
        split_query_b:bool,split_output_b:bool)->Result<[usize;5]> {
        Ok([
            BackboneHcWeights::device_bytes(catalog, layer)?,
            AttentionQueryWeights::device_bytes_with_split(library, catalog, layer,split_query_b)?,
            AttentionOutputWeights::device_bytes_with_split(library, catalog, layer,split_output_b)?,
            BackboneSharedWeights::device_bytes(library, catalog, layer)?,
            BackboneRouterWeights::device_bytes(catalog, layer)?,
        ])
    }
    /// Conservative device budget including each loader's transient peak.
    pub fn device_bytes(library: &NativeLibrary, catalog: &OfficialV41Catalog) -> Result<usize> {
        (0..40).try_fold(0usize, |total, layer| {
            Self::layer_bytes(library, catalog, layer)?
                .into_iter()
                .try_fold(total, |n, b| {
                    n.checked_add(b)
                        .ok_or_else(|| anyhow::anyhow!("backbone weight budget overflow"))
                })
        })
    }
    #[cfg(test)]
    pub fn load(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        budget: usize,
        staging: usize,
    ) -> Result<Self> {
        ensure!(
            Self::device_bytes(library, catalog)? <= budget,
            "backbone lane weights exceed budget"
        );
        Self::load_placed(library, catalog, staging, None)
    }
    /// Layer `layer`'s lane weights in the order a decode step reads them (L2
    /// prefetch): mHC attention, query, output projection, mHC FFN, router and
    /// shared expert. Window, compressor and index weights are not lane weights.
    fn decode_read_order(&self, layer: usize) -> Vec<crate::shared::l2_prefetch::Range> {
        let weights = &self.layers[layer];
        let mut reads = weights.hc.decode_reads(true);
        reads.extend(weights.query.decode_reads());
        reads.extend(weights.projection.decode_reads());
        reads.extend(weights.hc.decode_reads(false));
        reads.extend(weights.router.decode_reads());
        if let Some(shared) = &weights.shared { reads.extend(shared.decode_reads()); }
        reads.into_iter().map(|buffer| (buffer.ptr.cast_const(), buffer.bytes)).collect()
    }
}

/// Per layer L of a lane on `device`, what to prefetch while L's routed experts
/// are out: layer L+1's weights (`ranges`) when that GPU holds both layers.
/// The last layer and layers before a GPU handoff prefetch nothing.
fn next_layer_plan(devices: &[i32], device: i32,
    ranges: impl Fn(usize) -> Vec<crate::shared::l2_prefetch::Range>) -> Vec<Vec<crate::shared::l2_prefetch::Range>> {
    (0..devices.len()).map(|layer| match devices.get(layer + 1) {
        Some(&next) if next == device && devices[layer] == device => ranges(layer + 1),
        _ => Vec::new(),
    }).collect()
}

/// This lane's `--l2-prefetch` (the GLM facility, `shared::l2_prefetch`): in a
/// decode or verify step, once a layer's routed experts are on their way to the
/// Sparks, one kernel loads the first `budget` bytes of the next layer's weights
/// through L2 while the GPU would otherwise wait for the replies. It runs on its
/// own stream after the chain head (the shared expert, where that is queued
/// first) and nothing joins it: no stage waits for it or finds its work on a
/// stage stream. It writes nothing, so outputs are bit-identical, and it
/// launches between graph launches (the exchange is never captured).
struct LaneL2<'a> {
    plan: crate::shared::l2_prefetch::L2Prefetch,
    stream: crate::shared::memory::device::Stream<'a>,
    /// The pass is a decode or verify step ([`BackboneLane::set_step`]).
    step: Step,
    /// The other request lane is idle ([`BackboneLane::set_l2_prefetch`]).
    solo: bool,
}
impl LaneL2<'_> {
    /// Queues the prefetch planned for layer `layer`'s exchange window.
    fn issue(&self, layer: usize) -> Result<()> {
        // In a stage chain: after everything queued so far (the shared expert
        // where it runs before this call).
        self.stream.join_chain()?;
        let device = self.stream.device;
        device.run(|| self.plan.issue(device.library, layer, self.stream.raw))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Phase {
    Idle,
    /// Successful window selection on an otherwise unused idle lane.
    WindowSelectedIdle,
    Prepared,
    Query,
    Ffn,
    /// A prefill unit's wave is out; its shared values sit in the unit's slot.
    UnitPending,
    SharedReady,
    Complete,
    Invalid,
}

fn rearm_startup_prefill(phase: &mut Phase) -> Result<()> {
    ensure!(matches!(*phase, Phase::Idle | Phase::WindowSelectedIdle),
        "startup prefill requires an idle lane or its successful window selection");
    *phase = Phase::Idle;
    Ok(())
}

// The containing lane's pending owner drains all consumer work before drop.
// Keep this bank before the allocations referenced by its graphs.
struct Tp2FfnGraphs<'w,'a> {
    device: Device<'a>,
    bank: crate::shared::decode_graph::LayerGraphs<'w,'a,BackboneHcWeights<'a>>,
}
impl<'w,'a> Tp2FfnGraphs<'w,'a> {
    fn new(device:Device<'a>)->Self {
        let bank=crate::shared::decode_graph::LayerGraphs::new(device.library, super::graph_policy::max_decode_rows(), "deepseek_v41");
        Self {device,bank}
    }
    unsafe fn capture_ready(&mut self,block:&mut BackboneBlockWave<'w,'a>,
        weights:&'w BackboneHcWeights<'a>,binding:QueryBinding,rows:usize,
        projected:CuteafdDeviceBuffer,stream:*mut std::ffi::c_void)->Result<()> {
        // SAFETY: the caller completed the live warmup on this stream.
        unsafe { self.capture(block, weights, Some(binding), rows, projected, stream) }
    }

    /// Record the exact-row consumer on the gather stream without a live query.
    /// The projection and block must outlive all graphs in this bank.
    unsafe fn capture_startup(&mut self, block: &mut BackboneBlockWave<'w, 'a>,
        weights: &'w BackboneHcWeights<'a>, rows: usize,
        projected: CuteafdDeviceBuffer, stream: *mut std::ffi::c_void) -> Result<()> {
        if self.bank.get_shape(weights.layer(), weights, rows as u32).is_some()
            || crate::shared::decode_graph::census::eager("layer_row") {
            return Ok(());
        }
        // SAFETY: startup changes only the host phase, records on the idle
        // owner stream and clears the phase even on capture errors.
        let captured = unsafe {
            block.prepare_startup_ffn(rows)?;
            self.capture(block, weights, None, rows, projected, stream)
        };
        block.reset();
        captured
    }

    /// With no live binding the caller arms startup geometry only, then
    /// resets the block on every exit. Both paths use the same exact-row key.
    unsafe fn capture(&mut self, block: &mut BackboneBlockWave<'w, 'a>,
        weights: &'w BackboneHcWeights<'a>, binding: Option<QueryBinding>, rows: usize,
        projected: CuteafdDeviceBuffer, stream: *mut std::ffi::c_void) -> Result<()> {
        let layer = weights.layer();
        // SAFETY: the lane retains the projection and block until graph destruction.
        self.device.run(||unsafe {
            let Some(mut ticket)=self.bank.cache_ticket(&(layer,rows as u32),
                super::graph_policy::pinned_shape(self.device.id, rows as u32),None) else {return Ok(())};
            let warmed=block.ffn_graph_state();
            if let Some(binding) = binding { block.restore_ffn_graph_warmup(binding,rows)?; }
            let captured=crate::shared::decode_graph::capture(self.device.library, stream, &mut ticket, || {
                match binding {
                    Some(binding) => block.enqueue_ffn(binding, rows, projected, stream),
                    None => block.record_startup_ffn(rows, projected, stream),
                }.map(|_| ())
            })?;
            let Some((graph,nodes,width,spans,_))=captured else {
                // The warmup's output stands. Recording may have stopped anywhere, so put its phase back.
                block.restore_ffn_graph_state(warmed);
                return Ok(());
            };
            if let Err(error)=self.bank.cache_insert(layer,weights,rows as u32,graph,ticket,nodes as u64,width,spans) {
                self.device.library.cuda_graph_exec_destroy(graph)?;return Err(error);
            }
            Ok(())
        })
    }
}
impl Drop for Tp2FfnGraphs<'_,'_> {
    fn drop(&mut self) {
        if let Err(error)=self.device.run(||unsafe {self.bank.clear()}) {
            tracing::error!(%error,"destroying TP2 FFN continuation graphs");
        }
    }
}

fn attention_tail_identity(projection: &AttentionOutputWave<'_, '_>, block: &BackboneBlockWave<'_, '_>,
    frequencies: CuteafdDeviceBuffer, split_output: bool) -> Vec<usize> {
    let mut identity = projection.chain_graph_identity(frequencies).to_vec();
    identity.extend(block.chain_graph_identity());
    identity.push(usize::from(split_output));
    identity
}

struct StartupAttentionTail<'s, 'w, 'a> {
    projection: &'s mut AttentionOutputWave<'w, 'a>,
    block: &'s mut BackboneBlockWave<'w, 'a>,
    frequencies: CuteafdDeviceBuffer,
    split_output: bool,
}
impl crate::families::deepseek_v41::v41_sparse_attention::AttentionGraphTail for StartupAttentionTail<'_, '_, '_> {
    fn identity(&self) -> Vec<usize> { attention_tail_identity(self.projection, self.block, self.frequencies, self.split_output) }
    fn checkpoint(&self) -> Option<super::v41_block::FfnGraphState> { Some(self.block.ffn_graph_state()) }
    fn rollback(&mut self, checkpoint: Option<super::v41_block::FfnGraphState>) {
        self.block.restore_ffn_graph_state(checkpoint.expect("startup block checkpoint"));
    }
    unsafe fn prepare(&mut self, _: *mut std::ffi::c_void) -> Result<()> {
        anyhow::bail!("startup tail must not prepare live request metadata")
    }
    unsafe fn enqueue(&mut self, attention: &crate::families::deepseek_v41::v41_sparse_attention::QueuedSparseAttention,
        stream: *mut std::ffi::c_void) -> Result<()> {
        // SAFETY: the caller is recording stable storage, never executing it.
        if self.split_output {
            unsafe { self.projection.enqueue_grouped_chain_graph(attention, self.frequencies, stream)?; }
            return Ok(());
        }
        let projected = unsafe { self.projection.enqueue_chain_graph(attention, self.frequencies, stream)? };
        unsafe { self.block.record_startup_ffn(attention.rows, projected, stream)?; }
        Ok(())
    }
    unsafe fn restore_warmup(&mut self) -> Result<()> {
        anyhow::bail!("startup tail cannot execute a warmup")
    }
    unsafe fn replay_state(&mut self) -> Result<()> {
        anyhow::bail!("startup tail cannot publish replay state")
    }
}

struct AttentionTail<'s, 'w, 'a> {
    projection: &'s mut AttentionOutputWave<'w, 'a>,
    block: &'s mut BackboneBlockWave<'w, 'a>,
    binding: QueryBinding,
    tokens: &'s [u64],
    frequencies: CuteafdDeviceBuffer,
    split_output: bool,
}
impl crate::families::deepseek_v41::v41_sparse_attention::AttentionGraphTail for AttentionTail<'_, '_, '_> {
    fn identity(&self) -> Vec<usize> {
        attention_tail_identity(self.projection, self.block, self.frequencies, self.split_output)
    }
    fn checkpoint(&self) -> Option<super::v41_block::FfnGraphState> {
        (!self.split_output).then(|| self.block.ffn_graph_state())
    }
    fn rollback(&mut self, checkpoint: Option<super::v41_block::FfnGraphState>) {
        if let Some(state) = checkpoint { self.block.restore_ffn_graph_state(state); }
    }
    unsafe fn prepare(&mut self, _: *mut std::ffi::c_void) -> Result<()> {
        self.projection.prepare_chain_graph(self.tokens, self.frequencies)
    }
    fn supports_grouped_prefill(&self) -> bool { self.projection.supports_grouped_prefill() }
    unsafe fn try_grouped_prefill(&mut self,
        attention: &super::v41_sparse_attention::QueuedSparseAttention,
        prefill: &cuteafd_ffi::V41GroupedPrefill<'_>, stream: *mut std::ffi::c_void) -> Result<bool> {
        // SAFETY: the lane retains both BF16 planes and all sparse inputs
        // through attention, WO-A and any graph replay on this stream.
        let Some(projected) = (unsafe { self.projection.enqueue_grouped_prefill(
            attention, prefill, self.frequencies, self.split_output, stream)? }) else { return Ok(false); };
        if !self.split_output {
            unsafe { self.block.enqueue_ffn(self.binding, self.tokens.len(), projected, stream)?; }
        }
        Ok(true)
    }
    unsafe fn enqueue(&mut self, attention: &crate::families::deepseek_v41::v41_sparse_attention::QueuedSparseAttention,
        stream: *mut std::ffi::c_void) -> Result<()> {
        if self.split_output {
            unsafe { self.projection.enqueue_grouped_chain_graph(attention, self.frequencies, stream)?; }
            return Ok(());
        }
        let projected = unsafe { self.projection.enqueue_chain_graph(attention, self.frequencies, stream)? };
        unsafe { self.block.enqueue_ffn(self.binding, self.tokens.len(), projected, stream)?; }
        Ok(())
    }
    unsafe fn restore_warmup(&mut self) -> Result<()> {
        if self.split_output { return Ok(()); }
        unsafe { self.block.restore_ffn_graph_warmup(self.binding, self.tokens.len()) }
    }
    unsafe fn replay_state(&mut self) -> Result<()> {
        if self.split_output { return Ok(()); }
        unsafe { self.block.prepare_ffn_graph_replay(self.binding, self.tokens.len()) }
    }
}

/// Retains all lane consumers until attention finishes. The unsafe constructor's
/// caller also retains the batch cache producers and index storage while pending.
pub struct PendingLaneFfn<'s, 'w, 'a> {
    lane: Option<&'s mut BackboneLane<'w, 'a>>,
    values: Option<CuteafdDeviceBuffer>,
}
impl<'s, 'w, 'a> PendingLaneFfn<'s, 'w, 'a> {
    pub async fn complete(mut self) -> Result<LaneFfn<'s, 'w, 'a>> {
        if self.values.is_none() {
            let lane = self.lane.as_deref_mut().unwrap();
            let query = lane.query.output()?;
            let mut tail = AttentionTail { projection: &mut lane.projection, block: &mut lane.block,
                binding: query.binding()?, tokens: query.tokens()?, frequencies: query.frequencies,
                split_output:lane.tp2_output.is_some() };
            if let Some(dual)=lane.dual_sparse.as_mut() {
                unsafe { dual.complete_owned_tail(tail.projection.input(), &mut tail).await?; }
            } else {
                unsafe { lane.sparse.as_mut().context("attention wave absent")?.finish_prepare(Some(&mut tail)).await?; }
            }
            self.values = Some(lane.block.graph_normalized_storage(query.rows));
        }
        let lane=self.lane.as_deref_mut().unwrap();
        if let Some(output)=&mut lane.tp2_output {
            let query=lane.query.output()?;
            let binding=query.binding()?;let rows=query.rows;
            // Full-head attention leaves its grouped prefix queued. Dual-head
            // completion already drained that prefix; neither case joins lanes.
            let producer=lane.sparse.as_ref().map(|s|s.chain_stream());
            let weights=&lane.weights.layers[lane.layer].hc;
            let graphs=lane.tp2_ffn_graphs.as_mut().context("TP2 FFN graph owner absent")?;
            let windowed=lane.window.is_windowed();
            let cached=if windowed { None } else { graphs.bank.cached_launch(lane.layer,weights,rows as u32) };
            let library=lane.weights.library;
            let (values,stream,projected)=unsafe { lane.projection.finish_tp2_then(rows as u32,output,producer,
                |projected,stream| {
                    if cached.is_some() && !crate::shared::decode_graph::census::eager("layer_row") {
                        lane.block.prepare_ffn_graph_replay(binding,rows)?;
                    }
                    if crate::shared::decode_graph::census::dispatch(library, stream, c"layer_row", rows,
                        cached.map(|(raw,_)|raw), || lane.block.enqueue_ffn(binding,rows,projected,stream).map(|_| ()))? {
                        graphs.bank.record_launch();
                    }
                    Ok((lane.block.graph_normalized_storage(rows),stream,projected))
                }).await? };
            if cached.is_none() && !windowed && !crate::shared::decode_graph::census::eager("layer_row") {
                // Warm output is complete. Recording the next invocation restores
                // host phase without executing the FFN prefix a second time.
                unsafe {graphs.capture_ready(&mut lane.block,weights,binding,rows,projected,stream)?;}
            }
            self.values=Some(values);
        } else if let Some(sparse)=&lane.sparse { sparse.wait_chain().await?; }

        let lane = self.lane.take().unwrap();
        let input = unsafe { lane.block.complete_queued_ffn(self.values.unwrap())? };
        lane.phase = Phase::Ffn;
        Ok(LaneFfn { input, usage_phase: lane.usage_phase, cooperative: true, shared: &mut lane.shared, router: &mut lane.router,
            library: lane.weights.library, phase: &mut lane.phase,
            route_capture: if lane.capture_routes { Some(&mut lane.route_capture) } else { None },
            ffn_split: if lane.capture_timing { Some(&mut lane.ffn_split) } else { None },
            l2: lane.l2.as_ref().filter(|l2| l2.step == Step::Decode && l2.solo),
 })
    }
}
impl Drop for PendingLaneFfn<'_, '_, '_> {
    fn drop(&mut self) {
        if let Some(lane) = self.lane.as_deref_mut() {
            let drained=if let Some(dual)=lane.dual_sparse.as_mut() { dual.drain() }
                else { lane.sparse.as_mut().map_or(Ok(()),|sparse|sparse.drain_chain()) };
            if let Err(error) = drained {
                crate::shared::decode_graph::fatal_drain(Err(error), "attention chain cancellation");
            }
            lane.block.reset();
            lane.phase = Phase::Invalid;
        }
    }
}

/// Dispatch routed work from input before executing the shared contribution on
/// RTX. Both consume the same preserved normalized rows and execution identity.
pub struct LaneFfn<'s, 'w, 'a> {
    pub input: FfnInput<'s>,
    usage_phase: cuteafd_ffi::expert_usage::UsagePhase,
    cooperative: bool,
    shared: &'s mut Option<BackboneSharedWave<'w, 'a>>,
    router: &'s mut BackboneRouterWave<'w, 'a>,
    library: &'a NativeLibrary,
    phase: &'s mut Phase,
    route_capture: Option<&'s mut Vec<Vec<[u32; 6]>>>,
    ffn_split: Option<&'s mut FfnSplit>,
    /// This pass prefetches the next layer during Spark exchanges (`--l2-prefetch`).
    l2: Option<&'s LaneL2<'a>>,
}

/// A prefill unit's remote FFN between its send and land hooks (shared
/// executor): every field is owned, so no lane borrow survives the hook. The
/// shared contribution stays in this lane's shared workspace, which only this
/// unit's slot uses until it lands.
pub struct LaneUnitFfn {
    ticket: crate::families::deepseek_v41::v41_experts::coordinator::NativeUnitFfn,
    binding: QueryBinding,
    shared: CuteafdDeviceBuffer,
    /// The lane's GPU, which the reduced result returns to.
    destination: i32,
    started: std::time::Instant,
    routed_us: u64,
    dispatched_us: u64,
    shared_us: u64,
}

/// Host-clock split of a captured pass's FFN stages, summed over its layers.
///
/// Every `Instant` here is taken on every layer regardless; while pass timing
/// is captured the values are also summed per pass instead of only reaching the
/// `cuteafd::timing` trace. `routed` for a remote layer includes the router's
/// host wait for its route ids, so it tracks device progress; `collect` is the
/// wait for every Spark rank's reply plus the reduction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FfnSplit {
    pub local_layers: u32,
    pub local_routed_us: u64,
    pub local_total_us: u64,
    pub remote_layers: u32,
    pub remote_routed_us: u64,
    pub remote_dispatch_us: u64,
    pub remote_shared_us: u64,
    pub remote_collect_us: u64,
}
impl FfnSplit {
    pub fn add(&mut self, other: &Self) {
        self.local_layers += other.local_layers;
        self.local_routed_us += other.local_routed_us;
        self.local_total_us += other.local_total_us;
        self.remote_layers += other.remote_layers;
        self.remote_routed_us += other.remote_routed_us;
        self.remote_dispatch_us += other.remote_dispatch_us;
        self.remote_shared_us += other.remote_shared_us;
        self.remote_collect_us += other.remote_collect_us;
    }
}
impl LaneFfn<'_, '_, '_> {
    #[cfg(test)]
    pub async unsafe fn check_queued_components(&mut self, image_mask: &[u8],
        mut local: Option<&mut crate::families::deepseek_v41::v41_experts::local::LocalExpertWave<'_>>) -> Result<()> {
        use std::{future::Future, task::Poll};
        async fn cancel_once<F: Future>(future: F) -> bool {
            let mut future = std::pin::pin!(future);
            std::future::poll_fn(|cx| Poll::Ready(future.as_mut().poll(cx).is_pending())).await
        }
        let lib = self.library;
        let read = |buffers: &[CuteafdDeviceBuffer]| -> Result<Vec<Vec<u8>>> {
            buffers.iter().map(|&buffer| { let mut out = vec![0; buffer.bytes];
                lib.copy_d2h_quiescent(&mut out, buffer)?; Ok(out) }).collect()
        };
        let mut cancelled = 0;
        for local_mode in [false, true] {
            self.router.set_local_mode(local_mode)?;
            let routed = unsafe { self.router.execute_ffn(&self.input, image_mask, self.usage_phase)? };
            let reference = read(&[routed.ids, routed.routing, routed.expert_input])?;
            self.router.clear_graph()?;
            cancelled += cancel_once(unsafe { self.router.execute_ffn_cooperative(&self.input, image_mask, self.usage_phase) }).await as usize;
            for evict in [true, false, true, false] {
                if evict { self.router.clear_graph()?; }
                let routed = unsafe { self.router.execute_ffn_cooperative(&self.input, image_mask, self.usage_phase).await? };
                assert_eq!(read(&[routed.ids, routed.routing, routed.expert_input])?, reference);
                let mut ids = Vec::new();
                unsafe { routed.capture_route_ids(lib, &mut ids)?; }
                assert_eq!(ids.iter().flatten().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>(), reference[0]);
            }
        }
        let shared_wave = self.shared.as_mut().context("local shared workspace absent")?;
        let shared = unsafe { shared_wave.execute_ffn(&self.input)? };
        let reference = read(&[shared.values])?;
        shared_wave.clear_graph()?;
        cancelled += cancel_once(unsafe { shared_wave.execute_ffn_cooperative(&self.input) }).await as usize;
        for evict in [true, false, true, false] {
            if evict { shared_wave.clear_graph()?; }
            let shared = unsafe { shared_wave.execute_ffn_cooperative(&self.input).await? };
            assert_eq!(read(&[shared.values])?, reference);
        }
        if let Some(local) = local.as_deref_mut() {
            let routed = self.router.output()?;
            let shared = shared_wave.output()?;
            let reference = read(&[unsafe { local.execute(self.usage_phase, &routed, &shared)? }])?;
            cancelled += cancel_once(unsafe { local.execute_cooperative(self.usage_phase, &routed, &shared) }).await as usize;
            for _ in 0..2 {
                assert_eq!(read(&[unsafe { local.execute_cooperative(self.usage_phase, &routed, &shared).await? }])?, reference);
            }
        }
        eprintln!("PASS queued FFN components layer {}: direct parity, cold/warm, {cancelled} pending cancellations/reuse", self.input.layer);
        Ok(())
    }
    /// # Safety
    /// Metadata and mask identify the actual requests/modality in input order.
    /// All external producers are complete and no writes race this lane.
    pub async unsafe fn execute_tp4<'t>(
        &mut self,
        transport: &'t mut NativeTp4Wave<'_>,
        placement: u64,
        image_mask: &[u8],
        rows: &[ExpertRow],
    ) -> Result<NativeFfnOutput<'t>> {
        let cooperative = self.cooperative;
        let input = &self.input;
        let usage_phase = self.usage_phase;
        let router = &mut self.router;
        let shared = &mut self.shared;
        let library = self.library;
        let route_capture = &mut self.route_capture;
        let ffn_split = &mut self.ffn_split;
        let l2 = self.l2;
        if crate::shared::memory::chain::deferred() {
            // Attention preparation only enqueues its uploads. The pending
            // attention tail has now joined the chain, so this fence includes
            // every pinned staging read the next layer may overwrite.
            crate::shared::memory::chain::fence_mark(library, input.layer % 2)?;
        }
        let output = complete_ffn(self.phase, async {
            let timing = std::time::Instant::now();
            let decode_partial = matches!(usage_phase, cuteafd_ffi::expert_usage::UsagePhase::Decode)
                .then(|| transport.partial_layer_entry(input.layer))
                .flatten();
            let run_local_only = transport.has_local_layer(input.layer)
                || decode_partial.is_some_and(|(_, skip_spark)| skip_spark);
            router.set_local_mode(run_local_only)?;
            let ring = router.ring_capture();
            let routed = unsafe { if cooperative { router.execute_ffn_cooperative(input, image_mask, usage_phase).await? }
                else { router.execute_ffn(input, image_mask, usage_phase)? } };
            if run_local_only {
                ensure!(!(ring && tracing::enabled!(target: "cuteafd::route_policy", tracing::Level::DEBUG)),
                    "route policy tracing reads host routes; device-ordered passes keep local routes in the ring");
                routed.validate_request_rows(rows)?;
                let trace = tracing::enabled!(target: "cuteafd::route_policy", tracing::Level::DEBUG);
                let mut temporary = Vec::new();
                // Ring-captured routes are read after the pass (`drain_route_ring`).
                let mut captured = if let Some(capture) = route_capture.as_deref_mut().filter(|_| !ring) {
                    Some(&mut capture[input.layer])
                } else if trace { Some(&mut temporary) } else { None };
                if let Some(output) = captured.as_deref_mut() {
                    unsafe { routed.capture_route_ids(library, output)?; }
                }
                let routed_us = timing.elapsed().as_micros() as u64;
                let result = if transport.has_tp2_layer(input.layer) {
                    unsafe { transport.execute_tp2_ffn(usage_phase, input, &routed).await }
                } else {
                    let shared = shared.as_mut().context("local shared workspace absent; TP2 required")?;
                    let contribution = unsafe { if cooperative { shared.execute_ffn_cooperative(input).await? }
                        else { shared.execute_ffn(input)? } };
                    unsafe { if cooperative { transport.execute_local_ffn_cooperative(usage_phase, &routed, &contribution).await }
                        else { transport.execute_local_ffn(usage_phase, &routed, &contribution) } }
                };
                let ffn_us = timing.elapsed().as_micros() as u64;
                if let Some(split) = ffn_split.as_deref_mut() {
                    split.local_layers += 1;
                    split.local_routed_us += routed_us;
                    split.local_total_us += ffn_us;
                }
                tracing::debug!(target: "cuteafd::timing", layer=input.layer, rows=rows.len(), routed_us,
                    total_us=ffn_us, "target local experts");
                if trace {
                    let route_ids: Vec<_> = captured.as_ref().expect("trace capture exists").iter().flatten().copied().collect();
                    let owners: Vec<_> = rows.iter().map(|r| (r.request_id, r.position)).collect();
                    let unique_experts = route_ids.iter().collect::<std::collections::BTreeSet<_>>().len();
                    tracing::debug!(target: "cuteafd::route_policy", layer=input.layer, local=true,
                        rows=rows.len(), unique_experts, ffn_us, routed_us,
                        remote_and_shared_us=ffn_us-routed_us, owners=?owners, route_ids=?route_ids,
                        "native route policy observation");
                }
                return result;
            }
            if decode_partial.is_some() {
                let trace = tracing::enabled!(target: "cuteafd::route_policy", tracing::Level::DEBUG);
                ensure!(!(ring && trace), "route policy tracing reads host routes; partial decode routes stay on the device");
                let mut traced = Vec::new();
                let captured = if let Some(capture) = route_capture.as_deref_mut().filter(|_| !ring) {
                    Some(&mut capture[input.layer])
                } else if trace { Some(&mut traced) } else { None };
                if let Some(output) = captured {
                    unsafe { routed.capture_route_ids(library, output)?; }
                }
                let routed_us = timing.elapsed().as_micros() as u64;
                // Dispatch masked Spark wave first and release `transport`/`link` borrow before
                // launching shared + hot RTX experts (Review `#5416`).
                // SAFETY: `routed` stays live through `finish_partial_decode*_ffn`.
                let partial_ticket = unsafe { transport.dispatch_partial_decode_ffn(&routed, placement, rows)? };
                let dispatched_us = timing.elapsed().as_micros() as u64;
                if transport.has_tp2_shared_layer(input.layer) {
                    if let Some(l2) = l2 { l2.issue(input.layer)?; }
                    let result = unsafe {
                        transport.finish_partial_decode_tp2_ffn(usage_phase, partial_ticket, input, &routed).await?
                    };
                    if let Some(split) = ffn_split.as_deref_mut() {
                        split.remote_layers += 1;
                        split.remote_routed_us += routed_us;
                        split.remote_dispatch_us += dispatched_us - routed_us;
                        split.remote_collect_us += timing.elapsed().as_micros() as u64 - dispatched_us;
                    }
                    tracing::debug!(target: "cuteafd::timing", layer=input.layer, rows=rows.len(), routed_us,
                        dispatch_us=dispatched_us-routed_us,
                        shared_and_collect_us=timing.elapsed().as_micros() as u64-dispatched_us,
                        "target partial TP2 decode experts");
                    return Ok(result);
                }
                let shared = shared.as_mut().context("partial decode requires local shared workspace")?;
                let contribution = unsafe { if cooperative { shared.execute_ffn_cooperative(input).await? }
                    else { shared.execute_ffn(input)? } };
                let shared_us = timing.elapsed().as_micros() as u64;
                if let Some(l2) = l2 { l2.issue(input.layer)?; }
                let result = unsafe {
                    transport.finish_partial_decode_ffn(usage_phase, partial_ticket, &routed, &contribution).await?
                };
                if let Some(split) = ffn_split.as_deref_mut() {
                    split.remote_layers += 1;
                    split.remote_routed_us += routed_us;
                    split.remote_dispatch_us += dispatched_us - routed_us;
                    split.remote_shared_us += shared_us - dispatched_us;
                    split.remote_collect_us += timing.elapsed().as_micros() as u64 - shared_us;
                }
                tracing::debug!(target: "cuteafd::timing", layer=input.layer, rows=rows.len(), routed_us,
                    dispatch_us=dispatched_us-routed_us, shared_us=shared_us-dispatched_us,
                    collect_us=timing.elapsed().as_micros() as u64-shared_us, "target partial decode experts");
                return Ok(result);
            }
            let tp2_shared = transport.has_tp2_shared_layer(input.layer);
            ensure!(shared.is_some() || tp2_shared, "decoder shared TP2 execution required");
            let trace = tracing::enabled!(target: "cuteafd::route_policy", tracing::Level::DEBUG);
            ensure!(!(ring && trace), "route policy tracing reads host routes; remote routes stay on the device");
            let mut traced = Vec::new();
            // A ring-captured remote layer's routes are read after the pass
            // (`drain_route_ring`); otherwise the router drained, and its
            // pinned staging holds them.
            let captured = if let Some(capture) = route_capture.as_deref_mut().filter(|_| !ring) {
                Some(&mut capture[input.layer])
            } else if trace { Some(&mut traced) } else { None };
            if let Some(output) = captured {
                unsafe { routed.capture_route_ids(library, output)?; }
            }
            let routed_us = timing.elapsed().as_micros() as u64;
            // SAFETY: the router outputs complete in its stream's order, which
            // the wave's staging copies follow; they stay unchanged until the
            // next layer's router runs, which follows this wave's staging.
            let pending = unsafe { transport.dispatch_ffn(&routed, routed.stream, placement, rows)? };
            let dispatched_us = timing.elapsed().as_micros() as u64;
            if tp2_shared {
                // The TP2 shared halves are queued inside `finish_tp2`, beside the prefetch.
                if let Some(l2) = l2 { l2.issue(input.layer)?; }
                let result = unsafe { pending.finish_tp2(input).await };
                if let Some(split) = ffn_split.as_deref_mut() {
                    split.remote_layers += 1;
                    split.remote_routed_us += routed_us;
                    split.remote_dispatch_us += dispatched_us - routed_us;
                    split.remote_collect_us += timing.elapsed().as_micros() as u64 - dispatched_us;
                }
                tracing::debug!(target: "cuteafd::timing", layer=input.layer, rows=rows.len(), routed_us,
                    dispatch_us=dispatched_us-routed_us, shared_and_collect_us=timing.elapsed().as_micros() as u64-dispatched_us,
                    "target experts with TP2 shared");
                return result;
            }
            let shared = shared.as_mut().context("decoder shared TP2 execution required")?;
            let contribution = unsafe { if cooperative { shared.execute_ffn_cooperative(input).await? }
                    else { shared.execute_ffn(input)? } };
            let shared_us = timing.elapsed().as_micros() as u64;
            if let Some(l2) = l2 { l2.issue(input.layer)?; }
            let result = unsafe { pending.finish(&contribution).await }?;
            if let Some(split) = ffn_split.as_deref_mut() {
                split.remote_layers += 1;
                split.remote_routed_us += routed_us;
                split.remote_dispatch_us += dispatched_us - routed_us;
                split.remote_shared_us += shared_us - dispatched_us;
                split.remote_collect_us += timing.elapsed().as_micros() as u64 - shared_us;
            }
            tracing::debug!(target: "cuteafd::timing", layer=input.layer, rows=rows.len(), routed_us, dispatch_us=dispatched_us-routed_us, shared_us=shared_us-dispatched_us, collect_us=timing.elapsed().as_micros() as u64-shared_us, "target experts");
            if trace {
                let ffn_us = timing.elapsed().as_micros() as u64;
                let route_ids: Vec<_> = route_capture.as_deref().map_or(&traced, |capture| &capture[input.layer])
                    .iter().flatten().map(|&expert| expert & 511).collect();
                let owners: Vec<_> = rows.iter().map(|r| (r.request_id, r.position)).collect();
                let unique_experts = route_ids.iter().collect::<std::collections::BTreeSet<_>>().len();
                tracing::debug!(target: "cuteafd::route_policy", layer=input.layer,
                    rows=rows.len(), unique_experts, ffn_us, routed_us,
                    remote_and_shared_us=ffn_us-routed_us,
                    owners=?owners, route_ids=?route_ids,
                    "native route policy observation");
            }
            Ok(result)
        })
        .await;
        output
    }
    /// A prefill unit's remote layer (shared executor): router, the wave's
    /// send and the shared expert, all queued; no host wait. Land it with
    /// [`BackboneLane::land_unit`] after the executor's FIFO turn.
    /// # Safety
    /// The unit's slot keeps this lane's FFN input and shared workspace
    /// unchanged until the returned owner lands or the pass is discarded.
    pub async unsafe fn send_unit<'l>(&mut self, transport: &mut NativeTp4Wave<'l>,
        link: &mut crate::families::deepseek_v41::v41_experts::coordinator::V41Link<'l>, placement: u64, image_mask: &[u8], rows: &[ExpertRow]) -> Result<LaneUnitFfn> {
        let prior = std::mem::replace(self.phase, Phase::Invalid);
        ensure!(prior == Phase::Ffn && !transport.has_local_layer(self.input.layer),
            "prefill unit remote FFN phase or route differs");
        let started = std::time::Instant::now();
        self.router.set_local_mode(false)?;
        let ring = self.router.ring_capture();
        let routed = unsafe { if self.cooperative { self.router.execute_ffn_cooperative(&self.input, image_mask, self.usage_phase).await? }
            else { self.router.execute_ffn(&self.input, image_mask, self.usage_phase)? } };
        if let Some(capture) = self.route_capture.as_deref_mut().filter(|_| !ring) {
            unsafe { routed.capture_route_ids(self.library, &mut capture[self.input.layer])?; }
        }
        let routed_us = started.elapsed().as_micros() as u64;
        // SAFETY: as `execute_tp4`'s dispatch: the router outputs stay unchanged
        // until the wave's staging copies, which its stream orders.
        let ticket = unsafe { transport.dispatch_unit(link, &routed, routed.stream, placement, rows)? };
        let dispatched_us = started.elapsed().as_micros() as u64;
        // Two RTX: the shared expert runs TP2 into this slot's transport-owned
        // workspace; one RTX: in this lane's shared workspace.
        let shared_values = if transport.has_tp2_shared_layer(self.input.layer) {
            unsafe { transport.unit_shared(&self.input).await? }
        } else {
            let shared = self.shared.as_mut().context("prefill unit shared workspace absent")?;
            let contribution = unsafe { if self.cooperative { shared.execute_ffn_cooperative(&self.input).await? }
                else { shared.execute_ffn(&self.input)? } };
            ensure!(contribution.binding()? == self.input.binding(), "prefill unit shared contribution differs");
            contribution.values
        };
        let shared_us = started.elapsed().as_micros() as u64;
        if let Some(l2) = self.l2 { l2.issue(self.input.layer)?; }
        *self.phase = Phase::UnitPending;
        Ok(LaneUnitFfn { ticket, binding: self.input.binding(), shared: shared_values,
            destination: self.input.values.device_id, started, routed_us, dispatched_us, shared_us })
    }
    /// # Safety
    /// No external writes race the preserved FFN input or shared workspace.
    pub unsafe fn execute_shared(&mut self) -> Result<SharedOutput<'_>> {
        let prior = std::mem::replace(self.phase, Phase::Invalid);
        ensure!(prior == Phase::Ffn, "lane shared FFN is not pending");
        let output = unsafe { self.shared.as_mut().context("local shared workspace absent")?.execute_ffn(&self.input)? };
        *self.phase = Phase::SharedReady;
        Ok(output)
    }
}

/// Invalidate before the first operation is polled. Dropping a polled future
/// therefore requires lane restart; successful completion alone republishes it.
async fn complete_ffn<T>(
    phase: &mut Phase,
    work: impl std::future::Future<Output = Result<T>>,
) -> Result<T> {
    let prior = std::mem::replace(phase, Phase::Invalid);
    ensure!(prior == Phase::Ffn, "lane FFN work is not pending");
    let result = work.await?;
    *phase = Phase::SharedReady;
    Ok(result)
}

/// What a verification pass records besides its outputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Capture {
    /// Route ids per layer (router ring, staged ids): the priced policy and the replay trace.
    pub routes: bool,
    /// Per-layer CUDA-event times and the FFN stage split, independent of routes.
    pub timing: bool,
}

impl Capture {
    /// # Safety
    /// `stream` is live on the clock's device and its previous marks have no readers.
    unsafe fn record(self, clock: &mut LayerClock<'_>, layer: usize, stream: *mut std::ffi::c_void,
        entry: bool) {
        if !self.timing { return; }
        let drain = !crate::shared::memory::chain::active();
        // SAFETY: forwarded from the caller; unchained streams must remain idle for rebinding.
        unsafe {
            if entry { clock.mark_entry(layer, stream, drain); }
            else { clock.mark(layer, stream, drain); }
        }
    }
}

/// Dual storage is already charged to its own ledger owner. Never allocate
/// the full-head arena alongside it, even temporarily during construction.
pub(super) enum LaneAttention<'a> {
    Full(Rc<SparseAttentionStorage<'a, 64>>),
    Dual(Rc<DualAttentionStorage<'a>>),
}

impl<'a> LaneAttention<'a> {
    pub(super) fn new(device: Device<'a>, unit: usize, readers: &[i32],
        dual: Option<Rc<DualAttentionStorage<'a>>>) -> Result<Self> {
        match dual {
            Some(storage) => Ok(Self::Dual(storage)),
            None => Ok(Self::Full(SparseAttentionStorage::new(device.library, unit, readers)?)),
        }
    }

    pub(super) fn waves(&self, device: Device<'a>, unit: usize)
        -> Result<(Option<SparseAttentionWave<'a>>, Option<DualAttentionWave<'a>>)> {
        match self {
            Self::Full(storage) => Ok((Some(SparseAttentionWave::on_storage(storage.clone())?), None)),
            Self::Dual(storage) => {
                let dual = DualAttentionWave::on_storage(storage.clone())?;
                let source = dual.source_device();
                ensure!(source.id == device.id && std::ptr::eq(source.library, device.library)
                    && dual.capacity() == unit, "dual attention storage geometry differs");
                Ok((None, Some(dual)))
            }
        }
    }
}

/// One per-GPU prefill reserve, shared by host slots. HC, projection and router
/// data are cross-hook reserve planes. Query and sparse-attention data are
/// guarded unit scratch; shared FFN intermediates are plain unit scratch. Host
/// phase, weights, pinned staging and graphs stay in BackboneLane. A hook must
/// call release_scratch only after its last fork reader has joined the chain.
pub struct LaneStorage<'a> {
    hc: [std::rc::Rc<crate::families::deepseek_v41::v41_hc::HcStorage<'a>>; 2],
    query: std::rc::Rc<crate::families::deepseek_v41::v41_attention_query::AttentionQueryStorage<'a>>,
    projection: std::rc::Rc<crate::families::deepseek_v41::v41_attention_output::AttentionOutputStorage<'a>>,
    shared: Option<std::rc::Rc<crate::families::deepseek_v41::v41_backbone_shared::BackboneSharedStorage<'a>>>,
    router: std::rc::Rc<crate::families::deepseek_v41::v41_backbone_router::BackboneRouterStorage<'a>>,
    attention: LaneAttention<'a>,
    device: Device<'a>,
    unit: u32,
    first_layer: usize,
}
impl<'a> LaneStorage<'a> {
    fn allocation_groups(rows: u32, query: usize, output: usize, shared: usize,
        sparse: usize, router: usize, placed: bool) -> [usize; 6] {
        [2 * cuteafd_loader_deepseek::serving_capacity::v41_workspace::hc(rows as usize)
            .expect("validated mHC reserve rows").bytes(),
            query, output, if placed { 0 } else { shared }, sparse, router]
    }

    pub fn storage_bytes(library: &NativeLibrary, rows: u32, unit: u32,
        split_query: bool, split_output: bool, placed: bool) -> Result<[usize; 6]> {
        use crate::families::deepseek_v41::{v41_attention_output::AttentionOutputStorage, v41_backbone_shared::BackboneSharedStorage,
            v41_backbone_router::BackboneRouterStorage, v41_sparse_attention::SparseAttentionStorage};
        ensure!(unit > 0 && unit <= 4096 && unit <= rows
            && rows as usize <= crate::shared::memory::row_window::MAX_RESERVE_ROWS, "invalid lane storage geometry");
        Ok(Self::allocation_groups(rows,
            AttentionQueryWave::storage_bytes_with_split(library, unit, split_query)?,
            AttentionOutputStorage::storage_bytes(library, rows, unit, split_output)?,
            if placed { 0 } else { BackboneSharedStorage::storage_bytes(library, rows, unit)? },
            SparseAttentionStorage::<'_, 64>::storage_bytes(unit as usize)?,
            BackboneRouterStorage::storage_bytes(rows, unit)?, placed))
    }
    /// The current CUDA device selects the placed GPU; unplaced weights use
    /// their first layer. Readers includes every device the hook can join on.
    pub fn new(weights: &BackboneLaneWeights<'a>, rows: u32, unit: u32, readers: &[i32]) -> Result<std::rc::Rc<Self>> {
        Self::with_attention(weights, rows, unit, readers, None)
    }
    pub(super) fn with_attention(weights: &BackboneLaneWeights<'a>, rows: u32, unit: u32, readers: &[i32],
        dual: Option<Rc<DualAttentionStorage<'a>>>) -> Result<Rc<Self>> {
        ensure!(unit > 0 && unit <= 4096 && unit <= rows
            && rows as usize <= crate::shared::memory::row_window::MAX_RESERVE_ROWS, "invalid lane storage geometry");
        let current = weights.library.cuda_get_device()?;
        let first_layer = if weights.placement.is_some() {
            weights.layers.iter().position(|l| l.device.id == current).context("device owns no backbone layers")?
        } else { 0 };
        let first = weights.layers.get(first_layer).context("lane weights are empty")?;
        ensure!(first.device.id == current, "lane storage allocated on wrong device");
        Ok(std::rc::Rc::new(Self {
            hc: [crate::families::deepseek_v41::v41_hc::HcStorage::new(weights.library, rows as usize)?,
                crate::families::deepseek_v41::v41_hc::HcStorage::new(weights.library, rows as usize)?],
            query: first.query.storage(unit, readers)?, projection: first.projection.storage(rows, unit, Step::Prefill)?,
            shared: first.shared.as_ref().map(|w| crate::families::deepseek_v41::v41_backbone_shared::BackboneSharedStorage::new_for(w, rows, unit, Step::Prefill)).transpose()?,
            router: crate::families::deepseek_v41::v41_backbone_router::BackboneRouterStorage::new(weights.library, rows, unit)?,
            attention: LaneAttention::new(first.device, unit as usize, readers, dual)?,
            device: first.device, unit, first_layer,
        }))
    }
}

pub struct BackboneLane<'w, 'a> {
    // Captures read the gather in tp2_output, installed once per lane.
    // Destroy these graphs before the projection and block storage.
    tp2_ffn_graphs: Option<Tp2FfnGraphs<'w,'a>>,
    /// The selected row window: windowed (shared-storage) units never replay
    /// or capture the TP2 FFN graphs (row_window: capture uses rows from 0).
    window: crate::shared::memory::row_window::RowWindow,
    // Destroy containing graphs before their captured consumer allocations.
    sparse: Option<SparseAttentionWave<'a>>,
    dual_sparse: Option<crate::families::deepseek_v41::v41_sparse_attention::dual::DualAttentionWave<'a>>,
    capacity: usize,
    weights: &'w BackboneLaneWeights<'a>,
    block: BackboneBlockWave<'w, 'a>,
    query: AttentionQueryWave<'w, 'a>,
    tp2_query: Option<crate::families::deepseek_v41::v41_projection_tp2::Wave<'w,'a>>,
    tp2_output: Option<crate::families::deepseek_v41::v41_projection_tp2::Wave<'w,'a>>,
    projection: AttentionOutputWave<'w, 'a>,
    shared: Option<BackboneSharedWave<'w, 'a>>,
    router: BackboneRouterWave<'w, 'a>,
    layer: usize,
    phase: Phase,
    usage_phase: cuteafd_ffi::expert_usage::UsagePhase,
    capture_routes: bool,
    /// Layer clock marks and the FFN stage split (routes or a live console).
    capture_timing: bool,
    route_capture: Vec<Vec<[u32; 6]>>,
    /// Host FFN stage times summed over the captured pass.
    ffn_split: FfnSplit,
    /// Timing events recorded on the FFN-finish stream while routes are
    /// captured; consecutive marks give each layer's device time, and an
    /// entry mark times the first layer after a GPU handoff.
    layer_clock: LayerClock<'a>,
    /// `--l2-prefetch` ([`Self::enable_l2_prefetch`]); off by default.
    l2: Option<LaneL2<'a>>,
}

impl<'w, 'a> BackboneLane<'w, 'a> {
    pub fn visit_graph_banks(&mut self, f: &mut dyn FnMut(i32, &'static str, bool, &mut dyn crate::shared::decode_graph::CacheAttached) -> Result<()>) -> Result<()> {
        if let Some(graphs) = &mut self.tp2_ffn_graphs {
            f(graphs.device.id, "tp2_ffn", false, &mut graphs.bank)?;
        }
        if let Some(sparse) = &mut self.sparse { sparse.visit_graph_banks(f)?; }
        if let Some(sparse) = &mut self.dual_sparse { sparse.visit_graph_banks(f)?; }
        self.query.visit_graph_banks(f)?;
        if let Some(query) = &mut self.tp2_query { query.visit_graph_banks(f)?; }
        if let Some(output) = &mut self.tp2_output { output.visit_graph_banks(f)?; }
        self.projection.visit_graph_banks(f)?;
        if let Some(shared) = &mut self.shared { shared.visit_graph_banks(f)?; }
        self.router.visit_graph_banks(f)
    }
    fn rebind_startup(&mut self, layer: usize) -> Result<()> {
        ensure!(self.phase == Phase::Idle && !self.window.is_windowed(),
            "startup rebind requires an idle full lane");
        let weights = self.weights.layers.get(layer).context("startup layer absent")?;
        ensure!(weights.device.id == self.block.inputs()[0].device_id,
            "startup layer belongs to another device");
        self.query.rebind(&weights.query)?;
        self.projection.rebind(&weights.projection)?;
        if let Some(shared) = &mut self.shared {
            shared.rebind(weights.shared.as_ref().context("startup shared weights absent")?)?;
        }
        self.router.rebind(&weights.router)?;
        self.block.rebind_startup(&weights.hc)?;
        self.layer = layer;
        Ok(())
    }
    /// Record exact target rows on this device without running a synthetic query.
    /// Bindings come from the real admitted cache/index owners and must remain
    /// stable until this lane's graph bank is destroyed.
    /// `rows` are this device's startup decode rows (`graph_policy::decode_prewarm`).
    pub fn capture_startup(
        &mut self, sinks: &[CuteafdDeviceBuffer], selections: &[Option<CuteafdDeviceBuffer>],
        aligned: bool, local: &[bool; 40], rows: &[usize],
    ) -> Result<()> {
        self.capture_startup_kind(Step::Decode, sinks, selections, aligned, rows, local)
    }
    /// This lane's device, the graph cache its startup captures charge.
    pub fn startup_device(&self) -> i32 { self.block.inputs()[0].device_id }
    /// Raw CUDA stream executing this lane's router (reads GPU 0 bitsets on 2× RTX partial decode).
    pub fn router_stream(&self) -> *mut std::ffi::c_void { self.router.stream_raw() }
    /// Warm only nonwindowed prompt/replay primitive shapes. Sparse prefill
    /// geometry depends on live request history and is captured lazily instead.
    pub fn capture_startup_prefill(&mut self, local: &[bool; 40]) -> Result<()> {
        // Only a successful window selection on an idle lane may be rearmed.
        // Invalid also represents failed execution and must never be revived.
        rearm_startup_prefill(&mut self.phase)?;
        let prewarm = self.startup_prefill_rows();
        self.capture_startup_kind(Step::Prefill, &[], &[], false, &prewarm, local)
    }
    pub fn startup_prefill_rows(&self) -> Vec<usize> {
        super::graph_policy::prefill_prewarm_rows(self.block.inputs()[0].device_id as usize, self.capacity)
    }
    fn capture_startup_kind(
        &mut self, step: Step, sinks: &[CuteafdDeviceBuffer], selections: &[Option<CuteafdDeviceBuffer>],
        aligned: bool, prewarm: &[usize], local: &[bool; 40],
    ) -> Result<()> {
        ensure!(self.phase == Phase::Idle && !self.window.is_windowed()
            && self.tp2_query.is_some() == self.weights.split_query_b
            && self.tp2_output.is_some() == self.weights.split_output_b
            && self.tp2_ffn_graphs.is_some() == self.weights.split_output_b,
            "startup requires idle target lanes with matching projection owners");
        ensure!(prewarm.iter().all(|&row| row <= self.capacity)
            && (step == Step::Prefill || (sinks.len() == 40 && selections.len() == 40)),
            "startup target capacity or bindings differ");
        let device = self.block.inputs()[0].device_id;
        let layers: Vec<usize> = self.weights.layers.iter().enumerate()
            .filter_map(|(layer, weights)| (weights.device.id == device).then_some(layer)).collect();
        let original = self.layer;
        self.set_step(step);
        let result = (|| -> Result<()> {
            for &layer in &layers {
                self.rebind_startup(layer)?;
                self.router.set_local_mode(local[layer])?;
                for &rows in prewarm {
                    self.query.capture_startup(rows as u32)?;
                    crate::shared::decode_graph::device::observe_device(self.weights.library, device)?;
                    if let Some(query) = &mut self.tp2_query {
                        query.capture_startup(layer, rows as u32)?;
                    }
                    if let Some(output) = &mut self.tp2_output {
                        output.capture_startup(layer, rows as u32)?;
                        let graphs = self.tp2_ffn_graphs.as_mut().context("startup FFN bank absent")?;
                        let weights = &self.weights.layers[layer].hc;
                        let (projected, stream) = output.startup_ffn_input(rows)?;
                        // SAFETY: both projection streams are idle and the lane
                        // destroys its FFN bank before either captured owner.
                        unsafe { graphs.capture_startup(&mut self.block, weights, rows, projected, stream)?; }
                        crate::shared::decode_graph::device::observe_device(self.weights.library, device)?;
                    }
                    self.router.capture_startup(rows as u32)?;
                    crate::shared::decode_graph::device::observe_device(self.weights.library, device)?;
                    if let Some(shared) = &mut self.shared {
                        shared.capture_startup(rows as u32)?;
                        crate::shared::decode_graph::device::observe_device(self.weights.library, device)?;
                    }
                    if step == Step::Prefill { continue; }
                    // SAFETY: only host phase is armed; sparse capture records
                    // stable geometry and never executes its descriptor storage.
                    unsafe { self.block.prepare_startup_ffn(rows)?; }
                    let mut tail = StartupAttentionTail { projection: &mut self.projection, block: &mut self.block,
                        frequencies: self.query.frequencies(), split_output: self.tp2_output.is_some() };
                    let captured = unsafe {
                        if let Some(dual) = &mut self.dual_sparse {
                            dual.capture_startup(layer, rows, sinks[layer], selections[layer], aligned,
                                tail.projection.input(), &mut tail)
                        } else {
                            self.sparse.as_mut().context("startup sparse owner absent")?
                                .capture_startup(layer, rows, sinks[layer], selections[layer], aligned, Some(&mut tail))
                        }
                    };
                    self.block.reset();
                    captured?;
                    crate::shared::decode_graph::device::observe_device(self.weights.library, device)?;
                }
            }
            Ok(())
        })();
        self.block.reset();
        let restored = self.rebind_startup(original);
        result.and(restored)
    }
    pub fn workspace_bytes(library: &NativeLibrary, capacity: u32) -> Result<[usize; 6]> {
        ensure!(
            (1..=4096).contains(&capacity),
            "invalid backbone lane capacity"
        );
        Ok([
            BackboneBlockWave::device_bytes(capacity as usize)?,
            AttentionQueryWave::device_bytes(library, capacity)?,
            AttentionOutputWave::device_bytes(library, capacity)?,
            BackboneSharedWave::device_bytes(library, capacity)?,
            SparseAttentionWave::device_bytes(capacity as usize)?,
            BackboneRouterWave::device_bytes(capacity)?,
        ])
    }
    /// Exact per-component workspace bytes for `weights` (FP8 or EXL3 dense core).
    pub fn workspace_bytes_for(weights: &BackboneLaneWeights<'_>, capacity: u32, first_layer: usize) -> Result<[usize; 6]> {
        Self::lane_sizes(weights, capacity, first_layer, false)
    }
    fn lane_sizes(weights: &BackboneLaneWeights<'_>, capacity: u32, first_layer: usize, dual: bool) -> Result<[usize; 6]> {
        ensure!(
            (1..=4096).contains(&capacity),
            "invalid backbone lane capacity"
        );
        let first = weights.layers.get(first_layer).context("lane weights are empty")?;
        Ok([
            BackboneBlockWave::device_bytes(capacity as usize)?,
            first.query.wave_bytes(capacity)?,
            first.projection.wave_bytes(capacity)?,
            match &first.shared {
                Some(shared) => shared.wave_bytes(capacity)?,
                None => 0,
            },
            if dual { 0 } else { SparseAttentionWave::device_bytes(capacity as usize)? },
            BackboneRouterWave::device_bytes(capacity)?,
        ])
    }
    /// One lane owns one allocation of each workspace group. Independent lanes
    /// borrow the same immutable weights and allocate distinct mutable storage.
    pub fn new(weights: &'w BackboneLaneWeights<'a>, capacity: u32, budget: usize) -> Result<Self> {
        ensure!(weights.placement.is_none(), "placed backbone weights require GPU-owned lanes");
        Self::new_inner(weights, capacity, budget, 0, None)
    }
    fn new_inner(weights: &'w BackboneLaneWeights<'a>, capacity: u32, budget: usize, first_layer: usize,
        dual: Option<Rc<DualAttentionStorage<'a>>>) -> Result<Self> {
        ensure!(
            weights.layers.len() == 40,
            "backbone lane requires all 40 layers"
        );
        let sizes = Self::lane_sizes(weights, capacity, first_layer, dual.is_some())?;
        let total = sizes.into_iter().try_fold(0usize, |n, b| {
            n.checked_add(b)
                .ok_or_else(|| anyhow::anyhow!("backbone lane budget overflow"))
        })?;
        ensure!(total <= budget, "backbone lane exceeds budget");
        let first = weights.layers.get(first_layer).context("lane weights are empty")?;
        let attention = LaneAttention::new(first.device, capacity as usize, &[first.device.id], dual)?;
        let (sparse, dual_sparse) = attention.waves(first.device, capacity as usize)?;
        Ok(Self {
            tp2_ffn_graphs: weights.split_output_b.then(||Tp2FfnGraphs::new(first.device)),
            window: crate::shared::memory::row_window::RowWindow::NONE,
            weights,
            block: first.hc.block(capacity as usize, sizes[0])?,
            query: first.query.wave(capacity, sizes[1])?,
            tp2_query: None,
            tp2_output: None,
            projection: first.projection.wave(capacity, sizes[2])?,
            shared: first.shared.as_ref().map(|w| w.wave(capacity,sizes[3])).transpose()?,
            sparse, dual_sparse,
            capacity: capacity as usize,
            router: first.router.wave(capacity, sizes[5])?,
            layer: first_layer,
            phase: Phase::Idle,
            usage_phase: cuteafd_ffi::expert_usage::UsagePhase::Prefill,
            capture_routes: false,
            capture_timing: false,
            route_capture: Vec::new(),
            ffn_split: FfnSplit::default(),
            layer_clock: LayerClock::new(weights.library, 40)?,
            l2: None,
        })
    }
    pub fn on_storage(weights: &'w BackboneLaneWeights<'a>, storage: std::rc::Rc<LaneStorage<'a>>) -> Result<Self> {
        let first = weights.layers.get(storage.first_layer).context("lane storage layer is absent")?;
        ensure!(weights.layers.len() == 40 && first.device.id == storage.device.id
            && std::ptr::eq(weights.library, storage.device.library), "lane weights/storage differ");
        let (sparse, dual_sparse) = storage.attention.waves(storage.device, storage.unit as usize)?;
        Ok(Self {
            // Each slot owns its TP2 FFN graph owner (host-only), as the private lane does.
            tp2_ffn_graphs: weights.split_output_b.then(||Tp2FfnGraphs::new(first.device)),
            window: crate::shared::memory::row_window::RowWindow::NONE,
            weights,
            block: first.hc.block_on_storage(storage.hc[0].clone(), storage.hc[1].clone(), storage.unit as usize)?,
            query: first.query.on_storage(storage.query.clone())?, tp2_query: None, tp2_output: None,
            projection: first.projection.on_storage(storage.projection.clone())?,
            shared: first.shared.as_ref().zip(storage.shared.as_ref()).map(|(w,s)| w.on_storage(s.clone())).transpose()?,
            sparse, dual_sparse,
            capacity: storage.unit as usize, router: first.router.on_storage(storage.router.clone())?,
            layer: storage.first_layer, phase: Phase::Idle, usage_phase: cuteafd_ffi::expert_usage::UsagePhase::Prefill, capture_routes: false, capture_timing: false,
            route_capture: Vec::new(), ffn_split: FfnSplit::default(),
            layer_clock: LayerClock::new(weights.library, 40)?, l2: None,
        })
    }
    pub fn on_storage_on_device(weights: &'w BackboneLaneWeights<'a>, storage: std::rc::Rc<LaneStorage<'a>>) -> Result<DeviceOwner<'a, Self>> {
        ensure!(weights.placement.is_some(), "GPU-owned shared lane requires placed weights");
        storage.device.own(|| Self::on_storage(weights, storage.clone()))
    }
    /// Selects a prefill slot's rows, at rest: the previous unit committed
    /// and its chain drained, so its finished outputs (the block's last
    /// layer, the query/output readiness) are dropped as `invalidate` does;
    /// the next use restarts the lane. Pending work still refuses.
    pub fn select_window(&mut self, window: crate::shared::memory::row_window::RowWindow) -> Result<()> {
        let was_idle = matches!(self.phase, Phase::Idle | Phase::WindowSelectedIdle);
        self.invalidate();
        self.query.discard_ready();
        self.projection.discard_ready();
        self.block.select_window(window.clone())?;
        self.query.select_window(window.clone())?; self.projection.select_window(window.clone())?;
        self.router.select_window(window.clone())?;
        if let Some(shared) = &mut self.shared { shared.select_window(window.clone())?; }
        if let Some(sparse) = &mut self.sparse { sparse.select_window(window.clone())?; }
        if let Some(sparse) = &mut self.dual_sparse { sparse.select_window(window.clone())?; }
        if let Some(projection) = &mut self.tp2_query { projection.select_window(window.clone())?; }
        if let Some(projection) = &mut self.tp2_output { projection.select_window(window.clone())?; }
        self.window = window;
        if was_idle { self.phase = Phase::WindowSelectedIdle; }
        Ok(())
    }
    #[cfg(test)]
    pub fn window(&self) -> &crate::shared::memory::row_window::RowWindow { &self.window }
    pub fn release_scratch(&self) -> Result<()> {
        self.query.release_scratch()?;
        if let Some(sparse) = &self.sparse { sparse.release_scratch()?; }
        if let Some(sparse) = &self.dual_sparse { sparse.release_scratch()?; }
        if let Some(projection) = &self.tp2_query { projection.release_scratch()?; }
        if let Some(projection) = &self.tp2_output { projection.release_scratch()?; }
        Ok(())
    }
    /// `--l2-prefetch`: in this lane's decode and verify steps, while a layer's
    /// routed experts are on the Sparks, load the first `budget` bytes of the
    /// next layer's weights into L2 when this GPU holds that layer.
    pub fn enable_l2_prefetch(&mut self, budget: usize) -> Result<()> {
        let device = Device { library: self.weights.library, id: self.block.inputs()[0].device_id };
        let devices: Vec<i32> = self.weights.layers.iter().map(|layer| layer.device.id).collect();
        let order = next_layer_plan(&devices, device.id, |layer| self.weights.decode_read_order(layer));
        let largest = order.iter().map(|ranges| ranges.iter().map(|range| range.1).sum::<usize>()).max().unwrap_or(0);
        tracing::info!(gpu = device.id, next_layer_mib = largest >> 20, budget_mib = budget >> 20,
            "V4.1 L2 prefetch: next layer's lane weights per Spark exchange");
        let plan = device.run(|| crate::shared::l2_prefetch::L2Prefetch::new(device.library, budget, &order))?;
        let stream = crate::shared::memory::device::Stream::new(device)?;
        self.l2 = Some(LaneL2 { plan, stream, step: Step::Prefill, solo: true });
        Ok(())
    }
    /// Whether this lane's next pass may prefetch ([`Self::enable_l2_prefetch`]):
    /// only while the other request lane is idle, whose work would otherwise
    /// fill the exchange and evict the prefetched lines.
    pub fn set_l2_prefetch(&mut self, on: bool) {
        if let Some(l2) = &mut self.l2 { l2.solo = on; }
    }
    fn enter(&mut self, expected: Phase) -> Result<()> {
        let prior = std::mem::replace(&mut self.phase, Phase::Invalid);
        ensure!(
            prior == expected,
            "backbone lane phase differs: expected {expected:?}, got {prior:?}"
        );
        Ok(())
    }
    /// Cancel or start another wave. External consumers must have finished;
    /// borrowed outputs prevent safe callers from restarting during consumption.
    pub fn invalidate(&mut self) {
        self.phase = Phase::Invalid;
        self.block.reset();
    }
    /// Start a new sequence on the GPU owning layer zero after consumers drain.
    pub fn restart(&mut self) -> Result<()> {
        self.phase = Phase::Invalid;
        self.block.reset();
        ensure!(self.weights.layers[0].device.id == self.block.inputs()[0].device_id, "layer zero belongs to another GPU");
        let first = &self.weights.layers[0];
        self.query.rebind(&first.query)?;
        self.projection.rebind(&first.projection)?;
        if let Some(shared) = &mut self.shared { shared.rebind(first.shared.as_ref().context("local shared weights absent")?)?; }
        self.router.rebind(&first.router)?;
        self.block.restart(&first.hc)?;
        self.layer = 0;
        self.phase = Phase::Idle;
        Ok(())
    }
    pub fn restart_decoder(&mut self, encoder: &BlockOutput<'_>) -> Result<()> {
        self.phase = Phase::Invalid;
        self.block.reset();
        ensure!(self.weights.layers[20].device.id == self.block.inputs()[0].device_id, "decoder belongs to another GPU");
        let decoder = &self.weights.layers[20];
        self.query.rebind(&decoder.query)?;
        self.projection.rebind(&decoder.projection)?;
        if let Some(shared) = &mut self.shared { shared.rebind(decoder.shared.as_ref().context("local shared weights absent")?)?; }
        self.router.rebind(&decoder.router)?;
        self.block.initialize_decoder(&decoder.hc, encoder)?;
        self.layer = 20;
        self.phase = Phase::Prepared;
        Ok(())
    }
    /// The layer-0 block's input planes (residual, pre) in this lane's window.
    pub fn input_planes(&self) -> [CuteafdDeviceBuffer; 2] { self.block.inputs() }
    /// A prefill unit's layer 0, prepared from its embedding without the query
    /// (`BackboneBlockWave::prepare_embedding`): the attention hook begins it
    /// with [`Self::begin_prepared_cooperative`].
    pub fn prepare_embedded(&mut self, embedding: &TargetEmbedding<'_>) -> Result<()> {
        self.enter(Phase::Idle)?;
        ensure!(self.layer == 0, "embedding requires layer zero");
        // The embedding has no producing layer: the binding names layer -1's
        // place (no tap or Engram reads it at layer 0).
        self.block.prepare_embedding(embedding, QueryBinding::new(0)?)?;
        self.phase = Phase::Prepared;
        Ok(())
    }
    /// # Safety
    /// Same finite, completed embedding and exclusive-storage contract as the
    /// component owners. This text entry does not implement vision replacement.
    pub unsafe fn begin_embedded(
        &mut self,
        embedding: &TargetEmbedding<'_>,
    ) -> Result<AttentionQueryOutput<'_>> {
        self.enter(Phase::Idle)?;
        ensure!(self.layer == 0, "embedding requires layer zero");
        let result = unsafe {
            self.block
                .begin_embedded_attention(&mut self.query, embedding)?
        };
        self.phase = Phase::Query;
        Ok(result)
    }
    /// # Safety
    /// Own embedding, block and query storage through the drained producer chain.
    pub async unsafe fn begin_tokens_cooperative(&mut self,
        embedding: &mut crate::families::deepseek_v41::v41_target_embedding::TargetEmbeddingWave<'_, '_>,
        tokens: &[u32], positions: &[u64]) -> Result<AttentionQueryOutput<'_>> {
        self.enter(Phase::Idle)?;
        ensure!(self.layer == 0 && tokens.len() == positions.len(), "invalid token entry");
        let result = unsafe { self.block.begin_attention_with_projection_cooperative(&mut self.query, positions,self.tp2_query.as_mut(),
            |stream, destination| embedding.enqueue_into(tokens, stream, destination)).await? };
        self.phase = Phase::Query;
        Ok(result)
    }
    /// # Safety
    /// Same ownership contract as begin_prepared, retained across suspension.
    pub async unsafe fn begin_prepared_cooperative(&mut self) -> Result<AttentionQueryOutput<'_>> {
        self.enter(Phase::Prepared)?;
        let result = unsafe { self.block.begin_prepared_attention_with_projection_cooperative(&mut self.query,self.tp2_query.as_mut()).await? };
        self.phase = Phase::Query;
        Ok(result)
    }
    /// Test-only query parity. Caller reinitializes the block afterward because
    /// each execution intentionally creates a fresh query binding.
    #[cfg(test)]
    pub async unsafe fn check_queued_query(&mut self) -> Result<()> {
        let library = self.weights.library;
        let read = |output: &AttentionQueryOutput<'_>| -> Result<Vec<Vec<u8>>> {
            [output.hidden, output.raw_rank, output.normalized_rank,
                output.projected, output.rotated, output.positions, output.frequencies]
                .into_iter().map(|buffer| {
                    let mut bytes = vec![0; buffer.bytes];
                    library.copy_d2h_quiescent(&mut bytes, buffer)?;
                    Ok(bytes)
                }).collect()
        };
        let output = self.query.output()?;
        let tokens = output.tokens()?.to_vec();
        let reference = read(&output)?;
        for evict in [true, false, true, false] {
            if evict { self.query.clear_graph()?; }
            let output = unsafe {
                self.query.execute_tokens_prepared_cooperative(&tokens, |_, _| Ok(())).await?
            };
            assert_eq!(read(&output)?, reference,
                "cooperative query differs after eviction={evict}");
        }
        eprintln!("PASS query layer {}: exact cold, warm and recapture output parity", self.layer);
        Ok(())
    }
    pub fn pending_engram(&self) -> Result<(usize, &[u64])> {
        ensure!(self.phase == Phase::Prepared, "backbone lane input not prepared");
        self.block.pending_engram()
    }
    pub fn prepared_input(&self) -> Result<PreparedBlockInput<'_>> {
        ensure!(
            self.phase == Phase::Prepared,
            "backbone lane input not prepared"
        );
        self.block.prepared_input()
    }
    /// # Safety
    /// Gathered rows/history are associated with this lane's exact request order,
    /// and all producers/consumers are complete as required by EngramGate.
    pub unsafe fn apply_engram(
        &mut self,
        gate: &mut EngramGate<'_, '_>,
        rows: &EngramDeviceView,
    ) -> Result<()> {
        self.enter(Phase::Prepared)?;
        unsafe {
            self.block.apply_engram(gate, rows)?;
        }
        self.phase = Phase::Prepared;
        Ok(())
    }
    #[cfg(test)]
    pub async unsafe fn check_queued_engram(&mut self, gate: &mut EngramGate<'_, '_>,
        rows: &EngramDeviceView) -> Result<()> {
        unsafe { gate.check_cooperative(self.block.inputs()[0], rows).await }
    }
    /// # Safety
    /// Retain the gathered upload while this lane's gate and residual copy finish.
    pub async unsafe fn apply_engram_cooperative(&mut self,
        gate: &mut crate::families::deepseek_v41::v41_engram::layer::EngramGate<'_, '_>,
        rows: &crate::families::deepseek_v41::v41_engram::EngramDeviceView) -> Result<()> {
        self.enter(Phase::Prepared)?;
        unsafe { self.block.apply_engram_cooperative(gate, rows).await?; }
        self.phase = Phase::Prepared;
        Ok(())
    }
    /// # Safety
    /// Required dSpark tap consumers must finish before this call. The block
    /// checks that engram has completed on layers 1 and 14.
    pub unsafe fn begin_prepared(&mut self) -> Result<AttentionQueryOutput<'_>> {
        self.enter(Phase::Prepared)?;
        let result = unsafe { self.block.begin_prepared_attention(&mut self.query)? };
        self.phase = Phase::Query;
        Ok(result)
    }
    /// Reborrow the prepared FFN views of a unit whose attention completed in
    /// an earlier hook; nothing borrowed survives the hook.
    pub fn prepared_ffn(&mut self, binding: QueryBinding, cooperative: bool)
        -> Result<LaneFfn<'_, 'w, 'a>> {
        ensure!(self.phase == Phase::Ffn, "backbone lane FFN unavailable");
        let input = self.block.ffn_input(binding)?;
        Ok(LaneFfn {
            input, usage_phase: self.usage_phase, cooperative, shared: &mut self.shared, router: &mut self.router,
            library: self.weights.library, phase: &mut self.phase,
            route_capture: if self.capture_routes { Some(&mut self.route_capture) } else { None },
            ffn_split: if self.capture_timing { Some(&mut self.ffn_split) } else { None },
            l2: self.l2.as_ref().filter(|l2| l2.step == Step::Decode && l2.solo),
        })
    }
    /// Lands a prefill unit's wave and reduces it with the shared values the
    /// unit's send queued (FIFO turn from the shared executor).
    /// # Safety
    /// This unit's shared and output storage have not been reused since its send.
    pub async unsafe fn land_unit<'t, 'l>(&mut self, transport: &'t mut NativeTp4Wave<'l>,
        link: &'t mut crate::families::deepseek_v41::v41_experts::coordinator::V41Link<'l>, pending: LaneUnitFfn)
        -> Result<crate::families::deepseek_v41::v41_experts::coordinator::NativeFfnOutput<'t>> {
        self.enter(Phase::UnitPending)?;
        self.block.ffn_input(pending.binding)?;
        let result = unsafe { transport.collect_unit(link, pending.ticket, pending.shared, pending.destination).await? };
        ensure!(result.binding() == pending.binding, "prefill unit FFN result binding differs");
        let collect_us = (pending.started.elapsed().as_micros() as u64).saturating_sub(pending.shared_us);
        if self.capture_timing {
            let split = &mut self.ffn_split;
            split.remote_layers += 1;
            split.remote_routed_us += pending.routed_us;
            split.remote_dispatch_us += pending.dispatched_us - pending.routed_us;
            split.remote_shared_us += pending.shared_us - pending.dispatched_us;
            split.remote_collect_us += collect_us;
        }
        tracing::debug!(target: "cuteafd::timing", layer=self.layer, routed_us=pending.routed_us,
            dispatch_us=pending.dispatched_us-pending.routed_us, shared_us=pending.shared_us-pending.dispatched_us,
            collect_us, "target unit experts");
        self.phase = Phase::SharedReady;
        Ok(result)
    }
    pub fn query_output(&self) -> Result<AttentionQueryOutput<'_>> {
        ensure!(
            self.phase == Phase::Query,
            "backbone lane query unavailable"
        );
        self.query.output()
    }
    /// # Safety
    /// Request windows, sources, selected rows and sink obey the sparse attention
    /// owner's matching-layer and completed-producer contract. The returned FFN
    /// work keeps its input stable while routed dispatch and shared work proceed.
    pub unsafe fn attention_ffn(
        &mut self,
        sink: CuteafdDeviceBuffer,
        requests: &[AttentionRequest<'_>],
        selection: Option<&IndexSelectionOutput<'_>>,
    ) -> Result<LaneFfn<'_, 'w, 'a>> {
        ensure!(self.tp2_output.is_none(),"TP2 output requires cooperative attention completion");
        self.enter(Phase::Query)?;
        let query = self.query.output()?;
        let timing = std::time::Instant::now();
        let binding = query.binding()?;
        let tokens = query.tokens()?;
        let mut tail = AttentionTail { projection: &mut self.projection, block: &mut self.block,
            binding, tokens, frequencies: query.frequencies, split_output:false };
        let result = unsafe { self.sparse.as_mut().context("direct attention requires full-head mode")?
            .execute_query_graph(&query, sink, requests, selection, &mut tail) };
        if let Err(error) = result { self.block.reset(); self.phase = Phase::Invalid; return Err(error); }
        let values = self.block.graph_normalized_storage(tokens.len());
        let input = unsafe { self.block.complete_queued_ffn(values)? };
        tracing::debug!(target: "cuteafd::timing", layer=self.layer, rows=query.rows,
            total_us=timing.elapsed().as_micros() as u64, "target attention chain");
        self.phase = Phase::Ffn;
        Ok(LaneFfn {
            input,
            usage_phase: self.usage_phase,
            cooperative: false,
            shared: &mut self.shared,
            router: &mut self.router,
            library: self.weights.library,
            phase: &mut self.phase,
            route_capture: if self.capture_routes { Some(&mut self.route_capture) } else { None },
            ffn_split: if self.capture_timing { Some(&mut self.ffn_split) } else { None },
            l2: self.l2.as_ref().filter(|l2| l2.step == Step::Decode && l2.solo),
        })
    }
    /// # Safety
    /// Keep this batch's window/source producers, admitted cache slots and index
    /// selection storage alive and immutable until the returned owner completes
    /// or drops. Peer lanes may mutate only disjoint request slots/page claims.
    pub unsafe fn enqueue_attention_indexed_ffn(&mut self, sink: CuteafdDeviceBuffer,
        cache: &crate::families::deepseek_v41::v41_backbone_cache::CacheAttention<'_>,
        index: &crate::families::deepseek_v41::v41_index_lane::IndexLane<'_, '_>) -> Result<PendingLaneFfn<'_, 'w, 'a>> {
        self.enter(Phase::Query)?;
        let selection = if self.layer >= 2 { Some(index.output(self.layer, cache)?) } else { None };
        unsafe { self.enqueue_attention_with_selection(sink,cache,selection.as_ref()) }
    }
    /// # Safety
    /// Retain all cache/query/selection storage until the returned consumer completes or drains.
    pub unsafe fn enqueue_attention_cached_ffn(&mut self,sink:CuteafdDeviceBuffer,
        cache:&crate::families::deepseek_v41::v41_backbone_cache::CacheAttention<'_>,selection:Option<&IndexSelectionOutput<'_>>)
        ->Result<PendingLaneFfn<'_,'w,'a>> {
        self.enter(Phase::Query)?;
        unsafe { self.enqueue_attention_with_selection(sink,cache,selection) }
    }
    /// # Safety
    /// Keep the bank, query, proposals and selection alive until completion or
    /// cancellation. All producers and committed replica publications are ready.
    pub unsafe fn enqueue_attention_replicated_ffn(&mut self,sink:CuteafdDeviceBuffer,
        bank:&crate::families::deepseek_v41::v41_backbone_cache::BackboneCache<'_>,cache:&crate::families::deepseek_v41::v41_backbone_cache::CacheAttention<'_>,
        index:Option<&crate::families::deepseek_v41::v41_index_lane::IndexLane<'_, '_>>)->Result<PendingLaneFfn<'_,'w,'a>> {
        if self.dual_sparse.is_none() {
            return match index { Some(index)=>unsafe { self.enqueue_attention_indexed_ffn(sink,cache,index) },
                None=>unsafe { self.enqueue_attention_cached_ffn(sink,cache,None) } };
        }
        self.enter(Phase::Query)?;
        // The first two layers use only SWA and never produce an index selection.
        let selection=if self.layer>=2 {
            Some(index.context("attention index lane missing")?.output(self.layer,cache)?)
        } else { None };
        let mut pending=PendingLaneFfn { lane:Some(self),values:None };
        let lane=pending.lane.as_deref_mut().unwrap();
        let query=lane.query.output()?;
        unsafe { lane.dual_sparse.as_mut().unwrap().enqueue_cached_owned(&query,sink,bank,cache,selection.as_ref())?; }
        Ok(pending)
    }
    unsafe fn enqueue_attention_with_selection(&mut self,sink:CuteafdDeviceBuffer,
        cache:&crate::families::deepseek_v41::v41_backbone_cache::CacheAttention<'_>,selection:Option<&IndexSelectionOutput<'_>>)
        ->Result<PendingLaneFfn<'_,'w,'a>> {
        ensure!(selection.is_some() == (self.layer >= 2), "attention index selection presence differs");
        let requests = cache.attention_requests();
        let query = self.query.output()?;
        let binding = query.binding()?;
        query.tokens()?;
        // Construct the guard before submitting so partial failures and unwinding
        // drain before any external query/cache/selection owner can be reused.
        let mut pending = PendingLaneFfn { lane: Some(self), values: None };
        let lane = pending.lane.as_deref_mut().unwrap();
        let query = lane.query.output()?;
        let mut tail = AttentionTail { projection: &mut lane.projection, block: &mut lane.block,
            binding, tokens: query.tokens()?, frequencies: query.frequencies, split_output:lane.tp2_output.is_some() };
        if unsafe { lane.sparse.as_mut().context("full-head attention wave absent")?
            .enqueue_query_prepared(&query, sink, &requests, selection, true, Some(&mut tail))? }.is_some() {
            pending.values = Some(lane.block.graph_normalized_storage(query.rows));
        }
        Ok(pending)
    }

    /// Produce learned index selections from this lane's completed query.
    /// # Safety
    /// Cache proposals correspond to the same admitted query batch, with all
    /// producers complete and no external writes racing these owners.
    pub unsafe fn select_index(
        &self,
        index: &mut crate::families::deepseek_v41::v41_index_lane::IndexLane<'_, '_>,
        cache: &crate::families::deepseek_v41::v41_backbone_cache::CacheAttention<'_>,
    ) -> Result<()> {
        let query = self.query_output()?;
        unsafe { index.select(&query, cache) }
    }
    /// Reuse the nearest learned selection, checking it against this cache batch.
    /// # Safety
    /// Same completed-producer and matching-sink contract as attention_cached_ffn.
    pub unsafe fn attention_indexed_ffn(
        &mut self,
        sink: CuteafdDeviceBuffer,
        cache: &crate::families::deepseek_v41::v41_backbone_cache::CacheAttention<'_>,
        index: &crate::families::deepseek_v41::v41_index_lane::IndexLane<'_, '_>,
    ) -> Result<LaneFfn<'_, 'w, 'a>> {
        let selection = if self.layer >= 2 { Some(index.output(self.layer, cache)?) } else { None };
        unsafe { self.attention_cached_ffn(sink, cache, selection.as_ref()) }
    }
    /// Execute attention from one cache-bank batch. The bank view pins all
    /// request leases and proposal buffers through the completed attention call.
    /// # Safety
    /// Sink and selection match this layer; producers have drained and no
    /// external writes race the cache/query buffers (as for attention_ffn).
    pub unsafe fn attention_cached_ffn(
        &mut self,
        sink: CuteafdDeviceBuffer,
        cache: &crate::families::deepseek_v41::v41_backbone_cache::CacheAttention<'_>,
        selection: Option<&IndexSelectionOutput<'_>>,
    ) -> Result<LaneFfn<'_, 'w, 'a>> {
        let requests = cache.attention_requests();
        unsafe { self.attention_ffn(sink, &requests, selection) }
    }
    /// # Safety
    /// Result is the completed shared plus routed reduction for the exact FFN
    /// binding and row order published by attention_ffn.
    pub unsafe fn finish_ffn(
        &mut self,
        binding: QueryBinding,
        result: CuteafdDeviceBuffer,
    ) -> Result<BlockOutput<'_>> {
        self.enter(Phase::SharedReady)?;
        unsafe { self.block.finish_ffn(binding, result)?; }
        self.record_layer_finish();
        self.phase = Phase::Complete;
        self.block.output()
    }
    /// # Safety
    /// Same completed result and exclusive lane contract as finish_ffn, retained
    /// through cooperative completion or cancellation drain.
    pub async unsafe fn finish_ffn_cooperative(&mut self, binding: QueryBinding,
        result: CuteafdDeviceBuffer) -> Result<BlockOutput<'_>> {
        self.enter(Phase::SharedReady)?;
        let handoff=self.weights.placement.is_some() && self.layer<39
            && self.weights.layers[self.layer+1].device.id != self.block.inputs()[0].device_id;
        unsafe { if handoff { self.block.finish_ffn_for_handoff_cooperative(binding,result).await?; }
            else { self.block.finish_ffn_cooperative(binding, result).await?; } }
        self.record_layer_finish();
        self.phase = Phase::Complete;
        self.block.output()
    }
    #[cfg(test)]
    pub async unsafe fn check_queued_finish(&mut self, binding: QueryBinding,
        result: CuteafdDeviceBuffer) -> Result<()> {
        ensure!(self.phase == Phase::SharedReady, "test FFN phase differs");
        unsafe { self.block.check_queued_finish(binding, result).await }
    }
    /// The stream carrying this lane's mHC FFN finish (the block's output).
    pub fn finish_stream(&self) -> *mut std::ffi::c_void { self.block.finish_stream() }
    pub fn output(&self) -> Result<BlockOutput<'_>> {
        ensure!(
            self.phase == Phase::Complete,
            "backbone lane output unavailable"
        );
        self.block.output()
    }
    #[cfg(test)]
    pub fn trace_stream(&self) -> *mut std::ffi::c_void { self.block.trace_stream() }
    /// Keep every decode-row graph shape once captured (sticky): speculative
    /// verification varies its row count every round, with or without route capture.
    /// Route ids (router ring and per-layer capture) and, with them, the
    /// pass timing: per-layer CUDA events and the FFN stage split. Disabling
    /// after a pass keeps that pass's routes and marks for reading.
    pub fn set_route_capture(&mut self, enabled: bool) {
        if enabled { return self.set_capture(Capture { routes: true, timing: true }); }
        self.capture_routes = false;
        self.capture_timing = false;
        self.router.set_ring_capture(false);
    }
    /// Before a pass: route ids for pricing or replay, timing only for pricing
    /// or explicit profiling. Always clears the previous pass's marks, so an
    /// untimed pass reports no layer times rather than stale ones.
    pub fn set_capture(&mut self, capture: Capture) {
        let Capture { routes, timing } = capture;
        self.capture_routes = routes;
        self.capture_timing = timing;
        self.router.set_ring_capture(routes);
        if routes {
            self.route_capture.resize_with(40, Vec::new);
            for rows in &mut self.route_capture { rows.clear(); }
        }
        self.layer_clock.reset();
        self.ffn_split = FfnSplit::default();
    }
    pub fn captured_routes(&self) -> &[Vec<[u32; 6]>] { &self.route_capture }
    /// After a device-ordered pass drained: the ring-captured local layers'
    /// routes into the capture; returns those layers.
    pub fn captures_routes(&self) -> bool { self.capture_routes }
    pub fn drain_route_ring(&mut self) -> Result<Vec<usize>> {
        if !self.capture_routes { return Ok(Vec::new()); }
        self.router.drain_ring(&mut self.route_capture)
    }
    /// After a failed or cancelled pass: drops its ring captures (see
    /// `BackboneRouterWave::discard_ring`).
    pub fn discard_route_ring(&mut self) -> Result<()> { self.router.discard_ring() }
    /// Host FFN stage split of the last captured pass on this lane.
    pub fn captured_ffn_split(&self) -> FfnSplit { self.ffn_split }
    /// Opt-in TP2 attention or projection owners, whose peer transfers are
    /// host-ordered and therefore not stage-chained.
    pub fn uses_peer_projection(&self) -> bool {
        self.dual_sparse.is_some() || self.tp2_query.is_some() || self.tp2_output.is_some()
    }
    /// Device time per layer of the captured pass, once its work completed.
    pub fn layer_clock(&self) -> &LayerClock<'a> { &self.layer_clock }
    /// Mark the arrival of the current layer's input from the other GPU.
    pub fn record_layer_entry(&mut self) {
        let capture = Capture { routes: self.capture_routes, timing: self.capture_timing };
        // SAFETY: this lane owns the live finish stream and the pass's unread clock.
        unsafe { capture.record(&mut self.layer_clock, self.layer, self.block.finish_stream(), true); }
    }
    fn record_layer_finish(&mut self) {
        let capture = Capture { routes: self.capture_routes, timing: self.capture_timing };
        // SAFETY: as `record_layer_entry`.
        unsafe { capture.record(&mut self.layer_clock, self.layer, self.block.finish_stream(), false); }
    }
    pub fn route_capture_enabled(&self) -> bool { self.capture_routes }
    pub fn install_attention_plan(&mut self, plan: cuteafd_core::coordinator_programs::AttentionReductionPlan) -> Result<()> {
        if let Some(dual) = &mut self.dual_sparse { dual.install_attention_plan(plan) }
        else { self.sparse.as_mut().context("attention wave absent")?.install_attention_plan(plan) }
    }
    pub fn install_expert_usage(&mut self, usage: Option<std::rc::Rc<cuteafd_ffi::expert_usage::ExpertUsage<'a>>>) {
        self.router.install_expert_usage(usage);
    }
    /// Every EXL3 matrix of the lane on `rows` rows, through the waves that run them.
    #[cfg(test)]
    pub fn run_matrices(&mut self, rows: u32) -> Result<()> {
        // SAFETY: for the mock library, which launches nothing.
        unsafe {
            self.query.execute(rows)?;
            self.projection.execute(rows)?;
            if let Some(shared) = &mut self.shared { shared.execute(rows)?; }
        }
        Ok(())
    }
    pub fn attention_decode(&self) -> bool {
        matches!(self.usage_phase, cuteafd_ffi::expert_usage::UsagePhase::Decode)
    }
    pub fn set_step(&mut self, step: Step) {
        self.usage_phase = if step == Step::Decode { cuteafd_ffi::expert_usage::UsagePhase::Decode }
            else { cuteafd_ffi::expert_usage::UsagePhase::Prefill };
        if let Some(dual) = &mut self.dual_sparse { dual.set_step(step); }
        else if let Some(sparse) = &mut self.sparse { sparse.set_step(step); }
        // Prefill never prefetches: its own work fills the exchange.
        if let Some(l2) = &mut self.l2 { l2.step = step; }
    }
    pub fn reserve_sparse_decode_rows(&mut self, rows: usize) -> Result<()> {
        if let Some(dual)=&mut self.dual_sparse { dual.reserve_decode_rows(rows) }
        else { self.sparse.as_mut().context("attention wave absent")?.reserve_decode_rows(rows) }
    }
    /// Reserve adaptive route history during planning, before lane execution.
    pub fn reserve_route_capture(&mut self, layers: std::ops::Range<usize>, rows: usize) -> Result<()> {
        ensure!(layers.end <= 40 && rows <= 4096, "route history reservation exceeds model bounds");
        self.route_capture.resize_with(40, Vec::new);
        for layer in layers {
            self.route_capture[layer].reserve(rows);
        }
        Ok(())
    }
    /// Opt-in diagnostic at a completed layer boundary; never used by normal serving.
    pub fn trace_output(&self, directory: &std::path::Path) -> Result<()> {
        let output = self.output()?;
        let stream = self.block.finish_stream();
        for (name, buffer) in [("residual", output.residual), ("pre", output.pre)] {
            crate::shared::activation_trace::write_device(self.weights.library, directory, output.layer, name, buffer, stream)?;
        }
        Ok(())
    }
    pub fn advance(&mut self) -> Result<()> {
        self.enter(Phase::Complete)?;
        ensure!(self.layer < 39, "backbone lane is at final layer");
        let next = &self.weights.layers[self.layer + 1];
        ensure!(next.device.id == self.block.inputs()[0].device_id, "next layer needs a peer handoff");
        self.query.rebind(&next.query)?;
        self.projection.rebind(&next.projection)?;
        if let Some(shared) = &mut self.shared { shared.rebind(next.shared.as_ref().context("local shared weights absent")?)?; }
        self.router.rebind(&next.router)?;
        self.block.advance(&next.hc)?;
        self.layer += 1;
        self.phase = Phase::Prepared;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::read_official_v41_catalog;

    #[test]
    fn tp2_ffn_startup_records_without_running_and_releases_the_block() -> Result<()> {
        use crate::families::deepseek_v41::v41_block::ffn_fixture;
        use crate::shared::decode_graph::device::{Basis, Cycle, Preference, Site};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let weights = BackboneHcWeights::fixture(&library)?;
        let projected = crate::shared::memory::DeviceAllocation::new(&library, 10240, crate::shared::memory::TEST)?;
        let mut block = ffn_fixture::block(&library, weights.tensors())?;
        let stream = block.finish_stream();
        let idle = block.ffn_graph_state();
        // A failed begin, a memory refusal while recording, and success.
        for (case, status) in [12, 14, 0].into_iter().enumerate() {
            let mut graphs = Tp2FfnGraphs::new(Device { library: &library, id: 0 });
            graphs.bank.attach_device(&library, -1595_100 - case as i32, 100, Site { name: "tp2-ffn-startup",
                cycle: Cycle::Wave, preference: Preference::Capture, bootstrap: 10, basis: Basis::Bytes,
                spans_devices: false })?;
            fixture.configure_capture(&library, status)?;
            let ran = fixture.ran_operations(&library)?;
            // SAFETY: this bank drops before all captured operands. No launch occurs.
            let result = unsafe { graphs.capture_startup(&mut block, &weights, 1, projected.buffer, stream) };
            assert_eq!(result.is_err(), status == 12, "status {status}: {result:?}");
            assert_eq!(graphs.bank.get_shape(0, &weights, 1).is_some(), status == 0);
            assert_eq!(block.ffn_graph_state(), idle);
            assert_eq!(fixture.ran_operations(&library)?, ran);
        }
        Ok(())
    }

    /// #894, two RTX: the FFN tail's graph is captured after its warmup. Without memory for it the
    /// warmup's output and block phase stand, nothing runs again, and the key cools down.
    #[test]
    fn tp2_ffn_keeps_its_warmup_when_the_capture_finds_no_memory() -> Result<()> {
        use crate::families::deepseek_v41::v41_block::ffn_fixture;
        use crate::shared::decode_graph::device::{Basis, Cycle, Preference, Site};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let weights = BackboneHcWeights::fixture(&library)?;
        let binding = QueryBinding::new(0)?;
        let projected = crate::shared::memory::DeviceAllocation::new(&library, 10240, crate::shared::memory::TEST)?;
        library.copy_h2d(projected.buffer, &vec![3; 10240])?;
        // Out of memory at begin, while recording, at the end and while instantiating.
        for (case, status) in [13, 14, cuteafd_ffi::CUTEAFD_STATUS_ALLOCATION_FAILED, 15].into_iter().enumerate() {
            let mut block = ffn_fixture::block(&library, weights.tensors())?;
            ffn_fixture::prepare(&library, &mut block, binding)?;
            let stream = block.finish_stream();
            // SAFETY: the fixture retains initialized operands through this test.
            let values = unsafe { block.enqueue_ffn(binding, 1, projected.buffer, stream)? };
            let (warmed, expected) = (block.ffn_graph_state(), ffn_fixture::output(&library, &block)?);
            let mut graphs = Tp2FfnGraphs::new(Device { library: &library, id: 0 });
            graphs.bank.attach_device(&library, -894_100 - case as i32, 100, Site { name: "tp2-ffn-oom",
                cycle: Cycle::Wave, preference: Preference::Capture, bootstrap: 10, basis: Basis::Bytes,
                spans_devices: false })?;
            let ran = fixture.ran_operations(&library)?;
            for attempt in 0..3 {
                // Memory is back for the later attempts: only the cooldown keeps them from capturing.
                fixture.configure_capture(&library, if attempt == 0 { status } else { 0 })?;
                // SAFETY: as above; the fixture's warmup has completed.
                unsafe { graphs.capture_ready(&mut block, &weights, binding, 1, projected.buffer, stream)?; }
                graphs.bank.cache_measured(0);
                assert_eq!(graphs.bank.len(), 0, "status {status} attempt {attempt}");
                assert_eq!(block.ffn_graph_state(), warmed, "status {status} attempt {attempt}");
            }
            assert_eq!(fixture.ran_operations(&library)?, ran, "status {status}: the step ran once, in its warmup");
            assert_eq!(ffn_fixture::output(&library, &block)?, expected);
            // SAFETY: the warmup is complete and its values were not reused.
            unsafe { block.complete_queued_ffn(values)?; }
        }
        Ok(())
    }

    #[test]
    fn startup_prefill_rearms_only_successfully_selected_idle_lanes() -> Result<()> {
        for initial in [Phase::Idle, Phase::WindowSelectedIdle] {
            let mut phase = initial;
            rearm_startup_prefill(&mut phase)?;
            assert_eq!(phase, Phase::Idle);
        }
        for initial in [Phase::Invalid, Phase::Prepared, Phase::Query, Phase::Ffn,
            Phase::UnitPending, Phase::SharedReady, Phase::Complete] {
            let mut phase = initial;
            assert!(rearm_startup_prefill(&mut phase).is_err());
            assert_eq!(phase, initial);
        }
        let source = include_str!("v41_backbone_lane.rs");
        let select = source.split("pub fn select_window(").nth(1).unwrap()
            .split("#[cfg(test)]").next().unwrap();
        assert!(select.contains("if was_idle { self.phase = Phase::WindowSelectedIdle; }"));
        assert!(select.find("self.window = window;").unwrap()
            < select.find("self.phase = Phase::WindowSelectedIdle").unwrap());
        Ok(())
    }

    #[test]
    fn startup_warms_the_shared_expert_for_every_width_the_router_warms() {
        // A width warmed for the router and query sites but not the shared
        // expert still captures backbone.shared eagerly inside timed work.
        let lane = include_str!("v41_backbone_lane.rs");
        let startup = lane.split("fn capture_startup_kind(").nth(1).unwrap()
            .split("pub fn workspace_bytes(").next().unwrap();
        let per_width = startup.split("for &rows in prewarm {").nth(1).unwrap()
            .split("if step == Step::Prefill { continue; }").next().unwrap();
        assert!(per_width.contains("self.router.capture_startup(rows as u32)?"));
        assert!(per_width.contains("shared.capture_startup(rows as u32)?"),
            "startup warms router/query widths without the backbone.shared graph");
        let shared = include_str!("v41_backbone_shared.rs").split("#[cfg(test)]\nmod").next().unwrap();
        assert!(shared.contains("pub fn capture_startup(&mut self, rows: u32)"));
    }

    #[test]
    fn replay_capture_never_drains_layer_events_without_profiling() -> Result<()> {
        let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let mut clock = LayerClock::new(&library, 2)?;
        for profiling in [false, true] {
            clock.reset();
            let before = fixture.events()?;
            let capture = Capture { routes: true, timing: profiling };
            // SAFETY: the CPU fixture accepts a synthetic stream and owns all events.
            unsafe {
                capture.record(&mut clock, 0, std::ptr::null_mut(), true);
                capture.record(&mut clock, 0, std::ptr::null_mut(), false);
                capture.record(&mut clock, 1, std::ptr::null_mut(), false);
            }
            let after = fixture.events()?;
            let calls = &after[before.len()..];
            assert_eq!(calls.matches('R').count(), if profiling { 3 } else { 0 });
            assert_eq!(calls.matches('S').count(), if profiling { 3 } else { 0 });
            assert_eq!(clock.read().iter().any(Option::is_some), profiling);
        }
        Ok(())
    }

    #[test]
    fn l2_plan_prefetches_the_next_layer_only_on_the_gpu_holding_both() {
        let ranges = |layer: usize| vec![((0x1000_0000 + (layer << 24)) as *const std::ffi::c_void, layer << 20)];
        // One RTX: every layer but the last prefetches its successor.
        let one = next_layer_plan(&[0; 40], 0, ranges);
        assert_eq!(one.len(), 40);
        assert!((0..39).all(|layer| one[layer] == ranges(layer + 1)));
        assert!(one[39].is_empty());
        // Two RTX split at layer 20: GPU0's lane stops before the handoff and
        // never plans GPU1's layers; GPU1's lane starts at the handoff.
        let devices: Vec<i32> = (0..40).map(|layer| i32::from(layer >= 20)).collect();
        let first = next_layer_plan(&devices, 0, ranges);
        assert!((0..19).all(|layer| first[layer] == ranges(layer + 1)));
        assert!((19..40).all(|layer| first[layer].is_empty()));
        let second = next_layer_plan(&devices, 1, ranges);
        assert!((0..20).all(|layer| second[layer].is_empty()));
        assert!((20..39).all(|layer| second[layer] == ranges(layer + 1)));
        assert!(second[39].is_empty());
    }

    #[test]
    fn lane_ffn_cancellation_and_failure_do_not_publish_completion() {
        use std::{
            future::Future,
            task::{Context, Poll, Waker},
        };
        let mut context = Context::from_waker(Waker::noop());
        let mut phase = Phase::Ffn;
        // An unpolled future has dispatched nothing and leaves work available.
        drop(complete_ffn(
            &mut phase,
            std::future::pending::<Result<()>>(),
        ));
        assert_eq!(phase, Phase::Ffn);
        let mut work = Box::pin(complete_ffn(
            &mut phase,
            std::future::pending::<Result<()>>(),
        ));
        assert!(work.as_mut().poll(&mut context).is_pending());
        drop(work);
        assert_eq!(phase, Phase::Invalid);
        let touched = std::cell::Cell::new(false);
        let mut work = Box::pin(complete_ffn(&mut phase, async {
            touched.set(true);
            Ok(())
        }));
        assert!(matches!(
            work.as_mut().poll(&mut context),
            Poll::Ready(Err(_))
        ));
        drop(work);
        assert!(!touched.get());
        phase = Phase::Ffn;
        let mut work = Box::pin(complete_ffn(&mut phase, async {
            anyhow::bail!("shared/reduction failure")
        }));
        let result: Poll<Result<()>> = work.as_mut().poll(&mut context);
        assert!(matches!(result, Poll::Ready(Err(_))));
        drop(work);
        assert_eq!(phase, Phase::Invalid);
        phase = Phase::Ffn;
        let mut work = Box::pin(complete_ffn(&mut phase, async { Ok(17) }));
        assert!(matches!(
            work.as_mut().poll(&mut context),
            Poll::Ready(Ok(17))
        ));
        drop(work);
        assert_eq!(phase, Phase::SharedReady);
    }

    #[test]
    fn official_lane_budget_rejects_before_device_allocation() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_LANE_PLAN_LIBRARY") else {
            eprintln!("skip lane planning test: CUTEAFD_LANE_PLAN_LIBRARY unset");
            return Ok(());
        };
        let model = std::env::var_os("CUTEAFD_LANE_PLAN_MODEL")
            .ok_or_else(|| anyhow::anyhow!("CUTEAFD_LANE_PLAN_MODEL required"))?;
        let library = unsafe { NativeLibrary::load(path)? };
        let catalog =
            read_official_v41_catalog(std::path::Path::new(&model))?;
        // Checkpoint payload extents plus the native AOT packed-scale metadata.
        let weight_bytes = BackboneLaneWeights::device_bytes(&library, &catalog)?;
        assert_eq!(weight_bytes, 6_896_423_360);
        let rejected = BackboneLaneWeights::load(&library, &catalog, weight_bytes - 1, 1024 * 1024);
        assert!(rejected
            .err()
            .unwrap()
            .to_string()
            .contains("weights exceed budget"));
        let empty = BackboneLaneWeights {
            library: &library,
            layers: vec![],
            placement: None,
            split_query_b: false,
            split_output_b: false,
        };
        // Native AOT variants supply scratch extents; validate budget boundaries
        // against this library instead of totals from an older export build.
        for capacity in [1, cuteafd_core::V41_VERIFY_ROWS as u32, 4096] {
            let groups = BackboneLane::workspace_bytes(&library, capacity)?;
            let total: usize = groups.iter().sum();
            // Both paths must reject without attempting a CUDA allocation. The
            // CPU-only qualification container exposes no GPU devices.
            let rejected = BackboneLane::new(&empty, capacity, total - 1);
            assert!(rejected
                .err()
                .unwrap()
                .to_string()
                .contains("lane exceeds budget"));
            let rejected = BackboneLane::new(&empty, capacity, total);
            assert!(rejected
                .err()
                .unwrap()
                .to_string()
                .contains("all 40 layers"));
            eprintln!(
                "PASS capacity={capacity} groups={groups:?} workspace_bytes={total} budget_guard"
            );
        }
        for capacity in [0, 4097, u32::MAX] {
            assert!(BackboneLane::workspace_bytes(&library, capacity).is_err());
        }
        eprintln!("PASS official forty-layer weight budget={weight_bytes}; CPU-only planning and allocation guards");
        Ok(())
    }
}

#[cfg(test)]
impl BackboneLaneWeights<'_> {
    pub fn visit(&self, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        for (layer, w) in self.layers.iter().enumerate() {
            let p = |part: &str| format!("gpu{}.layers.{layer}.{part}.", w.device.id);
            w.hc.visit(&p("hc"), f);
            w.query.visit(&p("query"), f);
            w.projection.visit(&p("output"), f);
            if let Some(shared) = &w.shared { shared.visit(&p("shared"), f); }
            w.router.visit(&p("router"), f);
        }
    }
}

#[cfg(test)]
mod split_output_tests {
    /// Every lane constructor that can later take an output split (private
    /// `new_inner` and shared-storage `on_storage`) owns its TP2 FFN graph
    /// owner when the weights split output_b; `complete` refuses without it
    /// (Astra review of 15b4ad52a: on_storage set None, so any
    /// --tp2-output-projection serve failed on its first prefill unit).
    #[test]
    fn every_lane_constructor_owns_the_tp2_ffn_graph_owner_for_split_output() {
        let source = include_str!("v41_backbone_lane.rs");
        let owner = "tp2_ffn_graphs: weights.split_output_b.then(||Tp2FfnGraphs::new(first.device)),";
        for constructor in ["fn new_inner(", "pub fn on_storage("] {
            let start = source.find(constructor).unwrap();
            let body = &source[start..start + source[start..].find("\n    }\n").unwrap()];
            assert!(body.contains(owner), "{constructor} lacks the TP2 FFN graph owner");
        }
        let dropped = ["tp2_ffn_graphs", ": None"].concat();
        assert_eq!(source.matches(dropped.as_str()).count(), 0, "a lane constructor drops the graph owner");
    }
}

#[cfg(test)]
mod storage_bytes_tests {
    use super::*;
    #[test]
    fn lane_storage_bytes_equal_composed_allocation_groups() {
        for placed in [false, true] {
            let groups=LaneStorage::allocation_groups(8192,123,456,789,111,222,placed);
            assert_eq!(
                groups,
                [
                    2 * cuteafd_core::aligned_device::aligned_64k_backing_bytes(8192 * 112752),
                    123,
                    456,
                    if placed { 0 } else { 789 },
                    111,
                    222
                ]
            );
        }
    }
    #[test]
    #[ignore = "requires the installed native kernel manifests"]
    fn wp7_storage_bytes_table() -> Result<()> {
        use crate::families::deepseek_v41::{
            v41_backbone_router::BackboneRouterStorage,
            v41_backbone_shared::{BackboneSharedStorage,tp2::Storage as SharedTp2},
            v41_shared_ffn::SharedFfnStorage,
            v41_sparse_attention::{SparseAttentionStorage,dual::DualAttentionStorage},
            v41_projection_tp2::{Storage as Projection,Kind},
            v41_experts::tp2_ffn::Storage as Ffn,
            v41_attention_output::AttentionOutputStorage};
        use crate::shared::experts::rtx::pair::{OwnerPair,OwnerPolicy};
        // SAFETY: the canonical runner supplies the sealed native library.
        let lib=unsafe {NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)?};
        let geometry=cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        for (k,u) in [(2,4096),(3,2752),(4,2048)] {
            let r=8192;
            let mut emit=|name:&str,new:usize,old:usize|eprintln!("WP7_BYTES k={k} unit={u} {name} new={new} old={}",old*k);
            emit("router",BackboneRouterStorage::storage_bytes(r,u)?,BackboneRouterStorage::storage_bytes(u,u)?);
            emit("shared_ffn",SharedFfnStorage::storage_bytes(&lib,u)?,SharedFfnStorage::storage_bytes(&lib,u)?);
            emit("backbone_shared",BackboneSharedStorage::storage_bytes(&lib,r,u)?,BackboneSharedStorage::storage_bytes(&lib,u,u)?);
            emit("sparse64",SparseAttentionStorage::<'_,64>::storage_bytes(u as usize)?,SparseAttentionStorage::<'_,64>::storage_bytes(u as usize)?);
            for (gpu,(new,old)) in DualAttentionStorage::storage_bytes(u as usize)?.into_iter().zip(DualAttentionStorage::storage_bytes(u as usize)?).enumerate() {
                emit(&format!("dual_gpu{gpu}"),new,old);
            }
            for kind in [Kind::QueryB,Kind::OutputB] {
                for (gpu,bytes) in Projection::storage_bytes(&lib,kind,u,0)?.into_iter().enumerate() {
                    emit(&format!("projection_{kind:?}_gpu{gpu}"),bytes,bytes);
                }
            }
            emit("shared_tp2",SharedTp2::storage_bytes(&lib,r,u)?,SharedTp2::storage_bytes(&lib,u,u)?);
            emit("tp2_ffn_mxfp4",Ffn::storage_bytes(&lib,r,u,false)?,Ffn::storage_bytes(&lib,u,u,false)?);
            emit("output",AttentionOutputStorage::storage_bytes(&lib,r,u,false)?,AttentionOutputStorage::storage_bytes(&lib,u,u,false)?);
            let exact=OwnerPair::device_bytes_for(&lib,u,geometry,OwnerPolicy::native(&lib,false)?)?;
            eprintln!("WP7_OWNER k={k} unit={u} exact={exact}");
            let new=LaneStorage::storage_bytes(&lib,r,u,false,false,false)?.into_iter().sum::<usize>();
            let old=LaneStorage::storage_bytes(&lib,u,u,false,false,false)?.into_iter().sum::<usize>();
            emit("lane_unplaced",new,old);
        }
        Ok(())
    }
}
