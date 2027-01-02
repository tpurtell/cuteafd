//! Static dispatch for independent verification lanes in either GPU layout.
use crate::families::deepseek_v41::v41_core_matrix::Step;
use super::{CacheStage, DistributedTargetPass, NativeTp4Wave, RequestBatch, Requests,
    Result, TargetCache, TargetPass};
use crate::families::deepseek_v41::v41_target_head::{SampledTargetRows, TargetSamplingRowRequest};
use crate::shared::memory::device::DeviceOwner;
use std::cell::RefCell;

/// Futures remain concrete: selecting a layout does not box lane work or add a
/// common stream. Each implementation retains its own device/transport owners.
pub trait VerificationTarget<'a>: TargetCache<'a> {
    type Transport;
    fn experts<'t>(transport: &'t mut Self::Transport) -> &'t mut NativeTp4Wave<'a>;
    fn visit_lane_graphs(&mut self, visit: &mut crate::shared::decode_graph::device::GraphVisitor<'_>) -> Result<()>;
    /// Native library for lane completion events (every rank shares it).
    fn graph_library(&self) -> Result<&'a cuteafd_ffi::NativeLibrary>;
    fn set_route_capture(&mut self, enabled: bool) -> Result<()>;
    /// Route ids and/or pass timing (layer clock, FFN stage split).
    fn set_capture(&mut self, capture: crate::families::deepseek_v41::v41_backbone_lane::Capture) -> Result<()>;
    /// Keep decode-row graph shapes once captured, for speculative rounds
    /// whose row count varies (route capture also enables it).
    /// Whether the next pass may run device-ordered (`CUTEAFD_V41_DEVICE`).
    fn set_device_order(&mut self, on: bool);
    /// Whether the next pass may prefetch into L2 during its Spark exchanges
    /// (`--l2-prefetch`; only while the other lane is idle).
    fn set_l2_prefetch(&mut self, on: bool);
    fn captured_routes(&self) -> &[Vec<[u32; 6]>];
    /// FFN completion instant of each layer of the last captured pass.
    fn captured_layer_us(&self) -> Vec<Option<f64>>;
    /// Host FFN stage split of the last captured pass.
    fn captured_ffn_split(&self) -> crate::families::deepseek_v41::v41_backbone_lane::FfnSplit;
    async unsafe fn execute_shared(&mut self, requests: &RefCell<&mut Requests<'a>>,
        batch: &mut RequestBatch, transport: &mut Self::Transport, placement: u64,
        selected: &[usize]) -> Result<()>;
    async unsafe fn execute_shared_greedy(&mut self, requests: &RefCell<&mut Requests<'a>>,
        batch: &mut RequestBatch, transport: &mut Self::Transport, placement: u64,
        selected: &[usize]) -> Result<Vec<(u32, f32)>>;
    /// Whether this layout can select rows on the device at all.
    ///
    /// A layout without the sampled terminal must never be routed into it: the
    /// default `execute_shared_sampled` bails, and bailing would fail a whole
    /// lane round that the CPU path handles today. Callers gate on this and
    /// keep the CPU fallback. Chunk 1 implements the terminal only for
    /// [`TargetPass`]; `DistributedTargetPass` is a documented limitation to be
    /// implemented later.
    ///
    /// This is an associated const rather than a method so the two layouts'
    /// capability is a property of the type, which lets a test pin it without
    /// constructing a GPU-owning pass.
    const SUPPORTS_SAMPLED_TERMINAL: bool = false;
    /// Run one verification pass and select every row on the device with the
    /// v4.1 target-sampler (K1). Only used when every row of the round is
    /// greedy (including constrained greedy), which is what chunk 1 supports.
    async unsafe fn execute_shared_sampled(&mut self, requests: &RefCell<&mut Requests<'a>>,
        batch: &mut RequestBatch, transport: &mut Self::Transport, placement: u64,
        selected: &[usize], sampling: &[TargetSamplingRowRequest], masks: Option<&[u32]>,
        mask_words: usize, ordered_rows: bool) -> Result<()> {
        let _ = (requests, batch, transport, placement, selected, sampling, masks, mask_words,
            ordered_rows);
        anyhow::bail!("this target layout has no device-selected sampling terminal")
    }
    /// Take the device-selected rows published by
    /// [`Self::execute_shared_sampled`].
    fn sampled_rows(&mut self) -> Result<SampledTargetRows> {
        anyhow::bail!("this target layout publishes no sampled rows")
    }
    /// Download full logits for a subset of the sampled rows, in the same order.
    async fn download_sampled_rows(&mut self, rows: &SampledTargetRows,
        selection: &[usize]) -> Result<Vec<u8>> {
        let _ = (rows, selection);
        anyhow::bail!("this target layout cannot download sampled rows")
    }
    async fn download_logits(&mut self, batch: &RequestBatch, rows: &[usize]) -> Result<Vec<u8>>;
    fn enqueue_cache_commit(&mut self, requests: &Requests<'a>, batch: &RequestBatch,
        accepted: &[u32]) -> Result<()>;
    fn poll_cache_commit(&self) -> Result<bool>;
    fn abort_cache_commit(&mut self, requests: &mut Requests<'a>) -> Result<()>;
    fn discard(&mut self, batch: &mut RequestBatch) -> Result<()>;
    /// `#1520` Step 4 Option C3 pinned-map speculative round hooks (no-op on layouts without
    /// online expert caching).
    fn begin_online_round(transport: &mut Self::Transport) {
        let _ = transport;
    }
    fn pump_online_transfers(transport: &mut Self::Transport) -> Result<()> {
        let _ = transport;
        Ok(())
    }
    fn end_online_round(transport: &mut Self::Transport) {
        let _ = transport;
    }
    fn tick_online_cache(transport: &mut Self::Transport) -> Result<()> {
        let _ = transport;
        Ok(())
    }
    /// Notify the `#1722` / `#2361` `decode_on_card` share rule of the round's active decode request count.
    fn decoding_online_requests(transport: &mut Self::Transport, requests: usize) {
        let _ = (transport, requests);
    }
    /// Before a server's first step: from now on that rule decides which cached experts the card computes in decode. On two
    /// cards both get the same set.
    fn enable_online_decode_share(transport: &mut Self::Transport) -> Result<()> {
        let _ = transport;
        Ok(())
    }
}

impl<'a> VerificationTarget<'a> for TargetPass<'_, 'a> {
    fn visit_lane_graphs(&mut self, visit: &mut crate::shared::decode_graph::device::GraphVisitor<'_>) -> Result<()> {
        self.visit_graph_banks(visit)
    }
    fn graph_library(&self) -> Result<&'a cuteafd_ffi::NativeLibrary> { self.library() }
    type Transport = NativeTp4Wave<'a>;
    fn experts<'t>(transport: &'t mut Self::Transport) -> &'t mut NativeTp4Wave<'a> { transport }
    fn set_device_order(&mut self, on: bool) { TargetPass::set_device_order(self, on) }
    fn set_l2_prefetch(&mut self, on: bool) { TargetPass::set_l2_prefetch(self, on) }
    const SUPPORTS_SAMPLED_TERMINAL: bool = true;
    fn set_route_capture(&mut self, enabled: bool) -> Result<()> {
        TargetPass::set_route_capture(self, enabled); Ok(())
    }
    fn set_capture(&mut self, capture: crate::families::deepseek_v41::v41_backbone_lane::Capture) -> Result<()> {
        TargetPass::set_capture(self, capture); Ok(())
    }
    fn captured_routes(&self) -> &[Vec<[u32; 6]>] { TargetPass::captured_routes(self) }
    fn captured_layer_us(&self) -> Vec<Option<f64>> { TargetPass::captured_layer_us(self) }
    fn captured_ffn_split(&self) -> crate::families::deepseek_v41::v41_backbone_lane::FfnSplit { TargetPass::captured_ffn_split(self) }
    async unsafe fn execute_shared(&mut self, requests: &RefCell<&mut Requests<'a>>,
        batch: &mut RequestBatch, transport: &mut Self::Transport, placement: u64,
        selected: &[usize]) -> Result<()> {
        unsafe { TargetPass::execute_shared(self, requests, batch, transport, placement, selected).await?; }
        Ok(())
    }
    async unsafe fn execute_shared_greedy(&mut self, requests: &RefCell<&mut Requests<'a>>,
        batch: &mut RequestBatch, transport: &mut Self::Transport, placement: u64,
        selected: &[usize]) -> Result<Vec<(u32, f32)>> {
        unsafe { TargetPass::execute_shared_greedy(self, requests, batch, transport, placement, selected).await }
    }
    async unsafe fn execute_shared_sampled(&mut self, requests: &RefCell<&mut Requests<'a>>,
        batch: &mut RequestBatch, transport: &mut Self::Transport, placement: u64,
        selected: &[usize], sampling: &[TargetSamplingRowRequest], masks: Option<&[u32]>,
        mask_words: usize, ordered_rows: bool) -> Result<()> {
        unsafe {
            TargetPass::execute_shared_sampled(self, requests, batch, transport, placement,
                selected, sampling, masks, mask_words, ordered_rows).await
        }
    }
    fn sampled_rows(&mut self) -> Result<SampledTargetRows> { TargetPass::sampled_rows(self) }
    async fn download_sampled_rows(&mut self, rows: &SampledTargetRows,
        selection: &[usize]) -> Result<Vec<u8>> {
        TargetPass::download_sampled_rows(self, rows, selection).await
    }
    async fn download_logits(&mut self, batch: &RequestBatch, rows: &[usize]) -> Result<Vec<u8>> {
        TargetPass::download_logits(self, batch, rows).await
    }
    fn enqueue_cache_commit(&mut self, requests: &Requests<'a>, batch: &RequestBatch,
        accepted: &[u32]) -> Result<()> { TargetPass::enqueue_cache_commit(self, requests, batch, accepted) }
    fn poll_cache_commit(&self) -> Result<bool> { TargetPass::poll_cache_commit(self) }
    fn abort_cache_commit(&mut self, requests: &mut Requests<'a>) -> Result<()> {
        TargetPass::abort_cache_commit(self, requests)
    }
    fn discard(&mut self, batch: &mut RequestBatch) -> Result<()> { TargetPass::discard(self, batch) }
    fn begin_online_round(transport: &mut Self::Transport) {
        transport.begin_online_round();
    }
    fn pump_online_transfers(transport: &mut Self::Transport) -> Result<()> {
        transport.pump_online_transfers()
    }
    fn end_online_round(transport: &mut Self::Transport) {
        transport.end_online_round();
    }
    fn tick_online_cache(transport: &mut Self::Transport) -> Result<()> {
        transport.tick_online_cache()
    }
    fn decoding_online_requests(transport: &mut Self::Transport, requests: usize) {
        transport.decoding(requests);
    }
    fn enable_online_decode_share(transport: &mut Self::Transport) -> Result<()> {
        transport.enable_decode_share()
    }
}

impl<'a> VerificationTarget<'a> for DistributedTargetPass<'_, 'a> {
    fn visit_lane_graphs(&mut self, visit: &mut crate::shared::decode_graph::device::GraphVisitor<'_>) -> Result<()> {
        self.visit_graph_banks(visit)
    }
    fn graph_library(&self) -> Result<&'a cuteafd_ffi::NativeLibrary> { self.library() }
    type Transport = DeviceOwner<'a, NativeTp4Wave<'a>>;
    fn experts<'t>(transport: &'t mut Self::Transport) -> &'t mut NativeTp4Wave<'a> { transport.get_mut() }
    fn set_device_order(&mut self, on: bool) { DistributedTargetPass::set_device_order(self, on) }
    fn set_l2_prefetch(&mut self, on: bool) { DistributedTargetPass::set_l2_prefetch(self, on) }
    const SUPPORTS_SAMPLED_TERMINAL: bool = true;
    async unsafe fn execute_shared_sampled(&mut self, requests: &RefCell<&mut Requests<'a>>,
        batch: &mut RequestBatch, transport: &mut Self::Transport, placement: u64,
        selected: &[usize], sampling: &[TargetSamplingRowRequest], masks: Option<&[u32]>,
        mask_words: usize, ordered_rows: bool) -> Result<()> {
        anyhow::ensure!(batch.cache()?.stage() == CacheStage::Full, "verification requires full phase");
        unsafe {
            self.execute(requests, batch, transport, placement, selected, None, None, false, Step::Decode).await?;
            self.sample_head(sampling, masks, mask_words, ordered_rows).await
        }
    }
    fn sampled_rows(&mut self) -> Result<SampledTargetRows> { self.take_sampled() }
    async fn download_sampled_rows(&mut self, rows: &SampledTargetRows,
        selection: &[usize]) -> Result<Vec<u8>> {
        self.download_sampled(rows, selection).await
    }
    fn set_route_capture(&mut self, enabled: bool) -> Result<()> {
        DistributedTargetPass::set_route_capture(self, enabled)
    }
    fn set_capture(&mut self, capture: crate::families::deepseek_v41::v41_backbone_lane::Capture) -> Result<()> {
        DistributedTargetPass::set_capture(self, capture)
    }
    fn captured_routes(&self) -> &[Vec<[u32; 6]>] { DistributedTargetPass::captured_routes(self) }
    fn captured_layer_us(&self) -> Vec<Option<f64>> { DistributedTargetPass::captured_layer_us(self) }
    fn captured_ffn_split(&self) -> crate::families::deepseek_v41::v41_backbone_lane::FfnSplit { DistributedTargetPass::captured_ffn_split(self) }
    async unsafe fn execute_shared(&mut self, requests: &RefCell<&mut Requests<'a>>,
        batch: &mut RequestBatch, transport: &mut Self::Transport, placement: u64,
        selected: &[usize]) -> Result<()> {
        anyhow::ensure!(batch.cache()?.stage() == CacheStage::Full, "verification requires full phase");
        unsafe { self.execute(requests, batch, transport, placement, selected, None, None, false, Step::Decode).await }
    }
    async unsafe fn execute_shared_greedy(&mut self, requests: &RefCell<&mut Requests<'a>>,
        batch: &mut RequestBatch, transport: &mut Self::Transport, placement: u64,
        selected: &[usize]) -> Result<Vec<(u32, f32)>> {
        anyhow::ensure!(batch.cache()?.stage() == CacheStage::Full, "verification requires full phase");
        unsafe { self.execute(requests, batch, transport, placement, selected, None, None, true, Step::Decode).await?; }
        self.greedy_output(batch)
    }
    async fn download_logits(&mut self, batch: &RequestBatch, rows: &[usize]) -> Result<Vec<u8>> {
        DistributedTargetPass::download_logits(self, batch, rows).await
    }
    fn enqueue_cache_commit(&mut self, requests: &Requests<'a>, batch: &RequestBatch,
        accepted: &[u32]) -> Result<()> { DistributedTargetPass::enqueue_cache_commit(self, requests, batch, accepted) }
    fn poll_cache_commit(&self) -> Result<bool> { DistributedTargetPass::poll_cache_commit(self) }
    fn abort_cache_commit(&mut self, requests: &mut Requests<'a>) -> Result<()> {
        DistributedTargetPass::abort_cache_commit(self, requests)
    }
    fn discard(&mut self, batch: &mut RequestBatch) -> Result<()> { DistributedTargetPass::discard(self, batch) }
    fn begin_online_round(transport: &mut Self::Transport) {
        transport.get_mut().begin_online_round();
    }
    fn pump_online_transfers(transport: &mut Self::Transport) -> Result<()> {
        transport.get_mut().pump_online_transfers()
    }
    fn end_online_round(transport: &mut Self::Transport) {
        transport.get_mut().end_online_round();
    }
    fn tick_online_cache(transport: &mut Self::Transport) -> Result<()> {
        transport.get_mut().tick_online_cache()
    }
    fn decoding_online_requests(transport: &mut Self::Transport, requests: usize) {
        transport.get_mut().decoding(requests);
    }
    fn enable_online_decode_share(transport: &mut Self::Transport) -> Result<()> {
        transport.get_mut().enable_decode_share()
    }
}
