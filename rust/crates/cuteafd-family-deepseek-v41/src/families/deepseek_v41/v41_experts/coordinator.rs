//! One coordinator wave owns TP route planes through final native reduction.
use crate::shared::memory::Tag;
use super::{DeviceAllocation, LoadStream};
use anyhow::{ensure, Context, Result};
use crate::shared::experts::cache::{Boundary, Next};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_transport::expert::{SparkExperts, V41_PARTIAL_ROW_BYTES};

enum V41LinkInner<'a> {
    Live(crate::shared::spark_intake::SparkLink<'a>),
    #[cfg(test)]
    Mock {
        exchange: Option<crate::shared::spark_waves::test_support::MockExchange<'a>>,
        closed: bool,
        device: i32,
        capacity: u32,
        world_size: usize,
    },
}

/// A Spark link with V4.1's request contract. Decode lanes each own one;
/// prefill units share one link whose return slots hold the in-flight units
/// (PLAN "Prefill contract": one transport, N waves).
pub struct V41Link<'a> {
    inner: V41LinkInner<'a>,
}
impl<'a> V41Link<'a> {
    pub fn new(link: crate::shared::spark_intake::SparkLink<'a>) -> Self {
        Self {
            inner: V41LinkInner::Live(link),
        }
    }
    #[cfg(test)]
    pub(crate) fn from_mock(
        exchange: crate::shared::spark_waves::test_support::MockExchange<'a>,
        device: i32,
        capacity: u32,
        world_size: usize,
    ) -> Self {
        Self {
            inner: V41LinkInner::Mock {
                exchange: Some(exchange),
                closed: false,
                device,
                capacity,
                world_size,
            },
        }
    }
    #[cfg(test)]
    pub(crate) fn take_captured(
        &self,
    ) -> Vec<crate::shared::spark_waves::test_support::CapturedWave> {
        match &self.inner {
            V41LinkInner::Live(_) => Vec::new(),
            V41LinkInner::Mock { exchange, .. } => exchange
                .as_ref()
                .map_or_else(Vec::new, |mock| mock.take_captured()),
        }
    }
    /// The one prefill link: `slots` return slots of `unit_rows` rows.
    pub fn prefill(library: &'a NativeLibrary, transport: SparkExperts, slots: usize, unit_rows: u32)
        -> Result<Self> {
        let ranks = transport.world_size();
        library.v41_compact_reducer()?.require_rank_count(ranks as u32)?;
        let timing = crate::families::deepseek_v41::v41_native_serve::protocol_v2_timing();
        Ok(Self::new(crate::shared::spark_intake::SparkLink::from_transport_waves(library, transport,
            V41_PARTIAL_ROW_BYTES as usize, crate::shared::spark_intake::IntakePreference::Probed, slots, unit_rows,
            timing)?))
    }
    /// Device bytes of the prefill link's intake: every rank's partial-sum
    /// plane over its `reserve_rows` (slots x unit) rows.
    pub fn prefill_device_bytes(reserve_rows: usize, ranks: usize,
        format: cuteafd_core::SparkReplyFormat) -> Result<usize> {
        ensure!((1..=8).contains(&ranks) && reserve_rows > 0, "invalid V4.1 prefill link geometry");
        usize::try_from(cuteafd_loader_placement::serving_capacity::prefill_return_bytes_with_format(
            1, reserve_rows as u64, ranks as u64, 5120, format)?).context("prefill link budget overflow")
    }
    pub fn link(&mut self) -> &mut crate::shared::spark_intake::SparkLink<'a> {
        match &mut self.inner {
            V41LinkInner::Live(link) => link,
            #[cfg(test)]
            V41LinkInner::Mock { .. } => panic!("mock V41Link has no live SparkLink"),
        }
    }
    pub fn capacity(&self) -> u32 {
        match &self.inner {
            V41LinkInner::Live(link) => link.capacity(),
            #[cfg(test)]
            V41LinkInner::Mock { capacity, .. } => *capacity,
        }
    }
    pub fn device(&self) -> i32 {
        match &self.inner {
            V41LinkInner::Live(link) => link.device(),
            #[cfg(test)]
            V41LinkInner::Mock { device, .. } => *device,
        }
    }
    pub fn world_size(&self) -> usize {
        match &self.inner {
            V41LinkInner::Live(link) => link.world_size(),
            #[cfg(test)]
            V41LinkInner::Mock { world_size, .. } => *world_size,
        }
    }
    #[cfg(test)]
    fn wait_mock_landed(&self, ticket: &crate::shared::spark_waves::WaveTicket) -> Result<()> {
        if let V41LinkInner::Mock {
            exchange: Some(mock),
            ..
        } = &self.inner
        {
            mock.wait_landed(ticket)?;
        }
        Ok(())
    }

    fn exchange(&mut self) -> Result<&mut crate::shared::spark_waves::Waves<'a>> {
        match &mut self.inner {
            V41LinkInner::Live(link) => link.exchange(),
            #[cfg(test)]
            V41LinkInner::Mock { exchange, closed, .. } => {
                ensure!(!*closed, "mock V41Link exchange closed");
                exchange
                    .as_mut()
                    .map(|mock| &mut mock.waves)
                    .context("mock V41Link exchange closed")
            }
        }
    }
    pub(crate) fn is_live(&self) -> bool {
        matches!(self.inner, V41LinkInner::Live(_))
    }
    pub fn has_outstanding_waves(&self) -> bool {
        match &self.inner {
            V41LinkInner::Live(link) => link.has_outstanding_waves(),
            #[cfg(test)]
            V41LinkInner::Mock { exchange, closed, .. } => {
                !*closed && exchange.as_ref().is_some_and(|mock| mock.waves.has_outstanding())
            }
        }
    }
    /// The link's exchange releases its device waits
    /// (a cancelled prefill unit chain, before its drain); the call's failure
    /// then resets the link ([`Self::reset_connections`]).
    pub fn release_waits(&mut self) {
        match &mut self.inner {
            V41LinkInner::Live(link) => link.release_waits(),
            #[cfg(test)]
            V41LinkInner::Mock { exchange, .. } => {
                if let Some(mock) = exchange.as_mut() {
                    mock.waves.release_waits();
                }
            }
        }
    }
    pub(crate) fn close_exchange(&mut self) {
        match &mut self.inner {
            V41LinkInner::Live(link) => link.close_exchange(),
            #[cfg(test)]
            V41LinkInner::Mock { exchange, closed, .. } => {
                *closed = true;
                if let Some(mock) = exchange.as_mut() {
                    mock.close_worker();
                }
            }
        }
    }
    pub fn reset_connections(&mut self) -> Result<()> {
        match &mut self.inner {
            V41LinkInner::Live(link) => link.reset_connections(),
            #[cfg(test)]
            V41LinkInner::Mock { .. } => Ok(()),
        }
    }
    /// Opt in to masked decode route staging (`RouteStaging::with_masks`, `#1520` §5.4)
    /// before [`Self::bootstrap`].
    pub fn enable_masked_routes(&mut self) -> Result<()> {
        match &mut self.inner {
            V41LinkInner::Live(link) => link.enable_masked_routes(),
            #[cfg(test)]
            V41LinkInner::Mock { .. } => Ok(()),
        }
    }
    /// Attach a lock-free `#1520` Step 3 [`WaveRouteObserver`] before [`Self::bootstrap`].
    pub fn set_route_observer(
        &mut self,
        observer: std::sync::Arc<crate::shared::experts::cache::WaveRouteObserver>,
    ) -> Result<()> {
        match &mut self.inner {
            V41LinkInner::Live(link) => link.set_route_observer(observer),
            #[cfg(test)]
            V41LinkInner::Mock { .. } => Ok(()),
        }
    }
    /// Opens reply planes at capacity without naming or executing an expert layer.
    pub fn bootstrap(&mut self, nvfp4: bool) -> Result<()> {
        match &mut self.inner {
            V41LinkInner::Live(link) => {
                let dtype = if nvfp4 {
                    cuteafd_transport::ExpertV2Dtype::Bf16
                } else {
                    cuteafd_transport::ExpertV2Dtype::Fp8E4m3Ue8m0K32
                };
                let mut shape =
                    cuteafd_transport::SparkSessionShape::new(link.capacity(), 5120, 6, dtype)?;
                shape.flags |= cuteafd_transport::expert::EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
                link.bootstrap(&shape)
            }
            #[cfg(test)]
            V41LinkInner::Mock { .. } => Ok(()),
        }
    }
}

pub struct NativeTp4Wave<'a> {
    /// The lane's own link (decode lanes); `None` for a prefill-only slot,
    /// whose units send on the shared prefill link.
    link: Option<V41Link<'a>>,
    // Drop drains the stream before fields release any GPU allocations.
    stream: LoadStream<'a>,
    output: DeviceAllocation<'a>,
    library: &'a NativeLibrary,
    ready_rows: Option<u32>,
    /// Declared BEFORE `local` so `OnlineStepDriver`'s `GpuRepackExecutor` drops strictly
    /// before the GPU expert weight arena (`local`).
    partial: Option<crate::shared::experts::cache::PartialExpertCache<'a>>,
    /// When set (partial-cache starts), restricts [`Self::has_local_layer`] strictly to
    /// whole-pinned layers (`0..P`), so partial layers stay remote/unmasked in prefill and
    /// route through masked decode overlap in decode.
    whole_pinned_layers: Option<std::collections::BTreeSet<usize>>,
    local: Option<super::local::LocalExpertWave<'a>>,
    tp2: Option<Box<super::tp2_ffn::Wave<'a>>>,
    #[cfg(test)]
    watch: PagingWatch,
}

/// Gets the half, the expert map (`None` without online swaps), when the server comes back, and the number of decode steps so far.
#[cfg(test)]
pub(crate) type IdleWatch = Box<dyn FnMut(Boundary, Option<&crate::shared::experts::cache::OnlineStepDriver<'_>>, &Next, usize)>;

/// What the tests of expert paging see and break at the step boundaries.
#[cfg(test)]
#[derive(Default)]
struct PagingWatch {
    /// The numbers of requests given to the rule for the decode share, by rounds and by the map check.
    requests: Vec<usize>,
    /// How many sets the rule for the decode share had changed, wherever `pins` are noted.
    sets: Vec<u64>,
    /// How long every transfer pump waits first, so that what is due falls due there.
    pump_pause: std::time::Duration,
    /// Pins on the expert map, and its epoch, at every transfer pump, step start and step end.
    pins: Vec<(usize, u64)>,
    /// The next boundary operation that fails: `pump`, `tick`, or a half of the idle boundary, `idle` or `order`.
    fail: Option<&'static str>,
    /// Called behind every boundary of an idle server.
    idle: Option<IdleWatch>,
}

impl<'a> NativeTp4Wave<'a> {
    fn own_link(&mut self) -> Result<&mut V41Link<'a>> {
        self.link.as_mut().context("prefill-only slot has no Spark link of its own")
    }
    pub fn spark_world(&self) -> usize { self.link.as_ref().map_or(0, V41Link::world_size) }

    pub fn install_local(&mut self, wave: super::local::LocalExpertWave<'a>) -> Result<()> {
        ensure!(self.local.is_none() && self.tp2.is_none(), "local expert lane already installed");
        self.local = Some(wave);
        Ok(())
    }
    /// Restricts [`Self::has_local_layer`] strictly to `whole_pinned` (used on prefill slots
    /// sharing a unified FITQ 2.0 weight arena that also contains partial decode layers).
    pub fn set_whole_pinned_layers(&mut self, whole_pinned: std::collections::BTreeSet<usize>) -> Result<()> {
        if let Some(local) = self.local.as_ref() {
            for &layer in &whole_pinned {
                ensure!(
                    local.contains(layer),
                    "V4.1 whole-pinned layer {layer} missing from installed local expert wave"
                );
            }
        } else if let Some(tp2) = self.tp2.as_ref() {
            for &layer in &whole_pinned {
                ensure!(
                    tp2.contains(layer),
                    "V4.1 whole-pinned layer {layer} missing from installed TP2 expert wave"
                );
            }
        }
        self.whole_pinned_layers = Some(whole_pinned);
        Ok(())
    }
    /// Install `#1579` / `#1750` partial/online FITQ 2.0 expert cache state on decode lane 0
    /// (supporting both 1×RTX `local` and 2×RTX paired `tp2` expert lanes).
    pub fn install_partial_cache(
        &mut self,
        partial: crate::shared::experts::cache::PartialExpertCache<'a>,
        whole_pinned: std::collections::BTreeSet<usize>,
    ) -> Result<()> {
        ensure!(self.partial.is_none(), "partial expert cache already installed");
        let (expected_cards, contains_layer): (usize, Box<dyn Fn(usize) -> bool + '_>) =
            if let Some(local) = self.local.as_ref() {
                (1, Box::new(move |layer| local.contains(layer)))
            } else if let Some(tp2) = self.tp2.as_ref() {
                (2, Box::new(move |layer| tp2.contains(layer)))
            } else {
                anyhow::bail!("partial expert cache requires an installed local or TP2 expert wave");
            };
        ensure!(
            partial.card_count() == expected_cards,
            "partial expert cache card count {} != wave card count {expected_cards}",
            partial.card_count()
        );
        ensure!(
            partial.hot_plus_shared().buffer.device_id == self.output.buffer.device_id,
            "partial expert cache hot_plus_shared device {} != wave landing device {}",
            partial.hot_plus_shared().buffer.device_id,
            self.output.buffer.device_id
        );
        for &layer in &whole_pinned {
            ensure!(
                contains_layer(layer),
                "whole-pinned layer {layer} missing from installed expert wave"
            );
            ensure!(
                !partial.layers().contains_key(&layer),
                "layer {layer} cannot be both whole-pinned and partial"
            );
        }
        for &layer in partial.layers().keys() {
            ensure!(
                contains_layer(layer),
                "partial cached layer {layer} missing from installed expert wave"
            );
        }
        self.whole_pinned_layers = Some(whole_pinned);
        self.partial = Some(partial);
        Ok(())
    }
    pub fn enable_masked_routes(&mut self) -> Result<()> {
        self.own_link()?.enable_masked_routes()
    }
    pub fn set_route_observer(
        &mut self,
        observer: std::sync::Arc<crate::shared::experts::cache::WaveRouteObserver>,
    ) -> Result<()> {
        self.own_link()?.set_route_observer(observer)
    }
    pub fn local_fitq2_swap_target(
        &self,
        layer: usize,
    ) -> Result<Option<crate::shared::experts::cache::Fitq2LayerDeviceTarget>> {
        match self.local.as_ref() {
            Some(local) => local.fitq2_swap_target(layer),
            None => Ok(None),
        }
    }
    pub fn tp2_fitq2_swap_target(
        &self,
        card: usize,
        layer: usize,
    ) -> Result<Option<crate::shared::experts::cache::Fitq2LayerDeviceTarget>> {
        match self.tp2.as_ref() {
            Some(tp2) => tp2.fitq2_swap_target(card, layer),
            None => Ok(None),
        }
    }
    pub fn local_immutable_exl3_weights(
        &self,
    ) -> Result<crate::shared::experts::rtx::exl3::Exl3Tp2Weights<'a>> {
        self.local
            .as_ref()
            .context("local expert wave missing")?
            .immutable_exl3_weights()
    }
    pub fn tp2_immutable_exl3_weights(
        &self,
        card: usize,
    ) -> Result<crate::shared::experts::rtx::exl3::Exl3Tp2Weights<'a>> {
        self.tp2
            .as_ref()
            .context("TP2 expert wave missing")?
            .immutable_exl3_weights(card)
    }
    /// Step-boundary `#1520` / `#1750` multi-card, multi-stream metadata sync before layer 0 of a
    /// 2× RTX decode/verify step (no-op in `static` mode).
    ///
    /// # Safety
    /// Every stream in `lane_streams` (`[gpu0_lane_stream, gpu1_lane_stream]`) must be live on its
    /// card through completion; pair any `Some(token)` with [`Self::end_online_step_tp2`].
    pub unsafe fn begin_online_step_tp2(
        &mut self,
        lane_streams: [*mut std::ffi::c_void; 2],
    ) -> Result<Option<(crate::shared::experts::cache::SwapEpoch, usize)>> {
        let Some(partial) = self.partial.as_mut() else {
            return Ok(None);
        };
        ensure!(
            !lane_streams[0].is_null() && !lane_streams[1].is_null(),
            "TP2 online step requires non-null per-card router streams"
        );
        let tp2 = self.tp2.as_ref().context("TP2 online step requires TP2 expert wave")?;
        let [ffn0, rank0] = tp2.routed_streams(0)?;
        let [ffn1, rank1] = tp2.routed_streams(1)?;
        let r0 = [lane_streams[0], ffn0, rank0];
        let r1 = [lane_streams[1], ffn1, rank1];
        let cards = [
            crate::shared::experts::cache::CardStepStreams::new(ffn0, &r0),
            crate::shared::experts::cache::CardStepStreams::new(self.stream.raw, &r1),
        ];
        // SAFETY: caller guarantees live per-card lane streams; `tp2` and `self.stream` stay live
        // through step completion and drain before drop.
        unsafe { partial.begin_step_multi_streams(&cards) }
    }
    /// Step-boundary multi-stream completion fence for a 2× RTX decode/verify step (no-op in `static`).
    ///
    /// # Safety
    /// `token` must be the exact unreleased token from [`Self::begin_online_step_tp2`].
    pub unsafe fn end_online_step_tp2(
        &mut self,
        token: Option<(crate::shared::experts::cache::SwapEpoch, usize)>,
        lane_streams: [*mut std::ffi::c_void; 2],
    ) -> Result<()> {
        let Some(token) = token else {
            return Ok(());
        };
        let Some(partial) = self.partial.as_mut() else {
            return Ok(());
        };
        ensure!(
            !lane_streams[0].is_null() && !lane_streams[1].is_null(),
            "TP2 online step end requires non-null per-card router streams"
        );
        let tp2 = self.tp2.as_ref().context("TP2 online step requires TP2 expert wave")?;
        let [ffn0, rank0] = tp2.routed_streams(0)?;
        let [ffn1, rank1] = tp2.routed_streams(1)?;
        let r0 = [lane_streams[0], ffn0, rank0];
        let r1 = [lane_streams[1], ffn1, rank1];
        let cards = [
            crate::shared::experts::cache::CardStepStreams::new(ffn0, &r0),
            crate::shared::experts::cache::CardStepStreams::new(self.stream.raw, &r1),
        ];
        // SAFETY: paired with `begin_online_step_tp2` over the exact same per-card stream sets.
        unsafe { partial.end_step_multi_streams(token, &cards) }
    }
    /// Drain BOTH cards' TP2 online publication streams (`ffn0` on GPU 0 and `self.stream` on GPU 1)
    /// when a `begin_online_step_tp2` call fails mid-publication.
    pub fn synchronize_tp2_publish(&self) -> Result<()> {
        let mut first_err: Option<anyhow::Error> = None;
        if let Some(tp2) = self.tp2.as_ref() {
            if let Err(err) = tp2.stream(0).drain() {
                first_err = Some(err);
            }
        }
        let landing = crate::shared::memory::device::Device {
            library: self.library,
            id: self.output.buffer.device_id,
        };
        if let Err(err) = landing.run(|| self.synchronize()) {
            if first_err.is_none() {
                first_err = Some(err);
            }
        }
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
    /// Enable the `#1722` / `#2361` adaptive `decode_on_card` share loop (no-op without online swaps). A server with one card
    /// does, one with two cards does not yet (`VerificationTarget::enable_online_decode_share`).
    pub fn enable_decode_share(&mut self) -> Result<()> {
        let online = self
            .partial
            .as_mut()
            .and_then(crate::shared::experts::cache::PartialExpertCache::online_mut);
        online.map_or(
            Ok(()),
            crate::shared::experts::cache::OnlineStepDriver::enable_decode_share,
        )
    }
    /// Notify the `#1722` / `#2361` `decode_on_card` share loop of the active decode batch request count.
    pub fn decoding(&mut self, requests: usize) {
        if let Some(online) = self
            .partial
            .as_mut()
            .and_then(crate::shared::experts::cache::PartialExpertCache::online_mut)
        {
            online.decoding(requests);
            #[cfg(test)]
            self.watch.requests.push(requests);
        }
    }
    pub fn partial_layer_entry(&self, layer: usize) -> Option<(usize, bool)> {
        self.partial
            .as_ref()
            .and_then(|partial| partial.layers().get(&layer).copied())
    }
    pub fn has_partial_cache(&self) -> bool {
        self.partial.is_some()
    }
    #[cfg(test)]
    pub(crate) fn has_link(&self) -> bool {
        self.link.is_some()
    }
    #[cfg(test)]
    pub(crate) fn mock_take_captured(
        &self,
    ) -> Vec<crate::shared::spark_waves::test_support::CapturedWave> {
        self.link
            .as_ref()
            .map_or_else(Vec::new, V41Link::take_captured)
    }
    #[cfg(test)]
    pub(crate) fn partial_rtx_ids_buffer(&self) -> Option<CuteafdDeviceBuffer> {
        self.partial.as_ref().map(|p| p.rtx_ids().buffer)
    }
    #[cfg(test)]
    fn see_pins(&mut self) {
        let pins = self.partial_telemetry().map(|telemetry| (telemetry.active_map_pins, telemetry.current_epoch));
        self.watch.pins.extend(pins);
        let sets = self.online_experts().ok().and_then(|online| online.decode_share());
        self.watch.sets.extend(sets.map(|(_, changed)| changed));
    }
    #[cfg(test)]
    pub(crate) fn take_sets_seen(&mut self) -> Vec<u64> { std::mem::take(&mut self.watch.sets) }
    #[cfg(test)]
    pub(crate) fn pause_pumps(&mut self, pause: std::time::Duration) { self.watch.pump_pause = pause; }
    #[cfg(test)]
    pub(crate) fn take_pins_seen(&mut self) -> Vec<(usize, u64)> { std::mem::take(&mut self.watch.pins) }
    #[cfg(test)]
    pub(crate) fn fail_next(&mut self, operation: &'static str) { self.watch.fail = Some(operation); }
    #[cfg(test)]
    fn fail_injected(&mut self, operation: &str) -> Result<()> {
        ensure!(self.watch.fail.take_if(|fail| *fail == operation).is_none(), "injected {operation} failure");
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn watch_idle(&mut self, watch: Option<IdleWatch>) { self.watch.idle = watch; }
    #[cfg(test)]
    fn see_idle(&mut self, at: Boundary, next: &Next) {
        let (Some(mut watch), steps) = (self.watch.idle.take(), self.watch.requests.len()) else { return };
        watch(at, self.online_experts().ok().as_deref(), next, steps);
        self.watch.idle = Some(watch);
    }
    /// The device range the mock Sparks' replies land in.
    #[cfg(test)]
    pub(crate) fn mock_intake(&self) -> Option<CuteafdDeviceBuffer> {
        match &self.link.as_ref()?.inner {
            V41LinkInner::Mock { exchange, .. } => exchange.as_ref().map(|mock| mock.intake()),
            V41LinkInner::Live(_) => None,
        }
    }
    /// The streams of `card` that compute its halves of the experts.
    #[cfg(test)]
    pub(crate) fn tp2_streams(&self, card: usize) -> Result<[*mut std::ffi::c_void; 2]> { self.tp2.as_ref().context("TP2 expert wave missing")?.routed_streams(card) }
    /// The landing stream owned by this wave (`self.stream`).
    #[cfg(test)]
    pub(crate) fn landing_stream(&self) -> *mut std::ffi::c_void { self.stream.raw }
    #[cfg(test)]
    pub(crate) fn partial_card_rtx_ids_buffer(&self, card: usize) -> Option<CuteafdDeviceBuffer> {
        self.partial.as_ref().map(|p| p.card_rtx_ids(card).buffer)
    }
    #[cfg(test)]
    pub(crate) fn tp2_peer_ids_buffer(&self, card: usize) -> Result<CuteafdDeviceBuffer> {
        self.tp2
            .as_ref()
            .context("TP2 expert wave missing")?
            .peer_ids_buffer(card)
    }
    #[cfg(test)]
    pub(crate) fn partial_online_mut(
        &mut self,
    ) -> Option<&mut crate::shared::experts::cache::OnlineStepDriver<'a>> {
        self.partial
            .as_mut()
            .and_then(crate::shared::experts::cache::PartialExpertCache::online_mut)
    }
    #[cfg(test)]
    pub(crate) fn partial_cold_masks_buffer(&self) -> Option<CuteafdDeviceBuffer> {
        self.partial.as_ref().map(|p| p.cold_masks().buffer)
    }
    #[cfg(test)]
    pub(crate) fn partial_map_state(
        &self,
        card: bool,
    ) -> Result<Option<crate::shared::experts::cache::ExpertMapState>> {
        self.partial
            .as_ref()
            .map_or(Ok(None), |p| p.map_state(card))
    }
    pub(crate) fn partial_telemetry(
        &self,
    ) -> Option<crate::shared::experts::cache::OnlineCacheTelemetry> {
        self.partial
            .as_ref()
            .and_then(crate::shared::experts::cache::PartialExpertCache::telemetry)
    }
    /// The driver of the expert map; an error without online swaps.
    pub(crate) fn online_experts(&mut self) -> Result<&mut crate::shared::experts::cache::OnlineStepDriver<'a>> {
        self.partial.as_mut().and_then(crate::shared::experts::cache::PartialExpertCache::online_mut).context("this launch swaps no experts")
    }
    /// See [`OnlineStepDriver::map_verify`](crate::shared::experts::cache::OnlineStepDriver::map_verify).
    pub(crate) fn map_verify(&mut self, requests: usize) -> Result<()> {
        #[cfg(test)]
        self.watch.requests.push(requests);
        self.online_experts()?.map_verify(requests);
        Ok(())
    }
    #[cfg(test)]
    pub(crate) fn take_requests_seen(&mut self) -> Vec<usize> { std::mem::take(&mut self.watch.requests) }
    /// Step-boundary `#1520` Step 3 metadata sync on this wave's stream before layer 0 of a
    /// decode/verify step (no-op when `off` or `static`).
    ///
    /// # Safety
    /// Pair any `Some(token)` with [`Self::end_online_step`] before returning from the pass,
    /// including on error; `self` drains `self.stream` before drop.
    pub unsafe fn begin_online_step(
        &mut self,
    ) -> Result<Option<(crate::shared::experts::cache::SwapEpoch, usize)>> {
        #[cfg(test)]
        self.see_pins();
        let Some(partial) = self.partial.as_mut() else {
            return Ok(None);
        };
        // SAFETY: `self.stream` is the sole compute stream executing `split_routes_by_bitset`
        // and masked FITQ 2.0 local experts for all swappable partial layers, and stays live
        // until `NativeTp4Wave::drop` drains it.
        unsafe { partial.begin_step(self.stream.raw) }
    }
    /// Step-boundary completion fence recorded on this wave's stream after a decode/verify step.
    ///
    /// # Safety
    /// `token` must be the exact unreleased token from the matching [`Self::begin_online_step`].
    pub unsafe fn end_online_step(
        &mut self,
        token: Option<(crate::shared::experts::cache::SwapEpoch, usize)>,
    ) -> Result<()> {
        #[cfg(test)]
        self.see_pins();
        let Some(token) = token else {
            return Ok(());
        };
        let Some(partial) = self.partial.as_mut() else {
            return Ok(());
        };
        // SAFETY: paired with `begin_online_step` on `self.stream.raw`.
        unsafe { partial.end_step(token, self.stream.raw) }
    }
    /// Pin the resident-expert map snapshot across one draft + verify + commit round (Option C3).
    pub fn begin_online_round(&mut self) {
        if let Some(partial) = self.partial.as_mut() {
            partial.begin_round();
        }
    }
    /// Pump async `#1518` pull/repack transfers between draft and verify while keeping the
    /// pinned resident-expert map immutable (Option C3).
    pub fn pump_online_transfers(&mut self) -> Result<()> {
        #[cfg(test)]
        self.see_pins();
        #[cfg(test)]
        std::thread::sleep(self.watch.pump_pause);
        #[cfg(test)]
        self.fail_injected("pump")?;
        if let Some(partial) = self.partial.as_mut() {
            partial.pump_transfers()?;
        }
        Ok(())
    }
    /// Release the round-level map snapshot pin at the round boundary (Option C3).
    pub fn end_online_round(&mut self) {
        if let Some(partial) = self.partial.as_mut() {
            partial.end_round();
        }
    }
    /// Advance online swap policy & commit ready swaps at the unpinned round boundary.
    pub fn tick_online_cache(&mut self) -> Result<()> {
        #[cfg(test)]
        self.fail_injected("tick")?;
        if let Some(partial) = self.partial.as_mut() {
            partial.tick()?;
        }
        Ok(())
    }
    /// What an idle server does with the online expert map at `at`, and when it comes back. Nothing without one.
    pub fn at_expert_boundary(&mut self, at: Boundary) -> Result<Next> {
        #[cfg(test)]
        self.fail_injected(if at == Boundary::Idle { "idle" } else { "order" })?;
        let next = at.run(self.partial.as_mut().and_then(crate::shared::experts::cache::PartialExpertCache::online_mut))?;
        #[cfg(test)]
        self.see_idle(at, &next);
        Ok(next)
    }
    pub fn drain_online_repack_shutdown(&self) -> Result<()> {
        if let Some(partial) = self.partial.as_ref() {
            partial.drain_repack_shutdown()?;
        }
        Ok(())
    }
    pub fn has_local_layer(&self, layer: usize) -> bool {
        if let Some(whole_pinned) = self.whole_pinned_layers.as_ref() {
            return whole_pinned.contains(&layer);
        }
        self.local.as_ref().is_some_and(|wave| wave.contains(layer)) || self.has_tp2_layer(layer)
    }
    pub fn install_tp2(&mut self, wave: super::tp2_ffn::Wave<'a>) -> Result<()> {
        ensure!(self.local.is_none() && self.tp2.is_none(), "local expert lane already installed");
        self.tp2 = Some(Box::new(wave));
        Ok(())
    }
    /// Selects a prefill slot's rows in its TP2 FFN's shared planes, at rest
    /// (`shared::memory::row_window`); the reduce output is the slot's own.
    pub fn select_window(&mut self, window: crate::shared::memory::row_window::RowWindow) -> Result<()> {
        if let Some(tp2) = self.tp2.as_mut() { tp2.select_window(window)?; }
        Ok(())
    }
    #[cfg(test)]
    pub fn tp2_window(&self) -> Option<&crate::shared::memory::row_window::RowWindow> {
        self.tp2.as_ref().map(|tp2| tp2.window())
    }
    pub fn has_tp2_layer(&self, layer: usize) -> bool {
        self.tp2.as_ref().is_some_and(|wave| wave.contains(layer))
    }
    pub fn has_tp2_shared_layer(&self, layer: usize) -> bool {
        self.tp2.as_ref().is_some_and(|wave| wave.contains_shared(layer))
    }
    /// # Safety
    /// Input and router producers have completed. Both borrowed outputs remain
    /// immutable through this operation, including cancellation draining.
    pub async unsafe fn execute_tp2_ffn(&mut self, phase: cuteafd_ffi::expert_usage::UsagePhase, input: &crate::families::deepseek_v41::v41_block::FfnInput<'_>,
        routed: &crate::families::deepseek_v41::v41_backbone_router::RouterOutput<'_>) -> Result<NativeFfnOutput<'_>> {
        self.ready_rows = None;
        let binding = routed.binding()?;
        ensure!(binding == input.binding() && input.layer == routed.layer
            && input.tokens.len() == routed.rows as usize && input.tokens == routed.tokens,
            "TP2 FFN input/router identity mismatch");
        let tp2 = self.tp2.as_mut().context("TP2 expert lane missing")?;
        super::check_router_rows(routed.request_nvfp4(), tp2.uses_bf16_input())?;
        let values = unsafe { tp2
            .execute(phase, input.layer, routed.rows, input.values, routed.expert_input, routed.ids, routed.routing).await? };
        self.ready_rows = Some(routed.rows);
        Ok(NativeFfnOutput { values, binding, _owner: std::marker::PhantomData })
    }
    /// # Safety
    /// Completed router/shared buffers stay live and unmodified through drain.
    pub unsafe fn execute_local_ffn(&mut self, phase: cuteafd_ffi::expert_usage::UsagePhase,
        routed: &crate::families::deepseek_v41::v41_backbone_router::RouterOutput<'_>,
        shared: &crate::families::deepseek_v41::v41_backbone_shared::SharedOutput<'_>) -> Result<NativeFfnOutput<'_>> {
        self.ready_rows = None;
        let values = unsafe { self.local.as_mut().context("local expert lane missing")?.execute(phase, routed, shared)? };
        self.ready_rows = Some(routed.rows);
        Ok(NativeFfnOutput { values, binding: routed.binding()?, _owner: std::marker::PhantomData })
    }
    /// # Safety
    /// Completed router/shared inputs remain immutable until completion or drain.
    pub async unsafe fn execute_local_ffn_cooperative(&mut self, phase: cuteafd_ffi::expert_usage::UsagePhase,
        routed: &crate::families::deepseek_v41::v41_backbone_router::RouterOutput<'_>,
        shared: &crate::families::deepseek_v41::v41_backbone_shared::SharedOutput<'_>) -> Result<NativeFfnOutput<'_>> {
        self.ready_rows = None;
        let binding = routed.binding()?;
        let values = unsafe { self.local.as_mut().context("local expert lane missing")?
            .execute_cooperative(phase, routed, shared).await? };
        self.ready_rows = Some(routed.rows);
        Ok(NativeFfnOutput { values, binding, _owner: std::marker::PhantomData })
    }
    /// Admission invalidates prior output; completed RoCE sessions remain reusable.
    pub fn begin_request(&mut self) {
        self.ready_rows = None;
    }
    /// Releases this lane's queued Spark device waits (if it owns a Spark link)
    /// so an interrupted/failed pass can drain without blocking on a dead Spark.
    pub fn release_waits(&mut self) {
        if let Some(link) = self.link.as_mut() { link.release_waits(); }
    }
    /// Whether this lane's Spark link has any dispatched wave not yet landed.
    pub fn has_outstanding_waves(&self) -> bool {
        self.link.as_ref().is_some_and(V41Link::has_outstanding_waves)
    }
    /// Drains both cards' TP2 routed/rank streams when a TP2 expert lane is installed.
    pub fn drain_tp2_routed_streams(&self) -> Result<()> {
        match self.tp2.as_ref() {
            Some(tp2) => tp2.drain_routed_streams(),
            None => Ok(()),
        }
    }
    /// After a cancelled or failed pass whose streams drained: releases waits
    /// (if live or with outstanding waves), drains this wave's landing and TP2
    /// routed streams, stops the exchange, resets the connections and starts it again.
    pub fn reset_connections(&mut self) -> Result<()> {
        self.ready_rows = None;
        let landing = crate::shared::memory::device::Device {
            library: self.library,
            id: self.output.buffer.device_id,
        };
        if let Some(link) = self.link.as_mut() {
            if link.is_live() || link.has_outstanding_waves() {
                link.release_waits();
            }
        } else {
            return Ok(());
        }
        landing.run(|| self.synchronize())?;
        if let Some(tp2) = self.tp2.as_ref() {
            tp2.drain_routed_streams()?;
        }
        self.link.as_mut().map_or(Ok(()), V41Link::reset_connections)
    }
    /// Legacy TP4 upper-bound reservation (four rank planes), also sufficient
    /// for a legacy TP2 transport.
    pub fn device_bytes(capacity: u32) -> Result<usize> {
        Self::device_bytes_for(capacity, 4)
    }
    /// Reservation for exactly `ranks` physical rank planes plus the final
    /// output plane. Six-rank layouts need their own, larger reservation.
    pub fn device_bytes_for(capacity: u32, ranks: usize) -> Result<usize> {
        ensure!(
            capacity > 0 && capacity <= 4096,
            "invalid native TP wave capacity"
        );
        ensure!(
            (1..=8).contains(&ranks),
            "native TP wave requires one through eight ranks"
        );
        usize::try_from(cuteafd_loader_deepseek::placement::families::deepseek_v41::owners::transport_bytes(
            u64::from(capacity), ranks)?).context("native TP wave budget overflow")
    }
    pub fn new(
        library: &'a NativeLibrary,
        transport: SparkExperts,
        available_bytes: usize,
    ) -> Result<Self> {
        let capacity = transport.capacity();
        let world_size = transport.world_size();
        ensure!(
            (1..=8).contains(&world_size),
            "native TP wave requires one through eight ranks"
        );
        ensure!(
            Self::device_bytes_for(capacity, world_size)? <= available_bytes,
            "native TP wave exceeds device budget"
        );
        let reducer = library.v41_compact_reducer()?;
        // Prove the exact physical-rank reduction is available before any plane
        // or output allocation. Legacy two-rank transports also fail here rather
        // than at their first request.
        reducer.require_rank_count(world_size as u32)?;
        let timing = crate::families::deepseek_v41::v41_native_serve::protocol_v2_timing();
        let link = V41Link::new(crate::shared::spark_intake::SparkLink::from_transport(library, transport,
            V41_PARTIAL_ROW_BYTES as usize, crate::shared::spark_intake::IntakePreference::Probed, timing)?);
        let mut wave = Self::unlinked(library, capacity)?;
        wave.link = Some(link);
        Ok(wave)
    }
    /// A prefill-only slot's FFN owner: its reduce output, stream and local or
    /// TP2 expert workspace, without a Spark link (its units send on the
    /// shared prefill link).
    pub fn unlinked(library: &'a NativeLibrary, capacity: u32) -> Result<Self> {
        ensure!(capacity > 0 && capacity <= 4096, "invalid native TP wave capacity");
        Ok(Self {
            link: None,
            stream: LoadStream { library, raw: library.cuda_stream_create()? },
            output: DeviceAllocation::new(library, capacity as usize * 5120 * 2, Tag::workspace("v41/expert-wave"))?,
            library,
            ready_rows: None,
            partial: None,
            whole_pinned_layers: None,
            local: None,
            tp2: None,
            #[cfg(test)]
            watch: PagingWatch::default(),
        })
    }

    /// Opens the lane's own link ([`V41Link::bootstrap`]).
    pub fn bootstrap(&mut self, nvfp4: bool) -> Result<()> {
        self.own_link()?.bootstrap(nvfp4)
    }
    /// Prefill slot 0 owns the one prefill link (its non-unit work sends on
    /// it). A units call borrows it for every slot's waves
    /// ([`Self::dispatch_unit`]) and returns it ([`Self::restore_link`]).
    /// None when no Spark serves: every layer then runs on the coordinator.
    pub fn take_link(&mut self) -> Option<V41Link<'a>> {
        self.ready_rows = None;
        self.link.take()
    }
    pub fn restore_link(&mut self, link: Option<V41Link<'a>>) -> Result<()> {
        ensure!(self.link.is_none(), "prefill slot 0 already holds a link");
        self.link = link;
        Ok(())
    }
    /// A prefill slot 0's FFN owner around the one prefill `link`.
    pub fn with_link(library: &'a NativeLibrary, link: V41Link<'a>) -> Result<Self> {
        let mut wave = Self::unlinked(library, link.capacity())?;
        wave.link = Some(link);
        Ok(wave)
    }

    /// Sends a remote layer's wave on the link's exchange: the router's route
    /// ids, gate weights and expert input rows copy into the wave's staging on
    /// the router stream (joined to the chain), and the exchange worker builds,
    /// posts and lands it. Nothing waits on the host. Finish with
    /// [`NativePendingFfn::finish`] (or its TP2 form).
    ///
    /// # Safety
    /// The router output was produced in stream order on its own stream (the
    /// chain head or `router_stream`) and stays unchanged until the wave's
    /// staging copies ran, which later work on `router_stream` orders.
    pub unsafe fn dispatch_ffn<'w>(&'w mut self,
        routed: &crate::families::deepseek_v41::v41_backbone_router::RouterOutput<'_>,
        router_stream: *mut std::ffi::c_void, placement: u64,
        rows: &[crate::families::deepseek_v41::v41_backbone_router::ExpertRow]) -> Result<NativePendingFfn<'w, 'a>> {
        self.ready_rows = None;
        let link = self.link.as_mut().context("prefill-only slot has no Spark link of its own")?;
        let ticket = unsafe { send_on(self.library, &self.stream, link, routed, router_stream, placement, rows)? };
        Ok(NativePendingFfn { ticket: ticket.0, binding: ticket.1, layer: routed.layer, rows: routed.rows,
            library: self.library, stream: &self.stream, link, output: self.output.buffer,
            ready_rows: &mut self.ready_rows, tp2: self.tp2.as_deref_mut() })
    }
    /// A prefill unit's wave on the shared prefill `link` (its return slots
    /// hold the in-flight units): the returned ticket owns nothing borrowed, so
    /// the unit's later land hook collects it after other units' hooks ran
    /// ([`Self::collect_unit`]); this slot's reduce output and stream stay its own.
    ///
    /// # Safety
    /// As [`Self::dispatch_ffn`].
    pub unsafe fn dispatch_unit(&mut self, link: &mut V41Link<'a>,
        routed: &crate::families::deepseek_v41::v41_backbone_router::RouterOutput<'_>,
        router_stream: *mut std::ffi::c_void, placement: u64,
        rows: &[crate::families::deepseek_v41::v41_backbone_router::ExpertRow]) -> Result<NativeUnitFfn> {
        self.ready_rows = None;
        let (ticket, binding) = unsafe { send_on(self.library, &self.stream, link, routed, router_stream, placement, rows)? };
        Ok(NativeUnitFfn { ticket, binding, layer: routed.layer, rows: routed.rows,
            owner: self.output.buffer.ptr as usize })
    }
    /// Lands a unit's wave from the shared prefill `link` (waves land in
    /// dispatch order: the executor's FIFO) and reduces it with its `shared`
    /// values into this slot's output.
    ///
    /// # Safety
    /// `shared` holds the unit's completed shared contribution for exactly this
    /// wave's rows and stays unchanged until the reduce completes.
    pub async unsafe fn collect_unit<'w>(&'w mut self, link: &'w mut V41Link<'a>, unit: NativeUnitFfn,
        shared: CuteafdDeviceBuffer, destination: i32) -> Result<NativeFfnOutput<'w>> {
        ensure!(unit.owner == self.output.buffer.ptr as usize, "prefill unit ticket belongs to another slot");
        ensure!(shared.device_id == self.output.buffer.device_id && shared.bytes >= unit.rows as usize * 10240,
            "prefill unit shared contribution differs from its wave");
        let mut values = shared;
        values.bytes = unit.rows as usize * 10240;
        let pending = NativePendingFfn { ticket: unit.ticket, binding: unit.binding, layer: unit.layer, rows: unit.rows,
            library: self.library, stream: &self.stream, link, output: self.output.buffer,
            ready_rows: &mut self.ready_rows, tp2: self.tp2.as_deref_mut() };
        let destination = Some(destination).filter(|&device| device != self.output.buffer.device_id);
        if destination.is_some() {
            let device = crate::shared::memory::device::Device { library: self.library, id: self.output.buffer.device_id };
            device.future(unsafe { pending.finish_values(values, destination) }).await
        } else {
            unsafe { pending.finish_values(values, None).await }
        }
    }
    /// The TP2 shared contribution of a prefill unit, into this transport's
    /// workspace (one transport per in-flight slot), on the reduce GPU.
    /// # Safety
    /// The unit's normalized input stays unchanged until it completes; the
    /// returned values stay unchanged until the unit lands.
    pub async unsafe fn unit_shared(&mut self,
        input: &crate::families::deepseek_v41::v41_block::FfnInput<'_>) -> Result<CuteafdDeviceBuffer> {
        ensure!(matches!(input.values.device_id, 0 | 1), "TP2 shared input device differs");
        unsafe { self.tp2.as_mut().context("TP2 shared workspace missing")?
            .execute_shared_on(input.layer, input.tokens.len() as u32, input.values,
                self.output.buffer.device_id as usize).await }
    }
    /// Borrowed device view; never free it or retain it across wave reuse/drop.
    pub fn output(&self) -> Result<CuteafdDeviceBuffer> {
        let rows = self
            .ready_rows
            .context("native TP wave output is not complete")?;
        let mut output = self.output.buffer;
        output.bytes = rows as usize * 5120 * 2;
        Ok(output)
    }
    pub fn synchronize(&self) -> Result<()> {
        unsafe { self.library.cuda_stream_synchronize(self.stream.raw) }
    }
    /// Split decode routes against the owner GPU's residency bitset and send a masked Spark wave
    /// (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`, `#1520` §5.4 / `#1750`), returning an owned ticket
    /// so the link borrow is released immediately before the caller runs the shared expert and
    /// overlapped hot RTX experts (Review `#5416`).
    ///
    /// Supports both 1× RTX (`owner == 0`, landing on GPU 0) and 2× RTX (`owner in {0, 1}`,
    /// landing on GPU 1 with `WaveClock` strictly device-local on GPU 1).
    ///
    /// # Safety
    /// Router outputs are complete in chain order and stay unmodified until
    /// [`Self::finish_partial_decode_ffn`] or [`Self::finish_partial_decode_tp2_ffn`] completes or drains.
    pub unsafe fn dispatch_partial_decode_ffn(
        &mut self,
        routed: &crate::families::deepseek_v41::v41_backbone_router::RouterOutput<'_>,
        placement: u64,
        rows: &[crate::families::deepseek_v41::v41_backbone_router::ExpertRow],
    ) -> Result<NativePartialDecodeTicket> {
        self.ready_rows = None;
        let partial = self
            .partial
            .as_ref()
            .context("partial decode dispatch requires installed PartialExpertCache")?;
        let (bitset_offset, skip_spark) = partial
            .layers()
            .get(&routed.layer)
            .copied()
            .with_context(|| format!("layer {} is not registered in PartialExpertCache", routed.layer))?;
        ensure!(
            !skip_spark,
            "layer {} is complete on RTX (skip_spark=true); call local/TP2 execution directly",
            routed.layer
        );
        let row_count = routed.rows as usize;
        ensure!(
            row_count > 0 && row_count <= partial.max_rows(),
            "partial decode rows {row_count} outside 1..={}",
            partial.max_rows()
        );
        let (binding, build) = routed.request_builder(placement, rows)?;
        let (unmasked_layout, sources) = routed.wave_sources()?;
        let row_bytes = unmasked_layout.wire_bytes / row_count;
        let masked_layout =
            crate::shared::experts::staging::RouteStaging::with_masks(row_count, 6, row_bytes)?;
        let owner = usize::try_from(sources[0].device_id)
            .context("partial decode router output has negative device id")?;
        ensure!(
            owner < partial.card_count(),
            "partial decode router output device {owner} outside 0..{}",
            partial.card_count()
        );
        let rtx_ids_bytes = row_count
            .checked_mul(6 * 4)
            .context("partial rtx_ids bytes overflow")?;
        let cold_masks_bytes = row_count
            .checked_mul(4)
            .context("partial cold_masks bytes overflow")?;
        let hot_plus_shared_bytes = row_count
            .checked_mul(5120 * 2)
            .context("partial hot_plus_shared bytes overflow")?;
        let rtx_ids = CuteafdDeviceBuffer {
            bytes: rtx_ids_bytes,
            ..partial.card_rtx_ids(owner).buffer
        };
        let cold_masks = CuteafdDeviceBuffer {
            bytes: cold_masks_bytes,
            ..partial.card_cold_masks(owner).buffer
        };
        let hot_plus_shared = CuteafdDeviceBuffer {
            bytes: hot_plus_shared_bytes,
            ..partial.hot_plus_shared().buffer
        };
        let bitset_ptr = partial.card_bitset_ptr(owner, bitset_offset);
        let link = self
            .link
            .as_mut()
            .context("partial decode dispatch requires a decode Spark link")?;
        ensure!(
            routed.rows <= link.capacity(),
            "partial decode rows {} exceed Spark link capacity {}",
            routed.rows,
            link.capacity()
        );
        if self.tp2.is_none() {
            ensure!(
                sources[0].device_id == link.device(),
                "partial decode router output must live on the decode Spark link's GPU"
            );
        } else {
            ensure!(
                matches!(sources[0].device_id, 0 | 1),
                "TP2 partial decode router output must live on GPU 0 or GPU 1"
            );
        }
        let stage_stream = if sources[0].device_id == link.device() {
            self.stream.raw
        } else {
            routed.stream
        };
        let combined_reply = crate::shared::spark_waves::combined_reply_eligible(rows.iter().map(
            |row| (row.request_id, row.kind == cuteafd_transport::ExpertV2SourceKind::Prefill),
        ));
        let exchange = link.exchange()?;
        let library = self.library;
        let is_tp2 = self.tp2.is_some();
        // SAFETY: On `owner`'s CUDA device, `stage_stream` joins the router's completion on the
        // chain, runs `split_routes_by_bitset` into `rtx_ids`/`cold_masks`, advances the chain head
        // (for TP2 so `tp2_ffn` streams see `rtx_ids` without waiting on Spark staging), and stages
        // `sources` + `cold_masks` via `send_masked` in strict stream order on `stage_stream`.
        let ticket = crate::shared::memory::device::Device {
            library,
            id: owner as i32,
        }
        .run(|| unsafe {
            crate::shared::memory::chain::join(library, stage_stream)?;
            library.split_routes_by_bitset(
                routed.ids.ptr,
                bitset_ptr,
                rtx_ids.ptr,
                cold_masks.ptr,
                row_count,
                6,
                384,
                stage_stream,
            )?;
            if is_tp2 {
                if crate::shared::memory::chain::active() {
                    crate::shared::memory::chain::finish(library, stage_stream)?;
                } else {
                    library.cuda_stream_synchronize(stage_stream)?;
                }
            }
            exchange.send_masked(
                row_count,
                exchange.compact_payload(row_count),
                masked_layout,
                sources,
                cold_masks,
                stage_stream,
                combined_reply,
                build,
            )
        })?;
        Ok(NativePartialDecodeTicket {
            ticket,
            binding,
            layer: routed.layer,
            rows: routed.rows,
            owner,
            rtx_ids,
            hot_plus_shared,
        })
    }

    /// Overlap hot local FITQ 2.0 experts (summing with `shared` into `hot_plus_shared`), then
    /// land the masked Spark reply and reduce into `self.output` on `self.stream`.
    ///
    /// # Safety
    /// `routed` and `shared` belong to the exact decode wave dispatched by
    /// [`Self::dispatch_partial_decode_ffn`] and remain live until completion or drain.
    pub async unsafe fn finish_partial_decode_ffn<'w>(
        &'w mut self,
        phase: cuteafd_ffi::expert_usage::UsagePhase,
        pending: NativePartialDecodeTicket,
        routed: &crate::families::deepseek_v41::v41_backbone_router::RouterOutput<'_>,
        shared: &crate::families::deepseek_v41::v41_backbone_shared::SharedOutput<'_>,
    ) -> Result<NativeFfnOutput<'w>> {
        ensure!(
            pending.binding == routed.binding()?
                && pending.binding == shared.binding()?
                && pending.layer == routed.layer
                && pending.layer == shared.layer
                && pending.rows == routed.rows
                && pending.rows == shared.rows
                && shared.values.bytes == pending.rows as usize * 10240
                && shared.values.device_id == self.output.buffer.device_id,
            "partial decode shared/router contribution differs from dispatched wave"
        );
        let local = self
            .local
            .as_mut()
            .context("partial decode finish requires an installed local expert wave")?;
        // SAFETY: `rtx_ids` was written on `self.stream.raw` in `dispatch_partial_decode_ffn`;
        // `enqueue_masked_on_stream` executes hot local experts and joins `shared` on `self.stream.raw`,
        // writing `hot_plus_shared` strictly before `exchange.reduce` reads it.
        if let Err(error) = unsafe {
            local.enqueue_masked_on_stream(
                phase,
                routed,
                shared,
                pending.rtx_ids,
                pending.hot_plus_shared,
                self.stream.raw,
            )
        } {
            // `exchange.land` has not been queued yet, so `self.stream` holds no unlanded device
            // wait; draining here ensures local scratch stays quiescent before bubbling up `error`.
            let _ = self.synchronize();
            return Err(error);
        }
        let rows = pending.rows;
        let slot = pending.ticket.slot();
        let link = self
            .link
            .as_mut()
            .context("partial decode finish requires a decode Spark link")?;
        #[cfg(test)]
        link.wait_mock_landed(&pending.ticket)?;
        let exchange = link.exchange()?;
        let host_ordered = !crate::shared::memory::chain::deferred();
        // SAFETY: `hot_plus_shared` is complete in `self.stream.raw` order before `reduce` reads
        // it; `exchange.land` orders Spark reply planes on `self.stream.raw` before `reduce`.
        unsafe {
            exchange.land(pending.ticket, self.stream.raw)?;
            exchange.reduce(
                slot,
                pending.hot_plus_shared.ptr.cast(),
                self.output.buffer.ptr.cast(),
                rows as usize,
                self.stream.raw,
            )?;
            crate::shared::memory::chain::finish_cooperative(&self.stream).await?;
        }
        if host_ordered && crate::shared::memory::chain::active() {
            // SAFETY: this wave retains `output` and `hot_plus_shared` until completion.
            unsafe {
                crate::shared::memory::chain::finish_or_wait(&self.stream, false).await?;
            }
        }
        self.ready_rows = Some(rows);
        let mut values = self.output.buffer;
        values.bytes = rows as usize * 10240;
        Ok(NativeFfnOutput {
            values,
            binding: pending.binding,
            _owner: std::marker::PhantomData,
        })
    }

    /// Overlap masked hot TP2 routed halves + TP2 shared halves (broadcasting `pending.rtx_ids`
    /// once from `pending.owner`, reducing both onto the landing GPU `self.output.buffer.device_id`,
    /// stamping `card_done` on the non-landing card BEFORE Spark `land`), then land the masked Spark
    /// reply, reduce into `self.output`, and return the result to `pending.owner` when `owner != landing`
    /// (layers `0..19` on 2× RTX).
    ///
    /// # Safety
    /// `input` and `routed` belong to the exact decode wave dispatched by
    /// [`Self::dispatch_partial_decode_ffn`] and remain live until completion or drain.
    pub async unsafe fn finish_partial_decode_tp2_ffn<'w>(
        &'w mut self,
        phase: cuteafd_ffi::expert_usage::UsagePhase,
        pending: NativePartialDecodeTicket,
        input: &crate::families::deepseek_v41::v41_block::FfnInput<'_>,
        routed: &crate::families::deepseek_v41::v41_backbone_router::RouterOutput<'_>,
    ) -> Result<NativeFfnOutput<'w>> {
        let binding = routed.binding()?;
        ensure!(
            pending.binding == binding
                && pending.binding == input.binding()
                && pending.layer == routed.layer
                && pending.layer == input.layer
                && pending.rows == routed.rows
                && pending.rows as usize == input.tokens.len()
                && input.values.device_id == pending.owner as i32
                && pending.hot_plus_shared.device_id == self.output.buffer.device_id,
            "TP2 partial decode input/router contribution differs from dispatched wave"
        );
        let landing_gpu = usize::try_from(self.output.buffer.device_id)
            .context("invalid TP2 landing GPU device id")?;
        let rows = pending.rows;
        let owner = pending.owner;
        let slot = pending.ticket.slot();
        let Self {
            link,
            stream,
            output,
            library,
            ready_rows,
            tp2,
            ..
        } = self;
        let tp2 = tp2
            .as_deref_mut()
            .context("TP2 partial decode finish requires an installed TP2 expert wave")?;
        super::check_router_rows(routed.request_nvfp4(), tp2.uses_bf16_input())?;
        let link = link
            .as_mut()
            .context("TP2 partial decode finish requires a decode Spark link")?;
        let ticket_ref = &pending.ticket;
        {
            let exchange = link.exchange()?;
            // SAFETY: `pending.rtx_ids` was produced on `pending.owner` in chain/stream order;
            // `execute_masked_on` computes hot routed + shared TP2 halves into `pending.hot_plus_shared`
            // on `landing_gpu` and stamps `card_done` on `1 - landing_gpu` BEFORE Spark `land`.
            unsafe {
                tp2.execute_masked_on(
                    phase,
                    pending.layer,
                    rows,
                    input.values,
                    routed.expert_input,
                    pending.rtx_ids,
                    routed.routing,
                    landing_gpu,
                    pending.hot_plus_shared,
                    |peer_device, peer_stream| {
                        exchange.card_done_on_device(ticket_ref, 1, peer_device, peer_stream)
                    },
                )
                .await?;
            }
        }
        #[cfg(test)]
        link.wait_mock_landed(&pending.ticket)?;
        let exchange = link.exchange()?;
        let host_ordered = !crate::shared::memory::chain::deferred();
        let landing_device = crate::shared::memory::device::Device {
            library,
            id: output.buffer.device_id,
        };
        // SAFETY: `pending.hot_plus_shared` is complete in chain order on `landing_gpu`;
        // `stream.raw` joins the chain, lands the Spark reply (stamping `card_done` card 0 on
        // `landing_gpu`), and reduces into `output.buffer` on `landing_gpu`.
        landing_device
            .future(async {
                unsafe {
                    crate::shared::memory::chain::join(library, stream.raw)?;
                    exchange.land(pending.ticket, stream.raw)?;
                    exchange.reduce(
                        slot,
                        pending.hot_plus_shared.ptr.cast(),
                        output.buffer.ptr.cast(),
                        rows as usize,
                        stream.raw,
                    )?;
                    crate::shared::memory::chain::finish_cooperative(stream).await?;
                }
                if host_ordered && crate::shared::memory::chain::active() {
                    // SAFETY: this wave retains `output` and `hot_plus_shared` until completion.
                    unsafe {
                        crate::shared::memory::chain::finish_or_wait(stream, false).await?;
                    }
                }
                Ok::<(), anyhow::Error>(())
            })
            .await?;
        *ready_rows = Some(rows);
        let mut values = output.buffer;
        values.bytes = rows as usize * 10240;
        if owner != landing_gpu {
            // SAFETY: `values` on `landing_gpu` stays immutable until `return_result` completes.
            values = unsafe { tp2.return_result(values, owner, rows).await? };
        }
        Ok(NativeFfnOutput {
            values,
            binding: pending.binding,
            _owner: std::marker::PhantomData,
        })
    }

    /// Closes the Spark exchange worker (releasing any queued waits if waves
    /// are outstanding), drains this wave's stream so no pull/reduce still reads
    /// its intake planes, and drops the Spark link (destroying QPs and device
    /// request-plane registrations) before any owning `BackboneRouterStorage`
    /// is freed.
    pub fn retire_link(&mut self) {
        // Review #5415: drain online expert repacks on shutdown, logging any error without
        // skipping Spark exchange teardown, stream drain, or link/registration release.
        if let Err(error) = self.drain_online_repack_shutdown() {
            tracing::error!(%error, "draining online expert repack during V4.1 link retirement");
        }
        let landing = crate::shared::memory::device::Device {
            library: self.library,
            id: self.output.buffer.device_id,
        };
        if let Some(link) = self.link.as_mut() {
            link.close_exchange();
            crate::shared::decode_graph::fatal_drain(
                landing.run(|| self.synchronize()),
                "draining native coordinator TP wave before dropping link",
            );
        }
        // Review #6182 Nit #1: drain GPU 0 & GPU 1 TP2 routed/rank streams strictly BEFORE
        // dropping `self.link` (with `on`, the non-landing card's rank stream writes its
        // `on_peer_done` finish word into the link's host memory) and before `partial` drops its
        // per-card bitsets and `StepEventRing` (since `partial` drops before `tp2`).
        if let Some(tp2) = self.tp2.as_ref() {
            crate::shared::decode_graph::fatal_drain(
                tp2.drain_routed_streams(),
                "draining TP2 FFN routed streams before releasing link and partial cache metadata",
            );
        }
        drop(self.link.take());
    }
}

fn prefill_request_plane<'r>(
    routed: &'r crate::families::deepseek_v41::v41_backbone_router::RouterOutput<'_>,
    rows: &[crate::families::deepseek_v41::v41_backbone_router::ExpertRow],
) -> Result<Option<&'r crate::shared::spark_waves::RequestPlane>> {
    // Decode and mixed waves stay staged so decode keeps strict bitwise invariance.
    let prefill = !rows.is_empty()
        && rows.iter().all(|row| row.kind == cuteafd_transport::ExpertV2SourceKind::Prefill);
    if !prefill { return Ok(None); }
    routed.request_plane()
}

/// Sends a remote layer's wave on `link`'s exchange (see
/// [`NativeTp4Wave::dispatch_ffn`]), staging on `stream` when the router shares
/// the link's GPU.
///
/// # Safety
/// As [`NativeTp4Wave::dispatch_ffn`]. Pure prefill waves send their expert
/// input rows straight from `BackboneRouterStorage` in place
/// ([`crate::shared::spark_waves::Waves::send_from`]): each in-flight unit
/// owns a disjoint row window of the storage arena and rewrites it only behind
/// this wave's `Landed` wait (on failure or cancellation, queue pairs quiesce
/// before waits release), and `PrefillSlots::drop` (and decode-lane drop order)
/// retires the Spark link before freeing router storage.
unsafe fn send_on<'a>(library: &'a NativeLibrary, stream: &LoadStream<'a>, link: &mut V41Link<'a>,
    routed: &crate::families::deepseek_v41::v41_backbone_router::RouterOutput<'_>,
    router_stream: *mut std::ffi::c_void, placement: u64,
    rows: &[crate::families::deepseek_v41::v41_backbone_router::ExpertRow])
    -> Result<(crate::shared::spark_waves::WaveTicket, crate::families::deepseek_v41::v41_attention_binding::QueryBinding)> {
    let capacity = link.capacity();
    ensure!(routed.rows > 0 && routed.rows <= capacity, "native dispatched FFN rows exceed capacity");
    let (binding, build) = routed.request_builder(placement, rows)?;
    let (layout, sources) = routed.wave_sources()?;
    let request_plane = prefill_request_plane(routed, rows)?;
    // Stage on this wave's own stream when the router shares its GPU: the
    // lane's owners (the router among them) then carry nothing past their
    // per-layer host waits, which a host-ordered pass relies on when it
    // rebinds them (`LoadStream::require_complete`). A router on the other
    // GPU (TP2 shared, device-ordered passes) stages from its own stream.
    let stage = if sources[0].device_id == link.device() { stream.raw } else { router_stream };
    let exchange = link.exchange()?;
    let combined_reply = crate::shared::spark_waves::combined_reply_eligible(rows.iter().map(|row|
        (row.request_id, row.kind == cuteafd_transport::ExpertV2SourceKind::Prefill)));
    // SAFETY: the sources are the router's live device outputs, complete in
    // chain order: `stage` joins the chain head, which the router's stage
    // finished (caller contract). Pure prefill waves read `sources[2]` in place
    // from their slot's `RequestPlane` over `BackboneRouterStorage`; each slot's
    // next rewrite runs behind `Landed` on that slot's chain (on failure or
    // cancellation, queue pairs quiesce before waits release), and
    // `PrefillSlots::drop` destroys the link's queue pairs before router storage
    // is freed.
    let ticket = unsafe {
        crate::shared::memory::chain::join(library, stage)?;
        match request_plane {
            Some(plane) => {
                ensure!(plane.slice().ptr == sources[2].ptr && plane.slice().bytes == sources[2].bytes,
                    "V4.1 request plane differs from router output slice");
                exchange.send_from(routed.rows as usize, exchange.compact_payload(routed.rows as usize),
                    layout, [sources[0], sources[1]], plane, stage, combined_reply, build)?
            }
            None => exchange.send(routed.rows as usize, exchange.compact_payload(routed.rows as usize),
                layout, sources, stage, combined_reply, build)?,
        }
    };
    Ok((ticket, binding))
}
impl Drop for NativeTp4Wave<'_> {
    fn drop(&mut self) {
        self.retire_link();
        let landing = crate::shared::memory::device::Device {
            library: self.library,
            id: self.output.buffer.device_id,
        };
        if let Err(error) = landing.run(|| self.synchronize()) {
            tracing::error!(%error, "draining native coordinator TP wave");
        }
    }
}

/// Complete ordered TP reduction plus the shared expert, borrowed until consumed.
pub struct NativeFfnOutput<'a> {
    pub values: CuteafdDeviceBuffer,
    binding: crate::families::deepseek_v41::v41_attention_binding::QueryBinding,
    _owner: std::marker::PhantomData<&'a ()>,
}
impl NativeFfnOutput<'_> {
    pub fn binding(&self) -> crate::families::deepseek_v41::v41_attention_binding::QueryBinding {
        self.binding
    }
}

/// An in-flight masked decode wave dispatched by [`NativeTp4Wave::dispatch_partial_decode_ffn`]:
/// owned so the Spark link borrow is released before the caller launches the shared expert.
pub struct NativePartialDecodeTicket {
    ticket: crate::shared::spark_waves::WaveTicket,
    binding: crate::families::deepseek_v41::v41_attention_binding::QueryBinding,
    layer: usize,
    rows: u32,
    owner: usize,
    rtx_ids: CuteafdDeviceBuffer,
    hot_plus_shared: CuteafdDeviceBuffer,
}

/// A prefill unit's wave between its send and land hooks: owned, so no
/// transport borrow survives a hook. Dropping it unlanded leaves the wave
/// outstanding; the pass fails and resets the link after its streams drain.
pub struct NativeUnitFfn {
    ticket: crate::shared::spark_waves::WaveTicket,
    binding: crate::families::deepseek_v41::v41_attention_binding::QueryBinding,
    layer: usize,
    rows: u32,
    owner: usize,
}

/// A remote layer's wave on the exchange, borrowed until its reduction is
/// queued. Dropping it unfinished leaves the wave unlanded: the owner's pass
/// fails and resets the link (stopping the exchange) after its streams drain.
pub struct NativePendingFfn<'w, 'a> {
    ticket: crate::shared::spark_waves::WaveTicket,
    binding: crate::families::deepseek_v41::v41_attention_binding::QueryBinding,
    layer: usize,
    rows: u32,
    library: &'a NativeLibrary,
    stream: &'w LoadStream<'a>,
    link: &'w mut V41Link<'a>,
    output: CuteafdDeviceBuffer,
    ready_rows: &'w mut Option<u32>,
    tp2: Option<&'w mut super::tp2_ffn::Wave<'a>>,
}
impl<'w> NativePendingFfn<'w, '_> {
    /// # Safety
    /// Shared values hold the completed contribution for this exact request and
    /// remain immutable until the final reduction completes on the stream.
    /// Every wait yields to the executor; cancellation drains before releasing frames.
    pub async unsafe fn finish(self,
        shared: &crate::families::deepseek_v41::v41_backbone_shared::SharedOutput<'_>) -> Result<NativeFfnOutput<'w>> {
        ensure!(self.binding == shared.binding()? && self.layer == shared.layer && self.rows == shared.rows
            && shared.values.bytes == self.rows as usize * 10240 && shared.values.device_id == self.output.device_id,
            "native TP shared contribution differs from routed request");
        unsafe { self.finish_values(shared.values, None).await }
    }
    /// Run shared TP2 after the Spark dispatch, reduce on the transport GPU, and
    /// return the result to the block's GPU. The pending owner retains every lane workspace.
    /// # Safety
    /// Input is the completed normalized FFN input for the dispatched request;
    /// its storage remains immutable through completion or cancellation drain.
    pub async unsafe fn finish_tp2(mut self, input: &crate::families::deepseek_v41::v41_block::FfnInput<'_>) -> Result<NativeFfnOutput<'w>> {
        ensure!(self.binding == input.binding() && self.layer == input.layer
            && self.rows as usize == input.tokens.len() && matches!(input.values.device_id, 0 | 1),
            "TP2 shared input/request/device differs");
        let values = unsafe { self.tp2.as_mut().context("TP2 shared workspace missing")?
            .execute_shared_on(input.layer, self.rows, input.values, self.output.device_id as usize).await? };
        let destination = input.values.device_id;
        if destination != self.output.device_id {
            let device = crate::shared::memory::device::Device { library: self.library, id: self.output.device_id };
            device.future(unsafe { self.finish_values(values, Some(destination)) }).await
        } else {
            unsafe { self.finish_values(values, Some(destination)).await }
        }
    }
    async unsafe fn finish_values(mut self, values: CuteafdDeviceBuffer, destination: Option<i32>) -> Result<NativeFfnOutput<'w>> {
        ensure!(values.device_id == self.output.device_id && values.bytes == self.rows as usize * 10240,
            "shared reduction device/extent differs");
        let timing = std::time::Instant::now();
        let rows = self.rows;
        let slot = self.ticket.slot();
        let exchange = self.link.exchange()?;
        // Both execution modes queue the shared exchange's device wait. Its
        // per-rank pulls preserve early PCIe overlap without a host poll loop.
        // Non-deferred passes still drain the final reduction below before
        // reusing pinned staging or rebinding per-layer owners.
        let host_ordered = !crate::shared::memory::chain::deferred();
        // SAFETY: the reduce stream joins the chain (the shared contribution's
        // producers), then waits on the device for this wave's planes; the
        // intake planes, shared values and output stay live until the stream
        // completes (the pass drains before releasing them).
        unsafe {
            crate::shared::memory::chain::join(self.library, self.stream.raw)?;
            exchange.land(self.ticket, self.stream.raw)?;
            exchange.reduce(slot, values.ptr.cast(), self.output.ptr.cast(), rows as usize, self.stream.raw)?;
        }
        // Inside a chain this records the head; unchained (prefill) it yields
        // until the reduce completes instead of synchronizing the thread.
        // SAFETY: the pending owner retains every input until completion or cancellation.
        unsafe { crate::shared::memory::chain::finish_cooperative(self.stream).await? };
        // The reduce read the TP2 shared output (when this lane computes it):
        // release it now that the reduce is on the chain head.
        if let Some(tp2) = self.tp2.as_deref() {
            tp2.release_shared_output(values.device_id as usize)?;
        }
        if host_ordered && crate::shared::memory::chain::active() {
            // The layer's one host wait for its streams: the reduce joined the
            // chain head (attention, router, shared FFN), so its completion is
            // what the next layer's rebinds check (`require_complete`).
            // SAFETY: this pending owner retains the reduction's queued storage.
            unsafe { crate::shared::memory::chain::finish_or_wait(self.stream, false).await?; }
        }
        tracing::debug!(target: "cuteafd::timing", layer = self.layer, rows,
            collect_us = timing.elapsed().as_micros() as u64, "target collection");
        *self.ready_rows = Some(rows);
        let mut values = self.output;
        values.bytes = rows as usize * 10240;
        if let Some(device) = destination.filter(|&device| device != values.device_id) {
            values = unsafe { self.tp2.as_mut().context("TP2 return workspace missing")?
                .return_result(values, device as usize, rows).await? };
        }
        Ok(NativeFfnOutput {
            values,
            binding: self.binding,
            _owner: std::marker::PhantomData,
        })
    }
}

#[cfg(test)]
impl NativePendingFfn<'_, '_> {
    /// The mock Sparks' reply is there.
    pub(crate) fn wait_mock_landed(&self) -> Result<()> { self.link.wait_mock_landed(&self.ticket) }
}

#[cfg(test)]
mod upload_tests {
    use super::*;

    #[test]
    fn tp_wave_budget_remains_tp4_upper_bound() -> Result<()> {
        assert!(NativeTp4Wave::device_bytes(0).is_err());
        assert!(NativeTp4Wave::device_bytes(4097).is_err());
        for capacity in [1, 16, 80, 4096] {
            let reserved = NativeTp4Wave::device_bytes(capacity)?;
            assert_eq!(reserved as u64, 4 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(capacity as u64 * 10240)?
                + capacity as u64 * 10240);
            assert!(reserved >= capacity as usize * (2 * V41_PARTIAL_ROW_BYTES as usize + 10240));
        }
        Ok(())
    }

    /// Decode and mixed waves stay staged (`None`), preserving strict
    /// `spec == decode` bitwise invariance; pure prefill waves select the
    /// router's `RequestPlane` (both FP8 K32 and NVFP4 BF16) via `send_from`.
    #[test]
    fn decode_and_mixed_waves_stay_staged_while_prefill_uses_request_plane() -> Result<()> {
        use crate::families::deepseek_v41::v41_backbone_router::{BackboneRouterStorage, ExpertRow};
        use cuteafd_transport::ExpertV2SourceKind;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let lib = fixture.load()?;
        fixture.configure_memory(&lib, 0, 1 << 40)?;
        let storage = BackboneRouterStorage::new(&lib, 512, 256)?;
        for nvfp4 in [false, true] {
            // SAFETY: test-only fixture buffers; no RDMA transfer is posted.
            let plane = unsafe { storage.request_plane(nvfp4)? };
            let expected_region = plane.region();
            let routed = crate::families::deepseek_v41::v41_backbone_router::test_router_output(
                Some(plane), nvfp4, 256);
            let prefill_rows: Vec<_> = (0..256).map(|p| ExpertRow {
                request_id: 1, position: p, kind: ExpertV2SourceKind::Prefill,
            }).collect();
            let decode_rows: Vec<_> = (0..8).map(|p| ExpertRow {
                request_id: 1, position: p, kind: ExpertV2SourceKind::Decode,
            }).collect();
            let mixed_rows: Vec<_> = (0..256).map(|p| ExpertRow {
                request_id: 1, position: p,
                kind: if p == 0 { ExpertV2SourceKind::Decode } else { ExpertV2SourceKind::Prefill },
            }).collect();

            let selected = prefill_request_plane(&routed, &prefill_rows)?
                .expect("pure prefill must select RequestPlane");
            assert_eq!(selected.region().ptr, expected_region.ptr);
            assert_eq!(selected.region().bytes, expected_region.bytes);
            assert!(prefill_request_plane(&routed, &decode_rows)?.is_none());
            assert!(prefill_request_plane(&routed, &mixed_rows)?.is_none());
            assert!(prefill_request_plane(&routed, &[])?.is_none());

            // Decode-lane RouterOutput (`request_plane: None`) stays cleanly staged even on short prefill.
            let decode_lane_routed = crate::families::deepseek_v41::v41_backbone_router::test_router_output(
                None, nvfp4, 32);
            let short_prefill: Vec<_> = (0..32).map(|p| ExpertRow {
                request_id: 1, position: p, kind: ExpertV2SourceKind::Prefill,
            }).collect();
            assert!(prefill_request_plane(&decode_lane_routed, &short_prefill)?.is_none());
        }
        let source = include_str!("coordinator.rs");
        let send_on = &source[source.find("unsafe fn send_on<").unwrap()..source.find("impl Drop for NativeTp4Wave").unwrap()];
        assert!(send_on.contains("exchange.send_from("));
        assert!(send_on.contains("exchange.send("), "decode/mixed fallback must remain staged");
        let retire = &source[source.find("pub fn retire_link(").unwrap()..source.find("fn prefill_request_plane").unwrap()];
        assert!(retire.contains("fatal_drain("), "retire_link must fatal_drain on synchronize failure (N5)");
        Ok(())
    }

    /// Regression test for `#1745`: a slow mock Spark worker reading staged routes must
    /// never race with the next round or next layer overwriting the reused staging slot on
    /// unsplit `dispatch_ffn` / `finish` or pipelined `dispatch_unit` / `collect_unit` waves.
    #[test]
    fn slow_mock_spark_does_not_read_next_round_routes_on_unsplit_waves() -> Result<()> {
        use crate::families::deepseek_v41::{
            v41_attention_binding::QueryBinding,
            v41_backbone_router::{test_decode_router_output, ExpertRow},
            v41_backbone_shared::test_shared_output,
        };
        use crate::shared::spark_waves::{
            self,
            test_support::{bind_reply_reduce, reply_reduce_manifest_entry, MockExchange},
        };
        use cuteafd_transport::ExpertV2SourceKind;
        use std::sync::Arc;
        use std::time::Duration;

        const CAPACITY: usize = 16;
        const HIDDEN: usize = 5120;
        const TOPK: usize = 6;
        const WIRE_ROW_BYTES: usize = HIDDEN + HIDDEN / 32;
        const ROUNDS: usize = 20;

        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = Arc::new(fixture.load()?);
        fixture.configure_memory(&library, 0, 1 << 40)?;
        fixture.configure_device_identity(&library, 188, 12, 0, "rtx-fixture")?;
        fixture.immediate_copies(&library)?;
        let prog_dir = tempfile::tempdir()?;
        let prog_manifest = prog_dir.path().join("PROGRAMS.json");
        let reduce_entry = reply_reduce_manifest_entry(256);
        std::fs::write(
            &prog_manifest,
            serde_json::to_vec(&serde_json::json!({ "programs": [&reduce_entry] }))?,
        )?;
        fixture.register_programs(&library, &[reduce_entry])?;
        fixture.accept_program_launches(&library)?;
        let programs = library
            .programs()?
            .with_manifest_for_sms(&prog_manifest, 188)?;
        let reduce = bind_reply_reduce(&programs)?;

        let mock = MockExchange::new_with_masks(
            &library,
            0,
            2,
            CAPACITY,
            HIDDEN * 2,
            TOPK,
            WIRE_ROW_BYTES,
            true,
            false,
            Some(reduce),
        )?;
        // Force the mock Spark worker to pause before reading each wave's staging arena so
        // any missing synchronization before slot reuse deterministically corrupts routes.
        mock.set_pre_read_delay(Duration::from_millis(2));
        let link = V41Link::from_mock(mock, 0, CAPACITY as u32, 4);
        let mut wave = NativeTp4Wave::with_link(&library, link)?;

        let input_buf = DeviceAllocation::new(&library, CAPACITY * HIDDEN * 2, Tag::workspace("test/in"))?;
        let wire_buf = DeviceAllocation::new(&library, CAPACITY * WIRE_ROW_BYTES, Tag::workspace("test/wire"))?;
        let ids_buf = DeviceAllocation::new(&library, CAPACITY * TOPK * 4, Tag::workspace("test/ids"))?;
        let weights_buf = DeviceAllocation::new(&library, CAPACITY * TOPK * 4, Tag::workspace("test/w"))?;
        let shared_buf = DeviceAllocation::new(&library, CAPACITY * HIDDEN * 2, Tag::workspace("test/sh"))?;
        // 1.0f32 (0x3f80_0000 = 1_065_353_216 >= 384): if a shorter wave overwrites the
        // staging slot before a slow worker reads a wider wave's route IDs, the worker reads
        // 0x3f80_0000 as an expert_id and fails with "invalid native expert route".
        let weights_bytes: Vec<u8> = (0..(CAPACITY * TOPK))
            .flat_map(|_| 1.0f32.to_le_bytes())
            .collect();
        library.copy_h2d(weights_buf.buffer, &weights_bytes)?;

        let expected_ids = |round: usize, layer: usize, rows: usize| -> Vec<u32> {
            (0..rows)
                .flat_map(|r| {
                    let base = ((round * 13 + layer * 3 + r) % 60) as u32 * TOPK as u32;
                    (0..TOPK as u32).map(move |k| base + k)
                })
                .collect()
        };

        // 1. Unsplit decode/verify waves (`dispatch_ffn` -> `NativePendingFfn::finish`) across
        //    20 rounds alternating 6-row verify and 1-row decode waves over a 2-slot exchange.
        for round in 0..ROUNDS {
            let pattern = [(3usize, 6usize), (4usize, 1usize), (5usize, 1usize)];
            let mut expected = Vec::with_capacity(pattern.len());
            for (layer, m) in pattern {
                let ids = expected_ids(round, layer, m);
                let ids_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
                let ids_slice = CuteafdDeviceBuffer {
                    bytes: m * TOPK * 4,
                    ..ids_buf.buffer
                };
                library.copy_h2d(ids_slice, &ids_bytes)?;
                let tokens: Vec<u64> = (0..m as u64).collect();
                let rows: Vec<ExpertRow> = tokens
                    .iter()
                    .map(|&pos| ExpertRow {
                        request_id: (round as u64) + 1,
                        position: pos,
                        kind: ExpertV2SourceKind::Decode,
                    })
                    .collect();
                let binding = QueryBinding::new(layer)?;
                let routed = test_decode_router_output(
                    layer,
                    m as u32,
                    &tokens,
                    CuteafdDeviceBuffer { bytes: m * HIDDEN * 2, ..input_buf.buffer },
                    CuteafdDeviceBuffer { bytes: m * WIRE_ROW_BYTES, ..wire_buf.buffer },
                    ids_slice,
                    CuteafdDeviceBuffer { bytes: m * TOPK * 4, ..weights_buf.buffer },
                    binding,
                );
                let shared = test_shared_output(
                    layer,
                    m as u32,
                    CuteafdDeviceBuffer { bytes: m * HIDDEN * 2, ..shared_buf.buffer },
                    binding,
                );
                // SAFETY: live test allocations remain immutable until the wave finishes.
                runtime.block_on(async {
                    let pending = unsafe { wave.dispatch_ffn(&routed, routed.stream, 0, &rows)? };
                    let out = unsafe { pending.finish(&shared).await? };
                    ensure!(out.values.bytes == m * HIDDEN * 2, "unexpected FFN output bytes");
                    Ok::<_, anyhow::Error>(())
                })?;
                spark_waves::healthy()?;
                expected.push((layer as u32, m as u32, ids));
            }
            let captured = wave.mock_take_captured();
            assert_eq!(captured.len(), expected.len(), "round {round}: missing captured waves");
            for (got, (layer, rows, want_ids)) in captured.iter().zip(expected) {
                assert_eq!(got.header.layer_id, layer, "round {round}: layer mismatch");
                assert_eq!(got.header.row_count, rows, "round {round}: row_count mismatch");
                let got_ids: Vec<u32> = got.routes.iter().map(|r| r.expert_id).collect();
                assert_eq!(got_ids, want_ids, "round {round} layer {layer}: stale or overwritten routes");
            }
        }

        // 2. Pipelined prefill units (`dispatch_unit` x 2 in flight, then `collect_unit` +
        //    reused slot 0 with a narrower row count) via the shared prefill link.
        let mut prefill_link = wave.take_link().context("missing mock link")?;
        let unit_plan = [(10usize, 6usize), (11usize, 4usize), (12usize, 1usize)];
        #[allow(clippy::too_many_arguments)]
        fn dispatch_test_unit<'a>(
            library: &NativeLibrary,
            wave: &mut NativeTp4Wave<'a>,
            link: &mut V41Link<'a>,
            layer: usize,
            m: usize,
            ids: Vec<u32>,
            input_buf: CuteafdDeviceBuffer,
            wire_buf: CuteafdDeviceBuffer,
            ids_buf: CuteafdDeviceBuffer,
            weights_buf: CuteafdDeviceBuffer,
        ) -> Result<(NativeUnitFfn, Vec<u32>)> {
            let ids_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            let ids_slice = CuteafdDeviceBuffer {
                bytes: m * TOPK * 4,
                ..ids_buf
            };
            library.copy_h2d(ids_slice, &ids_bytes)?;
            let tokens: Vec<u64> = (0..m as u64).collect();
            let rows: Vec<ExpertRow> = tokens
                .iter()
                .map(|&pos| ExpertRow {
                    request_id: 99,
                    position: pos,
                    kind: ExpertV2SourceKind::Prefill,
                })
                .collect();
            let binding = QueryBinding::new(layer)?;
            let routed = test_decode_router_output(
                layer,
                m as u32,
                &tokens,
                CuteafdDeviceBuffer { bytes: m * HIDDEN * 2, ..input_buf },
                CuteafdDeviceBuffer { bytes: m * WIRE_ROW_BYTES, ..wire_buf },
                ids_slice,
                CuteafdDeviceBuffer { bytes: m * TOPK * 4, ..weights_buf },
                binding,
            );
            // SAFETY: live test buffers outlive the unit's collection below.
            let ticket = unsafe { wave.dispatch_unit(link, &routed, routed.stream, 0, &rows)? };
            Ok((ticket, ids))
        }
        let (u0, ids0) = dispatch_test_unit(
            &library, &mut wave, &mut prefill_link, unit_plan[0].0, unit_plan[0].1,
            expected_ids(ROUNDS + 1, unit_plan[0].0, unit_plan[0].1),
            input_buf.buffer, wire_buf.buffer, ids_buf.buffer, weights_buf.buffer,
        )?;
        let (u1, ids1) = dispatch_test_unit(
            &library, &mut wave, &mut prefill_link, unit_plan[1].0, unit_plan[1].1,
            expected_ids(ROUNDS + 1, unit_plan[1].0, unit_plan[1].1),
            input_buf.buffer, wire_buf.buffer, ids_buf.buffer, weights_buf.buffer,
        )?;
        runtime.block_on(async {
            let out0 = unsafe { wave.collect_unit(&mut prefill_link, u0, shared_buf.buffer, 0).await? };
            ensure!(out0.values.bytes == unit_plan[0].1 * HIDDEN * 2);
            Ok::<_, anyhow::Error>(())
        })?;
        let (u2, ids2) = dispatch_test_unit(
            &library, &mut wave, &mut prefill_link, unit_plan[2].0, unit_plan[2].1,
            expected_ids(ROUNDS + 1, unit_plan[2].0, unit_plan[2].1),
            input_buf.buffer, wire_buf.buffer, ids_buf.buffer, weights_buf.buffer,
        )?;
        runtime.block_on(async {
            let out1 = unsafe { wave.collect_unit(&mut prefill_link, u1, shared_buf.buffer, 0).await? };
            ensure!(out1.values.bytes == unit_plan[1].1 * HIDDEN * 2);
            let out2 = unsafe { wave.collect_unit(&mut prefill_link, u2, shared_buf.buffer, 0).await? };
            ensure!(out2.values.bytes == unit_plan[2].1 * HIDDEN * 2);
            Ok::<_, anyhow::Error>(())
        })?;
        spark_waves::healthy()?;
        let captured = prefill_link.take_captured();
        assert_eq!(captured.len(), 3);
        for (got, ((layer, m), want_ids)) in captured.iter().zip(unit_plan.into_iter().zip([ids0, ids1, ids2])) {
            assert_eq!(got.header.layer_id, layer as u32);
            assert_eq!(got.header.row_count, m as u32);
            let got_ids: Vec<u32> = got.routes.iter().map(|r| r.expert_id).collect();
            assert_eq!(got_ids, want_ids, "prefill unit layer {layer}: stale or overwritten routes");
        }
        wave.restore_link(Some(prefill_link))?;

        // 3. Cancellation / early drop with a delayed wave in flight must not deadlock or
        //    poison process health.
        {
            let m = 2usize;
            let ids = expected_ids(ROUNDS + 2, 15, m);
            let ids_bytes: Vec<u8> = ids.iter().flat_map(|v| v.to_le_bytes()).collect();
            let ids_slice = CuteafdDeviceBuffer { bytes: m * TOPK * 4, ..ids_buf.buffer };
            library.copy_h2d(ids_slice, &ids_bytes)?;
            let tokens: Vec<u64> = (0..m as u64).collect();
            let rows: Vec<ExpertRow> = tokens
                .iter()
                .map(|&pos| ExpertRow {
                    request_id: 100,
                    position: pos,
                    kind: ExpertV2SourceKind::Decode,
                })
                .collect();
            let binding = QueryBinding::new(15)?;
            let routed = test_decode_router_output(
                15,
                m as u32,
                &tokens,
                CuteafdDeviceBuffer { bytes: m * HIDDEN * 2, ..input_buf.buffer },
                CuteafdDeviceBuffer { bytes: m * WIRE_ROW_BYTES, ..wire_buf.buffer },
                ids_slice,
                CuteafdDeviceBuffer { bytes: m * TOPK * 4, ..weights_buf.buffer },
                binding,
            );
            // SAFETY: live test buffers outlive `retire_link()` below.
            let pending = unsafe { wave.dispatch_ffn(&routed, routed.stream, 0, &rows)? };
            drop(pending);
            wave.release_waits();
        }
        wave.retire_link();
        spark_waves::healthy()?;
        Ok(())
    }

}
