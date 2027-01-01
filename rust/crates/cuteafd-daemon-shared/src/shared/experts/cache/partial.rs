//! Shared FITQ2 partial residency and online swap state across `1..=2` RTX cards.
use super::{
    CardStepStreams, ExpertMapState, FixedMapUse, Fitq2LayerDeviceTarget, OnlineCacheTelemetry, OnlineStepDriver,
    PrefillSplit, PullTransportClient, RepackDestOwner, SwapEpoch, WaveRouteObserver,
};
use crate::shared::memory::{
    device::{Allocation, Device},
    Tag,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdHostBuffer, NativeLibrary};
use cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission;
use std::{collections::{BTreeMap, BTreeSet}, ffi::c_void, net::SocketAddr, sync::Arc};

/// Identify the initial RTX/Spark split, including whole RTX layers that have
/// no mask. Arena byte sizes alone cannot distinguish equal-sized selections.
fn initial_residency_sha256(
    experts: usize,
    rtx_layers: impl Iterator<Item = usize>,
    layers: &BTreeMap<usize, (usize, bool)>,
    bitsets: &[u8],
) -> String {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update((experts as u64).to_le_bytes());
    let stride = cuteafd_core::expert_cache::resident_bitset_words(experts) * 8;
    for id in rtx_layers {
        hash.update((id as u64).to_le_bytes());
        if let Some(&(offset, skip_spark)) = layers.get(&id) {
            hash.update([1, u8::from(skip_spark)]);
            hash.update(&bitsets[offset..offset + stride]);
        } else {
            hash.update([0]);
        }
    }
    format!("{:x}", hash.finalize())
}

/// The layers whose every expert is on the cards: pinned whole, or completed by the fill of the cache. They need no Spark,
/// but whoever computes one may still send the Sparks a part of it.
pub struct CardLayers {
    pinned: BTreeSet<usize>,
    need_no_spark: BTreeSet<usize>,
}

impl CardLayers {
    pub fn new(pinned: BTreeSet<usize>, cache: Option<&PartialExpertCache<'_>>) -> Self {
        let mut layers = Self { pinned, need_no_spark: BTreeSet::new() };
        layers.read(cache);
        layers
    }

    /// Takes over what the cards hold now. Every step and prefill call begins with this, and all its parts go by the same set.
    /// So far no swap completes a layer or takes an expert from a complete one, so every step finds the same.
    pub fn read(&mut self, cache: Option<&PartialExpertCache<'_>>) {
        self.need_no_spark.clone_from(&self.pinned);
        self.need_no_spark.extend(cache.into_iter().flat_map(PartialExpertCache::complete_layers));
    }

    pub fn need_no_spark(&self, layer: usize) -> bool { self.need_no_spark.contains(&layer) }

    /// Only the layers pinned whole.
    pub fn pinned(&self) -> &BTreeSet<usize> { &self.pinned }
}

/// Decode overlaps local experts with masked Spark waves across `1..=2` RTX cards under one
/// synchronized logical [`SwapEpoch`]. Prefill stays unmasked on Sparks unless the start admitted a [`PrefillSplit`].
pub struct PartialExpertCache<'a> {
    /// Per-card `u64` bitsets of the experts the card computes in decode (`OWNER_LANE_META`, `len == card_count`).
    bitsets: Vec<Allocation<'a>>,
    /// Physical layer ID -> `(bitset_byte_offset, skip_spark)`.
    layers: BTreeMap<usize, (usize, bool)>,
    max_rows: usize,
    rtx_ids: Vec<Allocation<'a>>,
    cold_masks: Vec<Allocation<'a>>,
    /// Landing-card (`landing_card`) shared hot/reduced accumulator (`OWNER_SPLIT_WORK`).
    hot_plus_shared: Allocation<'a>,
    landing_card: usize,
    prefill: Option<PrefillSplit<'a>>,
    /// Step 3 online step-boundary driver (`None` in `static` mode or all-complete starts).
    online: Option<OnlineStepDriver<'a>>,
    /// Saves the decode use while the map stays as it is (`static`), for the next start.
    fixed_use: Option<FixedMapUse>,
}

impl<'a> PartialExpertCache<'a> {
    /// Whole-pinned layers bypass Spark dispatch. A partial layer still needs that path
    /// even though its hot experts share the installed RTX lane.
    pub fn whole_pinned(
        &self,
        family: &str,
        cards: usize,
        mut installed: BTreeSet<usize>,
        explicit: Option<BTreeSet<usize>>,
    ) -> Result<BTreeSet<usize>> {
        ensure!(
            cards == self.card_count(),
            "{family} partial expert cache requires {} coordinator GPU(s) (got {cards})",
            self.card_count()
        );
        for &layer in self.layers.keys() {
            ensure!(installed.contains(&layer), "partial {family} layer {layer} missing from installed RTX lane");
        }
        let Some(pinned) = explicit else {
            installed.retain(|layer| !self.layers.contains_key(layer));
            return Ok(installed);
        };
        for &layer in &pinned {
            ensure!(installed.contains(&layer), "pinned {family} layer {layer} missing from installed RTX lane");
            ensure!(!self.layers.contains_key(&layer), "{family} layer {layer} cannot be both whole-pinned and partial");
        }
        Ok(pinned)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        family: &'static str,
        library_arc: &'a Arc<NativeLibrary>,
        device: Device<'a>,
        experts: usize,
        decode_rows: usize,
        cache: &Fitq2PartialCacheAdmission,
        spark_peers: &[SocketAddr],
        mut get_target: impl FnMut(usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners: Vec<Box<dyn RepackDestOwner + 'a>>,
    ) -> Result<Self> {
        Self::new_multi(
            family,
            library_arc,
            &[device],
            experts,
            decode_rows,
            cache,
            spark_peers,
            |card, layer_id| {
                ensure!(card == 0, "{family} single-card PartialExpertCache::new got card {card}");
                get_target(layer_id)
            },
            vec![dest_owners],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_multi(
        family: &'static str,
        library_arc: &'a Arc<NativeLibrary>,
        devices: &[Device<'a>],
        experts: usize,
        decode_rows: usize,
        cache: &Fitq2PartialCacheAdmission,
        spark_peers: &[SocketAddr],
        get_target: impl FnMut(usize, usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners_by_card: Vec<Vec<Box<dyn RepackDestOwner + 'a>>>,
    ) -> Result<Self> {
        Self::new_multi_with_landing(
            family,
            library_arc,
            devices,
            0,
            experts,
            decode_rows,
            cache,
            spark_peers,
            get_target,
            dest_owners_by_card,
        )
    }

    /// Construct a `1..=2` card [`PartialExpertCache`] whose Spark reply accumulator
    /// (`hot_plus_shared` and optional `prefill_hot_reduced`) lives on `devices[landing_card]`.
    #[allow(clippy::too_many_arguments)]
    pub fn new_multi_with_landing(
        family: &'static str,
        library_arc: &'a Arc<NativeLibrary>,
        devices: &[Device<'a>],
        landing_card: usize,
        experts: usize,
        decode_rows: usize,
        cache: &Fitq2PartialCacheAdmission,
        spark_peers: &[SocketAddr],
        get_target: impl FnMut(usize, usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners_by_card: Vec<Vec<Box<dyn RepackDestOwner + 'a>>>,
    ) -> Result<Self> {
        Self::new_inner(
            family, library_arc, devices, landing_card, experts, decode_rows, cache, spark_peers, None, get_target,
            dest_owners_by_card,
        )
    }

    /// [`Self::new_multi`] for the families' CPU tests: `pull` stands for the attach to the Sparks.
    #[cfg(any(test, feature = "test-support"))]
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_pull_for_test(
        family: &'static str,
        library_arc: &'a Arc<NativeLibrary>,
        devices: &[Device<'a>],
        landing_card: usize,
        experts: usize,
        decode_rows: usize,
        cache: &Fitq2PartialCacheAdmission,
        pull: PullTransportClient<'a>,
        get_target: impl FnMut(usize, usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners_by_card: Vec<Vec<Box<dyn RepackDestOwner + 'a>>>,
    ) -> Result<Self> {
        Self::new_inner(
            family, library_arc, devices, landing_card, experts, decode_rows, cache, &[], Some(Some(pull)), get_target,
            dest_owners_by_card,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        family: &'static str,
        library_arc: &'a Arc<NativeLibrary>,
        devices: &[Device<'a>],
        landing_card: usize,
        experts: usize,
        decode_rows: usize,
        cache: &Fitq2PartialCacheAdmission,
        spark_peers: &[SocketAddr],
        pull_override: Option<Option<PullTransportClient<'a>>>,
        get_target: impl FnMut(usize, usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners_by_card: Vec<Vec<Box<dyn RepackDestOwner + 'a>>>,
    ) -> Result<Self> {
        ensure!(
            cache.spark_pool_mode.is_complete(),
            "{family} capped Spark paging awaits writeback qualification"
        );
        ensure!(
            !cache.partial_layer_ids.is_empty(),
            "{family} partial expert cache requires nonempty partial_layer_ids"
        );
        ensure!(
            !devices.is_empty() && devices.len() == cache.rtx_world(),
            "{family} partial expert cache devices ({}) != admitted rtx_world ({})",
            devices.len(),
            cache.rtx_world()
        );
        ensure!(
            landing_card < devices.len(),
            "{family} partial expert cache landing_card {landing_card} outside 0..{}",
            devices.len()
        );
        ensure!(
            dest_owners_by_card.len() == devices.len(),
            "{family} dest_owners_by_card len {} != devices {}",
            dest_owners_by_card.len(),
            devices.len()
        );
        let bitset_bytes = usize::try_from(cache.split.bitset_bytes)?;
        let expected_words = cuteafd_core::expert_cache::resident_bitset_words(experts);
        ensure!(
            cache.split.bitset_stride_bytes == expected_words * 8,
            "{family} partial expert cache bitset stride {} != expected {}",
            cache.split.bitset_stride_bytes,
            expected_words * 8
        );
        let mut host_bitsets = vec![0u8; bitset_bytes];
        let mut layers = BTreeMap::new();
        let mut partial_entries = Vec::with_capacity(cache.partial_layer_ids.len());
        let mut partial_idx = 0usize;
        let card0_layers = cache
            .card_rtx_layers(0)
            .with_context(|| format!("{family} missing card 0 rtx_layers"))?;
        let card1_layers = if devices.len() == 2 {
            Some(
                cache
                    .card_rtx_layers(1)
                    .with_context(|| format!("{family} missing card 1 rtx_layers"))?,
            )
        } else {
            None
        };
        for &(layer_id, ref staging) in card0_layers {
            if cache.partial_layer_ids.binary_search(&layer_id).is_err() {
                continue;
            }
            PrefillSplit::check_layer(family, layer_id, staging, &cache.split)?;
            let offset = partial_idx
                .checked_mul(cache.split.bitset_stride_bytes)
                .with_context(|| format!("{family} partial bitset offset overflow"))?;
            let end = offset
                .checked_add(cache.split.bitset_stride_bytes)
                .with_context(|| format!("{family} partial bitset end overflow"))?;
            ensure!(
                end <= host_bitsets.len(),
                "{family} partial bitset exceeds admitted table"
            );
            let mask = staging.resident_bitset();
            ensure!(
                mask.len() == expected_words,
                "layer {layer_id} bitset word count mismatch"
            );
            if let Some(c1_layers) = card1_layers {
                let (_, c1_staging) = c1_layers
                    .iter()
                    .find(|(id, _)| *id == layer_id)
                    .with_context(|| format!("{family} card 1 missing partial layer {layer_id}"))?;
                ensure!(
                    c1_staging.resident_bitset() == mask
                        && c1_staging.descriptor_map == staging.descriptor_map,
                    "{family} card 1 partial layer {layer_id} disagrees with card 0 residency"
                );
            }
            for (word_idx, &word) in mask.iter().enumerate() {
                let dst = offset + word_idx * 8;
                host_bitsets[dst..dst + 8].copy_from_slice(&word.to_le_bytes());
            }
            let resident_count: usize = mask.iter().map(|w| w.count_ones() as usize).sum();
            let all_resident = resident_count == experts;
            layers.insert(layer_id, (offset, all_resident));
            partial_entries.push((layer_id, staging, offset));
            partial_idx += 1;
        }
        ensure!(
            layers.len() == cache.partial_layer_ids.len(),
            "{family} partial bitset count {} != partial layer count {}",
            layers.len(),
            cache.partial_layer_ids.len()
        );

        let mut bitsets = Vec::with_capacity(devices.len());
        let mut rtx_ids = Vec::with_capacity(devices.len());
        let mut cold_masks = Vec::with_capacity(devices.len());
        for &device in devices {
            bitsets.push(Allocation::new(
                device,
                bitset_bytes,
                Tag::workspace(cuteafd_core::expert_cache::OWNER_LANE_META),
            )?);
            rtx_ids.push(Allocation::new(
                device,
                usize::try_from(cache.split.split_rtx_ids_bytes)?,
                Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
            )?);
            cold_masks.push(Allocation::new(
                device,
                usize::try_from(cache.split.split_cold_masks_bytes)?,
                Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
            )?);
        }
        let hot_plus_shared = Allocation::new(
            devices[landing_card],
            usize::try_from(cache.split.split_hot_shared_bytes)?,
            Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
        )?;

        let device_ids: Vec<i32> = devices.iter().map(|d| d.id).collect();
        let mut online = if let Some(online_cfg) = &cache.online {
            OnlineStepDriver::start_multi_inner(
                family,
                library_arc,
                &device_ids,
                experts,
                &partial_entries,
                cache.spark_pool_mode,
                online_cfg,
                spark_peers,
                pull_override,
                get_target,
                dest_owners_by_card,
                &mut host_bitsets,
                &mut layers,
            )?
        } else {
            None
        };
        let fixed_use = if online.is_none() { FixedMapUse::start_for_cache(cache, &layers, experts) } else { None };
        let prefill = PrefillSplit::admitted_with_landing(
            devices,
            landing_card,
            &cache.split,
            experts,
            &mut host_bitsets,
            &layers,
            online.as_mut(),
        )?;
        for (&device, bs) in devices.iter().zip(&bitsets) {
            device.run(|| device.library.copy_h2d(bs.buffer, &host_bitsets))?;
        }

        tracing::info!(
            boundary = %cache.plan.boundary,
            rtx_world = devices.len(),
            landing_card,
            spark_pool_mode = %cache.spark_pool_mode,
            initial_residency_sha256 = %initial_residency_sha256(
                experts, card0_layers.iter().map(|(id, _)| *id), &layers, &host_bitsets,
            ),
            masked_layers = layers.values().filter(|(_, skip)| !*skip).count(),
            partial_layers = layers.len(),
            cached_experts = cache.plan.cached_expert_count,
            arena_bytes = cache.total_arena_bytes(),
            prefill_on_card = if prefill.is_some() { "all" } else { "none" },
            online = online.is_some(),
            online_transport_live = online.as_ref().is_some_and(|o| !o.is_transport_down()),
            saves_use = fixed_use.is_some(),
            ref_off_onboard_layers = cache.reference_off_onboard_layers,
            ref_off_arena_bytes = cache.reference_off_arena_bytes,
            "{family} EXPERT_SWAP_BOUNDARY partial cache installed"
        );
        Ok(Self {
            bitsets,
            layers,
            max_rows: decode_rows,
            rtx_ids,
            cold_masks,
            hot_plus_shared,
            landing_card,
            prefill,
            online,
            fixed_use,
        })
    }

    pub fn card_count(&self) -> usize {
        self.bitsets.len()
    }

    pub fn landing_card(&self) -> usize {
        self.landing_card
    }

    /// Set when the card computes experts of partial layers in prefill. Prefill then needs the map's step boundary like
    /// decode.
    pub fn prefill_split(&self) -> Option<&PrefillSplit<'a>> {
        self.prefill.as_ref()
    }

    /// Experts of `layer` the card shall compute in prefill while it holds them, from the next step boundary on.
    pub fn set_prefill_on_card(&mut self, layer: usize, wanted: &[u64]) -> Result<()> {
        let split = self.prefill.as_mut().context("this start admitted no prefill on the card (EXPERT_PREFILL_ON_CARD=none)")?;
        split.share.set_wanted(layer, wanted)
    }

    /// The driver of the online expert map; `None` without online swaps.
    pub fn online_mut(&mut self) -> Option<&mut OnlineStepDriver<'a>> {
        self.online.as_mut()
    }

    /// The online expert map for diagnosis; `None` without online swaps ([`OnlineStepDriver::map_state_multi`]).
    pub fn map_state(&self, card: bool) -> Result<Option<ExpertMapState>> {
        let Some(online) = &self.online else { return Ok(None) };
        let bitsets: Vec<&Allocation<'_>> = self.bitsets.iter().collect();
        online.map_state_multi(&bitsets, self.prefill.as_ref().map(|split| &split.share), card).map(Some)
    }

    pub fn observer(&self) -> Option<Arc<WaveRouteObserver>> {
        self.online.as_ref().map(OnlineStepDriver::observer).or_else(|| self.fixed_use.as_ref().map(FixedMapUse::observer))
    }

    pub fn has_online(&self) -> bool {
        self.online.is_some()
    }

    pub fn telemetry(&self) -> Option<OnlineCacheTelemetry> {
        self.online.as_ref().map(OnlineStepDriver::telemetry)
    }

    pub fn bitset_ptr(&self, offset: usize) -> *mut c_void {
        self.card_bitset_ptr(0, offset)
    }

    pub fn card_bitset_ptr(&self, card: usize, offset: usize) -> *mut c_void {
        self.bitsets[card].buffer.ptr.wrapping_byte_add(offset)
    }

    pub fn layers(&self) -> &BTreeMap<usize, (usize, bool)> {
        &self.layers
    }
    /// Layers of the cache whose every expert is on the cards.
    pub fn complete_layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.layers.iter().filter(|(_, (_, whole))| *whole).map(|(&layer, _)| layer)
    }
    pub fn max_rows(&self) -> usize {
        self.max_rows
    }
    pub fn bitsets(&self) -> &Allocation<'a> {
        &self.bitsets[0]
    }
    pub fn card_bitsets(&self, card: usize) -> &Allocation<'a> {
        &self.bitsets[card]
    }
    pub fn rtx_ids(&self) -> &Allocation<'a> {
        &self.rtx_ids[0]
    }
    pub fn card_rtx_ids(&self, card: usize) -> &Allocation<'a> {
        &self.rtx_ids[card]
    }
    pub fn cold_masks(&self) -> &Allocation<'a> {
        &self.cold_masks[0]
    }
    pub fn card_cold_masks(&self, card: usize) -> &Allocation<'a> {
        &self.cold_masks[card]
    }
    pub fn hot_plus_shared(&self) -> &Allocation<'a> {
        &self.hot_plus_shared
    }

    pub fn lane_meta_stage_buffer(&self) -> Option<CuteafdHostBuffer> {
        self.online
            .as_ref()
            .map(OnlineStepDriver::lane_meta_stage_buffer)
    }

    /// # Safety
    /// Keep the GPU 0 stream live through completion, pair each token with
    /// [`Self::end_step`] on that stream and drain before dropping the cache, even on error.
    pub unsafe fn begin_step(&mut self, stream: *mut c_void) -> Result<Option<(SwapEpoch, usize)>> {
        // SAFETY: forwarded caller contract.
        unsafe { self.begin_step_multi(&[stream]) }
    }

    /// # Safety
    /// Keep every card's stream live through completion, pair each token with
    /// [`Self::end_step_multi`] on those streams, and drain before dropping the cache.
    pub unsafe fn begin_step_multi(
        &mut self,
        streams: &[*mut c_void],
    ) -> Result<Option<(SwapEpoch, usize)>> {
        let Some(online) = &mut self.online else {
            return Ok(None);
        };
        let bases: Vec<*mut c_void> = self.bitsets.iter().map(|b| b.buffer.ptr).collect();
        let share = self.prefill.as_mut().map(|split| &mut split.share);
        // SAFETY: Owned per-card bitsets cover every swappable layer and the table of `share`, and are disjoint from
        // descriptor maps and lane metadata. The caller guarantees stream and token lifetimes.
        unsafe { online.begin_step_multi_with_prefill(&bases, share, streams).map(Some) }
    }

    /// # Safety
    /// Keep every card's publish and reader streams live through completion, pair each token with
    /// [`Self::end_step_multi_streams`] covering all reader streams on each card, and drain before
    /// dropping the cache.
    pub unsafe fn begin_step_multi_streams(
        &mut self,
        cards: &[CardStepStreams<'_>],
    ) -> Result<Option<(SwapEpoch, usize)>> {
        let Some(online) = &mut self.online else {
            return Ok(None);
        };
        let bases: Vec<*mut c_void> = self.bitsets.iter().map(|b| b.buffer.ptr).collect();
        let share = self.prefill.as_mut().map(|split| &mut split.share);
        // SAFETY: Owned per-card bitsets cover every swappable layer and the table of `share`, and
        // are disjoint from descriptor maps and lane metadata. The caller guarantees stream lifetimes.
        unsafe {
            online
                .begin_step_multi_streams_with_prefill(&bases, share, cards)
                .map(Some)
        }
    }

    /// # Safety
    /// Pass the unreleased token and live stream from the matching [`Self::begin_step`].
    /// Drain the stream before dropping the cache.
    pub unsafe fn end_step(
        &mut self,
        token: (SwapEpoch, usize),
        stream: *mut c_void,
    ) -> Result<()> {
        // SAFETY: forwarded caller contract.
        unsafe { self.end_step_multi(token, &[stream]) }
    }

    /// # Safety
    /// Pass the unreleased token and live per-card streams from [`Self::begin_step_multi`].
    /// Drain all streams before dropping the cache.
    pub unsafe fn end_step_multi(
        &mut self,
        token: (SwapEpoch, usize),
        streams: &[*mut c_void],
    ) -> Result<()> {
        let Some(online) = &mut self.online else {
            return Ok(());
        };
        // SAFETY: The caller guarantees pairing and stream lifetimes.
        unsafe { online.end_step_multi(token, streams) }
    }

    /// # Safety
    /// Pass the unreleased token and live per-card publish/reader streams from
    /// [`Self::begin_step_multi_streams`]. Drain all streams before dropping the cache.
    pub unsafe fn end_step_multi_streams(
        &mut self,
        token: (SwapEpoch, usize),
        cards: &[CardStepStreams<'_>],
    ) -> Result<()> {
        let Some(online) = &mut self.online else {
            return Ok(());
        };
        // SAFETY: The caller guarantees pairing and stream lifetimes.
        unsafe { online.end_step_multi_streams(token, cards) }
    }

    pub fn begin_round(&mut self) {
        if let Some(online) = &mut self.online {
            let _ = online.begin_spec_round();
        }
    }

    pub fn end_round(&mut self) {
        if let Some(online) = &mut self.online {
            let _ = online.end_spec_round();
        }
    }

    pub fn pump_transfers(&mut self) -> Result<()> {
        if let Some(online) = &mut self.online {
            online.pump_transfers()?;
        }
        Ok(())
    }

    pub fn land_transfers(&mut self) -> Result<()> {
        if let Some(online) = &mut self.online {
            online.land_transfers()?;
        }
        Ok(())
    }

    pub fn tick(&mut self) -> Result<()> {
        if let Some(online) = &mut self.online {
            online.tick()?;
        }
        Ok(())
    }

    pub fn drain_repack_shutdown(&self) -> Result<()> {
        if let Some(online) = &self.online {
            online.drain_repack_shutdown()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initial_residency_tracks_expert_and_physical_layer_identity() {
        let layers = BTreeMap::from([(3, (0, false)), (4, (8, false))]);
        let digest = |whole, masks: [u64; 2]| {
            let bytes = masks.into_iter().flat_map(u64::to_le_bytes).collect::<Vec<_>>();
            initial_residency_sha256(64, [whole, 3, 4].into_iter(), &layers, &bytes)
        };
        let first = digest(1, [1, 2]);
        assert_eq!(first, digest(1, [1, 2]));
        assert_ne!(first, digest(1, [2, 1]));
        assert_ne!(first, digest(1, [1, 4]));
        assert_ne!(first, digest(2, [1, 2]));
    }
}
