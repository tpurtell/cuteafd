//! `#1572` Hy4-flash partial/online expert cache runtime state on single GPU 0
//! (decode overlapped with masked Spark waves; prefill stays 100% unmasked on Sparks).
//!
//! Thin adapter delegating step-boundary online swapping, ring-framed `sm_copy_regions`
//! metadata sync, `#1518` pull attach (with clean static fallback), and `253152d6ee`
//! complete-layer filtering verbatim to [`OnlineStepDriver`].

use crate::shared::{
    experts::cache::{
        Boundary, Fitq2LayerDeviceTarget, FixedMapUse, Next, OnlineCacheTelemetry, OnlineStepDriver, RepackDestOwner, SwapEpoch,
        WaveRouteObserver,
    },
    memory::{
        device::{Allocation, Device},
        receipts::Inventory,
        Tag,
    },
    prefix::view,
};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_hy4::families::hy4_flash::Hy4FlashConfig;
use cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission;
use std::{collections::BTreeMap, ffi::c_void, net::SocketAddr, sync::Arc};

/// `#1572` partial/online expert cache state owned by GPU 0 in [`super::execution::Hy4Engine`].
///
/// Declared BEFORE `ranks` in `Hy4Engine` so [`OnlineStepDriver`] / `GpuRepackExecutor` drops
/// before `RankRuntime`'s `Exl3Lane` and CUDA stream.
pub(super) struct PartialExpertCache<'a> {
    /// Per-partial-layer `u64` residency bitsets (`OWNER_LANE_META`).
    bitsets: Allocation<'a>,
    /// Physical layer ID -> `(bitset_byte_offset, skip_spark)`.
    layers: BTreeMap<usize, (usize, bool)>,
    max_rows: usize,
    rtx_ids: Allocation<'a>,
    cold_masks: Allocation<'a>,
    /// BF16 `[decode_rows, LATENT_H]` buffer holding RTX hot routed partial sums passed as the
    /// `shared` addend into `Waves::reduce(..., routed_latent, ...)`.
    hot_latent: Allocation<'a>,
    /// Step 3 online step-boundary driver (`None` in `static` mode or all-complete starts).
    online: Option<OnlineStepDriver<'a>>,
    /// Saves the decode use while the map stays as it is (`static`), for the next start.
    fixed_use: Option<FixedMapUse>,
}

impl<'a> PartialExpertCache<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        library_arc: &'a Arc<NativeLibrary>,
        device: Device<'a>,
        cfg: &Hy4FlashConfig,
        decode_rows: usize,
        cache: &Fitq2PartialCacheAdmission,
        spark_peers: &[SocketAddr],
        get_target: impl FnMut(usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners: Vec<Box<dyn RepackDestOwner + 'a>>,
    ) -> Result<Self> {
        ensure!(
            cache.spark_pool_mode.is_complete(),
            "Hy4-flash capped Spark paging awaits writeback qualification"
        );
        ensure!(
            !cache.partial_layer_ids.is_empty(),
            "Hy4-flash partial expert cache requires nonempty partial_layer_ids"
        );
        let bitset_bytes = usize::try_from(cache.split.bitset_bytes)?;
        let expected_words = cuteafd_core::expert_cache::resident_bitset_words(cfg.experts);
        ensure!(
            cache.split.bitset_stride_bytes == expected_words * 8,
            "Hy4-flash partial expert cache bitset stride {} != expected {}",
            cache.split.bitset_stride_bytes,
            expected_words * 8
        );
        let mut host_bitsets = vec![0u8; bitset_bytes];
        let mut layers = BTreeMap::new();
        let mut partial_entries = Vec::with_capacity(cache.partial_layer_ids.len());
        let mut partial_idx = 0usize;
        for &(layer_id, ref staging) in &cache.rtx_layers {
            if cache.partial_layer_ids.binary_search(&layer_id).is_err() {
                continue;
            }
            let offset = partial_idx
                .checked_mul(cache.split.bitset_stride_bytes)
                .context("Hy4-flash partial bitset offset overflow")?;
            let end = offset
                .checked_add(cache.split.bitset_stride_bytes)
                .context("Hy4-flash partial bitset end overflow")?;
            ensure!(
                end <= host_bitsets.len(),
                "Hy4-flash partial bitset exceeds admitted table"
            );
            let mask = staging.resident_bitset();
            ensure!(
                mask.len() == expected_words,
                "layer {layer_id} bitset word count mismatch"
            );
            for (word_idx, &word) in mask.iter().enumerate() {
                let dst = offset + word_idx * 8;
                host_bitsets[dst..dst + 8].copy_from_slice(&word.to_le_bytes());
            }
            let resident_count: usize = mask.iter().map(|w| w.count_ones() as usize).sum();
            let all_resident = resident_count == cfg.experts;
            layers.insert(layer_id, (offset, all_resident));
            partial_entries.push((layer_id, staging, offset));
            partial_idx += 1;
        }
        ensure!(
            layers.len() == cache.partial_layer_ids.len(),
            "Hy4-flash partial bitset count {} != partial layer count {}",
            layers.len(),
            cache.partial_layer_ids.len()
        );

        let bitsets = Allocation::new(
            device,
            bitset_bytes,
            Tag::workspace(cuteafd_core::expert_cache::OWNER_LANE_META),
        )?;
        let rtx_ids = Allocation::new(
            device,
            usize::try_from(cache.split.split_rtx_ids_bytes)?,
            Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
        )?;
        let cold_masks = Allocation::new(
            device,
            usize::try_from(cache.split.split_cold_masks_bytes)?,
            Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
        )?;
        let hot_latent = Allocation::new(
            device,
            usize::try_from(cache.split.split_hot_shared_bytes)?,
            Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
        )?;

        let online = if let Some(online_cfg) = &cache.online {
            OnlineStepDriver::start(
                "Hy4-flash",
                library_arc,
                device.id,
                cfg.experts,
                &partial_entries,
                cache.spark_pool_mode,
                online_cfg,
                spark_peers,
                get_target,
                dest_owners,
                &mut host_bitsets,
                &mut layers,
            )?
        } else {
            None
        };
        let fixed_use = if online.is_none() { FixedMapUse::start(cache.saved_use.as_ref(), &layers, cfg.experts) } else { None };
        device.run(|| device.library.copy_h2d(bitsets.buffer, &host_bitsets))?;

        tracing::info!(
            boundary = %cache.plan.boundary,
            partial_layers = layers.len(),
            cached_experts = cache.plan.cached_expert_count,
            arena_bytes = cache.arena_layout.bytes(),
            online = online.is_some(),
            online_transport_live = online.as_ref().is_some_and(|o| !o.is_transport_down()),
            saves_use = fixed_use.is_some(),
            ref_off_onboard_layers = cache.reference_off_onboard_layers,
            ref_off_arena_bytes = cache.reference_off_arena_bytes,
            "Hy4-flash EXPERT_SWAP_BOUNDARY partial cache installed on GPU 0"
        );
        Ok(Self {
            bitsets,
            layers,
            max_rows: decode_rows,
            rtx_ids,
            cold_masks,
            hot_latent,
            online,
            fixed_use,
        })
    }

    pub(super) fn observer(&self) -> Option<Arc<WaveRouteObserver>> {
        self.online.as_ref().map(OnlineStepDriver::observer).or_else(|| self.fixed_use.as_ref().map(FixedMapUse::observer))
    }

    pub(super) fn has_online(&self) -> bool {
        self.online.is_some()
    }

    pub(super) fn telemetry(&self) -> Option<OnlineCacheTelemetry> {
        self.online.as_ref().map(OnlineStepDriver::telemetry)
    }

    pub(super) fn layers(&self) -> &BTreeMap<usize, (usize, bool)> { &self.layers }

    pub(super) fn layer_ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.layers.keys().copied()
    }

    pub(super) fn layer_entry(&self, layer: usize) -> Option<(usize, bool)> {
        self.layers.get(&layer).copied()
    }

    pub(super) fn bitset_ptr(&self, offset: usize) -> *mut c_void {
        self.bitsets.buffer.ptr.wrapping_byte_add(offset)
    }

    pub(super) fn split_buffers(
        &self,
        rows: usize,
        topk: usize,
        latent_h: usize,
    ) -> Result<(CuteafdDeviceBuffer, CuteafdDeviceBuffer, CuteafdDeviceBuffer)> {
        ensure!(
            rows <= self.max_rows,
            "Hy4-flash partial decode rows {rows} exceed max_rows {}",
            self.max_rows
        );
        let route_bytes = rows
            .checked_mul(topk * 4)
            .context("Hy4-flash partial route bytes overflow")?;
        let mask_bytes = rows
            .checked_mul(4)
            .context("Hy4-flash partial cold_masks bytes overflow")?;
        let out_bytes = rows
            .checked_mul(latent_h * 2)
            .context("Hy4-flash partial hot_latent bytes overflow")?;
        Ok((
            view(self.rtx_ids.buffer, 0, route_bytes)?,
            view(self.cold_masks.buffer, 0, mask_bytes)?,
            view(self.hot_latent.buffer, 0, out_bytes)?,
        ))
    }

    /// # Safety
    /// Forwarded to [`OnlineStepDriver::begin_step`]: `stream` must be GPU 0's live compute
    /// stream, paired with [`Self::end_step`] on the same stream, and drained before dropping.
    pub(super) unsafe fn begin_step(&mut self, stream: *mut c_void) -> Result<Option<(SwapEpoch, usize)>> {
        let Some(online) = &mut self.online else {
            return Ok(None);
        };
        let bitsets_base = self.bitsets.buffer.ptr;
        // SAFETY: `self.bitsets` covers every swappable layer's bitset extent on GPU 0 and is
        // disjoint from every layer's `descriptor_map` and `lane_meta_stage`.
        unsafe { online.begin_step(bitsets_base, stream).map(Some) }
    }

    /// # Safety
    /// Forwarded to [`OnlineStepDriver::end_step`]: `stream` must be the same live GPU 0 compute
    /// stream passed to [`Self::begin_step`] and `token` its matching returned token.
    pub(super) unsafe fn end_step(
        &mut self,
        token: Option<(SwapEpoch, usize)>,
        stream: *mut c_void,
    ) -> Result<()> {
        let Some(token) = token else {
            return Ok(());
        };
        let Some(online) = &mut self.online else {
            return Ok(());
        };
        // SAFETY: forwarded from caller.
        unsafe { online.end_step(token, stream) }
    }

    /// Set with online expert swaps.
    pub(super) fn online_mut(&mut self) -> Option<&mut OnlineStepDriver<'a>> {
        self.online.as_mut()
    }

    /// `at` on the online expert map, on `device` if it may read events or start copies. Without online swaps nothing happens,
    /// and a hold only changes the host's state.
    pub(super) fn at_boundary(&mut self, device: Device<'_>, at: Boundary) -> Result<Next> {
        let Some(map) = self.online_mut() else { return Ok(Next::default()) };
        if at == Boundary::Hold { return at.run(Some(map)); }
        device.run(|| at.run(Some(map)))
    }

    pub(super) fn drain_repack_shutdown(&self) -> Result<()> {
        let Some(online) = &self.online else {
            return Ok(());
        };
        online.drain_repack_shutdown()
    }

    pub(super) fn inventory(&self, retained_inv: &mut Inventory<'_>) -> Result<()> {
        retained_inv.device("hy4_flash.expert_cache.0.bitsets", self.bitsets.buffer)?;
        retained_inv.device("hy4_flash.expert_cache.0.split_rtx_ids", self.rtx_ids.buffer)?;
        retained_inv.device("hy4_flash.expert_cache.0.split_cold_masks", self.cold_masks.buffer)?;
        retained_inv.device("hy4_flash.expert_cache.0.split_hot_shared", self.hot_latent.buffer)?;
        if let Some(online) = &self.online {
            retained_inv.pinned(
                "hy4_flash.expert_cache.0.lane_meta_stage",
                online.lane_meta_stage_buffer(),
            )?;
        }
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn for_online_test(
        device: Device<'a>,
        online: Option<OnlineStepDriver<'a>>,
    ) -> Result<Self> { Self::for_test(device, BTreeMap::new(), 4, 64, online) }

    /// `layers` as the field of that name. Every buffer has `row_bytes` for each of `max_rows` rows.
    pub(super) fn for_test(device: Device<'a>, layers: BTreeMap<usize, (usize, bool)>, max_rows: usize, row_bytes: usize,
        online: Option<OnlineStepDriver<'a>>) -> Result<Self> {
        let alloc = || Allocation::new(device, max_rows * row_bytes, Tag::workspace("test/hy4-cache"));
        Ok(Self { bitsets: alloc()?, layers, max_rows, rtx_ids: alloc()?, cold_masks: alloc()?, hot_latent: alloc()?, online, fixed_use: None })
    }
}
