//! Thin Qwen4 MoE (`qwen4_moe`) runtime adapter over the shared `#1520` / `#1576`
//! `EXPERT_SWAP_BOUNDARY=static|on` partial & online expert cache infrastructure
//! (`cuteafd-core::expert_cache`, `cuteafd-loader-placement::placement::expert_cache`,
//! `cuteafd-daemon-shared::shared::experts::cache::driver::OnlineStepDriver`).

use crate::shared::{
    experts::cache::{
        Fitq2LayerDeviceTarget, FixedMapUse, OnlineCacheTelemetry, OnlineStepDriver, RepackDestOwner,
        SwapEpoch, WaveRouteObserver,
    },
    memory::{
        device::{Allocation, Device},
        Tag,
    },
};
use anyhow::{ensure, Context, Result};
#[cfg(test)]
use anyhow::bail;
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary};
use cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission;
use cuteafd_loader_qwen4::families::qwen4::Qwen4Config;
use std::{
    collections::BTreeMap,
    ffi::c_void,
    net::SocketAddr,
    sync::Arc,
};

/// `#1576` partial/online expert cache runtime state on single GPU 0 (decode overlapped with
/// masked Spark waves; prefill stays 100% unmasked on Sparks).
///
/// Declared BEFORE `LocalRouted` in `HybridExperts` so `OnlineStepDriver`'s `GpuRepackExecutor`
/// drops strictly before the GPU weight arena.
pub struct PartialExpertCache<'a> {
    /// Per-partial-layer `u64` residency bitsets (`OWNER_LANE_META`).
    bitsets: Allocation<'a>,
    /// Physical layer ID -> `(bitset_byte_offset, skip_spark)`.
    pub(crate) layers: BTreeMap<usize, (usize, bool)>,
    pub(crate) max_rows: usize,
    rtx_ids: Allocation<'a>,
    cold_masks: Allocation<'a>,
    hot_plus_shared: Allocation<'a>,
    /// Step 3 online step-boundary driver (`None` in `static` mode or all-complete starts).
    online: Option<OnlineStepDriver<'a>>,
    /// Saves the decode use while the map stays as it is (`static`), for the next start.
    fixed_use: Option<FixedMapUse>,
    #[cfg(test)]
    pub(crate) fail_next_online_tick: Option<String>,
}

impl<'a> PartialExpertCache<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        library_arc: &'a Arc<NativeLibrary>,
        device: Device<'a>,
        cfg: &Qwen4Config,
        decode_rows: usize,
        cache: &Fitq2PartialCacheAdmission,
        spark_peers: &[SocketAddr],
        get_target: impl FnMut(usize) -> Result<Option<Fitq2LayerDeviceTarget>>,
        dest_owners: Vec<Box<dyn RepackDestOwner + 'a>>,
    ) -> Result<Self> {
        ensure!(
            cache.spark_pool_mode.is_complete(),
            "Qwen4 MoE capped Spark paging awaits writeback qualification"
        );
        ensure!(
            !cache.partial_layer_ids.is_empty(),
            "Qwen4 MoE partial expert cache requires nonempty partial_layer_ids"
        );
        let bitset_bytes = usize::try_from(cache.split.bitset_bytes)?;
        let expected_words = cuteafd_core::expert_cache::resident_bitset_words(cfg.experts);
        ensure!(
            cache.split.bitset_stride_bytes == expected_words * 8,
            "Qwen4 MoE partial expert cache bitset stride {} != expected {}",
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
                .context("Qwen4 MoE partial bitset offset overflow")?;
            let end = offset
                .checked_add(cache.split.bitset_stride_bytes)
                .context("Qwen4 MoE partial bitset end overflow")?;
            ensure!(
                end <= host_bitsets.len(),
                "Qwen4 MoE partial bitset exceeds admitted table"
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
            "Qwen4 MoE partial bitset count {} != partial layer count {}",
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
        let hot_plus_shared = Allocation::new(
            device,
            usize::try_from(cache.split.split_hot_shared_bytes)?,
            Tag::workspace(cuteafd_core::expert_cache::OWNER_SPLIT_WORK),
        )?;

        let online = if let Some(online_cfg) = &cache.online {
            OnlineStepDriver::start(
                "Qwen4 MoE",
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
            "Qwen4 MoE EXPERT_SWAP_BOUNDARY partial cache installed on GPU 0"
        );
        Ok(Self {
            bitsets,
            layers,
            max_rows: decode_rows,
            rtx_ids,
            cold_masks,
            hot_plus_shared,
            online,
            fixed_use,
            #[cfg(test)]
            fail_next_online_tick: None,
        })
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

    pub fn layer_entry(&self, layer_id: usize) -> Option<(usize, bool)> {
        self.layers.get(&layer_id).copied()
    }

    pub fn bitset_ptr(&self, offset: usize) -> *mut c_void {
        self.bitsets.buffer.ptr.wrapping_byte_add(offset)
    }

    pub fn bitsets_buffer(&self) -> CuteafdDeviceBuffer {
        self.bitsets.buffer
    }

    pub fn rtx_ids_buffer(&self) -> CuteafdDeviceBuffer {
        self.rtx_ids.buffer
    }

    pub fn cold_masks_buffer(&self) -> CuteafdDeviceBuffer {
        self.cold_masks.buffer
    }

    pub fn hot_plus_shared_buffer(&self) -> CuteafdDeviceBuffer {
        self.hot_plus_shared.buffer
    }

    pub fn lane_meta_stage_buffer(&self) -> Option<CuteafdHostBuffer> {
        self.online.as_ref().map(OnlineStepDriver::lane_meta_stage_buffer)
    }

    /// Before layer 0 / CUDA graph replay of a decode step: sync any changed `(descriptor_map,
    /// resident_bitset)` tables via ring-framed stream-ordered `sm_copy_regions` (zero `stream.drain()`).
    ///
    /// # Safety
    /// - `stream` must be a valid, live CUDA stream handle on GPU 0 that stays alive until all
    ///   async copies queued on it complete (including on mid-batch error).
    /// - The caller must pair a `Some(token)` result with [`Self::end_step`] on the same `stream`,
    ///   and must drain `stream` before dropping `self`.
    pub unsafe fn begin_step(&mut self, stream: *mut c_void) -> Result<Option<(SwapEpoch, usize)>> {
        let bitsets_base = self.bitsets.buffer.ptr;
        let Some(online) = &mut self.online else {
            return Ok(None);
        };
        // SAFETY: `self.bitsets` is owned by `self` on GPU 0 covering every swappable layer's
        // `bitset_device_offset..+bitset_bytes` and disjoint from `descriptor_map` and
        // `lane_meta_stage`; `stream` and pairing/drain invariants are forwarded from the caller.
        unsafe { online.begin_step(bitsets_base, stream).map(Some) }
    }

    /// After a decode step completes submission: record a non-blocking GPU completion event on `stream`.
    ///
    /// # Safety
    /// - `stream` must be the same valid, live CUDA stream handle on GPU 0 passed to the matching
    ///   [`Self::begin_step`] call, and must remain live until completion or drain before dropping `self`.
    /// - `token` must be the exact unreleased token returned by the immediately preceding
    ///   [`Self::begin_step`] call.
    pub unsafe fn end_step(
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
        // SAFETY: forwarded from this method's `# Safety` contract.
        unsafe { online.end_step(token, stream) }
    }

    /// Pin the active resident-expert map snapshot across one draft + verify + commit round
    /// (`#1520` Step 4 Option C3).
    pub fn begin_round(&mut self) {
        let Some(online) = &mut self.online else {
            return;
        };
        let _ = online.begin_spec_round();
    }

    /// Non-blocking mid-round `#1518` pull/repack transfer pump invoked between draft and verify
    /// while keeping the pinned resident-expert map immutable.
    pub fn pump_transfers(&mut self) -> Result<()> {
        let Some(online) = &mut self.online else {
            return Ok(());
        };
        online.pump_transfers()?;
        Ok(())
    }

    /// Release the active round-level map pin before `accept` (or on error/cancel drop).
    pub fn end_round(&mut self) {
        let Some(online) = &mut self.online else {
            return;
        };
        let _ = online.end_spec_round();
    }

    /// Prefill-boundary hook (`#1746`/`#1743`/`#1649`): advances already-ordered `#1518` pulls
    /// and async GPU repacks, frees staging slots, and commits ready swaps when unpinned without
    /// draining decode route deltas or ordering new swaps.
    pub fn land_transfers(&mut self) -> Result<()> {
        let Some(online) = &mut self.online else {
            return Ok(());
        };
        online.land_transfers()?;
        Ok(())
    }

    /// Legal step-boundary hook (invoked after step commit): drains route deltas, polls fences,
    /// commits ready swaps, and schedules new `#1518` pulls without stalling.
    pub fn tick(&mut self) -> Result<()> {
        #[cfg(test)]
        if let Some(reason) = self.fail_next_online_tick.take() {
            bail!("{reason}");
        }
        let Some(online) = &mut self.online else {
            return Ok(());
        };
        online.tick()?;
        Ok(())
    }

    /// Synchronize the async repack stream during orderly shutdown before dropping arenas.
    pub fn drain_repack_shutdown(&self) -> Result<()> {
        let Some(online) = &self.online else {
            return Ok(());
        };
        online.drain_repack_shutdown()
    }

    #[cfg(test)]
    pub(crate) fn for_online_test(
        device: Device<'a>,
        online: Option<OnlineStepDriver<'a>>,
    ) -> Result<Self> {
        let alloc = || Allocation::new(device, 256, Tag::workspace("test/qwen4-land-1746"));
        Ok(Self {
            bitsets: alloc()?,
            layers: BTreeMap::new(),
            max_rows: 4,
            rtx_ids: alloc()?,
            cold_masks: alloc()?,
            hot_plus_shared: alloc()?,
            online,
            fixed_use: None,
            fail_next_online_tick: None,
        })
    }
}
