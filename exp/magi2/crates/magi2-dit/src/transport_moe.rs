//! Zero-copy device coordinator bridge connecting `magi2-dit` directly to `magi2-transport`
//! (`Driver::open_link` / `Driver::open`, `Client::send_split`, `Client::receive_merged`,
//! `Driver::execute`) over GPU allocations without routing wire payloads through host `Vec`s.
//!
//! Follows the exact session, header-digest, FIFO per-link sequencing (starting at 0, skipping
//! empty origin tail spans), depth-3 pipelining, and owner-order finish contract in
//! `exp/magi2/native/moe/README.md`.

use crate::DitError;
use anyhow::{ensure, Result};
use cuteafd_ffi::CuteafdDeviceBuffer;
use magi2_core::{
    abi::{MagiMoeV1Descriptor, MagiMoeV1HeadRecord, MagiMoeV1RowSpan},
    m2af::M2AF_RING_DEPTH,
    validate_checkpoint_dir, DeviceRank,
};
use magi2_transport::{Client, Driver, Plan};
use sha2::{Digest, Sha256};
use std::collections::VecDeque;
use std::path::Path;

/// Computes the exact lowercase-hex SHA-256 of the JSON serialization of
/// `magi2_core::validate_checkpoint_dir(path, false)?.validated_shards` required by `Session::plan`.
pub fn checkpoint_header_digest(model_dir: &Path) -> Result<String, DitError> {
    let report = validate_checkpoint_dir(model_dir, false)?;
    let bytes = serde_json::to_vec(&report.validated_shards)
        .map_err(|e| DitError::InvalidArgument(format!("serialize validated_shards: {e}")))?;
    let digest = Sha256::digest(&bytes);
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

/// Zero-copy GPU-resident MoE layer dispatch interface (never copies activations through host RAM).
pub trait DeviceMoEExecutor {
    /// Dispatches one routed MoE layer (`2..=37`) at denoising `step` directly from GPU allocation
    /// `split_gpu` (`[rank_rows, 16, 512]` BF16) into a distinct GPU allocation `merged_gpu`
    /// (`[rank_rows, 16, 512]` BF16), joining every remote Spark owner and any local RTX heads
    /// before returning to coordinator `merge_linear`.
    ///
    /// # Safety
    /// `split_gpu` and `merged_gpu` must be distinct, live, stream-ready `[rank_rows, 16, 512]`
    /// BF16 device allocations on this coordinator rank's CUDA device, valid until return.
    unsafe fn execute_layer_device(
        &mut self,
        step: u16,
        layer: u16,
        split_gpu: CuteafdDeviceBuffer,
        merged_gpu: CuteafdDeviceBuffer,
        local_head_records: Option<&[MagiMoeV1HeadRecord]>,
    ) -> Result<()>;
}

/// Coordinator-side device bridge driving `magi2_transport::Driver` + one `Client` per Spark owner
/// in ascending owner order, pipelining up to `M2AF_RING_DEPTH` (`3`) waves per link.
pub struct M2afCoordinatorBridge<'a> {
    pub plan: Plan,
    pub origin_rank: u8,
    pub driver: Driver<'a>,
    /// One connected `Client` per Spark owner that holds at least one remote head, in ascending owner order.
    pub clients: Vec<Client<'a>>,
    local_seq: u64,
}

impl<'a> M2afCoordinatorBridge<'a> {
    pub fn new(
        plan: Plan,
        origin_rank: u8,
        driver: Driver<'a>,
        clients: Vec<Client<'a>>,
    ) -> Result<Self> {
        let active_sparks = plan
            .assignment()
            .rank_heads
            .iter()
            .filter(|(rank, hs)| matches!(rank, DeviceRank::Spark(_)) && !hs.is_empty())
            .count();
        ensure!(
            clients.len() == active_sparks,
            "expected {active_sparks} Spark clients in owner order, got {}",
            clients.len()
        );
        Ok(Self {
            plan,
            origin_rank,
            driver,
            clients,
            local_seq: 0,
        })
    }

    /// Returns the non-empty `(row_start, live_rows)` wave slices owned by `origin_rank` for one layer,
    /// matching `magi2-transport`'s exact FIFO sequence rule (skipping empty tail spans).
    pub fn nonempty_origin_waves(&self) -> Vec<(u32, u32)> {
        let idx = usize::from(self.origin_rank);
        self.plan
            .schedule()
            .slices
            .iter()
            .filter_map(|s| {
                let n = s.per_rtx_rows[idx];
                (n > 0).then_some((s.per_rtx_starts[idx], n))
            })
            .collect()
    }

    /// Cleanly drains and finishes every Spark client in ascending owner order at end of trajectory.
    pub fn finish(self) -> Result<()> {
        for client in self.clients {
            client.finish()?;
        }
        Ok(())
    }
}

impl<'a> DeviceMoEExecutor for M2afCoordinatorBridge<'a> {
    unsafe fn execute_layer_device(
        &mut self,
        step: u16,
        layer: u16,
        split_gpu: CuteafdDeviceBuffer,
        merged_gpu: CuteafdDeviceBuffer,
        local_head_records: Option<&[MagiMoeV1HeadRecord]>,
    ) -> Result<()> {
        ensure!(
            split_gpu.ptr != merged_gpu.ptr,
            "split_gpu and merged_gpu must be distinct device allocations"
        );
        let waves = self.nonempty_origin_waves();
        ensure!(!waves.is_empty(), "origin {} has no live waves", self.origin_rank);

        let depth = usize::from(M2AF_RING_DEPTH);
        let mut inflight: VecDeque<(u32, u32)> = VecDeque::with_capacity(depth);
        let local_heads = self
            .plan
            .assignment()
            .rank_heads
            .get(&DeviceRank::Rtx(self.origin_rank))
            .cloned()
            .unwrap_or_default();
        let local_mask = self
            .plan
            .assignment()
            .head_mask_for(DeviceRank::Rtx(self.origin_rank));

        for &(row_start, live_rows) in &waves {
            // 1. Validate FIFO expectation and issue GPU-direct RDMA send_split across all Spark owners.
            for client in &mut self.clients {
                let next = client.next_request()?;
                ensure!(
                    next.step == step
                        && next.layer == layer
                        && next.origin == self.origin_rank
                        && next.row_start == row_start
                        && next.live_rows == live_rows,
                    "M2AF FIFO desync: expected (step={step}, layer={layer}, origin={}, start={row_start}, rows={live_rows}), got {:?}",
                    self.origin_rank,
                    next
                );
                // SAFETY: caller guarantees split_gpu is ready [rank_rows, 16, 512] BF16 on this device.
                unsafe { client.send_split(&mut self.driver, split_gpu)? };
            }
            inflight.push_back((row_start, live_rows));

            // 2. Optionally run RTX-owned local NVFP4 heads for this wave via Driver::execute
            //    (only on single-rank local ownership; SP2 cross-RTX local-head P2P lands in Chunk 2).
            if !local_heads.is_empty() {
                let recs = local_head_records
                    .ok_or_else(|| anyhow::anyhow!("missing local_head_records for RTX heads"))?;
                ensure!(
                    recs.len() == local_heads.len(),
                    "local_head_records count {} != {}",
                    recs.len(),
                    local_heads.len()
                );
                ensure!(
                    self.plan.assignment().rtx_count == 1,
                    "SP2 cross-RTX local-head P2P dispatch is scheduled for Chunk 2"
                );
                let mut desc = MagiMoeV1Descriptor::default();
                desc.layer_idx = layer;
                desc.active_head_count = recs.len() as u8;
                desc.span_count = 1;
                desc.head_mask = local_mask;
                // Contiguous [live_rows, H, 512] when all 16 heads are local, or caller-packed slice:
                let row_stride_bytes = 16u64 * 512 * 2;
                let offset_bytes = u64::from(row_start) * row_stride_bytes;
                desc.spans[0] = MagiMoeV1RowSpan {
                    input_ptr: (split_gpu.ptr as u64) + offset_bytes,
                    output_ptr: (merged_gpu.ptr as u64) + offset_bytes,
                    live_rows,
                    row_start,
                    origin_rank: self.origin_rank,
                    _pad: [0; 7],
                };
                for (i, rec) in recs.iter().enumerate() {
                    desc.heads[i] = *rec;
                }
                let seq = self.local_seq;
                self.local_seq += 1;
                // SAFETY: caller guarantees device buffers & immutable weight arenas are live.
                unsafe { self.driver.execute(desc, local_mask, seq)? };
            }

            // 3. Respect depth-3 credit window: retire oldest wave across all owners when full.
            if inflight.len() == depth {
                let _ = inflight.pop_front();
                for client in &mut self.clients {
                    // SAFETY: merged_gpu is exclusively written per owner's disjoint head mask.
                    unsafe { client.receive_merged(&mut self.driver, merged_gpu)? };
                }
            }
        }

        // 4. Drain all remaining in-flight waves and join every owner before returning to merge_linear!
        while inflight.pop_front().is_some() {
            for client in &mut self.clients {
                // SAFETY: merged_gpu is exclusively written per owner's disjoint head mask.
                unsafe { client.receive_merged(&mut self.driver, merged_gpu)? };
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use magi2_transport::Session;

    #[test]
    fn transport_session_plan_integrates_with_magi2_core_waves_and_heads() {
        let digest = "0".repeat(64);
        let session = Session {
            session: 7201,
            request_id: 41,
            valid_tokens: 58_287,
            steps: 16,
            wave_rows: 8192,
            rtx_count: 2,
            spark_count: 6,
            heads_rtx: 4,
        };
        let plan = session.plan(&digest).expect("Session::plan must succeed");
        assert_eq!(plan.assignment().heads_rtx, 4);
        assert_eq!(plan.assignment().heads_spark, 12);
        assert!(plan.assignment().is_whole_part_aligned());
        assert_eq!(plan.schedule().wave_count, 8);
        let sum_r0: u32 = plan.schedule().slices.iter().map(|s| s.per_rtx_rows[0]).sum();
        let sum_r1: u32 = plan.schedule().slices.iter().map(|s| s.per_rtx_rows[1]).sum();
        assert_eq!(sum_r0 + sum_r1, 58_287);
    }
}
