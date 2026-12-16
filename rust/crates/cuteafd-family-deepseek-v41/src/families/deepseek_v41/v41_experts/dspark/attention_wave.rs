//! One-stream draft attention with generation-checked committed cache reads.
use crate::shared::decode_graph::{fatal_drain, BindingGraphs};
use super::{DsparkAttentionOutput, DsparkProjection, DsparkWeights, ProjectionKind};
use crate::families::deepseek_v41::v41_dspark_cache::{DsparkWindow, WindowGeometry, WindowLease, WindowRead};
use crate::families::deepseek_v41::v41_trellis_core::DsparkDenseTrellisWeights;
use crate::shared::memory::Tag;
use crate::shared::memory::{DeviceAllocation, HostAllocation};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary, V41AttentionOps, V41DsparkAttention};
use std::ffi::c_void;
pub struct DsparkAttentionWave<'weights, 'library> {
    standalone: &'weights crate::shared::memory::StandaloneStream<'library>,
    qa: DsparkProjection<'weights, 'library>,
    qb: DsparkProjection<'weights, 'library>,
    kv: DsparkProjection<'weights, 'library>,
    output: DsparkAttentionOutput<'weights, 'library>,
    ops: V41AttentionOps<'library>,
    attention: V41DsparkAttention<'library>,
    q_norm: CuteafdDeviceBuffer,
    kv_norm: CuteafdDeviceBuffer,
    sink: CuteafdDeviceBuffer,
    draft: DeviceAllocation<'library>,
    positions: DeviceAllocation<'library>,
    descriptors: DeviceAllocation<'library>,
    staging: HostAllocation<'library>,
    requests: u32,
    width: usize,
    graph: BindingGraphs<'library, (u32, u64)>,
    ready: Option<u32>,
}
impl<'library> DsparkWeights<'library> {
    pub fn attention_wave(
        &self,
        stage: usize,
        requests: u32,
        budget: usize,
    ) -> Result<DsparkAttentionWave<'_, 'library>> {
        if let Some(trellis) = &self.trellis { return DsparkAttentionWave::new_trellis(self, trellis, stage, requests, budget); }
        ensure!(stage < 3, "invalid dSpark attention stage");
        let library = self.library;
        ensure!(
            DsparkAttentionWave::device_bytes_with_width(library, requests, self.draft_width)? <= budget,
            "dSpark attention wave exceeds budget"
        );
        let rows = requests * self.draft_width as u32;
        let capacity = DsparkAttentionWave::projection_capacity_with_width(requests, self.draft_width)?;
        let projection = |kind| {
            self.projection(
                kind,
                capacity,
                DsparkProjection::device_bytes(library, kind, capacity)?,
            )
        };
        Ok(DsparkAttentionWave {
            standalone: &self.standalone,
            qa: projection(ProjectionKind::QueryA(stage))?,
            qb: projection(ProjectionKind::QueryB(stage))?,
            kv: projection(ProjectionKind::Kv(stage))?,
            output: self.attention_output(
                stage,
                capacity,
                DsparkAttentionOutput::device_bytes(library, capacity)?,
            )?,
            ops: library.v41_attention_ops_width(self.draft_width)?,
            attention: library.v41_dspark_attention_width(self.draft_width)?,
            q_norm: self.tensor(&format!("mtp.{stage}.attn.q_norm.weight"))?,
            kv_norm: self.tensor(&format!("mtp.{stage}.attn.kv_norm.weight"))?,
            sink: self.tensor(&format!("mtp.{stage}.attn.attn_sink"))?,
            draft: DeviceAllocation::new(library, rows as usize * 1024, Tag::drafter_workspace("v41/draft-attention"))?,
            positions: DeviceAllocation::new(library, rows as usize * 8, Tag::drafter_workspace("v41/draft-attention"))?,
            descriptors: DeviceAllocation::new(library, cuteafd_core::V41_READ_DESCRIPTOR_BYTES, Tag::drafter_workspace("v41/draft-attention"))?,
            staging: HostAllocation::new(library, cuteafd_core::V41_READ_DESCRIPTOR_BYTES + rows as usize * 8, Tag::staging("v41/draft-attention"))?,
            requests,
            width: self.draft_width,
            graph: BindingGraphs::new(library, "dspark_attention_wave")?,
            ready: None,
        })
    }
}
impl<'weights, 'library> DsparkAttentionWave<'weights, 'library> {
    pub fn trellis_device_bytes_with_width(
        library: &NativeLibrary,
        trellis: &DsparkDenseTrellisWeights<'_>,
        stage: usize,
        requests: u32,
        width: usize,
    ) -> Result<usize> {
        ensure!(
            (1..=cuteafd_core::V41_MAX_DRAFT_MEMBERS as u32).contains(&requests),
            "invalid attention wave request capacity"
        );
        let rows = requests * width as u32;
        let capacity = Self::projection_capacity_with_width(requests, width)?;
        let mut bytes = Self::additional_bytes(rows)?
            + DsparkAttentionOutput::trellis_device_bytes(library, trellis, stage, capacity)?;
        for kind in [
            ProjectionKind::QueryA(stage),
            ProjectionKind::QueryB(stage),
            ProjectionKind::Kv(stage),
        ] {
            bytes = bytes
                .checked_add(DsparkProjection::trellis_device_bytes(
                    library, trellis, kind, capacity, false,
                )?)
                .context("EXL3 attention wave storage overflow")?;
        }
        Ok(bytes)
    }

    pub fn new_trellis(
        weights: &'weights DsparkWeights<'library>,
        trellis: &'weights DsparkDenseTrellisWeights<'library>,
        stage: usize,
        requests: u32,
        budget: usize,
    ) -> Result<Self> {
        ensure!(stage < 3, "invalid dSpark attention stage");
        let library = weights.library;
        ensure!(
            Self::trellis_device_bytes_with_width(library, trellis, stage, requests, weights.draft_width)? <= budget,
            "EXL3 dSpark attention wave exceeds budget"
        );
        let rows = requests * weights.draft_width as u32;
        let capacity = Self::projection_capacity_with_width(requests, weights.draft_width)?;
        let projection = |kind| -> Result<_> {
            let b = DsparkProjection::trellis_device_bytes(library, trellis, kind, capacity, false)?;
            // SAFETY: `external` is `None`; projection owns its input buffer.
            unsafe { DsparkProjection::new_trellis(weights, trellis, kind, capacity, None, b) }
        };
        let output_budget = DsparkAttentionOutput::trellis_device_bytes(library, trellis, stage, capacity)?;
        Ok(Self {
            standalone: &weights.standalone,
            qa: projection(ProjectionKind::QueryA(stage))?,
            qb: projection(ProjectionKind::QueryB(stage))?,
            kv: projection(ProjectionKind::Kv(stage))?,
            output: DsparkAttentionOutput::new_trellis(weights, trellis, stage, capacity, output_budget)?,
            ops: library.v41_attention_ops_width(weights.draft_width)?,
            attention: library.v41_dspark_attention_width(weights.draft_width)?,
            q_norm: weights.tensor(&format!("mtp.{stage}.attn.q_norm.weight"))?,
            kv_norm: weights.tensor(&format!("mtp.{stage}.attn.kv_norm.weight"))?,
            sink: weights.tensor(&format!("mtp.{stage}.attn.attn_sink"))?,
            draft: DeviceAllocation::new(library, rows as usize * 1024, Tag::drafter_workspace("v41/draft-attention"))?,
            positions: DeviceAllocation::new(library, rows as usize * 8, Tag::drafter_workspace("v41/draft-attention"))?,
            descriptors: DeviceAllocation::new(library, cuteafd_core::V41_READ_DESCRIPTOR_BYTES, Tag::drafter_workspace("v41/draft-attention"))?,
            staging: HostAllocation::new(library, cuteafd_core::V41_READ_DESCRIPTOR_BYTES + rows as usize * 8, Tag::staging("v41/draft-attention"))?,
            requests,
            width: weights.draft_width,
            graph: BindingGraphs::new(library, "dspark_attention_wave")?,
            ready: None,
        })
    }
}
impl DsparkAttentionWave<'_, '_> {
    /// Switch the live draft width (5 or 7). Storage is sized for the loaded
    /// maximum width; only kernels and row layout change. Standalone captures
    /// are width-specific and must not exist.
    pub(super) fn set_width(&mut self, width: usize, maximum: usize) -> Result<()> {
        ensure!(matches!(width, 5 | 7) && width <= maximum, "draft width must be five or seven within the loaded width");
        if width == self.width { return Ok(()); }
        ensure!(self.graph.is_none(), "cannot change the width of a captured attention wave");
        let library = self.standalone.device.library;
        self.ops = library.v41_attention_ops_width(width)?;
        self.attention = library.v41_dspark_attention_width(width)?;
        self.width = width;
        self.ready = None;
        Ok(())
    }
    pub(super) fn projection_capacity(requests: u32) -> Result<u32> {
        Self::projection_capacity_with_width(requests, 5)
    }
    pub(super) fn projection_capacity_with_width(requests: u32, width: usize) -> Result<u32> {
        ensure!(matches!(width, 5 | 7), "draft width must be five or seven");
        ensure!(
            (1..=cuteafd_core::V41_MAX_DRAFT_MEMBERS as u32).contains(&requests),
            "invalid attention request capacity"
        );
        // Storage follows compiled buckets; launches use the actual live rows.
        let rows = requests as usize * width;
        Ok(if rows <= 16 { 16 } else if rows <= 40 { 40 } else if rows <= cuteafd_core::V41_DRAFT_LEGACY_ROWS { cuteafd_core::V41_DRAFT_LEGACY_ROWS as u32 } else { cuteafd_core::V41_DRAFT_WIDE_ROWS as u32 })
    }
    pub fn additional_bytes(rows: u32) -> Result<usize> {
        ensure!((1..=4096).contains(&rows), "invalid attention wave rows");
        Ok(rows as usize * (1024 + 8) + cuteafd_core::V41_READ_DESCRIPTOR_BYTES)
    }
    pub fn device_bytes(library: &NativeLibrary, requests: u32) -> Result<usize> {
        Self::device_bytes_with_width(library, requests, 5)
    }
    pub fn device_bytes_with_width(library: &NativeLibrary, requests: u32, width: usize) -> Result<usize> {
        ensure!(
            (1..=cuteafd_core::V41_MAX_DRAFT_MEMBERS as u32).contains(&requests),
            "invalid attention wave request capacity"
        );
        let rows = requests * width as u32;
        let capacity = Self::projection_capacity_with_width(requests, width)?;
        let mut bytes =
            Self::additional_bytes(rows)? + DsparkAttentionOutput::device_bytes(library, capacity)?;
        for kind in [
            ProjectionKind::QueryA(0),
            ProjectionKind::QueryB(0),
            ProjectionKind::Kv(0),
        ] {
            bytes = bytes
                .checked_add(DsparkProjection::device_bytes(library, kind, capacity)?)
                .context("attention wave storage overflow")?;
        }
        Ok(bytes)
    }
    pub fn input(&self) -> CuteafdDeviceBuffer {
        self.qa.input()
    }
    fn synchronize(&self) -> Result<()> {
        self.standalone.drain()
    }
    pub(super) fn prepare(
        &mut self,
        window: &DsparkWindow<'_>,
        requests: &[(WindowLease, u64)],
    ) -> Result<WindowRead> {
        self.ready = None;
        ensure!(
            !requests.is_empty() && requests.len() <= self.requests as usize,
            "attention wave exceeds request capacity"
        );
        window.attention_read_with_width(requests, self.width)
    }
    pub(super) fn upload(
        &mut self,
        read: &WindowRead,
        requests: &[(WindowLease, u64)],
    ) -> Result<()> {
        self.stage_upload(read, requests);
        let staging = self.staging.bytes_mut();
        self.standalone.device.library.copy_h2d(self.descriptors.buffer, &staging[..cuteafd_core::V41_READ_DESCRIPTOR_BYTES])?;
        self.standalone.device.library.copy_h2d(self.positions.buffer, &staging[cuteafd_core::V41_READ_DESCRIPTOR_BYTES..])
    }
    /// The containing chain retains staging and cache reads through completion.
    pub(super) unsafe fn upload_on(&mut self, read: &WindowRead,
        requests: &[(WindowLease, u64)], stream: *mut c_void) -> Result<()> {
        self.stage_upload(read, requests);
        let staging = self.staging.bytes_mut();
        unsafe {
            self.standalone.device.library.copy_h2d_async(self.descriptors.buffer, &staging[..cuteafd_core::V41_READ_DESCRIPTOR_BYTES], stream)?;
            self.standalone.device.library.copy_h2d_async(self.positions.buffer, &staging[cuteafd_core::V41_READ_DESCRIPTOR_BYTES..], stream)
        }
    }
    fn stage_upload(&mut self, read: &WindowRead, requests: &[(WindowLease, u64)]) {
        let bytes =
            unsafe { std::slice::from_raw_parts(read.descriptors.as_ptr().cast::<u8>(), cuteafd_core::V41_READ_DESCRIPTOR_BYTES) };
        let staging = self.staging.bytes_mut();
        staging[..cuteafd_core::V41_READ_DESCRIPTOR_BYTES].copy_from_slice(bytes);
        staging[cuteafd_core::V41_READ_DESCRIPTOR_BYTES..].fill(0);
        for (request, &(_, end)) in requests.iter().enumerate() {
            for draft in 0..self.width {
                let offset = cuteafd_core::V41_READ_DESCRIPTOR_BYTES + (request * self.width + draft) * 8;
                // attention_read checked end+width before this upload.
                staging[offset..offset + 8].copy_from_slice(&(end + draft as u64).to_ne_bytes());
            }
        }
    }
    pub(super) fn output_storage(&self) -> CuteafdDeviceBuffer {
        self.output.output_storage()
    }
    pub(super) unsafe fn enqueue_on(
        &mut self,
        read: &WindowRead,
        requests: u32,
        stream: *mut c_void,
    ) -> Result<()> {
        unsafe { self.enqueue_geometry(&read.geometry(), requests, stream) }
    }
    pub(super) unsafe fn enqueue_geometry(
        &mut self, read: &WindowGeometry, requests: u32, stream: *mut c_void,
    ) -> Result<()> {
        let rows = requests * self.width as u32;
        unsafe {
            self.ops.frequencies(
                self.positions.buffer,
                self.output.frequencies(),
                rows,
                stream,
            )?;
            self.qa
                .enqueue(self.qa.input(), self.qa.output_storage(), rows, stream)?;
            self.ops.norm(
                self.qa.output_storage(),
                self.q_norm,
                None,
                self.qb.input(),
                rows,
                1280,
                stream,
            )?;
            self.qb
                .enqueue(self.qb.input(), self.qb.output_storage(), rows, stream)?;
            self.ops.rope(
                self.qb.output_storage(),
                self.output.frequencies(),
                self.qb.output_storage(),
                rows,
                64,
                false,
                stream,
            )?;
            self.kv
                .enqueue(self.qa.input(), self.kv.output_storage(), rows, stream)?;
            self.ops.kv(
                self.kv.output_storage(),
                self.kv_norm,
                self.output.frequencies(),
                self.draft.buffer,
                rows,
                stream,
            )?;
            self.attention.launch(
                self.qb.output_storage(),
                read.ring,
                self.draft.buffer,
                self.sink,
                self.descriptors.buffer,
                self.output.input(),
                requests,
                read.slots,
                stream,
            )?;
            self.output.enqueue(rows, stream)
        }
    }
    /// # Safety
    /// Initialize finite normalized BF16 hidden rows [requests,K,5120];
    /// complete producer writes and serialize raw input view reuse. Frequencies
    /// are generated from the generation-checked committed ends on this stream.
    pub unsafe fn execute(
        &mut self,
        window: &DsparkWindow<'_>,
        requests: &[(WindowLease, u64)],
    ) -> Result<CuteafdDeviceBuffer> {
        let read = self.prepare(window, requests)?;
        self.upload(&read, requests)?;
        let launched = unsafe { self.enqueue_on(&read, requests.len() as u32, self.standalone.get()?.raw) };
        let drained = self.synchronize();
        launched.and(drained)?;
        self.ready = Some(requests.len() as u32);
        self.output()
    }
    /// # Safety
    /// Same input contract as execute; cache owner and captured request count must match.
    pub unsafe fn replay(
        &mut self,
        window: &DsparkWindow<'_>,
        requests: &[(WindowLease, u64)],
    ) -> Result<CuteafdDeviceBuffer> {
        let read = self.prepare(window, requests)?;
        let Some(graph) = self.graph.cached_launch(&(requests.len() as u32, read.owner)) else {
            // SAFETY: replay and eager execution have the same input contract.
            return unsafe { self.execute(window, requests) };
        };
        self.upload(&read, requests)?;
        let launched = unsafe {
            crate::shared::decode_graph::launch(&self.standalone.device.library, graph, self.standalone.get()?.raw, self.graph.launch_tally())
        };
        let drained = self.synchronize();
        launched.and(drained)?;
        self.ready = Some(requests.len() as u32);
        self.output()
    }
    pub fn output(&self) -> Result<CuteafdDeviceBuffer> {
        let requests = self.ready.context("attention wave output incomplete")?;
        let mut output = self.output.output_storage();
        output.bytes = requests as usize * self.width * 10240;
        Ok(output)
    }
}
impl Drop for DsparkAttentionWave<'_, '_> {
    fn drop(&mut self) {
        fatal_drain(self.synchronize(), "dSpark attention_wave");
        // SAFETY: owning stream has drained before executable retirement.
        fatal_drain(unsafe { self.graph.clear() }, "dSpark attention_wave graphs");
    }
}

#[cfg(test)]
#[test]
fn wide_drafter_uses_its_own_flattened_cover() {
    assert_eq!(DsparkAttentionWave::projection_capacity_with_width(32, 7).unwrap(),
        cuteafd_core::V41_DRAFT_WIDE_ROWS as u32);
    assert_eq!(DsparkAttentionWave::projection_capacity_with_width(16, 5).unwrap(),
        cuteafd_core::V41_DRAFT_LEGACY_ROWS as u32);
    assert!(DsparkAttentionWave::projection_capacity_with_width(33, 7).is_err());
}

impl DsparkAttentionWave<'_, '_> {
    pub fn visit_graph_banks(&mut self, f: &mut super::chain::GraphVisitor<'_>) -> Result<()> {
        f(self.standalone.device.id, "dspark_attention_wave", false, &mut self.graph)?;
        self.qa.visit_graph_banks(f)?;
        self.qb.visit_graph_banks(f)?;
        self.kv.visit_graph_banks(f)?;
        self.output.visit_graph_banks(f)?;
        Ok(())
    }
}
