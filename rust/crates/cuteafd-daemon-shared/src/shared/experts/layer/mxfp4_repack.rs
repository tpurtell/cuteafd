//! Repack one staged, coded MXFP4 expert into an unpublished resident slot.
//! Wire images are contiguous W13/S13/W2/S2 in physical TP rank order within
//! one EP group. Native launch descriptors instead follow logical K order.
use super::{ExpertFormat, ExpertLayer, ExpertWeights};
use crate::shared::memory::{
    device::{Allocation, Stream},
    HostAllocation,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::MAX_SPARK_WORLD;
use cuteafd_ffi::{CuteafdDeviceBuffer, V41Mxfp4Shard};
use cuteafd_loader_io::formats::scale_codes::expert_planes;
use cuteafd_loader_placement::{
    families::deepseek_v41::v41_expert_staging::V41BackboneTpGeometry, OfficialV41Catalog,
};
use std::ops::Range;

mod executor;
pub use executor::{Mxfp4Card, Mxfp4Move};
pub mod pool;

#[derive(Clone, Copy)]
struct Shard {
    rank: usize,
    first: usize,
    width: usize,
    bytes: [usize; 4],
    offset: usize,
}

impl Shard {
    fn new(
        hidden: usize,
        intermediate: usize,
        layer: usize,
        world: usize,
        rank: usize,
    ) -> Result<Self> {
        let geometry = V41BackboneTpGeometry::new(intermediate, hidden, layer, world, rank)?;
        let width = geometry.intermediate_size();
        let bytes = expert_planes(hidden, width, width)
            .context("MXFP4 repack requires unpadded coded planes")?;
        Ok(Self {
            rank,
            first: geometry.first_intermediate(),
            width,
            bytes,
            offset: 0,
        })
    }

    fn descriptor(self, planes: [*mut u8; 4]) -> V41Mxfp4Shard {
        V41Mxfp4Shard {
            first: self.first as u32,
            width: self.width as u32,
            planes,
            bytes: self.bytes.map(|n| n as u64),
        }
    }
}

pub struct Mxfp4RepackPlan {
    target: ExpertLayer,
    hidden: u32,
    dest: Shard,
    sources: Vec<Shard>,
    staging_bytes: usize,
}

fn checked_span(
    buffer: CuteafdDeviceBuffer,
    device: i32,
    len: usize,
    align: usize,
) -> Result<Range<usize>> {
    let start = buffer.ptr as usize;
    ensure!(
        device >= 0
            && buffer.device_id == device
            && start != 0
            && start % align == 0
            && buffer.bytes >= len,
        "invalid MXFP4 repack buffer"
    );
    Ok(start..start.checked_add(len).context("MXFP4 address overflow")?)
}

fn disjoint(a: &Range<usize>, b: &Range<usize>) -> bool {
    a.end <= b.start || b.end <= a.start
}

// The legacy Native fallback includes standalone FITQ2 and FP8 catalogs.
// A V4.1 config alone also does not establish coded MXFP4 storage.
fn coded_native(format: ExpertFormat, scale_codes: bool, fitq2: bool, fp8: bool) -> bool {
    format == ExpertFormat::Native && scale_codes && !fitq2 && !fp8
}

fn require_coded_native(catalog: &OfficialV41Catalog) -> Result<()> {
    ensure!(
        coded_native(
            ExpertFormat::of(catalog),
            catalog.mxfp4_scale_codes(),
            catalog.fitq2().is_some(),
            catalog.fp8().is_some(),
        ),
        "MXFP4 paging requires a native coded checkpoint"
    );
    Ok(())
}

impl Mxfp4RepackPlan {
    /// A card pulls from the Spark TP world. A Spark restores from the card TP world.
    pub fn new(
        catalog: &OfficialV41Catalog,
        target: ExpertLayer,
        source_world: usize,
    ) -> Result<Self> {
        require_coded_native(catalog)?;
        let shape = catalog.routed_experts();
        ensure!(
            (shape.first_layer..shape.layers).contains(&target.layer()),
            "not a routed backbone layer"
        );
        Self::build(shape.hidden, shape.intermediate, target, source_world)
    }

    fn build(
        hidden: usize,
        intermediate: usize,
        target: ExpertLayer,
        source_world: usize,
    ) -> Result<Self> {
        use ExpertLayer::*;
        let (world, rank, limit) = match target {
            BackboneFull { .. } => (1, 0, MAX_SPARK_WORLD),
            BackboneTp2 { rank, .. } => (2, rank, MAX_SPARK_WORLD),
            Backbone { rank, .. } => (4, rank, 2),
            BackboneSparkTp { world, rank, .. } => (world, rank, 2),
            _ => anyhow::bail!("not a native MXFP4 backbone target"),
        };
        ensure!(
            (1..=limit).contains(&source_world),
            "invalid MXFP4 source world"
        );
        u32::try_from(intermediate).context("MXFP4 K exceeds native coordinates")?;
        let layer = target.layer();
        let dest = Shard::new(hidden, intermediate, layer, world, rank)?;
        let mut sources = Vec::with_capacity(source_world);
        let mut staging_bytes = 0usize;
        for rank in 0..source_world {
            let mut src = Shard::new(hidden, intermediate, layer, source_world, rank)?;
            if src.first >= dest.first + dest.width || dest.first >= src.first + src.width {
                continue;
            }
            src.offset = staging_bytes;
            staging_bytes = src
                .bytes
                .into_iter()
                .try_fold(staging_bytes, usize::checked_add)
                .context("MXFP4 staging overflow")?;
            sources.push(src);
        }
        sources.sort_unstable_by_key(|s| s.first);
        Ok(Self {
            target,
            hidden: u32::try_from(hidden)?,
            dest,
            sources,
            staging_bytes,
        })
    }

    /// One additional four-byte device status word and a pinned readback
    /// word are required per simultaneous move, outside the staging image.
    pub fn staging_bytes(&self) -> usize {
        self.staging_bytes
    }

    /// Pairs of (TP rank, staging byte range) in logical K order. Read the complete
    /// coded source image for each rank into its assigned range.
    pub fn source_images(&self) -> impl Iterator<Item = (usize, Range<usize>)> + '_ {
        self.sources
            .iter()
            .map(|s| (s.rank, s.offset..s.offset + s.bytes.iter().sum::<usize>()))
    }

    fn descriptors(
        &self,
        device: i32,
        staging: CuteafdDeviceBuffer,
        planes: [(CuteafdDeviceBuffer, usize); 4],
        slot: usize,
        error: CuteafdDeviceBuffer,
    ) -> Result<([V41Mxfp4Shard; MAX_SPARK_WORLD], V41Mxfp4Shard)> {
        let status = checked_span(error, device, 4, 4)?;
        let image = checked_span(staging, device, self.staging_bytes, 16)?;
        ensure!(disjoint(&status, &image), "MXFP4 status overlaps staging");
        let mut dest = self.dest.descriptor([std::ptr::null_mut(); 4]);
        for (i, (plane, stride)) in planes.into_iter().enumerate() {
            ensure!(
                stride == self.dest.bytes[i]
                    && plane.bytes % stride == 0
                    && slot < plane.bytes / stride,
                "MXFP4 slot or coded plane stride mismatch"
            );
            let span = checked_span(plane, device, plane.bytes, 16)?;
            ensure!(
                disjoint(&status, &span) && disjoint(&image, &span),
                "MXFP4 workspace aliases weights"
            );
            dest.planes[i] = plane.ptr.wrapping_byte_add(slot * stride).cast();
        }
        let mut sources = [V41Mxfp4Shard::default(); MAX_SPARK_WORLD];
        for (src, desc) in self.sources.iter().zip(&mut sources) {
            let mut next = src.offset;
            *desc = src.descriptor(src.bytes.map(|len| {
                let ptr = staging.ptr.wrapping_byte_add(next).cast();
                next += len;
                ptr
            }));
        }
        Ok((sources, dest))
    }

    /// The caller reserves a free physical slot and completes all source
    /// transfers before this call. Publish only on success. A failed or
    /// cancelled move can leave partial output, but no pending DMA.
    pub async fn repack(
        &self,
        stream: &Stream<'_>,
        staging: &Allocation<'_>,
        weights: &mut ExpertWeights<'_>,
        slot: usize,
        error: &mut Allocation<'_>,
        host: &mut HostAllocation<'_>,
    ) -> Result<()> {
        let device = stream.device;
        ensure!(
            device.id == staging.device.id && std::ptr::eq(device.library, staging.device.library),
            "MXFP4 staging owner mismatch"
        );
        let launch = self.prepare(device, staging.buffer, weights, slot, error, host)?;
        let mut guard = stream.cancellation_guard("cancelled MXFP4 expert repack");
        device.run(|| launch(stream.raw))?;
        stream.wait().await?;
        guard.complete = true;
        Self::complete(host)
    }

    fn prepare<'b, 'host>(
        &'b self,
        device: crate::shared::memory::device::Device<'b>,
        staging: CuteafdDeviceBuffer,
        weights: &ExpertWeights<'_>,
        slot: usize,
        error: &'b Allocation<'_>,
        host: &'b mut HostAllocation<'host>,
    ) -> Result<impl FnOnce(*mut std::ffi::c_void) -> Result<()> + 'b + use<'b, 'host>> {
        let library = device.library;
        ensure!(
            weights.layer == self.target
                && weights.format() == ExpertFormat::Native
                && library.expert_hidden()? == self.hidden,
            "MXFP4 target mismatch"
        );
        ensure!(
            std::ptr::eq(library, host.library)
                && !host.buffer.ptr.is_null()
                && host.buffer.bytes >= 4
                && device.id == error.device.id
                && std::ptr::eq(library, error.device.library)
                && weights
                    .buffers
                    .iter()
                    .all(|p| std::ptr::eq(library, p.library)),
            "MXFP4 allocation owner mismatch"
        );
        let (slots, planes) = weights
            .export_planes()
            .context("expected flat MXFP4 resident planes")?;
        ensure!(slot < slots, "invalid MXFP4 destination slot");
        let (sources, dest) = self.descriptors(device.id, staging, planes, slot, error.buffer)?;
        host.bytes_mut()[..4].fill(0xff);
        Ok(move |stream| {
            // SAFETY: checked current-device ranges, borrowed staging/weights
            // and exclusive pinned/device status retained until wait or drain.
            // The two transfers of the pinned word are ordered on one stream.
            unsafe {
                library.copy_h2d_async(error.buffer, &host.bytes()[..4], stream)?;
                library.v41_repack_mxfp4_async(
                    &sources[..self.sources.len()],
                    &dest,
                    error.buffer.ptr.cast(),
                    stream,
                )?;
                library.copy_d2h_host_buffer_async(host.buffer, error.buffer, 4, stream)
            }
        })
    }

    fn complete(host: &HostAllocation<'_>) -> Result<()> {
        let row = u32::from_ne_bytes(host.bytes()[..4].try_into()?);
        ensure!(
            row == u32::MAX,
            "unrepresentable MXFP4 scale at FC2 row {row}"
        );
        Ok(())
    }
}

#[cfg(test)]
#[path = "mxfp4_repack_tests.rs"]
mod tests;
