//! Native V4.1 pull images, in TP rank order. Each contributing rank supplies
//! its complete resident slot, concatenated in the order of Nvfp4Planes.
//! NVFP4 uses equal, unrotated shards in both directions.
use super::{Nvfp4Planes, Nvfp4RepackPlan};
use crate::shared::{
    experts::{
        cache::{CardRepack, GpuCardRepackSpec, GpuRepackExecutor},
        layer::{ExpertFormat, ExpertLayer, ExpertWeights},
    },
    memory::device::{Allocation, Device, Stream},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{ExpertGeometry, MAX_SPARK_WORLD};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::OfficialV41Catalog;
use std::{collections::BTreeMap, ffi::c_void, ops::Range, rc::Rc};

const V41: ExpertGeometry = ExpertGeometry::DEEPSEEK_V41;

fn coordinates(target: ExpertLayer) -> Result<(usize, usize, bool)> {
    use ExpertLayer::*;
    Ok(match target {
        BackboneFull { .. } => (1, 0, true),
        BackboneTp2 { rank, .. } => (2, rank, true),
        Backbone { rank, .. } => (4, rank, false),
        BackboneSparkTp { rank, world, .. } => (world, rank, false),
        _ => anyhow::bail!("expected NVFP4 backbone shard"),
    })
}

fn width(world: usize) -> Result<usize> {
    let n = V41.intermediate as usize;
    ensure!(
        (1..=MAX_SPARK_WORLD).contains(&world) && n % world == 0,
        "invalid NVFP4 TP split"
    );
    Ok(n / world)
}

pub(in crate::shared::experts) fn resident_width(layer: ExpertLayer) -> Result<usize> {
    let (world, rank, _) = coordinates(layer)?;
    ensure!(rank < world, "invalid NVFP4 TP rank");
    width(world)
}

pub struct Nvfp4Pull {
    target: ExpertLayer,
    plan: Nvfp4RepackPlan,
    ranks: Range<usize>,
    rank_bytes: usize,
}

impl Nvfp4Pull {
    /// Spark TP to RTX TP or the inverse. Padded source or destination
    /// storage is rejected when exporting or binding the resident slot.
    pub fn new(
        catalog: &OfficialV41Catalog,
        target: ExpertLayer,
        source_world: usize,
    ) -> Result<Self> {
        let shape = catalog.routed_experts();
        ensure!(
            ExpertFormat::of(catalog) == ExpertFormat::Nvfp4
                && shape.hidden == V41.hidden as usize
                && shape.intermediate == V41.intermediate as usize
                && (shape.first_layer..shape.layers).contains(&target.layer()),
            "expected native V4.1 NVFP4 routed layer"
        );
        Self::build(target, source_world)
    }

    #[cfg(test)]
    pub(in crate::shared::experts) fn for_test(
        target: ExpertLayer,
        source_world: usize,
    ) -> Result<Self> {
        Self::build(target, source_world)
    }

    fn build(target: ExpertLayer, source_world: usize) -> Result<Self> {
        let (_, rank, card) = coordinates(target)?;
        ensure!(card || source_world <= 2, "invalid NVFP4 TP coordinates");
        let src = width(source_world)?;
        let dst = resident_width(target)?;
        let range = rank * dst..(rank + 1) * dst;
        let ranks = range.start / src..range.end.div_ceil(src);
        let plan = Nvfp4RepackPlan::new(V41.hidden as usize, &vec![src; source_world], range)?;
        let rank_bytes = plan.sources[0].iter().sum();
        Ok(Self {
            target,
            plan,
            ranks,
            rank_bytes,
        })
    }

    pub fn staging_bytes(&self) -> usize {
        self.ranks.len() * self.rank_bytes
    }

    pub fn source_images(&self) -> impl Iterator<Item = (usize, Range<usize>)> + '_ {
        self.ranks
            .clone()
            .enumerate()
            .map(|(i, rank)| (rank, i * self.rank_bytes..(i + 1) * self.rank_bytes))
    }

    /// Restore a Spark shard or populate a card after all transfers are
    /// visible. Publish the reserved slot only on success.
    pub async fn repack(
        &self,
        stream: &Stream<'_>,
        staging: &Allocation<'_>,
        weights: &mut ExpertWeights<'_>,
        slot: usize,
    ) -> Result<()> {
        let device = stream.device;
        ensure!(
            device.id == staging.device.id && std::ptr::eq(device.library, staging.device.library),
            "NVFP4 staging owner mismatch"
        );
        let launch = self.prepare(device, staging.buffer, weights, slot)?;
        let mut guard = stream.cancellation_guard("cancelled NVFP4 expert repack");
        launch(stream.raw)?;
        stream.wait().await?;
        guard.complete = true;
        Ok(())
    }

    fn prepare<'b>(
        &'b self,
        device: Device<'b>,
        staging: CuteafdDeviceBuffer,
        weights: &ExpertWeights<'_>,
        slot: usize,
    ) -> Result<impl FnOnce(*mut c_void) -> Result<()> + 'b> {
        ensure!(weights.layer == self.target, "wrong NVFP4 shard");
        let dst = weights.nvfp4_slot(device, slot)?;
        let sources = self.staged(staging)?;
        let count = self.plan.sources.len();
        self.plan.validate(&sources[..count], dst)?;
        // SAFETY: validated above. Both callers retain the resident and staging
        // owners through drain, including partial submissions.
        Ok(move |stream| unsafe {
            self.plan
                .launch(device.library, &sources[..count], dst, stream)
        })
    }

    fn staged(
        &self,
        staging: CuteafdDeviceBuffer,
    ) -> Result<[Option<Nvfp4Planes>; MAX_SPARK_WORLD]> {
        ensure!(
            !staging.ptr.is_null()
                && staging.bytes == self.staging_bytes()
                && (staging.ptr as usize).checked_add(staging.bytes).is_some(),
            "invalid NVFP4 staging extent"
        );
        let mut sources = [None; MAX_SPARK_WORLD];
        for (rank, range) in self.source_images() {
            let mut offset = range.start;
            sources[rank] = Some(self.plan.sources[rank].map(|bytes| {
                let ptr = staging.ptr.wrapping_byte_add(offset);
                offset += bytes;
                CuteafdDeviceBuffer {
                    ptr,
                    bytes,
                    ..staging
                }
            }));
        }
        Ok(sources)
    }
}

/// Destination must be reserved and unpublished through the shared fence.
pub struct Nvfp4Move {
    pub pull: Rc<Nvfp4Pull>,
    pub destination: usize,
}

pub struct Nvfp4Card<'a> {
    pub layers: BTreeMap<usize, Rc<ExpertWeights<'a>>>,
}

impl<'a> GpuRepackExecutor<'a, Nvfp4Card<'a>> {
    pub fn new_nvfp4(
        library: &'a NativeLibrary,
        specs: Vec<GpuCardRepackSpec<'a, Nvfp4Card<'a>>>,
        slot_count: usize,
    ) -> Result<Self> {
        for (rank, spec) in specs.iter().enumerate() {
            for (&layer, weights) in &spec.targets.layers {
                ensure!(
                    coordinates(weights.layer)? == (specs.len(), rank, true)
                        && weights.layer.layer() == layer,
                    "wrong NVFP4 card target"
                );
                weights.nvfp4_slot(
                    Device {
                        library,
                        id: spec.device_id,
                    },
                    0,
                )?;
            }
        }
        Self::from_cards(library, specs, slot_count)
    }
}

impl CardRepack for Nvfp4Card<'_> {
    type Plan = Nvfp4Move;

    fn pull_bytes(request: &Self::Plan, rank: usize, world: usize) -> Result<usize> {
        ensure!(
            coordinates(request.pull.target)? == (world, rank, true),
            "wrong NVFP4 card"
        );
        Ok(request.pull.staging_bytes())
    }

    fn prepare<'b>(
        &'b mut self,
        device: Device<'b>,
        staging: CuteafdDeviceBuffer,
        _slot: usize,
        request: &'b Self::Plan,
    ) -> Result<impl FnOnce(*mut c_void) -> Result<()> + 'b> {
        let pull = &request.pull;
        let weights = self
            .layers
            .get(&pull.target.layer())
            .context("missing NVFP4 layer")?;
        pull.prepare(device, staging, weights, request.destination)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_staging_and_card_coordinates() -> Result<()> {
        let target = ExpertLayer::BackboneTp2 { layer: 3, rank: 1 };
        for world in [0, 5, 7, 8, usize::MAX] {
            assert!(Nvfp4Pull::build(target, world).is_err());
        }
        for world in [3, 4, 6] {
            let pull = Nvfp4Pull::build(target, world)?;
            let stride: usize = super::super::sizes(5120, 2304 / world)?.iter().sum();
            for (i, (rank, image)) in pull.source_images().enumerate() {
                assert_eq!(rank, world / 2 + i);
                assert_eq!(image, i * stride..(i + 1) * stride);
            }
            assert_eq!(pull.staging_bytes(), world.div_ceil(2) * stride);
            let mut stage = CuteafdDeviceBuffer {
                ptr: std::ptr::without_provenance_mut(0x1000),
                bytes: pull.staging_bytes(),
                ..Default::default()
            };
            let staged = pull.staged(stage)?;
            for (rank, image) in pull.source_images() {
                let mut cursor = image.start;
                for p in staged[rank].unwrap() {
                    assert_eq!(p.ptr, stage.ptr.wrapping_byte_add(cursor));
                    cursor += p.bytes;
                }
                assert_eq!(cursor, image.end);
            }
            stage.bytes -= 1;
            assert!(pull.staged(stage).is_err());
            let request = Nvfp4Move {
                pull: Rc::new(pull),
                destination: 0,
            };
            assert!(Nvfp4Card::pull_bytes(&request, 0, 2).is_err());
            assert!(Nvfp4Card::pull_bytes(&request, 1, 2).is_ok());
        }
        Ok(())
    }
}
