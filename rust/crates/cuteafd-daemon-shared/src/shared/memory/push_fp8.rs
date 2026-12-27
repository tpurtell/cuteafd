//! Planar native expert images, preserving the mount loader's projection order.
#[cfg(any(test, feature = "test-support"))]
#[allow(dead_code)]
#[path = "push_fp8/tests.rs"]
pub mod tests;
use super::{push_initialize, weight_arena::{ArenaLayout, ExpectedCoverage}, weight_views::RegionLayout};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{DType, SparkSlice};
use cuteafd_loader_placement::{formats::fp8_experts::ExpertFormat, formats::fp8_experts::Fp8ExpertTensors, formats::fp8_experts::Fp8Projection, formats::fp8_experts::Slicing, push_load::builder::Builder, push_load::builder::CheckedPlan, push_load::builder::Destination, push_load::PushClient, push_load::PushGroup, OfficialV41Catalog};
use cuteafd_transport::worker_selection::push::{Offer, Placement};
use sha2::{Digest, Sha256};
use std::{ops::Range, path::Path};

pub struct LayerPlan {
    pub layer: usize,
    pub slicing: Slicing,
    pub slice: SparkSlice,
    pub planes: Vec<Range<usize>>,
    pub initialize: push_initialize::Layer<'static>,
}
pub struct RankPlan {
    pub layout: ArenaLayout,
    pub layers: Vec<LayerPlan>,
    pub placement: Vec<Placement>,
    pub host_scratch: usize,
}

pub fn slice(
    tensors: &Fp8ExpertTensors,
    layer: usize,
    world: usize,
    rank: usize,
    slicing: Slicing,
) -> Result<SparkSlice> {
    let tensors = tensors.for_layer_metadata(layer)?;
    let (first, width) = tensors.rank_range_with(world, rank, slicing)?;
    Ok(SparkSlice {
        unit_map: Some(tensors.unit_map(world, rank, slicing)?.fingerprint()),
        layer: u32::try_from(layer)?,
        first: u32::try_from(first)?,
        width: u32::try_from(width)?,
        stored_width: u32::try_from(tensors.rank_width(world, rank, slicing)?)?,
        tiers: vec![],
        projection_counts: vec![],
    })
}

impl RankPlan {
    /// The physical device, not the push rank, names the mount-compatible owner.
    pub fn arena_layout(&self, device: i32) -> Result<ArenaLayout> {
        let regions = self.layers.iter().flat_map(|layer| layer.planes.iter().enumerate()
            .filter(|(_, plane)| !plane.is_empty())
            .map(move |(index, plane)| (format!("{}.{index}", layer.layer), plane.len())))
            .collect::<Vec<_>>();
        let weights = crate::shared::experts::weight_layout::layout(device, "fp8", regions)?;
        for layer in &self.layers {
            for (index, plane) in layer.planes.iter().enumerate().filter(|(_, plane)| !plane.is_empty()) {
                let view = weights.view(&format!("{}.{index}", layer.layer)).context("missing push weight view")?;
                ensure!(view.offset() == plane.start && view.bytes() == plane.len(),
                    "push weight plane differs from mount arena");
            }
        }
        self.layout.clone().with_weights(weights)
    }
    pub fn new(
        catalog: &OfficialV41Catalog,
        layers: &[(usize, Slicing)],
        world: usize,
        rank: usize,
        admitted: usize,
    ) -> Result<Self> {
        Self::from_tensors(catalog.fp8().context("push requires native expert headers")?,
            layers, world, rank, admitted)
    }

    pub fn from_tensors(tensors: &Fp8ExpertTensors, layers: &[(usize, Slicing)],
        world: usize, rank: usize, admitted: usize) -> Result<Self> {
        ensure!(
            !layers.is_empty() && layers.windows(2).all(|v| v[0].0 < v[1].0),
            "push native layers must be sorted and unique"
        );
        let mut sizes = Vec::new();
        let mut plans = Vec::new();
        for &(layer, slicing) in layers {
            let tensors = tensors.for_layer_metadata(layer)?;
            tensors.validate_layer(layer)?;
            let planes = RegionLayout::fp8(&tensors, world, rank, slicing)?;
            // Do not silently widen the worker-reported checkpoint admission.
            ensure!(
                planes.padding_bytes() == 0 || tensors.dynamic_nvfp4(),
                "native push plane alignment exceeds mount admission"
            );
            let offsets = planes.addresses(256)?;
            let mut ranges = Vec::new();
            for (index, &projection) in tensors.projections().iter().enumerate() {
                let (w, _) = tensors.slice_bytes_with(projection, world, rank, slicing)?;
                for (plane, bytes) in [
                    (
                        2 * index,
                        w.checked_mul(tensors.shape().experts)
                            .context("native push weight extent overflow")?,
                    ),
                    (
                        2 * index + 1,
                        tensors.scale_region_bytes_with(projection, world, rank, slicing)?,
                    ),
                ] {
                    let start = if bytes == 0 {
                        0
                    } else {
                        usize::try_from(offsets[plane] - 256)?
                    };
                    ranges.push(start..start + bytes);
                }
            }
            sizes.push(planes.bytes());
            plans.push(LayerPlan {
                layer,
                slicing,
                slice: slice(&tensors, layer, world, rank, slicing)?,
                planes: ranges,
                initialize: push_initialize::Layer::Fp8 {
                    widen: vec![],
                    scalars: vec![],
                    scalar_convention: tensors.nvfp4_scale_convention(),
                    inputs: None,
                    expand: vec![],
                },
            });
        }
        let layout = ArenaLayout::new(sizes, admitted)?;
        let mut placement = Vec::new();
        for (region, plan) in plans.iter_mut().enumerate() {
            let base = layout.region(region)?.start;
            for range in &mut plan.planes {
                range.start += base;
                range.end += base;
            }
            let tensors = tensors.for_layer_metadata(plan.layer)?;
            plan.initialize = initialize(&tensors, plan, world, rank)?;
            let mut hash = Sha256::new();
            hash.update(serde_json::to_vec(&plan.slice)?);
            // Equivalent padded/exact recipes must agree when they produce the
            // same admitted map, source windows and destination planes.
            hash.update(format!("{:?}", plan.planes));
            // Seal all source headers, including replicated scalars, not only
            // the public rank width. No source payload is read here.
            for &projection in tensors.projections() {
                hash.update(format!(
                    "{:?}",
                    tensors.projection_slices(projection, world, rank, plan.slicing)?
                ));
                for expert in 0..tensors.shape().experts {
                    for name in source_names(&tensors, plan.layer, expert, projection) {
                        hash.update(format!("{:?}", tensors.push_source(&name)?));
                    }
                }
            }
            placement.push(Placement {
                slice: plan.slice.clone().into(),
                fingerprint: format!("{:x}", hash.finalize()),
            });
        }
        // Post-Done checks reuse one scalar vector or one bounded widening
        // chunk at a time. Include both simultaneous gate/up check vectors.
        let host_scratch = plans.iter().try_fold(0, |peak: usize, plan| -> Result<usize> {
            let scratch = match &plan.initialize {
                push_initialize::Layer::Fp8 { widen, scalars, inputs, expand, .. } =>
                    cuteafd_loader_placement::push_load::fp8_host_scratch(
                        widen.iter().map(|range| range.len()), scalars.iter().map(|range| range.len()),
                        inputs.as_ref().map(|(gate, up, _)| [gate.len(), up.len()]),
                        expand.iter().map(|(_, _, width, pitch)| (*width, *pitch)))?,
                _ => 0,
            };
            Ok(peak.max(scratch))
        })?;
        Ok(Self {
            layout,
            layers: plans,
            placement,
            host_scratch,
        })
    }

    /// What has to arrive at shard `shard` of `world`, from the checkpoint's headers. Refuses a source that SparkNest does not have.
    pub fn coverage(&self, tensors: &Fp8ExpertTensors, snapshot: &Path, world: usize, shard: usize) -> Result<ExpectedCoverage> {
        let (root, _) = cuteafd_loader_placement::push_load::namespace(snapshot)?;
        let mut builder = Builder::new(&root, vec![self.layout.logical_bytes() as u64]);
        self.append_tensors(&mut builder, tensors, 0, world, shard, 0)?;
        let checked = builder.finish()?;
        for file in &checked.plan.files {
            ensure!(cuteafd_loader_placement::push_load::is_push_shard(&root.join(file)), "{file} is not a SparkNest shard");
        }
        ExpectedCoverage::from_plan(&checked, 0)
    }

    /// Host bytes of a receiver without its ring: the list of what has to arrive, and the scratch of the initialization after it.
    pub fn receiver_bytes(&self, coverage: &ExpectedCoverage) -> Result<usize> {
        coverage.heap_bytes().checked_add(self.host_scratch).context("FP8 receiver overflow")
    }

    /// What a Spark takes beside its weights while they are pushed. The coordinator's plan and the worker both charge this.
    pub fn spark_receiver_bytes(&self, coverage: &ExpectedCoverage) -> Result<usize> {
        use cuteafd_ffi::push_ring::{DEFAULT_SLOTS, DEFAULT_SLOT_BYTES};
        DEFAULT_SLOTS.checked_mul(DEFAULT_SLOT_BYTES).and_then(|ring| ring.checked_add(self.receiver_bytes(coverage).ok()?))
            .context("FP8 Spark receiver overflow")
    }

    pub fn append(
        &self,
        builder: &mut Builder,
        catalog: &OfficialV41Catalog,
        rank: u32,
        world: usize,
    ) -> Result<()> {
        self.append_tensors(builder, catalog.fp8().context("native expert headers absent")?,
            rank, world, rank as usize, 0)
    }

    /// The destination group rank is independent of the checkpoint TP shard.
    pub fn append_tensors(&self, builder: &mut Builder, tensors: &Fp8ExpertTensors,
        rank: u32, world: usize, shard: usize, base: u64) -> Result<()> {
        let destination = |rank, plane: &Range<usize>, offset, bytes| -> Result<Destination> {
            let mut destination = destination(rank, plane, offset, bytes)?;
            destination.offset = destination.offset.checked_add(base).context("FP8 destination overflow")?;
            Ok(destination)
        };
        for layer in &self.layers {
            let tensors = tensors.for_layer_metadata(layer.layer)?;
            let experts = tensors.shape().experts;
            for (index, &projection) in tensors.projections().iter().enumerate() {
                let [weight, scale] =
                    tensors.projection_slices(projection, world, shard, layer.slicing)?;
                let (w_bytes, s_bytes) =
                    tensors.slice_bytes_with(projection, world, shard, layer.slicing)?;
                for expert in 0..experts {
                    let names = source_names(&tensors, layer.layer, expert, projection);
                    let (source, _) = tensors.push_source(&names[0])?;
                    builder.fp8_matrix(
                        &source,
                        tensors.push_matrix_slice(&names[0], weight)?,
                        destination(rank, &layer.planes[2 * index], expert * w_bytes, w_bytes)?,
                    )?;
                    if tensors.format() == ExpertFormat::Bf16 {
                        continue;
                    }
                    let (source, dtype) = tensors.push_source(&names[1])?;
                    let mut image = scale;
                    // A grid whose rows pad to a wider pitch lands packed (so its
                    // runs merge into whole slots) and spreads after Done; a BF16
                    // source lands in the first half of its packed FP32 extent.
                    let packed = packed_rows(&scale);
                    let (at, extent) = if packed {
                        image.destination_pitch = image.width;
                        image.destination_bytes = image.rows * image.width;
                        (expert * image.rows * image.width, image.rows * image.width)
                    } else { (expert * s_bytes, s_bytes) };
                    if dtype == DType::Bf16 {
                        for value in [
                            &mut image.source_offset,
                            &mut image.source_pitch,
                            &mut image.destination_pitch,
                            &mut image.width,
                            &mut image.destination_bytes,
                        ] {
                            ensure!(*value % 2 == 0, "unaligned BF16 native scale view");
                            *value /= 2;
                        }
                    }
                    builder.fp8_matrix(
                        &source,
                        tensors.push_matrix_slice(&names[1], image)?,
                        destination(rank, &layer.planes[2 * index + 1], at, extent)?,
                    )?;
                    if tensors.format() == ExpertFormat::Nvfp4 {
                        let offsets = if tensors.dynamic_nvfp4() {
                            vec![experts * s_bytes + expert * 4]
                        } else { vec![experts * s_bytes + expert * 4,
                            experts * s_bytes + experts * 4 + expert * 4] };
                        for (name, offset) in names[2..].iter().zip(offsets) {
                            let (source, dtype) = tensors.push_source(name)?;
                            ensure!(
                                dtype == DType::F32 && source.bytes == 4,
                                "NVFP4 scalar must be F32"
                            );
                            builder.contiguous(
                                &source,
                                0,
                                4,
                                destination(rank, &layer.planes[2 * index + 1], offset, 4)?,
                            )?;
                        }
                    }
                }
                if tensors.dynamic_nvfp4() {
                    let names = source_names(&tensors, layer.layer, 0, projection);
                    let (source, dtype) = tensors.push_source(&names[3])?;
                    ensure!(dtype == DType::F32 && source.bytes == 4, "dynamic NVFP4 denominator must be F32");
                    builder.contiguous(&source, 0, 4,
                        destination(rank, &layer.planes[2 * index + 1], experts * s_bytes + experts * 4, 4)?)?;
                }
            }
        }
        Ok(())
    }
    pub fn checked(
        &self,
        catalog: &OfficialV41Catalog,
        root: &Path,
        world: usize,
        rank: usize,
    ) -> Result<CheckedPlan> {
        let mut arenas = vec![0; world];
        arenas[rank] = self.layout.bytes() as u64;
        let mut builder = Builder::new(root, arenas);
        self.append(&mut builder, catalog, u32::try_from(rank)?, world)?;
        Ok(builder.finish()?)
    }
}

fn destination(
    rank: u32,
    plane: &Range<usize>,
    offset: usize,
    bytes: usize,
) -> Result<Destination> {
    ensure!(
        offset
            .checked_add(bytes)
            .is_some_and(|end| end <= plane.len()),
        "native push exceeds plane"
    );
    Ok(Destination {
        rank,
        offset: (plane.start + offset) as u64,
        bytes: bytes as u64,
    })
}
fn source_names(
    tensors: &Fp8ExpertTensors,
    layer: usize,
    expert: usize,
    projection: Fp8Projection,
) -> Vec<String> {
    tensors.projection_source_names(layer, expert, projection)
}
/// A scale grid whose execution rows pad to a wider pitch (MXFP4 down
/// projections pad K/32 scale bytes to 4): pushed packed, spread after Done.
fn packed_rows(image: &cuteafd_loader_placement::formats::fp8_experts::Fp8MatrixSlice) -> bool {
    image.width > 0 && image.width < image.destination_pitch
}

fn initialize(
    tensors: &Fp8ExpertTensors,
    layer: &LayerPlan,
    world: usize,
    rank: usize,
) -> Result<push_initialize::Layer<'static>> {
    let mut widen = Vec::new();
    let mut scalars = Vec::new();
    let mut inputs = Vec::new();
    let mut expand = Vec::new();
    let experts = tensors.shape().experts;
    for (index, &projection) in tensors.projections().iter().enumerate() {
        if tensors.format() == ExpertFormat::Bf16 {
            continue;
        }
        let (_, grid) = tensors.slice_bytes_with(projection, world, rank, layer.slicing)?;
        let plane = &layer.planes[2 * index + 1];
        let [_, image] = tensors.projection_slices(projection, world, rank, layer.slicing)?;
        let packed = packed_rows(&image);
        if packed {
            ensure!(image.rows * image.destination_pitch == grid, "padded scale grid differs from its slice bytes");
            expand.push((plane.start..plane.start + experts * grid, experts * image.rows, image.width,
                image.destination_pitch));
        }
        if tensors.format() == ExpertFormat::Fp8Block128 {
            for expert in 0..experts {
                let name = tensors.name(layer.layer, expert, projection);
                if tensors.push_source(&format!("{name}_scale_inv"))?.1 == DType::Bf16 {
                    // A packed grid widens as one packed FP32 extent before it spreads.
                    widen.push(if packed { plane.start + expert * image.rows * image.width
                        ..plane.start + (expert + 1) * image.rows * image.width }
                        else { plane.start + expert * grid..plane.start + (expert + 1) * grid });
                }
            }
        }
        if tensors.format() == ExpertFormat::Nvfp4 {
            let start = plane.start + experts * grid;
            scalars.push(start..plane.end);
            if !tensors.dynamic_nvfp4() { inputs.push(start + experts * 4..plane.end); }
        }
    }
    let inputs = if tensors.is_gated() && !inputs.is_empty() {
        ensure!(inputs.len() >= 2, "gated NVFP4 initialize lacks gate/up input scales");
        Some((inputs[0].clone(), inputs[1].clone(), layer.layer))
    } else {
        None
    };
    Ok(push_initialize::Layer::Fp8 {
        widen,
        scalars,
        scalar_convention: tensors.nvfp4_scale_convention(),
        inputs,
        expand,
    })
}

/// What a whole group receives: every offer against its admission, then every source of every rank.
pub fn checked_plan(
    root: &Path,
    catalog: &OfficialV41Catalog,
    assignments: &[cuteafd_loader_placement::placement::SparkAssignment],
    offers: &[Offer],
    coordinator: Option<&super::push_exl3::CoordinatorRanks>,
) -> Result<CheckedPlan> {
    let sparks = assignments.len();
    ensure!(
        offers.len() == sparks + coordinator.map_or(0, |c| c.ranks),
        "native push world differs from admission"
    );
    let tensors = catalog.fp8().context("native expert headers absent")?;
    let mut plans = Vec::new();
    for (rank, (offer, assignment)) in offers[..sparks].iter().zip(assignments).enumerate() {
        let layers = assignment
            .slices
            .iter()
            .map(|expected| {
                let expected = expected.legacy().context("FP8 push requires an FP8 slice")?;
                let layer = expected.layer as usize;
                let tensors = tensors.for_layer_metadata(layer)?;
                let slicing = [Slicing::Padded, tensors.exact_slicing(sparks)]
                    .into_iter()
                    .find(|&slicing| {
                        slice(&tensors, layer, sparks, rank, slicing)
                            .is_ok_and(|slice| &slice == expected)
                    })
                    .context("native push worker slice differs from admission")?;
                Ok((layer, slicing))
            })
            .collect::<Result<Vec<_>>>()?;
        let plan = RankPlan::new(
            catalog,
            &layers,
            sparks,
            rank,
            usize::try_from(assignment.resident_bytes)?,
        )?;
        super::push_exl3::validate_offer(
            offer,
            rank,
            assignment,
            &plan.placement,
            plan.layout.bytes() as u64,
        )?;
        plans.push(plan);
    }
    let mut builder = Builder::new(
        root,
        offers.iter().map(|offer| offer.arena_bytes).collect(),
    );
    for (rank, plan) in plans.iter().enumerate() {
        plan.append(&mut builder, catalog, u32::try_from(rank)?, sparks)?;
    }
    if let Some(coordinator) = coordinator { (coordinator.append)(&mut builder, Some(catalog), &offers[sparks..])?; }
    Ok(builder.finish()?)
}

pub fn prepare(
    snapshot: &Path,
    catalog: &OfficialV41Catalog,
    assignments: &[cuteafd_loader_placement::placement::SparkAssignment],
    offers: &[Offer],
    coordinator: Option<&super::push_exl3::CoordinatorRanks>,
) -> Result<PushGroup> {
    let (root, _) = cuteafd_loader_placement::push_load::namespace(snapshot)?;
    let checked = checked_plan(&root, catalog, assignments, offers, coordinator)?;
    ensure!(
        checked
            .plan
            .files
            .iter()
            .all(|file| cuteafd_loader_placement::push_load::is_push_shard(&root.join(file))),
        "native push source is not a SparkNest shard"
    );
    let ranks = offers
        .iter()
        .map(|offer| {
            Ok(cuteafd_loader_placement::push_load::proto::RankSpec {
                rank: u32::try_from(offer.rank)?,
                host: offer.host.clone(),
                arena_bytes: offer.arena_bytes,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let group = PushClient::default().create(ranks, &checked.plan)?;
    Ok(group)
}
