//! W4A4 (ModelOpt NVFP4) routed-expert residency.
//!
//! The b12x nvfp4 kernel consumes the checkpoint payload unchanged in the
//! kernel-native `[up(w3); gate(w1)]` row order plus `[down(w2)]`, an
//! F8_128x4-swizzled E4M3 K16 scale plane per fused projection, and four
//! per-expert FP32 launch vectors. Loading therefore avoids any weight
//! requantization: each expert plane is staged contiguously and copied or
//! zero-padded into the AOT's resident width. Scale planes are swizzled on device; the
//! scalar vectors are computed on the host from the checkpoint's per-tensor
//! `weight_scale_2` and `input_scale`.
use super::{ExpertLayer, ExpertLoadBudget, ResidentPlane, EXPERT_READ_LANES};
use crate::shared::memory::{DeviceAllocation, HostAllocation, LoadStream};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader::OfficialV41Catalog;
use crate::shared::memory::Tag;

/// Staging slot order produced by `V41Nvfp4Staging`.
const SLOT_UP_WEIGHT: usize = 0;
const SLOT_GATE_WEIGHT: usize = 1;
const SLOT_DOWN_WEIGHT: usize = 2;
const SLOT_UP_SCALE: usize = 3;
const SLOT_GATE_SCALE: usize = 4;
const SLOT_DOWN_SCALE: usize = 5;
const SLOT_SCALARS: usize = 6;
const SLOT_W1_WEIGHT_SCALE_2: usize = 6;
const SLOT_W3_WEIGHT_SCALE_2: usize = 7;
const SLOT_W2_WEIGHT_SCALE_2: usize = 8;
const SLOT_W1_INPUT_SCALE: usize = 9;
const SLOT_W3_INPUT_SCALE: usize = 10;
const SLOT_W2_INPUT_SCALE: usize = 11;
const HIDDEN: usize = 5120;

fn fc1_launch_scales(
    weights: &[f32],
    inputs: &[f32],
) -> Result<(Vec<f32>, Vec<f32>)> {
    ensure!(!inputs.is_empty() && inputs.len() == weights.len(),
        "NVFP4 FC1 scalar vector lengths differ");
    ensure!(inputs.iter().chain(weights).all(|v| v.is_finite() && *v > 0.0),
        "NVFP4 FC1 scales must be finite and positive");
    let mut reciprocals = Vec::with_capacity(inputs.len());
    let mut alphas = Vec::with_capacity(inputs.len());
    for (&weight, &input) in weights.iter().zip(inputs) {
        let reciprocal = 1.0 / input;
        let alpha = weight * input;
        ensure!(reciprocal.is_finite() && alpha.is_finite() && alpha > 0.0,
            "NVFP4 FC1 launch scale overflow or underflow");
        reciprocals.push(reciprocal);
        alphas.push(alpha);
    }
    Ok((reciprocals, alphas))
}

/// Resident NVFP4 storage for one layer on one rank, embedded in
/// [`super::ExpertWeights`] so every existing wave, execution and service
/// path serves W4A4 without a second weights type.
pub struct Nvfp4Side<'a> {
    /// Per-expert FC1 and FC2 runtime alphas bound to slots 38/39.
    pub alphas: ResidentPlane<'a>,
    pub down_alphas: ResidentPlane<'a>,
    /// Per-expert activation-scale vectors. Uploaded once per layer, then
    /// bound to the kernel's `input_global_scale` (slot 37) and `global_scale`
    /// (slot 40) pointers so no per-launch copy is needed.
    pub input_scales: ResidentPlane<'a>,
    pub down_input_scales: ResidentPlane<'a>,
}

fn align_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

/// The allocator and planner share the same calibrated packed-plane source.
pub fn plane_sizes(intermediate: usize) -> [usize; 4] {
    cuteafd_loader::placement::families::deepseek_v41::resident_planes(
        HIDDEN as u64, intermediate as u64, true).expect("validated NVFP4 geometry").map(|n| n as usize)
}

impl<'a> Nvfp4Side<'a> {
    /// Resident width comes from the AOT contract; logical checkpoint width
    /// remains unchanged. This keeps padded and unpadded experiment libraries
    /// usable by the same daemon without a runtime environment switch.
    pub fn kernel_intermediate(
        library: &NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer: ExpertLayer,
    ) -> Result<usize> {
        let (source, experts) = Self::rank_planes(layer, catalog)?;
        let info = layer.nvfp4_info(library, 16)?;
        let kernel = info.kernel_intermediate as usize;
        ensure!(info.logical_intermediate as usize == source && info.experts as usize == experts,
                "NVFP4 checkpoint and AOT geometry differ");
        ensure!(kernel == source || (source % 64 == 0 && kernel == align_up(source, 128)),
                "unsupported NVFP4 padded width: {source} -> {kernel}");
        Ok(kernel)
    }
    /// Per-rank intermediate width and routed-expert count for a layer.
    pub fn rank_planes(layer: ExpertLayer, catalog: &OfficialV41Catalog) -> Result<(usize, usize)> {
        let text = catalog.config().text();
        let intermediate = match layer {
            ExpertLayer::Backbone { .. } => text.moe_intermediate_size / 4,
            ExpertLayer::BackboneTp2 { .. } => text.moe_intermediate_size / 2,
            ExpertLayer::BackboneSparkTp { world: world @ (3 | 6), rank, .. } => {
                ensure!(rank < world && text.moe_intermediate_size % world == 0,
                    "invalid NVFP4 Spark TP{world} rank {rank}");
                text.moe_intermediate_size / world
            },
            ExpertLayer::BackboneFull { .. } => text.moe_intermediate_size,
            _ => anyhow::bail!("NVFP4 covers backbone routed experts only"),
        };
        ensure!(
            intermediate % 32 == 0,
            "NVFP4 rank intermediate must be a multiple of 32"
        );
        Ok((intermediate, text.n_routed_experts))
    }

    pub fn plan(
        library: &NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer: ExpertLayer,
    ) -> Result<ExpertLoadBudget> {
        let role = match layer {
            ExpertLayer::Backbone { .. } => 1,
            ExpertLayer::BackboneTp2 { .. } => 3,
            ExpertLayer::BackboneFull { .. } => 2,
            ExpertLayer::BackboneSparkTp { world: 3, .. } => 4,
            ExpertLayer::BackboneSparkTp { world: 6, .. } => 5,
            _ => anyhow::bail!("NVFP4 covers backbone routed experts only"),
        };
        ensure!(!library.v41_nvfp4_shared_input(role)?,
            "NVFP4 requires per-expert input calibration; rebuild the native library");
        let (_, experts) = Self::rank_planes(layer, catalog)?;
        let staging = catalog.nvfp4_expert_staging(layer.expert(0))?;
        let sizes = plane_sizes(Self::kernel_intermediate(library, catalog, layer)?);
        let resident_bytes = usize::try_from(
            cuteafd_loader::placement::families::deepseek_v41::resident_bytes(
                HIDDEN as u64, Self::kernel_intermediate(library, catalog, layer)? as u64,
                experts as u64, true)?)?;
        ensure!(sizes.iter().sum::<usize>() * experts + experts * 16 == resident_bytes,
            "NVFP4 planes disagree with shared resident demand");
        Ok(ExpertLoadBudget {
            resident_bytes,
            device_staging_bytes: staging.staging_bytes(),
            pinned_host_bytes: staging
                .staging_bytes()
                .checked_mul(EXPERT_READ_LANES)
                .context("NVFP4 pinned staging overflow")?,
            read_scratch_bytes: staging
                .minimum_read_scratch_bytes()
                .checked_mul(64 * EXPERT_READ_LANES)
                .context("NVFP4 read scratch overflow")?
                .max(cuteafd_loader::EXPERT_READ_WINDOW_BYTES * EXPERT_READ_LANES),
        })
    }

    pub fn load(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        layer: ExpertLayer,
        available_device_bytes: usize,
        arena: &crate::shared::memory::weight_arena::DeviceWeightArena<'a>,
    ) -> Result<([ResidentPlane<'a>; 4], Self)> {
        let (intermediate, experts) = Self::rank_planes(layer, catalog)?;
        let kernel_intermediate = Self::kernel_intermediate(library, catalog, layer)?;
        let budget = Self::plan(library, catalog, layer)?;
        ensure!(
            budget.peak_device_bytes()? <= available_device_bytes,
            "NVFP4 expert layer needs {} device bytes including staging, budget is {available_device_bytes}",
            budget.peak_device_bytes()?
        );
        let sizes = plane_sizes(kernel_intermediate);
        let mut owned = Vec::with_capacity(4);
        for (index, size) in sizes.into_iter().enumerate() {
            owned.push(DeviceAllocation::from_allocation(arena.view(
                &super::super::weight_layout::name(layer, index),
                size.checked_mul(experts).context("NVFP4 slab overflow")?)?));
        }
        let buffers: [DeviceAllocation<'a>; 4] =
            owned.try_into().ok().expect("four NVFP4 slabs");
        let alphas = DeviceAllocation::from_allocation(arena.view(&super::super::weight_layout::name(layer, 4), experts * 4)?);
        let down_alphas = DeviceAllocation::from_allocation(arena.view(&super::super::weight_layout::name(layer, 5), experts * 4)?);
        let input_scales_device = DeviceAllocation::from_allocation(arena.view(&super::super::weight_layout::name(layer, 6), experts * 4)?);
        let down_input_scales_device = DeviceAllocation::from_allocation(arena.view(&super::super::weight_layout::name(layer, 7), experts * 4)?);
        let device_staging = DeviceAllocation::new(library, budget.device_staging_bytes, Tag::staging("experts/nvfp4-load"))?;
        let mut hosts = (0..EXPERT_READ_LANES)
            .map(|_| HostAllocation::new(library, budget.pinned_host_bytes / EXPERT_READ_LANES, Tag::staging("experts/nvfp4-load")))
            .collect::<Result<Vec<_>>>()?;
        let mut read_scratch = (0..EXPERT_READ_LANES)
            .map(|_| vec![0; budget.read_scratch_bytes / EXPERT_READ_LANES])
            .collect::<Vec<_>>();
        let stream = LoadStream {
            library,
            raw: library.cuda_stream_create()?,
        };
        let mut down_input_scales = vec![0f32; experts];
        let mut down_alpha_values = vec![0f32; experts];
        // Retain each expert's FC1 checkpoint pair; FC2 is derived inline.
        let mut w1_weight_scale_2_raw = vec![0f32; experts];
        let mut w1_input_scale_raw = vec![0f32; experts];
        for expert in 0..EXPERT_READ_LANES.min(experts) {
            catalog.nvfp4_expert_staging(layer.expert(expert))?.prefetch()?;
        }
        for first in (0..experts).step_by(EXPERT_READ_LANES) {
            let end = (first + EXPERT_READ_LANES).min(experts);
            for future in end..(end + EXPERT_READ_LANES).min(experts) {
                catalog
                    .nvfp4_expert_staging(layer.expert(future))?
                    .prefetch()?;
            }
            let plans = (first..end)
                .map(|expert| catalog.nvfp4_expert_staging(layer.expert(expert)))
                .collect::<Result<Vec<_>>>()?;
            std::thread::scope(|scope| -> Result<()> {
                let mut readers = Vec::with_capacity(plans.len());
                for ((plan, host), scratch) in plans.iter().zip(&mut hosts).zip(&mut read_scratch) {
                    let bytes = host.bytes_mut();
                    readers.push(scope.spawn(move || plan.read_into(bytes, scratch)));
                }
                for reader in readers {
                    reader
                        .join()
                        .map_err(|_| anyhow::anyhow!("NVFP4 expert read thread panicked"))??;
                }
                Ok(())
            })?;
            for (offset, (plan, host)) in plans.iter().zip(&hosts).enumerate() {
                let expert = first + offset;
                ensure!(
                    plan.w13_contiguous() && plan.weight_scale13_contiguous(),
                    "NVFP4 staging must keep the fused FC1 planes contiguous"
                );
                let ranges = plan.tensor_ranges();
                let staged = host.bytes();
                // Per-rank intermediate from the FC1 payload plane.
                let down_cols = intermediate / 16;
                unsafe {
                    library.copy_host_buffer_h2d_async(
                        device_staging.buffer,
                        host.buffer,
                        plan.staging_bytes(),
                        stream.raw,
                    )?;
                    // Contiguous staging span starting at a slot, with an
                    // explicit byte length for adjacent-pair views.
                    let staging_span = |start: usize, bytes: usize| -> CuteafdDeviceBuffer {
                        let mut buffer = device_staging.buffer;
                        buffer.ptr = buffer.ptr.cast::<u8>().add(start).cast();
                        buffer.bytes = bytes;
                        buffer
                    };
                    let destination = |buffer: CuteafdDeviceBuffer,
                                        stride: usize|
                     -> CuteafdDeviceBuffer {
                        let mut out = buffer;
                        out.ptr = out.ptr.cast::<u8>().add(expert * stride).cast();
                        out.bytes = stride;
                        out
                    };
                    // Fused FC1 payload: [up(w3); gate(w1)] staged adjacently.
                    let fc1_bytes = ranges[SLOT_GATE_WEIGHT].end - ranges[SLOT_UP_WEIGHT].start;
                    if kernel_intermediate != intermediate {
                        let fc1_scale_bytes = ranges[SLOT_GATE_SCALE].end - ranges[SLOT_UP_SCALE].start;
                        library.cuda_nvfp4_pad_expert_async(
                            [
                                staging_span(ranges[SLOT_UP_WEIGHT].start, fc1_bytes),
                                staging_span(ranges[SLOT_UP_SCALE].start, fc1_scale_bytes),
                                staging_span(ranges[SLOT_DOWN_WEIGHT].start, ranges[SLOT_DOWN_WEIGHT].len()),
                                staging_span(ranges[SLOT_DOWN_SCALE].start, ranges[SLOT_DOWN_SCALE].len()),
                            ],
                            std::array::from_fn(|i| destination(buffers[i].buffer, sizes[i])),
                            intermediate,
                            kernel_intermediate,
                            stream.raw,
                        )?;
                    } else {
                        library.copy_d2d_async(
                            destination(buffers[0].buffer, sizes[0]),
                            staging_span(ranges[SLOT_UP_WEIGHT].start, fc1_bytes),
                            fc1_bytes,
                            stream.raw,
                        )?;
                        let down_bytes = ranges[SLOT_DOWN_WEIGHT].len();
                        library.copy_d2d_async(
                            destination(buffers[2].buffer, sizes[2]),
                            staging_span(ranges[SLOT_DOWN_WEIGHT].start, down_bytes),
                            down_bytes,
                            stream.raw,
                        )?;
                        // Fused FC1 scale plane: swizzle the concatenated pair.
                        let fc1_scale_bytes =
                            ranges[SLOT_GATE_SCALE].end - ranges[SLOT_UP_SCALE].start;
                        let fc1_scale_rows = 2 * intermediate;
                        let fc1_scale_cols = HIDDEN / 16;
                        library.cuda_nvfp4_swizzle_scale_async(
                            staging_span(ranges[SLOT_UP_SCALE].start, fc1_scale_bytes),
                            destination(buffers[1].buffer, sizes[1]),
                            fc1_scale_rows,
                            fc1_scale_cols,
                            stream.raw,
                        )?;
                        let down_scale_bytes = ranges[SLOT_DOWN_SCALE].len();
                        library.cuda_nvfp4_swizzle_scale_async(
                            staging_span(ranges[SLOT_DOWN_SCALE].start, down_scale_bytes),
                            destination(buffers[3].buffer, sizes[3]),
                            HIDDEN,
                            down_cols,
                            stream.raw,
                        )?;
                    }
                }
                let scalar = |slot: usize| -> f32 {
                    f32::from_le_bytes(
                        staged[ranges[slot].clone()]
                            .try_into()
                            .expect("four scalar bytes"),
                    )
                };
                let w1_weight_scale_2 = scalar(SLOT_W1_WEIGHT_SCALE_2);
                let w3_weight_scale_2 = scalar(SLOT_W3_WEIGHT_SCALE_2);
                let w2_weight_scale_2 = scalar(SLOT_W2_WEIGHT_SCALE_2);
                let w1_input_scale = scalar(SLOT_W1_INPUT_SCALE);
                let w3_input_scale = scalar(SLOT_W3_INPUT_SCALE);
                let w2_input_scale = scalar(SLOT_W2_INPUT_SCALE);
                // The fused FC1 plane carries one alpha, so gate and up must
                // agree. Fail loudly rather than silently scaling one half.
                ensure!(
                    w1_weight_scale_2.to_bits() == w3_weight_scale_2.to_bits()
                        && w1_input_scale.to_bits() == w3_input_scale.to_bits(),
                    "NVFP4 expert {expert} has asymmetric gate/up scales"
                );
                ensure!(
                    w1_input_scale > 0.0 && w2_input_scale > 0.0,
                    "NVFP4 expert {expert} has a non-positive activation scale"
                );
                // Defer the FC1 pair until every expert is known; FC2 keeps its
                // per-expert calibrated scale.
                w1_weight_scale_2_raw[expert] = w1_weight_scale_2;
                w1_input_scale_raw[expert] = w1_input_scale;
                down_input_scales[expert] = 1.0 / w2_input_scale;
                down_alpha_values[expert] = w2_weight_scale_2 * w2_input_scale;
                let _ = SLOT_SCALARS;
            }
            unsafe { library.cuda_stream_synchronize(stream.raw)?; }
        }
        // Quantize each route with its expert's checkpoint-calibrated scale.
        let (input_scales, alpha_values) = fc1_launch_scales(
            &w1_weight_scale_2_raw, &w1_input_scale_raw,
        )?;
        let minimum = w1_input_scale_raw.iter().copied().fold(f32::INFINITY, f32::min);
        let maximum = w1_input_scale_raw.iter().copied().fold(0f32, f32::max);
        tracing::info!(?layer, minimum, maximum, spread = maximum / minimum,
            "NVFP4 FC1 activation scales");
        // Per-expert vectors are tiny; upload once per layer on the load stream.
        {
            // Each async copy owns a distinct pinned source range until the
            // stream drains; rewriting one shared source races the copy engine.
            let vector_bytes = experts * 4;
            let mut host = HostAllocation::new(library, vector_bytes * 4, Tag::staging("experts/nvfp4-vectors"))?;
            let vectors = [
                (&alpha_values, alphas.buffer),
                (&down_alpha_values, down_alphas.buffer),
                (&input_scales, input_scales_device.buffer),
                (&down_input_scales, down_input_scales_device.buffer),
            ];
            for (vector, (values, _)) in vectors.iter().enumerate() {
                for (index, value) in values.iter().enumerate() {
                    let start = vector * vector_bytes + index * 4;
                    host.bytes_mut()[start..start + 4].copy_from_slice(&value.to_le_bytes());
                }
            }
            let uploaded = (|| -> Result<()> {
                for (vector, (_, destination)) in vectors.iter().enumerate() {
                    let mut source = host.buffer;
                    source.ptr = unsafe { source.ptr.cast::<u8>().add(vector * vector_bytes).cast() };
                    source.bytes = vector_bytes;
                    unsafe {
                        library.copy_host_buffer_h2d_async(*destination, source, vector_bytes, stream.raw)?;
                    }
                }
                Ok(())
            })();
            // Drain even on partial enqueue failure before releasing pinned sources.
            let drained = unsafe { library.cuda_stream_synchronize(stream.raw) };
            uploaded.and(drained)?;
        }
        Ok((
            buffers.map(Into::into),
            Self {
                alphas: alphas.into(),
                down_alphas: down_alphas.into(),
                input_scales: input_scales_device.into(),
                down_input_scales: down_input_scales_device.into(),
            },
        ))
    }

}

#[cfg(test)]
mod scale_tests {
    use super::*;

    #[test]
    fn expert_scales_preserve_modelopt_fc1_pair() {
        let weights = [0.25, 0.5, 2.0];
        let inputs = [0.5, 1.0, 4.0];
        let (reciprocals, alphas) = fc1_launch_scales(&weights, &inputs).unwrap();
        assert_eq!(reciprocals, vec![2.0, 1.0, 0.25]);
        assert_eq!(alphas, vec![0.125, 0.5, 8.0]);
        for expert in 0..inputs.len() {
            assert_eq!(alphas[expert] * reciprocals[expert], weights[expert]);
        }
    }

    #[test]
    fn invalid_fc1_vectors_are_rejected() {
        for inputs in [vec![], vec![0.0], vec![-1.0], vec![f32::NAN], vec![f32::INFINITY]] {
            assert!(fc1_launch_scales(&[1.0], &inputs).is_err());
        }
        assert!(fc1_launch_scales(&[f32::MAX], &[f32::MAX]).is_err());
    }
}
