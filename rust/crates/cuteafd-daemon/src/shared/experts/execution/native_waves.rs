//! Manifest-sized row-addressed native expert programs on one owner stream.
use super::*;
use cuteafd_ffi::programs::{BoundProgram, Scalar};
use cuteafd_transport::ExpertV2Dtype;
use std::collections::BTreeMap;

const POINTERS: [&str; 15] = ["input_rows", "w13", "s13", "w2", "s2", "ids", "routing",
    "meta", "pair_row", "pair_pos", "act", "grouped_routing", "grouped_route", "partial", "output_rows"];

/// The core-only sibling of a width's segments program: the same ordered
/// pipeline over the same scratch planes, leaving FP32 route planes in the
/// arena's `partial` plane (wave-row order) instead of scattering BF16 rows.
/// Release builds export it beside the compressed reply producers.
pub(crate) fn core_name(family: &str, width: usize) -> String {
    format!("native_experts_{family}_w{width}_segments_core")
}

struct WidthPrograms<'a> {
    segments: BoundProgram<'a>,
    core: Option<BoundProgram<'a>>,
    layout: Vec<(String, u64, u64)>,
}

pub(super) struct NativeSegments<'a> {
    programs: BTreeMap<usize, WidthPrograms<'a>>,
    arena: DeviceAllocation<'a>,
}

impl<'a> NativeSegments<'a> {
    /// `compressed`: the owner's prefill replies are FP8/NVFP4, so every
    /// width's core program is required (release builds ship it with the
    /// producers); otherwise a present core program is bound unused.
    pub(super) fn load(library: &'a NativeLibrary, path: &std::path::Path, widths: impl Iterator<Item = usize>,
        compressed: bool) -> Result<Self> {
        let programs = library.programs()?.with_manifest(path)?;
        let geometry = cuteafd_core::expert_geometry();
        let family = geometry.family().context("unknown native expert geometry")?;
        let mut loaded = BTreeMap::new();
        let mut bytes = 0;
        for width in widths {
            if loaded.contains_key(&width) { continue; }
            let name = format!("native_experts_{family}_w{width}_segments");
            let spec = programs.spec(&name)?;
            let (layout, size) = cuteafd_loader::serving_capacity::spark_waves::native_segment_layout(spec, geometry, width)?;
            let core_name = core_name(family, width);
            let core = if programs.contains(&core_name) {
                // One arena serves both: the core's planes must be the segments program's.
                let (core_layout, core_size) = cuteafd_loader::serving_capacity::spark_waves::native_segment_layout(
                    programs.spec(&core_name)?, geometry, width)?;
                ensure!(core_layout == layout && core_size == size, "{core_name} scratch differs from {name}");
                Some(programs.bound(&core_name, &POINTERS[..POINTERS.len() - 1])?)
            } else {
                ensure!(!compressed, "missing {core_name} for compressed Spark prefill replies; release builds include it");
                None
            };
            bytes = bytes.max(size);
            loaded.insert(width, WidthPrograms { segments: programs.bound(&name, &POINTERS)?, core, layout });
        }
        Ok(Self { programs: loaded, arena: DeviceAllocation::new(library, bytes.try_into()?,
            crate::shared::memory::Tag::workspace("experts/workspace/native_segments"))? })
    }

    /// Whether a merged wave at `width` can end in per-member compressed replies.
    pub(super) fn has_core(&self, width: usize) -> bool {
        self.programs.get(&width).is_some_and(|programs| programs.core.is_some())
    }

    fn pointers(&self, layout: &[(String, u64, u64)], weights: [*mut c_void; 4], wave: &waves::Wave<'_>) -> Vec<*mut c_void> {
        let mut pointers = vec![wave.input.ptr];
        pointers.extend(weights);
        pointers.extend([wave.ids.ptr, wave.weights.ptr]);
        pointers.extend(layout.iter().map(|(_, offset, _)| self.arena.buffer.ptr.cast::<u8>().wrapping_add(*offset as usize).cast()));
        pointers
    }

    pub(super) fn launch(&self, width: usize, weights: [*mut c_void; 4], wave: &waves::Wave<'_>, stream: *mut c_void) -> Result<()> {
        let programs = self.programs.get(&width).context("native segment width not admitted")?;
        let mut pointers = self.pointers(&programs.layout, weights, wave);
        pointers.push(wave.output.ptr);
        // SAFETY: the owner retains its manifest-sized arena, weights and every wave view through all member fences.
        unsafe { programs.segments.launch(&pointers, &[Scalar::I32(wave.rows.try_into()?)], stream) }
    }

    /// Run the wave's ordered pipeline only and return its FP32 route planes
    /// (`wave.rows * topk` rows of `hidden`, original route order) for the
    /// members' own reply epilogues, which must follow on `stream`.
    pub(super) fn launch_core(&self, width: usize, weights: [*mut c_void; 4], wave: &waves::Wave<'_>,
        stream: *mut c_void) -> Result<CuteafdDeviceBuffer> {
        let programs = self.programs.get(&width).context("native segment width not admitted")?;
        let core = programs.core.as_ref().context("native merged wave without its core program")?;
        let pointers = self.pointers(&programs.layout, weights, wave);
        let (_, offset, bytes) = programs.layout.iter().find(|(name, _, _)| name == "partial")
            .context("native segment layout has no partial plane")?;
        let geometry = cuteafd_core::expert_geometry();
        let used = wave.rows.checked_mul(geometry.topk as usize).and_then(|n| n.checked_mul(geometry.hidden as usize * 4))
            .context("native route plane extent overflow")?;
        ensure!(used as u64 <= *bytes, "native merged wave exceeds its route plane");
        // SAFETY: as `launch`; the partial plane stays untouched until the next wave on this stream.
        unsafe { core.launch(&pointers, &[Scalar::I32(wave.rows.try_into()?)], stream)?; }
        Ok(CuteafdDeviceBuffer { ptr: self.arena.buffer.ptr.cast::<u8>().wrapping_add(*offset as usize).cast(),
            bytes: used, ..self.arena.buffer })
    }
}

pub(super) struct NativeWaveLaunch<'s, 'a> {
    pub kernel: &'s V41ExpertKernel<'a>,
    pub slots: &'s [*mut c_void; 44],
    pub scratch: &'s DeviceAllocation<'a>,
    pub decode: &'s Option<DecodeExecution<'a>>,
    pub small: &'s Option<DecodeExecution<'a>>,
    pub reduction: &'s Option<super::super::ExpertReductionPlan>,
    pub reducer: &'s V41CompactReducer<'a>,
    pub reply: &'s Option<super::super::reply::NativeReply<'a>>,
    pub segments: &'s Option<NativeSegments<'a>>,
    pub timing: &'s Option<timing::WorkerTiming<'a>>,
    pub timing_units: &'s mut std::collections::VecDeque<bool>,
    pub stream: *mut c_void,
    pub width: usize,
    pub weights: [*mut c_void; 4],
}

impl NativeWaveLaunch<'_, '_> {
    pub(super) fn launch(&mut self, wave: &waves::Wave<'_>) -> Result<()> {
        // SAFETY: the owner retains all staged views, weights, scratch and reply frames through the member fences.
        unsafe {
            if let Some(timing) = self.timing { timing.record(0, self.stream)?; }
            if wave.output_dtype != ExpertV2Dtype::Bf16 {
                self.launch_compressed(wave)?;
            } else if wave.segmented {
                self.segments.as_ref().context("native merged program not admitted")?
                    .launch(self.width, self.weights, wave, self.stream)?;
            } else {
                let (kernel, slots, _) = ExpertExecution::select_state(wave.rows.try_into()?, self.kernel,
                    self.slots, self.scratch, self.decode, self.small, self.reduction)?;
                let mut pointers = *slots;
                pointers[0] = wave.input.ptr;
                pointers[1] = wave.ids.ptr;
                pointers[2] = wave.weights.ptr;
                kernel.launch(&V41ExpertLaunchArgs::new(kernel.info(), pointers, wave.rows as u32, self.stream)?)?;
                match kernel.output_kind() {
                    cuteafd_ffi::V41ExpertOutputKind::Fp32Tokens =>
                        self.reducer.compact_tokens(slots[41].cast(), wave.output.ptr.cast(), wave.rows as u32, self.stream)?,
                    cuteafd_ffi::V41ExpertOutputKind::Bf16Routes =>
                        self.reducer.compact_bf16_routes(slots[41].cast(), wave.output.ptr.cast(), wave.rows as u32, self.stream)?,
                    cuteafd_ffi::V41ExpertOutputKind::Fp32Routes =>
                        self.reducer.compact(slots[41].cast(), wave.output.ptr.cast(), wave.rows as u32, self.stream)?,
                }
            }
            if let Some(timing) = self.timing { timing.record(1, self.stream)?; }
        }
        self.timing_units.extend((0..wave.members.len()).map(|index| index == 0));
        Ok(())
    }

    /// FP8/NVFP4 combined replies: the wave's route planes (the core program,
    /// or a lone member's ordinary kernel), then the singleton unit's fused
    /// producer over each member's own rows into its own reply.
    ///
    /// # Safety
    /// As [`Self::launch`].
    unsafe fn launch_compressed(&mut self, wave: &waves::Wave<'_>) -> Result<()> {
        let reply = self.reply.as_ref().filter(|reply| reply.produces(wave.output_dtype))
            .context("compressed native wave without its reply producer")?;
        let (kind, source) = if wave.segmented {
            let source = self.segments.as_ref().context("native merged program not admitted")?
                .launch_core(self.width, self.weights, wave, self.stream)?;
            (cuteafd_ffi::V41ExpertOutputKind::Fp32Routes, source)
        } else {
            let (kernel, slots, scratch) = ExpertExecution::select_state(wave.rows.try_into()?, self.kernel,
                self.slots, self.scratch, self.decode, self.small, self.reduction)?;
            let mut pointers = *slots;
            pointers[0] = wave.input.ptr;
            pointers[1] = wave.ids.ptr;
            pointers[2] = wave.weights.ptr;
            // SAFETY: forwarded caller contract.
            unsafe { kernel.launch(&V41ExpertLaunchArgs::new(kernel.info(), pointers, wave.rows as u32, self.stream)?)?; }
            let kind = kernel.output_kind();
            (kind, route_plane(kind, slots[41], wave.rows, scratch.buffer.device_id)?)
        };
        let row_bytes = source_row_bytes(kind, cuteafd_core::expert_geometry())?;
        for (member, first, rows) in wave.member_rows() {
            let rows_source = member_plane(source, first, rows, row_bytes)?;
            // SAFETY: forwarded caller contract; the plane precedes this launch on the owner stream.
            unsafe { reply.launch(member.output_dtype, kind, rows_source, member.output, rows, self.stream)?; }
        }
        Ok(())
    }
}

/// Bytes of one token's native output (`topk` routes for route planes).
fn source_row_bytes(kind: cuteafd_ffi::V41ExpertOutputKind, geometry: cuteafd_core::ExpertGeometry) -> Result<usize> {
    let (routes, element) = match kind {
        cuteafd_ffi::V41ExpertOutputKind::Fp32Tokens => (1, 4),
        cuteafd_ffi::V41ExpertOutputKind::Fp32Routes => (geometry.topk as usize, 4),
        cuteafd_ffi::V41ExpertOutputKind::Bf16Routes => (geometry.topk as usize, 2),
    };
    (geometry.hidden as usize).checked_mul(routes).and_then(|n| n.checked_mul(element))
        .context("native output row extent overflow")
}

/// A member's rows `first..first + rows` of a wave's token-major output plane.
fn member_plane(plane: CuteafdDeviceBuffer, first: usize, rows: usize, row_bytes: usize) -> Result<CuteafdDeviceBuffer> {
    let (Some(offset), Some(bytes)) = (first.checked_mul(row_bytes), rows.checked_mul(row_bytes))
        else { anyhow::bail!("native member plane extent overflow") };
    ensure!(rows > 0 && offset.checked_add(bytes).is_some_and(|end| end <= plane.bytes),
        "native member rows {first}+{rows} exceed the wave's route plane");
    Ok(CuteafdDeviceBuffer { ptr: plane.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..plane })
}

/// The native kernel's output plane for `rows` tokens (scratch slot 41).
pub(super) fn route_plane(kind: cuteafd_ffi::V41ExpertOutputKind, ptr: *mut c_void, rows: usize, device_id: i32)
    -> Result<CuteafdDeviceBuffer> {
    let bytes = rows.checked_mul(source_row_bytes(kind, cuteafd_core::expert_geometry())?)
        .context("native output plane overflow")?;
    Ok(CuteafdDeviceBuffer { ptr, bytes, device_id, flags: 0 })
}


pub(super) fn same_recipe(left: Option<(u32, cuteafd_ffi::V41ExpertReduction)>,
    right: Option<(u32, cuteafd_ffi::V41ExpertReduction)>) -> bool {
    left.is_some() && left == right
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn members_reduce_their_own_rows_of_the_core_route_plane() {
        // DeepSeek V4.1 Spark geometry: topk 6 FP32 routes of 5120.
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        let row = source_row_bytes(cuteafd_ffi::V41ExpertOutputKind::Fp32Routes, geometry).unwrap();
        assert_eq!(row, 6 * 5120 * 4);
        assert_eq!(source_row_bytes(cuteafd_ffi::V41ExpertOutputKind::Bf16Routes, geometry).unwrap(), 6 * 5120 * 2);
        assert_eq!(source_row_bytes(cuteafd_ffi::V41ExpertOutputKind::Fp32Tokens, geometry).unwrap(), 5120 * 4);
        let plane = CuteafdDeviceBuffer { ptr: 0x4000_0000 as *mut c_void, bytes: 6916 * row, device_id: 0, flags: 0 };
        let member = member_plane(plane, 2487, 4096, row).unwrap();
        assert_eq!((member.ptr as usize - plane.ptr as usize, member.bytes), (2487 * row, 4096 * row));
        assert_eq!(member.ptr as usize % 16, 0);
        assert!(member_plane(plane, 6583, 333, row).is_ok());
        assert!(member_plane(plane, 6583, 334, row).is_err());
        assert!(member_plane(plane, 0, 0, row).is_err());
        assert_eq!(core_name("v41", 512), "native_experts_v41_w512_segments_core");
    }
    #[test]
    fn merged_members_require_equal_capacity_and_full_recipe() {
        let recipe = cuteafd_ffi::V41ExpertReduction { implementation: 2, plane_fold: 3,
            slice_width: 128, plane_count: 1, ..Default::default() };
        assert!(same_recipe(Some((4096, recipe)), Some((4096, recipe))));
        assert!(!same_recipe(Some((4096, recipe)), Some((1024, recipe))));
        for other in [cuteafd_ffi::V41ExpertReduction { slice_width: 64, ..recipe },
            cuteafd_ffi::V41ExpertReduction { plane_fold: 1, ..recipe },
            cuteafd_ffi::V41ExpertReduction { plane_count: 2, ..recipe }] {
            assert!(!same_recipe(Some((4096, recipe)), Some((4096, other))));
        }
        assert!(!same_recipe(None, None));
    }
}
