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
pub fn core_name(family: &str, width: usize) -> String {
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

// Every width binds its manifest layout into the same maximum-sized arena.
// These are overlapping views, never additional allocation charges.
fn segment_views<'a>(arena: CuteafdDeviceBuffer, width: usize, layout: &'a [(String, u64, u64)])
    -> impl Iterator<Item = (String, CuteafdDeviceBuffer)> + 'a {
    layout.iter().map(move |(name, offset, bytes)| {
        let ptr = arena.ptr.cast::<u8>().wrapping_add(*offset as usize).cast();
        (format!("wave.width.{width}.{name}"), CuteafdDeviceBuffer { ptr, bytes: *bytes as usize, ..arena })
    })
}

impl<'a> NativeSegments<'a> {
    /// Bind every width's segments program, and its core-only sibling when
    /// the bundle ships one. Without the core (bundles built before #667)
    /// compressed replies keep their singleton units: see [`merge_eligible`].
    pub(super) fn load(library: &'a NativeLibrary, path: &std::path::Path, widths: impl Iterator<Item = usize>)
        -> Result<Self> {
        let programs = library.programs()?.with_manifest(path)?;
        let geometry = cuteafd_core::expert_geometry();
        let family = geometry.family().context("unknown native expert geometry")?;
        let mut loaded = BTreeMap::new();
        let mut bytes = 0;
        for width in widths {
            if loaded.contains_key(&width) { continue; }
            let lookup = |name: &str| programs.spec_optional(name);
            let plan = width_plan(family, geometry, width, &lookup)?;
            bytes = bytes.max(plan.size);
            let core = plan.core.then(|| programs.bound(&core_name(family, width), &POINTERS[..POINTERS.len() - 1]))
                .transpose()?;
            loaded.insert(width, WidthPrograms { segments: programs.bound(&plan.segments, &POINTERS)?, core,
                layout: plan.layout });
        }
        Ok(Self { programs: loaded, arena: DeviceAllocation::new(library, bytes.try_into()?,
            crate::shared::memory::Tag::workspace("experts/workspace/native_segments"))? })
    }

    pub(super) fn census_views(&self) -> impl Iterator<Item = (String, CuteafdDeviceBuffer)> + '_ {
        let arena = self.arena.buffer;
        std::iter::once(("workspace.native_segments".into(), arena)).chain(self.programs.iter()
            .flat_map(move |(&width, program)| segment_views(arena, width, &program.layout)))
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


struct WidthPlan {
    segments: String,
    layout: Vec<(String, u64, u64)>,
    size: u64,
    core: bool,
}

/// One width's programs from the bundle manifest. The segments program is
/// required; the core-only sibling is optional and, when present, must use the
/// segments program's scratch planes exactly (one arena serves both).
fn width_plan<'s>(family: &str, geometry: cuteafd_core::ExpertGeometry, width: usize,
    lookup: &dyn Fn(&str) -> Result<Option<&'s cuteafd_ffi::programs::ProgramSpec>>) -> Result<WidthPlan> {
    let segments = format!("native_experts_{family}_w{width}_segments");
    let spec = lookup(&segments)?.with_context(|| format!("missing {segments}"))?;
    let (layout, size) = cuteafd_loader_placement::serving_capacity::spark_waves::native_segment_layout(spec, geometry, width)?;
    let core = core_name(family, width);
    let core = match lookup(&core)? {
        Some(spec) => {
            let (core_layout, core_size) =
                cuteafd_loader_placement::serving_capacity::spark_waves::native_segment_layout(spec, geometry, width)?;
            ensure!(core_layout == layout && core_size == size, "{core} scratch differs from {segments}");
            true
        }
        None => false,
    };
    Ok(WidthPlan { segments, layout, size, core })
}

/// Whether a native prefill unit may join a merged wave: its capacity runs
/// the STREAM recipe the segments program pins (`recipe`), the segments
/// program is admitted (`core` is whether its core-only sibling is too), and
/// a compressed reply reads the singleton's FP32 route planes from the core.
pub(super) fn merge_eligible(recipe: Option<cuteafd_ffi::V41ExpertReduction>, core: Option<bool>, compressed: bool,
    output_kind: cuteafd_ffi::V41ExpertOutputKind) -> bool {
    recipe.is_some_and(|recipe| recipe.is_native_stream()) && core.is_some_and(|core| !compressed
        || (core && output_kind == cuteafd_ffi::V41ExpertOutputKind::Fp32Routes))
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
    /// The installed V4 Flash TP4 width-512 package (#667 GB10 run): slice
    /// decode capacities and STREAM prefill capacities, as exported. Every
    /// reply dtype of a 4096-row member must merge, so a run of pairs flushes
    /// one merged launch per pair.
    #[test]
    fn installed_stream_capacities_merge_pairs_for_every_reply_dtype() {
        use cuteafd_ffi::{V41ExpertInfo, V41ExpertOutputKind, V41ExpertReduction};
        use cuteafd_transport::ExpertV2Dtype;
        let info = |capacity_rows| V41ExpertInfo { abi_version: 2, capacity_rows, logical_intermediate: 512,
            kernel_intermediate: 512, ..Default::default() };
        let slices = V41ExpertReduction { version: 1, slice_width: 128, fc2_k_steps: 4, plane_count: 4,
            plane_fold: 1, implementation: 1, mma_k: 32, block_threads: 128, fc1_k_stage: 128 };
        let stream = V41ExpertReduction { version: 2, slice_width: 128, fc2_k_steps: 16, plane_count: 1,
            plane_fold: 4, implementation: 3, mma_k: 32, block_threads: 256, fc1_k_stage: 128 };
        let variants = [(1, slices), (16, slices), (80, slices), (256, slices), (1024, slices), (4096, stream)];
        for (capacity, recipe) in variants { recipe.validate(&info(capacity as u32)).unwrap(); }
        let plan = crate::shared::experts::ExpertReductionPlan::native_recipes(&variants, 80).unwrap();
        let recipe = plan.stream_recipe(4096);
        assert_eq!(recipe, Some(stream), "4096 rows must run the merging STREAM recipe");
        let identity = recipe.map(|recipe| (4096, recipe));
        let pairs = [[4096u32, 4096], [4096, 2487], [2487, 1900], [1900, 1153]];
        for dtype in [ExpertV2Dtype::Bf16, ExpertV2Dtype::Fp8E4m3Ue8m0K32, ExpertV2Dtype::Nvfp4E2m1Fp8E4m3] {
            let compressed = dtype != ExpertV2Dtype::Bf16;
            // The decisions stage() takes for each arrival: eligibility, the
            // singleton boundary, and the recipe split against the staged one.
            let mut merged = 0;
            for pair in pairs {
                let mut staged: Vec<u32> = Vec::new();
                let mut staged_recipe = None;
                for rows in pair {
                    let eligible = merge_eligible(recipe, Some(true), compressed, V41ExpertOutputKind::Fp32Routes);
                    let split = !staged.is_empty() && (!same_recipe(staged_recipe, identity)
                        || super::super::waves::singleton_boundary(rows as usize, 1, eligible));
                    if split { merged += usize::from(staged.len() > 1); staged.clear(); }
                    staged.push(rows);
                    staged_recipe = identity;
                }
                merged += usize::from(staged.len() > 1);
            }
            assert_eq!(merged, pairs.len(), "{dtype:?}: every pair flushes as one merged launch");
        }
        // Compressed members also need the core program and FP32 route planes;
        // BF16 members need only the segments program.
        assert!(merge_eligible(recipe, Some(false), false, V41ExpertOutputKind::Fp32Routes));
        assert!(!merge_eligible(recipe, Some(false), true, V41ExpertOutputKind::Fp32Routes));
        assert!(!merge_eligible(recipe, Some(true), true, V41ExpertOutputKind::Bf16Routes));
        assert!(!merge_eligible(recipe, None, false, V41ExpertOutputKind::Fp32Routes));
        // Slice and experimental compact hybrid capacities never join the STREAM program.
        assert!(!merge_eligible(plan.stream_recipe(1024), Some(true), false, V41ExpertOutputKind::Fp32Routes));
        let hybrid = V41ExpertReduction { plane_fold: 3, implementation: 2, ..slices };
        assert!(!merge_eligible(Some(hybrid), Some(true), false, V41ExpertOutputKind::Fp32Routes));
    }

    /// A release bundle built before #667: FP8/NVFP4 reply producers and the
    /// width's segments program, but no core-only sibling. The worker still
    /// admits the segments program; its compressed units run as singletons
    /// (BF16 units keep merging). A bundle with the core merges compressed
    /// replies; a core whose scratch differs from its segments program is
    /// refused at owner admission, never at a wave.
    #[test]
    fn release_bundles_without_the_core_keep_compressed_units_as_singletons() {
        use cuteafd_ffi::{programs::ProgramSpec, V41ExpertOutputKind, V41ExpertReduction};
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V4_FLASH;
        let family = geometry.family().unwrap();
        let planes = [("meta", 4u64 << 10), ("pair_row", 196_608), ("pair_pos", 196_608), ("act", 30 << 20),
            ("grouped_routing", 196_608), ("grouped_route", 196_608), ("partial", 805_306_368)];
        let spec = |name: &str, pointers: usize, scratch: &[(&str, u64)]| ProgramSpec { name: name.into(),
            pointers: (0..pointers).map(|index| format!("p{index}")).collect(), scalar_kinds: vec![b'i'],
            scratch: scratch.iter().map(|&(plane, bytes)| (plane.to_owned(), bytes)).collect(), capacity_rows: 8192,
            geometry: serde_json::json!({ "hidden": geometry.hidden, "intermediate": 512, "experts": geometry.experts,
                "topk": geometry.topk, "row_addresses": true }) };
        let segments = spec("native_experts_dsv4f_w512_segments", 15, &planes);
        let producers = ["expert_reply_native_h4096_1", "expert_reply_native_h4096_2"]
            .map(|name| ProgramSpec { capacity_rows: 8192, ..spec(name, 4, &[]) });
        let built_before = [segments.clone(), producers[0].clone(), producers[1].clone()];
        let plan = |bundle: &[ProgramSpec]| width_plan(family, geometry, 512,
            &|name: &str| Ok(bundle.iter().find(|spec| spec.name == name)))
            .map(|plan| (plan.core, plan.size, plan.segments));
        let (core, size, name) = plan(&built_before).unwrap();
        assert!(!core && size > 0 && name == "native_experts_dsv4f_w512_segments");
        let stream = V41ExpertReduction { version: 2, slice_width: 128, fc2_k_steps: 16, plane_count: 1,
            plane_fold: 4, implementation: 3, mma_k: 32, block_threads: 256, fc1_k_stage: 128 };
        for compressed in [false, true] {
            assert_eq!(merge_eligible(Some(stream), Some(core), compressed, V41ExpertOutputKind::Fp32Routes), !compressed);
        }
        // The same bundle rebuilt with #667 ships the core over identical planes.
        let mut rebuilt = built_before.to_vec();
        rebuilt.push(spec(&core_name(family, 512), 14, &planes));
        assert!(plan(&rebuilt).unwrap().0);
        assert!(merge_eligible(Some(stream), Some(true), true, V41ExpertOutputKind::Fp32Routes));
        let mut skewed = built_before.to_vec();
        let mut wide = planes;
        wide[6].1 *= 2;
        skewed.push(spec(&core_name(family, 512), 14, &wide));
        assert!(plan(&skewed).is_err_and(|error| error.to_string().contains("scratch differs")));
        // The segments program itself stays required.
        assert!(plan(&producers).is_err_and(|error| error.to_string().contains("missing native_experts_dsv4f_w512_segments")));
    }

    #[test]
    fn census_segment_views_reuse_the_arena_at_manifest_offsets() -> Result<()> {
        let (_dir, fixture) = crate::shared::memory::cpu_stream_fixture()?;
        let library = fixture.load()?;
        let (layout, bytes) = cuteafd_core::spark_executions::wave_scratch_layout([
            ("meta", 17), ("partial", 64),
        ]).unwrap();
        let arena = DeviceAllocation::new(&library, bytes.try_into()?,
            crate::shared::memory::Tag::workspace("test/native-segments"))?;
        for width in [384, 512] {
            let views = segment_views(arena.buffer, width, &layout).collect::<Vec<_>>();
            assert_eq!(views[0].1.ptr, arena.buffer.ptr);
            assert_eq!(views[0].1.bytes, 17);
            assert_eq!(views[1].0, format!("wave.width.{width}.partial"));
            assert_eq!(views[1].1.ptr, arena.buffer.ptr.cast::<u8>().wrapping_add(32).cast());
            assert_eq!(views[1].1.bytes, 64);
        }
        Ok(())
    }

    #[test]
    fn merged_members_require_equal_capacity_and_full_recipe() {
        let recipe = cuteafd_ffi::V41ExpertReduction { version: 2, slice_width: 128, fc2_k_steps: 16,
            plane_count: 1, plane_fold: 4, implementation: 3, mma_k: 32, block_threads: 256, fc1_k_stage: 128 };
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
