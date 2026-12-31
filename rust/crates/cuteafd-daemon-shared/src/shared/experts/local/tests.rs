use super::*;

#[test]
fn local_activation_contract_selects_bf16_only_for_nvfp4() -> Result<()> {
    for rows in [1, 3, 16, 64, 4096] {
        let bf16 = CuteafdDeviceBuffer {
            ptr: 0x1000usize as *mut c_void,
            bytes: rows as usize * 10240,
            device_id: 0,
            flags: 0,
        };
        let fp8 = CuteafdDeviceBuffer {
            ptr: 0x2000usize as *mut c_void,
            bytes: rows as usize * LocalInputFormat::Fp8K32.row_bytes(ExpertGeometry::DEEPSEEK_V41),
            device_id: 0,
            flags: 0,
        };
        for (nvfp4, expected) in [(false, fp8), (true, bf16)] {
            let format = LocalInputFormat::for_nvfp4(nvfp4);
            let selected = format.select(rows, bf16, fp8, ExpertGeometry::DEEPSEEK_V41)?;
            assert_eq!(selected.ptr, expected.ptr);
            assert_eq!(selected.bytes, expected.bytes);
            assert!(format
                .select(rows, fp8, bf16, ExpertGeometry::DEEPSEEK_V41)
                .is_err());
        }
    }
    Ok(())
}

#[test]
fn local_geometry_rejects_unsupported_native_abi_before_planning() {
    let g = ExpertGeometry::DEEPSEEK_V41;
    assert!(LocalExpertWave::require_geometry(g).is_ok());
    assert!(LocalExpertWave::require_geometry(ExpertGeometry { layers: 1, ..g }).is_ok());
    for geometry in [
        ExpertGeometry { hidden: 4096, ..g },
        ExpertGeometry { topk: 3, ..g },
        ExpertGeometry { layers: 0, ..g },
    ] {
        assert!(LocalExpertWave::require_geometry(geometry).is_err());
    }
}

/// One `exl3-v41-k2p53-mul1/rtx-tp1` export per shipped capacity; scratch grows with the rows.
fn write_v41_k2p53_package(package: &Path) -> Result<()> {
    for capacity in cuteafd_core::EXL3_CAPACITIES {
        let directory = package.join(format!("m{capacity}"));
        std::fs::create_dir_all(&directory)?;
        std::fs::write(directory.join("v41_exl3.json"), serde_json::to_vec(&serde_json::json!({
            "schema": "cuteafd.v41-exl3-aot.v1", "sparkinfer_revision": "test", "codebook": "mul1", "bits": [25, 3],
            "hidden": 5120, "intermediate": 2304, "experts": 384, "top_k": 6, "capacity": capacity,
            "decode_capacity": capacity <= 128, "tile": [64, 128, 64, 128], "swiglu_limit": 10.0, "direct": false,
            "output_dtype": "fp32", "route_block": 8, "trellis_lut": {"bytes": 32}, "buffers": {
                "scratch": {"allocation": "scratch", "dtype": "f32", "bytes": capacity * 64, "zero_on_create": false},
                "workspace": {"allocation": "workspace", "dtype": "torch.int32", "bytes": 128, "zero_on_create": true}}
        }))?)?;
    }
    Ok(())
}

/// Routed EXL3 lanes run the shared whole-layer owner (#887): its m80 ladder, and the bytes the
/// planner prices (package workspace, FP32 token sums), plus this lane's finished BF16 rows.
#[test]
fn local_exl3_lane_is_the_shared_whole_layer_owner() -> Result<()> {
    use crate::shared::experts::exl3::execution::{Exl3Epilogue, Exl3InputFormat, Exl3Prefill, Exl3Workspace};
    use cuteafd_loader_placement::serving_capacity::Exl3WorkspaceAlign;
    let g = ExpertGeometry::DEEPSEEK_V41;
    let root = tempfile::tempdir()?;
    let package = root.path().join("exl3/exl3-v41-k2p53-mul1/rtx-tp1");
    write_v41_k2p53_package(&package)?;
    for (rows, capacities) in [(1, &[1u32][..]), (16, &[1, 16, 80]), (64, &[1, 16, 80]),
        (256, &[1, 16, 80, 128, 256]), (4096, &[1, 16, 80, 128, 256, 1024, 2048, 2752, 4096])] {
        let directories = capacities.iter().map(|c| package.join(format!("m{c}"))).collect::<Vec<_>>();
        let workspace = Exl3Workspace::plan_with_align(&directories, Exl3InputFormat::Fp8K32,
            Exl3Epilogue::Sum, Exl3WorkspaceAlign::for_rtx_geometry(g))?;
        assert_eq!(LocalExpertWave::exl3_device_bytes(&package, rows, g, Exl3Prefill::A16)?,
            workspace + rows as usize * 5120 * (4 + 2), "rows={rows}");
    }
    // A package that cannot serve the lane is refused, never replaced by another capacity.
    std::fs::remove_dir_all(package.join("m80"))?;
    LocalExpertWave::exl3_device_bytes(&package, 1, g, Exl3Prefill::A16)?;
    assert!(format!("{:#}", LocalExpertWave::exl3_device_bytes(&package, 64, g, Exl3Prefill::A16).unwrap_err()).contains("m80"));
    let absent = root.path().join("exl3/exl3-v41-k2p53-mul1/rtx-tp9");
    assert!(format!("{:#}", LocalExpertWave::exl3_device_bytes(&absent, 1, g, Exl3Prefill::A16).unwrap_err())
        .contains("exl3-v41-k2p53-mul1"));
    Ok(())
}

#[test]
fn native_local_and_tp2_freeze_decode_recipe_selection() -> Result<()> {
    use crate::shared::experts::rtx::{native::kernel_capacities, RtxSelectionPolicy};
    use cuteafd_ffi::V41ExpertReduction;

    for (role, intermediate) in [(2, 2304u32), (3, 1152u32)] {
        let recipe = V41ExpertReduction {
            version: 1,
            slice_width: 192,
            fc2_k_steps: 6,
            plane_count: intermediate.div_ceil(192),
            plane_fold: 1,
            implementation: 1,
            mma_k: 32,
            block_threads: 128,
            fc1_k_stage: 128,
        };
        let incompatible = V41ExpertReduction {
            slice_width: 64,
            fc2_k_steps: 2,
            plane_count: intermediate / 64,
            ..recipe
        };
        let prefill = V41ExpertReduction {
            plane_fold: 2,
            ..recipe
        };
        let capacities = if role == 2 {
            LocalExpertWave::capacities(4096)?
        } else {
            kernel_capacities(4096, &cuteafd_core::V41_TARGET_CAPACITIES.map(|n| n as u32))?
        };
        let mut variants = capacities
            .iter()
            .map(|&capacity| {
                (
                    capacity as usize,
                    match capacity {
                        16 => incompatible,
                        1 | 64 => recipe,
                        _ => prefill,
                    },
                )
            })
            .collect::<Vec<_>>();
        let plan = ExpertReductionPlan::new(&variants, 64)?;
        for rows in 1..=64 {
            let index = if role == 2 {
                plan.execution_index(rows, rows, variants.iter().map(|v| v.0))?
            } else {
                RtxSelectionPolicy::CanonicalDecode.execution_index(
                    rows,
                    rows,
                    variants.iter().map(|v| v.0),
                    || plan.execution_index(rows, rows, variants.iter().map(|v| v.0)),
                )?
            };
            assert_eq!(variants[index].1, recipe, "role {role}, rows {rows}");
            assert_eq!(variants[index].0, if rows == 1 { 1 } else { 64 });
        }
        for (rows, expected) in [(65, 256), (256, 256), (257, 1024), (4096, 4096)] {
            let index = plan.execution_index(rows, rows, variants.iter().map(|v| v.0))?;
            assert_eq!(variants[index], (if role == 2 { 4096 } else { expected }, prefill));
        }
        // Freeze at admission: neither later metadata edits nor re-planning
        // may silently substitute incompatible arithmetic for the live owner.
        variants[2].1 = incompatible;
        assert_eq!(
            plan.execution_index(64, 64, variants.iter().map(|v| v.0))?,
            2
        );
        let error = ExpertReductionPlan::new(&variants, 64).unwrap_err().to_string();
        assert!(error.contains("64 decode rows") && error.contains("slice_width"));
        assert!(ExpertReductionPlan::new(&variants[1..], 64).is_err());
        let no_wide = [(1, recipe), (16, incompatible), (4096, prefill)];
        assert!(ExpertReductionPlan::new(&no_wide, 64).is_err());
    }
    Ok(())
}

#[test]
fn local_exl3_lane_outlives_a_failed_completion_record() -> Result<()> {
    use crate::shared::experts::rtx::exl3::assert_drains_before_stream_destruction;
    let (_directory, fixture) = crate::shared::memory::cpu_stream_fixture()?;
    let library = fixture.load()?;
    let device = crate::shared::memory::device::Device { library: &library, id: 0 };
    let stream = LoadStream { library: &library, raw: library.cuda_stream_create()? };
    let execution = Exl3Tp2::failed_record_for_test(device, stream.raw)?;
    let lane = LocalExpertWave {
        stream,
        backend: Backend::Exl3(Some(execution)),
        output: DeviceAllocation::new(&library, 16, crate::shared::memory::TEST)?,
        reducer: library.v41_local_expert_reducer()?,
        capacity: 1,
        input_format: LocalInputFormat::Fp8K32,
        geometry: ExpertGeometry::DEEPSEEK_V41,
    };
    assert_drains_before_stream_destruction(&fixture, lane)
}

#[test]
fn local_exl3_validates_strictly_ascending_non_contiguous_layers() {
    let total = ExpertGeometry::DEEPSEEK_V41.layers as usize;
    // Valid: single remote layer, sparse non-contiguous partial set, full contiguous prefix.
    assert!(LocalExpertWave::validate_exl3_layers(&[20], total).is_ok());
    assert!(LocalExpertWave::validate_exl3_layers(&[0, 2, 5, 19, 39], total).is_ok());
    assert!(LocalExpertWave::validate_exl3_layers(&(0..total).collect::<Vec<_>>(), total).is_ok());

    // Invalid: empty, duplicate, descending, or out-of-range layers fail closed.
    assert!(LocalExpertWave::validate_exl3_layers(&[], total).is_err());
    assert!(LocalExpertWave::validate_exl3_layers(&[2, 2], total).is_err());
    assert!(LocalExpertWave::validate_exl3_layers(&[5, 2], total).is_err());
    assert!(LocalExpertWave::validate_exl3_layers(&[0, total], total).is_err());
}
