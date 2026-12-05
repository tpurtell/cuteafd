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

#[test]
fn shared_local_exl3_retains_exact_capacity_set() -> Result<()> {
    for rows in 1..=64 {
        let expected = if rows == 1 { vec![1] } else { vec![1, 16, 64] };
        assert_eq!(LocalExpertWave::exl3_capacities(rows)?, expected);
    }
    for rows in [256, 1024, 4096] {
        assert_eq!(LocalExpertWave::exl3_capacities(rows)?, vec![1, 16, 64, u64::from(rows)]);
    }
    for rows in [0, 65, 2048, 2752, 4097] {
        assert!(LocalExpertWave::exl3_capacities(rows).is_err());
    }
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

/// #291: the local wave holds any ascending backbone set, a prefix or an
/// `RTX_EXPERT_SPREAD` set, and `contains` (dispatch, prewarm `local` arrays)
/// follows it; a weight list out of order, repeated, beyond the geometry or
/// not a backbone layer is refused.
#[test]
fn local_wave_layers_follow_the_admitted_set() -> Result<()> {
    let geometry = ExpertGeometry::DEEPSEEK_V41;
    let spread = cuteafd_loader::placement::families::deepseek_v41::admission::local_layers(9, true);
    for set in [(0..9).collect::<Vec<_>>(), spread.clone()] {
        let layers = resident_layers(set.iter().map(|&layer| Some(layer)), geometry)?;
        assert_eq!(layers, set);
        assert!((0..40).filter(|layer| layers.binary_search(layer).is_ok()).eq(set.iter().copied()));
    }
    assert!(!spread.contains(&0) && spread.iter().all(|&layer| layer < 20), "{spread:?}");
    for bad in [vec![Some(4), Some(2)], vec![Some(2), Some(2)], vec![Some(3), Some(40)], vec![Some(1), None]] {
        assert!(resident_layers(bad.into_iter(), geometry).is_err());
    }
    Ok(())
}

/// #839 regression (#291): with a sparse resident set and a nonzero capacity
/// state, both backends select the requested layer's weights. A launch's
/// resident position indexes the Full weights and the EXL3 execution's bound
/// layers; its capacity state indexes only `states`. The backends need CUDA
/// kernels, so mock weight lists stand in for them, and the enqueue source is
/// pinned to the same indices (d131e6b0 bound `weights[state]` and launched
/// EXL3 layer `state`).
#[test]
fn sparse_resident_launch_binds_the_requested_layer_at_any_capacity_state() -> Result<()> {
    let resident_set = cuteafd_loader::placement::families::deepseek_v41::admission::local_layers(9, true);
    assert_eq!(resident_set, [2, 4, 6, 8, 11, 13, 15, 17, 19]);
    // Mock Full weights and EXL3 bound layers, in resident (load) order.
    let full_weights: Vec<usize> = resident_set.clone();
    let exl3_bound: Vec<usize> = resident_set.clone();
    let capacities = [1usize, 16, 64, 4096];
    for (position, &layer) in resident_set.iter().enumerate() {
        for rows in [1u32, 2, 17, 65, 4096] {
            let resident = resident_position(&resident_set, layer, rows, 4096)?;
            let launch = Launch { resident, state: first_capacity_state(capacities.iter().copied(), rows)? };
            assert_eq!(launch.resident, position);
            assert_eq!(capacities[launch.state] >= rows as usize, true);
            assert_eq!(full_weights[launch.resident], layer, "Full binds layer {layer} at state {}", launch.state);
            assert_eq!(exl3_bound[launch.resident], layer, "EXL3 launches layer {layer} at state {}", launch.state);
        }
    }
    // The case the review named: a sparse layer whose position differs from a nonzero state.
    let launch = Launch { resident: resident_position(&resident_set, 11, 17, 4096)?,
        state: first_capacity_state(capacities.iter().copied(), 17)? };
    assert_eq!(launch, Launch { resident: 4, state: 2 });
    assert_ne!(full_weights[launch.state], 11, "the capacity state would bind another layer");
    for absent in [0, 1, 3, 20, 39] { assert!(resident_position(&resident_set, absent, 1, 4096).is_err()); }
    assert!(resident_position(&resident_set, 11, 0, 4096).is_err());
    assert!(resident_position(&resident_set, 11, 4097, 4096).is_err());
    // Both enqueue sites use the resident position for weights and the state only for `states`.
    let source = include_str!("../../../../shared/experts/local.rs");
    let enqueue = source.split_once("    unsafe fn enqueue_buffers(").unwrap().1
        .split_once("\n    fn ").map_or(source, |(body, _)| body);
    for site in ["states[launch.state]", "launch_layer(\n                            launch.resident,",
        "weights[launch.resident].bind("] {
        assert!(enqueue.contains(site), "enqueue_buffers lacks {site:?}");
    }
    assert_eq!(enqueue.matches("states[launch.state]").count(), 2);
    assert!(!enqueue.contains("weights[index]") && !enqueue.contains("launch_layer(\n                            index,"));
    Ok(())
}
