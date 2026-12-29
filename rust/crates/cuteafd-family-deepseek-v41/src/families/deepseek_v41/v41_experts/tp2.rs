//! V4.1 TP2 qualification fixtures. Production execution lives in shared/experts/rtx.
#[cfg(test)]
use crate::shared::{
    experts::rtx::{
        combine::{Combine, OwnerReduce},
        native::{NativeOutputPolicy, NativeTp2},
        pair::{OwnerInputs, OwnerPair, OwnerWeights},
        ExpertInput, PartialDtype, PartialLayout, Routes, RtxExpertLayer, RtxSelectionPolicy,
    },
    memory::device::{Allocation, Device, Stream},
};
#[cfg(test)]
use anyhow::{ensure, Result};
#[cfg(test)]
use cuteafd_ffi::CuteafdDeviceBuffer;
#[cfg(test)]
use std::path::Path;

#[cfg(test)]
#[path = "tp2/shared_tests.rs"]
mod shared_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_ffi::NativeLibrary;

    #[test]
    #[ignore = "requires official CUTEAFD_SNAPSHOT, TP2 CUTEAFD_NATIVE_LIB and two GPUs"]
    fn real_encoder_rank_waves_share_weights_across_independent_lanes() -> Result<()> {
        let capacity: u32 = std::env::var("CUTEAFD_TP2_TEST_CAPACITY")
            .unwrap_or_else(|_| "16".into())
            .parse()?;
        ensure!(
            cuteafd_core::V41_TARGET_CAPACITIES.contains(&u64::from(capacity)),
            "invalid fixture capacity"
        );
        let lib = unsafe {
            NativeLibrary::load_for_experts(
                std::env::var("CUTEAFD_NATIVE_LIB")?,
                cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
            )?
        };
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?),
        )?;
        lib.cuda_set_device(0)?;
        let devices = [
            Device {
                library: &lib,
                id: 0,
            },
            Device {
                library: &lib,
                id: 1,
            },
        ];
        let weights = if catalog.exl3().is_some() {
            let package = super::super::exl3_package(lib.artifact_root(), &catalog, 2)?;
            super::super::tp2_ffn::load_exl3_routed_weights(devices, &catalog, &package, 1, capacity, [4_000_000_000; 2],
                crate::shared::experts::exl3::execution::Exl3Prefill::A16)?
        } else {
            super::super::tp2_ffn::load_routed_weights(devices, &catalog, 1, capacity, [4_000_000_000; 2])?
        };
        let mut first = OwnerPair::new(
            weights.clone(),
            capacity,
            cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
            false,
        )?;
        let mut second = OwnerPair::new(
            weights,
            capacity,
            cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
            false,
        )?;
        let mut inputs = Vec::new();
        for device in devices {
            inputs.push((
                Allocation::new(device, capacity as usize * 5280, crate::shared::memory::TEST)?,
                Allocation::new(device, capacity as usize * 24, crate::shared::memory::TEST)?,
                Allocation::new(device, capacity as usize * 24, crate::shared::memory::TEST)?,
                Stream::new(device)?,
            ));
        }
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        for (rows, nonzero) in [
            (capacity, false),
            (1, false),
            (capacity, true),
            (capacity.min(3), true),
            (1, true),
            (capacity, false),
        ] {
            let mut wire = vec![0u8; capacity as usize * 5280];
            for row in wire.chunks_exact_mut(5280) {
                row[..5120].fill(if nonzero { 0x38 } else { 0 });
                row[5120..].fill(127);
            }
            let ids: Vec<u8> = (0..capacity as i32 * 6)
                .flat_map(|i| (i % 6).to_ne_bytes())
                .collect();
            let routing: Vec<u8> = (0..capacity * 6)
                .flat_map(|_| (1f32 / 6.).to_ne_bytes())
                .collect();
            for (rank, (w, i, r, _)) in inputs.iter().enumerate() {
                devices[rank].run(|| {
                    lib.copy_h2d(w.buffer, &wire)?;
                    lib.copy_h2d(i.buffer, &ids)?;
                    lib.copy_h2d(r.buffer, &routing)
                })?;
            }
            let make_inputs = || {
                std::array::from_fn(|rank| OwnerInputs {
                    input: inputs[rank].0.buffer,
                    ids: inputs[rank].1.buffer,
                    weights: inputs[rank].2.buffer,
                    producer: &inputs[rank].3,
                })
            };
            let (x, y) = runtime.block_on(async {
                if std::env::var_os("CUTEAFD_TP2_TEST_SERIAL").is_some() {
                    let x = unsafe { first.execute(cuteafd_ffi::expert_usage::UsagePhase::Decode, 0, rows, 0, make_inputs()).await };
                    let y = unsafe { second.execute(cuteafd_ffi::expert_usage::UsagePhase::Decode, 0, rows, 1, make_inputs()).await };
                    (x, y)
                } else {
                    tokio::join!(
                        unsafe { first.execute(cuteafd_ffi::expert_usage::UsagePhase::Decode, 0, rows, 0, make_inputs()) },
                        unsafe { second.execute(cuteafd_ffi::expert_usage::UsagePhase::Decode, 0, rows, 1, make_inputs()) }
                    )
                }
            });
            eprintln!(
                "rows={rows} nonzero={nonzero} lane0={:?} lane1={:?}",
                x.as_ref().map(|_| ()),
                y.as_ref().map(|_| ())
            );
            let mut results = Vec::new();
            for (device, output) in [(devices[0], x?), (devices[1], y?)] {
                let mut host = vec![0; output.bytes];
                device.run(|| lib.copy_d2h_quiescent(&mut host, output))?;
                assert!(host
                    .chunks_exact(2)
                    .all(|v| (u16::from_ne_bytes([v[0], v[1]]) & 0x7f80) != 0x7f80));
                assert_eq!(
                    host.chunks_exact(2)
                        .any(|v| u16::from_ne_bytes([v[0], v[1]]) & 0x7fff != 0),
                    nonzero
                );
                results.push(host);
            }
            let atomic = catalog.exl3().is_none()
                && catalog.nvfp4().is_none()
                && lib
                    .v41_tp2_expert_info(
                        crate::shared::experts::rtx::native::kernel_capacities(rows as usize, &lib.native_expert_exports(3)?.capacities)?
                            .last()
                            .copied()
                            .unwrap(),
                    )?
                    .abi_version
                    == 3;
            if atomic {
                // Independent atomic executions can straddle a BF16 rounding
                // boundary. Bound both each value and aggregate error; do not
                // dump multi-megabyte buffers when this fixture fails.
                let mut squared_error = 0f64;
                let mut squared_signal = 0f64;
                let mut changed = 0usize;
                for (a, b) in results[0].chunks_exact(2).zip(results[1].chunks_exact(2)) {
                    let a = u16::from_ne_bytes([a[0], a[1]]);
                    let b = u16::from_ne_bytes([b[0], b[1]]);
                    assert!(
                        a.abs_diff(b) <= 1,
                        "atomic output differs by more than one BF16 step: {a} vs {b}"
                    );
                    changed += usize::from(a != b);
                    let x = f32::from_bits((a as u32) << 16) as f64;
                    let y = f32::from_bits((b as u32) << 16) as f64;
                    squared_error += (x - y) * (x - y);
                    squared_signal += x * x;
                }
                let relative = (squared_error / squared_signal.max(f64::MIN_POSITIVE)).sqrt();
                assert!(relative < 1e-6, "atomic lane relative L2: {relative}");
                eprintln!("TP2 atomic rows={rows} changed={changed} relative_l2={relative}");
            } else {
                assert!(
                    results[0] == results[1],
                    "deterministic TP2 lane outputs differ at rows={rows}"
                );
            }
            assert_eq!(lib.cuda_get_device()?, 0);
        }
        // Releasing one lane must not unload AOT modules retained by the other.
        drop(second);
        let make_inputs = || {
            std::array::from_fn(|rank| OwnerInputs {
                input: inputs[rank].0.buffer,
                ids: inputs[rank].1.buffer,
                weights: inputs[rank].2.buffer,
                producer: &inputs[rank].3,
            })
        };
        let output = runtime.block_on(unsafe { first.execute(cuteafd_ffi::expert_usage::UsagePhase::Decode, 0, capacity, 0, make_inputs()) })?;
        let mut host = vec![0; output.bytes];
        devices[0].run(|| lib.copy_d2h_quiescent(&mut host, output))?;
        ensure!(
            host.chunks_exact(2)
                .all(|v| u16::from_ne_bytes([v[0], v[1]]) & 0x7fff == 0),
            "surviving lane lost its zero-input result"
        );
        assert_eq!(lib.cuda_get_device()?, 0);
        eprintln!("surviving lane after peer lane drop passed");
        Ok(())
    }

    /// Whole EXL3 experts on one RTX and their two halves must compute the same layer, at every
    /// capacity the rows select.
    #[test]
    #[ignore = "requires EXL3 CUTEAFD_SNAPSHOT, CUTEAFD_NATIVE_LIB with rtx-tp1 and rtx-tp2 packages and two GPUs"]
    fn exl3_whole_and_split_experts_agree_on_changing_rows() -> Result<()> {
        use crate::shared::experts::{exl3::execution::Exl3Prefill::A16, local::LocalExpertWave};
        const CAPACITY: u32 = 256;
        let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
        // SAFETY: operator-selected trusted native library, retained through all owners.
        let lib = unsafe { NativeLibrary::load_for_experts(std::env::var("CUTEAFD_NATIVE_LIB")?, geometry)? };
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        lib.cuda_set_device(0)?;
        let devices = [0, 1].map(|id| Device { library: &lib, id });
        let [one, two] = [1, 2].map(|cards| super::super::exl3_package(lib.artifact_root(), &catalog, cards));
        let (one, two) = (one?, two?);
        let whole = super::super::local::LocalExpertWave::load_exl3_weights(devices[0], &catalog, &one, 1, CAPACITY, 8_000_000_000, A16)?;
        let mut whole = LocalExpertWave::new_exl3(&whole, &one, CAPACITY,
            LocalExpertWave::exl3_device_bytes(&one, CAPACITY, geometry, A16)?, geometry, None)?;
        let halves = super::super::tp2_ffn::load_exl3_routed_weights(devices, &catalog, &two, 1, CAPACITY, [4_000_000_000; 2], A16)?;
        let mut halves = OwnerPair::new(halves, CAPACITY, geometry, false)?;
        let rows = CAPACITY as usize;
        let inputs = devices.map(|device| -> Result<_> {
            let buffer = |bytes| Allocation::new(device, rows * bytes, crate::shared::memory::TEST);
            Ok(([buffer(5280)?, buffer(24)?, buffer(24)?], Stream::new(device)?))
        });
        let [left, right] = inputs;
        let inputs = [left?, right?];
        let shared = Allocation::new(devices[0], rows * 10240, crate::shared::memory::TEST)?;
        lib.copy_h2d(shared.buffer, &vec![0; rows * 10240])?;
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        for (seed, rows) in [1usize, 3, 16, 17, 80, 128, 129, 256, 1].into_iter().enumerate() {
            let mut wire = vec![0u8; rows * 5280];
            for (row, bytes) in wire.chunks_exact_mut(5280).enumerate() {
                for (i, value) in bytes[..5120].iter_mut().enumerate() {
                    let mixed = (row * 5120 + i).wrapping_mul(2654435761).wrapping_add(seed * 97) >> 7;
                    *value = (0x28 + (mixed % 24) as u8) | ((mixed >> 5) as u8 & 1) << 7;
                }
                bytes[5120..].fill(127);
            }
            let ids = (0..rows * 6).flat_map(|i| (((i / 6 * 37 + i % 6 * 61 + seed) % 384) as i32).to_ne_bytes()).collect::<Vec<_>>();
            let routing = (0..rows * 6).flat_map(|i| (0.05 + (i % 6) as f32 * 0.04).to_ne_bytes()).collect::<Vec<_>>();
            for (rank, (buffers, _)) in inputs.iter().enumerate() {
                for (buffer, data) in buffers.iter().zip([&wire, &ids, &routing]) {
                    devices[rank].run(|| lib.copy_h2d(buffer.buffer, data))?;
                }
            }
            let views = |rank: usize| [5280, 24, 24].into_iter().zip(&inputs[rank].0).map(|(width, buffer)|
                CuteafdDeviceBuffer { bytes: rows * width, ..buffer.buffer }).collect::<Vec<_>>();
            let local = views(0);
            // SAFETY: every input stays unmodified until both results are copied back.
            let (expected, actual) = unsafe {
                let expected = whole.execute_buffers(cuteafd_ffi::expert_usage::UsagePhase::Decode, 0, rows as u32, [local[0], local[1], local[2]],
                    CuteafdDeviceBuffer { bytes: rows * 10240, ..shared.buffer })?;
                let sides = [views(0), views(1)];
                let actual = runtime.block_on(halves.execute(cuteafd_ffi::expert_usage::UsagePhase::Decode, 0, rows as u32, 0, std::array::from_fn(|rank| OwnerInputs {
                    input: sides[rank][0], ids: sides[rank][1], weights: sides[rank][2], producer: &inputs[rank].1 })))?;
                (expected, actual)
            };
            let [expected, actual] = [expected, actual].map(|buffer| -> Result<Vec<f32>> {
                let mut bytes = vec![0; rows * 10240];
                ensure!(buffer.bytes == bytes.len(), "expert output extent differs");
                lib.copy_d2h_quiescent(&mut bytes, buffer)?;
                Ok(bytes.chunks_exact(2).map(|v| f32::from_bits(u32::from(u16::from_ne_bytes([v[0], v[1]])) << 16)).collect())
            });
            let (expected, actual) = (expected?, actual?);
            let (mut error, mut norm) = (0f64, 0f64);
            for (&a, &b) in actual.iter().zip(&expected) {
                ensure!(a.is_finite() && b.is_finite(), "nonfinite expert output");
                error += f64::from(a - b).powi(2);
                norm += f64::from(b).powi(2);
            }
            let relative = (error / norm.max(f64::MIN_POSITIVE)).sqrt();
            eprintln!("EXL3 whole/split rows={rows} relative_l2={relative:.7}");
            ensure!(norm > 0. && relative < 0.005, "split EXL3 experts differ at rows={rows}: relative L2 {relative}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and two CUDA devices"]
    fn opposite_lane_peer_reductions_preserve_results_and_device() -> Result<()> {
        let lib = unsafe {
            NativeLibrary::load_for_experts(
                std::env::var("CUTEAFD_NATIVE_LIB")?,
                cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
            )?
        };
        lib.cuda_set_device(0)?;
        let d0 = Device {
            library: &lib,
            id: 0,
        };
        let d1 = Device {
            library: &lib,
            id: 1,
        };
        let capacity = 16;
        let bytes = capacity * 5120 * 6 * 4;
        let a = Allocation::new(d0, bytes, crate::shared::memory::TEST)?;
        let b = Allocation::new(d1, bytes, crate::shared::memory::TEST)?;
        let p0 = Stream::new(d0)?;
        let p1 = Stream::new(d1)?;
        let mut lane0 = OwnerReduce::new(
            [d0, d1],
            Combine::OwnerReduce { owner: 0 },
            capacity as u32,
            cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
            PartialLayout::Routes { topk: 6 },
        )?;
        let mut lane1 = OwnerReduce::new(
            [d0, d1],
            Combine::OwnerReduce { owner: 1 },
            capacity as u32,
            cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
            PartialLayout::Routes { topk: 6 },
        )?;
        let runtime = tokio::runtime::Builder::new_current_thread().build()?;
        for (rows, token_sums, va, vb) in [
            (1, false, 1f32, 2f32),
            (16, true, 3., -1.),
            (16, false, -2., 4.),
        ] {
            let host_a: Vec<u8> = va.to_ne_bytes().into_iter().cycle().take(bytes).collect();
            let host_b: Vec<u8> = vb.to_ne_bytes().into_iter().cycle().take(bytes).collect();
            d0.run(|| lib.copy_h2d(a.buffer, &host_a))?;
            d1.run(|| lib.copy_h2d(b.buffer, &host_b))?;
            let (x, y) = runtime.block_on(async {
                tokio::join!(
                    unsafe {
                        lane0.reduce(
                            &a,
                            &b,
                            &p0,
                            &p1,
                            rows,
                            PartialDtype::F32,
                            if token_sums {
                                PartialLayout::Tokens
                            } else {
                                PartialLayout::Routes { topk: 6 }
                            },
                        )
                    },
                    unsafe {
                        lane1.reduce(
                            &b,
                            &a,
                            &p1,
                            &p0,
                            rows,
                            PartialDtype::F32,
                            if token_sums {
                                PartialLayout::Tokens
                            } else {
                                PartialLayout::Routes { topk: 6 }
                            },
                        )
                    }
                )
            });
            let expected = (((va + vb) * if token_sums { 1. } else { 6. }).to_bits() >> 16) as u16;
            for (device, output) in [(d0, x?), (d1, y?)] {
                let mut host = vec![0; output.bytes];
                device.run(|| lib.copy_d2h_quiescent(&mut host, output))?;
                assert!(host
                    .chunks_exact(2)
                    .all(|v| u16::from_ne_bytes([v[0], v[1]]) == expected));
            }
            assert_eq!(lib.cuda_get_device()?, 0);
        }
        Ok(())
    }
}
