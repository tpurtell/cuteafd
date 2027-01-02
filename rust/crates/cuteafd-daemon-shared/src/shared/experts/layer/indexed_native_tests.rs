use super::*;
use crate::shared::{
    decode_graph::GraphOwner,
    experts::layer::{ExpertLayer, ExpertLoadBudget, RawScales},
    memory::{device::Device, DeviceAllocation, TEST},
};
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_io::formats::{fitq2::fixture::patterned_bytes, scale_codes::Rows};

#[test]
fn compact_planes_match_coded_stride_and_slots() -> Result<()> {
    let v41 = ExpertGeometry::DEEPSEEK_V41;
    for world in 1..=8 {
        for rank in 0..world {
            let width = ExpertLayer::BackboneSparkTp {
                layer: 3,
                world,
                rank,
            }
            .native_shard()?
            .width;
            let info = V41ExpertInfo {
                input_dtype: 7,
                experts: v41.experts,
                topk: v41.topk,
                hidden_size: v41.hidden,
                logical_intermediate: width as u32,
                kernel_intermediate: width as u32,
                ..Default::default()
            };
            let mut planes = expert_planes(5120, width, width).unwrap().map(|n| {
                (
                    CuteafdDeviceBuffer {
                        ptr: std::ptr::without_provenance_mut(0x1000),
                        bytes: 3 * n,
                        device_id: 0,
                        flags: 0,
                    },
                    n,
                )
            });
            check_planes(&info, width, 3, 0, planes)?;
            let bf16 = V41ExpertInfo {
                input_dtype: 1,
                ..info
            };
            assert!(check_planes(&bf16, width, 3, 0, planes).is_err());
            assert!(check_planes(&info, width, 4, 0, planes).is_err());
            assert!(check_planes(&info, width, 3, 1, planes).is_err());
            assert!(check_planes(&info, width + 32, 3, 0, planes).is_err());
            planes[3].1 -= 4;
            assert!(check_planes(&info, width, 3, 0, planes).is_err());
        }
    }
    Ok(())
}

#[test]
fn compact_nvfp4_requires_all_eight_native_planes() -> Result<()> {
    // Five slots also exercise address overflow in the 20-byte calibration
    // vectors when the base is the last aligned address.
    let slots = 5;
    for width in [2304, 1152, 768, 576, 384] {
        let mut info = V41ExpertInfo {
            input_dtype: 1,
            experts: 384,
            topk: 6,
            hidden_size: 5120,
            logical_intermediate: width as u32,
            kernel_intermediate: width as u32,
            ..Default::default()
        };
        let strides = sizes(5120, width)?;
        let views = |count| {
            strides.map(|stride| CuteafdDeviceBuffer {
                ptr: std::ptr::without_provenance_mut(0x1000),
                bytes: count * stride,
                device_id: 0,
                flags: 0,
            })
        };
        let planes = views(slots);
        check_nvfp4(&info, width, slots, 0, planes)?;
        for count in [0, info.experts as usize + 1] {
            assert!(check_nvfp4(&info, width, count, 0, views(count)).is_err());
        }
        for i in 0..8 {
            for address in [0, 0x1004, 0x1008, usize::MAX - 15] {
                let mut bad = planes;
                bad[i].ptr = std::ptr::without_provenance_mut(address);
                assert!(
                    check_nvfp4(&info, width, slots, 0, bad).is_err(),
                    "accepted plane {i} at {address:#x} for width {width}"
                );
            }
            let mut bad = planes;
            bad[i].bytes -= 4;
            assert!(check_nvfp4(&info, width, slots, 0, bad).is_err());
            bad[i] = planes[i];
            bad[i].device_id = 1;
            assert!(check_nvfp4(&info, width, slots, 0, bad).is_err());
        }
        info.input_dtype = 7;
        assert!(check_nvfp4(&info, width, slots, 0, planes).is_err());
        info.input_dtype = 1;
        info.kernel_intermediate += 128;
        assert!(check_nvfp4(&info, width, slots, 0, planes).is_err());
    }
    Ok(())
}

fn upload<'a>(lib: &'a NativeLibrary, bytes: &[u8]) -> Result<DeviceAllocation<'a>> {
    let dst = DeviceAllocation::new(lib, bytes.len(), TEST)?;
    lib.copy_h2d(dst.buffer, bytes)?;
    Ok(dst)
}

fn compact(lib: &NativeLibrary, layer: ExpertLayer) -> Result<ExpertWeights<'_>> {
    let width = layer.native_shard()?.width;
    let strides = expert_planes(5120, width, width).unwrap();
    let mut planes = Vec::new();
    for (index, stride) in strides.into_iter().enumerate() {
        let mut data = patterned_bytes(17 + index as u64, "U8", 2 * stride);
        if index == 1 || index == 3 {
            let (rows, columns) = if index == 1 {
                (width * 2, 5120 / 32)
            } else {
                (5120, width / 32)
            };
            for (slot, plane) in data.chunks_exact_mut(stride).enumerate() {
                let mut scales = patterned_bytes(35 + slot as u64, "U8", rows * columns);
                for n in &mut scales {
                    *n = 117 + (*n & 3);
                }
                Rows {
                    tensor: "scale",
                    bytes: &scales,
                    rows,
                    pitch: columns,
                    columns,
                    first_row: 0,
                }
                .pack(plane, rows, 0)?;
            }
        }
        planes.push(upload(lib, &data)?.into());
    }
    Ok(ExpertWeights {
        buffers: planes.try_into().ok().unwrap(),
        layer,
        experts: 2,
        budget: ExpertLoadBudget {
            resident_bytes: 2 * strides.iter().sum::<usize>(),
            device_staging_bytes: 0,
            pinned_host_bytes: 0,
            read_scratch_bytes: 0,
        },
        nvfp4: None,
        format: ExpertFormat::Native,
        raw_scales: RawScales::none(),
    })
}

fn compact_nvfp4(lib: &NativeLibrary, layer: ExpertLayer) -> Result<ExpertWeights<'_>> {
    use crate::shared::experts::layer::nvfp4::Nvfp4Side;
    let strides = sizes(5120, layer.native_shard()?.width)?;
    let mut planes = Vec::new();
    for (i, &stride) in strides[..4].iter().enumerate() {
        let mut data = patterned_bytes(17 + i as u64, "U8", 2 * stride);
        if matches!(i, 1 | 3) {
            // Produce finite E4M3 values directly in native F8_128x4 order.
            for byte in &mut data {
                *byte = 0x30 + (*byte & 7);
            }
        }
        planes.push(upload(lib, &data)?.into());
    }
    let vector = |a: f32, b: f32| upload(lib, &words([a.to_bits() as i32, b.to_bits() as i32]));
    Ok(ExpertWeights {
        buffers: planes.try_into().ok().unwrap(),
        layer,
        experts: 2,
        budget: ExpertLoadBudget {
            resident_bytes: 2 * strides.iter().sum::<usize>(),
            device_staging_bytes: 0,
            pinned_host_bytes: 0,
            read_scratch_bytes: 0,
        },
        nvfp4: Some(Nvfp4Side {
            alphas: vector(1. / 2048., 1. / 1024.)?.into(),
            down_alphas: vector(1. / 4096., 1. / 2048.)?.into(),
            input_scales: vector(8., 16.)?.into(),
            down_input_scales: vector(32., 64.)?.into(),
        }),
        format: ExpertFormat::Nvfp4,
        raw_scales: RawScales::none(),
    })
}

fn words(values: impl IntoIterator<Item = i32>) -> Vec<u8> {
    values.into_iter().flat_map(i32::to_ne_bytes).collect()
}

#[test]
#[ignore = "requires CUDA, V4.1 native MXFP4 local and TP2 exports, and expert slot mapper"]
fn indexed_decode_prefill_replay() -> Result<()> {
    replay(false, &[(16, 7), (256, 173)])
}

#[test]
#[ignore = "requires CUDA, V4.1 native NVFP4 local and TP2 exports, and expert slot mapper"]
fn indexed_nvfp4_decode_prefill_replay() -> Result<()> {
    replay(true, &[(1, 1), (16, 7), (256, 173)])
}

fn replay(nvfp4: bool, cases: &[(u32, u32)]) -> Result<()> {
    // SAFETY: operator-provided matching native builds for this test process.
    let library = unsafe {
        NativeLibrary::load_for_experts(
            std::env::var("CUTEAFD_NATIVE_LIB")?,
            ExpertGeometry::DEEPSEEK_V41,
        )?
    };
    let mapper_lib = std::env::var_os("CUTEAFD_TEST_SLOT_MAPPER_LIB")
        // SAFETY: optional same-ABI development build for the new mapper symbol.
        .map(|path| unsafe { NativeLibrary::load_for_experts(path, ExpertGeometry::DEEPSEEK_V41) })
        .transpose()?;
    let mapper = ExpertSlotMapper::load(mapper_lib.as_ref().unwrap_or(&library))?;
    library.cuda_set_device(0)?;
    let stream = Stream::new(Device {
        library: &library,
        id: 0,
    })?;
    for layer in [
        ExpertLayer::BackboneFull { layer: 1 },
        ExpertLayer::BackboneTp2 { layer: 1, rank: 1 },
    ] {
        let weights = if nvfp4 {
            compact_nvfp4(&library, layer)?
        } else {
            compact(&library, layer)?
        };
        for &(cap, rows) in cases {
            let kernel = layer.select_kernel(&library, cap, nvfp4)?;
            let info = *kernel.info();
            let pairs = rows as usize * 6;
            let scratch = DeviceAllocation::new(&library, info.scratch_bytes as usize, TEST)?;
            let mut tensors = [std::ptr::null_mut(); 44];
            // SAFETY: scratch covers the AOT layout and outlives all launches.
            unsafe {
                kernel.bind_scratch(
                    scratch.buffer.ptr,
                    scratch.buffer.bytes as u64,
                    &mut tensors,
                )?;
                kernel.initialize_scratch(
                    scratch.buffer.ptr,
                    scratch.buffer.bytes as u64,
                    stream.raw,
                )?;
            }
            stream.drain()?;
            assert!(weights.bind(&kernel, &mut tensors).is_err());
            weights.bind_planes(&kernel, &mut tensors)?;
            let wire = if nvfp4 {
                assert_eq!(info.input_dtype, 1);
                patterned_bytes(73, "BF16", info.input_row_bytes()? * rows as usize)
            } else {
                let mut wire = patterned_bytes(73, "U8", info.input_row_bytes()? * rows as usize);
                assert_eq!(info.input_dtype, 7);
                for row in wire.chunks_exact_mut(info.input_row_bytes()?) {
                    for byte in &mut row[..5120] {
                        *byte = (*byte & 0x8f) | 0x30;
                    }
                    row[5120..].fill(125);
                }
                wire
            };
            let input = upload(&library, &wire)?;
            let routing = upload(
                &library,
                &words((0..pairs).map(|i| ((i % 6 + 1) as f32 / 21.).to_bits() as i32)),
            )?;
            let logical = upload(
                &library,
                &words([383, 7, -1, 383, -1, 7].into_iter().cycle().take(pairs)),
            )?;
            let direct = DeviceAllocation::new(&library, pairs * 4, TEST)?;
            let physical = DeviceAllocation::new(&library, pairs * 4, TEST)?;
            let error = DeviceAllocation::new(&library, 4, TEST)?;
            let map = DeviceAllocation::new(&library, 384 * 4, TEST)?;
            let routes = SlotRoutes {
                logical: logical.buffer,
                map: map.buffer,
                physical: physical.buffer,
                error: error.buffer,
                slots: 2,
            };
            tensors[0] = input.buffer.ptr;
            tensors[1] = direct.buffer.ptr;
            tensors[2] = routing.buffer.ptr;
            let args = V41ExpertLaunchArgs::new(&info, tensors, rows, stream.raw)?;
            let route_bytes = 5120 * if nvfp4 { 2 } else { 4 };
            let out = CuteafdDeviceBuffer {
                ptr: tensors[41],
                bytes: pairs * route_bytes,
                device_id: 0,
                flags: 0,
            };
            let mut actual = vec![0; out.bytes];
            let mut reference = actual.clone();
            let update = |a: i32, b: i32| -> Result<()> {
                let mut ids = [-1i32; 384];
                ids[383] = a;
                ids[7] = b;
                library.copy_h2d(map.buffer, &words(ids))?;
                library.copy_h2d(
                    direct.buffer,
                    &words([a, b, -1, a, -1, b].into_iter().cycle().take(pairs)),
                )?;
                Ok(())
            };
            library.cuda_zero_bytes(error.buffer, 4)?;
            update(1, 0)?;
            // SAFETY: all inputs and scratch remain alive through replay and drain.
            let indexed = || unsafe {
                weights.launch_indexed_native(&kernel, &mapper, routes, tensors, rows, &stream)
            };
            let warm = indexed();
            stream.drain_or_abort("indexed warmup");
            warm?;
            // SAFETY: private test stream, all captured buffers outlive graph.
            unsafe {
                library.cuda_graph_begin_capture(stream.raw)?;
            }
            let record = indexed();
            // SAFETY: end even on failure, own graph through final completed replay.
            let graph = unsafe {
                GraphOwner::new(
                    &library,
                    0,
                    library.cuda_graph_end_capture_for_test(stream.raw)?,
                    (),
                )?
            };
            record?;
            let mut previous = None;
            for (a, b) in [(1, 0), (0, 1)] {
                update(a, b)?;
                // SAFETY: direct IDs are masked or in the two-slot allocation.
                let direct_result = unsafe { kernel.launch(&args) };
                stream.drain_or_abort("direct oracle");
                direct_result?;
                stream.copy_d2h(&mut reference, out)?;
                ensure!(reference.iter().any(|&v| v != 0), "empty direct output");
                ensure!(
                    reference[2 * route_bytes..3 * route_bytes]
                        .iter()
                        .all(|&v| v == 0),
                    "masked route"
                );
                if let Some(first) = previous.replace(reference.clone()) {
                    ensure!(first != reference, "slot exchange had no effect");
                }
                if nvfp4 {
                    ensure!(
                        reference
                            .chunks_exact(2)
                            .all(|v| u16::from_ne_bytes([v[0], v[1]]) & 0x7f80 != 0x7f80),
                        "nonfinite W4A4 result"
                    );
                }
                for replay in [false, true] {
                    library.copy_h2d(out, &vec![0xa5; out.bytes])?;
                    let result = if replay {
                        // SAFETY: captured owners retained, preceding launch drained.
                        unsafe { library.cuda_graph_launch(graph.raw, stream.raw) }
                    } else {
                        indexed()
                    };
                    stream.drain_or_abort("indexed test");
                    result?;
                    stream.copy_d2h(&mut actual, out)?;
                    ensure!(
                        actual == reference,
                        "{layer:?} rows={rows} replay={replay} map={a},{b}"
                    );
                    let mut status = [0; 4];
                    stream.copy_d2h(&mut status, error.buffer)?;
                    assert_eq!(status, [0; 4]);
                }
            }
            update(2, -1)?;
            // SAFETY: graph and buffers still live, preceding replay drained.
            let result = unsafe { library.cuda_graph_launch(graph.raw, stream.raw) };
            stream.drain_or_abort("invalid physical slot");
            result?;
            let mut status = [0; 4];
            stream.copy_d2h(&mut status, error.buffer)?;
            assert_eq!(u32::from_ne_bytes(status), 1);
            eprintln!("passed {layer:?} capacity {cap}, {rows} rows");
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA and CUTEAFD_NATIVE_LIB"]
fn staged_w4a4_tp_round_trip() -> Result<()> {
    use crate::shared::{
        experts::{
            cache::{
                nvfp4_repack::executor::{Nvfp4Card, Nvfp4Move, Nvfp4Pull},
                GpuCardRepackSpec, GpuRepackExecutor, RepackExecutor, RepackStartError,
            },
            pull_transport::{AreaLease, AreaMemory},
        },
        memory::device::Allocation,
    };
    use std::rc::Rc;
    struct TestArea<'a>(Allocation<'a>);
    impl AreaMemory for TestArea<'_> {
        fn buffer(&self) -> CuteafdDeviceBuffer {
            self.0.buffer
        }
    }
    // SAFETY: explicitly selected native artifact for V4.1.
    let library = unsafe {
        NativeLibrary::load_for_experts(
            std::env::var("CUTEAFD_NATIVE_LIB")?,
            ExpertGeometry::DEEPSEEK_V41,
        )?
    };
    library.cuda_set_device(0)?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = Stream::new(device)?;
    let runtime = tokio::runtime::Builder::new_current_thread().build()?;
    let read = |w: &ExpertWeights<'_>, slot| -> Result<Vec<u8>> {
        let mut image = Vec::new();
        for p in w.nvfp4_slot(device, slot)? {
            let start = image.len();
            image.resize(start + p.bytes, 0);
            stream.copy_d2h(&mut image[start..], p)?;
        }
        Ok(image)
    };
    let stage = |pull: &Nvfp4Pull, images: &[Vec<u8>]| -> Result<Allocation<'_>> {
        let mut bytes = vec![0; pull.staging_bytes()];
        for (rank, range) in pull.source_images() {
            bytes[range].copy_from_slice(&images[rank]);
        }
        let area = Allocation::new(device, bytes.len(), TEST)?;
        library.copy_h2d(area.buffer, &bytes)?;
        Ok(area)
    };
    let split = |images: &[Vec<u8>]| -> Result<Vec<Vec<u8>>> {
        (0..3)
            .map(|rank| {
                let target = ExpertLayer::BackboneSparkTp {
                    layer: 1,
                    world: 3,
                    rank,
                };
                let pull = Nvfp4Pull::for_test(target, images.len())?;
                let mut weights = compact_nvfp4(&library, target)?;
                runtime.block_on(pull.repack(&stream, &stage(&pull, images)?, &mut weights, 1))?;
                read(&weights, 1)
            })
            .collect()
    };
    let full = compact_nvfp4(&library, ExpertLayer::BackboneFull { layer: 1 })?;
    let original = read(&full, 0)?;
    let calibration = &original[original.len() - 16..];
    let sparks = split(std::slice::from_ref(&original))?;
    for image in &sparks {
        assert_eq!(&image[image.len() - 16..], calibration);
    }
    let mut cards = Vec::new();
    let mut requests = Vec::new();
    let mut owners = Vec::new();
    for rank in 0..2 {
        let target = ExpertLayer::BackboneTp2 { layer: 1, rank };
        let weights = Rc::new(compact_nvfp4(&library, target)?);
        let pull = Rc::new(Nvfp4Pull::for_test(target, 3)?);
        cards.push(GpuCardRepackSpec {
            device_id: 0,
            area: Some(AreaLease::without_transport(TestArea(stage(
                &pull, &sparks,
            )?))),
            dest_owners: vec![],
            targets: Nvfp4Card {
                layers: [(1, Rc::clone(&weights))].into(),
            },
        });
        requests.push(Nvfp4Move {
            pull,
            destination: 1,
        });
        owners.push(weights);
    }
    let untouched = [read(&owners[0], 0)?, read(&owners[1], 0)?];
    let mut executor = GpuRepackExecutor::new_nvfp4(&library, cards, 1)?;
    assert!(matches!(
        executor.start_repack(0, 0, &requests[1]),
        Err(RepackStartError::PreEnqueue(_))
    ));
    requests[0].destination = 2;
    assert!(matches!(
        executor.start_repack(0, 0, &requests[0]),
        Err(RepackStartError::PreEnqueue(_))
    ));
    requests[0].destination = 1;
    let fences = [0, 1].map(|rank| {
        executor
            .start_repack_on_card(rank, 0, 0, &requests[rank])
            .unwrap()
    });
    executor.drain_shutdown()?;
    for fence in fences {
        assert!(executor.poll_repack(fence)?);
    }
    for (weights, before) in owners.iter().zip(untouched) {
        ensure!(
            read(weights, 0)? == before,
            "neighboring NVFP4 slot overwritten"
        );
    }
    let images = [read(&owners[0], 1)?, read(&owners[1], 1)?];
    for image in &images {
        assert_eq!(&image[image.len() - 16..], calibration);
    }
    ensure!(
        split(&images)? == sparks,
        "NVFP4 TP3 -> TP2 -> TP3 bytes changed"
    );
    Ok(())
}
