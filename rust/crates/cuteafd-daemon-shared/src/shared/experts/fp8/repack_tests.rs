use super::*;

use crate::shared::{
    experts::weight_layout,
    memory::{device::Device, DeviceAllocation, TEST},
};
use cuteafd_loader_placement::serving_capacity::fp8_expert_regions;

use cuteafd_core::ExpertActivation;
use cuteafd_loader_io::RoutedExpertShape;
use cuteafd_loader_placement::plan::testing::{fp8, mxfp4, write_snapshot, Tensor};
use std::{fs::File, os::unix::fs::FileExt, path::Path};

const SPARKS: Layout = Layout {
    world: 3,
    slicing: Slicing::Padded,
};
const CARDS: Layout = Layout {
    world: 2,
    slicing: Slicing::Blocks(128),
};

fn fixture_headers(
    activation: ExpertActivation,
    intermediate: usize,
    hidden: usize,
    projection: impl Fn(&str, usize, usize) -> Vec<Tensor>,
) -> (RoutedExpertShape, Vec<Tensor>) {
    let shape = RoutedExpertShape {
        layers: 2,
        first_layer: 1,
        experts: 8,
        topk: 2,
        hidden,
        intermediate,
        draft_stages: 0,
        draft_experts: 0,
        activation,
    };
    let mut headers = vec![];
    for e in 0..shape.experts {
        for (p, rows, cols) in [
            ("gate", intermediate, hidden),
            ("up", intermediate, hidden),
            ("down", hidden, intermediate),
        ] {
            if p == "gate" && !activation.is_gated() {
                continue;
            }
            headers.extend(projection(
                &format!("model.layers.1.mlp.experts.{e}.{p}_proj"),
                rows,
                cols,
            ));
        }
    }
    (shape, headers)
}

// Make both axes of every scale grid nontrivial. Values differ across
// projections, experts and block coordinates, including neighboring columns.
fn fixture(
    root: &Path,
    activation: ExpertActivation,
    intermediate: usize,
) -> Result<Fp8ExpertTensors> {
    let (shape, headers) = fixture_headers(activation, intermediate, 256, |name, n, k| {
        fp8(name, n, k, None)
    });
    write_snapshot(
        root,
        &serde_json::json!({"model_type":"unknown_fp8"}),
        &headers,
        None,
    );
    let view = Fp8ExpertTensors::read(root, shape)?.for_layer(1)?;
    for (index, (name, dtype, _)) in headers.iter().enumerate() {
        let (src, _) = view.push_source(name)?;
        let bytes: Vec<u8> = if *dtype == "F32" {
            (0..src.bytes / 4)
                .flat_map(|i| (1.0 + index as f32 + i as f32 / 32.0).to_le_bytes())
                .collect()
        } else {
            (0..src.bytes)
                .map(|i| ((i + (i / 128) * 13 + index as u64 * 7) % 251) as u8)
                .collect()
        };
        File::options()
            .write(true)
            .open(src.path)?
            .write_all_at(&bytes, src.offset)?;
    }
    Ok(view)
}

#[test]
fn reject_wrong_ownership_and_invalid_geometry() -> Result<()> {
    let root = tempfile::tempdir()?;
    let view = fixture(root.path(), ExpertActivation::SiluUnclamped, 640)?;
    let card = Endpoint::Card(0);
    assert!(RepackPlan::new(&view.for_coordinator(), 1, SPARKS, CARDS, card).is_err());
    for world in [0, 6, cuteafd_core::MAX_SPARK_WORLD + 1] {
        assert!(RepackPlan::new(&view, 1, Layout { world, ..SPARKS }, CARDS, card).is_err());
    }
    for world in [0, 3] {
        assert!(RepackPlan::new(&view, 1, SPARKS, Layout { world, ..CARDS }, card).is_err());
    }
    for endpoint in [Endpoint::Spark(3), Endpoint::Card(2)] {
        assert!(RepackPlan::new(&view, 1, SPARKS, CARDS, endpoint).is_err());
    }
    for block in [0, 64] {
        let layout = Layout {
            slicing: Slicing::Blocks(block),
            ..SPARKS
        };
        for endpoint in [Endpoint::Spark(0), card] {
            assert!(RepackPlan::new(&view, 1, layout, CARDS, endpoint).is_err());
            let cards = Layout {
                slicing: layout.slicing,
                ..CARDS
            };
            assert!(RepackPlan::new(&view, 1, SPARKS, cards, endpoint).is_err());
        }
    }
    Ok(())
}

#[test]
fn reject_invalid_checkpoint_metadata_before_planning() -> Result<()> {
    let rejected =
        |(shape, headers): (RoutedExpertShape, Vec<Tensor>), reason: &str| -> Result<()> {
            let root = tempfile::tempdir()?;
            write_snapshot(
                root.path(),
                &serde_json::json!({"model_type":"unknown_fp8"}),
                &headers,
                None,
            );
            // read() checks expert zero. Leave the remaining experts to the planner.
            let catalog = Fp8ExpertTensors::read(root.path(), shape)?;
            let error = RepackPlan::new(&catalog, 1, SPARKS, CARDS, Endpoint::Card(0))
                .err()
                .expect("invalid metadata accepted");
            assert!(format!("{error:#}").contains(reason), "{error:#}");
            Ok(())
        };
    let activation = ExpertActivation::SiluUnclamped;
    rejected(
        fixture_headers(activation, 640, 192, |name, n, k| fp8(name, n, k, None)),
        "invalid FP8 matrix size",
    )?;
    rejected(
        fixture_headers(activation, 640, 256, mxfp4),
        "expected native FP8 block128",
    )?;
    rejected(
        fixture_headers(activation, 640, 256, |name, n, k| {
            fp8(
                name,
                n,
                k,
                name.ends_with("experts.7.down_proj").then_some(1),
            )
        }),
        "experts.7.down_proj.weight_scale_inv",
    )?;
    Ok(())
}

// Damage only buffer descriptors and check the same preflight as enqueue,
// without passing invalid storage to the native library.
fn reject_invalid_planes(
    plan: &RepackPlan,
    layer: &mut Fp8Layer<'_>,
    staging: CuteafdDeviceBuffer,
) {
    let rejected = |layer: &Fp8Layer<'_>| assert!(plan.slot_planes(layer, 0, staging).is_err());
    layer.layer += 1;
    rejected(layer);
    layer.layer -= 1;
    layer.slice.first += 128;
    rejected(layer);
    layer.slice.first -= 128;
    let last = layer.regions.pop().unwrap();
    rejected(layer);
    layer.regions.push(None);
    rejected(layer);
    *layer.regions.last_mut().unwrap() = last;
    let original = layer.regions[1].as_ref().unwrap().buffer;
    assert!(plan
        .slot_planes(
            layer,
            0,
            CuteafdDeviceBuffer {
                ptr: std::ptr::null_mut(),
                ..staging
            }
        )
        .is_err());
    layer.regions[1].as_mut().unwrap().buffer.ptr = std::ptr::null_mut();
    let null_plane = plan.slot_planes(layer, 0, staging);
    layer.regions[1].as_mut().unwrap().buffer = original;
    assert!(null_plane.is_err());
    layer.regions[1].as_mut().unwrap().buffer.bytes -= plan.strides[1];
    rejected(layer);
    layer.regions[1].as_mut().unwrap().buffer = original;
    layer.regions[1].as_mut().unwrap().buffer.device_id += 1;
    rejected(layer);
    for region in layer.regions.iter_mut().flatten() {
        region.buffer.device_id = -1;
    }
    assert!(plan
        .slot_planes(
            layer,
            0,
            CuteafdDeviceBuffer {
                device_id: -1,
                ..staging
            }
        )
        .is_err());
    for region in layer.regions.iter_mut().flatten() {
        region.buffer.device_id = staging.device_id;
    }
    assert!(plan.slot_planes(layer, 0, staging).is_ok());
}

// The native lifetime fixture executes production DMA calls synchronously
// on host memory. Compare the entire arena against the checkpoint loader,
// changing only slot 5 to the independently loaded image of expert 7.
fn exchange(
    device: Device<'_>,
    view: &Fp8ExpertTensors,
    layout: Layout,
    rank: usize,
    plan: &RepackPlan,
    incoming: Option<&[u8]>,
) -> Result<Vec<u8>> {
    let lib = device.library;
    device.run(|| {
        let regions = fp8_expert_regions(view, &[1], layout.world, rank, layout.slicing)?;
        let arena = weight_layout::arena(device, "fp8", regions)?;
        let mut layer =
            Fp8Layer::load_into(lib, view, 1, layout.world, rank, layout.slicing, &arena)?;
        let storage = DeviceAllocation::new(lib, plan.staging_bytes(), TEST)?;
        let staging = storage.buffer;
        if incoming.is_none() && rank == 0 {
            reject_invalid_planes(plan, &mut layer, staging);
        }
        let submit = |slot, buffer, direction| {
            // SAFETY: immediate fixture copies on this device, disjoint
            // live arena and staging. Invalid extents must fail preflight.
            unsafe { plan.enqueue(lib, &layer, slot, buffer, direction, std::ptr::null_mut()) }
        };
        assert!(submit(view.shape().experts, staging, Direction::Pack).is_err());
        assert!(submit(
            7,
            CuteafdDeviceBuffer {
                bytes: staging.bytes - 1,
                ..staging
            },
            Direction::Pack
        )
        .is_err());
        if let Some(wire) = incoming {
            let mut expected = vec![];
            for (region, &stride) in layer.planes().zip(&plan.strides) {
                let buffer = region.unwrap();
                let mut bytes = vec![0; buffer.bytes];
                lib.copy_d2h_quiescent(&mut bytes, buffer)?;
                bytes.copy_within(7 * stride..8 * stride, 5 * stride);
                expected.push(bytes);
                // Poison the whole target including its zero-padding.
                lib.copy_h2d(
                    crate::shared::memory::slice_buf(buffer, 5 * stride, stride)?,
                    &vec![0xdd; stride],
                )?;
            }
            lib.copy_h2d(staging, wire)?;
            submit(5, staging, Direction::Unpack)?;
            for (region, wanted) in layer.planes().zip(expected) {
                let mut actual = vec![0; wanted.len()];
                lib.copy_d2h_quiescent(&mut actual, region.unwrap())?;
                assert!(
                    actual == wanted,
                    "rank {rank} unpack differs from mounted plane"
                );
            }
        }
        if incoming.is_none() && layer.slice.width < layer.slice.stored_width {
            // Poison padding using the loader's own windows, independently
            // of the repack rectangles. No poisoned bytes may reach a peer.
            let mut planes = layer.planes();
            for &p in view.projections() {
                for window in view.projection_slices(p, layout.world, rank, layout.slicing)? {
                    let plane = planes.next().unwrap().unwrap();
                    let stride = window.destination_bytes;
                    let slot = crate::shared::memory::slice_buf(plane, 7 * stride, stride)?;
                    let mut data = vec![0; stride];
                    lib.copy_d2h_quiescent(&mut data, slot)?;
                    for row in data
                        .chunks_exact_mut(window.destination_pitch)
                        .take(window.rows)
                    {
                        row[window.width..].fill(0xfc);
                    }
                    data[window.rows * window.destination_pitch..].fill(0xfc);
                    lib.copy_h2d(slot, &data)?;
                }
            }
        }
        let mut wire = vec![0xee; plan.staging_bytes()];
        lib.copy_h2d(staging, &wire)?;
        submit(
            if incoming.is_some() { 5 } else { 7 },
            staging,
            Direction::Pack,
        )?;
        lib.copy_d2h_quiescent(&mut wire, staging)?;
        Ok(wire)
    })
}

#[test]
fn native_tp_dma_round_trip_matches_checkpoint_loader() -> Result<()> {
    let native = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = native.load()?;
    native.immediate_copies(&library)?;
    let device = Device {
        library: &library,
        id: 1,
    };
    round_trip(device, ExpertActivation::SiluUnclamped, CARDS)?;
    round_trip(
        device,
        ExpertActivation::Relu2,
        Layout { world: 1, ..CARDS },
    )
}

fn round_trip(device: Device<'_>, activation: ExpertActivation, cards: Layout) -> Result<()> {
    let root = tempfile::tempdir()?;
    let tensors = fixture(root.path(), activation, 1024)?;
    let sparks = SPARKS;
    assert!(RepackPlan::new(
        &tensors.for_coordinator(),
        1,
        sparks,
        cards,
        Endpoint::Card(0)
    )
    .is_err());
    assert!(RepackPlan::new(&tensors, 2, sparks, cards, Endpoint::Spark(0)).is_err());
    let mut senders = vec![];
    for rank in 0..sparks.world {
        let plan = RepackPlan::new(&tensors, 1, sparks, cards, Endpoint::Spark(rank))?;
        assert_eq!(plan.strides.len(), activation.projection_count() * 2);
        let wire = exchange(device, &tensors, sparks, rank, &plan, None)?;
        senders.push((plan, wire));
    }
    assert!(senders
        .iter()
        .any(|(p, _)| p.slice.width < p.slice.stored_width));
    assert!(senders
        .iter()
        .any(|(p, _)| p.peer_segments().iter().all(|s| !s.is_empty())));
    let mut returns: Vec<_> = senders.iter().map(|(_, w)| vec![0xef; w.len()]).collect();
    for rank in 0..cards.world {
        let plan = RepackPlan::new(&tensors, 1, sparks, cards, Endpoint::Card(rank))?;
        let mut wire = vec![0xcd; plan.staging_bytes()];
        for (peer, (spark, data)) in senders.iter().enumerate() {
            wire[plan.segments[peer].clone()].copy_from_slice(&data[spark.segments[rank].clone()]);
        }
        let wire = exchange(
            device,
            &tensors.for_coordinator(),
            cards,
            rank,
            &plan,
            Some(&wire),
        )?;
        for (peer, (spark, _)) in senders.iter().enumerate() {
            returns[peer][spark.segments[rank].clone()]
                .copy_from_slice(&wire[plan.segments[peer].clone()]);
        }
    }
    for (rank, (plan, _)) in senders.iter().enumerate() {
        let packed = exchange(device, &tensors, sparks, rank, plan, Some(&returns[rank]))?;
        assert!(packed == senders[rank].1);
    }
    Ok(())
}

#[test]
fn card_executor_rejects_before_enqueue_and_fences_each_shard() -> Result<()> {
    use crate::shared::experts::{
        cache::{GpuCardRepackSpec, GpuRepackExecutor, RepackExecutor, RepackStartError},
        pull_transport::{AreaLease, AreaMemory},
    };
    use std::rc::Rc;
    struct Area<'a>(DeviceAllocation<'a>);
    impl AreaMemory for Area<'_> {
        fn buffer(&self) -> CuteafdDeviceBuffer {
            self.0.buffer
        }
    }

    let native = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = native.load()?;
    native.immediate_copies(&library)?;
    let root = tempfile::tempdir()?;
    let tensors = fixture(root.path(), ExpertActivation::SiluUnclamped, 1024)?;
    let view = tensors.for_coordinator();
    let mut targets = vec![];
    for rank in 0..CARDS.world {
        let device = Device {
            library: &library,
            id: rank as i32,
        };
        let _current = device.enter()?;
        let plan = Rc::new(RepackPlan::new(
            &tensors,
            1,
            SPARKS,
            CARDS,
            Endpoint::Card(rank),
        )?);
        let regions = fp8_expert_regions(&view, &[1], CARDS.world, rank, CARDS.slicing)?;
        let arena = weight_layout::arena(device, "fp8", regions)?;
        let layer = Rc::new(Fp8Layer::load_into(
            &library,
            &view,
            1,
            CARDS.world,
            rank,
            CARDS.slicing,
            &arena,
        )?);
        let area = AreaLease::without_transport(Area(DeviceAllocation::new(
            &library,
            2 * plan.staging_bytes(),
            TEST,
        )?));
        let staging = crate::shared::memory::slice_buf(
            area.buffer(),
            plan.staging_bytes(),
            plan.staging_bytes(),
        )?;
        // SAFETY: immediate fixture DMA between disjoint live allocations.
        unsafe {
            plan.enqueue(
                &library,
                &layer,
                7,
                staging,
                Direction::Pack,
                std::ptr::null_mut(),
            )?
        };
        targets.push((layer, plan, area));
    }
    struct AreaView(CuteafdDeviceBuffer);
    impl AreaMemory for AreaView {
        fn buffer(&self) -> CuteafdDeviceBuffer {
            self.0
        }
    }
    let build = |slots, override_area: Option<CuteafdDeviceBuffer>| {
        let specs = targets
            .iter()
            .enumerate()
            .map(|(rank, (layer, plan, area))| {
                let target = Fp8Target {
                    layer: layer.clone(),
                    plan: plan.clone(),
                    slots,
                };
                GpuCardRepackSpec {
                    device_id: rank as i32,
                    area: Some(match (rank, override_area) {
                        (1, Some(buffer)) => AreaLease::without_transport(AreaView(buffer)),
                        _ => area.clone(),
                    }),
                    dest_owners: vec![],
                    targets: Fp8Card {
                        layers: [(1, target)].into(),
                    },
                }
            })
            .collect();
        GpuRepackExecutor::new_fp8(&library, specs, 2)
    };
    assert!(build(4, None).is_err());
    // Only the last byte of the last slot aliases. No DMA uses these descriptors.
    for plane in targets[1].0.planes().flatten() {
        let alias = CuteafdDeviceBuffer {
            ptr: plane.ptr.wrapping_byte_add(plane.bytes - 1),
            bytes: 1,
            ..plane
        };
        let error = build(8, Some(alias)).err().expect("accepted alias");
        assert!(
            error.to_string().contains("overlaps target plane"),
            "{error}"
        );
    }
    let mut overflow = targets[1].2.buffer();
    overflow.bytes = usize::MAX;
    let error = build(8, Some(overflow))
        .err()
        .expect("accepted address overflow");
    assert!(error.to_string().contains("address overflow"), "{error}");
    let mut executor = build(8, None)?;
    let mut fences = vec![];
    for (rank, (_, plan, _)) in targets.iter().enumerate() {
        let offset = plan.staging_bytes() as u64;
        let mut start = |plan, destination| {
            executor.start_repack_on_card(rank, 1, offset, &Fp8Move { plan, destination })
        };
        let alternate = |sparks, cards, endpoint| {
            RepackPlan::new(&tensors, 1, sparks, cards, endpoint).map(Rc::new)
        };
        let one = Layout { world: 1, ..CARDS };
        for invalid in [
            targets[1 - rank].1.clone(),
            alternate(SPARKS, one, Endpoint::Card(0))?,
            alternate(SPARKS, CARDS, Endpoint::Spark(rank))?,
            alternate(one, CARDS, Endpoint::Card(rank))?,
        ] {
            assert!(matches!(
                start(invalid, 5),
                Err(RepackStartError::PreEnqueue(_))
            ));
        }
        assert!(matches!(
            start(plan.clone(), 8),
            Err(RepackStartError::PreEnqueue(_))
        ));
        native.hold_device_events(&library, rank as i32, true)?;
        let fence = start(plan.clone(), 5).unwrap();
        assert!(matches!(
            start(plan.clone(), 6),
            Err(RepackStartError::PreEnqueue(_))
        ));
        assert!(!executor.poll_repack(fence)?);
        fences.push(fence);
    }
    for (rank, (layer, plan, _)) in targets.iter().enumerate().rev() {
        let _current = Device {
            library: &library,
            id: rank as i32,
        }
        .enter()?;
        native.hold_device_events(&library, rank as i32, false)?;
        assert!(executor.poll_repack(fences[rank])?);
        if rank == 1 {
            assert!(!executor.poll_repack(fences[0])?);
        }
        for (region, &stride) in layer.planes().zip(&plan.strides) {
            let mut bytes = vec![0; stride * 8];
            library.copy_d2h_quiescent(&mut bytes, region.unwrap())?;
            assert!(bytes[5 * stride..6 * stride] == bytes[7 * stride..]);
            assert!(bytes[6 * stride..7 * stride] != bytes[7 * stride..]);
        }
        let next = executor
            .start_repack_on_card(
                rank,
                1,
                plan.staging_bytes() as u64,
                &Fp8Move {
                    plan: plan.clone(),
                    destination: 6,
                },
            )
            .unwrap();
        assert!(executor.poll_repack(next)?);
    }
    executor.drain_shutdown()
}
