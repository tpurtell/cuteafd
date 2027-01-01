use super::*;
use crate::shared::{
    experts::layer::{ExpertLoadBudget, RawScales},
    memory::{device::Device, DeviceAllocation, TEST},
};
use cuteafd_loader_io::formats::{fitq2::fixture::patterned_bytes, scale_codes::Rows};

const H: usize = 5120;
const I: usize = 2304;

#[test]
fn physical_rank_staging_and_checked_slot() -> Result<()> {
    for world in 3..=8 {
        for rank in 0..2 {
            let plan =
                Mxfp4RepackPlan::build(H, I, ExpertLayer::BackboneTp2 { layer: 1, rank }, world)?;
            let mut intervals: Vec<_> = plan.source_images().collect();
            intervals.sort_by_key(|(r, _)| *r);
            let mut offset = 0;
            for (r, image) in intervals {
                let g = V41BackboneTpGeometry::new(I, H, 1, world, r)?;
                let w = g.intermediate_size();
                let len = expert_planes(H, w, w).unwrap().iter().sum::<usize>();
                assert_eq!(image, offset..offset + len);
                offset += len;
            }
            assert_eq!(offset, plan.staging_bytes());
            let buffer = |addr: usize, bytes| CuteafdDeviceBuffer {
                ptr: std::ptr::without_provenance_mut(addr),
                bytes,
                device_id: 1,
                flags: 0,
            };
            let src = buffer(0x1000_0000, offset);
            let status = buffer(0x2000_0000, 4);
            let planes = std::array::from_fn(|i| {
                let stride = plan.dest.bytes[i];
                (buffer(0x3000_0000 + i * 0x1000_0000, stride * 2), stride)
            });
            let (inputs, dst) = plan.descriptors(1, src, planes, 1, status)?;
            assert_eq!(dst.first as usize, rank * I / 2);
            for (i, (b, stride)) in planes.iter().enumerate() {
                assert_eq!(dst.planes[i] as usize, b.ptr as usize + stride);
            }
            let mut cursor = rank * I / 2;
            for (input, (r, image)) in inputs.iter().zip(plan.source_images()) {
                let g = V41BackboneTpGeometry::new(I, H, 1, world, r)?;
                assert_eq!(input.first as usize, g.first_intermediate());
                assert_eq!(input.planes[0] as usize, src.ptr as usize + image.start);
                assert_eq!(cursor, (input.first as usize).max(rank * I / 2));
                cursor = (input.first + input.width) as usize;
            }
            assert!(cursor >= (rank + 1) * I / 2);
            assert!(plan.descriptors(0, src, planes, 1, status).is_err());
            assert!(plan.descriptors(1, src, planes, 2, status).is_err());
            assert!(plan.descriptors(1, src, planes, 0, src).is_err());
            assert!(plan
                .descriptors(1, buffer(0x1000_0000, offset - 1), planes, 0, status)
                .is_err());
            assert!(plan
                .descriptors(1, buffer(usize::MAX - 15, offset), planes, 0, status)
                .is_err());
        }
    }
    Ok(())
}

fn resident<'a>(
    library: &'a cuteafd_ffi::NativeLibrary,
    plan: &Mxfp4RepackPlan,
) -> Result<ExpertWeights<'a>> {
    let mut planes: Vec<crate::shared::experts::layer::ResidentPlane<'a>> = Vec::new();
    for bytes in plan.dest.bytes {
        planes.push(DeviceAllocation::new(library, bytes, TEST)?.into());
    }
    Ok(ExpertWeights {
        buffers: planes.try_into().ok().unwrap(),
        layer: plan.target,
        experts: 1,
        budget: ExpertLoadBudget {
            resident_bytes: plan.dest.bytes.iter().sum(),
            device_staging_bytes: 0,
            pinned_host_bytes: 0,
            read_scratch_bytes: 0,
        },
        nvfp4: None,
        format: ExpertFormat::Native,
        raw_scales: RawScales::none(),
    })
}

#[test]
#[ignore = "requires CUDA and CUTEAFD_NATIVE_LIB"]
fn gpu_rotated_spark_round_trip() -> Result<()> {
    // SAFETY: explicitly selected test artifact compiled for the V4.1 geometry.
    let library = unsafe {
        cuteafd_ffi::NativeLibrary::load_for_experts(
            std::env::var("CUTEAFD_NATIVE_LIB")?,
            cuteafd_core::ExpertGeometry::DEEPSEEK_V41,
        )?
    };
    library.cuda_set_device(0)?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = Stream::new(device)?;
    let mut status = Allocation::new(device, 4, TEST)?;
    let mut host = HostAllocation::new(&library, 4, TEST)?;
    let runtime = tokio::runtime::Builder::new_current_thread().build()?;
    let gather = Mxfp4RepackPlan::build(H, I, ExpertLayer::BackboneFull { layer: 1 }, 5)?;
    let mut full = patterned_bytes(73, "U8", gather.dest.bytes.iter().sum());
    let [w13, s13, w2, s2] = gather.dest.bytes;
    for (rows, columns, plane) in [
        (2 * I, H / 32, w13..w13 + s13),
        (H, I / 32, w13 + s13 + w2..w13 + s13 + w2 + s2),
    ] {
        let mut scales = patterned_bytes(91, "U8", rows * columns);
        for n in &mut scales {
            *n = 110 + (*n & 15);
        }
        Rows {
            tensor: "scale",
            bytes: &scales,
            rows,
            pitch: columns,
            columns,
            first_row: 0,
        }
        .pack(&mut full[plane], rows, 0)?;
    }
    let source = Allocation::new(device, full.len(), TEST)?;
    library.copy_h2d(source.buffer, &full)?;
    let mut staged = vec![0u8; gather.staging_bytes()];
    for (rank, image) in gather.source_images() {
        let split = Mxfp4RepackPlan::build(
            H,
            I,
            ExpertLayer::BackboneSparkTp {
                layer: 1,
                rank,
                world: 5,
            },
            1,
        )?;
        let mut spark = resident(&library, &split)?;
        runtime.block_on(split.repack(&stream, &source, &mut spark, 0, &mut status, &mut host))?;
        let mut at = image.start;
        for p in &spark.buffers {
            stream.copy_d2h(&mut staged[at..at + p.buffer.bytes], p.buffer)?;
            at += p.buffer.bytes;
        }
        assert_eq!(at, image.end);
    }
    let staging = Allocation::new(device, staged.len(), TEST)?;
    library.copy_h2d(staging.buffer, &staged)?;
    let mut restored = resident(&library, &gather)?;
    runtime.block_on(gather.repack(&stream, &staging, &mut restored, 0, &mut status, &mut host))?;
    let mut at = 0;
    for plane in &restored.buffers {
        let mut actual = vec![0; plane.buffer.bytes];
        stream.copy_d2h(&mut actual, plane.buffer)?;
        ensure!(
            actual == full[at..at + actual.len()],
            "MXFP4 mismatch at plane offset {at}"
        );
        at += actual.len();
    }
    let (_, image) = gather.source_images().next().unwrap();
    staged[image.end - H + 9] = 190;
    library.copy_h2d(staging.buffer, &staged)?;
    let failure = runtime
        .block_on(gather.repack(&stream, &staging, &mut restored, 0, &mut status, &mut host))
        .unwrap_err();
    assert!(failure.to_string().contains("FC2 row 9"), "{failure:#}");
    Ok(())
}
