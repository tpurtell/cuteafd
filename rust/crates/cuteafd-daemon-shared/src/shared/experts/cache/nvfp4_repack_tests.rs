use super::*;
use crate::shared::memory::{cpu_stream_fixture, device::Stream};
use cuteafd_loader_io::formats::fitq2::fixture::patterned_bytes;
use std::os::unix::fs::FileExt;

#[test]
fn rejects_partial_atoms_gaps_and_overflow() {
    for (h, w, t) in [
        (128, 96, 0..64),
        (128, 128, 32..96),
        (128, 128, 0..96),
        (128, 128, 0..192),
        (64, 128, 0..128),
        (128, usize::MAX - 63, 0..64),
    ] {
        assert!(Nvfp4RepackPlan::new(h, &[w], t).is_err());
    }
}

type Image = [Vec<u8>; 8];

fn buffer(ptr: *mut u8, bytes: usize, device_id: i32) -> CuteafdDeviceBuffer {
    CuteafdDeviceBuffer {
        ptr: ptr.cast(),
        bytes,
        device_id,
        ..Default::default()
    }
}

fn inputs(image: &Image, device: i32) -> Nvfp4Planes {
    image
        .each_ref()
        .map(|p| buffer(p.as_ptr().cast_mut(), p.len(), device))
}

fn outputs(image: &mut Image, device: i32) -> Nvfp4Planes {
    image
        .each_mut()
        .map(|p| buffer(p.as_mut_ptr(), p.len(), device))
}

// The fixture's immediate D2D implementation checks the active CUDA ordinal.
fn apply(stream: &Stream<'_>, plan: Nvfp4RepackPlan, sources: &[Image]) -> Result<Image> {
    let device = stream.device;
    let mut dst = plan.destination.map(|n| vec![0; n]);
    let mut ranks = vec![None; sources.len()];
    for c in &plan.copies {
        ranks[c.rank] = Some(inputs(&sources[c.rank], device.id));
    }
    device.library.cuda_set_device(1 - device.id)?;
    // SAFETY: the CPU fixture copies synchronously into disjoint live Vecs.
    unsafe {
        plan.enqueue(
            device.library,
            &ranks,
            outputs(&mut dst, device.id),
            stream.raw,
        )?;
    }
    assert_eq!(device.library.cuda_get_device()?, 1 - device.id);
    Ok(dst)
}

#[test]
fn enqueue_roundtrip_and_reject_before_copy() -> Result<()> {
    let (_dir, fixture) = cpu_stream_fixture()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    let streams = [
        Stream::new(Device {
            library: &library,
            id: 0,
        })?,
        Stream::new(Device {
            library: &library,
            id: 1,
        })?,
    ];
    let sizes = sizes(256, 512)?;
    let original: Image = std::array::from_fn(|i| patterned_bytes(i as u64, "U8", sizes[i]));
    let single = std::slice::from_ref(&original);
    let full = Nvfp4RepackPlan::new(256, &[512], 0..512)?;
    assert!(full.copies.iter().all(|c| c.rows == 1));
    assert!(apply(&streams[0], full, single)? == original);
    let ranges = [0..192, 192..320, 320..512];
    let sparks: Vec<_> = ranges
        .clone()
        .into_iter()
        .map(|r| apply(&streams[0], Nvfp4RepackPlan::new(256, &[512], r)?, single))
        .collect::<Result<_>>()?;
    let forward = |r| Nvfp4RepackPlan::new(256, &[192, 128, 192], r);
    let cards = [
        apply(&streams[0], forward(0..256)?, &sparks)?,
        apply(&streams[1], forward(256..512)?, &sparks)?,
    ];
    for (rank, r) in ranges.into_iter().enumerate() {
        assert!(
            apply(
                &streams[rank % 2],
                Nvfp4RepackPlan::new(256, &[256, 256], r)?,
                &cards
            )? == sparks[rank]
        );
    }
    let plan = forward(0..256)?;
    let sources = [
        Some(inputs(&sparks[0], 0)),
        Some(inputs(&sparks[1], 0)),
        None,
    ];
    let mut image = plan.destination.map(|n| vec![0; n]);
    let dst = outputs(&mut image, 0);
    let reject = |src: &[Option<Nvfp4Planes>], out: Nvfp4Planes| -> Result<()> {
        let before = fixture.events()?;
        // SAFETY: the CPU fixture uses live Vecs. Malformed descriptors
        // must be rejected before any native call.
        assert!(unsafe { plan.enqueue(&library, src, out, streams[0].raw) }.is_err());
        assert_eq!(fixture.events()?, before);
        Ok(())
    };
    reject(&sources[..2], dst)?;
    reject(&[sources[0], None, None], dst)?;
    let mut invalid = dst;
    invalid[7].ptr = invalid[0].ptr.wrapping_byte_add(1);
    reject(&sources, invalid)?;
    let mut negative = dst;
    for p in &mut negative {
        p.device_id = -1;
    }
    reject(&sources, negative)?;
    for bad in [
        CuteafdDeviceBuffer {
            ptr: std::ptr::null_mut(),
            ..dst[7]
        },
        CuteafdDeviceBuffer { bytes: 3, ..dst[7] },
        CuteafdDeviceBuffer {
            device_id: 1,
            ..dst[7]
        },
        CuteafdDeviceBuffer {
            ptr: usize::MAX as *mut c_void,
            ..dst[7]
        },
        dst[7],
    ] {
        let mut src = sources;
        src[1].as_mut().unwrap()[7] = bad;
        reject(&src, dst)?;
    }
    Ok(())
}

#[test]
fn covers_every_destination_byte_once() {
    for widths in [&[64, 192, 256][..], &[192, 192, 128], &[256, 256], &[512]] {
        let mut start = 0;
        for &n in widths {
            let plan = Nvfp4RepackPlan::new(128, &[192, 128, 192], start..start + n).unwrap();
            let mut touches = plan.destination.map(|n| vec![false; n]);
            for c in plan.copies {
                assert!(
                    c.src + (c.rows - 1) * c.src_pitch + c.bytes <= plan.sources[c.rank][c.plane]
                );
                for row in 0..c.rows {
                    let off = c.dst + row * c.dst_pitch;
                    let region = &mut touches[c.plane][off..off + c.bytes];
                    assert!(!region.contains(&true));
                    region.fill(true);
                }
            }
            assert!(touches.iter().all(|p| !p.contains(&false)));
            start += n;
        }
    }
}

fn swizzle(plane: &[u8], cols: usize) -> Vec<u8> {
    let mut out = vec![0; plane.len()];
    for (i, &v) in plane.iter().enumerate() {
        let (r, j) = (i / cols, i % cols);
        let off =
            (r / 128) * (cols * 128) + (j / 4) * 512 + (r % 32) * 16 + ((r / 32) % 4) * 4 + j % 4;
        out[off] = v;
    }
    out
}

#[test]
#[ignore = "NVFP4_SHARD points to nvidia/Qwen3.6-35B-A3B-NVFP4 shard 1"]
fn modelopt_roundtrip() -> Result<()> {
    let path = std::path::PathBuf::from(std::env::var("NVFP4_SHARD")?);
    let meta = cuteafd_loader_io::read_safetensors_metadata(&path)?;
    let file = std::fs::File::open(path)?;
    let read = |name: &str| -> Result<Vec<u8>> {
        let name = format!("model.language_model.layers.0.mlp.experts.0.{name}");
        let m = meta.iter().find(|m| m.name == name).context(name)?;
        let mut bytes = vec![0; m.byte_length as usize];
        file.read_exact_at(&mut bytes, m.byte_offset)?;
        Ok(bytes)
    };
    let scalar =
        |name: &str| -> Result<f32> { Ok(f32::from_le_bytes(read(name)?.try_into().unwrap())) };
    let up = read("up_proj.weight")?;
    let gate = read("gate_proj.weight")?;
    let down = read("down_proj.weight")?;
    let su = read("up_proj.weight_scale")?;
    let sg = read("gate_proj.weight_scale")?;
    let sd = read("down_proj.weight_scale")?;
    let x = scalar("up_proj.input_scale")?;
    let y = scalar("down_proj.input_scale")?;
    assert_eq!(x.to_bits(), scalar("gate_proj.input_scale")?.to_bits());
    let up_scale = scalar("up_proj.weight_scale_2")?;
    assert_eq!(
        up_scale.to_bits(),
        scalar("gate_proj.weight_scale_2")?.to_bits()
    );
    let alpha = x * up_scale;
    let beta = y * scalar("down_proj.weight_scale_2")?;
    // Independent checkpoint slice followed by the native scale swizzle.
    let expected = |r: Range<usize>| -> Image {
        let rows = |p: &[u8], stride: usize| p[r.start * stride..r.end * stride].to_vec();
        let cols = |p: &[u8], div: usize| {
            p.chunks_exact(512 / div)
                .flat_map(|row| row[r.start / div..r.end / div].iter().copied())
                .collect::<Vec<_>>()
        };
        [
            [rows(&up, 1024), rows(&gate, 1024)].concat(),
            swizzle(&[rows(&su, 128), rows(&sg, 128)].concat(), 128),
            cols(&down, 2),
            swizzle(&cols(&sd, 16), r.len() / 16),
            alpha.to_le_bytes().to_vec(),
            beta.to_le_bytes().to_vec(),
            x.recip().to_le_bytes().to_vec(),
            y.recip().to_le_bytes().to_vec(),
        ]
    };
    let ranges = [0..192, 192..320, 320..512];
    let sparks = ranges.clone().map(expected);
    let (_dir, fixture) = cpu_stream_fixture()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    let stream = Stream::new(Device {
        library: &library,
        id: 1,
    })?;
    for n in [256, 512] {
        let cards: Vec<_> = (0..512)
            .step_by(n)
            .map(|i| {
                let plan = Nvfp4RepackPlan::new(2048, &[192, 128, 192], i..i + n).unwrap();
                let image = apply(&stream, plan, &sparks).unwrap();
                assert!(image == expected(i..i + n));
                image
            })
            .collect();
        for (rank, r) in ranges.clone().into_iter().enumerate() {
            let inverse = Nvfp4RepackPlan::new(2048, &vec![n; cards.len()], r)?;
            assert!(apply(&stream, inverse, &cards)? == sparks[rank]);
        }
    }
    Ok(())
}
