use super::*;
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

fn apply(plan: Nvfp4RepackPlan, sources: &[Image]) -> Image {
    let mut dst = plan.destination.map(|n| vec![0; n]);
    for c in plan.copies {
        for row in 0..c.rows {
            let a = c.src + row * c.src_pitch;
            let b = c.dst + row * c.dst_pitch;
            dst[c.plane][b..b + c.bytes].copy_from_slice(&sources[c.rank][c.plane][a..a + c.bytes]);
        }
    }
    dst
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
    let alpha = x * scalar("up_proj.weight_scale_2")?;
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
    for n in [256, 512] {
        let cards: Vec<_> = (0..512)
            .step_by(n)
            .map(|i| {
                let plan = Nvfp4RepackPlan::new(2048, &[192, 128, 192], i..i + n).unwrap();
                let image = apply(plan, &sparks);
                assert!(image == expected(i..i + n));
                image
            })
            .collect();
        for (rank, r) in ranges.clone().into_iter().enumerate() {
            let inverse = Nvfp4RepackPlan::new(2048, &vec![n; cards.len()], r)?;
            assert!(apply(inverse, &cards) == sparks[rank]);
        }
    }
    Ok(())
}
