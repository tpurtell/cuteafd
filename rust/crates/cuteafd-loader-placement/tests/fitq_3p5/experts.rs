//! Real expert checks. The packages have no full reference matrices, so
//! distinguish local arithmetic cross-checks from the encoder's golden tiles.
#[path = "views.rs"]
mod views;

use super::reference::{self, K0};
use anyhow::Result;
use cuteafd_loader_io::{
    SafetensorsTensorMetadata as Tensor,
    formats::exl3_storage::fitq_package::{check_payloads, checked_map},
    read_safetensors_metadata,
};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::PathBuf,
};

fn read(file: &mut File, tensor: &Tensor) -> Result<Vec<u8>> {
    file.seek(SeekFrom::Start(tensor.byte_offset))?;
    let mut data = vec![0; usize::try_from(tensor.byte_length)?];
    file.read_exact(&mut data)?;
    Ok(data)
}

// Alternate §3.6 extraction uses adjacent words and packed nibble sums.
// Walk row-major with the inverse §3.1 permutation, independent of codes().
fn check_flat(raw: &[u8], scales: &[f32], wr: &[f32]) {
    let columns = scales.len() / 16;
    assert_eq!(raw.len(), wr.len() / 256 * 112);
    for (idx, tile) in raw.chunks_exact(112).enumerate() {
        let (c, f) = reference::streams(tile.try_into().unwrap());
        for row in 0..16 {
            for col in 0..16 {
                let p = 32 * (col % 8) + 4 * (row & 6) + 4 * (col / 8) + 2 * (row / 8) + row % 2;
                let t = p / 4;
                let e = 6 * (t + 1);
                let w = (e - 1) / 32;
                let window = (u64::from(c[(w + 11) % 12]) << 32) | u64::from(c[w]);
                let x = ((window >> (32 * (w + 1) - e)) as u32) & 0xffffff;
                let a = x.wrapping_mul(K0[t % 4]);
                let q = (a & 0x0f0f0f0f)
                    + ((a >> 4) & 0x0f0f0f0f)
                    + 4 * ((f[t / 4] >> (2 * (t % 4))) & 0x03030303);
                let out = 16 * (idx % columns) + col;
                let value = (f32::from(q.to_le_bytes()[p % 4]) - 21.)
                    * f32::from_bits(0x3e14f4b8)
                    * scales[out];
                assert_eq!(
                    value.to_bits(),
                    wr[(16 * (idx / columns) + row) * scales.len() + out].to_bits()
                );
            }
        }
    }
}

// Direct Sylvester matrix entries, without reusing butterfly operations.
// Compare both sides of a 128-row slice boundary and the last input row.
fn check_rotation(wr: &[f32], suh: &[f32], svh: &[f32], rin: usize) -> f64 {
    let (n, m) = (suh.len(), svh.len());
    let mut actual = wr.to_vec();
    reference::rotate(&mut actual, suh, svh, rin, 128);
    assert!(actual.iter().all(|v| v.is_finite()));
    if n != 128 {
        // Gate/up use the whole input. Down uses four independent slices.
        let mut wrong = wr.to_vec();
        reference::rotate(&mut wrong, suh, svh, if rin == 128 { n } else { 128 }, 128);
        assert!(wrong.iter().zip(&actual).any(|(a, b)| (a - b).abs() > 1e-5));
    }
    let mut max_error = 0f64;
    for (block, group) in svh.chunks_exact(128).enumerate() {
        let col = block * 128 + group.iter().rposition(|&x| x != 0.).unwrap();
        let rows: &[usize] = if n == 128 {
            &[0, 127]
        } else {
            &[0, 127, 128, n - 1]
        };
        for &row in rows {
            let mut sum = 0f64;
            let first = row / rin * rin;
            for i in first..first + rin {
                for j in 0..128 {
                    let odd = (((i - first) & (row - first)).count_ones() + (j & col).count_ones())
                        % 2
                        == 1;
                    let x = f64::from(wr[i * m + block * 128 + j]);
                    sum += if odd { -x } else { x };
                }
            }
            let expected =
                sum / ((rin * 128) as f64).sqrt() * f64::from(suh[row]) * f64::from(svh[col]);
            let error = (f64::from(actual[row * m + col]) - expected).abs();
            assert!(
                error <= 1e-5 * (1. + expected.abs()),
                "{row},{col} error {error}"
            );
            max_error = max_error.max(error);
        }
    }
    max_error
}

// A second extraction for the released 2.5 code. Read adjacent words
// and compute one byte at a time using the inverse layout permutation.
fn check_q325(raw: &[u8], scales: &[f32], wr: &[f32]) {
    let columns = scales.len() / 16;
    for (index, tile) in raw.chunks_exact(80).enumerate() {
        let word = |w: usize| {
            u64::from(u32::from_le_bytes(
                tile[4 * w..4 * w + 4].try_into().unwrap(),
            ))
        };
        for r in 0..16 {
            for c in 0..16 {
                let p = 32 * (c % 8) + 4 * (r & 6) + 4 * (c / 8) + 2 * (r / 8) + r % 2;
                let end = 10 * (p / 4 + 1);
                let w = (end - 1) / 32;
                let x = (((word((w + 19) % 20) << 32) | word(w)) >> (32 * (w + 1) - end)) as u32;
                let lane = |k| x.wrapping_mul(k).to_le_bytes()[p % 4];
                let a = lane(K0[p / 4 % 4]);
                let b = lane(reference::K1[p / 4 % 4]);
                let q = (a & 15) + (a >> 4) + (b & 15);
                let out = (index % columns) * 16 + c;
                let value = (f32::from(q) - 22.5) * f32::from_bits(0x3e05617a) * scales[out];
                assert_eq!(
                    value.to_bits(),
                    wr[(index / columns * 16 + r) * scales.len() + out].to_bits()
                );
            }
        }
    }
}

fn projection(
    file: &mut File,
    headers: &BTreeMap<&str, &Tensor>,
    stem: &str,
    code: i32,
    (n, m, rin): (usize, usize, usize),
) -> Result<f64> {
    let field = |suffix: &str| headers[format!("{stem}.{suffix}").as_str()];
    let marker = i32::from_le_bytes(read(file, field("fitq"))?.try_into().unwrap());
    assert_eq!(marker, code);
    assert_eq!(field("suh").shape, [n / rin, rin]);
    assert_eq!(field("svh").shape, [m / 128, 128]);
    assert_eq!(field("fitq_srow").shape, [m]);
    assert_eq!(
        field("trellis").shape,
        [
            n / 16,
            m / 16,
            match code {
                10325 => 40,
                10235 => 56,
                1033 => 48,
                4 => 64,
                _ => unreachable!(),
            }
        ]
    );
    let mut half = |key| -> Result<_> { Ok(reference::halves(&read(file, field(key))?)) };
    let (suh, svh, scales) = (half("suh")?, half("svh")?, half("fitq_srow")?);
    let raw = read(file, field("trellis"))?;
    let wr = reference::decode(marker, &raw, n, &scales);
    if code == 10325 {
        check_q325(&raw, &scales, &wr);
    } else if code == 10235 {
        check_flat(&raw, &scales, &wr);
    }
    Ok(check_rotation(&wr, &suh, &svh, rin))
}

#[test]
fn checked_in_projection_matches_direct_sylvester_rotation() -> Result<()> {
    let path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fitq_3p5/goldens/up.safetensors");
    let headers = read_safetensors_metadata(&path)?;
    let fields = headers.iter().map(|h| (h.name.as_str(), h)).collect();
    projection(
        &mut File::open(path)?,
        &fields,
        "model.language_model.layers.0.mlp.experts.0.up_proj",
        10325,
        (128, 128, 128),
    )?;
    Ok(())
}

#[test]
#[ignore = "requires the #922 flat Qwen4 reference package"]
fn flat_experts() -> Result<()> {
    let root = PathBuf::from(std::env::var_os("FITQ_3P5_SAMPLES").unwrap()).join("pkg-flat-3p5");
    // The original, K6 and K8 views share the backbone. Only K8
    // contributes an additional physical expert bank for MTP.
    for (shard, manifest, stem_prefix, count) in [
        (
            "experts",
            "quantize_config.json",
            "model.language_model.layers.",
            480,
        ),
        ("k8-compact", "quantize_config.k8.json", "mtp.layers.", 96),
    ] {
        let path = root.join(format!("{shard}-00001-of-00001.safetensors"));
        let routed = |key: &str| key.starts_with(stem_prefix) && key.contains(".mlp.experts.");
        let mut headers = read_safetensors_metadata(&path)?;
        headers.retain(|h| routed(&h.name));
        let mut metadata: serde_json::Value =
            serde_json::from_slice(&fs::read(root.join(manifest))?)?;
        metadata["tensor_storage"]
            .as_object_mut()
            .unwrap()
            .retain(|key, _| routed(key));
        let map = checked_map(&headers, &metadata)?;
        let mut file = File::open(path)?;
        check_payloads(&headers, &map, |h| read(&mut file, h))?;
        let fields = headers.iter().map(|h| (h.name.as_str(), h)).collect();
        assert_eq!(map.len(), count);
        let mut worst = 0f64;
        for (stem, module) in map {
            assert_eq!(module.rotation(), [128, 128]);
            worst = worst.max(projection(
                &mut file,
                &fields,
                &stem,
                10235,
                (128, 128, 128),
            )?);
        }
        println!(
            "{shard} {count} projections, {} local bitwise cross-checks, {} direct rotation checks, max_abs={worst:e}",
            count * 128 * 128,
            count * 2
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires published Qwen4 FITQp K4 model shards"]
fn published_wide_rotations() -> Result<()> {
    for (tier, revision, shards, code) in [(4, "7a2c9992eb056754df4e73177d2b74fa3ebc054f", 4, 4)] {
        let path=PathBuf::from(std::env::var_os("HF_HOME").unwrap()).join(format!(
            "hub/models--wrldsuksgo2mars--Qwen4-35B-A3B-FITQp-K{tier}-MC/snapshots/{revision}/experts-00001-of-{shards:05}.safetensors"));
        let headers = read_safetensors_metadata(&path)?;
        let fields = headers.iter().map(|h| (h.name.as_str(), h)).collect();
        let mut file = File::open(path)?;
        for role in ["gate_proj", "up_proj"] {
            let stem = format!("model.language_model.layers.0.mlp.experts.0.{role}");
            let worst = projection(&mut file, &fields, &stem, code, (2048, 512, 2048))?;
            println!(
                "K{tier} {stem} 2048x512 blocks 2048x128, 16 direct rotation checks, max_abs={worst:e}"
            );
        }
    }
    Ok(())
}
