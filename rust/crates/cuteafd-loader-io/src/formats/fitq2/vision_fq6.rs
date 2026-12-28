//! Native `#1405` packed `fq6` (`rot_in=128, rot_out=1`) vision payload staging
//! and scratch formulas matching SparkInfer `b12x/gemm/trellis_linear/_fitq2_non128.py`
//! and `b12x/integration/cuteafd/fitq2_non128.py`.
//!
//! Resident weights stay packed (`[K/16, N/16, 48]` staged `uint32` tiles followed
//! by trailing FP32 `s_row[N]` plus F16 `suh[K]`). Never expands a BF16 weight cache.
use super::transform::{stage_fq6_tiles_into, FITQ2_FQ6_TILE_BYTES};
use anyhow::{ensure, Context, Result};

/// Exact byte length of the `[K/16, N/16, 48]` `u32` `fq6` tiles for an `[N, K]` matrix.
pub fn fq6_vision_tiles_bytes(k: usize, n: usize) -> Result<usize> {
    ensure!(
        k > 0 && n > 0 && k % 128 == 0 && n % 128 == 0,
        "native fq6 vision requires positive H128-aligned geometry (K={k}, N={n})"
    );
    (k / 16)
        .checked_mul(n / 16)
        .and_then(|tiles| tiles.checked_mul(FITQ2_FQ6_TILE_BYTES))
        .context("fq6 vision tile payload bytes overflow")
}

/// Exact byte length of the staged `#1405` `fq6` vision payload (`staged tiles || f32 s_row[N]`).
/// Matches SparkInfer `fq6_vision_payload_bytes(k, n)`.
pub fn fq6_vision_payload_bytes(k: usize, n: usize) -> Result<usize> {
    let tiles = fq6_vision_tiles_bytes(k, n)?;
    let scales = n.checked_mul(4).context("fq6 vision s_row bytes overflow")?;
    tiles
        .checked_add(scales)
        .context("fq6 vision payload bytes overflow")
}

/// Exact byte length of the unpacked F16 `suh[K]` input sign vector (`2 * K`).
pub fn fq6_vision_suh_bytes(k: usize) -> Result<usize> {
    ensure!(
        k > 0 && k % 128 == 0,
        "native fq6 vision suh requires positive H128-aligned K={k}"
    );
    k.checked_mul(2).context("fq6 vision suh bytes overflow")
}

/// Exact scratch byte length for SparkInfer `Fitq2Fq6Vision` (`_fitq2_non128.py::fq6_vision_scratch_bytes`).
pub fn fq6_vision_scratch_bytes(rows: usize, k: usize, n: usize, a8: bool) -> Result<usize> {
    ensure!(
        rows > 0 && k > 0 && n > 0 && k % 16 == 0 && n % 16 == 0,
        "fq6 vision scratch requires positive 16-aligned geometry (rows={rows}, K={k}, N={n})"
    );
    let align256 = |bytes: Option<usize>| -> Result<usize> {
        bytes
            .and_then(|b| b.checked_next_multiple_of(256))
            .context("fq6 vision scratch bytes overflow")
    };
    let k_pad128 = k
        .checked_next_multiple_of(128)
        .context("fq6 vision k_pad128 overflow")?;
    let num_kb128 = k_pad128 / 128;
    let sk_rows = rows.min(256);
    let max_sk = if num_kb128 >= 4 {
        4usize
    } else if num_kb128 >= 2 {
        2usize
    } else {
        1usize
    };
    let part_bytes = if max_sk > 1 {
        align256(
            sk_rows
                .checked_mul(max_sk)
                .and_then(|v| v.checked_mul(n))
                .and_then(|v| v.checked_mul(4)),
        )?
    } else {
        0
    };
    if a8 {
        let xq_bytes = align256(rows.checked_mul(k_pad128))?;
        let xs_bytes = align256(
            num_kb128
                .checked_mul(rows)
                .and_then(|v| v.checked_mul(4)),
        )?;
        part_bytes
            .checked_add(xq_bytes)
            .and_then(|v| v.checked_add(xs_bytes))
            .context("fq6 vision a8 scratch bytes overflow")
    } else {
        let k_pad64 = k
            .checked_next_multiple_of(64)
            .context("fq6 vision k_pad64 overflow")?;
        let xrot_bytes = align256(rows.checked_mul(k_pad64).and_then(|v| v.checked_mul(2)))?;
        part_bytes
            .checked_add(xrot_bytes)
            .context("fq6 vision a16 scratch bytes overflow")
    }
}

/// Canonical AOT export name for one native `#1405` `fq6` vision linear program.
pub fn fq6_vision_program_name(
    k: usize,
    n: usize,
    rot_in: usize,
    precision: &str,
    has_bias: bool,
) -> String {
    let bias_tag = if has_bias { "bias" } else { "nobias" };
    format!("fitq2_fq6_vision_k{k}_n{n}_r{rot_in}_{precision}_{bias_tag}")
}

/// Stage stock `input_major` planar `fq6` streams and FP32 `s_row[N]` into the
/// single contiguous `#1405` payload layout (`FITQ2_FQ6_STAGED_ORDER` tiles || `s_row[N]`).
///
/// Fails closed if extents disagree or any `s_row` value is non-finite.
pub fn stage_fq6_vision_payload_into(
    planar_streams: &[u8],
    s_row_f32: &[u8],
    k: usize,
    n: usize,
    dst: &mut [u8],
) -> Result<()> {
    let tiles_bytes = fq6_vision_tiles_bytes(k, n)?;
    let scale_bytes = n.checked_mul(4).context("fq6 vision s_row bytes overflow")?;
    let total_bytes = tiles_bytes
        .checked_add(scale_bytes)
        .context("fq6 vision payload bytes overflow")?;
    ensure!(
        planar_streams.len() == tiles_bytes,
        "fq6 vision planar streams extent mismatch: expected {tiles_bytes} B, got {} B",
        planar_streams.len()
    );
    ensure!(
        s_row_f32.len() == scale_bytes,
        "fq6 vision s_row extent mismatch: expected {scale_bytes} B, got {} B",
        s_row_f32.len()
    );
    ensure!(
        dst.len() == total_bytes,
        "fq6 vision payload destination extent mismatch: expected {total_bytes} B, got {} B",
        dst.len()
    );
    for (row, chunk) in s_row_f32.chunks_exact(4).enumerate() {
        let scale = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        ensure!(
            scale.is_finite(),
            "fq6 vision non-finite s_row[{row}] ({scale})"
        );
    }
    stage_fq6_tiles_into(planar_streams, &mut dst[..tiles_bytes])?;
    dst[tiles_bytes..].copy_from_slice(s_row_f32);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::formats::fitq2::transform::{unstage_fq6_tiles_into, FITQ2_FQ6_STAGED_ORDER};

    #[test]
    fn v41_vision_fq6_payload_and_scratch_match_sparkinfer_contract() -> Result<()> {
        // All 6 DeepSeek V4.1 vision fq6 shapes (rot_in=128, rot_out=1).
        let shapes = [
            (1024usize, 3072usize, 9216usize, true),
            (1024, 1024, 9216, true),
            (1024, 5632, 9216, false),
            (2816, 1024, 9216, false),
            (9216, 5120, 1024, true),
            (5120, 5120, 1024, true),
        ];
        // Exact total packed bytes across all 130 V4.1 fq6 vision matrices:
        // 32 * (wqkv + wo + mlp.w1 + mlp.w2) + aligner.w1 + aligner.w2.
        let mut total_payload = 0usize;
        let mut total_suh = 0usize;
        for (idx, &(k, n, rows, _)) in shapes.iter().enumerate() {
            let payload = fq6_vision_payload_bytes(k, n)?;
            let suh = fq6_vision_suh_bytes(k)?;
            let copies = if idx < 4 { 32 } else { 1 };
            total_payload += copies * payload;
            total_suh += copies * suh;
            let a8 = fq6_vision_scratch_bytes(rows, k, n, true)?;
            let a16 = fq6_vision_scratch_bytes(rows, k, n, false)?;
            assert!(a8 > 0 && a8 % 256 == 0);
            assert!(a16 > 0 && a16 % 256 == 0);
        }
        // Check exact SparkInfer a8 max scratch across the 6 shapes:
        // (1024, 5632, 9216): part=256*4*5632*4=23_068_672 + xq=9216*1024=9_437_184 + xs=8*9216*4=294_912
        assert_eq!(fq6_vision_scratch_bytes(9216, 1024, 5632, true)?, 32_800_768);
        assert_eq!(fq6_vision_scratch_bytes(9216, 2816, 1024, true)?, 30_957_568);
        assert_eq!(fq6_vision_scratch_bytes(1024, 9216, 5120, true)?, 30_703_616);
        assert_eq!(fq6_vision_scratch_bytes(1024, 5120, 5120, true)?, 26_378_240);
        // 130 matrices total ~348.2 MiB packed vs ~924 MiB BF16 (~576 MiB VRAM saved).
        assert_eq!(total_payload + total_suh, 365_154_304);
        Ok(())
    }

    #[test]
    fn stage_fq6_vision_payload_roundtrips_tiles_and_rejects_nonfinite_scales() -> Result<()> {
        let (k, n) = (128usize, 128usize);
        let tiles_bytes = fq6_vision_tiles_bytes(k, n)?;
        let planar: Vec<u8> = (0..(tiles_bytes / 4))
            .flat_map(|w| ((w as u32).wrapping_mul(0x9e37_79b9) ^ 0x55aa_33cc).to_le_bytes())
            .collect();
        let s_row: Vec<u8> = (0..n)
            .flat_map(|r| (0.25f32 + r as f32 * 0.01).to_le_bytes())
            .collect();
        let mut staged = vec![0u8; fq6_vision_payload_bytes(k, n)?];
        stage_fq6_vision_payload_into(&planar, &s_row, k, n, &mut staged)?;

        // First tile matches FITQ2_FQ6_STAGED_ORDER word-for-word.
        for (dst_idx, &src_idx) in FITQ2_FQ6_STAGED_ORDER.iter().enumerate() {
            assert_eq!(
                &staged[dst_idx * 4..(dst_idx + 1) * 4],
                &planar[src_idx * 4..(src_idx + 1) * 4]
            );
        }
        // Trailing s_row preserved verbatim.
        assert_eq!(&staged[tiles_bytes..], &s_row[..]);
        // Unstaging tiles recovers exact planar bytes.
        let mut recovered = vec![0u8; tiles_bytes];
        unstage_fq6_tiles_into(&staged[..tiles_bytes], &mut recovered)?;
        assert_eq!(recovered, planar);

        // Non-finite s_row fails closed.
        let mut bad_srow = s_row.clone();
        bad_srow[12..16].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(stage_fq6_vision_payload_into(&planar, &bad_srow, k, n, &mut staged).is_err());
        bad_srow[12..16].copy_from_slice(&f32::INFINITY.to_le_bytes());
        assert!(stage_fq6_vision_payload_into(&planar, &bad_srow, k, n, &mut staged).is_err());
        // Misaligned dimensions fail closed.
        assert!(fq6_vision_payload_bytes(112, 128).is_err());
        assert!(fq6_vision_suh_bytes(64).is_err());
        Ok(())
    }
}
