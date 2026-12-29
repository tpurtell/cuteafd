//! Native `#1405` packed `fq6` (`rot_in in {16, 128}, rot_out=1`) vision payload staging
//! and scratch formulas matching SparkInfer `b12x/gemm/trellis_linear/_fitq2_non128.py`
//! and `b12x/integration/cuteafd/fitq2_non128.py`.
//!
//! Resident weights stay packed (`[K/16, N/16, 48]` staged `uint32` tiles followed
//! by trailing FP32 `s_row[N]` plus F16 `suh[K]`). Never expands a BF16 weight cache.
use super::transform::{stage_fq6_tiles_into, FITQ2_FQ6_TILE_BYTES};
use anyhow::{ensure, Context, Result};

/// Validate `#1405` `fq6` vision geometry (`rot_in in {16, 128}`, `K % rot_in == 0`, `N % 16 == 0`).
pub fn validate_fq6_vision_geometry(k: usize, n: usize, rot_in: usize) -> Result<()> {
    ensure!(
        matches!(rot_in, 16 | 128) && k > 0 && n > 0 && k % rot_in == 0 && n % 16 == 0,
        "native fq6 vision requires rot_in in {{16, 128}}, K%rot_in==0, N%16==0 (got K={k}, N={n}, rot_in={rot_in})"
    );
    Ok(())
}

/// Exact byte length of the `[K/16, N/16, 48]` `u32` `fq6` tiles for an `[N, K]` matrix.
pub fn fq6_vision_tiles_bytes(k: usize, n: usize) -> Result<usize> {
    ensure!(
        k > 0 && n > 0 && k % 16 == 0 && n % 16 == 0,
        "native fq6 vision requires positive 16-aligned geometry (K={k}, N={n})"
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
        k > 0 && k % 16 == 0,
        "native fq6 vision suh requires positive 16-aligned K={k}"
    );
    k.checked_mul(2).context("fq6 vision suh bytes overflow")
}

/// Byte offset of F16 `suh[K]` within a single packed vision weight region `[payload || pad256 || suh]`.
pub fn fq6_vision_suh_offset(k: usize, n: usize) -> Result<usize> {
    fq6_vision_payload_bytes(k, n)?
        .checked_next_multiple_of(256)
        .context("fq6 vision suh offset overflow")
}

/// Exact byte length of one single-region packed `#1405` vision weight (`[payload || pad256 || suh || pad256]`)
/// used by `vision_qwen.cuh` (Ling-3.3) and `vision_glm.cuh` (GLM-5.4) so both `payload` and `suh`
/// are 256-byte aligned inside one packed weight arena without changing `cuteafd_vision_spec` ABI.
pub fn fq6_vision_region_bytes(k: usize, n: usize) -> Result<usize> {
    let suh_off = fq6_vision_suh_offset(k, n)?;
    let suh_aligned = fq6_vision_suh_bytes(k)?
        .checked_next_multiple_of(256)
        .context("fq6 vision suh alignment overflow")?;
    suh_off
        .checked_add(suh_aligned)
        .context("fq6 vision region bytes overflow")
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

/// Canonical AOT export name for one native `#1405` `fq6` vision linear program (BF16 output).
pub fn fq6_vision_program_name(
    k: usize,
    n: usize,
    rot_in: usize,
    precision: &str,
    has_bias: bool,
) -> String {
    fq6_vision_program_name_with_dtype(k, n, rot_in, precision, "bf16", has_bias)
}

/// Canonical AOT export name for one native `#1405` `fq6` vision linear program with explicit output dtype (`bf16` or `f32`).
pub fn fq6_vision_program_name_with_dtype(
    k: usize,
    n: usize,
    rot_in: usize,
    precision: &str,
    output_dtype: &str,
    has_bias: bool,
) -> String {
    let bias_tag = if has_bias { "bias" } else { "nobias" };
    let dtype_tag = if output_dtype == "f32" { "_f32" } else { "" };
    format!("fitq2_fq6_vision_k{k}_n{n}_r{rot_in}_{precision}{dtype_tag}_{bias_tag}")
}

/// Shared `#1405` `fq6` scratch bytes for Ling-3.3 `qwen3_moe_vit` + `linear_proj` (`CHUNK=4096`).
/// Exact max over the 6 vision GEMM shapes at `rows = min(4 * max_output_rows, 4096)` (blocks) and
/// `min(max_output_rows, 4096)` (projector), matching `vision_qwen.cuh`.
pub fn ling33_vision_fq6_scratch_bytes(max_output_rows: usize, a8: bool) -> Result<usize> {
    ensure!(
        (1..=4096).contains(&max_output_rows),
        "Ling-3.3 vision max_output_rows={max_output_rows} outside 1..=4096"
    );
    let block_rows = (max_output_rows * 4).min(4096);
    let proj_rows = max_output_rows.min(4096);
    let shapes = [
        (block_rows, 1152usize, 3456usize),
        (block_rows, 1152, 1152),
        (block_rows, 1152, 4304),
        (block_rows, 4304, 1152),
        (proj_rows, 4608, 4096),
        (proj_rows, 4096, 4096),
    ];
    let mut peak = 0usize;
    for (rows, k, n) in shapes {
        peak = peak.max(fq6_vision_scratch_bytes(rows, k, n, a8)?);
    }
    Ok(peak)
}

/// Shared `#1405` `fq6` scratch bytes for GLM-5.4 `glm_loop` vision tower (`CHUNK=4096`, `GLM_MERGER_CHUNK=1024`).
/// Exact max over all 7 vision GEMM shapes, matching `vision_glm.cuh`.
pub fn glm54_vision_fq6_scratch_bytes(max_output_rows: usize, a8: bool) -> Result<usize> {
    ensure!(
        (1..=8000).contains(&max_output_rows),
        "GLM-5.4 vision max_output_rows={max_output_rows} outside 1..=8000"
    );
    let block_rows = (max_output_rows * 4).min(4096);
    let merger_rows = max_output_rows.min(1024);
    let shapes = [
        (block_rows, 1024usize, 3072usize),
        (block_rows, 1024, 1024),
        (block_rows, 1024, 4096),
        (block_rows, 4096, 1024),
        (merger_rows, 6144, 6144),
        (merger_rows, 6144, 10240),
        (merger_rows, 10240, 6144),
    ];
    let mut peak = 0usize;
    for (rows, k, n) in shapes {
        peak = peak.max(fq6_vision_scratch_bytes(rows, k, n, a8)?);
    }
    Ok(peak)
}

/// Shared `#1619` `fq6` scratch bytes for Hy4-flash `vit.*` vision tower (`CHUNK=4096`).
/// Exact max over the 3 vision GEMM shapes at `rows = min(4 * max_output_rows, 4096)`,
/// matching `vision_hy4.cuh`.
pub fn hy4_flash_vision_fq6_scratch_bytes(max_output_rows: usize, a8: bool) -> Result<usize> {
    ensure!(
        (1..=4096).contains(&max_output_rows),
        "Hy4-flash vision max_output_rows={max_output_rows} outside 1..=4096"
    );
    let block_rows = (max_output_rows * 4).min(4096);
    let shapes = [
        (block_rows, 1152usize, 1152usize),
        (block_rows, 1152, 4304),
        (block_rows, 4304, 1152),
    ];
    let mut peak = 0usize;
    for (rows, k, n) in shapes {
        peak = peak.max(fq6_vision_scratch_bytes(rows, k, n, a8)?);
    }
    Ok(peak)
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
        // Misaligned dimensions fail closed (non-16-aligned or invalid rot_in).
        assert!(fq6_vision_payload_bytes(110, 128).is_err());
        assert!(fq6_vision_suh_bytes(62).is_err());
        assert!(validate_fq6_vision_geometry(4304, 1152, 128).is_err());
        assert!(validate_fq6_vision_geometry(4304, 1152, 16).is_ok());
        assert!(validate_fq6_vision_geometry(1152, 4304, 128).is_ok());
        assert!(validate_fq6_vision_geometry(1152, 1152, 64).is_err());
        Ok(())
    }

    #[test]
    fn ling33_and_glm54_vision_fq6_savings_and_scratch_match_report() -> Result<()> {
        // Ling-3.3 110 vision GEMMs: 27 * (qkv, proj, fc1, fc2[rot_in=16]) + linear_proj.{0,2}.
        let ling_shapes = [
            (1152usize, 3456usize, 128usize, 27usize),
            (1152, 1152, 128, 27),
            (1152, 4304, 128, 27),
            (4304, 1152, 16, 27),
            (4608, 4096, 128, 1),
            (4096, 4096, 128, 1),
        ];
        let mut ling_packed = 0usize;
        let mut ling_bf16 = 0usize;
        for (k, n, rot_in, copies) in ling_shapes {
            validate_fq6_vision_geometry(k, n, rot_in)?;
            ling_packed += copies * (fq6_vision_payload_bytes(k, n)? + fq6_vision_suh_bytes(k)?);
            ling_bf16 += copies * (k * n * 2);
        }
        // Exact match to REPORT.md: 852.05 MiB BF16 -> 321.00 MiB packed = 531.05 MiB saved.
        assert_eq!(ling_bf16, 893_444_096);
        assert_eq!(ling_packed, 336_597_664);
        let saved_mib = (ling_bf16 - ling_packed) as f64 / (1024.0 * 1024.0);
        assert!((saved_mib - 531.05).abs() < 0.01, "saved={saved_mib:.2} MiB");
        // Scratch peak for Ling-3.3 at 4096 merged rows is linear_proj.0 (4608x4096 @ 4096 rows):
        // part=256*4*4096*4=16_777_216 + xq=4096*4608=18_874_368 + xs=36*4096*4=589_824 = 36_241_408 B.
        assert_eq!(ling33_vision_fq6_scratch_bytes(4096, true)?, 36_241_408);

        // GLM-5.4 124 vision GEMMs: 24 * (qkv, proj, gate, up, down) + merger.(proj, gate, up, down).
        let glm_shapes = [
            (1024usize, 3072usize, 24usize),
            (1024, 1024, 24),
            (1024, 4096, 48), // gate + up
            (4096, 1024, 24),
            (6144, 6144, 1),
            (6144, 10240, 2), // gate + up
            (10240, 6144, 1),
        ];
        let mut glm_packed = 0usize;
        let mut glm_bf16 = 0usize;
        for (k, n, copies) in glm_shapes {
            validate_fq6_vision_geometry(k, n, 128)?;
            glm_packed += copies * (fq6_vision_payload_bytes(k, n)? + fq6_vision_suh_bytes(k)?);
            glm_bf16 += copies * (k * n * 2);
        }
        assert_eq!(glm_bf16, 1_258_291_200);
        assert!(glm_bf16 - glm_packed > 745 * 1024 * 1024);
        // Scratch peak for GLM-5.4 is merger gate/up (6144x10240 @ 1024 rows):
        // part=256*4*10240*4=41_943_040 + xq=1024*6144=6_291_456 + xs=48*1024*4=196_608 = 48_431_104 B.
        assert_eq!(glm54_vision_fq6_scratch_bytes(8000, true)?, 48_431_104);
        Ok(())
    }

    #[test]
    fn hy4_flash_vision_fq6_savings_scratch_and_program_names_match_contract() -> Result<()> {
        // Hy4-flash 162 vision block GEMMs: 27 * (q, k, v, o [1152x1152, r128],
        // dense_h_to_4h [4304x1152, r128], dense_4h_to_h [1152x4304, r16]).
        let hy4_shapes = [
            (1152usize, 1152usize, 128usize, 108usize),
            (1152, 4304, 128, 27),
            (4304, 1152, 16, 27),
        ];
        let mut packed_regions = 0usize;
        let mut bf16_bytes = 0usize;
        for (k, n, rot_in, copies) in hy4_shapes {
            validate_fq6_vision_geometry(k, n, rot_in)?;
            packed_regions += copies * fq6_vision_region_bytes(k, n)?;
            bf16_bytes += copies * (k * n * 2);
        }
        assert_eq!(bf16_bytes, 822_140_928);
        assert_eq!(packed_regions, 309_940_992);
        let saved_mib = (bf16_bytes - packed_regions) as f64 / (1024.0 * 1024.0);
        assert!((saved_mib - 488.47).abs() < 0.05, "saved={saved_mib:.2} MiB");
        // Scratch peak at 4096 merged rows (4096 chunk rows) is dense_4h_to_h (K=4304, N=1152):
        // k_pad128=4352 (34 kb128), part=256*4*1152*4=4_718_592 + xq=4096*4352=17_825_792 + xs=34*4096*4=557_056 = 23_101_440 B.
        assert_eq!(hy4_flash_vision_fq6_scratch_bytes(4096, true)?, 23_101_440);
        assert!(hy4_flash_vision_fq6_scratch_bytes(0, true).is_err());
        assert!(hy4_flash_vision_fq6_scratch_bytes(4097, true).is_err());
        assert_eq!(
            fq6_vision_program_name(1152, 1152, 128, "a8", true),
            "fitq2_fq6_vision_k1152_n1152_r128_a8_bias"
        );
        assert_eq!(
            fq6_vision_program_name(1152, 4304, 128, "a8", true),
            "fitq2_fq6_vision_k1152_n4304_r128_a8_bias"
        );
        assert_eq!(
            fq6_vision_program_name(4304, 1152, 16, "a8", true),
            "fitq2_fq6_vision_k4304_n1152_r16_a8_bias"
        );
        Ok(())
    }
}
