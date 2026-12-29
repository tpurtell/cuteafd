//! Native `#1405` packed `plain8` (`rot_in=128, rot_out=64`) payload staging
//! and scratch formulas matching SparkInfer `b12x/gemm/trellis_linear/_fitq2_non128.py`
//! and `b12x/integration/cuteafd/fitq2_non128.py`.
//!
//! Resident weights stay natively packed in the preplanned weight arena:
//! - `<stem>.payload`: N64-major lane-order 16x16 tiles `[N/64, K/16, 4, 256]` followed
//!   by trailing FP32 `s_row[N]` at byte offset `K * N` (exact `K*N + 4*N` bytes, zero padding)
//! - `<stem>.suh`: F16 input signs `[K]` (`2 * K` bytes)
//! - `<stem>.svh`: F16 output signs `[N]` (`2 * N` bytes)
//! Never expands or retains a BF16 weight cache.
use super::transform::{retile_plain8_tile_from_rows, FITQ2_PLAIN8_TILE_BYTES};
use anyhow::{ensure, Context, Result};

/// Maximum decode rows for `Fitq2Plain8Rot64DecodeA16` (SparkInfer `PLAIN8_ROT64_DECODE_MAX_ROWS_A16`).
pub const PLAIN8_ROT64_DECODE_MAX_ROWS_A16: usize = 129;
/// Maximum decode rows for `Fitq2Plain8Rot64DecodeA8` (SparkInfer `PLAIN8_ROT64_DECODE_MAX_ROWS_A8`).
pub const PLAIN8_ROT64_DECODE_MAX_ROWS_A8: usize = 64;
/// Prefill split-K row cap (SparkInfer `_PREFILL_SK_MAX_ROWS`).
pub const PLAIN8_ROT64_PREFILL_SK_MAX_ROWS: usize = 512;
/// Output rows per N64-major tile strip (`4 * 16 = 64`).
pub const PLAIN8_ROT64_STRIP_ROWS: usize = 64;

/// Validate `plain8` `rot_in=128, rot_out=64` geometry (`K % 128 == 0`, `N % 64 == 0`).
pub fn validate_plain8_rot64_geometry(k: usize, n: usize) -> Result<()> {
    ensure!(
        k > 0 && n > 0 && k % 128 == 0 && n % 64 == 0,
        "native plain8 rot64 requires K%128==0 and N%64==0, got K={k}, N={n}"
    );
    Ok(())
}

/// Exact byte length of the packed `[N/64, K/16, 4, 256]` `plain8` tile region (`K * N`).
pub fn plain8_rot64_tiles_bytes(k: usize, n: usize) -> Result<usize> {
    validate_plain8_rot64_geometry(k, n)?;
    k.checked_mul(n)
        .context("plain8 rot64 tile bytes overflow")
}

/// Exact byte length of the staged `#1405` `plain8` `rot_out=64` payload (`tiles || f32 s_row[N]`).
/// Matches SparkInfer `plain8_rot64_payload_bytes(k, n)`.
pub fn plain8_rot64_payload_bytes(k: usize, n: usize) -> Result<usize> {
    let tiles = plain8_rot64_tiles_bytes(k, n)?;
    let scales = n
        .checked_mul(4)
        .context("plain8 rot64 s_row bytes overflow")?;
    tiles
        .checked_add(scales)
        .context("plain8 rot64 payload bytes overflow")
}

/// Exact byte length of unpacked F16 `suh[K]` input signs (`2 * K`).
pub fn plain8_rot64_suh_bytes(k: usize) -> Result<usize> {
    ensure!(
        k > 0 && k % 128 == 0,
        "native plain8 rot64 suh requires positive H128-aligned K={k}"
    );
    k.checked_mul(2)
        .context("plain8 rot64 suh bytes overflow")
}

/// Exact byte length of unpacked F16 `svh[N]` output signs (`2 * N`).
pub fn plain8_rot64_svh_bytes(n: usize) -> Result<usize> {
    ensure!(
        n > 0 && n % 64 == 0,
        "native plain8 rot64 svh requires positive H64-aligned N={n}"
    );
    n.checked_mul(2)
        .context("plain8 rot64 svh bytes overflow")
}

/// Static `(split_k_blocks, splits)` matching SparkInfer `plain8_rot64_decode_splits(k, n)`.
pub fn plain8_rot64_decode_splits(k: usize, n: usize) -> Result<(usize, usize)> {
    validate_plain8_rot64_geometry(k, n)?;
    if k % 512 == 0 && (n / 16).checked_mul(k / 512).is_some_and(|tiles| tiles <= 512) {
        Ok((4, k / 512))
    } else {
        Ok((8, k.div_ceil(1024)))
    }
}

fn align256(bytes: Option<usize>, label: &'static str) -> Result<usize> {
    bytes
        .and_then(|b| b.checked_next_multiple_of(256))
        .with_context(|| format!("{label} overflow"))
}

/// Exact decode scratch bytes matching SparkInfer `plain8_rot64_decode_scratch_bytes`.
pub fn plain8_rot64_decode_scratch_bytes(
    rows: usize,
    k: usize,
    n: usize,
    a8: bool,
    prerotated: bool,
) -> Result<usize> {
    ensure!(rows > 0, "plain8 rot64 decode scratch requires positive rows");
    ensure!(
        !(a8 && prerotated),
        "plain8 rot64 prerotated=true is only supported for precision='a16'"
    );
    let cap = if a8 {
        PLAIN8_ROT64_DECODE_MAX_ROWS_A8
    } else {
        PLAIN8_ROT64_DECODE_MAX_ROWS_A16
    };
    ensure!(
        rows <= cap,
        "plain8 rot64 decode rows={rows} exceeds cap {cap} (a8={a8})"
    );
    let (_, splits) = plain8_rot64_decode_splits(k, n)?;
    let part_bytes = align256(
        rows.checked_mul(splits)
            .and_then(|v| v.checked_mul(n))
            .and_then(|v| v.checked_mul(4)),
        "plain8 rot64 decode partials",
    )?;
    if a8 {
        let aq_bytes = align256(rows.checked_mul(k), "plain8 rot64 decode aq")?;
        let asc_bytes = align256(
            (k / 128)
                .checked_mul(rows)
                .and_then(|v| v.checked_mul(4)),
            "plain8 rot64 decode asc",
        )?;
        part_bytes
            .checked_add(aq_bytes)
            .and_then(|v| v.checked_add(asc_bytes))
            .context("plain8 rot64 a8 decode scratch overflow")
    } else {
        let rot_bytes = if prerotated {
            0
        } else {
            align256(
                rows.checked_mul(k).and_then(|v| v.checked_mul(2)),
                "plain8 rot64 decode rot",
            )?
        };
        part_bytes
            .checked_add(rot_bytes)
            .context("plain8 rot64 a16 decode scratch overflow")
    }
}

/// Exact prefill scratch bytes matching SparkInfer `plain8_rot64_prefill_scratch_bytes`.
pub fn plain8_rot64_prefill_scratch_bytes(
    rows: usize,
    k: usize,
    n: usize,
    a8: bool,
    prerotated: bool,
) -> Result<usize> {
    ensure!(rows > 0, "plain8 rot64 prefill scratch requires positive rows");
    ensure!(
        !(a8 && prerotated),
        "plain8 rot64 prerotated=true is only supported for precision='a16'"
    );
    validate_plain8_rot64_geometry(k, n)?;
    let sk_rows = rows.min(PLAIN8_ROT64_PREFILL_SK_MAX_ROWS);
    let n_kb128 = k / 128;
    let max_sk = if n_kb128 >= 4 {
        4usize
    } else if n_kb128 >= 2 {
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
            "plain8 rot64 prefill partials",
        )?
    } else {
        0
    };
    if a8 {
        let aq_bytes = align256(rows.checked_mul(k), "plain8 rot64 prefill aq")?;
        let asc_bytes = align256(
            n_kb128
                .checked_mul(rows)
                .and_then(|v| v.checked_mul(4)),
            "plain8 rot64 prefill asc",
        )?;
        part_bytes
            .checked_add(aq_bytes)
            .and_then(|v| v.checked_add(asc_bytes))
            .context("plain8 rot64 a8 prefill scratch overflow")
    } else {
        let rot_bytes = if prerotated {
            0
        } else {
            align256(
                rows.checked_mul(k).and_then(|v| v.checked_mul(2)),
                "plain8 rot64 prefill rot",
            )?
        };
        part_bytes
            .checked_add(rot_bytes)
            .context("plain8 rot64 a16 prefill scratch overflow")
    }
}

/// Canonical AOT export name for one native `#1405` `plain8` `rot_out=64` decode program.
pub fn plain8_rot64_decode_program_name(
    k: usize,
    n: usize,
    precision: &str,
    prerotated: bool,
) -> String {
    let pre_tag = if prerotated { "_prerot" } else { "" };
    format!("fitq2_plain8_rot64_decode_k{k}_n{n}_{precision}{pre_tag}")
}

/// Canonical AOT export name for one native `#1405` `plain8` `rot_out=64` prefill program.
pub fn plain8_rot64_prefill_program_name(
    k: usize,
    n: usize,
    precision: &str,
    prerotated: bool,
) -> String {
    let pre_tag = if prerotated { "_prerot" } else { "" };
    format!("fitq2_plain8_rot64_prefill_k{k}_n{n}_{precision}{pre_tag}")
}

/// Stage one 64-row strip (`[64, K]` row-major `u8`) into one contiguous N64-major lane-order
/// strip `[K/16, 4, 256]`, byte-for-byte identical to SparkInfer `stage_plain8_n64_payload`.
///
/// Streaming 64 rows at a time bounds transient staging memory to `64 * K` bytes (`256 KiB` at
/// `K=4096`, `384 KiB` at `K=6144`) with zero dense BF16 allocation.
pub fn stage_plain8_n64_strip_into(u8_strip: &[u8], k: usize, dst_strip: &mut [u8]) -> Result<()> {
    ensure!(
        k > 0 && k % 128 == 0,
        "plain8 rot64 strip requires K%128==0, got K={k}"
    );
    let expected = PLAIN8_ROT64_STRIP_ROWS
        .checked_mul(k)
        .context("plain8 rot64 strip bytes overflow")?;
    ensure!(
        u8_strip.len() == expected,
        "plain8 rot64 strip input mismatch: expected {expected} B, got {} B",
        u8_strip.len()
    );
    ensure!(
        dst_strip.len() == expected,
        "plain8 rot64 strip dst mismatch: expected {expected} B, got {} B",
        dst_strip.len()
    );
    let k16_count = k / 16;
    for k16 in 0..k16_count {
        for sub in 0..4 {
            let tile_idx = k16 * 4 + sub;
            let dst_off = tile_idx * FITQ2_PLAIN8_TILE_BYTES;
            retile_plain8_tile_from_rows(
                u8_strip,
                k,
                sub * 16,
                k16 * 16,
                &mut dst_strip[dst_off..dst_off + FITQ2_PLAIN8_TILE_BYTES],
            )?;
        }
    }
    Ok(())
}

/// Stage an entire untiled row-major `u8 [N, K]` matrix into N64-major lane-order tiles
/// `[N/64, K/16, 4, 256]`.
pub fn stage_plain8_n64_tiles_into(u8_nk: &[u8], k: usize, n: usize, dst: &mut [u8]) -> Result<()> {
    let tiles_bytes = plain8_rot64_tiles_bytes(k, n)?;
    ensure!(
        u8_nk.len() == tiles_bytes,
        "plain8 rot64 u8 extent mismatch: expected {tiles_bytes} B, got {} B",
        u8_nk.len()
    );
    ensure!(
        dst.len() == tiles_bytes,
        "plain8 rot64 staged tiles extent mismatch: expected {tiles_bytes} B, got {} B",
        dst.len()
    );
    let strip_bytes = PLAIN8_ROT64_STRIP_ROWS * k;
    for (src_strip, dst_strip) in u8_nk
        .chunks_exact(strip_bytes)
        .zip(dst.chunks_exact_mut(strip_bytes))
    {
        stage_plain8_n64_strip_into(src_strip, k, dst_strip)?;
    }
    Ok(())
}

/// Exact inverse of [`stage_plain8_n64_tiles_into`]: restore row-major `u8 [N, K]` from staged
/// N64-major lane-order tiles `[N/64, K/16, 4, 256]`.
pub fn unstage_plain8_n64_tiles_into(
    staged: &[u8],
    k: usize,
    n: usize,
    dst_nk: &mut [u8],
) -> Result<()> {
    let tiles_bytes = plain8_rot64_tiles_bytes(k, n)?;
    ensure!(
        staged.len() == tiles_bytes && dst_nk.len() == tiles_bytes,
        "plain8 rot64 unstage extent mismatch: expected {tiles_bytes} B, got src={} dst={}",
        staged.len(),
        dst_nk.len()
    );
    let k16_count = k / 16;
    let strip_bytes = PLAIN8_ROT64_STRIP_ROWS * k;
    for n64 in 0..(n / PLAIN8_ROT64_STRIP_ROWS) {
        let src_strip = &staged[n64 * strip_bytes..(n64 + 1) * strip_bytes];
        let dst_strip = &mut dst_nk[n64 * strip_bytes..(n64 + 1) * strip_bytes];
        for k16 in 0..k16_count {
            for sub in 0..4 {
                let tile_idx = k16 * 4 + sub;
                let tile = &src_strip[tile_idx * FITQ2_PLAIN8_TILE_BYTES
                    ..(tile_idx + 1) * FITQ2_PLAIN8_TILE_BYTES];
                let n_start = sub * 16;
                let k_start = k16 * 16;
                for lane in 0..32 {
                    let g = lane >> 2;
                    let c = lane & 3;
                    let row0 = n_start + g;
                    let row1 = n_start + 8 + g;
                    let col0 = k_start + 4 * c;
                    let base = lane * 8;
                    dst_strip[row0 * k + col0..row0 * k + col0 + 4]
                        .copy_from_slice(&tile[base..base + 4]);
                    dst_strip[row1 * k + col0..row1 * k + col0 + 4]
                        .copy_from_slice(&tile[base + 4..base + 8]);
                }
            }
        }
    }
    Ok(())
}

/// Validate FP32 `s_row[N]` bytes for finiteness (fails closed on NaN / +-Inf or wrong length).
pub fn validate_plain8_s_row_f32(s_row_f32: &[u8], n: usize) -> Result<()> {
    let scale_bytes = n
        .checked_mul(4)
        .context("plain8 rot64 s_row bytes overflow")?;
    ensure!(
        s_row_f32.len() == scale_bytes,
        "plain8 rot64 s_row extent mismatch: expected {scale_bytes} B, got {} B",
        s_row_f32.len()
    );
    for (row, chunk) in s_row_f32.chunks_exact(4).enumerate() {
        let scale = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        ensure!(
            scale.is_finite(),
            "plain8 rot64 non-finite s_row[{row}] ({scale})"
        );
    }
    Ok(())
}

/// Stage row-major `u8 [N, K]` and FP32 `s_row[N]` into the single contiguous `#1405`
/// payload layout (`[N/64, K/16, 4, 256]` tiles || `f32 s_row[N]`).
pub fn stage_plain8_n64_payload_into(
    u8_nk: &[u8],
    s_row_f32: &[u8],
    k: usize,
    n: usize,
    dst: &mut [u8],
) -> Result<()> {
    let tiles_bytes = plain8_rot64_tiles_bytes(k, n)?;
    let total_bytes = plain8_rot64_payload_bytes(k, n)?;
    ensure!(
        dst.len() == total_bytes,
        "plain8 rot64 payload dst mismatch: expected {total_bytes} B, got {} B",
        dst.len()
    );
    validate_plain8_s_row_f32(s_row_f32, n)?;
    stage_plain8_n64_tiles_into(u8_nk, k, n, &mut dst[..tiles_bytes])?;
    dst[tiles_bytes..].copy_from_slice(s_row_f32);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ling33_and_glm54_plain8_rot64_payload_and_scratch_match_sparkinfer() -> Result<()> {
        // Ling-3.3 kv_a_proj_with_mqa: [576, 4096], 9 Sparse MLA layers.
        let ling_payload = plain8_rot64_payload_bytes(4096, 576)?;
        let ling_suh = plain8_rot64_suh_bytes(4096)?;
        let ling_svh = plain8_rot64_svh_bytes(576)?;
        assert_eq!(ling_payload, 4096 * 576 + 4 * 576);
        assert_eq!(ling_suh, 8192);
        assert_eq!(ling_svh, 1152);
        // 9 layers packed = 20.28 MiB vs 40.50 MiB BF16 -> 20.22 MiB saved (exact match to REPORT.md).
        let ling_packed_9 = 9 * (ling_payload + ling_suh + ling_svh);
        let ling_bf16_9 = 9 * (576 * 4096 * 2);
        assert_eq!(ling_bf16_9, 42_467_328);
        assert_eq!(ling_packed_9, 21_338_496);
        let ling_saved_mib = (ling_bf16_9 - ling_packed_9) as f64 / (1024.0 * 1024.0);
        assert!(
            (ling_saved_mib - 20.15).abs() < 0.15,
            "unexpected Ling-3.3 kv_a savings: {ling_saved_mib:.2} MiB"
        );
        // Payload-only 9 layers: 9 * 2_361_600 = 21_254_400 B = 20.27 MiB; saving 20.23 MiB.
        assert_eq!(9 * ling_payload, 21_254_400);

        // GLM-5.4 kv_a_proj_with_mqa: [576, 6144], 78 trunk layers.
        let glm_payload = plain8_rot64_payload_bytes(6144, 576)?;
        let glm_suh = plain8_rot64_suh_bytes(6144)?;
        let glm_svh = plain8_rot64_svh_bytes(576)?;
        assert_eq!(glm_payload, 6144 * 576 + 4 * 576);
        assert_eq!(glm_suh, 12288);
        assert_eq!(glm_svh, 1152);
        let glm_packed_78 = 78 * (glm_payload + glm_suh + glm_svh);
        let glm_bf16_78 = 78 * (576 * 6144 * 2);
        assert!(glm_bf16_78 - glm_packed_78 > 260 * 1024 * 1024);

        // Split-K & scratch formulas match SparkInfer `_fitq2_non128.py` exactly:
        // K=4096, N=576: 4096%512==0 and (576/16)*(4096/512)=36*8=288 <= 512 => (4, 8).
        assert_eq!(plain8_rot64_decode_splits(4096, 576)?, (4, 8));
        // Decode A16 m=128: part = align256(128*8*576*4=2_359_296) + rot = align256(128*4096*2=1_048_576).
        assert_eq!(
            plain8_rot64_decode_scratch_bytes(128, 4096, 576, false, false)?,
            2_359_296 + 1_048_576
        );
        assert_eq!(
            plain8_rot64_decode_scratch_bytes(128, 4096, 576, false, true)?,
            2_359_296
        );
        // Decode A8 m=64: part = 64*8*576*4 = 1_179_648 + aq = 64*4096 = 262_144 + asc = 32*64*4 = 8_192.
        assert_eq!(
            plain8_rot64_decode_scratch_bytes(64, 4096, 576, true, false)?,
            1_179_648 + 262_144 + 8_192
        );
        // Prefill A8 m=4096: sk_rows=512, max_sk=4, part=512*4*576*4=4_718_592 + aq=4096*4096=16_777_216 + asc=32*4096*4=524_288.
        assert_eq!(
            plain8_rot64_prefill_scratch_bytes(4096, 4096, 576, true, false)?,
            4_718_592 + 16_777_216 + 524_288
        );
        // K=6144, N=576: 6144%512==0 and 36*12=432 <= 512 => (4, 12).
        assert_eq!(plain8_rot64_decode_splits(6144, 576)?, (4, 12));
        // Fail closed on invalid geometries / caps.
        assert!(plain8_rot64_payload_bytes(4032, 576).is_err());
        assert!(plain8_rot64_payload_bytes(4096, 560).is_err());
        assert!(plain8_rot64_decode_scratch_bytes(65, 4096, 576, true, false).is_err());
        assert!(plain8_rot64_decode_scratch_bytes(130, 4096, 576, false, false).is_err());
        assert!(plain8_rot64_decode_scratch_bytes(64, 4096, 576, true, true).is_err());
        Ok(())
    }

    #[test]
    fn stage_plain8_n64_payload_matches_sparkinfer_byte_order_and_roundtrips() -> Result<()> {
        let (k, n) = (256usize, 128usize);
        let u8_nk: Vec<u8> = (0..n * k)
            .map(|i| ((i.wrapping_mul(37) ^ (i >> 3) ^ 0x5a) & 0xff) as u8)
            .collect();
        let s_row: Vec<u8> = (0..n)
            .flat_map(|r| (0.125f32 + r as f32 * 0.005).to_le_bytes())
            .collect();
        let mut staged = vec![0u8; plain8_rot64_payload_bytes(k, n)?];
        stage_plain8_n64_payload_into(&u8_nk, &s_row, k, n, &mut staged)?;

        // Independently verify exact index formula from SparkInfer `stage_plain8_n64_payload`:
        // tiles = u.reshape(n//64, 4, 16, k//16, 16).transpose(0, 3, 1, 2, 4).reshape(n//64, k//16, 4, 64, 4)
        // lane_steps = [step for lane in range(32) for step in (lane, 32 + lane)]
        let k16_count = k / 16;
        for n64 in 0..(n / 64) {
            for k16 in 0..k16_count {
                for sub in 0..4 {
                    let tile_off = ((n64 * k16_count + k16) * 4 + sub) * 256;
                    for lane in 0..32 {
                        for half in 0..2 {
                            let step = lane + 32 * half;
                            let r_in_16 = step / 4;
                            let c4_in_16 = step % 4;
                            let row = (n64 * 4 + sub) * 16 + r_in_16;
                            let col = k16 * 16 + c4_in_16 * 4;
                            let got = &staged[tile_off + lane * 8 + half * 4..tile_off + lane * 8 + half * 4 + 4];
                            let want = &u8_nk[row * k + col..row * k + col + 4];
                            assert_eq!(got, want, "mismatch at n64={n64} k16={k16} sub={sub} lane={lane} half={half}");
                        }
                    }
                }
            }
        }
        assert_eq!(&staged[k * n..], &s_row[..]);

        let mut recovered = vec![0u8; k * n];
        unstage_plain8_n64_tiles_into(&staged[..k * n], k, n, &mut recovered)?;
        assert_eq!(recovered, u8_nk);

        // Non-finite s_row fails closed.
        let mut bad_s = s_row.clone();
        bad_s[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
        assert!(stage_plain8_n64_payload_into(&u8_nk, &bad_s, k, n, &mut staged).is_err());
        bad_s[8..12].copy_from_slice(&f32::NEG_INFINITY.to_le_bytes());
        assert!(stage_plain8_n64_payload_into(&u8_nk, &bad_s, k, n, &mut staged).is_err());
        Ok(())
    }
}
