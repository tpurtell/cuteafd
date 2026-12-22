//! Private native component gate. Prepare CUTEAFD_GLMF_INDEX_INPUT with
//! scripts/diagnostics/glmf-nextn-index.py. No FITQ2 package or serving path.
use super::*;
use crate::shared::memory::TEST;
use cuteafd_ffi::{NativeLibrary, programs::Scalar};
use std::{env, fs, path::PathBuf};

const HEADS: usize = 32;
const CAPACITY: usize = 33 * 64;
const WIDTH: usize = 2112;

fn fp8(code: u8) -> f64 {
    assert_ne!(code & 127, 127, "NaN in index producer");
    let exponent = i32::from(code >> 3 & 15);
    let fraction = f64::from(code & 7) / 8.;
    let x = if exponent == 0 {
        fraction / 64.
    } else {
        (1. + fraction) * 2f64.powi(exponent - 7)
    };
    if code >= 128 { -x } else { x }
}

fn scalar(bytes: &[u8], i: usize) -> f64 {
    f32::from_le_bytes(bytes[i * 4..][..4].try_into().unwrap()).into()
}

// GEMM reduction order can move BF16 values across an E4M3 midpoint.
// Permit one adjacent code, with at least 99% exact per row or pool.
// Order sign-magnitude codes numerically, treating both zeros alike.
fn check_fp8(label: &str, row: usize, actual: &[u8], expected: &[u8]) -> Result<()> {
    let ordinal = |x: u8| {
        let magnitude = i16::from(x & 127);
        if x >= 128 { -magnitude } else { magnitude }
    };
    ensure!(actual.len() == expected.len());
    let mut changed = 0;
    for (col, (&a, &b)) in actual.iter().zip(expected).enumerate() {
        ensure!(
            a & 127 != 127 && b & 127 != 127 && ordinal(a).abs_diff(ordinal(b)) <= 1,
            "{label} {row} column {col}: E4M3 {a:#04x}, expected {b:#04x}"
        );
        changed += usize::from(ordinal(a) != ordinal(b));
    }
    ensure!(
        changed * 100 <= actual.len(),
        "{label} {row}: {changed} E4M3 differences"
    );
    Ok(())
}

// Rank complete pools independently of both the launch tables and the
// device's chosen IDs. Equal scores prefer the earlier logical pool.
fn oracle(count: usize, q: &[u8], weights: &[u8], cache: &[u8], slots: &[i32]) -> Vec<i32> {
    let mut result = if count <= 2051 {
        slots[..count].to_vec()
    } else {
        let query: Vec<_> = q.iter().copied().map(fp8).collect();
        let mut scores = Vec::new();
        for pool in 0..count / 4 {
            let page = &cache[pool / 64 * 8448..];
            let scale = scalar(&page[8192..], pool % 64);
            let key: Vec<_> = page[pool % 64 * 128..][..128]
                .iter()
                .copied()
                .map(fp8)
                .collect();
            let score: f64 = query
                .chunks_exact(128)
                .enumerate()
                .map(|(h, row)| {
                    let dot: f64 = row.iter().zip(&key).map(|(a, b)| a * b).sum();
                    (dot * scale).max(0.) * scalar(weights, h)
                })
                .sum();
            assert!(score.is_finite() && scale.is_finite());
            scores.push((pool, score));
        }
        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        assert!(scores[0].1 > scores[512].1, "degenerate producer scores");
        scores.truncate(512);
        scores.sort_unstable_by_key(|x| x.0);
        let mut records = Vec::with_capacity(WIDTH);
        for (pool, _) in scores {
            records.extend_from_slice(&slots[pool * 4..][..4]);
        }
        records.extend_from_slice(&slots[count / 4 * 4..count]);
        records
    };
    result.resize(WIDTH, -1);
    result
}

#[test]
#[ignore = "requires CUDA, native GLM Flash programs and private BF16 index inputs"]
fn glmf_fitq2_sparse_device() -> Result<()> {
    run_index::<64>(false)
}

#[test]
#[ignore = "requires CUDA, native GLM Flash programs and --capture index inputs"]
fn glmf_fitq2_paired_sparse_device() -> Result<()> {
    run_index::<64>(true)
}

#[test]
#[ignore = "requires CUDA, wide GLM Flash programs and private BF16 index inputs"]
fn glmf_fitq2_wide_sparse_device() -> Result<()> {
    run_index::<128>(false)
}

#[test]
#[ignore = "requires CUDA, wide GLM Flash programs and --capture index inputs"]
fn glmf_fitq2_paired_wide_sparse_device() -> Result<()> {
    run_index::<128>(true)
}

fn run_index<const ROWS: usize>(paired: bool) -> Result<()> {
    let root = PathBuf::from(env::var("CUTEAFD_GLMF_INDEX_INPUT")?);
    let cfg = GlmNextConfig::from_hf(&serde_json::from_slice(&fs::read(
        root.join("config.json"),
    )?)?)?;
    ensure!(cfg.hidden == 4096 && cfg.index_topk == 2048 && cfg.index_kpool == 4);
    let reference = |name: &str, bytes: usize| -> Result<Vec<u8>> {
        let data = fs::read(root.join(format!("ref-{name}")))?;
        ensure!(data.len() == bytes, "bad reference size for {name}");
        Ok(data)
    };
    // Index pools count real pairs. Shifted token positions begin at 1,
    // while their compact cache slots begin at 0. No position-zero row.
    let original = if paired { 2055 } else { 2056 };
    let total = original + 3;
    let pools = if paired { 66 } else { 67 };
    let ref_query = reference("query", (total - 2048) * 4096)?;
    let ref_heads = reference("heads", (total - 2048) * HEADS * 4)?;
    let ref_pools = reference("pools", pools * 128)?;
    let ref_scales = reference("scales", pools * 4)?;
    // SAFETY: explicitly supplied coordinator DSO and its matching manifest.
    let lib = unsafe { NativeLibrary::load(env::var("CUTEAFD_NATIVE_LIB")?)? };
    lib.cuda_set_device(0)?;
    let device = Device {
        library: &lib,
        id: 0,
    };
    let programs = lib.programs()?.with_manifest_for_sms(
        &PathBuf::from(env::var("CUTEAFD_PROGRAMS")?),
        lib.sm_count()? as usize,
    )?;
    let cap = super::super::super::engine::decode_cap(ROWS);
    let mut producer = index::Producer::bind(&programs, &cfg, device, HEADS, ROWS, CAPACITY, cap)?;
    let alloc = |bytes| Allocation::new(device, bytes, TEST);
    let input = |name: &str, elems: usize| -> Result<_> {
        let bytes = fs::read(root.join(name))?;
        ensure!(bytes.len() == elems * 2, "bad BF16 size for {name}");
        let a = alloc(bytes.len())?;
        lib.copy_h2d(a.buffer, &bytes)?;
        Ok(a)
    };
    let x = input("x", total * 4096)?;
    let q = input("q", total * 1536)?;
    let iq = input("iq", 4096 * 1536)?;
    let ik = input("ik", 288 * 4096)?;
    let norm = input("norm", 128)?;
    let bias = input("bias", 128)?;
    let ape = input("ape", 512)?;
    let [keys, pools] = index::cache_bytes(CAPACITY)?;
    let keys = alloc(keys)?;
    let cache = alloc(pools)?;
    let latent = alloc(ROWS * HEADS * 132)?;
    let scratch = alloc(producer.scratch)?;
    let tables = alloc(ROWS * 3 * 8)?;
    let indices = alloc(ROWS * WIDTH * 4)?;
    let lengths = alloc(ROWS * 4)?;
    let stream = Stream::new(device)?;
    // SAFETY: live scratch subview reserved once before its first upload.
    unsafe {
        lib.reserve_h2d_ordered(
            producer.selection.upload_buffer(scratch.buffer)?,
            stream.raw,
        )?;
    }
    let download = |b: Buffer| -> Result<Vec<u8>> {
        let mut bytes = vec![0; b.bytes];
        lib.copy_d2h_quiescent(&mut bytes, b)?;
        Ok(bytes)
    };
    // Reverse physical record pages while keeping the pool cache logical.
    let slots: Vec<i32> = (0..2112).map(|i| (32 - i / 64) * 64 + i % 64).collect();
    let mut step = |keep: usize, start: usize, rows: usize, check: bool| -> Result<Vec<u8>> {
        let writes: Vec<_> = slots[keep..keep + rows]
            .iter()
            .copied()
            .map(i64::from)
            .collect();
        let upload = &mut producer.slots[..3 * rows];
        index::tables(upload, keep, &writes);
        let bytes: Vec<_> = upload.iter().flat_map(|s| s.to_le_bytes()).collect();
        lib.copy_h2d(view(tables.buffer, 0, bytes.len())?, &bytes)?;
        let positions = view(tables.buffer, rows * 8, rows * 8)?;
        let pool_slots = view(tables.buffer, rows * 16, rows * 8)?;
        let [query, weights] = index::outputs(latent.buffer, rows, HEADS)?;
        // SAFETY: bounded contiguous fixture rows, logical positions and
        // completion slots. All arrays live through the stream drain below.
        let launched = (|| unsafe {
            producer.program.launch(
                &[
                    view(x.buffer, start * 8192, rows * 8192)?.ptr,
                    view(q.buffer, start * 3072, rows * 3072)?.ptr,
                    positions.ptr,
                    pool_slots.ptr,
                    iq.buffer.ptr,
                    ik.buffer.ptr,
                    norm.buffer.ptr,
                    bias.buffer.ptr,
                    ape.buffer.ptr,
                    keys.buffer.ptr,
                    cache.buffer.ptr,
                    query.ptr,
                    weights.ptr,
                    scratch.buffer.ptr,
                ],
                &[Scalar::I32(rows as i32)],
                stream.raw,
            )?;
            if check {
                ensure!(producer.selection.launch(
                    &stream,
                    &slots[..keep],
                    &writes,
                    positions,
                    cache.buffer,
                    query,
                    weights,
                    scratch.buffer,
                    indices.buffer,
                    lengths.buffer
                )?);
            }
            Ok::<_, anyhow::Error>(())
        })();
        stream.drain()?;
        launched?;
        if !check {
            return Ok(Vec::new());
        }
        let query = download(query)?;
        let weights = download(weights)?;
        let cache = download(cache.buffer)?;
        // Compare the preceding page and newly completed pools. Only the
        // unshifted fixture completes pool 513 before rollback as well.
        for pool in 448..514.min((keep + rows) / 4) {
            let page = &cache[pool / 64 * 8448..];
            let slot = pool % 64;
            let idx = if !paired && pool == 513 && start >= original {
                66
            } else {
                pool - 448
            };
            check_fp8(
                "pool",
                pool,
                &page[slot * 128..][..128],
                &ref_pools[idx * 128..][..128],
            )?;
            let scale = scalar(&page[8192..], slot);
            let want = scalar(&ref_scales, idx);
            // One BF16 spacing at the pooled maximum before division by 448.
            ensure!(
                want > 0. && (scale - want).abs() <= want / 128.,
                "pool {pool}: scale {scale}, expected {want}"
            );
        }
        let lengths = download(lengths.buffer)?;
        let actual = download(view(indices.buffer, 0, rows * WIDTH * 4)?)?;
        for row in 0..rows {
            let count = keep + row + 1;
            let src = start + row - 2048;
            check_fp8(
                "query",
                start + row,
                &query[row * 4096..][..4096],
                &ref_query[src * 4096..][..4096],
            )?;
            for h in 0..HEADS {
                let weight = scalar(&weights, row * HEADS + h);
                let want = scalar(&ref_heads, src * HEADS + h);
                // Both the projected weight and the query maximum round to
                // BF16 before multiplication (one spacing each).
                ensure!(
                    (weight - want).abs() <= want.abs() / 64.,
                    "input {} head {h}: weight {weight}, expected {want}",
                    start + row
                );
            }
            let expected = oracle(
                count,
                &query[row * 4096..][..4096],
                &weights[row * 128..][..128],
                &cache,
                &slots,
            );
            let len = i32::from_le_bytes(lengths[row * 4..][..4].try_into()?);
            ensure!(
                len == if count <= 2051 {
                    count
                } else {
                    2048 + count % 4
                } as i32,
                "length at {count}: {len}"
            );
            for (col, want) in expected.into_iter().enumerate() {
                let got = i32::from_le_bytes(actual[(row * WIDTH + col) * 4..][..4].try_into()?);
                ensure!(
                    got == want,
                    "count {count} column {col}: got {got}, expected {want}"
                );
            }
        }
        Ok(actual)
    };
    for start in (0..2048).step_by(ROWS) {
        step(start, start, ROWS, false)?;
    }
    step(2048, 2048, original - 2048, true)?;
    if paired {
        // Rewind positions 2054 and 2055. The third replacement (position
        // 2056) completes pool 513. Replay the original suffix over that
        // stale pool, then check the batched rollback against single rows.
        let keep = original - 2;
        let mut isolated = Vec::new();
        for i in 0..3 {
            isolated.extend(step(keep + i, original + i, 1, true)?);
        }
        step(keep, keep, 2, true)?;
        ensure!(
            isolated == step(keep, original, 3, true)?,
            "paired rollback batch differs"
        );
        return Ok(());
    }
    // Pool 513 is row 1 of page 8. Selection alone might still return the
    // same IDs if the producer forgot to rewrite this rejected pool.
    let last_key = || download(view(cache.buffer, 8 * 8448 + 128, 128)?);
    let rejected = last_key()?;
    // Retain 2054. The first replacement still cannot see pool 513.
    // Compare isolated rows against a batch that has already rewritten it.
    let mut isolated = Vec::new();
    for i in 0..3 {
        isolated.extend(step(2054 + i, 2056 + i, 1, true)?);
        ensure!(
            (last_key()? == rejected) == (i == 0),
            "wrong pool rewrite at replacement {i}"
        );
    }
    let replacement = last_key()?;
    step(2054, 2054, 2, true)?;
    ensure!(last_key()? == rejected, "failed to restore rejected suffix");
    ensure!(
        isolated == step(2054, 2056, 3, true)?,
        "rollback batch differs"
    );
    ensure!(
        last_key()? == replacement,
        "batched rewrite differs from single rows"
    );
    Ok(())
}
