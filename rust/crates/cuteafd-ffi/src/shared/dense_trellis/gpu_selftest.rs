//! Permanent GPU selftest for Option A2-a two-stripe `dense_trellis` `*_live` execution (#554).
//!
//! Exercises the real Rust FFI (`DenseTrellisDispatch`, `GroupedTrellis`, `DecodeStepHeader`,
//! `DecodeStepHeaderDeviceRef`, `Bf16F32Add`) against actual linked `libcuteafd_native.so` +
//! `PROGRAMS.json` artifacts inside captured CUDA graphs.
//!
//! Loud-failure `#[ignore]` convention (never skips silently):
//! ```text
//! CUTEAFD_NATIVE_LIB=/path/to/libcuteafd_native.so \
//! CUTEAFD_PROGRAM_MANIFEST=/path/to/PROGRAMS.json \
//!   cargo test --manifest-path rust/Cargo.toml --locked -p cuteafd-ffi \
//!     -- --ignored --nocapture dense_trellis_two_stripe_gpu_selftest
//! ```

use super::*;
use crate::{CuteafdDeviceBuffer, DecodeStepHeader, DecodeStepHeaderDeviceRef, NativeLibrary};
use anyhow::{ensure, Context, Result as AnyResult};
use std::collections::BTreeSet;
use std::ffi::c_void;
use std::path::PathBuf;

const BF16_NAN_POISON: u16 = 0x7FC1;
const BF16_SENTINEL: u16 = 0x3F81; // finite ~1.0078125
const F32_NAN_POISON: u32 = 0x7FC0_1234;
const F32_SENTINEL: u32 = 0x3F81_2345; // finite ~1.0088888
const BF16_NEG_ZERO: u16 = 0x8000;
const BF16_POS_ONE: u16 = 0x3F80;
const BF16_NEG_ONE: u16 = 0xBF80;
const F16_HALF: u16 = 0x3800; // 0.5 in IEEE-754 binary16 (FITQ tail row scales)

/// Probe rows spanning both stripes (0..63 and 64..127) and every scalar threshold (8/16/32/48).
const RELOCATION_PROBE_ROWS: &[usize] = &[
    0, 1, 7, 8, 15, 16, 31, 32, 47, 48, 63,
    64, 65, 71, 72, 79, 80, 95, 96, 111, 112, 127,
];

/// Alternating shrink/grow sequence executed on a single captured `b128` CUDA graph.
const SHRINK_GROW_SEQUENCE: &[usize] = &[
    128, 0, 1, 63, 64, 65, 32, 96, 95, 97, 127, 128, 64, 0, 65, 16, 128,
];

struct OwnedDevBuf<'a> {
    lib: &'a NativeLibrary,
    buf: CuteafdDeviceBuffer,
}

impl<'a> OwnedDevBuf<'a> {
    fn alloc(lib: &'a NativeLibrary, bytes: usize) -> AnyResult<Self> {
        let alloc_bytes = bytes.max(16);
        let buf = lib.alloc_device_buffer(alloc_bytes, crate::memory_ledger::TEST)?;
        Ok(Self { lib, buf })
    }

    fn raw(&self) -> CuteafdDeviceBuffer {
        self.buf
    }

    fn view(&self, bytes: usize) -> CuteafdDeviceBuffer {
        assert!(bytes <= self.buf.bytes, "view {bytes} > alloc {}", self.buf.bytes);
        CuteafdDeviceBuffer { bytes, ..self.buf }
    }
}

impl Drop for OwnedDevBuf<'_> {
    fn drop(&mut self) {
        if !self.buf.ptr.is_null() {
            let _ = self.lib.free_device_buffer(&mut self.buf);
        }
    }
}

struct OwnedStream<'a> {
    lib: &'a NativeLibrary,
    raw: *mut c_void,
}

impl<'a> OwnedStream<'a> {
    fn create(lib: &'a NativeLibrary) -> AnyResult<Self> {
        Ok(Self { lib, raw: lib.cuda_stream_create()? })
    }
}

impl Drop for OwnedStream<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: stream belongs exclusively to this test guard.
            let _ = unsafe { self.lib.cuda_stream_synchronize(self.raw) };
            let _ = unsafe { self.lib.cuda_stream_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

struct OwnedGraphExec<'a> {
    lib: &'a NativeLibrary,
    raw: *mut c_void,
}

impl<'a> OwnedGraphExec<'a> {
    unsafe fn capture(
        lib: &'a NativeLibrary,
        stream: *mut c_void,
        body: impl FnOnce() -> AnyResult<()>,
    ) -> AnyResult<Self> {
        // SAFETY: caller owns stream exclusively and retains all captured buffers.
        unsafe { lib.cuda_graph_begin_capture(stream)? };
        if let Err(err) = body() {
            let _ = unsafe { lib.cuda_graph_end_capture_for_test(stream) };
            return Err(err);
        }
        let raw = unsafe { lib.cuda_graph_end_capture_for_test(stream)? };
        Ok(Self { lib, raw })
    }

    unsafe fn launch(&self, stream: *mut c_void) -> AnyResult<()> {
        // SAFETY: exec is live and owned until drop.
        unsafe { self.lib.cuda_graph_launch(self.raw, stream) }
    }
}

impl Drop for OwnedGraphExec<'_> {
    fn drop(&mut self) {
        if !self.raw.is_null() {
            // SAFETY: callers synchronize stream before dropping graphs.
            let _ = unsafe { self.lib.cuda_graph_exec_destroy(self.raw) };
            self.raw = std::ptr::null_mut();
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit_f32(&mut self) -> f32 {
        let bits = (self.next_u64() >> 40) as u32;
        (bits as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = 0x7FFFu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

fn bf16_is_finite(bits: u16) -> bool {
    (bits & 0x7F80) != 0x7F80
}

fn bf16_is_nonzero(bits: u16) -> bool {
    (bits & 0x7FFF) != 0
}

fn u16_slice_as_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn u32_slice_as_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn bytes_to_u16_vec(bytes: &[u8]) -> Vec<u16> {
    assert_eq!(bytes.len() % 2, 0);
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_ne_bytes([c[0], c[1]]))
        .collect()
}

fn bytes_to_u32_vec(bytes: &[u8]) -> Vec<u32> {
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn make_bf16_vector(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut rng = SplitMix64(seed);
    (0..len)
        .map(|_| {
            let mut v = rng.next_unit_f32() * scale;
            if v.abs() < 0.05 * scale {
                v = if v < 0.0 { -0.15 * scale } else { 0.15 * scale };
            }
            f32_to_bf16_bits(v)
        })
        .collect()
}

fn fill_row_scales(tail: &mut [u8], outputs: usize) {
    if tail.is_empty() { return; }
    let (half, single) = (F16_HALF.to_le_bytes(), 0.5f32.to_le_bytes());
    let scale = if tail.len() == outputs * 4 { &single[..] } else {
        assert_eq!(tail.len(), outputs * 2);
        &half[..]
    };
    for row in tail.chunks_exact_mut(scale.len()) { row.copy_from_slice(scale); }
}

fn make_payload_bytes(tile_bytes: usize, total_bytes: usize, outputs: usize, seed: u64) -> Vec<u8> {
    let mut rng = SplitMix64(seed);
    let mut bytes = vec![0u8; total_bytes];
    let mut i = 0;
    while i < tile_bytes {
        let word = rng.next_u64().to_le_bytes();
        let take = (tile_bytes - i).min(8);
        bytes[i..i + take].copy_from_slice(&word[..take]);
        i += take;
    }
    fill_row_scales(&mut bytes[tile_bytes..], outputs);
    bytes
}

fn make_repeating_half_k_payload(
    k: usize,
    n: usize,
    bits: usize,
    total_bytes: usize,
    seed: u64,
) -> Vec<u8> {
    // Repeat one rich pseudo-random 16x16 tile across every tile
    // so K-blocks [0..K/2) and [K/2..K) decode identically regardless of [k,n] vs [n,k] tile
    // packing, while preserving distinct non-zero weights across rows/columns inside each tile.
    let one_tile = tile_bytes(bits).unwrap();
    let tile_bytes = (k / 16) * (n / 16) * one_tile;
    let tile_pattern = make_payload_bytes(one_tile, one_tile, 16, seed);
    let mut bytes = vec![0u8; total_bytes];
    let mut off = 0;
    while off < tile_bytes {
        let take = (tile_bytes - off).min(one_tile);
        bytes[off..off + take].copy_from_slice(&tile_pattern[..take]);
        off += take;
    }
    fill_row_scales(&mut bytes[tile_bytes..], n);
    bytes
}

fn header_bytes_for_live(live: usize, bucket: usize) -> [u8; 16] {
    let hdr = if live == 0 {
        DecodeStepHeader::new_zero_for_test(bucket, false).expect("valid zero-live test header")
    } else {
        DecodeStepHeader::new(live, bucket, false).expect("valid live_rows header")
    };
    assert_eq!(hdr.live_rows, live as u32);
    assert_eq!(
        hdr.stripe2_live_rows,
        (live as u32).saturating_sub(TRELLIS_LIVE_MAX_ROWS as u32)
    );
    *hdr.as_bytes()
}

fn upload_step_header(
    lib: &NativeLibrary,
    header_buf: CuteafdDeviceBuffer,
    live: usize,
    bucket: usize,
    stream: *mut c_void,
) -> AnyResult<()> {
    let bytes = header_bytes_for_live(live, bucket);
    // SAFETY: header_buf is a 16-byte device allocation ordered on `stream`.
    unsafe { lib.copy_h2d_ordered(header_buf, &bytes, stream) }
}

fn check_bf16_output(
    label: &str,
    actual: &[u16],
    expected: &[u16],
    live: usize,
    bucket: usize,
    width: usize,
    sentinel: u16,
) -> AnyResult<(usize, usize)> {
    ensure!(actual.len() == bucket * width, "{label}: actual len mismatch");
    ensure!(expected.len() == live * width, "{label}: expected len mismatch");
    let active = live * width;
    let mut diffs = 0usize;
    let mut nonzero = 0usize;
    let mut neg_zero = 0usize;
    for i in 0..active {
        let a = actual[i];
        let e = expected[i];
        ensure!(
            bf16_is_finite(e),
            "{label}: eager reference non-finite BF16 0x{e:04x} at elem {i} (live={live}, bucket={bucket})"
        );
        ensure!(
            bf16_is_finite(a),
            "{label}: graph output non-finite BF16 0x{a:04x} at elem {i} (live={live}, bucket={bucket})"
        );
        if a != e {
            if diffs == 0 {
                eprintln!(
                    "  FIRST BF16 DIFF in {label} (live={live}, bucket={bucket}) elem={i} (row={}, col={}): actual=0x{a:04x} expected=0x{e:04x}",
                    i / width,
                    i % width
                );
            }
            diffs += 1;
        }
        if bf16_is_nonzero(a) {
            nonzero += 1;
        }
        if a == BF16_NEG_ZERO {
            neg_zero += 1;
        }
    }
    ensure!(
        diffs == 0,
        "{label}: {diffs} BF16 bitwise diffs at live={live}, bucket={bucket}"
    );
    let mut leaks = 0usize;
    for i in active..(bucket * width) {
        if actual[i] != sentinel {
            if leaks == 0 {
                eprintln!(
                    "  FIRST BF16 TAIL LEAK in {label} (live={live}, bucket={bucket}) elem={i} (row={}, col={}): got=0x{:04x} sentinel=0x{sentinel:04x}",
                    i / width,
                    i % width,
                    actual[i]
                );
            }
            leaks += 1;
        }
    }
    ensure!(
        leaks == 0,
        "{label}: {leaks} BF16 tail leaks at live={live}, bucket={bucket}"
    );
    Ok((nonzero, neg_zero))
}

fn check_f32_output(
    label: &str,
    actual: &[u32],
    expected: &[u32],
    live: usize,
    bucket: usize,
    width: usize,
    sentinel: u32,
) -> AnyResult<(usize, usize)> {
    ensure!(actual.len() == bucket * width, "{label}: actual len mismatch");
    ensure!(expected.len() == live * width, "{label}: expected len mismatch");
    let active = live * width;
    let mut diffs = 0usize;
    let mut nonzero = 0usize;
    let mut neg_zero = 0usize;
    for i in 0..active {
        let a = actual[i];
        let e = expected[i];
        ensure!(
            f32::from_bits(e).is_finite(),
            "{label}: eager reference non-finite F32 0x{e:08x} at elem {i} (live={live}, bucket={bucket})"
        );
        ensure!(
            f32::from_bits(a).is_finite(),
            "{label}: graph output non-finite F32 0x{a:08x} at elem {i} (live={live}, bucket={bucket})"
        );
        if a != e {
            if diffs == 0 {
                eprintln!(
                    "  FIRST F32 DIFF in {label} (live={live}, bucket={bucket}) elem={i} (row={}, col={}): actual=0x{a:08x} expected=0x{e:08x}",
                    i / width,
                    i % width
                );
            }
            diffs += 1;
        }
        if (a & 0x7FFF_FFFF) != 0 {
            nonzero += 1;
        }
        if a == 0x8000_0000 {
            neg_zero += 1;
        }
    }
    ensure!(
        diffs == 0,
        "{label}: {diffs} F32 bitwise diffs at live={live}, bucket={bucket}"
    );
    let mut leaks = 0usize;
    for i in active..(bucket * width) {
        if actual[i] != sentinel {
            if leaks == 0 {
                eprintln!(
                    "  FIRST F32 TAIL LEAK in {label} (live={live}, bucket={bucket}) elem={i} (row={}, col={}): got=0x{:08x} sentinel=0x{sentinel:08x}",
                    i / width,
                    i % width,
                    actual[i]
                );
            }
            leaks += 1;
        }
    }
    ensure!(
        leaks == 0,
        "{label}: {leaks} F32 tail leaks at live={live}, bucket={bucket}"
    );
    Ok((nonzero, neg_zero))
}

#[derive(Debug)]
struct StandaloneCaseReport {
    shape: String,
    bits: usize,
    codebook: String,
    side: usize,
    k: usize,
    n: usize,
    splits: usize,
    fused_only: bool,
    thresholds: Vec<usize>,
    replays: usize,
    relocation_checks: usize,
    splits1_neg_zero_eager: Option<usize>,
    splits1_neg_zero_graph: Option<usize>,
    tp2_reduce_replays: usize,
}

#[derive(Debug)]
struct GroupedCaseReport {
    shape: String,
    bits: usize,
    codebook: String,
    k: usize,
    n: usize,
    thresholds: Vec<usize>,
    replays: usize,
    relocation_checks: usize,
}

fn run_standalone_case(
    lib: &NativeLibrary,
    programs: &Programs<'_>,
    policy: DenseTrellisPolicy,
    include_b80: bool,
    test_tp2_reduce: bool,
    stream: *mut c_void,
) -> AnyResult<StandaloneCaseReport> {
    let k = policy.input;
    let n = policy.output;
    let bits = policy.bits;
    let side = policy.side;
    let splits = k.div_ceil(1024);
    let shape_label = format!(
        "{} (K={} N={} bits={} cb={} side={} splits={})",
        policy.shape, k, n, bits, policy.codebook, side, splits
    );

    let max_rows = TRELLIS_LIVE_STRIPED_MAX_ROWS;
    let mut dispatch = DenseTrellisDispatch::load_base_only(
        programs,
        policy.clone(),
        max_rows,
        TrellisDType::Bf16,
    )?;
    let route = if side == 1 {
        TrellisRoute::Local
    } else {
        TrellisRoute::Core
    };
    // Phase 2 public admission: `bind_live` admits wide 65..=128 via Option A2-a two-stripe 64+64.
    // `bind_live` automatically requires `output_live` whenever an unfused `TrellisRoute::Local`
    // core is bound. Only pass `require_output_live = true` for `side == 2` shapes whose manifest
    // includes a `trellis_output_*_live` twin (so we also exercise `output_live` / `reduce_output_live`),
    // never for fused-only `side == 1` shapes (`glmf` `fitq_plain8` fused K8 applies `svh` inside the fused kernel).
    let has_output_live_twin = programs.contains(&format!("{}_live", policy.output_program));
    let bind_issues = dispatch.bind_live(
        programs,
        route,
        &[64, 96, 128],
        side == 2 && has_output_live_twin,
    );
    ensure!(
        bind_issues.is_empty(),
        "{shape_label}: public bind_live failed with issues: {bind_issues:?}"
    );
    let fused_only = dispatch.has_fused_live() && !dispatch.has_unfused_live();

    ensure!(
        TRELLIS_LIVE_WIDE_ADMITTED,
        "Phase 2 requires TRELLIS_LIVE_WIDE_ADMITTED == true"
    );
    if !fused_only {
        ensure!(
            dispatch.live_covers(route, 96) && dispatch.live_covers(route, 128),
            "{shape_label}: public live_covers(96/128) must be true in Phase 2"
        );
        ensure!(
            !dispatch.live_covers(route, 129),
            "{shape_label}: public live_covers(129) must fail closed"
        );
        ensure!(
            dispatch.live_covers_striped(route, 128) && !dispatch.live_covers_striped(route, 129),
            "{shape_label}: live_covers_striped(128/129) contract violated"
        );
    } else {
        ensure!(
            dispatch.live_covers(route, 128),
            "{shape_label}: fused K8 live twin covers 128 directly"
        );
    }

    let thresholds = dispatch.decode_route_thresholds(route, max_rows)?;
    if !fused_only {
        ensure!(
            thresholds.contains(&TRELLIS_LIVE_MAX_ROWS),
            "{shape_label}: decode_route_thresholds({max_rows}) must emit 64, got {thresholds:?}"
        );
    }

    let ws = dispatch.workspace();
    let payload_total = dispatch.native.payload_bytes();
    let tile_bytes = (k / 16) * (n / 16) * tile_bytes(bits).context("standalone tile width")?;

    let input_dev = OwnedDevBuf::alloc(lib, max_rows * k * 2)?;
    let payload_dev = OwnedDevBuf::alloc(lib, payload_total)?;
    let suh_dev = OwnedDevBuf::alloc(lib, k * 2)?;
    let svh_dev = OwnedDevBuf::alloc(lib, n * 2)?;
    let rotated_dev = OwnedDevBuf::alloc(lib, ws.rotated)?;
    let ptr_table_dev = OwnedDevBuf::alloc(lib, ws.pointer_table)?;
    let scales_dev = OwnedDevBuf::alloc(lib, ws.block_scales)?;
    let partial_dev = OwnedDevBuf::alloc(lib, ws.partial)?;
    let fused_dev = OwnedDevBuf::alloc(lib, ws.fused.unwrap_or(64).max(64))?;
    let acc_dev = OwnedDevBuf::alloc(lib, ws.accumulator)?;
    let out_bf16_dev = OwnedDevBuf::alloc(lib, max_rows * n * 2)?;
    let header_dev = OwnedDevBuf::alloc(lib, 16)?;
    let header_ref = DecodeStepHeaderDeviceRef::from_buffer(header_dev.raw())?;

    // Initialize pointer table to rotated_dev base address (reused by both stripes!).
    let ptr_word = (rotated_dev.raw().ptr as u64).to_le_bytes();
    lib.copy_h2d(ptr_table_dev.raw(), &ptr_word)?;

    let seed = (k as u64)
        .wrapping_mul(0x10001)
        .wrapping_add((n as u64).wrapping_mul(0x101))
        .wrapping_add((bits as u64) << 32)
        .wrapping_add(if policy.codebook == "mul1" { 7 } else { 3 });
    let payload_host = make_payload_bytes(tile_bytes, payload_total, n, seed ^ 0xA5A5);
    let suh_host = make_bf16_vector(k, seed ^ 0x1111, 1.0);
    let svh_host = make_bf16_vector(n, seed ^ 0x2222, 1.0);
    let x_all_host = make_bf16_vector(max_rows * k, seed ^ 0x3333, 0.5);

    lib.copy_h2d(payload_dev.raw(), &payload_host)?;
    lib.copy_h2d(suh_dev.raw(), &u16_slice_as_bytes(&suh_host))?;
    lib.copy_h2d(svh_dev.raw(), &u16_slice_as_bytes(&svh_host))?;

    let make_buffers = |rows: usize| -> DenseTrellisBuffers {
        DenseTrellisBuffers {
            input: input_dev.view(rows * k * 2),
            payload: payload_dev.view(payload_total),
            suh: suh_dev.view(k * 2),
            svh: svh_dev.view(n * 2),
            rotated: rotated_dev.view(rows * k * 2),
            pointer_table: ptr_table_dev.view(8),
            scales: scales_dev.view(ws.block_scales),
            partial: partial_dev.view(dispatch.native.partial_bytes(rows)),
            fused: if let Some(fb) = ws.fused {
                fused_dev.view(fb)
            } else {
                CuteafdDeviceBuffer::default()
            },
            accumulator: acc_dev.view(rows * n * 4),
            a8: CuteafdDeviceBuffer::default(),
            a8_decode: CuteafdDeviceBuffer::default(),
        }
    };

    // Fail-closed FFI refusal checks on live GPU handles.
    let overflow_bufs = make_buffers(max_rows);
    let err_129 = if side == 1 {
        dispatch.local_live(
            max_rows + 1,
            overflow_bufs,
            out_bf16_dev.view(max_rows * n * 2),
            Some(header_ref),
            stream,
        )
    } else {
        dispatch.core_live(max_rows + 1, overflow_bufs, Some(header_ref), stream)
    };
    ensure!(
        err_129.is_err(),
        "{shape_label}: rows=129 with Some(header) must fail closed"
    );

    // Overlap check: header aliasing input must fail closed before launching anything.
    let mut aliased = make_buffers(1);
    aliased.input = header_dev.view(16);
    let err_overlap = if side == 1 {
        dispatch.local_live(1, aliased, out_bf16_dev.view(n * 2), Some(header_ref), stream)
    } else {
        dispatch.core_live(1, aliased, Some(header_ref), stream)
    };
    ensure!(
        err_overlap.is_err(),
        "{shape_label}: header overlapping input must fail closed"
    );

    // Precompute exact eager reference outputs for all live in 1..=128.
    let mut eager_bf16: Vec<Vec<u16>> = Vec::with_capacity(max_rows + 1);
    let mut eager_f32: Vec<Vec<u32>> = Vec::with_capacity(max_rows + 1);
    eager_bf16.push(Vec::new());
    eager_f32.push(Vec::new());

    let rot_nan = u16_slice_as_bytes(&vec![BF16_NAN_POISON; max_rows * k]);
    let partial_nan = u32_slice_as_bytes(&vec![F32_NAN_POISON; ws.partial / 4]);
    let fused_nan = ws
        .fused
        .map(|fb| u32_slice_as_bytes(&vec![F32_NAN_POISON; fb / 4]));
    let acc_sentinel_bytes = u32_slice_as_bytes(&vec![F32_SENTINEL; max_rows * n]);
    let bf16_sentinel_bytes = u16_slice_as_bytes(&vec![BF16_SENTINEL; max_rows * n]);

    for live in 1..=max_rows {
        let x_bytes = u16_slice_as_bytes(&x_all_host[..live * k]);
        // SAFETY: ordered uploads and launches on `stream`.
        unsafe {
            lib.copy_h2d_ordered(input_dev.raw(), &x_bytes, stream)?;
        }
        let bufs = make_buffers(live);
        if side == 1 {
            dispatch.local(live, bufs, out_bf16_dev.view(live * n * 2), stream)?;
            let mut raw = vec![0u8; live * n * 2];
            unsafe { lib.copy_d2h(&mut raw, out_bf16_dev.view(live * n * 2), stream)? };
            let vals = bytes_to_u16_vec(&raw);
            ensure!(
                vals.iter().all(|&v| bf16_is_finite(v)),
                "{shape_label}: eager BF16 output non-finite at live={live}"
            );
            ensure!(
                vals.iter().any(|&v| bf16_is_nonzero(v)),
                "{shape_label}: eager BF16 output all-zero at live={live}"
            );
            eager_bf16.push(vals);
        } else {
            dispatch.core(live, bufs, stream)?;
            let mut raw = vec![0u8; live * n * 4];
            unsafe { lib.copy_d2h(&mut raw, acc_dev.view(live * n * 4), stream)? };
            let vals = bytes_to_u32_vec(&raw);
            ensure!(
                vals.iter().all(|&v| f32::from_bits(v).is_finite()),
                "{shape_label}: eager F32 output non-finite at live={live}"
            );
            ensure!(
                vals.iter().any(|&v| (v & 0x7FFF_FFFF) != 0),
                "{shape_label}: eager F32 output all-zero at live={live}"
            );
            eager_f32.push(vals);
        }
    }

    // Check A: Exhaustive 0..=bucket captured CUDA-graph replays across [64, (80), 96, 128]
    // plus alternating shrink/grow on the b128 graph.
    let buckets: Vec<usize> = if include_b80 {
        vec![64, 80, 96, 128]
    } else {
        vec![64, 96, 128]
    };
    let mut replays = 0usize;
    let mut poisoned_input = vec![BF16_NAN_POISON; max_rows * k];

    for &bucket in &buckets {
        let bufs = make_buffers(bucket);
        // Upload a valid initial header before capture (production invariant).
        upload_step_header(lib, header_dev.raw(), bucket, bucket, stream)?;
        // SAFETY: all buffers live through stream synchronize and graph drop.
        let graph = unsafe {
            OwnedGraphExec::capture(lib, stream, || {
                if side == 1 {
                    dispatch.local_live(
                        bucket,
                        bufs,
                        out_bf16_dev.view(bucket * n * 2),
                        Some(header_ref),
                        stream,
                    )?;
                } else {
                    dispatch.core_live(bucket, bufs, Some(header_ref), stream)?;
                }
                Ok(())
            })?
        };

        let mut live_schedule: Vec<usize> = (0..=bucket).collect();
        if bucket == 128 {
            live_schedule.extend_from_slice(SHRINK_GROW_SEQUENCE);
        }

        for live in live_schedule {
            poisoned_input[..live * k].copy_from_slice(&x_all_host[..live * k]);
            poisoned_input[live * k..bucket * k].fill(BF16_NAN_POISON);
            let x_bytes = u16_slice_as_bytes(&poisoned_input[..bucket * k]);
            let rot_bytes = &rot_nan[..bucket * k * 2];
            let part_bytes = &partial_nan[..dispatch.native.partial_bytes(bucket)];

            // SAFETY: stream-ordered uploads & replay on `stream`.
            unsafe {
                upload_step_header(lib, header_dev.raw(), live, bucket, stream)?;
                lib.copy_h2d_ordered(input_dev.raw(), &x_bytes, stream)?;
                lib.copy_h2d_ordered(rotated_dev.raw(), rot_bytes, stream)?;
                lib.copy_h2d_ordered(
                    partial_dev.raw(),
                    part_bytes,
                    stream,
                )?;
                if let Some(fnan) = fused_nan.as_deref() {
                    lib.copy_h2d_ordered(fused_dev.raw(), fnan, stream)?;
                }
                if side == 1 {
                    lib.copy_h2d_ordered(
                        acc_dev.raw(),
                        &acc_sentinel_bytes[..bucket * n * 4],
                        stream,
                    )?;
                    lib.copy_h2d_ordered(
                        out_bf16_dev.raw(),
                        &bf16_sentinel_bytes[..bucket * n * 2],
                        stream,
                    )?;
                } else {
                    lib.copy_h2d_ordered(
                        acc_dev.raw(),
                        &acc_sentinel_bytes[..bucket * n * 4],
                        stream,
                    )?;
                }
                graph.launch(stream)?;
            }

            if side == 1 {
                let mut raw = vec![0u8; bucket * n * 2];
                unsafe { lib.copy_d2h(&mut raw, out_bf16_dev.view(bucket * n * 2), stream)? };
                let actual = bytes_to_u16_vec(&raw);
                let (nz, _) = check_bf16_output(
                    &shape_label,
                    &actual,
                    &eager_bf16[live],
                    live,
                    bucket,
                    n,
                    BF16_SENTINEL,
                )?;
                if live > 0 {
                    ensure!(nz > 0, "{shape_label}: expected nonzero output at live={live}");
                }
            } else {
                let mut raw = vec![0u8; bucket * n * 4];
                unsafe { lib.copy_d2h(&mut raw, acc_dev.view(bucket * n * 4), stream)? };
                let actual = bytes_to_u32_vec(&raw);
                let (nz, _) = check_f32_output(
                    &shape_label,
                    &actual,
                    &eager_f32[live],
                    live,
                    bucket,
                    n,
                    F32_SENTINEL,
                )?;
                if live > 0 {
                    ensure!(nz > 0, "{shape_label}: expected nonzero output at live={live}");
                }
            }
            replays += 1;
        }
        unsafe { lib.cuda_stream_synchronize(stream)? };
        drop(graph);
    }

    // Check B: Row relocation across stripe boundary (0..63 vs 64..127) and scalar thresholds
    // (8/16/32/48) compared bitwise against single-row eager (live=1).
    let probe_row = make_bf16_vector(k, seed ^ 0xBEEF, 0.75);
    let mut reloc_x = make_bf16_vector(max_rows * k, seed ^ 0xCAFE, 0.5);
    for &r in RELOCATION_PROBE_ROWS {
        reloc_x[r * k..(r + 1) * k].copy_from_slice(&probe_row);
    }

    // Compute single-row eager oracle for `probe_row`.
    let probe_bytes = u16_slice_as_bytes(&probe_row);
    unsafe { lib.copy_h2d_ordered(input_dev.raw(), &probe_bytes, stream)? };
    let bufs_1 = make_buffers(1);
    let (oracle_bf16, oracle_f32) = if side == 1 {
        dispatch.local(1, bufs_1, out_bf16_dev.view(n * 2), stream)?;
        let mut raw = vec![0u8; n * 2];
        unsafe { lib.copy_d2h(&mut raw, out_bf16_dev.view(n * 2), stream)? };
        let v = bytes_to_u16_vec(&raw);
        ensure!(v.iter().all(|&x| bf16_is_finite(x)) && v.iter().any(|&x| bf16_is_nonzero(x)));
        (v, Vec::new())
    } else {
        dispatch.core(1, bufs_1, stream)?;
        let mut raw = vec![0u8; n * 4];
        unsafe { lib.copy_d2h(&mut raw, acc_dev.view(n * 4), stream)? };
        let v = bytes_to_u32_vec(&raw);
        ensure!(
            v.iter().all(|&x| f32::from_bits(x).is_finite())
                && v.iter().any(|&x| (x & 0x7FFF_FFFF) != 0)
        );
        (Vec::new(), v)
    };

    let mut relocation_checks = 0usize;
    let reloc_plan: &[(usize, &[usize])] = &[
        (64, &[64]),
        (96, &[65, 72, 80, 96]),
        (128, &[65, 72, 80, 96, 112, 128]),
    ];
    for &(bucket, lives) in reloc_plan {
        let bufs = make_buffers(bucket);
        upload_step_header(lib, header_dev.raw(), bucket, bucket, stream)?;
        let graph = unsafe {
            OwnedGraphExec::capture(lib, stream, || {
                if side == 1 {
                    dispatch.local_live(
                        bucket,
                        bufs,
                        out_bf16_dev.view(bucket * n * 2),
                        Some(header_ref),
                        stream,
                    )?;
                } else {
                    dispatch.core_live(bucket, bufs, Some(header_ref), stream)?;
                }
                Ok(())
            })?
        };
        for &live in lives {
            poisoned_input[..live * k].copy_from_slice(&reloc_x[..live * k]);
            poisoned_input[live * k..bucket * k].fill(BF16_NAN_POISON);
            let x_bytes = u16_slice_as_bytes(&poisoned_input[..bucket * k]);
            unsafe {
                upload_step_header(lib, header_dev.raw(), live, bucket, stream)?;
                lib.copy_h2d_ordered(input_dev.raw(), &x_bytes, stream)?;
                lib.copy_h2d_ordered(rotated_dev.raw(), &rot_nan[..bucket * k * 2], stream)?;
                lib.copy_h2d_ordered(
                    partial_dev.raw(),
                    &partial_nan[..dispatch.native.partial_bytes(bucket)],
                    stream,
                )?;
                lib.copy_h2d_ordered(
                    acc_dev.raw(),
                    &acc_sentinel_bytes[..bucket * n * 4],
                    stream,
                )?;
                if side == 1 {
                    lib.copy_h2d_ordered(
                        out_bf16_dev.raw(),
                        &bf16_sentinel_bytes[..bucket * n * 2],
                        stream,
                    )?;
                }
                graph.launch(stream)?;
            }
            if side == 1 {
                let mut raw = vec![0u8; bucket * n * 2];
                unsafe { lib.copy_d2h(&mut raw, out_bf16_dev.view(bucket * n * 2), stream)? };
                let out = bytes_to_u16_vec(&raw);
                for &r in RELOCATION_PROBE_ROWS.iter().filter(|&&r| r < live) {
                    let row_slice = &out[r * n..(r + 1) * n];
                    ensure!(
                        row_slice == oracle_bf16.as_slice(),
                        "{shape_label}: row relocation mismatch at bucket={bucket}, live={live}, row={r}"
                    );
                    relocation_checks += 1;
                }
            } else {
                let mut raw = vec![0u8; bucket * n * 4];
                unsafe { lib.copy_d2h(&mut raw, acc_dev.view(bucket * n * 4), stream)? };
                let out = bytes_to_u32_vec(&raw);
                for &r in RELOCATION_PROBE_ROWS.iter().filter(|&&r| r < live) {
                    let row_slice = &out[r * n..(r + 1) * n];
                    ensure!(
                        row_slice == oracle_f32.as_slice(),
                        "{shape_label}: row relocation mismatch at bucket={bucket}, live={live}, row={r}"
                    );
                    relocation_checks += 1;
                }
            }
        }
        unsafe { lib.cuda_stream_synchronize(stream)? };
        drop(graph);
    }

    // Check C: Real `-0.0` signed-zero cancellation witness on `splits == 1`.
    // Construct identical K-halves in payload with nonzero exact-cancelling even rows
    // (`x[r, 0..K/2] = +v`, `x[r, K/2..K] = -v`) + non-cancelling odd rows, and alternating
    // `+1.0 / -1.0` `svh` so genuine nonzero dot-product cancellation produces real BF16
    // `-0.0` (`0x8000`) bits in BOTH eager and captured-graph outputs.
    let mut splits1_neg_zero_eager = None;
    let mut splits1_neg_zero_graph = None;
    if splits == 1 && (side == 1 || dispatch.has_output_live()) {
        let half_k = k / 2;
        let cancel_payload =
            make_repeating_half_k_payload(k, n, bits, payload_total, seed ^ 0x5151);
        let suh_ones = vec![BF16_POS_ONE; k];
        let svh_alt: Vec<u16> = (0..n)
            .map(|c| if c % 2 == 0 { BF16_POS_ONE } else { BF16_NEG_ONE })
            .collect();
        let mut cancel_x = vec![0u16; max_rows * k];
        for r in 0..max_rows {
            let half_vec = make_bf16_vector(half_k, seed ^ 0x7777 ^ (r as u64), 0.5);
            for j in 0..half_k {
                let pos = half_vec[j];
                let neg = pos ^ 0x8000; // exact IEEE BF16 negation of nonzero value
                cancel_x[r * k + j] = pos;
                cancel_x[r * k + half_k + j] = if r % 2 == 0 { neg } else { pos };
            }
        }
        lib.copy_h2d(payload_dev.raw(), &cancel_payload)?;
        lib.copy_h2d(suh_dev.raw(), &u16_slice_as_bytes(&suh_ones))?;
        lib.copy_h2d(svh_dev.raw(), &u16_slice_as_bytes(&svh_alt))?;

        let witness_lives = [0usize, 1, 7, 8, 16, 32, 48, 63, 64, 65, 72, 80, 96, 112, 127, 128];
        let mut eager_cancel: std::collections::HashMap<usize, Vec<u16>> =
            std::collections::HashMap::new();
        let mut eager_nz_zeros_128 = 0usize;

        for &live in &witness_lives {
            if live == 0 {
                eager_cancel.insert(0, Vec::new());
                continue;
            }
            let x_bytes = u16_slice_as_bytes(&cancel_x[..live * k]);
            unsafe { lib.copy_h2d_ordered(input_dev.raw(), &x_bytes, stream)? };
            let bufs = make_buffers(live);
            if side == 1 {
                dispatch.local(live, bufs, out_bf16_dev.view(live * n * 2), stream)?;
            } else {
                dispatch.core(live, bufs, stream)?;
                dispatch.output(
                    live,
                    acc_dev.view(live * n * 4),
                    svh_dev.view(n * 2),
                    out_bf16_dev.view(live * n * 2),
                    stream,
                )?;
            }
            let mut raw = vec![0u8; live * n * 2];
            unsafe { lib.copy_d2h(&mut raw, out_bf16_dev.view(live * n * 2), stream)? };
            let vals = bytes_to_u16_vec(&raw);
            let neg_zeros = vals.iter().filter(|&&b| b == BF16_NEG_ZERO).count();
            if live == 128 {
                eager_nz_zeros_128 = neg_zeros;
            }
            ensure!(
                neg_zeros > 0,
                "{shape_label}: splits=1 cancellation witness produced 0 eager -0.0 bits at live={live}"
            );
            eager_cancel.insert(live, vals);
        }

        let mut graph_nz_zeros_128 = 0usize;
        for &bucket in &[64usize, 96, 128] {
            let bufs = make_buffers(bucket);
            upload_step_header(lib, header_dev.raw(), bucket, bucket, stream)?;
            let graph = unsafe {
                OwnedGraphExec::capture(lib, stream, || {
                    if side == 1 {
                        dispatch.local_live(
                            bucket,
                            bufs,
                            out_bf16_dev.view(bucket * n * 2),
                            Some(header_ref),
                            stream,
                        )?;
                    } else {
                        dispatch.core_live(bucket, bufs, Some(header_ref), stream)?;
                        dispatch.output_live(
                            bucket,
                            acc_dev.view(bucket * n * 4),
                            svh_dev.view(n * 2),
                            out_bf16_dev.view(bucket * n * 2),
                            Some(header_ref),
                            stream,
                        )?;
                    }
                    Ok(())
                })?
            };
            for &live in witness_lives.iter().filter(|&&l| l <= bucket) {
                poisoned_input[..live * k].copy_from_slice(&cancel_x[..live * k]);
                poisoned_input[live * k..bucket * k].fill(BF16_NAN_POISON);
                let x_bytes = u16_slice_as_bytes(&poisoned_input[..bucket * k]);
                unsafe {
                    upload_step_header(lib, header_dev.raw(), live, bucket, stream)?;
                    lib.copy_h2d_ordered(input_dev.raw(), &x_bytes, stream)?;
                    lib.copy_h2d_ordered(rotated_dev.raw(), &rot_nan[..bucket * k * 2], stream)?;
                    lib.copy_h2d_ordered(
                        partial_dev.raw(),
                        &partial_nan[..dispatch.native.partial_bytes(bucket)],
                        stream,
                    )?;
                    lib.copy_h2d_ordered(
                        acc_dev.raw(),
                        &acc_sentinel_bytes[..bucket * n * 4],
                        stream,
                    )?;
                    lib.copy_h2d_ordered(
                        out_bf16_dev.raw(),
                        &bf16_sentinel_bytes[..bucket * n * 2],
                        stream,
                    )?;
                    graph.launch(stream)?;
                }
                let mut raw = vec![0u8; bucket * n * 2];
                unsafe { lib.copy_d2h(&mut raw, out_bf16_dev.view(bucket * n * 2), stream)? };
                let actual = bytes_to_u16_vec(&raw);
                let (nz, neg_z) = check_bf16_output(
                    &format!("{shape_label} [splits=1 -0.0 witness]"),
                    &actual,
                    &eager_cancel[&live],
                    live,
                    bucket,
                    n,
                    BF16_SENTINEL,
                )?;
                if live > 0 {
                    ensure!(
                        neg_z > 0,
                        "{shape_label}: splits=1 witness had 0 graph -0.0 bits at bucket={bucket}, live={live}"
                    );
                    if live >= 2 {
                        ensure!(
                            nz > 0,
                            "{shape_label}: splits=1 witness expected nonzero odd-row outputs at live={live}"
                        );
                    }
                }
                if bucket == 128 && live == 128 {
                    graph_nz_zeros_128 = neg_z;
                }
                replays += 1;
            }
            unsafe { lib.cuda_stream_synchronize(stream)? };
            drop(graph);
        }
        ensure!(
            eager_nz_zeros_128 > 0 && graph_nz_zeros_128 == eager_nz_zeros_128,
            "{shape_label}: splits=1 -0.0 witness mismatch eager={eager_nz_zeros_128} graph={graph_nz_zeros_128}"
        );
        splits1_neg_zero_eager = Some(eager_nz_zeros_128);
        splits1_neg_zero_graph = Some(graph_nz_zeros_128);

        // Restore original payload/suh/svh for Check D.
        lib.copy_h2d(payload_dev.raw(), &payload_host)?;
        lib.copy_h2d(suh_dev.raw(), &u16_slice_as_bytes(&suh_host))?;
        lib.copy_h2d(svh_dev.raw(), &u16_slice_as_bytes(&svh_host))?;
    }

    // Check D: Real TP2 core -> F32-to-BF16 -> Bf16F32Add::launch_live -> output_live chain.
    let mut tp2_reduce_replays = 0usize;
    if test_tp2_reduce {
        ensure!(
            side == 2 && dispatch.has_output_live(),
            "{shape_label}: TP2 reduction check requires side=2 and a bound output _live twin"
        );
        let add = lib
            .bf16_f32_add()
            .with_context(|| format!("{shape_label}: failed to initialize bf16_f32_add"))?;
        let payload_r1_dev = OwnedDevBuf::alloc(lib, payload_total)?;
        let suh_r1_dev = OwnedDevBuf::alloc(lib, k * 2)?;
        let rank0_bf16_dev = OwnedDevBuf::alloc(lib, max_rows * n * 2)?;
        let rank1_bf16_dev = OwnedDevBuf::alloc(lib, max_rows * n * 2)?;
        let reduced_f32_dev = OwnedDevBuf::alloc(lib, max_rows * n * 4)?;

        let payload_r1_host = make_payload_bytes(tile_bytes, payload_total, n, seed ^ 0xD0D0);
        let suh_r1_host = make_bf16_vector(k, seed ^ 0xE0E0, 1.0);
        lib.copy_h2d(payload_r1_dev.raw(), &payload_r1_host)?;
        lib.copy_h2d(suh_r1_dev.raw(), &u16_slice_as_bytes(&suh_r1_host))?;

        let make_r1_buffers = |rows: usize| -> DenseTrellisBuffers {
            let mut b = make_buffers(rows);
            b.payload = payload_r1_dev.view(payload_total);
            b.suh = suh_r1_dev.view(k * 2);
            b
        };

        let tp2_lives = [0usize, 1, 8, 32, 63, 64, 65, 80, 96, 112, 127, 128];
        let mut eager_tp2: std::collections::HashMap<usize, Vec<u16>> =
            std::collections::HashMap::new();
        for &live in &tp2_lives {
            if live == 0 {
                eager_tp2.insert(0, Vec::new());
                continue;
            }
            let x_bytes = u16_slice_as_bytes(&x_all_host[..live * k]);
            unsafe { lib.copy_h2d_ordered(input_dev.raw(), &x_bytes, stream)? };
            dispatch.core(live, make_buffers(live), stream)?;
            unsafe {
                lib.cuda_f32_to_bf16_async(
                    acc_dev.view(live * n * 4),
                    rank0_bf16_dev.view(live * n * 2),
                    live * n,
                    stream,
                )?;
            }
            dispatch.core(live, make_r1_buffers(live), stream)?;
            unsafe {
                lib.cuda_f32_to_bf16_async(
                    acc_dev.view(live * n * 4),
                    rank1_bf16_dev.view(live * n * 2),
                    live * n,
                    stream,
                )?;
            }
            dispatch.reduce_output(
                &add,
                live,
                rank0_bf16_dev.view(live * n * 2),
                rank1_bf16_dev.view(live * n * 2),
                reduced_f32_dev.view(live * n * 4),
                svh_dev.view(n * 2),
                out_bf16_dev.view(live * n * 2),
                stream,
            )?;
            let mut raw = vec![0u8; live * n * 2];
            unsafe { lib.copy_d2h(&mut raw, out_bf16_dev.view(live * n * 2), stream)? };
            eager_tp2.insert(live, bytes_to_u16_vec(&raw));
        }

        for &bucket in &[64usize, 96, 128] {
            upload_step_header(lib, header_dev.raw(), bucket, bucket, stream)?;
            let graph = unsafe {
                OwnedGraphExec::capture(lib, stream, || {
                    dispatch.core_live(bucket, make_buffers(bucket), Some(header_ref), stream)?;
                    lib.cuda_f32_to_bf16_async(
                        acc_dev.view(bucket * n * 4),
                        rank0_bf16_dev.view(bucket * n * 2),
                        bucket * n,
                        stream,
                    )?;
                    dispatch.core_live(bucket, make_r1_buffers(bucket), Some(header_ref), stream)?;
                    lib.cuda_f32_to_bf16_async(
                        acc_dev.view(bucket * n * 4),
                        rank1_bf16_dev.view(bucket * n * 2),
                        bucket * n,
                        stream,
                    )?;
                    dispatch.reduce_output_live(
                        &add,
                        bucket,
                        rank0_bf16_dev.view(bucket * n * 2),
                        rank1_bf16_dev.view(bucket * n * 2),
                        reduced_f32_dev.view(bucket * n * 4),
                        svh_dev.view(n * 2),
                        out_bf16_dev.view(bucket * n * 2),
                        Some(header_ref),
                        stream,
                    )?;
                    Ok(())
                })?
            };
            for &live in tp2_lives.iter().filter(|&&l| l <= bucket) {
                poisoned_input[..live * k].copy_from_slice(&x_all_host[..live * k]);
                poisoned_input[live * k..bucket * k].fill(BF16_NAN_POISON);
                let x_bytes = u16_slice_as_bytes(&poisoned_input[..bucket * k]);
                unsafe {
                    upload_step_header(lib, header_dev.raw(), live, bucket, stream)?;
                    lib.copy_h2d_ordered(input_dev.raw(), &x_bytes, stream)?;
                    lib.copy_h2d_ordered(rotated_dev.raw(), &rot_nan[..bucket * k * 2], stream)?;
                    lib.copy_h2d_ordered(
                        partial_dev.raw(),
                        &partial_nan[..dispatch.native.partial_bytes(bucket)],
                        stream,
                    )?;
                    lib.copy_h2d_ordered(
                        acc_dev.raw(),
                        &acc_sentinel_bytes[..bucket * n * 4],
                        stream,
                    )?;
                    lib.copy_h2d_ordered(
                        reduced_f32_dev.raw(),
                        &acc_sentinel_bytes[..bucket * n * 4],
                        stream,
                    )?;
                    lib.copy_h2d_ordered(
                        out_bf16_dev.raw(),
                        &bf16_sentinel_bytes[..bucket * n * 2],
                        stream,
                    )?;
                    graph.launch(stream)?;
                }
                let mut raw = vec![0u8; bucket * n * 2];
                unsafe { lib.copy_d2h(&mut raw, out_bf16_dev.view(bucket * n * 2), stream)? };
                let actual = bytes_to_u16_vec(&raw);
                let (nz, _) = check_bf16_output(
                    &format!("{shape_label} [TP2 core->reduce_output_live]"),
                    &actual,
                    &eager_tp2[&live],
                    live,
                    bucket,
                    n,
                    BF16_SENTINEL,
                )?;
                if live > 0 {
                    ensure!(nz > 0, "{shape_label}: TP2 reduce chain all-zero at live={live}");
                }
                tp2_reduce_replays += 1;
            }
            unsafe { lib.cuda_stream_synchronize(stream)? };
            drop(graph);
        }
        ensure!(
            tp2_reduce_replays > 0,
            "{shape_label}: TP2 reduction check completed 0 replays"
        );
    }

    Ok(StandaloneCaseReport {
        shape: policy.shape,
        bits,
        codebook: policy.codebook,
        side,
        k,
        n,
        splits,
        fused_only,
        thresholds,
        replays,
        relocation_checks,
        splits1_neg_zero_eager,
        splits1_neg_zero_graph,
        tp2_reduce_replays,
    })
}

fn run_grouped_case(
    lib: &NativeLibrary,
    programs: &Programs<'_>,
    base_policy: DenseTrellisPolicy,
    grouped_policy: GroupedPolicy,
    include_b80: bool,
    stream: *mut c_void,
) -> AnyResult<GroupedCaseReport> {
    let grouped = GroupedTrellis::load(programs, &base_policy, &grouped_policy)?;
    let (k, n) = grouped.geometry();
    let bits = grouped.bits();
    let shape_label = format!(
        "{} g4 (K={} N={} bits={} cb={})",
        base_policy.shape, k, n, bits, base_policy.codebook
    );
    let max_rows = TRELLIS_LIVE_STRIPED_MAX_ROWS;

    ensure!(
        TRELLIS_LIVE_WIDE_ADMITTED,
        "Phase 2 requires TRELLIS_LIVE_WIDE_ADMITTED == true"
    );
    ensure!(
        grouped.live_covers(96) && grouped.live_covers(128),
        "{shape_label}: public grouped.live_covers(96/128) must be true in Phase 2"
    );
    ensure!(
        !grouped.live_covers(129),
        "{shape_label}: public grouped.live_covers(129) must fail closed"
    );
    ensure!(
        grouped.live_covers_striped(128) && !grouped.live_covers_striped(129),
        "{shape_label}: grouped.live_covers_striped(128/129) contract violated"
    );
    let thresholds = grouped.decode_route_thresholds(max_rows)?;
    ensure!(
        thresholds.contains(&TRELLIS_LIVE_MAX_ROWS),
        "{shape_label}: grouped decode_route_thresholds({max_rows}) must emit 64, got {thresholds:?}"
    );

    let ws = GroupedWorkspace::new(k, n, max_rows)?;
    let payload_bytes = grouped.payload_bytes;
    let tiles = (k / 16) * (n / 16) * tile_bytes(bits).context("grouped tile width")?;

    let input_dev = OwnedDevBuf::alloc(lib, max_rows * k * 2)?;
    let rotated_dev = OwnedDevBuf::alloc(lib, ws.rotated)?;
    let ptr_table_dev = OwnedDevBuf::alloc(lib, ws.pointer_table)?;
    let scales_dev = OwnedDevBuf::alloc(lib, ws.block_scales)?;
    let partial_dev = OwnedDevBuf::alloc(lib, ws.partial)?;
    let acc_dev = OwnedDevBuf::alloc(lib, ws.accumulator)?;
    let header_dev = OwnedDevBuf::alloc(lib, 16)?;
    let header_ref = DecodeStepHeaderDeviceRef::from_buffer(header_dev.raw())?;

    let ptr_bytes = GroupedWorkspace::pointer_table(rotated_dev.raw())?;
    lib.copy_h2d(ptr_table_dev.raw(), &ptr_bytes)?;

    let seed = (k as u64)
        .wrapping_mul(0x30001)
        .wrapping_add((bits as u64) << 24)
        .wrapping_add(if base_policy.codebook == "mul1" { 13 } else { 5 });

    let mut payloads = Vec::with_capacity(GROUPS);
    let mut suhs = Vec::with_capacity(GROUPS);
    let mut svhs = Vec::with_capacity(GROUPS);
    let mut outs = Vec::with_capacity(GROUPS);
    for g in 0..GROUPS {
        let p_buf = OwnedDevBuf::alloc(lib, payload_bytes)?;
        let suh_buf = OwnedDevBuf::alloc(lib, k * 2)?;
        let svh_buf = OwnedDevBuf::alloc(lib, n * 2)?;
        let out_buf = OwnedDevBuf::alloc(lib, max_rows * n * 2)?;
        let p_host = make_payload_bytes(tiles, payload_bytes, n, seed ^ ((g as u64 + 1) * 0x1111));
        let suh_host = make_bf16_vector(k, seed ^ ((g as u64 + 1) * 0x2222), 1.0);
        let svh_host = make_bf16_vector(n, seed ^ ((g as u64 + 1) * 0x3333), 1.0);
        lib.copy_h2d(p_buf.raw(), &p_host)?;
        lib.copy_h2d(suh_buf.raw(), &u16_slice_as_bytes(&suh_host))?;
        lib.copy_h2d(svh_buf.raw(), &u16_slice_as_bytes(&svh_host))?;
        payloads.push(p_buf);
        suhs.push(suh_buf);
        svhs.push(svh_buf);
        outs.push(out_buf);
    }

    let make_members = |rows: usize| -> [GroupedMember; GROUPS] {
        std::array::from_fn(|g| GroupedMember {
            payload: payloads[g].view(payload_bytes),
            suh: suhs[g].view(k * 2),
            svh: svhs[g].view(n * 2),
            output: outs[g].view(rows * n * 2),
        })
    };

    // Fail-closed rows=129 refusal check.
    let err_129 = grouped.launch_live(
        max_rows + 1,
        input_dev.raw(),
        make_members(max_rows),
        rotated_dev.raw(),
        ptr_table_dev.raw(),
        scales_dev.raw(),
        partial_dev.raw(),
        acc_dev.raw(),
        Some(header_ref),
        stream,
    );
    ensure!(err_129.is_err(), "{shape_label}: grouped rows=129 must fail closed");

    let x_all_host = make_bf16_vector(max_rows * k, seed ^ 0x4444, 0.5);
    let rot_nan = u16_slice_as_bytes(&vec![BF16_NAN_POISON; ws.rotated / 2]);
    let partial_nan = u32_slice_as_bytes(&vec![F32_NAN_POISON; ws.partial / 4]);
    let acc_sentinel = u32_slice_as_bytes(&vec![F32_SENTINEL; ws.accumulator / 4]);
    let bf16_sentinel = u16_slice_as_bytes(&vec![BF16_SENTINEL; max_rows * n]);

    // Precompute exact eager reference across 1..=128 for all 4 groups.
    let mut eager_groups: Vec<[Vec<u16>; GROUPS]> = Vec::with_capacity(max_rows + 1);
    eager_groups.push(std::array::from_fn(|_| Vec::new()));
    for live in 1..=max_rows {
        let x_bytes = u16_slice_as_bytes(&x_all_host[..live * k]);
        unsafe { lib.copy_h2d_ordered(input_dev.raw(), &x_bytes, stream)? };
        grouped.launch(
            live,
            input_dev.view(live * k * 2),
            make_members(live),
            rotated_dev.raw(),
            ptr_table_dev.raw(),
            scales_dev.raw(),
            partial_dev.raw(),
            acc_dev.raw(),
            stream,
        )?;
        let mut group_outs: [Vec<u16>; GROUPS] = std::array::from_fn(|_| Vec::new());
        for g in 0..GROUPS {
            let mut raw = vec![0u8; live * n * 2];
            unsafe { lib.copy_d2h(&mut raw, outs[g].view(live * n * 2), stream)? };
            let vals = bytes_to_u16_vec(&raw);
            ensure!(
                vals.iter().all(|&v| bf16_is_finite(v)) && vals.iter().any(|&v| bf16_is_nonzero(v)),
                "{shape_label}: eager group {g} invalid at live={live}"
            );
            group_outs[g] = vals;
        }
        eager_groups.push(group_outs);
    }

    // Check A: Exhaustive 0..=bucket captured CUDA-graph replays + shrink/grow on b128.
    let buckets: Vec<usize> = if include_b80 {
        vec![64, 80, 96, 128]
    } else {
        vec![64, 96, 128]
    };
    let mut replays = 0usize;
    let mut poisoned_input = vec![BF16_NAN_POISON; max_rows * k];

    for &bucket in &buckets {
        let members = make_members(bucket);
        upload_step_header(lib, header_dev.raw(), bucket, bucket, stream)?;
        let graph = unsafe {
            OwnedGraphExec::capture(lib, stream, || {
                grouped.launch_live(
                    bucket,
                    input_dev.view(bucket * k * 2),
                    members,
                    rotated_dev.raw(),
                    ptr_table_dev.raw(),
                    scales_dev.raw(),
                    partial_dev.raw(),
                    acc_dev.raw(),
                    Some(header_ref),
                    stream,
                )?;
                Ok(())
            })?
        };
        let mut live_schedule: Vec<usize> = (0..=bucket).collect();
        if bucket == 128 {
            live_schedule.extend_from_slice(SHRINK_GROW_SEQUENCE);
        }
        for live in live_schedule {
            poisoned_input[..live * k].copy_from_slice(&x_all_host[..live * k]);
            poisoned_input[live * k..bucket * k].fill(BF16_NAN_POISON);
            let x_bytes = u16_slice_as_bytes(&poisoned_input[..bucket * k]);
            unsafe {
                upload_step_header(lib, header_dev.raw(), live, bucket, stream)?;
                lib.copy_h2d_ordered(input_dev.raw(), &x_bytes, stream)?;
                lib.copy_h2d_ordered(rotated_dev.raw(), &rot_nan, stream)?;
                lib.copy_h2d_ordered(partial_dev.raw(), &partial_nan, stream)?;
                lib.copy_h2d_ordered(acc_dev.raw(), &acc_sentinel, stream)?;
                for g in 0..GROUPS {
                    lib.copy_h2d_ordered(
                        outs[g].raw(),
                        &bf16_sentinel[..bucket * n * 2],
                        stream,
                    )?;
                }
                graph.launch(stream)?;
            }
            for g in 0..GROUPS {
                let mut raw = vec![0u8; bucket * n * 2];
                unsafe { lib.copy_d2h(&mut raw, outs[g].view(bucket * n * 2), stream)? };
                let actual = bytes_to_u16_vec(&raw);
                let (nz, _) = check_bf16_output(
                    &format!("{shape_label} group={g}"),
                    &actual,
                    &eager_groups[live][g],
                    live,
                    bucket,
                    n,
                    BF16_SENTINEL,
                )?;
                if live > 0 {
                    ensure!(nz > 0, "{shape_label} group={g}: all-zero output at live={live}");
                }
            }
            replays += 1;
        }
        unsafe { lib.cuda_stream_synchronize(stream)? };
        drop(graph);
    }

    // Check B: Row relocation across stripe boundary & scalar thresholds on all 4 groups.
    let probe_row = make_bf16_vector(k, seed ^ 0xBEEF, 0.75);
    let mut reloc_x = make_bf16_vector(max_rows * k, seed ^ 0xCAFE, 0.5);
    for &r in RELOCATION_PROBE_ROWS {
        reloc_x[r * k..(r + 1) * k].copy_from_slice(&probe_row);
    }
    let probe_bytes = u16_slice_as_bytes(&probe_row);
    unsafe { lib.copy_h2d_ordered(input_dev.raw(), &probe_bytes, stream)? };
    grouped.launch(
        1,
        input_dev.view(k * 2),
        make_members(1),
        rotated_dev.raw(),
        ptr_table_dev.raw(),
        scales_dev.raw(),
        partial_dev.raw(),
        acc_dev.raw(),
        stream,
    )?;
    let mut oracle_groups: [Vec<u16>; GROUPS] = std::array::from_fn(|_| Vec::new());
    for g in 0..GROUPS {
        let mut raw = vec![0u8; n * 2];
        unsafe { lib.copy_d2h(&mut raw, outs[g].view(n * 2), stream)? };
        oracle_groups[g] = bytes_to_u16_vec(&raw);
    }

    let mut relocation_checks = 0usize;
    for &(bucket, lives) in &[
        (64usize, &[64usize][..]),
        (96, &[65, 72, 80, 96]),
        (128, &[65, 72, 80, 96, 112, 128]),
    ] {
        let members = make_members(bucket);
        upload_step_header(lib, header_dev.raw(), bucket, bucket, stream)?;
        let graph = unsafe {
            OwnedGraphExec::capture(lib, stream, || {
                grouped.launch_live(
                    bucket,
                    input_dev.view(bucket * k * 2),
                    members,
                    rotated_dev.raw(),
                    ptr_table_dev.raw(),
                    scales_dev.raw(),
                    partial_dev.raw(),
                    acc_dev.raw(),
                    Some(header_ref),
                    stream,
                )?;
                Ok(())
            })?
        };
        for &live in lives {
            poisoned_input[..live * k].copy_from_slice(&reloc_x[..live * k]);
            poisoned_input[live * k..bucket * k].fill(BF16_NAN_POISON);
            let x_bytes = u16_slice_as_bytes(&poisoned_input[..bucket * k]);
            unsafe {
                upload_step_header(lib, header_dev.raw(), live, bucket, stream)?;
                lib.copy_h2d_ordered(input_dev.raw(), &x_bytes, stream)?;
                lib.copy_h2d_ordered(rotated_dev.raw(), &rot_nan, stream)?;
                lib.copy_h2d_ordered(partial_dev.raw(), &partial_nan, stream)?;
                lib.copy_h2d_ordered(acc_dev.raw(), &acc_sentinel, stream)?;
                for g in 0..GROUPS {
                    lib.copy_h2d_ordered(
                        outs[g].raw(),
                        &bf16_sentinel[..bucket * n * 2],
                        stream,
                    )?;
                }
                graph.launch(stream)?;
            }
            for g in 0..GROUPS {
                let mut raw = vec![0u8; bucket * n * 2];
                unsafe { lib.copy_d2h(&mut raw, outs[g].view(bucket * n * 2), stream)? };
                let out = bytes_to_u16_vec(&raw);
                for &r in RELOCATION_PROBE_ROWS.iter().filter(|&&r| r < live) {
                    ensure!(
                        &out[r * n..(r + 1) * n] == oracle_groups[g].as_slice(),
                        "{shape_label} group={g}: relocation mismatch at bucket={bucket}, live={live}, row={r}"
                    );
                    relocation_checks += 1;
                }
            }
        }
        unsafe { lib.cuda_stream_synchronize(stream)? };
        drop(graph);
    }

    Ok(GroupedCaseReport {
        shape: base_policy.shape,
        bits,
        codebook: base_policy.codebook,
        k,
        n,
        thresholds,
        replays,
        relocation_checks,
    })
}

fn require_env_file(name: &str) -> AnyResult<PathBuf> {
    let value = std::env::var_os(name).with_context(|| {
        format!("{name} must be set to an installed file when running --ignored GPU selftest")
    })?;
    let path = PathBuf::from(value);
    ensure!(
        path.is_file(),
        "{name} points to {} which does not exist",
        path.display()
    );
    Ok(path)
}

#[test]
#[ignore = "requires an SM120/SM121 GPU and linked libcuteafd_native.so + PROGRAMS.json; run with --ignored"]
fn dense_trellis_two_stripe_gpu_selftest() -> AnyResult<()> {
    let _ledger = crate::memory_ledger::test_guard();
    let lib_path = require_env_file("CUTEAFD_NATIVE_LIB")?;
    let manifest_path = require_env_file("CUTEAFD_PROGRAM_MANIFEST")?;

    // SAFETY: user explicitly pointed CUTEAFD_NATIVE_LIB at a built coordinator DSO.
    let lib = unsafe { NativeLibrary::load(&lib_path)? };
    let device = lib.cuda_get_device()?;
    let info = lib.cuda_device_info(device)?;
    let sms = lib.sm_count()?;
    let programs = lib.programs()?.with_manifest(&manifest_path)?;
    let stream = OwnedStream::create(&lib)?;

    println!(
        "=== dense_trellis Option A2-a Rust FFI GPU Selftest ===\n\
         DSO:      {}\n\
         Manifest: {}\n\
         Device:   {} (cc {}.{}, SMs={})",
        lib_path.display(),
        manifest_path.display(),
        device,
        info.compute_capability_major,
        info.compute_capability_minor,
        sms
    );

    let family = programs.family_metadata("dense_trellis_k6")?;
    let entries = family["row_policies"]
        .as_array()
        .context("dense_trellis_k6.row_policies must be an array")?;

    // Discover and select one compact representative per distinct installed live class:
    // (unfused_vs_fused, bits, codebook, side, splits == 1), preferring shapes whose
    // `output_program` also has a `_live` twin so TP2 reduction coverage is preserved.
    let mut standalone_candidates: Vec<(bool, usize, String, usize, bool, bool, usize, DenseTrellisPolicy)> =
        Vec::new();
    let mut grouped_candidates: Vec<(usize, String, DenseTrellisPolicy, GroupedPolicy)> = Vec::new();
    let mut seen_grouped = BTreeSet::new();

    for entry in entries {
        let mut policy = DenseTrellisPolicy::parse(entry)?;
        for name in [&mut policy.native, &mut policy.native_input, &mut policy.output_program] {
            *name = format!("dense_trellis_k6_{name}");
        }
        for name in [&mut policy.fused_program, &mut policy.fused_f32_program]
            .into_iter()
            .flatten()
        {
            *name = format!("dense_trellis_k6_{name}");
        }
        if let Some(name) = &mut policy.a8_program {
            *name = format!("dense_trellis_k6_{name}");
        }

        let unfused_live_name = format!("{}_live", policy.native);
        let input_live_name = format!("{}_live", policy.native_input);
        let output_live_name = format!("{}_live", policy.output_program);
        let has_output_live = programs.contains(&output_live_name);
        let has_unfused = programs.contains(&unfused_live_name)
            && programs.contains(&input_live_name)
            && (policy.side == 2 || has_output_live);

        let has_fused = policy
            .fused_program_for(TrellisDType::Bf16)
            .is_some_and(|name| programs.contains(&format!("{name}_live")));

        if has_unfused || has_fused {
            let splits1 = policy.input.div_ceil(1024) == 1;
            let cost = policy.input.saturating_mul(policy.output);
            standalone_candidates.push((
                has_unfused,
                policy.bits,
                policy.codebook.clone(),
                policy.side,
                splits1,
                has_output_live,
                cost,
                policy.clone(),
            ));
        }

        if let Some(gp) = GroupedPolicy::parse(entry)? {
            let g_live = programs.contains(&format!("{}_live", gp.native))
                && programs.contains(&format!("{}_live", gp.native_input))
                && programs.contains(&format!("{}_live", gp.output_program));
            let key = (policy.bits, policy.codebook.clone());
            if g_live && seen_grouped.insert(key) {
                grouped_candidates.push((policy.bits, policy.codebook.clone(), policy, gp));
            }
        }
    }

    // Prefer candidates with a live output twin and smallest K*N per (has_unfused, bits, codebook, side, splits1)
    // so every installed class runs fast and exhaustively over 0..=128 without starving TP2 reduction coverage.
    standalone_candidates.sort_by_key(|c| (!c.0, c.1, c.2.clone(), c.3, !c.4, !c.5, c.6));
    let mut selected_standalone = Vec::new();
    let mut seen_classes = BTreeSet::new();
    for (has_unfused, bits, cb, side, splits1, has_output_live, _, policy) in standalone_candidates {
        let key = (has_unfused, bits, cb, side, splits1);
        if seen_classes.insert(key) {
            selected_standalone.push((has_unfused, has_output_live, policy));
        }
    }

    ensure!(
        !selected_standalone.is_empty() || !grouped_candidates.is_empty(),
        "manifest {} contains zero testable dense_trellis *_live programs",
        manifest_path.display()
    );

    let mut standalone_reports = Vec::new();
    let mut tested_b80_standalone = false;
    let mut tested_tp2_reduce = false;
    let mut any_tp2_reduce_eligible = false;

    for (has_unfused, has_output_live, policy) in selected_standalone {
        let include_b80 = has_unfused && !tested_b80_standalone;
        if include_b80 {
            tested_b80_standalone = true;
        }
        let tp2_reduce_eligible = has_unfused && policy.side == 2 && has_output_live;
        if tp2_reduce_eligible {
            any_tp2_reduce_eligible = true;
        }
        let run_tp2 = tp2_reduce_eligible && !tested_tp2_reduce;
        let report =
            run_standalone_case(&lib, &programs, policy, include_b80, run_tp2, stream.raw)?;
        if run_tp2 {
            ensure!(
                report.tp2_reduce_replays > 0,
                "{}: TP2 reduction case was selected but completed 0 replays",
                report.shape
            );
            tested_tp2_reduce = true;
        }
        println!(
            "  PASS standalone: {:<32} bits={} cb={:<11} side={} K={:<5} N={:<6} splits={:<2} mode={:<10} thresh={:?} replays={} reloc={} neg0={:?}/{:?} tp2_reduce={}",
            report.shape,
            report.bits,
            report.codebook,
            report.side,
            report.k,
            report.n,
            report.splits,
            if report.fused_only { "fused_129" } else { "2stripe64" },
            report.thresholds,
            report.replays,
            report.relocation_checks,
            report.splits1_neg_zero_eager,
            report.splits1_neg_zero_graph,
            report.tp2_reduce_replays,
        );
        standalone_reports.push(report);
    }

    if any_tp2_reduce_eligible {
        ensure!(
            tested_tp2_reduce,
            "manifest {} had TP2-reduce-eligible shapes but recorded 0 TP2 reduction replays",
            manifest_path.display()
        );
    }

    let mut grouped_reports = Vec::new();
    for (idx, (_, _, base_policy, gp)) in grouped_candidates.into_iter().enumerate() {
        let report = run_grouped_case(&lib, &programs, base_policy, gp, idx == 0, stream.raw)?;
        println!(
            "  PASS grouped g4: {:<32} bits={} cb={:<11} K={:<5} N={:<6} thresh={:?} replays={} reloc={}",
            report.shape,
            report.bits,
            report.codebook,
            report.k,
            report.n,
            report.thresholds,
            report.replays,
            report.relocation_checks,
        );
        grouped_reports.push(report);
    }

    let total_replays: usize = standalone_reports
        .iter()
        .map(|r| r.replays + r.tp2_reduce_replays)
        .sum::<usize>()
        + grouped_reports.iter().map(|r| r.replays).sum::<usize>();
    let total_reloc: usize = standalone_reports
        .iter()
        .map(|r| r.relocation_checks)
        .sum::<usize>()
        + grouped_reports.iter().map(|r| r.relocation_checks).sum::<usize>();

    let total_tp2_reduce: usize = standalone_reports
        .iter()
        .map(|r| r.tp2_reduce_replays)
        .sum();

    println!(
        "=== SUMMARY: {} standalone + {} grouped classes PASSED | total_replays={} | tp2_reduce_replays={} | relocation_checks={} | bit_diffs=0 | tail_leaks=0 | non_finite=0 ===",
        standalone_reports.len(),
        grouped_reports.len(),
        total_replays,
        total_tp2_reduce,
        total_reloc
    );
    Ok(())
}
