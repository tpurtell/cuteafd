use super::*;

/// The RFC R3 golden plane (`bms_layout.py`, pure Python): 4 heads x 64 means covering exact
/// eighths with ties, NaN and `-0.0` (head 0), `f32::MAX` and `-inf` (head 1), inexact tenths
/// (head 2) and an FP16-subnormal scale (head 3).
const GOLDEN_HEX: &str = concat!(
    "d9510a600ca42eb63fc740ea620c941da52ec640ea62fb730ca42ec640d951ea",
    "0000007090000000000000000000000000000000000000000000000000000000",
    "09f7f6e6e5d5d4c4c3b3b2a2a191706f6f5e5e4d4d3c3c2b2b1a1a09f7f6e6e5",
    "ea621dc43fea621dc540fba32ed641fca32ed6510cb43fea621dc43fea621dc5",
    "0034ff7bf23103000000000000000000",
);

fn golden_means() -> Vec<f32> {
    let mut means = Vec::with_capacity(256);
    for head in 0..4i64 {
        for d in 0..64i64 {
            means.push(match head {
                0 => ((d * 37) % 29 - 14) as f32 / 8.0,
                1 => ((d * 37 + 11) % 29 - 14) as f32 / 8.0,
                2 => (((d * 13) % 27 - 13) as f64 * 0.1) as f32,
                _ => (((d * 7) % 23 - 11) as f64 * 1e-7) as f32,
            });
        }
    }
    means[5] = f32::NAN;
    means[6] = -0.0;
    means[64 + 7] = f32::MAX;
    means[64 + 9] = f32::NEG_INFINITY;
    means
}

fn hex(bytes: &[u8]) -> String { bytes.iter().map(|b| format!("{b:02x}")).collect() }

/// Deterministic means in `[-span, span]` (a 64-bit LCG).
fn means(count: usize, seed: u64, span: f32) -> Vec<f32> {
    let mut state = seed;
    (0..count).map(|_| {
        state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * span
    }).collect()
}

#[test]
fn golden_plane_matches_the_rfc_reference() {
    let plane = BmsHeaderPlane::at(0, 4, 64);
    assert_eq!(plane.span.bytes, 144);
    let mut record = vec![0xA5; 144];
    plane.encode(&golden_means(), &mut record);
    assert_eq!(hex(&record), GOLDEN_HEX);
    let scales: Vec<u16> = (0..4).map(|h| {
        let s = plane.head_scale(h);
        u16::from_le_bytes([record[s.offset], record[s.offset + 1]])
    }).collect();
    // 1.75 / 7 = 0.25 exactly; 2^126 / 7 clamps to 65504; 1.3 / 7 rounds up; 11e-7 / 7 is 3 x 2^-24.
    assert_eq!(scales, [0x3400, 0x7BFF, 0x31F2, 0x0003]);
}

#[test]
fn all_zero_headers_decode_to_positive_zero() {
    // The open-page invariant: zeroed header bytes read as exact +0.0 (never -0.0) in every plane.
    for header in [GqaBmsHeader::new(GqaBmsKvLayout::I4m, 8, 128, 128), GqaBmsHeader::new(GqaBmsKvLayout::I8I4m, 8, 128, 128),
        GqaBmsHeader::new(GqaBmsKvLayout::I4m, 4, 192, 128)] {
        let record = vec![0u8; header.record_bytes];
        for plane in header.k.into_iter().chain([header.v]) {
            let mut out = vec![f32::NAN; plane.heads * plane.dims];
            plane.decode(&record, &mut out);
            assert!(out.iter().all(|v| v.to_bits() == 0), "{plane:?}");
        }
    }
    let mla = BmsHeaderPlane::mla();
    let mut out = vec![f32::NAN; 512];
    mla.decode(&[0u8; 272], &mut out);
    assert!(out.iter().all(|v| v.to_bits() == 0));
    // Zero, -0.0 and NaN means seal to the all-zero bytes an open page already holds.
    for value in [0.0, -0.0, f32::NAN] {
        let mut record = vec![0xFF; 272];
        mla.encode(&[value; 512], &mut record);
        assert!(record.iter().all(|&b| b == 0), "{value}");
    }
    // A nonzero scale with code 0 is also +0.0.
    let mut codes = [0u8; 1];
    let bits = SealKvI4::encode_head(&[7.0, -0.0], &mut codes);
    let mut out = [f32::NAN; 2];
    SealKvI4::decode_head(&codes, bits, &mut out);
    assert_eq!((out[0], out[1].to_bits()), (7.0, 0));
}

#[test]
fn round_trip_is_within_half_a_step_and_stable() {
    for (heads, dims, span) in [(8, 128, 3.0), (1, 512, 0.02), (4, 192, 400.0), (2, 64, 1e-5)] {
        let plane = BmsHeaderPlane::at(0, heads, dims);
        let input = means(heads * dims, (heads * dims) as u64, span);
        let mut record = vec![0u8; plane.span.bytes];
        plane.encode(&input, &mut record);
        let mut decoded = vec![0.0; input.len()];
        plane.decode(&record, &mut decoded);
        for (head, (x, y)) in input.chunks_exact(dims).zip(decoded.chunks_exact(dims)).enumerate() {
            let s = plane.head_scale(head);
            let scale = f16_bits_to_f32(u16::from_le_bytes([record[s.offset], record[s.offset + 1]]));
            let max_abs = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(scale >= max_abs / 7.0, "the scale rounds up: {scale} vs {max_abs}");
            for (&x, &y) in x.iter().zip(y) {
                assert!((x - y).abs() <= scale * 0.500_1, "{x} -> {y} at {scale}");
                assert!(y.abs() <= 7.0 * scale);
            }
        }
        // Decoded means are fixed points: re-encoding gives the same bytes.
        let mut again = vec![0u8; plane.span.bytes];
        plane.encode(&decoded, &mut again);
        assert_eq!(again, record, "{heads}x{dims}");
    }
}

#[test]
fn nan_and_big_values_are_sanitized_like_k1() {
    assert_eq!(SealKvI4::sanitize(f32::NAN).to_bits(), 0);
    assert_eq!(SealKvI4::sanitize(-0.0).to_bits(), 0);
    assert_eq!(SealKvI4::sanitize(f32::INFINITY), 2f32.powi(126));
    assert_eq!(SealKvI4::sanitize(-f32::MAX), -2f32.powi(126));
    assert_eq!(SealKvI4::sanitize(-3.5), -3.5);
    // A head at the clamp: scale is FP16 max, the extremes are +-7, everything small is 0.
    let mut codes = [0u8; 2];
    let bits = SealKvI4::encode_head(&[f32::INFINITY, -2f32.powi(126), 1e30, f32::NAN], &mut codes);
    assert_eq!(bits, 0x7BFF);
    assert_eq!(codes, [0x97, 0x07]);
    let mut out = [0.0; 4];
    SealKvI4::decode_head(&codes, bits, &mut out);
    assert_eq!(out, [458_528.0, -458_528.0, 458_528.0, 0.0]);
    // NaN never sets the scale: the head scales by its finite values.
    let bits = SealKvI4::encode_head(&[f32::NAN, 7.0], &mut codes[..1]);
    assert_eq!((bits, codes[0]), (0x3C00, 0x70));
    // Tiny means clamp the scale to the smallest FP16 subnormal.
    assert_eq!(SealKvI4::scale_bits(1e-30), 0x0001);
    assert_eq!(SealKvI4::scale_bits(7.0 * 2f32.powi(-24)), 0x0001);
    assert_eq!(SealKvI4::scale_bits(0.0), 0x0000);
}

#[test]
fn scales_round_up_to_fp16() {
    // Every finite FP16 is its own round-up; the next FP32 above it rounds to the next FP16.
    for bits in 1u16..=0x7BFF {
        let value = f16_bits_to_f32(bits);
        assert_eq!(f32_to_f16_bits_rp(value), bits);
        if bits < 0x7BFF { assert_eq!(f32_to_f16_bits_rp(f32::from_bits(value.to_bits() + 1)), bits + 1); }
    }
    assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
    assert_eq!(f16_bits_to_f32(0x0001), 2f32.powi(-24));
    assert_eq!(f16_bits_to_f32(0x8000).to_bits(), 0x8000_0000);
    assert_eq!(SealKvI4::scale_bits(7.0), 0x3C00);
    assert_eq!(SealKvI4::scale_bits(1.3), 0x31F2);
    assert!(f16_bits_to_f32(0x31F2) >= 1.3 / 7.0 && f16_bits_to_f32(0x31F1) < 1.3 / 7.0);
}

#[test]
fn nibbles_are_twos_complement_low_nibble_even() {
    for q in -7i8..=7 {
        assert_eq!(SealKvI4::value(SealKvI4::nibble(q)), q);
        // The kernel's XOR 0x8 gives offset-binary q + 8.
        assert_eq!(i16::from(SealKvI4::nibble(q) ^ 0x8), i16::from(q) + 8);
    }
    assert_eq!((SealKvI4::nibble(0), SealKvI4::nibble(-1), SealKvI4::nibble(-7), SealKvI4::nibble(7)), (0x0, 0xF, 0x9, 0x7));
    assert_eq!(SealKvI4::value(0x8), -8);
    // Channel 0 (even) is the low nibble, channel 1 the high nibble.
    let mut codes = [0u8; 2];
    let bits = SealKvI4::encode_head(&[7.0, -7.0, -1.0, 3.0], &mut codes);
    assert_eq!((bits, codes), (0x3C00, [0x97, 0x3F]));
    let mut out = [0.0; 4];
    SealKvI4::decode_head(&codes, bits, &mut out);
    assert_eq!(out, [7.0, -7.0, -1.0, 3.0]);
    // Half-way codes round to even.
    let bits = SealKvI4::encode_head(&[3.5, 0.5, 7.0, -2.5], &mut codes);
    assert_eq!((bits, codes), (0x3C00, [0x04, 0xE7]));
}

#[test]
fn header_offsets_match_the_rfc_table() {
    let header = GqaBmsHeader::new(GqaBmsKvLayout::I4m, 8, 128, 128);
    let k = header.k.unwrap();
    let range = |offset, bytes| KvByteRange { offset, bytes };
    assert_eq!((k.span, k.codes, k.scales), (range(0, 528), range(0, 512), range(512, 16)));
    assert_eq!((header.v.span, header.v.codes, header.v.scales), (range(528, 528), range(528, 512), range(1_040, 16)));
    assert_eq!((k.head_codes(3), k.head_scale(3)), (range(192, 64), range(518, 2)));
    assert_eq!((header.v.head_codes(7), header.v.head_scale(7)), (range(976, 64), range(1_054, 2)));
    assert_eq!(header.record_bytes, 1_056);
    assert_eq!(GqaBmsKvLayout::I4m.header(8, 128, 128), header);
    let v_only = GqaBmsHeader::new(GqaBmsKvLayout::I8I4m, 8, 128, 128);
    assert_eq!((v_only.k, v_only.v.span, v_only.v.scales, v_only.record_bytes), (None, range(0, 528), range(512, 16), 528));
    // Planes are 16 B aligned, so unaligned head counts pad each plane.
    let one = GqaBmsHeader::new(GqaBmsKvLayout::I4m, 1, 128, 128);
    assert_eq!((one.k.unwrap().span, one.v.span, one.record_bytes), (range(0, 80), range(80, 80), 160));
    let mimo = GqaBmsHeader::new(GqaBmsKvLayout::I4m, 4, 192, 128);
    assert_eq!((mimo.k.unwrap().span, mimo.v.span, mimo.v.scales), (range(0, 400), range(400, 272), range(656, 8)));
    let mla = BmsHeaderPlane::mla();
    assert_eq!((mla.span, mla.codes, mla.scales), (range(0, 272), range(0, 256), range(256, 2)));
}

#[test]
#[should_panic(expected = "16 B aligned")]
fn header_planes_start_aligned() { let _ = BmsHeaderPlane::at(8, 1, 128); }

#[test]
fn block_means_scale_first_and_never_overflow() {
    let big = 2f32.powi(126);
    // All +-2^126 (and +-inf, which sanitizes to it): no overflow, the mean is the bound itself.
    assert_eq!(bms_block_mean(&[big; 16]).to_bits(), 0x7E80_0000);
    assert_eq!(bms_block_mean(&[f32::NEG_INFINITY; 16]).to_bits(), 0xFE80_0000);
    assert_eq!(bms_block_mean(&[f32::MAX; 16]), big);
    let mut mixed = [big; 16];
    mixed[8..].fill(-big);
    assert_eq!(bms_block_mean(&mixed).to_bits(), 0);
    // Any mix of extreme values stays finite and within the bound.
    for seed in 0..64 {
        let row: [f32; 16] = means(16, seed, 1.0).iter().map(|v| if *v >= 0.0 { f32::MAX } else { -big * v.abs() })
            .collect::<Vec<_>>().try_into().unwrap();
        let mean = bms_block_mean(&row);
        assert!(mean.is_finite() && mean.abs() <= big, "{row:?} -> {mean}");
    }
    // NaN and -0.0 count as +0.0: the odd rows are NaN, the even rows 0, 2, .., 14.
    let row: [f32; 16] = std::array::from_fn(|t| if t % 2 == 1 { f32::NAN } else { t as f32 });
    assert_eq!(bms_block_mean(&row), 3.5);
    assert_eq!(bms_block_mean(&[-0.0; 16]).to_bits(), 0);
    // The tree runs in index order: (2^24 + 1 + 1) stays 2^24 + 2 only when paired as written.
    let mut order = [0.0f32; 16];
    order[0] = 2f32.powi(28);
    order[1] = 16.0;
    order[2] = 16.0;
    assert_eq!(bms_block_mean(&order), 2f32.powi(24));
    order[3] = 16.0;
    assert_eq!(bms_block_mean(&order), 2f32.powi(24) + 2.0);
    // Subnormal scaled values (|x| < 2^-122) round on their own: 3 x 2^-146 / 16 is 1.5 ulps,
    // which ties to 2 ulps, so the tree gives 32 ulps where sum-then-scale gives 24
    // (`bms_layout.py`). The tree is the definition.
    let tiny = f32::from_bits(0x18); // 3 x 2^-146 = 24 x 2^-149
    assert_eq!(bms_block_mean(&[tiny; 16]).to_bits(), 0x20);
    assert_eq!((16.0 * tiny * 0.0625).to_bits(), 0x18);
}
