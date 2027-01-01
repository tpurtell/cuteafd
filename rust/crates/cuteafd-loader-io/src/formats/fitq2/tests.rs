use super::*;
use fixture::*;
use serde_json::json;
use std::fs;

fn load(dir: &Path, bytes: &[u8]) -> Result<Manifest> {
    Manifest::read(dir, Forms::default(), bytes, &fs::read(dir.join(INDEX))?, None)
}

#[test]
fn duplicate_keys_after_unescaping() {
    assert!(unique_json(br#"{"outer":[{"a":1,"\u0061":2}]}"#).is_err());
}

#[test]
fn sharding_preserves_identity_and_program() {
    let open = |split| {
        let dir = tempfile::tempdir().unwrap();
        generate(dir.path(), split);
        load(dir.path(), &fs::read(dir.path().join(MANIFEST)).unwrap()).unwrap()
    };
    let a = open(false);
    let b = open(true);
    assert_eq!(a.weights_sha256, b.weights_sha256);
    assert_eq!(a.records.len(), 4);
    for (key, r) in a.records {
        let s = &b.records[&key];
        assert_eq!(r.kind, s.kind);
        assert_eq!(r.shape, s.shape);
        for (k, p) in r.parts {
            assert_eq!(p.byte_length, s.parts[&k].byte_length);
        }
    }
}

#[test]
fn opaque_weights_bind_only_the_addendum() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let mut root = generate(d, false);
    let mut add = json!({"schema":"cuteafd-fitq-v1","required_features":[],"source":{"repo":"test","revision":"pin"},"base":{"snapshot":VERSION,"spec_revision":"future","weights_sha256":root["meta"]["weights_sha256"]}});
    let read = |v: &Value| {
        Manifest::read(
            d,
            Forms::default(),
            &fs::read(d.join(MANIFEST)).unwrap(),
            &fs::read(d.join(INDEX)).unwrap(),
            Some(v.to_string().as_bytes()),
        )
    };
    read(&add).unwrap();
    add["reply_ref"] = json!({"source":{}});
    assert!(read(&add).is_err());
    add["reply_ref"] = Value::Null;
    add["base"]["weights_sha256"] = "0".repeat(64).into();
    assert!(read(&add).is_err());
    root["meta"]["signature"] = "opaque".into();
    root["meta"]["snapshot"] = "future".into();
    root["optional_extensions"] = json!({"extra":true});
    load(d, &serde_json::to_vec_pretty(&root).unwrap()).unwrap();
}

#[test]
fn reject_metadata_before_mapping() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let original = generate(d, false);
    for (path, value) in [
        ("version", json!(1)),
        ("format", json!("other")),
        ("tile_order", json!("other")),
        ("meta/snapshot", json!(false)),
        ("meta/names/head", json!("")),
        ("meta/names/extra", json!("x")),
        ("meta/required_features", json!(["unknown"])),
        ("meta/partial", json!({})),
        ("meta/trim", json!({})),
        ("meta/sizes", json!(null)),
        ("meta/stats", json!({})),
        ("meta/shards/0/file", json!("../x")),
        ("meta/shards/0/bytes", json!(1)),
        ("meta/shards/0/data_offset", json!(256)),
        ("tensors/input/n", json!(128)),
        ("tensors/input/block", json!(64)),
        ("tensors/model.norm.weight/kind", json!("packedrow")),
        ("tensors/model.norm.weight/kind", json!("int8row")),
        ("tensors/model.norm.weight/parts/data", json!("a")),
        ("tensors/model.layers.0.k_proj.weight/rot_out", json!(1)),
    ] {
        let mut root = original.clone();
        let mut node = &mut root;
        for key in path.split('/') {
            node = if key == "0" {
                &mut node[0]
            } else {
                &mut node[key]
            };
        }
        *node = value;
        assert!(
            load(d, &serde_json::to_vec(&root).unwrap()).is_err(),
            "{path}"
        );
    }
    for (field, v) in [
        ("rot_in", json!(1)),
        ("rot_in", json!(256)),
        ("rot_out", json!(64)),
        ("shape", json!([16, 256])),
        ("unit", json!(1.0)),
        ("sign_in", json!(null)),
        ("sign_in", json!("model.norm.weight")),
        ("tile_order", json!("output_major")),
        ("code", json!("fq1p5")),
        ("code", json!("t2")),
        ("code", json!("t6")),
    ] {
        let mut r = original.clone();
        r["tensors"]["model.layers.0.q_proj.weight"][field] = v;
        assert!(
            load(d, &serde_json::to_vec(&r).unwrap()).is_err(),
            "{field}"
        );
    }
    assert!(Manifest::read(
        d,
        Forms::default(),
        &fs::read(d.join(MANIFEST)).unwrap(),
        br#"{"weight_map":{}}"#,
        None
    )
    .is_err());
}

#[test]
fn reject_malformed_headers() {
    for edit in [
        (|h: &mut Value| h["a"]["dtype"] = "I32".into()) as fn(&mut Value),
        |h| h["b"]["shape"] = json!([256]),
        |h| h["d"]["data_offsets"][0] = 0.into(),
        |h| h["a"]["data_offsets"][1] = 1.into(),
        |h| h["__fitq_shard_pad"]["dtype"] = "I8".into(),
        |h| {
            let pad = h
                .as_object_mut()
                .unwrap()
                .remove("__fitq_shard_pad")
                .unwrap();
            h["extra"] = pad;
        },
        |h| h["__metadata__"]["format"] = "other".into(),
    ] {
        let dir = tempfile::tempdir().unwrap();
        generate_with(dir.path(), false, edit);
        assert!(load(dir.path(), &fs::read(dir.path().join(MANIFEST)).unwrap()).is_err());
    }
}

#[test]
fn shard_final_padding_accepts_16384_and_rejects_over_16384() {
    // Use split shard 1, which contains only exact BF16 tensor `h`. Sizing `h` to
    // `(16384 - data_offset) / 2` BF16 elements lands `pad_start` right on a 16 KiB file boundary,
    // matching stock `fitq` v2.0.3 emitting a full 16384-byte `__fitq_shard_pad`.
    for (pad_len, ok) in [(16384usize, true), (32768usize, false)] {
        let dir = tempfile::tempdir().unwrap();
        let mut root = generate(dir.path(), true);
        let shard1 = dir.path().join("model-00002-of-00002.safetensors");
        let data_offset = 512usize;
        let h_bytes = 16384 - data_offset;
        let h_elems = h_bytes / 2;
        let header = json!({
            "__metadata__": {"format": "fitq", "version": VERSION, "tile_order": "input_major", "manifest": MANIFEST},
            "h": {"dtype": "BF16", "shape": [h_elems], "data_offsets": [0, h_bytes]},
            "__fitq_shard_pad": {"dtype": "U8", "shape": [pad_len], "data_offsets": [h_bytes, h_bytes + pad_len]},
        });
        let mut raw = serde_json::to_vec(&header).unwrap();
        assert!(raw.len() <= data_offset - 8 && data_offset - 8 - raw.len() < 256);
        raw.resize(data_offset - 8, b' ');
        let total_bytes = data_offset + h_bytes + pad_len;
        let mut out = Vec::with_capacity(total_bytes);
        out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
        out.extend_from_slice(&raw);
        out.resize(total_bytes, 0);
        fs::write(&shard1, &out).unwrap();
        root["tensors"]["model.norm.weight"]["shape"] = json!([h_elems]);
        root["meta"]["shards"][1]["bytes"] = json!(total_bytes);
        root["meta"]["shards"][1]["data_offset"] = json!(data_offset);
        let res = load(dir.path(), &serde_json::to_vec(&root).unwrap());
        if ok {
            res.expect("exact 16384-byte __fitq_shard_pad must be accepted");
        } else {
            let err = format!("{:#}", res.unwrap_err());
            assert!(err.contains("invalid final padding"), "{err}");
        }
    }
}

/// The headers are read at the same time, and still the first refused shard in the manifest's order is named.
#[test]
fn the_first_refused_shard_is_named() {
    let dir = tempfile::tempdir().unwrap();
    let mut root = generate(dir.path(), true);
    let refusal = |root: &Value| format!("{:#}", load(dir.path(), &serde_json::to_vec(root).unwrap()).unwrap_err());
    let files = root["meta"]["shards"].as_array().unwrap().iter().map(|s| s["file"].as_str().unwrap().to_owned()).collect::<Vec<_>>();
    assert!(files.len() > 1);
    let whole = fs::read(dir.path().join(&files[0])).unwrap();
    for file in &files { fs::write(dir.path().join(file), b"x").unwrap(); }
    let first = format!("{}: invalid shard size", files[0]);
    assert_eq!(refusal(&root), first);
    root["meta"]["shards"][1]["file"] = json!("../x");
    let index = fs::read_to_string(dir.path().join(INDEX)).unwrap();
    fs::write(dir.path().join(INDEX), index.replace(&files[1], "../x")).unwrap();
    assert_eq!(refusal(&root), first);
    fs::write(dir.path().join(&files[0]), whole).unwrap();
    assert_eq!(refusal(&root), "invalid FITQ shard filename ../x");
}

/// Headers that are too large together are read one by one, with the same entries and the same first refusal.
#[test]
fn headers_over_the_limit_together_are_read_one_by_one() {
    use crate::catalog::MAX_JSON_BYTES;
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let original = generate(d, true);
    let shards = |root: &Value| serde_json::from_value::<Vec<storage::Shard>>(root["meta"]["shards"].clone()).unwrap();
    let all = storage::all_headers(d, &shards(&original)).unwrap();
    assert_eq!(all.len(), 2);
    for (at_once, shard) in all.into_iter().zip(shards(&original)) {
        assert_eq!(format!("{:?}", at_once.unwrap()), format!("{:?}", storage::headers(d, &shard).unwrap()));
    }

    let field = |i: usize, name: &str| original["meta"]["shards"][i][name].as_u64().unwrap();
    let files = [0, 1].map(|i| original["meta"]["shards"][i]["file"].as_str().unwrap().to_owned());
    let whole = fs::read(d.join(&files[0])).unwrap();
    let rest = MAX_JSON_BYTES - field(0, "data_offset");
    // The second shard's declared offset and size, whether all are read at once, and how the shard is refused.
    for (offset, bytes, at_once, refused) in [
        (rest, u64::MAX, true, format!("{}: invalid shard size", files[1])),
        (rest + 1, u64::MAX, false, format!("{}: invalid shard size", files[1])),
        (u64::MAX, u64::MAX, false, format!("{}: invalid shard size", files[1])),
        (u64::MAX, field(1, "bytes"), false, "invalid shard data_offset".to_owned()),
    ] {
        let mut root = original.clone();
        root["meta"]["shards"][1]["data_offset"] = offset.into();
        root["meta"]["shards"][1]["bytes"] = bytes.into();
        assert_eq!(storage::all_headers(d, &shards(&root)).is_some(), at_once, "{offset}");
        let refusal = || format!("{:#}", load(d, &serde_json::to_vec(&root).unwrap()).unwrap_err());
        assert_eq!(refusal(), refused);
        fs::write(d.join(&files[0]), b"x").unwrap();
        assert_eq!(refusal(), format!("{}: invalid shard size", files[0]));
        fs::write(d.join(&files[0]), &whole).unwrap();
    }

    // The name is refused before the offset.
    let mut root = original.clone();
    root["meta"]["shards"][1]["file"] = json!("../x");
    root["meta"]["shards"][1]["data_offset"] = u64::MAX.into();
    let index = fs::read_to_string(d.join(INDEX)).unwrap().replace(&files[1], "../x");
    fs::write(d.join(INDEX), index).unwrap();
    assert_eq!(format!("{:#}", load(d, &serde_json::to_vec(&root).unwrap()).unwrap_err()), "invalid FITQ shard filename ../x");
}

#[test]
fn a8_dispatch_distinguishes_absent_null_and_explicit() {
    assert_eq!(A8Block::parse(&json!({})).unwrap(), A8Block::Default);
    for v in [json!(null), json!(16), json!(128), json!(256)] {
        let state = A8Block::parse(&json!({"a8_block_size":v})).unwrap();
        assert_eq!(state.require_a8().is_ok(), v == 128);
        assert_eq!(state == A8Block::WholeToken, v.is_null());
    }
    for v in [json!(8), json!(33), json!(128.0), json!(false)] {
        assert!(A8Block::parse(&json!({"a8_block_size":v})).is_err());
    }
}

#[test]
fn lsb_signs_and_plain8_inverse() {
    let bits: Vec<u8> = (0..16).collect();
    let signs = unpack_signs(&bits, 128).unwrap();
    assert_eq!(&signs[8..18], &[-1, 1, 1, 1, 1, 1, 1, 1, 1, -1]);
    let rows: Vec<u8> = (0..128 * 256).map(|i| (i % 251) as u8).collect();
    let tiled = retile_plain8(&rows, 128, 256).unwrap();
    for (i, b) in rows.iter().enumerate() {
        let (n, k) = (i / 256, i % 256);
        let tile = (k / 16) * 8 + n / 16;
        // #1056 MC n-order lane re-tile: output 8*h + g, input 4*c + v -> lane = 4*g + c, slot = 4*h + v.
        let lane = (n % 8) * 4 + (k % 16) / 4;
        let slot = ((n % 16) / 8) * 4 + (k % 4);
        assert_eq!(tiled[tile * 256 + lane * 8 + slot], *b);
    }
}

#[test]
fn snapshot_strings_are_provenance() {
    let dir = tempfile::tempdir().unwrap();
    generate_with(dir.path(), false, |h| {
        h["__metadata__"]["version"] = "future".into()
    });
    load(dir.path(), &fs::read(dir.path().join(MANIFEST)).unwrap()).unwrap();
    let cfg = json!({"quantization_config":{"quant_method":"fitq","version":"future","tile_order":"input_major","manifest":MANIFEST}});
    check_config(&cfg).unwrap();
}

#[test]
fn check_every_program_and_version_guard() {
    use crate::formats::exl3_storage::tile_bytes;
    let cfg = json!({"quantization_config":{"quant_method":"fitq","version":VERSION,"tile_order":"input_major","manifest":MANIFEST}});
    check_config(&cfg).unwrap();
    for field in ["quant_method", "tile_order", "manifest"] {
        let mut invalid = cfg.clone();
        invalid["quantization_config"][field] = "invalid".into();
        assert!(check_config(&invalid).is_err());
    }
    for name in [
        "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4",
        "fq4p5", "fq5", "fq5p5", "fq6",
    ] {
        let (marker, w, unit) = code(name).unwrap();
        assert_eq!(tile_bytes(marker as usize), w * 4, "{name}");
        assert_eq!(fitq2_code_tile_bytes(name), Some(w * 4), "{name}");
        assert_eq!(fitq2_marker_tile_bytes(marker), Some(w * 4), "{name}");
        // The routed kernels read fp32(unit) / 2 from the Q row-scale header (#1052).
        if let Some(factor) = crate::formats::exl3_storage::fitq_fixed_factor(marker as usize) {
            assert_eq!(factor, (f32::from_bits(unit) * 0.5).to_bits(), "{name}");
        }
    }
    for (name, marker) in [("fq0p5", 20050), ("fq0p75", 20075), ("fq1", 20100), ("fq1p25", 20125),
        ("fq1p5", 20150), ("fq1p75", 20175)] {
        assert_eq!(code(name).unwrap().0, marker);
        assert_eq!(fitq2_low_code_marker(name).map(|(m, w)| (m, w)), Some((marker, code(name).unwrap().1)));
    }
    for name in ["t2", "t3", "t4", "t5", "t6", "fq7", "fq0p25"] {
        assert!(code(name).is_err(), "{name}");
    }
}

#[test]
fn reject_ambiguous_json_and_invalid_padding() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let mut root = generate(d, false);
    let mut bytes = serde_json::to_vec(&root).unwrap();
    bytes.push(b' ');
    load(d, &bytes).unwrap();
    root["meta"].as_object_mut().unwrap().remove("partial");
    assert!(load(d, &serde_json::to_vec(&root).unwrap()).is_err());
    let mut root = generate(d, false);
    root["meta"]["optional_extensions"] = json!({"signature":"0".repeat(64)});
    load(d, &serde_json::to_vec(&root).unwrap()).unwrap();
    let index = fs::read_to_string(d.join(INDEX)).unwrap();
    let duplicate = index.replacen(
        r#""a":"model.safetensors""#,
        r#""a":"model.safetensors","a":"model.safetensors""#,
        1,
    );
    assert!(Manifest::read(
        d,
        Forms::default(),
        &serde_json::to_vec(&root).unwrap(),
        duplicate.as_bytes(),
        None
    )
    .is_err());
    generate_with(d, false, |h| {
        let pad = h
            .as_object_mut()
            .unwrap()
            .remove("__fitq_shard_pad")
            .unwrap();
        h["__fitq_pad_bad"] = pad;
    });
    assert!(load(d, &fs::read(d.join(MANIFEST)).unwrap()).is_err());
}

#[test]
fn sign_unpack_f16_roundtrip_high_bit_refusal_and_identity_dedup() {
    use crate::formats::dense_trellis::validate_fitq_input_signs;

    // 1. Exact LSB-first unpack to F16 (+1.0 = 0x3c00, -1.0 = 0xbc00) and round-trip.
    for n in [1usize, 7, 31, 32, 33, 64, 128, 256] {
        let words = n.div_ceil(32);
        let mut bits = vec![0u8; words * 4];
        for i in 0..n {
            if (i * 7 + 3) % 5 < 2 {
                bits[i / 8] |= 1u8 << (i % 8);
            }
        }
        let unpacked = unpack_signs_f16(&bits, n).unwrap();
        assert_eq!(unpacked.len(), n * 2);
        validate_fitq_input_signs("fitq2", &unpacked).unwrap();
        for i in 0..n {
            let bit = (bits[i / 8] >> (i % 8)) & 1;
            let half = u16::from_le_bytes([unpacked[2 * i], unpacked[2 * i + 1]]);
            assert_eq!(
                half,
                if bit == 0 {
                    SIGN_POS_F16_BITS
                } else {
                    SIGN_NEG_F16_BITS
                },
                "n={n}, i={i}"
            );
        }
        let mut repacked = vec![0xAAu8; words * 4];
        pack_signs_f16_into(&unpacked, n, &mut repacked).unwrap();
        assert_eq!(repacked, bits, "round-trip failed for n={n}");

        // Range unpack matches exact subslice of full unpack.
        let lo = n / 3;
        let hi = n - n / 4;
        let mut sub = vec![0u8; (hi - lo) * 2];
        unpack_signs_f16_range_into(&bits, n, lo..hi, &mut sub).unwrap();
        assert_eq!(sub, &unpacked[lo * 2..hi * 2]);

        // Nonzero unused high bit in final U32 word MUST fail closed whenever n % 32 != 0.
        if n % 32 != 0 {
            let mut bad = bits.clone();
            let last_off = words * 4 - 4;
            let mut last = u32::from_le_bytes(bad[last_off..].try_into().unwrap());
            last |= 1u32 << (n % 32);
            bad[last_off..].copy_from_slice(&last.to_le_bytes());
            assert!(
                matches!(
                    unpack_signs_f16(&bad, n),
                    Err(Fitq2TransformError::NonZeroUnusedSignBits { .. })
                ),
                "expected nonzero trailing bit refusal for n={n}"
            );
            assert!(matches!(
                unpack_signs_f16_range_into(&bad, n, 0..1, &mut [0u8; 2]),
                Err(Fitq2TransformError::NonZeroUnusedSignBits { .. })
            ));
        }
    }

    // Reject zero count, wrong length, and non-+-1 F16 bit pattern on pack.
    assert!(matches!(
        unpack_signs_f16(&[], 0),
        Err(Fitq2TransformError::EmptyExtent(_))
    ));
    assert!(matches!(
        unpack_signs_f16(&[0u8; 4], 128),
        Err(Fitq2TransformError::ExtentMismatch { .. })
    ));
    let mut bad_f16 = unpack_signs_f16(&[0u8; 16], 128).unwrap();
    bad_f16[6..8].copy_from_slice(&0x4000u16.to_le_bytes()); // +2.0
    assert!(matches!(
        pack_signs_f16_into(&bad_f16, 128, &mut [0u8; 16]),
        Err(Fitq2TransformError::InvalidSignValue { index: 3, bits: 0x4000 })
    ));
}

#[test]
fn fq6_staged_order_matches_sparkinfer_c5_roundtrips_and_guards_double_staging() {
    // Cross-check every single entry against SparkInfer C5 `b12x/gemm/trellis_linear/_fitq2.py`:
    // FITQ2_FQ6_STAGED_ORDER = tuple(w for g in range(8) for w in (2*g, 2*g+1, 16+4*g, 18+4*g, 17+4*g, 19+4*g))
    let expected_order: Vec<usize> = (0..8)
        .flat_map(|g| [2 * g, 2 * g + 1, 16 + 4 * g, 18 + 4 * g, 17 + 4 * g, 19 + 4 * g])
        .collect();
    assert_eq!(FITQ2_FQ6_STAGED_ORDER.as_slice(), expected_order.as_slice());

    // Build non-trivial multi-tile planar payload where every word is uniquely identifiable.
    let tiles = 5usize;
    let mut planar = Vec::with_capacity(tiles * FITQ2_FQ6_TILE_BYTES);
    for t in 0..tiles {
        for w in 0..FITQ2_FQ6_TILE_WORDS {
            let val = 0xA100_0000u32 | ((t as u32) << 12) | (w as u32);
            planar.extend_from_slice(&val.to_le_bytes());
        }
    }

    let mut staged_once = vec![0u8; planar.len()];
    stage_fq6_tiles_into(&planar, &mut staged_once).unwrap();
    // Exact word-by-word check against SparkInfer formula.
    for t in 0..tiles {
        let base = t * FITQ2_FQ6_TILE_BYTES;
        for (dst_w, &src_w) in expected_order.iter().enumerate() {
            let got = u32::from_le_bytes(
                staged_once[base + dst_w * 4..base + dst_w * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            let want = 0xA100_0000u32 | ((t as u32) << 12) | (src_w as u32);
            assert_eq!(got, want, "tile={t}, dst_w={dst_w}, src_w={src_w}");
        }
    }

    // Exact inverse round-trip.
    let mut roundtrip = vec![0u8; planar.len()];
    unstage_fq6_tiles_into(&staged_once, &mut roundtrip).unwrap();
    assert_eq!(roundtrip, planar);

    // Double-staging guard (Review #3718): applying FITQ2_FQ6_STAGED_ORDER twice MUST produce
    // distinct bytes from both once-staged and raw planar input!
    let mut staged_twice = vec![0u8; planar.len()];
    stage_fq6_tiles_into(&staged_once, &mut staged_twice).unwrap();
    assert_ne!(staged_twice, staged_once, "double-staged fq6 must differ from single-staged");
    assert_ne!(staged_twice, planar, "double-staged fq6 must differ from planar source");

    // stage_tile_words_into applies FITQ2_FQ6_STAGED_ORDER to fq6 (1046),
    // FITQ2_FQ4_STAGED_ORDER (#1056) to fq4 (4), and keeps every other FITQ 2.0
    // packed code — INCLUDING all 6 sub-2-bit low codes (20050..20175) — planar!
    use crate::formats::exl3_storage::{
        FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K2P5, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5,
        FITQ_Q4K6,
    };
    let expected_fq4_order: Vec<usize> = (0..8)
        .flat_map(|g| [2 * g, 2 * g + 1, 16 + 2 * g, 17 + 2 * g])
        .collect();
    assert_eq!(FITQ2_FQ4_STAGED_ORDER.as_slice(), expected_fq4_order.as_slice());

    // Exact word-by-word check, round-trip, and double-staging guard for fq4 (#1056).
    let mut planar_fq4 = Vec::with_capacity(tiles * FITQ2_FQ4_TILE_BYTES);
    for t in 0..tiles {
        for w in 0..FITQ2_FQ4_TILE_WORDS {
            let val = 0xB400_0000u32 | ((t as u32) << 12) | (w as u32);
            planar_fq4.extend_from_slice(&val.to_le_bytes());
        }
    }
    let mut staged_fq4_once = vec![0u8; planar_fq4.len()];
    stage_fq4_tiles_into(&planar_fq4, &mut staged_fq4_once).unwrap();
    for t in 0..tiles {
        let base = t * FITQ2_FQ4_TILE_BYTES;
        for (dst_w, &src_w) in expected_fq4_order.iter().enumerate() {
            let got = u32::from_le_bytes(
                staged_fq4_once[base + dst_w * 4..base + dst_w * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            let want = 0xB400_0000u32 | ((t as u32) << 12) | (src_w as u32);
            assert_eq!(got, want, "fq4 tile={t}, dst_w={dst_w}, src_w={src_w}");
        }
    }
    let mut roundtrip_fq4 = vec![0u8; planar_fq4.len()];
    unstage_fq4_tiles_into(&staged_fq4_once, &mut roundtrip_fq4).unwrap();
    assert_eq!(roundtrip_fq4, planar_fq4);
    let mut staged_fq4_twice = vec![0u8; planar_fq4.len()];
    stage_fq4_tiles_into(&staged_fq4_once, &mut staged_fq4_twice).unwrap();
    assert_ne!(staged_fq4_twice, staged_fq4_once, "double-staged fq4 must differ from single-staged");
    assert_ne!(staged_fq4_twice, planar_fq4, "double-staged fq4 must differ from planar source");

    // Verify all 6 sub-2-bit low-code markers (20000 + 100K) and all standard packed codes.
    let low_specs = [
        ("fq0p5", FITQ2_FQ0P5_MARKER, 16usize),
        ("fq0p75", FITQ2_FQ0P75_MARKER, 24),
        ("fq1", FITQ2_FQ1_MARKER, 32),
        ("fq1p25", FITQ2_FQ1P25_MARKER, 40),
        ("fq1p5", FITQ2_FQ1P5_MARKER, 48),
        ("fq1p75", FITQ2_FQ1P75_MARKER, 56),
    ];
    for (name, marker, expected_bytes) in low_specs {
        assert!(is_low_fitq2_marker(marker));
        assert!(is_packed_fitq2_marker(marker));
        assert_eq!(fitq2_low_code_marker(name), Some((marker, expected_bytes / 4)));
        assert_eq!(fitq2_marker_tile_bytes(marker), Some(expected_bytes));
        assert_eq!(tile_word_transform(marker), Some(TileWordTransform::Planar));
    }

    for marker in [
        FITQ2_FQ0P5_MARKER,
        FITQ2_FQ0P75_MARKER,
        FITQ2_FQ1_MARKER,
        FITQ2_FQ1P25_MARKER,
        FITQ2_FQ1P5_MARKER,
        FITQ2_FQ1P75_MARKER,
        FITQ_FQ2 as u32,
        FITQ_Q3K2P5 as u32,
        FITQ_FQ3 as u32,
        FITQ_Q2K3P5 as u32,
        4,
        FITQ_Q3K4P5 as u32,
        FITQ_Q3K5 as u32,
        FITQ_Q3K5P5 as u32,
        FITQ_Q4K6 as u32,
    ] {
        let len = fitq2_marker_tile_bytes(marker).unwrap();
        let src = patterned_bytes(marker as u64 + 99, "U32", len);
        let mut dst = vec![0u8; len];
        stage_tile_words_into(marker, &src, &mut dst).unwrap();
        if marker == FITQ_Q4K6 as u32 {
            let mut want = vec![0u8; len];
            stage_fq6_tile_bytes(&src, &mut want).unwrap();
            assert_eq!(dst, want);
            assert_ne!(dst, src);
        } else if marker == 4 {
            let mut want = vec![0u8; len];
            stage_fq4_tile_bytes(&src, &mut want).unwrap();
            assert_eq!(dst, want);
            assert_ne!(dst, src);
        } else {
            assert_eq!(dst, src, "non-fq4/fq6 marker {marker} must stay planar");
        }
    }
    assert!(matches!(
        stage_tile_words_into(8, &[1u8; 256], &mut [0u8; 256]),
        Err(Fitq2TransformError::UnsupportedCode { marker: 8 })
    ));
}

#[test]
fn plain8_option_c_lane_order_roundtrip_and_mod16_refusal() {
    // Non-H128 multiples of 16 work at tile transform level and match SparkInfer #1056
    // (`work/claude/fitq2-dense-opt-1056 @ c57f424d`, `PLAIN8_LANE_STEPS`) bit-for-bit:
    // byte `8*l + 4*h + v` is output `16*tj + 8*h + g`, input `16*ti + 4*c + v`,
    // equivalently staged U32 word `2*l + h` is 2.0 step word `32*h + l`.
    for (n, k) in [(16usize, 16usize), (32, 48), (64, 80), (128, 256)] {
        let rows: Vec<u8> = (0..n * k)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 3)) & 0xFF) as u8 | 1)
            .collect();
        let tiled = retile_plain8(&rows, n, k).unwrap();
        assert_eq!(tiled.len(), rows.len());
        let n_tiles = n / 16;
        for ti in 0..k / 16 {
            for tj in 0..n_tiles {
                let tile_off = (ti * n_tiles + tj) * 256;
                for l in 0..32 {
                    let g = l >> 2;
                    let c = l & 3;
                    for h in 0..2 {
                        let step = 32 * h + l;
                        let step_out = step >> 2;
                        let step_in0 = 4 * (step & 3);
                        assert_eq!(step_out, 8 * h + g);
                        assert_eq!(step_in0, 4 * c);
                        for v in 0..4 {
                            let got = tiled[tile_off + 8 * l + 4 * h + v];
                            let want = rows[(16 * tj + 8 * h + g) * k + (16 * ti + 4 * c + v)];
                            assert_eq!(got, want, "n={n}, k={k}, ti={ti}, tj={tj}, l={l}, h={h}");
                        }
                    }
                }
            }
        }
        let mut restored = vec![0u8; rows.len()];
        untile_plain8_into(&tiled, n, k, &mut restored).unwrap();
        assert_eq!(restored, rows);
    }

    // Fail-closed refusal when N % 16 != 0, K % 16 != 0, or zero.
    for (n, k) in [(0, 16), (16, 0), (15, 16), (16, 15), (24, 32), (32, 40), (120, 128)] {
        let rows = vec![1u8; n * k];
        let mut dst = vec![0u8; n * k];
        assert!(
            matches!(
                retile_plain8_into(&rows, n, k, &mut dst),
                Err(Fitq2TransformError::MisalignedDimension { multiple: 16, .. })
            ),
            "expected mod-16 refusal for ({n}, {k})"
        );
        assert!(retile_plain8(&rows, n, k).is_err());
    }
}

#[test]
fn n64_major_expert_restaging_all_tile_widths_streaming_and_mod64_refusal() {
    // Cover EVERY FITQ 2.0 code tile width, explicitly including sub-2-bit 224B fq1p75 (56B/tile),
    // 160B fq1p25 (40B/tile), 96B fq0p75 (24B/tile), and fq2..fq6 + plain8!
    let codes = [
        ("fq0p5", 16usize, 64usize),
        ("fq0p75", 24, 96),
        ("fq1", 32, 128),
        ("fq1p25", 40, 160),
        ("fq1p5", 48, 192),
        ("fq1p75", 56, 224),
        ("fq2", 64, 256),
        ("fq2p5", 80, 320),
        ("fq3", 96, 384),
        ("fq3p5", 112, 448),
        ("fq4", 128, 512),
        ("fq4p5", 144, 576),
        ("fq5", 160, 640),
        ("fq5p5", 176, 704),
        ("fq6", 192, 768),
        ("plain8", 256, 1024),
    ];
    for (name, tbytes, seg_bytes) in codes {
        assert_eq!(fitq2_code_tile_bytes(name), Some(tbytes));
        assert_eq!(tbytes * N64_TILES_PER_GROUP, seg_bytes);
        for (n, k) in [(64usize, 32usize), (128, 64), (192, 48)] {
            let total = (k / 16) * (n / 16) * tbytes;
            let src = patterned_bytes((tbytes * 31 + n * 7 + k) as u64, "U8", total);
            let mut n64 = vec![0u8; total];
            restage_expert_n64_major_into(&src, n, k, tbytes, &mut n64).unwrap();
            // Zero resident byte growth.
            assert_eq!(n64.len(), src.len());

            // Verify exact SparkInfer `cases.py:45` / `routed.py:77` mapping:
            // `[K/16, N/64, 4, tbytes] -> permute(1, 0, 2, 3) -> [N/64, K/16, 4, tbytes]`.
            let k_tiles = k / 16;
            let n_tiles = n / 16;
            for ng in 0..n / 64 {
                for kt in 0..k_tiles {
                    for sub in 0..4 {
                        let nt = ng * 4 + sub;
                        let src_off = (kt * n_tiles + nt) * tbytes;
                        let dst_off = ((ng * k_tiles + kt) * 4 + sub) * tbytes;
                        assert_eq!(
                            &n64[dst_off..dst_off + tbytes],
                            &src[src_off..src_off + tbytes],
                            "code={name} n={n} k={k} ng={ng} kt={kt} sub={sub}"
                        );
                    }
                }
            }

            // Exact bit-for-bit inverse round-trip.
            let mut back = vec![0u8; total];
            restage_expert_n64_major_to_input_major_into(&n64, n, k, tbytes, &mut back).unwrap();
            assert_eq!(back, src, "round-trip mismatch for {name}");

            // Streaming k16-row path matches whole-buffer restage bit-for-bit.
            let mut streamed = vec![0u8; total];
            let row_bytes = n_tiles * tbytes;
            for kt in 0..k_tiles {
                restage_expert_k16_row_n64_major_into(
                    &src[kt * row_bytes..(kt + 1) * row_bytes],
                    kt,
                    k_tiles,
                    n,
                    tbytes,
                    TileWordTransform::Planar,
                    &mut streamed,
                )
                .unwrap();
            }
            assert_eq!(streamed, n64, "streaming row restage mismatch for {name}");
        }
    }

    // Fused fq4 and fq6 word-interleave + N64-major streaming equal sequential stage then restage_n64!
    for (tbytes, transform) in [
        (FITQ2_FQ4_TILE_BYTES, TileWordTransform::Fq4StagedOrder),
        (FITQ2_FQ6_TILE_BYTES, TileWordTransform::Fq6StagedOrder),
    ] {
        let (n, k) = (128usize, 64usize);
        let total = (k / 16) * (n / 16) * tbytes;
        let planar = patterned_bytes(0xF600 + tbytes as u64, "U32", total);
        let mut staged_planar = vec![0u8; total];
        match transform {
            TileWordTransform::Fq4StagedOrder => stage_fq4_tiles_into(&planar, &mut staged_planar).unwrap(),
            TileWordTransform::Fq6StagedOrder => stage_fq6_tiles_into(&planar, &mut staged_planar).unwrap(),
            TileWordTransform::Planar => unreachable!(),
        }
        let mut seq_n64 = vec![0u8; total];
        restage_expert_n64_major_into(&staged_planar, n, k, tbytes, &mut seq_n64).unwrap();
        let mut fused_n64 = vec![0u8; total];
        let row_bytes = (n / 16) * tbytes;
        for kt in 0..k / 16 {
            restage_expert_k16_row_n64_major_into(
                &planar[kt * row_bytes..(kt + 1) * row_bytes],
                kt,
                k / 16,
                n,
                tbytes,
                transform,
                &mut fused_n64,
            )
            .unwrap();
        }
        assert_eq!(fused_n64, seq_n64);
    }

    // Fail-closed refusal when N % 64 != 0 (NEVER pad!).
    for bad_n in [0usize, 16, 32, 48, 80, 96, 112, 144, 190] {
        let total = (32 / 16) * (bad_n / 16) * 56;
        let src = vec![1u8; total];
        let mut dst = vec![0u8; total];
        assert!(
            matches!(
                restage_expert_n64_major_into(&src, bad_n, 32, 56, &mut dst),
                Err(Fitq2TransformError::MisalignedDimension { axis: "N", multiple: 64, .. })
            ),
            "expected N % 64 fail-closed refusal for N={bad_n}"
        );
        assert!(check_n64_major_geometry(bad_n, 32, 56).is_err());
    }
    // Also refuse misaligned K or zero tile_bytes.
    assert!(matches!(
        check_n64_major_geometry(128, 24, 56),
        Err(Fitq2TransformError::MisalignedDimension { axis: "K", multiple: 16, .. })
    ));
    assert!(matches!(
        check_n64_major_geometry(128, 32, 0),
        Err(Fitq2TransformError::EmptyExtent(_))
    ));
}

#[test]
fn dense_shard_staging_matches_dense_trellis_outer_order_with_fitq2_transforms() {
    use crate::formats::{
        dense_trellis::{DenseTrellisCheckpoint, TrellisSide},
        exl3_storage::{core_width, tile_bytes, FITQ_Q4K6},
    };
    let (n, k) = (256usize, 256usize);
    let dummy_suh = vec![0u8; k * 2];
    let dummy_svh = vec![0u8; n * 2];

    for marker in [
        FITQ2_FQ0P5_MARKER,
        FITQ2_FQ0P75_MARKER,
        FITQ2_FQ1_MARKER,
        FITQ2_FQ1P25_MARKER,
        FITQ2_FQ1P5_MARKER,
        FITQ2_FQ1P75_MARKER,
        2020u32,
        10325,
        2030,
        10235,
        4,
        FITQ_Q4K6 as u32,
    ] {
        let tbytes = tile_bytes(marker as usize);
        let src = patterned_bytes(marker as u64 + 7, "U32", (k / 16) * (n / 16) * tbytes);
        let mut pre_staged = vec![0u8; src.len()];
        if marker as usize == FITQ_Q4K6 {
            stage_fq6_tiles_into(&src, &mut pre_staged).unwrap();
        } else if marker == 4 {
            stage_fq4_tiles_into(&src, &mut pre_staged).unwrap();
        } else {
            pre_staged.copy_from_slice(&src);
        }
        let ckpt = DenseTrellisCheckpoint {
            shape: [n, k],
            bits: core_width(marker as usize),
            payload: &pre_staged,
            suh: &dummy_suh,
            svh: &dummy_svh,
        };
        for side in [TrellisSide::Output, TrellisSide::Input] {
            for ranks in [1usize, 2] {
                for rank in 0..ranks {
                    let expected = ckpt.native_shard(side, rank, ranks).unwrap();
                    let mut got = vec![0u8; expected.payload.len()];
                    let shape = stage_dense_packed_shard_into(
                        marker, &src, [n, k], side, rank, ranks, &mut got,
                    )
                    .unwrap();
                    assert_eq!(shape, expected.shape);
                    assert_eq!(got, expected.payload);
                }
            }
        }
    }

    // plain8 dense shard matches retile_plain8 + DenseTrellisCheckpoint::native_shard!
    let rows = patterned_bytes(888, "U8", n * k);
    let retiled = retile_plain8(&rows, n, k).unwrap();
    let ckpt = DenseTrellisCheckpoint {
        shape: [n, k],
        bits: 8,
        payload: &retiled,
        suh: &dummy_suh,
        svh: &dummy_svh,
    };
    for side in [TrellisSide::Output, TrellisSide::Input] {
        for ranks in [1usize, 2] {
            for rank in 0..ranks {
                let expected = ckpt.native_shard(side, rank, ranks).unwrap();
                let mut got = vec![0u8; expected.payload.len()];
                let shape = stage_dense_plain8_shard_into(
                    &rows, [n, k], side, rank, ranks, &mut got,
                )
                .unwrap();
                assert_eq!(shape, expected.shape);
                assert_eq!(got, expected.payload);
            }
        }
    }
}

#[test]
fn unpack_signs_f16_validates_bitset_before_allocating_huge_counts() {
    // Empty or short bitsets with huge `n` (including `usize::MAX / 2` where `2 * n` does not
    // overflow `usize`) MUST fail closed on extent validation BEFORE attempting allocation.
    for huge_n in [usize::MAX / 2, usize::MAX, 1usize << 50, 1usize << 40] {
        assert!(
            matches!(
                unpack_signs_f16(&[], huge_n),
                Err(Fitq2TransformError::ExtentMismatch {
                    what: "sign bitset",
                    actual: 0,
                    ..
                })
            ),
            "empty bitset with huge n={huge_n} must return ExtentMismatch without allocating"
        );
        assert!(
            matches!(
                unpack_signs_f16(&[0u8; 4], huge_n),
                Err(Fitq2TransformError::ExtentMismatch {
                    what: "sign bitset",
                    actual: 4,
                    ..
                })
            ),
            "short bitset with huge n={huge_n} must return ExtentMismatch without allocating"
        );
    }
}

#[test]
fn retile_plain8_validates_geometry_and_extent_before_allocating() {
    let short = [0u8; 16];
    // Overflowing checked_mul(n, k) with valid mod-16 huge dimensions.
    assert!(retile_plain8(&[], usize::MAX & !15, 32).is_err());
    assert!(retile_plain8(&short, usize::MAX & !15, 32).is_err());
    // Non-overflowing huge valid mod-16 dimensions with empty/short `rows`: must fail on extent
    // check BEFORE allocating `n * k` bytes.
    assert!(retile_plain8(&[], 1usize << 30, 1usize << 20).is_err());
    assert!(retile_plain8(&short, 1usize << 30, 1usize << 20).is_err());
    // Misaligned huge dimensions with empty/short `rows`.
    assert!(retile_plain8(&[], (1usize << 40) + 1, 16).is_err());
    assert!(retile_plain8(&short, 16, (1usize << 40) + 7).is_err());
    // Mismatched non-empty `rows` vs smaller valid dimensions.
    let mismatch = vec![0u8; 1024];
    assert!(retile_plain8(&mismatch, 16, 16).is_err());
    assert!(retile_plain8(&mismatch, 15, 16).is_err());
}

#[test]
fn n64_major_parity_golden_matches_production_restage_exact_sha256() {
    use serde::Deserialize;
    use sha2::{Digest, Sha256};
    use std::collections::BTreeSet;

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct GoldenFile {
        schema: String,
        producer: String,
        #[allow(dead_code)]
        producer_commit: String,
        input_rule: String,
        cases: Vec<GoldenCase>,
    }

    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct GoldenCase {
        code: String,
        tile_bytes: usize,
        word_transform: String,
        n: usize,
        k: usize,
        n_groups: usize,
        k_tiles: usize,
        total_bytes: usize,
        input_sha256: String,
        output_sha256: String,
    }

    fn sha256_hex(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    const GOLDEN_JSON: &str =
        include_str!("../../../tests/fixtures/fitq2_n64_major_golden.json");
    let golden: GoldenFile =
        serde_json::from_str(GOLDEN_JSON).expect("parse fitq2_n64_major_golden.json");

    assert_eq!(golden.schema, "fitq2.n64_major.parity_golden.v1");
    assert_eq!(
        golden.producer,
        "cuteafd-loader-io::formats::fitq2::restage_expert_k16_row_n64_major_into"
    );
    assert_eq!(golden.input_rule, "byte[i] = ((i * 131 + 7) & 0xff)");
    // 16 planar widths (fq0p5..fq6 + plain8) + 2 staged-word transforms (fq4, fq6) x 2 shapes = 36.
    assert_eq!(golden.cases.len(), 36);

    let tile_widths: BTreeSet<usize> = golden.cases.iter().map(|c| c.tile_bytes).collect();
    assert_eq!(
        tile_widths,
        BTreeSet::from([
            16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 256,
        ])
    );
    let shapes: BTreeSet<(usize, usize)> = golden.cases.iter().map(|c| (c.n, c.k)).collect();
    assert_eq!(shapes, BTreeSet::from([(128, 32), (192, 48)]));
    let transforms: BTreeSet<&str> = golden
        .cases
        .iter()
        .map(|c| c.word_transform.as_str())
        .collect();
    assert_eq!(
        transforms,
        BTreeSet::from(["planar", "fq4_staged_order", "fq6_staged_order"])
    );

    for case in &golden.cases {
        assert_eq!(
            fitq2_code_tile_bytes(&case.code),
            Some(case.tile_bytes),
            "unexpected tile_bytes for code {}",
            case.code
        );
        assert_eq!(case.n % 64, 0);
        assert_eq!(case.k % 16, 0);
        let n_groups = case.n / 64;
        let k_tiles = case.k / 16;
        let n_tiles = case.n / 16;
        let total_bytes = k_tiles * n_tiles * case.tile_bytes;
        assert_eq!(case.n_groups, n_groups);
        assert_eq!(case.k_tiles, k_tiles);
        assert_eq!(case.total_bytes, total_bytes);

        let raw: Vec<u8> = (0..total_bytes)
            .map(|i| ((i.wrapping_mul(131).wrapping_add(7)) & 0xff) as u8)
            .collect();
        assert_eq!(
            sha256_hex(&raw),
            case.input_sha256,
            "input SHA-256 mismatch for {} ({}, {}x{})",
            case.code,
            case.word_transform,
            case.n,
            case.k
        );

        let word_transform = match case.word_transform.as_str() {
            "planar" => TileWordTransform::Planar,
            "fq4_staged_order" => {
                assert_eq!(case.tile_bytes, FITQ2_FQ4_TILE_BYTES);
                TileWordTransform::Fq4StagedOrder
            }
            "fq6_staged_order" => {
                assert_eq!(case.tile_bytes, FITQ2_FQ6_TILE_BYTES);
                TileWordTransform::Fq6StagedOrder
            }
            other => panic!("unexpected word_transform {other}"),
        };

        // Run CuteAFD's production streaming restager row-by-row into a poison-filled destination.
        let mut dst = vec![0xA5u8; total_bytes];
        let row_bytes = n_tiles * case.tile_bytes;
        for kt in 0..k_tiles {
            restage_expert_k16_row_n64_major_into(
                &raw[kt * row_bytes..(kt + 1) * row_bytes],
                kt,
                k_tiles,
                case.n,
                case.tile_bytes,
                word_transform,
                &mut dst,
            )
            .unwrap();
        }
        assert_eq!(
            sha256_hex(&dst),
            case.output_sha256,
            "output SHA-256 mismatch for {} ({}, {}x{})",
            case.code,
            case.word_transform,
            case.n,
            case.k
        );

        // Cross-check sequential word-staging + whole-expert N64 restage and exact inverse.
        let mut staged_input_major = vec![0x5Au8; total_bytes];
        match word_transform {
            TileWordTransform::Planar => staged_input_major.copy_from_slice(&raw),
            TileWordTransform::Fq4StagedOrder => {
                stage_fq4_tiles_into(&raw, &mut staged_input_major).unwrap();
            }
            TileWordTransform::Fq6StagedOrder => {
                stage_fq6_tiles_into(&raw, &mut staged_input_major).unwrap();
            }
        }
        let mut seq_dst = vec![0x3Cu8; total_bytes];
        restage_expert_n64_major_into(
            &staged_input_major,
            case.n,
            case.k,
            case.tile_bytes,
            &mut seq_dst,
        )
        .unwrap();
        assert_eq!(dst, seq_dst);

        let mut roundtrip = vec![0xC3u8; total_bytes];
        restage_expert_n64_major_to_input_major_into(
            &dst,
            case.n,
            case.k,
            case.tile_bytes,
            &mut roundtrip,
        )
        .unwrap();
        assert_eq!(roundtrip, staged_input_major);
    }
}

/// Refusal text of the package with every form, with one edit to its manifest.
fn refusal(edit: impl Fn(&mut Value)) -> String {
    let dir = tempfile::tempdir().unwrap();
    generate_every_form(dir.path(), json!({}), edit);
    format!("{:#}", open_package(dir.path(), EVERY_FORM).unwrap_err())
}

#[test]
fn package_with_every_form_takes_int8row_head_without_output_rotation_and_unused_vision() {
    let dir = tempfile::tempdir().unwrap();
    generate_every_form(dir.path(), json!({}), |_| {});
    let manifest = open_package(dir.path(), EVERY_FORM).unwrap();
    let record = |name: &str| &manifest.records[name];
    let parts = |name: &str| record(name).parts.iter()
        .map(|(field, part)| (field.clone(), part.shape.clone(), part.byte_length)).collect::<Vec<_>>();
    let part = |field: &str, shape: &[usize], bytes: u64| (field.to_owned(), shape.to_vec(), bytes);

    assert_eq!(record("model.embed_tokens.weight").kind, Kind::Int8Row);
    assert_eq!(parts("model.embed_tokens.weight"), [part("scale", &[128], 256), part("u8", &[128, 256], 32768)]);
    assert_eq!(record("lm_head.weight").kind, Kind::InputRotated { marker: 1046, sign_in: "HEAD.in".into() });
    assert_eq!(parts("lm_head.weight"), [part("s_row", &[128], 512), part("streams", &[16, 8, 48], 24576)]);
    // The core matrix beside them keeps both rotations and the kernels' record.
    assert_eq!(record("model.layers.0.self_attn.o_proj.weight").kind,
        Kind::Linear { marker: 1046, sign_in: "L0.in".into() });

    // 144 values are 4.5 sign words; 16 is the widest rotation that divides them.
    assert_eq!(record("vit.layers.0.mlp.fc1.weight").kind, Kind::Unused);
    assert_eq!(parts("vit.layers.0.mlp.fc1.weight"),
        [part("out_signs", &[5], 20), part("s_row", &[144], 576), part("streams", &[8, 9, 48], 13824)]);
    for name in ["vit.layers.0.mlp.fc2.weight", "vit.layers.0.q_proj.weight", "VIT.in.fc1", "VIT.in.fc2", "VIT.in.q"] {
        assert_eq!(record(name).kind, Kind::Unused, "{name}");
    }
    assert_eq!(parts("VIT.in.fc2"), [part("bits", &[5], 20)]);
    // Exact vision tensors and the signs of used matrices are what they were.
    assert_eq!(record("vit.patch.weight").kind, Kind::Exact);
    assert_eq!(record("L0.in").kind, Kind::Signs);
}

#[test]
fn signs_shared_with_a_used_matrix_stay_signs() {
    let dir = tempfile::tempdir().unwrap();
    generate_every_form(dir.path(), json!({}), |root| {
        root["tensors"]["vit.layers.0.q_proj.weight"]["sign_in"] = "L0.in".into();
    });
    let manifest = open_package(dir.path(), EVERY_FORM).unwrap();
    assert_eq!(manifest.records["L0.in"].kind, Kind::Signs);
    assert_eq!(manifest.records["vit.layers.0.q_proj.weight"].kind, Kind::Unused);
}

/// The test writer pads a shard to 16 KiB. Every data size with four header lengths: in some the pad entry itself
/// moves the data to the boundary.
#[test]
fn the_test_writer_pads_every_shard_size() {
    let dir = tempfile::tempdir().unwrap();
    for blocks in 1..=64 {
        for length in [1, 65, 129, 193] {
            let name = "n".repeat(length);
            let record = json!({"kind":"exact","dtype":"BF16","role":"norm","shape":[128 * blocks]});
            write_package(dir.path(), json!({}), vec![
                (name.as_str(), -1, (record, vec![PartSpec("data", "BF16", vec![128 * blocks], Vec::new())])),
            ], |_| {});
            if let Err(error) = open_package(dir.path(), EVERY_FORM) { panic!("{blocks} blocks, name of {length}: {error:#}"); }
        }
    }
}

/// An unused matrix may have no input rotation. Its record then says `"sign_in": null`.
#[test]
fn an_unused_matrix_without_input_rotation_links_to_no_signs() {
    const NAME: &str = "vit.layers.0.mlp.fc2.weight";
    let dir = tempfile::tempdir().unwrap();
    write_package(dir.path(), json!({}), vec![(NAME, -1, linear_record("fq6", [128, 144], [1, 128], "ignored", 7))], |root| {
        assert_eq!(root["tensors"][NAME].get("sign_in"), Some(&Value::Null));
    });
    let manifest = open_package(dir.path(), EVERY_FORM).unwrap();
    assert_eq!((&manifest.records[NAME].kind, manifest.records.len()), (&Kind::Unused, 1));
    assert_eq!(manifest.records[NAME].parts["streams"].shape, [9, 8, 48]);
}

/// Every form has its own switch, and is refused by name without it.
#[test]
fn a_form_is_taken_only_where_it_is_stated() {
    let (int8row, head, unused) = (
        Forms { int8row_embedding: true, ..Forms::default() },
        Forms { input_rotated_head: true, ..Forms::default() },
        Forms { unused: Some("vit."), ..Forms::default() },
    );
    let vision = ["VIT.in.fc2", "vit.layers.0.mlp.fc1.weight", "vit.layers.0.mlp.fc2.weight"];
    for (names, taken_by, refusals) in [
        (&["model.embed_tokens.weight"][..], int8row, &["storage kind int8row is not supported"][..]),
        (&["lm_head.weight"], head, &["rot_in=128 rot_out=1"]),
        // Which record of the tower is checked first is open.
        (&vision, unused, &["invalid signs block or length", "= 144 must be a positive multiple of 128"]),
    ] {
        let dir = tempfile::tempdir().unwrap();
        generate_every_form(dir.path(), json!({}), |root| {
            root["tensors"].as_object_mut().unwrap().retain(|key, _| names.contains(&key.as_str())
                || !vision.contains(&key.as_str()) && !["lm_head.weight", "model.embed_tokens.weight"].contains(&key.as_str()));
        });
        for forms in [Forms::default(), int8row, head, unused] {
            let error = format!("{:#}", open_package(dir.path(), forms).unwrap_err());
            if forms == taken_by {
                // The records pass. Only the parts of the removed ones are now without an owner.
                assert!(error.contains("orphan weight_map entry"), "{names:?} {forms:?}: {error}");
            } else {
                assert!(names.iter().any(|name| error.contains(name)) && refusals.iter().any(|r| error.contains(r)),
                    "{names:?} {forms:?}: {error}");
            }
        }
    }
}

#[test]
fn every_other_form_is_refused_by_name() {
    let set = |name: &'static str, field: &'static str, value: Value| {
        move |root: &mut Value| root["tensors"][name][field] = value.clone()
    };
    let (core, head, embedding) =
        ("model.layers.0.self_attn.o_proj.weight", "lm_head.weight", "model.embed_tokens.weight");
    let (fc1, fc2) = ("vit.layers.0.mlp.fc1.weight", "vit.layers.0.mlp.fc2.weight");
    for (name, field, value, reason) in [
        (core, "rot_out", json!(1), "rot_in=128 rot_out=1"),
        (core, "rot_out", json!(64), "rot_in=128 rot_out=64"),
        (core, "rot_in", json!(64), "rot_in=64 rot_out=128"),
        (core, "shape", json!([144, 256]), "N = 144 must be a positive multiple of 128"),
        (core, "kind", json!("packedrow"), "storage kind packedrow is not supported"),
        (core, "kind", json!("int8row"), "storage kind int8row is not supported"),
        (head, "rot_out", json!(64), "rot_in=128 rot_out=64"),
        (head, "rot_in", json!(1), "rot_in=1 rot_out=1"),
        (head, "code", json!("fq3"), "non-default unit"),
        (embedding, "kind", json!("packedrow"), "storage kind packedrow is not supported"),
        (embedding, "shape", json!([32768]), "invalid int8row shape"),
        (embedding, "shape", json!([0, 256]), "invalid int8row shape"),
        (embedding, "shape", json!([256, 128]), "dtype or shape mismatch"),
        (embedding, "unit", json!(1.0), "unexpected tensor record fields"),
        (fc1, "rot_out", json!(32), "invalid rot_out for 144 values"),
        (fc1, "rot_out", json!(12), "invalid rot_out for 144 values"),
        (fc1, "kind", json!("packedrow"), "storage kind packedrow is not supported"),
        (fc2, "rot_in", json!(8), "invalid sign_in VIT.in.fc2"),
        (fc2, "rot_in", json!(1), "input signs without an input rotation"),
        (fc2, "shape", json!([128, 136]), "invalid linear shape"),
        ("VIT.in.fc2", "block", json!(32), "invalid block for 144 values"),
        ("L0.in", "block", json!(64), "invalid signs block or length"),
    ] {
        let error = refusal(set(name, field, value.clone()));
        assert!(error.contains(name) && error.contains(reason), "{name} {field}={value}: {error}");
    }
    // fq3 with its own unit: readable, but no decoder and no kernel for a head.
    let error = refusal(|root| {
        root["tensors"]["lm_head.weight"]["code"] = "fq3".into();
        root["tensors"]["lm_head.weight"]["unit"] = f64::from(f32::from_bits(0x3e18a01c)).into();
    });
    assert!(error.contains("lm_head.weight") && error.contains("no decoder for code \"fq3\""), "{error}");
}

/// The host BF16 head decoder covers a subset of the native dense programs.
#[test]
fn head_decoder_and_dense_program_coverage() {
    use crate::formats::exl3_storage::fitq_dense_code;
    for name in ["fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5", "fq3", "fq3p5", "fq4",
        "fq4p5", "fq5", "fq5p5", "fq6"] {
        let marker = code(name).unwrap().0;
        let host = matches!(name, "fq4" | "fq4p5" | "fq5" | "fq5p5" | "fq6");
        assert_eq!(rows::decodes(marker), host, "{name}");
        assert!(fitq_dense_code(marker as usize), "{name}");
    }
    assert!(rows::decodes(8) && fitq_dense_code(8));
}

const KV_A: &str = "model.layers.7.attention.kv_a_proj_with_mqa.weight";
const FC2: &str = "model.visual.blocks.3.mlp.linear_fc2.weight";
/// Named too, but stored as it is: FITQ does that with a matrix whose error is above its limit.
const EXACT_FC2: &str = "model.visual.blocks.4.mlp.linear_fc2.weight";
const NAMED: Forms = Forms { int8row_embedding: false, input_rotated_head: false, mapped_tables: false, native_fq6_vision: false, native_plain8_rot64: false, native_fq6_rot64: &[], ragged_experts: false, block_float: false, unused: None, decoded: &[
    "model.layers.*.attention.kv_a_proj_with_mqa.weight", "model.visual.blocks.*.mlp.linear_fc2.weight"] };

/// `kv_a` beside the `q_a` it shares its input signs with, and a vision matrix whose 144 inputs rotate in blocks of 16.
fn decoded_package(forms: Forms, edit: impl Fn(&mut Value)) -> Result<Manifest> {
    let dir = tempfile::tempdir().unwrap();
    write_package(dir.path(), json!({}), vec![
        ("L7.in", 7, signs_record(256, 128, 11)),
        ("model.layers.7.attention.q_a_proj.weight", 7, linear_record("fq6", [128, 256], [128, 128], "L7.in", 12)),
        (KV_A, 7, linear_record("plain8", [192, 256], [128, 64], "L7.in", 13)),
        ("VISION.in", -1, signs_record(144, 16, 14)),
        (FC2, -1, linear_record("fq6", [48, 144], [16, 1], "VISION.in", 15)),
        (EXACT_FC2, -1, (json!({"kind":"exact","dtype":"BF16","role":"vision","shape":[48,144]}),
            vec![PartSpec("data", "BF16", vec![48, 144], Vec::new())])),
    ], edit);
    open_package(dir.path(), forms)
}

#[test]
fn a_family_names_the_matrices_it_decodes() {
    let manifest = decoded_package(NAMED, |_| {}).unwrap();
    assert_eq!(manifest.records[KV_A].kind,
        Kind::Decoded { marker: 8, rot_in: 128, rot_out: 64, sign_in: "L7.in".into() });
    assert_eq!(manifest.records[FC2].kind,
        Kind::Decoded { marker: 1046, rot_in: 16, rot_out: 1, sign_in: "VISION.in".into() });
    assert_eq!((&manifest.records[EXACT_FC2].kind, manifest.records[EXACT_FC2].kind.encoding()), (&Kind::Exact, None));
    // The encoded matrix beside them is what it was, and so are its signs.
    assert_eq!(manifest.records["model.layers.7.attention.q_a_proj.weight"].kind,
        Kind::Linear { marker: 1046, sign_in: "L7.in".into() });
    assert_eq!(manifest.records["L7.in"].kind, Kind::Signs);

    // A name is taken whole: `*` is one number.
    for name in ["model.layers.7.attention.kv_a_proj_with_mqa.weight.x", "model.layers.7x.attention.kv_a_proj_with_mqa.weight",
        "model.layers..attention.kv_a_proj_with_mqa.weight", "x.model.layers.7.attention.kv_a_proj_with_mqa.weight",
        "model.layers.7.attention.kv_a_proj_with_mqa", "model.layers.7.attention.q_a_proj.weight"] {
        assert!(!NAMED.decoded(name), "{name}");
    }
    assert!(NAMED.decoded("model.layers.71.attention.kv_a_proj_with_mqa.weight"));
}

#[test]
fn decoded_matrices_are_refused_by_name() {
    let refused = |forms: Forms, edit: &dyn Fn(&mut Value), name: &str, reason: &str| {
        let error = format!("{:#}", decoded_package(forms, edit).unwrap_err());
        assert!(error.contains(name) && error.contains(reason), "{name}, {reason}: {error}");
    };
    // Not named by the family: as strict as for every encoded matrix.
    let only = |decoded| Forms { decoded, ..Forms::default() };
    refused(only(&NAMED.decoded[1..]), &|_| {}, KV_A, "N = 192 must be a positive multiple of 128");
    // Which record of the vision matrix is checked first is open.
    let error = format!("{:#}", decoded_package(only(&NAMED.decoded[..1]), |_| {}).unwrap_err());
    assert!(error.contains("VISION.in: invalid signs block") || error.contains(FC2), "{error}");
    let set = |name: &'static str, field: &'static str, value: Value| {
        move |root: &mut Value| root["tensors"][name][field] = value.clone()
    };
    for (name, field, value, reason) in [
        // Blocks that do not divide the side, are no power of two, or that FITQ does not write for these matrices.
        (KV_A, "rot_out", json!(128), "invalid rot_out for 192 values"),
        (KV_A, "rot_out", json!(48), "invalid rot_out for 192 values"),
        (KV_A, "rot_out", json!(8), "no decoder for rot_in=128 rot_out=8"),
        (KV_A, "rot_in", json!(256), "no decoder for rot_in=256 rot_out=64"),
        (KV_A, "rot_out", Value::Null, "invalid rot_out"),
        // Signs of another block size, or none.
        (KV_A, "rot_in", json!(16), "invalid sign_in L7.in"),
        (KV_A, "rot_in", json!(64), "no decoder for rot_in=64 rot_out=64"),
        (KV_A, "sign_in", Value::Null, "missing sign_in"),
        (KV_A, "rot_in", json!(1), "no decoder for rot_in=1 rot_out=64"),
        (KV_A, "rot_out", json!(1), "invalid parts"),
        (FC2, "rot_out", json!(16), "no decoder for rot_in=16 rot_out=16"),
        ("VISION.in", "block", json!(32), "invalid block for 144 values"),
        // A matrix that runs encoded still needs both blocks of 128.
        ("model.layers.7.attention.q_a_proj.weight", "rot_out", json!(64), "rot_in=128 rot_out=64"),
        ("model.layers.7.attention.q_a_proj.weight", "sign_in", json!("VISION.in"), "invalid sign_in VISION.in"),
    ] {
        refused(NAMED, &set(name, field, value), name, reason);
    }
    refused(NAMED, &|root| { root["tensors"][KV_A]["parts"].as_object_mut().unwrap().remove("out_signs"); }, KV_A, "invalid parts");
    // Codes below 4 bits have no decoder on the host.
    refused(NAMED, &|root| {
        root["tensors"][FC2]["code"] = "fq3".into();
        root["tensors"][FC2]["unit"] = f64::from(f32::from_bits(0x3e18a01c)).into();
    }, FC2, "no decoder for code \"fq3\"");
}

#[test]
fn mapped_tables_form_accepts_int8row_and_packedrow_fq6_and_fails_closed_otherwise() {
    use super::fixture::{int8row_record_with_role, packedrow_fq6_record};
    const L1_ENGRAM: &str = "layers.1.engram.embed.weight";
    const L14_ENGRAM: &str = "layers.14.engram.embed.weight";
    let tables_only = Forms { mapped_tables: true, ..Forms::default() };

    let dir = tempfile::tempdir().unwrap();
    let scales = [0x3c00u16, 0x0400, 0x0080, 0x4200];
    let u8_payload: Vec<u8> = (0..4 * 256).map(|i| ((i * 37 + 13) % 251 + 1) as u8).collect();
    let stream_payload: Vec<u8> = (0..4 * 192).map(|i| ((i * 53 + 7) % 241 + 1) as u8).collect();
    write_package(
        dir.path(),
        json!({}),
        vec![
            (L1_ENGRAM, 1, int8row_record_with_role("table", [4, 256], &scales, u8_payload.clone())),
            (L14_ENGRAM, 14, packedrow_fq6_record([4, 256], &scales, stream_payload.clone())),
        ],
        |_| {},
    );

    // Default forms and EVERY_FORM (mapped_tables: false) must refuse both mapped lookup tables.
    for forms in [Forms::default(), EVERY_FORM] {
        let err = format!("{:#}", open_package(dir.path(), forms).unwrap_err());
        assert!(
            err.contains("storage kind int8row is not supported")
                || err.contains("storage kind packedrow is not supported"),
            "{forms:?}: {err}"
        );
    }

    // With mapped_tables: true, both parse into their exact typed Kinds and part shapes.
    let manifest = open_package(dir.path(), tables_only).unwrap();
    assert_eq!(manifest.records[L1_ENGRAM].kind, Kind::Int8Row);
    assert_eq!(manifest.records[L1_ENGRAM].parts["scale"].shape, [4]);
    assert_eq!(manifest.records[L1_ENGRAM].parts["u8"].shape, [4, 256]);
    assert_eq!(
        manifest.records[L14_ENGRAM].kind,
        Kind::PackedRow {
            marker: FITQ2_FQ6_MARKER,
            unit_bits: FITQ2_FQ6_UNIT_BITS,
        }
    );
    assert_eq!(manifest.records[L14_ENGRAM].parts["scale"].shape, [4]);
    assert_eq!(manifest.records[L14_ENGRAM].parts["streams"].shape, [4, 48]);

    // Bf16Rows must refuse Kind::PackedRow so no caller can eagerly preload a packedrow table.
    let err = format!("{:#}", Bf16Rows::open(dir.path(), &manifest, L14_ENGRAM).unwrap_err());
    assert!(err.contains(L14_ENGRAM) && err.contains("not decoded to BF16 rows"), "{err}");

    // Fail-closed refusals on role, shape, code, noncanonical unit, effort, and extra fields.
    for (name, edit, reason) in [
        (
            L1_ENGRAM,
            Box::new(|r: &mut Value| { r["tensors"][L1_ENGRAM]["role"] = "embedding".into(); }) as Box<dyn Fn(&mut Value)>,
            "storage kind int8row is not supported",
        ),
        (
            L14_ENGRAM,
            Box::new(|r: &mut Value| { r["tensors"][L14_ENGRAM]["role"] = "embedding".into(); }),
            "storage kind packedrow is not supported",
        ),
        (
            L14_ENGRAM,
            Box::new(|r: &mut Value| { r["tensors"][L14_ENGRAM]["unit"] = json!(0.05); }),
            "non-default unit",
        ),
        (
            L14_ENGRAM,
            Box::new(|r: &mut Value| {
                r["tensors"][L14_ENGRAM]["code"] = "fq4".into();
                r["tensors"][L14_ENGRAM]["unit"] = f64::from(f32::from_bits(0x3df62acf)).into();
            }),
            "packedrow code fq4 is not supported",
        ),
        (
            L14_ENGRAM,
            Box::new(|r: &mut Value| { r["tensors"][L14_ENGRAM]["shape"] = json!([4, 240]); }),
            "invalid packedrow shape",
        ),
        (
            L14_ENGRAM,
            Box::new(|r: &mut Value| { r["tensors"][L14_ENGRAM]["effort"] = json!(1); }),
            "invalid packedrow effort",
        ),
        (
            L14_ENGRAM,
            Box::new(|r: &mut Value| { r["tensors"][L14_ENGRAM]["rot_in"] = json!(128); }),
            "unexpected tensor record fields",
        ),
    ] {
        let bad_dir = tempfile::tempdir().unwrap();
        write_package(
            bad_dir.path(),
            json!({}),
            vec![
                (L1_ENGRAM, 1, int8row_record_with_role("table", [4, 256], &scales, u8_payload.clone())),
                (L14_ENGRAM, 14, packedrow_fq6_record([4, 256], &scales, stream_payload.clone())),
            ],
            |root| edit(root),
        );
        let err = format!("{:#}", open_package(bad_dir.path(), tables_only).unwrap_err());
        assert!(err.contains(name) && err.contains(reason), "{name} ({reason}): {err}");
    }

    // Embedding record labeled role="table" must NOT bypass `int8row_embedding: false`
    // even when `mapped_tables: true` (keeps embedding and mapped-table opt-ins independent).
    const EMBEDDING: &str = "model.embed_tokens.weight";
    for (label, record) in [
        ("int8row", int8row_record_with_role("table", [4, 256], &scales, u8_payload)),
        ("packedrow", packedrow_fq6_record([4, 256], &scales, stream_payload)),
    ] {
        let embed_dir = tempfile::tempdir().unwrap();
        write_package(embed_dir.path(), json!({}), vec![(EMBEDDING, -1, record)], |_| {});
        let err = format!("{:#}", open_package(embed_dir.path(), tables_only).unwrap_err());
        assert!(
            err.contains(EMBEDDING)
                && err.contains(&format!("storage kind {label} is not supported")),
            "embedding role=table {label} must be refused when int8row_embedding=false: {err}"
        );
    }
}

#[test]
fn native_fq6_vision_opt_in_and_fail_closed_matrix() -> Result<()> {
    const VISION_QKV: &str = "vision.blocks.0.attn.wqkv.weight";
    const ALIGNER_W1: &str = "aligner.w1.weight";
    const SIGN_IN: &str = "VISION.0.in";
    let native_forms = Forms {
        native_fq6_vision: true,
        ..Forms::default()
    };

    // Positive: rot_in=128, rot_out=1, code=fq6, role="vision" classifies as NativeVisionFq6
    // (never Kind::Decoded) with encoding() == None.
    let dir = tempfile::tempdir()?;
    write_package(
        dir.path(),
        json!({}),
        vec![
            (SIGN_IN, -1, signs_record(128, 128, 21)),
            (VISION_QKV, -1, linear_record("fq6", [128, 128], [128, 1], SIGN_IN, 22)),
            (ALIGNER_W1, -1, linear_record("fq6", [128, 128], [128, 1], SIGN_IN, 23)),
        ],
        |root| {
            root["tensors"][VISION_QKV]["role"] = json!("vision");
            root["tensors"][ALIGNER_W1]["role"] = json!("vision");
        },
    );
    let manifest = open_package(dir.path(), native_forms)?;
    for name in [VISION_QKV, ALIGNER_W1] {
        let rec = &manifest.records[name];
        assert_eq!(
            rec.kind,
            Kind::NativeVisionFq6 {
                marker: crate::formats::fitq2::FITQ2_FQ6_MARKER,
                rot_in: 128,
                sign_in: SIGN_IN.to_owned(),
            }
        );
        assert!(rec.kind.encoding().is_none(), "{name}: NativeVisionFq6 must not expose BF16 encoding()");
    }

    // Fail-closed: default Forms (native_fq6_vision=false) refuses rot_out=1 fq6 vision.
    assert!(open_package(dir.path(), Forms::default()).is_err());

    // Fail-closed: non-fq6 (fq4) vision with rot_out=1 is refused even when native_fq6_vision=true.
    let bad_code = tempfile::tempdir()?;
    write_package(
        bad_code.path(),
        json!({}),
        vec![
            (SIGN_IN, -1, signs_record(128, 128, 31)),
            (VISION_QKV, -1, linear_record("fq4", [128, 128], [128, 1], SIGN_IN, 32)),
        ],
        |root| {
            root["tensors"][VISION_QKV]["role"] = json!("vision");
        },
    );
    assert!(open_package(bad_code.path(), native_forms).is_err());

    // Fail-closed: non-vision role with rot_out=1 is refused even when native_fq6_vision=true.
    let bad_role = tempfile::tempdir()?;
    write_package(
        bad_role.path(),
        json!({}),
        vec![
            (SIGN_IN, 0, signs_record(128, 128, 41)),
            ("layers.0.attn.wq_a.weight", 0, linear_record("fq6", [128, 128], [128, 1], SIGN_IN, 42)),
        ],
        |_| {},
    );
    assert!(open_package(bad_role.path(), native_forms).is_err());

    // Native #1405: rot_in=16 linear_fc2 ([1152, 4304] / scaled [16, 48]), plain8 rot_out=64 kv_a
    // ([64, 128]), and pos_embed staying Kind::Decoded alongside NativeVisionFq6.
    const KV_A: &str = "model.layers.7.attention.kv_a_proj_with_mqa.weight";
    const POS_EMBED: &str = "model.visual.pos_embed.weight";
    const FC1: &str = "model.visual.blocks.0.mlp.linear_fc1.weight";
    const FC2: &str = "model.visual.blocks.0.mlp.linear_fc2.weight";
    const SIGN_16: &str = "VISION.in.fc2.16";
    let ling_native = Forms {
        native_fq6_vision: true,
        native_plain8_rot64: true,
        decoded: &[POS_EMBED],
        ..Forms::default()
    };
    let ling_dir = tempfile::tempdir()?;
    write_package(
        ling_dir.path(),
        json!({}),
        vec![
            (SIGN_IN, -1, signs_record(128, 128, 51)),
            (SIGN_16, -1, signs_record(48, 16, 52)),
            (KV_A, 7, linear_record("plain8", [64, 128], [128, 64], SIGN_IN, 53)),
            (POS_EMBED, -1, linear_record("fq6", [128, 128], [128, 1], SIGN_IN, 54)),
            (FC1, -1, linear_record("fq6", [48, 128], [128, 1], SIGN_IN, 55)),
            (FC2, -1, linear_record("fq6", [16, 48], [16, 1], SIGN_16, 56)),
        ],
        |root| {
            for name in [POS_EMBED, FC1, FC2] {
                root["tensors"][name]["role"] = json!("vision");
            }
        },
    );
    let ling_manifest = open_package(ling_dir.path(), ling_native)?;
    assert_eq!(
        ling_manifest.records[KV_A].kind,
        Kind::Plain8Rot64 { sign_in: SIGN_IN.to_owned() }
    );
    assert!(ling_manifest.records[KV_A].kind.encoding().is_none());
    assert!(Bf16Rows::open(ling_dir.path(), &ling_manifest, KV_A).is_err());
    assert_eq!(
        ling_manifest.records[FC1].kind,
        Kind::NativeVisionFq6 {
            marker: crate::formats::fitq2::FITQ2_FQ6_MARKER,
            rot_in: 128,
            sign_in: SIGN_IN.to_owned(),
        }
    );
    assert_eq!(
        ling_manifest.records[FC2].kind,
        Kind::NativeVisionFq6 {
            marker: crate::formats::fitq2::FITQ2_FQ6_MARKER,
            rot_in: 16,
            sign_in: SIGN_16.to_owned(),
        }
    );
    assert!(Bf16Rows::open(ling_dir.path(), &ling_manifest, FC2).is_err());
    assert!(matches!(
        ling_manifest.records[POS_EMBED].kind,
        Kind::Decoded { marker, rot_in: 128, rot_out: 1, .. } if marker == crate::formats::fitq2::FITQ2_FQ6_MARKER
    ));
    assert!(Bf16Rows::open(ling_dir.path(), &ling_manifest, POS_EMBED).is_ok());
    // Fail closed: default Forms refuses plain8 rot_out=64 without opt-in.
    assert!(open_package(ling_dir.path(), Forms::default()).is_err());
    Ok(())
}

#[test]
fn read_role_opens_only_selected_shards_and_sign_dependencies() -> Result<()> {
    const VISION_QKV: &str = "vision.blocks.0.attn.wqkv.weight";
    const VISION_SIGN: &str = "VISION.0.in";
    const BACKBONE_SIGN: &str = "L0.in";
    const BACKBONE_W: &str = "layers.0.attn.wq_a.weight";

    // Build two independent 1-shard packages so shard0 has strictly vision + its sign_in,
    // and shard1 has strictly backbone + its sign_in; merge manifests into a 2-shard package
    // and physically omit shard1 from disk.
    let dir0 = tempfile::tempdir()?;
    write_package(
        dir0.path(),
        json!({}),
        vec![
            (VISION_SIGN, -1, signs_record(128, 128, 51)),
            (VISION_QKV, -1, linear_record("fq6", [128, 128], [128, 1], VISION_SIGN, 52)),
        ],
        |root| {
            root["tensors"][VISION_QKV]["role"] = json!("vision");
        },
    );
    let dir1 = tempfile::tempdir()?;
    write_package(
        dir1.path(),
        json!({}),
        vec![
            (BACKBONE_SIGN, 0, signs_record(128, 128, 53)),
            (BACKBONE_W, 0, linear_record("fq6", [128, 128], [128, 128], BACKBONE_SIGN, 54)),
        ],
        |_| {},
    );

    let merged = tempfile::tempdir()?;
    let shard0 = "model-00001-of-00002.safetensors";
    let shard1 = "model-00002-of-00002.safetensors";
    std::fs::copy(dir0.path().join("model.safetensors"), merged.path().join(shard0))?;
    // Intentionally do NOT copy shard1 into `merged`.

    let mut m0: Value = serde_json::from_slice(&std::fs::read(dir0.path().join(MANIFEST))?)?;
    let m1: Value = serde_json::from_slice(&std::fs::read(dir1.path().join(MANIFEST))?)?;
    let mut s0 = m0["meta"]["shards"][0].clone();
    s0["file"] = json!(shard0);
    let mut s1 = m1["meta"]["shards"][0].clone();
    s1["file"] = json!(shard1);
    m0["meta"]["shards"] = json!([s0, s1]);
    for (k, v) in m1["tensors"].as_object().unwrap() {
        let mut rec = v.clone();
        rec["shard"] = json!(1);
        m0["tensors"][k] = rec;
    }

    let mut idx0: Value = serde_json::from_slice(&std::fs::read(dir0.path().join(INDEX))?)?;
    let idx1: Value = serde_json::from_slice(&std::fs::read(dir1.path().join(INDEX))?)?;
    let wmap = idx0["weight_map"].as_object_mut().unwrap();
    for v in wmap.values_mut() {
        *v = json!(shard0);
    }
    for (k, _) in idx1["weight_map"].as_object().unwrap() {
        wmap.insert(k.clone(), json!(shard1));
    }

    let manifest_bytes = serde_json::to_vec(&m0)?;
    let index_bytes = serde_json::to_vec(&idx0)?;
    let forms = Forms {
        native_fq6_vision: true,
        ..Forms::default()
    };

    // Full Manifest::read fails because shard1 is missing from disk.
    assert!(Manifest::read(merged.path(), forms, &manifest_bytes, &index_bytes, None).is_err());

    // Manifest::read_role selecting only vision succeeds without opening missing shard1,
    // retaining both the vision record and its sign_in dependency.
    let role = Manifest::read_role(
        merged.path(),
        forms,
        &manifest_bytes,
        &index_bytes,
        None,
        |name| name.starts_with("vision."),
    )?;
    assert!(role.records.contains_key(VISION_QKV));
    assert!(role.records.contains_key(VISION_SIGN));
    assert!(!role.records.contains_key(BACKBONE_W));
    assert!(!role.records.contains_key(BACKBONE_SIGN));
    Ok(())
}

#[test]
fn native_fq6_vision_and_unused_prefix_coexist_for_legacy_hy4_rot_out_gt_1() -> Result<()> {
    let hy4_forms = Forms {
        int8row_embedding: true,
        input_rotated_head: true,
        native_fq6_vision: true,
        unused: Some("vit."),
        ..Forms::default()
    };

    // 1. Legacy Hy4 vision matrices (16-wide non-128 rotations with rot_out > 1) parse cleanly
    //    as Kind::Unused alongside their unshared 16-wide sign records.
    let legacy = tempfile::tempdir()?;
    generate_every_form(legacy.path(), json!({}), |_| {});
    let legacy_manifest = open_package(legacy.path(), hy4_forms)?;
    for name in [
        "vit.layers.0.q_proj.weight",
        "vit.layers.0.mlp.fc1.weight",
        "vit.layers.0.mlp.fc2.weight",
        "VIT.in.fc1",
        "VIT.in.fc2",
        "VIT.in.q",
    ] {
        assert_eq!(legacy_manifest.records[name].kind, Kind::Unused, "{name}");
    }
    assert_eq!(legacy_manifest.records["vit.patch.weight"].kind, Kind::Exact);

    // 2. Native fq6 vision matrices (rot_out == 1) under the same `vit.` prefix take
    //    Kind::NativeVisionFq6 and keep their input signs as Kind::Signs (even with block=16).
    let native = tempfile::tempdir()?;
    write_package(
        native.path(),
        json!({}),
        vec![
            ("VISION.in.q", -1, signs_record(1152, 128, 11)),
            ("VISION.in.fc2", -1, signs_record(4304, 16, 12)),
            (
                "vit.layers.0.self_attn.q_proj.weight",
                -1,
                linear_record("fq6", [1152, 1152], [128, 1], "VISION.in.q", 13),
            ),
            (
                "vit.layers.0.mlp.dense_4h_to_h.weight",
                -1,
                linear_record("fq6", [1152, 4304], [16, 1], "VISION.in.fc2", 14),
            ),
        ],
        |root| {
            root["tensors"]["vit.layers.0.self_attn.q_proj.weight"]["role"] = json!("vision");
            root["tensors"]["vit.layers.0.mlp.dense_4h_to_h.weight"]["role"] = json!("vision");
        },
    );
    let native_manifest = open_package(native.path(), hy4_forms)?;
    assert_eq!(
        native_manifest.records["vit.layers.0.self_attn.q_proj.weight"].kind,
        Kind::NativeVisionFq6 {
            marker: FITQ2_FQ6_MARKER,
            rot_in: 128,
            sign_in: "VISION.in.q".into(),
        }
    );
    assert_eq!(
        native_manifest.records["vit.layers.0.mlp.dense_4h_to_h.weight"].kind,
        Kind::NativeVisionFq6 {
            marker: FITQ2_FQ6_MARKER,
            rot_in: 16,
            sign_in: "VISION.in.fc2".into(),
        }
    );
    assert_eq!(native_manifest.records["VISION.in.q"].kind, Kind::Signs);
    assert_eq!(native_manifest.records["VISION.in.fc2"].kind, Kind::Signs);
    Ok(())
}

#[test]
fn native_fq6_vision_unused_override_requires_fq6_code() -> Result<()> {
    let hy4_forms = Forms {
        int8row_embedding: true,
        input_rotated_head: true,
        native_fq6_vision: true,
        unused: Some("vit."),
        ..Forms::default()
    };

    // 1. Structurally valid `vit.*` matrices encoded as `fq4` with `rot_out == 1` (both
    //    `rot_in == 128` and `rot_in == 16`) stay `Kind::Unused` along with their unshared
    //    sign records instead of bypassing `Unused` and failing checkpoint open.
    let fq4_dir = tempfile::tempdir()?;
    write_package(
        fq4_dir.path(),
        json!({}),
        vec![
            ("VIT.in.q4", -1, signs_record(1152, 128, 31)),
            ("VIT.in.fc2_4", -1, signs_record(4304, 16, 32)),
            (
                "vit.layers.0.self_attn.q_proj.weight",
                -1,
                linear_record("fq4", [1152, 1152], [128, 1], "VIT.in.q4", 33),
            ),
            (
                "vit.layers.0.mlp.dense_4h_to_h.weight",
                -1,
                linear_record("fq4", [1152, 4304], [16, 1], "VIT.in.fc2_4", 34),
            ),
        ],
        |root| {
            root["tensors"]["vit.layers.0.self_attn.q_proj.weight"]["role"] = json!("vision");
            root["tensors"]["vit.layers.0.mlp.dense_4h_to_h.weight"]["role"] = json!("vision");
        },
    );
    let fq4_manifest = open_package(fq4_dir.path(), hy4_forms)?;
    for name in [
        "VIT.in.q4",
        "VIT.in.fc2_4",
        "vit.layers.0.self_attn.q_proj.weight",
        "vit.layers.0.mlp.dense_4h_to_h.weight",
    ] {
        assert_eq!(fq4_manifest.records[name].kind, Kind::Unused, "{name}");
    }

    // 2. When an unused `fq4` matrix and a native `fq6` matrix share the same sign record,
    //    the shared sign stays `Kind::Signs` while only the `fq4` matrix is `Kind::Unused`.
    let mixed_dir = tempfile::tempdir()?;
    write_package(
        mixed_dir.path(),
        json!({}),
        vec![
            ("VISION.in.shared", -1, signs_record(1152, 128, 41)),
            (
                "vit.layers.0.self_attn.q_proj.weight",
                -1,
                linear_record("fq6", [1152, 1152], [128, 1], "VISION.in.shared", 42),
            ),
            (
                "vit.layers.0.self_attn.k_proj.weight",
                -1,
                linear_record("fq4", [1152, 1152], [128, 1], "VISION.in.shared", 43),
            ),
        ],
        |root| {
            root["tensors"]["vit.layers.0.self_attn.q_proj.weight"]["role"] = json!("vision");
            root["tensors"]["vit.layers.0.self_attn.k_proj.weight"]["role"] = json!("vision");
        },
    );
    let mixed_manifest = open_package(mixed_dir.path(), hy4_forms)?;
    assert_eq!(
        mixed_manifest.records["vit.layers.0.self_attn.q_proj.weight"].kind,
        Kind::NativeVisionFq6 {
            marker: FITQ2_FQ6_MARKER,
            rot_in: 128,
            sign_in: "VISION.in.shared".into(),
        }
    );
    assert_eq!(
        mixed_manifest.records["vit.layers.0.self_attn.k_proj.weight"].kind,
        Kind::Unused
    );
    assert_eq!(mixed_manifest.records["VISION.in.shared"].kind, Kind::Signs);

    // 3. Malformed native `fq6` (`rot_out == 1`, invalid `rot_in == 32`) still fails closed
    //    rather than hiding behind `Kind::Unused`.
    let bad_fq6 = tempfile::tempdir()?;
    write_package(
        bad_fq6.path(),
        json!({}),
        vec![
            ("VISION.in.bad32", -1, signs_record(1152, 32, 51)),
            (
                "vit.layers.0.self_attn.q_proj.weight",
                -1,
                linear_record("fq6", [1152, 1152], [32, 1], "VISION.in.bad32", 52),
            ),
        ],
        |root| {
            root["tensors"]["vit.layers.0.self_attn.q_proj.weight"]["role"] = json!("vision");
        },
    );
    let err = format!("{:#}", open_package(bad_fq6.path(), hy4_forms).unwrap_err());
    assert!(err.contains("native fq6 vision requires rot_in in {16, 128}"), "{err}");

    // 4. Malformed `fq4` (`rot_out == 1`, non-default `unit`) still fails closed even as `Unused`.
    let bad_fq4 = tempfile::tempdir()?;
    write_package(
        bad_fq4.path(),
        json!({}),
        vec![
            ("VIT.in.q4", -1, signs_record(1152, 128, 61)),
            (
                "vit.layers.0.self_attn.q_proj.weight",
                -1,
                linear_record("fq4", [1152, 1152], [128, 1], "VIT.in.q4", 62),
            ),
        ],
        |root| {
            root["tensors"]["vit.layers.0.self_attn.q_proj.weight"]["role"] = json!("vision");
            root["tensors"]["vit.layers.0.self_attn.q_proj.weight"]["unit"] = json!(0.25);
        },
    );
    let err = format!("{:#}", open_package(bad_fq4.path(), hy4_forms).unwrap_err());
    assert!(err.contains("non-default unit"), "{err}");
    Ok(())
}

#[test]
fn ragged_expert_shard_must1_partition_and_rotation() -> Result<()> {
    // Exact FORMAT-3b.md §4 examples and partition conservation across TP1/TP2/TP4/TP8.
    for world in [1usize, 2, 4, 8] {
        for n_e in [1usize, 2, 3, 5, 7, 13, 14, 15, 56] {
            for global_e in 0..12usize {
                let mut cursor = 0usize;
                let mut counts = Vec::with_capacity(world);
                for rank in 0..world {
                    let shard = RaggedExpertShard::for_expert(n_e, global_e, world, rank)?;
                    assert_eq!(shard.start_blocks, cursor, "world={world} n_e={n_e} e={global_e} r={rank}");
                    assert_eq!(shard.start_neurons(), shard.start_blocks * 128);
                    assert_eq!(shard.count_neurons(), shard.count_blocks * 128);
                    assert_eq!(shard.neuron_range(), shard.start_neurons()..shard.start_neurons() + shard.count_neurons());
                    cursor += shard.count_blocks;
                    counts.push(shard.count_blocks);
                }
                assert_eq!(cursor, n_e, "partition conservation failed for world={world} n_e={n_e} e={global_e}");
                let q = n_e / world;
                let m = n_e % world;
                for (r, &c) in counts.iter().enumerate() {
                    let want = q + usize::from((r + world - (global_e % world)) % world < m);
                    assert_eq!(c, want, "rotation mismatch world={world} n_e={n_e} e={global_e} r={r}");
                }
            }
        }
    }
    // Concrete TP2 odd-block rotation check (n_e=13): e=0 -> [7, 6], e=1 -> [6, 7], e=2 -> [7, 6].
    assert_eq!(RaggedExpertShard::for_expert(13, 0, 2, 0)?, RaggedExpertShard { start_blocks: 0, count_blocks: 7 });
    assert_eq!(RaggedExpertShard::for_expert(13, 0, 2, 1)?, RaggedExpertShard { start_blocks: 7, count_blocks: 6 });
    assert_eq!(RaggedExpertShard::for_expert(13, 1, 2, 0)?, RaggedExpertShard { start_blocks: 0, count_blocks: 6 });
    assert_eq!(RaggedExpertShard::for_expert(13, 1, 2, 1)?, RaggedExpertShard { start_blocks: 6, count_blocks: 7 });
    // n_e < world produces 0-block ranks at the exact rotated positions.
    assert_eq!(RaggedExpertShard::for_expert(1, 0, 2, 0)?, RaggedExpertShard { start_blocks: 0, count_blocks: 1 });
    assert_eq!(RaggedExpertShard::for_expert(1, 0, 2, 1)?, RaggedExpertShard { start_blocks: 1, count_blocks: 0 });
    assert_eq!(RaggedExpertShard::for_expert(1, 1, 2, 0)?, RaggedExpertShard { start_blocks: 0, count_blocks: 0 });
    assert_eq!(RaggedExpertShard::for_expert(1, 1, 2, 1)?, RaggedExpertShard { start_blocks: 0, count_blocks: 1 });
    // Invalid inputs fail closed.
    assert!(RaggedExpertShard::for_expert(0, 0, 2, 0).is_err());
    assert!(RaggedExpertShard::for_expert(4, 0, 0, 0).is_err());
    assert!(RaggedExpertShard::for_expert(4, 0, 2, 2).is_err());
    Ok(())
}

#[test]
fn ragged_format_3b_section1_validation_positive_and_negative() -> Result<()> {
    let ragged_forms = Forms {
        ragged_experts: true,
        ..Forms::default()
    };

    let build_pkg = |dir: &Path,
                     l5_blocks: [usize; 2],
                     mtp_blocks: [usize; 2],
                     l7_blocks: [usize; 2],
                     share_l5_down_sign: bool,
                     mutate_manifest: &dyn Fn(&mut Value)| {
        let mut records = vec![
            ("L5.in.gate_up", 5i64, signs_record(256, 128, 1)),
            ("MTP.in.gate_up", -1, signs_record(256, 128, 2)),
            ("L7.in.gate_up", 7, signs_record(256, 128, 3)),
            ("layers.0.norm.weight", 0, (json!({"kind":"exact","dtype":"BF16","shape":[256],"role":"norms"}), vec![PartSpec("data", "BF16", vec![256], vec![0x3fu8; 512])])),
        ];
        // Layer 5 (listed ragged, ungated bare gate_up/down)
        let l5_e0_i = l5_blocks[0] * 128;
        let l5_e1_i = l5_blocks[1] * 128;
        records.push(("L5.in.e0.down", 5, signs_record(l5_e0_i, 128, 10)));
        let e1_down_sign = if share_l5_down_sign {
            "L5.in.e0.down"
        } else {
            records.push(("L5.in.e1.down", 5, signs_record(l5_e1_i, 128, 11)));
            "L5.in.e1.down"
        };
        records.push(("layers.5.experts.0.gate_up", 5, linear_record("fq2p5", [l5_e0_i, 256], [128, 128], "L5.in.gate_up", 12)));
        records.push(("layers.5.experts.0.down", 5, linear_record("fq2p5", [256, l5_e0_i], [128, 128], "L5.in.e0.down", 13)));
        records.push(("layers.5.experts.1.gate_up", 5, linear_record("fq3p5", [l5_e1_i, 256], [128, 128], "L5.in.gate_up", 14)));
        records.push(("layers.5.experts.1.down", 5, linear_record("fq3p5", [256, l5_e1_i], [128, 128], e1_down_sign, 15)));
        // MTP 0 (listed ragged, layer == -1, summary key "mtp.0")
        let m0_i = mtp_blocks[0] * 128;
        let m1_i = mtp_blocks[1] * 128;
        records.push(("MTP.in.e0.down", -1, signs_record(m0_i, 128, 20)));
        records.push(("MTP.in.e1.down", -1, signs_record(m1_i, 128, 21)));
        records.push(("mtp_layers.0.experts.0.gate_up", -1, linear_record("fq6", [m0_i, 256], [128, 128], "MTP.in.gate_up", 22)));
        records.push(("mtp_layers.0.experts.0.down", -1, linear_record("fq6", [256, m0_i], [128, 128], "MTP.in.e0.down", 23)));
        records.push(("mtp_layers.0.experts.1.gate_up", -1, linear_record("fq6", [m1_i, 256], [128, 128], "MTP.in.gate_up", 24)));
        records.push(("mtp_layers.0.experts.1.down", -1, linear_record("fq6", [256, m1_i], [128, 128], "MTP.in.e1.down", 25)));
        // Layer 7 (unlisted uniform layer)
        let l7_e0_i = l7_blocks[0] * 128;
        let l7_e1_i = l7_blocks[1] * 128;
        records.push(("L7.in.e0.down", 7, signs_record(l7_e0_i, 128, 30)));
        records.push(("L7.in.e1.down", 7, signs_record(l7_e1_i, 128, 31)));
        records.push(("layers.7.experts.0.gate_up", 7, linear_record("fq4", [l7_e0_i, 256], [128, 128], "L7.in.gate_up", 32)));
        records.push(("layers.7.experts.0.down", 7, linear_record("fq4", [256, l7_e0_i], [128, 128], "L7.in.e0.down", 33)));
        records.push(("layers.7.experts.1.gate_up", 7, linear_record("fq4", [l7_e1_i, 256], [128, 128], "L7.in.gate_up", 34)));
        records.push(("layers.7.experts.1.down", 7, linear_record("fq4", [256, l7_e1_i], [128, 128], "L7.in.e1.down", 35)));

        write_package(dir, json!({}), records, |root| {
            root["meta"]["names"] = json!({
                "embedding": "tok_embeddings.weight",
                "head": "output.weight",
                "layers": "layers.",
                "experts": "experts",
            });
            root["meta"]["required_features"] = json!([RAGGED_FEATURE]);
            root["meta"][RAGGED_FEATURE] = json!({
                "block": 128,
                "align_blocks": 1,
                "layers": {
                    "5": { "full_blocks": 4, "blocks": [l5_blocks[0], l5_blocks[1]] },
                    "mtp.0": { "full_blocks": 4, "blocks": [mtp_blocks[0], mtp_blocks[1]] },
                }
            });
            mutate_manifest(root);
        });
    };

    // 1. Positive open (full + read_role) and fail-closed on non-opting Forms::default().
    let ok_dir = tempfile::tempdir()?;
    build_pkg(ok_dir.path(), [3, 4], [4, 2], [4, 4], false, &|_| {});
    let manifest = open_package(ok_dir.path(), ragged_forms)?;
    let rag = manifest.ragged.as_ref().expect("parsed ragged summary");
    assert_eq!(rag.block, 128);
    assert_eq!(rag.align_blocks, 1);
    assert_eq!(manifest.ragged_layer("layers.5").unwrap().blocks, vec![3, 4]);
    assert_eq!(manifest.ragged_layer("mtp_layers.0").unwrap().blocks, vec![4, 2]);
    assert_eq!(manifest.ragged_layer("mtp.layers.0").unwrap().blocks, vec![4, 2]);
    assert!(manifest.ragged_layer("layers.7").is_none());

    // read_role validates full ragged summary even when selecting only non-expert records.
    let role_only = Manifest::read_role(
        ok_dir.path(),
        ragged_forms,
        &fs::read(ok_dir.path().join(MANIFEST))?,
        &fs::read(ok_dir.path().join(INDEX))?,
        None,
        |name| name == "layers.0.norm.weight",
    )?;
    assert_eq!(role_only.records.len(), 1);
    assert!(role_only.ragged.is_some());

    // Non-opting family (Forms::default() -> ragged_experts=false) refuses by feature name.
    let no_opt_err = format!("{:#}", open_package(ok_dir.path(), Forms::default()).unwrap_err());
    assert!(no_opt_err.contains("unsupported required_features"), "{no_opt_err}");

    // 2. Negative header / bidirectional / bounds / alignment checks.
    let header_cases: Vec<(&str, &str, Box<dyn Fn(&mut Value)>)> = vec![
        (
            "feature flag without summary",
            "is missing",
            Box::new(|root| { root["meta"].as_object_mut().unwrap().remove(RAGGED_FEATURE); }),
        ),
        (
            "summary without feature flag",
            "without \"ragged_expert_intermediate\" in required_features",
            Box::new(|root| { root["meta"]["required_features"] = json!([]); }),
        ),
        (
            "duplicate feature flag",
            "duplicate entry",
            Box::new(|root| { root["meta"]["required_features"] = json!([RAGGED_FEATURE, RAGGED_FEATURE]); }),
        ),
        (
            "block != 128",
            "block must be 128",
            Box::new(|root| { root["meta"][RAGGED_FEATURE]["block"] = json!(64); }),
        ),
        (
            "align_blocks == 0",
            "align_blocks must be >= 1",
            Box::new(|root| { root["meta"][RAGGED_FEATURE]["align_blocks"] = json!(0); }),
        ),
        (
            "n_e not multiple of align_blocks",
            "not a multiple of align_blocks=2",
            Box::new(|root| { root["meta"][RAGGED_FEATURE]["align_blocks"] = json!(2); }),
        ),
        (
            "n_e == 0",
            "outside 1..=min(full_blocks=4, 4095)",
            Box::new(|root| { root["meta"][RAGGED_FEATURE]["layers"]["5"]["blocks"] = json!([0, 4]); }),
        ),
        (
            "n_e > full_blocks",
            "outside 1..=min(full_blocks=4, 4095)",
            Box::new(|root| { root["meta"][RAGGED_FEATURE]["layers"]["5"]["blocks"] = json!([5, 4]); }),
        ),
        (
            "full_blocks > 4095",
            "full_blocks=4096 outside 1..=4095",
            Box::new(|root| { root["meta"][RAGGED_FEATURE]["layers"]["5"]["full_blocks"] = json!(4096); }),
        ),
        (
            "listed layer has no shrunk expert",
            "has no expert narrower than full_blocks=4",
            Box::new(|root| { root["meta"][RAGGED_FEATURE]["layers"]["5"]["blocks"] = json!([4, 4]); }),
        ),
        (
            "blocks len mismatch",
            "expected contiguous experts 0..1, found 2",
            Box::new(|root| { root["meta"][RAGGED_FEATURE]["layers"]["5"]["blocks"] = json!([3]); }),
        ),
        (
            "padded zero layer key 05",
            "must be canonical",
            Box::new(|root| {
                let v = root["meta"][RAGGED_FEATURE]["layers"].as_object_mut().unwrap().remove("5").unwrap();
                root["meta"][RAGGED_FEATURE]["layers"]["05"] = v;
            }),
        ),
        (
            "summary disagrees with down K / gate_up N",
            "differs from summary 128*n_e=256",
            Box::new(|root| {
                root["meta"][RAGGED_FEATURE]["layers"]["5"]["blocks"] = json!([2, 4]);
            }),
        ),
        (
            "summary references missing layer",
            "has no routed expert records in manifest",
            Box::new(|root| {
                root["meta"][RAGGED_FEATURE]["layers"]["99"] = json!({"full_blocks": 4, "blocks": [2, 4]});
            }),
        ),
    ];
    for (label, expected_err, mutate) in header_cases {
        let mut root: Value = serde_json::from_slice(&fs::read(ok_dir.path().join(MANIFEST))?)?;
        mutate(&mut root);
        let res = Manifest::read(
            ok_dir.path(),
            ragged_forms,
            &serde_json::to_vec(&root)?,
            &fs::read(ok_dir.path().join(INDEX))?,
            None,
        );
        let err = format!(
            "{:#}",
            res.expect_err(&format!("expected refusal for case: {label}"))
        );
        assert!(
            err.contains(expected_err),
            "case {label:?}: expected error containing {expected_err:?}, got: {err}"
        );
    }

    // 3. Shared down.sign_in across two experts of a ragged layer must fail closed.
    let shared_sign_dir = tempfile::tempdir()?;
    build_pkg(shared_sign_dir.path(), [3, 3], [4, 2], [4, 4], true, &|_| {});
    let shared_err = format!("{:#}", open_package(shared_sign_dir.path(), ragged_forms).unwrap_err());
    assert!(shared_err.contains("shares down sign_in"), "{shared_err}");

    // 4. Unlisted layer 7 with non-uniform experts [4, 3] must fail closed.
    let unlisted_ragged_dir = tempfile::tempdir()?;
    build_pkg(unlisted_ragged_dir.path(), [3, 4], [4, 2], [4, 3], false, &|_| {});
    let unlisted_err = format!("{:#}", open_package(unlisted_ragged_dir.path(), ragged_forms).unwrap_err());
    assert!(unlisted_err.contains("unlisted routed layer"), "{unlisted_err}");

    Ok(())
}

#[test]
fn ragged_layer_threshold_95pct_boundary_and_zero_block_rank_shard() -> Result<()> {
    assert_eq!(RAGGED_FILLED_THRESHOLD_PCT, 95);

    // Exact 1000-block denominator: 949 (<95%) -> Ragged, 950 (==95%) -> ZeroFilledFull, 951 -> ZeroFilledFull.
    let make_summary = |full_blocks: usize, blocks: Vec<usize>| RaggedLayerSummary {
        full_blocks,
        blocks,
    };
    let below = make_summary(100, vec![49, 100, 100, 100, 100, 100, 100, 100, 100, 100]);
    let exact = make_summary(100, vec![50, 100, 100, 100, 100, 100, 100, 100, 100, 100]);
    let above = make_summary(100, vec![51, 100, 100, 100, 100, 100, 100, 100, 100, 100]);
    assert_eq!((below.kept_blocks(), below.total_blocks()), (949, 1000));
    assert_eq!(below.dispatch_mode(), RaggedLayerMode::Ragged);
    assert!(below.uses_ragged_storage());
    assert_eq!((exact.kept_blocks(), exact.total_blocks()), (950, 1000));
    assert_eq!(exact.dispatch_mode(), RaggedLayerMode::ZeroFilledFull);
    assert!(!exact.uses_ragged_storage());
    assert_eq!((above.kept_blocks(), above.total_blocks()), (951, 1000));
    assert_eq!(above.dispatch_mode(), RaggedLayerMode::ZeroFilledFull);
    assert!(!above.uses_ragged_storage());

    // Real NemoChonk-Flash denominator (128 experts * 56 full_blocks = 7168):
    // 6809 / 7168 = 94.9916% -> Ragged; 6810 / 7168 = 95.0056% -> ZeroFilledFull.
    let mut b_below = vec![56usize; 128];
    let mut to_cut = 7168 - 6809;
    for b in &mut b_below {
        let d = to_cut.min(40);
        *b -= d;
        to_cut -= d;
    }
    let mut b_above = b_below.clone();
    b_above[0] += 1;
    assert_eq!(make_summary(56, b_below).dispatch_mode(), RaggedLayerMode::Ragged);
    assert_eq!(make_summary(56, b_above).dispatch_mode(), RaggedLayerMode::ZeroFilledFull);

    // Zero-block rank shard (`n_e = 1, world = 2`): alternating rank takes the single block,
    // the sibling rank gets `count_blocks == 0`.
    let e0_r0 = RaggedExpertShard::for_expert(1, 0, 2, 0)?;
    let e0_r1 = RaggedExpertShard::for_expert(1, 0, 2, 1)?;
    assert_eq!((e0_r0.start_blocks, e0_r0.count_blocks), (0, 1));
    assert_eq!((e0_r1.start_blocks, e0_r1.count_blocks), (1, 0));
    let e1_r0 = RaggedExpertShard::for_expert(1, 1, 2, 0)?;
    let e1_r1 = RaggedExpertShard::for_expert(1, 1, 2, 1)?;
    assert_eq!((e1_r0.start_blocks, e1_r0.count_blocks), (0, 0));
    assert_eq!((e1_r1.start_blocks, e1_r1.count_blocks), (0, 1));

    Ok(())
}

/// An FP8 matrix as the source stores it, with partial blocks at both edges: taken with its scales by a family that opted in,
/// and refused by name whenever a key, the scales or the feature flag say something else.
#[test]
fn an_exact_matrix_may_stay_in_fp8_with_block_scales() -> Result<()> {
    const GATE: &str = "model.layers.0.attention.f_proj.weight";
    const SCALE: &str = "model.layers.0.attention.f_proj.weight_scale_inv";
    let forms = Forms { block_float: true, ..Forms::default() };
    let build = |edit: &dyn Fn(&mut Value)| {
        let dir = tempfile::tempdir().unwrap();
        let mut records = block_float_records(GATE, [320, 200], Some(5)).into_iter().map(|(name, record)| (name, 0, record)).collect::<Vec<_>>();
        let plain = |shape: Vec<usize>| (json!({"kind":"exact","dtype":"F32","role":"norm","shape":shape}), vec![PartSpec("data", "F32", shape, Vec::new())]);
        records.push(("few".into(), 0, plain(vec![5])));
        let [mut second, scales] = block_float_records("second.weight", [128, 128], None);
        second.1.0["block_float"]["scale"] = json!("second.weight_scale_inv");
        records.extend([second, scales].map(|(name, record)| (name, 0, record)));
        write_package(dir.path(), json!({}), records, |root| edit(root));
        dir
    };
    let open = |edit: &dyn Fn(&mut Value), forms| open_package(build(edit).path(), forms);

    let manifest = open(&|_| {}, forms)?;
    let record = &manifest.records[GATE];
    assert_eq!(record.kind, Kind::BlockFloat { scale: SCALE.into() });
    assert_eq!((record.parts["data"].dtype.clone(), record.parts["data"].byte_length), (cuteafd_core::DType::F8E4M3, 320 * 200));
    let scales = &manifest.records[SCALE];
    assert_eq!((&scales.kind, &scales.shape, scales.parts["data"].byte_length), (&Kind::Exact, &vec![3, 2], 3 * 2 * 4));

    // A role that asks for the matrix alone gets its scales too.
    let dir = build(&|_| {});
    let read = |name: &str| fs::read(dir.path().join(name)).unwrap();
    let role = Manifest::read_role(dir.path(), forms, &read(MANIFEST), &read(INDEX), None, |name| name == GATE)?;
    assert_eq!(role.records.keys().map(String::as_str).collect::<Vec<_>>(), [GATE, SCALE]);

    let refuse = |edit: &dyn Fn(&mut Value), forms, wanted: &str| {
        let error = format!("{:#}", open(edit, forms).expect_err(wanted));
        assert!(error.contains(wanted), "{error}\nwithout: {wanted}");
    };
    refuse(&|_| {}, Forms::default(), "unsupported required_features");
    refuse(&|root| root["meta"]["required_features"] = json!([BLOCK_FLOAT_FEATURE, "more"]), forms, "unsupported required_features");
    refuse(&|root| root["meta"]["required_features"] = json!([]), forms, "block_float without");
    refuse(&|root| { root["meta"].as_object_mut().unwrap().remove("required_features"); }, forms, "block_float without");
    refuse(&|root| for name in [GATE, "second.weight"] {
        root["tensors"][name].as_object_mut().unwrap().remove("block_float");
    }, forms, "no record has block_float");
    let key = |name: &'static str, value: Value| move |root: &mut Value| root["tensors"][GATE]["block_float"][name] = value.clone();
    for (name, value, wanted) in [
        ("format", json!("fp4"), "no program for"), ("format", json!("mxfp8"), "no program for"), ("format", Value::Null, "no program for"),
        ("block", json!([32, 32]), "no program for"), ("block", json!([128]), "no program for"), ("block", json!(128), "no program for"),
        ("more", json!(1), "exact keys"), ("scale", Value::Null, "must name a record"), ("scale", json!("nobody"), "nobody is no exact F32 record"),
        // One scale too few, a record that is no exact F32, and the matrix itself.
        ("scale", json!("few"), "few is no exact F32 record"), ("scale", json!(GATE), "is no exact F32 record"),
    ] {
        refuse(&key(name, value), forms, wanted);
    }
    for (name, field, value, wanted) in [
        (GATE, "dtype", json!("F8_E5M2"), "no program for"), (GATE, "dtype", json!("BF16"), "no program for"),
        (GATE, "block_float", json!("fp8"), "must be a JSON object"), (GATE, "block_float", Value::Null, "must be a JSON object"),
        (SCALE, "dtype", json!("BF16"), "is no exact F32 record"), (SCALE, "shape", json!([3, 3]), "is no exact F32 record"),
        (SCALE, "role", json!("norm"), "has another role or layer"), (SCALE, "layer", json!(1), "has another role or layer"),
        (GATE, "other", json!(1), "unexpected tensor record fields"),
    ] {
        refuse(&|root| root["tensors"][name][field] = value.clone(), forms, wanted);
    }
    // Two matrices of one shape with the same scales.
    refuse(&|root| {
        root["tensors"]["second.weight"]["block_float"] = root["tensors"][GATE]["block_float"].clone();
        root["tensors"]["second.weight"]["shape"] = json!([320, 200]);
    }, forms, "shares its block scales");
    Ok(())
}

#[test]
fn native_fq6_rot64_requires_the_selected_path_code_and_signs() -> Result<()> {
    const KV_A: &str = "model.dfly_layers.3.self_attn.kv_a_proj_with_mqa.weight";
    const SIGN_IN: &str = "DRAFT.in.kv_a";
    let forms = Forms {
        native_fq6_rot64: &["model.dfly_layers.*.self_attn.kv_a_proj_with_mqa.weight"],
        ..Default::default()
    };
    for (name, code, block) in [
        (KV_A, "fq6", 128), (KV_A, "fq4", 128), (KV_A, "plain8", 128), (KV_A, "fq6", 16),
        ("model.layers.3.self_attn.kv_a_proj_with_mqa.weight", "fq6", 128),
        ("model.dfly_layers..self_attn.kv_a_proj_with_mqa.weight", "fq6", 128),
        ("model.dfly_layers.x.self_attn.kv_a_proj_with_mqa.weight", "fq6", 128),
        ("model.dfly_layers.3.self_attn.kv_b_proj.weight", "fq6", 128),
        ("model.dfly_layers.3.self_attn.kv_a_proj_with_mqa.bias", "fq6", 128),
        ("model.dfly_layers.3.self_attn.kv_a_proj_with_mqa.weight.extra", "fq6", 128),
    ] {
        let dir = tempfile::tempdir()?;
        write_package(dir.path(), json!({}), vec![
            (SIGN_IN, -1, signs_record(128, block, 21)),
            (name, -1, linear_record(code, [64, 128], [128, 64], SIGN_IN, 22)),
        ], |_| {});
        assert!(open_package(dir.path(), Forms::default()).is_err());
        let result = open_package(dir.path(), forms);
        if (name, code, block) == (KV_A, "fq6", 128) {
            let manifest = result?;
            assert_eq!(manifest.records[name].kind, Kind::Fq6Rot64 { sign_in: SIGN_IN.into() });
            assert!(Bf16Rows::open(dir.path(), &manifest, name).is_err());
        } else {
            assert!(result.is_err(), "{name} {code} {block}");
        }
    }
    Ok(())
}

/// #1749: a shard's header is refused for a key that comes twice, wherever it is and however it is written.
#[test]
fn a_shard_header_with_a_key_twice_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let meta = format!(r#""format":"fitq","version":"{VERSION}","tile_order":"input_major","manifest":"{MANIFEST}""#);
    let entry = r#""dtype":"U8","shape":[1],"data_offsets":[0,1]"#;
    let read = |body: String| {
        let offset = 1024usize;
        let mut raw = body.into_bytes();
        assert_eq!(raw.pop(), Some(b'}'));
        raw.resize(offset - 9, b' ');
        raw.push(b'}');
        let mut file = (raw.len() as u64).to_le_bytes().to_vec();
        file.extend(raw);
        file.resize(16384, 0);
        fs::write(dir.path().join("s"), file).unwrap();
        let shard: storage::Shard = serde_json::from_value(json!({"file": "s", "bytes": 16384, "data_offset": offset})).unwrap();
        storage::headers(dir.path(), &shard)
    };
    let good = format!(r#"{{"__metadata__":{{{meta}}},"a":{{{entry},"note":{{"x":1}}}}}}"#);
    assert_eq!(read(good).unwrap().len(), 1);
    for (what, body) in [
        ("tensor", format!(r#"{{"__metadata__":{{{meta}}},"a":{{{entry}}},"a":{{{entry}}}}}"#)),
        ("escaped tensor", format!(r#"{{"__metadata__":{{{meta}}},"a":{{{entry}}},"\u0061":{{{entry}}}}}"#)),
        ("metadata", format!(r#"{{"__metadata__":{{{meta}}},"__metadata__":{{{meta}}},"a":{{{entry}}}}}"#)),
        ("in metadata", format!(r#"{{"__metadata__":{{{meta},"format":"fitq"}},"a":{{{entry}}}}}"#)),
        ("dtype", format!(r#"{{"__metadata__":{{{meta}}},"a":{{{entry},"dtype":"U8"}}}}"#)),
        ("shape", format!(r#"{{"__metadata__":{{{meta}}},"a":{{{entry},"shape":[1]}}}}"#)),
        ("data_offsets", format!(r#"{{"__metadata__":{{{meta}}},"a":{{{entry},"data_offsets":[0,1]}}}}"#)),
        ("unknown field", format!(r#"{{"__metadata__":{{{meta}}},"a":{{{entry},"x":1,"x":1}}}}"#)),
        ("in unknown field", format!(r#"{{"__metadata__":{{{meta}}},"a":{{{entry},"x":{{"y":1,"y":1}}}}}}"#)),
    ] {
        let said = format!("{:#}", read(body).err().unwrap_or_else(|| panic!("{what} twice was accepted")));
        assert!(said.contains("duplicate key"), "{what}: {said}");
    }
}

/// Every duplicate-key path in the streaming `model.safetensors.index.json` parser (`integrity::parse_index`
/// and `unique_weight_map`), including escaped Unicode keys, unknown top-level metadata, nested objects/arrays,
/// and malformed values. Disabling any check must fail this test.
#[test]
fn an_index_with_a_key_twice_is_refused() {
    let good = br#"{"metadata":{"total_size":1},"weight_map":{"a":"s0","b":"s1"},"extra":[{"x":1}]}"#;
    let parsed = integrity::parse_index(good).unwrap();
    assert_eq!(parsed.get("a").and_then(Option::as_deref), Some("s0"));
    assert_eq!(parsed.get("b").and_then(Option::as_deref), Some("s1"));
    let btree = unique_weight_map(good).unwrap();
    assert_eq!(btree.get("a").map(String::as_str), Some("s0"));
    assert_eq!(btree.get("b").map(String::as_str), Some("s1"));
    // Non-string weight_map value is rejected by unique_weight_map.
    assert!(unique_weight_map(br#"{"weight_map":{"a":123}}"#).is_err());

    for (what, body) in [
        ("weight_map twice", r#"{"weight_map":{"a":"s"},"weight_map":{"b":"s"}}"#),
        ("escaped weight_map", r#"{"weight_map":{"a":"s"},"\u0077eight_map":{"b":"s"}}"#),
        ("unknown top-level twice", r#"{"metadata":{},"metadata":{},"weight_map":{"a":"s"}}"#),
        ("escaped unknown top-level", r#"{"extra":1,"\u0065xtra":2,"weight_map":{"a":"s"}}"#),
        ("inside unknown top-level object", r#"{"metadata":{"k":1,"k":2},"weight_map":{"a":"s"}}"#),
        ("inside unknown top-level array", r#"{"metadata":[{"k":1,"\u006b":2}],"weight_map":{"a":"s"}}"#),
        ("inside weight_map exact", r#"{"weight_map":{"a":"s","a":"s"}}"#),
        ("inside weight_map escaped", r#"{"weight_map":{"a":"s","\u0061":"s"}}"#),
        ("inside malformed weight_map object value", r#"{"weight_map":{"a":{"x":1,"x":2}}}"#),
        ("inside malformed weight_map array value", r#"{"weight_map":{"a":[{"x":1,"\u0078":2}]}}"#),
        ("inside non-object weight_map array", r#"{"weight_map":[{"x":1,"x":2}]}"#),
        ("inside non-object root array", r#"[{"x":1,"\u0078":2}]"#),
    ] {
        let said = format!(
            "{:#}",
            integrity::parse_index(body.as_bytes())
                .err()
                .unwrap_or_else(|| panic!("{what} was accepted"))
        );
        assert!(said.contains("duplicate key"), "{what}: {said}");
        let said_btree = format!(
            "{:#}",
            unique_weight_map(body.as_bytes())
                .err()
                .unwrap_or_else(|| panic!("unique_weight_map accepted {what}"))
        );
        assert!(said_btree.contains("duplicate key"), "unique_weight_map {what}: {said_btree}");
    }
}

/// Every duplicate-key path in the streaming `fitq_manifest.json` parser (`manifest::parse`), covering all 5
/// top-level known keys, unknown top-level keys, `tensors` entries, all 17 known tensor-record fields, `parts`
/// (including both small-vec and >16 HashSet-spillover paths), `block_float`, unknown tensor fields, and nested
/// duplicates inside malformed scalar fields. Disabling any check must fail this test.
#[test]
fn a_manifest_with_a_key_twice_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let valid_root = generate(dir.path(), false);
    let valid_bytes = serde_json::to_vec(&valid_root).unwrap();
    assert!(manifest::parse(&valid_bytes).is_ok());

    let meta = serde_json::to_string(&valid_root["meta"]).unwrap();
    let base_hdr = format!(r#""format":"FITQ","version":2,"tile_order":"input_major","meta":{meta}"#);
    let base_tensor = r#""kind":"exact","shape":[1],"layer":0,"role":"norm","shard":0,"parts":{"data":"a"},"dtype":"F32""#;

    // 1. Top-level manifest & tensors-map duplicate keys.
    let mut cases: Vec<(&str, String)> = vec![
        ("top format", format!(r#"{{{base_hdr},"format":"FITQ","tensors":{{}}}}"#)),
        ("top version", format!(r#"{{{base_hdr},"version":2,"tensors":{{}}}}"#)),
        ("top tile_order", format!(r#"{{{base_hdr},"tile_order":"input_major","tensors":{{}}}}"#)),
        ("top meta", format!(r#"{{{base_hdr},"meta":{meta},"tensors":{{}}}}"#)),
        ("top tensors", format!(r#"{{{base_hdr},"tensors":{{}},"tensors":{{}}}}"#)),
        ("top escaped tensors", format!(r#"{{{base_hdr},"tensors":{{}},"\u0074ensors":{{}}}}"#)),
        ("inside meta", format!(r#"{{"format":"FITQ","version":2,"tile_order":"input_major","meta":{{"snapshot":"a","snapshot":"b"}},"tensors":{{}}}}"#)),
        ("top unknown", format!(r#"{{{base_hdr},"ext":1,"ext":2,"tensors":{{}}}}"#)),
        ("top escaped unknown", format!(r#"{{{base_hdr},"ext":1,"\u0065xt":2,"tensors":{{}}}}"#)),
        ("inside top unknown object", format!(r#"{{{base_hdr},"ext":{{"k":1,"k":2}},"tensors":{{}}}}"#)),
        ("inside top unknown array", format!(r#"{{{base_hdr},"ext":[{{"k":1,"\u006b":2}}],"tensors":{{}}}}"#)),
        ("inside non-object tensors array", format!(r#"{{{base_hdr},"tensors":[{{"k":1,"k":2}}]}}"#)),
        ("inside non-object root array", r#"[{"k":1,"\u006b":2}]"#.into()),
        ("tensor name exact", format!(r#"{{{base_hdr},"tensors":{{"t":{{{base_tensor}}},"t":{{{base_tensor}}}}}}}"#)),
        ("tensor name escaped", format!(r#"{{{base_hdr},"tensors":{{"t":{{{base_tensor}}},"\u0074":{{{base_tensor}}}}}}}"#)),
    ];

    // 2. All 17 known fields inside RawTensor.
    for (label, extra) in [
        ("field kind", r#""kind":"exact","kind":"exact""#),
        ("field shape", r#""shape":[1],"shape":[1]"#),
        ("field layer", r#""layer":0,"layer":0"#),
        ("field role", r#""role":"norm","role":"norm""#),
        ("field shard", r#""shard":0,"shard":0"#),
        ("field parts", r#""parts":{"data":"a"},"parts":{"data":"a"}"#),
        ("field dtype", r#""dtype":"F32","dtype":"F32""#),
        ("field block_float", r#""block_float":{"format":"fp8","block":[128,128],"scale":"s"},"block_float":{"format":"fp8","block":[128,128],"scale":"s"}"#),
        ("field block", r#""block":128,"block":128"#),
        ("field n", r#""n":128,"n":128"#),
        ("field rot_in", r#""rot_in":128,"rot_in":128"#),
        ("field rot_out", r#""rot_out":128,"rot_out":128"#),
        ("field sign_in", r#""sign_in":"s","sign_in":"s""#),
        ("field tile_order", r#""tile_order":"input_major","tile_order":"input_major""#),
        ("field effort", r#""effort":"low","effort":"low""#),
        ("field code", r#""code":"fq4","code":"fq4""#),
        ("field unit", r#""unit":0.125,"unit":0.125"#),
    ] {
        cases.push((label, format!(r#"{{{base_hdr},"tensors":{{"t":{{{extra}}}}}}}"#)));
    }

    // 3. Parts map duplicates (small vec, escaped, and >16 HashSet-spillover), block_float nested,
    //    unknown tensor fields, and nested duplicates inside malformed values of every scalar visitor.
    let many_parts: String = (0..18).map(|i| format!(r#""p{i}":"v{i}""#)).collect::<Vec<_>>().join(",");
    cases.extend([
        ("inside parts exact", format!(r#"{{{base_hdr},"tensors":{{"t":{{"parts":{{"data":"a","data":"b"}}}}}}}}"#)),
        ("inside parts escaped", format!(r#"{{{base_hdr},"tensors":{{"t":{{"parts":{{"data":"a","\u0064ata":"b"}}}}}}}}"#)),
        ("inside parts spillover pre", format!(r#"{{{base_hdr},"tensors":{{"t":{{"parts":{{{many_parts},"p0":"dup"}}}}}}}}"#)),
        ("inside parts spillover post", format!(r#"{{{base_hdr},"tensors":{{"t":{{"parts":{{{many_parts},"p17":"dup"}}}}}}}}"#)),
        ("inside parts dup after non-string", format!(r#"{{{base_hdr},"tensors":{{"t":{{"parts":{{"data":123,"data":"b"}}}}}}}}"#)),
        ("inside parts non-string value", format!(r#"{{{base_hdr},"tensors":{{"t":{{"parts":{{"data":{{"x":1,"x":2}}}}}}}}}}"#)),
        ("inside parts non-string seq value", format!(r#"{{{base_hdr},"tensors":{{"t":{{"parts":{{"data":[{{"x":1,"x":2}}]}}}}}}}}"#)),
        ("inside parts non-object array", format!(r#"{{{base_hdr},"tensors":{{"t":{{"parts":[{{"x":1,"x":2}}]}}}}}}"#)),
        ("inside block_float", format!(r#"{{{base_hdr},"tensors":{{"t":{{"block_float":{{"format":"fp8","format":"fp8"}}}}}}}}"#)),
        ("tensor unknown exact", format!(r#"{{{base_hdr},"tensors":{{"t":{{{base_tensor},"u":1,"u":2}}}}}}"#)),
        ("tensor unknown escaped", format!(r#"{{{base_hdr},"tensors":{{"t":{{{base_tensor},"u":1,"\u0075":2}}}}}}"#)),
        ("inside tensor unknown", format!(r#"{{{base_hdr},"tensors":{{"t":{{{base_tensor},"u":{{"y":1,"y":2}}}}}}}}"#)),
        ("non-object tensor array", format!(r#"{{{base_hdr},"tensors":{{"t":[{{"y":1,"y":2}}]}}}}"#)),
        ("malformed kind map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"kind":{{"y":1,"y":2}}}}}}}}"#)),
        ("malformed kind seq", format!(r#"{{{base_hdr},"tensors":{{"t":{{"kind":[{{"y":1,"y":2}}]}}}}}}"#)),
        ("malformed shape map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"shape":{{"y":1,"y":2}}}}}}}}"#)),
        ("malformed shape elem map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"shape":[{{"y":1,"y":2}}]}}}}}}"#)),
        ("malformed shape elem seq", format!(r#"{{{base_hdr},"tensors":{{"t":{{"shape":[[{{"y":1,"y":2}}]]}}}}}}"#)),
        ("malformed layer map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"layer":{{"y":1,"y":2}}}}}}}}"#)),
        ("malformed layer seq", format!(r#"{{{base_hdr},"tensors":{{"t":{{"layer":[{{"y":1,"y":2}}]}}}}}}"#)),
        ("malformed role map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"role":{{"y":1,"y":2}}}}}}}}"#)),
        ("malformed role seq", format!(r#"{{{base_hdr},"tensors":{{"t":{{"role":[{{"y":1,"y":2}}]}}}}}}"#)),
        ("malformed shard map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"shard":{{"y":1,"y":2}}}}}}}}"#)),
        ("malformed shard seq", format!(r#"{{{base_hdr},"tensors":{{"t":{{"shard":[{{"y":1,"y":2}}]}}}}}}"#)),
        ("malformed dtype map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"dtype":{{"y":1,"y":2}}}}}}}}"#)),
        ("malformed dtype seq", format!(r#"{{{base_hdr},"tensors":{{"t":{{"dtype":[{{"y":1,"y":2}}]}}}}}}"#)),
        ("malformed block map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"block":{{"y":1,"y":2}}}}}}}}"#)),
        ("malformed block seq", format!(r#"{{{base_hdr},"tensors":{{"t":{{"block":[{{"y":1,"y":2}}]}}}}}}"#)),
        ("malformed sign_in map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"sign_in":{{"y":1,"y":2}}}}}}}}"#)),
        ("malformed sign_in seq", format!(r#"{{{base_hdr},"tensors":{{"t":{{"sign_in":[{{"y":1,"y":2}}]}}}}}}"#)),
        ("malformed tile_order map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"tile_order":{{"y":1,"y":2}}}}}}}}"#)),
        ("malformed tile_order seq", format!(r#"{{{base_hdr},"tensors":{{"t":{{"tile_order":[{{"y":1,"y":2}}]}}}}}}"#)),
        ("malformed effort map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"effort":{{"y":1,"y":2}}}}}}}}"#)),
        ("malformed effort seq", format!(r#"{{{base_hdr},"tensors":{{"t":{{"effort":[{{"y":1,"y":2}}]}}}}}}"#)),
        ("malformed code map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"code":{{"y":1,"y":2}}}}}}}}"#)),
        ("malformed code seq", format!(r#"{{{base_hdr},"tensors":{{"t":{{"code":[{{"y":1,"y":2}}]}}}}}}"#)),
        ("malformed unit map", format!(r#"{{{base_hdr},"tensors":{{"t":{{"unit":{{"y":1,"y":2}}}}}}}}"#)),
        ("malformed unit seq", format!(r#"{{{base_hdr},"tensors":{{"t":{{"unit":[{{"y":1,"y":2}}]}}}}}}"#)),
    ]);

    let index_bytes = fs::read(dir.path().join(INDEX)).unwrap();
    for (what, body) in cases {
        let said = format!(
            "{:#}",
            manifest::parse(body.as_bytes())
                .err()
                .unwrap_or_else(|| panic!("manifest::parse accepted {what}"))
        );
        assert!(said.contains("duplicate key"), "{what}: {said}");
        // Also verify through the full public Manifest::read entry point.
        let said_pub = format!(
            "{:#}",
            Manifest::read(dir.path(), Forms::default(), body.as_bytes(), &index_bytes, None)
                .err()
                .unwrap_or_else(|| panic!("Manifest::read accepted {what}"))
        );
        assert!(said_pub.contains("duplicate key"), "Manifest::read {what}: {said_pub}");
    }
}
