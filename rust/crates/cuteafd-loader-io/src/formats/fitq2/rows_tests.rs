use super::super::fixture::{generate_every_form, int8row_record, linear_matrix, linear_outputs, linear_record, payload_scale, payload_word, open_package, signs_record, write_package, PartSpec, EVERY_FORM};
use super::*;
use serde_json::json;
use sha2::{Digest, Sha256};

const HEAD: &str = "lm_head.weight";
const EMBEDDING: &str = "model.embed_tokens.weight";

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn bf16(bytes: &[u8]) -> Vec<u16> {
    bytes.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect()
}

fn read(source: &Bf16Rows, range: Range<usize>) -> Result<Vec<u8>> {
    let mut out = vec![0; range.len() * source.shape()[1] * 2];
    source.read_into(range, &mut out)?;
    Ok(out)
}

fn all(source: &Bf16Rows) -> Vec<u8> {
    read(source, 0..source.shape()[0]).unwrap()
}

fn head(code: &str, shape: [usize; 2]) -> (tempfile::TempDir, Bf16Rows) {
    let dir = tempfile::tempdir().unwrap();
    write_package(dir.path(), json!({}), vec![
        ("HEAD.in", -1, signs_record(shape[1], 128, 21)),
        (HEAD, -1, linear_record(code, shape, [128, 1], "HEAD.in", 22)),
    ], |_| {});
    let rows = Bf16Rows::open(dir.path(), &open_package(dir.path(), EVERY_FORM).unwrap(), HEAD).unwrap();
    (dir, rows)
}

/// An unrotated `u8` matrix with the given parts, all input signs positive except value 1.
fn plain_head(rows: usize, u8s: Vec<u8>, s_row: Vec<f32>) -> Result<Vec<u8>> {
    let dir = tempfile::tempdir()?;
    let signs = (json!({"kind":"signs","role":"signs","n":128,"block":128,"shape":[128]}),
        vec![PartSpec("bits", "U32", vec![4], (0..4u32).flat_map(|i| (u32::from(i == 0) << 1).to_le_bytes()).collect())]);
    let record = (json!({"kind":"plain8","role":"head","shape":[rows,128],"rot_in":128,"rot_out":1,"sign_in":"HEAD.in"}),
        vec![PartSpec("s_row", "F32", vec![rows], s_row.into_iter().flat_map(f32::to_le_bytes).collect()),
            PartSpec("u8", "U8", vec![rows, 128], u8s)]);
    write_package(dir.path(), json!({}), vec![("HEAD.in", -1, signs), (HEAD, -1, record)], |_| {});
    read(&Bf16Rows::open(dir.path(), &open_package(dir.path(), EVERY_FORM)?, HEAD)?, 0..rows)
}

fn embedding_rows(shape: [usize; 2], scales: &[u16], u8s: &[u8]) -> Result<(tempfile::TempDir, Bf16Rows)> {
    let dir = tempfile::tempdir()?;
    write_package(dir.path(), json!({}), vec![(EMBEDDING, -1, int8row_record(shape, scales, u8s.to_vec()))], |_| {});
    let rows = Bf16Rows::open(dir.path(), &open_package(dir.path(), EVERY_FORM)?, EMBEDDING)?;
    Ok((dir, rows))
}

fn embedding(shape: [usize; 2], scales: &[u16], u8s: &[u8]) -> Result<Vec<u8>> {
    Ok(all(&embedding_rows(shape, scales, u8s)?.1))
}

#[test]
fn int8row_matches_hand_computed_values() {
    // F16 scales 1, -0.5, 2^-24 (the smallest subnormal) and 1 + 2^-10.
    let out = embedding([4, 3], &[0x3c00, 0xb800, 0x0001, 0x3c01],
        &[0, 128, 255, 0, 129, 192, 129, 127, 0, 129, 0, 255]).unwrap();
    assert_eq!(bf16(&out), [
        0xc300, 0x0000, 0x42fe, // -128, 0, 127
        0x4280, 0xbf00, 0xc200, // 64, -0.5, -32
        0x3380, 0xb380, 0xb700, // 2^-24, -2^-24, -2^-17
        0x3f80, 0xc300, 0x42fe, // 1.0009765625 and its multiples round to 1, -128 and 127
    ]);
    // Halfway cases go to even: 1 + 1.5 / 128 up to 1 + 2 / 128, and 1 + 0.5 / 128 down to 1.
    let out = embedding([2, 1], &[0x3c0c, 0x3c04], &[129, 129]).unwrap();
    assert_eq!(bf16(&out), [0x3f82, 0x3f80]);
    let scales = [0x0c, 0x3c, 0x04, 0x3c];
    let packed = [129, 129];
    let decode = |s: &[u8], p: &[u8], dst: &mut [u8]| {
        Bf16Rows::decode_int8_block(EMBEDDING, DECODE_ROWS..DECODE_ROWS + 2, 1, s, p, dst)
    };
    let mut block = [0; 4];
    decode(&scales, &packed, &mut block).unwrap();
    assert_eq!(block.as_slice(), out);
    assert!(decode(&scales[..3], &packed, &mut block).is_err());
    assert!(decode(&scales, &packed[..1], &mut block).is_err());
    assert!(decode(&scales, &packed, &mut block[..3]).is_err());
    for scale in [0x0000u16, 0x8000, 0x7c00, 0x7e00] {
        let [lo, hi] = scale.to_le_bytes();
        let err = decode(&[0x0c, 0x3c, lo, hi], &packed, &mut block).unwrap_err();
        assert!(err.to_string().contains(&format!("scale of row {}", DECODE_ROWS + 1)));
        let error = embedding([2, 1], &[0x3c00, scale], &[1, 1]).unwrap_err().to_string();
        assert!(error.contains(EMBEDDING) && error.contains("scale of row 1"), "{scale:#x}: {error}");
    }
}

#[test]
fn head_input_rotation_matches_hand_computed_values() {
    // Row 0 holds 1 at input 0: every output is 1 / sqrt(128). Row 1 holds 1 at input 1: the signs alternate.
    // Row 2 has row scale -2. Input 1 has a negative sign.
    let mut u8s = vec![128u8; 128 * 128];
    (u8s[0], u8s[128 + 1], u8s[2 * 128]) = (129, 129, 129);
    let mut s_row = vec![1f32; 128];
    s_row[2] = -2.0;
    let out = bf16(&plain_head(128, u8s.clone(), s_row.clone()).unwrap());
    let (one, two) = (0x3db5u16, 0x3e35u16); // 0.08838835 and 0.1767767
    for k in 0..128 {
        let flip = if k == 1 { 0x8000 } else { 0 };
        assert_eq!(out[k], one ^ flip, "row 0 input {k}");
        assert_eq!(out[128 + k], one ^ flip ^ if k % 2 == 1 { 0x8000 } else { 0 }, "row 1 input {k}");
        assert_eq!(out[256 + k], two ^ 0x8000 ^ flip, "row 2 input {k}");
        assert_eq!(out[384 + k] & 0x7fff, 0, "row 3 input {k}");
    }
    for scale in [0.0, f32::INFINITY, f32::NAN, f32::from_bits(1)] {
        s_row[5] = scale;
        let error = plain_head(128, u8s.clone(), s_row.clone()).unwrap_err().to_string();
        assert!(error.contains(HEAD) && error.contains("scale of row 5"), "{scale}: {error}");
    }
}

/// A normal row scale whose values, or only their rounding, leave BF16.
#[test]
fn values_outside_bf16_are_refused_by_row() {
    let refused = |result: Result<Vec<u8>>, row: usize| {
        let error = format!("{:#}", result.unwrap_err());
        assert!(error.contains(HEAD) && error.contains(&format!("row {row} has values outside the range of BF16")), "{error}");
    };
    // plain8, row 5. One value overflows to infinity; two of them cancel to NaN in the rotation.
    for values in [&[255u8][..], &[255, 255]] {
        let (mut u8s, mut s_row) = (vec![128u8; 128 * 128], vec![1f32; 128]);
        u8s[5 * 128..][..values.len()].copy_from_slice(values);
        s_row[5] = f32::MAX;
        refused(plain_head(128, u8s, s_row), 5);
    }
    // Every input 1: output 0 is the scale times sqrt(128). 3.38e38 rounds to a finite BF16, 3.40e38 does not.
    let sum = |value: f32| {
        let (mut u8s, mut s_row) = (vec![128u8; 128 * 128], vec![1f32; 128]);
        u8s[7 * 128..][..128].fill(129);
        s_row[7] = value / 128f32.sqrt();
        plain_head(128, u8s, s_row)
    };
    assert_eq!(bf16(&sum(3.38e38).unwrap())[7 * 128], 0x7f7e);
    refused(sum(3.40e38), 7);

    // Packed, row 37 of a range that starts at 32.
    let dir = tempfile::tempdir().unwrap();
    let (record, mut parts) = linear_record("fq6", [128, 128], [128, 1], "HEAD.in", 22);
    parts[0].3[37 * 4..][..4].copy_from_slice(&f32::MAX.to_le_bytes());
    write_package(dir.path(), json!({}), vec![
        ("HEAD.in", -1, signs_record(128, 128, 21)), (HEAD, -1, (record, parts)),
    ], |_| {});
    let source = Bf16Rows::open(dir.path(), &open_package(dir.path(), EVERY_FORM).unwrap(), HEAD).unwrap();
    refused(read(&source, 32..64), 37);
    read(&source, 48..64).unwrap();

    // int8row cannot overflow: the largest F16 scale times -128 is far inside BF16.
    assert_eq!(bf16(&embedding([1, 1], &[0x7bff], &[0]).unwrap()), [0xcb00]);
}

/// Every head code against MCQ's reference decoder (`quantization/tests/test_mcq_fitq2.py` writes the file).
#[test]
fn head_rows_match_the_reference_decoder() {
    let golden: Value = serde_json::from_str(include_str!("../../../tests/fixtures/fitq2_rows_golden.json")).unwrap();
    assert_eq!(golden.as_object().unwrap().len(), 6);
    for (name, want) in golden.as_object().unwrap() {
        if name != "plain8" {
            let (marker, count, unit_bits) = code(name).unwrap();
            let tile_code = tile_code(marker).unwrap();
            assert_eq!((tile_code.words, unit(marker).unwrap().to_bits()), (count, unit_bits), "{name}");
            let tile: Vec<u32> = (0..count as u32).map(|i| super::super::fixture::payload_word(22, i)).collect();
            assert_eq!(hex(&decode_tile(tile_code, &tile)), want["tile"].as_str().unwrap(), "{name}: tile");
        }
        let (dir, source) = head(name, [128, 256]);
        let out = all(&source);
        let manifest = open_package(dir.path(), EVERY_FORM).unwrap();
        let record = &manifest.records[HEAD];
        let Kind::InputRotated { marker, sign_in } = &record.kind else { panic!() };
        let decoder = RotatedRows::new(*marker, 256).unwrap();
        let read_part = |r: &Record, field: &str| {
            let part = &r.parts[field];
            let mut bytes = vec![0; part.byte_length as usize];
            File::open(dir.path().join(&r.shard)).unwrap().read_exact_at(&mut bytes, part.byte_offset).unwrap();
            bytes
        };
        let mut scales = read_part(record, "s_row");
        let signs = read_part(&manifest.records[sign_in], "bits");
        let data = read_part(record, if name == "plain8" { "u8" } else { "streams" });
        let mut delivered = vec![0; out.len()];
        let mut decode = |s: &[u8], bits: &[u8], input: &[u8]| {
            decoder.decode(HEAD, DECODE_ROWS..DECODE_ROWS + 128, s, bits, input, &mut delivered)
        };
        assert!(decode(&scales[..511], &signs, &data).is_err());
        assert!(decode(&scales, &signs[..31], &data).is_err());
        assert!(decode(&scales, &signs, &data[1..]).is_err());
        decode(&scales, &signs, &data).unwrap();
        for invalid in [0., f32::NAN, f32::INFINITY, f32::from_bits(1)] {
            scales[4..8].copy_from_slice(&invalid.to_le_bytes());
            let err = decode(&scales, &signs, &data).unwrap_err();
            assert!(err.to_string().contains(&format!("scale of row {}", DECODE_ROWS + 1)));
        }
        assert!(delivered == out, "{name}: delivered rows");
        for (row, want) in want["rows"].as_object().unwrap() {
            let row: usize = row.parse().unwrap();
            assert_eq!(hex(&out[row * 512..][..512]), want.as_str().unwrap(), "{name}: row {row}");
        }
        assert_eq!(hex(&Sha256::digest(&out)), want["sha256"].as_str().unwrap(), "{name}: all rows");
    }
}

/// The two halves of a 2-card split, and any other run of rows, are the same rows, also across a chunk.
#[test]
fn ranges_are_rows_of_the_whole_matrix() {
    let rows = DECODE_ROWS + 128;
    let scales: Vec<u16> = (0..rows as u16).map(|i| 0x2c00 + i).collect();
    let u8s: Vec<u8> = (0..rows * 128).map(|i| (i % 251) as u8).collect();
    for name in ["fq6", "fq5p5", "plain8", "int8row"] {
        let (_dir, source) = if name == "int8row" {
            embedding_rows([rows, 128], &scales, &u8s).unwrap()
        } else {
            head(name, [rows, 128])
        };
        assert_eq!(source.shape(), [rows, 128]);
        let whole = all(&source);
        for range in [0..rows / 2, rows / 2..rows, 16..48, DECODE_ROWS - 16..DECODE_ROWS + 16, 64..64] {
            let mut out = vec![0; range.len() * 256];
            source.read_into(range.clone(), &mut out).unwrap();
            assert!(out == whole[range.start * 256..range.end * 256], "{name}: {range:?}");
        }
        let mut out = vec![0; 16 * 256];
        assert_eq!(source.read_into(8..24, &mut out).is_ok(), !name.starts_with("fq"), "{name}");
        assert!(source.read_into(rows - 8..rows + 8, &mut out).is_err());
        assert!(source.read_into(0..32, &mut out).is_err(), "{name}: short output");
    }
}

#[test]
fn open_rejects_malformed_scale_extents() {
    let dir = tempfile::tempdir().unwrap();
    generate_every_form(dir.path(), json!({}), |_| {});
    let mut manifest = open_package(dir.path(), EVERY_FORM).unwrap();
    for (name, field, width) in [(EMBEDDING, "scale", 2), (HEAD, "s_row", 4)] {
        let bytes = manifest.records[name].parts[field].byte_length;
        for len in [bytes - width, bytes - 1, bytes + 1, bytes + width] {
            manifest.records.get_mut(name).unwrap().parts.get_mut(field).unwrap().byte_length = len;
            let err = Bf16Rows::open(dir.path(), &manifest, name).unwrap_err();
            assert!(err.to_string().contains(&format!("invalid {field} byte length")), "{err}");
        }
    }
}

#[test]
fn only_the_embedding_and_the_head_are_decoded() {
    let dir = tempfile::tempdir().unwrap();
    generate_every_form(dir.path(), json!({}), |_| {});
    let manifest = open_package(dir.path(), EVERY_FORM).unwrap();
    for name in [EMBEDDING, HEAD] {
        assert_eq!(Bf16Rows::open(dir.path(), &manifest, name).unwrap().shape(), [128, 256]);
    }
    for name in ["model.layers.0.self_attn.o_proj.weight", "vit.layers.0.q_proj.weight", "vit.patch.weight", "missing"] {
        let error = Bf16Rows::open(dir.path(), &manifest, name).unwrap_err().to_string();
        assert!(error.contains(name), "{error}");
    }
}

/// The planned host memory: the scales, then the bytes and the BF16 rows of at most 16 x 1024 rows. For a tall and
/// narrow matrix, reading the scales takes more.
#[test]
fn host_bytes_cover_opening_and_decoding() {
    let bytes = |rows| Bf16Rows::host_bytes(&Kind::Int8Row, [rows, 4096]).unwrap();
    assert_eq!(bytes(100), 100 * 4 + 100 * 4096 * 3);
    assert_eq!(bytes(154_880), 154_880 * 4 + 16_384 * 4096 * 3);
    let narrow = |rows| Bf16Rows::host_bytes(&Kind::Int8Row, [rows, 4]).unwrap();
    assert_eq!(narrow(98_304), 98_304 * 6); // where both take the same
    assert_eq!(narrow(98_303), 98_303 * 4 + 16_384 * 4 * 3);
    assert_eq!(narrow(98_305), 98_305 * 6);
    assert!(Bf16Rows::host_bytes(&Kind::Int8Row, [usize::MAX, 2]).is_err());
    // A head also keeps one flag per input. plain8: one FP64 row per thread. fq6: 1.5 bytes read and unpacked per
    // value, and 16 FP64 rows per thread.
    let head = |marker, rows| Bf16Rows::host_bytes(&Kind::InputRotated { marker, sign_in: "s".into() }, [rows, 4096]).unwrap();
    assert_eq!(head(8, 154_880), 154_880 * 4 + 4096 + 16_384 * 4096 * 3 + 16 * 4096 * 8);
    assert_eq!(head(1046, 154_880), 154_880 * 4 + 4096 + 16_384 * 4096 / 2 * 7 + 16 * 16 * 4096 * 8);
    let tall = Bf16Rows::host_bytes(&Kind::InputRotated { marker: 8, sign_in: "s".into() }, [1 << 20, 16]).unwrap();
    assert_eq!(tall, (1 << 20) * 12 + 16); // reading the scales takes more
    assert!(Bf16Rows::host_bytes(&Kind::InputRotated { marker: 2030, sign_in: "s".into() }, [128, 128]).is_err());
    assert!(Bf16Rows::host_bytes(&Kind::Exact, [128, 128]).is_err());
}

/// Time of the real head and embedding sizes on one thread: `--ignored --nocapture` in a release build.
#[test]
#[ignore = "writes 0.65 GB and measures"]
fn full_size_time() {
    let start = std::time::Instant::now();
    let (_dir, source) = head("fq6", [120832, 3072]);
    println!("write {:?}", start.elapsed());
    let start = std::time::Instant::now();
    let mut out = vec![0; 1024 * 3072 * 2];
    for row in (0..120832).step_by(1024) {
        source.read_into(row..row + 1024, &mut out).unwrap();
    }
    println!("decode {:?}", start.elapsed());
}

/// The outputs of a `plain8` matrix, from its definition: signs, a transform of 128 outputs, row scales, bytes, a
/// transform of 128 inputs, signs.
#[test]
fn linear_outputs_match_the_definition_of_a_matrix() {
    let (n, k, rows) = (128, 256, 3);
    let sign = |seed: u32, i: usize| if payload_word(seed, i as u32 / 32) >> (i % 32) & 1 == 1 { -1.0 } else { 1.0 };
    let hadamard = |i: usize, j: usize| if (i & j).count_ones() % 2 == 0 { 128f64.sqrt().recip() } else { -128f64.sqrt().recip() };
    let byte = |i: usize| f64::from(payload_word(22, i as u32 / 4) >> (8 * (i % 4)) & 255) - 128.0;
    let x: Vec<f32> = (0..rows * k).map(|i| (payload_word(5, i as u32) % 255) as f32 - 127.0).collect();
    let out = linear_outputs(tempfile::tempdir().unwrap().path(), "plain8", [n, k], [21, 22], &x).unwrap();
    assert_eq!(out.len(), rows * n);
    let (mut error, mut norm) = (0.0, 0.0);
    for row in 0..rows {
        let rotated: Vec<f64> = (0..k).map(|i| (0..128).map(|j| {
            let j = i / 128 * 128 + j;
            hadamard(i % 128, j % 128) * sign(21, j) * f64::from(x[row * k + j])
        }).sum()).collect();
        let sums: Vec<f64> = (0..n).map(|o| f64::from(payload_scale(o))
            * (0..k).map(|i| byte(o * k + i) * rotated[i]).sum::<f64>()).collect();
        for o in 0..n {
            let want = sign(23, o) * (0..128).map(|j| hadamard(o, j) * sums[j]).sum::<f64>();
            error += (f64::from(out[row * n + o]) - want).powi(2);
            norm += want * want;
        }
    }
    assert!((error / norm).sqrt() < 0.003, "relative error {}", (error / norm).sqrt());
}

#[test]
fn a_matrix_gives_its_outputs() {
    let (n, k, rows) = (256, 384, 2);
    let x: Vec<f32> = (0..rows * k).map(|i| (payload_word(5, i as u32) % 255) as f32 - 127.0).collect();
    for code in ["fq6", "plain8"] {
        let dir = || tempfile::tempdir().unwrap();
        let wanted = linear_outputs(dir().path(), code, [n, k], [21, 22], &x).unwrap();
        let matrix = linear_matrix(dir().path(), code, [n, k], [21, 22]).unwrap();
        let (mut error, mut norm) = (0.0, 0.0);
        for (row, x) in x.chunks_exact(k).enumerate() {
            for (o, w) in matrix.chunks_exact(k).enumerate() {
                let (found, wanted) = (w.iter().zip(x).map(|(&w, &x)| f64::from(w) * f64::from(x)).sum::<f64>(), f64::from(wanted[row * n + o]));
                (error, norm) = (error + (found - wanted).powi(2), norm + wanted * wanted);
            }
        }
        assert!((error / norm).sqrt() < 1e-5, "{code}: {}", (error / norm).sqrt());
    }
}

#[test]
fn linear_outputs_refuse_shapes_without_whole_blocks() {
    let dir = tempfile::tempdir().unwrap();
    for (shape, inputs) in [([0, 128], 128), ([128, 0], 128), ([128, 0], 0), ([64, 128], 128), ([128, 64], 64), ([128, 128], 0), ([128, 128], 129)] {
        let error = linear_outputs(dir.path(), "fq6", shape, [21, 22], &vec![1.0; inputs]).unwrap_err().to_string();
        assert!(error.contains("inputs for a"), "{shape:?}: {error}");
    }
}
