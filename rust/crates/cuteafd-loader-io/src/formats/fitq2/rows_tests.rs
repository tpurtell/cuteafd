use super::super::fixture::{generate_every_form, int8row_record, linear_matrix, linear_outputs, linear_record, low_outputs, payload_scale, payload_word, open_package, signs_record, write_package, PartSpec, EVERY_FORM};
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
        let encoding = record.kind.encoding().unwrap();
        let decoder = RotatedRows::new(encoding, [DECODE_ROWS + 128, 256]).unwrap();
        let read_part = |r: &Record, field: &str| {
            let part = &r.parts[field];
            let mut bytes = vec![0; part.byte_length as usize];
            File::open(dir.path().join(&r.shard)).unwrap().read_exact_at(&mut bytes, part.byte_offset).unwrap();
            bytes
        };
        let mut scales = read_part(record, "s_row");
        let signs = read_part(&manifest.records[encoding.sign_in], "bits");
        let data = read_part(record, if name == "plain8" { "u8" } else { "streams" });
        let mut delivered = vec![0; out.len()];
        let mut decode = |s: &[u8], bits: &[u8], input: &[u8]| {
            decoder.decode(HEAD, DECODE_ROWS..DECODE_ROWS + 128, s, [bits, &[]], input, &mut delivered)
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
    let tall = Bf16Rows::host_bytes(&Kind::InputRotated { marker: 8, sign_in: "s".into() }, [1 << 20, 128]).unwrap();
    assert_eq!(tall, (1 << 20) * 12 + 128); // reading the scales takes more
    // 64 outputs rotated together: 64 FP64 rows per thread, and a flag per output too.
    let decoded = |marker, shape, rot_in, rot_out| Bf16Rows::host_bytes(
        &Kind::Decoded { marker, rot_in, rot_out, sign_in: "s".into() }, shape).unwrap();
    assert_eq!(decoded(8, [576, 4096], 128, 64), 576 * 4 + 4096 + 576 + 576 * 4096 * 3 + 16 * 64 * 4096 * 8);
    assert_eq!(decoded(1046, [1152, 4304], 16, 1), 1152 * 4 + 4304 + 1152 * 4304 / 2 * 7 + 16 * 16 * 4304 * 8);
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

const KV_A: &str = "model.layers.15.attention.kv_a_proj_with_mqa.weight";
const FC2: &str = "model.visual.blocks.0.mlp.linear_fc2.weight";
/// What a family with these two parts names.
const DECODED: Forms = Forms { int8row_embedding: false, input_rotated_head: false, mapped_tables: false, native_fq6_vision: false, native_plain8_rot64: false, native_fq6_rot64: &[], ragged_experts: false, block_float: false, unused: None, decoded: &[
    "model.layers.*.attention.kv_a_proj_with_mqa.weight",
    "model.visual.pos_embed.weight",
    "model.visual.blocks.*.attn.qkv.weight",
    "model.visual.blocks.*.attn.proj.weight",
    "model.visual.blocks.*.mlp.linear_fc1.weight",
    "model.visual.blocks.*.mlp.linear_fc2.weight",
    "linear_proj.*.weight",
] };

/// Bytes of one stored part.
fn stored(dir: &Path, record: &Record, field: &str) -> Vec<u8> {
    let part = &record.parts[field];
    let mut bytes = vec![0; part.byte_length as usize];
    File::open(dir.join(&record.shard)).unwrap().read_exact_at(&mut bytes, part.byte_offset).unwrap();
    bytes
}

/// A matrix with the given rotations: `kv_a` for `plain8`, else a matrix of the vision tower.
fn rotated(code: &str, shape: [usize; 2], blocks: [usize; 2]) -> (tempfile::TempDir, Manifest, &'static str) {
    let (dir, name) = (tempfile::tempdir().unwrap(), if code == "plain8" { KV_A } else { FC2 });
    write_package(dir.path(), json!({}), vec![("in", -1, signs_record(shape[1], blocks[0], 21)),
        (name, -1, linear_record(code, shape, blocks, "in", 22))], |_| {});
    let manifest = open_package(dir.path(), DECODED).unwrap();
    (dir, manifest, name)
}

/// Real parts of Ling-3.3-flash, encoded and decoded by FITQ's own code (`fixtures/fitq2_decoded/make_cases.py`).
#[test]
fn decoded_matrices_match_fitqs_reader() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fitq2_decoded");
    let manifest = open_package(&dir, DECODED).unwrap();
    let reference = std::fs::read(dir.join("decoded_fp32.safetensors")).unwrap();
    let start = 8 + u64::from_le_bytes(reference[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&reference[8..start]).unwrap();
    let mut cases = Vec::new();
    for (name, record) in &manifest.records {
        let Some(Encoding { marker, rot_in, rot_out, .. }) = record.kind.encoding() else { continue };
        let source = Bf16Rows::open(&dir, &manifest, name).unwrap();
        let [from, to] = [0, 1].map(|i| start + header[name.as_str()]["data_offsets"][i].as_u64().unwrap() as usize);
        assert_eq!(header[name.as_str()]["shape"], json!(source.shape()));
        let want: Vec<u16> = reference[from..to].chunks_exact(4)
            .map(|b| to_bf16(f32::from_le_bytes(b.try_into().unwrap()))).collect();
        assert!(bf16(&all(&source)) == want, "{name}");
        cases.push((name.rsplit('.').nth(1).unwrap(), marker, rot_in, rot_out));
    }
    assert_eq!(cases, [("kv_a_proj_with_mqa", 8, 128, 64), ("qkv", 1046, 128, 1), ("linear_fc1", 1046, 128, 1),
        ("linear_fc2", 1046, 16, 1)]);
}

/// The decoder below 2 bits that the card tests take their expected rows from, against FITQ's own
/// (`fixtures/fitq2_low_dense/make_cases.py`).
#[test]
fn outputs_below_two_bits_match_fitqs_reader() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fitq2_low_dense");
    let manifest = open_package(&dir, EVERY_FORM).unwrap();
    let reference = std::fs::read(dir.join("decoded.safetensors")).unwrap();
    let start = 8 + u64::from_le_bytes(reference[..8].try_into().unwrap()) as usize;
    let header: Value = serde_json::from_slice(&reference[8..start]).unwrap();
    let floats = |name: String| -> Vec<f32> {
        let [from, to] = [0, 1].map(|i| start + header[&name]["data_offsets"][i].as_u64().unwrap() as usize);
        reference[from..to].chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect()
    };
    let mut codes = Vec::new();
    for (name, record) in &manifest.records {
        let Kind::Linear { marker, sign_in } = &record.kind else { continue };
        let code = slots::code_kind(*marker as usize).unwrap();
        let [streams, s_row, outputs] = ["streams", "s_row", "out_signs"].map(|field| stored(&dir, record, field));
        let inputs = stored(&dir, &manifest.records[sign_in], "bits");
        let found = low_outputs(code, [record.shape[0], record.shape[1]], [&streams, &s_row, &inputs, &outputs], &floats(format!("{name}.x"))).unwrap();
        let wanted = floats(format!("{name}.y"));
        assert_eq!(found.len(), wanted.len());
        let (error, norm) = found.iter().zip(&wanted).fold((0.0, 0.0), |(error, norm), (&a, &b)|
            (error + (f64::from(a) - f64::from(b)).powi(2), norm + f64::from(b).powi(2)));
        assert!((error / norm).sqrt() < 1e-5, "{name} in {code}: {}", (error / norm).sqrt());
        codes.push(code);
    }
    codes.sort_unstable();
    assert_eq!(codes, ["fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75"]);
}

/// Every pair of block sizes, against `diag(s_out) H_out W~ H_in diag(s_in)` summed up term by term.
#[test]
fn both_rotations_match_their_definition() {
    let (rows, cols) = (128, 256);
    let sign = |seed: u32, i: usize| if payload_word(seed, i as u32 / 32) >> (i % 32) & 1 == 1 { -1.0 } else { 1.0 };
    let hadamard = |i: usize, j: usize, block: usize|
        if (i & j).count_ones() % 2 == 0 { 1.0 } else { -1.0 } / (block as f64).sqrt();
    let stored: Vec<f64> = (0..rows * cols).map(|i| f64::from(payload_scale(i / cols)
        * (f32::from((payload_word(22, i as u32 / 4) >> (8 * (i % 4))) as u8) - 128.0))).collect();
    for blocks in [[16, 1], [128, 1], [16, 64], [128, 64]] {
        let [rot_in, rot_out] = blocks;
        let half: Vec<f64> = (0..rows * cols).map(|i| {
            let (row, k) = (i / cols, i % cols);
            let sum: f64 = (0..rot_in).map(|j| stored[row * cols + k / rot_in * rot_in + j] * hadamard(k % rot_in, j, rot_in)).sum();
            sum * sign(21, k)
        }).collect();
        let (dir, manifest, name) = rotated("plain8", [rows, cols], blocks);
        let found = bf16(&all(&Bf16Rows::open(dir.path(), &manifest, name).unwrap()));
        for (i, found) in found.into_iter().enumerate() {
            let (row, k) = (i / cols, i % cols);
            let sum: f64 = (0..rot_out).map(|j| half[(row / rot_out * rot_out + j) * cols + k] * hadamard(row % rot_out, j, rot_out)).sum();
            let want = if rot_out > 1 { sum * sign(23, row) } else { sum };
            let error = (f64::from(f32::from_bits(u32::from(found) << 16)) - want).abs();
            assert!(error <= want.abs() / 256.0 + 1e-6, "{blocks:?} row {row} input {k}: {want}, error {error}");
        }
    }
}

/// Any split into whole rotation blocks gives the bytes of one pass, in the mounted reader, on several threads, and in
/// the decoder of the push receiver. A split inside a block is refused.
#[test]
fn decoded_ranges_threads_and_delivered_blocks_agree() {
    let rows = DECODE_ROWS + 192;
    for (code, shape, blocks) in [("plain8", [rows, 128], [128, 64]), ("fq6", [rows, 144], [16, 1]),
        ("fq6", [rows, 128], [128, 64]), ("plain8", [rows, 48], [16, 1])] {
        let (dir, manifest, name) = rotated(code, shape, blocks);
        let source = Bf16Rows::open(dir.path(), &manifest, name).unwrap();
        let (whole, width, step) = (all(&source), shape[1] * 2, source.row_step());
        assert_eq!(step, blocks[1].max(if code == "plain8" { 1 } else { 16 }));
        for range in [0..64, 64..rows, DECODE_ROWS - 64..DECODE_ROWS + 64, rows..rows] {
            assert!(read(&source, range.clone()).unwrap() == whole[range.start * width..range.end * width], "{code} {range:?}");
        }
        if step > 1 {
            for range in [0..step / 2, step / 2..step, step / 2..step + step / 2] {
                assert!(read(&source, range).unwrap_err().to_string().contains("invalid rows"));
            }
        }
        let mut threads = vec![0; whole.len()];
        std::thread::scope(|scope| for (index, out) in threads.chunks_mut(192 * width).enumerate() {
            let source = &source;
            scope.spawn(move || source.read_into(index * 192..index * 192 + out.len() / width, out).unwrap());
        });
        assert!(threads == whole, "{code} {blocks:?}: threads");

        let record = &manifest.records[name];
        let decoder = RotatedRows::new(record.kind.encoding().unwrap(), shape).unwrap();
        let signs = [stored(dir.path(), &manifest.records["in"], "bits"),
            if blocks[1] > 1 { stored(dir.path(), record, "out_signs") } else { Vec::new() }];
        let (scales, data) = (stored(dir.path(), record, "s_row"), stored(dir.path(), record, decoder.field()));
        for range in [0..DECODE_ROWS, DECODE_ROWS..rows] {
            let run = decoder.encoded_bytes(range.len()).unwrap();
            let block: Vec<u8> = match decoder.tile_bytes() {
                None => data[range.start * shape[1]..][..run].to_vec(),
                Some(tile) => (0..shape[1] / 16).flat_map(|column| {
                    let at = (column * rows / 16 + range.start / 16) * tile;
                    data[at..at + range.len() / 16 * tile].iter().copied()
                }).collect(),
            };
            let mut out = vec![0; range.len() * width];
            let scales = &scales[4 * range.start..4 * range.end];
            decoder.decode(name, range.clone(), scales, signs.each_ref().map(Vec::as_slice), &block, &mut out).unwrap();
            assert!(out == whole[range.start * width..range.end * width], "{code} {blocks:?}: delivered {range:?}");
            for missing in 0..2 {
                if blocks[missing] == 1 { continue; }
                let mut signs = signs.each_ref().map(Vec::as_slice);
                signs[missing] = &[];
                let error = format!("{:#}", decoder.decode(name, range.clone(), scales, signs, &block, &mut out).unwrap_err());
                assert!(error.contains(name) && error.contains(["input signs", "output signs"][missing]), "{error}");
            }
        }
    }
}

/// Time of one Ling-3.3-flash vision tower and its nine `kv_a` matrices: `--ignored --nocapture` in a release build.
#[test]
#[ignore = "writes 0.4 GB and measures"]
fn ling33_decode_time() {
    let mut shapes = vec![("fq6", [4096, 4608], [128, 1], 1), ("fq6", [4096, 4096], [128, 1], 1), ("fq6", [2304, 1152], [128, 1], 1)];
    shapes.extend([("fq6", [1152, 1152], [128, 1], 27), ("fq6", [3456, 1152], [128, 1], 27), ("fq6", [4304, 1152], [128, 1], 27),
        ("fq6", [1152, 4304], [16, 1], 27), ("plain8", [576, 4096], [128, 64], 9)]);
    let (mut one, mut many) = ([0.0; 2], [0.0; 2]);
    for (code, shape, blocks, count) in shapes {
        let (dir, manifest, name) = rotated(code, shape, blocks);
        let mut out = vec![0u8; shape[0] * shape[1] * 2];
        let part = usize::from(code == "plain8");
        for (threads, total) in [(1, &mut one), (DECODE_THREADS, &mut many)] {
            let start = std::time::Instant::now();
            for _ in 0..count {
                let source = Bf16Rows::open(dir.path(), &manifest, name).unwrap();
                // As `fitq2_staging::decode_bf16_rows` shares the rows out.
                let share = if threads == 1 { shape[0] } else { DECODE_ROWS };
                std::thread::scope(|scope| for (index, out) in out.chunks_mut(share * shape[1] * 2).enumerate() {
                    let source = &source;
                    scope.spawn(move || source.read_into(index * share..index * share + out.len() / shape[1] / 2, out).unwrap());
                });
            }
            total[part] += start.elapsed().as_secs_f64();
        }
        println!("{code} {shape:?} x {count} done");
    }
    println!("vision, kv_a: {one:.3?} s on one thread, {many:.3?} s as staged");
}

fn unhex(s: &str) -> Vec<u8> {
    assert_eq!(s.len() % 2, 0);
    s.as_bytes()
        .chunks_exact(2)
        .map(|pair| u8::from_str_radix(std::str::from_utf8(pair).unwrap(), 16).unwrap())
        .collect()
}

/// Bit-exact verification of `int8row` and `packedrow (fq6)` mapped tables against the upstream
/// FITQ 2.0 Python oracle (`fitq.format.tables` + `fitq.format.header` -> `fitq2_mapped_tables_golden.json`).
#[test]
fn mapped_int8row_and_packedrow_fq6_match_upstream_fitq_oracle_bit_exact() {
    use super::super::fixture::{int8row_record_with_role, packedrow_fq6_record};
    use crate::MappedFitq2Table;

    let golden: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/fitq2_mapped_tables_golden.json"
    ))
    .unwrap();
    let cases = golden["cases"].as_array().unwrap();
    assert_eq!(cases.len(), 6);
    let forms = Forms { mapped_tables: true, ..Forms::default() };

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let kind = case["kind"].as_str().unwrap();
        let rows = case["shape"][0].as_u64().unwrap() as usize;
        let cols = case["shape"][1].as_u64().unwrap() as usize;
        let scale_bits: Vec<u16> = case["scales_f16_bits"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| u16::try_from(v.as_u64().unwrap()).unwrap())
            .collect();
        let data = unhex(case["data_hex"].as_str().unwrap());
        let expected_bf16 = unhex(case["bf16_hex"].as_str().unwrap());
        let expected_sha = case["bf16_sha256"].as_str().unwrap();
        assert_eq!(hex(&Sha256::digest(&expected_bf16)), expected_sha, "{name}");

        let dir = tempfile::tempdir().unwrap();
        let record_name = format!("layers.1.engram.{name}");
        let rec_spec = match kind {
            "int8row" => int8row_record_with_role("table", [rows, cols], &scale_bits, data.clone()),
            "packedrow" => {
                assert_eq!(case["unit_f32_bits"].as_u64().unwrap() as u32, FITQ2_FQ6_UNIT_BITS);
                // Also verify exact q-values per row against upstream `packed_row_qvalues`.
                let expected_q = unhex(case["q_hex"].as_str().unwrap());
                let row_bytes = packedrow_fq6_row_bytes(cols).unwrap();
                for r in 0..rows {
                    let mut q_out = vec![0u8; cols];
                    decode_packedrow_fq6_qvalues(
                        &data[r * row_bytes..(r + 1) * row_bytes],
                        &mut q_out,
                    )
                    .unwrap();
                    assert_eq!(
                        q_out,
                        &expected_q[r * cols..(r + 1) * cols],
                        "{name} row {r} q-values differ from upstream fitq"
                    );
                }
                packedrow_fq6_record([rows, cols], &scale_bits, data.clone())
            }
            other => panic!("unexpected golden kind {other}"),
        };
        write_package(dir.path(), json!({}), vec![(record_name.as_str(), 1, rec_spec)], |_| {});
        let manifest = open_package(dir.path(), forms).unwrap();
        // SAFETY: immutable temp shard lives for the test.
        let table = unsafe {
            MappedFitq2Table::open_record(dir.path(), &record_name, &manifest.records[&record_name])
                .unwrap()
        };
        assert_eq!(table.rows(), rows as u64);
        assert_eq!(table.cols(), cols);

        // 1. Gather all rows in forward order and verify bit-exact BF16 equality.
        let all_ids: Vec<u64> = (0..rows as u64).collect();
        let mut got_bf16 = vec![0u8; rows * cols * 2];
        table.gather_bf16_into(&all_ids, &mut got_bf16).unwrap();
        assert_eq!(
            got_bf16, expected_bf16,
            "{name}: MappedFitq2Table::gather_bf16_into diverged from upstream fitq oracle"
        );
        assert_eq!(hex(&Sha256::digest(&got_bf16)), expected_sha, "{name}");

        // 2. Gather permuted + duplicate row IDs and verify exact per-row slices.
        let perm = [rows as u64 - 1, 0, rows as u64 / 2, rows as u64 - 1];
        let mut perm_bf16 = vec![0u8; perm.len() * cols * 2];
        table.gather_bf16_into(&perm, &mut perm_bf16).unwrap();
        for (slot, &row_id) in perm.iter().enumerate() {
            let r = row_id as usize;
            assert_eq!(
                &perm_bf16[slot * cols * 2..(slot + 1) * cols * 2],
                &expected_bf16[r * cols * 2..(r + 1) * cols * 2],
                "{name} perm slot {slot} row {r}"
            );
        }
    }
}

/// Verify on-gather scale validation (zero, negative, Inf, NaN rejected; positive subnormal and
/// SCALE_FLOOR accepted), noncanonical unit rejection, and 64-bit addressing past `2^31 / stride`
/// on sparse official-sized (384M-row) FITQ 2.0 mapped tables without eager loading.
#[test]
fn mapped_fitq2_table_enforces_scale_validation_and_64bit_high_row_offsets() {
    use crate::MappedFitq2Table;

    // 1. Scale validator boundary checks.
    for valid in [0x0001u16, 0x03ff, 0x0400, 0x3c00, 0x7bff] {
        assert!(is_valid_fitq2_table_f16_scale(valid), "0x{valid:04x} should be valid");
        assert!(validate_fitq2_table_f16_scale("t", 0, &valid.to_le_bytes()).is_ok());
    }
    for invalid in [0x0000u16, 0x8000, 0x8001, 0xbc00, 0x7c00, 0xfc00, 0x7e00, 0xfe01] {
        assert!(!is_valid_fitq2_table_f16_scale(invalid), "0x{invalid:04x} must fail");
        assert!(validate_fitq2_table_f16_scale("t", 7, &invalid.to_le_bytes()).is_err());
    }
    // Noncanonical unit rejected directly by test-only decoder.
    let mut out = vec![0u8; 256 * 2];
    let err = decode_packedrow_fq6_row(
        "t",
        0,
        0x3d00_0000,
        &0x3c00u16.to_le_bytes(),
        &vec![0x55u8; 192],
        &mut out,
    )
    .unwrap_err();
    assert!(err.to_string().contains("non-canonical fq6 unit"), "{err:#}");

    // 2. Sparse 384M-row mapped tables: place live rows past `2^31 / stride` (offset > 98 GiB / 73 GiB)
    //    and confirm zero eager scan (bad scale at untouched row 0 never triggers until gathered!).
    const BIG_ROWS: usize = 384_006_168;
    const HIGH_ROW: u64 = 384_006_167;
    let dir = tempfile::tempdir().unwrap();

    // int8row: 384M * 256 B = ~98.3 GiB data + ~768 MiB scales
    let int8_path = dir.path().join("engram_int8.safetensors");
    let int8_data_off = 512u64;
    let int8_scale_off = int8_data_off + BIG_ROWS as u64 * 256;
    let f = File::create(&int8_path).unwrap();
    f.set_len(int8_scale_off + BIG_ROWS as u64 * 2).unwrap();
    // Row 0 deliberately left zero-scaled (0x0000) to prove open_record does ZERO eager scale scan!
    let hi_u8: Vec<u8> = (0..256).map(|c| ((c * 19 + 5) % 255) as u8).collect();
    f.write_all_at(&hi_u8, int8_data_off + HIGH_ROW * 256).unwrap();
    f.write_all_at(&0x3c00u16.to_le_bytes(), int8_scale_off + HIGH_ROW * 2).unwrap();
    let mut parts = BTreeMap::new();
    parts.insert("u8".into(), SafetensorsTensorMetadata {
        name: "layers.1.engram.embed.weight.q".into(),
        dtype: cuteafd_core::DType::U8,
        shape: vec![BIG_ROWS, 256],
        byte_offset: int8_data_off,
        byte_length: BIG_ROWS as u64 * 256,
    });
    parts.insert("scale".into(), SafetensorsTensorMetadata {
        name: "layers.1.engram.embed.weight.scales".into(),
        dtype: cuteafd_core::DType::F16,
        shape: vec![BIG_ROWS],
        byte_offset: int8_scale_off,
        byte_length: BIG_ROWS as u64 * 2,
    });
    let rec = Record {
        kind: Kind::Int8Row,
        shape: vec![BIG_ROWS, 256],
        layer: 1,
        role: "table".into(),
        shard: "engram_int8.safetensors".into(),
        parts,
    };
    // SAFETY: immutable sparse file lives through the test.
    let table = unsafe { MappedFitq2Table::open_record(dir.path(), "layers.1.engram.embed.weight", &rec).unwrap() };
    let mut bf16_hi = vec![0u8; 512];
    table.gather_bf16_into(&[HIGH_ROW], &mut bf16_hi).unwrap();
    let mut expected_hi = vec![0u8; 512];
    decode_int8row_row("ref", HIGH_ROW, &0x3c00u16.to_le_bytes(), &hi_u8, &mut expected_hi).unwrap();
    assert_eq!(bf16_hi, expected_hi);
    // Gathering untouched row 0 with 0x0000 scale MUST fail closed on gather.
    let err = table.gather_bf16_into(&[0], &mut bf16_hi).unwrap_err();
    assert!(err.to_string().contains("invalid FITQ 2.0 table F16 scale 0x0000"), "{err:#}");

    // packedrow (fq6): 384M * 192 B = ~73.7 GiB streams + ~768 MiB scales
    let fq6_path = dir.path().join("engram_fq6.safetensors");
    let fq6_data_off = 512u64;
    let fq6_scale_off = fq6_data_off + BIG_ROWS as u64 * 192;
    let f2 = File::create(&fq6_path).unwrap();
    f2.set_len(fq6_scale_off + BIG_ROWS as u64 * 2).unwrap();
    let hi_streams: Vec<u8> = (0..192).map(|c| ((c * 41 + 17) % 251 + 1) as u8).collect();
    f2.write_all_at(&hi_streams, fq6_data_off + HIGH_ROW * 192).unwrap();
    f2.write_all_at(&0x0400u16.to_le_bytes(), fq6_scale_off + HIGH_ROW * 2).unwrap();
    let mut parts2 = BTreeMap::new();
    parts2.insert("streams".into(), SafetensorsTensorMetadata {
        name: "layers.14.engram.embed.weight.streams".into(),
        dtype: cuteafd_core::DType::Unknown("U32".into()),
        shape: vec![BIG_ROWS, 48],
        byte_offset: fq6_data_off,
        byte_length: BIG_ROWS as u64 * 192,
    });
    parts2.insert("scale".into(), SafetensorsTensorMetadata {
        name: "layers.14.engram.embed.weight.scales".into(),
        dtype: cuteafd_core::DType::F16,
        shape: vec![BIG_ROWS],
        byte_offset: fq6_scale_off,
        byte_length: BIG_ROWS as u64 * 2,
    });
    let rec2 = Record {
        kind: Kind::PackedRow {
            marker: FITQ2_FQ6_MARKER,
            unit_bits: FITQ2_FQ6_UNIT_BITS,
        },
        shape: vec![BIG_ROWS, 256],
        layer: 14,
        role: "table".into(),
        shard: "engram_fq6.safetensors".into(),
        parts: parts2,
    };
    // SAFETY: immutable sparse file lives through the test.
    let table2 = unsafe { MappedFitq2Table::open_record(dir.path(), "layers.14.engram.embed.weight", &rec2).unwrap() };
    let mut bf16_fq6 = vec![0u8; 512];
    table2.gather_bf16_into(&[HIGH_ROW], &mut bf16_fq6).unwrap();
    let mut expected_fq6 = vec![0u8; 512];
    decode_packedrow_fq6_row("ref", HIGH_ROW, FITQ2_FQ6_UNIT_BITS, &0x0400u16.to_le_bytes(), &hi_streams, &mut expected_fq6).unwrap();
    assert_eq!(bf16_fq6, expected_fq6);
    // Row 0 (zero scale) fails closed on gather.
    assert!(table2.gather_bf16_into(&[0], &mut bf16_fq6).is_err());
}
