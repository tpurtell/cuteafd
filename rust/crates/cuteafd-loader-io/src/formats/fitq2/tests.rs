use super::*;
use fixture::*;
use serde_json::json;
use std::fs;

fn load(dir: &Path, bytes: &[u8]) -> Result<Manifest> {
    Manifest::read(dir, bytes, &fs::read(dir.join(INDEX))?, None)
}

#[test]
fn canonical_ascii_and_duplicates() {
    let mut v = json!({"é":"🚀","a":[1e-6,1.0,1e20]});
    assert_eq!(
        integrity::canonical(&mut v).unwrap(),
        br#"{"a":[1e-06,1.0,1e+20],"\u00e9":"\ud83d\ude80"}"#
    );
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
fn signature_weights_and_binding_are_independent() {
    let dir = tempfile::tempdir().unwrap();
    let d = dir.path();
    let mut root = generate(d, false);
    let mut add = json!({"schema":"cuteafd-fitq-v1","required_features":[],"source":{"repo":"test","revision":"pin"},"base":{"snapshot":VERSION,"spec_revision":"b54863b","weights_sha256":root["meta"]["weights_sha256"]}});
    let read = |v: &Value| {
        Manifest::read(
            d,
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
    root["meta"]["tensor_sha256"]["input"] = "a".repeat(64).into();
    assert!(load(d, &integrity::canonical(&mut root).unwrap())
        .unwrap_err()
        .to_string()
        .contains("signature"));
    assert!(load(d, &sign(&mut root))
        .unwrap_err()
        .to_string()
        .contains("weights_sha256"));
    root["meta"]["tensor_sha256"]
        .as_object_mut()
        .unwrap()
        .remove("input");
    assert!(load(d, &sign(&mut root))
        .unwrap_err()
        .to_string()
        .contains("coverage"));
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
        ("meta/snapshot", json!("1.0")),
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
        assert!(load(d, &seal(&mut root)).is_err(), "{path}");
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
        assert!(load(d, &seal(&mut r)).is_err(), "{field}");
    }
    assert!(Manifest::read(
        d,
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
        let lane = (n % 8) * 4 + k % 8 / 2;
        let slot = (n % 16 / 8) * 4 + (k % 16 / 8) * 2 + k % 2;
        assert_eq!(tiled[tile * 256 + lane * 8 + slot], *b);
    }
}
