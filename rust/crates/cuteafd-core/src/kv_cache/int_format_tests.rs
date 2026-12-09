use super::*;
use crate::kv_cache::format::{
    GqaKvFormat, GqaPagePlaneKvLayout, GqaPlaneKvLayout, GqaRowKvLayout, GqaRowServingLayout, KvFormatSet, KvPrecision, MimoKvLayout,
    MlaKvFormat, MlaKvLayout, PhysicalKvLayout,
};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// K1's layouts and oracle records (`python/tools/kv_int_record_fixture.py` over sparkinfer b61817af).
const FIXTURE: &str = include_str!("../../../../../scripts/fixtures/kv-int-records.json");
/// The signed binary layout spec.
const SPEC: &str = include_str!("../../../../../docs/architecture/kv-int-record-layout.md");
/// SHA-256 of [`layout_table`], as the spec states it.
const LAYOUT_TABLE_SHA256: &str = "068744544d0b837ccee82a9db2618b96b5f04ceddec0510d91167d0a04bc8ca1";
const TABLE_BEGIN: &str = "<!-- kv-int-layout-table:begin -->\n";
const TABLE_END: &str = "<!-- kv-int-layout-table:end -->";

fn fixture() -> Value { serde_json::from_str(FIXTURE).unwrap() }

fn code(label: &str) -> KvIntCode {
    KvIntCode::ALL.into_iter().find(|c| c.label() == label).unwrap_or_else(|| panic!("code {label}"))
}

fn range(value: &Value) -> KvByteRange {
    KvByteRange { offset: value[0].as_u64().unwrap() as usize, bytes: value[1].as_u64().unwrap() as usize }
}

fn n(value: &Value) -> usize { value.as_u64().unwrap() as usize }

fn mla(content: &str, rope: &Value) -> MlaIntKvLayout {
    let rope = match rope.as_str() { Some("bf16") => MlaIntRope::Bf16, Some("i8") => MlaIntRope::I8, None => MlaIntRope::NoPe,
        other => panic!("rope {other:?}") };
    MlaIntKvLayout::new(code(content), rope)
}

fn row(k: &str, v: &str) -> GqaRowIntKvLayout {
    GqaRowIntKvLayout::ALL.into_iter().find(|l| l.k() == code(k) && l.v() == code(v)).unwrap()
}

fn hex(text: &str) -> Vec<u8> {
    (0..text.len()).step_by(2).map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap()).collect()
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

/// IEEE binary16 to binary32 (exact).
fn f16(bits: u16) -> f32 {
    let (sign, exp, man) = (bits >> 15, u32::from((bits >> 10) & 0x1f), u32::from(bits & 0x3ff));
    let magnitude = match exp {
        0 => man as f32 * 2f32.powi(-24),
        31 => if man == 0 { f32::INFINITY } else { f32::NAN },
        _ => f32::from_bits(((exp + 112) << 23) | (man << 13)),
    };
    if sign == 1 { -magnitude } else { magnitude }
}

/// binary32 to BF16, round to nearest even (`cvt.rn.bf16.f32`; the records hold no NaN).
fn bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

fn u16_at(bytes: &[u8], at: usize) -> u16 { u16::from_le_bytes([bytes[at], bytes[at + 1]]) }

fn f32_at(bytes: &[u8], at: usize) -> f32 { f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) }

/// The `index`th `code` value of a packed array starting at `base`.
fn unpack(bytes: &[u8], base: usize, index: usize, code: KvIntCode) -> u32 {
    match code {
        KvIntCode::I8 => u32::from(bytes[base + index]),
        KvIntCode::I4 => u32::from(bytes[base + index / 2] >> (4 * (index % 2)) & 0xf),
    }
}

/// One head's (or the latent's) groups as little-endian BF16: `(q - zp) * s`. Returns
/// whether some group's codes differ, so a fixture can't pass on constant groups alone.
fn dequant(record: &[u8], code: KvIntCode, dims: usize, payload: usize, scales: usize, zps: usize, out: &mut Vec<u8>) -> bool {
    let groups = dims / KV_INT_GROUP;
    let mut varied = false;
    for group in 0..groups {
        let zp = unpack(record, zps, group, code) as f32;
        let scale = f16(u16_at(record, scales + 2 * group));
        let first = unpack(record, payload, group * KV_INT_GROUP, code);
        for i in group * KV_INT_GROUP..(group + 1) * KV_INT_GROUP {
            let q = unpack(record, payload, i, code);
            varied |= q != first;
            out.extend(bf16((q as f32 - zp) * scale).to_le_bytes());
        }
    }
    if code == KvIntCode::I4 && groups % 2 == 1 {
        assert_eq!(record[zps + groups / 2] >> 4, 0, "{groups} i4 groups: the last zero-point byte's high nibble is unused and 0");
    }
    varied
}

/// Every byte outside `fields` (alignment gaps and tail padding) is zero.
fn assert_zero_outside(record: &[u8], fields: &[KvByteRange], what: &str) {
    for (at, &byte) in record.iter().enumerate() {
        if !fields.iter().any(|f| (f.offset..f.end()).contains(&at)) {
            assert_eq!(byte, 0, "{what}: byte {at} is outside every field but nonzero");
        }
    }
}

fn mla_fields(r: &MlaIntRecord) -> [KvByteRange; 5] {
    [r.latent_payload, r.rope_payload, r.latent_scales, r.rope_pair, r.latent_zps]
}

fn section_fields(s: &GqaIntSection) -> [KvByteRange; 3] { [s.payload, s.scales, s.zps] }

/// Fields in order, disjoint, inside the record; codes 16 B aligned per head.
fn assert_ordered(fields: &[KvByteRange], unaligned: usize, record: usize, what: &str) {
    let mut end = 0;
    for field in fields {
        assert!(field.offset >= end, "{what}: {field:?} overlaps the previous field");
        end = field.end();
    }
    assert_eq!(end, unaligned, "{what}");
    assert!(record >= unaligned && record - unaligned < KV_INT_RECORD_ALIGN && record % KV_INT_RECORD_ALIGN == 0, "{what}");
}

fn assert_section_aligned(s: &GqaIntSection, heads: usize, what: &str) {
    for head in 0..heads {
        assert_eq!((s.payload.offset + head * s.head_payload_bytes) % KV_INT_RECORD_ALIGN, 0, "{what} head {head}");
    }
    assert_eq!(s.scales.offset % 2, 0, "{what}");
}

#[test]
fn records_keep_the_k1_freeze_sizes() {
    // K1 `mla_record_layout` docstring and plan v2.4 §1: unpadded -> padded.
    let mla = |c, r| MlaIntKvLayout::new(c, r).record();
    use {KvIntCode::*, MlaIntRope as R};
    for (layout, unaligned, padded) in [(mla(I8, R::Bf16), 664, 672), (mla(I8, R::I8), 608, 608),
        (mla(I4, R::Bf16), 404, 416), (mla(I4, R::I8), 348, 352), (mla(I8, R::NoPe), 536, 544), (mla(I4, R::NoPe), 276, 288)] {
        assert_eq!((layout.unaligned_bytes, layout.record_bytes), (unaligned, padded), "{layout:?}");
    }
    // i8:bf16 field by field: 512 codes, 64 BF16 RoPE, 8 FP16 scales, 8 zero points, 8 B pad.
    let r = mla(I8, R::Bf16);
    assert_eq!(mla_fields(&r).map(|f| (f.offset, f.bytes)), [(0, 512), (512, 128), (640, 16), (656, 0), (656, 8)]);
    // i4:i8: 256 B of nibbles, 64 RoPE codes, scales, the FP32 pair at 336, 4 B of zero-point nibbles.
    assert_eq!(mla_fields(&mla(I4, R::I8)).map(|f| (f.offset, f.bytes)), [(0, 256), (256, 64), (320, 16), (336, 8), (344, 4)]);
    // GQA rows, 8 KV heads, K and V of one head dim (review #13).
    for (dim, i8_bytes, i4_bytes) in [(64, 1072, 560), (128, 2144, 1104), (192, 3216, 1664), (256, 4288, 2208)] {
        assert_eq!(GqaRowIntKvLayout::I8.record_bytes(8, dim, dim), i8_bytes, "D={dim}");
        assert_eq!(GqaRowIntKvLayout::I4.record_bytes(8, dim, dim), i4_bytes, "D={dim}");
    }
    // Plan v2.4 §1: per-head metadata of D=64 i8 is 64 + 3 B, of D=192 i8 is 192 + 9 B.
    for (dim, meta) in [(64, 3), (192, 9)] {
        let k = GqaRowIntKvLayout::I8.record(1, dim, dim).k;
        assert_eq!(k.head_payload_bytes + k.groups_per_head * 2 + k.zp_bytes_per_head, dim + meta);
    }
    // i8:i4 at D=128: K 1024 + V 512 codes, 32 + 32 B scales, 16 + 8 B zero points -> 1624 -> 1632.
    let split = GqaRowIntKvLayout::I8I4.record(8, 128, 128);
    assert_eq!((split.unaligned_bytes, split.record_bytes), (1624, 1632));
    assert_eq!((split.v.payload, split.v.zps), (KvByteRange { offset: 1024, bytes: 512 }, KvByteRange { offset: 1616, bytes: 8 }));
    // Planes (Step-5, drafter rings), 8 heads x 128: i8 1024 + 32 + 16 -> 1072; i4 512 + 32 + 8 -> 560.
    assert_eq!((KvIntCode::I8.plane(8, 128).record_bytes, KvIntCode::I4.plane(8, 128).record_bytes), (1072, 560));
    // An odd group count packs a lone i4 zero point per head: D=192 has 3 groups, 2 bytes per head.
    assert_eq!(KvIntCode::I4.plane(4, 192).section.zps, KvByteRange { offset: 384 + 24, bytes: 8 });
}

#[test]
fn layouts_match_the_k1_layout_functions() {
    let data = fixture();
    assert_eq!(data["layout_version"].as_u64(), Some(u64::from(KV_INT_LAYOUT_VERSION)));
    let mla_rows = data["mla_layouts"].as_array().unwrap();
    assert_eq!(mla_rows.len(), 7 * MlaIntKvLayout::ALL.len());
    for want in mla_rows {
        let got = mla(want["content"].as_str().unwrap(), &want["rope"]).record_for(n(&want["latent_dim"]));
        let what = format!("{want}");
        assert_eq!(got.rope_dims, n(&want["rope_dim"]), "{what}");
        assert_eq!(mla_fields(&got), ["latent_payload", "rope_payload", "latent_scales", "rope_meta", "latent_zps"]
            .map(|key| range(&want[key])), "{what}");
        assert_eq!((got.unaligned_bytes, got.record_bytes), (n(&want["unaligned_bytes"]), n(&want["record_bytes"])), "{what}");
    }
    let section = |got: &GqaIntSection, want: &Value, what: &str| {
        assert_eq!((got.code, got.dims, got.groups_per_head, got.head_payload_bytes, got.zp_bytes_per_head),
            (code(want["fmt"].as_str().unwrap()), n(&want["dim"]), n(&want["groups_per_head"]),
                n(&want["head_payload_bytes"]), n(&want["zp_bytes_per_head"])), "{what}");
        assert_eq!(section_fields(got), ["payload", "scales", "zps"].map(|key| range(&want[key])), "{what}");
    };
    let rows = data["gqa_row_layouts"].as_array().unwrap();
    assert_eq!(rows.len(), 5 * 5 * GqaRowIntKvLayout::ALL.len());
    for want in rows {
        let what = format!("{want}");
        let got = row(want["k"]["fmt"].as_str().unwrap(), want["v"]["fmt"].as_str().unwrap())
            .record(n(&want["kv_heads"]), n(&want["k"]["dim"]), n(&want["v"]["dim"]));
        section(&got.k, &want["k"], &what);
        section(&got.v, &want["v"], &what);
        assert_eq!((got.unaligned_bytes, got.record_bytes), (n(&want["unaligned_bytes"]), n(&want["record_bytes"])), "{what}");
    }
    let planes = data["gqa_plane_layouts"].as_array().unwrap();
    assert_eq!(planes.len(), 5 * 4 * KvIntCode::ALL.len());
    for want in planes {
        let what = format!("{want}");
        let got = code(want["fmt"].as_str().unwrap()).plane(n(&want["kv_heads"]), n(&want["dim"]));
        section(&got.section, want, &what);
        assert_eq!((got.unaligned_bytes, got.record_bytes), (n(&want["unaligned_bytes"]), n(&want["record_bytes"])), "{what}");
    }
}

#[test]
fn rust_decoder_reproduces_the_k1_oracle_records() {
    let data = fixture();
    let tokens = |want: &Value, bytes: usize| {
        let records = hex(want["records"].as_str().unwrap());
        assert_eq!(records.len(), n(&want["tokens"]) * bytes, "{}", want["records"].as_str().unwrap().len());
        records
    };
    let mla_sets = data["mla_records"].as_array().unwrap();
    // Every layout at the shipping 512 latent, plus i8:i8 and i4:i8 at 192.
    assert_eq!(mla_sets.len(), MlaIntKvLayout::ALL.len() + 2);
    let mut internal_gaps = 0;
    for want in mla_sets {
        let layout = mla(want["content"].as_str().unwrap(), &want["rope"]);
        let r = layout.record_for(n(&want["latent_dim"]));
        let what = format!("{} latent {}", layout.label(), r.latent_dims);
        // A non-512 latent can leave a zero gap before the 8 B aligned RoPE pair.
        internal_gaps += usize::from(r.rope_pair.bytes > 0 && r.rope_pair.offset > r.latent_scales.end());
        let (mut latent, mut rope) = (Vec::new(), Vec::new());
        let (mut latent_varied, mut rope_varied) = (false, false);
        for record in tokens(want, r.record_bytes).chunks(r.record_bytes) {
            assert_zero_outside(record, &mla_fields(&r), &what);
            latent_varied |= dequant(record, layout.content, r.latent_dims, r.latent_payload.offset,
                r.latent_scales.offset, r.latent_zps.offset, &mut latent);
            let payload = &record[r.rope_payload.offset..r.rope_payload.end()];
            rope_varied |= payload.iter().any(|&b| b != payload[0]);
            match layout.rope {
                MlaIntRope::Bf16 => rope.extend_from_slice(payload),
                MlaIntRope::I8 => {
                    // Every token's RoPE (a constant or a ramp) is non-zero, so its pair is too.
                    let pair = &record[r.rope_pair.offset..r.rope_pair.end()];
                    assert!(pair.iter().any(|&b| b != 0), "{what}: zero RoPE (scale, offset) pair");
                    let (scale, offset) = (f32_at(record, r.rope_pair.offset), f32_at(record, r.rope_pair.offset + 4));
                    for &q in payload {
                        rope.extend(bf16(f32::from(q).mul_add(scale, offset)).to_le_bytes());
                    }
                }
                MlaIntRope::NoPe => {}
            }
        }
        assert!(latent_varied, "{what}: every latent group is constant");
        assert!(rope_varied || layout.rope == MlaIntRope::NoPe, "{what}: constant RoPE payload");
        assert_eq!(sha256_hex(&latent), want["latent_sha256"].as_str().unwrap(), "{what} latent");
        assert_eq!(want["rope_sha256"].as_str().map(str::to_owned), (layout.rope != MlaIntRope::NoPe).then(|| sha256_hex(&rope)),
            "{what} RoPE");
    }
    assert_eq!(internal_gaps, 2, "both 192-latent sets have a gap before the RoPE pair");
    let heads = |out: &mut Vec<u8>, record: &[u8], s: &GqaIntSection, kv_heads: usize| {
        let mut varied = false;
        for head in 0..kv_heads {
            varied |= dequant(record, s.code, s.dims, s.payload.offset + head * s.head_payload_bytes,
                s.scales.offset + head * s.groups_per_head * 2, s.zps.offset + head * s.zp_bytes_per_head, out);
        }
        varied
    };
    let row_sets = data["gqa_row_records"].as_array().unwrap();
    assert_eq!(row_sets.len(), 5 * GqaRowIntKvLayout::ALL.len());
    for want in row_sets {
        let layout = row(want["k_fmt"].as_str().unwrap(), want["v_fmt"].as_str().unwrap());
        let kv_heads = n(&want["kv_heads"]);
        let r = layout.record(kv_heads, n(&want["k_dim"]), n(&want["v_dim"]));
        let what = format!("{} {kv_heads} x {}/{}", layout.label(), r.k.dims, r.v.dims);
        let (mut k, mut v) = (Vec::new(), Vec::new());
        let (mut k_varied, mut v_varied) = (false, false);
        for record in tokens(want, r.record_bytes).chunks(r.record_bytes) {
            assert_zero_outside(record, &[section_fields(&r.k), section_fields(&r.v)].concat(), &what);
            k_varied |= heads(&mut k, record, &r.k, kv_heads);
            v_varied |= heads(&mut v, record, &r.v, kv_heads);
        }
        assert!(k_varied && v_varied, "{what}: every K or every V group is constant");
        assert_eq!(sha256_hex(&k), want["k_sha256"].as_str().unwrap(), "{what} K");
        assert_eq!(sha256_hex(&v), want["v_sha256"].as_str().unwrap(), "{what} V");
    }
    let plane_sets = data["gqa_plane_records"].as_array().unwrap();
    assert_eq!(plane_sets.len(), 4 * KvIntCode::ALL.len());
    for want in plane_sets {
        let kv_heads = n(&want["kv_heads"]);
        let p = code(want["fmt"].as_str().unwrap()).plane(kv_heads, n(&want["dim"]));
        let what = format!("{} plane {kv_heads} x {}", p.section.code.label(), p.section.dims);
        let (mut values, mut varied) = (Vec::new(), false);
        for record in tokens(want, p.record_bytes).chunks(p.record_bytes) {
            assert_zero_outside(record, &section_fields(&p.section), &what);
            varied |= heads(&mut values, record, &p.section, kv_heads);
        }
        assert!(varied, "{what}: every group is constant");
        assert_eq!(sha256_hex(&values), want["values_sha256"].as_str().unwrap(), "{what}");
    }
}

#[test]
#[should_panic(expected = "i4 codes pack two per byte")]
fn odd_i4_code_counts_are_refused() { let _ = KvIntCode::I4.payload_bytes(63); }

#[test]
fn every_field_is_ordered_disjoint_and_aligned() {
    for layout in MlaIntKvLayout::ALL {
        for latent in (64..=1024).step_by(64) {
            let r = layout.record_for(latent);
            assert_ordered(&mla_fields(&r), r.unaligned_bytes, r.record_bytes, layout.label());
            assert_eq!((r.latent_payload.offset % 16, r.rope_payload.offset % 16, r.latent_scales.offset % 2),
                (0, 0, 0), "{} {latent}", layout.label());
            assert!(r.rope_pair.bytes == 0 || r.rope_pair.offset % KV_INT_ROPE_PAIR_ALIGN == 0, "{} {latent}", layout.label());
        }
    }
    for kv_heads in 1..=16 {
        for k_dim in [64, 128, 192, 256] {
            for v_dim in [64, 128, 192, 256] {
                for layout in GqaRowIntKvLayout::ALL {
                    let r = layout.record(kv_heads, k_dim, v_dim);
                    let what = format!("{} {kv_heads} x {k_dim}/{v_dim}", layout.label());
                    let fields = [r.k.payload, r.v.payload, r.k.scales, r.v.scales, r.k.zps, r.v.zps];
                    assert_ordered(&fields, r.unaligned_bytes, r.record_bytes, &what);
                    assert_section_aligned(&r.k, kv_heads, &what);
                    assert_section_aligned(&r.v, kv_heads, &what);
                }
            }
            for code in KvIntCode::ALL {
                let p = code.plane(kv_heads, k_dim);
                assert_ordered(&section_fields(&p.section), p.unaligned_bytes, p.record_bytes, code.label());
                assert_section_aligned(&p.section, kv_heads, code.label());
            }
        }
    }
}

#[test]
fn names_follow_the_k2_canonical_forms() {
    // K2 R2 (kv-mla-k2-fork 5429e3c2) `canonical_mla_kv_cache` / `mla_kv_cache_tag`.
    let names: Vec<_> = MlaIntKvLayout::ALL.iter().map(|l| (l.label(), l.program_tag(), l.program_suffix())).collect();
    assert_eq!(names, [("i8:bf16", "i8", "_i8"), ("i8:i8", "i8_i8", "_i8_i8"), ("i4:bf16", "i4", "_i4"),
        ("i4:i8", "i4_i8", "_i4_i8"), ("i8", "i8", "_i8"), ("i4", "i4", "_i4")]);
    for l in MlaIntKvLayout::ALL {
        assert_eq!(l.program_suffix(), format!("_{}", l.program_tag()));
        assert_eq!(l.program_tag(), match l.label().split_once(':') {
            Some((content, "bf16")) => content.to_owned(),
            Some((content, rope)) => format!("{content}_{rope}"),
            None => l.label().to_owned(),
        });
        assert_ne!(l.program_suffix(), MlaKvLayout::Fp8.program_suffix());
    }
    for (row, plane) in GqaRowIntKvLayout::ALL.into_iter().zip(GqaPlaneIntKvLayout::ALL) {
        assert_eq!((row.k(), row.v(), row.label(), row.program_tag(), row.program_suffix()),
            (plane.k(), plane.v(), plane.label(), plane.program_tag(), plane.program_suffix()));
        assert_eq!(row.program_tag(), row.label().replace(':', "_"));
        assert_eq!(row.program_suffix(), format!("_kv_{}", row.program_tag()));
        assert_ne!(row.program_suffix(), GqaRowKvLayout::Fp8.program_suffix());
    }
}

#[test]
fn value_sets_follow_2942() {
    // Main-model SWA: i8 only, stored as the main cache's record kind.
    assert_eq!(SwaIntKvLayout::ALL.map(|l| (l.row(), l.planes(), l.mla(MlaIntRope::Bf16))),
        [(GqaRowIntKvLayout::I8, GqaPlaneIntKvLayout::I8, MlaIntKvLayout::new(KvIntCode::I8, MlaIntRope::Bf16))]);
    // Drafters: windowed rings refuse i4, full-context rings take both.
    assert_eq!(DraftIntKvLayout::resolve(DraftRing::Windowed, KvIntCode::I8), Ok(DraftIntKvLayout::I8));
    assert!(matches!(DraftIntKvLayout::resolve(DraftRing::Windowed, KvIntCode::I4),
        Err(KvFormatError::Unsupported { cache: "windowed drafter", .. })));
    for code in KvIntCode::ALL {
        let layout = DraftIntKvLayout::resolve(DraftRing::FullContext, code).unwrap();
        assert_eq!((layout.code(), layout.label(), layout.plane(8, 128)), (code, code.label(), code.plane(8, 128)));
        assert_eq!((layout.planes().k(), layout.planes().v()), (code, code));
        // MLA drafters (Kimi K3 MLA DFlash2, ML4 mtp_dspark): a `code` latent, RoPE as the drafter stores it.
        for rope in [MlaIntRope::Bf16, MlaIntRope::I8, MlaIntRope::NoPe] {
            assert_eq!(layout.mla(rope), MlaIntKvLayout::new(code, rope), "{code:?} {rope:?}");
        }
    }
    assert_eq!(DraftIntKvLayout::I4.mla(MlaIntRope::I8).record_bytes(), 352);
    assert_eq!(GqaPlaneIntKvLayout::I8I4.v_plane(4, 192), KvIntCode::I4.plane(4, 192));
}

#[test]
fn each_cache_resolves_its_native_integer_layouts() {
    // The asymmetric i8 drafter plane and MiMo's signed per-32 record share the
    // launch spelling. MLA records can additionally select RoPE storage.
    let spellings = MlaIntKvLayout::ALL.map(MlaIntKvLayout::label).into_iter()
        .chain(GqaRowIntKvLayout::ALL.map(GqaRowIntKvLayout::label))
        .chain(DraftIntKvLayout::ALL.map(DraftIntKvLayout::label))
        .chain(SwaIntKvLayout::ALL.map(SwaIntKvLayout::label));
    for label in spellings {
        let mimo = matches!(label, "i8" | "i8:i8");
        let json = format!("\"{label}\"");
        let mla = label.parse::<MlaKvLayout>();
        if label == "i8:i4" { assert!(mla.is_err(), "{label}"); } else {
            let layout = mla.unwrap_or_else(|e| panic!("{label}: {e}"));
            assert_eq!(layout.int().map(|int| int.content.label()), Some(&label[..2]), "{label}");
            assert!(layout.float().is_err(), "{label}");
        }
        assert!(label.parse::<GqaRowKvLayout>().is_err() && serde_json::from_str::<GqaRowKvLayout>(&json).is_err(), "{label}");
        assert_eq!(label.parse::<GqaPlaneKvLayout>().is_ok(), matches!(label, "i8" | "i8:i8"), "{label}");
        assert_eq!(serde_json::from_str::<GqaPlaneKvLayout>(&json).is_ok(), label == "i8", "{label}");
        assert!(label.parse::<GqaPagePlaneKvLayout>().is_err(), "{label}");
        assert_eq!(label.parse::<MimoKvLayout>().is_ok(), mimo, "{label}");
        if let Ok(precision) = label.parse::<KvPrecision>() {
            assert!(matches!(precision, KvPrecision::I8 | KvPrecision::I4), "{label}");
        }
    }
    // Every MLA integer layout is the K1 record of that launch: RoPE layers its RoPE choice,
    // NoPE layers the latent alone.
    for &layout in MlaKvLayout::ALL {
        let Some(int) = layout.int() else { continue };
        assert_eq!(MlaIntKvLayout::ALL.iter().filter(|&&l| l == int).count(), 1);
        assert_eq!(layout.record_bytes(), int.record_bytes());
        assert_eq!(layout.nope_record_bytes(), MlaIntKvLayout::new(int.content, MlaIntRope::NoPe).record_bytes());
    }
    // Every precision a launch value can name, through every GQA resolver a family uses: only
    // the existing layouts come back.
    for precision in KvPrecision::ALL {
        let set = KvFormatSet { mla: Some(MlaKvFormat::content(precision)), gqa: Some(GqaKvFormat::uniform(precision)),
            swa: Some(precision), draft: Some(precision) };
        let integer = matches!(precision, KvPrecision::I8 | KvPrecision::I4);
        assert_eq!(set.mla(MlaKvLayout::Fp8).unwrap().int().is_some(), integer, "{precision}");
        assert_eq!(set.gqa_rows(GqaRowKvLayout::Fp8).is_err(), integer, "{precision}");
        assert_eq!(set.gqa_planes(GqaPlaneKvLayout::Fp8).is_err(), precision == KvPrecision::I4, "{precision}");
        assert_eq!(crate::kv_cache::parse_single_kv::<GqaPlaneKvLayout>(precision.label()).is_err(), precision == KvPrecision::I4, "{precision}");
        match set.mimo_swa(MimoKvLayout::Fp8) {
            Ok(layout) => assert_eq!(PhysicalKvLayout::format(layout), GqaKvFormat::uniform(precision)),
            Err(_) => assert_eq!(precision, KvPrecision::I4),
        }
        assert!(GqaPagePlaneKvLayout::resolve(GqaKvFormat::uniform(precision)).is_ok() == (precision == KvPrecision::Fp8));
        for rope in KvPrecision::ALL.into_iter().filter(|&r| r != KvPrecision::Bf16) {
            // Only an integer latent has an i8 RoPE record.
            let resolved = MlaKvLayout::resolve(MlaKvFormat { content: precision, rope });
            assert_eq!(resolved.is_ok(), integer && rope == KvPrecision::I8, "{precision}:{rope}");
        }
    }
}

/// Byte-map cell: `offset +bytes`.
fn cell(r: KvByteRange) -> String { format!("{} +{}", r.offset, r.bytes) }

fn codes_encoding(code: KvIntCode, shape: &str) -> String {
    match code {
        KvIntCode::I8 => format!("{shape} u8"),
        KvIntCode::I4 => format!("{shape} u4, two per byte, low nibble = even element"),
    }
}

fn zps_encoding(code: KvIntCode, shape: &str) -> String {
    match code {
        KvIntCode::I8 => format!("{shape} u8"),
        KvIntCode::I4 => format!("{shape} u4, two per byte, low nibble = even group, odd tail high nibble 0"),
    }
}

/// The canonical layout table the spec embeds and signs: byte maps of every shipping
/// geometry (MLA 512 latent; GQA 8 KV heads at D = 64..256 and MiMo's K 192 / V 128).
fn layout_table() -> String {
    use std::fmt::Write;
    let mut out = String::new();
    out.push_str("### MLA records (512 latent dims, 8 groups)\n");
    for layout in MlaIntKvLayout::ALL {
        let r = layout.record();
        let rope = match layout.rope {
            MlaIntRope::Bf16 => " + 64 BF16 RoPE",
            MlaIntRope::I8 => " + 64 i8 RoPE",
            MlaIntRope::NoPe => ", NoPE",
        };
        writeln!(out, "\n#### MLA `{}`{rope}: {} B, program tag `{}`\n", layout.label(), r.record_bytes, layout.program_tag()).unwrap();
        out.push_str("| Offset | Bytes | Field | Encoding |\n|---:|---:|---|---|\n");
        let fields = [
            (r.latent_payload, "latent codes", codes_encoding(layout.content, "[512]")),
            (r.rope_payload, "RoPE key", match layout.rope {
                MlaIntRope::Bf16 => "[64] BF16".into(), _ => "[64] u8".into() }),
            (r.latent_scales, "latent scales", "[8] FP16".into()),
            (r.rope_pair, "RoPE scale, offset", "FP32, FP32".into()),
            (r.latent_zps, "latent zero points", zps_encoding(layout.content, "[8]")),
        ];
        let mut end = 0;
        for (field, name, encoding) in fields.into_iter().filter(|(f, ..)| f.bytes > 0) {
            if field.offset > end {
                writeln!(out, "| {end} | {} | gap | zero |", field.offset - end).unwrap();
            }
            writeln!(out, "| {} | {} | {name} | {encoding} |", field.offset, field.bytes).unwrap();
            end = field.end();
        }
        if r.record_bytes > end {
            writeln!(out, "| {end} | {} | padding | zero |", r.record_bytes - end).unwrap();
        }
    }
    let row_dims = [(64, 64), (128, 128), (192, 192), (256, 256), (192, 128)];
    out.push_str("\n### GQA row records (8 KV heads; each cell is `offset +bytes`)\n");
    for layout in GqaRowIntKvLayout::ALL {
        writeln!(out, "\n#### GQA row `{}`: program tag `{}`\n", layout.label(), layout.program_tag()).unwrap();
        out.push_str("| Field | Encoding | D 64 | D 128 | D 192 | D 256 | K 192 / V 128 |\n|---|---|---|---|---|---|---|\n");
        let records = row_dims.map(|(k, v)| layout.record(8, k, v));
        let fields: [(&str, String, fn(&GqaIntRowRecord) -> KvByteRange); 6] = [
            ("K codes", codes_encoding(layout.k(), "[H, Dk]"), |r| r.k.payload),
            ("V codes", codes_encoding(layout.v(), "[H, Dv]"), |r| r.v.payload),
            ("K scales", "[H, Dk/64] FP16".into(), |r| r.k.scales),
            ("V scales", "[H, Dv/64] FP16".into(), |r| r.v.scales),
            ("K zero points", zps_encoding(layout.k(), "[H, Dk/64]"), |r| r.k.zps),
            ("V zero points", zps_encoding(layout.v(), "[H, Dv/64]"), |r| r.v.zps),
        ];
        for (name, encoding, get) in fields {
            writeln!(out, "| {name} | {encoding} | {} |", records.iter().map(|r| cell(get(r))).collect::<Vec<_>>().join(" | ")).unwrap();
        }
        writeln!(out, "| padding | zero | {} |", records.iter()
            .map(|r| cell(KvByteRange { offset: r.unaligned_bytes, bytes: r.record_bytes - r.unaligned_bytes }))
            .collect::<Vec<_>>().join(" | ")).unwrap();
        writeln!(out, "| record | | {} |", records.map(|r| r.record_bytes.to_string()).join(" | ")).unwrap();
    }
    out.push_str("\n### GQA plane records (one K or V plane, 8 KV heads; each cell is `offset +bytes`)\n");
    for code in KvIntCode::ALL {
        writeln!(out, "\n#### GQA plane `{}`\n", code.label()).unwrap();
        out.push_str("| Field | Encoding | D 64 | D 128 | D 192 | D 256 |\n|---|---|---|---|---|---|\n");
        let planes = [64, 128, 192, 256].map(|d| code.plane(8, d));
        let fields: [(&str, String, fn(&GqaIntPlaneRecord) -> KvByteRange); 3] = [
            ("codes", codes_encoding(code, "[H, D]"), |p| p.section.payload),
            ("scales", "[H, D/64] FP16".into(), |p| p.section.scales),
            ("zero points", zps_encoding(code, "[H, D/64]"), |p| p.section.zps),
        ];
        for (name, encoding, get) in fields {
            writeln!(out, "| {name} | {encoding} | {} |", planes.iter().map(|p| cell(get(p))).collect::<Vec<_>>().join(" | ")).unwrap();
        }
        writeln!(out, "| padding | zero | {} |", planes.iter()
            .map(|p| cell(KvByteRange { offset: p.unaligned_bytes, bytes: p.record_bytes - p.unaligned_bytes }))
            .collect::<Vec<_>>().join(" | ")).unwrap();
        writeln!(out, "| record | | {} |", planes.map(|p| p.record_bytes.to_string()).join(" | ")).unwrap();
    }
    out
}

#[test]
fn signed_layout_spec_matches_the_rust_layouts() {
    let table = layout_table();
    let digest = sha256_hex(table.as_bytes());
    let begin = SPEC.find(TABLE_BEGIN).expect("spec marks its layout table") + TABLE_BEGIN.len();
    let end = SPEC.find(TABLE_END).expect("spec closes its layout table");
    assert_eq!(&SPEC[begin..end], table, "regenerate the spec's table from layout_table()");
    let stated = SPEC.lines().find_map(|line| line.strip_prefix("Layout table SHA-256: `")?.strip_suffix('`'))
        .expect("spec states its table hash");
    assert_eq!((digest.as_str(), stated), (LAYOUT_TABLE_SHA256, LAYOUT_TABLE_SHA256));
}

#[test]
fn serving_rows_preserve_legacy_identity_and_use_k1_integer_records() {
    use crate::kv_cache::KvRecords;
    for (serving, legacy) in [
        (GqaRowServingLayout::Bf16, GqaRowKvLayout::Bf16),
        (GqaRowServingLayout::Fp8, GqaRowKvLayout::Fp8),
    ] {
        assert_eq!(serving.record_bytes(2, 256), legacy.record_bytes(2, 256));
        assert_eq!(serving.program_suffix(), legacy.program_suffix());
        assert_eq!(KvRecords::gqa_serving_rows(serving, 2, 256),
            KvRecords::gqa_rows(legacy, 2, 256));
    }
    let mut identities = std::collections::HashSet::new();
    for &serving in GqaRowServingLayout::ALL {
        let identity = KvRecords::gqa_serving_rows(serving, 2, 256);
        assert!(identities.insert(identity));
        assert_eq!(identity.record_bytes(), Some(serving.record_bytes(2, 256)));
        if let Some(integer) = serving.integer() {
            assert_eq!(serving.record_bytes(2, 256), integer.record_bytes(2, 256, 256));
            assert_eq!(serving.program_suffix(), integer.program_suffix());
            assert_eq!(serving.version(), KV_INT_LAYOUT_VERSION as u8);
        }
    }
    assert_eq!("i8:i4".parse::<GqaRowServingLayout>(), Ok(GqaRowServingLayout::I8I4));
    assert!("i8:i4".parse::<GqaRowKvLayout>().is_err());
}

/// RFC #402 R3 §2 (its `bms_layout.py`): every BMS page is `64 R + 4 H` with `sealkv_i4`
/// headers, 16 B aligned, no new padding.
#[test]
fn bms_pages_match_the_rfc_numbers() {
    // GQA i4m, D=128: (heads, record, header, page K1 -> BMS, header offsets).
    for (heads, record, header, k1, bms, offsets) in [
        (1, 144, 160, 9_216, 9_856, [9_216, 9_376, 9_536, 9_696]),
        (2, 288, 288, 18_432, 19_584, [18_432, 18_720, 19_008, 19_296]),
        (4, 560, 544, 35_840, 38_016, [35_840, 36_384, 36_928, 37_472]),
        (8, 1_104, 1_056, 70_656, 74_880, [70_656, 71_712, 72_768, 73_824]),
    ] {
        let page = BmsPageLayout::gqa_rows(GqaBmsKvLayout::I4m, heads, 128, 128, 64);
        assert_eq!((page.record, page.header, page.headers()), (record, header, 4), "{heads}");
        assert_eq!((64 * page.record, page.stride()), (k1, bms), "{heads}");
        assert_eq!((0..4).map(|b| page.header_offset(b)).collect::<Vec<_>>(), offsets, "{heads}");
        assert_eq!(page.bytes_per_token() * 64, page.stride());
    }
    // GQA i8:i4m: V-only means.
    for (heads, record, header, bms, offsets) in [(1, 208, 80, 13_632, [13_312, 13_392, 13_472, 13_552]),
        (8, 1_632, 528, 106_560, [104_448, 104_976, 105_504, 106_032])] {
        let page = BmsPageLayout::gqa_rows(GqaBmsKvLayout::I8I4m, heads, 128, 128, 64);
        assert_eq!((page.record, page.header, page.stride()), (record, header, bms), "{heads}");
        assert_eq!((0..4).map(|b| page.header_offset(b)).collect::<Vec<_>>(), offsets, "{heads}");
    }
    // MiMo-shaped K 192 / V 128: K plane 400 B, V plane 272 B.
    let mimo = BmsPageLayout::gqa_rows(GqaBmsKvLayout::I4m, 4, 192, 128, 64);
    assert_eq!((mimo.record, mimo.header, mimo.stride()), (704, 672, 47_744));
    // MLA: the latent-mean header is 256 code bytes + one FP16 scale, 258 B padded to 272 B.
    for (rope, record, k1, bms, offsets) in [
        (MlaIntRope::Bf16, 416, 26_624, 27_712, [26_624, 26_896, 27_168, 27_440]),
        (MlaIntRope::I8, 352, 22_528, 23_616, [22_528, 22_800, 23_072, 23_344]),
        (MlaIntRope::NoPe, 288, 18_432, 19_520, [18_432, 18_704, 18_976, 19_248]),
    ] {
        let page = BmsPageLayout::mla(rope, 64);
        assert_eq!((page.record, page.header, 64 * page.record, page.stride()), (record, 272, k1, bms), "{rope:?}");
        assert_eq!((0..4).map(|b| page.header_offset(b)).collect::<Vec<_>>(), offsets, "{rope:?}");
    }
    // Rows map to their block's header; token addressing is K1's.
    let page = BmsPageLayout::gqa_rows(GqaBmsKvLayout::I4m, 8, 128, 128, 64);
    assert_eq!((page.row_header_offset(0), page.row_header_offset(15), page.row_header_offset(16), page.row_header_offset(63)),
        (70_656, 70_656, 71_712, 73_824));
    // Larger pages scale headers with rows / 16.
    let big = BmsPageLayout::mla(MlaIntRope::Bf16, 128);
    assert_eq!((big.headers(), big.stride()), (8, 128 * 416 + 8 * 272));
}

#[test]
fn bms_plane_pages_carry_headers_on_mean_planes_only() {
    for heads in [1, 2, 4, 8] {
        for dim in [64, 128, 192, 256] {
            let plane = KvIntCode::I4.plane(heads, dim).record_bytes;
            let header = (heads * (dim / 2 + 2)).div_ceil(16) * 16;
            let [k, v] = BmsPageLayout::gqa_planes(GqaBmsKvLayout::I4m, heads, dim, 64);
            assert_eq!((k.record, k.header, v.record, v.header), (plane, header, plane, header));
            let [k, v] = BmsPageLayout::gqa_planes(GqaBmsKvLayout::I8I4m, heads, dim, 64);
            assert_eq!((k.record, k.header, k.stride()), (KvIntCode::I8.plane(heads, dim).record_bytes, 0, 64 * k.record));
            assert_eq!((v.record, v.header), (plane, header));
            for page in [k, v] { assert_eq!(page.stride() % KV_INT_RECORD_ALIGN, 0); }
        }
    }
    let [k, v] = BmsPageLayout::gqa_planes(GqaBmsKvLayout::I4m, 8, 128, 64);
    assert_eq!((k.stride(), v.stride()), (37_952, 37_952));
}

#[test]
fn bms_page_addresses_are_int64() {
    let page = BmsPageLayout::gqa_rows(GqaBmsKvLayout::I4m, 8, 128, 128, 64);
    // The first page past 2^32 bytes: its addresses do not wrap at 32 bits.
    let id = (1u64 << 32) / page.stride() as u64 + 1;
    let base = page.page_address(id).unwrap();
    assert!(base > i64::from(u32::MAX));
    assert_eq!(base, id as i64 * 74_880);
    assert_eq!(page.record_address(id, 63), Some(base + 63 * 1_104));
    assert_eq!(page.header_address(id, 3), Some(base + 70_656 + 3 * 1_056));
    assert_eq!(page.record_address(id, 64), None);
    assert_eq!(page.header_address(id, 4), None);
    // 2^40 pages of 73 KiB still fit i64; the largest ids fail closed instead of wrapping.
    assert_eq!(page.page_address(1 << 40), Some((1i64 << 40) * 74_880));
    assert_eq!(page.page_address(u64::MAX), None);
    assert_eq!(page.page_address(i64::MAX as u64 / 74_880 + 1), None);
    assert_eq!(page.pool_bytes(1 << 20), Some((1u64 << 20) * 74_880));
    assert_eq!(page.pool_bytes(u64::MAX), None);
}

#[test]
#[should_panic(expected = "whole 64-token seal blocks")]
fn bms_pages_are_whole_seal_blocks() { let _ = BmsPageLayout::new(48, 1_104, 1_104); }

#[test]
fn bms_gqa_names_and_channels() {
    assert_eq!(GqaBmsKvLayout::ALL.map(GqaBmsKvLayout::label), ["i8:i4m", "i4m", "i8:i4mr", "i4mr"]);
    assert_eq!(GqaBmsKvLayout::ALL.map(GqaBmsKvLayout::program_tag), ["i8_i4m", "i4m", "i8_i4mr", "i4mr"]);
    assert_eq!(GqaBmsKvLayout::ALL.map(GqaBmsKvLayout::program_suffix), ["_kv_i8_i4m", "_kv_i4m", "_kv_i8_i4mr", "_kv_i4mr"]);
    assert_eq!(GqaBmsKvLayout::ALL.map(|l| l.channels(8, 128, 128)), [1_024, 2_048, 1_024, 2_048]);
    assert_eq!(GqaBmsKvLayout::ALL.map(GqaBmsKvLayout::rotated), [false, false, true, true]);
    // The rotation changes no byte: the `r` variants have their plain twin's records, headers and pages.
    for (plain, rotated) in [(GqaBmsKvLayout::I4m, GqaBmsKvLayout::I4mr), (GqaBmsKvLayout::I8I4m, GqaBmsKvLayout::I8I4mr)] {
        assert_eq!((plain.token_rows(), plain.token_planes(), plain.header(8, 128, 128)),
            (rotated.token_rows(), rotated.token_planes(), rotated.header(8, 128, 128)));
        for (heads, dim) in [(1, 64), (8, 128), (4, 256)] {
            assert_eq!(BmsPageLayout::gqa_rows(plain, heads, dim, dim, 64), BmsPageLayout::gqa_rows(rotated, heads, dim, dim, 64));
            assert_eq!(BmsPageLayout::gqa_planes(plain, heads, dim, 64), BmsPageLayout::gqa_planes(rotated, heads, dim, 64));
        }
    }
    // MiMo-shaped K 192 / V 128.
    assert_eq!(GqaBmsKvLayout::I4m.channels(4, 192, 128), 1_280);
    assert_eq!(GqaBmsKvLayout::I4m.token_rows(), GqaRowIntKvLayout::I4);
    assert_eq!(GqaBmsKvLayout::I8I4m.token_rows(), GqaRowIntKvLayout::I8I4);
}

#[test]
fn bms_unrotated_sealer_base_clears_only_rotation_and_never_aliases_prefix_identity() {
    use crate::kv_cache::{KvRecords, PrefixIdentity};

    assert_eq!(GqaBmsKvLayout::I4mr.unrotated_sealer_base(), GqaBmsKvLayout::I4m);
    assert_eq!(GqaBmsKvLayout::I8I4mr.unrotated_sealer_base(), GqaBmsKvLayout::I8I4m);
    assert_eq!(GqaBmsKvLayout::I4m.unrotated_sealer_base(), GqaBmsKvLayout::I4m);
    assert_eq!(GqaBmsKvLayout::I8I4m.unrotated_sealer_base(), GqaBmsKvLayout::I8I4m);

    for layout in GqaBmsKvLayout::ALL {
        let base = layout.unrotated_sealer_base();
        assert!(!base.rotated());
        assert_eq!(base.key_means(), layout.key_means());
        assert_eq!(base.token_rows(), layout.token_rows());
        assert_eq!(base.token_planes(), layout.token_planes());
        for (heads, k_dim, v_dim) in [(2, 256, 256), (4, 128, 128), (4, 192, 128)] {
            assert_eq!(base.channels(heads, k_dim, v_dim), layout.channels(heads, k_dim, v_dim));
            assert_eq!(base.header(heads, k_dim, v_dim), layout.header(heads, k_dim, v_dim));
            assert_eq!(
                BmsPageLayout::gqa_rows(base, heads, k_dim, v_dim, KV_BMS_SEAL_ROWS),
                BmsPageLayout::gqa_rows(layout, heads, k_dim, v_dim, KV_BMS_SEAL_ROWS)
            );
        }
        for (heads, dim) in [(2, 128), (4, 256)] {
            assert_eq!(
                BmsPageLayout::gqa_planes(base, heads, dim, KV_BMS_SEAL_ROWS),
                BmsPageLayout::gqa_planes(layout, heads, dim, KV_BMS_SEAL_ROWS)
            );
        }
    }

    // PrefixIdentity MUST remain strictly distinct between I4m/I4mr and I8I4m/I8I4mr.
    for (plain, rotated) in [
        (GqaRowServingLayout::I4m, GqaRowServingLayout::I4mr),
        (GqaRowServingLayout::I8I4m, GqaRowServingLayout::I8I4mr),
    ] {
        let id_plain = PrefixIdentity::new("qwen4_v1", KvRecords::gqa_serving_rows(plain, 2, 256));
        let id_rot = PrefixIdentity::new("qwen4_v1", KvRecords::gqa_serving_rows(rotated, 2, 256));
        assert_ne!(id_plain, id_rot);
        assert_ne!(id_plain.to_string(), id_rot.to_string());
    }
}
