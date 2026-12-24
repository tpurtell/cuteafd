//! What the engine's KV records really hold, read back byte by byte. Two formats can give a layer nearly the same output (i4m and
//! i4m:i8 differ by less than 0.01 of it), so no comparison of outputs shows which of them was stored.
use super::small_tests::{e4m3, from_bf16, PAGE};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{bms_block_mean, BmsHeaderPlane, KvIntCode, MlaIntRope, MlaKvLayout as Kv, KV_BMS_BLOCK_ROWS, KV_INT_GROUP, MLA_FP8_SCALE_GROUP, MLA_LATENT_DIMS, MLA_ROPE_DIMS};

pub(super) const FORMATS: [Kv; 8] = [Kv::Bf16, Kv::Fp8, Kv::I8, Kv::I8RopeI8, Kv::I4, Kv::I4RopeI8, Kv::I4m, Kv::I4mRopeI8];
/// Values of a row: the latent and the rotary key.
pub(super) const KEY: usize = MLA_LATENT_DIMS + MLA_ROPE_DIMS;

/// IEEE binary16; a scale is never negative, infinite or NaN.
fn f16(bytes: &[u8]) -> f32 {
    let bits = u32::from(u16::from_le_bytes([bytes[0], bytes[1]]));
    if bits >> 10 == 0 { bits as f32 * 2f32.powi(-24) } else { f32::from_bits((bits << 13) + (112 << 23)) }
}

fn f32_at(bytes: &[u8], at: usize) -> f32 { f32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) }

/// The largest and the smallest value.
fn ends(values: impl Iterator<Item = f32>) -> (f32, f32) { values.fold((f32::MIN, f32::MAX), |(high, low), value| (high.max(value), low.min(value))) }

/// `found` differs from `wanted` by no more than `most`, and by the rounding to BF16 after decoding.
fn near(found: f32, wanted: f32, most: f32, what: impl Fn() -> String) -> Result<()> {
    ensure!((found - wanted).abs() <= most * 1.01 + wanted.abs() / 256.0, "{}: {found} instead of {wanted}, which may differ by {most}", what());
    Ok(())
}

/// Fails unless `page` is a page of `kv` records whose first rows hold `keys` ([`KEY`] values a row, as BF16 records keep them).
/// How far a value may be off follows from `keys` and the format alone, never from the scales that are stored.
pub(super) fn holds(kv: Kv, page: &[u8], keys: &[f32]) -> Result<()> {
    let rows = keys.len() / KEY;
    ensure!(rows > 0 && rows <= PAGE && keys.len() % KEY == 0 && page.len() == kv.page_bytes(MLA_ROPE_DIMS, PAGE), "{rows} rows in a page of {} bytes", page.len());
    let means = match kv.bms_page(MLA_ROPE_DIMS, PAGE) {
        None => vec![0.0; rows.div_ceil(KV_BMS_BLOCK_ROWS) * MLA_LATENT_DIMS],
        Some(size) => page[PAGE * size.record..].chunks_exact(size.header).take(rows.div_ceil(KV_BMS_BLOCK_ROWS)).enumerate().map(|(block, header)| {
            let mut found = vec![0.0; MLA_LATENT_DIMS];
            BmsHeaderPlane::mla().decode(header, &mut found);
            // A page gets its headers when it is full. Until then they are empty.
            let wanted = (0..MLA_LATENT_DIMS).map(|channel| if rows < PAGE { 0.0 } else {
                bms_block_mean(&std::array::from_fn(|row| keys[(block * KV_BMS_BLOCK_ROWS + row) * KEY + channel]))
            }).collect::<Vec<_>>();
            let step = wanted.iter().fold(0f32, |most, mean| most.max(mean.abs())) / 7.0;
            for (channel, (&found, &wanted)) in found.iter().zip(&wanted).enumerate() { near(found, wanted, step / 2.0, || format!("mean {channel} of block {block}"))?; }
            Ok(found)
        }).collect::<Result<Vec<_>>>()?.concat(),
    };
    let size = kv.record_bytes_for(MLA_LATENT_DIMS, MLA_ROPE_DIMS);
    for (row, (record, keys)) in page.chunks_exact(size).zip(keys.chunks_exact(KEY)).enumerate() {
        let (latent, rope) = keys.split_at(MLA_LATENT_DIMS);
        let exact = |at: usize| {
            let found = from_bf16(&record[at..at + MLA_ROPE_DIMS * 2]);
            let other = found.iter().zip(rope).position(|(a, b)| a.to_bits() != b.to_bits());
            other.map_or(Ok(()), |at| anyhow::bail!("rotary value {at} of row {row}: {} instead of {}, and BF16 keeps it as it is", found[at], rope[at]))
        };
        let Some(int) = kv.int() else {
            if kv == Kv::Bf16 {
                for (at, (found, &wanted)) in from_bf16(&record[..MLA_LATENT_DIMS * 2]).into_iter().zip(latent).enumerate() {
                    ensure!(found.to_bits() == wanted.to_bits(), "latent {at} of row {row}: {found} instead of {wanted}");
                }
                exact(MLA_LATENT_DIMS * 2)?;
                continue;
            }
            for (group, wanted) in latent.chunks_exact(MLA_FP8_SCALE_GROUP).enumerate() {
                let scale = f32_at(record, MLA_LATENT_DIMS + group * 4);
                let least = wanted.iter().fold(0f32, |most, value| most.max(value.abs())) / 448.0 / 1024.0;
                for (at, &wanted) in wanted.iter().enumerate() {
                    let at = group * MLA_FP8_SCALE_GROUP + at;
                    near(e4m3(record[at]) * scale, wanted, wanted.abs() / 16.0 + least, || format!("latent {at} of row {row}"))?;
                }
            }
            exact(MLA_LATENT_DIMS + MLA_LATENT_DIMS / MLA_FP8_SCALE_GROUP * 4)?;
            continue;
        };
        let fields = int.record();
        let code = |from: usize, at: usize| match int.content {
            KvIntCode::I8 => record[from + at],
            KvIntCode::I4 => record[from + at / 2] >> (4 * (at % 2)) & 15,
        };
        let steps = if int.content == KvIntCode::I8 { 255.0 } else { 15.0 };
        let means = &means[row / KV_BMS_BLOCK_ROWS * MLA_LATENT_DIMS..][..MLA_LATENT_DIMS];
        for (group, wanted) in latent.chunks_exact(KV_INT_GROUP).enumerate() {
            let first = group * KV_INT_GROUP;
            let (zero, scale) = (f32::from(code(fields.latent_zps.offset, group)), f16(&record[fields.latent_scales.offset + group * 2..]));
            let (high, low) = ends(wanted.iter().zip(&means[first..]).map(|(value, mean)| value - mean).chain([0.0]));
            for (at, &wanted) in wanted.iter().enumerate() {
                let found = (f32::from(code(fields.latent_payload.offset, first + at)) - zero) * scale + means[first + at];
                // Half a step for the value and half a step for the zero point.
                near(found, wanted, (high - low) / steps, || format!("latent {} of row {row}", first + at))?;
            }
        }
        match int.rope {
            MlaIntRope::Bf16 => exact(fields.rope_payload.offset)?,
            MlaIntRope::I8 => {
                let (scale, offset) = (f32_at(record, fields.rope_pair.offset), f32_at(record, fields.rope_pair.offset + 4));
                let (high, low) = ends(rope.iter().copied());
                for (at, &wanted) in rope.iter().enumerate() {
                    near(f32::from(record[fields.rope_payload.offset + at]) * scale + offset, wanted, (high - low) / 510.0, || format!("rotary value {at} of row {row}"))?;
                }
            }
            MlaIntRope::NoPe => anyhow::bail!("{kv} records without a rotary key"),
        }
    }
    Ok(())
}

/// Fails unless the records are `kv`'s and those of no other format. `read` gives, for a format, each page as an engine with that
/// format would find it, and the keys that it must hold.
pub(super) fn only<'a>(kv: Kv, read: impl Fn(Kv) -> Result<Vec<(String, Vec<u8>, &'a [f32])>>) -> Result<()> {
    let holds_all = |kv: Kv| -> Result<()> { read(kv)?.into_iter().try_for_each(|(what, page, keys)| holds(kv, &page, keys).context(what)) };
    holds_all(kv).with_context(|| format!("these are no {kv} records"))?;
    for other in FORMATS.into_iter().filter(|&other| other != kv) { ensure!(holds_all(other).is_err(), "{kv} records also pass as {other}"); }
    Ok(())
}

/// The next binary16 at or above `value`.
fn f16_above(value: f32) -> [u8; 2] { (0..0x7c00u16).map(u16::to_le_bytes).find(|bits| f16(bits) >= value).unwrap() }

/// A page of `kv` records, as SparkInfer's writers define them.
fn encoded(kv: Kv, keys: &[f32]) -> Vec<u8> {
    let mut page = vec![0; kv.page_bytes(MLA_ROPE_DIMS, PAGE)];
    let mut means = vec![0.0; PAGE / KV_BMS_BLOCK_ROWS * MLA_LATENT_DIMS];
    if let (Some(size), true) = (kv.bms_page(MLA_ROPE_DIMS, PAGE), keys.len() == PAGE * KEY) {
        for (block, header) in page[PAGE * size.record..].chunks_exact_mut(size.header).enumerate() {
            let exact = (0..MLA_LATENT_DIMS).map(|channel| bms_block_mean(&std::array::from_fn(|row| keys[(block * KV_BMS_BLOCK_ROWS + row) * KEY + channel]))).collect::<Vec<_>>();
            BmsHeaderPlane::mla().encode(&exact, header);
            BmsHeaderPlane::mla().decode(header, &mut means[block * MLA_LATENT_DIMS..][..MLA_LATENT_DIMS]);
        }
    }
    let bf16 = |values: &[f32]| values.iter().flat_map(|value| ((value.to_bits() >> 16) as u16).to_le_bytes()).collect::<Vec<_>>();
    for (row, (record, keys)) in page.chunks_exact_mut(kv.record_bytes_for(MLA_LATENT_DIMS, MLA_ROPE_DIMS)).zip(keys.chunks_exact(KEY)).enumerate() {
        let (latent, rope) = keys.split_at(MLA_LATENT_DIMS);
        let Some(int) = kv.int() else {
            if kv == Kv::Bf16 { record.copy_from_slice(&bf16(keys)); continue; }
            for (group, values) in latent.chunks_exact(MLA_FP8_SCALE_GROUP).enumerate() {
                let scale = values.iter().fold(0f32, |most, value| most.max(value.abs())) / 448.0;
                record[MLA_LATENT_DIMS + group * 4..][..4].copy_from_slice(&scale.to_le_bytes());
                for (at, value) in values.iter().enumerate() {
                    let off = |byte: &u8| (e4m3(*byte) - value / scale).abs();
                    record[group * MLA_FP8_SCALE_GROUP + at] = (0..=255u8).filter(|byte| byte & 127 != 127).min_by(|a, b| off(a).total_cmp(&off(b))).unwrap();
                }
            }
            record[MLA_LATENT_DIMS + 16..].copy_from_slice(&bf16(rope));
            continue;
        };
        let (fields, bits) = (int.record(), if int.content == KvIntCode::I8 { 8 } else { 4 });
        let mut put = |from: usize, at: usize, code: f32| record[from + at * bits / 8] |= (code as u8) << (at * bits % 8);
        let steps = ((1 << bits) - 1) as f32;
        let mut scales = Vec::new();
        for (group, values) in latent.chunks_exact(KV_INT_GROUP).enumerate() {
            let first = group * KV_INT_GROUP;
            let rest = values.iter().zip(&means[row / KV_BMS_BLOCK_ROWS * MLA_LATENT_DIMS + first..]).map(|(value, mean)| value - mean).collect::<Vec<_>>();
            let (high, low) = ends(rest.iter().copied().chain([0.0]));
            let stored = f16_above((high - low) / steps);
            let (scale, zero) = (f16(&stored), (-low / f16(&stored)).round_ties_even());
            put(fields.latent_zps.offset, group, zero);
            for (at, value) in rest.iter().enumerate() { put(fields.latent_payload.offset, first + at, ((value / scale).round_ties_even() + zero).clamp(0.0, steps)); }
            scales.extend(stored);
        }
        record[fields.latent_scales.offset..fields.latent_scales.end()].copy_from_slice(&scales);
        if int.rope == MlaIntRope::Bf16 { record[fields.rope_payload.offset..fields.rope_payload.end()].copy_from_slice(&bf16(rope)); continue; }
        let (high, low) = ends(rope.iter().copied());
        let scale = (high - low) / 255.0;
        for (at, value) in rope.iter().enumerate() { record[fields.rope_payload.offset + at] = ((value - low) / scale).round_ties_even() as u8; }
        record[fields.rope_pair.offset..fields.rope_pair.end()].copy_from_slice(&[scale.to_le_bytes(), low.to_le_bytes()].concat());
    }
    page
}

/// Keys of a full page and of an open one, without any order.
fn keys() -> [Vec<f32>; 2] {
    let word = |i: usize| cuteafd_loader_io::formats::fitq2::fixture::payload_word(3, i as u32);
    let value = |i: usize| f32::from_bits((((word(i) % 4001) as f32 - 1900.0) / 1000.0).to_bits() & 0xffff_0000);
    [(0..PAGE * KEY).map(value).collect(), (0..60 * KEY).map(|i| value(PAGE * KEY + i)).collect()]
}

#[test]
fn records_pass_only_as_their_own_format() -> Result<()> {
    let keys = keys();
    for stored in FORMATS {
        // One page behind the other, and enough of nothing behind them for a format with larger pages.
        let mut bank = keys.iter().flat_map(|keys| encoded(stored, keys)).collect::<Vec<_>>();
        bank.resize(2 * Kv::Bf16.page_bytes(MLA_ROPE_DIMS, PAGE), 0);
        let read = |kv: Kv| Ok(keys.iter().zip(bank.chunks_exact(kv.page_bytes(MLA_ROPE_DIMS, PAGE))).enumerate()
            .map(|(n, (keys, page))| (format!("page {n}"), page.to_vec(), keys.as_slice())).collect());
        only(stored, read)?;
        // An engine that was asked for another format and stores this one.
        for asked in FORMATS.into_iter().filter(|&asked| asked != stored) {
            let error = format!("{:#}", only(asked, read).err().with_context(|| format!("{stored} records instead of {asked} are not noticed"))?);
            ensure!(error.contains(&format!("these are no {asked} records")), "{error}");
        }
    }
    Ok(())
}

/// Each part of a record is looked at: one changed byte in it is noticed.
#[test]
fn a_changed_byte_in_any_part_of_a_record_is_noticed() -> Result<()> {
    let [full, _] = keys();
    for kv in FORMATS {
        let page = encoded(kv, &full);
        holds(kv, &page, &full)?;
        let record = kv.record_bytes_for(MLA_LATENT_DIMS, MLA_ROPE_DIMS);
        let mut parts = match kv.int() {
            // The high bytes of a latent and of a rotary value; with FP8 also that of a scale.
            None if kv == Kv::Bf16 => vec![("latent", 1), ("rotary key", 1025)],
            None => vec![("latent", 0), ("scale", 515), ("rotary key", 529)],
            Some(int) => {
                let fields = int.record();
                let mut parts = vec![("latent", 0), ("scale", fields.latent_scales.offset + 1), ("zero point", fields.latent_zps.offset),
                    ("rotary key", fields.rope_payload.offset + 1)];
                if int.rope == MlaIntRope::I8 { parts.extend([("rotary scale", fields.rope_pair.offset + 3), ("rotary offset", fields.rope_pair.offset + 7)]); }
                parts
            }
        };
        // Of the page's last row, and of the last block's mean.
        for (_, at) in &mut parts { *at += (PAGE - 1) * record; }
        if let Some(size) = kv.bms_page(MLA_ROPE_DIMS, PAGE) { parts.extend([("mean", size.stride() - size.header), ("scale of the means", size.stride() - size.header + 257)]); }
        for (what, at) in parts {
            let mut other = page.clone();
            other[at] ^= 0x44;
            ensure!(holds(kv, &other, &full).is_err(), "{kv}: another {what} is not noticed");
        }
    }
    Ok(())
}
