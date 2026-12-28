//! Validate the physical inventory once, in shard and byte-offset order.
use super::*;
use crate::catalog::MAX_JSON_BYTES;
use cuteafd_core::DType;
use std::{fs::File, io::Read};

#[derive(Deserialize)]
struct Shard {
    file: String,
    bytes: u64,
    data_offset: u64,
}

#[derive(Deserialize)]
struct Header {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

fn headers(dir: &Path, shard: &Shard) -> Result<Vec<(String, Header)>> {
    let mut file = File::open(dir.join(&shard.file))?;
    ensure!(
        file.metadata()?.len() == shard.bytes && shard.bytes % 16384 == 0,
        "invalid shard size"
    );
    let mut len = [0; 8];
    file.read_exact(&mut len)?;
    let len = u64::from_le_bytes(len);
    ensure!(
        len <= MAX_JSON_BYTES
            && len + 8 == shard.data_offset
            && shard.data_offset % 256 == 0
            && shard.data_offset < shard.bytes,
        "invalid shard data_offset"
    );
    let mut buf = vec![0; len as usize];
    file.read_exact(&mut buf)?;
    let json_len = buf
        .iter()
        .rposition(|b| *b != b' ')
        .context("empty FITQ header")?
        + 1;
    ensure!(
        buf.first() == Some(&b'{') && buf[json_len - 1] == b'}' && buf.len() - json_len < 256,
        "invalid FITQ header padding"
    );
    let mut raw = unique_json(&buf[..json_len])?;
    let meta = &raw["__metadata__"];
    ensure!(
        meta["format"] == "fitq"
            && meta["version"].is_string()
            && meta["tile_order"] == "input_major"
            && meta["manifest"] == MANIFEST,
        "invalid shard metadata"
    );
    raw.as_object_mut()
        .context("invalid header")?
        .remove("__metadata__");
    let map: BTreeMap<String, Header> = serde_json::from_value(raw)?;
    let mut entries: Vec<_> = map.into_iter().collect();
    entries.sort_unstable_by_key(|(_, h)| h.data_offsets[0]);
    Ok(entries)
}

fn item_size(dtype: &str) -> Result<u64> {
    Ok(match dtype {
        "BOOL" | "U8" | "I8" | "F8_E4M3" | "F8_E5M2" => 1,
        "U16" | "I16" | "F16" | "BF16" => 2,
        "U32" | "I32" | "F32" => 4,
        "U64" | "I64" | "F64" => 8,
        _ => bail!("invalid FITQ dtype {dtype}"),
    })
}

struct Part<'a> {
    owner: &'a str,
    field: &'static str,
    dtype: &'a str,
    shape: Vec<usize>,
}

pub(super) fn read(
    dir: &Path,
    root: &Value,
    index: &Value,
    forms: Forms,
) -> Result<(BTreeMap<String, Record>, Vec<String>)> {
    read_filtered(dir, root, index, forms, None)
}

/// Validate the full manifest and index JSON, then open and validate only the physical shards
/// needed for records matching `select` (plus their referenced `sign_in` records). Returns only
/// those selected records and their `sign_in` records so callers can never observe unopened parts.
pub(super) fn read_role(
    dir: &Path,
    root: &Value,
    index: &Value,
    forms: Forms,
    select: impl Fn(&str) -> bool,
) -> Result<(BTreeMap<String, Record>, Vec<String>)> {
    read_filtered(dir, root, index, forms, Some(&select))
}

fn read_filtered(
    dir: &Path,
    root: &Value,
    index: &Value,
    forms: Forms,
    select: Option<&dyn Fn(&str) -> bool>,
) -> Result<(BTreeMap<String, Record>, Vec<String>)> {
    let shards: Vec<Shard> = serde_json::from_value(root["meta"]["shards"].clone())?;
    ensure!(!shards.is_empty(), "missing FITQ shards");
    let weights = index["weight_map"]
        .as_object()
        .context("missing weight_map")?;
    let tensors = root["tensors"].as_object().context("missing tensors")?;
    let package = Package::new(root, forms);
    let mut parts = BTreeMap::new();
    let mut records = BTreeMap::new();
    for (name, r) in tensors {
        ensure!(!name.is_empty(), "empty tensor name");
        let d: Descriptor = serde_json::from_value(r.clone()).with_context(|| name.clone())?;
        let shard = &shards.get(d.shard).context("invalid shard index")?.file;
        let (kind, specs) = specs(name, r, &d.shape, &package).with_context(|| name.clone())?;
        ensure!(specs.len() == d.parts.len(), "invalid parts for {name}");
        for (field, dtype, shape) in specs {
            let key = d
                .parts
                .get(field)
                .with_context(|| format!("missing {name}.{field}"))?;
            ensure!(
                !key.is_empty() && !key.starts_with("__fitq_") && key != "__metadata__",
                "invalid part name {key}"
            );
            ensure!(
                weights.get(key).and_then(Value::as_str) == Some(shard),
                "weight_map mismatch for {key}"
            );
            ensure!(
                parts
                    .insert(
                        key.clone(),
                        Part {
                            owner: name,
                            field,
                            dtype,
                            shape
                        }
                    )
                    .is_none(),
                "aliased part {key}"
            );
        }
        records.insert(
            name.clone(),
            Record {
                kind,
                shape: d.shape,
                layer: d.layer,
                role: d.role,
                shard: shard.clone(),
                parts: BTreeMap::new(),
            },
        );
    }
    ensure!(parts.len() == weights.len(), "orphan weight_map entry");
    let (needed_records, needed_shards) = if let Some(select) = select {
        let mut needed: BTreeSet<String> = records
            .keys()
            .filter(|name| select(name))
            .cloned()
            .collect();
        let sign_links: Vec<String> = needed
            .iter()
            .filter_map(|name| match &records[name].kind {
                Kind::Linear { sign_in, .. }
                | Kind::InputRotated { sign_in, .. }
                | Kind::Decoded { sign_in, .. }
                | Kind::NativeVisionFq6 { sign_in, .. }
                    if !sign_in.is_empty() =>
                {
                    Some(sign_in.clone())
                }
                _ => None,
            })
            .collect();
        needed.extend(sign_links);
        let shard_set: BTreeSet<String> = needed
            .iter()
            .filter_map(|name| records.get(name).map(|r| r.shard.clone()))
            .collect();
        (Some(needed), Some(shard_set))
    } else {
        (None, None)
    };
    for (i, s) in shards.iter().enumerate() {
        let expected = if shards.len() == 1 {
            "model.safetensors".into()
        } else {
            format!("model-{:05}-of-{:05}.safetensors", i + 1, shards.len())
        };
        ensure!(s.file == expected, "invalid FITQ shard filename {}", s.file);
        if needed_shards
            .as_ref()
            .is_some_and(|set| !set.contains(&s.file))
        {
            continue;
        }
        let mut cursor = 0;
        let mut used = false;
        let data_size = s
            .bytes
            .checked_sub(s.data_offset)
            .context("invalid shard data_offset")?;
        for (key, h) in headers(dir, s).with_context(|| s.file.clone())? {
            let [start, end] = h.data_offsets;
            ensure!(
                start == cursor && end > start && end <= data_size,
                "gap, overlap or invalid extent for {key}"
            );
            cursor = end;
            let len = end - start;
            if key.starts_with("__fitq_") {
                ensure!(
                    h.dtype == "U8" && h.shape == [len as usize],
                    "invalid padding tensor {key}"
                );
                if key == "__fitq_shard_pad" {
                    ensure!(end == data_size && len < 16384, "invalid final padding");
                } else {
                    ensure!(
                        key.strip_prefix("__fitq_pad_")
                            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
                            && len < 256 && end % 256 == 0,
                        "invalid padding tensor {key}"
                    );
                }
                continue;
            }
            let p = parts
                .remove(&key)
                .with_context(|| format!("unindexed tensor {key}"))?;
            let record = records.get_mut(p.owner).context("missing part owner")?;
            ensure!(record.shard == s.file, "wrong shard for {key}");
            ensure!(
                h.dtype == p.dtype && h.shape == p.shape,
                "dtype or shape mismatch for {key}"
            );
            let size = h.shape.iter().try_fold(item_size(&h.dtype)?, |acc, &dim| {
                acc.checked_mul(dim as u64)
            });
            ensure!(size == Some(len), "byte length mismatch for {key}");
            if len >= 256 || matches!(p.field, "streams" | "u8" | "s_row") {
                ensure!(start % 256 == 0, "misaligned part {key}");
            }
            record.parts.insert(
                p.field.to_owned(),
                SafetensorsTensorMetadata {
                    name: key,
                    dtype: DType::from_safetensors(&h.dtype),
                    shape: h.shape,
                    byte_offset: s.data_offset + start,
                    byte_length: len,
                },
            );
            used = true;
        }
        ensure!(
            used && cursor == data_size,
            "empty shard or unclaimed bytes in {}",
            s.file
        );
    }
    if let Some(needed) = needed_records {
        if let Some((key, p)) = parts.iter().find(|(_, p)| needed.contains(p.owner)) {
            bail!("missing FITQ part {key:?} for selected record {:?}", p.owner);
        }
        records.retain(|name, _| needed.contains(name));
    } else {
        ensure!(
            parts.is_empty(),
            "missing FITQ part {:?}",
            parts.keys().next()
        );
    }
    let shard_files = shards.into_iter().map(|s| s.file).collect();
    Ok((records, shard_files))
}
