//! Validate the physical inventory once, in shard and byte-offset order.
use super::*;
use crate::catalog::MAX_JSON_BYTES;
use cuteafd_core::DType;
use std::{collections::HashMap, fs::File, io::Read};

#[derive(Deserialize)]
pub(super) struct Shard {
    file: String,
    bytes: u64,
    data_offset: u64,
}

#[derive(Debug, Deserialize)]
pub(super) struct Header {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Shard headers are read by this many threads: they are independent, and there are 70 or more in a large package.
const THREADS: usize = 8;

/// The entries of every shard's header, or why it is refused, in the order of `shards`. None, with nothing read, if their
/// declared sizes together are over the limit for one: then they must not be held at the same time.
pub(super) fn all_headers(dir: &Path, shards: &[Shard]) -> Option<Vec<Result<Vec<(String, Header)>>>> {
    let refs: Vec<&Shard> = shards.iter().collect();
    all_headers_refs(dir, &refs)
}

fn all_headers_refs(dir: &Path, shards: &[&Shard]) -> Option<Vec<Result<Vec<(String, Header)>>>> {
    let total = shards.iter().try_fold(0u64, |sum, shard| sum.checked_add(shard.data_offset))?;
    (total <= MAX_JSON_BYTES).then(|| std::thread::scope(|scope| {
        let threads: Vec<_> = shards.chunks(shards.len().div_ceil(THREADS).max(1))
            .map(|chunk| scope.spawn(move || chunk.iter().map(|shard| headers(dir, shard)).collect::<Vec<_>>())).collect();
        threads.into_iter().flat_map(|thread| thread.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic))).collect()
    }))
}

pub(super) fn headers(dir: &Path, shard: &Shard) -> Result<Vec<(String, Header)>> {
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
    let raw = unique_json(&buf[..json_len])?;
    let meta = &raw["__metadata__"];
    ensure!(
        meta["format"] == "fitq"
            && meta["version"].is_string()
            && meta["tile_order"] == "input_major"
            && meta["manifest"] == MANIFEST,
        "invalid shard metadata"
    );
    let Value::Object(raw) = raw else { bail!("invalid header") };
    let mut entries = raw.into_iter().filter(|(name, _)| name != "__metadata__")
        .map(|(name, entry)| Ok((name, Header::deserialize(&entry)?))).collect::<Result<Vec<_>>>()?;
    entries.sort_unstable_by(|(a, x), (b, y)| (x.data_offsets[0], a).cmp(&(y.data_offsets[0], b)));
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
    /// Index of its record.
    owner: usize,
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
    let mut parts = HashMap::with_capacity(weights.len());
    let mut records = Vec::with_capacity(tensors.len());
    for (name, r) in tensors {
        ensure!(!name.is_empty(), "empty tensor name");
        let d = Descriptor::deserialize(r).with_context(|| name.clone())?;
        let shard = &shards.get(d.shard).context("invalid shard index")?.file;
        let (kind, specs) = specs(name, r, &d.shape, &package).with_context(|| name.clone())?;
        ensure!(specs.len() == d.parts.len(), "invalid parts for {name}");
        for (field, dtype, shape) in specs {
            let key = *d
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
                        key,
                        Part {
                            owner: records.len(),
                            field,
                            dtype,
                            shape
                        }
                    )
                    .is_none(),
                "aliased part {key}"
            );
        }
        records.push((
            name.clone(),
            Record {
                kind,
                shape: d.shape,
                layer: d.layer,
                role: d.role,
                shard: shard.clone(),
                parts: BTreeMap::new(),
            },
        ));
    }
    ensure!(parts.len() == weights.len(), "orphan weight_map entry");
    let named = |i: usize| shards[i].file == if shards.len() == 1 {
        "model.safetensors".into()
    } else {
        format!("model-{:05}-of-{:05}.safetensors", i + 1, shards.len())
    };
    let (needed_records, needed_shards) = if let Some(select) = select {
        let mut needed: BTreeSet<String> = records
            .iter()
            .filter(|(name, _)| select(name))
            .map(|(name, _)| name.clone())
            .collect();
        let sign_links: Vec<String> = records
            .iter()
            .filter(|(name, _)| needed.contains(name))
            .filter_map(|(_, rec)| match &rec.kind {
                Kind::Linear { sign_in, .. }
                | Kind::InputRotated { sign_in, .. }
                | Kind::Decoded { sign_in, .. }
                | Kind::NativeVisionFq6 { sign_in, .. }
                | Kind::Plain8Rot64 { sign_in }
                    if !sign_in.is_empty() =>
                {
                    Some(sign_in.clone())
                }
                _ => None,
            })
            .collect();
        needed.extend(sign_links);
        let shard_set: BTreeSet<String> = records
            .iter()
            .filter(|(name, _)| needed.contains(name))
            .map(|(_, rec)| rec.shard.clone())
            .collect();
        (Some(needed), Some(shard_set))
    } else {
        (None, None)
    };
    // Nothing is opened from the first wrong name on, and unselected shards are never opened.
    let valid_prefix = (0..shards.len()).take_while(|&i| named(i)).count();
    let to_read: Vec<&Shard> = shards[..valid_prefix]
        .iter()
        .filter(|s| needed_shards.as_ref().is_none_or(|set| set.contains(&s.file)))
        .collect();
    let mut read_ahead = all_headers_refs(dir, &to_read).map(Vec::into_iter);
    for (i, s) in shards.iter().enumerate() {
        ensure!(named(i), "invalid FITQ shard filename {}", s.file);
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
        let entries = match &mut read_ahead {
            Some(all) => all.next().context("missing shard header")?,
            None => headers(dir, s),
        };
        for (key, h) in entries.with_context(|| s.file.clone())? {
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
                    // FITQ aligns shard files to 16 KiB: when the pre-pad file offset is already
                    // 16 KiB-aligned, the writer emits a full 16384-byte `__fitq_shard_pad` tensor.
                    ensure!(end == data_size && len <= 16384, "invalid final padding");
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
                .remove(key.as_str())
                .with_context(|| format!("unindexed tensor {key}"))?;
            let record = &mut records[p.owner].1;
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
        if let Some((key, p)) = parts
            .iter()
            .filter(|(_, p)| needed.contains(&records[p.owner].0))
            .min_by_key(|(key, _)| *key)
        {
            bail!(
                "missing FITQ part {key:?} for selected record {:?}",
                records[p.owner].0
            );
        }
        records.retain(|(name, _)| needed.contains(name));
    } else {
        ensure!(
            parts.is_empty(),
            "missing FITQ part {:?}",
            parts.keys().min()
        );
    }
    let shard_files = shards.into_iter().map(|s| s.file).collect();
    Ok((records.into_iter().collect(), shard_files))
}
