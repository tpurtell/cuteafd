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

#[derive(Debug)]
pub(super) struct Header {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

impl<'de> Deserialize<'de> for Header {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
        use serde::de::{Error, MapAccess, Visitor};
        struct HeaderVisitor;
        impl<'de> Visitor<'de> for HeaderVisitor {
            type Value = Header;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("safetensors header entry with unique keys")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<Header, A::Error> {
                let (mut dtype, mut shape, mut data_offsets) = (None, None, None);
                let mut seen_extra = std::collections::HashSet::<String>::new();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "dtype" => {
                            if dtype.is_some() { return Err(A::Error::custom("duplicate key dtype")); }
                            dtype = Some(map.next_value()?);
                        }
                        "shape" => {
                            if shape.is_some() { return Err(A::Error::custom("duplicate key shape")); }
                            shape = Some(map.next_value()?);
                        }
                        "data_offsets" => {
                            if data_offsets.is_some() { return Err(A::Error::custom("duplicate key data_offsets")); }
                            data_offsets = Some(map.next_value()?);
                        }
                        _ => {
                            if !seen_extra.insert(key.clone()) {
                                return Err(A::Error::custom(format!("duplicate key {key}")));
                            }
                            let _ = map.next_value::<integrity::Unique>()?;
                        }
                    }
                }
                Ok(Header {
                    dtype: dtype.ok_or_else(|| A::Error::missing_field("dtype"))?,
                    shape: shape.ok_or_else(|| A::Error::missing_field("shape"))?,
                    data_offsets: data_offsets.ok_or_else(|| A::Error::missing_field("data_offsets"))?,
                })
            }
        }
        de.deserialize_map(HeaderVisitor)
    }
}

struct ParsedShardHeader {
    metadata: Option<Value>,
    entries: Vec<(String, Header)>,
}

impl<'de> Deserialize<'de> for ParsedShardHeader {
    fn deserialize<D: serde::Deserializer<'de>>(de: D) -> std::result::Result<Self, D::Error> {
        use serde::de::{Error, MapAccess, Visitor};
        struct ShardHeaderVisitor;
        impl<'de> Visitor<'de> for ShardHeaderVisitor {
            type Value = ParsedShardHeader;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("FITQ safetensors shard header with unique keys")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> std::result::Result<ParsedShardHeader, A::Error> {
                let mut metadata = None;
                let mut entries = Vec::new();
                let mut seen = std::collections::HashSet::<String>::new();
                while let Some(key) = map.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(A::Error::custom(format!("duplicate key {key}")));
                    }
                    if key == "__metadata__" {
                        metadata = Some(map.next_value::<integrity::Unique>()?.0);
                    } else {
                        entries.push((key, map.next_value::<Header>()?));
                    }
                }
                Ok(ParsedShardHeader { metadata, entries })
            }
        }
        de.deserialize_map(ShardHeaderVisitor)
    }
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
    let parsed: ParsedShardHeader = serde_json::from_slice(&buf[..json_len])?;
    let meta = parsed.metadata.as_ref().unwrap_or(&Value::Null);
    ensure!(
        meta["format"] == "fitq"
            && meta["version"].is_string()
            && meta["tile_order"] == "input_major"
            && meta["manifest"] == MANIFEST,
        "invalid shard metadata"
    );
    let mut entries = parsed.entries;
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
    parsed: &manifest::ParsedManifest,
    weights: &HashMap<String, Option<String>>,
    forms: Forms,
    names_layers: &str,
    names_experts: &str,
    ragged: Option<&RaggedExpertIntermediate>,
) -> Result<(BTreeMap<String, Record>, Vec<String>)> {
    read_filtered(dir, parsed, weights, forms, names_layers, names_experts, ragged, None)
}

/// Validate the full manifest and index JSON, then open and validate only the physical shards
/// needed for records matching `select` (plus the `sign_in` and block scale records they name). Returns only
/// those records so callers can never observe unopened parts.
#[allow(clippy::too_many_arguments)]
pub(super) fn read_role(
    dir: &Path,
    parsed: &manifest::ParsedManifest,
    weights: &HashMap<String, Option<String>>,
    forms: Forms,
    names_layers: &str,
    names_experts: &str,
    ragged: Option<&RaggedExpertIntermediate>,
    select: impl Fn(&str) -> bool,
) -> Result<(BTreeMap<String, Record>, Vec<String>)> {
    read_filtered(
        dir,
        parsed,
        weights,
        forms,
        names_layers,
        names_experts,
        ragged,
        Some(&select),
    )
}

/// Validate `FORMAT-3b.md` §1 ragged-expert record invariants over the full manifest tensor map:
/// - Every listed layer key in `meta.ragged_expert_intermediate.layers` exists and has exact
///   contiguous experts `0..blocks.len()`.
/// - Every expert `e` in a listed layer matches `128 * n_e` on its `down` columns, its `down`
///   `sign_in` record (`kind == "signs"`, `n == 128 * n_e`, `block == 128`, NOT shared across
///   experts in the layer), and its `gate_up` / `gate`+`up` / `up` / `w1` rows (consistent
///   gated `2 * 128 * n_e` vs ungated `128 * n_e` across the entire layer).
/// - Every unlisted routed layer has uniform intermediate width across all its experts (family
///   catalogs additionally enforce equality with `config.json`/`params.json` full width).
fn validate_ragged_records(
    tensors: &manifest::RawTensors,
    records: &[(String, Record)],
    names_layers: &str,
    names_experts: &str,
    ragged: Option<&RaggedExpertIntermediate>,
) -> Result<()> {
    #[derive(Default)]
    struct RawExpert<'a> {
        gate_up: Option<(&'a str, &'a Record)>,
        gate: Option<(&'a str, &'a Record)>,
        gate_is_w1: bool,
        up: Option<(&'a str, &'a Record)>,
        down: Option<(&'a str, &'a Record)>,
    }

    let mut by_layer: BTreeMap<String, (&str, BTreeMap<usize, RawExpert<'_>>)> = BTreeMap::new();
    for (name, rec) in records {
        if !matches!(rec.kind, Kind::Linear { .. }) {
            continue;
        }
        let Some((key, layer_prefix, expert, proj)) =
            parse_routed_record_key(name, names_layers, names_experts)
        else {
            continue;
        };
        let entry = by_layer
            .entry(key.clone())
            .or_insert_with(|| (layer_prefix, BTreeMap::new()));
        ensure!(
            entry.0 == layer_prefix,
            "layer {key:?} mixes routed record prefixes {:?} and {layer_prefix:?}",
            entry.0
        );
        let raw = entry.1.entry(expert).or_default();
        match proj {
            "gate_up" | "gate_up_proj" => {
                ensure!(
                    raw.gate_up.replace((name.as_str(), rec)).is_none(),
                    "{name}: duplicate gate_up record"
                );
            }
            "gate" | "gate_proj" => {
                ensure!(
                    raw.gate.replace((name.as_str(), rec)).is_none(),
                    "{name}: duplicate gate record"
                );
                raw.gate_is_w1 = false;
            }
            "w1" => {
                ensure!(
                    raw.gate.replace((name.as_str(), rec)).is_none(),
                    "{name}: duplicate w1 record"
                );
                raw.gate_is_w1 = true;
            }
            "up" | "up_proj" | "w3" => {
                ensure!(
                    raw.up.replace((name.as_str(), rec)).is_none(),
                    "{name}: duplicate up record"
                );
            }
            "down" | "down_proj" | "w2" => {
                ensure!(
                    raw.down.replace((name.as_str(), rec)).is_none(),
                    "{name}: duplicate down record"
                );
            }
            _ => unreachable!(),
        }
    }

    if let Some(ragged) = ragged {
        for key in ragged.layers.keys() {
            ensure!(
                by_layer.contains_key(key),
                "meta.{RAGGED_FEATURE}.layers.{key} has no routed expert records in manifest"
            );
        }
    }

    for (key, (layer_prefix, experts)) in by_layer {
        let listed = ragged.and_then(|r| r.layers.get(&key));
        if let Some(summary) = listed {
            ensure!(
                experts.len() == summary.blocks.len()
                    && experts.keys().copied().eq(0..summary.blocks.len()),
                "meta.{RAGGED_FEATURE}.layers.{key}: expected contiguous experts 0..{}, found {}",
                summary.blocks.len(),
                experts.len()
            );
            let mut layer_hidden: Option<usize> = None;
            let mut layer_halves: Option<usize> = None;
            let mut down_signs_seen: BTreeSet<&str> = BTreeSet::new();
            for (e, raw) in experts {
                let n_e = summary.blocks[e];
                let expected_i = n_e
                    .checked_mul(128)
                    .context("ragged expert intermediate overflow")?;
                let (down_name, down_rec) = raw.down.with_context(|| {
                    format!("{layer_prefix} expert {e}: missing down record for ragged layer {key:?}")
                })?;
                let [down_n, down_k] = down_rec.shape.as_slice() else {
                    bail!("{down_name}: expected 2D down shape, found {:?}", down_rec.shape);
                };
                ensure!(
                    *down_k == expected_i,
                    "{down_name}: ragged down K={down_k} differs from summary 128*n_e={expected_i} (n_e={n_e})"
                );
                if let Some(h) = layer_hidden {
                    ensure!(
                        h == *down_n,
                        "{down_name}: inconsistent hidden dim {down_n} (expected {h})"
                    );
                } else {
                    layer_hidden = Some(*down_n);
                }
                let Kind::Linear { sign_in, .. } = &down_rec.kind else {
                    unreachable!();
                };
                let sign_val = tensors.get(sign_in).with_context(|| {
                    format!("{down_name}: missing down sign_in {sign_in:?}")
                })?;
                ensure!(
                    sign_val.is_signs_with(128, expected_i as u64),
                    "{down_name}: sign_in {sign_in:?} must be signs with block=128 and n={expected_i}"
                );
                ensure!(
                    down_signs_seen.insert(sign_in.as_str()),
                    "{down_name}: ragged layer {key:?} shares down sign_in {sign_in:?} across experts (must be one record per expert)"
                );
                let hidden = *down_n;
                let halves = match (raw.gate_up, raw.gate, raw.up) {
                    (Some((fc1_name, fc1_rec)), None, None) => {
                        let [fc1_n, fc1_k] = fc1_rec.shape.as_slice() else {
                            bail!("{fc1_name}: expected 2D gate_up shape");
                        };
                        ensure!(
                            *fc1_k == hidden,
                            "{fc1_name}: gate_up K={fc1_k} differs from down hidden {hidden}"
                        );
                        if *fc1_n == expected_i {
                            1usize
                        } else if *fc1_n == expected_i * 2 {
                            2usize
                        } else {
                            bail!(
                                "{fc1_name}: ragged gate_up N={fc1_n} matches neither ungated {expected_i} nor gated {}",
                                expected_i * 2
                            );
                        }
                    }
                    (None, Some((g_name, g_rec)), Some((u_name, u_rec))) => {
                        ensure!(
                            g_rec.shape == [expected_i, hidden],
                            "{g_name}: ragged gate shape {:?} differs from [{expected_i}, {hidden}]",
                            g_rec.shape
                        );
                        ensure!(
                            u_rec.shape == [expected_i, hidden],
                            "{u_name}: ragged up shape {:?} differs from [{expected_i}, {hidden}]",
                            u_rec.shape
                        );
                        2usize
                    }
                    (None, None, Some((u_name, u_rec))) => {
                        ensure!(
                            u_rec.shape == [expected_i, hidden],
                            "{u_name}: ragged up shape {:?} differs from [{expected_i}, {hidden}]",
                            u_rec.shape
                        );
                        1usize
                    }
                    (None, Some((w1_name, w1_rec)), None) if raw.gate_is_w1 => {
                        ensure!(
                            w1_rec.shape == [expected_i, hidden],
                            "{w1_name}: ragged w1 shape {:?} differs from [{expected_i}, {hidden}]",
                            w1_rec.shape
                        );
                        1usize
                    }
                    _ => bail!(
                        "{layer_prefix} expert {e}: invalid FC1 projection set in ragged layer {key:?}"
                    ),
                };
                if let Some(prev) = layer_halves {
                    ensure!(
                        prev == halves,
                        "{layer_prefix} expert {e}: inconsistent gated/ungated FC1 halves ({halves} vs {prev})"
                    );
                } else {
                    layer_halves = Some(halves);
                }
            }
        } else {
            // Unlisted routed layer: every expert must share one uniform intermediate width.
            let mut uniform_i: Option<usize> = None;
            for (e, raw) in experts {
                let Some((down_name, down_rec)) = raw.down else {
                    continue;
                };
                let [_, down_k] = down_rec.shape.as_slice() else {
                    continue;
                };
                if let Some(prev) = uniform_i {
                    ensure!(
                        prev == *down_k,
                        "{down_name}: unlisted routed layer {key:?} has ragged expert {e} width {down_k} != {prev} \
                         without listing it in meta.{RAGGED_FEATURE}.layers"
                    );
                } else {
                    uniform_i = Some(*down_k);
                }
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn read_filtered(
    dir: &Path,
    parsed: &manifest::ParsedManifest,
    weights: &HashMap<String, Option<String>>,
    forms: Forms,
    names_layers: &str,
    names_experts: &str,
    ragged: Option<&RaggedExpertIntermediate>,
    select: Option<&dyn Fn(&str) -> bool>,
) -> Result<(BTreeMap<String, Record>, Vec<String>)> {
    let shards: Vec<Shard> = serde_json::from_value(parsed.meta["shards"].clone())?;
    ensure!(!shards.is_empty(), "missing FITQ shards");
    let tensors = parsed.tensors.as_ref().context("missing tensors")?;
    let package = Package::new(&parsed.meta, tensors, forms);
    let mut parts = HashMap::with_capacity(weights.len());
    let mut records = Vec::with_capacity(tensors.len());
    for (name, r) in tensors.ordered() {
        ensure!(!name.is_empty(), "empty tensor name");
        ensure!(!r.not_object, "{name}: expected tensor record");
        let shape = match &r.shape {
            Some(manifest::RawShape::Valid(dims)) => dims,
            _ => bail!("{name}: missing or invalid shape"),
        };
        let layer = match r.layer {
            Some(manifest::RawI64::Valid(v)) => v,
            _ => bail!("{name}: missing or invalid layer"),
        };
        let role = r
            .role_str()
            .with_context(|| format!("{name}: missing or invalid role"))?;
        let shard_idx = r
            .shard
            .as_ref()
            .and_then(manifest::RawU64::as_u64)
            .and_then(|v| usize::try_from(v).ok())
            .with_context(|| format!("{name}: missing or invalid shard"))?;
        let raw_parts = r
            .parts
            .as_ref()
            .and_then(manifest::RawParts::as_slice)
            .with_context(|| format!("{name}: missing or invalid parts"))?;
        let shard = &shards.get(shard_idx).context("invalid shard index")?.file;
        let (kind, specs) = specs(name, r, shape, &package).with_context(|| name.to_owned())?;
        ensure!(specs.len() == raw_parts.len(), "invalid parts for {name}");
        for (field, dtype, part_shape) in specs {
            let key = r
                .part(field)
                .with_context(|| format!("missing {name}.{field}"))?;
            ensure!(
                !key.is_empty() && !key.starts_with("__fitq_") && key != "__metadata__",
                "invalid part name {key}"
            );
            ensure!(
                weights.get(key).and_then(Option::as_deref) == Some(shard.as_str()),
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
                            shape: part_shape
                        }
                    )
                    .is_none(),
                "aliased part {key}"
            );
        }
        records.push((
            name.to_owned(),
            Record {
                kind,
                shape: shape.clone(),
                layer,
                role: role.to_owned(),
                shard: shard.clone(),
                parts: BTreeMap::new(),
            },
        ));
    }
    ensure!(parts.len() == weights.len(), "orphan weight_map entry");
    let mut scales = BTreeSet::new();
    for (name, record) in &records {
        let Kind::BlockFloat { scale } = &record.kind else { continue };
        ensure!(scales.insert(scale), "{name} shares its block scales {scale} with another matrix");
    }
    ensure!(!package.block_float || !scales.is_empty(), "required_features includes \"{BLOCK_FLOAT_FEATURE}\" but no record has block_float");
    validate_ragged_records(tensors, &records, names_layers, names_experts, ragged)?;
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
        let links: Vec<String> = records
            .iter()
            .filter(|(name, _)| needed.contains(name))
            .filter_map(|(_, rec)| match &rec.kind {
                Kind::Linear { sign_in, .. }
                | Kind::InputRotated { sign_in, .. }
                | Kind::Decoded { sign_in, .. }
                | Kind::NativeVisionFq6 { sign_in, .. }
                | Kind::Fq6Rot64 { sign_in }
                | Kind::Plain8Rot64 { sign_in }
                    if !sign_in.is_empty() =>
                {
                    Some(sign_in.clone())
                }
                Kind::BlockFloat { scale } => Some(scale.clone()),
                _ => None,
            })
            .collect();
        needed.extend(links);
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
