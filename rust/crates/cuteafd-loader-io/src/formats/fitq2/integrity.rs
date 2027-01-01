//! Metadata only. Never open a tensor payload to verify the supplied digests.
use anyhow::{Context, Result};
use serde::{
    de::{Error, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use serde_json::{map::Entry, Value};
use std::{
    collections::{BTreeMap, HashMap, HashSet},
    fmt,
};

pub(super) struct Unique(pub(super) Value);

impl<'de> Deserialize<'de> for Unique {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = Unique;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("JSON with unique object keys")
            }
            fn visit_unit<E>(self) -> Result<Unique, E> {
                Ok(Unique(Value::Null))
            }
            fn visit_bool<E>(self, v: bool) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_i64<E>(self, v: i64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_f64<E>(self, v: f64) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_str<E>(self, v: &str) -> Result<Unique, E> {
                Ok(Unique(v.into()))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
                let mut values = Vec::new();
                while let Some(Unique(v)) = a.next_element()? {
                    values.push(v);
                }
                Ok(Unique(Value::Array(values)))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Unique, A::Error> {
                let mut values = serde_json::Map::new();
                while let Some((k, Unique(v))) = a.next_entry::<String, Unique>()? {
                    match values.entry(k) {
                        Entry::Vacant(entry) => entry.insert(v),
                        Entry::Occupied(entry) => {
                            return Err(A::Error::custom(format!("duplicate key {}", entry.key())))
                        }
                    };
                }
                Ok(Unique(Value::Object(values)))
            }
        }
        de.deserialize_any(Read)
    }
}

/// Validates recursive object-key uniqueness without allocating a `serde_json::Value` DOM.
pub(super) struct UniqueIgnored;

impl<'de> Deserialize<'de> for UniqueIgnored {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = UniqueIgnored;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("JSON with unique object keys")
            }
            fn visit_unit<E>(self) -> Result<UniqueIgnored, E> {
                Ok(UniqueIgnored)
            }
            fn visit_bool<E>(self, _v: bool) -> Result<UniqueIgnored, E> {
                Ok(UniqueIgnored)
            }
            fn visit_i64<E>(self, _v: i64) -> Result<UniqueIgnored, E> {
                Ok(UniqueIgnored)
            }
            fn visit_u64<E>(self, _v: u64) -> Result<UniqueIgnored, E> {
                Ok(UniqueIgnored)
            }
            fn visit_f64<E>(self, _v: f64) -> Result<UniqueIgnored, E> {
                Ok(UniqueIgnored)
            }
            fn visit_str<E>(self, _v: &str) -> Result<UniqueIgnored, E> {
                Ok(UniqueIgnored)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<UniqueIgnored, A::Error> {
                while a.next_element::<UniqueIgnored>()?.is_some() {}
                Ok(UniqueIgnored)
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<UniqueIgnored, A::Error> {
                let mut seen = HashSet::<String>::new();
                while let Some(key) = a.next_key::<String>()? {
                    if !seen.insert(key.clone()) {
                        return Err(A::Error::custom(format!("duplicate key {key}")));
                    }
                    let _ = a.next_value::<UniqueIgnored>()?;
                }
                Ok(UniqueIgnored)
            }
        }
        de.deserialize_any(Read)
    }
}

pub(super) fn drain_seq_unique<'de, A: SeqAccess<'de>>(mut a: A) -> Result<(), A::Error> {
    while a.next_element::<UniqueIgnored>()?.is_some() {}
    Ok(())
}

pub(super) fn drain_map_unique<'de, A: MapAccess<'de>>(mut a: A) -> Result<(), A::Error> {
    let mut seen = HashSet::<String>::new();
    while let Some(key) = a.next_key::<String>()? {
        if !seen.insert(key.clone()) {
            return Err(A::Error::custom(format!("duplicate key {key}")));
        }
        let _ = a.next_value::<UniqueIgnored>()?;
    }
    Ok(())
}

/// One value inside `model.safetensors.index.json`'s `weight_map`. Valid entries are shard-filename
/// strings; non-string values still undergo recursive duplicate-key validation before returning `None`.
struct WeightMapValue(Option<String>);

impl<'de> Deserialize<'de> for WeightMapValue {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = WeightMapValue;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("weight_map value with unique object keys")
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(WeightMapValue(None))
            }
            fn visit_bool<E>(self, _v: bool) -> Result<Self::Value, E> {
                Ok(WeightMapValue(None))
            }
            fn visit_i64<E>(self, _v: i64) -> Result<Self::Value, E> {
                Ok(WeightMapValue(None))
            }
            fn visit_u64<E>(self, _v: u64) -> Result<Self::Value, E> {
                Ok(WeightMapValue(None))
            }
            fn visit_f64<E>(self, _v: f64) -> Result<Self::Value, E> {
                Ok(WeightMapValue(None))
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(WeightMapValue(Some(v.to_owned())))
            }
            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(WeightMapValue(Some(v)))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(WeightMapValue(None))
            }
            fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_map_unique(a)?;
                Ok(WeightMapValue(None))
            }
        }
        de.deserialize_any(Read)
    }
}

struct WeightMapField(Option<HashMap<String, Option<String>>>);

impl<'de> Deserialize<'de> for WeightMapField {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = WeightMapField;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("weight_map JSON object with unique keys")
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(WeightMapField(None))
            }
            fn visit_bool<E>(self, _v: bool) -> Result<Self::Value, E> {
                Ok(WeightMapField(None))
            }
            fn visit_i64<E>(self, _v: i64) -> Result<Self::Value, E> {
                Ok(WeightMapField(None))
            }
            fn visit_u64<E>(self, _v: u64) -> Result<Self::Value, E> {
                Ok(WeightMapField(None))
            }
            fn visit_f64<E>(self, _v: f64) -> Result<Self::Value, E> {
                Ok(WeightMapField(None))
            }
            fn visit_str<E>(self, _v: &str) -> Result<Self::Value, E> {
                Ok(WeightMapField(None))
            }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(WeightMapField(None))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Self::Value, A::Error> {
                let mut map = HashMap::with_capacity(a.size_hint().unwrap_or(0));
                while let Some((key, WeightMapValue(val))) = a.next_entry::<String, WeightMapValue>()? {
                    match map.entry(key) {
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            entry.insert(val);
                        }
                        std::collections::hash_map::Entry::Occupied(entry) => {
                            return Err(A::Error::custom(format!("duplicate key {}", entry.key())));
                        }
                    }
                }
                Ok(WeightMapField(Some(map)))
            }
        }
        de.deserialize_any(Read)
    }
}

struct ParsedIndex {
    weight_map: Option<HashMap<String, Option<String>>>,
}

impl<'de> Deserialize<'de> for ParsedIndex {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = ParsedIndex;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("safetensors index JSON with unique object keys")
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(ParsedIndex { weight_map: None })
            }
            fn visit_bool<E>(self, _v: bool) -> Result<Self::Value, E> {
                Ok(ParsedIndex { weight_map: None })
            }
            fn visit_i64<E>(self, _v: i64) -> Result<Self::Value, E> {
                Ok(ParsedIndex { weight_map: None })
            }
            fn visit_u64<E>(self, _v: u64) -> Result<Self::Value, E> {
                Ok(ParsedIndex { weight_map: None })
            }
            fn visit_f64<E>(self, _v: f64) -> Result<Self::Value, E> {
                Ok(ParsedIndex { weight_map: None })
            }
            fn visit_str<E>(self, _v: &str) -> Result<Self::Value, E> {
                Ok(ParsedIndex { weight_map: None })
            }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(ParsedIndex { weight_map: None })
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Self::Value, A::Error> {
                let mut seen_weight_map = false;
                let mut weight_map = None;
                let mut seen_extra: Option<HashSet<String>> = None;
                while let Some(key) = a.next_key::<String>()? {
                    if key == "weight_map" {
                        if seen_weight_map {
                            return Err(A::Error::custom("duplicate key weight_map"));
                        }
                        seen_weight_map = true;
                        weight_map = a.next_value::<WeightMapField>()?.0;
                    } else {
                        if !seen_extra.get_or_insert_with(HashSet::new).insert(key.clone()) {
                            return Err(A::Error::custom(format!("duplicate key {key}")));
                        }
                        let _ = a.next_value::<UniqueIgnored>()?;
                    }
                }
                Ok(ParsedIndex { weight_map })
            }
        }
        de.deserialize_any(Read)
    }
}

pub fn parse(bytes: &[u8]) -> Result<Value> {
    Ok(serde_json::from_slice::<Unique>(bytes)?.0)
}

/// Stream-parse `model.safetensors.index.json` directly into its `weight_map` without building an
/// intermediate `serde_json::Value` DOM, preserving fail-closed duplicate-key checks everywhere.
pub(super) fn parse_index(bytes: &[u8]) -> Result<HashMap<String, Option<String>>> {
    serde_json::from_slice::<ParsedIndex>(bytes)?
        .weight_map
        .context("missing weight_map")
}

/// Stream-parse `model.safetensors.index.json` into a validated `BTreeMap<String, String>`
/// `weight_map` with strict recursive duplicate-key checks across the entire document.
pub fn unique_weight_map(bytes: &[u8]) -> Result<BTreeMap<String, String>> {
    let raw = parse_index(bytes)?;
    let mut map = BTreeMap::new();
    for (k, v) in raw {
        let shard = v.with_context(|| format!("non-string weight_map entry {k}"))?;
        map.insert(k, shard);
    }
    Ok(map)
}
