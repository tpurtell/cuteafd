//! Streaming, fail-closed duplicate-key-checked deserialization for `fitq_manifest.json`.
//!
//! Parses `meta` (small) as `serde_json::Value` via [`super::integrity::Unique`], while streaming
//! `tensors` (up to ~70k+ records) directly into typed [`RawTensor`] entries without materializing
//! a multi-million-node `serde_json::Value` DOM. Every object key at every nesting depth is checked
//! for duplicates (including after JSON escape decoding).
use super::integrity::{drain_map_unique, drain_seq_unique, Unique, UniqueIgnored};
use super::FITQ2_PLAIN8_KIND;
use anyhow::Result;
use serde::{
    de::{Error, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer,
};
use serde_json::Value;
use std::{
    collections::{HashMap, HashSet},
    fmt,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RawKind {
    Exact,
    Signs,
    Packed,
    Plain8,
    Int8Row,
    PackedRow,
    Other(String),
    NonStr,
}

impl RawKind {
    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Exact => Some("exact"),
            Self::Signs => Some("signs"),
            Self::Packed => Some("packed"),
            Self::Plain8 => Some(FITQ2_PLAIN8_KIND),
            Self::Int8Row => Some("int8row"),
            Self::PackedRow => Some("packedrow"),
            Self::Other(s) => Some(s.as_str()),
            Self::NonStr => None,
        }
    }
}

impl<'de> Deserialize<'de> for RawKind {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = RawKind;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("FITQ tensor kind string")
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(match v {
                    "exact" => RawKind::Exact,
                    "signs" => RawKind::Signs,
                    "packed" => RawKind::Packed,
                    FITQ2_PLAIN8_KIND => RawKind::Plain8,
                    "int8row" => RawKind::Int8Row,
                    "packedrow" => RawKind::PackedRow,
                    other => RawKind::Other(other.to_owned()),
                })
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(RawKind::NonStr) }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> { Ok(RawKind::NonStr) }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> { Ok(RawKind::NonStr) }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> { Ok(RawKind::NonStr) }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> { Ok(RawKind::NonStr) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(RawKind::NonStr)
            }
            fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_map_unique(a)?;
                Ok(RawKind::NonStr)
            }
        }
        de.deserialize_any(Read)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RawCode {
    Known(&'static str),
    Unknown(String),
    NonStr,
}

impl RawCode {
    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Known(s) => Some(s),
            Self::Unknown(s) => Some(s.as_str()),
            Self::NonStr => None,
        }
    }
}

impl<'de> Deserialize<'de> for RawCode {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = RawCode;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("FITQ code string")
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(match v {
                    "fq0p5" => RawCode::Known("fq0p5"),
                    "fq0p75" => RawCode::Known("fq0p75"),
                    "fq1" => RawCode::Known("fq1"),
                    "fq1p25" => RawCode::Known("fq1p25"),
                    "fq1p5" => RawCode::Known("fq1p5"),
                    "fq1p75" => RawCode::Known("fq1p75"),
                    "fq2" => RawCode::Known("fq2"),
                    "fq2p5" => RawCode::Known("fq2p5"),
                    "fq3" => RawCode::Known("fq3"),
                    "fq3p5" => RawCode::Known("fq3p5"),
                    "fq4" => RawCode::Known("fq4"),
                    "fq4p5" => RawCode::Known("fq4p5"),
                    "fq5" => RawCode::Known("fq5"),
                    "fq5p5" => RawCode::Known("fq5p5"),
                    "fq6" => RawCode::Known("fq6"),
                    other => RawCode::Unknown(other.to_owned()),
                })
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(RawCode::NonStr) }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> { Ok(RawCode::NonStr) }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> { Ok(RawCode::NonStr) }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> { Ok(RawCode::NonStr) }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> { Ok(RawCode::NonStr) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(RawCode::NonStr)
            }
            fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_map_unique(a)?;
                Ok(RawCode::NonStr)
            }
        }
        de.deserialize_any(Read)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RawString {
    Valid(String),
    NonStr(String),
}

impl RawString {
    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Valid(s) => Some(s.as_str()),
            Self::NonStr(_) => None,
        }
    }
    pub(super) fn display_json(&self) -> String {
        match self {
            Self::Valid(s) => format!("{s:?}"),
            Self::NonStr(s) => s.clone(),
        }
    }
}

impl<'de> Deserialize<'de> for RawString {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = RawString;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("JSON string")
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(RawString::Valid(v.to_owned()))
            }
            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> {
                Ok(RawString::Valid(v))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(RawString::NonStr("null".into())) }
            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> { Ok(RawString::NonStr(v.to_string())) }
            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> { Ok(RawString::NonStr(v.to_string())) }
            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> { Ok(RawString::NonStr(v.to_string())) }
            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> { Ok(RawString::NonStr(v.to_string())) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(RawString::NonStr("[...]".into()))
            }
            fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_map_unique(a)?;
                Ok(RawString::NonStr("{...}".into()))
            }
        }
        de.deserialize_any(Read)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RawSignIn {
    Null,
    Str(String),
    Invalid,
}

impl RawSignIn {
    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            Self::Null | Self::Invalid => None,
        }
    }
    pub(super) fn is_null(&self) -> bool {
        matches!(self, Self::Null)
    }
}

impl<'de> Deserialize<'de> for RawSignIn {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = RawSignIn;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("sign_in string or null")
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(RawSignIn::Null) }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> { Ok(RawSignIn::Str(v.to_owned())) }
            fn visit_string<E>(self, v: String) -> Result<Self::Value, E> { Ok(RawSignIn::Str(v)) }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> { Ok(RawSignIn::Invalid) }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> { Ok(RawSignIn::Invalid) }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> { Ok(RawSignIn::Invalid) }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> { Ok(RawSignIn::Invalid) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(RawSignIn::Invalid)
            }
            fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_map_unique(a)?;
                Ok(RawSignIn::Invalid)
            }
        }
        de.deserialize_any(Read)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum RawU64 {
    Valid(u64),
    Invalid(String),
}

impl RawU64 {
    pub(super) fn as_u64(&self) -> Option<u64> {
        match self {
            Self::Valid(v) => Some(*v),
            Self::Invalid(_) => None,
        }
    }
}

impl fmt::Display for RawU64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Valid(v) => write!(f, "{v}"),
            Self::Invalid(s) => f.write_str(s),
        }
    }
}

impl<'de> Deserialize<'de> for RawU64 {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = RawU64;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("non-negative integer")
            }
            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> { Ok(RawU64::Valid(v)) }
            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> {
                Ok(u64::try_from(v).map_or_else(|_| RawU64::Invalid(v.to_string()), RawU64::Valid))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(RawU64::Invalid("null".into())) }
            fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E> { Ok(RawU64::Invalid(v.to_string())) }
            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> { Ok(RawU64::Invalid(v.to_string())) }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> { Ok(RawU64::Invalid(format!("{v:?}"))) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(RawU64::Invalid("[...]".into()))
            }
            fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_map_unique(a)?;
                Ok(RawU64::Invalid("{...}".into()))
            }
        }
        de.deserialize_any(Read)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RawI64 {
    Valid(i64),
    Invalid,
}

impl<'de> Deserialize<'de> for RawI64 {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = RawI64;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("signed integer")
            }
            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> { Ok(RawI64::Valid(v)) }
            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> {
                Ok(i64::try_from(v).map_or(RawI64::Invalid, RawI64::Valid))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(RawI64::Invalid) }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> { Ok(RawI64::Invalid) }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> { Ok(RawI64::Invalid) }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> { Ok(RawI64::Invalid) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(RawI64::Invalid)
            }
            fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_map_unique(a)?;
                Ok(RawI64::Invalid)
            }
        }
        de.deserialize_any(Read)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum RawF64 {
    Valid(f64),
    Invalid,
}

impl RawF64 {
    pub(super) fn as_f64(self) -> Option<f64> {
        match self {
            Self::Valid(v) => Some(v),
            Self::Invalid => None,
        }
    }
}

impl<'de> Deserialize<'de> for RawF64 {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = RawF64;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("number")
            }
            fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E> { Ok(RawF64::Valid(v)) }
            fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E> { Ok(RawF64::Valid(v as f64)) }
            fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E> { Ok(RawF64::Valid(v as f64)) }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(RawF64::Invalid) }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> { Ok(RawF64::Invalid) }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> { Ok(RawF64::Invalid) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(RawF64::Invalid)
            }
            fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_map_unique(a)?;
                Ok(RawF64::Invalid)
            }
        }
        de.deserialize_any(Read)
    }
}

struct IsInputMajor(bool);

impl<'de> Deserialize<'de> for IsInputMajor {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = IsInputMajor;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("tile_order string")
            }
            fn visit_str<E>(self, v: &str) -> Result<Self::Value, E> {
                Ok(IsInputMajor(v == "input_major"))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(IsInputMajor(false)) }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> { Ok(IsInputMajor(false)) }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> { Ok(IsInputMajor(false)) }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> { Ok(IsInputMajor(false)) }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> { Ok(IsInputMajor(false)) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(IsInputMajor(false))
            }
            fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_map_unique(a)?;
                Ok(IsInputMajor(false))
            }
        }
        de.deserialize_any(Read)
    }
}

struct IsString(bool);

impl<'de> Deserialize<'de> for IsString {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = IsString;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("string")
            }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> { Ok(IsString(true)) }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(IsString(false)) }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> { Ok(IsString(false)) }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> { Ok(IsString(false)) }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> { Ok(IsString(false)) }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> { Ok(IsString(false)) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(IsString(false))
            }
            fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_map_unique(a)?;
                Ok(IsString(false))
            }
        }
        de.deserialize_any(Read)
    }
}

#[derive(Debug, Clone)]
pub(super) enum RawShape {
    Valid(Vec<usize>),
    Invalid,
}

impl<'de> Deserialize<'de> for RawShape {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = RawShape;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("shape array")
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<Self::Value, A::Error> {
                let mut dims = Vec::with_capacity(a.size_hint().unwrap_or(2));
                let mut valid = true;
                while let Some(elem) = a.next_element::<RawU64>()? {
                    match elem.as_u64().and_then(|v| usize::try_from(v).ok()) {
                        Some(d) if valid => dims.push(d),
                        _ => valid = false,
                    }
                }
                Ok(if valid { RawShape::Valid(dims) } else { RawShape::Invalid })
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(RawShape::Invalid) }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> { Ok(RawShape::Invalid) }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> { Ok(RawShape::Invalid) }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> { Ok(RawShape::Invalid) }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> { Ok(RawShape::Invalid) }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> { Ok(RawShape::Invalid) }
            fn visit_map<A: MapAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_map_unique(a)?;
                Ok(RawShape::Invalid)
            }
        }
        de.deserialize_any(Read)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum PartKey {
    Data,
    Bits,
    SRow,
    OutSigns,
    Streams,
    U8,
    Scale,
    Other(String),
}

impl PartKey {
    fn from_str_key(key: &str) -> Self {
        match key {
            "data" => Self::Data,
            "bits" => Self::Bits,
            "s_row" => Self::SRow,
            "out_signs" => Self::OutSigns,
            "streams" => Self::Streams,
            "u8" => Self::U8,
            "scale" => Self::Scale,
            other => Self::Other(other.to_owned()),
        }
    }

    pub(super) fn as_str(&self) -> &str {
        match self {
            Self::Data => "data",
            Self::Bits => "bits",
            Self::SRow => "s_row",
            Self::OutSigns => "out_signs",
            Self::Streams => "streams",
            Self::U8 => "u8",
            Self::Scale => "scale",
            Self::Other(s) => s.as_str(),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) enum RawParts {
    Valid(Vec<(PartKey, String)>),
    Invalid,
}

impl RawParts {
    pub(super) fn as_slice(&self) -> Option<&[(PartKey, String)]> {
        match self {
            Self::Valid(entries) => Some(entries.as_slice()),
            Self::Invalid => None,
        }
    }
}

impl<'de> Deserialize<'de> for RawParts {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = RawParts;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("parts map with unique keys")
            }
            fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<Self::Value, A::Error> {
                let mut entries: Vec<(PartKey, String)> = Vec::with_capacity(a.size_hint().unwrap_or(3));
                let mut spill: Option<HashSet<String>> = None;
                let mut valid = true;
                while let Some(key) = a.next_key::<String>()? {
                    let dup = if let Some(set) = spill.as_mut() {
                        !set.insert(key.clone())
                    } else if entries.iter().any(|(k, _)| k.as_str() == key.as_str()) {
                        true
                    } else {
                        if entries.len() >= 16 {
                            let mut set: HashSet<String> =
                                entries.iter().map(|(k, _)| k.as_str().to_owned()).collect();
                            set.insert(key.clone());
                            spill = Some(set);
                        }
                        false
                    };
                    if dup {
                        return Err(A::Error::custom(format!("duplicate key {key}")));
                    }
                    match a.next_value::<RawString>()? {
                        RawString::Valid(val) => entries.push((PartKey::from_str_key(&key), val)),
                        RawString::NonStr(_) => {
                            valid = false;
                            // Still keep key registered for duplicate checks on remaining entries.
                            entries.push((PartKey::from_str_key(&key), String::new()));
                        }
                    }
                }
                Ok(if valid { RawParts::Valid(entries) } else { RawParts::Invalid })
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(RawParts::Invalid) }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> { Ok(RawParts::Invalid) }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> { Ok(RawParts::Invalid) }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> { Ok(RawParts::Invalid) }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> { Ok(RawParts::Invalid) }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> { Ok(RawParts::Invalid) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(RawParts::Invalid)
            }
        }
        de.deserialize_any(Read)
    }
}

#[derive(Debug, Default)]
pub(super) struct RawTensor {
    pub(super) not_object: bool,
    pub(super) field_count: usize,
    pub(super) has_unknown: bool,
    pub(super) kind: Option<RawKind>,
    pub(super) shape: Option<RawShape>,
    pub(super) layer: Option<RawI64>,
    pub(super) role: Option<RawString>,
    pub(super) shard: Option<RawU64>,
    pub(super) parts: Option<RawParts>,
    pub(super) dtype: Option<RawString>,
    pub(super) block_float: Option<Value>,
    pub(super) block: Option<RawU64>,
    pub(super) n: Option<RawU64>,
    pub(super) rot_in: Option<RawU64>,
    pub(super) rot_out: Option<RawU64>,
    pub(super) sign_in: Option<RawSignIn>,
    pub(super) tile_order: Option<bool>,
    pub(super) effort: Option<bool>,
    pub(super) code: Option<RawCode>,
    pub(super) unit: Option<RawF64>,
}

impl RawTensor {
    pub(super) fn role_str(&self) -> Option<&str> {
        self.role.as_ref().and_then(RawString::as_str)
    }
    pub(super) fn dtype_str(&self) -> Option<&str> {
        self.dtype.as_ref().and_then(RawString::as_str)
    }
    pub(super) fn code_str(&self) -> Option<&str> {
        self.code.as_ref().and_then(RawCode::as_str)
    }
    pub(super) fn sign_in_str(&self) -> Option<&str> {
        self.sign_in.as_ref().and_then(RawSignIn::as_str)
    }
    pub(super) fn block_u64(&self) -> Option<u64> {
        self.block.as_ref().and_then(RawU64::as_u64)
    }
    pub(super) fn n_u64(&self) -> Option<u64> {
        self.n.as_ref().and_then(RawU64::as_u64)
    }
    pub(super) fn rot_in_u64(&self) -> Option<u64> {
        self.rot_in.as_ref().and_then(RawU64::as_u64)
    }
    pub(super) fn rot_out_u64(&self) -> Option<u64> {
        self.rot_out.as_ref().and_then(RawU64::as_u64)
    }
    pub(super) fn is_signs_with(&self, block: u64, n: u64) -> bool {
        self.kind == Some(RawKind::Signs) && self.block_u64() == Some(block) && self.n_u64() == Some(n)
    }
    pub(super) fn part(&self, field: &str) -> Option<&str> {
        self.parts
            .as_ref()?
            .as_slice()?
            .iter()
            .find(|(k, _)| k.as_str() == field)
            .map(|(_, v)| v.as_str())
    }
    pub(super) fn shape_product(&self) -> Option<u64> {
        let Some(RawShape::Valid(dims)) = &self.shape else {
            return None;
        };
        dims.iter()
            .try_fold(1u64, |acc, &side| acc.checked_mul(side as u64))
    }
}

impl<'de> Deserialize<'de> for RawTensor {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = RawTensor;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("FITQ tensor record with unique keys")
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(RawTensor { not_object: true, ..Default::default() }) }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> { Ok(RawTensor { not_object: true, ..Default::default() }) }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> { Ok(RawTensor { not_object: true, ..Default::default() }) }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> { Ok(RawTensor { not_object: true, ..Default::default() }) }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> { Ok(RawTensor { not_object: true, ..Default::default() }) }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> { Ok(RawTensor { not_object: true, ..Default::default() }) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(RawTensor { not_object: true, ..Default::default() })
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut r = RawTensor::default();
                let mut seen_extra: Option<HashSet<String>> = None;
                macro_rules! set_unique {
                    ($slot:expr, $name:literal, $ty:ty) => {{
                        if $slot.is_some() {
                            return Err(A::Error::custom(concat!("duplicate key ", $name)));
                        }
                        $slot = Some(map.next_value::<$ty>()?);
                    }};
                }
                while let Some(key) = map.next_key::<String>()? {
                    r.field_count += 1;
                    match key.as_str() {
                        "kind" => set_unique!(r.kind, "kind", RawKind),
                        "shape" => set_unique!(r.shape, "shape", RawShape),
                        "layer" => set_unique!(r.layer, "layer", RawI64),
                        "role" => set_unique!(r.role, "role", RawString),
                        "shard" => set_unique!(r.shard, "shard", RawU64),
                        "parts" => set_unique!(r.parts, "parts", RawParts),
                        "dtype" => set_unique!(r.dtype, "dtype", RawString),
                        "block_float" => {
                            if r.block_float.is_some() {
                                return Err(A::Error::custom("duplicate key block_float"));
                            }
                            r.block_float = Some(map.next_value::<Unique>()?.0);
                        }
                        "block" => set_unique!(r.block, "block", RawU64),
                        "n" => set_unique!(r.n, "n", RawU64),
                        "rot_in" => set_unique!(r.rot_in, "rot_in", RawU64),
                        "rot_out" => set_unique!(r.rot_out, "rot_out", RawU64),
                        "sign_in" => set_unique!(r.sign_in, "sign_in", RawSignIn),
                        "tile_order" => {
                            if r.tile_order.is_some() {
                                return Err(A::Error::custom("duplicate key tile_order"));
                            }
                            r.tile_order = Some(map.next_value::<IsInputMajor>()?.0);
                        }
                        "effort" => {
                            if r.effort.is_some() {
                                return Err(A::Error::custom("duplicate key effort"));
                            }
                            r.effort = Some(map.next_value::<IsString>()?.0);
                        }
                        "code" => set_unique!(r.code, "code", RawCode),
                        "unit" => set_unique!(r.unit, "unit", RawF64),
                        _ => {
                            if !seen_extra.get_or_insert_with(HashSet::new).insert(key.clone()) {
                                return Err(A::Error::custom(format!("duplicate key {key}")));
                            }
                            r.has_unknown = true;
                            let _ = map.next_value::<UniqueIgnored>()?;
                        }
                    }
                }
                Ok(r)
            }
        }
        de.deserialize_any(Read)
    }
}

/// Ordered + O(1)-indexed tensor map streamed from `fitq_manifest.json`'s `"tensors"` object.
pub(super) struct RawTensors {
    by_name: HashMap<String, (usize, RawTensor)>,
}

impl RawTensors {
    pub(super) fn len(&self) -> usize {
        self.by_name.len()
    }

    pub(super) fn get(&self, name: &str) -> Option<&RawTensor> {
        self.by_name.get(name).map(|(_, r)| r)
    }

    /// References to `(name, record)` in exact JSON insertion order (zero String clones, O(N)).
    pub(super) fn ordered(&self) -> Vec<(&str, &RawTensor)> {
        let mut slots: Vec<Option<(&str, &RawTensor)>> = vec![None; self.by_name.len()];
        for (name, (idx, raw)) in &self.by_name {
            slots[*idx] = Some((name.as_str(), raw));
        }
        slots.into_iter().map(|slot| slot.unwrap()).collect()
    }

    pub(super) fn iter_unordered(&self) -> impl Iterator<Item = (&str, &RawTensor)> {
        self.by_name.iter().map(|(k, (_, v))| (k.as_str(), v))
    }
}

struct TensorsField(Option<RawTensors>);

impl<'de> Deserialize<'de> for TensorsField {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = TensorsField;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("FITQ manifest tensors object with unique keys")
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(TensorsField(None)) }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> { Ok(TensorsField(None)) }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> { Ok(TensorsField(None)) }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> { Ok(TensorsField(None)) }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> { Ok(TensorsField(None)) }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> { Ok(TensorsField(None)) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(TensorsField(None))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut by_name = HashMap::with_capacity(map.size_hint().unwrap_or(0));
                while let Some(key) = map.next_key::<String>()? {
                    let idx = by_name.len();
                    match by_name.entry(key) {
                        std::collections::hash_map::Entry::Vacant(entry) => {
                            let val = map.next_value::<RawTensor>()?;
                            entry.insert((idx, val));
                        }
                        std::collections::hash_map::Entry::Occupied(entry) => {
                            return Err(A::Error::custom(format!("duplicate key {}", entry.key())));
                        }
                    }
                }
                Ok(TensorsField(Some(RawTensors { by_name })))
            }
        }
        de.deserialize_any(Read)
    }
}

pub(super) struct ParsedManifest {
    pub(super) format: Value,
    pub(super) version: Value,
    pub(super) tile_order: Value,
    pub(super) meta: Value,
    pub(super) tensors: Option<RawTensors>,
}

impl ParsedManifest {
    fn non_object() -> Self {
        Self {
            format: Value::Null,
            version: Value::Null,
            tile_order: Value::Null,
            meta: Value::Null,
            tensors: None,
        }
    }
}

impl<'de> Deserialize<'de> for ParsedManifest {
    fn deserialize<D: Deserializer<'de>>(de: D) -> Result<Self, D::Error> {
        struct Read;
        impl<'de> Visitor<'de> for Read {
            type Value = ParsedManifest;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("FITQ manifest JSON with unique object keys")
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> { Ok(ParsedManifest::non_object()) }
            fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> { Ok(ParsedManifest::non_object()) }
            fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> { Ok(ParsedManifest::non_object()) }
            fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> { Ok(ParsedManifest::non_object()) }
            fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> { Ok(ParsedManifest::non_object()) }
            fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> { Ok(ParsedManifest::non_object()) }
            fn visit_seq<A: SeqAccess<'de>>(self, a: A) -> Result<Self::Value, A::Error> {
                drain_seq_unique(a)?;
                Ok(ParsedManifest::non_object())
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut format: Option<Value> = None;
                let mut version: Option<Value> = None;
                let mut tile_order: Option<Value> = None;
                let mut meta: Option<Value> = None;
                let mut seen_tensors = false;
                let mut tensors: Option<RawTensors> = None;
                let mut seen_extra: Option<HashSet<String>> = None;
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "format" => {
                            if format.is_some() {
                                return Err(A::Error::custom("duplicate key format"));
                            }
                            format = Some(map.next_value::<Unique>()?.0);
                        }
                        "version" => {
                            if version.is_some() {
                                return Err(A::Error::custom("duplicate key version"));
                            }
                            version = Some(map.next_value::<Unique>()?.0);
                        }
                        "tile_order" => {
                            if tile_order.is_some() {
                                return Err(A::Error::custom("duplicate key tile_order"));
                            }
                            tile_order = Some(map.next_value::<Unique>()?.0);
                        }
                        "meta" => {
                            if meta.is_some() {
                                return Err(A::Error::custom("duplicate key meta"));
                            }
                            meta = Some(map.next_value::<Unique>()?.0);
                        }
                        "tensors" => {
                            if seen_tensors {
                                return Err(A::Error::custom("duplicate key tensors"));
                            }
                            seen_tensors = true;
                            tensors = map.next_value::<TensorsField>()?.0;
                        }
                        _ => {
                            if !seen_extra.get_or_insert_with(HashSet::new).insert(key.clone()) {
                                return Err(A::Error::custom(format!("duplicate key {key}")));
                            }
                            let _ = map.next_value::<UniqueIgnored>()?;
                        }
                    }
                }
                Ok(ParsedManifest {
                    format: format.unwrap_or(Value::Null),
                    version: version.unwrap_or(Value::Null),
                    tile_order: tile_order.unwrap_or(Value::Null),
                    meta: meta.unwrap_or(Value::Null),
                    tensors,
                })
            }
        }
        de.deserialize_any(Read)
    }
}

pub(super) fn parse(bytes: &[u8]) -> Result<ParsedManifest> {
    Ok(serde_json::from_slice::<ParsedManifest>(bytes)?)
}
