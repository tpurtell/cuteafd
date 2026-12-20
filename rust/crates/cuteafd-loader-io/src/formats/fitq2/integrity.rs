//! Metadata only. Never open a tensor payload to verify the supplied digests.
use anyhow::{ensure, Context, Result};
use serde::{
    de::{Error, MapAccess, SeqAccess, Visitor},
    Deserialize, Deserializer, Serialize,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::fmt::{self};

struct Unique(Value);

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
                    if values.contains_key(&k) {
                        return Err(A::Error::custom(format!("duplicate key {k}")));
                    }
                    values.insert(k, v);
                }
                Ok(Unique(Value::Object(values)))
            }
        }
        de.deserialize_any(Read)
    }
}

pub fn parse(bytes: &[u8]) -> Result<Value> {
    Ok(serde_json::from_slice::<Unique>(bytes)?.0)
}

// The publisher uses compact Python JSON. Preserve its signed, two-digit
// exponent and ASCII escapes, including UTF-16 surrogate pairs.
struct Compact;
impl serde_json::ser::Formatter for Compact {
    fn write_f64<W: std::io::Write + ?Sized>(&mut self, w: &mut W, v: f64) -> std::io::Result<()> {
        let decimal = format!("{v:?}");
        if let Some((coeff, exp)) = decimal.split_once('e') {
            write!(
                w,
                "{coeff}e{:+03}",
                exp.parse::<i32>().expect("decimal exponent")
            )
        } else {
            w.write_all(decimal.as_bytes())
        }
    }
    fn write_string_fragment<W: std::io::Write + ?Sized>(
        &mut self,
        w: &mut W,
        s: &str,
    ) -> std::io::Result<()> {
        if s.as_bytes().iter().all(|b| *b < 127) {
            return w.write_all(s.as_bytes());
        }
        for u in s.encode_utf16() {
            if u < 127 {
                w.write_all(&[u as u8])?;
            } else {
                write!(w, "\\u{u:04x}")?;
            }
        }
        Ok(())
    }
}

pub(super) fn canonical(value: &mut Value) -> Result<Vec<u8>> {
    value.sort_all_objects();
    let mut bytes = Vec::new();
    value.serialize(&mut serde_json::Serializer::with_formatter(
        &mut bytes, Compact,
    ))?;
    Ok(bytes)
}

fn digest(v: &Value) -> Result<&str> {
    v.as_str()
        .filter(|s| {
            s.len() == 64
                && s.bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        })
        .context("expected lowercase SHA-256")
}

pub(super) fn weights(root: &Value) -> Result<String> {
    let hashes = root["meta"]["tensor_sha256"]
        .as_object()
        .context("missing tensor_sha256")?;
    let mut logical = root["tensors"].clone();
    let tensors = logical.as_object_mut().context("missing tensors")?;
    ensure!(
        !tensors.is_empty() && hashes.len() == tensors.len(),
        "tensor_sha256 coverage mismatch"
    );
    for (key, r) in tensors {
        digest(hashes.get(key).context("tensor_sha256 missing record")?)?;
        let fields = r.as_object_mut().context("expected tensor record")?;
        fields.remove("parts");
        fields.remove("shard");
        if let Some(unit) = fields.get_mut("unit") {
            let bits = (unit.as_f64().context("invalid unit")? as f32).to_bits();
            *unit = format!("{bits:08x}").into();
        }
    }
    let mut input = json!({"tensor_sha256":hashes});
    input["tensors"] = logical;
    Ok(format!("{:x}", Sha256::digest(canonical(&mut input)?)))
}

pub(super) fn verify(bytes: &[u8]) -> Result<Value> {
    let mut root = parse(bytes)?;
    ensure!(canonical(&mut root)? == bytes, "noncanonical FITQ manifest");
    let signature = digest(&root["meta"]["signature"])?.to_owned();
    // Replacing just this path also handles identical strings in extensions.
    // Equal-length encodings and canonical equality above preserve all other bytes.
    root["meta"]["signature"] = "0".repeat(64).into();
    ensure!(
        format!("{:x}", Sha256::digest(canonical(&mut root)?)) == signature,
        "FITQ signature mismatch"
    );
    root["meta"]["signature"] = signature.into();
    ensure!(
        weights(&root)? == root["meta"]["weights_sha256"],
        "FITQ weights_sha256 mismatch"
    );
    Ok(root)
}
