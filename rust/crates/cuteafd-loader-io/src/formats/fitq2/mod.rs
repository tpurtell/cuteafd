//! FITQ 2.0 metadata and on-load layout transforms.
mod integrity;
pub use integrity::parse as unique_json;
mod storage;
use crate::SafetensorsTensorMetadata;
use anyhow::{bail, ensure, Context, Result};
use serde::Deserialize;
use serde_json::Value;
use std::{collections::BTreeMap, path::Path};

pub const MANIFEST: &str = "fitq_manifest.json";
pub const ADDENDUM: &str = "cuteafd.json";
pub const INDEX: &str = "model.safetensors.index.json";
const VERSION: &str = "2.0-dev";

pub fn detected(config: &Value) -> bool {
    config["quantization_config"]["quant_method"] == "fitq"
}

pub fn check_config(config: &Value) -> Result<()> {
    let q = &config["quantization_config"];
    ensure!(
        detected(config)
            && q["version"] == VERSION
            && q["tile_order"] == "input_major"
            && q["manifest"] == MANIFEST,
        "expected FITQ 2.0-dev input_major with {MANIFEST}"
    );
    if let Some(nested) = config.pointer("/text_config/quantization_config") {
        for field in ["quant_method", "version", "tile_order", "manifest"] {
            ensure!(
                nested[field] == q[field],
                "conflicting FITQ text config {field}"
            );
        }
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum A8Block {
    Default,
    WholeToken,
    Block(u64),
}
impl A8Block {
    fn parse(meta: &Value) -> Result<Self> {
        Ok(match meta.get("a8_block_size") {
            None => Self::Default,
            Some(Value::Null) => Self::WholeToken,
            Some(v) => Self::Block(
                v.as_u64()
                    .filter(|n| *n >= 16 && n.is_power_of_two())
                    .context("invalid a8_block_size")?,
            ),
        })
    }
    pub fn require_a8(self) -> Result<()> {
        ensure!(
            matches!(self, Self::Default | Self::Block(128)),
            "A8 requires a8_block_size=128"
        );
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    Exact,
    Signs,
    Linear { marker: u32, sign_in: String },
}
#[derive(Debug)]
pub struct Record {
    pub kind: Kind,
    pub shape: Vec<usize>,
    pub layer: i64,
    pub role: String,
    pub shard: String,
    pub parts: BTreeMap<String, SafetensorsTensorMetadata>,
}
#[derive(Debug)]
pub struct Manifest {
    pub records: BTreeMap<String, Record>,
    pub a8: A8Block,
    pub weights_sha256: String,
    pub addendum: Option<Value>,
}

#[derive(Deserialize)]
struct Descriptor {
    shape: Vec<usize>,
    layer: i64,
    role: String,
    shard: usize,
    parts: BTreeMap<String, String>,
}

// (internal kernel marker, words per 16x16 tile, normative FP32 unit)
fn code(name: &str) -> Result<(u32, usize, u32)> {
    Ok(match name {
        "fq2" => (2020, 16, 0x3e004030),
        "fq2p5" => (10325, 20, 0x3e05617a),
        "fq3" => (2030, 24, 0x3e18a01c),
        "fq3p5" => (10235, 28, 0x3e14f4b8),
        "fq4" => (4, 32, 0x3df62acf),
        "fq4p5" => (10345, 36, 0x3dfce181),
        "fq5" => (1035, 40, 0x3d073d59),
        "fq5p5" => (10355, 44, 0x3d1ddc2b),
        "fq6" => (1046, 48, 0x3d116618),
        _ => bail!("code {name} has no FITQ 2.0 kernel"),
    })
}

pub fn check_slice(n: usize, k: usize) -> Result<()> {
    for (axis, size) in [("N", n), ("K", k)] {
        ensure!(
            size > 0 && size % 128 == 0,
            "{axis} = {size} must be a positive multiple of 128"
        );
    }
    Ok(())
}

type Specs<'a> = Vec<(&'static str, &'a str, Vec<usize>)>;
fn specs<'a>(r: &'a Value, shape: &[usize], tensors: &Value) -> Result<(Kind, Specs<'a>)> {
    let kind = r["kind"].as_str().context("missing kind")?;
    let fields = r.as_object().context("expected tensor record")?;
    let (extra, kind, parts): (&[&str], _, _) = match kind {
        "exact" => (
            &["dtype"],
            Kind::Exact,
            vec![(
                "data",
                r["dtype"].as_str().context("missing dtype")?,
                shape.to_vec(),
            )],
        ),
        "signs" => {
            let [n] = shape else {
                bail!("invalid signs shape")
            };
            ensure!(
                *n > 0 && n % 128 == 0 && r["block"] == 128 && r["n"] == *n,
                "invalid signs block or length"
            );
            (
                &["block", "n"],
                Kind::Signs,
                vec![("bits", "U32", vec![n / 32])],
            )
        }
        "packed" | "plain8" => {
            let [n, k] = shape else {
                bail!("invalid linear shape")
            };
            check_slice(*n, *k)?;
            ensure!(
                r["rot_in"] == 128 && r["rot_out"] == 128,
                "FITQ requires rot_in=rot_out=128"
            );
            let link = r["sign_in"].as_str().context("missing sign_in")?;
            let sign = &tensors[link];
            ensure!(
                sign["kind"] == "signs" && sign["block"] == 128 && sign["n"] == *k,
                "invalid sign_in {link}"
            );
            let mut parts = vec![
                ("s_row", "F32", vec![*n]),
                ("out_signs", "U32", vec![n / 32]),
            ];
            let (extra, marker): (&[&str], _) = if kind == "packed" {
                ensure!(
                    r["tile_order"] == "input_major" && r["effort"].is_string(),
                    "invalid packed tile_order or effort"
                );
                let (marker, w, unit) = code(r["code"].as_str().context("missing code")?)?;
                ensure!(
                    (r["unit"].as_f64().context("missing unit")? as f32).to_bits() == unit,
                    "non-default unit"
                );
                parts.push(("streams", "U32", vec![k / 16, n / 16, w]));
                (
                    &[
                        "rot_in",
                        "rot_out",
                        "sign_in",
                        "tile_order",
                        "effort",
                        "code",
                        "unit",
                    ],
                    marker,
                )
            } else {
                parts.push(("u8", "U8", shape.to_vec()));
                (&["rot_in", "rot_out", "sign_in"], 8)
            };
            (
                extra,
                Kind::Linear {
                    marker,
                    sign_in: link.to_owned(),
                },
                parts,
            )
        }
        _ => bail!("storage kind {kind} is not supported by this engine"),
    };
    ensure!(
        fields.len() == 6 + extra.len() && extra.iter().all(|k| fields.contains_key(*k)),
        "unexpected tensor record fields"
    );
    Ok((kind, parts))
}

fn features(meta: &Value) -> Result<()> {
    if let Some(v) = meta.get("required_features") {
        ensure!(
            v.as_array().is_some_and(Vec::is_empty),
            "unsupported required_features {v}"
        );
    }
    Ok(())
}

fn check_addendum(bytes: &[u8], weights: &str) -> Result<Value> {
    let v = unique_json(bytes)?;
    let base = &v["base"];
    ensure!(
        v["schema"] == "cuteafd-fitq-v1"
            && base["snapshot"] == VERSION
            && base["spec_revision"] == "b54863b"
            && base["weights_sha256"] == weights,
        "invalid FITQ addendum or base identity"
    );
    features(&v)?;
    let source = &v["source"];
    for k in ["repo", "revision"] {
        ensure!(
            source[k].as_str().is_some_and(|s| !s.is_empty()),
            "missing source.{k}"
        );
    }
    if !v["reply_ref"].is_null() {
        ensure!(
            v["reply_ref"]["source"] == *source,
            "reply_ref source mismatch"
        );
    }
    Ok(v)
}

impl Manifest {
    /// The caller binds the same metadata buffers to the checkpoint identity.
    pub fn read(
        snapshot: &Path,
        manifest: &[u8],
        index: &[u8],
        addendum: Option<&[u8]>,
    ) -> Result<Self> {
        let root = integrity::verify(manifest)?;
        let meta = &root["meta"];
        ensure!(
            root.as_object().is_some_and(|m| m.len() == 5)
                && root["format"] == "FITQ"
                && root["version"] == 2
                && root["tile_order"] == "input_major"
                && meta["snapshot"] == VERSION,
            "invalid FITQ 2.0 manifest"
        );
        features(meta)?;
        ensure!(
            meta.get("partial") == Some(&Value::Null) && meta["trim"].is_null(),
            "partial or trimmed FITQ checkpoint"
        );
        ensure!(
            meta.get("sizes").is_none() && meta.get("stats").is_none(),
            "forbidden sizes/stats"
        );
        let names = meta["names"].as_object().context("missing names")?;
        ensure!(
            names.len() == 4
                && ["embedding", "experts", "head", "layers"]
                    .iter()
                    .all(|k| names
                        .get(*k)
                        .and_then(Value::as_str)
                        .is_some_and(|s| !s.is_empty())),
            "invalid meta.names"
        );
        let a8 = A8Block::parse(meta)?;
        let weights_sha256 = meta["weights_sha256"]
            .as_str()
            .context("missing weights_sha256")?
            .to_owned();
        let addendum = addendum
            .map(|b| check_addendum(b, &weights_sha256))
            .transpose()?;
        let records = storage::read(snapshot, &root, &unique_json(index)?)?;
        Ok(Self {
            records,
            a8,
            weights_sha256,
            addendum,
        })
    }
}

pub fn unpack_signs(bits: &[u8], n: usize) -> Result<Vec<i8>> {
    ensure!(
        n > 0 && n % 128 == 0 && bits.len() == n / 8,
        "invalid sign extent"
    );
    Ok((0..n)
        .map(|i| {
            if bits[i / 8] & (1 << (i % 8)) == 0 {
                1
            } else {
                -1
            }
        })
        .collect())
}

/// Row-major [N,K] unsigned bytes to K-major 16x16 tensor-core tiles.
pub fn retile_plain8(rows: &[u8], n: usize, k: usize) -> Result<Vec<u8>> {
    check_slice(n, k)?;
    ensure!(
        n.checked_mul(k) == Some(rows.len()),
        "plain8 extent mismatch"
    );
    let mut out = Vec::with_capacity(rows.len());
    for kt in (0..k).step_by(16) {
        for nt in (0..n).step_by(16) {
            // Each lane consumes four consecutive inputs for two adjacent outputs.
            for lane in 0..32 {
                let row = nt + 2 * (lane / 4);
                let col = kt + 4 * (lane % 4);
                for r in [row, row + 1] {
                    let start = r * k + col;
                    out.extend_from_slice(&rows[start..start + 4]);
                }
            }
        }
    }
    Ok(out)
}
#[cfg(any(test, feature = "test-support"))]
pub mod fixture;
#[cfg(test)]
mod tests;
