//! Bind only the selected RTX rank geometry and physical cache records.
use super::cache::{KvFormats, PAGE_ROWS};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::programs::{BoundProgram, ProgramSpec, Programs};
use serde_json::{json, Value};

/// The private SM120 development package is frozen independently of the v8 pin.
pub fn manifest(path: &std::path::Path) -> Result<Value> {
    let value: Value = serde_json::from_reader(std::fs::File::open(path)?)?;
    validate_package(&value)?;
    Ok(value)
}

fn validate_package(value: &Value) -> Result<()> {
    ensure!(
        value["capability"] == json!([12, 0])
            && value["sparkinfer_revision"] == "f128dbbfd2d52bb579139b8f0e51ca70c524b9d5",
        "LFM3 requires the pinned private native SM120 package"
    );
    let residual = value["programs"]
        .as_array()
        .and_then(|entries| entries.iter().find(|e| e["name"] == "lfm3_residual"))
        .context("LFM3 package lacks residual add")?;
    let operands = [("a", "in"), ("b", "in"), ("out", "out")];
    ensure!(
        residual["pointers"]
            .as_array()
            .is_some_and(|pp| pp.len() == operands.len()
                && pp
                    .iter()
                    .zip(operands)
                    .all(|(p, (name, role))| p["name"] == name
                        && p["dtype"] == "bfloat16"
                        && p["shape"] == "[rows,2048]"
                        && p["role"] == role)),
        "LFM3 residual inputs and output must each be BF16 [rows,2048]"
    );
    Ok(())
}

pub struct Contract {
    name: String,
    pointers: &'static [&'static str],
    scalars: &'static [u8],
    geometry: Value,
}

impl Contract {
    fn new(
        name: impl AsRef<str>,
        pointers: &'static [&'static str],
        scalars: &'static [u8],
        geometry: Value,
    ) -> Self {
        Self {
            name: format!("lfm3_{}", name.as_ref()),
            pointers,
            scalars,
            geometry,
        }
    }

    fn scratch(&self, spec: &ProgramSpec) -> Result<usize> {
        if let Some(&bytes) = spec.scratch.get("scratch") {
            ensure!(
                spec.scratch.len() == 1 && bytes > 0 && self.pointers.contains(&"scratch"),
                "{}: invalid native scratch",
                self.name
            );
            return Ok(usize::try_from(bytes)?);
        }
        ensure!(
            spec.scratch.is_empty() && !self.pointers.contains(&"scratch"),
            "{}: missing native scratch",
            self.name
        );
        Ok(0)
    }

    fn validate(&self, spec: &ProgramSpec, rows: usize) -> Result<()> {
        ensure!(
            spec.name == self.name
                && spec.capacity_rows as usize >= rows
                && rows > 0
                && spec
                    .pointers
                    .iter()
                    .map(String::as_str)
                    .eq(self.pointers.iter().copied())
                && spec.scalar_kinds == self.scalars,
            "{}: native target ABI or capacity mismatch",
            self.name
        );
        for (field, value) in self
            .geometry
            .as_object()
            .context("invalid LFM3 program geometry")?
        {
            ensure!(
                spec.geometry[field] == *value,
                "{}: expected {field}={value}, found {}",
                self.name,
                spec.geometry[field]
            );
        }
        Ok(())
    }
}

pub struct RankPrograms<K> {
    pub tables: K,
    pub embed: K,
    pub rms: K,
    pub residual: K,
    pub conv_in: K,
    pub conv: K,
    pub output: K,
    pub q: K,
    pub kv: K,
    pub gate_logits: K,
    pub gate: K,
    pub q_norm: K,
    pub k_norm: K,
    pub global: Attention<K>,
    pub sliding: Attention<K>,
    pub ffn: K,
    pub head: K,
}

pub struct Attention<K> {
    pub q_rotary: K,
    pub k_rotary: K,
    pub pack: K,
    pub attend: K,
}

impl<K> RankPrograms<K> {
    fn resolve(
        world: usize,
        formats: KvFormats,
        capacity: usize,
        mut bind: impl FnMut(Contract) -> Result<K>,
    ) -> Result<Self> {
        ensure!(
            matches!(world, 1 | 2) && capacity > 0 && capacity <= i32::MAX as usize,
            "invalid LFM3 RTX rank or row capacity"
        );
        let heads = 16 / world;
        let kv_heads = 4 / world;
        let channels = 2048 / world;
        let vocab = 128000 / world;
        let rank = |suffix: &str| format!("tp{world}_{suffix}");
        let norm = |width, heads| {
            let tag = if width == 2048 {
                "rms".to_owned()
            } else {
                format!("norm_h{heads}")
            };
            Contract::new(
                tag,
                &["x", "weight", "bias", "cos", "sin", "positions", "out"],
                b"i",
                json!({"width":width,"heads":heads,"eps":1e-5,"round_normalized_before_weight":true}),
            )
        };
        let linear = |width, outputs| {
            Contract::new(
                format!("linear_{width}_{outputs}"),
                &["x", "w", "out"],
                b"i",
                json!({"width":width,"outputs":outputs,"output_dtype":"torch.bfloat16"}),
            )
        };
        let rotary = |heads, pairs| {
            Contract::new(
                format!("rope_h{heads}_p{pairs}"),
                &["src", "cos", "sin", "positions", "out"],
                b"i",
                json!({"heads":heads,"head_dim":128,"active_pairs":pairs,"pair_stride":64}),
            )
        };
        let mut attention = |sliding: bool| -> Result<Attention<K>> {
            let fmt = if sliding {
                formats.sliding()
            } else {
                formats.full
            };
            let mut geometry = json!({"kv_heads":kv_heads,"head_dim":128,"kv_format":fmt.label(),
                "record_bytes":fmt.record_bytes(kv_heads,128)});
            let pack = bind(Contract::new(
                rank(&format!("pack_{}", fmt.program_tag())),
                &["k", "v", "slots", "cache"],
                b"i",
                geometry.clone(),
            ))?;
            geometry["heads"] = json!(heads);
            geometry["page_rows"] = json!(PAGE_ROWS);
            geometry["max_rows"] = json!(capacity);
            geometry["window"] = json!(if sliding { 256 } else { 0 });
            let (attend, pairs) = if sliding {
                geometry["runtime_ring_stride"] = json!(true);
                (
                    Contract::new(
                        rank(&format!("swa_{}", fmt.program_tag())),
                        &[
                            "q",
                            "step",
                            "ring",
                            "positions",
                            "ring_slots",
                            "first",
                            "out",
                        ],
                        b"ii",
                        geometry,
                    ),
                    64,
                )
            } else {
                geometry["max_splits"] = json!(32);
                geometry["split_row_capacity"] = json!(capacity.max(32));
                (
                    Contract::new(
                        rank(&format!("full_{}", fmt.program_tag())),
                        &["q", "cache", "positions", "pages", "out", "scratch"],
                        b"iii",
                        geometry,
                    ),
                    32,
                )
            };
            Ok(Attention {
                q_rotary: bind(rotary(heads, pairs))?,
                k_rotary: bind(rotary(kv_heads, pairs))?,
                pack,
                attend: bind(attend)?,
            })
        };
        let global = attention(false)?;
        let sliding = attention(true)?;
        Ok(Self {
            global,
            sliding,
            tables: bind(Contract::new(
                "rope_tables",
                &["cos", "sin"],
                b"ifffff",
                json!({"rotary_span":128,"llama3":false}),
            ))?,
            embed: bind(Contract::new(
                rank("embed"),
                &["table", "tokens", "out"],
                b"ii",
                json!({"vocab":vocab,"width":2048}),
            ))?,
            rms: bind(norm(2048, 1))?,
            residual: bind(Contract::new(
                "residual",
                &["a", "b", "out"],
                b"i",
                json!({"width":2048}),
            ))?,
            conv_in: bind(linear(2048, 3 * channels))?,
            conv: bind(Contract::new(
                rank("conv"),
                &["proj", "weight", "history", "first", "slots", "out"],
                b"il",
                json!({"channels":channels,"taps":7,"history":"oldest_first","cache_abi":1}),
            ))?,
            output: bind(linear(channels, 2048))?,
            q: bind(linear(2048, channels))?,
            kv: bind(linear(2048, 128 * kv_heads))?,
            gate_logits: bind(linear(2048, heads))?,
            gate: bind(Contract::new(
                rank("gate"),
                &["x", "logits", "out"],
                b"i",
                json!({"heads":heads,"dim":128}),
            ))?,
            q_norm: bind(norm(128, heads))?,
            k_norm: bind(norm(128, kv_heads))?,
            ffn: bind(Contract::new(
                rank("ffn"),
                &[
                    "x", "ids", "weights", "w1", "s1", "w3", "s3", "w2", "s2", "out", "scratch",
                ],
                b"i",
                json!({"hidden":2048,"experts":1,"top_k":1,"intermediate":7680,"tp":world,"slice":7680/world,"route":"stream",
                    "weights":"nvfp4","activations":"a4","activation":"silu_bf16_product","scale_convention":"multiplier",
                    "arithmetic_routes":[{"end_rows":capacity,"route_id":0}]}),
            ))?,
            head: bind(linear(2048, vocab))?,
        })
    }
}

impl<'a> RankPrograms<BoundProgram<'a>> {
    pub fn load(
        programs: &Programs<'a>,
        world: usize,
        formats: KvFormats,
        rows: usize,
        max_context: usize,
    ) -> Result<(Self, usize)> {
        programs.capacities().require_context("lfm3", max_context)?;
        let metadata = programs.family_metadata("lfm3")?;
        let (prefill, decode) = capacities(metadata)?;
        let capacity = prefill.max(decode);
        ensure!(
            rows > 0 && rows <= capacity,
            "requested LFM3 row capacity exceeds the export"
        );
        let mut scratch_bytes = 0;
        let rank = Self::resolve(world, formats, capacity, |contract| {
            let spec = programs.spec(&contract.name)?;
            contract.validate(spec, rows)?;
            scratch_bytes = scratch_bytes.max(contract.scratch(spec)?);
            programs.bound(&contract.name, contract.pointers)
        })?;
        Ok((rank, scratch_bytes))
    }
}

pub fn capacities(metadata: &Value) -> Result<(usize, usize)> {
    let compiled = |field: &str| -> Result<usize> {
        usize::try_from(
            metadata[field]
                .as_u64()
                .with_context(|| format!("missing LFM3 {field}"))?,
        )
        .map_err(Into::into)
    };
    let rows = compiled("prefill_rows")?;
    let heads = compiled("decode_rows")?;
    ensure!(
        heads > 0 && rows >= heads,
        "invalid LFM3 native row capacities"
    );
    Ok((rows, heads))
}

pub struct Inventory {
    pub rows: usize,
    pub head_rows: usize,
    pub scratch_bytes: usize,
    pub programs: crate::placement::ProgramSet,
}

/// Offline selection uses the same pointer, scalar, capacity and scratch checks as the device binder.
pub fn inventory(manifest: &Value, world: usize, formats: KvFormats) -> Result<Inventory> {
    use crate::placement::inventory::ProgramEntry;
    use std::collections::BTreeMap;
    validate_package(manifest)?;
    let (rows, heads) = capacities(&manifest["families"]["lfm3"])?;
    let mut entries = BTreeMap::new();
    for e in manifest["programs"]
        .as_array()
        .context("missing LFM3 program list")?
    {
        let name = e["name"].as_str().context("missing program name")?;
        if name.starts_with("lfm3_") {
            ensure!(
                entries
                    .insert(name, ProgramEntry::from_manifest(e)?)
                    .is_none(),
                "duplicate {name}"
            );
        }
    }
    let mut selected = BTreeMap::new();
    RankPrograms::resolve(world, formats, rows, |contract| {
        let entry = entries
            .get(contract.name.as_str())
            .with_context(|| format!("missing native program {}", contract.name))?;
        contract.validate(&entry.spec, rows)?;
        selected.insert(contract.name.clone(), contract.scratch(&entry.spec)?);
        Ok(())
    })?;
    let scratch_bytes = selected
        .values()
        .copied()
        .max()
        .context("missing selected LFM3 programs")?;
    let programs = crate::placement::ProgramSet {
        families: vec!["lfm3".into()],
        names: selected.keys().cloned().collect(),
        scratch: selected
            .into_iter()
            .filter(|(_, bytes)| *bytes > 0)
            .map(|(name, bytes)| (name, bytes as u64))
            .collect(),
    };
    Ok(Inventory {
        rows,
        head_rows: heads,
        scratch_bytes,
        programs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_core::{GqaKvFormat, KvPrecision};
    use std::collections::HashSet;

    #[test]
    #[ignore = "requires the pinned LFM3 CPU AOT export"]
    fn generated_table_binds_all_rank_and_cache_layouts() -> Result<()> {
        let manifest: Value =
            serde_json::from_slice(&std::fs::read(std::env::var("LFM3_TEST_PROGRAMS")?)?)?;
        ensure!(
            manifest["capability"] == json!([12, 0]),
            "invalid coordinator capability"
        );
        validate_package(&manifest)?;
        let mut bad = manifest.clone();
        let residual = bad["programs"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .find(|e| e["name"] == "lfm3_residual")
            .unwrap();
        residual["pointers"][2]["dtype"] = json!("float32");
        ensure!(
            validate_package(&bad).is_err(),
            "accepted F32 output into BF16 residual arena"
        );
        let entries = manifest["programs"]
            .as_array()
            .context("missing program table")?;
        let cap = manifest["capacities"]["prefill_rows"].as_u64().unwrap() as usize;
        let mut covered = HashSet::new();
        for world in [1, 2] {
            for full in ["bf16", "fp8", "i8", "i8:i4", "i4"] {
                for window in [KvPrecision::Bf16, KvPrecision::Fp8, KvPrecision::I8] {
                    let formats =
                        KvFormats::resolve(Some(full.parse::<GqaKvFormat>()?), Some(window))?;
                    RankPrograms::resolve(world, formats, cap, |c| {
                        let e = entries
                            .iter()
                            .find(|e| e["name"] == c.name)
                            .with_context(|| c.name.clone())?;
                        let entry = crate::placement::inventory::ProgramEntry::from_manifest(e)?;
                        c.validate(&entry.spec, cap)?;
                        covered.insert(c.name);
                        Ok(())
                    })?;
                }
            }
        }
        ensure!(
            covered.len()
                == entries
                    .iter()
                    .filter(|e| e["name"].as_str().unwrap().starts_with("lfm3_"))
                    .count(),
            "unbound LFM3 exports"
        );
        Ok(())
    }
}
