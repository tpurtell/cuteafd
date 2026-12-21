//! Canonical HF tensor inventory and rank-local staging. FITQ record names
//! are logical names; the source shard and physical part names are opaque.
use super::Config;
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_loader_io::formats::{exl3_storage::FITQ_Q4K6, fitq2::Kind};
use cuteafd_loader_placement::{
    formats::{
        fitq2::{self, DenseProjectionStaging},
        trellis_core::CoreSplit,
    },
    plan::checkpoint::Checkpoint as Source,
    serving_capacity::WeightArenaLayout,
};
use std::{collections::BTreeMap, ops::Range, path::Path};

pub struct Checkpoint {
    pub config: Config,
    pub source: Source,
}
impl Checkpoint {
    pub fn open(snapshot: &Path) -> Result<Self> {
        let source = Source::open_complete_headers(snapshot)?;
        let config = Config::parse(&source.config)?;
        validate(&source, &config)?;
        Ok(Self { source, config })
    }
    pub fn weights(&self, rank: usize, ranks: usize) -> Result<WeightLayout> {
        WeightLayout::new(&self.source, &self.config, rank, ranks)
    }
}

pub(crate) fn inventory(c: &Config) -> BTreeMap<String, Vec<usize>> {
    let (h, i, q, k) = (
        c.hidden_size,
        c.intermediate_size,
        c.num_attention_heads * c.head_dim,
        c.num_key_value_heads * c.head_dim,
    );
    let mut shapes = BTreeMap::from([
        (
            "model.language_model.embed_tokens.weight".to_owned(),
            vec![c.vocab_size, h],
        ),
        ("model.language_model.norm.weight".into(), vec![h]),
        ("lm_head.weight".into(), vec![c.vocab_size, h]),
    ]);
    for l in 0..c.num_hidden_layers {
        let prefix = format!("model.language_model.layers.{l}");
        for norm in [
            "input",
            "post_attention",
            "pre_feedforward",
            "post_feedforward",
        ] {
            shapes.insert(format!("{prefix}.{norm}_layernorm.weight"), vec![h]);
        }
        for (stem, n, width) in [
            ("self_attn.q", q, h),
            ("self_attn.gate", q, h),
            ("self_attn.k", k, h),
            ("self_attn.v", k, h),
            ("self_attn.o", h, q),
            ("mlp.gate", i, h),
            ("mlp.up", i, h),
            ("mlp.down", h, i),
        ] {
            shapes.insert(format!("{prefix}.{stem}_proj.weight"), vec![n, width]);
        }
    }
    let v = &c.vision_config;
    let (d, f, p) = (v.hidden_size, v.intermediate_size, c.projector_hidden_size);
    for (name, n, k) in [
        ("vision_adapter.fc1", p, c.out_hidden_size),
        ("vision_adapter.fc2", p, p),
        ("vision_projection", h, p),
        (
            "vision_tower.patch_embedder.patch_embedding",
            d,
            v.patch_temporal * v.patch_size * v.patch_size * 3,
        ),
        (
            "vision_tower.patch_embedder.position_embedding_table",
            v.pos_emb_height * v.pos_emb_width,
            d,
        ),
    ] {
        shapes.insert(format!("model.{name}.weight"), vec![n, k]);
    }
    for suffix in ["weight", "bias"] {
        for stem in ["ln_pre", "ln_post"] {
            shapes.insert(format!("model.vision_tower.{stem}.{suffix}"), vec![d]);
        }
        for l in 0..v.num_hidden_layers {
            let prefix = format!("model.vision_tower.layers.{l}");
            for stem in ["norm1", "norm2"] {
                shapes.insert(format!("{prefix}.{stem}.{suffix}"), vec![d]);
            }
            for (stem, n, k) in [
                ("attn.q_proj", d, d),
                ("attn.k_proj", d, d),
                ("attn.v_proj", d, d),
                ("attn.proj", d, d),
                ("mlp.fc1", f, d),
                ("mlp.fc2", d, f),
            ] {
                shapes.insert(
                    format!("{prefix}.{stem}.{suffix}"),
                    if suffix == "bias" {
                        vec![n]
                    } else {
                        vec![n, k]
                    },
                );
            }
        }
    }
    shapes
}

pub(crate) fn split(stem: &str) -> Option<CoreSplit> {
    if !stem.starts_with("model.language_model.layers.") || !stem.ends_with("_proj") {
        return None;
    }
    Some(
        if stem.ends_with(".o_proj") || stem.ends_with(".down_proj") {
            CoreSplit::Input
        } else {
            CoreSplit::Output
        },
    )
}

pub(crate) fn validate(source: &Source, cfg: &Config) -> Result<()> {
    let mut expected = inventory(cfg);
    ensure!(
        source.missing_shards.is_empty(),
        "missing Glimmer shards: {:?}",
        source.missing_shards
    );
    if let Some(manifest) = source.view.as_ref().and_then(|v| v.fitq2()) {
        for (name, record) in &manifest.records {
            if record.kind == Kind::Signs {
                continue;
            }
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            let logical = if split(stem).is_some() {
                format!("{stem}.weight")
            } else {
                name.clone()
            };
            let shape = expected
                .remove(&logical)
                .with_context(|| format!("unexpected Glimmer FITQ tensor {name}"))?;
            ensure!(
                shape == record.shape,
                "{name}: expected {shape:?}, got {:?}",
                record.shape
            );
            if split(stem).is_some() {
                ensure!(
                    matches!(record.kind,Kind::Linear{marker,..} if marker as usize==FITQ_Q4K6),
                    "{name}: expected fq6"
                );
            } else {
                ensure!(
                    record.kind == Kind::Exact
                        && record
                            .parts
                            .get("data")
                            .is_some_and(|p| p.dtype == DType::Bf16 && p.shape == shape),
                    "{name}: expected exact BF16"
                );
            }
        }
    } else {
        for t in &source.tensors {
            let m = &t.meta;
            let shape = expected
                .remove(&m.name)
                .with_context(|| format!("unexpected Glimmer tensor {}", m.name))?;
            ensure!(
                m.shape == shape
                    && m.dtype == DType::Bf16
                    && m.byte_length == 2 * shape.iter().product::<usize>() as u64,
                "{}: expected BF16 {shape:?}, got {:?} {:?}",
                m.name,
                m.dtype,
                m.shape
            );
        }
    }
    ensure!(
        expected.is_empty(),
        "missing Glimmer tensor {:?}",
        expected.keys().next()
    );
    Ok(())
}

/// One strided copy out of a native BF16 tensor. Columns and stride are bytes.
#[derive(Debug, Clone)]
pub struct SourceSlice {
    pub tensor_name: String,
    pub rows: Range<usize>,
    pub columns: Range<usize>,
    pub stride: usize,
}
pub struct WeightLayout {
    pub arena: WeightArenaLayout,
    pub slices: BTreeMap<String, SourceSlice>,
    pub dense: Vec<DenseProjectionStaging>,
    /// Independent tower on rank zero. Skip mounting it when vision is disabled.
    pub vision: Option<WeightArenaLayout>,
    pub vision_slices: BTreeMap<String, SourceSlice>,
}
impl WeightLayout {
    pub(crate) fn new(source: &Source, cfg: &Config, rank: usize, ranks: usize) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2) && rank < ranks,
            "Glimmer requires TP1 or TP2"
        );
        let expected = inventory(cfg);
        let fitq = source.view.as_ref().filter(|view| view.fitq2().is_some());
        let dense = match fitq {
            Some(view) => fitq2::plan_dense_staging(view, &expected, rank, ranks, split)?,
            None => vec![],
        };
        let mut extents = dense
            .iter()
            .flat_map(|p| p.arena_regions())
            .collect::<Vec<_>>();
        let mut tower = Vec::new();
        let mut slices = BTreeMap::new();
        let mut vision_slices = BTreeMap::new();
        for (name, shape) in expected {
            let stem = name.strip_suffix(".weight").unwrap_or(&name);
            let vision = name.starts_with("model.vision_");
            if vision && rank != 0 || fitq.is_some() && split(stem).is_some() {
                continue;
            }
            let rows = if shape.len() == 2 { shape[0] } else { 1 };
            let stride = 2 * shape.last().unwrap();
            let tensor_name = if let Some(view) = fitq {
                view.fitq2().unwrap().records[&name].parts["data"]
                    .name
                    .clone()
            } else {
                name.clone()
            };
            let mut span = SourceSlice {
                tensor_name,
                rows: 0..rows,
                columns: 0..stride,
                stride,
            };
            let part = |n| rank * (n / ranks)..(rank + 1) * (n / ranks);
            match split(stem) {
                Some(CoreSplit::Input) => span.columns = part(stride),
                Some(CoreSplit::Output) => span.rows = part(rows),
                _ if stem == "lm_head" => span.rows = part(rows),
                _ => {}
            }
            let extent = (name.clone(), span.rows.len() * span.columns.len());
            if vision {
                tower.push(extent);
                vision_slices.insert(name, span);
            } else {
                extents.push(extent);
                slices.insert(name, span);
            }
        }
        let arena = WeightArenaLayout::new(format!("muse_glimmer/target/rtx{rank}"), extents)?;
        let vision = (!tower.is_empty())
            .then(|| WeightArenaLayout::new("muse_glimmer/vision", tower))
            .transpose()?;
        Ok(Self {
            arena,
            slices,
            dense,
            vision,
            vision_slices,
        })
    }
}
