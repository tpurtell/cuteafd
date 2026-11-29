//! Header-derived ordinary target weight plan. A group is an independent
//! matrix, not a dense projection across all attention heads.
use super::{
    Ernie55FlashConfig,
    weights::{self, Share, Storage},
};
use crate::{
    formats::{
        dense_trellis::TrellisSide,
        native_attention::NativeLayout,
        trellis_core::{CoreProjection, CoreSplit, CoreWeightLayout},
    },
    plan::checkpoint::Checkpoint,
    serving_capacity::WeightArenaLayout,
};
use anyhow::{Context, Result, ensure};
use cuteafd_core::DType;
use std::{collections::BTreeMap, ops::Range};

#[derive(Debug, Clone)]
pub struct NativeTensor {
    pub source: String,
    pub rows: Range<usize>,
    /// Byte columns within a stored row (a vector is one row).
    pub cols: Range<usize>,
}
impl NativeTensor {
    pub fn bytes(&self) -> usize {
        self.rows.len() * self.cols.len()
    }
}

#[derive(Debug, Clone)]
pub enum LinearStorage {
    Bf16(NativeTensor),
    Fp8 {
        source: String,
        layout: NativeLayout,
    },
    Trellis(CoreWeightLayout),
}

#[derive(Debug, Clone)]
pub struct Linear {
    pub shape: [usize; 2],
    pub logical_outputs: usize,
    pub partial: bool,
    pub storage: LinearStorage,
}

#[derive(Debug)]
pub struct TargetWeightPlan {
    pub rank: usize,
    pub ranks: usize,
    pub linears: BTreeMap<String, Linear>,
    pub tensors: BTreeMap<String, NativeTensor>,
    /// E2 ABI packs three separately published F32 alpha scalars.
    pub mhc_scales: BTreeMap<String, [NativeTensor; 3]>,
    /// Whole-owned native BF16 source, packed once into UK and UV.
    pub absorbed: BTreeMap<String, NativeTensor>,
    pub arena: WeightArenaLayout,
}

fn local_axis(
    cfg: &Ernie55FlashConfig,
    name: &str,
    rank: usize,
    ranks: usize,
) -> Option<(CoreSplit, usize, usize)> {
    match weights::share(cfg, name, ranks) {
        Share::Optional => None,
        Share::Owner(owner) => (rank == owner).then_some((CoreSplit::Whole, 0, 1)),
        Share::Entry => (rank == 0).then_some((CoreSplit::Whole, 0, 1)),
        Share::Replicated => Some((CoreSplit::Whole, 0, 1)),
        Share::Split => Some((
            if weights::core_split(crate::plan::format::split_stem(name).0) == CoreSplit::Input {
                CoreSplit::Input
            } else {
                CoreSplit::Output
            },
            rank,
            ranks,
        )),
    }
}

fn rect(
    name: &str,
    shape: &[usize],
    width: usize,
    split: CoreSplit,
    rank: usize,
    ranks: usize,
) -> Result<NativeTensor> {
    let n = if shape.len() == 2 { shape[0] } else { 1 };
    let k = shape.iter().product::<usize>() / n;
    let (rows, cols) = match split {
        CoreSplit::Whole => (0..n, 0..k * width),
        CoreSplit::Output if shape.len() == 2 => {
            ensure!(n % ranks == 0, "{name}: indivisible rows");
            (rank * n / ranks..(rank + 1) * n / ranks, 0..k * width)
        }
        _ => {
            ensure!(k % ranks == 0, "{name}: indivisible columns");
            (
                0..n,
                rank * k / ranks * width..(rank + 1) * k / ranks * width,
            )
        }
    };
    Ok(NativeTensor {
        source: name.into(),
        rows,
        cols,
    })
}

impl TargetWeightPlan {
    pub fn read(
        cfg: &Ernie55FlashConfig,
        checkpoint: &Checkpoint,
        rank: usize,
        ranks: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2) && rank < ranks,
            "ERNIE coordinator rank"
        );
        let contract = weights::contract(cfg);
        let mut expected: BTreeMap<String, Vec<usize>> = contract
            .iter()
            .filter(|(n, e)| !n.starts_with(weights::MTP_PREFIX) && e.shape.len() == 2)
            .map(|(n, e)| {
                (
                    format!("{}.weight", n.strip_suffix(".weight").unwrap_or(n)),
                    e.shape.clone(),
                )
            })
            .collect();
        for a in contract
            .keys()
            .filter(|n| !n.starts_with(weights::MTP_PREFIX))
            .filter_map(|n| n.strip_suffix(".linear_o_group_proj"))
        {
            for (stem, shape) in weights::o_group_stems(cfg, a) {
                expected.insert(format!("{stem}.weight"), shape.to_vec());
            }
        }
        let core = crate::formats::trellis_core::read_projections(
            checkpoint,
            &expected,
            |name| !name.contains(".experts.") && !name.starts_with(weights::MTP_PREFIX),
            weights::core_contract,
        )?;
        checkpoint.validate_fp8_roles_where(
            "ERNIE target",
            |n| !n.starts_with(weights::MTP_PREFIX),
            weights::fp8_role,
        )?;
        let mut linears = BTreeMap::new();
        let mut tensors = BTreeMap::new();
        let mut add_core =
            |stem: &str, p: &CoreProjection, ownership: (CoreSplit, usize, usize)| -> Result<()> {
                let (split, part, parts) = ownership;
                let partial = split == CoreSplit::Input;
                let layout = CoreWeightLayout::new(
                    p,
                    if partial {
                        TrellisSide::Input
                    } else {
                        TrellisSide::Output
                    },
                    part,
                    parts,
                )?;
                let logical_outputs = if split == CoreSplit::Output {
                    p.shape[0] / parts
                } else {
                    p.shape[0]
                };
                linears.insert(
                    stem.into(),
                    Linear {
                        shape: layout.shape,
                        logical_outputs,
                        partial,
                        storage: LinearStorage::Trellis(layout),
                    },
                );
                Ok(())
            };
        for (stem, p) in &core {
            if let Some(axis) = local_axis(cfg, &format!("{stem}.trellis"), rank, ranks) {
                add_core(stem, p, axis)?;
            }
        }
        for (name, entry) in contract {
            if name.starts_with(weights::MTP_PREFIX) {
                continue;
            }
            let stem = name.strip_suffix(".weight").unwrap_or(&name);
            if core.contains_key(stem) {
                continue;
            }
            if let Some(attn) = stem.strip_suffix(".linear_o_group_proj") {
                let groups = weights::o_group_stems(cfg, attn);
                if groups.iter().all(|(s, _)| core.contains_key(s)) {
                    continue;
                }
                ensure!(
                    groups.iter().all(|(s, _)| !core.contains_key(s)),
                    "{stem}: mixed grouped storage"
                );
                validate_header(checkpoint, &name, &entry)?;
                for (g, (group, shape)) in groups.into_iter().enumerate() {
                    if g * ranks / cfg.o_groups != rank {
                        continue;
                    }
                    let linear = native_linear(
                        checkpoint,
                        &name,
                        shape,
                        CoreSplit::Output,
                        g,
                        cfg.o_groups,
                        shape[0],
                    )?;
                    linears.insert(group, linear);
                }
                continue;
            }
            let Some((split, part, parts)) = local_axis(cfg, &name, rank, ranks) else {
                continue;
            };
            validate_header(checkpoint, &name, &entry)?;
            if entry.shape.len() == 2 && weights::core_contract(stem).is_some() {
                let [n, k] = [entry.shape[0], entry.shape[1]];
                let shape = match split {
                    CoreSplit::Output => [n / parts, k],
                    CoreSplit::Input => [n, k / parts],
                    CoreSplit::Whole => [n, k],
                };
                linears.insert(
                    stem.into(),
                    native_linear(checkpoint, &name, shape, split, part, parts, shape[0])?,
                );
            } else {
                let width = if entry.storage == Storage::Bf16 { 2 } else { 4 };
                tensors.insert(
                    name.clone(),
                    rect(&name, &entry.shape, width, split, part, parts)?,
                );
            }
        }
        let mut mhc_scales = BTreeMap::new();
        for layer in 0..cfg.layers {
            for tag in ["self_attention_hyper_connection", "mlp_hyper_connection"] {
                let stem = format!("model.layers.{layer}.{tag}");
                let mut scales = Vec::new();
                for alpha in ["alpha_pre", "alpha_post", "alpha_res"] {
                    scales.push(
                        tensors
                            .remove(&format!("{stem}.{alpha}"))
                            .context("ERNIE mHC alpha missing")?,
                    );
                }
                let scales: [NativeTensor; 3] = scales
                    .try_into()
                    .map_err(|_| anyhow::anyhow!("ERNIE mHC alpha count"))?;
                ensure!(
                    scales.iter().all(|t| t.bytes() == 4),
                    "ERNIE mHC alpha geometry"
                );
                mhc_scales.insert(format!("{stem}.scale"), scales);
            }
        }
        let mut absorbed = BTreeMap::new();
        for layer in cfg.mla_layers() {
            let stem = format!("model.layers.{layer}.self_attn.kv_b_proj");
            if let Some(tensor) = tensors.remove(&format!("{stem}.weight")) {
                ensure!(
                    tensor.bytes()
                        == cfg.mla_heads
                            * (cfg.mla_qk_nope_dim + cfg.mla_v_head_dim)
                            * cfg.mla_kv_lora_rank
                            * 2,
                    "ERNIE native KV-B extent"
                );
                absorbed.insert(stem, tensor);
            }
        }
        let mut members = Vec::new();
        for stem in absorbed.keys() {
            members.push((
                format!("{stem}.uk"),
                cfg.mla_heads * cfg.mla_kv_lora_rank * cfg.mla_qk_nope_dim * 2,
            ));
            members.push((
                format!("{stem}.uv"),
                cfg.mla_heads * cfg.mla_v_head_dim * cfg.mla_kv_lora_rank * 2,
            ));
        }
        members.extend(mhc_scales.keys().map(|n| (n.clone(), 12)));
        for (name, tensor) in &tensors {
            members.push((name.clone(), tensor.bytes()));
        }
        for (stem, linear) in &linears {
            match &linear.storage {
                LinearStorage::Bf16(tensor) => {
                    members.push((format!("{stem}.weight"), tensor.bytes()))
                }
                LinearStorage::Fp8 { layout, .. } => {
                    let ext = layout.allocation_extents()?;
                    members.push((format!("{stem}.payload"), usize::try_from(ext[0])?));
                    members.push((format!("{stem}.scales"), usize::try_from(ext[1])?));
                }
                LinearStorage::Trellis(layout) => members.extend(layout.arena_tensors(stem)?),
            }
        }
        let arena = WeightArenaLayout::new(format!("ernie55_flash.target.rank{rank}"), members)?;
        Ok(Self {
            rank,
            ranks,
            linears,
            tensors,
            mhc_scales,
            absorbed,
            arena,
        })
    }
}

fn validate_header(checkpoint: &Checkpoint, name: &str, entry: &weights::Entry) -> Result<()> {
    let h = checkpoint
        .header(name)
        .with_context(|| format!("missing target header {name}"))?;
    let dtype = if entry.storage == Storage::Bf16 {
        DType::Bf16
    } else {
        DType::F32
    };
    ensure!(
        h.dtype == dtype && h.shape == entry.shape,
        "{name}: target dtype/shape mismatch {:?} {:?}",
        h.dtype,
        h.shape
    );
    Ok(())
}

fn native_linear(
    checkpoint: &Checkpoint,
    source: &str,
    mut shape: [usize; 2],
    split: CoreSplit,
    rank: usize,
    ranks: usize,
    logical_outputs: usize,
) -> Result<Linear> {
    let h = checkpoint.header(source).context("native source header")?;
    let fp8 = checkpoint.converts_to_fp8(source);
    let storage = if fp8 {
        let stored = weights::fp8_role(source).stored_shape([h.shape[0], h.shape[1]])?;
        if split == CoreSplit::Whole {
            shape = stored;
        } else {
            ensure!(
                shape[0] % 128 == 0 && shape[1] % 128 == 0,
                "{source}: FP8 rank/group block geometry"
            );
        }
        LinearStorage::Fp8 {
            source: source.into(),
            layout: NativeLayout {
                stem: source.strip_suffix(".weight").unwrap_or(source).into(),
                shape,
                fp8,
                rank,
                ranks,
                split,
            },
        }
    } else {
        LinearStorage::Bf16(rect(source, &h.shape, 2, split, rank, ranks)?)
    };
    // Grouping is an output partition of the source, never a TP input partial.
    Ok(Linear {
        shape,
        logical_outputs,
        partial: split == CoreSplit::Input,
        storage,
    })
}
