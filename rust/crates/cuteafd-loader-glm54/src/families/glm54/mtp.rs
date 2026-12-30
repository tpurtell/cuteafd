//! Explicit checkpoint staging for the built-in drafter. The target and DFlash2 never open it.
use super::{
    catalog,
    dense::{exact_share, INDEX_KW, KV_B},
    Catalog, Operand, Role, Stored,
};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_placement::{
    formats::fitq2::resident_accounting, serving_capacity::WeightArenaLayout,
};
use cuteafd_loader_placement::{
    formats::{
        fitq2::{
            plan_dense_projection, plan_routed_layer_staging_ep, DenseProjectionStaging,
            ExactTensorStaging, ExpertTileOrder, PhysicalPart, RoutedLayerStaging,
        },
        trellis_core::CoreSplit,
    },
    placement::AttentionPlacement,
    plan::checkpoint::CheckpointView,
};

/// Source descriptors for one RTX rank. Exact parts are whole source records, before KV absorption
/// and indexer fusion. The token embedding and output head belong to the target.
#[derive(Debug, Clone)]
pub struct MtpStaging {
    pub arena: WeightArenaLayout,
    pub host_bytes: u64,
    pub snapshot: std::path::PathBuf,
    pub layer: usize,
    pub exact: Vec<ExactTensorStaging>,
    pub dense: Vec<DenseProjectionStaging>,
    pub experts: RoutedLayerStaging,
}

/// The private predictor reuses the target projection bank and scratch. An
/// executing target layer with the same operand, shape, split and codebook
/// proves that Projections::load bound the corresponding key on every rank.
/// IndexKw is a single joined BF16 matrix, unlike an encoded key projection.
fn check_projections(catalog: &Catalog) -> Result<()> {
    let cfg = &catalog.cfg;
    let draft = cfg.layers;
    let bf16 = Stored::Exact(cuteafd_core::DType::Bf16);
    for op in [Operand::IndexK, Operand::KvB, Operand::DraftInput] {
        ensure!(catalog.layer(draft, op)?.stored == bf16,
            "native MTP layer {draft} requires exact BF16 {op:?}");
    }
    for op in [Operand::QA, Operand::QB, Operand::KvA, Operand::O,
        Operand::IndexK, Operand::IndexQ, Operand::Gate, Operand::Up, Operand::Down] {
        let tensor = catalog.layer(draft, op)?;
        let bound = (0..cfg.layers).any(|layer| {
            if matches!(op, Operand::Gate | Operand::Up | Operand::Down) && !cfg.is_moe(layer) {
                return false;
            }
            if matches!(op, Operand::IndexK | Operand::IndexQ) && !cfg.indexer[layer] {
                return false;
            }
            catalog.layer(layer, op).is_ok_and(|target|
                target.stored == tensor.stored && target.shape == tensor.shape)
        });
        ensure!(bound, "native MTP layer {draft} {op:?} {:?} has no matching target projection and scratch", tensor.stored);
    }
    Ok(())
}

impl MtpStaging {
    pub fn open(
        view: &CheckpointView,
        rank: usize,
        cards: usize,
        order: ExpertTileOrder,
    ) -> Result<Self> {
        ensure!(
            matches!(cards, 1 | 2) && rank < cards,
            "invalid GLM-5.4 MTP rank {rank} of {cards}"
        );
        let catalog = Catalog::open(view)?;
        ensure!(
            catalog.cfg.mtp_layers == 1,
            "GLM-5.4 needs one native MTP layer"
        );
        check_projections(&catalog)?;
        // The checkpoint numbers the drafter after 78 physical layers, before loop expansion.
        let layer = catalog.cfg.layers;
        let manifest = view.fitq2().context("missing GLM-5.4 FITQ manifest")?;
        let mut exact = Vec::new();
        let mut dense = Vec::new();
        for (name, tensor) in &catalog.tensors {
            let Role::Layer { layer: id, operand } = tensor.role else { continue };
            if id != layer { continue; }
            // Fusion runs before TP2 broadcast. Only the lead rank applies the final norm.
            if rank != 0 && matches!(operand, Operand::DraftInput | Operand::DraftEmbeddingNorm
                | Operand::DraftHiddenNorm | Operand::DraftHeadNorm) {
                continue;
            }
            let record = &manifest.records[name];
            match &tensor.stored {
                Stored::Exact(dtype) => exact.push(ExactTensorStaging {
                    record_name: name.clone(),
                    layer: record.layer,
                    role: record.role.clone(),
                    dtype: dtype.clone(),
                    shape: tensor.shape.clone(),
                    part: PhysicalPart::from_record(record, "data")?,
                }),
                Stored::Fitq { .. } => {
                    let stem = name.strip_suffix(".weight").with_context(|| name.clone())?;
                    let split = catalog::core_split(stem, AttentionPlacement::Context)
                        .with_context(|| format!("no dense MTP split for {name}"))?;
                    let (side, rank, world) = match split {
                        CoreSplit::Whole => (TrellisSide::Output, 0, 1),
                        CoreSplit::Input if cards > 1 => (TrellisSide::Input, rank, cards),
                        _ => (TrellisSide::Output, rank, cards),
                    };
                    dense.push(plan_dense_projection(
                        manifest, name, side, rank, world, None,
                    )?);
                }
                Stored::Int8Row => anyhow::bail!("{name}: row embeddings belong to the target"),
                Stored::Decoded { .. } | Stored::Plain8Rot64 | Stored::NativeVisionFq6 { .. } | Stored::Fp8 => anyhow::bail!("{name}: unsupported native MTP representation"),
            }
        }
        let experts = plan_routed_layer_staging_ep(
            view,
            &catalog::routed_prefix(layer),
            cards,
            rank,
            1,
            0,
            false,
            true,
            order,
        )?;
        let cfg = &catalog.cfg;
        let mut regions = dense
            .iter()
            .flat_map(DenseProjectionStaging::arena_regions)
            .collect::<Vec<_>>();
        for part in &exact {
            let name = &part.record_name;
            let tensor = catalog.get(name)?;
            let Role::Layer { operand, .. } = tensor.role else {
                anyhow::bail!("unexpected MTP record {name}")
            };
            let shape = exact_share(name, tensor, rank, cards)?.context("missing MTP rank")?;
            let element = if part.dtype == cuteafd_core::DType::F32 {
                4
            } else {
                2
            };
            match operand {
                Operand::KvB => {
                    for (half, dim) in KV_B.into_iter().zip([cfg.qk_nope_head_dim, cfg.v_head_dim])
                    {
                        regions.push((
                            format!("{name}.{half}"),
                            cfg.heads / cards * dim * cfg.kv_lora_rank * element,
                        ));
                    }
                }
                Operand::IndexK => {
                    let prefix = name
                        .strip_suffix("wk.weight")
                        .context("invalid MTP index key")?;
                    regions.push((
                        format!("{prefix}{INDEX_KW}"),
                        (cfg.index_head_dim + cfg.index_heads) * cfg.hidden * element,
                    ));
                }
                Operand::IndexWeights => {}
                Operand::O | Operand::Down if cards > 1 => {
                    anyhow::bail!("{name}: TP2 requires encoded input splits")
                }
                _ => regions.push((name.clone(), shape.iter().product::<usize>() * element)),
            }
        }
        regions.extend(experts.arena_regions.iter().cloned());
        let arena = WeightArenaLayout::new(format!("glm54/mtp/{rank}"), regions)?;
        // Stream exact fills, dense matrices and routed projections sequentially.
        let fitq = resident_accounting(&[], &dense, &[&experts])?;
        let host_bytes = fitq
            .peak_transient_staging_bytes
            .max((EXACT_WINDOW + cfg.qk_nope_head_dim * cfg.kv_lora_rank * 2) as u64);
        Ok(Self {
            arena,
            host_bytes,
            snapshot: view.snapshot().to_owned(),
            layer,
            exact,
            dense,
            experts,
        })
    }
}

/// The read window held while a single KV head is transposed.
pub const EXACT_WINDOW: usize = 16 << 20;
