//! Physical tensor slices to mount in each RTX rank's immutable target arena.
use super::ModelWeights;
use crate::{
    plan::{format::split_stem, Checkpoint},
    serving_capacity::WeightArenaLayout,
};
use anyhow::{ensure, Context, Result};
use std::{collections::BTreeMap, ops::Range};

/// Columns are bytes within a checkpoint row (including packed nibbles).
#[derive(Debug, Clone)]
pub struct SourceSlice {
    pub rows: Range<usize>,
    pub columns: Range<usize>,
    pub stride: usize,
}

/// All spans for a tensor concatenate, in listed order, to one arena view.
pub struct RankWeights {
    /// For each arena view, checkpoint sources in byte landing order. W4A4
    /// packs E4M3 scales, weight_scale_2 and input_scale into a single view.
    pub sources: BTreeMap<String, Vec<String>>,
    pub slices: BTreeMap<String, Vec<SourceSlice>>,
    pub arena: WeightArenaLayout,
}

impl ModelWeights {
    pub fn rank_weights(
        &self,
        checkpoint: &Checkpoint,
        rank: usize,
        world: usize,
    ) -> Result<RankWeights> {
        ensure!(
            matches!(world, 1 | 2) && rank < world,
            "LFM3 needs one or two RTX ranks"
        );
        // A role inventory may know names without reading the actual headers.
        ensure!(
            checkpoint.tensors.len() == checkpoint.tensor_names().count()
                && checkpoint.missing_shards.is_empty(),
            "LFM3 residency requires all target headers"
        );
        let mut slices = BTreeMap::new();
        let mut extents = BTreeMap::new();
        let part = |n: usize| -> Result<Range<usize>> {
            ensure!(
                n % world == 0,
                "LFM3 cannot split {n} evenly over {world} ranks"
            );
            Ok(rank * (n / world)..(rank + 1) * (n / world))
        };
        for tensor in &checkpoint.tensors {
            let meta = &tensor.meta;
            let (stem, suffix) = split_stem(&meta.name);
            ensure!(
                self.modules.contains_key(stem),
                "unvalidated LFM3 operand {stem}"
            );
            let bytes = usize::try_from(meta.byte_length)?;
            let rows = if meta.shape.len() < 2 {
                1
            } else {
                meta.shape[0]
            };
            ensure!(
                rows > 0 && bytes % rows == 0,
                "{}: invalid row size",
                meta.name
            );
            let stride = bytes / rows;
            let mut spans = vec![SourceSlice {
                rows: 0..rows,
                columns: 0..stride,
                stride,
            }];
            if world > 1 && !matches!(suffix, "weight_scale_2" | "input_scale") {
                // Keep per-matrix activation and outer weight scalars replicated.
                // Norm weights apply independently to every rank's complete heads.
                if stem.ends_with(".conv.in_proj") {
                    // Checkpoint order B | C | x. Each rank needs its channels in all three planes.
                    ensure!(
                        rows % 3 == 0,
                        "{}: invalid convolution projection",
                        meta.name
                    );
                    let channels = rows / 3;
                    let local = part(channels)?;
                    spans = (0..3)
                        .map(|plane| SourceSlice {
                            rows: plane * channels + local.start..plane * channels + local.end,
                            columns: 0..stride,
                            stride,
                        })
                        .collect();
                } else if stem.ends_with(".feed_forward.w2")
                    || stem.ends_with(".conv.out_proj")
                    || stem.ends_with(".self_attn.o_proj")
                {
                    // Row-parallel output/down projections; all ranks share each
                    // output row. Slice packed weights and scale grids along K.
                    spans[0].columns = part(stride)?;
                } else if stem == "model.embed_tokens"
                    || stem.ends_with(".conv.conv")
                    || stem.ends_with(".feed_forward.w1")
                    || stem.ends_with(".feed_forward.w3")
                    || stem.ends_with(".self_attn.q_proj")
                    || stem.ends_with(".self_attn.k_proj")
                    || stem.ends_with(".self_attn.v_proj")
                    || stem.ends_with(".self_attn.gate_proj")
                {
                    spans[0].rows = part(rows)?;
                }
            }
            let extent = spans
                .iter()
                .try_fold(0usize, |n, span| {
                    n.checked_add(span.rows.len().checked_mul(span.columns.len())?)
                })
                .context("LFM3 arena extent overflow")?;
            extents.insert(meta.name.clone(), extent);
            slices.insert(meta.name.clone(), spans);
        }
        let mut sources = BTreeMap::new();
        let mut requests = Vec::new();
        let mut consumed = 0usize;
        for (name, &extent) in &extents {
            let (stem, suffix) = split_stem(name);
            if matches!(suffix, "weight_scale_2" | "input_scale") {
                continue;
            }
            if suffix == "weight"
                && (stem.ends_with(".self_attn.k_proj")
                    || stem.ends_with(".self_attn.v_proj")
                    || stem.ends_with(".self_attn.gate_proj"))
            {
                // Packed into the sibling self_attn.qkvg_proj.weight view below.
                continue;
            }
            if suffix == "weight" {
                if let Some(prefix) = stem.strip_suffix(".self_attn.q_proj") {
                    let fused = format!("{prefix}.self_attn.qkvg_proj.weight");
                    let mut members = Vec::with_capacity(4);
                    let mut bytes = 0usize;
                    for proj in ["q_proj", "k_proj", "v_proj", "gate_proj"] {
                        let member = format!("{prefix}.self_attn.{proj}.weight");
                        let member_extent = *extents
                            .get(&member)
                            .with_context(|| format!("missing LFM3 QKVG member {member}"))?;
                        bytes = bytes
                            .checked_add(member_extent)
                            .context("LFM3 QKVG arena extent overflow")?;
                        members.push(member);
                    }
                    consumed += members.len();
                    sources.insert(fused.clone(), members);
                    requests.push((fused, bytes));
                    continue;
                }
            }
            let mut members = vec![name.clone()];
            let mut bytes = extent;
            if suffix == "weight_scale" {
                for scalar in ["weight_scale_2", "input_scale"] {
                    let tail = format!("{stem}.{scalar}");
                    ensure!(
                        extents.get(&tail) == Some(&4),
                        "{tail}: expected one F32 value"
                    );
                    members.push(tail);
                }
                bytes = bytes.checked_add(8).context("LFM3 scalar tail overflow")?;
            }
            consumed += members.len();
            sources.insert(name.clone(), members);
            requests.push((name.clone(), bytes));
        }
        ensure!(
            consumed == extents.len(),
            "LFM3 packed arena views left {} checkpoint tensors unmounted",
            extents.len().saturating_sub(consumed)
        );
        let arena = WeightArenaLayout::new(format!("lfm3/target/rtx{rank}"), requests)?;
        Ok(RankWeights {
            sources,
            slices,
            arena,
        })
    }
}
