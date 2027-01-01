//! Immutable metadata shared by the packed mount and push binders.
use super::{ExpertTileOrder, Fitq2RoutedAbi, LayerWideFacts, RoutedMount};
use crate::{V41Exl3Layer, V41Exl3Residency, V41Exl3ResidentBuffer};
use anyhow::{ensure, Context, Result};
use cuteafd_loader_io::Exl3Codebook;

impl<'a> RoutedMount<'a> {
    pub fn tile_order(self) -> ExpertTileOrder {
        self.0.tile_order
    }
    pub fn is_spark(self) -> bool {
        self.0.spark
    }
    pub fn global_intermediate(self) -> usize {
        self.0.global_intermediate
    }
    pub fn layer_wide(self) -> Option<&'a LayerWideFacts> {
        self.0.layer_wide.as_ref()
    }
    pub fn ragged_map(self) -> Option<&'a [i32]> {
        self.0.ragged_map.as_deref()
    }

    /// Materialize the host description of the staged bytes. The caller checks
    /// layer identity and the target program before binding any device views.
    pub fn slot_layout(self, layer: V41Exl3Layer) -> Result<V41Exl3Residency> {
        let plan = self.0;
        let mut buffers = plan
            .arena_regions
            .iter()
            .map(|(name, bytes)| V41Exl3ResidentBuffer {
                name: name.clone(),
                bytes: *bytes,
                initial_words: Vec::new(),
            })
            .collect::<Vec<_>>();
        self.initial_words(|name, words| {
            let buffer = buffers
                .iter_mut()
                .find(|buffer| buffer.name == name)
                .with_context(|| format!("missing FITQ 2.0 region {name}"))?;
            ensure!(
                std::mem::size_of_val(words) <= buffer.bytes,
                "oversized FITQ 2.0 header {name}"
            );
            buffer.initial_words.extend_from_slice(words);
            Ok(())
        })?;

        Ok(V41Exl3Residency {
            layer,
            world: plan.world,
            rank: plan.rank,
            ep_groups: plan.ep_groups.max(1),
            ep_rank: plan.ep_rank,
            total_experts: plan.total_experts,
            codebook: Exl3Codebook::FitqF32,
            ergo_unit_major: false,
            ergo_spark_grouped: false,
            fitq2_abi: Fitq2RoutedAbi::Slots,
            partial_residency: plan.is_partial_residency(),
            resident_bitset: plan.is_partial_residency().then(|| plan.resident_bitset()),
            intermediate_start: plan.intermediate_start,
            experts: plan.experts,
            intermediate: plan.local_intermediate,
            tiers: plan.tiers.iter().map(|t| t.marker as usize).collect(),
            projection_counts: plan
                .tiers
                .iter()
                .map(|t| [t.gate_count, t.up_count, t.down_count])
                .collect(),
            unit_map: None,
            buffers,
            loads: Vec::new(),
        })
    }
}
