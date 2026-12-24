//! An MC split core view on the `QwenMoe` recipe: a compact view (`k8-compact`, `k6-compact`,
//! #610) with a trellis keep-list, or `fp8-compact` (#613) converting the keep-list to block
//! FP8 at load. The weights themselves sit in each rank's packed core arena
//! ([`crate::families::qwen4::weight_layout`]); this prices the runtime owners beside them,
//! [`CoreCharges`], once per attention profile: every rank's decode and prefill projection
//! scratch and stage planes, rank 0's LM head scratch, and an external drafter's own head
//! scratch. Each request is one named allocation, charged once with its request tail.
use super::{Shape, DRAFT};
use cuteafd_loader_placement::plan::fitq_prefill::CorePrecision;
use crate::{families::qwen4::core_admission::CoreCharges, families::qwen4::core_admission::SplitCore, families::qwen4::Qwen4Config};
use cuteafd_loader_placement::formats::trellis_core::CoreProjection;
use cuteafd_loader_placement::{placement::planner::Activation, placement::planner::Allocation, placement::planner::ByteCurve, placement::planner::Component, placement::planner::Contract, placement::planner::Lifetime, placement::planner::Location, placement::planner::ResolvedPlan};
use anyhow::{ensure, Context as _, Result};
use cuteafd_core::memory_layout::Category;
use std::collections::BTreeMap;

/// The rows the external drafter's trellis head scratch serves: one drafter block
/// (`dflash_config.block_size`, from the drafter's own config) per admitted sequence. Both come
/// from configuration, so the product is checked rather than trusted.
pub fn draft_head_rows(block: usize, sequences: u32) -> Result<usize> {
    let sequences = usize::try_from(sequences).context("Qwen4 MoE drafter sequences exceed the address space")?;
    block.checked_mul(sequences).with_context(|| format!(
        "Qwen4 MoE drafter head rows overflow: drafter dflash_config.block_size {block} x {sequences} sequences"))
}

/// A split view's keep-list, owned.
#[derive(Debug, Clone)]
enum Keep {
    Trellis(BTreeMap<String, CoreProjection>),
    Fp8(BTreeMap<String, [usize; 2]>),
}

/// The split keep-list and the installed package that prices and binds it.
#[derive(Debug, Clone)]
pub struct CompactCore {
    core: Keep,
    manifest: serde_json::Value,
    prefill: CorePrecision,
    /// Each coordinator GPU's SM count, by rank (the MUL1 prefill routes depend on it).
    sms: Vec<usize>,
    /// The external drafter's head rows (block x drafting sequences), when one is attached.
    draft_rows: Option<usize>,
}

impl CompactCore {
    /// The split core of `model`'s view (`None` at the original view), priced from the dense
    /// trellis or native FP8 programs of `manifest` (PROGRAMS.json).
    pub fn read(model: &super::Model, manifest: &std::path::Path, prefill: CorePrecision, sms: Vec<usize>,
        draft_rows: Option<usize>, mtp: bool) -> Result<Option<Self>> {
        let core = match model.split_core() {
            None => return Ok(None),
            Some(SplitCore::Trellis(core)) => Keep::Trellis(core.iter()
                .filter(|(stem, _)| mtp || !stem.starts_with("mtp."))
                .map(|(stem, projection)| (stem.clone(), projection.clone())).collect()),
            Some(SplitCore::Fp8(core)) => Keep::Fp8(core.clone()),
        };
        let manifest = serde_json::from_slice(&std::fs::read(manifest)
            .with_context(|| format!("read {}", manifest.display()))?)?;
        Ok(Some(Self { core, manifest, prefill, sms, draft_rows }))
    }

    fn split(&self) -> SplitCore<'_> {
        match &self.core { Keep::Trellis(core) => SplitCore::Trellis(core), Keep::Fp8(core) => SplitCore::Fp8(core) }
    }

    /// Whether a projection of this core is stored in FITQ, which is what int8 prefill runs on. The LM head never does.
    pub fn runs_fitq(&self) -> bool {
        matches!(&self.core, Keep::Trellis(core) if core.iter().any(|(stem, projection)| !stem.ends_with("lm_head")
            && projection.codebook.is_fitq()))
    }

    /// The kept body is all MUL1 over 128-wide rotations: `EXL3_PREFILL`'s core part chooses its prefill activations.
    pub fn runs_mul1(&self) -> bool {
        matches!(&self.core, Keep::Trellis(core) if core.iter().any(|(stem, _)| !stem.ends_with("lm_head"))
            && core.iter().filter(|(stem, _)| !stem.ends_with("lm_head")).all(|(_, projection)| projection.codebook
                == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1))
    }

    /// The program family the bound projections load from (`pending_code` charges it).
    pub fn program_family(&self) -> &'static str {
        match self.core { Keep::Trellis(_) => "dense_trellis_k6", Keep::Fp8(_) => "native_attention" }
    }

    /// The owners for one whole-layer placement.
    pub fn charges(&self, cfg: &Qwen4Config, s: &Shape, owners: &[usize]) -> Result<CoreCharges> {
        CoreCharges::from_package(cfg, self.split(), owners, s.rtx, s.decode_rows, s.prefill_rows, self.draft_rows,
            self.prefill, &self.sms, &self.manifest)
    }

    /// The projection programs every rank loads ([`CoreCharges::loaded_programs`]): all of the view's geometries, and
    /// the MUL1 prefill programs of every coordinator GPU's routes.
    pub fn programs(&self, cfg: &Qwen4Config, s: &Shape) -> Result<Vec<String>> {
        CoreCharges::loaded_programs(cfg, self.split(), s.decode_rows, s.prefill_rows, self.draft_rows, self.prefill,
            &self.sms[..s.rtx.min(self.sms.len())], &self.manifest)
    }

    fn id(rank: usize, name: &str) -> String {
        format!("qwen4moe.rtx{rank}.compact-core.{name}")
    }

    fn allocations(charges: &CoreCharges) -> Result<Vec<Allocation>> {
        let mut out = Vec::new();
        for (rank, layout) in charges.ranks.iter().enumerate() {
            for (name, bytes) in layout.requests()? {
                out.push(Allocation::buffer(Self::id(rank, &name), Location::coordinator(rank as u8), bytes,
                    Lifetime::TARGET, Category::Workspace, "compact core"));
            }
        }
        for (name, bytes) in charges.draft_requests()? {
            out.push(Allocation::buffer(Self::id(0, &name), Location::coordinator(0), bytes, DRAFT,
                Category::Drafter, "compact core draft head"));
        }
        Ok(out)
    }

    /// Every owner of this profile's placement with its SM120 request tail.
    pub(super) fn extend(&self, c: &mut Contract, cfg: &Qwen4Config, s: &Shape, owners: &[usize], act: &Activation)
        -> Result<()> {
        let maximum = c.maximum_pages;
        let mut components = Self::allocations(&self.charges(cfg, s, owners)?)?.into_iter().map(|allocation| {
            let bytes = allocation.bytes;
            Component::allocation(allocation, ByteCurve::fixed(bytes, maximum), false, maximum)
        }).collect::<Vec<_>>();
        cuteafd_loader_placement::placement::planner::fixed_request_tails(&mut components, maximum, &[])?;
        for mut component in components {
            component.activation = act.clone();
            c.components.push(component);
        }
        Ok(())
    }

    /// Fail-closed: the solve charged exactly the solved placement's owners, once each.
    pub(super) fn admitted(&self, solved: &ResolvedPlan, cfg: &Qwen4Config, s: &Shape, owners: &[usize])
        -> Result<CoreCharges> {
        let charges = self.charges(cfg, s, owners)?;
        let expected = Self::allocations(&charges)?;
        for allocation in &expected {
            let found = solved.facts.allocations.iter().filter(|a| a.view.is_none() && a.id == allocation.id
                && a.location == allocation.location && a.lifetime == allocation.lifetime).collect::<Vec<_>>();
            ensure!(found.len() == 1 && found[0].bytes == allocation.bytes,
                "Qwen4 MoE compact core owner {} differs from its admitted allocation", allocation.id);
        }
        ensure!(solved.facts.allocations.iter().filter(|a| a.view.is_none()
            && a.id.contains(".compact-core.") && !a.id.ends_with(".tail"))
            .count() == expected.len(), "Qwen4 MoE solved ledger carries compact core owners of another placement");
        Ok(charges)
    }
}

#[cfg(test)]
mod draft_head_rows_tests {
    /// Review #2127 R6: an oversized drafter block refuses by name instead of wrapping the
    /// head scratch the compact core admits.
    #[test]
    fn oversized_drafter_block_refuses_naming_the_config_field() {
        assert_eq!(super::draft_head_rows(8, 16).unwrap(), 128);
        for (block, sequences) in [(usize::MAX, 2), (usize::MAX / 2 + 1, 2), (1 << 40, u32::MAX)] {
            let error = format!("{:#}", super::draft_head_rows(block, sequences).unwrap_err());
            assert!(error.contains("dflash_config.block_size") && error.contains(&block.to_string()), "{error}");
        }
    }
}
