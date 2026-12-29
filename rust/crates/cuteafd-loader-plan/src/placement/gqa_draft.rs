//! What a standard GQA DFlash2 drafter allocates on the card that runs it, as components for the contract planner:
//! its weight arena, the owners of its layout outside the arena (rings, taps, context update, workspace, scratch) and
//! what loading it takes, mounted or pushed. The names are those the shared executor reports its allocations under,
//! below the family's prefix. A bridge to a second card is the family's own.
use crate::{draft_physical::{GlmDflashConfig, GqaLoad}, draft_physical_layout::GlmDflashPhysicalLayout,
    draft_representation::GlmDraftRepresentation};
use anyhow::Context as _;
use cuteafd_core::memory_layout::{Category, MemoryKind};
use cuteafd_loader_placement::{placement::planner::{serving::{allowance, buffer}, *}, serving_capacity::WeightArenaLayout};
use std::path::Path;

#[derive(Debug, Clone, Copy)]
enum Load {
    Mount { file_bytes: u64, upload: usize },
    Push { staging: usize, upload: usize },
}

/// A checked drafter on one card and what loading it takes.
#[derive(Debug, Clone)]
pub struct GqaDraftCharge {
    /// Owner names start with it, as in `lfm3.draft`.
    prefix: String,
    location: Location,
    pub arena: WeightArenaLayout,
    layout: GlmDflashPhysicalLayout,
    load: Load,
}

impl GqaDraftCharge {
    /// `arena` names the weight arena as the engine allocates it; `weights` are its requests in load order.
    #[allow(clippy::too_many_arguments)]
    pub fn new(prefix: &str, arena: String, location: Location, snapshot: &Path, config: &GlmDflashConfig,
        representation: GlmDraftRepresentation, layout: &GlmDflashPhysicalLayout, weights: &[(String, usize)])
        -> anyhow::Result<Self> {
        use cuteafd_loader_placement::push_load::{namespace, required_namespace};
        let arena = WeightArenaLayout::new(arena, weights.iter().cloned())?;
        // The drafter loads alone, independently of the target's transfer.
        let push = required_namespace(snapshot, namespace(snapshot))?.is_some();
        let sizes = GqaLoad::new(snapshot, config, representation, 0, 1, push)
            .with_context(|| format!("loading the drafter in {}", snapshot.display()))?;
        let load = if push {
            Load::Push { staging: sizes.push_staging_bytes, upload: sizes.sync_upload_bytes }
        } else {
            Load::Mount { file_bytes: std::fs::metadata(snapshot.join("model.safetensors"))?.len(),
                upload: sizes.sync_upload_bytes }
        };
        let charge = Self { prefix: prefix.into(), location, arena, layout: layout.clone(), load };
        let removed: u64 = charge.layout.owners().iter().filter(|owner| charge.in_arena(&owner.id))
            .map(|owner| owner.bytes).sum();
        anyhow::ensure!(removed == charge.arena.payload_bytes() as u64,
            "the drafter's weights take {removed} bytes, and its arena has {}", charge.arena.payload_bytes());
        Ok(charge)
    }

    /// Whether an owner of the drafter's layout lies in its one weight arena.
    fn in_arena(&self, id: &str) -> bool {
        id == "markov_norms" || self.layout.weight_owners().any(|owner| owner.id == id)
    }

    /// `gpus`: cards that receive a pushed load.
    pub fn components(&self, gpus: usize, maximum: u64) -> Result<Vec<Component>, Refusal> {
        let (prefix, location) = (&self.prefix, self.location);
        let refusal = |error: anyhow::Error| Refusal::InvalidFact(format!("{prefix} memory: {error:#}"));
        let mut out = weight_arena_components(&self.arena, location, Lifetime::RESIDENT, maximum, MemoryKind::DrafterWeights)?;
        for owner in self.layout.allocations("", location) {
            let id = owner.id.trim_start_matches('.').to_owned();
            if self.in_arena(&id) { continue; }
            let bytes = ByteCurve::fixed(owner.bytes, maximum);
            out.push(Component::allocation(Allocation { id: format!("{prefix}.{id}"), ..owner }, bytes, false, maximum));
        }
        // The target is loaded before the drafter. Both routes retire their staging before readiness.
        let load = Lifetime { first: Phase::DraftLoad, last: Phase::DraftLoad };
        let upload = match self.load {
            Load::Mount { file_bytes, upload } => {
                out.extend(allowance(Location::HOST, file_bytes, load, "the drafter's weight file".into(), false, maximum));
                // Each joined BF16 source retires once its conversion has drained.
                let members = self.layout.weight_owners().filter_map(|owner| {
                    let matrix = owner.id.strip_suffix(".values")?;
                    Some(Allocation::buffer(format!("{prefix}.load.{matrix}"), location, (2 * owner.bytes).max(256), load,
                        Category::Staging, "BF16 source of an FP8 drafter matrix"))
                }).collect::<Vec<_>>();
                if !members.is_empty() {
                    let group = Sequential { id: format!("{prefix}.load"), members };
                    out.push(Component { activation: Activation::always(), bytes: ByteCurve::fixed(group.peak(), maximum),
                        kind: ComponentKind::Sequential(group) });
                }
                upload
            }
            Load::Push { staging, upload } => {
                use cuteafd_ffi::push_ring::{RegisteredRing, DEFAULT_SLOTS, DEFAULT_SLOT_BYTES};
                use cuteafd_loader_placement::shared::dense_read::{DEVICE_STAGING_OWNER, STEP_BYTES};
                let ring = RegisteredRing::registered_bytes(DEFAULT_SLOTS, DEFAULT_SLOT_BYTES).map_err(refusal)?;
                for rank in 0..gpus {
                    out.extend(buffer(format!("{prefix}.load.ring.{rank}"), Location::PINNED, ring as u64,
                        load, Category::Staging, "drafter push receive ring", maximum));
                }
                if staging > 0 {
                    out.extend(buffer(format!("{prefix}.load.steps"), Location::PINNED, staging as u64, load,
                        Category::Staging, "drafter push transform pool", maximum));
                    out.extend(buffer(format!("{prefix}.load.scratch"), location, STEP_BYTES as u64, load,
                        Category::Staging, DEVICE_STAGING_OWNER, maximum));
                }
                upload
            }
        };
        out.extend(buffer(format!("{prefix}.load.sync_h2d"), Location::PINNED, upload as u64, load,
            Category::Staging, "synchronous drafter uploads", maximum));
        Ok(out)
    }
}
