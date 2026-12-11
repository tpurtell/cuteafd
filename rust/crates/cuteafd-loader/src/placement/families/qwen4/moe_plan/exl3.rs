//! MC EXL3 routed experts on the `QwenMoe` recipe (#610): an MC quant's K4 routed experts
//! run the shared EXL3 whole (1 RTX) and TP2 (2 RTX) executor the Qwen engine already uses
//! for Qwen 3.8 Flash Next, from the installed `exl3-qwen4moe-*` package beside
//! PROGRAMS.json. Every coordinator rank owns one packed weight arena over its whole layers
//! or TP2 halves and the package's workspace with its FP32 routed output, priced from the
//! same manifests (`FITQ_PREFILL=int8` sizes a FITQ checkpoint's `m<capacity>-a8` prefill
//! exports) and headers the executor binds. With native MTP (#615), RTX rank 0 also owns the
//! MTP layer's routed experts (draft stage 0) as a separate whole EXL3 owner over the
//! package's `rtx-tp1` exports, alive from `DraftLoad` like the FP8 MTP set.
use super::super::experts::ExpertCandidate;
use crate::placement::planner::{Activation, Allocation, ByteCurve, Component, Contract, Lifetime, Location,
    ResolvedPlan};
use crate::serving_capacity::WeightArenaLayout;
use anyhow::{ensure, Context as _, Result};
use cuteafd_core::memory_layout::{Category, MemoryKind};

/// One coordinator rank's EXL3 routed owners for every target layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3Rank {
    pub arena: WeightArenaLayout,
    /// The package's physical workspace requests, the FP32 routed output last.
    pub workspace: Vec<(String, u64)>,
}

/// The EXL3 routed owners of every coordinator rank at one bound row capacity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3Experts {
    pub codebook: crate::Exl3Codebook,
    pub fitq_prefill: crate::plan::fitq_prefill::Policy,
    /// The bound capacity: `max(prefill unit rows, decode rows)`.
    pub rows: usize,
    pub layers: usize,
    pub ranks: Vec<Exl3Rank>,
    /// Native MTP's whole routed owner on rank 0 (layer `layers`, draft stage 0).
    pub mtp: Option<Exl3Rank>,
}

/// The admitted native MTP routed owner: its whole draft-stage arena and the backend
/// budget the shared executor admits (arena plus the `rtx-tp1` A16 workspace).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3MtpOwner {
    pub arena: WeightArenaLayout,
    pub budget: u64,
}

impl Exl3Experts {
    /// The owners `gpus` coordinators hold for all `layers` routed layers of `catalog`'s
    /// EXL3 experts, sized from the package installed beside `manifest` (PROGRAMS.json),
    /// plus rank 0's whole MTP owner when `mtp`.
    pub fn read(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>, layers: usize,
        gpus: usize, rows: usize, fitq_prefill: crate::plan::fitq_prefill::Policy, mtp: bool) -> Result<Self> {
        let exl3 = catalog.exl3().context("Qwen4 MoE MC routed experts need EXL3 headers")?;
        let shape = catalog.routed_experts();
        ensure!(shape.geometry()?.same_shape(&cuteafd_core::ExpertGeometry::QWEN4_MOE),
            "Qwen4 MoE EXL3 experts must have the qwen4moe routed geometry");
        ensure!((1..=2).contains(&gpus) && layers > 0 && shape.first_layer == 0 && layers <= shape.layers,
            "Qwen4 MoE EXL3 experts need 1 or 2 RTX ranks over the routed prefix");
        let ranks = (0..gpus).map(|rank| -> Result<Exl3Rank> {
            let regions = (0..layers).map(|layer| -> Result<(String, usize)> {
                let name = if gpus == 1 { format!("BackboneFull {{ layer: {layer} }}.0") }
                    else { format!("BackboneTp2 {{ layer: {layer}, rank: {rank} }}.0") };
                Ok((name, exl3.residency(crate::V41Exl3Layer::Backbone(layer), gpus, rank)?.device_arena_layout()?.1))
            }).collect::<Result<Vec<_>>>()?;
            let arena = WeightArenaLayout::new(crate::serving_capacity::expert_weight_arena_id(
                "exl3", rank as i32, &regions)?, regions)?;
            let workspace = crate::placement::rtx_onboard::exl3_workspace(catalog, manifest, rows as u64, gpus,
                fitq_prefill)?;
            Ok(Exl3Rank { arena, workspace })
        }).collect::<Result<Vec<_>>>()?;
        // The MTP layer runs on the full-width rtx-tp1 exports at every topology (the FP8
        // MTP set is whole on rank 0 too), A16 throughout: its prefill rows only seed drafts,
        // so FITQ_PREFILL never changes a verified token, and A16 needs no second workspace.
        let mtp = mtp.then(|| -> Result<Exl3Rank> {
            ensure!(shape.layers == layers, "Qwen4 MoE native MTP needs every target layer resident");
            let residency = exl3.residency(crate::V41Exl3Layer::Dspark(0), 1, 0).context(
                "Qwen4 MoE native MTP needs EXL3 experts on mtp.layers.0 (the MC contract); serve SPECULATOR=off \
                 or DFlash2 for a quant without them")?;
            let regions = vec![("Dspark { stage: 0 }.0".to_string(), residency.device_arena_layout()?.1)];
            let arena = WeightArenaLayout::new(crate::serving_capacity::expert_weight_arena_id("exl3", 0, &regions)?,
                regions)?;
            let workspace = crate::placement::rtx_onboard::exl3_workspace(catalog, manifest, rows as u64, 1,
                crate::plan::fitq_prefill::Policy::Exact)?;
            Ok(Exl3Rank { arena, workspace })
        }).transpose()?;
        Ok(Self { codebook: exl3.codebook(), fitq_prefill, rows, layers, ranks, mtp })
    }

    fn workspace_id(rank: usize, name: &str) -> String {
        format!("qwen4moe:exl3.rtx{rank}.{name}")
    }

    fn workspace_allocations(&self, rank: usize) -> Vec<Allocation> {
        self.ranks[rank].workspace.iter().map(|(name, bytes)| Allocation::buffer(Self::workspace_id(rank, name),
            Location::coordinator(rank as u8), *bytes, Lifetime::RESIDENT, Category::Experts,
            "EXL3 routed workspace")).collect()
    }

    fn mtp_workspace_allocations(mtp: &Exl3Rank) -> Vec<Allocation> {
        mtp.workspace.iter().map(|(name, bytes)| Allocation::buffer(format!("qwen4moe:exl3.rtx0.mtp.{name}"),
            Location::coordinator(0), *bytes, super::DRAFT, Category::Drafter, "EXL3 MTP workspace")).collect()
    }

    /// The weight arena, workspace planes and their SM120 request tails of every rank.
    pub(super) fn extend(&self, c: &mut Contract, act: &Activation) -> Result<()> {
        let maximum = c.maximum_pages;
        let mut owners = Vec::new();
        for (rank, owner) in self.ranks.iter().enumerate() {
            owners.extend(crate::placement::planner::weight_arena_components(&owner.arena,
                Location::coordinator(rank as u8), Lifetime::RESIDENT, maximum, MemoryKind::Experts)?);
            owners.extend(self.workspace_allocations(rank).into_iter().map(|allocation| {
                let bytes = allocation.bytes;
                Component::allocation(allocation, ByteCurve::fixed(bytes, maximum), false, maximum)
            }));
        }
        if let Some(mtp) = &self.mtp {
            owners.extend(crate::placement::planner::weight_arena_components(&mtp.arena, Location::coordinator(0),
                super::DRAFT, maximum, MemoryKind::DrafterWeights)?);
            owners.extend(Self::mtp_workspace_allocations(mtp).into_iter().map(|allocation| {
                let bytes = allocation.bytes;
                Component::allocation(allocation, ByteCurve::fixed(bytes, maximum), false, maximum)
            }));
        }
        crate::placement::planner::fixed_request_tails(&mut owners, maximum, &[])?;
        for mut owner in owners {
            owner.activation = act.clone();
            c.components.push(owner);
        }
        Ok(())
    }

    /// Fail-closed: the solve charged exactly these arenas and workspace planes, once each.
    /// Returns the admitted candidate the runtime binds (its backend budget per rank is the
    /// arena plus the package workspace, as the shared executor admits them) and the MTP owner.
    pub(super) fn admitted(&self, solved: &ResolvedPlan, prefix: usize)
        -> Result<(ExpertCandidate, Option<Exl3MtpOwner>)> {
        ensure!(prefix == self.layers, "Qwen4 MoE EXL3 experts are resident for every routed layer");
        let unique = |id: &str, location: Location, lifetime: Lifetime| -> Result<u64> {
            let owners: Vec<_> = solved.facts.allocations.iter().filter(|a| a.view.is_none() && a.id == id
                && a.location == location && a.lifetime == lifetime).collect();
            ensure!(owners.len() == 1, "Qwen4 MoE solved ledger expected 1 owner for {id} at {location:?}, found {}",
                owners.len());
            Ok(owners[0].bytes)
        };
        let mut backend_bytes = Vec::with_capacity(self.ranks.len());
        let mut workspace = Vec::new();
        for (rank, owner) in self.ranks.iter().enumerate() {
            let location = Location::coordinator(rank as u8);
            ensure!(unique(owner.arena.id(), location, Lifetime::RESIDENT)? == owner.arena.bytes() as u64,
                "Qwen4 MoE EXL3 arena {} differs from its admitted backing", owner.arena.id());
            let mut bytes = owner.arena.bytes() as u64;
            for allocation in self.workspace_allocations(rank) {
                ensure!(unique(&allocation.id, location, Lifetime::RESIDENT)? == allocation.bytes,
                    "Qwen4 MoE EXL3 workspace {} differs from its admitted owner", allocation.id);
                bytes = bytes.checked_add(allocation.bytes).context("Qwen4 MoE EXL3 backend overflow")?;
                workspace.push(allocation);
            }
            backend_bytes.push(bytes);
        }
        let mtp = self.mtp.as_ref().map(|mtp| -> Result<Exl3MtpOwner> {
            let location = Location::coordinator(0);
            ensure!(unique(mtp.arena.id(), location, super::DRAFT)? == mtp.arena.bytes() as u64,
                "Qwen4 MoE EXL3 MTP arena {} differs from its admitted backing", mtp.arena.id());
            let mut budget = mtp.arena.bytes() as u64;
            for allocation in Self::mtp_workspace_allocations(mtp) {
                ensure!(unique(&allocation.id, location, super::DRAFT)? == allocation.bytes,
                    "Qwen4 MoE EXL3 MTP workspace {} differs from its admitted owner", allocation.id);
                budget = budget.checked_add(allocation.bytes).context("Qwen4 MoE EXL3 MTP backend overflow")?;
            }
            Ok(Exl3MtpOwner { arena: mtp.arena.clone(), budget })
        }).transpose()?;
        // No EXL3 MTP owner may be charged without native MTP.
        ensure!(mtp.is_some() || !solved.facts.allocations.iter().any(|a| a.id.starts_with("qwen4moe:exl3.rtx0.mtp.")),
            "Qwen4 MoE solved ledger carries an EXL3 MTP owner without native MTP");
        Ok((ExpertCandidate {
            layers: (0..self.layers).collect(),
            arenas: self.ranks.iter().enumerate().map(|(rank, owner)| (rank, owner.arena.clone())).collect(),
            workspace,
            backend_bytes,
        }, mtp))
    }
}
