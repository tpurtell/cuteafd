//! MC EXL3 routed experts on the `QwenMoe` recipe (#610): an MC quant's K4 routed experts
//! run the shared EXL3 whole (1 RTX) and TP2 (2 RTX) executor the Qwen engine already uses
//! for Qwen 3.8 Flash Next, from the installed `exl3-qwen4moe-*` package beside
//! PROGRAMS.json. Every coordinator rank owns one packed weight arena over its whole layers
//! or TP2 halves of the onboarded prefix and the package's workspace with its FP32 routed
//! output, priced from the same manifests (`FITQ_PREFILL=int8` sizes a FITQ checkpoint's
//! `m<capacity>-a8` prefill exports, t4/t6 and SyAv t2/t3 alike) and headers the executor
//! binds. With Spark ranks (#614) the layers past the prefix run on the Spark workers,
//! admitted by the shared Spark admission at startup, as GLM Flash and Flash Next do; the
//! recipe charges only the coordinator's owners. With native MTP (#615), RTX rank 0 also owns
//! the MTP layer's routed experts (draft stage 0) as a separate whole EXL3 owner over the
//! package's `rtx-tp1` exports, alive from `DraftLoad` like the FP8 MTP set.
use super::super::experts::ExpertCandidate;
use crate::placement::planner::{Activation, Allocation, ByteCurve, Component, Contract, Lifetime, Location,
    ResolvedPlan};
use crate::serving_capacity::WeightArenaLayout;
use anyhow::{ensure, Context as _, Result};
use cuteafd_core::memory_layout::{Category, MemoryKind};

/// One coordinator rank's EXL3 routed owners: each routed layer's packed region and the
/// package workspace a nonempty prefix binds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3Rank {
    /// `(region name, bytes)` of every routed layer, in layer order.
    pub regions: Vec<(String, usize)>,
    /// The package's physical workspace requests, the FP32 routed output last.
    pub workspace: Vec<(String, u64)>,
}

impl Exl3Rank {
    /// The packed weight arena of the onboarded `prefix` (layers `0..prefix`).
    pub fn arena(&self, rank: usize, prefix: usize) -> Result<WeightArenaLayout> {
        ensure!((1..=self.regions.len()).contains(&prefix), "Qwen4 MoE EXL3 prefix {prefix} outside 1..={}",
            self.regions.len());
        let regions = self.regions[..prefix].to_vec();
        WeightArenaLayout::new(crate::serving_capacity::expert_weight_arena_id("exl3", rank as i32, &regions)?, regions)
    }
}

/// The EXL3 routed owners of every coordinator rank at one bound row capacity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3Experts {
    pub codebook: crate::Exl3Codebook,
    /// The decoder tiers the catalog resolved (K4/K5 MCG or MUL1, K2/K3, FITQ t4/t6 or t2/t3):
    /// with the codebook they name the exl3-qwen4moe package ([`Self::package`]).
    pub tiers: Vec<usize>,
    /// The routed prefill policy the experts run: the requested one when the installed package
    /// ships A8 prefill programs, else exact (`rtx_onboard::exl3_routed_prefill`).
    pub fitq_prefill: crate::plan::fitq_prefill::Policy,
    /// The bound capacity: `max(prefill unit rows, decode rows)`.
    pub rows: usize,
    pub layers: usize,
    pub ranks: Vec<Exl3Rank>,
    /// Native MTP's whole routed owner on rank 0 (draft stage 0: one region, rank 0's arena).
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
    /// The owners `gpus` coordinators hold for any onboarded prefix of `layers` routed layers of
    /// `catalog`'s EXL3 experts, sized from the package installed beside `manifest` (PROGRAMS.json),
    /// plus rank 0's whole MTP owner when `mtp`.
    pub fn read(catalog: &crate::OfficialV41Catalog, manifest: Option<&std::path::Path>, layers: usize,
        gpus: usize, rows: usize, fitq_prefill: crate::plan::fitq_prefill::Policy, mtp: bool) -> Result<Self> {
        let exl3 = catalog.exl3().context("Qwen4 MoE MC routed experts need EXL3 headers")?;
        let shape = catalog.routed_experts();
        ensure!(shape.geometry()?.same_shape(&cuteafd_core::ExpertGeometry::QWEN4_MOE),
            "Qwen4 MoE EXL3 experts must have the qwen4moe routed geometry");
        ensure!((1..=2).contains(&gpus) && layers > 0 && shape.first_layer == 0 && layers <= shape.layers,
            "Qwen4 MoE EXL3 experts need 1 or 2 RTX ranks over the routed prefix");
        let fitq_prefill = crate::placement::rtx_onboard::exl3_routed_prefill(catalog, manifest, gpus, fitq_prefill)?;
        let ranks = (0..gpus).map(|rank| -> Result<Exl3Rank> {
            let regions = (0..layers).map(|layer| -> Result<(String, usize)> {
                let name = if gpus == 1 { format!("BackboneFull {{ layer: {layer} }}.0") }
                    else { format!("BackboneTp2 {{ layer: {layer}, rank: {rank} }}.0") };
                Ok((name, exl3.residency(crate::V41Exl3Layer::Backbone(layer), gpus, rank)?.device_arena_layout()?.1))
            }).collect::<Result<Vec<_>>>()?;
            let workspace = crate::placement::rtx_onboard::exl3_workspace(catalog, manifest, rows as u64, gpus,
                fitq_prefill)?;
            Ok(Exl3Rank { regions, workspace })
        }).collect::<Result<Vec<_>>>()?;
        let tiers = exl3.decoder_tiers().to_vec();
        // The MTP layer runs on the full-width rtx-tp1 exports at every topology (the FP8
        // MTP set is whole on rank 0 too), A16 throughout: its prefill rows only seed drafts,
        // so FITQ_PREFILL never changes a verified token, and A16 needs no second workspace.
        let mtp = mtp.then(|| -> Result<Exl3Rank> {
            ensure!(layers == shape.layers, "Qwen4 MoE native MTP needs every target layer on the coordinators");
            // The draft stage never selects the routed package (#619, #631): the target layers'
            // package must decode the MTP layer's own width, which the K2/K3 quants' K4 MTP
            // experts are not.
            let package = exl3.codebook().package_name("qwen4moe", &tiers);
            if let Some(projection) = exl3.projections.values()
                .find(|p| p.name.starts_with("mtp.layers.0.") && !tiers.contains(&p.bits)) {
                anyhow::bail!("Qwen4 MoE native MTP: {} is K{}, which the routed package {package} (K{tiers:?}) \
                    does not decode; serve DFlash2 or SPECULATOR=off", projection.name, projection.bits);
            }
            let residency = exl3.residency(crate::V41Exl3Layer::Dspark(0), 1, 0).context(
                "Qwen4 MoE native MTP needs EXL3 experts on mtp.layers.0 (the MC contract); serve SPECULATOR=off \
                 or DFlash2 for a quant without them")?;
            let regions = vec![("Dspark { stage: 0 }.0".to_string(), residency.device_arena_layout()?.1)];
            let workspace = crate::placement::rtx_onboard::exl3_workspace(catalog, manifest, rows as u64, 1,
                crate::plan::fitq_prefill::Policy::Exact)?;
            Ok(Exl3Rank { regions, workspace })
        }).transpose()?;
        Ok(Self { codebook: exl3.codebook(), tiers, fitq_prefill, rows, layers, ranks, mtp })
    }

    /// The routed package these experts run, as the planner names it (`qwen4moe:exl3-k<tiers>[-mul1|-fitq]`):
    /// the codebook and the routed width together, so K2/K3 never resolve to a K4 package.
    pub fn package(&self) -> String {
        self.codebook.package_name("qwen4moe", &self.tiers).replacen("exl3-qwen4moe-", "qwen4moe:exl3-", 1)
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

    /// The weight arena of the onboarded `prefix`, the workspace planes and their SM120 request
    /// tails of every rank, and the native MTP owner on rank 0; an all-Spark prefix (0) holds
    /// no coordinator target routed owner.
    pub(super) fn extend(&self, c: &mut Contract, act: &Activation, prefix: usize) -> Result<()> {
        let maximum = c.maximum_pages;
        let mut owners = Vec::new();
        for (rank, owner) in self.ranks.iter().enumerate().filter(|_| prefix > 0) {
            owners.extend(crate::placement::planner::weight_arena_components(&owner.arena(rank, prefix)?,
                Location::coordinator(rank as u8), Lifetime::RESIDENT, maximum, MemoryKind::Experts)?);
            owners.extend(self.workspace_allocations(rank).into_iter().map(|allocation| {
                let bytes = allocation.bytes;
                Component::allocation(allocation, ByteCurve::fixed(bytes, maximum), false, maximum)
            }));
        }
        if let Some(mtp) = &self.mtp {
            owners.extend(crate::placement::planner::weight_arena_components(&mtp.arena(0, 1)?,
                Location::coordinator(0), super::DRAFT, maximum, MemoryKind::DrafterWeights)?);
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

    /// Fail-closed: the solve charged exactly the admitted prefix's arenas and workspace planes,
    /// once each. Returns the admitted candidate the runtime binds (its backend budget per rank
    /// is the arena plus the package workspace, as the shared executor admits them) and the MTP
    /// owner; an all-Spark prefix admits no coordinator target routed owner.
    pub(super) fn admitted(&self, solved: &ResolvedPlan, prefix: usize)
        -> Result<(ExpertCandidate, Option<Exl3MtpOwner>)> {
        ensure!(prefix <= self.layers, "Qwen4 MoE EXL3 prefix {prefix} exceeds the {} routed layers", self.layers);
        let unique = |id: &str, location: Location, lifetime: Lifetime| -> Result<u64> {
            let owners: Vec<_> = solved.facts.allocations.iter().filter(|a| a.view.is_none() && a.id == id
                && a.location == location && a.lifetime == lifetime).collect();
            ensure!(owners.len() == 1, "Qwen4 MoE solved ledger expected 1 owner for {id} at {location:?}, found {}",
                owners.len());
            Ok(owners[0].bytes)
        };
        let mtp = self.mtp.as_ref().map(|mtp| -> Result<Exl3MtpOwner> {
            let (location, arena) = (Location::coordinator(0), mtp.arena(0, 1)?);
            ensure!(unique(arena.id(), location, super::DRAFT)? == arena.bytes() as u64,
                "Qwen4 MoE EXL3 MTP arena {} differs from its admitted backing", arena.id());
            let mut budget = arena.bytes() as u64;
            for allocation in Self::mtp_workspace_allocations(mtp) {
                ensure!(unique(&allocation.id, location, super::DRAFT)? == allocation.bytes,
                    "Qwen4 MoE EXL3 MTP workspace {} differs from its admitted owner", allocation.id);
                budget = budget.checked_add(allocation.bytes).context("Qwen4 MoE EXL3 MTP backend overflow")?;
            }
            Ok(Exl3MtpOwner { arena, budget })
        }).transpose()?;
        // No EXL3 MTP owner may be charged without native MTP.
        ensure!(mtp.is_some() || !solved.facts.allocations.iter().any(|a| a.id.starts_with("qwen4moe:exl3.rtx0.mtp.")),
            "Qwen4 MoE solved ledger carries an EXL3 MTP owner without native MTP");
        if prefix == 0 {
            return Ok((ExpertCandidate { layers: Vec::new(), arenas: Vec::new(), workspace: Vec::new(),
                backend_bytes: vec![0; self.ranks.len()] }, mtp));
        }
        let mut arenas = Vec::with_capacity(self.ranks.len());
        let mut backend_bytes = Vec::with_capacity(self.ranks.len());
        let mut workspace = Vec::new();
        for (rank, owner) in self.ranks.iter().enumerate() {
            let location = Location::coordinator(rank as u8);
            let arena = owner.arena(rank, prefix)?;
            ensure!(unique(arena.id(), location, Lifetime::RESIDENT)? == arena.bytes() as u64,
                "Qwen4 MoE EXL3 arena {} differs from its admitted backing", arena.id());
            let mut bytes = arena.bytes() as u64;
            for allocation in self.workspace_allocations(rank) {
                ensure!(unique(&allocation.id, location, Lifetime::RESIDENT)? == allocation.bytes,
                    "Qwen4 MoE EXL3 workspace {} differs from its admitted owner", allocation.id);
                bytes = bytes.checked_add(allocation.bytes).context("Qwen4 MoE EXL3 backend overflow")?;
                workspace.push(allocation);
            }
            backend_bytes.push(bytes);
            arenas.push((rank, arena));
        }
        Ok((ExpertCandidate { layers: (0..prefix).collect(), arenas, workspace, backend_bytes }, mtp))
    }
}
