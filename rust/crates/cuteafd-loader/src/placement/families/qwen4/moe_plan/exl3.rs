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
use std::collections::BTreeMap;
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

    /// Every payload owner this recipe charges at the onboarded `prefix` (weight arenas and
    /// workspace planes, not their SM120 request tails), keyed by location and ID, with its
    /// lifetime and bytes.
    fn owners(&self, prefix: usize) -> Result<BTreeMap<(Location, String), (Lifetime, u64)>> {
        let mut owners = BTreeMap::new();
        let mut add = |location: Location, id: String, lifetime: Lifetime, bytes: u64| -> Result<()> {
            ensure!(owners.insert((location, id.clone()), (lifetime, bytes)).is_none(),
                "Qwen4 MoE EXL3 owner {id} named twice at {location:?}");
            Ok(())
        };
        for (rank, owner) in self.ranks.iter().enumerate().filter(|_| prefix > 0) {
            let arena = owner.arena(rank, prefix)?;
            add(Location::coordinator(rank as u8), arena.id().to_owned(), Lifetime::RESIDENT, arena.bytes() as u64)?;
            for allocation in self.workspace_allocations(rank) {
                add(allocation.location, allocation.id, allocation.lifetime, allocation.bytes)?;
            }
        }
        if let Some(mtp) = &self.mtp {
            let arena = mtp.arena(0, 1)?;
            add(Location::coordinator(0), arena.id().to_owned(), super::DRAFT, arena.bytes() as u64)?;
            for allocation in Self::mtp_workspace_allocations(mtp) {
                add(allocation.location, allocation.id, allocation.lifetime, allocation.bytes)?;
            }
        }
        Ok(owners)
    }

    /// Fail closed unless `allocations` (a solved ledger) holds exactly this recipe's EXL3
    /// owners at `prefix`, once each, at their location, lifetime and bytes: no missing owner,
    /// no copy on another rank or lifetime, and no draft arena or workspace without native MTP.
    /// A request tail (`{owner}.tail`) passes only beside its own admitted owner, at that
    /// owner's location and lifetime, once.
    fn check_ledger(&self, allocations: &[Allocation], prefix: usize) -> Result<()> {
        let expected = self.owners(prefix)?;
        let mut actual = BTreeMap::new();
        let mut tails = std::collections::BTreeSet::new();
        for a in allocations.iter().filter(|a| a.view.is_none()
            && (a.id.starts_with("experts.exl3.") || a.id.starts_with("qwen4moe:exl3."))) {
            if let Some(owner) = a.id.strip_suffix(".tail") {
                ensure!(expected.get(&(a.location, owner.to_owned())).is_some_and(|(lifetime, _)| *lifetime == a.lifetime)
                    && tails.insert((a.location, owner.to_owned())),
                    "Qwen4 MoE solved ledger carries EXL3 request tail {} at {:?} with no admitted owner", a.id, a.location);
                continue;
            }
            ensure!(actual.insert((a.location, a.id.clone()), (a.lifetime, a.bytes)).is_none(),
                "Qwen4 MoE solved ledger carries EXL3 owner {} twice at {:?}", a.id, a.location);
        }
        ensure!(actual == expected, "Qwen4 MoE solved EXL3 owners differ from the admitted shape (native MTP {}): \
            unexpected {:?}, missing {:?}", self.mtp.is_some(),
            actual.iter().filter(|(k, v)| expected.get(*k) != Some(*v)).map(|(k, _)| k).collect::<Vec<_>>(),
            expected.iter().filter(|(k, v)| actual.get(*k) != Some(*v)).map(|(k, _)| k).collect::<Vec<_>>());
        Ok(())
    }

    /// Fail-closed: the solve charged exactly the admitted prefix's arenas and workspace planes
    /// and the MTP owner ([`Self::check_ledger`]). Returns the admitted candidate the runtime
    /// binds (its backend budget per rank is the arena plus the package workspace, as the shared
    /// executor admits them) and the MTP owner; an all-Spark prefix admits no coordinator target
    /// routed owner.
    pub(super) fn admitted(&self, solved: &ResolvedPlan, prefix: usize)
        -> Result<(ExpertCandidate, Option<Exl3MtpOwner>)> {
        ensure!(prefix <= self.layers, "Qwen4 MoE EXL3 prefix {prefix} exceeds the {} routed layers", self.layers);
        self.check_ledger(&solved.facts.allocations, prefix)?;
        let mtp = self.mtp.as_ref().map(|mtp| -> Result<Exl3MtpOwner> {
            let arena = mtp.arena(0, 1)?;
            let budget = Self::mtp_workspace_allocations(mtp).iter().try_fold(arena.bytes() as u64,
                |sum, allocation| sum.checked_add(allocation.bytes)).context("Qwen4 MoE EXL3 MTP backend overflow")?;
            Ok(Exl3MtpOwner { arena, budget })
        }).transpose()?;
        if prefix == 0 {
            return Ok((ExpertCandidate { layers: Vec::new(), arenas: Vec::new(), workspace: Vec::new(),
                backend_bytes: vec![0; self.ranks.len()] }, mtp));
        }
        let mut arenas = Vec::with_capacity(self.ranks.len());
        let mut backend_bytes = Vec::with_capacity(self.ranks.len());
        let mut workspace = Vec::new();
        for (rank, owner) in self.ranks.iter().enumerate() {
            let arena = owner.arena(rank, prefix)?;
            let mut bytes = arena.bytes() as u64;
            for allocation in self.workspace_allocations(rank) {
                bytes = bytes.checked_add(allocation.bytes).context("Qwen4 MoE EXL3 backend overflow")?;
                workspace.push(allocation);
            }
            backend_bytes.push(bytes);
            arenas.push((rank, arena));
        }
        Ok((ExpertCandidate { layers: (0..prefix).collect(), arenas, workspace, backend_bytes }, mtp))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::checkpoint::{CheckpointView, CoreView};

    fn ledger(experts: &Exl3Experts) -> Vec<Allocation> {
        experts.owners(experts.layers).unwrap().into_iter().flat_map(|((location, id), (lifetime, bytes))| [
            Allocation::buffer(id.clone(), location, bytes, lifetime, Category::Experts, "owner"),
            // SM120 request tails ride beside their payload owners.
            Allocation::buffer(format!("{id}.tail"), location, 2 << 20, lifetime, Category::Experts, "tail"),
        ]).collect()
    }

    /// The solved ledger must hold exactly the admitted EXL3 owners: in particular a draft
    /// arena (`experts.exl3.gpu.0.*`) or MTP workspace without native MTP, an MTP owner on
    /// rank 1 or at the target lifetime, or a missing one, is refused (#615 review R1).
    #[test]
    fn solved_ledger_holds_exactly_the_admitted_exl3_owners() -> Result<()> {
        let dir = tempfile::tempdir()?;
        crate::plan::testing::write_qwen4_moe_mc_snapshot(dir.path(), "fitq", 4);
        let catalog = crate::read_expert_catalog_view(&CheckpointView::select(dir.path(), CoreView::Original)?)?;
        let kit = tempfile::tempdir()?;
        let manifest = kit.path().join("PROGRAMS.json");
        crate::plan::testing::install_qwen4_moe_exl3_rtx_package(&manifest, "fitq", [4, 6]);
        for gpus in [1, 2] {
            let read = |mtp: bool| Exl3Experts::read(&catalog, Some(&manifest), 40, gpus, 4096,
                crate::plan::fitq_prefill::Policy::Int8, mtp);
            let (with, without) = (read(true)?, read(false)?);
            let mtp = with.mtp.as_ref().unwrap().arena(0, 1)?;
            assert!(mtp.id().starts_with("experts.exl3.gpu.0."));
            with.check_ledger(&ledger(&with), 40)?;
            without.check_ledger(&ledger(&without), 40)?;
            // Native MTP off, yet the ledger carries its draft arena (with or without workspace).
            let full = ledger(&with);
            assert!(without.check_ledger(&full, 40).is_err(), "{gpus} RTX");
            let arena_only: Vec<_> = full.iter().filter(|a| !a.id.contains(".mtp.")).cloned().collect();
            assert!(arena_only.iter().any(|a| a.id == mtp.id()));
            assert!(without.check_ledger(&arena_only, 40).is_err(), "{gpus} RTX");
            // Native MTP on: a missing, duplicated, misplaced or mis-lived MTP owner.
            assert!(with.check_ledger(&ledger(&without), 40).is_err());
            assert!(with.check_ledger(&arena_only, 40).is_err());
            let mut copy = full.clone();
            let mut other = copy.iter().find(|a| a.id == mtp.id()).unwrap().clone();
            other.location = Location::coordinator(1);
            copy.push(other);
            assert!(with.check_ledger(&copy, 40).is_err());
            let mut lived = full.clone();
            lived.iter_mut().find(|a| a.id == mtp.id()).unwrap().lifetime = Lifetime::RESIDENT;
            assert!(with.check_ledger(&lived, 40).is_err());
            let mut doubled = full.clone();
            doubled.push(full.iter().find(|a| a.id.starts_with("qwen4moe:exl3.rtx0.mtp.")).unwrap().clone());
            assert!(with.check_ledger(&doubled, 40).is_err());
            // A shorter onboarded prefix names a different target arena: the full one is refused.
            assert!(with.check_ledger(&full, 39).is_err());
            // Request tails pass only beside their own owner (#615 review R2): a foreign
            // tail, the MTP arena's tail without MTP, a misplaced, mis-lived or repeated tail.
            let tail = |id: String, location, lifetime| Allocation::buffer(id, location, 2 << 20, lifetime,
                Category::Experts, "tail");
            let (rank0, draft) = (Location::coordinator(0), super::super::DRAFT);
            let mtp_tail = format!("{}.tail", mtp.id());
            let with_extra = |base: &[Allocation], extra: Allocation| { let mut l = base.to_vec(); l.push(extra); l };
            for (checker, ledger) in [
                (&with, with_extra(&full, tail("experts.exl3.gpu.0.foreign.tail".into(), rank0, Lifetime::RESIDENT))),
                (&with, with_extra(&full, tail("qwen4moe:exl3.rtx0.stray.tail".into(), rank0, Lifetime::RESIDENT))),
                (&with, with_extra(&full, tail(mtp_tail.clone(), Location::coordinator(1), draft))),
                (&with, with_extra(&full, tail(mtp_tail.clone(), rank0, draft))),
                (&with, full.iter().cloned().map(|mut a| { if a.id == mtp_tail { a.lifetime = Lifetime::RESIDENT; } a })
                    .collect()),
                (&without, with_extra(&ledger(&without), tail(mtp_tail.clone(), rank0, draft))),
            ] {
                assert!(checker.check_ledger(&ledger, 40).is_err(), "{gpus} RTX");
            }
        }
        Ok(())
    }
}
