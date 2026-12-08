//! Private/offline BMS admission recipe, never selected by the public planner.
//! Explicit replacements for existing LFM3 owners, plus the new native buffers.
//! One rank, one stream and workspace: no speculative wave/graph activation.
use super::{
    cache::{BmsFullPlan, KvFormats, PAGE_ROWS},
    workspace, Config, Layer,
};
use crate::{
    placement::{families::lfm3::full_kv_backing, planner as p},
    serving_capacity::WeightArenaLayout,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    memory_layout::Category, prefix::HostCacheGeometry, BmsLaunchRows, BmsPreparedSealBanks,
    GqaRowServingLayout, KvRecords, KvSplit, PrefixIdentity,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Clone, Copy, Debug)]
pub struct RequestShape {
    pub slots: usize,
    pub pages: usize,
    pub mark_slots: usize,
    pub rows: usize,
    pub head_rows: usize,
    pub context: usize,
    /// Maximum rows from a single request staged by one decode append.
    pub decode_rows: usize,
    pub prefill_waves: usize,
}

#[derive(Clone, Debug)]
pub struct OwnerChange {
    /// Existing owner request (None = new); replacements are not additive.
    pub before: Option<u64>,
    pub after: p::Allocation,
}

#[derive(Clone, Debug)]
pub struct RankCandidate {
    pub full: BmsFullPlan,
    pub active: usize,
    pub base_mark_bytes: usize,
    pub mark_offset: usize,
    pub mark_bytes: usize,
    pub workspace: WeightArenaLayout,
    pub launch: BmsLaunchRows,
    pub seals: BmsPreparedSealBanks,
    pub owners: Vec<OwnerChange>,
}

pub struct CandidateAdmission {
    pub ranks: Vec<RankCandidate>,
    pub host_geometry: HostCacheGeometry,
    pub identity: PrefixIdentity,
}

fn mul(a: usize, b: usize) -> Result<usize> {
    a.checked_mul(b)
        .context("LFM3 BMS admission extent overflow")
}

fn change(
    out: &mut Vec<OwnerChange>,
    id: String,
    location: p::Location,
    before: Option<usize>,
    after: usize,
    category: Category,
    group: &str,
) -> Result<()> {
    if after == 0 {
        ensure!(
            before.unwrap_or_default() == 0,
            "LFM3 BMS candidate removes owner {id}"
        );
        return Ok(());
    }
    ensure!(
        !out.iter().any(|o| o.after.id == id),
        "duplicate LFM3 BMS owner {id}"
    );
    out.push(OwnerChange {
        before: before.map(u64::try_from).transpose()?,
        after: p::Allocation::buffer(
            id,
            location,
            u64::try_from(after)?,
            p::Lifetime::RESIDENT,
            category,
            group,
        ),
    });
    Ok(())
}

impl CandidateAdmission {
    pub fn new(
        cfg: &Config,
        formats: KvFormats,
        world: usize,
        shape: RequestShape,
        scratch: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(world, 1 | 2)
                && shape.slots > 0
                && shape.slots <= shape.head_rows
                && shape.head_rows <= shape.rows
                && (64..=i32::MAX as usize).contains(&shape.rows)
                && (1..=i32::MAX as usize).contains(&shape.pages)
                && (1..=64).contains(&shape.decode_rows)
                && shape.prefill_waves == 1
                && shape.context <= cfg.max_position_embeddings,
            "invalid LFM3 BMS candidate extent (one prefill wave, same-page decode)"
        );
        let full = cfg.bms_full_plan(formats.full, world, shape.slots, shape.decode_rows)?;
        let mut base = formats;
        base.full = match formats.full {
            GqaRowServingLayout::I4m => GqaRowServingLayout::I4,
            GqaRowServingLayout::I8I4m => GqaRowServingLayout::I8I4,
            _ => anyhow::bail!("LFM3 BMS candidate excludes rotated and non-BMS formats"),
        };
        // Existing planner owns state and unchanged open-row geometry.
        let geom = cfg.cache_geometry(base, world, shape.rows as u64)?;
        let mut ranks = Vec::new();
        for (rank, cache) in geom.ranks.iter().enumerate() {
            let location = p::Location::coordinator(rank as u8);
            let id = |name: &str| format!("lfm3.r{rank}.{name}");
            let base_page = usize::try_from(cache.persistent_unit_bytes)?;
            ensure!(
                base_page
                    == mul(
                        full.staging.layers,
                        mul(PAGE_ROWS as usize, full.layout.page.record)?
                    )?,
                "LFM3 BMS must preserve unchanged K1 open records"
            );
            let active = mul(
                usize::try_from(cache.active_state_per_sequence_bytes)?,
                shape.slots,
            )?;
            let base_mark_bytes = usize::try_from(cache.retained_mark_bytes)?;
            let (mark_offset, mark_bytes) = full.mark_extent(base_mark_bytes)?;
            let before_work = workspace::workspace_layout(
                rank,
                world,
                shape.rows,
                shape.context,
                shape.head_rows,
                base,
                scratch,
            )?;
            let workspace = workspace::bms_candidate_workspace_layout(
                rank,
                world,
                shape.rows,
                shape.context,
                shape.head_rows,
                formats,
                scratch,
            )?;
            let launch = BmsLaunchRows {
                rows: shape.rows,
                channels: full.layout.channels,
            };
            let seals = BmsPreparedSealBanks::new(shape.slots, shape.rows)?;
            let mut owners = Vec::new();
            change(
                &mut owners,
                id("full"),
                location,
                Some(full_kv_backing(base_page, shape.pages)?),
                full_kv_backing(full.page_bytes, shape.pages)?,
                Category::Kv,
                "paged KV",
            )?;
            change(
                &mut owners,
                id("active"),
                location,
                Some(active),
                active,
                Category::Kv,
                "convolution and SWA",
            )?;
            change(
                &mut owners,
                id("marks"),
                location,
                Some(mul(base_mark_bytes, shape.mark_slots)?),
                mul(mark_bytes, shape.mark_slots)?,
                Category::Prefix,
                "device prefix marks",
            )?;
            change(
                &mut owners,
                workspace.id().to_owned(),
                location,
                Some(before_work.bytes()),
                workspace.bytes(),
                Category::Workspace,
                "target workspace",
            )?;
            for name in workspace::ORDERED_UPLOADS {
                let before = before_work
                    .view(name)
                    .context("missing legacy upload")?
                    .bytes();
                let after = workspace.view(name).context("missing BMS upload")?.bytes();
                ensure!(before == after, "LFM3 BMS altered legacy upload {name}");
                change(
                    &mut owners,
                    id(&format!("upload.{name}")),
                    p::Location::PINNED,
                    Some(before),
                    after,
                    Category::Staging,
                    "ordered H2D",
                )?;
            }
            // Staging-slot metadata lives in the existing workspace owner.
            // Its NativeLibrary reserved pinned source is independent.
            change(
                &mut owners,
                id(&format!("upload.{}", workspace::BMS_STAGING_SLOTS)),
                p::Location::PINNED,
                None,
                workspace
                    .view(workspace::BMS_STAGING_SLOTS)
                    .context("missing BMS stage slots")?
                    .bytes(),
                Category::Staging,
                "ordered H2D",
            )?;
            for (name, bytes, group, category) in [
                (
                    "bms_staging",
                    full.staging.owner()?.bytes,
                    cuteafd_core::KV_BMS_STAGING_OWNER,
                    Category::Kv,
                ),
                (
                    "bms_launch_rows",
                    launch.owner()?.bytes,
                    cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER,
                    Category::Workspace,
                ),
                (
                    "bms_seal_list",
                    seals.bytes()?,
                    cuteafd_core::KV_BMS_SEAL_LIST_OWNER,
                    Category::Workspace,
                ),
            ] {
                change(
                    &mut owners,
                    id(name),
                    location,
                    None,
                    usize::try_from(bytes)?,
                    category,
                    group,
                )?;
            }
            // A single device owner split into two separately reserved
            // pinned mirrors. No per-layer or per-view reservation.
            for (name, bytes) in [("upload.bms_seal_prefill", seals.prefill_bytes),
                                  ("upload.bms_seal_commit", seals.commit_bytes)] {
                change(&mut owners, id(name), p::Location::PINNED, None,
                    usize::try_from(bytes)?, Category::Staging,
                    cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER)?;
            }
            ranks.push(RankCandidate {
                full,
                active,
                base_mark_bytes,
                mark_offset,
                mark_bytes,
                workspace,
                launch,
                seals,
                owners,
            });
        }

        // Host snapshot payloads sum all rank shards once (no replicated
        // conv or full heads). HostPrefixOwners still owns the actual slabs.
        let mut fingerprint = vec![
            PAGE_ROWS,
            cfg.conv_width as u64,
            cfg.sliding_window as u64,
            cfg.hidden_size as u64,
        ];
        fingerprint.extend(cfg.layer_types.iter().map(|kind| match kind {
            Layer::FullAttention => 0,
            Layer::SlidingAttention => 1,
            Layer::Conv => 2,
        }));
        let kv_heads = cfg.num_key_value_heads / world;
        let identity = PrefixIdentity::new(
            "lfm3_gqa_shortconv_bms_v1",
            KvRecords::gqa_serving_rows(formats.full, kv_heads, cfg.head_dim),
        )
        .with_swa(KvRecords::gqa_serving_rows(
            formats.sliding(),
            kv_heads,
            cfg.head_dim,
        ))
        .with_split(if world == 1 {
            KvSplit::Whole
        } else {
            KvSplit::Heads { ranks: world }
        })
        .with_geometry(&fingerprint);
        let host_geometry = HostCacheGeometry {
            unit_rows: PAGE_ROWS,
            page_bytes: u64::try_from(mul(full.page_bytes, world)?)?,
            mark_bytes: u64::try_from(mul(ranks[0].mark_bytes, world)?)?,
            draft_bytes: 0,
            draft_page_bytes: 0,
        };
        Ok(Self {
            ranks,
            host_geometry,
            identity,
        })
    }

    /// Retained host pool owns its own complete chunks, not a second charge
    /// for each page/mark payload in those chunks.
    pub fn host_prefix_owners(&self, quota: u64) -> Result<Vec<p::Allocation>> {
        Ok(p::serving::HostPrefixOwners {
            quota_bytes: quota,
            chunk_bytes: self.host_geometry.chunk_bytes(),
        }
        .allocations("lfm3.host-prefix", p::serving::ServingOwners::LIFETIME)?)
    }
}

impl RankCandidate {
    /// The candidate after choosing the pool size must exactly equal the
    /// physical solver receipts for these named owners (no double charges).
    pub fn verify_plan(&self, allocations: &[p::Allocation]) -> Result<()> {
        for change in &self.owners {
            let actual: Vec<_> = allocations.iter()
                .filter(|a| a.id == change.after.id && a.view.is_none())
                .map(|a| (a.location, a.bytes)).collect();
            ensure!(actual == [(change.after.location, change.after.bytes)],
                "LFM3 BMS admitted owner mismatch {}", change.after.id);
        }
        Ok(())
    }

    /// Compare against the corresponding existing K1 solver output. All
    /// replaced owners must exist once, and newly introduced IDs must not.
    pub fn verify_base(&self, allocations: &[p::Allocation]) -> Result<()> {
        for change in &self.owners {
            let actual = allocations
                .iter()
                .filter(|a| a.id == change.after.id && a.view.is_none())
                .map(|a| (a.location, a.bytes))
                .collect::<Vec<_>>();
            let expected = change
                .before
                .map(|bytes| (change.after.location, bytes))
                .into_iter()
                .collect::<Vec<_>>();
            ensure!(
                actual == expected,
                "LFM3 BMS base owner mismatch {}: {actual:?} != {expected:?}",
                change.after.id
            );
        }
        Ok(())
    }

    /// Reconcile just this rank's planned physical owner requests with a
    /// selected retained inventory. Views must not be charged independently.
    pub fn reconcile(&self, receipts: &[p::Receipt]) -> Result<()> {
        let expected: BTreeMap<_, _> = self
            .owners
            .iter()
            .map(|c| (c.after.id.as_str(), &c.after))
            .collect();
        ensure!(
            expected.len() == self.owners.len(),
            "duplicate LFM3 BMS owner plan"
        );
        let mut seen = BTreeSet::new();
        let mut ranges: BTreeMap<p::Location, Vec<std::ops::Range<u64>>> = BTreeMap::new();
        for receipt in receipts {
            let a = &receipt.allocation;
            let id = a.id.strip_prefix("retained.").unwrap_or(&a.id);
            ensure!(
                seen.insert(id) && a.view.is_none() && receipt.address != 0,
                "duplicate/alias/empty LFM3 BMS receipt {id}"
            );
            let want = expected
                .get(id)
                .with_context(|| format!("unplanned LFM3 BMS owner {id}"))?;
            ensure!(
                a.location == want.location && a.bytes == want.bytes,
                "LFM3 BMS receipt mismatch {id}"
            );
            let end = receipt
                .address
                .checked_add(a.bytes)
                .context("LFM3 BMS receipt address overflow")?;
            ranges
                .entry(a.location)
                .or_default()
                .push(receipt.address..end);
        }
        ensure!(
            seen.len() == expected.len(),
            "missing LFM3 BMS owner receipt"
        );
        for ranges in ranges.values_mut() {
            ranges.sort_by_key(|r| r.start);
            ensure!(
                ranges.windows(2).all(|r| r[0].end <= r[1].start),
                "overlapping LFM3 BMS physical owners"
            );
        }
        Ok(())
    }
}
