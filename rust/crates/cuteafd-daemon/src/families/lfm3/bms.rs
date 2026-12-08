//! Family-side BMS lifecycle preparation. No allocation or launch is enabled
//! until the rank programs, admission, graph and prefix owners are wired together.
use super::batch::{Placement, Tables};
use crate::shared::{
    bms_kernels::{self, SealOwner, SealPrograms},
    bms_seal::{commit_seals, seal_commits, BmsPageSealer, BmsSeal, PrefillSealer},
    memory::device::Device,
    prefill_pipeline::UnitSegment,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{BmsLaunchRows, BmsPreparedSealBanks, BmsStaging, GqaRowServingLayout, KV_BMS_SEAL_ROWS};
use cuteafd_ffi::programs::Programs;
use cuteafd_loader::families::lfm3::{cache::BmsFullPlan, Layer};
use std::{collections::HashSet, ops::Range};

/// Exact full-layer pool, staging and positional mark views on one rank.
/// Conv and SWA never receive a BMS layer ordinal.
pub(super) struct StoragePlan {
    full: BmsFullPlan,
    ordinal: Vec<Option<usize>>,
    pages: usize,
    pub launch_rows: BmsLaunchRows,
    pub seal_list: BmsPreparedSealBanks,
    pub mark_offset: usize,
    pub mark_bytes: usize,
}

impl StoragePlan {
    pub fn new(
        full: BmsFullPlan,
        kinds: &[Layer],
        pages: usize,
        launch_rows: usize,
        base_mark_bytes: usize,
    ) -> Result<Self> {
        ensure!(pages > 0 && launch_rows > 0, "empty LFM3 BMS backing");
        let mut layers = 0;
        let ordinal = kinds
            .iter()
            .map(|kind| {
                (*kind == Layer::FullAttention).then(|| {
                    let i = layers;
                    layers += 1;
                    i
                })
            })
            .collect();
        ensure!(
            layers == full.staging.layers
                && full.layout.channels == full.staging.channels
                && full.layout.page.stride().checked_mul(layers) == Some(full.page_bytes),
            "LFM3 BMS layout and full-layer count mismatch"
        );
        full.page_bytes
            .checked_mul(pages)
            .context("LFM3 BMS pool overflow")?;
        let launch_rows = BmsLaunchRows {
            rows: launch_rows,
            channels: full.layout.channels,
        };
        launch_rows.bytes()?;
        let seal_list = BmsPreparedSealBanks::new(full.staging.slots, launch_rows.rows)?;
        seal_list.bytes()?;
        let (mark_offset, mark_bytes) = full.mark_extent(base_mark_bytes)?;
        Ok(Self {
            full,
            ordinal,
            pages,
            launch_rows,
            seal_list,
            mark_offset,
            mark_bytes,
        })
    }

    pub fn full_layout(&self) -> cuteafd_ffi::lfm3::BmsFullLayout {
        self.full.layout
    }

    pub fn staging(&self) -> BmsStaging {
        self.full.staging
    }

    pub fn seal_owner(&self, format: GqaRowServingLayout, world: usize) -> Result<SealOwner> {
        let layout = format.bms_layout().context("missing LFM3 BMS layout")?;
        ensure!(
            matches!(world, 1 | 2) && !layout.rotated(),
            "unsupported LFM3 BMS owner"
        );
        let owner = SealOwner::Rows {
            layout,
            kv_heads: 4 / world,
            k_dim: 128,
            v_dim: 128,
        };
        self.validate_owner(owner)?;
        Ok(owner)
    }

    pub fn validate_owner(&self, owner: SealOwner) -> Result<()> {
        let geometry = owner.geometry();
        ensure!(
            matches!(owner, SealOwner::Rows { layout, .. } if !layout.rotated())
                && geometry.channels == self.full.layout.channels
                && geometry.page == self.full.layout.page,
            "LFM3 BMS seal owner differs from full-layer storage"
        );
        Ok(())
    }

    /// Use the shared r5 bind path to load both sealer modules before any
    /// startup memory sample, once the exact native role is exported.
    pub fn bind_seals<'a>(
        &self,
        device: Device<'a>,
        programs: &Programs<'a>,
        format: GqaRowServingLayout,
        world: usize,
    ) -> Result<SealPrograms<'a>> {
        let owner = self.seal_owner(format, world)?;
        bms_kernels::bind_seals(
            device,
            programs,
            &format!("lfm3_tp{world}"),
            format.program_suffix(),
            owner,
        )
    }

    /// Dense physical GQA-only ordinal, also used by slot-major staging.
    fn ordinal(&self, layer: usize) -> Result<usize> {
        self.ordinal
            .get(layer)
            .copied()
            .flatten()
            .context("LFM3 layer has no BMS storage")
    }

    pub fn layer_pool(&self, layer: usize) -> Result<Range<usize>> {
        let extent = self.pages * self.full.layout.page.stride();
        let start = self.ordinal(layer)? * extent;
        Ok(start..start + extent)
    }

    /// Host offload and full COW include the headers. Partial COW carries all
    /// block headers separately, not stale uncommitted token records.
    pub fn page_ranges(&self, layer: usize, page: usize, rows: usize) -> Result<Vec<Range<usize>>> {
        let layout = self.full.layout.page;
        ensure!(
            page < self.pages && (1..=layout.rows).contains(&rows),
            "invalid LFM3 BMS page copy"
        );
        let base = self.layer_pool(layer)?.start + page * layout.stride();
        if rows == layout.rows {
            return Ok(vec![base..base + layout.stride()]);
        }
        Ok(vec![
            base..base + rows * layout.record,
            base + layout.header_offset(0)..base + layout.stride(),
        ])
    }

    /// Header range to zero for a fresh open page before the first writer;
    /// never clear a restored COW page's records.
    pub fn page_headers(&self, layer: usize, page: usize) -> Result<Range<usize>> {
        let layout = self.full.layout.page;
        ensure!(page < self.pages, "invalid LFM3 BMS page");
        let base = self.layer_pool(layer)?.start + page * layout.stride();
        Ok(base + layout.header_offset(0)..base + layout.stride())
    }

    /// The writer/sealer base for layer's slot zero; the rank-wide runtime
    /// slot stride comes from BmsStaging, not this one layer's byte extent.
    pub fn staging_layer(&self, slot: usize, layer: usize) -> Result<Range<usize>> {
        let start = self
            .full
            .staging
            .offset(slot, self.ordinal(layer)?)
            .context("LFM3 BMS staging slot out of range")?;
        Ok(start..start + self.full.staging.layer_bytes()?)
    }

    /// Copy one complete slot to/from its fixed-width mark segment. Capture
    /// zeros every stale range in the *saved* segment before publication.
    pub fn mark_copy(&self, slot: usize) -> Result<(Range<usize>, Range<usize>)> {
        let start = self
            .full
            .staging
            .offset(slot, 0)
            .context("LFM3 BMS mark slot out of range")?;
        let bytes = self.full.staging.slot_bytes()?;
        Ok((start..start + bytes, self.mark_offset..self.mark_bytes))
    }

    pub fn mark_clear(&self, len: usize) -> impl Iterator<Item = Range<usize>> + '_ {
        self.full
            .staging
            .mark_segment()
            .stale(len)
            .map(|r| self.mark_offset + r.start..self.mark_offset + r.end)
    }
}

/// One packed prefill launch: writer slots are -1 for padding and for pages
/// sealed directly from the launch rows. The latter still write the packed
/// BF16 launch-row buffer through the native writer.
pub(super) struct PrefillPlan {
    pub staging_slots: Vec<i32>,
    seals: PrefillSealer,
}

fn member_slots<'a>(
    tables: &Tables,
    members: &[UnitSegment],
    placement: impl Fn(usize) -> Result<Placement<'a>>,
    mut visit: impl FnMut(&UnitSegment, i32, &[u32]) -> Result<()>,
) -> Result<()> {
    let mut row_end = 0;
    let mut slots = HashSet::new();
    for member in members {
        ensure!(
            member.rows.start == row_end
                && !member.rows.is_empty()
                && member.rows.end <= tables.positions.len()
                && member.rows.len() == member.tokens.len(),
            "invalid LFM3 BMS packed member"
        );
        let p = placement(member.sequence)?;
        let slot = i32::try_from(p.slot)?;
        ensure!(slots.insert(slot), "duplicate LFM3 BMS sequence slot");
        for (row, position) in member.rows.clone().zip(member.tokens.clone()) {
            let page = *p
                .pages
                .get(position / KV_BMS_SEAL_ROWS)
                .context("missing LFM3 BMS page")?;
            let address =
                i64::from(page) * KV_BMS_SEAL_ROWS as i64 + (position % KV_BMS_SEAL_ROWS) as i64;
            ensure!(
                tables.positions.get(row) == Some(&i64::try_from(position)?)
                    && tables.state_slots.get(row) == Some(&slot)
                    && tables.full_slots.get(row) == Some(&address),
                "LFM3 BMS member differs from validated row tables"
            );
        }
        visit(member, slot, p.pages)?;
        row_end = member.rows.end;
    }
    ensure!(
        !members.is_empty()
            && tables.positions[row_end..].iter().all(|&p| p == -1)
            && tables
                .full_slots
                .get(row_end..)
                .is_some_and(|slots| slots.iter().all(|&p| p == -1))
            && tables
                .state_slots
                .get(row_end..)
                .is_some_and(|slots| slots.iter().all(|&p| p == -1)),
        "LFM3 BMS padding contains live rows"
    );
    Ok(())
}

impl PrefillPlan {
    /// `call_end` is the whole call frontier for each sequence, never the
    /// packed unit's end. A resumed mid-page unit cannot straddle a page.
    pub fn new<'a>(
        tables: &Tables,
        members: &[UnitSegment],
        placement: impl Fn(usize) -> Result<Placement<'a>>,
        call_end: impl Fn(usize) -> Result<usize>,
    ) -> Result<Self> {
        let mut seals = PrefillSealer::default();
        let mut staging_slots = vec![-1; tables.positions.len()];
        member_slots(tables, members, placement, |m, slot, pages| {
            let end = call_end(m.sequence)?;
            seals.member(
                slot,
                pages,
                KV_BMS_SEAL_ROWS,
                m.tokens.clone(),
                end,
                m.rows.start,
            )?;
            for (row, position) in m.rows.clone().zip(m.tokens.clone()) {
                if cuteafd_core::prefill_stages(position, &m.tokens, end) {
                    staging_slots[row] = slot;
                }
            }
            Ok(())
        })?;
        Ok(Self {
            staging_slots,
            seals,
        })
    }

    pub fn before_attention(&self, sealer: &dyn BmsPageSealer, layer: usize) -> Result<()> {
        self.seals.before_attention(sealer, layer)
    }

    pub fn after_attention(&self, sealer: &dyn BmsPageSealer, layer: usize) -> Result<()> {
        self.seals.after_attention(sealer, layer)
    }
}

/// Decode (including eager teacher-forced scoring) must stop at the current
/// open page boundary. Execute only the accepted/committed lengths; no commit
/// seal is embedded inside a captured forward graph.
pub(super) struct DecodePlan {
    pub staging_slots: Vec<i32>,
    commits: Vec<BmsSeal>,
    frontiers: Vec<(i32, usize)>,
}

impl DecodePlan {
    pub fn new<'a>(
        tables: &Tables,
        members: &[UnitSegment],
        placement: impl Fn(usize) -> Result<Placement<'a>>,
    ) -> Result<Self> {
        let mut commits = Vec::new();
        let mut frontiers = Vec::new();
        let mut staging_slots = vec![-1; tables.positions.len()];
        member_slots(tables, members, placement, |m, slot, pages| {
            ensure!(
                m.tokens.start / KV_BMS_SEAL_ROWS == (m.tokens.end - 1) / KV_BMS_SEAL_ROWS,
                "LFM3 BMS append must split and commit at the open page boundary"
            );
            staging_slots[m.rows.clone()].fill(slot);
            frontiers.push((slot, m.tokens.end));
            commits.extend(commit_seals(
                slot,
                pages,
                KV_BMS_SEAL_ROWS,
                m.tokens.start,
                m.tokens.end,
            )?);
            Ok(())
        })?;
        Ok(Self {
            staging_slots,
            commits,
            frontiers,
        })
    }

    /// Call after the successful full append commits, before another writer.
    pub fn commit(&self, sealer: &dyn BmsPageSealer) -> Result<()> {
        seal_commits(sealer, &self.commits)
    }

    /// All target rows must actually have committed; LFM3 has no draft path.
    /// The backend supplies the observed position of each committed slot.
    fn commit_at(&self, committed: &[(i32, usize)], sealer: &dyn BmsPageSealer) -> Result<()> {
        ensure!(
            committed == self.frontiers,
            "LFM3 BMS commit differs from prepared append"
        );
        self.commit(sealer)
    }
}

/// One validated ungraphed unit and its exact immutable row tables. Construct
/// from the same placement/member spans used to build the native tables.
pub(super) struct PreparedStep<'a> {
    tables: &'a Tables,
    phase: Phase,
}

enum Phase {
    Prefill(PrefillPlan),
    Decode(DecodePlan),
}

impl<'a> PreparedStep<'a> {
    pub fn prefill<'p>(
        tables: &'a Tables,
        members: &[UnitSegment],
        placement: impl Fn(usize) -> Result<Placement<'p>>,
        call_end: impl Fn(usize) -> Result<usize>,
    ) -> Result<Self> {
        ensure!(
            !tables.decode,
            "LFM3 BMS prefill requires prefill row tables"
        );
        let phase = Phase::Prefill(PrefillPlan::new(tables, members, placement, call_end)?);
        Ok(Self { tables, phase })
    }

    pub fn decode<'p>(
        tables: &'a Tables,
        members: &[UnitSegment],
        placement: impl Fn(usize) -> Result<Placement<'p>>,
    ) -> Result<Self> {
        ensure!(tables.decode, "LFM3 BMS decode requires decode row tables");
        let phase = Phase::Decode(DecodePlan::new(tables, members, placement)?);
        Ok(Self { tables, phase })
    }

    pub fn prefill_seals(&self) -> Option<&PrefillSealer> {
        match &self.phase { Phase::Prefill(plan) => Some(&plan.seals), _ => None }
    }

    pub fn commit_seals(&self) -> Option<&[BmsSeal]> {
        match &self.phase { Phase::Decode(plan) => Some(&plan.commits), _ => None }
    }

    pub fn tables(&self) -> &Tables {
        self.tables
    }
    pub fn is_prefill(&self) -> bool {
        matches!(self.phase, Phase::Prefill(_))
    }
    pub fn staging_slots(&self) -> &[i32] {
        match &self.phase {
            Phase::Prefill(plan) => &plan.staging_slots,
            Phase::Decode(plan) => &plan.staging_slots,
        }
    }

    pub fn before_attention(&self, sealer: &dyn BmsPageSealer, layer: usize) -> Result<()> {
        if let Phase::Prefill(plan) = &self.phase {
            plan.before_attention(sealer, layer)?;
        }
        Ok(())
    }
    pub fn after_attention(&self, sealer: &dyn BmsPageSealer, layer: usize) -> Result<()> {
        if let Phase::Prefill(plan) = &self.phase {
            plan.after_attention(sealer, layer)?;
        }
        Ok(())
    }
    pub fn validate_commit(&self, committed: &[(i32, usize)]) -> Result<()> {
        match &self.phase {
            Phase::Prefill(_) => ensure!(committed.is_empty(), "prefill has no decode commit list"),
            Phase::Decode(plan) => ensure!(
                committed == plan.frontiers,
                "LFM3 BMS commit differs from prepared append"
            ),
        }
        Ok(())
    }

    pub fn commit_decode(
        &self,
        committed: &[(i32, usize)],
        sealer: &dyn BmsPageSealer,
    ) -> Result<()> {
        let Phase::Decode(plan) = &self.phase else {
            anyhow::bail!("prefill seals belong around layer attention, not commit");
        };
        plan.commit_at(committed, sealer)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::bms_seal::{RecordingSealer, SealSite, FROM_STAGING};
    use cuteafd_core::{BmsStaging, GqaRowServingLayout};
    use cuteafd_ffi::lfm3::BmsFullLayout;

    fn member(sequence: usize, rows: Range<usize>, tokens: Range<usize>) -> UnitSegment {
        UnitSegment {
            sequence,
            rows,
            tokens,
            prompt_end: false,
            snapshot: false,
            head: false,
        }
    }

    #[test]
    fn packed_prefill_uses_whole_call_end_and_launch_offsets() -> Result<()> {
        let members = [member(0, 0..128, 0..128), member(1, 128..129, 63..64)];
        let a = [3, 5];
        let b = [7, 8];
        let placement = |seq| {
            Ok(Placement {
                slot: seq,
                pages: if seq == 0 { &a } else { &b },
            })
        };
        let ring = cuteafd_core::prefix::swa_ring(256, 192, 64).unwrap();
        let tables = Tables::new(&members, 132, 1024, ring, 12, 2, placement)?;
        let plan = PrefillPlan::new(&tables, &members, placement, |s| {
            Ok(if s == 0 { 128 } else { 100 })
        })?;
        assert_eq!(&plan.staging_slots[..64], &[-1; 64]);
        assert_eq!(&plan.staging_slots[64..128], &[0; 64]);
        assert_eq!(&plan.staging_slots[128..], &[1, -1, -1, -1]);
        let recorder = RecordingSealer::default();
        plan.before_attention(&recorder, 4)?;
        plan.after_attention(&recorder, 4)?;
        let launches = recorder.launches.borrow();
        assert_eq!(
            launches.as_slice(),
            &[
                (
                    SealSite::PrefillBefore { layer: 4 },
                    vec![
                        BmsSeal {
                            slot: 0,
                            unit: 3,
                            row: 0,
                            start: 0
                        },
                        BmsSeal {
                            slot: 1,
                            unit: 7,
                            row: 0,
                            start: FROM_STAGING
                        },
                    ]
                ),
                (
                    SealSite::PrefillAfter { layer: 4 },
                    vec![BmsSeal {
                        slot: 0,
                        unit: 5,
                        row: 0,
                        start: FROM_STAGING
                    },]
                ),
            ]
        );
        // Same aligned chunk, but it is not the final unit of the first call.
        let nonterminal = PrefillPlan::new(&tables, &members, placement, |_| Ok(192))?;
        assert_eq!(&nonterminal.staging_slots[..128], &[-1; 128]);
        Ok(())
    }

    #[test]
    fn decode_seals_only_committed_crossing_and_refuses_straddled_append() -> Result<()> {
        let pages = [5, 6];
        let placement = |_| {
            Ok(Placement {
                slot: 0,
                pages: &pages,
            })
        };
        let ring = cuteafd_core::prefix::swa_ring(256, 64, 64).unwrap();
        for (tokens, expected) in [(61..63, false), (61..64, true), (63..65, false)] {
            let members = [member(0, 0..tokens.len(), tokens.clone())];
            let tables = Tables::new(&members, 4, 1024, ring, 12, 1, placement)?;
            let plan = DecodePlan::new(&tables, &members, placement);
            if tokens.end > 64 {
                ensure!(
                    plan.is_err(),
                    "multi-page append must be split before writing"
                );
                continue;
            }
            let plan = plan?;
            assert!(plan.staging_slots[..tokens.len()].iter().all(|&x| x == 0));
            assert!(plan.staging_slots[tokens.len()..].iter().all(|&x| x == -1));
            let sealer = RecordingSealer::default();
            plan.commit(&sealer)?;
            let commits = sealer.launches.borrow();
            if expected {
                assert_eq!(
                    commits.as_slice(),
                    &[(
                        SealSite::Commit,
                        vec![BmsSeal {
                            slot: 0,
                            unit: 5,
                            row: 0,
                            start: FROM_STAGING
                        }]
                    )]
                );
            } else {
                assert!(commits.is_empty());
            }
        }
        Ok(())
    }

    #[test]
    fn prepared_step_routes_prefill_and_accepts_only_exact_committed_decode() -> Result<()> {
        let pages = [5, 6];
        let placement = |_| {
            Ok(Placement {
                slot: 0,
                pages: &pages,
            })
        };
        let ring = cuteafd_core::prefix::swa_ring(256, 128, 64).unwrap();
        let members = [member(0, 0..1, 63..64)];
        let mut tables = Tables::new(&members, 4, 1024, ring, 12, 1, placement)?;
        let recorder = RecordingSealer::default();

        let prefill = PreparedStep::prefill(&tables, &members, placement, |_| Ok(64))?;
        assert!(prefill.is_prefill());
        assert_eq!(prefill.staging_slots(), [0, -1, -1, -1]);
        assert!(std::ptr::eq(prefill.tables(), &tables));
        prefill.before_attention(&recorder, 4)?;
        assert!(recorder.launches.borrow().is_empty());
        prefill.after_attention(&recorder, 4)?;
        assert_eq!(recorder.launches.borrow().len(), 1);
        assert!(prefill.commit_decode(&[(0, 64)], &recorder).is_err());
        assert!(PreparedStep::decode(&tables, &members, placement).is_err());
        drop(prefill);

        tables.decode = true;
        let decode = PreparedStep::decode(&tables, &members, placement)?;
        assert!(!decode.is_prefill());
        recorder.launches.borrow_mut().clear();
        decode.before_attention(&recorder, 4)?;
        decode.after_attention(&recorder, 4)?;
        assert!(recorder.launches.borrow().is_empty());
        assert!(decode.commit_decode(&[(0, 63)], &recorder).is_err());
        assert!(decode.commit_decode(&[(1, 64)], &recorder).is_err());
        assert!(recorder.launches.borrow().is_empty());
        decode.commit_decode(&[(0, 64)], &recorder)?;
        assert_eq!(
            recorder.launches.borrow().as_slice(),
            &[(
                SealSite::Commit,
                vec![BmsSeal {
                    slot: 0,
                    unit: 5,
                    row: 0,
                    start: FROM_STAGING
                }]
            )]
        );
        drop(decode);
        tables.full_slots[3] = 0; // negative position alone is not a safe writer sentinel.
        assert!(PreparedStep::decode(&tables, &members, placement).is_err());
        Ok(())
    }

    #[test]
    fn full_layer_storage_owns_header_copy_and_clears_stale_mark_rows() -> Result<()> {
        let kinds = [
            Layer::Conv,
            Layer::FullAttention,
            Layer::SlidingAttention,
            Layer::FullAttention,
        ];
        for world in [1, 2] {
            for layout in [GqaRowServingLayout::I4m, GqaRowServingLayout::I8I4m] {
                let format = layout;
                let layout = BmsFullLayout::new(format, world)?;
                let full = BmsFullPlan {
                    layout,
                    page_bytes: 2 * layout.page.stride(),
                    staging: BmsStaging::new(3, 2, layout.channels, 2)?,
                };
                let storage = StoragePlan::new(full, &kinds, 12, 128, 17)?;
                let seal = storage.seal_owner(format, world)?;
                assert_eq!(seal.geometry().page, layout.page);
                assert_eq!(seal.channels(), layout.channels);
                assert!(storage.seal_owner(format, 3).is_err());
                assert!(storage
                    .seal_owner(format, if world == 1 { 2 } else { 1 })
                    .is_err());
                let stride = layout.page.stride();
                assert_eq!(storage.layer_pool(1)?, 0..12 * stride);
                assert_eq!(storage.layer_pool(3)?, 12 * stride..24 * stride);
                assert!(storage.layer_pool(0).is_err());
                assert!(storage.layer_pool(2).is_err());
                assert_eq!(
                    storage.page_ranges(3, 2, 64)?,
                    vec![14 * stride..15 * stride]
                );
                let partial = storage.page_ranges(3, 2, 15)?;
                assert_eq!(
                    partial,
                    vec![
                        14 * stride..14 * stride + 15 * layout.page.record,
                        14 * stride + 64 * layout.page.record..15 * stride
                    ]
                );
                assert_eq!(storage.page_headers(3, 2)?, partial[1]);
                let layer_bytes = full.staging.layer_bytes()?;
                assert_eq!(
                    storage.staging_layer(2, 3)?,
                    5 * layer_bytes..6 * layer_bytes
                );
                let (live, saved) = storage.mark_copy(1)?;
                assert_eq!(live, 2 * layer_bytes..4 * layer_bytes);
                assert_eq!(saved, 32..32 + 2 * layer_bytes);
                let row_bytes = layout.channels * 2;
                assert_eq!(
                    storage.mark_clear(65).collect::<Vec<_>>(),
                    vec![
                        32 + row_bytes..32 + layer_bytes,
                        32 + layer_bytes + row_bytes..32 + 2 * layer_bytes
                    ]
                );
                assert_eq!(
                    storage.mark_clear(64).collect::<Vec<_>>(),
                    vec![32..32 + layer_bytes, 32 + layer_bytes..32 + 2 * layer_bytes]
                );
                assert_eq!(storage.launch_rows.owner()?.bytes as usize, 128 * row_bytes);
                assert_eq!(storage.seal_list.prefill_bytes, 40);
                assert_eq!(storage.seal_list.commit_bytes, 24);
                assert_eq!(storage.seal_list.bytes()?, 64);
            }
        }
        Ok(())
    }
}
