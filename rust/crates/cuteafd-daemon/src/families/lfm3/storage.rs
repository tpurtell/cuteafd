//! Physical cache planes. Prefix marks use logical window order and preserve every recurrent byte.
use super::bms::StoragePlan;
use crate::shared::{
    bms_kernels::{self, PreparedRankSealer, SealLayer, SealPrograms},
    memory::{
        device::{Allocation, Device, Stream},
        receipts::Inventory,
    },
    prefix::view,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{memory_layout::Tag, prefix::AppendRing, KvRecords, KvSplit, PrefixIdentity};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::families::lfm3::{
    bms_admission::{CandidateAdmission, RequestShape},
    cache::{KvFormats, PAGE_ROWS},
    Config, Layer,
};
use std::{ops::Range, rc::Rc};

pub enum Plane {
    Paged {
        start: usize,
        record: usize,
    },
    Sliding {
        start: usize,
        mark: usize,
        record: usize,
    },
    Conv {
        start: usize,
        mark: usize,
        bytes: usize,
    },
}

pub struct CacheLayout {
    pub layers: Vec<Plane>,
    pub ring: AppendRing,
    pub page_bytes: usize,
    pub active: usize,
    pub mark_bytes: usize,
    pub identity: PrefixIdentity,
    pub pages: usize,
    pub slots: usize,
    pub(super) bms: Option<StoragePlan>,
}

fn size(n: usize, stride: usize) -> Result<usize> {
    n.checked_mul(stride).context("LFM3 cache extent overflow")
}

fn reserve(cursor: &mut usize, bytes: usize) -> Result<usize> {
    let start = *cursor;
    *cursor = start
        .checked_add(bytes)
        .context("LFM3 cache plane overflow")?;
    Ok(start)
}

impl CacheLayout {
    pub fn new(
        cfg: &Config,
        formats: KvFormats,
        ranks: usize,
        step: usize,
        pages: usize,
        slots: usize,
    ) -> Result<Self> {
        ensure!(
            pages > 0 && slots > 0 && step > 0,
            "invalid LFM3 pool geometry"
        );
        let expected = cfg.cache_geometry(formats, ranks, step as u64)?;
        let kv_heads = cfg.num_key_value_heads / ranks;
        let full = formats.full.record_bytes(kv_heads, cfg.head_dim);
        let sliding = formats.sliding().record_bytes(kv_heads, cfg.head_dim);
        let conv = size(cfg.conv_width, size(cfg.hidden_size / ranks, 2)?)?;
        let mut layers = Vec::with_capacity(cfg.layer_types.len());
        let ring =
            cuteafd_core::prefix::swa_ring(cfg.sliding_window as u64, step as u64, PAGE_ROWS)
                .context("LFM3 ring overflow")?;
        let (mut page_pool, mut active, mut mark_bytes) = (0, 0, 0);
        let mut fingerprint = vec![
            PAGE_ROWS,
            cfg.conv_width as u64,
            cfg.sliding_window as u64,
            cfg.hidden_size as u64,
        ];
        for kind in &cfg.layer_types {
            layers.push(match kind {
                Layer::FullAttention => {
                    fingerprint.push(0);
                    Plane::Paged {
                        record: full,
                        start: reserve(
                            &mut page_pool,
                            size(pages, size(PAGE_ROWS as usize, full)?)?,
                        )?,
                    }
                }
                Layer::SlidingAttention => {
                    fingerprint.push(1);
                    Plane::Sliding {
                        record: sliding,
                        start: reserve(
                            &mut active,
                            size(slots, size(usize::try_from(ring.rows)?, sliding)?)?,
                        )?,
                        mark: reserve(&mut mark_bytes, size(cfg.sliding_window, sliding)?)?,
                    }
                }
                Layer::Conv => {
                    fingerprint.push(2);
                    Plane::Conv {
                        bytes: conv,
                        start: reserve(&mut active, size(slots, conv)?)?,
                        mark: reserve(&mut mark_bytes, conv)?,
                    }
                }
            });
        }
        let rank = &expected.ranks[0];
        ensure!(
            page_pool / pages == usize::try_from(rank.persistent_unit_bytes)?
                && active / slots == usize::try_from(rank.active_state_per_sequence_bytes)?
                && mark_bytes == usize::try_from(rank.retained_mark_bytes)?,
            "LFM3 device planes disagree with cache admission"
        );
        let identity = PrefixIdentity::new(
            "lfm3_gqa_shortconv_v1",
            KvRecords::gqa_serving_rows(formats.full, kv_heads, cfg.head_dim),
        )
        .with_swa(KvRecords::gqa_serving_rows(
            formats.sliding(),
            kv_heads,
            cfg.head_dim,
        ))
        .with_split(if ranks == 1 {
            KvSplit::Whole
        } else {
            KvSplit::Heads { ranks }
        })
        .with_geometry(&fingerprint);
        Ok(Self {
            layers,
            ring,
            page_bytes: page_pool / pages,
            active,
            mark_bytes,
            identity,
            pages,
            slots,
            bms: None,
        })
    }

    /// Private candidate layout from the explicit family-only admission plan.
    /// Public CacheLayout::new still refuses BMS before allocation.
    pub(super) fn new_bms_candidate(
        cfg: &Config,
        formats: KvFormats,
        world: usize,
        rank: usize,
        shape: RequestShape,
        candidate: &CandidateAdmission,
    ) -> Result<Self> {
        ensure!(
            candidate.ranks.len() == world && rank < world,
            "LFM3 BMS rank plan mismatch"
        );
        let admitted = &candidate.ranks[rank];
        let expected = cfg.bms_full_plan(formats.full, world, shape.slots, shape.decode_rows)?;
        ensure!(
            expected.layout == admitted.full.layout
                && expected.staging == admitted.full.staging
                && expected.page_bytes == admitted.full.page_bytes,
            "LFM3 BMS owner geometry mismatch"
        );
        let mut base = formats;
        base.full = match formats.full {
            cuteafd_core::GqaRowServingLayout::I4m => cuteafd_core::GqaRowServingLayout::I4,
            cuteafd_core::GqaRowServingLayout::I8I4m => cuteafd_core::GqaRowServingLayout::I8I4,
            _ => anyhow::bail!("LFM3 BMS candidate expects unrotated full pages"),
        };
        let mut layout = Self::new(cfg, base, world, shape.rows, shape.pages, shape.slots)?;
        let plan = StoragePlan::new(
            expected,
            &cfg.layer_types,
            shape.pages,
            shape.rows,
            layout.mark_bytes,
        )?;
        ensure!(
            layout.active == admitted.active
                && layout.mark_bytes == admitted.base_mark_bytes
                && plan.mark_offset == layout.mark_bytes
                && plan.mark_offset == admitted.mark_offset
                && plan.mark_bytes == admitted.mark_bytes
                && plan.launch_rows == admitted.launch
                && plan.seal_list == admitted.seals,
            "LFM3 BMS physical cache layout differs from admission"
        );
        for (index, plane) in layout.layers.iter_mut().enumerate() {
            if let Plane::Paged { start, record } = plane {
                ensure!(
                    *record == expected.layout.page.record,
                    "LFM3 BMS record mismatch"
                );
                *start = plan.layer_pool(index)?.start;
            }
        }
        layout.page_bytes = expected.page_bytes;
        layout.mark_bytes = plan.mark_bytes;
        layout.identity = candidate.identity;
        layout.bms = Some(plan);
        Ok(layout)
    }

    /// Exact full page or partial tail spans; BMS includes the header
    /// separately for a partial tail and a contiguous whole page otherwise.
    pub fn page_ranges(&self, layer: usize, page: usize, rows: usize) -> Result<Vec<Range<usize>>> {
        ensure!(
            page < self.pages && (1..=PAGE_ROWS as usize).contains(&rows),
            "LFM3 page copy exceeds admitted pool"
        );
        if let Some(plan) = &self.bms {
            return plan.page_ranges(layer, page, rows);
        }
        match *self.layers.get(layer).context("missing LFM3 layer")? {
            Plane::Paged { start, record } => {
                let base = start + page * PAGE_ROWS as usize * record;
                Ok(vec![base..base + rows * record])
            }
            _ => anyhow::bail!("LFM3 layer has no full page"),
        }
    }

    /// One copy for each conv history, plus up to two contiguous spans for each
    /// visible window. Mark offsets begin at zero even after physical ring wrap.
    pub fn mark_copies(
        &self,
        slot: usize,
        len: usize,
    ) -> Result<Vec<(Range<usize>, Range<usize>)>> {
        ensure!(slot < self.slots, "invalid LFM3 live sequence slot");
        let mut spans = Vec::new();
        for plane in &self.layers {
            match *plane {
                Plane::Conv { start, mark, bytes } => {
                    let from = start + slot * bytes;
                    spans.push((from..from + bytes, mark..mark + bytes));
                }
                Plane::Sliding {
                    start,
                    mark,
                    record,
                } => {
                    for run in self.ring.visible(len as u64) {
                        let live =
                            start + (slot * self.ring.rows as usize + run.slot as usize) * record;
                        let saved = mark + run.offset as usize * record;
                        let bytes = size(run.rows as usize, record)?;
                        spans.push((live..live + bytes, saved..saved + bytes));
                    }
                }
                Plane::Paged { .. } => {}
            }
        }
        Ok(spans)
    }
}

pub(super) struct BmsAllocations<'a> {
    pub staging: Allocation<'a>,
    pub launch_rows: Allocation<'a>,
    pub seal_list: Allocation<'a>,
}

pub struct Cache<'a> {
    pub layout: CacheLayout,
    pub paged: Rc<Allocation<'a>>,
    pub live: Rc<Allocation<'a>>,
    pub marks: Option<Rc<Allocation<'a>>>,
    pub mark_slots: usize,
    pub(super) bms: Option<BmsAllocations<'a>>,
}
impl<'a> Cache<'a> {
    pub fn inventory(&self, inv: &mut Inventory<'_>, rank: usize) -> Result<()> {
        self.paged.inventory(inv, &format!("lfm3.r{rank}.full"))?;
        self.live.inventory(inv, &format!("lfm3.r{rank}.active"))?;
        if let Some(marks) = &self.marks {
            marks.inventory(inv, &format!("lfm3.r{rank}.marks"))?;
        }
        if let Some(bms) = &self.bms {
            bms.staging
                .inventory(inv, &format!("lfm3.r{rank}.bms_staging"))?;
            bms.launch_rows
                .inventory(inv, &format!("lfm3.r{rank}.bms_launch_rows"))?;
            bms.seal_list
                .inventory(inv, &format!("lfm3.r{rank}.bms_seal_list"))?;
        }
        Ok(())
    }
    pub fn new(device: Device<'a>, layout: CacheLayout, mark_slots: usize) -> Result<Self> {
        let alloc = |bytes, tag| Allocation::new(device, bytes, tag).map(Rc::new);
        // The admitted backing: the pages plus the 2 MiB tail the driver commits anyway.
        let paged = alloc(
            cuteafd_loader::placement::families::lfm3::full_kv_backing(
                layout.page_bytes,
                layout.pages,
            )?,
            Tag::kv("lfm3/full"),
        )?;
        let live = alloc(layout.active, Tag::kv("lfm3/conv-and-swa"))?;
        let marks = (mark_slots > 0)
            .then(|| {
                alloc(
                    size(mark_slots, layout.mark_bytes)?,
                    Tag::prefix("lfm3/marks"),
                )
            })
            .transpose()?;
        let bms = layout
            .bms
            .as_ref()
            .map(|plan| -> Result<_> {
                Ok(BmsAllocations {
                    staging: Allocation::new(
                        device,
                        usize::try_from(plan.staging().bytes()?)?,
                        Tag::kv("kv bms open pages"),
                    )?,
                    launch_rows: Allocation::new(
                        device,
                        usize::try_from(plan.launch_rows.bytes()?)?,
                        Tag::workspace("kv bms launch rows"),
                    )?,
                    seal_list: {
                        let _owner = cuteafd_ffi::memory_ledger::owner(cuteafd_core::KV_BMS_SEAL_LIST_OWNER);
                        let allocation = Allocation::new(device, usize::try_from(plan.seal_list.bytes()?)?,
                            Tag::workspace("kv bms seal list"))?;
                        let snapshot = cuteafd_ffi::memory_ledger::snapshot();
                        let bytes = snapshot.by_owner(cuteafd_ffi::memory_ledger::Space::Device, device.id)
                            .get(cuteafd_core::KV_BMS_SEAL_LIST_OWNER).copied().unwrap_or(0);
                        let count: usize = snapshot.rows.iter().filter(|row|
                            row.key.space == cuteafd_ffi::memory_ledger::Space::Device
                            && row.key.device == device.id && row.key.owner == Some(cuteafd_core::KV_BMS_SEAL_LIST_OWNER))
                            .map(|row| row.allocations).sum();
                        ensure!(bytes as u64 == plan.seal_list.bytes()? && count == 1,
                            "LFM3 prepared seal list allocation differs from admission");
                        allocation
                    },
                })
            })
            .transpose()?;
        Ok(Self {
            layout,
            paged,
            live,
            marks,
            mark_slots,
            bms,
        })
    }

    /// Bind a rank's real r5 sealer over retained, already-admitted storage.
    /// The caller loads the modules before sampling free memory.
    ///
    /// # Safety
    /// Cache and stream owners must outlive the returned RankSealer and all
    /// enqueued work. Drain the stream before either owner retires.
    pub(super) unsafe fn rank_sealer(
        &self,
        stream: &Stream<'a>,
        programs: SealPrograms<'a>,
    ) -> Result<PreparedRankSealer<'a>> {
        let plan = self
            .layout
            .bms
            .as_ref()
            .context("LFM3 has no BMS cache plan")?;
        let bms = self.bms.as_ref().context("LFM3 has no BMS allocations")?;
        plan.validate_owner(programs.owner)?;
        ensure!(
            stream.device.id == self.paged.device.id,
            "LFM3 BMS stream not on cache device"
        );
        let mut layers = Vec::with_capacity(self.layout.layers.len());
        for (index, layer) in self.layout.layers.iter().enumerate() {
            layers.push(if matches!(layer, Plane::Paged { .. }) {
                let range = plan.staging_layer(0, index)?;
                Some(SealLayer {
                    staging: view(bms.staging.buffer, range.start, range.len())?.ptr,
                    rows: bms.launch_rows.buffer.ptr,
                    pools: vec![self.layer(index)?],
                })
            } else {
                None
            });
        }
        // SAFETY: owner/range checks above and the caller's lifetime contract.
        unsafe {
            PreparedRankSealer::new(
                stream.device,
                stream.raw,
                programs,
                view(bms.seal_list.buffer, 0, usize::try_from(plan.seal_list.prefill_bytes)?)?,
                view(bms.seal_list.buffer, usize::try_from(plan.seal_list.prefill_bytes)?,
                     usize::try_from(plan.seal_list.commit_bytes)?)?,
                bms_kernels::staging_slot_stride(plan.staging())?,
                layers,
                plan.launch_rows.rows,
            )
        }
    }

    pub fn layer(&self, index: usize) -> Result<Buffer> {
        let layout = &self.layout;
        match *layout
            .layers
            .get(index)
            .context("missing LFM3 cache layer")?
        {
            Plane::Conv { start, bytes, .. } => {
                view(self.live.buffer, start, size(layout.slots, bytes)?)
            }
            Plane::Sliding { start, record, .. } => view(
                self.live.buffer,
                start,
                size(layout.slots, size(layout.ring.rows as usize, record)?)?,
            ),
            Plane::Paged { start, record } => {
                if let Some(plan) = &layout.bms {
                    let range = plan.layer_pool(index)?;
                    view(self.paged.buffer, range.start, range.len())
                } else {
                    view(
                        self.paged.buffer,
                        start,
                        size(layout.pages, size(PAGE_ROWS as usize, record)?)?,
                    )
                }
            }
        }
    }
    pub fn mark(&self, slot: usize) -> Result<Buffer> {
        let bytes = self.layout.mark_bytes;
        ensure!(slot < self.mark_slots, "invalid LFM3 retained mark slot");
        view(
            self.marks
                .as_ref()
                .context("LFM3 mark storage disabled")?
                .buffer,
            size(slot, bytes)?,
            bytes,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader::plan::Checkpoint;
    use std::{collections::HashSet, path::PathBuf};

    #[test]
    #[ignore = "requires actual LFM3 checkpoint headers"]
    fn candidate_layout_reconciles_real_checkpoint_rank_cache_and_r5_owner() -> Result<()> {
        let ckpt = Checkpoint::open(&PathBuf::from(std::env::var("LFM3_TEST_SNAPSHOT")?))?;
        let cfg = Config::parse(&ckpt)?;
        let shape = RequestShape {
            slots: 3,
            pages: 12,
            mark_slots: 4,
            rows: 512,
            head_rows: 64,
            context: 8192,
            decode_rows: 1,
            prefill_waves: 1,
        };
        for world in [1, 2] {
            for format in [
                cuteafd_core::GqaRowServingLayout::I4m,
                cuteafd_core::GqaRowServingLayout::I8I4m,
            ] {
                let mut formats = KvFormats::default();
                formats.full = format;
                let admission = CandidateAdmission::new(&cfg, formats, world, shape, 64 << 20)?;
                for rank in 0..world {
                    let owner = &admission.ranks[rank];
                    let layout = CacheLayout::new_bms_candidate(
                        &cfg, formats, world, rank, shape, &admission,
                    )?;
                    let plan = layout.bms.as_ref().unwrap();
                    let seal_owner = plan.seal_owner(format, world)?;
                    let geometry = seal_owner.geometry();
                    assert_eq!(geometry.page, owner.full.layout.page);
                    assert_eq!(geometry.channels, owner.full.layout.channels);
                    assert_eq!(layout.page_bytes, owner.full.page_bytes);
                    assert_eq!(layout.active, owner.active);
                    assert_eq!(layout.mark_bytes, owner.mark_bytes);
                    assert_eq!(layout.identity, admission.identity);
                    assert_eq!(plan.staging().bytes()?, owner.full.staging.bytes()?);
                    let mut cursor = 0;
                    for (layer, plane) in layout.layers.iter().enumerate() {
                        match plane {
                            Plane::Paged { start, record } => {
                                let pool = plan.layer_pool(layer)?;
                                assert_eq!(pool.start, cursor);
                                assert_eq!(*start, cursor);
                                assert_eq!(*record, geometry.page.record);
                                cursor = pool.end;
                                let full = layout.page_ranges(layer, 2, 64)?;
                                assert_eq!(
                                    full,
                                    vec![
                                        pool.start + 2 * geometry.page.stride()
                                            ..pool.start + 3 * geometry.page.stride()
                                    ]
                                );
                                let partial = layout.page_ranges(layer, 2, 35)?;
                                assert_eq!(partial[0].len(), 35 * geometry.page.record);
                                assert_eq!(
                                    partial[1].len(),
                                    geometry.page.headers() * geometry.page.header
                                );
                                assert_eq!(partial[1], plan.page_headers(layer, 2)?);
                            }
                            _ => assert!(plan.layer_pool(layer).is_err()),
                        }
                    }
                    assert_eq!(cursor, shape.pages * owner.full.page_bytes);
                    let mark = plan.mark_copy(1)?;
                    assert_eq!(mark.1, owner.mark_offset..owner.mark_bytes);
                    assert!(layout
                        .mark_copies(1, 65)?
                        .iter()
                        .all(|(_, saved)| saved.end <= owner.base_mark_bytes));
                }
                assert!(CacheLayout::new(
                    &cfg,
                    formats,
                    world,
                    shape.rows,
                    shape.pages,
                    shape.slots
                )
                .is_err());
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires actual LFM3 checkpoint headers"]
    fn retained_regions_cover_wrapped_windows_and_every_convolution_byte() -> Result<()> {
        let ckpt = Checkpoint::open(&PathBuf::from(std::env::var("LFM3_TEST_SNAPSHOT")?))?;
        let cfg = Config::parse(&ckpt)?;
        for world in [1, 2] {
            let geom = CacheLayout::new(&cfg, KvFormats::default(), world, 64, 12, 3)?;
            let seq = 2;
            for len in [0, 1, 6, 7, 255, 256, 319, 320, 321, 641] {
                let mut regions = geom.mark_copies(seq, len)?;
                regions.sort_by_key(|(_, dst)| dst.start);
                ensure!(
                    regions.windows(2).all(|r| r[0].1.end <= r[1].1.start),
                    "mark overlap"
                );
                ensure!(
                    regions.iter().all(|(from, to)| from.end <= geom.active
                        && to.end <= geom.mark_bytes
                        && from.len() == to.len()),
                    "mark extent mismatch"
                );
                let retained = regions.iter().map(|(_, range)| range.len()).sum::<usize>();
                let mut expected = 0;
                for layer in &geom.layers {
                    match *layer {
                        Plane::Conv { start, mark, bytes } => {
                            let span = start + seq * bytes;
                            ensure!(
                                regions
                                    .iter()
                                    .any(|(live, saved)| *live == (span..span + bytes)
                                        && *saved == (mark..mark + bytes)),
                                "missing recurrent bytes"
                            );
                            expected += bytes;
                        }
                        Plane::Sliding {
                            start,
                            mark,
                            record,
                        } => {
                            let mut positions = HashSet::new();
                            for (live, saved) in &regions {
                                if saved.start < mark
                                    || saved.start >= mark + cfg.sliding_window * record
                                {
                                    continue;
                                }
                                for off in (0..saved.len()).step_by(record) {
                                    let logical = len.saturating_sub(cfg.sliding_window)
                                        + (saved.start - mark + off) / record;
                                    let physical = start
                                        + (seq * geom.ring.rows as usize
                                            + logical % geom.ring.rows as usize)
                                            * record;
                                    ensure!(
                                        live.start + off == physical && positions.insert(logical),
                                        "wrong saved SWA row"
                                    );
                                }
                            }
                            ensure!(
                                positions.len() == len.min(cfg.sliding_window),
                                "incomplete SWA history"
                            );
                            expected += positions.len() * record;
                        }
                        Plane::Paged { .. } => {}
                    }
                }
                ensure!(retained == expected, "unexpected retained bytes");
            }
        }
        Ok(())
    }
}
