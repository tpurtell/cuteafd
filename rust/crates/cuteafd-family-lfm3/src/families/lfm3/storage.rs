//! Physical cache planes. Prefix marks use logical window order and preserve every recurrent byte.
use super::bms::StoragePlan;
use crate::shared::{
    bms_kernels::{self, PreparedRankSealer, SealLayer, SealPrograms},
    memory::{
        device::{Allocation, Device, Stream},
        receipts::Inventory,
        BmsOwner,
    },
    prefix::view,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{memory_layout::Tag, prefix::AppendRing, KvRecords, KvSplit, PrefixIdentity};
use cuteafd_ffi::{
    memory_ledger::{self, AllocationRecord, Space},
    CuteafdDeviceBuffer as Buffer,
};
use cuteafd_loader_lfm3::{families::lfm3::bms_admission::CandidateAdmission, families::lfm3::bms_admission::RequestShape, families::lfm3::cache::KvFormats, families::lfm3::cache::PAGE_ROWS, families::lfm3::Config, families::lfm3::Layer};
use std::{collections::BTreeSet, ops::Range, rc::Rc};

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
    /// The part of `mark_bytes`, at its end, for the drafter's rings of the marked request.
    pub mark_rings: usize,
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
        let (mut page_pool, mut active, mut base_mark_bytes) = (0, 0, 0);
        let mut fingerprint = vec![
            PAGE_ROWS,
            cfg.conv_width as u64,
            cfg.sliding_window as u64,
            cfg.hidden_size as u64,
        ];
        let bms_full = formats
            .full
            .bms_layout()
            .is_some()
            .then(|| cfg.bms_full_plan(formats.full, ranks, slots, 1))
            .transpose()?;
        for kind in &cfg.layer_types {
            layers.push(match kind {
                Layer::FullAttention => {
                    fingerprint.push(0);
                    let start = if bms_full.is_some() {
                        0
                    } else {
                        reserve(
                            &mut page_pool,
                            size(pages, size(PAGE_ROWS as usize, full)?)?,
                        )?
                    };
                    Plane::Paged {
                        record: full,
                        start,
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
                        mark: reserve(&mut base_mark_bytes, size(cfg.sliding_window, sliding)?)?,
                    }
                }
                Layer::Conv => {
                    fingerprint.push(2);
                    Plane::Conv {
                        bytes: conv,
                        start: reserve(&mut active, size(slots, conv)?)?,
                        mark: reserve(&mut base_mark_bytes, conv)?,
                    }
                }
            });
        }
        let (page_bytes, mark_bytes, bms) = if let Some(bms_full) = bms_full {
            let plan = StoragePlan::new(
                bms_full,
                &cfg.layer_types,
                pages,
                step,
                base_mark_bytes,
            )?;
            for (index, plane) in layers.iter_mut().enumerate() {
                if let Plane::Paged { start, record } = plane {
                    ensure!(
                        *record == bms_full.layout.page.record,
                        "LFM3 BMS record mismatch"
                    );
                    *start = plan.layer_pool(index)?.start;
                }
            }
            (bms_full.page_bytes, plan.mark_bytes, Some(plan))
        } else {
            (page_pool / pages, base_mark_bytes, None)
        };
        let rank = &expected.ranks[0];
        ensure!(
            page_bytes == usize::try_from(rank.persistent_unit_bytes)?
                && active / slots == usize::try_from(rank.active_state_per_sequence_bytes)?
                && mark_bytes == usize::try_from(rank.retained_mark_bytes)?,
            "LFM3 device planes disagree with cache admission"
        );
        let identity = PrefixIdentity::new(
            if bms.is_some() {
                "lfm3_gqa_shortconv_bms_v1"
            } else {
                "lfm3_gqa_shortconv_v1"
            },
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
            page_bytes,
            active,
            mark_bytes,
            mark_rings: 0,
            identity,
            pages,
            slots,
            bms,
        })
    }

    /// Every mark ends with `bytes` for the drafter's rings of its request. The target's part stays as it is.
    pub fn with_mark_rings(mut self, bytes: usize) -> Result<Self> {
        ensure!(self.mark_rings == 0 && (bytes == 0 || self.bms.is_none()), "LFM3 marks hold no drafter rings here");
        self.mark_bytes = self.mark_bytes.checked_add(bytes).context("LFM3 mark overflow")?;
        self.mark_rings = bytes;
        Ok(self)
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

/// One actual seal backing owned by this cache or runner. Allocation labels
/// stay global accounting names; identity is the retained backing's address.
#[derive(Clone, Copy, Debug)]
pub(super) struct SealBacking {
    address: usize,
    bytes: usize,
    space: Space,
    device: i32,
    owner: &'static str,
}

/// Verify only the selected live allocations, not a global total or delta.
/// Concurrent allocations under the same accounting label are immaterial.
pub(super) fn validate_seal_backings(expected: &[SealBacking], live: &[AllocationRecord]) -> Result<()> {
    let mut seen = BTreeSet::new();
    for backing in expected {
        ensure!(backing.address != 0 && backing.bytes > 0 && seen.insert(backing.address),
            "LFM3 BMS seal backing is absent, empty or aliased");
        let mut records = live.iter().filter(|record| record.address == backing.address);
        let actual = records.next().context("LFM3 BMS seal backing is missing from the live ledger")?;
        ensure!(records.next().is_none() && actual.key.space == backing.space
            && actual.key.device == backing.device && actual.key.owner == Some(backing.owner)
            && actual.bytes == backing.bytes,
            "LFM3 BMS seal backing differs from its admitted owner: {backing:?}");
    }
    Ok(())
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
            cuteafd_loader_lfm3::placement::families::lfm3::full_kv_backing(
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
                    staging: Allocation::bms(
                        device,
                        BmsOwner::OpenPages,
                        usize::try_from(plan.staging().bytes()?)?,
                        Tag::kv("kv bms open pages"),
                    )?,
                    launch_rows: Allocation::bms(
                        device,
                        BmsOwner::LaunchRows,
                        usize::try_from(plan.launch_rows.bytes()?)?,
                        Tag::workspace("kv bms launch rows"),
                    )?,
                    seal_list: {
                        let bytes = usize::try_from(plan.seal_list.bytes()?)?;
                        let allocation = Allocation::bms(
                            device,
                            BmsOwner::SealList,
                            bytes,
                            Tag::workspace("kv bms seal list"),
                        )?;
                        ensure!(allocation.buffer.bytes == bytes && allocation.buffer.device_id == device.id,
                            "LFM3 prepared seal list view differs from admission");
                        validate_seal_backings(&[SealBacking {
                            address: allocation.buffer.ptr as usize, bytes, space: Space::Device,
                            device: device.id, owner: cuteafd_core::KV_BMS_SEAL_LIST_OWNER,
                        }], &memory_ledger::allocations())?;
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

    /// Construct LFM3 cache views over fixed external slices inside `sidecar_va["lfm3"]`
    /// with zero GPU allocations and zero GPU touches while `Cold`.
    pub fn from_external_backings(
        layout: CacheLayout,
        paged: Rc<Allocation<'a>>,
        live: Rc<Allocation<'a>>,
        marks: Option<Rc<Allocation<'a>>>,
        mark_slots: usize,
    ) -> Result<Self> {
        ensure!(
            layout.bms.is_none(),
            "LFM3 elastic VMM sidecar requires non-BMS cache layout"
        );
        let expected_paged = cuteafd_loader_lfm3::placement::families::lfm3::full_kv_backing(
            layout.page_bytes,
            layout.pages,
        )?;
        ensure!(
            paged.buffer.bytes >= expected_paged,
            "LFM3 elastic paged backing ({} B) < expected ({expected_paged} B)",
            paged.buffer.bytes
        );
        ensure!(
            live.buffer.bytes >= layout.active,
            "LFM3 elastic conv/SWA backing ({} B) < expected ({} B)",
            live.buffer.bytes,
            layout.active
        );
        if mark_slots > 0 {
            let expected_marks = size(mark_slots, layout.mark_bytes)?;
            let m = marks
                .as_ref()
                .context("LFM3 elastic marks backing missing for mark_slots > 0")?;
            ensure!(
                m.buffer.bytes >= expected_marks,
                "LFM3 elastic marks backing ({} B) < expected ({expected_marks} B)",
                m.buffer.bytes
            );
        }
        Ok(Self {
            layout,
            paged,
            live,
            marks,
            mark_slots,
            bms: None,
        })
    }

    /// Zero sidecar KV, conv/SWA, and prefix-mark buffers asynchronously on `stream`
    /// (called under `LaunchGate` during every elastic `Waking -> Resident` transition).
    pub fn zero_buffers_async(&self, stream: &Stream<'a>) -> Result<()> {
        stream.device.run(|| {
            // SAFETY: caller holds `LaunchGate(Waking)` and `sidecar_va` is backed RW.
            unsafe {
                stream.device.library.cuda_zero_bytes_async(
                    self.paged.buffer,
                    self.paged.buffer.bytes,
                    stream.raw,
                )?;
                stream.device.library.cuda_zero_bytes_async(
                    self.live.buffer,
                    self.live.buffer.bytes,
                    stream.raw,
                )?;
                if let Some(marks) = &self.marks {
                    stream.device.library.cuda_zero_bytes_async(
                        marks.buffer,
                        marks.buffer.bytes,
                        stream.raw,
                    )?;
                }
            }
            Ok(())
        })
    }

    fn seal_bank_views(&self) -> Result<[Buffer; 2]> {
        let plan = self.layout.bms.as_ref().context("LFM3 has no BMS cache plan")?;
        let bms = self.bms.as_ref().context("LFM3 has no BMS allocations")?;
        let prefill = usize::try_from(plan.seal_list.prefill_bytes)?;
        let commit = usize::try_from(plan.seal_list.commit_bytes)?;
        ensure!(prefill.checked_add(commit) == Some(bms.seal_list.buffer.bytes),
            "LFM3 BMS seal views differ from combined backing");
        Ok([view(bms.seal_list.buffer, 0, prefill)?,
            view(bms.seal_list.buffer, prefill, commit)?])
    }

    /// Recover the exact mirrors reserved for these bank destinations on this
    /// stream. The inspection API does not allocate, copy or wait on CUDA.
    pub(super) fn seal_mirror_backings(&self, stream: &Stream<'a>) -> Result<[SealBacking; 2]> {
        let [prefill, commit] = self.seal_bank_views()?;
        let receipt = |bank: Buffer| -> Result<SealBacking> {
            ensure!(bank.device_id == stream.device.id, "LFM3 BMS bank and stream device differ");
            let mirror = stream.device.library.ordered_h2d_staging_buffer(bank, stream.raw)?
                .context("LFM3 BMS ordered seal mirror was not reserved")?;
            ensure!(mirror.bytes == bank.bytes, "LFM3 BMS ordered seal mirror extent differs from bank");
            Ok(SealBacking {
                address: mirror.ptr as usize, bytes: bank.bytes, space: Space::Pinned,
                device: -1, owner: cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER,
            })
        };
        Ok([receipt(prefill)?, receipt(commit)?])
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
        let [prefill, commit] = self.seal_bank_views()?;
        // SAFETY: owner/range checks above and the caller's lifetime contract.
        unsafe {
            PreparedRankSealer::new(
                stream.device,
                stream.raw,
                programs,
                prefill,
                commit,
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
    use cuteafd_loader_placement::plan::Checkpoint;
    use std::{collections::HashSet, path::PathBuf};

    #[test]
    fn lfm3_prepared_seal_receipts_are_local_to_each_retained_owner() -> Result<()> {
        // Inert inventory descriptors: two simultaneous caches on one device,
        // each with one combined device backing and two independent mirrors.
        let banks = cuteafd_core::BmsPreparedSealBanks::new(3, 512)?;
        let device = |address| SealBacking {
            address, bytes: usize::try_from(banks.bytes().unwrap()).unwrap(), space: Space::Device,
            device: 0, owner: cuteafd_core::KV_BMS_SEAL_LIST_OWNER,
        };
        let pinned = |address, bytes| SealBacking {
            address, bytes, space: Space::Pinned, device: -1,
            owner: cuteafd_core::KV_BMS_SEAL_UPLOAD_OWNER,
        };
        let first = [device(0x1000), pinned(0x2000, banks.prefill_bytes as usize),
            pinned(0x3000, banks.commit_bytes as usize)];
        let second = [device(0x4000), pinned(0x5000, banks.prefill_bytes as usize),
            pinned(0x6000, banks.commit_bytes as usize)];
        let mut live = first.iter().chain(&second).map(|b| AllocationRecord {
            address: b.address, bytes: b.bytes, endpoint: None,
            key: memory_ledger::Key {
                space: b.space, device: b.device, owner: Some(b.owner),
                tag: Tag::workspace(b.owner), scope: b.owner, tensor: None, format: None,
            },
        }).collect::<Vec<_>>();
        validate_seal_backings(&first[..1], &live)?;
        validate_seal_backings(&first[1..], &live)?;
        validate_seal_backings(&second[..1], &live)?;
        validate_seal_backings(&second[1..], &live)?;
        // A bad receipt cannot be masked by another instance's valid bytes,
        // nor can two views claim one physical mirror as distinct owners.
        live[1].bytes += 8;
        assert!(validate_seal_backings(&first[1..], &live).is_err());
        validate_seal_backings(&second[1..], &live)?;
        assert!(validate_seal_backings(&[second[1], second[1]], &live).is_err());
        live[0].key.owner = Some("different owner");
        assert!(validate_seal_backings(&first[..1], &live).is_err());
        live.retain(|r| r.address != second[2].address);
        assert!(validate_seal_backings(&second[1..], &live).is_err());
        Ok(())
    }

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
                let public = CacheLayout::new(
                    &cfg,
                    formats,
                    world,
                    shape.rows,
                    shape.pages,
                    shape.slots,
                )?;
                assert_eq!(public.page_bytes, admission.ranks[0].full.page_bytes);
                assert_eq!(public.mark_bytes, admission.ranks[0].mark_bytes);
                assert_eq!(public.identity, admission.identity);
                assert!(public.bms.is_some());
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
