//! One coordinator rank's Muse storage, allocated exactly as admission charged
//! it (plan == runtime): the full layers' paged K|V records (the pool), every
//! sequence's sliding rings, a BMS full format's open-page staging, seal list and
//! launch rows ([`RankBms`]), and the per-layer views the device layer reads
//! ([`LayerKv`]). Each allocation is checked against the placement item of the
//! same group before it is made.
use super::device::{BmsLayer, LayerKv};
use crate::shared::memory::device::{Allocation, Device};
use crate::shared::memory::{BmsOwner, Tag};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::families::muse_spark::{cache::{MuseBmsPlan, MuseCacheLayout, PAGE_ROWS}, MuseAttention, MuseSparkConfig};
use cuteafd_loader::placement::Placement;

/// Byte extents of one rank's KV storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvExtents {
    /// One full layer's pool: `pages x page` (64 records, plus a BMS page's headers).
    pub layer_pool: usize,
    /// One sliding layer's rings for every sequence slot.
    pub layer_rings: usize,
    pub full_layers: usize,
    pub sliding_layers: usize,
}

impl KvExtents {
    pub fn new(cfg: &MuseSparkConfig, cache: &MuseCacheLayout, pool_tokens: u64, slots: u64) -> Result<Self> {
        ensure!(pool_tokens % PAGE_ROWS == 0 && pool_tokens > 0 && slots > 0, "Muse pool/slots geometry");
        let page = usize::try_from(cache.page_bytes)?;
        let layer_pool = usize::try_from(pool_tokens / PAGE_ROWS)?.checked_mul(page).context("Muse pool bytes")?;
        let layer_rings = usize::try_from(slots * cache.ring.rows)?.checked_mul(usize::try_from(cache.sliding_record_bytes)?).context("Muse ring bytes")?;
        let full = cfg.attention.iter().filter(|k| **k == MuseAttention::Full).count();
        Ok(Self { layer_pool, layer_rings, full_layers: full, sliding_layers: cfg.layers - full })
    }

    pub fn pool_bytes(&self) -> usize { self.layer_pool * self.full_layers }
    pub fn ring_bytes(&self) -> usize { self.layer_rings * self.sliding_layers }
}

/// One rank's KV storage and its per-layer views.
pub struct RankKv<'a> {
    /// The full layers' record pool (shared with the prefix host tier's registration).
    pub pool: std::rc::Rc<Allocation<'a>>,
    /// Every sliding layer's rings for every slot (`MuseStateLayout::ring_offset`).
    pub rings: Allocation<'a>,
    pub layers: Vec<LayerKv>,
    pub extents: KvExtents,
    pub full_format: cuteafd_core::GqaRowServingLayout,
    pub sliding_format: cuteafd_core::GqaRowServingLayout,
    /// A BMS full format's open-page owners.
    pub bms: Option<RankBms<'a>>,
}

/// One rank's BMS open-page owners (RFC #402 C4, C8), allocated as admission charged them.
pub struct RankBms<'a> {
    pub plan: MuseBmsPlan,
    /// `[request slot][full layer][64][channels]` BF16.
    pub staging: Allocation<'a>,
    /// One exact combined prepared prefill + commit bank backing.
    pub seal_list: Allocation<'a>,
    /// The BF16 BMS channels of a launch's rows, for its prefill seals.
    pub launch_rows: Allocation<'a>,
}

impl<'a> RankBms<'a> {
    /// Allocate `plan`'s owners after checking each against its admitted item.
    fn allocate(device: Device<'a>, plan: MuseBmsPlan, charged: impl Fn(&str) -> u64) -> Result<Self> {
        let [staging, seal_list, launch_rows] = plan.owners()?;
        for owner in [&staging, &seal_list, &launch_rows] {
            ensure!(charged(&owner.name) == owner.bytes, "Muse {} differs from admission ({} charged, {} allocated)",
                owner.name, charged(&owner.name), owner.bytes);
        }
        let allocate = |bytes: u64, (owner, tag): (BmsOwner, Tag)| -> Result<Allocation<'a>> {
            Allocation::bms(device, owner, usize::try_from(bytes)?, tag)
        };
        let [staging_tag, seal_list_tag, launch_rows_tag] = Self::TAGS;
        Ok(Self { plan, staging: allocate(staging.bytes, staging_tag)?, seal_list: allocate(seal_list.bytes, seal_list_tag)?,
            launch_rows: allocate(launch_rows.bytes, launch_rows_tag)? })
    }

    /// The BMS owners and runtime tags of the three allocations, in [`MuseBmsPlan::owners`]
    /// order. Admission charges each under
    /// [`cuteafd_loader::placement::families::muse_spark::BMS_OWNER_CATEGORY`], so each tag's kind
    /// rolls up into that category.
    pub const TAGS: [(BmsOwner, Tag); 3] = [(BmsOwner::OpenPages, Tag::kv("muse/kv-bms-open-pages")),
        (BmsOwner::SealList, Tag::kv("muse/kv-bms-seal-list")), (BmsOwner::LaunchRows, Tag::kv("muse/kv-bms-launch-rows"))];

    /// The named device owners, as the startup census lists them.
    pub fn owners(&self) -> [(&'static str, &Allocation<'a>); 3] {
        [("bms.open_pages", &self.staging), ("bms.seal_list", &self.seal_list), ("bms.launch_rows", &self.launch_rows)]
    }

    /// Two nonoverlapping ordered destinations in the one admitted backing.
    pub fn seal_views(&self) -> Result<[Buffer; 2]> {
        let prefill = usize::try_from(self.plan.seal_list.prefill_bytes)?;
        let commit = usize::try_from(self.plan.seal_list.commit_bytes)?;
        ensure!(prefill.checked_add(commit) == Some(self.seal_list.buffer.bytes), "Muse BMS banks differ from backing");
        Ok([view(self.seal_list.buffer, 0, prefill), view(self.seal_list.buffer, prefill, commit)])
    }

    /// The writer's and the seals' view of BMS layer `index`: its staging from slot 0 on (slots
    /// `staging.slot_bytes()` apart) and the launch rows.
    pub fn layer(&self, index: usize) -> Result<BmsLayer> {
        let at = self.plan.staging.offset(0, index).context("Muse BMS layer outside the staging")?;
        Ok(BmsLayer { index, staging: view(self.staging.buffer, at, self.staging.buffer.bytes - at),
            rows: self.launch_rows.buffer,
            layout: self.plan.staging })
    }
}

impl<'a> RankKv<'a> {
    /// Observe the two physical backings, each strided FP32 scale subplane and, with BMS pages,
    /// the open-page staging, seal list and launch rows.
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        cfg: &MuseSparkConfig, ranks: usize) -> Result<()> {
        inventory.device("pool", self.pool.buffer)?;
        inventory.device("rings", self.rings.buffer)?;
        if let Some(bms) = &self.bms {
            for (name, owner) in bms.owners() { inventory.device(name, owner.buffer)?; }
        }
        let heads = cfg.kv_heads / ranks;
        for (name, buffer, format) in [
            ("pool", self.pool.buffer, self.full_format),
            ("rings", self.rings.buffer, self.sliding_format),
        ] {
            if let cuteafd_core::GqaRowServingLayout::Fp8 = format {
                let layout = cuteafd_core::GqaRowKvLayout::Fp8;
                let payload = layout.payload_bytes(heads, cfg.head_dim);
                let stride = layout.record_bytes(heads, cfg.head_dim);
                inventory.view(&format!("{name}.scales"), view(buffer, payload, buffer.bytes - payload), name, buffer)?;
                let receipt = inventory.receipts.last_mut().context("Muse scale alias")?;
                receipt.allocation.dtype = "f32".into();
                receipt.allocation.shape = vec![(buffer.bytes / stride) as u64, 2, heads as u64];
                receipt.allocation.group = format!("Muse KV FP32 scale plane (record stride {stride} B)");
                receipt.allocation.alignment = 16;
            }
        }
        Ok(())
    }

    /// `charged`: this rank's placement items, to check the extents against. `decode_rows` and
    /// `unit_rows` size a BMS format's staging and launch rows ([`MuseBmsPlan`]).
    #[allow(clippy::too_many_arguments)]
    pub fn allocate(device: Device<'a>, cfg: &MuseSparkConfig, cache: &MuseCacheLayout, placement: &Placement,
        rank: usize, slots: u64, decode_rows: usize, unit_rows: usize, span_rows: usize) -> Result<Self> {
        let extents = KvExtents::new(cfg, cache, placement.pool_tokens, slots)?;
        let items = placement.items.get(rank).context("Muse placement has no items for this rank")?;
        let charged = |prefix: &str| items.iter().filter(|item| item.group.starts_with(prefix)).map(|item| item.bytes)
            .sum::<u64>();
        ensure!(charged("sliding rings") == extents.ring_bytes() as u64,
            "Muse sliding rings differ from admission ({} charged, {} allocated)", charged("sliding rings"),
            extents.ring_bytes());
        let bms = MuseBmsPlan::new(cfg, cache, usize::try_from(slots)?, decode_rows, unit_rows, span_rows)?
            .map(|plan| RankBms::allocate(device, plan, charged)).transpose()?;
        let pool = {
            std::rc::Rc::new(Allocation::new(device, extents.pool_bytes().max(256), Tag::kv("muse/kv-records"))?)
        };
        let rings = {
            Allocation::new(device, extents.ring_bytes().max(256), Tag::kv("muse/kv-rings"))?
        };
        let (mut full, mut sliding) = (0usize, 0usize);
        let layers = cfg.attention.iter().map(|kind| Ok(match kind {
            MuseAttention::Full => {
                let at = full * extents.layer_pool;
                let bms = bms.as_ref().map(|bms| bms.layer(full)).transpose()?;
                full += 1;
                LayerKv::Paged { cache: view(pool.buffer, at, extents.layer_pool), bms }
            }
            MuseAttention::Sliding => {
                let at = sliding * extents.layer_rings;
                sliding += 1;
                LayerKv::Ring { ring: view(rings.buffer, at, extents.layer_rings) }
            }
        })).collect::<Result<_>>()?;
        Ok(Self { pool, rings, layers, extents, full_format: cache.full_format, sliding_format: cache.sliding_format, bms })
    }
}

fn view(base: Buffer, offset: usize, bytes: usize) -> Buffer {
    Buffer { ptr: base.ptr.cast::<u8>().wrapping_add(offset).cast(), bytes, ..base }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each BMS owner's runtime tag has the category admission charges that owner under, so the
    /// runtime ledger and the admitted one agree (reverting a tag to workspace fails here).
    #[test]
    fn bms_owner_tags_match_their_admitted_categories() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout::{I4m, I8, I8I4m};
        let cfg = MuseSparkConfig::from_hf(&cuteafd_loader::plan::testing::muse_spark_config())?;
        let charged = cuteafd_loader::placement::families::muse_spark::BMS_OWNER_CATEGORY;
        for full in [I4m, I8I4m] {
            for ranks in [1, 2] {
                let cache = MuseCacheLayout::with_formats(&cfg, ranks, full, I8)?;
                let plan = MuseBmsPlan::new(&cfg, &cache, 4, 64, 2048, 2048)?.context("BMS plan")?;
                let groups = plan.owners()?.map(|owner| owner.name);
                assert_eq!(groups, ["kv bms open pages", "kv bms seal list", "kv bms launch rows"]);
                for (group, (owner, tag)) in groups.iter().zip(RankBms::TAGS) {
                    assert_eq!(owner.name(), *group);
                    assert_eq!(tag.kind.category(), charged, "{group}: runtime {tag} vs admitted {charged:?}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn mixed_integer_extent_keeps_full_pages_and_sliding_rings_independent() -> Result<()> {
        use cuteafd_core::GqaRowServingLayout;
        let cfg = MuseSparkConfig::from_hf(&cuteafd_loader::plan::testing::muse_spark_config())?;
        for ranks in [1, 2] {
            let full = GqaRowServingLayout::I8I4;
            let slide = GqaRowServingLayout::Bf16;
            let cache = MuseCacheLayout::with_formats(&cfg, ranks, full, slide)?;
            let extents = KvExtents::new(&cfg, &cache, 8192, 2)?;
            assert_eq!(extents.layer_pool as u64, 8192 * cache.record_bytes);
            assert_eq!(extents.layer_rings as u64, 2 * cache.ring.rows * cache.sliding_record_bytes);
            assert_ne!(cache.record_bytes, cache.sliding_record_bytes);
        }
        Ok(())
    }

    /// The ring bytes the storage allocates are the placement's "sliding rings"
    /// charge on each rank (one GPU and a head-split pair).
    #[test]
    fn ring_extents_equal_the_admitted_charge() -> Result<()> {
        let cfg = MuseSparkConfig::from_hf(&cuteafd_loader::plan::testing::muse_spark_config())?;
        for (ranks, format) in [1usize, 2].into_iter().flat_map(|rank|
            [cuteafd_core::GqaRowKvLayout::Bf16,
             cuteafd_core::GqaRowKvLayout::Fp8].into_iter().map(move |format| (rank, format))) {
            let cache = MuseCacheLayout::with_format(&cfg, ranks, format)?;
            let extents = KvExtents::new(&cfg, &cache, 1 << 20, 16)?;
            let record = format.record_bytes(cfg.kv_heads, cfg.head_dim) as u64;
            let rings = cfg.sliding_layers() as u64 * cuteafd_loader::placement::families::muse_spark::ring_rows(&cfg)?
                * record * 16 / ranks as u64;
            assert_eq!(extents.ring_bytes() as u64, rings);
            assert_eq!(extents.pool_bytes() as u64, (1 << 20) * record / ranks as u64 * extents.full_layers as u64);
            assert_eq!(extents.full_layers + extents.sliding_layers, cfg.layers);
        }
        assert!(KvExtents::new(&cfg, &MuseCacheLayout::new(&cfg, 1)?, 100, 16).is_err(), "pages are 64 rows");
        Ok(())
    }
}
