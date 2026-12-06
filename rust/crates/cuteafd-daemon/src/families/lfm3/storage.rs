//! Physical cache planes. Prefix marks use logical window order and preserve every recurrent byte.
use crate::shared::{
    memory::{
        device::{Allocation, Device},
        receipts::Inventory,
    },
    prefix::view,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{memory_layout::Tag, prefix::AppendRing, KvRecords, KvSplit, PrefixIdentity};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::families::lfm3::{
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
        })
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

pub struct Cache<'a> {
    pub layout: CacheLayout,
    pub paged: Rc<Allocation<'a>>,
    pub live: Rc<Allocation<'a>>,
    pub marks: Option<Rc<Allocation<'a>>>,
    pub mark_slots: usize,
}
impl<'a> Cache<'a> {
    pub fn inventory(&self, inv: &mut Inventory<'_>, rank: usize) -> Result<()> {
        self.paged.inventory(inv, &format!("lfm3.r{rank}.full"))?;
        self.live.inventory(inv, &format!("lfm3.r{rank}.active"))?;
        if let Some(marks) = &self.marks {
            marks.inventory(inv, &format!("lfm3.r{rank}.marks"))?;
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
        Ok(Self {
            layout,
            paged,
            live,
            marks,
            mark_slots,
        })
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
            Plane::Paged { start, record } => view(
                self.paged.buffer,
                start,
                size(layout.pages, size(PAGE_ROWS as usize, record)?)?,
            ),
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
