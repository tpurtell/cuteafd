//! Kimi PMUL1x packed rank image and ABI v1 static descriptors, shared by
//! coordinator whole/TP2 and Spark ranks.
use super::{reserve, Range, Unit};
use crate::plan::exlr8::pmul1x::{LayerMetadata, Pmul1xCatalog, Pmul1xLayer, UNIT_BYTES};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{expert_geometry::Pmul1xSlice, tp_units::RankUnits};
use std::{mem::size_of, sync::Arc};

const PROJECTIONS: usize = 3;
const CHANNEL_BYTES: usize = Pmul1xSlice::UNIT_COLUMNS * 2;
const BLOCK_BYTES: usize = Pmul1xSlice::HIDDEN / Pmul1xSlice::UNIT_COLUMNS * 2;

/// All offsets are relative to a single 256-aligned rank data image. Every
/// block-scale vector has one destination per expert and projection. Channel
/// scales and packed weights have one destination per owned projection unit.
#[derive(Debug, Clone)]
pub struct PmulRankLayout {
    map: RankUnits,
    signs: [usize; 2],
    trellis: usize,
    channels: usize,
    blocks: usize,
    block_stride: usize,
    per_projection: usize,
    data_bytes: usize,
    pointers: std::ops::Range<usize>,
    counts: std::ops::Range<usize>,
    mapping: std::ops::Range<usize>,
    bytes: usize,
}

impl PmulRankLayout {
    /// Heap owned by a table after its source index and file ranges are dropped.
    pub fn table_host_bytes(&self, source_bytes: usize) -> Result<usize> {
        map_bytes(&self.map).checked_add(2 * Pmul1xSlice::HIDDEN)
            .and_then(|bytes| bytes.checked_add(source_bytes))
            .context("PMUL1x rank tables heap overflow")
    }

    pub fn data_bytes(&self) -> usize {
        self.data_bytes
    }
    pub fn resident_bytes(&self) -> usize {
        self.bytes
    }
    /// Simultaneously live descriptor vectors relocated for one layer's upload.
    pub fn descriptor_host_bytes(&self) -> Result<usize> {
        self.pointers
            .len()
            .checked_add(self.counts.len())
            .and_then(|n| n.checked_add(self.mapping.len()))
            .context("PMUL1x host descriptor extent overflow")
    }

    pub fn pointers(&self) -> std::ops::Range<usize> {
        self.pointers.clone()
    }
    pub fn counts(&self) -> std::ops::Range<usize> {
        self.counts.clone()
    }
    pub fn mapping(&self) -> std::ops::Range<usize> {
        self.mapping.clone()
    }
    pub fn unit_limit(&self) -> usize {
        self.map
            .experts
            .iter()
            .map(Vec::len)
            .max()
            .expect("validated expert geometry")
    }

    pub fn signs_offsets(&self) -> [usize; 2] {
        self.signs
    }
    pub fn unit_map(&self) -> &RankUnits {
        &self.map
    }

    fn new(layer: usize, world: usize, rank: usize) -> Result<Self> {
        let map = Pmul1xSlice::rank_units(layer, world, rank)?;
        // All legal TP worlds own at least three units per expert.
        ensure!(
            map.experts.iter().all(|units| !units.is_empty()),
            "PMUL1x rank lacks an expert"
        );
        let per_projection = map.resident_units();
        let slots = per_projection
            .checked_mul(PROJECTIONS)
            .context("PMUL1x projection slots overflow")?;
        let mut bytes = 0;
        let signs = [
            reserve(&mut bytes, Pmul1xSlice::HIDDEN)?,
            reserve(&mut bytes, Pmul1xSlice::HIDDEN)?,
        ];
        let trellis = reserve(
            &mut bytes,
            slots
                .checked_mul(UNIT_BYTES)
                .context("PMUL1x payload overflow")?,
        )?;
        let channels = reserve(
            &mut bytes,
            slots
                .checked_mul(CHANNEL_BYTES)
                .context("PMUL1x channels overflow")?,
        )?;
        let mut block_stride = BLOCK_BYTES;
        reserve(&mut block_stride, 0)?;
        let block_bytes = Pmul1xSlice::EXPERTS
            .checked_mul(PROJECTIONS)
            .and_then(|n| n.checked_mul(block_stride))
            .context("PMUL1x block scales overflow")?;
        let blocks = reserve(&mut bytes, block_bytes)?;
        reserve(&mut bytes, 0)?;
        let data_bytes = bytes;
        let mut table = |entries: usize, element_bytes: usize| -> Result<std::ops::Range<usize>> {
            let size = entries
                .checked_mul(element_bytes)
                .context("PMUL1x descriptor extent overflow")?;
            let start = reserve(&mut bytes, size)?;
            Ok(start..bytes)
        };
        let entries = Pmul1xSlice::EXPERTS * Pmul1xSlice::UNITS;
        let pointers = table(entries * PROJECTIONS * 3, size_of::<u64>())?;
        let counts = table(Pmul1xSlice::EXPERTS, size_of::<i32>())?;
        let mapping = table(entries, size_of::<i32>())?;
        reserve(&mut bytes, 0)?;
        Ok(Self {
            map,
            data_bytes,
            pointers,
            counts,
            mapping,
            signs,
            trellis,
            channels,
            blocks,
            block_stride,
            per_projection,
            bytes,
        })
    }

    fn descriptors(&self, address: u64) -> Result<PmulDescriptors> {
        ensure!(
            address != 0
                && address % 256 == 0
                && address.checked_add(u64::try_from(self.bytes)?).is_some(),
            "invalid PMUL1x rank arena address"
        );
        let mut pointers = vec![0; self.pointers.len() / size_of::<u64>()];
        let mut counts = vec![0; self.counts.len() / size_of::<i32>()];
        let mut mapping = vec![0; self.mapping.len() / size_of::<i32>()];
        let mut ordinal = 0;
        for (expert, units) in self.map.experts.iter().enumerate() {
            counts[expert] = i32::try_from(units.len())?;
            for (local, &unit) in units.iter().enumerate() {
                mapping[expert * Pmul1xSlice::UNITS + local] = i32::try_from(unit)?;
                for projection in 0..PROJECTIONS {
                    let slot =
                        ((expert * Pmul1xSlice::UNITS + unit) * PROJECTIONS + projection) * 3;
                    let destination = self.destination(ordinal, expert, projection);
                    for (target, offset) in pointers[slot..slot + 3].iter_mut().zip(destination) {
                        *target = address
                            .checked_add(u64::try_from(offset)?)
                            .context("PMUL1x pointer overflow")?;
                    }
                    ordinal += 1;
                }
            }
        }
        Ok(PmulDescriptors {
            pointers,
            counts,
            mapping,
        })
    }

    fn destination(&self, ordinal: usize, expert: usize, projection: usize) -> [usize; 3] {
        // The reader walks expert/unit/projection. The three physical planes
        // use projection/expert/unit so RDMA rows have disjoint destinations.
        let within = ordinal / PROJECTIONS;
        let [payload, channels, blocks] = self.plane(projection);
        [
            payload + within * UNIT_BYTES,
            channels + within * CHANNEL_BYTES,
            blocks + expert * self.block_stride,
        ]
    }

    fn plane(&self, projection: usize) -> [usize; 3] {
        let slot = projection * self.per_projection;
        [
            self.trellis + slot * UNIT_BYTES,
            self.channels + slot * CHANNEL_BYTES,
            self.blocks + projection * Pmul1xSlice::EXPERTS * self.block_stride,
        ]
    }

    pub fn projection_offsets(&self, projection: usize) -> Result<[usize; 3]> {
        ensure!(projection < PROJECTIONS, "PMUL1x projection out of range");
        Ok(self.plane(projection))
    }

    pub fn block_stride(&self) -> usize {
        self.block_stride
    }
}

/// M1 native operands. Unowned pointer slots and the unused compact map tail
/// remain zero. The map stores ascending global unit IDs for each expert.
pub struct PmulDescriptors {
    pub pointers: Vec<u64>,
    pub counts: Vec<i32>,
    pub mapping: Vec<i32>,
}

/// Published checksum of the packed projection unit and its native F16 scales.
#[derive(Debug, Clone, Copy)]
pub struct PmulUnit {
    pub checksum: u64,
    first_block: bool,
}

impl super::UnitFormat for PmulUnit {
    fn block_writer(&self) -> Option<bool> {
        Some(self.first_block)
    }
    fn accepts_staged(&self, bytes: &[u8]) -> bool {
        xxhash_rust::xxh64::xxh64(bytes, 0) == self.checksum
    }
}

#[derive(Debug)]
pub struct PmulRankTables {
    pub layout: PmulRankLayout,
    pub signs: [Vec<u8>; 2],
    source_sha256: String,
}

#[derive(Debug)]
pub struct PmulRankData {
    pub tables: PmulRankTables,
    pub loads: Vec<Unit<PmulUnit>>,
    budget: PmulMountBudget,
}

impl std::ops::Deref for PmulRankData {
    type Target = PmulRankTables;
    fn deref(&self) -> &Self::Target {
        &self.tables
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PmulMountBudget {
    pub rank_plan_bytes: usize,
    pub index_bytes: usize,
    pub descriptor_bytes: usize,
    pub table_pinned_bytes: usize,
    pub upload_pinned_bytes: usize,
}

impl PmulMountBudget {
    /// Simultaneously live host payload during rank assembly, descriptor upload,
    /// and banked trellis upload. The three phases retire in that order.
    pub fn host_peak(&self) -> Result<usize> {
        let tables = self
            .descriptor_bytes
            .checked_add(self.table_pinned_bytes)
            .context("PMUL1x descriptor upload peak overflow")?;
        self.rank_plan_bytes
            .checked_add(self.index_bytes.max(tables).max(self.upload_pinned_bytes))
            .context("PMUL1x rank mount peak overflow")
    }

    pub fn pinned_peak(&self) -> usize {
        self.table_pinned_bytes.max(self.upload_pinned_bytes)
    }
}

fn map_bytes(map: &RankUnits) -> usize {
    map.experts.capacity() * size_of::<Vec<usize>>()
        + map
            .experts
            .iter()
            .map(|units| units.capacity() * size_of::<usize>())
            .sum::<usize>()
}

// Each distinct Arc<[u8]> allocation owns strong and weak counts and an
// aligned slice. Native channel/block byte extents are both word-aligned.
fn scale_allocation(bytes: usize) -> usize {
    2 * size_of::<usize>() + bytes.next_multiple_of(std::mem::align_of::<usize>())
}

impl PmulRankData {
    /// The planner and loader both construct this exact data image.
    pub fn layout(layer: usize, world: usize, rank: usize) -> Result<PmulRankLayout> {
        PmulRankLayout::new(layer, world, rank)
    }

    pub fn data_bytes(&self) -> usize {
        self.layout.data_bytes()
    }

    fn assemble(
        tables: PmulRankTables,
        source: &Pmul1xLayer,
        budget: PmulMountBudget,
    ) -> Result<Self> {
        let loads = tables.layout.loads(source)?;
        let rank = Self {
            tables,
            loads,
            budget,
        };
        ensure!(
            rank.host_bytes()? == budget.rank_plan_bytes,
            "PMUL1x measured rank plan differs from selected mount census"
        );
        Ok(rank)
    }

    /// Bounded integration tests have exactly one writer-authenticated index.
    #[cfg(test)]
    pub(crate) fn bounded_layer(
        layout: PmulRankLayout,
        source: &Pmul1xLayer,
        layer_seal: &str,
    ) -> Result<Self> {
        let metadata = LayerMetadata::measured(source, source.seal)?;
        let budget = layout.mount_budget(&metadata, layer_seal.len())?;
        let tables = PmulRankTables {
            layout,
            signs: source.signs(),
            source_sha256: layer_seal.to_owned(),
        };
        Self::assemble(tables, source, budget)
    }

    pub fn mount_budget(&self) -> PmulMountBudget {
        self.budget
    }

    /// Retained heap payload of the checked rank plan. The stack value and
    /// allocator bookkeeping are outside this accounting, as for v2 residency.
    pub fn host_bytes(&self) -> Result<usize> {
        fn add(total: &mut usize, count: usize, size: usize) -> Result<()> {
            *total = count
                .checked_mul(size)
                .and_then(|n| total.checked_add(n))
                .context("PMUL1x rank host metadata overflow")?;
            Ok(())
        }
        let mut bytes = self.tables.host_bytes();
        add(
            &mut bytes,
            self.loads.capacity(),
            size_of::<Unit<PmulUnit>>(),
        )?;
        let map = self.layout.unit_map();
        for unit in &self.loads {
            for (component, range) in unit.source.iter().enumerate() {
                add(&mut bytes, range.path.capacity(), 1)?;
                // The checked layer builder shares exactly one block vector
                // among every owned unit of this expert and projection.
                if component != 2 || map.experts[unit.expert].first() == Some(&unit.unit) {
                    if let Some(cached) = &range.cached {
                        add(&mut bytes, scale_allocation(cached.len()), 1)?;
                    }
                }
            }
        }
        Ok(bytes)
    }
}

impl PmulRankTables {
    pub fn host_bytes(&self) -> usize {
        self.source_sha256.capacity()
            + self.signs.iter().map(Vec::capacity).sum::<usize>()
            + map_bytes(self.layout.unit_map())
    }

    pub fn descriptors(&self, arena_address: u64) -> Result<PmulDescriptors> {
        self.layout.descriptors(arena_address)
    }

    pub fn spark_slice(&self, programs: &cuteafd_ffi::pmul1x::RolePrograms) -> Result<Pmul1xSlice> {
        ensure!(
            programs.role() == cuteafd_ffi::pmul1x::Role::Spark,
            "PMUL1x Spark slice requires Spark programs"
        );
        let map = self.layout.unit_map();
        Ok(Pmul1xSlice::for_rank(
            &self.source_sha256,
            programs.seal(),
            map.layer,
            map.world,
            map.rank,
        )?)
    }
}

impl PmulRankLayout {
    pub(crate) fn loads(&self, source: &Pmul1xLayer) -> Result<Vec<Unit<PmulUnit>>> {
        let map = self.unit_map();
        let mut loads = Vec::with_capacity(map.resident_units() * PROJECTIONS);
        for (expert, units) in map.experts.iter().enumerate() {
            let mut block_data: [Option<Arc<[u8]>>; PROJECTIONS] = Default::default();
            for &unit in units {
                for (projection, cached_block) in block_data.iter_mut().enumerate() {
                    let data = source.unit(expert, projection, unit)?;
                    ensure!(
                        data.channel.len() == CHANNEL_BYTES && data.block.len() == BLOCK_BYTES,
                        "PMUL1x checked scale extent differs from resident layout"
                    );
                    let block = cached_block
                        .get_or_insert_with(|| Arc::from(data.block))
                        .clone();
                    let source = [
                        Range {
                            path: data.trellis_path.into(),
                            offset: data.trellis_offset,
                            bytes: UNIT_BYTES,
                            cached: None,
                        },
                        Range {
                            path: data.index_path.into(),
                            offset: data.channel_offset,
                            bytes: CHANNEL_BYTES,
                            cached: Some(Arc::from(data.channel)),
                        },
                        Range {
                            path: data.index_path.into(),
                            offset: data.block_offset,
                            bytes: BLOCK_BYTES,
                            cached: Some(block),
                        },
                    ];
                    let destination = self.destination(loads.len(), expert, projection);
                    loads.push(Unit {
                        expert,
                        unit,
                        projection,
                        format: PmulUnit {
                            checksum: data.checksum,
                            first_block: unit == units[0],
                        },
                        source,
                        destination,
                    });
                }
            }
        }
        Ok(loads)
    }
}

impl PmulRankLayout {
    fn mount_budget(
        &self,
        metadata: &LayerMetadata,
        identity_bytes: usize,
    ) -> Result<PmulMountBudget> {
        let slots = self.per_projection * PROJECTIONS;
        let unit = size_of::<Unit<PmulUnit>>()
            .checked_add(metadata.unit_path_bytes)
            .and_then(|n| n.checked_add(scale_allocation(CHANNEL_BYTES)))
            .context("PMUL1x unit heap overflow")?;
        let blocks = Pmul1xSlice::EXPERTS * PROJECTIONS * scale_allocation(BLOCK_BYTES);
        let rank_plan_bytes = slots
            .checked_mul(unit)
            .and_then(|n| n.checked_add(blocks + map_bytes(&self.map) + Pmul1xSlice::HIDDEN * 2))
            .and_then(|n| n.checked_add(identity_bytes))
            .context("PMUL1x rank heap overflow")?;
        let budget = PmulMountBudget {
            rank_plan_bytes,
            index_bytes: metadata.index_heap,
            descriptor_bytes: self.descriptor_host_bytes()?,
            table_pinned_bytes: self.pointers.len(),
            upload_pinned_bytes: (UNIT_BYTES + CHANNEL_BYTES + BLOCK_BYTES)
                * super::Residency::LOAD_BANKS
                * super::Residency::LOAD_LANES,
        };
        budget.host_peak()?;
        Ok(budget)
    }
}

impl Pmul1xCatalog {
    /// Uses the selected header census, without rereading the index or
    /// materializing one source/range record per unit.
    pub fn mount_budget(&self, layout: &PmulRankLayout) -> Result<PmulMountBudget> {
        layout.mount_budget(self.metadata(layout.map.layer)?, self.identity().len())
    }

    pub fn rank_tables(&self, layer: usize, world: usize, rank: usize) -> Result<PmulRankTables> {
        let layout = PmulRankData::layout(layer, world, rank)?;
        self.rank_tables_from_layer(layout, &self.layer(layer)?)
    }

    pub fn rank_tables_from_layer(
        &self,
        layout: PmulRankLayout,
        source: &Pmul1xLayer,
    ) -> Result<PmulRankTables> {
        ensure!(
            source.seal == self.metadata(layout.map.layer)?.seal,
            "PMUL1x rank tables differ from the selected source"
        );
        let signs = source.signs();
        Ok(PmulRankTables {
            layout,
            signs,
            source_sha256: self.identity().to_owned(),
        })
    }

    pub fn rank_data(&self, layer: usize, world: usize, rank: usize) -> Result<PmulRankData> {
        let layout = PmulRankData::layout(layer, world, rank)?;
        let budget = self.mount_budget(&layout)?;
        let source = self.layer(layer)?;
        let tables = self.rank_tables_from_layer(layout, &source)?;
        PmulRankData::assemble(tables, &source, budget)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn m1_descriptor_images_match_rank_ownership_and_64bit_arena() {
        let address = 1_u64 << 36;
        for (world, rank) in [(1, 0), (2, 1), (5, 4), (6, 5)] {
            let layout = PmulRankData::layout(92, world, rank).unwrap();
            let tables = layout.descriptors(address).unwrap();
            assert_eq!(layout.pointers.start, layout.data_bytes());
            assert_eq!(layout.pointers.len(), tables.pointers.len() * 8);
            assert_eq!(layout.counts.len(), tables.counts.len() * 4);
            assert_eq!(layout.mapping.len(), tables.mapping.len() * 4);
            for region in [layout.pointers(), layout.counts(), layout.mapping()] {
                assert_eq!(region.start % 256, 0);
                assert!(region.end <= layout.resident_bytes());
            }
            let mut ordinal = 0;
            for (expert, owned) in layout.unit_map().experts.iter().enumerate() {
                let row = &tables.mapping[expert * 24..(expert + 1) * 24];
                assert_eq!(tables.counts[expert] as usize, owned.len());
                assert!(row[..owned.len()]
                    .iter()
                    .map(|v| *v as usize)
                    .eq(owned.iter().copied()));
                assert!(row[owned.len()..].iter().all(|&u| u == 0));
                for unit in 0..24 {
                    for p in 0..3 {
                        let slot = ((expert * 24 + unit) * 3 + p) * 3;
                        let ptrs = &tables.pointers[slot..slot + 3];
                        if owned.contains(&unit) {
                            assert_eq!(
                                ptrs,
                                layout
                                    .destination(ordinal, expert, p)
                                    .map(|off| address + off as u64)
                            );
                            ordinal += 1;
                        } else {
                            assert_eq!(ptrs, [0; 3]);
                        }
                    }
                }
            }
            assert_eq!(ordinal, layout.map.resident_units() * 3);
            for base in [0, 1, u64::MAX & !255] {
                assert!(layout.descriptors(base).is_err());
            }
        }
    }

    #[test]
    fn rank_images_account_native_units_scales_and_alignment() {
        for (layer, world) in [(1, 1), (92, 2), (9, 5), (92, 6), (1, 8)] {
            let mut total_units = 0;
            for rank in 0..world {
                let layout = PmulRankData::layout(layer, world, rank).unwrap();
                let mut ordinal = 0;
                let mut last_payload_end = [0; PROJECTIONS];
                let mut last_channel_end = [0; PROJECTIONS];
                for (expert, units) in layout.unit_map().experts.iter().enumerate() {
                    let mut blocks = [None; PROJECTIONS];
                    for _ in units {
                        for (projection, block) in blocks.iter_mut().enumerate() {
                            let [payload, channel, scales] =
                                layout.destination(ordinal, expert, projection);
                            assert_eq!((payload % 256, channel % 256, scales % 256), (0, 0, 0));
                            if ordinal >= PROJECTIONS {
                                assert_eq!(
                                    (payload, channel),
                                    (last_payload_end[projection], last_channel_end[projection])
                                );
                            }
                            assert_eq!(*block.get_or_insert(scales), scales);
                            assert!(scales + BLOCK_BYTES <= layout.data_bytes());
                            last_payload_end[projection] = payload + UNIT_BYTES;
                            last_channel_end[projection] = channel + CHANNEL_BYTES;
                            ordinal += 1;
                        }
                    }
                }
                assert_eq!(last_payload_end[PROJECTIONS - 1], layout.channels);
                assert_eq!(last_channel_end[PROJECTIONS - 1], layout.blocks);
                assert_eq!(
                    layout.data_bytes(),
                    layout.blocks + Pmul1xSlice::EXPERTS * PROJECTIONS * layout.block_stride
                );
                total_units += ordinal;
            }
            assert_eq!(
                total_units,
                Pmul1xSlice::EXPERTS * Pmul1xSlice::UNITS * PROJECTIONS
            );
        }
    }
}
