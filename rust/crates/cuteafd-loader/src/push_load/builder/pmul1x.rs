//! Projection-major K1.5 source spans for direct SparkNest delivery.
use super::{Builder, Destination, Result, Source, add, invalid, mul};
use crate::plan::exlr8::{
    pmul1x::{EXPERTS, HIDDEN, Pmul1xLayer, UNIT_BYTES, UNITS},
    residency::pmul1x::PmulRankLayout,
};
use std::path::Path;

#[derive(Clone, Debug)]
pub struct PmulSources {
    layer: usize,
    projections: Vec<[Source; 3]>,
}

impl PmulSources {
    pub fn from_layer(source: &Pmul1xLayer) -> Result<Self> {
        let mut projections = Vec::with_capacity(3);
        let extent = |path: &Path, offset, bytes| Source {
            path: path.into(),
            offset,
            bytes,
        };
        for projection in 0..3 {
            let unit = source.unit(0, projection, 0)?;
            projections.push([
                extent(
                    unit.trellis_path,
                    unit.trellis_offset,
                    (EXPERTS * UNITS * UNIT_BYTES) as u64,
                ),
                extent(
                    unit.index_path,
                    unit.channel_offset,
                    (EXPERTS * UNITS * 256) as u64,
                ),
                extent(
                    unit.index_path,
                    unit.block_offset,
                    (EXPERTS * (HIDDEN / 128) * 2) as u64,
                ),
            ]);
        }
        Ok(Self {
            layer: source.layer(),
            projections,
        })
    }

    pub fn heap_bytes(&self) -> usize {
        self.projections.capacity() * size_of::<[Source; 3]>()
            + self
                .projections
                .iter()
                .flatten()
                .map(|source| source.path.capacity())
                .sum::<usize>()
    }

    /// Rotated global unit IDs form one arithmetic progression per rank. The
    /// shared block scale has one padded destination row per expert/projection.
    /// Signs and address-dependent descriptor tables are initialized after Done.
    pub fn append(
        &self,
        builder: &mut Builder,
        layout: &PmulRankLayout,
        destination: Destination,
    ) -> Result<()> {
        if self.layer != layout.unit_map().layer
            || destination.bytes != layout.resident_bytes() as u64
        {
            return Err(invalid(
                "PMUL1x push region differs from its admitted rank layout",
            ));
        }
        let map = layout.unit_map();
        let mut selected = map
            .experts
            .iter()
            .enumerate()
            .flat_map(|(expert, units)| units.iter().map(move |&unit| expert * UNITS + unit));
        let first = selected
            .next()
            .ok_or_else(|| invalid("empty PMUL1x rank map"))?;
        if !selected
            .enumerate()
            .all(|(i, id)| id == first + (i + 1) * map.world)
        {
            return Err(invalid(
                "PMUL1x push unit map differs from rotated projection order",
            ));
        }
        let count = u32::try_from(map.resident_units())
            .map_err(|_| invalid("PMUL1x row count overflow"))?;
        for (p, components) in self.projections.iter().enumerate() {
            let offsets = layout.projection_offsets(p)?;
            for (c, width) in [UNIT_BYTES as u64, 256, (HIDDEN / 128 * 2) as u64]
                .into_iter()
                .enumerate()
            {
                let (rows, relative, source_pitch, destination_pitch) = if c == 2 {
                    (EXPERTS as u32, 0, width, layout.block_stride() as u64)
                } else {
                    (
                        count,
                        mul(first as u64, width)?,
                        mul(map.world as u64, width)?,
                        width,
                    )
                };
                let bytes = add(mul(u64::from(rows - 1), destination_pitch)?, width)?;
                let start = offsets[c] as u64;
                if add(start, bytes)? > destination.bytes {
                    return Err(invalid("PMUL1x projected source exceeds rank backing"));
                }
                builder.rows(
                    &components[c],
                    relative,
                    rows,
                    width as u32,
                    source_pitch,
                    destination_pitch,
                    Destination {
                        offset: add(destination.offset, start)?,
                        bytes,
                        ..destination
                    },
                )?;
            }
        }
        Ok(())
    }
}

/// Bytes of authenticated destination coverage retained through delivery and relocation.
/// Six destination planes fold to a single run. The three padded block-scale planes
/// each retain one strided dimension.
pub fn pmul_coverage_bytes(layers: usize) -> anyhow::Result<usize> {
    use crate::push_load::PushDestinationShape;
    use anyhow::Context;
    layers
        .checked_mul(9 * size_of::<PushDestinationShape>() + 3 * size_of::<(u64, u64)>())
        .context("PMUL1x push coverage heap overflow")
}

/// Worker host load high-water mark for each suffix. A worker drops its index,
/// checked source plan and file names before registering the ring. The receive
/// ring retires before relocation, while destination coverage and rank tables survive.
pub fn pmul_rank_push_peaks(
    catalog: &crate::plan::exlr8::pmul1x::Pmul1xCatalog,
    layers: &[usize],
    world: usize,
    rank: usize,
) -> anyhow::Result<Vec<usize>> {
    use crate::plan::exlr8::residency::pmul1x::{PmulRankData, PmulRankTables};
    use anyhow::{Context, ensure};
    use cuteafd_ffi::push_ring::{DEFAULT_SLOT_BYTES, DEFAULT_SLOTS};
    use std::ops::Range;
    ensure!(
        layers.windows(2).all(|ids| ids[0] < ids[1]),
        "unordered PMUL push layers"
    );
    let mut peaks = vec![0; layers.len() + 1];
    let mut tables = 0usize;
    let mut scratch = DEFAULT_SLOTS
        .checked_mul(DEFAULT_SLOT_BYTES)
        .context("push ring size overflow")?;
    for (i, &layer) in layers.iter().enumerate().rev() {
        let layout = PmulRankData::layout(layer, world, rank)?;
        let bytes = layout.table_host_bytes(catalog.identity().len())?;
        tables = tables
            .checked_add(bytes)
            .and_then(|n| n.checked_add(size_of::<PmulRankTables>() + size_of::<Range<usize>>()))
            .context("PMUL1x push table heap overflow")?;
        let relocation = layout
            .descriptor_host_bytes()?
            .checked_add(layout.pointers().len())
            .context("PMUL1x relocation host overflow")?;
        scratch = scratch.max(relocation);
        peaks[i] = tables
            .checked_add(pmul_coverage_bytes(layers.len() - i)?)
            .and_then(|n| n.checked_add(scratch))
            .context("PMUL1x push host peak overflow")?;
    }
    Ok(peaks)
}
