//! Exact aligned regions used by the coordinator's physical weight arenas.
use anyhow::{ensure, Context, Result};
use std::{collections::BTreeMap, ops::Range};

/// One physical CUDA request and its immutable tensor views. IDs survive
/// planning/loading so granularity owners charge backings, not views.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightArenaLayout {
    id: String,
    bytes: usize,
    view_bytes: usize,
    base_align: usize,
    views: BTreeMap<String, WeightArenaView>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WeightArenaView { offset: usize, bytes: usize }
impl WeightArenaView {
    pub fn offset(&self) -> usize { self.offset }
    pub fn bytes(&self) -> usize { self.bytes }
}

impl WeightArenaLayout {
    pub const ALIGNMENT: usize = 256;
    pub const fn allocation_bytes(bytes: usize) -> usize { if bytes < Self::ALIGNMENT { Self::ALIGNMENT } else { bytes } }
    /// Preserve cudaMalloc's 256-byte alignment for every consumer (including
    /// the native K6 dispatcher and TMA's 16-byte tensor-map bases).
    pub fn new(id: impl Into<String>, tensors: impl IntoIterator<Item = (String, usize)>) -> Result<Self> {
        let id = id.into();
        ensure!(!id.is_empty(), "empty weight arena ID");
        let tensors = tensors.into_iter().collect::<Vec<_>>();
        ensure!(!tensors.is_empty(), "empty weight arena scope");
        ensure!(tensors.iter().all(|(name, bytes)| !name.is_empty() && *bytes > 0), "empty weight arena tensor");
        let packed = PackedWeightRegions::new(tensors.iter().map(|(_, bytes)| *bytes))?;
        let mut views = BTreeMap::new();
        for ((name, bytes), region) in tensors.into_iter().zip(packed.regions) {
            ensure!(views.insert(name, WeightArenaView { offset: region.start, bytes }).is_none(),
                "duplicate weight arena tensor");
        }
        Ok(Self {
            id,
            bytes: packed.bytes,
            view_bytes: packed.bytes,
            base_align: Self::ALIGNMENT,
            views,
        })
    }
    /// Workspace arena whose interior base is 64 KiB-aligned (`DEVICE_ALIGN_64K`) and whose
    /// named views carry explicit per-view alignments (`>= 256`, power of two). `bytes()` is
    /// the exact physical `cudaMalloc` size (`view_bytes + 65_536`) charged once in the ledger.
    pub fn new_aligned_64k(
        id: impl Into<String>,
        tensors: impl IntoIterator<Item = (String, usize, usize)>,
    ) -> Result<Self> {
        let id = id.into();
        ensure!(!id.is_empty(), "empty weight arena ID");
        let tensors = tensors.into_iter().collect::<Vec<_>>();
        ensure!(!tensors.is_empty(), "empty weight arena scope");
        ensure!(
            tensors.iter().all(|(name, bytes, _)| !name.is_empty() && *bytes > 0),
            "empty weight arena tensor"
        );
        let packed = PackedWeightRegions::new_aligned(
            tensors.iter().map(|(_, bytes, align)| (*bytes, *align)),
        )?;
        let bytes = cuteafd_core::aligned_device::aligned_64k_raw_bytes(packed.bytes)?;
        let mut views = BTreeMap::new();
        for ((name, view_size, _), region) in tensors.into_iter().zip(packed.regions) {
            ensure!(
                views
                    .insert(
                        name,
                        WeightArenaView {
                            offset: region.start,
                            bytes: view_size,
                        },
                    )
                    .is_none(),
                "duplicate weight arena tensor"
            );
        }
        Ok(Self {
            id,
            bytes,
            view_bytes: packed.bytes,
            base_align: cuteafd_core::aligned_device::DEVICE_ALIGN_64K,
            views,
        })
    }
    /// Rename this layout while preserving its exact backing size, alignment, and view offsets.
    pub fn with_id(mut self, id: impl Into<String>) -> Result<Self> {
        let id = id.into();
        ensure!(!id.is_empty(), "empty weight arena ID");
        self.id = id;
        Ok(self)
    }
    /// Attic maps whole slices into one Spark expert arena. Its views retain their native extents.
    pub fn spark_backing_bytes(logical: u64) -> Result<u64> {
        logical.checked_next_multiple_of(cuteafd_ffi::attic::SLICE_BYTES)
            .context("Spark expert carveout backing overflow")
    }
    pub fn with_spark_carveout(mut self) -> Result<Self> {
        ensure!(
            self.base_align == Self::ALIGNMENT,
            "Spark carveout cannot combine with 64 KiB aligned arena"
        );
        self.bytes = usize::try_from(Self::spark_backing_bytes(self.bytes.try_into()?)?)?;
        self.view_bytes = self.bytes;
        Ok(self)
    }
    pub fn id(&self) -> &str { &self.id }
    pub fn bytes(&self) -> usize { self.bytes }
    pub fn view_bytes(&self) -> usize { self.view_bytes }
    pub fn base_align(&self) -> usize { self.base_align }
    pub fn views(&self) -> &BTreeMap<String, WeightArenaView> { &self.views }
    pub fn view(&self, name: &str) -> Option<WeightArenaView> { self.views.get(name).copied() }
    pub fn payload_bytes(&self) -> usize { self.views.values().map(WeightArenaView::bytes).sum() }
    pub fn padding_bytes(&self) -> usize { self.bytes - self.payload_bytes() }
}

#[derive(Debug, Clone)]
pub struct PackedWeightRegions {
    pub regions: Vec<Range<usize>>,
    pub bytes: usize,
}

impl PackedWeightRegions {
    pub fn new(sizes: impl IntoIterator<Item = usize>) -> Result<Self> {
        Self::new_aligned(sizes.into_iter().map(|size| (size, WeightArenaLayout::ALIGNMENT)))
    }
    pub fn new_aligned(entries: impl IntoIterator<Item = (usize, usize)>) -> Result<Self> {
        let entries = entries.into_iter();
        let mut regions = Vec::with_capacity(entries.size_hint().0);
        let mut bytes = 0usize;
        for (size, align) in entries {
            ensure!(
                align >= WeightArenaLayout::ALIGNMENT && align.is_power_of_two(),
                "invalid weight region alignment {align}"
            );
            bytes = bytes.checked_add(align - 1)
                .context("weight region alignment overflow")? & !(align - 1);
            let end = bytes.checked_add(size).context("weight region extent overflow")?;
            regions.push(bytes..end);
            bytes = end;
        }
        Ok(Self { regions, bytes })
    }
}

/// Final weight and scale views shared by package admission and runtime mounts.
pub fn fp8_expert_regions(tensors: &crate::formats::fp8_experts::Fp8ExpertTensors,
    layers: &[usize], tp: usize, rank: usize,
    slicing: crate::formats::fp8_experts::Slicing) -> Result<Vec<(String, usize)>> {
    let mut regions = Vec::new();
    for &layer in layers {
        let tensors = tensors.for_layer_metadata(layer)?;
        for (index, &projection) in tensors.projections().iter().enumerate() {
            let (weights, _) = tensors.slice_bytes_with(projection, tp, rank, slicing)?;
            for (plane, bytes) in [(index * 2, weights * tensors.shape().experts),
                (index * 2 + 1, tensors.scale_region_bytes_with(projection, tp, rank, slicing)?)] {
                if bytes > 0 { regions.push((format!("{layer}.{plane}"), bytes)); }
            }
        }
    }
    Ok(regions)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_plane_order_alignment_and_final_extent() {
        let layout = PackedWeightRegions::new([3, 0, 257, 16]).unwrap();
        assert_eq!(layout.regions, [0..3, 256..256, 256..513, 768..784]);
        assert_eq!(layout.bytes, 784);
        assert_eq!(PackedWeightRegions::new([]).unwrap().bytes, 0);
        assert!(PackedWeightRegions::new([usize::MAX, 1]).is_err());
        assert!(PackedWeightRegions::new([256, usize::MAX]).is_err());
    }

    #[test]
    fn named_arena_views_match_the_single_physical_request() -> Result<()> {
        let layout = WeightArenaLayout::new("core/gpu0", [("payload".into(), 257), ("scale".into(), 2)])?;
        assert_eq!(layout.id(), "core/gpu0");
        assert_eq!(layout.bytes(), 514);
        assert_eq!(layout.payload_bytes(), 259);
        assert_eq!(layout.padding_bytes(), 255);
        assert_eq!(layout.view("scale").unwrap().offset(), 512);
        assert_eq!(layout.view("scale").unwrap().bytes(), 2);
        assert!(layout.view("absent").is_none());
        let mut regions = layout.views().values().copied().collect::<Vec<_>>();
        regions.sort_by_key(WeightArenaView::offset);
        let mut end = 0;
        for region in regions {
            assert_eq!(region.offset() % 256, 0);
            assert!(region.offset() >= end);
            end = region.offset() + region.bytes();
        }
        assert_eq!(end, layout.bytes());
        assert!(WeightArenaLayout::new("x", []).is_err());
        assert!(WeightArenaLayout::new("", [("a".into(), 1)]).is_err());
        assert!(WeightArenaLayout::new("x", [("".into(), 1)]).is_err());
        assert!(WeightArenaLayout::new("x", [("same".into(), 1), ("same".into(), 2)]).is_err());
        assert!(WeightArenaLayout::new("x", [("empty".into(), 0)]).is_err());
        assert!(WeightArenaLayout::new("x", [("a".into(), usize::MAX), ("b".into(), 1)]).is_err());
        Ok(())
    }

    #[test]
    fn aligned_64k_arena_charges_exact_padding_and_preserves_per_view_alignment() -> Result<()> {
        use cuteafd_core::aligned_device::{DEVICE_ALIGN_64K, DEVICE_ALIGN_64K_PAD};
        let layout = WeightArenaLayout::new_aligned_64k(
            "v41/test",
            [
                ("hot_a".into(), 1024, DEVICE_ALIGN_64K),
                ("meta".into(), 64, WeightArenaLayout::ALIGNMENT),
                ("hot_b".into(), 2048, DEVICE_ALIGN_64K),
            ],
        )?;
        assert_eq!(layout.base_align(), DEVICE_ALIGN_64K);
        assert_eq!(layout.view("hot_a").unwrap().offset(), 0);
        assert_eq!(layout.view("meta").unwrap().offset(), 1024);
        assert_eq!(layout.view("hot_b").unwrap().offset(), DEVICE_ALIGN_64K);
        assert_eq!(layout.view_bytes(), DEVICE_ALIGN_64K + 2048);
        assert_eq!(layout.bytes(), layout.view_bytes() + DEVICE_ALIGN_64K_PAD);
        assert_eq!(layout.padding_bytes(), layout.bytes() - (1024 + 64 + 2048));
        let renamed = layout.clone().with_id("v41/test.gpu0.1")?;
        assert_eq!(renamed.id(), "v41/test.gpu0.1");
        assert_eq!(renamed.bytes(), layout.bytes());
        assert_eq!(renamed.view_bytes(), layout.view_bytes());
        assert_eq!(renamed.base_align(), DEVICE_ALIGN_64K);
        assert_eq!(renamed.views(), layout.views());
        assert!(WeightArenaLayout::new_aligned_64k("x", [("a".into(), 256, 128)]).is_err());
        assert!(WeightArenaLayout::new_aligned_64k("x", [("a".into(), 256, 300)]).is_err());
        Ok(())
    }
}
