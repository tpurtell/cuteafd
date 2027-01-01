//! Rank-local physical views for capped Spark expert migration.
use super::super::planner::{serving::spark_location, Allocation, Lifetime, View};
use crate::serving_capacity::WeightArenaLayout;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{
    expert_cache::PULL_STAGING_SLOT_ALIGN_BYTES, memory_layout::Category, remote_arena,
};

const WORD: u64 = size_of::<u64>() as u64;

/// Rank-local writeback credits. The RTX spare permits reusing the drained
/// Spark slot. Only the host landing is registered, never the GPU workspace.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Writeback {
    pub images: usize,
    pub stride: u64,
    pub repack_bytes: u64,
    pub landing_bytes: u64,
    pub registration_bytes: u64,
}

impl Writeback {
    pub const LANDING_GROUP: &'static str = "Spark expert host landing";

    /// One strict readback MR per initiator port, shared by every participating rank.
    pub fn readback_allocation(id: impl Into<String>) -> Allocation {
        let page = remote_arena::REMOTE_ARENA_DMABUF_ALIGN as u64;
        let mut words = Allocation::buffer(
            id, super::super::planner::Location::PINNED, page, Lifetime::RESIDENT,
            Category::Transport, cuteafd_core::expert_cache::OWNER_WRITEBACK_WORDS,
        );
        words.alignment = page;
        words
    }

    pub fn price(image: u64, images: usize) -> Result<Self> {
        // Use the same checked 4 KiB slot geometry as the forward path,
        // without the GPU dma-buf export over-allocation.
        let (stride, repack_bytes) =
            cuteafd_core::expert_cache::online_pull_area_logical_bytes(image, images)?;
        // One ready word per image in the same registered host arena. Plan
        // for base pages like the Spark export ring until backing is known.
        let landing_bytes = (images as u64)
            .checked_mul(WORD)
            .and_then(|n| repack_bytes.checked_add(n))
            .and_then(|n| n.checked_next_multiple_of(remote_arena::REMOTE_ARENA_THP_BYTES as u64))
            .context("Spark writeback landing overflow")?;
        ensure!(
            landing_bytes <= isize::MAX as u64,
            "Spark landing exceeds host slice bounds"
        );
        let registration_bytes = remote_arena::registration_overhead_bytes_for_backing(
            landing_bytes,
            0,
            remote_arena::REMOTE_ARENA_DMABUF_ALIGN as u64,
        )?;
        Ok(Self {
            images,
            stride,
            repack_bytes,
            landing_bytes,
            registration_bytes,
        })
    }

    /// The host arena mirrors GPU image offsets followed by a packed array of
    /// ready words. Interleaving the words would misalign every subsequent DMA.
    /// Only the three roots consume RAM. Views also participate in reconciliation.
    pub fn layout(
        &self,
        prefix: &str,
        rank: usize,
    ) -> Result<(WeightArenaLayout, Vec<Allocation>)> {
        ensure!(
            *self == Self::price(self.stride, self.images)?,
            "inconsistent Spark writeback geometry"
        );
        u8::try_from(rank).context("Spark rank overflow")?;
        let location = spark_location(rank);
        u32::try_from(self.images).context("Spark image slot count overflow")?;
        let stride = usize::try_from(self.stride)?;
        let repack = WeightArenaLayout::new(
            format!("{prefix}.repack"),
            (0..self.images).map(|i| (format!("image.{i}"), stride)),
        )?;
        ensure!(
            repack.bytes() as u64 == self.repack_bytes,
            "Spark repack extent differs from admission"
        );
        let mut gpu = Allocation::buffer(
            repack.id(),
            location,
            self.repack_bytes,
            Lifetime::RESIDENT,
            Category::Workspace,
            "Spark expert repack",
        );
        gpu.alignment = repack.base_align() as u64;
        let mut host = Allocation::buffer(
            format!("{prefix}.landing"),
            location,
            self.landing_bytes,
            Lifetime::RESIDENT,
            Category::Transport,
            Self::LANDING_GROUP,
        );
        host.alignment = remote_arena::REMOTE_ARENA_THP_BYTES as u64;
        let registration = Allocation::buffer(
            format!("{prefix}.registration"),
            location,
            self.registration_bytes,
            Lifetime::RESIDENT,
            Category::Transport,
            remote_arena::OWNER_REMOTE_ARENA_REGISTRATION,
        );
        let mut views = Vec::new();
        for i in 0..self.images {
            let image = format!("image.{i}");
            let view = repack.view(&image).context("missing Spark repack image")?;
            let offset = view.offset() as u64;
            let ready = self
                .repack_bytes
                .checked_add((i as u64) * WORD)
                .context("Spark ready offset overflow")?;
            ensure!(
                offset == (i as u64) * self.stride
                    && view.bytes() == stride
                    && offset
                        .checked_add(self.stride)
                        .is_some_and(|end| end <= self.repack_bytes),
                "Spark image outside payload area"
            );
            for (root, name, start, bytes, alignment) in [
                (&gpu, image.clone(), offset, self.stride, gpu.alignment),
                (
                    &host,
                    image,
                    offset,
                    self.stride,
                    PULL_STAGING_SLOT_ALIGN_BYTES,
                ),
                (&host, format!("ready.{i}"), ready, WORD, WORD),
            ] {
                ensure!(
                    root.alignment % alignment == 0
                        && start % alignment == 0
                        && start
                            .checked_add(bytes)
                            .is_some_and(|end| end <= root.bytes),
                    "invalid Spark writeback view {}.{name}",
                    root.id
                );
                let mut part = Allocation::buffer(
                    format!("{}.{name}", root.id),
                    location,
                    bytes,
                    root.lifetime,
                    root.category,
                    &root.group,
                );
                part.alignment = alignment;
                part.slot = Some(i as u32);
                part.view = Some(View {
                    backing: root.id.clone(),
                    offset: start,
                });
                views.push(part);
            }
        }
        let mut owners = vec![gpu, host, registration];
        owners.extend(views);
        Ok((repack, owners))
    }
}

#[cfg(test)]
#[test]
fn writeback_prices_aligned_images_and_ready_words_with_checked_extents() {
    let w = Writeback::price((1 << 20) - 1, 2).unwrap();
    assert_eq!((w.images, w.stride, w.repack_bytes), (2, 1 << 20, 2 << 20));
    assert_eq!(w.landing_bytes, 4 << 20);
    assert!(Writeback::price(1 << 63, 1).is_err());
    assert!(Writeback::price(0, 1).is_err());
    assert!(Writeback::price(1, 0).is_err());
    assert!(Writeback::price(u64::MAX, 1).is_err());
    assert!(Writeback::price(1, usize::MAX).is_err());
    assert!(Writeback::price(u64::MAX - 4095, 1).is_err());
}

#[test]
fn writeback_mirrors_dma_slots_and_packs_ready_words_after_payloads() {
    let w = Writeback::price((1 << 20) - 1, 2).unwrap();
    let (gpu, owners) = w.layout("test", 1).unwrap();
    assert_eq!(owners.len(), 9);
    let find = |name: &str| owners.iter().find(|o| o.id == name).unwrap();
    assert_eq!(find("test.landing").alignment, 2 << 20);
    assert_eq!(find("test.registration").bytes, 136 * 1024);
    for i in 0..2 {
        let offset = i << 20;
        assert_eq!(
            gpu.view(&format!("image.{i}")).unwrap().offset() as u64,
            offset
        );
        for (root, kind, start, bytes) in [
            ("repack", "image", offset, 1 << 20),
            ("landing", "image", offset, 1 << 20),
            ("landing", "ready", (2 << 20) + i * 8, 8),
        ] {
            let part = find(&format!("test.{root}.{kind}.{i}"));
            let view = part.view.as_ref().unwrap();
            assert_eq!(view.backing, format!("test.{root}"));
            assert_eq!(
                (view.offset, part.bytes, part.slot),
                (start, bytes, Some(i as u32))
            );
            assert_eq!(view.offset % part.alignment, 0);
            assert!(view.offset + part.bytes <= find(&view.backing).bytes);
        }
    }
    for failure in 0..3 {
        let mut bad = w.clone();
        match failure {
            0 => bad.landing_bytes = w.repack_bytes,
            1 => bad.registration_bytes -= 4096,
            _ => bad.stride -= 1,
        }
        assert!(bad.layout("test", 1).is_err());
    }
}
