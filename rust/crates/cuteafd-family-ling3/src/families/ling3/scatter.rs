//! Rank-zero still image scatter, ordered between token gather and layer zero.
//! The retained host source is the only additional backing. Each unit already
//! owns the disjoint x and stage planes until its first layer starts.
use super::workspace::Workspace;
use crate::shared::{
    memory::device::{Device, Stream},
    token_table::RetainedUploads,
};
use anyhow::{Result, ensure};
use cuteafd_core::memory_layout::Category;
use cuteafd_engine::media::MediaChunk;
use cuteafd_ffi::vision::EmbeddingInjection;
use cuteafd_loader_io::shared::token_table::METADATA_SM_COPY_BYTES;
use cuteafd_loader_ling3::families::ling3::workspace::{IMAGE_UPLOAD_OWNER, image_uploads};
use cuteafd_loader_placement::placement::planner::{Allocation, Location};

pub(super) struct Scatter<'a> {
    uploads: RetainedUploads<'a>,
    inject: EmbeddingInjection<'a>,
    hidden: usize,
}

pub(super) fn check_mount(mounted: bool, mtp: usize) -> Result<()> {
    ensure!(
        !mounted && mtp == 0,
        "Ling image scatter requires a single owner and no NextN"
    );
    Ok(())
}

pub(super) fn check_prefill(
    p: &super::prefix::Placement,
    end: usize,
    mounted: bool,
    mtp: bool,
) -> Result<()> {
    ensure!(
        p.images
            .as_ref()
            .is_none_or(|i| !mtp && (mounted || i.media.needed(p.len, end).next().is_none())),
        "Ling image prefill requires admitted feature staging and no NextN"
    );
    Ok(())
}

impl<'a> Scatter<'a> {
    pub fn new(
        device: Device<'a>,
        owner: &Allocation,
        hidden: usize,
        rows: usize,
        waves: usize,
    ) -> Result<Self> {
        let shape = image_uploads(hidden, rows.try_into()?, waves.try_into()?)?;
        ensure!(
            owner.id == IMAGE_UPLOAD_OWNER
                && owner.location == Location::PINNED
                && owner.category == Category::Staging
                && owner.view.is_none()
                && owner.bytes == shape.capacity_bytes()? as u64,
            "Ling image upload admission mismatch"
        );
        device.run(|| {
            Ok(Self {
                inject: device.library.embedding_injection()?,
                uploads: RetainedUploads::new_sm_only(device, shape, IMAGE_UPLOAD_OWNER)?,
                hidden,
            })
        })
    }

    pub fn inject(
        &mut self,
        stream: &Stream<'a>,
        ws: &Workspace<'a>,
        chunk: &MediaChunk,
        rows: usize,
    ) -> Result<()> {
        const INDEX_BYTES: usize = std::mem::size_of::<u32>();
        let count = chunk.indices.len();
        let width = self.hidden;
        ensure!(
            count > 0
                && count <= rows
                && count
                    .checked_mul(INDEX_BYTES)
                    .is_some_and(|n| n <= METADATA_SM_COPY_BYTES)
                && rows <= ws.rows
                && chunk.indices.windows(2).all(|p| p[0] < p[1])
                && (chunk.indices[count - 1] as usize) < rows
                && count.checked_mul(width).and_then(|n| n.checked_mul(2))
                    == Some(chunk.features.len()),
            "Ling image rows outside singleton prefill"
        );
        let features = ws.rows("x", 0, count, width, 2)?;
        let indices = ws.rows("stage", 0, count, 1, INDEX_BYTES)?;
        let output = ws.rows("hidden", 0, rows, width, 2)?;
        let index_bytes: Vec<_> = chunk.indices.iter().copied().flat_map(u32::to_le_bytes).collect();
        stream.device.run(|| {
            // Keep every transfer on the mapped SM path. Larger transfers in
            // RetainedUploads wait for the previous reader on the host.
            for (index, bytes) in chunk.features.chunks(METADATA_SM_COPY_BYTES).enumerate() {
                let part = crate::shared::prefix::view(
                    features,
                    index * METADATA_SM_COPY_BYTES,
                    bytes.len(),
                )?;
                // SAFETY: the retained range stays live through its completion fence.
                // All uses of this unit's scratch are ordered on the rank stream.
                unsafe {
                    self.uploads.upload(part, bytes, stream.raw)?;
                }
            }
            // SAFETY: indices are ordered, unique and in bounds. All three planes
            // are disjoint, ordered after gather and before layer-zero reuse on
            // this stream. LingExecution drains the stream before dropping them.
            unsafe {
                self.uploads.upload(indices, &index_bytes, stream.raw)?;
                self.inject
                    .launch(features, indices, output, count, rows, width, 1, stream.raw)?;
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_engine::media::{EncodeJob, FakeEncoder};
    use cuteafd_loader_io::media::{
        EncoderId, ImageFamily, ImageProcessor, ProcessorConfig, RgbImage,
    };
    use cuteafd_loader_ling3::families::ling3::{
        cache::{KdaLayout, KdaState},
        workspace::{Phase, RankStep},
    };
    use cuteafd_loader_placement::placement::planner::Lifetime;

    #[test]
    fn image_staging_requires_one_owner_valid_geometry_and_no_drafter() -> Result<()> {
        check_mount(false, 0)?;
        assert!(check_mount(false, 1).is_err());
        assert!(check_mount(true, 0).is_err());
        for (hidden, rows, waves) in [
            (0, 64, 3),
            (4096, 0, 3),
            (4096, 4097, 3),
            (4096, 64, 0),
            (usize::MAX, 64, 3),
            (4096, 64, u64::MAX),
        ] {
            assert!(image_uploads(hidden, rows, waves).is_err());
        }
        let exact = image_uploads(4096, 512, 3)?;
        assert_eq!(exact.ranges, 6);
        assert_eq!(exact.bytes, 3 * (METADATA_SM_COPY_BYTES + 512 * 4));
        Ok(())
    }

    #[test]
    fn retained_unit_scatter_preserves_text_and_never_waits_on_large_features() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let lib = fixture.load()?;
        fixture.configure_memory(&lib, 0, 64 << 30)?;
        // Match native RTX device buffers. The fixture defaults to host fallback.
        fixture.configure_device_flags(&lib, 0)?;
        fixture.immediate_copies(&lib)?;
        let device = Device {
            library: &lib,
            id: 0,
        };
        let cfg = super::super::options::tests::config();
        let step = RankStep {
            cfg: &cfg,
            kda: KdaLayout::new(&cfg, 1, KdaState::F32)?,
            ranks: 1,
            mla: true,
            context: 262144,
            drafter: false,
        };
        let rows = 640;
        let ws = Workspace::allocate(device, 0, "unit.0", &step, Phase::NATIVE_PREFILL, rows)?;
        let stream = Stream::new_named(device, "test/ling-image")?;
        let shape = image_uploads(cfg.hidden, rows as u64, 1)?;
        let mut owner = Allocation::buffer(
            IMAGE_UPLOAD_OWNER,
            Location::PINNED,
            shape.capacity_bytes()? as u64,
            Lifetime::TARGET,
            Category::Staging,
            "image upload",
        );
        owner.bytes -= 1;
        assert!(Scatter::new(device, &owner, cfg.hidden, rows, 1).is_err());
        owner.bytes += 1;
        let mut wrong = owner.clone();
        wrong.location = Location::coordinator(0);
        assert!(Scatter::new(device, &wrong, cfg.hidden, rows, 1).is_err());
        wrong = owner.clone();
        wrong.category = Category::Workspace;
        assert!(Scatter::new(device, &wrong, cfg.hidden, rows, 1).is_err());
        wrong = owner.clone();
        wrong.id.push_str(".wrong");
        assert!(Scatter::new(device, &wrong, cfg.hidden, rows, 1).is_err());
        let before = fixture.events()?;
        let mut scatter = Scatter::new(device, &owner, cfg.hidden, rows, 1)?;
        assert!(
            !fixture.events()?[before.len()..].contains('V'),
            "scatter allocated another stream"
        );
        let rgb = RgbImage {
            width: 768,
            height: 768,
            data: (0..768 * 768 * 3).map(|i| (i % 251) as u8).collect(),
        };
        let image = ProcessorConfig::for_family(ImageFamily::LingStill)
            .prepare_rgb(rgb, EncoderId([1; 32]))?;
        let job = EncodeJob::image_with_pixels(
            image.key,
            [image.grid.t, image.grid.h, image.grid.w],
            image.rgb8,
            image.pixels,
            image.tokens,
            cfg.hidden,
        );
        let features = FakeEncoder::features(&job)?;
        assert!(features.len() > METADATA_SM_COPY_BYTES);
        let stride = cfg.hidden * 2;
        let out = ws.rows("hidden", 0, rows, cfg.hidden, 2)?;
        let text: Vec<u8> = (0..rows * stride).map(|i| (i % 239) as u8).collect();
        for count in [2, image.tokens, image.tokens, 3] {
            let mut chunk = MediaChunk::default();
            chunk
                .features
                .extend_from_slice(&features[..count * stride]);
            chunk.indices.extend((1..=count).map(|row| row as u32));
            lib.copy_h2d(out, &text)?;
            let before = fixture.events()?;
            scatter.inject(&stream, &ws, &chunk, rows)?;
            let issued = &fixture.events()?[before.len()..];
            let copies = chunk.features.len().div_ceil(METADATA_SM_COPY_BYTES) + 1;
            assert_eq!(issued.matches('C').count(), copies, "{issued}");
            assert_eq!(issued.matches('R').count(), copies, "{issued}");
            assert!(
                issued.ends_with('I') && !issued.contains(['S', 's']),
                "{issued}"
            );
            let mut result = vec![0; out.bytes];
            stream.copy_d2h(&mut result, out)?;
            assert_eq!(&result[..stride], &text[..stride]);
            assert_eq!(
                &result[stride..(count + 1) * stride],
                chunk.features.as_slice()
            );
            assert_eq!(
                &result[(count + 1) * stride..],
                &text[(count + 1) * stride..]
            );
            chunk.indices[0] = chunk.indices[1];
            assert!(scatter.inject(&stream, &ws, &chunk, rows).is_err());
        }
        let mut bad = MediaChunk::default();
        let before = fixture.events()?;
        assert!(scatter.inject(&stream, &ws, &bad, rows).is_err());
        bad.indices.push(0);
        assert!(scatter.inject(&stream, &ws, &bad, rows).is_err());
        bad.features.extend_from_slice(&features[..stride]);
        bad.indices[0] = rows as u32;
        assert!(scatter.inject(&stream, &ws, &bad, rows).is_err());
        assert!(scatter.inject(&stream, &ws, &bad, rows + 1).is_err());
        assert!(scatter.inject(&stream, &ws, &bad, 0).is_err());
        assert_eq!(fixture.events()?, before);

        // Two image slices separated by unmodified text.
        let sparse = MediaChunk {
            indices: vec![0, 1, 5, 6],
            features: features[..4 * stride].to_vec(),
            mask: vec![],
        };
        lib.copy_h2d(out, &text)?;
        scatter.inject(&stream, &ws, &sparse, 7)?;
        let mut result = vec![0; out.bytes];
        stream.copy_d2h(&mut result, out)?;
        assert_eq!(&result[..2 * stride], &features[..2 * stride]);
        assert_eq!(
            &result[2 * stride..5 * stride],
            &text[2 * stride..5 * stride]
        );
        assert_eq!(
            &result[5 * stride..7 * stride],
            &features[2 * stride..4 * stride]
        );

        // Exact SM boundary, including the unit's last row.
        let full = METADATA_SM_COPY_BYTES / stride;
        let dense = MediaChunk {
            indices: (0..full as u32).collect(),
            features: features[..METADATA_SM_COPY_BYTES].to_vec(),
            mask: vec![],
        };
        let before = fixture.events()?;
        scatter.inject(&stream, &ws, &dense, full)?;
        assert_eq!(fixture.events()?[before.len()..].matches('C').count(), 2);
        stream.copy_d2h(&mut result, out)?;
        assert_eq!(&result[..METADATA_SM_COPY_BYTES], dense.features.as_slice());
        Ok(())
    }

    #[test]
    fn three_wave_scatter_reuses_pending_sources_without_draining_the_stream() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let lib = fixture.load()?;
        fixture.configure_memory(&lib, 0, 64 << 30)?;
        fixture.configure_device_flags(&lib, 0)?;
        fixture.immediate_copies(&lib)?;
        fixture.queued_experts(&lib)?;
        let device = Device {
            library: &lib,
            id: 0,
        };
        let cfg = super::super::options::tests::config();
        let step = RankStep {
            cfg: &cfg,
            kda: KdaLayout::new(&cfg, 1, KdaState::F32)?,
            ranks: 1,
            mla: true,
            context: 262144,
            drafter: false,
        };
        let (rows, waves) = (64, 3);
        let units = (0..waves)
            .map(|i| {
                Workspace::allocate(
                    device,
                    0,
                    &format!("unit.{i}"),
                    &step,
                    Phase::NATIVE_PREFILL,
                    rows,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let stream = Stream::new_named(device, "test/ling-delayed")?;
        let shape = image_uploads(cfg.hidden, rows as u64, waves as u64)?;
        let owner = Allocation::buffer(
            IMAGE_UPLOAD_OWNER,
            Location::PINNED,
            shape.capacity_bytes()? as u64,
            Lifetime::TARGET,
            Category::Staging,
            "image upload",
        );
        let mut scatter = Scatter::new(device, &owner, cfg.hidden, rows, waves)?;
        let rgb = RgbImage {
            width: 768,
            height: 768,
            data: (0..768 * 768 * 3).map(|i| (i % 251) as u8).collect(),
        };
        let image = ProcessorConfig::for_family(ImageFamily::LingStill)
            .prepare_rgb(rgb, EncoderId([1; 32]))?;
        let job = EncodeJob::image_with_pixels(
            image.key,
            [image.grid.t, image.grid.h, image.grid.w],
            image.rgb8,
            image.pixels,
            image.tokens,
            cfg.hidden,
        );
        let mut features = FakeEncoder::features(&job)?.to_vec();
        let bytes = rows * cfg.hidden * 2;
        assert_eq!(features.len(), 9 * bytes);
        let before = fixture.events()?;
        for (i, part) in features.chunks_exact_mut(bytes).enumerate() {
            // Distinguish repeated FakeEncoder rows across successive wraps.
            part[0] = i as u8;
            let chunk = MediaChunk {
                indices: (0..rows as u32).collect(),
                features: part.to_vec(),
                mask: vec![],
            };
            scatter.inject(&stream, &units[i % waves], &chunk, rows)?;
            // No explicit progress. Source fences precede scatter itself, so
            // unit 4 retires unit 1's copies, unit 5 runs its scatter, etc.
            let issued = &fixture.events()?[before.len()..];
            assert_eq!(
                issued.matches('I').count(),
                i.saturating_sub(waves),
                "{issued}"
            );
        }
        stream.drain()?;
        assert_eq!(fixture.events()?[before.len()..].matches('I').count(), 9);
        for (slot, ws) in units.iter().enumerate() {
            let mut landed = vec![0; bytes];
            stream.copy_d2h(&mut landed, ws.rows("hidden", 0, rows, cfg.hidden, 2)?)?;
            let start = (6 + slot) * bytes;
            assert!(landed.as_slice() == &features[start..start + bytes]);
        }
        Ok(())
    }
}
