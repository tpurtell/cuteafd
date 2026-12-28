//! Direct checkpoint loading of contiguous vocabulary rows onto one GPU.
use super::*;
use std::ops::Range;
use cuteafd_core::memory_layout::ArenaTag;

pub struct VocabularyShard<'a> {
    allocation: Option<DeviceAllocation<'a>>,
    device_id: i32,
    tokens: Range<usize>,
    fp8: Option<crate::shared::fp8_linear::Fp8Weight<'a>>,
    packed: Option<crate::shared::packed_head::PackedHead<'a>>,
    trellis: Option<crate::shared::dense_trellis::CoreWeights<'a>>,
    programs: Option<&'a cuteafd_ffi::programs::Programs<'a>>,
    pending: std::cell::RefCell<Option<DeviceAllocation<'a>>>,
}
impl<'a> VocabularyShard<'a> {
    #[cfg(test)]
    pub fn without_resident_weights_for_test() -> Self {
        Self {
            allocation: None,
            device_id: 0,
            tokens: 0..16,
            fp8: None,
            packed: None,
            trellis: None,
            programs: None,
            pending: Default::default(),
        }
    }
    const VOCAB: usize = 129280;
    const ROW_BYTES: usize = 5120 * 2;

    fn trellis_shard_rank(tokens: &Range<usize>) -> Result<(usize, usize)> {
        if *tokens == (0..Self::VOCAB) {
            Ok((0, 1))
        } else if *tokens == (0..Self::VOCAB / 2) {
            Ok((0, 2))
        } else if *tokens == (Self::VOCAB / 2..Self::VOCAB) {
            Ok((1, 2))
        } else {
            anyhow::bail!("unsupported EXL3 vocabulary shard range {tokens:?} (expected whole 0..129280 or TP2 halves)")
        }
    }

    pub fn device_bytes(catalog: &OfficialV41Catalog, tokens: Range<usize>) -> Result<usize> {
        ensure!(tokens.start < tokens.end && tokens.end <= Self::VOCAB,
            "invalid vocabulary shard token range");
        if super::super::v41_trellis_core::has_module(catalog, "head") {
            let (rank, ranks) = Self::trellis_shard_rank(&tokens)?;
            return super::super::v41_trellis_core::module_bytes_from_catalog(
                catalog,
                "head",
                cuteafd_loader_placement::formats::trellis_core::CoreSplit::Output,
                rank,
                ranks,
            );
        }
        ensure!(NativeRtxTensors::plan(catalog, &["head.weight".into()])? == Self::VOCAB * Self::ROW_BYTES,
            "unexpected vocabulary checkpoint geometry");
        Ok(tokens.len() * Self::ROW_BYTES)
    }

    /// Peak GPU allocation while packing. Final residency is smaller in `all` and `packed`.
    pub fn load_bytes(catalog: &OfficialV41Catalog, tokens: Range<usize>) -> Result<usize> {
        let source = Self::device_bytes(catalog, tokens)?;
        if super::super::v41_trellis_core::has_module(catalog, "head") {
            return Ok(source);
        }
        Ok(Self::peak_bytes(source, super::fp8_head()))
    }
    fn peak_bytes(source: usize, mode: super::Fp8Head) -> usize {
        mode.load_bytes(source as u64) as usize
    }

    /// Device-free recipe shared with header-only startup admission checks.
    pub fn pack_steps(whole: crate::shared::experts::rtx::dense::Rect, device: i32,
        values: CuteafdDeviceBuffer, scale: CuteafdDeviceBuffer,
    ) -> Result<Vec<crate::shared::experts::rtx::dense::Step>> {
        use crate::shared::experts::rtx::dense::{Job, Step};
        let rows = whole.rows.len();
        ensure!(whole.width() == Self::ROW_BYTES && rows % 16 == 0,
            "vocabulary rows are not whole 16-row tiles");
        let per = 16;
        Ok((0..rows).step_by(per).map(|first| Step { device,
            rects: vec![whole.sub(first..first + per)], jobs: vec![Job::W8a16Pack { n: per, k: 5120,
                rule: crate::shared::fp8_linear::Fp8Scales::Best,
                packed: CuteafdDeviceBuffer { ptr: values.ptr.cast::<u8>().wrapping_add(first * 5120).cast(),
                    bytes: per * 5120, ..values },
                scale: CuteafdDeviceBuffer { ptr: scale.ptr.cast::<u8>().wrapping_add(first * 160).cast(),
                    bytes: per * 160, ..scale },
            }] }).collect())
    }

    /// The caller scopes construction/destruction to the owning GPU. Admission
    /// precedes allocation and payload reads. No full-head GPU staging is used.
    #[cfg(test)]
    pub fn load(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        tokens: Range<usize>, budget: usize, staging_bytes: usize) -> Result<Self> {
        Self::load_in(library, catalog, tokens, budget, staging_bytes, None)
    }
    pub fn load_in(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        tokens: Range<usize>, budget: usize, staging_bytes: usize,
        arena: Option<&DeviceWeightArena<'a>>) -> Result<Self> {
        Self::load_in_with_programs(library, catalog, tokens, budget, staging_bytes, arena, None)
    }
    pub fn load_in_with_programs(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        tokens: Range<usize>, budget: usize, staging_bytes: usize,
        arena: Option<&DeviceWeightArena<'a>>,
        programs: Option<&'a cuteafd_ffi::programs::Programs<'a>>) -> Result<Self> {
        let bytes = Self::device_bytes(catalog, tokens.clone())?;
        ensure!(Self::load_bytes(catalog, tokens.clone())? <= budget, "vocabulary shard peak load exceeds device budget");
        ensure!((1..=64 * 1024 * 1024).contains(&staging_bytes),
            "vocabulary pinned staging must be 1 byte through 64 MiB");
        if super::super::v41_trellis_core::has_module(catalog, "head") {
            let programs = programs.context("V4.1 EXL3 vocabulary head requires dense-trellis Programs")?;
            let (rank, ranks) = Self::trellis_shard_rank(&tokens)?;
            let device_id = library.cuda_get_device()?;
            let device = Device { library, id: device_id };
            let weights = super::super::v41_trellis_core::load_module_in(
                device,
                catalog,
                "head",
                cuteafd_loader_placement::formats::trellis_core::CoreSplit::Output,
                rank,
                ranks,
                arena,
                ArenaTag::weights("v41/target"),
            )?;
            ensure!(
                weights.shape == [tokens.len(), 5120],
                "EXL3 vocabulary shard shape {:?} differs from expected [{}, 5120]",
                weights.shape,
                tokens.len()
            );
            tracing::info!(
                device_id,
                rows = tokens.len(),
                trellis_bytes = super::super::v41_trellis_core::weights_bytes(&weights),
                bits = weights.width(),
                "V4.1 EXL3 vocabulary residency"
            );
            return Ok(Self {
                allocation: None,
                device_id,
                tokens,
                fp8: None,
                packed: None,
                trellis: Some(weights),
                programs: Some(programs),
                pending: std::cell::RefCell::new(None),
            });
        }
        let _ = bytes;
        if catalog.fitq2().is_some_and(|fitq2| fitq2.head_input_rotated) {
            return Self::load_fitq2_input_rotated(library, catalog, tokens, arena, super::fp8_head());
        }
        Self::load_recipe(library, super::rect(catalog, "head.weight", Some(tokens))?, arena, super::fp8_head())
    }

    fn load_fitq2_input_rotated(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        tokens: Range<usize>,
        arena: Option<&DeviceWeightArena<'a>>,
        mode: super::Fp8Head,
    ) -> Result<Self> {
        use crate::shared::experts::rtx::dense::{DenseLoad, Job, Rect, Step as DenseStep, STEP_BYTES};
        use cuteafd_loader_io::formats::fitq2::{Kind, RotatedRows, DECODE_ROWS};
        use cuteafd_loader_placement::formats::fitq2::PhysicalPart;
        use std::sync::Arc;

        let manifest = catalog
            .fitq2_manifest()
            .context("V4.1 FITQ 2.0 input-rotated head requires full catalog manifest")?;
        let record = manifest
            .records
            .get("head.weight")
            .context("missing FITQ 2.0 head.weight record")?;
        let encoding = record
            .kind
            .encoding()
            .context("FITQ 2.0 head.weight is not an input-rotated record")?;
        ensure!(
            encoding.rot_out == 1 && record.shape == [Self::VOCAB, 5120],
            "unexpected FITQ 2.0 head.weight geometry/rotation"
        );
        let decoder = Arc::new(RotatedRows::new(encoding, [Self::VOCAB, 5120])?);
        let row_step = decoder.row_step();
        ensure!(
            tokens.start % row_step == 0 && tokens.end % row_step == 0,
            "FITQ 2.0 head shard range {tokens:?} not aligned to row_step {row_step}"
        );
        let signs_rec = manifest
            .records
            .get(encoding.sign_in)
            .with_context(|| format!("missing FITQ 2.0 head sign_in {}", encoding.sign_in))?;
        ensure!(
            signs_rec.kind == Kind::Signs && signs_rec.shape == [5120],
            "invalid FITQ 2.0 head input signs"
        );
        let sign_part = PhysicalPart::from_record(signs_rec, "bits")?;
        let scale_part = PhysicalPart::from_record(record, "s_row")?;
        let data_part = PhysicalPart::from_record(record, decoder.field())?;
        let sign_len = usize::try_from(sign_part.byte_length)?;
        let sign_rect = Rect::from_fitq2_part(catalog.snapshot(), &sign_part, sign_len, 0..1, 0..sign_len)?;

        let device_id = library.cuda_get_device()?;
        let dense = DenseLoad::mount(library);
        let rows = tokens.len();
        let bytes = rows * Self::ROW_BYTES;
        let transient_bf16 = matches!(mode, super::Fp8Head::Packed | super::Fp8Head::All);
        let allocation = if transient_bf16 {
            DeviceAllocation::new(library, bytes, Tag::staging("v41/head.bf16"))?
        } else {
            super::allocation(library, arena, "head.bf16", bytes)?
        };

        let per_row_encoded = if let Some(tile) = decoder.tile_bytes() {
            5120 * tile / 256 + 4
        } else {
            5120 + 4
        };
        let step_rows = (STEP_BYTES.saturating_sub(sign_len) / per_row_encoded)
            .min(DECODE_ROWS)
            / row_step
            * row_step;
        ensure!(step_rows > 0, "FITQ 2.0 head block exceeds STEP_BYTES");

        let stream = library.cuda_stream_create()?;
        let staged = (|| -> Result<()> {
            for start in (tokens.start..tokens.end).step_by(step_rows) {
                let end = (start + step_rows).min(tokens.end);
                let scale_rect = Rect::from_fitq2_part(
                    catalog.snapshot(),
                    &scale_part,
                    Self::VOCAB * 4,
                    0..1,
                    (start * 4)..(end * 4),
                )?;
                let data_rect = if let Some(tile) = decoder.tile_bytes() {
                    Rect::from_fitq2_part(
                        catalog.snapshot(),
                        &data_part,
                        (Self::VOCAB / 16) * tile,
                        0..(5120 / 16),
                        (start / 16 * tile)..(end / 16 * tile),
                    )?
                } else {
                    Rect::from_fitq2_part(
                        catalog.snapshot(),
                        &data_part,
                        5120,
                        start..end,
                        0..5120,
                    )?
                };
                let rel = start - tokens.start;
                let dst = crate::shared::prefix::view(
                    allocation.buffer,
                    rel * Self::ROW_BYTES,
                    (end - start) * Self::ROW_BYTES,
                )?;
                dense.step(
                    DenseStep {
                        device: device_id,
                        rects: vec![scale_rect, sign_rect.clone(), data_rect],
                        jobs: vec![Job::FitqVision {
                            decoder: decoder.clone(),
                            rows: start..end,
                            sign_bytes: sign_len,
                            dst,
                        }],
                    },
                    stream,
                )?;
            }
            Ok(())
        })();
        // SAFETY: local load stream drained before destroying on both success and failure.
        let sync = unsafe { library.cuda_stream_synchronize(stream) };
        let destroy = unsafe { library.cuda_stream_destroy(stream) };
        staged.and(sync).and(destroy)?;

        let mut packed = None;
        let mut pending = None;
        let (allocation, fp8) = match mode {
            super::Fp8Head::Off => (Some(allocation), None),
            super::Fp8Head::Packed => {
                if crate::shared::experts::rtx::dense::is_recording() {
                    packed = Some(crate::shared::packed_head::PackedHead::allocate_with(
                        library,
                        rows,
                        5120,
                        |name, bytes| {
                            weight_allocation(
                                Device { library, id: device_id },
                                arena,
                                &format!("head.{name}"),
                                bytes,
                                ArenaTag::weights("v41/target"),
                            )
                        },
                    )?);
                    pending = Some(allocation);
                } else {
                    packed = Some(super::pack_packed_in(library, allocation, rows, arena)?);
                }
                (None, None)
            }
            super::Fp8Head::All | super::Fp8Head::Draft => {
                ensure!(
                    !crate::shared::experts::rtx::dense::is_recording(),
                    "FITQ 2.0 input-rotated FP8 head packing loads through the mount (use packed head for push)"
                );
                let (source, fp8_weight) = super::pack_fp8_in(library, allocation, rows, arena)?;
                (source, Some(fp8_weight))
            }
            super::Fp8Head::Exl3 => anyhow::bail!("input-rotated FITQ 2.0 head cannot use Fp8Head::Exl3"),
        };
        let (exceptions, row_exceptions) = packed.as_ref().map_or((0, 0), |head| head.exceptions());
        tracing::info!(
            device_id,
            rows = tokens.len(),
            bf16_bytes = allocation.as_ref().map_or(0, |a| a.buffer.bytes),
            fp8_bytes = fp8.as_ref().map_or(0, |w| w.bytes()),
            packed12_bytes = packed.as_ref().map_or(0, |h| h.bytes()),
            exceptions,
            row_exceptions,
            "V4.1 FITQ 2.0 input-rotated vocabulary residency"
        );
        Ok(Self {
            allocation,
            device_id,
            tokens,
            fp8,
            packed,
            trellis: None,
            programs: None,
            pending: std::cell::RefCell::new(pending),
        })
    }

    pub fn load_recipe(library: &'a NativeLibrary, whole: crate::shared::experts::rtx::dense::Rect,
        arena: Option<&DeviceWeightArena<'a>>, mode: super::Fp8Head) -> Result<Self> {
        let device_id = library.cuda_get_device()?;
        let dense = crate::shared::experts::rtx::dense::DenseLoad::mount(library);
        let tokens = whole.rows.clone();
        let rows = tokens.len();
        let bytes = whole.bytes();
        ensure!(whole.width() == Self::ROW_BYTES, "vocabulary rows must be BF16 width 5120");
        let mut packed = None;
        let mut pending = None;
        let (allocation, fp8) = if mode == super::Fp8Head::All {
            // The FP8 copy is the only resident one: pack 16-row windows of the
            // staged BF16 rows straight into it (tiles are independent).
            let device = Device { library, id: device_id };
            let packed = crate::shared::fp8_linear::Fp8Weight::allocate_with(library, rows, 5120,
                "head.fp8", |name, bytes| weight_allocation(device, arena, name, bytes, ArenaTag::weights("v41/target")))?;
            let (values, scale) = packed.buffers();
            let steps = Self::pack_steps(whole, device_id, values, scale)?;
            let stream = library.cuda_stream_create()?;
            let staged = (|| -> Result<()> {
                for step in steps { dense.step(step, stream)?; }
                Ok(())
            })();
            // SAFETY: every job drained before returning; the stream has no other users.
            unsafe { library.cuda_stream_destroy(stream)?; }
            staged?;
            (None, Some(packed))
        } else {
            // Packed conversion consumes a transient BF16 source; other modes retain it.
            let retained = (mode != super::Fp8Head::Packed).then_some(arena).flatten();
            let allocation = if mode == super::Fp8Head::Packed {
                DeviceAllocation::new(library, bytes, Tag::staging("v41/head.bf16"))?
            } else { super::allocation(library, retained, "head.bf16", bytes)? };
            dense.operand(crate::shared::experts::rtx::dense::Operand { device: device_id, buffer: allocation.buffer,
                lands: vec![(whole, 0)], bytes })?;
            match mode {
                super::Fp8Head::Off => (Some(allocation), None),
                super::Fp8Head::Packed => {
                    // The exact copy packs (and verifies) from the whole landed
                    // BF16 shard, which it then releases.
                    if crate::shared::experts::rtx::dense::is_recording() {
                        packed = Some(crate::shared::packed_head::PackedHead::allocate_with(library, rows, 5120,
                            |name, bytes| weight_allocation(Device { library, id: device_id }, arena,
                                &format!("head.{name}"), bytes, ArenaTag::weights("v41/target")))?);
                        pending = Some(allocation);
                    } else {
                        packed = Some(super::pack_packed_in(library, allocation, rows, arena)?);
                    }
                    (None, None)
                }
                _ => {
                    ensure!(!crate::shared::experts::rtx::dense::is_recording(), "the draft-only FP8 head loads through the mount");
                    let (source, packed) = super::pack_fp8_in(library, allocation, rows, arena)?;
                    (source, Some(packed))
                }
            }
        };
        let (exceptions, row_exceptions) = packed.as_ref().map_or((0, 0), |head| head.exceptions());
        tracing::info!(device_id, rows = tokens.len(), bf16_bytes = allocation.as_ref().map_or(0, |a| a.buffer.bytes),
            fp8_bytes = fp8.as_ref().map_or(0, |w| w.bytes()), packed12_bytes = packed.as_ref().map_or(0, |h| h.bytes()),
            exceptions, row_exceptions, "V4.1 vocabulary residency");
        Ok(Self { allocation, device_id, tokens, fp8, packed, trellis: None, programs: None, pending: std::cell::RefCell::new(pending) })
    }

    /// The complete push group has drained. Pack before graphs execute, then
    /// release BF16 staging; borrowed projections retain the final arena view.
    pub fn finish_push(&self) -> Result<()> {
        let mut pending = self.pending.borrow_mut();
        if let Some(source) = pending.as_ref() {
            let head = self.packed.as_ref().context("pending packed head has no destination")?;
            head.initialize(source.buffer.ptr, std::ptr::null_mut())?;
            tracing::info!(device=self.device_id, tokens=?self.tokens, packed12_bytes=head.bytes(),
                exceptions=?head.exceptions(), "V4.1 pushed vocabulary packed and verified");
            pending.take();
        }
        Ok(())
    }
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        let name = format!("gpu{}.head", self.device_id);
        if let Some(allocation) = &self.allocation { allocation.inventory(inventory, &format!("{name}.bf16"))?; }
        if let Some(fp8) = &self.fp8 { fp8.inventory(inventory, &format!("{name}.fp8"))?; }
        if let Some(packed) = &self.packed { packed.inventory(inventory, &name)?; }
        if let Some(trellis) = &self.trellis { super::super::v41_trellis_core::weights_inventory(trellis, &name, inventory)?; }
        Ok(())
    }
    pub fn resident_bytes(&self) -> usize {
        self.allocation.as_ref().map_or(0, |a| a.buffer.bytes)
            + self.fp8.as_ref().map_or(0, |w| w.bytes())
            + self.packed.as_ref().map_or(0, |head| head.bytes())
            + self.trellis.as_ref().map_or(0, super::super::v41_trellis_core::weights_bytes)
    }
    pub fn weight(&self) -> Option<CuteafdDeviceBuffer> { self.allocation.as_ref().map(|a| a.buffer) }
    pub fn device_id(&self) -> i32 { self.device_id }
    /// The resident copy (`CUTEAFD_V41_FP8_HEAD`), when one was packed, or the native EXL3 head.
    pub fn copy(&self) -> Option<super::HeadCopy<'_, 'a>> {
        if let (Some(weights), Some(programs)) = (&self.trellis, self.programs) {
            return Some(super::HeadCopy::Trellis(weights, programs));
        }
        self.packed.as_ref().map(super::HeadCopy::Packed).or(self.fp8.as_ref().map(super::HeadCopy::Fp8))
    }
    /// Native EXL3 head weights, when this shard is trellis-quantized.
    pub fn trellis(&self) -> Option<(&crate::shared::dense_trellis::CoreWeights<'a>, &'a cuteafd_ffi::programs::Programs<'a>)> {
        self.trellis.as_ref().zip(self.programs)
    }
    pub fn tokens(&self) -> Range<usize> { self.tokens.clone() }
    #[doc(hidden)]
    pub fn packed_head(&self) -> Option<&crate::shared::packed_head::PackedHead<'a>> { self.packed.as_ref() }
    #[doc(hidden)]
    pub fn has_pending_push(&self) -> bool { self.pending.borrow().is_some() }
}

#[cfg(test)]
pub mod tests {
    use super::*;

    #[test]
    fn vocabulary_pack_admits_source_and_destinations() {
        let source = 129280 * 10240;
        assert_eq!(VocabularyShard::peak_bytes(source, Fp8Head::Off), source);
        for mode in [Fp8Head::Draft, Fp8Head::All] {
            assert_eq!(VocabularyShard::peak_bytes(source, mode), source + 129280 * (5120 + 160));
        }
        // The exact copy's single allocation lands beside the whole BF16 source.
        for rows in [129280, 64640] {
            let layout = cuteafd_core::packed_head::PackedHeadLayout::new(rows, 5120).unwrap();
            assert_eq!(VocabularyShard::peak_bytes(rows * 10240, Fp8Head::Packed), rows * 10240 + layout.total_bytes());
        }
    }

    #[test]
    fn trellis_vocabulary_shard_ranks_accept_whole_and_tp2_halves_only() {
        assert_eq!(VocabularyShard::trellis_shard_rank(&(0..129280)).unwrap(), (0, 1));
        assert_eq!(VocabularyShard::trellis_shard_rank(&(0..64640)).unwrap(), (0, 2));
        assert_eq!(VocabularyShard::trellis_shard_rank(&(64640..129280)).unwrap(), (1, 2));
        for invalid in [0..16, 0..64512, 128..129280, 64640..129024] {
            assert!(VocabularyShard::trellis_shard_rank(&invalid).is_err(), "{invalid:?}");
        }
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB, CUTEAFD_SNAPSHOT and two CUDA GPUs"]
    fn dual_vocabulary_shards_match_complete_checkpoint_ranges() -> Result<()> {
        let lib = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(std::path::Path::new(&std::env::var("CUTEAFD_SNAPSHOT")?))?;
        let reader = catalog.coordinator_tensor_reader("head.weight")?;
        lib.cuda_set_device(0)?;
        let mut shards = Vec::new();
        for (id, tokens) in [(0, 0..64640), (1, 64640..129280)] {
            let device = Device { library: &lib, id };
            let bytes = VocabularyShard::device_bytes(&catalog, tokens.clone())?;
            assert_eq!(bytes, 661913600);
            assert!(device.run(|| VocabularyShard::load(&lib, &catalog, tokens.clone(), bytes - 1, 7 << 20)).is_err());
            let shard = device.own(|| VocabularyShard::load(&lib, &catalog, tokens.clone(), bytes, 7 << 20))?;
            assert_eq!(shard.tokens(), tokens);
            assert_eq!(shard.weight().context("test requires BF16 head")?.bytes, bytes);
            let mut expected = vec![0u8; 7 << 20];
            let mut actual = vec![0u8; expected.len()];
            for offset in (0..bytes).step_by(expected.len()) {
                let count = expected.len().min(bytes - offset);
                reader.read_into((tokens.start * VocabularyShard::ROW_BYTES + offset) as u64,
                    &mut expected[..count])?;
                let buffer = shard.weight().context("test requires BF16 head")?;
                let source = CuteafdDeviceBuffer {
                    ptr: unsafe { buffer.ptr.cast::<u8>().add(offset).cast() }, bytes: count, ..buffer
                };
                device.run(|| lib.copy_d2h_quiescent(&mut actual[..count], source))?;
                ensure!(actual[..count] == expected[..count], "vocabulary shard differs on GPU {id} at byte {offset}");
            }
            eprintln!("PASS GPU {id} vocabulary tokens {tokens:?}: all {bytes} bytes match checkpoint");
            shards.push(shard);
        }
        for tokens in [0..0, 129280..129281, 129281..129282] {
            assert!(VocabularyShard::device_bytes(&catalog, tokens).is_err());
        }
        drop(shards);
        assert_eq!(lib.cuda_get_device()?, 0);
        Ok(())
    }
}

#[cfg(test)]
impl VocabularyShard<'_> {
    pub fn visit(&self, prefix: &str, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        if let Some(a) = &self.allocation { f(format!("{prefix}bf16"), a.buffer); }
        if let Some(w) = &self.fp8 { w.visit(&format!("{prefix}fp8."), f); }
        if let Some(head) = &self.packed { head.visit(prefix, f); }
        if let Some(trellis) = &self.trellis {
            f(format!("{prefix}trellis"), trellis.payload.buffer);
            f(format!("{prefix}suh"), trellis.suh.buffer);
            f(format!("{prefix}svh"), trellis.svh.buffer);
        }
    }
}
