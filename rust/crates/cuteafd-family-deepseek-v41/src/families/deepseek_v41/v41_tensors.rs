//! Official coordinator tensors retain their native checkpoint representations.
use crate::shared::memory::Tag;
use crate::shared::memory::{DeviceAllocation, HostAllocation, device::Device,
    weight_arena::{DeviceWeightArena, weight_allocation}};
use super::v41_core_matrix::{owner_rows, CoreMatrix, CoreScratch, CoreSpec, Step};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{CuteafdDeviceBuffer, NativeLibrary};
use cuteafd_loader_placement::OfficialV41Catalog;
use std::collections::{BTreeMap, BTreeSet};
use cuteafd_core::memory_layout::ArenaTag;
#[path = "v41_tensors/vocabulary_shard.rs"]
mod vocabulary_shard;
pub use vocabulary_shard::VocabularyShard;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F16Target {
    Bf16,
    F32,
}

/// Target device dtype when a V4.1 checkpoint (e.g. Mia EXL3) stores an
/// unquantized auxiliary tensor as `F16`. Fails closed on unknown tensor roles.
pub fn f16_target_dtype(name: &str) -> Result<F16Target> {
    if name.ends_with(".ffn.gate.bias") || name.ends_with(".ffn.gate.bias_vl") {
        Ok(F16Target::F32)
    } else if name.ends_with(".weight") {
        Ok(F16Target::Bf16)
    } else {
        anyhow::bail!("{name}: unsupported F16 V4.1 coordinator tensor without declared conversion target")
    }
}

/// Exact IEEE-754 binary16 -> binary32 decode (preserves `-0.0` and all F16 subnormals).
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x03ff);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let shift = frac.leading_zeros() - 21;
            let norm_frac = (frac << shift) & 0x03ff;
            let norm_exp = 127 - 14 - shift;
            sign | (norm_exp << 23) | (norm_frac << 13)
        }
    } else if exp == 0x1f {
        sign | (0xff << 23) | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

/// IEEE-754 round-to-nearest-even narrowing from finite F32 to BF16 bits.
pub fn f32_to_bf16_rne(value: f32) -> u16 {
    let bits = value.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7fff + lsb);
    (rounded >> 16) as u16
}

/// Convert little-endian F16 bytes to BF16 bytes on host, accepting all finite values
/// including F16 subnormals and failing closed on NaN or Inf.
pub fn convert_f16_to_bf16_checked(
    name: &str,
    f16_bytes: &[u8],
    out: &mut [u8],
    base_elem: usize,
) -> Result<()> {
    ensure!(
        f16_bytes.len() % 2 == 0 && out.len() == f16_bytes.len(),
        "{name}: F16->BF16 conversion buffer length mismatch ({} vs {})",
        f16_bytes.len(),
        out.len()
    );
    for (idx, (src, dst)) in f16_bytes
        .chunks_exact(2)
        .zip(out.chunks_exact_mut(2))
        .enumerate()
    {
        let value = f16_bits_to_f32(u16::from_le_bytes([src[0], src[1]]));
        ensure!(
            value.is_finite(),
            "{name}: non-finite F16 element at index {}",
            base_elem + idx
        );
        dst.copy_from_slice(&f32_to_bf16_rne(value).to_le_bytes());
    }
    Ok(())
}

/// Promote little-endian F16 bytes to F32 bytes on host, accepting all finite values
/// including F16 subnormals and failing closed on NaN or Inf.
pub fn convert_f16_to_f32_checked(
    name: &str,
    f16_bytes: &[u8],
    out: &mut [u8],
    base_elem: usize,
) -> Result<()> {
    ensure!(
        f16_bytes.len() % 2 == 0 && out.len() == f16_bytes.len() * 2,
        "{name}: F16->F32 conversion buffer length mismatch ({} vs {})",
        f16_bytes.len(),
        out.len()
    );
    for (idx, (src, dst)) in f16_bytes
        .chunks_exact(2)
        .zip(out.chunks_exact_mut(4))
        .enumerate()
    {
        let value = f16_bits_to_f32(u16::from_le_bytes([src[0], src[1]]));
        ensure!(
            value.is_finite(),
            "{name}: non-finite F16 element at index {}",
            base_elem + idx
        );
        dst.copy_from_slice(&value.to_le_bytes());
    }
    Ok(())
}

/// Resident device bytes for coordinator tensor `name`, accounting for host
/// F16 -> F32 promotion on `.ffn.gate.bias` / `.ffn.gate.bias_vl`.
pub fn resident_tensor_bytes(catalog: &OfficialV41Catalog, name: &str) -> Result<usize> {
    let raw = usize::try_from(catalog.device_tensor_bytes(name, None)?)?;
    if catalog.tensor(name)?.metadata.dtype == cuteafd_core::DType::F16 {
        ensure!(raw % 2 == 0, "{name}: F16 tensor byte length {raw} is not even");
        match f16_target_dtype(name)? {
            F16Target::Bf16 => Ok(raw),
            F16Target::F32 => raw
                .checked_mul(2)
                .context("F16->F32 RTX resident tensor budget overflow"),
        }
    } else {
        Ok(raw)
    }
}

fn upload_f16_converted(
    library: &NativeLibrary,
    catalog: &OfficialV41Catalog,
    name: &str,
    dst: CuteafdDeviceBuffer,
    staging_bytes: usize,
) -> Result<()> {
    let target = f16_target_dtype(name)?;
    let reader = catalog.coordinator_tensor_reader(name)?;
    let raw_bytes = usize::try_from(catalog.device_tensor_bytes(name, None)?)?;
    let expected_dst_bytes = match target {
        F16Target::Bf16 => raw_bytes,
        F16Target::F32 => raw_bytes
            .checked_mul(2)
            .context("F16->F32 upload extent overflow")?,
    };
    ensure!(
        raw_bytes % 2 == 0 && dst.bytes == expected_dst_bytes,
        "{name}: F16 converted destination buffer size {} differs from expected {expected_dst_bytes}",
        dst.bytes
    );
    let max_raw_chunk = match target {
        F16Target::Bf16 => (staging_bytes & !1).max(2),
        F16Target::F32 => ((staging_bytes / 2) & !1).max(2),
    }
    .min(raw_bytes.max(2));
    let mut raw_buf = vec![0u8; max_raw_chunk];
    let mut converted_buf = vec![
        0u8;
        match target {
            F16Target::Bf16 => max_raw_chunk,
            F16Target::F32 => max_raw_chunk * 2,
        }
    ];
    let mut raw_offset = 0usize;
    let mut dst_offset = 0usize;
    while raw_offset < raw_bytes {
        let count = (raw_bytes - raw_offset).min(max_raw_chunk);
        reader.read_into(raw_offset as u64, &mut raw_buf[..count])?;
        let dst_len = match target {
            F16Target::Bf16 => {
                convert_f16_to_bf16_checked(name, &raw_buf[..count], &mut converted_buf[..count], raw_offset / 2)?;
                count
            }
            F16Target::F32 => {
                let out_len = count * 2;
                convert_f16_to_f32_checked(name, &raw_buf[..count], &mut converted_buf[..out_len], raw_offset / 2)?;
                out_len
            }
        };
        let sub = CuteafdDeviceBuffer {
            ptr: dst.ptr.wrapping_byte_add(dst_offset),
            bytes: dst_len,
            ..dst
        };
        library.copy_h2d(sub, &converted_buf[..dst_len])?;
        raw_offset += count;
        dst_offset += dst_len;
    }
    Ok(())
}

pub fn allocation<'a>(library: &'a NativeLibrary,
    arena: Option<&DeviceWeightArena<'a>>, name: &str, bytes: usize) -> Result<DeviceAllocation<'a>> {
    Ok(DeviceAllocation::from_allocation(weight_allocation(
        Device { library, id: library.cuda_get_device()? }, arena, name, bytes, ArenaTag::weights("v41/target"))?))
}

/// Checkpoint tensor `name` (an unsharded coordinator tensor) as one
/// rectangle: its rows (`rows` of them, or all), each whole.
pub fn rect(catalog: &OfficialV41Catalog, name: &str, rows: Option<std::ops::Range<usize>>)
    -> Result<crate::shared::experts::rtx::dense::Rect> {
    let tensor = catalog.tensor(name)?;
    ensure!(matches!(tensor.placement, cuteafd_loader_placement::V41TensorPlacement::CoordinatorRtx),
        "{name}: only unsharded RTX tensors land on the coordinator");
    let total = tensor.metadata.shape.first().copied().filter(|_| tensor.metadata.shape.len() >= 2).unwrap_or(1);
    let bytes = usize::try_from(tensor.metadata.byte_length)?;
    ensure!(total > 0 && bytes % total == 0, "{name}: rows do not divide the tensor");
    let rows = rows.unwrap_or(0..total);
    ensure!(rows.end <= total && !rows.is_empty(), "{name}: rows outside the tensor");
    Ok(crate::shared::experts::rtx::dense::Rect { name: name.into(), path: catalog.snapshot().join(&tensor.shard),
        base: tensor.metadata.byte_offset, row_bytes: bytes / total, rows, cols: 0..bytes / total })
}

/// Row (`axis` 0) or column (`axis` 1) half `rank` of an unsharded
/// coordinator matrix, as one rectangle.
pub fn half(catalog: &OfficialV41Catalog, name: &str, axis: usize, rank: usize)
    -> Result<crate::shared::experts::rtx::dense::Rect> {
    let tensor = catalog.tensor(name)?;
    let shape = &tensor.metadata.shape;
    ensure!(shape.len() == 2 && axis < 2 && rank < 2 && shape[axis] % 2 == 0, "{name}: no TP2 half on axis {axis}");
    let whole = rect(catalog, name, None)?;
    Ok(if axis == 0 {
        let half = shape[0] / 2;
        whole.sub(rank * half..(rank + 1) * half)
    } else {
        let width = whole.row_bytes / 2;
        crate::shared::experts::rtx::dense::Rect { cols: rank * width..(rank + 1) * width, ..whole }
    })
}

pub struct NativeRtxTensors<'a> {
    tensors: BTreeMap<String, DeviceAllocation<'a>>,
    resident_bytes: usize,
    mapped_embedding: Option<(HostAllocation<'a>, CuteafdDeviceBuffer, crate::shared::memory::HostLanding)>,
}
impl<'a> NativeRtxTensors<'a> {
    /// Target and dSpark borrow the same immutable table on both CED devices.
    #[cfg(test)]
    pub fn load_embedding(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        placement: crate::shared::memory::EmbedPlacement) -> Result<Self> {
        Self::load_embedding_in(library, catalog, placement, None)
    }
    pub fn load_embedding_in(library: &'a NativeLibrary, catalog: &OfficialV41Catalog,
        placement: crate::shared::memory::EmbedPlacement, arena: Option<&DeviceWeightArena<'a>>) -> Result<Self> {
        let names = ["embed.weight".to_owned()];
        let bytes = Self::plan(catalog, &names)?;
        if catalog.fitq2().is_some_and(|fitq2| fitq2.embed_int8row) {
            return Self::load_fitq2_int8row_embedding(library, catalog, bytes, placement, arena);
        }
        if placement == crate::shared::memory::EmbedPlacement::Gpu {
            tracing::info!(?placement, device_bytes=bytes, pinned_bytes=0, "V4.1 embedding placement (single residency, RTX0 only)");
            return Self::load_in(library, catalog, &names, bytes, 16 << 20, arena);
        }
        cuteafd_loader_placement::plan::checkpoint::Checkpoint::open(catalog.snapshot())?
            .require_untied_embedding("embed.weight")?;
        let mut storage = HostAllocation::new(library, bytes, Tag::embedding("v41/embedding"))?;
        let landing = crate::shared::memory::HostLanding::new(&mut storage);
        crate::shared::experts::rtx::dense::host_operand(crate::shared::experts::rtx::dense::HostOperand {
            device: library.cuda_get_device()?, landing: landing.clone(),
            rect: rect(catalog, "embed.weight", None)?,
        }, crate::shared::experts::rtx::push::PushPolicy::for_snapshot(catalog.snapshot())?)?;
        let alias = library.cuda_host_buffer_device_alias(storage.buffer)?;
        tracing::info!(?placement, device_bytes=0, pinned_bytes=bytes, "V4.1 embedding placement (single residency, shared target/dSpark)");
        Ok(Self { tensors: BTreeMap::new(), resident_bytes: 0, mapped_embedding: Some((storage, alias, landing)) })
    }

    #[cfg(test)]
    pub(crate) fn empty_for_tests() -> Self {
        Self {
            tensors: BTreeMap::new(),
            resident_bytes: 0,
            mapped_embedding: None,
        }
    }

    fn load_fitq2_int8row_host_embedding(
        library: &'a NativeLibrary,
        snapshot: &std::path::Path,
        manifest: &cuteafd_loader_io::formats::fitq2::Manifest,
        record_name: &str,
        expected_shape: [usize; 2],
        bytes: usize,
        placement: crate::shared::memory::EmbedPlacement,
    ) -> Result<Self> {
        use cuteafd_loader_io::formats::fitq2::Bf16Rows;
        // Pinned-host embedding has zero device bytes to push via SparkNest, so when a dense
        // push `Recorder` is active we decode directly from the mount without emitting device
        // records and mark the host landing ready immediately.
        let mut storage = HostAllocation::new(library, bytes, Tag::embedding("v41/embedding"))?;
        let landing = crate::shared::memory::HostLanding::new(&mut storage);
        let reader = Bf16Rows::open(snapshot, manifest, record_name)?;
        ensure!(
            reader.shape() == expected_shape,
            "unexpected FITQ 2.0 {record_name} shape {:?}",
            reader.shape()
        );
        reader.read_into(0..expected_shape[0], storage.bytes_mut())?;
        landing.ready.store(true, std::sync::atomic::Ordering::Release);
        let alias = library.cuda_host_buffer_device_alias(storage.buffer)?;
        tracing::info!(
            ?placement,
            device_bytes = 0,
            pinned_bytes = bytes,
            "V4.1 FITQ 2.0 int8row embedding placement (pinned host)"
        );
        Ok(Self {
            tensors: BTreeMap::new(),
            resident_bytes: 0,
            mapped_embedding: Some((storage, alias, landing)),
        })
    }

    fn load_fitq2_int8row_embedding(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        bytes: usize,
        placement: crate::shared::memory::EmbedPlacement,
        arena: Option<&DeviceWeightArena<'a>>,
    ) -> Result<Self> {
        use crate::shared::experts::rtx::dense::{DenseLoad, Job, Rect, Step as DenseStep};
        use cuteafd_loader_io::formats::fitq2::DECODE_ROWS;
        use cuteafd_loader_placement::formats::fitq2::PhysicalPart;

        const VOCAB: usize = 129280;
        const COLS: usize = 5120;
        ensure!(bytes == VOCAB * COLS * 2, "unexpected FITQ 2.0 embed.weight BF16 byte count {bytes}");
        let manifest = catalog
            .fitq2_manifest()
            .context("V4.1 FITQ 2.0 int8row embedding load requires full catalog manifest")?;
        if placement == crate::shared::memory::EmbedPlacement::Gpu {
            let record = manifest
                .records
                .get("embed.weight")
                .context("missing FITQ 2.0 embed.weight record")?;
            let scales = PhysicalPart::from_record(record, "scale")?;
            let u8_part = PhysicalPart::from_record(record, "u8")?;
            let device = library.cuda_get_device()?;
            let allocation = DeviceAllocation::from_allocation(weight_allocation(
                Device { library, id: device },
                arena,
                "embed.weight",
                bytes,
                ArenaTag::weights("v41/target"),
            )?);
            let dense = DenseLoad::mount(library);
            let stream = library.cuda_stream_create()?;
            let staged = (|| -> Result<()> {
                for start in (0..VOCAB).step_by(DECODE_ROWS) {
                    let end = (start + DECODE_ROWS).min(VOCAB);
                    let scale_rect = Rect::from_fitq2_part(catalog.snapshot(), &scales, 2, start..end, 0..2)?;
                    let u8_rect = Rect::from_fitq2_part(catalog.snapshot(), &u8_part, COLS, start..end, 0..COLS)?;
                    let dst = crate::shared::prefix::view(
                        allocation.buffer,
                        start * COLS * 2,
                        (end - start) * COLS * 2,
                    )?;
                    dense.step(
                        DenseStep {
                            device,
                            rects: vec![scale_rect, u8_rect],
                            jobs: vec![Job::Fitq2Int8Rows {
                                rows: start..end,
                                cols: COLS,
                                dst,
                            }],
                        },
                        stream,
                    )?;
                }
                Ok(())
            })();
            // SAFETY: stream created locally; drain before destroying on both success and failure.
            let sync = unsafe { library.cuda_stream_synchronize(stream) };
            let destroy = unsafe { library.cuda_stream_destroy(stream) };
            staged.and(sync).and(destroy)?;
            tracing::info!(?placement, device_bytes = bytes, pinned_bytes = 0, "V4.1 FITQ 2.0 int8row embedding placement (RTX GPU)");
            return Ok(Self {
                tensors: BTreeMap::from([("embed.weight".to_owned(), allocation)]),
                resident_bytes: bytes,
                mapped_embedding: None,
            });
        }
        Self::load_fitq2_int8row_host_embedding(
            library,
            catalog.snapshot(),
            manifest,
            "embed.weight",
            [VOCAB, COLS],
            bytes,
            placement,
        )
    }

    pub fn plan(catalog: &OfficialV41Catalog, names: &[String]) -> Result<usize> {
        ensure!(!names.is_empty(), "RTX tensor set is empty");
        let mut seen = BTreeSet::new();
        names.iter().try_fold(0usize, |total, name| {
            ensure!(seen.insert(name), "duplicate RTX tensor {name}");
            ensure!(
                !name.contains(".ffn.experts."),
                "routed expert weights require native expert packing"
            );
            let bytes = resident_tensor_bytes(catalog, name)?;
            total
                .checked_add(bytes)
                .context("RTX resident tensor budget overflow")
        })
    }
    /// Admission precedes allocation and payload reads; bounded pinned staging is
    /// released after synchronous uploads. Engram tables cannot enter this path.
    #[cfg(test)]
    pub fn load(
        library: &'a NativeLibrary,
        catalog: &OfficialV41Catalog,
        names: &[String],
        device_budget: usize,
        staging_bytes: usize,
    ) -> Result<Self> {
        Self::load_in(library, catalog, names, device_budget, staging_bytes, None)
    }

    pub fn load_in(library: &'a NativeLibrary, catalog: &OfficialV41Catalog, names: &[String],
        device_budget: usize, staging_bytes: usize, arena: Option<&DeviceWeightArena<'a>>) -> Result<Self> {
        let resident_bytes = Self::plan(catalog, names)?;
        ensure!(
            resident_bytes <= device_budget,
            "RTX tensor set exceeds device budget"
        );
        ensure!(
            staging_bytes > 0 && staging_bytes <= 64 * 1024 * 1024,
            "RTX pinned staging must be 1 byte through 64 MiB"
        );
        let dense = crate::shared::experts::rtx::dense::DenseLoad::mount(library);
        let device = library.cuda_get_device()?;
        let mut tensors = BTreeMap::new();
        for name in names {
            let bytes = resident_tensor_bytes(catalog, name)?;
            let allocation = DeviceAllocation::from_allocation(weight_allocation(
                Device { library, id: device }, arena, name, bytes, ArenaTag::weights("v41/target"))?);
            if catalog.tensor(name)?.metadata.dtype == cuteafd_core::DType::F16 {
                // Convert F16 aux weights/biases on host and upload directly so
                // recorded raw-byte push groups cannot overwrite them with unconverted F16.
                upload_f16_converted(library, catalog, name, allocation.buffer, staging_bytes)?;
            } else {
                dense.operand(crate::shared::experts::rtx::dense::Operand { device, buffer: allocation.buffer,
                    lands: vec![(rect(catalog, name, None)?, 0)], bytes })?;
            }
            tensors.insert(name.clone(), allocation);
        }
        Ok(Self {
            tensors,
            resident_bytes,
            mapped_embedding: None,
        })
    }
    /// Borrowed native representation; never free or retain after the owner drops.
    pub fn get(&self, name: &str) -> Result<CuteafdDeviceBuffer> {
        if name == "embed.weight" {
            if let Some((_, alias, landing)) = &self.mapped_embedding {
                ensure!(landing.ready.load(std::sync::atomic::Ordering::Acquire),
                    "host embedding is recorded but not committed");
                return Ok(*alias);
            }
        }
        Ok(self
            .tensors
            .get(name)
            .with_context(|| format!("RTX tensor is not resident: {name}"))?
            .buffer)
    }
    /// Header-only geometry for workspace construction before payload commit.
    pub fn embedding_layout(&self) -> Result<(usize, i32)> {
        if let Some((_, alias, _)) = &self.mapped_embedding {
            return Ok((alias.bytes, alias.device_id));
        }
        let buffer = self.get("embed.weight")?;
        Ok((buffer.bytes, buffer.device_id))
    }
    pub fn resident_bytes(&self) -> usize {
        self.resident_bytes
    }
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        for (name, allocation) in &self.tensors { allocation.inventory(inventory, name)?; }
        if let Some((owner, _, _)) = &self.mapped_embedding { inventory.pinned("embed.weight", owner.buffer)?; }
        Ok(())
    }
}

/// One vocabulary weight shared by the backbone and dSpark. Each execution
/// owns its handle and workspace; `all` retains only the packed FP8 weight,
/// `packed` only the exact 12-bit copy.
pub struct VocabularyHead<'library> {
    shard: VocabularyShard<'library>,
}

/// Vocabulary heads (`CUTEAFD_V41_FP8_HEAD`): `draft` projects only the dSpark
/// draft head through an E4M3 copy (outputs unchanged, acceptance may move),
/// `all` runs both heads from one E4M3 copy; `off` keeps BF16. E4M3 copies
/// use per-row x 128-K FP32 scales (`fp8_linear`, the better of amax and
/// power-of-two per block) and the W8A16 tensor-core GEMV. Unset/`auto` selects
/// `packed`, which keeps one
/// exact 12-bit copy of the BF16 head (`packed_head`): target logits read it
/// exactly, the dSpark drafter its coarse plane. `all` and `packed` release BF16
/// after packing; `draft` retains BF16 for target projections.
pub use cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::Fp8Head;
static HEAD_MODE: std::sync::OnceLock<Fp8Head> = std::sync::OnceLock::new();
#[cfg(test)]
thread_local!(static HEAD_MODE_FOR_TEST: std::cell::Cell<Option<Fp8Head>> = const { std::cell::Cell::new(None) });
#[cfg(test)]
#[must_use = "the head mode restores when the guard drops"]
pub struct HeadModeForTest(Option<Fp8Head>);
#[cfg(test)]
pub fn head_mode_for_test(mode: Fp8Head) -> HeadModeForTest {
    HeadModeForTest(HEAD_MODE_FOR_TEST.with(|slot| slot.replace(Some(mode))))
}
#[cfg(test)]
impl Drop for HeadModeForTest {
    fn drop(&mut self) {
        HEAD_MODE_FOR_TEST.with(|slot| slot.set(self.0));
    }
}
pub fn fp8_head() -> Fp8Head {
    #[cfg(test)]
    if let Some(mode) = HEAD_MODE_FOR_TEST.with(std::cell::Cell::get) {
        return mode;
    }
    *HEAD_MODE.get_or_init(|| publish_head(Fp8Head::configured()))
}

/// The mode `catalog`'s vocabulary runs in: an EXL3 head as stored, else the configured copy.
pub fn head_mode(catalog: &OfficialV41Catalog) -> Fp8Head {
    if !catalog.exl3_core().contains_key("head") { return fp8_head(); }
    cuteafd_bench::context::set_resolved("v41-fp8-head", Fp8Head::Exl3.setting());
    Fp8Head::Exl3
}

#[cfg(test)]
pub fn use_golden_fp8_head() -> Result<()> {
    // The pinned operand inventory and its load budgets describe the all-FP8 head.
    let mode = HEAD_MODE.get_or_init(|| publish_head(Fp8Head::All));
    ensure!(*mode == Fp8Head::All, "run the coordinator operand oracle in its own test process");
    Ok(())
}

fn publish_head(mode: Fp8Head) -> Fp8Head {
    cuteafd_bench::context::set_resolved("v41-fp8-head", mode.setting());
    tracing::info!(?mode, "V4.1 vocabulary heads");
    mode
}

/// The resident copy of the vocabulary a projection can read instead of BF16.
#[derive(Clone, Copy)]
pub enum HeadCopy<'h, 'a> {
    /// E4M3 with FP32 scales per row and 128-wide K block (`draft`, `all`).
    Fp8(&'h crate::shared::fp8_linear::Fp8Weight<'a>),
    /// The exact 12-bit head (`packed`).
    Packed(&'h crate::shared::packed_head::PackedHead<'a>),
    /// Native EXL3 dense-trellis head (`K6` `MUL1`, `F32` logits).
    Trellis(&'h crate::shared::dense_trellis::CoreWeights<'a>, &'a cuteafd_ffi::programs::Programs<'a>),
}

impl HeadCopy<'_, '_> {
    /// Vocabulary rows and width.
    fn shape(self) -> (usize, usize) {
        match self {
            HeadCopy::Fp8(weight) => (weight.n, weight.k),
            HeadCopy::Packed(head) => (head.n, head.k),
            HeadCopy::Trellis(weights, _) => (weights.shape[0], weights.shape[1]),
        }
    }
}

enum HeadScratchKind<'a> {
    Copy {
        allocation: DeviceAllocation<'a>,
        /// The dSpark drafter's site: a packed head is read through its coarse plane.
        coarse: bool,
    },
    Trellis(CoreMatrix<'a>),
}

/// GEMV scratch of a head copy at one projection site.
pub struct HeadScratch<'a> {
    kind: HeadScratchKind<'a>,
}

/// Packs a resident BF16 head, draining before releasing the source. Failed
/// drains quarantine both formats and the native module until process teardown.
fn pack_fp8_in<'a>(library: &'a NativeLibrary, weight: DeviceAllocation<'a>, rows: usize,
    arena: Option<&DeviceWeightArena<'a>>)
    -> Result<(Option<DeviceAllocation<'a>>, crate::shared::fp8_linear::Fp8Weight<'a>)> {
    ensure!(weight.buffer.bytes == rows * 10240, "FP8 head geometry differs from BF16");
    let stream = library.cuda_stream_create()?;
    let device = Device { library, id: library.cuda_get_device()? };
    let packed = crate::shared::fp8_linear::Fp8Weight::pack_with(library, weight.buffer.ptr, rows, 5120,
        crate::shared::fp8_linear::Fp8Scales::Best, stream, "head.fp8",
        |name, bytes| weight_allocation(device, arena, name, bytes, ArenaTag::weights("v41/target")));
    // SAFETY: source and packed destinations remain owned until the pack drains.
    if let Err(error) = unsafe { library.cuda_stream_synchronize(stream) } {
        library.quarantine_module_after_failed_drain();
        std::mem::forget(weight);
        if let Ok(packed) = packed { packed.quarantine(); }
        return Err(error.context("FP8 vocabulary pack drain failed; source and destinations quarantined"));
    }
    // SAFETY: the only queued work has completed.
    unsafe { library.cuda_stream_destroy(stream)?; }
    let packed = packed?;
    let source = if fp8_head() == Fp8Head::All { drop(weight); None } else { Some(weight) };
    Ok((source, packed))
}

/// Packs a resident BF16 head into the exact 12-bit copy, which verifies itself
/// bit for bit, then releases the BF16 source. A failed drain quarantines the
/// destination, the source and the native module until process teardown.
fn pack_packed_in<'a>(library: &'a NativeLibrary, weight: DeviceAllocation<'a>, rows: usize,
    arena: Option<&DeviceWeightArena<'a>>) -> Result<crate::shared::packed_head::PackedHead<'a>> {
    ensure!(weight.buffer.bytes == rows * 10240, "packed head geometry differs from BF16");
    let stream = library.cuda_stream_create()?;
    let device = Device { library, id: library.cuda_get_device()? };
    let packed = crate::shared::packed_head::PackedHead::pack_with(library, weight.buffer.ptr, rows, 5120, stream,
        |name, bytes| weight_allocation(device, arena, &format!("head.{name}"), bytes, ArenaTag::weights("v41/target")));
    if packed.is_err() && library.is_quarantined_after_failed_drain() {
        // The pack could not prove its reads of the source retired.
        std::mem::forget(weight);
        return packed;
    }
    // SAFETY: the pack drained the stream, which has no other users.
    unsafe { library.cuda_stream_destroy(stream)?; }
    drop(weight);
    packed
}

/// A vocabulary projection through the head copy when the caller holds scratch
/// for it (see [`fp8_head`]), else the BF16 head. A packed copy is read exactly,
/// or through its coarse plane at the drafter's site.
///
/// # Safety
/// As [`cuteafd_ffi::V41VocabularyProjection::launch`]; `scratch` was sized by
/// [`fp8_scratch`] for at least `rows` rows of this head.
#[allow(clippy::too_many_arguments)]
pub unsafe fn project_vocabulary(library: &NativeLibrary, projection: Option<&cuteafd_ffi::V41VocabularyProjection<'_>>,
    bf16: Option<CuteafdDeviceBuffer>, copy: Option<(HeadCopy<'_, '_>, &HeadScratch<'_>)>,
    input: CuteafdDeviceBuffer, logits: CuteafdDeviceBuffer, rows: usize, stream: *mut std::ffi::c_void) -> Result<()> {
    let Some((copy, scratch)) = copy else {
        return unsafe { projection.context("BF16 head projection not constructed")?.launch(input, bf16.context("BF16 vocabulary is not resident; head copy scratch required")?,
            logits, rows, stream) };
    };
    ensure!(input.bytes >= rows * 10240 && logits.bytes >= rows * copy.shape().0 * 4
        && input.device_id == logits.device_id, "vocabulary head copy projection buffers differ");
    match (copy, &scratch.kind) {
        (HeadCopy::Fp8(weight), HeadScratchKind::Copy { allocation, .. }) => unsafe {
            weight.apply(library, input.ptr, logits.ptr, true, rows, 0, weight.n, allocation, stream)
        },
        (HeadCopy::Packed(head), HeadScratchKind::Copy { allocation, coarse }) => unsafe {
            head.apply(library, input.ptr, logits.ptr, true, rows, *coarse, allocation.buffer, stream)
        },
        (HeadCopy::Trellis(weights, _), HeadScratchKind::Trellis(matrix)) => {
            matrix.begin(stream);
            unsafe { matrix.launch(rows, input, weights, logits, stream) }
        }
        _ => anyhow::bail!("vocabulary head copy and scratch backend differ"),
    }
}

/// [`project_vocabulary`] for target logits: the BF16 head takes the shared target-head route
/// ([`crate::shared::target_head`], tensor cores by default); head copies are unchanged.
///
/// # Safety
/// As [`project_vocabulary`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn project_target_vocabulary(library: &NativeLibrary,
    projection: Option<&cuteafd_ffi::V41VocabularyProjection<'_>>, bf16: Option<CuteafdDeviceBuffer>,
    copy: Option<(HeadCopy<'_, '_>, &HeadScratch<'_>)>, input: CuteafdDeviceBuffer,
    logits: CuteafdDeviceBuffer, rows: usize, stream: *mut std::ffi::c_void) -> Result<()> {
    if copy.is_none() && crate::shared::target_head::TargetHead::configured().tensor_cores() {
        let weight = bf16.context("BF16 vocabulary is not resident; head copy scratch required")?;
        return unsafe { projection.context("BF16 target projection not constructed")?.launch_tensor_invariant(input, weight, logits, rows, stream) };
    }
    unsafe { project_vocabulary(library, projection, bf16, copy, input, logits, rows, stream) }
}

/// Whether `site` (`Fp8Head::All` for target logits, `Fp8Head::Draft` for the
/// dSpark drafter) projects through the resident copy under `mode`, and if so
/// whether it reads a packed head's coarse plane (the drafter does).
fn copy_site(mode: Fp8Head, site: Fp8Head) -> Option<bool> {
    let enabled = match mode {
        // An EXL3 head projects itself, through no copy.
        Fp8Head::Off | Fp8Head::Exl3 => false,
        Fp8Head::Draft => site == Fp8Head::Draft,
        Fp8Head::All | Fp8Head::Packed => true,
    };
    enabled.then_some(site == Fp8Head::Draft)
}

/// GEMV scratch for `rows` rows of a head copy, when `site` uses one (see [`copy_site`]). An EXL3 head always decodes,
/// so a prompt's first token comes from the programs of all the others.
pub fn fp8_scratch<'a>(library: &'a NativeLibrary, copy: Option<HeadCopy<'_, 'a>>,
    rows: usize, site: Fp8Head) -> Result<Option<HeadScratch<'a>>> {
    if let Some(HeadCopy::Trellis(weights, programs)) = copy {
        let tag = if site == Fp8Head::Draft {
            Tag::drafter_workspace("v41/draft-head-projection")
        } else {
            Tag::workspace("v41/target-head-projection")
        };
        let shared = CoreScratch::new_for(library, &[CoreSpec::of("head", weights)?], owner_rows(rows, Step::Decode), tag)?;
        return Ok(Some(HeadScratch { kind: HeadScratchKind::Trellis(CoreMatrix::new(programs, "head", weights, &shared)?) }));
    }
    let (Some(copy), Some(coarse)) = (copy, copy_site(fp8_head(), site)) else { return Ok(None) };
    let (n, k) = copy.shape();
    let allocation = match copy {
        HeadCopy::Fp8(_) => crate::shared::fp8_linear::scratch(library, rows, &[(k, n)])?,
        HeadCopy::Packed(_) => crate::shared::packed_head::scratch(library, rows, &[(k, n)],
            if coarse { Tag::drafter_workspace("v41/draft-head-projection") }
            else { Tag::workspace("v41/target-head-projection") })?,
        HeadCopy::Trellis(..) => unreachable!("EXL3 trellis head handled above"),
    };
    Ok(Some(HeadScratch { kind: HeadScratchKind::Copy { allocation, coarse } }))
}

#[cfg(test)]
mod head_site_tests {
    use super::*;

    #[test]
    fn planner_and_serve_publish_the_same_resolved_head() {
        for request in ["", "auto", "off", "draft", "all", "packed"] {
            let planned = Fp8Head::parse(request);
            let (served, settings) = cuteafd_bench::context::capture_resolved(|| publish_head(planned));
            assert_eq!(served, planned);
            assert_eq!(settings.0, [("v41-fp8-head".into(), planned.setting().into())]);
            settings.assert_resolved();
            for ranks in [1, 2] {
                let source = 1_323_827_200 / ranks;
                assert_eq!(served.resident(source), planned.resident(source));
                if request.is_empty() || request == "auto" {
                    assert_eq!(served, Fp8Head::Packed);
                    assert_eq!(copy_site(served, Fp8Head::All), Some(false));
                    assert_eq!(copy_site(served, Fp8Head::Draft), Some(true));
                }
            }
        }
    }

    /// `packed` sends both sites through the exact 12-bit copy (BF16 is gone):
    /// target logits exactly, the drafter through the coarse plane. `draft`
    /// keeps target logits on BF16; `off` never uses a copy.
    #[test]
    fn packed_reads_exact_target_and_coarse_draft_sites() {
        let (target, draft) = (Fp8Head::All, Fp8Head::Draft);
        assert_eq!([copy_site(Fp8Head::Packed, target), copy_site(Fp8Head::Packed, draft)], [Some(false), Some(true)]);
        assert_eq!([copy_site(Fp8Head::All, target), copy_site(Fp8Head::All, draft)], [Some(false), Some(true)]);
        assert_eq!([copy_site(Fp8Head::Draft, target), copy_site(Fp8Head::Draft, draft)], [None, Some(true)]);
        assert_eq!([copy_site(Fp8Head::Off, target), copy_site(Fp8Head::Off, draft)], [None, None]);
        // Every mode whose BF16 head is released serves both sites from its copy.
        for mode in [Fp8Head::All, Fp8Head::Packed] {
            assert!(mode.target() && mode.draft());
            assert!(copy_site(mode, target).is_some() && copy_site(mode, draft).is_some());
        }
    }
}
impl<'library> VocabularyHead<'library> {
    pub fn inventory(&self, inventory: &mut crate::shared::memory::receipts::Inventory<'_>) -> Result<()> {
        self.shard.inventory(inventory)
    }
    /// Peak load admission, including BF16 staging and FP8 destinations.
    pub fn plan(catalog: &OfficialV41Catalog) -> Result<usize> {
        VocabularyShard::load_bytes(catalog, 0..129280)
    }
    pub fn resident_bytes(catalog: &OfficialV41Catalog) -> Result<usize> {
        if super::v41_trellis_core::has_module(catalog, "head") {
            return VocabularyShard::device_bytes(catalog, 0..129280);
        }
        let source = VocabularyShard::device_bytes(catalog, 0..129280)?;
        Ok(usize::try_from(fp8_head().resident(source as u64).0)?)
    }
    #[cfg(test)]
    pub fn load(
        library: &'library NativeLibrary,
        catalog: &OfficialV41Catalog,
        budget: usize,
        staging_bytes: usize,
    ) -> Result<Self> {
        Self::load_in(library, catalog, budget, staging_bytes, None)
    }
    pub fn load_in(library: &'library NativeLibrary, catalog: &OfficialV41Catalog,
        budget: usize, staging_bytes: usize, arena: Option<&DeviceWeightArena<'library>>) -> Result<Self> {
        Self::load_in_with_programs(library, catalog, budget, staging_bytes, arena, None)
    }
    pub fn load_in_with_programs(library: &'library NativeLibrary, catalog: &OfficialV41Catalog,
        budget: usize, staging_bytes: usize, arena: Option<&DeviceWeightArena<'library>>,
        programs: Option<&'library cuteafd_ffi::programs::Programs<'library>>) -> Result<Self> {
        Ok(Self {
            shard: VocabularyShard::load_in_with_programs(library, catalog, 0..129280, budget, staging_bytes, arena, programs)?,
        })
    }
    pub fn finish_push(&self) -> Result<()> { self.shard.finish_push() }
    pub fn weight(&self) -> Option<CuteafdDeviceBuffer> { self.shard.weight() }
    pub fn device_id(&self) -> i32 { self.shard.device_id() }
    pub fn copy(&self) -> Option<HeadCopy<'_, 'library>> { self.shard.copy() }
}

#[cfg(test)]
impl<'a> NativeRtxTensors<'a> {
    pub fn hc_fixture(library: &'a NativeLibrary) -> Result<Self> {
        let specs = [("projection", 24 * 20480 * 4), ("scale", 12), ("base", 96), ("norm", 10240)];
        let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("v41-hc-fixture",
            specs.iter().map(|&(name, bytes)| (name.to_owned(), bytes)))?;
        let arena = DeviceWeightArena::new(Device { library, id: library.cuda_get_device()? }, layout,
            ArenaTag::weights("v41/hc-fixture"))?;
        let tensors = specs.into_iter().map(|(name, bytes)|
            Ok((name.to_owned(), DeviceAllocation::from_allocation(arena.view(name, bytes)?))))
            .collect::<Result<_>>()?;
        Ok(Self { tensors, resident_bytes: arena.layout().bytes(), mapped_embedding: None })
    }
    pub fn compressor_fixture(library: &'a NativeLibrary, layer: usize, ratio: usize) -> Result<Self> {
        let mut specs = vec![
            (format!("layers.{layer}.attn.compressor.wkv.weight"), 512 * 10240),
            (format!("layers.{layer}.attn.compressor.norm.weight"), 512 * 2),
        ];
        if ratio == 2 {
            specs.push((format!("layers.{layer}.attn.compressor.wgate.weight"), 512 * 10240));
        }
        specs.push((format!("layers.{layer}.attn.indexer.wk.weight"), 128 * 512 * 2));
        specs.push((format!("layers.{layer}.attn.indexer.k_norm.weight"), 128 * 2));
        let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("v41-compressor-fixture",
            specs.iter().map(|(name, bytes)| (name.clone(), *bytes)))?;
        let arena = DeviceWeightArena::new(Device { library, id: library.cuda_get_device()? }, layout,
            ArenaTag::weights("v41/compressor-fixture"))?;
        let tensors = specs.into_iter().map(|(name, bytes)| {
            let view = arena.view(&name, bytes)?;
            Ok((name, DeviceAllocation::from_allocation(view)))
        }).collect::<Result<_>>()?;
        Ok(Self { tensors, resident_bytes: arena.layout().bytes(), mapped_embedding: None })
    }
    /// Every resident tensor (golden digests).
    pub fn visit(&self, prefix: &str, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        for (name, allocation) in &self.tensors { f(format!("{prefix}{name}"), allocation.buffer); }
        if self.mapped_embedding.is_some() {
            f(format!("{prefix}embed.weight"), self.get("embed.weight").expect("committed host embedding"));
        }
    }
    pub fn test_fixture(library: &'a NativeLibrary, specs: &[(&str, usize)]) -> Result<Self> {
        let layout = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
            "v41-test-fixture",
            specs.iter().map(|&(name, bytes)| (name.to_owned(), bytes)),
        )?;
        let arena = DeviceWeightArena::new(
            Device { library, id: library.cuda_get_device()? },
            layout,
            ArenaTag::weights("v41/test-fixture"),
        )?;
        let tensors = specs
            .iter()
            .map(|&(name, bytes)| Ok((name.to_owned(), DeviceAllocation::from_allocation(arena.view(name, bytes)?))))
            .collect::<Result<_>>()?;
        Ok(Self { tensors, resident_bytes: arena.layout().bytes(), mapped_embedding: None })
    }
}

#[cfg(test)]
mod f16_aux_conversion_tests {
    use super::*;

    #[test]
    fn f16_target_dtype_maps_aux_weights_and_biases_and_fails_closed() {
        for weight in [
            "layers.0.ffn.gate.weight",
            "layers.2.attn.compressor.wgate.weight",
            "layers.2.attn.compressor.wkv.weight",
            "layers.2.attn.indexer.wk.weight",
            "layers.2.attn.indexer.weights_proj.weight",
            "mtp.0.ffn.gate.weight",
            "mtp.2.confidence_head.proj.weight",
            "mtp.2.markov_head.head.weight",
        ] {
            assert_eq!(f16_target_dtype(weight).unwrap(), F16Target::Bf16, "{weight}");
        }
        for bias in [
            "layers.0.ffn.gate.bias",
            "layers.0.ffn.gate.bias_vl",
            "mtp.0.ffn.gate.bias",
            "mtp.2.ffn.gate.bias_vl",
        ] {
            assert_eq!(f16_target_dtype(bias).unwrap(), F16Target::F32, "{bias}");
        }
        for unknown in ["layers.0.attn.attn_sink", "layers.0.hc.base", "head.trellis"] {
            assert!(f16_target_dtype(unknown).is_err(), "{unknown}");
        }
    }

    #[test]
    fn f16_to_bf16_and_f32_accept_subnormals_round_rne_and_reject_nonfinite() -> Result<()> {
        // Exact F16 -> F32 decoding across normals, -0.0, and subnormals.
        assert_eq!(f16_bits_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(f16_bits_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(f16_bits_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x8001), -2f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x03ff), 1023.0 * 2f32.powi(-24));
        assert_eq!(f16_bits_to_f32(0x0400), 2f32.powi(-14));
        assert_eq!(f16_bits_to_f32(0x3c00), 1.0);
        assert_eq!(f16_bits_to_f32(0xbe00), -1.5);
        assert_eq!(f16_bits_to_f32(0x7bff), 65504.0);
        assert_eq!(f16_bits_to_f32(0xfbff), -65504.0);

        // RNE tie-to-even + subnormal preservation in F16 -> BF16.
        // 0x3c04 = 1.0 + 4/1024 = 1.0 + 1/256 (exact midpoint between 0x3f80 [even] and 0x3f81 [odd]) -> 0x3f80
        // 0x3c0c = 1.0 + 12/1024 = 1.0 + 3/256 (exact midpoint between 0x3f81 [odd] and 0x3f82 [even]) -> 0x3f82
        let samples: [u16; 7] = [0x0000, 0x8000, 0x0001, 0x03ff, 0x3c04, 0x3c0c, 0x7bff];
        let raw: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut bf16_out = vec![0u8; raw.len()];
        convert_f16_to_bf16_checked("layers.0.ffn.gate.weight", &raw, &mut bf16_out, 0)?;
        let bf16_vals: Vec<u16> = bf16_out
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(bf16_vals[0], 0x0000);
        assert_eq!(bf16_vals[1], 0x8000);
        // F16 smallest subnormal 2^-24 = 0x3380_0000 in F32 -> exact 0x3380 in BF16 (NOT flushed!).
        assert_eq!(bf16_vals[2], 0x3380);
        assert_eq!(bf16_vals[3], f32_to_bf16_rne(1023.0 * 2f32.powi(-24)));
        assert_eq!(bf16_vals[4], 0x3f80);
        assert_eq!(bf16_vals[5], 0x3f82);
        assert_eq!(bf16_vals[6], f32_to_bf16_rne(65504.0));

        // Exact F16 -> F32 promotion on gate bias.
        let mut f32_out = vec![0u8; raw.len() * 2];
        convert_f16_to_f32_checked("layers.0.ffn.gate.bias", &raw, &mut f32_out, 0)?;
        let f32_vals: Vec<f32> = f32_out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(f32_vals[1].to_bits(), 0x8000_0000);
        assert_eq!(f32_vals[2], 2f32.powi(-24));
        assert_eq!(f32_vals[6], 65504.0);

        // Non-finite F16 values (+Inf, -Inf, qNaN, sNaN) must fail closed with tensor name and index.
        for bad in [0x7c00u16, 0xfc00, 0x7e00, 0x7c01] {
            let pair: Vec<u8> = [0x3c00u16, bad].iter().flat_map(|v| v.to_le_bytes()).collect();
            let mut b_out = vec![0u8; 4];
            let err = convert_f16_to_bf16_checked("mtp.0.ffn.gate.weight", &pair, &mut b_out, 10)
                .unwrap_err()
                .to_string();
            assert!(err.contains("mtp.0.ffn.gate.weight") && err.contains("11"), "{err}");

            let mut f_out = vec![0u8; 8];
            let err = convert_f16_to_f32_checked("mtp.0.ffn.gate.bias", &pair, &mut f_out, 10)
                .unwrap_err()
                .to_string();
            assert!(err.contains("mtp.0.ffn.gate.bias") && err.contains("11"), "{err}");
        }
        Ok(())
    }
}

#[cfg(test)]
mod host_embedding_tests {
    use super::*;

    #[test]
    fn mapped_embedding_alias_is_unavailable_until_committed() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        let mut owner = HostAllocation::new(&library, 30, Tag::embedding("v41/embedding"))?;
        let landing = crate::shared::memory::HostLanding::new(&mut owner);
        let alias = library.cuda_host_buffer_device_alias(owner.buffer)?;
        let table = NativeRtxTensors { tensors: BTreeMap::new(), resident_bytes: 0,
            mapped_embedding: Some((owner, alias, landing.clone())) };
        assert_eq!(table.embedding_layout()?, (30, alias.device_id));
        assert!(table.get("embed.weight").unwrap_err().to_string().contains("not committed"));
        landing.ready.store(true, std::sync::atomic::Ordering::Release);
        assert_eq!(table.get("embed.weight")?.ptr, alias.ptr);
        assert_eq!(table.resident_bytes(), 0);
        Ok(())
    }

    #[test]
    fn fitq2_int8row_host_embedding_decodes_cleanly_while_push_recording_is_active() -> Result<()> {
        use cuteafd_core::DType;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_io::{
            formats::fitq2::{Kind, Manifest, Record},
            SafetensorsTensorMetadata,
        };

        let dir = tempfile::tempdir()?;
        let rows = 4usize;
        let cols = 16usize;
        let shard = "model-00001-of-00001.safetensors";
        // Scale 1.0 in F16 (0x3c00) per row, bias-128 int8row values (+2 -> 130, -4 -> 124).
        let mut raw = Vec::new();
        let u8_offset = 0u64;
        for r in 0..rows {
            for c in 0..cols {
                let q: i16 = if (r + c) % 2 == 0 { 2 } else { -4 };
                raw.push((q + 128) as u8);
            }
        }
        let scale_offset = raw.len() as u64;
        for _ in 0..rows {
            raw.extend_from_slice(&0x3c00u16.to_le_bytes());
        }
        std::fs::write(dir.path().join(shard), &raw)?;

        let manifest = Manifest {
            shards: vec![shard.into()],
            a8: cuteafd_loader_io::formats::fitq2::A8Block::Default,
            weights_sha256: String::new(),
            addendum: None,
            names_layers: String::new(),
            names_experts: String::new(),
            ragged: None,
            records: BTreeMap::from([(
                "embed.weight".into(),
                Record {
                    kind: Kind::Int8Row,
                    shape: vec![rows, cols],
                    shard: shard.into(),
                    layer: 0,
                    role: "embedding".into(),
                    parts: BTreeMap::from([
                        (
                            "u8".into(),
                            SafetensorsTensorMetadata {
                                name: "embed.weight.u8".into(),
                                dtype: DType::U8,
                                shape: vec![rows, cols],
                                byte_offset: u8_offset,
                                byte_length: (rows * cols) as u64,
                            },
                        ),
                        (
                            "scale".into(),
                            SafetensorsTensorMetadata {
                                name: "embed.weight.scale".into(),
                                dtype: DType::F16,
                                shape: vec![rows],
                                byte_offset: scale_offset,
                                byte_length: (rows * 2) as u64,
                            },
                        ),
                    ]),
                },
            )]),
        };

        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        let (table, records) = crate::shared::experts::rtx::dense::recording(|| {
            assert!(crate::shared::experts::rtx::dense::is_recording());
            NativeRtxTensors::load_fitq2_int8row_host_embedding(
                &library,
                dir.path(),
                &manifest,
                "embed.weight",
                [rows, cols],
                rows * cols * 2,
                crate::shared::memory::EmbedPlacement::Host,
            )
        })?;
        assert!(
            records.operands.is_empty() && records.steps.is_empty() && records.finishes.is_empty(),
            "pinned host FITQ 2.0 int8row embedding must not emit device push records"
        );
        assert_eq!(table.resident_bytes(), 0);
        let alias = table.get("embed.weight")?;
        assert_eq!(alias.bytes, rows * cols * 2);
        // Verify decoded BF16 values directly from the pinned host backing.
        let (storage, _, landing) = table.mapped_embedding.as_ref().expect("host embedding");
        assert!(landing.ready.load(std::sync::atomic::Ordering::Acquire));
        let decoded: Vec<u16> = storage
            .bytes()
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        // BF16(2.0) = 0x4000, BF16(-4.0) = 0xc080.
        assert_eq!(decoded[0], 0x4000);
        assert_eq!(decoded[1], 0xc080);
        Ok(())
    }
}

#[cfg(test)]
impl VocabularyHead<'_> {
    pub fn visit(&self, prefix: &str, f: &mut dyn FnMut(String, cuteafd_ffi::CuteafdDeviceBuffer)) {
        self.shard.visit(prefix, f);
    }
}
