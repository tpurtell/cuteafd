//! Stock FITQ v2.0.1 vision records. The model's header policy explicitly
//! names the matrices eligible for BF16 loading. A reconstruction guard may
//! leave any of those matrices exact, including the position embedding.
use super::{DType, SafetensorsTensorMetadata, TensorRead};
use crate::shared::experts::rtx::dense::{Job, Records, Rect, STEP_BYTES, Step};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_io::formats::fitq2::{
    Bf16Rows, DECODE_ROWS, FITQ2_FQ6_MARKER, FITQ2_FQ6_TILE_BYTES, Kind, Manifest, Record,
    RotatedRows, fq6_vision_region_bytes, fq6_vision_suh_offset, fq6_vision_tiles_bytes,
    stage_fq6_tiles_into, unpack_signs_f16_range_into, validate_fq6_vision_geometry,
};
use cuteafd_loader_placement::media::ling::is_vision_tensor;
use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

type Catalog = BTreeMap<String, (PathBuf, SafetensorsTensorMetadata)>;

#[derive(Clone, Debug)]
struct NativeFq6Entry {
    cols: usize,
    tiles_bytes: usize,
    suh_offset: usize,
    region_bytes: usize,
    scales_rect: Rect,
    signs_rect: Rect,
    tile_chunks: Vec<(Rect, usize)>,
}

/// One row of an `int8row` matrix that the tower keeps as BF16.
#[derive(Clone, Debug)]
struct Int8Row {
    row: usize,
    cols: usize,
    /// The row's F16 scale, then its 8-bit values.
    rects: [Rect; 2],
}

#[derive(Clone, Debug)]
pub(super) struct Sources {
    root: PathBuf,
    manifest: Manifest,
    windows: BTreeMap<String, Vec<Window>>,
    native_fq6: BTreeMap<String, NativeFq6Entry>,
    int8_rows: BTreeMap<String, Int8Row>,
    pub(super) mount_bytes: usize,
    pub(super) push_bytes: usize,
}

#[derive(Clone, Debug)]
struct Window {
    decoder: Arc<RotatedRows>,
    rows: Range<usize>,
    rects: [Rect; 3],
    resident: Range<usize>,
}

fn part(snapshot: &Path, record: &Record, field: &str, bytes: usize) -> Result<Rect> {
    let meta = record
        .parts
        .get(field)
        .context("missing Ling vision part")?;
    ensure!(
        meta.byte_length == bytes as u64,
        "{}: invalid part length",
        meta.name
    );
    Ok(Rect {
        name: meta.name.clone(),
        path: snapshot.join(&record.shard),
        base: meta.byte_offset,
        row_bytes: bytes,
        rows: 0..1,
        cols: 0..bytes,
    })
}

impl Sources {
    pub(super) fn open(root: &Path) -> Result<(Self, Catalog)> {
        let view = CheckpointView::select(root, CoreView::Original)?;
        let m = view.fitq2().context("Ling FITQ vision manifest missing")?;
        Self::from_manifest(root, m)
    }

    pub(super) fn open_from_manifest(
        root: &Path,
        m: &Manifest,
        max_extent: usize,
        owns: impl Fn(&str) -> bool,
        allow_decoded: impl Fn(&str) -> bool,
        expected_native_rot_in: impl Fn(&str) -> Option<usize>,
    ) -> Result<(Self, Catalog)> {
        Self::with_row_limit_for(
            root,
            m,
            DECODE_ROWS,
            max_extent,
            owns,
            allow_decoded,
            expected_native_rot_in,
        )
    }

    pub(super) fn is_empty(&self) -> bool {
        self.windows.is_empty() && self.native_fq6.is_empty() && self.int8_rows.is_empty()
    }

    pub(super) fn native_fq6_names(&self) -> BTreeSet<String> {
        self.native_fq6.keys().cloned().collect()
    }

    /// Row `row` of the `int8row` matrix `name` as one BF16 tensor, called `name[row]`. Its metadata
    /// states the resident BF16 extent, like every other decoded tensor here.
    pub(super) fn add_int8_row(
        &mut self,
        m: &Manifest,
        name: &str,
        row: usize,
    ) -> Result<(PathBuf, SafetensorsTensorMetadata)> {
        let record = m.records.get(name).with_context(|| format!("missing {name}"))?;
        let &[rows, cols] = record.shape.as_slice() else { anyhow::bail!("{name}: expected a matrix") };
        ensure!(record.kind == Kind::Int8Row && row < rows, "{name}: no int8row row {row}");
        let row_of = |field: &str, bytes: usize| -> Result<Rect> {
            let whole = part(&self.root, record, field, rows * bytes)?;
            Ok(Rect { base: whole.base + (row * bytes) as u64, row_bytes: bytes, cols: 0..bytes, ..whole })
        };
        let (scale, values) = (row_of("scale", 2)?, row_of("u8", cols)?);
        let path = values.path.clone();
        let metadata = SafetensorsTensorMetadata {
            name: format!("{name}[{row}]"),
            dtype: DType::Bf16,
            shape: vec![cols],
            byte_offset: values.base,
            byte_length: (cols * 2) as u64,
        };
        self.mount_bytes = self.mount_bytes.max(Bf16Rows::host_bytes(&Kind::Int8Row, [1, cols])?);
        self.push_bytes = self.push_bytes.max(cols * 2);
        self.int8_rows.insert(metadata.name.clone(), Int8Row { row, cols, rects: [scale, values] });
        Ok((path, metadata))
    }

    /// The BF16 bytes of the row that [`Self::add_int8_row`] calls `name`.
    pub(super) fn int8_row(&self, name: &str) -> Result<Option<Vec<u8>>> {
        let Some(Int8Row { row, cols, rects: [scale, values] }) = self.int8_rows.get(name) else {
            return Ok(None);
        };
        let (mut scales, mut packed, mut out) = ([0u8; 2], vec![0u8; *cols], vec![0u8; cols * 2]);
        scale.read(&mut scales)?;
        values.read(&mut packed)?;
        Bf16Rows::decode_int8_block(name, *row..row + 1, *cols, &scales, &packed, &mut out)?;
        Ok(Some(out))
    }

    pub(super) fn is_native_fq6(&self, name: &str) -> bool {
        self.native_fq6.contains_key(name)
    }

    pub(super) fn from_manifest(root: &Path, m: &Manifest) -> Result<(Self, Catalog)> {
        Self::with_row_limit(root, m, DECODE_ROWS)
    }

    fn with_row_limit(root: &Path, m: &Manifest, max_rows: usize) -> Result<(Self, Catalog)> {
        Self::with_row_limit_for(
            root,
            m,
            max_rows,
            4608,
            is_vision_tensor,
            is_vision_tensor,
            cuteafd_loader_placement::media::ling::expected_native_fq6_rot_in,
        )
    }

    fn with_row_limit_for(
        root: &Path,
        m: &Manifest,
        max_rows: usize,
        max_extent: usize,
        owns: impl Fn(&str) -> bool,
        allow_decoded: impl Fn(&str) -> bool,
        expected_native_rot_in: impl Fn(&str) -> Option<usize>,
    ) -> Result<(Self, Catalog)> {
        let mut records = BTreeMap::new();
        let mut windows = BTreeMap::new();
        let mut native_fq6 = BTreeMap::new();
        let mut catalog = Catalog::new();
        let mut mount_bytes = 0;
        let mut push_bytes = 0;
        for (name, record) in m.records.iter().filter(|(name, rec)| owns(name) && rec.kind != Kind::Signs) {
            let path = root.join(&record.shard);
            if record.kind == Kind::Exact {
                let mut meta = record
                    .parts
                    .get("data")
                    .context("missing exact vision data")?
                    .clone();
                meta.name.clone_from(name);
                catalog.insert(name.clone(), (path, meta));
                continue;
            }
            if let Kind::NativeVisionFq6 { marker, rot_in, sign_in } = &record.kind {
                let expected_rot = expected_native_rot_in(name).with_context(|| {
                    format!("{name}: not an eligible native fq6 vision GEMM")
                })?;
                ensure!(
                    allow_decoded(name) && *marker == FITQ2_FQ6_MARKER,
                    "{name}: invalid native fq6 vision policy"
                );
                ensure!(
                    *rot_in == expected_rot,
                    "{name}: native fq6 vision rotation mismatch (expected rot_in={expected_rot}, got rot_in={rot_in})"
                );
                let [rows, cols]: [usize; 2] = record.shape.as_slice().try_into()?;
                validate_fq6_vision_geometry(cols, rows, *rot_in)?;
                ensure!(
                    rows <= max_extent && cols <= max_extent,
                    "{name}: invalid vision tower matrix ({rows}x{cols} > {max_extent})"
                );
                let signs = m
                    .records
                    .get(sign_in)
                    .with_context(|| format!("{name}: missing vision signs {sign_in}"))?;
                ensure!(
                    signs.kind == Kind::Signs && signs.shape == [cols],
                    "{name}: invalid input signs"
                );
                let tiles_bytes = fq6_vision_tiles_bytes(cols, rows)?;
                let suh_offset = fq6_vision_suh_offset(cols, rows)?;
                let region_bytes = fq6_vision_region_bytes(cols, rows)?;
                let signs_rect = part(root, signs, "bits", 4 * cols.div_ceil(32))?;
                let scales_rect = part(root, record, "s_row", 4 * rows)?;
                ensure!(
                    scales_rect.bytes() <= STEP_BYTES,
                    "{name}: vision s_row ({} B) exceeds STEP_BYTES ({STEP_BYTES} B)",
                    scales_rect.bytes()
                );
                let tiles_base = part(root, record, "streams", tiles_bytes)?;
                let chunk_cap = (STEP_BYTES / FITQ2_FQ6_TILE_BYTES) * FITQ2_FQ6_TILE_BYTES;
                ensure!(chunk_cap > 0, "{name}: STEP_BYTES smaller than one fq6 tile");
                let mut tile_chunks = Vec::new();
                for start in (0..tiles_bytes).step_by(chunk_cap) {
                    let len = (tiles_bytes - start).min(chunk_cap);
                    tile_chunks.push((
                        Rect {
                            name: tiles_base.name.clone(),
                            path: tiles_base.path.clone(),
                            base: tiles_base.base + start as u64,
                            row_bytes: len,
                            rows: 0..1,
                            cols: 0..len,
                        },
                        start,
                    ));
                    push_bytes = push_bytes.max(len);
                }
                push_bytes = push_bytes.max(cols * 2);
                native_fq6.insert(
                    name.clone(),
                    NativeFq6Entry {
                        cols,
                        tiles_bytes,
                        suh_offset,
                        region_bytes,
                        scales_rect,
                        signs_rect,
                        tile_chunks,
                    },
                );
                catalog.insert(
                    name.clone(),
                    (
                        path,
                        SafetensorsTensorMetadata {
                            name: name.clone(),
                            dtype: DType::U8,
                            shape: record.shape.clone(),
                            byte_offset: tiles_base.base,
                            byte_length: region_bytes as u64,
                        },
                    ),
                );
                records.insert(name.clone(), record.clone());
                records.insert(sign_in.clone(), signs.clone());
                continue;
            }
            ensure!(
                allow_decoded(name) && matches!(record.kind, Kind::Decoded { .. }),
                "{name}: missing vision decode policy"
            );
            let encoding = record
                .kind
                .encoding()
                .with_context(|| format!("{name}: missing vision decode policy"))?;
            let [rows, cols]: [usize; 2] = record.shape.as_slice().try_into()?;
            ensure!(
                encoding.rot_out == 1
                    && cuteafd_loader_io::formats::fitq2::tile_needs_fq6_interleave(
                        encoding.marker
                    ),
                "{name}: expected input-only fq6 vision"
            );
            ensure!(
                rows <= max_extent && cols <= max_extent,
                "{name}: invalid vision tower matrix ({rows}x{cols} > {max_extent})"
            );
            let decoder = Arc::new(RotatedRows::new(encoding, [rows, cols])?);
            let tile = decoder
                .tile_bytes()
                .context("expected packed vision tiles")?;
            let signs = m
                .records
                .get(encoding.sign_in)
                .context("missing vision signs")?;
            ensure!(
                signs.kind == Kind::Signs && signs.shape == [cols],
                "{name}: invalid input signs"
            );
            let sign = part(root, signs, "bits", 4 * cols.div_ceil(32))?;
            let scales = part(root, record, "s_row", 4 * rows)?;
            let mut data = part(root, record, decoder.field(), decoder.encoded_bytes(rows)?)?;
            data.row_bytes = rows / 16 * tile;
            data.rows = 0..cols / 16;
            let mut blocks = Vec::new();
            let step = (STEP_BYTES.saturating_sub(sign.bytes()) / (cols * tile / 256 + 4))
                .min(max_rows.min(DECODE_ROWS))
                / 16
                * 16;
            ensure!(step > 0, "{name}: no complete input-major band fits push");
            for start in (0..rows).step_by(step) {
                let end = (start + step).min(rows);
                let mut scale = scales.clone();
                scale.cols = 4 * start..4 * end;
                let mut packed = data.clone();
                packed.cols = start / 16 * tile..end / 16 * tile;
                let resident = start * cols * 2..end * cols * 2;
                push_bytes = push_bytes.max(
                    decoder
                        .scratch_bytes()?
                        .checked_add(resident.len())
                        .context("vision push workspace")?,
                );
                blocks.push(Window {
                    decoder: decoder.clone(),
                    rows: start..end,
                    rects: [scale, sign.clone(), packed],
                    resident,
                });
            }
            windows.insert(name.clone(), blocks);
            mount_bytes = mount_bytes.max(Bf16Rows::host_bytes(&record.kind, [rows, cols])?);
            // Only the logical BF16 layout reaches the native arena planner.
            // Both transports resolve physical reads from the record below.
            catalog.insert(
                name.clone(),
                (
                    path,
                    SafetensorsTensorMetadata {
                        name: name.clone(),
                        dtype: DType::Bf16,
                        shape: record.shape.clone(),
                        byte_offset: data.base,
                        byte_length: (rows * cols * 2) as u64,
                    },
                ),
            );
            records.insert(name.clone(), record.clone());
            records.insert(encoding.sign_in.to_owned(), signs.clone());
        }
        let manifest = Manifest {
            records,
            shards: m.shards.clone(),
            a8: m.a8,
            weights_sha256: m.weights_sha256.clone(),
            addendum: None,
            names_layers: m.names_layers.clone(),
            names_experts: m.names_experts.clone(),
            ragged: m.ragged.clone(),
        };
        Ok((
            Self {
                root: root.to_owned(),
                manifest,
                windows,
                native_fq6,
                int8_rows: BTreeMap::new(),
                mount_bytes,
                push_bytes,
            },
            catalog,
        ))
    }
    pub(super) fn rows(&self, name: &str) -> Result<Option<Bf16Rows>> {
        self.windows
            .contains_key(name)
            .then(|| Bf16Rows::open(&self.root, &self.manifest, name))
            .transpose()
    }
    /// Stream a native `#1405` packed `fq6` vision weight (`[staged tiles || f32 s_row || pad256 || f16 suh]`)
    /// directly into `destination` without expanding a BF16 copy.
    pub(super) fn stream_native_fq6(
        &self,
        name: &str,
        destination: usize,
        max_chunk_bytes: usize,
        mut upload: impl FnMut(u64, &[u8]) -> Result<()>,
    ) -> Result<bool> {
        let Some(entry) = self.native_fq6.get(name) else {
            return Ok(false);
        };
        let tile_cap = (max_chunk_bytes / FITQ2_FQ6_TILE_BYTES).max(1) * FITQ2_FQ6_TILE_BYTES;
        let mut raw = Vec::new();
        let mut staged = Vec::new();
        for (rect, rel_off) in &entry.tile_chunks {
            let total = rect.bytes();
            let mut at = 0usize;
            while at < total {
                let take = (total - at).min(tile_cap);
                let sub = Rect {
                    base: rect.base + at as u64,
                    row_bytes: take,
                    rows: 0..1,
                    cols: 0..take,
                    ..rect.clone()
                };
                raw.resize(take, 0);
                staged.resize(take, 0);
                sub.read(&mut raw)?;
                stage_fq6_tiles_into(&raw, &mut staged)?;
                upload((destination + rel_off + at) as u64, &staged)?;
                at += take;
            }
        }
        raw.resize(entry.scales_rect.bytes(), 0);
        entry.scales_rect.read(&mut raw)?;
        for (row, chunk) in raw.chunks_exact(4).enumerate() {
            let v = f32::from_le_bytes(chunk.try_into().unwrap());
            ensure!(v.is_finite(), "{name}: non-finite vision s_row[{row}] = {v}");
        }
        upload((destination + entry.tiles_bytes) as u64, &raw)?;
        let payload_end = entry.tiles_bytes + raw.len();
        if entry.suh_offset > payload_end {
            const ZEROS: [u8; 256] = [0u8; 256];
            upload(
                (destination + payload_end) as u64,
                &ZEROS[..entry.suh_offset - payload_end],
            )?;
        }
        raw.resize(entry.signs_rect.bytes(), 0);
        entry.signs_rect.read(&mut raw)?;
        staged.resize(entry.cols * 2, 0);
        unpack_signs_f16_range_into(&raw, entry.cols, 0..entry.cols, &mut staged)?;
        upload((destination + entry.suh_offset) as u64, &staged)?;
        let suh_end = entry.suh_offset + staged.len();
        if entry.region_bytes > suh_end {
            const ZEROS: [u8; 256] = [0u8; 256];
            upload(
                (destination + suh_end) as u64,
                &ZEROS[..entry.region_bytes - suh_end],
            )?;
        }
        Ok(true)
    }
    pub(super) fn steps(&self) -> impl Iterator<Item = &[Rect]> {
        let decoded = self.windows.values().flatten().map(|w| w.rects.as_slice());
        let native_tiles = self
            .native_fq6
            .values()
            .flat_map(|e| e.tile_chunks.iter().map(|(r, _)| std::slice::from_ref(r)));
        let native_scales = self
            .native_fq6
            .values()
            .map(|e| std::slice::from_ref(&e.scales_rect));
        let native_signs = self
            .native_fq6
            .values()
            .map(|e| std::slice::from_ref(&e.signs_rect));
        decoded
            .chain(native_tiles)
            .chain(native_scales)
            .chain(native_signs)
            .chain(self.int8_rows.values().map(|row| row.rects.as_slice()))
    }
    pub(super) fn rects(&self) -> impl Iterator<Item = Rect> + '_ {
        let decoded = self
            .windows
            .values()
            .flatten()
            .flat_map(|w| w.rects.iter().cloned());
        let native_tiles = self
            .native_fq6
            .values()
            .flat_map(|e| e.tile_chunks.iter().map(|(r, _)| r.clone()));
        let native_scales = self.native_fq6.values().map(|e| e.scales_rect.clone());
        let native_signs = self.native_fq6.values().map(|e| e.signs_rect.clone());
        decoded
            .chain(native_tiles)
            .chain(native_scales)
            .chain(native_signs)
            .chain(self.int8_rows.values().flat_map(|row| row.rects.iter().cloned()))
    }
    pub(super) fn append(
        &self,
        read: &TensorRead,
        device: i32,
        address: usize,
        arena: usize,
        records: &mut Records,
    ) -> Result<bool> {
        if let Some(entry) = self.native_fq6.get(&read.metadata.name) {
            ensure!(
                address != 0
                    && address.checked_add(arena).is_some()
                    && read
                        .destination
                        .checked_add(entry.region_bytes)
                        .is_some_and(|end| end <= arena),
                "native fq6 vision region outside arena"
            );
            let buf = |offset: usize, len: usize| CuteafdDeviceBuffer {
                ptr: (address as *mut u8).wrapping_add(read.destination + offset).cast(),
                bytes: len,
                device_id: device,
                flags: 0,
            };
            for (rect, rel_off) in &entry.tile_chunks {
                records.steps.push(Step {
                    device,
                    rects: vec![rect.clone()],
                    jobs: vec![Job::Fitq2VisionFq6Tiles {
                        dst: buf(*rel_off, rect.bytes()),
                    }],
                });
            }
            let scale_len = entry.scales_rect.bytes();
            let mut scale_jobs = vec![Job::Fitq2FiniteF32Scales {
                dst: buf(entry.tiles_bytes, scale_len),
            }];
            let payload_end = entry.tiles_bytes + scale_len;
            if entry.suh_offset > payload_end {
                scale_jobs.push(Job::Zero {
                    dst: buf(payload_end, entry.suh_offset - payload_end),
                });
            }
            records.steps.push(Step {
                device,
                rects: vec![entry.scales_rect.clone()],
                jobs: scale_jobs,
            });
            let suh_len = entry.cols * 2;
            let mut sign_jobs = vec![Job::Fitq2SignsF16 {
                range: 0..entry.cols,
                total: entry.cols,
                dst: buf(entry.suh_offset, suh_len),
            }];
            let suh_end = entry.suh_offset + suh_len;
            if entry.region_bytes > suh_end {
                sign_jobs.push(Job::Zero {
                    dst: buf(suh_end, entry.region_bytes - suh_end),
                });
            }
            records.steps.push(Step {
                device,
                rects: vec![entry.signs_rect.clone()],
                jobs: sign_jobs,
            });
            return Ok(true);
        }
        if let Some(Int8Row { row, cols, rects }) = self.int8_rows.get(&read.metadata.name) {
            ensure!(
                address != 0
                    && address.checked_add(arena).is_some()
                    && read.destination.checked_add(cols * 2).is_some_and(|end| end <= arena),
                "int8row vision row outside arena"
            );
            let dst = CuteafdDeviceBuffer {
                ptr: (address as *mut u8).wrapping_add(read.destination).cast(),
                bytes: cols * 2,
                device_id: device,
                flags: 0,
            };
            records.steps.push(Step {
                device,
                rects: rects.to_vec(),
                jobs: vec![Job::Fitq2Int8Rows { rows: *row..row + 1, cols: *cols, dst }],
            });
            return Ok(true);
        }
        let Some(blocks) = self.windows.get(&read.metadata.name) else {
            return Ok(false);
        };
        for w in blocks {
            ensure!(
                address != 0
                    && address.checked_add(arena).is_some()
                    && read
                        .destination
                        .checked_add(w.resident.end)
                        .is_some_and(|end| end <= arena),
                "vision window outside arena"
            );
            let dst = CuteafdDeviceBuffer {
                ptr: (address as *mut u8)
                    .wrapping_add(read.destination + w.resident.start)
                    .cast(),
                bytes: w.resident.len(),
                device_id: device,
                flags: 0,
            };
            let job = Job::FitqVision {
                decoder: w.decoder.clone(),
                rows: w.rows.clone(),
                sign_bytes: w.rects[1].bytes(),
                dst,
            };
            records.steps.push(Step {
                device,
                rects: w.rects.to_vec(),
                jobs: vec![job],
            });
        }
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ReadTransform, TowerSpec, VisionSpec, push::Contribution};
    use super::*;
    use crate::shared::experts::rtx::dense::RankLayout;
    use cuteafd_loader_io::formats::fitq2::{Forms, INDEX, MANIFEST};
    use std::os::unix::fs::FileExt;

    fn fixture() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../cuteafd-loader-io/tests/fixtures/fitq2_decoded")
    }
    fn manifest(root: &Path) -> Result<Manifest> {
        let forms = Forms {
            decoded: &[
                "model.layers.*.attention.kv_a_proj_with_mqa.weight",
                "linear_proj.*.weight",
                "model.visual.pos_embed.weight",
                "model.visual.blocks.*.attn.proj.weight",
                "model.visual.blocks.*.attn.qkv.weight",
                "model.visual.blocks.*.mlp.linear_fc1.weight",
                "model.visual.blocks.*.mlp.linear_fc2.weight",
            ],
            ..Default::default()
        };
        Manifest::read(
            &root,
            forms,
            &std::fs::read(root.join(MANIFEST))?,
            &std::fs::read(root.join(INDEX))?,
            None,
        )
    }

    fn reader2(root: &Path, name: &str) -> Result<Vec<u8>> {
        let path = root.join("decoded_fp32.safetensors");
        let header = cuteafd_loader_io::read_safetensors_metadata(&path)?;
        let fp = header
            .iter()
            .find(|v| v.name == name)
            .context("missing reference matrix")?;
        let mut fp32 = vec![0; fp.byte_length as usize];
        std::fs::File::open(path)?.read_exact_at(&mut fp32, fp.byte_offset)?;
        Ok(fp32
            .chunks_exact(4)
            .flat_map(|v| {
                cuteafd_core::reply_ref::to_bf16(f32::from_le_bytes(v.try_into().unwrap()))
                    .to_le_bytes()
            })
            .collect())
    }

    const QKV: &str = "model.visual.blocks.0.attn.qkv.weight";

    #[test]
    fn ling33_vision_rejects_wrong_records() -> Result<()> {
        let root = fixture();
        let m = manifest(&root)?;
        let sign = m.records[QKV].kind.encoding().unwrap().sign_in.to_owned();
        for change in 0..6 {
            let mut bad = m.clone();
            let record = bad.records.get_mut(QKV).unwrap();
            match change {
                0 => {
                    record.kind = Kind::Decoded {
                        marker: 1046,
                        rot_in: 128,
                        rot_out: 64,
                        sign_in: sign.clone(),
                    }
                }
                1 => {
                    record.kind = Kind::Decoded {
                        marker: 8,
                        rot_in: 128,
                        rot_out: 1,
                        sign_in: sign.clone(),
                    }
                }
                2 => record.shape[0] = 4624,
                3 => {
                    bad.records.remove(&sign);
                }
                4 => bad.records.get_mut(&sign).unwrap().shape[0] += 16,
                _ => {
                    record.kind = Kind::Linear {
                        marker: 1046,
                        sign_in: sign.clone(),
                    }
                }
            }
            assert!(
                Sources::from_manifest(&root, &bad).is_err(),
                "change {change}"
            );
        }
        Ok(())
    }

    #[test]
    fn ling33_vision_mixed_windows_match_reader2() -> Result<()> {
        let root = fixture();
        let mut m = manifest(&root)?;
        // Exercise the reconstruction guard by retaining one more copy of the
        // real qkv slice as a direct BF16 record, from the committed reader2 output.
        let exact = "model.visual.blocks.1.attn.qkv.weight";
        let data = reader2(&root, QKV)?;
        let direct = tempfile::NamedTempFile::new()?;
        std::fs::write(direct.path(), &data)?;
        let shape = m.records[QKV].shape.clone();
        let meta = SafetensorsTensorMetadata {
            name: exact.into(),
            dtype: DType::Bf16,
            shape: shape.clone(),
            byte_offset: 0,
            byte_length: data.len() as u64,
        };
        m.records.insert(
            exact.into(),
            Record {
                kind: Kind::Exact,
                shape,
                layer: -1,
                role: "vision".into(),
                shard: direct.path().to_string_lossy().into_owned(),
                parts: BTreeMap::from([("data".into(), meta)]),
            },
        );
        parity(&root, &m, exact, 4, 16)
    }

    #[test]
    #[ignore = "dev-tier: requires stock FITQ 2.0 reader2 cases from Ling-3.3 dc830a57"]
    fn ling33_vision_push_and_mount_match_reader2() -> Result<()> {
        let root = PathBuf::from(std::env::var("CUTEAFD_LING33_VISION_CASES")?);
        let mut m = manifest(&root)?;
        let snapshot = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?)
        .join("hub/models--inclusionAI--Ling-3.3-flash/snapshots/dc830a57e4d00d675978946b7a48f33115a6af6c");
        let (processor, spec) =
            super::super::ling_media::StillProcessor::load(&snapshot, "dc830a57", 120, 4096)?;
        assert_eq!(processor.hidden(), 4096);
        let [pad, start, end] = processor.video_markers();
        let timestamps: Vec<_> = (0..512).map(|n| f64::from(n) / 2.).collect();
        let (tokens, positions) =
            processor.expand_video(&[start, pad, end], &timestamps, [512, 16, 30], 65536)?;
        // 256 independently wrapped temporal grids of 8x15 merged cells.
        assert_eq!(tokens.iter().filter(|&&id| id == pad).count(), 256 * 120);
        let next = (tokens.len() - 256 * 119) as i64;
        assert_eq!(positions.rows(tokens.len(), 1)?, [next; 3]);
        assert!(
            processor
                .expand_video(&[start, pad, end], &timestamps, [512, 130, 128], usize::MAX)
                .is_err()
        );
        assert_eq!(spec.native.weight_bytes, 903_927_880);
        // Mix in a whole exact BF16 matrix with the seven genuine stock fq6 slices.
        // Keep its original physical offset and the tower's real arena offsets.
        let exact = "model.visual.blocks.1.attn.proj.weight";
        let direct = spec
            .reads
            .iter()
            .find(|r| r.metadata.name == exact)
            .context("exact matrix")?;
        m.records.insert(
            exact.into(),
            Record {
                kind: Kind::Exact,
                shape: direct.metadata.shape.clone(),
                layer: -1,
                role: "vision".into(),
                shard: direct.path.to_string_lossy().into_owned(),
                parts: BTreeMap::from([("data".into(), direct.metadata.clone())]),
            },
        );

        parity(&root, &m, exact, 8, DECODE_ROWS)
    }

    fn parity(root: &Path, m: &Manifest, exact: &str, count: usize, rows: usize) -> Result<()> {
        let (source, catalog) = Sources::with_row_limit(root, m, rows)?;
        assert_eq!(catalog.len(), count);
        if rows == 16 {
            assert_eq!(source.windows[QKV].len(), 3);
        }
        let mut reads = Vec::new();
        let mut expected = Vec::new();
        let mut mount_peak = 0;
        for (name, (path, metadata)) in catalog {
            let bytes = if name == exact {
                let mut bytes = vec![0; metadata.byte_length as usize];
                std::fs::File::open(&path)?.read_exact_at(&mut bytes, metadata.byte_offset)?;
                bytes
            } else {
                mount_peak = mount_peak.max(Bf16Rows::host_bytes(
                    &m.records[&name].kind,
                    metadata.shape.as_slice().try_into()?,
                )?);
                reader2(root, &name)?
            };
            assert_eq!(bytes.len(), metadata.byte_length as usize);
            reads.push(TensorRead {
                path,
                metadata,
                destination: expected.len(),
                transform: ReadTransform::Direct,
            });
            expected.extend(bytes);
        }
        // Compact just these slices; the official native arena would contain
        // gaps of hundreds of MB between the chosen blocks and projector.
        let mut spec = TowerSpec::from_parts(
            VisionSpec {
                weight_bytes: expected.len() as u64,
                ..Default::default()
            },
            reads,
        )?;
        spec.ling_fitq = Some(Arc::new(source));
        assert_eq!(spec.decoded_host_bytes(false), mount_peak);
        let mut mounted = vec![0xaa; expected.len()];
        spec.stream_weights(256 * 1024, |offset, bytes| {
            let start = offset as usize;
            mounted[start..start + bytes.len()].copy_from_slice(bytes);
            Ok(())
        })?;
        ensure!(
            mounted == expected,
            "mounted mixed records differ from reader2/official BF16"
        );
        let address = 4096;
        let records = Contribution::prepare(0, Some((&spec, address)), None, None, None)?.records();
        let mut pushed = vec![0x55; expected.len()];
        assert_eq!(records.operands.len(), 1);
        let mut push_peak = 0;
        let read_rect = |rect: &Rect| -> Result<Vec<u8>> {
            let f = std::fs::File::open(&rect.path)?;
            let mut bytes = vec![0; rect.bytes()];
            for (r, dst) in rect
                .rows
                .clone()
                .zip(bytes.chunks_exact_mut(rect.cols.len()))
            {
                f.read_exact_at(
                    dst,
                    rect.base + (r * rect.row_bytes + rect.cols.start) as u64,
                )?;
            }
            Ok(bytes)
        };

        for op in &records.operands {
            let start = op.buffer.ptr as usize - address;
            pushed[start..start + op.bytes].copy_from_slice(&read_rect(&op.lands[0].0)?);
        }
        for step in &records.steps {
            let [Job::FitqVision { decoder, dst, .. }] = &step.jobs[..] else {
                anyhow::bail!("unexpected job")
            };
            let parts = step
                .rects
                .iter()
                .map(read_rect)
                .collect::<Result<Vec<_>>>()?
                .concat();
            assert!(step.mount_load().is_err());
            assert!(step.decode_vision(&parts[..parts.len() - 1]).is_err());
            let out = step.decode_vision(&parts)?;
            push_peak = push_peak.max(decoder.scratch_bytes()? + out.len());
            let start = dst.ptr as usize - address;
            pushed[start..start + out.len()].copy_from_slice(&out);
        }
        let rank = RankLayout::new(records.operands, records.steps, 0)?;
        assert_eq!(rank.host_staging.table_bytes, push_peak);
        assert_eq!(spec.push_host_staging()?, rank.host_staging);
        assert_eq!(spec.decoded_host_bytes(true), push_peak);
        ensure!(
            pushed == mounted,
            "pushed mixed records differ from mounted bytes"
        );
        Ok(())
    }

    #[test]
    fn native_fq6_ling33_vision_descriptor_rot16_and_mount_push_parity() -> Result<()> {
        use crate::shared::vision::{ReadTransform, TowerSpec};
        use cuteafd_ffi::vision::VisionSpec;
        use cuteafd_loader_io::formats::fitq2::fixture::{linear_record, signs_record, write_package};
        use cuteafd_loader_io::formats::fitq2::{
            fq6_vision_region_bytes, fq6_vision_suh_offset, fq6_vision_tiles_bytes,
            stage_fq6_tiles_into, unpack_signs_f16_range_into, Forms, Manifest, INDEX, MANIFEST,
        };
        use cuteafd_loader_ling33::families::ling33::testing::{
            official_config, write_stock_package,
        };

        // 1. Full stock Ling-3.3 FITQ 2.0 package: 110 native fq6 GEMMs (including rot_in=16 linear_fc2),
        //    pos_embed stays BF16, 110-bit mask set in merger_extra[0..2], geometry_reserved == 3.
        let dir = tempfile::tempdir()?;
        write_stock_package(dir.path(), |_| "fq6", |_| "fq4", |_| {});
        let legacy_view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let native_view = CheckpointView::select_with_native_non128(dir.path(), CoreView::Original, true)?;
        let legacy_spec = TowerSpec::ling_still_view(&legacy_view, 4096)?;
        let native_spec = TowerSpec::ling_still_view(&native_view, 4096)?;

        assert_eq!(native_spec.native.geometry_reserved, 3); // LING33_POSITION | LING33_FITQ2_FQ6
        assert_eq!(native_spec.native.merger_extra[0], u64::MAX);
        assert_eq!(native_spec.native.merger_extra[1], (1u64 << 46) - 1);
        let pos_embed_read = native_spec
            .reads
            .iter()
            .find(|r| r.metadata.name == "model.visual.pos_embed.weight")
            .context("missing pos_embed")?;
        assert_eq!(pos_embed_read.metadata.byte_length as usize, 2304 * 1152 * 2);
        let saved_mib =
            (legacy_spec.native.weight_bytes - native_spec.native.weight_bytes) as f64 / (1024.0 * 1024.0);
        assert!(
            (saved_mib - 531.05).abs() < 0.25,
            "Ling-3.3 vision TowerSpec weight_bytes savings must be ~531.05 MiB, got {saved_mib:.2} MiB"
        );
        assert_ne!(
            legacy_spec.encoder_id("rev-1405", 120),
            native_spec.encoder_id("rev-1405", 120)
        );

        // 2. Real byte-for-byte mount vs SparkNest push parity on Ling-3.3 `rot_in=16` linear_fc2
        //    (`[1152, 4304]`, 96 B trailing gap), `rot_in=128` linear_fc1 (`[4304, 1152]`, 192 B
        //    s_row->suh gap), AND `rot_in=128` qkv (`[3456, 1152]`).
        let mini = tempfile::tempdir()?;
        const FC2: &str = "model.visual.blocks.0.mlp.linear_fc2.weight";
        const FC1: &str = "model.visual.blocks.0.mlp.linear_fc1.weight";
        const QKV_NAME: &str = "model.visual.blocks.0.attn.qkv.weight";
        let (fc2_r, fc2_c) = (1152usize, 4304usize);
        let (fc1_r, fc1_c) = (4304usize, 1152usize);
        let (qkv_r, qkv_c) = (3456usize, 1152usize);
        let (fc2_srec, fc2_sparts) = signs_record(fc2_c, 16, 31);
        let (qkv_srec, qkv_sparts) = signs_record(qkv_c, 128, 37);
        let (mut fc2_rec, fc2_parts) = linear_record("fq6", [fc2_r, fc2_c], [16, 1], "VIS.in.fc2", 41);
        let (mut fc1_rec, fc1_parts) = linear_record("fq6", [fc1_r, fc1_c], [128, 1], "VIS.in.qkv", 42);
        let (mut qkv_rec, qkv_parts) = linear_record("fq6", [qkv_r, qkv_c], [128, 1], "VIS.in.qkv", 43);
        fc2_rec["role"] = serde_json::json!("vision");
        fc1_rec["role"] = serde_json::json!("vision");
        qkv_rec["role"] = serde_json::json!("vision");
        let fc2_raw = (
            fc2_parts.iter().find(|p| p.0 == "streams").unwrap().3.clone(),
            fc2_parts.iter().find(|p| p.0 == "s_row").unwrap().3.clone(),
            fc2_sparts[0].3.clone(),
        );
        let fc1_raw = (
            fc1_parts.iter().find(|p| p.0 == "streams").unwrap().3.clone(),
            fc1_parts.iter().find(|p| p.0 == "s_row").unwrap().3.clone(),
            qkv_sparts[0].3.clone(),
        );
        let qkv_raw = (
            qkv_parts.iter().find(|p| p.0 == "streams").unwrap().3.clone(),
            qkv_parts.iter().find(|p| p.0 == "s_row").unwrap().3.clone(),
            qkv_sparts[0].3.clone(),
        );
        write_package(
            mini.path(),
            official_config(),
            vec![
                ("VIS.in.fc2", -1, (fc2_srec, fc2_sparts)),
                ("VIS.in.qkv", -1, (qkv_srec, qkv_sparts)),
                (FC2, -1, (fc2_rec, fc2_parts)),
                (FC1, -1, (fc1_rec, fc1_parts)),
                (QKV_NAME, -1, (qkv_rec, qkv_parts)),
            ],
            |_| {},
        );
        let manifest = Manifest::read(
            mini.path(),
            Forms { native_fq6_vision: true, ..Default::default() },
            &std::fs::read(mini.path().join(MANIFEST))?,
            &std::fs::read(mini.path().join(INDEX))?,
            None,
        )?;
        let (source, catalog) = Sources::from_manifest(mini.path(), &manifest)?;
        let mut expected = Vec::new();
        let mut reads = Vec::new();
        for (name, rows, cols, (streams, s_row, sign_bits)) in [
            (QKV_NAME, qkv_r, qkv_c, qkv_raw),
            (FC1, fc1_r, fc1_c, fc1_raw),
            (FC2, fc2_r, fc2_c, fc2_raw),
        ] {
            let (path, meta) = catalog.get(name).unwrap().clone();
            let reg = fq6_vision_region_bytes(cols, rows)?;
            let tlen = fq6_vision_tiles_bytes(cols, rows)?;
            let suh_off = fq6_vision_suh_offset(cols, rows)?;
            let mut buf = vec![0u8; reg];
            stage_fq6_tiles_into(&streams, &mut buf[..tlen])?;
            buf[tlen..tlen + rows * 4].copy_from_slice(&s_row);
            unpack_signs_f16_range_into(&sign_bits, cols, 0..cols, &mut buf[suh_off..suh_off + cols * 2])?;
            reads.push(TensorRead { path, metadata: meta, destination: expected.len(), transform: ReadTransform::Direct });
            expected.extend(buf);
        }
        let mut spec = TowerSpec::from_parts(
            VisionSpec { weight_bytes: expected.len() as u64, ..Default::default() },
            reads,
        )?;
        spec.ling_fitq = Some(Arc::new(source));

        // Initialize BOTH mount and push destinations with a nonzero sentinel (0xA5)
        // so byte-for-byte parity proves every payload byte and 256-byte alignment gap
        // (including linear_fc2's 128 B s_row->suh gap and 96 B trailing gap) is written.
        let mut mounted = vec![0xA5u8; expected.len()];
        spec.stream_weights(256 * 1024, |offset, bytes| {
            let start = offset as usize;
            mounted[start..start + bytes.len()].copy_from_slice(bytes);
            Ok(())
        })?;
        assert_eq!(mounted, expected, "mounted Ling-3.3 rot_in=16/128 native fq6 differs from reference");

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1usize << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.quiet_events(&library, true)?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };
        let alloc = crate::shared::memory::DeviceAllocation::new(
            &library,
            expected.len(),
            crate::shared::memory::TEST,
        )?;
        library.copy_h2d(alloc.buffer, &vec![0xA5u8; expected.len()])?;
        let records = Contribution::prepare(
            0,
            Some((&spec, alloc.buffer.ptr as usize)),
            None,
            None,
            None,
        )?
        .records();
        let layout = RankLayout::new(records.operands, records.steps, 0)?.with_media(&records.media)?;
        assert_eq!(spec.push_host_staging()?, layout.host_staging);
        crate::shared::experts::rtx::dense::testing::replay(device, layout, mini.path(), 1, 0)?;
        let mut pushed = vec![0x5Au8; expected.len()];
        library.copy_d2h_quiescent(&mut pushed, alloc.buffer)?;
        assert_eq!(pushed, expected, "pushed Ling-3.3 rot_in=16/128 native fq6 differs from reference");
        assert_eq!(pushed, mounted, "pushed Ling-3.3 rot_in=16/128 native fq6 differs from mounted bytes");
        // Confirm both alignment padding gap types were genuinely exercised and cleared from 0xA5 -> 0x00:
        // linear_fc1 has a 192 B s_row->suh gap, and linear_fc2 has a 96 B trailing suh->region gap.
        let fc1_tiles = fq6_vision_tiles_bytes(fc1_c, fc1_r)?;
        let fc1_suh = fq6_vision_suh_offset(fc1_c, fc1_r)?;
        assert_eq!(fc1_suh - (fc1_tiles + fc1_r * 4), 192);
        let fc2_suh = fq6_vision_suh_offset(fc2_c, fc2_r)?;
        let fc2_reg = fq6_vision_region_bytes(fc2_c, fc2_r)?;
        assert_eq!(fc2_reg - (fc2_suh + fc2_c * 2), 96);
        Ok(())
    }

    #[test]
    fn native_fq6_ling33_rejects_qkv_rot16_mismatch_and_retains_fc2_rot16() -> Result<()> {
        use cuteafd_loader_io::formats::fitq2::fixture::{linear_record, signs_record, write_package};
        use cuteafd_loader_io::formats::fitq2::{Forms, Manifest, INDEX, MANIFEST};
        use cuteafd_loader_ling33::families::ling33::testing::official_config;

        const QKV_NAME: &str = "model.visual.blocks.0.attn.qkv.weight";
        const FC2_NAME: &str = "model.visual.blocks.0.mlp.linear_fc2.weight";

        // 1. Positive control: stock linear_fc2 [1152, 4304] with consistent block-16 signs succeeds.
        let ok_dir = tempfile::tempdir()?;
        let (fc2_srec, fc2_sparts) = signs_record(4304, 16, 31);
        let (mut fc2_rec, fc2_parts) = linear_record("fq6", [1152, 4304], [16, 1], "VIS.in.fc2", 41);
        fc2_rec["role"] = serde_json::json!("vision");
        write_package(
            ok_dir.path(),
            official_config(),
            vec![
                ("VIS.in.fc2", -1, (fc2_srec, fc2_sparts)),
                (FC2_NAME, -1, (fc2_rec, fc2_parts)),
            ],
            |_| {},
        );
        let ok_manifest = Manifest::read(
            ok_dir.path(),
            Forms { native_fq6_vision: true, ..Default::default() },
            &std::fs::read(ok_dir.path().join(MANIFEST))?,
            &std::fs::read(ok_dir.path().join(INDEX))?,
            None,
        )?;
        let (ok_src, _) = Sources::from_manifest(ok_dir.path(), &ok_manifest)?;
        assert!(ok_src.is_native_fq6(FC2_NAME));

        // 2. Negative control: QKV [3456, 1152] with consistent block-16 signs (`rot_in=16`) is
        //    format-valid for Manifest::read, but MUST fail closed at runtime before staging
        //    and before arena sizing because vision_qwen.cuh dispatches r128 for QKV.
        let bad_dir = tempfile::tempdir()?;
        let (qkv_srec, qkv_sparts) = signs_record(1152, 16, 37);
        let (mut qkv_rec, qkv_parts) = linear_record("fq6", [3456, 1152], [16, 1], "VIS.in.qkv16", 43);
        qkv_rec["role"] = serde_json::json!("vision");
        write_package(
            bad_dir.path(),
            official_config(),
            vec![
                ("VIS.in.qkv16", -1, (qkv_srec, qkv_sparts)),
                (QKV_NAME, -1, (qkv_rec, qkv_parts)),
            ],
            |_| {},
        );
        let bad_manifest = Manifest::read(
            bad_dir.path(),
            Forms { native_fq6_vision: true, ..Default::default() },
            &std::fs::read(bad_dir.path().join(MANIFEST))?,
            &std::fs::read(bad_dir.path().join(INDEX))?,
            None,
        )?;
        let err = Sources::from_manifest(bad_dir.path(), &bad_manifest)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(QKV_NAME) && err.contains("rot_in=128") && err.contains("rot_in=16"),
            "expected QKV rot_in=128 vs 16 mismatch error, got: {err}"
        );
        let arena_err = cuteafd_loader_placement::media::ling::vision_arena_and_scratch_from_manifest(
            Some(&bad_manifest),
            4096,
            "ling33.vision.weights",
            "ling33.vision.scratch",
            "Ling-3.3 vision merged",
        )
        .unwrap_err()
        .to_string();
        assert!(
            arena_err.contains(QKV_NAME) && arena_err.contains("rot_in=128") && arena_err.contains("rot_in=16"),
            "expected arena sizing QKV rot_in mismatch error, got: {arena_err}"
        );
        Ok(())
    }

    #[test]
    fn native_fq6_ling33_rejects_nonfinite_s_row_on_mount_and_push() -> Result<()> {
        use crate::shared::vision::{ReadTransform, TowerSpec};
        use cuteafd_ffi::vision::VisionSpec;
        use cuteafd_loader_io::formats::fitq2::fixture::{linear_record, signs_record, write_package};
        use cuteafd_loader_io::formats::fitq2::{
            fq6_vision_region_bytes, Forms, Manifest, INDEX, MANIFEST,
        };
        use cuteafd_loader_ling33::families::ling33::testing::official_config;

        const QKV_NAME: &str = "model.visual.blocks.0.attn.qkv.weight";
        let (rows, cols) = (3456usize, 1152usize);
        let region = fq6_vision_region_bytes(cols, rows)?;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1usize << 30)?;
        fixture.immediate_copies(&library)?;
        fixture.quiet_events(&library, true)?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };

        for (label, bad_scale) in [
            ("NaN", f32::NAN),
            ("+Inf", f32::INFINITY),
            ("-Inf", f32::NEG_INFINITY),
        ] {
            let dir = tempfile::tempdir()?;
            let (srec, sparts) = signs_record(cols, 128, 37);
            let (mut qkv_rec, mut qkv_parts) =
                linear_record("fq6", [rows, cols], [128, 1], "VIS.in.qkv", 43);
            qkv_rec["role"] = serde_json::json!("vision");
            let s_row_part = qkv_parts.iter_mut().find(|p| p.0 == "s_row").unwrap();
            s_row_part.3[28..32].copy_from_slice(&bad_scale.to_le_bytes());
            write_package(
                dir.path(),
                official_config(),
                vec![
                    ("VIS.in.qkv", -1, (srec, sparts)),
                    (QKV_NAME, -1, (qkv_rec, qkv_parts)),
                ],
                |_| {},
            );
            let manifest = Manifest::read(
                dir.path(),
                Forms { native_fq6_vision: true, ..Default::default() },
                &std::fs::read(dir.path().join(MANIFEST))?,
                &std::fs::read(dir.path().join(INDEX))?,
                None,
            )?;
            let (source, catalog) = Sources::from_manifest(dir.path(), &manifest)?;
            let (path, meta) = catalog.get(QKV_NAME).unwrap().clone();
            let mut spec = TowerSpec::from_parts(
                VisionSpec { weight_bytes: region as u64, ..Default::default() },
                vec![TensorRead { path, metadata: meta, destination: 0, transform: ReadTransform::Direct }],
            )?;
            spec.ling_fitq = Some(Arc::new(source));

            // Mount path must reject non-finite s_row.
            let mount_err = spec
                .stream_weights(256 * 1024, |_, _| Ok(()))
                .unwrap_err()
                .to_string();
            assert!(
                mount_err.contains("non-finite"),
                "mount must reject {label} vision s_row, got: {mount_err}"
            );

            // Push path must reject non-finite s_row identically via Job::Fitq2FiniteF32Scales.
            let alloc = crate::shared::memory::DeviceAllocation::new(
                &library,
                region,
                crate::shared::memory::TEST,
            )?;
            let records = Contribution::prepare(
                0,
                Some((&spec, alloc.buffer.ptr as usize)),
                None,
                None,
                None,
            )?
            .records();
            let layout = RankLayout::new(records.operands, records.steps, 0)?
                .with_media(&records.media)?;
            let push_err = format!(
                "{:#}",
                crate::shared::experts::rtx::dense::testing::replay(
                    device,
                    layout,
                    dir.path(),
                    1,
                    0,
                )
                .unwrap_err()
            );
            assert!(
                push_err.contains("non-finite"),
                "push must reject {label} vision s_row, got: {push_err}"
            );
        }
        Ok(())
    }
}
