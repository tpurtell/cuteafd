//! Stock FITQ v2.0.1 vision records. The model's header policy explicitly
//! names the matrices eligible for BF16 loading. A reconstruction guard may
//! leave any of those matrices exact, including the position embedding.
use super::{DType, SafetensorsTensorMetadata, TensorRead};
use crate::shared::experts::rtx::dense::{Job, Rect, STEP_BYTES, Step};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_io::formats::fitq2::{
    Bf16Rows, DECODE_ROWS, Kind, Manifest, Record, RotatedRows,
};
use cuteafd_loader_ling3::families::ling3::vision::is_vision_tensor;
use cuteafd_loader_placement::plan::checkpoint::{CheckpointView, CoreView};
use std::{
    collections::BTreeMap,
    ops::Range,
    path::{Path, PathBuf},
    sync::Arc,
};

type Catalog = BTreeMap<String, (PathBuf, SafetensorsTensorMetadata)>;

#[derive(Clone, Debug)]
pub(super) struct Sources {
    root: PathBuf,
    manifest: Manifest,
    windows: BTreeMap<String, Vec<Window>>,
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
    ) -> Result<(Self, Catalog)> {
        Self::with_row_limit_for(root, m, DECODE_ROWS, max_extent, owns, allow_decoded)
    }

    pub(super) fn is_empty(&self) -> bool {
        self.windows.is_empty()
    }

    fn from_manifest(root: &Path, m: &Manifest) -> Result<(Self, Catalog)> {
        Self::with_row_limit(root, m, DECODE_ROWS)
    }

    fn with_row_limit(root: &Path, m: &Manifest, max_rows: usize) -> Result<(Self, Catalog)> {
        Self::with_row_limit_for(root, m, max_rows, 4608, is_vision_tensor, is_vision_tensor)
    }

    fn with_row_limit_for(
        root: &Path,
        m: &Manifest,
        max_rows: usize,
        max_extent: usize,
        owns: impl Fn(&str) -> bool,
        allow_decoded: impl Fn(&str) -> bool,
    ) -> Result<(Self, Catalog)> {
        let mut records = BTreeMap::new();
        let mut windows = BTreeMap::new();
        let mut catalog = Catalog::new();
        let mut mount_bytes = 0;
        let mut push_bytes = 0;
        for (name, record) in m.records.iter().filter(|(name, _)| owns(name)) {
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
        };
        Ok((
            Self {
                root: root.to_owned(),
                manifest,
                windows,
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
    pub(super) fn steps(&self) -> impl Iterator<Item = &[Rect]> {
        self.windows.values().flatten().map(|w| w.rects.as_slice())
    }
    pub(super) fn rects(&self) -> impl Iterator<Item = Rect> + '_ {
        self.windows
            .values()
            .flatten()
            .flat_map(|w| w.rects.iter().cloned())
    }
    pub(super) fn append(
        &self,
        read: &TensorRead,
        device: i32,
        address: usize,
        arena: usize,
        steps: &mut Vec<Step>,
    ) -> Result<bool> {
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
            steps.push(Step {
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
}
