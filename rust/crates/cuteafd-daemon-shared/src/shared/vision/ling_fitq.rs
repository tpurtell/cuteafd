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

    fn from_manifest(root: &Path, m: &Manifest) -> Result<(Self, Catalog)> {
        let mut records = BTreeMap::new();
        let mut windows = BTreeMap::new();
        let mut catalog = Catalog::new();
        let mut mount_bytes = 0;
        let mut push_bytes = 0;
        for (name, record) in m.records.iter().filter(|(name, _)| is_vision_tensor(name)) {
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
                rows <= 4608 && cols <= 4608,
                "{name}: invalid Ling tower matrix"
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
                .min(DECODE_ROWS)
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

#[test]
#[ignore = "dev-tier: requires stock FITQ 2.0 reader2 cases from Ling-3.3 dc830a57"]
fn ling33_vision_push_and_mount_match_reader2() -> Result<()> {
    use cuteafd_loader_io::formats::fitq2::{Forms, INDEX, MANIFEST};
    use std::os::unix::fs::FileExt;
    let root = PathBuf::from(std::env::var("CUTEAFD_LING33_VISION_CASES")?);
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
    let mut m = Manifest::read(
        &root,
        forms,
        &std::fs::read(root.join(MANIFEST))?,
        &std::fs::read(root.join(INDEX))?,
        None,
    )?;
    use super::{ReadTransform, TowerSpec, push::Contribution};
    let snapshot = PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?)
        .join("hub/models--inclusionAI--Ling-3.3-flash/snapshots/dc830a57e4d00d675978946b7a48f33115a6af6c");
    let (processor, mut spec) =
        super::ling_media::StillProcessor::load(&snapshot, "dc830a57", 120, 4096)?;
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
    let (source, catalog) = Sources::from_manifest(&root, &m)?;
    assert_eq!(catalog.len(), 8);
    let path = root.join("decoded_fp32.safetensors");
    let header = cuteafd_loader_io::read_safetensors_metadata(&path)?;
    let file = std::fs::File::open(path)?;
    spec.reads
        .retain(|r| catalog.contains_key(&r.metadata.name));
    let mut expected = BTreeMap::new();
    let mut mount_peak = 0;
    for read in &mut spec.reads {
        let name = read.metadata.name.clone();
        let (path, meta) = &catalog[&name];
        assert_eq!(read.transform, ReadTransform::Direct);
        read.metadata = meta.clone();
        read.path = path.clone();
        let bytes: Vec<u8> = if name == exact {
            let mut bytes = vec![0; meta.byte_length as usize];
            std::fs::File::open(path)?.read_exact_at(&mut bytes, meta.byte_offset)?;
            bytes
        } else {
            mount_peak = mount_peak.max(Bf16Rows::host_bytes(
                &m.records[&name].kind,
                meta.shape.as_slice().try_into()?,
            )?);
            let fp = header
                .iter()
                .find(|v| v.name == name)
                .context("missing reference matrix")?;
            assert_eq!(fp.shape, meta.shape);
            let mut fp32 = vec![0; fp.byte_length as usize];
            file.read_exact_at(&mut fp32, fp.byte_offset)?;
            fp32.chunks_exact(4)
                .flat_map(|v| {
                    cuteafd_core::reply_ref::to_bf16(f32::from_le_bytes(v.try_into().unwrap()))
                        .to_le_bytes()
                })
                .collect()
        };
        expected.insert(read.destination, bytes);
    }
    assert_eq!(expected.len(), 8);
    spec.ling_fitq = Some(Arc::new(source));
    assert_eq!(spec.decoded_host_bytes(false), mount_peak);
    let mut mounted = BTreeMap::new();
    spec.stream_weights(TowerSpec::UPLOAD_CHUNK_BYTES, |offset, bytes| {
        if offset != spec.native.inv_freq {
            mounted.insert(offset as usize, bytes.to_vec());
        }
        Ok(())
    })?;
    ensure!(
        mounted == expected,
        "mounted mixed records differ from reader2/official BF16"
    );
    let address = 4096;
    let records = Contribution::prepare(0, Some((&spec, address)), None, None, None)?.records();
    let mut pushed = BTreeMap::new();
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
        pushed.insert(op.buffer.ptr as usize - address, read_rect(&op.lands[0].0)?);
    }
    for step in &records.steps {
        let [
            Job::FitqVision {
                decoder,
                rows,
                dst,
                sign_bytes,
            },
        ] = &step.jobs[..]
        else {
            anyhow::bail!("unexpected vision push job")
        };
        let parts = step
            .rects
            .iter()
            .map(read_rect)
            .collect::<Result<Vec<_>>>()?;
        assert_eq!(parts[1].len(), *sign_bytes);
        let mut out = vec![0; dst.bytes];
        decoder.decode(
            &step.rects[2].name,
            rows.clone(),
            &parts[0],
            [&parts[1], &[]],
            &parts[2],
            &mut out,
        )?;
        push_peak = push_peak.max(decoder.scratch_bytes()? + out.len());
        pushed.insert(dst.ptr as usize - address, out);
    }
    assert_eq!(spec.decoded_host_bytes(true), push_peak);
    ensure!(
        pushed == mounted,
        "pushed mixed records differ from mounted bytes"
    );
    Ok(())
}
