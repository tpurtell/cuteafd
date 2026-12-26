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
    let m = Manifest::read(
        &root,
        forms,
        &std::fs::read(root.join(MANIFEST))?,
        &std::fs::read(root.join(INDEX))?,
        None,
    )?;
    let (source, catalog) = Sources::from_manifest(&root, &m)?;
    let path = root.join("decoded_fp32.safetensors");
    let header = cuteafd_loader_io::read_safetensors_metadata(&path)?;
    let file = std::fs::File::open(path)?;
    assert_eq!(catalog.len(), 7);
    for (name, (_, meta)) in catalog {
        let fp = header
            .iter()
            .find(|v| v.name == name)
            .context("missing reference matrix")?;
        assert_eq!(fp.shape, meta.shape);
        let mut fp32 = vec![0; fp.byte_length as usize];
        file.read_exact_at(&mut fp32, fp.byte_offset)?;
        let expected: Vec<u8> = fp32
            .chunks_exact(4)
            .flat_map(|v| {
                cuteafd_core::reply_ref::to_bf16(f32::from_le_bytes(v.try_into().unwrap()))
                    .to_le_bytes()
            })
            .collect();
        let rows = source.rows(&name)?.unwrap();
        let mut mounted = vec![0; meta.byte_length as usize];
        rows.read_into(0..rows.shape()[0], &mut mounted)?;
        ensure!(mounted == expected, "{name} mount mismatch");
        for w in &source.windows[&name] {
            let mut parts = Vec::new();
            for rect in &w.rects {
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
                parts.push(bytes);
            }
            let mut out = vec![0; w.resident.len()];
            w.decoder.decode(
                &name,
                w.rows.clone(),
                &parts[0],
                [&parts[1], &[]],
                &parts[2],
                &mut out,
            )?;
            ensure!(out == expected[w.resident.clone()], "{name} push mismatch");
        }
    }
    Ok(())
}
