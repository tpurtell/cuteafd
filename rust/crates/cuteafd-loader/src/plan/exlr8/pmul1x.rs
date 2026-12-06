//! Kimi's fixed-width PMUL1x-F16 routed catalog inside a standard MC weight map.
//! All source offsets refer to bytes in the original files, including their headers.
use crate::plan::checkpoint::{unique_map, CheckpointView, Exlr8Codec};
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_geometry::{Pmul1xSlice, Pmul1xWidth};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::Read,
    ops::Range,
    path::{Path, PathBuf},
};

pub const UNIT_BYTES: usize =
    HIDDEN * Pmul1xSlice::UNIT_COLUMNS / 256 * Pmul1xWidth::K1p5.tile_bytes();
pub const EXPERTS: usize = Pmul1xSlice::EXPERTS;
pub const UNITS: usize = Pmul1xSlice::UNITS;
pub const HIDDEN: usize = Pmul1xSlice::HIDDEN;
pub const INTERMEDIATE: usize = Pmul1xSlice::INTERMEDIATE;
const LAYERS: usize = 92;
const START: u64 = 65_536;
const PROJECTION_BYTES: u64 = (EXPERTS * UNITS * UNIT_BYTES) as u64;
const PREFIX: &str = "language_model.model.layers.";
const PROJECTIONS: [&str; 3] = ["gate", "up", "down"];
const CODEBOOK: &str = "pmul1x-f16 V2 L20 0x13755EC1 0xF8D9B559, fp16";
const SHARDING: &str = "unit u of expert e at TP=N goes to rank (24*e + u + L) mod N";
const ROTATION: &str = "had 128 both sides; gate/up input and down output: layer signs x 128-block scales; intermediate side: expert signs x channel scales; global scale per (projection, width) by gss";
const CHECKSUM: &str = "xxhash64 seed 0 per (expert, projection, unit) over the unit's B trellis bytes || its 128 channel F16 values (gate/up svh, down suh) || the projection's H/128 F16 block scales (gate/up su_block, down sv_block)";

fn namespace(layer: usize) -> String {
    format!("{PREFIX}{layer}.block_sparse_moe.experts.exlr8.")
}

fn filename(layer: usize, role: &str) -> String {
    format!("pmul1x-k1p5-layer-{layer:03}-{role}.safetensors")
}

#[derive(Deserialize)]
struct Tensor {
    dtype: String,
    shape: Vec<u64>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
struct Header {
    #[serde(rename = "__metadata__", deserialize_with = "unique_map")]
    metadata: BTreeMap<String, String>,
    #[serde(flatten, deserialize_with = "unique_map")]
    tensors: BTreeMap<String, Tensor>,
}

struct Shard {
    header: Header,
    data_start: u64,
    payload_len: u64,
    file: File,
    header_sha: [u8; 32],
}

impl Shard {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        let size = file.metadata()?.len();
        let mut prefix = [0; 8];
        file.read_exact(&mut prefix)?;
        let len = u64::from_le_bytes(prefix);
        ensure!(
            (2..=64 << 20).contains(&len) && len % 8 == 0,
            "invalid PMUL1x header size"
        );
        let data_start = len.checked_add(8).context("header size overflow")?;
        let payload_len = size
            .checked_sub(data_start)
            .context("truncated PMUL1x header")?;
        let mut bytes = vec![0; usize::try_from(len)?];
        file.read_exact(&mut bytes)?;
        let header = serde_json::from_slice(&bytes)
            .with_context(|| format!("decoding {}", path.display()))?;
        Ok(Self {
            header,
            data_start,
            payload_len,
            file,
            header_sha: Sha256::digest(&bytes).into(),
        })
    }

    fn validate_role(&self, layer: usize, role: &str) -> Result<()> {
        let metadata = &self.header.metadata;
        let number = layer.to_string();
        let ns = namespace(layer);
        let require = |key: &str, expected: &str| -> Result<()> {
            ensure!(
                metadata.get(key).map(String::as_str) == Some(expected),
                "layer {layer} PMUL1x {role} metadata {key} must equal {expected:?}"
            );
            Ok(())
        };
        for (key, value) in [
            ("format", "exlr8-v4"),
            ("scheme", "exlr8-trellis-v4"),
            ("model", "KimiK31ForConditionalGeneration"),
            ("contents", role),
            ("codebook", CODEBOOK),
            ("layer", number.as_str()),
            ("tensor_namespace", ns.as_str()),
            ("tensor_prefix", PREFIX),
            ("n_routed_experts", "896"),
            ("routed_experts", "896"),
            ("hidden_size", "3584"),
            ("shared_hidden_size", "7168"),
            ("moe_intermediate_size", "3072"),
            ("shared_intermediate_size", "6144"),
            ("num_hidden_layers", "93"),
            ("first_moe_layer", "1"),
            ("pad_halves", "false"),
            ("gate_up_order", "grouped"),
            ("down_order", "item128"),
            ("rotation", ROTATION),
        ] {
            require(key, value)?;
        }
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Names {
            gate: String,
            up: String,
            down: String,
        }
        let names: Names = serde_json::from_str(
            metadata
                .get("expert_names")
                .context("missing expert_names")?,
        )?;
        ensure!(
            names.gate == "block_sparse_moe.experts.{e}.w1"
                && names.up == "block_sparse_moe.experts.{e}.w3"
                && names.down == "block_sparse_moe.experts.{e}.w2",
            "invalid PMUL1x routed projection map"
        );
        ensure!(
            !metadata.contains_key("shared_widths"),
            "unexpected shared PMUL1x weights"
        );
        if role == "index" {
            require("widths", "1.5")?;
            require("experts", "0-895")?;
            require("trellis_files", &filename(layer, "trellis"))?;
            require("sharding", SHARDING)?;
            require("checksum", CHECKSUM)?;
        } else {
            require("k", "1.5")?;
            require("index_file", &filename(layer, "index"))?;
        }
        Ok(())
    }

    fn validate_trellis(&self, layer: usize) -> Result<()> {
        let ns = namespace(layer);
        self.validate_role(layer, "trellis")?;
        ensure!(
            self.header.tensors.len() == 3
                && self.data_start == START
                && self.payload_len == PROJECTION_BYTES * 3,
            "invalid PMUL1x trellis extent"
        );
        for (p, name) in PROJECTIONS.iter().enumerate() {
            let range = self.tensor(
                &format!("{ns}{}", trellis_name(name)),
                "U8",
                &[PROJECTION_BYTES],
                1,
            )?;
            ensure!(
                range.start == p as u64 * PROJECTION_BYTES,
                "invalid PMUL1x projection order"
            );
        }

        Ok(())
    }

    fn index_ranges(&self, layer: usize) -> Result<BTreeMap<&'static str, Range<usize>>> {
        let ns = namespace(layer);
        self.validate_role(layer, "index")?;
        ensure!(
            self.header.tensors.len() == INDEX_SPECS.len(),
            "invalid PMUL1x index tensor census"
        );
        let mut offsets = BTreeMap::new();
        for &(name, dtype, shape, bytes) in INDEX_SPECS {
            let range = self.tensor(&format!("{ns}{name}"), dtype, shape, bytes)?;
            offsets.insert(
                name,
                usize::try_from(range.start)?..usize::try_from(range.end)?,
            );
        }
        let mut ranges: Vec<_> = offsets.values().collect();
        ranges.sort_unstable_by_key(|r| r.start);
        let mut end = 0;
        for range in ranges {
            ensure!(
                range.start == end,
                "PMUL1x index contains overlapping or disjoint extents"
            );
            end = range.end;
        }
        ensure!(
            u64::try_from(end)? == self.payload_len,
            "unexpected PMUL1x index trailing data"
        );
        Ok(offsets)
    }

    /// Require exact tensor length and shape before allowing a file-relative range.
    fn tensor(&self, name: &str, dtype: &str, shape: &[u64], elem: u64) -> Result<Range<u64>> {
        let tensor = self
            .header
            .tensors
            .get(name)
            .with_context(|| format!("missing {name}"))?;
        let [start, end] = tensor.data_offsets;
        let bytes = shape
            .iter()
            .try_fold(elem, |n, &dim| n.checked_mul(dim))
            .context("tensor length overflow")?;
        ensure!(
            tensor.dtype == dtype
                && tensor.shape == shape
                && start.checked_add(bytes) == Some(end)
                && end <= self.payload_len,
            "invalid PMUL1x tensor {name}"
        );
        Ok(start..end)
    }
}

type IndexSpec = (&'static str, &'static str, &'static [u64], u64);
const INDEX_SPECS: &[IndexSpec] = &[
    ("signs.in", "I8", &[3584], 1),
    ("signs.out", "I8", &[3584], 1),
    ("k1p5.index", "I64", &[896, 3, 24, 2], 8),
    ("k1p5.checksum", "U64", &[896, 3, 24], 8),
    ("k1p5.gate.su_block", "F16", &[896, 28], 2),
    ("k1p5.up.su_block", "F16", &[896, 28], 2),
    ("k1p5.down.sv_block", "F16", &[896, 28], 2),
    ("k1p5.gate.svh", "F16", &[896, 3072], 2),
    ("k1p5.up.svh", "F16", &[896, 3072], 2),
    ("k1p5.down.suh", "F16", &[896, 3072], 2),
];

fn trellis_name(projection: &str) -> String {
    format!("trellis.{projection}.pmul1x-f16")
}

pub(crate) fn routed_mapping() -> BTreeMap<String, String> {
    let mut expected = BTreeMap::new();
    for layer in 1..=LAYERS {
        let ns = namespace(layer);
        let index = filename(layer, "index");
        let trellis = filename(layer, "trellis");
        for (name, ..) in INDEX_SPECS {
            expected.insert(format!("{ns}{name}"), index.clone());
        }
        for proj in PROJECTIONS {
            expected.insert(format!("{ns}{}", trellis_name(proj)), trellis.clone());
        }
    }
    expected
}

pub(crate) fn validate_mapping(weights: &BTreeMap<String, String>) -> Result<()> {
    let mut expected = routed_mapping();
    for (key, shard) in weights {
        if key.contains(".block_sparse_moe.experts.") || shard.starts_with("pmul1x-k1p5-layer-") {
            ensure!(
                expected.remove(key).as_ref() == Some(shard),
                "invalid PMUL1x routed mapping {key} -> {shard}"
            );
        }
    }
    ensure!(
        expected.is_empty(),
        "missing indexed PMUL1x routed tensor {:?}",
        expected.keys().next()
    );
    Ok(())
}

/// Identity binds every layer's native headers (including geometry/codec) and index payload
/// (including checksums). It is independent of filesystem location and selected MC core.
#[derive(Debug)]
pub struct Pmul1xCatalog {
    snapshot: PathBuf,
    layers: Vec<LayerMetadata>,
    identity: String,
}

#[derive(Debug)]
pub(super) struct LayerMetadata {
    pub seal: [u8; 32],
    pub index_heap: usize,
    pub unit_path_bytes: usize,
}

impl LayerMetadata {
    pub(super) fn measured(source: &Pmul1xLayer, seal: [u8; 32]) -> Result<Self> {
        let index_heap = source
            .data
            .capacity()
            .checked_add(source.trellis_path.capacity())
            .and_then(|n| n.checked_add(source.index_path.capacity()))
            .context("PMUL1x layer heap overflow")?;
        // Range takes ownership of a copy of &Path for all three operands.
        let trellis = source.trellis_path.as_path().to_path_buf().capacity();
        let index = source.index_path.as_path().to_path_buf().capacity();
        let unit_path_bytes = index
            .checked_mul(2)
            .and_then(|n| n.checked_add(trellis))
            .context("PMUL1x rank path extent overflow")?;
        Ok(Self {
            seal,
            index_heap,
            unit_path_bytes,
        })
    }
}

impl Pmul1xCatalog {
    pub fn open(view: &CheckpointView) -> Result<Self> {
        ensure!(
            view.hybrid_codec() == Some(Exlr8Codec::Pmul1xF16K1p5),
            "PMUL1x catalog requires selected K1.5 hybrid view"
        );
        let mut identity = Sha256::new();
        identity.update(b"cuteafd.exlr8-pmul1x-f16-k1p5.catalog.v1\0");
        let mut layers = Vec::with_capacity(LAYERS);
        for layer in 1..=LAYERS {
            let (source, seal) = Pmul1xLayer::open(view.snapshot(), layer)
                .with_context(|| format!("opening PMUL1x layer {layer}"))?;
            layers.push(LayerMetadata::measured(&source, seal)?);
            identity.update(seal);
        }
        Ok(Self {
            snapshot: view.snapshot().to_owned(),
            layers,
            identity: format!("{:x}", identity.finalize()),
        })
    }

    pub fn identity(&self) -> &str {
        &self.identity
    }

    pub(super) fn metadata(&self, layer: usize) -> Result<&LayerMetadata> {
        ensure!(
            (1..=LAYERS).contains(&layer),
            "PMUL1x layer {layer} out of range"
        );
        Ok(&self.layers[layer - 1])
    }

    pub fn layer(&self, layer: usize) -> Result<Pmul1xLayer> {
        let metadata = self.metadata(layer)?;
        let (source, seal) = Pmul1xLayer::open(&self.snapshot, layer)?;
        ensure!(
            seal == metadata.seal,
            "PMUL1x layer {layer} differs from selected catalog"
        );
        Ok(source)
    }
}

/// One layer of native metadata. No trellis payload is read at selection or planning.
pub struct Pmul1xLayer {
    layer: usize,
    pub(super) seal: [u8; 32],
    trellis_path: PathBuf,
    index_path: PathBuf,
    data_start: u64,
    data: Vec<u8>,
    signs: [Range<usize>; 2],
    channels: [Range<usize>; 3],
    blocks: [Range<usize>; 3],
    checksums: Range<usize>,
}

pub struct Pmul1xUnit<'a> {
    pub trellis_path: &'a Path,
    pub trellis_offset: u64,
    pub index_path: &'a Path,
    pub channel_offset: u64,
    pub channel: &'a [u8],
    pub block_offset: u64,
    pub block: &'a [u8],
    pub checksum: u64,
}

fn unit_offset(expert: usize, projection: usize, unit: usize) -> Result<u64> {
    ensure!(
        expert < EXPERTS && projection < 3 && unit < UNITS,
        "invalid PMUL1x unit coordinate"
    );
    // Validated geometry bounds the ordinal to 64,511. Multiply in u64 before adding the file header.
    let ordinal = ((projection * EXPERTS + expert) * UNITS + unit) as u64;
    ordinal
        .checked_mul(UNIT_BYTES as u64)
        .and_then(|bytes| bytes.checked_add(START))
        .context("PMUL1x unit offset overflow")
}

fn validate_index_tensor(name: &str, dtype: &str, bytes: &[u8]) -> Result<()> {
    match dtype {
        "I8" => ensure!(
            bytes.iter().all(|&b| matches!(b, 1 | 255)),
            "invalid PMUL1x sign in {name}"
        ),
        "F16" => ensure!(
            bytes.chunks_exact(2).all(|v| v[1] & 0x7c != 0x7c),
            "nonfinite PMUL1x scale in {name}"
        ),
        "I64" => validate_units(bytes)?,
        _ => (),
    }
    Ok(())
}

fn validate_units(data: &[u8]) -> Result<()> {
    ensure!(
        data.len() == EXPERTS * 3 * UNITS * 16,
        "PMUL1x index length differs"
    );
    for (i, entry) in data.chunks_exact(16).enumerate() {
        validate_unit_entry(i, entry)?;
    }
    Ok(())
}

fn validate_unit_entry(i: usize, entry: &[u8]) -> Result<()> {
    ensure!(entry.len() == 16, "PMUL1x index unit record size differs");
    let offset = u64::from_le_bytes(entry[..8].try_into()?);
    let len = u64::from_le_bytes(entry[8..].try_into()?);
    ensure!(
        offset == unit_offset(i / (3 * UNITS), i / UNITS % 3, i % UNITS)?
            && len == UNIT_BYTES as u64,
        "invalid PMUL1x absolute unit offset/length at index {i}"
    );
    Ok(())
}

impl Pmul1xLayer {
    fn open(snapshot: &Path, layer: usize) -> Result<(Self, [u8; 32])> {
        let index_path = snapshot.join(filename(layer, "index"));
        let trellis_path = snapshot.join(filename(layer, "trellis"));
        let trellis = Shard::open(&trellis_path)?;
        Self::from_trellis_header(layer, index_path, trellis_path, trellis)
    }

    fn from_trellis_header(
        layer: usize,
        index_path: PathBuf,
        trellis_path: PathBuf,
        trellis: Shard,
    ) -> Result<(Self, [u8; 32])> {
        trellis.validate_trellis(layer)?;

        let mut index = Shard::open(&index_path)?;
        let offsets = index.index_ranges(layer)?;
        let end = usize::try_from(index.payload_len)?;
        let mut data = vec![0; end];
        index.file.read_exact(&mut data)?;
        for &(name, dtype, ..) in INDEX_SPECS {
            validate_index_tensor(name, dtype, &data[offsets[name].clone()])?;
        }
        let mut hash = Sha256::new();
        hash.update(b"cuteafd.exlr8-pmul1x-f16-k1p5.layer.v1\0");
        hash.update(u64::try_from(layer)?.to_le_bytes());
        hash.update(trellis.header_sha);
        hash.update(index.header_sha);
        hash.update(&data);
        let signs = ["signs.in", "signs.out"].map(|key| offsets[key].clone());
        let channels =
            ["k1p5.gate.svh", "k1p5.up.svh", "k1p5.down.suh"].map(|key| offsets[key].clone());
        let blocks = [
            "k1p5.gate.su_block",
            "k1p5.up.su_block",
            "k1p5.down.sv_block",
        ]
        .map(|key| offsets[key].clone());
        let seal = hash.finalize().into();
        Ok((
            Self {
                layer,
                seal,
                trellis_path,
                index_path,
                data_start: index.data_start,
                data,
                signs,
                channels,
                blocks,
                checksums: offsets["k1p5.checksum"].clone(),
            },
            seal,
        ))
    }

    pub fn layer(&self) -> usize {
        self.layer
    }

    pub fn signs(&self) -> [Vec<u8>; 2] {
        self.signs.clone().map(|range| self.data[range].to_vec())
    }

    pub fn unit(&self, expert: usize, projection: usize, unit: usize) -> Result<Pmul1xUnit<'_>> {
        let trellis_offset = unit_offset(expert, projection, unit)?;
        let ch = self.channels[projection].start + (expert * INTERMEDIATE + unit * 128) * 2;
        let bl = self.blocks[projection].start + expert * (HIDDEN / 128) * 2;
        let cs = self.checksums.start + ((expert * 3 + projection) * UNITS + unit) * 8;
        let file_offset = |at: usize| {
            self.data_start
                .checked_add(at as u64)
                .context("index tensor offset overflow")
        };
        Ok(Pmul1xUnit {
            trellis_path: &self.trellis_path,
            trellis_offset,
            index_path: &self.index_path,
            channel_offset: file_offset(ch)?,
            channel: &self.data[ch..ch + 256],
            block_offset: file_offset(bl)?,
            block: &self.data[bl..bl + 2 * (HIDDEN / 128)],
            checksum: u64::from_le_bytes(self.data[cs..cs + 8].try_into()?),
        })
    }
}

#[cfg(test)]
mod tests;
