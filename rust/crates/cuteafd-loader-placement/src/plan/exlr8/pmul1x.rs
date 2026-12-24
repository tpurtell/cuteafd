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
    io::{Read, Seek, SeekFrom},
    ops::Range,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pmul1xSourceLayout {
    McHybrid,
    NativeExlr8V4,
}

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
const SHARDING_V4: &str = "unit u of expert e at TP=N goes to rank (24*e + u + L) mod N; shared expert follows routed experts";
const SIGN_SEED_V4: &str = "layer: 1234 + layer (3584 input signs, then 3584 output signs); intermediate: 100003 * layer + 1009 * expert + {gate 1, up 2, down 3}; shared expert = 896";
const ROTATION: &str = "had 128 both sides; gate/up input and down output: layer signs x 128-block scales; intermediate side: expert signs x channel scales; global scale per (projection, width) by gss";
const CHECKSUM: &str = "xxhash64 seed 0 per (expert, projection, unit) over the unit's B trellis bytes || its 128 channel F16 values (gate/up svh, down suh) || the projection's H/128 F16 block scales (gate/up su_block, down sv_block)";

fn namespace(layer: usize) -> String {
    format!("{PREFIX}{layer}.block_sparse_moe.experts.exlr8.")
}

fn filename(layer: usize, role: &str) -> String {
    format!("pmul1x-k1p5-layer-{layer:03}-{role}.safetensors")
}

fn v4_filename(layer: usize, role: &str) -> String {
    format!("exlr8-layer-{layer:03}.{role}.safetensors")
}

fn v4_relpath(layer: usize, role: &str) -> String {
    format!("experts/{}", v4_filename(layer, role))
}

/// Every snapshot-relative shard file opened by [`Pmul1xCatalog::open`] for `layout`.
pub fn required_files(layout: Pmul1xSourceLayout) -> Vec<String> {
    let mut files = Vec::with_capacity(LAYERS * match layout {
        Pmul1xSourceLayout::McHybrid => 2,
        Pmul1xSourceLayout::NativeExlr8V4 => 3,
    });
    for layer in 1..=LAYERS {
        match layout {
            Pmul1xSourceLayout::McHybrid => {
                files.push(filename(layer, "index"));
                files.push(filename(layer, "trellis"));
            }
            Pmul1xSourceLayout::NativeExlr8V4 => {
                files.push(v4_relpath(layer, "index"));
                files.push(v4_relpath(layer, "k1p5"));
                files.push(v4_relpath(layer, "k2"));
            }
        }
    }
    files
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

    fn validate_role(&self, layer: usize, role: &str, layout: Pmul1xSourceLayout, k_width: &str) -> Result<()> {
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
        match layout {
            Pmul1xSourceLayout::McHybrid => {
                require("tensor_namespace", ns.as_str())?;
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
                    require("k", k_width)?;
                    require("index_file", &filename(layer, "index"))?;
                }
            }
            Pmul1xSourceLayout::NativeExlr8V4 => {
                ensure!(
                    !metadata.contains_key("tensor_namespace"),
                    "native EXLR8 v4 layer {layer} must use bare tensor names"
                );
                require("sign_seed", SIGN_SEED_V4)?;
                #[derive(Deserialize)]
                #[serde(deny_unknown_fields)]
                struct V4Names {
                    gate: String,
                    up: String,
                    down: String,
                    #[serde(rename = "shared.gate")]
                    shared_gate: String,
                    #[serde(rename = "shared.up")]
                    shared_up: String,
                    #[serde(rename = "shared.down")]
                    shared_down: String,
                }
                let names: V4Names = serde_json::from_str(
                    metadata
                        .get("expert_names")
                        .context("missing expert_names")?,
                )?;
                ensure!(
                    names.gate == "block_sparse_moe.experts.{e}.w1"
                        && names.up == "block_sparse_moe.experts.{e}.w3"
                        && names.down == "block_sparse_moe.experts.{e}.w2"
                        && names.shared_gate == "block_sparse_moe.shared_experts.gate_proj"
                        && names.shared_up == "block_sparse_moe.shared_experts.up_proj"
                        && names.shared_down == "block_sparse_moe.shared_experts.down_proj",
                    "invalid native EXLR8 v4 projection map"
                );
                if role == "index" {
                    require("widths", "1.5")?;
                    require("shared_widths", "2")?;
                    require("experts", "0-895")?;
                    require(
                        "trellis_files",
                        &format!("{},{}", v4_filename(layer, "k1p5"), v4_filename(layer, "k2")),
                    )?;
                    require("sharding", SHARDING_V4)?;
                    require("checksum", CHECKSUM)?;
                } else {
                    require("k", k_width)?;
                    require("index_file", &v4_filename(layer, "index"))?;
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn validate_trellis(&self, layer: usize) -> Result<()> {
        self.validate_trellis_with_layout(layer, Pmul1xSourceLayout::McHybrid)
    }

    fn validate_trellis_with_layout(&self, layer: usize, layout: Pmul1xSourceLayout) -> Result<()> {
        let prefix = match layout {
            Pmul1xSourceLayout::McHybrid => namespace(layer),
            Pmul1xSourceLayout::NativeExlr8V4 => String::new(),
        };
        self.validate_role(layer, "trellis", layout, "1.5")?;
        ensure!(
            self.header.tensors.len() == 3
                && self.data_start == START
                && self.payload_len == PROJECTION_BYTES * 3,
            "invalid PMUL1x trellis extent"
        );
        for (p, name) in PROJECTIONS.iter().enumerate() {
            let range = self.tensor(
                &format!("{prefix}{}", trellis_name(name)),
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

    fn validate_shared_k2(&self, layer: usize) -> Result<()> {
        self.validate_role(layer, "trellis", Pmul1xSourceLayout::NativeExlr8V4, "2")?;
        let proj_bytes = super::v4::SHARED_PROJECTION_BYTES;
        ensure!(
            self.header.tensors.len() == 3
                && self.data_start == START
                && self.payload_len == proj_bytes * 3,
            "invalid native EXLR8 v4 shared K2 trellis extent"
        );
        for (p, name) in PROJECTIONS.iter().enumerate() {
            let range = self.tensor(
                &format!("shared.{}", trellis_name(name)),
                "U8",
                &[proj_bytes],
                1,
            )?;
            ensure!(
                range.start == p as u64 * proj_bytes,
                "invalid native EXLR8 v4 shared K2 projection order"
            );
        }
        Ok(())
    }

    #[cfg(test)]
    fn index_ranges(&self, layer: usize) -> Result<BTreeMap<&'static str, Range<usize>>> {
        self.index_ranges_with_layout(layer, Pmul1xSourceLayout::McHybrid)
    }

    fn index_ranges_with_layout(&self, layer: usize, layout: Pmul1xSourceLayout) -> Result<BTreeMap<&'static str, Range<usize>>> {
        let prefix = match layout {
            Pmul1xSourceLayout::McHybrid => namespace(layer),
            Pmul1xSourceLayout::NativeExlr8V4 => String::new(),
        };
        self.validate_role(layer, "index", layout, "1.5")?;
        let mut offsets = BTreeMap::new();
        let mut ranges = Vec::new();
        for &(name, dtype, shape, bytes) in INDEX_SPECS {
            let range = self.tensor(&format!("{prefix}{name}"), dtype, shape, bytes)?;
            let r = usize::try_from(range.start)?..usize::try_from(range.end)?;
            ranges.push(r.clone());
            offsets.insert(name, r);
        }
        match layout {
            Pmul1xSourceLayout::McHybrid => {
                ensure!(
                    self.header.tensors.len() == INDEX_SPECS.len(),
                    "invalid PMUL1x index tensor census"
                );
            }
            Pmul1xSourceLayout::NativeExlr8V4 => {
                for &(name, dtype, shape, bytes) in SHARED_INDEX_SPECS {
                    let range = self.tensor(name, dtype, shape, bytes)?;
                    let r = usize::try_from(range.start)?..usize::try_from(range.end)?;
                    ranges.push(r.clone());
                    offsets.insert(name, r);
                }
                let mut expected_count = INDEX_SPECS.len() + SHARED_INDEX_SPECS.len();
                for (name, tensor) in &self.header.tensors {
                    if name.starts_with("__pad.") {
                        ensure!(
                            tensor.dtype == "U8" && tensor.shape.len() == 1,
                            "invalid EXLR8 v4 index padding tensor {name}"
                        );
                        let [start, end] = tensor.data_offsets;
                        ensure!(
                            start.checked_add(tensor.shape[0]) == Some(end) && end <= self.payload_len,
                            "invalid EXLR8 v4 index padding extent {name}"
                        );
                        ranges.push(usize::try_from(start)?..usize::try_from(end)?);
                        expected_count += 1;
                    }
                }
                ensure!(
                    self.header.tensors.len() == expected_count,
                    "unexpected tensor in native EXLR8 v4 layer {layer} index"
                );
            }
        }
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

const SHARED_INDEX_SPECS: &[IndexSpec] = &[
    ("shared.signs.in", "I8", &[7168], 1),
    ("shared.signs.out", "I8", &[7168], 1),
    ("shared.k2.index", "I64", &[1, 3, 48, 2], 8),
    ("shared.k2.checksum", "U64", &[1, 3, 48], 8),
    ("shared.k2.gate.su_block", "F16", &[1, 56], 2),
    ("shared.k2.up.su_block", "F16", &[1, 56], 2),
    ("shared.k2.down.sv_block", "F16", &[1, 56], 2),
    ("shared.k2.gate.svh", "F16", &[1, 6144], 2),
    ("shared.k2.up.svh", "F16", &[1, 6144], 2),
    ("shared.k2.down.suh", "F16", &[1, 6144], 2),
];

fn trellis_name(projection: &str) -> String {
    format!("trellis.{projection}.pmul1x-f16")
}

pub fn routed_mapping() -> BTreeMap<String, String> {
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

pub fn validate_mapping(weights: &BTreeMap<String, String>) -> Result<()> {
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
    layout: Pmul1xSourceLayout,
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
        let layout = if view.is_native_exlr8_v4() {
            Pmul1xSourceLayout::NativeExlr8V4
        } else {
            Pmul1xSourceLayout::McHybrid
        };
        let mut identity = Sha256::new();
        identity.update(b"cuteafd.exlr8-pmul1x-f16-k1p5.catalog.v1\0");
        if layout == Pmul1xSourceLayout::NativeExlr8V4 {
            identity.update(b"native-exlr8-v4-shared-k2\0");
        }
        let mut layers = Vec::with_capacity(LAYERS);
        for layer in 1..=LAYERS {
            let (source, seal) = Pmul1xLayer::open_with_layout(view.snapshot(), layer, layout)
                .with_context(|| format!("opening PMUL1x layer {layer}"))?;
            layers.push(LayerMetadata::measured(&source, seal)?);
            identity.update(seal);
        }
        Ok(Self {
            snapshot: view.snapshot().to_owned(),
            layout,
            layers,
            identity: format!("{:x}", identity.finalize()),
        })
    }

    pub fn layout(&self) -> Pmul1xSourceLayout {
        self.layout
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
        let (source, seal) = Pmul1xLayer::open_with_layout(&self.snapshot, layer, self.layout)?;
        ensure!(
            seal == metadata.seal,
            "PMUL1x layer {layer} differs from selected catalog"
        );
        Ok(source)
    }
}

/// Shared K2 metadata attached to a native EXLR8 v4 [`Pmul1xLayer`].
struct SharedK2LayerRanges {
    k2_path: PathBuf,
    signs: [Range<usize>; 2],
    channels: [Range<usize>; 3],
    blocks: [Range<usize>; 3],
    checksums: Range<usize>,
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
    shared_k2: Option<SharedK2LayerRanges>,
}

pub struct SharedK2Unit<'a> {
    pub trellis_path: &'a Path,
    pub trellis_offset: u64,
    pub index_path: &'a Path,
    pub channel_offset: u64,
    pub channel: &'a [u8],
    pub block_offset: u64,
    pub block: &'a [u8],
    pub checksum: u64,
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

fn shared_k2_unit_offset(projection: usize, unit: usize) -> Result<u64> {
    ensure!(
        projection < 3 && unit < super::v4::SHARED_UNITS,
        "invalid shared K2 unit coordinate ({projection}, {unit})"
    );
    let ordinal = (projection * super::v4::SHARED_UNITS + unit) as u64;
    ordinal
        .checked_mul(super::v4::SHARED_UNIT_BYTES as u64)
        .and_then(|bytes| bytes.checked_add(START))
        .context("shared K2 unit offset overflow")
}

fn validate_shared_k2_units(data: &[u8]) -> Result<()> {
    ensure!(
        data.len() == 3 * super::v4::SHARED_UNITS * 16,
        "shared K2 index length differs"
    );
    for (i, entry) in data.chunks_exact(16).enumerate() {
        let offset = u64::from_le_bytes(entry[..8].try_into()?);
        let len = u64::from_le_bytes(entry[8..].try_into()?);
        let projection = i / super::v4::SHARED_UNITS;
        let unit = i % super::v4::SHARED_UNITS;
        ensure!(
            offset == shared_k2_unit_offset(projection, unit)?
                && len == super::v4::SHARED_UNIT_BYTES as u64,
            "invalid shared K2 unit offset/length at index {i}"
        );
    }
    Ok(())
}

fn validate_shared_index_tensor(name: &str, dtype: &str, bytes: &[u8]) -> Result<()> {
    match dtype {
        "I8" => ensure!(
            bytes.iter().all(|&b| matches!(b, 1 | 255)),
            "invalid shared K2 sign in {name}"
        ),
        "F16" => ensure!(
            bytes.chunks_exact(2).all(|v| v[1] & 0x7c != 0x7c),
            "nonfinite shared K2 scale in {name}"
        ),
        "I64" => validate_shared_k2_units(bytes)?,
        _ => (),
    }
    Ok(())
}

impl Pmul1xLayer {
    #[allow(dead_code)]
    fn open(snapshot: &Path, layer: usize) -> Result<(Self, [u8; 32])> {
        Self::open_with_layout(snapshot, layer, Pmul1xSourceLayout::McHybrid)
    }

    pub fn open_with_layout(
        snapshot: &Path,
        layer: usize,
        layout: Pmul1xSourceLayout,
    ) -> Result<(Self, [u8; 32])> {
        let (index_path, trellis_path, k2) = match layout {
            Pmul1xSourceLayout::McHybrid => (
                snapshot.join(filename(layer, "index")),
                snapshot.join(filename(layer, "trellis")),
                None,
            ),
            Pmul1xSourceLayout::NativeExlr8V4 => {
                let k2_path = snapshot.join(v4_relpath(layer, "k2"));
                let k2_shard = Shard::open(&k2_path)?;
                (
                    snapshot.join(v4_relpath(layer, "index")),
                    snapshot.join(v4_relpath(layer, "k1p5")),
                    Some((k2_path, k2_shard)),
                )
            }
        };
        let trellis = Shard::open(&trellis_path)?;
        Self::from_trellis_header_with_layout(layer, layout, index_path, trellis_path, trellis, k2)
    }

    #[cfg(test)]
    fn from_trellis_header(
        layer: usize,
        index_path: PathBuf,
        trellis_path: PathBuf,
        trellis: Shard,
    ) -> Result<(Self, [u8; 32])> {
        Self::from_trellis_header_with_layout(
            layer,
            Pmul1xSourceLayout::McHybrid,
            index_path,
            trellis_path,
            trellis,
            None,
        )
    }

    fn from_trellis_header_with_layout(
        layer: usize,
        layout: Pmul1xSourceLayout,
        index_path: PathBuf,
        trellis_path: PathBuf,
        trellis: Shard,
        k2: Option<(PathBuf, Shard)>,
    ) -> Result<(Self, [u8; 32])> {
        trellis.validate_trellis_with_layout(layer, layout)?;
        if let Some((_, ref k2_shard)) = k2 {
            k2_shard.validate_shared_k2(layer)?;
        }

        let mut index = Shard::open(&index_path)?;
        let offsets = index.index_ranges_with_layout(layer, layout)?;
        let end = usize::try_from(index.payload_len)?;
        let mut data = vec![0; end];
        index.file.read_exact(&mut data)?;
        for &(name, dtype, ..) in INDEX_SPECS {
            validate_index_tensor(name, dtype, &data[offsets[name].clone()])?;
        }
        let shared_k2 = if let Some((k2_path, _)) = &k2 {
            for &(name, dtype, ..) in SHARED_INDEX_SPECS {
                validate_shared_index_tensor(name, dtype, &data[offsets[name].clone()])?;
            }
            Some(SharedK2LayerRanges {
                k2_path: k2_path.clone(),
                signs: ["shared.signs.in", "shared.signs.out"].map(|key| offsets[key].clone()),
                channels: ["shared.k2.gate.svh", "shared.k2.up.svh", "shared.k2.down.suh"]
                    .map(|key| offsets[key].clone()),
                blocks: [
                    "shared.k2.gate.su_block",
                    "shared.k2.up.su_block",
                    "shared.k2.down.sv_block",
                ]
                .map(|key| offsets[key].clone()),
                checksums: offsets["shared.k2.checksum"].clone(),
            })
        } else {
            None
        };
        let mut hash = Sha256::new();
        hash.update(b"cuteafd.exlr8-pmul1x-f16-k1p5.layer.v1\0");
        hash.update(u64::try_from(layer)?.to_le_bytes());
        hash.update(trellis.header_sha);
        if let Some((_, ref k2_shard)) = k2 {
            hash.update(k2_shard.header_sha);
        }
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
                shared_k2,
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

    pub fn shared_k2_signs(&self) -> Result<[Vec<u8>; 2]> {
        let shared = self
            .shared_k2
            .as_ref()
            .context("PMUL1x layer has no native EXLR8 v4 shared K2 experts")?;
        Ok(shared.signs.clone().map(|range| self.data[range].to_vec()))
    }

    pub fn shared_k2_unit(&self, projection: usize, unit: usize) -> Result<SharedK2Unit<'_>> {
        let shared = self
            .shared_k2
            .as_ref()
            .context("PMUL1x layer has no native EXLR8 v4 shared K2 experts")?;
        let trellis_offset = shared_k2_unit_offset(projection, unit)?;
        let ch = shared.channels[projection].start + unit * 256;
        let bl = shared.blocks[projection].start;
        let cs = shared.checksums.start + (projection * super::v4::SHARED_UNITS + unit) * 8;
        let file_offset = |at: usize| {
            self.data_start
                .checked_add(at as u64)
                .context("shared K2 index tensor offset overflow")
        };
        Ok(SharedK2Unit {
            trellis_path: &shared.k2_path,
            trellis_offset,
            index_path: &self.index_path,
            channel_offset: file_offset(ch)?,
            channel: &self.data[ch..ch + 256],
            block_offset: file_offset(bl)?,
            block: &self.data[bl..bl + super::v4::SHARED_BLOCK_SCALE_BYTES],
            checksum: u64::from_le_bytes(self.data[cs..cs + 8].try_into()?),
        })
    }

    /// Verify `xxh64(trellis[229_376] || channel[256] || block[112], 0)` for every
    /// owned shared K2 unit across all 3 projections (`gate`, `up`, `down`).
    pub fn verify_shared_k2(&self, units: Range<usize>) -> Result<()> {
        let shared = self
            .shared_k2
            .as_ref()
            .context("PMUL1x layer has no native EXLR8 v4 shared K2 experts")?;
        ensure!(
            units.start < units.end && units.end <= super::v4::SHARED_UNITS,
            "shared K2 unit range {units:?} out of bounds 0..{}",
            super::v4::SHARED_UNITS
        );
        let mut file = File::open(&shared.k2_path)
            .with_context(|| format!("opening {}", shared.k2_path.display()))?;
        let mut staged = vec![0u8; super::v4::SHARED_UNIT_BYTES + 256 + super::v4::SHARED_BLOCK_SCALE_BYTES];
        for projection in 0..3 {
            for unit_idx in units.clone() {
                let unit = self.shared_k2_unit(projection, unit_idx)?;
                file.seek(SeekFrom::Start(unit.trellis_offset))?;
                file.read_exact(&mut staged[..super::v4::SHARED_UNIT_BYTES])?;
                staged[super::v4::SHARED_UNIT_BYTES..super::v4::SHARED_UNIT_BYTES + 256]
                    .copy_from_slice(unit.channel);
                staged[super::v4::SHARED_UNIT_BYTES + 256..].copy_from_slice(unit.block);
                let actual = xxhash_rust::xxh64::xxh64(&staged, 0);
                ensure!(
                    actual == unit.checksum,
                    "layer {} shared K2 proj {projection} unit {unit_idx} xxh64 mismatch: actual 0x{actual:016x} != expected 0x{:016x}",
                    self.layer,
                    unit.checksum
                );
            }
        }
        Ok(())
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
