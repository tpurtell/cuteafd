//! Validated routed-only EXL3 metadata for the native V4.1 engine.
use cuteafd_loader_io::formats::exl3_contract::{check_gptqmodel_manifest, check_exllamav3_manifest, check_header_widths};
use cuteafd_loader_io::formats::exl3_storage::{
    check_quantization_config, derive_storage_map, mcg_marker_shape,
    Exl3Module, Exl3StorageMap, Exl3StorageSource,
};
use cuteafd_loader_io::SafetensorsTensorMetadata;
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use serde_json::Value;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::Read,
    ops::Range,
    path::Path,
};

// Large MoE publications carry per-tensor maps exceeding 64 MiB.
const MAX_MANIFEST_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum V41Exl3ProjectionKind {
    Gate,
    Up,
    Down,
}

impl V41Exl3ProjectionKind {
    pub const ALL: [Self; 3] = [Self::Gate, Self::Up, Self::Down];
    pub const UNGATED: [Self; 2] = [Self::Up, Self::Down];

    pub const fn for_gated(gated: bool) -> &'static [Self] {
        if gated { &Self::ALL } else { &Self::UNGATED }
    }

    pub const fn slot(self) -> usize {
        match self {
            Self::Gate => 0,
            Self::Up => 1,
            Self::Down => 2,
        }
    }
}

/// One projection's on-disk contract, before conversion into native kernel tiles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V41Exl3Projection {
    pub name: String,
    pub kind: V41Exl3ProjectionKind,
    pub codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook,
    pub bits: usize,
    pub input_features: usize,
    pub output_features: usize,
    /// The width of the input's Hadamard blocks: 128, or the wider one a FITQ gate / up matrix states.
    pub input_rotation: usize,
}

impl V41Exl3Projection {
    pub fn trellis_shape(&self) -> [usize; 3] {
        [
            self.input_features / 16,
            self.output_features / 16,
            cuteafd_loader_io::formats::exl3_storage::trellis_width(self.bits),
        ]
    }

    /// Bytes of one stored 16x16 trellis tile (80 for half-rate K=2.5 FITQ t2p5 / MUL1 K2.5,
    /// `32 * bits` otherwise).
    pub fn tile_bytes(&self) -> usize {
        cuteafd_loader_io::formats::exl3_storage::tile_bytes(self.bits)
    }

    /// Stored members: trellis, suh, svh and the marker, plus FITQ's fitq_srow.
    pub fn stored_tensors(&self) -> usize {
        4 + usize::from(self.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Fitq)
    }

    pub fn trellis_bytes(&self) -> usize {
        cuteafd_loader_io::formats::exl3_storage::trellis_bytes(self.input_features, self.output_features, self.bits)
    }

    /// Check the physical safetensors header against the declared projection.
    /// The manifest alone is never proof of the actual checkpoint's layout.
    pub fn validate_tensor(&self, tensor: &SafetensorsTensorMetadata) -> Result<()> {
        let (prefix, suffix) = tensor
            .name
            .rsplit_once('.')
            .context("missing EXL3 tensor suffix")?;
        ensure!(
            prefix == self.name,
            "EXL3 tensor belongs to another projection"
        );
        let (dtype, shape, bytes) = match suffix {
            "trellis" => (
                DType::I16,
                self.trellis_shape().to_vec(),
                self.trellis_bytes(),
            ),
            // FITQ format 2 signs carry their rotation width in their shape ([`Exl3Module::rotation`]);
            // format 1.0's flat ones take the arms below.
            "suh" if tensor.shape.len() == 2 && self.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Fitq => (
                DType::F16,
                vec![self.input_features / self.input_rotation, self.input_rotation],
                self.input_features * 2,
            ),
            "svh" if tensor.shape.len() == 2 && self.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Fitq => (
                DType::F16,
                vec![self.output_features / 128, 128],
                self.output_features * 2,
            ),
            "suh" if self.input_rotation == 128 => (
                DType::F16,
                vec![self.input_features],
                self.input_features * 2,
            ),
            "svh" if self.input_rotation == 128 => (
                DType::F16,
                vec![self.output_features],
                self.output_features * 2,
            ),
            // FITQ's per-output row scale, copied raw beside the tier payload.
            "fitq_srow" if self.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Fitq => (
                DType::F16,
                vec![self.output_features],
                self.output_features * 2,
            ),
            marker if marker == self.codebook.marker() => (DType::I32, vec![], 4),
            _ => anyhow::bail!("unexpected EXL3 tensor {}", tensor.name),
        };
        let shape_ok = if suffix == self.codebook.marker() { mcg_marker_shape(&tensor.shape) } else { tensor.shape == shape };
        ensure!(
            tensor.dtype == dtype && shape_ok && tensor.byte_length == bytes as u64,
            "EXL3 manifest/header mismatch for {}",
            tensor.name
        );
        Ok(())
    }

    /// Partition complete H128 rotation blocks. Equal TP4 slices of 2304
    /// channels would split blocks, so the first two ranks own one extra block.
    /// TP2 (9 blocks) and TP3 (6 blocks) divide 18 exactly, so they carry no
    /// padding and no duplicated boundary block.
    pub fn intermediate_partition(&self, world: usize, rank: usize) -> Result<Range<usize>> {
        ensure!(
            (1..=8).contains(&world) && rank < world,
            "invalid EXL3 TP rank/world"
        );
        let intermediate = match self.kind {
            V41Exl3ProjectionKind::Down => self.input_features,
            _ => self.output_features,
        };
        // Whole H128 blocks: V4.1 TP3/TP6 own exactly six/three blocks;
        // uneven geometries put one extra block on the first ranks.
        ensure!(
            intermediate % 128 == 0,
            "EXL3 intermediate axis is not H128 aligned"
        );
        let blocks = intermediate / 128;
        ensure!(blocks >= world, "EXL3 partition would be empty");
        let map = cuteafd_core::tp_units::RankUnits::new(cuteafd_core::tp_units::UnitRule::Contiguous,
            1, intermediate, 128, 0, world, rank)?;
        map.column_ranges(0)?.into_iter().next().context("empty EXL3 partition")
    }
}

/// How a checkpoint names its routed EXL3 projections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum V41Exl3Naming {
    /// DeepSeek V4.1: `layers.{L}.ffn.experts.{E}.w1|w3|w2` and `mtp.{S}.ffn.experts...`.
    CheckpointNative,
    /// ERNIE 5.5 numbered latent experts under model.layers and model.mtp.
    Ernie55Flash,
    /// Hugging Face module names (DeepSeek V4 EXL3 publications):
    /// `model.layers.{L}.mlp.experts.{E}.gate_proj|up_proj|down_proj` and
    /// `mtp.{S}.mlp.experts...`.
    HfMlp,
    /// Multimodal Hugging Face checkpoints (GLM 5.3 Flash):
    /// `model.language_model.layers.{L}.mlp.experts.{E}.gate_proj|up_proj|down_proj`,
    /// the native MTP layer after the `layers` backbone layers as draft stage 0.
    HfLanguageModel { layers: usize },
    /// Multimodal Hugging Face checkpoints with a separate MTP module (Qwen 3.8
    /// Flash Next): backbone as [`Self::HfLanguageModel`], draft stage `S` at
    /// `mtp.layers.{S}.mlp.experts.{E}.gate_proj|up_proj|down_proj`.
    HfLanguageModelMtp,
    /// Prefix, routed module (empty for Mistral's `layers.L.experts.E.w1`) and
    /// gate/up/down stems discovered from tensor names.
    HeaderDerived { prefix: String, module: String, stems: [String; 3] },
    /// Prefix, routed module, and up/down stems for 2-projection ungated MoE (`ReLU^2`).
    HeaderDerivedUngated { prefix: String, module: String, stems: [String; 2] },
    /// NemoChonk consolidated sublayer ungated experts:
    /// `layers.{L}.experts.{E}.w1|w2` and `mtp_layers.{S}.experts.{E}.w1|w2`.
    NemoChonk,
}

impl V41Exl3Naming {
    /// The projection name (without the `.trellis`/`.suh`/... suffix), or `None`
    /// when an ungated naming scheme is queried for `V41Exl3ProjectionKind::Gate`.
    pub fn projection(&self, draft: bool, layer: usize, expert: usize, kind: V41Exl3ProjectionKind) -> Option<String> {
        Some(match self {
            Self::CheckpointNative | Self::Ernie55Flash => {
                let stem = match kind {
                    V41Exl3ProjectionKind::Gate => "w1",
                    V41Exl3ProjectionKind::Up => "w3",
                    V41Exl3ProjectionKind::Down => "w2",
                };
                if matches!(self, Self::Ernie55Flash) {
                    let prefix = if draft { "model.mtp" } else { "model.layers" };
                    format!("{prefix}.{layer}.block_sparse_moe.experts.{expert}.{stem}")
                } else {
                    let prefix = if draft { "mtp" } else { "layers" };
                    format!("{prefix}.{layer}.ffn.experts.{expert}.{stem}")
                }
            }
            Self::HfMlp => {
                let stem = match kind {
                    V41Exl3ProjectionKind::Gate => "gate_proj",
                    V41Exl3ProjectionKind::Up => "up_proj",
                    V41Exl3ProjectionKind::Down => "down_proj",
                };
                let prefix = if draft { "mtp" } else { "model.layers" };
                format!("{prefix}.{layer}.mlp.experts.{expert}.{stem}")
            }
            Self::HfLanguageModel { layers } => {
                let stem = match kind {
                    V41Exl3ProjectionKind::Gate => "gate_proj",
                    V41Exl3ProjectionKind::Up => "up_proj",
                    V41Exl3ProjectionKind::Down => "down_proj",
                };
                let layer = if draft { layers + layer } else { layer };
                format!("model.language_model.layers.{layer}.mlp.experts.{expert}.{stem}")
            }
            Self::HfLanguageModelMtp => {
                let stem = match kind {
                    V41Exl3ProjectionKind::Gate => "gate_proj",
                    V41Exl3ProjectionKind::Up => "up_proj",
                    V41Exl3ProjectionKind::Down => "down_proj",
                };
                let prefix = if draft { "mtp" } else { "model.language_model" };
                format!("{prefix}.layers.{layer}.mlp.experts.{expert}.{stem}")
            }
            Self::HeaderDerived { prefix, module, stems } => {
                let stem = &stems[kind.slot()];
                let prefix = if draft { "mtp" } else { prefix.as_str() };
                // Mistral consolidated naming has no module segment (`layers.L.experts.E.w1`).
                if module.is_empty() { format!("{prefix}.{layer}.experts.{expert}.{stem}") }
                else { format!("{prefix}.{layer}.{module}.experts.{expert}.{stem}") }
            }
            Self::HeaderDerivedUngated { prefix, module, stems } => {
                let stem = match kind {
                    V41Exl3ProjectionKind::Up => &stems[0],
                    V41Exl3ProjectionKind::Down => &stems[1],
                    V41Exl3ProjectionKind::Gate => return None,
                };
                let prefix = if draft { "mtp" } else { prefix.as_str() };
                if module.is_empty() { format!("{prefix}.{layer}.experts.{expert}.{stem}") }
                else { format!("{prefix}.{layer}.{module}.experts.{expert}.{stem}") }
            }
            Self::NemoChonk => {
                let stem = match kind {
                    V41Exl3ProjectionKind::Up => "w1",
                    V41Exl3ProjectionKind::Down => "w2",
                    V41Exl3ProjectionKind::Gate => return None,
                };
                let prefix = if draft { "mtp_layers" } else { "layers" };
                format!("{prefix}.{layer}.experts.{expert}.{stem}")
            }
        })
    }
}

#[derive(Debug)]
pub struct V41Exl3Manifest {
    /// Routed-expert extents of every target and draft layer.
    pub experts: cuteafd_loader_io::RoutedExpertShape,
    pub naming: V41Exl3Naming,
    pub codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook,
    pub projections: BTreeMap<String, V41Exl3Projection>,
    /// Target/backbone routed-expert decoder tiers (also shared by draft layers when
    /// `draft_decoder_tiers` is `None`).
    pub decoder_tiers: Vec<usize>,
    /// Independent draft/MTP routed-expert decoder tiers when draft layers run on
    /// their own package family (e.g. DeepSeek-V4.1 dSpark `[3, 4]` beside backbone
    /// `[25, 3]`). `None` means draft layers share `decoder_tiers`.
    pub draft_decoder_tiers: Option<Vec<usize>>,
    /// Where the storage layout was read from (always checked against the headers).
    pub storage: Exl3StorageSource,
    /// Explicit LayerRotation contract, bound only by Ling catalog admission.
    pub ling3: Option<crate::family_options::LingRoutedMeta>,
    /// FP32 bits of `fp32(unit) / 2` of each FITQ Q decoder tier (by width key), from the
    /// package's `codes.json`: the header word in front of the tier's row-scale tables.
    pub fitq_q_units: BTreeMap<usize, u32>,
    pub resident_bytes: super::v41_exl3_residency::ResidentBytesCache,
}

impl V41Exl3Manifest {
    /// The bound Ling routed metadata: its ranks load class banks, not one package ladder.
    pub fn ling3(&self) -> Option<&crate::family_options::LingRoutedMeta> { self.ling3.as_ref() }

    pub fn set_ling3(&mut self, meta: crate::family_options::LingRoutedMeta) {
        self.ling3 = Some(meta);
    }

    pub fn codebook(&self) -> cuteafd_loader_io::formats::exl3_storage::Exl3Codebook {
        self.codebook
    }

    pub fn decoder_tiers(&self) -> &[usize] {
        &self.decoder_tiers
    }

    /// Draft/MTP routed-expert decoder tiers: independent when decoupled from the
    /// backbone (`draft_decoder_tiers`), otherwise sharing `decoder_tiers`.
    pub fn draft_decoder_tiers(&self) -> &[usize] {
        self.draft_decoder_tiers.as_deref().unwrap_or(&self.decoder_tiers)
    }

    /// Decoder tiers for `draft` (`false` = backbone, `true` = draft/MTP).
    pub fn tiers_for(&self, draft: bool) -> &[usize] {
        if draft { self.draft_decoder_tiers() } else { self.decoder_tiers() }
    }

    /// The input rotation width of every target layer's gate and up matrices. Above 128, the layer's owner
    /// mixes its rows before the routed launch.
    pub fn target_input_rotations(&self) -> Vec<usize> {
        let up = V41Exl3ProjectionKind::Up;
        (0..self.experts.layers).filter_map(|layer| self.naming.projection(false, layer, 0, up))
            .filter_map(|name| self.projections.get(&name)).map(|p| p.input_rotation).collect()
    }

    /// The programs that mix the rows of this package's wide gate / up inputs, target and draft; empty for a
    /// package that rotates in 128.
    pub fn input_mix_programs(&self) -> std::collections::BTreeSet<String> {
        self.projections.values().filter(|p| p.input_rotation != 128)
            .map(|p| crate::input_mix_program(p.input_features, p.input_rotation)).collect()
    }

    pub fn package_name(&self, family: &str) -> String {
        self.codebook.package_name(family, &self.decoder_tiers)
    }

    pub fn draft_package_name(&self, family: &str) -> String {
        self.codebook.package_name(family, self.draft_decoder_tiers())
    }
}

pub fn decoder_family(
    projections: &BTreeMap<String, V41Exl3Projection>,
) -> Result<Vec<usize>> {
    use cuteafd_loader_io::formats::exl3_storage::{
        bits_tag, fitq_q, tier_tag, Exl3Codebook, EXL3_K2P5, FITQ_Q2_TIERS, FITQ_Q3_TIERS,
        FITQ_SPLIT_TIERS, FITQ_SYAV_T2P5_TIERS, FITQ_SYAV_TIERS, FITQ_T2P5, MUL1_K2P5_TIERS,
    };
    let mut bits: BTreeSet<_> = projections.values().map(|p| p.bits).collect();
    // FITQ routed programs decode one trellis family: the split t4/t6 pair, the SyAv
    // t2/t3 pair (#619), the SyAv t2p5/t3 pair (#631) or a Q pair (Q3 or Q2 at K2/K3, #796),
    // a uniform checkpoint keeping the other tier empty. The t2p5 pair is ordered t2p5 then t3
    // (its width key 25 sorts last).
    if fitq_projections(projections) {
        ensure!(!bits.is_empty(), "EXL3 FITQ routed experts have no projections");
        let widths = format!("K{{{}}}", bits.iter().map(|&b| tier_tag(&[b])).collect::<Vec<_>>().join(", "));
        if let Some(tiers) = [FITQ_SYAV_TIERS, FITQ_SYAV_T2P5_TIERS, FITQ_SPLIT_TIERS, FITQ_Q3_TIERS, FITQ_Q2_TIERS]
            .into_iter().find(|tiers| bits.iter().all(|b| tiers.contains(b))) {
            return Ok(tiers.to_vec());
        }
        ensure!(!bits.iter().any(|&b| fitq_q(b)),
            "unsupported: EXL3 FITQ routed experts at {widths}: a FITQ Q routed package decodes one Q pair \
             (q3k2/q3k3 or q2k2/q2k3), with no other code");
        ensure!(!(bits.contains(&2) && bits.contains(&FITQ_T2P5)),
            "unsupported: EXL3 FITQ routed experts at {widths} mix t2 and t2p5; a FITQ SyAv routed package \
             decodes t2/t3 or t2p5/t3");
        ensure!(!bits.iter().all(|b| matches!(*b, 2 | FITQ_T2P5 | 3 | 4 | 6)),
            "unsupported: EXL3 FITQ routed experts at {widths} mix SyAv (t2/t2p5/t3) and split (t4/t6) widths; \
             a FITQ routed package decodes one family");
        anyhow::bail!("unsupported: EXL3 FITQ routed experts at {widths} (FITQ expert tiers are t2/t3, t2p5/t3, t4/t6, \
            q3k2/q3k3 or q2k2/q2k3)");
    }
    // ExLlamaV3 half-rate MUL1 K=2.5 (width key 25, 40 int16/tile) decodes in the
    // ordered [25, 3] (k2p53-mul1) package, either uniform K=2.5 (leaving K=3 empty;
    // never synthesizing [25, 26]) or mixed K=2.5 + K=3. Never conflate with FITQ;
    // MCG and other widths beside K=2.5 fail closed.
    if bits.contains(&EXL3_K2P5) {
        if let Some(bad) = projections.values().find(|p| p.codebook != Exl3Codebook::Mul1) {
            anyhow::bail!(
                "unsupported: EXL3 K2p5 routed expert {} uses {} codebook (requires MUL1 or FITQ)",
                bad.name,
                bad.codebook.marker()
            );
        }
        ensure!(
            bits.iter().all(|b| MUL1_K2P5_TIERS.contains(b)),
            "unsupported: EXL3 MUL1 routed experts at K{{{}}} (half-rate MUL1 K2p5 pairs with K3 only); tensors: {}",
            bits.iter().map(|&b| bits_tag(b)).collect::<Vec<_>>().join(", "),
            bits.iter()
                .filter_map(|bit| projections.values().find(|p| p.bits == *bit))
                .map(|p| format!("{} (K{})", p.name, bits_tag(p.bits)))
                .collect::<Vec<_>>()
                .join(", ")
        );
        return Ok(MUL1_K2P5_TIERS.to_vec());
    }
    ensure!(
        !bits.is_empty() && bits.iter().all(|b| (2..=6).contains(b)),
        "EXL3 decoder family must contain K2..K6 projections"
    );
    ensure!(bits.len() <= 2,
        "unsupported: EXL3 with {} expert tiers (2 supported); tensors: {}",
        bits.len(), bits.iter().filter_map(|bit| projections.values().find(|p| p.bits == *bit))
            .map(|p| format!("{} (K{})", p.name, bits_tag(p.bits))).collect::<Vec<_>>().join(", "));
    // Native mixed kernels retain an empty adjacent tier for uniform models.
    if bits.len() == 1 {
        let bit = *bits.first().unwrap();
        bits.insert(if bit == 6 { 5 } else { bit + 1 });
    }
    Ok(bits.into_iter().collect())
}

fn fitq_projections(projections: &BTreeMap<String, V41Exl3Projection>) -> bool {
    projections.values().any(|p| p.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Fitq)
}

/// The checkpoint's decoder tiers, or the first tier pair of `preferred` (the pairs the family's
/// packages ship, in order: `[a, a + 1, b, b + 1, ..]`) that covers every projection's bits. So the
/// choice follows the checkpoint's stored widths: Qwen4 MoE prefers `[2, 3, 4, 5]`, putting a
/// uniform K3 on k23 and a uniform K5 on k45. FITQ and half-rate MUL1 K=2.5 always resolve
/// their own pair (`[25, 3]` for K=2.5).
pub fn decoder_family_preferring(
    projections: &BTreeMap<String, V41Exl3Projection>,
    preferred: &[usize],
) -> Result<Vec<usize>> {
    use cuteafd_loader_io::formats::exl3_storage::{fitq_routed_code, trellis_width, EXL3_K2P5};
    if fitq_projections(projections) {
        match decoder_family(projections) {
            Ok(family) => return Ok(family),
            Err(err) => {
                // General / half-step FITQ pairs (such as `2.5+3.5` = `[FITQ_Q3K2P5, FITQ_Q2K3P5]`)
                // require an explicit ordered pair in `preferred` containing at least one format-2
                // half-step/stream FITQ code (delta 8 or 16 int16/tile), so legacy MCG/MUL1 pairs
                // like `[3, 4]` never accidentally admit mixed SyAv/split FITQ; calling
                // `decoder_family` alone continues to fail closed.
                let is_general_fitq = |bits: usize| {
                    matches!(
                        bits,
                        cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K2P5
                            | cuteafd_loader_io::formats::exl3_storage::FITQ_Q2K3P5
                            | cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K4P5
                            | cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K5
                            | cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K5P5
                    )
                };
                let covering = preferred.chunks_exact(2).find(|pair| {
                    pair.iter().any(|&bits| is_general_fitq(bits))
                        && pair.iter().all(|&bits| fitq_routed_code(bits))
                        && matches!(
                            trellis_width(pair[1]).checked_sub(trellis_width(pair[0])),
                            Some(8 | 16)
                        )
                        && !projections.is_empty()
                        && projections.values().all(|p| pair.contains(&p.bits))
                });
                return covering.map(<[usize]>::to_vec).ok_or(err);
            }
        }
    }
    let family = decoder_family(projections)?;
    if projections.values().any(|p| p.bits == EXL3_K2P5) {
        return Ok(family);
    }
    let covering = preferred.chunks_exact(2).find(|pair| {
        pair[0] + 1 == pair[1]
            && pair.iter().all(|bits| (2..=6).contains(bits))
            && projections.values().all(|p| pair.contains(&p.bits))
    });
    Ok(covering.map_or(family, <[usize]>::to_vec))
}

pub fn read_json(path: &Path, limit: u64) -> Result<Value> {
    let bytes = read_bytes(path, limit)?;
    let mut value: Value = serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", path.display()))?;
    normalize_legacy_names(&mut value);
    Ok(value)
}

/// Checkpoints published before the ds41rt -> cuteafd rename carry `ds41rt`
/// keys (`meta.ds41rt`, `ds41rt_*`) and `ds41rt.`-prefixed schema strings; read
/// them under the current names.
pub fn normalize_legacy_names(value: &mut Value) {
    match value {
        Value::Object(map) => {
            let legacy: Vec<String> = map.keys().filter(|k| *k == "ds41rt" || k.starts_with("ds41rt_")).cloned().collect();
            for key in legacy {
                let renamed = format!("cuteafd{}", &key["ds41rt".len()..]);
                if !map.contains_key(&renamed) {
                    let entry = map.remove(&key).unwrap();
                    map.insert(renamed, entry);
                }
            }
            map.values_mut().for_each(normalize_legacy_names);
        }
        Value::Array(items) => items.iter_mut().for_each(normalize_legacy_names),
        Value::String(text) if text.starts_with("ds41rt.") => {
            *text = format!("cuteafd.{}", &text["ds41rt.".len()..]);
        }
        _ => {}
    }
}

fn is_routed_module(name: &str) -> bool {
    name.split_once(".experts.").is_some_and(|(_, tail)|
        tail.split_once('.').is_some_and(|(expert, _)| expert.parse::<usize>().is_ok()))
}

fn header_naming(routed: &BTreeMap<&str, &Exl3Module>, gated: bool) -> Result<V41Exl3Naming> {
    let mut layouts = BTreeSet::new();
    let mut stems = BTreeSet::new();
    for name in routed
        .keys()
        .filter(|name| !name.starts_with("mtp.") && !name.starts_with("mtp_layers."))
    {
        let (left, _) = name.split_once(".experts.").context("EXL3 expert ordinal absent")?;
        // `{prefix}.{L}.{module}.experts` or, with no module, `{prefix}.{L}.experts`.
        let (layer, module) = match left.rsplit_once('.').context("EXL3 expert module absent")? {
            (_, last) if last.parse::<usize>().is_ok() => (left, ""),
            split => split,
        };
        let (prefix, ordinal) = layer.rsplit_once('.').context("EXL3 layer prefix absent")?;
        ordinal.parse::<usize>().context("EXL3 layer ordinal is not an integer")?;
        ensure!(prefix.ends_with(".layers") || prefix == "layers", "EXL3 layer prefix lacks layers segment");
        layouts.insert((prefix.to_owned(), module.to_owned()));
        stems.insert(name.rsplit_once('.').context("EXL3 projection stem absent")?.1);
    }
    ensure!(layouts.len() == 1, "EXL3 headers must identify one backbone layer prefix/module: {layouts:?}");
    let (prefix, module) = layouts.into_iter().next().unwrap();
    if !gated {
        let roles = [["up_proj", "down_proj"], ["w3", "w2"], ["w1", "w2"]]
            .into_iter().find(|roles| roles.iter().copied().collect::<BTreeSet<_>>() == stems)
            .with_context(|| format!("EXL3 headers have unsupported or mixed ungated projection stems: {stems:?}"))?;
        return Ok(V41Exl3Naming::HeaderDerivedUngated { prefix, module, stems: roles.map(str::to_owned) });
    }
    // Gate and up have identical shapes; their standard naming convention fixes the roles.
    let roles = [["gate_proj", "up_proj", "down_proj"], ["w1", "w3", "w2"]]
        .into_iter().find(|roles| roles.iter().copied().collect::<BTreeSet<_>>() == stems)
        .with_context(|| format!("EXL3 headers have unsupported or mixed projection stems: {stems:?}"))?;
    Ok(V41Exl3Naming::HeaderDerived { prefix, module, stems: roles.map(str::to_owned) })
}

/// Routed EXL3 experts of a DeepSeek V4, GLM 5.x or Qwen 3.8 checkpoint with
/// Hugging Face module names. The storage layout is the safetensors headers'
/// (`headers`: every tensor of the checkpoint); a storage map in the snapshot
/// (GPTQModel's `quantize_config.json`, exllamav3's `quantization_config.json`)
/// is read only to check that it agrees. Only routed experts (backbone and
/// draft) are read here; every other tensor stays with the coordinator.
/// `tiers` is the decoder-tier pair of the family's expert packages: a
/// checkpoint whose bits it covers selects it, a uniform one with an empty
/// tier (GLM 5.3 Flash K4 on the K3/K4 package); otherwise the checkpoint's
/// own tiers.
pub type Exl3NativeHeaderChecker<'a> =
    &'a dyn Fn(&Path, &Value, &Exl3StorageMap, &[&SafetensorsTensorMetadata]) -> Result<()>;

pub fn read_deepseek_v4_exl3_manifest<'a>(
    snapshot: &Path,
    backbone: cuteafd_loader_io::RoutedExpertShape,
    headers: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
    tiers: &[usize],
) -> Result<V41Exl3Manifest> {
    read_deepseek_v4_exl3_manifest_view(
        &crate::plan::checkpoint::CheckpointView::select(snapshot, crate::plan::checkpoint::CoreView::Original)?,
        backbone, headers, tiers)
}

pub fn read_deepseek_v4_exl3_manifest_view<'a>(
    view: &crate::plan::checkpoint::CheckpointView,
    backbone: cuteafd_loader_io::RoutedExpertShape,
    headers: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
    tiers: &[usize],
) -> Result<V41Exl3Manifest> {
    read_deepseek_v4_exl3_manifest_view_with_role(view, backbone, headers, tiers, false, None, None)
}

pub fn read_deepseek_v4_exl3_manifest_view_sparse<'a>(
    view: &crate::plan::checkpoint::CheckpointView,
    backbone: cuteafd_loader_io::RoutedExpertShape,
    routed_backbone_layers: &[usize],
    headers: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
    tiers: &[usize],
) -> Result<V41Exl3Manifest> {
    read_deepseek_v4_exl3_manifest_view_with_role(
        view,
        backbone,
        headers,
        tiers,
        false,
        None,
        Some(routed_backbone_layers),
    )
}

pub fn read_deepseek_v4_exl3_manifest_view_checked<'a>(
    view: &crate::plan::checkpoint::CheckpointView,
    backbone: cuteafd_loader_io::RoutedExpertShape,
    headers: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
    tiers: &[usize],
    native_header_checker: Option<Exl3NativeHeaderChecker<'_>>,
) -> Result<V41Exl3Manifest> {
    read_deepseek_v4_exl3_manifest_view_with_role(view, backbone, headers, tiers, false, native_header_checker, None)
}

pub fn read_deepseek_v4_exl3_spark_manifest_view<'a>(
    view: &crate::plan::checkpoint::CheckpointView,
    backbone: cuteafd_loader_io::RoutedExpertShape,
    headers: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
    tiers: &[usize],
) -> Result<V41Exl3Manifest> {
    read_deepseek_v4_exl3_manifest_view_with_role(view, backbone, headers, tiers, true, None, None)
}

pub fn read_deepseek_v4_exl3_spark_manifest_view_checked<'a>(
    view: &crate::plan::checkpoint::CheckpointView,
    backbone: cuteafd_loader_io::RoutedExpertShape,
    headers: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
    tiers: &[usize],
    native_header_checker: Option<Exl3NativeHeaderChecker<'_>>,
) -> Result<V41Exl3Manifest> {
    read_deepseek_v4_exl3_manifest_view_with_role(view, backbone, headers, tiers, true, native_header_checker, None)
}

fn read_deepseek_v4_exl3_manifest_view_with_role<'a>(
    view: &crate::plan::checkpoint::CheckpointView,
    backbone: cuteafd_loader_io::RoutedExpertShape,
    headers: impl IntoIterator<Item = &'a SafetensorsTensorMetadata>,
    tiers: &[usize],
    routed_only: bool,
    native_header_checker: Option<Exl3NativeHeaderChecker<'_>>,
    routed_backbone_layers: Option<&[usize]>,
) -> Result<V41Exl3Manifest> {
    let snapshot = view.snapshot();
    let config = view.config()?;
    let headers = headers.into_iter().collect::<Vec<_>>();
    let mut derived = derive_storage_map(headers.iter().copied())?;
    // MTP starts after every target layer, which can exceed the routed bound
    // (Step-5's last target layer is dense; NemoChonk stores `n_layers`).
    let target_layers = config.get("text_config").unwrap_or(&config)["num_hidden_layers"].as_u64()
        .or_else(|| config.get("n_layers").and_then(Value::as_u64))
        .map_or(backbone.layers, |layers| (layers as usize).max(backbone.layers));
    let source = check_storage_maps_view(view, &config, &mut derived, target_layers, &headers, routed_only)?;
    let compact = &config["quantization_config"];
    cuteafd_loader_io::formats::exl3_contract::check_native_quantization_config(compact)?;
    if let Some(checker) = native_header_checker {
        checker(snapshot, &config, &derived, &headers)?;
    }
    let family = crate::plan::checkpoint::header_policy::detect_family_id(&config);
    let ernie = family == Some("ernie55_flash");
    let nemochonk = family == Some("nemochonk");
    let deepseek_v41 = family == Some("deepseek_v41")
        || config.get("model_type").and_then(Value::as_str) == Some("deepseek_v41");
    // Qwen4 MoE selects its package from the target alone. Native MTP may
    // use that package only if it already covers every stored draft width.
    // DeepSeek-V4.1 decouples backbone decoder tiers from draft (dSpark) tiers
    // so multi-tier backbones (e.g. [25, 3]) and distinct draft tiers (e.g. [3, 4])
    // each select their own 2-tier package family.
    let scope = if config.get("model_type").and_then(Value::as_str) == Some("qwen4_moe") {
        TierScope::Backbone
    } else if deepseek_v41 {
        TierScope::BackboneAndDraft
    } else {
        TierScope::Routed
    };
    let mut manifest = build_deepseek_v4_manifest(
        source,
        &derived,
        backbone,
        tiers,
        ernie,
        nemochonk,
        routed_backbone_layers,
        scope,
    )?;
    let all_tiers: Vec<usize> = manifest.decoder_tiers.iter().copied()
        .chain(manifest.draft_decoder_tiers.iter().flatten().copied())
        .collect::<BTreeSet<_>>().into_iter().collect();
    manifest.fitq_q_units = fitq_q_units(view, &all_tiers)?;
    if let Some(declared) = compact.get("codebook").and_then(Value::as_str) {
        if let Some(codebook) = cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::from_marker(declared) {
            ensure!(
                derived.values().any(|module| module.codebook == codebook),
                "quantization_config.codebook={declared:?} disagrees with the safetensors headers ({})",
                manifest.codebook.marker()
            );
        }
    }
    Ok(manifest)
}

/// Which storage map the snapshot carries, checked against `derived`: a
/// GPTQModel `quantize_config.json` (and its `quantization_config.json`
/// copy), an exllamav3 `quantization_config.json`, or none (the compact
/// `config.json` block alone).
fn check_storage_maps_view(view: &crate::plan::checkpoint::CheckpointView, config: &Value,
    derived: &mut Exl3StorageMap, backbone_layers: usize, headers: &[&SafetensorsTensorMetadata], routed_only: bool)
    -> Result<Exl3StorageSource> {
    let compact = config.get("quantization_config").context("config.json has no quantization_config")?;
    use sha2::{Digest, Sha256};
    let mut source = None;
    let paths = view.quant_names().iter().filter(|name| name.as_str() != "hf_quant_config.json")
        .map(|file| view.snapshot().join(file)).collect::<Vec<_>>();
    let present = paths.iter().collect::<Vec<_>>();
    let first = present.first().map(|path| read_bytes(path, MAX_MANIFEST_BYTES)).transpose()?;
    if let (Some(path), Some(bytes)) = (present.first(), first.as_ref()) {
        view.check_metadata_bytes(path.file_name().unwrap().to_str().context("metadata file name")?, bytes)?;
    }
    if let [left, right] = present.as_slice() {
        ensure!(left.metadata()?.len() == right.metadata()?.len(),
            "quantize_config.json and quantization_config.json differ in size");
        let other = read_bytes(right, MAX_MANIFEST_BYTES)?;
        view.check_metadata_bytes(right.file_name().unwrap().to_str().context("metadata file name")?, &other)?;
        ensure!(Sha256::digest(first.as_ref().unwrap()) == Sha256::digest(&other),
            "quantize_config.json and quantization_config.json differ in SHA256");
    }
    if let Some(path) = present.first() {
        let file = path.file_name().unwrap().to_string_lossy();
        let bytes = first.as_ref().unwrap();
        let mut manifest = if routed_only {
            cuteafd_loader_io::formats::exl3_storage::parse_routed_storage_metadata(path, bytes, derived)?
        } else {
            cuteafd_loader_io::formats::exl3_storage::parse_storage_metadata(path, bytes, Some(derived))?
        };
        normalize_legacy_names(&mut manifest);
        // The map names the FITQ Q codes the headers derive as t2 / t3 widths.
        cuteafd_loader_io::formats::exl3_storage::adopt_declared_codes(derived, &manifest)
            .with_context(|| format!("checking {file}"))?;
        let derived = &*derived;
        let flavor = if manifest.get("checkpoint_format").is_some() {
            if routed_only {
                cuteafd_loader_io::formats::exl3_contract::check_routed_gptqmodel_manifest(compact, &manifest, derived, backbone_layers)
                    .with_context(|| format!("checking {file}"))?;
            } else {
                check_gptqmodel_manifest(compact, &manifest, derived, backbone_layers).with_context(|| format!("checking {file}"))?;
                cuteafd_loader_io::formats::exl3_contract::check_retained_native_tensors(&manifest, derived, headers)
                    .with_context(|| format!("checking {file}"))?;
            }
            Exl3StorageSource::GptqModel
        } else {
            check_exllamav3_manifest(compact, &manifest).with_context(|| format!("checking {file}"))?;
            Exl3StorageSource::Exllamav3
        };
        source.get_or_insert(flavor);
    }
    if routed_only {
        cuteafd_loader_io::formats::exl3_contract::check_routed_header_widths(compact, derived, backbone_layers)?;
    } else {
        check_header_widths(compact, derived, backbone_layers)?;
    }
    match source {
        Some(source) => Ok(source),
        None => {
            check_quantization_config(compact)?;
            cuteafd_loader_io::formats::exl3_storage::check_fitq_format(compact, &*derived).map_err(anyhow::Error::msg)?;
            Ok(Exl3StorageSource::Headers)
        }
    }
}

fn read_bytes(path: &Path, limit: u64) -> Result<Vec<u8>> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let size = file.metadata()?.len();
    ensure!(size <= limit, "{} exceeds metadata size limit", path.display());
    let mut bytes = Vec::with_capacity(usize::try_from(size).context("metadata size exceeds address space")?);
    // Keep the bounded read too: the file may grow after the metadata check.
    file.take(limit + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= limit, "{} exceeds metadata size limit", path.display());
    Ok(bytes)
}


/// Shipping dSpark draft decoder tier pair for DeepSeek-V4.1 (`exl3-v41_dspark-k34-mul1`),
/// covering both uniform K=3 (MAX) and uniform K=4 (MIN) draft stages.
pub const V41_DSPARK_PREFERRED_TIERS: [usize; 2] = [3, 4];

/// Which routed projections select a checkpoint's decoder tiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TierScope {
    /// Target and draft layers: the routed packages run both.
    Routed,
    /// Target layers only: the draft layers' routed experts are not run on the routed
    /// packages, and their residency refuses widths outside the target tiers.
    Backbone,
    /// Target and draft layers select independent routed package families:
    /// `decoder_tiers` from backbone (`!draft`) projections and `draft_decoder_tiers`
    /// from draft (`draft`) projections (DeepSeek-V4.1 dSpark).
    BackboneAndDraft,
}

/// Refuses a routed input rotation the model's family does not run ([`cuteafd_core::ExpertGeometry::wide_routed_inputs`]).
/// Every model runs 128; a wider one needs the `geometry` that names the family, so the refusal states why there is none.
fn check_routed_input(name: &str, rotation: usize, geometry: &Result<cuteafd_core::ExpertGeometry>) -> Result<()> {
    if rotation == 128 { return Ok(()); }
    let geometry = geometry.as_ref().map_err(|error| anyhow::anyhow!("projection {name} states a {rotation}-wide input rotation; \
        the geometry that names the model's widths is unknown: {error:#}"))?;
    let wide = geometry.wide_routed_inputs();
    ensure!(wide.contains(&rotation), "projection {name} states a {rotation}-wide input rotation; \
        the routed experts of {} run {}", geometry.family().unwrap_or("this model"),
        if wide.is_empty() { "128 only".to_owned() } else { format!("128 and {wide:?}") });
    Ok(())
}

fn build_deepseek_v4_manifest(
    storage: Exl3StorageSource,
    derived: &Exl3StorageMap,
    backbone: cuteafd_loader_io::RoutedExpertShape,
    tiers: &[usize],
    ernie: bool,
    nemochonk: bool,
    routed_backbone_layers: Option<&[usize]>,
    scope: TierScope,
) -> Result<V41Exl3Manifest> {
    // Header derivation and optional side-map equality validate every module.
    // Dense core and plain-HF appended MTP belong to coordinator loaders,
    // just as native FP8 MTP tensors do in the original GLM publication.
    let coordinator_mtp = |name: &str| (!ernie && name.starts_with("model.mtp.")) || name.strip_prefix("model.layers.")
        .and_then(|tail| tail.split('.').next()?.parse::<usize>().ok())
        .is_some_and(|layer| layer >= backbone.layers);
    let routed: BTreeMap<&str, &Exl3Module> = derived
        .iter()
        .filter(|(name, _)| is_routed_module(name) && !coordinator_mtp(name))
        .map(|(name, module)| (name.as_str(), module))
        .collect();
    ensure!(!routed.is_empty(), "the checkpoint has no routed EXL3 experts (*.mlp.experts.*.trellis)");
    let language_model = routed.keys().any(|name| name.starts_with("model.language_model.layers."));
    let mtp_layers = language_model && routed.keys().any(|name| name.starts_with("mtp.layers."));
    let gated = backbone.activation.is_gated();
    let naming = if ernie {
        V41Exl3Naming::Ernie55Flash
    } else if nemochonk {
        V41Exl3Naming::NemoChonk
    } else if mtp_layers {
        V41Exl3Naming::HfLanguageModelMtp
    } else if language_model {
        V41Exl3Naming::HfLanguageModel { layers: backbone.layers }
    } else if gated && routed.keys().filter(|name| !name.starts_with("mtp."))
        .all(|name| name.starts_with("model.layers.") && name.contains(".mlp.experts.")) {
        V41Exl3Naming::HfMlp
    } else {
        header_naming(&routed, gated)?
    };
    // Draft stages use a separate MTP prefix or layers past the backbone.
    let stage_of = |name: &str| -> Option<usize> {
        if nemochonk {
            name.strip_prefix("mtp_layers.")?.split('.').next()?.parse().ok()
        } else if mtp_layers {
            name.strip_prefix("mtp.layers.")?.split('.').next()?.parse().ok()
        } else if language_model {
            let layer: usize = name.strip_prefix("model.language_model.layers.")?.split('.').next()?.parse().ok()?;
            layer.checked_sub(backbone.layers)
        } else {
            name.strip_prefix("mtp.")?.split('.').next()?.parse().ok()
        }
    };
    let backbone_layers: Vec<usize> = if let Some(layers) = routed_backbone_layers {
        ensure!(
            layers.iter().all(|&layer| layer < backbone.layers),
            "EXL3 sparse backbone layer exceeds model layer bound {}",
            backbone.layers
        );
        layers.to_vec()
    } else if nemochonk {
        let parsed: BTreeSet<usize> = routed
            .keys()
            .filter_map(|name| name.strip_prefix("layers.")?.split('.').next()?.parse::<usize>().ok())
            .collect();
        ensure!(!parsed.is_empty(), "NemoChonk EXL3 checkpoint has no routed backbone layers");
        ensure!(
            parsed.iter().all(|&layer| layer < backbone.layers),
            "NemoChonk EXL3 backbone sublayer exceeds n_layers {}",
            backbone.layers
        );
        parsed.into_iter().collect()
    } else {
        (backbone.first_layer..backbone.layers).collect()
    };
    let (draft_stages, draft_experts) = if ernie {
        // The checkpoint config fixes both extents. A missing final stage or expert must fail.
        (backbone.draft_stages, backbone.draft_experts)
    } else {
        let stages = routed.keys().filter_map(|name| stage_of(name)).max().map_or(0, |stage| stage + 1);
        let experts = if stages == 0 {
            0
        } else {
            let first_kind = if gated { V41Exl3ProjectionKind::Gate } else { V41Exl3ProjectionKind::Up };
            let sample = naming.projection(true, 0, 0, first_kind)
                .context("missing stage-0 draft projection naming")?;
            let (draft_prefix, draft_tail) = sample.split_once(".experts.0.")
                .context("draft projection naming lacks .experts.0.")?;
            let draft_prefix = format!("{draft_prefix}.experts.");
            let draft_suffix = format!(".{draft_tail}");
            routed.keys().filter(|name| {
                name.strip_prefix(&draft_prefix)
                    .and_then(|rest| rest.strip_suffix(&draft_suffix))
                    .is_some_and(|id| id.parse::<usize>().is_ok())
            }).count()
        };
        (stages, experts)
    };
    let (hidden, intermediate) = (backbone.hidden, backbone.intermediate);
    let geometry = backbone.geometry();
    let mut projections = BTreeMap::new();
    let mut target = BTreeMap::new();
    let mut draft_projections = BTreeMap::new();
    let mut routed_codebook = None;
    let split_draft = scope == TierScope::BackboneAndDraft;
    let track_split = split_draft || scope == TierScope::Backbone;
    let draft_layers: Vec<usize> = (0..draft_stages).collect();
    for (draft, layers, experts) in [
        (false, backbone_layers.as_slice(), backbone.experts),
        (true, draft_layers.as_slice(), draft_experts),
    ] {
        for &layer in layers {
            for expert in 0..experts {
                for &kind in V41Exl3ProjectionKind::for_gated(gated) {
                    let name = naming.projection(draft, layer, expert, kind)
                        .with_context(|| format!("missing {kind:?} projection naming for layer {layer} expert {expert}"))?;
                    let module = routed.get(name.as_str()).with_context(|| format!("missing projection {name}"))?;
                    if ernie {
                        ensure!(module.bits == 4, "ERNIE routed projection {name} must use native EXL3 K4");
                    }
                    let (input, output) = if kind == V41Exl3ProjectionKind::Down {
                        (intermediate, hidden)
                    } else {
                        (hidden, intermediate)
                    };
                    ensure!(
                        (module.input_features, module.output_features) == (input, output),
                        "projection {name} stores {} -> {} features; the model's is {input} -> {output}",
                        module.input_features,
                        module.output_features
                    );
                    let expected_codebook = *routed_codebook.get_or_insert(module.codebook);
                    ensure!(
                        module.codebook == expected_codebook,
                        "projection {name}: mixed EXL3 routed codebooks ({} vs {}) are not supported",
                        expected_codebook.marker(),
                        module.codebook.marker()
                    );
                    ensure!(
                        (2..=6).contains(&module.bits)
                            || (module.bits == cuteafd_loader_io::formats::exl3_storage::EXL3_K2P5
                                && matches!(
                                    module.codebook,
                                    cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Fitq
                                        | cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1
                                ))
                            || (cuteafd_loader_io::formats::exl3_storage::fitq_routed_code(module.bits)
                                && module.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Fitq),
                        "projection {name} is K{}; the expert kernels run K2..K6 (and MUL1 K2.5, FITQ t2p5 and routed FITQ codes)",
                        cuteafd_loader_io::formats::exl3_storage::bits_tag(module.bits)
                    );
                    ensure!(
                        input % 128 == 0 && output % 128 == 0,
                        "projection {name} requires H128-aligned geometry"
                    );
                    ensure!(
                        module.rotation()[0] == 128 || kind != V41Exl3ProjectionKind::Down,
                        "projection {name} states a {}-wide input rotation; the down kernels rotate in 128",
                        module.rotation()[0]
                    );
                    check_routed_input(&name, module.rotation()[0], &geometry)?;
                    let projection = V41Exl3Projection {
                        input_rotation: module.rotation()[0],
                        name: name.clone(),
                        kind,
                        codebook: module.codebook,
                        bits: module.bits,
                        input_features: input,
                        output_features: output,
                    };
                    if track_split {
                        if draft {
                            if split_draft {
                                draft_projections.insert(name.clone(), projection.clone());
                            }
                        } else {
                            target.insert(name.clone(), projection.clone());
                        }
                    }
                    projections.insert(name, projection);
                }
            }
        }
    }
    if let Some(name) = routed.keys().find(|name| !projections.contains_key(**name)) {
        anyhow::bail!(
            "EXL3 manifest includes non-routed or unexpected projections: {name} is not a projection of \
             {} layers x {} experts or {draft_stages} draft stages",
            backbone.layers,
            backbone.experts
        );
    }
    let decoder_tiers = decoder_family_preferring(
        if track_split { &target } else { &projections },
        tiers,
    )?;
    let draft_decoder_tiers = if split_draft && !draft_projections.is_empty() {
        Some(decoder_family_preferring(
            &draft_projections,
            &V41_DSPARK_PREFERRED_TIERS,
        )?)
    } else {
        None
    };
    Ok(V41Exl3Manifest {
        experts: cuteafd_loader_io::RoutedExpertShape { draft_stages, draft_experts, ..backbone },
        naming,
        codebook: routed_codebook.unwrap_or(cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg),
        decoder_tiers,
        draft_decoder_tiers,
        projections,
        storage,
        ling3: None,
        fitq_q_units: BTreeMap::new(),
        resident_bytes: Default::default(),
    })
}

/// The `fp32(unit) / 2` header word of every FITQ Q decoder tier, from the package's own
/// `codes.json` (#802): the unit is data of the encoded weights, so a Q package without it, or
/// without an entry for one of its Q tiers, is refused. Never a built-in default.
fn fitq_q_units(view: &crate::plan::checkpoint::CheckpointView, tiers: &[usize]) -> Result<BTreeMap<usize, u32>> {
    use cuteafd_loader_io::formats::exl3_storage::{bits_tag, fitq_q, fitq_q_unit_factors, FITQ_CODES_JSON};
    let q_tiers = tiers.iter().copied().filter(|&bits| fitq_q(bits)).collect::<Vec<_>>();
    if q_tiers.is_empty() {
        return Ok(BTreeMap::new());
    }
    let path = view.snapshot().join(FITQ_CODES_JSON);
    let bytes = view.fitq_codes().with_context(|| format!(
        "the routed experts store FITQ Q codes, whose units are data of the package: {} is missing",
        path.display()))?;
    let factors = fitq_q_unit_factors(&path.display().to_string(), bytes)?;
    q_tiers.into_iter().map(|bits| {
        let factor = factors.get(&bits).copied().with_context(|| format!(
            "{} has no unit for fitq_{}, a decoder tier of the routed experts", path.display(), bits_tag(bits)))?;
        Ok((bits, factor))
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deepseek_v4_publication_with(
        bits: impl Fn(&str) -> usize,
        mcg: &[usize],
    ) -> (Value, Value, cuteafd_loader_io::RoutedExpertShape, Vec<SafetensorsTensorMetadata>) {
        let shape = cuteafd_loader_io::RoutedExpertShape {
            layers: 2,
            first_layer: 0,
            experts: 3,
            topk: 2,
            hidden: 256,
            intermediate: 384,
            draft_stages: 0,
            draft_experts: 0, activation: cuteafd_core::ExpertActivation::SiluUnclamped,
        };
        let compact = serde_json::json!({
            "bits": 2.0, "checkpoint_format": "exl3", "codebook": "mcg", "desc_act": false,
            "format": "exl3", "group_size": -1, "lm_head": false, "meta": {"fallback": null},
            "method": "exl3", "out_scales": "auto", "pack_dtype": "int32", "quant_method": "exl3",
            "module_include": ["^model\\.layers\\.\\d+\\.mlp\\.experts\\.\\d+\\.(?:gate_proj|up_proj|down_proj)$"],
        });
        let header = |name: String, dtype: DType, shape: Vec<usize>, width: u64| SafetensorsTensorMetadata {
            byte_length: width * shape.iter().product::<usize>() as u64,
            name,
            dtype,
            shape,
            byte_offset: 0,
        };
        let mut storage = serde_json::Map::new();
        let mut headers = vec![header("model.norm.weight".into(), DType::Bf16, vec![256], 2)];
        for (draft, layers) in [(false, 2), (true, 1)] {
            for layer in 0..layers {
                for expert in 0..3 {
                    for kind in [V41Exl3ProjectionKind::Gate, V41Exl3ProjectionKind::Up, V41Exl3ProjectionKind::Down] {
                        let name = V41Exl3Naming::HfMlp.projection(draft, layer, expert, kind).unwrap();
                        let k = bits(&name);
                        let (input, output) = if kind == V41Exl3ProjectionKind::Down { (384, 256) } else { (256, 384) };
                        let tensors = serde_json::json!({
                            format!("{name}.trellis"): {"shape": [input / 16, output / 16,
                                cuteafd_loader_io::formats::exl3_storage::trellis_width(k)], "torch_dtype": "int16"},
                            format!("{name}.suh"): {"shape": [input], "torch_dtype": "float16"},
                            format!("{name}.svh"): {"shape": [output], "torch_dtype": "float16"},
                            format!("{name}.mcg"): {"shape": [], "torch_dtype": "int32"},
                        });
                        storage.insert(name.clone(), serde_json::json!({
                            "bits_per_weight": k, "mcg_multiplier": 3417055213u64,
                            "quant_format": "exl3", "stored_tensors": tensors,
                        }));
                        headers.extend([
                            header(format!("{name}.trellis"), DType::I16,
                                vec![input / 16, output / 16, cuteafd_loader_io::formats::exl3_storage::trellis_width(k)], 2),
                            header(format!("{name}.suh"), DType::F16, vec![input], 2),
                            header(format!("{name}.svh"), DType::F16, vec![output], 2),
                            header(format!("{name}.mcg"), DType::I32, mcg.to_vec(), 4),
                        ]);
                    }
                }
            }
        }
        let mut manifest = compact.clone();
        manifest["tensor_storage"] = Value::Object(storage);
        (serde_json::json!({"quantization_config": compact}), manifest, shape, headers)
    }

    fn deepseek_v4_publication() -> (Value, Value, cuteafd_loader_io::RoutedExpertShape, Vec<SafetensorsTensorMetadata>) {
        deepseek_v4_publication_with(|_| 2, &[])
    }

    /// Reads the manifest of a snapshot holding `config` and `maps` (file name, contents).
    fn read_publication(
        config: &Value,
        maps: &[(&str, &Value)],
        shape: cuteafd_loader_io::RoutedExpertShape,
        headers: &[SafetensorsTensorMetadata],
        tiers: &[usize],
    ) -> Result<V41Exl3Manifest> {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(config).unwrap()).unwrap();
        for (file, map) in maps {
            std::fs::write(dir.path().join(file), serde_json::to_vec(map).unwrap()).unwrap();
        }
        read_deepseek_v4_exl3_manifest(dir.path(), shape, headers, tiers)
    }

    #[test]
    fn duplicate_side_maps_match_bytes_before_one_parse() -> Result<()> {
        let (config, manifest, shape, headers) = deepseek_v4_publication();
        read_publication(&config, &[("quantize_config.json", &manifest),
            ("quantization_config.json", &manifest)], shape, &headers, &[])?;
        let mut different = manifest.clone();
        different["unused"] = serde_json::json!(1);
        let error = read_publication(&config, &[("quantize_config.json", &manifest),
            ("quantization_config.json", &different)], shape, &headers, &[]).unwrap_err();
        assert!(format!("{error:#}").contains("differ in size"));
        Ok(())
    }

    #[test]
    fn publication_manifest_over_64_mib_remains_bounded() -> Result<()> {
        use std::io::Write;

        let (config, manifest, shape, headers) = deepseek_v4_publication();
        let dir = tempfile::tempdir()?;
        std::fs::write(dir.path().join("config.json"), serde_json::to_vec(&config)?)?;
        let path = dir.path().join("quantize_config.json");
        let mut file = File::create(&path)?;
        serde_json::to_writer(&mut file, &manifest)?;
        let padding = [b' '; 1024 * 1024];
        for _ in 0..65 {
            file.write_all(&padding)?;
        }
        drop(file);
        assert!(path.metadata()?.len() > 64 * 1024 * 1024);
        let parsed = read_deepseek_v4_exl3_manifest(dir.path(), shape, &headers, &[])?;
        assert_eq!(parsed.projections.len(), headers.len() / 4);
        assert!(read_json(&path, MAX_MANIFEST_BYTES)?["tensor_storage"].is_object());

        // A sparse oversized file exercises the ceiling without allocating its payload.
        File::options().write(true).open(&path)?.set_len(MAX_MANIFEST_BYTES + 1)?;
        let error = read_bytes(&path, MAX_MANIFEST_BYTES).unwrap_err();
        assert!(error.to_string().contains("exceeds metadata size limit"));
        assert!(read_json(&path, MAX_MANIFEST_BYTES)
            .unwrap_err().to_string().contains("exceeds metadata size limit"));
        Ok(())
    }

    #[test]
    fn publication_without_pack_hint_uses_native_header_stems_and_storage() -> Result<()> {
        let (_, mut manifest, mut shape, headers) = deepseek_v4_publication();
        shape.draft_stages = 0;
        shape.draft_experts = 0;
        manifest.as_object_mut().unwrap().remove("pack_dtype");
        let config = serde_json::json!({"quantization_config": {
            "bits": 2.0, "checkpoint_format": "exl3", "format": "exl3", "quant_method": "exl3"}});
        let rename = |name: &str| name.replacen("model.layers", "language_model.model.layers", 1)
            .replace(".mlp.experts.", ".block_sparse_moe.experts.")
            .replace(".gate_proj", ".w1").replace(".up_proj", ".w3").replace(".down_proj", ".w2");
        let headers = headers.into_iter().filter(|t| t.name.starts_with("model.layers.")).map(|mut t| {
            t.name = rename(&t.name); t
        }).collect::<Vec<_>>();
        let storage = manifest["tensor_storage"].as_object().unwrap().iter()
            .filter(|(name, _)| name.starts_with("model.layers.")).map(|(name, entry)| {
                let mut entry = entry.clone();
                entry["stored_tensors"] = Value::Object(entry["stored_tensors"].as_object().unwrap().iter()
                    .map(|(name, tensor)| (rename(name), tensor.clone())).collect());
                (rename(name), entry)
            }).collect();
        manifest["tensor_storage"] = Value::Object(storage);
        manifest["module_include"] = serde_json::json!([
            r"language_model\.model\.layers\.[0-9]+\.block_sparse_moe\.experts\.[0-9]+\.w[123]$"]);
        let parsed = read_publication(&config, &[("quantize_config.json", &manifest)], shape, &headers, &[2, 3])?;
        assert_eq!(parsed.naming, V41Exl3Naming::HeaderDerived {
            prefix: "language_model.model.layers".into(), module: "block_sparse_moe".into(),
            stems: ["w1", "w3", "w2"].map(str::to_owned) });
        for (stem, kind) in [("w1", V41Exl3ProjectionKind::Gate), ("w3", V41Exl3ProjectionKind::Up),
            ("w2", V41Exl3ProjectionKind::Down)] {
            let name = format!("language_model.model.layers.1.block_sparse_moe.experts.2.{stem}");
            assert_eq!(parsed.projections[&name].kind, kind);
        }
        let plan = parsed.residency(crate::V41Exl3Layer::Backbone(1), 2, 1)?;
        assert_eq!(plan.loads[0].tensor, "language_model.model.layers.1.block_sparse_moe.experts.0.w1.trellis");
        for hint in [Value::from("int16"), Value::Null] {
            let mut wrong = manifest.clone();
            wrong["pack_dtype"] = hint;
            assert!(read_publication(&config, &[("quantize_config.json", &wrong)], shape, &headers, &[]).is_err());
        }
        let mut wrong_headers = headers.clone();
        let trellis = wrong_headers.iter_mut().find(|t| t.name.ends_with(".trellis")).unwrap();
        trellis.dtype = DType::I32;
        trellis.byte_length *= 2;
        let error = format!("{:#}", read_publication(&config, &[("quantize_config.json", &manifest)],
            shape, &wrong_headers, &[]).unwrap_err());
        assert!(error.contains("expected i16"), "{error}");
        let mut mixed = headers;
        for tensor in &mut mixed {
            tensor.name = tensor.name.replace(".experts.0.w3.", ".experts.0.up_proj.");
        }
        let error = format!("{:#}", read_publication(&config, &[], shape, &mixed, &[]).unwrap_err());
        assert!(error.contains("unsupported or mixed projection stems"), "{error}");
        Ok(())
    }

    #[test]
    fn arbitrary_header_wrappers_and_expert_modules_drive_residency() -> Result<()> {
        let (_, _, shape, headers) = deepseek_v4_publication();
        let config = serde_json::json!({"quantization_config": {"quant_method": "exl3", "version": "0.0.43",
            "bits": 2, "head_bits": 16, "codebook": "mcg", "scope": "routed_experts_only"}});
        for prefix in ["language_model.model.layers", "custom.wrapper.decoder.layers"] {
            let headers = headers.iter().filter(|tensor| tensor.name.starts_with("model.layers.")).cloned()
                .map(|mut tensor| {
                    tensor.name = tensor.name.replacen("model.layers", prefix, 1)
                        .replace(".mlp.experts.", ".block_sparse_moe.experts.");
                    tensor
                }).collect::<Vec<_>>();
            let parsed = read_publication(&config, &[], shape, &headers, &[2, 3])?;
            assert_eq!(parsed.naming, V41Exl3Naming::HeaderDerived {
                prefix: prefix.into(), module: "block_sparse_moe".into(),
                stems: ["gate_proj", "up_proj", "down_proj"].map(str::to_owned) });
            assert_eq!(parsed.experts.draft_stages, 0);
            assert_eq!(parsed.projections.len(), 2 * 3 * 3);
            let plan = parsed.residency(crate::V41Exl3Layer::Backbone(1), 2, 1)?;
            assert_eq!(plan.loads[0].tensor,
                format!("{prefix}.1.block_sparse_moe.experts.0.gate_proj.trellis"));
            let mut mixed = headers;
            mixed[0].name = mixed[0].name.replacen(prefix, "different.layers", 1);
            assert!(read_publication(&config, &[], shape, &mixed, &[2, 3]).is_err());
        }
        Ok(())
    }

    #[test]
    fn mixed_core_k6_and_routed_k2_preserve_catalog_and_side_map_checks() -> Result<()> {
        for kimi in [false, true] {
            let (config, mut manifest, shape, mut headers) = deepseek_v4_publication();
            let rename = |name: &str| if kimi {
                name.replace("model.layers.", "language_model.model.layers.")
                    .replace(".mlp.experts.", ".block_sparse_moe.experts.")
            } else { name.into() };
            if kimi {
                headers.retain(|tensor| !tensor.name.starts_with("mtp."));
                for tensor in &mut headers { tensor.name = rename(&tensor.name); }
                let entries = manifest["tensor_storage"].as_object().unwrap().iter()
                    .filter(|(name, _)| !name.starts_with("mtp.")).map(|(name, entry)| {
                    let mut entry = entry.clone();
                    entry["stored_tensors"] = serde_json::Value::Object(entry["stored_tensors"].as_object().unwrap()
                        .iter().map(|(name, tensor)| (rename(name), tensor.clone())).collect());
                    (rename(name), entry)
                }).collect();
                manifest["tensor_storage"] = serde_json::Value::Object(entries);
            }
            let core = if kimi { "language_model.model.layers.0.self_attn.q_proj" }
                else { "model.layers.0.self_attn.q_a_proj" };
            let mut stored = serde_json::Map::new();
            for (suffix, dtype, label, dims, width) in [
                ("trellis", DType::I16, "int16", vec![16, 24, 96], 2),
                ("suh", DType::F16, "float16", vec![256], 2),
                ("svh", DType::F16, "float16", vec![384], 2),
                ("mcg", DType::I32, "int32", vec![], 4),
            ] {
                let name = format!("{core}.{suffix}");
                stored.insert(name.clone(), serde_json::json!({"torch_dtype":label,"shape":dims}));
                headers.push(SafetensorsTensorMetadata { name, dtype, byte_offset: 0,
                    byte_length: width * dims.iter().product::<usize>() as u64, shape: dims });
            }
            manifest["tensor_storage"][core] = serde_json::json!({"bits_per_weight":6,
                "mcg_multiplier":3417055213u64,"quant_format":"exl3","stored_tensors":stored});
            let catalog = read_publication(&config, &[("quantize_config.json", &manifest)], shape, &headers, &[2,3])?;
            assert_eq!(catalog.projections.len(), if kimi { 18 } else { 27 });
            assert!(!catalog.projections.contains_key(core));
            assert_eq!(catalog.decoder_tiers(), &[2,3]);
            let mut mismatch = manifest.clone();
            mismatch["tensor_storage"][core]["bits_per_weight"] = serde_json::json!(5);
            let error = read_publication(&config, &[("quantize_config.json", &mismatch)], shape, &headers, &[]).unwrap_err();
            assert!(format!("{error:#}").contains(core));
            let mut incomplete = headers.clone();
            incomplete.retain(|tensor| tensor.name != format!("{core}.svh"));
            assert!(read_publication(&config, &[("quantize_config.json", &manifest)], shape, &incomplete, &[]).is_err());
        }
        Ok(())
    }

    #[test]
    fn glm_mixed_core_head_and_mtp_catalog_needs_no_side_file() -> Result<()> {
        let (mut config, mut manifest, shape, mut headers) = deepseek_v4_publication_with(|_| 4, &[]);
        manifest = serde_json::from_str(&serde_json::to_string(&manifest)?
            .replace("mtp.0.", "model.layers.2."))?;
        for header in &mut headers {
            if let Some(tail) = header.name.strip_prefix("mtp.0.") {
                header.name = format!("model.layers.2.{tail}");
            }
        }
        let compact = serde_json::json!({"quant_method":"exl3", "bits":4.0, "core_bits":6.0,
            "head_bits":6.0, "mtp_bits":4.0, "checkpoint_format":"exl3", "format":"exl3",
            "per_module_metadata":"quantize_config.json:tensor_storage"});
        config["quantization_config"] = compact.clone();
        manifest.as_object_mut().unwrap().extend(compact.as_object().unwrap().clone());
        manifest["lm_head"] = Value::from(true);
        manifest["sym"] = Value::from(true);
        manifest["calibration"] = serde_json::json!({"samples":1426,"tokens":1097737});
        for (stem, bits, n, k) in [("model.layers.0.self_attn.q_a_proj",6,256,256),
            ("model.layers.0.self_attn.kv_a_proj_with_mqa",6,640,256),
            ("model.layers.2.self_attn.q_a_proj",4,256,256), ("model.layers.2.eh_proj",4,256,512),
            ("lm_head",6,512,256)] {
            let mut stored = serde_json::Map::new();
            for (suffix,dtype,label,dims,width) in [
                ("trellis",DType::I16,"int16",vec![k/16,n/16,16*bits],2),
                ("suh",DType::F16,"float16",vec![k],2),
                ("svh",DType::F16,"float16",vec![n],2),
                ("mcg",DType::I32,"int32",vec![1],4)] {
                let name=format!("{stem}.{suffix}");
                stored.insert(name.clone(),serde_json::json!({"torch_dtype":label,"shape":dims}));
                headers.push(SafetensorsTensorMetadata {name,dtype,byte_offset:0,
                    byte_length:width*dims.iter().product::<usize>() as u64,shape:dims});
            }
            manifest["tensor_storage"][stem]=serde_json::json!({"bits_per_weight":bits,
                "mcg_multiplier":3417055213u64,"quant_format":"exl3","stored_tensors":stored});
        }
        let mapped=read_publication(&config,&[("quantize_config.json",&manifest)],shape,&headers,&[3,4])?;
        let native=read_publication(&config,&[],shape,&headers,&[3,4])?;
        assert_eq!(mapped.projections,native.projections);
        assert_eq!(mapped.experts,native.experts);
        assert_eq!(native.storage,Exl3StorageSource::Headers);
        assert_eq!(native.naming, V41Exl3Naming::HfMlp);
        assert_eq!((native.experts.draft_stages, native.experts.draft_experts), (0, 0));
        assert!(native.residency(crate::V41Exl3Layer::Dspark(0), 1, 0).is_err());
        assert!(!native.projections.keys().any(|name| name.starts_with("model.layers.2.")));
        assert_eq!(native.projections.len(),18);
        assert!(native.projections.values().all(|p|p.bits==4));
        let mut wrong=manifest.clone();
        wrong["tensor_storage"]["lm_head"]["bits_per_weight"]=Value::from(4);
        assert!(read_publication(&config,&[("quantize_config.json",&wrong)],shape,&headers,&[]).is_err());
        let mut wrong=config;
        wrong["quantization_config"]["mtp_bits"]=Value::from(6);
        let error=read_publication(&wrong,&[],shape,&headers,&[]).unwrap_err();
        assert!(format!("{error:#}").contains("mtp_bits=6"));
        Ok(())
    }

    #[test]
    fn routed_mixed_codebooks_are_rejected_and_uniform_mul1_is_accepted() {
        let (mut config, _, shape, mut headers) = deepseek_v4_publication();
        let marker = headers.iter_mut().find(|tensor| tensor.name.ends_with(".mcg")).unwrap();
        let stem = marker.name.strip_suffix(".mcg").unwrap().to_owned();
        marker.name = format!("{stem}.mul1");
        let error = read_publication(&config, &[], shape, &headers, &[]).unwrap_err();
        let text = format!("{error:#}");
        assert!(text.contains("mixed EXL3 routed codebooks"), "{text}");

        for tensor in &mut headers {
            if let Some(stem) = tensor.name.strip_suffix(".mcg") {
                tensor.name = format!("{stem}.mul1");
            }
        }
        if config["quantization_config"].get("codebook").is_some() {
            config["quantization_config"]["codebook"] = Value::from("mul1");
        }
        let parsed = read_publication(&config, &[], shape, &headers, &[]).unwrap();
        assert_eq!(parsed.codebook(), cuteafd_loader_io::Exl3Codebook::Mul1);
        assert_eq!(parsed.package_name("dsv4p"), "exl3-dsv4p-k23-mul1");
    }

    #[test]
    fn deepseek_v4_publication_reads_hf_named_experts_and_drafts() {
        let (config, manifest, shape, headers) = deepseek_v4_publication();
        let parsed = read_publication(&config, &[("quantize_config.json", &manifest)], shape, &headers, &[]).unwrap();
        assert_eq!(parsed.storage, Exl3StorageSource::GptqModel);
        assert_eq!(parsed.naming, V41Exl3Naming::HfMlp);
        assert_eq!(parsed.experts.draft_stages, 1);
        assert_eq!(parsed.experts.draft_experts, 3);
        assert_eq!(parsed.projections.len(), (2 + 1) * 3 * 3);
        assert_eq!(parsed.decoder_tiers(), &[2, 3]);
        let down = &parsed.projections["model.layers.1.mlp.experts.2.down_proj"];
        assert_eq!(down.trellis_shape(), [24, 16, 32]);
        assert_eq!(down.intermediate_partition(2, 1).unwrap(), 256..384);
        let plan = parsed
            .residency(crate::V41Exl3Layer::Backbone(1), 2, 0)
            .unwrap();
        assert_eq!((plan.experts, plan.intermediate, plan.intermediate_start), (3, 256, 0));
        assert_eq!(plan.loads[0].tensor, "model.layers.1.mlp.experts.0.gate_proj.trellis");
        let stage = parsed.residency(crate::V41Exl3Layer::Backbone(2), 2, 0).unwrap();
        let split_draft = parsed.residency(crate::V41Exl3Layer::Dspark(0), 2, 0).unwrap();
        assert_eq!(serde_json::to_value(&stage.loads).unwrap(),
            serde_json::to_value(&split_draft.loads).unwrap());
        assert!(parsed.residency(crate::V41Exl3Layer::Backbone(3), 2, 0).is_err());
        let draft = parsed.residency(crate::V41Exl3Layer::Dspark(0), 1, 0).unwrap();
        assert_eq!(draft.loads[0].tensor, "mtp.0.mlp.experts.0.gate_proj.trellis");
    }

    /// Standard exllamav3 output: the compact block alone, `[1]` markers, and
    /// the same manifest as the GPTQModel publication of the same tensors.
    #[test]
    fn standard_exllamav3_checkpoint_derives_its_storage_map() {
        let (gptq_config, gptq_map, shape, scalar) = deepseek_v4_publication();
        let (_, _, _, vector) = deepseek_v4_publication_with(|_| 2, &[1]);
        let config = serde_json::json!({"quantization_config": {"quant_method": "exl3", "version": "0.0.43",
            "bits": 2, "head_bits": 16, "codebook": "mcg", "scope": "routed_experts_only"}});
        let standard = read_publication(&config, &[], shape, &vector, &[]).unwrap();
        let mapped = read_publication(&gptq_config, &[("quantize_config.json", &gptq_map)], shape, &scalar, &[]).unwrap();
        assert_eq!(standard.storage, Exl3StorageSource::Headers);
        assert_eq!(standard.projections, mapped.projections);
        assert_eq!((standard.experts, &standard.naming), (mapped.experts, &mapped.naming));
        assert_eq!(standard.decoder_tiers(), mapped.decoder_tiers());
        let mcg = vector.iter().find(|t| t.name.ends_with(".mcg")).unwrap();
        standard.projections[mcg.name.rsplit_once('.').unwrap().0].validate_tensor(mcg).unwrap();
        // exllamav3's own map (config block + tensor_storage) agrees too.
        let mut exllamav3 = config["quantization_config"].clone();
        let mut storage = gptq_map["tensor_storage"].clone();
        for entry in storage.as_object_mut().unwrap().values_mut() {
            for tensor in entry["stored_tensors"].as_object_mut().unwrap().values_mut() {
                let dtype = format!("torch.{}", tensor["torch_dtype"].as_str().unwrap());
                *tensor = serde_json::json!({"dtype": dtype, "shape": tensor["shape"]});
            }
            for (name, tensor) in entry["stored_tensors"].as_object_mut().unwrap() {
                if name.ends_with(".mcg") {
                    tensor["shape"] = serde_json::json!([1]);
                }
            }
        }
        exllamav3["tensor_storage"] = storage;
        let read = read_publication(&config, &[("quantization_config.json", &exllamav3)], shape, &vector, &[]).unwrap();
        assert_eq!((read.storage, read.projections.len()), (Exl3StorageSource::Exllamav3, 27));
        // ... but not when its block drifts from config.json.
        let mut drift = exllamav3.clone();
        drift["bits"] = serde_json::json!(3);
        let error = read_publication(&config, &[("quantization_config.json", &drift)], shape, &vector, &[]);
        assert!(format!("{:#}", error.unwrap_err()).contains("disagree at bits"));
        // Uniform K2 runs on the K2/K3 family; a family preference that
        // covers it (an empty upper or lower tier) wins.
        assert_eq!(read_publication(&config, &[], shape, &vector, &[2, 3]).unwrap().decoder_tiers(), &[2, 3]);
        let (_, _, _, k3) = deepseek_v4_publication_with(|_| 3, &[1]);
        assert_eq!(read_publication(&config, &[], shape, &k3, &[]).unwrap().decoder_tiers(), &[3, 4]);
        assert_eq!(read_publication(&config, &[], shape, &k3, &[2, 3]).unwrap().decoder_tiers(), &[2, 3]);
        let (_, _, _, mixed) = deepseek_v4_publication_with(|name| if name.contains("down") { 4 } else { 3 }, &[1]);
        assert_eq!(read_publication(&config, &[], shape, &mixed, &[2, 3]).unwrap().decoder_tiers(), &[3, 4]);
    }

    /// The FITQ headers of `headers`: each `.mcg` becomes `.fitq` (holding the
    /// width) and every projection gains `fitq_srow` F16 `[output_features]`.
    pub fn fitq_headers(headers: &[SafetensorsTensorMetadata]) -> Vec<SafetensorsTensorMetadata> {
        headers.iter().flat_map(|h| {
            let mut out = vec![h.clone()];
            if let Some(stem) = h.name.strip_suffix(".mcg") { out[0].name = format!("{stem}.fitq"); }
            if let Some(stem) = h.name.strip_suffix(".svh") {
                out.push(SafetensorsTensorMetadata { name: format!("{stem}.fitq_srow"), ..h.clone() });
            }
            out
        }).collect()
    }

    /// A wide input rotation states its width in the sign shapes of both records: the tensor contract of such a
    /// projection takes neither flat `suh` nor flat `svh`; a 128-wide one takes both spellings of 128.
    #[test]
    fn wide_projections_take_no_flat_sign_record() {
        let (_, _, _, headers) = deepseek_v4_publication_with(|_| 4, &[]);
        let header = |suffix: &str, shape: &[usize]| {
            let mut tensor = fitq_headers(&headers).into_iter().find(|h| h.name.ends_with(&format!("gate_proj.{suffix}"))).unwrap();
            (tensor.shape, tensor.byte_length) = (shape.to_vec(), 2 * shape.iter().product::<usize>() as u64);
            tensor
        };
        let name = header("suh", &[256]).name.trim_end_matches(".suh").to_owned();
        let flat = V41Exl3Projection { name, kind: V41Exl3ProjectionKind::Gate, input_features: 256, output_features: 384,
            bits: 4, input_rotation: 128, codebook: cuteafd_loader_io::Exl3Codebook::Fitq };
        let wide = V41Exl3Projection { input_rotation: 256, ..flat.clone() };
        for (suffix, shape, takes) in [("suh", &[256][..], [true, false]), ("svh", &[384], [true, false]),
            ("suh", &[1, 256], [false, true]), ("suh", &[2, 128], [true, false]), ("svh", &[3, 128], [true, true])] {
            let tensor = header(suffix, shape);
            assert_eq!([flat.validate_tensor(&tensor).is_ok(), wide.validate_tensor(&tensor).is_ok()], takes, "{suffix} {shape:?}");
        }
    }

    /// Only the families that name a wide routed input take one, each its own widths; the refusal names the family.
    #[test]
    fn wide_routed_inputs_are_refused_by_family_name() {
        use cuteafd_core::ExpertGeometry as G;
        assert_eq!((G::QWEN4_MOE.wide_routed_inputs(), G::GLM5_FLASH.wide_routed_inputs()), (&[2048][..], &[4096][..]));
        for (family, _) in G::FAMILIES {
            for &width in family.wide_routed_inputs() {
                assert!(width.is_power_of_two() && width > 128 && family.hidden as usize % width == 0, "{family:?}");
            }
        }
        check_routed_input("m.up_proj", 2048, &Ok(G::QWEN4_MOE)).unwrap();
        for (family, _) in G::FAMILIES { check_routed_input("m.up_proj", 128, &Ok(family)).unwrap(); }
        let unnamed = G { hidden: 2176, ..G::QWEN4_MOE };
        for (width, family, reason) in [(1024, G::QWEN4_MOE, "qwen4moe run 128 and [2048]"), (2048, G::GLM5_FLASH, "glmf run 128 and [4096]"),
            (4096, G::MIMO_V26_PRO, "mimop run 128 only"), (2048, G::HY4_FLASH, "hy4f run 128 only"), (2048, unnamed, "this model run 128 only")] {
            let error = check_routed_input("m.up_proj", width, &Ok(family)).unwrap_err().to_string();
            assert!(error.contains("m.up_proj") && error.contains(reason), "{error}");
        }
    }

    /// A wide input of a model whose extents give no geometry is refused with the geometry's own error; the same
    /// model in 128 still reads, since only a wide input asks for the family.
    #[test]
    fn a_wide_routed_input_without_a_geometry_is_refused_with_its_error() {
        use cuteafd_loader_io::formats::exl3_storage::{FITQ_FORMAT_KEY, FITQ_FORMAT_ROTATION};
        let config = serde_json::json!({"quantization_config": {"quant_method": "exl3", "version": "0.0.43", "bits": 4,
            "head_bits": 16, "codebook": "fitq", "scope": "routed_experts_only", (FITQ_FORMAT_KEY): FITQ_FORMAT_ROTATION}});
        let (_, _, shape, headers) = deepseek_v4_publication_with(|_| 4, &[1]);
        let overflow = cuteafd_loader_io::RoutedExpertShape { topk: 1 << 32, ..shape };
        let read = |shape, width: usize| {
            let mut headers = fitq_headers(&headers);
            for header in &mut headers {
                let Some((stem, suffix @ ("suh" | "svh"))) = header.name.rsplit_once('.') else { continue };
                let rotation = if suffix == "svh" || stem.ends_with("down_proj") { 128 } else { width };
                header.shape = vec![header.shape[0] / rotation, rotation];
            }
            read_publication(&config, &[], shape, &headers, &[4, 6]).map_err(|error| format!("{error:#}"))
        };
        read(overflow, 128).unwrap();
        let error = read(overflow, 256).unwrap_err();
        assert!(error.contains("256-wide input rotation") && error.contains("routed expert extent overflow"), "{error}");
        let error = read(shape, 256).unwrap_err();
        assert!(error.contains("256-wide input rotation") && error.contains("this model run 128 only"), "{error}");
    }

    /// FITQ routed experts load their row scales and always resolve the (4,6)
    /// decoder pair, whatever the family's preferred MCG/MUL1 pair is.
    #[test]
    fn fitq_routed_experts_resolve_k46_and_validate_row_scales() {
        let config = serde_json::json!({"quantization_config": {"quant_method": "exl3", "version": "0.0.43",
            "bits": 4, "head_bits": 16, "codebook": "fitq", "scope": "routed_experts_only"}});
        for (bits, preferred) in [(4, &[3, 4][..]), (6, &[3, 4]), (4, &[4, 5]), (6, &[5, 6]), (4, &[])] {
            let (_, _, shape, mcg) = deepseek_v4_publication_with(|_| bits, &[]);
            let parsed = read_publication(&config, &[], shape, &fitq_headers(&mcg), preferred).unwrap();
            assert_eq!(parsed.codebook(), cuteafd_loader_io::Exl3Codebook::Fitq);
            assert_eq!(parsed.decoder_tiers(), &[4, 6], "K{bits} preferring {preferred:?}");
            assert_eq!(parsed.package_name("glmf"), "exl3-glmf-k46-fitq");
        }
        let (_, _, shape, mcg) = deepseek_v4_publication_with(|name| if name.contains("down") { 6 } else { 4 }, &[]);
        let headers = fitq_headers(&mcg);
        let parsed = read_publication(&config, &[], shape, &headers, &[3, 4]).unwrap();
        assert_eq!(parsed.decoder_tiers(), &[4, 6]);
        for tensor in headers.iter().filter(|h| h.name.contains(".experts.")) {
            parsed.projections[tensor.name.rsplit_once('.').unwrap().0].validate_tensor(tensor).unwrap();
        }
        let srow = headers.iter().find(|h| h.name.ends_with("down_proj.fitq_srow")).unwrap();
        let down = &parsed.projections[srow.name.rsplit_once('.').unwrap().0];
        assert_eq!((srow.shape.as_slice(), srow.byte_length), (&[down.output_features][..], 2 * down.output_features as u64));
        // A wrong-length row scale and a row scale on an MCG projection both fail.
        let mut short = srow.clone();
        short.shape = vec![down.output_features / 2];
        short.byte_length /= 2;
        assert!(down.validate_tensor(&short).is_err());
        let mcg_down = V41Exl3Projection { codebook: cuteafd_loader_io::Exl3Codebook::Mcg, ..down.clone() };
        assert!(mcg_down.validate_tensor(srow).is_err());
        // FITQ widths outside t2/t3 and t4/t6 never form a routed decoder family.
        let mut k5 = parsed.projections.clone();
        k5.values_mut().next().unwrap().bits = 5;
        assert!(decoder_family(&k5).unwrap_err().to_string().contains("FITQ"));
        let (_, _, shape, k3) = deepseek_v4_publication_with(|_| 4, &[]);
        let mut k3 = fitq_headers(&k3);
        let wide = k3.iter().position(|h| h.name.ends_with("down_proj.trellis")).unwrap();
        k3[wide].shape[2] = 16 * 3;
        k3[wide].byte_length = k3[wide].byte_length / 4 * 3;
        assert!(read_publication(&config, &[], shape, &k3, &[3, 4]).is_err());
    }

    /// FITQ SyAv routed experts (t2/t3, #619) resolve the (2,3) decoder pair whatever the
    /// family's preferred pair; K2 and K3 share it, and SyAv beside split widths is refused.
    #[test]
    fn fitq_syav_routed_experts_resolve_k23_and_refuse_split_mixes() {
        let config = serde_json::json!({"quantization_config": {"quant_method": "exl3", "version": "0.0.43",
            "bits": 2, "head_bits": 16, "codebook": "fitq", "scope": "routed_experts_only"}});
        for (bits, preferred) in [(2, &[4, 5][..]), (3, &[4, 5]), (2, &[2, 3]), (3, &[])] {
            let (_, _, shape, mcg) = deepseek_v4_publication_with(|_| bits, &[]);
            let headers = fitq_headers(&mcg);
            let parsed = read_publication(&config, &[], shape, &headers, preferred).unwrap();
            assert_eq!((parsed.codebook(), parsed.decoder_tiers()), (cuteafd_loader_io::Exl3Codebook::Fitq, &[2, 3][..]),
                "K{bits} preferring {preferred:?}");
            assert_eq!(parsed.package_name("qwen4moe"), "exl3-qwen4moe-k23-fitq");
            for tensor in headers.iter().filter(|h| h.name.contains(".experts.")) {
                parsed.projections[tensor.name.rsplit_once('.').unwrap().0].validate_tensor(tensor).unwrap();
            }
        }
        let (_, _, shape, mixed) = deepseek_v4_publication_with(|name| if name.contains("down") { 3 } else { 2 }, &[]);
        assert_eq!(read_publication(&config, &[], shape, &fitq_headers(&mixed), &[4, 5]).unwrap().decoder_tiers(), &[2, 3]);
        for split in [4, 6] {
            let (_, _, shape, mixed) = deepseek_v4_publication_with(
                |name| if name.contains("down") { split } else { 2 }, &[]);
            let error = format!("{:#}", read_publication(&config, &[], shape, &fitq_headers(&mixed), &[]).unwrap_err());
            assert!(error.contains("mix SyAv (t2/t2p5/t3) and split (t4/t6) widths"), "K{split}: {error}");
        }
    }

    /// FITQ t2p5 routed experts (#631) resolve the (t2p5, t3) decoder pair [25, 3] alone or
    /// beside t3, whatever the family's preferred pair, and name `exl3-<family>-k2p53-fitq`.
    /// Their 40-int16 tiles validate at 80 bytes; t2 beside t2p5 and t2p5 beside a split
    /// width are refused.
    #[test]
    fn fitq_t2p5_routed_experts_resolve_k2p53_and_refuse_t2_and_split_mixes() {
        use cuteafd_loader_io::formats::exl3_storage::{FITQ_SYAV_T2P5_TIERS, FITQ_T2P5};
        let config = serde_json::json!({"quantization_config": {"quant_method": "exl3", "version": "0.0.43",
            "bits": 2.5, "head_bits": 16, "codebook": "fitq", "scope": "routed_experts_only"}});
        let t2p5_down = |name: &str| if name.contains("down") { 3 } else { FITQ_T2P5 };
        let uniform = |_: &str| FITQ_T2P5;
        for (widths, preferred) in [(&uniform as &dyn Fn(&str) -> usize, &[4, 5][..]), (&uniform, &[2, 3]),
            (&uniform, &[]), (&t2p5_down, &[4, 5]), (&t2p5_down, &[2, 3])] {
            let (_, _, shape, mcg) = deepseek_v4_publication_with(widths, &[]);
            let headers = fitq_headers(&mcg);
            let parsed = read_publication(&config, &[], shape, &headers, preferred).unwrap();
            assert_eq!((parsed.codebook(), parsed.decoder_tiers()), (cuteafd_loader_io::Exl3Codebook::Fitq, &FITQ_SYAV_T2P5_TIERS[..]),
                "preferring {preferred:?}");
            assert_eq!(parsed.package_name("qwen4moe"), "exl3-qwen4moe-k2p53-fitq");
            for tensor in headers.iter().filter(|h| h.name.contains(".experts.")) {
                let projection = &parsed.projections[tensor.name.rsplit_once('.').unwrap().0];
                projection.validate_tensor(tensor).unwrap();
                if tensor.name.ends_with(".trellis") && projection.bits == FITQ_T2P5 {
                    assert_eq!((projection.trellis_shape()[2], projection.tile_bytes()), (40, 80));
                    assert_eq!(projection.trellis_bytes() as u64, tensor.byte_length);
                    assert_eq!(projection.trellis_bytes(), projection.input_features * projection.output_features * 5 / 16);
                }
            }
            // A t2p5 projection checked as a 32- or 48-wide tile (or the reverse) fails closed.
            let tensor = headers.iter().find(|h| h.name.ends_with("gate_proj.trellis")).unwrap();
            let projection = &parsed.projections[tensor.name.rsplit_once('.').unwrap().0];
            for bits in [2, 3] {
                assert!(V41Exl3Projection { bits, ..projection.clone() }.validate_tensor(tensor).is_err(), "K{bits}");
            }
        }
        for (other, text) in [(2, "mix t2 and t2p5"), (4, "mix SyAv (t2/t2p5/t3) and split (t4/t6)"),
            (6, "mix SyAv (t2/t2p5/t3) and split (t4/t6)")] {
            let (_, _, shape, mixed) = deepseek_v4_publication_with(
                |name| if name.contains("down") { other } else { FITQ_T2P5 }, &[]);
            let error = format!("{:#}", read_publication(&config, &[], shape, &fitq_headers(&mixed), &[]).unwrap_err());
            assert!(error.contains(text) && error.contains("2p5"), "K{other}: {error}");
        }
        // Direct decoder_family: [25, 3] for t2p5 alone and with t3; refused with t2 or t4.
        let (_, _, shape, mcg) = deepseek_v4_publication_with(uniform, &[]);
        let parsed = read_publication(&config, &[], shape, &fitq_headers(&mcg), &[]).unwrap();
        let with = |bits: usize| {
            let mut projections = parsed.projections.clone();
            projections.values_mut().next().unwrap().bits = bits;
            decoder_family(&projections)
        };
        assert_eq!(decoder_family(&parsed.projections).unwrap(), FITQ_SYAV_T2P5_TIERS);
        assert_eq!(with(3).unwrap(), FITQ_SYAV_T2P5_TIERS);
        assert!(with(2).unwrap_err().to_string().contains("mix t2 and t2p5"));
        assert!(with(4).unwrap_err().to_string().contains("split (t4/t6)"));
    }

    /// A storage map that disagrees with the headers is an error naming the
    /// module, whichever side changed.
    #[test]
    fn storage_map_disagreeing_with_headers_names_the_module() {
        let (config, manifest, shape, headers) = deepseek_v4_publication();
        let maps = [("quantize_config.json", &manifest)];
        // The checkpoint's markers are [1]; the map says [].
        let (_, _, _, vector) = deepseek_v4_publication_with(|_| 2, &[1]);
        let error = format!("{:#}", read_publication(&config, &maps, shape, &vector, &[]).unwrap_err());
        assert!(error.contains("quantize_config.json disagrees with the safetensors headers at model.layers.0.mlp.experts.0.")
            && error.contains("mcg i32 []") && error.contains("mcg i32 [1]"), "{error}");
        // One projection quantized at K3 in the checkpoint, K2 in the map.
        let target = "model.layers.1.mlp.experts.2.up_proj";
        let (_, _, _, k3) = deepseek_v4_publication_with(|name| if name == target { 3 } else { 2 }, &[]);
        let error = format!("{:#}", read_publication(&config, &maps, shape, &k3, &[]).unwrap_err());
        assert!(error.contains(&format!("at {target}: map K2")) && error.contains("headers K3"), "{error}");
        // A module the map lacks, and one the checkpoint lacks.
        let mut short = manifest.clone();
        short["tensor_storage"].as_object_mut().unwrap().remove(target);
        let error = format!("{:#}", read_publication(&config, &[("quantize_config.json", &short)], shape, &headers, &[])
            .unwrap_err());
        assert!(error.contains(target) && error.contains("does not list"), "{error}");
        let trimmed: Vec<_> = headers.iter().filter(|t| !t.name.starts_with(&format!("{target}."))).cloned().collect();
        let error = format!("{:#}", read_publication(&config, &maps, shape, &trimmed, &[]).unwrap_err());
        assert!(error.contains(target) && error.contains("no such EXL3 tensors"), "{error}");
        // Without a map the same trimmed checkpoint names its missing projection.
        let standard = serde_json::json!({"quantization_config": {"quant_method": "exl3", "bits": 2}});
        let error = format!("{:#}", read_publication(&standard, &[], shape, &trimmed, &[]).unwrap_err());
        assert!(error.contains(&format!("missing projection {target}")), "{error}");
        // A copy beside quantize_config.json must agree as well.
        let mut copy = manifest.clone();
        copy["tensor_storage"][target]["bits_per_weight"] = serde_json::json!(3);
        let error = format!("{:#}", read_publication(&config,
            &[("quantize_config.json", &manifest), ("quantization_config.json", &copy)], shape, &headers, &[])
            .unwrap_err());
        assert!(error.contains("quantize_config.json and quantization_config.json differ in SHA256"), "{error}");
    }

    #[test]
    fn stitched_native_core_metadata_preserves_exl3_contract() {
        let (mut config, mut manifest, shape, headers) = deepseek_v4_publication();
        let native = serde_json::json!({"quant_method": "fp8", "fmt": "e4m3",
            "activation_scheme": "dynamic", "weight_block_size": [128, 128],
            "modules": ["model.layers.0.self_attn.q_a_proj"]});
        let meta = serde_json::json!({"native_core_quantization": native});
        config["quantization_config"]["meta"] = meta.clone();
        manifest["meta"] = meta;
        let parsed = read_publication(&config, &[("quantize_config.json", &manifest),
            ("quantization_config.json", &manifest)], shape, &headers, &[]).unwrap();
        assert_eq!(parsed.projections.len(), 27);
        assert_eq!(parsed.storage, Exl3StorageSource::GptqModel);
        let mut drift = manifest.clone();
        drift["meta"]["native_core_quantization"]["fmt"] = serde_json::json!("e5m2");
        let error = read_publication(&config, &[("quantize_config.json", &drift)], shape, &headers, &[])
            .unwrap_err();
        assert!(format!("{error:#}").contains("disagree at meta"));
        // Native format declarations are metadata, not new EXL3 storage keys.
        manifest["native_core_quantization"] = native;
        let error = read_publication(&config, &[("quantize_config.json", &manifest)], shape, &headers, &[])
            .unwrap_err();
        assert!(format!("{error:#}").contains("unexpected key native_core_quantization"));
    }

    #[test]
    fn deepseek_v4_publication_rejects_contract_drift() {
        let (config, manifest, shape, headers) = deepseek_v4_publication();
        for (pointer, value, expected) in [
            ("/out_scales", serde_json::json!("always"), "storage contract"),
            ("/bits", serde_json::json!(2.5), "integer"),
            ("/surprise", serde_json::json!(1), "unexpected key"),
            (
                "/tensor_storage/model.layers.0.mlp.experts.0.up_proj/mcg_multiplier",
                serde_json::json!(1),
                "MCG multiplier",
            ),
        ] {
            let mut manifest = manifest.clone();
            match manifest.pointer_mut(pointer) {
                Some(slot) => *slot = value,
                None => {
                    manifest[pointer.trim_start_matches('/')] = value;
                }
            }
            let error = read_publication(&config, &[("quantize_config.json", &manifest)], shape, &headers, &[]);
            let error = format!("{:#}", error.unwrap_err());
            assert!(error.contains(expected), "unexpected error: {error}");
        }
        let mut compact = config.clone();
        compact["quantization_config"]["bits"] = serde_json::json!(3.0);
        let error = read_publication(&compact, &[("quantize_config.json", &manifest)], shape, &headers, &[]);
        assert!(format!("{:#}", error.unwrap_err()).contains("disagree"));
        // Unsupported variants and header/config disagreements fail closed, while
        // MUL1 routed checkpoints select Exl3Codebook::Mul1 from .mul1 headers.
        let standard = |quant: Value| serde_json::json!({"quantization_config": quant});
        let error = read_publication(&standard(serde_json::json!({"quant_method": "exl3", "bits": 2, "codebook": "mul1"})),
            &[], shape, &headers, &[]).unwrap_err();
        assert!(format!("{error:#}").contains("codebook=\"mul1\"") && format!("{error:#}").contains("disagrees"), "{error:#}");
        let error = read_publication(&standard(serde_json::json!({"quant_method": "exl3", "bits": 2, "codebook": "3inst"})),
            &[], shape, &headers, &[]).unwrap_err();
        assert!(format!("{error:#}").contains("codebook=\"3inst\""), "{error:#}");
        let mul1_headers: Vec<_> = headers.iter().map(|t| {
            let mut copy = t.clone();
            if let Some(stem) = copy.name.strip_suffix(".mcg") {
                copy.name = format!("{stem}.mul1");
            }
            copy
        }).collect();
        for quant in [
            serde_json::json!({"quant_method": "exl3", "bits": 2, "codebook": "mul1"}),
            serde_json::json!({"quant_method": "exl3", "bits": 2}),
        ] {
            let parsed = read_publication(&standard(quant), &[], shape, &mul1_headers, &[]).unwrap();
            assert_eq!(parsed.codebook(), cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1);
            assert_eq!(parsed.package_name("dsv4p"), "exl3-dsv4p-k23-mul1");
        }
        let mut mixed_codebook = mul1_headers;
        mixed_codebook.iter_mut().find(|t| t.name == "mtp.0.mlp.experts.1.down_proj.mul1").unwrap().name =
            "mtp.0.mlp.experts.1.down_proj.mcg".into();
        let error = read_publication(&standard(serde_json::json!({"quant_method": "exl3", "bits": 2})),
            &[], shape, &mixed_codebook, &[]).unwrap_err();
        assert!(format!("{error:#}").contains("mixed EXL3 routed codebooks"), "{error:#}");
        let mut three_inst = headers.clone();
        three_inst.retain(|t| t.name != "mtp.0.mlp.experts.1.down_proj.mcg");
        let error = read_publication(&standard(serde_json::json!({"quant_method": "exl3", "bits": 2})),
            &[], shape, &three_inst, &[]).unwrap_err();
        assert!(format!("{error:#}").contains("mtp.0.mlp.experts.1.down_proj.trellis: EXL3 3INST codebook"), "{error:#}");
    }


    #[test]
    fn pro_intermediate_splits_six_ways_on_whole_blocks() {
        for kind in [V41Exl3ProjectionKind::Gate, V41Exl3ProjectionKind::Down] {
            let (input, output) = if kind == V41Exl3ProjectionKind::Down { (3072, 7168) } else { (7168, 3072) };
            let p = V41Exl3Projection {
                input_rotation: 128,
                name: "test".into(),
                kind,
                codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg,
                bits: 3,
                input_features: input,
                output_features: output,
            };
            for rank in 0..6 {
                assert_eq!(p.intermediate_partition(6, rank).unwrap(), rank * 512..(rank + 1) * 512);
            }
            assert!(p.intermediate_partition(6, 6).is_err());
            assert!(p.intermediate_partition(9, 0).is_err());
        }
    }

    #[test]
    fn retained_transport_worlds_partition_nonempty_h128_blocks_exactly() {
        for intermediate in [640, 2048, 2304, 3072] {
            for kind in [V41Exl3ProjectionKind::Gate, V41Exl3ProjectionKind::Down] {
                let (input_features, output_features) = if kind == V41Exl3ProjectionKind::Down {
                    (intermediate, 5120)
                } else {
                    (5120, intermediate)
                };
                let p = V41Exl3Projection { input_rotation: 128, name: "test".into(), kind,
                    codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg, bits: 4,
                    input_features, output_features };
                for world in [1, 5] {
                    if intermediate / 128 < world {
                        assert!(p.intermediate_partition(world, 0).is_err());
                        continue;
                    }
                    let mut cursor = 0;
                    let mut widths = Vec::new();
                    for rank in 0..world {
                        let range = p.intermediate_partition(world, rank).unwrap();
                        assert_eq!(range.start, cursor);
                        assert_eq!(range.start % 128, 0);
                        assert_eq!(range.end % 128, 0);
                        assert!(!range.is_empty());
                        widths.push(range.len());
                        cursor = range.end;
                    }
                    assert_eq!(cursor, intermediate);
                    assert!(widths.iter().max().unwrap() - widths.iter().min().unwrap() <= 128);
                    assert!(p.intermediate_partition(world, world).is_err());
                }
            }
        }
    }

    #[test]
    fn intermediate_2048_splits_six_ways_on_uneven_whole_blocks() {
        // GLM 5.3 / GLM 5.3 Flash / MiMo: 16 H128 blocks -> 3, 3, 3, 3, 2, 2.
        for kind in [V41Exl3ProjectionKind::Up, V41Exl3ProjectionKind::Down] {
            let (input, output) = if kind == V41Exl3ProjectionKind::Down { (2048, 6144) } else { (6144, 2048) };
            let p = V41Exl3Projection { input_rotation: 128, name: "test".into(), kind,
                codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg, bits: 4, input_features: input, output_features: output };
            let mut cursor = 0;
            for (rank, width) in [384, 384, 384, 384, 256, 256].into_iter().enumerate() {
                assert_eq!(p.intermediate_partition(6, rank).unwrap(), cursor..cursor + width);
                cursor += width;
            }
            assert_eq!(cursor, 2048);
        }
    }

    #[test]
    fn aligned_tp_slices_cover_the_complete_rotation_axis() {
        for kind in [
            V41Exl3ProjectionKind::Gate,
            V41Exl3ProjectionKind::Up,
            V41Exl3ProjectionKind::Down,
        ] {
            let (input, output) = if kind == V41Exl3ProjectionKind::Down {
                (2304, 5120)
            } else {
                (5120, 2304)
            };
            let p = V41Exl3Projection {
                input_rotation: 128,
                name: "test".into(),
                kind,
                codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg,
                bits: 3,
                input_features: input,
                output_features: output,
            };
            for (world, widths) in [
                (1, vec![2304]),
                (2, vec![1152, 1152]),
                // TP3 divides the 18 H128 blocks exactly, so every rank owns
                // six whole blocks with no padding or duplicated boundary.
                (3, vec![768, 768, 768]),
                (4, vec![640, 640, 512, 512]),
                (5, vec![512, 512, 512, 384, 384]),
                (6, vec![384; 6]),
                (7, vec![384, 384, 384, 384, 256, 256, 256]),
                (8, vec![384, 384, 256, 256, 256, 256, 256, 256]),
            ] {
                let mut cursor = 0;
                for (rank, width) in widths.into_iter().enumerate() {
                    let range = p.intermediate_partition(world, rank).unwrap();
                    assert_eq!(range, cursor..cursor + width);
                    assert_eq!(range.start % 128, 0);
                    cursor = range.end;
                }
                assert_eq!(cursor, 2304);
                assert!(p.intermediate_partition(world, world).is_err());
            }
            // Unadmitted worlds and empty shards fail closed.
            for world in [0usize, 9, 19] {
                assert!(
                    p.intermediate_partition(world, 0).is_err(),
                    "EXL3 world {world} must stay unadmitted"
                );
            }
        }
    }

    /// Compact fixture matching the Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-{v3-2.9bpw,2xRTX-PRO-6000}
    /// metadata contract: `model_type: "deepseek_v41"`, `version: "1.7.1"`, `codebook: "mul1"`,
    /// `head_bits: 6`, `avg_bits` in `config.json` vs `bits` in `quantization_config.json`,
    /// `original_quantization_config`, `layers.{L}.ffn.experts.{E}.{w1,w3,w2}` +
    /// `mtp.{S}.ffn.experts.{E}.{w1,w3,w2}`, K5/K6 core, K6 `head`, `mtp_bits` K4 (MIN) / K3 (MAX)
    /// MTP experts + dense (`mtp.{S}.main_proj`, `mtp.{S}.attn.wq_a`), and native BF16 `markov_w1`.
    fn mia_v41_fixture(
        avg_bits: f64,
        mtp_bits: usize,
        backbone_bits: impl Fn(usize) -> usize,
    ) -> (Value, Value, cuteafd_loader_io::RoutedExpertShape, Vec<SafetensorsTensorMetadata>) {
        use cuteafd_loader_io::formats::exl3_storage::{
            trellis_bytes, trellis_width, EXL3_K2P5, EXL3_MUL1_MULTIPLIER,
        };
        let orig = serde_json::json!({
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4"
        });
        let qcfg = serde_json::json!({
            "quant_method": "exl3",
            "version": "1.7.1",
            "head_bits": 6,
            "calibration": {"rows": 283, "cols": 4096},
            "out_scales": "auto",
            "codebook": "mul1",
            "original_quantization_config": orig,
            "mtp_bits": mtp_bits,
            "avg_bits": avg_bits,
        });
        let config = serde_json::json!({
            "model_type": "deepseek_v41",
            "architectures": ["DeepseekV41ForCausalLM"],
            "text_config": {"num_hidden_layers": 2},
            "quantization_config": qcfg,
        });
        let shape = cuteafd_loader_io::RoutedExpertShape {
            first_layer: 0,
            layers: 2,
            experts: 3,
            topk: 2,
            draft_stages: 2,
            draft_experts: 2,
            hidden: 256,
            intermediate: 256,
            activation: cuteafd_core::ExpertActivation::SiluUnclamped,
        };
        let mut headers = Vec::new();
        let mut storage = serde_json::Map::new();
        let mut push_mul1 = |stem: String, input: usize, output: usize, bits: usize| {
            let w = trellis_width(bits);
            let t_shape = vec![input / 16, output / 16, w];
            let t_bytes = trellis_bytes(input, output, bits) as u64;
            let entries = [
                ("trellis", cuteafd_core::DType::I16, t_shape.clone(), t_bytes, "torch.int16", "int16"),
                ("suh", cuteafd_core::DType::F16, vec![input], (input * 2) as u64, "torch.float16", "float16"),
                ("svh", cuteafd_core::DType::F16, vec![output], (output * 2) as u64, "torch.float16", "float16"),
                ("mul1", cuteafd_core::DType::I32, vec![], 4, "torch.int32", "int32"),
            ];
            let mut stored = serde_json::Map::new();
            for (suffix, dtype, dims, bytes, dt, tdt) in entries {
                let name = format!("{stem}.{suffix}");
                headers.push(SafetensorsTensorMetadata {
                    name: name.clone(),
                    dtype,
                    shape: dims.clone(),
                    byte_offset: 0,
                    byte_length: bytes,
                });
                stored.insert(name, serde_json::json!({
                    "shape": dims, "n_bytes": bytes, "dtype": dt, "torch_dtype": tdt,
                }));
            }
            let declared_bits = if bits == EXL3_K2P5 { serde_json::json!(2.5) } else { serde_json::json!(bits) };
            storage.insert(stem, serde_json::json!({
                "stored_tensors": stored,
                "quant_format": "exl3",
                "bits_per_weight": declared_bits,
                "mul1_multiplier": EXL3_MUL1_MULTIPLIER,
            }));
        };
        for layer in 0..shape.layers {
            let bits = backbone_bits(layer);
            for expert in 0..shape.experts {
                for proj in ["w1", "w3", "w2"] {
                    push_mul1(format!("layers.{layer}.ffn.experts.{expert}.{proj}"), 256, 256, bits);
                }
            }
        }
        for stage in 0..shape.draft_stages {
            for expert in 0..shape.draft_experts {
                for proj in ["w1", "w3", "w2"] {
                    push_mul1(format!("mtp.{stage}.ffn.experts.{expert}.{proj}"), 256, 256, mtp_bits);
                }
            }
            push_mul1(format!("mtp.{stage}.main_proj"), 256, 256, mtp_bits);
            push_mul1(format!("mtp.{stage}.attn.wq_a"), 256, 128, mtp_bits);
        }
        push_mul1("layers.0.attn.wq_a".into(), 256, 128, 5);
        push_mul1("layers.0.attn.indexer.wq_b".into(), 256, 128, 6);
        push_mul1("head".into(), 256, 256, 6);
        drop(push_mul1);
        headers.push(SafetensorsTensorMetadata {
            name: "mtp.1.markov_head.markov_w1.weight".into(),
            dtype: cuteafd_core::DType::Bf16,
            shape: vec![256, 128],
            byte_offset: 0,
            byte_length: 256 * 128 * 2,
        });
        storage.insert("mtp.1.markov_head.markov_w1".into(), serde_json::json!({
            "stored_tensors": {
                "mtp.1.markov_head.markov_w1.weight": {
                    "shape": [256, 128], "n_bytes": 256 * 128 * 2,
                    "dtype": "torch.bfloat16", "torch_dtype": "bfloat16"
                }
            }
        }));

        let mut full = qcfg.clone();
        full.as_object_mut().unwrap().remove("avg_bits");
        full["bits"] = serde_json::json!(avg_bits);
        full["tensor_storage"] = Value::Object(storage);
        (config, full, shape, headers)
    }

    #[test]
    fn mia_deepseek_v41_min_and_max_decouple_backbone_k2p53_and_draft_k34() {
        use cuteafd_loader_io::formats::exl3_storage::{
            tile_bytes, Exl3Codebook, EXL3_K2P5, EXL3_MUL1_MULTIPLIER,
        };
        let min_bits = |layer: usize| if layer == 0 { 3 } else { EXL3_K2P5 };
        let max_bits = |_layer: usize| EXL3_K2P5;
        let cases: [(&str, f64, usize, &dyn Fn(usize) -> usize); 2] = [
            ("mia-min", 2.92, 4, &min_bits),
            ("mia-max", 2.53, 3, &max_bits),
        ];
        for (label, avg_bits, mtp_bits, backbone_fn) in cases {
            let (config, full, shape, headers) = mia_v41_fixture(avg_bits, mtp_bits, backbone_fn);
            for (maps, preferred) in [
                (&[("quantization_config.json", &full)][..], &[][..]),
                (&[("quantization_config.json", &full)][..], &[3, 4][..]),
                // Backbone preference [2, 3] must never redirect dSpark draft off [3, 4].
                (&[("quantization_config.json", &full)][..], &[2, 3][..]),
                (&[][..], &[][..]),
            ] {
                let parsed = read_publication(&config, maps, shape, &headers, preferred).unwrap();
                assert_eq!(
                    parsed.naming.projection(false, 0, 0, V41Exl3ProjectionKind::Gate).as_deref(),
                    Some("layers.0.ffn.experts.0.w1"),
                    "{label}"
                );
                assert_eq!(
                    parsed.naming.projection(true, 0, 0, V41Exl3ProjectionKind::Gate).as_deref(),
                    Some("mtp.0.ffn.experts.0.w1"),
                    "{label}"
                );
                assert_eq!(parsed.codebook(), Exl3Codebook::Mul1, "{label}");
                assert_eq!((parsed.experts.draft_stages, parsed.experts.draft_experts), (2, 2), "{label}");
                assert_eq!(parsed.decoder_tiers(), &[EXL3_K2P5, 3], "{label} preferred={preferred:?}");
                assert_eq!(parsed.draft_decoder_tiers(), &[3, 4], "{label} preferred={preferred:?}");
                assert_eq!(parsed.tiers_for(false), &[EXL3_K2P5, 3], "{label}");
                assert_eq!(parsed.tiers_for(true), &[3, 4], "{label}");
                assert_eq!(parsed.package_name("v41"), "exl3-v41-k2p53-mul1", "{label}");
                assert_eq!(parsed.draft_package_name("v41_dspark"), "exl3-v41_dspark-k34-mul1", "{label}");

                // Backbone K=2.5 layer residency uses tile_bytes(25) == 80 (never 25 * 32) and no FITQ row scales.
                let buf_bytes = |plan: &crate::V41Exl3Residency, name: &str| {
                    plan.buffers.iter().find(|b| b.name == name).unwrap().bytes
                };
                let bb1 = parsed.residency(crate::V41Exl3Layer::Backbone(1), 2, 0).unwrap();
                assert_eq!(bb1.tiers, vec![EXL3_K2P5, 3], "{label}");
                assert_eq!(bb1.experts, 3, "{label}");
                assert!(bb1.buffers.iter().all(|b| !b.name.contains("fitq_srow")), "{label}");
                let expected_k2p5_proj = (256 / 16) * (128 / 16) * tile_bytes(EXL3_K2P5);
                assert_eq!(expected_k2p5_proj, 16 * 8 * 80);
                assert_eq!(buf_bytes(&bb1, "tier0_w13"), 3 * 2 * expected_k2p5_proj, "{label}");
                assert_eq!(buf_bytes(&bb1, "tier0_w2"), 3 * expected_k2p5_proj, "{label}");
                assert_eq!(buf_bytes(&bb1, "tier1_w13"), 0, "{label}");
                assert_eq!(buf_bytes(&bb1, "tier1_w2"), 0, "{label}");
                let trellis_load = bb1.loads.iter().find(|l| l.tensor.ends_with(".trellis")).unwrap();
                assert_eq!(trellis_load.bytes, expected_k2p5_proj, "{label}");
                assert_eq!(bb1.trellis_marker(trellis_load).unwrap().unwrap().1, EXL3_MUL1_MULTIPLIER as u32, "{label}");
                assert_eq!(
                    parsed.resident_arena_bytes(crate::V41Exl3Layer::Backbone(1), 2, 0, false).unwrap(),
                    bb1.device_arena_layout().unwrap().1 as u64,
                    "{label}"
                );

                // Backbone L0: K3 on MIN, K2.5 on MAX.
                let bb0 = parsed.residency(crate::V41Exl3Layer::Backbone(0), 2, 0).unwrap();
                assert_eq!(bb0.tiers, vec![EXL3_K2P5, 3], "{label}");
                if label == "mia-min" {
                    let expected_k3_proj = (256 / 16) * (128 / 16) * tile_bytes(3);
                    assert_eq!(buf_bytes(&bb0, "tier0_w13"), 0, "{label}");
                    assert_eq!(buf_bytes(&bb0, "tier1_w13"), 3 * 2 * expected_k3_proj, "{label}");
                    assert_eq!(buf_bytes(&bb0, "tier1_w2"), 3 * expected_k3_proj, "{label}");
                }
                assert_eq!(
                    parsed.resident_arena_bytes(crate::V41Exl3Layer::Backbone(0), 2, 0, false).unwrap(),
                    bb0.device_arena_layout().unwrap().1 as u64,
                    "{label}"
                );

                // Draft dSpark stage residency uses [3, 4] and draft_experts == 2 at both TP1 and TP2.
                for world in [1usize, 2] {
                    let ds = parsed.residency(crate::V41Exl3Layer::Dspark(0), world, 0).unwrap();
                    assert_eq!(ds.tiers, vec![3, 4], "{label} TP{world}");
                    assert_eq!(ds.experts, 2, "{label} TP{world}");
                    let shard_w = 256 / world;
                    let expected_draft_proj = (256 / 16) * (shard_w / 16) * tile_bytes(mtp_bits);
                    let (active, empty) = if mtp_bits == 3 { (0, 1) } else { (1, 0) };
                    assert_eq!(buf_bytes(&ds, &format!("tier{active}_w13")), 2 * 2 * expected_draft_proj, "{label} TP{world}");
                    assert_eq!(buf_bytes(&ds, &format!("tier{active}_w2")), 2 * expected_draft_proj, "{label} TP{world}");
                    assert_eq!(buf_bytes(&ds, &format!("tier{empty}_w13")), 0, "{label} TP{world}");
                    assert_eq!(buf_bytes(&ds, &format!("tier{empty}_w2")), 0, "{label} TP{world}");
                    assert_eq!(
                        parsed.resident_arena_bytes(crate::V41Exl3Layer::Dspark(0), world, 0, false).unwrap(),
                        ds.device_arena_layout().unwrap().1 as u64,
                        "{label} TP{world}"
                    );
                }
            }
        }
    }

    #[test]
    fn mul1_k2p5_negative_contracts_and_tier_sorting_fail_closed() {
        use cuteafd_loader_io::formats::exl3_storage::{Exl3Codebook, EXL3_K2P5};
        // 1. Direct decoder_family sorting: effective bits 2.5 < 3.0 ([25, 3], never [3, 25] or [25, 26]).
        let proj = |name: &str, codebook: Exl3Codebook, bits: usize| (name.to_owned(), V41Exl3Projection {
            input_rotation: 128,
            name: name.to_owned(),
            kind: V41Exl3ProjectionKind::Gate,
            codebook,
            bits,
            input_features: 256,
            output_features: 256,
        });
        let uniform_k2p5 = BTreeMap::from([proj("a", Exl3Codebook::Mul1, EXL3_K2P5)]);
        assert_eq!(decoder_family(&uniform_k2p5).unwrap(), vec![EXL3_K2P5, 3]);
        assert_eq!(decoder_family_preferring(&uniform_k2p5, &[4, 5]).unwrap(), vec![EXL3_K2P5, 3]);
        let mixed_k2p5_k3 = BTreeMap::from([
            proj("a", Exl3Codebook::Mul1, 3),
            proj("b", Exl3Codebook::Mul1, EXL3_K2P5),
        ]);
        assert_eq!(decoder_family(&mixed_k2p5_k3).unwrap(), vec![EXL3_K2P5, 3]);
        // Draft preferred [3, 4] maps both uniform K3 and uniform K4 to [3, 4].
        assert_eq!(decoder_family_preferring(&BTreeMap::from([proj("a", Exl3Codebook::Mul1, 3)]), &[3, 4]).unwrap(), vec![3, 4]);
        assert_eq!(decoder_family_preferring(&BTreeMap::from([proj("a", Exl3Codebook::Mul1, 4)]), &[3, 4]).unwrap(), vec![3, 4]);

        // 2. MCG with K2.5 fails closed (naming the offending tensor); MUL1 mixing K2.5 with K2 or K4 fails closed.
        let mcg_k2p5 = BTreeMap::from([proj("layers.0.ffn.experts.0.w1", Exl3Codebook::Mcg, EXL3_K2P5)]);
        let err = decoder_family(&mcg_k2p5).unwrap_err().to_string();
        assert!(err.contains("layers.0.ffn.experts.0.w1") && err.contains("MUL1 or FITQ"), "{err}");
        for bad_other in [2usize, 4] {
            let mixed_bad = BTreeMap::from([
                proj("layers.0.ffn.experts.0.w1", Exl3Codebook::Mul1, EXL3_K2P5),
                proj("layers.1.ffn.experts.0.w1", Exl3Codebook::Mul1, bad_other),
            ]);
            let err = decoder_family(&mixed_bad).unwrap_err().to_string();
            assert!(err.contains("pairs with K3 only") && err.contains("layers.1.ffn.experts.0.w1"), "K{bad_other}: {err}");
        }

        // 3. Full Mia manifest rejects mismatched avg_bits vs bits, MCG w=40, and >2 tiers within one scope.
        let (config, mut bad_full, shape, headers) = mia_v41_fixture(2.92, 4, |l| if l == 0 { 3 } else { EXL3_K2P5 });
        bad_full["bits"] = serde_json::json!(2.53);
        let err = format!("{:#}", read_publication(&config, &[("quantization_config.json", &bad_full)], shape, &headers, &[]).unwrap_err());
        assert!(err.contains("disagree at bits"), "{err}");

        let (mut mcg_cfg, _, mcg_shape, mut mcg_headers) = mia_v41_fixture(2.53, 3, |_| EXL3_K2P5);
        mcg_cfg["quantization_config"]["codebook"] = serde_json::json!("mcg");
        for h in &mut mcg_headers {
            if let Some(stem) = h.name.strip_suffix(".mul1") {
                h.name = format!("{stem}.mcg");
            }
        }
        let err = format!("{:#}", read_publication(&mcg_cfg, &[], mcg_shape, &mcg_headers, &[]).unwrap_err());
        assert!(err.contains("last dim 40"), "{err}");

        // 3 distinct integer tiers within backbone still fail closed (>2 tiers).
        let (cfg3, _, shape3, mut h3) = mia_v41_fixture(2.92, 4, |l| if l == 0 { 2 } else { 3 });
        for h in &mut h3 {
            if h.name == "layers.1.ffn.experts.0.w1.trellis" {
                h.shape[2] = 64; // K4 inside backbone already holding K2 + K3
                h.byte_length = 16 * 16 * 64 * 2;
            }
        }
        let err = format!("{:#}", read_publication(&cfg3, &[], shape3, &h3, &[]).unwrap_err());
        assert!(err.contains("3 expert tiers (2 supported)"), "{err}");

        // 3 distinct integer tiers within draft still fail closed (>2 tiers).
        let (mut cfg3d, _, shape3d, mut h3d) = mia_v41_fixture(2.92, 4, |_| EXL3_K2P5);
        cfg3d["quantization_config"].as_object_mut().unwrap().remove("mtp_bits");
        for h in &mut h3d {
            if h.name == "mtp.0.ffn.experts.0.w1.trellis" {
                h.shape[2] = 32; // K2
                h.byte_length = 16 * 16 * 32 * 2;
            } else if h.name == "mtp.0.ffn.experts.1.w1.trellis" {
                h.shape[2] = 48; // K3 alongside K4 on remaining draft projections
                h.byte_length = 16 * 16 * 48 * 2;
            }
        }
        let err = format!("{:#}", read_publication(&cfg3d, &[], shape3d, &h3d, &[]).unwrap_err());
        assert!(err.contains("3 expert tiers (2 supported)"), "{err}");
    }

    #[test]
    fn routed_scope_keeps_unified_tiers_when_draft_expert_count_differs() {
        // Non-deepseek_v41 family (TierScope::Routed) with K3 backbone (3 experts) and
        // K4 draft (2 experts) must keep unified decoder_tiers=[3, 4] and draft_decoder_tiers=None.
        let (mut config, _, shape, headers) = mia_v41_fixture(3.1, 4, |_| 3);
        config["model_type"] = serde_json::json!("deepseek_v3");
        config["architectures"] = serde_json::json!(["DeepseekV3ForCausalLM"]);
        let parsed = read_publication(&config, &[], shape, &headers, &[]).unwrap();
        assert_eq!(parsed.experts.experts, 3);
        assert_eq!(parsed.experts.draft_experts, 2);
        assert_eq!(parsed.draft_decoder_tiers, None);
        assert_eq!(parsed.decoder_tiers(), &[3, 4]);
        assert_eq!(parsed.draft_decoder_tiers(), &[3, 4]);
        assert_eq!(parsed.residency(crate::V41Exl3Layer::Dspark(0), 1, 0).unwrap().tiers, vec![3, 4]);
    }

}

#[cfg(test)]
mod qwen_naming_tests {
    use super::*;

    #[test]
    fn qwen_mtp_experts_live_under_mtp_layers() {
        let naming = V41Exl3Naming::HfLanguageModelMtp;
        assert_eq!(naming.projection(false, 47, 511, V41Exl3ProjectionKind::Down).as_deref(),
            Some("model.language_model.layers.47.mlp.experts.511.down_proj"));
        assert_eq!(naming.projection(true, 0, 3, V41Exl3ProjectionKind::Gate).as_deref(),
            Some("mtp.layers.0.mlp.experts.3.gate_proj"));
    }

    #[test]
    fn ungated_naming_returns_none_for_gate_without_panicking() {
        let ungated = V41Exl3Naming::HeaderDerivedUngated {
            prefix: "layers".into(),
            module: "feed_forward".into(),
            stems: ["up_proj".into(), "down_proj".into()],
        };
        let resolved: Vec<_> = V41Exl3ProjectionKind::ALL
            .into_iter()
            .map(|kind| (kind, ungated.projection(false, 1, 5, kind)))
            .collect();
        assert_eq!(resolved[0], (V41Exl3ProjectionKind::Gate, None));
        assert_eq!(resolved[1], (V41Exl3ProjectionKind::Up, Some("layers.1.feed_forward.experts.5.up_proj".into())));
        assert_eq!(resolved[2], (V41Exl3ProjectionKind::Down, Some("layers.1.feed_forward.experts.5.down_proj".into())));
    }

    fn k6_core_storage() -> Exl3StorageMap {
        let module = |bits| Exl3Module { codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg, bits,
            input_features: 128, output_features: 128, tensors: BTreeMap::new() };
        BTreeMap::from([
            ("language_model.model.layers.1.block_sparse_moe.experts.0.w1".to_owned(), module(2)),
            ("language_model.model.layers.1.self_attn.q_proj".to_owned(), module(6)),
            ("language_model.model.layers.1.block_sparse_moe.routed_expert_up_proj".to_owned(), module(6)),
            ("language_model.lm_head".to_owned(), module(6)),
        ])
    }

    /// The published Kimi K3 Core-K6 key set: compact `config.json` block and
    /// the top-level `quantize_config.json` keys (tensor_storage elided).
    fn k6_publication() -> (Value, Value) {
        let compact = serde_json::json!({"bits": 2.0, "checkpoint_format": "exl3", "core_bits": 6.0, "format": "exl3",
            "per_module_metadata": "quantize_config.json:tensor_storage", "quant_method": "exl3"});
        let manifest = serde_json::json!({"bits": 2.0, "checkpoint_format": "exl3", "codebook": "mcg",
            "core_bits": 6.0, "desc_act": false, "format": "exl3", "group_size": -1, "method": "exl3",
            "module_include": ["^language_model\\.lm_head$"], "out_scales": "auto", "quant_method": "exl3",
            "meta": {"core_quantization_provenance": {}, "quantization_provenance": {}},
            "tensor_storage": {}});
        (compact, manifest)
    }

    #[test]
    fn k6_core_bits_is_checked_against_core_headers() {
        let (compact, manifest) = k6_publication();
        let storage = k6_core_storage();
        check_gptqmodel_manifest(&compact, &manifest, &storage, usize::MAX).unwrap();
        // A core module at another width disagrees with the declared core_bits.
        let mut wrong = storage.clone();
        wrong.get_mut("language_model.lm_head").unwrap().bits = 4;
        let error = format!("{:#}", check_gptqmodel_manifest(&compact, &manifest, &wrong, usize::MAX).unwrap_err());
        assert!(error.contains("core_bits=6") && error.contains("language_model.lm_head"), "{error}");
        // core_bits with only routed experts in the headers is not a core quant.
        let routed: Exl3StorageMap = storage.iter().filter(|(name, _)| is_routed_module(name))
            .map(|(name, module)| (name.clone(), module.clone())).collect();
        assert!(check_gptqmodel_manifest(&compact, &manifest, &routed, usize::MAX).is_err());
        for bad in [Value::from(6.5), Value::from(0), Value::from("6")] {
            let mut bad_manifest = manifest.clone();
            bad_manifest["core_bits"] = bad.clone();
            let mut bad_compact = compact.clone();
            bad_compact["core_bits"] = bad;
            assert!(check_gptqmodel_manifest(&bad_compact, &bad_manifest, &storage, usize::MAX).is_err());
        }
        // Compact and full metadata still have to agree on core_bits.
        let mut disagree = compact.clone();
        disagree["core_bits"] = Value::from(5.0);
        assert!(check_gptqmodel_manifest(&disagree, &manifest, &storage, usize::MAX).is_err());
        // The pointer may name only the GPTQModel storage map.
        let mut pointer = compact.clone();
        pointer["per_module_metadata"] = Value::from("other.json:tensor_storage");
        assert!(check_gptqmodel_manifest(&pointer, &manifest, &storage, usize::MAX).is_err());
        // Unknown keys are still refused.
        let mut extra = manifest.clone();
        extra["head_core_bits"] = Value::from(6.0);
        let error = format!("{:#}", check_gptqmodel_manifest(&compact, &extra, &storage, usize::MAX).unwrap_err());
        assert!(error.contains("unexpected key head_core_bits"), "{error}");
    }
}
