//! Compressed layer residency matching B12x projection-native Trellis storage.
//! No weight dequantization or tier-wide temporary payload is required.
use crate::{OfficialV41Catalog, V41Exl3Manifest, V41Exl3ProjectionKind};
use anyhow::{ensure, Context, Result};
use serde::Serialize;

#[derive(Debug, Clone, Copy, Serialize)]
pub enum V41Exl3Layer {
    Backbone(usize),
    Dspark(usize),
}

#[derive(Debug, Serialize)]
pub struct V41Exl3ResidentBuffer {
    pub name: String,
    /// Logical bytes; an empty projection still gets a 16-byte dummy allocation.
    pub bytes: usize,
    /// Initial native little-endian int32 words, also used for FP32 unit scales.
    pub initial_words: Vec<i32>,
}

#[derive(Debug, Serialize)]
pub struct V41Exl3Load {
    pub tensor: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub expert: Option<usize>,
    pub bytes: usize,
    /// (Buffer index, byte offset). Rotations are read once and copied to each tier.
    pub destinations: Vec<(usize, usize)>,
}

fn false_value(value: &bool) -> bool { !*value }

/// The decoder tier holding width key `bits`. Tiers are in kernel order, which is not
/// always ascending: MUL1 K2.5 + K3 uses [25, 3].
fn tier_index(tiers: &[usize], bits: usize) -> Option<usize> {
    tiers.iter().position(|&tier| tier == bits)
}

fn is_mcg_codebook(codebook: &cuteafd_loader_io::formats::exl3_storage::Exl3Codebook) -> bool {
    *codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg
}

/// The resident buffer holding the one sign vector of a layer whose gate / up inputs rotate in
/// blocks wider than 128. The mix of the layer's rows applies it; the kernels' own gate / up sign
/// tables are then ones (`Exl3Weights::prepare_wide_input`).
pub const INPUT_MIX_SIGNS: &str = "input_mix_suh";
/// What the names of the input mix programs start with.
pub const INPUT_MIX_PREFIX: &str = "expert_reply_exl3_input_mix_h";
/// The exported program that mixes rows of `hidden` values for an input rotation of `rotation`.
pub fn input_mix_program(hidden: usize, rotation: usize) -> String { format!("{INPUT_MIX_PREFIX}{hidden}_r{rotation}") }

fn narrow(rotation: &usize) -> bool { *rotation == 128 }

#[derive(Debug, Serialize)]
pub struct V41Exl3Residency {
    pub layer: V41Exl3Layer,
    pub world: usize,
    pub rank: usize,
    #[serde(skip_serializing_if = "is_mcg_codebook")]
    pub codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook,
    /// The E2 Ergo native rank GEMM consumes exact H128-unit-major resident
    /// trellis payloads. Source bytes are still read in ordinary K16/N16 order;
    /// the loader/push finalizer rearranges them before publishing readiness.
    #[serde(skip_serializing_if = "false_value")]
    pub ergo_unit_major: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ling_slice: Option<crate::family_options::LingLayerSlice>,
    /// Phase 1a Ergo Spark grouped MUL1 K45 resident ABI: ordinary K16/N16
    /// packed K4 payloads stored once under tier 0 with an empty K5 decoder
    /// slot, 7-row compact `RankUnits::Rotated` descriptors (`2*E` stride),
    /// two intermediate rotation slots (`up`/`down`), no `gate_suh` allocation,
    /// and zero unit-major startup transform.
    #[serde(skip_serializing_if = "false_value")]
    pub ergo_spark_grouped: bool,
    pub intermediate_start: usize,
    pub experts: usize,
    pub intermediate: usize,
    /// The Hadamard block width of every gate / up input. Above 128 the layer carries
    /// [`INPUT_MIX_SIGNS`] and its owner mixes the rows before the routed launch.
    #[serde(skip_serializing_if = "narrow")]
    pub input_rotation: usize,
    pub tiers: Vec<usize>,
    /// Gate/up/down counts for each tier, passed unchanged to native launches.
    pub projection_counts: Vec<[usize; 3]>,
    /// Present only for compact runtime-width storage; legacy even splits stay unchanged.
    #[serde(skip)]
    pub unit_map: Option<cuteafd_core::tp_units::RankUnits>,
    pub buffers: Vec<V41Exl3ResidentBuffer>,
    pub loads: Vec<V41Exl3Load>,
}

impl V41Exl3Residency {
    /// Installed code follows the storage contract, not a directory-name guess.
    pub fn aot_layout(&self) -> String {
        let compact = if self.unit_map.is_some() { "-compact" } else { "" };
        format!("tp{}{compact}-rank{}", self.world, self.rank)
    }

    /// One reusable projection-size startup transform buffer; not persistent.
    pub fn packing_scratch_bytes(&self) -> usize {
        if !self.ergo_unit_major { return 0; }
        self.loads.iter().filter(|load| load.tensor.ends_with(".trellis"))
            .map(|load| load.bytes).max().unwrap_or(0)
    }

    /// The resident packing operation for each payload. The same operation is
    /// used by direct and push loaders, including unequal TP6 source units.
    pub fn packing_jobs(&self) -> Result<Vec<(usize, usize, usize, bool)>> {
        if !self.ergo_unit_major { return Ok(vec![]); }
        use cuteafd_ffi::ergo::{EXL3_WIDTHS, HIDDEN};
        ensure!(self.codebook == cuteafd_loader_io::Exl3Codebook::Mul1 && self.tiers == [4],
            "Ergo unit-major packing requires single-tier K4 MUL1");
        ensure!(self.experts == 256 && self.loads.len() == self.experts * 6,
            "Ergo unit-major packing requires all two-projection expert planes");
        let mut jobs = Vec::with_capacity(self.experts * 2);
        for (expert, loads) in self.loads.chunks_exact(6).enumerate() {
            let width = if let Some(map) = &self.unit_map {
                map.experts[expert].len() * 128
            } else { self.intermediate };
            ensure!(EXL3_WIDTHS.contains(&width), "Ergo exact rank width {width} is not exported");
            for (slot, down) in [(0, false), (3, true)] {
                let load = &loads[slot];
                ensure!(load.tensor.ends_with(".trellis") && load.bytes == HIDDEN * width / 2
                    && load.destinations.len() == 1, "Ergo packed payload extent mismatch");
                let (buffer, offset) = load.destinations[0];
                ensure!(self.buffers.get(buffer).is_some_and(|b|
                    b.name == (if down { "tier0_w2" } else { "tier0_w13" })
                    && offset.checked_add(load.bytes).is_some_and(|end| end <= b.bytes)),
                    "Ergo packed payload exceeds its resident owner");
                jobs.push((buffer, offset, width, down));
            }
        }
        Ok(jobs)
    }

    /// Pointer offsets and payload for the single CUDA arena used by loading.
    /// Rotation vectors are resident once per decoder tier; these buffers also
    /// include descriptors and unit maps absent from checkpoint tensor totals.
    pub fn device_arena_layout(&self) -> std::result::Result<(Vec<usize>, usize), crate::serving_capacity::CacheGeometryError> {
        use crate::serving_capacity::CacheGeometryError::Overflow;
        let mut bytes = 0usize;
        let mut offsets = Vec::with_capacity(self.buffers.len());
        for buffer in &self.buffers {
            bytes = bytes.checked_add(255).ok_or(Overflow("EXL3 arena alignment"))? & !255;
            offsets.push(bytes);
            bytes = bytes.checked_add(buffer.bytes.max(16)).ok_or(Overflow("EXL3 arena payload"))?;
        }
        let page = 2 * 1024 * 1024;
        bytes = bytes.checked_add(page - 1).ok_or(Overflow("EXL3 arena pages"))? / page * page;
        Ok((offsets, bytes))
    }

    pub fn validate_ling_catalog_binding(&self, catalog: &OfficialV41Catalog) -> Result<()> {
        let actual = catalog.exl3().context("missing EXL3 catalog")?
            .ling_slice(self.layer, self.world, self.rank)?;
        ensure!(actual == self.ling_slice, "Ling EXL3 residency/catalog mismatch");
        if let Some(slice) = actual { self.validate_ling_slice(slice)?; }
        Ok(())
    }

    fn validate_ling_slice(&self, slice: crate::family_options::LingLayerSlice) -> Result<()> {
        ensure!(matches!(self.layer, V41Exl3Layer::Backbone(layer) if layer == slice.layer)
            && self.world == slice.world && self.rank == slice.rank
            && self.intermediate_start == slice.first && self.intermediate == slice.width
            && self.unit_map.is_none() && self.codebook == cuteafd_loader_io::Exl3Codebook::Mul1
            && self.tiers == [4] && self.projection_counts == [[self.experts; 3]], "Ling EXL3 resident slice does not match owner");
        Ok(())
    }

    /// Loads per projection, in order: `trellis`, `suh`, `svh`, and for FITQ
    /// its `fitq_srow` row scale.
    pub fn loads_per_projection(&self) -> usize {
        3 + usize::from(self.codebook.is_fitq())
    }

    /// The codebook marker a trellis load's projection stores: its tensor and
    /// the four bytes it must hold (FITQ's is the tier width, so the tier comes
    /// from the load's `tier{t}_w13`/`tier{t}_w2` payload). `None` for other loads.
    pub fn trellis_marker(&self, load: &V41Exl3Load) -> Result<Option<(String, u32)>> {
        let Some(prefix) = load.tensor.strip_suffix(".trellis") else { return Ok(None) };
        let &(buffer, _) = load.destinations.first().context("EXL3 trellis load lacks a destination")?;
        let tier = buffer / 2;
        let payload = self.buffers.get(buffer).map(|b| b.name.as_str());
        ensure!(tier < self.tiers.len()
            && (payload == Some(&format!("tier{tier}_w13")) || payload == Some(&format!("tier{tier}_w2"))),
            "EXL3 trellis load {} lands outside its tier payload", load.tensor);
        Ok(Some((format!("{prefix}.{}", self.codebook.marker()), self.codebook.marker_value(self.tiers[tier]))))
    }

    /// Device payload budget, excluding allocator alignment and execution scratch.
    pub fn bytes(&self) -> usize {
        self.buffers.iter().map(|b| b.bytes.max(16)).sum()
    }

    pub fn staging_bytes(&self) -> usize {
        self.loads.iter().map(|l| l.bytes).max().unwrap_or(0)
    }

    pub fn scratch_bytes(&self, catalog: &OfficialV41Catalog) -> Result<usize> {
        self.validate_ling_catalog_binding(catalog)?;
        self.loads.iter().try_fold(0, |n, load| {
            let scratch = if let Some(map) = &self.unit_map {
                catalog.exl3_tensor_gather(&load.tensor, map,
                    load.expert.context("compact EXL3 load lacks expert")?)?.scratch_bytes()
            } else if let Some(slice) = self.ling_slice {
                self.validate_ling_slice(slice)?;
                catalog.exl3_tensor_slice_for_ling(&load.tensor, slice)?.scratch_bytes()
            } else {
                catalog.exl3_tensor_slice(&load.tensor, self.world, self.rank)?.scratch_bytes()
            };
            Ok(n.max(scratch))
        })
    }

    /// Read one independent job into caller-owned pinned staging. Compressed
    /// bytes retain their checkpoint layout; destinations can be uploaded on
    /// the caller's stream before reusing this staging slot.
    pub fn read_into(
        &self,
        catalog: &OfficialV41Catalog,
        index: usize,
        staging: &mut [u8],
        scratch: &mut [u8],
    ) -> Result<usize> {
        self.validate_ling_catalog_binding(catalog)?;
        let load = self
            .loads
            .get(index)
            .context("EXL3 load index out of range")?;
        if let Some((name, expected)) = self.trellis_marker(load)? {
            let mut marker = [0u8; 4];
            if let Some(slice) = self.ling_slice {
                self.validate_ling_slice(slice)?;
                catalog.read_exl3_tensor_into_slice(&name, slice, &mut marker, &mut [])?;
            } else {
                catalog.read_exl3_tensor_into(&name, self.world, self.rank, &mut marker, &mut [])?;
            }
            ensure!(
                u32::from_le_bytes(marker) == expected,
                "unsupported EXL3 {} marker for {name}",
                self.codebook.marker().to_ascii_uppercase()
            );
        }
        let source = if let Some(map) = &self.unit_map {
            ensure!(staging.len() >= load.bytes, "compact EXL3 staging too small");
            catalog.read_exl3_tensor_units_into(&load.tensor, map,
                load.expert.context("compact EXL3 load lacks expert")?, staging, scratch)?
        } else if let Some(slice) = self.ling_slice {
            self.validate_ling_slice(slice)?;
            catalog.read_exl3_tensor_into_slice(&load.tensor, slice, staging, scratch)?
        } else {
            catalog.read_exl3_tensor_into(&load.tensor, self.world, self.rank, staging, scratch)?
        };
        // Only a compact load is padded: the others must read exactly the admitted bytes.
        let padded = if self.unit_map.is_some() { load.bytes } else { source };
        ensure!(padded == load.bytes, "EXL3 residency/read size mismatch");
        finish_exl3_load(self.codebook, &load.tensor, staging, source, padded)
    }
}

/// Checks the source bytes of one EXL3 load in `staging[..source]`, then zero-pads a compact load up to `padded`.
/// FITQ input signs (`.suh`) are checked as read, before the padding: FITQ stores no input-channel scales, so each
/// is exactly +-1. FITQ row scales (`.fitq_srow`) are validated at their declared precision (F16 or F32), and every
/// rotation sign record must be finite F16. Returns `padded`.
pub fn finish_exl3_load(codebook: cuteafd_loader_io::Exl3Codebook, tensor: &str, staging: &mut [u8], source: usize,
    padded: usize) -> Result<usize> {
    ensure!(source <= padded, "compact EXL3 source exceeds admitted load");
    ensure!(padded <= staging.len(), "compact EXL3 staging too small");
    if codebook.is_fitq() {
        if let Some(stem) = tensor.strip_suffix(".suh") {
            cuteafd_loader_io::formats::dense_trellis::validate_fitq_input_signs(stem, &staging[..source])?;
        }
    }
    // Rotations retain the compiled maximum width, while compressed
    // weights have no padding. Zero scales make missing H128 blocks inert.
    staging[source..padded].fill(0);
    if let Some(stem) = tensor.strip_suffix(".fitq_srow") {
        cuteafd_loader_io::formats::dense_trellis::validate_fitq_row_scale(stem, &staging[..source], codebook)?;
    } else if !tensor.ends_with(".trellis") {
        ensure!(
            staging[..padded]
                .chunks_exact(2)
                .all(|v| u16::from_le_bytes([v[0], v[1]]) & 0x7c00 != 0x7c00),
            "non-finite EXL3 rotation in {}",
            tensor
        );
    }
    Ok(padded)
}

/// Checkpoint descriptor for per-expert output RMSNorm applied before routing weights.
#[derive(Debug, Clone, PartialEq)]
pub struct ExpertOutputNormDescriptor {
    /// Pattern locating each routed layer's scale/weight tensor (with `{layer}`).
    pub tensor_pattern: String,
    /// True for centered `1 + weight` parameterizations; false when stored values scale directly.
    pub add_one: bool,
    /// RMS normalization epsilon specified by the checkpoint family.
    pub eps: f64,
}

impl OfficialV41Catalog {
    /// Per-expert output RMSNorm descriptor when the checkpoint carries one
    /// (Ergo's `expert_output_norm.scale` with direct scaling and `eps=1e-12`, or
    /// Muse Spark's centered `post_expert_norm.weight` with `1 + weight` and `eps=1e-8`).
    pub fn per_expert_output_norm_descriptor(&self) -> Option<ExpertOutputNormDescriptor> {
        let first_layer = self.routed_experts().first_layer;
        let ergo_name = format!("layers.{first_layer}.feed_forward.expert_output_norm.scale");
        if self.tensor(&ergo_name).is_ok() || self.has_indexed_tensor(&ergo_name) {
            return Some(ExpertOutputNormDescriptor {
                tensor_pattern: "layers.{layer}.feed_forward.expert_output_norm.scale".into(),
                add_one: false,
                eps: 1e-12,
            });
        }
        let name = self.post_expert_norm_name(first_layer)?;
        self.tensor(&name).ok()?;
        let down = self.exl3()?.naming.projection(false, first_layer, 0, V41Exl3ProjectionKind::Down)?;
        let prefix = down.split_once(".experts.")?.0
            .replacen(&format!("layers.{first_layer}"), "layers.{layer}", 1);
        Some(ExpertOutputNormDescriptor {
            tensor_pattern: format!("{prefix}.experts.post_expert_norm.weight"),
            add_one: true,
            eps: 1e-8,
        })
    }

    /// Whether routed experts carry a per-expert output norm applied on the
    /// coordinator before weighting partial replies.
    pub fn per_expert_output_norm(&self) -> bool {
        // One binary search on the first routed layer's norm name (the catalog is
        // sorted); planners call this per layer and rank, so never scan.
        self.per_expert_output_norm_descriptor().is_some()
    }

    /// `...layers.L.mlp.experts.post_expert_norm.weight` in the checkpoint's EXL3 naming.
    fn post_expert_norm_name(&self, layer: usize) -> Option<String> {
        let manifest = self.exl3()?;
        let down = manifest.naming.projection(false, layer, 0, V41Exl3ProjectionKind::Down)?;
        down.split_once(".experts.").map(|(prefix, _)| format!("{prefix}.experts.post_expert_norm.weight"))
    }

    /// The checkpoint's Spark residency for `rank` of `world`: the balanced
    /// intermediate split (every family; a per-expert output norm moves to the
    /// coordinator's combine).
    pub fn exl3_spark_residency(&self, layer: V41Exl3Layer, world: usize, rank: usize) -> Result<V41Exl3Residency> {
        self.exl3().context("EXL3 residency requires a routed EXL3 checkpoint")?
            .balanced_residency(layer, world, rank)
    }

    pub fn exl3_spark_residency_with_mode(
        &self,
        layer: V41Exl3Layer,
        world: usize,
        rank: usize,
        mode: cuteafd_core::ErgoSparkExl3Mode,
    ) -> Result<V41Exl3Residency> {
        self.exl3().context("EXL3 residency requires a routed EXL3 checkpoint")?
            .balanced_residency_with_mode(layer, world, rank, mode)
    }
}

#[derive(Debug, Default)]
pub struct ResidentBytesCache(std::sync::Mutex<std::collections::BTreeMap<ResidentBytesKey, u64>>);

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct ResidentBytesKey {
    world: usize,
    rank: usize,
    codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook,
    hidden: usize,
    intermediate: usize,
    experts: usize,
    tiers: Vec<usize>,
    compact_layer: Option<usize>,
    ling_slice: Option<crate::family_options::LingLayerSlice>,
    balanced: bool,
    /// A wide gate / up rotation adds the layer's mix signs.
    wide_input: bool,
    ergo_spark_mode: cuteafd_core::ErgoSparkExl3Mode,
    projections: Vec<(usize, usize, usize, usize)>,
}

impl V41Exl3Manifest {
    pub fn ling_slice(&self, layer: V41Exl3Layer, world: usize, rank: usize)
        -> Result<Option<crate::family_options::LingLayerSlice>> {
        let Some(cfg) = &self.ling3 else { return Ok(None); };
        let V41Exl3Layer::Backbone(layer) = layer else { anyhow::bail!("Ling EXL3 has no draft owner"); };
        ensure!(self.codebook == cuteafd_loader_io::Exl3Codebook::Mul1 && self.decoder_tiers == [4, 5]
            && self.experts.intermediate == cfg.moe_intermediate && self.experts.hidden == cfg.hidden
            && self.experts.experts == cfg.experts, "Ling EXL3 descriptor disagrees with config");
        Ok(Some(crate::family_options::LingLayerSlice::from_meta(cfg, layer, world, rank)?))
    }

    fn default_ergo_spark_mode(&self, world: usize) -> Result<cuteafd_core::ErgoSparkExl3Mode> {
        if self.experts.geometry()?.family() == Some("ergo") {
            cuteafd_core::resolve_ergo_spark_exl3_mode(true, world).map_err(anyhow::Error::msg)
        } else {
            Ok(cuteafd_core::ErgoSparkExl3Mode::Rank)
        }
    }

    /// Exact arena bytes without rebuilding load jobs for every admission shape.
    /// The key contains header geometry, not tensor names or a mutable manifest's address.
    pub fn resident_arena_bytes(&self, layer: V41Exl3Layer, world: usize, rank: usize, balanced: bool) -> Result<u64> {
        let mode = if balanced { self.default_ergo_spark_mode(world)? } else { cuteafd_core::ErgoSparkExl3Mode::Rank };
        self.resident_arena_bytes_with_mode(layer, world, rank, balanced, mode)
    }

    pub fn resident_arena_bytes_with_mode(
        &self,
        layer: V41Exl3Layer,
        world: usize,
        rank: usize,
        balanced: bool,
        mode: cuteafd_core::ErgoSparkExl3Mode,
    ) -> Result<u64> {
        let key = self.resident_bytes_key(layer, world, rank, balanced, mode)?;
        self.resident_bytes_for_key(layer, key)
    }

    /// Validate the mutable header signature once, then use the exact native
    /// residency builder for every distinct rank that is not already cached.
    pub fn resident_arena_bytes_all_ranks(&self, layer: V41Exl3Layer, world: usize, balanced: bool) -> Result<Vec<u64>> {
        let mode = if balanced { self.default_ergo_spark_mode(world)? } else { cuteafd_core::ErgoSparkExl3Mode::Rank };
        self.resident_arena_bytes_all_ranks_with_mode(layer, world, balanced, mode)
    }

    pub fn resident_arena_bytes_all_ranks_with_mode(
        &self,
        layer: V41Exl3Layer,
        world: usize,
        balanced: bool,
        mode: cuteafd_core::ErgoSparkExl3Mode,
    ) -> Result<Vec<u64>> {
        let signature = self.resident_bytes_key(layer, world, 0, balanced, mode)?;
        (0..world).map(|rank| {
            let mut key = signature.clone();
            key.rank = rank;
            key.ling_slice = self.ling_slice(layer, world, rank)?;
            self.resident_bytes_for_key(layer, key)
        }).collect()
    }

    fn resident_bytes_key(
        &self,
        layer: V41Exl3Layer,
        world: usize,
        rank: usize,
        balanced: bool,
        mode: cuteafd_core::ErgoSparkExl3Mode,
    ) -> Result<ResidentBytesKey> {
        ensure!((1..=8).contains(&world) && rank < world, "invalid EXL3 TP rank/world");
        let (draft, index, experts) = match layer {
            V41Exl3Layer::Backbone(index) => {
                if index < self.experts.layers { (false, index, self.experts.experts) } else {
                    ensure!(self.experts.draft_experts == self.experts.experts && index - self.experts.layers < self.experts.draft_stages, "EXL3 backbone layer out of range");
                    (true, index - self.experts.layers, self.experts.draft_experts)
                }
            }
            V41Exl3Layer::Dspark(index) => {
                ensure!(index < self.experts.draft_stages, "EXL3 dSpark stage out of range");
                (true, index, self.experts.draft_experts)
            }
        };
        ensure!((1..=1024).contains(&experts), "EXL3 supports 1..1024 routed experts");
        if balanced && self.experts.intermediate / 128 % world != 0 {
            ensure!(!draft, "compact EXL3 draft placement is not qualified");
        }
        let kinds = V41Exl3ProjectionKind::for_gated(self.experts.activation.is_gated());
        let mut wide_input = false;
        let projections = (0..experts).flat_map(|expert| kinds.iter().copied().map(move |kind| (expert, kind)))
            .map(|(expert, kind)| {
                let name = self.naming.projection(draft, index, expert, kind)
                    .with_context(|| format!("missing EXL3 projection naming for {kind:?}"))?;
                let p = self.projections.get(&name)
                    .context("missing EXL3 resident projection")?;
                wide_input |= p.input_rotation != 128;
                Ok((p.kind.slot(), p.bits, p.input_features, p.output_features))
            }).collect::<Result<Vec<_>>>()?;
        let ling_slice = self.ling_slice(layer, world, rank)?;
        let effective_mode = if balanced && self.experts.geometry()?.family() == Some("ergo") {
            mode
        } else {
            cuteafd_core::ErgoSparkExl3Mode::Rank
        };
        Ok(ResidentBytesKey { world, rank, codebook: self.codebook, hidden: self.experts.hidden,
            intermediate: self.experts.intermediate, experts, tiers: self.tiers_for(draft).to_vec(),
            compact_layer: (ling_slice.is_none() && balanced && self.experts.intermediate / 128 % world != 0).then_some(index),
            ling_slice, balanced, wide_input, ergo_spark_mode: effective_mode, projections })
    }

    fn resident_bytes_for_key(&self, layer: V41Exl3Layer, key: ResidentBytesKey) -> Result<u64> {
        if let Some(bytes) = self.resident_bytes.0.lock().expect("EXL3 byte cache poisoned").get(&key) {
            return Ok(*bytes);
        }
        let (world, rank) = (key.world, key.rank);
        let plan = if key.balanced {
            self.balanced_residency_with_mode(layer, world, rank, key.ergo_spark_mode)?
        } else {
            self.residency(layer, world, rank)?
        };
        let bytes = plan.device_arena_layout()?.1 as u64;
        self.resident_bytes.0.lock().expect("EXL3 byte cache poisoned").insert(key, bytes);
        Ok(bytes)
    }
    /// Plan whole-unit balanced owned-byte storage.
    /// Divisible geometry returns the legacy plan verbatim, including descriptors.
    pub fn balanced_residency(&self, layer: V41Exl3Layer, world: usize, rank: usize) -> Result<V41Exl3Residency> {
        let mode = self.default_ergo_spark_mode(world)?;
        self.balanced_residency_with_mode(layer, world, rank, mode)
    }

    /// Plan whole-unit balanced owned-byte storage using an explicit Ergo Spark
    /// EXL3 backend selection (`Rank` legacy unit-major vs `Grouped` TP6 K45 MUL1).
    pub fn balanced_residency_with_mode(
        &self,
        layer: V41Exl3Layer,
        world: usize,
        rank: usize,
        mode: cuteafd_core::ErgoSparkExl3Mode,
    ) -> Result<V41Exl3Residency> {
        use cuteafd_core::tp_units::RankUnits;
        let is_ergo = self.experts.geometry()?.family() == Some("ergo");
        if is_ergo {
            mode.validate_ergo(true, world).map_err(anyhow::Error::msg)?;
        }
        let ergo_spark_grouped = is_ergo && mode == cuteafd_core::ErgoSparkExl3Mode::Grouped;
        let mut plan = self.build_residency(layer, world, rank, ergo_spark_grouped)?;
        if plan.ling_slice.is_some() || self.experts.intermediate / 128 % world == 0 {
            ensure!(!ergo_spark_grouped, "Ergo Spark grouped EXL3 requires compact TP6 storage");
            return Ok(plan);
        }
        ensure!(!self.codebook.is_fitq(),
            "compact EXL3 residency does not carry FITQ row scales (TP{world} splits {} H128 units unevenly); \
             FITQ routed experts need an even partition", self.experts.intermediate / 128);
        ensure!(
            matches!(plan.tiers.len(), 1 | 2),
            "compact EXL3 requires a qualified 1- or 2-tier export"
        );
        let V41Exl3Layer::Backbone(index) = layer else {
            anyhow::bail!("compact EXL3 draft placement is not qualified");
        };
        let map = RankUnits::new(cuteafd_core::tp_units::balanced_rule(128, self.experts.intermediate / 128, world),
            plan.experts, self.experts.intermediate, 128, index, world, rank)?;
        let widths: Vec<_> = map.experts.iter().map(|units| units.len() * 128).collect();
        ensure!(widths.iter().all(|&width| width > 0), "compact EXL3 empty expert slice");
        let kinds = V41Exl3ProjectionKind::for_gated(self.experts.activation.is_gated());
        let width = *widths.iter().max().context("compact EXL3 lacks experts")?;
        let stride = plan.experts * plan.tiers.len();
        let mut sizes = vec![[0usize; 3]; plan.tiers.len()];
        let mut offsets = vec![[0usize; 3]; plan.experts];
        for &kind in kinds {
            let projection = kind.slot();
            for expert in 0..plan.experts {
                let name = self.naming.projection(false, index, expert, kind)
                    .with_context(|| format!("missing EXL3 compact projection naming for {kind:?}"))?;
                let p = self.projections.get(&name)
                    .context("missing EXL3 compact projection")?;
                let tier = tier_index(&plan.tiers, p.bits).context("missing compact EXL3 tier")?;
                offsets[expert][projection] = sizes[tier][projection];
                let bytes = (self.experts.hidden / 16).checked_mul(widths[expert] / 16)
                    .and_then(|n| n.checked_mul(cuteafd_loader_io::formats::exl3_storage::tile_bytes(p.bits)))
                    .context("compact EXL3 payload overflow")?;
                sizes[tier][projection] = sizes[tier][projection].checked_add(bytes)
                    .context("compact EXL3 tier size overflow")?;
            }
        }
        let descriptor_bits = if plan.experts <= 512 { 9 } else { 10 };
        let descriptor_index = plan.buffers.iter().position(|b| b.name == "descriptor_map").unwrap();
        let mut descriptors = plan.buffers[descriptor_index].initial_words.clone();
        descriptors.resize(7 * stride, -1);
        for expert in 0..plan.experts {
            descriptors[3 * stride + expert] = i32::try_from(widths[expert])?;
            for &kind in kinds {
                let projection = kind.slot();
                let tier = (descriptors[projection * stride + expert] as usize) >> descriptor_bits;
                if projection == 1 { offsets[expert][projection] += sizes[tier][0]; }
                descriptors[(4 + projection) * stride + expert] = i32::try_from(offsets[expert][projection] / 4)
                    .context("compact EXL3 offset exceeds int32 words")?;
            }
        }
        for (tier, size) in sizes.iter().enumerate() {
            plan.buffers.iter_mut().find(|b| b.name == format!("tier{tier}_w13")).unwrap().bytes = size[0] + size[1];
            plan.buffers.iter_mut().find(|b| b.name == format!("tier{tier}_w2")).unwrap().bytes = size[2];
        }
        plan.buffers[descriptor_index].bytes = descriptors.len() * 4;
        plan.buffers[descriptor_index].initial_words = descriptors;
        plan.buffers.iter_mut().find(|b| b.name == "intermediate_rotations").unwrap().bytes = stride * width * kinds.len() * 2;
        for (expert, loads) in plan.loads.chunks_exact_mut(kinds.len() * 3).enumerate() {
            for (slot, loads) in loads.chunks_exact_mut(3).enumerate() {
                let kind = kinds[slot];
                let projection = kind.slot();
                let name = self.naming.projection(false, index, expert, kind)
                    .with_context(|| format!("missing EXL3 compact projection naming for {kind:?}"))?;
                let p = self.projections.get(&name)
                    .context("missing EXL3 compact projection")?;
                for load in loads {
                    load.expert = Some(expert);
                    if load.tensor.ends_with(".trellis") {
                        load.bytes = cuteafd_loader_io::formats::exl3_storage::trellis_bytes(self.experts.hidden, widths[expert], p.bits);
                        load.destinations[0].1 = offsets[expert][projection];
                    } else {
                        let hidden = (projection < 2 && load.tensor.ends_with(".suh"))
                            || (projection == 2 && load.tensor.ends_with(".svh"));
                        if !hidden {
                            load.bytes = width * 2;
                            for (copy, destination) in load.destinations.iter_mut().enumerate() {
                                destination.1 = ((copy * plan.experts + expert) * kinds.len() + slot) * width * 2;
                            }
                        }
                    }
                }
            }
        }
        plan.intermediate = width;
        plan.intermediate_start = 0;
        plan.unit_map = Some(map);
        Ok(plan)
    }

    pub fn residency(
        &self,
        layer: V41Exl3Layer,
        world: usize,
        rank: usize,
    ) -> Result<V41Exl3Residency> {
        self.build_residency(layer, world, rank, false)
    }

    fn build_residency(
        &self,
        layer: V41Exl3Layer,
        world: usize,
        rank: usize,
        ergo_spark_grouped: bool,
    ) -> Result<V41Exl3Residency> {
        let shape = self.experts;
        let (draft, index, experts) = match layer {
            V41Exl3Layer::Backbone(layer) => {
                if layer < shape.layers { (false, layer, shape.experts) } else {
                    ensure!(shape.draft_experts == shape.experts && layer - shape.layers < shape.draft_stages, "EXL3 backbone layer out of range");
                    (true, layer - shape.layers, shape.draft_experts)
                }
            }
            V41Exl3Layer::Dspark(stage) => {
                ensure!(stage < shape.draft_stages, "EXL3 dSpark stage out of range");
                (true, stage, shape.draft_experts)
            }
        };
        ensure!(
            (1..=1024).contains(&experts),
            "EXL3 supports 1..1024 routed experts"
        );
        let kinds = V41Exl3ProjectionKind::for_gated(self.experts.activation.is_gated());
        let mut projections = Vec::with_capacity(experts);
        for expert in 0..experts {
            let mut row = Vec::new();
            for &kind in kinds {
                let name = self.naming.projection(draft, index, expert, kind)
                    .with_context(|| format!("missing EXL3 projection naming for {kind:?}"))?;
                let p = self
                    .projections
                    .get(&name)
                    .context("missing EXL3 resident projection")?;
                ensure!(
                    p.codebook.supports_routed_code(p.bits),
                    "unsupported EXL3 projection tier"
                );
                row.push(p);
            }
            projections.push(row);
        }
        // One rotation width serves a layer's gate and up (or ungated up) inputs: its rows are mixed once.
        let rotation = projections[0][0].input_rotation;
        for p in projections.iter().flatten().filter(|p| p.kind != V41Exl3ProjectionKind::Down) {
            ensure!(p.input_rotation == rotation, "{}: a {}-wide input rotation in a layer whose first expert states {rotation}",
                p.name, p.input_rotation);
        }
        // Generic mixed EXL3 artifacts retain an empty adjacent decoder tier,
        // including duplicate rotation planes. Ergo's legacy fixed-width rank
        // and RTX local grouped artifacts use single-tier K4 MUL1 unit-major
        // storage (`ergo_unit_major = true`); Ergo Spark grouped mode (`[B1]`)
        // uses ordinary K16/N16 payloads with the two-decoder `[4, 5]` ABI
        // (actual K4 payload stored once, zero K5 weights, no `gate_suh`).
        let is_ergo = shape.geometry()?.family() == Some("ergo");
        let ergo_unit_major = is_ergo && !ergo_spark_grouped;
        let ling_slice = self.ling_slice(layer, world, rank)?;
        let layer_tiers = self.tiers_for(draft);
        let tiers = if ling_slice.is_some() {
            // Ling binds K4-only class banks. The K45 export accepts a zero
            // K5 extent, so its descriptor and rotation stride is just E.
            vec![4]
        } else if is_ergo {
            ensure!(self.codebook == cuteafd_loader_io::Exl3Codebook::Mul1
                && projections.iter().flatten().all(|projection| projection.bits == 4),
                "Ergo EXL3 residency requires all expert projections K4 MUL1");
            if ergo_spark_grouped {
                ensure!(layer_tiers == [4, 5],
                    "Ergo Spark grouped EXL3 requires [4, 5] two-decoder metadata tiers, got {:?}",
                    layer_tiers);
                layer_tiers.to_vec()
            } else {
                vec![4]
            }
        } else {
            ensure!(!ergo_spark_grouped, "Ergo Spark grouped residency is valid for Ergo geometry only");
            layer_tiers.to_vec()
        };
        let partition = if let Some(slice) = ling_slice { slice.range() }
            else { projections[0][0].intermediate_partition(world, rank)? };
        let width = partition.end - partition.start;
        let hidden = shape.hidden;
        let mut counts = vec![[0; 3]; tiers.len()];
        let stride = experts * tiers.len();
        let descriptor_bits = if experts <= 512 { 9 } else { 10 };
        let mut descriptor = vec![-1; 3 * stride];
        let mut locals = vec![[0; 3]; experts];
        for (expert, row) in projections.iter().enumerate() {
            for p in row {
                let projection = p.kind.slot();
                ensure!(
                    if ling_slice.is_some() {
                        p.codebook == cuteafd_loader_io::Exl3Codebook::Mul1 && p.bits == 4
                            && match p.kind {
                                V41Exl3ProjectionKind::Down => p.input_features == shape.intermediate && p.output_features == hidden,
                                _ => p.output_features == shape.intermediate && p.input_features == hidden,
                            }
                    } else { p.intermediate_partition(world, rank)? == partition },
                    "inconsistent EXL3 intermediate partition"
                );
                let tier = tier_index(&tiers, p.bits)
                    .context("projection decoder absent from checkpoint family")?;
                let local = counts[tier][projection];
                ensure!(
                    local < (1 << descriptor_bits),
                    "EXL3 descriptor local exceeds its width"
                );
                locals[expert][projection] = local;
                descriptor[projection * stride + expert] =
                    ((tier << descriptor_bits) | local) as i32;
                counts[tier][projection] += 1;
            }
        }
        let mut buffers = Vec::new();
        let mut add = |name: String, bytes: usize, initial_words: Vec<i32>| {
            let index = buffers.len();
            buffers.push(V41Exl3ResidentBuffer {
                name,
                bytes,
                initial_words,
            });
            index
        };
        let mut payload_buffers = Vec::new();
        for (tier, bit) in tiers.iter().enumerate() {
            let one = cuteafd_loader_io::formats::exl3_storage::trellis_bytes(hidden, width, *bit);
            let w13 = add(
                format!("tier{tier}_w13"),
                (counts[tier][0] + counts[tier][1]) * one,
                vec![],
            );
            let w2 = add(format!("tier{tier}_w2"), counts[tier][2] * one, vec![]);
            payload_buffers.push([w13, w2]);
        }
        let gate = shape.activation.is_gated().then(|| add("gate_suh".into(), stride * hidden * 2, vec![]));
        let up = add("up_suh".into(), stride * hidden * 2, vec![]);
        // The layer's signs for the cross-block mix of a wide rotation ([`INPUT_MIX_SIGNS`]).
        let mix = (rotation != 128).then(|| add(INPUT_MIX_SIGNS.into(), hidden * 2, vec![]));
        let down = add("down_svh".into(), stride * hidden * 2, vec![]);
        let intermediate = add(
            "intermediate_rotations".into(),
            stride * width * kinds.len() * 2,
            vec![],
        );
        add("descriptor_map".into(), descriptor.len() * 4, descriptor);
        add(
            "global_to_combined".into(),
            experts * 4,
            (0..experts as i32).collect(),
        );
        add("dummy_scales".into(), 4, vec![0]);
        add("unit_scales".into(), experts * 4, vec![0x3f800000; experts]);
        // FITQ binds each tier's native row scales where MCG/MUL1 bind unit
        // scales: FC1 (gate plane, then up) at `slot * width`, FC2 at `slot * hidden`.
        // A Q code tier's tables start with a 16-byte header holding its `fp32(unit) / 2`
        // fixed by the marker. The rows follow the header.
        let fitq = self.codebook.is_fitq();
        let stride = self.codebook.row_scale_bytes(1);
        let srow_buffers = if fitq {
            (0..tiers.len()).map(|tier| {
                let header = cuteafd_loader_io::formats::exl3_storage::fitq_srow_header_bytes(tiers[tier]);
                let words = if header == 0 { Vec::new() } else {
                    let factor = cuteafd_loader_io::formats::exl3_storage::fitq_fixed_factor(tiers[tier])
                        .with_context(|| format!(
                        "FITQ tier {} has no canonical unit",
                        cuteafd_loader_io::formats::exl3_storage::bits_tag(tiers[tier])))?;
                    let mut words = vec![0; header / 4];
                    *words.last_mut().unwrap() = factor as i32;
                    words
                };
                // An empty Q table keeps 16 addressable bytes after its header (SparkInfer
                // fitq_q_bound_row_scales), so the bound row pointer stays inside the buffer.
                let table = |rows: usize| header + if header > 0 && rows == 0 { 16 } else { rows };
                Ok([
                    add(format!("tier{tier}_w13_srow"), table((counts[tier][0] + counts[tier][1]) * width * stride), words.clone()),
                    add(format!("tier{tier}_w2_srow"), table(counts[tier][2] * hidden * stride), words),
                ])
            }).collect::<Result<Vec<_>>>()?
        } else { Vec::new() };
        // Per expert and projection: trellis, suh, svh, then FITQ's fitq_srow.
        let mut loads = Vec::new();
        for (expert, row) in projections.iter().enumerate() {
            for (slot_idx, p) in row.iter().enumerate() {
                let projection = p.kind.slot();
                let tier = tier_index(&tiers, p.bits)
                    .context("projection decoder absent from checkpoint family")?;
                let one = cuteafd_loader_io::formats::exl3_storage::trellis_bytes(hidden, width, p.bits);
                let slot =
                    locals[expert][projection] + if projection == 1 { counts[tier][0] } else { 0 };
                loads.push(V41Exl3Load {
                    tensor: format!("{}.trellis", p.name),
                    expert: None,
                    bytes: one,
                    destinations: vec![(
                        payload_buffers[tier][usize::from(projection == 2)],
                        slot * one,
                    )],
                });
                for suffix in ["suh", "svh"] {
                    let is_hidden =
                        (projection < 2 && suffix == "suh") || (projection == 2 && suffix == "svh");
                    let (buffer, bytes) = if is_hidden {
                        let buffer = match p.kind {
                            V41Exl3ProjectionKind::Gate => gate.expect("gated model has gate_suh"),
                            V41Exl3ProjectionKind::Up => up,
                            V41Exl3ProjectionKind::Down => down,
                        };
                        (buffer, hidden * 2)
                    } else {
                        (intermediate, width * 2)
                    };
                    let mut destinations = (0..tiers.len())
                        .map(|copy| {
                            let global = copy * experts + expert;
                            (
                                buffer,
                                if is_hidden {
                                    global * bytes
                                } else {
                                    (global * kinds.len() + slot_idx) * bytes
                                },
                            )
                        })
                        .collect::<Vec<_>>();
                    let mix_kind = if shape.activation.is_gated() {
                        V41Exl3ProjectionKind::Gate
                    } else {
                        V41Exl3ProjectionKind::Up
                    };
                    if let Some(mix) = mix.filter(|_| expert == 0 && p.kind == mix_kind && suffix == "suh") {
                        destinations.push((mix, 0));
                    }
                    loads.push(V41Exl3Load {
                        tensor: format!("{}.{suffix}", p.name),
                        expert: None,
                        bytes,
                        destinations,
                    });
                }
                if fitq {
                    let outputs = if projection == 2 { hidden } else { width };
                    let header = cuteafd_loader_io::formats::exl3_storage::fitq_srow_header_bytes(p.bits);
                    loads.push(V41Exl3Load {
                        tensor: format!("{}.fitq_srow", p.name),
                        expert: None,
                        bytes: outputs * stride,
                        destinations: vec![(srow_buffers[tier][usize::from(projection == 2)], header + slot * outputs * stride)],
                    });
                }
            }
        }
        Ok(V41Exl3Residency {
            layer,
            world,
            rank,
            codebook: self.codebook,
            ergo_unit_major,
            ling_slice,
            ergo_spark_grouped,
            intermediate_start: partition.start,
            experts,
            intermediate: width,
            input_rotation: rotation, tiers,
            projection_counts: counts,
            unit_map: None,
            buffers,
            loads,
        })
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::{OfficialV41Config, V41Exl3Projection};
    use std::collections::BTreeMap;

    #[test]
    fn fitq_input_signs_are_checked_as_read_before_the_compact_padding() {
        use cuteafd_loader_io::Exl3Codebook;
        let half = |values: &[u16], room: usize| {
            let mut bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>();
            bytes.resize(room, 0xff);
            bytes
        };
        let signs = [0x3c00u16, 0xbc00, 0x3c00, 0xbc00];
        let tensor = "model.layers.0.mlp.experts.0.gate_proj.suh";
        // Valid signs, padded with zeros up to the admitted width.
        let mut staging = half(&signs, 16);
        assert_eq!(finish_exl3_load(Exl3Codebook::Fitq, tensor, &mut staging, 8, 16).unwrap(), 16);
        assert_eq!(staging, half(&signs, 8).into_iter().chain([0; 8]).collect::<Vec<_>>());
        // An input-channel scale (2.0, or a finite 0.5) refuses the load.
        for bad in [0x4000u16, 0x3800] {
            let mut staging = half(&[0x3c00, bad, 0x3c00, 0xbc00], 16);
            let error = finish_exl3_load(Exl3Codebook::Fitq, tensor, &mut staging, 8, 16).unwrap_err().to_string();
            assert!(error.contains("gate_proj.suh[1]") && error.contains("not +-1"), "{error}");
        }
        // Other codebooks store real input scales; other FITQ tensors are not signs.
        for codebook in [Exl3Codebook::Mcg, Exl3Codebook::Mul1] {
            let mut staging = half(&[0x4000, 0x3800, 0x3c00, 0xbc00], 8);
            assert_eq!(finish_exl3_load(codebook, tensor, &mut staging, 8, 8).unwrap(), 8);
        }
        let mut staging = half(&[0x4000, 0x3800], 4);
        finish_exl3_load(Exl3Codebook::Fitq, "model.layers.0.mlp.experts.0.gate_proj.fitq_srow", &mut staging, 4, 4).unwrap();
        // Still refused: a source longer than the admitted load and a non-finite rotation.
        assert!(finish_exl3_load(Exl3Codebook::Mcg, tensor, &mut half(&signs, 16), 10, 8).is_err());
        assert!(finish_exl3_load(Exl3Codebook::Mcg, tensor, &mut half(&[0x7c00], 2), 2, 2).is_err());
    }

    #[test]
    fn memoized_arena_bytes_match_native_plans_and_mutated_headers() -> Result<()> {
        for tiers in [&[2][..], &[2, 3][..], &[4, 5][..]] {
            let mut manifest = fixture_geometry(tiers, 5120, 2304, 16);
            for world in [1, 2, 4, 6] {
                for balanced in [false, true] {
                    let layer = V41Exl3Layer::Backbone(0);
                    let expected = (0..world).map(|rank| {
                        let native = if balanced { manifest.balanced_residency(layer, world, rank)? }
                            else { manifest.residency(layer, world, rank)? };
                        Ok(native.device_arena_layout()?.1 as u64)
                    }).collect::<Result<Vec<_>>>()?;
                    assert_eq!(manifest.resident_arena_bytes_all_ranks(layer, world, balanced)?, expected);
                }
                for rank in 0..world {
                    for balanced in [false, true] {
                        let layer = V41Exl3Layer::Backbone(0);
                        let native = if balanced { manifest.balanced_residency(layer, world, rank)? }
                            else { manifest.residency(layer, world, rank)? };
                        let expected = native.device_arena_layout()?.1 as u64;
                        for _ in 0..2 {
                            assert_eq!(manifest.resident_arena_bytes(layer, world, rank, balanced)?, expected);
                        }
                    }
                }
            }
            // Header mutations cannot reuse a geometry-only or layer-address cache entry.
            for projection in manifest.projections.values_mut() { projection.bits = 5; }
            manifest.decoder_tiers = vec![4, 5];
            let layer = V41Exl3Layer::Backbone(0);
            assert_eq!(manifest.resident_arena_bytes(layer, 1, 0, false)?,
                manifest.residency(layer, 1, 0)?.device_arena_layout()?.1 as u64);
        }
        Ok(())
    }

    #[test]
    fn same_geometry_stage_absolute_ids_match_explicit_draft_residency() -> Result<()> {
        let mut manifest = fixture_geometry(&[2, 3], 7168, 3072, 16);
        manifest.experts.draft_stages = 1;
        manifest.experts.draft_experts = manifest.experts.experts;
        let draft = manifest.projections.values().cloned().map(|mut projection| {
            projection.name = projection.name.replacen("layers.", "mtp.", 1);
            (projection.name.clone(), projection)
        }).collect::<Vec<_>>();
        manifest.projections.extend(draft);
        let absolute = V41Exl3Layer::Backbone(manifest.experts.layers);
        let explicit = V41Exl3Layer::Dspark(0);
        for rank in 0..2 {
            let actual = manifest.residency(absolute, 2, rank)?;
            let expected = manifest.residency(explicit, 2, rank)?;
            assert!(matches!(actual.layer, V41Exl3Layer::Backbone(id) if id == manifest.experts.layers));
            assert_eq!(actual.loads.iter().map(|l| &l.tensor).collect::<Vec<_>>(),
                expected.loads.iter().map(|l| &l.tensor).collect::<Vec<_>>());
            assert!(actual.loads.iter().all(|l| l.tensor.starts_with("mtp.0.")));
            assert_eq!(manifest.resident_arena_bytes(absolute, 2, rank, false)?,
                expected.device_arena_layout()?.1 as u64);
        }
        assert!(manifest.residency(V41Exl3Layer::Backbone(manifest.experts.layers + 1), 2, 0).is_err());
        manifest.experts.draft_experts -= 1;
        assert!(manifest.residency(absolute, 2, 0).is_err());
        assert!(manifest.resident_arena_bytes(absolute, 2, 0, false).is_err());
        Ok(())
    }

    /// A drafter's layer states its own input rotation (#843): wide beside a 128-wide backbone or the reverse, every
    /// rank of it holds mix signs exactly when it is wide itself, and the byte cache keeps the two apart.
    #[test]
    fn draft_layers_rotate_by_their_own_width() -> Result<()> {
        for (backbone, draft) in [(2048, 128), (128, 2048), (2048, 4096), (4096, 4096)] {
            let mut manifest = fixture_geometry(&[2, 3], 4096, 2048, 16);
            manifest.experts.draft_stages = 1;
            manifest.experts.draft_experts = manifest.experts.experts;
            let stages = manifest.projections.values().cloned().map(|mut projection| {
                projection.name = projection.name.replacen("layers.", "mtp.", 1);
                (projection.name.clone(), projection)
            }).collect::<Vec<_>>();
            manifest.projections.extend(stages);
            for (name, projection) in &mut manifest.projections {
                if projection.kind != V41Exl3ProjectionKind::Down {
                    projection.input_rotation = if name.contains("mtp.") { draft } else { backbone };
                }
            }
            assert_eq!(manifest.target_input_rotations(), [backbone], "the fixture stores one target layer");
            for (world, rank) in [(1, 0), (2, 0), (2, 1), (4, 3)] {
                for (layer, width) in [(V41Exl3Layer::Backbone(0), backbone), (V41Exl3Layer::Dspark(0), draft),
                    (V41Exl3Layer::Backbone(manifest.experts.layers), draft)] {
                    let part = manifest.residency(layer, world, rank)?;
                    let signs = part.buffers.iter().filter(|b| b.name == INPUT_MIX_SIGNS).map(|b| b.bytes).collect::<Vec<_>>();
                    assert_eq!((part.input_rotation, signs), (width, vec![4096 * 2; usize::from(width != 128)]),
                        "{layer:?} TP{world} rank {rank}");
                    assert_eq!(manifest.resident_arena_bytes(layer, world, rank, false)?, part.device_arena_layout()?.1 as u64);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn memoized_arena_bytes_preserve_draft_and_expert_validation() -> Result<()> {
        let mut manifest = fixture_geometry(&[2, 3], 5120, 2304, 16);
        manifest.experts.draft_stages = 1;
        manifest.experts.draft_experts = 16;
        let draft = manifest.projections.values().cloned().map(|mut projection| {
            projection.name = projection.name.replacen("layers.", "mtp.", 1);
            (projection.name.clone(), projection)
        }).collect::<Vec<_>>();
        manifest.projections.extend(draft);
        manifest.resident_arena_bytes(V41Exl3Layer::Backbone(0), 4, 0, true)?;
        let layer = V41Exl3Layer::Dspark(0);
        assert!(manifest.balanced_residency(layer, 4, 0).unwrap_err().to_string().contains("draft placement"));
        assert!(manifest.resident_arena_bytes(layer, 4, 0, true).unwrap_err().to_string().contains("draft placement"));
        assert_eq!(manifest.resident_arena_bytes(layer, 2, 0, true)?,
            manifest.balanced_residency(layer, 2, 0)?.device_arena_layout()?.1 as u64);
        for experts in [0, 1025] {
            manifest.experts.draft_experts = experts;
            assert!(manifest.resident_arena_bytes(layer, 2, 0, true).unwrap_err().to_string().contains("1..1024"));
            manifest.experts.experts = experts;
            assert!(manifest.resident_arena_bytes(V41Exl3Layer::Backbone(0), 2, 0, false)
                .unwrap_err().to_string().contains("1..1024"));
        }
        Ok(())
    }

    #[test]
    fn compact_owned_payloads_match_offsets_and_even_layouts_are_unchanged() -> Result<()> {
        for (hidden, intermediate, experts, tiers) in [
            (5120, 2304, 384, [3, 4]), (6144, 2048, 256, [4, 5]),
            (2560, 640, 512, [4, 5]),
        ] {
            for world in [2, 3, 4, 6].into_iter().filter(|&world| world <= intermediate / 128) {
                let manifest = fixture_geometry(&tiers, hidden, intermediate, experts);
                let units = intermediate / 128;
                let mut total_weights = 0;
                let mut resident_bytes = Vec::new();
                let mut allocated_bytes = Vec::new();
                for rank in 0..world {
                    let old = manifest.residency(V41Exl3Layer::Backbone(0), world, rank)?;
                    let plan = manifest.balanced_residency(V41Exl3Layer::Backbone(0), world,
                        rank)?;
                    if units % world == 0 {
                        assert_eq!(serde_json::to_value(&plan)?, serde_json::to_value(&old)?);
                        assert!(plan.unit_map.is_none());
                        assert_eq!(plan.aot_layout(), format!("tp{world}-rank{rank}"));
                    } else {
                        assert_eq!(plan.aot_layout(), format!("tp{world}-compact-rank{rank}"));
                        let map = plan.unit_map.as_ref().unwrap();
                        let stride = plan.experts * plan.tiers.len();
                        let descriptor = &plan.buffers.iter().find(|b| b.name == "descriptor_map").unwrap().initial_words;
                        assert_eq!(descriptor.len(), 7 * stride);
                        for (expert, loads) in plan.loads.chunks_exact(9).enumerate() {
                            assert_eq!(descriptor[3 * stride + expert] as usize, map.experts[expert].len() * 128);
                            for (projection, loads) in loads.chunks_exact(3).enumerate() {
                                let load = &loads[0];
                                assert_eq!(load.expert, Some(expert));
                                assert_eq!(load.destinations[0].1, descriptor[(4 + projection) * stride + expert] as usize * 4);
                                let tier = descriptor[projection * stride + expert] >> 9;
                                assert_eq!(load.bytes, hidden * map.experts[expert].len() * 128 * plan.tiers[tier as usize] / 8);
                            }
                        }
                    }
                    for (buffer_id, buffer) in plan.buffers.iter().enumerate().filter(|(_, b)|
                        b.name.ends_with("_w13") || b.name.ends_with("_w2")) {
                        let mut spans: Vec<_> = plan.loads.iter().flat_map(|load| load.destinations.iter()
                            .filter(move |(index, _)| *index == buffer_id)
                            .map(move |(_, offset)| (*offset, *offset + load.bytes))).collect();
                        spans.sort_unstable();
                        let mut end = 0;
                        for (start, next) in spans { assert_eq!(start, end); end = next; }
                        assert_eq!(end, buffer.bytes);
                        total_weights += buffer.bytes;
                    }
                    resident_bytes.push((old.bytes(), plan.bytes()));
                    allocated_bytes.push((old.device_arena_layout()?.1, plan.device_arena_layout()?.1));
                }
                let source_weights: usize = manifest.projections.values().map(|p| p.trellis_bytes()).sum();
                assert_eq!(total_weights, source_weights);
                if units % world != 0 {
                    // Balancing redistributes storage: small legacy ranks grow,
                    // while the maximum rank (the admission bottleneck) shrinks.
                    assert!(resident_bytes.iter().map(|(_, new)| new).max()
                        < resident_bytes.iter().map(|(old, _)| old).max());
                    assert!(allocated_bytes.iter().map(|(_, new)| new).max()
                        < allocated_bytes.iter().map(|(old, _)| old).max());
                } else {
                    assert!(allocated_bytes.iter().all(|(old, new)| old == new));
                }
                eprintln!("EXL3 H{hidden}/I{intermediate}/E{experts} TP{world} payload bytes old/compact: {resident_bytes:?}");
                eprintln!("EXL3 H{hidden}/I{intermediate}/E{experts} TP{world} allocated arena bytes old/compact: {allocated_bytes:?}");
            }
        }
        Ok(())
    }

    #[test]
    fn device_arena_preserves_pointer_alignment_and_bounds() {
        let mut plan = fixture(&[4, 5]).residency(V41Exl3Layer::Backbone(0), 1, 0).unwrap();
        let (offsets, bytes) = plan.device_arena_layout().unwrap();
        assert_eq!(bytes % (2 * 1024 * 1024), 0);
        let mut end = 0;
        for (&offset, buffer) in offsets.iter().zip(&plan.buffers) {
            assert_eq!(offset % 256, 0);
            assert!(offset >= end && offset - end < 256);
            end = offset + buffer.bytes.max(16);
        }
        assert!(bytes >= end && bytes - end < 2 * 1024 * 1024);
        plan.buffers[0].bytes = usize::MAX;
        assert!(plan.device_arena_layout().is_err());
    }

    fn fixture(tiers: &[usize]) -> V41Exl3Manifest {
        fixture_geometry(tiers, 5120, 2304, 384)
    }

    pub fn fixture_geometry(tiers: &[usize], hidden: usize, intermediate: usize, experts: usize) -> V41Exl3Manifest {
        let config = OfficialV41Config::from_json(include_bytes!("../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json")).unwrap();
        let mut shape = crate::families::deepseek_v41::v41_catalog::v41_routed_shape(&config);
        shape.hidden = hidden;
        shape.intermediate = intermediate;
        shape.experts = experts;
        let mut projections = BTreeMap::new();
        for expert in 0..experts {
            for (index, (name, kind)) in [
                ("w1", V41Exl3ProjectionKind::Gate),
                ("w3", V41Exl3ProjectionKind::Up),
                ("w2", V41Exl3ProjectionKind::Down),
            ]
            .into_iter()
            .enumerate()
            {
                let name = format!("layers.0.ffn.experts.{expert}.{name}");
                projections.insert(
                    name.clone(),
                    V41Exl3Projection {
                        input_rotation: 128,
                        name,
                        kind,
                        codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg,
                        bits: tiers[(expert + index) % tiers.len()],
                        input_features: if index == 2 { intermediate } else { hidden },
                        output_features: if index == 2 { hidden } else { intermediate },
                    },
                );
            }
        }
        V41Exl3Manifest {
            experts: shape,
            naming: crate::V41Exl3Naming::CheckpointNative,
            codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg,
            // FITQ-only markers form no MCG family; `fitq_fixture` resolves its own.
            decoder_tiers: crate::families::deepseek_v41::v41_exl3::decoder_family(&projections).unwrap_or_default(),
            draft_decoder_tiers: None,
            projections,
            storage: cuteafd_loader_io::formats::exl3_storage::Exl3StorageSource::GptqModel,
            ling3: None,
            resident_bytes: Default::default(),
        }
    }

    #[test]
    fn kimi_descriptors_preserve_high_expert_ids_in_both_tiers() {
        for tier in 0..2 {
            let mut manifest = fixture(&[2, 3]);
            manifest.experts.experts = 896;
            manifest.experts.hidden = 3584;
            manifest.experts.intermediate = 3072;
            manifest.experts.topk = 16;
            manifest.projections.clear();
            for expert in 0..896 {
                for (suffix, kind) in [
                    ("w1", V41Exl3ProjectionKind::Gate),
                    ("w3", V41Exl3ProjectionKind::Up),
                    ("w2", V41Exl3ProjectionKind::Down),
                ] {
                    let name = format!("layers.0.ffn.experts.{expert}.{suffix}");
                    let down = suffix == "w2";
                    manifest.projections.insert(
                        name.clone(),
                        V41Exl3Projection {
                            input_rotation: 128,
                            name,
                            kind,
                            codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg,
                            bits: 2 + tier,
                            input_features: if down { 3072 } else { 3584 },
                            output_features: if down { 3584 } else { 3072 },
                        },
                    );
                }
            }
            for (world, rank) in [(1, 0), (6, 0), (6, 5)] {
                let plan = manifest
                    .residency(V41Exl3Layer::Backbone(0), world, rank)
                    .unwrap();
                assert_eq!(plan.intermediate, 3072 / world);
                let descriptor = &plan
                    .buffers
                    .iter()
                    .find(|b| b.name == "descriptor_map")
                    .unwrap()
                    .initial_words;
                for projection in 0..3 {
                    for expert in [0, 511, 512, 895] {
                        assert_eq!(
                            descriptor[projection * 1792 + expert],
                            ((tier << 10) | expert) as i32
                        );
                    }
                    assert!(descriptor[projection * 1792 + 896..(projection + 1) * 1792]
                        .iter()
                        .all(|&v| v == -1));
                }
            }
        }
    }

    #[test]
    fn mixed_and_uniform_payload_destinations_cover_buffers_without_overlap() {
        for tiers in [&[2][..], &[3], &[4], &[5], &[3, 4]] {
            let manifest = fixture(tiers);
            for world in [1, 2, 3, 4] {
                let mut total_width = 0;
                for rank in 0..world {
                    let plan = manifest
                        .residency(V41Exl3Layer::Backbone(0), world, rank)
                        .unwrap();
                    total_width += plan.intermediate;
                    let mut spans = vec![Vec::new(); plan.buffers.len()];
                    for job in &plan.loads {
                        for &(buffer, offset) in &job.destinations {
                            assert_eq!(offset % 16, 0);
                            spans[buffer].push(offset..offset + job.bytes);
                        }
                    }
                    for (buffer, spans) in plan.buffers.iter().zip(&mut spans) {
                        spans.sort_by_key(|span| span.start);
                        let mut cursor = buffer.initial_words.len() * 4;
                        for span in spans {
                            assert_eq!(span.start, cursor, "{}", buffer.name);
                            cursor = span.end;
                        }
                        assert_eq!(cursor, buffer.bytes, "{}", buffer.name);
                    }
                    assert_eq!(plan.loads.len(), 384 * 9);
                    for projection in 0..3 {
                        assert_eq!(
                            plan.projection_counts
                                .iter()
                                .map(|c| c[projection])
                                .sum::<usize>(),
                            384
                        );
                    }
                    let payload: usize = plan
                        .buffers
                        .iter()
                        .filter(|b| b.name.starts_with("tier"))
                        .map(|b| b.bytes)
                        .sum();
                    let expected: usize = manifest
                        .projections
                        .values()
                        .map(|p| 5120 * plan.intermediate * p.bits / 8)
                        .sum();
                    assert_eq!(payload, expected);
                }
                assert_eq!(total_width, 2304);
            }
        }
    }

    /// Every expert's gate, up and down `suh` is its own load into its own row: gate / up at
    /// `(copy * experts + expert) * hidden` of `gate_suh` / `up_suh`, down in its own rows of
    /// `intermediate_rotations`. The A16 kernels read these rows per expert, so per-expert input
    /// scales (FITQp routed down, and the research per-expert gate / up option, #797) load as
    /// stored; only shared-rotation A8 prefill needs equal gate / up rows (checked at bind).
    #[test]
    fn every_expert_loads_its_own_suh_rows() {
        let (hidden, experts) = (5120, 384);
        for tiers in [&[4][..], &[3, 4]] {
            let manifest = fixture(tiers);
            // One copy of every suh per decoder tier (a uniform checkpoint keeps its empty adjacent tier).
            let copies = manifest.decoder_tiers().len();
            let plan = manifest.residency(V41Exl3Layer::Backbone(0), 1, 0).unwrap();
            let name = |index: usize| plan.buffers[index].name.as_str();
            let mut down_rows = std::collections::BTreeSet::new();
            for expert in 0..experts {
                for (projection, buffer) in [("w1", "gate_suh"), ("w3", "up_suh"), ("w2", "intermediate_rotations")] {
                    let tensor = format!("layers.0.ffn.experts.{expert}.{projection}.suh");
                    let load = plan.loads.iter().find(|load| load.tensor == tensor).unwrap_or_else(|| panic!("{tensor}"));
                    assert_eq!(load.destinations.len(), copies, "{tensor}");
                    for (copy, &(index, offset)) in load.destinations.iter().enumerate() {
                        assert_eq!(name(index), buffer, "{tensor}");
                        if projection == "w2" {
                            assert!(down_rows.insert(offset), "{tensor} shares a down suh row");
                        } else {
                            assert_eq!((load.bytes, offset), (hidden * 2, (copy * experts + expert) * hidden * 2), "{tensor}");
                        }
                    }
                }
            }
            assert_eq!(down_rows.len(), experts * copies);
        }
    }

    #[test]
    fn missing_layer_and_bad_partitions_are_rejected() {
        let manifest = fixture(&[3, 4]);
        assert!(manifest
            .residency(V41Exl3Layer::Backbone(40), 1, 0)
            .is_err());
        assert!(manifest.residency(V41Exl3Layer::Dspark(3), 1, 0).is_err());
        // TP3 and TP6 are exact whole-block splits; reject invalid ranks/worlds.
        assert!(manifest.residency(V41Exl3Layer::Backbone(0), 3, 3).is_err());
        assert!(manifest.residency(V41Exl3Layer::Backbone(0), 6, 6).is_err());
        assert!(manifest.residency(V41Exl3Layer::Backbone(0), 9, 0).is_err());
        assert!(manifest.residency(V41Exl3Layer::Backbone(0), 4, 4).is_err());
    }

    /// Whole-block TP3/TP6 shards tile 2304 channels without TP4's unequal split.
    #[test]
    fn tp3_tp6_residency_is_disjoint_and_equal() {
        for tiers in [&[2, 3][..], &[3, 4]] {
            let manifest = fixture(tiers);
            let full = manifest
                .residency(V41Exl3Layer::Backbone(0), 1, 0)
                .unwrap();
            let full_payload: usize = full
                .buffers
                .iter()
                .filter(|b| b.name.starts_with("tier"))
                .map(|b| b.bytes)
                .sum();
            for world in [3, 6] {
                let width = 2304 / world;
                let shard_payload: Vec<usize> = (0..world)
                    .map(|rank| {
                        let plan = manifest
                            .residency(
                                V41Exl3Layer::Backbone(0),
                                world,
                                rank,
                            )
                            .unwrap();
                        assert_eq!(
                            (plan.world, plan.rank),
                            (world, rank)
                        );
                        assert_eq!(plan.intermediate, width);
                        assert_eq!(plan.intermediate_start, rank * width);
                        assert_eq!(plan.tiers, tiers);
                        plan.buffers
                            .iter()
                            .filter(|b| b.name.starts_with("tier"))
                            .map(|b| b.bytes)
                            .sum()
                    })
                    .collect();
                assert!(shard_payload.iter().all(|&bytes| bytes == shard_payload[0]));
                assert_eq!(shard_payload.iter().sum::<usize>(), full_payload);
            }
        }
    }
    #[test]
    fn layer_subsets_keep_checkpoint_family_and_exact_payloads() {
        for family in [&[3, 4][..], &[2, 5]] {
            let mut manifest = fixture(&family[..1]);
            let original: Vec<_> = manifest.projections.values().cloned().collect();
            for (layer, &bits) in family.iter().enumerate().skip(1) {
                for mut p in original.clone() {
                    p.name = p.name.replacen("layers.0.", &format!("layers.{layer}."), 1);
                    p.bits = bits;
                    manifest.projections.insert(p.name.clone(), p);
                }
            }
            manifest.decoder_tiers =
                crate::families::deepseek_v41::v41_exl3::decoder_family(&manifest.projections).unwrap();
            for world in [1, 2, 3, 4] {
                for rank in 0..world {
                    for (layer, &bits) in family.iter().enumerate() {
                        let plan = manifest
                            .residency(V41Exl3Layer::Backbone(layer), world, rank)
                            .unwrap();
                        assert_eq!(plan.tiers, family);
                        for (tier, counts) in plan.projection_counts.iter().enumerate() {
                            assert_eq!(*counts, [if tier == layer { 384 } else { 0 }; 3]);
                        }
                        let payload: usize = plan
                            .buffers
                            .iter()
                            .filter(|b| b.name.starts_with("tier"))
                            .map(|b| b.bytes)
                            .sum();
                        assert_eq!(payload, 384 * 3 * 5120 * plan.intermediate * bits / 8);
                        let descriptor = plan
                            .buffers
                            .iter()
                            .find(|b| b.name == "descriptor_map")
                            .unwrap();
                        for projection in 0..3 {
                            for expert in 0..384 {
                                assert_eq!(
                                    descriptor.initial_words
                                        [projection * 384 * family.len() + expert],
                                    ((layer << 9) | expert) as i32
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn residency_serialization_omits_mcg_and_records_mul1_codebook() {
        let mcg_manifest = fixture_geometry(&[4, 5], 512, 256, 2);
        let mcg_plan = mcg_manifest.residency(V41Exl3Layer::Backbone(0), 1, 0).unwrap();
        let mcg_json: serde_json::Value = serde_json::to_value(&mcg_plan).unwrap();
        assert!(mcg_json.get("codebook").is_none());

        let mut mul1_manifest = fixture_geometry(&[4, 5], 512, 256, 2);
        mul1_manifest.codebook = cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1;
        for projection in mul1_manifest.projections.values_mut() {
            projection.codebook = cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1;
        }
        let mul1_plan = mul1_manifest.residency(V41Exl3Layer::Backbone(0), 1, 0).unwrap();
        let mul1_json: serde_json::Value = serde_json::to_value(&mul1_plan).unwrap();
        assert_eq!(mul1_json["codebook"], serde_json::json!("mul1"));
    }

    /// `fixture_geometry` as MC-FITQ: same projections and bits, FITQ codebook.
    fn fitq_fixture(tiers: &[usize], hidden: usize, intermediate: usize, experts: usize) -> V41Exl3Manifest {
        let mut manifest = fixture_geometry(tiers, hidden, intermediate, experts);
        manifest.codebook = cuteafd_loader_io::Exl3Codebook::Fitq;
        for projection in manifest.projections.values_mut() { projection.codebook = cuteafd_loader_io::Exl3Codebook::Fitq; }
        manifest.decoder_tiers = crate::families::deepseek_v41::v41_exl3::decoder_family(&manifest.projections).unwrap();
        manifest
    }

    #[test]
    fn fitq_residency_rejects_plain_integer_tiers() {
        for bits in [2, 3, 5, 6] {
            let mut manifest = fitq_fixture(&[4], 4096, 2048, 8);
            for p in manifest.projections.values_mut() { p.bits = bits; }
            let error = manifest.residency(V41Exl3Layer::Backbone(0), 1, 0).unwrap_err();
            assert!(error.to_string().contains("unsupported EXL3 projection tier"), "{error}");
        }
    }

    #[test]
    fn fitq_explicit_pairs_preserve_order_for_uniform_and_mixed_layers() -> Result<()> {
        use crate::families::deepseek_v41::v41_exl3::decoder_family_preferring;
        use cuteafd_loader_io::Exl3Codebook::{Fitq, FitqF32};
        for pair in cuteafd_ffi::FITQ_ROUTED_PAIRS {
            for occupied in [&pair[..], &pair[..1], &pair[1..]] {
                let mut manifest = fixture_geometry(occupied, 4096, 2048, 8);
                for p in manifest.projections.values_mut() { p.codebook = FitqF32; }
                assert_eq!(decoder_family_preferring(&manifest.projections, pair)?, *pair);
                assert!(decoder_family_preferring(&manifest.projections, &[pair[1], pair[0]]).is_err());
                if occupied == pair {
                    assert_eq!(decoder_family_preferring(&manifest.projections, &[3, 4])?, *pair);
                }
                if *pair == [2020, 2030] {
                    assert_eq!(decoder_family_preferring(&manifest.projections, &[])?, *pair);
                    assert_eq!(cuteafd_loader_io::formats::exl3_storage::tier_tag(pair), "fq2fq3");
                }
                manifest.projections.values_mut().next().unwrap().codebook = Fitq;
                assert!(decoder_family_preferring(&manifest.projections, pair).is_err());
            }
        }
        Ok(())
    }

    #[test]
    fn fitq_flat_half_steps_map_to_canonical_f32_pairs_with_empty_second_tier() -> Result<()> {
        use crate::families::deepseek_v41::v41_exl3::{decoder_family, decoder_family_preferring};
        use cuteafd_loader_io::formats::exl3_storage::{
            fitq_fixed_factor, fitq_srow_header_bytes, FITQ_FQ2, FITQ_FQ3, FITQ_Q2K3P5,
            FITQ_Q3K2P5, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q4K6,
        };
        use cuteafd_loader_io::Exl3Codebook::{Fitq, FitqF32};
        // Established uniform codes accept both FP16 and FP32 row scales.
        for (code, expected) in [
            (FITQ_FQ2, [FITQ_FQ2, FITQ_FQ3]),
            (FITQ_FQ3, [FITQ_FQ2, FITQ_FQ3]),
            (4, [4, FITQ_Q4K6]),
            (FITQ_Q4K6, [4, FITQ_Q4K6]),
        ] {
            for book in [Fitq, FitqF32] {
                let mut manifest = fixture_geometry(&[code], 2048, 512, 8);
                manifest.codebook = book;
                for p in manifest.projections.values_mut() { p.codebook = book; }
                assert_eq!(decoder_family(&manifest.projections)?, expected, "code={code} book={book:?}");
            }
        }
        // Flat half steps (2.5, 3.5, 4.5, 5) map to their canonical exported FITQ 2.0 pair
        // with an empty second tier and require FP32 row scales (FitqF32).
        for (code, expected, occupied_tier) in [
            (FITQ_Q3K2P5, [FITQ_Q3K2P5, FITQ_FQ3], 0usize),
            (FITQ_Q2K3P5, [FITQ_Q2K3P5, 4], 0usize),
            (FITQ_Q3K4P5, [4, FITQ_Q3K4P5], 1usize),
            (FITQ_Q3K5, [4, FITQ_Q3K5], 1usize),
        ] {
            let mut manifest = fixture_geometry(&[code], 2048, 512, 8);
            manifest.codebook = Fitq;
            for p in manifest.projections.values_mut() { p.codebook = Fitq; }
            let err = decoder_family(&manifest.projections).unwrap_err().to_string();
            assert!(err.contains("FP32 row scales"), "FP16 flat {code}: {err}");

            manifest.codebook = FitqF32;
            for p in manifest.projections.values_mut() { p.codebook = FitqF32; }
            manifest.decoder_tiers = decoder_family(&manifest.projections)?;
            assert_eq!(manifest.decoder_tiers(), expected, "flat {code}");
            assert_eq!(decoder_family_preferring(&manifest.projections, &[2, 3, 4, 5])?, expected);
            if code == FITQ_Q3K2P5 {
                assert!(decoder_family_preferring(&manifest.projections, &[2020, 10325, 10325, 2030]).is_err());
            }
            for (world, width) in [(1, 512usize), (2, 256usize)] {
                for rank in 0..world {
                    let plan = manifest.residency(V41Exl3Layer::Backbone(0), world, rank)?;
                    let empty_tier = 1 - occupied_tier;
                    assert_eq!(plan.projection_counts[occupied_tier], [8, 8, 8]);
                    assert_eq!(plan.projection_counts[empty_tier], [0, 0, 0]);
                    for (tier, &tier_bits) in expected.iter().enumerate() {
                        let header = fitq_srow_header_bytes(tier_bits);
                        let w13_srow = plan.buffers.iter().find(|b| b.name == format!("tier{tier}_w13_srow")).unwrap();
                        let w2_srow = plan.buffers.iter().find(|b| b.name == format!("tier{tier}_w2_srow")).unwrap();
                        if tier == occupied_tier {
                            assert_eq!(w13_srow.bytes, header + 16 * width * 4);
                            assert_eq!(w2_srow.bytes, header + 8 * 2048 * 4);
                        } else {
                            let empty_bytes = if header > 0 { header + 16 } else { 0 };
                            assert_eq!(w13_srow.bytes, empty_bytes);
                            assert_eq!(w2_srow.bytes, empty_bytes);
                            let w13 = plan.buffers.iter().find(|b| b.name == format!("tier{tier}_w13")).unwrap();
                            let w2 = plan.buffers.iter().find(|b| b.name == format!("tier{tier}_w2")).unwrap();
                            assert_eq!((w13.bytes, w2.bytes), (0, 0));
                        }
                        if let Some(factor) = fitq_fixed_factor(tier_bits) {
                            assert_eq!(w13_srow.initial_words, [0, 0, 0, factor as i32]);
                            assert_eq!(w2_srow.initial_words, [0, 0, 0, factor as i32]);
                        } else {
                            assert!(w13_srow.initial_words.is_empty());
                            assert!(w2_srow.initial_words.is_empty());
                        }
                    }
                    let (offsets, arena_bytes) = plan.device_arena_layout()?;
                    assert_eq!(offsets.len(), plan.buffers.len());
                    assert!(arena_bytes > 0 && arena_bytes % (2 * 1024 * 1024) == 0);
                }
            }
        }
        // All 10 FITQ 2.0 pairs require FitqF32; [2020, 2030] and [4, 1046] accept both Fitq and FitqF32.
        for &pair in cuteafd_ffi::FITQ_ROUTED_PAIRS {
            let allows_fp16 = matches!(pair, [2020, 2030] | [4, 1046]);
            for book in [Fitq, FitqF32] {
                let mut manifest = fixture_geometry(&pair, 2048, 512, 8);
                manifest.codebook = book;
                for p in manifest.projections.values_mut() { p.codebook = book; }
                let resolved = decoder_family(&manifest.projections);
                if book == FitqF32 || allows_fp16 {
                    assert_eq!(resolved?, pair, "pair={pair:?} book={book:?}");
                } else {
                    assert!(resolved.unwrap_err().to_string().contains("FP32 row scales"),
                        "pair={pair:?} should refuse FP16");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn fitq_inference_rejects_ambiguous_and_unexported_marker_sets() {
        use crate::families::deepseek_v41::v41_exl3::decoder_family;
        for keys in [&[10355][..], &[2030, 1046], &[2020, 10235], &[2020, 2030, 4]] {
            let mut manifest = fixture_geometry(keys, 4096, 2048, 8);
            for p in manifest.projections.values_mut() { p.codebook = cuteafd_loader_io::Exl3Codebook::FitqF32; }
            assert!(decoder_family(&manifest.projections).is_err(), "{keys:?}");
        }
    }

    #[test]
    fn fitq_q_tiers_place_their_native_factor_before_the_row_table() -> Result<()> {
        let tiers = [10325, 10235];
        let mut manifest = fixture_geometry(&tiers, 4096, 2048, 8);
        use crate::families::deepseek_v41::v41_exl3::decoder_family_preferring;
        for codebook in [cuteafd_loader_io::Exl3Codebook::Fitq, cuteafd_loader_io::Exl3Codebook::FitqF32] {
            manifest.codebook = codebook;
            for projection in manifest.projections.values_mut() { projection.codebook = codebook; }
            manifest.decoder_tiers = decoder_family_preferring(&manifest.projections, &tiers)?;
            assert_eq!(manifest.decoder_tiers(), tiers);
            assert_eq!(decoder_family_preferring(&manifest.projections, &[]).is_ok(), codebook.row_scale_bytes(1) == 4);
            for bad in [&[10235, 10325][..], &[10325], &[10325, 4], &[25, 3]] {
                assert!(decoder_family_preferring(&manifest.projections, bad).is_err());
            }
            let plan = manifest.residency(V41Exl3Layer::Backbone(0), 1, 0)?;
            for (tier, factor) in [0x3d85_617a, 0x3d94_f4b8].into_iter().enumerate() {
                for plane in ["w13", "w2"] {
                    let name = format!("tier{tier}_{plane}_srow");
                    let buffer = plan.buffers.iter().find(|b| b.name == name).unwrap();
                    assert_eq!(buffer.initial_words, [0, 0, 0, factor]);
                }
            }
        }
        Ok(())
    }

    /// FITQ adds one `fitq_srow` load per projection and one native row-scale
    /// table per tier and plane; every other buffer and load matches MCG's.
    #[test]
    fn fitq_residency_places_row_scales_beside_each_tier_slot() -> Result<()> {
        let (hidden, intermediate, experts) = (4096, 2048, 8);
        // [4, 1046] puts one expert's gate, up and down in different tiers; [4] is uniform K4 with an empty q4k6.
        for (tiers, bytes) in [&[4, 1046][..], &[4], &[1046]].into_iter().flat_map(|t| [(t, 2), (t, 4)]) {
            let mut manifest = fitq_fixture(tiers, hidden, intermediate, experts);
            if bytes == 4 {
                manifest.codebook = cuteafd_loader_io::Exl3Codebook::FitqF32;
                for p in manifest.projections.values_mut() { p.codebook = manifest.codebook; }
            }
            assert_eq!(manifest.decoder_tiers(), &[4, 1046]);
            let mut mcg = fitq_fixture(tiers, hidden, intermediate, experts);
            mcg.codebook = cuteafd_loader_io::Exl3Codebook::Mcg;
            for projection in mcg.projections.values_mut() {
                projection.codebook = cuteafd_loader_io::Exl3Codebook::Mcg;
                projection.bits = cuteafd_loader_io::formats::exl3_storage::core_width(projection.bits);
            }
            mcg.decoder_tiers = vec![4, 6];
            for world in [1, 2] {
                for rank in 0..world {
                    let layer = V41Exl3Layer::Backbone(0);
                    let plan = manifest.residency(layer, world, rank)?;
                    let reference = mcg.residency(layer, world, rank)?;
                    let width = intermediate / world;
                    assert_eq!((plan.intermediate, plan.intermediate_start), (width, rank * width));
                    assert_eq!(plan.loads_per_projection(), 4);
                    assert_eq!(plan.loads.len(), experts * 3 * 4);
                    // MCG's buffers are a prefix; FITQ appends tier{t}_w13_srow / tier{t}_w2_srow.
                    let names = plan.buffers.iter().map(|b| (b.name.as_str(), b.bytes)).collect::<Vec<_>>();
                    let prefix = reference.buffers.iter().map(|b| (b.name.as_str(), b.bytes)).collect::<Vec<_>>();
                    assert_eq!(names[..prefix.len()], prefix[..]);
                    let mut srow = Vec::new();
                    for (tier, counts) in plan.projection_counts.iter().enumerate() {
                        srow.push((format!("tier{tier}_w13_srow"), (counts[0] + counts[1]) * width * bytes));
                        srow.push((format!("tier{tier}_w2_srow"), counts[2] * hidden * bytes));
                    }
                    assert_eq!(names[prefix.len()..].iter().map(|(n, b)| (n.to_string(), *b)).collect::<Vec<_>>(), srow);
                    assert_eq!(plan.loads.iter().filter(|l| !l.tensor.ends_with(".fitq_srow"))
                        .map(|l| (&l.tensor, l.bytes, &l.destinations)).collect::<Vec<_>>(),
                        reference.loads.iter().map(|l| (&l.tensor, l.bytes, &l.destinations)).collect::<Vec<_>>());
                    let stride = experts * 2;
                    let descriptor = &plan.buffers.iter().find(|b| b.name == "descriptor_map").unwrap().initial_words;
                    let mut spans = vec![Vec::new(); plan.buffers.len()];
                    for (index, loads) in plan.loads.chunks_exact(4).enumerate() {
                        let (expert, projection) = (index / 3, index % 3);
                        let name = loads[0].tensor.strip_suffix(".trellis").unwrap();
                        assert_eq!([&loads[1].tensor, &loads[2].tensor, &loads[3].tensor],
                            [&format!("{name}.suh"), &format!("{name}.svh"), &format!("{name}.fitq_srow")]);
                        let code = descriptor[projection * stride + expert] as usize;
                        let (tier, local) = (code >> 9, code & 511);
                        let bits = manifest.projections[name].bits;
                        assert_eq!(plan.tiers[tier], bits);
                        assert_eq!(plan.trellis_marker(&loads[0])?, Some((format!("{name}.fitq"), bits as u32)));
                        let slot = local + if projection == 1 { plan.projection_counts[tier][0] } else { 0 };
                        let outputs = if projection == 2 { hidden } else { width };
                        let load = &loads[3];
                        let buffer = &plan.buffers[load.destinations[0].0];
                        assert_eq!(buffer.name, format!("tier{tier}_{}_srow", if projection == 2 { "w2" } else { "w13" }));
                        assert_eq!((load.bytes, load.destinations.len(), load.destinations[0].1),
                            (outputs * bytes, 1, slot * outputs * bytes));
                        assert_eq!(plan.buffers[loads[0].destinations[0].0].name,
                            format!("tier{tier}_{}", if projection == 2 { "w2" } else { "w13" }));
                        spans[load.destinations[0].0].push(load.destinations[0].1..load.destinations[0].1 + load.bytes);
                    }
                    // The row-scale tables are tiled exactly, gate plane before up.
                    for (buffer, spans) in plan.buffers.iter().zip(&mut spans).filter(|(b, _)| b.name.ends_with("_srow")) {
                        spans.sort_by_key(|span| span.start);
                        let mut cursor = 0;
                        for span in spans.iter() { assert_eq!(span.start, cursor, "{}", buffer.name); cursor = span.end; }
                        assert_eq!(cursor, buffer.bytes, "{}", buffer.name);
                    }
                    // Even partitions keep the legacy plan; uneven compact storage refuses FITQ.
                    assert_eq!(serde_json::to_value(manifest.balanced_residency(layer, world, rank)?)?,
                        serde_json::to_value(&plan)?);
                    assert_eq!(serde_json::to_value(&plan)?["codebook"], serde_json::json!(manifest.codebook));
                }
            }
            let error = manifest.balanced_residency(V41Exl3Layer::Backbone(0), 3, 0).unwrap_err().to_string();
            assert!(error.contains("FITQ"), "{error}");
        }
        Ok(())
    }

    #[test]
    fn ungated_naming_with_gated_activation_errors_instead_of_panicking() {
        let mut manifest = fixture_geometry(&[4], 512, 256, 2);
        manifest.naming = crate::families::deepseek_v41::v41_exl3::V41Exl3Naming::HeaderDerivedUngated {
            prefix: "layers".into(),
            module: "feed_forward".into(),
            stems: ["up_proj".into(), "down_proj".into()],
        };
        manifest.experts.activation = cuteafd_core::ExpertActivation::SiluUnclamped;
        assert!(manifest.residency(V41Exl3Layer::Backbone(0), 1, 0).is_err());
        assert!(manifest.resident_arena_bytes(V41Exl3Layer::Backbone(0), 1, 0, true).is_err());
        assert!(manifest.balanced_residency(V41Exl3Layer::Backbone(0), 1, 0).is_err());
    }

}
