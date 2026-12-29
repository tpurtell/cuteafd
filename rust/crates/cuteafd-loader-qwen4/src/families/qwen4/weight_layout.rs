//! Final coordinator operands, planned from headers before any device allocation.
use super::{head_split, head_split::Cut, resident, Qwen4Attention, Qwen4Config};
use cuteafd_loader_placement::{plan::checkpoint::CheckpointTensor, plan::Checkpoint, serving_capacity::WeightArenaLayout};
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_loader_io::{formats::dense_trellis::TrellisSide};
use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::CoreWeightLayout};
use std::collections::{BTreeMap, HashMap};

const PREFIX: &str = "model.language_model.";

/// The gate and up matrices followed by the single shared-gate row.
pub struct SharedGateUpLayout {
    pub rows: usize,
    pub padding_rows: usize,
}

impl SharedGateUpLayout {
    pub fn new(cfg: &Qwen4Config) -> Result<Self> {
        use super::config::Qwen4Architecture;
        let live = cfg.shared_intermediate.checked_mul(2).and_then(|n| n.checked_add(1))
            .context("Qwen shared gate/up row count overflow")?;
        let rows = match cfg.architecture {
            // The operands the Flash Next programs were compiled for.
            Qwen4Architecture::FlashNext if cfg.is_tp2_half() => super::head_split::SHARED_GATE_UP_ROWS,
            Qwen4Architecture::FlashNext => 1296,
            Qwen4Architecture::Moe => live,
        };
        let padding_rows = rows.checked_sub(live).context("Qwen shared expert exceeds packed rows")?;
        Ok(Self { rows, padding_rows })
    }
}

pub fn rows_key(names: &[String]) -> String { names.join("+") }

fn ple_scale_dtype_from(by_name: &HashMap<&str, &CheckpointTensor>, p: &str) -> Result<Option<DType>> {
    let prefix = format!("{p}.ple.ple_embedding.ngram_embedding");
    let shard0 = format!("{prefix}.shard_0.weight");
    let table = by_name.get(shard0.as_str()).copied()
        .with_context(|| format!("Qwen PLE lacks table headers under {prefix}"))?;
    ensure!(table.meta.shape.len() == 2, "{prefix}: PLE table must be a matrix");
    match table.meta.dtype {
        DType::Bf16 => Ok(None),
        DType::F8E4M3 => {
            let name = format!("{prefix}.weight_scale");
            let tensor = by_name.get(name.as_str()).copied()
                .with_context(|| format!("Qwen PLE lacks table scale {name}"))?;
            ensure!(tensor.meta.shape.iter().product::<usize>() == 1
                && matches!(tensor.meta.dtype, DType::Bf16 | DType::F32)
                && tensor.meta.byte_length == if tensor.meta.dtype == DType::Bf16 { 2 } else { 4 },
                "{name}: expected one BF16 or FP32 table scale");
            Ok(Some(tensor.meta.dtype.clone()))
        }
        ref dtype => anyhow::bail!("{prefix}: unsupported PLE table dtype {dtype:?}"),
    }
}

/// Header-only scale recipe for the owning layer's 256-byte FP32 view.
/// BF16 tables need no checkpoint scalar; E4M3 tables carry exactly one.
pub fn ple_scale_dtype(checkpoint: &Checkpoint, p: &str) -> Result<Option<DType>> {
    let prefix = format!("{p}.ple.ple_embedding.ngram_embedding");
    let shard0 = format!("{prefix}.shard_0.weight");
    let table = checkpoint.tensors.iter().find(|t| t.meta.name == shard0)
        .with_context(|| format!("Qwen PLE lacks table headers under {prefix}"))?;
    ensure!(table.meta.shape.len() == 2, "{prefix}: PLE table must be a matrix");
    match table.meta.dtype {
        DType::Bf16 => Ok(None),
        DType::F8E4M3 => {
            let name = format!("{prefix}.weight_scale");
            let tensor = checkpoint.tensors.iter().find(|t| t.meta.name == name)
                .with_context(|| format!("Qwen PLE lacks table scale {name}"))?;
            ensure!(tensor.meta.shape.iter().product::<usize>() == 1
                && matches!(tensor.meta.dtype, DType::Bf16 | DType::F32)
                && tensor.meta.byte_length == if tensor.meta.dtype == DType::Bf16 { 2 } else { 4 },
                "{name}: expected one BF16 or FP32 table scale");
            Ok(Some(tensor.meta.dtype.clone()))
        }
        ref dtype => anyhow::bail!("{prefix}: unsupported PLE table dtype {dtype:?}"),
    }
}

/// The trellis keep-list of a Qwen4 MoE MC compact view (`k8-compact`, `k6-compact`; empty at
/// every other view and for Flash Next): those projections' arena tensors are their trellis
/// payload and H128 vectors instead of BF16 rows.
pub fn compact_core(checkpoint: &Checkpoint, cfg: &Qwen4Config) -> Result<BTreeMap<String, CoreProjection>> {
    use cuteafd_loader_placement::plan::checkpoint::CoreView;
    if cfg.architecture != super::config::Qwen4Architecture::Moe
        || !matches!(checkpoint.core_view(), CoreView::K8Compact | CoreView::K6Compact) {
        return Ok(BTreeMap::new());
    }
    let codebook = super::moe_fp8::Qwen4MoeFp8::mc_codebook(&checkpoint.config).map_err(anyhow::Error::msg)?;
    super::core::compact_projections(cfg, checkpoint, codebook)
}

/// The resident layout of one whole compact keep-list projection.
pub fn compact_weight(projection: &CoreProjection) -> Result<CoreWeightLayout> {
    CoreWeightLayout::new(projection, TrellisSide::Output, 0, 1)
}

/// The keep-list a Qwen4 MoE MC `fp8-compact` view converts at load (#613; empty at every
/// other view and for Flash Next): those projections' arena tensors are their E4M3 values
/// and FP32 128x128 block scales ([`fp8_weight`]) instead of BF16 rows.
pub fn fp8_core(checkpoint: &Checkpoint, cfg: &Qwen4Config) -> Result<BTreeMap<String, [usize; 2]>> {
    if cfg.architecture != super::config::Qwen4Architecture::Moe
        || checkpoint.core_view() != cuteafd_loader_placement::plan::checkpoint::CoreView::Fp8Compact {
        return Ok(BTreeMap::new());
    }
    super::core::fp8_projections(cfg, checkpoint)
}

/// The resident layout of one whole fp8-compact keep-list projection `stem` `[n, k]`.
pub fn fp8_weight(stem: &str, shape: [usize; 2]) -> cuteafd_loader_placement::formats::native_attention::NativeLayout {
    cuteafd_loader_placement::formats::native_attention::NativeLayout { stem: stem.to_owned(), shape, fp8: true, rank: 0, ranks: 1,
        split: cuteafd_loader_placement::formats::trellis_core::CoreSplit::Whole }
}

/// The arena tensor names of an fp8-compact projection's values and block scales.
pub fn fp8_arena_names(stem: &str) -> [String; 2] {
    [format!("{stem}.weight.fp8"), format!("{stem}.weight.scales")]
}

struct Requests<'a> {
    by_name: &'a HashMap<&'a str, &'a CheckpointTensor>,
    core: &'a BTreeMap<String, CoreProjection>,
    fitq: &'a [cuteafd_loader_placement::formats::fitq2::DenseProjectionStaging],
    fp8: &'a BTreeMap<String, [usize; 2]>,
    /// One GPU's half of every split site ([`head_split`]): the whole geometry and the rank.
    half: Option<(&'a Qwen4Config, usize)>,
    tensors: Vec<(String, usize)>,
}
impl<'a> Requests<'a> {
    fn tensor(&self, name: &str) -> Result<&'a CheckpointTensor> {
        self.by_name.get(name).copied()
            .with_context(|| format!("Qwen arena lacks checkpoint tensor {name}"))
    }
    fn cut(&self, tensor: &CheckpointTensor) -> Result<Cut> {
        let shape = &tensor.meta.shape;
        self.half.map_or_else(|| Ok(Cut::whole(shape)), |(cfg, rank)| head_split::cut(cfg, &tensor.meta.name, shape, rank))
    }
    fn one(&mut self, name: String, widen: bool) -> Result<()> {
        let tensor = self.tensor(&name)?;
        ensure!(tensor.meta.dtype == DType::Bf16 || widen && tensor.meta.dtype == DType::F32,
            "{name}: unsupported Qwen arena dtype {:?}", tensor.meta.dtype);
        let bytes = head_split::cut_bytes(&self.cut(tensor)?, &tensor.meta.shape, usize::try_from(tensor.meta.byte_length)?)?;
        let bytes = if widen && tensor.meta.dtype == DType::Bf16 {
            bytes.checked_mul(2).context("Qwen widened extent overflow")?
        } else { bytes };
        self.tensors.push((name, resident::native_operand_bytes(bytes)));
        Ok(())
    }
    fn rows(&mut self, names: Vec<String>, pad: usize, fp8: bool) -> Result<()> {
        let mut rows = pad;
        let (mut cols, mut packed) = (None, None);
        for name in &names {
            let tensor = self.tensor(name)?;
            let shape = &tensor.meta.shape;
            ensure!(tensor.meta.dtype == DType::Bf16 && shape.len() == 2 && shape[0] > 0
                && cols.is_none_or(|c| c == shape[1]), "invalid Qwen packed matrix {name}");
            let cut = self.cut(tensor)?;
            rows = rows.checked_add(cut.row_count()).context("Qwen packed rows overflow")?;
            packed = Some(cut.cols.len());
            cols = Some(shape[1]);
        }
        let cols = packed.context("empty Qwen row concatenation")?;
        let elements = rows.checked_mul(cols).context("Qwen packed extent overflow")?;
        let key = rows_key(&names);
        if fp8 {
            self.tensors.push((format!("{key}.fp8"), elements));
            self.tensors.push((format!("{key}.scales"), resident::fp8_block_scale_bytes(rows, cols)));
        } else {
            self.tensors.push((key, elements.checked_mul(2).context("Qwen BF16 extent overflow")?));
        }
        Ok(())
    }
    /// A split keep-list projection's owners (a compact view's trellis, or fp8-compact's
    /// E4M3 values and block scales); false when `stem` is BF16 here.
    fn split(&mut self, stem: &str) -> Result<bool> {
        if let Some(plan) = self.fitq.iter().find(|p| p.stem == stem) {
            self.tensors.extend(plan.arena_regions());
            return Ok(true);
        }
        if let Some(projection) = self.core.get(stem) {
            self.tensors.extend(compact_weight(projection)?.arena_tensors(stem)?);
            return Ok(true);
        }
        let Some(&shape) = self.fp8.get(stem) else { return Ok(false) };
        let extents = fp8_weight(stem, shape).allocation_extents()?;
        for (name, bytes) in fp8_arena_names(stem).into_iter().zip(extents) {
            self.tensors.push((name, usize::try_from(bytes)?));
        }
        Ok(true)
    }
    /// The LM head: a split view's trellis or block FP8, or the checkpoint's BF16 (or its
    /// E4M3 copy).
    fn head(&mut self, cfg: &Qwen4Config, fp8: bool) -> Result<()> {
        if self.split("lm_head")? {
            ensure!(!fp8, "a split core view's LM head has no separate FP8 copy");
            return Ok(());
        }
        let head = self.tensor("lm_head.weight")?;
        ensure!(head.meta.dtype == DType::Bf16 && head.meta.shape == [cfg.vocab_size, cfg.hidden],
            "Qwen head must be BF16 [vocab, hidden]");
        if fp8 {
            ensure!(cfg.hidden % 128 == 0, "Qwen FP8 head needs whole 128-K blocks");
            self.tensors.push(("lm_head.weight.fp8".into(), (cfg.vocab_size * cfg.hidden).max(256)));
            self.tensors.push(("lm_head.weight.scales".into(), (cfg.vocab_size * (cfg.hidden / 128) * 4).max(256)));
            Ok(())
        } else { self.one("lm_head.weight".into(), false) }
    }
    fn hc(&mut self, p: &str, inject: bool) -> Result<()> {
        self.one(format!("{p}.hc_norm.weight"), false)?;
        let mut down = vec![format!("{p}.input_mix_weight_down.weight")];
        if inject { down.push(format!("{p}.block_inject_weight.weight")); }
        self.rows(down, 0, false)?;
        self.one(format!("{p}.input_mix_weight_up.weight"), false)
    }
    fn layer(&mut self, cfg: &Qwen4Config, p: &str, attention: Qwen4Attention, ple: bool,
        fp8: bool) -> Result<()> {
        for site in ["attn_hyper_connection", "mlp_hyper_connection"] {
            self.hc(&format!("{p}.{site}"), true)?;
        }
        match attention {
            Qwen4Attention::Gdn => {
                let a = format!("{p}.linear_attn");
                for n in ["conv1d.weight", "A_log", "dt_bias"] { self.one(format!("{a}.{n}"), true)?; }
                self.one(format!("{a}.norm.weight"), false)?;
                // A split layer: trellis or block-FP8 qkv, z and out, and the BF16 b|a rows (`w_ba`).
                if self.split(&format!("{a}.in_proj_qkv"))? {
                    for n in ["in_proj_z", "out_proj"] {
                        ensure!(self.split(&format!("{a}.{n}"))?, "{a}.{n}: a split GDN layer is split whole");
                    }
                    self.rows(["in_proj_b", "in_proj_a"].map(|n| format!("{a}.{n}.weight")).to_vec(), 0, false)?;
                } else {
                    self.rows(["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"].map(|n|
                        format!("{a}.{n}.weight")).to_vec(), 0, fp8)?;
                    self.rows(vec![format!("{a}.out_proj.weight")], 0, fp8)?;
                }
            }
            Qwen4Attention::Full => {
                let a = format!("{p}.self_attn");
                for n in ["q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"] {
                    self.one(format!("{a}.{n}.weight"), false)?;
                }
                if self.split(&format!("{a}.q_proj"))? {
                    for n in ["k_proj", "v_proj", "indexer.index_qk_proj", "o_proj"] {
                        ensure!(self.split(&format!("{a}.{n}"))?, "{a}.{n}: a split attention layer is split whole");
                    }
                } else {
                    self.rows(["q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"].map(|n|
                        format!("{a}.{n}.weight")).to_vec(), 0, fp8)?;
                    self.rows(vec![format!("{a}.o_proj.weight")], 0, fp8)?;
                }
            }
        }
        self.one(format!("{p}.mlp.gate.weight"), false)?;
        if self.split(&format!("{p}.mlp.shared_expert.gate_proj"))? {
            for n in ["up_proj", "down_proj"] {
                ensure!(self.split(&format!("{p}.mlp.shared_expert.{n}"))?,
                    "{p}.mlp.shared_expert.{n}: a split shared expert is split whole");
            }
            self.one(format!("{p}.mlp.shared_expert_gate.weight"), false)?;
        } else {
            let shared = SharedGateUpLayout::new(cfg)?;
            self.rows(["shared_expert.gate_proj", "shared_expert.up_proj", "shared_expert_gate"].map(|n|
                format!("{p}.mlp.{n}.weight")).to_vec(), shared.padding_rows, false)?;
            self.one(format!("{p}.mlp.shared_expert.down_proj.weight"), false)?;
        }
        if ple {
            self.rows(["key_proj", "value_proj"].map(|n| format!("{p}.ple.{n}.weight")).to_vec(), 0, false)?;
            for n in ["norm_key", "norm_query", "norm_conv"] { self.one(format!("{p}.ple.{n}.weight"), false)?; }
            self.one(format!("{p}.ple.conv1d.weight"), true)?;
            ple_scale_dtype_from(self.by_name, p)?;
            self.tensors.push((format!("{p}.ple.scale"), 256));
        }
        Ok(())
    }
}

impl Requests<'_> {
    /// The native MTP layer's own arena, whole on rank 0.
    fn mtp(&mut self, cfg: &Qwen4Config, fp8: bool) -> Result<WeightArenaLayout> {
        ensure!(cfg.mtp_layers == 1, "Qwen arena requires one MTP layer");
        self.layer(cfg, "mtp.layers.0", Qwen4Attention::Full, false, fp8)?;
        for name in ["pre_fc_norm_hidden", "pre_fc_norm_embedding"] {
            self.one(format!("mtp.{name}.weight"), false)?;
        }
        for name in ["fc_hidden", "fc_embedding"] {
            if self.split(&format!("mtp.{name}"))? { continue; }
            self.one(format!("mtp.{name}.weight"), false)?;
        }
        self.hc("mtp.hyper_connection_mixer", false)?;
        WeightArenaLayout::new("qwen4/mtp/rank0", std::mem::take(&mut self.tensors))
    }
}

/// FITQ exact records are addressed by logical name but stored under opaque part IDs.
pub(super) fn native_mtp_arena(cfg: &Qwen4Config, by_name: &HashMap<&str, &CheckpointTensor>,
    fp8: &BTreeMap<String, [usize; 2]>, fitq: &[cuteafd_loader_placement::formats::fitq2::DenseProjectionStaging]) -> Result<WeightArenaLayout> {
    Requests { fitq, by_name, core: &BTreeMap::new(), fp8, half: None, tensors: Vec::new() }.mtp(cfg, false)
}

/// Precomputed per-layer and fixed coordinator tensor requests shared across
/// attention-cut profiles for a single checkpoint, representation, and MTP choice.
pub struct CoordinatorArenaPlan {
    rank0_prefix: Vec<(String, usize)>,
    layers: Vec<Vec<(String, usize)>>,
    mtp: Option<WeightArenaLayout>,
}

impl CoordinatorArenaPlan {
    pub fn new(
        checkpoint: &Checkpoint,
        cfg: &Qwen4Config,
        mtp: bool,
        selected: resident::Qwen4Representation,
        embedding_bytes: usize,
    ) -> Result<Self> {
        let by_name: HashMap<&str, &CheckpointTensor> =
            checkpoint.tensors.iter().map(|t| (t.meta.name.as_str(), t)).collect();
        let core = compact_core(checkpoint, cfg)?;
        let fp8 = fp8_core(checkpoint, cfg)?;
        let mut prefix = Requests { fitq: &[], by_name: &by_name, core: &core, fp8: &fp8, half: None, tensors: Vec::new() };
        prefix.head(cfg, selected.fp8_head)?;
        prefix.hc(&format!("{PREFIX}hyper_connection_mixer"), false)?;
        if embedding_bytes > 0 { prefix.tensors.push(("embedding.table".into(), embedding_bytes)); }
        let mut layers = Vec::with_capacity(cfg.layers);
        for layer in 0..cfg.layers {
            let mut req = Requests { fitq: &[], by_name: &by_name, core: &core, fp8: &fp8, half: None, tensors: Vec::new() };
            req.layer(cfg, &format!("{PREFIX}layers.{layer}"), cfg.attention[layer],
                cfg.ple_layers.contains(&layer), selected.fp8_projections)?;
            layers.push(req.tensors);
        }
        let mtp = if mtp {
            let core = super::core::compact_mtp_projections(cfg, checkpoint, &core)?;
            let mut req = Requests { fitq: &[], by_name: &by_name, core: &core, fp8: &fp8, half: None, tensors: Vec::new() };
            Some(req.mtp(cfg, selected.fp8_projections)?)
        } else { None };
        Ok(Self { rank0_prefix: prefix.tensors, layers, mtp })
    }

    pub fn arenas_for_owners(&self, owners: &[usize], ranks: usize) -> Result<Vec<(usize, WeightArenaLayout)>> {
        ensure!(ranks > 0 && owners.len() <= self.layers.len() && owners.iter().all(|&rank| rank < ranks),
            "invalid Qwen arena placement");
        let mut out = Vec::with_capacity(ranks + usize::from(self.mtp.is_some()));
        for rank in 0..ranks {
            let mut tensors = if rank == 0 { self.rank0_prefix.clone() } else { Vec::new() };
            for (layer, &owner) in owners.iter().enumerate() {
                if owner == rank {
                    tensors.extend(self.layers[layer].iter().cloned());
                }
            }
            if !tensors.is_empty() {
                out.push((rank, WeightArenaLayout::new(format!("qwen4/target/rank{rank}"), tensors)?));
            }
        }
        if let Some(mtp) = &self.mtp {
            out.push((0, mtp.clone()));
        }
        Ok(out)
    }
}

/// Whole-layer placement is preserved. The optional native MTP is a separate
/// lifetime scope on rank zero and borrows the target head without a request.
pub fn coordinator_arenas(checkpoint: &Checkpoint, cfg: &Qwen4Config, owners: &[usize],
    ranks: usize, mtp: bool, selected: resident::Qwen4Representation, embedding_bytes: usize)
    -> Result<Vec<(usize, WeightArenaLayout)>> {
    ensure!(ranks > 0 && owners.len() <= cfg.layers && owners.iter().all(|&rank| rank < ranks),
        "invalid Qwen arena placement");
    let by_name: HashMap<&str, &CheckpointTensor> =
        checkpoint.tensors.iter().map(|t| (t.meta.name.as_str(), t)).collect();
    let core = compact_core(checkpoint, cfg)?;
    let fp8 = fp8_core(checkpoint, cfg)?;
    let mut out = Vec::new();
    for rank in 0..ranks {
        let mut requests = Requests { fitq: &[], by_name: &by_name, core: &core, fp8: &fp8, half: None, tensors: Vec::new() };
        if rank == 0 {
            requests.head(cfg, selected.fp8_head)?;
            requests.hc(&format!("{PREFIX}hyper_connection_mixer"), false)?;
            if embedding_bytes > 0 { requests.tensors.push(("embedding.table".into(), embedding_bytes)); }
        }
        for (layer, _) in owners.iter().enumerate().filter(|(_, owner)| **owner == rank) {
            requests.layer(cfg, &format!("{PREFIX}layers.{layer}"), cfg.attention[layer],
                cfg.ple_layers.contains(&layer), selected.fp8_projections)?;
        }
        if !requests.tensors.is_empty() {
            out.push((rank, WeightArenaLayout::new(format!("qwen4/target/rank{rank}"), requests.tensors)?));
        }
    }
    if mtp {
        let core = super::core::compact_mtp_projections(cfg, checkpoint, &core)?;
        let mut requests = Requests { fitq: &[], by_name: &by_name, core: &core, fp8: &fp8, half: None, tensors: Vec::new() };
        out.push((0, requests.mtp(cfg, selected.fp8_projections)?));
    }
    Ok(out)
}

/// The head split's arenas (`ATTENTION_PLACEMENT=heads`): every layer on both GPUs, its split
/// sites cut by [`head_split::cut`]; PLE, the head, the final mixer, a device embedding and the
/// MTP arena on GPU 0 only.
pub fn head_split_arenas(checkpoint: &Checkpoint, cfg: &Qwen4Config, layers: usize, mtp: bool, selected: resident::Qwen4Representation,
    embedding_bytes: usize) -> Result<Vec<(usize, WeightArenaLayout)>> {
    ensure!(layers > 0 && layers <= cfg.layers, "invalid Qwen head split backbone");
    ensure!(!selected.fp8_projections, "the Qwen head split holds BF16 projections only");
    let half = cfg.tp2_half()?;
    let by_name: HashMap<&str, &CheckpointTensor> = checkpoint.tensors.iter().map(|t| (t.meta.name.as_str(), t)).collect();
    let (core, fp8) = (BTreeMap::new(), BTreeMap::new());
    let requests = |rank: Option<usize>| Requests { fitq: &[], by_name: &by_name, core: &core, fp8: &fp8, half: rank.map(|rank| (cfg, rank)),
        tensors: Vec::new() };
    let mut out = Vec::new();
    for rank in 0..head_split::RANKS {
        let mut entry = requests(None);
        if rank == 0 {
            entry.head(cfg, selected.fp8_head)?;
            entry.hc(&format!("{PREFIX}hyper_connection_mixer"), false)?;
            if embedding_bytes > 0 { entry.tensors.push(("embedding.table".into(), embedding_bytes)); }
        }
        let mut split = requests(Some(rank));
        for layer in 0..layers {
            split.layer(&half, &format!("{PREFIX}layers.{layer}"), cfg.attention[layer],
                rank == 0 && cfg.ple_layers.contains(&layer), false)?;
        }
        entry.tensors.append(&mut split.tensors);
        out.push((rank, WeightArenaLayout::new(format!("qwen4/target/rank{rank}"), entry.tensors)?));
    }
    if mtp { out.push((0, requests(None).mtp(cfg, false)?)); }
    Ok(out)
}

/// Physical backing bytes of the single-owner arenas (target plus optional
/// MTP), `layout.bytes()` each: what TP1 declares once against its post-load
/// sampled baseline. `embedding_bytes` is the device table's header extent, 0
/// for a host embedding. Both the planner and the runtime call this.
pub fn single_arena_bytes(checkpoint: &Checkpoint, cfg: &Qwen4Config, layers: usize, mtp: bool,
    selected: resident::Qwen4Representation, embedding_bytes: usize) -> Result<u64> {
    let layers = layers.min(cfg.layers);
    coordinator_arenas(checkpoint, cfg, &vec![0; layers], 1, mtp, selected, embedding_bytes)?
        .iter().try_fold(0u64, |sum, (_, layout)| sum.checked_add(layout.bytes() as u64)
            .context("Qwen single arena bytes overflow"))
}

/// The dual route's arenas at its fixed contiguous cut (`dual_owners`): each
/// GPU's target arena and the entry rank's MTP arena, the exact layouts the
/// loader allocates. TP2 weights are future allocations, so the planner
/// charges each layout's physical bytes and tail once, from these.
pub fn dual_arenas(checkpoint: &Checkpoint, cfg: &Qwen4Config, owners: &[usize], mtp: bool,
    selected: resident::Qwen4Representation, embedding_bytes: usize) -> Result<Vec<(usize, WeightArenaLayout)>> {
    ensure!(owners.len() > 1 && owners.contains(&0) && owners.contains(&1),
        "Qwen dual arenas need both owners");
    coordinator_arenas(checkpoint, cfg, owners, 2, mtp, selected, embedding_bytes)
}

/// The device embedding table's header extent, as the loader allocates it.
pub fn embedding_table_bytes(checkpoint: &Checkpoint) -> Result<usize> {
    let tensor = checkpoint.tensors.iter().find(|t| t.meta.name == format!("{PREFIX}embed_tokens.weight"))
        .context("Qwen arena lacks the token embedding")?;
    Ok(usize::try_from(tensor.meta.byte_length)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{plan::testing::qwen4_config, plan::testing::t, plan::testing::write_snapshot};

    #[test]
    #[ignore = "reads pinned Qwen4 MoE checkpoint headers"]
    fn official_qwen_moe_target_and_mtp_gate_up_extents() -> Result<()> {
        let dir = std::env::var_os("CUTEAFD_QWEN4_MOE_FP8_SNAPSHOT").context("official snapshot path")?;
        let checkpoint = Checkpoint::open_for_role(std::path::Path::new(&dir), "core-arenas", |name| {
            !name.contains(".experts.") && !name.starts_with("model.visual.")
                && (!name.contains(".ngram_embedding.shard_") || name.ends_with("shard_0.weight"))
        })?;
        let cfg = Qwen4Config::from_moe_hf(&checkpoint.config)?;
        for ranks in [1, 2] {
            let owners: Vec<_> = (0..cfg.layers).map(|l| usize::from(ranks == 2 && l >= 20)).collect();
            let arenas = coordinator_arenas(&checkpoint, &cfg, &owners, ranks, true, Default::default(), 0)?;
            assert_eq!(arenas.len(), ranks + 1);
            let mut count = 0;
            for (_, arena) in arenas {
                for (name, view) in arena.views() {
                    if name.contains(".mlp.shared_expert.gate_proj.weight+") {
                        assert_eq!(view.bytes(), 1025 * 2048 * 2, "{name}");
                        count += 1;
                    }
                }
            }
            assert_eq!(count, 41);
        }
        Ok(())
    }

    fn checkpoint() -> (tempfile::TempDir, Checkpoint, Qwen4Config) {
        let dir = tempfile::tempdir().unwrap();
        let mut config = qwen4_config(2);
        config["text_config"]["layer_types"] = serde_json::json!(["linear_attention", "full_attention"]);
        config["text_config"]["ple_layer_ids"] = serde_json::json!([1]);
        config["text_config"]["mtp_num_hidden_layers"] = serde_json::json!(1);
        let cfg = Qwen4Config::from_hf(&config).unwrap();
        let mut tensors = vec![t("lm_head.weight", "BF16", &[cfg.vocab_size, cfg.hidden]),
            t(format!("{PREFIX}embed_tokens.weight"), "BF16", &[cfg.vocab_size, cfg.hidden])];
        let mut hc = |p: &str, inject: bool| {
            tensors.extend([t(format!("{p}.hc_norm.weight"), "BF16", &[cfg.hidden]),
                t(format!("{p}.input_mix_weight_down.weight"), "BF16", &[4, cfg.hidden]),
                t(format!("{p}.input_mix_weight_up.weight"), "BF16", &[cfg.hidden, 4])]);
            if inject { tensors.push(t(format!("{p}.block_inject_weight.weight"), "BF16", &[4, cfg.hidden])); }
        };
        hc(&format!("{PREFIX}hyper_connection_mixer"), false);
        hc("mtp.hyper_connection_mixer", false);
        for p in [format!("{PREFIX}layers.0"), format!("{PREFIX}layers.1"), "mtp.layers.0".into()] {
            hc(&format!("{p}.attn_hyper_connection"), true);
            hc(&format!("{p}.mlp_hyper_connection"), true);
        }
        for (p, gdn, ple) in [(format!("{PREFIX}layers.0"), true, true),
            (format!("{PREFIX}layers.1"), false, false), ("mtp.layers.0".into(), false, false)] {
            if gdn {
                for (n, rows) in [("in_proj_qkv", cfg.gdn_conv_width()), ("in_proj_z", cfg.gdn_value_width()),
                    ("in_proj_b", cfg.gdn_value_heads), ("in_proj_a", cfg.gdn_value_heads)] {
                    tensors.push(t(format!("{p}.linear_attn.{n}.weight"), "BF16", &[rows, cfg.hidden]));
                }
                tensors.extend([t(format!("{p}.linear_attn.out_proj.weight"), "BF16", &[cfg.hidden, cfg.gdn_value_width()]),
                    t(format!("{p}.linear_attn.conv1d.weight"), "BF16", &[cfg.gdn_conv_width(), 1, 4]),
                    t(format!("{p}.linear_attn.A_log"), "BF16", &[cfg.gdn_value_heads]),
                    t(format!("{p}.linear_attn.dt_bias"), "F32", &[cfg.gdn_value_heads]),
                    t(format!("{p}.linear_attn.norm.weight"), "BF16", &[128])]);
            } else {
                // Only the concatenated full-attention width matters to packing.
                for (n, rows) in [("q_proj", cfg.attn_in_width() - 3), ("k_proj", 1), ("v_proj", 1), ("indexer.index_qk_proj", 1)] {
                    tensors.push(t(format!("{p}.self_attn.{n}.weight"), "BF16", &[rows, cfg.hidden]));
                }
                tensors.push(t(format!("{p}.self_attn.o_proj.weight"), "BF16", &[cfg.hidden, cfg.heads * cfg.head_dim]));
                for n in ["q_norm", "k_norm", "indexer.q_layernorm", "indexer.k_layernorm"] {
                    tensors.push(t(format!("{p}.self_attn.{n}.weight"), "BF16", &[128]));
                }
            }
            for (n, shape) in [("gate", vec![cfg.experts, cfg.hidden]),
                ("shared_expert.gate_proj", vec![cfg.shared_intermediate, cfg.hidden]),
                ("shared_expert.up_proj", vec![cfg.shared_intermediate, cfg.hidden]),
                ("shared_expert_gate", vec![1, cfg.hidden]),
                ("shared_expert.down_proj", vec![cfg.hidden, cfg.shared_intermediate])] {
                tensors.push(t(format!("{p}.mlp.{n}.weight"), "BF16", &shape));
            }
            if ple {
                for n in ["key_proj", "value_proj"] { tensors.push(t(format!("{p}.ple.{n}.weight"), "BF16", &[cfg.hidden, cfg.hidden])); }
                for n in ["norm_key", "norm_query", "norm_conv"] { tensors.push(t(format!("{p}.ple.{n}.weight"), "BF16", &[cfg.hidden])); }
                tensors.push(t(format!("{p}.ple.conv1d.weight"), "BF16", &[cfg.hidden, 1, 4]));
                tensors.push(t(format!("{p}.ple.ple_embedding.ngram_embedding.shard_0.weight"), "BF16", &[100, 160]));
            }
        }
        for (n, shape) in [("pre_fc_norm_hidden", vec![4 * cfg.hidden]), ("pre_fc_norm_embedding", vec![cfg.hidden]),
            ("fc_hidden", vec![cfg.hidden, cfg.hidden]), ("fc_embedding", vec![cfg.hidden, cfg.hidden])] {
            tensors.push(t(format!("mtp.{n}.weight"), "BF16", &shape));
        }
        write_snapshot(dir.path(), &config, &tensors, None);
        let checkpoint = Checkpoint::open(dir.path()).unwrap();
        (dir, checkpoint, cfg)
    }

    /// TP1 declares each physical backing once: B = payload + inter-view
    /// padding per arena, never the per-tensor payload sum alone, and the
    /// device embedding adds exactly its header extent to the target arena.
    #[test]
    fn single_arena_bytes_are_the_physical_backings_once() -> Result<()> {
        let (_dir, checkpoint, cfg) = checkpoint();
        let embedding = embedding_table_bytes(&checkpoint)?;
        assert_eq!(embedding, cfg.vocab_size * cfg.hidden * 2);
        for fp8_projections in [false, true] { for fp8_head in [false, true] { for mtp in [false, true] {
            let selected = resident::Qwen4Representation { fp8_projections, fp8_head };
            for device_embedding in [0, embedding] {
                let layouts = coordinator_arenas(&checkpoint, &cfg, &vec![0; cfg.layers], 1, mtp, selected, device_embedding)?;
                assert_eq!(layouts.len(), 1 + usize::from(mtp));
                let backings = layouts.iter().map(|(_, layout)| layout.bytes() as u64).sum::<u64>();
                let payload = layouts.iter().map(|(_, layout)| layout.payload_bytes() as u64).sum::<u64>();
                let padding = layouts.iter().map(|(_, layout)| layout.padding_bytes() as u64).sum::<u64>();
                assert_eq!(backings, payload + padding);
                assert_eq!(single_arena_bytes(&checkpoint, &cfg, cfg.layers, mtp, selected, device_embedding)?, backings);
            }
            let host = single_arena_bytes(&checkpoint, &cfg, cfg.layers, mtp, selected, 0)?;
            let device = single_arena_bytes(&checkpoint, &cfg, cfg.layers, mtp, selected, embedding)?;
            // The table is one 256-aligned view appended to the target arena.
            assert!(device >= host + embedding as u64 && device < host + embedding as u64 + 256);
            // A shorter backbone prefix plans fewer layers, never more.
            assert!(single_arena_bytes(&checkpoint, &cfg, 1, mtp, selected, 0)? < host);
        }}}
        Ok(())
    }

    #[test]
    fn named_layout_preserves_placement_head_scope_formats_and_padding() -> Result<()> {
        let (_dir, checkpoint, cfg) = checkpoint();
        for fp8_projections in [false, true] { for fp8_head in [false, true] {
            let selected = resident::Qwen4Representation { fp8_projections, fp8_head };
            for owners in [vec![0, 0], vec![0, 1], vec![1, 0]] {
                let ranks = 1 + usize::from(owners.contains(&1));
                for mtp in [false, true] {
                    let layouts = coordinator_arenas(&checkpoint, &cfg, &owners, ranks, mtp, selected, 4096)?;
                    assert_eq!(layouts.len(), ranks + usize::from(mtp));
                    for (rank, layout) in &layouts {
                        let draft = layout.id().contains("/mtp/");
                        let mut regions = layout.views().values().collect::<Vec<_>>();
                        regions.sort_by_key(|r| r.offset());
                        assert!(regions.iter().all(|r| r.offset() % 256 == 0 && r.bytes() > 0));
                        assert!(regions.windows(2).all(|r| r[0].offset() + r[0].bytes() <= r[1].offset()));
                        assert_eq!(regions.last().unwrap().offset() + regions.last().unwrap().bytes(), layout.bytes());
                        assert_eq!(layout.payload_bytes() + layout.padding_bytes(), layout.bytes());
                        for name in layout.views().keys() {
                            assert_eq!(name.starts_with("mtp."), draft);
                            assert!(!name.contains("ngram_embedding") && !name.contains("experts."));
                            if draft { assert!(!name.contains("lm_head") && name != "embedding.table"); }
                            for (layer, &owner) in owners.iter().enumerate() {
                                if name.starts_with(&format!("{PREFIX}layers.{layer}.")) { assert_eq!(*rank, owner); }
                            }
                        }
                    }
                    let scale = format!("{PREFIX}layers.0.ple.scale");
                    let scale_owners = layouts.iter().filter(|(_, layout)| layout.view(&scale).is_some())
                        .collect::<Vec<_>>();
                    assert_eq!(scale_owners.len(), 1);
                    assert_eq!(scale_owners[0].0, owners[0]);
                    assert_eq!(scale_owners[0].1.view(&scale).unwrap().bytes(), 256);
                    let target = &layouts[0].1;
                    assert!(target.view("embedding.table").is_some());
                    assert_eq!(target.view("lm_head.weight.fp8").is_some(), fp8_head);
                    assert_eq!(target.view("lm_head.weight").is_some(), !fp8_head);
                }
            }
        }}
        Ok(())
    }

    /// Both GPUs of the head split: half of each split site, everything else whole, entry tensors on GPU 0 only.
    #[test]
    fn head_split_arenas_hold_half_of_each_split_site() -> Result<()> {
        let (dir, cfg, config) = (tempfile::tempdir()?, Qwen4Config::from_hf(&qwen4_config(4))?, qwen4_config(4));
        let h = cfg.hidden;
        let mut tensors = vec![t("lm_head.weight", "BF16", &[cfg.vocab_size, h])];
        let hc = |p: &str, inject: bool| {
            let mut out = vec![t(format!("{p}.hc_norm.weight"), "BF16", &[4 * h]), t(format!("{p}.input_mix_weight_down.weight"), "BF16", &[4, h]),
                t(format!("{p}.input_mix_weight_up.weight"), "BF16", &[h, 4])];
            if inject { out.push(t(format!("{p}.block_inject_weight.weight"), "BF16", &[4, h])); }
            out
        };
        tensors.extend(hc(&format!("{PREFIX}hyper_connection_mixer"), false));
        for layer in 0..4 {
            let p = format!("{PREFIX}layers.{layer}");
            tensors.extend(hc(&format!("{p}.attn_hyper_connection"), true));
            tensors.extend(hc(&format!("{p}.mlp_hyper_connection"), true));
            let shapes: Vec<(&str, Vec<usize>)> = if cfg.attention[layer] == Qwen4Attention::Gdn {
                vec![("linear_attn.in_proj_qkv.weight", vec![10240, h]), ("linear_attn.in_proj_z.weight", vec![6144, h]),
                    ("linear_attn.in_proj_b.weight", vec![48, h]), ("linear_attn.in_proj_a.weight", vec![48, h]),
                    ("linear_attn.out_proj.weight", vec![h, 6144]), ("linear_attn.conv1d.weight", vec![10240, 1, 4]),
                    ("linear_attn.A_log", vec![48]), ("linear_attn.dt_bias", vec![48]), ("linear_attn.norm.weight", vec![128])]
            } else {
                vec![("self_attn.q_proj.weight", vec![12288, h]), ("self_attn.k_proj.weight", vec![512, h]),
                    ("self_attn.v_proj.weight", vec![512, h]), ("self_attn.indexer.index_qk_proj.weight", vec![640, h]),
                    ("self_attn.o_proj.weight", vec![h, 6144]), ("self_attn.q_norm.weight", vec![256]), ("self_attn.k_norm.weight", vec![256]),
                    ("self_attn.indexer.q_layernorm.weight", vec![128]), ("self_attn.indexer.k_layernorm.weight", vec![128])]
            };
            tensors.extend(shapes.into_iter().chain([("mlp.gate.weight", vec![512, h]), ("mlp.shared_expert.gate_proj.weight", vec![640, h]),
                ("mlp.shared_expert.up_proj.weight", vec![640, h]), ("mlp.shared_expert_gate.weight", vec![1, h]),
                ("mlp.shared_expert.down_proj.weight", vec![h, 640])]).map(|(n, shape)| t(format!("{p}.{n}"), "BF16", &shape)));
        }
        let no_ple = Qwen4Config { ple_layers: Vec::new(), ..cfg.clone() };
        write_snapshot(dir.path(), &config, &tensors, None);
        let checkpoint = Checkpoint::open(dir.path())?;
        let whole = coordinator_arenas(&checkpoint, &no_ple, &[0; 4], 1, false, Default::default(), 4096)?.remove(0).1;
        let split = head_split_arenas(&checkpoint, &no_ple, 4, false, Default::default(), 4096)?;
        assert_eq!(split.iter().map(|(rank, l)| (*rank, l.id())).collect::<Vec<_>>(),
            [(0, "qwen4/target/rank0"), (1, "qwen4/target/rank1")]);
        for (name, view) in whole.views() {
            let parts: Vec<_> = split.iter().filter_map(|(_, layout)| layout.view(name)).map(|v| v.bytes()).collect();
            let expected = if !name.contains(".layers.") { vec![view.bytes()] }
                else if name.contains("index_qk_proj") { vec![7296 * h * 2; 2] }
                else if name.contains("shared_expert_gate") { vec![head_split::SHARED_GATE_UP_ROWS * h * 2; 2] }
                else if name.ends_with("A_log") || name.ends_with("dt_bias") { vec![256; 2] } // the native minimum
                else if ["in_proj_qkv", "conv1d", "out_proj", "o_proj", "shared_expert.down_proj"].iter().any(|n| name.contains(n)) {
                    vec![view.bytes() / 2; 2]
                } else { vec![view.bytes(); 2] };
            assert_eq!(parts, expected, "{name}");
        }
        assert!(head_split_arenas(&checkpoint, &no_ple, 4, false, resident::Qwen4Representation { fp8_projections: true,
            fp8_head: false }, 0).unwrap_err().to_string().contains("BF16 projections only"));
        Ok(())
    }

    /// #1519 charge table on the installed checkpoint: per shipped layout and
    /// owner GPU, the old payload-only admission charge, the new arena B plus
    /// its single SM120 tail, and the delta. Old Qwen admission charged per-
    /// tensor payload with no granularity owner, so it included no rounding.
    #[test]
    #[ignore = "requires explicit installed-checkpoint input"]
    fn installed_qwen_arena_charge_table() -> Result<()> {
        let snapshot = std::env::var_os("CUTEAFD_PUSH_QWEN4").expect("set CUTEAFD_PUSH_QWEN4 for this installed test");
        let checkpoint = Checkpoint::open(std::path::Path::new(&snapshot))?;
        let config: serde_json::Value = serde_json::from_slice(&std::fs::read(checkpoint.snapshot.join("config.json"))?)?;
        let cfg = Qwen4Config::from_hf(&config)?;
        let tail = |bytes: u64| bytes.div_ceil(2 << 20) * (2 << 20) - bytes;
        let embedding = embedding_table_bytes(&checkpoint)?;
        for fp8_projections in [false, true] { for fp8_head in [false, true] { for device_embedding in [false, true] {
            let selected = resident::Qwen4Representation { fp8_projections, fp8_head };
            let r = resident::checkpoint_resident_bytes(&checkpoint, &cfg, cfg.layers, true, selected)?;
            let table = if device_embedding { embedding } else { 0 };
            let embed = if device_embedding { r.embedding_bytes } else { 0 };
            // TP1: old = target + head + MTP + embedding payload (PLE scale unchanged, excluded).
            let old = r.target_bytes + r.head_bytes + r.mtp_bytes + embed;
            let arenas = coordinator_arenas(&checkpoint, &cfg, &vec![0; cfg.layers], 1, true, selected, table)?;
            let new = arenas.iter().map(|(_, l)| l.bytes() as u64 + tail(l.bytes() as u64)).sum::<u64>();
            assert_eq!(arenas.iter().map(|(_, l)| l.payload_bytes() as u64).sum::<u64>(), old, "TP1 payload");
            eprintln!("QWEN_CHARGE layout=TP1 proj={} head={} embed={} gpu=0 old={old} new={new} delta={}",
                if fp8_projections { "fp8" } else { "bf16" }, if fp8_head { "fp8" } else { "bf16" },
                if device_embedding { "gpu" } else { "host" }, new as i64 - old as i64);
            // TP2 at the fixed cut: old = owned layer payloads, plus owner0's
            // head, entry mixer, MTP and embedding.
            let owners = (0..cfg.layers).map(|l| usize::from(l >= cfg.layers / 2)).collect::<Vec<_>>();
            let arenas = dual_arenas(&checkpoint, &cfg, &owners, true, selected, table)?;
            for gpu in 0..2 {
                let layers = owners.iter().enumerate().filter(|(_, &o)| o == gpu).map(|(l, _)| r.layer_bytes[l]).sum::<u64>();
                let old = layers + if gpu == 0 { r.entry_bytes + r.head_bytes + r.mtp_bytes + embed } else { 0 };
                let mine = arenas.iter().filter(|(rank, _)| *rank == gpu).map(|(_, l)| l);
                let (payload, new) = mine.fold((0u64, 0u64), |(p, n), l|
                    (p + l.payload_bytes() as u64, n + l.bytes() as u64 + tail(l.bytes() as u64)));
                assert_eq!(payload, old, "TP2 payload gpu {gpu}");
                eprintln!("QWEN_CHARGE layout=TP2 proj={} head={} embed={} gpu={gpu} old={old} new={new} delta={}",
                    if fp8_projections { "fp8" } else { "bf16" }, if fp8_head { "fp8" } else { "bf16" },
                    if device_embedding { "gpu" } else { "host" }, new as i64 - old as i64);
            }
        }}}
        Ok(())
    }

    #[test]
    fn qwen4_moe_head_split_arenas_halve_layers_and_keep_globals_and_mtp_on_gpu0() -> Result<()> {
        let checkpoint = crate::placement::families::qwen4::moe_plan::fixture::synthetic_qwen4_moe_checkpoint()?;
        let cfg = Qwen4Config::from_moe_hf(&checkpoint.config)?;
        let half = cfg.tp2_half()?;
        let embedding = embedding_table_bytes(&checkpoint)?;
        assert_eq!(half.shared_intermediate, 256);
        assert_eq!(SharedGateUpLayout::new(&half)?.rows, 513);

        for mtp in [false, true] {
            for device_embedding in [0usize, embedding] {
                let arenas = head_split_arenas(&checkpoint, &cfg, cfg.layers, mtp, Default::default(), device_embedding)?;
                assert_eq!(arenas.len(), 2 + usize::from(mtp), "mtp={mtp}");
                let mut shared_half_views = [0usize; 2];
                let mut mtp_shared_views = 0usize;
                for (gpu, arena) in &arenas {
                    let is_mtp = arena.id().contains("/mtp/");
                    assert_eq!(arena.bytes(), arena.payload_bytes() + arena.padding_bytes());
                    assert!(!is_mtp || *gpu == 0, "MTP arena must live on GPU 0");
                    for (name, view) in arena.views() {
                        assert_eq!(view.offset() % 256, 0, "{name} alignment");
                        if is_mtp {
                            assert!(name.starts_with("mtp."), "unexpected target tensor {name} in MTP arena");
                            if name.contains(".mlp.shared_expert.gate_proj.weight+") {
                                assert_eq!(view.bytes(), 1025 * 2048 * 2, "{name}");
                                mtp_shared_views += 1;
                            }
                            continue;
                        }
                        if name == "lm_head.weight"
                            || name == "embedding.table"
                            || name.contains("hyper_connection_mixer")
                            || name.contains(".ple.")
                        {
                            assert_eq!(*gpu, 0, "global/PLE tensor {name} must live only on GPU 0");
                        }
                        if name.contains(".mlp.shared_expert.gate_proj.weight+") {
                            assert_eq!(view.bytes(), 513 * 2048 * 2, "gpu={gpu} {name}");
                            shared_half_views[*gpu] += 1;
                        } else if name.ends_with(".mlp.shared_expert.down_proj.weight") {
                            assert_eq!(view.bytes(), 2048 * 256 * 2, "gpu={gpu} {name}");
                        } else if name.contains(".self_attn.q_proj.weight+") {
                            assert_eq!(view.bytes(), 5248 * 2048 * 2, "gpu={gpu} {name}");
                        } else if name.ends_with(".self_attn.o_proj.weight") {
                            assert_eq!(view.bytes(), 2048 * 2048 * 2, "gpu={gpu} {name}");
                        } else if name.contains(".linear_attn.in_proj_qkv.weight+") {
                            assert_eq!(view.bytes(), 6176 * 2048 * 2, "gpu={gpu} {name}");
                        } else if name.ends_with(".linear_attn.out_proj.weight") {
                            assert_eq!(view.bytes(), 2048 * 2048 * 2, "gpu={gpu} {name}");
                        }
                    }
                }
                assert_eq!(shared_half_views, [40, 40], "every target layer's shared gate+up must live halved on both GPUs");
                assert_eq!(mtp_shared_views, usize::from(mtp));
                assert_eq!(arenas[0].1.view("embedding.table").is_some(), device_embedding > 0);
                assert!(arenas[1].1.view("embedding.table").is_none());
            }
        }
        Ok(())
    }

}
