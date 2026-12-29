//! Qwen 3.8 Flash Next coordinator weights, packed for the exported qwen4_* programs.
//!
//! Every Qwen checkpoint (BF16, FP8, NVFP4, EXL3) stores the coordinator
//! tensors in BF16. Packing (see the qwen4 program docstrings): each
//! hyper-connection site `w_di = [input_mix_weight_down; block_inject_weight]`
//! (the model's final mixer has no injection), GDN `w_in = [in_proj_qkv;
//! in_proj_z; in_proj_b; in_proj_a]` with FP32 `conv_w [10240, 4]`, `a_log`
//! and `dt_bias`, full attention `w_in = [q_proj; k_proj; v_proj;
//! indexer.index_qk_proj]`, the shared expert `w_gate_up = [gate_proj;
//! up_proj; shared_expert_gate; architecture-specific padding]`, PLE `w_kv = [key_proj;
//! value_proj]` and FP32 `conv_w [10240, 4]`.
use crate::shared::memory::device::{Allocation, Device};
use cuteafd_loader_qwen4::families::qwen4::weight_layout::rows_key;
use anyhow::{ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_ffi::NativeLibrary;
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::checkpoint::CheckpointTensor};
use cuteafd_loader_qwen4::{families::qwen4::resident, families::qwen4::resident::fp8_operands, families::qwen4::resident::BF16_PROJECTION_OPERANDS};
use cuteafd_loader_qwen4::{families::qwen4::Qwen4Attention, families::qwen4::Qwen4Config};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use crate::shared::dense_trellis::CoreWeights;
use cuteafd_loader_placement::formats::trellis_core::CoreProjection;
use crate::shared::qwen::weights::WeightReader;

#[path = "weights_arena.rs"]
pub(super) mod arena;
#[path = "weights_fitq2_mtp.rs"]
pub mod fitq2_mtp;

pub const PREFIX: &str = "model.language_model.";
/// Rows of the shared expert's packed gate/up/gate-logit operand.

pub struct Qwen4Layer<'a> {
    pub attention: Qwen4Attention,
    operands: HashMap<&'static str, Allocation<'a>>,
    /// An MC split view's keep-list projections of this layer, by short name
    /// ([`COMPACT_PROJECTIONS`]): all trellis (k8/k6-compact) or all block FP8 (fp8-compact);
    /// empty for a fused BF16 (or Flash Next FP8) layer.
    core: BTreeMap<&'static str, SplitWeights<'a>>,
    /// One GPU's half of the head split: it runs the `qwen42_*` programs, whose attention and shared-expert
    /// outputs are FP32 partials.
    pub(super) half: bool,
}

#[cfg(test)]
impl<'a> Qwen4Layer<'a> {
    /// A whole layer or one GPU's half, with room for every operand's planes on `device` and no values.
    pub(super) fn stand_in(device: Device<'a>, attention: Qwen4Attention, half: bool) -> Result<Self> {
        let sites: &[&str] = match attention {
            Qwen4Attention::Gdn => &["w_in", "conv_w", "a_log", "dt_bias", "norm_w", "w_out"],
            Qwen4Attention::Full => &["w_in", "q_norm", "k_norm", "iq_norm", "ik_norm", "w_o"],
        };
        let operands = ["attn.norm", "attn.w_di", "attn.w_up", "mlp.norm", "mlp.w_di", "mlp.w_up", "gate", "shared.w_gate_up", "shared.w_down",
            "ple.scale", "ple.w_kv", "ple.norm_key", "ple.norm_query", "ple.norm_conv", "ple.conv_w"]
            .iter().chain(sites).map(|&name| Ok((name, Allocation::new(device, 72 << 20, crate::shared::memory::TEST)?))).collect::<Result<_>>()?;
        Ok(Self { attention, operands, core: BTreeMap::new(), half })
    }
}

/// One whole keep-list projection of a split layer.
pub enum SplitWeights<'a> {
    /// A compact view's trellis module.
    Trellis(CoreWeights<'a>),
    /// fp8-compact: row-major E4M3 `[n, k]` with FP32 `[n/128, k/128]` block scales, converted
    /// from the original BF16 at load (the BF16 copy is never resident).
    Fp8 { values: Allocation<'a>, scales: Allocation<'a>, shape: [usize; 2] },
}

impl<'a> SplitWeights<'a> {
    fn members(&self) -> Vec<(&'static str, &Allocation<'a>)> {
        match self {
            Self::Trellis(w) => vec![("trellis", &w.payload), ("suh", &w.suh), ("svh", &w.svh)],
            Self::Fp8 { values, scales, .. } => vec![("fp8", values), ("scales", scales)],
        }
    }

    fn allocations(&self) -> Vec<&Allocation<'a>> {
        match self {
            Self::Trellis(w) => vec![&w.payload, &w.suh, &w.svh],
            Self::Fp8 { values, scales, .. } => vec![values, scales],
        }
    }
}

/// A compact layer's trellis projections: (short name, checkpoint stem under the layer).
pub const COMPACT_PROJECTIONS: [(&str, &str); 11] = [
    ("qkv", "linear_attn.in_proj_qkv"), ("z", "linear_attn.in_proj_z"), ("out", "linear_attn.out_proj"),
    ("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
    ("index_qk", "self_attn.indexer.index_qk_proj"), ("o", "self_attn.o_proj"),
    ("shared.gate", "mlp.shared_expert.gate_proj"), ("shared.up", "mlp.shared_expert.up_proj"),
    ("shared.down", "mlp.shared_expert.down_proj"),
];

impl<'a> Qwen4Layer<'a> {
    /// Construct a compact native FITQ 2.0 decoder layer from pre-staged `#1061` exact
    /// operands and dense keep-list `CoreWeights` (per-projection FITQ codes, `Exl3Codebook::FitqF32`,
    /// FP32 `s_row`), immediately enforcing single-representation compact residency.
    pub(super) fn from_fitq2_parts(
        attention: Qwen4Attention,
        operands: HashMap<&'static str, Allocation<'a>>,
        core: BTreeMap<&'static str, SplitWeights<'a>>,
    ) -> Result<Self> {
        let layer = Self {
            attention,
            operands,
            core,
            half: false,
        };
        layer.check_compact_residency()?;
        Ok(layer)
    }

    /// The split projection `name` of a compact or fp8-compact layer.
    pub fn split(&self, name: &str) -> Result<&SplitWeights<'a>> {
        self.core.get(name).with_context(|| format!("split layer has no projection {name}"))
    }

    /// Whether the layer holds an MC split view's keep-list (trellis or block FP8) and runs
    /// the stage programs between its projections.
    pub fn compact(&self) -> bool {
        !self.core.is_empty()
    }

    /// Whether the split keep-list is block FP8 (fp8-compact).
    pub fn fp8_split(&self) -> bool {
        self.core.values().any(|w| matches!(w, SplitWeights::Fp8 { .. }))
    }

    /// Every trellis projection, by short name.
    pub fn trellis_projections(&self) -> impl Iterator<Item = (&'static str, &CoreWeights<'a>)> {
        self.core.iter().filter_map(|(name, weights)| match weights {
            SplitWeights::Trellis(weights) => Some((*name, weights)),
            SplitWeights::Fp8 { .. } => None,
        })
    }

    /// The device ranges of every split projection's weights, in name order (L2 prefetch).
    pub fn split_ranges(&self) -> Vec<crate::shared::l2_prefetch::Range> {
        self.core.values().flat_map(SplitWeights::allocations)
            .map(|a| (a.buffer.ptr.cast_const(), a.buffer.bytes)).collect()
    }

    /// Every split projection (trellis or block FP8), by short name.
    pub fn split_projections(&self) -> impl Iterator<Item = (&'static str, &SplitWeights<'a>)> {
        self.core.iter().map(|(name, weights)| (*name, weights))
    }
}

impl Qwen4Layer<'_> {
    pub fn ptr(&self, operand: &str) -> Result<*mut c_void> {
        Ok(self.operands.get(operand).with_context(|| format!("layer has no weight {operand}"))?.buffer.ptr)
    }

    pub fn has(&self, operand: &str) -> bool {
        self.operands.contains_key(operand)
    }

    /// Every operand by name (golden digests).
    #[cfg(test)]
    pub fn operands(&self) -> impl Iterator<Item = (&'static str, &Allocation<'_>)> {
        self.operands.iter().map(|(name, allocation)| (*name, allocation))
    }

    /// The device range of `operand`, when the layer has it.
    pub fn range(&self, operand: &str) -> Option<crate::shared::l2_prefetch::Range> {
        self.operands.get(operand).map(|a| (a.buffer.ptr.cast_const(), a.buffer.bytes))
    }

    fn allocations(&self) -> impl Iterator<Item = &Allocation<'_>> {
        self.operands.values().chain(self.core.values().flat_map(SplitWeights::allocations))
    }

    pub fn bytes(&self) -> usize {
        self.allocations().map(|a| a.buffer.bytes).sum()
    }

    pub fn device(&self) -> Result<i32> {
        let device = self.operands.values().next().context("Qwen layer without operands")?.device.id;
        ensure!(self.allocations().all(|allocation| allocation.device.id == device),
            "Qwen whole-width layer operands span devices");
        Ok(device)
    }

    /// A split layer holds its attention's keep-list, the shared expert's, all in one split
    /// representation, and no BF16 or fused E4M3 copy of any of them.
    fn check_compact_residency(&self) -> Result<()> {
        let fp8 = self.fp8_split();
        ensure!(self.core.values().all(|w| matches!(w, SplitWeights::Fp8 { .. }) == fp8),
            "a split layer mixes trellis and block FP8 projections");
        let attention: &[&str] = match self.attention {
            Qwen4Attention::Gdn => &["qkv", "z", "out"],
            Qwen4Attention::Full => &["q", "k", "v", "index_qk", "o"],
        };
        let expected = attention.iter().chain(&["shared.gate", "shared.up", "shared.down"]).copied()
            .collect::<std::collections::BTreeSet<_>>();
        ensure!(self.core.keys().copied().collect::<std::collections::BTreeSet<_>>() == expected,
            "split layer projections {:?} differ from {expected:?}", self.core.keys().collect::<Vec<_>>());
        for name in BF16_PROJECTION_OPERANDS.iter().copied().chain(["shared.w_gate_up", "shared.w_down"]) {
            let (q, s) = fp8_operands(name).unwrap_or((name, name));
            ensure!(![name, q, s].iter().any(|n| self.operands.contains_key(n)),
                "compact layer also holds {name} outside its trellis");
        }
        ensure!(self.has("shared.w_gate") && (self.attention == Qwen4Attention::Full || self.has("w_ba")),
            "compact layer lacks its BF16 stage operands");
        Ok(())
    }

    /// Bytes of the selectable projections, after checking that each is held in
    /// exactly one representation: BF16 only, or (`fp8`) E4M3 + scales only.
    pub fn check_single_residency(&self, fp8: bool) -> Result<usize> {
        ensure!(self.core.is_empty(), "a compact layer's projections are trellis (check_compact_residency)");
        let names: Vec<&str> = self.operands.keys().copied().collect();
        projection_residency(&names, fp8)?;
        Ok(BF16_PROJECTION_OPERANDS.iter().flat_map(|&name| {
            let (q, s) = fp8_operands(name).expect("projection operand");
            [name, q, s]
        }).filter_map(|name| self.operands.get(name)).map(|a| a.buffer.bytes).sum())
    }
}

/// Checks a layer's operand names: every selectable projection present in
/// exactly one representation (BF16, or with `fp8` its E4M3 values and scales).
pub fn projection_residency(names: &[&str], fp8: bool) -> Result<()> {
    let has = |n: &str| names.contains(&n);
    let mut found = 0;
    for name in BF16_PROJECTION_OPERANDS {
        let (q, s) = fp8_operands(name).expect("projection operand");
        let (bf16, fp8_pair) = (has(name), has(q) && has(s));
        ensure!(!(bf16 && (has(q) || has(s))), "{name} is resident as BF16 and as E4M3 ({q}/{s})");
        ensure!(has(q) == has(s), "{q} and {s} must be resident together");
        if fp8 {
            ensure!(!bf16, "--fp8-decode holds {name} as E4M3 only, but its BF16 copy is resident");
        } else {
            ensure!(!fp8_pair, "{name} is BF16 by default, but an E4M3 copy ({q}) is resident");
        }
        found += usize::from(bf16 || fp8_pair);
    }
    ensure!(found == 2, "a layer holds two selectable projections, found {found} in {names:?}");
    Ok(())
}

/// The LM head, shared by the target and the MTP drafts: exactly one resident
/// representation (the checkpoint's BF16, or an E4M3 copy with FP32 per-row x
/// 128-K scales made at load, run through `qwen4_head_fp8` in 16-row spans).
pub enum Qwen4Head<'a> {
    Bf16(Allocation<'a>),
    Fp8 { values: Allocation<'a>, scales: Allocation<'a> },
    /// An MC compact view's trellis LM head (F32 logits through the dense trellis programs).
    Trellis(CoreWeights<'a>),
    /// An MC fp8-compact view's LM head: row-major E4M3 with FP32 128x128 block scales (F32
    /// logits through the native FP8 projection programs).
    BlockFp8 { values: Allocation<'a>, scales: Allocation<'a> },
}

impl Qwen4Head<'_> {
    pub fn allocations(&self) -> Vec<&Allocation<'_>> {
        match self {
            Self::Bf16(w) => vec![w],
            Self::Fp8 { values, scales } | Self::BlockFp8 { values, scales } => vec![values, scales],
            Self::Trellis(w) => vec![&w.payload, &w.suh, &w.svh],
        }
    }

    /// Whether the head belongs to an MC split view (trellis or block FP8).
    pub fn split(&self) -> bool {
        matches!(self, Self::Trellis(_) | Self::BlockFp8 { .. })
    }

    pub fn bytes(&self) -> usize {
        self.allocations().iter().map(|a| a.buffer.bytes).sum()
    }

    pub fn is_fp8(&self) -> bool {
        matches!(self, Self::Fp8 { .. })
    }
}

pub struct Qwen4Weights<'a> {
    /// Every layer once, or with the head split GPU 0's half of each.
    pub layers: Vec<Qwen4Layer<'a>>,
    /// GPU 1's half of every layer with the head split, otherwise empty.
    pub peer_layers: Vec<Qwen4Layer<'a>>,
    /// The final hyper-connection mixer: norm, w_down, w_up.
    pub mixer: [Allocation<'a>; 3],
    pub head: Qwen4Head<'a>,
    /// The native MTP layer (`mtp.*`), when loaded.
    pub mtp: Option<MtpWeights<'a>>,
}

impl Qwen4Weights<'_> {
    pub fn bytes(&self) -> usize {
        self.layers.iter().chain(&self.peer_layers).map(Qwen4Layer::bytes).sum::<usize>()
            + self.mtp.as_ref().map_or(0, MtpWeights::bytes)
            + self.mixer.iter().map(|a| a.buffer.bytes).sum::<usize>() + self.head.bytes()
    }

    /// Every layer (target and MTP) with its projections in the representation
    /// `fp8` selects and no other, and the head likewise: device bytes of the
    /// selectable weights as loaded (projections, head).
    pub fn check_single_residency(&self, fp8_projections: bool, fp8_head: bool) -> Result<(usize, usize)> {
        let mut projections = 0;
        for (index, layer) in self.layers.iter().chain(&self.peer_layers).chain(self.mtp.as_ref().map(|m| &m.layer)).enumerate() {
            let which = match index.checked_sub(self.layers.len()) {
                None => format!("layer {index}"),
                Some(peer) if peer < self.peer_layers.len() => format!("GPU 1's half of layer {peer}"),
                Some(_) => "the MTP layer".into(),
            };
            projections += layer.check_single_residency(fp8_projections).context(which)?;
        }
        ensure!(!self.head.split(), "a split view's LM head is trellis or block FP8");
        ensure!(self.head.is_fp8() == fp8_head, "the LM head is {} but {} was selected",
            if self.head.is_fp8() { "FP8" } else { "BF16" }, if fp8_head { "FP8" } else { "BF16" });
        Ok((projections, self.head.bytes()))
    }

    /// An MC split view (compact #610, fp8-compact #613): every target layer and the head hold
    /// the keep-list in the view's one split representation and nothing else in its place (the
    /// arenas fixed each owner's bytes).
    pub fn check_compact_residency(&self) -> Result<()> {
        // Native MTP shares the trellis head but has an independent core representation.
        if let Some(mtp) = &self.mtp {
            ensure!(matches!(self.head, Qwen4Head::Trellis(_)), "MC native MTP requires a trellis core");
            if mtp.layer.compact() {
                mtp.layer.check_compact_residency()?;
            } else {
                mtp.layer.check_single_residency(false).context("the MC MTP layer")?;
            }
        }
        let fp8 = matches!(self.head, Qwen4Head::BlockFp8 { .. });
        for (index, layer) in self.layers.iter().enumerate() {
            layer.check_compact_residency().with_context(|| format!("layer {index}"))?;
            ensure!(layer.fp8_split() == fp8, "layer {index}: split representation differs from the LM head's");
        }
        ensure!(self.head.split(), "a split view's LM head is trellis or block FP8");
        Ok(())
    }
}

/// Qwen's MTP drafter (vLLM `Qwen4ExpMultiTokenPredictor`): one full-attention
/// decoder layer (`mtp.layers.0`, no PLE) fed by the `residual_linear_shared`
/// feedback of the target's pre-mixer streams and the next token's embedding
/// (shared `embed_tokens`), its own stream mixer, and the shared `lm_head`.
pub struct MtpWeights<'a> {
    pub layer: Qwen4Layer<'a>,
    /// `pre_fc_norm_hidden` [4H], `pre_fc_norm_embedding` [H], `fc_hidden`, `fc_embedding` [H, H].
    pub norm_hidden: Allocation<'a>,
    pub norm_embed: Allocation<'a>,
    pub feedback: MtpFeedback<'a>,
    /// `mtp.hyper_connection_mixer`: norm, w_down, w_up. The drafts read the
    /// target's head ([`Qwen4Weights::head`]).
    pub mixer: [Allocation<'a>; 3],
}

/// The pair is always ordered hidden, embedding. Only the original BF16
/// matrices can enter the fused program.
pub enum MtpFeedback<'a> {
    Fused([Allocation<'a>; 2]),
    Split([SplitWeights<'a>; 2]),
}

impl MtpFeedback<'_> {
    /// Format of the hidden and embedding feedback pair alone. A uniform pair
    /// reports its code even when [`MtpWeights::residency`] reports a mixed draft.
    pub fn format(&self) -> &'static str {
        match self {
            Self::Fused(_) => "bf16",
            Self::Split([SplitWeights::Fp8 { .. }, _]) => "block-fp8",
            Self::Split([SplitWeights::Trellis(a), SplitWeights::Trellis(b)])
                if a.codebook.is_fitq() && a.codebook == b.codebook && a.bits != b.bits => "fitq2-dense",
            Self::Split([SplitWeights::Trellis(w), _]) => trellis_format(w),
        }
    }
}

fn trellis_format(w: &CoreWeights<'_>) -> &'static str {
    use cuteafd_loader_io::formats::{
        exl3_storage::Exl3Codebook,
        fitq2::{FITQ2_PLAIN8_KIND, FITQ2_PLAIN8_MARKER, slots::code_kind},
    };
    match (w.codebook, w.bits) {
        (Exl3Codebook::FitqF32, marker) if marker == FITQ2_PLAIN8_MARKER as usize => FITQ2_PLAIN8_KIND,
        (Exl3Codebook::FitqF32, marker) => code_kind(marker).unwrap_or("unsupported"),
        (Exl3Codebook::Mcg | Exl3Codebook::Mul1, 6) => "k6",
        (Exl3Codebook::Mcg | Exl3Codebook::Mul1, 8) => "k8",
        _ => "unsupported",
    }
}

impl<'a> MtpWeights<'a> {
    pub fn split_projections(&self) -> impl Iterator<Item = (&'static str, &SplitWeights<'a>)> {
        let fc: &[_] = match &self.feedback {
            MtpFeedback::Fused(_) => &[],
            MtpFeedback::Split(pair) => pair,
        };
        self.layer.split_projections().chain(["fc_hidden", "fc_embed"].into_iter().zip(fc))
    }

    pub fn envelope(&self) -> Vec<(String, &Allocation<'a>)> {
        let mut out = vec![("norm_hidden".into(), &self.norm_hidden), ("norm_embed".into(), &self.norm_embed)];
        match &self.feedback {
            MtpFeedback::Fused([h, e]) => out.extend([("fc_hidden".into(), h), ("fc_embed".into(), e)]),
            MtpFeedback::Split(pair) => {
                for (name, fc) in ["fc_hidden", "fc_embed"].into_iter().zip(pair) {
                    out.extend(fc.members().into_iter().map(|(kind, a)| (format!("{name}.{kind}"), a)));
                }
            }
        }
        out.extend(self.mixer.iter().enumerate().map(|(i, a)| (format!("mixer.{i}"), a)));
        out
    }

    pub fn bytes(&self) -> usize {
        self.layer.bytes() + self.envelope().into_iter().map(|(_, t)| t.buffer.bytes).sum::<usize>()
    }

    /// Validate the draft and report its dense core format. For FITQ, any
    /// difference among the layer and split feedback codes yields `fitq2-dense`.
    /// Fused BF16 feedback is reported separately by [`MtpFeedback::format`].
    pub fn residency(&self, hidden: usize) -> Result<&'static str> {
        if !self.layer.compact() {
            ensure!(matches!(self.feedback, MtpFeedback::Fused(_)), "split MTP feedback requires a compact layer");
            return Ok(if self.layer.has("w_in_fp8") { "fp8" } else { "bf16" });
        }
        self.layer.check_compact_residency()?;
        let fp8 = self.layer.fp8_split();
        let trellis = self.layer.trellis_projections().next().map(|(_, w)| w);
        let mut mixed = false;
        for (name, weight) in self.split_projections() {
            match weight {
                SplitWeights::Fp8 { .. } if fp8 => (),
                SplitWeights::Trellis(w) => {
                    let first = trellis.context("trellis MTP feedback requires a trellis layer")?;
                    ensure!(first.codebook == w.codebook && trellis_format(w) != "unsupported"
                        && (first.bits == w.bits || w.codebook.is_fitq()),
                        "{name}: inconsistent MTP projection representation");
                    mixed |= first.bits != w.bits;
                }
                _ => anyhow::bail!("{name}: inconsistent MTP projection representation"),
            }
        }
        match &self.feedback {
            MtpFeedback::Fused(pair) => {
                ensure!(!fp8 && pair.iter().all(|a| a.buffer.bytes == hidden * hidden * 2),
                    "expected BF16 feedback matrices for trellis MTP");
            }
            MtpFeedback::Split(pair) => {
                for weight in pair {
                    let shape = match weight {
                        SplitWeights::Fp8 { shape, .. } => *shape,
                        SplitWeights::Trellis(w) => w.shape,
                    };
                    ensure!(shape == [hidden, hidden], "wrong MTP feedback projection shape {shape:?}");
                }
            }
        }
        Ok(if mixed { "fitq2-dense" } else { trellis.map_or("block-fp8", trellis_format) })
    }
}

#[derive(Clone)]
pub struct Qwen4Loader<'a> {
    pub library: &'a NativeLibrary,
    pub checkpoint: &'a Checkpoint,
    /// Hold the GDN and attention in/out projections as E4M3 with FP32 128x128
    /// block scales only (the `qwen4_*_w8_*` programs); the BF16 source is
    /// device staging, freed once its copy is made.
    pub fp8_decode: bool,
    /// Scale rule of the E4M3 copies (projections, head).
    pub fp8_scales: crate::shared::fp8_linear::Fp8Scales,
    pub stream: *mut c_void,
    /// The coordinator's dense records: filled through the mount at once, or
    /// recorded for a push group (every transform runs on the GPU either way).
    pub dense: std::rc::Rc<crate::shared::experts::rtx::dense::DenseLoad<'a>>,
    pub(super) arenas: Option<std::rc::Rc<arena::Arenas<'a>>>,
    /// Load only this GPU's half of each layer's split sites (`ATTENTION_PLACEMENT=heads`).
    pub(super) half: Option<(std::rc::Rc<Qwen4Config>, usize)>,
}

impl<'a> Qwen4Loader<'a> {
    fn device(&self) -> Result<Device<'a>> {
        Ok(Device { library: self.library, id: self.library.cuda_get_device()? })
    }

    fn reader(&self) -> WeightReader<'a> {
        WeightReader { library: self.library, checkpoint: self.checkpoint }
    }

    pub fn tensor(&self, name: &str) -> Result<&CheckpointTensor> {
        self.reader().tensor(name)
    }

    /// Rows `rows` of a tensor (whole rows) as a landing rectangle.
    fn rect(&self, name: &str, rows: Option<std::ops::Range<usize>>) -> Result<crate::shared::experts::rtx::dense::Rect> {
        let tensor = self.tensor(name)?;
        let total = if tensor.meta.shape.len() >= 2 { tensor.meta.shape[0] } else { 1 };
        let row_bytes = usize::try_from(tensor.meta.byte_length)? / total;
        Ok(crate::shared::experts::rtx::dense::Rect { name: name.into(), path: self.checkpoint.snapshot.join(&tensor.shard),
            base: tensor.meta.byte_offset, row_bytes, rows: rows.unwrap_or(0..total), cols: 0..row_bytes })
    }

    /// The whole tensor, or this GPU's half of a split site, as landing rectangles in storage order.
    fn parts(&self, name: &str) -> Result<Vec<crate::shared::experts::rtx::dense::Rect>> {
        let whole = self.rect(name, None)?;
        let Some((cfg, rank)) = &self.half else { return Ok(vec![whole]) };
        let shape = &self.tensor(name)?.meta.shape;
        let cut = cuteafd_loader_qwen4::families::qwen4::head_split::cut(cfg, name, shape, *rank)?;
        let elements: usize = shape.iter().product();
        let width = whole.bytes() / elements;
        Ok(cut.rows.into_iter().map(|rows| crate::shared::experts::rtx::dense::Rect { rows,
            cols: cut.cols.start * width..cut.cols.end * width, ..whole.clone() }).collect())
    }

    /// `rects` one after the other from byte `at`, and the byte after them.
    fn packed(rects: Vec<crate::shared::experts::rtx::dense::Rect>, mut at: usize)
        -> (Vec<(crate::shared::experts::rtx::dense::Rect, usize)>, usize) {
        let lands = rects.into_iter().map(|rect| { let start = at; at += rect.bytes(); (rect, start) }).collect();
        (lands, at)
    }

    /// An allocation of `size` bytes (zeroed with `zero`) whose `lands` fill
    /// its first `bytes` unchanged (class 2); sizes match the mount loader's.
    fn landed(&self, name: &str, lands: Vec<(crate::shared::experts::rtx::dense::Rect, usize)>, bytes: usize, size: usize,
        zero: bool) -> Result<Allocation<'a>> {
        let device = self.device()?;
        let allocation = self.allocate(name, size)?;
        if zero { self.library.cuda_zero_bytes(allocation.buffer, allocation.buffer.bytes)?; }
        self.dense.operand(crate::shared::experts::rtx::dense::Operand { device: device.id, buffer: allocation.buffer,
            lands, bytes })?;
        Ok(allocation)
    }

    /// Records (or runs at once) one staged step on this GPU.
    fn step(&self, rects: Vec<crate::shared::experts::rtx::dense::Rect>,
        jobs: Vec<crate::shared::experts::rtx::dense::Job>) -> Result<()> {
        let device = self.device()?.id;
        self.dense.step(crate::shared::experts::rtx::dense::Step { device, rects, jobs }, self.stream)
    }

    /// BF16 matrices of `names` concatenated by rows, then `pad_rows` zero rows.
    fn rows(&self, names: &[String], pad_rows: usize) -> Result<Allocation<'a>> {
        let _memory_format = cuteafd_ffi::memory_ledger::format("bf16");
        let (lands, bytes) = self.row_lands(names, pad_rows)?;
        // As the reader: exactly the packed bytes, zeroed (padding rows stay zero).
        let data = lands.iter().map(|(r, _)| r.bytes()).sum();
        self.landed(&names.join("+"), lands, data, bytes, true)
    }

    fn row_lands(&self, names: &[String], pad_rows: usize)
        -> Result<(Vec<(crate::shared::experts::rtx::dense::Rect, usize)>, usize)> {
        let mut lands = Vec::new();
        let (mut at, mut cols, mut row_bytes) = (0usize, None, 0);
        for name in names {
            let tensor = self.tensor(name)?;
            let shape = &tensor.meta.shape;
            ensure!(tensor.meta.dtype == DType::Bf16 && shape.len() == 2 && shape[0] > 0
                && cols.is_none_or(|c| c == shape[1]), "Qwen packed rows require BF16 matrices sharing columns ({name})");
            cols = Some(shape[1]);
            let (parts, end) = Self::packed(self.parts(name)?, at);
            row_bytes = parts[0].0.width();
            lands.extend(parts);
            at = end;
        }
        ensure!(cols.is_some(), "empty Qwen row concatenation");
        Ok((lands, at + pad_rows * row_bytes))
    }

    fn one(&self, name: &str) -> Result<Allocation<'a>> {
        let _memory_format = cuteafd_ffi::memory_ledger::format("bf16");
        let tensor = self.tensor(name)?;
        ensure!(tensor.meta.dtype == DType::Bf16, "{name}: expected BF16, found {:?}", tensor.meta.dtype);
        self.unchanged(name)
    }

    /// The checkpoint bytes of `name` as stored.
    fn unchanged(&self, name: &str) -> Result<Allocation<'a>> {
        let (lands, bytes) = Self::packed(self.parts(name)?, 0);
        self.landed(name, lands, bytes, resident::native_operand_bytes(bytes), false)
    }

    /// Native FP32 values land unchanged; BF16 values widen exactly on the GPU.
    fn f32(&self, name: &str) -> Result<Allocation<'a>> {
        let _memory_format = cuteafd_ffi::memory_ledger::format("f32");
        let tensor = self.tensor(name)?;
        match tensor.meta.dtype {
            DType::F32 => self.unchanged(name),
            DType::Bf16 => {
                let rects = self.parts(name)?;
                let width = rects[0].width();
                let out = self.allocate(name, resident::native_operand_bytes(rects.iter().map(|r| r.bytes()).sum::<usize>() * 2))?;
                for (parts, window) in crate::shared::experts::rtx::dense::windows(&rects, 1)? {
                    let dst = cuteafd_ffi::CuteafdDeviceBuffer {
                        // SAFETY: these rows' FP32 values lie inside `out` (twice the BF16 bytes).
                        ptr: unsafe { out.buffer.ptr.cast::<u8>().add(window.start * width * 2) }.cast(),
                        bytes: window.len() * width * 2, ..out.buffer };
                    self.step(parts, vec![crate::shared::experts::rtx::dense::Job::Widen { at: 0,
                        bytes: window.len() * width, dst }])?;
                }
                Ok(out)
            }
            ref other => anyhow::bail!("{name}: expected BF16 or FP32, found {other:?}"),
        }
    }

    /// The scale is a target-arena view. Initialize its entire native extent,
    /// including padding, before recording checkpoint conversion for push.
    fn ple_scale(&self, p: &str) -> Result<Allocation<'a>> {
        let dtype = cuteafd_loader_qwen4::families::qwen4::weight_layout::ple_scale_dtype(self.checkpoint, p)?;
        let out = self.allocate(&format!("{p}.ple.scale"), 256)?;
        let mut initial = [0u8; 256];
        if dtype.is_none() { initial[..4].copy_from_slice(&1.0f32.to_le_bytes()); }
        self.library.copy_h2d(out.buffer, &initial)?;
        if let Some(dtype) = dtype {
            let name = format!("{p}.ple.ple_embedding.ngram_embedding.weight_scale");
            let rect = self.rect(&name, None)?;
            let dst = cuteafd_ffi::CuteafdDeviceBuffer { bytes: 4, ..out.buffer };
            match dtype {
                DType::F32 => self.dense.operand(crate::shared::experts::rtx::dense::Operand {
                    device: self.device()?.id, buffer: dst, lands: vec![(rect, 0)], bytes: 4 })?,
                DType::Bf16 => self.step(vec![rect], vec![crate::shared::experts::rtx::dense::Job::Widen {
                    at: 0, bytes: 2, dst }])?,
                _ => unreachable!("PLE scale headers already checked"),
            }
        }
        Ok(out)
    }

    /// The row concatenation of BF16 `names` as E4M3 values and FP32 128x128
    /// block scales, quantized on the GPU in whole 128-row windows (the BF16
    /// copy is never resident).
    fn block_fp8(&self, names: &[String], rows: usize, cols: usize) -> Result<(Allocation<'a>, Allocation<'a>)> {
        let (lands, bytes) = self.row_lands(names, 0)?;
        ensure!(bytes == resident::bf16_bytes(rows, cols), "{names:?}: BF16 [{rows}, {cols}] expected");
        let q = self.allocate(&format!("{}.fp8", names.join("+")), rows * cols)?;
        let scale = self.allocate(&format!("{}.scales", names.join("+")), resident::fp8_block_scale_bytes(rows, cols))?;
        let rects: Vec<_> = lands.into_iter().map(|(rect, _)| rect).collect();
        let kb = cols.div_ceil(128);
        for (parts, window) in crate::shared::experts::rtx::dense::windows_with_tail(&rects, 128)? {
            ensure!(window.start % 128 == 0, "FP8 block windows start on 128-row blocks");
            let n = window.len();
            let qw = cuteafd_ffi::CuteafdDeviceBuffer {
                // SAFETY: rows `window` of the E4M3 copy lie inside `q`.
                ptr: unsafe { q.buffer.ptr.cast::<u8>().add(window.start * cols) }.cast(), bytes: n * cols, ..q.buffer };
            let sw = cuteafd_ffi::CuteafdDeviceBuffer {
                // SAFETY: these rows' 128-row block scales lie inside `scale`.
                ptr: unsafe { scale.buffer.ptr.cast::<u8>().add(window.start / 128 * kb * 4) }.cast(),
                bytes: n.div_ceil(128) * kb * 4, ..scale.buffer };
            self.step(parts, vec![crate::shared::experts::rtx::dense::Job::RowQuant { rows: n, cols,
                rule: self.fp8_scales, q: qw, scale: sw, block: true, scale_repeat: Default::default() }])?;
        }
        Ok((q, scale))
    }

    fn hc(&self, prefix: &str, inject: bool) -> Result<[Allocation<'a>; 3]> {
        let mut di = vec![format!("{prefix}.input_mix_weight_down.weight")];
        if inject {
            di.push(format!("{prefix}.block_inject_weight.weight"));
        }
        Ok([self.one(&format!("{prefix}.hc_norm.weight"))?, self.rows(&di, 0)?,
            self.one(&format!("{prefix}.input_mix_weight_up.weight"))?])
    }

    /// Target layer `layer` over the view's split keep-list `core` (empty: BF16 projections).
    fn layer_in(&self, cfg: &Qwen4Config, core: &SplitKeep, layer: usize) -> Result<Qwen4Layer<'a>> {
        let p = format!("{PREFIX}layers.{layer}");
        if core.contains(&format!("{p}.mlp.shared_expert.down_proj")) {
            return self.compact_layer_at(core, &p, cfg.attention[layer], cfg.ple_layers.contains(&layer));
        }
        self.layer_at(cfg, &p, cfg.attention[layer], cfg.ple_layers.contains(&layer))
    }

    /// One whole keep-list projection of the view's split core into this rank's target arena:
    /// a compact view's trellis module, or fp8-compact's block FP8 conversion of the original.
    fn split(&self, core: &SplitKeep, stem: &str) -> Result<SplitWeights<'a>> {
        if core.trellis.contains_key(stem) {
            return Ok(SplitWeights::Trellis(self.trellis(&core.trellis, stem)?));
        }
        let shape = *core.fp8.get(stem).with_context(|| format!("{stem}: not in the split keep-list"))?;
        let (values, scales) = self.block_fp8_projection(stem, shape)?;
        Ok(SplitWeights::Fp8 { values, scales, shape })
    }

    /// The fp8-compact conversion of the BF16 keep-list projection `stem` `[n, k]` into its
    /// final arena slots: row-major E4M3 and FP32 128x128 block scales by the shared push
    /// loader's `FP8_RECIPE` (amax/448, round to nearest even). The BF16 rows are staged only.
    fn block_fp8_projection(&self, stem: &str, shape: [usize; 2]) -> Result<(Allocation<'a>, Allocation<'a>)> {
        use crate::shared::native_attention::{attention_records, AttentionRecord};
        use cuteafd_loader_qwen4::{families::qwen4::weight_layout::fp8_arena_names, families::qwen4::weight_layout::fp8_weight};
        let _memory_format = cuteafd_ffi::memory_ledger::format("fp8");
        let name = format!("{stem}.weight");
        let draft = stem.starts_with("mtp.") && self.checkpoint.view.as_ref().is_some_and(|v| v.fitq2().is_some());
        ensure!(draft || self.checkpoint.converts_to_fp8(&name), "{name}: fp8-compact does not select this projection");
        let layout = fp8_weight(stem, shape);
        let extents = layout.allocation_extents()?;
        let [values_name, scales_name] = fp8_arena_names(stem);
        let values = self.allocate(&values_name, usize::try_from(extents[0])?)?;
        let scales = self.allocate(&scales_name, usize::try_from(extents[1])?)?;
        let records = attention_records(&self.checkpoint.snapshot, &self.checkpoint.projection(stem)?,
            cuteafd_loader_placement::plan::checkpoint::CoreView::Fp8Compact, &layout,
            cuteafd_loader_placement::formats::native_attention::Fp8Role::exact("Qwen4 MoE keep-list projection", true),
            crate::shared::fp8_linear::Fp8Scales::Amax, values.buffer, Some(scales.buffer))?;
        for record in records {
            match record {
                AttentionRecord::Operand(operand) => self.dense.operand(operand)?,
                AttentionRecord::Step(step) => self.dense.step(step, self.stream)?,
            }
        }
        Ok((values, scales))
    }

    /// One whole trellis projection of the view's keep-list into this rank's target arena.
    fn trellis(&self, core: &BTreeMap<String, CoreProjection>, stem: &str) -> Result<CoreWeights<'a>> {
        let projection = core.get(stem).with_context(|| format!("{stem}: not in the compact keep-list"))?;
        let layout = crate::shared::dense_trellis::CoreWeightLayout::from_shared(
            cuteafd_loader_qwen4::families::qwen4::weight_layout::compact_weight(projection)?);
        layout.load_recorded_with(self.device()?, self.checkpoint, &self.dense, self.stream,
            |name, bytes| self.allocate(name, bytes))
    }

    /// A compact layer under `p`: the hyper-connection sites, router, PLE and GDN/attention
    /// vectors as the BF16 layer has them; the keep-list as trellis; the GDN `w_ba = [in_proj_b;
    /// in_proj_a]` and the shared-expert gate `shared.w_gate` [1, H] in BF16.
    fn compact_layer_at(&self, core: &SplitKeep, p: &str,
        attention: Qwen4Attention, ple: bool) -> Result<Qwen4Layer<'a>> {
        self.compact_layer_with(p, attention, ple, |stem| self.split(core, stem))
    }

    fn compact_layer_with(&self, p: &str, attention: Qwen4Attention, ple: bool,
        mut projection: impl FnMut(&str) -> Result<SplitWeights<'a>>) -> Result<Qwen4Layer<'a>> {
        let mut ops: HashMap<&'static str, Allocation<'a>> = HashMap::new();
        for (site, names) in [("attn_hyper_connection", ["attn.norm", "attn.w_di", "attn.w_up"]),
            ("mlp_hyper_connection", ["mlp.norm", "mlp.w_di", "mlp.w_up"])] {
            for (name, value) in names.into_iter().zip(self.hc(&format!("{p}.{site}"), true)?) {
                ops.insert(name, value);
            }
        }
        let mut split = BTreeMap::new();
        let mut load = |names: &[&'static str]| -> Result<()> {
            for &name in names {
                let (_, stem) = COMPACT_PROJECTIONS.iter().find(|(short, _)| *short == name).expect("compact name");
                split.insert(name, projection(&format!("{p}.{stem}"))?);
            }
            Ok(())
        };
        match attention {
            Qwen4Attention::Gdn => {
                let a = |name: &str| format!("{p}.linear_attn.{name}");
                load(&["qkv", "z"])?;
                ops.insert("w_ba", self.rows(&[a("in_proj_b.weight"), a("in_proj_a.weight")], 0)?);
                ops.insert("conv_w", self.f32(&a("conv1d.weight"))?);
                ops.insert("a_log", self.f32(&a("A_log"))?);
                ops.insert("dt_bias", self.f32(&a("dt_bias"))?);
                ops.insert("norm_w", self.one(&a("norm.weight"))?);
                load(&["out"])?;
            }
            Qwen4Attention::Full => {
                let a = |name: &str| format!("{p}.self_attn.{name}");
                ops.insert("q_norm", self.one(&a("q_norm.weight"))?);
                ops.insert("k_norm", self.one(&a("k_norm.weight"))?);
                ops.insert("iq_norm", self.one(&a("indexer.q_layernorm.weight"))?);
                ops.insert("ik_norm", self.one(&a("indexer.k_layernorm.weight"))?);
                load(&["q", "k", "v", "index_qk", "o"])?;
            }
        }
        let m = |name: &str| format!("{p}.mlp.{name}");
        ops.insert("gate", self.one(&m("gate.weight"))?);
        load(&["shared.gate", "shared.up", "shared.down"])?;
        ops.insert("shared.w_gate", self.one(&m("shared_expert_gate.weight"))?);
        if ple { self.ple_operands(p, &mut ops)?; }
        Ok(Qwen4Layer { attention, operands: ops, core: split, half: false })
    }

    fn ple_operands(&self, p: &str, ops: &mut HashMap<&'static str, Allocation<'a>>) -> Result<()> {
        let e = |name: &str| format!("{p}.ple.{name}");
        ops.insert("ple.w_kv", self.rows(&[e("key_proj.weight"), e("value_proj.weight")], 0)?);
        ops.insert("ple.norm_key", self.one(&e("norm_key.weight"))?);
        ops.insert("ple.norm_query", self.one(&e("norm_query.weight"))?);
        ops.insert("ple.norm_conv", self.one(&e("norm_conv.weight"))?);
        ops.insert("ple.conv_w", self.f32(&e("conv1d.weight"))?);
        ops.insert("ple.scale", self.ple_scale(p)?);
        Ok(())
    }

    /// The decoder layer under `p` (a target layer or `mtp.layers.0`).
    fn layer_at(&self, cfg: &Qwen4Config, p: &str, attention: Qwen4Attention, ple: bool) -> Result<Qwen4Layer<'a>> {
        let mut ops: HashMap<&'static str, Allocation<'a>> = HashMap::new();
        for (site, names) in [("attn_hyper_connection", ["attn.norm", "attn.w_di", "attn.w_up"]),
            ("mlp_hyper_connection", ["mlp.norm", "mlp.w_di", "mlp.w_up"])] {
            for (name, value) in names.into_iter().zip(self.hc(&format!("{p}.{site}"), true)?) {
                ops.insert(name, value);
            }
        }
        // The selectable projections' sources: BF16 operands, or with
        // `fp8_decode` their only resident copy, E4M3 with 128x128 block scales.
        let mut projections: Vec<(&'static str, Vec<String>)> = Vec::new();
        match attention {
            Qwen4Attention::Gdn => {
                let a = |name: &str| format!("{p}.linear_attn.{name}");
                projections.push(("w_in", ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"]
                    .map(|n| a(&format!("{n}.weight"))).to_vec()));
                // [10240, 1, 4] -> FP32 [10240, 4].
                ops.insert("conv_w", self.f32(&a("conv1d.weight"))?);
                ops.insert("a_log", self.f32(&a("A_log"))?);
                ops.insert("dt_bias", self.f32(&a("dt_bias"))?);
                ops.insert("norm_w", self.one(&a("norm.weight"))?);
                projections.push(("w_out", vec![a("out_proj.weight")]));
            }
            Qwen4Attention::Full => {
                let a = |name: &str| format!("{p}.self_attn.{name}");
                projections.push(("w_in", vec![a("q_proj.weight"), a("k_proj.weight"), a("v_proj.weight"),
                    a("indexer.index_qk_proj.weight")]));
                ops.insert("q_norm", self.one(&a("q_norm.weight"))?);
                ops.insert("k_norm", self.one(&a("k_norm.weight"))?);
                ops.insert("iq_norm", self.one(&a("indexer.q_layernorm.weight"))?);
                ops.insert("ik_norm", self.one(&a("indexer.k_layernorm.weight"))?);
                projections.push(("w_o", vec![a("o_proj.weight")]));
            }
        }
        if self.fp8_decode {
            // One representation per weight: each projection's E4M3 copy is
            // quantized on the GPU straight from staged BF16 rows.
            for projection in resident::layer_projections(cfg, attention, None) {
                let names = &projections.iter().find(|(operand, _)| *operand == projection.operand)
                    .context("projection to quantize")?.1;
                let (q, scale) = self.block_fp8(names, projection.rows, projection.cols)
                    .with_context(|| format!("{p} {}", projection.operand))?;
                let (fp8, scales) = resident::fp8_operands(projection.operand).context("projection operand")?;
                ops.insert(fp8, q);
                ops.insert(scales, scale);
            }
        } else {
            for (operand, names) in &projections { ops.insert(operand, self.rows(names, 0)?); }
        }
        let m = |name: &str| format!("{p}.mlp.{name}");
        ops.insert("gate", self.one(&m("gate.weight"))?);
        let shared = [m("shared_expert.gate_proj.weight"), m("shared_expert.up_proj.weight"), m("shared_expert_gate.weight")];
        let layout = cuteafd_loader_qwen4::families::qwen4::weight_layout::SharedGateUpLayout::new(cfg)?;
        ops.insert("shared.w_gate_up", self.rows(&shared, layout.padding_rows)?);
        ops.insert("shared.w_down", self.one(&m("shared_expert.down_proj.weight"))?);
        if ple { self.ple_operands(p, &mut ops)?; }
        Ok(Qwen4Layer { attention, operands: ops, core: BTreeMap::new(), half: self.half.is_some() })
    }

    /// Layers `0..layers` (all of them unless the caller stops early), the MTP
    /// layer with `mtp`, and the head shared by both: the checkpoint's BF16, or
    /// with `fp8_head` only an E4M3 copy (quantized on the host; the BF16 head
    /// never reaches the device).
    pub fn model(&self, cfg: &Qwen4Config, layers: usize, mtp: bool, fp8_head: bool) -> Result<Qwen4Weights<'a>> {
        let layers = layers.min(cfg.layers);
        self.model_placed(cfg, &vec![0; layers], &[(self.device()?, self.stream)], mtp, fp8_head)
    }

    /// The target's LM head: a split view's, an E4M3 copy with `fp8_head`, or the checkpoint's BF16.
    fn head(&self, cfg: &Qwen4Config, core: &SplitKeep, fp8_head: bool) -> Result<Qwen4Head<'a>> {
        Ok(if core.contains("lm_head") {
            ensure!(!fp8_head, "a split view's LM head has no separate E4M3 copy");
            match self.split(core, "lm_head")? {
                SplitWeights::Trellis(weights) => Qwen4Head::Trellis(weights),
                SplitWeights::Fp8 { values, scales, shape } => {
                    ensure!(shape == [cfg.vocab_size, cfg.hidden], "the fp8-compact LM head is [vocab, hidden]");
                    Qwen4Head::BlockFp8 { values, scales }
                }
            }
        } else if fp8_head {
            let tensor = self.tensor("lm_head.weight")?;
            ensure!(tensor.meta.dtype == DType::Bf16 && tensor.meta.shape == [cfg.vocab_size, cfg.hidden],
                "lm_head must be BF16 [vocab, hidden]");
            // Per-row x 128-K E4M3 (Row128) quantized on the GPU from staged rows.
            let (rows, cols) = (cfg.vocab_size, cfg.hidden);
            ensure!(cols % 128 == 0, "the FP8 head needs whole 128-K scale blocks");
            let values = self.allocate("lm_head.weight.fp8", (rows * cols).max(256))?;
            let scales = self.allocate("lm_head.weight.scales", (rows * (cols / 128) * 4).max(256))?;
            let whole = self.rect("lm_head.weight", None)?;
            for (parts, window) in crate::shared::experts::rtx::dense::windows(&[whole], 1)? {
                let target = crate::shared::fp8_load_quant::Target {
                    // SAFETY: rows `window` of the head's values and scales lie inside them.
                    q: cuteafd_ffi::CuteafdDeviceBuffer { ptr: unsafe { values.buffer.ptr.cast::<u8>().add(window.start * cols) }
                        .cast(), bytes: window.len() * cols, ..values.buffer },
                    q_stride: cols,
                    scales: cuteafd_ffi::CuteafdDeviceBuffer { ptr: unsafe { scales.buffer.ptr.cast::<u8>()
                        .add(window.start * (cols / 128) * 4) }.cast(), bytes: window.len() * (cols / 128) * 4, ..scales.buffer },
                    kmajor: None,
                };
                self.step(parts, vec![crate::shared::experts::rtx::dense::Job::Quant { rows: 0..window.len(), pitch: cols,
                    col0: 0, cols, layout: crate::shared::fp8_quant::Layout::Row128, rule: self.fp8_scales, target }])?;
            }
            tracing::info!("LM head (target and MTP) quantized to E4M3 on the GPU; no BF16 head is resident");
            Qwen4Head::Fp8 { values, scales }
        } else {
            let tensor = self.tensor("lm_head.weight")?;
            ensure!(tensor.meta.dtype == DType::Bf16 && tensor.meta.shape == [cfg.vocab_size, cfg.hidden],
                "lm_head must be BF16 [vocab, hidden]");
            Qwen4Head::Bf16(self.one("lm_head.weight")?)
        })
    }

    /// The head split (`ATTENTION_PLACEMENT=heads`): layers `0..layers` on both GPUs, each holding its half of
    /// the split sites; PLE, head, final mixer and MTP on the entry GPU.
    pub fn model_heads(&self, cfg: &Qwen4Config, layers: usize, ranks: [(Device<'a>, *mut c_void); 2], mtp: bool,
        fp8_head: bool) -> Result<Qwen4Weights<'a>> {
        use cuteafd_loader_qwen4::families::qwen4::head_split;
        ensure!(layers > 0 && layers <= cfg.layers && !self.fp8_decode, "invalid Qwen head split weights");
        if self.arenas.is_none() {
            return self.with_head_split_arenas(cfg, layers, &ranks, mtp, fp8_head, false)?
                .model_heads(cfg, layers, ranks, mtp, fp8_head);
        }
        let (half, whole) = (cfg.tp2_half()?, std::rc::Rc::new(cfg.clone()));
        let _entry = ranks[0].0.enter()?;
        let core = SplitKeep { trellis: BTreeMap::new(), fp8: BTreeMap::new() };
        let head = self.head(cfg, &core, fp8_head)?;
        let mtp = if mtp { Some(self.mtp(cfg)?) } else { None };
        let load = |rank: usize| -> Result<Vec<Qwen4Layer<'a>>> {
            let (device, stream) = ranks[rank];
            let loader = Qwen4Loader { stream, half: Some((whole.clone(), rank)), ..self.clone() };
            device.run(|| (0..layers).map(|layer| loader.layer_at(&half, &format!("{PREFIX}layers.{layer}"),
                cfg.attention[layer], rank == 0 && cfg.ple_layers.contains(&layer))).collect())
        };
        let mut halves = (0..head_split::RANKS).map(load).collect::<Result<Vec<_>>>()?.into_iter();
        Ok(Qwen4Weights { layers: halves.next().context("head split rank 0")?, peer_layers: halves.next().context("head split rank 1")?,
            mixer: self.hc(&format!("{PREFIX}hyper_connection_mixer"), false)?, head, mtp })
    }

    /// Whole-width layers follow the global owner map; head and draft stay on the entry owner.
    pub fn model_placed(&self, cfg: &Qwen4Config, owners: &[usize],
        ranks: &[(Device<'a>, *mut c_void)], mtp: bool, fp8_head: bool) -> Result<Qwen4Weights<'a>> {
        ensure!(!ranks.is_empty() && owners.len() <= cfg.layers && owners.iter().all(|&owner| owner < ranks.len()),
            "invalid Qwen weight placement");
        ensure!(ranks.iter().all(|(device, _)| std::ptr::eq(device.library, self.library)),
            "Qwen weight placement crosses native libraries");
        if self.arenas.is_none() {
            let loader = self.with_arenas(cfg, owners, ranks, mtp, fp8_head, false)?;
            return loader.model_placed(cfg, owners, ranks, mtp, fp8_head);
        }
        let _entry = ranks[0].0.enter()?;
        let core = SplitKeep {
            trellis: cuteafd_loader_qwen4::families::qwen4::weight_layout::compact_core(self.checkpoint, cfg)?,
            fp8: cuteafd_loader_qwen4::families::qwen4::weight_layout::fp8_core(self.checkpoint, cfg)?,
        };
        let head = self.head(cfg, &core, fp8_head)?;
        let mtp = if mtp {
            let trellis = cuteafd_loader_qwen4::families::qwen4::core::compact_mtp_projections(
                cfg, self.checkpoint, &core.trellis)?;
            Some(if trellis.is_empty() {
                self.mtp(cfg)?
            } else {
                let draft = SplitKeep { trellis, fp8: BTreeMap::new() };
                self.compact_mtp(draft.contains("mtp.fc_hidden"), |stem| self.split(&draft, stem))?
            })
        } else { None };
        Ok(Qwen4Weights {
            layers: owners.iter().enumerate().map(|(layer, &owner)| {
                let (device, stream) = ranks[owner];
                let loader = Qwen4Loader { library: self.library, checkpoint: self.checkpoint,
                    fp8_decode: self.fp8_decode, fp8_scales: self.fp8_scales, stream, dense: self.dense.clone(), arenas: self.arenas.clone(), half: None };
                device.run(|| loader.layer_in(cfg, &core, layer))
            }).collect::<Result<_>>()?,
            peer_layers: Vec::new(),
            mixer: self.hc(&format!("{PREFIX}hyper_connection_mixer"), false)?,
            head,
            mtp,
        })
    }

    fn compact_mtp(&self, split_feedback: bool,
        mut projection: impl FnMut(&str) -> Result<SplitWeights<'a>>) -> Result<MtpWeights<'a>> {
        let layer = self.compact_layer_with("mtp.layers.0", Qwen4Attention::Full, false, &mut projection)?;
        let feedback = if split_feedback {
            MtpFeedback::Split([projection("mtp.fc_hidden")?, projection("mtp.fc_embedding")?])
        } else {
            MtpFeedback::Fused([self.one("mtp.fc_hidden.weight")?, self.one("mtp.fc_embedding.weight")?])
        };
        Ok(MtpWeights {
            layer,
            norm_hidden: self.one("mtp.pre_fc_norm_hidden.weight")?,
            norm_embed: self.one("mtp.pre_fc_norm_embedding.weight")?,
            feedback,
            mixer: self.hc("mtp.hyper_connection_mixer", false)?,
        })
    }

    pub fn mtp(&self, cfg: &Qwen4Config) -> Result<MtpWeights<'a>> {
        ensure!(cfg.mtp_layers == 1, "the MTP drafter runs one MTP layer (config has {})", cfg.mtp_layers);
        ensure!(self.tensor("mtp.fc_hidden.weight").is_ok(), "the checkpoint has no MTP weights (mtp.*)");
        Ok(MtpWeights {
            layer: self.layer_at(cfg, "mtp.layers.0", Qwen4Attention::Full, false)?,
            norm_hidden: self.one("mtp.pre_fc_norm_hidden.weight")?,
            norm_embed: self.one("mtp.pre_fc_norm_embedding.weight")?,
            feedback: MtpFeedback::Fused([self.one("mtp.fc_hidden.weight")?, self.one("mtp.fc_embedding.weight")?]),
            mixer: self.hc("mtp.hyper_connection_mixer", false)?,
        })
    }
}

/// The split keep-list of the loaded view: a compact view's trellis modules or fp8-compact's
/// converted BF16 shapes (both empty at the original view).
struct SplitKeep {
    trellis: BTreeMap<String, CoreProjection>,
    fp8: BTreeMap<String, [usize; 2]>,
}

impl SplitKeep {
    fn contains(&self, stem: &str) -> bool {
        self.trellis.contains_key(stem) || self.fp8.contains_key(stem)
    }
}

#[cfg(test)]
#[path = "coordinator_golden_tests.rs"]
mod coordinator_golden_tests;

#[cfg(test)]
mod tests {
    use super::*;

    /// fp8-compact (#613): the coordinator arena carries exactly one E4M3 values slot and one
    /// FP32 block-scale slot per keep-list projection (no BF16 copy), and the shared push
    /// loader's conversion records for each one quantize every source row once, by the
    /// FP8_RECIPE (amax, 128x128 blocks), into exactly those slots.
    #[test]
    fn fp8_compact_keep_list_converts_into_its_admitted_arena_slots() -> Result<()> {
        use crate::shared::experts::rtx::dense::Job;
        use crate::shared::native_attention::{attention_records, AttentionRecord};
        use cuteafd_loader_qwen4::{families::qwen4::weight_layout::coordinator_arenas, families::qwen4::weight_layout::fp8_arena_names, families::qwen4::weight_layout::fp8_core, families::qwen4::weight_layout::fp8_weight};
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
        let dir = tempfile::tempdir()?;
        cuteafd_loader_qwen4::plan::testing::write_qwen4_moe_mc_snapshot(dir.path(), "mcg", 4);
        let checkpoint = Checkpoint::open_view(&CheckpointView::select(dir.path(), CoreView::Fp8Compact)?)?;
        let cfg = Qwen4Config::from_moe_hf(&checkpoint.config)?;
        let keep = fp8_core(&checkpoint, &cfg)?;
        assert_eq!(keep.len(), 261);
        let mut multi_step = false;
        let arenas = coordinator_arenas(&checkpoint, &cfg, &vec![0; cfg.layers], 1, false, Default::default(), 0)?;
        let views = arenas.iter().flat_map(|(_, layout)| layout.views().iter().map(|(name, v)| (name.clone(), v.bytes())))
            .collect::<BTreeMap<_, _>>();
        for (stem, &[n, k]) in &keep {
            let [values, scales] = fp8_arena_names(stem);
            assert_eq!(views.get(&values).copied(), Some((n * k).max(256)), "{stem}");
            assert_eq!(views.get(&scales).copied(), Some((n / 128 * (k / 128) * 4).max(256)), "{stem}");
            assert!(!views.keys().any(|name| name.starts_with(&format!("{stem}.weight")) && *name != values
                && *name != scales), "{stem}: no BF16 copy is resident");
            let layout = fp8_weight(stem, [n, k]);
            let buffer = |ptr: usize, bytes| cuteafd_ffi::CuteafdDeviceBuffer { ptr: ptr as *mut _, bytes, device_id: 0, flags: 0 };
            let records = attention_records(dir.path(), &checkpoint.projection(stem)?, CoreView::Fp8Compact, &layout,
                cuteafd_loader_placement::formats::native_attention::Fp8Role::exact("Qwen4 MoE keep-list projection", true),
                crate::shared::fp8_linear::Fp8Scales::Amax, buffer(1 << 20, n * k), Some(buffer(1 << 40, n / 128 * (k / 128) * 4)))?;
            // Steps stage contiguous 128-row source windows in order; each window's job reads
            // staging-local rows 0..len and writes exactly that window's E4M3 rows and FP32
            // block-scale rows, so the steps tile both arena slots once, with no gap or overlap.
            let (q_base, scale_base, scale_row) = (1usize << 20, 1usize << 40, k / 128 * 4);
            let mut next = 0;
            let mut steps = 0;
            for record in records {
                let AttentionRecord::Step(step) = record else { panic!("{stem}: BF16 sources convert in staged steps") };
                steps += 1;
                let start = next;
                for rect in &step.rects {
                    assert_eq!((rect.name.as_str(), rect.row_bytes, rect.cols.clone()),
                        (format!("{stem}.weight").as_str(), k * 2, 0..k * 2), "{stem}: whole BF16 source rows");
                    assert_eq!(rect.rows.start, next, "{stem}: source windows are contiguous and in order");
                    next = rect.rows.end;
                }
                assert!(start % 128 == 0 && next > start && (next % 128 == 0 || next == n), "{stem}: {start}..{next}");
                let [job] = step.jobs.as_slice() else { panic!("{stem}: one quant job per step") };
                let Job::Quant { rows: window, pitch, col0, cols, layout, rule, target } = job else { panic!("{stem}: quant job") };
                assert!(matches!(layout, crate::shared::fp8_load_quant::Layout::Block)
                    && *rule == crate::shared::fp8_linear::Fp8Scales::Amax, "{stem}");
                assert_eq!((window.clone(), *pitch, *col0, *cols), (0..next - start, k, 0, k), "{stem}: staging-local rows");
                assert_eq!((target.q.ptr as usize, target.q.bytes, target.q_stride), (q_base + start * k, (next - start) * k, k),
                    "{stem}: values window {start}..{next}");
                assert_eq!((target.scales.ptr as usize, target.scales.bytes),
                    (scale_base + start / 128 * scale_row, (next - start).div_ceil(128) * scale_row),
                    "{stem}: scale rows of window {start}..{next}");
            }
            assert_eq!(next, n, "{stem}: every source row quantizes once");
            multi_step |= steps > 1;
        }
        assert!(multi_step, "a keep-list projection (the head) spans several staging steps");
        Ok(())
    }

    /// Every byte both GPUs hold after a head-split load, against a whole load of the same checkpoint cut the
    /// way SparkInfer's `bench_cuteafd_qwen_tp2_halves` cuts the packed operands.
    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn head_split_holds_the_halves_the_programs_compute_over() -> Result<()> {
        use crate::shared::experts::rtx::dense::DenseLoad;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::t, plan::testing::write_snapshot};
        use std::os::unix::fs::FileExt;
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        for device in [0, 1] { fixture.configure_memory(&library, device, 1 << 30)?; }
        let mut config = qwen4_config(4);
        config["text_config"]["hidden_size"] = 128.into();
        config["text_config"]["ple_layer_ids"] = serde_json::json!([]);
        let cfg = Qwen4Config::from_hf(&config)?;
        let h = cfg.hidden;
        let mut tensors = vec![t("lm_head.weight", "BF16", &[cfg.vocab_size, h])];
        let hc = |p: String, inject: bool| [("hc_norm", vec![4 * h]), ("input_mix_weight_down", vec![4, h]), ("input_mix_weight_up", vec![h, 4]),
            ("block_inject_weight", vec![4, h])].into_iter().take(3 + usize::from(inject))
            .map(move |(n, shape)| t(format!("{p}.{n}.weight"), "BF16", &shape));
        tensors.extend(hc(format!("{PREFIX}hyper_connection_mixer"), false));
        for layer in 0..4 {
            let p = format!("{PREFIX}layers.{layer}");
            tensors.extend(hc(format!("{p}.attn_hyper_connection"), true).chain(hc(format!("{p}.mlp_hyper_connection"), true)));
            let shapes = if cfg.attention[layer] == Qwen4Attention::Gdn {
                vec![("linear_attn.in_proj_qkv.weight", vec![10240, h]), ("linear_attn.in_proj_z.weight", vec![6144, h]),
                    ("linear_attn.in_proj_b.weight", vec![48, h]), ("linear_attn.in_proj_a.weight", vec![48, h]),
                    ("linear_attn.out_proj.weight", vec![h, 6144]), ("linear_attn.norm.weight", vec![128])]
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
        for dtype in ["F32", "BF16"] {
            let mut tensors = tensors.clone();
            for layer in (0..4).filter(|&l| cfg.attention[l] == Qwen4Attention::Gdn) {
                let a = format!("{PREFIX}layers.{layer}.linear_attn");
                tensors.extend([t(format!("{a}.conv1d.weight"), dtype, &[10240, 1, 4]), t(format!("{a}.A_log"), dtype, &[48]),
                    t(format!("{a}.dt_bias"), dtype, &[48])]);
            }
            write_snapshot(fixture.directory(), &config, &tensors, None);
            let checkpoint = Checkpoint::open(fixture.directory())?;
            let mut seed = 0x9e37_79b9_7f4a_7c15u64;
            for tensor in &checkpoint.tensors {
                let bytes: Vec<u8> = (0..tensor.meta.byte_length).map(|_| {
                    seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17;
                    (seed >> 32) as u8
                }).collect();
                std::fs::File::options().write(true).open(checkpoint.snapshot.join(&tensor.shard))?
                    .write_all_at(&bytes, tensor.meta.byte_offset)?;
            }
            let loader = Qwen4Loader { library: &library, checkpoint: &checkpoint, fp8_decode: false,
                fp8_scales: crate::shared::fp8_linear::Fp8Scales::Amax, stream: std::ptr::null_mut(),
                dense: std::rc::Rc::new(DenseLoad::mount(&library)), arenas: None, half: None };
            let read = |a: &Allocation<'_>, bytes: usize| -> Result<Vec<u8>> {
                let mut out = vec![0; bytes];
                library.copy_d2h_quiescent(&mut out, cuteafd_ffi::CuteafdDeviceBuffer { bytes, ..a.buffer })?;
                Ok(out)
            };
            let whole = loader.model(&cfg, 4, false, false)?;
            let ranks = [0, 1].map(|id| (Device { library: &library, id }, std::ptr::null_mut()));
            let split = loader.model_heads(&cfg, 4, ranks, false, false)?;
            assert_eq!((split.layers.len(), split.peer_layers.len()), (4, 4));
            assert_eq!(read(split.head.allocations()[0], 4096)?, read(whole.head.allocations()[0], 4096)?);
            let admitted: usize = cuteafd_loader_qwen4::families::qwen4::weight_layout::head_split_arenas(&checkpoint, &cfg, 4, false,
                Default::default(), 0)?.iter().map(|(_, layout)| layout.payload_bytes()).sum();
            assert_eq!(split.bytes(), admitted);
            // Half of every block of rows (a negative block stays whole).
            let blocks = |sizes: &[isize], rank: usize| {
                let mut at = 0;
                sizes.iter().flat_map(|&size| {
                    let (start, n) = (at, size.unsigned_abs());
                    at += n;
                    if size < 0 { start..start + n } else { start + rank * n / 2..start + (rank + 1) * n / 2 }
                }).collect::<Vec<_>>()
            };
            for (rank, layers) in [&split.layers, &split.peer_layers].into_iter().enumerate() {
                for (layer, part) in layers.iter().enumerate() {
                    for (name, allocation) in part.operands() {
                        // (row or column blocks, bytes of one, values per row when columns are cut)
                        let (sizes, width, cols): (&[isize], usize, Option<usize>) = match name {
                            "w_in" if part.attention == Qwen4Attention::Gdn => (&[2048, 2048, 6144, 6144, 48, 48], 2 * h, None),
                            "w_in" => (&[12288, 512, 512, -640], 2 * h, None),
                            "conv_w" => (&[2048, 2048, 6144], 16, None),
                            "a_log" | "dt_bias" => (&[48], 4, None),
                            "shared.w_gate_up" => (&[640, 640, -1], 2 * h, None),
                            "w_out" | "w_o" => (&[6144], 2, Some(6144)),
                            "shared.w_down" => (&[640], 2, Some(640)),
                            _ => (&[], 1, None),
                        };
                        let source = whole.layers[layer].operands().find(|(n, _)| *n == name).unwrap().1;
                        let source = read(source, source.buffer.bytes)?;
                        let keep = blocks(sizes, rank);
                        let expected: Vec<u8> = match (sizes.is_empty(), cols) {
                            (true, _) => source,
                            (false, None) => keep.iter().flat_map(|&i| source[i * width..(i + 1) * width].iter().copied()).collect(),
                            (false, Some(cols)) => source.chunks_exact(cols * width).flat_map(|row|
                                keep.iter().flat_map(|&i| row[i * width..(i + 1) * width].iter().copied())).collect(),
                        };
                        assert!(expected.iter().any(|&b| b != 0));
                        assert_eq!(read(allocation, expected.len())?, expected, "{dtype} GPU {rank} layer {layer} {name}");
                        if name == "shared.w_gate_up" {
                            assert_eq!(allocation.buffer.bytes, 656 * 2 * h);
                            assert!(read(allocation, 656 * 2 * h)?[expected.len()..].iter().all(|&b| b == 0), "padding rows");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires an allocated CPU build slot and explicit NVMe fixture directory"]
    fn gdn_small_owners_match_admission_and_replay_payloads() -> Result<()> {
        use crate::shared::experts::rtx::dense::{self, DenseLoad};
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::t, plan::testing::write_snapshot};
        use std::os::unix::fs::FileExt;
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        let mut config = qwen4_config(1);
        config["text_config"]["hidden_size"] = 128.into();
        let cfg = Qwen4Config::from_hf(&config)?;
        let p = "model.language_model.layers.0";
        let a = format!("{p}.linear_attn");
        let mut tensors = vec![
            t("lm_head.weight", "BF16", &[cfg.vocab_size, cfg.hidden]),
            t(format!("{a}.in_proj_qkv.weight"), "BF16", &[cfg.gdn_conv_width(), cfg.hidden]),
            t(format!("{a}.in_proj_z.weight"), "BF16", &[cfg.gdn_value_width(), cfg.hidden]),
            t(format!("{a}.in_proj_b.weight"), "BF16", &[48, cfg.hidden]),
            t(format!("{a}.in_proj_a.weight"), "BF16", &[48, cfg.hidden]),
            t(format!("{a}.out_proj.weight"), "BF16", &[cfg.hidden, cfg.gdn_value_width()]),
            t(format!("{a}.conv1d.weight"), "BF16", &[cfg.gdn_conv_width(), 1, 4]),
            t(format!("{a}.norm.weight"), "BF16", &[128]),
            t(format!("{p}.mlp.gate.weight"), "BF16", &[2, cfg.hidden]),
            t(format!("{p}.mlp.shared_expert.gate_proj.weight"), "BF16", &[640, cfg.hidden]),
            t(format!("{p}.mlp.shared_expert.up_proj.weight"), "BF16", &[640, cfg.hidden]),
            t(format!("{p}.mlp.shared_expert_gate.weight"), "BF16", &[1, cfg.hidden]),
            t(format!("{p}.mlp.shared_expert.down_proj.weight"), "BF16", &[cfg.hidden, 640]),
        ];
        for (prefix, inject) in [(format!("{p}.attn_hyper_connection"), true),
            (format!("{p}.mlp_hyper_connection"), true),
            ("model.language_model.hyper_connection_mixer".to_string(), false)] {
            tensors.extend([t(format!("{prefix}.hc_norm.weight"), "BF16", &[cfg.hidden]),
                t(format!("{prefix}.input_mix_weight_down.weight"), "BF16", &[4, cfg.hidden]),
                t(format!("{prefix}.input_mix_weight_up.weight"), "BF16", &[cfg.hidden, 4])]);
            if inject { tensors.push(t(format!("{prefix}.block_inject_weight.weight"), "BF16", &[4, cfg.hidden])); }
        }
        for dtype in ["BF16", "F32"] {
            let mut tensors = tensors.clone();
            tensors.extend([t(format!("{a}.A_log"), dtype, &[48]), t(format!("{a}.dt_bias"), dtype, &[48])]);
            write_snapshot(fixture.directory(), &config, &tensors, None);
            let checkpoint = Checkpoint::open(fixture.directory())?;
            for tensor in &checkpoint.tensors {
                let bytes = match tensor.meta.dtype {
                    DType::Bf16 => (0..tensor.meta.byte_length / 2).flat_map(|i|
                        (((0.125 * (1 + i % 7) as f32).to_bits() >> 16) as u16).to_le_bytes()).collect::<Vec<_>>(),
                    DType::F32 => (0..tensor.meta.byte_length / 4).flat_map(|i|
                        (0.125 * (1 + i % 7) as f32).to_le_bytes()).collect(),
                    _ => unreachable!(),
                };
                std::fs::File::options().write(true).open(checkpoint.snapshot.join(&tensor.shard))?
                    .write_all_at(&bytes, tensor.meta.byte_offset)?;
            }
            let loader = Qwen4Loader { library: &library, checkpoint: &checkpoint, fp8_decode: false,
                fp8_scales: crate::shared::fp8_linear::Fp8Scales::Amax, stream: std::ptr::null_mut(),
                dense: std::rc::Rc::new(DenseLoad::mount(&library)), arenas: None, half: None };
            let fp8_loader = Qwen4Loader { fp8_decode: true, ..loader.clone() };
            let layouts = cuteafd_loader_qwen4::families::qwen4::weight_layout::coordinator_arenas(
                &checkpoint, &cfg, &[0], 1, false,
                resident::Qwen4Representation { fp8_projections: true, fp8_head: false }, 0)?;
            let payload = layouts.iter().map(|(_, layout)| layout.payload_bytes()).sum::<usize>();
            fixture.configure_memory(&library, 0, payload)?;
            let before = library.cuda_memory_info()?.0;
            let error = match fp8_loader.with_arenas(&cfg, &[0], &[(Device { library: &library, id: 0 },
                std::ptr::null_mut())], false, false, false) {
                Ok(_) => anyhow::bail!("startup admitted payload without live staging"),
                Err(error) => error,
            };
            assert!(error.to_string().contains("startup arenas and dense workspace"), "{error:#}");
            assert_eq!(library.cuda_memory_info()?.0, before, "refusal allocated a backing");
            fixture.configure_memory(&library, 0, 1 << 30)?;
            let mounted = loader.model(&cfg, 1, false, false)?;
            let admitted = resident::checkpoint_resident_bytes(&checkpoint, &cfg, 1, false,
                resident::Qwen4Representation::default())?;
            assert_eq!(mounted.bytes() as u64, admitted.target_bytes + admitted.head_bytes);
            let load = std::rc::Rc::new(DenseLoad::push(&library));
            let planning = Qwen4Loader { dense: load.clone(), ..loader };
            let (pushed, mut records) = dense::recording(|| planning.model(&cfg, 1, false, false))?;
            records.extend(load.sink.as_ref().unwrap().take_all());
            let sockets = tempfile::tempdir_in(fixture.directory())?;
            let _committed = crate::shared::experts::rtx::push::tests::receive_pushed(
                Device { library: &library, id: 0 }, None, &checkpoint.snapshot, sockets.path(), &records, None, 0, 0)?;
            assert_eq!(pushed.bytes(), mounted.bytes());
            let devices = cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&[0])?;
            for model in [&mounted, &pushed] {
                let receipts = model.allocation_receipts(devices)?;
                let backings = receipts.iter().filter(|r| r.allocation.view.is_none()).collect::<Vec<_>>();
                assert_eq!(backings.len(), 1);
                assert!(backings[0].allocation.id.contains("qwen4/target/"));
                assert!(receipts.iter().filter(|r| r.allocation.view.is_some()).count() > 10);
                assert_eq!(backings[0].allocation.bytes, model.bytes() as u64);
            }
            for (name, allocation) in mounted.layers[0].operands() {
                let other = &pushed.layers[0].operands[name];
                // Only logical widened rows are initialized below the native min-256 extent.
                let bytes = if ["a_log", "dt_bias"].contains(&name) { 48 * 4 } else { allocation.buffer.bytes };
                let read = |a: &Allocation<'_>| -> Result<Vec<u8>> {
                    let mut out = vec![0; bytes];
                    library.copy_d2h_quiescent(&mut out, cuteafd_ffi::CuteafdDeviceBuffer { bytes, ..a.buffer })?;
                    Ok(out)
                };
                assert_eq!(read(allocation)?, read(other)?, "{name}");
            }
            for key in ["a_log", "dt_bias"] {
                let mounted = &mounted.layers[0].operands[key];
                let pushed = &pushed.layers[0].operands[key];
                assert_eq!((mounted.buffer.bytes, pushed.buffer.bytes), (256, 256));
                let read = |allocation: &Allocation<'_>| -> Result<Vec<u8>> {
                    let mut bytes = vec![0; 48 * 4];
                    library.copy_d2h_quiescent(&mut bytes, allocation.buffer)?;
                    Ok(bytes)
                };
                assert_eq!(read(mounted)?, read(pushed)?);
            }
        }
        Ok(())
    }

    #[test]
    fn ple_scale_is_an_owner_arena_view_with_identical_mount_and_push_bytes() -> Result<()> {
        use crate::shared::experts::rtx::dense::DenseLoad;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_placement::{plan::testing::qwen4_config, plan::testing::t, plan::testing::write_snapshot};
        use cuteafd_loader_qwen4::plan::testing::qwen4_coordinator;
        use std::os::unix::fs::FileExt;
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.quiet_events(&library, true)?;
        for gpu in [0, 1] { fixture.configure_memory(&library, gpu, 1 << 30)?; }
        let mut config = qwen4_config(2);
        config["text_config"]["hidden_size"] = 128.into();
        config["text_config"]["shared_expert_intermediate_size"] = 64.into();
        config["text_config"]["num_experts"] = 64.into();
        config["text_config"]["ple_layer_ids"] = serde_json::json!([1]);
        let cfg = Qwen4Config::from_hf(&config)?;
        let p = "model.language_model.layers.0";
        let scale_name = format!("{p}.ple.ple_embedding.ngram_embedding.weight_scale");
        for (table_dtype, scalar_dtype) in [("BF16", "BF16"), ("F8_E4M3", "BF16"), ("F8_E4M3", "F32")] {
            let mut headers = qwen4_coordinator(&config, false);
            headers.push(t(format!("{p}.ple.ple_embedding.ngram_embedding.shard_0.weight"), table_dtype, &[16, 160]));
            if table_dtype != "BF16" { headers.push(t(&scale_name, scalar_dtype, &[1])); }
            write_snapshot(fixture.directory(), &config, &headers, None);
            let checkpoint = Checkpoint::open(fixture.directory())?;
            let old_scalar = if table_dtype == "BF16" { 1.0f32 } else {
                let source = checkpoint.tensors.iter().find(|t| t.meta.name == scale_name).unwrap();
                let bytes = if scalar_dtype == "BF16" { 0x3eabu16.to_le_bytes().to_vec() }
                    else { 0.3125f32.to_le_bytes().to_vec() };
                std::fs::File::options().write(true).open(checkpoint.snapshot.join(&source.shard))?
                    .write_all_at(&bytes, source.meta.byte_offset)?;
                // The previous standalone scalar's exact conversion, not an approximation.
                if scalar_dtype == "BF16" { f32::from_bits(u32::from(u16::from_le_bytes(bytes.try_into().unwrap())) << 16) }
                    else { f32::from_le_bytes(bytes.try_into().unwrap()) }
            };
            let mut expected = vec![0; 256];
            expected[..4].copy_from_slice(&old_scalar.to_le_bytes());
            for gpu in [0, 1] {
                let device = Device { library: &library, id: gpu };
                let ranks = [(Device { library: &library, id: 0 }, std::ptr::null_mut()),
                    (Device { library: &library, id: 1 }, std::ptr::null_mut())];
                let load = std::rc::Rc::new(DenseLoad::push(&library));
                let loader = Qwen4Loader { library: &library, checkpoint: &checkpoint, fp8_decode: false,
                    fp8_scales: crate::shared::fp8_linear::Fp8Scales::Amax, stream: std::ptr::null_mut(),
                    dense: std::rc::Rc::new(DenseLoad::mount(&library)), arenas: None, half: None };
                let mounted = device.run(|| loader.with_arenas(&cfg, &[gpu as usize, 1 - gpu as usize],
                    &ranks, false, false, false)?.ple_scale(p))?;
                let planning = Qwen4Loader { dense: load.clone(), ..loader }
                    .with_arenas(&cfg, &[gpu as usize, 1 - gpu as usize], &ranks, false, false, false)?;
                let pushed = device.run(|| planning.ple_scale(p))?;
                assert_ne!(mounted.buffer.ptr, pushed.buffer.ptr);
                let records = load.sink.as_ref().unwrap().take_all();
                if table_dtype != "BF16" {
                    let sockets = tempfile::tempdir_in(fixture.directory())?;
                    crate::shared::experts::rtx::push::tests::receive_pushed(device, None,
                        &checkpoint.snapshot, sockets.path(), &records, None, 0, gpu as usize)?;
                }
                for allocation in [&mounted, &pushed] {
                    let mut actual = vec![0; 256];
                    device.run(|| library.copy_d2h_quiescent(&mut actual, allocation.buffer))?;
                    assert_eq!(actual, expected, "table={table_dtype} scalar={scalar_dtype} gpu={gpu}");
                    let devices = cuteafd_loader_placement::placement::planner::CoordinatorDevices::new(&[0, 1])?;
                    let mut inventory = crate::shared::memory::receipts::Inventory::new(devices, "ple-test",
                        cuteafd_loader_placement::placement::planner::Lifetime::RESIDENT,
                        cuteafd_core::memory_layout::Category::Weights, "coordinator weights");
                    allocation.inventory(&mut inventory, "scale")?;
                    assert_eq!(inventory.receipts.iter().filter(|r| r.allocation.view.is_none()).count(), 1);
                    let view = inventory.receipts.iter().find(|r| r.allocation.view.is_some()).unwrap();
                    assert_eq!(view.allocation.bytes, 256);
                    assert!(inventory.receipts.iter().any(|r| r.allocation.id.contains(&format!("qwen4/target/rank{gpu}"))));
                    assert_eq!(allocation.buffer.device_id, gpu);
                }
                // The scalar's widening step must also appear in pre-upload
                // admission, on precisely the owner that records it.
                let owners = [gpu as usize, 1 - gpu as usize];
                let model = planning.model_placed(&cfg, &owners, &ranks, false, false)?;
                let records = load.sink.as_ref().unwrap().take_all();
                let charged = super::super::admission::dual_dense_staging(&checkpoint, &cfg, &owners,
                    false, false, false, &Default::default(), [0, 1])?;
                for rank in 0..2 {
                    let actual = crate::shared::experts::rtx::dense::RankLayout::new(
                        records.operands.clone(), records.steps.clone(), rank as i32)?.host_staging.bytes()?;
                    assert_eq!(charged[rank], actual as u64,
                        "table={table_dtype} scalar={scalar_dtype} owner={gpu} rank={rank}");
                }
                drop(model);
            }
        }
        Ok(())
    }

    #[test]
    fn a_projection_is_resident_in_exactly_one_representation() {
        projection_residency(&["w_in", "w_out", "conv_w"], false).unwrap();
        projection_residency(&["w_in", "w_o", "q_norm"], false).unwrap();
        projection_residency(&["w_in_fp8", "w_in_scale", "w_out_fp8", "w_out_scale"], true).unwrap();
        projection_residency(&["w_in_fp8", "w_in_scale", "w_o_fp8", "w_o_scale"], true).unwrap();
        // Dual copies (the old decode-only E4M3 route) are refused either way.
        for fp8 in [false, true] {
            let error = projection_residency(&["w_in", "w_in_fp8", "w_in_scale", "w_o", "w_o_fp8", "w_o_scale"], fp8)
                .unwrap_err().to_string();
            assert!(error.contains("BF16 and as E4M3"), "{error}");
        }
        assert!(projection_residency(&["w_in", "w_out"], true).is_err());
        assert!(projection_residency(&["w_in_fp8", "w_in_scale", "w_o_fp8", "w_o_scale"], false).is_err());
        assert!(projection_residency(&["w_in_fp8", "w_out_fp8", "w_out_scale"], true).is_err());
        assert!(projection_residency(&["w_in"], false).is_err());
    }
}
