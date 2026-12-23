//! NemoChonk Multi-Core (MC) compact core keep-list (`k8-compact`, `k6-compact`, `fp8-compact`).
//!
//! Matches `quantization/mcq/adapters/nemochonk.py` 1-for-1:
//! - GDP (`layers.{m}.attention.*`): `wq`, `wk`, `wv`, `wo_gate`, `wo` (independently calibrated;
//!   never concatenated into `wqkv.weight` when trellis or block-128 FP8).
//! - DSA (`layers.{m}.attention.*`): `wq`, `wk`, `wv`, `wo` (whole on owning GPU).
//! - Dense FFN (`layers.{m+1}.ffn.ffn.*`): `w1`, `w2`.
//! - Shared Experts (`layers.{m}.shared_experts.*`): `w1`, `w2`.
//! - LM Head: `output` (`Whole`, F32 logits).
//! - MTP Core (when present): `mtp_layers.0.attention.{wq,wk,wv,wo}`, `mtp_layers.0.shared_experts.{w1,w2}`,
//!   and the envelope `mtp_linear` (`[d, 2d]`, `Whole`) when the package stores it quantized
//!   ([`MtpLinear`]: #1079 encodes do; every earlier package keeps it plain BF16 and stays loadable).
//!
//! Narrow/routing/structural tensors (`tok_embeddings`, `norm`, `wide_residual_readout`,
//! `mtp_norm*`, `indexer.*`, `w_decay`, `w_beta`, `*_conv1d`, `decay.*`, `o_norm`,
//! `gate`, `router_biases`, `routed_expert_{down_proj,norm,up_proj}`, norms, wide-residual
//! scalars, vision) stay native BF16/F32 in every view.
use std::collections::BTreeMap;

use anyhow::{bail, ensure, Result};
use cuteafd_loader_io::formats::fitq2::{Kind, Manifest};
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
use cuteafd_loader_placement::{
    formats::trellis_core::{read_projections, CoreContract, CoreProjection, CoreSplit, CoreWeightLayout},
    plan::checkpoint::{Checkpoint, CoreView},
};

use super::config::{BlockFfn, BlockMixer, NemoChonkConfig};

/// How a package stores the MTP envelope projection `mtp_linear`. Encodes under the bundled-drafter
/// policy (#1079) store it at the core code; every package before them keeps it plain BF16 in every
/// view. Both load: the form is read from the package, never assumed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpLinear {
    /// Plain BF16 `mtp_linear.weight`, a native tensor (legacy packages).
    Bf16,
    /// On the core keep-list: a trellis (MC compact), block-FP8 (MC `fp8-compact`) or FITQ 2.0 linear.
    Quantized,
}

impl MtpLinear {
    /// The form from what the package holds: a quantized record and/or the plain BF16 tensor.
    /// Exactly one is accepted; neither or both is refused.
    pub fn from_storage(quantized: bool, plain: bool) -> Result<Self> {
        match (quantized, plain) {
            (true, false) => Ok(Self::Quantized),
            (false, true) => Ok(Self::Bf16),
            (false, false) => bail!(
                "NemoChonk MTP envelope mtp_linear is missing: neither a quantized record nor the plain BF16 tensor"
            ),
            (true, true) => bail!(
                "NemoChonk MTP envelope mtp_linear is stored twice: both a quantized record and the plain BF16 tensor"
            ),
        }
    }

    /// A compact MC view (`k8-compact`, `k6-compact`): `mtp_linear.trellis` or `mtp_linear.weight`.
    pub fn in_trellis_view(checkpoint: &Checkpoint) -> Result<Self> {
        Self::from_storage(
            checkpoint.contains_tensor("mtp_linear.trellis"),
            checkpoint.contains_tensor("mtp_linear.weight"),
        )
    }

    /// An MC `fp8-compact` view: the BF16 original is converted at load exactly when the view marks it.
    pub fn in_fp8_view(checkpoint: &Checkpoint) -> Result<Self> {
        let present = checkpoint.contains_tensor("mtp_linear.weight");
        let converted = present && checkpoint.converts_to_fp8("mtp_linear.weight");
        Self::from_storage(converted, present && !converted)
    }

    /// A native FITQ 2.0 manifest: the one `mtp_linear.weight` record is a linear or exact.
    pub fn in_fitq2(manifest: &Manifest) -> Result<Self> {
        let kind = manifest.records.get("mtp_linear.weight").map(|record| &record.kind);
        Self::from_storage(
            matches!(kind, Some(Kind::Linear { .. })),
            matches!(kind, Some(Kind::Exact)),
        )
    }

    /// Whether `mtp_linear` is on the core keep-list.
    pub fn quantized(self) -> bool {
        self == Self::Quantized
    }
}

/// Whether `checkpoint` carries the bundled MTP drafter: its envelope `mtp_linear` in either
/// [`MtpLinear`] form (a FITQ 2.0 record, a compact-view trellis or the plain BF16 tensor).
pub fn checkpoint_has_mtp(cfg: &NemoChonkConfig, checkpoint: &Checkpoint) -> bool {
    cfg.mtp.is_some()
        && match checkpoint.view.as_ref().and_then(|view| view.fitq2()) {
            Some(manifest) => manifest.records.contains_key("mtp_linear.weight"),
            None => {
                checkpoint.contains_tensor("mtp_linear.weight")
                    || checkpoint.contains_tensor("mtp_linear.trellis")
            }
        }
}

/// Whether a dense core projection stem (`mtp_linear`, `layers.{i}.attention.wq_a`, ...) belongs
/// to the MTP drafter: the envelope `mtp_linear` or a drafter block projection. Agrees with
/// [`weights::Part::MtpCore`] on every keep-list stem; program planning and FP8 shape binding
/// key drafter membership on this, never on the `mtp_layers.` prefix alone.
pub fn is_mtp_projection(stem: &str) -> bool {
    stem == "mtp_linear" || stem.starts_with("mtp_layers.")
}

/// First drafter tensor (`mtp_layers.*`, `mtp_norm*`) other than the envelope among `names`.
/// A package that keeps these but lost `mtp_linear` in both forms is damaged, not trunk-only.
pub fn drafter_remnant<'n>(mut names: impl Iterator<Item = &'n str>) -> Option<&'n str> {
    names.find(|name| name.starts_with("mtp_layers.") || name.starts_with("mtp_norm"))
}

/// Refuse a package whose drafter tensors survive without the envelope; see [`drafter_remnant`].
pub fn refuse_drafter_without_envelope<'n>(
    cfg: &NemoChonkConfig,
    has_mtp: bool,
    names: impl Iterator<Item = &'n str>,
) -> Result<()> {
    if cfg.mtp.is_some() && !has_mtp {
        if let Some(name) = drafter_remnant(names) {
            bail!(
                "NemoChonk package holds drafter tensor {name} but no MTP envelope \
                 (mtp_linear as BF16 weight or quantized core); refusing to load it trunk-only"
            );
        }
    }
    Ok(())
}

/// Trellis widths a compact NemoChonk MC core view may store (`k6-compact`, `k8-compact`).
pub const COMPACT_CORE_WIDTHS: &[usize] = &[6, 8];

/// Whether NemoChonk `shared_experts.{w1,w2}` splits evenly into H128 blocks across `ranks`.
/// Both Nano (`4096 / 2 = 2048`) and Flash (`7168 / 2 = 3584`) split evenly at TP2; any odd
/// synthetic width whose half is not H128-aligned falls back to whole alternating-rank placement.
pub const fn shared_expert_splits_h128(cfg: &NemoChonkConfig, ranks: usize) -> bool {
    let shared_w = cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts;
    ranks <= 1 || (shared_w % ranks == 0 && (shared_w / ranks) % 128 == 0)
}

/// Whether the vocabulary head splits over `ranks` cards into whole H128 output blocks, so each
/// card's half gives the same logits as the same columns of the whole head.
pub const fn head_splits_h128(cfg: &NemoChonkConfig, ranks: usize) -> bool {
    ranks <= 1 || (cfg.vocab_size % ranks == 0 && (cfg.vocab_size / ranks) % 128 == 0)
}

/// Logical `[out, in]` shape and TP split rule for `stem` when it is on the NemoChonk MC
/// compact keep-list; `None` for tensors that stay native BF16/F32 in every view. `mtp_linear`
/// has its geometry here; whether a package keeps it on the list is its [`MtpLinear`] form.
pub fn compact_core_shape_and_split(
    cfg: &NemoChonkConfig,
    stem: &str,
    ranks: usize,
) -> Option<([usize; 2], CoreSplit)> {
    let d = cfg.dim;
    let q_dim = cfg.n_heads * cfg.head_dim;
    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
    let shared_w = cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts;

    if stem == "output" {
        let split = if head_splits_h128(cfg, ranks) { CoreSplit::Output } else { CoreSplit::Whole };
        return Some(([cfg.vocab_size, d], split));
    }
    if let Some(mtp) = &cfg.mtp {
        if stem == "mtp_linear" {
            return Some(([d, 2 * d], CoreSplit::Whole));
        }
        if let Some(rest) = stem.strip_prefix("mtp_layers.0.") {
            return match rest {
                "attention.wq" => Some(([q_dim, d], CoreSplit::Whole)),
                "attention.wk" | "attention.wv" => Some(([kv_dim, d], CoreSplit::Whole)),
                "attention.wo" => Some(([d, q_dim], CoreSplit::Whole)),
                "shared_experts.w1" if mtp.is_moe => Some(([shared_w, d], CoreSplit::Whole)),
                "shared_experts.w2" if mtp.is_moe => Some(([d, shared_w], CoreSplit::Whole)),
                _ => None,
            };
        }
    }
    let rest = stem.strip_prefix("layers.")?;
    let (sub_str, tail) = rest.split_once('.')?;
    let sublayer: usize = sub_str.parse().ok()?;
    if sublayer >= cfg.n_layers {
        return None;
    }
    if cfg.sublayer_to_dense_block[sublayer].is_some() {
        return match tail {
            "ffn.ffn.w1" => Some(([cfg.hidden_dim, d], CoreSplit::Output)),
            "ffn.ffn.w2" => Some(([d, cfg.hidden_dim], CoreSplit::Input)),
            _ => None,
        };
    }
    let block_idx = cfg.sublayer_to_mixer_block[sublayer]?;
    let block = cfg.blocks[block_idx];
    if let Some(attn) = tail.strip_prefix("attention.") {
        return match block.mixer {
            BlockMixer::Gdp => {
                let g = &cfg.gdp;
                match attn {
                    "wq" => Some(([g.q_dim(), d], CoreSplit::Output)),
                    "wk" => Some(([g.k_dim(), d], CoreSplit::Output)),
                    "wv" => Some(([g.v_dim(), d], CoreSplit::Output)),
                    "wo_gate" => Some(([g.out_dim(), d], CoreSplit::Output)),
                    "wo" => Some(([d, g.out_dim()], CoreSplit::Input)),
                    _ => None,
                }
            }
            BlockMixer::Dsa { .. } => match attn {
                "wq" => Some(([q_dim, d], CoreSplit::Whole)),
                "wk" | "wv" => Some(([kv_dim, d], CoreSplit::Whole)),
                "wo" => Some(([d, q_dim], CoreSplit::Whole)),
                _ => None,
            },
        };
    }
    if matches!(block.ffn, BlockFfn::Moe { .. }) {
        let split_shared = shared_expert_splits_h128(cfg, ranks);
        return match tail {
            "shared_experts.w1" => Some((
                [shared_w, d],
                if split_shared { CoreSplit::Output } else { CoreSplit::Whole },
            )),
            "shared_experts.w2" => Some((
                [d, shared_w],
                if split_shared { CoreSplit::Input } else { CoreSplit::Whole },
            )),
            _ => None,
        };
    }
    None
}

/// Whether `stem` is on a package's compact keep-list: its geometry, and for `mtp_linear` the
/// package's [`MtpLinear`] form (`None`: no drafter).
pub fn on_keep_list(cfg: &NemoChonkConfig, stem: &str, mtp_linear: Option<MtpLinear>) -> bool {
    compact_core_shape(cfg, stem).is_some()
        && (stem != "mtp_linear" || mtp_linear == Some(MtpLinear::Quantized))
}

/// Logical `[out, in]` shape of `stem` when it is on the compact keep-list.
pub fn compact_core_shape(cfg: &NemoChonkConfig, stem: &str) -> Option<[usize; 2]> {
    compact_core_shape_and_split(cfg, stem, 1).map(|(shape, _)| shape)
}

/// Every compact keep-list projection (`{stem}.weight` -> `[out, in]`).
/// The keep-list: the trunk, and with `mtp` the MTP core in the package's [`MtpLinear`] form.
pub fn expected(cfg: &NemoChonkConfig, mtp: Option<MtpLinear>) -> BTreeMap<String, Vec<usize>> {
    let mut stems = vec!["output".to_string()];
    for block in &cfg.blocks {
        let m = block.mixer_sublayer;
        match block.mixer {
            BlockMixer::Gdp => {
                for leaf in ["wq", "wk", "wv", "wo_gate", "wo"] {
                    stems.push(format!("layers.{m}.attention.{leaf}"));
                }
            }
            BlockMixer::Dsa { .. } => {
                for leaf in ["wq", "wk", "wv", "wo"] {
                    stems.push(format!("layers.{m}.attention.{leaf}"));
                }
            }
        }
        match block.ffn {
            BlockFfn::None => {}
            BlockFfn::Dense { sublayer } => {
                stems.push(format!("layers.{sublayer}.ffn.ffn.w1"));
                stems.push(format!("layers.{sublayer}.ffn.ffn.w2"));
            }
            BlockFfn::Moe { sublayer } => {
                stems.push(format!("layers.{sublayer}.shared_experts.w1"));
                stems.push(format!("layers.{sublayer}.shared_experts.w2"));
            }
        }
    }
    if let Some(form) = mtp {
        if let Some(mtp_cfg) = &cfg.mtp {
            if form.quantized() {
                stems.push("mtp_linear".into());
            }
            for leaf in ["wq", "wk", "wv", "wo"] {
                stems.push(format!("mtp_layers.0.attention.{leaf}"));
            }
            if mtp_cfg.is_moe {
                stems.push("mtp_layers.0.shared_experts.w1".into());
                stems.push("mtp_layers.0.shared_experts.w2".into());
            }
        }
    }
    stems
        .into_iter()
        .map(|stem| {
            let shape = compact_core_shape(cfg, &stem)
                .expect("NemoChonk compact keep-list stem")
                .to_vec();
            (format!("{stem}.weight"), shape)
        })
        .collect()
}

/// Read and validate the trellis core of a compact NemoChonk MC view (`k8-compact`, `k6-compact`)
/// or a native FITQ 2.0 NemoChonk checkpoint (single `fq6` or `plain8` core, `rot_in=rot_out=128`).
pub fn compact_projections(
    cfg: &NemoChonkConfig,
    checkpoint: &Checkpoint,
    mtp: bool,
    codebook: Exl3Codebook,
    ranks: usize,
) -> Result<BTreeMap<String, CoreProjection>> {
    if let Some(view) = checkpoint.view.as_ref().filter(|v| v.fitq2().is_some()) {
        ensure!(
            codebook.is_fitq(),
            "NemoChonk native FITQ 2.0 core requires FITQ codebook, got {}",
            codebook.marker()
        );
        return super::fitq2::core_projections(cfg, view, mtp, ranks);
    }
    let view = checkpoint.core_view();
    ensure!(
        matches!(view, CoreView::K8Compact | CoreView::K6Compact),
        "NemoChonk CORE_VIEW={} has no trellis core (compact views: k8-compact, k6-compact)",
        view.name()
    );
    let form = if mtp { Some(MtpLinear::in_trellis_view(checkpoint)?) } else { None };
    let expected = expected(cfg, form);
    let selected = |name: &str| {
        name.starts_with("output.")
            || (name.starts_with("layers.") && !name.contains(".experts."))
            || (mtp && name.starts_with("mtp_layers.0.") && !name.contains(".experts."))
            || (form == Some(MtpLinear::Quantized) && name.starts_with("mtp_linear."))
    };
    let projections = read_projections(checkpoint, &expected, selected, |stem| {
        compact_core_shape_and_split(cfg, stem, ranks).map(|(_, split)| CoreContract {
            family: "NemoChonk",
            widths: COMPACT_CORE_WIDTHS,
            split,
            padded_outputs: false,
            view_varying: true,
        })
    })?;
    let mut core_codebook = None;
    for name in expected.keys() {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let projection = projections.get(stem).ok_or_else(|| {
            anyhow::anyhow!(
                "{stem}: CORE_VIEW={} stores the whole NemoChonk keep-list as trellis; this projection is not",
                view.name()
            )
        })?;
        ensure!(
            projection.codebook == codebook,
            "{stem}: trellis core codebook {}, the checkpoint declares {}",
            projection.codebook.marker(),
            codebook.marker()
        );
        let expected_book = *core_codebook.get_or_insert(projection.codebook);
        ensure!(
            projection.codebook == expected_book,
            "{stem}: trellis core mixes FITQ row-scale precision ({:?} vs {:?})",
            projection.codebook,
            expected_book
        );
    }
    Ok(projections)
}

/// Read and validate the keep-list converted at load by a NemoChonk MC `fp8-compact` view:
/// row-major E4M3 with FP32 128x128 block scales (`shared::fp8_load_quant`).
pub fn fp8_projections(
    cfg: &NemoChonkConfig,
    checkpoint: &Checkpoint,
    mtp: bool,
) -> Result<BTreeMap<String, [usize; 2]>> {
    let view = checkpoint.core_view();
    ensure!(
        view == CoreView::Fp8Compact,
        "NemoChonk CORE_VIEW={} converts no MC core to block-128 FP8",
        view.name()
    );
    let form = if mtp { Some(MtpLinear::in_fp8_view(checkpoint)?) } else { None };
    checkpoint.validate_fp8_roles("NemoChonk", |name| {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let listed = on_keep_list(cfg, stem, form);
        let role = if stem == "output" {
            "vocabulary head"
        } else if stem.contains(".shared_experts.") {
            "shared-expert projection"
        } else if stem.contains(".ffn.ffn.") {
            "dense FFN projection"
        } else if stem.contains(".attention.") {
            "attention/GDP projection"
        } else if stem == "mtp_linear" {
            "MTP envelope projection"
        } else {
            "non-core"
        };
        cuteafd_loader_placement::formats::native_attention::Fp8Role::exact(
            role,
            name.ends_with(".weight") && listed,
        )
    })?;
    let expected = expected(cfg, form);
    let mut projections = BTreeMap::new();
    for (name, shape) in &expected {
        let stem = name
            .strip_suffix(".weight")
            .expect("keep-list names end in .weight");
        ensure!(
            checkpoint.converts_to_fp8(name),
            "{stem}: CORE_VIEW=fp8-compact converts the whole NemoChonk keep-list; \
             the MC manifest's original core_tensors omit this projection"
        );
        let header = checkpoint
            .header(name)
            .ok_or_else(|| anyhow::anyhow!("{name}: fp8-compact source header missing"))?;
        ensure!(
            header.dtype == cuteafd_core::DType::Bf16 && header.shape == *shape,
            "{name}: fp8-compact converts the BF16 {shape:?} original; found {:?} {:?}",
            header.dtype,
            header.shape
        );
        ensure!(
            shape.iter().all(|n| n % 128 == 0),
            "{name}: FP8 block scales need whole 128x128 blocks"
        );
        projections.insert(stem.to_owned(), [shape[0], shape[1]]);
    }
    let converted = checkpoint
        .view
        .iter()
        .flat_map(|view| view.fp8_tensors())
        .filter(|name| checkpoint.converts_to_fp8(name))
        .count();
    ensure!(
        converted == projections.len(),
        "NemoChonk fp8-compact converts {converted} tensors; its keep-list has {}",
        projections.len()
    );
    Ok(projections)
}

/// Resident `CoreWeightLayout` of one compact keep-list projection on `(rank, ranks)`.
pub fn weight_layout(
    projection: &CoreProjection,
    rank: usize,
    ranks: usize,
) -> Result<CoreWeightLayout> {
    match projection.split {
        CoreSplit::Whole => CoreWeightLayout::new(projection, TrellisSide::Output, 0, 1),
        CoreSplit::Output => CoreWeightLayout::new(projection, TrellisSide::Output, rank, ranks),
        CoreSplit::Input => CoreWeightLayout::new(projection, TrellisSide::Input, rank, ranks),
    }
}

/// Arena tensor names of a block-128 `fp8-compact` projection's values and scales.
pub fn fp8_arena_names(stem: &str) -> [String; 2] {
    [format!("{stem}.weight.fp8"), format!("{stem}.weight.scales")]
}

/// Exact FP32 128x128 block-scale byte extent for `[rows, cols]`.
pub const fn fp8_block_scale_bytes(rows: usize, cols: usize) -> usize {
    rows.div_ceil(128) * cols.div_ceil(128) * 4
}
