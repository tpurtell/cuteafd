//! The Qwen4-35B-A3B MC core keep-list (#607 contract section 5.4): the dense projections an
//! MC quant's compact views (`k8-compact`, `k6-compact`) store as EXL3 trellis. Everything
//! else (GDN `in_proj_a`/`in_proj_b`, the shared-expert gate, the router, hyper-connections,
//! norms, conv, `A_log`/`dt_bias`, PLE projections and the vision tower)
//! stays BF16 in every view.
use super::{Qwen4Attention, Qwen4Config};
use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
use cuteafd_loader_placement::{formats::trellis_core::read_projections, formats::trellis_core::CoreContract, formats::trellis_core::CoreProjection, formats::trellis_core::CoreSplit};
use cuteafd_loader_placement::{plan::checkpoint::Checkpoint, plan::checkpoint::CoreView};
use anyhow::{ensure, Result};
use std::collections::BTreeMap;

/// Trellis widths of compact MC views. Native FITQ targets use `fitq2::FITQ2_DENSE_WIDTHS`.
pub const COMPACT_CORE_WIDTHS: &[usize] = &[6, 8];

const PREFIX: &str = "model.language_model.layers.";

/// The logical `[out, in]` shape of `stem` when it is on the compact keep-list.
pub fn compact_core_shape(cfg: &Qwen4Config, stem: &str) -> Option<[usize; 2]> {
    let h = cfg.hidden;
    if stem == "lm_head" {
        return Some([cfg.vocab_size, h]);
    }
    let rest = stem.strip_prefix(PREFIX)?;
    let (layer, name) = rest.split_once('.')?;
    let layer: usize = layer.parse().ok()?;
    let attention = *cfg.attention.get(layer)?;
    layer_projection_shape(cfg, attention, name)
}

fn layer_projection_shape(cfg: &Qwen4Config, attention: Qwen4Attention, name: &str) -> Option<[usize; 2]> {
    let h = cfg.hidden;
    let shared = cfg.shared_intermediate;
    Some(match (attention, name) {
        (_, "mlp.shared_expert.gate_proj" | "mlp.shared_expert.up_proj") => [shared, h],
        (_, "mlp.shared_expert.down_proj") => [h, shared],
        (Qwen4Attention::Gdn, "linear_attn.in_proj_qkv") => [cfg.gdn_conv_width(), h],
        (Qwen4Attention::Gdn, "linear_attn.in_proj_z") => [cfg.gdn_value_width(), h],
        (Qwen4Attention::Gdn, "linear_attn.out_proj") => [h, cfg.gdn_value_width()],
        (Qwen4Attention::Full, "self_attn.q_proj") => [2 * cfg.heads * cfg.head_dim, h],
        (Qwen4Attention::Full, "self_attn.k_proj" | "self_attn.v_proj") => [cfg.kv_heads * cfg.head_dim, h],
        (Qwen4Attention::Full, "self_attn.indexer.index_qk_proj") => [(cfg.index_heads + 1) * cfg.index_head_dim, h],
        (Qwen4Attention::Full, "self_attn.o_proj") => [h, cfg.heads * cfg.head_dim],
        _ => return None,
    })
}

/// Bundled drafter projections are independent of the target keep-list. Older MC
/// packages leave all of these in BF16, even in the compact views.
pub fn mtp_expected(cfg: &Qwen4Config) -> BTreeMap<String, Vec<usize>> {
    let mut shapes = BTreeMap::new();
    for name in ["fc_embedding", "fc_hidden"] {
        shapes.insert(format!("mtp.{name}.weight"), vec![cfg.hidden, cfg.hidden]);
    }
    for leaf in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "self_attn.indexer.index_qk_proj", "mlp.shared_expert.gate_proj",
        "mlp.shared_expert.up_proj", "mlp.shared_expert.down_proj"] {
        let shape = layer_projection_shape(cfg, Qwen4Attention::Full, leaf).expect("MTP projection");
        shapes.insert(format!("mtp.layers.0.{leaf}.weight"), shape.to_vec());
    }
    shapes
}

/// Read only the draft core when it is active. Do not include draft experts or
/// cause a target-only open to touch a private MTP shard.
pub fn compact_mtp_projections(cfg: &Qwen4Config, checkpoint: &Checkpoint, target: &BTreeMap<String, CoreProjection>)
    -> Result<BTreeMap<String, CoreProjection>> {
    let Some(head) = target.get("lm_head") else { return Ok(BTreeMap::new()) };
    let expected = mtp_expected(cfg);
    let projections = read_projections(checkpoint, &expected,
        |name| name.starts_with("mtp.") && !name.contains(".experts."),
        |stem| expected.contains_key(&format!("{stem}.weight")).then_some(CoreContract {
            family: "Qwen4 MoE MTP", widths: COMPACT_CORE_WIDTHS, split: CoreSplit::Whole,
            padded_outputs: false, view_varying: true,
        }))?;
    if !projections.is_empty() {
        // MCQ keeps the feedback pair exact (#349). Also accept packages with
        // both projections in trellis, but never a partial pair or block.
        let feedback = ["mtp.fc_embedding", "mtp.fc_hidden"];
        let exact = feedback.iter().all(|stem| !projections.contains_key(*stem));
        if exact {
            for stem in feedback {
                let name = format!("{stem}.weight");
                ensure!(checkpoint.header(&name).is_some_and(|header|
                    header.dtype == cuteafd_core::DType::Bf16 && header.shape == expected[&name]),
                    "{name}: expected exact BF16 MTP feedback matrix");
            }
        }
        let required = if exact { expected.len() - feedback.len() } else { expected.len() };
        ensure!(projections.len() == required, "incomplete Qwen4 MoE MTP trellis core");
        for (stem, projection) in &projections {
            ensure!(projection.codebook == head.codebook,
                "{stem}: MTP core codebook differs from the target core");
        }
    }
    Ok(projections)
}

/// Every keep-list projection, `{stem}.weight` to its logical `[out, in]` shape.
pub fn expected(cfg: &Qwen4Config) -> BTreeMap<String, Vec<usize>> {
    let mut stems = vec!["lm_head".to_string()];
    for layer in 0..cfg.layers {
        let root = format!("{PREFIX}{layer}");
        let attention: &[&str] = match cfg.attention[layer] {
            Qwen4Attention::Gdn => &["linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"],
            Qwen4Attention::Full => &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                "self_attn.indexer.index_qk_proj", "self_attn.o_proj"],
        };
        for leaf in attention.iter().chain(&["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj",
            "mlp.shared_expert.down_proj"]) {
            stems.push(format!("{root}.{leaf}"));
        }
    }
    stems.into_iter().map(|stem| {
        let shape = compact_core_shape(cfg, &stem).expect("keep-list stem").to_vec();
        (format!("{stem}.weight"), shape)
    }).collect()
}

/// The trellis core of a compact MC view (`k8-compact`, `k6-compact`): every keep-list
/// projection stored as one EXL3 module at the view's width, all in the checkpoint's
/// declared codebook (`codebook`; FITQ cores carry the width-bound FITQ codes). Whole
/// projections only: every Qwen4 MoE layout places attention, GDN and the shared expert by
/// whole layer. The original view stores the keep-list in BF16 and has no trellis core.
pub fn compact_projections(cfg: &Qwen4Config, checkpoint: &Checkpoint, codebook: Exl3Codebook)
    -> Result<BTreeMap<String, CoreProjection>> {
    let view = checkpoint.core_view();
    ensure!(matches!(view, CoreView::K8Compact | CoreView::K6Compact),
        "Qwen4 MoE CORE_VIEW={} has no trellis core (compact views: k8-compact, k6-compact)", view.name());
    let expected = expected(cfg);
    let selected = |name: &str| name.starts_with("lm_head.") || name.strip_prefix(PREFIX)
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(layer, leaf)| layer.parse::<usize>().is_ok_and(|layer| layer < cfg.layers)
            && !leaf.contains(".experts."));
    let projections = read_projections(checkpoint, &expected, selected, |stem| {
        compact_core_shape(cfg, stem).map(|_| CoreContract { family: "Qwen4 MoE", widths: COMPACT_CORE_WIDTHS,
            split: CoreSplit::Whole, padded_outputs: false, view_varying: true })
    })?;
    let mut core_codebook = None;
    for name in expected.keys() {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let projection = projections.get(stem).ok_or_else(|| anyhow::anyhow!(
            "{stem}: CORE_VIEW={} stores the whole Qwen4 MoE keep-list as trellis; this projection is not", view.name()))?;
        ensure!(projection.codebook == codebook,
            "{stem}: trellis core codebook {}, the checkpoint declares {}",
            projection.codebook.marker(), codebook.marker());
        let expected_book = *core_codebook.get_or_insert(projection.codebook);
        ensure!(projection.codebook == expected_book,
            "{stem}: trellis core mixes FITQ row-scale precision ({:?} vs {:?})",
            projection.codebook, expected_book);
    }
    Ok(projections)
}

/// The keep-list of the `fp8-compact` view (`docs/mc-checkpoints.md`): the original variant's
/// BF16 `core_tensors`, each converted at load into its arena slot as row-major E4M3 with
/// FP32 128x128 block scales (`FP8_RECIPE`), by stem to its logical `[out, in]` shape. The
/// view must convert exactly the keep-list (the MC manifest's original `core_tensors`):
/// every narrow or routing tensor (`in_proj_b`/`in_proj_a`, the shared-expert gate, the
/// router, hyper-connections, norms, PLE, the MTP dense core) stays BF16, and a keep-list
/// projection that is already E4M3 or not BF16 is refused.
pub fn fp8_projections(cfg: &Qwen4Config, checkpoint: &Checkpoint) -> Result<BTreeMap<String, [usize; 2]>> {
    let view = checkpoint.core_view();
    ensure!(view == CoreView::Fp8Compact, "Qwen4 MoE CORE_VIEW={} converts no core to FP8", view.name());
    checkpoint.validate_fp8_roles("Qwen4 MoE", |name| {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let role = if stem == "lm_head" { "vocabulary head" }
            else if stem.contains(".mlp.shared_expert.") { "shared-expert projection" }
            else if stem.contains(".linear_attn.") { "GDN projection" }
            else if stem.contains(".self_attn.") { "attention projection" } else { "non-core" };
        cuteafd_loader_placement::formats::native_attention::Fp8Role::exact(role,
            name.ends_with(".weight") && compact_core_shape(cfg, stem).is_some())
    })?;
    let expected = expected(cfg);
    let mut projections = BTreeMap::new();
    for (name, shape) in &expected {
        let stem = name.strip_suffix(".weight").expect("keep-list names end in .weight");
        ensure!(checkpoint.converts_to_fp8(name), "{stem}: CORE_VIEW=fp8-compact converts the whole Qwen4 MoE \
            keep-list; the MC manifest's original core_tensors omit this projection");
        let header = checkpoint.header(name)
            .ok_or_else(|| anyhow::anyhow!("{name}: fp8-compact source header missing"))?;
        ensure!(header.dtype == cuteafd_core::DType::Bf16 && header.shape == *shape, "{name}: fp8-compact converts \
            the BF16 {shape:?} original; found {:?} {:?}", header.dtype, header.shape);
        ensure!(shape.iter().all(|n| n % 128 == 0), "{name}: FP8 block scales need whole 128x128 blocks");
        projections.insert(stem.to_owned(), [shape[0], shape[1]]);
    }
    let converted = checkpoint.view.iter().flat_map(|view| view.fp8_tensors())
        .filter(|name| checkpoint.converts_to_fp8(name)).count();
    ensure!(converted == projections.len(), "Qwen4 MoE fp8-compact converts {converted} tensors; its keep-list \
        has {}", projections.len());
    Ok(projections)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_list_covers_the_contract_and_keeps_narrow_and_routing_tensors_bf16() -> anyhow::Result<()> {
        let config = serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        let cfg = Qwen4Config::from_moe_hf(&config)?;
        let gdn = "model.language_model.layers.0";
        let full = "model.language_model.layers.3";
        for (stem, shape) in [
            (format!("{gdn}.linear_attn.in_proj_qkv"), [8192, 2048]),
            (format!("{gdn}.linear_attn.in_proj_z"), [4096, 2048]),
            (format!("{gdn}.linear_attn.out_proj"), [2048, 4096]),
            (format!("{full}.self_attn.q_proj"), [8192, 2048]),
            (format!("{full}.self_attn.k_proj"), [512, 2048]),
            (format!("{full}.self_attn.v_proj"), [512, 2048]),
            (format!("{full}.self_attn.indexer.index_qk_proj"), [640, 2048]),
            (format!("{full}.self_attn.o_proj"), [2048, 4096]),
            (format!("{gdn}.mlp.shared_expert.gate_proj"), [512, 2048]),
            (format!("{full}.mlp.shared_expert.down_proj"), [2048, 512]),
            ("lm_head".to_string(), [248320, 2048]),
        ] {
            assert_eq!(compact_core_shape(&cfg, &stem), Some(shape), "{stem}");
            // Every kept projection is a whole number of 128-wide trellis tiles.
            assert!(shape.iter().all(|n| n % 128 == 0), "{stem}");
        }
        for stem in [
            format!("{gdn}.linear_attn.in_proj_a"), format!("{gdn}.linear_attn.in_proj_b"),
            format!("{gdn}.mlp.shared_expert_gate"), format!("{gdn}.mlp.gate"),
            format!("{gdn}.attn_hyper_connection.input_mix_weight_down"), format!("{full}.linear_attn.in_proj_qkv"),
            format!("{gdn}.self_attn.q_proj"), "model.language_model.layers.1.ple.key_proj".into(),
            "mtp.layers.0.self_attn.q_proj".into(), "model.language_model.layers.40.self_attn.q_proj".into(),
            "model.language_model.embed_tokens".into(),
        ] {
            assert_eq!(compact_core_shape(&cfg, &stem), None, "{stem}");
        }
        Ok(())
    }
}
