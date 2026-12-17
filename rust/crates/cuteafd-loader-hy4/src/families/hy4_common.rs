//! Shared Hy4 family primitives (`hy4` and `hy4_flash`).
//!
//! Holds the genuinely identical building blocks shared across the Hy4 family
//! (576-dim absorbed MLA KV cache record, DFly2 drafter & ViT vision config
//! parsing, core projection split classification, packed-arena matrix packing,
//! and routed-expert storage detection). `hy4` uses these directly; `hy4_flash`
//! will migrate onto them once its in-flight branches (#2618, #2620,
//! `work/hy4f-dfly2`) merge to `dev`.
use std::collections::BTreeMap;

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
use cuteafd_loader_placement::{formats::native_attention::Fp8Role, formats::native_attention::NativeLayout};
use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::CoreSplit, formats::trellis_core::CoreWeightLayout};
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;

pub const HEAD_STEM: &str = "lm_head";
pub const HEAD_WEIGHT: &str = "lm_head.weight";
pub const SPARSE_ATTENTION: &str = "deepseek_sparse_attention";
pub const PAGE_ROWS: usize = 64;

/// Whether the installed `PROGRAMS.json` manifest (if supplied) exports SM120 fused MUL1 decode
/// programs (`families.dense_trellis_k6.mul1_programs`) for every coordinator rank's MUL1 `lm_head`.
///
/// - Returns `Ok(false)` when `manifest_path` is `None` (no-manifest offline estimation), when no
///   rank carries a MUL1 `lm_head` (`rotation == 128`, `side == Output`), or when the manifest omits
///   the LM head stem (SM121 / pre-Stage-2 manifest).
/// - Fails closed (`Err`) if the manifest cannot be read/parsed, if any rank's MUL1 `lm_head` stem
///   fails ABI v16 validation (malformed or undeclared entry), or if ranks disagree on availability.
pub fn manifest_supports_mul1_head<'a>(
    manifest_path: Option<&std::path::Path>,
    heads: impl IntoIterator<Item = &'a CoreWeightLayout>,
) -> Result<bool> {
    let mul1_heads: Vec<&CoreWeightLayout> = heads
        .into_iter()
        .filter(|w| {
            w.stem == HEAD_STEM
                && w.side == TrellisSide::Output
                && w.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1
                && w.rotation == 128
        })
        .collect();
    if mul1_heads.is_empty() {
        return Ok(false);
    }
    let Some(path) = manifest_path else {
        return Ok(false);
    };
    let manifest: Value = serde_json::from_slice(
        &std::fs::read(path).with_context(|| format!("reading {}", path.display()))?,
    )
    .with_context(|| format!("parsing {}", path.display()))?;
    let mut found_any = false;
    let mut missing_any = false;
    for head in mul1_heads {
        match cuteafd_ffi::mul1_dense::manifest_has_mul1_decode(
            &manifest,
            head.shape[1],
            head.shape[0],
            head.width(),
            1,
            cuteafd_ffi::mul1_dense::Mul1Output::F32,
        )? {
            Some(_) => found_any = true,
            None => missing_any = true,
        }
    }
    ensure!(
        !(found_any && missing_any),
        "Hy4 manifest exports fused MUL1 lm_head for only a subset of coordinator ranks"
    );
    Ok(found_any)
}

/// Routed-expert storage representation detected from checkpoint headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Hy4ExpertStorage {
    /// Per-expert EXL3 trellis (`experts.{e}.{gate_proj,up_proj,down_proj}.{trellis,suh,svh,mul1|mcg}`).
    Exl3 { bits: usize, mul1: bool },
    /// Per-expert plain BF16 (`experts.{e}.{gate_proj,up_proj,down_proj}.weight`).
    Bf16PerExpert,
    /// Fused official BF16 (`experts.gate_up_proj` `[E, 2*I, H]` + `experts.down_proj` `[E, H, I]`).
    Bf16Fused,
}

/// Bundled 5-layer DFly2 drafter config (`dfly_*` top-level fields).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Hy4DflyConfig {
    pub layers: usize,
    pub target_kv_layers: Vec<usize>,
    pub target_index_layers: Vec<usize>,
    pub target_index_topk: usize,
    pub mask_token_id: u32,
    pub enable_hidden_correction: bool,
    pub enable_ihc: bool,
    pub attn_causal: bool,
    pub block_size: Option<usize>,
    pub mlp_type: String,
    pub mtp_fusion: String,
    pub num_speculative_tokens: usize,
}

/// Bundled ViT vision config (`vision_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct Hy4VisionConfig {
    pub hidden: usize,
    pub intermediate: usize,
    pub heads: usize,
    pub layers: usize,
    pub out_hidden: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub rms_norm_eps: f64,
}

pub fn json_int(value: &Value, family: &str, key: &str) -> Result<usize> {
    let n = value[key]
        .as_u64()
        .with_context(|| format!("{family} config lacks {key}"))?;
    ensure!(n > 0 && n <= (1 << 24), "invalid {family} {key}: {n}");
    Ok(n as usize)
}

pub fn json_float(value: &Value, family: &str, key: &str) -> Result<f64> {
    let x = value[key]
        .as_f64()
        .filter(|x| x.is_finite())
        .with_context(|| format!("{family} config lacks {key}"))?;
    ensure!(x > 0.0, "{family} {key} must be positive, found {x}");
    Ok(x)
}

pub fn json_bool(value: &Value, family: &str, key: &str, expected: bool) -> Result<()> {
    ensure!(
        value[key].as_bool() == Some(expected),
        "{family} {key} must be {expected}, found {}",
        value[key]
    );
    Ok(())
}

pub fn json_token_id(value: &Value, family: &str, key: &str, vocab: usize) -> Result<u32> {
    let id = value[key]
        .as_u64()
        .with_context(|| format!("{family} config lacks {key}"))?;
    ensure!(id < vocab as u64, "{family} {key} {id} is outside vocabulary {vocab}");
    Ok(u32::try_from(id)?)
}

pub fn json_token_ids(value: &Value, family: &str, vocab: usize, key: &str) -> Result<Vec<u32>> {
    let one = |id: &Value| -> Result<u32> {
        let id = id
            .as_u64()
            .with_context(|| format!("{family} {key} must be a token id"))?;
        ensure!(id < vocab as u64, "{family} {key} {id} is outside vocabulary {vocab}");
        Ok(u32::try_from(id)?)
    };
    match value {
        Value::Array(ids) if !ids.is_empty() => ids.iter().map(one).collect(),
        Value::Array(_) => bail!("{family} {key} must not be empty"),
        other => Ok(vec![one(other)?]),
    }
}

impl Hy4DflyConfig {
    pub fn from_hf(root: &Value, family: &str, target_layers: usize, vocab_size: usize) -> Result<Option<Self>> {
        let Some(layers) = root.get("dfly_num_hidden_layers").and_then(Value::as_u64) else {
            return Ok(None);
        };
        let layers = usize::try_from(layers)?;
        ensure!(layers > 0 && layers <= 16, "invalid {family} dfly_num_hidden_layers {layers}");
        let parse_layers = |key: &str| -> Result<Vec<usize>> {
            let arr = root[key]
                .as_array()
                .with_context(|| format!("{family} lacks {key}"))?;
            ensure!(arr.len() == layers, "{family} {key} length mismatch");
            arr.iter()
                .map(|entry| {
                    let id = entry
                        .as_u64()
                        .filter(|&id| (id as usize) < target_layers)
                        .with_context(|| format!("invalid {family} {key} entry {entry}"))?;
                    Ok(id as usize)
                })
                .collect()
        };
        let target_kv_layers = parse_layers("dfly_target_kv_layers")?;
        let target_index_layers = parse_layers("dfly_target_index_layer")?;
        let target_index_topk = json_int(root, family, "dfly_target_index_topk")?;
        let mask_token_id = json_token_id(root, family, "dfly_mask_token_id", vocab_size)?;
        let enable_hidden_correction = root["dfly_enable_hidden_correction"]
            .as_bool()
            .with_context(|| format!("{family} lacks dfly_enable_hidden_correction"))?;
        let enable_ihc = root
            .get("dfly_enable_ihc")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let attn_causal = root
            .get("dfly_attn_causal")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let block_size = root
            .get("dfly_block_size")
            .and_then(Value::as_u64)
            .map(|n| n as usize);
        let mlp_type = root
            .get("dfly_mlp_type")
            .and_then(Value::as_str)
            .unwrap_or("dense")
            .to_owned();
        let mtp_fusion = root["dfly_mtp_fusion"]
            .as_str()
            .with_context(|| format!("{family} lacks dfly_mtp_fusion"))?
            .to_owned();
        let num_speculative_tokens = root
            .get("speculative_config")
            .and_then(|s| s.get("num_speculative_tokens"))
            .and_then(Value::as_u64)
            .map(|n| n as usize)
            .or_else(|| block_size.and_then(|b| b.checked_sub(1)))
            .unwrap_or(layers);
        Ok(Some(Self {
            layers,
            target_kv_layers,
            target_index_layers,
            target_index_topk,
            mask_token_id,
            enable_hidden_correction,
            enable_ihc,
            attn_causal,
            block_size,
            mlp_type,
            mtp_fusion,
            num_speculative_tokens,
        }))
    }

    pub fn bundled(root: &Value) -> bool {
        root["dfly_num_hidden_layers"].as_u64() == Some(5)
    }

    /// Block rows processed by one DFly2 draft step: 1 anchor/bonus token + `num_speculative_tokens` masks.
    pub fn block_rows(&self) -> usize {
        self.num_speculative_tokens + 1
    }
}

impl Hy4VisionConfig {
    pub fn from_hf(root: &Value, family: &str) -> Result<Option<Self>> {
        let Some(v) = root.get("vision_config").filter(|v| v.is_object()) else {
            return Ok(None);
        };
        Ok(Some(Self {
            hidden: json_int(v, family, "hidden_size")?,
            intermediate: json_int(v, family, "intermediate_size")?,
            heads: json_int(v, family, "num_attention_heads")?,
            layers: json_int(v, family, "num_hidden_layers")?,
            out_hidden: json_int(v, family, "out_hidden_size")?,
            patch_size: json_int(v, family, "patch_size")?,
            spatial_merge_size: json_int(v, family, "spatial_merge_size")?,
            rms_norm_eps: json_float(v, family, "rms_norm_eps")?,
        }))
    }
}

/// Detect routed-expert storage at `layer` from checkpoint safetensors headers.
pub fn detect_expert_storage(checkpoint: &Checkpoint, family: &str, layer: usize) -> Result<Hy4ExpertStorage> {
    let trellis_name = format!("model.layers.{layer}.mlp.experts.0.gate_proj.trellis");
    if let Some(header) = checkpoint.header(&trellis_name) {
        let bits = header
            .shape
            .get(2)
            .map(|rows| rows / 16)
            .filter(|bits| (1..=8).contains(bits))
            .ok_or_else(|| {
                anyhow::anyhow!("{trellis_name}: EXL3 trellis shape {:?} encodes no width", header.shape)
            })?;
        let mul1 = checkpoint.contains_tensor(&format!("model.layers.{layer}.mlp.experts.0.gate_proj.mul1"));
        return Ok(Hy4ExpertStorage::Exl3 { bits, mul1 });
    }
    let fused_name = format!("model.layers.{layer}.mlp.experts.gate_up_proj");
    if let Some(header) = checkpoint.header(&fused_name) {
        ensure!(
            header.dtype == cuteafd_core::DType::Bf16,
            "{fused_name}: unsupported {family} fused routed expert dtype {:?}",
            header.dtype
        );
        return Ok(Hy4ExpertStorage::Bf16Fused);
    }
    let per_expert_name = format!("model.layers.{layer}.mlp.experts.0.gate_proj.weight");
    if let Some(header) = checkpoint.header(&per_expert_name) {
        ensure!(
            header.dtype == cuteafd_core::DType::Bf16,
            "{per_expert_name}: unsupported {family} routed expert dtype {:?}",
            header.dtype
        );
        return Ok(Hy4ExpertStorage::Bf16PerExpert);
    }
    bail!(
        "{family} checkpoint lacks routed expert headers at layer {layer} \
         ({trellis_name}, {fused_name}, or {per_expert_name})"
    )
}

/// Classify whether a Hy4 / Hy4-flash core projection splits across two
/// coordinator GPUs under `HeadSplit` / `ContextSplit`.
pub fn core_split(stem: &str) -> CoreSplit {
    if stem == HEAD_STEM {
        return CoreSplit::Output;
    }
    if let Some(leaf) = stem.rsplit_once('.').map(|(_, l)| l) {
        if stem.contains(".self_attn.") {
            return match leaf {
                "q_b_proj" | "kv_b_proj" | "linear_gate" => CoreSplit::Output,
                "o_proj" => CoreSplit::Input,
                _ => CoreSplit::Whole,
            };
        }
        if stem.contains(".mlp.shared_experts.")
            || (stem.contains(".mlp.")
                && !stem.contains(".experts.")
                && !stem.contains("routed_expert_")
                && !stem.ends_with(".mlp.gate")
                && !stem.contains(".mlp.gate."))
        {
            return match leaf {
                "gate_proj" | "up_proj" => CoreSplit::Output,
                "down_proj" => CoreSplit::Input,
                _ => CoreSplit::Whole,
            };
        }
    }
    CoreSplit::Whole
}

/// Add one linear matrix (EXL3 compact core, runtime-derived block-FP8, or BF16)
/// to a coordinator rank's packed target arena view list.
#[allow(clippy::too_many_arguments)]
pub fn add_arena_matrix(
    checkpoint: &Checkpoint,
    core_projections: &BTreeMap<String, CoreProjection>,
    fp8_role: fn(&str) -> Fp8Role,
    stem: &str,
    shape: [usize; 2],
    split: CoreSplit,
    rank: usize,
    ranks: usize,
    views: &mut Vec<(String, usize)>,
    core_map: &mut BTreeMap<String, CoreWeightLayout>,
    fp8_map: &mut BTreeMap<String, NativeLayout>,
) -> Result<()> {
    let effective_ranks = if split == CoreSplit::Whole { 1 } else { ranks };
    let effective_rank = if split == CoreSplit::Whole { 0 } else { rank };

    if let Some(proj) = core_projections.get(stem) {
        let side = if effective_ranks > 1 && split == CoreSplit::Input {
            TrellisSide::Input
        } else {
            TrellisSide::Output
        };
        let layout = if stem == HEAD_STEM && effective_ranks == 2 {
            CoreWeightLayout::output_shard(proj, effective_rank)?
        } else {
            CoreWeightLayout::new(proj, side, effective_rank, effective_ranks)?
        };
        views.extend(layout.arena_tensors(stem)?);
        core_map.insert(stem.to_owned(), layout);
        return Ok(());
    }

    let weight_name = format!("{stem}.weight");
    let [mut n, mut k] = shape;
    if effective_ranks == 2 {
        match split {
            CoreSplit::Output => {
                if stem == HEAD_STEM {
                    n = cuteafd_loader_io::shared::vocabulary::shard(n, 128, effective_rank)?.len();
                } else {
                    ensure!(n % 2 == 0, "{stem}: output dim {n} does not divide TP2");
                    n /= 2;
                }
            }
            CoreSplit::Input => {
                ensure!(k % 2 == 0, "{stem}: input dim {k} does not divide TP2");
                k /= 2;
            }
            CoreSplit::Whole => {}
        }
    }

    let role = fp8_role(&weight_name);
    if checkpoint.converts_to_fp8(&weight_name) && role.supported {
        let [stored_n, stored_k] = role.stored_shape([n, k])?;
        let payload = stored_n * stored_k;
        let scales = ((stored_n / 128) * (stored_k / 128) * 4).max(256);
        views.push((format!("{stem}.payload"), payload));
        views.push((format!("{stem}.scales"), scales));
        fp8_map.insert(
            stem.to_owned(),
            NativeLayout {
                stem: stem.to_owned(),
                shape: [stored_n, stored_k],
                fp8: true,
                rank: effective_rank,
                ranks: effective_ranks,
                split,
            },
        );
        return Ok(());
    }

    views.push((
        weight_name,
        n.checked_mul(k)
            .and_then(|v| v.checked_mul(2))
            .with_context(|| format!("{stem}: BF16 weight size overflow"))?,
    ));
    Ok(())
}

/// Exact Hy4 / Hy4-flash program ops (family prefix removed) whose zero-waste live twin the
/// bucketed sections launch (#648). Mirrors `scripts/lib/wip_aot_scopes.py` `HY4_LIVE_OPS` /
/// `HY4_LIVE_RECORD_OPS` (a script test keeps the two lists equal).
pub const LIVE_OPS: &[&str] = &[
    "ihc_pre", "ihc_post", "ihc_post_pre", "engram_head_norm", "engram_gate_add",
    "indexer_query_rope", "indexer_pool_group", "indexer_score_groups", "indexer_topk_expand",
    "indexer_scored_topk", "indexer_merge_expand_owned", "index_post", "index_topk_decode",
    "scored_index_topk_decode", "dsa_candidate_merge", "lse_combine2", "mla_gate_uv_dsa",
    "post_silu_split_dense", "post_silu_split_shared", "rms_norm_3072", "rms_norm_128", "rms_norm_6144",
    "route_weights", "router", "expert_input_quant", "q_a", "kv_a", "q_b_dsa", "q_b_swa", "linear_gate_dsa",
    "linear_gate_swa", "o_proj_dsa", "o_proj_swa", "indexer_wq_b", "indexer_wk", "indexer_weights", "engram_key",
    "engram_value", "latent_down", "latent_up", "dense_gate_up", "dense_down", "shared_gate_up", "shared_down",
];
/// Record-format program op prefixes with live twins (every non-BMS record).
pub const LIVE_RECORD_OPS: &[&str] = &[
    "mla_rank_norm_pack_", "mla_dsa_decode_", "mla_dsa_partial_", "mla_swa_decode_", "mla_q_absorb_", "mla_sink_gate_uv_",
];

/// Whether the exact program `suffix` (family prefix removed) has a live twin: BMS pages
/// (`i4m` records) and the `*_m128` wide decode exports have none.
fn live_twinned(suffix: &str, params: &Value) -> bool {
    if suffix.ends_with("_live") || suffix.ends_with("_m128") || suffix.starts_with("mla_bms_")
        || params["kv_cache"].as_str().is_some_and(|kv| kv.starts_with("i4m"))
    {
        return false;
    }
    LIVE_OPS.contains(&suffix) || LIVE_RECORD_OPS.iter().any(|prefix| suffix.starts_with(prefix))
}

/// Proves from the installed `PROGRAMS.json` that the launch geometry (`hy4`/`hy42`,
/// `hy4f`/`hy4f2`) carries every zero-waste live twin its bucketed sections launch (#648),
/// without trusting the build seal: each exact program [`LIVE_OPS`] / [`LIVE_RECORD_OPS`]
/// select needs a `*_live` entry marked `params.live_rows = true` whose ABI is the exact one
/// plus the trailing live-rows pointer, and so does each generic dense-trellis input/output
/// program the family's target projections route through. `Err` names the first gap; any gap
/// (or no manifest) means not proven, so the launch charges the exact-row census.
pub fn live_twins_proof(manifest: Option<&std::path::Path>, geometry: &str) -> std::result::Result<(), String> {
    let path = manifest.ok_or("no installed PROGRAMS.json")?;
    let text = std::fs::read_to_string(path).map_err(|error| format!("reading {}: {error}", path.display()))?;
    let manifest: Value = serde_json::from_str(&text).map_err(|error| format!("parsing {}: {error}", path.display()))?;
    let programs = manifest["programs"].as_array().ok_or("PROGRAMS.json has no programs")?;
    let twins = cuteafd_loader_placement::serving_capacity::decode_graph_buckets::PackagedTwins::new(&manifest)?;
    let mut required = 0;
    for entry in programs.iter().filter(|entry| entry["family"].as_str() == Some(geometry)) {
        let name = entry["name"].as_str().ok_or("unnamed program")?;
        let suffix = name.strip_prefix(geometry).and_then(|rest| rest.strip_prefix('_'))
            .ok_or_else(|| format!("{geometry} program {name} lacks the {geometry}_ prefix"))?;
        if entry["params"]["live_rows"].as_bool() == Some(true) || !live_twinned(suffix, &entry["params"]) {
            continue;
        }
        twins.check(name)?;
        required += 1;
    }
    if !twins.contains(&format!("{geometry}_router")) || required == 0 {
        return Err(format!("no {geometry} router program"));
    }
    // The target projections' generic trellis input/output programs (head, drafter and
    // kv_b shapes stay exact-row). The row-policy table must exist and list at least one
    // target projection of this architecture; every field it is read for must be present.
    let architecture = geometry.strip_suffix('2').unwrap_or(geometry);
    let policies = manifest["families"]["dense_trellis_k6"]["row_policies"].as_array()
        .ok_or("PROGRAMS.json has no dense_trellis_k6 row_policies array")?;
    let mut projections = 0;
    for policy in policies {
        let shape = policy["shape"].as_str().ok_or("dense_trellis_k6 row policy without a shape")?;
        let Some(rest) = shape.strip_prefix(architecture).and_then(|rest| rest.strip_prefix('_')) else { continue };
        if ["lm_head", "draft_", "kv_b_"].iter().any(|skip| rest.starts_with(skip)) {
            continue;
        }
        // Families share geometries under the first one's name: another family's wide input rotation, exact-row
        // only, can be listed under this architecture.
        let rotation = policy.get("rotation").map_or(Ok(128), |rotation| rotation.as_u64()
            .ok_or_else(|| format!("row policy {shape} has rotation {rotation}, not a width")))?;
        if rotation != 128 { continue; }
        for key in ["native_input", "output_program"] {
            let program = policy[key].as_str().ok_or_else(|| format!("row policy {shape} has no {key}"))?;
            let exact_name = format!("dense_trellis_k6_{program}");
            twins.spec(&exact_name)?;
            twins.check(&exact_name)?;
        }
        projections += 1;
    }
    if projections == 0 {
        return Err(format!("dense_trellis_k6 row_policies list no {architecture} target projection"));
    }
    Ok(())
}

/// Zero-waste bucketed decode graphs (#648): whether a Hy4 / Hy4-flash launch charges the
/// bucketed graph census, from the same inputs the engine resolves `--decode-graph-buckets`
/// with, before any native library loads. Buckets need decode graphs, `1..=64` decode rows,
/// a non-BMS MLA record and installed live twins ([`live_twins_proof`]); `on` asks for
/// them on any family, `auto` only on a qualified one. Admission, provenance and the
/// engine's reserve all charge through this one predicate, and an engine charged for
/// buckets refuses to start on exact rows.
pub fn buckets_charged(
    mode: cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode,
    qualified: bool,
    decode_graphs: bool,
    decode_rows: u32,
    bms: bool,
    twins_installed: bool,
) -> bool {
    use cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode;
    decode_graphs
        && (1..=64).contains(&decode_rows)
        && !bms
        && twins_installed
        && match mode {
            BucketsMode::Off => false,
            BucketsMode::Auto => qualified,
            BucketsMode::On => true,
        }
}

#[cfg(test)]
mod bucket_census_tests {
    use super::buckets_charged;
    use cuteafd_loader_placement::{serving_capacity::decode_graph_buckets::BucketsMode::Auto, serving_capacity::decode_graph_buckets::BucketsMode::Off, serving_capacity::decode_graph_buckets::BucketsMode::On};

    #[test]
    fn buckets_charge_only_where_the_engine_resolves_them() {
        for (mode, qualified, graphs, rows, bms, twins, charged) in [
            (On, false, true, 64, false, true, true),
            (Auto, true, true, 16, false, true, true),
            (Auto, false, true, 16, false, true, false),
            (Off, true, true, 16, false, true, false),
            (On, true, false, 16, false, true, false),
            (On, true, true, 128, false, true, false),
            (On, true, true, 0, false, true, false),
            (Auto, true, true, 64, true, true, false),
            // A build without the twins charges exact rows (`on` then refuses in the engine).
            (Auto, true, true, 16, false, false, false),
            (On, true, true, 16, false, false, false),
        ] {
            assert_eq!(buckets_charged(mode, qualified, graphs, rows, bms, twins), charged,
                "{mode:?} qualified={qualified} graphs={graphs} rows={rows} bms={bms} twins={twins}");
        }
    }

    fn program(family: &str, name: &str, live: bool) -> serde_json::Value {
        let mut pointers = vec![serde_json::json!({"name": "x", "dtype": "bfloat16", "shape": "[rows, 4096]", "role": "in"})];
        if live {
            pointers.push(serde_json::json!({"name": "live_rows_ptr", "dtype": "int32", "shape": "[1]", "role": "in"}));
        }
        let mut params = serde_json::json!({"max_rows": 64});
        let mut geometry = serde_json::json!({"rows": "rows"});
        if live {
            params["live_rows"] = true.into();
            geometry["live_rows"] = true.into();
        }
        serde_json::json!({"name": name, "family": family, "op": "router", "entry": format!("{name}_entry"),
            "object_sha256": "0".repeat(64), "capacity_rows": 64, "scalars": [{"name": "rows", "type": "int32"}],
            "pointers": pointers, "params": params, "geometry": geometry, "scratch_bytes_at_capacity": {}})
    }

    fn pair(family: &str, name: &str) -> [serde_json::Value; 2] {
        [program(family, name, false), program(family, &format!("{name}_live"), true)]
    }

    /// A full TP1 set: router, one op, one record program, plus programs that take no twin.
    fn full_set() -> Vec<serde_json::Value> {
        let mut programs: Vec<_> = ["hy4_router", "hy4_ihc_pre", "hy4_mla_dsa_decode_fp8"].iter()
            .flat_map(|name| pair("hy4", name)).collect();
        let mut bms = program("hy4", "hy4_mla_dsa_decode_i4m", false);
        bms["params"]["kv_cache"] = "i4m:bf16".into();
        programs.extend([bms, program("hy4", "hy4_router_m128", false), program("hy4", "hy4_hc_head", false)]);
        for name in ["dense_trellis_k6_trellis_input_k6144_bf16", "dense_trellis_k6_trellis_output_n2048_bf16"] {
            programs.extend(pair("dense_trellis_k6", name));
        }
        programs
    }

    #[test]
    fn live_twins_are_proven_only_by_the_complete_marked_valid_set() {
        use super::live_twins_proof;
        let dir = tempfile::tempdir().unwrap();
        let mut n = 0;
        let mut write = |programs: Vec<serde_json::Value>, trellis: serde_json::Value| {
            n += 1;
            let path = dir.path().join(format!("PROGRAMS-{n}.json"));
            std::fs::write(&path, serde_json::json!({"programs": programs,
                "families": {"dense_trellis_k6": trellis}}).to_string()).unwrap();
            path
        };
        // One target projection whose trellis input/output twins `full_set` ships.
        let none = serde_json::json!({"row_policies": [
            {"shape": "hy4_q_a", "native_input": "trellis_input_k6144_bf16", "output_program": "trellis_output_n2048_bf16"}]});
        assert!(live_twins_proof(None, "hy4").is_err());
        let full = write(full_set(), none.clone());
        assert_eq!(live_twins_proof(Some(&full), "hy4"), Ok(()));
        // Another geometry's twins prove nothing for this one.
        assert!(live_twins_proof(Some(&full), "hy42").is_err());
        // Exact programs only (a build without the namespace).
        let exact_only = write(full_set().into_iter().filter(|p| p["params"]["live_rows"] != true).collect(), none.clone());
        assert!(live_twins_proof(Some(&exact_only), "hy4").unwrap_err().contains("hy4_router_live missing"));
        // The router twin present by name but not marked live.
        let mut unmarked = full_set();
        for p in unmarked.iter_mut().filter(|p| p["name"] == "hy4_router_live") {
            p["params"].as_object_mut().unwrap().remove("live_rows");
        }
        let unmarked = write(unmarked, none.clone());
        assert!(live_twins_proof(Some(&unmarked), "hy4").unwrap_err().contains("not marked"));
        // A partial set: the router twin is there, another required twin is not.
        let partial = write(full_set().into_iter().filter(|p| p["name"] != "hy4_mla_dsa_decode_fp8_live").collect(), none.clone());
        assert!(live_twins_proof(Some(&partial), "hy4").unwrap_err().contains("hy4_mla_dsa_decode_fp8_live missing"));
        // A twin whose ABI is not its exact program's plus the live-rows pointer.
        let mut broken = full_set();
        for p in broken.iter_mut().filter(|p| p["name"] == "hy4_ihc_pre_live") {
            p["pointers"].as_array_mut().unwrap().pop();
        }
        let broken = write(broken, none.clone());
        assert!(live_twins_proof(Some(&broken), "hy4").unwrap_err().contains("hy4_ihc_pre_live"));
        // Target projections need their generic trellis input/output twins; the head does not.
        let trellis = serde_json::json!({"row_policies": [
            {"shape": "hy4_q_a", "native_input": "trellis_input_k6144_bf16", "output_program": "trellis_output_n2048_bf16"},
            {"shape": "hy4_lm_head", "native_input": "trellis_input_k6144_head", "output_program": "trellis_output_n120832_bf16"}]});
        let headless = write(full_set(), trellis.clone());
        assert_eq!(live_twins_proof(Some(&headless), "hy4"), Ok(()));
        let missing_output = write(full_set().into_iter()
            .filter(|p| p["name"] != "dense_trellis_k6_trellis_output_n2048_bf16_live").collect(), trellis.clone());
        assert!(live_twins_proof(Some(&missing_output), "hy4").unwrap_err().contains("trellis_output_n2048_bf16_live missing"));
        // Another family's wide rotation of a shared geometry is exact-row only: it needs no twins and proves none.
        let wide = serde_json::json!({"shape": "hy4_q_a_r2048", "rotation": 2048, "native_input": "trellis_input_k2048_r2048_bf16",
            "output_program": "trellis_output_n2048_bf16"});
        let union = write(full_set(), serde_json::json!({"row_policies": [none["row_policies"][0].clone(), wide.clone()]}));
        assert_eq!(live_twins_proof(Some(&union), "hy4"), Ok(()));
        for (rotation, proof) in [(serde_json::json!(128), None), (serde_json::json!("2048"), Some("hy4_q_a has rotation")),
            (serde_json::Value::Null, Some("hy4_q_a has rotation"))] {
            let mut policy = none["row_policies"][0].clone();
            policy["rotation"] = rotation.clone();
            let error = live_twins_proof(Some(&write(full_set(), serde_json::json!({"row_policies": [policy]}))), "hy4").err();
            assert_eq!(error.as_ref().map(|error| proof.is_some_and(|needle| error.contains(needle))), proof.map(|_| true),
                "{rotation}: {error:?}");
        }
        let only_wide = write(full_set(), serde_json::json!({"row_policies": [wide]}));
        assert!(live_twins_proof(Some(&only_wide), "hy4").unwrap_err().contains("no hy4 target projection"));
        // The row-policy table is required, must be an array and must list a target projection
        // of the launch architecture; a policy missing a field it is read for is not proven.
        for (trellis, needle) in [
            (serde_json::json!({}), "row_policies array"),
            (serde_json::json!({"row_policies": {"shape": "hy4_q_a"}}), "row_policies array"),
            (serde_json::json!({"row_policies": []}), "no hy4 target projection"),
            (serde_json::json!({"row_policies": [{"shape": "hy4f_q_a", "native_input": "trellis_input_k6144_bf16",
                "output_program": "trellis_output_n2048_bf16"}, {"shape": "hy4_lm_head", "native_input": "x",
                "output_program": "y"}]}), "no hy4 target projection"),
            (serde_json::json!({"row_policies": [{"native_input": "trellis_input_k6144_bf16"}]}), "without a shape"),
            (serde_json::json!({"row_policies": [{"shape": "hy4_q_a", "native_input": "trellis_input_k6144_bf16"}]}),
                "has no output_program"),
        ] {
            let path = write(full_set(), trellis);
            let error = live_twins_proof(Some(&path), "hy4").unwrap_err();
            assert!(error.contains(needle), "{needle}: {error}");
        }
        // Duplicate, unnamed or misnamed entries are not proven either.
        let mut duplicate = full_set();
        duplicate.push(program("hy4", "hy4_ihc_pre_live", true));
        let mut unnamed = full_set();
        unnamed.push(serde_json::json!({"family": "hy4"}));
        let mut misnamed = full_set();
        misnamed.push(program("hy4", "router_extra", false));
        for (programs, needle) in [(duplicate, "twice"), (unnamed, "without a name"), (misnamed, "prefix")] {
            let path = write(programs, none.clone());
            let error = live_twins_proof(Some(&path), "hy4").unwrap_err();
            assert!(error.contains(needle), "{needle}: {error}");
        }
        let no_families = dir.path().join("PROGRAMS-bare.json");
        std::fs::write(&no_families, serde_json::json!({"programs": full_set()}).to_string()).unwrap();
        assert!(live_twins_proof(Some(&no_families), "hy4").unwrap_err().contains("row_policies array"));
    }

    /// The published placement inputs: a geometry that ships its router twin proves its
    /// complete set (a namespace build never ships a partial one).
    #[test]
    fn published_twin_sets_are_complete() {
        let path = cuteafd_core::paths::placement_inputs_manifest().expect("CuteAFD builds root unavailable");
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
        for geometry in ["hy4", "hy42", "hy4f", "hy4f2"] {
            let shipped = manifest["programs"].as_array().unwrap().iter()
                .any(|p| p["name"].as_str() == Some(&format!("{geometry}_router_live")));
            if shipped {
                assert_eq!(super::live_twins_proof(Some(&path), geometry), Ok(()), "{geometry}");
            }
        }
    }

    #[test]
    fn manifest_supports_mul1_head_checks_sm120_abi_and_fails_closed_on_drift() -> anyhow::Result<()> {
        use super::*;
        use cuteafd_ffi::mul1_dense::{
            fused_decode_policy, mul1_decode_full_name, mul1_decode_stem, Mul1Output,
            FUSED_DECODE_ABI_VERSION, FUSED_DECODE_POINTERS, FUSED_DECODE_ROWS,
            FUSED_DECODE_SCALARS,
        };
        use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
        use serde_json::json;

        let dir = tempfile::tempdir()?;
        let head = |k: usize, n: usize, bits: usize, ranks: usize| -> Result<CoreWeightLayout> {
            CoreWeightLayout::new(
                &CoreProjection {
                    stem: HEAD_STEM.to_owned(),
                    bits,
                    codebook: Exl3Codebook::Mul1,
                    shape: [n, k],
                    stored_outputs: n,
                    split: CoreSplit::Output,
                    source_bytes: 0,
                    rotation: 128,
                },
                TrellisSide::Output,
                0,
                ranks,
            )
        };
        let h_tp1 = head(3072, 120_832, 6, 1)?;
        let h_tp2 = head(3072, 120_832, 6, 2)?;
        assert!(!manifest_supports_mul1_head(None, [&h_tp1])?);

        let legacy_path = dir.path().join("legacy.json");
        std::fs::write(&legacy_path, serde_json::to_vec(&json!({"families": {"dense_trellis_k6": {}}, "programs": []}))?)?;
        assert!(!manifest_supports_mul1_head(Some(&legacy_path), [&h_tp1])?);

        let mut stems = Vec::new();
        let mut progs = Vec::new();
        for (k, n) in [(3072usize, 120_832usize), (3072, 60_416)] {
            let pol = fused_decode_policy(k, n, 6, 1, Mul1Output::F32).unwrap();
            stems.push(mul1_decode_stem(k, n, 6, 1, Mul1Output::F32));
            progs.push(json!({
                "name": mul1_decode_full_name(k, n, 6, 1, Mul1Output::F32),
                "capacity_rows": FUSED_DECODE_ROWS,
                "geometry": {
                    "abi_version": FUSED_DECODE_ABI_VERSION, "v41_mul1_fused": true,
                    "input_features": k, "output_features": n, "bits": 6, "codebook": "mul1",
                    "sharded_side": 1, "output_dtype": "f32", "max_rows": FUSED_DECODE_ROWS,
                    "exact_row_cap": FUSED_DECODE_ROWS, "splits": pol.splits,
                    "k_granularity": pol.k_granularity, "pre_rot_thresh": pol.pre_rot_thresh,
                    "par_red_thresh": pol.par_red_thresh, "mma_mode": pol.mma_mode,
                    "x_rot_dtype": pol.x_rot_dtype(), "counters_zero_on_create": true,
                },
                "pointers": FUSED_DECODE_POINTERS.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": FUSED_DECODE_SCALARS.iter().map(|s| json!({"name": s, "type": "int32"})).collect::<Vec<_>>(),
                "scratch_bytes_at_capacity": {
                    "x_rot": pol.x_rot_bytes(FUSED_DECODE_ROWS, k).unwrap(),
                    "partial": pol.partial_bytes(FUSED_DECODE_ROWS, n).unwrap(),
                    "counters": pol.counter_bytes(FUSED_DECODE_ROWS, n).unwrap(),
                },
            }));
        }
        let ok_manifest = json!({"families": {"dense_trellis_k6": {"mul1_programs": stems}}, "programs": progs});
        let ok_path = dir.path().join("sm120.json");
        std::fs::write(&ok_path, serde_json::to_vec(&ok_manifest)?)?;
        assert!(manifest_supports_mul1_head(Some(&ok_path), [&h_tp1])?);
        assert!(manifest_supports_mul1_head(Some(&ok_path), [&h_tp2, &h_tp2])?);

        let mut bad = ok_manifest.clone();
        bad["programs"][0]["geometry"]["abi_version"] = json!(15);
        let bad_path = dir.path().join("bad.json");
        std::fs::write(&bad_path, serde_json::to_vec(&bad)?)?;
        assert!(manifest_supports_mul1_head(Some(&bad_path), [&h_tp1]).is_err());
        Ok(())
    }
}
