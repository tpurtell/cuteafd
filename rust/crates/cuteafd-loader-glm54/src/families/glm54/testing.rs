//! A GLM-5.4 FITQ 2.0 package in full size: real names, shapes and headers, no data.
use super::{catalog::{self, Forms, Operand, Role}, live, routed, GlmLoopConfig};
use anyhow::{ensure, Context, Result};
use cuteafd_core::Exl3RowPolicy;
use cuteafd_loader_io::formats::fitq2::{fixture::{linear_extents, linear_matrix, linear_record, signs_record, write_package, PartSpec}, MANIFEST};
use cuteafd_loader_placement::formats::fitq2::SlotPrograms;
use cuteafd_loader_placement::plan::checkpoint::{read_json, CheckpointView};
use cuteafd_loader_plan::plan::fitq_bank::offline_capacity_manifest;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

/// `config.json` of zai-org/GLM-5.4-BF16.
pub fn official_config() -> Value {
    serde_json::from_slice(super::config::BF16_CONFIG).unwrap()
}

pub fn config() -> Value {
    let mut config = official_config();
    config["quantization_config"] = json!({"quant_method": "fitq", "version": "2.0", "tile_order": "input_major",
        "manifest": MANIFEST});
    config
}

/// `config.json` of Inferact/GLM-5.4-DFlash2.
pub fn drafter_config() -> Value {
    serde_json::from_str(include_str!("../../../tests/428b7939-dflash2-config.json")).unwrap()
}

/// A model of 9 layers, 13 logical ones, at the official widths: a dense layer, a selection from before the loop that
/// its first layer takes, and one from inside the loop that the first layer after it takes.
pub fn small() -> GlmLoopConfig {
    let full = GlmLoopConfig::from_hf(&config()).unwrap();
    GlmLoopConfig {
        vocab_size: 4096,
        layers: 9,
        indexer: [0, 1, 3, 5, 7].iter().fold(vec![false; 9], |mut list, &layer| { list[layer] = true; list }),
        first_moe_layer: 1,
        loops: super::LoopConfig { prelude: 2, layers: 4, cycles: 2, coda: 3, ..full.loops },
        mtp_layers: 0,
        eos_tokens: vec![2],
        pad_token: 0,
        media: super::MediaTokens { image: 7, image_start: 5, image_end: 6, video: 8, video_start: 3, video_end: 4 },
        ..full
    }
}

/// The catalog of a package that [`write_as`] wrote for `cfg`.
pub fn open(cfg: GlmLoopConfig, view: &CheckpointView) -> Result<catalog::Catalog> {
    catalog::Catalog::from_manifest(cfg, view.fitq2().context("no FITQ 2.0 manifest")?)
}

/// Header of a safetensors file, and where its data starts.
pub fn header(file: &File) -> Result<(Value, u64)> {
    let mut length = [0; 8];
    file.read_exact_at(&mut length, 0)?;
    let mut text = vec![0; u64::from_le_bytes(length) as usize];
    file.read_exact_at(&mut text, 8)?;
    Ok((serde_json::from_slice(&text)?, 8 + text.len() as u64))
}

/// Copies the tensors of the BF16 checkpoint `source` into a package that [`write_as`] or [`write_core`] wrote. Encoded
/// matrices keep the values they have, and the experts and the tower stay empty.
pub fn fill(cfg: &GlmLoopConfig, dir: &Path, source: &Path) -> Result<()> {
    let target = File::options().read(true).write(true).open(dir.join("model.safetensors"))?;
    let (places, base) = header(&target)?;
    let (encoded, missing) = catalog::expected(cfg).into_iter().filter(|(_, tensor)| !matches!(tensor.role, Role::Expert { .. } | Role::Vision))
        .partition::<Vec<_>, _>(|(name, tensor)| matches!(tensor.forms, Forms::Core | Forms::Head) && places.get(name).is_none());
    let encoded = encoded.into_iter().map(|(name, _)| name).collect::<BTreeSet<_>>();
    let mut missing = missing.into_iter().map(|(name, _)| name).collect::<BTreeSet<_>>();
    let index = read_json(&source.join("model.safetensors.index.json"))?;
    let shards = index["weight_map"].as_object().context("no weight_map")?.values().filter_map(Value::as_str).collect::<BTreeSet<_>>();
    let mut window = vec![0; 16 << 20];
    for shard in shards {
        let from = File::open(source.join(shard))?;
        let (tensors, start) = header(&from)?;
        for (name, tensor) in tensors.as_object().context("no tensors")?.iter().filter(|(name, _)| *name != "__metadata__" && !encoded.contains(*name)) {
            ensure!(missing.remove(name), "{name} is not wanted, or there twice");
            let place = &places[name];
            ensure!(tensor["dtype"] == place["dtype"] && tensor["shape"] == place["shape"], "{name}: {tensor} for {place}");
            let at = |entry: &Value, n: usize| entry["data_offsets"][n].as_u64().context("offset");
            let (mut read, end, mut write) = (at(tensor, 0)?, at(tensor, 1)?, at(place, 0)?);
            while read < end {
                let part = window.len().min((end - read) as usize);
                from.read_exact_at(&mut window[..part], start + read)?;
                target.write_all_at(&window[..part], base + write)?;
                (read, write) = (read + part as u64, write + part as u64);
            }
        }
    }
    ensure!(missing.is_empty(), "{} tensors have no values: {:?}", missing.len(), missing.iter().take(5).collect::<Vec<_>>());
    Ok(())
}

/// Shape of every tensor of the checkpoint.
pub fn shapes(cfg: &GlmLoopConfig) -> BTreeMap<String, Vec<usize>> {
    catalog::expected(cfg).into_iter().map(|(name, tensor)| (name, tensor.shape)).collect()
}

/// The code of a routed expert's matrices: about 4 bits, in two codes per layer.
pub fn expert_code(expert: usize) -> &'static str {
    if expert % 2 == 0 { "fq4" } else { "fq3p5" }
}

/// Write the package as the encoder does: a 6-bit core, [`expert_code`] experts, the embedding as `int8row`, and
/// one set of input signs per layer and width. `edit` changes the manifest before it is written.
pub fn write(dir: &Path, edit: impl Fn(&mut Value)) {
    write_with(dir, |_| false, edit);
}

/// [`write`], with the tensors that `keep` names left in BF16.
pub fn write_with(dir: &Path, keep: impl Fn(&str) -> bool, edit: impl Fn(&mut Value)) {
    write_as(&GlmLoopConfig::from_hf(&config()).unwrap(), dir, keep, edit);
}

/// [`write_with`], with each encoded core matrix assigned the code returned by `core_code` (sparse extents, no bytes).
pub fn write_coded(dir: &Path, keep: impl Fn(&str) -> bool, core_code: impl Fn(&str) -> &'static str) {
    write_package_inner(&GlmLoopConfig::from_hf(&config()).unwrap(), dir, keep, expert_code, &[], false, core_code, |_| {});
}

/// Stock `fitq v2.0.1` GLM-5.4 package (`--protect auto --head fq6 --vision fq6 --mtp fq6 --allow-lowbit`):
/// - `lm_head.weight`: `Kind::InputRotated` (`fq6`, `rot_in=128, rot_out=1`, `HEAD.in.lm_head`)
/// - All 124 2D `model.visual.*` matrices: `Kind::Decoded` (`fq6`, `rot_in=128, rot_out=1`, `VISION.in.*`),
///   or `Kind::Exact(BF16)` if `keep(name)` simulates a `recon_guard` fallback
/// - Layer 78 (`--mtp fq6`): all linear matrices encoded in `fq6`, including `eh_proj`, `kv_b`,
///   `indexer.{wq_b, wk}` (`rot_out=128`) and `kv_a_proj_with_mqa` (`rot_in=128, rot_out=64`)
/// - Trunk layers `0..77`: `keep(name)` keeps protected/guarded matrices exact BF16 (e.g., `--protect auto`
///   keeps `q_a_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `indexer.*`, and all 75 `shared_experts.{gate,up,down}_proj`
///   exact BF16), while remaining core matrices use `core_code(name)` and experts use `expert_code(expert)`.
pub fn write_stock_fitq2(
    cfg: &GlmLoopConfig,
    dir: &Path,
    keep: impl Fn(&str) -> bool,
    core_code: impl Fn(&str) -> &'static str,
    expert_code_fn: fn(usize) -> &'static str,
    fill_decoded: bool,
    edit: impl Fn(&mut Value),
) {
    write_stock_fitq2_with(cfg, dir, keep, core_code, expert_code_fn, fill_decoded, false, edit);
}

/// Like [`write_stock_fitq2`], with selectable fused (`gate_up`/`down`) routed experts.
#[allow(clippy::too_many_arguments)]
pub fn write_stock_fitq2_with(
    cfg: &GlmLoopConfig,
    dir: &Path,
    keep: impl Fn(&str) -> bool,
    core_code: impl Fn(&str) -> &'static str,
    expert_code_fn: fn(usize) -> &'static str,
    fill_decoded: bool,
    fused_experts: bool,
    edit: impl Fn(&mut Value),
) {
    let config = config();
    let mut records = Vec::<(String, i64, (Value, Vec<PartSpec>))>::new();
    let mut signs = BTreeSet::new();
    for (name, tensor) in catalog::expected_with(cfg, fused_experts) {
        let shape = tensor.shape;
        let exact = |dtype| (json!({"kind":"exact","dtype":dtype,"role":"exact","shape":shape}),
            vec![PartSpec("data", dtype, shape.clone(), Vec::new())]);
        let (layer, group) = match tensor.role {
            Role::Layer { layer, .. } => (layer as i64, "core"),
            Role::Expert { layer, .. } => (layer as i64, "experts"),
            _ => (-1, "core"),
        };
        let draft = matches!(tensor.role, Role::Layer { layer, .. } | Role::Expert { layer, .. } if layer >= cfg.layers);
        let mut add_signs = |sign: &str, k: usize, block: usize, sign_layer: i64, fill: bool| {
            if signs.insert(sign.to_owned()) {
                let (record, mut parts) = signs_record(k, block, live::sign_seed(sign_layer.max(0) as usize, k) ^ core_seed(sign));
                if !fill { parts[0].3.clear(); }
                records.push((sign.to_owned(), sign_layer, (record, parts)));
            }
        };
        let linear_sparse_unit_scales = |code: &str, [n, k]: [usize; 2], rot: [usize; 2], sign: &str| {
            let (rec, mut parts) = linear_extents(code, [n, k], rot, sign);
            if let Some(s_row) = parts.iter_mut().find(|p| p.0 == "s_row") {
                s_row.3 = 1.0f32.to_le_bytes().repeat(n);
            }
            (rec, parts)
        };
        let record = match (tensor.forms, tensor.role) {
            (Forms::F32, _) => exact("F32"),
            (Forms::Bf16 | Forms::Bf16OrFp8, _) => exact("BF16"),
            (Forms::Embedding, _) => (json!({"kind":"int8row","role":"embedding","shape":shape}),
                vec![PartSpec("scale", "F16", vec![shape[0]], 0x3c00u16.to_le_bytes().repeat(shape[0])), PartSpec("u8", "U8", shape.clone(), Vec::new())]),
            (Forms::Head, _) if keep(&name) => exact("BF16"),
            (Forms::Head, _) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let sign = "HEAD.in.lm_head";
                add_signs(sign, k, 128, -1, fill_decoded);
                if fill_decoded {
                    linear_record("fq6", [n, k], [128, 1], sign, core_seed(&name))
                } else {
                    linear_sparse_unit_scales("fq6", [n, k], [128, 1], sign)
                }
            }
            (Forms::VisionFq6 | Forms::DecodedBf16, Role::Vision) if keep(&name) => exact("BF16"),
            (Forms::VisionFq6 | Forms::DecodedBf16, Role::Vision) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let sign = format!("VISION.in.{}", name.strip_suffix(".weight").unwrap_or(&name));
                add_signs(&sign, k, 128, -1, fill_decoded);
                let (mut rec, parts) = if fill_decoded {
                    linear_record("fq6", [n, k], [128, 1], &sign, core_seed(&name))
                } else {
                    linear_sparse_unit_scales("fq6", [n, k], [128, 1], &sign)
                };
                rec["role"] = json!("vision");
                (rec, parts)
            }
            (Forms::KvA | Forms::DecodedBf16, Role::Layer { layer: l, operand: Operand::KvA }) => {
                if !draft && keep(&name) {
                    exact("BF16")
                } else {
                    let [n, k] = shape[..] else { unreachable!("{name}") };
                    let sign = format!("L{l}.in.core.k{k}");
                    add_signs(&sign, k, 128, l as i64, fill_decoded && !draft);
    let kva_code = if core_code(&name) == "plain8" { "plain8" } else { "fq6" };
                    if fill_decoded && !draft {
                        linear_record(kva_code, [n, k], [128, 64], &sign, core_seed(&name))
                    } else {
                        linear_sparse_unit_scales(kva_code, [n, k], [128, 64], &sign)
                    }
                }
            }
            (Forms::DecodedBf16 | Forms::KvA | Forms::VisionFq6, _) => exact("BF16"),
            (Forms::Expert, Role::Expert { expert, .. }) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let sign = format!("L{layer}.in.{group}.k{k}");
                add_signs(&sign, k, 128, layer, false);
                linear_extents(if draft { "fq6" } else { expert_code_fn(expert) }, [n, k], [128, 128], &sign)
            }
            (Forms::Core, _) if !draft && keep(&name) => exact("BF16"),
            (Forms::Core, _) => {
                let [n, k] = shape[..] else { unreachable!("{name}") };
                let sign = format!("L{layer}.in.{group}.k{k}");
                add_signs(&sign, k, 128, layer, false);
                linear_extents(if draft { "fq6" } else { core_code(&name) }, [n, k], [128, 128], &sign)
            }
            (Forms::Expert | Forms::Fp8, _) => unreachable!("{name}"),
        };
        records.push((name, layer, record));
    }
    write_package(dir, config, records, |manifest| {
        manifest["meta"]["names"] = json!({"embedding": catalog::EMBEDDING, "head": catalog::HEAD, "layers": catalog::LAYERS,
            "experts": "mlp.experts"});
        edit(manifest);
    });
}

/// [`write_with`], with the tensors of another configuration. `config.json` stays the official one, and only [`open`]
/// accepts such a package.
pub fn write_as(cfg: &GlmLoopConfig, dir: &Path, keep: impl Fn(&str) -> bool, edit: impl Fn(&mut Value)) {
    write_package_with(cfg, dir, keep, expert_code, &[], None, edit);
}

/// [`write`], with `code` for each expert's matrices.
pub fn write_experts(dir: &Path, code: fn(usize) -> &'static str) {
    write_package_with(&GlmLoopConfig::from_hf(&config()).unwrap(), dir, |_| false, code, &[], None, |_| {});
}

/// [`write_experts`] with real codes in [`live::EXPERTS`] of `layers`. Everything else is a hole in the file and reads
/// as zeros. [`live::reference`] belongs to [`live::code`].
pub fn write_live(dir: &Path, layers: &[usize], code: fn(usize) -> &'static str) {
    write_package_with(&GlmLoopConfig::from_hf(&config()).unwrap(), dir, |_| false, code, layers, None, |_| {});
}

/// [`write_as`] with real codes in the encoded matrices of the core. The experts stay holes.
pub fn write_core(cfg: &GlmLoopConfig, dir: &Path, keep: impl Fn(&str) -> bool) {
    write_package_with(cfg, dir, keep, expert_code, &[], Some(|_| "fq6"), |_| {});
}

/// A mixed core with a plain8 output projection, plus all routed experts in one layer.
pub fn write_group(cfg: &GlmLoopConfig, dir: &Path, layer: usize) {
    write_package_with(cfg, dir, |_| false, expert_code, &[layer],
        Some(|name| if name.ends_with(".0.self_attn.o_proj.weight") { "plain8" } else { "fq6" }), |_| {});
}

/// The seed of a core matrix of [`write_core`], another one for every name (FNV-1a).
fn core_seed(name: &str) -> u32 { name.bytes().fold(0x811c_9dc5, |hash: u32, byte| (hash ^ u32::from(byte)).wrapping_mul(0x0100_0193)) >> 4 }

/// What the row scales of a core matrix with `k` inputs are multiplied by, so that its values are about as large as those of
/// the small checkpoint: 1.5 / sqrt(k).
fn core_scale(k: usize) -> f32 { 1.5 / (k as f32).sqrt() / CORE_RMS }

/// About how large the values of a matrix of random codes are.
const CORE_RMS: f32 = 0.8;

/// Puts the values of the core matrices that [`write_core`] encodes with the same `keep` into `dir`, a package with all of
/// them in BF16. Returns the smallest and largest root mean square of a matrix, each times the root of its inputs.
pub fn decode_core(cfg: &GlmLoopConfig, dir: &Path, keep: impl Fn(&str) -> bool) -> Result<[f32; 2]> {
    let target = File::options().read(true).write(true).open(dir.join("model.safetensors"))?;
    let (places, base) = header(&target)?;
    let mut sizes = [f32::INFINITY, 0.0];
    for (name, tensor) in catalog::expected(cfg).into_iter().filter(|(name, tensor)| tensor.forms == Forms::Core && !keep(name)) {
        let Role::Layer { layer, .. } = tensor.role else { anyhow::bail!("{name} is in no layer") };
        let [n, k] = tensor.shape[..] else { anyhow::bail!("{name} is no matrix") };
        let folder = dir.join("one-matrix");
        std::fs::create_dir(&folder)?;
        let matrix = linear_matrix(&folder, "fq6", [n, k], [live::sign_seed(layer, k), core_seed(&name)])?;
        std::fs::remove_dir_all(&folder)?;
        let size = core_scale(k) * (matrix.iter().map(|&value| f64::from(value).powi(2)).sum::<f64>() / n as f64).sqrt() as f32;
        sizes = [sizes[0].min(size), sizes[1].max(size)];
        let place = &places[&name];
        ensure!(place["dtype"] == "BF16" && place["shape"] == json!([n, k]), "{name}: {place}");
        // Nearest, ties to even.
        let mut bytes = vec![0; matrix.len() * 2];
        for (out, value) in bytes.chunks_exact_mut(2).zip(&matrix) {
            let bits = (value * core_scale(k)).to_bits();
            out.copy_from_slice(&((bits + 0x7fff + (bits >> 16 & 1)) >> 16).to_le_bytes()[..2]);
        }
        target.write_all_at(&bytes, base + place["data_offsets"][0].as_u64().context("offset")?)?;
    }
    Ok(sizes)
}

fn write_package_with(cfg: &GlmLoopConfig, dir: &Path, keep: impl Fn(&str) -> bool, code: fn(usize) -> &'static str,
    live: &[usize], core: Option<fn(&str) -> &'static str>, edit: impl Fn(&mut Value)) {
    write_package_inner(cfg, dir, keep, code, live, core.is_some(), |name| core.map_or("fq6", |select| select(name)), edit);
}

fn write_package_inner(cfg: &GlmLoopConfig, dir: &Path, keep: impl Fn(&str) -> bool, code: fn(usize) -> &'static str,
    live: &[usize], fill_core: bool, core_code: impl Fn(&str) -> &'static str, edit: impl Fn(&mut Value)) {
    let config = config();
    let mut records = Vec::<(String, i64, (Value, Vec<PartSpec>))>::new();
    let mut signs = BTreeSet::new();
    for (name, tensor) in catalog::expected(cfg) {
        let shape = tensor.shape;
        let exact = |dtype| (json!({"kind":"exact","dtype":dtype,"role":"exact","shape":shape}),
            vec![PartSpec("data", dtype, shape.clone(), Vec::new())]);
        let (layer, group) = match tensor.role {
            Role::Layer { layer, .. } => (layer as i64, "core"),
            Role::Expert { layer, .. } => (layer as i64, "experts"),
            _ => (-1, "core"),
        };
        let filled = |expert: Option<usize>| layer >= 0 && live.contains(&(layer as usize)) && group == "experts"
            && (fill_core || expert.is_none_or(|expert| live::EXPERTS.contains(&expert)));
        let mut linear = |code| {
            let [n, k] = shape[..] else { unreachable!("{name}") };
            let sign = if layer < 0 { format!("head.in.{group}.k{k}") } else { format!("L{layer}.in.{group}.k{k}") };
            if signs.insert(sign.clone()) {
                let (record, mut parts) = signs_record(k, 128, live::sign_seed(layer.max(0) as usize, k));
                if !(filled(None) || fill_core && group == "core") { parts[0].3.clear(); }
                records.push((sign.clone(), layer, (record, parts)));
            }
            match tensor.role {
                Role::Expert { layer, expert, operand } if filled(Some(expert)) =>
                    linear_record(code, [n, k], [128, 128], &sign, live::seed(layer, expert, operand)),
                Role::Layer { .. } if fill_core => {
                    let (record, mut parts) = linear_record(code, [n, k], [128, 128], &sign, core_seed(&name));
                    let scales = parts.iter_mut().find(|part| part.0 == "s_row").unwrap();
                    scales.3 = scales.3.chunks_exact(4).flat_map(|b| (f32::from_le_bytes(b.try_into().unwrap()) * core_scale(k)).to_le_bytes()).collect();
                    (record, parts)
                }
                _ => linear_extents(code, [n, k], [128, 128], &sign),
            }
        };
        let record = match (tensor.forms, tensor.role) {
            _ if keep(&name) => exact("BF16"),
            (Forms::Bf16 | Forms::Bf16OrFp8 | Forms::DecodedBf16 | Forms::KvA | Forms::VisionFq6, _) => exact("BF16"),
            (Forms::F32, _) => exact("F32"),
            (Forms::Embedding, _) => (json!({"kind":"int8row","role":"embedding","shape":shape}),
                vec![// A scale of 0 is refused.
                    PartSpec("scale", "F16", vec![shape[0]], 0x3c00u16.to_le_bytes().repeat(shape[0])), PartSpec("u8", "U8", shape.clone(), Vec::new())]),
            (Forms::Expert, Role::Expert { expert, .. }) => linear(code(expert)),
            (Forms::Core, Role::Layer { operand: Operand::IndexQ | Operand::IndexK, .. }) => exact("BF16"),
            (Forms::Core, Role::Layer { layer, operand }) if layer >= cfg.layers && matches!(operand, Operand::KvB | Operand::DraftInput) => exact("BF16"),
            (Forms::Expert | Forms::Core | Forms::Head, _) => linear(core_code(&name)),
            (Forms::Fp8, _) => unreachable!("{name}"),
        };
        records.push((name, layer, record));
    }
    write_package(dir, config, records, |manifest| {
        manifest["meta"]["names"] = json!({"embedding": catalog::EMBEDDING, "head": catalog::HEAD, "layers": catalog::LAYERS,
            "experts": "mlp.experts"});
        edit(manifest);
    });
}

/// `PROGRAMS.json` with every dense program of GLM-5.4 on one and two cards, as the exporter writes them: FITQ `fq6` and
/// `plain8`, each in 16 bits, as INT8 prefill and as INT8 decode, `gate` and `up` also stacked, and the BF16 programs.
pub fn dense_programs() -> Value { dense_programs_of(&GlmLoopConfig::from_hf(&config()).unwrap()) }

/// [`dense_programs`] with extra opt-in FITQ dense codes (`fq0p5`..`fq5p5`) added alongside `fq6` and `plain8`.
pub fn dense_programs_with(extra: &[&str]) -> Value {
    dense_programs_of_with(&GlmLoopConfig::from_hf(&config()).unwrap(), extra)
}

/// [`dense_programs`] for the matrices of another configuration.
pub fn dense_programs_of(cfg: &GlmLoopConfig) -> Value { dense_programs_of_with(cfg, &[]) }

pub fn dense_programs_of_with(cfg: &GlmLoopConfig, extra: &[&str]) -> Value {
    use cuteafd_ffi::dense_trellis::{fitq_a8_decode_core_scratch_bytes, fitq_a8_decode_scratch_bytes, fitq_a8_scratch_bytes,
        FITQ_A8_DECODE_MAX_ROWS};
    use cuteafd_loader_placement::{formats::trellis_core::CoreSplit, placement::AttentionPlacement};
    const DECODE: usize = FITQ_A8_DECODE_MAX_ROWS;
    // Inputs, outputs, 2 if the inputs are split, and whether this is the vocabulary head (F32 output).
    let (mut encoded, mut exact, mut stacks) = (BTreeSet::new(), BTreeSet::new(), BTreeSet::new());
    for (name, tensor) in catalog::expected(cfg) {
        let [n, k] = tensor.shape[..] else { continue };
        if name == catalog::HEAD { encoded.insert((k, n, 1, true)); continue; }
        let Role::Layer { layer, operand } = tensor.role else { continue };
        if layer == cfg.layers { continue; }
        for gpus in [1, 2] {
            match (operand, catalog::core_split(name.strip_suffix(".weight").unwrap_or(&name), AttentionPlacement::Context)) {
                (Operand::IndexK, Some(CoreSplit::Whole)) => {
                    encoded.insert((k, n, 1, false));
                    exact.insert((k, n + cfg.index_heads));
                }
                (_, Some(CoreSplit::Whole)) => { encoded.insert((k, n, 1, false)); exact.insert((k, n)); }
                (_, Some(CoreSplit::Output)) => {
                    encoded.insert((k, n / gpus, 1, false));
                    exact.insert((k, n / gpus));
                    if operand == Operand::Gate { stacks.insert((k, n / gpus)); }
                }
                (_, Some(CoreSplit::Input)) => { encoded.insert((k / gpus, n, gpus, false)); exact.insert((k / gpus, n)); }
                (Operand::KvA | Operand::IndexWeights, None) => { exact.insert((k, n)); }
                _ => {}
            }
        }
    }
    let mut programs = std::collections::BTreeMap::<String, Value>::new();
    let mut add = |name: &str, rows: usize, pointers: &[String], scalars: usize, scratch: Value, geometry: Value| {
        programs.insert(name.to_owned(), json!({"name":name,"capacity_rows":rows,"geometry":geometry,
            "pointers":pointers.iter().map(|name| json!({"name":name})).collect::<Vec<_>>(),
            "scalars":vec![json!({"type":"int32"}); scalars],"scratch_bytes_at_capacity":scratch}));
        // The twins that count their rows on the card. The 16-bit core and prefill have none.
        if ["_a8_decode", "_stack"].iter().any(|end| name.ends_with(end)) || name.starts_with("draft_bf16") || name.contains("trellis_output") {
            let mut live = programs[name].clone();
            live["name"] = json!(format!("{name}{}", super::programs::LIVE));
            live["pointers"].as_array_mut().unwrap().push(json!({"name":"live_rows_ptr"}));
            live["geometry"]["live_rows"] = json!(true);
            programs.insert(live["name"].as_str().unwrap().to_owned(), live);
        }
    };
    let list = |names: &[&str]| names.iter().map(|name| name.to_string()).collect::<Vec<_>>();
    exact.insert((2 * cfg.hidden, cfg.hidden));
    for (k, n) in exact {
        add(&format!("draft_bf16_k{k}_n{n}"), 4096, &list(&["x", "w", "out"]), 1, json!({}),
            json!({"width":k,"outputs":n,"output_dtype":"torch.bfloat16","reduction":"ordered_k16","tiles_by_rows":[[16,1,4,16,64,6]]}));
    }
    let dense = |name: &str| format!("dense_trellis_k6_{name}");
    let (mut policies, mut records) = (Vec::new(), Vec::new());
    let extra_codes: Vec<_> = extra.iter().map(|code| {
        let marker = cuteafd_loader_io::formats::fitq2::slots::FITQ2_CODE_LADDER
            .iter().find(|(name, _)| name == code).unwrap().1;
        let bits = cuteafd_loader_io::formats::exl3_storage::core_width(marker);
        (cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::FitqF32.native_name(marker), bits, "")
    }).collect();
    for (book, bits, suffix) in [("fitq_q4k6", 6, ""), ("fitq_plain8", 8, "_k8")].into_iter().chain(extra_codes) {
        let int8 = |k: usize, n: usize, rows: usize| json!({"input_features":k,"output_features":n,"codebook":book,
            "max_rows":rows,"exact_row_cap":rows,"activation_precision":"int8_k128"});
        let with = |mut geometry: Value, more: Value| {
            geometry.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
            geometry
        };
        let core = |side: usize| json!({"abi_version":1,"fitq_abi":1,"bits":bits,"sharded_side":side,"rotation_count":1,"input_dtype":"bf16"});
        for &(k, n, side, head) in &encoded {
            let dtype = if head { "f32" } else { "bf16" };
            let native = format!("trellis_glm_k{k}_n{n}_s{side}_{book}{suffix}");
            let (input, output) = (format!("trellis_input_k{k}_bf16_fitq2"), format!("trellis_output_n{n}_{dtype}"));
            let splits = k.div_ceil(1024);
            let geometry = json!({"abi_version":1,"input_features":k,"output_features":n,"bits":bits,"codebook":book,"max_rows":4096,
                "sharded_side":side,"split_k_blocks":8,"splits":splits,"input_dtype":"bf16","ctas_per_sm":4,"fitq_abi":1,"rotation_count":1});
            add(&dense(&input), 4096, &list(&["input", "suh", "rotated", "input_block_scales"]), 2, json!({}),
                json!({"features":k,"input_dtype":"bf16","output_dtype":"bf16","k_order":"fitq2","max_rows":4096}));
            add(&dense(&output), 4096, &list(&["input", "svh", "output"]), 2, json!({}),
                json!({"features":n,"output_dtype":dtype,"max_rows":4096}));
            add(&dense(&native), 4096, &list(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]), 3,
                json!({"partial":4096 * splits * n * 4}), geometry);
            let mut policy = json!({"shape":format!("glm_k{k}_n{n}_s{side}"),"input_features":k,"output_features":n,"sharded_side":side,
                "codebook":book,"bits":bits,"native_program":native,"native_input":input,"output_program":output});
            if !head {
                let (prefill, step, decode) = (format!("{native}_a8"), format!("trellis_input_k{k}_n{n}_{book}_a8_decode"),
                    format!("{native}_a8_decode"));
                add(&dense(&prefill), 4096, &list(&["x", "suh", "payload", "scratch", "output"]), 2,
                    json!({"scratch":fitq_a8_scratch_bytes(4096, k).unwrap()}),
                    with(with(int8(k, n, 4096), core(side)), json!({"fused_h128_ingress":true})));
                add(&dense(&step), DECODE, &list(&["x", "suh", "scratch"]), 2,
                    json!({"scratch":fitq_a8_decode_scratch_bytes(DECODE, k, n).unwrap()}), int8(k, n, DECODE));
                add(&dense(&decode), DECODE, &list(&["payload", "scratch", "output"]), 2,
                    json!({"scratch":fitq_a8_decode_core_scratch_bytes(DECODE, k, n, true).unwrap()}),
                    with(with(int8(k, n, DECODE), core(side)), json!({"prequant_input":true,"counter_owner":true})));
                policy["a8_program"] = json!(prefill);
                policy["a8_decode_input"] = json!(step);
                policy["a8_decode_program"] = json!(decode);
            }
            policies.push(policy);
        }
        for &(k, n) in &stacks {
            let (step, core_name, output) = (format!("trellis_input_glm_gate_up_n{n}_{book}_a8_decode"),
                format!("trellis_glm_gate_up_n{n}_{book}_a8_decode"), format!("trellis_output_glm_gate_up_n{n}"));
            let scratch = json!({"scratch":fitq_a8_decode_scratch_bytes(DECODE, k, 2 * n).unwrap()});
            add(&dense(&step), DECODE, &list(&["x", "suh", "scratch"]), 2, scratch.clone(), int8(k, 2 * n, DECODE));
            add(&dense(&core_name), DECODE, &list(&["payload_0", "payload_1", "scratch", "output"]), 2, scratch,
                with(with(int8(k, 2 * n, DECODE), core(1)), json!({"prequant_input":true,"counter_owner":true,"output_widths":[n, n]})));
            add(&dense(&output), DECODE, &list(&["input", "svh_0", "svh_1", "output"]), 2, json!({}),
                json!({"features":2 * n,"widths":[n, n],"output_dtype":"bf16","max_rows":DECODE,"exact_row_cap":DECODE}));
            records.push(json!({"stack":format!("glm_gate_up_n{n}"),"input_features":k,"output_widths":[n, n],"bits":bits,"codebook":book,
                "input_program":step,"input_owner":2 * n,"core_program":core_name,"output_program":output}));
        }
    }
    json!({"families":{"dense_trellis_k6":{"abi_version":1,"fitq_abi":1,"row_policies":policies,"a8_decode_stacks":records}},
        "programs":programs.into_values().collect::<Vec<_>>()})
}

/// `PROGRAMS.json` for launches of `cfg` on one and two cards and the experts' programs beside it, for a decode size of
/// 64 rows. The Sparks' programs are not in this build, so the exporter's recipe sizes them. `scratch` is what each
/// attention, indexer and loop program takes.
pub fn install(dir: &Path, cfg: &GlmLoopConfig, routed: SlotPrograms, scratch: impl Fn(&str) -> usize) -> PathBuf {
    let path = write_programs(dir, routed, &[1, 2], &[]);
    let mut all = dense_programs_of(cfg);
    let list = all["programs"].as_array_mut().unwrap();
    let mut names = BTreeSet::new();
    for (gpus, decode_rows) in [(1, 64), (1, 128), (2, 64), (2, 128)] {
        for program in super::programs::manifest(cfg, gpus, decode_rows, &scratch)["programs"].as_array().unwrap() {
            if names.insert(program["name"].to_string()) { list.push(program.clone()); }
        }
    }
    std::fs::write(&path, serde_json::to_vec(&all).unwrap()).unwrap();
    path
}

/// The published drafter with its own config and tensor header, and no data behind it.
pub fn write_drafter(dir: &Path) { write_drafter_as(dir, drafter_config(), drafter_header()); }

fn drafter_header() -> Value {
    serde_json::from_str(include_str!("../../../tests/428b7939-dflash2-header.json")).unwrap()
}

/// The published drafter, cut to the vocabulary and the depth of [`small`]. Its layers are the real ones.
pub fn write_small_drafter(dir: &Path) {
    let (small, mut config, mut header) = (small(), drafter_config(), drafter_header());
    config["aux_hidden_state_layer_ids"] = json!([6, 8, 10, 12, 13]);
    config["mask_token_id"] = json!(small.vocab_size - 1);
    config["draft_vocab_size"] = json!(small.vocab_size);
    config["transformer_layer_config"]["vocab_size"] = json!(small.vocab_size);
    let mut end = 0;
    for tensor in header.as_object_mut().unwrap().values_mut() {
        for size in tensor["shape"].as_array_mut().unwrap() { if *size == json!(154_880) { *size = json!(small.vocab_size); } }
        let bytes = 2 * tensor["shape"].as_array().unwrap().iter().map(|size| size.as_u64().unwrap()).product::<u64>();
        tensor["data_offsets"] = json!([end, end + bytes]);
        end += bytes;
    }
    write_drafter_as(dir, config, header);
}

fn write_drafter_as(dir: &Path, config: Value, header: Value) {
    use std::io::Write;
    std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
    let end = header.as_object().unwrap().values().map(|t| t["data_offsets"][1].as_u64().unwrap()).max().unwrap();
    let header = header.to_string();
    let mut file = std::fs::File::create(dir.join("model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.set_len(8 + header.len() as u64 + end).unwrap();
}

/// Scratch of `glm54_index_topk_prefill_m4096`, the most that one launch binds.
pub const INDEX_PREFILL_SCRATCH: usize = 742_556_672;

/// The scratch of the largest programs in the build of #1202, 2026-12-24.
pub fn exported_scratch(name: &str) -> usize {
    match name {
        "glm54_index_topk_prefill_m4096" => INDEX_PREFILL_SCRATCH,
        "glm54_scored_index_topk_decode_m64" => 257 << 20,
        _ => 1 << 20,
    }
}

/// What a plan reads besides the package: its `PROGRAMS.json` and the drafter's snapshot.
pub struct PlannerInputs { pub programs: PathBuf, pub drafter: PathBuf }

/// All that a plan reads: into `dir` a package whose experts are all in `code`, and below it the programs and the drafter.
pub fn write_planner_inputs(dir: &Path, code: fn(usize) -> &'static str) -> PlannerInputs {
    write_experts(dir, code);
    let [programs, drafter] = ["programs", "drafter"].map(|name| dir.join(name));
    for folder in [&programs, &drafter] { std::fs::create_dir(folder).unwrap(); }
    write_drafter(&drafter);
    let view = CheckpointView::select(dir, cuteafd_loader_placement::plan::checkpoint::CoreView::Original).unwrap();
    let catalog = catalog::Catalog::open(&view).unwrap();
    PlannerInputs { programs: install(&programs, &catalog.cfg, catalog.routed_programs(&view).unwrap(), exported_scratch), drafter }
}

/// The matrices of a layer that a package may encode, but for the experts.
pub const CORE: [Operand; 6] = [Operand::QA, Operand::QB, Operand::O, Operand::Gate, Operand::Up, Operand::Down];

/// Install the INT8 programs of `routed` for each number of `cards` and for every rank of `sparks` beside an empty
/// `PROGRAMS.json`, and return the path of that file. The records are complete; the buffers are those of the
/// exporter's recipe.
pub fn write_programs(dir: &Path, routed: SlotPrograms, cards: &[usize], sparks: &[usize]) -> PathBuf {
    let programs = dir.join("PROGRAMS.json");
    std::fs::write(&programs, b"{\"programs\":[]}").unwrap();
    let layouts = cards.iter().map(|&cards| (format!("rtx-tp{cards}"), 2048 / cards, 256usize, false))
        .chain(sparks.iter().flat_map(|&world| {
            let split = cuteafd_core::tp_units::fitq_spark_split(world, 2048).unwrap();
            let experts = cuteafd_core::tp_units::fitq_ep_compiled_experts(256, split.ep).unwrap();
            (0..world).map(move |rank| (format!("tp{world}-rank{rank}"), split.width, experts, true))
        }));
    for (layout, width, experts, spark) in layouts {
        let layout = dir.join("exl3").join(routed::package_name(routed)).join(layout);
        for capacity in routed::PROGRAMS.capacities(Exl3RowPolicy::Nearest, 4096).unwrap() {
            let (kernel, prefill) = (routed::PROGRAMS.slot_kernel(capacity), capacity > 128);
            let mut manifest = offline_capacity_manifest(routed::GEOMETRY, spark,
                width, experts, capacity, prefill);
            for (key, value) in json!({
                "intermediate":width, "experts":experts, "top_k":8, "swiglu_limit":null, "compute":[12, u8::from(spark)],
                "sms":if spark { 48 } else { 188 }, "output_dtype":if spark { "bf16" } else { "fp32" }, "codebook":"fitq", "fitq_abi":1, "fitq2_routed_layout":"option_c_input_major",
                "bits":routed.class.menu(), "decode_capacity":!prefill, "direct":false, "activations":"a8",
                "native_info_version":cuteafd_ffi::SLOT_NATIVE_INFO_VERSION,
                "fitq2_slots":{"abi_version":1, "slot_count":4, "slot_class":routed.class.name(), "menu":kernel.menu(routed.class),
                    "fitq_code_menu":kernel.menu_mask(routed.class), "tile_order":"input_major", "path":kernel.path()},
            }).as_object().unwrap() {
                manifest[key] = value.clone();
            }
            if prefill { manifest["fitq_ws_a8"] = json!({"shared_fc1_rotation":spark}); }
            else { manifest["a8_decode"] = true.into(); }
            let dir = layout.join(routed::PROGRAMS.export(capacity));
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("v41_exl3.json"), serde_json::to_vec(&manifest).unwrap()).unwrap();
        }
    }
    programs
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::plan::checkpoint::CoreView;

    /// Values land under their own names, and only the test's way in opens a package that is not the official model.
    #[test]
    fn a_small_model_gets_its_values() {
        let (cfg, dir, source) = (small(), tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        write_as(&cfg, dir.path(), |name| !name.contains(".experts.") && !name.ends_with("_bias"), |_| {});
        let names = catalog::expected(&cfg).into_iter().filter(|(_, t)| !matches!(t.role, Role::Expert { .. } | Role::Vision)).collect::<Vec<_>>();
        // Holes everywhere, and one tensor with values.
        let (mut list, mut end, mut map) = (json!({}), 0, json!({}));
        for (name, tensor) in &names {
            let (dtype, width) = if tensor.forms == Forms::F32 { ("F32", 4) } else { ("BF16", 2) };
            let start = end;
            end += tensor.shape.iter().product::<usize>() * width;
            list[name] = json!({"dtype": dtype, "shape": tensor.shape, "data_offsets": [start, end]});
            map[name] = "a.safetensors".into();
        }
        let text = serde_json::to_vec(&list).unwrap();
        let file = File::create(source.path().join("a.safetensors")).unwrap();
        file.write_all_at(&(text.len() as u64).to_le_bytes(), 0).unwrap();
        file.write_all_at(&text, 8).unwrap();
        file.set_len((8 + text.len() + end) as u64).unwrap();
        let place = |list: &Value| list[catalog::FINAL_NORM]["data_offsets"][0].as_u64().unwrap();
        file.write_all_at(&[7; 12288], 8 + text.len() as u64 + place(&list)).unwrap();
        std::fs::write(source.path().join("model.safetensors.index.json"), json!({"weight_map": map}).to_string()).unwrap();
        fill(&cfg, dir.path(), source.path()).unwrap();

        let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
        assert!(catalog::Catalog::open(&view).is_err());
        assert_eq!(open(cfg, &view).unwrap().cfg.layers, 9);
        let target = File::open(dir.path().join("model.safetensors")).unwrap();
        let (places, base) = header(&target).unwrap();
        let mut found = vec![0; 12290];
        target.read_exact_at(&mut found, base + place(&places)).unwrap();
        assert!(found[..12288].iter().all(|&byte| byte == 7) && found[12288..] == [0, 0]);
    }
}
