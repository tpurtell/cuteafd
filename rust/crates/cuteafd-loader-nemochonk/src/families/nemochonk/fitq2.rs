//! NemoChonk native FITQ 2.0 catalog, core/routed contract verification, and exact
//! residency/arena sizing (`#993`, `#1030`, `DESIGN.md`).
//!
//! Native FITQ 2.0 contracts enforced fail-closed here:
//! - Standalone `config.json` with `quantization_config.quant_method == "fitq"`,
//!   `tile_order == "input_major"`, `manifest == "fitq_manifest.json"`, and NO MC views
//!   (`CORE_VIEW` other than default `original` is refused).
//! - Native FITQ codes per compact keep-list projection, without BF16 fallback.
//! - Ungated `clamped_relu2` routed experts (`layers.{sub}.experts.{e}.{w1,w2}.weight`)
//!   of 1 to 4 codes a layer, all of one slot class, with FP32 `s_row`
//!   (`Exl3Codebook::FitqF32`), zero BF16/MXFP4 fallback.
//! - Strict `rot_in = rot_out = 128` (`FITQ2_ROTATION_WIDTH = 128`; no wide 256/512
//!   rotation per C11 `#1033`) and `U32` sign bitsets validated on every linear record.
//! - Optional `cuteafd.json` `reply_ref` keyed strictly by trunk decoder `block_idx`
//!   (`0..cfg.blocks.len()`, excluding MTP, rejecting consolidated sublayer indices; `#31478`).
//! - Three-state `a8_block_size` (`Default`, `WholeToken`, `Block(n)`): INT8 prefill and decode need 128-wide
//!   activation blocks (`#31367`, `#1477`).
use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{DType, ExpertActivation};
use cuteafd_ffi::dense_trellis::{
    package_a8_stack, validate_fitq_abi, validate_package_a8_decode_striped, A8StackKey,
    DenseTrellisError, DenseTrellisPolicy, TrellisDType, FITQ_A8_DECODE_MAX_ROWS,
};
use cuteafd_loader_io::{
    formats::{
        dense_trellis::TrellisSide,
        exl3_storage::{
            core_width, fitq_dense_code, tile_bytes, trellis_bytes, Exl3Codebook, Exl3StorageSource,
        },
        fitq2::{self as io_fitq2, slots::SlotPrograms, A8Block, Bf16Rows, Kind, Manifest, Record},
    },
    media::vision_contracts::pixtral::NemoChonkPixtralContract,
    read_json_file, RoutedExpertShape, SafetensorsTensorMetadata,
};
use cuteafd_loader_placement::{
    families::deepseek_v41::{
        v41_exl3::{
            V41Exl3Manifest, V41Exl3Naming, V41Exl3Projection,
            V41Exl3ProjectionKind,
        },
        v41_exl3_residency::V41Exl3Layer,
    },
    formats::{
        fitq2::{
            dense_codes_hint, fitq2_routed_programs, fitq2_routed_programs_of, plan_dense_projection,
            plan_routed_layer_staging, Fitq2RoutedAbi, Fitq2SlotsRecord,
            DenseProjectionStaging, ExactTensorStaging, ExpertTileOrder, PhysicalPart,
            RoutedLayerStaging,
        },
        trellis_core::{CoreProjection, CoreSplit, CoreWeightLayout},
    },
    media::still_tower::StillTowerInventory,
    plan::{
        checkpoint::{Checkpoint, CheckpointView, CoreView},
        fitq_decode::{self, RoutedPrograms},
        fitq_prefill,
    },
};
use serde_json::Value;

use super::{
    config::{is_nemochonk_fitq2_config, BlockFfn, BlockMixer, CoreNumericsMode, NemoChonkConfig},
    core,
    reply_ref::{self, NemoChonkReplyRefLayer},
    weights::{self, MtpExpertBackend, Part, RoutedBackend, Share},
};

/// Mandatory Hadamard rotation width for every matrix in FITQ 2.0 (`rot_in = rot_out = 128`, C11 `#1033`).
pub const FITQ2_ROTATION_WIDTH: usize = 128;

/// Whether `checkpoint` represents a native FITQ 2.0 NemoChonk checkpoint.
pub fn is_fitq2_checkpoint(checkpoint: &Checkpoint) -> bool {
    checkpoint.view.as_ref().is_some_and(|v| v.fitq2().is_some())
        || is_nemochonk_fitq2_config(&checkpoint.config)
}

/// Allowed keys in the strict 4-key FITQ 2.0 `config.json` `quantization_config` object.
const FITQ2_QUANTIZATION_CONFIG_KEYS: &[&str] =
    &["quant_method", "version", "tile_order", "manifest"];

/// Enforce the strict 4-key FITQ 2.0 `config.json` `quantization_config` contract
/// (`quant_method`, `version`, `tile_order`, `manifest`), refusing any non-spec or unknown
/// keys (including legacy `rotation` compat fields).
pub fn check_fitq2_config(config: &Value) -> Result<()> {
    io_fitq2::check_config(config)?;
    for ptr in ["/quantization_config", "/text_config/quantization_config"] {
        let Some(q) = config.pointer(ptr) else {
            continue;
        };
        let obj = q
            .as_object()
            .with_context(|| format!("NemoChonk FITQ 2.0 {ptr} must be a JSON object"))?;
        for key in obj.keys() {
            ensure!(
                FITQ2_QUANTIZATION_CONFIG_KEYS.contains(&key.as_str()),
                "NemoChonk FITQ 2.0 {ptr} forbids unknown key {key:?} \
                 (strict 4-key spec: {FITQ2_QUANTIZATION_CONFIG_KEYS:?})"
            );
        }
    }
    Ok(())
}

/// Verify that a parsed FITQ 2.0 `Kind::Linear` record upholds the `128x128` rotation contract,
/// `U32` sign bitset geometry, FP32 `s_row` extent, and exact packed/plain8 payload extent.
pub fn check_record_rotation_128(name: &str, record: &Record, manifest: &Manifest) -> Result<()> {
    let Kind::Linear { marker, sign_in } = &record.kind else {
        bail!("{name}: expected FITQ 2.0 linear record, found {:?}", record.kind);
    };
    let [n, k] = record.shape.as_slice() else {
        bail!("{name}: FITQ 2.0 linear record must be 2D, found {:?}", record.shape);
    };
    ensure!(
        *n > 0
            && *k > 0
            && *n % FITQ2_ROTATION_WIDTH == 0
            && *k % FITQ2_ROTATION_WIDTH == 0,
        "{name}: FITQ 2.0 requires N={n} and K={k} to be positive multiples of {FITQ2_ROTATION_WIDTH}"
    );
    let sign_rec = manifest
        .records
        .get(sign_in)
        .with_context(|| format!("{name}: missing FITQ 2.0 sign_in record {sign_in:?}"))?;
    ensure!(
        sign_rec.kind == Kind::Signs && sign_rec.shape == [*k],
        "{name}: sign_in {sign_in:?} has kind {:?} shape {:?}; expected Signs [{k}]",
        sign_rec.kind,
        sign_rec.shape
    );
    let bits_part = sign_rec
        .parts
        .get("bits")
        .with_context(|| format!("{name}: sign_in {sign_in:?} lacks bits part"))?;
    let dtype_u32 = DType::from_safetensors("U32");
    ensure!(
        bits_part.dtype == dtype_u32
            && bits_part.shape == [*k / 32]
            && bits_part.byte_length == (*k / 8) as u64,
        "{name}: sign_in {sign_in:?} bits mismatch (expected U32 [{}] / {} B, found {:?} {:?} / {} B)",
        *k / 32,
        *k / 8,
        bits_part.dtype,
        bits_part.shape,
        bits_part.byte_length
    );

    let out_signs = record
        .parts
        .get("out_signs")
        .with_context(|| format!("{name}: FITQ 2.0 linear record lacks out_signs"))?;
    ensure!(
        out_signs.dtype == dtype_u32
            && out_signs.shape == [*n / 32]
            && out_signs.byte_length == (*n / 8) as u64,
        "{name}: out_signs mismatch (expected U32 [{}] / {} B, found {:?} {:?} / {} B)",
        *n / 32,
        *n / 8,
        out_signs.dtype,
        out_signs.shape,
        out_signs.byte_length
    );

    let s_row = record
        .parts
        .get("s_row")
        .with_context(|| format!("{name}: FITQ 2.0 linear record lacks FP32 s_row"))?;
    ensure!(
        s_row.dtype == DType::F32
            && s_row.shape == [*n]
            && s_row.byte_length == (*n as u64) * 4,
        "{name}: FITQ 2.0 requires FP32 s_row [{n}] ({} B), found {:?} {:?} ({} B)",
        (*n as u64) * 4,
        s_row.dtype,
        s_row.shape,
        s_row.byte_length
    );

    let code = *marker as usize;
    if code == 8 {
        let u8_part = record
            .parts
            .get("u8")
            .with_context(|| format!("{name}: FITQ 2.0 plain8 record lacks u8 payload"))?;
        ensure!(
            u8_part.dtype == DType::U8
                && u8_part.shape == [*n, *k]
                && u8_part.byte_length == (*n as u64) * (*k as u64),
            "{name}: plain8 u8 mismatch (expected U8 [{n}, {k}], found {:?} {:?})",
            u8_part.dtype,
            u8_part.shape
        );
    } else {
        let streams = record
            .parts
            .get("streams")
            .with_context(|| format!("{name}: FITQ 2.0 packed record lacks streams payload"))?;
        let words = tile_bytes(code) / 4;
        let expected_bytes = trellis_bytes(*k, *n, code) as u64;
        ensure!(
            streams.dtype == dtype_u32
                && streams.shape == [*k / 16, *n / 16, words]
                && streams.byte_length == expected_bytes,
            "{name}: streams mismatch (expected U32 [{}, {}, {words}] / {expected_bytes} B, found {:?} {:?} / {} B)",
            *k / 16,
            *n / 16,
            streams.dtype,
            streams.shape,
            streams.byte_length
        );
    }
    Ok(())
}

/// Verify an input-rotated (`rot_in=128, rot_out=1`) head record decoded at load via [`Bf16Rows`].
fn check_record_input_rotated_128(name: &str, record: &Record, manifest: &Manifest) -> Result<()> {
    let Kind::InputRotated { sign_in, .. } = &record.kind else {
        bail!("{name}: expected FITQ 2.0 InputRotated record, found {:?}", record.kind);
    };
    let [n, k] = record.shape.as_slice() else {
        bail!("{name}: FITQ 2.0 InputRotated record must be 2D, found {:?}", record.shape);
    };
    ensure!(
        *n > 0
            && *k > 0
            && *n % FITQ2_ROTATION_WIDTH == 0
            && *k % FITQ2_ROTATION_WIDTH == 0,
        "{name}: FITQ 2.0 requires N={n} and K={k} to be positive multiples of {FITQ2_ROTATION_WIDTH}"
    );
    let sign_rec = manifest
        .records
        .get(sign_in)
        .with_context(|| format!("{name}: missing FITQ 2.0 sign_in record {sign_in:?}"))?;
    ensure!(
        sign_rec.kind == Kind::Signs && sign_rec.shape == [*k],
        "{name}: sign_in {sign_in:?} has kind {:?} shape {:?}; expected Signs [{k}]",
        sign_rec.kind,
        sign_rec.shape
    );
    let s_row = record
        .parts
        .get("s_row")
        .with_context(|| format!("{name}: FITQ 2.0 InputRotated record lacks FP32 s_row"))?;
    ensure!(
        s_row.dtype == DType::F32
            && s_row.shape == [*n]
            && s_row.byte_length == (*n as u64) * 4,
        "{name}: FITQ 2.0 requires FP32 s_row [{n}], found {:?} {:?}",
        s_row.dtype,
        s_row.shape
    );
    let _ = Bf16Rows::host_bytes(&record.kind, [*n, *k])
        .with_context(|| format!("{name}: invalid InputRotated Bf16Rows decode geometry"))?;
    Ok(())
}

fn is_trunk_dsa_kv(cfg: &NemoChonkConfig, name: &str) -> bool {
    let Some(rest) = name.strip_prefix("layers.") else {
        return false;
    };
    let Some((sub_str, tail)) = rest.split_once('.') else {
        return false;
    };
    if !matches!(tail, "attention.wk.weight" | "attention.wv.weight") {
        return false;
    }
    let Ok(sublayer) = sub_str.parse::<usize>() else {
        return false;
    };
    cfg.sublayer_to_mixer_block
        .get(sublayer)
        .and_then(|opt| *opt)
        .is_some_and(|block| cfg.blocks[block].is_dsa())
}

/// True iff `stem` is a trunk MoE latent bottleneck projection
/// (`layers.{sublayer}.routed_expert_{down_proj,up_proj}`).
fn is_trunk_routed_expert_proj_stem(cfg: &NemoChonkConfig, stem: &str) -> bool {
    let Some(rest) = stem.strip_prefix("layers.") else {
        return false;
    };
    let Some((sub_str, tail)) = rest.split_once('.') else {
        return false;
    };
    if !matches!(tail, "routed_expert_down_proj" | "routed_expert_up_proj") {
        return false;
    }
    let Ok(sublayer) = sub_str.parse::<usize>() else {
        return false;
    };
    cfg.blocks
        .iter()
        .any(|block| matches!(block.ffn, BlockFfn::Moe { sublayer: s } if s == sublayer))
}

/// Additional trunk MoE latent projections that stock `fitq` quantizes to `Kind::Linear`
/// (`plain8`, `fq6`, or other supported FITQ dense codes, `rot_in=rot_out=128`), while
/// still admitting `Kind::Exact` BF16 for checkpoints such as Flash-3.4bpw.
fn extra_trunk_quantizable_shapes(cfg: &NemoChonkConfig) -> Vec<(String, [usize; 2])> {
    let d = cfg.dim;
    let latent = cfg.moe.expert_latent_dim;
    let mut out = Vec::with_capacity(cfg.moe_blocks().len() * 2);
    for block in &cfg.blocks {
        if let BlockFfn::Moe { sublayer } = block.ffn {
            out.push((
                format!("layers.{sublayer}.routed_expert_down_proj.weight"),
                [latent, d],
            ));
            out.push((
                format!("layers.{sublayer}.routed_expert_up_proj.weight"),
                [d, latent],
            ));
        }
    }
    out
}

/// Expected trunk dense-projection shapes admissible as `Kind::Linear` in FITQ 2.0
/// (`core::expected(cfg, None)` plus optional trunk `routed_expert_{down_proj,up_proj}`).
pub fn fitq2_trunk_expected(cfg: &NemoChonkConfig) -> BTreeMap<String, Vec<usize>> {
    let mut map = core::expected(cfg, None);
    for (name, shape) in extra_trunk_quantizable_shapes(cfg) {
        map.insert(name, shape.to_vec());
    }
    map
}

/// TP split rule for every FITQ 2.0 trunk dense projection (mandatory keep-list plus
/// replicated `CoreSplit::Whole` trunk `routed_expert_{down_proj,up_proj}`).
pub fn fitq2_trunk_split(
    cfg: &NemoChonkConfig,
    stem: &str,
    ranks: usize,
) -> Option<CoreSplit> {
    if let Some((_, split)) = core::compact_core_shape_and_split(cfg, stem, ranks) {
        return Some(split);
    }
    is_trunk_routed_expert_proj_stem(cfg, stem).then_some(CoreSplit::Whole)
}

/// Additional MTP linears that stock `fitq` quantizes to `Kind::Linear` (`fq6`, `rot_in=rot_out=128`)
/// alongside the standard keep-list (`mtp_layers.0.attention.{wq,wk,wv,wo}`, `shared_experts.{w1,w2}`).
fn extra_mtp_quantizable_shapes(cfg: &NemoChonkConfig) -> Vec<(String, [usize; 2])> {
    let Some(mtp_cfg) = &cfg.mtp else {
        return Vec::new();
    };
    let d = cfg.dim;
    let idx = &mtp_cfg.dsa;
    let mut out = vec![
        (
            "mtp_layers.0.attention.indexer.wk.weight".to_owned(),
            [idx.head_dim, d],
        ),
        (
            "mtp_layers.0.attention.indexer.wq_b.weight".to_owned(),
            [idx.n_heads * idx.head_dim, d],
        ),
    ];
    if mtp_cfg.is_moe {
        out.push((
            "mtp_layers.0.routed_expert_down_proj.weight".to_owned(),
            [cfg.moe.expert_latent_dim, d],
        ));
        out.push((
            "mtp_layers.0.routed_expert_up_proj.weight".to_owned(),
            [d, cfg.moe.expert_latent_dim],
        ));
    }
    out
}

/// Single shared validator for every compact core keep-list projection in `manifest`
/// (covering trunk and, when `include_mtp`, `mtp_layers.0`), enforcing exact shapes, supported
/// dense markers and 128x128 rotation.
///
/// Accepts real stock `fitq` non-ragged forms:
/// - `output.weight` as `Kind::Linear` (trellis head) OR `Kind::InputRotated` (`Bf16Rows` head);
/// - trunk DSA `layers.{m}.attention.{wk,wv}.weight` as `Kind::Linear` OR `Kind::Exact` BF16;
/// - optional quantized trunk `layers.{sub}.routed_expert_{down_proj,up_proj}` as `Kind::Linear`
///   OR `Kind::Exact` BF16;
/// - optional quantized MTP `indexer.{wk,wq_b}` & `routed_expert_{down_proj,up_proj}` as `Kind::Linear`
///   OR `Kind::Exact` BF16.
fn validated_core_records(
    cfg: &NemoChonkConfig,
    manifest: &Manifest,
    include_mtp: bool,
) -> Result<(CoreNumericsMode, Vec<(String, [usize; 2], usize, u64)>)> {
    let form = if include_mtp { Some(core::MtpLinear::in_fitq2(manifest)?) } else { None };
    let expected = core::expected(cfg, form);
    let extra_trunk = extra_trunk_quantizable_shapes(cfg);
    let mut widths = BTreeSet::new();
    let mut validated = Vec::with_capacity(expected.len() + extra_trunk.len() + 4);
    for (name, shape) in expected {
        let rec = manifest.records.get(&name).with_context(|| {
            format!("NemoChonk FITQ 2.0 checkpoint lacks compact core projection {name}")
        })?;
        if name == "output.weight" && matches!(rec.kind, Kind::InputRotated { .. }) {
            ensure!(
                rec.shape == shape,
                "{name}: FITQ 2.0 InputRotated head shape {:?} differs from expected {shape:?}",
                rec.shape
            );
            let _ = check_record_input_rotated_128(&name, rec, manifest)?;
            continue;
        }
        if is_trunk_dsa_kv(cfg, &name) && rec.kind == Kind::Exact {
            let _ = validate_exact_record(&name, rec, DType::Bf16, &shape)?;
            continue;
        }
        let Kind::Linear { marker, .. } = rec.kind else {
            bail!(
                "{name}: NemoChonk FITQ 2.0 forbids BF16/exact fallback on compact core projections (found {:?})",
                rec.kind
            );
        };
        ensure!(
            rec.shape == shape,
            "{name}: FITQ 2.0 core shape {:?} differs from expected {shape:?}",
            rec.shape
        );
        ensure!(
            fitq_dense_code(marker as usize),
            "{name}: unsupported NemoChonk FITQ 2.0 core code marker {marker}"
        );
        check_record_rotation_128(&name, rec, manifest)?;
        widths.insert(core_width(marker as usize));
        let bytes = rec.parts.values().map(|p| p.byte_length).sum();
        validated.push((name, [shape[0], shape[1]], marker as usize, bytes));
    }
    for (name, shape) in extra_trunk {
        let rec = manifest.records.get(&name).with_context(|| {
            format!("NemoChonk FITQ 2.0 checkpoint lacks {name}")
        })?;
        match rec.kind {
            Kind::Linear { marker, .. } => {
                ensure!(
                    rec.shape == shape.as_slice(),
                    "{name}: FITQ 2.0 trunk latent projection shape {:?} differs from expected {shape:?}",
                    rec.shape
                );
                ensure!(
                    fitq_dense_code(marker as usize),
                    "{name}: unsupported NemoChonk FITQ 2.0 trunk latent projection code marker {marker}"
                );
                check_record_rotation_128(&name, rec, manifest)?;
                widths.insert(core_width(marker as usize));
                let bytes = rec.parts.values().map(|p| p.byte_length).sum();
                validated.push((name, shape, marker as usize, bytes));
            }
            Kind::Exact => {
                let _ = validate_exact_record(&name, rec, DType::Bf16, &shape)?;
            }
            _ => bail!(
                "{name}: NemoChonk FITQ 2.0 trunk latent projection must be Exact BF16 or Linear, found {:?}",
                rec.kind
            ),
        }
    }
    if include_mtp {
        for (name, shape) in extra_mtp_quantizable_shapes(cfg) {
            let rec = manifest.records.get(&name).with_context(|| {
                format!("NemoChonk FITQ 2.0 MTP checkpoint lacks {name}")
            })?;
            match rec.kind {
                Kind::Linear { marker, .. } => {
                    ensure!(
                        rec.shape == shape.as_slice(),
                        "{name}: FITQ 2.0 MTP core shape {:?} differs from expected {shape:?}",
                        rec.shape
                    );
                    ensure!(
                        fitq_dense_code(marker as usize),
                        "{name}: unsupported NemoChonk FITQ 2.0 MTP core code marker {marker}"
                    );
                    check_record_rotation_128(&name, rec, manifest)?;
                    widths.insert(core_width(marker as usize));
                    let bytes = rec.parts.values().map(|p| p.byte_length).sum();
                    validated.push((name, shape, marker as usize, bytes));
                }
                Kind::Exact => {}
                _ => bail!(
                    "{name}: NemoChonk FITQ 2.0 MTP linear must be Exact BF16 or Linear, found {:?}",
                    rec.kind
                ),
            }
        }
    }
    ensure!(!widths.is_empty(), "NemoChonk FITQ 2.0 manifest has no compact core projections");
    let uniform_width = if widths.len() == 1 { widths.first().copied() } else { None };
    Ok((CoreNumericsMode::Fitq2Native { uniform_width }, validated))
}

/// Validate the entire keep-list before publishing a core mode.
pub fn core_mode(cfg: &NemoChonkConfig, manifest: &Manifest) -> Result<CoreNumericsMode> {
    let has_mtp = cfg.mtp.is_some() && manifest.records.contains_key("mtp_linear.weight");
    Ok(validated_core_records(cfg, manifest, has_mtp)?.0)
}

/// Read the storage marker of each projection independently, including the MTP envelope.
pub fn core_projections(
    cfg: &NemoChonkConfig,
    view: &CheckpointView,
    mtp: bool,
    ranks: usize,
) -> Result<BTreeMap<String, CoreProjection>> {
    Ok(validated_projections(cfg, view, mtp, ranks)?.1)
}

fn validated_projections(
    cfg: &NemoChonkConfig,
    view: &CheckpointView,
    mtp: bool,
    ranks: usize,
) -> Result<(CoreNumericsMode, BTreeMap<String, CoreProjection>)> {
    ensure!(
        !view.is_mc() && view.mode() == CoreView::Original,
        "FITQ 2.0 checkpoints have one quantized core; CORE_VIEW={} is not accepted",
        view.mode().name()
    );
    let manifest = view
        .fitq2()
        .context("NemoChonk FITQ 2.0 core projections require a FITQ 2.0 checkpoint view")?;
    let (mode, records) = validated_core_records(cfg, manifest, mtp)?;
    let extra_mtp_stems: BTreeSet<String> = if mtp {
        extra_mtp_quantizable_shapes(cfg)
            .into_iter()
            .map(|(name, _)| name.strip_suffix(".weight").unwrap_or(&name).to_owned())
            .collect()
    } else {
        BTreeSet::new()
    };
    let mut projections = BTreeMap::new();
    for (name, shape, bits, source_bytes) in records {
        let stem = name.strip_suffix(".weight").unwrap_or(&name);
        let split = if let Some(split) = fitq2_trunk_split(cfg, stem, ranks) {
            split
        } else if extra_mtp_stems.contains(stem) {
            CoreSplit::Whole
        } else {
            bail!("{stem}: missing NemoChonk compact core shape/split rule");
        };
        let proj = CoreProjection {
            stem: stem.to_owned(),
            bits,
            codebook: Exl3Codebook::FitqF32,
            shape,
            stored_outputs: shape[0],
            split,
            source_bytes,
        };
        proj.resident_bytes(1)?;
        if ranks > 1 && split != CoreSplit::Whole {
            proj.resident_bytes(ranks)?;
        }
        projections.insert(stem.to_owned(), proj);
    }
    Ok((mode, projections))
}

/// Expected native (`Kind::Exact`) tensor map `(logical_name -> (DType, shape))` for NemoChonk
/// FITQ 2.0, excluding the compact core keep-list and routed/MTP experts.
fn expected_exact_contract(
    cfg: &NemoChonkConfig,
    mtp: Option<core::MtpLinear>,
) -> BTreeMap<String, (DType, Vec<usize>)> {
    let has_mtp = mtp.is_some();
    let mut map = BTreeMap::new();
    let d = cfg.dim;
    let v = cfg.vocab_size;
    let wr = cfg.wide_residual.num_residuals;
    let push_conn = |map: &mut BTreeMap<String, (DType, Vec<usize>)>, prefix: &str| {
        map.insert(format!("{prefix}.reader.read_logit"), (DType::Bf16, vec![wr]));
        map.insert(format!("{prefix}.writer.write_logit"), (DType::Bf16, vec![wr]));
        map.insert(
            format!("{prefix}.writer.discount.retention_logit"),
            (DType::Bf16, vec![wr]),
        );
    };

    map.insert("tok_embeddings.weight".into(), (DType::Bf16, vec![v, d]));
    map.insert("norm.weight".into(), (DType::Bf16, vec![d]));
    map.insert("wide_residual_readout.read_logit".into(), (DType::Bf16, vec![wr]));

    for block in &cfg.blocks {
        let m = block.mixer_sublayer;
        map.insert(format!("layers.{m}.attention_norm.weight"), (DType::Bf16, vec![d]));
        push_conn(&mut map, &format!("layers.{m}.attention_connection"));
        match block.mixer {
            BlockMixer::Gdp => {
                let g = &cfg.gdp;
                map.insert(format!("layers.{m}.attention.decay.A_log"), (DType::Bf16, vec![g.n_qk_heads]));
                map.insert(format!("layers.{m}.attention.decay.dt_bias"), (DType::Bf16, vec![g.n_qk_heads]));
                map.insert(format!("layers.{m}.attention.q_conv1d.weight"), (DType::Bf16, vec![g.q_dim(), g.conv_kernel_size]));
                map.insert(format!("layers.{m}.attention.k_conv1d.weight"), (DType::Bf16, vec![g.k_dim(), g.conv_kernel_size]));
                map.insert(format!("layers.{m}.attention.v_conv1d.weight"), (DType::Bf16, vec![g.v_dim(), g.conv_kernel_size]));
                map.insert(format!("layers.{m}.attention.o_norm.weight"), (DType::Bf16, vec![g.out_dim()]));
                map.insert(
                    format!("layers.{m}.attention.w_beta.weight"),
                    (DType::Bf16, vec![g.num_householder * g.n_qk_heads, d]),
                );
                map.insert(format!("layers.{m}.attention.w_decay.weight"), (DType::Bf16, vec![g.n_qk_heads, d]));
            }
            BlockMixer::Dsa { has_indexer, .. } => {
                if has_indexer {
                    let idx = &cfg.dsa;
                    map.insert(format!("layers.{m}.attention.indexer.k_norm.weight"), (DType::Bf16, vec![idx.head_dim]));
                    map.insert(format!("layers.{m}.attention.indexer.k_norm.bias"), (DType::Bf16, vec![idx.head_dim]));
                    map.insert(format!("layers.{m}.attention.indexer.q_input_norm.weight"), (DType::Bf16, vec![d]));
                    map.insert(format!("layers.{m}.attention.indexer.q_input_norm.bias"), (DType::Bf16, vec![d]));
                    map.insert(format!("layers.{m}.attention.indexer.weights_proj.weight"), (DType::Bf16, vec![idx.n_heads, d]));
                    map.insert(format!("layers.{m}.attention.indexer.wk.weight"), (DType::Bf16, vec![idx.head_dim, d]));
                    map.insert(
                        format!("layers.{m}.attention.indexer.wq_b.weight"),
                        (DType::Bf16, vec![idx.n_heads * idx.head_dim, d]),
                    );
                }
            }
        }
        match block.ffn {
            BlockFfn::None => {}
            BlockFfn::Dense { sublayer } => {
                map.insert(format!("layers.{sublayer}.ffn_norm.weight"), (DType::Bf16, vec![d]));
                push_conn(&mut map, &format!("layers.{sublayer}.ffn_connection"));
            }
            BlockFfn::Moe { sublayer } => {
                let moe = &cfg.moe;
                map.insert(format!("layers.{sublayer}.ffn_norm.weight"), (DType::Bf16, vec![d]));
                push_conn(&mut map, &format!("layers.{sublayer}.ffn_connection"));
                map.insert(format!("layers.{sublayer}.gate.weight"), (DType::Bf16, vec![moe.num_experts, d]));
                if moe.use_load_balancing_bias {
                    map.insert(format!("layers.{sublayer}.router_biases"), (DType::F32, vec![moe.num_experts]));
                }
                map.insert(
                    format!("layers.{sublayer}.routed_expert_down_proj.weight"),
                    (DType::Bf16, vec![moe.expert_latent_dim, d]),
                );
                if moe.expert_latent_rms_norm {
                    map.insert(
                        format!("layers.{sublayer}.routed_expert_norm.weight"),
                        (DType::Bf16, vec![moe.expert_latent_dim]),
                    );
                }
                map.insert(
                    format!("layers.{sublayer}.routed_expert_up_proj.weight"),
                    (DType::Bf16, vec![d, moe.expert_latent_dim]),
                );
                if moe.shortcut_moe_pos1 {
                    map.insert(format!("layers.{sublayer}.shortcut_moe_pre_norm.weight"), (DType::Bf16, vec![d]));
                    map.insert(format!("layers.{sublayer}.shortcut_moe_reader.read_logit"), (DType::Bf16, vec![wr]));
                }
            }
        }
    }

    if has_mtp {
        if let Some(mtp_cfg) = &cfg.mtp {
            let idx = &mtp_cfg.dsa;
            if mtp == Some(core::MtpLinear::Bf16) {
                // Legacy packages (before #1079) keep the MTP envelope projection plain BF16.
                map.insert("mtp_linear.weight".into(), (DType::Bf16, vec![d, 2 * d]));
            }
            map.insert("mtp_norm.weight".into(), (DType::Bf16, vec![d]));
            map.insert("mtp_norm_e.weight".into(), (DType::Bf16, vec![d]));
            map.insert("mtp_norm_h.weight".into(), (DType::Bf16, vec![d]));
            map.insert("mtp_layers.0.attention_norm.weight".into(), (DType::Bf16, vec![d]));
            map.insert("mtp_layers.0.attention.indexer.k_norm.weight".into(), (DType::Bf16, vec![idx.head_dim]));
            map.insert("mtp_layers.0.attention.indexer.k_norm.bias".into(), (DType::Bf16, vec![idx.head_dim]));
            map.insert("mtp_layers.0.attention.indexer.q_input_norm.weight".into(), (DType::Bf16, vec![d]));
            map.insert("mtp_layers.0.attention.indexer.q_input_norm.bias".into(), (DType::Bf16, vec![d]));
            map.insert("mtp_layers.0.attention.indexer.weights_proj.weight".into(), (DType::Bf16, vec![idx.n_heads, d]));
            map.insert("mtp_layers.0.attention.indexer.wk.weight".into(), (DType::Bf16, vec![idx.head_dim, d]));
            map.insert(
                "mtp_layers.0.attention.indexer.wq_b.weight".into(),
                (DType::Bf16, vec![idx.n_heads * idx.head_dim, d]),
            );
            map.insert("mtp_layers.0.ffn_norm.weight".into(), (DType::Bf16, vec![d]));
            if mtp_cfg.is_moe {
                let moe = &cfg.moe;
                map.insert("mtp_layers.0.gate.weight".into(), (DType::Bf16, vec![moe.num_experts, d]));
                if moe.use_load_balancing_bias {
                    map.insert("mtp_layers.0.router_biases".into(), (DType::F32, vec![moe.num_experts]));
                }
                map.insert(
                    "mtp_layers.0.routed_expert_down_proj.weight".into(),
                    (DType::Bf16, vec![moe.expert_latent_dim, d]),
                );
                if moe.expert_latent_rms_norm {
                    map.insert(
                        "mtp_layers.0.routed_expert_norm.weight".into(),
                        (DType::Bf16, vec![moe.expert_latent_dim]),
                    );
                }
                map.insert(
                    "mtp_layers.0.routed_expert_up_proj.weight".into(),
                    (DType::Bf16, vec![d, moe.expert_latent_dim]),
                );
                if mtp_cfg.shortcut_moe {
                    map.insert("mtp_layers.0.shortcut_moe_pre_norm.weight".into(), (DType::Bf16, vec![d]));
                }
            }
        }
    }

    map
}

fn validate_exact_record(
    name: &str,
    rec: &Record,
    expected_dtype: DType,
    expected_shape: &[usize],
) -> Result<SafetensorsTensorMetadata> {
    ensure!(
        rec.kind == Kind::Exact,
        "{name}: NemoChonk FITQ 2.0 expects native exact storage ({expected_dtype:?} {expected_shape:?}), found {:?}",
        rec.kind
    );
    ensure!(
        rec.shape == expected_shape,
        "{name}: expected shape {expected_shape:?}, found {:?}",
        rec.shape
    );
    let data = rec
        .parts
        .get("data")
        .with_context(|| format!("{name}: FITQ 2.0 exact record lacks data part"))?;
    ensure!(
        data.dtype == expected_dtype && data.shape == expected_shape,
        "{name}: expected {expected_dtype:?} {expected_shape:?}, found {:?} {:?}",
        data.dtype,
        data.shape
    );
    let elem_bytes: u64 = match expected_dtype {
        DType::U8 | DType::I8 | DType::F8E4M3 | DType::F8E5M2 | DType::F8E8M0 => 1,
        DType::Bf16 | DType::F16 | DType::I16 => 2,
        DType::F32 | DType::I32 => 4,
        DType::I64 => 8,
        other => bail!("{name}: unsupported FITQ 2.0 exact dtype {other:?}"),
    };
    let expected_bytes = expected_shape
        .iter()
        .try_fold(elem_bytes, |acc, &dim| acc.checked_mul(dim as u64))
        .context("NemoChonk FITQ 2.0 exact tensor byte length overflow")?;
    ensure!(
        data.byte_length == expected_bytes,
        "{name}: expected {expected_bytes} B, found {} B",
        data.byte_length
    );
    Ok(SafetensorsTensorMetadata {
        name: name.to_owned(),
        dtype: data.dtype.clone(),
        shape: data.shape.clone(),
        byte_offset: data.byte_offset,
        byte_length: data.byte_length,
    })
}

/// Stacked FITQ INT8 decode key for NemoChonk's 4-matrix GDP ingress (`wq, wk, wv, wo_gate`)
/// at `ranks` (1 or 2), program width `bits`, and native `codebook`.
/// Returns `None` when `cfg` has no GDP blocks or the local widths are not H128-aligned.
pub fn gdp_stack_key(
    cfg: &NemoChonkConfig,
    ranks: usize,
    bits: usize,
    codebook: &str,
) -> Option<A8StackKey> {
    if ranks == 0 || !cfg.blocks.iter().any(|b| matches!(b.mixer, BlockMixer::Gdp)) {
        return None;
    }
    let g = &cfg.gdp;
    let widths = [g.q_dim(), g.k_dim(), g.v_dim(), g.out_dim()];
    if widths.iter().any(|&w| w % ranks != 0) {
        return None;
    }
    let local_widths = widths.into_iter().map(|w| w / ranks).collect();
    A8StackKey::new(cfg.dim, local_widths, bits, codebook)
}

fn gdp_code(m: usize, marker: &impl Fn(&str) -> Option<usize>) -> Result<Option<usize>> {
    let mut codes = BTreeSet::new();
    for leaf in ["wq", "wk", "wv", "wo_gate"] {
        let stem = format!("layers.{m}.attention.{leaf}");
        codes.insert(marker(&stem).with_context(|| format!("{stem}: missing GDP weight"))?);
    }
    Ok(if codes.len() == 1 { codes.first().copied() } else { None })
}

/// GDP stacks have one decoder for all four payloads. Mixed blocks use the
/// ordinary single-matrix INT8 path. Each homogeneous code needs one stack.
pub fn gdp_stacks(
    cfg: &NemoChonkConfig,
    ranks: usize,
    marker: impl Fn(&str) -> Option<usize>,
) -> Result<BTreeMap<usize, A8StackKey>> {
    let mut stacks = BTreeMap::new();
    for block in cfg.blocks.iter().filter(|b| matches!(b.mixer, BlockMixer::Gdp)) {
        if let Some(bits) = gdp_code(block.mixer_sublayer, &marker)? {
            let book = Exl3Codebook::FitqF32.native_name(bits);
            if let Some(key) = gdp_stack_key(cfg, ranks, core_width(bits), book) {
                stacks.insert(bits, key);
            }
        }
    }
    Ok(stacks)
}

/// Verify that every single-code GDP block's four ingress matrices (`wq, wk, wv, wo_gate`) share one
/// FITQ 2.0 `sign_in` record, which [`cuteafd_ffi::dense_trellis::A8Stack`] requires to fuse
/// their input rotation without altering per-matrix bits.
pub fn check_stack_signs(
    cfg: &NemoChonkConfig,
    sign_in: &BTreeMap<String, String>,
    marker: impl Fn(&str) -> Option<usize>,
) -> Result<()> {
    for block in &cfg.blocks {
        if !matches!(block.mixer, BlockMixer::Gdp) {
            continue;
        }
        let m = block.mixer_sublayer;
        if gdp_code(m, &marker)?.is_none() { continue; }
        let leaves = ["wq", "wk", "wv", "wo_gate"];
        let first_stem = format!("layers.{m}.attention.{}", leaves[0]);
        let first = sign_in.get(&first_stem).with_context(|| {
            format!("{first_stem}: missing FITQ 2.0 sign_in record for stacked GDP INT8 decode")
        })?;
        for leaf in &leaves[1..] {
            let stem = format!("layers.{m}.attention.{leaf}");
            let cur = sign_in.get(&stem).with_context(|| {
                format!("{stem}: missing FITQ 2.0 sign_in record for stacked GDP INT8 decode")
            })?;
            ensure!(
                cur == first,
                fitq_decode::NoInt8(format!(
                    "{stem}: stacked GDP INT8 decode requires one shared sign_in across \
                     (wq, wk, wv, wo_gate), found {cur:?} beside {first:?}"
                ))
            );
        }
    }
    Ok(())
}

/// Verify [`check_stack_signs`] directly against a parsed FITQ 2.0 checkpoint [`Manifest`].
pub fn check_manifest_stack_signs(cfg: &NemoChonkConfig, manifest: &Manifest) -> Result<()> {
    let mut sign_in = BTreeMap::new();
    for block in &cfg.blocks {
        if !matches!(block.mixer, BlockMixer::Gdp) {
            continue;
        }
        let m = block.mixer_sublayer;
        for leaf in ["wq", "wk", "wv", "wo_gate"] {
            let stem = format!("layers.{m}.attention.{leaf}");
            let weight = format!("{stem}.weight");
            let rec = manifest.records.get(&weight).with_context(|| {
                format!("{weight}: missing FITQ 2.0 record for stacked GDP INT8 decode")
            })?;
            let Kind::Linear { sign_in: rec_sign, .. } = &rec.kind else {
                bail!(
                    "{weight}: expected FITQ 2.0 Linear record for stacked GDP INT8 decode, found {:?}",
                    rec.kind
                );
            };
            sign_in.insert(stem, rec_sign.clone());
        }
    }
    check_stack_signs(cfg, &sign_in, |stem| {
        match manifest.records.get(&format!("{stem}.weight"))?.kind {
            Kind::Linear { marker, .. } => Some(marker as usize),
            _ => None,
        }
    })
}

/// Validated native FITQ 2.0 catalog for one NemoChonk checkpoint.
#[derive(Debug)]
pub struct Fitq2Catalog {
    pub core_mode: CoreNumericsMode,
    pub core_projections: BTreeMap<String, CoreProjection>,
    /// Compact core `stem` -> FITQ 2.0 `sign_in` record name (used to validate shared input signs
    /// for stacked GDP INT8 decode and DSA input reuse).
    pub core_sign_in: BTreeMap<String, String>,
    pub routed_manifest: V41Exl3Manifest,
    /// The slot programs the trunk binds (#1053): the class of its sublayers' codes.
    pub routed: SlotPrograms,
    pub has_mtp: bool,
    pub mtp_routed_is_fitq2: bool,
    pub has_vision: bool,
    /// True iff `tok_embeddings.weight` is stored as `Kind::Int8Row` (`Bf16Rows` load decode).
    /// Note: NemoChonk does not yet track a `Phase::Load` host staging ledger (`MountLoad` /
    /// `fitq2_lanes`) in `placement/families/nemochonk.rs`; runtime staging records
    /// `DecodedBf16Staging::host_bytes` in its peak statistics.
    pub embedding_is_int8row: bool,
    /// True iff `output.weight` is stored as `Kind::InputRotated` (`Bf16Rows` load decode, whole on `head_rank`).
    pub head_is_input_rotated: bool,
    /// True iff the manifest declares `required_features` `"ragged_expert_intermediate"` (`FORMAT-3b.md` §1).
    pub is_ragged: bool,
    /// Trunk MoE sublayers whose kept width is strictly below `RAGGED_FILLED_THRESHOLD_PCT` (95%)
    /// and therefore dispatch through compact ragged programs (`#1537`). Layers at or above 95%
    /// stay `ZeroFilledFull` on uniform Program A.
    pub trunk_ragged_sublayers: BTreeSet<usize>,
    /// True iff `mtp_layers.0` uses compact ragged storage (`< 95%` kept width).
    pub mtp_is_ragged: bool,
    pub a8_block: A8Block,
    pub reply_ref_layers: Option<Vec<NemoChonkReplyRefLayer>>,
    /// Logical `(name, shape, byte_length)` of every non-trellis device tensor owned by the core/MTP
    /// arenas (including `Kind::Exact` records, decoded BF16 extents for `Int8Row` embedding /
    /// `InputRotated` head, exact BF16 trunk DSA `wk`/`wv`, and native MXFP4 MTP experts when `!mtp_routed_is_fitq2`).
    pub exact_tensors: Vec<(String, Vec<usize>, u64)>,
    /// Logical `SafetensorsTensorMetadata` (with physical `byte_offset`/`byte_length`) for every
    /// `Kind::Exact` record, used for direct physical-offset staging.
    pub exact_headers: Vec<SafetensorsTensorMetadata>,
    /// Logical `name -> (shard_filename, logical_meta_with_physical_offset)` for `RankWeights`.
    pub exact_shards: BTreeMap<String, (String, SafetensorsTensorMetadata)>,
}

use cuteafd_loader_placement::formats::fitq2::NemoChonkRoutedPair as RoutedPairStyle;

impl Fitq2Catalog {
    /// Open and exhaustively audit a native FITQ 2.0 NemoChonk checkpoint view.
    pub fn open(cfg: &NemoChonkConfig, view: &CheckpointView, ranks: usize) -> Result<Self> {
        ensure!(
            !view.is_mc(),
            "NemoChonk FITQ 2.0 checkpoints have one quantized core and cannot carry cuteafd-mc.json"
        );
        ensure!(
            view.mode() == CoreView::Original,
            "FITQ 2.0 checkpoints have one quantized core; CORE_VIEW={} is not accepted",
            view.mode().name()
        );
        let config = view.config()?;
        check_fitq2_config(&config)?;
        let manifest = view
            .fitq2()
            .context("NemoChonk FITQ 2.0 catalog requires a FITQ 2.0 checkpoint view")?;

        // Validate optional `reply_ref` keyed strictly by trunk decoder `block_idx` (#31478).
        let reply_ref_layers = if let Some(rr) = view.reply_ref() {
            let sidecar = view.snapshot().join(&rr.file);
            if sidecar.is_file() {
                Some(reply_ref::validate_sidecar_headers(cfg, rr, view.snapshot())?)
            } else {
                Some(reply_ref::validate_reply_ref(cfg, rr)?)
            }
        } else {
            None
        };

        let has_mtp = cfg.mtp.is_some() && manifest.records.contains_key("mtp_linear.weight");
        core::refuse_drafter_without_envelope(
            cfg,
            has_mtp,
            manifest.records.keys().map(String::as_str),
        )?;
        let has_vision =
            cfg.vision.is_some() && manifest.records.contains_key("vision_encoder.patch_conv.weight");

        let mut accounted: BTreeSet<String> = BTreeSet::new();

        // 1. Validate every compact projection and preserve its native storage marker.
        let (core_mode, core_projections) = validated_projections(cfg, view, has_mtp, ranks)?;
        let mut core_sign_in = BTreeMap::new();
        for stem in core_projections.keys() {
            let weight = format!("{stem}.weight");
            if let Some(Record { kind: Kind::Linear { sign_in, .. }, .. }) = manifest.records.get(&weight) {
                core_sign_in.insert(stem.clone(), sign_in.clone());
            }
            accounted.insert(weight);
        }

        // 2. Validate every sparse MoE sublayer's ungated clamped_relu2 routed experts
        //    (`w1/w2`, `gate_up/down`, or `up/down`), enforcing FORMAT-3b.md §1 full_blocks == config width
        //    and unlisted-layer full-width invariants.
        let moe_sublayers: Vec<usize> = cfg
            .moe_blocks()
            .into_iter()
            .map(|b| cfg.blocks[b].mixer_sublayer)
            .collect();
        let moe_sublayer_set: BTreeSet<usize> = moe_sublayers.iter().copied().collect();
        let first_moe_sublayer = moe_sublayers
            .first()
            .copied()
            .context("NemoChonk FITQ 2.0 config has no routed MoE blocks")?;
        let latent = cfg.moe.expert_latent_dim;
        let inter = cfg.moe.expert_hidden_dim;
        let is_ragged = manifest.ragged.is_some();
        if let Some(ragged) = &manifest.ragged {
            ensure!(
                inter % FITQ2_ROTATION_WIDTH == 0,
                "NemoChonk expert_hidden_dim {inter} must be a multiple of {FITQ2_ROTATION_WIDTH}"
            );
            let want_full_blocks = inter / FITQ2_ROTATION_WIDTH;
            for (key, summary) in &ragged.layers {
                if let Some(stage_str) = key.strip_prefix("mtp.") {
                    ensure!(
                        stage_str == "0" && has_mtp && cfg.mtp.as_ref().is_some_and(|m| m.is_moe),
                        "meta.ragged_expert_intermediate.layers.{key}: unexpected MTP ragged entry"
                    );
                } else {
                    let sub: usize = key.parse().with_context(|| {
                        format!("meta.ragged_expert_intermediate.layers.{key}: invalid sublayer index")
                    })?;
                    ensure!(
                        moe_sublayer_set.contains(&sub),
                        "meta.ragged_expert_intermediate.layers.{key}: sublayer {sub} is not a NemoChonk MoE sublayer"
                    );
                }
                ensure!(
                    summary.full_blocks == want_full_blocks,
                    "meta.ragged_expert_intermediate.layers.{key}.full_blocks={} differs from config expert_hidden_dim/128={want_full_blocks} (128*full_blocks={} != {inter})",
                    summary.full_blocks,
                    summary.full_intermediate()
                );
                ensure!(
                    summary.blocks.len() == cfg.moe.num_experts,
                    "meta.ragged_expert_intermediate.layers.{key}.blocks len {} differs from config num_experts {}",
                    summary.blocks.len(),
                    cfg.moe.num_experts
                );
            }
        }

        let mut backbone_projections = BTreeMap::new();
        let mut trunk_ragged_sublayers = BTreeSet::new();
        for &sub in &moe_sublayers {
            let layer_prefix = format!("layers.{sub}");
            let style = RoutedPairStyle::detect(manifest, &layer_prefix)?;
            let (fc1_suffix, down_suffix) = style.names();
            let layer_ragged = manifest.ragged_layer(&layer_prefix);
            if layer_ragged.is_some_and(io_fitq2::RaggedLayerSummary::uses_ragged_storage) {
                trunk_ragged_sublayers.insert(sub);
            }
            for e in 0..cfg.moe.num_experts {
                // FORMAT-3b.md §1: listed layer checks per-expert 128*n_e; unlisted layer MUST have full config width.
                let expected_inter = match layer_ragged {
                    Some(summary) => summary.expert_intermediate(e).with_context(|| {
                        format!("{layer_prefix}.experts.{e}: missing ragged block count")
                    })?,
                    None => inter,
                };
                for (canon_leaf, disk_suffix, kind, disk_out, disk_in, res_out, res_in) in [
                    ("w1", fc1_suffix, V41Exl3ProjectionKind::Up, expected_inter, latent, inter, latent),
                    ("w2", down_suffix, V41Exl3ProjectionKind::Down, latent, expected_inter, latent, inter),
                ] {
                    let canon_stem = format!("{layer_prefix}.experts.{e}.{canon_leaf}");
                    let disk_name = format!("{layer_prefix}.experts.{e}.{disk_suffix}");
                    let rec = manifest.records.get(&disk_name).with_context(|| {
                        format!("NemoChonk FITQ 2.0 checkpoint lacks routed expert {disk_name}")
                    })?;
                    let Kind::Linear { marker, .. } = rec.kind else {
                        bail!(
                            "{disk_name}: NemoChonk FITQ 2.0 routed expert forbids BF16/exact fallback (found {:?})",
                            rec.kind
                        );
                    };
                    ensure!(
                        rec.shape == [disk_out, disk_in],
                        "{disk_name}: routed expert shape {:?} differs from expected [{disk_out}, {disk_in}]",
                        rec.shape
                    );
                    let bits = marker as usize;
                    ensure!(
                        Exl3Codebook::FitqF32.supports_routed_code(bits),
                        "{disk_name}: unsupported NemoChonk FITQ 2.0 routed code marker {marker}"
                    );
                    check_record_rotation_128(&disk_name, rec, manifest)?;
                    accounted.insert(disk_name);
                    // Resident arena stays ZeroFilledFull (`inter`) in PR 1 on today's `ragged=False` programs.
                    backbone_projections.insert(
                        canon_stem.clone(),
                        V41Exl3Projection {
                            name: canon_stem,
                            kind,
                            codebook: Exl3Codebook::FitqF32,
                            bits,
                            input_features: res_in,
                            output_features: res_out,
                        },
                    );
                }
            }
        }
        let routed = fitq2_routed_programs(view, false)
            .context("NemoChonk FITQ 2.0 trunk routed experts")?;
        let backbone_tiers = routed.class.menu().to_vec();

        // 3. Validate native exact tensors, load-decoded Bf16Rows tensors (`int8row` embedding,
        //    `InputRotated` head), exact BF16 trunk DSA `wk`/`wv`, and optional Pixtral vision
        //    (exact BF16 or native packed `fq6` matrices).
        let mtp_form = if has_mtp { Some(core::MtpLinear::in_fitq2(manifest)?) } else { None };
        let mut exact_contract = expected_exact_contract(cfg, mtp_form);
        if has_vision {
            let tower = NemoChonkPixtralContract::from_params(&config)?;
            tower.check_fitq2(manifest)?;
            for (name, shape) in tower.tower_tensors() {
                if manifest.records[&name].kind == Kind::Exact {
                    exact_contract.insert(name, (DType::Bf16, shape));
                } else {
                    // Only the independent tower arena owns packed projections.
                    accounted.insert(name);
                }
            }
        }
        let mut exact_tensors = Vec::with_capacity(exact_contract.len() + 32);
        let mut exact_headers = Vec::with_capacity(exact_contract.len() + 32);
        let mut exact_shards = BTreeMap::new();
        let mut embedding_is_int8row = false;
        let mut head_is_input_rotated = false;

        // 3a. Optional `InputRotated` output head (`Bf16Rows` load decode, whole BF16 on `head_rank`).
        if !core_projections.contains_key("output") {
            let head_name = "output.weight";
            let head_rec = manifest.records.get(head_name).with_context(|| {
                format!("NemoChonk FITQ 2.0 checkpoint lacks {head_name}")
            })?;
            let head_shape = vec![cfg.vocab_size, cfg.dim];
            ensure!(
                head_rec.shape == head_shape,
                "{head_name}: expected shape {head_shape:?}, found {:?}",
                head_rec.shape
            );
            check_record_input_rotated_128(head_name, head_rec, manifest)?;
            let bf16_bytes = (cfg.vocab_size as u64)
                .checked_mul(cfg.dim as u64)
                .and_then(|v| v.checked_mul(2))
                .context("NemoChonk FITQ 2.0 decoded BF16 head byte overflow")?;
            exact_tensors.push((head_name.to_owned(), head_shape, bf16_bytes));
            accounted.insert(head_name.to_owned());
            head_is_input_rotated = true;
        }

        // 3b. Optional exact BF16 trunk DSA `wk`/`wv` (when not quantized as `Kind::Linear`).
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        for block in &cfg.blocks {
            if !block.is_dsa() {
                continue;
            }
            let m = block.mixer_sublayer;
            for leaf in ["wk", "wv"] {
                let stem = format!("layers.{m}.attention.{leaf}");
                if core_projections.contains_key(&stem) {
                    continue;
                }
                let name = format!("{stem}.weight");
                let rec = manifest.records.get(&name).with_context(|| {
                    format!("NemoChonk FITQ 2.0 checkpoint lacks {name}")
                })?;
                let meta = validate_exact_record(&name, rec, DType::Bf16, &[kv_dim, cfg.dim])?;
                exact_tensors.push((name.clone(), meta.shape.clone(), meta.byte_length));
                exact_headers.push(meta.clone());
                exact_shards.insert(name.clone(), (rec.shard.clone(), meta));
                accounted.insert(name);
            }
        }

        // 3c. Exact contract entries, Int8Row embedding and optional quantized trunk/MTP linears.
        for (name, (dtype, shape)) in &exact_contract {
            let stem = name.strip_suffix(".weight").unwrap_or(name);
            if core_projections.contains_key(stem) {
                // Quantized optional trunk/MTP linear already validated & accounted in step 1.
                continue;
            }
            let rec = manifest.records.get(name).with_context(|| {
                format!("NemoChonk FITQ 2.0 checkpoint lacks native tensor {name}")
            })?;
            if name == "tok_embeddings.weight" && rec.kind == Kind::Int8Row {
                ensure!(
                    rec.shape == *shape,
                    "{name}: int8row embedding shape {:?} differs from expected {shape:?}",
                    rec.shape
                );
                let _ = Bf16Rows::host_bytes(&rec.kind, [shape[0], shape[1]])
                    .with_context(|| format!("{name}: invalid int8row Bf16Rows geometry"))?;
                let bf16_bytes = (shape[0] as u64)
                    .checked_mul(shape[1] as u64)
                    .and_then(|v| v.checked_mul(2))
                    .context("NemoChonk FITQ 2.0 decoded BF16 embedding byte overflow")?;
                exact_tensors.push((name.clone(), shape.clone(), bf16_bytes));
                accounted.insert(name.clone());
                embedding_is_int8row = true;
                continue;
            }
            let meta = validate_exact_record(name, rec, dtype.clone(), shape)?;
            exact_tensors.push((name.clone(), meta.shape.clone(), meta.byte_length));
            exact_headers.push(meta.clone());
            exact_shards.insert(name.clone(), (rec.shard.clone(), meta));
            accounted.insert(name.clone());
        }

        // 4. Validate optional MTP routed experts: either native FITQ 2.0 packed ungated (`Kind::Linear`,
        //    supporting legacy `w1/w2` and stock `fitq` `gate_up/down` or `up/down` plus ragged widths)
        //    or native OCP MXFP4 (`Kind::Exact` U8 `weight` + `weight_scale`). Zero BF16 fallback!
        let mut all_projections = backbone_projections;
        let mut mtp_routed_is_fitq2 = false;
        let mut mtp_is_ragged = false;
        let mut draft_decoder_tiers = None;
        if has_mtp && cfg.mtp.as_ref().is_some_and(|m| m.is_moe) {
            let mtp_prefix = "mtp_layers.0";
            let style = RoutedPairStyle::detect(manifest, mtp_prefix)?;
            let (fc1_suffix, down_suffix) = style.names();
            let probe_name = format!("{mtp_prefix}.experts.0.{fc1_suffix}");
            let probe = manifest.records.get(&probe_name).with_context(|| {
                format!("NemoChonk FITQ 2.0 MTP checkpoint lacks routed expert {probe_name}")
            })?;
            match probe.kind {
                Kind::Linear { .. } => {
                    mtp_routed_is_fitq2 = true;
                    let mtp_ragged = manifest.ragged_layer(mtp_prefix);
                    mtp_is_ragged = mtp_ragged
                        .is_some_and(io_fitq2::RaggedLayerSummary::uses_ragged_storage);
                    let mut codes = BTreeSet::new();
                    for e in 0..cfg.moe.num_experts {
                        let expected_inter = match mtp_ragged {
                            Some(summary) => summary.expert_intermediate(e).with_context(|| {
                                format!("{mtp_prefix}.experts.{e}: missing ragged block count")
                            })?,
                            None => inter,
                        };
                        for (canon_leaf, disk_suffix, kind, disk_out, disk_in, res_out, res_in) in [
                            ("w1", fc1_suffix, V41Exl3ProjectionKind::Up, expected_inter, latent, inter, latent),
                            ("w2", down_suffix, V41Exl3ProjectionKind::Down, latent, expected_inter, latent, inter),
                        ] {
                            let canon_stem = format!("{mtp_prefix}.experts.{e}.{canon_leaf}");
                            let disk_name = format!("{mtp_prefix}.experts.{e}.{disk_suffix}");
                            let rec = manifest.records.get(&disk_name).with_context(|| {
                                format!("NemoChonk FITQ 2.0 MTP lacks routed expert {disk_name}")
                            })?;
                            let Kind::Linear { marker, .. } = rec.kind else {
                                bail!(
                                    "{disk_name}: NemoChonk FITQ 2.0 MTP routed expert mixes storage kinds (expected Linear, found {:?})",
                                    rec.kind
                                );
                            };
                            ensure!(
                                rec.shape == [disk_out, disk_in],
                                "{disk_name}: MTP routed expert shape {:?} differs from [{disk_out}, {disk_in}]",
                                rec.shape
                            );
                            let bits = marker as usize;
                            ensure!(
                                Exl3Codebook::FitqF32.supports_routed_code(bits),
                                "{disk_name}: unsupported NemoChonk FITQ 2.0 MTP routed code marker {marker}"
                            );
                            check_record_rotation_128(&disk_name, rec, manifest)?;
                            accounted.insert(disk_name);
                            codes.insert(bits);
                            all_projections.insert(
                                canon_stem.clone(),
                                V41Exl3Projection {
                                    name: canon_stem,
                                    kind,
                                    codebook: Exl3Codebook::FitqF32,
                                    bits,
                                    input_features: res_in,
                                    output_features: res_out,
                                },
                            );
                        }
                    }
                    let programs = fitq2_routed_programs_of(&BTreeMap::from([(mtp_prefix.to_owned(), codes)]), false)
                        .context("NemoChonk FITQ 2.0 MTP draft experts")?;
                    if programs.class != routed.class {
                        draft_decoder_tiers = Some(programs.class.menu().to_vec());
                    }
                }
                Kind::Exact => {
                    ensure!(
                        matches!(style, RoutedPairStyle::LegacyW1W2),
                        "{probe_name}: native MXFP4 MTP experts must use w1.weight/w2.weight naming"
                    );
                    for e in 0..cfg.moe.num_experts {
                        for (proj_leaf, out_f, in_f) in [("w1", inter, latent), ("w2", latent, inter)] {
                            let w_name = format!("mtp_layers.0.experts.{e}.{proj_leaf}.weight");
                            let s_name = format!("mtp_layers.0.experts.{e}.{proj_leaf}.weight_scale");
                            let w_rec = manifest.records.get(&w_name).with_context(|| {
                                format!("NemoChonk FITQ 2.0 MTP MXFP4 lacks {w_name}")
                            })?;
                            let s_rec = manifest.records.get(&s_name).with_context(|| {
                                format!("NemoChonk FITQ 2.0 MTP MXFP4 lacks {s_name}")
                            })?;
                            let w_meta =
                                validate_exact_record(&w_name, w_rec, DType::U8, &[out_f, in_f / 2])?;
                            let s_meta =
                                validate_exact_record(&s_name, s_rec, DType::U8, &[out_f, in_f / 32])?;
                            exact_tensors.push((w_name.clone(), w_meta.shape.clone(), w_meta.byte_length));
                            exact_headers.push(w_meta.clone());
                            exact_shards.insert(w_name.clone(), (w_rec.shard.clone(), w_meta));
                            exact_tensors.push((s_name.clone(), s_meta.shape.clone(), s_meta.byte_length));
                            exact_headers.push(s_meta.clone());
                            exact_shards.insert(s_name.clone(), (s_rec.shard.clone(), s_meta));
                            accounted.insert(w_name);
                            accounted.insert(s_name);
                        }
                    }
                }
                _ => bail!("{probe_name}: unexpected {:?} record for MTP routed expert", probe.kind),
            }
        }

        // 5. Exhaustive audit: every remaining record in `manifest.records` must be a valid
        //    `Kind::Signs` record of block 128;
        //    zero stray or unvalidated records allowed.
        for (name, rec) in &manifest.records {
            if accounted.contains(name) {
                continue;
            }
            match rec.kind {
                Kind::Signs => {
                    let [n] = rec.shape.as_slice() else {
                        bail!("{name}: invalid FITQ 2.0 signs shape {:?}", rec.shape);
                    };
                    ensure!(
                        *n > 0 && *n % FITQ2_ROTATION_WIDTH == 0,
                        "{name}: FITQ 2.0 signs length {n} must be a multiple of {FITQ2_ROTATION_WIDTH}"
                    );
                    let bits = rec
                        .parts
                        .get("bits")
                        .with_context(|| format!("{name}: FITQ 2.0 signs record lacks bits part"))?;
                    let words = n.div_ceil(32);
                    ensure!(
                        bits.dtype == DType::from_safetensors("U32")
                            && bits.shape == [words]
                            && bits.byte_length == (words as u64) * 4,
                        "{name}: FITQ 2.0 signs bits mismatch"
                    );
                }
                _ => bail!(
                    "{name}: unrecognized or stray FITQ 2.0 record ({:?} {:?}) outside NemoChonk contract",
                    rec.kind,
                    rec.shape
                ),
            }
        }

        let routed_manifest = V41Exl3Manifest {
            experts: RoutedExpertShape {
                layers: cfg.n_layers,
                first_layer: first_moe_sublayer,
                experts: cfg.moe.num_experts,
                topk: cfg.moe.num_experts_per_tok,
                hidden: latent,
                intermediate: inter,
                draft_stages: usize::from(mtp_routed_is_fitq2),
                draft_experts: if mtp_routed_is_fitq2 {
                    cfg.moe.num_experts
                } else {
                    0
                },
                activation: ExpertActivation::ClampedRelu2,
            },
            naming: V41Exl3Naming::NemoChonk,
            codebook: Exl3Codebook::FitqF32,
            projections: all_projections,
            decoder_tiers: backbone_tiers,
            draft_decoder_tiers,
            fitq2_abi: Fitq2RoutedAbi::Slots,
            draft_fitq2_abi: Fitq2RoutedAbi::Slots,
            storage: Exl3StorageSource::Headers,
            resident_bytes: Default::default(),
        };

        Ok(Self {
            core_mode,
            core_projections,
            core_sign_in,
            routed_manifest,
            routed,
            has_mtp,
            mtp_routed_is_fitq2,
            has_vision,
            embedding_is_int8row,
            head_is_input_rotated,
            is_ragged,
            trunk_ragged_sublayers,
            mtp_is_ragged,
            a8_block: manifest.a8,
            reply_ref_layers,
            exact_tensors,
            exact_headers,
            exact_shards,
        })
    }

    pub fn has_ragged_trunk_layers(&self) -> bool {
        !self.trunk_ragged_sublayers.is_empty()
    }

    pub fn sublayer_is_ragged(&self, sublayer: usize) -> bool {
        self.trunk_ragged_sublayers.contains(&sublayer)
    }

    /// Distinct ragged dispatch modes (`false` = uniform `ZeroFilledFull` Program A, `true` = compact
    /// ragged programs) required by the first `onboard_layers` trunk MoE sublayers.
    pub fn trunk_ragged_modes(&self, cfg: &NemoChonkConfig, onboard_layers: usize) -> Vec<bool> {
        let moe = cfg.moe_blocks();
        let count = onboard_layers.min(moe.len());
        let mut has_uniform = false;
        let mut has_ragged = false;
        for &block in &moe[..count] {
            let sub = cfg.blocks[block].mixer_sublayer;
            if self.sublayer_is_ragged(sub) {
                has_ragged = true;
            } else {
                has_uniform = true;
            }
        }
        let mut modes = Vec::with_capacity(2);
        if has_uniform {
            modes.push(false);
        }
        if has_ragged {
            modes.push(true);
        }
        modes
    }

    /// Partition `sublayers` into uniform (`ragged = false`) and compact ragged (`ragged = true`)
    /// [`cuteafd_core::ExpertPackage`] bindings sharing `package` and one scratch/arena on RTX.
    pub fn trunk_expert_packages(
        &self,
        cfg: &NemoChonkConfig,
        package: &Path,
        sublayers: &[usize],
    ) -> Vec<cuteafd_core::ExpertPackage> {
        let geometry = crate::placement::families::nemochonk::geometry(cfg);
        let mut uniform_layers = Vec::new();
        let mut ragged_layers = Vec::new();
        for &sub in sublayers {
            if self.sublayer_is_ragged(sub) {
                ragged_layers.push(sub);
            } else {
                uniform_layers.push(sub);
            }
        }
        let mut entries = Vec::with_capacity(2);
        if !uniform_layers.is_empty() {
            entries.push(cuteafd_core::ExpertPackage {
                geometry,
                package: package.to_path_buf(),
                layers: uniform_layers,
                ragged: false,
                decode_only: false,
            });
        }
        if !ragged_layers.is_empty() {
            entries.push(cuteafd_core::ExpertPackage {
                geometry,
                package: package.to_path_buf(),
                layers: ragged_layers,
                ragged: true,
                decode_only: false,
            });
        }
        entries
    }

    pub fn routed_backend(&self) -> RoutedBackend {
        RoutedBackend::Exl3 {
            codebook: Exl3Codebook::FitqF32,
            tiers: self.routed_manifest.decoder_tiers().to_vec(),
        }
    }

    pub fn mtp_expert_backend(&self) -> MtpExpertBackend {
        if self.mtp_routed_is_fitq2 {
            MtpExpertBackend::Exl3 {
                codebook: Exl3Codebook::FitqF32,
                tiers: self.routed_manifest.draft_decoder_tiers().to_vec(),
            }
        } else {
            MtpExpertBackend::Mxfp4
        }
    }

    /// The bundled Pixtral tower, with exact BF16 and native packed fq6 regions.
    /// Its settings are those of `params.json`, which the view's config carries.
    pub fn vision_inventory(
        &self,
        cfg: &NemoChonkConfig,
        view: &CheckpointView,
    ) -> Result<Option<StillTowerInventory>> {
        if !self.has_vision {
            return Ok(None);
        }
        let vis = cfg
            .vision
            .as_ref()
            .context("NemoChonk FITQ 2.0 vision inventory requires vision_encoder config")?;
        let contract = NemoChonkPixtralContract::from_params(&view.config()?)?;
        let manifest = view.fitq2().context("NemoChonk FITQ 2.0 vision inventory requires a manifest")?;
        StillTowerInventory::pixtral(&contract, vis.max_merged_tokens(), Some(manifest)).map(Some)
    }
}

/// Contiguous TP2 slice of a verbatim `Kind::Exact` GDP tensor (`o_norm`, `w_beta`, `w_decay`)
/// inside its physical FITQ 2.0 shard part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitExactStaging {
    pub record_name: String,
    pub part: PhysicalPart,
    pub slice_offset_bytes: u64,
    pub slice_bytes: usize,
}

/// One BF16 source slice concatenated and widened to FP32 at load time (GDP `conv_w` or `decay.*`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WidenedF32Member {
    pub record_name: String,
    pub part: PhysicalPart,
    pub bf16_offset_bytes: u64,
    pub bf16_bytes: usize,
}

/// Destination arena view populated by streaming BF16 -> FP32 widening across one or more
/// physical FITQ 2.0 `Kind::Exact` parts (`layers.{m}.attention.{conv_w,decay.A_log,decay.dt_bias}`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WidenedF32Staging {
    pub view_name: String,
    pub members: Vec<WidenedF32Member>,
    pub widened_bytes: usize,
}

/// One load-decoded BF16 matrix (`Kind::Int8Row` embedding or `Kind::InputRotated` head)
/// staged through [`Bf16Rows`] into its preplanned arena view (`other_bytes == 0`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedBf16Staging {
    pub record_name: String,
    pub shape: [usize; 2],
    pub bf16_bytes: usize,
    pub host_bytes: usize,
}

/// Exact non-trellis (`Kind::Exact` and load-decoded `Bf16Rows`) streaming staging plan for one
/// coordinator rank's trunk or MTP core arena (`other_bytes == 0`), matching
/// `trunk_core_regions_with_compact` / `mtp_core_regions_with_compact` view-for-view.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CoreExactStaging {
    /// `tok_embeddings.weight` when stored verbatim as `Kind::Exact` BF16 (rank 0 trunk).
    pub embedding: Option<ExactTensorStaging>,
    /// `tok_embeddings.weight` when stored as `Kind::Int8Row` and decoded via `Bf16Rows` (rank 0 trunk).
    pub decoded_embedding: Option<DecodedBf16Staging>,
    /// Whole verbatim `Kind::Exact` tensors owned by this rank (staged via `#1061` `stage_exact_tensors`).
    pub verbatim: Vec<ExactTensorStaging>,
    /// Whole load-decoded `Bf16Rows` matrices owned by this rank (e.g. `Kind::InputRotated` `output.weight`).
    pub decoded_verbatim: Vec<DecodedBf16Staging>,
    /// Contiguous TP2-split verbatim `Kind::Exact` GDP tensors (`o_norm`, `w_beta`, `w_decay`).
    pub split_verbatim: Vec<SplitExactStaging>,
    /// BF16 -> FP32 widened GDP tensors (`conv_w`, `decay.A_log`, `decay.dt_bias`).
    pub widened_f32: Vec<WidenedF32Staging>,
}

impl CoreExactStaging {
    /// Ordered `(view_name, bytes)` regions covered by this exact staging plan.
    pub fn arena_regions(&self) -> Result<Vec<(String, usize)>> {
        let mut out = Vec::with_capacity(
            usize::from(self.embedding.is_some())
                + usize::from(self.decoded_embedding.is_some())
                + self.verbatim.len()
                + self.decoded_verbatim.len()
                + self.split_verbatim.len()
                + self.widened_f32.len(),
        );
        if let Some(emb) = &self.embedding {
            out.push((
                emb.record_name.clone(),
                usize::try_from(emb.part.byte_length)
                    .context("NemoChonk FITQ 2.0 embedding size overflow")?,
            ));
        }
        if let Some(emb) = &self.decoded_embedding {
            out.push((emb.record_name.clone(), emb.bf16_bytes));
        }
        for t in &self.verbatim {
            out.push((
                t.record_name.clone(),
                usize::try_from(t.part.byte_length)
                    .context("NemoChonk FITQ 2.0 exact tensor size overflow")?,
            ));
        }
        for d in &self.decoded_verbatim {
            out.push((d.record_name.clone(), d.bf16_bytes));
        }
        for s in &self.split_verbatim {
            out.push((s.record_name.clone(), s.slice_bytes));
        }
        for w in &self.widened_f32 {
            out.push((w.view_name.clone(), w.widened_bytes));
        }
        Ok(out)
    }
}

/// Plan `#1061` [`DenseProjectionStaging`] descriptors for every compact keep-list projection
/// owned by `(rank, ranks)` (trunk when `!is_mtp`, MTP core when `is_mtp`), validating every
/// descriptor against [`CoreWeightLayout`] byte-for-byte.
pub fn plan_core_dense_staging(
    cfg: &NemoChonkConfig,
    catalog: &Fitq2Catalog,
    manifest: &Manifest,
    rank: usize,
    ranks: usize,
    is_mtp: bool,
) -> Result<Vec<DenseProjectionStaging>> {
    ensure!(
        matches!(ranks, 1 | 2) && rank < ranks,
        "NemoChonk FITQ 2.0 dense staging supports TP1 or TP2 (rank {rank}, world {ranks})"
    );
    let head_is_trellis = catalog.core_projections.contains_key("output");
    let mut out = Vec::new();
    for (stem, proj) in &catalog.core_projections {
        let record_name = format!("{stem}.weight");
        let Some(p) = weights::part(cfg, &record_name) else {
            continue;
        };
        if is_mtp {
            if p != Part::MtpCore {
                continue;
            }
        } else if !weights::is_trunk_core(p) {
            continue;
        }
        let (side, eff_rank, eff_ranks) = if is_mtp {
            (TrellisSide::Output, 0, 1)
        } else {
            let Some(sh) = weights::share_for_compact(cfg, p, ranks, catalog.core_mode, head_is_trellis) else {
                continue;
            };
            match sh {
                Share::Whole(owner) if owner != rank => continue,
                Share::Whole(_) | Share::Replicated => (TrellisSide::Output, 0, 1),
                Share::Split => match proj.split {
                    CoreSplit::Whole => (TrellisSide::Output, 0, 1),
                    CoreSplit::Output => (TrellisSide::Output, rank, ranks),
                    CoreSplit::Input => (TrellisSide::Input, rank, ranks),
                },
            }
        };
        let plan =
            plan_dense_projection(manifest, &record_name, side, eff_rank, eff_ranks, None)
                .with_context(|| format!("planning NemoChonk FITQ 2.0 dense projection {stem}"))?;
        let layout = CoreWeightLayout::new(proj, side, eff_rank, eff_ranks)?;
        plan.validate_against_core_layout(&layout)?;
        out.push(plan);
    }
    Ok(out)
}

/// Plan `#1061` exact, decoded `Bf16Rows`, TP2-split exact, and BF16 -> FP32 widened GDP staging
/// descriptors for one coordinator rank's trunk (`!is_mtp`) or MTP (`is_mtp`) core arena.
pub fn plan_core_exact_staging(
    cfg: &NemoChonkConfig,
    catalog: &Fitq2Catalog,
    manifest: &Manifest,
    rank: usize,
    ranks: usize,
    is_mtp: bool,
) -> Result<CoreExactStaging> {
    ensure!(
        matches!(ranks, 1 | 2) && rank < ranks,
        "NemoChonk FITQ 2.0 exact staging supports TP1 or TP2 (rank {rank}, world {ranks})"
    );
    let head_is_trellis = catalog.core_projections.contains_key("output");
    let mut plan = CoreExactStaging::default();
    let mut gdp_conv: BTreeMap<usize, BTreeMap<&'static str, WidenedF32Member>> = BTreeMap::new();

    for (name, shape, raw_bytes) in &catalog.exact_tensors {
        let Some(p) = weights::part(cfg, name) else {
            continue;
        };
        if is_mtp {
            if p != Part::MtpCore {
                continue;
            }
        } else if !weights::is_trunk_core(p) {
            continue;
        }
        let sh = if is_mtp {
            Share::Whole(rank)
        } else {
            let Some(sh) = weights::share_for_compact(cfg, p, ranks, catalog.core_mode, head_is_trellis) else {
                continue;
            };
            sh
        };
        if let Share::Whole(owner) = sh {
            if owner != rank {
                continue;
            }
        }
        let rec = manifest
            .records
            .get(name)
            .with_context(|| format!("{name}: missing FITQ 2.0 exact record in manifest"))?;
        if rec.kind == Kind::Int8Row || matches!(rec.kind, Kind::InputRotated { .. }) {
            ensure!(
                sh != Share::Split || ranks == 1,
                "{name}: load-decoded Bf16Rows matrix cannot be TP-split across {ranks} ranks"
            );
            let [rows, cols] = shape.as_slice() else {
                bail!("{name}: decoded Bf16Rows matrix must be 2D, found {shape:?}");
            };
            let bf16_bytes = usize::try_from(*raw_bytes)
                .context("NemoChonk FITQ 2.0 decoded BF16 byte count overflow")?;
            let host_bytes = Bf16Rows::host_bytes(&rec.kind, [*rows, *cols])?;
            let decoded = DecodedBf16Staging {
                record_name: name.clone(),
                shape: [*rows, *cols],
                bf16_bytes,
                host_bytes,
            };
            if name == "tok_embeddings.weight" {
                ensure!(
                    plan.decoded_embedding.replace(decoded).is_none() && plan.embedding.is_none(),
                    "duplicate tok_embeddings.weight in NemoChonk FITQ 2.0 exact plan"
                );
            } else {
                plan.decoded_verbatim.push(decoded);
            }
            continue;
        }
        ensure!(
            rec.kind == Kind::Exact,
            "{name}: expected FITQ 2.0 Exact record, found {:?}",
            rec.kind
        );
        let part = PhysicalPart::from_record(rec, "data")?;
        let data_meta = rec
            .parts
            .get("data")
            .with_context(|| format!("{name}: missing FITQ 2.0 exact data part"))?;

        let slice_range = |raw_bytes: u64| -> Result<(u64, usize)> {
            if sh == Share::Split && ranks > 1 {
                ensure!(
                    raw_bytes % ranks as u64 == 0,
                    "{name}: {raw_bytes} B cannot split evenly across {ranks} ranks"
                );
                let len = raw_bytes / ranks as u64;
                let off = (rank as u64)
                    .checked_mul(len)
                    .context("NemoChonk FITQ 2.0 split offset overflow")?;
                Ok((off, usize::try_from(len).context("split slice overflow")?))
            } else {
                Ok((0, usize::try_from(raw_bytes).context("exact slice overflow")?))
            }
        };

        if let Part::Gdp { block } = p {
            let sub = cfg.blocks[block].mixer_sublayer;
            if let Some(tail) = name.strip_prefix(&format!("layers.{sub}.attention.")) {
                match tail {
                    "q_conv1d.weight" | "k_conv1d.weight" | "v_conv1d.weight" => {
                        ensure!(
                            data_meta.dtype == DType::Bf16,
                            "{name}: expected BF16 GDP conv1d for FP32 widening, found {:?}",
                            data_meta.dtype
                        );
                        let (off, bf16_bytes) = slice_range(part.byte_length)?;
                        ensure!(bf16_bytes % 2 == 0, "{name}: odd BF16 byte slice {bf16_bytes}");
                        let key: &'static str = match tail {
                            "q_conv1d.weight" => "q_conv1d.weight",
                            "k_conv1d.weight" => "k_conv1d.weight",
                            _ => "v_conv1d.weight",
                        };
                        gdp_conv.entry(sub).or_default().insert(
                            key,
                            WidenedF32Member {
                                record_name: name.clone(),
                                part,
                                bf16_offset_bytes: off,
                                bf16_bytes,
                            },
                        );
                        continue;
                    }
                    "decay.A_log" | "decay.dt_bias" => {
                        ensure!(
                            data_meta.dtype == DType::Bf16,
                            "{name}: expected BF16 GDP decay param for FP32 widening, found {:?}",
                            data_meta.dtype
                        );
                        let (off, bf16_bytes) = slice_range(part.byte_length)?;
                        ensure!(bf16_bytes % 2 == 0, "{name}: odd BF16 byte slice {bf16_bytes}");
                        let widened_bytes = bf16_bytes
                            .checked_mul(2)
                            .context("NemoChonk widened GDP decay overflow")?;
                        plan.widened_f32.push(WidenedF32Staging {
                            view_name: name.clone(),
                            members: vec![WidenedF32Member {
                                record_name: name.clone(),
                                part,
                                bf16_offset_bytes: off,
                                bf16_bytes,
                            }],
                            widened_bytes,
                        });
                        continue;
                    }
                    _ => {}
                }
            }
        }

        if sh == Share::Split && ranks > 1 {
            let (slice_offset_bytes, slice_bytes) = slice_range(part.byte_length)?;
            plan.split_verbatim.push(SplitExactStaging {
                record_name: name.clone(),
                part,
                slice_offset_bytes,
                slice_bytes,
            });
            continue;
        }

        let staging = ExactTensorStaging {
            record_name: name.clone(),
            layer: rec.layer,
            role: rec.role.clone(),
            dtype: data_meta.dtype.clone(),
            shape: rec.shape.clone(),
            part,
        };
        if name == "tok_embeddings.weight" {
            ensure!(
                plan.embedding.replace(staging).is_none(),
                "duplicate tok_embeddings.weight in NemoChonk FITQ 2.0 exact plan"
            );
        } else {
            plan.verbatim.push(staging);
        }
    }

    for (sub, mut by_leaf) in gdp_conv {
        let mut members = Vec::with_capacity(3);
        let mut widened_bytes = 0usize;
        for leaf in ["q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight"] {
            let m = by_leaf.remove(leaf).with_context(|| {
                format!("layers.{sub}.attention.conv_w: missing FITQ 2.0 {leaf}")
            })?;
            let w = m
                .bf16_bytes
                .checked_mul(2)
                .context("NemoChonk widened GDP conv_w overflow")?;
            widened_bytes = widened_bytes
                .checked_add(w)
                .context("NemoChonk widened GDP conv_w total overflow")?;
            members.push(m);
        }
        plan.widened_f32.push(WidenedF32Staging {
            view_name: format!("layers.{sub}.attention.conv_w"),
            members,
            widened_bytes,
        });
    }

    Ok(plan)
}

/// Expert paging cells measured on hardware under `#1575` with NemoChonk-Flash on exactly 1 RTX PRO
/// 6000, by Spark count: `static` and `on`, each with and without MTP. Every other cell keeps its
/// `[UNQUALIFIED_WORK]` warning.
const QUALIFIED_FLASH_EXPERT_SWAP_SPARKS: &[usize] = &[2, 4];
/// Expert MLP width of NemoChonk-Flash (Nano: 4096).
const FLASH_EXPERT_HIDDEN_DIM: usize = 7168;

/// Structured `[UNQUALIFIED_WORK]` warning for `EXPERT_SWAP_BOUNDARY != off` on a NemoChonk cell
/// that has no live GPU qualification (`#1575`). The planner and startup both emit it.
pub fn expert_swap_unqualified_warning(
    cfg: &NemoChonkConfig,
    boundary: cuteafd_core::expert_cache::ExpertSwapBoundary,
    rtx: usize,
    sparks: usize,
    mtp: bool,
    compact_layers: bool,
) -> Option<cuteafd_core::unqualified_work::UnqualifiedWorkWarning> {
    let flash = cfg.moe.expert_hidden_dim == FLASH_EXPERT_HIDDEN_DIM;
    // Two-Spark ragged measurements only paged full-width layers.
    let measured = !compact_layers && flash && rtx == 1 && QUALIFIED_FLASH_EXPERT_SWAP_SPARKS.contains(&sparks);
    if !boundary.is_enabled() || measured {
        return None;
    }
    let size = if flash { "flash" } else { "nano" };
    let suffix = if mtp { "+mtp" } else { "" };
    let layers = if compact_layers { "/compact-layers" } else { "" };
    Some(cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new(
        "expert_swap_boundary",
        "nemochonk",
        format!("boundary={boundary}/{size}/{rtx}xRTX+{sparks}xSpark{suffix}{layers}"),
        "NemoChonk EXPERT_SWAP_BOUNDARY is implemented under #1574; this cell has no live GPU qualification (#1575)",
    ))
}

/// Partial compact layers bind only INT8 slot programs. The execution bank
/// validates every binding, including prefill capacities shared with whole layers.
pub fn pages_compact(decode: fitq_decode::Policy, prefill: fitq_prefill::Policy) -> bool {
    decode == fitq_decode::Policy::Int8 && prefill == fitq_prefill::Policy::Int8
}

/// Deterministic startup fill specs for NemoChonk FITQ 2.0 (`#1520` Step 2 / `#1574`):
/// every trunk routed MoE sublayer (`layers.{sublayer}`, ungated `ClampedRelu2` 2-projection
/// `w1`/`w2`, NO `gate`) receives [`PRIORITY_TIER_STANDARD`] in ascending sublayer order. This A16 helper keeps compact layers whole.
/// Header-only (zero weight reads).
pub fn startup_fill_specs(
    cfg: &NemoChonkConfig,
    view: &CheckpointView,
    pinned_sublayers: &BTreeSet<usize>,
    world: usize,
    rank: usize,
) -> Result<Vec<cuteafd_core::expert_cache::StartupLayerSpec>> {
    startup_specs(cfg, view, pinned_sublayers, world, rank, false)
}

pub(crate) fn startup_specs(
    cfg: &NemoChonkConfig,
    view: &CheckpointView,
    pinned_sublayers: &BTreeSet<usize>,
    world: usize,
    rank: usize,
    page_compact: bool,
) -> Result<Vec<cuteafd_core::expert_cache::StartupLayerSpec>> {
    use cuteafd_core::expert_cache::PRIORITY_TIER_STANDARD;
    let compact = |prefix: &str| {
        view.fitq2()
            .and_then(|manifest| manifest.ragged_layer(prefix))
            .is_some_and(io_fitq2::RaggedLayerSummary::uses_ragged_storage)
    };
    let layers: Vec<(usize, String, u8, bool)> = cfg
        .moe_blocks()
        .into_iter()
        .map(|b| {
            let sub = cfg.blocks[b].mixer_sublayer;
            (
                sub,
                format!("layers.{sub}"),
                PRIORITY_TIER_STANDARD,
                pinned_sublayers.contains(&sub),
            )
        })
        .filter(|(_, prefix, ..)| page_compact || !compact(prefix))
        .collect();
    let specs = cuteafd_loader_placement::placement::expert_cache::fitq2_startup_layer_specs(
        view, &layers, world, rank,
    )?;
    for spec in &specs {
        ensure!(
            !spec.gated,
            "NemoChonk FITQ 2.0 layer {} must be ungated clamped_relu2 (2 projections, no gate)",
            spec.layer_id
        );
    }
    Ok(specs)
}

/// Balanced `#1520` / `#1574` startup fill across NemoChonk's non-pinned ungated FITQ 2.0
/// routed sublayers, then staging their exact ungated FITQ 2.0 slot-ABI partial descriptors
/// on `(world=1, rank=0)` (A16 only: `a8 = false`).
pub fn plan_balanced_partial_fill(
    cfg: &NemoChonkConfig,
    view: &CheckpointView,
    pinned_sublayers: &BTreeSet<usize>,
    budget: &cuteafd_core::expert_cache::StartupFillBudget,
    expert_order: Option<&BTreeMap<usize, Vec<usize>>>,
    tile_order: ExpertTileOrder,
) -> Result<(
    cuteafd_core::expert_cache::StartupFillPlan,
    Vec<(usize, RoutedLayerStaging)>,
    Vec<cuteafd_core::expert_cache::StartupLayerSpec>,
)> {
    let (fill_plan, mut staged_by_card, specs) = plan_balanced_partial_fill_for_cards(
        cfg,
        view,
        pinned_sublayers,
        budget,
        expert_order,
        1,
        tile_order,
    )?;
    Ok((fill_plan, staged_by_card.remove(0), specs))
}

/// Balanced `#1520` / `#1574` / `#1657` startup fill across NemoChonk's non-pinned ungated
/// FITQ 2.0 routed sublayers for `world in 1..=2` RTX cards (`rank 0..world`).
///
/// Plans ONE shared [`StartupFillPlan`] using rank-0 specs (rank 0 holds the wider H128 block on
/// uneven splits), then stages identical `(descriptor_map, resident_bitset)` layouts for every
/// card `0..world` so all RTX cards begin in exact `SwapEpoch(0)` sync.
pub fn plan_balanced_partial_fill_for_cards(
    cfg: &NemoChonkConfig,
    view: &CheckpointView,
    pinned_sublayers: &BTreeSet<usize>,
    budget: &cuteafd_core::expert_cache::StartupFillBudget,
    expert_order: Option<&BTreeMap<usize, Vec<usize>>>,
    world: usize,
    tile_order: ExpertTileOrder,
) -> Result<(
    cuteafd_core::expert_cache::StartupFillPlan,
    Vec<Vec<(usize, RoutedLayerStaging)>>,
    Vec<cuteafd_core::expert_cache::StartupLayerSpec>,
)> {
    let specs = startup_fill_specs(cfg, view, pinned_sublayers, world, 0)?;
    let start = cuteafd_loader_placement::placement::saved_use::StartOrder::from_ranking(expert_order);
    let (plan, cards) = stage_balanced_fill(cfg, view, &specs, budget, &start, world, tile_order)?;
    Ok((plan, cards, specs))
}

pub(crate) fn stage_balanced_fill(
    cfg: &NemoChonkConfig,
    view: &CheckpointView,
    specs: &[cuteafd_core::expert_cache::StartupLayerSpec],
    budget: &cuteafd_core::expert_cache::StartupFillBudget,
    start: &cuteafd_loader_placement::placement::saved_use::StartOrder,
    world: usize,
    tile_order: ExpertTileOrder,
) -> Result<(
    cuteafd_core::expert_cache::StartupFillPlan,
    Vec<Vec<(usize, RoutedLayerStaging)>>,
)> {
    ensure!(
        matches!(world, 1 | 2),
        "NemoChonk FITQ 2.0 balanced partial fill supports 1 or 2 RTX cards, got {world}"
    );
    let fill_plan = start.plan_for_cards(specs, budget, world)?;
    let prefixes: BTreeMap<usize, String> = cfg
        .moe_blocks()
        .into_iter()
        .map(|b| {
            let sub = cfg.blocks[b].mixer_sublayer;
            (sub, format!("layers.{sub}"))
        })
        .collect();
    let mut staged_by_card: Vec<Vec<(usize, RoutedLayerStaging)>> = Vec::with_capacity(world);
    for rank in 0..world {
        let staged = cuteafd_loader_placement::formats::fitq2::plan_fitq2_static_startup_fill(
            view,
            &fill_plan,
            &prefixes,
            world,
            rank,
            false,
            tile_order,
        )?;
        for (sublayer, layer) in &staged {
            ensure!(
                !layer.gated,
                "NemoChonk FITQ 2.0 partial layer {sublayer} rank {rank}/{world} must be ungated clamped_relu2"
            );
        }
        if rank > 0 {
            let ref_card = &staged_by_card[0];
            ensure!(
                staged.len() == ref_card.len(),
                "NemoChonk FITQ 2.0 rank {rank} partial layer count {} != rank 0 count {}",
                staged.len(),
                ref_card.len()
            );
            for ((id0, l0), (id_r, l_r)) in ref_card.iter().zip(&staged) {
                ensure!(
                    id0 == id_r
                        && l0.descriptor_map == l_r.descriptor_map
                        && l0.resident_bitset() == l_r.resident_bitset(),
                    "NemoChonk FITQ 2.0 rank {rank} partial layer {id_r} residency diverges from rank 0 ({id0})"
                );
            }
        }
        staged_by_card.push(staged);
    }
    Ok((fill_plan, staged_by_card))
}

/// Plan `#1061` [`RoutedLayerStaging`] descriptors for every NemoChonk trunk routed MoE sublayer
/// on `(rank, world)` (using `fitq_spark_split` for Sparks) and verify accounting & EP block coverage.
pub fn plan_trunk_routed_staging(
    cfg: &NemoChonkConfig,
    catalog: &Fitq2Catalog,
    view: &CheckpointView,
    world: usize,
    rank: usize,
    spark: bool,
    tile_order: ExpertTileOrder,
) -> Result<BTreeMap<usize, RoutedLayerStaging>> {
    let (routed_tp, tp_rank, ep_groups, ep_rank) = if spark {
        let split = cuteafd_core::tp_units::fitq_spark_split(world, cfg.moe.expert_hidden_dim)
            .map_err(|_| anyhow::anyhow!(
                "invalid NemoChonk FITQ 2.0 Spark world {world} for expert_hidden_dim {}",
                cfg.moe.expert_hidden_dim
            ))?;
        let (ep_rank, tp_rank) = split
            .rank_coords(rank)
            .map_err(|_| anyhow::anyhow!("invalid NemoChonk FITQ 2.0 Spark rank {rank}/{world}"))?;
        (split.tp, tp_rank, split.ep, ep_rank)
    } else {
        (world, rank, 1, 0)
    };
    let raw = cuteafd_loader_placement::formats::fitq2::plan_routed_staging_ep(
        view,
        routed_tp,
        tp_rank,
        ep_groups,
        ep_rank,
        spark,
        false,
        tile_order,
    )?;
    let expected_sublayers: BTreeSet<usize> = cfg
        .moe_blocks()
        .into_iter()
        .map(|b| cfg.blocks[b].mixer_sublayer)
        .collect();
    let mut by_sublayer = BTreeMap::new();
    for (prefix, layer) in raw {
        let sub_str = prefix
            .strip_prefix("layers.")
            .with_context(|| format!("unexpected NemoChonk routed layer prefix {prefix:?}"))?;
        let sublayer: usize = sub_str
            .parse()
            .with_context(|| format!("invalid NemoChonk routed sublayer in {prefix:?}"))?;
        ensure!(
            expected_sublayers.contains(&sublayer),
            "unexpected NemoChonk routed sublayer {sublayer} outside config MoE blocks"
        );
        ensure!(
            !layer.gated,
            "NemoChonk routed layer {prefix} must be ungated clamped_relu2"
        );
        ensure!(
            layer.spark == spark,
            "NemoChonk routed layer {prefix} spark provenance ({}) differs from requested {spark}",
            layer.spark
        );
        if ep_groups == 1 {
            const CUDA_PAGE_BYTES: u64 = 2 << 20;
            layer.verify_accounting()?;
            let expected_arena = catalog.routed_manifest.resident_arena_bytes(
                V41Exl3Layer::Backbone(sublayer),
                routed_tp,
                tp_rank,
                spark,
            )?;
            let rounded_arena = layer
                .arena_bytes
                .checked_next_multiple_of(CUDA_PAGE_BYTES)
                .context("NemoChonk FITQ 2.0 routed arena 2 MiB rounding overflow")?;
            if layer.is_ragged() {
                ensure!(
                    catalog.sublayer_is_ragged(sublayer),
                    "{prefix}: staged ragged layer disagrees with Fitq2Catalog trunk_ragged_sublayers"
                );
                ensure!(
                    layer.arena_bytes <= expected_arena,
                    "{prefix}: ragged routed arena {} B exceeds full-width upper bound {expected_arena} B",
                    layer.arena_bytes
                );
            } else {
                ensure!(
                    !catalog.sublayer_is_ragged(sublayer),
                    "{prefix}: staged uniform layer disagrees with Fitq2Catalog trunk_ragged_sublayers"
                );
                ensure!(
                    rounded_arena == expected_arena,
                    "{prefix}: #1061 routed arena {} B (2 MiB rounded {rounded_arena} B) differs from V41Exl3Manifest {expected_arena} B",
                    layer.arena_bytes,
                );
            }
        } else {
            layer.verify_accounting()?;
            ensure!(
                layer.is_ragged() == catalog.sublayer_is_ragged(sublayer),
                "{prefix}: EP staging storage disagrees with Fitq2Catalog trunk_ragged_sublayers"
            );
            cuteafd_loader_placement::formats::fitq2::verify_fitq2_ep_expert_block(
                &layer,
                ep_rank,
                ep_groups,
                cfg.moe.num_experts,
            )?;
        }
        by_sublayer.insert(sublayer, layer);
    }
    ensure!(
        by_sublayer.len() == expected_sublayers.len(),
        "NemoChonk routed staging covered {} of {} MoE sublayers",
        by_sublayer.len(),
        expected_sublayers.len()
    );
    Ok(by_sublayer)
}

/// Plan the `#1061` [`RoutedLayerStaging`] descriptor for `mtp_layers.0` when the checkpoint
/// stores native FITQ 2.0 MTP routed experts (`Ok(None)` when MTP is absent or native MXFP4).
pub fn plan_mtp_routed_staging(
    catalog: &Fitq2Catalog,
    view: &CheckpointView,
    tile_order: ExpertTileOrder,
) -> Result<Option<RoutedLayerStaging>> {
    if !catalog.has_mtp || !catalog.mtp_routed_is_fitq2 {
        return Ok(None);
    }
    let layer = plan_routed_layer_staging(view, "mtp_layers.0", 1, 0, false, false, tile_order)?;
    ensure!(
        !layer.gated,
        "NemoChonk MTP routed layer must be ungated clamped_relu2"
    );
    ensure!(
        !layer.spark,
        "NemoChonk MTP routed layer must carry spark=false provenance"
    );
    const CUDA_PAGE_BYTES: u64 = 2 << 20;
    layer.verify_accounting()?;
    let expected_arena =
        catalog
            .routed_manifest
            .resident_arena_bytes(V41Exl3Layer::Dspark(0), 1, 0, false)?;
    let rounded_arena = layer
        .arena_bytes
        .checked_next_multiple_of(CUDA_PAGE_BYTES)
        .context("NemoChonk FITQ 2.0 MTP routed arena 2 MiB rounding overflow")?;
    if layer.is_ragged() {
        ensure!(
            catalog.mtp_is_ragged,
            "mtp_layers.0: staged ragged layer disagrees with Fitq2Catalog.mtp_is_ragged"
        );
        ensure!(
            layer.arena_bytes <= expected_arena,
            "mtp_layers.0: ragged routed arena {} B exceeds full-width upper bound {expected_arena} B",
            layer.arena_bytes
        );
    } else {
        ensure!(
            !catalog.mtp_is_ragged,
            "mtp_layers.0: staged uniform layer disagrees with Fitq2Catalog.mtp_is_ragged"
        );
        ensure!(
            rounded_arena == expected_arena,
            "mtp_layers.0: #1061 routed arena {} B (2 MiB rounded {rounded_arena} B) differs from V41Exl3Manifest {expected_arena} B",
            layer.arena_bytes,
        );
    }
    Ok(Some(layer))
}

/// Parse the mandatory Option-C `fitq2_routed_layout` tag from an exported routed
/// `v41_exl3.json` manifest (`"option_c_input_major"` or `"option_c_n64_major"`).
pub fn parse_fitq2_routed_layout(manifest: &Value) -> Result<ExpertTileOrder> {
    match manifest.get("fitq2_routed_layout").and_then(Value::as_str) {
        Some("option_c_input_major") => Ok(ExpertTileOrder::InputMajor),
        Some("option_c_n64_major") => Ok(ExpertTileOrder::N64Major),
        other => bail!(
            "NemoChonk FITQ 2.0 routed manifest requires Option-C fitq2_routed_layout \
             (\"option_c_input_major\" or \"option_c_n64_major\"), got {other:?}"
        ),
    }
}

/// Record the Option-C [`ExpertTileOrder`] parsed from `path` into `resolved`, failing closed
/// if a previous capacity manifest in the same `label` package declared a different tile order.
pub(crate) fn merge_consistent_tile_order(
    resolved: &mut Option<ExpertTileOrder>,
    order: ExpertTileOrder,
    path: &Path,
    label: &str,
) -> Result<()> {
    if let Some(prev) = *resolved {
        ensure!(
            prev == order,
            "{}: inconsistent {label} Option-C fitq2_routed_layout {:?} disagrees with {:?}",
            path.display(),
            order,
            prev
        );
    } else {
        *resolved = Some(order);
    }
    Ok(())
}

/// Validate `compute` (`[12, 0]` SM120 FP32 output or `[12, 1]` SM121 BF16 output) and
/// `output_dtype` in one shared helper for both strict target (`Some(expected_compute)`) and
/// optional manifest-presence (`None`) checks.
fn verify_fitq2_routed_compute_and_output_dtype(
    manifest: &Value,
    expected_compute: Option<[u64; 2]>,
) -> Result<()> {
    if let Some(want) = expected_compute {
        ensure!(
            matches!(want, [12, 0 | 1]),
            "NemoChonk FITQ 2.0 routed manifest requires SM120 [12, 0] or SM121 [12, 1] target compute (got {want:?})"
        );
    }
    let raw_compute = match (expected_compute, manifest.get("compute")) {
        (Some(_), None) => bail!("NemoChonk FITQ 2.0 routed manifest lacks compute"),
        (None, None) => return Ok(()),
        (_, Some(v)) => v,
    };
    let compute = raw_compute
        .as_array()
        .context("NemoChonk FITQ 2.0 routed manifest compute must be a 2-element array")?;
    let pair = [
        compute.first().and_then(Value::as_u64),
        compute.get(1).and_then(Value::as_u64),
    ];
    let resolved_compute = match (expected_compute, compute.len(), pair) {
        (Some(want), 2, [Some(maj), Some(min)]) if [maj, min] == want => [maj, min],
        (Some(want), _, _) => bail!(
            "NemoChonk FITQ 2.0 routed manifest compute={compute:?} differs from expected {want:?}"
        ),
        (None, 2, [Some(12), Some(min @ (0 | 1))]) => [12, min],
        (None, _, _) => bail!(
            "NemoChonk FITQ 2.0 routed manifest requires SM120 [12, 0] or SM121 [12, 1] compute, got {compute:?}"
        ),
    };
    let expected_output = if resolved_compute == [12, 0] {
        "fp32"
    } else {
        "bf16"
    };
    let raw_output = match (expected_compute.is_some(), manifest.get("output_dtype")) {
        (true, None) => bail!("NemoChonk FITQ 2.0 routed manifest lacks output_dtype"),
        (false, None) => return Ok(()),
        (_, Some(v)) => v,
    };
    let actual_output = raw_output
        .as_str()
        .context("NemoChonk FITQ 2.0 routed manifest output_dtype must be a string")?;
    ensure!(
        actual_output == expected_output,
        "NemoChonk FITQ 2.0 compute {resolved_compute:?} routed manifest output_dtype={actual_output:?}; expected {expected_output:?}"
    );
    Ok(())
}

/// Fail-closed pure-CPU validation of an exported `v41_exl3.json` manifest for NemoChonk
/// native FITQ 2.0 ungated `clamped_relu2` routed experts:
/// - `codebook == "fitq"`, `fitq_abi == 1` (FP32 `s_row`, refusing pre-C5/C6 FP16),
///   and Option-C `fitq2_routed_layout` (`"option_c_input_major"` or `"option_c_n64_major"`)
/// - non-segment (`row_addresses` omitted or `false`) and BF16-core `input_format` (omitted or `"bf16"`)
/// - `activation == "clamped_relu2"` with positive finite `swiglu_limit == cfg.squared_relu_tanh_clamp_scale`
/// - `hidden == expert_latent_dim`, `experts == num_experts`, `top_k == num_experts_per_tok`
/// - optional exact `intermediate` and exact `compute` (`[12, 0]` RTX FP32 output / `[12, 1]` Spark BF16 output)
/// - `bits == tiers` in kernel order
/// - `#31367` + `a8_block_size` enforcement: a 16-bit program unless `requested` names INT8 for the routed
///   experts and the manifest's capacity is a prefill one.
pub fn verify_fitq2_routed_manifest(
    manifest: &Value,
    cfg: &NemoChonkConfig,
    tiers: &[usize],
    expected_intermediate: Option<usize>,
    expected_compute: Option<[u64; 2]>,
    a8_block: Option<A8Block>,
    requested: fitq_prefill::Request,
) -> Result<fitq_prefill::Policy> {
    verify_fitq2_routed_manifest_for(
        manifest,
        cfg,
        tiers,
        expected_intermediate,
        expected_compute,
        a8_block,
        requested,
        fitq_decode::Decode::EXACT,
        None,
    )
}

/// [`verify_fitq2_routed_manifest`] under an explicit `EXL3_DECODE` selection:
/// when `fitq_decode.routed == Policy::Int8` on SM120 or SM121, capacities `<= 64`
/// must carry the verified slot `a8_decode` contract (`m{1,16,64}-a8-decode`), while
/// prefill capacities above 128 stay A16 (`a8_decode` absent, `activations != "a8"`).
#[allow(clippy::too_many_arguments)]
pub fn verify_fitq2_routed_manifest_for(
    manifest: &Value,
    cfg: &NemoChonkConfig,
    tiers: &[usize],
    expected_intermediate: Option<usize>,
    expected_compute: Option<[u64; 2]>,
    a8_block: Option<A8Block>,
    requested: fitq_prefill::Request,
    fitq_decode: fitq_decode::Decode,
    expected_capacity: Option<u32>,
) -> Result<fitq_prefill::Policy> {
    verify_fitq2_routed_manifest_with_experts_ragged(
        manifest,
        cfg,
        tiers,
        expected_intermediate,
        cfg.moe.num_experts,
        expected_compute,
        a8_block,
        requested,
        fitq_decode,
        expected_capacity,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn verify_fitq2_routed_manifest_with_experts(
    manifest: &Value,
    cfg: &NemoChonkConfig,
    tiers: &[usize],
    expected_intermediate: Option<usize>,
    expected_experts: usize,
    expected_compute: Option<[u64; 2]>,
    a8_block: Option<A8Block>,
    requested: fitq_prefill::Request,
    fitq_decode: fitq_decode::Decode,
    expected_capacity: Option<u32>,
) -> Result<fitq_prefill::Policy> {
    verify_fitq2_routed_manifest_with_experts_ragged(
        manifest,
        cfg,
        tiers,
        expected_intermediate,
        expected_experts,
        expected_compute,
        a8_block,
        requested,
        fitq_decode,
        expected_capacity,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn verify_fitq2_routed_manifest_with_experts_ragged(
    manifest: &Value,
    cfg: &NemoChonkConfig,
    tiers: &[usize],
    expected_intermediate: Option<usize>,
    expected_experts: usize,
    expected_compute: Option<[u64; 2]>,
    a8_block: Option<A8Block>,
    requested: fitq_prefill::Request,
    fitq_decode: fitq_decode::Decode,
    expected_capacity: Option<u32>,
    expected_ragged: bool,
) -> Result<fitq_prefill::Policy> {
    let routed = RoutedBackend::Exl3 {
        codebook: Exl3Codebook::FitqF32,
        tiers: tiers.to_vec(),
    };
    let policy =
        crate::placement::families::nemochonk::check_fitq2_prefill(requested, &routed, a8_block)?;
    if fitq_decode.routed == fitq_decode::Policy::Int8 {
        crate::placement::families::nemochonk::check_fitq2_decode(
            fitq_decode.into(),
            Path::new("nemochonk"),
            &routed,
            true,
            a8_block,
            fitq_decode::MAX_ROWS as usize,
            usize::from(expected_compute == Some([12, 1])),
        )?;
    }
    Exl3Codebook::FitqF32.check_aot_manifest(manifest)?;
    let _ = parse_fitq2_routed_layout(manifest)?;
    match manifest.get("row_addresses") {
        None | Some(Value::Bool(false)) => {}
        Some(Value::Bool(true)) => bail!(
            "NemoChonk FITQ 2.0 routed manifest refuses row_addresses=true (segments); \
             native Option-C FITQ 2.0 supports non-segment programs only"
        ),
        Some(other) => bail!(
            "NemoChonk FITQ 2.0 routed manifest has invalid non-boolean row_addresses={other}"
        ),
    }
    match manifest.get("input_format") {
        None => {}
        Some(Value::String(s)) if s == "bf16" => {}
        Some(other) => bail!(
            "NemoChonk FITQ 2.0 routed manifest requires BF16-core input_format (omitted or \"bf16\"), got {other}"
        ),
    }
    let programs = RoutedPrograms {
        prefill: policy,
        decode: fitq_decode.routed,
        c6_decode: false,
    };
    let manifest_cap = manifest
        .get("capacity")
        .and_then(Value::as_u64)
        .and_then(|rows| u32::try_from(rows).ok());
    if let Some(cap) = expected_capacity {
        ensure!(
            manifest_cap == Some(cap),
            "NemoChonk FITQ 2.0 routed manifest capacity={manifest_cap:?} differs from expected m{cap}"
        );
    }
    let expect_a8_decode = match expected_capacity.or(manifest_cap) {
        Some(cap) => programs.a8_decode(cap),
        None => {
            ensure!(
                fitq_decode.routed != fitq_decode::Policy::Int8,
                "NemoChonk FITQ 2.0 int8 decode manifest lacks capacity"
            );
            false
        }
    };
    let is_a8_decode = fitq_decode::manifest_a8_decode(manifest)?;
    ensure!(
        is_a8_decode == expect_a8_decode,
        "NemoChonk FITQ 2.0 routed manifest {} an int8 decode program (EXL3_DECODE={fitq_decode})",
        if is_a8_decode { "is" } else { "is not" }
    );
    if expect_a8_decode {
        ensure!(
            matches!(expected_compute, Some([12, 0 | 1])),
            "NemoChonk FITQ 2.0 routed int8 decode requires an explicit SM120 or SM121 target"
        );
    } else {
        fitq_prefill::check_a8_form(manifest)?;
        let is_a8 = fitq_prefill::manifest_a8(manifest)?;
        // Without a capacity to place the export, only a 16-bit program passes.
        let expect_a8 = expected_capacity.or(manifest_cap).is_some_and(|cap| policy.routed_a8(cap));
        ensure!(
            is_a8 == expect_a8,
            "NemoChonk FITQ 2.0 routed manifest {} an int8 prefill program ({}={requested})",
            if is_a8 { "is" } else { "is not" },
            fitq_prefill::KEY
        );
        if is_a8 {
            // Ungated experts have one projection: the kernel has no shared FC1 row for them, on the cards or on
            // a Spark. The engine's manifest check holds the rest of the `fitq_ws_a8` record.
            let contract = manifest
                .get("fitq_ws_a8")
                .filter(|record| record.is_object())
                .context("NemoChonk FITQ 2.0 int8 prefill manifest lacks its fitq_ws_a8 record")?;
            ensure!(
                contract.get("shared_fc1_rotation").is_none_or(|shared| shared == false)
                    && contract["broadcast_suh"] == true,
                "NemoChonk FITQ 2.0 int8 prefill reads one SUH row for every expert and has no shared FC1 row"
            );
            if let Some(compute) = expected_compute {
                ensure!(
                    contract["in_kernel_finalize"] == (compute == [12, 1]),
                    "NemoChonk FITQ 2.0 int8 prefill finalizes its sums in the core on a Spark and after it on a card"
                );
            }
        }
    }
    let act = manifest
        .get("activation")
        .and_then(Value::as_str)
        .context("NemoChonk FITQ 2.0 routed manifest lacks activation")?;
    ensure!(
        act == "clamped_relu2",
        "NemoChonk FITQ 2.0 routed manifest activation {act:?}; expected \"clamped_relu2\""
    );
    let limit = manifest
        .get("swiglu_limit")
        .and_then(Value::as_f64)
        .context("NemoChonk FITQ 2.0 routed manifest lacks swiglu_limit")?;
    ensure!(
        limit.is_finite()
            && limit > 0.0
            && (limit - cfg.squared_relu_tanh_clamp_scale).abs() < 1e-6,
        "NemoChonk FITQ 2.0 routed manifest swiglu_limit={limit} differs from config {}",
        cfg.squared_relu_tanh_clamp_scale
    );
    let hidden = manifest
        .get("hidden")
        .and_then(Value::as_u64)
        .context("NemoChonk FITQ 2.0 routed manifest lacks hidden")?;
    let experts = manifest
        .get("experts")
        .and_then(Value::as_u64)
        .context("NemoChonk FITQ 2.0 routed manifest lacks experts")?;
    let topk = manifest
        .get("top_k")
        .and_then(Value::as_u64)
        .context("NemoChonk FITQ 2.0 routed manifest lacks top_k")?;
    ensure!(
        hidden == cfg.moe.expert_latent_dim as u64
            && experts == expected_experts as u64
            && topk == cfg.moe.num_experts_per_tok as u64,
        "NemoChonk FITQ 2.0 routed manifest geometry (hidden={hidden}, experts={experts}, topk={topk}) \
         differs from expected ({}, {expected_experts}, {})",
        cfg.moe.expert_latent_dim,
        cfg.moe.num_experts_per_tok
    );
    if let Some(want_inter) = expected_intermediate {
        let inter = manifest
            .get("intermediate")
            .and_then(Value::as_u64)
            .context("NemoChonk FITQ 2.0 routed manifest lacks intermediate")?;
        ensure!(
            inter == want_inter as u64,
            "NemoChonk FITQ 2.0 routed manifest intermediate={inter} differs from expected {want_inter}"
        );
    }
    verify_fitq2_routed_compute_and_output_dtype(manifest, expected_compute)?;
    // Every program of the export's target, 16-bit and INT8, decode and prefill. A caller that names no target may
    // hold a record without one.
    if let Some(minor) = manifest.pointer("/compute/1").and_then(Value::as_u64) {
        cuteafd_loader_plan::plan::fitq_bank::check_export_sms(manifest, minor == 1)
            .context("NemoChonk FITQ 2.0 routed manifest")?;
    }
    let bits: Vec<usize> = manifest
        .get("bits")
        .and_then(Value::as_array)
        .context("NemoChonk FITQ 2.0 routed manifest lacks bits array")?
        .iter()
        .map(|v| {
            v.as_u64()
                .and_then(|n| usize::try_from(n).ok())
                .context("invalid bits entry in FITQ 2.0 routed manifest")
        })
        .collect::<Result<Vec<_>>>()?;
    ensure!(
        bits.as_slice() == tiers,
        "NemoChonk FITQ 2.0 routed manifest tiers {bits:?} differ from checkpoint {tiers:?}"
    );
    let is_ragged = fitq_decode::manifest_ragged(manifest)?;
    ensure!(
        is_ragged == expected_ragged,
        "NemoChonk FITQ 2.0 routed manifest {} a ragged program (expected ragged={expected_ragged})",
        if is_ragged { "is" } else { "is not" }
    );
    if expected_ragged {
        let order = parse_fitq2_routed_layout(manifest)?;
        ensure!(
            order == ExpertTileOrder::InputMajor,
            "NemoChonk FITQ 2.0 ragged routed manifest requires option_c_input_major layout, got {order:?}"
        );
    }
    // The exports are the slot class's programs (#1053): the record's own rules are applied where it is
    // parsed, so its presence and the capacity's kernel are left.
    let slots = Fitq2SlotsRecord::export_of(manifest)?.with_context(|| {
        format!("NemoChonk FITQ 2.0 slot package routed manifest (bits {bits:?}) lacks its fitq2_slots record")
    })?;
    let capacity = manifest_cap.context("NemoChonk FITQ 2.0 slot export lacks its capacity")?;
    let kernel = programs.slot_kernel_for(capacity, expected_ragged);
    ensure!(
        slots.kernel == kernel,
        "NemoChonk FITQ 2.0 m{capacity}{} slot export runs the {:?} kernel; expected {kernel:?}",
        if expected_ragged { "-ragged" } else { "" },
        slots.kernel
    );
    Ok(policy)
}

/// Request parameters for verifying that an installed AOT program bank (`PROGRAMS.json` +
/// adjacent `exl3/exl3-nemochonk_{nano,flash}-k<tiers>-fitq/` packages) satisfies the native
/// FITQ 2.0 C5/C6 ABI (`fitq_abi == 1` on both dense and routed programs).
#[derive(Debug, Clone)]
pub struct Fitq2ProgramBankRequest<'a> {
    pub manifest_path: &'a Path,
    pub rtx_gpus: usize,
    pub sparks: usize,
    pub onboard_layers: usize,
    pub mtp: bool,
    pub decode_rows: usize,
    pub prefill_rows: u64,
    pub prefill_waves: u64,
    pub fitq_prefill: fitq_prefill::Request,
    pub fitq_decode: fitq_decode::Decode,
}

/// Summary of verified native FITQ 2.0 C5/C6 AOT bank artifacts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitq2ProgramBankReport {
    pub dense_policies_verified: usize,
    pub dense_programs_verified: usize,
    pub rtx_routed_manifests_verified: usize,
    pub mtp_routed_manifests_verified: usize,
    pub spark_routed_manifests_verified: usize,
    pub spark_bank_verified_locally: bool,
    pub rtx_tile_order: Option<ExpertTileOrder>,
    pub mtp_tile_order: Option<ExpertTileOrder>,
    pub spark_tile_order: Option<ExpertTileOrder>,
}

const EXL3_CORE_LIBRARY: &str = "libcuteafd_exl3.so";
const EXL3_ROUTES_LIBRARY: &str = "libv41_exl3_routes.so";

const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EV_CURRENT_U8: u8 = 1;
const EV_CURRENT_U32: u32 = 1;
const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 62;
const EM_AARCH64: u16 = 183;
const ELF64_EHDR_SIZE: u64 = 64;
const ELF64_PHDR_SIZE: u64 = 56;
const ELF64_SHDR_SIZE: u64 = 64;
const ELF64_DYN_SIZE: u64 = 16;
const PN_XNUM: u16 = 0xffff;
const PT_NULL: u32 = 0;
const PT_LOAD: u32 = 1;
const PT_DYNAMIC: u32 = 2;

fn host_elf_machine() -> Result<u16> {
    #[cfg(target_arch = "x86_64")]
    {
        Ok(EM_X86_64)
    }
    #[cfg(target_arch = "aarch64")]
    {
        Ok(EM_AARCH64)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        bail!(
            "unsupported runtime target architecture {:?} for NemoChonk FITQ 2.0 ELF64 shared objects",
            std::env::consts::ARCH
        )
    }
}

fn elf_machine_name(e_machine: u16) -> &'static str {
    match e_machine {
        EM_X86_64 => "EM_X86_64",
        EM_AARCH64 => "EM_AARCH64",
        _ => "unknown",
    }
}

pub fn resolve_exl3_package_dir(manifest_dir: &Path, package_name: &str) -> PathBuf {
    let beside = manifest_dir.join("exl3").join(package_name);
    if beside.is_dir() {
        return beside;
    }
    let sibling_lib = manifest_dir.join("../lib/exl3").join(package_name);
    if sibling_lib.is_dir() {
        return sibling_lib;
    }
    beside
}

/// True iff `pkg_root` contains at least one SM121 Spark rank layout directory
/// for `spark_world` (`tp<spark_world>-rank<rank>`).
///
/// Separated SM120 coordinator builds only package `rtx-tp*` (and may carry leftover
/// Spark layouts for another world such as `tp2-rank*` when deploying 4 Sparks).
/// Scoping to `tp{spark_world}-rank*` prevents unrelated leftover worlds from blocking
/// remote worker validation while keeping strict fail-closed per-rank verification
/// whenever ANY layout for `spark_world` is present.
///
/// Propagates `read_dir` and entry/metadata I/O errors so a searchable-but-non-listable
/// directory cannot silently downgrade to remote-worker admission.
pub fn pkg_root_has_spark_layouts(pkg_root: &Path, spark_world: usize) -> Result<bool> {
    if spark_world == 0 {
        return Ok(false);
    }
    let prefix = format!("tp{spark_world}-rank");
    let entries = std::fs::read_dir(pkg_root).with_context(|| {
        format!(
            "failed to scan NemoChonk FITQ 2.0 routed package directory {}",
            pkg_root.display()
        )
    })?;
    for entry in entries {
        let entry = entry.with_context(|| {
            format!(
                "failed to read entry in NemoChonk FITQ 2.0 routed package directory {}",
                pkg_root.display()
            )
        })?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        let Some(rank) = name.strip_prefix(&prefix) else {
            continue;
        };
        if !rank.is_empty() && rank.bytes().all(|b| b.is_ascii_digit()) {
            let meta = std::fs::metadata(entry.path()).with_context(|| {
                format!(
                    "failed to stat NemoChonk FITQ 2.0 Spark layout candidate {}",
                    entry.path().display()
                )
            })?;
            if meta.is_dir() {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// Resolve an installed NemoChonk native FITQ 2.0 routed-expert package root directory
/// (`<exl3_root>/exl3-nemochonk_{nano,flash}-k<tiers>-fitq`), searching beside `manifest_path`,
/// beside `native_lib` (when provided), and `../lib/exl3` consistently.
pub fn fitq2_package_dir(
    manifest_path: &Path,
    native_lib: Option<&Path>,
    cfg: &NemoChonkConfig,
    tiers: &[usize],
) -> Result<PathBuf> {
    let family = crate::plan::families::nemochonk::exl3_package_family(cfg).with_context(|| {
        format!(
            "NemoChonk FITQ 2.0 routed experts require Nano or Flash geometry (dim={}, latent={}, inter={})",
            cfg.dim, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim
        )
    })?;
    let pkg_name = Exl3Codebook::FitqF32.package_name(family, tiers);
    let manifest_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let mut candidates = vec![manifest_dir.join("exl3").join(&pkg_name)];
    if let Some(lib_dir) = native_lib.and_then(Path::parent) {
        let lib_cand = lib_dir.join("exl3").join(&pkg_name);
        if !candidates.contains(&lib_cand) {
            candidates.push(lib_cand);
        }
    }
    let sibling_lib = manifest_dir.join("../lib/exl3").join(&pkg_name);
    if !candidates.contains(&sibling_lib) {
        candidates.push(sibling_lib);
    }
    if let Some(found) = candidates.iter().find(|p| p.is_dir()) {
        return Ok(found.clone());
    }
    bail!(
        "NemoChonk native FITQ 2.0 routed-expert package {pkg_name} is not installed \
         (searched {}; refusing fallback; build {pkg_name} with `package_exl3_aot.py build --codebook fitq` \
         and install it with `package_exl3_aot.py install`)",
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
}

/// Resolve an installed NemoChonk native FITQ 2.0 routed-expert package layout directory
/// (`<exl3_root>/exl3-nemochonk_{nano,flash}-k<tiers>-fitq/<layout>`), searching beside
/// `manifest_path`, beside `native_lib` (when provided), and `../lib/exl3` consistently.
pub fn fitq2_layout_directory(
    manifest_path: &Path,
    native_lib: Option<&Path>,
    cfg: &NemoChonkConfig,
    tiers: &[usize],
    layout: &str,
) -> Result<PathBuf> {
    let family = crate::plan::families::nemochonk::exl3_package_family(cfg).with_context(|| {
        format!(
            "NemoChonk FITQ 2.0 routed experts require Nano or Flash geometry (dim={}, latent={}, inter={})",
            cfg.dim, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim
        )
    })?;
    let pkg_name = Exl3Codebook::FitqF32.package_name(family, tiers);
    let manifest_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let mut candidates = vec![manifest_dir.join("exl3").join(&pkg_name).join(layout)];
    if let Some(lib_dir) = native_lib.and_then(Path::parent) {
        let lib_cand = lib_dir.join("exl3").join(&pkg_name).join(layout);
        if !candidates.contains(&lib_cand) {
            candidates.push(lib_cand);
        }
    }
    let sibling_lib = manifest_dir.join("../lib/exl3").join(&pkg_name).join(layout);
    if !candidates.contains(&sibling_lib) {
        candidates.push(sibling_lib);
    }
    if let Some(found) = candidates.iter().find(|p| p.is_dir()) {
        return Ok(found.clone());
    }
    bail!(
        "NemoChonk native FITQ 2.0 routed-expert package {pkg_name}/{layout} is not installed \
         (searched {}; refusing fallback; build {pkg_name} with `package_exl3_aot.py build --codebook fitq` \
         and install it with `package_exl3_aot.py install`)",
        candidates
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    );
}

/// Read and enforce one consistent Option-C [`ExpertTileOrder`] across every required
/// capacity manifest (`m<cap>/v41_exl3.json`) inside an RTX/MTP FITQ 2.0 package directory.
pub fn fitq2_package_tile_order(
    package: &Path,
    geometry: cuteafd_core::ExpertGeometry,
    max_rows: usize,
    policy: fitq_prefill::Policy,
) -> Result<ExpertTileOrder> {
    fitq2_package_tile_order_for(package, geometry, max_rows, RoutedPrograms::from(policy))
}

/// [`fitq2_package_tile_order`] over an explicit [`RoutedPrograms`] (16-bit or INT8 decode).
pub fn fitq2_package_tile_order_for(
    package: &Path,
    geometry: cuteafd_core::ExpertGeometry,
    max_rows: usize,
    programs: impl Into<RoutedPrograms>,
) -> Result<ExpertTileOrder> {
    let entry = cuteafd_core::ExpertPackage {
        geometry,
        package: package.to_path_buf(),
        layers: vec![0],
        ragged: false,
        decode_only: false,
    };
    fitq2_package_tile_order_for_entries(&[entry], max_rows, programs)
}

/// Read and enforce one consistent Option-C [`ExpertTileOrder`] across every required
/// capacity manifest of every bound [`cuteafd_core::ExpertPackage`] entry (both uniform and
/// `-ragged` siblings when present, requiring `InputMajor` whenever any entry is ragged).
pub fn fitq2_package_tile_order_for_entries(
    entries: &[cuteafd_core::ExpertPackage],
    max_rows: usize,
    programs: impl Into<RoutedPrograms>,
) -> Result<ExpertTileOrder> {
    let programs = programs.into();
    ensure!(
        !entries.is_empty(),
        "NemoChonk FITQ 2.0 routed package tile-order check requires at least one entry"
    );
    let mut resolved: Option<ExpertTileOrder> = None;
    for entry in entries {
        let row_policy = cuteafd_core::Exl3RowPolicy::for_geometry(entry.geometry);
        for cap in programs.capacities(row_policy, max_rows)? {
            let path = entry
                .package
                .join(programs.export_for(cap, entry.ragged))
                .join("v41_exl3.json");
            let doc: Value = read_json_file(&path).with_context(|| {
                format!(
                    "reading NemoChonk FITQ 2.0 routed manifest {}",
                    path.display()
                )
            })?;
            let order = parse_fitq2_routed_layout(&doc)
                .with_context(|| format!("verifying Option-C layout in {}", path.display()))?;
            if entry.ragged {
                ensure!(
                    order == ExpertTileOrder::InputMajor,
                    "{}: ragged FITQ 2.0 routed export requires option_c_input_major layout, got {order:?}",
                    path.display()
                );
            }
            merge_consistent_tile_order(&mut resolved, order, &path, "routed")?;
        }
    }
    resolved.context("NemoChonk FITQ 2.0 routed packages resolved zero capacities")
}

fn validate_relative_artifact_path<'a>(raw: &'a str, label: &str) -> Result<&'a Path> {
    ensure!(!raw.is_empty(), "{label} path must be non-empty");
    let rel = Path::new(raw);
    ensure!(
        !rel.is_absolute()
            && rel.components().all(|c| {
                matches!(
                    c,
                    std::path::Component::Normal(_) | std::path::Component::CurDir
                )
            })
            && rel.file_name().is_some(),
        "{label} path {raw:?} must be a safe relative file path"
    );
    Ok(rel)
}

fn require_nonempty_regular_file(path: &Path, label: &str) -> Result<u64> {
    let meta = std::fs::metadata(path).with_context(|| {
        format!(
            "missing runtime-required NemoChonk FITQ 2.0 {label} at {}",
            path.display()
        )
    })?;
    ensure!(
        meta.is_file(),
        "runtime-required NemoChonk FITQ 2.0 {label} at {} is not a regular file",
        path.display()
    );
    ensure!(
        meta.len() > 0,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} is empty (0 bytes)",
        path.display()
    );
    Ok(meta.len())
}

/// Statically verify that `path` is a structurally valid, non-truncated Linux ELF64
/// little-endian shared object (`ET_DYN`, exact `expected_machine`) without `dlopen`ing
/// or executing native code during preflight.
///
/// Checks:
/// - Regular non-empty file of at least 64 bytes (`Elf64_Ehdr`)
/// - ELF magic `\x7fELF`, `ELFCLASS64`, `ELFDATA2LSB`, `EV_CURRENT`, `ET_DYN`, exact
///   `e_machine == expected_machine` (runtime host target for RTX/MTP exports; `EM_AARCH64`
///   for GB10 Spark `[12, 1]` exports), and exact `e_ehsize == 64`
/// - Section header table bounds (`e_shoff`, exact `e_shentsize == 64`, `e_shnum`, including
///   ELF extended section numbering) fit within the file when present
/// - Program header table (`e_phoff`, exact `e_phentsize == 56`, `e_phnum`, including
///   `PN_XNUM`) fits within the file, contains at least one nonempty `PT_LOAD` segment and
///   at least one nonempty `PT_DYNAMIC` segment (`p_filesz >= 16`, multiple of 16 bytes,
///   `p_memsz >= p_filesz`), every `PT_DYNAMIC` segment's file and virtual ranges are covered
///   by a file-backed `PT_LOAD` segment at the matching file-to-virtual offset, and every
///   non-null segment's `p_offset + p_filesz` fits within the file size.
fn verify_elf64_shared_object(path: &Path, label: &str, expected_machine: u16) -> Result<()> {
    let file_len = require_nonempty_regular_file(path, label)?;
    ensure!(
        file_len >= ELF64_EHDR_SIZE,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} is truncated ({file_len} bytes < {ELF64_EHDR_SIZE}-byte ELF64 header)",
        path.display()
    );

    let mut file = std::fs::File::open(path).with_context(|| {
        format!(
            "opening runtime-required NemoChonk FITQ 2.0 {label} at {}",
            path.display()
        )
    })?;
    let mut hdr = [0u8; ELF64_EHDR_SIZE as usize];
    file.read_exact(&mut hdr).with_context(|| {
        format!(
            "reading ELF64 header of NemoChonk FITQ 2.0 {label} at {}",
            path.display()
        )
    })?;

    ensure!(
        hdr[0..4] == ELF_MAGIC,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} is not a valid ELF64 shared object (invalid ELF magic)",
        path.display()
    );
    ensure!(
        hdr[4] == ELFCLASS64,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} has invalid ELF class {} (expected ELFCLASS64={ELFCLASS64})",
        path.display(),
        hdr[4]
    );
    ensure!(
        hdr[5] == ELFDATA2LSB,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} has invalid ELF endianness {} (expected ELFDATA2LSB={ELFDATA2LSB})",
        path.display(),
        hdr[5]
    );
    ensure!(
        hdr[6] == EV_CURRENT_U8,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} has invalid ELF ident version {} (expected {EV_CURRENT_U8})",
        path.display(),
        hdr[6]
    );

    let e_type = u16::from_le_bytes([hdr[16], hdr[17]]);
    let e_machine = u16::from_le_bytes([hdr[18], hdr[19]]);
    let e_version = u32::from_le_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
    let e_phoff = u64::from_le_bytes(hdr[32..40].try_into().unwrap());
    let e_shoff = u64::from_le_bytes(hdr[40..48].try_into().unwrap());
    let e_ehsize = u16::from_le_bytes([hdr[52], hdr[53]]);
    let e_phentsize = u16::from_le_bytes([hdr[54], hdr[55]]);
    let e_phnum = u16::from_le_bytes([hdr[56], hdr[57]]);
    let e_shentsize = u16::from_le_bytes([hdr[58], hdr[59]]);
    let e_shnum = u16::from_le_bytes([hdr[60], hdr[61]]);

    ensure!(
        e_type == ET_DYN,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} has ELF64 e_type={e_type} (expected ET_DYN={ET_DYN} shared object)",
        path.display()
    );
    ensure!(
        e_machine == expected_machine,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} has ELF64 e_machine={e_machine} ({}) \
         (expected {expected_machine} / {})",
        path.display(),
        elf_machine_name(e_machine),
        elf_machine_name(expected_machine),
    );
    ensure!(
        e_version == EV_CURRENT_U32,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} has invalid ELF64 e_version={e_version} (expected {EV_CURRENT_U32})",
        path.display()
    );
    ensure!(
        u64::from(e_ehsize) == ELF64_EHDR_SIZE,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} has invalid ELF64 e_ehsize={e_ehsize} (expected {ELF64_EHDR_SIZE})",
        path.display()
    );

    // Optional section header table bounds (plus section header 0 for ELF extended numbering).
    let mut sh0: Option<[u8; ELF64_SHDR_SIZE as usize]> = None;
    if e_shoff == 0 {
        ensure!(
            e_shnum == 0,
            "runtime-required NemoChonk FITQ 2.0 {label} at {} declares e_shnum={e_shnum} with e_shoff=0",
            path.display()
        );
    } else {
        ensure!(
            e_shoff >= ELF64_EHDR_SIZE,
            "runtime-required NemoChonk FITQ 2.0 {label} at {} has invalid ELF64 e_shoff={e_shoff} < {ELF64_EHDR_SIZE}",
            path.display()
        );
        ensure!(
            u64::from(e_shentsize) == ELF64_SHDR_SIZE,
            "runtime-required NemoChonk FITQ 2.0 {label} at {} has invalid ELF64 e_shentsize={e_shentsize} (expected {ELF64_SHDR_SIZE})",
            path.display()
        );
        let sh0_end = e_shoff
            .checked_add(ELF64_SHDR_SIZE)
            .context("ELF64 section header 0 offset overflow")?;
        ensure!(
            sh0_end <= file_len,
            "runtime-required NemoChonk FITQ 2.0 {label} at {} is truncated: ELF64 section header table starts past EOF (sh0 ends at {sh0_end} B > {file_len} B)",
            path.display()
        );
        let sh_count = if e_shnum > 0 {
            u64::from(e_shnum)
        } else {
            let mut buf = [0u8; ELF64_SHDR_SIZE as usize];
            file.seek(SeekFrom::Start(e_shoff))?;
            file.read_exact(&mut buf).with_context(|| {
                format!(
                    "reading ELF64 section header 0 of NemoChonk FITQ 2.0 {label} at {}",
                    path.display()
                )
            })?;
            let ext_shnum = u64::from_le_bytes(buf[32..40].try_into().unwrap());
            sh0 = Some(buf);
            ext_shnum
        };
        let sh_bytes = sh_count
            .checked_mul(ELF64_SHDR_SIZE)
            .context("ELF64 section header table size overflow")?;
        let sh_end = e_shoff
            .checked_add(sh_bytes)
            .context("ELF64 section header table end overflow")?;
        ensure!(
            sh_end <= file_len,
            "runtime-required NemoChonk FITQ 2.0 {label} at {} is truncated: ELF64 section header table ends at {sh_end} B > file size {file_len} B",
            path.display()
        );
    }

    // Program header table bounds + loadable/dynamic segment checks (`dlopen` requires exact
    // 56-byte `Elf64_Phdr` entries, nonempty `PT_LOAD`, and nonempty `PT_DYNAMIC`).
    ensure!(
        e_phoff >= ELF64_EHDR_SIZE && e_phnum > 0,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} lacks a valid ELF64 program header table (e_phoff={e_phoff}, e_phnum={e_phnum})",
        path.display()
    );
    ensure!(
        u64::from(e_phentsize) == ELF64_PHDR_SIZE,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} has invalid ELF64 e_phentsize={e_phentsize} (expected {ELF64_PHDR_SIZE})",
        path.display()
    );
    let ph_count = if e_phnum < PN_XNUM {
        u64::from(e_phnum)
    } else {
        ensure!(
            e_shoff > 0,
            "runtime-required NemoChonk FITQ 2.0 {label} at {} sets e_phnum=PN_XNUM without a section header table",
            path.display()
        );
        let buf = match sh0 {
            Some(buf) => buf,
            None => {
                let mut buf = [0u8; ELF64_SHDR_SIZE as usize];
                file.seek(SeekFrom::Start(e_shoff))?;
                file.read_exact(&mut buf).with_context(|| {
                    format!(
                        "reading ELF64 section header 0 for PN_XNUM of NemoChonk FITQ 2.0 {label} at {}",
                        path.display()
                    )
                })?;
                buf
            }
        };
        let ext_phnum = u32::from_le_bytes(buf[44..48].try_into().unwrap());
        ensure!(
            ext_phnum > 0,
            "runtime-required NemoChonk FITQ 2.0 {label} at {} has zero extended ELF64 program headers (sh_info=0)",
            path.display()
        );
        u64::from(ext_phnum)
    };
    const MAX_ELF64_PHDRS: u64 = 1024;
    ensure!(
        ph_count <= MAX_ELF64_PHDRS,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} has excessive ELF64 program header count {ph_count} (limit {MAX_ELF64_PHDRS})",
        path.display()
    );
    let ph_bytes = ph_count
        .checked_mul(ELF64_PHDR_SIZE)
        .context("ELF64 program header table size overflow")?;
    let ph_end = e_phoff
        .checked_add(ph_bytes)
        .context("ELF64 program header table end overflow")?;
    ensure!(
        ph_end <= file_len,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} is truncated: ELF64 program header table ends at {ph_end} B > file size {file_len} B",
        path.display()
    );

    file.seek(SeekFrom::Start(e_phoff))?;
    #[derive(Clone, Copy)]
    struct Elf64Segment {
        idx: u64,
        p_offset: u64,
        p_vaddr: u64,
        p_filesz: u64,
        p_memsz: u64,
        file_end: u64,
        vaddr_file_end: u64,
        vaddr_mem_end: u64,
    }

    let mut reader = BufReader::new(&file);
    let mut phdr = [0u8; ELF64_PHDR_SIZE as usize];
    let mut has_pt_load = false;
    let mut load_segments: Vec<Elf64Segment> = Vec::new();
    let mut dynamic_segment: Option<Elf64Segment> = None;
    for idx in 0..ph_count {
        reader.read_exact(&mut phdr).with_context(|| {
            format!(
                "reading ELF64 program header {idx} of NemoChonk FITQ 2.0 {label} at {}",
                path.display()
            )
        })?;
        let p_type = u32::from_le_bytes([phdr[0], phdr[1], phdr[2], phdr[3]]);
        let p_offset = u64::from_le_bytes(phdr[8..16].try_into().unwrap());
        let p_vaddr = u64::from_le_bytes(phdr[16..24].try_into().unwrap());
        let p_filesz = u64::from_le_bytes(phdr[32..40].try_into().unwrap());
        let p_memsz = u64::from_le_bytes(phdr[40..48].try_into().unwrap());
        let file_end = if p_type != PT_NULL && p_filesz > 0 {
            let seg_end = p_offset.checked_add(p_filesz).with_context(|| {
                format!(
                    "runtime-required NemoChonk FITQ 2.0 {label} at {} has overflowing ELF64 segment {idx} bounds",
                    path.display()
                )
            })?;
            ensure!(
                seg_end <= file_len,
                "runtime-required NemoChonk FITQ 2.0 {label} at {} is truncated: ELF64 segment {idx} ends at {seg_end} B > file size {file_len} B",
                path.display()
            );
            seg_end
        } else {
            p_offset
        };
        if p_type == PT_LOAD {
            ensure!(
                p_filesz <= p_memsz,
                "runtime-required NemoChonk FITQ 2.0 {label} at {} has invalid ELF64 PT_LOAD segment {idx} (p_filesz={p_filesz} > p_memsz={p_memsz})",
                path.display()
            );
            let vaddr_file_end = p_vaddr.checked_add(p_filesz).with_context(|| {
                format!(
                    "runtime-required NemoChonk FITQ 2.0 {label} at {} has overflowing ELF64 PT_LOAD segment {idx} virtual file bounds",
                    path.display()
                )
            })?;
            let vaddr_mem_end = p_vaddr.checked_add(p_memsz).with_context(|| {
                format!(
                    "runtime-required NemoChonk FITQ 2.0 {label} at {} has overflowing ELF64 PT_LOAD segment {idx} virtual memory bounds",
                    path.display()
                )
            })?;
            if p_filesz > 0 || p_memsz > 0 {
                has_pt_load = true;
            }
            load_segments.push(Elf64Segment {
                idx,
                p_offset,
                p_vaddr,
                p_filesz,
                p_memsz,
                file_end,
                vaddr_file_end,
                vaddr_mem_end,
            });
        }
        if p_type == PT_DYNAMIC {
            ensure!(
                dynamic_segment.is_none(),
                "runtime-required NemoChonk FITQ 2.0 {label} at {} has multiple ELF64 PT_DYNAMIC segments (duplicate at index {idx})",
                path.display()
            );
            ensure!(
                p_filesz >= ELF64_DYN_SIZE && p_filesz % ELF64_DYN_SIZE == 0,
                "runtime-required NemoChonk FITQ 2.0 {label} at {} has invalid ELF64 PT_DYNAMIC segment {idx} size {p_filesz} B (expected positive multiple of {ELF64_DYN_SIZE} B)",
                path.display()
            );
            ensure!(
                p_memsz >= p_filesz,
                "runtime-required NemoChonk FITQ 2.0 {label} at {} has invalid ELF64 PT_DYNAMIC segment {idx} (p_memsz={p_memsz} < p_filesz={p_filesz})",
                path.display()
            );
            let vaddr_file_end = p_vaddr.checked_add(p_filesz).with_context(|| {
                format!(
                    "runtime-required NemoChonk FITQ 2.0 {label} at {} has overflowing ELF64 PT_DYNAMIC segment {idx} virtual file bounds",
                    path.display()
                )
            })?;
            let vaddr_mem_end = p_vaddr.checked_add(p_memsz).with_context(|| {
                format!(
                    "runtime-required NemoChonk FITQ 2.0 {label} at {} has overflowing ELF64 PT_DYNAMIC segment {idx} virtual memory bounds",
                    path.display()
                )
            })?;
            dynamic_segment = Some(Elf64Segment {
                idx,
                p_offset,
                p_vaddr,
                p_filesz,
                p_memsz,
                file_end,
                vaddr_file_end,
                vaddr_mem_end,
            });
        }
    }
    ensure!(
        has_pt_load,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} is not a loadable ELF64 shared object (no nonempty PT_LOAD segment)",
        path.display()
    );
    let dyn_seg = dynamic_segment.with_context(|| {
        format!(
            "runtime-required NemoChonk FITQ 2.0 {label} at {} is not a valid ELF64 shared object (no nonempty PT_DYNAMIC segment)",
            path.display()
        )
    })?;
    let mapped = load_segments.iter().any(|load| {
        load.p_filesz > 0
            && dyn_seg.p_offset >= load.p_offset
            && dyn_seg.file_end <= load.file_end
            && dyn_seg.p_vaddr >= load.p_vaddr
            && dyn_seg.vaddr_file_end <= load.vaddr_file_end
            && (dyn_seg.p_vaddr - load.p_vaddr) == (dyn_seg.p_offset - load.p_offset)
            && dyn_seg.vaddr_mem_end <= load.vaddr_mem_end
    });
    ensure!(
        mapped,
        "runtime-required NemoChonk FITQ 2.0 {label} at {} has unmapped ELF64 PT_DYNAMIC segment {} \
         (p_offset={}, p_vaddr={:#x}, p_filesz={}, p_memsz={}) not covered by any file-backed PT_LOAD segment",
        path.display(),
        dyn_seg.idx,
        dyn_seg.p_offset,
        dyn_seg.p_vaddr,
        dyn_seg.p_filesz,
        dyn_seg.p_memsz,
    );
    Ok(())
}

/// Verify every runtime-required artifact opened by `Exl3Modules::load` and `Exl3Execution::bind`
/// inside an exported routed capacity directory (`export_dir`, alongside `v41_exl3.json`):
/// - `libcuteafd_exl3.so` (core kernel DSO, static ELF64 `ET_DYN` shared-object validation)
/// - `trellis_lut.file` (regular file matching declared positive `bytes` and `sha256`)
/// - When `direct == false` (packed routes):
///   - `route_preparation.manifest` (regular non-empty file matching declared `sha256`)
///   - sibling `libv41_exl3_routes.so` in the route manifest's parent directory (static ELF64
///     `ET_DYN` shared-object validation)
fn verify_fitq2_routed_export_artifacts(
    export_dir: &Path,
    manifest: &Value,
    expected_capacity: u32,
    expected_machine: u16,
) -> Result<()> {
    let cap = manifest
        .get("capacity")
        .and_then(Value::as_u64)
        .context("NemoChonk FITQ 2.0 routed manifest lacks capacity")?;
    ensure!(
        cap == u64::from(expected_capacity),
        "NemoChonk FITQ 2.0 routed manifest capacity={cap} differs from export directory m{expected_capacity}"
    );

    // 1. Core expert kernel shared library (`V41Exl3Kernel::load`).
    verify_elf64_shared_object(
        &export_dir.join(EXL3_CORE_LIBRARY),
        "core expert library",
        expected_machine,
    )?;

    // 2. Trellis LUT asset (`Exl3Execution::bind` reads `trellis_lut.file`, checks `bytes` + `sha256`).
    let lut = manifest
        .get("trellis_lut")
        .and_then(Value::as_object)
        .context("NemoChonk FITQ 2.0 routed manifest lacks trellis_lut asset")?;
    let lut_file = lut
        .get("file")
        .and_then(Value::as_str)
        .context("NemoChonk FITQ 2.0 routed manifest lacks trellis_lut.file")?;
    let lut_rel = validate_relative_artifact_path(lut_file, "trellis_lut.file")?;
    let lut_expected_bytes = lut
        .get("bytes")
        .and_then(Value::as_u64)
        .filter(|&b| b > 0)
        .context("NemoChonk FITQ 2.0 routed manifest lacks positive trellis_lut.bytes")?;
    let lut_expected_sha = lut
        .get("sha256")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .context("NemoChonk FITQ 2.0 routed manifest lacks trellis_lut.sha256")?;
    let lut_path = export_dir.join(lut_rel);
    let lut_actual_bytes = require_nonempty_regular_file(&lut_path, "trellis LUT asset")?;
    ensure!(
        lut_actual_bytes == lut_expected_bytes,
        "NemoChonk FITQ 2.0 trellis LUT {} size {lut_actual_bytes} B differs from manifest {lut_expected_bytes} B",
        lut_path.display()
    );
    let lut_bytes = std::fs::read(&lut_path).with_context(|| {
        format!(
            "reading NemoChonk FITQ 2.0 trellis LUT {}",
            lut_path.display()
        )
    })?;
    let lut_actual_sha = cuteafd_core::reply_ref_table::table_sha256_hex(&lut_bytes);
    ensure!(
        lut_actual_sha == lut_expected_sha,
        "NemoChonk FITQ 2.0 trellis LUT {} sha256 {lut_actual_sha} differs from manifest {lut_expected_sha}",
        lut_path.display()
    );

    // 3. Packed route manifest + route preparation library (`Exl3Modules::load_manifest`),
    //    required whenever `direct == false`.
    let direct = manifest
        .get("direct")
        .and_then(Value::as_bool)
        .context("NemoChonk FITQ 2.0 routed manifest lacks boolean direct flag")?;
    if !direct {
        let route = manifest
            .get("route_preparation")
            .and_then(Value::as_object)
            .context(
                "NemoChonk FITQ 2.0 packed routed manifest (direct=false) lacks route_preparation",
            )?;
        let route_manifest_raw = route
            .get("manifest")
            .and_then(Value::as_str)
            .context("NemoChonk FITQ 2.0 route_preparation lacks manifest path")?;
        let route_manifest_rel =
            validate_relative_artifact_path(route_manifest_raw, "route_preparation.manifest")?;
        let route_expected_sha = route
            .get("sha256")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .context("NemoChonk FITQ 2.0 route_preparation lacks sha256")?;
        let route_manifest_path = export_dir.join(route_manifest_rel);
        require_nonempty_regular_file(&route_manifest_path, "packed route manifest")?;
        let route_manifest_bytes = std::fs::read(&route_manifest_path).with_context(|| {
            format!(
                "reading NemoChonk FITQ 2.0 packed route manifest {}",
                route_manifest_path.display()
            )
        })?;
        let route_actual_sha =
            cuteafd_core::reply_ref_table::table_sha256_hex(&route_manifest_bytes);
        ensure!(
            route_actual_sha == route_expected_sha,
            "NemoChonk FITQ 2.0 packed route manifest {} sha256 {route_actual_sha} differs from manifest {route_expected_sha}",
            route_manifest_path.display()
        );
        let route_lib_path = route_manifest_path
            .parent()
            .context("NemoChonk FITQ 2.0 route_preparation.manifest has no parent directory")?
            .join(EXL3_ROUTES_LIBRARY);
        verify_elf64_shared_object(&route_lib_path, "packed route library", expected_machine)?;
    }

    Ok(())
}

type DenseGeometry = (usize, usize, usize, usize, &'static str, bool);

fn dense_geometries(
    cfg: &NemoChonkConfig,
    catalog: &Fitq2Catalog,
    gpus: usize,
    mtp: bool,
) -> Result<BTreeSet<DenseGeometry>> {
    // Collect every required rank-owned dense projection geometry across all RTX coordinator ranks.
    let head_gpu = weights::head_rank(gpus);
    let head_is_trellis = catalog.core_projections.contains_key("output");
    let mut required_dense = BTreeSet::new();
    for rank in 0..gpus {
        for (stem, proj) in &catalog.core_projections {
            let Some(p) = weights::part(cfg, &format!("{stem}.weight")) else {
                continue;
            };
            let is_mtp = p == Part::MtpCore;
            let is_head = stem == "output";
            if is_mtp && (!mtp || !catalog.has_mtp) {
                continue;
            }
            if !is_mtp && !weights::is_trunk_core(p) {
                continue;
            }
            if is_mtp && rank != head_gpu {
                continue;
            }
            let (k, n, side) = if is_mtp {
                (proj.shape[1], proj.stored_outputs, 1usize)
            } else {
                let Some(sh) =
                    weights::share_for_compact(cfg, p, gpus, catalog.core_mode, head_is_trellis)
                else {
                    continue;
                };
                match sh {
                    Share::Whole(owner) if owner != rank => continue,
                    Share::Whole(_) | Share::Replicated => {
                        (proj.shape[1], proj.stored_outputs, 1usize)
                    }
                    Share::Split => {
                        let wl = core::weight_layout(proj, rank, gpus)?;
                        let side = if wl.side == TrellisSide::Input { 2 } else { 1 };
                        (wl.shape[1], wl.shape[0], side)
                    }
                }
            };
            let width = proj.width();
            let book = proj.codebook.native_name(proj.bits);
            required_dense.insert((k, n, side, width, book, is_head));
        }
    }

    Ok(required_dense)
}

impl Fitq2Catalog {
    /// Resolve before sizing, for both the planner and a directly started server.
    /// Each automatic part can fall back independently. Once any of its programs
    /// exists, the normal bank verifier must accept the complete set for this launch.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_decode(
        &self,
        cfg: &NemoChonkConfig,
        input: &cuteafd_loader_plan::plan::PlanInput,
        request: fitq_decode::Request,
        manifest_path: Option<&Path>,
        gpus: usize,
        sparks: usize,
        rows: usize,
        mtp: bool,
    ) -> Result<fitq_decode::Decision> {
        use fitq_decode::{Decode, NoInt8, Policy, Request};
        let active_draft = mtp && self.has_mtp && self.mtp_routed_is_fitq2;
        let draft = active_draft.then(|| self.routed_manifest.draft_decoder_tiers());
        let check = |decode: Decode| {
            crate::placement::families::nemochonk::check_fitq2_decode(
                decode.into(), &input.checkpoint().snapshot, &self.routed_backend(),
                true, Some(self.a8_block), rows, sparks,
            )
        };
        // Explicit choices have no fallback, even in an inventory-only check.
        check(request.opt_in())?;
        let bank = || -> Result<&Path> {
            self.a8_block.require_a8().map_err(|e| NoInt8(e.to_string()))?;
            ensure!((1..=fitq_decode::STRIPED_MAX_ROWS).contains(&rows),
                NoInt8(format!("unsupported DECODE_ROWS={rows}")));
            manifest_path.ok_or_else(|| NoInt8("no installed PROGRAMS.json".into()).into())
        };
        let (core, core_reason) = Request { routed: fitq_prefill::Mode::Exact, ..request }.resolve(|d| {
            if d.core == Policy::Int8 && request.core == fitq_prefill::Mode::Auto {
                let path = bank()?;
                check_stack_signs(cfg, &self.core_sign_in, |stem| self.core_projections.get(stem).map(|p| p.bits))?;
                self.check_dense_decode_bank(cfg, input.manifest(path)?.as_ref(), gpus, rows, mtp)?;
            }
            Ok(d.core)
        })?;
        let (routed, routed_reason) = Request { core: fitq_prefill::Mode::Exact, ..request }.resolve(|d| {
            if d.routed == Policy::Int8 && request.routed == fitq_prefill::Mode::Auto {
                let path = bank()?;
                check(d)?;
                self.check_routed_decode_bank(cfg, path, gpus, sparks, draft)?;
            }
            Ok(d.routed)
        })?;
        let why_exact = match (core_reason, routed_reason) {
            (Some(a), Some(b)) if a != b => Some(format!("{a}, and for the experts, {b}")),
            (a, b) => a.or(b),
        };
        Ok(fitq_decode::Decision { decode: Decode { core, routed }, why_exact })
    }

    /// Resolve `EXL3_PREFILL` before sizing, for the planner and a directly started server, after
    /// [`Self::resolve_decode`]. The request this returns is the one every later check takes: its routed part names
    /// INT8 or 16 bits, on the cards and on Sparks alike, and its dense core independently selects INT8
    /// for compatible activation blocks unless explicitly set to 16 bits.
    /// `auto` runs INT8 where the installed bank holds the `m<capacity>-a8` programs of this launch (`rows`: the
    /// most rows one expert batch has): in the cards' layout, and in the Sparks' when this build holds them. A
    /// separate SM121 build checks the sealed mode on each worker. A layout with only some of the programs is
    /// refused. Without an installed bank routed `auto` stays at 16 bits and an explicit `int8` is taken as asked.
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_prefill(
        &self,
        cfg: &NemoChonkConfig,
        request: fitq_prefill::Request,
        manifest_path: Option<&Path>,
        gpus: usize,
        sparks: usize,
        rows: usize,
        decode: fitq_decode::Decode,
    ) -> Result<fitq_prefill::Request> {
        use cuteafd_loader_plan::plan::fitq_bank::{bank_ships_a8, package_root_beside};
        use fitq_prefill::{Mode, Policy, Request};
        let asked = |request| {
            crate::placement::families::nemochonk::check_fitq2_prefill(request, &self.routed_backend(), Some(self.a8_block))
        };
        // Explicit choices are checked as asked: the activation blocks, and the dense core.
        asked(request)?;
        let request = request.for_a8_block(self.a8_block)?;
        let programs = RoutedPrograms { prefill: Policy::Int8, decode: decode.routed, c6_decode: false };
        let geometry = crate::placement::families::nemochonk::geometry(cfg);
        let capacities = programs.capacities(cuteafd_core::Exl3RowPolicy::for_geometry(geometry), rows.max(1))?;
        let policy = match manifest_path {
            // A launch that binds no prefill capacity needs no program.
            Some(path) if request.routed() != Request::Exact && capacities.iter().any(|&c| Policy::Int8.routed_a8(c)) => {
                let family = crate::plan::families::nemochonk::exl3_package_family(cfg)
                    .context("unknown NemoChonk routed geometry")?;
                let trunk = package_root_beside(
                    path,
                    &Exl3Codebook::FitqF32.package_name(family, self.routed_manifest.decoder_tiers()),
                )?;
                // The Sparks' layouts count where this build holds them.
                let local = sparks > 0 && trunk.try_exists()? && pkg_root_has_spark_layouts(&trunk, sparks)?;
                let layouts: Vec<PathBuf> = std::iter::once(format!("rtx-tp{gpus}"))
                    .chain((0..if local { sparks } else { 0 }).map(|rank| format!("tp{sparks}-rank{rank}")))
                    .map(|layout| trunk.join(layout))
                    .collect();
                let ships_a8 = if self.has_ragged_trunk_layers() {
                    let modes = self.trunk_ragged_modes(cfg, cfg.moe_blocks().len());
                    let mut a8_progs = cuteafd_loader_placement::plan::fitq_programs::Int8Programs::default();
                    for dir in &layouts {
                        for &ragged in &modes {
                            for &c in capacities.iter().filter(|&&c| c > fitq_prefill::ROUTED_DECODE_ROWS) {
                                let p = dir.join(programs.export_for(c, ragged)).join("v41_exl3.json");
                                if p.try_exists().with_context(|| p.display().to_string())? {
                                    a8_progs.found();
                                } else {
                                    a8_progs.missing(p.display().to_string());
                                }
                            }
                        }
                    }
                    a8_progs.prefill()?
                } else {
                    bank_ships_a8(request, layouts.into_iter(), &capacities)?
                };
                request.routed_for_spark_slots(ships_a8)?
            }
            _ => asked(request)?,
        };
        let mode = |p| if p == Policy::Int8 { Mode::Int8 } else { Mode::Exact };
        Ok(Request::of(mode(request.fitq_core()), mode(policy)))
    }

    fn check_dense_decode_bank(
        &self,
        cfg: &NemoChonkConfig,
        manifest: &Value,
        gpus: usize,
        rows: usize,
        mtp: bool,
    ) -> Result<()> {
        let family = &manifest["families"]["dense_trellis_k6"];
        if family["abi_version"].as_u64() == Some(1) {
            for (k, n, side, width, book, head) in dense_geometries(cfg, self, gpus, mtp)? {
                if head { continue; }
                match DenseTrellisPolicy::from_geometry_metadata(family, k, n, side, width, book) {
                    Ok(policy) if policy.a8_decode.is_some() => return Ok(()),
                    Ok(_) | Err(DenseTrellisError::MissingGeometry { .. }) => continue,
                    Err(err) => return Err(err.into()),
                }
            }
        }
        // A lone GDP stack also counts as a partial build. Never hide it with a fallback.
        let stacks = gdp_stacks(cfg, gpus, |stem| self.core_projections.get(stem).map(|p| p.bits))?;
        for key in stacks.into_values() {
            if package_a8_stack(manifest, &key, rows.min(FITQ_A8_DECODE_MAX_ROWS))?.is_some() {
                return Ok(());
            }
        }
        Err(fitq_decode::NoInt8("no NemoChonk dense INT8 decode programs".into()).into())
    }

    fn check_routed_decode_bank(
        &self,
        cfg: &NemoChonkConfig,
        manifest: &Path,
        gpus: usize,
        sparks: usize,
        draft: Option<&[usize]>,
    ) -> Result<()> {
        use cuteafd_loader_placement::plan::fitq_programs::Int8Programs;
        use cuteafd_loader_plan::plan::fitq_bank::{bank_a8_decode, package_root_beside};
        let family = crate::plan::families::nemochonk::exl3_package_family(cfg)
            .context("unknown NemoChonk routed geometry")?;
        let root = |tiers| package_root_beside(manifest, &Exl3Codebook::FitqF32.package_name(family, tiers));
        let trunk = root(self.routed_manifest.decoder_tiers())?;
        let rtx_layout = trunk.join(format!("rtx-tp{gpus}"));
        if self.has_ragged_trunk_layers() || (draft.is_some() && self.mtp_is_ragged) {
            // Resolve before placement. Both device types can own either active trunk mode.
            let modes = self.trunk_ragged_modes(cfg, cfg.moe_blocks().len());
            let mut required: Vec<(PathBuf, bool)> = modes
                .iter()
                .map(|&ragged| (rtx_layout.clone(), ragged))
                .collect();
            if let Some(tiers) = draft {
                required.push((root(tiers)?.join("rtx-tp1"), self.mtp_is_ragged));
            }
            // A separate SM121 build verifies the sealed policy on each remote worker.
            if sparks > 0 && trunk.try_exists()? && pkg_root_has_spark_layouts(&trunk, sparks)? {
                for rank in 0..sparks {
                    let layout = trunk.join(format!("tp{sparks}-rank{rank}"));
                    required.extend(modes.iter().map(|&ragged| (layout.clone(), ragged)));
                }
            }
            if required.is_empty() {
                return Err(fitq_decode::NoInt8("no NemoChonk routed INT8 decode programs".into()).into());
            }
            let mut checked = Vec::with_capacity(required.len());
            for (layout, ragged) in required {
                let mut progs = Int8Programs::default();
                let suffix = if ragged { "-a8-decode-ragged" } else { "-a8-decode" };
                for cap in fitq_decode::ROUTED_CAPACITIES {
                    let path = layout.join(format!("m{cap}{suffix}/v41_exl3.json"));
                    if path.try_exists().with_context(|| path.display().to_string())? {
                        progs.found();
                    } else {
                        progs.missing(path.display().to_string());
                    }
                }
                checked.push(progs);
            }
            // Fail closed first if any active mode has a partial INT8 decode set.
            for progs in &checked {
                if progs.has_any() {
                    progs.decode("nemochonk")?;
                }
            }
            // Otherwise return NoInt8 if any active mode lacks INT8 decode programs completely,
            // never falling through to uniform-only `bank_a8_decode` when `-ragged` is required.
            for progs in &checked {
                progs.decode("nemochonk")?;
            }
            return Ok(());
        }
        let mut layouts = vec![rtx_layout];
        if let Some(tiers) = draft {
            layouts.push(root(tiers)?.join("rtx-tp1"));
        }
        // A separate SM121 build verifies the sealed policy on each remote worker.
        if sparks > 0 && trunk.try_exists()? && pkg_root_has_spark_layouts(&trunk, sparks)? {
            layouts.extend((0..sparks).map(|rank| trunk.join(format!("tp{sparks}-rank{rank}"))));
        }
        for layout in layouts {
            if bank_a8_decode(&layout, &fitq_decode::ROUTED_CAPACITIES)?.has_any() {
                return Ok(());
            }
        }
        Err(fitq_decode::NoInt8("no NemoChonk routed INT8 decode programs".into()).into())
    }
}

/// Verify fail-closed that `req.manifest_path` (`PROGRAMS.json`) and adjacent routed packages
/// provide verified FITQ 2.0 C5/C6 AOT binaries (`fitq_abi == 1`, all rank-owned dense
/// native FITQ row policies + programs, and all required RTX / MTP / Spark
/// ungated `clamped_relu2` `v41_exl3.json` manifests plus runtime-required `libcuteafd_exl3.so`,
/// trellis LUT, and packed route library/manifest artifacts). Refuses missing or pre-C5/C6
/// MC-FITQ (`fitq_abi == 2` or omitted) program banks cleanly.
pub fn verify_fitq2_program_bank(
    cfg: &NemoChonkConfig,
    catalog: &Fitq2Catalog,
    req: &Fitq2ProgramBankRequest<'_>,
) -> Result<Fitq2ProgramBankReport> {
    verify_fitq2_program_bank_with_partial(cfg, catalog, req, None)
}

/// Include the pinned prefix and every program family eligible for partial residency.
pub(crate) fn cache_program_modes(
    cfg: &NemoChonkConfig,
    catalog: &Fitq2Catalog,
    pinned: usize,
    partial: bool,
    page_compact: bool,
) -> Vec<bool> {
    if partial && page_compact {
        return catalog.trunk_ragged_modes(cfg, cfg.moe_blocks().len());
    }
    let mut modes = catalog.trunk_ragged_modes(cfg, pinned);
    if partial && !modes.contains(&false) {
        modes.insert(0, false);
    }
    modes
}

/// [`verify_fitq2_program_bank`] with an optional partial-expert-cache RTX row bound (`#1574`):
/// when `req.onboard_layers == 0` and `rtx_partial_rows` is `Some(decode_rows)`, GPU 0 still
/// mounts partial routed experts on decode/verify, so `rtx-tp1` is verified up to `decode_rows`.
pub fn verify_fitq2_program_bank_with_partial(
    cfg: &NemoChonkConfig,
    catalog: &Fitq2Catalog,
    req: &Fitq2ProgramBankRequest<'_>,
    rtx_partial_rows: Option<usize>,
) -> Result<Fitq2ProgramBankReport> {
    ensure!(
        matches!(req.rtx_gpus, 1 | 2),
        "NemoChonk FITQ 2.0 program bank requires 1 or 2 RTX GPUs (got {})",
        req.rtx_gpus
    );
    let policy = crate::placement::families::nemochonk::check_fitq2_prefill(
        req.fitq_prefill,
        &catalog.routed_backend(),
        Some(catalog.a8_block),
    )?;
    let decode = crate::placement::families::nemochonk::check_fitq2_decode(
        req.fitq_decode.into(),
        Path::new("nemochonk"),
        &catalog.routed_backend(),
        true,
        Some(catalog.a8_block),
        req.decode_rows,
        req.sparks,
    )?;
    let programs = RoutedPrograms {
        prefill: policy,
        decode: decode.routed,
        c6_decode: false,
    };
    ensure!(
        req.manifest_path.is_file(),
        "NemoChonk FITQ 2.0 requires a verified C5/C6 PROGRAMS.json program bank (missing {})",
        req.manifest_path.display()
    );
    let manifest: Value = read_json_file(req.manifest_path).with_context(|| {
        format!(
            "reading NemoChonk FITQ 2.0 program bank {}",
            req.manifest_path.display()
        )
    })?;

    // 1. Verify dense_trellis_k6 family metadata enforces FP32 row scales (`fitq_abi == 1`).
    validate_fitq_abi(&manifest).map_err(|err| {
        anyhow::anyhow!(
            "NemoChonk FITQ 2.0 requires C5/C6 FP32 dense program bank \
             (families.dense_trellis_k6.fitq_abi == 1): {err}"
        )
    })?;
    let dense_family = manifest
        .pointer("/families/dense_trellis_k6")
        .context("PROGRAMS.json lacks families.dense_trellis_k6 metadata")?;
    ensure!(
        dense_family.get("abi_version").and_then(Value::as_u64) == Some(1),
        "PROGRAMS.json families.dense_trellis_k6 requires abi_version == 1"
    );
    let row_policies = dense_family
        .get("row_policies")
        .and_then(Value::as_array)
        .context("PROGRAMS.json families.dense_trellis_k6 lacks row_policies array")?;
    let programs_arr = manifest
        .get("programs")
        .and_then(Value::as_array)
        .context("PROGRAMS.json lacks programs array")?;
    let mut programs_by_name = BTreeMap::<&str, &Value>::new();
    for entry in programs_arr {
        let name = entry
            .get("name")
            .and_then(Value::as_str)
            .context("PROGRAMS.json program entry lacks name")?;
        ensure!(
            programs_by_name.insert(name, entry).is_none(),
            "PROGRAMS.json contains duplicate program {name:?}"
        );
    }

    let required_dense = dense_geometries(cfg, catalog, req.rtx_gpus, req.mtp)?;
    let prefill = crate::placement::families::nemochonk::dense_a8_prefill(
        req.fitq_prefill, Some(catalog.a8_block),
    );
    // The bundled MTP only drafts. It can own geometries absent from the target.
    let trunk = prefill.then(|| dense_geometries(cfg, catalog, req.rtx_gpus, false)).transpose()?;
    let mut verified_dense_programs = BTreeSet::<String>::new();
    for &(k, n, side, width, book, is_head) in &required_dense {
        let mut matches = row_policies.iter().filter(|row| {
            row["input_features"].as_u64() == Some(k as u64)
                && row["output_features"].as_u64() == Some(n as u64)
                && row["sharded_side"].as_u64() == Some(side as u64)
                && row["codebook"].as_str() == Some(book)
                && row.get("bits").map_or(Some(6), Value::as_u64) == Some(width as u64)
        });
        let selected = matches.next().with_context(|| {
            let hint = dense_codes_hint(dense_family, catalog.core_projections.iter()
                .filter(|(stem, _)| req.mtp || !core::is_mtp_projection(stem))
                .map(|(_, p)| p.bits)).map(|s| format!(". {s}")).unwrap_or_default();
            format!(
                "PROGRAMS.json lacks NemoChonk FITQ 2.0 dense row_policy for \
                 [N={n}, K={k}], side={side}, K{width}, codebook={book}{hint}"
            )
        })?;
        ensure!(
            matches.next().is_none(),
            "PROGRAMS.json has duplicate dense row_policy for [N={n}, K={k}], side={side}, K{width}, {book}"
        );
        let parsed = DenseTrellisPolicy::parse(selected).map_err(|err| {
            anyhow::anyhow!(
                "invalid NemoChonk FITQ 2.0 dense row_policy for [N={n}, K={k}], side={side}, {book}: {err}"
            )
        })?;
        let native_name = format!("dense_trellis_k6_{}", parsed.native);
        let input_name = format!("dense_trellis_k6_{}", parsed.native_input);
        let output_name = format!("dense_trellis_k6_{}", parsed.output_program);
        for req_name in [&input_name, &native_name, &output_name] {
            ensure!(
                programs_by_name.contains_key(req_name.as_str()),
                "PROGRAMS.json lacks NemoChonk FITQ 2.0 dense program {req_name}"
            );
            verified_dense_programs.insert(req_name.clone());
        }
        let native_spec = programs_by_name[native_name.as_str()];
        let native_abi = native_spec.pointer("/geometry/fitq_abi").and_then(Value::as_u64);
        ensure!(
            native_abi == Some(1),
            "NemoChonk FITQ 2.0 dense program {native_name} has geometry.fitq_abi={native_abi:?}; \
             expected ABI 1 (FP32 s_row), refusing pre-C5/C6 MC-FITQ program bank"
        );
        let input_spec = programs_by_name[input_name.as_str()];
        cuteafd_ffi::dense_trellis::validate_input_k_order(&input_spec["geometry"], book, width)
            .map_err(|err| {
                anyhow::anyhow!(
                    "NemoChonk FITQ 2.0 dense input program {input_name} has invalid k_order for {book}: {err}"
                )
            })?;
        let dtype = if is_head {
            TrellisDType::F32
        } else {
            TrellisDType::Bf16
        };
        if let Some(fused) = parsed.fused_program_for(dtype) {
            let fused_name = format!("dense_trellis_k6_{fused}");
            let fused_spec = programs_by_name.get(fused_name.as_str()).with_context(|| {
                format!("PROGRAMS.json lacks NemoChonk FITQ 2.0 fused dense program {fused_name}")
            })?;
            let fused_abi = fused_spec.pointer("/geometry/fitq_abi").and_then(Value::as_u64);
            ensure!(
                fused_abi == Some(1),
                "NemoChonk FITQ 2.0 fused program {fused_name} has geometry.fitq_abi={fused_abi:?}; \
                 expected ABI 1 (FP32 s_row), refusing pre-C5/C6 MC-FITQ program bank"
            );
            verified_dense_programs.insert(fused_name);
        }
        if !is_head && trunk.as_ref().is_some_and(|set| set.contains(&(k, n, side, width, book, false))) {
            let bundle = cuteafd_ffi::dense_trellis::validate_package_a8(
                &manifest, k, n, side, width, book, super::workspace::A8_PREFILL_ROWS,
            )?.with_context(|| format!("missing NemoChonk dense INT8 prefill K{k} N{n} {book}. Rebuild with dense A8 programs or set EXL3_PREFILL=core:exact"))?;
            verified_dense_programs.extend(bundle.programs);
        }
        if decode.core == fitq_decode::Policy::Int8 && !is_head {
            let bundle = validate_package_a8_decode_striped(
                &manifest,
                k,
                n,
                side,
                width,
                book,
                req.decode_rows,
            )
            .map_err(|err| {
                anyhow::anyhow!(
                    "PROGRAMS.json has invalid NemoChonk FITQ 2.0 dense INT8 decode programs for \
                     [N={n}, K={k}], side={side}, K{width}, {book} (rows={}): {err}",
                    req.decode_rows
                )
            })?
            .with_context(|| {
                format!(
                    "PROGRAMS.json lacks NemoChonk FITQ 2.0 dense INT8 decode programs for \
                     [N={n}, K={k}], side={side}, K{width}, {book} (rows={}); \
                     build with nemochonk, nemochonk_nano, or nemochonk_flash in \
                     CUTEAFD_FITQ_A8_DECODE or set EXL3_DECODE=exact",
                    req.decode_rows
                )
            })?;
            verified_dense_programs.extend(bundle.programs);
        }
    }
    if decode.core == fitq_decode::Policy::Int8 {
        check_stack_signs(cfg, &catalog.core_sign_in, |stem| catalog.core_projections.get(stem).map(|p| p.bits))?;
        let stacks = gdp_stacks(cfg, req.rtx_gpus, |stem| catalog.core_projections.get(stem).map(|p| p.bits))?;
        for stack_key in stacks.into_values() {
            let book = stack_key.codebook();
            let stack_rows = req.decode_rows.min(FITQ_A8_DECODE_MAX_ROWS);
            let bundle = package_a8_stack(&manifest, &stack_key, stack_rows)
                .map_err(|err| {
                    anyhow::anyhow!(
                        "PROGRAMS.json has invalid NemoChonk FITQ 2.0 stacked GDP INT8 decode \
                         record for K{} N{:?} ({book}): {err}",
                        stack_key.input(),
                        stack_key.widths()
                    )
                })?
                .with_context(|| {
                    format!(
                        "PROGRAMS.json lacks NemoChonk FITQ 2.0 stacked GDP INT8 decode programs \
                         for K{} N{:?} ({book}); build with nemochonk, nemochonk_nano, or \
                         nemochonk_flash in CUTEAFD_FITQ_A8_DECODE or set EXL3_DECODE=exact",
                        stack_key.input(),
                        stack_key.widths()
                    )
                })?;
            verified_dense_programs.extend(bundle.programs);
        }
    }

    // 2. Verify ungated `clamped_relu2` routed FITQ 2.0 packages beside `PROGRAMS.json`.
    let family = crate::plan::families::nemochonk::exl3_package_family(cfg).with_context(|| {
        format!(
            "NemoChonk FITQ 2.0 verified AOT bank requires Nano or Flash geometry \
             (dim={}, latent={}, inter={})",
            cfg.dim, cfg.moe.expert_latent_dim, cfg.moe.expert_hidden_dim
        )
    })?;
    let root = req.manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let geom = crate::placement::families::nemochonk::geometry(cfg);
    let row_policy = cuteafd_core::Exl3RowPolicy::for_geometry(geom);
    let trunk_tiers = catalog.routed_manifest.decoder_tiers();
    let trunk_pkg = Exl3Codebook::FitqF32.package_name(family, trunk_tiers);
    let trunk_pkg_dir = resolve_exl3_package_dir(root, &trunk_pkg);

    let mut rtx_routed_manifests_verified = 0usize;
    let mut rtx_tile_order: Option<ExpertTileOrder> = None;
    let rtx_verify_rows = if req.onboard_layers > 0 {
        Some(
            usize::try_from(req.prefill_rows)
                .context("NemoChonk prefill_rows overflow")?
                .max(req.decode_rows),
        )
    } else {
        rtx_partial_rows
    };
    if let Some(max_rows) = rtx_verify_rows {
        let host_machine = host_elf_machine()?;
        ensure!(
            cfg.moe.expert_hidden_dim % req.rtx_gpus == 0,
            "NemoChonk expert_hidden_dim {} does not divide {} RTX GPUs",
            cfg.moe.expert_hidden_dim,
            req.rtx_gpus
        );
        let expected_inter = cfg.moe.expert_hidden_dim / req.rtx_gpus;
        let layout_dir = trunk_pkg_dir.join(format!("rtx-tp{}", req.rtx_gpus));
        let active_modes = cache_program_modes(
            cfg, catalog, req.onboard_layers, rtx_partial_rows.is_some(), pages_compact(programs.decode, programs.prefill),
        );
        for ragged in active_modes {
            for cap in programs.capacities(row_policy, max_rows)? {
                let export_name = programs.export_for(cap, ragged);
                let export_dir = layout_dir.join(&export_name);
                let path = export_dir.join("v41_exl3.json");
                let doc: Value = read_json_file(&path).with_context(|| {
                    if ragged {
                        format!(
                            "missing NemoChonk FITQ 2.0 ragged RTX routed AOT manifest {} \
                             (rebuild with CUTEAFD_FITQ_RAGGED=nemochonk_flash / --fitq-ragged)",
                            path.display()
                        )
                    } else {
                        format!(
                            "missing NemoChonk FITQ 2.0 RTX routed AOT manifest {}",
                            path.display()
                        )
                    }
                })?;
                verify_fitq2_routed_manifest_with_experts_ragged(
                    &doc,
                    cfg,
                    trunk_tiers,
                    Some(expected_inter),
                    cfg.moe.num_experts,
                    Some([12, 0]),
                    Some(catalog.a8_block),
                    req.fitq_prefill,
                    decode,
                    Some(cap),
                    ragged,
                )
                .with_context(|| format!("verifying {}", path.display()))?;
                let order = parse_fitq2_routed_layout(&doc)
                    .with_context(|| format!("verifying Option-C layout {}", path.display()))?;
                merge_consistent_tile_order(&mut rtx_tile_order, order, &path, "RTX routed export")?;
                verify_fitq2_routed_export_artifacts(&export_dir, &doc, cap, host_machine)
                    .with_context(|| format!("verifying RTX routed export {}", export_dir.display()))?;
                rtx_routed_manifests_verified += 1;
            }
        }
    }

    let mut mtp_routed_manifests_verified = 0usize;
    let mut mtp_tile_order: Option<ExpertTileOrder> = None;
    if req.mtp && catalog.has_mtp && catalog.mtp_routed_is_fitq2 {
        let host_machine = host_elf_machine()?;
        let draft_tiers = catalog.routed_manifest.draft_decoder_tiers();
        let draft_pkg = Exl3Codebook::FitqF32.package_name(family, draft_tiers);
        let layout_dir = resolve_exl3_package_dir(root, &draft_pkg).join("rtx-tp1");
        let mtp_ragged = catalog.mtp_is_ragged;
        for cap in programs.capacities(row_policy, req.decode_rows)? {
            let export_dir = layout_dir.join(programs.export_for(cap, mtp_ragged));
            let path = export_dir.join("v41_exl3.json");
            let doc: Value = read_json_file(&path).with_context(|| {
                format!(
                    "missing NemoChonk FITQ 2.0 MTP routed AOT manifest {}",
                    path.display()
                )
            })?;
            verify_fitq2_routed_manifest_with_experts_ragged(
                &doc,
                cfg,
                draft_tiers,
                Some(cfg.moe.expert_hidden_dim),
                cfg.moe.num_experts,
                Some([12, 0]),
                Some(catalog.a8_block),
                req.fitq_prefill,
                decode,
                Some(cap),
                mtp_ragged,
            )
            .with_context(|| format!("verifying {}", path.display()))?;
            let order = parse_fitq2_routed_layout(&doc)
                .with_context(|| format!("verifying Option-C layout {}", path.display()))?;
            merge_consistent_tile_order(&mut mtp_tile_order, order, &path, "MTP routed export")?;
            verify_fitq2_routed_export_artifacts(&export_dir, &doc, cap, host_machine)
                .with_context(|| format!("verifying MTP routed export {}", export_dir.display()))?;
            mtp_routed_manifests_verified += 1;
        }
    }

    let mut spark_routed_manifests_verified = 0usize;
    let mut spark_bank_verified_locally = false;
    let mut spark_tile_order: Option<ExpertTileOrder> = None;
    let moe_blocks = cfg.moe_blocks();
    let moe_layers = moe_blocks.len();
    if req.sparks > 0 && req.onboard_layers < moe_layers {
        let spark_modes: BTreeSet<_> = moe_blocks[req.onboard_layers..]
            .iter()
            .map(|&b| catalog.sublayer_is_ragged(cfg.blocks[b].mixer_sublayer))
            .collect();
        let split = cuteafd_core::tp_units::fitq_spark_split(req.sparks, cfg.moe.expert_hidden_dim)
            .map_err(|_| anyhow::anyhow!(
                "NemoChonk FITQ 2.0 supports 1..=8 Sparks, got {}",
                req.sparks
            ))?;
        let expected_inter = split.width;
        let compiled_experts =
            cuteafd_core::tp_units::fitq_ep_compiled_experts(cfg.moe.num_experts, split.ep)
                .map_err(|_| anyhow::anyhow!("invalid NemoChonk FITQ 2.0 EP world {}", split.ep))?;
        let executions = crate::placement::families::nemochonk::spark_executions_for(
            cfg,
            &catalog.routed_backend(),
            req.decode_rows as u64,
            req.prefill_rows,
            req.prefill_waves,
            programs.decode,
        )?;
        let caps = programs.capacities(row_policy, executions.capacity() as usize)?;
        ensure!(
            trunk_pkg_dir.is_dir(),
            "missing NemoChonk FITQ 2.0 routed package directory {}",
            trunk_pkg_dir.display()
        );
        if pkg_root_has_spark_layouts(&trunk_pkg_dir, req.sparks)? {
            for rank in 0..req.sparks {
                let layout_dir = trunk_pkg_dir.join(format!("tp{}-rank{rank}", req.sparks));
                for &ragged in &spark_modes {
                    for &cap in &caps {
                        let export_dir = layout_dir.join(programs.export_for(cap, ragged));
                        let path = export_dir.join("v41_exl3.json");
                        let doc: Value = read_json_file(&path).with_context(|| {
                            format!(
                                "missing NemoChonk FITQ 2.0 Spark routed AOT manifest {}",
                                path.display()
                            )
                        })?;
                        verify_fitq2_routed_manifest_with_experts_ragged(
                            &doc,
                            cfg,
                            trunk_tiers,
                            Some(expected_inter),
                            compiled_experts,
                            Some([12, 1]),
                            Some(catalog.a8_block),
                            req.fitq_prefill,
                            decode,
                            Some(cap),
                            ragged,
                        )
                        .with_context(|| format!("verifying {}", path.display()))?;
                        let order = parse_fitq2_routed_layout(&doc)
                            .with_context(|| format!("verifying Option-C layout {}", path.display()))?;
                        merge_consistent_tile_order(
                            &mut spark_tile_order,
                            order,
                            &path,
                            "Spark routed export",
                        )?;
                        verify_fitq2_routed_export_artifacts(&export_dir, &doc, cap, EM_AARCH64)
                            .with_context(|| {
                                format!("verifying Spark routed export {}", export_dir.display())
                            })?;
                        spark_routed_manifests_verified += 1;
                    }
                }
            }
            spark_bank_verified_locally = true;
        } else if rtx_verify_rows.is_none() {
            let host_machine = host_elf_machine()?;
            ensure!(
                cfg.moe.expert_hidden_dim % req.rtx_gpus == 0,
                "NemoChonk expert_hidden_dim {} does not divide {} RTX GPUs",
                cfg.moe.expert_hidden_dim,
                req.rtx_gpus
            );
            let rtx_inter = cfg.moe.expert_hidden_dim / req.rtx_gpus;
            let max_rows = usize::try_from(req.prefill_rows)
                .context("NemoChonk prefill_rows overflow")?
                .max(req.decode_rows);
            let layout_dir = trunk_pkg_dir.join(format!("rtx-tp{}", req.rtx_gpus));
            for cap in programs.capacities(row_policy, max_rows)? {
                let export_dir = layout_dir.join(programs.export(cap));
                let path = export_dir.join("v41_exl3.json");
                let doc: Value = read_json_file(&path).with_context(|| {
                    format!(
                        "missing NemoChonk FITQ 2.0 coordinator RTX routed AOT manifest {}",
                        path.display()
                    )
                })?;
                verify_fitq2_routed_manifest_for(
                    &doc,
                    cfg,
                    trunk_tiers,
                    Some(rtx_inter),
                    Some([12, 0]),
                    Some(catalog.a8_block),
                    req.fitq_prefill,
                    decode,
                    Some(cap),
                )
                .with_context(|| format!("verifying {}", path.display()))?;
                let order = parse_fitq2_routed_layout(&doc)
                    .with_context(|| format!("verifying Option-C layout {}", path.display()))?;
                merge_consistent_tile_order(
                    &mut rtx_tile_order,
                    order,
                    &path,
                    "RTX routed export",
                )?;
                verify_fitq2_routed_export_artifacts(&export_dir, &doc, cap, host_machine)
                    .with_context(|| {
                        format!("verifying coordinator RTX routed export {}", export_dir.display())
                    })?;
                rtx_routed_manifests_verified += 1;
            }
        }
    }

    Ok(Fitq2ProgramBankReport {
        dense_policies_verified: required_dense.len(),
        dense_programs_verified: verified_dense_programs.len(),
        rtx_routed_manifests_verified,
        mtp_routed_manifests_verified,
        spark_routed_manifests_verified,
        spark_bank_verified_locally,
        rtx_tile_order,
        mtp_tile_order,
        spark_tile_order,
    })
}
