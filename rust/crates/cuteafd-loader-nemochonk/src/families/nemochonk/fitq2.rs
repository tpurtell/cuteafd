//! NemoChonk native FITQ 2.0 catalog, core/routed contract verification, and exact
//! residency/arena sizing (`#993`, `#1030`, `DESIGN.md`).
//!
//! Native FITQ 2.0 contracts enforced fail-closed here:
//! - Standalone `config.json` with `quantization_config.quant_method == "fitq"`,
//!   `tile_order == "input_major"`, `manifest == "fitq_manifest.json"`, and NO MC views
//!   (`CORE_VIEW` other than default `original` is refused).
//! - Single uniform quantized core across the NemoChonk compact keep-list (`fq6` default
//!   or `plain8`), zero BF16 dequant fallback, zero mixed core codes.
//! - Ungated `clamped_relu2` routed experts (`layers.{sub}.experts.{e}.{w1,w2}.weight`)
//!   covering `fq2p5+fq3p5`, flat codes, and every supported `FITQ_ROUTED_PAIRS` decoder
//!   pair with FP32 `s_row` (`Exl3Codebook::FitqF32`), zero BF16/MXFP4 fallback.
//! - Strict `rot_in = rot_out = 128` (`FITQ2_ROTATION_WIDTH = 128`; no wide 256/512
//!   rotation per C11 `#1033`) and `U32` sign bitsets validated on every linear record.
//! - Optional `cuteafd.json` `reply_ref` keyed strictly by trunk decoder `block_idx`
//!   (`0..cfg.blocks.len()`, excluding MTP, rejecting consolidated sublayer indices; `#31478`).
//! - Three-state `a8_block_size` (`Default`, `WholeToken`, `Block(n)`) exposed for `#31367`
//!   Spark A16 auto / forced-A8 refusal.
use std::collections::{BTreeMap, BTreeSet};

use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{DType, ExpertActivation};
use cuteafd_loader_io::{
    formats::{
        exl3_storage::{
            core_width, tile_bytes, trellis_bytes, Exl3Codebook, Exl3StorageSource, FITQ_Q4K6,
        },
        fitq2::{self as io_fitq2, A8Block, Kind, Manifest, Record},
    },
    RoutedExpertShape, SafetensorsTensorMetadata,
};
use cuteafd_loader_placement::{
    families::deepseek_v41::v41_exl3::{
        decoder_family, V41Exl3Manifest, V41Exl3Naming, V41Exl3Projection, V41Exl3ProjectionKind,
    },
    formats::trellis_core::{CoreProjection, CoreSplit},
    media::still_tower::{StillTowerInventory, StillTowerKind},
    plan::checkpoint::{Checkpoint, CheckpointView, CoreView},
    serving_capacity::WeightArenaLayout,
};
use serde_json::Value;

use super::{
    config::{is_nemochonk_fitq2_config, BlockFfn, BlockMixer, CoreNumericsMode, NemoChonkConfig},
    core,
    reply_ref::{self, NemoChonkReplyRefLayer},
    weights::{MtpExpertBackend, RoutedBackend},
};

/// Mandatory Hadamard rotation width for every matrix in FITQ 2.0 (`rot_in = rot_out = 128`, C11 `#1033`).
pub const FITQ2_ROTATION_WIDTH: usize = 128;

/// Supported FITQ 2.0 dense core code markers (`fq6` = `1046` default, `plain8` = `8`).
pub const FITQ2_CORE_MARKERS: &[u32] = &[FITQ_Q4K6 as u32, 8];

/// Whether `checkpoint` represents a native FITQ 2.0 NemoChonk checkpoint.
pub fn is_fitq2_checkpoint(checkpoint: &Checkpoint) -> bool {
    checkpoint.view.as_ref().is_some_and(|v| v.fitq2().is_some())
        || is_nemochonk_fitq2_config(&checkpoint.config)
}

/// Defense-in-depth validation of FITQ 2.0 `config.json`: rejects non-FITQ configs and any
/// stray wide-rotation declaration (e.g. `256` / `512` per C11 `#1033`).
pub fn check_fitq2_config_rotation(config: &Value) -> Result<()> {
    io_fitq2::check_config(config)?;
    if let Some(rot) = config.pointer("/quantization_config/rotation") {
        match rot {
            Value::Number(n) => ensure!(
                n.as_u64() == Some(FITQ2_ROTATION_WIDTH as u64),
                "NemoChonk FITQ 2.0 requires rot_in=rot_out={FITQ2_ROTATION_WIDTH}; config declares rotation={rot}"
            ),
            Value::Object(map) => {
                for key in ["input", "output", "rot_in", "rot_out"] {
                    if let Some(val) = map.get(key) {
                        ensure!(
                            val.as_u64() == Some(FITQ2_ROTATION_WIDTH as u64),
                            "NemoChonk FITQ 2.0 requires {key}={FITQ2_ROTATION_WIDTH}; found {val}"
                        );
                    }
                }
            }
            other => bail!(
                "NemoChonk FITQ 2.0 requires rot_in=rot_out={FITQ2_ROTATION_WIDTH}; invalid rotation {other}"
            ),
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

/// Resolve the single uniform dense core code marker (`1046` = `fq6` or `8` = `plain8`)
/// stored in a FITQ 2.0 NemoChonk manifest, failing closed on missing keep-list entries,
/// BF16/exact fallback on keep-list projections, or mixed core codes.
pub fn core_code_marker(cfg: &NemoChonkConfig, manifest: &Manifest) -> Result<u32> {
    let has_mtp = cfg.mtp.is_some() && manifest.records.contains_key("mtp_linear.weight");
    let expected = core::expected(cfg, has_mtp);
    let mut single_marker: Option<u32> = None;
    for (name, shape) in &expected {
        let rec = manifest.records.get(name).with_context(|| {
            format!("NemoChonk FITQ 2.0 checkpoint lacks compact core projection {name}")
        })?;
        let Kind::Linear { marker, .. } = rec.kind else {
            bail!(
                "{name}: NemoChonk FITQ 2.0 forbids BF16/exact fallback on compact core projections (found {:?})",
                rec.kind
            );
        };
        ensure!(
            rec.shape == *shape,
            "{name}: FITQ 2.0 core shape {:?} differs from expected {shape:?}",
            rec.shape
        );
        ensure!(
            FITQ2_CORE_MARKERS.contains(&marker),
            "{name}: unsupported NemoChonk FITQ 2.0 core code marker {marker} (expected fq6=1046 or plain8=8)"
        );
        check_record_rotation_128(name, rec, manifest)?;
        if let Some(prev) = single_marker {
            ensure!(
                prev == marker,
                "{name}: NemoChonk FITQ 2.0 requires one uniform quantized core code, found marker {marker} beside {prev}"
            );
        } else {
            single_marker = Some(marker);
        }
    }
    single_marker.context("NemoChonk FITQ 2.0 manifest has no compact core projections")
}

/// Effective dense core width (`6` for `fq6`, `8` for `plain8`) for a FITQ 2.0 NemoChonk manifest.
pub fn core_width_bits(cfg: &NemoChonkConfig, manifest: &Manifest) -> Result<u8> {
    let marker = core_code_marker(cfg, manifest)?;
    let width = core_width(marker as usize);
    ensure!(
        matches!(width, 6 | 8),
        "NemoChonk FITQ 2.0 core marker {marker} has unsupported width {width}"
    );
    Ok(width as u8)
}

/// Read and validate all compact keep-list `CoreProjection` entries from a native FITQ 2.0 view
/// (covering trunk AND optional `mtp_layers.0` core projections, with `Exl3Codebook::FitqF32`
/// and a single uniform core code `fq6` or `plain8`).
pub fn core_projections(
    cfg: &NemoChonkConfig,
    view: &CheckpointView,
    mtp: bool,
    ranks: usize,
) -> Result<BTreeMap<String, CoreProjection>> {
    ensure!(
        !view.is_mc() && view.mode() == CoreView::Original,
        "FITQ 2.0 checkpoints have one quantized core; CORE_VIEW={} is not accepted",
        view.mode().name()
    );
    let manifest = view
        .fitq2()
        .context("NemoChonk FITQ 2.0 core projections require a FITQ 2.0 checkpoint view")?;
    let expected = core::expected(cfg, mtp);
    let mut single_marker: Option<u32> = None;
    let mut projections = BTreeMap::new();
    for (name, shape) in &expected {
        let stem = name.strip_suffix(".weight").unwrap_or(name);
        let rec = manifest.records.get(name).with_context(|| {
            format!("NemoChonk FITQ 2.0 checkpoint lacks compact core projection {name}")
        })?;
        let Kind::Linear { marker, .. } = rec.kind else {
            bail!(
                "{name}: NemoChonk FITQ 2.0 forbids BF16/exact fallback on compact core projections (found {:?})",
                rec.kind
            );
        };
        ensure!(
            rec.shape == *shape,
            "{name}: FITQ 2.0 core shape {:?} differs from expected {shape:?}",
            rec.shape
        );
        ensure!(
            FITQ2_CORE_MARKERS.contains(&marker),
            "{name}: unsupported NemoChonk FITQ 2.0 core code marker {marker} (expected fq6=1046 or plain8=8)"
        );
        check_record_rotation_128(name, rec, manifest)?;
        if let Some(prev) = single_marker {
            ensure!(
                prev == marker,
                "{name}: NemoChonk FITQ 2.0 requires one uniform quantized core code, found marker {marker} beside {prev}"
            );
        } else {
            single_marker = Some(marker);
        }
        let (_, split) = core::compact_core_shape_and_split(cfg, stem, ranks).with_context(|| {
            format!("{stem}: missing NemoChonk compact core shape/split rule")
        })?;
        let proj = CoreProjection {
            stem: stem.to_owned(),
            bits: marker as usize,
            codebook: Exl3Codebook::FitqF32,
            shape: [shape[0], shape[1]],
            stored_outputs: shape[0],
            split,
            source_bytes: rec.parts.values().map(|p| p.byte_length).sum(),
        };
        proj.resident_bytes(1)?;
        if ranks > 1 && split != CoreSplit::Whole {
            proj.resident_bytes(ranks)?;
        }
        projections.insert(stem.to_owned(), proj);
    }
    Ok(projections)
}

/// Resolve the canonical FITQ 2.0 routed-expert decoder tier pair from the set of
/// routed code markers present in a layer or checkpoint (`fq2p5+fq3p5` -> `[10325, 10235]`,
/// flat codes -> canonical exported pair, all 12 `FITQ_ROUTED_PAIRS` supported; fails closed
/// on >=3 codes, `plain8`/`fq5p5`, or unsupported pairs).
pub fn resolve_routed_tiers(codes: &BTreeSet<usize>) -> Result<Vec<usize>> {
    ensure!(!codes.is_empty(), "NemoChonk FITQ 2.0 routed experts have no code markers");
    for &code in codes {
        ensure!(
            Exl3Codebook::FitqF32.supports_routed_code(code),
            "NemoChonk FITQ 2.0 routed expert code marker {code} is unsupported (no routed kernel)"
        );
    }
    let synthetic: BTreeMap<String, V41Exl3Projection> = codes
        .iter()
        .enumerate()
        .map(|(idx, &bits)| {
            (
                format!("p{idx}"),
                V41Exl3Projection {
                    name: format!("p{idx}"),
                    kind: V41Exl3ProjectionKind::Up,
                    codebook: Exl3Codebook::FitqF32,
                    bits,
                    input_features: 128,
                    output_features: 128,
                },
            )
        })
        .collect();
    decoder_family(&synthetic)
}

/// Expected native (`Kind::Exact`) tensor map `(logical_name -> (DType, shape))` for NemoChonk
/// FITQ 2.0, excluding the compact core keep-list and routed/MTP experts.
fn expected_exact_contract(
    cfg: &NemoChonkConfig,
    has_mtp: bool,
    has_vision: bool,
) -> BTreeMap<String, (DType, Vec<usize>)> {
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
            map.insert("mtp_linear.weight".into(), (DType::Bf16, vec![d, 2 * d]));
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

    if has_vision {
        if let Some(vis) = &cfg.vision {
            let vh = vis.hidden_size;
            let vi = vis.intermediate_size;
            let merged = vh * vis.spatial_merge_size * vis.spatial_merge_size;
            map.insert(
                "vision_encoder.patch_conv.weight".into(),
                (DType::Bf16, vec![vh, vis.num_channels, vis.patch_size, vis.patch_size]),
            );
            map.insert("vision_encoder.ln_pre.weight".into(), (DType::Bf16, vec![vh]));
            for i in 0..vis.num_hidden_layers {
                let p = format!("vision_encoder.transformer.layers.{i}");
                for proj in ["wq", "wk", "wv", "wo"] {
                    map.insert(format!("{p}.attention.{proj}.weight"), (DType::Bf16, vec![vh, vh]));
                }
                map.insert(format!("{p}.attention_norm.weight"), (DType::Bf16, vec![vh]));
                map.insert(format!("{p}.ffn_norm.weight"), (DType::Bf16, vec![vh]));
                map.insert(format!("{p}.feed_forward.w1.weight"), (DType::Bf16, vec![vi, vh]));
                map.insert(format!("{p}.feed_forward.w2.weight"), (DType::Bf16, vec![vh, vi]));
                map.insert(format!("{p}.feed_forward.w3.weight"), (DType::Bf16, vec![vi, vh]));
            }
            if vis.add_pre_mm_projector_layer_norm {
                map.insert("pre_mm_projector_norm.weight".into(), (DType::Bf16, vec![vh]));
            }
            map.insert("patch_merger.merging_layer.weight".into(), (DType::Bf16, vec![vh, merged]));
            map.insert("vision_language_adapter.w_in.weight".into(), (DType::Bf16, vec![d, vh]));
            map.insert("vision_language_adapter.w_out.weight".into(), (DType::Bf16, vec![d, d]));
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

/// Validated native FITQ 2.0 catalog for one NemoChonk checkpoint.
#[derive(Debug)]
pub struct Fitq2Catalog {
    pub core_mode: CoreNumericsMode,
    pub core_marker: u32,
    pub core_projections: BTreeMap<String, CoreProjection>,
    pub routed_manifest: V41Exl3Manifest,
    pub has_mtp: bool,
    pub mtp_routed_is_fitq2: bool,
    pub has_vision: bool,
    pub a8_block: A8Block,
    pub reply_ref_layers: Option<Vec<NemoChonkReplyRefLayer>>,
    /// Logical `(name, shape, byte_length)` of every validated `Kind::Exact` record
    /// (including native MXFP4 MTP experts when `!mtp_routed_is_fitq2`).
    pub exact_tensors: Vec<(String, Vec<usize>, u64)>,
    /// Logical `SafetensorsTensorMetadata` (with physical `byte_offset`/`byte_length`) for every
    /// `Kind::Exact` record, used for Pixtral validation and direct physical-offset staging.
    pub exact_headers: Vec<SafetensorsTensorMetadata>,
    /// Logical `name -> (shard_filename, logical_meta_with_physical_offset)` for `RankWeights`.
    pub exact_shards: BTreeMap<String, (String, SafetensorsTensorMetadata)>,
}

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
        check_fitq2_config_rotation(&config)?;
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
        let has_vision =
            cfg.vision.is_some() && manifest.records.contains_key("vision_encoder.patch_conv.weight");

        let mut accounted: BTreeSet<String> = BTreeSet::new();

        // 1. Validate every compact core keep-list projection (single uniform fq6 or plain8, rot=128).
        let core_projections = core_projections(cfg, view, has_mtp, ranks)?;
        let core_marker = core_projections
            .values()
            .next()
            .context("NemoChonk FITQ 2.0 checkpoint has no compact core projections")?
            .bits as u32;
        let core_bits = u8::try_from(core_width(core_marker as usize))
            .context("NemoChonk FITQ 2.0 core width overflows u8")?;
        let core_mode = CoreNumericsMode::from_fitq2(core_bits, CoreView::Original)?;
        for stem in core_projections.keys() {
            accounted.insert(format!("{stem}.weight"));
        }

        // 2. Validate every sparse MoE sublayer's ungated clamped_relu2 routed experts (w1, w2).
        let moe_sublayers: Vec<usize> = cfg
            .moe_blocks()
            .into_iter()
            .map(|b| cfg.blocks[b].mixer_sublayer)
            .collect();
        let first_moe_sublayer = moe_sublayers
            .first()
            .copied()
            .context("NemoChonk FITQ 2.0 config has no routed MoE blocks")?;
        let latent = cfg.moe.expert_latent_dim;
        let inter = cfg.moe.expert_hidden_dim;
        let mut backbone_projections = BTreeMap::new();
        for &sub in &moe_sublayers {
            for e in 0..cfg.moe.num_experts {
                for (proj_leaf, kind, out_f, in_f) in [
                    ("w1", V41Exl3ProjectionKind::Up, inter, latent),
                    ("w2", V41Exl3ProjectionKind::Down, latent, inter),
                ] {
                    let stem = format!("layers.{sub}.experts.{e}.{proj_leaf}");
                    let name = format!("{stem}.weight");
                    let rec = manifest.records.get(&name).with_context(|| {
                        format!("NemoChonk FITQ 2.0 checkpoint lacks routed expert {name}")
                    })?;
                    let Kind::Linear { marker, .. } = rec.kind else {
                        bail!(
                            "{name}: NemoChonk FITQ 2.0 routed expert forbids BF16/exact fallback (found {:?})",
                            rec.kind
                        );
                    };
                    ensure!(
                        rec.shape == [out_f, in_f],
                        "{name}: routed expert shape {:?} differs from expected [{out_f}, {in_f}]",
                        rec.shape
                    );
                    let bits = marker as usize;
                    ensure!(
                        Exl3Codebook::FitqF32.supports_routed_code(bits),
                        "{name}: unsupported NemoChonk FITQ 2.0 routed code marker {marker}"
                    );
                    check_record_rotation_128(&name, rec, manifest)?;
                    accounted.insert(name);
                    backbone_projections.insert(
                        stem.clone(),
                        V41Exl3Projection {
                            name: stem,
                            kind,
                            codebook: Exl3Codebook::FitqF32,
                            bits,
                            input_features: in_f,
                            output_features: out_f,
                        },
                    );
                }
            }
        }
        let backbone_tiers = decoder_family(&backbone_projections)?;

        // 3. Validate exact native tensors (embeddings, norms, GDP conv/decay, DSA indexer,
        //    routers, latent projections, MTP non-core, optional Pixtral vision).
        let exact_contract = expected_exact_contract(cfg, has_mtp, has_vision);
        let mut exact_tensors = Vec::with_capacity(exact_contract.len());
        let mut exact_headers = Vec::with_capacity(exact_contract.len());
        let mut exact_shards = BTreeMap::new();
        for (name, (dtype, shape)) in &exact_contract {
            let rec = manifest.records.get(name).with_context(|| {
                format!("NemoChonk FITQ 2.0 checkpoint lacks native tensor {name}")
            })?;
            let meta = validate_exact_record(name, rec, dtype.clone(), shape)?;
            exact_tensors.push((name.clone(), meta.shape.clone(), meta.byte_length));
            exact_headers.push(meta.clone());
            exact_shards.insert(name.clone(), (rec.shard.clone(), meta));
            accounted.insert(name.clone());
        }

        // 4. Validate optional MTP routed experts: either native FITQ 2.0 packed ungated (`Kind::Linear`)
        //    or native OCP MXFP4 (`Kind::Exact` U8 `weight` + `weight_scale`). Zero BF16 fallback!
        let mut all_projections = backbone_projections;
        let mut mtp_routed_is_fitq2 = false;
        let mut draft_decoder_tiers = None;
        if has_mtp && cfg.mtp.as_ref().is_some_and(|m| m.is_moe) {
            let probe_name = "mtp_layers.0.experts.0.w1.weight";
            let probe = manifest.records.get(probe_name).with_context(|| {
                format!("NemoChonk FITQ 2.0 MTP checkpoint lacks routed expert {probe_name}")
            })?;
            match probe.kind {
                Kind::Linear { .. } => {
                    mtp_routed_is_fitq2 = true;
                    let mut mtp_projections = BTreeMap::new();
                    for e in 0..cfg.moe.num_experts {
                        for (proj_leaf, kind, out_f, in_f) in [
                            ("w1", V41Exl3ProjectionKind::Up, inter, latent),
                            ("w2", V41Exl3ProjectionKind::Down, latent, inter),
                        ] {
                            let stem = format!("mtp_layers.0.experts.{e}.{proj_leaf}");
                            let name = format!("{stem}.weight");
                            let rec = manifest.records.get(&name).with_context(|| {
                                format!("NemoChonk FITQ 2.0 MTP lacks routed expert {name}")
                            })?;
                            let Kind::Linear { marker, .. } = rec.kind else {
                                bail!(
                                    "{name}: NemoChonk FITQ 2.0 MTP routed expert mixes storage kinds (expected Linear, found {:?})",
                                    rec.kind
                                );
                            };
                            ensure!(
                                rec.shape == [out_f, in_f],
                                "{name}: MTP routed expert shape {:?} differs from [{out_f}, {in_f}]",
                                rec.shape
                            );
                            let bits = marker as usize;
                            ensure!(
                                Exl3Codebook::FitqF32.supports_routed_code(bits),
                                "{name}: unsupported NemoChonk FITQ 2.0 MTP routed code marker {marker}"
                            );
                            check_record_rotation_128(&name, rec, manifest)?;
                            accounted.insert(name);
                            let entry = V41Exl3Projection {
                                name: stem.clone(),
                                kind,
                                codebook: Exl3Codebook::FitqF32,
                                bits,
                                input_features: in_f,
                                output_features: out_f,
                            };
                            mtp_projections.insert(stem.clone(), entry.clone());
                            all_projections.insert(stem, entry);
                        }
                    }
                    let mtp_tiers = decoder_family(&mtp_projections)?;
                    if mtp_tiers != backbone_tiers {
                        draft_decoder_tiers = Some(mtp_tiers);
                    }
                }
                Kind::Exact => {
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
                Kind::Signs => bail!("{probe_name}: unexpected Signs record for MTP routed expert"),
            }
        }

        // 5. Exhaustive audit: every remaining record in `manifest.records` must be a valid
        //    `Kind::Signs` record (block 128); zero stray or unvalidated records allowed.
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
                    ensure!(
                        bits.dtype == DType::from_safetensors("U32")
                            && bits.shape == [*n / 32]
                            && bits.byte_length == (*n / 8) as u64,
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
            storage: Exl3StorageSource::Headers,
            ling3: None,
            resident_bytes: Default::default(),
        };

        Ok(Self {
            core_mode,
            core_marker,
            core_projections,
            routed_manifest,
            has_mtp,
            mtp_routed_is_fitq2,
            has_vision,
            a8_block: manifest.a8,
            reply_ref_layers,
            exact_tensors,
            exact_headers,
            exact_shards,
        })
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

    /// Build the exact bundled Pixtral 30L `StillTowerInventory` from the validated logical
    /// FITQ 2.0 exact headers (never relying on opaque physical safetensors part names).
    pub fn vision_inventory(
        &self,
        cfg: &NemoChonkConfig,
        config: &Value,
    ) -> Result<Option<StillTowerInventory>> {
        if !self.has_vision {
            return Ok(None);
        }
        let vis = cfg
            .vision
            .as_ref()
            .context("NemoChonk FITQ 2.0 vision inventory requires vision_encoder config")?;
        use cuteafd_loader_io::media::vision_contracts::pixtral;
        let contract = pixtral::NemoChonkPixtralContract::from_params(config)?;
        contract.validate_tensors(self.exact_headers.iter())?;
        let max_output_rows = vis.max_merged_tokens();
        let limit = contract.max_merged_tokens();
        ensure!(
            (1..=limit).contains(&max_output_rows),
            "Pixtral still tower merged rows {max_output_rows} outside 1..={limit}"
        );
        let arena = WeightArenaLayout::new("nemochonk/vision", contract.resident_regions())?;
        ensure!(
            arena.bytes() as u64 == contract.resident_weight_bytes(),
            "Pixtral packed vision arena differs from contract"
        );
        let scratch = pixtral::scratch_bytes(max_output_rows as u64, contract.lm_hidden)?;
        Ok(Some(StillTowerInventory {
            kind: StillTowerKind::Pixtral,
            arena,
            scratch,
            max_output_rows,
        }))
    }
}
