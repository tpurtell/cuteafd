//! Binding and fail-closed validation of all NemoChonk SparkInfer AOT coordinator programs
//! via `cuteafd_ffi::nemochonk` (#972).
use super::{options::Resolved, weights::RankWeights};
use crate::shared::{
    dense_trellis::{CoreWeights, Projection, ProjectionLayout, ProjectionScratch},
    memory::{device::Device, Tag},
    prefix::view,
    qwen::{self, RecurrentGeometry},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout};
use cuteafd_ffi::{
    dense_trellis::{DenseTrellisPolicy, DispatchStep, InputStep, TrellisDType},
    draft_projection::{ProjectionOutput, ProjectionSchedule},
    native_attention::{self, Fp8Projections},
    nemochonk::{
        self, NemoChonkAddRmsNorm, NemoChonkBf16Pair, NemoChonkBf16PairProjection,
        NemoChonkBf16Projection, NemoChonkClampedRelu2,
        NemoChonkClampedRelu2Descriptor, NemoChonkCoreView, NemoChonkExpertInputQuant,
        NemoChonkF32NarrowPack, NemoChonkGdpCommit, NemoChonkGdpCore, NemoChonkGdpDescriptor,
        NemoChonkGeometry, NemoChonkIndexKWrite, NemoChonkIndexQQuant, NemoChonkIndexSpace,
        NemoChonkIndexTopK, NemoChonkIndexerDescriptor, NemoChonkKvCacheWrite, NemoChonkKvFormat,
        NemoChonkLayerNormBf16, NemoChonkMqaDescriptor, NemoChonkMqaMode,
        NemoChonkMxfp8Projection, NemoChonkMxfp8Quant, NemoChonkProjectionDescriptor,
        NemoChonkProjectionOutput, NemoChonkRmsNorm, NemoChonkRouter, NemoChonkRouterDescriptor,
        NemoChonkSelectionMode, NemoChonkSlotDtype, NemoChonkSparseMqa,
        NemoChonkWideResidualDescriptor, NemoChonkWideResidualReadNorm,
        NemoChonkWideResidualWrite,
    },
    programs::Programs,
    CuteafdDeviceBuffer as Buffer,
};
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::Exl3Codebook};
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache, config::{CoreNumericsMode, NemoChonkConfig},
    core, weights, workspace,
};
use cuteafd_loader_placement::{
    formats::trellis_core::ProjectionScratchLayout,
    plan::{checkpoint::Checkpoint, fitq_prefill},
};
use std::{
    collections::{BTreeMap, BTreeSet},
    ffi::c_void,
    rc::Rc,
};

/// Resolve the static `NemoChonkGeometry` for `cfg` and `ranks` (1 or 2).
pub fn geometry(cfg: &NemoChonkConfig, ranks: usize) -> Result<NemoChonkGeometry> {
    let geom = match (cfg.dim, cfg.gdp.n_qk_heads, ranks) {
        (3072, 24, 1) => NemoChonkGeometry::NANO,
        (3072, 24, 2) => NemoChonkGeometry::NANO_TP2,
        (5632, 40, 1) => NemoChonkGeometry::FLASH,
        (5632, 40, 2) => NemoChonkGeometry::FLASH_TP2,
        _ => bail!(
            "unsupported NemoChonk AOT geometry: dim={}, gdp_heads={}, ranks={ranks}",
            cfg.dim,
            cfg.gdp.n_qk_heads
        ),
    };
    ensure!(
        cfg.n_heads == geom.variant().full_dsa_q_heads()
            && cfg.dsa.n_heads == geom.index_heads()
            && cfg.moe.expert_latent_dim == geom.latent_dim()
            && cfg.hidden_dim == geom.variant().full_dense_inter()
            && cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts == geom.full_shared_inter(),
        "NemoChonk params.json dimensions disagree with exported AOT geometry {}",
        geom.name()
    );
    Ok(geom)
}

/// The joined BF16 programs have fixed widths and write that many outputs a row, so the checkpoint's must be the same.
fn check_pair_widths(cfg: &NemoChonkConfig, geom: NemoChonkGeometry, mtp: bool) -> Result<()> {
    let beta = cfg.gdp.n_qk_heads.checked_mul(cfg.gdp.num_householder).context("NemoChonk GDP decay and beta widths overflow")?;
    let gdp = [cfg.gdp.n_qk_heads, beta];
    let split = geom.gdp_scalar_pair().output_features.map(|n| n * geom.tp());
    let index = geom.index_pair().output_features;
    let mut widths = vec![
        ("GDP decay and beta", gdp, split),
        ("indexer key and weights", [cfg.dsa.head_dim, cfg.dsa.n_heads], index),
        ("router and latent", [cfg.moe.num_experts, cfg.moe.expert_latent_dim], geom.route_pair().output_features),
    ];
    if mtp {
        let dsa = &cfg.mtp.as_ref().context("NemoChonk drafter without MTP config")?.dsa;
        widths.push(("MTP indexer key and weights", [dsa.head_dim, dsa.n_heads], index));
    }
    for (what, checkpoint, program) in widths {
        ensure!(checkpoint == program, "NemoChonk {what} widths {checkpoint:?} have no {} program ({program:?})", geom.name());
    }
    Ok(())
}

/// Physical program ABI only. The serving capability gate remains independent.
pub fn kv_format_dsa(layout: GqaRowServingLayout) -> Result<NemoChonkKvFormat> {
    match layout {
        GqaRowServingLayout::Fp8 => Ok(NemoChonkKvFormat::Fp8),
        GqaRowServingLayout::Bf16 => Ok(NemoChonkKvFormat::Bf16),
        GqaRowServingLayout::I8 => Ok(NemoChonkKvFormat::I8),
        GqaRowServingLayout::I8I4 => Ok(NemoChonkKvFormat::I8I4),
        GqaRowServingLayout::I4 => Ok(NemoChonkKvFormat::I4),
        GqaRowServingLayout::I4m => Ok(NemoChonkKvFormat::I4m),
        GqaRowServingLayout::I8I4m => Ok(NemoChonkKvFormat::I8I4m),
        other => bail!(
            "NemoChonk DSA KV format {} has no AOT writer/attention program yet",
            other.label()
        ),
    }
}

pub fn kv_format_draft(layout: GqaPlaneKvLayout) -> Result<NemoChonkKvFormat> {
    kv_format_dsa(cache::mtp_kv_row_layout(layout))
}

pub fn ffi_core_view(mode: CoreNumericsMode) -> NemoChonkCoreView {
    match mode {
        CoreNumericsMode::Bf16
        | CoreNumericsMode::Fp8Block128
        | CoreNumericsMode::Exl3Compact { .. }
        | CoreNumericsMode::Fitq2Native { .. } => NemoChonkCoreView::Original,
        CoreNumericsMode::Mxfp8W8A8 => NemoChonkCoreView::Fp8Compact,
    }
}

/// Shared `shared::qwen::RecurrentGeometry` for NemoChonk Rank-3 Householder GDP on one rank.
pub fn recurrent_geometry(cfg: &NemoChonkConfig, ranks: usize) -> RecurrentGeometry {
    RecurrentGeometry::householder(
        cfg.gdp.n_qk_heads / ranks,
        cfg.gdp.qk_head_dim,
        cfg.gdp.v_head_dim,
        cfg.gdp.conv_kernel_size,
        cfg.gdp.num_householder,
    )
}

/// MTP owns one full-width head-rank layer even on TP2. Its catch-up writes
/// records directly and its proposals always use the decode reader.
struct MtpKv {
    format: NemoChonkKvFormat,
    reader: NemoChonkMqaDescriptor,
    rows: usize,
}

impl MtpKv {
    fn new(geom: NemoChonkGeometry, resolved: &Resolved) -> Result<Self> {
        let format = kv_format_draft(resolved.kv.draft)?;
        let reader = NemoChonkMqaDescriptor::new(
            geom.variant().full_dsa_q_heads(), format, nemochonk::PAGE_SIZE, nemochonk::INDEX_TOPK,
        )?;
        Ok(Self { format, reader, rows: resolved.decode_rows })
    }

    fn names(&self) -> Result<[String; 2]> {
        Ok([
            NemoChonkMqaDescriptor::kv_write_program_name(
                self.format, nemochonk::PAGE_SIZE, NemoChonkSlotDtype::Int64, false,
            )?,
            self.reader.attention_program_name(
                NemoChonkMqaMode::Decode, NemoChonkSelectionMode::Sparse, self.rows, false,
            )?,
        ])
    }
}

/// Reject a stale draft ABI before loading modules or weights. Inspect the
/// head rank's linked program records without launching a kernel.
pub(super) fn check_mtp_kv(
    programs: &Programs<'_>,
    cfg: &NemoChonkConfig,
    resolved: &Resolved,
) -> Result<()> {
    let plan = MtpKv::new(geometry(cfg, resolved.ranks())?, resolved)?;
    let [write, read] = plan.names()?;
    let writer = NemoChonkKvCacheWrite::validate_spec(
        programs.spec(&write)?, plan.format, nemochonk::PAGE_SIZE, NemoChonkSlotDtype::Int64, false,
    )?;
    let reader = NemoChonkSparseMqa::validate_spec(
        programs.spec(&read)?, plan.reader, NemoChonkMqaMode::Decode,
        NemoChonkSelectionMode::Sparse, plan.rows, false,
    )?;
    let pages = cache::MtpPages::new(cfg, resolved.kv.draft)?.context("missing MTP layer")?;
    let stride = usize::try_from(pages.kv_page_bytes())?;
    ensure!(
        writer.page_bytes == stride && reader.page_bytes == stride && writer.capacity >= plan.rows,
        "MTP KV {} expects {stride} B pages and {} rows, writer has {} B / {} rows, reader has {} B",
        plan.format.as_str(), plan.rows, writer.page_bytes, writer.capacity, reader.page_bytes
    );
    Ok(())
}

/// All program names required for a given NemoChonk launch (used for pre-weight module preloading).
pub fn required_program_names(cfg: &NemoChonkConfig, resolved: &Resolved) -> Result<BTreeSet<String>> {
    let geom = geometry(cfg, resolved.ranks())?;
    let gdp = NemoChonkGdpDescriptor::from_geometry(geom);
    let wr = NemoChonkWideResidualDescriptor::from_geometry(geom);
    let idx = NemoChonkIndexerDescriptor::from_geometry(geom);
    let router = NemoChonkRouterDescriptor::from_geometry(geom);

    let mut names = BTreeSet::new();
    let d = geom.hidden();
    let decode_cap = resolved.decode_rows;
    let prefill_cap = nemochonk::PREFILL_ROWS;
    let q_heads = geom.variant().full_dsa_q_heads();
    let dsa_kv = kv_format_dsa(resolved.kv.dsa)?;

    // GDP core (decode + prefill) + commit (when MTP enabled).
    names.insert(gdp.core_program_name(decode_cap, false)?);
    names.insert(gdp.core_program_name(prefill_cap, false)?);
    if resolved.mtp > 0 {
        names.insert(gdp.commit_program_name(decode_cap)?);
    }

    // Wide residual & MTP add+rmsnorm.
    names.insert(wr.write_program_name(false, false));
    names.insert(wr.write_program_name(true, false));
    names.insert(wr.read_norm_program_name(false, false, false)?);
    names.insert(wr.read_norm_program_name(true, false, false)?);
    if resolved.mtp > 0 {
        names.insert(wr.add_rmsnorm_program_name(false, false));
        names.insert(wr.add_rmsnorm_program_name(true, false));
    }

    // DSA indexer.
    names.insert(idx.layernorm_program_name(false));
    names.insert(idx.q_quant_program_name(false));
    names.insert(idx.k_write_program_name(NemoChonkSlotDtype::Int64, false));
    names.insert(idx.topk_program_name(
        NemoChonkMqaMode::Decode,
        decode_cap,
        NemoChonkIndexSpace::Logical,
        false,
    )?);
    names.insert(idx.topk_program_name(
        NemoChonkMqaMode::Prefill,
        prefill_cap,
        NemoChonkIndexSpace::Logical,
        false,
    )?);

    // DSA KV write + Sparse MQA (trunk + optional distinct MTP KV format).
    let dsa_mqa = NemoChonkMqaDescriptor::new(q_heads, dsa_kv, nemochonk::PAGE_SIZE, nemochonk::INDEX_TOPK)?;
    if let Some(layout) = dsa_kv.bms() {
        ensure!(
            !resolved.decode_graphs && decode_cap == nemochonk::DECODE_ROWS && resolved.mtp == 0,
            "private NemoChonk BMS requires eager M64 target-only execution"
        );
        names.extend(nemochonk::bms::bms_writer_names(layout));
    } else {
        names.insert(NemoChonkMqaDescriptor::kv_write_program_name(
            dsa_kv,
            nemochonk::PAGE_SIZE,
            NemoChonkSlotDtype::Int64,
            false,
        )?);
    }
    names.insert(dsa_mqa.attention_program_name(
        NemoChonkMqaMode::Decode,
        NemoChonkSelectionMode::Sparse,
        decode_cap,
        false,
    )?);
    names.insert(dsa_mqa.attention_program_name(
        NemoChonkMqaMode::Prefill,
        NemoChonkSelectionMode::Sparse,
        prefill_cap,
        false,
    )?);
    if resolved.mtp > 0 {
        names.extend(MtpKv::new(geom, resolved)?.names()?);
    }

    // Router, RMSNorms, FP8 K32 wire quantizer (Spark ingress), clamped_relu2.
    names.insert(router.router_program_name(false));
    names.insert(router.expert_input_quant_program_name(false)?);
    names.insert(NemoChonkRouterDescriptor::rmsnorm_program_name(geom.latent_dim(), false)?);
    names.insert(NemoChonkRouterDescriptor::rmsnorm_program_name(d, false)?);
    names.insert(NemoChonkClampedRelu2Descriptor::new(geom.dense_inter())?.program_name(false));
    names.insert(NemoChonkClampedRelu2Descriptor::new(geom.shared_inter())?.program_name(false));
    if resolved.mtp > 0 && geom.full_shared_inter() != geom.shared_inter() {
        names.insert(NemoChonkClampedRelu2Descriptor::new(geom.full_shared_inter())?.program_name(false));
    }

    // BF16 + F32 core projections (always needed for GDP, latent, router, lm_head, indexer).
    for (k, n, out) in geom.bf16_projection_shapes() {
        names.insert(NemoChonkProjectionDescriptor::bf16_program_name(k, n, out, false)?);
    }
    check_pair_widths(cfg, geom, resolved.mtp > 0)?;
    names.extend(geom.bf16_pairs().map(NemoChonkBf16Pair::program_name));

    // Ask #301 MXFP8 W8A8 projections + quantizers + f32_narrow_pack (opt-in fp8-compact on Nano).
    if resolved.core_mode == CoreNumericsMode::Mxfp8W8A8 {
        let shapes = geom.mxfp8_projection_shapes()?;
        let mut ks = BTreeSet::new();
        let mut ns = BTreeSet::new();
        for (k, n) in shapes {
            names.insert(NemoChonkProjectionDescriptor::mxfp8_program_name(k, n, false)?);
            ks.insert(k);
            ns.insert(n);
        }
        for k in ks {
            names.insert(NemoChonkProjectionDescriptor::mxfp8_quant_program_name(k, false)?);
        }
        for n in ns {
            names.insert(NemoChonkProjectionDescriptor::f32_narrow_pack_program_name(n, false)?);
        }
    }

    Ok(names)
}

/// Shared capacity selection for block-128 FP8 core projections (`CORE_VIEW=fp8-compact`) used
/// identically by both pre-weight inventory (`compact_core_plan_for_rank`) and runtime binding
/// (`BlockFp8Programs::bind_phase` / `bind_mtp`).
pub(crate) fn fp8_phase_capacity(mode: NemoChonkMqaMode, resolved: &Resolved) -> Result<usize> {
    match mode {
        NemoChonkMqaMode::Decode => Ok(native_attention::decode_capacity(resolved.decode_rows)?),
        NemoChonkMqaMode::Prefill => {
            let unit_rows = usize::try_from(resolved.prefill.unit_rows)?;
            ensure!(
                (1..=nemochonk::PREFILL_ROWS).contains(&unit_rows),
                "NemoChonk block-128 FP8 prefill unit_rows {unit_rows} outside 1..={}",
                nemochonk::PREFILL_ROWS
            );
            Ok(if unit_rows <= 64 {
                64
            } else {
                nemochonk::PREFILL_ROWS
            })
        }
    }
}

/// Pre-weight manifest inspection for compact MC core modes (`k8-compact`, `k6-compact`,
/// `fp8-compact`) and native FITQ 2.0 single quantized cores (`fq6`, `plain8`): returns the
/// exact additional program names to preload into `PreWeight` AND, for trellis cores, the
/// exact packed scratch sizes (`body`, `head`, `mtp`) matching the installed `PROGRAMS.json`
/// policies byte-for-byte.
#[cfg(test)]
pub fn compact_core_plan(
    programs: &Programs<'_>,
    cfg: &NemoChonkConfig,
    checkpoint: &Checkpoint,
    resolved: &Resolved,
    drafting: bool,
) -> Result<(BTreeSet<String>, Option<workspace::TrellisScratchBytes>)> {
    let mut all_names = BTreeSet::new();
    let mut merged: Option<workspace::TrellisScratchBytes> = None;
    for rank in 0..resolved.ranks() {
        let (rank_names, rank_scratch) =
            compact_core_plan_for_rank(programs, cfg, checkpoint, resolved, rank, drafting)?;
        all_names.extend(rank_names);
        if let Some(sc) = rank_scratch {
            merged = Some(match merged {
                Some(prev) => workspace::TrellisScratchBytes {
                    body: prev.body.max(sc.body),
                    head: prev.head.max(sc.head),
                    mtp: prev.mtp.max(sc.mtp),
                },
                None => sc,
            });
        }
    }
    Ok((all_names, merged))
}

/// Rank-specific pre-weight manifest inspection for compact MC and native FITQ 2.0 cores,
/// resolving rank-local `(k, n, side)` shapes (`side = 1` whole/output, `side = 2` TP2 input
/// split) and failing closed on any missing program key in `PROGRAMS.json`.
pub fn compact_core_plan_for_rank(
    programs: &Programs<'_>,
    cfg: &NemoChonkConfig,
    checkpoint: &Checkpoint,
    resolved: &Resolved,
    rank: usize,
    drafting: bool,
) -> Result<(BTreeSet<String>, Option<workspace::TrellisScratchBytes>)> {
    let mut names = BTreeSet::new();
    let body_rows = usize::try_from(resolved.prefill.unit_rows)?.max(resolved.decode_rows);
    let decode_rows = resolved.decode_rows;
    let ranks = resolved.ranks();
    let head_gpu = weights::head_rank(ranks);
    let checkpoint_has_mtp = core::checkpoint_has_mtp(&cfg, checkpoint);
    match resolved.core_mode {
        CoreNumericsMode::Bf16 | CoreNumericsMode::Mxfp8W8A8 => Ok((names, None)),
        CoreNumericsMode::Fp8Block128 => {
            let fp8 = core::fp8_projections(cfg, checkpoint, checkpoint_has_mtp)?;
            let decode_cap = fp8_phase_capacity(NemoChonkMqaMode::Decode, resolved)?;
            let prefill_cap = fp8_phase_capacity(NemoChonkMqaMode::Prefill, resolved)?;
            for (stem, &[n, k]) in &fp8 {
                if !drafting && core::is_mtp_projection(stem) {
                    continue;
                }
                if stem == "output" {
                    if rank != head_gpu {
                        continue;
                    }
                    names.insert(native_attention::name_scheduled(
                        k,
                        n,
                        decode_cap,
                        ProjectionOutput::F32,
                        ProjectionSchedule::RowTiled,
                    ));
                } else {
                    if core::is_mtp_projection(stem) && rank != head_gpu {
                        continue;
                    }
                    names.insert(native_attention::name_scheduled(
                        k,
                        n,
                        decode_cap,
                        ProjectionOutput::Bf16,
                        ProjectionSchedule::RowTiled,
                    ));
                    if !core::is_mtp_projection(stem) {
                        names.insert(native_attention::name_scheduled(
                            k,
                            n,
                            prefill_cap,
                            ProjectionOutput::Bf16,
                            ProjectionSchedule::RowTiled,
                        ));
                    }
                }
            }
            Ok((names, None))
        }
        CoreNumericsMode::Exl3Compact { .. } | CoreNumericsMode::Fitq2Native { .. } => {
            if resolved.core_mode.is_fitq2_native() {
                let family_meta = programs.family_metadata("dense_trellis_k6").context(
                    "PROGRAMS.json lacks families.dense_trellis_k6 metadata required for FITQ 2.0",
                )?;
                let family_abi = family_meta
                    .get("fitq_abi")
                    .and_then(serde_json::Value::as_u64);
                ensure!(
                    family_abi == Some(1),
                    "NemoChonk FITQ 2.0 dense core requires FP32 row-scale C5/C6 AOT bank \
                     (families.dense_trellis_k6.fitq_abi == 1, found {family_abi:?}); \
                     refusing pre-C5/C6 MC-FITQ program bank"
                );
            }
            let codebook = fitq_prefill::declared_codebook(&checkpoint.config).unwrap_or(
                if resolved.core_mode.is_fitq2_native() {
                    Exl3Codebook::FitqF32
                } else {
                    Exl3Codebook::Mcg
                },
            );
            let compact =
                core::compact_projections(cfg, checkpoint, checkpoint_has_mtp, codebook, ranks)?;
            let mut body: Option<ProjectionScratchLayout> = None;
            let mut head: Option<ProjectionScratchLayout> = None;
            let mut mtp: Option<ProjectionScratchLayout> = None;
            for (stem, proj) in &compact {
                let Some(p) = weights::part(cfg, &format!("{stem}.weight")) else {
                    continue;
                };
                let is_mtp = p == weights::Part::MtpCore;
                let is_head = stem == "output";
                if is_mtp && !drafting {
                    continue;
                }
                if !is_mtp && !weights::is_trunk_core(p) {
                    continue;
                }
                if (is_mtp || is_head) && rank != head_gpu {
                    continue;
                }
                let (k, n, side) = if is_mtp || is_head {
                    (proj.shape[1], proj.stored_outputs, 1usize)
                } else {
                    let Some(sh) = weights::share_for_mode(cfg, p, ranks, resolved.core_mode)
                    else {
                        continue;
                    };
                    match sh {
                        weights::Share::Whole(owner) if owner != rank => continue,
                        weights::Share::Whole(_) | weights::Share::Replicated => {
                            (proj.shape[1], proj.stored_outputs, 1usize)
                        }
                        weights::Share::Split => {
                            let wl = core::weight_layout(proj, rank, ranks)?;
                            let side = if wl.side == TrellisSide::Input { 2 } else { 1 };
                            (wl.shape[1], wl.shape[0], side)
                        }
                    }
                };
                let width = proj.width();
                let book = proj.codebook.native_name(proj.bits);
                let dtype = if is_head {
                    TrellisDType::F32
                } else {
                    TrellisDType::Bf16
                };
                let policy = DenseTrellisPolicy::from_package_geometry_bits(
                    programs, k, n, side, width, book,
                )
                .with_context(|| {
                    format!(
                        "missing NemoChonk dense trellis policy for {stem} (K={k}, N={n}, side={side}, K{width}, {book})"
                    )
                })?;
                for req in [
                    policy.native_input.as_str(),
                    policy.native.as_str(),
                    policy.output_program.as_str(),
                ] {
                    ensure!(
                        programs.contains(req),
                        "PROGRAMS.json lacks NemoChonk dense trellis program {req} for {stem} (K={k}, N={n}, side={side}, K{width}, {book})"
                    );
                    names.insert(req.to_owned());
                }
                let input_spec = programs.spec(&policy.native_input).with_context(|| {
                    format!(
                        "PROGRAMS.json lacks spec for NemoChonk dense input program {} for {stem}",
                        policy.native_input
                    )
                })?;
                cuteafd_ffi::dense_trellis::validate_input_k_order(&input_spec.geometry, book, width)
                    .map_err(|err| {
                        anyhow::anyhow!(
                            "NemoChonk dense input program {} has invalid k_order for {stem} ({book}): {err}",
                            policy.native_input
                        )
                    })?;
                let fused = policy.fused_program_for(dtype);
                if let Some(f) = fused {
                    ensure!(
                        programs.contains(f),
                        "PROGRAMS.json lacks NemoChonk fused dense trellis program {f} for {stem}"
                    );
                    names.insert(f.to_owned());
                }
                if resolved.core_mode.is_fitq2_native() {
                    let native_spec = programs.spec(&policy.native).with_context(|| {
                        format!(
                            "PROGRAMS.json lacks spec for NemoChonk FITQ 2.0 dense program {}",
                            policy.native
                        )
                    })?;
                    let native_abi = native_spec
                        .geometry
                        .get("fitq_abi")
                        .and_then(serde_json::Value::as_u64);
                    ensure!(
                        native_abi == Some(1),
                        "NemoChonk FITQ 2.0 dense program {} has geometry.fitq_abi={native_abi:?}; \
                         expected ABI 1 (FP32 s_row), refusing pre-C5/C6 MC-FITQ program bank",
                        policy.native
                    );
                    if let Some(f) = fused {
                        let fused_spec = programs.spec(f).with_context(|| {
                            format!(
                                "PROGRAMS.json lacks spec for NemoChonk FITQ 2.0 fused program {f}"
                            )
                        })?;
                        let fused_abi = fused_spec
                            .geometry
                            .get("fitq_abi")
                            .and_then(serde_json::Value::as_u64);
                        ensure!(
                            fused_abi == Some(1),
                            "NemoChonk FITQ 2.0 fused program {f} has geometry.fitq_abi={fused_abi:?}; \
                             expected ABI 1 (FP32 s_row), refusing pre-C5/C6 MC-FITQ program bank"
                        );
                    }
                }
                let rows = if is_mtp || is_head {
                    decode_rows
                } else {
                    body_rows
                };
                let layout = ProjectionScratchLayout::for_exact_core(
                    k,
                    n,
                    rows,
                    fused.is_some(),
                    book,
                    width,
                )?;
                let slot = if is_mtp {
                    &mut mtp
                } else if is_head {
                    &mut head
                } else {
                    &mut body
                };
                match slot {
                    Some(acc) => acc.merge(&layout)?,
                    None => *slot = Some(layout),
                }
            }
            let scratch = workspace::TrellisScratchBytes {
                body: body.map_or(Ok(0), |l| l.packed_bytes().map(|b| b as u64))?,
                head: head.map_or(Ok(0), |l| l.packed_bytes().map(|b| b as u64))?,
                mtp: mtp.map_or(Ok(0), |l| l.packed_bytes().map(|b| b as u64))?,
            };
            Ok((names, Some(scratch)))
        }
    }
}

/// Unique key for a bound dense EXL3/FITQ projection program.
pub type TrellisKey = (usize, usize, usize, &'static str, usize);

fn trellis_key(w: &CoreWeights<'_>) -> TrellisKey {
    let side = match w.side {
        TrellisSide::Output => 1,
        TrellisSide::Input => 2,
    };
    (
        w.shape[1],
        w.shape[0],
        side,
        w.codebook.native_name(w.bits),
        w.width(),
    )
}

/// Bound dense EXL3/FITQ compact core programs & packed scratch owners
/// (`nemochonk.r0.trellis.scratch`, `nemochonk.head.trellis.scratch`, or `nemochonk.mtp.trellis.scratch`).
pub struct TrellisPrograms<'a> {
    body: BTreeMap<TrellisKey, Projection<'a>>,
    body_scratch: Option<ProjectionScratch<'a>>,
    head: Option<(Projection<'a>, ProjectionScratch<'a>)>,
}

impl<'a> TrellisPrograms<'a> {
    pub fn bind_trunk(
        rank: usize,
        device: Device<'a>,
        programs: &'a Programs<'a>,
        weights: &RankWeights<'a>,
        body_rows: usize,
        head_rows: usize,
    ) -> Result<Self> {
        let head_idx = weights.head_trellis_index();
        let mut body = BTreeMap::new();
        let mut body_layout: Option<ProjectionLayout> = None;
        let mut head = None;
        for (idx, w) in weights.trellis_weights().iter().enumerate() {
            let k = trellis_key(w);
            if Some(idx) == head_idx {
                let proj = Projection::load_geometry_bits(
                    programs,
                    k.0,
                    k.1,
                    k.2,
                    k.4,
                    k.3,
                    head_rows,
                    TrellisDType::F32,
                )?;
                let layout = ProjectionLayout::new(&proj.program, head_rows)?;
                let scratch =
                    layout.allocate_packed(device, Tag::workspace("nemochonk.head.trellis.scratch"))?;
                head = Some((proj, scratch));
            } else if !body.contains_key(&k) {
                let proj = Projection::load_geometry_bits(
                    programs,
                    k.0,
                    k.1,
                    k.2,
                    k.4,
                    k.3,
                    body_rows,
                    TrellisDType::Bf16,
                )?;
                let next = ProjectionLayout::new(&proj.program, body_rows)?;
                match &mut body_layout {
                    Some(acc) => acc.merge(&next)?,
                    None => body_layout = Some(next),
                }
                body.insert(k, proj);
            }
        }
        let tag = match rank {
            0 => "nemochonk.r0.trellis.scratch",
            1 => "nemochonk.r1.trellis.scratch",
            _ => "nemochonk.trellis.scratch",
        };
        let body_scratch = body_layout
            .map(|l| l.allocate_packed(device, Tag::workspace(tag)))
            .transpose()?;
        Ok(Self {
            body,
            body_scratch,
            head,
        })
    }

    pub fn bind_mtp(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        weights: &RankWeights<'a>,
        decode_rows: usize,
    ) -> Result<Self> {
        let mut body = BTreeMap::new();
        let mut body_layout: Option<ProjectionLayout> = None;
        for w in weights.trellis_weights() {
            let k = trellis_key(w);
            if !body.contains_key(&k) {
                let proj = Projection::load_geometry_bits(
                    programs,
                    k.0,
                    k.1,
                    k.2,
                    k.4,
                    k.3,
                    decode_rows,
                    TrellisDType::Bf16,
                )?;
                let next = ProjectionLayout::new(&proj.program, decode_rows)?;
                match &mut body_layout {
                    Some(acc) => acc.merge(&next)?,
                    None => body_layout = Some(next),
                }
                body.insert(k, proj);
            }
        }
        let body_scratch = body_layout
            .map(|l| l.allocate_packed(device, Tag::drafter_workspace("nemochonk.mtp.trellis.scratch")))
            .transpose()?;
        Ok(Self {
            body,
            body_scratch,
            head: None,
        })
    }

    pub fn launch_body(
        &self,
        w: &CoreWeights<'_>,
        rows: usize,
        input: Buffer,
        out: Buffer,
        decode: bool,
        stream: *mut c_void,
    ) -> Result<()> {
        let k = trellis_key(w);
        let proj = self
            .body
            .get(&k)
            .with_context(|| format!("missing bound dense trellis projection {k:?}"))?;
        let scratch = self
            .body_scratch
            .as_ref()
            .context("dense trellis body scratch not allocated")?;
        let step = if decode {
            DispatchStep::Decode
        } else {
            DispatchStep::Prefill
        };
        proj.local_from(rows, input, w, scratch, InputStep::Rotate, step, out, None, stream)
    }

    pub fn launch_body_core_f32(
        &self,
        w: &CoreWeights<'_>,
        rows: usize,
        input: Buffer,
        out_f32: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let k = trellis_key(w);
        let proj = self
            .body
            .get(&k)
            .with_context(|| format!("missing bound dense trellis projection {k:?}"))?;
        let scratch = self
            .body_scratch
            .as_ref()
            .context("dense trellis body scratch not allocated")?;
        proj.core_into(rows, input, w, scratch, out_f32, stream)
    }

    pub fn launch_body_egress(
        &self,
        w: &CoreWeights<'_>,
        rows: usize,
        sum_f32: Buffer,
        out_bf16: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let k = trellis_key(w);
        let proj = self
            .body
            .get(&k)
            .with_context(|| format!("missing bound dense trellis projection {k:?}"))?;
        proj.program
            .output(rows, sum_f32, w.svh.buffer, out_bf16, stream)?;
        Ok(())
    }

    pub fn launch_head(
        &self,
        w: &CoreWeights<'_>,
        rows: usize,
        input: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let (proj, scratch) = self
            .head
            .as_ref()
            .context("dense trellis head projection not bound")?;
        proj.local(rows, input, w, scratch, out, stream)
    }
}

/// Bound MC `fp8-compact` block-128 E4M3 W8A16 programs (zero extra device scratch;
/// launches reuse the first 256 B of the active step workspace's `scratch` plane).
pub struct BlockFp8Programs<'a> {
    pub body: Fp8Projections<'a>,
    pub head: Option<Fp8Projections<'a>>,
}

impl<'a> BlockFp8Programs<'a> {
    pub fn bind_phase(
        programs: &'a Programs<'a>,
        cfg: &NemoChonkConfig,
        weights: &RankWeights<'a>,
        mode: NemoChonkMqaMode,
        resolved: &Resolved,
    ) -> Result<Self> {
        let shapes = weights.fp8_trunk_body_shapes();
        let head = weights.has_fp8_head().then_some((cfg.dim, cfg.vocab_size));
        Self::bind_phase_shapes(programs, &shapes, head, mode, resolved)
    }

    pub(crate) fn bind_phase_shapes(
        programs: &'a Programs<'a>,
        shapes: &[(usize, usize)],
        head_shape: Option<(usize, usize)>,
        mode: NemoChonkMqaMode,
        resolved: &Resolved,
    ) -> Result<Self> {
        let phase_cap = fp8_phase_capacity(mode, resolved)?;
        let decode_cap = fp8_phase_capacity(NemoChonkMqaMode::Decode, resolved)?;
        let body = if mode == NemoChonkMqaMode::Decode {
            Fp8Projections::load_decode_base_only(programs, shapes, phase_cap, ProjectionOutput::Bf16)?
        } else {
            Fp8Projections::load_base_only(programs, shapes, phase_cap, ProjectionOutput::Bf16)?
        };
        let head = head_shape
            .map(|shape| {
                Fp8Projections::load_decode_base_only(
                    programs,
                    &[shape],
                    decode_cap,
                    ProjectionOutput::F32,
                )
            })
            .transpose()?;
        Ok(Self { body, head })
    }

    pub fn bind_mtp(
        programs: &'a Programs<'a>,
        weights: &RankWeights<'a>,
        resolved: &Resolved,
    ) -> Result<Self> {
        let shapes = weights.fp8_mtp_body_shapes();
        Self::bind_mtp_shapes(programs, &shapes, resolved)
    }

    pub(crate) fn bind_mtp_shapes(
        programs: &'a Programs<'a>,
        shapes: &[(usize, usize)],
        resolved: &Resolved,
    ) -> Result<Self> {
        let decode_cap = fp8_phase_capacity(NemoChonkMqaMode::Decode, resolved)?;
        let body = Fp8Projections::load_decode_base_only(
            programs,
            shapes,
            decode_cap,
            ProjectionOutput::Bf16,
        )?;
        Ok(Self { body, head: None })
    }

    pub fn program_names(&self) -> BTreeSet<String> {
        self.body
            .program_names()
            .chain(self.head.iter().flat_map(|h| h.program_names()))
            .map(str::to_owned)
            .collect()
    }

    /// Launch the block-128 FP8 body linear GEMM on `stream`.
    ///
    /// # Safety
    /// `input`, `values`, `scales`, `out`, `scratch_plane`, and `stream` belong to the current
    /// device and remain valid until `stream` completes; operand extents match `(rows, k, n)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_body(
        &self,
        scratch_plane: Buffer,
        rows: usize,
        k: usize,
        n: usize,
        input: Buffer,
        values: Buffer,
        scales: Buffer,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let need = self.body.scratch_bytes(k, n)?.max(256);
        let scratch = view(scratch_plane, 0, need)?;
        // SAFETY: caller upholds device/stream/buffer validity and `(rows, k, n)` geometry;
        // `scratch` is bounds-checked via `view` above.
        unsafe {
            self.body
                .launch(input.ptr, values.ptr, scales.ptr, out, scratch, rows, k, n, stream)
        }?;
        Ok(())
    }

    /// Launch the block-128 FP8 LM-head GEMM on `stream`.
    ///
    /// # Safety
    /// `input`, `values`, `scales`, `logits`, `scratch_plane`, and `stream` belong to the current
    /// device and remain valid until `stream` completes; operand extents match `(rows, k, n)`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch_head(
        &self,
        scratch_plane: Buffer,
        rows: usize,
        k: usize,
        n: usize,
        input: Buffer,
        values: Buffer,
        scales: Buffer,
        logits: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let head = self
            .head
            .as_ref()
            .context("block-128 FP8 head program not bound")?;
        let need = head.scratch_bytes(k, n)?.max(256);
        let scratch = view(scratch_plane, 0, need)?;
        // SAFETY: caller upholds device/stream/buffer validity and `(rows, k, n)` geometry;
        // `scratch` is bounds-checked via `view` above.
        unsafe {
            head.launch(input.ptr, values.ptr, scales.ptr, logits, scratch, rows, k, n, stream)
        }?;
        Ok(())
    }
}

/// Bound Ask #301 MXFP8 W8A8 programs (only present when `CORE_VIEW=fp8-compact`).
pub struct Mxfp8Programs<'a> {
    pub quant: BTreeMap<usize, NemoChonkMxfp8Quant<'a>>,
    pub proj: BTreeMap<(usize, usize), NemoChonkMxfp8Projection<'a>>,
    pub narrow: BTreeMap<usize, NemoChonkF32NarrowPack<'a>>,
}

impl<'a> Mxfp8Programs<'a> {
    pub fn bind(programs: &'a Programs<'a>, geom: NemoChonkGeometry) -> Result<Self> {
        let shapes = geom.mxfp8_projection_shapes()?;
        let mut quant = BTreeMap::new();
        let mut proj = BTreeMap::new();
        let mut narrow = BTreeMap::new();
        for (k, n) in shapes {
            if !quant.contains_key(&k) {
                quant.insert(k, NemoChonkMxfp8Quant::bind(programs, k, false)?);
            }
            proj.insert((k, n), NemoChonkMxfp8Projection::bind(programs, k, n, false)?);
            if !narrow.contains_key(&n) {
                narrow.insert(n, NemoChonkF32NarrowPack::bind(programs, n, false)?);
            }
        }
        Ok(Self { quant, proj, narrow })
    }
}

/// Bound programs for one execution phase (Decode at `DECODE_ROWS` or Prefill at `4096`).
pub struct PhasePrograms<'a> {
    pub ranks: usize,
    pub mode: NemoChonkMqaMode,
    pub capacity: usize,
    pub gdp_core: NemoChonkGdpCore<'a>,
    pub wide_write: NemoChonkWideResidualWrite<'a>,
    pub wide_write_extra: NemoChonkWideResidualWrite<'a>,
    pub wide_read: NemoChonkWideResidualReadNorm<'a>,
    pub wide_read_dual: NemoChonkWideResidualReadNorm<'a>,
    pub layernorm: NemoChonkLayerNormBf16<'a>,
    pub index_q_quant: NemoChonkIndexQQuant<'a>,
    pub index_k_write: NemoChonkIndexKWrite<'a>,
    pub index_topk: NemoChonkIndexTopK<'a>,
    pub row_attention: Option<(NemoChonkKvCacheWrite<'a>, NemoChonkSparseMqa<'a>)>,
    pub router: NemoChonkRouter<'a>,
    pub expert_input_quant: NemoChonkExpertInputQuant<'a>,
    pub rmsnorm_latent: NemoChonkRmsNorm<'a>,
    pub rmsnorm_hidden: NemoChonkRmsNorm<'a>,
    pub clamped_relu2_dense: NemoChonkClampedRelu2<'a>,
    pub clamped_relu2_shared: NemoChonkClampedRelu2<'a>,
    pub bf16_proj: BTreeMap<(usize, usize, NemoChonkProjectionOutput), NemoChonkBf16Projection<'a>>,
    /// Products of the same rows as one launch: GDP decay + beta, indexer key + weights, router gate + latent down.
    pub gdp_scalars: NemoChonkBf16PairProjection<'a>,
    pub index_kw: NemoChonkBf16PairProjection<'a>,
    pub route_down: NemoChonkBf16PairProjection<'a>,
    pub mxfp8: Option<Mxfp8Programs<'a>>,
    pub reduce: Option<(cuteafd_ffi::F32Add<'a>, cuteafd_ffi::F32Bf16Narrow<'a>)>,
    pub block_fp8: Option<BlockFp8Programs<'a>>,
    pub trellis: Option<Rc<TrellisPrograms<'a>>>,
}

impl<'a> PhasePrograms<'a> {
    pub fn bind(
        programs: &'a Programs<'a>,
        cfg: &NemoChonkConfig,
        geom: NemoChonkGeometry,
        resolved: &Resolved,
        weights: &RankWeights<'a>,
        trellis: Option<Rc<TrellisPrograms<'a>>>,
        mode: NemoChonkMqaMode,
    ) -> Result<Self> {
        check_pair_widths(cfg, geom, resolved.mtp > 0)?;
        let d = geom.hidden();
        let decode = mode == NemoChonkMqaMode::Decode;
        let capacity = if decode {
            resolved.decode_rows
        } else {
            nemochonk::PREFILL_ROWS
        };
        let gdp_desc = NemoChonkGdpDescriptor::from_geometry(geom);
        let wr_desc = NemoChonkWideResidualDescriptor::from_geometry(geom);
        let idx_desc = NemoChonkIndexerDescriptor::from_geometry(geom);
        let router_desc = NemoChonkRouterDescriptor::from_geometry(geom);

        let gdp_core = NemoChonkGdpCore::bind(programs, gdp_desc, capacity, decode, false)?;
        let wide_write = NemoChonkWideResidualWrite::bind(programs, wr_desc, false, false)?;
        let wide_write_extra = NemoChonkWideResidualWrite::bind(programs, wr_desc, true, false)?;
        let wide_read = NemoChonkWideResidualReadNorm::bind(programs, wr_desc, false, false, false)?;
        let wide_read_dual = NemoChonkWideResidualReadNorm::bind(programs, wr_desc, true, false, false)?;
        let layernorm = NemoChonkLayerNormBf16::bind(programs, idx_desc, false)?;
        let index_q_quant = NemoChonkIndexQQuant::bind(programs, idx_desc, false)?;
        let index_k_write =
            NemoChonkIndexKWrite::bind(programs, idx_desc, NemoChonkSlotDtype::Int64, false)?;
        let index_topk = NemoChonkIndexTopK::bind(
            programs,
            idx_desc,
            mode,
            capacity,
            NemoChonkIndexSpace::Logical,
            false,
        )?;
        // Header-bearing target pages have their own rank-bound writer and reader.
        let row_attention = if resolved.kv.dsa.bms_layout().is_some() {
            None
        } else {
            let format = kv_format_dsa(resolved.kv.dsa)?;
            let desc = NemoChonkMqaDescriptor::new(
                geom.variant().full_dsa_q_heads(), format, nemochonk::PAGE_SIZE, nemochonk::INDEX_TOPK,
            )?;
            Some((
                NemoChonkKvCacheWrite::bind(programs, format, nemochonk::PAGE_SIZE, NemoChonkSlotDtype::Int64, false)?,
                NemoChonkSparseMqa::bind(programs, desc, mode, NemoChonkSelectionMode::Sparse, capacity, false)?,
            ))
        };
        let router = NemoChonkRouter::bind(programs, router_desc, false)?;
        let expert_input_quant = NemoChonkExpertInputQuant::bind(programs, geom.latent_dim(), false)?;
        let rmsnorm_latent = NemoChonkRmsNorm::bind(programs, geom.latent_dim(), false)?;
        let rmsnorm_hidden = NemoChonkRmsNorm::bind(programs, d, false)?;
        let clamped_relu2_dense = NemoChonkClampedRelu2::bind(
            programs,
            NemoChonkClampedRelu2Descriptor::new(geom.dense_inter())?,
            false,
        )?;
        let clamped_relu2_shared = NemoChonkClampedRelu2::bind(
            programs,
            NemoChonkClampedRelu2Descriptor::new(geom.shared_inter())?,
            false,
        )?;

        let mut bf16_proj = BTreeMap::new();
        for (k, n, out) in geom.bf16_projection_shapes() {
            bf16_proj.insert(
                (k, n, out),
                NemoChonkBf16Projection::bind(programs, k, n, out, false)?,
            );
        }

        let mxfp8 = (resolved.core_mode == CoreNumericsMode::Mxfp8W8A8)
            .then(|| Mxfp8Programs::bind(programs, geom))
            .transpose()?;
        let library = programs.library();
        let reduce = if geom.tp() == 2 {
            Some((library.f32_add()?, library.f32_bf16_narrow()?))
        } else {
            None
        };
        let block_fp8 = (resolved.core_mode == CoreNumericsMode::Fp8Block128)
            .then(|| BlockFp8Programs::bind_phase(programs, cfg, weights, mode, resolved))
            .transpose()?;

        Ok(Self {
            ranks: geom.tp(),
            mode,
            capacity,
            gdp_core,
            wide_write,
            wide_write_extra,
            wide_read,
            wide_read_dual,
            layernorm,
            index_q_quant,
            index_k_write,
            index_topk,
            row_attention,
            router,
            expert_input_quant,
            rmsnorm_latent,
            rmsnorm_hidden,
            clamped_relu2_dense,
            clamped_relu2_shared,
            bf16_proj,
            gdp_scalars: NemoChonkBf16PairProjection::bind(programs, geom.gdp_scalar_pair())?,
            index_kw: NemoChonkBf16PairProjection::bind(programs, geom.index_pair())?,
            route_down: NemoChonkBf16PairProjection::bind(programs, geom.route_pair())?,
            mxfp8,
            reduce,
            block_fp8,
            trellis,
        })
    }

    pub fn bf16(
        &self,
        k: usize,
        n: usize,
        out: NemoChonkProjectionOutput,
    ) -> Result<&NemoChonkBf16Projection<'a>> {
        self.bf16_proj
            .get(&(k, n, out))
            .with_context(|| format!("NemoChonk missing BF16 projection ({k}, {n}, {out:?})"))
    }

    /// Required scratch extents `(program_name, bytes)` checked against the step's charged `scratch` plane.
    pub fn scratch_needs(&self) -> Vec<(&'static str, usize)> {
        let mut out = vec![
            ("index_topk", self.index_topk.layout.scratch_bytes),
        ];
        if let Some((_, reader)) = &self.row_attention {
            out.push(("sparse_mqa", reader.layout.scratch_bytes));
        }
        if self.mode == NemoChonkMqaMode::Prefill {
            out.push(("gdp_core_prefill", self.gdp_core.layout.scratch_bytes));
        }
        out
    }
}

/// Bound MTP-specific programs (add+rmsnorm + draft KV format writer & sparse MQA +
/// full-width shared-expert clamped_relu2 for whole MTP execution on `head_rank`, and
/// optional compact core programs for `mtp_layers.0`).
pub struct MtpPrograms<'a> {
    pub add_rmsnorm: NemoChonkAddRmsNorm<'a>,
    pub add_rmsnorm_extra: NemoChonkAddRmsNorm<'a>,
    pub kv_write: NemoChonkKvCacheWrite<'a>,
    pub sparse_mqa: NemoChonkSparseMqa<'a>,
    pub clamped_relu2_shared: NemoChonkClampedRelu2<'a>,
    pub block_fp8: Option<BlockFp8Programs<'a>>,
    pub trellis: Option<TrellisPrograms<'a>>,
}

impl<'a> MtpPrograms<'a> {
    pub fn bind(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        geom: NemoChonkGeometry,
        resolved: &Resolved,
        weights: &RankWeights<'a>,
    ) -> Result<Self> {
        let kv = MtpKv::new(geom, resolved)?;
        let wr_desc = NemoChonkWideResidualDescriptor::from_geometry(geom);
        let block_fp8 = (resolved.core_mode == CoreNumericsMode::Fp8Block128)
            .then(|| BlockFp8Programs::bind_mtp(programs, weights, resolved))
            .transpose()?;
        let trellis = resolved
            .core_mode
            .is_trellis()
            .then(|| TrellisPrograms::bind_mtp(device, programs, weights, resolved.decode_rows))
            .transpose()?;
        Ok(Self {
            add_rmsnorm: NemoChonkAddRmsNorm::bind(programs, wr_desc, false, false)?,
            add_rmsnorm_extra: NemoChonkAddRmsNorm::bind(programs, wr_desc, true, false)?,
            kv_write: NemoChonkKvCacheWrite::bind(
                programs,
                kv.format,
                nemochonk::PAGE_SIZE,
                NemoChonkSlotDtype::Int64,
                false,
            )?,
            sparse_mqa: NemoChonkSparseMqa::bind(
                programs,
                kv.reader,
                NemoChonkMqaMode::Decode,
                NemoChonkSelectionMode::Sparse,
                kv.rows,
                false,
            )?,
            clamped_relu2_shared: NemoChonkClampedRelu2::bind(
                programs,
                NemoChonkClampedRelu2Descriptor::new(geom.full_shared_inter())?,
                false,
            )?,
            block_fp8,
            trellis,
        })
    }
}

/// Bind and cross-validate the Rank-3 GDP commit program against the decode GDP core program
/// using BOTH `cuteafd_ffi::nemochonk::validate_gdp_commit_pairing` and
/// `shared::qwen::validate_programs_replay_pairing`.
pub fn bind_gdp_commit<'a>(
    programs: &'a Programs<'a>,
    cfg: &NemoChonkConfig,
    geom: NemoChonkGeometry,
    decode_gdp: &NemoChonkGdpCore<'a>,
    decode_rows: usize,
) -> Result<NemoChonkGdpCommit<'a>> {
    let gdp_desc = NemoChonkGdpDescriptor::from_geometry(geom);
    let commit = NemoChonkGdpCommit::bind(programs, gdp_desc, decode_rows)?;
    nemochonk::validate_gdp_commit_pairing(decode_gdp.layout, commit.layout)?;
    let core_name = gdp_desc.core_program_name(decode_rows, false)?;
    let commit_name = gdp_desc.commit_program_name(decode_rows)?;
    let rgeom = recurrent_geometry(cfg, geom.tp());
    qwen::validate_programs_replay_pairing(
        programs,
        rgeom,
        &[core_name.as_str()],
        &commit_name,
    )?;
    Ok(commit)
}

#[cfg(test)]
pub(super) const NANO_I8_DRAFT_TARGETS: [GqaRowServingLayout; 4] = [
    GqaRowServingLayout::Fp8,
    GqaRowServingLayout::I8,
    GqaRowServingLayout::I8I4,
    GqaRowServingLayout::I4,
];

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::nemochonk::options::{self, tests::nano_config};
    use clap::Parser;

    #[derive(clap::Parser)]
    struct Cli {
        #[command(flatten)]
        args: options::Args,
    }

    #[test]
    #[ignore = "requires trusted CUTEAFD_NATIVE_LIB, NEMOCHONK_PARAMS and NEMOCHONK_MANIFEST"]
    fn k1_native_mtp_package() -> Result<()> {
        use cuteafd_loader_nemochonk::placement::families::nemochonk as recipe;
        let params = std::fs::read(std::env::var("NEMOCHONK_PARAMS")?)?;
        let cfg = NemoChonkConfig::from_params(&serde_json::from_slice(&params)?)?;
        let path = std::env::var("CUTEAFD_NATIVE_LIB")?;
        // SAFETY: this isolated test requires the trusted family package matching params.json.
        let library = unsafe { cuteafd_ffi::NativeLibrary::load_for_experts(path, recipe::geometry(&cfg))? };
        let manifest = std::path::PathBuf::from(std::env::var("NEMOCHONK_MANIFEST")?);
        let programs = library.programs()?.with_manifest(&manifest)?;
        let args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0"])?.args;
        let mut resolved = options::resolve(&args, &cfg, true, 0)?;
        ensure!(resolved.mtp > 0);
        resolved.kv.draft = GqaPlaneKvLayout::I8;
        check_mtp_kv(&programs, &cfg, &resolved)?;
        // Only i8 shares the draft reader. Other targets need both decode exports.
        for target in NANO_I8_DRAFT_TARGETS {
            resolved.kv.dsa = target;
            let names = required_program_names(&cfg, &resolved)?;
            let missing: Vec<_> = names.iter().filter(|name| !programs.contains(name)).collect();
            ensure!(missing.is_empty(), "missing {target:?} target / i8 MTP package exports: {missing:?}");
        }
        Ok(())
    }

    #[test]
    fn checkpoint_widths_without_a_joined_program_are_refused() -> Result<()> {
        let args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0"])?.args;
        type Change = fn(&mut NemoChonkConfig);
        let changes: [(&str, Change); 8] = [
            ("GDP decay and beta", |cfg| cfg.gdp.num_householder = 4),
            // Unchecked, 24 or 40 heads would wrap to the beta width of three reflections.
            ("widths overflow", |cfg| cfg.gdp.num_householder = (1 << 61) + 3),
            ("indexer key", |cfg| cfg.dsa.head_dim = 64),
            ("indexer key", |cfg| cfg.dsa.n_heads *= 2),
            ("router and latent", |cfg| cfg.moe.num_experts = 640),
            ("router and latent", |cfg| cfg.moe.expert_latent_dim += 128),
            ("MTP indexer", |cfg| cfg.mtp.as_mut().unwrap().dsa.n_heads *= 2),
            ("MTP indexer", |cfg| cfg.mtp.as_mut().unwrap().dsa.head_dim = 256),
        ];
        for (good, ranks) in [(nano_config(), 1), (nano_config(), 2), (options::tests::flash_config(), 1), (options::tests::flash_config(), 2)] {
            let geom = geometry(&good, ranks)?;
            check_pair_widths(&good, geom, true)?;
            for (what, change) in changes {
                let mut cfg = good.clone();
                change(&mut cfg);
                let error = check_pair_widths(&cfg, geom, true).unwrap_err().to_string();
                assert!(error.contains(what), "{error}");
                // Only an active drafter's indexer runs.
                assert_eq!(check_pair_widths(&cfg, geom, false).is_ok(), what.starts_with("MTP"), "{what}");
            }
        }
        // The launch path refuses before any program is bound.
        let mut cfg = nano_config();
        let resolved = options::resolve(&args, &cfg, true, 0)?;
        required_program_names(&cfg, &resolved)?;
        cfg.moe.num_experts = 640;
        assert!(required_program_names(&cfg, &resolved).unwrap_err().to_string().contains("router and latent"));
        Ok(())
    }

    #[test]
    fn k1_programs_pair_each_writer_with_the_native_sparse_reader() -> Result<()> {
        let args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0"])?.args;
        for (cfg, heads, sparks) in [(nano_config(), 16, 0), (options::tests::flash_config(), 32, 2)] {
            let mut resolved = options::resolve(&args, &cfg, true, sparks)?;
            // Exercise internal binding below the public capability check.
            resolved.kv.draft = GqaPlaneKvLayout::I8;
            let pages = cache::MtpPages::new(&cfg, resolved.kv.draft)?.unwrap();
            assert_eq!(pages.kv_page_bytes(), 544 * 64);
            for (layout, tag, bytes) in [
                (GqaRowServingLayout::I8, "i8", 544),
                (GqaRowServingLayout::I8I4, "i8_i4", 416),
                (GqaRowServingLayout::I4, "i4", 288),
            ] {
                resolved.kv.dsa = layout;
                assert_eq!(kv_format_dsa(layout)?.row_bytes(), bytes);
                for rows in [64, 128] {
                    resolved.decode_rows = rows;
                    let names = required_program_names(&cfg, &resolved)?;
                    for format in [tag, "i8"] {
                        assert!(names.contains(&format!("nemochonk_kv_cache_write_{format}_p64_i64")));
                        assert!(names.contains(&format!("nemochonk_sparse_mqa_{format}_decode_h{heads}_m{rows}")));
                    }
                    assert!(names.contains(&format!("nemochonk_sparse_mqa_{tag}_prefill_h{heads}_m4096")));
                    assert_eq!(names.iter().filter(|n| n.starts_with("nemochonk_sparse_mqa_")).count(),
                        if tag == "i8" { 2 } else { 3 });
                }
            }
            resolved.kv.dsa = GqaRowServingLayout::I8I4m;
            resolved.decode_graphs = false;
            resolved.decode_rows = 64;
            assert!(required_program_names(&cfg, &resolved).is_err()); // draft enabled
            resolved.mtp = 0;
            for (layout, tag) in [
                (GqaRowServingLayout::I8I4m, "i8_i4m"),
                (GqaRowServingLayout::I4m, "i4m"),
            ] {
                resolved.kv.dsa = layout;
                let names = required_program_names(&cfg, &resolved)?;
                assert!(!names.iter().any(|n| n.starts_with("nemochonk_kv_cache_write_")));
                for writer in ["open_pack", "seal", "seal_from"] {
                    assert!(names.contains(&format!("nemochonk_bms_{writer}_{tag}_p64")));
                }
                assert!(names.contains(&format!("nemochonk_sparse_mqa_{tag}_decode_h{heads}_m64")));
                assert!(names.contains(&format!("nemochonk_sparse_mqa_{tag}_prefill_h{heads}_m4096")));
            }
            resolved.decode_graphs = true;
            assert!(required_program_names(&cfg, &resolved).is_err());
            resolved.decode_graphs = false;
            resolved.decode_rows = 128;
            assert!(required_program_names(&cfg, &resolved).is_err());
        }
        Ok(())
    }

    #[test]
    fn required_names_cover_original_and_fp8_compact_nano() -> Result<()> {
        let cfg = nano_config();
        let orig_args = Cli::try_parse_from(["nemochonk", "--host-cache-bytes", "0"])?.args;
        let orig = options::resolve(&orig_args, &cfg, true, 0)?;
        let orig_names = required_program_names(&cfg, &orig)?;
        assert!(orig_names.contains("nemochonk_nano_gdp_core_h24_m64"));
        assert!(orig_names.contains("nemochonk_nano_gdp_core_h24_m4096"));
        assert!(orig_names.contains("nemochonk_nano_gdp_commit_h24_m64"));
        assert!(orig_names.contains("nemochonk_sparse_mqa_fp8_decode_h16_m64"));
        assert!(orig_names.contains("nemochonk_sparse_mqa_bf16_decode_h16_m64"));
        assert!(orig_names.contains("nemochonk_bf16_projection_k3072_n262144_f32"));
        assert!(orig_names.contains("nemochonk_expert_input_quant_h768"));
        assert!(!orig_names.iter().any(|n| n.starts_with("nemochonk_mxfp8_")));

        let flash_cfg = options::tests::flash_config();
        let flash = options::resolve(&orig_args, &flash_cfg, true, 2)?;
        let flash_names = required_program_names(&flash_cfg, &flash)?;
        assert!(flash_names.contains("nemochonk_expert_input_quant_h1536"));
        assert!(flash_names.contains("nemochonk_router_logit"));

        let fp8_args = Cli::try_parse_from([
            "nemochonk",
            "--host-cache-bytes",
            "0",
            "--core-view",
            "fp8-compact",
        ])?
        .args;
        let fp8 = options::resolve(&fp8_args, &cfg, true, 0)?;
        let fp8_names = required_program_names(&cfg, &fp8)?;
        assert!(fp8_names.contains("nemochonk_mxfp8_quant_k3072"));
        assert!(fp8_names.contains("nemochonk_mxfp8_k3072_n4096"));
        assert!(fp8_names.contains("nemochonk_f32_narrow_pack_w4096"));

        let tp2_args = Cli::try_parse_from([
            "nemochonk",
            "--host-cache-bytes",
            "0",
            "--device",
            "0",
            "--split-device",
            "1",
        ])?
        .args;
        let nano_tp2 = options::resolve(&tp2_args, &cfg, true, 0)?;
        let nano_tp2_names = required_program_names(&cfg, &nano_tp2)?;
        assert!(nano_tp2_names.contains("nemochonk_nano_gdp_core_h12_m64"));
        assert!(nano_tp2_names.contains("nemochonk_nano_gdp_core_h12_m4096"));
        assert!(nano_tp2_names.contains("nemochonk_nano_gdp_commit_h12_m64"));
        assert!(nano_tp2_names.contains("nemochonk_bf16_projection_k768_n3072_f32"));
        assert!(orig_names.contains("nemochonk_bf16_pair_k3072_n24_n72"));
        assert!(nano_tp2_names.contains("nemochonk_bf16_pair_k3072_n12_n36"));
        assert!(nano_tp2_names.contains("nemochonk_bf16_pair_k3072_n128_n4"));
        assert!(nano_tp2_names.contains("nemochonk_bf16_pair_k3072_n512_f32_n768"));
        assert!(nano_tp2_names.contains("nemochonk_bf16_projection_k6144_n3072_f32"));
        assert!(nano_tp2_names.contains("nemochonk_bf16_projection_k2048_n3072_f32"));
        assert!(nano_tp2_names.contains("nemochonk_clamped_relu2_w6144"));
        assert!(nano_tp2_names.contains("nemochonk_clamped_relu2_w2048"));
        assert!(nano_tp2_names.contains("nemochonk_clamped_relu2_w4096"));

        let flash_tp2 = options::resolve(&tp2_args, &flash_cfg, true, 2)?;
        let flash_tp2_names = required_program_names(&flash_cfg, &flash_tp2)?;
        assert!(flash_tp2_names.contains("nemochonk_flash_gdp_core_h20_m64"));
        assert!(flash_tp2_names.contains("nemochonk_flash_gdp_core_h20_m4096"));
        assert!(flash_tp2_names.contains("nemochonk_flash_gdp_commit_h20_m64"));
        assert!(flash_tp2_names.contains("nemochonk_bf16_projection_k1280_n5632_f32"));
        assert!(flash_names.contains("nemochonk_bf16_pair_k5632_n40_n120"));
        assert!(flash_tp2_names.contains("nemochonk_bf16_pair_k5632_n20_n60"));
        assert!(flash_tp2_names.contains("nemochonk_bf16_pair_k5632_n128_n8"));
        assert!(flash_tp2_names.contains("nemochonk_bf16_pair_k5632_n512_f32_n1536"));
        assert!(flash_tp2_names.contains("nemochonk_bf16_projection_k11264_n5632_f32"));
        assert!(flash_tp2_names.contains("nemochonk_bf16_projection_k3584_n5632_f32"));
        assert!(flash_tp2_names.contains("nemochonk_clamped_relu2_w11264"));
        assert!(flash_tp2_names.contains("nemochonk_clamped_relu2_w3584"));
        assert!(flash_tp2_names.contains("nemochonk_clamped_relu2_w7168"));
        Ok(())
    }

    /// Review #3393 Important #5: inventory (`compact_core_plan`) and runtime binding
    /// (`BlockFp8Programs::bind_phase` / `bind_mtp`) use the exact same prefill and decode
    /// capacities, so preloaded inventory names == bound program names == loaded CUDA modules
    /// across capacities (including `64/64`, `64/128`, `128/64`, `128/128`, `2752/64`, `4096/64`,
    /// `4096/128`) with zero late loads.
    #[test]
    fn block_fp8_inventory_matches_bound_program_names_across_capacities() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{
            flash_params_json, write_mc_mul1_snapshot_with_sha,
        };
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
        use serde_json::json;
        use sha2::{Digest, Sha256};

        let dir = tempfile::tempdir()?;
        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let cfg = write_mc_mul1_snapshot_with_sha(dir.path(), &flash_params_json(), None, &sha);
        let view = CheckpointView::select(dir.path(), CoreView::Fp8Compact)?;
        let checkpoint = Checkpoint::open_view(&view)?;
        let fp8_map = core::fp8_projections(&cfg, &checkpoint, true)?;

        let trunk_shapes = crate::families::nemochonk::weights::fp8_body_shapes(&fp8_map, false);
        let mtp_shapes = crate::families::nemochonk::weights::fp8_body_shapes(&fp8_map, true);
        let head_shape = (cfg.dim, cfg.vocab_size);

        // Build a complete synthetic PROGRAMS.json containing m64, m128, and m4096 for all body shapes
        // and m64/m128 F32 for the vocab head so any inventory/binding mismatch is caught immediately.
        let mut entries = Vec::new();
        let mut seen = BTreeSet::new();
        let mut push_entry = |k: usize, n: usize, cap: usize, out: ProjectionOutput| {
            let name = native_attention::name_scheduled(k, n, cap, out, ProjectionSchedule::RowTiled);
            if !seen.insert(name.clone()) {
                return;
            }
            let (reduction, decode_rows) = if cap == 128 {
                ("canonical_fp8_gemv128_w8a16", 128)
            } else {
                ("canonical_fp8_gemv64_w8a16", 64)
            };
            entries.push(json!({
                "name": name,
                "capacity_rows": cap,
                "pointers": [
                    {"name": "x"}, {"name": "weight"}, {"name": "scales"}, {"name": "out"}, {"name": "scratch"}
                ],
                "scalars": [{"type": "int32"}],
                "scratch_bytes_at_capacity": {"scratch": 256},
                "geometry": {
                    "input_features": k,
                    "output_features": n,
                    "output_dtype": out.torch_dtype(),
                    "max_rows": cap,
                    "decode_rows": decode_rows,
                    "scale_block": 128,
                    "storage": "row_major_e4m3",
                    "reduction": reduction,
                }
            }));
        };
        for &(k, n) in trunk_shapes.iter().chain(&mtp_shapes) {
            for cap in [64usize, 128, 4096] {
                push_entry(k, n, cap, ProjectionOutput::Bf16);
            }
        }
        for cap in [64usize, 128] {
            push_entry(head_shape.0, head_shape.1, cap, ProjectionOutput::F32);
        }

        let base_args = Cli::try_parse_from([
            "nemochonk",
            "--host-cache-bytes",
            "0",
            "--core-view",
            "fp8-compact",
        ])?
        .args;
        let routed_backend = cuteafd_loader_nemochonk::families::nemochonk::weights::RoutedBackend::Exl3 {
            codebook: cuteafd_loader_io::Exl3Codebook::Mul1,
            tiers: vec![2, 3],
        };
        for (unit_rows, decode_rows, expected_prefill_cap, expected_decode_cap) in [
            (64u64, 64usize, 64usize, 64usize),
            (64u64, 128usize, 64usize, 128usize),
            (128u64, 64usize, 4096usize, 64usize),
            (128u64, 128usize, 4096usize, 128usize),
            (2752u64, 64usize, 4096usize, 64usize),
            (4096u64, 64usize, 4096usize, 64usize),
            (4096u64, 128usize, 4096usize, 128usize),
        ] {
            for drafting in [false, true] {
                let mut resolved = options::resolve_for_checkpoint(
                    &base_args,
                    &cfg,
                    true,
                    true,
                    2,
                    &routed_backend,
                )?;
                resolved.prefill.unit_rows = unit_rows;
                resolved.decode_rows = decode_rows;
                assert_eq!(resolved.core_mode, CoreNumericsMode::Fp8Block128);
                assert_eq!(fp8_phase_capacity(NemoChonkMqaMode::Prefill, &resolved)?, expected_prefill_cap);
                assert_eq!(fp8_phase_capacity(NemoChonkMqaMode::Decode, &resolved)?, expected_decode_cap);

                let fixture = Fixture::build_for_tests()?;
                let library = fixture.load()?;
                fixture.register_programs(&library, &entries)?;
                let programs = library
                    .programs()?
                    .with_manifest_value(json!({ "programs": entries }))?;
                fixture.record_program_loads(&library)?;

                let (inventory, trellis) =
                    compact_core_plan(&programs, &cfg, &checkpoint, &resolved, drafting)?;
                assert!(trellis.is_none());
                assert!(!inventory.is_empty());

                // Preload strictly the inventory programs, then bind Decode, Prefill, and MTP.
                programs.load_matching(|name| inventory.contains(name))?;
                let preloaded = fixture.loaded_programs(&library, &entries)?;
                assert_eq!(preloaded, inventory);

                let decode = BlockFp8Programs::bind_phase_shapes(
                    &programs,
                    &trunk_shapes,
                    Some(head_shape),
                    NemoChonkMqaMode::Decode,
                    &resolved,
                )?;
                let prefill = BlockFp8Programs::bind_phase_shapes(
                    &programs,
                    &trunk_shapes,
                    Some(head_shape),
                    NemoChonkMqaMode::Prefill,
                    &resolved,
                )?;
                let mut bound = decode.program_names();
                bound.extend(prefill.program_names());
                if drafting {
                    let mtp = BlockFp8Programs::bind_mtp_shapes(&programs, &mtp_shapes, &resolved)?;
                    bound.extend(mtp.program_names());
                }

                // Exact equality: inventory == bound == actual loaded CUDA programs (zero late loads).
                assert_eq!(
                    inventory, bound,
                    "inventory != bound for unit_rows={unit_rows}, decode_rows={decode_rows}, drafting={drafting}"
                );
                let after_bind = fixture.loaded_programs(&library, &entries)?;
                assert_eq!(
                    after_bind, inventory,
                    "late program load detected for unit_rows={unit_rows}, decode_rows={decode_rows}, drafting={drafting}"
                );

                // Specifically assert 64/64 selects m64 only (never m4096) and >=128 prefill binds m4096.
                let has_m4096 = bound.iter().any(|n| n.ends_with("_m4096"));
                assert_eq!(has_m4096, expected_prefill_cap == 4096);
            }
        }
        Ok(())
    }

    /// #1079 / review #3937: a converted `mtp_linear` in `fp8-compact` is a drafter projection:
    /// it joins the MTP decode bank `bind_mtp` binds, lives on the head rank only and gets no
    /// trunk prefill program. A legacy BF16 `mtp_linear` stays outside every FP8 bank, as before.
    #[test]
    fn fp8_compact_mtp_linear_is_a_drafter_projection_in_either_form() -> Result<()> {
        use crate::families::nemochonk::weights::fp8_body_shapes;
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_nemochonk::families::nemochonk::core::MtpLinear;
        use cuteafd_loader_nemochonk::plan::families::nemochonk::tests::{
            flash_params_json, write_mc_mul1_snapshot_with_mtp_linear,
        };
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
        use serde_json::json;
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let routed_backend = cuteafd_loader_nemochonk::families::nemochonk::weights::RoutedBackend::Exl3 {
            codebook: cuteafd_loader_io::Exl3Codebook::Mul1,
            tiers: vec![2, 3],
        };
        let base_args =
            Cli::try_parse_from([
                "nemochonk", "--host-cache-bytes", "0", "--core-view", "fp8-compact",
                "--device", "0", "--split-device", "1",
            ])?
            .args;
        for form in [MtpLinear::Bf16, MtpLinear::Quantized] {
            let dir = tempfile::tempdir()?;
            let cfg = write_mc_mul1_snapshot_with_mtp_linear(dir.path(), &flash_params_json(), None, &sha, form);
            let view = CheckpointView::select(dir.path(), CoreView::Fp8Compact)?;
            let checkpoint = Checkpoint::open_view(&view)?;
            assert_eq!(MtpLinear::in_fp8_view(&checkpoint)?, form);
            let fp8_map = core::fp8_projections(&cfg, &checkpoint, true)?;
            assert_eq!(fp8_map.contains_key("mtp_linear"), form.quantized(), "{form:?}");

            // The envelope projects [e; h] (2d) to d.
            let envelope = (2 * cfg.dim, cfg.dim);
            let trunk_shapes = fp8_body_shapes(&fp8_map, false);
            let mtp_shapes = fp8_body_shapes(&fp8_map, true);
            assert!(!trunk_shapes.contains(&envelope), "{form:?}: envelope leaked into the trunk bank");
            assert_eq!(mtp_shapes.contains(&envelope), form.quantized(), "{form:?}: MTP decode bank");

            let mut entries = Vec::new();
            let shapes: BTreeSet<(usize, usize)> = trunk_shapes.iter().chain(&mtp_shapes).copied().collect();
            for &(k, n) in &shapes {
                for cap in [64usize, 4096] {
                    entries.push(json!({
                        "name": native_attention::name_scheduled(k, n, cap, ProjectionOutput::Bf16, ProjectionSchedule::RowTiled),
                        "capacity_rows": cap,
                        "pointers": [{"name": "x"}, {"name": "weight"}, {"name": "scales"}, {"name": "out"}, {"name": "scratch"}],
                        "scalars": [{"type": "int32"}],
                        "scratch_bytes_at_capacity": {"scratch": 256},
                        "geometry": {
                            "input_features": k, "output_features": n,
                            "output_dtype": ProjectionOutput::Bf16.torch_dtype(), "max_rows": cap,
                            "decode_rows": 64, "scale_block": 128, "storage": "row_major_e4m3",
                            "reduction": "canonical_fp8_gemv64_w8a16",
                        }
                    }));
                }
            }
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.register_programs(&library, &entries)?;
            let programs = library.programs()?.with_manifest_value(json!({ "programs": entries }))?;

            let mut resolved = options::resolve_for_checkpoint(&base_args, &cfg, true, true, 2, &routed_backend)?;
            resolved.prefill.unit_rows = 128;
            resolved.decode_rows = 64;
            assert_eq!(resolved.core_mode, CoreNumericsMode::Fp8Block128);
            assert_eq!(resolved.ranks(), 2);
            let decode = native_attention::name_scheduled(
                envelope.0, envelope.1, 64, ProjectionOutput::Bf16, ProjectionSchedule::RowTiled,
            );
            let prefill = native_attention::name_scheduled(
                envelope.0, envelope.1, 4096, ProjectionOutput::Bf16, ProjectionSchedule::RowTiled,
            );
            let head_gpu = weights::head_rank(2);
            for rank in 0..2 {
                let (names, _) = compact_core_plan_for_rank(&programs, &cfg, &checkpoint, &resolved, rank, true)?;
                assert_eq!(
                    names.contains(&decode),
                    form.quantized() && rank == head_gpu,
                    "{form:?} rank {rank}: envelope decode program"
                );
                assert!(!names.contains(&prefill), "{form:?} rank {rank}: envelope must get no prefill program");
                let (trunk_only, _) =
                    compact_core_plan_for_rank(&programs, &cfg, &checkpoint, &resolved, rank, false)?;
                assert!(!trunk_only.contains(&decode), "{form:?} rank {rank}: envelope in a non-drafting plan");
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_native_compact_core_plan_tp1_tp2_fq6_plain8_and_missing_program_refusal() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_io::formats::exl3_storage::{Exl3Codebook, FITQ_Q2K3P5, FITQ_Q3K2P5};
        use cuteafd_loader_nemochonk::{
            families::nemochonk::{fitq2, weights::RoutedBackend},
            plan::families::nemochonk::tests::{
                flash_params_json, nano_params_json, write_fitq2_nemochonk_snapshot_with_sha,
                Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
        use serde_json::json;
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let fitq2_backend = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::FitqF32,
            tiers: vec![FITQ_Q3K2P5, FITQ_Q2K3P5],
        };

        for (label, params, core_code, want_bits, ranks) in [
            ("Nano fq6 TP1", nano_params_json(), "fq6", 6usize, 1usize),
            ("Nano fq6 TP2", nano_params_json(), "fq6", 6usize, 2usize),
            ("Flash fq6 TP1", flash_params_json(), "fq6", 6usize, 1usize),
            ("Flash fq6 TP2", flash_params_json(), "fq6", 6usize, 2usize),
            ("Nano plain8 TP2", nano_params_json(), "plain8", 8usize, 2usize),
        ] {
            let dir = tempfile::tempdir()?;
            let opts = Fitq2FixtureOpts {
                core_code,
                include_mtp: true,
                ..Default::default()
            };
            let cfg = write_fitq2_nemochonk_snapshot_with_sha(dir.path(), &params, &opts, &sha);
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let checkpoint = Checkpoint::open_view(&view)?;

            // Collect every rank-local (k, n, side, is_head) shape for this checkpoint and TP width.
            let projs = fitq2::core_projections(&cfg, &view, true, ranks)?;
            let mut shapes: BTreeSet<(usize, usize, usize, bool)> = BTreeSet::new();
            for (stem, proj) in &projs {
                let p = weights::part(&cfg, &format!("{stem}.weight")).unwrap();
                let is_mtp = p == weights::Part::MtpCore;
                let is_head = stem == "output";
                let (k, n, side) = if is_mtp || is_head {
                    (proj.shape[1], proj.stored_outputs, 1usize)
                } else {
                    match weights::share_for_mode(
                        &cfg,
                        p,
                        ranks,
                        CoreNumericsMode::Fitq2Native { bits: want_bits as u8 },
                    )
                    .unwrap()
                    {
                        weights::Share::Split => {
                            let wl = core::weight_layout(proj, 0, ranks)?;
                            let side = if wl.side == TrellisSide::Input { 2 } else { 1 };
                            (wl.shape[1], wl.shape[0], side)
                        }
                        weights::Share::Whole(_) | weights::Share::Replicated => {
                            (proj.shape[1], proj.stored_outputs, 1usize)
                        }
                    }
                };
                shapes.insert((k, n, side, is_head));
            }

            let book = if want_bits == 8 { "fitq_plain8" } else { "fitq_q4k6" };
            let mut row_policies = Vec::new();
            let mut entries = Vec::new();
            let mut seen_entries = BTreeSet::new();
            let mut push_prog = |name: String, cap: usize, k_order: Option<&str>| {
                if seen_entries.insert(name.clone()) {
                    let mut geom = json!({ "fitq_abi": 1 });
                    if let Some(order) = k_order {
                        geom["k_order"] = json!(order);
                    }
                    entries.push(json!({
                        "name": name,
                        "capacity_rows": cap,
                        "pointers": [{"name": "a"}],
                        "scalars": [{"type": "int32"}],
                        "scratch_bytes_at_capacity": {},
                        "geometry": geom,
                    }));
                }
            };
            for &(k, n, side, is_head) in &shapes {
                let out_dt = if is_head { "f32" } else { "bf16" };
                let native = format!("trellis_nemochonk_k{k}_n{n}_s{side}_{book}");
                let native_input = format!("trellis_input_k{k}_bf16_fitq2");
                let output_program = format!("trellis_output_n{n}_{out_dt}");
                row_policies.push(json!({
                    "shape": format!("nemochonk_k{k}_n{n}_s{side}"),
                    "input_features": k,
                    "output_features": n,
                    "sharded_side": side,
                    "bits": want_bits,
                    "codebook": book,
                    "native_program": native,
                    "native_input": native_input,
                    "output_program": output_program,
                }));
                push_prog(format!("dense_trellis_k6_{native}"), 4096, None);
                push_prog(format!("dense_trellis_k6_{native_input}"), 4096, Some("fitq2"));
                push_prog(format!("dense_trellis_k6_{output_program}"), 4096, None);
            }
            let manifest = json!({
                "families": {
                    "dense_trellis_k6": {
                        "abi_version": 1,
                        "fitq_abi": 1,
                        "row_policies": row_policies,
                    }
                },
                "programs": entries,
            });

            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.register_programs(&library, &entries)?;
            let programs = library.programs()?.with_manifest_value(manifest.clone())?;

            let cli_args: Vec<&str> = if ranks == 2 {
                vec!["nemochonk", "--host-cache-bytes", "0", "--device", "0", "--split-device", "1"]
            } else {
                vec!["nemochonk", "--host-cache-bytes", "0", "--device", "0"]
            };
            let args = Cli::try_parse_from(cli_args)?.args;
            let resolved = options::resolve_for_checkpoint_view(
                &args,
                &cfg,
                &view,
                true,
                2,
                &fitq2_backend,
            )?;
            assert_eq!(resolved.core_mode, CoreNumericsMode::Fitq2Native { bits: want_bits as u8 });
            assert_eq!(ffi_core_view(resolved.core_mode), NemoChonkCoreView::Original);

            let head_gpu = weights::head_rank(ranks);
            for rank in 0..ranks {
                let (names, scratch) =
                    compact_core_plan_for_rank(&programs, &cfg, &checkpoint, &resolved, rank, true)?;
                let scratch = scratch.expect("FITQ 2.0 native core must plan trellis scratch");
                assert!(!names.is_empty(), "{label} r{rank}: empty program names");
                assert!(
                    names.iter().any(|n| n.contains(book)),
                    "{label} r{rank}: expected {book} program in {names:?}"
                );
                assert!(scratch.body > 0, "{label} r{rank}: body scratch must be positive");
                if rank == head_gpu {
                    assert!(scratch.head > 0, "{label} r{rank}: head rank must own head scratch");
                    assert!(scratch.mtp > 0, "{label} r{rank}: head rank must own MTP scratch");
                } else {
                    assert_eq!(scratch.head, 0, "{label} r{rank}: non-head rank has no head scratch");
                    assert_eq!(scratch.mtp, 0, "{label} r{rank}: non-head rank has no MTP scratch");
                }
            }

            // Fail-closed refusal when any required program key is missing from PROGRAMS.json!
            let mut missing_entries = entries.clone();
            missing_entries.pop();
            let bad_manifest = json!({
                "families": manifest["families"].clone(),
                "programs": missing_entries,
            });
            let bad_fixture = Fixture::build_for_tests()?;
            let bad_library = bad_fixture.load()?;
            bad_fixture.register_programs(&bad_library, &missing_entries)?;
            let bad_programs = bad_library.programs()?.with_manifest_value(bad_manifest)?;
            let err = compact_core_plan_for_rank(
                &bad_programs,
                &cfg,
                &checkpoint,
                &resolved,
                head_gpu,
                true,
            )
            .unwrap_err();
            assert!(
                err.to_string().contains("PROGRAMS.json lacks"),
                "{label}: expected missing-program refusal, got {err:#}"
            );

            // Fail-closed refusal on pre-C5/C6 MC-FITQ program banks (`fitq_abi == 2` or
            // omitted on either `families.dense_trellis_k6` or an individual native program spec)!
            for (tag, mutate_family, mutate_prog) in [
                ("family fitq_abi=2", Some(Some(2u64)), None),
                ("family fitq_abi omitted", Some(None), None),
                ("program fitq_abi=2", None, Some(Some(2u64))),
                ("program fitq_abi omitted", None, Some(None)),
            ] {
                let mut pre_manifest = manifest.clone();
                let mut pre_entries = entries.clone();
                if let Some(fam_val) = mutate_family {
                    let obj = pre_manifest["families"]["dense_trellis_k6"]
                        .as_object_mut()
                        .unwrap();
                    match fam_val {
                        Some(v) => {
                            obj.insert("fitq_abi".into(), json!(v));
                        }
                        None => {
                            obj.remove("fitq_abi");
                        }
                    }
                }
                if let Some(prog_val) = mutate_prog {
                    for entry in &mut pre_entries {
                        if entry["name"]
                            .as_str()
                            .is_some_and(|n| n.contains(book))
                        {
                            let geom = entry["geometry"].as_object_mut().unwrap();
                            match prog_val {
                                Some(v) => {
                                    geom.insert("fitq_abi".into(), json!(v));
                                }
                                None => {
                                    geom.remove("fitq_abi");
                                }
                            }
                        }
                    }
                    pre_manifest["programs"] = json!(pre_entries);
                }
                let pre_fixture = Fixture::build_for_tests()?;
                let pre_library = pre_fixture.load()?;
                pre_fixture.register_programs(&pre_library, &pre_entries)?;
                let pre_programs = pre_library.programs()?.with_manifest_value(pre_manifest)?;
                let err = compact_core_plan_for_rank(
                    &pre_programs,
                    &cfg,
                    &checkpoint,
                    &resolved,
                    head_gpu,
                    true,
                )
                .unwrap_err();
                assert!(
                    err.to_string().contains("fitq_abi")
                        && err.to_string().contains("pre-C5/C6"),
                    "{label} ({tag}): expected pre-C5/C6 fitq_abi refusal, got {err:#}"
                );
            }

            // Fail-closed refusal when FITQ native_input omits or drifts geometry.k_order != "fitq2".
            for (tag, k_order_val) in [("k_order omitted", None), ("k_order natural", Some("natural"))] {
                let mut bad_manifest = manifest.clone();
                let mut bad_entries = entries.clone();
                for entry in &mut bad_entries {
                    if entry["name"].as_str().is_some_and(|n| n.contains("trellis_input_")) {
                        let geom = entry["geometry"].as_object_mut().unwrap();
                        match k_order_val {
                            Some(v) => {
                                geom.insert("k_order".into(), json!(v));
                            }
                            None => {
                                geom.remove("k_order");
                            }
                        }
                    }
                }
                bad_manifest["programs"] = json!(bad_entries);
                let bad_fixture = Fixture::build_for_tests()?;
                let bad_library = bad_fixture.load()?;
                bad_fixture.register_programs(&bad_library, &bad_entries)?;
                let bad_programs = bad_library.programs()?.with_manifest_value(bad_manifest)?;
                let err = compact_core_plan_for_rank(
                    &bad_programs,
                    &cfg,
                    &checkpoint,
                    &resolved,
                    head_gpu,
                    true,
                )
                .unwrap_err();
                assert!(
                    err.to_string().contains("k_order"),
                    "{label} ({tag}): expected k_order refusal, got {err:#}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn fitq2_native_compact_core_plan_validates_fused_program_srow_bytes() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_io::formats::exl3_storage::{Exl3Codebook, FITQ_Q2K3P5, FITQ_Q3K2P5};
        use cuteafd_loader_nemochonk::{
            families::nemochonk::{fitq2, weights::RoutedBackend},
            plan::families::nemochonk::tests::{
                nano_params_json, write_fitq2_nemochonk_snapshot_with_sha, Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
        use serde_json::json;
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let fitq2_backend = RoutedBackend::Exl3 {
            codebook: Exl3Codebook::FitqF32,
            tiers: vec![FITQ_Q3K2P5, FITQ_Q2K3P5],
        };

        let ranks = 2usize;
        let want_bits = 8usize;
        let book = "fitq_plain8";
        let dir = tempfile::tempdir()?;
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            dir.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts {
                core_code: "plain8",
                include_mtp: true,
                ..Default::default()
            },
            &sha,
        );
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let checkpoint = Checkpoint::open_view(&view)?;

        let projs = fitq2::core_projections(&cfg, &view, true, ranks)?;
        let mut shapes: BTreeSet<(usize, usize, usize, bool)> = BTreeSet::new();
        for (stem, proj) in &projs {
            let p = weights::part(&cfg, &format!("{stem}.weight")).unwrap();
            let is_mtp = p == weights::Part::MtpCore;
            let is_head = stem == "output";
            let (k, n, side) = if is_mtp || is_head {
                (proj.shape[1], proj.stored_outputs, 1usize)
            } else {
                match weights::share_for_mode(
                    &cfg,
                    p,
                    ranks,
                    CoreNumericsMode::Fitq2Native { bits: want_bits as u8 },
                )
                .unwrap()
                {
                    weights::Share::Split => {
                        let wl = core::weight_layout(proj, 0, ranks)?;
                        let side = if wl.side == TrellisSide::Input { 2 } else { 1 };
                        (wl.shape[1], wl.shape[0], side)
                    }
                    weights::Share::Whole(_) | weights::Share::Replicated => {
                        (proj.shape[1], proj.stored_outputs, 1usize)
                    }
                }
            };
            shapes.insert((k, n, side, is_head));
        }

        let mut row_policies = Vec::new();
        let mut entries = Vec::new();
        let mut seen_entries = BTreeSet::new();
        let mut push_prog = |name: String, cap: usize, k_order: Option<&str>| {
            if seen_entries.insert(name.clone()) {
                let mut geom = json!({ "fitq_abi": 1 });
                if let Some(order) = k_order {
                    geom["k_order"] = json!(order);
                }
                entries.push(json!({
                    "name": name,
                    "capacity_rows": cap,
                    "pointers": [{"name": "a"}],
                    "scalars": [{"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": geom,
                }));
            }
        };

        let mut fused_bf16_full: Option<String> = None;
        let mut fused_f32_full: Option<String> = None;
        for &(k, n, side, is_head) in &shapes {
            let out_dt = if is_head { "f32" } else { "bf16" };
            let native = format!("trellis_nemochonk_k{k}_n{n}_s{side}_{book}");
            let native_input = format!("trellis_input_k{k}_bf16_fitq2");
            let output_program = format!("trellis_output_n{n}_{out_dt}");
            let mut policy = json!({
                "shape": format!("nemochonk_k{k}_n{n}_s{side}"),
                "input_features": k,
                "output_features": n,
                "sharded_side": side,
                "bits": want_bits,
                "codebook": book,
                "native_program": native,
                "native_input": native_input,
                "output_program": output_program,
            });
            push_prog(format!("dense_trellis_k6_{native}"), 4096, None);
            push_prog(format!("dense_trellis_k6_{native_input}"), 4096, Some("fitq2"));
            push_prog(format!("dense_trellis_k6_{output_program}"), 4096, None);

            // Attach a fused program to one BF16 body policy and one F32 head policy (`side == 1`).
            if !is_head && fused_bf16_full.is_none() {
                let fused = format!("{native}_fused");
                policy["fused_program"] = json!(fused);
                let full = format!("dense_trellis_k6_{fused}");
                push_prog(full.clone(), 4096, None);
                fused_bf16_full = Some(full);
            }
            if is_head && side == 1 && fused_f32_full.is_none() {
                let fused = format!("{native}_fused_f32");
                policy["fused_f32_program"] = json!(fused);
                let full = format!("dense_trellis_k6_{fused}");
                push_prog(full.clone(), 4096, None);
                fused_f32_full = Some(full);
            }
            row_policies.push(policy);
        }
        let fused_bf16_full = fused_bf16_full.expect("selected BF16 fused program");
        let fused_f32_full = fused_f32_full.expect("selected F32 fused program");

        let manifest = json!({
            "families": {
                "dense_trellis_k6": {
                    "abi_version": 1,
                    "fitq_abi": 1,
                    "row_policies": row_policies,
                }
            },
            "programs": entries,
        });

        let args = Cli::try_parse_from([
            "nemochonk",
            "--host-cache-bytes",
            "0",
            "--device",
            "0",
            "--split-device",
            "1",
        ])?
        .args;
        let resolved =
            options::resolve_for_checkpoint_view(&args, &cfg, &view, true, 2, &fitq2_backend)?;
        assert_eq!(resolved.core_mode, CoreNumericsMode::Fitq2Native { bits: 8 });

        let head_gpu = weights::head_rank(ranks);

        // Baseline: family, native and fused specs all use ABI 1.
        {
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.register_programs(&library, &entries)?;
            let programs = library.programs()?.with_manifest_value(manifest.clone())?;
            let (names, scratch) =
                compact_core_plan_for_rank(&programs, &cfg, &checkpoint, &resolved, head_gpu, true)?;
            assert!(scratch.is_some());
            assert!(
                names.contains(&fused_bf16_full),
                "expected BF16 fused program {fused_bf16_full} in planned names"
            );
            assert!(
                names.contains(&fused_f32_full),
                "expected F32 fused program {fused_f32_full} in planned names"
            );
        }

        // Mutate ONLY the selected fused program's `geometry.fitq_abi` (leaving
        // `families.dense_trellis_k6.fitq_abi == 1` and every native spec at `1`),
        // testing both `2` and omitted (`None`) on both BF16 `fused_program` and F32 `fused_f32_program`.
        for (target_label, target_name) in [
            ("BF16 fused_program", fused_bf16_full.as_str()),
            ("F32 fused_f32_program", fused_f32_full.as_str()),
        ] {
            for (val_label, mutate_val) in [("2", Some(2u64)), ("omitted", None)] {
                let mut mutated_entries = entries.clone();
                let mut mutated_count = 0usize;
                for entry in &mut mutated_entries {
                    if entry["name"].as_str() == Some(target_name) {
                        let geom = entry["geometry"].as_object_mut().unwrap();
                        match mutate_val {
                            Some(v) => {
                                geom.insert("fitq_abi".into(), json!(v));
                            }
                            None => {
                                geom.remove("fitq_abi");
                            }
                        }
                        mutated_count += 1;
                    }
                }
                assert_eq!(mutated_count, 1, "{target_label}: expected exactly one fused spec");
                let mut mutated_manifest = manifest.clone();
                mutated_manifest["programs"] = json!(mutated_entries);
                // Confirm family and all native specs remain at ABI 1.
                assert_eq!(
                    mutated_manifest["families"]["dense_trellis_k6"]["fitq_abi"],
                    json!(1)
                );

                let fixture = Fixture::build_for_tests()?;
                let library = fixture.load()?;
                fixture.register_programs(&library, &mutated_entries)?;
                let programs = library.programs()?.with_manifest_value(mutated_manifest)?;
                let err = compact_core_plan_for_rank(
                    &programs,
                    &cfg,
                    &checkpoint,
                    &resolved,
                    head_gpu,
                    true,
                )
                .unwrap_err();
                let msg = err.to_string();
                assert!(
                    msg.contains("fused program")
                        && msg.contains(target_name)
                        && msg.contains("fitq_abi")
                        && msg.contains("pre-C5/C6"),
                    "{target_label} (fitq_abi={val_label}): expected fused pre-C5/C6 refusal naming {target_name}, got: {msg}"
                );
            }
        }
        Ok(())
    }
}
