//! Binding and fail-closed validation of all NemoChonk SparkInfer AOT coordinator programs
//! via `cuteafd_ffi::nemochonk` (#972).
use super::{
    options::Resolved,
    weights::{GdpQkv, LinearWeight, RankWeights},
};
use crate::shared::{
    dense_trellis::{input_classes, CoreWeights, Projection, ProjectionLayout, ProjectionScratch},
    memory::{device::Device, Tag},
    prefix::view,
    qwen::{self, RecurrentGeometry},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout};
use cuteafd_ffi::{
    dense_trellis::{
        fitq_a8_decode_scratch_bytes, A8Stack, A8StackBuffers, DenseTrellisPolicy, DispatchStep,
        InputStep, TrellisDType, FITQ_A8_DECODE_MAX_ROWS, FITQ_A8_DECODE_STRIPED_MAX_ROWS,
    },
    draft_projection::{ProjectionOutput, ProjectionSchedule},
    expert_usage::UsagePhase,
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
    programs::{ProgramSpec, Programs},
    CuteafdDeviceBuffer as Buffer,
};
use cuteafd_loader_io::formats::{dense_trellis::TrellisSide, exl3_storage::{core_width, Exl3Codebook}};
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache,
    config::{BlockMixer, CoreNumericsMode, NemoChonkConfig},
    core, fitq2, weights, workspace,
};
use cuteafd_loader_placement::{
    family_options::NemoChonkKvFormats,
    formats::trellis_core::ProjectionScratchLayout,
    plan::{checkpoint::Checkpoint, fitq_decode, fitq_prefill},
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

/// Both target and native MTP use full-width sparse attention on each owning rank.
struct RowKv {
    format: NemoChonkKvFormat,
    reader: NemoChonkMqaDescriptor,
    rows: usize,
}

impl RowKv {
    fn new(heads: usize, format: NemoChonkKvFormat, rows: usize) -> Result<Self> {
        let reader = NemoChonkMqaDescriptor::new(heads, format, nemochonk::PAGE_SIZE, nemochonk::INDEX_TOPK)?;
        Ok(Self { format, reader, rows })
    }

    fn draft(geom: NemoChonkGeometry, resolved: &Resolved) -> Result<Self> {
        Self::new(geom.variant().full_dsa_q_heads(), kv_format_draft(resolved.kv.draft)?, resolved.decode_rows)
    }

    fn writer(&self) -> Result<String> {
        Ok(NemoChonkMqaDescriptor::kv_write_program_name(
            self.format, nemochonk::PAGE_SIZE, NemoChonkSlotDtype::Int64, false,
        )?)
    }

    fn readers(&self, target: bool) -> impl Iterator<Item = (NemoChonkMqaMode, usize)> {
        std::iter::once((NemoChonkMqaMode::Decode, self.rows))
            .chain(target.then_some((NemoChonkMqaMode::Prefill, nemochonk::PREFILL_ROWS)))
    }

    fn reader_name(&self, mode: NemoChonkMqaMode, rows: usize) -> Result<String> {
        Ok(self.reader.attention_program_name(mode, NemoChonkSelectionMode::Sparse, rows, false)?)
    }

    fn names(&self, target: bool) -> Result<Vec<String>> {
        let mut names = vec![self.writer()?];
        for (mode, rows) in self.readers(target) {
            names.push(self.reader_name(mode, rows)?);
        }
        Ok(names)
    }

    fn validate<S: std::borrow::Borrow<ProgramSpec>>(
        &self, spec: impl Fn(&str) -> Result<S>, stride: usize, target: bool,
    ) -> Result<()> {
        let write = self.writer()?;
        let writer = NemoChonkKvCacheWrite::validate_spec(
            spec(&write)?.borrow(), self.format, nemochonk::PAGE_SIZE, NemoChonkSlotDtype::Int64, false,
        ).with_context(|| format!("invalid {write}"))?;
        for (mode, rows) in self.readers(target) {
            let name = self.reader_name(mode, rows)?;
            let reader = NemoChonkSparseMqa::validate_spec(
                spec(&name)?.borrow(), self.reader, mode, NemoChonkSelectionMode::Sparse, rows, false,
            ).with_context(|| format!("invalid {name}"))?;
            ensure!(
                writer.page_bytes == stride && reader.page_bytes == stride && writer.capacity >= rows,
                "{write} / {name} expect {stride} B pages and {rows} rows, writer has {} B / {} rows, reader has {} B",
                writer.page_bytes, writer.capacity, reader.page_bytes
            );
        }
        Ok(())
    }
}

/// Inspect only active coordinator exports before stopping a server. TP2 assigns whole
/// attention layers, so a single rank gives the same per-layer page stride and head count.
pub fn check_k1_manifest(
    cfg: &NemoChonkConfig, rows: usize, dsa: GqaRowServingLayout, i8_draft: bool,
    manifest: &serde_json::Value,
) -> Result<()> {
    use cuteafd_loader_placement::placement::inventory::ProgramEntry;
    let programs = manifest["programs"].as_array().context("invalid NemoChonk program manifest")?;
    let spec = |name: &str| -> Result<ProgramSpec> {
        let mut matches = programs.iter().filter(|entry| entry["name"] == name);
        let entry = matches.next().with_context(|| format!("missing coordinator export {name}"))?;
        ensure!(matches.next().is_none(), "duplicate coordinator export {name}");
        Ok(ProgramEntry::from_manifest(entry).with_context(|| format!("invalid {name}"))?.spec)
    };
    if NemoChonkKvFormats::is_k1_target(dsa) {
        let pages = cache::DsaPages::new(cfg, 0, 1, dsa)?;
        RowKv::new(cfg.n_heads, kv_format_dsa(dsa)?, rows)?
            .validate(spec, usize::try_from(pages.kv_page_stride)?, true)?;
    }
    if i8_draft {
        let pages = cache::MtpPages::new(cfg, GqaPlaneKvLayout::I8)?.context("missing MTP layer")?;
        RowKv::new(cfg.n_heads, NemoChonkKvFormat::I8, rows)?
            .validate(spec, usize::try_from(pages.kv_page_bytes())?, false)?;
    }
    Ok(())
}

/// Validate every target rank before Spark admission, module loading or weight upload.
pub(super) fn check_dsa_kv(
    programs: &Programs<'_>, cfg: &NemoChonkConfig, resolved: &Resolved, rank: usize,
) -> Result<()> {
    if !NemoChonkKvFormats::is_k1_target(resolved.kv.dsa) {
        return Ok(());
    }
    let pages = cache::DsaPages::new(cfg, rank, resolved.ranks(), resolved.kv.dsa)?;
    RowKv::new(cfg.n_heads, kv_format_dsa(resolved.kv.dsa)?, resolved.decode_rows)?
        .validate(|name| programs.spec(name), usize::try_from(pages.kv_page_stride)?, true)
}

pub(super) fn check_mtp_kv(
    programs: &Programs<'_>,
    cfg: &NemoChonkConfig,
    resolved: &Resolved,
) -> Result<()> {
    let plan = RowKv::draft(geometry(cfg, resolved.ranks())?, resolved)?;
    let pages = cache::MtpPages::new(cfg, resolved.kv.draft)?.context("missing MTP layer")?;
    plan.validate(|name| programs.spec(name), usize::try_from(pages.kv_page_bytes())?, false)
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
    let target = RowKv::new(q_heads, dsa_kv, decode_cap)?;
    if let Some(layout) = dsa_kv.bms() {
        ensure!(
            !resolved.decode_graphs && decode_cap == nemochonk::DECODE_ROWS && resolved.mtp == 0,
            "private NemoChonk BMS requires eager M64 target-only execution"
        );
        names.extend(nemochonk::bms::bms_writer_names(layout));
        for (mode, rows) in target.readers(true) {
            names.insert(target.reader_name(mode, rows)?);
        }
    } else {
        names.extend(target.names(true)?);
    }
    if resolved.mtp > 0 {
        names.extend(RowKv::draft(geom, resolved)?.names(false)?);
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
/// `fp8-compact`) and native FITQ 2.0 per-projection codes: returns the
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
            let dense_a8_decode = resolved.core_mode.is_fitq2_native()
                && resolved.fitq_decode.core == fitq_decode::Policy::Int8;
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
            if dense_a8_decode {
                let fitq2_manifest = checkpoint
                    .view
                    .as_ref()
                    .and_then(|v| v.fitq2())
                    .context("NemoChonk FITQ 2.0 dense INT8 decode requires a FITQ 2.0 checkpoint manifest")?;
                fitq2::check_manifest_stack_signs(cfg, fitq2_manifest)?;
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
                if is_mtp && rank != head_gpu {
                    continue;
                }
                let (k, n, side) = if is_mtp {
                    (proj.shape[1], proj.stored_outputs, 1usize)
                } else {
                    let Some(sh) = weights::share_for_compact(
                        cfg,
                        p,
                        ranks,
                        resolved.core_mode,
                        compact.contains_key("output"),
                    ) else {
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
                let prefill_bytes = if resolved.dense_a8_prefill && !is_head && !is_mtp {
                    let name = policy.a8_program.as_ref()
                        .with_context(|| format!("missing NemoChonk dense INT8 prefill for {stem}. Rebuild with dense A8 programs or set EXL3_PREFILL=core:exact"))?;
                    let spec = programs.spec(name)?;
                    ensure!(
                        spec.geometry.get("fitq_abi").and_then(serde_json::Value::as_u64) == Some(1),
                        "NemoChonk dense INT8 prefill {name} requires geometry.fitq_abi=1 for {stem}"
                    );
                    let bytes = cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(workspace::A8_PREFILL_ROWS, k)?;
                    ensure!(spec.capacity_rows as usize == workspace::A8_PREFILL_ROWS
                        && spec.scratch.get("scratch") == Some(&(bytes as u64)),
                        "invalid dense INT8 prefill capacity or scratch for {stem}");
                    names.insert(name.clone());
                    Some(bytes)
                } else { None };
                let decode_bytes = if dense_a8_decode && !is_head {
                    let a8d = policy.a8_decode.as_ref().with_context(|| {
                        format!(
                            "PROGRAMS.json lacks NemoChonk FITQ 2.0 dense INT8 decode policy for {stem} \
                             (K={k}, N={n}, side={side}, K{width}, {book}); build with nemochonk, \
                             nemochonk_nano, or nemochonk_flash in CUTEAFD_FITQ_A8_DECODE or set EXL3_DECODE=exact"
                        )
                    })?;
                    for req in [a8d.input.as_str(), a8d.core.as_str()] {
                        ensure!(
                            programs.contains(req),
                            "PROGRAMS.json lacks NemoChonk FITQ 2.0 dense INT8 decode program {req} for {stem}"
                        );
                        names.insert(req.to_owned());
                    }
                    let a8_in = programs.spec(&a8d.input)?;
                    let a8_core = programs.spec(&a8d.core)?;
                    let a8_abi = a8_core.geometry.get("fitq_abi").and_then(serde_json::Value::as_u64);
                    ensure!(
                        a8_abi == Some(1),
                        "NemoChonk FITQ 2.0 dense INT8 decode program {} has geometry.fitq_abi={a8_abi:?}; \
                         expected ABI 1 (FP32 s_row)",
                        a8d.core
                    );
                    let cap = a8_core.capacity_rows as usize;
                    let striped_cap = if cap == FITQ_A8_DECODE_MAX_ROWS {
                        FITQ_A8_DECODE_STRIPED_MAX_ROWS
                    } else {
                        cap
                    };
                    ensure!(
                        a8_in.capacity_rows as usize == cap
                            && (1..=FITQ_A8_DECODE_MAX_ROWS).contains(&cap)
                            && decode_rows <= striped_cap,
                        "NemoChonk FITQ 2.0 dense INT8 decode program {} capacity {cap} (striped {striped_cap}) \
                         does not cover DECODE_ROWS={decode_rows}",
                        a8d.core
                    );
                    let owner = a8_in
                        .geometry
                        .get("output_features")
                        .and_then(serde_json::Value::as_u64)
                        .and_then(|v| usize::try_from(v).ok())
                        .with_context(|| format!("{} lacks output_features", a8d.input))?;
                    let expected_a8_scratch = fitq_a8_decode_scratch_bytes(cap, k, owner)?;
                    let a8_scratch = usize::try_from(
                        *a8_in
                            .scratch
                            .get("scratch")
                            .with_context(|| format!("{} lacks scratch extent", a8d.input))?,
                    )?;
                    ensure!(
                        a8_scratch == expected_a8_scratch,
                        "NemoChonk FITQ 2.0 dense INT8 decode input {} scratch {a8_scratch} B \
                         differs from formula {expected_a8_scratch} B",
                        a8d.input
                    );
                    Some(a8_scratch)
                } else { None };
                let layout = if let Some(bytes) = prefill_bytes {
                    workspace::dense_prefill_layout(
                        k, n, decode_rows, rows, fused.is_some(), book, width, bytes, decode_bytes,
                    )?
                } else {
                    let exact = ProjectionScratchLayout::for_exact_core(k, n, rows, fused.is_some(), book, width)?;
                    match decode_bytes {
                        Some(bytes) => exact.with_a8_decode(bytes)?,
                        None => exact,
                    }
                };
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
            if dense_a8_decode {
                if let Some(body_layout) = body.as_mut() {
                    let required = fitq2::gdp_stacks(cfg, ranks, |stem| compact.get(stem).map(|p| p.bits))?;
                    for (marker, stack_key) in required {
                        let bits = core_width(marker);
                        let book = stack_key.codebook();
                        let stack_rows = decode_rows
                            .min(body_layout.rows)
                            .min(FITQ_A8_DECODE_MAX_ROWS);
                        let family_meta = programs.family_metadata("dense_trellis_k6")?;
                        let stacks = family_meta
                            .get("a8_decode_stacks")
                            .and_then(serde_json::Value::as_array)
                            .with_context(|| {
                                format!(
                                    "PROGRAMS.json lacks families.dense_trellis_k6.a8_decode_stacks \
                                     for NemoChonk stacked GDP INT8 decode K{} N{:?} ({book}); \
                                     build with nemochonk, nemochonk_nano, or nemochonk_flash in \
                                     CUTEAFD_FITQ_A8_DECODE or set EXL3_DECODE=exact",
                                    stack_key.input(),
                                    stack_key.widths()
                                )
                            })?;
                        let want_widths = serde_json::json!(stack_key.widths());
                        let record = stacks
                            .iter()
                            .find(|row| {
                                row["input_features"].as_u64() == Some(stack_key.input() as u64)
                                    && row["output_widths"] == want_widths
                                    && row["bits"].as_u64() == Some(bits as u64)
                                    && row["codebook"].as_str() == Some(book)
                            })
                            .with_context(|| {
                                format!(
                                    "PROGRAMS.json lacks NemoChonk stacked GDP INT8 decode record \
                                     for K{} N{:?} ({book}); build with nemochonk, nemochonk_nano, \
                                     or nemochonk_flash in CUTEAFD_FITQ_A8_DECODE or set EXL3_DECODE=exact",
                                    stack_key.input(),
                                    stack_key.widths()
                                )
                            })?;
                        let owner = record["input_owner"]
                            .as_u64()
                            .and_then(|v| usize::try_from(v).ok())
                            .context("stacked GDP INT8 decode record lacks input_owner")?;
                        let prog_name = |field: &str| -> Result<String> {
                            let stem = record[field]
                                .as_str()
                                .filter(|s| !s.is_empty())
                                .with_context(|| format!("stacked GDP INT8 decode record lacks {field}"))?;
                            Ok(format!("dense_trellis_k6_{stem}"))
                        };
                        let in_name = prog_name("input_program")?;
                        let core_name = prog_name("core_program")?;
                        let out_name = prog_name("output_program")?;
                        for req in [&in_name, &core_name, &out_name] {
                            ensure!(
                                programs.contains(req),
                                "PROGRAMS.json lacks NemoChonk stacked GDP INT8 decode program {req}"
                            );
                            names.insert(req.clone());
                        }
                        let in_spec = programs.spec(&in_name)?;
                        let core_spec = programs.spec(&core_name)?;
                        let out_spec = programs.spec(&out_name)?;
                        ensure!(
                            core_spec.geometry.get("fitq_abi").and_then(serde_json::Value::as_u64)
                                == Some(1),
                            "NemoChonk stacked GDP INT8 decode program {core_name} requires fitq_abi == 1"
                        );
                        let cap = core_spec.capacity_rows as usize;
                        ensure!(
                            in_spec.capacity_rows as usize == cap
                                && out_spec.capacity_rows as usize == cap
                                && (1..=FITQ_A8_DECODE_MAX_ROWS).contains(&cap)
                                && stack_rows <= cap,
                            "NemoChonk stacked GDP INT8 decode program {core_name} capacity {cap} \
                             does not cover {stack_rows} rows"
                        );
                        let expected_scratch =
                            fitq_a8_decode_scratch_bytes(cap, stack_key.input(), owner)?;
                        ensure!(
                            in_spec.scratch.get("scratch").copied() == Some(expected_scratch as u64),
                            "NemoChonk stacked GDP INT8 decode input {in_name} scratch differs from {expected_scratch} B"
                        );
                        body_layout.cover_a8_decode_stack(
                            stack_rows,
                            stack_key.output(),
                            expected_scratch,
                        )?;
                    }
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
/// (`nemochonk.r0.trellis.scratch`, `nemochonk.head.trellis.scratch`, or `nemochonk.mtp.trellis.scratch`;
/// a split head has one on each card).
pub struct TrellisPrograms<'a> {
    body: BTreeMap<TrellisKey, Projection<'a>>,
    body_scratch: Option<ProjectionScratch<'a>>,
    head: Option<(Projection<'a>, ProjectionScratch<'a>)>,
    a8_decode: bool,
    gdp_stacks: BTreeMap<usize, A8Stack<'a>>,
    /// Resident weight `suh.buffer.ptr as usize` -> equivalence class sharing `(input_program, suh bytes)`
    /// for safe [`InputStep::Reuse`] across sibling matrices (e.g. DSA `wq -> wk -> wv`).
    ingress: BTreeMap<usize, usize>,
}

impl<'a> TrellisPrograms<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn bind_trunk(
        rank: usize,
        device: Device<'a>,
        programs: &'a Programs<'a>,
        cfg: &NemoChonkConfig,
        weights: &RankWeights<'a>,
        body_rows: usize,
        head_rows: usize,
        a8_decode: bool,
        a8_prefill: bool,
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
                let owner = weights::head_owner(rank, weights.ranks, "trellis.scratch");
                let scratch = layout.allocate_packed(
                    device,
                    Tag::workspace(cuteafd_ffi::memory_ledger::intern(&owner)),
                )?;
                head = Some((proj, scratch));
            } else {
                if !body.contains_key(&k) {
                    let mut proj = Projection::load_geometry_bits(
                        programs,
                        k.0,
                        k.1,
                        k.2,
                        k.4,
                        k.3,
                        body_rows,
                        TrellisDType::Bf16,
                    )?;
                    let decode_bytes = if a8_decode {
                        proj.bind_a8_decode(programs)?;
                        Some(proj.program.a8_decode_scratch_bytes()
                            .context("bound FITQ A8 decode projection missing scratch")?)
                    } else { None };
                    let next = if a8_prefill {
                        proj.program.bind_a8(programs)?;
                        let bytes = proj.program.a8_scratch_bytes().context("missing dense INT8 prefill scratch")?;
                        let layout = workspace::dense_prefill_layout(
                            k.0, k.1, head_rows, body_rows, proj.program.has_fused(), k.3, k.4, bytes, decode_bytes,
                        )?;
                        ProjectionLayout { extents: layout.extents, rows: layout.rows }
                    } else {
                        let exact = ProjectionLayout::new(&proj.program, body_rows)?;
                        if let Some(bytes) = decode_bytes {
                            let layout = ProjectionScratchLayout { extents: exact.extents, rows: exact.rows }
                                .with_a8_decode(bytes)?;
                            ProjectionLayout { extents: layout.extents, rows: layout.rows }
                        } else { exact }
                    };
                    match &mut body_layout {
                        Some(acc) => acc.merge(&next)?,
                        None => body_layout = Some(next),
                    }
                    body.insert(k, proj);
                }
            }
        }
        let mut gdp_stacks = BTreeMap::new();
        if a8_decode {
            if let Some(acc) = body_layout.as_mut() {
                let required = fitq2::gdp_stacks(cfg, weights.ranks, |stem| weights.trellis_marker(stem))?;
                for (marker, stack_key) in required {
                    let stack_rows = head_rows.min(acc.rows).min(FITQ_A8_DECODE_MAX_ROWS);
                    let stack = A8Stack::load(programs, stack_key, stack_rows)?;
                    let mut layout = ProjectionScratchLayout {
                        extents: acc.extents.clone(),
                        rows: acc.rows,
                    };
                    layout.cover_a8_decode_stack(
                        stack_rows,
                        stack.key().output(),
                        stack.scratch_bytes(),
                    )?;
                    acc.extents = layout.extents;
                    gdp_stacks.insert(marker, stack);
                }
            }
        }
        let ingress = if a8_decode {
            let entries: Vec<(&CoreWeights<'a>, &str)> = weights
                .trellis_weights()
                .iter()
                .enumerate()
                .filter(|&(idx, _)| Some(idx) != head_idx)
                .map(|(_, w)| {
                    let k = trellis_key(w);
                    let prog = body
                        .get(&k)
                        .with_context(|| format!("missing bound dense trellis projection {k:?}"))?
                        .program
                        .input_program(DispatchStep::Decode);
                    Ok((w, prog))
                })
                .collect::<Result<_>>()?;
            let classes = device.run(|| input_classes(device.library, entries))?;
            if !gdp_stacks.is_empty() {
                for block in &cfg.blocks {
                    if !matches!(block.mixer, BlockMixer::Gdp) {
                        continue;
                    }
                    let gw = weights.gdp(cfg, block.mixer_sublayer)?;
                    let GdpQkv::Split { wq, wk, wv } = gw.qkv else {
                        bail!(
                            "layers.{}.attention: stacked GDP INT8 decode requires split trellis (wq, wk, wv, wo_gate)",
                            block.mixer_sublayer
                        );
                    };
                    let mut group = Vec::with_capacity(4);
                    for (leaf, lin) in [("wq", wq), ("wk", wk), ("wv", wv), ("wo_gate", gw.wo_gate)] {
                        let LinearWeight::Trellis { index, .. } = lin else {
                            bail!(
                                "layers.{}.attention.{leaf}: stacked GDP INT8 decode requires trellis weight",
                                block.mixer_sublayer
                            );
                        };
                        let w = weights.trellis_weight(index)?;
                        let cls = classes
                            .get(&(w.suh.buffer.ptr as usize))
                            .copied()
                            .with_context(|| {
                                format!(
                                    "layers.{}.attention.{leaf}: missing FITQ input equivalence class",
                                    block.mixer_sublayer
                                )
                            })?;
                        group.push((w.bits, cls));
                    }
                    if group.iter().any(|&(bits, _)| bits != group[0].0) {
                        continue;
                    }
                    ensure!(
                        group.iter().all(|&c| c == group[0]),
                        "layers.{}.attention: stacked GDP INT8 decode requires identical input signs (suh) \
                         across (wq, wk, wv, wo_gate)",
                        block.mixer_sublayer
                    );
                }
            }
            classes
        } else {
            BTreeMap::new()
        };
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
            a8_decode,
            gdp_stacks,
            ingress,
        })
    }

    pub fn bind_mtp(
        device: Device<'a>,
        programs: &'a Programs<'a>,
        weights: &RankWeights<'a>,
        decode_rows: usize,
        a8_decode: bool,
    ) -> Result<Self> {
        let mut body = BTreeMap::new();
        let mut body_layout: Option<ProjectionLayout> = None;
        for w in weights.trellis_weights() {
            let k = trellis_key(w);
            if !body.contains_key(&k) {
                let mut proj = Projection::load_geometry_bits(
                    programs,
                    k.0,
                    k.1,
                    k.2,
                    k.4,
                    k.3,
                    decode_rows,
                    TrellisDType::Bf16,
                )?;
                let mut next = ProjectionLayout::new(&proj.program, decode_rows)?;
                if a8_decode {
                    proj.bind_a8_decode(programs)?;
                    let a8_scratch = proj
                        .program
                        .a8_decode_scratch_bytes()
                        .context("bound MTP FITQ A8 decode projection missing scratch")?;
                    let extended = ProjectionScratchLayout {
                        extents: next.extents,
                        rows: next.rows,
                    }
                    .with_a8_decode(a8_scratch)?;
                    next = ProjectionLayout {
                        extents: extended.extents,
                        rows: extended.rows,
                    };
                }
                match &mut body_layout {
                    Some(acc) => acc.merge(&next)?,
                    None => body_layout = Some(next),
                }
                body.insert(k, proj);
            }
        }
        let ingress = if a8_decode {
            let entries: Vec<(&CoreWeights<'a>, &str)> = weights
                .trellis_weights()
                .iter()
                .map(|w| {
                    let k = trellis_key(w);
                    let prog = body
                        .get(&k)
                        .with_context(|| format!("missing bound MTP dense trellis projection {k:?}"))?
                        .program
                        .input_program(DispatchStep::Decode);
                    Ok((w, prog))
                })
                .collect::<Result<_>>()?;
            device.run(|| input_classes(device.library, entries))?
        } else {
            BTreeMap::new()
        };
        let body_scratch = body_layout
            .map(|l| l.allocate_packed(device, Tag::drafter_workspace("nemochonk.mtp.trellis.scratch")))
            .transpose()?;
        Ok(Self {
            body,
            body_scratch,
            head: None,
            a8_decode,
            gdp_stacks: BTreeMap::new(),
            ingress,
        })
    }

    pub fn has_a8_decode(&self) -> bool {
        self.a8_decode
    }

    pub fn has_gdp_stack(&self) -> bool {
        !self.gdp_stacks.is_empty()
    }

    pub fn body_scratch_bytes(&self) -> usize {
        self.body_scratch
            .as_ref()
            .and_then(|s| s._owners.get("projection arena"))
            .map_or(0, |a| a.buffer.bytes)
    }

    /// Borrowed `ws.plane("scratch")` bytes needed for stacked 4-matrix GDP output (`rows * sum(widths) * 2`)
    /// when a GDP stack is bound; checked at startup by [`PhasePrograms::scratch_needs`].
    pub fn gdp_stack_output_bytes(&self, rows: usize) -> Option<usize> {
        let stack = self.gdp_stacks.values().next()?;
        rows.checked_mul(stack.key().output())
            .and_then(|v| v.checked_mul(2))
    }

    /// Whether `cur` can safely take [`InputStep::Reuse`] immediately after `prev` on the same
    /// input buffer (e.g. DSA `wq -> wk -> wv` and MTP catchup `wk -> wv`), skipping duplicate
    /// INT8 input rotation+quantization with zero numerical change.
    pub fn can_reuse_input(
        &self,
        prev: &CoreWeights<'_>,
        cur: &CoreWeights<'_>,
        rows: usize,
        decode: bool,
    ) -> bool {
        if !self.a8_decode
            || !decode
            || rows == 0
            || rows > FITQ_A8_DECODE_MAX_ROWS
            || prev.side != TrellisSide::Output
        {
            return false;
        }
        let Some(&prev_class) = self.ingress.get(&(prev.suh.buffer.ptr as usize)) else {
            return false;
        };
        let Some(&cur_class) = self.ingress.get(&(cur.suh.buffer.ptr as usize)) else {
            return false;
        };
        if prev_class != cur_class {
            return false;
        }
        self.body.get(&trellis_key(cur)).is_some_and(|proj| {
            proj.program.policy().side == 1 && proj.program.reuses_input(DispatchStep::Decode)
        })
    }

    /// Launch NemoChonk's 4-matrix GDP ingress stack `(wq, wk, wv, wo_gate)` in one stacked INT8
    /// decode sequence (3 kernels for `1..=64` rows; 2 stripes of 3 kernels for `65..=128` rows).
    /// Returns `Ok(false)` when stacked launch does not apply (no stack bound).
    pub fn launch_gdp_qkvg_stack(
        &self,
        matrices: [&CoreWeights<'_>; 4],
        rows: usize,
        input: Buffer,
        output: Buffer,
        stream: *mut c_void,
    ) -> Result<bool> {
        if !self.a8_decode {
            return Ok(false);
        }
        let marker = matrices[0].bits;
        if matrices.iter().any(|w| w.bits != marker) {
            return Ok(false);
        }
        let Some(stack) = self.gdp_stacks.get(&marker) else {
            return Ok(false);
        };
        let key = stack.key();
        ensure!(
            rows > 0 && rows <= FITQ_A8_DECODE_STRIPED_MAX_ROWS,
            "stacked GDP INT8 decode rows {rows} outside 1..={FITQ_A8_DECODE_STRIPED_MAX_ROWS}"
        );
        for (i, w) in matrices.iter().enumerate() {
            ensure!(
                w.side == TrellisSide::Output
                    && w.shape == [key.widths()[i], key.input()]
                    && w.codebook.native_name(w.bits) == key.codebook(),
                "stacked GDP INT8 decode matrix {i} geometry/codebook {:?} disagrees with {:?}",
                w.shape,
                key
            );
        }
        let first_cls = self
            .ingress
            .get(&(matrices[0].suh.buffer.ptr as usize))
            .copied()
            .context("stacked GDP INT8 decode missing input equivalence class")?;
        ensure!(
            matrices[1..].iter().all(|w| {
                self.ingress.get(&(w.suh.buffer.ptr as usize)).copied() == Some(first_cls)
            }),
            "stacked GDP INT8 decode matrices do not share identical input signs (suh)"
        );
        let scratch = self
            .body_scratch
            .as_ref()
            .context("dense trellis body scratch not allocated")?;
        let a8_decode = *scratch
            .buffers
            .get("a8_decode")
            .context("stacked GDP INT8 decode scratch lacks a8_decode plane")?;
        let accumulator = *scratch
            .buffers
            .get("accumulator")
            .context("stacked GDP INT8 decode scratch lacks accumulator plane")?;
        let payloads = matrices.map(|w| w.payload.buffer);
        let svhs = matrices.map(|w| w.svh.buffer);
        if rows <= FITQ_A8_DECODE_MAX_ROWS {
            stack.launch(
                rows,
                A8StackBuffers {
                    input,
                    suh: matrices[0].suh.buffer,
                    payloads: &payloads,
                    svhs: &svhs,
                    scratch: a8_decode,
                    accumulator,
                    output,
                },
                stream,
            )?;
        } else {
            let s1 = FITQ_A8_DECODE_MAX_ROWS;
            let s2 = rows - s1;
            let in_stride = key.input() * 2;
            let out_stride = key.output() * 2;
            let in0 = view(input, 0, s1 * in_stride)?;
            let in1 = view(input, s1 * in_stride, s2 * in_stride)?;
            let out0 = view(output, 0, s1 * out_stride)?;
            let out1 = view(output, s1 * out_stride, s2 * out_stride)?;
            stack.launch(
                s1,
                A8StackBuffers {
                    input: in0,
                    suh: matrices[0].suh.buffer,
                    payloads: &payloads,
                    svhs: &svhs,
                    scratch: a8_decode,
                    accumulator,
                    output: out0,
                },
                stream,
            )?;
            stack.launch(
                s2,
                A8StackBuffers {
                    input: in1,
                    suh: matrices[0].suh.buffer,
                    payloads: &payloads,
                    svhs: &svhs,
                    scratch: a8_decode,
                    accumulator,
                    output: out1,
                },
                stream,
            )?;
        }
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn launch_body_from(
        &self,
        w: &CoreWeights<'_>,
        rows: usize,
        input: Buffer,
        step: InputStep,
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
        // Fused H128 owns ingress on each projection, including short prefill tails.
        if !decode && proj.has_a8() {
            return proj.local_a8(rows, input, w, scratch, out, stream);
        }
        if self.a8_decode && decode {
            return proj.local_a8_decode_from_live(
                rows,
                input,
                w,
                scratch,
                step,
                out,
                None,
                stream,
            );
        }
        let dispatch = if decode {
            DispatchStep::Decode
        } else {
            DispatchStep::Prefill
        };
        proj.local_from(rows, input, w, scratch, step, dispatch, out, None, stream)
    }

    pub fn launch_body_core_f32(
        &self,
        w: &CoreWeights<'_>,
        rows: usize,
        input: Buffer,
        out_f32: Buffer,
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
        if !decode && proj.has_a8() {
            return proj.core_a8_into(rows, input, w, scratch, out_f32, stream);
        }
        if self.a8_decode && decode {
            return proj.core_a8_decode_into_live(rows, input, w, scratch, out_f32, None, stream);
        }
        proj.core_into_live(rows, input, w, scratch, out_f32, None, stream)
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
            .output_live(rows, sum_f32, w.svh.buffer, out_bf16, None, stream)?;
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
    /// What the routed experts' steps count as.
    pub fn usage_phase(&self) -> UsagePhase {
        match self.mode {
            NemoChonkMqaMode::Prefill => UsagePhase::Prefill,
            NemoChonkMqaMode::Decode => UsagePhase::Decode,
        }
    }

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
        if self.mode == NemoChonkMqaMode::Decode {
            if let Some(bytes) = self
                .trellis
                .as_deref()
                .and_then(|t| t.gdp_stack_output_bytes(self.capacity))
            {
                out.push(("gdp_qkvg_stack_out", bytes));
            }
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
        let kv = RowKv::draft(geom, resolved)?;
        let wr_desc = NemoChonkWideResidualDescriptor::from_geometry(geom);
        let block_fp8 = (resolved.core_mode == CoreNumericsMode::Fp8Block128)
            .then(|| BlockFp8Programs::bind_mtp(programs, weights, resolved))
            .transpose()?;
        let dense_a8_decode = resolved.core_mode.is_fitq2_native()
            && resolved.fitq_decode.core == fitq_decode::Policy::Int8;
        let trellis = resolved
            .core_mode
            .is_trellis()
            .then(|| {
                TrellisPrograms::bind_mtp(
                    device,
                    programs,
                    weights,
                    resolved.decode_rows,
                    dense_a8_decode,
                )
            })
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

#[cfg(any(test, feature = "test-support"))]
pub mod fixtures {
    use super::*;

    pub fn mqa_programs(geom: NemoChonkGeometry, rows: usize) -> Result<Vec<serde_json::Value>> {
        let mut entries = Vec::new();
        append_mqa_programs(geom, rows, fixture_program_writer(&mut entries))?;
        Ok(entries)
    }

    pub(super) fn fixture_program_writer(entries: &mut Vec<serde_json::Value>)
        -> impl FnMut(String, Vec<&str>, &[u8], usize, Option<usize>, serde_json::Value) + '_
    {
        use serde_json::json;
        let mut seen: BTreeSet<String> = entries
            .iter()
            .map(|e| e["name"].as_str().unwrap().to_owned())
            .collect();
        let make_scalars = |kinds: &[u8]| -> Vec<serde_json::Value> {
            kinds
                .iter()
                .map(|&k| {
                    let ty = match k {
                        b'i' => "int32",
                        b'l' => "int64",
                        b'f' => "float32",
                        _ => unreachable!(),
                    };
                    json!({"type": ty})
                })
                .collect()
        };
        move |name: String, ptrs: Vec<&str>, scalars: &[u8], cap: usize,
              scratch: Option<usize>, geometry_val: serde_json::Value| {
            if !seen.insert(name.clone()) {
                return;
            }
            let ptr_vals: Vec<_> = ptrs.into_iter().map(|n| json!({"name": n})).collect();
            let scratch_val = match scratch {
                Some(b) => json!({"scratch": b}),
                None => json!({}),
            };
            entries.push(json!({
                "name": name,
                "capacity_rows": cap,
                "pointers": ptr_vals,
                "scalars": make_scalars(scalars),
                "scratch_bytes_at_capacity": scratch_val,
                "geometry": geometry_val,
            }));
        }
    }

    pub(super) fn append_mqa_programs(
        geom: NemoChonkGeometry, decode_rows: usize,
        mut push_prog: impl FnMut(String, Vec<&str>, &[u8], usize, Option<usize>, serde_json::Value),
    ) -> Result<()> {
        use serde_json::json;
        for format in NemoChonkKvFormat::ALL {
            let row_bytes = format.row_bytes();
            let page_bytes = format.page_bytes(nemochonk::PAGE_SIZE)?;
            push_prog(
                NemoChonkMqaDescriptor::kv_write_program_name(
                    format,
                    nemochonk::PAGE_SIZE,
                    NemoChonkSlotDtype::Int64,
                    false,
                )?,
                NemoChonkKvCacheWrite::expected_pointers(false),
                NemoChonkKvCacheWrite::expected_scalar_kinds(format),
                nemochonk::PREFILL_ROWS,
                None,
                json!({
                    "kv_format": format.as_str(),
                    "page_size": nemochonk::PAGE_SIZE,
                    "head_dim": nemochonk::MQA_HEAD_DIM,
                    "row_bytes": row_bytes,
                    "page_bytes": page_bytes,
                    "slot_dtype": "int64",
                }),
            );
            let mqa = NemoChonkMqaDescriptor::new(
                geom.variant().full_dsa_q_heads(),
                format,
                nemochonk::PAGE_SIZE,
                nemochonk::INDEX_TOPK,
            )?;
            for (mode, cap) in [
                (NemoChonkMqaMode::Decode, decode_rows),
                (NemoChonkMqaMode::Prefill, nemochonk::PREFILL_ROWS),
            ] {
                if format == NemoChonkKvFormat::Bf16 && mode == NemoChonkMqaMode::Prefill {
                    continue;
                }
                let mqa_scratch = mqa.scratch_bytes(cap, mode, None)?;
                let splits = if mode == NemoChonkMqaMode::Decode { 8 } else { 1 };
                push_prog(
                    mqa.attention_program_name(mode, NemoChonkSelectionMode::Sparse, cap, false)?,
                    NemoChonkSparseMqa::expected_pointers(
                        NemoChonkSelectionMode::Sparse,
                        false,
                        false,
                    ),
                    b"iliiif",
                    cap,
                    Some(mqa_scratch),
                    json!({
                        "num_q_heads": mqa.num_q_heads(),
                        "num_kv_heads": 1,
                        "head_dim": nemochonk::MQA_HEAD_DIM,
                        "max_rows": cap,
                        "kv_format": format.as_str(),
                        "mode": if mode == NemoChonkMqaMode::Decode { "decode" } else { "prefill" },
                        "selection_mode": "sparse",
                        "page_size": nemochonk::PAGE_SIZE,
                        "topk": nemochonk::INDEX_TOPK,
                        "num_splits": splits,
                        "store_lse": false,
                        "has_cache_seqlens": true,
                        "row_bytes": row_bytes,
                        "page_bytes": page_bytes,
                    }),
                );
            }
        }

        Ok(())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use fixtures::{append_mqa_programs, fixture_program_writer};
    use crate::families::nemochonk::options::{self, tests::nano_config};
    use clap::Parser;
    use cuteafd_loader_io::formats::exl3_storage::FITQ_Q3K4P5;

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
    fn i8_preweight_checks_reject_missing_or_stale_target_and_draft() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use serde_json::json;
        let cfg = nano_config();
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for (target, page_bytes) in [("i8", 34_816), ("i8:i4", 26_624), ("i4", 18_432)] {
            let args = Cli::try_parse_from([
                "nemochonk", "--mtp", "0", "--gqa-kv-cache", target, "--host-cache-bytes", "0",
                "--split-device", "1",
            ])?.args;
            let resolved = options::resolve(&args, &cfg, true, 0)?;
            assert_eq!(resolved.ranks(), 2);
            let entries = fixtures::mqa_programs(geometry(&cfg, 2)?, resolved.decode_rows)?;
            let (mut entries, others): (Vec<_>, Vec<_>) = entries.into_iter()
                .partition(|entry| entry["geometry"]["kv_format"] == target);
            assert_eq!(entries.len(), 3);
            assert!(entries.iter().all(|entry| entry["geometry"]["page_bytes"] == page_bytes));
            // Four-bit targets need separate i8 writer and decode exports for MTP.
            entries.extend(others.into_iter().filter(|entry| {
                entry["geometry"]["kv_format"] == "i8" && entry["geometry"]["mode"] != "prefill"
            }));
            let mut incomplete = entries.clone();
            incomplete.remove(2); // target prefill
            fixture.register_programs(&library, &incomplete)?;
            let decode_only = library.programs()?.with_manifest_value(json!({"programs": incomplete}))?;
            for rank in 0..2 {
                assert!(check_dsa_kv(&decode_only, &cfg, &resolved, rank).is_err());
            }
            let mut draft = resolved.clone();
            draft.mtp = 3;
            draft.kv.draft = GqaPlaneKvLayout::I8;
            check_mtp_kv(&decode_only, &cfg, &draft)?;
            fixture.register_programs(&library, &entries)?;
            let load = |entries: &[serde_json::Value]| library.programs()?.with_manifest_value(json!({"programs": entries}));
            let programs = load(&entries)?;
            for rank in 0..2 {
                check_dsa_kv(&programs, &cfg, &resolved, rank)?;
                check_dsa_kv(&programs, &cfg, &draft, rank)?;
            }
            for (index, path, wrong) in [
                (0, "/geometry/page_bytes", json!(33792)), (0, "/capacity_rows", json!(64)),
                (1, "/geometry/kv_format", json!("fp8")), (1, "/capacity_rows", json!(96)),
                (2, "/geometry/store_lse", json!(true)), (2, "/geometry/page_bytes", json!(33792)),
            ] {
                let mut stale = entries.clone();
                *stale[index].pointer_mut(path).unwrap() = wrong;
                let bad = load(&stale)?;
                for rank in 0..2 {
                    assert!(check_dsa_kv(&bad, &cfg, &draft, rank).is_err(), "{target} {rank} {index} {path}");
                }
                assert_eq!(check_mtp_kv(&bad, &cfg, &draft).is_err(), target == "i8" && index != 2,
                    "{target} {index} {path}");
            }
        }
        Ok(())
    }

    #[test]
    fn k1_programs_pair_each_writer_with_the_native_sparse_reader() -> Result<()> {
        for (cfg, heads, sparks) in [(nano_config(), 16, 0), (options::tests::flash_config(), 32, 2)] {
            let resolve = |target: &str| -> Result<Resolved> {
                let args = Cli::try_parse_from([
                    "nemochonk", "--host-cache-bytes", "0", "--mtp", "3",
                    "--gqa-kv-cache", target, "--draft-kv-cache", "i8",
                ])?.args;
                Ok(options::resolve(&args, &cfg, true, sparks)?)
            };
            for (layout, tag, bytes) in [
                (GqaRowServingLayout::I8, "i8", 544),
                (GqaRowServingLayout::I8I4, "i8_i4", 416),
                (GqaRowServingLayout::I4, "i4", 288),
            ] {
                let mut resolved = resolve(layout.label())?;
                assert_eq!(resolved.kv.dsa, layout);
                assert_eq!(resolved.kv.draft, GqaPlaneKvLayout::I8);
                let pages = cache::MtpPages::new(&cfg, resolved.kv.draft)?.unwrap();
                assert_eq!(pages.kv_page_bytes(), 544 * 64);
                assert_eq!(kv_format_dsa(layout)?.row_bytes(), bytes);
                for rows in [64, 128] {
                    resolved.decode_rows = rows;
                    let names = required_program_names(&cfg, &resolved)?;
                    let mut entries = fixtures::mqa_programs(geometry(&cfg, resolved.ranks())?, rows)?;
                    entries.retain(|entry| names.contains(entry["name"].as_str().unwrap()));
                    assert_eq!(entries.len(), if tag == "i8" { 3 } else { 5 });
                    check_k1_manifest(&cfg, rows, layout, true, &serde_json::json!({"programs": entries}))?;
                    for format in [tag, "i8"] {
                        assert!(names.contains(&format!("nemochonk_kv_cache_write_{format}_p64_i64")));
                        assert!(names.contains(&format!("nemochonk_sparse_mqa_{format}_decode_h{heads}_m{rows}")));
                    }
                    assert!(names.contains(&format!("nemochonk_sparse_mqa_{tag}_prefill_h{heads}_m4096")));
                    assert_eq!(names.iter().filter(|n| n.starts_with("nemochonk_sparse_mqa_")).count(),
                        if tag == "i8" { 2 } else { 3 });
                }
            }
            let mut resolved = resolve("i4")?;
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
        assert!(orig_names.contains("nemochonk_bf16_projection_k3072_n4"));
        assert!(orig_names.contains("nemochonk_bf16_projection_k3072_n512_f32"));
        assert!(orig_names.contains("nemochonk_expert_input_quant_h768"));
        assert!(!orig_names.iter().any(|n| n.starts_with("nemochonk_mxfp8_")));

        let flash_cfg = options::tests::flash_config();
        let flash = options::resolve(&orig_args, &flash_cfg, true, 2)?;
        let flash_names = required_program_names(&flash_cfg, &flash)?;
        assert!(flash_names.contains("nemochonk_bf16_projection_k5632_n8"));
        assert!(flash_names.contains("nemochonk_bf16_projection_k5632_n512_f32"));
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
    fn fitq2_native_compact_core_plan_tp1_tp2_and_missing_program_refusal() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::SlotClass};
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
            tiers: SlotClass::M.menu().to_vec(),
        };

        for (label, params, core_code, want_bits, ranks) in [
            ("Nano fq6 TP1", nano_params_json(), "fq6", 6usize, 1usize),
            ("Nano fq6 TP2", nano_params_json(), "fq6", 6usize, 2usize),
            ("Flash fq6 TP1", flash_params_json(), "fq6", 6usize, 1usize),
            ("Flash fq6 TP2", flash_params_json(), "fq6", 6usize, 2usize),
            ("Nano plain8 TP2", nano_params_json(), "plain8", 8usize, 2usize),
            ("Nano fq4p5 TP2", nano_params_json(), "fq4p5", FITQ_Q3K4P5, 2usize),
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
                let (k, n, side) = if is_mtp {
                    (proj.shape[1], proj.stored_outputs, 1usize)
                } else {
                    match weights::share_for_mode(
                        &cfg,
                        p,
                        ranks,
                        CoreNumericsMode::Fitq2Native { uniform_width: Some(want_bits) },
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

            let book = if want_bits == 6 { "fitq_q4k6" } else { Exl3Codebook::FitqF32.native_name(want_bits) };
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
            let args = Cli::try_parse_from(cli_args.into_iter().chain(["--exl3-prefill", "exact"]))?.args;
            let resolved = options::resolve_for_checkpoint_view(
                &args,
                &cfg,
                &view,
                true,
                2,
                &fitq2_backend,
            )?;
            assert_eq!(resolved.core_mode, CoreNumericsMode::Fitq2Native { uniform_width: Some(want_bits) });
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
                assert!(scratch.head > 0, "{label} r{rank}: every rank projects the head or its half");
                if rank == head_gpu {
                    assert!(scratch.mtp > 0, "{label} r{rank}: head rank must own MTP scratch");
                } else {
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
        use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::SlotClass};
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
            tiers: SlotClass::M.menu().to_vec(),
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
            let (k, n, side) = if is_mtp {
                (proj.shape[1], proj.stored_outputs, 1usize)
            } else {
                match weights::share_for_mode(
                    &cfg,
                    p,
                    ranks,
                    CoreNumericsMode::Fitq2Native { uniform_width: Some(want_bits) },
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
            "--exl3-prefill",
            "exact",
            "--device",
            "0",
            "--split-device",
            "1",
        ])?
        .args;
        let resolved =
            options::resolve_for_checkpoint_view(&args, &cfg, &view, true, 2, &fitq2_backend)?;
        assert_eq!(resolved.core_mode, CoreNumericsMode::Fitq2Native { uniform_width: Some(8) });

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

    /// Build a complete synthetic `PROGRAMS.json` manifest (exact + `#1111`/`#1148` dense INT8
    /// decode + 4-matrix GDP stack) for a FITQ 2.0 NemoChonk checkpoint.
    pub(super) fn build_fitq2_a8_decode_manifest(
        cfg: &NemoChonkConfig,
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        ranks: usize,
        include_a8_decode: bool,
    ) -> Result<(serde_json::Value, Vec<serde_json::Value>)> {
        use cuteafd_ffi::dense_trellis::{
            fitq_a8_decode_core_scratch_bytes, fitq_a8_decode_scratch_bytes,
            FITQ_A8_DECODE_MAX_ROWS,
        };
        use cuteafd_loader_nemochonk::families::nemochonk::fitq2;
        use serde_json::json;

        let projs = fitq2::core_projections(cfg, view, true, ranks)?;
        let mode = fitq2::core_mode(cfg, view.fitq2().unwrap())?;
        let mut shapes = BTreeSet::new();
        let mut k_owners = BTreeMap::<usize, usize>::new();
        for (stem, proj) in &projs {
            let p = weights::part(cfg, &format!("{stem}.weight")).unwrap();
            let is_mtp = p == weights::Part::MtpCore;
            let is_head = stem == "output";
            let (k, n, side) = if is_mtp {
                (proj.shape[1], proj.stored_outputs, 1usize)
            } else {
                match weights::share_for_mode(cfg, p, ranks, mode).unwrap()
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
            shapes.insert((k, n, side, is_head, proj.width(), proj.codebook.native_name(proj.bits)));
            if !is_head {
                k_owners
                    .entry(k)
                    .and_modify(|v| *v = (*v).max(proj.stored_outputs).max(n))
                    .or_insert(proj.stored_outputs.max(n));
                if ranks > 1 && side == 2 {
                    k_owners
                        .entry(k)
                        .and_modify(|v| *v = (*v).max(n))
                        .or_insert(n);
                }
            }
        }
        // Mirror exporter owner rule: widest non-head N across TP1+TP2 for each K.
        for (stem, proj) in &projs {
            if stem == "output" {
                continue;
            }
            let k = proj.shape[1];
            let n = proj.stored_outputs;
            k_owners.entry(k).and_modify(|v| *v = (*v).max(n)).or_insert(n);
            if ranks > 1
                && proj.split == cuteafd_loader_placement::formats::trellis_core::CoreSplit::Input
                && k % ranks == 0
            {
                k_owners
                    .entry(k / ranks)
                    .and_modify(|v| *v = (*v).max(n))
                    .or_insert(n);
            }
        }

        let mut books = BTreeSet::new();
        let mut row_policies = Vec::new();
        let mut entries = Vec::new();
        let mut seen = BTreeSet::new();
        let mut push_entry = |entry: serde_json::Value| {
            let name = entry["name"].as_str().unwrap().to_owned();
            if seen.insert(name) {
                entries.push(entry);
            }
        };

        for &(k, n, side, is_head, want_bits, book) in &shapes {
            if !is_head {
                books.insert((want_bits, book));
            }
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
            if !is_head {
                push_entry(cuteafd_loader_nemochonk::plan::families::nemochonk::tests::dense_prefill_entry(&mut policy));
            }
            let splits = k.div_ceil(1024);
            push_entry(json!({
                "name": format!("dense_trellis_k6_{native_input}"),
                "capacity_rows": 4096,
                "pointers": [{"name": "input"}, {"name": "suh"}, {"name": "rotated"}, {"name": "input_block_scales"}],
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": {
                    "features": k, "input_dtype": "bf16", "output_dtype": "bf16",
                    "max_rows": 4096, "k_order": "fitq2",
                },
            }));
            push_entry(json!({
                "name": format!("dense_trellis_k6_{native}"),
                "capacity_rows": 4096,
                "pointers": [
                    {"name": "rotated_inputs"}, {"name": "payload"},
                    {"name": "input_block_scales"}, {"name": "partial"}, {"name": "output"},
                ],
                "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {"partial": 4096 * splits * n * 4},
                "geometry": {
                    "abi_version": 1, "fitq_abi": 1, "input_features": k, "output_features": n,
                    "bits": want_bits, "codebook": book, "sharded_side": side,
                    "rotation_count": 1, "max_rows": 4096, "split_k_blocks": 8,
                    "splits": splits, "input_dtype": "bf16", "ctas_per_sm": 4,
                },
            }));
            push_entry(json!({
                "name": format!("dense_trellis_k6_{output_program}"),
                "capacity_rows": 4096,
                "pointers": [{"name": "input"}, {"name": "svh"}, {"name": "output"}],
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
                "geometry": {"features": n, "output_dtype": out_dt, "max_rows": 4096},
            }));

            if ProjectionScratchLayout::has_fused_k8_route(k, n, side, want_bits) {
                let fused = if is_head && side == 1 {
                    format!("{native}_fused_f32")
                } else {
                    format!("{native}_fused")
                };
                let key = if is_head && side == 1 {
                    "fused_f32_program"
                } else {
                    "fused_program"
                };
                let fused_ptrs = if side == 2 {
                    json!([
                        {"name": "x"}, {"name": "payload"}, {"name": "suh"},
                        {"name": "scratch"}, {"name": "output"},
                    ])
                } else {
                    json!([
                        {"name": "x"}, {"name": "payload"}, {"name": "suh"},
                        {"name": "svh"}, {"name": "scratch"}, {"name": "output"},
                    ])
                };
                let fused_out_dt = if side == 2 { "raw_f32" } else { out_dt };
                policy[key] = json!(fused);
                push_entry(json!({
                    "name": format!("dense_trellis_k6_{fused}"),
                    "capacity_rows": 64,
                    "pointers": fused_ptrs,
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": 64 * splits * n * 4 + 64 * k * 2},
                    "geometry": {
                        "abi_version": 1, "fitq_abi": 1, "input_features": k,
                        "output_features": n, "bits": want_bits, "codebook": book,
                        "sharded_side": side, "rotation_count": 1, "max_rows": 64,
                        "exact_row_cap": 64, "fused_transform": true,
                        "split_k_blocks": 8, "splits": splits, "input_dtype": "bf16",
                        "output_dtype": fused_out_dt, "ctas_per_sm": 4,
                    },
                }));
            }

            if include_a8_decode && !is_head {
                let owner = k_owners[&k];
                let a8_in = format!("trellis_input_k{k}_{book}_a8_decode");
                let a8_core = format!("{native}_a8_decode");
                policy["a8_decode_input"] = json!(a8_in);
                policy["a8_decode_program"] = json!(a8_core);
                let in_scratch =
                    fitq_a8_decode_scratch_bytes(FITQ_A8_DECODE_MAX_ROWS, k, owner)?;
                let counter_owner = owner == n;
                let core_scratch = fitq_a8_decode_core_scratch_bytes(
                    FITQ_A8_DECODE_MAX_ROWS,
                    k,
                    n,
                    counter_owner,
                )?;
                push_entry(json!({
                    "name": format!("dense_trellis_k6_{a8_in}"),
                    "capacity_rows": FITQ_A8_DECODE_MAX_ROWS,
                    "pointers": [{"name": "x"}, {"name": "suh"}, {"name": "scratch"}],
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": in_scratch},
                    "geometry": {
                        "input_features": k, "output_features": owner, "codebook": book,
                        "max_rows": FITQ_A8_DECODE_MAX_ROWS, "exact_row_cap": FITQ_A8_DECODE_MAX_ROWS,
                        "activation_precision": "int8_k128",
                    },
                }));
                push_entry(json!({
                    "name": format!("dense_trellis_k6_{a8_core}"),
                    "capacity_rows": FITQ_A8_DECODE_MAX_ROWS,
                    "pointers": [{"name": "payload"}, {"name": "scratch"}, {"name": "output"}],
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": core_scratch},
                    "geometry": {
                        "abi_version": 1, "fitq_abi": 1, "input_features": k, "output_features": n,
                        "bits": want_bits, "codebook": book, "sharded_side": side,
                        "rotation_count": 1, "max_rows": FITQ_A8_DECODE_MAX_ROWS,
                        "exact_row_cap": FITQ_A8_DECODE_MAX_ROWS, "input_dtype": "bf16",
                        "activation_precision": "int8_k128", "prequant_input": true,
                        "counter_owner": counter_owner,
                    },
                }));
            }
            row_policies.push(policy);
        }

        let mut stacks = Vec::new();
        if include_a8_decode {
            for (want_bits, book) in books {
                let Some(stack_key) = fitq2::gdp_stack_key(cfg, ranks, want_bits, book) else { continue };
                let k = stack_key.input();
                let widths = stack_key.widths();
                let total_n = stack_key.output();
                let cap = FITQ_A8_DECODE_MAX_ROWS;
                let s_in = format!("trellis_input_nemochonk_gdp_k{k}_n{total_n}_{book}_a8_decode");
                let s_core = format!("trellis_nemochonk_gdp_k{k}_n{total_n}_{book}_a8_decode");
                let s_out = format!("trellis_output_nemochonk_gdp_n{total_n}");
                let s_scratch = fitq_a8_decode_scratch_bytes(cap, k, total_n)?;
                stacks.push(json!({
                    "stack": format!("nemochonk_gdp_k{k}_n{total_n}"),
                    "input_features": k,
                    "output_widths": widths,
                    "bits": want_bits,
                    "codebook": book,
                    "input_program": s_in,
                    "input_owner": total_n,
                    "core_program": s_core,
                    "output_program": s_out,
                }));
                push_entry(json!({
                    "name": format!("dense_trellis_k6_{s_in}"),
                    "capacity_rows": cap,
                    "pointers": [{"name": "x"}, {"name": "suh"}, {"name": "scratch"}],
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": s_scratch},
                    "geometry": {
                        "input_features": k, "output_features": total_n, "codebook": book,
                        "max_rows": cap, "exact_row_cap": cap,
                        "activation_precision": "int8_k128",
                    },
                }));
                let mut core_ptrs: Vec<_> = (0..widths.len())
                    .map(|i| json!({"name": format!("payload_{i}")}))
                    .collect();
                core_ptrs.push(json!({"name": "scratch"}));
                core_ptrs.push(json!({"name": "output"}));
                push_entry(json!({
                    "name": format!("dense_trellis_k6_{s_core}"),
                    "capacity_rows": cap,
                    "pointers": core_ptrs,
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": s_scratch},
                    "geometry": {
                        "abi_version": 1, "fitq_abi": 1, "input_features": k,
                        "output_features": total_n, "output_widths": widths,
                        "bits": want_bits, "codebook": book, "sharded_side": 1,
                        "rotation_count": 1, "max_rows": cap, "exact_row_cap": cap,
                        "input_dtype": "bf16", "activation_precision": "int8_k128",
                        "prequant_input": true, "counter_owner": true,
                    },
                }));
                let mut out_ptrs = vec![json!({"name": "input"})];
                for i in 0..widths.len() {
                    out_ptrs.push(json!({"name": format!("svh_{i}")}));
                }
                out_ptrs.push(json!({"name": "output"}));
                push_entry(json!({
                    "name": format!("dense_trellis_k6_{s_out}"),
                    "capacity_rows": cap,
                    "pointers": out_ptrs,
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                    "geometry": {
                        "features": total_n, "widths": widths,
                        "output_dtype": "bf16", "max_rows": cap, "exact_row_cap": cap,
                    },
                }));
            }
        }

        let mut family = json!({
            "abi_version": 1,
            "fitq_abi": 1,
            "row_policies": row_policies,
        });
        if !stacks.is_empty() {
            family["a8_decode_stacks"] = json!(stacks);
        }
        let manifest = json!({
            "families": {"dense_trellis_k6": family},
            "programs": entries,
        });
        Ok((manifest, entries))
    }

    /// Extend [`build_fitq2_a8_decode_manifest`] with every exact-row NemoChonk Nano AOT program
    /// entry needed by `PhasePrograms::bind` (Decode & Prefill), `MtpPrograms::bind`, and
    /// `bind_gdp_commit` so engine tests can mount a full `NemoChonkExecution` on the CPU fixture.
    pub(crate) fn build_complete_nano_fitq2_manifest(
        cfg: &NemoChonkConfig,
        view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView,
        decode_rows: usize,
        include_a8_decode: bool,
    ) -> Result<(serde_json::Value, Vec<serde_json::Value>)> {
        use serde_json::json;

        let (mut manifest, mut entries) =
            build_fitq2_a8_decode_manifest(cfg, view, 1, include_a8_decode)?;
        let geom = geometry(cfg, 1)?;
        let gdp = NemoChonkGdpDescriptor::from_geometry(geom);
        let wr = NemoChonkWideResidualDescriptor::from_geometry(geom);
        let idx = NemoChonkIndexerDescriptor::from_geometry(geom);
        let router = NemoChonkRouterDescriptor::from_geometry(geom);

        let mut push_prog = fixture_program_writer(&mut entries);

        // 1. GDP core (decode + prefill) and GDP commit.
        let conv_w = gdp.heads() * nemochonk::GDP_CONV_PER_HEAD;
        let val_w = gdp.heads() * nemochonk::GDP_V_DIM;
        for (cap, decode) in [(decode_rows, true), (nemochonk::PREFILL_ROWS, false)] {
            let core_scratch = gdp.core_scratch_bytes(cap)?;
            let replay = gdp.replay_layout(cap)?;
            let mut g = json!({
                "heads": gdp.heads(),
                "k_dim": nemochonk::GDP_K_DIM,
                "v_dim": nemochonk::GDP_V_DIM,
                "householder": nemochonk::GDP_HOUSEHOLDER,
                "conv_kernel": nemochonk::GDP_CONV_KERNEL,
                "conv_width": conv_w,
                "value_width": val_w,
                "max_rows": cap,
                "decay_lower_bound": geom.decay_lower_bound(),
            });
            if decode {
                g["replay_rows"] = json!(cap);
                g["replay_bytes"] = json!(replay.bytes);
            }
            push_prog(
                gdp.core_program_name(cap, false)?,
                NemoChonkGdpCore::expected_pointers(decode, false),
                if decode { b"ii" } else { b"i" },
                cap,
                Some(core_scratch),
                g,
            );
        }
        let replay = gdp.replay_layout(decode_rows)?;
        push_prog(
            gdp.commit_program_name(decode_rows)?,
            NemoChonkGdpCommit::expected_pointers().to_vec(),
            b"iii",
            decode_rows,
            None,
            json!({
                "heads": gdp.heads(),
                "k_dim": nemochonk::GDP_K_DIM,
                "v_dim": nemochonk::GDP_V_DIM,
                "householder": nemochonk::GDP_HOUSEHOLDER,
                "conv_kernel": nemochonk::GDP_CONV_KERNEL,
                "channels": conv_w,
                "replay_rows": decode_rows,
                "replay_bytes": replay.bytes,
            }),
        );

        // 2. Wide residual write/read_norm + add_rmsnorm (MTP).
        for has_extra in [false, true] {
            push_prog(
                wr.write_program_name(has_extra, false),
                NemoChonkWideResidualWrite::expected_pointers(has_extra, false),
                b"if",
                nemochonk::PREFILL_ROWS,
                None,
                json!({
                    "streams": wr.streams(),
                    "hidden": wr.hidden(),
                    "has_extra_update": has_extra,
                    "logit_dtype": "bfloat16",
                }),
            );
            push_prog(
                wr.add_rmsnorm_program_name(has_extra, false),
                NemoChonkAddRmsNorm::expected_pointers(has_extra, false),
                b"if",
                nemochonk::PREFILL_ROWS,
                None,
                json!({
                    "hidden": wr.hidden(),
                    "has_extra_delta": has_extra,
                }),
            );
        }
        for dual_read in [false, true] {
            push_prog(
                wr.read_norm_program_name(dual_read, false, false)?,
                NemoChonkWideResidualReadNorm::expected_pointers(dual_read, false, false),
                if dual_read { b"iff" } else { b"if" },
                nemochonk::PREFILL_ROWS,
                None,
                json!({
                    "streams": wr.streams(),
                    "hidden": wr.hidden(),
                    "dual_read": dual_read,
                    "quantize": false,
                    "store_normed": true,
                    "store_scale_rows": false,
                    "store_scale_mma": false,
                    "logit_dtype": "bfloat16",
                }),
            );
        }

        // 3. DSA indexer & sparse MQA + KV cache write (FP8 target + BF16 draft).
        push_prog(
            idx.layernorm_program_name(false),
            NemoChonkLayerNormBf16::expected_pointers(false),
            b"if",
            nemochonk::PREFILL_ROWS,
            None,
            json!({"hidden": idx.hidden()}),
        );
        push_prog(
            idx.q_quant_program_name(false),
            NemoChonkIndexQQuant::expected_pointers(false),
            b"iff",
            nemochonk::PREFILL_ROWS,
            None,
            json!({
                "num_heads": idx.index_heads(),
                "head_dim": nemochonk::INDEX_HEAD_DIM,
                "weights_dtype": "bfloat16",
            }),
        );
        push_prog(
            idx.k_write_program_name(NemoChonkSlotDtype::Int64, false),
            NemoChonkIndexKWrite::expected_pointers(false),
            b"iff",
            nemochonk::PREFILL_ROWS,
            None,
            json!({
                "page_size": idx.page_size(),
                "head_dim": nemochonk::INDEX_HEAD_DIM,
                "record_bytes": nemochonk::INDEX_RECORD_BYTES,
                "page_bytes": idx.page_size() * nemochonk::INDEX_RECORD_BYTES,
                "slot_dtype": "int64",
            }),
        );
        for (mode, cap) in [
            (NemoChonkMqaMode::Decode, decode_rows),
            (NemoChonkMqaMode::Prefill, nemochonk::PREFILL_ROWS),
        ] {
            let topk_scratch = idx.topk_scratch_bytes(cap, 16_384, mode)?;
            let is_decode = mode == NemoChonkMqaMode::Decode;
            push_prog(
                idx.topk_program_name(mode, cap, NemoChonkIndexSpace::Logical, false)?,
                NemoChonkIndexTopK::expected_pointers(false),
                b"iii",
                cap,
                Some(topk_scratch),
                json!({
                    "num_heads": idx.index_heads(),
                    "head_dim": nemochonk::INDEX_HEAD_DIM,
                    "topk": idx.topk(),
                    "max_rows": cap,
                    "max_pages": 16384,
                    "mode": if is_decode { "decode" } else { "prefill" },
                    "route": if is_decode { "paged_fused" } else { "packed_contiguous" },
                    "output_index_space": "logical",
                    "deterministic": true,
                    "supertile_tokens": if is_decode { 0 } else { 32768 },
                    "runtime_sm_count": false,
                }),
            );
        }
        append_mqa_programs(geom, decode_rows, &mut push_prog)?;

        // 4. Router, RMSNorm, ExpertInputQuant, ClampedReLU2, BF16 projections & pairs.
        push_prog(
            router.router_program_name(false),
            NemoChonkRouter::expected_pointers(false),
            b"i",
            nemochonk::PREFILL_ROWS,
            None,
            json!({
                "experts": nemochonk::NUM_EXPERTS,
                "topk": nemochonk::EXPERT_TOPK,
                "routed_scale": nemochonk::ROUTED_SCALE,
                "bias_space": router.bias_space().as_str(),
                "max_rows": nemochonk::PREFILL_ROWS,
            }),
        );
        for norm_h in [geom.latent_dim(), geom.hidden()] {
            push_prog(
                NemoChonkRouterDescriptor::rmsnorm_program_name(norm_h, false)?,
                NemoChonkRmsNorm::expected_pointers(false),
                b"if",
                nemochonk::PREFILL_ROWS,
                None,
                json!({"hidden": norm_h}),
            );
        }
        let eiq_row_bytes = nemochonk::expert_input_quant_row_bytes(geom.latent_dim())?;
        push_prog(
            router.expert_input_quant_program_name(false)?,
            NemoChonkExpertInputQuant::expected_pointers(false),
            b"ii",
            nemochonk::PREFILL_ROWS,
            None,
            json!({
                "hidden": geom.latent_dim(),
                "row_bytes": eiq_row_bytes,
                "expected_m": 80,
                "amax_floor": 0.0,
            }),
        );
        for width in [geom.dense_inter(), geom.shared_inter(), geom.full_shared_inter()] {
            let act = NemoChonkClampedRelu2Descriptor::new(width)?;
            push_prog(
                act.program_name(false),
                NemoChonkClampedRelu2::expected_pointers(false),
                b"i",
                nemochonk::PREFILL_ROWS,
                None,
                json!({
                    "width": width,
                    "clamp_scale": nemochonk::CLAMP_SCALE,
                    "round_before_relu": false,
                }),
            );
        }
        for (k, n, out) in geom.bf16_projection_shapes() {
            push_prog(
                NemoChonkProjectionDescriptor::bf16_program_name(k, n, out, false)?,
                NemoChonkBf16Projection::expected_pointers(false),
                b"i",
                nemochonk::PREFILL_ROWS,
                None,
                json!({
                    "width": k,
                    "outputs": n,
                    "output_dtype": out.torch_dtype(),
                    "reduction": "ordered_k16",
                }),
            );
        }
        for pair in geom.bf16_pairs() {
            let dtypes = pair.outputs.map(NemoChonkProjectionOutput::torch_dtype);
            push_prog(
                pair.program_name(),
                NemoChonkBf16PairProjection::POINTERS.to_vec(),
                b"i",
                nemochonk::PREFILL_ROWS,
                None,
                json!({
                    "width": pair.input_features,
                    "outputs": pair.output_features,
                    "output_dtypes": dtypes,
                    "reduction": if pair.split_k { "split_k" } else { "ordered_k16" },
                    "decode_rows": nemochonk::WIDE_DECODE_ROWS,
                    "x_tile_rows": pair.x_rows(1),
                }),
            );
        }

        drop(push_prog);
        manifest["programs"] = json!(entries);
        Ok((manifest, entries))
    }

    #[test]
    fn fitq2_dense_a8_decode_plan_matches_workspace_bytes_and_fails_closed() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_io::formats::{exl3_storage::Exl3Codebook, fitq2::slots::SlotClass};
        use cuteafd_loader_nemochonk::{
            families::nemochonk::{fitq2, weights::RoutedBackend, workspace},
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
            tiers: SlotClass::M.menu().to_vec(),
        };

        for (label, params, core_code, mixed, ranks) in [
            ("Nano fq6 TP1", nano_params_json(), "fq6", false, 1usize),
            ("Nano fq6 TP2", nano_params_json(), "fq6", false, 2usize),
            ("Flash fq6 TP1", flash_params_json(), "fq6", false, 1usize),
            ("Flash fq6 TP2", flash_params_json(), "fq6", false, 2usize),
            ("Nano plain8 TP2", nano_params_json(), "plain8", false, 2usize),
            ("Nano fq4p5 TP2", nano_params_json(), "fq4p5", false, 2usize),
            ("Nano mixed TP1", nano_params_json(), "fq6", true, 1usize),
            ("Nano mixed TP2", nano_params_json(), "fq6", true, 2usize),
        ] {
            let dir = tempfile::tempdir()?;
            let cfg = write_fitq2_nemochonk_snapshot_with_sha(
                dir.path(),
                &params,
                &Fitq2FixtureOpts {
                    core_code,
                    core_code_overrides: mixed.then(|| ("layers.0.attention.wq".into(), "fq4p5")).into_iter().collect(),
                    quantized_mtp_linear: mixed,
                    include_mtp: true,
                    ..Default::default()
                },
                &sha,
            );
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let checkpoint = Checkpoint::open_view(&view)?;
            let compact = fitq2::core_projections(&cfg, &view, true, ranks)?;
            let (manifest, entries) =
                build_fitq2_a8_decode_manifest(&cfg, &view, ranks, true)?;
            let fixture = Fixture::build_for_tests()?;
            let library = fixture.load()?;
            fixture.register_programs(&library, &entries)?;
            let programs = library.programs()?.with_manifest_value(manifest.clone())?;

            for (decode_rows, unit_rows) in [(64usize, 4096u64), (128, 4096), (64, 64)] {
                let mut cli = vec![
                    "nemochonk".to_string(),
                    "--host-cache-bytes".into(),
                    "0".into(),
                    "--device".into(),
                    "0".into(),
                    "--exl3-decode".into(),
                    "core:int8".into(),
                    "--max-sequences".into(),
                    "32".into(),
                    "--decode-rows".into(),
                    decode_rows.to_string(),
                ];
                if ranks == 2 {
                    cli.extend(["--split-device".into(), "1".into()]);
                }
                let args = Cli::try_parse_from(cli)?.args;
                let mut resolved = options::resolve_for_checkpoint_view(
                    &args,
                    &cfg,
                    &view,
                    true,
                    2,
                    &fitq2_backend,
                )?;
                resolved.prefill.unit_rows = unit_rows;
                let trunk_rows = usize::try_from(unit_rows)?.max(decode_rows);

                for rank in 0..ranks {
                    let (names, scratch) = compact_core_plan_for_rank(
                        &programs,
                        &cfg,
                        &checkpoint,
                        &resolved,
                        rank,
                        true,
                    )?;
                    if mixed {
                        assert!(names.iter().any(|n| n.ends_with("_fitq_q3k4p5_a8_decode")));
                    }
                    let scratch = scratch.expect("dense a8_decode scratch");
                    let expected = workspace::trellis_scratch_bytes(
                        &cfg,
                        &compact,
                        rank,
                        ranks,
                        trunk_rows,
                        decode_rows,
                        true,
                        resolved.dense_a8_prefill,
                    )?;
                    assert!(names.iter().any(|n| n.ends_with("_a8")));
                    assert_eq!(
                        scratch, expected,
                        "{label} r{rank} d={decode_rows} u={unit_rows}: planner vs runtime scratch mismatch"
                    );
                    assert!(
                        names.iter().any(|n| n.ends_with("_a8_decode")),
                        "{label} r{rank}: missing single a8_decode in preload set"
                    );
                    assert!(
                        names.iter().any(|n| n.contains("nemochonk_gdp_k")),
                        "{label} r{rank}: missing stacked GDP a8_decode in preload set"
                    );
                }
            }

            // Fail-closed checks on Nano fq6 TP1 (representative):
            if label == "Nano fq6 TP1" {
                let args = Cli::try_parse_from([
                    "nemochonk",
                    "--host-cache-bytes",
                    "0",
                    "--device",
                    "0",
                    "--exl3-decode",
                    "core:int8",
                ])?
                .args;
                let resolved = options::resolve_for_checkpoint_view(
                    &args,
                    &cfg,
                    &view,
                    true,
                    0,
                    &fitq2_backend,
                )?;

                // Dense A8 ingress must use the same FITQ row-scale ABI as the native program.
                let mut bad_abi = manifest.clone();
                for entry in bad_abi["programs"].as_array_mut().unwrap() {
                    if entry["name"].as_str().unwrap().ends_with("_a8") {
                        entry["geometry"]["fitq_abi"] = serde_json::json!(0);
                    }
                }
                let bad_bank = library.programs()?.with_manifest_value(bad_abi)?;
                let err = compact_core_plan_for_rank(&bad_bank, &cfg, &checkpoint, &resolved, 0, true).unwrap_err();
                assert!(err.to_string().contains("fitq_abi"), "{err:#}");

                // An exact-only prefill bank remains usable with an explicit core override.
                let mut no_prefill = manifest.clone();
                for policy in no_prefill["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap() {
                    policy.as_object_mut().unwrap().remove("a8_program");
                }
                let exact_bank = library.programs()?.with_manifest_value(no_prefill)?;
                let err = compact_core_plan_for_rank(&exact_bank, &cfg, &checkpoint, &resolved, 0, true).unwrap_err();
                assert!(err.to_string().contains("INT8 prefill"), "{err:#}");
                let mut exact_args = args;
                exact_args.fitq_prefill = fitq_prefill::Request::Exact;
                let exact = options::resolve_for_checkpoint_view(
                    &exact_args, &cfg, &view, true, 0, &fitq2_backend,
                )?;
                let (names, _) = compact_core_plan_for_rank(&exact_bank, &cfg, &checkpoint, &exact, 0, true)?;
                assert!(!names.iter().any(|name| name.ends_with("_a8")));

                // 1. Missing a8_decode_stacks fails closed.
                let mut no_stacks = manifest.clone();
                no_stacks["families"]["dense_trellis_k6"]
                    .as_object_mut()
                    .unwrap()
                    .remove("a8_decode_stacks");
                let f = Fixture::build_for_tests()?;
                let l = f.load()?;
                f.register_programs(&l, &entries)?;
                let p = l.programs()?.with_manifest_value(no_stacks)?;
                assert!(
                    compact_core_plan_for_rank(&p, &cfg, &checkpoint, &resolved, 0, true).is_err(),
                    "missing a8_decode_stacks must fail closed"
                );

                // 2. Forged a8_decode input scratch extent fails closed.
                let mut bad_scratch = entries.clone();
                for e in &mut bad_scratch {
                    if e["name"]
                        .as_str()
                        .is_some_and(|n| n.starts_with("dense_trellis_k6_trellis_input_k") && n.ends_with("_a8_decode"))
                    {
                        e["scratch_bytes_at_capacity"]["scratch"] = json!(256);
                        break;
                    }
                }
                let mut m_bs = manifest.clone();
                m_bs["programs"] = json!(bad_scratch);
                let f = Fixture::build_for_tests()?;
                let l = f.load()?;
                f.register_programs(&l, &bad_scratch)?;
                let p = l.programs()?.with_manifest_value(m_bs)?;
                assert!(
                    compact_core_plan_for_rank(&p, &cfg, &checkpoint, &resolved, 0, true).is_err(),
                    "forged a8_decode scratch extent must fail closed"
                );

                // 5. Mismatched GDP sign_in in FITQ 2.0 manifest fails closed.
                let split_dir = tempfile::tempdir()?;
                write_fitq2_nemochonk_snapshot_with_sha(
                    split_dir.path(),
                    &params,
                    &Fitq2FixtureOpts {
                        core_code,
                        include_mtp: true,
                        ..Default::default()
                    },
                    &sha,
                );
                let m_path = split_dir.path().join("fitq_manifest.json");
                let mut m_doc: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&m_path)?)?;
                let first_gdp = cfg
                    .blocks
                    .iter()
                    .find(|b| matches!(b.mixer, cuteafd_loader_nemochonk::families::nemochonk::config::BlockMixer::Gdp))
                    .unwrap()
                    .mixer_sublayer;
                let gate_key = format!("layers.{first_gdp}.attention.wo_gate.weight");
                // Point `wo_gate` at another existing same-width sign record (from a different
                // layer) so every safetensors part remains unique while the GDP stack sign_in splits.
                let orig_sign_key = m_doc["tensors"][&gate_key]["sign_in"]
                    .as_str()
                    .unwrap()
                    .to_owned();
                let alt_sign = m_doc["tensors"]
                    .as_object()
                    .unwrap()
                    .iter()
                    .find_map(|(name, rec)| {
                        (rec["kind"].as_str() == Some("signs")
                            && name != &orig_sign_key
                            && rec["shape"] == m_doc["tensors"][&orig_sign_key]["shape"])
                            .then(|| name.clone())
                    })
                    .expect("another same-width sign_in record");
                m_doc["tensors"][&gate_key]["sign_in"] = json!(alt_sign);
                std::fs::write(&m_path, serde_json::to_vec(&m_doc)?)?;
                let split_view = CheckpointView::select(split_dir.path(), CoreView::Original)?;
                let split_cp = Checkpoint::open_view(&split_view)?;
                let err = compact_core_plan_for_rank(
                    &programs,
                    &cfg,
                    &split_cp,
                    &resolved,
                    0,
                    true,
                )
                .unwrap_err();
                assert!(
                    err.to_string().contains("sign_in"),
                    "mismatched GDP sign_in must fail closed: {err:#}"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn trellis_programs_a8_decode_stack_stripes_and_reuse_dispatch() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_nemochonk::{
            families::nemochonk::{config::BlockMixer, fitq2, workspace},
            plan::families::nemochonk::tests::{
                tiny_params_json, write_fitq2_nemochonk_snapshot_with_sha, Fitq2FixtureOpts,
            },
        };
        use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        fixture.accept_program_launches(&library)?;
        let device = Device { library: &library, id: 0 };

        let dir = tempfile::tempdir_in(fixture.directory())?;
        let cfg = write_fitq2_nemochonk_snapshot_with_sha(
            dir.path(),
            &tiny_params_json(),
            &Fitq2FixtureOpts {
                core_code: "fq6",
                include_mtp: true,
                populate_payloads: true,
                ..Default::default()
            },
            &sha,
        );
        let cp_view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let checkpoint = Checkpoint::open_view(&cp_view)?;
        let mode = CoreNumericsMode::Fitq2Native { uniform_width: Some(6) };

        for ranks in [1usize, 2] {
            let rw = RankWeights::load(device, &checkpoint, &cfg, mode, 0, ranks)?;
            let compact = fitq2::core_projections(&cfg, &cp_view, true, ranks)?;
            let (manifest, entries) =
                build_fitq2_a8_decode_manifest(&cfg, &cp_view, ranks, true)?;
            fixture.register_programs(&library, &entries)?;
            let programs = library.programs()?.with_manifest_value(manifest.clone())?;
            let prog_name = |idx: u32| entries[idx as usize]["name"].as_str().unwrap().to_owned();

            let trellis =
                TrellisPrograms::bind_trunk(0, device, &programs, &cfg, &rw, 128, 128, true, true)?;
            assert!(trellis.has_a8_decode());
            assert!(trellis.has_gdp_stack());

            // Exact byte-for-byte scratch parity between mounted runtime arena and offline formula!
            let expected = workspace::trellis_scratch_bytes(
                &cfg, &compact, 0, ranks, 128, 128, true, true)?;
            assert_eq!(
                trellis.body_scratch_bytes() as u64,
                expected.body,
                "TP{ranks}: mounted body scratch differs from offline admission"
            );

            let d = cfg.dim;
            let gdp_total_n = (cfg.gdp.conv_dim() + cfg.gdp.out_dim()) / ranks;
            assert_eq!(
                trellis.gdp_stack_output_bytes(128),
                Some(128 * gdp_total_n * 2)
            );
            let in_alloc = crate::shared::memory::device::Allocation::new(
                device,
                128 * d * 2,
                Tag::workspace("test.a8.in"),
            )?;
            let stack_out_alloc = crate::shared::memory::device::Allocation::new(
                device,
                128 * gdp_total_n * 2,
                Tag::workspace("test.a8.stack_out"),
            )?;
            let in_buf = view(in_alloc.buffer, 0, 128 * d * 2)?;
            let stack_out_buf = view(stack_out_alloc.buffer, 0, 128 * gdp_total_n * 2)?;

            // 1. Stacked 4-matrix GDP launch: verify exact program names, pointers, AND row counts
            //    for 1, 32, and 96 rows (including exact stripe-1 [0..64] and stripe-2 [64..96] pointers!).
            let gdp_sub = cfg
                .blocks
                .iter()
                .find(|b| matches!(b.mixer, BlockMixer::Gdp))
                .unwrap()
                .mixer_sublayer;
            let gw = rw.gdp(&cfg, gdp_sub)?;
            let crate::families::nemochonk::weights::GdpQkv::Split { wq, wk, wv } = gw.qkv else {
                panic!("expected split trellis GDP weights");
            };
            let idx = |lin: crate::families::nemochonk::weights::LinearWeight| match lin {
                crate::families::nemochonk::weights::LinearWeight::Trellis { index, .. } => index,
                _ => panic!("expected trellis weight"),
            };
            let matrices = [
                rw.trellis_weight(idx(wq))?,
                rw.trellis_weight(idx(wk))?,
                rw.trellis_weight(idx(wv))?,
                rw.trellis_weight(idx(gw.wo_gate))?,
            ];

            for rows in [1usize, 32] {
                fixture.record_program_launches(&library)?;
                let ran = trellis.launch_gdp_qkvg_stack(
                    matrices,
                    rows,
                    in_buf,
                    stack_out_buf,
                    std::ptr::null_mut(),
                )?;
                let launches = fixture.program_launches(&library)?;
                assert!(ran, "TP{ranks} rows={rows}");
                assert_eq!(launches.len(), 3, "TP{ranks} rows={rows}");
                assert!(prog_name(launches[0].index).contains("trellis_input_nemochonk_gdp_"));
                assert!(prog_name(launches[1].index).contains("trellis_nemochonk_gdp_"));
                assert!(prog_name(launches[2].index).contains("trellis_output_nemochonk_gdp_"));
                for l in &launches {
                    assert_eq!(l.scalars[0], rows as u64, "TP{ranks} rows={rows} scalar mismatch");
                }
                assert_eq!(launches[0].ptrs[0], in_buf.ptr as usize);
                assert_eq!(launches[0].ptrs[1], matrices[0].suh.buffer.ptr as usize);
                for (i, m) in matrices.iter().enumerate() {
                    assert_eq!(launches[1].ptrs[i], m.payload.buffer.ptr as usize);
                    assert_eq!(launches[2].ptrs[1 + i], m.svh.buffer.ptr as usize);
                }
                assert_eq!(launches[2].ptrs[5], stack_out_buf.ptr as usize);
            }

            // 96-row 2-stripe launch: stripe 1 = 64 rows at offset 0, stripe 2 = 32 rows at +64*stride!
            fixture.record_program_launches(&library)?;
            assert!(trellis.launch_gdp_qkvg_stack(
                matrices,
                96,
                in_buf,
                stack_out_buf,
                std::ptr::null_mut(),
            )?);
            let launches_96 = fixture.program_launches(&library)?;
            assert_eq!(launches_96.len(), 6, "TP{ranks} 96-row stack must emit 2 stripes x 3 kernels");
            let s1_in = in_buf.ptr as usize;
            let s2_in = s1_in + 64 * d * 2;
            let s1_out = stack_out_buf.ptr as usize;
            let s2_out = s1_out + 64 * gdp_total_n * 2;
            // Stripe 1 (launches 0..3)
            for l in &launches_96[0..3] {
                assert_eq!(l.scalars[0], 64, "TP{ranks}: stripe 1 row count must be 64");
            }
            assert_eq!(launches_96[0].ptrs[0], s1_in, "TP{ranks}: stripe 1 input pointer");
            assert_eq!(launches_96[2].ptrs[5], s1_out, "TP{ranks}: stripe 1 output pointer");
            // Stripe 2 (launches 3..6)
            for l in &launches_96[3..6] {
                assert_eq!(l.scalars[0], 32, "TP{ranks}: stripe 2 row count must be 32");
            }
            assert_eq!(launches_96[3].ptrs[0], s2_in, "TP{ranks}: stripe 2 input pointer must advance by 64*K*2");
            assert_eq!(launches_96[5].ptrs[5], s2_out, "TP{ranks}: stripe 2 output pointer must advance by 64*N*2");

            // 2. DSA wq -> wk -> wv InputStep::Reuse: matching signs allowed; differing signs rejected!
            let dsa_sub = cfg
                .blocks
                .iter()
                .find(|b| matches!(b.mixer, BlockMixer::Dsa { .. }))
                .unwrap()
                .mixer_sublayer;
            let dw = rw.dsa(&cfg, dsa_sub, false)?;
            let wq_w = rw.trellis_weight(idx(dw.wq))?;
            let wk_w = rw.trellis_weight(idx(dw.wk))?;
            let wv_w = rw.trellis_weight(idx(dw.wv))?;
            assert!(trellis.can_reuse_input(wq_w, wk_w, 32, true));
            assert!(trellis.can_reuse_input(wk_w, wv_w, 32, true));
            assert!(!trellis.can_reuse_input(wq_w, wk_w, 65, true));
            assert!(!trellis.can_reuse_input(wq_w, wk_w, 32, false));
            let k_out = crate::shared::memory::device::Allocation::new(
                device,
                128 * wk_w.shape[0] * 2,
                Tag::workspace("test.a8.k_out"),
            )?;
            let k_out_buf = view(k_out.buffer, 0, 128 * wk_w.shape[0] * 2)?;
            fixture.record_program_launches(&library)?;
            trellis.launch_body_from(
                wk_w,
                32,
                in_buf,
                InputStep::Reuse,
                k_out_buf,
                true,
                std::ptr::null_mut(),
            )?;
            let launches = fixture.program_launches(&library)?;
            assert_eq!(launches.len(), 2, "TP{ranks} reuse must emit core+egress only");
            assert!(prog_name(launches[0].index).ends_with("_a8_decode"));
            assert!(prog_name(launches[1].index).contains("trellis_output_"));

            // Same row count and matrix as decode. Prefill must run fused ingress even on a tail.
            fixture.record_program_launches(&library)?;
            trellis.launch_body_from(
                wk_w, 32, in_buf, InputStep::Rotate, k_out_buf, false, std::ptr::null_mut(),
            )?;
            let launches = fixture.program_launches(&library)?;
            assert_eq!(launches.len(), 2);
            assert!(prog_name(launches[0].index).ends_with("_a8"));
            assert!(prog_name(launches[1].index).contains("trellis_output_"));

            // Mutate `wk`'s resident `suh` (leaving GDP signs identical!) and re-bind:
            // `can_reuse_input` MUST reject `(wq, wk)` and `(wk, wv)` while still accepting `(wq, wv)`.
            let mut orig_wk_suh = vec![0u8; wk_w.suh.buffer.bytes];
            library.copy_d2h_quiescent(&mut orig_wk_suh, wk_w.suh.buffer)?;
            let mut flipped_wk_suh = orig_wk_suh.clone();
            flipped_wk_suh[0] ^= 0xff;
            library.copy_h2d(wk_w.suh.buffer, &flipped_wk_suh)?;
            let mismatched_trellis =
                TrellisPrograms::bind_trunk(0, device, &programs, &cfg, &rw, 128, 128, true, false)?;
            assert!(
                !mismatched_trellis.can_reuse_input(wq_w, wk_w, 32, true),
                "TP{ranks}: Reuse must be rejected when prev/cur input signs differ (wq -> wk)"
            );
            assert!(
                !mismatched_trellis.can_reuse_input(wk_w, wv_w, 32, true),
                "TP{ranks}: Reuse must be rejected when prev/cur input signs differ (wk -> wv)"
            );
            assert!(
                mismatched_trellis.can_reuse_input(wq_w, wv_w, 32, true),
                "TP{ranks}: matching pair (wq -> wv) must still allow Reuse"
            );
            library.copy_h2d(wk_w.suh.buffer, &orig_wk_suh)?;

            // 3. TP2 K-split (`side == 2`, GDP wo) core_f32 + egress at 32 & 96 rows.
            if ranks == 2 {
                let wo_w = rw.trellis_weight(idx(gw.wo))?;
                assert_eq!(wo_w.side, TrellisSide::Input);
                let in_wo = crate::shared::memory::device::Allocation::new(
                    device,
                    128 * wo_w.shape[1] * 2,
                    Tag::workspace("test.a8.wo_in"),
                )?;
                let f32_out = crate::shared::memory::device::Allocation::new(
                    device,
                    128 * wo_w.shape[0] * 4,
                    Tag::workspace("test.a8.wo_f32"),
                )?;
                let bf16_out = crate::shared::memory::device::Allocation::new(
                    device,
                    128 * wo_w.shape[0] * 2,
                    Tag::workspace("test.a8.wo_bf16"),
                )?;
                let in_wo_buf = view(in_wo.buffer, 0, 128 * wo_w.shape[1] * 2)?;
                let f32_out_buf = view(f32_out.buffer, 0, 128 * wo_w.shape[0] * 4)?;
                let bf16_out_buf = view(bf16_out.buffer, 0, 128 * wo_w.shape[0] * 2)?;
                fixture.record_program_launches(&library)?;
                trellis.launch_body_core_f32(
                    wo_w, 32, in_wo_buf, f32_out_buf, false, std::ptr::null_mut(),
                )?;
                let launches = fixture.program_launches(&library)?;
                assert_eq!(launches.len(), 1);
                assert!(prog_name(launches[0].index).ends_with("_a8"));
                assert_eq!(launches[0].ptrs[4], f32_out_buf.ptr as usize);
                for (rows, want_core) in [(32usize, 2usize), (96, 4)] {
                    fixture.record_program_launches(&library)?;
                    trellis.launch_body_core_f32(
                        wo_w,
                        rows,
                        in_wo_buf,
                        f32_out_buf,
                        true,
                        std::ptr::null_mut(),
                    )?;
                    trellis.launch_body_egress(
                        wo_w,
                        rows,
                        f32_out_buf,
                        bf16_out_buf,
                        std::ptr::null_mut(),
                    )?;
                    let launches = fixture.program_launches(&library)?;
                    assert_eq!(launches.len(), want_core + 1, "TP2 side=2 rows={rows}");
                }
            }

            // 4. MTP bind_mtp scratch parity on rank 0.
            if ranks == 1 {
                let mtp_rw = RankWeights::load_mtp(device, &checkpoint, &cfg, mode, ranks)?;
                let mtp_trellis =
                    TrellisPrograms::bind_mtp(device, &programs, &mtp_rw, 64, true)?;
                assert!(mtp_trellis.has_a8_decode());
                assert!(!mtp_trellis.has_gdp_stack());
                let mtp_expected = workspace::trellis_scratch_bytes(
                    &cfg, &compact, 0, 1, 128, 64, true, false)?;
                assert_eq!(mtp_trellis.body_scratch_bytes() as u64, mtp_expected.mtp);

                // 5. Runtime suh mismatch across GDP (wq, wk, wv, wo_gate) fails closed in bind_trunk!
                let mut bad_suh = vec![0u8; matrices[3].suh.buffer.bytes];
                library.copy_d2h_quiescent(&mut bad_suh, matrices[3].suh.buffer)?;
                bad_suh[0] ^= 0xff;
                library.copy_h2d(matrices[3].suh.buffer, &bad_suh)?;
                let err = TrellisPrograms::bind_trunk(
                    0, device, &programs, &cfg, &rw, 128, 128, true, false,
                )
                .err()
                .expect("divergent resident GDP suh must fail closed in bind_trunk");
                assert!(
                    err.to_string().contains("identical input signs"),
                    "unexpected bind_trunk suh error: {err:#}"
                );
            }
        }
        Ok(())
    }
}
