//! Binding and fail-closed validation of all NemoChonk SparkInfer AOT coordinator programs
//! via `cuteafd_ffi::nemochonk` (#972).
use super::options::Resolved;
use crate::shared::qwen::{self, RecurrentGeometry};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{GqaPlaneKvLayout, GqaRowServingLayout};
use cuteafd_ffi::{
    nemochonk::{
        self, NemoChonkAddRmsNorm, NemoChonkBf16Projection, NemoChonkClampedRelu2,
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
};
use cuteafd_loader_nemochonk::families::nemochonk::config::{CoreNumericsMode, NemoChonkConfig};
use std::collections::{BTreeMap, BTreeSet};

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

pub fn kv_format_dsa(layout: GqaRowServingLayout) -> Result<NemoChonkKvFormat> {
    match layout {
        GqaRowServingLayout::Fp8 => Ok(NemoChonkKvFormat::Fp8),
        GqaRowServingLayout::Bf16 => Ok(NemoChonkKvFormat::Bf16),
        other => bail!(
            "NemoChonk DSA KV format {} has no AOT writer/attention program yet",
            other.label()
        ),
    }
}

pub fn kv_format_draft(layout: GqaPlaneKvLayout) -> Result<NemoChonkKvFormat> {
    match layout {
        GqaPlaneKvLayout::Fp8 => Ok(NemoChonkKvFormat::Fp8),
        GqaPlaneKvLayout::Bf16 => Ok(NemoChonkKvFormat::Bf16),
        other => bail!(
            "NemoChonk MTP KV format {} has no AOT writer/attention program yet",
            other.label()
        ),
    }
}

pub fn ffi_core_view(mode: CoreNumericsMode) -> NemoChonkCoreView {
    match mode {
        CoreNumericsMode::Bf16 => NemoChonkCoreView::Original,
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
    names.insert(NemoChonkMqaDescriptor::kv_write_program_name(
        dsa_kv,
        nemochonk::PAGE_SIZE,
        NemoChonkSlotDtype::Int64,
        false,
    )?);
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
        let draft_kv = kv_format_draft(resolved.kv.draft)?;
        let mtp_mqa =
            NemoChonkMqaDescriptor::new(q_heads, draft_kv, nemochonk::PAGE_SIZE, nemochonk::INDEX_TOPK)?;
        names.insert(NemoChonkMqaDescriptor::kv_write_program_name(
            draft_kv,
            nemochonk::PAGE_SIZE,
            NemoChonkSlotDtype::Int64,
            false,
        )?);
        names.insert(mtp_mqa.attention_program_name(
            NemoChonkMqaMode::Decode,
            NemoChonkSelectionMode::Sparse,
            decode_cap,
            false,
        )?);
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

    // BF16 + F32 core projections (always needed for GDP, latent, router, lm_head, indexer wk/weights_proj).
    for (k, n, out) in geom.bf16_projection_shapes() {
        names.insert(NemoChonkProjectionDescriptor::bf16_program_name(k, n, out, false)?);
    }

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
    pub kv_write: NemoChonkKvCacheWrite<'a>,
    pub sparse_mqa: NemoChonkSparseMqa<'a>,
    pub router: NemoChonkRouter<'a>,
    pub expert_input_quant: NemoChonkExpertInputQuant<'a>,
    pub rmsnorm_latent: NemoChonkRmsNorm<'a>,
    pub rmsnorm_hidden: NemoChonkRmsNorm<'a>,
    pub clamped_relu2_dense: NemoChonkClampedRelu2<'a>,
    pub clamped_relu2_shared: NemoChonkClampedRelu2<'a>,
    pub bf16_proj: BTreeMap<(usize, usize, NemoChonkProjectionOutput), NemoChonkBf16Projection<'a>>,
    pub mxfp8: Option<Mxfp8Programs<'a>>,
    pub reduce: Option<(cuteafd_ffi::F32Add<'a>, cuteafd_ffi::F32Bf16Narrow<'a>)>,
}

impl<'a> PhasePrograms<'a> {
    pub fn bind(
        programs: &'a Programs<'a>,
        geom: NemoChonkGeometry,
        resolved: &Resolved,
        mode: NemoChonkMqaMode,
    ) -> Result<Self> {
        let d = geom.hidden();
        let decode = mode == NemoChonkMqaMode::Decode;
        let capacity = if decode {
            resolved.decode_rows
        } else {
            nemochonk::PREFILL_ROWS
        };
        let q_heads = geom.variant().full_dsa_q_heads();
        let dsa_kv = kv_format_dsa(resolved.kv.dsa)?;

        let gdp_desc = NemoChonkGdpDescriptor::from_geometry(geom);
        let wr_desc = NemoChonkWideResidualDescriptor::from_geometry(geom);
        let idx_desc = NemoChonkIndexerDescriptor::from_geometry(geom);
        let mqa_desc =
            NemoChonkMqaDescriptor::new(q_heads, dsa_kv, nemochonk::PAGE_SIZE, nemochonk::INDEX_TOPK)?;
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
        let kv_write = NemoChonkKvCacheWrite::bind(
            programs,
            dsa_kv,
            nemochonk::PAGE_SIZE,
            NemoChonkSlotDtype::Int64,
            false,
        )?;
        let sparse_mqa = NemoChonkSparseMqa::bind(
            programs,
            mqa_desc,
            mode,
            NemoChonkSelectionMode::Sparse,
            capacity,
            false,
        )?;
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
            kv_write,
            sparse_mqa,
            router,
            expert_input_quant,
            rmsnorm_latent,
            rmsnorm_hidden,
            clamped_relu2_dense,
            clamped_relu2_shared,
            bf16_proj,
            mxfp8,
            reduce,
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
            ("sparse_mqa", self.sparse_mqa.layout.scratch_bytes),
        ];
        if self.mode == NemoChonkMqaMode::Prefill {
            out.push(("gdp_core_prefill", self.gdp_core.layout.scratch_bytes));
        }
        out
    }
}

/// Bound MTP-specific programs (add+rmsnorm + draft KV format writer & sparse MQA +
/// full-width shared-expert clamped_relu2 for whole MTP execution on `head_rank`).
pub struct MtpPrograms<'a> {
    pub add_rmsnorm: NemoChonkAddRmsNorm<'a>,
    pub add_rmsnorm_extra: NemoChonkAddRmsNorm<'a>,
    pub kv_write: NemoChonkKvCacheWrite<'a>,
    pub sparse_mqa: NemoChonkSparseMqa<'a>,
    pub clamped_relu2_shared: NemoChonkClampedRelu2<'a>,
}

impl<'a> MtpPrograms<'a> {
    pub fn bind(
        programs: &'a Programs<'a>,
        geom: NemoChonkGeometry,
        resolved: &Resolved,
    ) -> Result<Self> {
        let q_heads = geom.variant().full_dsa_q_heads();
        let draft_kv = kv_format_draft(resolved.kv.draft)?;
        let wr_desc = NemoChonkWideResidualDescriptor::from_geometry(geom);
        let mqa_desc =
            NemoChonkMqaDescriptor::new(q_heads, draft_kv, nemochonk::PAGE_SIZE, nemochonk::INDEX_TOPK)?;
        Ok(Self {
            add_rmsnorm: NemoChonkAddRmsNorm::bind(programs, wr_desc, false, false)?,
            add_rmsnorm_extra: NemoChonkAddRmsNorm::bind(programs, wr_desc, true, false)?,
            kv_write: NemoChonkKvCacheWrite::bind(
                programs,
                draft_kv,
                nemochonk::PAGE_SIZE,
                NemoChonkSlotDtype::Int64,
                false,
            )?,
            sparse_mqa: NemoChonkSparseMqa::bind(
                programs,
                mqa_desc,
                NemoChonkMqaMode::Decode,
                NemoChonkSelectionMode::Sparse,
                resolved.decode_rows,
                false,
            )?,
            clamped_relu2_shared: NemoChonkClampedRelu2::bind(
                programs,
                NemoChonkClampedRelu2Descriptor::new(geom.full_shared_inter())?,
                false,
            )?,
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
        assert!(flash_tp2_names.contains("nemochonk_bf16_projection_k11264_n5632_f32"));
        assert!(flash_tp2_names.contains("nemochonk_bf16_projection_k3584_n5632_f32"));
        assert!(flash_tp2_names.contains("nemochonk_clamped_relu2_w11264"));
        assert!(flash_tp2_names.contains("nemochonk_clamped_relu2_w3584"));
        assert!(flash_tp2_names.contains("nemochonk_clamped_relu2_w7168"));
        Ok(())
    }
}
