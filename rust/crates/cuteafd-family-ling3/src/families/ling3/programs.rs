//! The exact program names one resolved Ling launch binds.
//!
//! [`programs`] is the single naming authority: KDA and MLA names come from the
//! FFI helpers (`ProjectedKda`, `ProjectedKdaCommit`, `LingMlaDescriptor`,
//! `native_attention::name_scheduled`), so the engine and the typed bindings
//! cannot drift. Capacities follow the resolved `DECODE_ROWS` (decode) and the
//! 4096-row prefill programs, never a live row count. Prefill binds one route at
//! every unit size (#1023): the `_static` W8A16 projections and a KDA core that runs
//! the chunked recurrence at every row count, both attesting `exact_row_cap`.
//!
//! On a pair, KDA splits heads (`ling32_*`, 32 heads per rank) while every MLA
//! layer has one whole owner (`cache::mla_owner`) and binds the full 64-head
//! `ling3_*` programs and projections. Every name here is in the ling3 exporter
//! (`export_b12x_ling3_aot.py` and its `live_programs/ling3.py` twins), the
//! coordinator dense FFN, shared expert, hidden RMSNorm and router included.
//!
//! KDA q, k, v, f and g run as five member projections over views of their
//! adjacent rows (`native_attention_n{d}_k{hidden}`): the projected KDA core
//! reads each of them as a dense `[rows, d]` operand, which the fused
//! `n{3d}` / `n{2d}` outputs (`[rows, 3d]` row-interleaved) are not.
use super::options::Resolved;
use cuteafd_core::FfnActivation;
use cuteafd_ffi::{
    draft_projection::ProjectionOutput,
    ling3::{fp8_schedule, LingBatchedMode, LingMlaDescriptor, LingMlaError, LingMlaMode, LingMlaRole, MAX_PREFILL_ROWS},
    native_attention,
    projected_kda::{KdaError, ProjectedKda, ProjectedKdaCommit, StateDtype},
};
use cuteafd_loader_ling3::{families::ling3::cache::KdaState, families::ling3::Ling3Config};

/// TP1 / TP2 symbol prefixes of KDA, BF16 head projections and FFN pointwise programs.
const FAMILIES: [&str; 2] = ["ling3", "ling32"];
/// MLA query rows absorbed per head (`qk_nope + qk_rope`) and the full head count.
const MLA_HEADS: usize = 64;

#[derive(Debug, thiserror::Error)]
pub enum ProgramError {
    #[error(transparent)]
    Kda(#[from] KdaError),
    #[error(transparent)]
    Mla(#[from] LingMlaError),
    #[error("Ling binds one or two coordinator ranks, not {0}")]
    Ranks(usize),
    #[error("Ling layer {layer} {role} activation {activation:?} has no coordinator SwiGLU program")]
    Activation { layer: usize, role: &'static str, activation: Option<FfnActivation> },
}

/// One bound program name.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Program(String);

impl Program {
    pub fn name(&self) -> &str { &self.0 }
}

/// FP8 block-128 gate and up projections (one shape, launched for each) and down.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ffn {
    pub gate_up: Program,
    pub down: Program,
}

/// `g_proj` (one gate logit per MLA head) in its stored dtype: BF16 in the target's MLA
/// layers, native FP8 in the NextN layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Gate {
    Bf16(Program),
    Fp8(Program),
}

impl Gate {
    pub(crate) fn program(&self) -> &Program { match self { Self::Bf16(program) | Self::Fp8(program) => program } }
}

/// Every program of one phase at one row capacity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Phase {
    /// Hidden RMSNorm (input, post-attention and final norms): `compile_affine_norm_aot`
    /// with the normalized row rounded to BF16 before the weight (HF), eps 1e-6.
    pub norm: Program,
    pub kda_core: Program,
    /// One KDA member projection (q, k, v, f and g each) and o.
    pub kda_member: Program,
    pub kda_o: Program,
    /// BF16 `b_proj` (beta logits, one per local head).
    pub kda_beta: Program,
    pub mla_qkv_a: Program,
    pub mla_q_b: Program,
    pub mla_rank_norm_pack: Program,
    pub mla_q_absorb: Program,
    pub mla_attention: Program,
    /// Head-wise sigmoid gate fused into the FP8 `w_uv` up-projection.
    pub mla_gate_uv: Program,
    pub mla_o: Program,
    pub mla_gate: Gate,
    /// BF16 router weight -> F32 logits.
    pub router: Program,
    /// BMS latent writer, present for `i4m` records.
    pub mla_bms_latent: Option<Program>,
    pub dense_ffn: Ffn,
    pub shared_ffn: Ffn,
    /// Per decoder layer: the dense FFN (`0..first_dense`) or shared expert SwiGLU,
    /// by the loader's activation class of that layer.
    pub ffn_activation: Vec<Program>,
}

/// BMS page writers (exact-row; `i4m` records only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BmsWriters {
    pub open_write: Program,
    pub seal: Program,
    pub seal_from: Program,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LingPrograms {
    /// Exact decode/verify programs at `DECODE_ROWS`.
    pub decode: Phase,
    /// Their `*_live` twins, when bucketed decode graphs may run.
    pub live: Option<Phase>,
    /// Exact prefill programs at the 4096-row capacity.
    pub prefill: Phase,
    /// Verify-by-replay commit at `DECODE_ROWS`.
    pub kda_commit: Program,
    /// BF16 -> FP8-K32 wire-row quantizer for official FP8 Spark ingress (`{ling3,ling32}_expert_input_quant`).
    pub expert_input_quant: Program,
    pub bms: Option<BmsWriters>,
}

impl Phase {
    pub fn all(&self) -> impl Iterator<Item = &Program> {
        [&self.norm, &self.kda_core, &self.kda_member, &self.kda_o, &self.kda_beta, &self.mla_qkv_a, &self.mla_q_b,
            &self.mla_rank_norm_pack, &self.mla_q_absorb, &self.mla_attention, &self.mla_gate_uv, &self.mla_o,
            self.mla_gate.program(), &self.router, &self.dense_ffn.gate_up, &self.dense_ffn.down, &self.shared_ffn.gate_up,
            &self.shared_ffn.down].into_iter().chain(&self.mla_bms_latent).chain(&self.ffn_activation)
    }
}

impl LingPrograms {
    /// Every distinct bound program, sorted.
    pub fn all(&self) -> std::collections::BTreeSet<&Program> {
        let bms = self.bms.iter().flat_map(|w| [&w.open_write, &w.seal, &w.seal_from]);
        self.decode.all().chain(self.live.iter().flat_map(Phase::all)).chain(self.prefill.all())
            .chain([&self.kda_commit, &self.expert_input_quant]).chain(bms).collect()
    }
}

fn state_dtype(state: KdaState) -> StateDtype {
    match state { KdaState::F32 => StateDtype::Float32, KdaState::Bf16 => StateDtype::BFloat16 }
}

/// A native block-128 FP8 projection `n x k` at `capacity` (`_static` at the prefill stage).
fn fp8(k: usize, n: usize, capacity: usize, output: ProjectionOutput, live: bool) -> String {
    let name = native_attention::name_scheduled(k, n, capacity, output, fp8_schedule(capacity));
    if live { format!("{name}_live") } else { name }
}

/// One rank's FFN neuron width and SwiGLU program for `layer` (dense or shared expert).
fn activation(cfg: &Ling3Config, family: &str, ranks: usize, layer: usize, live: bool) -> Result<Program, ProgramError> {
    let (width, role) = if layer < cfg.first_dense { (cfg.dense_intermediate, "dense") }
        else { (cfg.shared_intermediate, "shared expert") };
    let width = width / ranks;
    let suffix = if live { "_live" } else { "" };
    match cfg.activation(layer, true, layer == cfg.mtp_layer()) {
        Some(FfnActivation::SiluBf16Product { limit: None }) =>
            Ok(Program(format!("{family}_swiglu_split_i{width}{suffix}"))),
        Some(FfnActivation::SiluPostClampFp32Product { limit }) if limit.fract() == 0.0 && limit > 0.0 =>
            Ok(Program(format!("{family}_post_silu_split_w{width}_c{}{suffix}", limit as u32))),
        activation => Err(ProgramError::Activation { layer, role, activation }),
    }
}

struct Names<'c> {
    cfg: &'c Ling3Config,
    ranks: usize,
    family: &'static str,
    kda_heads: usize,
    state: StateDtype,
    mla: LingMlaDescriptor,
}

impl Names<'_> {
    /// `capacity`: the projections' row stage (`DECODE_ROWS` or 4096); `decode`
    /// selects decode-mode attention programs, `live` their twins.
    fn phase(&self, capacity: usize, decode: bool, live: bool) -> Result<Phase, ProgramError> {
        let (cfg, ranks) = (self.cfg, self.ranks);
        let hidden = cfg.hidden;
        let kda_width = self.kda_heads * cfg.kda_head_dim;
        // A pair reduces F32 partials of every split output projection.
        let partial = if ranks == 2 { ProjectionOutput::F32 } else { ProjectionOutput::Bf16 };
        let batched = if decode { LingBatchedMode::Decode } else { LingBatchedMode::Prefill };
        let attention = if decode { LingMlaMode::Decode } else { LingMlaMode::Extend };
        let live_suffix = if live { "_live" } else { "" };
        let ffn = |intermediate: usize| {
            let width = intermediate / ranks;
            Ffn { gate_up: Program(fp8(hidden, width, capacity, ProjectionOutput::Bf16, live)),
                down: Program(fp8(width, hidden, capacity, partial, live)) }
        };
        Ok(Phase {
            norm: Program(format!("{}_rmsnorm_h{hidden}{live_suffix}", self.family)),
            kda_core: Program(ProjectedKda::ling3_program_name(self.kda_heads, capacity, self.state, live)?),
            kda_member: Program(fp8(hidden, kda_width, capacity, ProjectionOutput::Bf16, live)),
            kda_o: Program(fp8(kda_width, hidden, capacity, partial, live)),
            kda_beta: Program(format!("{}_bf16_projection_k{hidden}_n{}{live_suffix}", self.family, self.kda_heads)),
            mla_qkv_a: Program(self.mla.qkv_a_fp8_program(decode, live)),
            mla_q_b: Program(fp8(cfg.q_lora_rank, MLA_HEADS * cfg.q_head_dim(), capacity, ProjectionOutput::Bf16, live)),
            mla_rank_norm_pack: Program(self.mla.rank_norm_pack_program(live)),
            mla_q_absorb: Program(self.mla.q_absorb_fp8_program(batched, live)?),
            mla_attention: Program(self.mla.dense_mla_program(attention, live)?),
            mla_gate_uv: Program(self.mla.output_uv_program(batched, live)?),
            mla_o: Program(fp8(MLA_HEADS * cfg.v_head_dim, hidden, capacity, ProjectionOutput::Bf16, live)),
            mla_gate: Gate::Bf16(Program(format!("{}_bf16_projection_k{hidden}_n{MLA_HEADS}{live_suffix}", FAMILIES[0]))),
            // Compensated FP32 logits: the plan records a layer-7 router near-tie.
            router: Program(format!("{}_bf16_projection_k{hidden}_n{}_f32_comp{live_suffix}", self.family, cfg.experts)),
            mla_bms_latent: self.mla.bms_latent_program(live).map(Program),
            dense_ffn: ffn(cfg.dense_intermediate),
            shared_ffn: ffn(cfg.shared_intermediate),
            ffn_activation: (0..cfg.layers).map(|layer| activation(cfg, self.family, ranks, layer, live))
                .collect::<Result<_, _>>()?,
        })
    }
}

/// The programs `resolved` binds for `cfg`.
pub fn programs(resolved: &Resolved, cfg: &Ling3Config) -> Result<LingPrograms, ProgramError> {
    let ranks = resolved.ranks();
    let family = *FAMILIES.get(ranks.wrapping_sub(1)).ok_or(ProgramError::Ranks(ranks))?;
    let decode_rows = resolved.decode_rows;
    let mla = LingMlaDescriptor::new(LingMlaRole::Target, MLA_HEADS, resolved.record, decode_rows, MAX_PREFILL_ROWS,
        resolved.context, true)?;
    let names = Names { cfg, ranks, family, kda_heads: cfg.heads / ranks, state: state_dtype(resolved.kda_state), mla };
    let bms = mla.bms_open_write_program().zip(mla.bms_seal_program()).zip(mla.bms_seal_from_program())
        .map(|((open_write, seal), seal_from)| BmsWriters { open_write: Program(open_write),
            seal: Program(seal), seal_from: Program(seal_from) });
    Ok(LingPrograms {
        decode: names.phase(decode_rows, true, false)?,
        live: resolved.live_twins().then(|| names.phase(decode_rows, true, true)).transpose()?,
        prefill: names.phase(MAX_PREFILL_ROWS, false, false)?,
        kda_commit: Program(ProjectedKdaCommit::ling3_program_name(names.kda_heads, decode_rows,
            names.state)?),
        expert_input_quant: Program(format!("{family}_expert_input_quant")),
        bms,
    })
}


/// The native NextN programs beyond the target's decode phase it reuses verbatim (the MTP
/// layer is a whole-head gated MLA layer with a shared expert, `LingMlaRole::MtpLayer72`):
/// the BF16 `eh_proj` (`[2 x hidden] -> hidden`, no scale), the native FP8 head gate and
/// layer 72's shared-expert SwiGLU. One GPU only: the drafter's home is the head GPU of a one-GPU launch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpPrograms {
    pub eh_proj: Program,
    pub gate: Gate,
    pub shared_activation: Program,
}

impl MtpPrograms {
    pub fn all(&self) -> [&Program; 3] { [&self.eh_proj, self.gate.program(), &self.shared_activation] }

    /// The target's `decode` phase with layer 72's own gate and activation.
    pub fn phase(&self, decode: &Phase) -> Phase {
        let mut phase = decode.clone();
        phase.mla_gate = self.gate.clone();
        phase.ffn_activation.push(self.shared_activation.clone());
        phase
    }
}

pub fn mtp_programs(cfg: &Ling3Config, decode_rows: usize) -> Result<MtpPrograms, ProgramError> {
    let hidden = cfg.hidden;
    Ok(MtpPrograms {
        gate: Gate::Fp8(Program(fp8(hidden, MLA_HEADS, decode_rows, ProjectionOutput::Bf16, false))),
        eh_proj: Program(format!("{}_bf16_projection_k{}_n{hidden}", FAMILIES[0], 2 * hidden)),
        shared_activation: activation(cfg, FAMILIES[0], 1, cfg.mtp_layer(), false)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shared::decode_graph::DecodeGraphBuckets;
    use cuteafd_core::MlaKvLayout;
    use cuteafd_loader_placement::serving_capacity::prefill_waves::PrefillPlan;

    /// `FP8_ATTENTION_SHAPES_BY_TP` of `python/tools/aot/export_b12x_ling3_aot.py`, TP1 then TP2:
    /// (N, K, f32 output).
    const EXPORTED_FP8: [(usize, usize, bool); 17] = [(2176, 4096, false), (4096, 8192, false), (12288, 1536, false),
        (8192, 4096, false), (10240, 4096, false), (4096, 10240, false), (1280, 4096, false), (4096, 1280, false),
        (64, 4096, false), (2176, 4096, false), (4096, 4096, false), (4096, 4096, true), (6144, 1536, false), (5120, 4096, false),
        (4096, 5120, true), (640, 4096, false), (4096, 640, true)];
    /// `coordinator_ffn_programs` (both TP worlds): row-agnostic, with `_live` twins.
    const EXPORTED_FFN_GLUE: [&str; 12] = ["ling3_swiglu_split_i10240", "ling3_swiglu_split_i1280",
        "ling3_post_silu_split_w1280_c10", "ling3_rmsnorm_h4096", "ling3_bf16_projection_k4096_n512_f32",
        "ling3_bf16_projection_k4096_n512_f32_comp", "ling32_swiglu_split_i5120", "ling32_swiglu_split_i640",
        "ling32_post_silu_split_w640_c10", "ling32_rmsnorm_h4096", "ling32_bf16_projection_k4096_n512_f32",
        "ling32_bf16_projection_k4096_n512_f32_comp"];

    fn resolved(ranks: usize, decode_rows: usize, record: MlaKvLayout, state: KdaState) -> Resolved {
        Resolved { devices: (0..ranks as i32).collect(), decode_rows, concurrency: 16, record, kda_state: state,
            rope: Default::default(),
            context: 262_144, prefill: PrefillPlan { unit_rows: 4096, waves: 1, span_rows: 4096 },
            decode_graphs: true, buckets: DecodeGraphBuckets::Auto, mtp: 0 }
    }

    fn cfg() -> Ling3Config { super::super::options::tests::config() }

    /// Exporter vocabulary: the FP8 shapes at m64 / m128 (+ `_live`) and m4096 `_static`
    /// (prefill shapes only: not the NextN gate), the coordinator FFN glue, and the `ling3*_`
    /// KDA, MLA and BF16 head projection stems.
    fn exporter_knows(name: &str) -> bool {
        let base = name.strip_suffix("_live").unwrap_or(name);
        if let Some(shape) = base.strip_prefix("native_attention_") {
            return EXPORTED_FP8.iter().any(|&(n, k, f32)| [64, 128, 4096].iter().any(|&cap| {
                let f32 = if f32 { "_f32" } else { "" };
                if cap == 4096 {
                    (n, k) != (64, 4096) && base == name && shape == format!("n{n}_k{k}_m{cap}{f32}_static")
                } else {
                    shape == format!("n{n}_k{k}_m{cap}{f32}")
                }
            }));
        }
        if EXPORTED_FFN_GLUE.contains(&base) { return true; }
        ["ling3_kda_core_m", "ling32_kda_core_m", "ling3_kda_commit_m", "ling32_kda_commit_m", "ling3_mla_",
            "ling3_dense_mla_", "ling3_bf16_projection_k4096_n64", "ling32_bf16_projection_k4096_n32",
            "ling3_expert_input_quant", "ling32_expert_input_quant"]
            .iter().any(|stem| base.starts_with(stem))
    }

    #[test]
    fn tp1_names_match_ffi_helpers_and_the_exporter_census() -> anyhow::Result<()> {
        let cfg = cfg();
        let p = programs(&resolved(1, 64, MlaKvLayout::Fp8, KdaState::F32), &cfg)?;
        let d = &p.decode;
        assert_eq!(d.kda_core.name(), "ling3_kda_core_m64");
        assert_eq!(p.kda_commit.name(), "ling3_kda_commit_m64");
        assert_eq!(p.expert_input_quant.name(), "ling3_expert_input_quant");
        assert_eq!(d.kda_member.name(), "native_attention_n8192_k4096_m64");
        assert_eq!(d.norm.name(), "ling3_rmsnorm_h4096");
        assert_eq!(d.router.name(), "ling3_bf16_projection_k4096_n512_f32_comp");
        assert_eq!(d.kda_o.name(), "native_attention_n4096_k8192_m64");
        assert_eq!(d.kda_beta.name(), "ling3_bf16_projection_k4096_n64");
        assert_eq!(d.mla_qkv_a.name(), "native_attention_n2176_k4096_m64");
        assert_eq!(d.mla_q_b.name(), "native_attention_n12288_k1536_m64");
        assert_eq!(d.mla_rank_norm_pack.name(), "ling3_mla_rank_norm_pack_fp8");
        assert_eq!(d.mla_q_absorb.name(), "ling3_mla_q_absorb_fp8_h64_decode");
        assert_eq!(d.mla_attention.name(), "ling3_dense_mla_decode_h64_fp8_m64");
        assert_eq!(d.mla_gate_uv.name(), "ling3_mla_gate_uv_fp8_h64_decode");
        assert_eq!(d.mla_o.name(), "native_attention_n4096_k8192_m64");
        assert_eq!(d.mla_gate.program().name(), "ling3_bf16_projection_k4096_n64");
        assert!(d.mla_bms_latent.is_none() && p.bms.is_none());
        let live = p.live.as_ref().expect("bucketed graphs bind live twins");
        assert_eq!(live.kda_core.name(), "ling3_kda_core_m64_live");
        assert_eq!(live.mla_attention.name(), "ling3_dense_mla_decode_h64_fp8_m64_live");
        assert_eq!(live.mla_rank_norm_pack.name(), "ling3_mla_rank_norm_pack_fp8_live");
        assert_eq!(live.kda_member.name(), "native_attention_n8192_k4096_m64_live");
        assert_eq!(live.norm.name(), "ling3_rmsnorm_h4096_live");
        assert_eq!(live.kda_beta.name(), "ling3_bf16_projection_k4096_n64_live");
        let f = &p.prefill;
        assert_eq!(f.kda_core.name(), "ling3_kda_core_m4096");
        assert_eq!(f.mla_attention.name(), "ling3_dense_mla_extend_h64_fp8_m4096");
        assert_eq!(f.mla_q_absorb.name(), "ling3_mla_q_absorb_fp8_h64_prefill");
        assert_eq!(f.mla_gate_uv.name(), "ling3_mla_gate_uv_fp8_h64_prefill");
        assert_eq!(f.mla_qkv_a.name(), "native_attention_n2176_k4096_m4096_static");
        assert_eq!(f.kda_member.name(), "native_attention_n8192_k4096_m4096_static");
        assert_eq!(f.kda_o.name(), "native_attention_n4096_k8192_m4096_static");
        assert_eq!(f.mla_q_b.name(), "native_attention_n12288_k1536_m4096_static");
        assert_eq!(f.dense_ffn.down.name(), "native_attention_n4096_k10240_m4096_static");
        assert_eq!(f.mla_qkv_a.name(), cuteafd_ffi::ling3::LingQkvAFp8::program_name(4096, false));
        // The FFI helpers are the authority for every attention name.
        let mla = LingMlaDescriptor::new(LingMlaRole::Target, 64, MlaKvLayout::Fp8, 64, 4096, 262_144, true)?;
        assert_eq!(d.mla_attention.name(), mla.dense_mla_program(LingMlaMode::Decode, false)?);
        assert_eq!(d.mla_qkv_a.name(), cuteafd_ffi::ling3::LingQkvAFp8::program_name(64, false));
        assert_eq!(d.kda_core.name(), ProjectedKda::ling3_program_name(64, 64, StateDtype::Float32, false)?);
        // Without bucketed graphs no twin is bound.
        let mut exact = resolved(1, 64, MlaKvLayout::Fp8, KdaState::F32);
        exact.buckets = DecodeGraphBuckets::Off;
        assert!(programs(&exact, &cfg)?.live.is_none());
        Ok(())
    }

    #[test]
    fn tp2_splits_kda_heads_and_keeps_whole_owned_mla_programs() -> anyhow::Result<()> {
        let p = programs(&resolved(2, 128, MlaKvLayout::I8, KdaState::Bf16), &cfg())?;
        let d = &p.decode;
        assert_eq!(d.kda_core.name(), "ling32_kda_core_m128_bf16");
        assert_eq!(p.kda_commit.name(), "ling32_kda_commit_m128_bf16");
        assert_eq!(p.expert_input_quant.name(), "ling32_expert_input_quant");
        assert_eq!(p.prefill.kda_core.name(), "ling32_kda_core_m4096_bf16");
        assert_eq!(p.prefill.kda_o.name(), "native_attention_n4096_k4096_m4096_f32_static");
        assert_eq!(p.prefill.shared_ffn.down.name(), "native_attention_n4096_k640_m4096_f32_static");
        assert_eq!(d.kda_member.name(), "native_attention_n4096_k4096_m128");
        assert_eq!(d.router.name(), "ling32_bf16_projection_k4096_n512_f32_comp");
        assert_eq!(d.norm.name(), "ling32_rmsnorm_h4096");
        assert_eq!(d.kda_o.name(), "native_attention_n4096_k4096_m128_f32");
        assert_eq!(d.kda_beta.name(), "ling32_bf16_projection_k4096_n32");
        // One whole owner per MLA layer: 64 heads, BF16 output, no partial.
        assert_eq!(d.mla_attention.name(), "ling3_dense_mla_decode_h64_i8_m128");
        assert_eq!(d.mla_q_b.name(), "native_attention_n12288_k1536_m128");
        assert_eq!(d.mla_o.name(), "native_attention_n4096_k8192_m128");
        assert_eq!(d.mla_gate.program().name(), "ling3_bf16_projection_k4096_n64");
        assert_eq!(d.dense_ffn.gate_up.name(), "native_attention_n5120_k4096_m128");
        assert_eq!(d.dense_ffn.down.name(), "native_attention_n4096_k5120_m128_f32");
        assert_eq!(d.shared_ffn.gate_up.name(), "native_attention_n640_k4096_m128");
        assert_eq!(d.shared_ffn.down.name(), "native_attention_n4096_k640_m128_f32");
        assert!(programs(&resolved(3, 64, MlaKvLayout::Fp8, KdaState::F32), &cfg()).is_err());
        Ok(())
    }

    #[test]
    fn bms_binds_its_writers_at_64_rows_and_refuses_128() -> anyhow::Result<()> {
        let p = programs(&resolved(1, 64, MlaKvLayout::I4m, KdaState::F32), &cfg())?;
        assert_eq!(p.decode.mla_bms_latent.as_ref().map(Program::name), Some("ling3_mla_bms_latent"));
        assert_eq!(p.live.as_ref().and_then(|l| l.mla_bms_latent.as_ref()).map(Program::name),
            Some("ling3_mla_bms_latent_live"));
        let bms = p.bms.as_ref().expect("BMS writers");
        assert_eq!([bms.open_write.name(), bms.seal.name(), bms.seal_from.name()],
            ["ling3_mla_bms_open_write_i4m", "ling3_mla_bms_seal_i4m", "ling3_mla_bms_seal_from_i4m"]);
        assert_eq!(p.decode.mla_attention.name(), "ling3_dense_mla_decode_h64_i4m_m64");
        for record in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let error = programs(&resolved(1, 128, record, KdaState::F32), &cfg()).unwrap_err();
            assert!(matches!(error, ProgramError::Mla(LingMlaError::BmsDecodeRowsExceeded { max_rows: 128, .. })),
                "{error}");
        }
        Ok(())
    }

    #[test]
    fn every_bound_name_is_in_the_exporter() -> anyhow::Result<()> {
        let cfg = cfg();
        for ranks in [1, 2] {
            for rows in [64, 128] {
                for record in <MlaKvLayout as cuteafd_core::PhysicalKvLayout>::ALL.iter().copied() {
                    if record.is_bms() && rows > 64 { continue; }
                    for state in [KdaState::F32, KdaState::Bf16] {
                        let p = programs(&resolved(ranks, rows, record, state), &cfg)?;
                        for program in p.all() {
                            assert!(exporter_knows(program.name()), "{program:?} ({ranks} ranks, m{rows}, {record})");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// The NextN layer binds the exported BF16 eh_proj, the FP8 head gate and the unclamped
    /// shared SwiGLU.
    #[test]
    fn mtp_programs_are_exported_names() -> anyhow::Result<()> {
        assert_eq!(mtp_programs(&cfg(), 128)?.gate.program().name(), "native_attention_n64_k4096_m128");
        let p = mtp_programs(&cfg(), 64)?;
        assert_eq!(p.gate, Gate::Fp8(Program("native_attention_n64_k4096_m64".into())));
        assert!(exporter_knows(p.gate.program().name()));
        // The drafter's kernels bind layer 72's own FP8 gate, not the target's BF16 one.
        let resolved = resolved(1, 64, MlaKvLayout::Fp8, KdaState::F32);
        let decode = programs(&resolved, &cfg())?.decode;
        let phase = p.phase(&decode);
        assert_eq!((&phase.mla_gate, decode.mla_gate.program().name()), (&p.gate, "ling3_bf16_projection_k4096_n64"));
        assert_eq!(phase.ffn_activation.len(), cfg().mtp_layer() + 1);
        assert_eq!(phase.ffn_activation.last(), Some(&p.shared_activation));
        assert_eq!(p.eh_proj.name(), "ling3_bf16_projection_k8192_n4096");
        assert_eq!(p.shared_activation.name(), "ling3_swiglu_split_i1280");
        assert!(EXPORTED_FFN_GLUE.contains(&p.shared_activation.name()));
        let exporter = include_str!("../../../../../../python/tools/aot/export_b12x_ling3_aot.py");
        assert!(exporter.contains("1: ((4096, 64), (8192, 4096)),"), "the exporter emits the eh_proj shape");
        assert!(exporter.contains("(64, 4096, \"bf16\"),"), "the exporter emits the FP8 gate shape");
        Ok(())
    }

    #[test]
    fn ffn_activation_follows_the_loader_class_per_layer() -> anyhow::Result<()> {
        let cfg = cfg();
        for (ranks, dense, shared) in [(1, 10240, 1280), (2, 5120, 640)] {
            let family = FAMILIES[ranks - 1];
            let p = programs(&resolved(ranks, 64, MlaKvLayout::Fp8, KdaState::F32), &cfg)?;
            let names = p.decode.ffn_activation.iter().map(Program::name).collect::<Vec<_>>();
            assert_eq!(names.len(), 72);
            assert!(names[..4].iter().all(|n| *n == format!("{family}_swiglu_split_i{dense}")));
            assert!(names[4..64].iter().all(|n| *n == format!("{family}_swiglu_split_i{shared}")));
            assert!(names[64..].iter().all(|n| *n == format!("{family}_post_silu_split_w{shared}_c10")));
            assert_eq!(p.live.as_ref().unwrap().ffn_activation[70].name(), format!("{family}_post_silu_split_w{shared}_c10_live"));
        }
        let mut odd = cfg.clone();
        odd.shared_limits[66] = 7.5;
        assert!(matches!(programs(&resolved(1, 64, MlaKvLayout::Fp8, KdaState::F32), &odd),
            Err(ProgramError::Activation { layer: 66, .. })));
        Ok(())
    }
}
