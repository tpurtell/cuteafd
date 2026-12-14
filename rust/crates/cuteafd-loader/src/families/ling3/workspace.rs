//! Ling-3.2-flash step workspaces: the exact planes one coordinator rank's
//! decode/verify step or prefill unit carves, planned and served from this one
//! list ([`RankStep::planes`]).
//!
//! Activation and metadata planes are closed forms of the step rows and the
//! rank's geometry. The program scratch plane is the widest scratch any bound
//! program of the phase takes at its capacity: native FP8 projections quantize
//! `[capacity, K]` rows only at the 4096-row prefill stage (`quant_scratch_bytes`),
//! decode MLA keeps its split-K partials (at most 16 splits, the 1M-context
//! export), and the chunked prefill KDA core its state windows (provisional
//! until its manifest publishes `scratch_bytes_at_capacity`, #503). The engine
//! reads every bound program's scratch from its manifest and refuses, naming the
//! owner, a program wider than this plane. The KDA decode core's own scratch
//! is the separate `kda.scratch` owner ([`super::cache::KdaLayout::decode_scratch_bytes`]).
use anyhow::{ensure, Context, Result};

use super::cache::{align, KdaLayout, PAGE_ROWS};
use super::config::Ling3Config;

/// Rows of one KDA prefill chunk (the chunked kernel's state window).
pub const KDA_CHUNK_ROWS: u64 = 64;
/// Row capacity of every prefill program.
pub const PREFILL_CAPACITY: u64 = 4096;
/// Most split-K partials of a decode dense-MLA program (`ling3_attention_layout`).
pub const MLA_DECODE_SPLITS: u64 = 16;
/// TP2 receive slots of one lane on each rank of a pair: the attention exchange and the FFN
/// exchange, each at most one F32 `[rows, hidden]` partial. Roles are static, so a captured
/// decode section's receive pointers never change (engine `ling3::plan`).
pub const PEER_SLOTS_PER_LANE: u64 = 2;
/// Receive slots of a pair: one lane per prefill wave slot and one for the decode step.
pub fn peer_slots(waves: u64) -> u64 { PEER_SLOTS_PER_LANE * (waves + 1) }
/// The bucketed decode graphs' `DecodeStepHeader` (`live_rows_ptr` of every `*_live` launch).
pub const STEP_HEADER_BYTES: u64 = 16;
/// Fused MLA `qkv_a` row stride and the MLA latent record width.
const QKV_A_STRIDE: u64 = 2176;
const LATENT: u64 = 576;

/// Whether a workspace serves decode/verify (capacity `DECODE_ROWS`) or a prefill unit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    Decode,
    Prefill,
}

/// One named plane of a step workspace (each 256-byte aligned when carved).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plane {
    pub name: &'static str,
    pub bytes: u64,
}

/// One coordinator rank's step geometry.
#[derive(Debug, Clone, Copy)]
pub struct RankStep<'a> {
    pub cfg: &'a Ling3Config,
    pub kda: KdaLayout,
    /// Coordinator ranks (1 or 2): the dense/shared FFN width divides by it.
    pub ranks: u64,
    /// Whether this rank owns at least one MLA layer (whole heads).
    pub mla: bool,
    /// Per-request context cap: page-table width.
    pub context: u64,
    /// With a drafter the `kda.replay` owner holds verify replay; without one each
    /// step carries one layer's replay rows the core writes and nothing reads.
    pub drafter: bool,
}

impl RankStep<'_> {
    /// The widest dense-or-shared FFN this rank runs: the shared expert of every
    /// MoE layer, and the dense FFN only when dense layers exist.
    pub fn ffn_width(&self) -> u64 {
        let dense = if self.cfg.first_dense > 0 { self.cfg.dense_intermediate } else { 0 };
        (self.cfg.shared_intermediate.max(dense) as u64) / self.ranks
    }

    fn mla_heads(&self) -> u64 { if self.mla { self.cfg.heads as u64 } else { 0 } }

    /// The phase's program capacity at `rows` live rows.
    pub fn capacity(phase: Phase, rows: u64) -> u64 {
        match phase { Phase::Decode => rows, Phase::Prefill => PREFILL_CAPACITY }
    }

    /// Native FP8 projection scratch at `capacity`: the prefill stage quantizes its BF16 input
    /// (`[capacity, K]` E4M3 then `[capacity, K/128]` F32) for the widest K; GEMV decode takes 256.
    pub fn projection_scratch(&self, phase: Phase) -> u64 {
        if phase == Phase::Decode { return 256; }
        let c = self.cfg;
        let widest = [c.hidden as u64, self.kda.channels(), self.ffn_width(), c.q_lora_rank as u64,
            self.mla_heads() * c.v_head_dim as u64].into_iter().max().unwrap_or(0);
        (align(PREFILL_CAPACITY * widest) + align(PREFILL_CAPACITY * (widest / 128) * 4)).max(256)
    }

    /// Dense MLA scratch: decode split-K partial outputs and LSEs; extend runs one split.
    pub fn attention_scratch(&self, phase: Phase, rows: u64) -> u64 {
        let heads = self.mla_heads();
        if phase == Phase::Prefill || heads == 0 { return 0; }
        let a = |n: u64| n.div_ceil(1024) * 1024;
        a(rows * heads * MLA_DECODE_SPLITS * 512 * 2) + a(rows * heads * MLA_DECODE_SPLITS * 4)
    }

    /// Chunked prefill KDA core scratch: its decode-form pack at capacity plus one
    /// 128 x 128 F32 state window per head per chunk.
    pub fn kda_prefill_scratch(&self) -> Result<u64> {
        let windows = self.kda.heads.checked_mul(PREFILL_CAPACITY / KDA_CHUNK_ROWS)
            .and_then(|n| n.checked_mul(self.kda.head_dim * self.kda.head_dim * 4)).context("Ling KDA chunk windows")?;
        self.kda.decode_scratch_bytes(PREFILL_CAPACITY)?.checked_add(windows).context("Ling KDA prefill scratch")
    }

    /// Every plane of one step of `rows` rows. Stage planes (`stage.*`) of the
    /// KDA, MLA and FFN sub-steps alias one region, the widest of them.
    pub fn planes(&self, phase: Phase, rows: u64) -> Result<Vec<Plane>> {
        ensure!(rows > 0 && rows <= PREFILL_CAPACITY, "Ling step of {rows} rows");
        let h = self.cfg.hidden as u64;
        let capacity = Self::capacity(phase, rows);
        let batch = if phase == Phase::Decode { rows } else { 1 };
        let pages = self.context.div_ceil(PAGE_ROWS);
        let plane = |name, bytes| Plane { name, bytes };
        let mut planes = vec![
            plane("hidden", rows * h * 2), plane("x", rows * h * 2), plane("delta", rows * h * 2),
            plane("update", rows * h * 2),
            plane("stage", self.stage_bytes(rows)?),
            plane("tokens", rows * 4), plane("kda.slots", rows * 4), plane("kda.first", rows * 4),
            plane("mla.slots", rows * 8), plane("positions", rows * 3 * 8), plane("inv_freq", 32 * 4),
            plane("page_table", batch * pages * 4), plane("seqlens", batch * 4), plane("cu_seqlens", (batch + 1) * 4),
        ];
        if phase == Phase::Decode {
            planes.push(plane("kda.tables", 3 * rows * 4));
            planes.push(plane("step_header", STEP_HEADER_BYTES));
        }
        if self.ranks == 2 {
            // A pair's split output projections emit this rank's F32 partial; the reduce adds
            // both ranks' partials in rank order into `sum` and rounds once to BF16.
            planes.push(plane("partial", rows * h * 4));
            planes.push(plane("sum", rows * h * 4));
        }
        if phase == Phase::Prefill || !self.drafter {
            // The core's replay operand: `max(capacity, 64)` rows at decode, one 64-row chunk in prefill.
            let replay_rows = if phase == Phase::Prefill { KDA_CHUNK_ROWS } else { capacity.max(KDA_CHUNK_ROWS) };
            planes.push(plane("kda.replay", self.kda.replay_bytes(replay_rows)? / self.kda.layers));
        }
        let kda_core = if phase == Phase::Prefill { self.kda_prefill_scratch()? } else { 0 };
        let scratch = [self.projection_scratch(phase), self.attention_scratch(phase, capacity), kda_core]
            .into_iter().max().unwrap_or(0);
        planes.push(plane("scratch", scratch));
        Ok(planes)
    }

    /// The aliased stage region: KDA (q, k, v, f, g, out, beta), MLA (qkv_a, q_resid, q,
    /// query, attn, lse, gate logits, uv) and FFN + router (gate, up, act, shared,
    /// logits, ids, weights) sub-planes, each 256-aligned.
    fn stage_bytes(&self, rows: u64) -> Result<u64> {
        let c = self.cfg;
        let (h, d, kh, mh, w) = (c.hidden as u64, self.kda.channels(), self.kda.heads, self.mla_heads(), self.ffn_width());
        let sum = |parts: &[u64]| parts.iter().map(|&bytes| align(bytes)).sum::<u64>();
        let kda = sum(&[rows * d * 2, rows * d * 2, rows * d * 2, rows * d * 2, rows * d * 2, rows * d * 2, rows * kh * 2]);
        let mla = if mh == 0 { 0 } else {
            sum(&[rows * QKV_A_STRIDE * 2, rows * c.q_lora_rank as u64 * 2, rows * mh * c.q_head_dim() as u64 * 2,
                rows * mh * LATENT * 2, rows * mh * c.kv_lora_rank as u64 * 2, rows * mh * 4, rows * mh * 2,
                rows * mh * c.v_head_dim as u64 * 2])
        };
        let topk = c.topk as u64;
        let ffn = sum(&[rows * w * 2, rows * w * 2, rows * w * 2, rows * h * 2, rows * c.experts as u64 * 4,
            rows * topk * 4, rows * topk * 4]);
        Ok(kda.max(mla).max(ffn))
    }

    fn total(&self, phase: Phase, rows: u64) -> Result<u64> {
        self.planes(phase, rows)?.iter().try_fold(0u64, |sum, plane| sum.checked_add(align(plane.bytes)))
            .context("Ling step workspace overflows")
    }

    /// The rank's decode/verify workspace at `rows` (`DECODE_ROWS`), the `.decode` owner.
    pub fn decode_bytes(&self, rows: u64) -> Result<u64> { self.total(Phase::Decode, rows) }

    /// One prefill unit's workspace at `rows`, a `.unit.{w}` owner.
    pub fn unit_bytes(&self, rows: u64) -> Result<u64> { self.total(Phase::Prefill, rows) }
}

/// RTX expert workspace for onboarded layers at `rows`: top-k routed rows of
/// gate|up (BF16) and the F32 partial combine.
pub fn rtx_expert_bytes(cfg: &Ling3Config, rows: u64, width: u64) -> u64 {
    align(rows * cfg.topk as u64 * (2 * 2 * width + 4 * cfg.hidden as u64))
}

/// The FP8 class package's decode workspace at its 64-row brick: the program scratch (route
/// metadata, pair tables, the BF16 rows, gate|up and the SwiGLU product) and one BF16 output.
/// The coordinator checks both against its installed package before allocating.
pub fn rtx_fp8_workspace(cfg: &Ling3Config) -> (u64, u64) {
    let (rows, hidden, width) = (cuteafd_core::expert_geometry::LingFixed64::FP8_CAPACITY as u64, cfg.hidden as u64,
        cfg.moe_intermediate as u64);
    let pairs = rows * cfg.topk as u64;
    let scratch = [(4 + 3 * cfg.experts as u64 + 1) * 4, pairs * 4, pairs * 4, pairs * hidden * 2, pairs * 2 * width * 2,
        pairs * width * 2].iter().map(|bytes| bytes.next_multiple_of(1024)).sum();
    (scratch, rows * hidden * 2)
}

/// SM121 K45 class-bank owner census. The coordinator has no worker DSOs.
/// The worker independently sizes its authenticated manifests in Exl3Worker::plan_banks
/// and SparkAdmission checks the retained device and pinned bytes separately.
pub fn spark_k4_workspace(banks: &crate::plan::experts::LingRankBanks, executions: &cuteafd_core::SparkExecutions)
    -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
    use cuteafd_core::expert_geometry::LingFixed64;
    use super::kit::SPARK_PREFILL_CAPACITY;
    const DECODE: u64 = LingFixed64::EXL3_CAPACITY as u64;
    const HIDDEN: u64 = 4096;
    const TOPK: u64 = 8;
    const EXPERTS: u64 = 512;
    let width = banks.required().iter().map(|bank| bank.width() as u64).max().context("empty Ling Spark rank")?;
    executions.workspace_bytes(|extent| {
        let rows = u64::from(extent.compiled);
        let wide = extent.compiled == SPARK_PREFILL_CAPACITY && extent.owner == cuteafd_core::ExecutionOwner::Prefill;
        ensure!(rows == DECODE || wide, "unsupported Ling Spark owner {extent:?}");
        // Per-name maxima across the SM121 programs. m2752 aliases rotation_up
        // to rotation_gate, so only m80 needs a distinct up plane. Both alias FC2.
        let planes = (rows * TOPK * (HIDDEN + 3 * width) + DECODE * TOPK * HIDDEN + rows * HIDDEN) * 2;
        // route_pack_capacity buckets only the metadata. The block size and
        // packed_gemm_scratch_elements cap differ for warp-specialized prefill.
        let block = if wide { 64 } else { 8 };
        let slots = rows.next_power_of_two() * TOPK + EXPERTS * (block - 1);
        let routing = (slots + slots.div_ceil(block) + 2 * EXPERTS + 1) * 4 + 16;
        let shared = planes + routing + 2 * (if wide { 12 } else { 3 } << 20);
        // A wide owner retains m80 too. Each program has its own zeroed
        // counters and LUT. Executions share immutable code, never workspace.
        let programs = 1 + u64::from(wide);
        let private = banks.required().len() as u64 * programs * (776 + 4096);
        Ok::<_, anyhow::Error>(cuteafd_core::OwnerBytes { scratch: shared + private, io: rows * (HIDDEN * 2 + TOPK * 8),
            pinned_staging: u64::from(extent.staging_rows) * TOPK * 8 })
    })?.context("Ling Spark execution workspace overflow")
}

/// Sizing-only forecast outside the fixed m80 K4 execution contract:
/// every admitted prefill wave plus one decode lane of routed rows, each with
/// the rank's widest slice of gate|up (BF16) and an F32 partial reply.
pub fn spark_execution_bytes(cfg: &Ling3Config, unit_rows: u64, waves: u64, decode_rows: u64, width: u64) -> u64 {
    let rows = unit_rows * waves + decode_rows;
    align(rows * cfg.topk as u64 * (2 * 2 * width + 4 * cfg.hidden as u64))
}

/// The NextN step owners (`ling3.mtp.scratch`, head GPU): one whole-head decode workspace at
/// `DECODE_ROWS` (the target's own planes, MLA stage included; the `stage` plane also holds the
/// `[rows, 2 x hidden]` `eh_proj` input before the block runs) and the BF16 capture of one
/// prefill call's final-normed hidden rows (`prefill_rows`, every wave), which the canonical
/// catch-up reads in `DECODE_ROWS` blocks.
pub fn mtp_bytes(cfg: &Ling3Config, decode_rows: u64, prefill_rows: u64, context: u64) -> Result<u64> {
    let capture = align(prefill_rows * cfg.hidden as u64 * 2);
    mtp_step(cfg, context)?.decode_bytes(decode_rows)?.checked_add(capture).context("Ling MTP step owners overflow")
}

fn mtp_step(cfg: &Ling3Config, context: u64) -> Result<RankStep<'_>> {
    Ok(RankStep { cfg, kda: KdaLayout::new(cfg, 1, super::cache::KdaState::F32)?, ranks: 1, mla: true, context,
        drafter: true })
}

/// The step planes the host writes for the NextN layer.
pub const MTP_UPLOADS: [&str; 6] = ["tokens", "mla.slots", "positions", "page_table", "seqlens", "cu_seqlens"];

/// The pinned staging of each [`MTP_UPLOADS`] plane (`ling3.mtp.uploads.{plane}`), whole extents.
pub fn mtp_uploads(cfg: &Ling3Config, decode_rows: u64, context: u64) -> Result<Vec<(&'static str, u64)>> {
    let planes = mtp_step(cfg, context)?.planes(Phase::Decode, decode_rows)?;
    MTP_UPLOADS.into_iter().map(|name| Ok((name, planes.iter().find(|p| p.name == name)
        .with_context(|| format!("Ling MTP upload plane {name} missing"))?.bytes))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::ling3::cache::KdaState;

    fn cfg() -> Ling3Config {
        Ling3Config::from_hf(&serde_json::from_str(include_str!("fixtures/config.json")).unwrap()).unwrap()
    }

    fn step(cfg: &Ling3Config, ranks: usize, mla: bool, drafter: bool) -> RankStep<'_> {
        RankStep { cfg, kda: KdaLayout::new(cfg, ranks, KdaState::F32).unwrap(), ranks: ranks as u64, mla,
            context: 262_144, drafter }
    }

    #[test]
    fn spark_workspace_matches_the_m80_bank_census() -> Result<()> {
        use crate::families::ling3::routed::{LingRoutedFormat, LingRoutedRole};
        use crate::plan::experts::{ling_bank_recipe, LingHome};
        let cfg = cfg();
        let layers = cfg.routed_layers();
        // Device totals from the linked TP2/TP4 SM121 manifests, one decode
        // and one prefill owner. Only pinned route staging scales with waves.
        for (world, device_bytes) in [(2, 41_170_504), (4, 39_223_912)] {
            let recipe = ling_bank_recipe(&cfg, LingRoutedFormat::Exl3K45Mul1, LingHome::default(),
                LingHome { world, layers: &layers })?;
            for waves in [1, 3] {
                let executions = crate::plan::families::ling3::spark_executions(16, 64, waves)?;
                for banks in recipe.ranks(LingRoutedRole::Spark) {
                    let owner = spark_k4_workspace(banks, &executions)?;
                    assert_eq!(owner.device_bytes, device_bytes);
                    assert_eq!(owner.pinned_bytes, (16 + waves * 64) * 8 * 8);
                    if world == 4 {
                        // TP4 exports from #755 job 15308, both classes at widths 256/384.
                        let mut wide = executions.clone();
                        wide.prefill.capacity = 2752;
                        wide.prefill.unit_rows = 2752;
                        wide.prefill.compiled_capacity = 2752;
                        let owner = spark_k4_workspace(banks, &wide)?;
                        assert_eq!(owner.device_bytes, 19_611_956 + 307_060_788);
                        assert_eq!(owner.pinned_bytes, (16 + waves * 2752) * 8 * 8);
                        wide.decode[0].compiled_capacity = 2752;
                        assert!(spark_k4_workspace(banks, &wide).is_err());
                    }
                }
            }
        }
        Ok(())
    }

    /// The scratch the exported `fp8-ling3/rtx/tp1-w1280-once0-v1` bridge reports at m64.
    #[test]
    fn fp8_workspace_matches_the_class_package() {
        assert_eq!(rtx_fp8_workspace(&cfg()), (8_137_728, 64 * 4096 * 2));
    }

    #[test]
    fn workspaces_scale_with_rows_and_split_with_heads() {
        let cfg = cfg();
        let (one, half) = (step(&cfg, 1, true, false), step(&cfg, 2, true, false));
        assert!(one.decode_bytes(128).unwrap() > one.decode_bytes(64).unwrap());
        assert!(half.decode_bytes(64).unwrap() < one.decode_bytes(64).unwrap());
        assert!(one.unit_bytes(4096).unwrap() > one.unit_bytes(1024).unwrap());
        assert!(spark_execution_bytes(&cfg, 4096, 3, 64, 384) > spark_execution_bytes(&cfg, 4096, 1, 64, 384));
    }

    /// The planes are the engine's own carve-outs, by name, at the release geometry.
    #[test]
    fn planes_are_exact_closed_forms() {
        let cfg = cfg();
        let one = step(&cfg, 1, true, false);
        let planes = one.planes(Phase::Decode, 64).unwrap();
        let get = |name: &str| planes.iter().find(|p| p.name == name).unwrap().bytes;
        assert_eq!(get("hidden"), 64 * 4096 * 2);
        // KDA stage: six [64, 8192] BF16 planes and beta; MLA stage is wider (query 64 x 64 x 576).
        let mla = [64 * 2176 * 2, 64 * 1536 * 2, 64 * 64 * 192 * 2, 64 * 64 * 576 * 2, 64 * 64 * 512 * 2,
            64 * 64 * 4, 64 * 64 * 2, 64 * 64 * 128 * 2u64].iter().map(|&b| align(b)).sum::<u64>();
        assert_eq!(get("stage"), mla.max(6 * 64 * 8192 * 2 + align(64 * 64 * 2)));
        assert_eq!(get("page_table"), 64 * 4096 * 4);
        // No drafter: one layer's replay at DECODE_ROWS; decode MLA keeps 16 split partials.
        assert_eq!(get("kda.replay"), KdaLayout::new(&cfg, 1, KdaState::F32).unwrap().replay_bytes(64).unwrap() / 63);
        assert_eq!(get("scratch"), 64 * 64 * 16 * 512 * 2 + 64 * 64 * 16 * 4);
        assert!(step(&cfg, 1, true, true).planes(Phase::Decode, 64).unwrap().iter().all(|p| p.name != "kda.replay"));
        // Decode carries the bucketed graphs' step header; only a pair carries reduce planes.
        assert_eq!(get("step_header"), 16);
        assert!(planes.iter().all(|p| p.name != "partial" && p.name != "sum"));
        let half = step(&cfg, 2, true, false);
        for (phase, rows) in [(Phase::Decode, 128u64), (Phase::Prefill, 2752)] {
            let pair = half.planes(phase, rows).unwrap();
            for name in ["partial", "sum"] {
                assert_eq!(pair.iter().find(|p| p.name == name).unwrap().bytes, rows * 4096 * 4, "{name}");
            }
        }
        assert!(one.planes(Phase::Prefill, 2752).unwrap().iter().all(|p| p.name != "step_header"));
        // Prefill: the chunked KDA core is the widest program scratch; the FP8 quantizer
        // reads the dense FFN's K of 10240.
        let unit = one.planes(Phase::Prefill, 2752).unwrap();
        let scratch = unit.iter().find(|p| p.name == "scratch").unwrap().bytes;
        assert_eq!(one.projection_scratch(Phase::Prefill), 4096 * 10240 + 4096 * 80 * 4);
        assert_eq!(scratch, one.kda_prefill_scratch().unwrap().max(one.projection_scratch(Phase::Prefill)));
        assert_eq!(one.kda_prefill_scratch().unwrap() - one.kda.decode_scratch_bytes(4096).unwrap(),
            64 * 64 * 128 * 128 * 4);
        // Totals are the planes, each 256-aligned.
        assert_eq!(one.unit_bytes(2752).unwrap(), unit.iter().map(|p| align(p.bytes)).sum::<u64>());
    }
}

#[test]
fn ling_spark_endpoint_ledger_at_wide_capacity() -> Result<()> {
    let geometry = cuteafd_core::ExpertGeometry::ling3("once0-v1").map_err(anyhow::Error::msg)?;
    let working = crate::placement::SparkWorkingSet {
        rtx_layers: vec![], spark_layers: vec![4], spark_ranks: 4, prefill_lanes: 3,
    };
    for (rows, rings, exchange) in [(64, 134_217_728, 1_581_696), (2752, 363_823_104, 68_007_552)] {
        let io = working.rank_io(0, geometry, rows, true, crate::plan::layout::spark_ring_geometry(1))?;
        assert_eq!(io.mapped_rings, rings);
        assert_eq!(io.intake + io.host_exchange + io.row_indices + io.endpoint_staging, exchange);
    }
    Ok(())
}
