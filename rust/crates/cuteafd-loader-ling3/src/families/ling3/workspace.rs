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

pub const IMAGE_UPLOAD_OWNER: &str = "ling3.r0.image_uploads";

/// Bytes per little-endian row index in the image scatter ABI.
pub const IMAGE_INDEX_BYTES: usize = std::mem::size_of::<u32>();

/// One fully occupied unit per wave slot. Each bounded fragment has its
/// own completion record and always follows the mapped SM copy path.
pub fn image_uploads(hidden: usize, rows: u64, waves: u64) -> Result<cuteafd_loader_io::shared::token_table::UploadShape> {
    use cuteafd_loader_io::shared::token_table::{METADATA_SM_COPY_BYTES as LIMIT, UploadShape};
    ensure!(hidden > 0 && (1..=PREFILL_CAPACITY).contains(&rows) && waves > 0, "invalid Ling image staging geometry");
    let waves = usize::try_from(waves)?;
    let rows = usize::try_from(rows)?;
    let features = hidden.checked_mul(rows * 2).context("Ling image staging overflow")?;
    let mut shape = UploadShape::default();
    shape.append(&[LIMIT], (features / LIMIT).checked_mul(waves).context("Ling image fragment count")?)?;
    shape.append(&[features % LIMIT, rows * IMAGE_INDEX_BYTES], waves)?;
    Ok(shape)
}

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
    Prefill { members: u64 },
}

impl Phase {
    /// Native execution admits only singleton units until segmented attention is qualified.
    pub const NATIVE_PREFILL: Self = Self::Prefill { members: 1 };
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
        match phase { Phase::Decode => rows, Phase::Prefill { .. } => PREFILL_CAPACITY }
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
        if phase != Phase::Decode || heads == 0 { return 0; }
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
        // Decode has one entry per query row. Prefill pads each member's
        // page row to the widest context, including shared prefix pages.
        let batch = match phase {
            Phase::Decode => rows,
            Phase::Prefill { members } => {
                ensure!((1..=rows.min(KDA_CHUNK_ROWS)).contains(&members),
                    "Ling prefill cannot fit {members} members into {rows} rows");
                members
            }
        };
        ensure!(self.context > 0 && self.context <= i32::MAX as u64,
            "Ling context {} does not fit MLA sequence lengths", self.context);
        let table_bytes = self.context.div_ceil(PAGE_ROWS).checked_mul(batch)
            .and_then(|entries| entries.checked_mul(4)).context("Ling MLA page table size overflow")?;
        let plane = |name, bytes| Plane { name, bytes };
        let mut planes = vec![
            plane("hidden", rows * h * 2), plane("x", rows * h * 2), plane("delta", rows * h * 2),
            plane("update", rows * h * 2),
            plane("stage", self.stage_bytes(rows)?),
            plane("tokens", rows * 4), plane("kda.slots", rows * 4), plane("kda.first", rows * 4),
            plane("mla.slots", rows * 8), plane("positions", rows * 3 * 8), plane("inv_freq", 32 * 4),
            plane("page_table", table_bytes), plane("seqlens", batch * 4), plane("cu_seqlens", (batch + 1) * 4),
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
        if phase != Phase::Decode || !self.drafter {
            // The core's replay operand: `max(capacity, 64)` rows at decode, one 64-row chunk in prefill.
            let replay_rows = if phase != Phase::Decode { KDA_CHUNK_ROWS } else { capacity.max(KDA_CHUNK_ROWS) };
            planes.push(plane("kda.replay", self.kda.replay_bytes(replay_rows)? / self.kda.layers));
        }
        let kda_core = if phase != Phase::Decode { self.kda_prefill_scratch()? } else { 0 };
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

    pub fn total(&self, phase: Phase, rows: u64) -> Result<u64> {
        self.planes(phase, rows)?.iter().try_fold(0u64, |sum, plane| sum.checked_add(align(plane.bytes)))
            .context("Ling step workspace overflows")
    }

    /// The rank's decode/verify workspace at `rows` (`DECODE_ROWS`), the `.decode` owner.
    pub fn decode_bytes(&self, rows: u64) -> Result<u64> { self.total(Phase::Decode, rows) }

    /// One prefill unit's workspace at `rows`, a `.unit.{w}` owner.
    pub fn unit_bytes(&self, rows: u64) -> Result<u64> { self.total(Phase::NATIVE_PREFILL, rows) }
}

/// The FP8 class package's decode workspace at its 64-row brick for `width` (TP1 1280 or TP2 640):
/// the program scratch (route metadata, pair tables, the BF16 rows, gate|up and the SwiGLU
/// product) and one BF16 output. The coordinator checks both against its installed package
/// before allocating.
pub fn rtx_fp8_workspace_for(cfg: &Ling3Config, width: u64) -> (u64, u64) {
    let (rows, hidden) = (cuteafd_core::expert_geometry::LingFixed64::FP8_CAPACITY as u64, cfg.hidden as u64);
    let pairs = rows * cfg.topk as u64;
    let scratch = [(4 + 3 * cfg.experts as u64 + 1) * 4, pairs * 4, pairs * 4, pairs * hidden * 2, pairs * 2 * width * 2,
        pairs * width * 2].iter().map(|bytes| bytes.next_multiple_of(1024)).sum();
    (scratch, rows * hidden * 2)
}

/// Whole TP1 FP8 class package workspace (NextN and 1-RTX onboarded FP8 experts).
pub fn rtx_fp8_workspace(cfg: &Ling3Config) -> (u64, u64) {
    rtx_fp8_workspace_for(cfg, cfg.moe_intermediate as u64)
}

/// Exact SM120 m80 EXL3 K4 MUL1 RTX expert workspace (`LingExl3::workspace_bytes`):
/// shared mixed-Trellis m80 planes, packed route tables, SM120 FC1/FC2 scratch caps,
/// per-bank zeroed barrier workspace + `mul1` LUT, and the owner's BF16 output plane.
/// Fixed at the 80-row brick regardless of `PREFILL_ROWS`.
pub fn rtx_exl3_workspace(cfg: &Ling3Config, width: u64, banks: usize) -> u64 {
    const ROWS: u64 = cuteafd_core::expert_geometry::LingFixed64::EXL3_CAPACITY as u64;
    const BLOCK: u64 = 8;
    const SM120_SMS: u64 = 188;
    const TRELLIS_LUT_BYTES: u64 = 4096;
    let (hidden, topk, experts) = (cfg.hidden as u64, cfg.topk as u64, cfg.experts as u64);
    let routes = ROWS * topk;
    // Shared manifest planes: rotation_gate (FC2 aliases it), rotation_up (distinct for
    // non-fused m80 decode), fc1 (2*width), activated (width), and the manifest output.
    let planes = (routes * (2 * hidden + 3 * width) + ROWS * hidden) * 2;
    // Canonical route_pack_capacity bucket for m80 metadata.
    let bucket_slots = ROWS.next_power_of_two() * topk + experts * (BLOCK - 1);
    let routing = (bucket_slots + bucket_slots.div_ceil(BLOCK) + 2 * experts + 1) * 4 + 16;
    // packed_gemm_scratch_elements uses unbucketed max_packed_route_slots(routes, 8, experts).
    let raw_slots = routes + experts * (BLOCK - 1);
    let raw_slots = if routes < experts { (routes * BLOCK).min(raw_slots) } else { raw_slots };
    let cap = SM120_SMS * 4 * BLOCK * 256;
    let fc1_scratch = (2 * width * raw_slots).min(cap) * 2 * 4;
    let fc2_scratch = (hidden * raw_slots).min(cap) * 2 * 4;
    // Per-bank private zeroed barrier workspace + trellis LUT (blocks_per_sm <= 2 < 4).
    let private = banks as u64 * ((SM120_SMS * 4 + 2) * 4 + TRELLIS_LUT_BYTES);
    // LingExl3 allocates its own BF16 output buffer on top of Exl3Workspace::plan_banks.
    let owner_output = ROWS * hidden * 2;
    planes + routing + fc1_scratch + fc2_scratch + private + owner_output
}

/// SM121 official FP8 class-bank owner census matching `Fp8Groups` and `Fp8Worker`:
/// one shared m64 scratch allocation across the rank's bank groups, plus per-group
/// wire-input/routes/BF16-output device planes and per-group pinned route staging.
pub fn spark_fp8_workspace(
    cfg: &Ling3Config,
    banks: &crate::plan::experts::ling::LingRankBanks,
    executions: &cuteafd_core::SparkExecutions,
) -> Result<cuteafd_core::expert_geometry::SparkWorkspaceBytes> {
    const EXPORT: u64 = cuteafd_core::expert_geometry::LingFixed64::FP8_CAPACITY as u64;
    let groups = u64::try_from(banks.required().len())?;
    ensure!(groups > 0, "empty Ling Spark rank");
    let max_width = banks.required().iter().map(|bank| bank.width() as u64).max().context("empty Ling Spark rank")?;
    let (hidden, topk) = (cfg.hidden as u64, cfg.topk as u64);
    let scratch = rtx_fp8_workspace_for(cfg, max_width).0;
    let row_io = (hidden + hidden / 32) + topk * 8 + hidden * 2;
    executions.workspace_bytes(|extent| {
        ensure!(u64::from(extent.compiled) == EXPORT, "unsupported Ling FP8 Spark owner {extent:?}");
        Ok::<_, anyhow::Error>(cuteafd_core::OwnerBytes {
            scratch,
            io: groups * u64::from(extent.capacity) * row_io,
            pinned_staging: groups * u64::from(extent.staging_rows) * topk * 8,
        })
    })?.context("Ling FP8 Spark execution workspace overflow")
}

/// SM121 K45 class-bank owner census. The coordinator has no worker DSOs.
/// The worker independently sizes its authenticated manifests in Exl3Worker::plan_banks
/// and SparkAdmission checks the retained device and pinned bytes separately.
pub fn spark_k4_workspace(banks: &crate::plan::experts::ling::LingRankBanks, executions: &cuteafd_core::SparkExecutions)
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
        Ling3Config::from_hf(&serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/ling3/fixtures/config.json")).unwrap()).unwrap()
    }

    fn step(cfg: &Ling3Config, ranks: usize, mla: bool, drafter: bool) -> RankStep<'_> {
        RankStep { cfg, kda: KdaLayout::new(cfg, ranks, KdaState::F32).unwrap(), ranks: ranks as u64, mla,
            context: 262_144, drafter }
    }

    #[test]
    fn prefill_members_charge_only_the_aligned_table_growth() -> Result<()> {
        let cfg = cfg();
        let s = step(&cfg, 1, true, false);
        let single = s.unit_bytes(4096)?;
        // 64 full page rows. Only the 65th cumulative offset crosses an alignment boundary.
        assert_eq!(s.total(Phase::Prefill { members: 64 }, 4096)?, single + 63 * 4096 * 4 + 256);
        for (members, rows) in [(0, 64), (2, 1), (65, 4096), (u64::MAX, 4096)] {
            assert!(s.total(Phase::Prefill { members }, rows).is_err());
        }
        for context in [0, i32::MAX as u64 + 1, u64::MAX] {
            assert!(RankStep { context, ..s }.unit_bytes(64).is_err());
        }
        Ok(())
    }

    #[test]
    fn spark_workspace_matches_the_m80_bank_census() -> Result<()> {
        use crate::{families::ling3::routed::LingRoutedFormat, families::ling3::routed::LingRoutedRole};
        use crate::plan::experts::ling::{ling_bank_recipe, LingHome};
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

    /// The scratch the exported `fp8-ling3/rtx/tp1-w1280-once0-v1` and TP2 w640 bridges report at m64.
    #[test]
    fn fp8_workspace_matches_the_class_package() {
        let cfg = cfg();
        assert_eq!(rtx_fp8_workspace(&cfg), (8_137_728, 64 * 4096 * 2));
        assert_eq!(rtx_fp8_workspace_for(&cfg, 1280), rtx_fp8_workspace(&cfg));
        // TP2 halves the gate|up and SwiGLU scratch planes while keeping metadata/BF16 rows/output fixed.
        let (tp2_scratch, tp2_out) = rtx_fp8_workspace_for(&cfg, 640);
        assert_eq!(tp2_out, 64 * 4096 * 2);
        assert_eq!(rtx_fp8_workspace(&cfg).0 - tp2_scratch, 512 * 3 * 640 * 2);
    }

    #[test]
    fn rtx_exl3_and_spark_fp8_workspaces_match_exact_m80_and_m64_contracts() -> Result<()> {
        use crate::{families::ling3::routed::LingRoutedFormat, families::ling3::routed::LingRoutedRole};
        use crate::plan::experts::ling::{ling_bank_recipe, LingHome};
        let cfg = cfg();
        // SM120 EXL3 m80 workspace: fixed at the 80-row brick regardless of prefill width.
        // TP1 w1280 1-bank: planes (16_056_320) + routing (24_852) + fc1/fc2 scratch (24_641_536)
        // + 1-bank private (3_016 + 4_096) + owner output (655_360) = 41_385_180.
        assert_eq!(rtx_exl3_workspace(&cfg, 1280, 1), 41_385_180);
        assert_eq!(rtx_exl3_workspace(&cfg, 1280, 2), 41_385_180 + 7_112);
        // TP2 w640 reduces only the fc1+activated planes by 640 * 3 * 640 * 2 = 2_457_600 bytes.
        assert_eq!(rtx_exl3_workspace(&cfg, 640, 1), 41_385_180 - 2_457_600);
        assert_eq!(rtx_exl3_workspace(&cfg, 640, 2), 41_385_180 - 2_457_600 + 7_112);

        // SM121 FP8 Spark workspace across TP4 ranks (both once0 and post10 groups present).
        let layers = cfg.routed_layers();
        let recipe = ling_bank_recipe(&cfg, LingRoutedFormat::Fp8, LingHome::default(),
            LingHome { world: 4, layers: &layers })?;
        let executions = crate::plan::families::ling3::spark_executions_fp8(64, 64, 3)?;
        for banks in recipe.ranks(LingRoutedRole::Spark) {
            let groups = banks.required().len() as u64;
            let width = banks.required().iter().map(|b| b.width() as u64).max().unwrap();
            let scratch = rtx_fp8_workspace_for(&cfg, width).0;
            let row_io = (4096 + 4096 / 32) + 8 * 8 + 4096 * 2;
            let owner = spark_fp8_workspace(&cfg, banks, &executions)?;
            // One decode owner (64 rows, 1 unit) + one prefill owner (64 rows, 3 units).
            assert_eq!(owner.device_bytes, 2 * (scratch + groups * 64 * row_io));
            assert_eq!(owner.pinned_bytes, (1 + 3) * groups * 64 * 8 * 8);
        }
        Ok(())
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
        for (phase, rows) in [(Phase::Decode, 128u64), (Phase::NATIVE_PREFILL, 2752)] {
            let pair = half.planes(phase, rows).unwrap();
            for name in ["partial", "sum"] {
                assert_eq!(pair.iter().find(|p| p.name == name).unwrap().bytes, rows * 4096 * 4, "{name}");
            }
        }
        assert!(one.planes(Phase::NATIVE_PREFILL, 2752).unwrap().iter().all(|p| p.name != "step_header"));
        // Prefill: the chunked KDA core is the widest program scratch; the FP8 quantizer
        // reads the dense FFN's K of 10240.
        let unit = one.planes(Phase::NATIVE_PREFILL, 2752).unwrap();
        let scratch = unit.iter().find(|p| p.name == "scratch").unwrap().bytes;
        assert_eq!(one.projection_scratch(Phase::NATIVE_PREFILL), 4096 * 10240 + 4096 * 80 * 4);
        assert_eq!(scratch, one.kda_prefill_scratch().unwrap().max(one.projection_scratch(Phase::NATIVE_PREFILL)));
        assert_eq!(one.kda_prefill_scratch().unwrap() - one.kda.decode_scratch_bytes(4096).unwrap(),
            64 * 64 * 128 * 128 * 4);
        // Totals are the planes, each 256-aligned.
        assert_eq!(one.unit_bytes(2752).unwrap(), unit.iter().map(|p| align(p.bytes)).sum::<u64>());
    }
}

#[test]
fn ling_spark_endpoint_ledger_at_wide_capacity() -> Result<()> {
    let geometry = cuteafd_core::ExpertGeometry::ling3("once0-v1").map_err(anyhow::Error::msg)?;
    let working = cuteafd_loader_placement::placement::SparkWorkingSet {
        rtx_layers: vec![], spark_layers: vec![4], spark_ranks: 4, prefill_lanes: 3,
    };
    for (rows, rings, exchange) in [(64, 134_217_728, 1_581_696), (2752, 363_823_104, 68_007_552)] {
        let io = working.rank_io(0, geometry, rows, true, cuteafd_loader_plan::plan::layout::spark_ring_geometry(1))?;
        assert_eq!(io.mapped_rings, rings);
        assert_eq!(io.intake + io.host_exchange + io.row_indices + io.endpoint_staging, exchange);
    }
    Ok(())
}
