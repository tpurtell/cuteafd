//! Provisional Ling-3.2-flash step workspaces until the ling3 programs publish
//! their `scratch_bytes_at_capacity` (#503 attention, #505 experts, #506 engine).
//!
//! Each owner is a closed formula over the step rows and the rank's geometry,
//! so it scales correctly with `DECODE_ROWS` (64/128), prefill units and the
//! TP2 head split; L8 replaces each with the measured program inventory and the
//! planner keeps the owner names. The KDA term is the sparkinfer
//! `kda_scratch_bytes` decode form (exact for the Prong A pack, see
//! [`super::cache::KdaLayout::decode_scratch_bytes`]); the rest are BF16
//! activation rows of each stage, 256-aligned.
use anyhow::{Context, Result};

use super::cache::{align, KdaLayout};
use super::config::Ling3Config;

/// Rows of one KDA prefill chunk (the chunked kernel's state window).
pub const KDA_CHUNK_ROWS: u64 = 64;

/// One coordinator rank's step geometry.
#[derive(Debug, Clone, Copy)]
pub struct RankStep<'a> {
    pub cfg: &'a Ling3Config,
    pub kda: KdaLayout,
    /// Coordinator ranks (1 or 2): the dense/shared FFN width divides by it.
    pub ranks: u64,
    /// Whether this rank owns at least one MLA layer (whole heads).
    pub mla: bool,
}

impl RankStep<'_> {
    /// The widest dense-or-shared FFN this rank runs: the shared expert of every
    /// MoE layer (and the NextN layer), and the dense FFN only when dense layers exist.
    fn ffn_width(&self) -> u64 {
        let dense = if self.cfg.first_dense > 0 { self.cfg.dense_intermediate } else { 0 };
        (self.cfg.shared_intermediate.max(dense) as u64) / self.ranks
    }

    /// MLA stage rows: q_a, q (nope + rope), absorbed latent queries, the
    /// attended latent, the per-head value up-projection and the gate (BF16).
    fn mla_row_bytes(&self) -> u64 {
        if !self.mla { return 0; }
        let c = self.cfg;
        let heads = c.heads as u64;
        2 * (c.q_lora_rank as u64 + heads * c.q_head_dim() as u64 + heads * (c.kv_lora_rank + c.qk_rope_dim) as u64
            + heads * c.kv_lora_rank as u64 + heads * c.v_head_dim as u64 + heads)
    }

    /// Dense/shared FFN rows: gate|up then the SwiGLU product (BF16) and the F32 residual.
    fn ffn_row_bytes(&self) -> u64 { 2 * 3 * self.ffn_width() + 4 * self.cfg.hidden as u64 }

    /// The rank's decode/verify workspace at `rows`.
    pub fn decode_bytes(&self, rows: u64) -> Result<u64> {
        let kda = self.kda.decode_scratch_bytes(rows)?;
        [kda, align(rows * self.mla_row_bytes()), align(rows * self.ffn_row_bytes())]
            .into_iter().try_fold(0u64, |sum, n| sum.checked_add(n)).context("Ling decode workspace overflows")
    }

    /// One prefill unit's workspace at `rows`: the decode terms at `rows` plus the
    /// chunked KDA state windows (one 128 x 128 F32 state per head per chunk).
    pub fn unit_bytes(&self, rows: u64) -> Result<u64> {
        let chunks = rows.div_ceil(KDA_CHUNK_ROWS);
        let windows = self.kda.heads.checked_mul(chunks)
            .and_then(|n| n.checked_mul(self.kda.head_dim * self.kda.head_dim * 4)).context("Ling KDA chunk windows")?;
        self.decode_bytes(rows)?.checked_add(align(windows)).context("Ling prefill workspace overflows")
    }
}

/// RTX expert workspace for onboarded layers at `rows`: top-k routed rows of
/// gate|up (BF16) and the F32 partial combine.
pub fn rtx_expert_bytes(cfg: &Ling3Config, rows: u64, width: u64) -> u64 {
    align(rows * cfg.topk as u64 * (2 * 2 * width + 4 * cfg.hidden as u64))
}

/// Spark execution owners for one rank (provisional until the L7c census):
/// every admitted prefill wave plus one decode lane of routed rows, each with
/// the rank's widest slice of gate|up (BF16) and an F32 partial reply.
pub fn spark_execution_bytes(cfg: &Ling3Config, unit_rows: u64, waves: u64, decode_rows: u64, width: u64) -> u64 {
    let rows = unit_rows * waves + decode_rows;
    align(rows * cfg.topk as u64 * (2 * 2 * width + 4 * cfg.hidden as u64))
}

/// The MTP NextN step workspace (one MLA layer with whole heads, the shared
/// expert, `eh_proj`) at `rows`.
pub fn mtp_bytes(cfg: &Ling3Config, rows: u64) -> u64 {
    let heads = cfg.heads as u64;
    let mla = 2 * (cfg.q_lora_rank as u64 + heads * cfg.q_head_dim() as u64
        + heads * (cfg.kv_lora_rank + cfg.qk_rope_dim) as u64 + heads * cfg.kv_lora_rank as u64
        + heads * cfg.v_head_dim as u64 + heads);
    let glue = 2 * 2 * cfg.hidden as u64 + 2 * 3 * cfg.shared_intermediate as u64 + 4 * cfg.hidden as u64;
    align(rows * (mla + glue))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::ling3::cache::KdaState;

    #[test]
    fn workspaces_scale_with_rows_and_split_with_heads() {
        let cfg = Ling3Config::from_hf(&serde_json::from_str(include_str!("fixtures/config.json")).unwrap()).unwrap();
        let one = RankStep { cfg: &cfg, kda: KdaLayout::new(&cfg, 1, KdaState::F32).unwrap(), ranks: 1, mla: true };
        let half = RankStep { cfg: &cfg, kda: KdaLayout::new(&cfg, 2, KdaState::F32).unwrap(), ranks: 2, mla: true };
        assert!(one.decode_bytes(128).unwrap() > one.decode_bytes(64).unwrap());
        assert!(half.decode_bytes(64).unwrap() < one.decode_bytes(64).unwrap());
        // KDA windows: 64 heads x 64 chunks x 64 KiB at 4096 rows.
        assert_eq!(one.unit_bytes(4096).unwrap() - one.decode_bytes(4096).unwrap(), 64 * 64 * 128 * 128 * 4);
        assert!(spark_execution_bytes(&cfg, 4096, 3, 64, 384) > spark_execution_bytes(&cfg, 4096, 1, 64, 384));
    }
}
