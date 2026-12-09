//! Shared group-limited MoE router contract and exact FP32 CPU reference.
//!
//! Matches `native/shared/include/cuteafd_router.h` (`cuteafd_router_select_grouped`
//! and `cuteafd_router_select_grouped_live`):
//! - Activated score: sigmoid `1 / (1 + exp(-logit))` or DeepSeek `sqrtsoftplus`.
//! - Selection score: `choice[e] = score[e] + bias[e]` (bias is used only for
//!   group scoring and expert selection, never for output weights).
//! - Group-limited filtering (`n_group > 1`): partition `experts` into `n_group`
//!   contiguous groups of `group_size = experts / n_group` (`>= 2`). Each group's
//!   score is the sum of its top-2 `choice` values. Keep the `topk_group` groups
//!   with largest group score (lower group index wins exact ties).
//! - Global top-k selection: pick `top_k` experts from surviving groups in
//!   descending `choice` order (lower expert index wins exact ties).
//! - Weight normalization: gather unbiased activated scores for the selected
//!   experts, sum in rank order `0..top_k`, divide by `(total + 1e-20f)`, and
//!   multiply by `routed_scaling_factor`.

use thiserror::Error;

/// Maximum rows accepted by `cuteafd_router_select_grouped{,_live}`.
pub const ROUTER_MAX_ROWS: usize = 65_536;
/// Maximum routed experts accepted by `cuteafd_router_select{,_grouped}`.
pub const ROUTER_MAX_EXPERTS: usize = 1024;
/// Maximum active experts per token accepted by `cuteafd_router_select{,_grouped}`.
pub const ROUTER_MAX_TOPK: usize = 16;
/// Denominator epsilon added to the top-k unbiased score sum during normalization.
pub const ROUTER_NORM_EPS: f32 = 1e-20;

/// Activation applied to raw FP32 router logits before selection and normalization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RouterScoreKind {
    /// `1.0 / (1.0 + exp(-logit))` (DeepSeek-V3 / GLM / Kimi / Ling `noaux_tc`).
    Sigmoid,
    /// `sqrt(logit > 20 ? logit : ln(1 + exp(logit)))` (DeepSeek V4 / V4.1).
    SqrtSoftplus,
}

impl RouterScoreKind {
    #[inline]
    pub fn activate(self, logit: f32) -> f32 {
        match self {
            Self::Sigmoid => 1.0_f32 / (1.0_f32 + (-logit).exp()),
            Self::SqrtSoftplus => {
                let softplus = if logit > 20.0_f32 {
                    logit
                } else {
                    logit.exp().ln_1p()
                };
                softplus.sqrt()
            }
        }
    }

    #[inline]
    pub const fn is_sigmoid(self) -> bool {
        matches!(self, Self::Sigmoid)
    }
}

/// Typed validation and execution errors for shared router contracts.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum RouterError {
    #[error("invalid router experts {experts} (must be in 1..={max})")]
    InvalidExperts { experts: usize, max: usize },
    #[error("invalid router top_k {top_k} for {experts} experts (must be in 1..={max} and <= experts)")]
    InvalidTopK {
        top_k: usize,
        experts: usize,
        max: usize,
    },
    #[error(
        "invalid router groups (n_group={n_group}, topk_group={topk_group}) for experts={experts}, top_k={top_k}: {reason}"
    )]
    InvalidGroups {
        n_group: usize,
        topk_group: usize,
        experts: usize,
        top_k: usize,
        reason: &'static str,
    },
    #[error("invalid router routed_scaling_factor {scale} (must be finite)")]
    InvalidRouteScale { scale: f32 },
    #[error("invalid router rows {rows} (must be in 1..={max})")]
    InvalidRows { rows: usize, max: usize },
    #[error("invalid router live_rows {live_rows} (must be <= rows {rows})")]
    InvalidLiveRows { live_rows: usize, rows: usize },
    #[error("router {field} length mismatch: expected {expected}, got {actual}")]
    ShapeMismatch {
        field: &'static str,
        expected: usize,
        actual: usize,
    },
}

/// Validate `(experts, top_k, n_group, topk_group)` against the shared group-limited
/// router contract and return `group_size = experts / n_group`.
pub fn validate_router_groups(
    experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
) -> Result<usize, RouterError> {
    if experts == 0 || experts > ROUTER_MAX_EXPERTS {
        return Err(RouterError::InvalidExperts {
            experts,
            max: ROUTER_MAX_EXPERTS,
        });
    }
    if top_k == 0 || top_k > ROUTER_MAX_TOPK || top_k > experts {
        return Err(RouterError::InvalidTopK {
            top_k,
            experts,
            max: ROUTER_MAX_TOPK,
        });
    }
    if n_group == 0 || n_group > experts {
        return Err(RouterError::InvalidGroups {
            n_group,
            topk_group,
            experts,
            top_k,
            reason: "n_group must be in 1..=experts",
        });
    }
    if !experts.is_multiple_of(n_group) {
        return Err(RouterError::InvalidGroups {
            n_group,
            topk_group,
            experts,
            top_k,
            reason: "experts must be divisible by n_group",
        });
    }
    if topk_group == 0 || topk_group > n_group {
        return Err(RouterError::InvalidGroups {
            n_group,
            topk_group,
            experts,
            top_k,
            reason: "topk_group must be in 1..=n_group",
        });
    }
    let group_size = experts / n_group;
    if n_group > 1 && group_size < 2 {
        return Err(RouterError::InvalidGroups {
            n_group,
            topk_group,
            experts,
            top_k,
            reason: "group_size (experts / n_group) must be >= 2 for top-2 group scoring",
        });
    }
    if top_k > topk_group.saturating_mul(group_size) {
        return Err(RouterError::InvalidGroups {
            n_group,
            topk_group,
            experts,
            top_k,
            reason: "top_k exceeds surviving experts (topk_group * group_size)",
        });
    }
    Ok(group_size)
}

/// Validated geometry and scoring configuration for shared bias/group-limited routing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RouterGroupConfig {
    pub experts: usize,
    pub top_k: usize,
    pub n_group: usize,
    pub topk_group: usize,
    pub routed_scaling_factor: f32,
    pub scoring: RouterScoreKind,
}

impl RouterGroupConfig {
    pub fn new(
        experts: usize,
        top_k: usize,
        n_group: usize,
        topk_group: usize,
        routed_scaling_factor: f32,
        scoring: RouterScoreKind,
    ) -> Result<Self, RouterError> {
        let cfg = Self {
            experts,
            top_k,
            n_group,
            topk_group,
            routed_scaling_factor,
            scoring,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<usize, RouterError> {
        if !self.routed_scaling_factor.is_finite() {
            return Err(RouterError::InvalidRouteScale {
                scale: self.routed_scaling_factor,
            });
        }
        validate_router_groups(self.experts, self.top_k, self.n_group, self.topk_group)
    }

    #[inline]
    pub const fn group_size(&self) -> usize {
        self.experts / self.n_group
    }

    #[inline]
    pub const fn is_grouped(&self) -> bool {
        self.n_group > 1
    }
}

/// Output tensors produced by [`router_select_grouped_cpu`] and
/// [`router_select_grouped_live_cpu`].
#[derive(Debug, Clone, PartialEq)]
pub struct RouterSelection {
    /// Activated unbiased scores (`[rows * experts]`), matching the native in-place rewrite.
    /// For padded rows (`row >= live_rows`) in [`router_select_grouped_live_cpu`], the input
    /// logits are preserved untouched.
    pub scores: Vec<f32>,
    /// Selected expert IDs (`[rows * top_k]`), descending corrected score (lower ID on ties),
    /// or `u32::MAX` for padded rows in the live variant.
    pub ids: Vec<u32>,
    /// Normalized unbiased weights times `routed_scaling_factor` (`[rows * top_k]`),
    /// or `0.0` for padded rows in the live variant.
    pub weights: Vec<f32>,
}

/// Exact FP32 CPU reference for `cuteafd_router_select_grouped`.
pub fn router_select_grouped_cpu(
    logits: &[f32],
    bias: &[f32],
    rows: usize,
    cfg: &RouterGroupConfig,
) -> Result<RouterSelection, RouterError> {
    router_select_grouped_live_cpu(logits, bias, rows, rows, cfg)
}

/// Exact FP32 CPU reference for `cuteafd_router_select_grouped_live`.
///
/// Rows `0..live_rows` run the exact grouped router math; padded rows
/// `live_rows..rows` receive `ids = u32::MAX`, `weights = 0.0`, and keep their
/// `scores` slice untouched (copying input `logits` bits without reading them).
pub fn router_select_grouped_live_cpu(
    logits: &[f32],
    bias: &[f32],
    rows: usize,
    live_rows: usize,
    cfg: &RouterGroupConfig,
) -> Result<RouterSelection, RouterError> {
    let group_size = cfg.validate()?;
    if rows == 0 || rows > ROUTER_MAX_ROWS {
        return Err(RouterError::InvalidRows {
            rows,
            max: ROUTER_MAX_ROWS,
        });
    }
    if live_rows > rows {
        return Err(RouterError::InvalidLiveRows { live_rows, rows });
    }
    let expected_logits = rows.checked_mul(cfg.experts).ok_or(RouterError::InvalidRows {
        rows,
        max: ROUTER_MAX_ROWS,
    })?;
    if logits.len() != expected_logits {
        return Err(RouterError::ShapeMismatch {
            field: "logits",
            expected: expected_logits,
            actual: logits.len(),
        });
    }
    if bias.len() != cfg.experts {
        return Err(RouterError::ShapeMismatch {
            field: "bias",
            expected: cfg.experts,
            actual: bias.len(),
        });
    }

    let mut scores = logits.to_vec();
    let mut ids = vec![u32::MAX; rows * cfg.top_k];
    let mut weights = vec![0.0_f32; rows * cfg.top_k];

    let mut choice = vec![0.0_f32; cfg.experts];
    let mut group_scores = vec![0.0_f32; cfg.n_group];
    let mut group_active = vec![false; cfg.n_group];
    let mut expert_used = vec![false; cfg.experts];
    let mut selected = vec![0.0_f32; cfg.top_k];

    for row in 0..live_rows {
        let row_off = row * cfg.experts;
        for e in 0..cfg.experts {
            let score = cfg.scoring.activate(logits[row_off + e]);
            scores[row_off + e] = score;
            choice[e] = score + bias[e];
        }

        if cfg.n_group > 1 && cfg.topk_group < cfg.n_group {
            for g in 0..cfg.n_group {
                let base = g * group_size;
                let mut first = f32::NEG_INFINITY;
                let mut second = f32::NEG_INFINITY;
                for j in 0..group_size {
                    let v = choice[base + j];
                    if v > first {
                        second = first;
                        first = v;
                    } else if v > second {
                        second = v;
                    }
                }
                group_scores[g] = first + second;
            }
            group_active.fill(false);
            for _ in 0..cfg.topk_group {
                let mut best_v = f32::NEG_INFINITY;
                let mut best_g: Option<usize> = None;
                for (g, &v) in group_scores.iter().enumerate() {
                    if group_active[g] {
                        continue;
                    }
                    let better = match best_g {
                        None => true,
                        Some(bg) => v > best_v || (v == best_v && g < bg),
                    };
                    if better {
                        best_v = v;
                        best_g = Some(g);
                    }
                }
                if let Some(bg) = best_g {
                    group_active[bg] = true;
                }
            }
        } else {
            group_active.fill(true);
        }

        expert_used.fill(false);
        let out_off = row * cfg.top_k;
        for rank in 0..cfg.top_k {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_e: Option<usize> = None;
            for (e, &v) in choice.iter().enumerate() {
                if expert_used[e] || !group_active[e / group_size] {
                    continue;
                }
                let better = match best_e {
                    None => true,
                    Some(be) => v > best_v || (v == best_v && e < be),
                };
                if better {
                    best_v = v;
                    best_e = Some(e);
                }
            }
            let winner = best_e.expect("validated group geometry guarantees at least top_k surviving experts");
            expert_used[winner] = true;
            ids[out_off + rank] = winner as u32;
            selected[rank] = scores[row_off + winner];
        }

        let mut total = 0.0_f32;
        for &s in &selected {
            total += s;
        }
        let denom = total + ROUTER_NORM_EPS;
        for rank in 0..cfg.top_k {
            weights[out_off + rank] = (selected[rank] / denom) * cfg.routed_scaling_factor;
        }
    }

    Ok(RouterSelection {
        scores,
        ids,
        weights,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv1a_update(mut h: u64, word: u32) -> u64 {
        for b in 0..4 {
            h ^= ((word >> (b * 8)) & 0xff) as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    fn fixture_digest(sel: &RouterSelection) -> u64 {
        let mut h = 0xcbf29ce484222325_u64;
        for &s in &sel.scores {
            h = fnv1a_update(h, s.to_bits());
        }
        for &id in &sel.ids {
            h = fnv1a_update(h, id);
        }
        for &w in &sel.weights {
            h = fnv1a_update(h, w.to_bits());
        }
        h
    }

    /// Exact mirror of `make_golden_fixture()` in `native/tests/expert_router_grouped_selftest.cu`.
    fn ling_golden_fixture() -> (RouterGroupConfig, usize, Vec<f32>, Vec<f32>) {
        let rows = 4;
        let experts = 512;
        let cfg = RouterGroupConfig::new(experts, 8, 8, 4, 2.5, RouterScoreKind::Sigmoid).unwrap();
        let mut logits = vec![0.0_f32; rows * experts];
        let mut bias = vec![0.0_f32; experts];
        for (e, slot) in bias.iter_mut().enumerate() {
            let g = (e / 64) as i32;
            let j = (e % 64) as i32;
            *slot = ((g * 3 + (j % 7)) - 12) as f32 * 0.0625;
        }
        for e in 0..experts {
            logits[experts + e] = -1000.0;
        }
        logits[experts] = 1000.0;
        for g in [2usize, 3, 5, 7] {
            logits[experts + g * 64 + 5] = 1000.0;
            logits[experts + g * 64 + 37] = 1000.0;
        }
        for e in 0..experts {
            logits[2 * experts + e] = -1000.0;
        }
        for e in 0..experts {
            logits[3 * experts + e] = if e % 16 == 0 { 1000.0 } else { 0.0 };
        }
        (cfg, rows, logits, bias)
    }

    #[test]
    fn ling_production_golden_fixture_matches_cross_language_contract() {
        let (cfg, rows, logits, bias) = ling_golden_fixture();
        let sel = router_select_grouped_cpu(&logits, &bias, rows, &cfg).unwrap();
        assert_eq!(sel.ids.len(), rows * 8);
        assert_eq!(sel.weights.len(), rows * 8);
        // Row 1: group 0's single hot expert must lose to groups {2, 3, 5, 7} (top-2 sum).
        for k in 0..8 {
            let grp = sel.ids[8 + k] / 64;
            assert!(matches!(grp, 2 | 3 | 5 | 7), "row 1 unexpected group {grp}");
        }
        // Row 2: all logits -1000 -> underflowed scores 0.0 -> weights 0.0 without NaN.
        for k in 0..8 {
            assert_eq!(sel.weights[2 * 8 + k].to_bits(), 0.0_f32.to_bits());
        }
        // Digest is deterministic and bit-exact with C++ CPU, Python CPU, and CUDA GPU selftest.
        const EXPECTED_GOLDEN_DIGEST: u64 = 0x07c9_a224_0406_82e3;
        let digest = fixture_digest(&sel);
        assert_eq!(digest, EXPECTED_GOLDEN_DIGEST, "cross-language golden digest drift: 0x{digest:016x}");
        // Re-running must produce identical bits.
        let again = router_select_grouped_cpu(&logits, &bias, rows, &cfg).unwrap();
        assert_eq!(fixture_digest(&again), EXPECTED_GOLDEN_DIGEST);
    }

    #[test]
    fn batch_size_bitwise_invariance_m1_through_1024() {
        let cfg = RouterGroupConfig::new(512, 8, 8, 4, 2.5, RouterScoreKind::Sigmoid).unwrap();
        let max_m = 1024usize;
        let mut state = 0x5040_1234_9999_u64;
        let mut next_sym = |scale: f32| -> f32 {
            state = state.wrapping_add(0x9e3779b97f4a7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
            z ^= z >> 31;
            let f = ((z >> 40) as u32) as f32 * (1.0 / 16777216.0);
            (f * 2.0 - 1.0) * scale
        };
        let logits: Vec<f32> = (0..max_m * 512).map(|_| next_sym(4.0)).collect();
        let bias: Vec<f32> = (0..512).map(|_| next_sym(0.25)).collect();

        let full = router_select_grouped_cpu(&logits, &bias, max_m, &cfg).unwrap();
        for batch_m in [1usize, 2, 7, 64, 128, 1024] {
            let sub = router_select_grouped_cpu(&logits[..batch_m * 512], &bias, batch_m, &cfg).unwrap();
            for row in [0usize, batch_m / 2, batch_m - 1] {
                let single =
                    router_select_grouped_cpu(&logits[row * 512..(row + 1) * 512], &bias, 1, &cfg).unwrap();
                for e in 0..512 {
                    assert_eq!(sub.scores[row * 512 + e].to_bits(), single.scores[e].to_bits());
                    assert_eq!(full.scores[row * 512 + e].to_bits(), single.scores[e].to_bits());
                }
                for k in 0..8 {
                    assert_eq!(sub.ids[row * 8 + k], single.ids[k]);
                    assert_eq!(full.ids[row * 8 + k], single.ids[k]);
                    assert_eq!(sub.weights[row * 8 + k].to_bits(), single.weights[k].to_bits());
                    assert_eq!(full.weights[row * 8 + k].to_bits(), single.weights[k].to_bits());
                }
            }
        }
    }

    #[test]
    fn group_tie_negative_bias_and_top2_vs_top1_discriminator() {
        let cfg = RouterGroupConfig::new(16, 4, 4, 1, 2.5, RouterScoreKind::Sigmoid).unwrap();
        let logits = vec![0.0_f32; 16]; // exact score 0.5
        // Group 0: top2 = -9.0
        // Group 1: top2 = -1.5 + -1.5 = -3.0
        // Group 2: top2 = -1.5 + -1.5 = -3.0 (ties group 1 -> group 1 wins!)
        // Group 3: top2 = +0.25 + -9.5 = -9.25 (single global max +0.25, must lose!)
        let bias = vec![
            -5.0, -5.0, -5.0, -5.0,
            -2.0, -2.0, -10.0, -10.0,
            -2.0, -2.0, -3.0, -3.0,
            -0.25, -10.0, -10.0, -10.0,
        ];
        let sel = router_select_grouped_cpu(&logits, &bias, 1, &cfg).unwrap();
        assert_eq!(sel.ids, vec![4, 5, 6, 7]);
        for w in &sel.weights {
            assert!((w - 2.5 / 4.0).abs() < 1e-6);
        }
    }

    #[test]
    fn exact_ties_pick_lowest_groups_and_lowest_experts() {
        for (experts, n_group, topk_group, top_k) in [
            (512, 8, 4, 8),
            (256, 8, 4, 8),
            (128, 4, 2, 4),
            (64, 4, 2, 2),
        ] {
            let cfg = RouterGroupConfig::new(experts, top_k, n_group, topk_group, 2.5, RouterScoreKind::Sigmoid)
                .unwrap();
            let sel = router_select_grouped_cpu(&vec![0.0; experts], &vec![0.0; experts], 1, &cfg).unwrap();
            let expected_ids: Vec<u32> = (0..top_k as u32).collect();
            assert_eq!(sel.ids, expected_ids);
            for w in sel.weights {
                assert!((w - 2.5 / top_k as f32).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn zero_sum_underflow_produces_zero_weights_not_nan() {
        let cfg = RouterGroupConfig::new(512, 8, 8, 4, 2.5, RouterScoreKind::Sigmoid).unwrap();
        let logits = vec![-1000.0_f32; 512];
        let mut bias = vec![0.0_f32; 512];
        bias[5 * 64 + 1] = 2.0;
        bias[5 * 64 + 9] = 2.0;
        let sel = router_select_grouped_cpu(&logits, &bias, 1, &cfg).unwrap();
        assert_eq!(sel.ids[0], 5 * 64 + 1);
        assert_eq!(sel.ids[1], 5 * 64 + 9);
        assert!(sel.weights.iter().all(|w| w.to_bits() == 0.0_f32.to_bits()));
    }

    #[test]
    fn n_group_1_matches_all_groups_surviving_bitwise() {
        let ungrouped = RouterGroupConfig::new(512, 8, 1, 1, 2.5, RouterScoreKind::Sigmoid).unwrap();
        let all_groups = RouterGroupConfig::new(512, 8, 8, 8, 2.5, RouterScoreKind::Sigmoid).unwrap();
        let logits: Vec<f32> = (0..4 * 512).map(|i| ((i * 37) % 101) as f32 * 0.07 - 3.5).collect();
        let bias: Vec<f32> = (0..512).map(|i| ((i * 19) % 53) as f32 * 0.02 - 0.5).collect();
        let a = router_select_grouped_cpu(&logits, &bias, 4, &ungrouped).unwrap();
        let b = router_select_grouped_cpu(&logits, &bias, 4, &all_groups).unwrap();
        assert_eq!(a.ids, b.ids);
        assert_eq!(
            a.weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
            b.weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>()
        );
        assert_eq!(
            a.scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            b.scores.iter().map(|s| s.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn live_rows_masks_padded_rows_without_touching_padded_logits() {
        let cfg = RouterGroupConfig::new(64, 2, 4, 2, 2.0, RouterScoreKind::Sigmoid).unwrap();
        let mut logits = vec![0.0_f32; 8 * 64];
        for (i, v) in logits.iter_mut().enumerate().take(3 * 64) {
            *v = ((i * 13) % 29) as f32 * 0.1 - 1.4;
        }
        let poison = f32::from_bits(0x7fc0_1234);
        for v in &mut logits[3 * 64..] {
            *v = poison;
        }
        let bias: Vec<f32> = (0..64).map(|i| (i as f32) * 0.005 - 0.15).collect();
        let exact = router_select_grouped_cpu(&logits[..3 * 64], &bias, 3, &cfg).unwrap();
        let live = router_select_grouped_live_cpu(&logits, &bias, 8, 3, &cfg).unwrap();
        assert_eq!(&live.ids[..6], &exact.ids[..]);
        assert_eq!(
            live.weights[..6].iter().map(|w| w.to_bits()).collect::<Vec<_>>(),
            exact.weights.iter().map(|w| w.to_bits()).collect::<Vec<_>>()
        );
        assert!(live.ids[6..].iter().all(|&id| id == u32::MAX));
        assert!(live.weights[6..].iter().all(|w| w.to_bits() == 0));
        assert!(live.scores[3 * 64..].iter().all(|s| s.to_bits() == poison.to_bits()));
    }

    #[test]
    fn invalid_parameters_are_rejected() {
        assert!(RouterGroupConfig::new(0, 1, 1, 1, 1.0, RouterScoreKind::Sigmoid).is_err());
        assert!(RouterGroupConfig::new(1025, 8, 1, 1, 1.0, RouterScoreKind::Sigmoid).is_err());
        assert!(RouterGroupConfig::new(512, 0, 8, 4, 2.5, RouterScoreKind::Sigmoid).is_err());
        assert!(RouterGroupConfig::new(512, 17, 8, 4, 2.5, RouterScoreKind::Sigmoid).is_err());
        assert!(RouterGroupConfig::new(4, 5, 1, 1, 1.0, RouterScoreKind::Sigmoid).is_err());
        assert!(RouterGroupConfig::new(512, 8, 0, 1, 2.5, RouterScoreKind::Sigmoid).is_err());
        assert!(RouterGroupConfig::new(512, 8, 6, 4, 2.5, RouterScoreKind::Sigmoid).is_err());
        assert!(RouterGroupConfig::new(512, 8, 8, 0, 2.5, RouterScoreKind::Sigmoid).is_err());
        assert!(RouterGroupConfig::new(512, 8, 8, 9, 2.5, RouterScoreKind::Sigmoid).is_err());
        assert!(RouterGroupConfig::new(8, 2, 8, 4, 1.0, RouterScoreKind::Sigmoid).is_err());
        assert!(RouterGroupConfig::new(16, 5, 8, 2, 1.0, RouterScoreKind::Sigmoid).is_err());
        assert!(RouterGroupConfig::new(512, 8, 8, 4, f32::NAN, RouterScoreKind::Sigmoid).is_err());
        assert!(RouterGroupConfig::new(512, 8, 8, 4, f32::INFINITY, RouterScoreKind::Sigmoid).is_err());

        let valid = RouterGroupConfig::new(16, 2, 4, 2, 1.0, RouterScoreKind::Sigmoid).unwrap();
        assert!(router_select_grouped_cpu(&[], &[0.0; 16], 0, &valid).is_err());
        assert!(router_select_grouped_cpu(&[0.0; 15], &[0.0; 16], 1, &valid).is_err());
        assert!(router_select_grouped_cpu(&[0.0; 16], &[0.0; 15], 1, &valid).is_err());
        assert!(router_select_grouped_live_cpu(&[0.0; 16], &[0.0; 16], 1, 2, &valid).is_err());
    }
}
