//! The per-lane verify-row budget contract every family shares (#2184, #2135).
//!
//! `DECODE_ROWS` (`--decode-rows`) bounds the total target rows (anchors plus
//! drafts) verified by one decode lane in a single step. `auto` resolves to
//! [`DEFAULT_DECODE_ROWS`] (64), except one-lane V4.1 on 1 RTX. Plan, serve and golden all
//! resolve it once at boot beside `CONCURRENCY` and `DECODE_LANES`.
use super::PlanError;

/// Default per-lane verify-row budget when `DECODE_ROWS=auto` (or unset).
pub const DEFAULT_DECODE_ROWS: u32 = 64;

/// Compiled verify-row support declared by a [`super::Family`] descriptor.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeRowSupport {
    /// Largest per-lane verify-row count compiled programs support on one coordinator GPU.
    pub single_gpu_max: u32,
    /// Largest per-lane verify-row count compiled programs support on two coordinator GPUs.
    pub multi_gpu_max: u32,
    /// Native drafter block width (draft tokens per step, excluding the anchor)
    /// used to bound `CONCURRENCY * (max_draft + 1)` when `DRAFT_LENGTH` is unset.
    pub native_draft_block: u32,
    /// Missing-program explanation when a request exceeds `single_gpu_max`.
    pub missing_single_gpu: &'static str,
    /// Missing-program explanation when a request exceeds `multi_gpu_max`.
    pub missing_multi_gpu: &'static str,
}

impl DecodeRowSupport {
    /// Same compiled capacity on one and two coordinator GPUs.
    pub const fn fixed(max: u32, native_draft_block: u32, missing: &'static str) -> Self {
        Self {
            single_gpu_max: max,
            multi_gpu_max: max,
            native_draft_block,
            missing_single_gpu: missing,
            missing_multi_gpu: missing,
        }
    }

    /// Compiled capacity ceiling for `rtx_gpus` coordinator GPUs.
    pub const fn max_for_gpus(self, rtx_gpus: usize) -> u32 {
        if rtx_gpus > 1 { self.multi_gpu_max } else { self.single_gpu_max }
    }

    /// Missing-program explanation for `rtx_gpus` coordinator GPUs.
    pub const fn missing_for_gpus(self, rtx_gpus: usize) -> &'static str {
        if rtx_gpus > 1 { self.missing_multi_gpu } else { self.missing_single_gpu }
    }
}

/// Default descriptor support for drafter-only checkpoints (no target verify loop).
pub const DRAFTER_SUPPORT: DecodeRowSupport = DecodeRowSupport::fixed(
    DEFAULT_DECODE_ROWS,
    0,
    "a drafter checkpoint has no target verify loop of its own",
);

/// Boot inputs for [`resolve`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeRowsRequest {
    /// Explicit `--decode-rows` / `DECODE_ROWS` value; `None` means `auto`.
    pub requested: Option<u32>,
    /// Resolved boot concurrency (`CONCURRENCY`).
    pub concurrency: u64,
    /// Resolved decode lanes (`DECODE_LANES`).
    pub decode_lanes: u8,
    /// Coordinator GPU count (1 or 2).
    pub rtx_gpus: usize,
    /// Explicit `DRAFT_LENGTH` override, if set.
    pub draft_length: Option<u32>,
}

/// CLI/config setting for `DECODE_ROWS` / `--decode-rows`: `auto` or an explicit positive count.
///
/// Wrapped as a newtype rather than `Option<u32>` so clap's derive macro parses
/// `"auto"` and integers directly through `FromStr` without treating `Option`
/// as an absent flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DecodeRowsSetting(pub Option<u32>);

impl DecodeRowsSetting {
    pub const AUTO: Self = Self(None);

    pub const fn explicit(rows: u32) -> Self {
        Self(Some(rows))
    }

    pub const fn as_option(self) -> Option<u32> {
        self.0
    }
}

impl std::str::FromStr for DecodeRowsSetting {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        parse_setting(value).map(Self)
    }
}

impl std::fmt::Display for DecodeRowsSetting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            Some(rows) => write!(f, "{rows}"),
            None => f.write_str("auto"),
        }
    }
}

/// Parse a `DECODE_ROWS` / `--decode-rows` spelling: `"auto"` or a positive integer.
pub fn parse_setting(value: &str) -> Result<Option<u32>, String> {
    let trimmed = value.trim();
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    match trimmed.parse::<u32>() {
        Ok(rows) if rows > 0 => Ok(Some(rows)),
        _ => Err("must be 'auto' or a positive integer".into()),
    }
}

/// Automatic target before bounding by boot demand.
pub fn auto_target(family: &str, lanes: u8, rtx_gpus: usize) -> u32 {
    if family == "deepseek_v41" && lanes == 1 && rtx_gpus == 1 { 128 } else { DEFAULT_DECODE_ROWS }
}

/// Resolve the per-lane verify-row budget once before layout or CUDA allocation.
pub fn resolve(family: &dyn super::Family, request: DecodeRowsRequest) -> Result<u32, PlanError> {
    let auto = auto_target(family.id(), request.decode_lanes, request.rtx_gpus);
    if request.requested.is_none() && auto == DEFAULT_DECODE_ROWS { return Ok(DEFAULT_DECODE_ROWS); }
    let support = family.decode_rows();
    let effective_draft = request.draft_length.unwrap_or(support.native_draft_block).min(support.native_draft_block);
    let demand = request.concurrency.max(1).saturating_mul(u64::from(effective_draft) + 1);
    let ceiling = u64::from(DEFAULT_DECODE_ROWS).max(demand);
    let rows = request.requested.unwrap_or_else(||
        u64::from(auto).min(ceiling) as u32);
    if rows == 0 {
        return Err(PlanError::InvalidOption {
            option: "--decode-rows",
            reason: "must be positive".into(),
        });
    }
    let capacity = support.max_for_gpus(request.rtx_gpus);
    if rows > capacity {
        return Err(PlanError::UnsupportedDecodeRows {
            value: rows,
            capacity,
            family: family.id().into(),
            reason: support.missing_for_gpus(request.rtx_gpus),
        });
    }
    let min_rows = cuteafd_core::concurrency::members_per_lane(
        request.concurrency.max(1),
        u64::from(request.decode_lanes.max(1)),
    );
    if u64::from(rows) < min_rows {
        return Err(PlanError::InvalidOption {
            option: "--decode-rows",
            reason: format!(
                "{rows} is smaller than lane member count {min_rows} (concurrency {}, {} lane(s))",
                request.concurrency, request.decode_lanes
            ),
        });
    }
    if u64::from(rows) > ceiling {
        return Err(PlanError::InvalidOption {
            option: "--decode-rows",
            reason: format!(
                "{rows} exceeds boot verify demand {ceiling} (concurrency {} x (max draft {effective_draft} + 1)); raise CONCURRENCY or lower DECODE_ROWS",
                request.concurrency
            ),
        });
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plan::Family;

    fn req(requested: Option<u32>, concurrency: u64, decode_lanes: u8, rtx_gpus: usize, draft_length: Option<u32>) -> DecodeRowsRequest {
        DecodeRowsRequest { requested, concurrency, decode_lanes, rtx_gpus, draft_length }
    }

    #[test]
    fn parse_setting_accepts_auto_and_positive_integers() {
        assert_eq!(parse_setting("auto").unwrap(), None);
        assert_eq!(parse_setting("AUTO").unwrap(), None);
        assert_eq!(parse_setting("64").unwrap(), Some(64));
        assert_eq!(parse_setting("128").unwrap(), Some(128));
        assert_eq!(parse_setting("256").unwrap(), Some(256));
        assert!(parse_setting("0").is_err());
        assert!(parse_setting("-1").is_err());
        assert!(parse_setting("wide").is_err());
    }

    #[test]
    fn every_family_resolves_auto_and_refuses_above_program_capacity() {
        for family in super::super::family::registry() {
            assert_eq!(resolve(*family, req(None, 16, 1, 1, None)).unwrap(), auto_target(family.id(), 1, 1), "{}", family.id());
            assert_eq!(resolve(*family, req(Some(64), 1, 1, 1, None)).unwrap(), 64, "{}", family.id());
            for gpus in [1, 2] {
                let cap = family.decode_rows().max_for_gpus(gpus);
                let over = cap + 1;
                let err = resolve(*family, req(Some(over), 64, 1, gpus, None)).unwrap_err();
                assert!(matches!(err, PlanError::UnsupportedDecodeRows { value, capacity, .. }
                    if value == over && capacity == cap), "{} gpus={gpus}: {err}", family.id());
            }
        }
    }

    #[test]
    fn v41_one_rtx_resolves_one_lane_and_wide_rows_at_concurrency_16_through_64() {
        let family = &crate::plan::families::deepseek::DEEPSEEK_V41;
        for c in 16..=64 {
            let lanes = crate::plan::decode_lanes::resolve(family, None, c, 1).unwrap();
            assert_eq!(lanes, 1);
            assert_eq!(resolve(family, req(None, c, lanes, 1, None)).unwrap(), 128);
            assert_eq!(resolve(family, req(Some(64), c, lanes, 1, None)).unwrap(), 64);
        }
        assert_eq!(resolve(family, req(None, 1, 1, 1, None)).unwrap(), 64);
        assert_eq!(resolve(family, req(None, 16, 1, 1, Some(3))).unwrap(), 64);
        assert_eq!(resolve(family, req(None, 16, 1, 1, Some(5))).unwrap(), 96);
        assert_eq!(resolve(family, req(None, 64, 2, 1, None)).unwrap(), 64);
    }

    #[test]
    fn v41_supports_up_to_256_bounded_by_concurrency_and_draft_length() {
        let v41 = &crate::plan::families::deepseek::DEEPSEEK_V41;
        assert_eq!(resolve(v41, req(None, 16, 2, 2, None)).unwrap(), 64);
        assert_eq!(resolve(v41, req(Some(128), 16, 1, 2, None)).unwrap(), 128);
        assert_eq!(resolve(v41, req(Some(128), 16, 2, 2, None)).unwrap(), 128);
        assert_eq!(resolve(v41, req(Some(256), 32, 1, 2, None)).unwrap(), 256);
        assert_eq!(resolve(v41, req(Some(96), 16, 1, 1, Some(5))).unwrap(), 96);
        // Exceeds concurrency * (draft + 1) = 16 * 8 = 128.
        assert!(matches!(resolve(v41, req(Some(129), 16, 1, 2, None)), Err(PlanError::InvalidOption { .. })));
        // DRAFT_LENGTH=3 caps demand at 16 * 4 = 64.
        assert!(matches!(resolve(v41, req(Some(128), 16, 1, 2, Some(3))), Err(PlanError::InvalidOption { .. })));
        // Below lane member floor: 16 requests on 1 lane need >= 16 rows.
        assert!(matches!(resolve(v41, req(Some(15), 16, 1, 2, None)), Err(PlanError::InvalidOption { .. })));
        assert_eq!(resolve(v41, req(Some(16), 16, 1, 2, None)).unwrap(), 16);
        // Above compiled 256-row program capacity.
        let err = resolve(v41, req(Some(512), 64, 1, 2, None)).unwrap_err();
        assert!(matches!(err, PlanError::UnsupportedDecodeRows { value: 512, capacity: 256, .. }), "{err}");
    }

    #[test]
    fn static_wide_family_width_boundaries_are_total_lane_rows() {
        for (family, cap) in [
            ("deepseek_v4", 128), ("deepseek_v41", 256),
            ("ernie55_flash", 128), ("muse_spark", 128),
            ("ergo", 128), ("hy4", 128), ("hy4_flash", 128),
        ] {
            let widths: &[u32] = if cap == 256 { &[64, 65, 96, 128, 256] } else { &[64, 65, 96, 128] };
            for gpus in [1, 2] {
                assert_eq!(crate::plan::resolve_decode_rows(family, req(Some(32), 16, 1, gpus, Some(0))).unwrap(),
                    32, "{family} gpus={gpus}: explicit narrow budget");
                for &width in widths {
                    // 32 members, at most 8 rows/member: 256 offered target rows.
                    // The budget is a limit on the batch, not a per-member block
                    // or a rounding request for the compiled program.
                    assert_eq!(crate::plan::resolve_decode_rows(family, req(Some(width), 32, 1, gpus, Some(7))).unwrap(),
                        width, "{family} gpus={gpus}");
                    // The same wide request cannot be admitted from C1 with one draft row.
                    if width > 64 {
                        assert!(matches!(
                            crate::plan::resolve_decode_rows(family, req(Some(width), 1, 1, gpus, Some(1))),
                            Err(PlanError::InvalidOption { .. })
                        ), "{family} gpus={gpus} rows={width}");
                    }
                }
                assert!(matches!(crate::plan::resolve_decode_rows(family, req(Some(cap + 1), 64, 1, gpus, None)),
                    Err(PlanError::UnsupportedDecodeRows { value, capacity, .. }) if value == cap + 1 && capacity == cap));
                assert!(matches!(crate::plan::resolve_decode_rows(family, req(Some(31), 32, 1, gpus, None)),
                    Err(PlanError::InvalidOption { .. })));
            }
        }
    }

    #[test]
    fn track_b_split_k_mla_families_support_128_and_refuse_above_128() {
        let cases: [(&dyn super::super::Family, &str); 3] = [
            (&crate::plan::families::hy4_flash::HY4_FLASH, "Hy4-flash split-K decode exports"),
            (&crate::plan::families::hy4::HY4, "Hy4 split-K decode exports"),
            (&crate::plan::families::ernie55_flash::ERNIE55_FLASH, "ERNIE 5.5 Flash decode programs"),
        ];
        for (family, reason) in cases {
            for gpus in [1, 2] {
                assert_eq!(resolve(family, req(None, 16, 1, gpus, None)).unwrap(), 64);
                assert_eq!(resolve(family, req(Some(32), 16, 1, gpus, None)).unwrap(), 32);
                assert_eq!(resolve(family, req(Some(64), 16, 1, gpus, None)).unwrap(), 64);
                assert_eq!(resolve(family, req(Some(128), 32, 1, gpus, None)).unwrap(), 128);
                let err = resolve(family, req(Some(256), 64, 1, gpus, None)).unwrap_err();
                assert!(matches!(err, PlanError::UnsupportedDecodeRows { value: 256, capacity: 128, .. }), "{err}");
                assert!(err.to_string().contains(reason), "{err}");
            }
        }
    }

    #[test]
    fn track_a_mla_families_support_128_on_one_or_two_gpus_and_refuse_above_128() {
        let glmf = &crate::plan::families::glm::GLM5_FLASH;
        let glm5 = &crate::plan::families::glm::GLM5;
        let ml4 = &crate::plan::families::mistral_large4::MISTRAL_LARGE4;
        let dsv4 = &crate::plan::families::deepseek::DEEPSEEK_V4;
        for (family, needle) in [
            (glmf as &dyn Family, "glmf"),
            (glm5 as &dyn Family, "glm"),
            (ml4 as &dyn Family, "ml4"),
            (dsv4 as &dyn Family, "dsv4"),
        ] {
            for gpus in [1, 2] {
                assert_eq!(resolve(family, req(None, 16, 1, gpus, None)).unwrap(), 64);
                assert_eq!(resolve(family, req(Some(128), 16, 1, gpus, None)).unwrap(), 128);
                let err = resolve(family, req(Some(256), 32, 1, gpus, None)).unwrap_err();
                assert!(matches!(err, PlanError::UnsupportedDecodeRows { value: 256, capacity: 128, .. }), "{err}");
                assert!(err.to_string().contains(needle), "{err}");
            }
        }
    }

    #[test]
    fn inkling2_supports_128_on_one_or_two_gpus_and_refuses_above_128() {
        let inkling = &crate::plan::families::inkling2::INKLING2;
        for gpus in [1, 2] {
            assert_eq!(resolve(inkling, req(None, 16, 1, gpus, None)).unwrap(), 64);
            assert_eq!(resolve(inkling, req(Some(128), 16, 1, gpus, None)).unwrap(), 128);
            let err = resolve(inkling, req(Some(256), 32, 1, gpus, None)).unwrap_err();
            assert!(matches!(err, PlanError::UnsupportedDecodeRows { value: 256, capacity: 128, .. }), "{err}");
            assert!(err.to_string().contains("inkling2_*_m256"), "{err}");
        }
    }

    #[test]
    fn inkling2_mini_supports_128_and_refuses_above_128() {
        let mini = &crate::plan::families::inkling2_mini::INKLING2_MINI;
        assert_eq!(resolve(mini, req(None, 16, 1, 1, None)).unwrap(), 64);
        assert_eq!(resolve(mini, req(Some(128), 16, 1, 1, None)).unwrap(), 128);
        assert_eq!(resolve(mini, req(Some(128), 48, 1, 1, None)).unwrap(), 128);
        let err = resolve(mini, req(Some(256), 32, 1, 1, None)).unwrap_err();
        assert!(matches!(err, PlanError::UnsupportedDecodeRows { value: 256, capacity: 128, .. }), "{err}");
        assert!(err.to_string().contains("inkling2_mini_*_m256"), "{err}");
    }

    /// #438: MiMo's runtime is sized for `_m128` (`MimoDecodeCapacity`), but the public cap
    /// stays 64 until the wide exports are hardware qualified: 64 resolves, 65/96/128 refuse
    /// naming the missing `mimo*_m128` export, and 129 refuses as well.
    #[test]
    fn mimo_keeps_the_public_64_cap_while_the_runtime_admits_128() {
        let mimo = &crate::plan::families::mimo::MIMO_V2;
        for gpus in [1, 2] {
            assert_eq!(resolve(mimo, req(None, 16, 1, gpus, None)).unwrap(), 64);
            assert_eq!(resolve(mimo, req(Some(64), 16, 1, gpus, None)).unwrap(), 64);
            for over in [65u32, 96, 128, 129] {
                let err = resolve(mimo, req(Some(over), 128, 1, gpus, None)).unwrap_err();
                assert!(matches!(err, PlanError::UnsupportedDecodeRows { value, capacity: 64, .. } if value == over), "{err}");
                assert!(err.to_string().contains("mimo*_m128"), "{err}");
            }
        }
        use crate::families::mimo_v2::decode_graph::MimoDecodeCapacity;
        for rows in [65, 96, 128] { assert_eq!(MimoDecodeCapacity::for_rows(rows).unwrap(), MimoDecodeCapacity::M128); }
        assert!(MimoDecodeCapacity::for_rows(129).is_err());
    }

    #[test]
    fn ergo_supports_128_on_one_or_two_gpus_and_refuses_above_128() {
        let ergo = &crate::plan::families::ergo::ERGO;
        for gpus in [1, 2] {
            assert_eq!(resolve(ergo, req(None, 16, 1, gpus, None)).unwrap(), 64);
            assert_eq!(resolve(ergo, req(Some(64), 16, 1, gpus, None)).unwrap(), 64);
            assert_eq!(resolve(ergo, req(Some(128), 16, 1, gpus, None)).unwrap(), 128);
            for over in [129u32, 256] {
                let err = resolve(ergo, req(Some(over), 32, 1, gpus, None)).unwrap_err();
                assert!(matches!(err, PlanError::UnsupportedDecodeRows { value, capacity: 128, .. } if value == over), "{err}");
                assert!(err.to_string().contains("ergo_*_m256"), "{err}");
            }
        }
    }
}
