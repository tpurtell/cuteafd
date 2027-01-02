use cuteafd_loader_plan::plan::decode_rows::*;
#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_plan::plan::PlanError;
    use cuteafd_loader_plan::plan::Family;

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
        for family in crate::plan::family_registry::registry() {
            let support = family.decode_rows();
            let auto = auto_target(family.id(), 1, 1);
            let demand = 16u64 * (u64::from(support.default_draft_block) + 1);
            let expected_c16 = if auto == DEFAULT_DECODE_ROWS {
                DEFAULT_DECODE_ROWS
            } else {
                u64::from(auto).min(u64::from(DEFAULT_DECODE_ROWS).max(demand)) as u32
            };
            assert_eq!(resolve(*family, req(None, 16, 1, 1, None)).unwrap(), expected_c16, "{}", family.id());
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
    fn muse_glimmer_auto_decode_rows_tracks_requests_times_block() {
        let glimmer = &cuteafd_loader_muse_glimmer::plan::MUSE_GLIMMER;
        for gpus in [1, 2] {
            // Default block 8 (7 drafts + 1 anchor): max(64, requests * 8) up to 512.
            assert_eq!(resolve(glimmer, req(None, 1, 1, gpus, None)).unwrap(), 64);
            assert_eq!(resolve(glimmer, req(None, 8, 1, gpus, None)).unwrap(), 64);
            assert_eq!(resolve(glimmer, req(None, 16, 1, gpus, None)).unwrap(), 128);
            assert_eq!(resolve(glimmer, req(None, 32, 1, gpus, None)).unwrap(), 256);
            assert_eq!(resolve(glimmer, req(None, 64, 1, gpus, None)).unwrap(), 512);
            // SPECULATOR=off (draft_length=Some(0)) stays at 64.
            assert_eq!(resolve(glimmer, req(None, 16, 1, gpus, Some(0))).unwrap(), 64);
            assert_eq!(resolve(glimmer, req(None, 64, 1, gpus, Some(0))).unwrap(), 64);
            // Explicit overrides respected within demand and compiled capacity.
            assert_eq!(resolve(glimmer, req(Some(64), 16, 1, gpus, None)).unwrap(), 64);
            assert_eq!(resolve(glimmer, req(Some(128), 64, 1, gpus, None)).unwrap(), 128);
            // Explicit DRAFT_BLOCK=16 (draft_length=Some(15)) raises C16 auto/demand to 256, capped at 512 at C64.
            assert_eq!(resolve(glimmer, req(None, 16, 1, gpus, Some(15))).unwrap(), 256);
            assert_eq!(resolve(glimmer, req(Some(256), 16, 1, gpus, Some(15))).unwrap(), 256);
            assert_eq!(resolve(glimmer, req(None, 64, 1, gpus, Some(15))).unwrap(), 512);
            // Explicit DRAFT_LENGTH=3 bounds auto to max(64, requests * 4).
            assert_eq!(resolve(glimmer, req(None, 16, 1, gpus, Some(3))).unwrap(), 64);
            assert_eq!(resolve(glimmer, req(None, 64, 1, gpus, Some(3))).unwrap(), 256);
            // Explicit DECODE_ROWS > C16 * 8 fails closed under default block 8.
            assert!(matches!(resolve(glimmer, req(Some(256), 16, 1, gpus, None)), Err(PlanError::InvalidOption { .. })));
            // Above compiled 512-row capacity fails closed.
            let err = resolve(glimmer, req(Some(513), 64, 1, gpus, Some(15))).unwrap_err();
            assert!(matches!(err, PlanError::UnsupportedDecodeRows { value: 513, capacity: 512, .. }), "{err}");
        }
    }

    #[test]
    fn v41_one_rtx_resolves_one_lane_and_wide_rows_at_concurrency_16_through_64() {
        let family = &cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41;
        for c in 16..=64 {
            let lanes = cuteafd_loader_plan::plan::decode_lanes::resolve(family, None, c, 1).unwrap();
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
        let v41 = &cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41;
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
                assert_eq!(cuteafd_loader_plan::plan::resolve_decode_rows(family, req(Some(32), 16, 1, gpus, Some(0))).unwrap(),
                    32, "{family} gpus={gpus}: explicit narrow budget");
                for &width in widths {
                    // 32 members, at most 8 rows/member: 256 offered target rows.
                    // The budget is a limit on the batch, not a per-member block
                    // or a rounding request for the compiled program.
                    assert_eq!(cuteafd_loader_plan::plan::resolve_decode_rows(family, req(Some(width), 32, 1, gpus, Some(7))).unwrap(),
                        width, "{family} gpus={gpus}");
                    // The same wide request cannot be admitted from C1 with one draft row.
                    if width > 64 {
                        assert!(matches!(
                            cuteafd_loader_plan::plan::resolve_decode_rows(family, req(Some(width), 1, 1, gpus, Some(1))),
                            Err(PlanError::InvalidOption { .. })
                        ), "{family} gpus={gpus} rows={width}");
                    }
                }
                assert!(matches!(cuteafd_loader_plan::plan::resolve_decode_rows(family, req(Some(cap + 1), 64, 1, gpus, None)),
                    Err(PlanError::UnsupportedDecodeRows { value, capacity, .. }) if value == cap + 1 && capacity == cap));
                assert!(matches!(cuteafd_loader_plan::plan::resolve_decode_rows(family, req(Some(31), 32, 1, gpus, None)),
                    Err(PlanError::InvalidOption { .. })));
            }
        }
    }

    #[test]
    fn track_b_split_k_mla_families_support_128_and_refuse_above_128() {
        let cases: [(&dyn cuteafd_loader_plan::plan::Family, &str); 3] = [
            (&cuteafd_loader_hy4::plan::families::hy4_flash::HY4_FLASH, "Hy4-flash split-K decode exports"),
            (&cuteafd_loader_hy4::plan::families::hy4::HY4, "Hy4 split-K decode exports"),
            (&cuteafd_loader_ernie55_flash::plan::families::ernie55_flash::ERNIE55_FLASH, "ERNIE 5.5 Flash decode programs"),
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
        let glmf = &cuteafd_loader_glm5_flash::plan::families::glm5_flash::GLM5_FLASH;
        let glm5 = &cuteafd_loader_glm5::plan::families::glm::GLM5;
        let ml4 = &cuteafd_loader_glm5::plan::families::mistral_large4::MISTRAL_LARGE4;
        let dsv4 = &cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V4;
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
        let inkling = &cuteafd_loader_inkling2::plan::families::inkling2::INKLING2;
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
        let mini = &cuteafd_loader_inkling2::plan::families::inkling2_mini::INKLING2_MINI;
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
        let mimo = &cuteafd_loader_mimo_v2::plan::families::mimo::MIMO_V2;
        for gpus in [1, 2] {
            assert_eq!(resolve(mimo, req(None, 16, 1, gpus, None)).unwrap(), 64);
            assert_eq!(resolve(mimo, req(Some(64), 16, 1, gpus, None)).unwrap(), 64);
            for over in [65u32, 96, 128, 129] {
                let err = resolve(mimo, req(Some(over), 128, 1, gpus, None)).unwrap_err();
                assert!(matches!(err, PlanError::UnsupportedDecodeRows { value, capacity: 64, .. } if value == over), "{err}");
                assert!(err.to_string().contains("mimo*_m128"), "{err}");
            }
        }
        use cuteafd_loader_mimo_v2::families::mimo_v2::decode_graph::MimoDecodeCapacity;
        for rows in [65, 96, 128] { assert_eq!(MimoDecodeCapacity::for_rows(rows).unwrap(), MimoDecodeCapacity::M128); }
        assert!(MimoDecodeCapacity::for_rows(129).is_err());
    }

    #[test]
    fn lfm3_supports_128_on_one_gpu_with_drafter_and_caps_two_gpus_at_64() {
        let lfm3 = &cuteafd_loader_lfm3::plan::families::lfm3::LFM3;
        for gpus in [1, 2] {
            assert_eq!(resolve(lfm3, req(None, 16, 1, gpus, None)).unwrap(), 64);
            assert_eq!(resolve(lfm3, req(Some(64), 16, 1, gpus, None)).unwrap(), 64);
        }
        // 1 RTX with DFlash2 (native block 15): 128 succeeds at C=8, 16, 64 and DRAFT_LENGTH=7 at C=16.
        for concurrency in [8, 16, 64] {
            assert_eq!(resolve(lfm3, req(Some(128), concurrency, 1, 1, None)).unwrap(), 128);
        }
        assert_eq!(resolve(lfm3, req(Some(128), 16, 1, 1, Some(7))).unwrap(), 128);
        // Demand bounds on 1 RTX: C=4 (4*16=64), DRAFT_LENGTH=3 at C=16 (16*4=64), or target-only (draft=0).
        let low_c = resolve(lfm3, req(Some(128), 4, 1, 1, None)).unwrap_err();
        assert!(matches!(low_c, PlanError::InvalidOption { .. }) && low_c.to_string().contains("raise CONCURRENCY"), "{low_c}");
        assert!(matches!(resolve(lfm3, req(Some(128), 16, 1, 1, Some(3))), Err(PlanError::InvalidOption { .. })));
        let no_draft = resolve(lfm3, req(Some(128), 64, 1, 1, Some(0))).unwrap_err();
        assert!(
            matches!(no_draft, PlanError::InvalidOption { .. })
                && no_draft.to_string().contains("enable drafting or lower DECODE_ROWS")
                && !no_draft.to_string().contains("raise CONCURRENCY"),
            "{no_draft}"
        );
        // BMS seal-row guard helper shared across plan, placement, serve, engine, and backend.
        use cuteafd_core::GqaRowServingLayout as Kv;
        use cuteafd_loader_lfm3::families::lfm3::validate_bms_decode_rows;
        for bms in [Kv::I4m, Kv::I8I4m] {
            assert!(validate_bms_decode_rows(bms, None).is_ok());
            assert!(validate_bms_decode_rows(bms, Some(64)).is_ok());
            assert!(validate_bms_decode_rows(bms, Some(128)).unwrap_err().to_string().contains("at most 64 (got 128)"));
        }
        assert!(validate_bms_decode_rows(Kv::Fp8, Some(128)).is_ok());
        // Capacity ceilings: 128 on 1 RTX, 64 on 2 RTX.
        let over_one = resolve(lfm3, req(Some(129), 64, 1, 1, None)).unwrap_err();
        assert!(matches!(over_one, PlanError::UnsupportedDecodeRows { value: 129, capacity: 128, .. }), "{over_one}");
        let over_two = resolve(lfm3, req(Some(128), 64, 1, 2, None)).unwrap_err();
        assert!(matches!(over_two, PlanError::UnsupportedDecodeRows { value: 128, capacity: 64, .. }), "{over_two}");
    }

    #[test]
    fn ergo_supports_128_on_one_or_two_gpus_and_refuses_above_128() {
        let ergo = &cuteafd_loader_ergo::plan::families::ergo::ERGO;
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
