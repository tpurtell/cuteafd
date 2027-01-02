use cuteafd_loader_plan::plan::decode_lanes::*;
#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_plan::plan::PlanError;

    #[test]
    fn every_family_resolves_its_default_and_refuses_what_it_cannot_run() {
        for family in crate::plan::family_registry::registry() {
            for rtx_gpus in [1usize, 2] {
                let default = family.decode_lanes().default_lanes(rtx_gpus);
                assert_eq!(resolve(*family, None, 16, rtx_gpus).unwrap(), default, "{} {rtx_gpus}xRTX", family.id());
                for lanes in [1, 2] {
                    let supported = match family.decode_lanes() {
                        LaneSupport::One { .. } => lanes == 1,
                        LaneSupport::OneOrTwo { .. } => true,
                    };
                    let result = resolve(*family, Some(lanes), 16, rtx_gpus);
                    if supported { assert_eq!(result.unwrap(), lanes); } else {
                        assert!(matches!(result, Err(PlanError::UnsupportedOption { option: "--decode-lanes", value, .. })
                            if value == lanes), "{} {lanes}", family.id());
                    }
                }
                for lanes in [0, 3, 255] {
                    assert!(matches!(resolve(*family, Some(lanes), 16, rtx_gpus), Err(PlanError::InvalidOption { .. })));
                }
            }
        }
        // V4.1 runs one or two lanes: 1 lane by default on 1×RTX, 2 lanes by default
        // on 2×RTX, explicit 1|2 override on either layout, and 1 at concurrency one
        // (an idle second lane would hold workspaces, graphs and a Spark decode execution for nothing).
        let v41 = &cuteafd_loader_deepseek::plan::families::deepseek::DEEPSEEK_V41;
        assert_eq!(cuteafd_loader_plan::plan::Family::decode_lanes(v41), LaneSupport::OneOrTwo { single_rtx: 1, dual_rtx: 2 });
        for (rtx_gpus, requested, concurrency, expected) in [
            (1, None, 16, 1), (1, Some(1), 16, 1), (1, Some(2), 16, 2),
            (1, None, 1, 1), (1, Some(2), 1, 1), (1, None, 32, 1), (1, Some(1), 32, 1),
            (1, None, 33, 1), (1, None, 64, 1), (1, Some(1), 64, 1),
            (2, None, 64, 2), (2, Some(1), 64, 1),
            (2, None, 16, 2), (2, Some(2), 16, 2), (2, Some(1), 16, 1),
            (2, None, 1, 1), (2, Some(2), 1, 1), (2, Some(1), 1, 1), (2, Some(1), 32, 1),
        ] {
            assert_eq!(resolve(v41, requested, concurrency, rtx_gpus).unwrap(), expected,
                "{rtx_gpus}xRTX {requested:?} C{concurrency}");
        }
    }

    #[test]
    fn one_lane_families_record_their_reason() {
        for id in ["kimi_k3", "step5", "qwen4", "qwen3_5", "mimo_v2", "glm5", "glm5_flash", "deepseek_v4"] {
            let family = crate::plan::family_registry::registry().iter().copied().find(|f| f.id() == id).unwrap();
            let LaneSupport::One { reason } = family.decode_lanes() else { panic!("{id} is not One") };
            assert!(reason != DRAFTER && reason.contains("#744"), "{id}: {reason}");
            assert!(matches!(resolve(family, Some(2), 16, 2),
                Err(PlanError::UnsupportedOption { reason: refused, .. }) if refused == reason), "{id}");
        }
    }

    /// Every target family runs decode on the shared lane owners (#744): only
    /// drafter descriptors keep the default.
    #[test]
    fn only_drafters_keep_the_default_reason() {
        for family in crate::plan::family_registry::registry() {
            let drafter = matches!(family.id(), "dflash2" | "dspark");
            let default = family.decode_lanes() == (LaneSupport::One { reason: DRAFTER });
            assert_eq!(default, drafter, "{}", family.id());
        }
    }

    #[test]
    fn assignment_fills_the_lighter_lane_and_ties_go_to_lane_zero() {
        assert_eq!([assign([0, 0], 2), assign([1, 0], 2), assign([1, 1], 2), assign([3, 5], 2)], [0, 1, 0, 0]);
        let mut loads = [0usize; 2];
        for _ in 0..17 {
            loads[assign(loads, 2)] += 1;
            assert!(loads[0].abs_diff(loads[1]) <= 1);
        }
        // One lane admits every request to lane zero.
        let mut loads = [0usize; 2];
        for _ in 0..16 { loads[assign(loads, 1)] += 1; }
        assert_eq!(loads, [16, 0]);
    }
}
