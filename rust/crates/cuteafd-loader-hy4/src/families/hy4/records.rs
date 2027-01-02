//! The Hy4 programs that read or write KV records, by launch. The daemon loads exactly these
//! for the launch's record.

use crate::{families::hy4_records::RecordPrograms, families::hy4_records::RecordScope};
use cuteafd_core::MlaKvLayout;

fn prefix(tp: usize) -> &'static str { if tp == 1 { "hy4" } else { "hy42" } }

/// Every KV program of `layout` that a launch of `scope` loads.
pub fn record_programs(layout: MlaKvLayout, scope: RecordScope) -> RecordPrograms {
    let tag = layout.program_tag();
    let target = prefix(scope.gpus);
    // BMS pages (RFC #402 C4): the pre-pass and open-page writer replace the K1 rank pack, and
    // every DSA layer seals its 64-token pages.
    let mut names = match crate::families::hy4_bms::BmsPrograms::new(target, layout) {
        Some(bms) => bms.names().map(String::clone).to_vec(),
        None => vec![format!("{target}_mla_rank_norm_pack_{tag}")],
    };
    names.push(format!("{target}_mla_dsa_decode_{tag}"));
    if scope.context_split {
        names.extend([0, 32].map(|head| format!("{target}_mla_dsa_partial_{tag}_h{head}")));
        names.push(format!("{target}_paged_staging_gather_kv_{tag}"));
    }
    if let Some(tp) = scope.draft_tp {
        let draft = prefix(tp);
        names.push(format!("{draft}_mla_rank_norm_pack_{tag}"));
        names.push(format!("{draft}_draft_attention_{tag}"));
        // Recall gathers run once per rank from the TP1 set.
        names.push(format!("hy4_draft_gather_{tag}"));
    }
    names.into_iter().map(|name| (name, layout)).collect()
}

/// Every program of `layout` in any launch.
#[cfg(any(test, feature = "test-support"))]
pub fn all_record_programs(layout: MlaKvLayout) -> RecordPrograms {
    [(1, false), (2, true)].into_iter().flat_map(|(gpus, context_split)|
        record_programs(layout, RecordScope { gpus, context_split, draft_tp: Some(gpus) })).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{families::hy4_records::assert_each_program_is_required, families::hy4_records::exported_manifest, families::hy4_records::require_installed};
    use cuteafd_core::PhysicalKvLayout;
    use std::collections::BTreeSet;

    const SCOPES: [RecordScope; 7] = [
        RecordScope { gpus: 1, context_split: false, draft_tp: None },
        RecordScope { gpus: 1, context_split: false, draft_tp: Some(1) },
        RecordScope { gpus: 2, context_split: false, draft_tp: None },
        RecordScope { gpus: 2, context_split: false, draft_tp: Some(1) },
        RecordScope { gpus: 2, context_split: false, draft_tp: Some(2) },
        RecordScope { gpus: 2, context_split: true, draft_tp: Some(1) },
        RecordScope { gpus: 2, context_split: true, draft_tp: Some(2) },
    ];

    #[test]
    fn record_programs_are_the_exporters_names() {
        // `export_b12x_hy4_aot.kv_builders` for hy4 and hy42: ten stems per integer record, 40 in all.
        let mut all = BTreeSet::new();
        for tag in ["i8", "i8_i8", "i4", "i4_i8"] {
            for stem in ["hy4_mla_rank_norm_pack_T", "hy4_mla_dsa_decode_T", "hy4_draft_attention_T", "hy4_draft_gather_T",
                "hy42_mla_rank_norm_pack_T", "hy42_mla_dsa_decode_T", "hy42_draft_attention_T", "hy42_mla_dsa_partial_T_h0",
                "hy42_mla_dsa_partial_T_h32", "hy42_paged_staging_gather_kv_T"] {
                all.insert(stem.replace('T', tag));
            }
        }
        assert_eq!(all.len(), 40);
        let integer = || MlaKvLayout::ALL.iter().copied().filter(|layout| layout.int().is_some());
        assert_eq!(integer().flat_map(|layout| SCOPES.map(|scope| record_programs(layout, scope)))
            .flat_map(|programs| programs.into_keys()).collect::<BTreeSet<_>>(), all);
        assert_eq!(integer().flat_map(|layout| all_record_programs(layout).into_keys()).collect::<BTreeSet<_>>(), all);
        // Two records never share a program, so a launch cannot load another record's.
        for &a in MlaKvLayout::ALL {
            for &b in MlaKvLayout::ALL.iter().filter(|b| **b != a) {
                for scope in SCOPES {
                    let other = record_programs(b, scope);
                    assert!(record_programs(a, scope).keys().all(|name| !other.contains_key(name)), "{a:?} {b:?}");
                }
            }
        }
    }

    #[test]
    fn an_integer_record_needs_every_program_compiled_for_it() {
        for &layout in MlaKvLayout::ALL.iter().filter(|layout| layout.int().is_some()) {
            for scope in SCOPES { assert_each_program_is_required("Hy4", &record_programs(layout, scope)); }
        }
    }

    #[test]
    fn installed_bf16_and_fp8_programs_record_their_formats() {
        // Today's BF16 and FP8 launches must keep starting under the daemon's record check.
        let mut checked = BTreeSet::new();
        for layout in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
            for scope in SCOPES.into_iter().chain([
                RecordScope { gpus: 2, context_split: true, draft_tp: None }]) {
                let programs = record_programs(layout, scope);
                crate::families::hy4_records::assert_published(&programs).unwrap_or_else(|error| panic!("{layout:?} {scope:?}: {error:#}"));
                checked.extend(programs.into_keys());
            }
        }
        assert_eq!(checked.len(), 20, "{checked:?}");
    }

    #[test]
    fn qualified_40_program_symbol_list_matches_exact_hy4_inventory() {
        // Exact 40 qualified integer MLA KV program symbols (16 hy4_* + 24 hy42_*):
        // Batches A+B+C (Item #69, hy4-40-program-coverage.md).
        const QUALIFIED_40: [&str; 40] = [
            // Batch A — 1x RTX whole + DFly2 TP1 (16 symbols)
            "hy4_mla_rank_norm_pack_i8",
            "hy4_mla_dsa_decode_i8",
            "hy4_draft_attention_i8",
            "hy4_draft_gather_i8",
            "hy4_mla_rank_norm_pack_i8_i8",
            "hy4_mla_dsa_decode_i8_i8",
            "hy4_draft_attention_i8_i8",
            "hy4_draft_gather_i8_i8",
            "hy4_mla_rank_norm_pack_i4",
            "hy4_mla_dsa_decode_i4",
            "hy4_draft_attention_i4",
            "hy4_draft_gather_i4",
            "hy4_mla_rank_norm_pack_i4_i8",
            "hy4_mla_dsa_decode_i4_i8",
            "hy4_draft_attention_i4_i8",
            "hy4_draft_gather_i4_i8",
            // Batches B+C — 2x RTX ContextSplit + DFly2 TP2 (24 symbols)
            "hy42_mla_rank_norm_pack_i8",
            "hy42_mla_dsa_decode_i8",
            "hy42_mla_dsa_partial_i8_h0",
            "hy42_mla_dsa_partial_i8_h32",
            "hy42_paged_staging_gather_kv_i8",
            "hy42_draft_attention_i8",
            "hy42_mla_rank_norm_pack_i8_i8",
            "hy42_mla_dsa_decode_i8_i8",
            "hy42_mla_dsa_partial_i8_i8_h0",
            "hy42_mla_dsa_partial_i8_i8_h32",
            "hy42_paged_staging_gather_kv_i8_i8",
            "hy42_draft_attention_i8_i8",
            "hy42_mla_rank_norm_pack_i4",
            "hy42_mla_dsa_decode_i4",
            "hy42_mla_dsa_partial_i4_h0",
            "hy42_mla_dsa_partial_i4_h32",
            "hy42_paged_staging_gather_kv_i4",
            "hy42_draft_attention_i4",
            "hy42_mla_rank_norm_pack_i4_i8",
            "hy42_mla_dsa_decode_i4_i8",
            "hy42_mla_dsa_partial_i4_i8_h0",
            "hy42_mla_dsa_partial_i4_i8_h32",
            "hy42_paged_staging_gather_kv_i4_i8",
            "hy42_draft_attention_i4_i8",
        ];
        let expected: BTreeSet<String> = QUALIFIED_40.into_iter().map(str::to_owned).collect();
        assert_eq!(expected.len(), 40);

        let integer_layouts: Vec<MlaKvLayout> = MlaKvLayout::ALL
            .iter()
            .copied()
            .filter(|layout| layout.int().is_some())
            .collect();
        assert_eq!(integer_layouts, vec![MlaKvLayout::I8, MlaKvLayout::I8RopeI8, MlaKvLayout::I4, MlaKvLayout::I4RopeI8]);

        // All 40 qualified symbols are covered by the admitted 1x RTX and 2x RTX ContextSplit scopes.
        let admitted_scopes = [
            RecordScope { gpus: 1, context_split: false, draft_tp: None },
            RecordScope { gpus: 1, context_split: false, draft_tp: Some(1) },
            RecordScope { gpus: 2, context_split: true, draft_tp: None },
            RecordScope { gpus: 2, context_split: true, draft_tp: Some(2) },
        ];
        let mut from_admitted = BTreeSet::new();
        for &layout in &integer_layouts {
            let mut per_layout = BTreeSet::new();
            for scope in admitted_scopes {
                let programs = record_programs(layout, scope);
                assert!(programs.values().all(|&fmt| fmt == layout), "{layout:?} {scope:?}");
                per_layout.extend(programs.into_keys());
            }
            assert_eq!(per_layout.len(), 10, "{layout:?}: {per_layout:?}");
            from_admitted.extend(per_layout);
        }
        assert_eq!(from_admitted, expected);

        // `all_record_programs` across the four integer formats equals the exact 40-symbol set.
        let from_all: BTreeSet<String> = integer_layouts
            .iter()
            .flat_map(|&layout| all_record_programs(layout).into_keys())
            .collect();
        assert_eq!(from_all, expected);

        // The published TP2 decoder must match the replicated-cache ABI on each record.
        let manifest = cuteafd_core::paths::placement_inputs_manifest().unwrap();
        let heads = RecordScope { gpus: 2, context_split: false, draft_tp: Some(2) };
        for &layout in &integer_layouts {
            crate::families::hy4_records::require_hy4_installed(Some(&manifest), layout, heads, 64)
                .unwrap_or_else(|error| panic!("{layout:?}: {error:#}"));
        }

        // Every published integer program in placement-inputs records its exact format.
        for &layout in &integer_layouts {
            let programs = all_record_programs(layout);
            crate::families::hy4_records::assert_published(&programs)
                .unwrap_or_else(|error| panic!("{layout:?}: {error:#}"));
        }
    }

    #[test]
    fn bms_launches_add_their_seal_and_fail_closed_without_their_kernels() {
        use crate::families::hy4_records::require_in_manifest;
        for layout in [MlaKvLayout::I4m, MlaKvLayout::I4mRopeI8] {
            let tag = layout.program_tag();
            for scope in SCOPES {
                let programs = record_programs(layout, scope);
                let target = if scope.gpus == 1 { "hy4" } else { "hy42" };
                // The K1 `i4` set under BMS names, the pre-pass and open-page writer in place of
                // the target's rank pack, plus the staging and launch-row seals.
                let k1 = MlaKvLayout::I4.program_tag();
                let base = if layout == MlaKvLayout::I4m { k1.to_owned() } else { "i4_i8".to_owned() };
                let expected = record_programs(if layout == MlaKvLayout::I4m { MlaKvLayout::I4 } else { MlaKvLayout::I4RopeI8 }, scope)
                    // A DFly2 drafter on the target's ranks keeps its K1 rank pack name.
                    .into_keys().filter(|name| scope.draft_tp == Some(scope.gpus) || *name != format!("{target}_mla_rank_norm_pack_{base}"))
                    .map(|name| name.replace(&format!("_{base}"), &format!("_{tag}")))
                    .chain([format!("{target}_mla_bms_latent"), format!("{target}_mla_bms_open_write_{tag}"),
                        format!("{target}_mla_bms_seal_{tag}"), format!("{target}_mla_bms_seal_from_{tag}")]).collect::<BTreeSet<_>>();
                assert_eq!(programs.keys().cloned().collect::<BTreeSet<_>>(), expected, "{layout:?} {scope:?}");
                assert!(programs.values().all(|record| *record == layout));
                require_in_manifest("Hy4", &exported_manifest(&programs), &programs).unwrap();
                // Today's builds: the K1 programs only. The refusal names every missing BMS kernel.
                let today = exported_manifest(&record_programs(MlaKvLayout::I4, scope));
                let error = require_in_manifest("Hy4", &today, &programs).unwrap_err().to_string();
                assert!(error.contains(&format!("Hy4 MLA_KV_CACHE={} needs BMS kernels", layout.label()))
                    && error.contains(&format!("{target}_mla_bms_seal_{tag}")) && error.contains(&format!("{target}_mla_bms_latent")),
                    "{error}");
            }
        }
        // No K1 or float launch loads a seal.
        for &layout in MlaKvLayout::ALL {
            for scope in SCOPES { assert!(record_programs(layout, scope).keys().all(|name| !name.contains("bms_seal"))); }
        }
    }

    #[test]
    fn only_integer_records_need_the_installed_manifest_at_admission() {
        let programs = |layout| record_programs(layout,
            RecordScope { gpus: 2, context_split: true, draft_tp: Some(2) });
        for layout in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] { require_installed("Hy4", None, &programs(layout)).unwrap(); }
        let error = require_installed("Hy4", None, &programs(MlaKvLayout::I8)).unwrap_err().to_string();
        assert!(error.contains("PROGRAMS.json"), "{error}");
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("PROGRAMS.json");
        // Today's builds: FP8 programs only.
        std::fs::write(&path, exported_manifest(&programs(MlaKvLayout::Fp8)).to_string()).unwrap();
        let error = require_installed("Hy4", Some(&path), &programs(MlaKvLayout::I4)).unwrap_err().to_string();
        assert!(error.contains("no Hy4 programs") && error.contains("hy42_mla_dsa_decode_i4"), "{error}");
        std::fs::write(&path, exported_manifest(&programs(MlaKvLayout::I4)).to_string()).unwrap();
        require_installed("Hy4", Some(&path), &programs(MlaKvLayout::I4)).unwrap();
    }
}
