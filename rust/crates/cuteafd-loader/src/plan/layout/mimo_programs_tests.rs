use super::{program_families, runtime_charge, Basis, MIB};
use crate::families::mimo_v2::MimoKvFormats;
use crate::placement::{inventory::loaded_code_allowance, ArchContext, ProgramSet};
use crate::placement::families::mimo_v2::admission::FLASH_MIN_BASELINE_BYTES;
use cuteafd_core::{GqaRowIntKvLayout as Int, MimoKvLayout as Legacy, MimoServingKvLayout as Record};

// Actual whole and head-split names shared by the published Flash and Pro exports.
const LEGACY: &[&str] = &[
    "ffn_m4096", "ffn_m64", "full_attention_decode_m64", "full_attention_kvint8_decode_m64",
    "full_attention_kvint8_prefill_m4096", "full_attention_prefill_m4096", "full_qkv_post",
    "full_qkv_post_kvint8", "full_qkv_projection_m4096", "full_qkv_projection_m64", "o_m4096",
    "o_m64", "o_w8_m4096", "o_w8_m64", "swa_attention_decode_m64", "swa_attention_kvfp8_decode_m64",
    "swa_attention_kvfp8_prefill_m4096", "swa_attention_kvint8_decode_m64", "swa_attention_kvint8_prefill_m4096",
    "swa_attention_prefill_m4096", "swa_qkv_post", "swa_qkv_post_kvfp8", "swa_qkv_post_kvint8",
    "swa_qkv_projection_m4096", "swa_qkv_projection_m64",
];
const WHOLE_ONLY: &[&str] = &["expert_input_quant", "head_fp8", "norm", "norm_head_split", "router_scores"];

// Tags here describe the exported ABIs independently of the runtime selector.
const FULL: &[(Record, Option<&str>)] = &[
    (Record::Legacy(Legacy::Bf16), None), (Record::Legacy(Legacy::I8), None),
    (Record::Legacy(Legacy::Fp8), Some("kvfp8")), (Record::Integer(Int::I8), Some("kv_i8")),
    (Record::Integer(Int::I8I4), Some("kv_i8_i4")), (Record::Integer(Int::I4), Some("kv_i4")),
];
const SWA: &[(Record, Option<&str>)] = &[
    (Record::Legacy(Legacy::Bf16), None), (Record::Legacy(Legacy::I8), None),
    (Record::Legacy(Legacy::Fp8), None), (Record::Integer(Int::I8), Some("kv_i8")),
];

fn expected_names(base: &str, split: bool, full: &[&str], swa: &[&str]) -> Vec<String> {
    let mut names = Vec::new();
    for peer in 0..=usize::from(split) {
        let prefix = if peer == 0 { base.to_owned() } else { format!("{base}2") };
        names.extend(LEGACY.iter().map(|stem| format!("{prefix}_{stem}")));
        if peer == 0 {
            names.extend(WHOLE_ONLY.iter().map(|stem| format!("{prefix}_{stem}")));
        }
        for (role, tags) in [("full", full), ("swa", swa)] {
            for tag in tags {
                names.extend([format!("{prefix}_{role}_qkv_post_{tag}"),
                    format!("{prefix}_{role}_attention_{tag}_decode_m64"),
                    format!("{prefix}_{role}_attention_{tag}_prefill_m4096")]);
            }
        }
    }
    names.sort();
    names
}

fn expected_bytes(count: usize) -> u64 {
    32 * MIB + 2 * MIB * (count as u64).div_ceil(16)
}

#[test]
fn flash_and_pro_code_totals_match_their_rank_and_record_inventory() {
    let capacity = 96 << 30;
    let arch = ArchContext::coordinator(capacity, None);
    for base in ["mimof", "mimop"] {
        for table_has_split in [false, true] {
            let available = expected_names(base, table_has_split, &["kvfp8", "kv_i8", "kv_i8_i4", "kv_i4"], &["kv_i8"]);
            let entries = available.iter().map(|name| serde_json::json!({"name": name})).collect::<Vec<_>>();
            let manifest = serde_json::json!({"programs": entries});
            for ranks in [1, 2] {
                let namespace_storage = program_families(base, ranks == 2);
                let namespaces = namespace_storage.iter().map(String::as_str).collect::<Vec<_>>();
                let selected_split = table_has_split && ranks == 2;
                let legacy = expected_names(base, selected_split, &[], &[]);
                for &(full, full_tag) in FULL {
                    for &(sliding, swa_tag) in SWA {
                        let formats = MimoKvFormats { full, sliding };
                        let native = full_tag.is_some() || swa_tag.is_some();
                        let selected = expected_names(base, selected_split, full_tag.as_slice(), swa_tag.as_slice());
                        let offline = ProgramSet::from_manifest_filtered(&manifest, &namespaces, |name| formats.program_enabled(name));
                        assert_eq!(offline.names, selected, "{base} TP{ranks} {formats:?} offline");

                        // TP1 must exclude head-split names even when present in a global table.
                        let startup = formats.pending_programs(base, ranks == 2, false, available.iter().map(String::as_str));
                        assert_eq!(startup.names, selected, "{base} TP{ranks} {formats:?} startup");
                        let code_bytes = expected_bytes(selected.len());
                        assert_eq!(offline.module_bytes(), code_bytes);
                        let (bytes, basis) = if base == "mimof" && ranks == 1 {
                            (FLASH_MIN_BASELINE_BYTES + code_bytes - expected_bytes(legacy.len()),
                                if native { Basis::Estimated } else { Basis::Calibrated })
                        } else { (arch.context_bytes + code_bytes, Basis::Estimated) };
                        for rank in 0..ranks {
                            let item = runtime_charge(Some(&manifest), base, ranks, rank, capacity, formats);
                            assert_eq!((item.bytes, item.basis), (bytes, basis), "{base} TP{ranks} {formats:?} offline charge");
                            let live = loaded_code_allowance(base, "*", ranks == 2, rank as u8, &arch, Some(&startup));
                            assert_eq!((live.bytes, live.basis), (code_bytes, Basis::Estimated));
                            if !native {
                                assert_eq!(live.bytes, if selected_split { 40 * MIB } else { 36 * MIB });
                                assert_eq!(live.pending(arch.context_bytes, arch.context_bytes), code_bytes);
                                assert_eq!(live.pending(arch.context_bytes + 36 * MIB, arch.context_bytes),
                                    if selected_split { 4 * MIB } else { 0 });
                            }
                            assert_eq!(live.pending(arch.context_bytes + live.bytes, arch.context_bytes), 0);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn p3c_128_programs_leave_default_names_and_code_charges_unchanged() {
    use crate::placement::families::muse_spark::program_set_with_formats as muse_program_set;
    use crate::serving_capacity::step5::Step5KvFormats;
    use cuteafd_core::{GqaPlaneKvLayout, GqaRowKvLayout};

    let mut p3c_128: Vec<String> = Vec::new();
    // 1. MiMo: 6 namespaces x (4 full tags x 3 + 1 swa tag x 3) = 90 programs.
    for ns in ["mimo", "mimo2", "mimof", "mimof2", "mimop", "mimop2"] {
        for tag in ["_kvfp8", "_kv_i8", "_kv_i8_i4", "_kv_i4"] {
            p3c_128.extend([
                format!("{ns}_full_qkv_post{tag}"),
                format!("{ns}_full_attention{tag}_decode_m64"),
                format!("{ns}_full_attention{tag}_prefill_m4096"),
            ]);
        }
        for stem in ["swa_qkv_post_kv_i8", "swa_attention_kv_i8_decode_m64", "swa_attention_kv_i8_prefill_m4096"] {
            p3c_128.push(format!("{ns}_{stem}"));
        }
    }
    // 2. Step-5: 2 namespaces x 6 integer stems = 12 programs.
    for ns in ["step5", "step52"] {
        for stem in [
            "pack_int_kv_plane_i8", "pack_int_kv_plane_i4",
            "swa_attention_kv_i8", "csa_attention_kv_i8",
            "csa_attention_kv_i8_i4", "csa_attention_kv_i4",
        ] {
            p3c_128.push(format!("{ns}_{stem}"));
        }
    }
    // 3. Muse: 2 namespaces x (3 full stems x 3 int tags + 4 swa stems x 1 int tag) = 26 programs.
    for ns in ["muse", "muse2"] {
        for stem in ["qk_norm_nope_full", "attention_full_prefill", "attention_full_decode"] {
            for tag in ["_kv_i8", "_kv_i8_i4", "_kv_i4"] {
                p3c_128.push(format!("{ns}_{stem}{tag}"));
            }
        }
        for stem in ["qk_norm_rope_swa", "attention_swa_prefill", "attention_swa_decode", "swa_commit"] {
            p3c_128.push(format!("{ns}_{stem}_kv_i8"));
        }
    }
    assert_eq!(p3c_128.len(), 128, "expected exact 128 P3-C programs");

    let mut legacy_names: Vec<String> = Vec::new();
    for base in ["mimo", "mimof", "mimop"] {
        legacy_names.extend(expected_names(base, true, &[], &[]));
    }
    for ns in ["step5", "step52"] {
        for stem in ["hidden_norm", "final_norm", "swa_attention", "csa_attention", "csa_attention_fp8", "pack_fp8_kv_plane", "router"] {
            legacy_names.push(format!("{ns}_{stem}"));
        }
    }
    for ns in ["muse", "muse2"] {
        legacy_names.push(format!("{ns}_attention_output"));
        if ns == "muse" { legacy_names.push("muse_router".into()); }
        for stem in cuteafd_core::coordinator_programs::MUSE_KV_STEMS {
            legacy_names.push(format!("{ns}_{stem}"));
            legacy_names.push(format!("{ns}_{stem}_kv_fp8"));
        }
    }
    legacy_names.sort();
    legacy_names.dedup();

    let to_manifest = |names: &[String], p3c_extra: &[String]| {
        let mut entries: Vec<serde_json::Value> = names.iter()
            .map(|name| serde_json::json!({"name": name, "scratch_bytes_at_capacity": {"scratch": 4096}}))
            .collect();
        // Inject realistic non-zero scratch on every P3-C program so any leaked selection shows up in scratch/bytes.
        entries.extend(p3c_extra.iter().map(|name| serde_json::json!({
            "name": name,
            "scratch_bytes_at_capacity": {"scratch": 16 << 20},
        })));
        serde_json::json!({"programs": entries})
    };
    let legacy_manifest = to_manifest(&legacy_names, &[]);
    let p3c_manifest = to_manifest(&legacy_names, &p3c_128);
    let all_with_p3c: Vec<&str> = legacy_names.iter().chain(&p3c_128).map(String::as_str).collect();
    let legacy_only: Vec<&str> = legacy_names.iter().map(String::as_str).collect();

    let capacity = 96 << 30;
    let arch = ArchContext::coordinator(capacity, None);

    // (a) MiMo default (`i8`/`i8`): exact program names, scratch, offline runtime_charge, and pending code unchanged!
    let mimo_default = MimoKvFormats::default();
    for base in ["mimo", "mimof", "mimop"] {
        for ranks in [1, 2] {
            let ns_owned = program_families(base, ranks == 2);
            let ns: Vec<&str> = ns_owned.iter().map(String::as_str).collect();
            let before = ProgramSet::from_manifest_filtered(&legacy_manifest, &ns, |n| mimo_default.program_enabled(n));
            let after = ProgramSet::from_manifest_filtered(&p3c_manifest, &ns, |n| mimo_default.program_enabled(n));
            assert_eq!(after.names, before.names, "MiMo {base} TP{ranks} default program names drifted");
            assert_eq!(after.scratch, before.scratch, "MiMo {base} TP{ranks} default scratch drifted");
            assert_eq!(after.module_bytes(), before.module_bytes());
            let pending_before = mimo_default.pending_programs(base, ranks == 2, false, legacy_only.iter().copied());
            let pending_after = mimo_default.pending_programs(base, ranks == 2, false, all_with_p3c.iter().copied());
            assert_eq!(pending_after.names, pending_before.names);
            for rank in 0..ranks {
                let charge_before = runtime_charge(Some(&legacy_manifest), base, ranks, rank, capacity, mimo_default);
                let charge_after = runtime_charge(Some(&p3c_manifest), base, ranks, rank, capacity, mimo_default);
                assert_eq!((charge_after.bytes, charge_after.basis), (charge_before.bytes, charge_before.basis));
                let live_before = loaded_code_allowance(base, "*", ranks == 2, rank as u8, &arch, Some(&pending_before));
                let live_after = loaded_code_allowance(base, "*", ranks == 2, rank as u8, &arch, Some(&pending_after));
                assert_eq!((live_after.bytes, live_after.basis), (live_before.bytes, live_before.basis));
                assert_eq!(live_after.pending(arch.context_bytes, arch.context_bytes),
                    live_before.pending(arch.context_bytes, arch.context_bytes));
            }
        }
    }

    // (b) Step-5 default (`fp8`/`fp8`): exact program names, scratch, and loaded/pending code allowance unchanged!
    let step5_default = Step5KvFormats::from(GqaPlaneKvLayout::Fp8);
    for ranks in [1, 2] {
        let prefixes = crate::plan::families::step5::native::program_prefixes(ranks == 2);
        let before = ProgramSet::from_manifest_filtered(&legacy_manifest, prefixes, |n| step5_default.program_enabled(n));
        let after = ProgramSet::from_manifest_filtered(&p3c_manifest, prefixes, |n| step5_default.program_enabled(n));
        assert_eq!(after.names, before.names, "Step-5 TP{ranks} default program names drifted");
        assert_eq!(after.scratch, before.scratch, "Step-5 TP{ranks} default scratch drifted");
        assert_eq!(after.module_bytes(), before.module_bytes());
        for rank in 0..ranks {
            let live_before = loaded_code_allowance("step5", "*", ranks == 2, rank as u8, &arch, Some(&before));
            let live_after = loaded_code_allowance("step5", "*", ranks == 2, rank as u8, &arch, Some(&after));
            assert_eq!((live_after.bytes, live_after.basis), (live_before.bytes, live_before.basis));
            assert_eq!(live_after.pending(arch.context_bytes, arch.context_bytes),
                live_before.pending(arch.context_bytes, arch.context_bytes));
        }
    }

    // (c) Muse default (`bf16`/`bf16`) and legacy opt-in (`fp8`/`fp8`): exact program names, scratch, and code charges unchanged!
    for legacy_fmt in [GqaRowKvLayout::Bf16, GqaRowKvLayout::Fp8] {
        for ranks in [1, 2] {
            let before = muse_program_set(&legacy_manifest, ranks, legacy_fmt.into(), legacy_fmt.into());
            let after = muse_program_set(&p3c_manifest, ranks, legacy_fmt.into(), legacy_fmt.into());
            assert_eq!(after.names, before.names, "Muse {legacy_fmt:?} TP{ranks} program names drifted");
            assert_eq!(after.scratch, before.scratch, "Muse {legacy_fmt:?} TP{ranks} scratch drifted");
            assert_eq!(after.module_bytes(), before.module_bytes());
            for rank in 0..ranks {
                let live_before = loaded_code_allowance("muse_spark", "*", ranks == 2, rank as u8, &arch, Some(&before));
                let live_after = loaded_code_allowance("muse_spark", "*", ranks == 2, rank as u8, &arch, Some(&after));
                assert_eq!((live_after.bytes, live_after.basis), (live_before.bytes, live_before.basis));
                assert_eq!(live_after.pending(arch.context_bytes, arch.context_bytes),
                    live_before.pending(arch.context_bytes, arch.context_bytes));
            }
        }
    }
}
