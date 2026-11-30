//! The launch entry point against the call sequences it replaces, on the published programs. The
//! expected manifests always come from the old calls, never from the entry point's own output.
use super::glm5_flash::{manifest_context_for_cards, recipe_program};
use crate::families::glm5_flash::GlmNextConfig;
use crate::placement::inventory::ProgramSet;
use crate::serving_capacity::{glmf_core_step_scratch, glmf_manifest_scratch, GlmfCoreScratch, GlmfScratchOptions};
use cuteafd_core::attention::{select_sparse_mla_manifest, sparse_mla_precision_stem, AttentionPrecision};
use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, RawManifest};
use cuteafd_core::coordinator_programs::{select_card_plans, select_core_view_plans, AttentionReductionPlan, CoordinatorPrograms};
use cuteafd_core::MlaKvLayout::{self, Bf16, Fp8, I4, I8};
use serde_json::{json, Value};

const PRECISIONS: [AttentionPrecision; 2] = [AttentionPrecision::Fp8, AttentionPrecision::Bf16];

fn published() -> Value {
    let path = cuteafd_core::paths::placement_inputs_manifest().expect("published placement inputs path");
    serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
}

fn raw(manifest: &Value) -> RawManifest {
    RawManifest::from_manifest_bytes(&serde_json::to_vec(manifest).unwrap()).unwrap()
}

fn name(program: &Value) -> &str { program["name"].as_str().unwrap() }

/// The FP8 programs that read or write records, found by their page shape, not by the selection's list.
fn bases(published: &Value) -> Vec<Value> {
    let shape = format!("[pages,{}]", Fp8.nope_record_bytes() * 64);
    let bases: Vec<_> = published["programs"].as_array().unwrap().iter()
        .filter(|p| name(p).starts_with("glmf") && !name(p).ends_with("_bf16")
            && p["pointers"].as_array().unwrap().iter().any(|pointer| pointer["shape"] == shape.as_str()))
        .cloned().collect();
    assert_eq!(bases.len(), 24);
    bases
}

fn export(base: &str, record: MlaKvLayout) -> String {
    let tag = record.fp8_base_program_suffix(false);
    match base.rsplit_once("_m") {
        Some((stem, rows)) if rows.bytes().all(|b| b.is_ascii_digit()) => format!("{stem}{tag}_m{rows}"),
        _ => format!("{base}{tag}"),
    }
}

/// Constructed, not published: each published FP8 record program again for each other record, with
/// the exporter's name and record geometry. Each record has its own scratch, so a mix-up shows.
fn with_constructed_records(published: &Value) -> Value {
    let mut out = published.clone();
    for (index, record) in [Bf16, I8, I4].into_iter().enumerate() {
        let (bytes, extra) = (record.nope_record_bytes() as u64, (index as u64 + 1) << 40);
        for mut program in bases(published) {
            let gather = name(&program).contains("gather_kv");
            let edit = |value: &mut Value| {
                let geometry = &mut value["geometry"];
                if gather {
                    geometry["row_bytes"] = bytes.into();
                    geometry["page_rows"] = 64.into();
                    geometry["page_bytes"] = (bytes * 64).into();
                } else {
                    geometry["kv_cache"] = record.program_tag().into();
                    geometry["record_bytes"] = bytes.into();
                }
                // `get_mut`, because indexing a missing key would add it as null.
                for recipe in geometry.get_mut("attention_plan_scratch").and_then(Value::as_array_mut).into_iter().flatten() {
                    recipe["scratch"] = (recipe["scratch"].as_u64().unwrap() + extra).into();
                }
                for (_, scratch) in value.get_mut("scratch_bytes_at_capacity").and_then(Value::as_object_mut).into_iter().flatten() {
                    *scratch = (scratch.as_u64().unwrap() + extra).into();
                }
            };
            edit(&mut program);
            for plan in program.get_mut("card_plans").and_then(Value::as_array_mut).into_iter().flatten() { edit(plan); }
            program["name"] = export(name(&program), record).into();
            out["programs"].as_array_mut().unwrap().push(program);
        }
    }
    out
}

/// Removes the marker an FP8 launch of this family leaves in memory, checking it exactly.
fn without_marker(manifest: &Value, record: MlaKvLayout) -> Value {
    let mut manifest = manifest.clone();
    assert_eq!(manifest.as_object_mut().unwrap().shift_remove("selected_mla_record"),
        Some(json!({"family": "glm5_flash", "record": record.label()})));
    manifest
}

/// Compares whole manifests and, on a difference, reports the first one without printing them.
fn assert_same(new: &Value, old: &Value, case: &str) {
    if new == old { return; }
    let (a, b) = (new["programs"].as_array().unwrap(), old["programs"].as_array().unwrap());
    let first = a.iter().zip(b).find(|(a, b)| a != b);
    panic!("{case}: {} and {} programs; first difference: {first:#?}", a.len(), b.len());
}

fn only_flash(manifest: &Value) -> Value {
    let mut manifest = manifest.clone();
    manifest["programs"].as_array_mut().unwrap().retain(|p| name(p).starts_with("glmf"));
    manifest
}

/// Everything Flash's planner computes from a manifest's programs and scratch, for each core view
/// (which native groups replace fused programs).
fn charges(manifest: &Value, split: bool, wide: bool, sms: usize, plan: AttentionReductionPlan) -> Vec<String> {
    let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(3)).unwrap();
    let lookup = glmf_manifest_scratch(manifest);
    let mut out = vec![format!("{:?}", ProgramSet::from_manifest(manifest, &["glmf", "glmf2"]))];
    let mut sized = 0;
    for mask in 0..8 {
        let native = GlmfCoreScratch { kda: mask & 1 != 0, mla: mask & 2 != 0, ffn: mask & 4 != 0 };
        for options in [GlmfScratchOptions { split, ..Default::default() },
            GlmfScratchOptions { split, kda_w8: true, index_compact: true, ..Default::default() }] {
            for (rows, decode) in [(if wide { 128 } else { 64 }, true), (2752, false)] {
                let scratch = glmf_core_step_scratch(&lookup, &cfg, options, rows, decode, native);
                sized += usize::from(scratch.is_ok());
                out.push(format!("{scratch:?}"));
            }
        }
    }
    assert!(sized > 0, "no step could be sized, so the comparison would prove nothing");
    for cards in [&[sms][..], &[170, 188]] {
        out.push(format!("{:?}", manifest_context_for_cards(manifest, cfg.heads, cards, plan).map_err(|e| e.to_string())));
    }
    out
}

fn attention_plans() -> Vec<AttentionReductionPlan> {
    [(None, None), (Some(5), None), (Some(7), Some(1)), (None, Some(8)), (Some(5), Some(64))]
        .map(|(drafts, rows)| AttentionReductionPlan::new(64, drafts, rows).unwrap()).to_vec()
}

#[test]
fn flash_fp8_planning_matches_the_old_calls() {
    let published = published();
    for (label, whole) in [("published", published.clone()), ("with constructed records", with_constructed_records(&published))] {
        for (scope, manifest) in [("every family", whole.clone()), ("Flash programs", only_flash(&whole))] {
            let raw = raw(&manifest);
            for precision in PRECISIONS {
                let selected = launch_manifest(&raw, LaunchPrograms { family: "glm5_flash", record: Fp8, precision }).unwrap();
                let mut old_selected = manifest.clone();
                select_sparse_mla_manifest(&mut old_selected, precision);
                // The daemon's context path reads this one, with no card chosen.
                assert_same(&without_marker(selected.manifest(), Fp8), &old_selected, "before any card");
                for sms in [170u32, 188] {
                    for (gpus, wide) in [(1, false), (1, true), (2, false), (2, true)] {
                        let split = gpus == 2;
                        // The whole set takes one plan per card and layout; Flash's own programs take all of them.
                        let plans = if scope == "every family" { attention_plans()[1..2].to_vec() } else { attention_plans() };
                        for plan in plans {
                            let case = format!("{label}, {scope}, {precision}, {sms} SMs, {gpus} GPU, wide {wide}, {plan:?}");
                            let keep = |name: &str| recipe_program(name, wide, split);
                            let mut old = old_selected.clone();
                            select_card_plans(&mut old, sms).unwrap();
                            select_core_view_plans(&mut old, plan, keep).unwrap();
                            let new = selected.for_card(sms).unwrap().with_attention_plan(plan, keep).unwrap();
                            assert_same(&without_marker(new.manifest(), Fp8), &old, &case);
                            if scope == "Flash programs" {
                                assert_eq!(charges(new.manifest(), split, wide, sms as usize, plan),
                                    charges(&old, split, wide, sms as usize, plan), "{case}");
                                assert_eq!(charges(selected.manifest(), split, wide, sms as usize, plan),
                                    charges(&old_selected, split, wide, sms as usize, plan), "{case}");
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Families that share these functions and already choose precision before cards. Their FP8
/// launches leave no marker, so the whole manifest must match.
#[test]
fn other_families_fp8_planning_matches_the_old_calls() {
    let published = published();
    let plan = AttentionReductionPlan::new(64, Some(5), None).unwrap();
    for manifest in [published.clone(), with_constructed_records(&published)] {
        let raw = raw(&manifest);
        for (family, base, split) in [("glm5", "glm", "glm2"), ("mistral_large4", "ml4", "ml42")] {
            let keep = |name: &str| CoordinatorPrograms { family: base, split_family: Some(split) }.contains(name);
            for precision in PRECISIONS {
                let selected = launch_manifest(&raw, LaunchPrograms { family, record: Fp8, precision }).unwrap();
                for sms in [170, 188] {
                    let mut old = manifest.clone();
                    select_sparse_mla_manifest(&mut old, precision);
                    select_card_plans(&mut old, sms).unwrap();
                    let card = selected.for_card(sms).unwrap();
                    assert_same(card.manifest(), &old, &format!("{family} {precision} {sms}"));
                    select_core_view_plans(&mut old, plan, keep).unwrap();
                    assert_same(card.with_attention_plan(plan, keep).unwrap().manifest(), &old,
                        &format!("{family} {precision} {sms}, attention plan"));
                }
            }
        }
    }
}

/// A real launch's non-FP8 selection, on constructed entries: exactly that record's programs under
/// their normal names, each with its own scratch on each card.
#[test]
fn a_selected_record_takes_exactly_its_constructed_programs() {
    let published = published();
    let manifest = with_constructed_records(&published);
    let raw_manifest = raw(&manifest);
    let bases: Vec<String> = bases(&published).iter().map(|p| name(p).to_owned()).collect();
    for record in [Bf16, I8, I4] {
        // No published set has these records, so selecting one from it names its first missing export.
        let refused = launch_manifest(&raw(&published), LaunchPrograms { family: "glm5_flash", record,
            precision: AttentionPrecision::Fp8 }).unwrap_err().to_string();
        assert!(bases.iter().any(|base| refused.contains(&export(base, record))), "{refused}");
        let mut expected = manifest.clone();
        let all: Vec<_> = [Bf16, I8, I4].iter().flat_map(|r| bases.iter().map(|b| (export(b, *r), *r, b))).collect();
        expected["programs"].as_array_mut().unwrap().retain_mut(|program| {
            let old = name(program).to_owned();
            if let Some((_, r, base)) = all.iter().find(|(export, ..)| *export == old) {
                if *r != record { return false; }
                program["name"] = base.as_str().into();
                program["export_name"] = old.into();
                return true;
            }
            !bases.contains(&old) && !matches!(sparse_mla_precision_stem(&old), Some((_, AttentionPrecision::Bf16)))
        });
        for precision in PRECISIONS {
            let selected = launch_manifest(&raw_manifest, LaunchPrograms { family: "glm5_flash", record, precision }).unwrap();
            assert_same(&without_marker(selected.manifest(), record), &expected, &format!("{record} {precision}"));
            for sms in [170, 188] {
                for plan in attention_plans() {
                    let keep = |name: &str| recipe_program(name, true, true);
                    let mut old = expected.clone();
                    select_card_plans(&mut old, sms).unwrap();
                    select_core_view_plans(&mut old, plan, keep).unwrap();
                    let new = selected.for_card(sms).unwrap().with_attention_plan(plan, keep).unwrap();
                    assert_same(&without_marker(new.manifest(), record), &old, &format!("{record} {sms} {plan:?}"));
                }
            }
        }
    }
}
