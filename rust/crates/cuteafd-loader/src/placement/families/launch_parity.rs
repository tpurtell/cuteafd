//! The launch entry point against the call sequences it replaces, on the published programs. The
//! expected manifests always come from the old calls, never from the entry point's own output.
use super::glm5_flash::{manifest_context_for_cards, recipe_program};
use crate::families::glm5_flash::GlmNextConfig;
use crate::placement::inventory::ProgramSet;
use crate::serving_capacity::{glmf_core_step_scratch, glmf_manifest_scratch, GlmfCoreScratch, GlmfScratchOptions};
use cuteafd_core::attention::{select_sparse_mla_manifest, sparse_mla_precision_stem, AttentionPrecision};
use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, LaunchProgramsError, RawManifest, SelectedManifest};
use cuteafd_core::coordinator_programs::mla_record::select_mla_record_manifest;
use cuteafd_core::coordinator_programs::{fp8_base_record, select_card_plans, select_core_view_plans, AttentionReductionPlan,
    CoordinatorPrograms};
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

/// Constructed, not published: what the exporter writes for every record, except `entry` and
/// `object_sha256`, which need a real build (`generate.py`, beside it, says how it is made). Review
/// every change to it. The FP8 comparison below can't tell when only another record's rules change.
fn fixture() -> Vec<Value> {
    let fixture: Value = serde_json::from_str(include_str!("../../../tests/fixtures/glmf_record_programs/programs.json")).unwrap();
    fixture["programs"].as_array().unwrap().clone()
}

/// The fixture's non-FP8 programs, which no published set has.
fn constructed() -> Vec<Value> {
    fixture().into_iter().filter(|program| fp8_base_record(name(program)) != Fp8).collect()
}

fn with_constructed_records(published: &Value) -> Value {
    let mut out = published.clone();
    out["programs"].as_array_mut().unwrap().extend(constructed());
    out
}

#[test]
fn the_constructed_records_come_from_the_exporter_and_change_nothing_else() {
    let published = published();
    let without_built = |program: &Value| {
        let mut program = program.clone();
        let strip = |value: &mut Value| for key in ["entry", "object_sha256"] { value.as_object_mut().unwrap().shift_remove(key); };
        strip(&mut program);
        for plan in program.get_mut("card_plans").and_then(Value::as_array_mut).into_iter().flatten() { strip(plan); }
        (name(&program).to_owned(), program)
    };
    let fixture = fixture();
    let fp8: std::collections::BTreeMap<_, _> = fixture.iter().filter(|p| fp8_base_record(name(p)) == Fp8).map(without_built).collect();
    let expected: std::collections::BTreeMap<_, _> = bases(&published).iter().map(without_built).collect();
    assert!(fp8 == expected, "the published FP8 record programs changed, so this fixture may be out of date. Regenerate it \
        from the checkout's real path, then review every change:\n  checkout=\"$(pwd -P)\"; \
        fixture=rust/crates/cuteafd-loader/tests/fixtures/glmf_record_programs\n  \
        scripts/build/cuteafd-dev.sh cpu -- python3 -B \"$checkout/$fixture/generate.py\" \"$checkout\" \
        | sed -n '/^{{/,$p' > \"$fixture/programs.json\"");
    let names: std::collections::BTreeSet<_> = constructed().iter().map(|p| name(p).to_owned()).collect();
    let exports: std::collections::BTreeSet<_> = [Bf16, I8, I4].iter()
        .flat_map(|record| expected.keys().map(|base| export(base, *record))).collect();
    assert_eq!((names.len(), &names), (72, &exports));
    // Only a decode reader has card plans, and adding the programs changes no key anywhere else.
    for program in constructed() {
        assert_eq!(program.get("card_plans").is_some(), name(&program).contains("_sparse_mla_decode_"), "{}", name(&program));
    }
    let combined = with_constructed_records(&published);
    let mut rest = combined.clone();
    let count = published["programs"].as_array().unwrap().len();
    let added = rest["programs"].as_array_mut().unwrap().split_off(count);
    assert!(rest == published && added == constructed());
    assert_eq!(serde_json::to_string(&rest).unwrap(), serde_json::to_string(&published).unwrap());
}

type Planned = Result<Value, String>;

/// The old calls: precision, then cards, then the attention plan.
fn old_calls(manifest: &Value, precision: AttentionPrecision, sms: u32, plan: AttentionReductionPlan,
    keep: impl Fn(&str) -> bool) -> Planned {
    let mut old = manifest.clone();
    select_sparse_mla_manifest(&mut old, precision);
    cards_and_plan(old, sms, plan, keep)
}

fn cards_and_plan(mut manifest: Value, sms: u32, plan: AttentionReductionPlan, keep: impl Fn(&str) -> bool) -> Planned {
    select_card_plans(&mut manifest, sms).map_err(|error| format!("{error:?}"))?;
    select_core_view_plans(&mut manifest, plan, keep).map_err(|error| format!("{error:?}"))?;
    Ok(manifest)
}

/// The entry point's result. An error keeps its type and fields, so it must match the old one exactly.
fn new_calls(selected: &SelectedManifest, sms: u32, plan: AttentionReductionPlan, keep: impl Fn(&str) -> bool) -> Planned {
    let error = |error| match error {
        LaunchProgramsError::CardPlan(error) => format!("{error:?}"),
        LaunchProgramsError::AttentionPlan(error) => format!("{error:?}"),
        other => format!("{other:?}"),
    };
    Ok(selected.for_card(sms).map_err(error)?.with_attention_plan(plan, keep).map_err(error)?.manifest().clone())
}

/// Both must succeed with the same manifest (None), or fail with the same error, which it returns.
/// Anything else is an `Err`.
fn same_result(new: Planned, old: Planned, marker: Option<MlaKvLayout>) -> Result<Option<String>, String> {
    match (new, old) {
        (Ok(new), Ok(old)) => {
            let new = match marker { Some(record) => take_marker(&new, record)?, None => new };
            difference(&new, &old).map_or(Ok(None), |difference| Err(format!("old and new differ: {difference}")))
        }
        (Err(new), Err(old)) if new == old => Ok(Some(new)),
        (new, old) => Err(format!("old and new differ: new {:?}, old {:?}", new.map(|_| "accepted"), old.map(|_| "accepted"))),
    }
}

fn assert_same_result(new: Planned, old: Planned, marker: Option<MlaKvLayout>, case: &str) -> Option<String> {
    same_result(new, old, marker).unwrap_or_else(|error| panic!("{case}: {error}"))
}

/// `manifest` with `entry`'s card plans replaced by `value`.
fn with_card_plans(manifest: &Value, entry: &str, value: &Value) -> Value {
    let mut manifest = manifest.clone();
    let program = manifest["programs"].as_array_mut().unwrap().iter_mut().find(|p| name(p) == entry);
    program.unwrap_or_else(|| panic!("no program {entry}")).as_object_mut().unwrap().insert("card_plans".into(), value.clone());
    manifest
}

/// Runs an FP8 launch both ways and checks that they agree, and that the error names `expected` (None: both accept it).
fn check_fp8(raw: &RawManifest, broken: &Value, family: &str, precision: AttentionPrecision, sms: u32,
    plan: AttentionReductionPlan, expected: Option<&str>) -> Result<(), String> {
    let keep = |name: &str| recipe_program(name, true, true);
    let selected = launch_manifest(raw, LaunchPrograms { family, record: Fp8, precision }).map_err(|e| format!("selection: {e}"))?;
    let error = same_result(new_calls(&selected, sms, plan, keep), old_calls(broken, precision, sms, plan, keep),
        (family == "glm5_flash").then_some(Fp8))?;
    check_error(error, expected)
}

fn check_error(error: Option<String>, expected: Option<&str>) -> Result<(), String> {
    let expected = expected.map(|name| format!("CardPlanError {{ name: {name:?} }}"));
    if error == expected { Ok(()) } else { Err(format!("both gave {error:?}, expected {expected:?}")) }
}

/// Removes the marker a launch of this family leaves in memory, checking it exactly.
fn take_marker(manifest: &Value, record: MlaKvLayout) -> Result<Value, String> {
    let mut manifest = manifest.clone();
    let marker = manifest.as_object_mut().unwrap().shift_remove("selected_mla_record");
    if marker == Some(json!({"family": "glm5_flash", "record": record.label()})) { Ok(manifest) }
    else { Err(format!("wrong marker {marker:?}")) }
}

fn without_marker(manifest: &Value, record: MlaKvLayout) -> Value { take_marker(manifest, record).unwrap() }

/// The first difference between two whole manifests, without printing them.
fn difference(new: &Value, old: &Value) -> Option<String> {
    if new == old { return None; }
    let (a, b) = (new["programs"].as_array().unwrap(), old["programs"].as_array().unwrap());
    let first = a.iter().zip(b).find(|(a, b)| a != b);
    Some(format!("{} and {} programs; first difference: {first:#?}", a.len(), b.len()))
}

fn assert_same(new: &Value, old: &Value, case: &str) {
    if let Some(difference) = difference(new, old) { panic!("{case}: {difference}"); }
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
                            let old = old_calls(&manifest, precision, sms, plan, keep);
                            let new = new_calls(&selected, sms, plan, keep);
                            assert_eq!(assert_same_result(new.clone(), old.clone(), Some(Fp8), &case), None, "{case}");
                            if scope == "Flash programs" {
                                let (new, old) = (new.unwrap(), old.unwrap());
                                assert_eq!(charges(&new, split, wide, sms as usize, plan),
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
                    let case = format!("{family} {precision} {sms}");
                    // With no program kept, the attention plan changes nothing, so this compares the cards alone.
                    for (step, keep) in [("cards", &(|_: &str| false) as &dyn Fn(&str) -> bool), ("attention plan", &keep as &dyn Fn(&str) -> bool)] {
                        let result = assert_same_result(new_calls(&selected, sms, plan, keep),
                            old_calls(&manifest, precision, sms, plan, keep), None, &case);
                        assert_eq!(result, None, "{case}, {step}");
                    }
                }
            }
        }
    }
}

/// A real launch's non-FP8 selection, on constructed entries: exactly that record's programs under
/// their normal names, on each card.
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
                    let case = format!("{record} {sms} {plan:?}");
                    let result = assert_same_result(new_calls(&selected, sms, plan, keep),
                        cards_and_plan(expected.clone(), sms, plan, keep), Some(record), &case);
                    assert_eq!(result, None, "{case}");
                }
            }
        }
    }
}

/// Card selection reads every entry that has `card_plans`, whatever its family or record. The entry
/// point must accept and refuse the same manifests as the old calls, naming the same entry. This
/// keeps the two alike; it doesn't say that one entry should stop another family. Every case runs,
/// and all failures are reported together. These predictions follow precision selection's own rule;
/// the next test's results are written by hand.
#[test]
fn bad_card_plans_are_accepted_or_refused_exactly_as_before() {
    let published = published();
    let manifest = with_constructed_records(&published);
    let plan = AttentionReductionPlan::new(64, Some(5), None).unwrap();
    let keep = |name: &str| recipe_program(name, true, true);
    let names: std::collections::BTreeSet<_> = manifest["programs"].as_array().unwrap().iter().map(name).collect();
    let (reader, i8_reader, i8_producer) = ("glmf_sparse_mla_decode_m64", "glmf_sparse_mla_decode_kvi8_m64", "glmf_mla_producer_kvi8_m64");
    let (mut cases, mut refused, mut failures) = (0, 0, Vec::new());
    for entry in [reader, "glmf_sparse_mla_decode_m64_bf16", i8_reader, i8_producer, "ml4_sparse_mla_decode_m64",
        "ml4_sparse_mla_decode_m64_bf16", "ml4_draft_producer_m64"] {
        let program = manifest["programs"].as_array().unwrap().iter().find(|p| name(p) == entry).unwrap();
        let mut bad = vec![Value::Null, json!("not a list"), json!({}), json!([])];
        bad.extend(program.get("card_plans").and_then(Value::as_array).map(|plans| json!([plans[0]])));
        for value in bad {
            let broken = with_card_plans(&manifest, entry, &value);
            let raw = raw(&broken);
            for sms in [170, 188] {
                for family in ["glm5_flash", "glm5", "mistral_large4"] {
                    for precision in PRECISIONS {
                        // Before cards are chosen, precision keeps one reader of each pair, in every family. A BF16
                        // reader that is kept takes the normal name, and one without a pair is never dropped.
                        let expected = match (entry.strip_suffix("_bf16"), precision) {
                            (Some(_), AttentionPrecision::Fp8) => None,
                            (Some(normal), AttentionPrecision::Bf16) => Some(normal),
                            (None, AttentionPrecision::Bf16) if names.contains(format!("{entry}_bf16").as_str()) => None,
                            (None, _) => Some(entry),
                        };
                        (cases, refused) = (cases + 1, refused + usize::from(expected.is_some()));
                        if let Err(error) = check_fp8(&raw, &broken, family, precision, sms, plan, expected) {
                            failures.push(format!("{entry} = {value}, {family} FP8, {precision}, {sms} SMs: {error}"));
                        }
                    }
                }
                // An i8 launch. There is no old one, so the same steps called by hand are the expected result.
                let expected = match entry {
                    e if e == i8_reader => Some(reader),
                    e if e == i8_producer => Some("glmf_mla_producer_m64"),
                    // Record selection removed this reader, and every family's `_bf16` reader, before cards were chosen.
                    e if e == reader || e.ends_with("_bf16") => None,
                    e => Some(e),
                };
                let check = || {
                    let selected = launch_manifest(&raw, LaunchPrograms { family: "glm5_flash", record: I8,
                        precision: AttentionPrecision::Fp8 }).map_err(|e| format!("selection: {e}"))?;
                    let mut by_hand = broken.clone();
                    select_mla_record_manifest(&mut by_hand, "glm5_flash", I8).map_err(|e| format!("selection by hand: {e}"))?;
                    let error = same_result(new_calls(&selected, sms, plan, keep), cards_and_plan(by_hand, sms, plan, keep), None)?;
                    check_error(error, expected)
                };
                (cases, refused) = (cases + 1, refused + usize::from(expected.is_some()));
                if let Err(error) = check() { failures.push(format!("{entry} = {value}, i8, {sms} SMs: {error}")); }
            }
        }
    }
    assert!(refused > 0 && refused < cases, "{refused} of {cases} cases are refused");
    assert!(failures.is_empty(), "{} of {cases} cases failed:\n{}", failures.len(), failures.join("\n"));
}

/// Named entries, each with the result written by hand. Nothing here uses precision selection's
/// rule, so a wrong rule can't agree with itself. The old and new calls must also give the same
/// result. The result doesn't depend on the family being launched.
#[test]
fn named_bad_card_plans_give_the_results_written_here() {
    const FP8: AttentionPrecision = AttentionPrecision::Fp8;
    const BF16: AttentionPrecision = AttentionPrecision::Bf16;
    #[rustfmt::skip]
    const CASES: [(&str, &str, AttentionPrecision, Option<&str>); 22] = [
        // BF16 removes an FP8 reader that has a `_bf16` version, so its bad plans are never read.
        ("removed by BF16", "glmf_sparse_mla_decode_m64", BF16, None),
        ("removed by BF16", "ml4_sparse_mla_decode_m64", BF16, None),
        // BF16 keeps the `_bf16` reader, under the normal name, and refuses its bad plans.
        ("kept by BF16", "glmf_sparse_mla_decode_m64_bf16", BF16, Some("glmf_sparse_mla_decode_m64")),
        ("kept by BF16", "ml4_sparse_mla_decode_m64_bf16", BF16, Some("ml4_sparse_mla_decode_m64")),
        // FP8 removes the `_bf16` reader.
        ("removed by FP8", "glmf_sparse_mla_decode_m64_bf16", FP8, None),
        ("removed by FP8", "ml4_sparse_mla_decode_m64_bf16", FP8, None),
        // FP8 keeps the FP8 reader: one for each program family that publishes card plans, and Flash's wide one.
        ("kept by FP8", "glmf_sparse_mla_decode_m64", FP8, Some("glmf_sparse_mla_decode_m64")),
        ("kept by FP8", "glmf_sparse_mla_decode_m128", FP8, Some("glmf_sparse_mla_decode_m128")),
        ("kept by FP8", "glmf2_sparse_mla_decode_m64", FP8, Some("glmf2_sparse_mla_decode_m64")),
        ("kept by FP8", "glm_sparse_mla_decode_m64", FP8, Some("glm_sparse_mla_decode_m64")),
        ("kept by FP8", "glm2_sparse_mla_decode_m64", FP8, Some("glm2_sparse_mla_decode_m64")),
        ("kept by FP8", "ml4_sparse_mla_decode_m64", FP8, Some("ml4_sparse_mla_decode_m64")),
        ("kept by FP8", "ml42_sparse_mla_decode_m64", FP8, Some("ml42_sparse_mla_decode_m64")),
        ("kept by FP8", "dsv4f_sparse_mla_decode_win_m64", FP8, Some("dsv4f_sparse_mla_decode_win_m64")),
        ("kept by FP8", "dsv4f2_sparse_mla_decode_win_m64", FP8, Some("dsv4f2_sparse_mla_decode_win_m64")),
        ("kept by FP8", "dsv4p_sparse_mla_decode_win_m64", FP8, Some("dsv4p_sparse_mla_decode_win_m64")),
        ("kept by FP8", "dsv4p2_sparse_mla_decode_win_m64", FP8, Some("dsv4p2_sparse_mla_decode_win_m64")),
        // Neither precision removes a program that isn't a sparse reader, or an unselected record's reader.
        ("unrelated", "glmf_mla_producer_m64", FP8, Some("glmf_mla_producer_m64")),
        ("unrelated", "glmf_mla_producer_m64", BF16, Some("glmf_mla_producer_m64")),
        ("unrelated", "ml4_draft_producer_m64", FP8, Some("ml4_draft_producer_m64")),
        ("unrelated", "ml4_draft_producer_m64", BF16, Some("ml4_draft_producer_m64")),
        ("unrelated", "glmf_sparse_mla_decode_kvi8_m64", BF16, Some("glmf_sparse_mla_decode_kvi8_m64")),
    ];
    let manifest = with_constructed_records(&published());
    let plan = AttentionReductionPlan::new(64, Some(5), None).unwrap();
    let (mut checked, mut failures) = (0, Vec::new());
    for (group, entry, precision, expected) in CASES {
        for value in [Value::Null, json!("not a list")] {
            let broken = with_card_plans(&manifest, entry, &value);
            let raw = raw(&broken);
            for family in ["glm5_flash", "mistral_large4"] {
                for sms in [170, 188] {
                    checked += 1;
                    if let Err(error) = check_fp8(&raw, &broken, family, precision, sms, plan, expected) {
                        failures.push(format!("{group}: {entry} = {value}, {family} FP8, {precision}, {sms} SMs: {error}"));
                    }
                }
            }
        }
    }
    assert_eq!(checked, 22 * 2 * 2 * 2);
    assert!(failures.is_empty(), "{} of {checked} cases failed:\n{}", failures.len(), failures.join("\n"));
}
