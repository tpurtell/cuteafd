//! The launch entry point against the call sequences it replaces, on the published programs. The
//! expected manifests always come from the old calls, never from the entry point's own output.
use super::glm5_flash::{manifest_context_for_cards, recipe_program};
use crate::families::glm5_flash::GlmNextConfig;
use crate::placement::inventory::ProgramSet;
use crate::serving_capacity::{glmf_core_step_scratch, glmf_manifest_scratch, GlmfCoreScratch, GlmfMissingProgram, GlmfScratch,
    GlmfScratchOptions};
use cuteafd_core::attention::{select_sparse_mla_manifest, AttentionPrecision};
use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, LaunchProgramsError, RawManifest, SelectedManifest};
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
    let (fixture, lock) = fixture_and_lock();
    check_revision(&fixture, &lock).unwrap();
    fixture["programs"].as_array().unwrap().clone()
}

fn fixture_and_lock() -> (Value, Value) {
    (serde_json::from_str(include_str!("../../../tests/fixtures/glmf_record_programs/programs.json")).unwrap(),
        serde_json::from_str(include_str!(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../third_party/sparkinfer.lock.json"))).unwrap())
}

/// The fixture must come from the pinned exporter. Two missing revisions don't match.
fn check_revision(fixture: &Value, lock: &Value) -> Result<(), String> {
    let (made, pinned) = (&fixture["sparkinfer_revision"], &lock["revision"]);
    if made.as_str().is_some_and(|made| made.len() == 40) && made == pinned { return Ok(()); }
    Err(format!("the fixture was made at {made}, but SparkInfer is pinned to {pinned}: regenerate and review it"))
}

/// The fixture's non-FP8 programs.
fn constructed() -> Vec<Value> {
    fixture().into_iter().filter(|program| fp8_base_record(name(program)) != Fp8).collect()
}

/// `program` without what needs a real build, in its card plans too, with its name.
fn without_built(program: &Value) -> (String, Value) {
    let mut program = program.clone();
    let strip = |value: &mut Value| for key in ["entry", "object_sha256"] { value.as_object_mut().unwrap().shift_remove(key); };
    strip(&mut program);
    for plan in program.get_mut("card_plans").and_then(Value::as_array_mut).into_iter().flatten() { strip(plan); }
    (name(&program).to_owned(), program)
}

/// Adds only the constructed programs that `published` lacks. One that is in both must be the same,
/// except for what needs a real build, and the published one is kept.
fn add_constructed_records(published: &Value) -> Result<Value, String> {
    let mut out = published.clone();
    for program in constructed() {
        match published["programs"].as_array().unwrap().iter().find(|p| name(p) == name(&program)) {
            None => out["programs"].as_array_mut().unwrap().push(program),
            Some(own) if without_built(own) == without_built(&program) => {}
            Some(_) => return Err(format!("the published {} isn't what the fixture has", name(&program))),
        }
    }
    Ok(out)
}

fn with_constructed_records(published: &Value) -> Value { add_constructed_records(published).unwrap() }

/// `manifest` without the other records' programs. It finds them by the names made from `bases`,
/// not by the rule that decides which programs an FP8 launch is charged for.
fn fp8_only(manifest: &Value) -> Value {
    let others: std::collections::BTreeSet<_> = bases(manifest).iter()
        .flat_map(|base| [Bf16, I8, I4].map(|record| export(name(base), record))).collect();
    let mut out = manifest.clone();
    out["programs"].as_array_mut().unwrap().retain(|p| !others.contains(name(p)));
    out
}

#[test]
fn the_constructed_records_come_from_the_exporter_and_change_nothing_else() {
    // Whatever records the installed set has, this starts from its FP8 ones. The next test covers sets with more.
    let published = fp8_only(&published());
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

#[test]
fn the_fixture_must_come_from_the_pinned_sparkinfer() {
    let (fixture, lock) = fixture_and_lock();
    assert_eq!(check_revision(&fixture, &lock), Ok(()));
    let null = Value::Null;
    for (made, pinned) in [(json!("0000000000000000000000000000000000000000"), lock["revision"].clone()),
        (fixture["sparkinfer_revision"].clone(), json!("0000000000000000000000000000000000000000")),
        (null.clone(), lock["revision"].clone()), (null.clone(), null), (json!("short"), json!("short"))] {
        let result = check_revision(&json!({"sparkinfer_revision": made}), &json!({"revision": pinned}));
        assert!(result.is_err(), "fixture {made}, pin {pinned} was accepted");
    }
}

/// Sets with none, some or all of the other records. A real set with them can be tested only after
/// one is published, so these are constructed.
#[test]
fn constructed_records_are_added_only_where_a_set_lacks_them() {
    let fp8 = fp8_only(&published());
    let count = |manifest: &Value| manifest["programs"].as_array().unwrap().len();
    let mixed = with_constructed_records(&fp8);
    assert_eq!(count(&mixed), count(&fp8) + 72);
    assert!(fp8_only(&mixed) == fp8);
    // As if i8 had been published: each program also has what a real build adds.
    let mut some = fp8.clone();
    for mut program in constructed().into_iter().filter(|p| fp8_base_record(name(p)) == I8) {
        program["entry"] = json!("built");
        program["object_sha256"] = json!("built");
        some["programs"].as_array_mut().unwrap().push(program);
    }
    assert_eq!(count(&some), count(&fp8) + 24);
    let filled = with_constructed_records(&some);
    let names: std::collections::BTreeSet<_> = filled["programs"].as_array().unwrap().iter().map(name).collect();
    assert_eq!((count(&filled), names.len()), (count(&fp8) + 72, count(&fp8) + 72), "each program is there once");
    assert!(filled["programs"].as_array().unwrap()[..count(&some)] == some["programs"].as_array().unwrap()[..], "the published ones are kept");
    assert!(add_constructed_records(&filled) == Ok(filled.clone()), "nothing is added to a set that has them all");
    launch_manifest(&raw(&filled), LaunchPrograms { family: "glm5_flash", record: I8, precision: AttentionPrecision::Fp8 }).unwrap();
    // The same name with different contents is refused, not added or replaced.
    let at = some["programs"].as_array().unwrap().iter().position(|p| name(p) == "glmf_mla_producer_kvi8_m64").unwrap();
    some["programs"][at]["capacity_rows"] = json!(1);
    assert_eq!(add_constructed_records(&some).unwrap_err(), "the published glmf_mla_producer_kvi8_m64 isn't what the fixture has");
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
            let new = match marker { Some(record) => take_marker(new, record)?, None => new };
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

/// The programs whose attention plan a launch of `family` selects.
fn family_keeps(family: &str, name: &str) -> bool {
    let programs = |family, split| CoordinatorPrograms { family, split_family: Some(split) }.contains(name);
    match family {
        "glm5_flash" => recipe_program(name, true, true),
        "glm5" => programs("glm", "glm2"),
        "mistral_large4" => programs("ml4", "ml42"),
        other => panic!("no filter for {other}"),
    }
}

/// Runs an FP8 launch both ways, right after its cards, and checks that they agree and that the error
/// names `expected`. None: both accept the cards, and then this family's own attention plan.
fn check_fp8(raw: &RawManifest, broken: &Value, family: &str, precision: AttentionPrecision, sms: u32,
    plan: AttentionReductionPlan, expected: Option<&str>) -> Result<(), String> {
    let selected = launch_manifest(raw, LaunchPrograms { family, record: Fp8, precision }).map_err(|e| format!("selection: {e}"))?;
    let run = |keep: &dyn Fn(&str) -> bool| same_result(new_calls(&selected, sms, plan, keep),
        old_calls(broken, precision, sms, plan, keep), (family == "glm5_flash").then_some(Fp8));
    // With no program kept, the attention plan changes nothing, so this compares the cards alone.
    check_error(run(&|_| false).map_err(|e| format!("cards: {e}"))?, expected)?;
    if expected.is_some() { return Ok(()); }
    check_error(run(&|name| family_keeps(family, name)).map_err(|e| format!("attention plan: {e}"))?, None)
}

fn check_error(error: Option<String>, expected: Option<&str>) -> Result<(), String> {
    let expected = expected.map(|name| format!("CardPlanError {{ name: {name:?} }}"));
    if error == expected { Ok(()) } else { Err(format!("both gave {error:?}, expected {expected:?}")) }
}

/// Removes the marker a launch of this family leaves in memory, checking it exactly.
fn take_marker(mut manifest: Value, record: MlaKvLayout) -> Result<Value, String> {
    let marker = manifest.as_object_mut().unwrap().shift_remove("selected_mla_record");
    if marker == Some(json!({"family": "glm5_flash", "record": record.label()})) { Ok(manifest) }
    else { Err(format!("wrong marker {marker:?}")) }
}

fn without_marker(manifest: &Value, record: MlaKvLayout) -> Value { take_marker(manifest.clone(), record).unwrap() }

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

/// One step: the native groups that replace fused programs (KDA 1, MLA 2, FFN 4), whether it uses the
/// W8 KDA and compact-index options, and whether it's a decode step.
type Step = (u8, bool, bool);

/// Every step of one layout: 8 sets of native groups, with and without the options, for both routes.
fn steps(manifest: &Value, split: bool, wide: bool) -> Vec<(Step, Result<GlmfScratch, GlmfMissingProgram>)> {
    let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(3)).unwrap();
    let lookup = glmf_manifest_scratch(manifest);
    let mut out = Vec::new();
    for mask in 0..8u8 {
        let native = GlmfCoreScratch { kda: mask & 1 != 0, mla: mask & 2 != 0, ffn: mask & 4 != 0 };
        for optional in [false, true] {
            let options = GlmfScratchOptions { split, kda_w8: optional, index_compact: optional, ..Default::default() };
            for (rows, decode) in [(if wide { 128 } else { 64 }, true), (2752, false)] {
                out.push(((mask, optional, decode), glmf_core_step_scratch(&lookup, &cfg, options, rows, decode, native)));
            }
        }
    }
    out
}

/// Everything Flash's planner computes from a manifest's programs and scratch, for each core view
/// (which native groups replace fused programs). The published set has every export these steps
/// need, so every step must be sized: 16 decode and 16 prefill.
fn charges(manifest: &Value, split: bool, wide: bool, sms: usize, plan: AttentionReductionPlan) -> Vec<String> {
    let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(3)).unwrap();
    let mut out = vec![format!("{:?}", ProgramSet::from_manifest(manifest, &["glmf", "glmf2"]))];
    let steps = steps(manifest, split, wide);
    let sized = [true, false].map(|route| steps.iter().filter(|((_, _, decode), step)| *decode == route && step.is_ok()).count());
    assert_eq!(sized, [16, 16], "decode and prefill steps sized, split {split}, wide {wide}");
    out.extend(steps.iter().map(|(_, scratch)| format!("{scratch:?}")));
    for cards in [&[sms][..], &[170, 188]] {
        out.push(format!("{:?}", manifest_context_for_cards(manifest, cfg.heads, cards, plan).map_err(|e| e.to_string())));
    }
    out
}

fn attention_plans() -> Vec<AttentionReductionPlan> {
    [(None, None), (Some(5), None), (Some(7), Some(1)), (None, Some(8)), (Some(5), Some(64))]
        .map(|(drafts, rows)| AttentionReductionPlan::new(64, drafts, rows).unwrap()).to_vec()
}

/// Which steps fail when one export is missing, written from the exports each step needs. Every step
/// that isn't listed must be sized. A wide decode step needs the 64-row exports and the 128-row ones,
/// and a native group replaces its own fused exports. The second GPU's exports are optional.
#[test]
fn a_missing_export_fails_only_the_steps_that_need_it() {
    const ALL: &[u8] = &[0, 1, 2, 3, 4, 5, 6, 7];
    const NO_KDA: &[u8] = &[0, 2, 4, 6];
    const NO_MLA: &[u8] = &[0, 1, 4, 5];
    const NO_FFN: &[u8] = &[0, 1, 2, 3];
    /// The missing export, then the failing steps: wide layout, options, decode route and native groups.
    type Case = (&'static str, &'static [(bool, bool, bool, &'static [u8])]);
    #[rustfmt::skip]
    const CASES: [Case; 10] = [
        ("", &[]),
        // Only wide decode reads the 128-row top-k. Both options need it.
        ("glmf_index_topk_decode_m128", &[(true, false, true, ALL), (true, true, true, ALL)]),
        // Every prefill step reads its own top-k.
        ("glmf_index_topk_prefill_m4096", &[(false, false, false, ALL), (false, true, false, ALL), (true, false, false, ALL), (true, true, false, ALL)]),
        // Every decode step starts with the 64-row reader, even a wide one.
        ("glmf_sparse_mla_decode_m64", &[(false, false, true, ALL), (false, true, true, ALL), (true, false, true, ALL), (true, true, true, ALL)]),
        // The plain KDA exports run only without the W8 option and without native KDA.
        ("glmf_kda_m64", &[(false, false, true, NO_KDA), (true, false, true, NO_KDA)]),
        ("glmf_kda_w8_m4096", &[(false, true, false, NO_KDA), (true, true, false, NO_KDA)]),
        ("glmf_mla_producer_m128", &[(true, false, true, NO_MLA), (true, true, true, NO_MLA)]),
        ("glmf_ffn_i2048_m4096", &[(false, false, false, NO_FFN), (false, true, false, NO_FFN), (true, false, false, NO_FFN), (true, true, false, NO_FFN)]),
        // Only the compact index option reads this one.
        ("glmf_index_producer_c_m64", &[(false, true, true, ALL), (true, true, true, ALL)]),
        ("glmf2_mla_producer_m64", &[]),
    ];
    let flash = only_flash(&published());
    let (mut checked, mut failures) = (0, Vec::new());
    for (missing, fails) in CASES {
        let mut manifest = flash.clone();
        manifest["programs"].as_array_mut().unwrap().retain(|p| name(p) != missing);
        let removed = flash["programs"].as_array().unwrap().len() - manifest["programs"].as_array().unwrap().len();
        assert_eq!(removed, usize::from(!missing.is_empty()), "{missing}");
        for (split, wide) in [(false, false), (false, true), (true, false), (true, true)] {
            for ((mask, optional, decode), found) in steps(&manifest, split, wide) {
                checked += 1;
                let fail = fails.iter().any(|(w, o, d, masks)| (*w, *o, *d) == (wide, optional, decode) && masks.contains(&mask));
                let found = found.map(|_| ()).map_err(|error| error.0);
                if found != (if fail { Err(missing.to_owned()) } else { Ok(()) }) {
                    failures.push(format!("without {missing:?}: wide {wide}, split {split}, options {optional}, decode {decode}, groups {mask}: {found:?}"));
                }
            }
        }
    }
    assert_eq!(checked, 10 * 4 * 32);
    assert!(failures.is_empty(), "{} of {checked} steps are wrong:\n{}", failures.len(), failures.join("\n"));
}

#[test]
fn flash_fp8_planning_matches_the_old_calls() {
    let published = published();
    // What an FP8 launch is charged without any other record's programs in the set.
    let alone = only_flash(&fp8_only(&published));
    for (label, whole) in [("published", published.clone()), ("with constructed records", with_constructed_records(&published))] {
        for (scope, manifest) in [("every family", whole.clone()), ("Flash programs", only_flash(&whole))] {
            let raw = raw(&manifest);
            for precision in PRECISIONS {
                let selected = launch_manifest(&raw, LaunchPrograms { family: "glm5_flash", record: Fp8, precision }).unwrap();
                let mut old_selected = manifest.clone();
                select_sparse_mla_manifest(&mut old_selected, precision);
                // The daemon's context path reads this one, with no card chosen.
                assert_same(&without_marker(selected.manifest(), Fp8), &old_selected, "before any card");
                let mut alone_selected = alone.clone();
                select_sparse_mla_manifest(&mut alone_selected, precision);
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
                            if scope == "Flash programs" {
                                let charges = |manifest: &Value| charges(manifest, split, wide, sms as usize, plan);
                                let [new, old] = [("new", &new), ("old", &old)]
                                    .map(|(which, result)| result.as_ref().unwrap_or_else(|error| panic!("{case}: {which}: {error}")));
                                let expected = charges(&old_calls(&alone, precision, sms, plan, keep).unwrap());
                                assert!(charges(new) == expected, "{case}: the new calls don't charge what FP8 alone does");
                                assert!(charges(old) == expected, "{case}: the old calls don't charge what FP8 alone does");
                                let expected = charges(&alone_selected);
                                assert!(charges(selected.manifest()) == expected, "{case}: before any card, new charges");
                                assert!(charges(&old_selected) == expected, "{case}: before any card, old charges");
                            }
                            // Moves both manifests, instead of copying the whole set again for each case.
                            assert_eq!(assert_same_result(new, old, Some(Fp8), &case), None, "{case}");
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
                    // GLM 5.3 and Mistral Large 4 can hash this JSON, so its key order must match too.
                    let mut old = manifest.clone();
                    select_sparse_mla_manifest(&mut old, precision);
                    select_card_plans(&mut old, sms).unwrap();
                    assert!(serde_json::to_string(selected.for_card(sms).unwrap().manifest()).unwrap() == serde_json::to_string(&old).unwrap(),
                        "{case}: the JSON differs after cards");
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

/// The exact JSON after precision and cards, written by hand. The old and new calls share card
/// selection, so comparing them with each other can't show that it changed the key order.
#[test]
fn card_selection_keeps_every_key_in_its_place() {
    const RAW: &str = r#"{"schema":3,"programs":[{"zeta":1,"name":"NAME","geometry":{"b":0,"a":0},"scratch_bytes_at_capacity":{"scratch":1},"card_plans":[{"sm_count":170,"geometry":{"z":170,"a":1},"scratch_bytes_at_capacity":{"scratch":17}},{"sm_count":188,"geometry":{"y":188,"a":2},"scratch_bytes_at_capacity":{"scratch":18}}],"alpha":2}],"families":{}}"#;
    const CARD_170: &str = r#"{"schema":3,"programs":[{"zeta":1,"name":"NAME","geometry":{"z":170,"a":1},"scratch_bytes_at_capacity":{"scratch":17},"card_plans":[{"sm_count":170,"geometry":{"z":170,"a":1},"scratch_bytes_at_capacity":{"scratch":17}},{"sm_count":188,"geometry":{"y":188,"a":2},"scratch_bytes_at_capacity":{"scratch":18}}],"alpha":2}],"families":{}}"#;
    const CARD_188: &str = r#"{"schema":3,"programs":[{"zeta":1,"name":"NAME","geometry":{"y":188,"a":2},"scratch_bytes_at_capacity":{"scratch":18},"card_plans":[{"sm_count":170,"geometry":{"z":170,"a":1},"scratch_bytes_at_capacity":{"scratch":17}},{"sm_count":188,"geometry":{"y":188,"a":2},"scratch_bytes_at_capacity":{"scratch":18}}],"alpha":2}],"families":{}}"#;
    for (family, name) in [("glm5", "glm_sparse_mla_decode_m64"), ("mistral_large4", "ml4_sparse_mla_decode_m64")] {
        let text = RAW.replace("NAME", name);
        let raw = RawManifest::from_manifest_bytes(text.as_bytes()).unwrap();
        for precision in PRECISIONS {
            let selected = launch_manifest(&raw, LaunchPrograms { family, record: Fp8, precision }).unwrap();
            assert_eq!(serde_json::to_string(selected.manifest()).unwrap(), text, "{family} {precision}, before any card");
            for (sms, expected) in [(170, CARD_170), (188, CARD_188)] {
                let mut old: Value = serde_json::from_str(&text).unwrap();
                select_sparse_mla_manifest(&mut old, precision);
                select_card_plans(&mut old, sms).unwrap();
                let expected = expected.replace("NAME", name);
                assert_eq!(serde_json::to_string(selected.for_card(sms).unwrap().manifest()).unwrap(), expected, "{family} {precision} {sms}, new");
                assert_eq!(serde_json::to_string(&old).unwrap(), expected, "{family} {precision} {sms}, old");
            }
        }
    }
}

/// Whether the exporter says this is a BF16 reader, instead of using the name rule that selection uses.
fn alternate(program: &Value) -> bool { program["params"]["attention_precision"] == "bf16" }

/// What selecting `record` must leave, without core's selection code or its in-memory marker.
fn selected_by_hand(manifest: &Value, record: MlaKvLayout) -> Value {
    let bases: Vec<String> = bases(manifest).iter().map(|p| name(p).to_owned()).collect();
    let all: Vec<_> = [Bf16, I8, I4].iter().flat_map(|r| bases.iter().map(|b| (export(b, *r), *r, b))).collect();
    let mut expected = manifest.clone();
    expected["programs"].as_array_mut().unwrap().retain_mut(|program| {
        let old = name(program).to_owned();
        if let Some((_, r, base)) = all.iter().find(|(export, ..)| *export == old) {
            if *r != record { return false; }
            program["name"] = base.as_str().into();
            program["export_name"] = old.into();
            return true;
        }
        !bases.contains(&old) && !alternate(program)
    });
    expected
}

/// A real launch's non-FP8 selection, on constructed entries: exactly that record's programs under
/// their normal names, on each card.
#[test]
fn a_selected_record_takes_exactly_its_constructed_programs() {
    let published = published();
    let manifest = with_constructed_records(&published);
    let raw_manifest = raw(&manifest);
    let bases: Vec<String> = bases(&published).iter().map(|p| name(p).to_owned()).collect();
    assert!(manifest["programs"].as_array().unwrap().iter().any(alternate));
    for (record, missing) in [(Bf16, "glmf_sparse_mla_decode_kvbf16_m128"), (I8, "glmf_sparse_mla_decode_kvi8_m128"),
        (I4, "glmf_sparse_mla_decode_kvi4_m128")] {
        let launch = LaunchPrograms { family: "glm5_flash", record, precision: AttentionPrecision::Fp8 };
        // A set with no other record's programs, and one that lacks a single export, are refused by name.
        let refused = launch_manifest(&raw(&fp8_only(&published)), launch).unwrap_err().to_string();
        assert!(bases.iter().any(|base| refused.contains(&export(base, record))), "{refused}");
        let mut without = manifest.clone();
        without["programs"].as_array_mut().unwrap().retain(|p| name(p) != missing);
        assert_eq!(launch_manifest(&raw(&without), launch).unwrap_err().to_string(),
            format!("{record} records need the missing coordinator export {missing}"));
        let expected = selected_by_hand(&manifest, record);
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
                    let error = same_result(new_calls(&selected, sms, plan, keep),
                        cards_and_plan(selected_by_hand(&broken, I8), sms, plan, keep), Some(I8))?;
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

/// A bad attention recipe stops only the family that uses it, written by hand. The cards are valid, so
/// only each family's own filter can find it. The old and new calls must give the same result.
#[test]
fn a_bad_attention_recipe_stops_only_its_own_family() {
    const BAD: Option<&str> = Some("AttentionScratchError");
    #[rustfmt::skip]
    const CASES: [(&str, [(&str, Option<&str>); 3]); 3] = [
        ("glmf_sparse_mla_decode_m64", [("glm5_flash", BAD), ("glm5", None), ("mistral_large4", None)]),
        ("glm_sparse_mla_decode_m64", [("glm5_flash", None), ("glm5", BAD), ("mistral_large4", None)]),
        ("ml4_sparse_mla_decode_m64", [("glm5_flash", None), ("glm5", None), ("mistral_large4", BAD)]),
    ];
    let published = published();
    let plan = AttentionReductionPlan::new(64, Some(5), None).unwrap();
    let mut failures = Vec::new();
    for (entry, families) in CASES {
        let program = published["programs"].as_array().unwrap().iter().find(|p| name(p) == entry).unwrap();
        let mut plans = program["card_plans"].clone();
        for card in plans.as_array_mut().unwrap() { card["geometry"]["attention_plan_scratch"] = json!("broken"); }
        let broken = with_card_plans(&published, entry, &plans);
        let raw = raw(&broken);
        for (family, expected) in families {
            for sms in [170, 188] {
                let selected = launch_manifest(&raw, LaunchPrograms { family, record: Fp8, precision: AttentionPrecision::Fp8 }).unwrap();
                let keep = |name: &str| family_keeps(family, name);
                let found = same_result(new_calls(&selected, sms, plan, keep),
                    old_calls(&broken, AttentionPrecision::Fp8, sms, plan, keep), (family == "glm5_flash").then_some(Fp8));
                if found != Ok(expected.map(str::to_owned)) { failures.push(format!("{entry}, {family}, {sms} SMs: {found:?}")); }
            }
        }
    }
    assert!(failures.is_empty(), "{} wrong results:\n{}", failures.len(), failures.join("\n"));
}

/// Both card plans are read for any card. One has negative scratch. Everything else in them is valid,
/// so only reading that plan's scratch can refuse it, even when a launch uses the other card.
#[test]
fn bad_scratch_on_either_card_is_refused_on_both() {
    let manifest = with_constructed_records(&published());
    let plan = AttentionReductionPlan::new(64, Some(5), None).unwrap();
    let (mut checked, mut failures) = (0, Vec::new());
    for (entry, family) in [("glmf_sparse_mla_decode_m64", "glm5_flash"), ("ml4_sparse_mla_decode_m64", "mistral_large4")] {
        let program = manifest["programs"].as_array().unwrap().iter().find(|p| name(p) == entry).unwrap();
        for bad in [170, 188] {
            let mut plans = program["card_plans"].clone();
            let card = plans.as_array_mut().unwrap().iter_mut().find(|plan| plan["sm_count"] == bad).unwrap();
            card["scratch_bytes_at_capacity"]["scratch"] = json!(-1);
            let broken = with_card_plans(&manifest, entry, &plans);
            let raw = raw(&broken);
            for sms in [170, 188] {
                checked += 1;
                if let Err(error) = check_fp8(&raw, &broken, family, AttentionPrecision::Fp8, sms, plan, Some(entry)) {
                    failures.push(format!("{entry}, bad {bad}-SM plan, {sms}-SM launch: {error}"));
                }
            }
        }
    }
    assert_eq!(checked, 2 * 2 * 2);
    assert!(failures.is_empty(), "{} of {checked} cases failed:\n{}", failures.len(), failures.join("\n"));
}
