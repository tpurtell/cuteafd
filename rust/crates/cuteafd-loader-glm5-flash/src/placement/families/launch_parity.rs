//! The launch entry point against the call sequences it replaces, on the published programs. The
//! expected manifests always come from the old calls, never from the entry point's own output.
use super::glm5_flash::{recipe_program, target_attention_plan};
use crate::families::glm5_flash::GlmNextConfig;
use crate::{serving_capacity::glmf_core_step_scratch, serving_capacity::glmf_manifest_scratch, serving_capacity::GlmfCoreScratch, serving_capacity::GlmfMissingProgram, serving_capacity::GlmfScratch, serving_capacity::GlmfScratchOptions};
use cuteafd_core::attention::{select_sparse_mla_manifest, AttentionPrecision};
use cuteafd_core::coordinator_programs::launch::{launch_manifest, LaunchPrograms, LaunchProgramsError, RawManifest, SelectedManifest};
use cuteafd_core::coordinator_programs::{fp8_base_record, select_card_plans, select_core_view_plans, AttentionReductionPlan,
    CoordinatorPrograms};
use cuteafd_core::MlaKvLayout::{self, Bf16, Fp8, I4, I8};
use serde_json::{json, Value};

const PRECISIONS: [AttentionPrecision; 2] = [AttentionPrecision::Fp8, AttentionPrecision::Bf16];

fn published() -> &'static Value {
    static PUBLISHED: std::sync::OnceLock<Value> = std::sync::OnceLock::new();
    PUBLISHED.get_or_init(|| {
        let path = cuteafd_core::paths::placement_inputs_manifest().expect("published placement inputs path");
        serde_json::from_slice(&std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))).unwrap()
    })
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
    assert_eq!(bases.len(), 36);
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
    (serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/glmf_record_programs/programs.json")).unwrap(),
        serde_json::from_str(include_str!("../../../../../../third_party/sparkinfer.lock.json")).unwrap())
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
    assert_eq!((names.len(), &names), (108, &exports));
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
    assert_eq!(count(&mixed), count(&fp8) + 108);
    assert!(fp8_only(&mixed) == fp8);
    // As if i8 had been published: each program also has what a real build adds.
    let mut some = fp8.clone();
    for mut program in constructed().into_iter().filter(|p| fp8_base_record(name(p)) == I8) {
        program["entry"] = json!("built");
        program["object_sha256"] = json!("built");
        some["programs"].as_array_mut().unwrap().push(program);
    }
    assert_eq!(count(&some), count(&fp8) + 36);
    let filled = with_constructed_records(&some);
    let names: std::collections::BTreeSet<_> = filled["programs"].as_array().unwrap().iter().map(name).collect();
    assert_eq!((count(&filled), names.len()), (count(&fp8) + 108, count(&fp8) + 108), "each program is there once");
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
fn with_card_plans_mut<R>(manifest: &mut Value, entry: &str, value: Value, f: impl FnOnce(&Value) -> R) -> R {
    let index = manifest["programs"].as_array().unwrap().iter().position(|p| name(p) == entry)
        .unwrap_or_else(|| panic!("no program {entry}"));
    let previous = manifest["programs"][index].as_object_mut().unwrap().insert("card_plans".into(), value);
    let out = f(manifest);
    let map = manifest["programs"][index].as_object_mut().unwrap();
    match previous {
        Some(orig) => { map.insert("card_plans".into(), orig); }
        None => { map.shift_remove("card_plans"); }
    }
    out
}

fn parity_workers(items: usize) -> usize {
    if let Ok(raw) = std::env::var("RUST_TEST_THREADS") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n > 0 { return n.min(8).min(items.max(1)); }
        }
    }
    std::thread::available_parallelism().map_or(4, |n| n.get().clamp(1, 8)).min(items.max(1))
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
        // GLM Flash's BMS record exports (#419: the `_kvi4m` writers and readers of listed bases)
        // are only an `i4m` launch's. Its seals (`glmf_mla_bms_*`) belong to no listed base and
        // stay in every launch, as every unrelated program does.
        if old.starts_with("glmf") && !old.starts_with("glmf_mla_bms_")
            && (old.contains("_kvi4m_") || old.ends_with("_kvi4m")) { return false; }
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
        let bf16 = launch_manifest(&raw_manifest, LaunchPrograms {
            family: "glm5_flash", record, precision: AttentionPrecision::Bf16,
        }).unwrap();
        assert_same(&without_marker(bf16.manifest(), record), &expected, &format!("{record} bf16"));
        for precision in [AttentionPrecision::Fp8] {
            let selected = launch_manifest(&raw_manifest, LaunchPrograms { family: "glm5_flash", record, precision }).unwrap();
            assert_same(&without_marker(selected.manifest(), record), &expected, &format!("{record} {precision}"));
            for sms in [170, 188] {
                let drafted = AttentionReductionPlan::new(64, Some(7), None).unwrap();
                for plan in [target_attention_plan(None, None).unwrap(), target_attention_plan(Some(15), None).unwrap()] {
                    let keep = |name: &str| recipe_program(name, true, true);
                    let case = format!("{record} {sms} {plan:?}");
                    let result = assert_same_result(new_calls(&selected, sms, plan, keep),
                        cards_and_plan(expected.clone(), sms, drafted, keep), Some(record), &case);
                    assert_eq!(result, None, "{case}");
                }
            }
        }
    }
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
    let manifest = with_constructed_records(published());
    let plan = AttentionReductionPlan::new(64, Some(5), None).unwrap();
    let workers = parity_workers(CASES.len());
    let next = std::sync::atomic::AtomicUsize::new(0);
    let checked = std::sync::atomic::AtomicUsize::new(0);
    let failures = std::sync::Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers).map(|_| {
            let mut local = manifest.clone();
            let next = &next;
            let checked = &checked;
            let failures = &failures;
            scope.spawn(move || loop {
                let case = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if case >= CASES.len() { break; }
                let (group, entry, precision, expected) = CASES[case];
                let value = if case % 2 == 0 { Value::Null } else { json!("not a list") };
                let family = if entry.starts_with("ml4") { "mistral_large4" } else { "glm5_flash" };
                let sms = if case % 2 == 0 { 170 } else { 188 };
                let value_label = value.to_string();
                let res = with_card_plans_mut(&mut local, entry, value, |broken| {
                    let raw = raw(broken);
                    check_fp8(&raw, broken, family, precision, sms, plan, expected)
                });
                checked.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if let Err(error) = res {
                    failures.lock().unwrap().push(format!("{group}: {entry} = {value_label}, {family} FP8, {precision}, {sms} SMs: {error}"));
                }
            })
        }).collect();
        for h in handles {
            if let Err(payload) = h.join() { std::panic::resume_unwind(payload); }
        }
    });
    let checked = checked.load(std::sync::atomic::Ordering::Relaxed);
    let failures = failures.into_inner().unwrap();
    assert_eq!(checked, CASES.len());
    assert!(failures.is_empty(), "{} of {checked} cases failed:\n{}", failures.len(), failures.join("\n"));
    let mut manifest = manifest;
    let entry = "ml4_sparse_mla_decode_m64";
    for (value, sms) in [(Value::Null, 188), (json!("not a list"), 170)] {
        with_card_plans_mut(&mut manifest, entry, value, |broken| {
            check_fp8(&raw(broken), broken, "mistral_large4", FP8, sms, plan, Some(entry)).unwrap();
        });
    }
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
    let mut manifest = published().clone();
    let plan = AttentionReductionPlan::new(64, Some(5), None).unwrap();
    let mut failures = Vec::new();
    for (entry, families) in CASES {
        let program = manifest["programs"].as_array().unwrap().iter().find(|p| name(p) == entry).unwrap();
        let mut plans = program["card_plans"].clone();
        for card in plans.as_array_mut().unwrap() { card["geometry"]["attention_plan_scratch"] = json!("broken"); }
        with_card_plans_mut(&mut manifest, entry, plans, |broken| {
            let raw = raw(broken);
            for (family, expected) in families {
                for sms in [170, 188] {
                    let selected = launch_manifest(&raw, LaunchPrograms { family, record: Fp8, precision: AttentionPrecision::Fp8 }).unwrap();
                    let keep = |name: &str| family_keeps(family, name);
                    let found = same_result(new_calls(&selected, sms, plan, keep),
                        old_calls(broken, AttentionPrecision::Fp8, sms, plan, keep), (family == "glm5_flash").then_some(Fp8));
                    if found != Ok(expected.map(str::to_owned)) { failures.push(format!("{entry}, {family}, {sms} SMs: {found:?}")); }
                }
            }
        });
    }
    assert!(failures.is_empty(), "{} wrong results:\n{}", failures.len(), failures.join("\n"));
}

/// Both card plans are read for any card. One has negative scratch. Everything else in them is valid,
/// so only reading that plan's scratch can refuse it, even when a launch uses the other card.
#[test]
fn bad_scratch_on_either_card_is_refused_on_both() {
    let mut manifest = with_constructed_records(published());
    let plan = AttentionReductionPlan::new(64, Some(5), None).unwrap();
    let (mut checked, mut failures) = (0, Vec::new());
    for (entry, family) in [("glmf_sparse_mla_decode_m64", "glm5_flash"), ("ml4_sparse_mla_decode_m64", "mistral_large4")] {
        let base_plans = manifest["programs"].as_array().unwrap().iter().find(|p| name(p) == entry).unwrap()["card_plans"].clone();
        for bad in [170, 188] {
            let mut plans = base_plans.clone();
            let card = plans.as_array_mut().unwrap().iter_mut().find(|plan| plan["sm_count"] == bad).unwrap();
            card["scratch_bytes_at_capacity"]["scratch"] = json!(-1);
            with_card_plans_mut(&mut manifest, entry, plans, |broken| {
                let raw = raw(broken);
                for sms in [170, 188] {
                    checked += 1;
                    if let Err(error) = check_fp8(&raw, broken, family, AttentionPrecision::Fp8, sms, plan, Some(entry)) {
                        failures.push(format!("{entry}, bad {bad}-SM plan, {sms}-SM launch: {error}"));
                    }
                }
            });
        }
    }
    assert_eq!(checked, 2 * 2 * 2);
    assert!(failures.is_empty(), "{} of {checked} cases failed:\n{}", failures.len(), failures.join("\n"));
}
