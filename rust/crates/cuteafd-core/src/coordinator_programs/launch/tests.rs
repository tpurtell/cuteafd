use super::*;
use serde_json::json;
use MlaKvLayout::{Fp8, I8};

const FLASH: LaunchPrograms<'static> =
    LaunchPrograms { family: "glm5_flash", record: Fp8, precision: AttentionPrecision::Fp8 };

/// One reader with its FP8 and i8 records, its BF16 alternate, and card plans of different scratch.
fn manifest() -> Value {
    let program = |name: &str, geometry: Value, id: u64| {
        let mut geometry = geometry;
        geometry["attention_plan_capacity_rows"] = 64.into();
        geometry["attention_plan_scratch"] = json!([{"rows_cap": 64, "scratch": id + 3}]);
        let card = |sms: u32, scratch: u64| json!({"sm_count": sms, "geometry": geometry,
            "scratch_bytes_at_capacity": {"scratch": scratch}});
        json!({"name": name, "geometry": geometry, "scratch_bytes_at_capacity": {"scratch": id},
            "card_plans": [card(170, id + 1), card(188, id + 2)]})
    };
    json!({"programs": [
        program("glmf_sparse_mla_decode_m64", json!({"record_bytes": 528}), 10),
        program("glmf_sparse_mla_decode_m64_bf16", json!({"attention_precision": "bf16"}), 20),
        program("glmf_sparse_mla_decode_kvi8_m64", json!({"kv_cache": I8.program_tag(), "record_bytes": 544}), 30),
    ]})
}

fn raw(manifest: &Value) -> RawManifest {
    RawManifest::from_manifest_bytes(&serde_json::to_vec_pretty(manifest).unwrap()).unwrap()
}

fn scratch(manifest: &Value) -> Vec<(&str, u64)> {
    manifest["programs"].as_array().unwrap().iter()
        .map(|p| (p["name"].as_str().unwrap(), p["scratch_bytes_at_capacity"]["scratch"].as_u64().unwrap())).collect()
}

#[test]
fn both_constructors_give_one_hash_and_refuse_a_selected_manifest() {
    let manifest = manifest();
    let (file, planner) = (raw(&manifest), RawManifest::from_planner_manifest(Arc::new(manifest.clone())).unwrap());
    assert_eq!((file.sha256().len(), file.sha256()), (64, planner.sha256()));
    let mut edited = manifest.clone();
    edited["programs"][0]["scratch_bytes_at_capacity"]["scratch"] = 11.into();
    assert_ne!(raw(&edited).sha256(), file.sha256());

    for record in [Fp8, I8] {
        let selected = launch_manifest(&file, LaunchPrograms { record, ..FLASH }).unwrap();
        for manifest in [selected.manifest().clone(), selected.for_card(188).unwrap().manifest().clone()] {
            let error = RawManifest::from_planner_manifest(Arc::new(manifest.clone())).unwrap_err();
            assert!(matches!(error, LaunchProgramsError::AlreadySelected(SELECTED)), "{record}: {error}");
            assert!(RawManifest::from_manifest_bytes(&serde_json::to_vec(&manifest).unwrap()).is_err());
            // A renamed entry alone is refused too.
            let mut unmarked = manifest;
            unmarked.as_object_mut().unwrap().shift_remove(SELECTED);
            let outcome = RawManifest::from_planner_manifest(Arc::new(unmarked)).map(|_| ());
            if record == I8 {
                assert!(matches!(outcome, Err(LaunchProgramsError::AlreadySelected(EXPORT_NAME))));
            } else { assert!(outcome.is_ok(), "the documented limit: FP8 leaves only its marker"); }
        }
    }
    assert!(matches!(RawManifest::from_manifest_bytes(b"{"), Err(LaunchProgramsError::Json(_))));
}

/// Both constructors' results for one manifest: the hash, or the error.
fn both(manifest: &Value) -> [Result<String, LaunchProgramsError>; 2] {
    let hash = |raw: RawManifest| raw.sha256().to_owned();
    [RawManifest::from_manifest_bytes(&serde_json::to_vec(manifest).unwrap()).map(hash),
        RawManifest::from_planner_manifest(Arc::new(manifest.clone())).map(hash)]
}

#[test]
fn both_constructors_refuse_a_manifest_without_one_list_of_named_programs() {
    let mut failures = Vec::new();
    for manifest in [json!([]), json!("programs"), json!(1), json!(true), json!(null), json!({}),
        json!({"programs": null}), json!({"programs": {}}), json!({"programs": "x"}), json!({"programs": 1}),
        json!({"programs": [{}]}), json!({"programs": [{"name": null}]}), json!({"programs": [{"name": 1}]}),
        json!({"programs": ["a"]}), json!({"programs": [[]]}), json!({"programs": [{"name": "a"}, null]})] {
        for (constructor, result) in ["bytes", "planner"].into_iter().zip(both(&manifest)) {
            if !matches!(result, Err(LaunchProgramsError::Record(MlaRecordError::Manifest))) {
                failures.push(format!("{constructor} {manifest}: {result:?}"));
            }
        }
    }
    // Two equal names, wherever they are and whatever else differs.
    for manifest in [json!({"programs": [{"name": "a"}, {"name": "a"}]}),
        json!({"programs": [{"name": "a", "geometry": 1}, {"name": "b"}, {"name": "a", "geometry": 2}]})] {
        for (constructor, result) in ["bytes", "planner"].into_iter().zip(both(&manifest)) {
            if !matches!(&result, Err(LaunchProgramsError::Record(MlaRecordError::Duplicate(name))) if name == "a") {
                failures.push(format!("{constructor} {manifest}: {result:?}"));
            }
        }
    }
    // An already selected manifest keeps its own error, even if its names are repeated too.
    for (manifest, marker) in [(json!({"programs": [], SELECTED: {}}), SELECTED),
        (json!({"programs": [{"name": "a", EXPORT_NAME: "b"}, {"name": "a"}]}), EXPORT_NAME)] {
        for (constructor, result) in ["bytes", "planner"].into_iter().zip(both(&manifest)) {
            if !matches!(&result, Err(LaunchProgramsError::AlreadySelected(found)) if *found == marker) {
                failures.push(format!("{constructor} {manifest}: {result:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{} wrong results:\n{}", failures.len(), failures.join("\n"));
}

/// An accepted manifest keeps its contents, its key order and its hash. The expected hashes are
/// `sha256sum` of the text here, so nothing in this crate computes them.
#[test]
fn an_accepted_manifest_and_its_hash_do_not_change() {
    for (text, hash) in [
        (r#"{"programs":[]}"#, "17db87a1cbdc9a71362f50964e3c1c875086bd5ceccf19204acf648f1e108de7"),
        (r#"{"z":1,"programs":[{"name":"b"},{"name":"a"}],"a":2}"#, "6409d9fb1772f3a95cb7343c5bd00830bc4e6bc7ebd746df75d5259a8191831e"),
    ] {
        let parsed: Value = serde_json::from_str(text).unwrap();
        for raw in [RawManifest::from_manifest_bytes(text.as_bytes()).unwrap(),
            RawManifest::from_planner_manifest(Arc::new(parsed.clone())).unwrap()] {
            assert_eq!(raw.sha256(), hash, "{text}");
            let selected = launch_manifest(&raw, LaunchPrograms { family: "glm5", ..FLASH }).unwrap();
            assert_eq!(serde_json::to_string(selected.raw()).unwrap(), text);
        }
    }
}

#[test]
fn launches_and_cards_from_one_raw_manifest_are_independent() {
    let manifest = manifest();
    let shared = raw(&manifest);
    let name = "glmf_sparse_mla_decode_m64";
    let fp8 = launch_manifest(&shared, FLASH).unwrap();
    let i8 = launch_manifest(&shared, LaunchPrograms { record: I8, ..FLASH }).unwrap();
    let bf16 = launch_manifest(&shared, LaunchPrograms { precision: AttentionPrecision::Bf16, ..FLASH }).unwrap();
    assert_eq!(i8.launch(), LaunchPrograms { record: I8, ..FLASH });
    let find = |manifest: &Value| scratch(manifest).into_iter().find(|(n, _)| *n == name).unwrap().1;
    for (selected, id) in [(&fp8, 10), (&i8, 30), (&bf16, 20)] {
        assert_eq!(find(selected.manifest()), id, "no card is chosen yet");
        for (sms, card) in [(188, 2), (170, 1), (188, 2)] {
            let before = selected.manifest().clone();
            let carded = selected.for_card(sms).unwrap();
            assert_eq!(find(carded.manifest()), id + card);
            let planned = carded.with_attention_plan(AttentionReductionPlan::new(64, None, None).unwrap(), |n| n == name).unwrap();
            assert_eq!(find(planned.manifest()), id + 3);
            assert_eq!(selected.manifest(), &before, "a card's copy changed the selected manifest");
        }
        assert_eq!(selected.raw(), &manifest);
    }
}

#[test]
fn a_failed_step_leaves_nothing_usable_and_its_source_unchanged() {
    let manifest = manifest();
    let shared = raw(&manifest);
    let hash = shared.sha256().to_owned();
    for (family, record) in [("glm5_flash", MlaKvLayout::I4), ("glm5", I8)] {
        assert!(matches!(launch_manifest(&shared, LaunchPrograms { family, record, ..FLASH }),
            Err(LaunchProgramsError::Record(_))), "{family} {record}");
    }
    let selected = launch_manifest(&shared, FLASH).unwrap();
    let before = selected.manifest().clone();
    assert!(matches!(selected.for_card(0), Err(LaunchProgramsError::CardPlan(_))));
    let wrong = AttentionReductionPlan::new(32, None, None).unwrap();
    assert!(matches!(selected.for_card(188).unwrap().with_attention_plan(wrong, |_| true),
        Err(LaunchProgramsError::AttentionPlan(_))));
    assert_eq!(selected.manifest(), &before);
    assert_eq!((selected.raw(), shared.sha256()), (&manifest, hash.as_str()));
    assert!(selected.for_card(188).is_ok());
}

/// Only private fields can disagree like this. The real launches each keep their own selection.
#[test]
fn a_launch_refuses_a_saved_selection_for_another_record() {
    let raw = raw(&manifest());
    let attached = ["glmf_sparse_mla_decode_m64", "glmf_sparse_mla_decode_m64_bf16", "glmf_sparse_mla_decode_kvi8_m64"].into();
    let mut fp8 = launch_manifest(&raw, FLASH).unwrap();
    let mut i8 = launch_manifest(&raw, LaunchPrograms { record: I8, ..FLASH }).unwrap();
    assert_eq!(fp8.selection(&attached), Ok(None));
    let selection = i8.selection(&attached).unwrap().unwrap();
    assert_eq!(selection.rename().iter().collect::<Vec<_>>(),
        [(&"glmf_sparse_mla_decode_kvi8_m64".to_string(), &"glmf_sparse_mla_decode_m64".to_string())]);
    assert_eq!(selection.remove().iter().collect::<Vec<_>>(), ["glmf_sparse_mla_decode_m64", "glmf_sparse_mla_decode_m64_bf16"]);
    std::mem::swap(&mut fp8.selection, &mut i8.selection);
    for (selected, record) in [(&fp8, Fp8), (&i8, I8)] {
        assert_eq!(selected.selection(&attached).unwrap_err(), MlaRecordError::SelectionMismatch(record));
    }
}
