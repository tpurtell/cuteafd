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
