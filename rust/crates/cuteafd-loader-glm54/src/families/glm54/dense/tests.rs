use super::*;
use crate::families::glm54::testing;
use cuteafd_loader_placement::plan::checkpoint::CoreView;
use serde_json::json;

const INT8: DensePrecision = DensePrecision { prefill: Policy::Int8, decode: Policy::Int8 };
const EXACT: DensePrecision = DensePrecision { prefill: Policy::Exact, decode: Policy::Exact };

fn shape(gpus: usize) -> StepShape {
    StepShape { gpus, gpu: 0, decode_rows: 64, prefill_rows: 2752, waves: 3, context: 1 << 20, sequences: 16 }
}

struct Package {
    _dir: tempfile::TempDir,
    view: CheckpointView,
    catalog: Catalog,
}

fn package(keep: impl Fn(&str) -> bool) -> Package {
    let dir = tempfile::tempdir().unwrap();
    testing::write_with(dir.path(), keep, |_| {});
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    Package { catalog: Catalog::open(&view).unwrap(), view, _dir: dir }
}

impl Package {
    fn resolve(&self, gpus: usize, precision: DensePrecision, programs: &Value) -> Result<DenseCore> {
        DenseCore::resolve(&self.catalog, &self.view, programs, &shape(gpus), precision)
    }
}

/// Bytes of the regions whose names `select` picks.
fn sum(arena: &WeightArenaLayout, select: impl Fn(&str) -> bool) -> usize {
    arena.views().iter().filter(|(name, _)| select(name)).map(|(_, view)| view.bytes()).sum()
}

#[test]
fn every_dense_weight_is_charged_once_per_card() {
    let package = package(|_| false);
    let programs = testing::dense_programs();
    let one = package.resolve(1, INT8, &programs).unwrap();
    let two = package.resolve(2, INT8, &programs).unwrap();
    assert_eq!((one.cards.len(), two.cards.len()), (1, 2));
    let [whole, lead, other] = [&one.cards[0], &two.cards[0], &two.cards[1]].map(|card| &card.arena);

    // By hand, in bytes: 78 layers, 21 with an indexer, and 2 gates of 6144 weights and a bias.
    for arena in [whole, lead, other] {
        assert_eq!(sum(arena, |name| name.contains("indexer.wq_b")), 21 * 4096 * 2048 * 2);
        assert_eq!(sum(arena, |name| name.ends_with("indexer.kw")), 21 * 160 * 6144 * 2);
        assert_eq!(sum(arena, |name| name.contains("indexer.wk") || name.contains("weights_proj")), 0);
        assert_eq!(sum(arena, |name| name.contains("kv_a_proj")), 78 * 576 * 6144 * 2);
        assert_eq!(sum(arena, |name| name.contains("loop_region_gate")), 2 * (6144 + 1) * 2);
        assert_eq!(sum(arena, |name| name == "cos_sin"), (1 << 20) * 256);
    }
    for (arena, heads) in [(whole, 64), (lead, 32), (other, 32)] {
        assert_eq!(sum(arena, |name| name.ends_with(".w_uk")), 78 * heads * 192 * 512 * 2);
        assert_eq!(sum(arena, |name| name.ends_with(".w_uv")), 78 * heads * 256 * 512 * 2);
    }
    // The embedding, the last norm and the head are on card 0 alone.
    for (arena, there) in [(whole, true), (lead, true), (other, false)] {
        assert_eq!(sum(arena, |name| name == catalog::EMBEDDING), usize::from(there) * 154_880 * 6144 * 2);
        assert_eq!(sum(arena, |name| name.starts_with("lm_head")) > 0, there);
    }
    // No expert, no vision tensor and nothing of the built-in drafter.
    for arena in [whole, lead, other] {
        assert_eq!(sum(arena, |name| name.contains(".experts.") || name.starts_with(catalog::VISION)
            || name.contains("layers.78.")), 0);
    }
}

#[test]
fn stacked_int8_decode_and_its_scratch_are_part_of_the_plan() {
    let package = package(|_| false);
    let programs = testing::dense_programs();
    let int8 = package.resolve(1, INT8, &programs).unwrap();
    // `gate` and `up` of the dense layers: 64 rows of 2 * 12288 BF16 values.
    assert_eq!(int8.cards[0].joined_bytes, 64 * 2 * 12_288 * 2);
    assert_eq!(int8.cards[0].stacks.len(), 78);
    assert!(int8.programs.iter().any(|name| name.contains("gate_up")));
    // A build without a stack is incomplete: it is refused, not run one matrix after the other.
    let mut partial = programs.clone();
    partial["families"]["dense_trellis_k6"]["a8_decode_stacks"].as_array_mut().unwrap().retain(|stack|
        stack["output_widths"] != json!([12_288, 12_288]));
    let error = package.resolve(1, INT8, &partial).unwrap_err().to_string();
    assert!(error.contains("mlp.gate_proj and up_proj") && error.contains("in one launch"), "{error}");
    let exact = package.resolve(1, EXACT, &partial).unwrap();
    assert!(exact.cards[0].joined_bytes == 0 && exact.cards[0].stacks.is_empty());
    assert!(!exact.programs.iter().any(|name| name.contains("_a8")));
    for core in [&int8, &exact] {
        assert!(core.cards[0].scratch.is_some() && core.cards[0].head_scratch.is_some());
    }
    let two = package.resolve(2, INT8, &programs).unwrap();
    assert!(two.cards[1].head_scratch.is_none());
}

#[test]
fn unencoded_matrices_need_their_bf16_programs() {
    let package = package(|name| name.contains("q_a_proj") || name == catalog::HEAD);
    let programs = testing::dense_programs();
    let core = package.resolve(1, INT8, &programs).unwrap();
    assert!(core.cards[0].head_scratch.is_none());
    for name in ["draft_bf16_k6144_n576", "draft_bf16_k6144_n160", "draft_bf16_k2048_n4096", "draft_bf16_k6144_n2048"] {
        assert!(core.programs.contains(name), "{name}");
        let mut lacking = programs.clone();
        lacking["programs"].as_array_mut().unwrap().retain(|program| program["name"] != name);
        let error = package.resolve(1, INT8, &lacking).unwrap_err().to_string();
        assert!(error.contains("BF16 K") && error.contains("missing"), "{error}");
    }
}

#[test]
fn a_missing_int8_program_is_refused_by_tensor() {
    let package = package(|_| false);
    let mut programs = testing::dense_programs();
    for policy in programs["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap() {
        if policy["input_features"] == 2048 && policy["output_features"] == 16_384 { policy["a8_program"] = json!(null); }
    }
    let error = package.resolve(1, INT8, &programs).unwrap_err().to_string();
    assert!(error.contains("q_b_proj") && error.contains("no INT8 prefill program") && error.contains("77 more"), "{error}");
    // `exact` alone would also ask for 16-bit experts, which GLM-5.4 refuses.
    assert!(error.contains("EXL3_PREFILL=core:exact"), "{error}");
    package.resolve(1, EXACT, &programs).unwrap();
}
