use cuteafd_loader_placement::plan::fitq_decode;
use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::CoreView;

use super::super::tests::{catalog, package};
use super::super::fixture;
use super::*;
use crate::placement::families::hy4_flash::layer_modes;

const ROWS: DenseRows = DenseRows { prefill: 2048, decode: 64 };

/// 16-bit decode.
fn exact_decode(prefill: Policy) -> DenseModes {
    DenseModes { prefill, decode: Policy::Exact }
}

const INT8: DenseModes = DenseModes { prefill: Policy::Int8, decode: Policy::Int8 };

fn resolve_on(catalog: &Catalog, programs: &serde_json::Value, gpus: usize, rows: DenseRows, prefill: Policy) -> Result<DensePrograms> {
    let modes = layer_modes(&catalog.cfg, gpus, AttentionPlacement::Heads);
    cuteafd_ffi::program_index::without_search(||
        DensePrograms::resolve(catalog, package().fitq2().unwrap(), programs, &modes, gpus, rows, exact_decode(prefill)))
}

fn resolve(gpus: usize, prefill: Policy) -> DensePrograms {
    resolve_on(catalog(), &fixture::programs(|_| {}), gpus, ROWS, prefill).unwrap()
}

fn extents(card: &DenseCard) -> BTreeMap<&'static str, usize> {
    card.scratch.as_ref().unwrap().extents.clone()
}

/// Every matrix is found under the width, codebook and shape its own programs have. Attention is fq6 here, the
/// rest plain8.
#[test]
fn each_matrix_selects_the_programs_of_its_own_code_and_shape() {
    let fq6 = |input, output, side| ProgramKey { width: 6, codebook: "fitq_q4k6", input, output, side };
    let plain8 = |input, output, side| ProgramKey { width: 8, codebook: "fitq_plain8", input, output, side };
    // Layer 2 is a sliding layer with 64 heads, layer 1 a sparse one with 32.
    let cases = [
        ("model.layers.2.self_attn.q_b_proj", fq6(1024, 16384, 1), fq6(1024, 8192, 1)),
        ("model.layers.1.self_attn.q_b_proj", fq6(1024, 8192, 1), fq6(1024, 4096, 1)),
        ("model.layers.2.self_attn.linear_gate", fq6(3072, 16384, 1), fq6(3072, 8192, 1)),
        ("model.layers.2.self_attn.o_proj", fq6(16384, 3072, 1), fq6(8192, 3072, 2)),
        ("model.layers.1.self_attn.o_proj", fq6(8192, 3072, 1), fq6(4096, 3072, 2)),
        ("model.layers.0.mlp.gate_proj", plain8(3072, 13824, 1), plain8(3072, 6912, 1)),
        ("model.layers.0.mlp.down_proj", plain8(13824, 3072, 1), plain8(6912, 3072, 2)),
        ("model.layers.1.mlp.shared_experts.up_proj", plain8(3072, 1536, 1), plain8(3072, 768, 1)),
        ("model.layers.1.mlp.shared_experts.down_proj", plain8(1536, 3072, 1), plain8(768, 3072, 2)),
        ("model.layers.1.mlp.routed_expert_down_proj", plain8(3072, 1536, 1), plain8(3072, 1536, 1)),
        ("model.layers.1.mlp.routed_expert_up_proj", plain8(1536, 3072, 1), plain8(1536, 3072, 1)),
        ("model.layers.2.self_attn.kv_b_proj", fq6(512, 28672, 1), fq6(512, 14336, 1)),
        ("model.layers.1.self_attn.kv_b_proj", fq6(512, 14336, 1), fq6(512, 7168, 1)),
        ("model.layers.11.engram_layer.value_proj", plain8(1536, 3072, 1), plain8(1536, 3072, 1)),
        ("model.layers.11.engram_layer.key_projs.3", plain8(1536, 3072, 1), plain8(1536, 3072, 1)),
    ];
    for (gpus, dense) in [(1, resolve(1, Policy::Int8)), (2, resolve(2, Policy::Int8))] {
        assert_eq!(dense.cards.len(), gpus);
        for (gpu, card) in dense.cards.iter().enumerate() {
            // The rows of q_b_proj this card has.
            let q_b = card.staging.native.iter().find(|source| source.stem == "model.layers.1.self_attn.q_b_proj").unwrap();
            assert_eq!(q_b.output_bands, [gpu * 4096..if gpus == 1 { 8192 } else { gpu * 4096 + 4096 }]);
            let staged: BTreeMap<_, _> = card.staging.native.iter()
                .chain(card.staging.decoded.iter().map(|matrix| &matrix.source))
                .map(|source| (source.stem.as_str(), ProgramKey::new(source))).collect();
            assert_eq!(staged.len(), 334 + 62);
            for (stem, one, two) in cases {
                assert_eq!(staged[stem], if gpus == 1 { one } else { two }, "{stem} on {gpus}");
            }
        }
    }
}

#[test]
fn the_scratch_has_hand_computed_sizes() {
    let a8 = 4096 * 16384 + 4096 * 128 * 4 + 4096 * 4 + 160 * 4 * 64 * 64 * 4;
    let int8 = resolve(1, Policy::Int8);
    assert_eq!(int8.cards[0].scratch.as_ref().unwrap().rows, 2048);
    assert_eq!(extents(&int8.cards[0]), BTreeMap::from([
        // 16-bit decode: o_proj of a sliding layer has the most inputs (16384) and partial sums (16 of 3072).
        ("rotated", 64 * 16384 * 2), ("scales", 256), ("table", 8), ("partial", 64 * 16 * 3072 * 4),
        // The down projection of the dense layer in plain8: 14 partial sums of 3072 and its rotated inputs.
        ("fused", 64 * (14 * 3072 * 4 + 13824 * 2)),
        // Every prefill row of the widest output, and the whole capacity of the INT8 program, not 2048 rows.
        ("accumulator", 2048 * 16384 * 4), ("a8", a8),
    ]));
    // At 16 bits the core sums every prefill row in parts, and the fused program still stops at 129 rows.
    assert_eq!(extents(&resolve(1, Policy::Exact).cards[0]), BTreeMap::from([
        ("rotated", 2048 * 16384 * 2), ("scales", 256), ("table", 8), ("partial", 2048 * 16 * 3072 * 4),
        ("fused", 129 * (14 * 3072 * 4 + 13824 * 2)), ("accumulator", 2048 * 16384 * 4),
    ]));
    // Two cards: halves of 8192 inputs and 8192 outputs. The latent projections stay whole.
    let two = resolve(2, Policy::Int8);
    for card in &two.cards {
        assert_eq!(extents(card), BTreeMap::from([
            ("rotated", 64 * 8192 * 2), ("scales", 128), ("table", 8), ("partial", 64 * 3 * 8192 * 4),
            ("fused", 64 * (7 * 3072 * 4 + 6912 * 2)), ("accumulator", 2048 * 8192 * 4),
            ("a8", 4096 * 8192 + 4096 * 64 * 4 + 4096 * 4 + 160 * 4 * 64 * 64 * 4),
        ]));
    }
}

/// kv_b of a sliding layer needs the most: its fq6 records, the identity, the transposed result, and scratch of
/// 512 rows with 129 rows of partial sums. Engram projections split their inputs and keep every row, but are smaller.
#[test]
fn decoding_while_loading_needs_hand_computed_buffers() {
    let kv_b = |n: usize| {
        let records = n * 512 * 6 / 8 + n * 4 + 2 * 512 + 2 * n;
        let scratch = (2 * 512 * 512 + (64 << 10)) + 256 + 8 + 129 * n * 4 + 512 * n * 4;
        records + 2 * 512 * 512 + 2 * n * 512 + scratch
    };
    for prefill in [Policy::Int8, Policy::Exact] {
        assert_eq!(resolve(1, prefill).cards[0].load_bytes, kv_b(28672));
    }
    let engram = {
        let records = 3072 * 1536 + 3072 * 4 + 2 * 1536 + 2 * 3072;
        let scratch = (2 * 1536 * 1536 + (64 << 10)) + 256 + 8 + 1536 * 2 * 3072 * 4 + 1536 * 3072 * 4;
        records + 2 * 1536 * 1536 + 2 * 3072 * 1536 + scratch
    };
    // The half of kv_b on each of two cards is smaller than an Engram projection.
    assert!(kv_b(14336) < engram);
    assert!(resolve(2, Policy::Int8).cards.iter().all(|card| card.load_bytes == engram));
}

#[test]
fn only_the_programs_that_run_are_named() {
    let names = |gpus, prefill| resolve(gpus, prefill).programs;
    let int8 = names(1, Policy::Int8);
    let native = |shape: &str| format!("dense_trellis_k6_trellis_hy4f_{shape}");
    for name in ["q_b_swa_fitq_q4k6", "q_b_swa_fitq_q4k6_a8", "o_swa_fitq_q4k6_a8", "kv_b_swa_fitq_q4k6",
        "dense_down_fitq_plain8_k8", "dense_down_fitq_plain8_k8_a8", "dense_down_fitq_plain8_k8_fused"] {
        assert!(int8.contains(&native(name)), "{name}");
    }
    for name in ["kv_b_swa_fitq_plain8_k8", "q_b_swa_fitq_plain8_k8", "dense_down_fitq_q4k6", "o_swa_tp2_fitq_q4k6"] {
        assert!(!int8.contains(&native(name)), "{name}");
    }
    let exact = names(1, Policy::Exact);
    assert!(!exact.iter().any(|name| name.ends_with("_a8")));
    assert_eq!(int8.iter().filter(|name| !name.ends_with("_a8")).cloned().collect::<BTreeSet<_>>(), exact);
    assert!(names(2, Policy::Int8).contains(&native("o_swa_tp2_fitq_q4k6_a8")));
    let dense = resolve(1, Policy::Int8);
    assert_eq!(dense.host_rows, BTreeSet::from(["lm_head.weight".to_owned(), EMBEDDING.to_owned()]));
    assert_eq!(dense.core.len(), 334);
}

/// One matrix in the other code than its neighbours adds its own programs and scratch, and changes no other's.
#[test]
fn the_codes_may_differ_from_matrix_to_matrix() -> Result<()> {
    let stem = "model.layers.2.self_attn.o_proj";
    let dir = tempfile::tempdir()?;
    fixture::write_with(dir.path(), |name| (name == format!("{stem}.weight")).then_some("plain8"), |_| {});
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let mixed = Catalog::open(&view)?;
    let modes = layer_modes(&mixed.cfg, 1, AttentionPlacement::Heads);
    let dense = DensePrograms::resolve(&mixed, view.fitq2().unwrap(), &fixture::programs(|_| {}), &modes, 1, ROWS, exact_decode(Policy::Int8))?;
    let base = resolve(1, Policy::Int8);
    let keys = |dense: &DensePrograms| dense.cards[0].staging.native.iter()
        .map(|source| (source.stem.clone(), ProgramKey::new(source))).collect::<BTreeMap<_, _>>();
    let (before, after) = (keys(&base), keys(&dense));
    assert_eq!(before.iter().filter(|(stem, key)| after[*stem] != **key).map(|(stem, _)| stem.as_str()).collect::<Vec<_>>(), [stem]);
    assert_eq!(after[stem], ProgramKey { width: 8, codebook: "fitq_plain8", input: 16384, output: 3072, side: 1 });
    let added: Vec<_> = dense.programs.difference(&base.programs).cloned().collect();
    assert_eq!(added, ["", "_a8", "_fused"].map(|end| format!("dense_trellis_k6_trellis_hy4f_o_swa_fitq_plain8_k8{end}")));
    assert!(base.programs.is_subset(&dense.programs));
    assert_eq!(extents(&dense.cards[0])["fused"], 64 * (16 * 3072 * 4 + 16384 * 2));
    Ok(())
}

/// A package whose matrices with FITQ programs have the codes `code` gives for their order; `None` keeps the own one.
fn coded(code: impl Fn(usize) -> Option<&'static str>) -> (tempfile::TempDir, CheckpointView) {
    let names: Vec<_> = catalog().core.keys().chain(catalog().decoded.keys()).map(|stem| format!("{stem}.weight")).collect();
    let dir = tempfile::tempdir().unwrap();
    fixture::write_with(dir.path(), |name| code(names.iter().position(|matrix| matrix == name)?), |_| {});
    let view = CheckpointView::select(dir.path(), CoreView::Original).unwrap();
    (dir, view)
}

fn resolve_view(view: &CheckpointView, programs: &serde_json::Value, gpus: usize, prefill: Policy) -> Result<DensePrograms> {
    resolve_modes(view, programs, gpus, ROWS, exact_decode(prefill))
}

fn resolve_modes(view: &CheckpointView, programs: &serde_json::Value, gpus: usize, rows: DenseRows, runs: DenseModes) -> Result<DensePrograms> {
    let catalog = Catalog::open(view)?;
    let modes = layer_modes(&catalog.cfg, gpus, AttentionPlacement::Heads);
    DensePrograms::resolve(&catalog, view.fitq2().unwrap(), programs, &modes, gpus, rows, runs)
}

/// A build with every program of the core.
fn whole_build() -> serde_json::Value {
    fixture::build(&fixture::EXTRA_CODES, true, |_| {})
}

const PAIR_BOOKS: [(&str, &str); 6] = [("fq4", "fitq_t4"), ("fq4p5", "fitq_q3k4p5"), ("fq5", "fitq_q3k5"), ("fq5p5", "fitq_q3k5p5"),
    ("fq6", "fitq_q4k6"), ("plain8", "fitq_plain8_k8")];

/// INT8 decode adds an input step per input width, a core per matrix that stays encoded and the programs of the pairs,
/// in every code. A core that decodes at 16 bits names none of them, also where the build has them.
#[test]
fn int8_decode_adds_its_programs_and_nothing_else() -> Result<()> {
    let programs = whole_build();
    for (code, book) in PAIR_BOOKS {
        let (_dir, view) = coded(|_| Some(code));
        for (gpus, tp2) in [(1, ""), (2, "_tp2")] {
            let int8 = resolve_modes(&view, &programs, gpus, ROWS, INT8)?;
            let exact = resolve_modes(&view, &programs, gpus, ROWS, exact_decode(Policy::Int8))?;
            let without = resolve_view(&view, &fixture::programs_with(&fixture::EXTRA_CODES, |_| {}), gpus, Policy::Int8)?;
            assert_eq!(exact.programs, without.programs, "{code} on {gpus}");
            assert!(exact.cards.iter().zip(&without.cards).all(|(a, b)| a.scratch == b.scratch && a.pairs.is_empty()));
            let bare = book.trim_end_matches("_k8");
            let mut want = BTreeSet::new();
            for source in &int8.cards[0].staging.native {
                let ProgramKey { input, output, side, .. } = ProgramKey::new(source);
                let shape = fixture::PROGRAM_SHAPES.iter().find(|shape| (shape.1, shape.2, shape.3) == (input, output, side)).unwrap().0;
                want.extend([format!("trellis_input_k{input}_{bare}_a8_decode"), format!("trellis_hy4f_{shape}_{book}_a8_decode")]);
            }
            for (pair, own_input) in [("dense_gate_up_stack", true), ("shared_gate_up_stack", false)] {
                want.extend([format!("trellis_hy4f_{pair}{tp2}_{book}_a8_decode"), format!("trellis_output_hy4f_{pair}{tp2}")]);
                if own_input { want.insert(format!("trellis_input_hy4f_{pair}{tp2}_{bare}_a8_decode")); }
            }
            let added: BTreeSet<_> = int8.programs.difference(&exact.programs).map(|name| name.replace("dense_trellis_k6_", "")).collect();
            assert_eq!(added, want, "{code} on {gpus}");
            assert!(exact.programs.is_subset(&int8.programs));
            for card in &int8.cards {
                assert_eq!(card.pairs.len(), 42);
                for (pair, layer) in card.pairs.iter().zip([0, 1, 10]) {
                    let block = if layer == 0 { "mlp" } else { "mlp.shared_experts" };
                    assert_eq!(pair.stems, ["gate", "up"].map(|name| format!("model.layers.{layer}.{block}.{name}_proj")));
                    let n = if layer == 0 { 13824 } else { 1536 } / gpus;
                    assert_eq!((pair.key.input(), pair.key.widths(), pair.key.codebook()), (3072, &[n, n][..], bare));
                }
                assert_eq!(card.load_bytes, exact.cards[0].load_bytes);
            }
        }
    }
    Ok(())
}

/// The INT8 rows of 64 tokens and what the kernels keep beside them: a factor per 128 inputs, 32 sums per token, and for
/// the matrix an input step is made for its F32 rows per 1024 inputs and an arrival counter per 64 outputs.
fn int8_decode_scratch(k: usize, n: usize) -> usize {
    let whole = |bytes: usize| bytes.next_multiple_of(256);
    whole(64 * k) + whole(k / 128 * 64 * 4) + whole(64 * 32 * 4) + whole(k.div_ceil(1024) * 64 * n * 4) + whole(n / 64 * 4)
}

#[test]
fn the_scratch_of_int8_decode_has_hand_computed_sizes() -> Result<()> {
    let programs = fixture::build(&[], true, |_| {});
    let view = package();
    for (gpus, o_proj) in [(1, 16384), (2, 8192)] {
        for rows in [ROWS, DenseRows { prefill: 2048, decode: 128 }] {
            let int8 = resolve_modes(view, &programs, gpus, rows, INT8)?;
            let exact = resolve_modes(view, &programs, gpus, rows, exact_decode(Policy::Int8))?;
            for (int8, exact) in int8.cards.iter().zip(&exact.cards) {
                let (int8, exact) = (extents(int8), extents(exact));
                // On one card the pair of the dense layer has the widest rows: three partial sums of both matrices. On
                // two cards it is the input step of K=3072, which a build has once: for the 16384 outputs of the gate
                // on one card.
                let widest = [(3072, 2 * 13824 / gpus), (3072, 16384), (o_proj, 3072)].map(|(k, n)| int8_decode_scratch(k, n))
                    .into_iter().max().unwrap();
                assert_eq!(widest, [21_446_400, 12_794_880][gpus - 1]);
                assert_eq!(int8["a8_decode"], widest, "{gpus} {rows:?}");
                // Its rows of both matrices wait where a 16-bit step rotates its input. Only decode rows count.
                assert_eq!(int8["rotated"], (rows.decode * 2 * (13824 / gpus) * 2).max(64 * o_proj * 2));
                for plane in ["accumulator", "a8", "table", "scales"] { assert_eq!(int8[plane], exact[plane], "{plane}"); }
                assert!(!exact.contains_key("a8_decode"));
            }
        }
    }
    // 65 to 128 rows run as two launches; no more.
    let error = resolve_modes(view, &programs, 1, DenseRows { prefill: 2048, decode: 129 }, INT8).unwrap_err().to_string();
    assert!(error.contains("no usable INT8 decode program"), "{error}");
    // Without a pair the widest single matrix decides.
    let dir = tempfile::tempdir()?;
    fixture::write_with(dir.path(), |name| (name.starts_with("model.layers.") && name.ends_with(".up_proj.weight")).then_some("fq6"), |_| {});
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    for (gpus, o_proj) in [(1, 16384), (2, 8192)] {
        let int8 = resolve_modes(&view, &programs, gpus, ROWS, INT8)?;
        for card in &int8.cards {
            assert!(card.pairs.is_empty());
            assert_eq!(extents(card)["a8_decode"], int8_decode_scratch(3072, 16384).max(int8_decode_scratch(o_proj, 3072)));
        }
    }
    Ok(())
}

/// Gate and up run in one launch only with one code and one record of input signs. Otherwise each runs alone, in INT8.
#[test]
fn a_pair_needs_one_code_and_one_sign_record() -> Result<()> {
    let up = "model.layers.3.mlp.shared_experts.up_proj";
    let programs = fixture::build(&[], true, |_| {});
    let packages = [
        (Some("fq6"), None),
        (None, Some("in.model.layers.3.self_attn.linear_gate")),
    ];
    let whole = resolve_modes(package(), &programs, 1, ROWS, INT8)?;
    for (code, sign) in packages {
        let dir = tempfile::tempdir()?;
        fixture::write_with(dir.path(), |name| code.filter(|_| name == format!("{up}.weight")), |manifest| {
            let Some(sign) = sign else { return };
            manifest["tensors"][format!("{up}.weight")]["sign_in"] = sign.into();
        });
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let dense = resolve_modes(&view, &programs, 1, ROWS, INT8)?;
        let missing: Vec<_> = whole.cards[0].pairs.iter().filter(|pair| !dense.cards[0].pairs.contains(pair)).collect();
        assert_eq!(missing.len(), 1, "{code:?} {sign:?}");
        assert_eq!(missing[0].stems[1], up);
        assert_eq!(dense.cards[0].pairs.len(), 41);
        assert!(whole.programs.is_subset(&dense.programs));
        assert_eq!(dense.programs.contains("dense_trellis_k6_trellis_hy4f_shared_gate_up_fitq_q4k6_a8_decode"), code.is_some());
    }
    Ok(())
}

/// A build without some INT8 decode program is refused by matrix, with the option that adds them.
#[test]
fn a_missing_int8_decode_program_is_refused_by_tensor() -> Result<()> {
    let refused = |programs: &serde_json::Value| resolve_modes(package(), programs, 1, ROWS, INT8).unwrap_err().to_string();
    let option = "A build with hy4f in CUTEAFD_FITQ_A8_DECODE has them; set EXL3_DECODE=exact to decode at 16 bits";
    let error = refused(&fixture::programs(|_| {}));
    for stem in ["10.self_attn.linear_gate", "0.mlp.down_proj", "1.mlp.routed_expert_up_proj"] {
        assert!(error.contains(&format!("model.layers.{stem}.weight: no INT8 decode program for fitq_")), "{stem}: {error}");
    }
    assert!(error.ends_with(option), "{error}");
    let without = |name: &'static str| fixture::build(&[], true, move |programs| programs["programs"].as_array_mut().unwrap()
        .retain(|entry| entry["name"] != format!("dense_trellis_k6_{name}")));
    let error = refused(&without("trellis_hy4f_gate_swa_fitq_q4k6_a8_decode"));
    assert!(error.contains("10.self_attn.linear_gate.weight: no usable INT8 decode program for fitq_q4k6 K3072 N16384"), "{error}");
    let error = refused(&without("trellis_output_hy4f_dense_gate_up_stack"));
    assert!(error.contains("model.layers.0.mlp.gate_proj.weight: no usable INT8 decode program for fitq_plain8 K3072 N[13824, 13824] in one launch"), "{error}");
    let error = refused(&fixture::build(&[], true, |programs| programs["families"]["dense_trellis_k6"]["a8_decode_stacks"]
        .as_array_mut().unwrap().retain(|stack| stack["stack"] != "shared_gate_up_stack")));
    assert!(error.contains("model.layers.1.mlp.shared_experts.gate_proj.weight: no usable") && error.contains("not in the package"), "{error}");
    // Only a build without them is a reason for auto to take 16 bits. One that has some of them is broken.
    let lacks = |programs: &serde_json::Value| resolve_modes(package(), programs, 1, ROWS, INT8).unwrap_err().is::<fitq_decode::NoInt8>();
    assert!(lacks(&fixture::programs(|_| {})));
    assert!(!lacks(&without("trellis_hy4f_gate_swa_fitq_q4k6_a8_decode")));
    assert!(!lacks(&without("trellis_output_hy4f_dense_gate_up_stack")));
    // The build lists no INT8 programs for some of the matrices or pairs, and has all the others.
    type Entry = fn(&serde_json::Value) -> bool;
    let unlist = |matrix: Entry, stack: Entry| fixture::build(&[], true, |programs| {
        let dense = &mut programs["families"]["dense_trellis_k6"];
        for policy in dense["row_policies"].as_array_mut().unwrap() {
            if matrix(policy) { policy.as_object_mut().unwrap().retain(|key, _| !key.starts_with("a8_decode")); }
        }
        dense["a8_decode_stacks"].as_array_mut().unwrap().retain(|entry| !stack(entry));
    });
    let (none, all): (Entry, Entry) = (|_| false, |_| true);
    let cases: [(&str, Entry, Entry, &str); 5] = [
        ("one matrix", |policy| policy["shape"] == "hy4f_gate_swa", none, "10.self_attn.linear_gate.weight: no INT8 decode program for fitq_q4k6 K3072 N16384"),
        ("one pair", none, |stack| stack["stack"] == "shared_gate_up_stack", "1.mlp.shared_experts.gate_proj.weight: no usable INT8 decode program for fitq_plain8 K3072 N[1536, 1536] in one launch"),
        ("a matrix and a pair", |policy| policy["shape"] == "hy4f_gate_swa", |stack| stack["stack"] == "shared_gate_up_stack", "linear_gate.weight: no INT8"),
        ("every pair", none, all, "0.mlp.gate_proj.weight: no usable INT8"),
        ("every matrix", all, none, "0.mlp.down_proj.weight: no INT8"),
    ];
    for (missing, matrix, stack, names) in cases {
        let programs = unlist(matrix, stack);
        let error = refused(&programs);
        assert!(!lacks(&programs) && error.contains(names) && error.contains("only some of the INT8 decode programs"), "{missing}: {error}");
    }
    assert!(lacks(&unlist(all, all)));
    // The code itself is missing: that is what to add first.
    let (_dir, view) = coded(|_| Some("fq4"));
    let error = resolve_modes(&view, &fixture::build(&[], true, |_| {}), 1, ROWS, INT8).unwrap_err().to_string();
    assert!(error.contains("CUTEAFD_FITQ_DENSE_CODES=\"fq4\"") && !error.contains("CUTEAFD_FITQ_A8_DECODE"), "{error}");
    // 16-bit decode needs none of them.
    resolve_modes(package(), &fixture::programs(|_| {}), 1, ROWS, exact_decode(Policy::Int8))?;
    Ok(())
}

/// The codes a build adds on request, each for the whole core: every matrix runs its 16-bit program at every step and
/// its INT8 program at prefill. None has a fused decode program.
#[test]
fn the_whole_core_may_have_any_dense_code() -> Result<()> {
    // Code, codebook, width key, bytes of 16 x 16 values.
    for (code, book, width, tile) in [("fq5p5", "fitq_q3k5p5", 10355, 176), ("fq5", "fitq_q3k5", 1035, 160),
        ("fq4p5", "fitq_q3k4p5", 10345, 144), ("fq4", "fitq_t4", 4, 128),
        ("fq3p5", "fitq_q2k3p5", 10235, 112), ("fq3", "fitq_fq3", 2030, 96),
        ("fq2p5", "fitq_q3k2p5", 10325, 80), ("fq2", "fitq_fq2", 2020, 64),
        ("fq1p75", "fitq_fq1p75", 20175, 56), ("fq1p5", "fitq_fq1p5", 20150, 48),
        ("fq1p25", "fitq_fq1p25", 20125, 40), ("fq1", "fitq_fq1", 20100, 32),
        ("fq0p75", "fitq_fq0p75", 20075, 24), ("fq0p5", "fitq_fq0p5", 20050, 16)] {
        let (_dir, view) = coded(|_| Some(code));
        let programs = fixture::programs_with(&[code], |_| {});
        for gpus in [1, 2] {
            let dense = resolve_view(&view, &programs, gpus, Policy::Int8)?;
            for card in &dense.cards {
                for source in card.staging.native.iter().chain(card.staging.decoded.iter().map(|matrix| &matrix.source)) {
                    let ([n, k], key) = (source.local_shape, ProgramKey::new(source));
                    assert_eq!((key.width, key.codebook, key.input, key.output), (width, book, k, n));
                    assert_eq!(source.payload_bytes, n * k / 256 * tile + n * 4, "{code}: {}", source.stem);
                }
            }
            // The arena holds what the staging fills.
            for (stem, slice) in Catalog::open(&view)?.dense_slices(gpus)? {
                let source = dense.cards[0].staging.native.iter().find(|source| source.stem == stem).unwrap();
                assert_eq!(slice.bytes.total()?, source.resident_bytes as u64, "{code}: {stem}");
            }
            // The programs of the usual codes, by shape.
            let shapes = |dense: &DensePrograms| dense.programs.iter().filter(|name| !name.ends_with("_fused"))
                .map(|name| ["_fitq_q4k6", "_fitq_plain8_k8", &format!("_{book}")].iter().fold(name.clone(), |name, book| name.replace(book, "")))
                .collect::<BTreeSet<_>>();
            assert_eq!(shapes(&dense), shapes(&resolve(gpus, Policy::Int8)), "{code} on {gpus}");
            assert!(!dense.programs.iter().any(|name| name.contains("q4k6") || name.contains("plain8") || name.ends_with("_fused")));
            let exact = resolve_view(&view, &programs, gpus, Policy::Exact)?;
            assert_eq!(exact.programs, dense.programs.iter().filter(|name| !name.ends_with("_a8")).cloned().collect());
        }
        let one = &resolve_view(&view, &programs, 1, Policy::Int8)?.cards[0];
        assert_eq!(extents(one), BTreeMap::from([
            // o_proj of a sliding layer, as in fq6; no down projection adds a fused program's buffer.
            ("rotated", 64 * 16384 * 2), ("scales", 256), ("table", 8), ("partial", 64 * 16 * 3072 * 4),
            ("accumulator", 2048 * 16384 * 4), ("a8", 4096 * 16384 + 4096 * 128 * 4 + 4096 * 4 + 160 * 4 * 64 * 64 * 4),
        ]), "{code}");
        // kv_b of a sliding layer while loading: its records, the identity, the transposed result, scratch of 512 rows.
        let n = 28672;
        assert_eq!(one.load_bytes, n * 512 / 256 * tile + n * 4 + 2 * 512 + 2 * n + 2 * 512 * 512 + 2 * n * 512
            + (2 * 512 * 512 + (64 << 10)) + 256 + 8 + 129 * n * 4 + 512 * n * 4, "{code}");
    }
    Ok(())
}

/// Each matrix in the code after its neighbour's. A build that lacks some of the codes refuses the package by matrix
/// and names the option with every code the package needs.
#[test]
fn a_mixed_core_needs_the_programs_of_all_its_codes() -> Result<()> {
    const CODES: [&str; 6] = ["fq4", "fq4p5", "fq5", "fq5p5", "fq6", "plain8"];
    let (_dir, view) = coded(|at| Some(CODES[at % 6]));
    for gpus in [1, 2] {
        let dense = resolve_view(&view, &fixture::programs_with(&fixture::EXTRA_CODES, |_| {}), gpus, Policy::Int8)?;
        for book in ["fitq_t4", "fitq_q3k4p5", "fitq_q3k5", "fitq_q3k5p5", "fitq_q4k6", "fitq_plain8_k8"] {
            assert!(dense.programs.iter().any(|name| name.ends_with(book)) && dense.programs.contains(&format!("{}_a8",
                dense.programs.iter().find(|name| name.ends_with(book) && !name.contains("kv_b")).unwrap())), "{book}");
        }
        let option = "A build with CUTEAFD_FITQ_DENSE_CODES=\"fq4;fq4p5;fq5;fq5p5\" has the programs of these codes";
        for extra in [&[][..], &["fq5p5"], &["fq4", "fq5", "fq5p5"]] {
            let error = resolve_view(&view, &fixture::programs_with(extra, |_| {}), gpus, Policy::Int8).unwrap_err().to_string();
            assert!(error.contains(".weight: no usable program for fitq_") && error.ends_with(option), "{error}");
        }
    }
    // One matrix is enough.
    let stem = "model.layers.2.self_attn.o_proj";
    let at = catalog().core.keys().position(|name| name == stem).unwrap();
    let (_dir, view) = coded(|matrix| (matrix == at).then_some("fq5p5"));
    let error = resolve_view(&view, &fixture::programs(|_| {}), 1, Policy::Exact).unwrap_err().to_string();
    assert!(error.contains(&format!("{stem}.weight: no usable program for fitq_q3k5p5 K16384 N3072"))
        && error.contains("CUTEAFD_FITQ_DENSE_CODES=\"fq5p5\"") && !error.contains("; model"), "{error}");
    // A build that has the code, but not this shape, is not helped by the option.
    let programs = fixture::programs_with(&["fq5p5"], |programs| programs["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap()
        .retain(|policy| policy["shape"] != "hy4f_o_swa" || policy["codebook"] != "fitq_q3k5p5"));
    let error = resolve_view(&view, &programs, 1, Policy::Exact).unwrap_err().to_string();
    assert!(error.contains(stem) && !error.contains("CUTEAFD_FITQ_DENSE_CODES"), "{error}");
    Ok(())
}

/// Remove `key` from the row policy of `shape` in `book`, or the whole policy.
fn without(shape: &str, book: &str, key: Option<&str>) -> serde_json::Value {
    fixture::programs(|programs| {
        let policies = programs["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap();
        let at = policies.iter().position(|policy| policy["shape"] == format!("hy4f_{shape}") && policy["codebook"] == book).unwrap();
        match key {
            Some(key) => drop(policies[at].as_object_mut().unwrap().remove(key).unwrap()),
            None => drop(policies.remove(at)),
        }
    })
}

#[test]
fn a_missing_program_is_refused_by_tensor() {
    let refused = |programs: &serde_json::Value, gpus, rows, prefill| {
        resolve_on(catalog(), programs, gpus, rows, prefill).unwrap_err().to_string()
    };
    // INT8 prefill is not replaced by 16 bits, which runs only when asked for.
    let programs = without("gate_swa", "fitq_q4k6", Some("a8_program"));
    let error = refused(&programs, 1, ROWS, Policy::Int8);
    assert!(error.contains("model.layers.10.self_attn.linear_gate.weight: no INT8 prefill program for fitq_q4k6 K3072 N16384; \
        EXL3_PREFILL=exact prefills at 16 bits"), "{error}");
    assert!(!error.contains("; and"), "{error}");
    resolve_on(catalog(), &programs, 1, ROWS, Policy::Exact).unwrap();
    // Half of it is the shape of a sparse layer's whole gate.
    resolve_on(catalog(), &programs, 2, ROWS, Policy::Int8).unwrap();

    let error = refused(&without("o_dsa_tp2", "fitq_q4k6", None), 2, ROWS, Policy::Exact);
    assert!(error.contains("model.layers.0.self_attn.o_proj.weight: no usable program for fitq_q4k6 K4096 N3072, split inputs"), "{error}");
    let error = refused(&without("kv_b_swa", "fitq_q4k6", None), 1, ROWS, Policy::Int8);
    assert!(error.contains("model.layers.10.self_attn.kv_b_proj.weight: no usable program for fitq_q4k6 K512 N28672"), "{error}");
    // Both an Engram projection and a latent projection use this shape: each is named.
    let error = refused(&without("shared_down", "fitq_plain8", None), 1, ROWS, Policy::Int8);
    assert!(error.contains(".mlp.routed_expert_up_proj.weight: no usable") && error.contains(".engram_layer.key_projs.0.weight: no usable"), "{error}");

    // A listed program that is not in the package, one that is too narrow, and programs of another format.
    let programs = fixture::programs(|programs| programs["programs"].as_array_mut().unwrap()
        .retain(|entry| entry["name"] != "dense_trellis_k6_trellis_hy4f_q_a_fitq_q4k6_a8"));
    let checked = resolve_on(catalog(), &programs, 1, ROWS, Policy::Int8);
    assert!(checked.is_ok(), "the package has q_a in BF16");
    let programs = fixture::programs(|programs| programs["programs"].as_array_mut().unwrap()
        .retain(|entry| entry["name"] != "dense_trellis_k6_trellis_hy4f_q_b_swa_fitq_q4k6_a8"));
    let error = refused(&programs, 1, ROWS, Policy::Int8);
    assert!(error.contains("model.layers.10.self_attn.q_b_proj.weight: no usable INT8 prefill program"), "{error}");
    let error = refused(&fixture::programs(|_| {}), 1, DenseRows { prefill: 4097, decode: 64 }, Policy::Int8);
    assert!(error.contains("no usable program"), "{error}");
    let error = refused(&fixture::programs(|programs| drop(programs["families"]["dense_trellis_k6"].as_object_mut().unwrap().remove("fitq_abi"))),
        1, ROWS, Policy::Int8);
    assert!(error.contains("run no FITQ 2.0 dense matrix"), "{error}");
}

/// Each program must have room for the rows it gets: the larger of the prefill and decode rows, all prefill rows for
/// the INT8 program, and a row per input when a matrix is decoded.
#[test]
fn a_program_with_too_few_rows_is_refused() {
    let limited = |limit: &dyn Fn(&str) -> bool, rows: usize| fixture::programs(|programs| {
        for entry in programs["programs"].as_array_mut().unwrap() {
            if limit(entry["name"].as_str().unwrap()) {
                entry["capacity_rows"] = rows.into();
                entry["geometry"]["max_rows"] = rows.into();
                if entry["geometry"].get("exact_row_cap").is_some() { entry["geometry"]["exact_row_cap"] = rows.into(); }
                // All scratch grows with the rows, except the INT8 program's partial sums of 160 tiles.
                let scratch = entry["scratch_bytes_at_capacity"].as_object_mut().unwrap();
                for (name, bytes) in scratch.iter_mut() {
                    let fixed = if name == "scratch" { 160 * 4 * 64 * 64 * 4 } else { 0 };
                    *bytes = ((bytes.as_u64().unwrap() - fixed) / 4096 * rows as u64 + fixed).into();
                }
            }
        }
    });
    // The three programs of a 16-bit chain have one limit.
    let kv_b = |name: &str| !name.ends_with("_fused") && ["kv_b_", "input_k512_", "output_n28672_", "output_n14336_"].iter().any(|part| name.contains(part));
    let core = |name: &str| !kv_b(name) && !name.ends_with("_a8") && !name.ends_with("_fused");
    let a8 = |name: &str| name.ends_with("q_b_swa_fitq_q4k6_a8");
    let cases: [(&dyn Fn(&str) -> bool, [usize; 2], DenseRows, Policy, &str); 3] = [
        (&kv_b, [511, 512], ROWS, Policy::Int8, "10.self_attn.kv_b_proj.weight: no usable program"),
        (&a8, [1984, 2048], ROWS, Policy::Int8, "10.self_attn.q_b_proj.weight: no usable INT8 prefill program"),
        (&core, [1599, 1600], DenseRows { prefill: 64, decode: 1600 }, Policy::Exact, "0.mlp.down_proj.weight: no usable program"),
    ];
    for (limit, [small, needed], rows, prefill, refused) in cases {
        let error = resolve_on(catalog(), &limited(limit, small), 1, rows, prefill).unwrap_err().to_string();
        assert!(error.contains(&format!("model.layers.{refused}")) && error.contains("capacity"), "{error}");
        resolve_on(catalog(), &limited(limit, needed), 1, rows, prefill).unwrap();
    }
}

/// The programs of a real export run a whole package on one and two cards, in the usual codes and in those the export
/// has besides.
#[test]
#[ignore = "requires CUTEAFD_DEPLOYMENT_TEST_PROGRAMS of an export with the Hy4-flash FITQ programs"]
fn exported_programs_run_a_whole_package() -> Result<()> {
    let programs: serde_json::Value = serde_json::from_slice(&std::fs::read(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?)?)?;
    let books: BTreeSet<_> = programs["families"]["dense_trellis_k6"]["row_policies"].as_array().unwrap().iter()
        .filter_map(|policy| policy["codebook"].as_str()).collect();
    for (code, book) in [("fq4", "fitq_t4"), ("fq4p5", "fitq_q3k4p5"), ("fq5", "fitq_q3k5"), ("fq5p5", "fitq_q3k5p5")] {
        if !books.contains(book) { continue; }
        println!("{code}");
        let (_dir, view) = coded(|_| Some(code));
        for (gpus, prefill) in [(1, Policy::Int8), (2, Policy::Int8), (1, Policy::Exact), (2, Policy::Exact)] {
            let real = resolve_view(&view, &programs, gpus, prefill)?;
            let fixture = resolve_view(&view, &fixture::programs_with(&[code], |_| {}), gpus, prefill)?;
            assert_eq!(real.programs, fixture.programs);
            for (real, fixture) in real.cards.iter().zip(&fixture.cards) {
                assert_eq!((&real.scratch, real.load_bytes), (&fixture.scratch, fixture.load_bytes));
            }
        }
    }
    // The INT8 decode programs, where the export has them.
    let int8 = programs["programs"].as_array().unwrap().iter().any(|entry| entry["name"] == "dense_trellis_k6_trellis_hy4f_shared_gate_up_stack_fitq_q4k6_a8_decode");
    for (code, book) in PAIR_BOOKS.into_iter().filter(|_| int8) {
        if !books.contains(book.trim_end_matches("_k8")) { continue; }
        println!("{code}, INT8 decode");
        let (_dir, view) = coded(|_| Some(code));
        for gpus in [1, 2] {
            let real = resolve_modes(&view, &programs, gpus, ROWS, INT8)?;
            let fixture = resolve_modes(&view, &whole_build(), gpus, ROWS, INT8)?;
            assert_eq!(real.programs, fixture.programs);
            assert!(real.cards.iter().zip(&fixture.cards).all(|(real, fixture)| (&real.scratch, &real.pairs) == (&fixture.scratch, &fixture.pairs)));
        }
    }
    for gpus in [1, 2] {
        for prefill in [Policy::Int8, Policy::Exact] {
            let (real, fixture) = (resolve_on(catalog(), &programs, gpus, ROWS, prefill)?, resolve(gpus, prefill));
            assert_eq!(real.programs, fixture.programs);
            for (real, fixture) in real.cards.iter().zip(&fixture.cards) {
                assert_eq!((&real.scratch, real.load_bytes), (&fixture.scratch, fixture.load_bytes));
            }
        }
    }
    Ok(())
}
