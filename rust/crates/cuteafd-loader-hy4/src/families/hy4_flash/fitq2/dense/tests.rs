use cuteafd_loader_placement::placement::AttentionPlacement;
use cuteafd_loader_placement::plan::checkpoint::CoreView;

use super::super::tests::{catalog, package};
use super::super::fixture;
use super::*;
use crate::placement::families::hy4_flash::layer_modes;

const ROWS: DenseRows = DenseRows { prefill: 2048, decode: 64 };

fn resolve_on(catalog: &Catalog, programs: &serde_json::Value, gpus: usize, rows: DenseRows, prefill: Policy) -> Result<DensePrograms> {
    let modes = layer_modes(&catalog.cfg, gpus, AttentionPlacement::Heads);
    DensePrograms::resolve(catalog, package().fitq2().unwrap(), programs, &modes, gpus, rows, prefill)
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
    let dense = DensePrograms::resolve(&mixed, view.fitq2().unwrap(), &fixture::programs(|_| {}), &modes, 1, ROWS, Policy::Int8)?;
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

/// The programs of a real export run a whole package on one and two cards.
#[test]
#[ignore = "requires CUTEAFD_DEPLOYMENT_TEST_PROGRAMS of an export with the Hy4-flash FITQ programs"]
fn exported_programs_run_a_whole_package() -> Result<()> {
    let programs = serde_json::from_slice(&std::fs::read(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?)?)?;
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
