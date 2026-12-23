//! CPU package fixture for the native GLM Flash layout and engine recorders.
use super::*;
use cuteafd_ffi::dense_trellis::{fitq_a8_decode_core_scratch_bytes, fitq_a8_decode_scratch_bytes};
use serde_json::{Value, json};

pub fn package(
    cfg: &GlmNextConfig,
    shapes: &[(usize, usize, usize)],
    head: Option<(usize, usize)>,
    groups: &[(usize, Vec<usize>)],
) -> Result<Value> {
    let book = "fitq_q4k6";
    let mut entries = BTreeMap::new();
    let mut add = |name: String,
                   pointers: Vec<&str>,
                   count: usize,
                   cap: usize,
                   geometry: Value,
                   scratch: Value| {
        let id = format!("dense_trellis_k6_{name}");
        entries.insert(id.clone(), json!({"name":id,"pointers":pointers.iter().map(|p|json!({"name":p})).collect::<Vec<_>>(),
            "scalars":vec![json!({"type":"int32"});count],"capacity_rows":cap,
            "geometry":geometry,"scratch_bytes_at_capacity":scratch}));
    };
    let mut policies = BTreeMap::new();
    let mut stacks = vec![];
    for (k, n, side, is_head) in shapes
        .iter()
        .map(|&(k, n, s)| (k, n, s, false))
        .chain(head.map(|(k, n)| (k, n, 1, true)))
    {
        let id = format!("k{k}_n{n}_s{side}");
        let input = format!("input_{k}");
        let native = format!("core_{id}");
        let output = format!("output_{id}");
        let mut policy = json!({"shape":id,"input_features":k,"output_features":n,"sharded_side":side,
            "bits":6,"codebook":book,"native_input":input,"native_program":native,"output_program":output});
        add(
            input,
            vec!["input", "suh", "rotated", "input_block_scales"],
            2,
            4096,
            json!({"features":k,"input_dtype":"bf16","k_order":"fitq2","max_rows":4096}),
            json!({}),
        );
        add(
            native,
            vec![
                "rotated_inputs",
                "payload",
                "input_block_scales",
                "partial",
                "output",
            ],
            3,
            4096,
            json!({"abi_version":1,"fitq_abi":1,"input_features":k,"output_features":n,"bits":6,
            "codebook":book,"sharded_side":side,"rotation_count":1,"max_rows":4096,"split_k_blocks":8,
            "splits":k.div_ceil(1024),"ctas_per_sm":4}),
            json!({"partial":4096*k.div_ceil(1024)*n*4}),
        );
        add(
            output,
            vec!["input", "svh", "output"],
            2,
            4096,
            json!({"features":n,"output_dtype":if is_head {"f32"} else {"bf16"},"max_rows":4096}),
            json!({}),
        );
        if !is_head {
            policy["a8_decode_input"] = json!(format!("a8_input_{k}"));
            policy["a8_decode_program"] = json!(format!("a8_{id}"));
        }
        policies.insert(id, policy);
    }
    for (k, n, side, group) in shapes.iter().map(|&(k, n, s)| (k, n, s, None)).chain(
        groups
            .iter()
            .map(|(k, widths)| (*k, widths.iter().sum(), 1, Some(widths))),
    ) {
        let owner = if group.is_some() {
            n
        } else {
            shapes
                .iter()
                .filter(|s| s.0 == k)
                .map(|s| s.1)
                .max()
                .unwrap()
        };
        let stem = if let Some(widths) = group {
            format!("stack_k{k}_n{n}_g{}", widths.len())
        } else {
            format!("k{k}_n{n}_s{side}")
        };
        let input = if group.is_some() {
            format!("input_{stem}")
        } else {
            format!("a8_input_{k}")
        };
        let core = format!("a8_{stem}");
        add(
            input.clone(),
            vec!["x", "suh", "scratch"],
            2,
            64,
            json!({"max_rows":64,"exact_row_cap":64,"input_features":k,"output_features":owner,
            "activation_precision":"int8_k128","codebook":book}),
            json!({"scratch":fitq_a8_decode_scratch_bytes(64,k,owner)?}),
        );
        let mut geometry = json!({"abi_version":1,"fitq_abi":1,"input_features":k,"output_features":n,
            "bits":6,"codebook":book,"sharded_side":side,"rotation_count":1,"max_rows":64,
            "exact_row_cap":64,"input_dtype":"bf16","activation_precision":"int8_k128",
            "prequant_input":true,"counter_owner":owner==n});
        let pointers = if let Some(widths) = group {
            let output = format!("output_{stem}");
            geometry["output_widths"] = json!(widths);
            let outputs = if widths.len() == 3 {
                vec!["input", "svh_0", "svh_1", "svh_2", "output"]
            } else {
                vec!["input", "svh_0", "svh_1", "output"]
            };
            add(
                output.clone(),
                outputs,
                2,
                64,
                json!({"max_rows":64,"exact_row_cap":64,
                "features":n,"output_dtype":"bf16","widths":widths}),
                json!({}),
            );
            stacks.push(json!({"stack":stem,"input_features":k,"output_widths":widths,"bits":6,"codebook":book,
                "input_program":input,"input_owner":owner,"core_program":core,"output_program":output}));
            if widths.len() == 3 {
                vec!["payload_0", "payload_1", "payload_2", "scratch", "output"]
            } else {
                vec!["payload_0", "payload_1", "scratch", "output"]
            }
        } else {
            vec!["payload", "scratch", "output"]
        };
        add(
            core,
            pointers,
            2,
            64,
            geometry,
            json!({"scratch":fitq_a8_decode_core_scratch_bytes(64,k,n,owner==n)?}),
        );
    }
    for ranks in [1, 2] {
        for decode in [true, false] {
            for name in route_stage_names(cfg, ranks, false, decode, 128) {
                entries.insert(name.clone(), json!({"name":name,"capacity_rows":4096,"geometry":{},"pointers":[],"scalars":[],"scratch_bytes_at_capacity":{}}));
            }
        }
    }
    Ok(
        json!({"families":{"dense_trellis_k6":{"abi_version":1,"fitq_abi":1,
        "row_policies":policies.into_values().collect::<Vec<_>>(),"a8_decode_stacks":stacks}},
        "programs":entries.into_values().collect::<Vec<_>>()}),
    )
}

#[cfg(test)]
#[test]
fn glmf_dense_int8_placement_charges_decode_only_for_one_and_two_rtx() -> Result<()> {
    use super::super::core::{CoreProjection, expected, split};
    use cuteafd_loader_io::{Exl3Codebook, formats::exl3_storage::FITQ_Q4K6};
    let mut hf = cuteafd_loader_placement::plan::testing::glm5_flash_config(2);
    hf["text_config"]["vocab_size"] = json!(154880);
    let cfg = GlmNextConfig::from_hf(&hf)?;
    let mut core = CoreInventory::default();
    for (name, shape) in expected(&cfg) {
        let stem = name.strip_suffix(".weight").unwrap();
        core.projections.insert(
            stem.into(),
            CoreProjection {
                stem: stem.into(),
                bits: FITQ_Q4K6,
                codebook: Exl3Codebook::FitqF32,
                shape: [shape[0], shape[1]],
                stored_outputs: shape[0],
                split: split(&cfg, stem).unwrap(),
                source_bytes: 0,
            },
        );
    }
    let mut shapes = vec![];
    let mut groups = vec![];
    for ranks in [1, 2] {
        for layer in 0..2 {
            for w in core.layer_weights(&cfg, layer, ranks, None)?[0].values() {
                shapes.push((
                    w.shape[1],
                    w.shape[0],
                    if w.side == TrellisSide::Input { 2 } else { 1 },
                ));
            }
        }
        for (n, count) in [(8192, 3), (12288, 2), (2048, 2)] {
            groups.push((4096, vec![n / ranks; count]));
        }
    }
    let manifest = package(&cfg, &shapes, Some((4096, 154880)), &groups)?;
    for ranks in [1, 2] {
        for (unit, draft) in [(64, None), (64, Some(32)), (4096, Some(32))] {
            let plan = |request: Request, m: &Value| {
                CoreCharges::from_package(
                    &cfg,
                    &core,
                    cfg.layers,
                    ranks,
                    None,
                    unit,
                    1,
                    64,
                    draft,
                    false,
                    CorePrecision::EXACT,
                    request.opt_in().core,
                    &[188, 188],
                    m,
                )
            };
            let exact = plan(Request::EXACT, &manifest)?;
            let int8 = plan(Request::CORE_INT8, &manifest)?;
            let before = exact.workspace(cfg.hidden, "selected native core")?;
            let after = int8.workspace(cfg.hidden, "selected native core")?;
            assert_eq!(after.len(), ranks);
            assert_eq!(plan(Request::AUTO, &manifest)?, exact);
            assert_eq!(plan(Request::INT8, &manifest)?, int8);
            let n = 24576 / ranks;
            let expected_scratch = fitq_a8_decode_scratch_bytes(64, 4096, n)?;
            for rank in 0..ranks {
                let (a, b) = (&exact.ranks[rank], &int8.ranks[rank]);
                assert_eq!(a.prefill, b.prefill);
                assert_eq!(a.draft_head, b.draft_head);
                assert_eq!(b.draft_head.is_some(), rank == 0 && draft.is_some());
                assert_eq!(a.target_head, b.target_head);
                let old = &a.decode.as_ref().unwrap().extents;
                let new = &b.decode.as_ref().unwrap().extents;
                assert_eq!(new["rotated"], 64 * n * 2);
                assert_eq!(new["accumulator"], 64 * n * 4);
                assert_eq!(new["a8_decode"], expected_scratch);
                let delta = 64 * n * 6 - old["rotated"] - old["accumulator"] + expected_scratch
                    - old["partial"];
                assert!(delta > 0);
                assert_eq!(
                    after[rank].demand.bytes - before[rank].demand.bytes,
                    delta as u64
                );
                assert_eq!(
                    after[rank].requests.iter().sum::<u64>(),
                    after[rank].demand.bytes
                );
                assert_eq!(b.receive_suffix, a.receive_suffix);
            }
            let mut broken = manifest.clone();
            broken["programs"]
                .as_array_mut()
                .unwrap()
                .retain(|p| !p["name"].as_str().unwrap().contains("a8_stack"));
            assert!(plan(Request::CORE_INT8, &broken).is_err());
            assert_eq!(plan(Request::EXACT, &broken)?, exact);
        }
    }
    Ok(())
}
