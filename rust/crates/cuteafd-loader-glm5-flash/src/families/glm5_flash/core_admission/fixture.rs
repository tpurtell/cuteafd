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
    use super::super::core::expected;
    use cuteafd_loader_io::formats::fitq2::fixture::{
        FixtureLinearSpec, generate_sparse_checkpoint,
    };
    use cuteafd_loader_placement::plan::Checkpoint;
    let mut hf = cuteafd_loader_placement::plan::testing::glm5_flash_config(2);
    hf["text_config"]["vocab_size"] = json!(154880);
    let cfg = GlmNextConfig::from_hf(&hf)?;
    // Read the sign identities through the same manifest and inventory as placement.
    // The sparse generator writes real FITQ headers without materializing large weights.
    let inventory = |different: Option<&str>| -> Result<CoreInventory> {
        let dir = tempfile::tempdir()?;
        let mut signs = BTreeMap::new();
        let mut linears = Vec::new();
        for (name, shape) in expected(&cfg) {
            let layer = crate::plan::families::glm5_flash::fitq2::layer_leaf(&name)
                .map_or(-1, |(layer, _)| layer as i64);
            let mut sign_in = format!("input_{layer}_{}", shape[1]);
            if different.is_some_and(|suffix| name.ends_with(suffix)) {
                sign_in.push_str("_other");
            }
            signs.insert(sign_in.clone(), (shape[1], layer));
            linears.push(FixtureLinearSpec {
                record_name: name,
                layer,
                role: "proj".into(),
                shape: [shape[0], shape[1]],
                code: "fq6".into(),
                sign_in,
                shard: 0,
            });
        }
        let signs = signs
            .iter()
            .map(|(name, &(width, layer))| (name.as_str(), width, layer, 0))
            .collect::<Vec<_>>();
        generate_sparse_checkpoint(
            dir.path(),
            1,
            cfg.layers,
            Some(Some(128)),
            &signs,
            &linears,
            &[],
        );
        let config = dir.path().join("config.json");
        let generated: Value = serde_json::from_slice(&std::fs::read(&config)?)?;
        let mut config_glm = hf.clone();
        config_glm["quantization_config"] = generated["quantization_config"].clone();
        std::fs::write(&config, serde_json::to_vec(&config_glm)?)?;
        CoreInventory::from_checkpoint(&cfg, &Checkpoint::open(dir.path())?)
    };
    let core = inventory(None)?;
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
    for suffix in [
        Some("self_attn.v_proj.weight"),
        Some("mlp.up_proj.weight"),
        Some("mlp.shared_experts.up_proj.weight"),
        None,
    ] {
        let mut split = inventory(suffix)?;
        // Missing class evidence cannot be treated as a match, even when
        // all members lack it.
        if suffix.is_none() {
            split.sign_in.clear();
        }
        for ranks in [1, 2] {
            let plan = |fitq_decode| {
                CoreCharges::from_package(
                    &cfg,
                    &split,
                    cfg.layers,
                    ranks,
                    None,
                    64,
                    1,
                    64,
                    None,
                    false,
                    CorePrecision {
                        fitq_decode,
                        ..CorePrecision::EXACT
                    },
                    &[188, 188],
                    &manifest,
                )
            };
            plan(Policy::Exact)?;
            let err = plan(Policy::Int8).unwrap_err();
            assert!(
                format!("{err:#}").contains("sign_in"),
                "{suffix:?} TP{ranks}: {err:#}"
            );
        }
    }
    for ranks in [1, 2] {
        for (unit, rows, draft) in [
            (64, 64, None),
            (64, 64, Some(32)),
            (4096, 64, Some(32)),
            (64, 128, Some(32)),
        ] {
            let plan = |request: Request, m: &Value| {
                CoreCharges::from_package(
                    &cfg,
                    &core,
                    cfg.layers,
                    ranks,
                    None,
                    unit,
                    1,
                    rows,
                    draft,
                    false,
                    CorePrecision {
                        fitq_decode: request.opt_in().core,
                        ..CorePrecision::EXACT
                    },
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
            if rows == 64 {
                assert_eq!(plan(Request::INT8, &manifest)?, int8);
            }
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
                // Joined output spans all rows. The accumulator and INT8 scratch
                // only need one stripe, overlaid with the existing exact owners.
                let joined = (rows * n * 2).max(old["rotated"]);
                let accumulator = (64 * n * 4).max(old["accumulator"]);
                let route = expected_scratch.max(old["partial"]);
                assert_eq!(new["rotated"], joined);
                assert_eq!(new["accumulator"], accumulator);
                assert_eq!(new["a8_decode"], expected_scratch);
                let delta = joined as i128 - old["rotated"] as i128 + accumulator as i128
                    - old["accumulator"] as i128
                    + route as i128
                    - old["partial"] as i128;
                assert!(delta > 0, "rows={rows} ranks={ranks} delta={delta}");
                assert_eq!(
                    i128::from(after[rank].demand.bytes) - i128::from(before[rank].demand.bytes),
                    delta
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
