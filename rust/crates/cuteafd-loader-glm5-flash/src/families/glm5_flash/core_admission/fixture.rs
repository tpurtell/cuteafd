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
        // Only the dense gate/up pair gets a dedicated input program.
        // KDA QK and the shared expert use the same input as single projections.
        let dedicated = group.is_some() && k == 4096 && matches!(n, 24576 | 12288);
        let owner = if dedicated {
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
        let input = if dedicated {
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
        let counters = dedicated || (group.is_none() && owner == n);
        let mut geometry = json!({"abi_version":1,"fitq_abi":1,"input_features":k,"output_features":n,
            "bits":6,"codebook":book,"sharded_side":side,"rotation_count":1,"max_rows":64,
            "exact_row_cap":64,"input_dtype":"bf16","activation_precision":"int8_k128",
            "prequant_input":true,"counter_owner":counters});
        let pointers = if let Some(widths) = group {
            let output = format!("output_{stem}");
            geometry["output_widths"] = json!(widths);
            ensure!(widths.len() == 2, "expected a GLM Flash pair");
            add(
                output.clone(),
                vec!["input", "svh_0", "svh_1", "output"],
                2,
                64,
                json!({"max_rows":64,"exact_row_cap":64,
                "features":n,"output_dtype":"bf16","widths":widths}),
                json!({}),
            );
            stacks.push(json!({"stack":stem,"input_features":k,"output_widths":widths,"bits":6,"codebook":book,
                "input_program":input,"input_owner":owner,"core_program":core,"output_program":output}));
            vec!["payload_0", "payload_1", "scratch", "output"]
        } else {
            vec!["payload", "scratch", "output"]
        };
        add(
            core,
            pointers,
            2,
            64,
            geometry,
            json!({"scratch":fitq_a8_decode_core_scratch_bytes(64,k,n,counters)?}),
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
    let inventory = |different: Option<&str>| -> Result<(CoreInventory, CoreInventory)> {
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
            &[(
                "model.language_model.norm.weight",
                "BF16",
                vec![cfg.hidden],
                -1,
                "norm",
                0,
            )],
        );
        let config = dir.path().join("config.json");
        let generated: Value = serde_json::from_slice(&std::fs::read(&config)?)?;
        let mut config_glm = hf.clone();
        config_glm["quantization_config"] = generated["quantization_config"].clone();
        std::fs::write(&config, serde_json::to_vec(&config_glm)?)?;
        let checkpoint = Checkpoint::open(dir.path())?;
        let plain = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        let exact = CoreInventory::for_decode(&cfg, &checkpoint, Policy::Exact)?;
        let dense = CoreInventory::for_decode(&cfg, &checkpoint, Policy::Int8)?;
        assert!(plain.sign_in.is_empty() && exact.sign_in.is_empty());
        assert_eq!(
            plain.projections.keys().collect::<Vec<_>>(),
            dense.projections.keys().collect::<Vec<_>>()
        );
        assert!(!dense.sign_in.contains_key("model.language_model.norm"));
        Ok((exact, dense))
    };
    let (exact_core, core) = inventory(None)?;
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
        for n in [8192, 12288, 2048] {
            groups.push((4096, vec![n / ranks; 2]));
        }
    }
    let manifest = package(&cfg, &shapes, Some((4096, 154880)), &groups)?;
    // Isolate the KDA ingress so the wider dense gate/up allocation cannot
    // mask a stale QKV or missing QK reservation. V writes its own output.
    let mut kda = core.clone();
    kda.projections.retain(|stem, _| {
        ["q", "k", "v"]
            .iter()
            .any(|p| stem.ends_with(&format!("self_attn.{p}_proj")))
    });
    assert_eq!(kda.projections.len(), 3);
    // W = 8192 / ranks. QK joins 2W BF16 columns across R rows, the
    // accumulator holds 64 * 2W F32, and V needs at most R * W F32.
    // Add 65536 + 8 + 64 fixed bytes and max(4 * 4 * R * W split bytes,
    // 12_862_208 bytes of K4096, N12288 shared input scratch).
    for (ranks, rows, joined, accumulator, bytes) in [
        (1, 64, 2_097_152, 4_194_304, 19_219_272),
        (1, 128, 4_194_304, 4_194_304, 25_231_432),
        (2, 64, 1_048_576, 2_097_152, 16_073_544),
        (2, 128, 2_097_152, 2_097_152, 17_122_120),
    ] {
        let charges = CoreCharges::from_package(
            &cfg,
            &kda,
            cfg.layers,
            ranks,
            None,
            64,
            1,
            rows,
            None,
            false,
            CorePrecision {
                fitq_decode: Policy::Int8,
                ..CorePrecision::EXACT
            },
            &[188, 188],
            &manifest,
        )?;
        for rank in charges.ranks {
            let decoded = rank.decode.unwrap();
            assert_eq!(decoded.extents["rotated"], joined);
            assert_eq!(decoded.extents["accumulator"], accumulator);
            assert_eq!(decoded.extents["a8_decode"], 12_862_208);
            assert_eq!(decoded.bytes()?, bytes);
        }
    }
    for suffix in [
        Some("self_attn.k_proj.weight"),
        Some("self_attn.v_proj.weight"),
        Some("mlp.up_proj.weight"),
        Some("mlp.shared_experts.up_proj.weight"),
        None,
    ] {
        // An exact-only inventory has no classes. Passing it to dense INT8
        // admission must be rejected even when all members lack evidence.
        let split = match suffix {
            Some(_) => inventory(suffix)?.1,
            None => exact_core.clone(),
        };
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
            if suffix == Some("self_attn.v_proj.weight") {
                // V can always quantize its own input, even if Q and K stack.
                plan(Policy::Int8)?;
                continue;
            }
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
                    if request.opt_in().core.dense() {
                        &core
                    } else {
                        &exact_core
                    },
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
            // Independent per-rank byte totals for this two-layer fixture. Per
            // rank H = 16384 / ranks (MLA q_b and o), N = 24576 / ranks
            // (dense gate/up). Fixed overhead = 65536 alignment
            // + 8 table + 2 * H/128 scales. At R rows, exact uses 2*R*H
            // rotated, 4*R*H accumulator and 4*R*4096*(H/1024) split totals.
            // SparkInfer _fitq_a8_decode.a8d_scratch_layout(64,4096,N)
            // gives 262144 activations + 8192 factors + 8192 chain bytes
            // + 4*64*N*4 split totals + 4*N/64 counters (all 256-aligned).
            // At 64 rows INT8 owns these totals plus 2*R*N joined BF16 and
            // 4*64*N F32. At 128 the exact accumulator and split totals
            // already fit one stripe, so only the joined plane grows.
            let (exact_bytes, int8_bytes, scratch, joined, accumulator, delta) = match (ranks, rows)
            {
                (1, 64) => (
                    23_134_472, 34_948_872, 25_445_888, 3_145_728, 6_291_456, 11_814_400,
                ),
                (1, 128) => (
                    46_203_144, 48_300_296, 25_445_888, 6_291_456, 8_388_608, 2_097_152,
                ),
                (2, 64) => (
                    11_600_008, 17_646_472, 12_862_208, 1_572_864, 3_145_728, 6_046_464,
                ),
                (2, 128) => (
                    23_134_344, 24_182_920, 12_862_208, 3_145_728, 4_194_304, 1_048_576,
                ),
                _ => unreachable!(),
            };
            for rank in 0..ranks {
                let (a, b) = (&exact.ranks[rank], &int8.ranks[rank]);
                assert_eq!(a.prefill, b.prefill);
                assert_eq!(a.draft_head, b.draft_head);
                assert_eq!(b.draft_head.is_some(), rank == 0 && draft.is_some());
                assert_eq!(a.target_head, b.target_head);
                assert_eq!(a.decode.as_ref().unwrap().bytes()?, exact_bytes);
                let decoded = b.decode.as_ref().unwrap();
                assert_eq!(decoded.bytes()?, int8_bytes);
                assert_eq!(decoded.extents["rotated"], joined);
                assert_eq!(decoded.extents["accumulator"], accumulator);
                assert_eq!(decoded.extents["a8_decode"], scratch);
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
