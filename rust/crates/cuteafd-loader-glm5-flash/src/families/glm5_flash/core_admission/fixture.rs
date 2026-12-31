//! CPU package fixture for the native GLM Flash layout and engine recorders.
use super::*;
use cuteafd_ffi::dense_trellis::{fitq_a8_decode_core_scratch_bytes, fitq_a8_decode_scratch_bytes};
use cuteafd_loader_io::formats::exl3_storage::{Exl3Codebook, FITQ_Q4K6, core_width};
use serde_json::{Value, json};

/// `shapes` and their stacks `groups` in each FITQ code of `markers`, and `head` in 16 bits.
pub fn package(
    cfg: &GlmNextConfig,
    markers: &[usize],
    shapes: &[(usize, usize, usize)],
    head: Option<(usize, usize)>,
    groups: &[(usize, Vec<usize>)],
) -> Result<Value> {
    // fq6 has the short names.
    let codes = markers
        .iter()
        .map(|&marker| {
            let book = Exl3Codebook::FitqF32.native_name(marker);
            let end = if marker == FITQ_Q4K6 { String::new() } else { format!("_{book}") };
            (book, core_width(marker), end)
        })
        .collect::<Vec<_>>();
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
    for ((k, n, side, is_head), (book, bits, end)) in shapes
        .iter()
        .map(|&(k, n, s)| (k, n, s, false))
        .chain(head.map(|(k, n)| (k, n, 1, true)))
        .flat_map(|shape| codes.iter().map(move |code| (shape, code)))
    {
        let id = format!("k{k}_n{n}_s{side}{end}");
        let input = format!("input_{k}");
        let native = format!("core_{id}");
        let output = format!("output_{id}");
        let mut policy = json!({"shape":id,"input_features":k,"output_features":n,"sharded_side":side,
            "bits":bits,"codebook":book,"native_input":input,"native_program":native,"output_program":output});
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
            json!({"abi_version":1,"fitq_abi":1,"input_features":k,"output_features":n,"bits":bits,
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
            policy["a8_decode_input"] = json!(format!("a8_input_{k}{end}"));
            policy["a8_decode_program"] = json!(format!("a8_{id}"));
        }
        policies.insert(id, policy);
    }
    let launches = shapes.iter().map(|&(k, n, s)| (k, n, s, None)).chain(
        groups
            .iter()
            .map(|(k, widths)| (*k, widths.iter().sum(), 1, Some(widths))),
    );
    for ((k, n, side, group), (book, bits, end)) in
        launches.flat_map(|launch| codes.iter().map(move |code| (launch, code)))
    {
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
            format!("stack_k{k}_n{n}_g{}{end}", widths.len())
        } else {
            format!("k{k}_n{n}_s{side}{end}")
        };
        let input = if dedicated {
            format!("input_{stem}")
        } else {
            format!("a8_input_{k}{end}")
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
            "bits":bits,"codebook":book,"sharded_side":side,"rotation_count":1,"max_rows":64,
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
            stacks.push(json!({"stack":stem,"input_features":k,"output_widths":widths,"bits":bits,"codebook":book,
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

/// The core of a package in the FITQ codes `code` gives for a tensor name, read for 16-bit and for INT8 decode. The
/// sparse generator writes real FITQ headers without materializing large weights, and the sign identities are read
/// through the same manifest and inventory as placement reads them.
#[cfg(test)]
fn coded_inventory(
    hf: &Value,
    cfg: &GlmNextConfig,
    sign: impl Fn(&str) -> &'static str,
    code: impl Fn(&str) -> &'static str,
) -> Result<(CoreInventory, CoreInventory)> {
    use super::super::core::expected;
    use cuteafd_loader_io::formats::fitq2::fixture::{
        FixtureLinearSpec, generate_sparse_checkpoint,
    };
    use cuteafd_loader_placement::plan::Checkpoint;
    let dir = tempfile::tempdir()?;
    let mut signs = BTreeMap::new();
    let mut linears = Vec::new();
    for (name, shape) in expected(cfg) {
        let layer = crate::plan::families::glm5_flash::fitq2::layer_leaf(&name)
            .map_or(-1, |(layer, _)| layer as i64);
        let sign_in = format!("input_{layer}_{}{}", shape[1], sign(&name));
        signs.insert(sign_in.clone(), (shape[1], layer));
        linears.push(FixtureLinearSpec {
            code: code(&name).into(),
            record_name: name,
            layer,
            role: "proj".into(),
            shape: [shape[0], shape[1]],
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
    let plain = CoreInventory::from_checkpoint(cfg, &checkpoint)?;
    let exact = CoreInventory::for_decode(cfg, &checkpoint, Policy::Exact)?;
    let dense = CoreInventory::for_decode(cfg, &checkpoint, Policy::Int8)?;
    assert!(plain.sign_in.is_empty() && exact.sign_in.is_empty());
    assert_eq!(
        plain.projections.keys().collect::<Vec<_>>(),
        dense.projections.keys().collect::<Vec<_>>()
    );
    assert!(!dense.sign_in.contains_key("model.language_model.norm"));
    Ok((exact, dense))
}

/// Every local shape of `core` on one and two cards, and the stacks of its gate/up and Q/K pairs.
#[cfg(test)]
fn launches(cfg: &GlmNextConfig, core: &CoreInventory) -> Result<(Vec<(usize, usize, usize)>, Vec<(usize, Vec<usize>)>)> {
    let mut shapes = vec![];
    let mut groups = vec![];
    for ranks in [1, 2] {
        for layer in 0..cfg.layers {
            for w in core.layer_weights(cfg, layer, ranks, None)?[0].values() {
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
    Ok((shapes, groups))
}

#[cfg(test)]
#[test]
fn glmf_dense_int8_prefill_names_partial_programs() -> Result<()> {
    let mut hf = cuteafd_loader_placement::plan::testing::glm5_flash_config(2);
    hf["text_config"]["vocab_size"] = json!(154880);
    let cfg = GlmNextConfig::from_hf(&hf)?;
    let (_, core) = coded_inventory(&hf, &cfg, |_| "", |_| "fq6")?;
    let (shapes, groups) = launches(&cfg, &core)?;
    let mut manifest = package(&cfg, &[FITQ_Q4K6], &shapes, Some((4096, 154880)), &groups)?;
    let admit = |manifest: &Value, request: cuteafd_loader_placement::plan::fitq_prefill::Request| {
        CoreCharges::from_package(&cfg, &core, cfg.layers, 1, None, 64, 1, 64, None, false,
            request.core_prefill(), &[188], manifest)
    };
    use cuteafd_loader_placement::plan::fitq_prefill::Request;
    assert!(admit(&manifest, Request::Auto).is_err());
    let mut specs = Vec::new();
    for row in manifest["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap() {
        if row["output_features"] == 154880 { continue; }
        let k = row["input_features"].as_u64().unwrap() as usize;
        let name = format!("{}_a8", row["native_program"].as_str().unwrap());
        row["a8_program"] = json!(name);
        let spec = json!({"name":format!("dense_trellis_k6_{name}"), "capacity_rows":4096,
            "pointers":(["x","suh","payload","scratch","output"].map(|name| json!({"name":name}))),
            "scalars":[{"type":"int32"},{"type":"int32"}],
            "scratch_bytes_at_capacity":{"scratch":cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096,k)?},
            "geometry":{"abi_version":1,"fitq_abi":1,"input_features":k,"output_features":row["output_features"],
                "bits":6,"codebook":"fitq_q4k6","sharded_side":row["sharded_side"],"rotation_count":1,
                "max_rows":4096,"exact_row_cap":4096,"input_dtype":"bf16","ctas_per_sm":4,
                "activation_precision":"int8_k128","fused_h128_ingress":true}});
        specs.push(spec);
    }
    manifest["programs"].as_array_mut().unwrap().extend(specs);
    admit(&manifest, Request::Auto)?;
    let rows = manifest["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap();
    // launches() lists the single-card geometries first.
    let (k, n, side) = shapes[0];
    let row = rows.iter_mut().find(|row| row["input_features"] == k && row["output_features"] == n
        && row["sharded_side"] == side).unwrap();
    let missing = row.as_object_mut().unwrap().remove("a8_program").unwrap();
    for req in [Request::Auto, Request::Int8] {
        let err = admit(&manifest, req).err().unwrap().to_string();
        assert!(err.contains("only some") && err.contains(missing.as_str().unwrap()), "{err}");
    }
    admit(&manifest, Request::Exact)?;
    Ok(())
}

#[cfg(test)]
#[test]
fn glmf_dense_int8_placement_charges_decode_only_for_one_and_two_rtx() -> Result<()> {
    let mut hf = cuteafd_loader_placement::plan::testing::glm5_flash_config(2);
    hf["text_config"]["vocab_size"] = json!(154880);
    let cfg = GlmNextConfig::from_hf(&hf)?;
    let inventory = |different: Option<&str>| {
        let sign = |name: &str| if different.is_some_and(|suffix| name.ends_with(suffix)) { "_other" } else { "" };
        coded_inventory(&hf, &cfg, sign, |_| "fq6")
    };
    let (exact_core, core) = inventory(None)?;
    let (shapes, groups) = launches(&cfg, &core)?;
    let manifest = package(&cfg, &[FITQ_Q4K6], &shapes, Some((4096, 154880)), &groups)?;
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
                err.is::<NoInt8>() && format!("{err:#}").contains("sign_in"),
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

/// The codes a build adds with `CUTEAFD_FITQ_DENSE_CODES`: code, marker, bytes of 16 x 16 values.
#[cfg(test)]
const EXTRA_CODES: [(&str, usize, usize); 14] = {
    use cuteafd_loader_io::formats::exl3_storage::{
        FITQ_FQ0P5, FITQ_FQ0P75, FITQ_FQ1, FITQ_FQ1P25, FITQ_FQ1P5, FITQ_FQ1P75, FITQ_FQ2,
        FITQ_Q3K2P5, FITQ_FQ3, FITQ_Q2K3P5, FITQ_Q3K4P5, FITQ_Q3K5, FITQ_Q3K5P5,
    };
    [
        ("fq5p5", FITQ_Q3K5P5, 176),
        ("fq5", FITQ_Q3K5, 160),
        ("fq4p5", FITQ_Q3K4P5, 144),
        ("fq4", 4, 128),
        ("fq3p5", FITQ_Q2K3P5, 112),
        ("fq3", FITQ_FQ3, 96),
        ("fq2p5", FITQ_Q3K2P5, 80),
        ("fq2", FITQ_FQ2, 64),
        ("fq1p75", FITQ_FQ1P75, 56),
        ("fq1p5", FITQ_FQ1P5, 48),
        ("fq1p25", FITQ_FQ1P25, 40),
        ("fq1", FITQ_FQ1, 32),
        ("fq0p75", FITQ_FQ0P75, 24),
        ("fq0p5", FITQ_FQ0P5, 16),
    ]
};

/// Core and head in one code need the scratch they need in fq6, in 16 bits and in INT8, and their own programs.
/// Matrices in several codes run beside each other, and only those of one code share an INT8 launch.
#[cfg(test)]
#[test]
fn the_core_and_the_head_may_have_any_dense_code() -> Result<()> {
    let mut hf = cuteafd_loader_placement::plan::testing::glm5_flash_config(2);
    hf["text_config"]["vocab_size"] = json!(154880);
    let cfg = GlmNextConfig::from_hf(&hf)?;
    let charge = |core: &(CoreInventory, CoreInventory), manifest: &Value, ranks, rows, decode: Policy| {
        cuteafd_ffi::program_index::without_search(|| CoreCharges::from_package(
            &cfg,
            if decode.dense() { &core.1 } else { &core.0 },
            cfg.layers,
            ranks,
            None,
            4096,
            1,
            rows,
            Some(32),
            false,
            CorePrecision {
                fitq_decode: decode,
                ..CorePrecision::EXACT
            },
            &[188, 188],
            manifest,
        ))
    };
    let fq6 = coded_inventory(&hf, &cfg, |_| "", |_| "fq6")?;
    let (shapes, groups) = launches(&cfg, &fq6.1)?;
    let build = |markers: &[usize]| package(&cfg, markers, &shapes, Some((4096, 154880)), &groups);
    let default = build(&[FITQ_Q4K6, 8])?;
    for (code, marker, tile) in EXTRA_CODES {
        let book = Exl3Codebook::FitqF32.native_name(marker);
        let core = coded_inventory(&hf, &cfg, |_| "", |_| code)?;
        let manifest = build(&[marker])?;
        for (ranks, rows, decode) in [1, 2].into_iter().flat_map(|ranks| {
            [64, 128].into_iter().flat_map(move |rows| {
                [Policy::Exact, Policy::Int8].map(|decode| (ranks, rows, decode))
            })
        }) {
            let base = charge(&fq6, &default, ranks, rows, decode)?;
            let charges = charge(&core, &manifest, ranks, rows, decode)?;
            for (rank, base) in charges.ranks.iter().zip(&base.ranks) {
                assert_eq!(rank.allocations, base.allocations, "{code} on {ranks}");
                assert_eq!(rank.decode, base.decode, "{code} on {ranks}");
                assert_eq!(rank.target_head, base.target_head, "{code} on {ranks}");
                assert_eq!(rank.draft_head, base.draft_head, "{code} on {ranks}");
                for weight in &rank.body {
                    let [n, k] = weight.shape;
                    assert_eq!(weight.bytes, n * k / 256 * tile + 4 * n + 2 * (n + k), "{code}: {}", weight.stem);
                }
            }
            let named = charges.programs.iter().map(|name| name.replace(&format!("_{book}"), ""));
            assert_eq!(named.collect::<Vec<_>>(), base.programs, "{code} on {ranks}");
        }
        // The build option, with the matrix that needs it; no other code is in the package.
        let error = format!("{:#}", charge(&core, &default, 1, 64, Policy::Exact).unwrap_err());
        assert!(
            error.starts_with("model.language_model.layers.0.")
                && error.contains(&format!("no installed dense trellis program ({book} K"))
                && error.contains(&format!("A build with CUTEAFD_FITQ_DENSE_CODES=\"{code}\" has the programs")),
            "{error}"
        );
    }

    // K in another code than Q leaves no stack for either; the FFN pairs keep theirs.
    let mixed = coded_inventory(&hf, &cfg, |_| "", |name| match name {
        "lm_head.weight" => "fq4",
        name if name.ends_with(".k_proj.weight") => "fq5p5",
        name if name.contains(".mlp.") => "fq4p5",
        _ => "fq5",
    })?;
    let markers = EXTRA_CODES.map(|(_, marker, _)| marker);
    let manifest = build(&markers)?;
    for ranks in [1, 2] {
        let int8 = charge(&mixed, &manifest, ranks, 64, Policy::Int8)?;
        let stacks = int8.programs.iter().filter(|name| name.contains("_a8_stack_")).collect::<Vec<_>>();
        assert_eq!(stacks.len(), 2, "{stacks:?}");
        assert!(stacks.iter().all(|name| name.ends_with("_fitq_q3k4p5")), "{stacks:?}");
        for book in ["fitq_q3k5", "fitq_q3k5p5", "fitq_q3k4p5"] {
            assert!(int8.programs.contains(&format!("dense_trellis_k6_a8_input_4096_{book}")), "{book}");
        }
        let exact = charge(&mixed, &manifest, ranks, 64, Policy::Exact)?;
        assert!(exact.programs.iter().all(|name| !name.contains("_a8_")));
        assert!(exact.programs.contains(&"dense_trellis_k6_core_k4096_n154880_s1_fitq_t4".to_owned()));
    }
    // A build with a part of the codes: the option names them all, so one more build is enough.
    let error = format!("{:#}", charge(&mixed, &build(&markers[1..])?, 1, 64, Policy::Exact).unwrap_err());
    assert!(
        error.contains(".self_attn.k_proj: no installed")
            && error.contains("CUTEAFD_FITQ_DENSE_CODES=\"fq4;fq4p5;fq5;fq5p5\""),
        "{error}"
    );
    // Without INT8 decode programs for one code, 16 bits still run.
    let mut manifest = manifest;
    for policy in manifest["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap() {
        if policy["codebook"] == "fitq_q3k5p5" {
            policy.as_object_mut().unwrap().retain(|key, _| !key.starts_with("a8_decode"));
        }
    }
    let error = format!("{:#}", charge(&mixed, &manifest, 1, 64, Policy::Int8).unwrap_err());
    assert!(
        error.contains(".self_attn.k_proj (fitq_q3k5p5 ") && error.contains("only some")
            && error.contains("glmf in CUTEAFD_FITQ_A8_DECODE")
            && error.contains("EXL3_DECODE=exact"),
        "{error}"
    );
    charge(&mixed, &manifest, 1, 64, Policy::Exact)?;
    Ok(())
}

/// The dense programs of a real export run the core and the head in each code it has, in 16 bits and in INT8.
#[cfg(test)]
#[test]
#[ignore = "requires CUTEAFD_DEPLOYMENT_TEST_PROGRAMS of an export with the GLM Flash FITQ and INT8 decode programs"]
fn exported_programs_run_every_dense_code() -> Result<()> {
    let path = std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?;
    let mut manifest: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let mut hf = cuteafd_loader_placement::plan::testing::glm5_flash_config(2);
    hf["text_config"]["vocab_size"] = json!(154880);
    let cfg = GlmNextConfig::from_hf(&hf)?;
    // The export has the dense programs alone: take the others' records from the fixture.
    let others = package(&cfg, &[], &[], None, &[])?["programs"].take();
    let programs = manifest["programs"].as_array_mut().unwrap();
    let have = programs.iter().map(|p| p["name"].clone()).collect::<Vec<_>>();
    programs.extend(others.as_array().unwrap().iter().filter(|p| !have.contains(&p["name"])).cloned());
    let mut checked = 0;
    for (code, marker) in [("fq6", FITQ_Q4K6), ("plain8", 8)]
        .into_iter()
        .chain(EXTRA_CODES.map(|(code, marker, _)| (code, marker)))
    {
        let book = Exl3Codebook::FitqF32.native_name(marker);
        let policies = manifest["families"]["dense_trellis_k6"]["row_policies"].as_array().unwrap();
        if !policies.iter().any(|policy| policy["codebook"] == book) {
            println!("{code}: not in this export");
            continue;
        }
        let (exact, dense) = coded_inventory(&hf, &cfg, |_| "", |_| code)?;
        for ranks in [1, 2] {
            for rows in [64, 128] {
                for (core, fitq_decode) in [(&exact, Policy::Exact), (&dense, Policy::Int8)] {
                    let precision = CorePrecision {
                        fitq: Policy::Int8,
                        fitq_decode,
                        ..CorePrecision::EXACT
                    };
                    let charges = CoreCharges::from_package(
                        &cfg, core, cfg.layers, ranks, None, 4096, 1, rows, Some(32), false, precision, &[188, 188], &manifest,
                    )
                    .with_context(|| format!("{code} on {ranks} cards, {rows} rows, {fitq_decode:?}"))?;
                    let stacks = charges.programs.iter().filter(|name| name.contains("_stack_") && name.contains(book)).count();
                    // KDA QK, dense and shared gate/up; the dense pair has an input step of its own.
                    assert_eq!(stacks, if fitq_decode.dense() { 4 } else { 0 }, "{code} on {ranks}: {:?}", charges.programs);
                }
            }
        }
        checked += 1;
        println!("{code}: checked");
    }
    ensure!(checked > 0, "the export has no FITQ code");
    Ok(())
}

/// Prints what a real export's core asks of each of two cards in 16 bits and in INT8, for a body in fq6 as the published
/// 4 bpw packages have it for the most part, with the MLA layers split over the cards and whole on one.
#[cfg(test)]
#[test]
#[ignore = "requires CUTEAFD_DEPLOYMENT_TEST_PROGRAMS of a GLM Flash coordinator build with INT8 decode programs"]
fn exported_core_workspace_in_16_bits_and_int8() -> Result<()> {
    let path = std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?;
    let manifest: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let mut hf = cuteafd_loader_placement::plan::testing::glm5_flash_config(45);
    hf["text_config"]["vocab_size"] = json!(154880);
    let cfg = GlmNextConfig::from_hf(&hf)?;
    let (exact, dense) = coded_inventory(&hf, &cfg, |_| "", |_| "fq6")?;
    for rows in [64, 128] {
        dense.check_int8_decode(&cfg, 2, rows, &manifest)?;
        for owners in [None, Some(vec![0; cfg.layers])] {
            let bytes = |core, fitq_decode| -> Result<_> {
                let precision = CorePrecision { fitq: Policy::Int8, fitq_decode, ..CorePrecision::EXACT };
                CoreCharges::from_package(&cfg, core, cfg.layers, 2, owners.as_deref(), 4096, 1, rows, None, false,
                    precision, &[188, 188], &manifest)?.owned_bytes(cfg.hidden)
            };
            println!("{rows} rows, MLA {}: {:?} at 16 bits, {:?} in INT8", if owners.is_some() { "whole" } else { "split" },
                bytes(&exact, Policy::Exact)?, bytes(&dense, Policy::Int8)?);
        }
    }
    Ok(())
}
