//! Native expert geometry, two routed layers and sparse checkpoint files.
use super::*;
use cuteafd_loader_glm5_flash::{
    plan::testing::glm5_flash_vision_tensors,
    families::glm5_flash::GlmNextConfig, placement::families::glm5_flash::fixture::inputs,
};
use cuteafd_loader_io::formats::fitq2::fixture::{FixtureLinearSpec, generate_sparse_checkpoint};
use cuteafd_loader_placement::{
    placement::{Baseline, OnboardSetting, inventory, planner::Location},
    plan::{checkpoint::CoreView, fitq_prefill::Policy},
};
use cuteafd_loader_plan::plan::{ExpertPlacement, MediaMode, PlanOptions, layout::LayoutOptions};
use serde_json::json;
use std::path::Path;

/// The host of whole plans, so that they do not depend on what else runs on the machine.
const HOST: (u64, u64) = cuteafd_loader_plan::plan::testing::SimulatedHost::raptor().host_ram;

pub(super) fn checkpoint(dir: &Path) -> Result<()> {
    checkpoint_with_routed(dir, [43, 44])
}

fn checkpoint_with_routed(dir: &Path, routed: [i64; 2]) -> Result<()> {
    checkpoint_with_routed_codes(
        dir,
        &[(routed[0], &["fq2", "fq3"]), (routed[1], &["fq2", "fq3"])],
    )
}

/// Generate a native-geometry (`H=4096, I=2048, E=288, topk=8, 45 layers`) sparse GLM Flash
/// FITQ 2.0 fixture checkpoint via the repo generator (`generate_sparse_checkpoint`, zero
/// synthetic `np.zeros` fixtures) with explicit per-layer routed expert codes.
fn checkpoint_with_routed_codes(dir: &Path, routed: &[(i64, &[&str])]) -> Result<()> {
    generate_target(dir, routed, None)
}

fn generate_target(dir: &Path, routed: &[(i64, &[&str])], full: Option<&GlmNextConfig>) -> Result<()> {
    generate_target_with_head(dir, routed, full, Some(("fq6", [8192, 4096])), usize::MAX)
}

fn target_config_json(routed: &[(i64, &[&str])], quantization_config: serde_json::Value, full: bool) -> serde_json::Value {
    let mut attention = vec!["linear_attention"; 44];
    attention.push("deepseek_sparse_attention");
    let mut mlp = vec!["dense"; 45];
    for &(layer, _) in routed {
        mlp[layer as usize] = "sparse";
    }
    let config = json!({
        "architectures":["Glm5NextForConditionalGeneration"],"model_type":"glm5_next","quantization_config":quantization_config,
        "num_hidden_layers":45,"mlp_layer_types":mlp,"layer_types":attention,
        "hidden_size":4096,"vocab_size":8192,"intermediate_size":2048,"n_routed_experts":288,
        "num_experts_per_tok":8,"moe_intermediate_size":2048,"swiglu_limit":10.0,
        "hc_mult":4,"mla_use_nope":true,"num_attention_heads":2,"q_lora_rank":256,
        "kv_lora_rank":512,"qk_nope_head_dim":128,"v_head_dim":128,"index_topk":64,
        "index_head_dim":128,"index_n_heads":2,"index_kpool":4,
        "linear_attn_config":{"num_heads":16,"head_dim":128,"short_conv_kernel_size":4,"gate_lower_bound":-5.0}
    });
    if full {
        json!({
            "architectures": config["architectures"], "model_type":"glm5_next",
            "quantization_config": config["quantization_config"], "text_config": config,
            "vision_config": {
                "depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,
                "out_hidden_size":4096,"patch_size":14,"temporal_patch_size":2,"spatial_merge_size":2,
                "projection_intermediate_size":10240,"in_channels":3,"attention_bias":true,
                "hidden_act":"silu","rms_norm_eps":1e-5,"swiglu_limit":10.0
            }
        })
    } else { config }
}

fn target_config(routed: &[(i64, &[&str])]) -> Result<GlmNextConfig> {
    GlmNextConfig::from_hf(&target_config_json(routed, json!({}), false))
}

fn generate_target_with_head(dir: &Path, routed: &[(i64, &[&str])], full: Option<&GlmNextConfig>, head: Option<(&str, [usize; 2])>, tower: usize)
    -> Result<()> {
    let mut linears: Vec<_> = head.map(|(code, shape)| FixtureLinearSpec {
        record_name: "lm_head.weight".into(),
        layer: -1,
        role: "proj".into(),
        shape,
        code: code.into(),
        sign_in: if shape[1] == 4096 { "hidden" } else { "intermediate" }.into(),
        shard: 0,
    }).into_iter().collect();
    for &(layer, codes) in routed {
        for expert in 0..288 {
            let code = codes[expert % codes.len()];
            for (leaf, shape, sign) in [
                ("gate_proj", [2048, 4096], "hidden"),
                ("up_proj", [2048, 4096], "hidden"),
                ("down_proj", [4096, 2048], "intermediate"),
            ] {
                linears.push(FixtureLinearSpec {
                    record_name: format!("model.layers.{layer}.mlp.experts.{expert}.{leaf}.weight"),
                    layer,
                    role: "proj".into(),
                    shape,
                    code: code.into(),
                    sign_in: sign.into(),
                    shard: 0,
                });
            }
        }
    }
    let mut tensors = Vec::new();
    for layer in 0..44 {
        for (leaf, dtype, shape) in [
            ("f_a_proj.weight", "BF16", vec![128, 4096]),
            ("g_a_proj.weight", "BF16", vec![128, 4096]),
            ("b_proj.weight", "BF16", vec![16, 4096]),
            ("f_b_proj.weight", "BF16", vec![2048, 128]),
            ("g_b_proj.weight", "BF16", vec![2048, 128]),
            ("q_conv1d.weight", "BF16", vec![2048, 1, 4]),
            ("k_conv1d.weight", "BF16", vec![2048, 1, 4]),
            ("v_conv1d.weight", "BF16", vec![2048, 1, 4]),
            ("dt_bias", "F32", vec![2048]),
            ("A_log", "F32", vec![16]),
            ("o_norm.weight", "BF16", vec![128]),
        ] {
            tensors.push((
                format!("model.language_model.layers.{layer}.self_attn.{leaf}"),
                dtype,
                shape,
                layer,
            ));
        }
    }
    for (leaf, shape) in [
        ("q_a_layernorm.weight", vec![256]),
        ("kv_a_layernorm.weight", vec![512]),
        ("kv_b_proj.weight", vec![512, 512]),
        ("indexer.wq_b.weight", vec![256, 256]),
        ("indexer.wk.weight", vec![128, 4096]),
        ("indexer.weights_proj.weight", vec![2, 4096]),
        ("indexer.index_kpool_compress_gate", vec![128, 4096]),
        ("indexer.k_norm.weight", vec![128]),
        ("indexer.k_norm.bias", vec![128]),
        ("indexer.index_kpool_compress_ape", vec![4, 128]),
    ] {
        tensors.push((
            format!("model.language_model.layers.44.self_attn.{leaf}"),
            "BF16",
            shape,
            44,
        ));
    }
    let mut signs = vec![("hidden", 4096, 44, 0), ("intermediate", 2048, 44, 0)];
    if let Some(cfg) = full {
        signs.push(("mla", 256, 44, 0));
        for (record_name, shape) in cuteafd_loader_glm5_flash::families::glm5_flash::core::expected(cfg) {
            if record_name == "lm_head.weight" { continue; }
            let layer = record_name.split('.').nth(3).unwrap().parse()?;
            linears.push(FixtureLinearSpec {
                record_name, layer, role: "proj".into(), shape: [shape[0], shape[1]],
                code: "fq6".into(), shard: 0,
                sign_in: match shape[1] { 4096 => "hidden", 2048 => "intermediate", 256 => "mla", _ => unreachable!() }.into(),
            });
        }
        tensors.extend(cuteafd_loader_glm5_flash::plan::families::glm5_flash::glm_flash_vision_tensors()
            .into_iter().take(tower).map(|(name, shape)| (format!("model.visual.{name}"), "BF16", shape, -1)));
        tensors.push(("model.language_model.norm.weight".into(), "BF16", vec![cfg.hidden], -1));
        for layer in 0..cfg.layers {
            runtime::raw_operands(cfg, layer, |_, name, shape, _| {
                tensors.push((name.into(), "BF16", shape.to_vec(), layer as i64));
                Ok(())
            })?;
        }
    }
    let mut exact: Vec<_> = tensors
        .iter()
        .map(|(name, dtype, shape, layer)| {
            (name.as_str(), *dtype, shape.clone(), *layer, "native", 0)
        })
        .collect();
    exact.push((
        "model.language_model.embed_tokens.weight",
        "BF16",
        vec![8192, 4096],
        -1,
        "embedding",
        0,
    ));
    generate_sparse_checkpoint(
        dir,
        1,
        45,
        Some(Some(128)),
        &signs,
        &linears,
        &exact,
    );
    let path = dir.join("config.json");
    let generated: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    let config = target_config_json(routed, generated["quantization_config"].clone(), full.is_some());
    std::fs::write(path, serde_json::to_vec(&config)?)?;
    Ok(())
}

#[test]
fn glmf_fitq2_spark_only() -> Result<()> {
    use cuteafd_core::memory_layout::{Category, DriverPageTableModel};
    use cuteafd_loader_placement::{
        formats::fitq2::ExpertTileOrder,
        placement::{Onboard, planner as p},
    };
    let dir = tempfile::tempdir()?;
    checkpoint(dir.path())?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    let spark = tempfile::tempdir()?;
    crate::shared::placement::fitq2_fixture::write_spark_fitq2_slot_package(
        spark.path(),
        cuteafd_core::ExpertGeometry::GLM5_FLASH,
        2,
        1,
        cuteafd_loader_io::formats::fitq2::slots::SlotClass::M,
        ExpertTileOrder::InputMajor,
        &[1, 80, 128, 256],
        "bf16",
        false,
    )?;
    let run = |cap| {
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.spark_ranks = 2;
        input.onboard = Onboard::Layers(0);
        input.prefill_rows = 256;
        input.prefill_lanes = 2;
        input.expert_workspace = 0;
        input.tp2_workspace = [0; 2];
        input.drafter_bytes = 0;
        input.drafter_weights.0 = 0;
        let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30)
            .with_spark_capacities(vec![96 << 30, cap]);
        admit_split(
            &view,
            input,
            188,
            &[1, 0],
            None,
            &[spark.path(); 2],
            Policy::Exact,
            process,
        )
    };
    let (admitted, _, workers) = run(96 << 30)?;
    assert!(admitted.working.rtx_layers.is_empty());
    assert_eq!(admitted.working.spark_layers, [43, 44]);
    assert!(admitted.fitq2_workspace.is_none());
    let facts = &admitted.solved.facts;
    assert!(
        !facts
            .allocations
            .iter()
            .any(|a| a.group == "FITQ RTX workspace")
    );
    let (_, assignments) = workers.admitted();
    let workspace = workers.execution_owners().unwrap();
    for rank in 0..2 {
        let location = p::Location {
            device: p::Device::Spark(rank as u8),
            domain: p::Domain::Managed,
        };
        let owners: Vec<_> = facts
            .allocations
            .iter()
            .filter(|a| a.location == location)
            .collect();
        let arena = owners
            .iter()
            .find(|a| a.category == Category::Experts)
            .unwrap();
        assert_eq!(arena.bytes, assignments[rank].resident_bytes);
        assert_eq!(arena.lifetime, p::Lifetime::RESIDENT);
        assert!(
            facts
                .resident_weights
                .iter()
                .any(|w| w.id == arena.id && w.weights.0 == arena.bytes)
        );
        let mapping = facts
            .driver_page_tables
            .iter()
            .find(|m| m.backing == arena.id)
            .unwrap();
        assert_eq!(mapping.model, DriverPageTableModel::Sm121Arena);
        assert_eq!(mapping.mapped_bytes, arena.bytes);
        assert!(owners.iter().any(|a| a.group == "FITQ Spark expert reader"
            && a.lifetime.last == p::Phase::Load
            && a.bytes > 0));
        let serve = owners
            .iter()
            .filter(|a| a.lifetime == p::Lifetime::TARGET)
            .map(|a| a.bytes)
            .sum::<u64>();
        assert_eq!(serve, assignments[rank].io.serve_owners(workspace[rank])?);
    }
    // The coordinator also prices process residency, which the worker's live
    // free-memory check excludes. Exercise the combined solver at its boundary.
    let cap = admitted
        .solved
        .phases
        .iter()
        .filter(|row| row.budget == "spark1")
        .map(|row| row.owned + row.opaque)
        .max()
        .unwrap();
    run(cap)?;
    assert!(run(cap - 1).is_err());
    Ok(())
}

#[test]
fn glmf_fitq2_split_validates_ownership_before_package_io() -> Result<()> {
    use cuteafd_loader_placement::placement::Onboard::{Auto, Layers};
    let dir = tempfile::tempdir()?;
    checkpoint(dir.path())?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    let absent = dir.path().join("absent");
    for (onboard, supplied, expected) in [
        (Auto, false, "requires a pinned RTX prefix"),
        (Auto, true, "requires a pinned RTX prefix"),
        (Layers(2), true, "missing FITQ Spark suffix"),
        (Layers(3), false, "missing FITQ Spark suffix"),
        (Layers(0), true, "unexpected RTX package"),
        (Layers(1), false, "missing RTX package"),
    ] {
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.onboard = onboard;
        input.spark_ranks = 2;
        let error = admit_split(
            &view,
            input,
            188,
            &[1, 0],
            supplied.then_some(absent.as_path()),
            &[absent.as_path(); 2],
            Policy::Exact,
            ProcessOwners::new((512 << 30, 512 << 30), 8 << 30),
        )
        .err()
        .context("accepted invalid FITQ split")?;
        assert!(
            error.to_string().contains(expected),
            "{onboard:?}, package={supplied}: {error:#}"
        );
    }
    Ok(())
}

#[test]
fn glmf_fitq2_auto_selects_only_the_admitted_prefix_and_suffix() -> Result<()> {
    use cuteafd_loader_placement::{
        formats::fitq2::ExpertTileOrder,
        placement::{Onboard, ResidentWeights, planner as p},
    };
    let dir = tempfile::tempdir()?;
    checkpoint(dir.path())?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    let absent = dir.path().join("absent");
    for (onboard, ranks, packages, expected) in [
        (Onboard::Layers(1), 2, 2, "requires Auto and Spark ranks"),
        (Onboard::Auto, 0, 0, "requires Auto and Spark ranks"),
        (Onboard::Auto, 2, 1, "missing per-rank FITQ Spark package"),
    ] {
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.onboard = onboard;
        input.spark_ranks = ranks;
        let error = admit_auto(
            &view,
            input,
            188,
            &[1, 0],
            &absent,
            &[absent.as_path(); 2][..packages],
            Policy::Exact,
            ProcessOwners::new((512 << 30, 512 << 30), 8 << 30),
        )
        .err()
        .context("accepted invalid automatic split")?;
        assert!(error.to_string().contains(expected), "{error:#}");
    }
    let spark = tempfile::tempdir()?;
    let rtx = tempfile::tempdir()?;
    let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    let class = cuteafd_loader_io::formats::fitq2::slots::SlotClass::M;
    let order = ExpertTileOrder::InputMajor;
    crate::shared::placement::fitq2_fixture::write_spark_fitq2_slot_package(
        spark.path(),
        geometry,
        2,
        1,
        class,
        order,
        &[1, 80, 128, 256],
        "bf16",
        false,
    )?;
    crate::shared::experts::rtx::exl3::fitq2::fixture::write_rtx_slot_package(
        rtx.path(),
        geometry,
        2,
        class,
        order,
        [12, 0],
        "fp32",
        &[1, 80, 128, 256],
        true,
        false,
    )?;
    let run = |waves, limit, cap| {
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.spark_ranks = 2;
        input.onboard = Onboard::Auto;
        input.prefill_rows = 256;
        input.prefill_lanes = waves;
        input.expert_workspace = 0;
        input.tp2_workspace = [0; 2];
        input.drafter_weights.0 = 0;
        input.drafter_bytes = 0;
        input.resident_weight_limit = limit;
        let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30)
            .with_spark_capacities(vec![96 << 30, cap]);
        admit_auto(
            &view,
            input,
            188,
            &[1, 0],
            rtx.path(),
            &[spark.path(); 2],
            Policy::Exact,
            process,
        )
    };
    // Two waves need at least one real Spark layer. The solver can place
    // layer 43 locally even when the full Spark inventory exceeds capacity.
    let (mut mixed, _, workers) = run(2, None, 96 << 30)?;
    let (_, specs) = routed::prepare(&mixed, &[1, 0], rtx.path())?;
    assert!(routed::prepare(&mixed, &[0, 1], rtx.path()).is_err());
    let mut retained = mixed
        .solved
        .facts
        .allocations
        .iter()
        .filter(|a| {
            a.location == p::Location::coordinator(0)
                && (a.category == cuteafd_core::memory_layout::Category::Experts
                    || a.group == "FITQ RTX workspace")
        })
        .cloned()
        .collect::<Vec<_>>();
    specs[0].verify(retained.clone())?;
    // Preserve the total while moving one byte between distinct physical owners.
    let mut scratch = retained
        .iter_mut()
        .filter(|a| a.group == "FITQ RTX workspace");
    scratch.next().unwrap().bytes += 1;
    scratch.next().unwrap().bytes -= 1;
    assert!(specs[0].verify(retained).is_err());
    mixed.placement.tp2.as_mut().unwrap().peak_bytes[1] += 1;
    assert!(routed::prepare(&mixed, &[1, 0], rtx.path()).is_err());
    mixed.placement.tp2.as_mut().unwrap().peak_bytes[1] -= 1;
    mixed.fitq2_workspace.as_mut().unwrap().requests.swap(0, 1);
    assert!(routed::prepare(&mixed, &[1, 0], rtx.path()).is_err());
    mixed.fitq2_workspace.as_mut().unwrap().requests.swap(0, 1);
    assert_eq!(mixed.working.rtx_layers, [43]);
    assert_eq!(workers.unwrap().admitted().0, [44]);
    let cap = mixed
        .solved
        .phases
        .iter()
        .filter(|row| row.budget == "spark1")
        .map(|row| row.owned + row.opaque)
        .max()
        .unwrap();
    let (tight, _, _) = run(2, None, cap)?;
    assert_eq!(tight.working, mixed.working);
    assert!(run(2, None, cap - 1).is_err());

    // A coordinator weight limit can leave both routed layers on Sparks.
    let limit = Some(ResidentWeights(512 << 20));
    let (remote, _, workers) = run(2, limit, 96 << 30)?;
    assert!(remote.working.rtx_layers.is_empty());
    assert!(routed::prepare(&remote, &[1, 0], &absent).is_err());
    assert!(remote.fitq2_workspace.is_none());
    assert_eq!(workers.unwrap().admitted().0, [43, 44]);
    assert!(
        !remote
            .solved
            .facts
            .allocations
            .iter()
            .any(|a| a.group == "FITQ RTX workspace")
    );
    assert!(run(2, limit, cap).is_err());

    // A single wave also admits all-local, with no idle Spark charges.
    let (local, _, workers) = run(1, None, cap - 1)?;
    assert_eq!(local.working.rtx_layers, [43, 44]);
    assert!(workers.is_none());
    assert!(local.fitq2_workspace.is_some());
    let facts = &local.solved.facts;
    assert!(
        facts
            .allowances
            .iter()
            .map(|a| a.location)
            .chain(facts.driver_page_tables.iter().map(|m| m.location))
            .chain(facts.resident_weights.iter().map(|w| w.location))
            .all(|location| !matches!(location.device, p::Device::Spark(_)))
    );
    assert!(
        !local
            .solved
            .facts
            .allocations
            .iter()
            .any(|a| matches!(a.location.device, p::Device::Spark(_))
                || a.group == "Spark endpoint rings")
    );
    Ok(())
}

fn receipt_child(test: &str) -> Result<bool> {
    // The native process geometry is global. Keep this CPU fixture isolated.
    const CHILD: &str = "CUTEAFD_GLMF_FITQ2_RECEIPTS_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args([
                "--exact",
                &format!("families::glm5_flash::fitq2::admission_tests::{test}"),
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()?;
        ensure!(
            output.status.success()
                && String::from_utf8_lossy(&output.stdout).contains("1 passed; 0 failed"),
            "GLM Flash receipt fixture: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return Ok(true);
    }
    Ok(false)
}

fn cpu_slot_modules(
    package: &Path,
    capacities: &[u32],
    class: cuteafd_loader_io::formats::fitq2::slots::SlotClass,
    c6_decode: bool,
    tp: usize,
    element_bytes: u32,
) -> Result<Vec<cuteafd_ffi::NativeLibrary>> {
    use cuteafd_loader_io::formats::fitq2::slots::C6_MAX_ROWS;
    let directories: Vec<_> = capacities.iter().map(|&capacity| {
        package.join(if c6_decode && capacity <= C6_MAX_ROWS { format!("m{capacity}-c6") } else { format!("m{capacity}") })
    }).collect();
    crate::shared::experts::rtx::exl3::fitq2::fixture::install_cpu_slot_modules(
        &directories, cuteafd_core::ExpertGeometry::GLM5_FLASH, tp, class, element_bytes)
}

/// Exact CPU admission, owner-by-owner memory reconciliation (including `slot_sentinel`
/// 64 B/cap and the `#1053(e)` SM120 WS A16 prefill scratch layout), split/auto Spark
/// boundary pricing, and fail-closed checks for GLM Flash FITQ 2.0 3-4 code and
/// heterogeneous per-layer slot checkpoints.
///
/// Uses the repo sparse checkpoint generator (`generate_sparse_checkpoint`, native geometry
/// `H=4096, I=2048, E=288, topk=8, 45 layers`) because end-to-end GLM Flash FITQ 2.0
/// serving and live GPU verification are tracked in `#1133`.
#[test]
fn glmf_fitq2_slot_admit_local_and_split_exact_bytes() -> Result<()> {
    use crate::shared::{
        experts::rtx::exl3::fitq2::fixture::write_rtx_slot_package,
        placement::fitq2_fixture::write_spark_fitq2_slot_package,
    };
    use cuteafd_core::ExpertGeometry;
    use cuteafd_loader_io::formats::fitq2::slots::{SLOT_SENTINEL_BYTES, SlotClass};
    use cuteafd_loader_placement::{
        formats::fitq2::ExpertTileOrder,
        placement::{Onboard, planner as p},
        plan::fitq_decode::RoutedPrograms,
        serving_capacity::{Exl3Epilogue, Exl3WorkspaceLayout},
    };

    let geometry = ExpertGeometry::GLM5_FLASH;
    let order = ExpertTileOrder::InputMajor;

    let cases: &[(&str, &[(i64, &[&str])], SlotClass, bool)] = &[
        (
            "3-code Class M C6 heterogeneous",
            &[(42, &["fq1p25", "fq1p75", "fq2"]), (44, &["fq2"])],
            SlotClass::M,
            true,
        ),
        (
            "4-code Class M non-C6 heterogeneous",
            &[(42, &["fq0p5", "fq1p25", "fq2", "fq2p5"]), (44, &["fq2", "fq3"])],
            SlotClass::M,
            false,
        ),
        (
            "4-code Class X heterogeneous pairs",
            &[(42, &["fq2", "fq3"]), (44, &["fq4", "fq6"])],
            SlotClass::X,
            false,
        ),
        (
            "4-code Class X (fq5p5) non-C6 with a layer of fq5p5 only",
            &[(42, &["fq0p5", "fq5", "fq5p5", "fq6"]), (44, &["fq5p5"])],
            SlotClass::X,
            false,
        ),
    ];

    for &(label, layers, class, c6_decode) in cases {
        let dir = tempfile::tempdir()?;
        checkpoint_with_routed_codes(dir.path(), layers)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;

        for tp in [1, 2] {
            let pkg = tempfile::tempdir()?;
            write_rtx_slot_package(
                pkg.path(),
                geometry,
                tp,
                class,
                order,
                [12, 0],
                "fp32",
                &[1, 80, 128, 256, 1024],
                true,
                true,
            )?;
            for policy in [Policy::Exact, Policy::Int8] {
                let mut input = inputs(&cfg, tp, inventory::PRO_TOTAL_BYTES);
                input.spark_ranks = 0;
                input.prefill_lanes = 1;
                input.prefill_rows = 1024;
                input.drafter_bytes = 0;
                input.drafter_weights.0 = 0;
                input.expert_workspace = 0;
                input.tp2_workspace = [0; 2];
                let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
                let (admitted, plans) = admit_local(
                    &view,
                    input,
                    188,
                    &[3, 1][..tp],
                    pkg.path(),
                    policy,
                    process,
                )?;
                let expected_policy = RoutedPrograms {
                    prefill: policy,
                    decode: Policy::Exact,
                    c6_decode,
                };
                let workspace = admitted.fitq2_workspace.unwrap();
                assert_eq!(workspace.rows, 1024, "{label} TP{tp} {policy:?}");
                assert_eq!(workspace.policy, expected_policy, "{label} TP{tp} {policy:?}");
                assert_eq!(plans.len(), tp);

                let manifests = [1u32, 80, 128, 256, 1024].map(|cap| {
                    let export = expected_policy.export(cap);
                    let file = pkg.path().join(export).join("v41_exl3.json");
                    serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap()
                });
                let layout =
                    Exl3WorkspaceLayout::from_manifests(&manifests, true, Exl3Epilogue::Sum)?;
                assert_eq!(
                    layout
                        .owners
                        .iter()
                        .filter(|o| o.name.ends_with(".slot_sentinel")
                            && o.bytes == SLOT_SENTINEL_BYTES as u64)
                        .count(),
                    5,
                    "{label} TP{tp} {policy:?} must price one 64 B slot_sentinel per capacity"
                );
                let scratch: usize = layout.owners.iter().map(|o| o.bytes as usize).sum();
                assert_eq!(
                    workspace.requests,
                    [scratch, 1024 * 4096 * 4],
                    "{label} TP{tp} {policy:?}"
                );
                let charges: Vec<_> = admitted
                    .solved
                    .facts
                    .allocations
                    .iter()
                    .filter(|a| a.group == "FITQ RTX workspace")
                    .collect();
                assert_eq!(charges.len(), tp * (layout.owners.len() + 1));
                for rank in 0..tp {
                    let loc = p::Location::coordinator(rank as u8);
                    let mut actual: Vec<u64> = charges
                        .iter()
                        .filter(|a| a.location == loc)
                        .map(|a| a.bytes)
                        .collect();
                    let mut expected: Vec<u64> = layout.owners.iter().map(|o| o.bytes).collect();
                    expected.push(1024 * 4096 * 4);
                    actual.sort_unstable();
                    expected.sort_unstable();
                    assert_eq!(actual, expected, "{label} TP{tp} rank {rank} {policy:?}");
                }
                let (_, specs) = routed::prepare(&admitted, &[3, 1][..tp], pkg.path())?;
                assert_eq!(specs.len(), tp);
            }
        }

        // Fail-closed at admission: wrong slot class, and missing `m80-c6` when C6-eligible.
        {
            let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            input.spark_ranks = 0;
            input.prefill_lanes = 1;
            input.prefill_rows = 256;
            input.drafter_bytes = 0;
            input.drafter_weights.0 = 0;
            input.expert_workspace = 0;
            input.tp2_workspace = [0; 2];
            let process = || ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
            let wrong_class = match class {
                SlotClass::M => SlotClass::X,
                SlotClass::X => SlotClass::M,
            };
            let wrong_pkg = tempfile::tempdir()?;
            write_rtx_slot_package(
                wrong_pkg.path(),
                geometry,
                2,
                wrong_class,
                order,
                [12, 0],
                "fp32",
                &[1, 80, 128, 256],
                true,
                false,
            )?;
            assert!(
                admit_local(
                    &view,
                    input.clone(),
                    188,
                    &[1, 0],
                    wrong_pkg.path(),
                    Policy::Exact,
                    process(),
                )
                .is_err(),
                "{label} must reject wrong slot class {}",
                wrong_class.name()
            );
            if c6_decode {
                let no_c6_pkg = tempfile::tempdir()?;
                write_rtx_slot_package(
                    no_c6_pkg.path(),
                    geometry,
                    2,
                    class,
                    order,
                    [12, 0],
                    "fp32",
                    &[1, 80, 128, 256],
                    false,
                    false,
                )?;
                assert!(
                    admit_local(
                        &view,
                        input,
                        188,
                        &[1, 0],
                        no_c6_pkg.path(),
                        Policy::Exact,
                        process(),
                    )
                    .is_err(),
                    "{label} must fail closed when m80-c6 is absent"
                );
            }
        }

        // Split & Auto RTX TP2 + Spark TP2 exact boundary checks.
        let rtx_tp2 = tempfile::tempdir()?;
        let spark_tp2 = tempfile::tempdir()?;
        write_rtx_slot_package(
            rtx_tp2.path(),
            geometry,
            2,
            class,
            order,
            [12, 0],
            "fp32",
            &[1, 80, 128, 256],
            true,
            false,
        )?;
        write_spark_fitq2_slot_package(
            spark_tp2.path(),
            geometry,
            2,
            1,
            class,
            order,
            &[1, 80, 128, 256],
            "bf16",
            false,
        )?;
        let run_auto = |cap| {
            let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            input.spark_ranks = 2;
            input.onboard = Onboard::Auto;
            input.prefill_rows = 256;
            input.prefill_lanes = 2;
            input.expert_workspace = 0;
            input.tp2_workspace = [0; 2];
            input.drafter_bytes = 0;
            input.drafter_weights.0 = 0;
            let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30)
                .with_spark_capacities(vec![96 << 30, cap]);
            admit_auto(
                &view,
                input,
                188,
                &[1, 0],
                rtx_tp2.path(),
                &[spark_tp2.path(); 2],
                Policy::Exact,
                process,
            )
        };
        let (mixed, _, workers) = run_auto(96 << 30)?;
        assert_eq!(mixed.working.rtx_layers, [42], "{label}");
        assert_eq!(workers.unwrap().admitted().0, [44], "{label}");
        let cap = mixed
            .solved
            .phases
            .iter()
            .filter(|row| row.budget == "spark1")
            .map(|row| row.owned + row.opaque)
            .max()
            .unwrap();
        let (tight, _, _) = run_auto(cap)?;
        assert_eq!(tight.working, mixed.working, "{label}");
        assert!(run_auto(cap - 1).is_err(), "{label} must fail 1 byte below Spark cap");
    }

    Ok(())
}

/// Slot packages decode in INT8 with the programs they hold for it.
#[test]
fn glmf_fitq2_slot_experts_decode_in_int8_with_the_installed_programs() -> Result<()> {
    use crate::shared::experts::rtx::exl3::fitq2::fixture::{write_rtx_slot_package, write_slot_a8_decode};
    use cuteafd_core::ExpertGeometry;
    use cuteafd_loader_io::formats::fitq2::slots::SlotClass::{self, M, X};
    use cuteafd_loader_placement::{
        formats::fitq2::ExpertTileOrder,
        plan::fitq_decode::RoutedPrograms,
        serving_capacity::{Exl3Epilogue, Exl3WorkspaceLayout},
    };
    let (geometry, order) = (ExpertGeometry::GLM5_FLASH, ExpertTileOrder::InputMajor);
    let cases: &[(&[(i64, &[&str])], SlotClass)] = &[
        (&[(42, &["fq1p25", "fq1p75", "fq2"]), (44, &["fq2"])], M),
        (&[(42, &["fq2p5", "fq3", "fq3p5"]), (44, &["fq3"])], M),
        (&[(42, &["fq2", "fq3"]), (44, &["fq4", "fq6"])], X),
        (&[(42, &["fq2", "fq3"]), (44, &["fq4", "fq5"])], X),
        (&[(42, &["fq0p5", "fq5", "fq5p5", "fq6"]), (44, &["fq5p5"])], X),
    ];
    for &(layers, package) in cases {
        let dir = tempfile::tempdir()?;
        checkpoint_with_routed_codes(dir.path(), layers)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        for tp in [1, 2] {
            let label = format!("{package:?} package, {tp} RTX");
            let root = tempfile::tempdir()?;
            write_rtx_slot_package(root.path(), geometry, tp, package, order, [12, 0], "fp32",
                &[1, 80, 128, 256, 1024], true, true)?;
            for prefill in [Policy::Exact, Policy::Int8] {
                let programs = RoutedPrograms { prefill, decode: Policy::Int8, c6_decode: false };
                let admit = |decode_rows| {
                    let mut input = inputs(&cfg, tp, inventory::PRO_TOTAL_BYTES);
                    input.spark_ranks = 0;
                    input.prefill_lanes = 1;
                    input.prefill_rows = 1024;
                    input.decode_rows = decode_rows;
                    input.drafter_bytes = 0;
                    input.drafter_weights.0 = 0;
                    input.expert_workspace = 0;
                    input.tp2_workspace = [0; 2];
                    admit_local(&view, input, 188, &[3, 1][..tp], root.path(), programs,
                        ProcessOwners::new((512 << 30, 512 << 30), 8 << 30))
                };
                // Never 16 bits instead of a missing program.
                for cap in [1, 16, 64] {
                    let _ = std::fs::remove_dir_all(root.path().join(format!("m{cap}-a8-decode")));
                }
                let missing = format!("{:#}", admit(64).err().context("admitted without INT8 programs")?);
                assert!(missing.contains("m1-a8-decode"), "{label}: {missing}");
                write_slot_a8_decode(root.path(), geometry, tp, package, order, false)?;
                let (admitted, _) = admit(64).with_context(|| label.clone())?;
                let workspace = admitted.fitq2_workspace.clone().unwrap();
                assert_eq!(RoutedPrograms { c6_decode: false, ..workspace.policy }, programs, "{label}");
                let manifests = [1u32, 16, 64, 256, 1024].map(|cap| {
                    let file = root.path().join(workspace.policy.export(cap)).join("v41_exl3.json");
                    serde_json::from_slice(&std::fs::read(file).unwrap()).unwrap()
                });
                let layout = Exl3WorkspaceLayout::from_manifests(&manifests, true, Exl3Epilogue::Sum)?;
                let scratch: usize = layout.owners.iter().map(|owner| owner.bytes as usize).sum();
                assert_eq!(workspace.requests, [scratch, 1024 * 4096 * 4], "{label}");
                assert_eq!(routed::prepare(&admitted, &[3, 1][..tp], root.path())?.1.len(), tp, "{label}");
                // Two launches share the scratch of one.
                let (wide, _) = admit(128).with_context(|| format!("{label}, 128 rows"))?;
                assert_eq!(wide.fitq2_workspace.unwrap().requests, workspace.requests, "{label}, 128 rows");
                let wide = format!("{:#}", admit(129).err().context("admitted 129 decode rows")?);
                assert!(wide.contains("DECODE_ROWS is 129"), "{label}: {wide}");
            }
        }
    }
    Ok(())
}

/// Full CPU `load_target` allocation-receipt reconciliation for GLM Flash
/// FITQ 2.0 slot packages (Class M with and without C6, and Class X), verifying every physical
/// owner (including `slot_sentinel` 64 B/cap and the shared rank arena), zero device-free
/// leaks, and mount-time fail-closed rejection when a package is swapped to another slot
/// class.
#[test]
fn glmf_fitq2_slot_routed_lane_receipts() -> Result<()> {
    use crate::shared::experts::rtx::{
        RtxExpertLayer,
        exl3::fitq2::fixture::write_rtx_slot_package,
    };
    use cuteafd_core::ExpertGeometry;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
    use cuteafd_loader_placement::formats::fitq2::ExpertTileOrder;

    if receipt_child("glmf_fitq2_slot_routed_lane_receipts")? {
        return Ok(());
    }
    let geometry = ExpertGeometry::GLM5_FLASH;
    let order = ExpertTileOrder::InputMajor;
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("geometry set"))?;
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.extent_only(&library)?;
    fixture.strict_device_free(&library, true)?;
    let devices = [1, 0].map(|id| Device {
        library: &library,
        id,
    });
    for device in devices {
        fixture.configure_memory(&library, device.id, 8 << 30)?;
    }

    let cases: &[(&str, &[(i64, &[&str])], SlotClass, bool)] = &[
        (
            "Class M C6",
            &[(42, &["fq1p25", "fq1p75", "fq2"]), (44, &["fq2"])],
            SlotClass::M,
            true,
        ),
        (
            "Class M generic",
            &[(42, &["fq0p5", "fq1p25", "fq2", "fq2p5"]), (44, &["fq2", "fq3"])],
            SlotClass::M,
            false,
        ),
        (
            "Class X generic A16",
            &[(42, &["fq2", "fq2p5", "fq4"]), (44, &["fq2", "fq3"])],
            SlotClass::X,
            false,
        ),
    ];

    for &(label, layers, class, c6_decode) in cases {
        let dir = tempfile::tempdir_in(fixture.directory())?;
        checkpoint_with_routed_codes(dir.path(), layers)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        // The sparse admission checkpoint omits the terminal norm. It is
        // sufficient for receipts, but must never pass engine preflight.
        assert!(runtime::validate_exact(&view, &cfg, &[]).unwrap_err().to_string()
            .contains("model.language_model.norm.weight"));
        let package = tempfile::tempdir_in(fixture.directory())?;
        let rows = if class == SlotClass::X { 256 } else { 128 };
        let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(rows)?;
        write_rtx_slot_package(
            package.path(),
            geometry,
            2,
            class,
            order,
            [12, 0],
            "fp32",
            &capacities,
            c6_decode,
            false,
        )?;
        let _modules = cpu_slot_modules(package.path(), &capacities, class, c6_decode, 2, 4)?;
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.spark_ranks = 0;
        input.prefill_lanes = 1;
        input.prefill_rows = rows as u64;
        input.drafter_bytes = 0;
        input.drafter_weights.0 = 0;
        input.expert_workspace = 0;
        input.tp2_workspace = [0; 2];
        let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
        let TargetMount { admitted, routed: lanes, target, workers } = load_target(
            &view,
            input.clone(),
            188,
            &devices,
            Some(package.path()),
            &[],
            Policy::Exact,
            process,
        )?;
        assert_eq!(admitted.working.rtx_layers, [42, 44], "{label}");
        assert!(workers.is_none());
        assert_eq!(target.len(), devices.len());
        assert!(target[0].head.is_some());
        let mut ranks: [DenseWeights<'_>; 2] = target.try_into().ok().unwrap();
        let embedding = runtime::take_embedding(&view, &cfg, &admitted.placement, &mut ranks)?;
        assert_eq!(embedding.device_bytes(), cfg.vocab_size * cfg.hidden * 2);
        assert_eq!(embedding.host_rows(&[0, 1])?.len(), 4 * cfg.hidden);
        drop(embedding);
        drop(ranks);
        assert_eq!(lanes.len(), 2, "{label}");
        for (device, lane) in devices.iter().zip(&lanes) {
            assert_eq!(lane.device(), device.id, "{label}");
            assert_eq!(lane.layers(), [42, 44], "{label}");
        }
        drop(lanes);

        if class == SlotClass::X {
            use cuteafd_loader_placement::placement::Onboard;
            let spark = tempfile::tempdir_in(fixture.directory())?;
            crate::shared::placement::fitq2_fixture::write_spark_fitq2_slot_package(
                spark.path(), geometry, 2, 1, class, order, &capacities, "bf16", false,
            )?;
            input.spark_ranks = 2;
            input.prefill_lanes = 2;
            for (onboard, local) in [(Onboard::Auto, 1), (Onboard::Layers(0), 0)] {
                input.onboard = onboard;
                let mounted = load_target(
                    &view,
                    input.clone(),
                    188,
                    &devices,
                    (local > 0).then_some(package.path()),
                    &[spark.path(); 2],
                    Policy::Exact,
                    ProcessOwners::new((512 << 30, 512 << 30), 8 << 30)
                        .with_spark_capacities(vec![96 << 30; 2]),
                )?;
                assert_eq!(mounted.target.len(), 2);
                assert_eq!(mounted.routed.len(), 2 * local);
                for lane in &mounted.routed {
                    assert_eq!(lane.layers(), [42]);
                }
                let installed = mounted.workers.unwrap();
                assert_eq!(installed.admitted().0, [42, 44][local..]);
                assert!(!installed.execution_owners_are_upper_bounds());
                let programs = routed_programs(&view)?.unwrap();
                let (_, _, remote) = solve_split(
                    &view, input.clone(), 188, &[devices[0].id, devices[1].id],
                    (local > 0).then_some(package.path()), SparkBank::Remote, Split::Shared,
                    RoutedPrograms { prefill: Policy::Exact, decode: Policy::Exact, c6_decode: programs.c6_decode },
                    ProcessOwners::new((512 << 30, 512 << 30), 8 << 30)
                        .with_spark_capacities(vec![96 << 30; 2]), None, local > 0,
                )?;
                let remote = remote.unwrap();
                assert!(remote.execution_owners_are_upper_bounds());
                assert_eq!(remote.admitted().0, installed.admitted().0);
            }
        }

        // Defense-in-depth at mount time (`load_routed`): swapping a class X admission onto a
        // class M package (same workspace bytes, a menu without its codes) MUST fail closed at
        // `validate_planned_residency`.
        if class == SlotClass::X {
            let wrong_class = SlotClass::M;
            let wrong_slot = tempfile::tempdir_in(fixture.directory())?;
            write_rtx_slot_package(
                wrong_slot.path(),
                geometry,
                2,
                wrong_class,
                order,
                [12, 0],
                "fp32",
                &capacities,
                false,
                false,
            )?;
            let _wrong_mods =
                cpu_slot_modules(wrong_slot.path(), &capacities, wrong_class, false, 2, 4)?;
            assert!(
                load_routed(&view, &admitted, &devices, wrong_slot.path()).is_err(),
                "{label} must fail closed at load_routed when swapped to {wrong_class:?}"
            );
        }
    }
    assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
    Ok(())
}

/// Full CPU `admit_split` + `service::glmf_fitq2::mount` for a GLM Flash FITQ 2.0 3-code
/// heterogeneous slot checkpoint on Spark TP2 (`SM121`, `bf16` sums, `native_info_version: 4`),
/// verifying exact assignment, exact measured device + pinned workspace bytes (including
/// `slot_sentinel`), worker count, and zero device-free leaks, at 16 bits and with INT8 decode of fq5.
#[test]
fn glmf_fitq2_slot_spark_worker_mount() -> Result<()> {
    use crate::shared::{
        experts::{rtx::exl3::fitq2::fixture::{install_cpu_slot_modules, write_slot_a8_decode}, service::glmf_fitq2::mount},
        placement::fitq2_fixture::write_spark_fitq2_slot_package,
    };
    use cuteafd_core::ExpertGeometry;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
    use cuteafd_loader_placement::{formats::fitq2::ExpertTileOrder, placement::Onboard};
    use cuteafd_transport::expert::SparkWorld;

    if receipt_child("glmf_fitq2_slot_spark_worker_mount")? {
        return Ok(());
    }
    let geometry = ExpertGeometry::GLM5_FLASH;
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("geometry set"))?;
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.extent_only(&library)?;
    fixture.strict_device_free(&library, true)?;
    fixture.configure_memory(&library, 0, 96 << 30)?;
    fixture.configure_device_identity(&library, 48, 12, 1, "fixture")?;
    let device = Device {
        library: &library,
        id: 0,
    };
    for (class, codes, decode) in [(SlotClass::M, ["fq1p25", "fq1p75", "fq2"], Policy::Exact), (SlotClass::X, ["fq5", "fq4p5", "fq4"], Policy::Int8)] {
        let dir = tempfile::tempdir_in(fixture.directory())?;
        checkpoint_with_routed_codes(
            dir.path(),
            &[(42, &codes), (44, &codes[..1])],
        )?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        let package = tempfile::tempdir_in(fixture.directory())?;
        let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(256)?;
        write_spark_fitq2_slot_package(
            package.path(),
            geometry,
            2,
            1,
            class,
            ExpertTileOrder::InputMajor,
            &capacities,
            "bf16",
            false,
        )?;
        let programs = RoutedPrograms { prefill: Policy::Exact, decode, c6_decode: false };
        let _modules = if decode == Policy::Int8 {
            write_slot_a8_decode(package.path(), geometry, 2, class, ExpertTileOrder::InputMajor, true)?;
            install_cpu_slot_modules(&[1, 16, 64, 256].map(|capacity| package.path().join(programs.export(capacity))),
                geometry, 2, class, 2)?
        } else {
            cpu_slot_modules(package.path(), &capacities, class, false, 2, 2)?
        };
        let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
        input.spark_ranks = 2;
        input.onboard = Onboard::Layers(0);
        input.prefill_lanes = 2;
        input.prefill_rows = 256;
        input.drafter_bytes = 0;
        input.drafter_weights.0 = 0;
        input.expert_workspace = 0;
        input.tp2_workspace = [0; 2];
        let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30)
            .with_spark_capacities(vec![96 << 30; 2]);
        let (_, _, admission) = admit_split(
            &view,
            input,
            188,
            &[1, 0],
            None,
            &[package.path(); 2],
            programs,
            process,
        )?;
        let selection = admission.selection_for_test();
        let model = selection.model().unwrap();
        let world = SparkWorld::canonical(2)?;
        let mounted = mount(device, &view, selection, world, 1, package.path(), 96 << 30)?;
        assert_eq!(mounted.assignment, admission.admitted().1[1]);
        assert_eq!(mounted.workspace, admission.execution_owners().unwrap()[1]);
        assert_eq!(mounted.workers.len(), model.executions.owners().count());
        drop(mounted);
        assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
    }
    Ok(())
}

/// Review #5436 `[IMPORTANT #7 & #8]`: `service::glmf_fitq2::mount` on an EP>1 Spark world
/// (`3` Sparks = `EP3xTP1`, 96 interleaved experts per rank) chains `.for_rank(world, rank)?`,
/// giving each rank its distinct `executor_id` and translating global expert IDs `0..288` into
/// local `e / 3` (`-1` for foreign experts) on the uploaded `input.route_ids` device plane.
#[test]
fn glmf_fitq2_slot_spark_worker_mount_ep3_routes_and_executors() -> Result<()> {
    use crate::shared::{
        experts::{
            execution::HostExpertExchange,
            rtx::exl3::fitq2::fixture::install_cpu_slot_modules,
            service::glmf_fitq2::mount,
        },
        placement::fitq2_fixture::write_spark_fitq2_slot_package,
    };
    use cuteafd_core::ExpertGeometry;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_io::formats::fitq2::slots::SlotClass;
    use cuteafd_loader_placement::{formats::fitq2::ExpertTileOrder, placement::Onboard};
    use cuteafd_transport::{
        expert::{
            BackboneRequest, SparkWorld,
            EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16,
        },
        ExpertProtocolV2Request, ExpertProtocolV2RouteEntry, ExpertProtocolV2RowDescriptor,
        ExpertV2Dtype, ExpertV2SourceKind,
    };

    if receipt_child("glmf_fitq2_slot_spark_worker_mount_ep3_routes_and_executors")? {
        return Ok(());
    }
    const GEOMETRY: ExpertGeometry = ExpertGeometry::GLM5_FLASH;
    const SPARKS: usize = 3;
    const TOPK: u32 = GEOMETRY.topk;
    const ROWS: u32 = GEOMETRY.experts / TOPK; // 36 rows * 8 topk = 288 global experts
    cuteafd_core::set_expert_geometry(GEOMETRY).map_err(|_| anyhow::anyhow!("geometry set"))?;
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.immediate_copies(&library)?;
    fixture.strict_device_free(&library, true)?;
    fixture.configure_memory(&library, 0, 96 << 30)?;
    fixture.configure_device_identity(&library, 48, 12, 1, "fixture")?;
    library.cuda_set_device(0)?;
    let device = Device {
        library: &library,
        id: 0,
    };

    let dir = tempfile::tempdir_in(fixture.directory())?;
    checkpoint_with_routed_codes(
        dir.path(),
        &[(42, &["fq1p25", "fq1p75", "fq2"]), (44, &["fq1p25"])],
    )?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    let split = cuteafd_core::tp_units::fitq_spark_split(SPARKS, GEOMETRY.intermediate as usize)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    assert_eq!((split.ep, split.tp), (3, 1));
    let compiled = cuteafd_core::tp_units::fitq_ep_compiled_experts(GEOMETRY.experts as usize, split.ep)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let local_geom = ExpertGeometry {
        experts: compiled as u32,
        ..GEOMETRY
    };
    let package = tempfile::tempdir_in(fixture.directory())?;
    let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(GEOMETRY).capacities(256)?;
    write_spark_fitq2_slot_package(
        package.path(),
        GEOMETRY,
        split.tp,
        split.ep,
        SlotClass::M,
        ExpertTileOrder::InputMajor,
        &capacities,
        "bf16",
        false,
    )?;
    let dirs: Vec<_> = capacities
        .iter()
        .map(|cap| package.path().join(format!("m{cap}")))
        .collect();
    let handles = install_cpu_slot_modules(&dirs, local_geom, split.tp, SlotClass::M, 2)?;
    let programs = RoutedPrograms {
        prefill: Policy::Exact,
        decode: Policy::Exact,
        c6_decode: false,
    };
    let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
    input.spark_ranks = SPARKS;
    input.onboard = Onboard::Layers(0);
    input.prefill_lanes = 2;
    input.prefill_rows = 256;
    input.drafter_bytes = 0;
    input.drafter_weights.0 = 0;
    input.expert_workspace = 0;
    input.tp2_workspace = [0; 2];
    let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30)
        .with_spark_capacities(vec![96 << 30; SPARKS]);
    let (_, _, admission) = admit_split(
        &view,
        input,
        188,
        &[1, 0],
        None,
        &[package.path(); SPARKS],
        programs,
        process,
    )?;
    let selection = admission.selection_for_test();
    let model = selection.model().unwrap();
    let world = SparkWorld::canonical(SPARKS)?;

    let mut seen_executors = std::collections::BTreeSet::new();
    for rank in 0..SPARKS {
        let mut mounted = mount(device, &view, selection, world, rank, package.path(), 96 << 30)?;
        assert_eq!(mounted.assignment, admission.admitted().1[rank]);
        assert_eq!(mounted.workspace, admission.execution_owners().unwrap()[rank]);
        assert_eq!(mounted.workers.len(), model.executions.owners().count());
        let expected_executor = world.topology().executor_id(rank)?;
        assert!(seen_executors.insert(expected_executor), "duplicate executor id for rank {rank}");
        for (worker, extent) in mounted.workers.iter_mut().zip(model.executions.owners()) {
            let kind = match extent.owner {
                cuteafd_core::ExecutionOwner::Decode(_) => ExpertV2SourceKind::Decode,
                cuteafd_core::ExecutionOwner::Prefill => ExpertV2SourceKind::Prefill,
            };
            let input_dtype = ExpertV2Dtype::Fp8E4m3Ue8m0K32;
            let row_bytes = input_dtype.row_bytes(GEOMETRY.hidden as usize)?;
            let mut request = ExpertProtocolV2Request::new(
                1,
                1,
                42,
                GEOMETRY.hidden,
                input_dtype,
                (0..ROWS)
                    .map(|row| ExpertProtocolV2RowDescriptor {
                        row_id: row.into(),
                        source_kind: kind,
                        source_request_id: 1,
                        token_position: row.into(),
                        route_offset: row * TOPK,
                        route_count: TOPK,
                    })
                    .collect(),
                (0..ROWS * TOPK)
                    .map(|route| ExpertProtocolV2RouteEntry {
                        row_index: route / TOPK,
                        expert_id: route,
                        gate_weight: 0.125,
                    })
                    .collect(),
                vec![0; ROWS as usize * row_bytes],
            )?;
            request.header.flags |= EXPERT_PROTOCOL_V2_FLAG_V41_COMPACT_BF16;
            let frame = request.encode()?;
            let mut exchange = HostExpertExchange::new(extent.capacity)?;
            worker.bind_layer(0)?;
            let mut replies = Vec::new();
            worker.execute_host_chunks(
                &BackboneRequest::parse(&frame, extent.capacity)?,
                expected_executor,
                &mut exchange,
                &mut vec![0; extent.capacity as usize],
                1 << 20,
                |reply| {
                    replies.push((reply.header.executor_id, reply.header.row_count));
                    Ok(())
                },
            )?;
            worker.synchronize()?;
            assert_eq!(replies, [(expected_executor, ROWS)], "rank {rank}, {kind:?}");
            let mut launches = Vec::new();
            for handle in &handles {
                launches.extend(
                    Fixture::take_exl3_launches(handle)?
                        .into_iter()
                        .filter(|l| l.kind == 'r'),
                );
            }
            assert_eq!(launches.len(), 1, "rank {rank}, {kind:?}");
            let (_, ids) = worker
                .census_views()
                .into_iter()
                .find(|(name, _)| name == "input.route_ids")
                .context("missing route ID plane")?;
            let mut bytes = vec![0u8; (ROWS * TOPK) as usize * std::mem::size_of::<i32>()];
            library.copy_d2h_quiescent(&mut bytes, ids)?;
            for (global, chunk) in bytes.chunks_exact(4).enumerate() {
                let actual = i32::from_ne_bytes(chunk.try_into().unwrap());
                let expected = cuteafd_core::tp_units::fitq_ep_translate_route(
                    global as i32,
                    GEOMETRY.experts as usize,
                    split.ep,
                    rank,
                );
                assert_eq!(actual, expected, "rank {rank}, {kind:?}, expert {global}");
            }
        }
        drop(mounted);
        assert_eq!(fixture.device_free_mismatch(&library)?.0, 0);
    }
    assert_eq!(seen_executors.len(), SPARKS);
    Ok(())
}

/// #1378: the experts on 1, 2 and 4 Sparks decode in INT8 beside those on the cards, fq5 among their codes. Plan and
/// selection take the same programs, and the exporter's recipe has the bytes of the installed files. A build whose Sparks
/// lack a program runs on the cards alone, down to the smallest cards that hold every layer, and refuses layers on the
/// Sparks by name.
#[test]
fn glmf_fitq2_slot_experts_decode_in_int8_on_sparks() -> Result<()> {
    use crate::shared::{experts::rtx::exl3::fitq2::fixture::{write_rtx_slot_package, write_slot_a8_decode, write_slot_a8_decode_ep},
        placement::fitq2_fixture::write_spark_fitq2_slot_package};
    use cuteafd_loader_io::formats::fitq2::slots::SlotClass::X;
    use cuteafd_loader_placement::placement::Onboard;
    let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    let (dir, cards) = (tempfile::tempdir()?, tempfile::tempdir()?);
    checkpoint_with_routed_codes(dir.path(), &PUBLISHED_MIXES)?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    let caps = [1, 80, 128, 256];
    write_rtx_slot_package(cards.path(), geometry, 2, X, INPUT_MAJOR, [12, 0], "fp32", &caps, true, true)?;
    write_slot_a8_decode(cards.path(), geometry, 2, X, INPUT_MAJOR, false)?;
    for world in [1usize, 2, 3, 4, 6] {
        let split = cuteafd_core::tp_units::fitq_spark_split(world, geometry.intermediate as usize)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let sparks = tempfile::tempdir()?;
        let ranks: Vec<_> = (0..world).map(|rank| sparks.path().join(format!("tp{world}-rank{rank}"))).collect();
        for rank in &ranks {
            write_spark_fitq2_slot_package(rank, geometry, split.tp, split.ep, X, INPUT_MAJOR, &caps, "bf16", true)?;
            write_slot_a8_decode_ep(rank, geometry, split.tp, split.ep, X, INPUT_MAJOR, true)?;
        }
        let packages: Vec<_> = ranks.iter().map(|rank| rank.as_path()).collect();
        let admit_on = |gpu, waves, onboard, bank: SparkBank<'_>, prefill, decode| {
            let mut input = inputs(&cfg, 2, gpu);
            input.spark_ranks = world;
            input.onboard = onboard;
            input.prefill_rows = 256;
            input.prefill_lanes = waves;
            input.expert_workspace = 0;
            input.tp2_workspace = [0; 2];
            input.drafter_bytes = 0;
            input.drafter_weights.0 = 0;
            let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30).with_spark_capacities(vec![96 << 30; world]);
            let local = onboard != Onboard::Layers(0);
            let c6_decode = routed_programs(&view)?.context("no experts")?.c6_decode;
            let policy = RoutedPrograms { prefill, decode, c6_decode };
            let sparks = match bank { SparkBank::Installed(packages) => Some(packages), SparkBank::Remote => None };
            let split = split_experts(&view, &input, sparks, policy)?;
            solve_split(&view, input, 188, &[1, 0], local.then_some(cards.path()), bank, split, policy, process, None, local)
                .map(|(admitted, _, workers)| (admitted.working, workers))
        };
        let admit = |onboard, bank: SparkBank<'_>, prefill, decode| admit_on(inventory::PRO_TOTAL_BYTES, 1, onboard, bank, prefill, decode);
        let installed = || SparkBank::Installed(&packages);
        let int8 = |gpu, waves| admit_on(gpu, waves, Onboard::Auto, installed(), Policy::Int8, Policy::Int8);
        // The smallest cards that hold every layer, to 1 MiB.
        let all = |gpu| admit_on(gpu, 1, Onboard::Layers(4), installed(), Policy::Int8, Policy::Int8);
        let (mut small, mut fits) = (1u64 << 30, inventory::PRO_TOTAL_BYTES);
        assert!(all(small).is_err() && all(fits)?.1.is_none());
        while fits - small > 1 << 20 {
            let middle = small + (fits - small) / 2;
            if all(middle).is_ok() { fits = middle } else { small = middle }
        }
        // With every program, the solver fills the KV pool first there and gives the Sparks layers.
        assert!(!int8(fits, 1)?.0.spark_layers.is_empty(), "{world} Sparks");
        for (prefill, decode) in [(Policy::Int8, Policy::Int8), (Policy::Exact, Policy::Int8), (Policy::Int8, Policy::Exact)] {
            for local in [0, 1] {
                let at = format!("{world} Sparks, {local} layers on the cards, {prefill} prefill, {decode} decode");
                let [here, remote] = [installed(), SparkBank::Remote].map(|bank| admit(Onboard::Layers(local), bank, prefill, decode)
                    .with_context(|| at.clone()));
                let ((working, here), (_, remote)) = (here?, remote?);
                assert_eq!(working.spark_layers, [41, 42, 43, 44][local..], "{at}");
                let (here, remote) = (here.unwrap(), remote.unwrap());
                let programs = RoutedPrograms { prefill, decode, c6_decode: false };
                assert_eq!(here.selection_for_test().fitq_programs(), Some(programs), "{at}");
                assert_eq!(remote.selection_for_test().fitq_programs(), Some(programs), "{at}");
                assert_eq!(here.execution_owners(), remote.execution_owners(), "{at}");
            }
        }
        // The last Spark's build lacks a program.
        let last = ranks.last().unwrap();
        {
            let named = "m16-a8-decode";
            std::fs::remove_dir_all(last.join(named))?;
            for local in [0, 1] {
                let error = admit(Onboard::Layers(local), installed(), Policy::Int8, Policy::Int8).err().context("started")?;
                let error = format!("{error:#}");
                for part in [&format!("{} expert layers are on Sparks", 4 - local), named, last.to_str().unwrap(), "exl3-glmf-k",
                    "RTX_EXPERT_LAYERS=all", "EXL3_DECODE=core:int8,rtx:exact"] { assert!(error.contains(part), "{error:?} lacks {part:?}"); }
                admit(Onboard::Layers(local), installed(), Policy::Int8, Policy::Exact)?;
            }
            for gpu in [inventory::PRO_TOTAL_BYTES, fits] {
                let (working, workers) = int8(gpu, 1)?;
                assert!(working.rtx_layers == [41, 42, 43, 44] && workers.is_none(), "{world} Sparks: {working:?}");
            }
            for (gpu, waves, why) in [(small, 1, "cannot fit: maximum feasible pool is"), (inventory::PRO_TOTAL_BYTES, 2, "PREFILL_WAVES=1")] {
                let error = format!("{:#}", int8(gpu, waves).err().context("started")?);
                for part in ["every expert layer has to go on the cards", named, last.to_str().unwrap(), why] {
                    assert!(error.contains(part), "{error:?} lacks {part:?}");
                }
            }
        }
    }
    Ok(())
}

#[test]
fn glmf_fitq2_prepare_and_mount_tp2() -> Result<()> {

    if receipt_child("glmf_fitq2_prepare_and_mount_tp2")? { return Ok(()); }
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH).map_err(|_| anyhow::anyhow!("geometry set"))?;
    push::register_push_pricer();
    for cards in [2, 1] { prepare_and_mount(cards).with_context(|| format!("{cards} cards"))?; }
    Ok(())
}

fn prepare_and_mount(cards: usize) -> Result<()> {
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    // One card has the drafter whole.
    let homes = [None, Some(true), Some(false)].into_iter().filter(|&split| cards == 2 || split != Some(true));
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.extent_only(&library)?;
    let devices: Vec<_> = (0..cards as i32).map(|id| Device { library: &library, id }).collect();
    for device in &devices { fixture.configure_memory(&library, device.id, 32 << 30)?; }
    let dir = tempfile::tempdir_in(fixture.directory())?;
    let (mut args, cfg) = tp2_launch(dir.path(), dir.path().join("native.so"))?;
    if cards == 1 { args.split_device = None; }
    generate_target(dir.path(), &TP2_ROUTED, Some(&cfg))?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let (package, _modules) = tp2_routed_package(&args.native_lib, cards)?;
    let input = local_input(&cfg, cards);
    let draft = tempfile::tempdir_in(fixture.directory())?;
    cuteafd_loader_glm5_flash::plan::testing::write_dflash2(draft.path(), cfg.vocab_size);
    let mut pools = Vec::new();
    for drafter in homes.clone() {
        args.draft = drafter.map(|_| draft.path().to_owned());
        args.tp2_dflash = drafter == Some(true);
        let (input, process) = with_drafter(&args, input.clone(), draft.path(), drafter)?;
        let owners = process.draft_arenas.clone();
        let split = process.draft_tp2.clone();
        let (admitted, pending) = runtime::prepare_tp2(&args, &view, input, 188, process)?;
        assert_eq!(pending.reported_prefill(&args, true)?, ("exact".into(), "core:int8,rtx:exact".into()));
        let facts = &admitted.solved.facts;
        assert_eq!(admitted.solved.decisions.draft_home, (drafter == Some(false)).then_some(0));
        // The weights are one arena on each of the drafter's cards, and a whole drafter's is on the first. Its other
        // buffers are the ones it allocates itself.
        assert_eq!(owners.len(), if drafter.is_some() { cards } else { 0 });
        for (rank, arena) in owners.iter().enumerate() {
            let owner = facts.allocations.iter().find(|a| a.id == arena.id()).map(|a| (a.bytes, a.location));
            let here = drafter == Some(true) || rank == 0;
            assert_eq!(owner, here.then_some((arena.bytes() as u64, Location::coordinator(rank as u8))));
        }
        for (rank, layout) in split.iter().enumerate() {
            let prefix = ["glmf.draft", "glmf.draft.peer"][rank];
            let weights = layout.weight_owners().map(|o| format!("{prefix}.{}", o.id)).collect::<Vec<_>>();
            for owner in layout.allocations(prefix, Location::coordinator(rank as u8)) {
                assert_eq!(facts.allocations.contains(&owner), !weights.contains(&owner.id), "{}", owner.id);
            }
        }
        pools.push(admitted.placement.pool_tokens);
        let mounted = pending.mount(&cfg, &admitted, &devices, Default::default(), None)?;
        assert_eq!((mounted.peer.is_empty(), mounted.lanes.len()), (cards == 1, cards));
        for layers in [&mounted.model.layers, &mounted.peer].into_iter().take(cards) {
            assert_eq!(layers.len(), cfg.layers);
            assert_eq!(layers[0].operands["attn.fn"].buffer.bytes, 24 * 4 * cfg.hidden * 4);
        }
    }
    assert!(pools.windows(2).all(|pair| pair[1] < pair[0]), "{pools:?}");

    // Every other pairing of a launch with the owners of another is refused before the solver.
    for (launch, planned) in [(None, Some(true)), (None, Some(false)), (Some(true), None), (Some(true), Some(false)),
        (Some(false), None), (Some(false), Some(true))] {
        if cards == 1 && [launch, planned].contains(&Some(true)) { continue; }
        args.draft = launch.map(|_| draft.path().to_owned());
        args.tp2_dflash = launch == Some(true);
        let (input, process) = with_drafter(&args, input.clone(), draft.path(), planned)?;
        let error = runtime::prepare_tp2(&args, &view, input, 188, process).err().context("started")?;
        assert!(error.to_string().contains("drafter owners differ from the launch"), "{launch:?} {planned:?}: {error}");
    }
    // How the target loads decides, not the drafter: a mounted target takes a drafter that is pushed.
    push::mark_namespace(draft.path())?;
    for split in homes.clone().flatten() {
        (args.draft, args.tp2_dflash) = (Some(draft.path().to_owned()), split);
        let (input, process) = with_drafter(&args, input.clone(), draft.path(), Some(split))?;
        assert!(process.draft_push.is_some() && !process.push_required);
        let (admitted, pending) = runtime::prepare_tp2(&args, &view, input, 188, process)?;
        let scratch = |rank| admitted.solved.facts.allocations.iter().any(|a| a.id == format!("glmf.draft.push.scratch.{rank}"));
        assert_eq!([0, 1].map(scratch), [true, split]);
        assert!(pending.push.is_none());
        pending.mount(&cfg, &admitted, &devices, Default::default(), None)?;
    }
    // So does a pushed target: a drafter that is pushed too, or one from a mount.
    push::mark_namespace(dir.path())?;
    let local = tempfile::tempdir_in(fixture.directory())?;
    cuteafd_loader_glm5_flash::plan::testing::write_dflash2(local.path(), cfg.vocab_size);
    let tower = crate::shared::vision::TowerSpec::glm_flash_view(&view, 4096)?;
    let on_card = |gpu| cuteafd_loader_plan::plan::encoder::EncoderPlacement {
        kind: cuteafd_loader_plan::plan::encoder::EncoderKind::Rtx { gpu },
        weights: tower.native.weight_bytes,
        scratch: cuteafd_loader_glm5_flash::plan::layout::glm5_flash::GLM_FLASH_ENCODER_SCRATCH_BYTES,
        replicas: vec![], reason: "bundled tower".into(), shortfall: 0,
    };
    use cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::fitq2 as admission;
    for (split, from) in [(None, &draft), (Some(true), &draft), (Some(false), &draft), (Some(true), &local), (Some(false), &local)] {
        if cards == 1 && split == Some(true) { continue; }
        args.draft = split.map(|_| from.path().to_owned());
        args.tp2_dflash = split == Some(true);
        let (input, mut process) = with_drafter(&args, input.clone(), from.path(), split)?;
        process.encoders.push(on_card(cards - 1));
        let (mounted, _) = runtime::prepare_tp2(&args, &view, input.clone(), 188, process.clone())?;
        process.push_required = true;
        let (mut pushed, pending) = runtime::prepare_tp2(&args, &view, input.clone(), 188, process.clone())?;
        assert!(pending.push.is_some() && pending.workers.is_none());
        // The drafter's owners are those of a mounted target, and the KV pool too.
        let drafter = |admitted: &AdmittedGlmf| admitted.solved.facts.allocations.iter()
            .filter(|a| ["glmf.draft.", "glm5_flash/draft/", "glmf.load.draft."].iter().any(|id| a.id.starts_with(id))).cloned().collect::<Vec<_>>();
        assert_eq!(drafter(&pushed), drafter(&mounted), "{split:?}");
        assert_eq!(drafter(&pushed).is_empty(), split.is_none());
        assert_eq!(pushed.placement.pool_tokens, mounted.placement.pool_tokens, "{split:?}");
        let owners = &pushed.solved.facts.allocations;
        assert!(!owners.iter().any(|a| a.group == "FITQ target reader"));
        // The cards receive together. Their transforms fit inside each card's
        // ring footprint and start only after that ring has been unregistered.
        let ring = crate::shared::experts::rtx::push::ring_bytes()? as u64;
        for rank in 0..cards {
            for name in ["pinned_peak", "tables", "routed_tail", "routed_coverage"] {
                let id = format!("glmf.fitq2.push.{rank}.{name}");
                let mut matches = owners.iter().filter(|a| a.id == id);
                let owner = matches.next().with_context(|| id.clone())?;
                assert!(matches.next().is_none() && owner.bytes > 0, "{id}");
                if name == "pinned_peak" {
                    assert_eq!(owner.bytes, ring);
                    assert_eq!(owner.location, cuteafd_loader_placement::placement::planner::Location::PINNED);
                }
            }
        }
        // The plan first chooses among the encoder's homes. It then charges what the start with that home charges.
        let off = cuteafd_loader_plan::plan::encoder::EncoderPlacement {
            kind: cuteafd_loader_plan::plan::encoder::EncoderKind::Off, weights: 0, scratch: 0, ..on_card(0) };
        let plan = |process: ProcessOwners| {
            let rtx = local_rtx(&view, &input, &[0, 1][..cards], &package, Policy::Exact.into())?;
            admission::plan_push(&view, input.clone(), process, |input, process, price|
                Ok(admission::admit_rtx_push(&view, input, 188, rtx.clone(), process, price)?.0))
        };
        let homes = (0..cards).map(on_card).chain([off.clone()]).collect::<Vec<_>>();
        for homes in [homes.clone(), vec![on_card(cards - 1), off.clone()], vec![off.clone()]] {
            process.encoders = homes;
            let planned = plan(process.clone())?;
            process.encoders = vec![planned.encoder.clone().context("no encoder home")?];
            let (started, _) = runtime::prepare_tp2(&args, &view, input.clone(), 188, process.clone())?;
            assert_eq!(planned.solved.facts.allocations, started.solved.facts.allocations, "{split:?} {:?}", planned.encoder);
            assert_eq!(planned.placement.pool_tokens, started.placement.pool_tokens);
        }
        // The tower comes through one ring after every card has given its own back, so it needs no more host memory than
        // the target. The plan may choose its home before it prices the receivers: to the byte, no home needs more.
        if split.is_none() {
            assert!(tower.push_host_staging()?.bytes()? as u64 <= ring);
            let with = |homes, free| {
                let mut process = process.clone();
                (process.encoders, process.host.1) = (homes, free);
                process
            };
            let starts = |home, free| runtime::prepare_tp2(&args, &view, input.clone(), 188, with(vec![home], free)).is_ok();
            // Probe the exact solved host peak first (2 calls instead of 39), falling back to
            // the full [0, 512 GiB] bisection if the boundary ever shifts.
            let guess = pushed.solved.budgets.iter()
                .find(|b| b.locations.contains(&Location::HOST))
                .and_then(|host| pushed.solved.phases.iter()
                    .filter(|row| row.budget == host.id)
                    .map(|row| row.owned + row.opaque)
                    .max())
                .unwrap_or(0);
            let least = if guess > 0 && starts(off.clone(), guess) && !starts(off.clone(), guess - 1) {
                guess
            } else {
                let (mut short, mut least) = (0, 512 << 30);
                while least - short > 1 {
                    let middle = short + (least - short) / 2;
                    if starts(off.clone(), middle) { least = middle } else { short = middle }
                }
                least
            };
            for (free, fits) in [(least, true), (least - 1, false)] {
                for home in homes.clone() { assert_eq!(starts(home, free), fits, "{free}"); }
                let planned = plan(with(homes.clone(), free));
                if fits {
                    assert!(planned?.encoder.is_some_and(|home| home.vision_on()), "{free}");
                } else {
                    assert!(planned.is_err(), "{free}");
                }
            }
        }
        pending.push.unwrap().check_refusals(&mut pushed, &devices, &package, &pending.plans, &tower)?;
    }
    Ok(())
}

const TP2_ROUTED: [(i64, &[&str]); 2] = [(43, &["fq2", "fq3"]), (44, &["fq2", "fq3"])];

/// The installed class M package of [`TP2_ROUTED`] for `cards`, with a CPU module for each program of up to 128 rows.
fn tp2_routed_package(native_lib: &Path, cards: usize) -> Result<(std::path::PathBuf, Vec<cuteafd_ffi::NativeLibrary>)> {
    use crate::shared::experts::{exl3::aot_layout_directory_for, rtx::exl3::fitq2::fixture::write_rtx_slot_package};
    use cuteafd_loader_io::{Exl3Codebook, formats::fitq2::slots::SlotClass};
    let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    let package = aot_layout_directory_for(native_lib, SlotClass::M.menu(), Exl3Codebook::FitqF32, &format!("rtx-tp{cards}"));
    let capacities = cuteafd_core::Exl3RowPolicy::for_geometry(geometry).capacities(128)?;
    write_rtx_slot_package(&package, geometry, cards, SlotClass::M, INPUT_MAJOR, [12, 0], "fp32", &capacities, true, false)?;
    let modules = cpu_slot_modules(&package, &capacities, SlotClass::M, true, cards, 4)?;
    Ok((package, modules))
}

/// The settings of a start on two cards for a package that is still to be written to `dir`, and its config.
fn tp2_launch(dir: &Path, native_lib: std::path::PathBuf) -> Result<(super::super::EngineArgs, GlmNextConfig)> {
    let mut args = super::super::draft_cli_tests::parse(&["--split-device", "1", "--decode-rows", "128", "--exl3-prefill", "exact",
        "--exl3-decode", "exact"]);
    args.native_lib = native_lib;
    args.snapshot = dir.to_owned();
    args.prefill_rows = 128;
    args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
    let cfg = target_config(&TP2_ROUTED)?.with_kv_cache(args.mla_kv_cache.glm_flash()?)?;
    Ok((args, cfg))
}

/// The target of [`tp2_launch`] without a drafter, on `cards`.
fn local_input(cfg: &GlmNextConfig, cards: usize) -> GlmfInputs<'_> {
    let mut input = inputs(cfg, cards, inventory::PRO_TOTAL_BYTES);
    (input.spark_ranks, input.prefill_lanes, input.prefill_rows, input.decode_rows) = (0, 1, 128, 128);
    (input.speculation, input.drafter_bytes, input.drafter_weights.0) = (false, 0, 0);
    (input.expert_workspace, input.tp2_workspace) = (0, [0; 2]);
    input
}

/// Give the head of a sparse package the scale 1 in every row: decoding it refuses 0.
fn scale_head(dir: &Path) -> Result<()> {
    use std::os::unix::fs::FileExt;
    let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("fitq_manifest.json"))?)?;
    let part = manifest["tensors"]["lm_head.weight"]["parts"]["s_row"].as_str().context("no scales")?;
    let shard = std::fs::File::options().read(true).write(true).open(dir.join("model.safetensors"))?;
    let mut length = [0; 8];
    shard.read_exact_at(&mut length, 0)?;
    let mut header = vec![0; u64::from_le_bytes(length) as usize];
    shard.read_exact_at(&mut header, 8)?;
    let [from, to]: [u64; 2] = serde_json::from_value(serde_json::from_slice::<serde_json::Value>(&header)?[part]["data_offsets"].take())?;
    shard.write_all_at(&1f32.to_le_bytes().repeat((to - from) as usize / 4), 8 + header.len() as u64 + from)?;
    Ok(())
}

/// The drafter borrows the target's head. A package may store it without output rotation, and the start opens and mounts
/// it as BF16. A missing head or one of another shape is refused by its name.
#[test]
fn glmf_fitq2_drafter_takes_a_head_without_output_rotation() -> Result<()> {
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use cuteafd_loader_io::formats::fitq2::fixture::UNROTATED_HEAD;

    if receipt_child("glmf_fitq2_drafter_takes_a_head_without_output_rotation")? { return Ok(()); }
    let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("geometry set"))?;
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.extent_only(&library)?;
    let devices = [0, 1].map(|id| Device { library: &library, id });
    for device in devices { fixture.configure_memory(&library, device.id, 32 << 30)?; }
    let native_lib = fixture.directory().join("liblifetime_fixture.so");
    let (_package, _modules) = tp2_routed_package(&native_lib, 2)?;
    let draft = tempfile::tempdir()?;
    cuteafd_loader_glm5_flash::plan::testing::write_dflash2(draft.path(), 8192);
    for (head, refusal) in [(Some((UNROTATED_HEAD, [8192, 4096])), None),
        (Some((UNROTATED_HEAD, [8192, 2048])), Some("expected the head without output rotation lm_head.weight [8192, 4096]")),
        (Some(("fq6", [8192, 2048])), Some("lm_head.weight: expected [8192, 4096], found [8192, 2048]")),
        (None, Some("missing FITQ target head"))] {
        let dir = tempfile::tempdir_in(fixture.directory())?;
        let (mut args, cfg) = tp2_launch(dir.path(), native_lib.clone())?;
        generate_target_with_head(dir.path(), &TP2_ROUTED, Some(&cfg), head, usize::MAX)?;
        if refusal.is_none() { scale_head(dir.path())?; }
        (args.draft, args.tp2_dflash) = (Some(draft.path().to_owned()), true);
        let start = || -> Result<_> {
            let opened = super::super::open_selected(&args, true)?;
            let (mut input, process) = with_drafter(&args, local_input(&cfg, 2), draft.path(), Some(true))?;
            input.blas_head = runtime::blas_head(&args, &opened.view);
            let (admitted, pending) = runtime::prepare_tp2(&args, &opened.view, input, 188, process)?;
            Ok(matches!(pending.mount(&cfg, &admitted, &devices, Default::default(), None)?.model.head, super::super::head::GlmfHead::Bf16(_)))
        };
        match (start(), refusal) {
            (Ok(bf16), None) => assert!(bf16, "{head:?}"),
            (Err(error), Some(refusal)) => assert!(format!("{error:#}").contains(refusal), "{head:?}: {error:#}"),
            (started, _) => panic!("{head:?}: {started:?}"),
        }
    }
    Ok(())
}

/// `input` and its process owners with the DFlash2 drafter in `dir`: on both cards, whole on the first or only one, or none. Its
/// formats and sizes come from `args`, as at a start.
fn with_drafter<'a>(args: &super::super::EngineArgs, mut input: GlmfInputs<'a>, dir: &Path, split: Option<bool>)
    -> Result<(GlmfInputs<'a>, ProcessOwners)> {
    use cuteafd_loader_glm5_flash::placement::families::glm5_flash::{admission::DraftPush, drafter_inventory, drafter_tp2_inventory};
    use cuteafd_loader_plan::{draft_physical::draft_device_requests,
        draft_representation::{GlmDraftRepresentation, flash_draft_capacity}};
    let mut process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
    let cards = 1 + usize::from(args.split_device.is_some());
    let sms = vec![188; cards];
    let Some(split) = split else { return Ok((input, process)) };
    let config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)?;
    let capacity = flash_draft_capacity(&config, Some(args.draft_sequences), args.draft_sequences)?;
    let (slots, batch) = (capacity.context_slots, capacity.max_batch_sequences);
    let (format, linear) = (GlmDraftRepresentation::from_fp8_option(args.draft_fp8), args.draft_linear.code() as u8);
    input.speculation = true;
    if split {
        process.draft_tp2 = drafter_tp2_inventory(dir, capacity, &sms, format, linear, args.draft_kv_cache)?;
    } else {
        let (bytes, scratch) = drafter_inventory(&config, slots, batch, &sms, format, linear, args.draft_kv_cache)?;
        input.drafter_bytes = bytes.memory.resident;
        input.drafter_weights = bytes.resident_weights;
        input.drafter_scratch = scratch;
        input.drafter_requests = draft_device_requests(&config, slots, batch, &sms, format, linear, args.draft_kv_cache)?;
    }
    process.draft(dir, format, cards, split)?;
    process.draft_push = DraftPush::for_snapshot(dir, format)?.map(|push| push.for_tp(1 + usize::from(split))).transpose()?;
    Ok((input, process))
}

/// The code mixes of the published 4 bpw packages: class X.
const PUBLISHED_MIXES: [(i64, &[&str]); 4] = [(41, &["fq2p5", "fq3", "fq3p5"]), (42, &["fq3", "fq3p5", "fq4"]),
    (43, &["fq3p5", "fq4", "fq4p5"]), (44, &["fq4", "fq4p5", "fq5"])];

/// A package with a whole dense core and the published mixes, and a coordinator build with every INT8 decode program for
/// it. The tests take programs away.
struct DecodeKit {
    /// 1 or 2. One card launches with two Sparks.
    cards: usize,
    input: cuteafd_loader_plan::plan::PlanInput,
    kit: tempfile::TempDir,
    /// The experts' package of each card.
    package: std::path::PathBuf,
    dense: serde_json::Value,
    draft: tempfile::TempDir,
    _snapshot: tempfile::TempDir,
}

impl DecodeKit {
    fn new() -> Result<Self> { Self::on(2) }

    fn on(cards: usize) -> Result<Self> { Self::build(cards, usize::MAX) }

    /// The package with the first `tower` tensors of the vision tower.
    fn build(cards: usize, tower: usize) -> Result<Self> {
        use crate::shared::experts::rtx::exl3::fitq2::fixture::write_rtx_slot_package;
        use cuteafd_loader_glm5_flash::families::glm5_flash::{core::CoreInventory, core_admission::{fixture, STACK_GROUPS}};
        use cuteafd_loader_io::{Exl3Codebook, formats::{dense_trellis::TrellisSide, exl3_storage::FITQ_Q4K6, fitq2::slots::SlotClass::X}};
        let snapshot = tempfile::tempdir()?;
        let cfg = target_config(&PUBLISHED_MIXES)?;
        generate_target_with_head(snapshot.path(), &PUBLISHED_MIXES, Some(&cfg), Some(("fq6", [8192, 4096])), tower)?;
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(snapshot.path(), cuteafd_loader_glm5_flash::FAMILIES)?;
        // Whole and split matrices, as MLA layers have them on two cards.
        let core = CoreInventory::for_decode(&cfg, input.checkpoint(), Policy::Int8)?;
        let (mut shapes, mut groups) = (vec![], vec![]);
        for (ranks, layer) in (1..=cards).flat_map(|ranks| (0..cfg.layers).map(move |layer| (ranks, layer))) {
            let weights = core.layer_weights(&cfg, layer, ranks, None)?.remove(0);
            shapes.extend(weights.values().map(|w| (w.shape[1], w.shape[0], if w.side == TrellisSide::Input { 2 } else { 1 })));
            groups.extend(STACK_GROUPS.iter().filter_map(|group| {
                let pair = group.iter().map(|&name| weights.get(name)).collect::<Option<Vec<_>>>()?;
                Some((pair[0].shape[1], pair.iter().map(|w| w.shape[0]).collect::<Vec<_>>()))
            }));
        }
        shapes.sort();
        shapes.dedup();
        groups.sort();
        groups.dedup();
        let dense = fixture::package(&cfg, &[FITQ_Q4K6], &shapes, Some((cfg.hidden, cfg.vocab_size)), &groups)?;
        let kit = tempfile::tempdir()?;
        let package = kit.path().join("exl3").join(Exl3Codebook::FitqF32.package_name("glmf", X.menu())).join(format!("rtx-tp{cards}"));
        write_rtx_slot_package(&package, cuteafd_core::ExpertGeometry::GLM5_FLASH, cards, X, INPUT_MAJOR, [12, 0], "fp32",
            &[1, 80, 128, 256, 1024, 2048, 2752, 4096], true, true)?;
        let draft = tempfile::tempdir()?;
        cuteafd_loader_glm5_flash::plan::testing::write_dflash2(draft.path(), cfg.vocab_size);
        let built = Self { cards, input, kit, package, dense, draft, _snapshot: snapshot };
        built.experts()?;
        built.core(|_| true)?;
        Ok(built)
    }

    fn manifest(&self) -> std::path::PathBuf { self.kit.path().join("PROGRAMS.json") }

    /// Install the experts' three INT8 decode programs.
    fn experts(&self) -> Result<()> {
        crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_a8_decode(&self.package,
            cuteafd_core::ExpertGeometry::GLM5_FLASH, self.cards, cuteafd_loader_io::formats::fitq2::slots::SlotClass::X, INPUT_MAJOR, false)
    }

    /// The settings of a start on the kit's cards with `sparks`.
    fn launch(&self, sparks: usize, extra: &[&str]) -> super::super::EngineArgs {
        let peers = vec!["127.0.0.1:1"; sparks].join(",");
        let mut settings = if self.cards == 2 { vec!["--split-device", "1"] } else { vec![] };
        settings.extend(if sparks == 0 { vec!["--local-experts"] } else { vec!["--peers", &peers] });
        settings.extend(extra);
        let mut args = super::super::draft_cli_tests::parse(&settings);
        args.native_lib = self.kit.path().join("libcuteafd_native.so");
        args.manifest = self.manifest();
        args
    }

    /// Install the kit's dense programs beside the family's published step programs, which a plan needs.
    fn publish(&self) -> Result<()> {
        let mut manifest = self.dense.clone();
        let published = cuteafd_core::paths::placement_inputs_manifest().context("no published programs")?;
        let mut published: serde_json::Value = serde_json::from_slice(&std::fs::read(published)?)?;
        manifest["capacities"] = published["capacities"].take();
        let programs = manifest["programs"].as_array_mut().context("dense programs")?;
        let own: std::collections::BTreeSet<_> = programs.iter().map(|p| p["name"].to_string()).collect();
        programs.extend(published["programs"].as_array_mut().context("programs")?.drain(..)
            .filter(|p| p["name"].as_str().is_some_and(|name| name.starts_with("glmf")) && !own.contains(&p["name"].to_string())));
        Ok(std::fs::write(self.manifest(), serde_json::to_vec(&manifest)?)?)
    }

    fn program(&self, capacity: u32) -> std::path::PathBuf { self.package.join(format!("m{capacity}-a8-decode")) }

    /// Install the dense programs, those for INT8 decode where `has` says so for a matrix's shape or a stack's name.
    fn core(&self, has: impl Fn(&str) -> bool) -> Result<()> {
        let mut dense = self.dense.clone();
        let family = &mut dense["families"]["dense_trellis_k6"];
        for policy in family["row_policies"].as_array_mut().unwrap() {
            if !has(policy["shape"].as_str().unwrap()) {
                policy.as_object_mut().unwrap().retain(|key, _| !key.starts_with("a8_decode"));
            }
        }
        family["a8_decode_stacks"].as_array_mut().unwrap().retain(|stack| has(stack["stack"].as_str().unwrap()));
        Ok(std::fs::write(self.manifest(), serde_json::to_vec(&dense)?)?)
    }

    /// The whole plan for two cards of `card` bytes with all experts on them.
    fn plan(&self, card: u64, vision: MediaMode, layout: LayoutOptions) -> Result<cuteafd_loader_plan::plan::PlanReport> {
        use cuteafd_loader_plan::plan::{ExpertPlacement, PlanOptions, spec::DraftOwnership};
        Ok(self.input.plan(&PlanOptions {
            placement: ExpertPlacement::Local, draft_ownership: Some(DraftOwnership::None), decode_rows: Some(layout.decode_rows), vision,
            layout: Some(LayoutOptions { host_memory: Some(HOST),
                rtx_bytes: vec![card; 2], head_split: true,
                decode_graphs: true, workspace_manifest: Some(self.manifest()), ..layout
            }),
            ..Default::default()
        })?)
    }

    /// What `asked` comes to, as the decode and why a part is not INT8, or the refusal. The plan and the server give the
    /// same, each from the installed programs, and settling the answer again changes nothing. A drafter's verify rows are
    /// within the decode rows, so it changes nothing either.
    fn settle(&self, asked: &str, extra: &[&str]) -> Result<std::result::Result<(String, Option<String>), String>> {
        let settled = self.settle_with(asked, extra, false)?;
        assert_eq!(settled, self.settle_with(asked, extra, true)?, "{asked} {extra:?} with a drafter");
        Ok(settled)
    }

    fn settle_with(&self, asked: &str, extra: &[&str], drafter: bool) -> Result<std::result::Result<(String, Option<String>), String>> {
        use cuteafd_loader_plan::plan::{ExpertPlacement, PlanOptions, layout::LayoutOptions, spec::DraftOwnership};
        let (sparks, split) = (if self.cards == 1 { 2 } else { 0 }, self.cards == 2);
        let mut args = self.launch(sparks, &[&["--exl3-decode", asked], extra].concat());
        args.draft = drafter.then(|| self.draft.path().to_owned());
        args.tp2_dflash = drafter && split;
        let rows = u32::try_from(args.resolved_decode_rows())?;
        let view = self.input.checkpoint().view.as_ref().unwrap();
        // An input keeps the manifests it has read, and the tests replace the kit's between two starts.
        let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(view, cuteafd_loader_glm5_flash::FAMILIES)?;
        let report = input.plan(&PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(sparks), draft_ownership: Some(DraftOwnership::None), decode_rows: Some(rows),
            layout: Some(LayoutOptions { host_memory: Some(HOST),
                rtx_bytes: vec![inventory::PRO_TOTAL_BYTES; self.cards], head_split: split, glmf_drafter_disabled: !drafter,
                glmf_drafter_snapshot: args.draft.clone(), tp2_dflash: args.tp2_dflash,
                decode_graphs: true, workspace_manifest: Some(self.manifest()), decode_rows: rows,
                decode_graph_buckets: args.decode_graph_buckets.into(), onboard: args.rtx_expert_layers,
                fitq_decode: asked.parse().map_err(anyhow::Error::msg)?, ..Default::default()
            }),
            ..Default::default()
        })?;
        let warning = super::super::serve::fitq2_serving_warning(&args, view, sparks);
        Ok(match runtime::resolve_activations(&mut args, view) {
            Ok(decision) => {
                assert_eq!(report.exl3_decode.as_ref(), Some(&decision), "{asked} {extra:?}: {:?}", report.hints);
                assert_eq!(args.fitq_decode, decision.decode.into(), "{asked}");
                assert!(warning?.cell.ends_with(&format!("/decode={}", decision.decode)), "{asked}");
                assert_eq!(runtime::resolve_activations(&mut args, view)?.decode, decision.decode, "{asked}");
                Ok((decision.decode.to_string(), decision.why_exact))
            }
            Err(error) => {
                let error = format!("{error:#}");
                assert!(report.exl3_decode.is_none() && report.hints.iter().any(|hint| hint.what.contains(&error)),
                    "{asked} {extra:?}: {error} against {:?}", report.hints);
                Err(error)
            }
        })
    }

    /// Each request runs as asked, with nothing to explain.
    fn runs(&self, cases: &[(&str, &str)], extra: &[&str]) -> Result<()> {
        for &(asked, decode) in cases {
            assert_eq!(self.settle(asked, extra)?, Ok((decode.to_owned(), None)), "{asked} {extra:?}");
        }
        Ok(())
    }

    /// Each request is refused with all of `named`.
    fn refuses(&self, asked: &[&str], extra: &[&str], named: &[&str]) -> Result<()> {
        for asked in asked {
            let error = self.settle(asked, extra)?.expect_err("the launch started");
            assert!(named.iter().all(|name| error.contains(name)), "{asked} {extra:?}: {error}");
        }
        Ok(())
    }

    /// Each request falls back to its decode, for a reason with all of `named`. `by_name` is refused.
    fn falls_back(&self, cases: &[(&str, &str)], by_name: &[&str], extra: &[&str], named: &[&str]) -> Result<()> {
        for &(asked, decode) in cases {
            let (found, why) = self.settle(asked, extra)?.map_err(anyhow::Error::msg)?;
            let why = why.context("fell back without a reason")?;
            assert_eq!(found, decode, "{asked} {extra:?}: {why}");
            assert!(named.iter().all(|name| why.contains(name)), "{asked} {extra:?}: {why}");
        }
        self.refuses(by_name, extra, named)
    }
}

/// The plan and the start charge the same drafter: split over both cards by default, whole on the first with
/// `TP2_DFLASH=off`, none with `SPECULATOR=off`.
#[test]
fn glmf_fitq2_plan_and_start_charge_the_same_drafter() -> Result<()> {
    use cuteafd_core::memory_layout::Category::Drafter;
    use cuteafd_loader_plan::plan::{ExpertPlacement, PlanOptions, layout::LayoutOptions, spec::DraftOwnership};
    if receipt_child("glmf_fitq2_plan_and_start_charge_the_same_drafter")? { return Ok(()); }
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH).map_err(|_| anyhow::anyhow!("geometry set"))?;
    let kit = DecodeKit::new()?;
    kit.publish()?;
    let plan = |split: Option<bool>, snapshot: &Path| kit.input.plan(&PlanOptions {
        placement: ExpertPlacement::Local, draft_ownership: Some(DraftOwnership::None), decode_rows: Some(64),
        layout: Some(LayoutOptions { host_memory: Some(HOST),
            rtx_bytes: vec![inventory::PRO_TOTAL_BYTES; 2], head_split: true, decode_graphs: true,
            glmf_drafter_disabled: split.is_none(), tp2_dflash: split == Some(true),
            glmf_drafter_snapshot: split.map(|_| snapshot.into()),
            workspace_manifest: Some(kit.manifest()), decode_rows: 64, fitq_prefill: "exact".parse().unwrap(),
            ..Default::default()
        }),
        ..Default::default()
    });

    let mut args = super::super::draft_cli_tests::parse(&["--split-device", "1", "--local-experts", "--exl3-prefill", "exact"]);
    args.native_lib = kit.kit.path().join("libcuteafd_native.so");
    args.manifest = kit.manifest();
    args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
    let view = kit.input.checkpoint().view.as_ref().unwrap();
    let cfg = GlmNextConfig::from_hf(&view.config()?)?.with_kv_cache(args.mla_kv_cache.glm_flash()?)?;
    let mut target = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
    (target.spark_ranks, target.prefill_lanes, target.prefill_rows) = (0, 1, args.prefill_rows as u64);
    target.decode_rows = args.program_decode_rows() as u64;
    (target.speculation, target.drafter_bytes, target.drafter_weights.0) = (false, 0, 0);
    (target.expert_workspace, target.tp2_workspace) = (0, [0; 2]);
    let mut pools = Vec::new();
    push::register_push_pricer();
    // First everything mounted, then the drafter pushed, then the target too.
    for (split, pushed, target_pushed) in [(None, false, false), (Some(true), false, false), (Some(false), false, false),
        (Some(true), true, false), (Some(false), true, false), (None, true, true), (Some(true), true, true), (Some(false), true, true)] {
        if pushed { push::mark_namespace(kit.draft.path())?; }
        if target_pushed { push::mark_namespace(view.snapshot())?; }
        let report = plan(split, kit.draft.path())?;
        assert!(report.hints.is_empty(), "{split:?}: {:?}", report.hints);
        let layout = report.memory_layout.as_ref().context("no layout")?;
        args.draft = split.map(|_| kit.draft.path().to_owned());
        args.tp2_dflash = split == Some(true);
        let (input, mut process) = with_drafter(&args, target.clone(), kit.draft.path(), split)?;
        process.push_required = target_pushed;
        assert_eq!(process.draft_push.is_some(), split.is_some() && pushed);
        let read = process.allocations.iter().any(|a| a.id == "glmf.load.draft.file");
        assert_eq!(read, split.is_some() && !pushed, "only a mounted drafter is read into host memory");
        let (admitted, pending) = runtime::prepare_tp2(&args, view, input, 188, process)?;
        assert_eq!(pending.push.is_some(), target_pushed);
        for (rank, (device, started)) in layout.devices.iter().zip(&admitted.placement.items).enumerate() {
            let drafter = |items: &[cuteafd_core::memory_layout::Item]| {
                let mut items: Vec<_> = items.iter().filter(|i| i.category == Drafter).map(|i| (i.group.clone(), i.format.clone(), i.bytes)).collect();
                items.sort();
                items
            };
            let (planned, started) = (drafter(&device.items), drafter(started));
            assert_eq!(planned, started, "{split:?} card {rank}");
            assert_eq!(planned.is_empty(), split.is_none() || (split == Some(false) && rank == 1), "{split:?} card {rank}");
        }
        pools.push(layout.pool_tokens);
    }
    // The one MLA layer is on the second card, so a whole drafter costs this pool nothing.
    assert!(pools[1] < pools[0] && pools[1] < pools[2], "{pools:?}");
    // How the drafter and the target load changes nothing after the load.
    assert_eq!((&pools[1..3], &pools[..3]), (&pools[3..5], &pools[5..]), "{pools:?}");

    // A drafter that is missing, or lacks its weights, is refused by its path.
    let bare = kit.kit.path().join("bare-drafter");
    std::fs::create_dir(&bare)?;
    std::fs::copy(kit.draft.path().join("config.json"), bare.join("config.json"))?;
    for snapshot in [kit.kit.path().join("missing-drafter"), bare] {
        let report = plan(Some(true), &snapshot)?;
        let named = format!("drafter {}: No such file", snapshot.display());
        assert!(!report.executable() && report.hints.iter().any(|hint| hint.what.contains(&named)), "{:?}", report.hints);
    }
    Ok(())
}

/// Immutable target checkpoint, opened `PlanInput`, drafter snapshot, and published `glmf*`
/// programs shared read-only across `cards = 2` and `cards = 1` kits inside a single test.
struct SharedDecodeTarget {
    input: cuteafd_loader_plan::plan::PlanInput,
    cfg: GlmNextConfig,
    draft: tempfile::TempDir,
    published: std::sync::OnceLock<(serde_json::Value, Vec<serde_json::Value>)>,
    _snapshot: tempfile::TempDir,
}

impl SharedDecodeTarget {
    fn build(tower: usize) -> Result<std::sync::Arc<Self>> {
        let snapshot = tempfile::tempdir()?;
        let cfg = target_config(&PUBLISHED_MIXES)?;
        generate_target_with_head(snapshot.path(), &PUBLISHED_MIXES, Some(&cfg), Some(("fq6", [8192, 4096])), tower)?;
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(snapshot.path(), cuteafd_loader_glm5_flash::FAMILIES)?;
        let draft = tempfile::tempdir()?;
        cuteafd_loader_glm5_flash::plan::testing::write_dflash2(draft.path(), cfg.vocab_size);
        Ok(std::sync::Arc::new(Self {
            input,
            cfg,
            draft,
            published: std::sync::OnceLock::new(),
            _snapshot: snapshot,
        }))
    }

    fn published_glmf(&self) -> Result<&(serde_json::Value, Vec<serde_json::Value>)> {
        if let Some(cached) = self.published.get() {
            return Ok(cached);
        }
        let published = cuteafd_core::paths::placement_inputs_manifest().context("no published programs")?;
        let mut published: serde_json::Value = serde_json::from_slice(&std::fs::read(published)?)?;
        let capacities = published["capacities"].take();
        let programs = published["programs"].as_array_mut().context("programs")?.drain(..)
            .filter(|p| p["name"].as_str().is_some_and(|name| name.starts_with("glmf")))
            .collect();
        let _ = self.published.set((capacities, programs));
        Ok(self.published.get().unwrap())
    }
}

/// Per-card program directory backed by a shared immutable [`SharedDecodeTarget`].
struct SharedDecodeKit {
    cards: usize,
    shared: std::sync::Arc<SharedDecodeTarget>,
    kit: tempfile::TempDir,
    package: std::path::PathBuf,
    dense: serde_json::Value,
}

impl SharedDecodeKit {
    fn on(cards: usize, shared: std::sync::Arc<SharedDecodeTarget>) -> Result<Self> {
        use crate::shared::experts::rtx::exl3::fitq2::fixture::write_rtx_slot_package;
        use cuteafd_loader_glm5_flash::families::glm5_flash::{core::CoreInventory, core_admission::{fixture, STACK_GROUPS}};
        use cuteafd_loader_io::{Exl3Codebook, formats::{dense_trellis::TrellisSide, exl3_storage::FITQ_Q4K6, fitq2::slots::SlotClass::X}};
        let cfg = &shared.cfg;
        let core = CoreInventory::for_decode(cfg, shared.input.checkpoint(), Policy::Int8)?;
        let (mut shapes, mut groups) = (vec![], vec![]);
        for (ranks, layer) in (1..=cards).flat_map(|ranks| (0..cfg.layers).map(move |layer| (ranks, layer))) {
            let weights = core.layer_weights(cfg, layer, ranks, None)?.remove(0);
            shapes.extend(weights.values().map(|w| (w.shape[1], w.shape[0], if w.side == TrellisSide::Input { 2 } else { 1 })));
            groups.extend(STACK_GROUPS.iter().filter_map(|group| {
                let pair = group.iter().map(|&name| weights.get(name)).collect::<Option<Vec<_>>>()?;
                Some((pair[0].shape[1], pair.iter().map(|w| w.shape[0]).collect::<Vec<_>>()))
            }));
        }
        shapes.sort();
        shapes.dedup();
        groups.sort();
        groups.dedup();
        let dense = fixture::package(cfg, &[FITQ_Q4K6], &shapes, Some((cfg.hidden, cfg.vocab_size)), &groups)?;
        let kit = tempfile::tempdir()?;
        let package = kit.path().join("exl3").join(Exl3Codebook::FitqF32.package_name("glmf", X.menu())).join(format!("rtx-tp{cards}"));
        write_rtx_slot_package(&package, cuteafd_core::ExpertGeometry::GLM5_FLASH, cards, X, INPUT_MAJOR, [12, 0], "fp32",
            &[1, 80, 128, 256, 1024, 2048, 2752, 4096], true, true)?;
        let built = Self { cards, shared, kit, package, dense };
        built.experts()?;
        built.core(|_| true)?;
        Ok(built)
    }

    fn manifest(&self) -> std::path::PathBuf { self.kit.path().join("PROGRAMS.json") }

    fn experts(&self) -> Result<()> {
        crate::shared::experts::rtx::exl3::fitq2::fixture::write_slot_a8_decode(&self.package,
            cuteafd_core::ExpertGeometry::GLM5_FLASH, self.cards, cuteafd_loader_io::formats::fitq2::slots::SlotClass::X, INPUT_MAJOR, false)
    }

    fn launch(&self, sparks: usize, extra: &[&str]) -> super::super::EngineArgs {
        let peers = vec!["127.0.0.1:1"; sparks].join(",");
        let mut settings = if self.cards == 2 { vec!["--split-device", "1"] } else { vec![] };
        settings.extend(if sparks == 0 { vec!["--local-experts"] } else { vec!["--peers", &peers] });
        settings.extend(extra);
        let mut args = super::super::draft_cli_tests::parse(&settings);
        args.native_lib = self.kit.path().join("libcuteafd_native.so");
        args.manifest = self.manifest();
        args
    }

    fn publish(&self) -> Result<()> {
        let (capacities, glmf_programs) = self.shared.published_glmf()?;
        let mut manifest = self.dense.clone();
        manifest["capacities"] = capacities.clone();
        let programs = manifest["programs"].as_array_mut().context("dense programs")?;
        let own: std::collections::BTreeSet<_> = programs.iter().map(|p| p["name"].to_string()).collect();
        programs.extend(glmf_programs.iter().filter(|p| !own.contains(&p["name"].to_string())).cloned());
        Ok(std::fs::write(self.manifest(), serde_json::to_vec(&manifest)?)?)
    }

    fn program(&self, capacity: u32) -> std::path::PathBuf { self.package.join(format!("m{capacity}-a8-decode")) }

    fn core(&self, has: impl Fn(&str) -> bool) -> Result<()> {
        let mut dense = self.dense.clone();
        let family = &mut dense["families"]["dense_trellis_k6"];
        for policy in family["row_policies"].as_array_mut().unwrap() {
            if !has(policy["shape"].as_str().unwrap()) {
                policy.as_object_mut().unwrap().retain(|key, _| !key.starts_with("a8_decode"));
            }
        }
        family["a8_decode_stacks"].as_array_mut().unwrap().retain(|stack| has(stack["stack"].as_str().unwrap()));
        Ok(std::fs::write(self.manifest(), serde_json::to_vec(&dense)?)?)
    }

    fn settle(&self, asked: &str, extra: &[&str]) -> Result<std::result::Result<(String, Option<String>), String>> {
        let settled = self.settle_with(asked, extra, false)?;
        assert_eq!(settled, self.settle_with(asked, extra, true)?, "{asked} {extra:?} with a drafter");
        Ok(settled)
    }

    fn settle_with(&self, asked: &str, extra: &[&str], drafter: bool) -> Result<std::result::Result<(String, Option<String>), String>> {
        use cuteafd_loader_plan::plan::{ExpertPlacement, PlanOptions, layout::LayoutOptions, spec::DraftOwnership};
        let (sparks, split) = (if self.cards == 1 { 2 } else { 0 }, self.cards == 2);
        let mut args = self.launch(sparks, &[&["--exl3-decode", asked], extra].concat());
        args.draft = drafter.then(|| self.shared.draft.path().to_owned());
        args.tp2_dflash = drafter && split;
        let rows = u32::try_from(args.resolved_decode_rows())?;
        let view = self.shared.input.checkpoint().view.as_ref().unwrap();
        let input = cuteafd_loader_plan::plan::PlanInput::open_view_with_families(view, cuteafd_loader_glm5_flash::FAMILIES)?;
        let report = input.plan(&PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(sparks), draft_ownership: Some(DraftOwnership::None), decode_rows: Some(rows),
            layout: Some(LayoutOptions { host_memory: Some(HOST),
                rtx_bytes: vec![inventory::PRO_TOTAL_BYTES; self.cards], head_split: split, glmf_drafter_disabled: !drafter,
                glmf_drafter_snapshot: args.draft.clone(), tp2_dflash: args.tp2_dflash,
                decode_graphs: true, workspace_manifest: Some(self.manifest()), decode_rows: rows,
                decode_graph_buckets: args.decode_graph_buckets.into(), onboard: args.rtx_expert_layers,
                fitq_decode: asked.parse().map_err(anyhow::Error::msg)?, ..Default::default()
            }),
            ..Default::default()
        })?;
        let warning = super::super::serve::fitq2_serving_warning(&args, view, sparks);
        Ok(match runtime::resolve_activations(&mut args, view) {
            Ok(decision) => {
                assert_eq!(report.exl3_decode.as_ref(), Some(&decision), "{asked} {extra:?}: {:?}", report.hints);
                assert_eq!(args.fitq_decode, decision.decode.into(), "{asked}");
                assert!(warning?.cell.ends_with(&format!("/decode={}", decision.decode)), "{asked}");
                assert_eq!(runtime::resolve_activations(&mut args, view)?.decode, decision.decode, "{asked}");
                Ok((decision.decode.to_string(), decision.why_exact))
            }
            Err(error) => {
                let error = format!("{error:#}");
                assert!(report.exl3_decode.is_none() && report.hints.iter().any(|hint| hint.what.contains(&error)),
                    "{asked} {extra:?}: {error} against {:?}", report.hints);
                Err(error)
            }
        })
    }

    fn runs(&self, cases: &[(&str, &str)], extra: &[&str]) -> Result<()> {
        for &(asked, decode) in cases {
            assert_eq!(self.settle(asked, extra)?, Ok((decode.to_owned(), None)), "{asked} {extra:?}");
        }
        Ok(())
    }

    fn refuses(&self, asked: &[&str], extra: &[&str], named: &[&str]) -> Result<()> {
        for asked in asked {
            let error = self.settle(asked, extra)?.expect_err("the launch started");
            assert!(named.iter().all(|name| error.contains(name)), "{asked} {extra:?}: {error}");
        }
        Ok(())
    }
}

/// #1437: the plan and the start put the same layers on 1, 2 and 4 Sparks and charge the Sparks the same, whether the
/// server's build holds the Sparks' programs or not. Without all of the Sparks' INT8 programs both put every layer on the
/// cards, with one prefill wave.
#[test]
fn glmf_fitq2_plan_and_start_share_the_experts_with_sparks_alike() -> Result<()> {
    if receipt_child("glmf_fitq2_plan_and_start_share_the_experts_with_sparks_alike")? { return Ok(()); }
    let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    cuteafd_core::set_expert_geometry(geometry).map_err(|_| anyhow::anyhow!("geometry set"))?;
    let shared = SharedDecodeTarget::build(usize::MAX)?;
    let kits = [SharedDecodeKit::on(2, shared.clone())?, SharedDecodeKit::on(1, shared)?];
    for kit in &kits {
        kit.publish()?;
        check_glmf_spark_count_selection(kit)?;
    }
    // Cover all distinct (tp, ep, 288 % ep) Spark-world regimes (single, TP2, uneven exact EP3,
    // TP4, hybrid TP2+EP3, uneven remainder EP7); `check_glmf_spark_count_selection` above covers
    // every auto 1..=8 and explicit [3, 5, 6, 7] world.
    let work: Vec<(usize, usize)> = [0usize, 1]
        .into_iter()
        .flat_map(|kit_idx| [7usize, 6, 4, 3, 2, 1].into_iter().map(move |world| (kit_idx, world)))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let errors = std::sync::Mutex::new(Vec::<anyhow::Error>::new());
    let workers = 4.min(work.len());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= work.len() { break; }
                let (kit_idx, world) = work[idx];
                if let Err(err) = share_with_sparks_alike_world(&kits[kit_idx], world) {
                    errors.lock().unwrap().push(err);
                }
            });
        }
    });
    if let Some(err) = errors.into_inner().unwrap().into_iter().next() {
        return Err(err);
    }
    Ok(())
}

fn check_glmf_spark_count_selection(kit: &SharedDecodeKit) -> Result<()> {
    use cuteafd_loader_plan::plan::{ExpertPlacement, PlanOptions, layout::LayoutOptions, spec::DraftOwnership};
    let gpus = kit.cards;
    let capacity = 110u64 << 30;
    // #1505 R3 Point 2: automatic Spark count selection on GLM Flash keeps `[1, 2, 4, 8]`
    // (preserving 8 Sparks without warning!), while explicit uneven worlds emit `[UNQUALIFIED_WORK]`.
    let mut args0 = kit.launch(8, &["--rtx-expert-layers", "0", "--exl3-prefill", "exact"]);
    args0.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
    let auto_opts = PlanOptions {
        placement: ExpertPlacement::Local,
        draft_ownership: Some(DraftOwnership::None),
        decode_rows: Some(64),
        layout: Some(LayoutOptions {
            host_memory: Some(HOST),
            rtx_bytes: vec![inventory::PRO_TOTAL_BYTES; gpus],
            head_split: gpus == 2,
            decode_graphs: true,
            force_gpu_embedding: true,
            glmf_drafter_disabled: true,
            spark_bytes: capacity,
            workspace_manifest: Some(kit.manifest()),
            decode_rows: 64,
            onboard: args0.rtx_expert_layers,
            fitq_prefill: args0.fitq_prefill,
            ..Default::default()
        }),
        ..Default::default()
    };
    for (available, want) in [(8usize, 8usize), (7, 4), (6, 4), (5, 4), (4, 4), (3, 2), (2, 2), (1, 1)] {
        let report = kit.shared.input.plan_spark_count(&auto_opts, available, None)?;
        assert!(report.placement_supported, "GLM Flash auto {available}: {:?}", report.hints);
        assert_eq!(report.spark_ranks, want, "GLM Flash auto {available}");
        assert_eq!(report.spark_count_warning.is_some(), available != want, "GLM Flash auto {available}");
        assert!(
            report.unqualified_work_warnings.iter().all(|w| w.area != "fitq2_spark_world"),
            "GLM Flash auto {available} must not emit fitq2_spark_world: {:?}",
            report.unqualified_work_warnings
        );
    }
    for sparks in [3usize, 5, 6, 7] {
        let report = kit.shared.input.plan_spark_count(&auto_opts, 8, Some(sparks))?;
        assert!(report.placement_supported, "GLM Flash explicit {sparks}: {:?}", report.hints);
        assert_eq!(report.spark_ranks, sparks, "GLM Flash explicit {sparks}");
        assert!(
            report
                .unqualified_work_warnings
                .iter()
                .any(|w| w.area == "fitq2_spark_world" && w.family == "glm5_flash"),
            "GLM Flash explicit {sparks} must emit fitq2_spark_world: {:?}",
            report.unqualified_work_warnings
        );
    }
    Ok(())
}

fn share_with_sparks_alike_world(kit: &SharedDecodeKit, world: usize) -> Result<()> {
    use crate::shared::{experts::rtx::exl3::fitq2::fixture::write_slot_a8_decode_ep, placement::fitq2_fixture::write_spark_fitq2_slot_package};
    use cuteafd_core::memory_layout::DeviceKind;
    use cuteafd_loader_io::formats::fitq2::slots::SlotClass::X;
    use cuteafd_loader_placement::placement::{Onboard, planner as p};
    use cuteafd_loader_plan::plan::{ExpertPlacement, PlanOptions, layout::LayoutOptions, spec::DraftOwnership};
    let (gpus, geometry) = (kit.cards, cuteafd_core::ExpertGeometry::GLM5_FLASH);
    let view = kit.shared.input.checkpoint().view.as_ref().unwrap();
    let capacity = 110u64 << 30;
    let card = std::cell::Cell::new(inventory::PRO_TOTAL_BYTES);
    let charges = |items: &[cuteafd_core::memory_layout::Item]| {
        let mut items: Vec<_> = items.iter().map(|item| (item.group.clone(), item.bytes)).collect();
        items.sort();
        items
    };
    let launch = |world: usize, setting: &str, drafter: Option<bool>, prefill: &str| {
        let mut args = kit.launch(world, &["--rtx-expert-layers", setting, "--exl3-prefill", prefill]);
        args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
        args.draft = drafter.map(|_| kit.shared.draft.path().to_owned());
        args.tp2_dflash = drafter == Some(true);
        args
    };
    let plan = |args: &super::super::EngineArgs, world: usize, drafter: Option<bool>| {
        kit.shared.input.plan(&PlanOptions {
            placement: ExpertPlacement::from_spark_ranks(world), draft_ownership: Some(DraftOwnership::None), decode_rows: Some(64),
            layout: Some(LayoutOptions { host_memory: Some(HOST),
                rtx_bytes: vec![card.get(); gpus], head_split: gpus == 2, decode_graphs: true, force_gpu_embedding: true,
                glmf_drafter_disabled: drafter.is_none(), tp2_dflash: drafter == Some(true),
                glmf_drafter_snapshot: drafter.map(|_| kit.shared.draft.path().into()),
                spark_bytes: capacity, workspace_manifest: Some(kit.manifest()),
                decode_rows: 64, onboard: args.rtx_expert_layers, fitq_prefill: args.fitq_prefill, ..Default::default()
            }),
            ..Default::default()
        })
    };
    let cfg = &kit.shared.cfg;
    let started = |args: &mut super::super::EngineArgs, world: usize, drafter, onboard, (waves, rows): (u64, u64)| {
        let cfg = cfg.clone().with_kv_cache(args.mla_kv_cache.glm_flash()?)?;
        let mut input = inputs(&cfg, gpus, card.get());
        args.prefill_rows = rows.try_into()?;
        (input.spark_ranks, input.prefill_lanes, input.prefill_rows, input.onboard) = (world, waves, rows, onboard);
        input.decode_rows = args.program_decode_rows() as u64;
        (input.speculation, input.drafter_bytes, input.drafter_weights.0) = (false, 0, 0);
        (input.expert_workspace, input.tp2_workspace) = (0, [0; 2]);
        let (input, process) = with_drafter(args, input, kit.shared.draft.path(), drafter)?;
        let process = process.with_spark_capacities(vec![capacity; world]);
        let (admitted, pending) = runtime::prepare_tp2(args, view, input, 188, process)?;
        let prefill = pending.reported_prefill(args, !admitted.working.rtx_layers.is_empty())?.0;
        Ok::<_, anyhow::Error>((admitted, pending.workers.is_some(), prefill))
    };
    // The plan's layers on the cards, its prefill waves, and what it charges each Spark, checked against the start's.
    let start = |world: usize, setting: &str, drafter: Option<bool>| -> Result<(usize, u64, usize)> {
        let at = format!("{gpus} cards, {world} Sparks, RTX_EXPERT_LAYERS={setting}, drafter {drafter:?}");
        let mut args = launch(world, setting, drafter, "exact");
        let report = plan(&args, world, drafter)?;
        assert!(report.placement_supported && report.solver_placement.is_some(), "{at}: {:?}", report.hints);
        let (waves, rows) = (report.prefill_waves.context("no waves")?, report.prefill_unit_rows.context("no rows")?);
        let cards = report.onboard_layers.context("no split")?;
        let layout = report.memory_layout.as_ref().context("no layout")?;
        let planned: Vec<_> = layout.devices.iter().filter(|device| device.kind == DeviceKind::Spark)
            .map(|device| charges(&device.items)).collect();
        let sparks = if cards == 4 { 0 } else { world };
        assert_eq!(planned.len(), sparks, "{at}");
        assert_eq!(sparks > 0, report.spark_rank_share > 0.0, "{at}");
        assert!(report.spark_rank_share < 1.1, "{at}: a Spark holds {} of the experts", report.spark_rank_share);
        assert!(report.unqualified_work_warnings[0].cell.starts_with(&format!("{gpus}xRTX+{sparks}xSpark/")), "{at}");
        let has_uneven_warning = report.unqualified_work_warnings.iter().any(|w| w.area == "fitq2_spark_world");
        let expect_uneven_warning = sparks > 0
            && !cuteafd_core::tp_units::fitq_spark_world_is_auto("glm5_flash", Some(geometry.intermediate as usize), sparks);
        assert_eq!(has_uneven_warning, expect_uneven_warning, "{at}: {:?}", report.unqualified_work_warnings);

        // The plan's own choice of a split starts as that number of layers.
        let (admitted, workers, _) = started(&mut args, world, drafter, Onboard::Layers(cards), (waves, rows)).with_context(|| at.clone())?;
        assert_eq!((admitted.working.rtx_layers.len(), workers), (cards, sparks > 0), "{at}");
        for (rank, planned) in planned.into_iter().enumerate() {
            let started = admitted.solved.items(p::Location { device: p::Device::Spark(rank as u8), domain: p::Domain::Managed })?;
            assert_eq!(planned, charges(&started), "{at}, Spark {rank}");
        }
        Ok((cards, waves, sparks))
    };
    let both = |world, setting: &str| start(world, setting, None);
    let split_info = cuteafd_core::tp_units::fitq_spark_split(world, geometry.intermediate as usize)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let remote = ["0", "1", "all", "auto"].map(|setting| both(world, setting));
    let remote = remote.into_iter().collect::<Result<Vec<_>>>()?;
    assert_eq!((remote[0].0, remote[1].0, remote[2]), (0, 1, (4, 1, 0)), "{world} Sparks");
    for split in [true, false].into_iter().filter(|&split| gpus == 2 || !split) {
        assert_eq!(start(world, "0", Some(split))?, remote[0], "{world} Sparks with a drafter, split {split}");
    }
    assert!(remote[0].1 > 1, "{world} Sparks run {} prefill waves", remote[0].1);
    // On small cards `auto` shares the layers, and the plan's split starts.
    card.set(if gpus == 2 { 12 << 30 } else { 16 << 30 });
    for drafter in [None, Some(gpus == 2)] {
        let (layers, _, sparks) = start(world, "auto", drafter)?;
        assert!((1..4).contains(&layers) && sparks == world, "{gpus} cards, {world} Sparks: {layers} layers on the cards");
    }
    card.set(inventory::PRO_TOTAL_BYTES);

    let ranks: Vec<_> = (0..world).map(|rank| kit.package.with_file_name(format!("tp{world}-rank{rank}"))).collect();
    for rank in &ranks {
        write_spark_fitq2_slot_package(rank, geometry, split_info.tp, split_info.ep, X, INPUT_MAJOR, &[1, 80, 128, 256, 1024, 2048, 2752, 4096], "bf16", true)?;
        write_slot_a8_decode_ep(rank, geometry, split_info.tp, split_info.ep, X, INPUT_MAJOR, true)?;
    }
    for (setting, remote) in ["0", "1", "all", "auto"].iter().zip(&remote) {
        assert_eq!(both(world, setting)?, *remote, "{world} Sparks, RTX_EXPERT_LAYERS={setting}, with the Sparks' programs");
    }
    // Sparks without INT8 prefill programs refuse a launch that asks for them only if they take part. Without them the
    // cards' package alone decides.
    for rank in &ranks {
        for entry in std::fs::read_dir(rank)? {
            let programs = entry?.path();
            if programs.to_string_lossy().ends_with("-a8") { std::fs::remove_dir_all(programs)?; }
        }
    }
    const INT8: &str = "core:exact,rtx:int8";
    for (setting, onboard) in [("auto", Onboard::Auto), ("all", Onboard::Layers(4))] {
        let mut args = launch(world, setting, None, INT8);
        let report = plan(&args, world, None)?;
        assert!(report.placement_supported && report.onboard_layers == Some(4), "{world} Sparks, {setting}: {:?}", report.hints);
        let (admitted, workers, prefill) = started(&mut args, world, None, onboard, (1, 256))?;
        assert_eq!((admitted.working.rtx_layers.len(), workers, prefill.as_str()), (4, false, INT8), "{world} Sparks, {setting}");
    }
    for layers in [0, 1] {
        let mut args = launch(world, &layers.to_string(), None, INT8);
        let hints = format!("{:?}", plan(&args, world, None)?.hints);
        let error = started(&mut args, world, None, Onboard::Layers(layers), (1, 256)).err().context("started")?;
        for refusal in [hints, format!("{error:#}")] {
            for part in ["expert layers are on Sparks", "the installed package of the Sparks can't prefill as EXL3_PREFILL=",
                "RTX_EXPERT_LAYERS=all"] { assert!(refusal.contains(part), "{refusal:?} lacks {part:?}"); }
        }
    }
    std::fs::remove_dir_all(ranks[world - 1].join("m16-a8-decode"))?;
    assert_eq!(both(world, "auto")?, (4, 1, 0), "{world} Sparks without one program");
    Ok(())
}

/// #1437: a pushed package goes to both cards and the Sparks as one group. The plan and the start charge the same for it,
/// only the load differs from a mounted start.
#[test]
fn glmf_fitq2_cards_and_sparks_receive_in_one_push_group() -> Result<()> {
    if receipt_child("glmf_fitq2_cards_and_sparks_receive_in_one_push_group")? { return Ok(()); }
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH).map_err(|_| anyhow::anyhow!("geometry set"))?;
    push::register_push_pricer();
    let shared = SharedDecodeTarget::build(usize::MAX)?;
    let view = shared.input.checkpoint().view.as_ref().unwrap();
    push::mark_namespace(view.snapshot())?;
    let tower_weights = crate::shared::vision::TowerSpec::glm_flash_view(view, 4096)?.native.weight_bytes;
    let kits = [SharedDecodeKit::on(2, shared.clone())?, SharedDecodeKit::on(1, shared)?];
    for kit in &kits { kit.publish()?; }
    let work: Vec<(usize, usize)> = [0usize, 1]
        .into_iter()
        .flat_map(|kit_idx| [6usize, 4, 3, 2, 1].into_iter().map(move |world| (kit_idx, world)))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let errors = std::sync::Mutex::new(Vec::<anyhow::Error>::new());
    let workers = 4.min(work.len());
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= work.len() { break; }
                let (kit_idx, world) = work[idx];
                if let Err(err) = one_push_group_world(&kits[kit_idx], world, tower_weights) {
                    errors.lock().unwrap().push(err);
                }
            });
        }
    });
    if let Some(err) = errors.into_inner().unwrap().into_iter().next() {
        return Err(err);
    }
    Ok(())
}

fn one_push_group_world(kit: &SharedDecodeKit, world: usize, tower_weights: u64) -> Result<()> {
    use cuteafd_loader_placement::placement::Onboard;
    use cuteafd_core::memory_layout::Category;
    use cuteafd_loader_plan::plan::{ExpertPlacement, PlanOptions, layout::LayoutOptions, spec::DraftOwnership};
    use cuteafd_loader_placement::placement::planner as p;
    let gpus = kit.cards;
    let view = kit.shared.input.checkpoint().view.as_ref().unwrap();
    let capacity = 110u64 << 30;
    let cfg = &kit.shared.cfg;
    let tower = cuteafd_loader_plan::plan::encoder::EncoderPlacement {
        kind: cuteafd_loader_plan::plan::encoder::EncoderKind::Rtx { gpu: gpus - 1 },
        weights: tower_weights,
        scratch: cuteafd_loader_glm5_flash::plan::layout::glm5_flash::GLM_FLASH_ENCODER_SCRATCH_BYTES,
        replicas: vec![], reason: "bundled tower".into(), shortfall: 0,
    };
    for (onboard, cards) in [(Onboard::Layers(0), 0), (Onboard::Layers(1), 1), (Onboard::Auto, 4)] {
        for drafter in [None, Some(gpus == 2)] {
            let at = format!("{gpus} cards, {world} Sparks, {onboard:?}, drafter {drafter:?}");
            let mut args = kit.launch(world, &["--exl3-prefill", "exact"]);
            args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
            (args.draft, args.tp2_dflash) = (drafter.map(|_| kit.shared.draft.path().to_owned()), drafter == Some(true));
            let cfg = cfg.clone().with_kv_cache(args.mla_kv_cache.glm_flash()?)?;
            let mut input = inputs(&cfg, gpus, inventory::PRO_TOTAL_BYTES);
            args.prefill_rows = 256;
            (input.spark_ranks, input.prefill_lanes, input.prefill_rows, input.onboard) = (world, 1, 256, onboard);
            input.decode_rows = args.program_decode_rows() as u64;
            (input.speculation, input.drafter_bytes, input.drafter_weights.0) = (false, 0, 0);
            (input.expert_workspace, input.tp2_workspace) = (0, [0; 2]);
            let (input, process) = with_drafter(&args, input, kit.shared.draft.path(), drafter)?;
            let mut process = process.with_spark_capacities(vec![capacity; world]);
            process.encoders.push(tower.clone());
            let (mounted, _) = runtime::prepare_tp2(&args, view, input.clone(), 188, process.clone())?;
            process.push_required = true;
            let (pushed, pending) = runtime::prepare_tp2(&args, view, input.clone(), 188, process.clone()).with_context(|| at.clone())?;
            assert!(pending.push.is_some() && pending.workers.is_some() == (cards < 4), "{at}");
            assert_eq!((pushed.working.rtx_layers.len(), &pushed.working.spark_layers), (cards, &mounted.working.spark_layers), "{at}");
            assert_eq!(pushed.placement.pool_tokens, mounted.placement.pool_tokens, "{at}");
            let home = pushed.solved.facts.allocations.iter().find(|a| a.id == "glmf.encoder.0.0.weights").context("no tower")?;
            assert_eq!((home.location, home.bytes), (Location::coordinator(gpus as u8 - 1), tower.weights), "{at}");
            let charged = |admitted: &AdmittedGlmf, load: bool| admitted.solved.facts.allocations.iter()
                .filter(|a| (a.category == Category::Staging && a.lifetime.last == p::Phase::Load) == load).cloned().collect::<Vec<_>>();
            assert_eq!(charged(&pushed, false), charged(&mounted, false), "{at}");
            let receivers = charged(&pushed, true);
            assert!(!receivers.iter().any(|a| ["FITQ target reader", "FITQ Spark expert reader"].contains(&a.group.as_str())), "{at}");
            let sparks = receivers.iter().filter(|a| a.group == "FITQ Spark push receiver").count();
            assert_eq!(sparks, if cards < 4 { world } else { 0 }, "{at}");
            runtime::resolve_activations(&mut args, view)?; // The plan too resolves `auto` before its admission.
            let options = LayoutOptions { rtx_bytes: vec![inventory::PRO_TOTAL_BYTES; gpus], head_split: gpus == 2, decode_graphs: true,
                workspace_manifest: Some(kit.manifest()), decode_rows: 64, fitq_prefill: args.fitq_prefill,
                fitq_decode: args.fitq_decode, ..Default::default() };
            let planned = cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::admit(view, input, 188, &options, process)
                .with_context(|| at.clone())?;
            let [plan, start] = [&planned, &pushed].map(|admitted| &admitted.solved.facts.allocations);
            let differ = plan.iter().filter(|a| !start.contains(a)).chain(start.iter().filter(|a| !plan.contains(a)))
                .map(|a| (&a.id, a.bytes)).collect::<Vec<_>>();
            assert!(differ.is_empty(), "{at}: {differ:?}");
        }
    }
    let options = PlanOptions { placement: ExpertPlacement::from_spark_ranks(world),
        draft_ownership: Some(DraftOwnership::None), decode_rows: Some(64), layout: Some(LayoutOptions { host_memory: Some(HOST),
            rtx_bytes: vec![inventory::PRO_TOTAL_BYTES; gpus], head_split: gpus == 2, decode_graphs: true, glmf_drafter_disabled: true,
            spark_bytes: capacity, workspace_manifest: Some(kit.manifest()), decode_rows: 64, onboard: "0".parse().ok(),
            fitq_prefill: "exact".parse().unwrap(), ..Default::default() }), ..Default::default() };
    // `SPARK_MEMORY_CAP` is what a worker may allocate, however much the Spark has.
    for cap in [None, Some(capacity - (4 << 30))] {
        let policy = cuteafd_core::memory_policy::MemoryPolicy { spark_cap: cap, ..cuteafd_core::memory_policy::MemoryPolicy::current() };
        let report = policy.scoped(|| kit.shared.input.plan(&options))?;
        assert!(report.hints.is_empty(), "{world} Sparks: {:?}", report.hints);
        let budgets = report.memory_layout.context("no layout")?.devices.iter()
            .filter(|d| d.kind == cuteafd_core::memory_layout::DeviceKind::Spark).map(|d| d.worker_budget_bytes).collect::<Vec<_>>();
        assert_eq!(budgets, vec![cap.unwrap_or(capacity); world]);
    }
    Ok(())
}

const INPUT_MAJOR: cuteafd_loader_placement::formats::fitq2::ExpertTileOrder =
    cuteafd_loader_placement::formats::fitq2::ExpertTileOrder::InputMajor;
const CORE: &str = "core:int8,rtx:exact";
const EXPERTS: &str = "core:exact,rtx:int8";

/// Plan and server settle `EXL3_DECODE` alike: with every program both parts decode in INT8, and a build with only some of
/// a part's programs is refused.
#[test]
fn glmf_fitq2_plan_and_server_settle_decode_alike() -> Result<()> {
    let shared = SharedDecodeTarget::build(usize::MAX)?;
    let kits = [SharedDecodeKit::on(2, shared.clone())?, SharedDecodeKit::on(1, shared)?];
    let results: Vec<Result<()>> = std::thread::scope(|scope| {
        let handles: Vec<_> = kits.iter().map(|kit| scope.spawn(|| settle_decode_alike(kit))).collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for res in results { res?; }
    Ok(())
}

fn settle_decode_alike(kit: &SharedDecodeKit) -> Result<()> {
    for rows in ["64", "128"] {
        kit.runs(&[("auto", "int8"), ("int8", "int8"), ("exact", "exact"), ("rtx:int8", EXPERTS), ("core:int8", CORE),
            ("core:int8,rtx:auto", "int8"), ("core:auto,rtx:int8", "int8")], &["--decode-rows", rows])?;
    }
    // Bucketed graphs need live-row programs, which the core has at 16 bits only.
    let bucketed = ["--decode-graph-buckets", "on"];
    kit.refuses(&["int8", "core:int8"], &bucketed, &["DECODE_GRAPH_BUCKETS=on", "live-row"])?;
    kit.runs(&[("rtx:int8", EXPERTS), ("exact", "exact")], &bucketed)?;

    // One program of the experts is missing, then one matrix of the core and one of its stacks.
    std::fs::remove_dir_all(kit.program(16))?;
    let error = kit.settle("auto", &[])?.expect_err("a build with only some of the programs started");
    assert!(!error.contains("m1-a8-decode") && !error.contains("m64-a8-decode"), "{error}");
    kit.refuses(&["auto", "int8", "rtx:int8", "core:int8,rtx:auto"], &[], &["m16-a8-decode", "only some"])?;
    kit.runs(&[("exact", "exact"), ("core:int8", CORE)], &[])?;
    kit.experts()?;
    let whole = kit.dense["families"]["dense_trellis_k6"].clone();
    for (shape, named) in [(&whole["row_policies"][0]["shape"], "layers."), (&whole["a8_decode_stacks"][0]["stack"], "the stack ")] {
        kit.core(|name| name != shape)?;
        kit.refuses(&["auto", "int8", "core:int8", "core:auto,rtx:int8"], &[], &["for the dense core", named, "only some"])?;
        kit.runs(&[("exact", "exact"), ("rtx:int8", EXPERTS)], &[])?;
    }
    kit.core(|_| true)?;

    // One program of the experts reads the weights in another order than the others, or can't be read: errors of their
    // own, not reasons for 16 bits.
    let path = kit.program(16).join("v41_exl3.json");
    let mut manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
    manifest["fitq2_routed_layout"] = "option_c_n64_major".into();
    for (contents, named) in [(serde_json::to_vec(&manifest)?, "tile order"), (b"{".to_vec(), "m16-a8-decode")] {
        std::fs::write(&path, contents)?;
        kit.refuses(&["auto", "int8"], &[], &["m16-a8-decode", named])?;
        assert!(!kit.settle("auto", &[])?.unwrap_err().contains("16 bits"));
        kit.runs(&[("exact", "exact"), ("core:int8", CORE)], &[])?;
    }
    Ok(())
}

/// The whole plan puts the tower of a package on the card asked for and charges it there. `auto` goes without it rather
/// than below the smallest pool. An explicit request that can't be met is refused by name.
#[test]
fn glmf_fitq2_plan_places_and_charges_the_tower() -> Result<()> {
    use cuteafd_loader_plan::plan::encoder::EncoderKind;
    const TOWER: u64 = 1_128_026_176 + 791_907_584;
    let whole = glm5_flash_vision_tensors().len();
    for tower in [whole, whole - 1, 0] {
        let kit = DecodeKit::build(2, tower)?;
        kit.publish()?;
        // The encoder's card, what it's charged on each card, and the pool; or the refusal.
        let plan = |card: u64, vision| -> Result<std::result::Result<(Option<usize>, [u64; 2], u64), String>> {
            let report = kit.plan(card, vision, LayoutOptions { decode_rows: 64, force_gpu_embedding: true, glmf_drafter_disabled: true,
                fitq_prefill: "exact".parse().unwrap(), ..Default::default() })?;
            assert_eq!(report.vision, vision);
            if !report.fits || !report.placement_supported {
                return Ok(Err(report.hints.iter().map(|hint| hint.what.as_str()).collect::<Vec<_>>().join("\n")));
            }
            let layout = report.memory_layout.as_ref().context("no layout")?;
            let charged = [0, 1].map(|card| layout.devices[card].items.iter()
                .filter(|item| item.group.starts_with("vision ")).map(|item| item.bytes).sum());
            let encoder = report.encoder.context("no encoder")?;
            assert_eq!(encoder.admitted_bytes(), charged.iter().sum::<u64>());
            Ok(Ok((match encoder.kind { EncoderKind::Rtx { gpu } => Some(gpu), EncoderKind::Off => None, kind => panic!("{kind:?}") },
                charged, layout.pool_tokens)))
        };
        let (large, small) = (inventory::PRO_TOTAL_BYTES, 12 << 30);
        for card in [large, small] {
            let off = plan(card, MediaMode::Off)?.map_err(anyhow::Error::msg)?;
            assert_eq!((off.0, off.1), (None, [0; 2]), "{tower} tensors");
            let auto = plan(card, MediaMode::Auto)?;
            match tower {
                0 => assert_eq!(auto, Ok(off)),
                n if n < whole => assert!(auto.unwrap_err().contains("resident tower needs")),
                _ if card == small => assert_eq!(auto, Ok(off)),
                _ => assert_eq!(auto.map(|(on, charged, _)| (on, charged)), Ok((Some(0), [TOWER, 0]))),
            }
            for (gpu, charged) in [(0, [TOWER, 0]), (1, [0, TOWER])] {
                let asked = plan(card, MediaMode::Rtx(Some(gpu)))?;
                match tower {
                    0 => assert!(asked.unwrap_err().contains("no model.visual tensors")),
                    n if n < whole => assert!(asked.unwrap_err().contains("resident tower needs")),
                    _ if card == small => assert!(asked.unwrap_err().contains("cannot fit")),
                    _ => {
                        let asked = asked.map_err(anyhow::Error::msg)?;
                        assert_eq!((asked.0, asked.1), (Some(gpu), charged));
                        assert!(asked.2 <= off.2);
                    }
                }
            }
        }
    }
    Ok(())
}

/// With every expert layer on the Sparks, INT8 by name asks nothing of the cards' package: each Spark checks its own
/// programs. `auto` goes by the cards' package, and without its INT8 programs, or without all of it, stays at 16 bits.
#[test]
fn glmf_fitq2_experts_on_sparks_alone_decode_in_int8_without_the_cards_programs() -> Result<()> {
    let kit = DecodeKit::on(1)?;
    let (alone, named) = (["--rtx-expert-layers", "0"], ["m1-a8-decode", "m16-a8-decode", "m64-a8-decode"]);
    let all = [("auto", "int8"), ("int8", "int8"), ("rtx:int8", EXPERTS), ("core:int8", CORE), ("exact", "exact")];
    kit.runs(&all, &alone)?;
    for capacity in [1, 16, 64] { std::fs::remove_dir_all(kit.program(capacity))?; }
    kit.runs(&all[1..], &alone)?;
    kit.falls_back(&[("auto", CORE)], &[], &alone, &named)?;
    kit.falls_back(&[("auto", CORE)], &["int8", "rtx:int8"], &["--rtx-expert-layers", "1"], &named)?;
    std::fs::remove_dir_all(&kit.package)?;
    kit.runs(&all[1..], &alone)?;
    kit.falls_back(&[("auto", CORE)], &[], &alone, &named)?;
    kit.falls_back(&[("auto", CORE)], &["int8", "rtx:int8"], &[], &named)
}

/// A plan without a card sample counts what a card typically holds beyond the tables (#1466). A server samples its cards
/// before the weights: 667 MiB on one card, 679 and 687 MiB on two (jobs 39045, 39069 and 39156). Its pool is never the
/// smaller one.
#[test]
fn glmf_fitq2_plan_without_a_card_sample_stays_within_the_servers_pool() -> Result<()> {
    for sampled in [&[667u64 << 20][..], &[712_245_248, 720_633_856]] {
        let kit = DecodeKit::on(sampled.len())?;
        let view = kit.input.checkpoint().view.as_ref().unwrap();
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        let pool = |card: &dyn Fn(usize) -> (u64, Baseline)| -> Result<u64> {
            let world = if sampled.len() == 1 { 2 } else { 0 };
            let mut args = kit.launch(world, &["--exl3-prefill", "exact"]);
            args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
            args.prefill_rows = 256;
            let mut input = inputs(&cfg, sampled.len(), inventory::PRO_TOTAL_BYTES);
            input.gpus = (0..sampled.len()).map(card).collect();
            input.headroom_bytes = cuteafd_loader_placement::placement::reserve::gpu("glm5_flash");
            (input.spark_ranks, input.prefill_lanes, input.prefill_rows) = (world, 1, 256);
            input.decode_rows = args.program_decode_rows() as u64;
            (input.speculation, input.drafter_bytes, input.drafter_weights.0) = (false, 0, 0);
            (input.expert_workspace, input.tp2_workspace) = (0, [0; 2]);
            let process = ProcessOwners::new(HOST, 8 << 30).with_spark_capacities(vec![110 << 30; world]);
            Ok(runtime::prepare_tp2(&args, view, input, 188, process)?.0.placement.pool_tokens)
        };
        let tables = |_| (inventory::PRO_TOTAL_BYTES, Baseline::Planned {
            context_bytes: cuteafd_core::serving_capacity::SM120_CUDA_CONTEXT_BYTES, loaded_bytes: 96 << 20 });
        let server = pool(&|card| { let total = [inventory::PRO_TOTAL_BYTES, 101_970_345_984][card];
            (total, Baseline::Measured { free_bytes: total - sampled[card] }) })?;
        let command = cuteafd_core::memory_policy::MemoryPolicy { unsampled_cards: true, ..Default::default() };
        let (plan, uncounted) = (command.scoped(|| pool(&tables))?, pool(&tables)?);
        assert!(plan < server && server <= uncounted, "{} cards: plan {plan}, server {server}, tables alone {uncounted}", sampled.len());
        assert!((server - plan) as f64 <= 0.01 * server as f64, "{} cards: plan {plan}, server {server}", sampled.len());
    }
    Ok(())
}

/// Each part goes back to 16 bits by itself, and the reason names what this launch or build lacks for it.
#[test]
fn glmf_fitq2_core_and_experts_fall_back_apart() -> Result<()> {
    for cards in [2, 1] { fall_back_apart(DecodeKit::on(cards)?)?; }
    Ok(())
}

fn fall_back_apart(kit: DecodeKit) -> Result<()> {
    kit.falls_back(&[("auto", EXPERTS), ("core:auto,rtx:int8", EXPERTS)], &["int8", "core:int8"],
        &["--decode-graph-buckets", "on"], &["DECODE_GRAPH_BUCKETS=on"])?;
    // None of the core's programs.
    kit.core(|_| false)?;
    kit.falls_back(&[("auto", EXPERTS), ("core:auto,rtx:int8", EXPERTS)], &["int8", "core:int8"], &[],
        &["for the dense core", "self_attn.q_proj", "mlp.up_proj", "the stack "])?;
    kit.runs(&[("exact", "exact"), ("rtx:int8", EXPERTS)], &[])?;
    // And none of the experts': both are named.
    for capacity in [1, 16, 64] { std::fs::remove_dir_all(kit.program(capacity))?; }
    kit.falls_back(&[("auto", "exact")], &[], &[], &["for the dense core", "m1-a8-decode", "m16-a8-decode", "m64-a8-decode"])?;
    kit.core(|_| true)?;
    kit.falls_back(&[("auto", CORE), ("core:int8,rtx:auto", CORE)], &["int8", "rtx:int8"], &[],
        &["m1-a8-decode", "m16-a8-decode", "m64-a8-decode"])?;
    kit.runs(&[("exact", "exact"), ("core:int8", CORE)], &[])?;
    // None of the one part and only some of the other is a refusal.
    kit.core(|_| false)?;
    kit.experts()?;
    std::fs::remove_dir_all(kit.program(16))?;
    kit.refuses(&["auto"], &[], &["m16-a8-decode", "only some"])
}

/// A real export decodes the published expert mixes in INT8. Prints what one card is charged for its experts' workspace.
#[test]
#[ignore = "needs a GLM Flash coordinator build with the class X FITQ 2.0 package (CUTEAFD_TEST_GLMF_FITQ2_KIT)"]
fn glmf_fitq2_exported_kit_decodes_the_published_mixes_in_int8() -> Result<()> {
    use crate::shared::experts::rtx::exl3::glmf_fitq2::workspace_requests;
    use cuteafd_loader_io::Exl3Codebook;
    let kit = std::path::PathBuf::from(std::env::var("CUTEAFD_TEST_GLMF_FITQ2_KIT")?);
    let dir = tempfile::tempdir()?;
    checkpoint_with_routed_codes(dir.path(), &PUBLISHED_MIXES)?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let mut args = super::super::draft_cli_tests::parse(&["--split-device", "1", "--exl3-decode", "rtx:int8"]);
    args.native_lib = kit.join("libcuteafd_native.so");
    let decision = runtime::resolve_activations(&mut args, &view)?;
    assert_eq!((decision.decode.to_string().as_str(), decision.why_exact), (EXPERTS, None));
    let programs = routed_programs(&view)?.unwrap();
    let package = kit.join("exl3").join(Exl3Codebook::FitqF32.package_name("glmf", programs.class.menu())).join("rtx-tp2");
    for rows in [64, 1024, 4096] {
        for prefill in [Policy::Exact, Policy::Int8] {
            let [exact, int8] = [Policy::Exact, Policy::Int8]
                .map(|decode| workspace_requests(&package, 2, rows, RoutedPrograms { prefill, decode, c6_decode: programs.c6_decode }));
            println!("{rows} rows, {prefill} prefill: [scratch, output] {:?} at 16 bits, {:?} in INT8", exact?, int8?);
        }
    }
    Ok(())
}

/// The exchange between two cards takes what the plan charges, with a core split at its input (its partials cross
/// behind the ordinary ones) and with a core that has no such split.
#[test]
fn glmf_two_cards_allocate_the_exchange_the_plan_charges() -> Result<()> {
    use crate::shared::{memory::device::{Device, Stream}, peer_split::RankDevice};
    use cuteafd_loader_glm5_flash::{families::glm5_flash::core::CoreInventory, serving_capacity::glmf_graphs};
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
    use cuteafd_loader_plan::plan::{ExpertPlacement, PlanOptions, layout::LayoutOptions, spec::DraftOwnership};
    let kit = DecodeKit::new()?;
    let (plain, manifest, steps) = super::super::prefill_plan_tests::build_k4_glmf_fixture(4096 * 64);
    // The kit's build has the core's programs only and not every row count: add the steps' and the other counts.
    crate::shared::experts::rtx::exl3::fitq2::fixture::write_rtx_slot_package(&kit.package, cuteafd_core::ExpertGeometry::GLM5_FLASH, 2,
        cuteafd_loader_io::formats::fitq2::slots::SlotClass::X, INPUT_MAJOR, [12, 0], "fp32", &cuteafd_core::EXL3_CAPACITIES, true, true)?;
    let mut both = steps.clone();
    for (key, value) in kit.dense.as_object().unwrap() {
        match (both.get_mut(key), value) {
            (Some(serde_json::Value::Array(known)), serde_json::Value::Array(more)) => known.extend(more.iter().cloned()),
            (Some(serde_json::Value::Object(known)), serde_json::Value::Object(more)) => known.extend(more.clone()),
            _ => both[key] = value.clone(),
        }
    }
    std::fs::write(kit.manifest(), serde_json::to_vec(&both)?)?;
    let plain = cuteafd_loader_plan::plan::PlanInput::open_with_families(plain.path(), cuteafd_loader_glm5_flash::FAMILIES)?;
    let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.peer_ordering_model(&library)?;
    fixture.peer_wait_timeouts(&library)?;
    for id in [0, 1] { fixture.configure_memory(&library, id, 8 << 30)?; }
    let streams = [Stream::new(Device { library: &library, id: 0 })?, Stream::new(Device { library: &library, id: 1 })?];
    let ranks = [0, 1].map(|rank| RankDevice { device: rank as i32, stream: streams[rank].raw });
    for (input, manifest, split) in [(&kit.input, kit.manifest(), true), (&plain, manifest, false)] {
        let cfg = GlmNextConfig::from_hf(&input.checkpoint().config)?;
        let core = CoreInventory::for_decode(&cfg, input.checkpoint(), Policy::Exact)?;
        let mut crosses = false;
        for layer in 0..cfg.layers {
            crosses |= core.layer_weights(&cfg, layer, 2, None)?.iter().flat_map(|w| w.values()).any(|w| w.side == TrellisSide::Input);
        }
        assert_eq!(crosses, split);
        let report = input.plan(&PlanOptions {
            placement: ExpertPlacement::Local, draft_ownership: Some(DraftOwnership::None),
            layout: Some(LayoutOptions { host_memory: Some(HOST),
                rtx_bytes: vec![inventory::PRO_TOTAL_BYTES; 2], head_split: true, glmf_drafter_disabled: true,
                workspace_manifest: Some(manifest), fitq_prefill: "exact".parse().map_err(anyhow::Error::msg)?, ..Default::default()
            }),
            ..Default::default()
        })?;
        assert!(report.placement_supported, "{:?}", report.hints);
        let (rows, waves) = (report.prefill_unit_rows.context("rows")? as usize, report.prefill_waves.context("waves")? as usize);
        let exchange = super::super::engine::peer_exchange(&library, ranks, waves, rows, cfg.hidden,
            glmf_graphs::peer_value_bytes(false, crosses), false, 64)?;
        let memory = report.memory_layout.as_ref().context("no memory layout")?;
        for rank in 0..2 {
            let charged: u64 = memory.devices[rank].items.iter()
                .filter(|item| ["peer exchange", "peer abort word"].contains(&item.group.as_str())).map(|item| item.bytes).sum();
            let allocated: u64 = exchange.allocation_buffers().iter().filter(|(owner, name, _)| *owner == rank && name != "peer.progress")
                .map(|(.., buffer)| buffer.bytes as u64).sum();
            assert_eq!(charged, allocated, "card {rank}, core split at its input: {split}");
        }
    }
    // With an odd row count too, both cards make exactly the requests the plan rounds one by one: 43 MiB per slot here.
    let cfg = GlmNextConfig::from_hf(&kit.input.checkpoint().config)?;
    let physical = |bytes: u64| if bytes > 1 << 20 { bytes.next_multiple_of(2 << 20) } else { bytes };
    for (rows, output_shard, uncounted) in [(4096usize, false, 0u64), (4096, true, 0), (2752, false, 12 << 20), (2752, true, 18 << 20)] {
        let planned = glmf_graphs::peer_exchange_requests(3, rows as u64, cfg.hidden as u64, 4, output_shard)?;
        let exchange = super::super::engine::peer_exchange(&library, ranks, 3, rows, cfg.hidden, 4, output_shard, 64)?;
        for rank in 0..2 {
            let requests: Vec<_> = exchange.allocation_buffers().iter().filter(|(owner, name, _)| *owner == rank && name != "peer.abort")
                .map(|(.., buffer)| buffer.bytes as u64).collect();
            assert_eq!(requests, planned, "card {rank}, {rows} rows, output shard {output_shard}");
            let (payload, rounded): (u64, u64) = (requests.iter().sum(), requests.iter().copied().map(physical).sum());
            assert_eq!(rounded - payload, uncounted, "card {rank}, {rows} rows, output shard {output_shard}");
        }
    }
    Ok(())
}

/// `#1520` Step 2b: `EXPERT_SWAP_BOUNDARY=static` end-to-end admission on 1 card + 2 Sparks
/// (mount & push, balanced partial fill across remote layers, decode-sized workspace at P=0,
/// exact `glmf.expert_cache.0.*` owners, `routed::prepare`, and custom ranking permutation).
#[test]
fn glmf_fitq2_expert_swap_boundary_static_admission_and_push_group() -> Result<()> {
    use cuteafd_core::expert_cache::ExpertSwapBoundary;
    use cuteafd_loader_placement::placement::Onboard;
    if receipt_child("glmf_fitq2_expert_swap_boundary_static_admission_and_push_group")? { return Ok(()); }
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH)
        .map_err(|_| anyhow::anyhow!("geometry set"))?;
    let kit = DecodeKit::on(1)?;
    kit.publish()?;
    let view = kit.input.checkpoint().view.as_ref().unwrap();
    push::mark_namespace(view.snapshot())?;
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    let world = 2usize;
    let spark_cap = 110u64 << 30;
    let routed_layers: Vec<usize> = (0..cfg.layers).filter(|&l| !cfg.dense[l]).collect();
    assert!(!routed_layers.is_empty());

    let mut args = kit.launch(world, &["--exl3-prefill", "exact", "--expert-swap-boundary", "static"]);
    args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
    args.prefill_rows = 256;
    let cfg = cfg.clone().with_kv_cache(args.mla_kv_cache.glm_flash()?)?;

    // Build an explicit reversed ranking permutation per layer to test custom ordering too.
    let mut custom_ranking = std::collections::BTreeMap::new();
    for &layer in &routed_layers {
        custom_ranking.insert(layer, (0..cfg.experts).rev().collect::<Vec<_>>());
    }
    let custom_ranking = std::sync::Arc::new(custom_ranking);

    let make_input = |boundary: ExpertSwapBoundary, ranking: Option<std::sync::Arc<std::collections::BTreeMap<usize, Vec<usize>>>>| -> Result<(GlmfInputs<'_>, ProcessOwners)> {
        let mut input = inputs(&cfg, 1, inventory::PRO_TOTAL_BYTES);
        input.spark_ranks = world;
        input.prefill_lanes = 1;
        input.prefill_rows = 256;
        input.decode_rows = args.program_decode_rows() as u64;
        input.onboard = Onboard::Layers(0);
        input.requested_pool = Some(262_144);
        input.speculation = false;
        input.drafter_bytes = 0;
        input.drafter_weights.0 = 0;
        input.expert_workspace = 0;
        input.tp2_workspace = [0; 2];
        input.expert_swap_boundary = boundary;
        input.expert_static_ranking = ranking;
        // Budget enough for partial residency (~half of experts) across all 4 routed fixture layers.
        input.expert_static_budget_bytes = Some(128 << 20);
        let process = ProcessOwners::new(HOST, 8 << 30)
            .with_spark_capacities(vec![spark_cap; world]);
        Ok((input, process))
    };

    // Baseline Off admission at P=0.
    let mut off_args = kit.launch(world, &["--exl3-prefill", "exact"]);
    off_args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
    off_args.prefill_rows = 256;
    let (off_input, off_process) = make_input(ExpertSwapBoundary::Off, None)?;
    let (off_admitted, _) = runtime::prepare_tp2(&off_args, view, off_input, 188, off_process)?;
    assert!(off_admitted.static_expert_cache.is_none());

    // A decode-only card has no INT8 prefill exports. Auto still uses INT8 on the Sparks.
    for entry in std::fs::read_dir(&kit.package)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().ends_with("-a8") {
            std::fs::remove_dir_all(entry.path())?;
        }
    }
    let mut auto = args.clone();
    auto.rtx_expert_layers = Some(OnboardSetting::Layers(0));
    auto.fitq_prefill = cuteafd_loader_placement::plan::fitq_prefill::Request::Auto;
    let (input, process) = make_input(ExpertSwapBoundary::Static, None)?;
    let (admitted, pending) = runtime::prepare_tp2(&auto, view, input, 188, process)?;
    let spark = pending.workers.as_ref().unwrap().selection_for_test().fitq_programs().unwrap();
    assert_eq!(spark.prefill, Policy::Int8);
    assert_eq!(pending.reported_prefill(&auto, false)?.0, "int8");
    assert_eq!(admitted.fitq2_workspace.unwrap().rows, args.program_decode_rows());

    // Static mount (blind default 0..N) AND static push (custom reversed ranking).
    for (push_required, ranking) in [(false, None), (true, Some(custom_ranking.clone()))] {
        let (static_input, mut process) = make_input(ExpertSwapBoundary::Static, ranking.clone())?;
        process.push_required = push_required;
        let (admitted, pending) = runtime::prepare_tp2(&args, view, static_input, 188, process)?;
        assert_eq!(pending.push.is_some(), push_required);
        assert!(pending.workers.is_some());
        // Exact KV pool parity with Off!
        assert_eq!(admitted.placement.pool_tokens, off_admitted.placement.pool_tokens);
        // P=0: all routed layers stay backed by Sparks, and RTX workspace is decode-sized (64 rows).
        assert!(admitted.working.rtx_layers.is_empty());
        assert_eq!(admitted.working.spark_layers, routed_layers);
        let ws = admitted.fitq2_workspace.context("missing static decode workspace")?;
        assert_eq!(ws.rows, args.program_decode_rows());

        let cache = admitted.static_expert_cache.as_ref().context("missing StaticExpertCacheAdmission")?;
        assert!(cache.online.is_none(), "static mode must leave online admission None");
        assert_eq!(cache.partial_layer_ids, routed_layers);
        assert_eq!(cache.rtx_layers.len(), routed_layers.len());
        assert!(cache.plan.cached_expert_count > 0);
        // Every partial layer is partial and respects custom vs deterministic ordering.
        for &(layer_id, ref staging) in &cache.rtx_layers {
            assert!(staging.is_partial_residency(), "layer {layer_id} expected partial");
            let mask = staging.resident_bitset();
            let resident: Vec<usize> = (0..cfg.experts)
                .filter(|&e| ((mask[e / 64] >> (e % 64)) & 1) != 0)
                .collect();
            assert!(!resident.is_empty() && resident.len() < cfg.experts);
            if ranking.is_some() {
                // Reversed permutation chooses high expert IDs `(E - k)..E`.
                let expected: Vec<usize> = ((cfg.experts - resident.len())..cfg.experts).collect();
                assert_eq!(resident, expected, "layer {layer_id} custom ranking mismatch");
            } else {
                // Default deterministic order chooses `0..k`.
                let expected: Vec<usize> = (0..resident.len()).collect();
                assert_eq!(resident, expected, "layer {layer_id} deterministic ranking mismatch");
            }
        }
        // All 4 `glmf.expert_cache.0.*` workspace owners must be accounted for in the ledger.
        for suffix in ["bitsets", "split_rtx_ids", "split_cold_masks", "split_hot_shared"] {
            let id = format!("glmf.expert_cache.0.{suffix}");
            assert!(
                admitted.solved.facts.allocations.iter().any(|a| a.id == id && a.bytes >= 256),
                "missing admitted allocation {id}"
            );
        }
        // `routed::prepare` must validate the unified arena + decode workspace cleanly.
        let rtx_pkg = cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::InstalledExperts::find(
            view, &args.native_lib, 1, world, true,
        )?.rtx;
        let (prepared_ws, ranks) = super::routed::prepare(&admitted, &[0], &rtx_pkg)?;
        assert_eq!(prepared_ws, ws);
        assert_eq!(ranks.len(), 1);
    }

    // The use a server saved fills the partial layers, in `static` and `on` (#1744).
    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        use cuteafd_loader_placement::placement::saved_use::testing::{check_family, partial_residents, Admitted};
        let dir = tempfile::tempdir()?;
        check_family(dir.path(), view, &routed_layers, cfg.experts, |saved_use, ranking| {
            let (mut input, process) = make_input(boundary, ranking.map(std::sync::Arc::new)).unwrap();
            input.saved_use = saved_use;
            let (admitted, _) = runtime::prepare_tp2(&args, view, input, 188, process).unwrap();
            let cache = admitted.static_expert_cache.as_ref().unwrap();
            let residents = partial_residents(&cache.rtx_layers);
            for (&layer, experts) in &residents { assert_eq!(experts, &cache.plan.layer(layer).unwrap().resident_experts); }
            assert_eq!(cache.online.is_some(), boundary.is_online());
            Admitted { residents: vec![residents], saves: cache.saved_use.clone() }
        });
    }

    // A missing RTX decode export must still fail before binding partial layers.
    std::fs::remove_dir_all(kit.program(16))?;
    auto.fitq_decode = cuteafd_loader_placement::plan::fitq_decode::Request::INT8;
    let (input, process) = make_input(ExpertSwapBoundary::Static, None)?;
    let error = runtime::prepare_tp2(&auto, view, input, 188, process).err().context("accepted missing RTX decode")?;
    assert!(format!("{error:#}").contains("m16-a8-decode"), "{error:#}");
    Ok(())
}

/// Without a layer pinned whole, the card has workspace for prefill only if the cache completes a layer (#1775). Otherwise it is
/// that for decode, and every layer leaves an expert to the Sparks, even where the last one would fit beside it.
#[test]
fn glmf_complete_layers_bring_the_workspace_for_prefill() -> Result<()> {
    use cuteafd_core::expert_cache::ExpertSwapBoundary;
    use cuteafd_loader_placement::placement::expert_cache::{complete_layers, CacheWorkspace};
    if receipt_child("glmf_complete_layers_bring_the_workspace_for_prefill")? { return Ok(()); }
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH).map_err(|_| anyhow::anyhow!("geometry set"))?;
    let kit = DecodeKit::on(1)?;
    kit.publish()?;
    let view = kit.input.checkpoint().view.as_ref().unwrap();
    let world = 2;
    let launch = |boundary: ExpertSwapBoundary| {
        let mut args = kit.launch(world, &["--rtx-expert-layers", "0", "--expert-swap-boundary", &boundary.to_string()]);
        args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
        args.prefill_rows = 256;
        args
    };
    let args = launch(ExpertSwapBoundary::Static);
    let cfg = GlmNextConfig::from_hf(&view.config()?)?.with_kv_cache(args.mla_kv_cache.glm_flash()?)?;
    let routed = (0..cfg.layers).filter(|&layer| !cfg.dense[layer]).collect::<Vec<_>>();
    let admit = |boundary, card: u64, budget: Option<u64>| -> Result<AdmittedGlmf> {
        let mut input = inputs(&cfg, 1, card);
        (input.spark_ranks, input.prefill_lanes, input.prefill_rows, input.decode_rows) = (world, 1, 256, args.program_decode_rows() as u64);
        (input.onboard, input.requested_pool, input.speculation) = (cuteafd_loader_placement::placement::Onboard::Layers(0), Some(262_144), false);
        (input.drafter_bytes, input.drafter_weights.0, input.expert_workspace, input.tp2_workspace) = (0, 0, 0, [0; 2]);
        (input.expert_swap_boundary, input.expert_static_budget_bytes) = (boundary, budget);
        let process = ProcessOwners::new(HOST, 8 << 30).with_spark_capacities(vec![110 << 30; world]);
        Ok(runtime::prepare_tp2(&launch(boundary), view, input, 188, process)?.0)
    };
    let used = |admitted: &AdmittedGlmf| admitted.solved.phases.iter().filter(|phase| phase.budget == "rtx0")
        .map(|phase| (phase.owned + phase.opaque, phase.available)).max().unwrap();
    let card = inventory::PRO_TOTAL_BYTES;
    let sizes = |admitted: &AdmittedGlmf| {
        let (cache, workspace) = (admitted.static_expert_cache.as_ref().unwrap(), admitted.fitq2_workspace.unwrap());
        let kind = CacheWorkspace::of_fill(&cache.plan, false);
        (kind, workspace.rows, workspace.policy.prefill, complete_layers(&cache.plan).collect::<Vec<_>>())
    };

    for boundary in [ExpertSwapBoundary::Static, ExpertSwapBoundary::On] {
        // Room for every expert: the card prefills every layer, in INT8 by default.
        let all = admit(boundary, card, None)?;
        assert_eq!(sizes(&all), (CacheWorkspace::Prefill, 256, Policy::Int8, routed.clone()), "{boundary}");
        let cache = all.static_expert_cache.as_ref().unwrap();
        assert!(cache.online.is_none() && cache.rtx_layers.iter().all(|(_, plan)| !plan.is_partial_residency() && plan.runs_ws_a8_prefill()));
        let whole = all.fitq2_workspace.unwrap();
        assert_eq!(all.workspace_note().unwrap(), format!("expert workspace on each card for prefill: 256 rows, {} bytes; {} layers of the cache are \
            complete {routed:?}", whole.requests.iter().sum::<usize>(), routed.len()));
        super::routed::prepare(&all, &[0], &kit.package)?;

        // Room for some layers and a part of the others.
        let full = cache.arena_layout.bytes() as u64;
        let expert = full / (routed.len() * cfg.experts) as u64;
        let some = (1..=16).map(|missing| admit(boundary, card, Some(full - missing * expert))).collect::<Result<Vec<_>>>()?.into_iter()
            .find(|admitted| (1..routed.len()).contains(&sizes(admitted).3.len())).context("no budget completes only some layers")?;
        let (kind, rows, prefill, complete) = sizes(&some);
        assert_eq!((kind, rows, prefill), (CacheWorkspace::Prefill, 256, Policy::Int8), "{boundary}");
        let cache = some.static_expert_cache.as_ref().unwrap();
        for (layer, plan) in &cache.rtx_layers {
            assert_eq!(plan.is_partial_residency(), !complete.contains(layer), "{boundary}: layer {layer}");
        }
        assert_eq!(cache.online.as_ref().map(|online| online.expert_codes.keys().any(|layer| complete.contains(layer))),
            boundary.is_online().then_some(false));

        // A card too small for the last expert of every layer. Half of what the workspace for prefill takes more is missing beside
        // it, so the smaller one has room for those experts.
        let none = admit(boundary, card, Some(full / 2))?;
        let extra = (whole.requests.iter().sum::<usize>() - none.fitq2_workspace.unwrap().requests.iter().sum::<usize>()) as u64;
        let (owned, available) = used(&all);
        let small = admit(boundary, card - (available - owned) - routed.len() as u64 * expert - extra / 2, None)?;
        for admitted in [&none, &small] {
            assert_eq!(sizes(admitted), (CacheWorkspace::Decode, args.program_decode_rows(), Policy::Exact, Vec::new()), "{boundary}");
            assert!(admitted.static_expert_cache.as_ref().unwrap().plan.layers.iter().all(|layer| layer.resident_count < cfg.experts));
            super::routed::prepare(admitted, &[0], &kit.package)?;
        }
        let (owned, available) = used(&small);
        assert!(available - owned >= expert, "{boundary}: {} bytes are free, so this card shows nothing", available - owned);
        assert!(small.workspace_note().unwrap().contains("for decode: 64 rows"), "{:?}", small.workspace_note());
    }

    // The plan decides like the start: a program for prefill on the card that is there and damaged refuses the launch, and so does a
    // package with only some of them.
    use cuteafd_loader_plan::plan::{ExpertPlacement, PlanOptions, layout::LayoutOptions, spec::DraftOwnership};
    let plan = || -> Result<Vec<String>> {
        let report = kit.input.plan(&PlanOptions {
            placement: ExpertPlacement::Sparks { ranks: world }, draft_ownership: Some(DraftOwnership::None), decode_rows: Some(64),
            layout: Some(LayoutOptions { host_memory: Some(HOST), rtx_bytes: vec![card], spark_bytes: 110 << 30, decode_graphs: true,
                force_gpu_embedding: true, glmf_drafter_disabled: true, decode_rows: 64, pool_tokens: Some(262_144), workspace_manifest: Some(kit.manifest()),
                fitq_prefill: "core:exact".parse().unwrap(), // the kit has no INT8 core
                onboard: Some(cuteafd_loader_placement::placement::OnboardSetting::Layers(0)), expert_swap_boundary: ExpertSwapBoundary::Static,
                ..Default::default() }),
            ..Default::default()
        })?;
        ensure!(report.placement_supported, "{:?}", report.hints);
        Ok(report.memory_layout.context("no layout")?.notes)
    };
    let refusals = || [admit(ExpertSwapBoundary::Static, card, None).map(|_| ()), plan().map(|_| ())].map(|launch| launch.map_err(|why| format!("{why:#}")));
    let refused = |what: &str| for refusal in refusals() { assert!(refusal.as_ref().is_err_and(|why| why.contains(what)), "{what}: {refusal:?}") };
    let of_cache = |notes: Vec<String>| notes.into_iter().filter(|note| note.contains("expert workspace on each card")).collect::<Vec<_>>();
    assert!(of_cache(plan()?)[0].contains("for prefill: "), "{:?}", plan());
    let export = kit.package.join("m256-a8");
    let good = std::fs::read(export.join("v41_exl3.json"))?;
    let mut other: serde_json::Value = serde_json::from_slice(&good)?;
    other["hidden"] = 1.into();
    for damaged in [good[..good.len() / 2].to_vec(), serde_json::to_vec(&other)?] {
        std::fs::write(export.join("v41_exl3.json"), damaged)?;
        refused("m256");
    }
    std::fs::write(export.join("v41_exl3.json"), good)?;
    for refusal in refusals() { refusal.unwrap(); }

    // A card whose package has no INT8 prefill keeps the plan for decode, with the same experts in all but the last of a layer.
    for entry in std::fs::read_dir(&kit.package)? {
        let entry = entry?;
        if entry.file_name().to_string_lossy().ends_with("-a8") { std::fs::remove_dir_all(entry.path())?; }
    }
    let decodes = admit(ExpertSwapBoundary::Static, card, None)?;
    assert_eq!(sizes(&decodes), (CacheWorkspace::Decode, args.program_decode_rows(), Policy::Exact, Vec::new()));
    assert!(decodes.static_expert_cache.unwrap().plan.layers.iter().all(|layer| layer.resident_count == cfg.experts - 1));
    assert!(of_cache(plan()?)[0].contains("for decode: 64 rows"), "{:?}", plan());
    // One of several is a broken build.
    std::fs::create_dir(&export)?;
    refused("-a8");
    Ok(())
}

/// Review #5271 `[IMPORTANT 2]`: explicit `RTX_EXPERT_LAYERS=N` (`Onboard::Layers(1)`) without
/// an explicit `requested_pool` still locks Pass 1b to `off`'s KV pool so leftover card VRAM
/// slack (e.g. above the 2M KV ceiling) fills the partial expert cache instead of being swallowed
/// by an expanded pool.
#[test]
fn glmf_fitq2_static_explicit_rtx_expert_layers_locks_kv_pool_and_caches_slack() -> Result<()> {
    use cuteafd_core::expert_cache::ExpertSwapBoundary;
    use cuteafd_loader_placement::placement::Onboard;
    if receipt_child("glmf_fitq2_static_explicit_rtx_expert_layers_locks_kv_pool_and_caches_slack")? {
        return Ok(());
    }
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH)
        .map_err(|_| anyhow::anyhow!("geometry set"))?;
    let kit = DecodeKit::on(1)?;
    kit.publish()?;
    let view = kit.input.checkpoint().view.as_ref().unwrap();
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    let world = 2usize;
    let spark_cap = 110u64 << 30;
    let routed_layers: Vec<usize> = (0..cfg.layers).filter(|&l| !cfg.dense[l]).collect();
    assert!(routed_layers.len() >= 2);

    let mut args = kit.launch(
        world,
        &["--exl3-prefill", "exact", "--rtx-expert-layers", "1", "--expert-swap-boundary", "static"],
    );
    args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
    args.prefill_rows = 256;
    let cfg = cfg.clone().with_kv_cache(args.mla_kv_cache.glm_flash()?)?;

    let make_input = |boundary: ExpertSwapBoundary| -> (GlmfInputs<'_>, ProcessOwners) {
        let mut input = inputs(&cfg, 1, inventory::PRO_TOTAL_BYTES);
        input.spark_ranks = world;
        input.prefill_lanes = 1;
        input.prefill_rows = 256;
        input.decode_rows = args.program_decode_rows() as u64;
        input.onboard = Onboard::Layers(1);
        // No explicit requested_pool; cap auto pool at target_pool_tokens so real VRAM slack exists.
        input.requested_pool = None;
        input.target_pool_tokens = Some(262_144);
        input.speculation = false;
        input.drafter_bytes = 0;
        input.drafter_weights.0 = 0;
        input.expert_workspace = 0;
        input.tp2_workspace = [0; 2];
        input.expert_swap_boundary = boundary;
        input.expert_static_budget_bytes = Some(128 << 20);
        let process = ProcessOwners::new(HOST, 8 << 30).with_spark_capacities(vec![spark_cap; world]);
        (input, process)
    };

    let mut off_args = kit.launch(world, &["--exl3-prefill", "exact", "--rtx-expert-layers", "1"]);
    off_args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
    off_args.prefill_rows = 256;

    // Case A: KV pool capped by MemoryPolicy::kv_max (requested_pool stays None) -> real VRAM slack exists;
    // Pass 1b locks to `off`'s KV pool and caches partial experts across all remaining remote layers!
    let capped_policy = cuteafd_core::memory_policy::MemoryPolicy {
        kv_max: Some(262_144),
        ..Default::default()
    };
    capped_policy.scoped(|| -> Result<()> {
        let (off_input, off_process) = make_input(ExpertSwapBoundary::Off);
        let (off_admitted, _) = runtime::prepare_tp2(&off_args, view, off_input, 188, off_process)?;
        assert_eq!(off_admitted.working.rtx_layers.len(), 1);
        assert!(off_admitted.static_expert_cache.is_none());

        let (static_input, static_process) = make_input(ExpertSwapBoundary::Static);
        let (static_admitted, _) = runtime::prepare_tp2(&args, view, static_input, 188, static_process)?;
        assert_eq!(static_admitted.placement.pool_tokens, off_admitted.placement.pool_tokens);
        assert_eq!(static_admitted.working.rtx_layers, off_admitted.working.rtx_layers);
        let cache = static_admitted
            .static_expert_cache
            .as_ref()
            .context("explicit RTX_EXPERT_LAYERS=1 with VRAM slack must cache partial experts")?;
        assert_eq!(cache.partial_layer_ids.len(), routed_layers.len() - 1);
        assert!(cache.plan.cached_expert_count > 0);
        Ok(())
    })?;

    // Case B: Unbounded KV fills ~100% of rtx0 (< split metadata slack) -> preserves `off`'s exact
    // KV pool and falls back gracefully with warning (`static_expert_cache = None`) instead of failing.
    let (off_input, off_process) = make_input(ExpertSwapBoundary::Off);
    let (off_admitted, _) = runtime::prepare_tp2(&off_args, view, off_input, 188, off_process)?;
    let (static_input, static_process) = make_input(ExpertSwapBoundary::Static);
    let (static_admitted, _) = runtime::prepare_tp2(&args, view, static_input, 188, static_process)?;
    assert_eq!(static_admitted.placement.pool_tokens, off_admitted.placement.pool_tokens);
    assert_eq!(static_admitted.working.rtx_layers, off_admitted.working.rtx_layers);
    assert!(static_admitted.static_expert_cache.is_none());
    Ok(())
}

/// #1725: with paging, every size of the card gives a plan with a cache, the plan of `off`, or the refusal of `off`. Just below the
/// smallest card that takes an expert, every cache size tried is refused.
#[test]
fn glmf_fitq2_paging_never_refuses_a_card_that_fits_off() -> Result<()> {
    use cuteafd_core::expert_cache::ExpertSwapBoundary::{self, Off, On, Static};
    use cuteafd_loader_placement::placement::Onboard;
    if receipt_child("glmf_fitq2_paging_never_refuses_a_card_that_fits_off")? { return Ok(()); }
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH).map_err(|_| anyhow::anyhow!("geometry set"))?;
    const MIB: i64 = 1 << 20;
    let kit = DecodeKit::on(1)?;
    kit.publish()?;
    let view = kit.input.checkpoint().view.as_ref().unwrap();
    let mut args = kit.launch(2, &["--exl3-prefill", "exact"]);
    args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
    args.prefill_rows = 256;
    let cfg = GlmNextConfig::from_hf(&view.config()?)?.with_kv_cache(args.mla_kv_cache.glm_flash()?)?;
    let admit = |boundary: ExpertSwapBoundary, card: u64| {
        let mut input = GlmfInputs { spark_ranks: 2, prefill_lanes: 1, prefill_rows: 256, decode_rows: args.program_decode_rows() as u64,
            onboard: Onboard::Layers(0), requested_pool: Some(262_144), speculation: false, drafter_bytes: 0, expert_workspace: 0,
            tp2_workspace: [0; 2], expert_swap_boundary: boundary, ..inputs(&cfg, 1, card) };
        input.drafter_weights.0 = 0;
        let process = ProcessOwners::new(HOST, 8 << 30).with_spark_capacities(vec![110 << 30; 2]);
        runtime::prepare_tp2(&args, view, input, 188, process).map(|(admitted, _)| admitted)
    };
    let slack = admit(Off, inventory::PRO_TOTAL_BYTES)?.solved.phases.iter().filter(|phase| phase.budget == "rtx0")
        .map(|phase| phase.available - phase.owned - phase.opaque).min().unwrap();
    for boundary in [Static, On] {
        // What a card gives that has `room` bytes more than `off` needs.
        let outcome = |room: i64| {
            let card = (inventory::PRO_TOTAL_BYTES - slack).checked_add_signed(room).unwrap();
            let at = format!("{boundary}, {room} bytes above off");
            match (admit(Off, card), admit(boundary, card)) {
                (Err(off), Err(paged)) => { assert_eq!(format!("{paged:#}"), format!("{off:#}"), "{at}"); "refused" }
                (Err(off), Ok(_)) => panic!("{at}: starts, though off is refused: {off:#}"),
                (Ok(_), Err(paged)) => panic!("{at}: {paged:#}"),
                (Ok(off), Ok(paged)) => if let Some(cache) = &paged.static_expert_cache {
                    assert!(cache.plan.cached_expert_count > 0, "{at}");
                    assert_eq!(paged.placement.pool_tokens, off.placement.pool_tokens, "{at}");
                    // Only a start that swaps experts charges both Sparks for the export and its registration.
                    let exports = paged.solved.facts.allocations.iter().filter(|owner| owner.id.contains(".expert_export")).count();
                    assert_eq!((cache.online.is_some(), exports), if boundary == On { (true, 4) } else { (false, 0) }, "{at}");
                    assert!(paged.solved.phases.iter().all(|phase| phase.owned + phase.opaque <= phase.available), "{at}");
                    "cache"
                } else {
                    assert_eq!(format!("{:?}", paged.solved), format!("{:?}", off.solved), "{at}");
                    "off"
                },
            }
        };
        // Steps of 2 MiB from a card that is too small for `off` to well above the first that has a cache, and small steps before that one.
        let mut seen = std::collections::BTreeMap::new();
        let first = (-2..2048).map(|step| step * 2 * MIB).find(|&room| { seen.insert(room, outcome(room)); seen[&room] == "cache" }).unwrap();
        for room in (1..=32).map(|step| first + step * 2 * MIB).chain((1..64).map(|step| first - step * MIB / 8)) { seen.insert(room, outcome(room)); }
        let mut kinds: Vec<_> = seen.values().copied().collect();
        kinds.dedup();
        assert_eq!(kinds, ["refused", "off", "cache"], "{boundary}: {seen:?}");
    }
    Ok(())
}

/// Review #5271 `[IMPORTANT 1 & 4]`: `plan` threads `LayoutOptions.expert_swap_boundary` through
/// GLM-Flash FITQ2 admission so static plans report partial expert owners, and rejects invalid
/// static topologies (2 GPUs or 0 Sparks) fail-closed.
#[test]
fn glmf_fitq2_plan_layout_threads_expert_swap_boundary_static_and_rejects_invalid() -> Result<()> {
    use cuteafd_core::expert_cache::{ExpertSwapBoundary, OWNER_LANE_META, OWNER_SPLIT_WORK};
    use cuteafd_loader_placement::placement::OnboardSetting;
    use cuteafd_loader_plan::plan::{ExpertPlacement, PlanOptions, layout::LayoutOptions, spec::DraftOwnership};
    if receipt_child("glmf_fitq2_plan_layout_threads_expert_swap_boundary_static_and_rejects_invalid")? {
        return Ok(());
    }
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH)
        .map_err(|_| anyhow::anyhow!("geometry set"))?;
    let kit = DecodeKit::on(1)?;
    kit.publish()?;

    let base_layout = |cards: usize| LayoutOptions {
        host_memory: Some(HOST),
        rtx_bytes: vec![16 << 30; cards],
        spark_bytes: 110 << 30,
        head_split: cards == 2,
        decode_graphs: true,
        force_gpu_embedding: true,
        glmf_drafter_disabled: true,
        decode_rows: 64,
        onboard: Some(OnboardSetting::Layers(0)),
        pool_tokens: Some(65_536),
        workspace_manifest: Some(kit.manifest()),
        fitq_prefill: "exact".parse().unwrap(),
        fitq_decode: "exact".parse().unwrap(),
        expert_swap_boundary: ExpertSwapBoundary::Static,
        ..Default::default()
    };

    // Valid: 1 RTX + 2 Sparks FITQ2 admits partial static cache owners matching `serve`.
    let report = kit.input.plan(&PlanOptions {
        placement: ExpertPlacement::Sparks { ranks: 2 },
        draft_ownership: Some(DraftOwnership::None),
        decode_rows: Some(64),
        layout: Some(base_layout(1)),
        ..Default::default()
    })?;
    assert!(report.placement_supported, "static plan refused: {:?}", report.hints);
    let memory = report.memory_layout.as_ref().context("missing static memory layout")?;
    assert!(
        memory.notes.iter().any(|n| n.contains("EXPERT_SWAP_BOUNDARY=static:")),
        "expected static summary note, got: {:?}",
        memory.notes
    );
    let rtx0 = &memory.devices[0];
    assert!(
        rtx0.items.iter().any(|it| it.group == OWNER_LANE_META && it.bytes >= 256),
        "expected {OWNER_LANE_META} on rtx0, got: {:?}",
        rtx0.items.iter().map(|it| (&it.group, it.bytes)).collect::<Vec<_>>()
    );
    assert!(
        rtx0.items.iter().any(|it| it.group == OWNER_SPLIT_WORK && it.bytes >= 256),
        "expected {OWNER_SPLIT_WORK} on rtx0, got: {:?}",
        rtx0.items.iter().map(|it| (&it.group, it.bytes)).collect::<Vec<_>>()
    );
    assert!(
        rtx0.items.iter().any(|it| it.category == cuteafd_core::memory_layout::Category::Experts && it.bytes > 0),
        "expected partial expert arena on rtx0"
    );
    assert!(
        report
            .unqualified_work_warnings
            .iter()
            .all(|w| w.area != "expert_swap_boundary"),
        "qualified 1xRTX+2xSpark static without drafting (#1520 Step 2) must emit ZERO expert_swap_boundary warning: {:?}",
        report.unqualified_work_warnings
    );

    // Option C3 (`#1520` Step 4, Decision #455): `EXPERT_SWAP_BOUNDARY=on` with active DFlash2
    // drafter fits cleanly in `cuteafd plan` with online expert-cache owners accounted, AND retains
    // `[UNQUALIFIED_WORK]` (`area="expert_swap_boundary"`) until live GPU fixed-snapshot `R_t`
    // verify-vs-serial-decode qualification passes.
    let mut on_draft_layout = base_layout(1);
    on_draft_layout.glmf_drafter_disabled = false;
    on_draft_layout.glmf_drafter_snapshot = Some(kit.draft.path().to_owned());
    on_draft_layout.expert_swap_boundary = ExpertSwapBoundary::On;
    let on_draft = kit.input.plan(&PlanOptions {
        placement: ExpertPlacement::Sparks { ranks: 2 },
        decode_rows: Some(64),
        layout: Some(on_draft_layout),
        ..Default::default()
    })?;
    assert!(
        on_draft.placement_supported && on_draft.fits,
        "online plan with active DFlash2 drafter must fit cleanly: {:?}",
        on_draft.hints
    );
    let on_draft_memory = on_draft.memory_layout.as_ref().context("missing online+draft memory layout")?;
    assert!(
        on_draft_memory.notes.iter().any(|n| n.contains("EXPERT_SWAP_BOUNDARY=on:")),
        "expected online summary note with active drafter, got: {:?}",
        on_draft_memory.notes
    );
    let on_draft_warn = on_draft
        .unqualified_work_warnings
        .iter()
        .find(|w| w.area == "expert_swap_boundary")
        .context("1xRTX+2xSpark on + DFlash2 must emit [UNQUALIFIED_WORK] warning")?;
    assert_eq!(on_draft_warn.family, "glm5_flash");
    assert_eq!(on_draft_warn.cell, "boundary=on/1xRTX+2xSpark+draft");
    assert!(
        on_draft_warn.detail.contains("#1520") && on_draft_warn.detail.contains("R_t"),
        "expected #1520 Step 4 fixed-snapshot R_t gate in detail: {}",
        on_draft_warn.detail
    );

    // Invalid: 2 coordinator GPUs must be rejected fail-closed.
    let two_gpu = kit.input.plan(&PlanOptions {
        placement: ExpertPlacement::Sparks { ranks: 2 },
        draft_ownership: Some(DraftOwnership::None),
        decode_rows: Some(64),
        layout: Some(base_layout(2)),
        ..Default::default()
    })?;
    assert!(!two_gpu.placement_supported, "2-GPU static plan must fail closed");

    // Invalid: 0 Sparks (local-only) must be rejected fail-closed.
    let no_sparks = kit.input.plan(&PlanOptions {
        placement: ExpertPlacement::Local,
        draft_ownership: Some(DraftOwnership::None),
        decode_rows: Some(64),
        layout: Some(base_layout(1)),
        ..Default::default()
    })?;
    assert!(!no_sparks.placement_supported, "0-Spark static plan must fail closed");
    Ok(())
}

/// Review #5275 `[IMPORTANT 1]`: when Pass 1b dry-run hits a non-capacity failure (both a typed
/// non-capacity `Refusal::InvalidFact` and an untyped workspace overflow `anyhow!` error) after
/// Pass 1 succeeds, `EXPERT_SWAP_BOUNDARY=static` must propagate the error fail-closed rather than
/// falling back to `off`.
#[test]
fn glmf_fitq2_static_dry_run_propagates_non_capacity_errors_fail_closed() -> Result<()> {
    use cuteafd_core::expert_cache::ExpertSwapBoundary;
    use cuteafd_core::expert_geometry::SparkWorkspaceBytes;
    use cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::fitq2::{
        Rtx, admit_workers_with_decode_rtx,
    };
    use cuteafd_loader_placement::plan::fitq_prefill::Policy as DecodePolicy;
    use cuteafd_loader_placement::placement::Onboard;
    if receipt_child("glmf_fitq2_static_dry_run_propagates_non_capacity_errors_fail_closed")? {
        return Ok(());
    }
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH)
        .map_err(|_| anyhow::anyhow!("geometry set"))?;
    let kit = DecodeKit::on(1)?;
    kit.publish()?;
    let view = kit.input.checkpoint().view.as_ref().unwrap();
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    let world = 2usize;
    let spark_cap = 110u64 << 30;
    let args = kit.launch(
        world,
        &["--exl3-prefill", "exact", "--rtx-expert-layers", "0", "--expert-swap-boundary", "static"],
    );
    let cfg = cfg.clone().with_kv_cache(args.mla_kv_cache.glm_flash()?)?;

    let base_input = || {
        let mut input = inputs(&cfg, 1, inventory::PRO_TOTAL_BYTES);
        input.spark_ranks = world;
        input.prefill_lanes = 1;
        input.prefill_rows = 256;
        input.decode_rows = args.program_decode_rows() as u64;
        input.onboard = Onboard::Layers(0);
        input.requested_pool = None;
        input.target_pool_tokens = Some(262_144);
        input.speculation = false;
        input.drafter_bytes = 0;
        input.drafter_weights.0 = 0;
        input.expert_workspace = 0;
        input.tp2_workspace = [0; 2];
        input.expert_swap_boundary = ExpertSwapBoundary::Static;
        input.expert_static_budget_bytes = Some(128 << 20);
        input
    };
    let devices = [0i32];
    let valid_rtx = Rtx {
        devices: &devices,
        policy: DecodePolicy::Exact.into(),
        requests: vec![("scratch".into(), 1 << 20), ("output".into(), 1 << 20)],
    };
    let quote = |endpoints: cuteafd_loader_placement::placement::SparkEndpointOwners| {
        Ok(vec![
            SparkWorkspaceBytes {
                device_bytes: 16 << 20,
                pinned_bytes: 4 << 20,
            };
            endpoints.ranks
        ])
    };
    let bind = |_: &_, _: _, _: &_, _: &_| -> Result<((), Vec<_>, Vec<_>)> {
        anyhow::bail!("bind must not run when dry-run fails")
    };

    // Case 1: Geometry/owner `ensure!` failure (`invalid or duplicate FITQ workspace request`)
    // injected on Pass 1b (`decode_rtx`) after Pass 1 (`discovery_rtx` with empty requests) succeeds.
    let bad_req_rtx = Rtx {
        devices: &devices,
        policy: DecodePolicy::Exact.into(),
        requests: vec![("scratch".into(), 0), ("output".into(), 1 << 20)],
    };
    let process = ProcessOwners::new(HOST, 8 << 30).with_spark_capacities(vec![spark_cap; world]);
    let err = admit_workers_with_decode_rtx(
        view,
        base_input(),
        188,
        valid_rtx.clone(),
        Some(bad_req_rtx),
        process,
        None,
        quote,
        bind,
    )
    .err()
    .context("non-capacity workspace request error must fail closed")?;
    assert!(
        err.to_string().contains("dry-run admission failed"),
        "expected dry-run failure context, got: {err:#}"
    );
    assert!(
        format!("{err:#}").contains("invalid or duplicate FITQ workspace request scratch"),
        "expected underlying workspace request ensure! error, got: {err:#}"
    );

    // Case 2: Typed non-capacity planner refusal (`Refusal::Overflow`) injected on Pass 1b
    // (`decode_rtx`) after Pass 1 succeeds; must propagate fail-closed rather than fall back.
    let overflow_rtx = Rtx {
        devices: &devices,
        policy: DecodePolicy::Exact.into(),
        requests: vec![("scratch".into(), usize::MAX), ("output".into(), 1 << 20)],
    };
    let process = ProcessOwners::new(HOST, 8 << 30).with_spark_capacities(vec![spark_cap; world]);
    let err = admit_workers_with_decode_rtx(
        view,
        base_input(),
        188,
        valid_rtx,
        Some(overflow_rtx),
        process,
        None,
        quote,
        bind,
    )
    .err()
    .context("typed non-capacity Refusal::Overflow dry-run error must fail closed")?;
    assert!(
        err.to_string().contains("dry-run admission failed"),
        "expected dry-run failure context, got: {err:#}"
    );
    assert!(
        err.chain().any(|cause| matches!(
            cause.downcast_ref::<cuteafd_loader_placement::placement::planner::Refusal>(),
            Some(cuteafd_loader_placement::placement::planner::Refusal::Overflow(_))
        )),
        "expected underlying Refusal::Overflow in chain, got: {err:#}"
    );
    Ok(())
}

/// `#1520` Step 3: `EXPERT_SWAP_BOUNDARY=on` end-to-end admission on 1 card + 2 Sparks
/// (mount & push), verifying exact `other_bytes == 0` named owner accounting across GPU 0
/// (`pull_area`, `bitsets`, `split_*`), host pinned (`lane_meta_stage`, `pull_words`), and
/// Spark ranks (`expert_export`, `expert_export_reg`), `routed::prepare` compatibility, and
/// exact KV pool parity with `off` and `static`.
#[test]
fn glmf_fitq2_expert_swap_boundary_on_admission_and_owners() -> Result<()> {
    use cuteafd_core::expert_cache::{
        ExpertSwapBoundary, EXPERT_EXPORT_RING_ARENA_BYTES, OWNER_LANE_META_STAGE, OWNER_PULL_AREA,
        OWNER_PULL_WORDS,
    };
    use cuteafd_core::remote_arena::{
        OWNER_REMOTE_ARENA_EXPERT_EXPORT, OWNER_REMOTE_ARENA_REGISTRATION,
    };
    use cuteafd_loader_placement::placement::{planner as p, Onboard};
    if receipt_child("glmf_fitq2_expert_swap_boundary_on_admission_and_owners")? {
        return Ok(());
    }
    cuteafd_core::set_expert_geometry(cuteafd_core::ExpertGeometry::GLM5_FLASH)
        .map_err(|_| anyhow::anyhow!("geometry set"))?;
    let kit = DecodeKit::on(1)?;
    kit.publish()?;
    let view = kit.input.checkpoint().view.as_ref().unwrap();
    push::mark_namespace(view.snapshot())?;
    let cfg = GlmNextConfig::from_hf(&view.config()?)?;
    let world = 2usize;
    let spark_cap = 110u64 << 30;
    let routed_layers: Vec<usize> = (0..cfg.layers).filter(|&l| !cfg.dense[l]).collect();
    assert!(!routed_layers.is_empty());

    let mut args = kit.launch(world, &["--exl3-prefill", "exact", "--expert-swap-boundary", "on"]);
    args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
    args.prefill_rows = 256;
    let cfg = cfg.clone().with_kv_cache(args.mla_kv_cache.glm_flash()?)?;

    let make_input_with_budget =
        |boundary: ExpertSwapBoundary, budget: Option<u64>| -> Result<(GlmfInputs<'_>, ProcessOwners)> {
            let mut input = inputs(&cfg, 1, inventory::PRO_TOTAL_BYTES);
            input.spark_ranks = world;
            input.prefill_lanes = 1;
            input.prefill_rows = 256;
            input.decode_rows = args.program_decode_rows() as u64;
            input.onboard = Onboard::Layers(0);
            input.requested_pool = Some(262_144);
            input.speculation = false;
            input.drafter_bytes = 0;
            input.drafter_weights.0 = 0;
            input.expert_workspace = 0;
            input.tp2_workspace = [0; 2];
            input.expert_swap_boundary = boundary;
            input.expert_static_budget_bytes = budget;
            let process = ProcessOwners::new(HOST, 8 << 30).with_spark_capacities(vec![spark_cap; world]);
            Ok((input, process))
        };
    // Probe one layer's total bytes from the all-complete `static` solve so we can deterministically
    // exercise ALL THREE `EXPERT_SWAP_BOUNDARY=on` regimes:
    //   1) all-partial (every remote layer `< E`, online active across all layers),
    //   2) mixed (complete + partial: complete layers excluded from online swap & `MasterResidentTable`),
    //   3) all-complete (all remote layers `== E`, `cache.online == None`, zero phantom owners).
    let mut static_probe_args = kit.launch(world, &["--exl3-prefill", "exact", "--expert-swap-boundary", "static"]);
    static_probe_args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
    static_probe_args.prefill_rows = 256;
    let (probe_in, probe_proc) = make_input_with_budget(ExpertSwapBoundary::Static, None)?;
    let (probe_admitted, _) = runtime::prepare_tp2(&static_probe_args, view, probe_in, 188, probe_proc)?;
    let probe_cache = probe_admitted.static_expert_cache.as_ref().unwrap();
    let full_arena_bytes = probe_cache.arena_layout.bytes() as u64;
    assert!(
        probe_cache.rtx_layers.iter().all(|(_, s)| s.resident_experts.is_none()),
        "uncapped PRO card budget must fill synthetic DecodeKit layers completely"
    );
    let partial_budget = (128u64 << 20).min((full_arena_bytes / 2).max(1));
    let make_input = |boundary: ExpertSwapBoundary| make_input_with_budget(boundary, Some(partial_budget));

    let mut off_args = kit.launch(world, &["--exl3-prefill", "exact"]);
    off_args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
    off_args.prefill_rows = 256;
    let (off_input, off_process) = make_input(ExpertSwapBoundary::Off)?;
    let (off_admitted, _) = runtime::prepare_tp2(&off_args, view, off_input, 188, off_process)?;
    assert!(off_admitted.static_expert_cache.is_none());

    for push_required in [false, true] {
        let (on_input, mut process) = make_input(ExpertSwapBoundary::On)?;
        process.push_required = push_required;
        let (admitted, pending) = runtime::prepare_tp2(&args, view, on_input, 188, process)?;
        assert_eq!(pending.push.is_some(), push_required);
        assert!(pending.workers.is_some());
        // Exact KV pool parity with Off!
        assert_eq!(admitted.placement.pool_tokens, off_admitted.placement.pool_tokens);

        let cache = admitted
            .static_expert_cache
            .as_ref()
            .context("missing StaticExpertCacheAdmission for EXPERT_SWAP_BOUNDARY=on")?;
        assert_eq!(cache.plan.boundary, ExpertSwapBoundary::On);
        assert_eq!(cache.plan.ledger.other_bytes, 0);
        let online = cache
            .online
            .as_ref()
            .context("EXPERT_SWAP_BOUNDARY=on must populate OnlineExpertCacheAdmission")?;
        assert_eq!(online.spark_world, world);
        assert!(online.pull_area_raw_bytes > online.pull_area_logical_bytes);
        assert!(online.lane_meta_stage_bytes > 0);
        assert!(online.pull_words_bytes >= 4096);
        assert_eq!(online.spark_export_arena_bytes, EXPERT_EXPORT_RING_ARENA_BYTES);
        assert!(online.spark_export_reg_bytes > 0);
        assert_eq!(online.expert_codes.len(), cache.partial_layer_ids.len());
        for &layer_id in &cache.partial_layer_ids {
            assert_eq!(online.expert_codes[&layer_id].len(), cfg.experts);
        }

        // Verify EVERY online owner is explicitly accounted in the solved ledger (`other_bytes == 0`):
        let allocs = &admitted.solved.facts.allocations;
        assert!(allocs.iter().any(|a| {
            a.id == "glmf.expert_cache.0.pull_area"
                && a.location == p::Location::coordinator(0)
                && a.group == OWNER_PULL_AREA
                && a.bytes == online.pull_area_raw_bytes
        }));
        assert!(allocs.iter().any(|a| {
            a.id == "glmf.expert_cache.0.lane_meta_stage"
                && a.location == p::Location::PINNED
                && a.group == OWNER_LANE_META_STAGE
                && a.bytes == online.lane_meta_stage_bytes
        }));
        assert!(allocs.iter().any(|a| {
            a.id == "glmf.expert_cache.0.pull_words"
                && a.location == p::Location::PINNED
                && a.group == OWNER_PULL_WORDS
                && a.bytes == online.pull_words_bytes
        }));
        for rank in 0..world {
            let spark_loc = p::Location {
                device: p::Device::Spark(rank as u8),
                domain: p::Domain::Managed,
            };
            assert!(allocs.iter().any(|a| {
                a.id == format!("glmf.fitq2.spark.{rank}.expert_export")
                    && a.location == spark_loc
                    && a.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT
                    && a.bytes == EXPERT_EXPORT_RING_ARENA_BYTES
            }));
            assert!(allocs.iter().any(|a| {
                a.id == format!("glmf.fitq2.spark.{rank}.expert_export_reg")
                    && a.location == spark_loc
                    && a.group == OWNER_REMOTE_ARENA_REGISTRATION
                    && a.bytes == online.spark_export_reg_bytes
            }));
        }

        // `routed::prepare` must validate cleanly without mistaking `pull_area` for the weight arena!
        let rtx_pkg = cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::InstalledExperts::find(
            view,
            &args.native_lib,
            1,
            world,
            true,
        )?
        .rtx;
        let (prepared_ws, ranks) = super::routed::prepare(&admitted, &[0], &rtx_pkg)?;
        assert_eq!(prepared_ws, admitted.fitq2_workspace.unwrap());
        assert_eq!(ranks.len(), 1);
    }

    // Review #5319 `[IMPORTANT]`: verify BOTH all-complete AND mixed (complete + partial) starts
    // under `EXPERT_SWAP_BOUNDARY=on`!
    //
    // (A) All-complete start (uncapped budget fills 100% of every remote layer): every layer
    // normalizes to `resident_experts.is_none()` (`skip_spark = true`), `cache.online` MUST be
    // `None` (clean fixed static residency), and zero phantom pull/export owners may be charged.
    let (all_comp_in, all_comp_proc) = make_input_with_budget(ExpertSwapBoundary::On, None)?;
    let (all_comp_admitted, _) = runtime::prepare_tp2(&args, view, all_comp_in, 188, all_comp_proc)?;
    assert_eq!(all_comp_admitted.placement.pool_tokens, off_admitted.placement.pool_tokens);
    let all_comp_cache = all_comp_admitted
        .static_expert_cache
        .as_ref()
        .context("all-complete EXPERT_SWAP_BOUNDARY=on must still populate static_expert_cache")?;
    assert_eq!(all_comp_cache.plan.boundary, ExpertSwapBoundary::On);
    assert_eq!(all_comp_cache.plan.ledger.other_bytes, 0);
    assert!(
        all_comp_cache.rtx_layers.iter().all(|(_, s)| s.resident_experts.is_none()),
        "all-complete start must normalize every cached layer to complete (`resident_experts = None`)"
    );
    assert!(
        all_comp_cache.online.is_none(),
        "all-complete start must cleanly disable online swap machinery (`online = None`)"
    );
    let comp_allocs = &all_comp_admitted.solved.facts.allocations;
    assert!(!comp_allocs.iter().any(|a| a.group == OWNER_PULL_AREA
        || a.group == OWNER_LANE_META_STAGE
        || a.group == OWNER_PULL_WORDS
        || a.group == OWNER_REMOTE_ARENA_EXPERT_EXPORT
        || a.group == OWNER_REMOTE_ARENA_REGISTRATION));

    // (B) Mixed (complete + partial) start: pick a budget strictly between all-partial and
    // all-complete so at least one layer is complete (`resident_experts = None`) and at least one
    // layer is genuinely partial (`resident_experts = Some(...)`). Complete layers must stay fixed
    // on `skip_spark = true` and be excluded from `online.expert_codes` and `MasterResidentTable`!
    if routed_layers.len() >= 2 {
        let mut mixed_admitted = None;
        for step in 1..=16u64 {
            let trial_budget = full_arena_bytes.saturating_sub(
                (full_arena_bytes / (routed_layers.len() as u64 * cfg.experts as u64).max(1))
                    .saturating_mul(step)
                    .max(step * 4096),
            );
            if trial_budget == 0 {
                break;
            }
            let (in_m, proc_m) = make_input_with_budget(ExpertSwapBoundary::On, Some(trial_budget))?;
            if let Ok((adm, _)) = runtime::prepare_tp2(&args, view, in_m, 188, proc_m) {
                if let Some(c) = &adm.static_expert_cache {
                    let complete_n = c.rtx_layers.iter().filter(|(_, s)| s.resident_experts.is_none()).count();
                    let partial_n = c.rtx_layers.iter().filter(|(_, s)| s.resident_experts.is_some()).count();
                    if complete_n >= 1 && partial_n >= 1 {
                        mixed_admitted = Some(adm);
                        break;
                    }
                }
            }
        }
        let mixed_admitted = mixed_admitted.context("failed to construct mixed complete+partial start")?;
        assert_eq!(mixed_admitted.placement.pool_tokens, off_admitted.placement.pool_tokens);
        let mixed_cache = mixed_admitted.static_expert_cache.as_ref().unwrap();
        assert_eq!(mixed_cache.plan.ledger.other_bytes, 0);
        let mixed_online = mixed_cache
            .online
            .as_ref()
            .context("mixed complete+partial start must retain online swap admission")?;
        let mut inits = Vec::new();
        for (layer_id, staging) in &mixed_cache.rtx_layers {
            if staging.resident_experts.is_none() {
                assert!(
                    !mixed_online.expert_codes.contains_key(layer_id),
                    "complete layer {layer_id} must be excluded from online.expert_codes"
                );
            } else {
                assert!(
                    mixed_online.expert_codes.contains_key(layer_id),
                    "partial layer {layer_id} must be present in online.expert_codes"
                );
                let layout = crate::shared::experts::exl3::fitq2::residency_for_fitq2_layer(
                    cuteafd_loader_placement::V41Exl3Layer::Backbone(*layer_id),
                    staging,
                )?;
                assert!(layout.partial_residency);
                let expert_codes = mixed_online.expert_codes[layer_id]
                    .iter()
                    .map(|&(fc1_marker, fc2_marker)| crate::shared::experts::cache::ExpertCodePair {
                        fc1_marker,
                        fc2_marker,
                    })
                    .collect();
                inits.push(crate::shared::experts::cache::MasterLayerInit {
                    layer_id: *layer_id,
                    layout,
                    gated: staging.gated,
                    expert_codes,
                    descriptor_map: staging.descriptor_map.clone(),
                    resident_bitset: staging.resident_bitset(),
                    spark_resident: None,
                    bitset_device_offset: 0,
                });
            }
        }
        let master = crate::shared::experts::cache::MasterResidentTable::new(inits, mixed_online.k_stage)?;
        assert_eq!(master.layers().count(), mixed_online.expert_codes.len());
    }

    // Option C3 (`#1520` Step 4, Decision #455): `EXPERT_SWAP_BOUNDARY=on` admits speculative
    // drafting cleanly in BOTH serving (`prepare_tp2` + `--draft`) and direct FITQ2 admission
    // (`fitq2::admit`), preserving `other_bytes == 0`.
    let mut spec_args = args.clone();
    spec_args.draft = Some(kit.draft.path().to_owned());
    let (spec_on_input, _) = make_input(ExpertSwapBoundary::On)?;
    let (spec_on_input, spec_on_process) =
        with_drafter(&spec_args, spec_on_input, kit.draft.path(), Some(false))?;
    let spec_on_process = spec_on_process.with_spark_capacities(vec![spark_cap; world]);
    let (spec_on_admitted, _spec_on_pending) = runtime::prepare_tp2(
        &spec_args,
        view,
        spec_on_input.clone(),
        188,
        spec_on_process.clone(),
    )?;
    let spec_on_cache = spec_on_admitted
        .static_expert_cache
        .as_ref()
        .context("EXPERT_SWAP_BOUNDARY=on with --draft must populate static_expert_cache")?;
    assert_eq!(spec_on_cache.plan.ledger.other_bytes, 0);
    assert!(
        spec_on_cache.online.is_some(),
        "EXPERT_SWAP_BOUNDARY=on with --draft must populate OnlineExpertCacheAdmission"
    );

    runtime::resolve_activations(&mut spec_args, view)?;
    let spec_plan_opts = cuteafd_loader_plan::plan::layout::LayoutOptions {
        rtx_bytes: vec![inventory::PRO_TOTAL_BYTES],
        head_split: false,
        decode_graphs: true,
        workspace_manifest: Some(kit.manifest()),
        decode_rows: 64,
        fitq_prefill: spec_args.fitq_prefill,
        fitq_decode: spec_args.fitq_decode,
        expert_swap_boundary: ExpertSwapBoundary::On,
        ..Default::default()
    };
    let spec_planned = cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::admit(
        view,
        spec_on_input,
        188,
        &spec_plan_opts,
        spec_on_process,
    )?;
    let spec_planned_cache = spec_planned
        .static_expert_cache
        .as_ref()
        .context("fitq2::admit with EXPERT_SWAP_BOUNDARY=on and DFlash2 must populate static_expert_cache")?;
    assert_eq!(spec_planned_cache.plan.ledger.other_bytes, 0);
    assert!(spec_planned_cache.online.is_some());

    // Review #5436 `[IMPORTANT #9]`: `EXPERT_SWAP_BOUNDARY=on` fails closed on EP>1 Spark worlds
    // (3 Sparks = EP3xTP1, 6 Sparks = EP3xTP2) at both admission (`spark.rs`) and `cuteafd plan`,
    // while `EXPERT_SWAP_BOUNDARY=static` still admits cleanly.
    for (ep_world, expected_split) in [(3usize, "EP3xTP1"), (6, "EP3xTP2")] {
        let mut ep_args = kit.launch(ep_world, &["--exl3-prefill", "exact", "--expert-swap-boundary", "on"]);
        ep_args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
        ep_args.prefill_rows = 256;
        let mut ep_in = inputs(&cfg, 1, inventory::PRO_TOTAL_BYTES);
        ep_in.spark_ranks = ep_world;
        ep_in.prefill_lanes = 1;
        ep_in.prefill_rows = 256;
        ep_in.decode_rows = ep_args.program_decode_rows() as u64;
        ep_in.onboard = Onboard::Layers(0);
        ep_in.requested_pool = Some(262_144);
        ep_in.speculation = false;
        ep_in.drafter_bytes = 0;
        ep_in.drafter_weights.0 = 0;
        ep_in.expert_workspace = 0;
        ep_in.tp2_workspace = [0; 2];
        ep_in.expert_swap_boundary = ExpertSwapBoundary::On;
        ep_in.expert_static_budget_bytes = Some(partial_budget);
        let ep_proc = ProcessOwners::new(HOST, 8 << 30)
            .with_spark_capacities(vec![spark_cap; ep_world]);
        let err = runtime::prepare_tp2(&ep_args, view, ep_in.clone(), 188, ep_proc.clone())
            .err()
            .unwrap_or_else(|| panic!("{ep_world} Sparks EXPERT_SWAP_BOUNDARY=on must fail closed"));
        let msg = format!("{err:#}");
        assert!(
            msg.contains("EXPERT_SWAP_BOUNDARY=on") && msg.contains(expected_split),
            "{ep_world} Sparks unexpected admission refusal: {msg}"
        );

        let ep_plan = kit.input.plan(&PlanOptions {
            placement: ExpertPlacement::Sparks { ranks: ep_world },
            decode_rows: Some(64),
            layout: Some(LayoutOptions {
                host_memory: Some(HOST),
                rtx_bytes: vec![16 << 30],
                spark_bytes: spark_cap,
                decode_graphs: true,
                force_gpu_embedding: true,
                glmf_drafter_disabled: true,
                decode_rows: 64,
                onboard: Some(OnboardSetting::Layers(0)),
                pool_tokens: Some(65_536),
                workspace_manifest: Some(kit.manifest()),
                fitq_prefill: "exact".parse().unwrap(),
                fitq_decode: "exact".parse().unwrap(),
                expert_swap_boundary: ExpertSwapBoundary::On,
                ..Default::default()
            }),
            ..Default::default()
        })?;
        assert!(
            !ep_plan.placement_supported,
            "cuteafd plan with EXPERT_SWAP_BOUNDARY=on on {ep_world} Sparks must fail closed"
        );
        assert!(
            ep_plan
                .hints
                .iter()
                .any(|h| h.what.contains("EXPERT_SWAP_BOUNDARY=on") && h.what.contains(expected_split)),
            "{ep_world} Sparks expected EP refusal in plan hints, got: {:?}",
            ep_plan.hints
        );

        // `static` mode still admits cleanly on EP>1 Spark worlds!
        let mut static_args = kit.launch(ep_world, &["--exl3-prefill", "exact", "--expert-swap-boundary", "static"]);
        static_args.token_io.embed_placement = crate::shared::token_io::EmbedPlacement::Gpu;
        static_args.prefill_rows = 256;
        ep_in.expert_swap_boundary = ExpertSwapBoundary::Static;
        let (static_admitted, _) = runtime::prepare_tp2(&static_args, view, ep_in, 188, ep_proc)?;
        assert!(
            static_admitted.static_expert_cache.is_some(),
            "{ep_world} Sparks EXPERT_SWAP_BOUNDARY=static must admit"
        );
    }
    Ok(())
}
