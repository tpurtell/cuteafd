//! Compare the CPU-only AOT worklist to rank-local loader bindings. Never rely on
//! another target's programs being present in a combined export.
use crate::{
    draft_physical::GlmDflashConfig,
    draft_representation::GlmDraftRepresentation::{self, Bf16Only},
    formats::{block_dspark::BlockDsparkConfig, dflash},
};
use anyhow::Result;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    process::Command,
};

type Shapes = BTreeSet<(usize, usize)>;

fn read(path: &str) -> Result<serde_json::Value> {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    Ok(serde_json::from_slice(&std::fs::read(crates.join(path))?)?)
}

#[test]
fn bf16_exports_cover_draft_bindings() -> Result<()> {
    let output = Command::new("python3")
        .current_dir(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../python/tools/aot"))
        .args([
            "-B",
            "-c",
            r#"
import json, re, sys, types
from types import SimpleNamespace as NS
# Worklist construction needs neither the native compiler nor a mounted fork.
sys.modules['_pinned_sparkinfer'] = types.ModuleType('_pinned_sparkinfer')
import export_b12x_dsv4_aot as a

def projections(work, dtype='', rows=2048):
    pattern = re.compile(r'k([0-9]+)_n([0-9]+)' + dtype)
    return [list(map(int, match.groups())) for family, suffix, _, params, _ in work
            if family == 'draft_bf16' and params['max_rows'] >= rows
            and (match := pattern.fullmatch(suffix))]

def exported(target):
    work = a.shared_draft_bf16_work(ergo=target == 'ergo')
    a.append_glm_draft_projections(work, [target])
    return projections(work)

tables = {g: exported(g) for g in ('shared', 'ergo', 'glm2', 'glm54', 'glm54_tp2', 'glmf', 'glmf2')}
tables['glimmer'] = sorted(a.glimmer_draft_bf16_shapes())
tables['qwen4moe'] = sorted(a.qwen4moe_draft_bf16_shapes())
# MiniMax, Hy4 Flash and LFM3 also ship without the shared table. Exercise
# their standalone worklists, skipping only unrelated target kernels.
import lfm3_programs
import export_b12x_p3d_k3
sys.modules['_pinned_sparkinfer'].REVISION = 'test'
sys.modules['torch'] = NS(bfloat16='bf16', float32='f32', uint32='u32', uint8='u8')
models = ('FLASH GLM53 GLM53_FLASH MIMO_V2_FLASH MIMO_V26_FLASH MIMO_V26_PRO PRO '
          'QWEN35_9B QWEN38_27B QWEN38_FLASH_NEXT').split()
sys.modules['b12x.integration.cuteafd'] = NS(**{m: NS(name=m.lower()) for m in models})
sys.modules['b12x.integration.cuteafd.pointwise'] = NS(compile_gated_residual_bf16_aot=lambda: None)
def empty(*args, **kwargs):
    return []
sys.modules['export_b12x_hy4_aot'] = NS(programs=empty, wide_decode_programs=empty, WIDE_DECODE_ROWS=128)
sys.modules['export_b12x_dense_trellis_k6_aot'] = NS(HY4F_SHAPES=())
export_b12x_p3d_k3.FAMILIES = ()
a.geometry_kv_caches = lambda spelling, names, split: dict.fromkeys(names, ('bf16',))
lfm3_programs.programs = empty
a.minimax_programs = a.minimax_sparse_programs = a.minimax_producer_programs = empty
a.minimax_forward_programs = a.minimax_wire_programs = empty

for target in ('minimax', 'hy4f', 'hy4f2', 'lfm3'):
    args = a.parse_args(['--output-dir', '/nonexistent', '--geometry', target,
                         '--decode-rows', '64', '--prefill-rows', '4096'])
    _, work = a.build_worklist(args, NS(major=12, minor=0, multi_processor_count=188))
    # Hy4.1 Flash keeps logit correction on GPU 0 with the full vocabulary
    # and F32 output, including when the target is split over two GPUs.
    tables[target] = projections(work, '_f32', 64) if target.startswith('hy4f') else projections(work)
print(json.dumps([a.draft_geometries(), tables]))
"#,
        ])
        .output()?;
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    let (families, tables): (BTreeMap<String, [usize; 6]>, BTreeMap<String, Shapes>) =
        serde_json::from_slice(&output.stdout)?;
    let check = |target: &str, name: &str, shapes: Vec<(usize, usize)>| {
        for (k, n) in shapes {
            assert!(
                tables[target].contains(&(k, n)),
                "{target}: {name} lacks draft_bf16_k{k}_n{n}"
            );
        }
    };

    let glm = GlmDflashConfig::from_value(&read("cuteafd-loader-glm54/tests/425aa615-glm53-dflash2-config.json")?)?;
    check("shared", "glm", glm.bf16_projection_shapes(Bf16Only));
    check("glm2", "glm-tp2", glm.for_tp(2)?.bf16_projection_shapes(Bf16Only));
    let glm54 = GlmDflashConfig::from_value(&read("cuteafd-loader-glm54/tests/428b7939-dflash2-config.json")?)?;
    for target in ["glm54", "glm54_tp2"] {
        check(target, "glm54", glm54.bf16_projection_shapes(Bf16Only));
    }
    let qwen = GlmDflashConfig::from_value(&read("cuteafd-loader/tests/fixtures/qwen4_dflash2_config.json")?)?;
    check("qwen4moe", "qwen4moe", qwen.bf16_projection_shapes(Bf16Only));

    let glimmer = GlmDflashConfig::from_value(&super::arena_tests::muse_glimmer_config_json())?;
    for ranks in [1, 2] {
        let cfg = glimmer.for_tp(ranks)?;
        for repr in [Bf16Only, GlmDraftRepresentation::Nvfp4W4a16] {
            check("glimmer", "Muse-Glimmer", cfg.bf16_projection_shapes(repr));
        }
    }

    let block = |file: &str| -> Result<BlockDsparkConfig> {
        Ok(BlockDsparkConfig::from_json(&read(&format!(
            "cuteafd-loader/src/formats/block_dspark/fixtures/{file}-config.json"
        ))?)?)
    };
    let flash = block("redhat-glmf-dspark")?;
    assert!(flash
        .linked_projections(GlmDraftRepresentation::from_fp8_option(None).into())
        .is_empty());
    for target in ["glmf", "glmf2"] {
        check(target, "RedHatAI dSpark", flash.projection_shapes());
    }
    check("ergo", "Ergo", block("ergo-dspark")?.projection_shapes());
    check(
        "shared",
        "Qwen3.8",
        block("radixark-qwen38-dspark")?.projection_shapes(),
    );
    // Physical Kimi splitting is for the windowed Inferact checkpoint only.
    let full = BlockDsparkConfig::from_json(&read(
        "cuteafd-loader/src/families/kimi_k3/fixtures/lithos-dspark-config.json",
    )?)?;
    assert!(full.window.is_none());
    check("shared", "Kimi full", full.projection_shapes());
    let mut sliding = block("inferact-k31-dspark")?;
    assert!(sliding.window.is_some());
    check("shared", "Kimi sliding", sliding.projection_shapes());
    sliding.heads /= 2;
    sliding.kv_heads /= 2;
    sliding.intermediate /= 2;
    check("shared", "Kimi sliding TP2", sliding.projection_shapes());

    // Kimi MLA uses the FFN, context FC, convolution and selector. The
    // attention matrices have their own kernels even with a context split.
    for raw in [dflash::tests::config(), dflash::tests::causal_config()] {
        let cfg = GlmDflashConfig::mla(&dflash::MlaDflashConfig::from_json(&raw)?);
        check("shared", "Kimi MLA", cfg.projection_shapes()[..5].to_vec());
    }
    // The native MiniMax path binds only the context FC from this table.
    let minimax = BlockDsparkConfig::from_json(&read(
        "cuteafd-loader/src/families/minimax_m3/fixtures/dspark-config.json",
    )?)?;
    for target in ["minimax", "shared"] {
        check(target, "MiniMax M3", vec![minimax.projection_shapes()[0]]);
    }
    // DFly2.1 logit_correction.out_proj.weight is [vocab_size, LOGIT_RANK].
    for target in ["hy4f", "hy4f2"] {
        check(target, "DFly2.1 logit correction (F32)", vec![(128, 120_832)]);
    }
    let lfm3 = GlmDflashConfig::from_native_value(&super::lfm3_drafter_config(), 124893)?;
    check("lfm3", "LFM3", lfm3.bf16_projection_shapes(Bf16Only));

    // Use the exporter's geometry catalog, not a second list of matrix sizes.
    for (name, [hidden, heads, kv_heads, head_dim, intermediate, taps]) in families {
        if name.starts_with("dspark-") {
            continue;
        }
        let config = GlmDflashConfig {
            hidden,
            heads,
            kv_heads,
            head_dim,
            intermediate,
            taps: (0..taps).collect(),
            ..glm.clone()
        };
        let split = name.starts_with("dflash-mimo-") || name.starts_with("dflash2-muse-") || name == "dflash2-glmf";
        for ranks in 1..=if split { 2 } else { 1 } {
            let local = config.for_tp(ranks)?;
            let shapes = if name.starts_with("dflash2-") {
                local.bf16_projection_shapes(Bf16Only)
            } else {
                // Original DFlash and MiMo use the six body matrices without conv/selector.
                BlockDsparkConfig {
                    hidden,
                    heads: local.heads,
                    kv_heads: local.kv_heads,
                    head_dim,
                    intermediate: local.intermediate,
                    taps: local.taps,
                    ..flash.clone()
                }
                .projection_shapes()
            };
            check("shared", &name, shapes);
        }
    }
    Ok(())
}

#[test]
fn glm_drafter_package_geometry() -> Result<()> {
    use super::{flash_bf16_projection_shapes, validate_projection_programs, GlmDraftCapacity, TAP_ROWS};
    use serde_json::json;

    let glm53 = GlmDflashConfig::from_value(&read("cuteafd-loader-glm54/tests/425aa615-glm53-dflash2-config.json")?)?;
    let glm54 = GlmDflashConfig::from_value(&read("cuteafd-loader-glm54/tests/428b7939-dflash2-config.json")?)?;
    let flash = read("cuteafd-loader/src/formats/block_dspark/fixtures/redhat-glmf-dspark-config.json")?;
    let fp8 = GlmDraftRepresentation::from_fp8_option(None);
    let capacity = GlmDraftCapacity::new(20, 8, 8)?;
    for (shapes, default_shapes, missing) in [
        (glm53.for_tp(2)?.bf16_projection_shapes(Bf16Only), glm53.for_tp(2)?.bf16_projection_shapes(fp8), (6144, 5120)),
        (glm54.bf16_projection_shapes(Bf16Only), glm54.bf16_projection_shapes(fp8), (6144, 7680)),
        (flash_bf16_projection_shapes(&flash, Bf16Only, false)?, flash_bf16_projection_shapes(&flash, fp8, false)?, (24576, 4096)),
    ] {
        validate_projection_programs(&json!({"programs":[]}), &default_shapes, capacity, 64)?;
        let entries = shapes.iter().copied().collect::<Shapes>().into_iter().map(|(k, n)| json!({
            "name":format!("draft_bf16_k{k}_n{n}"), "capacity_rows":TAP_ROWS,
            "pointers":[{"name":"x"},{"name":"w"},{"name":"out"}], "scalars":[{"type":"int32"}],
            "scratch_bytes_at_capacity":{}, "geometry":{"width":k,"outputs":n,"output_dtype":"torch.bfloat16",
                "reduction":"ordered_k16","tiles_by_rows":[[16,1,4,16,64,6]]}
        })).collect::<Vec<_>>();
        let mut manifest = json!({"programs":entries});
        validate_projection_programs(&manifest, &shapes, capacity, 64)?;
        let name = format!("draft_bf16_k{}_n{}", missing.0, missing.1);
        let check = |manifest: &serde_json::Value| {
            let error = validate_projection_programs(manifest, &shapes, capacity, 64).unwrap_err();
            assert!(error.to_string().contains(&name), "{error:#}");
        };
        let entries = manifest["programs"].as_array_mut().unwrap();
        let index = entries.iter().position(|p| p["name"] == name).unwrap();
        entries[index]["capacity_rows"] = json!(TAP_ROWS - 1);
        check(&manifest);
        manifest["programs"].as_array_mut().unwrap().remove(index);
        check(&manifest);
    }
    Ok(())
}
