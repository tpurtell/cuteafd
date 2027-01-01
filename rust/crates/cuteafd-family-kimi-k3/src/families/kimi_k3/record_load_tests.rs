//! Which programs the real Kimi startup loader loads, on a CPU fixture that records each load.
//! Nothing is launched and no kernel is on a GPU. Original cores only. Not covered: the drafters,
//! the compact cores' `kimi_split` and trellis programs, the head, vision and expert programs, and
//! native entry points that are not programs (`bf16_add` and the router's route selection).

use super::device::{resolve_native_programs, NativePrograms};
use crate::shared::memory::device::Device;
use anyhow::{Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, KimiFfnMode};
use cuteafd_loader_kimi_k3::{families::kimi_k3::config::KimiK3Config, families::kimi_k3::core::CoreInventory, families::kimi_k3::records::integer_record_programs, families::kimi_k3::records::record_programs, families::kimi_k3::records::DraftKv, families::kimi_k3::records::KvFormats};
use serde_json::{json, Value};
use std::collections::BTreeSet;

/// The names `NativePrograms::load_resolved_rows` loads for every launch in `launches`,
/// registering and attaching `manifest` once per manifest set instead of once per launch.
fn loaded_all(
    fixture: &Fixture,
    manifest: Value,
    launches: &[(&'static str, &KimiK3Config, usize, MlaKvLayout)],
) -> Result<Vec<BTreeSet<String>>> {
    let library = fixture.load()?;
    let entries = manifest["programs"].as_array().context("program inventory")?.clone();
    fixture.register_programs(&library, &entries)?;
    let programs = library.programs()?.with_manifest_value_for_sms(manifest, 188)?;
    let core = CoreInventory::default();
    let mut results = Vec::with_capacity(launches.len());
    for &(model, cfg, ranks, format) in launches {
        fixture.record_program_loads(&library)?;
        let native = resolve_native_programs(&programs, &core, 4096, ranks)
            .with_context(|| format!("{model} {} {ranks} GPUs", format.label()))?;
        for device in 0..ranks {
            NativePrograms::load_resolved_rows(
                Device { library: &library, id: i32::try_from(device)? },
                cfg,
                &programs,
                KimiFfnMode::default(),
                KvFormats::new(format, DraftKv::Absent)?,
                &core,
                4096,
                ranks,
                &native,
                64,
            )?;
        }
        results.push(fixture.loaded_programs(&library, &entries)?);
    }
    Ok(results)
}

/// Every program `load_resolved_rows` needs for an original-core launch, written out from the
/// loaders. It comes from no filter, manifest, record list or recorded load, so a program missing
/// from every published set still fails, and so does one the loader stops or starts asking for.
fn needed(k31: bool, format: MlaKvLayout, ranks: usize) -> BTreeSet<String> {
    let kv = match format { MlaKvLayout::Bf16 => "", MlaKvLayout::Fp8 => "_fp8", other => panic!("{other:?}") };
    let family = if k31 { "kimik31" } else { "kimik3" };
    let mut names = [
        // Residuals, norms, latent, router and expert wire.
        "kimik3_attn_res_c1_keep_append", "kimik3_rmsnorm_h3584", "kimik3_rmsnorm_h7168", "kimik3_latent_down",
        "kimik3_latent_up", "kimik3_router_scores", "kimik3_expert_input_quant",
        // MLA producers, for whole-layer and head-split attention.
        "kimik3_mla_stock_qkv_m64", "kimik3_mla_stock_qkv_m4096",
        "kimik3_mla_stock_query_h48_m64", "kimik3_mla_stock_query_h48_m4096",
        "kimik3_mla_stock_query_h96_m64", "kimik3_mla_stock_query_h96_m4096",
    ].map(String::from).to_vec();
    for candidates in 2..=9 {
        names.extend(["add", "replace"].map(|prefix| format!("kimik3_attn_res_c{candidates}_{prefix}")));
        names.push(format!("kimik3_attn_res_stream_c{candidates}"));
        if candidates <= 8 { names.push(format!("kimik3_attn_res_c{candidates}_add_append")); }
    }
    // Dense and shared FFNs, whole on one GPU and halved on two.
    for width in if ranks == 1 { [33792, 6144] } else { [16896, 3072] } {
        names.extend(["situ", "ffn_gate_up", "ffn_down"].map(|stem| format!("kimik3_{stem}_i{width}")));
    }
    // KDA: 96 heads on one GPU, 48 on each of two.
    if ranks == 1 {
        names.extend(["kda_fused_h96_m64", "kda_fused_h96_m4096", "kda_output_h96", "kda_commit_h96"].map(String::from));
    } else {
        names.extend(["kda_m64", "kda_m4096", "kda_commit"].map(|stem| format!("{family}_{stem}")));
        names.push("kimik3_ffn_down_i6144".into());
    }
    names.push(format!("{family}_mla_packed_rank_norm{kv}_m4096"));
    for heads in ["", "_h96"] {
        names.extend([64, 4096].map(|rows| format!("{family}_mla_output{heads}_m{rows}")));
        if k31 {
            names.extend([64, 4096].map(|rows| format!("kimik31_sparse_mla{heads}{kv}_m{rows}")));
        } else {
            names.extend([("decode", 64), ("verify", 64), ("extend", 4096)]
                .map(|(mode, rows)| format!("kimik3_dense_mla_{mode}{heads}{kv}_m{rows}")));
        }
    }
    if k31 {
        names.extend(["kimik31_index_producer_m64", "kimik31_index_producer_m4096", "kimik31_index_topk_decode_m64",
            "kimik31_index_topk_prefill_m4096", "kimik31_scored_index_topk_decode_m64",
            "kimik31_scored_index_topk_prefill_m4096", "kimik31_dsa_candidate_merge"].map(String::from));
        for rows in [64, 4096] {
            names.extend([0, 48].map(|head| format!("kimik31_sparse_mla_partial{kv}_h{head}_m{rows}")));
        }
    }
    names.into_iter().collect()
}

fn configs() -> Result<[(&'static str, KimiK3Config); 2]> {
    let k3 = cuteafd_loader_placement::plan::testing::kimi_k3_config();
    let mut k31 = k3.clone();
    k31["model_type"] = json!("kimi_k31");
    k31["text_config"]["dsa_config"] = json!({
        "dsa_layers": k31["text_config"]["linear_attn_config"]["full_attn_layers"],
        "index_num_heads": 32, "index_head_dim": 128, "index_topk": 2048, "index_rope_dim": 0,
        "index_k_norm_type": "layernorm", "index_topk_freq": 1, "index_skip_topk_offset": 1});
    Ok([("K3", KimiK3Config::from_hf(&k3)?), ("K3.1", KimiK3Config::from_hf(&k31)?)])
}

#[test]
fn installed_bf16_and_fp8_startups_load_exactly_todays_programs() -> Result<()> {
    let path = cuteafd_core::paths::placement_inputs_manifest().context("CuteAFD builds root unavailable")?;
    let published: Value = serde_json::from_slice(&std::fs::read(&path)
        .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
    let (baseline, full) = cuteafd_loader_kimi_k3::plan::testing::kimi_record_manifests(&published);
    let integer = integer_record_programs();
    let records = |format: MlaKvLayout| record_programs(format).into_iter().collect::<BTreeSet<_>>();
    let cfgs = configs()?;
    let mut launches = Vec::new();
    for (model, cfg) in &cfgs {
        for ranks in [1, 2] {
            for format in [MlaKvLayout::Bf16, MlaKvLayout::Fp8] {
                launches.push((*model, cfg, ranks, format));
            }
        }
    }
    let fixture = Fixture::build_for_tests()?;
    let baseline_loaded = loaded_all(&fixture, baseline, &launches).context("baseline")?;
    let full_loaded = loaded_all(&fixture, full, &launches).context("full set")?;
    for ((&(model, _, ranks, format), today), mixed) in launches.iter().zip(baseline_loaded).zip(full_loaded) {
        let launch = format!("{model} {} {ranks} GPUs", format.label());
        assert_eq!(today, needed(model == "K3.1", format, ranks), "{launch}: startup's programs");
        // The launch loads its own record, so the comparison covers record programs.
        assert!(today.intersection(&records(format)).next().is_some(), "{launch}: no program of its record");
        assert_eq!(mixed, today, "{launch}: the full set changed the programs startup loads");
        assert!(mixed.is_disjoint(&integer), "{launch}: startup loaded an integer-record program");
        let other = if format == MlaKvLayout::Bf16 { MlaKvLayout::Fp8 } else { MlaKvLayout::Bf16 };
        let others = records(other);
        let stray = mixed.intersection(&others).collect::<Vec<_>>();
        assert!(stray.is_empty(), "{launch}: startup loaded {} programs: {stray:?}", other.label());
    }
    Ok(())
}
