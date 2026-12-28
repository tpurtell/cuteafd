//! The FP8 packages as the exporter lays them out beside a build's programs, with modules that state the exported sizes
//! and compute nothing.
use super::*;
use cuteafd_ffi::{fp8_moe::{FP8_MOE_ABI, FP8_MOE_MAX_CAPACITIES}, native_library_lifetime_fixture::Fixture, NativeLibrary};
use cuteafd_loader_ling33::families::ling33::{routed::ActivationClass, testing};
use serde_json::{json, Value};

/// One layout of one package. The module states its sizes for as long as this lives.
pub(in crate::families::ling33) struct Module {
    pub class: ActivationClass,
    pub fixture: Fixture,
    pub library: NativeLibrary,
}

/// Puts the cards' programs of `cfg`'s experts into `programs/fp8`, for one card or for two. Rows and scratch are those of the
/// manifests, which [`testing::write_fp8_packages`] writes, and the smallest scratch for the sizes of 1 and 16 rows as well.
pub(in crate::families::ling33) fn install(programs: &std::path::Path, cfg: &Ling33Config, cards: usize) -> Result<Vec<Module>> {
    testing::write_fp8_packages(programs);
    ActivationClass::ALL.into_iter().map(|class| {
        let package = programs.join("fp8").join(format!("fp8-{}", class.fp8_family()));
        let manifest: Value = serde_json::from_slice(&std::fs::read(package.join("manifest.json"))?)?;
        let listed = manifest["layouts"][format!("tp{cards}")]["capacities"].as_array().context("capacities")?.clone();
        let (mut capacities, mut scratch) = ([0u32; FP8_MOE_MAX_CAPACITIES], [0u64; FP8_MOE_MAX_CAPACITIES]);
        (capacities[0], capacities[1]) = (1, 16);
        scratch[..2].fill(listed[0]["scratch_bytes"].as_u64().context("scratch")?);
        for (n, row) in (2..).zip(&listed) {
            capacities[n] = row["capacity"].as_u64().context("capacity")?.try_into()?;
            scratch[n] = row["scratch_bytes"].as_u64().context("scratch")?;
        }
        let (activation, limit) = match class { ActivationClass::Unclamped => (6, 0.0f32), ActivationClass::Clamp10 => (2, 10.0) };
        let head = [u32::from(FP8_MOE_ABI) | 1 << 8 | activation << 16 | 1 << 24, cfg.hidden as u32, (cfg.moe_intermediate / cards) as u32,
            cfg.experts as u32, cfg.topk as u32, cfg.moe_intermediate as u32, cards as u32, 1, limit.to_bits(), listed.len() as u32 + 2];
        let words = [&head[..], &capacities, &[1.0f32.to_bits(), 0]].concat();
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_fp8(&library, words[..].try_into()?, &scratch)?;
        // Its launches are taken, and their operands kept.
        fixture.queued_experts(&library)?;
        let layout = package.join(format!("tp{cards}"));
        std::fs::create_dir_all(&layout)?;
        std::os::unix::fs::symlink(fixture.module_path(), layout.join("libcuteafd_fp8moe.so"))?;
        Ok(Module { class, fixture, library })
    }).collect()
}

fn official(cards: usize, sparks: usize) -> Result<(tempfile::TempDir, Ling33Config, Fp8Bank, Vec<Module>)> {
    let dir = tempfile::tempdir()?;
    let programs = testing::write_official_planner_inputs(dir.path());
    let view = CheckpointView::select(dir.path(), cuteafd_loader_placement::plan::checkpoint::CoreView::Original)?;
    let catalog = cuteafd_loader_ling33::families::ling33::catalog::Catalog::open(&view)?;
    let modules = install(programs.parent().context("programs")?, &catalog.cfg, cards)?;
    let bank = Fp8Bank::open(&view, &catalog, &programs, cards, sparks, 2752)?;
    Ok((dir, catalog.cfg, bank, modules))
}

/// The bytes that a card's experts bind are those of the plan, whichever activation they have, and one byte less is refused.
/// Layers of both activations are refused by name, before anything is loaded.
#[test]
fn cards_bind_what_the_plan_counted_for_one_activation() -> Result<()> {
    for cards in [1, 2] {
        let (_dir, cfg, bank, _modules) = official(cards, 0)?;
        let devices = (0..cards as i32).collect::<Vec<_>>();
        for (layers, class) in [(&[4, 5][..], ActivationClass::Unclamped), (&[63], ActivationClass::Unclamped), (&[64, 71], ActivationClass::Clamp10)] {
            let regions = layers.iter().map(|&layer| bank.regions(layer, cards, 0)).collect::<Result<Vec<_>>>()?;
            let bytes = Fp8Bank::arena(0, &regions)?.bytes() + bank.card_workspace(&[class])?.iter().sum::<u64>() as usize;
            let checked = check(&cfg, &bank, layers, &devices, &vec![bytes; cards])?.context("nothing was checked")?;
            assert!(checked.layers == layers && checked.package.ends_with(format!("fp8-{}/tp{cards}", class.fp8_family())), "{checked:?}");
            let error = check(&cfg, &bank, layers, &devices, &vec![bytes - 1; cards]).expect_err("a budget that is too small").to_string();
            assert!(error.contains("on card 0, and the plan has"), "{error}");
        }
        let error = check(&cfg, &bank, &[63, 64], &devices, &vec![usize::MAX; cards]).expect_err("two activations").to_string();
        assert!(error.contains("both activations") && error.contains("--rtx-expert-layers"), "{error}");
        assert!(check(&cfg, &bank, &[], &devices, &vec![0; cards])?.is_none());
        // A build whose programs take more than their manifest says.
        let mut other = bank.clone();
        other.rows = 4096;
        std::fs::write(bank.card_package(ActivationClass::Unclamped)?.with_file_name("manifest.json"), json!({"layouts": {format!("tp{cards}"): {
            "abi_version": FP8_MOE_ABI, "weights": "fp8", "projection": "bf16", "activation": "silu_fp32_once", "swiglu_limit": 0.0, "swiglu_alpha": 1.0,
            "swiglu_beta": 0.0, "capacities": [{"capacity": 4096, "scratch_bytes": 4096}]}}}).to_string())?;
        let error = check(&cfg, &other, &[4], &devices, &vec![usize::MAX; cards]).expect_err("another workspace").to_string();
        assert!(error.contains("binds a workspace of"), "{error}");
    }
    Ok(())
}
