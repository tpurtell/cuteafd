use super::*;
use crate::plan::{self, families::lfm3::LFM3, family::RuntimeStatus, Family};
use cuteafd_core::{GqaRowServingLayout, KvPrecision, PhysicalKvLayout};
use std::path::PathBuf;

#[test]
fn physical_records_preserve_independent_full_and_sliding_choices() -> Result<()> {
    for &full in GqaRowServingLayout::ALL {
        assert!(cache::KvFormats::resolve(Some(full.format()), Some(KvPrecision::I4)).is_err());
        for sliding in [KvPrecision::Bf16, KvPrecision::Fp8, KvPrecision::I8] {
            let formats = cache::KvFormats::resolve(Some(full.format()), Some(sliding))?;
            assert_eq!(formats.full, full);
            assert_eq!(
                formats.sliding().format(),
                cuteafd_core::GqaKvFormat::uniform(sliding)
            );
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires the published LiquidAI checkpoint at LFM3_TEST_SNAPSHOT"]
fn published_checkpoint_headers_roles_and_pages() -> Result<()> {
    let snapshot =
        PathBuf::from(std::env::var_os("LFM3_TEST_SNAPSHOT").context("LFM3_TEST_SNAPSHOT")?);
    let mut checkpoint = Checkpoint::open(&snapshot)?;
    checkpoint.quantize_config = None;
    let cfg = Config::parse(&checkpoint)?;
    let weight_map = ModelWeights::open(&cfg, &checkpoint)?;
    assert_eq!(checkpoint.tensors.len(), 502);
    assert_eq!(weight_map.modules.len(), 286);
    let whole = weight_map.rank_weights(&checkpoint, 0, 1)?;
    assert_eq!(whole.arena.payload_bytes(), 1_829_689_408);
    for rank in 0..2 {
        let rank_weights = weight_map.rank_weights(&checkpoint, rank, 2)?;
        let conv = &rank_weights.slices["model.layers.0.conv.in_proj.weight"];
        assert_eq!(conv.len(), 3);
        for (plane, slice) in conv.iter().enumerate() {
            assert_eq!(
                slice.rows,
                2048 * plane + 1024 * rank..2048 * plane + 1024 * (rank + 1)
            );
        }
        for (suffix, bytes) in [("weight", 3840), ("weight_scale", 480)] {
            let name = format!("model.layers.0.feed_forward.w2.{suffix}");
            assert_eq!(
                rank_weights.slices[&name][0].columns,
                rank * bytes / 2..(rank + 1) * bytes / 2
            );
        }
        let scales = "model.layers.0.feed_forward.w3.weight_scale";
        assert_eq!(
            rank_weights.arena.view(scales).unwrap().bytes(),
            3840 * 128 + 8
        );
        assert_eq!(
            rank_weights.sources[scales],
            [
                scales,
                "model.layers.0.feed_forward.w3.weight_scale_2",
                "model.layers.0.feed_forward.w3.input_scale"
            ]
        );
        assert_eq!(
            rank_weights
                .arena
                .view("model.embed_tokens.weight")
                .unwrap()
                .bytes(),
            128_000 * 2048
        );
    }
    let global_freq = cfg.rope_parameters.full_attention.frequencies(128);
    assert_eq!(global_freq.len(), 64);
    assert_eq!(global_freq[31], 1.0 / 1_000_000f32.powf(62.0 / 128.0));
    assert!(global_freq[32..].iter().all(|&v| v == 0.0));
    assert!(cfg.rope_parameters.sliding_attention.frequencies(128)[63] > 0.0);
    assert_eq!(LFM3.runtime(), RuntimeStatus::Planned);

    let model = LFM3.open(&checkpoint)?;
    for (stem, members) in plan::format::group_by_stem(&checkpoint.tensors) {
        let name = &members.values().next().unwrap().meta.name;
        let role = LFM3
            .classify(model.spec(), name)
            .context("unclassified LFM3 tensor")?;
        let mut operand = plan::format::detect(&members)?;
        model
            .accepts(&role, &stem, &mut operand)
            .map_err(anyhow::Error::msg)?;
    }
    let formats = cache::KvFormats::resolve(Some("i8:i4".parse()?), Some(KvPrecision::Bf16))?;
    for ranks in [1, 2] {
        let geometry = cfg.cache_geometry(formats, ranks, 4096)?;
        let record = formats.full.record_bytes(4 / ranks, 128) as u64;
        let bf16 = formats.sliding().record_bytes(4 / ranks, 128) as u64;
        let conv = (13 * 2048 / ranks * 7 * 2) as u64;
        for owner in geometry.ranks {
            assert_eq!(owner.persistent_unit_bytes, 6 * 64 * record);
            assert_eq!(owner.retained_mark_bytes, conv + 5 * 256 * bf16);
            assert_eq!(
                owner.active_state_per_sequence_bytes,
                conv + 5 * (256 + 4096) * bf16
            );
        }
    }

    let opts = plan::PlanOptions {
        lfm3_kv: formats,
        placement: plan::ExpertPlacement::Local,
        ..Default::default()
    };
    let report = plan::plan(&snapshot, &opts)?;
    assert!(report.config_error.is_none(), "{:?}", report.config_error);
    assert!(report.unclassified.is_empty());
    assert!(report
        .components
        .iter()
        .all(|component| component.rejected == 0));
    assert!(!report.wip_launchable());
    assert_eq!(
        report
            .components
            .iter()
            .map(|component| component.tensors)
            .sum::<usize>(),
        502
    );
    let layouts = &report
        .cache_requirements
        .context("missing LFM3 cache report")?
        .target_only_layouts;
    assert_eq!(layouts[0], cfg.cache_geometry(formats, 1, 4096)?);

    let scale = "model.layers.0.feed_forward.w1.input_scale";
    let meta = &mut checkpoint
        .tensors
        .iter_mut()
        .find(|x| x.meta.name == scale)
        .unwrap()
        .meta;
    meta.shape = vec![1, 1];
    let err = ModelWeights::open(&cfg, &checkpoint)
        .err()
        .context("accepted invalid scale")?;
    assert!(err.to_string().contains(scale), "{err}");
    Ok(())
}
