use super::*;
use cuteafd_loader_placement::{plan::testing::glm5_flash_config, plan::testing::mimo_pro_config};
use serde_json::json;

#[cfg(test)]
mod fixed_record_tests {
    /// Every fixed-format family's record sizes derive from its layout and keep today's bytes;
    /// the GLM families' FP8 default keeps its records.
    #[test]
    fn fixed_family_records_keep_their_bytes() {
        use cuteafd_loader_inkling2::families::inkling2::execution::RING_LAYOUT;
        let glm = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_config()).unwrap();
        assert_eq!((glm.kv_cache, glm.record_bytes(0)), (cuteafd_core::MlaKvLayout::Fp8, 656));
        assert_eq!(cuteafd_loader_glm5::placement::families::glm5::record_page_bytes(&glm), 64 * 656);
        let glmf = cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_flash_config(45)).unwrap();
        assert_eq!((glmf.kv_cache, glmf.record_bytes()), (cuteafd_core::MlaKvLayout::Fp8, 528));
        assert_eq!(cuteafd_loader_glm5_flash::serving_capacity::glm_flash_mla_unit_pieces(&glmf, cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys,
            cuteafd_loader_placement::placement::AttentionPlacement::Heads)[0], ("records", 256 * 528));
        // Inkling 2 Small/Mini local rings: BF16 K and V of 8 heads x 128 dims.
        assert_eq!(RING_LAYOUT.record_bytes(8, 128), 4096);
        assert_eq!(RING_LAYOUT.record_bytes(4, 128), 2048);
    }

    /// GLM 5.3, Mistral Large 4 and GLM 5.3 Flash pools charge the launch's latent records
    /// (`MLA_KV_CACHE`): the K1 integer records at their frozen sizes on RoPE and NoPE layers,
    /// the DSA index records unchanged.
    #[test]
    fn glm_family_pools_charge_the_launch_records() {
        use cuteafd_core::MlaKvLayout::{self, *};
        use cuteafd_loader_placement::placement::AttentionPlacement;
        let layouts: [(MlaKvLayout, u64, u64); 6] = [(Fp8, 656, 528), (Bf16, 1152, 1024), (I8, 672, 544),
            (I8RopeI8, 608, 544), (I4, 416, 288), (I4RopeI8, 352, 288)];
        // GLM 5.3: every layer RoPE, 21 full indexers (132-byte keys).
        let glm = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_config()).unwrap();
        let indexers = glm.indexers.iter().filter(|&&kind| kind == cuteafd_loader_glm5::families::glm5::GlmIndexer::Full).count() as u64;
        for (layout, rope, _) in layouts {
            let cfg = glm.clone().with_kv_cache(layout);
            assert_eq!(cfg.record_bytes(0) as u64, rope, "{layout}");
            let geometry = cuteafd_loader_glm5::serving_capacity::glm_cache_geometry(&cfg, cfg.layers, 1).unwrap();
            assert_eq!(geometry.ranks[0].persistent_unit_bytes, 64 * (cfg.layers as u64 * rope + indexers * 132), "{layout}");
            assert_eq!(cuteafd_loader_glm5::placement::families::glm5::record_page_bytes(&cfg), 64 * rope, "{layout}");
        }
        // Mistral Large 4: RoPE and NoPE latent owners each store their own record; shared readers none.
        let ml4 = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::mistral_large4_config()).unwrap();
        let ml4_cfg = ml4.variant.ml4().unwrap().clone();
        let owners = |rope: bool| ml4_cfg.kv_owners().filter(|&layer| ml4_cfg.rope[layer] == rope).count() as u64;
        let (rope_owners, nope_owners) = (owners(true), owners(false));
        assert!(rope_owners > 0 && nope_owners > 0);
        let ml4_indexers = ml4_cfg.indexers.iter().filter(|&&kind| kind == cuteafd_loader_glm5::families::mistral_large4::Ml4Indexer::Full).count() as u64;
        for (layout, rope, nope) in layouts {
            let cfg = ml4.clone().with_kv_cache(layout);
            let geometry = cuteafd_loader_glm5::serving_capacity::mistral_large4_cache_geometry(&ml4_cfg, cfg.kv_cache, 2).unwrap();
            assert_eq!(geometry.ranks.len(), 2);
            assert_eq!(geometry.ranks[1].persistent_unit_bytes,
                64 * (rope_owners * rope + nope_owners * nope + ml4_indexers * 132), "{layout}");
            let first_rope = (0..cfg.layers).find(|&l| cfg.rope(l)).unwrap();
            let first_nope = (0..cfg.layers).find(|&l| !cfg.rope(l)).unwrap();
            assert_eq!((cfg.record_bytes(first_rope) as u64, cfg.record_bytes(first_nope) as u64), (rope, nope), "{layout}");
        }
        // GLM 5.3 Flash: NoPE records only; a RoPE storage choice names a key the records lack.
        let glmf = cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_flash_config(45)).unwrap();
        for (layout, _, nope) in layouts {
            let Ok(cfg) = glmf.clone().with_kv_cache(layout) else {
                assert!(matches!(layout, I8RopeI8 | I4RopeI8), "{layout}");
                continue;
            };
            assert_eq!(cfg.record_bytes() as u64, nope, "{layout}");
            for (attention, half) in [(AttentionPlacement::Heads, 1), (AttentionPlacement::Context, 2)] {
                assert_eq!(cuteafd_loader_glm5_flash::serving_capacity::glm_flash_mla_unit_pieces(&cfg, cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact, attention)[0],
                    ("records", 256 * nope / half), "{layout}");
            }
            let base = cuteafd_loader_glm5_flash::serving_capacity::glm_flash_rank_cache_geometry(&glmf, glmf.layers, 1, cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys, 4).unwrap();
            let geometry = cuteafd_loader_glm5_flash::serving_capacity::glm_flash_rank_cache_geometry(&cfg, cfg.layers, 1, cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys, 4).unwrap();
            let mla = cfg.attention.iter().filter(|&&a| a == cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextAttention::Mla).count() as u64;
            assert_eq!(geometry.ranks[0].persistent_unit_bytes + 256 * 528 * mla,
                base.ranks[0].persistent_unit_bytes + 256 * nope * mla, "{layout}");
            assert_eq!(geometry.ranks[0].retained_mark_bytes, base.ranks[0].retained_mark_bytes, "{layout}");
        }
    }

    /// #419 BMS pages (`i4m`, `i4m:i8`): every 64 records end in four 272 B headers, in GLM 5.3's
    /// and ML4's 64-row pages and in each of the four 64-row pages of a GLM Flash 256-row unit;
    /// Flash's marks gain each MLA layer's 64 BF16 open-page rows (RFC #402 C6), and its GPUs
    /// charge the staging, seal list and launch rows under their named owners.
    #[test]
    fn glm_family_pools_charge_bms_pages_and_flash_marks_their_open_page() {
        use cuteafd_core::MlaKvLayout::{I4m, I4mRopeI8};
        let headers = 4 * 272;
        let glm = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_config()).unwrap();
        let indexers = glm.indexers.iter().filter(|&&kind| kind == cuteafd_loader_glm5::families::glm5::GlmIndexer::Full).count() as u64;
        for (layout, rope) in [(I4m, 416), (I4mRopeI8, 352)] {
            let cfg = glm.clone().with_kv_cache(layout);
            let geometry = cuteafd_loader_glm5::serving_capacity::glm_cache_geometry(&cfg, cfg.layers, 1).unwrap();
            assert_eq!(geometry.ranks[0].persistent_unit_bytes,
                cfg.layers as u64 * (64 * rope + headers) + indexers * 64 * 132, "{layout}");
            assert_eq!(cuteafd_loader_glm5::placement::families::glm5::record_page_bytes(&cfg), 64 * rope + headers);
        }
        let ml4 = cuteafd_loader_glm5::families::glm5::GlmDsaConfig::from_hf(&cuteafd_loader_placement::plan::testing::mistral_large4_config()).unwrap();
        let ml4_cfg = ml4.variant.ml4().unwrap().clone();
        let owners = |rope: bool| ml4_cfg.kv_owners().filter(|&layer| ml4_cfg.rope[layer] == rope).count() as u64;
        let ml4_indexers = ml4_cfg.indexers.iter().filter(|&&kind| kind == cuteafd_loader_glm5::families::mistral_large4::Ml4Indexer::Full).count() as u64;
        let geometry = cuteafd_loader_glm5::serving_capacity::mistral_large4_cache_geometry(&ml4_cfg, I4mRopeI8, 1).unwrap();
        assert_eq!(geometry.ranks[0].persistent_unit_bytes,
            owners(true) * (64 * 352 + headers) + owners(false) * (64 * 288 + headers) + ml4_indexers * 64 * 132);
        let glmf = cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextConfig::from_hf(&cuteafd_loader_placement::plan::testing::glm5_flash_config(45)).unwrap();
        let cfg = glmf.clone().with_kv_cache(I4m).unwrap();
        assert!(glmf.clone().with_kv_cache(I4mRopeI8).is_err(), "Flash records are NoPE");
        assert_eq!(cfg.records_bytes(256) as u64, 4 * (64 * 288 + headers));
        assert_eq!(cuteafd_loader_glm5_flash::serving_capacity::glm_flash_mla_unit_pieces(&cfg, cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Compact,
            cuteafd_loader_placement::placement::AttentionPlacement::Context)[0], ("records", 2 * (64 * 288 + headers) as u64));
        let mla = cfg.attention.iter().filter(|&&a| a == cuteafd_loader_glm5_flash::families::glm5_flash::GlmNextAttention::Mla).count() as u64;
        let plain = cuteafd_loader_glm5_flash::serving_capacity::glm_flash_rank_cache_geometry(&glmf.clone().with_kv_cache(cuteafd_core::MlaKvLayout::I4).unwrap(),
            glmf.layers, 1, cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys, 4).unwrap();
        let bms = cuteafd_loader_glm5_flash::serving_capacity::glm_flash_rank_cache_geometry(&cfg, cfg.layers, 1, cuteafd_loader_placement::serving_capacity::GlmfIndexCache::Keys, 4).unwrap();
        assert_eq!(bms.ranks[0].persistent_unit_bytes, plain.ranks[0].persistent_unit_bytes + mla * 4 * headers as u64);
        assert_eq!(bms.ranks[0].retained_mark_bytes, plain.ranks[0].retained_mark_bytes + mla * 64 * 512 * 2);
        assert_eq!(cuteafd_loader_glm5_flash::serving_capacity::glm_flash_bms_mark_segment(&glmf, mla), 0);
        use cuteafd_loader_placement::placement::bms::BmsCharges;
        assert!(BmsCharges::owners_for(cfg.kv_cache, 0, 8, 128, 4096).unwrap().is_empty());
        let owners = BmsCharges::owners_for(cfg.kv_cache, mla, 8, 64, 3 * 4096).unwrap();
        assert_eq!(owners, [(cuteafd_core::KV_BMS_STAGING_OWNER, 8 * mla * 64 * 512 * 2),
            (cuteafd_core::KV_BMS_SEAL_LIST_OWNER, (8 + 3 * 4096 / 64) * 16),
            (cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER, 3 * 4096 * 512 * 2),
            // The writers' staging-slot tables: one decode step's 64 rows and the launch rows.
            (cuteafd_core::KV_BMS_STAGING_SLOTS_OWNER, (64 + 3 * 4096) * 4)]);
        // The engine allocates from the same charges.
        let charges = BmsCharges::new(mla, 8, 64, 3 * 4096).unwrap();
        assert_eq!(charges.owners().unwrap(), owners);
        assert_eq!((charges.slot_rows, charges.launch.rows, charges.staging.slots, charges.staging.layers),
            ([64, 3 * 4096], 3 * 4096, 8, mla as usize));
        assert_eq!(BmsCharges::new(mla, 8, 64, 0).unwrap().slot_rows, [64, 64],
            "no prefill: one decode step's launch rows");
        assert!(BmsCharges::owners_for(glmf.kv_cache, mla, 8, 64, 4096).unwrap().is_empty());
        assert!(BmsCharges::owners_for(cfg.kv_cache, mla, 8, 128, 4096).is_err(),
            "BMS pages need DECODE_ROWS of at most 64");
    }
}

    #[test]
    fn plan_reports_target_cache_costs_without_inventing_context_or_serving_fit() {
        use cuteafd_loader_placement::plan::testing::write_snapshot;
        use crate::plan::testing::plan;
        use cuteafd_loader_plan::{plan::render, plan::PlanOptions};
        let dir = tempfile::tempdir().unwrap();
        let mut config = mimo_pro_config();
        config["max_position_embeddings"] = json!(1 << 20);
        write_snapshot(dir.path(), &config, &[], Some(8));
        let report = plan(dir.path(), &PlanOptions::default()).unwrap();
        let requirements = report.cache_requirements.as_ref().unwrap();
        assert_eq!(requirements.checkpoint_max_context_tokens, Some(1 << 20));
        assert_eq!(requirements.requested_kv_floor_tokens, Some(2 << 20));
        assert_eq!(
            (requirements.concurrency, requirements.state_slots),
            (16, 16)
        );
        assert!(!requirements.compiled_index_extent_required);
        assert_eq!(requirements.target_only_layouts.len(), 2);
        assert!(requirements.unavailable_layouts.is_empty());
        let text = render(&report);
        assert!(text.contains("partitioned KV heads"));
        assert!(text.contains("storage costs only"));
        assert!(text.contains("runtime admission must also reserve actual weights"));

        let mut flash = glm5_flash_config(4);
        flash["text_config"]["max_position_embeddings"] = json!(1 << 20);
        write_snapshot(dir.path(), &flash, &[], None);
        let indexed = plan(dir.path(), &PlanOptions::default()).unwrap();
        let requirements = indexed.cache_requirements.as_ref().unwrap();
        assert!(requirements.compiled_index_extent_required);
        assert_eq!(requirements.target_only_layouts.len(), 2);
        assert!(requirements.unavailable_layouts.is_empty());
        assert!(
            render(&indexed).contains("serving manifest must provide the compiled index extent")
        );

        config
            .as_object_mut()
            .unwrap()
            .remove("max_position_embeddings");
        write_snapshot(dir.path(), &config, &[], Some(8));
        let absent = plan(dir.path(), &PlanOptions::default())
            .unwrap()
            .cache_requirements
            .unwrap();
        assert_eq!(absent.checkpoint_max_context_tokens, None);
        assert_eq!(absent.requested_kv_floor_tokens, Some(2 << 20));
    }
