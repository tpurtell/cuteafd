//! Configuration, KV admission byte math and Spark rank-sum gates, from the
//! published `config.json` (`fixtures/config.json`, sha256 890f1f22..., the
//! digest `cuteafd-mc.json` pins for the original view at 09ff8d43).
use super::config::Ernie55FlashConfig;
use super::fit::LayerExperts;
#[cfg(test)]
use cuteafd_core::{DsparkRingKvLayout, KvFormatSet, KvPrecision, MlaKvFormat, MlaKvLayout, PhysicalKvLayout};
#[cfg(test)]
use super::config::LayerAttention;
#[cfg(test)]
use super::fit::{spark_shard, EXPERT_BLOCK, MAX_SPARKS};
#[cfg(test)]
use super::kv::{hca_page_bytes, KvAdmission, KvFormats, SLOT_CAPACITY, UNIT_TOKENS};

const POOL_2M: u64 = 2 << 20;

pub fn published() -> serde_json::Value {
    serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json")).unwrap()
}

fn cfg() -> Ernie55FlashConfig { Ernie55FlashConfig::from_hf(&published()).unwrap() }

#[test]
fn published_config_parses_the_hybrid_schedule() {
    let cfg = cfg();
    assert!(Ernie55FlashConfig::detect(&published()));
    assert_eq!((cfg.layers, cfg.hidden, cfg.vocab), (43, 4096, 201_216));
    assert_eq!(cfg.mla_layers(), [7, 14, 21, 28, 35, 42]);
    assert_eq!(cfg.hca_layers().len(), 37);
    assert_eq!(cfg.attention[0], LayerAttention::Hca);
    assert_eq!(cfg.routed_layers(), (1..43).collect::<Vec<_>>());
    assert_eq!((cfg.dspark_taps.as_slice(), cfg.dspark_block, cfg.dspark_markov_rank), ([40, 41, 42].as_slice(), 7, 256));
    assert_eq!((cfg.experts, cfg.topk, cfg.latent, cfg.moe_intermediate), (512, 10, 2048, 2048));
    assert_eq!(cfg.expert_geometry(), cuteafd_core::ExpertGeometry::ERNIE55_FLASH);
    assert_eq!(cfg.expert_geometry().activation, cuteafd_core::ExpertActivation::Situ4_25);
    // MLA layers alternate owners on a pair: 7/21/35 on GPU0, 14/28/42 on GPU1.
    assert_eq!(cfg.mla_layers().iter().map(|&l| cfg.mla_owner(l, 2).unwrap()).collect::<Vec<_>>(), [0, 1, 0, 1, 0, 1]);
    assert_eq!(cfg.mla_owner(8, 2), None);
}

#[test]
fn config_refuses_what_the_runtime_cannot_run() {
    for (key, value) in [("model_type", serde_json::json!("deepseek_v4")), ("tie_word_embeddings", serde_json::json!(true)),
        ("hidden_act", serde_json::json!("silu")), ("multimax", serde_json::json!("none")), ("hc_mult", serde_json::json!(2)),
        ("hybrid_mla_kv_lora_rank", serde_json::json!(256)), ("num_nextn_predict_layers", serde_json::json!(1))] {
        let mut config = published();
        config[key] = value;
        assert!(Ernie55FlashConfig::from_hf(&config).is_err(), "{key}");
    }
    let mut config = published();
    config["compress_ratios"][3] = serde_json::json!(4);
    assert!(Ernie55FlashConfig::from_hf(&config).unwrap_err().to_string().contains("layer 3"));
}

#[test]
fn kv_formats_resolve_mla_and_refuse_a_bf16_drafter_ring() {
    assert_eq!(KvFormats::resolve(&KvFormatSet::default()), Ok(KvFormats::DEFAULT));
    assert_eq!(KvFormats::DEFAULT, KvFormats { mla: MlaKvLayout::I8, draft: DsparkRingKvLayout::Fp8 });
    let bf16_mla = KvFormatSet { mla: Some(MlaKvFormat::content(KvPrecision::Bf16)), ..Default::default() };
    assert_eq!(KvFormats::resolve(&bf16_mla).unwrap().mla, MlaKvLayout::Bf16);
    // v41_dspark_attention reads FP8 rings only.
    let bf16_draft = KvFormatSet { draft: Some(KvPrecision::Bf16), ..Default::default() };
    let error = KvFormats::resolve(&bf16_draft).unwrap_err().to_string();
    assert!(error.contains("dSpark ring") && error.contains("supported: fp8"), "{error}");
    assert_eq!(KvFormats::resolve_with_native(&bf16_draft, true).unwrap().draft, DsparkRingKvLayout::Bf16);
    for &layout in MlaKvLayout::ALL {
        let set = KvFormatSet { mla: Some(layout.format()), ..Default::default() };
        assert_eq!(KvFormats::resolve(&set).unwrap().mla, layout);
    }
    assert!(KvFormats::resolve(&KvFormatSet { draft: Some(KvPrecision::I8), ..Default::default() }).is_err());
}

#[test]
fn kv_admission_terms_match_the_rfc() {
    let cfg = cfg();
    // Records: MLA 656 / 1152 B, indexer 132 B, HCA 1,728 B per 256-token page (6.75 B/token/layer).
    assert_eq!((MlaKvLayout::Fp8.record_bytes(), MlaKvLayout::Bf16.record_bytes()), (656, 1152));
    assert_eq!(super::kv::INDEXER_KEY_BYTES, 132);
    assert_eq!(super::kv::HCA_RECORD_BYTES, 584);
    assert_eq!(hca_page_bytes(128), 1_728);
    assert_eq!(hca_page_bytes(128) as f64 / 256.0, 6.75);
    assert_eq!(DsparkRingKvLayout::Fp8.record_bytes(), 528);
    assert_eq!(UNIT_TOKENS, 256);
    assert_eq!(SLOT_CAPACITY, 64);

    // One GPU owns all six MLA layers: 6 x 804 + 37 x 6.75 = 5,073.75 B/token.
    let one = KvAdmission::new(&cfg, 0, 1, true, KvFormats::DEFAULT);
    assert_eq!((one.owned_mla_layers, one.hca_layers, one.dspark_stages), (6, 37, 3));
    assert_eq!(one.unit_bytes(), 6 * 804 * 256 + 37 * 1_728);
    assert_eq!(one.unit_bytes() as f64 / 256.0, 5_073.75);
    assert_eq!(one.pool_bytes(POOL_2M), 10_640_424_960); // 9.91 GiB
    assert_eq!(one.mla_bytes(POOL_2M) + one.indexer_bytes(POOL_2M), 10_116_661_248);
    assert_eq!(one.hca_bytes(POOL_2M), 523_763_712);

    // A pair owns three MLA layers each and replicates HCA: 5.199 GiB per GPU at 2M.
    for gpu in 0..2 {
        let pair = KvAdmission::new(&cfg, gpu, 2, true, KvFormats::DEFAULT);
        assert_eq!((pair.owned_mla_layers, pair.hca_layers), (3, 37));
        assert_eq!(pair.pool_bytes(POOL_2M), 5_582_094_336);
        assert_eq!(pair.hca_bytes(POOL_2M), one.hca_bytes(POOL_2M));
    }

    // Per-slot state, charged for every admitted slot (64), not the C16 default.
    assert_eq!(one.swa_ring_bytes(), 37 * 128 * 584); // 2.638 MiB
    assert_eq!(one.swa_ring_bytes(), 2_765_824);
    assert_eq!(one.pending_bytes(), 37 << 20); // 2 x 256 x 512 x FP32 = 1 MiB per HCA layer
    assert_eq!(one.dspark_ring_bytes(), 3 * 128 * 528);
    assert_eq!(SLOT_CAPACITY * one.slot_bytes(), 2_673_016_832); // 2.49 GiB
    assert_eq!(KvAdmission::new(&cfg, 0, 1, false, KvFormats::DEFAULT).dspark_ring_bytes(), 0);

    // Explicit FP8 and BF16 MLA records change only the MLA term.
    let fp8 = KvAdmission::new(&cfg, 0, 1, true, KvFormats { mla: MlaKvLayout::Fp8, ..KvFormats::DEFAULT });
    assert_eq!(one.mla_bytes(POOL_2M) - fp8.mla_bytes(POOL_2M), 6 * 16 * POOL_2M);
    assert_eq!(one.hca_bytes(POOL_2M), fp8.hca_bytes(POOL_2M));
    assert_eq!(one.dspark_ring_bytes(), fp8.dspark_ring_bytes());
    let bf16 = KvAdmission::new(&cfg, 0, 1, true, KvFormats { mla: MlaKvLayout::Bf16, ..KvFormats::DEFAULT });
    assert_eq!(bf16.mla_bytes(POOL_2M) - one.mla_bytes(POOL_2M), 6 * (1152 - 672) * POOL_2M);
    assert_eq!(bf16.hca_bytes(POOL_2M), one.hca_bytes(POOL_2M));
    assert_eq!(one.pool_tokens_in(one.pool_bytes(POOL_2M)), POOL_2M);
}

/// One layer's routed bytes from the published geometry: three K4 MUL1 2048x2048
/// projections per expert, a 2 MiB trellis each plus F16 `suh`/`svh` vectors.
fn layer_experts(cfg: &Ernie55FlashConfig, bits: u64) -> LayerExperts {
    let (latent, inter, experts) = (cfg.latent as u64, cfg.moe_intermediate as u64, cfg.experts as u64);
    let trellis = latent * inter * bits / 8;
    LayerExperts {
        // w1/w3 trellis + svh (intermediate outputs), w2 trellis + suh (intermediate inputs).
        sliced: experts * (3 * trellis + 3 * 2 * inter),
        // w1/w3 suh and w2 svh (latent side).
        replicated: experts * 3 * 2 * latent,
    }
}

#[test]
fn spark_rank_sums_cover_every_block_once_for_two_to_eight_sparks() {
    let cfg = cfg();
    let layer = layer_experts(&cfg, 4);
    // 3.0117 GiB per layer; with the host-side 4-byte mul1 markers, 42 layers are the
    // published 135,820,210,176 header bytes.
    assert_eq!(layer.whole(), 3_233_808_384);
    assert_eq!(layer.whole() * 42 + 42 * 512 * 3 * 4, 135_820_210_176);
    let blocks = cfg.moe_intermediate / EXPERT_BLOCK;
    assert_eq!(blocks, 16);
    for world in 2..=MAX_SPARKS {
        let mut rank_totals = vec![0u64; world];
        for routed in cfg.routed_layers() {
            let mut coverage = vec![0u8; blocks];
            let mut sum = 0u64;
            for (rank, total) in rank_totals.iter_mut().enumerate() {
                let shard = spark_shard(&cfg, routed, world, rank).unwrap();
                assert_eq!(shard.first % EXPERT_BLOCK, 0);
                assert_eq!(shard.width % EXPERT_BLOCK, 0);
                coverage[shard.first / EXPERT_BLOCK..(shard.first + shard.width) / EXPERT_BLOCK]
                    .iter_mut().for_each(|n| *n += 1);
                let bytes = layer.rank_bytes(shard.width, cfg.moe_intermediate).unwrap();
                sum += bytes;
                *total += bytes;
            }
            assert!(coverage.iter().all(|&n| n == 1), "TP{world} layer {routed}: {coverage:?}");
            // Rank sum: the sliced bytes exactly once, the latent-side vectors on every rank.
            assert_eq!(sum, layer.sliced + world as u64 * layer.replicated, "TP{world} layer {routed}");
        }
        // Layer rotation balances uneven worlds to within one block of one layer.
        let (widest, narrowest) = (*rank_totals.iter().max().unwrap(), *rank_totals.iter().min().unwrap());
        let block = layer.rank_bytes(EXPERT_BLOCK, cfg.moe_intermediate).unwrap() - layer.replicated;
        assert!(widest - narrowest <= block, "TP{world}: {rank_totals:?}");
        assert_eq!(rank_totals.iter().sum::<u64>(), 42 * (layer.sliced + world as u64 * layer.replicated));
    }
    // Two Sparks hold 63.37 GiB each when no layer is onboarded.
    let two = (0..2).map(|rank| cfg.routed_layers().iter().map(|&l|
        layer.rank_bytes(spark_shard(&cfg, l, 2, rank).unwrap().width, 2048).unwrap()).sum::<u64>()).collect::<Vec<_>>();
    assert_eq!(two, [68_042_096_640; 2]);
    assert!(spark_shard(&cfg, 1, 17, 0).is_err(), "17 ranks cannot own whole blocks of 16");
}


#[test]
fn draft_stage_arena_refuses_nondivisible_rank_geometry() -> anyhow::Result<()> {
    let valid = cfg();
    assert!(super::fit::draft_stage_arena(&valid, 1, 2).is_ok());
    for bad in [
        Ernie55FlashConfig { heads: valid.heads + 1, ..valid.clone() },
        Ernie55FlashConfig { o_groups: valid.o_groups + 1, ..valid.clone() },
        Ernie55FlashConfig { moe_intermediate: valid.moe_intermediate + 1, shared_experts: 1, ..valid.clone() },
    ] {
        assert!(super::fit::draft_stage_arena(&bad, 1, 2).is_err());
    }
    Ok(())
}

#[test]
fn draft_wave_admission_matches_sixteen_member_capacity() -> anyhow::Result<()> {
    use cuteafd_ffi::ernie55_flash::{dspark::{MEMBERS, WIDTH}, draft_head::HeadShard};
    let valid = cfg();
    assert_eq!(MEMBERS, 16);
    assert_eq!(super::fit::DRAFT_EXPERT_ROWS, MEMBERS * WIDTH);
    assert!(super::fit::DRAFT_EXPERT_ROWS <= super::fit::DRAFT_TAP_ROWS);
    assert_eq!(super::fit::WAVE_INPUT_BYTES, MEMBERS * WIDTH * 8 + MEMBERS * 12 + MEMBERS * 4);
    assert_eq!(super::fit::wave_pinned(0), super::fit::WAVE_INPUT_BYTES + MEMBERS * (WIDTH + 1) * 4 + MEMBERS * WIDTH * 4);
    assert_eq!(super::fit::wave_pinned(1), super::fit::WAVE_INPUT_BYTES);
    for ranks in [1usize, 2] {
        for rank in 0..ranks {
            let stages = super::fit::draft_stage_arena(&valid, rank, ranks)?;
            assert_eq!(stages.view("wave").unwrap().bytes(), super::fit::WAVE_INPUT_BYTES);
            assert_eq!(stages.view("query").unwrap().bytes(), super::fit::DRAFT_EXPERT_ROWS * (64 / ranks) * 512 * 2);
            let head = super::fit::proposal_arena(rank, ranks)?;
            let shard = HeadShard::new(rank, ranks)?;
            assert_eq!(head.view("logits").unwrap().bytes(), shard.logits());
            assert_eq!(head.view("ids").unwrap().bytes(), shard.ids());
            assert_eq!(head.view("choices").unwrap().bytes(), shard.choices());
        }
    }
    Ok(())
}
