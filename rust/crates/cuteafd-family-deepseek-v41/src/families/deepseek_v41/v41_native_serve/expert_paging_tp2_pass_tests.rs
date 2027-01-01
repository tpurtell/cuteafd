//! Whole V4.1 target passes over split layers on two RTX, on the CPU fixture (#1756): `LaneFfn` itself decides for every layer
//! who computes what. The fixture's router sends every row of every layer to the experts 0, 1, 10, 11, 300 and 301.
//! `expert_paging_tp2_tests` follows what the cards then add up.
use super::{
    expert_paging_tp2_tests::{on_cards, Rig, Start, STATIC},
    exl3_start_tests::engram_snapshot,
    prefix::{layout, Arenas, V41Cache},
    speculative::{anchor_fallback_tests::FailingChain, DraftRuntime},
};
use crate::{
    families::deepseek_v41::{
        v41_backbone_cache::{CacheLease, CachePlacement, BackboneCache},
        v41_backbone_execution::{CacheProducerWeights, DistributedExecution, PlacedProducerWaves},
        v41_backbone_lane::{BackboneLane, BackboneLaneWeights},
        v41_core_matrix::Step,
        v41_engram::placement::{PlacedEngram, PlacedEngramWeights},
        v41_index_lane::{IndexLane, IndexLaneWeights},
        v41_requests::{RequestTokens, Requests},
        v41_target_embedding::TargetEmbeddingWave,
        v41_target_head::{distributed_target::DistributedTargetHead, TargetHeadWeights},
        v41_target_pass::{DistributedTargetPass, TargetTapWave},
        v41_tensors::{self, NativeRtxTensors, VocabularyShard},
    },
    shared::memory::device::Device,
};
use anyhow::{Context, Result};
use cuteafd_core::expert_cache::ExpertSwapBoundary;
use cuteafd_engine::prefix::PrefixConfig;
use cuteafd_ffi::CuteafdDeviceBuffer;
use cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::Fp8Head;
use cuteafd_loader_placement::read_official_v41_catalog;
use cuteafd_transport::ExpertV2SourceKind::{self, Decode, MtpVerify};
use std::{cell::RefCell, time::{Duration, Instant}};

/// GPU 0 owns the layers below it, and GPU 1 the others.
const BOUNDARY: usize = 20;
/// One split layer of each card.
const SPLIT: [usize; 2] = [1, 30];
const SHAPE: Start = Start { split: SPLIT, pass: true, ..STATIC };

struct Pass<'t, 'r, 'w, 'a> {
    rig: &'t mut Rig<'r, 'a>,
    requests: Requests<'a>,
    pass: DistributedTargetPass<'w, 'a>,
    lease: CacheLease,
}

/// What a pass sent to the Sparks: per layer, one mask per row with a bit for every route that they compute.
type Sent = Vec<(usize, Option<Vec<u32>>)>;

impl Pass<'_, '_, '_, '_> {
    /// Runs one pass over `tokens`, keeps the first `keep` of them, and says where it began and what it sent.
    fn step(&mut self, tokens: &[u32], keep: u32, kind: ExpertV2SourceKind) -> Result<(u64, Sent)> {
        let mut batch = self.requests.prepare(&[RequestTokens { lease: self.lease, tokens, image_mask: None, kind }])?;
        let positions = batch.cache()?.positions().to_vec();
        assert!(positions.windows(2).all(|pair| pair[1] == pair[0] + 1) && positions.len() == tokens.len(), "{positions:?}");
        let selected = (0..tokens.len()).collect::<Vec<_>>();
        self.rig.fixture.forget_peer_operations(self.rig.library)?;
        // SAFETY: the pass, the requests and the experts are this test's alone, and outlive the finished pass.
        let done = self.rig.runtime.block_on(async { unsafe {
            let requests = RefCell::new(&mut self.requests);
            self.pass.execute(&requests, &mut batch, &mut self.rig.lane, 0, &selected, None, None, true, Step::Decode).await
        } });
        if done.is_err() { self.pass.discard(&mut batch)?; }
        done?;
        assert_eq!(self.pass.greedy_output(&batch)?.len(), tokens.len());
        // The fixture does not hold a stream for the mock Sparks, so the pass can be back before they have noted its last waves.
        let (started, mut waves) = (Instant::now(), self.rig.lane.get().mock_take_captured());
        while waves.len() < 39 && started.elapsed() < Duration::from_secs(30) {
            std::thread::yield_now();
            waves.extend(self.rig.lane.get().mock_take_captured());
        }
        self.pass.enqueue_cache_commit(&self.requests, &batch, &[keep])?;
        while !self.pass.poll_cache_commit()? { std::thread::yield_now(); }
        self.pass.commit(&mut self.requests, &mut batch, &[keep])?;
        Ok((positions[0], waves.into_iter().map(|wave| (wave.header.layer_id as usize, wave.route_masks)).collect()))
    }

    /// The route ids that the last split of each owner left for the cards.
    fn left_for_cards(&self, rows: usize) -> Result<[Vec<u32>; 2]> {
        let [a, b] = self.rig.split_ids.map(|ids| -> Result<Vec<u32>> {
            let mut bytes = vec![0; rows * 24];
            self.rig.library.copy_d2h_quiescent(&mut bytes, CuteafdDeviceBuffer { bytes: rows * 24, ..ids })?;
            Ok(bytes.chunks_exact(4).map(|id| u32::from_le_bytes(id.try_into().unwrap())).collect())
        });
        Ok([a?, b?])
    }
}

/// Layer 0 lies on the cards as a whole. Of layer 1 they hold the experts 0 to 11, and of layer 30 the experts 10 to 21.
fn wanted(rows: usize) -> Sent {
    (1..40).map(|layer| (layer, match layer {
        1 => Some(vec![0b11_0000; rows]),
        30 => Some(vec![0b11_0011; rows]),
        _ => None,
    })).collect()
}

fn on_pass(start: Start, test: impl FnOnce(&mut Pass<'_, '_, '_, '_>) -> Result<()> + Send) -> Result<()> {
    on_cards(start, |rig| {
        let _mode = v41_tensors::head_mode_for_test(Fp8Head::All);
        let (lib, rows, staging) = (rig.library, start.rows, 16 << 20);
        let devices = [0, 1].map(|id| Device { library: lib, id });
        let home = engram_snapshot()?;
        let catalog = &read_official_v41_catalog(home.path())?;
        let map = CachePlacement::new(std::array::from_fn(|layer| usize::from(layer >= BOUNDARY)))?;
        let recorder = crate::shared::experts::rtx::dense::Recorder::start(true)?;
        let backbone = BackboneLaneWeights::load_distributed(lib, catalog, map, BackboneLaneWeights::distributed_device_bytes(lib, catalog, map)?, staging)?;
        let producers = CacheProducerWeights::load_in_with_programs(lib, catalog, staging, Some(map), None, None)?;
        let index = IndexLaneWeights::load_in_with_programs(lib, catalog, staging, Some(map), None, None)?;
        let engram = PlacedEngramWeights::load_in(lib, catalog, map, staging, None)?;
        let names = ["embed.weight".to_string()];
        let table = devices[0].own(|| NativeRtxTensors::load_in(lib, catalog, &names, NativeRtxTensors::plan(catalog, &names)?, staging, None))?;
        let shard = |card: usize, tokens: std::ops::Range<usize>| devices[card].own(|| VocabularyShard::load(lib, catalog, tokens, 1 << 30, staging));
        let vocabulary = [shard(0, 0..64640)?, shard(1, 64640..129280)?];
        let norm = devices[1].own(|| TargetHeadWeights::load(lib, catalog, TargetHeadWeights::device_bytes(catalog)?, staging))?;
        drop(recorder);
        let lane = |card: usize| BackboneLane::new_on_device(&backbone, rows as u32, BackboneLane::placed_lane_bytes(&backbone, rows as u32, card, false)?, card);
        let index_lane = |card: usize| -> Result<_> {
            Ok(Some(IndexLane::new_on_device(&index, rows as u32, IndexLane::workspace_bytes_for(&index, rows as u32, Some(card as i32))?.iter().sum(), card)?))
        };
        let mut pass = DistributedTargetPass::new(
            map,
            devices[0].own(|| TargetEmbeddingWave::new(lib, &table, rows, TargetEmbeddingWave::device_bytes(rows)?))?,
            [lane(0)?, lane(1)?],
            [index_lane(0)?, index_lane(1)?],
            DistributedExecution::new(&producers, rows as u32, PlacedProducerWaves::device_bytes_for(&producers, map, rows as u32)?)?,
            PlacedEngram::new(&engram, rows, PlacedEngram::device_bytes(&engram, rows)?)?,
            Some(DistributedTargetHead::new(devices, &norm, [&vocabulary[0], &vocabulary[1]], rows, DistributedTargetHead::device_bytes(rows, 64640)?)?),
            devices[1].own(|| TargetTapWave::new(lib, rows, TargetTapWave::device_bytes(rows)?))?,
            Duration::from_secs(120),
        )?;
        pass.bind_test_hops()?;
        let tokens = cuteafd_loader_io::EngramTokenMap::from_file(&home.path().join("tokenizer.json"))?;
        // SAFETY: the pipeline lives inside `requests`, which drops before the library, and the snapshot does not change.
        let pipeline = unsafe { cuteafd_loader_placement::EngramPipeline::new(lib, catalog, tokens,
            cuteafd_loader_placement::EngramStagingShape::new(rows, 2, 1)?,
            cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0))? };
        let pages = [4, 4, 4, 8];
        let mut requests = Requests::new_distributed(lib, pipeline, 4, pages, map, BackboneCache::distributed_device_bytes(map, 4, pages)?)?;
        requests.use_engine_pages()?;
        let mut prefixes = V41Cache::new(Arenas::empty(), PrefixConfig { entries: 0, mark_slots: 0, keep_logits: true, min_tokens: 1 }, None, layout(4, false))?;
        let lease = requests.admit(0, 1)?;
        anyhow::ensure!(prefixes.extend(&mut requests, None::<&mut DraftRuntime<'_, '_, FailingChain>>, lease, 512)?, "no pages");
        let mut pass = Pass { rig, requests, pass, lease };
        let result = test(&mut pass);
        let released = pass.requests.release_if_present(lease);
        result.and(released.map(|_| ()))
    })
}

#[test]
fn verify_and_plain_passes_split_the_same_layers_and_go_on_after_rejected_drafts() -> Result<()> {
    on_pass(SHAPE, |pass| {
        let mut at = 0;
        for kept in [1, 2, 3, 4, 1] {
            // Three drafts behind the last token, of which `kept - 1` stay, and then a plain step.
            for (tokens, kept, kind) in [(&[7, 8, 9, 10][..], kept, MtpVerify), (&[11][..], 1, Decode)] {
                let what = format!("{kept} of {} rows stay, from position {at}", tokens.len());
                let (from, sent) = pass.step(tokens, kept, kind).with_context(|| what.clone())?;
                assert_eq!(from, at, "{what}: the pass begins behind the kept rows");
                assert_eq!(sent, wanted(tokens.len()), "{what}");
                // The rest is for the cards: of layer 1 in the buffer of GPU 0, which owns it, and of layer 30 in that of GPU 1.
                let none = u32::MAX;
                let left = [[0, 1, 10, 11, none, none], [none, none, 10, 11, none, none]].map(|row| row.repeat(tokens.len()));
                assert_eq!(pass.left_for_cards(tokens.len())?, left, "{what}");
                at += u64::from(kept);
            }
        }
        Ok(())
    })
}

/// A two-card pass has to hold its expert map from its first split layer to its last one, as `a_target_pass_splits_its_partial_layers...`
/// shows for one card.
#[test]
#[ignore = "waits for #1750 part 2: a two-card pass does not begin an online step yet"]
fn every_pass_with_swaps_is_one_step_on_both_cards() -> Result<()> {
    on_pass(Start { boundary: ExpertSwapBoundary::On, ..SHAPE }, |pass| {
        for round in 1..=12 {
            pass.step(&[7, 8, 9], 1, MtpVerify).with_context(|| format!("pass {round}"))?;
            assert_eq!(pass.rig.lane.get().partial_map_state(true)?.context("no map")?.steps, round);
        }
        Ok(())
    })
}
