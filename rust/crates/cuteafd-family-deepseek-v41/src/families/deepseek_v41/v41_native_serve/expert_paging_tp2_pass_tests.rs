//! Whole V4.1 target passes over split layers on two RTX, on the CPU fixture (#1756): `LaneFfn` itself decides for every layer
//! who computes what. The fixture's router sends every row of every layer to the experts 0, 1, 10, 11, 300 and 301.
//! `expert_paging_tp2_tests` follows what the cards then add up.
use super::{
    expert_paging_tp2_tests::{on_cards, Rig, Start, STATIC},
    exl3_start_tests::engram_snapshot,
    prefill_target::{PrefillSlots, PrefillTarget},
    prefix::{layout, Arenas, V41Cache},
    scheduler::map_lossless,
    speculative::{anchor_fallback_tests::{guessing_on, FailingChain, OnCard}, DraftRuntime},
    PrefillShape,
};
use crate::{
    families::deepseek_v41::{
        v41_backbone_cache::{CacheLease, CachePlacement, BackboneCache},
        v41_backbone_execution::{CacheProducerWeights, DistributedExecution, PlacedProducerWaves},
        v41_backbone_lane::{BackboneLane, BackboneLaneWeights},
        v41_core_matrix::Step,
        v41_engram::placement::{PlacedEngram, PlacedEngramWeights},
        v41_experts::{coordinator::NativeTp4Wave, dspark::DsparkWeights},
        v41_golden::MapCheck,
        v41_index_lane::{IndexLane, IndexLaneWeights},
        v41_requests::{RequestTokens, Requests},
        v41_target_embedding::TargetEmbeddingWave,
        v41_target_head::{distributed_target::DistributedTargetHead, TargetHeadWeights},
        v41_target_pass::{DistributedTargetPass, TargetTapWave, VerificationTarget},
        v41_tensors::{self, NativeRtxTensors, VocabularyShard},
    },
    shared::{experts::cache::ExpertMapState, memory::device::Device},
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
pub(super) const SHAPE: Start = Start { split: SPLIT, pass: true, ..STATIC };

pub(super) struct Pass<'t, 'r, 'w, 'a> {
    pub(super) rig: &'t mut Rig<'r, 'a>,
    pub(super) requests: Requests<'a>,
    pub(super) pass: DistributedTargetPass<'w, 'a>,
    lease: CacheLease,
    pub(super) prefixes: V41Cache<'a>,
    /// With a drafter: a prefill slot, and drafts of which two of five are right, for the target's next token is always 0.
    drafting: Option<(PrefillSlots<'a, DistributedTargetPass<'w, 'a>>, DraftRuntime<'w, 'a, OnCard<'a>>)>,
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

    fn map(&self) -> Result<ExpertMapState> { self.rig.lane.get().partial_map_state(true)?.context("no map") }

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

fn no_prefixes<'a>() -> Result<V41Cache<'a>> {
    V41Cache::new(Arenas::empty(), PrefixConfig { entries: 0, mark_slots: 0, keep_logits: true, min_tokens: 1 }, None, layout(4, false))
}

/// `test` gets a request with room for 512 tokens.
pub(super) fn on_pass(start: Start, drafter: bool, test: impl FnOnce(&mut Pass<'_, '_, '_, '_>) -> Result<()> + Send) -> Result<()> {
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
        let drafter = drafter.then(|| devices[1].run(|| DsparkWeights::load_without_experts(lib, catalog, staging))).transpose()?;
        drop(recorder);
        let lane = |card: usize| BackboneLane::new_on_device(&backbone, rows as u32, BackboneLane::placed_lane_bytes(&backbone, rows as u32, card, false)?, card);
        let index_lane = |card: usize| -> Result<_> {
            Ok(Some(IndexLane::new_on_device(&index, rows as u32, IndexLane::workspace_bytes_for(&index, rows as u32, Some(card as i32))?.iter().sum(), card)?))
        };
        let pass = || -> Result<_> {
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
            Ok(pass)
        };
        let tokens = cuteafd_loader_io::EngramTokenMap::from_file(&home.path().join("tokenizer.json"))?;
        // SAFETY: the pipeline lives inside `requests`, which drops before the library, and the snapshot does not change.
        let pipeline = unsafe { cuteafd_loader_placement::EngramPipeline::new(lib, catalog, tokens,
            cuteafd_loader_placement::EngramStagingShape::new(rows, 2, 1)?,
            cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0))? };
        let pages = [4, 4, 4, 8];
        let mut requests = Requests::new_distributed(lib, pipeline, 4, pages, map, BackboneCache::distributed_device_bytes(map, 4, pages)?)?;
        requests.use_engine_pages()?;
        let mut prefixes = no_prefixes()?;
        let lease = requests.admit(0, 1)?;
        anyhow::ensure!(prefixes.extend(&mut requests, None::<&mut DraftRuntime<'_, '_, FailingChain>>, lease, 512)?, "no pages");
        let drafting = drafter.as_ref().map(|weights| -> Result<_> {
            let slot = pass()?;
            let wave = std::mem::replace(&mut rig.slot, devices[1].own(|| NativeTp4Wave::unlinked(lib, rows as u32))?);
            let slots = PrefillSlots { packed_suffix: slot.new_packed_storage(lib, rows, 1)?, prompt_suffixes: vec![slot.new_prompt_storage(lib)?], slots: vec![(slot, wave)] };
            Ok((slots, guessing_on(devices[1], weights, rows, [0, 0, 0, 7, 0, 0])?))
        }).transpose()?;
        let mut pass = Pass { rig, requests, pass: pass()?, lease, prefixes, drafting };
        let result = test(&mut pass);
        let released = pass.requests.release_if_present(lease);
        result.and(released.map(|_| ()))
    })
}

#[test]
fn verify_and_plain_passes_split_the_same_layers_and_go_on_after_rejected_drafts() -> Result<()> {
    on_pass(SHAPE, false, |pass| {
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

#[test]
fn every_pass_with_swaps_is_one_step_on_both_cards() -> Result<()> {
    on_pass(Start { boundary: ExpertSwapBoundary::On, ..SHAPE }, false, |pass| {
        // More than a ring of steps holds: each pass gives its step back.
        for round in 1..=12 {
            pass.step(&[7, 8, 9], 1, MtpVerify).with_context(|| format!("pass {round}"))?;
            assert_eq!(pass.map()?.steps, round);
        }
        Ok(())
    })
}

const SWAPS: Start = Start { boundary: ExpertSwapBoundary::On, pull: true, ..SHAPE };

/// Calls `step` until `done` says so.
fn until(pass: &mut Pass<'_, '_, '_, '_>, what: &str, done: impl Fn(&ExpertMapState) -> bool, mut step: impl FnMut(&mut Pass<'_, '_, '_, '_>) -> Result<()>) -> Result<()> {
    let end = Instant::now() + Duration::from_secs(60);
    while !done(&pass.map()?) {
        anyhow::ensure!(Instant::now() < end, "{what} did not come: {:?}", pass.map()?);
        step(pass)?;
    }
    Ok(())
}

#[test]
fn a_held_round_keeps_the_map_through_a_tick_and_the_first_tick_after_it_swaps() -> Result<()> {
    type Target<'w, 'a> = DistributedTargetPass<'w, 'a>;
    on_pass(SWAPS, false, |pass| {
        until(pass, "an ordered swap", |map| map.in_flight > 0, |pass| {
            pass.step(&[7], 1, Decode)?;
            Target::tick_online_cache(&mut pass.rig.lane)
        })?;
        Target::begin_online_round(&mut pass.rig.lane);
        until(pass, "a swap that is ready", |map| map.ready > 0, |pass| Target::pump_online_transfers(&mut pass.rig.lane))?;
        let held = pass.map()?;
        Target::tick_online_cache(&mut pass.rig.lane)?;
        let ticked = pass.map()?;
        assert_eq!((ticked.epoch, ticked.committed, &ticked.host), (held.epoch, held.committed, &held.host), "a held map changed");
        pass.step(&[7, 8, 9], 2, MtpVerify)?;
        assert_eq!(pass.map()?.card, held.card, "a step of a held round changed the cards");
        Target::end_online_round(&mut pass.rig.lane);
        Target::tick_online_cache(&mut pass.rig.lane)?;
        let swapped = pass.map()?;
        assert!(swapped.epoch > held.epoch && swapped.committed > held.committed, "{swapped:?}");
        pass.step(&[7], 1, Decode)?;
        let (before, after) = (held, pass.map()?);
        assert_ne!(after.card, before.card, "the swap is not on the cards");
        assert_eq!(after.card, after.host);
        Ok(())
    })
}

/// `v41-golden --map-lossless` on two cards, with fake Sparks and drafts. Its kernels compute nothing, so it cannot find other bits on
/// a changed map, and has to say so; everything else of the report holds.
#[test]
fn the_map_check_runs_on_two_cards_and_finds_swaps_of_each() -> Result<()> {
    on_pass(SWAPS, true, |pass| {
        let directory = tempfile::tempdir()?;
        let (mut slots, mut draft) = pass.drafting.take().context("no drafter")?;
        pass.requests.release_if_present(pass.lease)?;
        let prefixes = std::mem::replace(&mut pass.prefixes, no_prefixes()?);
        // Its kernels never change a bit, so the rule's part may run to its limit of 4 rounds a row, and the fixture keeps every copy of a test.
        let check = MapCheck { image: None, prompts: vec![(0..9).collect()], rows: 6, output: Some(directory.path().into()) };
        let verdict = map_lossless::run(check, &mut crate::families::deepseek_v41::v41_vision_encoder::Encoder::Off,
            PrefillShape { rows: SWAPS.rows, waves: 1 }, pass.rig.library, &pass.rig.runtime, &mut pass.pass,
            &mut pass.requests, &mut pass.rig.lane, &mut slots, &mut draft, prefixes);
        let report: serde_json::Value = serde_json::from_slice(&std::fs::read(directory.path().join("result.json"))?)?;
        let checks = report["checks"].as_array().context("no checks")?;
        let named = |name: &str| checks.iter().filter(|check| check["name"].as_str().unwrap().contains(name)).collect::<Vec<_>>();
        let compared = named("drafting on a changing map equals serial decode");
        assert_eq!(compared.len(), 3, "{checks:#?}");
        assert!(compared.iter().all(|check| check["pass"] == true), "{compared:#?}");
        // Under the rule, the last, a prompt may run again.
        assert!(compared[..2].iter().all(|check| check["name"].as_str().unwrap().contains(" tokens: 6 kept rows")), "{compared:#?}");
        let [cards] = named("experts were swapped in layers of every card")[..] else { panic!("{checks:#?}") };
        assert!(cards["pass"] == true && cards["name"].as_str().unwrap().contains("GPU 0") && cards["name"].as_str().unwrap().contains("GPU 1"), "{cards:#?}");
        assert!(verdict.is_err(), "the fixture cannot show other bits on a changed map");
        let swaps = pass.rig.telemetry()?;
        assert!(swaps.pinned_rounds_started > 0 && swaps.swaps_deferred_by_pin > 0, "no round held the map: {swaps:?}");
        assert_eq!((swaps.pinned_rounds_released, swaps.active_map_pins), (swaps.pinned_rounds_started, 0));
        Ok(())
    })
}

/// Review #6282 (R1) regression guard for 2x `DistributedTargetPass::execute`:
/// When a Spark wire failure is first reported by `spark_waves::healthy()` after
/// `execute_unchained` (and `drain_checked_or_release` in chained mode) returns `Ok`,
/// BOTH chained (`Step::Decode`) and unchained (`Step::Prefill`) paths must fence BOTH
/// GPUs' `router_stream()`, landing stream, and TP2 routed streams via
/// `drain_failed_exchange_streams` before returning `Err` (while healthy passes incur
/// zero extra drains).
#[test]
fn distributed_wire_failure_first_reported_by_healthy_fences_both_routers_and_exchange_streams() -> Result<()> {
    use crate::families::deepseek_v41::v41_target_pass::test_faults;
    use crate::shared::serve::lanes::UnprovenDrain;
    use cuteafd_transport::ExpertV2SourceKind::Prefill;

    on_pass(SHAPE, false, |pass| {
        let [router0, router1] = pass.pass.router_streams().map(|s| s as usize);

        for (step, kind, use_slot) in [(Step::Decode, MtpVerify, false), (Step::Prefill, Prefill, true)] {
            let (landing, tp2_tail) = {
                let transport = if use_slot { &pass.rig.slot } else { &pass.rig.lane };
                let landing = transport.landing_stream() as usize;
                let [ffn0, rank0] = transport.tp2_streams(0)?.map(|s| s as usize);
                let [ffn1, rank1] = transport.tp2_streams(1)?.map(|s| s as usize);
                (landing, vec![router0, router1, landing, ffn0, ffn1, rank0, rank1])
            };

            // 1. Healthy baseline pass.
            let syncs_before = pass.rig.fixture.peer_syncs(pass.rig.library)?.len();
            let mut batch = pass.requests.prepare(&[RequestTokens {
                lease: pass.lease,
                tokens: &[7, 8],
                image_mask: None,
                kind,
            }])?;
            let ok = pass.rig.runtime.block_on(async {
                let requests = RefCell::new(&mut pass.requests);
                let transport = if use_slot { &mut pass.rig.slot } else { &mut pass.rig.lane };
                // SAFETY: exclusive ownership of pass, requests, and transport for this test.
                unsafe {
                    pass.pass
                        .execute(&requests, &mut batch, transport, 0, &[0, 1], None, None, true, step)
                        .await
                }
            });
            ok.with_context(|| format!("healthy 2x pass step={step:?}"))?;
            let healthy_syncs = pass.rig.fixture.peer_syncs(pass.rig.library)?[syncs_before..].to_vec();
            if step == Step::Decode {
                assert_eq!(
                    healthy_syncs.iter().filter(|&&s| s == router0 || s == router1 || s == landing).count(),
                    0,
                    "chained 2x happy path must incur zero extra router/landing drains (got {healthy_syncs:x?})"
                );
            }
            pass.pass.enqueue_cache_commit(&pass.requests, &batch, &[2])?;
            while !pass.pass.poll_cache_commit()? {
                std::thread::yield_now();
            }
            pass.pass.commit(&mut pass.requests, &mut batch, &[2])?;
            pass.rig.fixture.forget_peer_operations(pass.rig.library)?;

            // 2. Wire failure first reported at the `healthy()` check.
            let syncs_before = pass.rig.fixture.peer_syncs(pass.rig.library)?.len();
            let mut batch = pass.requests.prepare(&[RequestTokens {
                lease: pass.lease,
                tokens: &[9, 10],
                image_mask: None,
                kind,
            }])?;
            test_faults::plan(&[("spark_healthy", 0)]);
            let res = pass.rig.runtime.block_on(async {
                let requests = RefCell::new(&mut pass.requests);
                let transport = if use_slot { &mut pass.rig.slot } else { &mut pass.rig.lane };
                // SAFETY: exclusive ownership of pass, requests, and transport for this test.
                unsafe {
                    pass.pass
                        .execute(&requests, &mut batch, transport, 0, &[0, 1], None, None, true, step)
                        .await
                }
            });
            let left = test_faults::left();
            test_faults::plan(&[]);
            let err = res.expect_err("spark_healthy fault must fail the distributed pass");
            assert_eq!(left, 0, "spark_healthy fault must fire");
            assert!(!err.is::<UnprovenDrain>(), "clean fence must not escalate to UnprovenDrain: {err:#}");
            assert!(format!("{err:#}").contains("injected spark_healthy failure"), "{err:#}");
            let failed_syncs = pass.rig.fixture.peer_syncs(pass.rig.library)?[syncs_before..].to_vec();
            let tail = failed_syncs.len().checked_sub(tp2_tail.len()).map(|start| &failed_syncs[start..]);
            assert_eq!(
                tail,
                Some(tp2_tail.as_slice()),
                "step={step:?}: drain_failed_exchange_streams must fence both router streams, landing, and TP2 routed streams before returning Err (got {failed_syncs:x?})"
            );
            pass.pass.discard(&mut batch)?;
            pass.rig.fixture.forget_peer_operations(pass.rig.library)?;
        }

        // 3. In chained decode mode, a GPU 0 router_stream sync failure during `spark_healthy`
        //    cleanup must escalate to `UnprovenDrain`.
        let [raw_router0, _] = pass.pass.router_streams();
        let mut batch = pass.requests.prepare(&[RequestTokens {
            lease: pass.lease,
            tokens: &[11, 12],
            image_mask: None,
            kind: MtpVerify,
        }])?;
        pass.rig.fixture.peer_stream_fault(pass.rig.library, raw_router0)?;
        test_faults::plan(&[("spark_healthy", 0)]);
        let res = pass.rig.runtime.block_on(async {
            let requests = RefCell::new(&mut pass.requests);
            // SAFETY: exclusive ownership of pass, requests, and transport for this test.
            unsafe {
                pass.pass
                    .execute(&requests, &mut batch, &mut pass.rig.lane, 0, &[0, 1], None, None, true, Step::Decode)
                    .await
            }
        });
        test_faults::plan(&[]);
        pass.rig.fixture.peer_stream_fault(pass.rig.library, std::ptr::null_mut())?;
        let err = res.expect_err("GPU 0 router_stream drain failure must fail the distributed pass");
        assert!(
            err.is::<UnprovenDrain>(),
            "GPU 0 router_stream drain failure during spark_healthy cleanup must escalate to UnprovenDrain: {err:#}"
        );
        pass.pass.discard(&mut batch)?;
        Ok(())
    })
}
