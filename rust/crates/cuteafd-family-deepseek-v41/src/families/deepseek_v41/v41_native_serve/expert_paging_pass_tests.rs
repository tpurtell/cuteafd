//! Whole V4.1 target passes over partial layers on the CPU fixture (#1580). Everything but the kernels is real; the
//! fixture's router sends every row of every layer to the experts 0, 1, 10, 11, 300 and 301.
use super::{
    expert_paging_swap_fixture::{sparks, write_watched},
    expert_paging_tests::{build_partial_decode_harness_with, PartialDecodeHarness},
    prefix::{layout, Arenas, V41Cache},
    speculative::{anchor_fallback_tests::{guessing, FailingChain}, DraftRuntime},
};
use crate::{
    families::deepseek_v41::{
        v41_backbone_cache::{BackboneCache, CacheLease},
        v41_backbone_execution::{BackboneExecution, CacheProducerWeights},
        v41_backbone_lane::{BackboneLane, BackboneLaneWeights},
        v41_experts::dspark::DsparkWeights,
        v41_engram::{layer::{EngramGate, EngramLayerWeights}, EngramDeviceRows},
        v41_index_lane::{IndexLane, IndexLaneWeights},
        v41_requests::{RequestTokens, Requests},
        v41_target_embedding::TargetEmbeddingWave,
        v41_target_head::{TargetHeadWave, TargetHeadWeights},
        v41_target_pass::{TargetPass, TargetTapWave},
        v41_tensors::{self, NativeRtxTensors, VocabularyHead},
    },
    shared::spark_waves::test_support::reply_reduce_manifest_entry,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_cache::ExpertSwapBoundary;
use cuteafd_engine::prefix::PrefixConfig;
use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, NativeLibrary};
use cuteafd_loader_deepseek::placement::families::deepseek_v41::resident::Fp8Head;
use cuteafd_loader_placement::read_official_v41_catalog;
use cuteafd_transport::ExpertV2SourceKind;
use std::{cell::RefCell, sync::{Arc, Mutex}, time::{Duration, Instant}};

pub(super) const ROWS: usize = 16;

/// Decode lane 0 and prefill slot 0 of a server whose card caches parts of layers 1 and 2.
pub(super) struct PassRig<'w, 'a> {
    pub(super) fixture: &'a Fixture,
    pub(super) library: &'a NativeLibrary,
    pub(super) runtime: tokio::runtime::Runtime,
    pub(super) requests: Requests<'a>,
    pub(super) prefixes: V41Cache<'a>,
    pub(super) pass: TargetPass<'w, 'a>,
    pub(super) prefill: Option<TargetPass<'w, 'a>>,
    /// With [`With::Drafter`]: the target's next token is always 0, so of its five drafts two are right and three go.
    pub(super) draft: Option<DraftRuntime<'w, 'a, FailingChain>>,
    leases: Vec<CacheLease>,
    pub(super) lane: PartialDecodeHarness<'a>,
    pub(super) slot: PartialDecodeHarness<'a>,
}

impl PassRig<'_, '_> {
    /// A request with room for 512 tokens.
    pub(super) fn admit(&mut self, slot: usize, id: u64) -> Result<CacheLease> {
        let lease = self.requests.admit(slot, id)?;
        self.leases.push(lease);
        ensure!(self.prefixes.extend(&mut self.requests, None::<&mut DraftRuntime>, lease, 512)?, "no pages for request {id}");
        if let Some(draft) = &mut self.draft { draft.admit(id)?; }
        Ok(lease)
    }
    /// Gives back what failed requests left.
    pub(super) fn release_all(&mut self) -> Result<()> {
        for lease in std::mem::take(&mut self.leases) {
            if let (Some(draft), Ok(id)) = (&mut self.draft, self.requests.cache().request_id(lease)) { draft.release(id)?; }
            self.requests.release_if_present(lease)?;
        }
        Ok(())
    }
}

/// What a rig has beside its passes: Sparks that hand out their experts, so that swaps happen, and a drafter. `Fixed`: the decode
/// lane's map is `static`, in all others it is `on`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum With { Fixed, Nothing, Swaps, Drafter }

/// A prefix cache that keeps nothing.
pub(super) fn no_prefixes<'a>() -> Result<V41Cache<'a>> {
    V41Cache::new(Arenas::empty(), PrefixConfig { entries: 0, mark_slots: 0, keep_logits: true, min_tokens: 1 }, None, layout(4, false))
}

/// Runs `test` on a thread whose stack holds the futures of a whole pass, which are large in a debug build.
pub(super) fn on_pass(test: impl FnOnce(&mut PassRig<'_, '_>) -> Result<()> + Send) -> Result<()> { on_pass_with(With::Nothing, test) }

/// [`on_pass`], `with` more.
pub(super) fn on_pass_with(with: With, test: impl FnOnce(&mut PassRig<'_, '_>) -> Result<()> + Send) -> Result<()> {
    std::thread::scope(|scope| match std::thread::Builder::new().stack_size(64 << 20).spawn_scoped(scope, || on_this_stack(with, test))?.join() {
        Ok(result) => result,
        Err(panic) => std::panic::resume_unwind(panic),
    })
}

fn on_this_stack(with: With, test: impl FnOnce(&mut PassRig<'_, '_>) -> Result<()>) -> Result<()> {
    let _mode = v41_tensors::head_mode_for_test(Fp8Head::All);
    // In the folder of the test program: a library that a fatal error closed is unloaded only when the program ends.
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    fixture.configure_memory(&library, 0, 96 << 30)?;
    fixture.configure_device_identity(&library, 188, 12, 0, "rtx-fixture")?;
    fixture.immediate_copies(&library)?;
    fixture.accept_v41_target(&library)?;
    let directory = tempfile::tempdir()?;
    let manifest = directory.path().join("PROGRAMS.json");
    let reduce = reply_reduce_manifest_entry(256);
    std::fs::write(&manifest, serde_json::to_vec(&serde_json::json!({ "programs": [&reduce] }))?)?;
    fixture.register_programs(&library, &[reduce])?;
    fixture.accept_program_launches(&library)?;
    let programs = library.programs()?.with_manifest_for_sms(&manifest, 188)?;
    let harness = |boundary: ExpertSwapBoundary| build_partial_decode_harness_with(&library, &programs, boundary, ROWS, Arc::new(Mutex::new(Vec::new())), None,
        write_watched, |view, area| (matches!(with, With::Swaps | With::Drafter) && boundary.is_online()).then(|| sparks(&library, view, area)).transpose());
    let (lane, slot) = (harness(if with == With::Fixed { ExpertSwapBoundary::Static } else { ExpertSwapBoundary::On })?, harness(ExpertSwapBoundary::Static)?);

    let lib: &NativeLibrary = &library;
    let home = super::exl3_start_tests::engram_snapshot()?;
    let catalog = &read_official_v41_catalog(home.path())?;
    let staging = 16 << 20;
    let recorder = crate::shared::experts::rtx::dense::Recorder::start(true)?;
    let backbone = BackboneLaneWeights::load_in_with_programs(lib, catalog, staging, None, false, false, None, None)?;
    let producers = CacheProducerWeights::load_in_with_programs(lib, catalog, staging, None, None, None)?;
    let index = IndexLaneWeights::load_in_with_programs(lib, catalog, staging, None, None, None)?;
    let names = ["embed.weight".to_string()];
    let table = NativeRtxTensors::load_in(lib, catalog, &names, NativeRtxTensors::plan(catalog, &names)?, staging, None)?;
    let gate = |layer| EngramLayerWeights::load_in(lib, catalog, layer, EngramLayerWeights::device_bytes(lib, catalog, layer)?, staging, None);
    let engram = [gate(0)?, gate(1)?];
    let norm = TargetHeadWeights::load_in(lib, catalog, 10240, staging, None)?;
    let vocabulary = VocabularyHead::load_in_with_programs(lib, catalog, VocabularyHead::plan(catalog)?, staging, None, None)?;
    let drafter = (with == With::Drafter).then(|| DsparkWeights::load_without_experts(lib, catalog, staging)).transpose()?;
    drop(recorder);
    let rows = ROWS as u32;
    let pass = || TargetPass::new(
        TargetEmbeddingWave::new(lib, &table, ROWS, TargetEmbeddingWave::device_bytes(ROWS)?)?,
        BackboneLane::new(&backbone, rows, BackboneLane::workspace_bytes_for(&backbone, rows, 0)?.into_iter().sum())?,
        IndexLane::new(&index, rows, IndexLane::workspace_bytes_for(&index, rows, None)?.into_iter().sum())?,
        BackboneExecution::new(&producers, rows, BackboneExecution::workspace_bytes_for(&producers, rows)?)?,
        EngramDeviceRows::new(lib, ROWS, EngramDeviceRows::device_bytes(ROWS)?)?,
        [EngramGate::new(&engram[0], ROWS, 1 << 30)?, EngramGate::new(&engram[1], ROWS, 1 << 30)?],
        norm.slot_wave(&vocabulary, ROWS, TargetHeadWave::device_bytes(ROWS)?, 0)?,
        TargetTapWave::new(lib, ROWS, TargetTapWave::device_bytes(ROWS)?)?,
        Duration::from_secs(120),
    );
    let tokens = cuteafd_loader_io::EngramTokenMap::from_file(&home.path().join("tokenizer.json"))?;
    // SAFETY: the pipeline lives inside `requests`, which drops before the library, and the snapshot does not change.
    let pipeline = unsafe { cuteafd_loader_placement::EngramPipeline::new(lib, catalog, tokens,
        cuteafd_loader_placement::EngramStagingShape::new(ROWS, 2, 1)?,
        cuteafd_loader_io::formats::mapped_preload::ScalePreloadPolicy::CapBytes(0))? };
    let mut requests = Requests::new(lib, pipeline, 4, [4, 4, 4, 8], BackboneCache::device_bytes(4, [4, 4, 4, 8])?)?;
    requests.use_engine_pages()?;
    let draft = drafter.as_ref().map(|weights| guessing(lib, weights, ROWS, [0, 0, 0, 7, 0, 0])).transpose()?;
    let mut rig = PassRig {
        fixture: &fixture, library: lib, runtime: tokio::runtime::Builder::new_current_thread().enable_all().build()?,
        requests, prefixes: no_prefixes()?, pass: pass()?, prefill: Some(pass()?), draft, leases: Vec::new(), lane, slot,
    };
    let result = test(&mut rig);
    drop(rig);
    result
}

#[test]
fn a_target_pass_splits_its_partial_layers_and_ends_its_step_also_when_it_fails() -> Result<()> {
    on_pass(|rig| {
        let lease = rig.admit(0, 1)?;
        // `greedy` passes are chained, passes for the host's logits are not: each kind ends its step in code of its own.
        let mut step = |rig: &mut PassRig<'_, '_>, token: u32, selected: &[usize], greedy: bool| -> Result<()> {
            let mut batch = rig.requests.prepare(&[RequestTokens { lease, tokens: &[token, token + 1], image_mask: None, kind: ExpertV2SourceKind::MtpVerify }])?;
            // SAFETY: the pass, the requests and the experts are this test's alone, and outlive the finished pass.
            let rows = rig.runtime.block_on(async { unsafe {
                let requests = RefCell::new(&mut rig.requests);
                if greedy { rig.pass.execute_shared_greedy(&requests, &mut batch, &mut rig.lane.wave, 0, selected).await.map(|rows| rows.len()) }
                else { rig.pass.execute_shared(&requests, &mut batch, &mut rig.lane.wave, 0, selected).await.map(|_| selected.len()) }
            } });
            if rows.is_err() { rig.pass.discard(&mut batch)?; }
            assert_eq!(rows?, selected.len());
            rig.pass.commit(&mut rig.requests, &mut batch, &[2])
        };
        for token in 0..12 {
            step(rig, token, &[0, 1], token % 2 == 0).with_context(|| format!("pass {token}"))?;
            // The fixture does not hold a stream for the mock Sparks, so the pass can be back before they have noted its last waves.
            let (started, mut waves) = (Instant::now(), rig.lane.wave.mock_take_captured());
            while waves.len() < 39 && started.elapsed() < Duration::from_secs(30) {
                std::thread::yield_now();
                waves.extend(rig.lane.wave.mock_take_captured());
            }
            let sent = waves.into_iter().map(|wave| (wave.header.layer_id as usize, wave.route_masks)).collect::<Vec<_>>();
            // Layer 0 lies on the card as a whole, of layer 1 it holds the experts 0 to 7, and of layer 2 10 to 17. A mask has one bit per
            // route that the Sparks compute.
            let want = (1..40).map(|layer| (layer, match layer { 1 => Some(vec![0b11_1100; 2]), 2 => Some(vec![0b11_0011; 2]), _ => None })).collect::<Vec<_>>();
            assert_eq!(sent, want, "pass {token}");
        }
        assert_eq!(rig.lane.wave.partial_map_state(true)?.context("no map")?.steps, 12);
        // More failures than a step ring holds: each one gives its step back.
        for greedy in [true, false] {
            for token in 0..12 { assert!(step(rig, token, &[7], greedy).is_err(), "row 7 of 2 was selected"); }
            step(rig, 12, &[0, 1], greedy).with_context(|| format!("the pass after twelve failed ones, greedy: {greedy}"))?;
        }
        Ok(())
    })
}

/// Review #6282 (R1) regression guard for 1x `TargetPass::execute_phase`:
/// When a Spark wire failure is first reported by `spark_waves::healthy()` after
/// `execute_phase_inner` (and `drain_checked_or_release` in chained mode) returns `Ok`,
/// BOTH chained (`greedy = true`) and unchained (`greedy = false`) paths must still fence
/// `router_stream()` and `transport.synchronize()` via `drain_failed_exchange_streams`
/// before returning `Err` (while healthy passes incur zero extra drains).
#[test]
fn wire_failure_first_reported_by_healthy_fences_1x_router_and_landing_streams() -> Result<()> {
    use crate::families::deepseek_v41::v41_target_pass::test_faults;
    use crate::shared::serve::lanes::UnprovenDrain;

    on_pass(|rig| {
        rig.fixture.peer_ordering_model(rig.library)?;
        let lease = rig.admit(0, 1)?;
        let router_stream = rig.pass.router_stream() as usize;
        let landing_stream = rig.lane.wave.landing_stream() as usize;

        for greedy in [true, false] {
            // 1. Healthy pass baseline.
            let syncs_before = rig.fixture.peer_syncs(rig.library)?.len();
            let mut batch = rig.requests.prepare(&[RequestTokens {
                lease,
                tokens: &[10, 11],
                image_mask: None,
                kind: ExpertV2SourceKind::MtpVerify,
            }])?;
            let ok = rig.runtime.block_on(async {
                let requests = RefCell::new(&mut rig.requests);
                // SAFETY: exclusive ownership of pass, requests, and transport for this test.
                unsafe {
                    if greedy {
                        rig.pass
                            .execute_shared_greedy(&requests, &mut batch, &mut rig.lane.wave, 0, &[0, 1])
                            .await
                            .map(|_| ())
                    } else {
                        rig.pass
                            .execute_shared(&requests, &mut batch, &mut rig.lane.wave, 0, &[0, 1])
                            .await
                            .map(|_| ())
                    }
                }
            });
            ok.with_context(|| format!("healthy 1x pass greedy={greedy}"))?;
            let healthy_syncs = rig.fixture.peer_syncs(rig.library)?[syncs_before..].to_vec();
            let healthy_landing_syncs = healthy_syncs.iter().filter(|&&s| s == landing_stream).count();
            if greedy {
                assert_eq!(
                    healthy_landing_syncs, 0,
                    "chained happy path must incur zero extra landing stream drains"
                );
            }
            rig.pass.commit(&mut rig.requests, &mut batch, &[2])?;
            rig.fixture.forget_peer_operations(rig.library)?;

            // 2. Wire failure first reported at the `healthy()` check (after inner pass & chain drain succeed).
            let syncs_before = rig.fixture.peer_syncs(rig.library)?.len();
            let mut batch = rig.requests.prepare(&[RequestTokens {
                lease,
                tokens: &[12, 13],
                image_mask: None,
                kind: ExpertV2SourceKind::MtpVerify,
            }])?;
            test_faults::plan(&[("spark_healthy", 0)]);
            let res = rig.runtime.block_on(async {
                let requests = RefCell::new(&mut rig.requests);
                // SAFETY: exclusive ownership of pass, requests, and transport for this test.
                unsafe {
                    if greedy {
                        rig.pass
                            .execute_shared_greedy(&requests, &mut batch, &mut rig.lane.wave, 0, &[0, 1])
                            .await
                            .map(|_| ())
                    } else {
                        rig.pass
                            .execute_shared(&requests, &mut batch, &mut rig.lane.wave, 0, &[0, 1])
                            .await
                            .map(|_| ())
                    }
                }
            });
            let left = test_faults::left();
            test_faults::plan(&[]);
            let err = res.expect_err("spark_healthy fault must fail the pass");
            assert_eq!(left, 0, "spark_healthy fault must fire");
            assert!(!err.is::<UnprovenDrain>(), "clean fence must not escalate to UnprovenDrain: {err:#}");
            assert!(format!("{err:#}").contains("injected spark_healthy failure"), "{err:#}");
            let failed_syncs = rig.fixture.peer_syncs(rig.library)?[syncs_before..].to_vec();
            let tail = failed_syncs.len().checked_sub(2).map(|start| &failed_syncs[start..]);
            assert_eq!(
                tail,
                Some(&[router_stream, landing_stream][..]),
                "greedy={greedy}: drain_failed_exchange_streams must fence router_stream then landing_stream before returning Err (got {failed_syncs:x?})"
            );
            let failed_landing_syncs = failed_syncs.iter().filter(|&&s| s == landing_stream).count();
            assert_eq!(
                failed_landing_syncs,
                healthy_landing_syncs + 1,
                "greedy={greedy}: failed pass must add the exchange landing fence"
            );
            rig.pass.discard(&mut batch)?;
            rig.fixture.forget_peer_operations(rig.library)?;
        }

        // 3. In chained mode, a router_stream sync failure during `spark_healthy` cleanup
        //    must escalate to `UnprovenDrain`.
        let mut batch = rig.requests.prepare(&[RequestTokens {
            lease,
            tokens: &[14, 15],
            image_mask: None,
            kind: ExpertV2SourceKind::MtpVerify,
        }])?;
        rig.fixture.peer_stream_fault(rig.library, rig.pass.router_stream())?;
        test_faults::plan(&[("spark_healthy", 0)]);
        let res = rig.runtime.block_on(async {
            let requests = RefCell::new(&mut rig.requests);
            // SAFETY: exclusive ownership of pass, requests, and transport for this test.
            unsafe {
                rig.pass
                    .execute_shared_greedy(&requests, &mut batch, &mut rig.lane.wave, 0, &[0, 1])
                    .await
                    .map(|_| ())
            }
        });
        test_faults::plan(&[]);
        rig.fixture.peer_stream_fault(rig.library, std::ptr::null_mut())?;
        let err = res.expect_err("router_stream drain failure must fail the pass");
        assert!(
            err.is::<UnprovenDrain>(),
            "router_stream drain failure during spark_healthy cleanup must escalate to UnprovenDrain: {err:#}"
        );
        rig.pass.discard(&mut batch)?;
        Ok(())
    })
}
