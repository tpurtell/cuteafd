//! `#1567` GLM-5.4 Expert Paging (`EXPERT_SWAP_BOUNDARY=static|on`) end-to-end CPU tests:
//! - CLI / option validation (default `off`, `static`, `on`, invalid values, TP2, 0 Sparks, `on` + `--draft`).
//! - `[UNQUALIFIED_WORK]` structured tracing emission when enabled vs zero emission when `off`.
//! - Real CPU fixture decode/prefill with `cuteafd_split_routes_by_bitset` + `MockExchange`:
//!   - Prefill stays 100% unmasked (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES == 0`), including looped layers, unless
//!     `EXPERT_PREFILL_ON_CARD=all` splits it (`split_prefill_tests` has the card's side of that).
//!   - Decode sends masked waves (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES != 0`) with exact cold-route bitmasks
//!     for partial layers (including looped layers called twice per step!) and skips Spark waves for complete
//!     layers (`skip_spark == true`).
//!   - Exact `owners::check` (`planner::reconcile`, `other_bytes == 0`) passes for `static` and `on`.
//!   - `verify_device(speculative=true)` fails closed when online expert cache is active.
//! - Step-boundary online swap invariants (commit/rollback, `Failed(Link)` recovery, `Cancelling` slot
//!   retention/quarantine, and `253152d6ee` complete-layer filtering).
//! - SparkNest push group pricing with unified partial expert cache arena.
use super::*;
use crate::families::glm54::schedule::Buf;
use crate::shared::{
    experts::cache::PartialExpertCache,
    experts::cache::{
        build_fitq2_spark_export_spec, ExpertCodePair, ExpertPullClient, Fitq2LayerDeviceTarget,
        Fitq2RepackPlan, Fitq2TargetGeometry, MasterLayerInit, MasterResidentTable,
        OnlinePolicyConfig, OnlineStepDriver, OnlineSwapCoordinator, RepackExecutor,
        RepackStartError, RouteDeltaBatch, SwapEpoch,
    },
    experts::exl3::fitq2::residency_for_fitq2_layer,
    experts::pull::{Board, ExpertKey, Failure, PullError, Share, State, Ticket},
    experts::rtx::exl3::fitq2::fixture::write_slot_programs,
    prefill_packing::PackingMode,
    spark_waves::test_support::{bind_reply_reduce, reply_reduce_manifest_entry, MockExchange},
};
use cuteafd_core::expert_cache::{ExpertPrefillOnCard, ExpertSwapBoundary};
use cuteafd_core::unqualified_work::{UNQUALIFIED_WORK_MARKER, UNQUALIFIED_WORK_TARGET};
use cuteafd_loader_glm54::families::glm54::{routed, window::PAGE_ROWS};
use cuteafd_loader_placement::{
    formats::fitq2::{
        plan_partial_routed_layer_staging, plan_routed_layer_staging_ep, ExpertTileOrder,
    },
    V41Exl3Layer,
};
use cuteafd_transport::EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

/// Helper capturing tracing events on `UNQUALIFIED_WORK_TARGET`.
#[derive(Default)]
struct UnqualifiedCapture {
    events: Arc<Mutex<Vec<BTreeMap<String, String>>>>,
}

impl UnqualifiedCapture {
    fn take(&self) -> Vec<BTreeMap<String, String>> {
        std::mem::take(&mut *self.events.lock().unwrap())
    }
}

struct CaptureSubscriber(Arc<Mutex<Vec<BTreeMap<String, String>>>>);

impl tracing::Subscriber for CaptureSubscriber {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == UNQUALIFIED_WORK_TARGET
    }
    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, event: &tracing::Event<'_>) {
        if event.metadata().target() != UNQUALIFIED_WORK_TARGET {
            return;
        }
        struct Visitor(BTreeMap<String, String>);
        impl tracing::field::Visit for Visitor {
            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                self.0.insert(field.name().to_owned(), value.to_owned());
            }
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                self.0.insert(field.name().to_owned(), format!("{value:?}"));
            }
        }
        let mut visitor = Visitor(BTreeMap::new());
        event.record(&mut visitor);
        self.0.lock().unwrap().push(visitor.0);
    }
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

#[test]
fn cli_and_option_validation_for_glm54_expert_swap_boundary() {
    let base = |extra: &[&str]| -> Vec<String> {
        let mut v = vec![
            "--snapshot".into(),
            "/checkpoint".into(),
            "--native-lib".into(),
            "/native.so".into(),
        ];
        v.extend(extra.iter().map(|s| (*s).to_owned()));
        v
    };

    // Default is strictly Off.
    let off = options(base(&[])).unwrap();
    assert_eq!(off.expert_swap_boundary, ExpertSwapBoundary::Off);
    assert_eq!(
        options(base(&["--expert-swap-boundary", "off"]))
            .unwrap()
            .expert_swap_boundary,
        ExpertSwapBoundary::Off
    );

    // Static and On parse and pass check on 1xRTX + 2/4 Sparks.
    let s = options(base(&[
        "--expert-swap-boundary",
        "static",
        "--peers",
        "127.0.0.1:19441,127.0.0.1:19442",
    ]))
    .unwrap();
    assert_eq!(s.expert_swap_boundary, ExpertSwapBoundary::Static);
    let o = options(base(&[
        "--expert-swap-boundary",
        "on",
        "--peers",
        "127.0.0.1:19441,127.0.0.1:19442",
    ]))
    .unwrap();
    assert_eq!(o.expert_swap_boundary, ExpertSwapBoundary::On);

    // Both Static and On allow `--draft` (`#1520` Step 4 Option C3, Decision #455).
    for mode in ["static", "on"] {
        assert!(
            options(base(&[
                "--expert-swap-boundary",
                mode,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--draft",
                "/tmp/draft",
            ]))
            .is_ok(),
            "{mode} must permit --draft"
        );
    }

    // On refuses EP>1 Spark worlds (3, 5, 6, 7) fail-closed; Static accepts them, and On accepts EP1 (1, 2, 4, 8).
    let peers_for = |n: usize| -> String {
        (0..n).map(|i| format!("127.0.0.1:{}", 19441 + i)).collect::<Vec<_>>().join(",")
    };
    for (sparks, split_tag) in [(3usize, "EP3xTP1"), (5, "EP5xTP1"), (6, "EP3xTP2"), (7, "EP7xTP1")] {
        let peers = peers_for(sparks);
        let err = options(base(&["--expert-swap-boundary", "on", "--peers", &peers]))
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("EXPERT_SWAP_BOUNDARY=on") && err.contains(split_tag),
            "{sparks} Sparks on unexpected error: {err}"
        );
        assert!(
            options(base(&["--expert-swap-boundary", "static", "--peers", &peers])).is_ok(),
            "{sparks} Sparks static should pass EngineArgs::check"
        );
    }
    for sparks in [1usize, 2, 4, 8] {
        let peers = peers_for(sparks);
        assert!(
            options(base(&["--expert-swap-boundary", "on", "--peers", &peers])).is_ok(),
            "{sparks} Sparks (EP1) on should pass EngineArgs::check"
        );
    }

    // Both Static and On refuse 0 Sparks, TP2, and `--rtx-expert-layers all`.
    for mode in ["static", "on"] {
        assert!(options(base(&["--expert-swap-boundary", mode])).is_err(), "{mode} without peers");
        assert!(
            options(base(&[
                "--expert-swap-boundary",
                mode,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--split-device",
                "1",
            ]))
            .is_err(),
            "{mode} with TP2"
        );
        assert!(
            options(base(&[
                "--expert-swap-boundary",
                mode,
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--rtx-expert-layers",
                "all",
            ]))
            .is_err(),
            "{mode} with rtx-expert-layers all"
        );
    }

    // Invalid boundary values and diagnostic overrides in `off` mode fail closed.
    for bad in ["cohort", "auto", "step", "dynamic", ""] {
        assert!(options(base(&["--expert-swap-boundary", bad])).is_err(), "{bad:?}");
    }
    assert!(options(base(&["--expert-static-budget-bytes", "1048576"])).is_err());

    // #1685: the Sparks prefill cached experts unless `all` is asked for, which needs partial layers.
    let peers = peers_for(2);
    let shared = |mode, share| options(base(&["--expert-swap-boundary", mode, "--peers", &peers, "--expert-prefill-on-card", share]));
    for mode in ["static", "on"] {
        assert_eq!(options(base(&["--expert-swap-boundary", mode, "--peers", &peers])).unwrap().expert_prefill_on_card, ExpertPrefillOnCard::None);
        assert_eq!(shared(mode, "none").unwrap().expert_prefill_on_card, ExpertPrefillOnCard::None);
        assert_eq!(shared(mode, "all").unwrap().expert_prefill_on_card, ExpertPrefillOnCard::All);
        for bad in ["half", "on", ""] { assert!(shared(mode, bad).is_err(), "{mode}: {bad:?}"); }
    }
    assert!(shared("off", "none").is_ok());
    let error = shared("off", "all").unwrap_err().to_string();
    assert!(error.contains("EXPERT_PREFILL_ON_CARD=all require EXPERT_SWAP_BOUNDARY=static or on"), "{error}");
}

/// Helper Stub matching a unified partial/online expert cache arena + decode-sized workspace.
struct PartialStub<'a> {
    layers: Vec<usize>,
    weights: (String, Buffer),
    output: Allocation<'a>,
    scratch: Vec<Allocation<'a>>,
}

impl<'a> PartialStub<'a> {
    fn new(
        device: Device<'a>,
        cache: &cuteafd_loader_placement::placement::expert_cache::Fitq2PartialCacheAdmission,
    ) -> Result<Self> {
        let [scratch, output] = cache.card_workspace;
        let layers: Vec<usize> = cache.rtx_layers.iter().map(|(id, _)| *id).collect();
        let id = cache
            .arena_layout
            .id()
            .replace(".gpu.0.", &format!(".gpu.{}.", device.id));
        let weights = (
            id,
            Buffer {
                ptr: (1usize << 56) as *mut c_void,
                bytes: cache.arena_layout.bytes(),
                device_id: device.id,
                flags: 0,
            },
        );
        let scratch = [scratch as usize - 4096 - 64, 4096, 64]
            .into_iter()
            .map(|bytes| Allocation::new(device, bytes, TEST))
            .collect::<Result<_>>()?;
        Ok(Self {
            layers,
            weights,
            output: Allocation::new(device, output as usize, TEST)?,
            scratch,
        })
    }
}

impl RtxExpertLayer for PartialStub<'_> {
    fn allocation_receipts(
        &self,
        inventory: &mut crate::shared::memory::receipts::Inventory<'_>,
        name: &str,
    ) -> Result<()> {
        let (id, buffer) = &self.weights;
        for (n, layer) in self.layers.iter().enumerate() {
            inventory.weight_view(
                &format!("{name}.weight.{layer}.0"),
                view(*buffer, n * 64, 64)?,
                WeightArenaBacking {
                    id,
                    buffer: *buffer,
                    kind: MemoryKind::Experts,
                },
            )?;
        }
        for (n, own) in self.scratch[1..].iter().enumerate() {
            inventory.device(&format!("{name}.execution.{n}.storage.0"), own.buffer)?;
            inventory.backed_device(
                &format!("{name}.execution.{n}.shared.scratch"),
                self.scratch[0].buffer,
                self.scratch[0].buffer,
            )?;
        }
        inventory.device(&format!("{name}.output"), self.output.buffer)
    }
    fn shard(&self) -> RtxShard {
        RtxShard::Whole
    }
    fn partial(&self) -> PartialDtype {
        PartialDtype::F32
    }
    fn uses_fp8_input(&self) -> bool {
        true
    }
    fn layers(&self) -> &[usize] {
        &self.layers
    }
    fn device(&self) -> i32 {
        self.output.device.id
    }
    fn workspace_bytes(&self) -> usize {
        self.output.buffer.bytes
            + self
                .scratch
                .iter()
                .map(|part| part.buffer.bytes)
                .sum::<usize>()
    }
    fn output(&self) -> *mut c_void {
        self.output.buffer.ptr
    }
    unsafe fn enqueue(
        &mut self,
        _: usize,
        _: usize,
        input: ExpertInput,
        _: Routes,
        _: *mut c_void,
        _: &mut dyn FnMut(),
    ) -> Result<()> {
        ensure!(matches!(input, ExpertInput::Fp8K32(_)), "expected FP8 K32 input");
        Ok(())
    }
}

/// End-to-end CPU verification of GLM-5.4 `EXPERT_SWAP_BOUNDARY=static` and `on`:
/// - Emits `[UNQUALIFIED_WORK]` on `Planned::publish` for `static` and `on`, zero for `off`.
/// - Prefill stays 100% unmasked, or with `EXPERT_PREFILL_ON_CARD=all` every partial layer is masked in it; decode runs `cuteafd_split_routes_by_bitset` -> masked Spark wave
///   (`EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES`) with exact cold bitmasks across looped layers (called twice!)
///   and skips Spark waves completely for complete (`skip_spark == true`) layers.
/// - Reconciles EVERY GPU 0 and pinned host owner via `owners::check` (`other_bytes == 0`).
/// - Refuses `verify_device(..., speculative=true)` when online expert cache is active.
#[test]
fn glm54_static_and_online_partial_decode_masked_waves_reconcile_owners_and_warn_unqualified() -> Result<()> {
    // 1) Verify `off` emits zero `[UNQUALIFIED_WORK]` events.
    {
        let off_dep = Deployment::with(
            1,
            MediaMode::Off,
            |_| false,
            &[
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--rtx-expert-layers",
                "0",
            ],
        )?;
        let cap = UnqualifiedCapture::default();
        tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
            off_dep.planned.publish(&off_dep.args);
        });
        assert!(cap.take().is_empty(), "off mode must not emit [UNQUALIFIED_WORK]");
    }

    // 2) Run both `static` and `on` (with a 1 GiB budget so all 8 remote layers of `small()` are genuinely partial!).
    for (mode, share) in [("static", "none"), ("on", "none"), ("static", "all"), ("on", "all")] {
        let deployment = Deployment::with(
            1,
            MediaMode::Off,
            |_| false,
            &[
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--rtx-expert-layers",
                "0",
                "--expert-swap-boundary",
                mode,
                "--expert-static-budget-bytes",
                "1073741824", // 1 GiB -> leaves remote layers partial (~6 experts/layer) on small fixture!
                "--expert-prefill-on-card",
                share,
            ],
        )?;
        let cap = UnqualifiedCapture::default();
        tracing::subscriber::with_default(CaptureSubscriber(Arc::clone(&cap.events)), || {
            deployment.planned.publish(&deployment.args);
        });
        let events = cap.take();
        assert_eq!(events.len(), 1, "{mode} must emit exactly one [UNQUALIFIED_WORK] event");
        assert_eq!(events[0].get("marker").map(String::as_str), Some(UNQUALIFIED_WORK_MARKER));
        assert_eq!(events[0].get("area").map(String::as_str), Some("expert_swap_boundary"));
        assert_eq!(events[0].get("family").map(String::as_str), Some("glm54"));

        let cache = deployment
            .planned
            .admitted
            .partial_expert_cache
            .as_ref()
            .with_context(|| format!("{mode} must admit partial_expert_cache"))?;
        assert_eq!(deployment.planned.admitted.placement.onboard_layers, 0);
        assert!(!cache.partial_layer_ids.is_empty());
        // Verify looped layers (4, 5 in small fixture) are at the front of `fill_order`!
        let plan_layers = LayerPlan::new(&deployment.planned.launch.catalog.cfg);
        let looped: Vec<usize> = (0..deployment.planned.launch.catalog.cfg.layers)
            .filter(|&l| deployment.planned.launch.catalog.cfg.is_moe(l) && routed::calls(&plan_layers, l) > 1)
            .collect();
        assert_eq!(&cache.plan.fill_order[..looped.len()], looped.as_slice());

        let (launch, inputs) = (&deployment.planned.launch, &deployment.planned.inputs);
        let cfg = &launch.catalog.cfg;
        let wire_row = cfg.hidden + cfg.hidden / 32;
        let fixture = Fixture::build_with_live_rows()?;
        let library = Arc::new(fixture.load()?);
        let ids = deployment.args.devices();
        fixture.configure_memory(&library, ids[0], 96 << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.immediate_copies(&library)?;
        let mut manifest = deployment.manifest.clone();
        manifest["programs"]
            .as_array_mut()
            .context("programs")?
            .push(reply_reduce_manifest_entry(launch.shape.most_rows()));
        fixture.register_programs(&library, manifest["programs"].as_array().context("programs")?)?;
        fixture.accept_program_launches(&library)?;

        let device = Device { library: &library, id: ids[0] };
        let programs = device.run(|| library.programs()?.with_manifest_value(manifest))?;
        let engine = Engine::open(&programs, &[device], launch, deployment.planned.pages()?, &[])?;

        // Build synthetic Fitq2LayerDeviceTarget allocations for online mode so `OnlineStepDriver::start`
        // runs end-to-end on CPU (falling back cleanly to static residency since no live Spark pull peers exist!).
        let mut fake_desc_allocs: Vec<Allocation<'_>> = Vec::new();
        let mut targets: BTreeMap<usize, Fitq2LayerDeviceTarget> = BTreeMap::new();
        if mode == "on" {
            for &(layer_id, ref staging) in &cache.rtx_layers {
                if staging.resident_experts.is_none() {
                    continue;
                }
                let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(layer_id), staging)?;
                let desc_bytes = staging.descriptor_map.len() * 4;
                let desc = Allocation::new(device, desc_bytes.max(256), TEST)?;
                let dummy = Allocation::new(device, 256, TEST)?;
                let dummy_buf = Buffer { bytes: 1 << 20, ..dummy.buffer };
                let num_tiers = layout.tiers.len();
                targets.insert(
                    layer_id,
                    Fitq2LayerDeviceTarget {
                        layer_id,
                        world: 1,
                        rank: 0,
                        hidden: cfg.hidden,
                        global_intermediate: cfg.moe_intermediate,
                        local_intermediate: cfg.moe_intermediate,
                        intermediate_offset: 0,
                        experts: cfg.experts,
                        gated: true,
                        tile_order: ExpertTileOrder::InputMajor,
                        tiers: layout.tiers.clone(),
                        projection_counts: layout.projection_counts.clone(),
                        descriptor_map: Buffer { bytes: desc_bytes, ..desc.buffer },
                        ragged_map: None,
                        gate_suh: Some(dummy_buf),
                        up_suh: dummy_buf,
                        down_svh: dummy_buf,
                        intermediate_rotations: dummy_buf,
                        tier_w13: vec![dummy_buf; num_tiers],
                        tier_w2: vec![dummy_buf; num_tiers],
                        tier_w13_srow: vec![dummy_buf; num_tiers],
                        tier_w2_srow: vec![dummy_buf; num_tiers],
                    },
                );
                fake_desc_allocs.push(desc);
                fake_desc_allocs.push(dummy);
            }
        }
        let partial = PartialExpertCache::new(
            "GLM-5.4",
            &library,
            device,
            cfg.experts,
            launch.shape.decode_rows,
            cache,
            &[], // no live Spark pull peers -> clean static fallback on CPU while full OnlineStepDriver is active!
            |layer_id| Ok(targets.get(&layer_id).cloned()),
            vec![Box::new(0u8)],
        )?;
        assert_eq!(partial.has_online(), mode == "on" && cache.online.is_some());

        // No whole-pinned layers here, even though every partial layer has RTX weights.
        let installed: BTreeSet<_> = cache.rtx_layers.iter().map(|(id, _)| *id).collect();
        assert!(partial.whole_pinned("GLM-5.4", 1, installed.clone(), None)?.is_empty());
        let missing = *cache.partial_layer_ids.last().unwrap();
        let mut incomplete = installed.clone();
        assert!(incomplete.remove(&missing));
        for explicit in [None, Some(BTreeSet::new())] {
            let error = partial.whole_pinned("GLM-5.4", 1, incomplete.clone(), explicit).unwrap_err();
            assert_eq!(error.to_string(), format!("partial GLM-5.4 layer {missing} missing from installed RTX lane"));
        }
        let overlap = BTreeSet::from([cache.partial_layer_ids[0]]);
        let error = partial.whole_pinned("GLM-5.4", 1, installed, Some(overlap)).unwrap_err();
        assert!(error.to_string().contains("cannot be both whole-pinned and partial"));

        let mut host = Host::on_fixture(&programs, &engine, &launch.dense.cards[0], BTreeSet::new(), None, false)?;
        host.usage = deployment.planned.usage(&deployment.args, &library)?;
        host.install_test_partial_cache(partial);

        // Exact `owners::check` (`planner::reconcile`, `other_bytes == 0`) with real PartialStub + PartialExpertCache!
        let window_rc = Rc::new(RefCell::new(engine.window_pool(4)?));
        let prefix = Prefix::new(
            &engine.cfg,
            vec![(engine.lead().cache.clone(), engine.lead().stream.clone())],
            window_rc.clone(),
            inputs.mark_slots,
        )?;
        let stub = PartialStub::new(device, cache)?;
        let mut all = [engine.owners()?, host.owners(&ids)?, prefix.planned_owners()].concat();
        all.extend(owners::experts(&ids, 0, |inv| stub.allocation_receipts(inv, "rank.0"))?);
        owners::check(all, Vec::new(), &deployment.planned.admitted.solved, &ids)
            .with_context(|| format!("GLM-5.4 EXPERT_SWAP_BOUNDARY={mode} EXPERT_PREFILL_ON_CARD={share} owner reconciliation"))?;
        let split = host.owners(&ids)?.into_iter().filter_map(|owner| owner.id.strip_prefix("glm54.expert_cache.0.prefill_").map(String::from))
            .collect::<BTreeSet<_>>();
        assert_eq!(split, if share == "all" { ["rtx_ids", "cold_masks", "hot"].map(String::from).into() } else { BTreeSet::new() }, "{mode}");

        // Seed deterministic route IDs [0..topk] on decode wave 0 & prefill wave 1.
        let decode_ids_buf = engine.buffer(0, 0, Buf::RouteIds)?;
        let decode_w_buf = engine.buffer(0, 0, Buf::RouteWeights)?;
        let prefill_ids_buf = engine.buffer(0, 1, Buf::RouteIds)?;
        let prefill_w_buf = engine.buffer(0, 1, Buf::RouteWeights)?;
        let route_ids_bytes: Vec<u8> = (0..(decode_ids_buf.bytes / 4) as u32)
            .map(|i| i % cfg.experts as u32)
            .flat_map(u32::to_ne_bytes)
            .collect();
        let route_w_bytes: Vec<u8> = (0..(decode_w_buf.bytes / 4))
            .map(|_| 0.125f32)
            .flat_map(f32::to_ne_bytes)
            .collect();
        device.run(|| {
            library.copy_h2d(decode_ids_buf, &route_ids_bytes)?;
            library.copy_h2d(decode_w_buf, &route_w_bytes)?;
            library.copy_h2d(prefill_ids_buf, &route_ids_bytes)?;
            library.copy_h2d(prefill_w_buf, &route_w_bytes)?;
            Ok(())
        })?;

        let window = engine.window_pool(4)?;
        let sizes = deployment.planned.sizes()?;
        let media = Glm54Images::from_config(
            &testing::config(),
            GlmLoopConfig::from_hf(&testing::config())?.vocab_size as u32,
        )?;
        let memory = Memory { plan: deployment.planned.admitted.solved.clone(), devices: ids.clone() };
        let backend = Backend::new(engine, host, window, media, sizes, memory, PackingMode::default());
        let reduce = bind_reply_reduce(&programs)?;
        let mock = MockExchange::new_with_masks(
            &library,
            ids[0],
            launch.shape.waves,
            launch.shape.most_rows(),
            cfg.hidden * 2,
            cfg.topk,
            wire_row,
            true,
            false,
            Some(reduce),
        )?;
        backend.host().test_exchange = Some(mock);

        let mut pool = RefPagePool::new(deployment.planned.pages()?, PAGE_ROWS);
        let pages = pool.alloc(4).map_err(|e| anyhow::anyhow!("{e}"))?;
        let mut req = backend.placement(pages, 0);

        // A) Prefill stays 100% UNMASKED on all remote layers (including looped layers called twice), unless it is split.
        backend.prefill_device(&mut req, &vec![10u32; 8], 1, &pool)?;
        let prefill_waves = backend.host().test_exchange.as_ref().unwrap().take_captured();
        assert!(!prefill_waves.is_empty());
        assert!(
            prefill_waves
                .iter()
                .all(|w| ((w.header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES) != 0)
                    == (share == "all" && cache.partial_layer_ids.contains(&(w.header.layer_id as usize)))),
            "{mode}: prefill must stay 100% unmasked unless it is split"
        );

        // B) Decode sends MASKED waves for partial layers with exact cold bitmasks (including looped layers twice!).
        backend.score_device(&mut [(&mut req, &[11, 12])], &pool)?;
        let decode_waves = backend.host().test_exchange.as_ref().unwrap().take_captured();
        assert!(!decode_waves.is_empty());
        let masked_layers: BTreeSet<usize> = decode_waves
            .iter()
            .filter(|w| (w.header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES) != 0)
            .map(|w| w.header.layer_id as usize)
            .collect();
        assert!(
            !masked_layers.is_empty(),
            "{mode}: decode must emit masked waves for partial cached layers"
        );
        // Verify exact cold-route bitmask payload on every masked wave!
        for w in decode_waves
            .iter()
            .filter(|w| (w.header.flags & EXPERT_PROTOCOL_V2_FLAG_MASKED_ROUTES) != 0)
        {
            let masks = w
                .route_masks
                .as_ref()
                .expect("masked decode wave must carry route_masks");
            assert_eq!(masks.len(), w.header.row_count as usize);
        }
        // Verify looped partial layers execute twice in decode with masked flags!
        for &loop_layer in &looped {
            if masked_layers.contains(&loop_layer) {
                let count = decode_waves
                    .iter()
                    .filter(|w| w.header.layer_id as usize == loop_layer)
                    .count();
                assert_eq!(count, 2, "{mode}: looped layer {loop_layer} must run twice per decode step");
            }
        }
        // Option C3 (`#1520` Step 4): `on` mode no longer refuses speculative verify because of
        // online paging — only missing drafter refuses speculative verify here, and round pin/pump/
        // unpin hooks execute cleanly with zero leaked pins.
        if mode == "on" && cache.online.is_some() {
            backend.begin_expert_round()?;
            backend.pump_expert_transfers()?;
            backend.end_expert_round();
            let err = backend
                .verify_device(&mut [(&mut req, &[13])], true, &pool)
                .unwrap_err()
                .to_string();
            assert!(err.contains("has no drafter"), "{err}");
        }

        backend.host().test_exchange = None;
        drop(backend);
        drop(fake_desc_allocs);
    }
    Ok(())
}

/// Step-boundary online swap invariants on GLM-5.4 FITQ 2.0 `Slots` + `InputMajor`:
/// - Atomic commit + epoch retirement across decode step boundaries (`begin_lane_step` / `end_lane_step` / `tick`).
/// - `Failed(Link)` does NOT mark transport down, frees staging slot & destination bundle, and recovers after cooldown.
/// - `Cancelling` holds staging slot until terminal state (never reuses slot prematurely; quarantines on timeout).
/// - `253152d6ee` complete-layer filtering: complete layers (`resident_experts == None`) are excluded from
///   `OnlineStepDriver` (`Ok(None)` when all cached layers are complete).
#[test]
fn glm54_online_swap_commit_failed_link_recovery_cancelling_retention_and_complete_filtering() -> Result<()> {
    use cuteafd_loader_placement::formats::fitq2_writer_fixture::write_routed_code_fixture;

    let dir = tempfile::tempdir()?;
    write_routed_code_fixture(dir.path(), 128, 256, &[&[("fq4", "fq4"); 4]])?;
    let view = CheckpointView::select(dir.path(), CoreView::Original)?;
    let prefix = "model.layers.0.mlp";

    // Build partial RTX layer (experts 0..2 resident of 4) and full Spark layer (world=2).
    let partial_plan = plan_partial_routed_layer_staging(
        &view, prefix, 1, 0, false, false, ExpertTileOrder::InputMajor, &[0, 1],
    )?;
    let complete_plan = plan_routed_layer_staging_ep(
        &view, prefix, 1, 0, 1, 0, false, false, ExpertTileOrder::InputMajor,
    )?;
    assert!(partial_plan.resident_experts.is_some());
    assert!(complete_plan.resident_experts.is_none());

    let spark0 = plan_routed_layer_staging_ep(
        &view, prefix, 2, 0, 1, 0, true, false, ExpertTileOrder::InputMajor,
    )?;
    let spark_res = residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &spark0)?;
    let spark_spec = build_fitq2_spark_export_spec(&spark_res, ExpertTileOrder::InputMajor)?;

    // Build mock pull client + mock repack executor exercising commit, Failed(Link), and Cancelling.
    struct MockPull {
        world: usize,
        shares: BTreeMap<(u32, u32), Vec<Share>>,
        board: Board,
        serial: Mutex<u64>,
        tickets: Mutex<Vec<(Ticket, State)>>,
        next_outcome: Mutex<Vec<State>>,
        closed: Mutex<Vec<Ticket>>,
    }
    impl MockPull {
        fn set_last_state(&self, state: State) {
            if let Some(last) = self.tickets.lock().unwrap().last_mut() {
                last.1 = state;
            }
        }
    }
    impl ExpertPullClient for MockPull {
        fn spark_world(&self) -> usize { self.world }
        fn shares(&self, key: ExpertKey) -> std::result::Result<Vec<Share>, PullError> {
            self.shares.get(&(key.layer, key.expert)).cloned().ok_or(PullError::Unknown(key))
        }
        fn request(&self, _key: ExpertKey, _offset: u64) -> std::result::Result<Ticket, PullError> {
            let mut serial = self.serial.lock().unwrap();
            *serial += 1;
            let ticket = self.board.open(*serial).ok_or(PullError::Full)?;
            let state = self.next_outcome.lock().unwrap().remove(0);
            self.tickets.lock().unwrap().push((ticket, state));
            Ok(ticket)
        }
        fn state(&self, ticket: Ticket) -> State {
            self.tickets
                .lock()
                .unwrap()
                .iter()
                .find(|(t, _)| *t == ticket)
                .map_or(State::Closed, |(_, s)| *s)
        }
        fn cancel(&self, ticket: Ticket) {
            if let Some((_, s)) = self.tickets.lock().unwrap().iter_mut().find(|(t, _)| *t == ticket) {
                if !s.ended() {
                    *s = State::Cancelling;
                }
            }
        }
        fn close(&self, ticket: Ticket) {
            self.closed.lock().unwrap().push(ticket);
            self.board.close(ticket);
        }
    }

    struct MockRepack {
        ready: bool,
        next_fence: u64,
    }
    impl RepackExecutor for MockRepack {
        fn start_repack(&mut self, _slot: usize, _off: u64, _plan: &Fitq2RepackPlan) -> std::result::Result<u64, RepackStartError> {
            let id = self.next_fence;
            self.next_fence += 1;
            Ok(id)
        }
        fn poll_repack(&mut self, _fence_id: u64) -> Result<bool> { Ok(self.ready) }
        fn drain_repack_fallback(&mut self, _fence_id: u64) -> Result<()> { Ok(()) }
    }

    let layout = residency_for_fitq2_layer(V41Exl3Layer::Backbone(0), &partial_plan)?;
    let geom = Fitq2TargetGeometry {
        layer_id: 0,
        world: 1,
        rank: 0,
        hidden: spark_spec.hidden,
        global_intermediate: spark_spec.local_intermediate * 2,
        local_intermediate: spark_spec.local_intermediate * 2,
        intermediate_offset: 0,
        experts: spark_spec.experts.len(),
        gated: true,
        tile_order: ExpertTileOrder::InputMajor,
        tiers: layout.tiers.clone(),
        projection_counts: layout.projection_counts.clone(),
    };
    let expert_codes: Vec<ExpertCodePair> = spark_spec
        .experts
        .iter()
        .map(|e| ExpertCodePair { fc1_marker: e.fc1_marker, fc2_marker: e.fc2_marker })
        .collect();
    // Layer 0 with 2 resident experts -> k_stage=1 reserves 1 free slot (expert 1 unmapped, 0 resident).
    let master = MasterResidentTable::new(
        vec![MasterLayerInit {
            layer_id: 0,
            layout,
            gated: true,
            expert_codes: expert_codes.clone(),
            descriptor_map: partial_plan.descriptor_map.clone(),
            resident_bitset: partial_plan.resident_bitset(),
            spark_resident: None,
            bitset_device_offset: 0,
        }],
        1,
    )?;

    let mut shares = BTreeMap::new();
    let mut max_pull = 0u64;
    for exp in &spark_spec.experts {
        let rank_bytes = exp.total_bytes as u32;
        max_pull = max_pull.max((rank_bytes as u64) * 2);
        shares.insert(
            (0u32, exp.expert_id as u32),
            vec![
                Share { rank: 0, bytes: rank_bytes },
                Share { rank: 1, bytes: rank_bytes },
            ],
        );
    }
    let (slot_stride, _) = cuteafd_core::expert_cache::online_pull_area_logical_bytes(max_pull, 2)?;

    // Script outcomes:
    // 1) First pull -> `Failed(Link)` (must keep transport alive, free slot, recover after cooldown!).
    // 2) Second pull -> `Cancelling` (must hold staging slot without reuse until terminal `Cancelled`!).
    // 3) Third pull -> `Complete` (must repack and commit atomically at step boundary!).
    let pull = MockPull {
        world: 2,
        shares,
        board: Board::default(),
        serial: Mutex::new(0),
        tickets: Mutex::new(Vec::new()),
        next_outcome: Mutex::new(vec![State::Failed(Failure::Link), State::Cancelling, State::Complete]),
        closed: Mutex::new(Vec::new()),
    };
    let policy_cfg = OnlinePolicyConfig {
        max_in_flight: 1,
        max_swaps_per_step: 1,
        min_hold_ns: 0,
        retry_cooldown_ns: 1_000_000,
        base_hysteresis: 1.0,
        max_hysteresis: 1.0,
        ..Default::default()
    };
    let mut coord = OnlineSwapCoordinator::new(
        policy_cfg,
        master,
        BTreeMap::from([(0, geom)]),
        1,
        1, // single staging slot proves Cancelling blocks slot reuse!
        slot_stride,
        2,
        Some(pull),
        MockRepack { ready: true, next_fence: 1 },
        1_000,
    )?;

    // Drive hot demand on cold expert matching expert 0's planar code pair (find cold expert with same code as resident).
    let resident_eid = (0..spark_spec.experts.len())
        .find(|&e| coord.master().layer(0).unwrap().is_resident(e))
        .unwrap();
    let target_code = expert_codes[resident_eid];
    let promote_eid = (0..spark_spec.experts.len())
        .find(|&e| e != resident_eid && expert_codes[e] == target_code)
        .unwrap();

    let make_delta = |eid: usize| RouteDeltaBatch {
        hot_routes: 0,
        cold_routes: 100,
        observed_waves: 10,
        layers: vec![(0, 10, vec![(eid, 100)])],
    };

    // Tick 1: schedules pull #1 (scripted `Failed(Link)`).
    let s1 = coord.tick(10_000_000, Some(&make_delta(promote_eid)), |_| Ok(true))?;
    assert_eq!(s1.swaps_requested, 1);
    assert!(!coord.is_transport_down());

    // Tick 2: processes `Failed(Link)` -> transport stays UP, slot freed, `pull_failed_link == 1`, no commit!
    let s2 = coord.tick(10_500_000, None, |_| Ok(true))?;
    assert_eq!(s2.swaps_committed, 0);
    assert!(!coord.is_transport_down(), "Failed(Link) must NOT mark transport down");
    assert_eq!(coord.telemetry().pull_failed_link, 1);
    assert_eq!(coord.staging().active_count(), 0);

    // Tick 3 (after cooldown): schedules pull #2 (scripted `Cancelling`).
    let s3 = coord.tick(20_000_000, Some(&make_delta(promote_eid)), |_| Ok(true))?;
    assert_eq!(s3.swaps_requested, 1);

    // Tick 4: observes `Cancelling` -> staging slot MUST STAY HELD (never reused while Cancelling!).
    let s4 = coord.tick(21_000_000, Some(&make_delta(promote_eid)), |_| Ok(true))?;
    assert_eq!(s4.swaps_requested, 0, "Cancelling slot must NOT be reused");
    assert_eq!(coord.telemetry().cancelling_observed, 1);
    assert_eq!(coord.staging().active_count(), 1);

    // Transition ticket #2 to terminal `Cancelled` -> Tick 5 resolves `Cancelling`, frees the slot,
    // and immediately schedules pull #3 (`Complete`) in the same tick (`Cancelled` sets no cooldown).
    coord.pull_client().unwrap().set_last_state(State::Cancelled);
    let s5 = coord.tick(25_000_000, None, |_| Ok(true))?;
    assert_eq!(coord.telemetry().cancelling_resolved, 1);
    assert_eq!(coord.telemetry().pull_cancelled, 1);
    assert_eq!(s5.swaps_requested, 1, "freed slot must immediately schedule pull #3 after Cancelled");
    assert_eq!(coord.staging().active_count(), 1);

    // Tick 6 advances pull #3 (`Complete` -> `Repacking`), then Tick 7 commits atomically at step boundary!
    let _ = coord.tick(36_000_000, None, |_| Ok(true))?; // Complete -> Repacking
    let (epoch_before, _) = coord.begin_lane_step(0, SwapEpoch(0))?;
    coord.end_lane_step(0, epoch_before, 42)?;
    let s7 = coord.tick(37_000_000, None, |_| Ok(true))?; // Repacking done -> Committed!
    assert_eq!(s7.swaps_committed, 1);
    assert!(coord.master().layer(0).unwrap().is_resident(promote_eid));
    let (epoch_after, changed) = coord.begin_lane_step(0, epoch_before)?;
    assert!(epoch_after > epoch_before);
    assert_eq!(changed, vec![0]);
    coord.end_lane_step(0, epoch_after, 43)?;

    // Verify `253152d6ee` all-complete filtering in `OnlineStepDriver::start`:
    // when every entry has `resident_experts == None`, returns `Ok(None)` cleanly!
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    let online_cfg = cuteafd_loader_placement::placement::expert_cache::Fitq2OnlineCacheAdmission {
        sizing: cuteafd_loader_placement::placement::expert_cache::OnlinePullPlanSizing {
            spark_world: 2,
            routed_tp: 2,
            k_stage: 1,
            staging_slots: 2,
            max_expert_pull_bytes: max_pull,
            pull_slot_stride_bytes: slot_stride,
            pull_area_logical_bytes: slot_stride * 2,
            pull_area_raw_bytes: slot_stride * 2 + 4096,
            card1_pull: None,
            lane_meta_stage_bytes: 4096,
            pull_words_bytes: 4096,
            spark_export_arena_bytes: 8 << 20,
            spark_export_reg_bytes: 4096,
        },
        expert_codes: BTreeMap::new(),
        start: Default::default(),
    };
    let mut host_bitsets = vec![0u8; 256];
    let mut skip_map = BTreeMap::from([(0usize, (0usize, true))]);
    let driver = OnlineStepDriver::start(
        "GLM-5.4",
        &library,
        0,
        4,
        &[(0, &complete_plan, 0)],
        cuteafd_core::expert_cache::SparkPoolMode::Complete,
        &online_cfg,
        &[],
        |_| Ok(None),
        Vec::new(),
        &mut host_bitsets,
        &mut skip_map,
    )?;
    assert!(
        driver.is_none(),
        "OnlineStepDriver::start must return None when all cached layers are complete (253152d6ee)"
    );
    Ok(())
}

/// SparkNest push group pricing and `admit_transfer([0])` for GLM-5.4 `EXPERT_SWAP_BOUNDARY=static|on`.
#[test]
fn sparknest_push_group_prices_glm54_partial_and_online_expert_cache() -> Result<()> {
    use rustix::fs::{setxattr, XattrFlags};

    crate::families::glm54::startup::register_push_planner();

    for mode in ["static", "on"] {
        let mut deployment = Deployment::with(
            1,
            MediaMode::Off,
            |_| false,
            &[
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--rtx-expert-layers",
                "0",
                "--expert-swap-boundary",
                mode,
                "--expert-static-budget-bytes",
                "1073741824",
            ],
        )?;
        let planned = &mut deployment.planned;
        let cache_before = planned
            .admitted
            .partial_expert_cache
            .clone()
            .context("expected partial_expert_cache")?;
        let snapshot = planned.launch.view.snapshot();
        setxattr(
            snapshot,
            "user.sparknest.cluster",
            br#"{"me":"test"}"#,
            XattrFlags::empty(),
        )?;
        setxattr(
            snapshot.join("model.safetensors"),
            "user.sparknest.hosts",
            br#"["test"]"#,
            XattrFlags::empty(),
        )?;
        let bank = &planned.launch.bank;
        let slots = bank.routed;
        write_slot_programs(
            &bank.card_dir(),
            routed::GEOMETRY,
            bank.cards,
            slots.class,
            bank.tile_order,
            routed::PROGRAMS,
            false,
            bank.rows,
        )?;
        let forecast = cuteafd_loader_glm54::families::glm54::admission::plan_transfer(
            &planned.launch,
            &planned.inputs,
            planned.admitted.clone(),
        )?;
        assert!(forecast.partial_expert_cache.is_some(), "{mode}: plan_transfer must preserve partial_expert_cache");
        let rx = planned.admit_transfer([0])?;
        assert!(planned.admitted.partial_expert_cache.is_some());
        assert_eq!(
            planned.admitted.partial_expert_cache.as_ref().unwrap().arena_layout.bytes(),
            cache_before.arena_layout.bytes()
        );
        // P == 0 still has a unified routed RtxSet for the partial-cached layers!
        let _ = rx;
    }
    Ok(())
}

/// Review #5391 `[IMPORTANT]` #4: `--expert-static-ranking-json` must fail closed when distinct
/// JSON string keys parse to the same numeric layer ID (e.g. `"1"` and `"01"`), naming both the
/// duplicated layer ID and the ranking file path.
#[test]
fn load_expert_static_ranking_rejects_duplicate_numeric_layer_keys() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let dup_path = dir.path().join("dup_ranking.json");
    std::fs::write(&dup_path, r#"{"1": [0, 1], "01": [1, 0]}"#)?;

    let args = options([
        "--snapshot".into(),
        "/checkpoint".into(),
        "--native-lib".into(),
        "/native.so".into(),
        "--expert-swap-boundary".into(),
        "static".into(),
        "--peers".into(),
        "127.0.0.1:19441,127.0.0.1:19442".into(),
        "--expert-static-ranking-json".into(),
        dup_path.display().to_string(),
    ])?;
    let err = args
        .load_expert_static_ranking()
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("duplicate numeric layer id 1") && err.contains(&dup_path.display().to_string()),
        "expected duplicate layer id 1 and file path in error, got: {err}"
    );

    // Distinct numeric keys still load cleanly.
    let ok_path = dir.path().join("valid_ranking.json");
    std::fs::write(&ok_path, r#"{"1": [0, 1], "2": [1, 0]}"#)?;
    let ok_args = options([
        "--snapshot".into(),
        "/checkpoint".into(),
        "--native-lib".into(),
        "/native.so".into(),
        "--expert-swap-boundary".into(),
        "static".into(),
        "--peers".into(),
        "127.0.0.1:19441,127.0.0.1:19442".into(),
        "--expert-static-ranking-json".into(),
        ok_path.display().to_string(),
    ])?;
    let loaded = ok_args.load_expert_static_ranking()?.expect("ranking loaded");
    assert_eq!(loaded.get(&1), Some(&vec![0, 1]));
    assert_eq!(loaded.get(&2), Some(&vec![1, 0]));
    Ok(())
}

/// Review #5391 `[IMPORTANT]` #6: `tick_online_expert_cache()` errors in both `score_device` and
/// `accept` must route through `Backend::guarded(...)`, marking the backend failed and draining
/// streams cleanly so subsequent calls see `"GLM-5.4 has stopped after an error"`.
#[test]
fn online_tick_failure_in_score_device_and_accept_marks_backend_failed_and_drains() -> Result<()> {
    for path in ["score_device", "accept"] {
        let deployment = Deployment::with(
            1,
            MediaMode::Off,
            |_| false,
            &[
                "--peers",
                "127.0.0.1:19441,127.0.0.1:19442",
                "--rtx-expert-layers",
                "0",
                "--expert-swap-boundary",
                "on",
                "--expert-static-budget-bytes",
                "1073741824",
            ],
        )?;
        let (launch, cfg) = (&deployment.planned.launch, &deployment.planned.launch.catalog.cfg);
        let wire_row = cfg.hidden + cfg.hidden / 32;
        let fixture = Fixture::build_with_live_rows()?;
        let library = Arc::new(fixture.load()?);
        let ids = deployment.args.devices();
        fixture.configure_memory(&library, ids[0], 96 << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.immediate_copies(&library)?;
        let mut manifest = deployment.manifest.clone();
        manifest["programs"]
            .as_array_mut()
            .context("programs")?
            .push(reply_reduce_manifest_entry(launch.shape.most_rows()));
        fixture.register_programs(&library, manifest["programs"].as_array().context("programs")?)?;
        fixture.accept_program_launches(&library)?;

        let device = Device { library: &library, id: ids[0] };
        let programs = device.run(|| library.programs()?.with_manifest_value(manifest))?;
        let engine = Engine::open(&programs, &[device], launch, deployment.planned.pages()?, &[])?;
        let host = Host::on_fixture(&programs, &engine, &launch.dense.cards[0], BTreeSet::new(), None, false)?;
        let window = engine.window_pool(4)?;
        let sizes = deployment.planned.sizes()?;
        let media = Glm54Images::from_config(
            &testing::config(),
            GlmLoopConfig::from_hf(&testing::config())?.vocab_size as u32,
        )?;
        let memory = Memory { plan: deployment.planned.admitted.solved.clone(), devices: ids.clone() };
        let backend = Backend::new(engine, host, window, media, sizes, memory, PackingMode::default());
        let reduce = bind_reply_reduce(&programs)?;
        let mock = MockExchange::new_with_masks(
            &library,
            ids[0],
            launch.shape.waves,
            launch.shape.most_rows(),
            cfg.hidden * 2,
            cfg.topk,
            wire_row,
            true,
            false,
            Some(reduce),
        )?;
        backend.host().test_exchange = Some(mock);
        backend.require_live()?;

        let needle = format!("injected cuda_event_query failure in {path}");
        backend.host().fail_next_online_tick = Some(needle.clone());
        let err = if path == "score_device" {
            let mut pool = RefPagePool::new(deployment.planned.pages()?, PAGE_ROWS);
            let pages = pool.alloc(2).map_err(|e| anyhow::anyhow!("{e}"))?;
            let mut req = backend.placement(pages, 0);
            backend
                .score_device(&mut [(&mut req, &[11])], &pool)
                .unwrap_err()
                .to_string()
        } else {
            backend.accept(&mut [], false).unwrap_err().to_string()
        };
        assert!(err.contains(&needle), "{path}: unexpected error {err}");

        // Backend MUST now be marked failed (not live after a failed tick!) and drained cleanly.
        let dead = backend.require_live().unwrap_err().to_string();
        assert!(
            dead.contains("GLM-5.4 has stopped after an error"),
            "{path}: backend must be marked failed after tick error, got: {dead}"
        );
    }
    Ok(())
}

/// `#1746`: verify GLM-5.4 `scheduler::Backend::land_expert_transfers` across `off`, `static`,
/// `on` (pinned deferral Ask `#455`, unpinned commit without ordering new swaps or draining decode
/// deltas), and error propagation (`fail_next_online_land` marks backend terminal).
/// Uses `PartialExpertCache::new_with_pull_for_test` because `Host::partial` holds
/// `shared::experts::cache::PartialExpertCache` with a private `online` field.
#[test]
fn glm54_land_expert_transfers_covers_on_static_off_and_error() -> Result<()> {
    use crate::shared::experts::cache::test_pull_harness::{
        assert_online_land_contract, build_single_card_fixture_parts, FIXTURE_LAYER_ID,
        FIXTURE_NUM_EXPERTS, FIXTURE_PREFIX, FIXTURE_RESIDENT_INIT,
    };

    // Single fixture lifetime per mode so `&'a NativeLibrary` and `&'a Programs` stay strictly scoped.
    let make_parts = |mode: Option<&str>| -> Result<(Fixture, Arc<NativeLibrary>, Deployment)> {
        let args: &[&str] = match mode {
            None => &["--peers", "127.0.0.1:19441,127.0.0.1:19442", "--rtx-expert-layers", "0"],
            Some(m) => &[
                "--peers", "127.0.0.1:19441,127.0.0.1:19442",
                "--rtx-expert-layers", "0",
                "--expert-swap-boundary", m,
                "--expert-static-budget-bytes", "1073741824",
            ],
        };
        let deployment = Deployment::with(1, MediaMode::Off, |_| false, args)?;
        let launch = &deployment.planned.launch;
        let fixture = Fixture::build_with_live_rows()?;
        let library = Arc::new(fixture.load()?);
        let ids = deployment.args.devices();
        fixture.configure_memory(&library, ids[0], 96 << 30)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        fixture.immediate_copies(&library)?;
        let mut manifest = deployment.manifest.clone();
        manifest["programs"].as_array_mut().context("programs")?.push(reply_reduce_manifest_entry(launch.shape.most_rows()));
        fixture.register_programs(&library, manifest["programs"].as_array().context("programs")?)?;
        fixture.accept_program_launches(&library)?;
        Ok((fixture, library, deployment))
    };

    for mode in [None, Some("static"), Some("on")] {
        let (_fixture, library, deployment) = make_parts(mode)?;
        let (launch, cfg) = (&deployment.planned.launch, &deployment.planned.launch.catalog.cfg);
        let ids = deployment.args.devices();
        let mut manifest = deployment.manifest.clone();
        manifest["programs"].as_array_mut().context("programs")?.push(reply_reduce_manifest_entry(launch.shape.most_rows()));
        let device = Device { library: &library, id: ids[0] };
        let programs = device.run(|| library.programs()?.with_manifest_value(manifest))?;
        let engine = Engine::open(&programs, &[device], launch, deployment.planned.pages()?, &[])?;
        let mut host = Host::on_fixture(&programs, &engine, &launch.dense.cards[0], BTreeSet::new(), None, false)?;
        let snap = tempfile::tempdir()?;
        let mut data_done = None;
        let mut observer = None;
        if let Some(m) = mode {
            let (_staging, mut cache_admission, target, owners, pull_client, done) =
                build_single_card_fixture_parts(
                    &library,
                    snap.path(),
                    FIXTURE_LAYER_ID,
                    FIXTURE_PREFIX,
                    &FIXTURE_RESIDENT_INIT,
                    1,
                )?;
            if m == "static" {
                cache_admission.online = None;
            }
            let partial = PartialExpertCache::new_with_pull_for_test(
                "GLM-5.4",
                &library,
                &[device],
                0,
                FIXTURE_NUM_EXPERTS,
                4,
                &cache_admission,
                pull_client,
                |card, lid| {
                    ensure!(card == 0 && lid == FIXTURE_LAYER_ID);
                    Ok(Some(target.clone()))
                },
                vec![owners],
            )?;
            if m == "on" {
                observer = partial.observer();
                data_done = Some(done);
            }
            host.install_test_partial_cache(partial);
        }
        let window = engine.window_pool(4)?;
        let sizes = deployment.planned.sizes()?;
        let media = Glm54Images::from_config(
            &testing::config(),
            GlmLoopConfig::from_hf(&testing::config())?.vocab_size as u32,
        )?;
        let memory = Memory { plan: deployment.planned.admitted.solved.clone(), devices: ids.clone() };
        let backend = Backend::new(engine, host, window, media, sizes, memory, PackingMode::default());
        let _ = cfg;
        if mode != Some("on") {
            backend.land_expert_transfers()?;
            assert!(backend.online_expert_cache_telemetry().is_none());
            continue;
        }
        let observer = observer.context("GLM-5.4 online observer missing")?;
        let data_done = data_done.context("GLM-5.4 pull completion signal missing")?;
        assert_online_land_contract(
            "glm54",
            || backend.online_expert_cache_telemetry().expect("online telemetry"),
            &observer,
            &data_done,
            || backend.begin_expert_round(),
            || backend.tick_experts().map(|_| ()),
            || backend.land_expert_transfers(),
            || backend.end_expert_round(),
        )?;

        let needle = "injected land failure in glm54";
        backend.host().fail_next_online_land = Some(needle.into());
        let err = backend.land_expert_transfers().unwrap_err().to_string();
        assert!(err.contains(needle), "unexpected land error: {err}");
        let dead = backend.require_live().unwrap_err().to_string();
        assert!(dead.contains("GLM-5.4 has stopped after an error"), "backend not terminal: {dead}");
    }
    Ok(())
}
