//! Layers of the expert cache whose every expert is on the card (#1775): all steps of the small GLM-5.4 run them as they run
//! layers pinned with `--rtx-expert-layers`. The starts are planned and mounted as real ones, with expert programs that compute
//! nothing. Physical layers 2 to 5 run twice.
use super::{backend::{Backend, DraftState, Memory}, engine::Engine, fixture_tests::Deployment, host::Host, schedule::Buf, split_prefill_tests::mount};
use crate::shared::{
    experts::{cache::CardLayers, rtx::RtxExpertLayer as _},
    memory::device::Device,
    prefill_packing::PackingMode,
    qwen::scheduler::{Backend as _, PrefillSeq},
    spark_waves::test_support::{bind_reply_reduce, reply_reduce_manifest_entry, MockExchange},
    vision::glm54::Glm54Images,
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::expert_cache::{plan_balanced_static_startup_fill, ExpertSwapBoundary, StartupFillBudget};
use cuteafd_engine::prefix::RefPagePool;
use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
use cuteafd_loader_glm54::families::glm54::{routed::{startup_fill_specs, GEOMETRY}, testing, window::PAGE_ROWS, GlmLoopConfig, LayerPlan};
use cuteafd_loader_placement::placement::expert_cache::{complete_layers, CacheWorkspace};
use cuteafd_loader_plan::plan::MediaMode;
use std::{collections::{BTreeMap, BTreeSet}, sync::Arc};

const UNIT: usize = 256;
/// Two units of 256 rows and a short one.
const CALL: usize = 2 * UNIT + 44;
/// The layers that fill first. The cache completes as many as `--rtx-expert-layers 3` pins, among them not all that run twice.
const WHOLE: [usize; 3] = [2, 3, 4];

fn start(boundary: &str, share: &str, pinned: usize, budget: u64) -> Result<Deployment> {
    let (pinned, budget) = (pinned.to_string(), budget.to_string());
    let mut deployment = Deployment::with(1, MediaMode::Off, |name| name.contains(".shared_experts."), &["--peers", "127.0.0.1:19441,127.0.0.1:19442",
        "--rtx-expert-layers", &pinned, "--prefill-waves", "2", "--expert-swap-boundary", boundary, "--expert-static-budget-bytes", &budget,
        "--expert-prefill-on-card", share])?;
    deployment.manifest["programs"].as_array_mut().context("programs")?.push(reply_reduce_manifest_entry(UNIT));
    Ok(deployment)
}

/// The smallest budget with which the fill completes [`WHOLE`].
fn budget() -> Result<u64> {
    let deployment = start("static", "none", 0, 1 << 30)?;
    let launch = &deployment.planned.launch;
    let specs = startup_fill_specs(&launch.view, &launch.catalog, &launch.plan, &BTreeSet::new(), 1, 0)?;
    let complete = |cache_bytes| -> Result<Vec<usize>> {
        let budget = StartupFillBudget { boundary: ExpertSwapBoundary::Static, cache_bytes, per_layer_local_cap: launch.catalog.cfg.experts,
            arena_alignment_bytes: 256, exec_workspace_bytes: 0, decode_lanes: 1, split_work_bytes: 0 };
        Ok(complete_layers(&plan_balanced_static_startup_fill(&specs, &budget, None)?).collect())
    };
    let (mut below, mut enough) = (1 << 30, 80 << 30);
    while enough - below > 1 {
        let middle = below + (enough - below) / 2;
        if complete(middle)?.len() >= WHOLE.len() { enough = middle } else { below = middle }
    }
    assert_eq!(complete(enough)?, WHOLE);
    Ok(enough)
}

/// What one step did. Operands of the experts' programs go by the step's buffers, which lie elsewhere in every start.
#[derive(Debug, PartialEq)]
struct Step {
    name: &'static str,
    /// Requests to the Sparks: layer, rows, and whether the card computes some of their routes.
    sent: Vec<(usize, usize, bool)>,
    /// What the experts' programs on the card launched: the program, the kind of launch, its rows, the layer and the operands.
    card: Vec<(usize, char, usize, Option<usize>, BTreeSet<String>)>,
    /// The step's own programs.
    own: Vec<u32>,
}

/// Runs every kind of step of one start.
fn steps(deployment: &Deployment) -> Result<Vec<Step>> {
    let planned = &deployment.planned;
    let (launch, cfg) = (&planned.launch, &planned.launch.catalog.cfg);
    let cache = planned.admitted.partial_expert_cache.as_ref().context("no expert cache")?;
    let fixture = Fixture::build_with_live_rows()?;
    let library = Arc::new(fixture.load()?);
    let id = deployment.args.devices()[0];
    fixture.configure_memory(&library, id, 96 << 30)?;
    fixture.configure_device_flags(&library, 0)?;
    fixture.peer_ordering_model(&library)?;
    fixture.immediate_copies(&library)?;
    fixture.register_programs(&library, deployment.manifest["programs"].as_array().context("programs")?)?;
    fixture.accept_program_launches(&library)?;
    let device = Device { library: &library, id };
    let programs = device.run(|| library.programs()?.with_manifest_value(deployment.manifest.clone()))?;
    let engine = Engine::open(&programs, &[device], launch, planned.pages()?, &[])?;
    let (modules, lane, partial) = mount(device, &library, planned)?;

    let maps = cache.rtx_layers.iter().map(|&(layer, _)| Ok((lane.fitq2_swap_target(layer)?.context("no slots")?.descriptor_map.ptr as usize, layer)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    let mut names = BTreeMap::from([(partial.rtx_ids().buffer.ptr as usize, "the card's routes".to_string()),
        (partial.hot_plus_shared().buffer.ptr as usize, "the card's sum".into())]);
    if let Some(split) = partial.prefill_split() {
        names.insert(split.planes(0).next().context("no route ids")?.1.buffer.ptr as usize, "the card's routes".into());
    }
    for wave in 0..3 {
        for buf in [Buf::Wire, Buf::RouteIds, Buf::RouteWeights, Buf::Shared, Buf::Delta] {
            names.insert(engine.buffer(0, wave, buf)?.ptr as usize, format!("{buf:?} {wave}"));
        }
    }
    let pinned = planned.on_cards().into_iter().collect::<BTreeSet<_>>();
    let layers = CardLayers::new(pinned.clone(), Some(&partial));
    assert_eq!((0..cfg.layers).filter(|&layer| layers.need_no_spark(layer)).collect::<Vec<_>>(), WHOLE);

    let mut host = Host::on_fixture(&programs, &engine, &launch.dense.cards[0], pinned.clone(), None, false)?;
    host.put_card(lane, &engine)?;
    host.install_test_partial_cache(partial);
    host.test_exchange = Some(MockExchange::new_with_masks(&library, id, 2, UNIT, cfg.hidden * 2, cfg.topk, cfg.hidden + cfg.hidden / 32, true, false,
        Some(bind_reply_reduce(&programs)?))?);
    let (window, sizes) = (engine.window_pool(4)?, planned.sizes()?);
    let media = Glm54Images::from_config(&testing::config(), GlmLoopConfig::from_hf(&testing::config())?.vocab_size as u32)?;
    let memory = Memory { plan: planned.admitted.solved.clone(), devices: vec![id] };
    let backend = Backend::new(engine, host, window, media, sizes, memory, PackingMode::default());
    let engine = backend.engine();
    for wave in 0..3 {
        let ids = engine.buffer(0, wave, Buf::RouteIds)?;
        library.copy_h2d(ids, &(0..ids.bytes / 4).flat_map(|n| ((n * 3 + wave) as u32 % cfg.experts as u32).to_ne_bytes()).collect::<Vec<u8>>())?;
    }

    let mut pool = RefPagePool::new(planned.pages()?, PAGE_ROWS);
    let mut pages = |rows: usize| pool.alloc(rows.div_ceil(PAGE_ROWS)).map_err(|error| anyhow::anyhow!("{error}"));
    let mut requests = [pages(CALL + 200)?, pages(200)?, pages(200)?].into_iter().zip(0..).map(|(pages, slot)| backend.placement(pages, slot)).collect::<Vec<_>>();
    let mut out = Vec::new();
    for name in ["prefill", "packed prefill", "scoring", "decode", "decode of two"] {
        modules.iter().try_for_each(|module| Fixture::take_exl3_launches(module).map(drop))?;
        fixture.record_program_launches(&library)?;
        // Every step has to read by itself what the card holds.
        backend.host().onboard = CardLayers::new(pinned.clone(), None);
        let [long, short, other] = &mut requests[..] else { unreachable!() };
        match name {
            "prefill" => drop(backend.prefill_device(long, &[10; CALL], 1, &pool)?),
            "packed prefill" => {
                let mut drafts = [DraftState::default(), DraftState::default()];
                let [first, second] = &mut drafts;
                let mut sequences = [(short, first), (other, second)].map(|(placement, draft)| PrefillSeq { placement, draft, start: 0, tokens: &[11; 90],
                    next: None, neural: false });
                let done = backend.prefill_packed(&mut sequences, &pool, &mut |_, _| Ok(Ok(())))?;
                ensure!(done.iter().all(Result::is_ok), "a packed prompt failed");
            }
            "scoring" => drop(backend.prefill_device(short, &[12; 20], 20, &pool)?),
            "decode" => drop(backend.score_device(&mut [(long, &[13])], &pool)?),
            _ => drop(backend.score_device(&mut [(long, &[14, 15]), (other, &[16; 3])], &pool)?),
        }
        engine.drain()?;
        let sent = backend.host().test_exchange.as_ref().unwrap().take_captured().iter()
            .map(|wave| (wave.header.layer_id as usize, wave.header.row_count as usize, wave.route_masks.is_some())).collect();
        let mut card = Vec::new();
        for (program, module) in modules.iter().enumerate() {
            card.extend(Fixture::take_exl3_launches(module)?.into_iter().map(|launch| (program, launch.kind, launch.rows,
                launch.ptrs.iter().find_map(|ptr| maps.get(ptr)).copied(), launch.ptrs.iter().filter_map(|ptr| names.get(ptr)).cloned().collect())));
        }
        out.push(Step { name, sent, card, own: fixture.program_launches(&library)?.iter().map(|launch| launch.index).collect() });
    }
    Ok(out)
}

#[test]
fn complete_layers_run_like_pinned_ones() -> Result<()> {
    // The expert geometry belongs to the process, so the test runs in its own.
    const CHILD: &str = "CUTEAFD_GLM54_COMPLETE_LAYER_CHILD";
    const RAN: &str = "GLM-5.4 ran its complete layers";
    if std::env::var_os(CHILD).is_none() {
        let output = std::process::Command::new(std::env::current_exe()?)
            .args(["--exact", "families::glm54::complete_layer_tests::complete_layers_run_like_pinned_ones", "--nocapture"])
            .env(CHILD, "1").output()?;
        ensure!(output.status.success() && String::from_utf8_lossy(&output.stdout).contains(RAN), "child failed: {}\n{}\n{}", output.status,
            String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
        return Ok(());
    }
    if let Err(set) = cuteafd_core::set_expert_geometry(GEOMETRY) { ensure!(set == GEOMETRY, "geometry {set:?}"); }
    let visits = LayerPlan::new(&testing::small()).layers.iter().map(|layer| layer.physical).filter(|&layer| testing::small().is_moe(layer)).collect::<Vec<_>>();
    let enough = budget()?;
    // With `all` the card also computes its experts of the other layers in prefill.
    for (boundary, share) in [("static", "none"), ("on", "none"), ("static", "all"), ("on", "all")] {
        let (filled, pinned) = (start(boundary, share, 0, enough)?, start(boundary, share, WHOLE.len(), 1 << 30)?);
        let caches = [&filled, &pinned].map(|start| start.planned.admitted.partial_expert_cache.as_ref().unwrap());
        // The same workspace, and the same images of the layers.
        let decode_rows = filled.planned.launch.shape.decode_rows;
        for cache in caches { assert_eq!(CacheWorkspace::of(cache, decode_rows), CacheWorkspace::Prefill, "{boundary}"); }
        assert_eq!((caches[0].workspace_rows, caches[0].card_workspace), (caches[1].workspace_rows, caches[1].card_workspace), "{boundary}");
        for layer in WHOLE {
            let [of, like] = caches.map(|cache| format!("{:?}", cache.rtx_layers.iter().find(|(id, _)| *id == layer).unwrap()));
            assert_eq!(of, like, "{boundary}: layer {layer}");
        }
        assert_eq!((caches[0].partial_layer_ids.len(), caches[1].partial_layer_ids.len()), (8, 5));
        assert!(caches[0].rtx_layers.iter().all(|(id, plan)| plan.is_partial_residency() != WHOLE.contains(id)));
        assert_eq!(caches[0].online.as_ref().map(|online| online.expert_codes.keys().copied().collect::<Vec<_>>()),
            (boundary == "on").then(|| vec![1, 5, 6, 7, 8]), "what may be swapped");

        let [filled, pinned] = [&filled, &pinned].map(|start| steps(start).with_context(|| format!("{boundary}, {share}")));
        let (filled, pinned) = (filled?, pinned?);
        let remote = visits.iter().copied().filter(|layer| !WHOLE.contains(layer)).collect::<Vec<_>>();
        assert_eq!((visits.len(), remote.len()), (12, 6));
        for step in &filled {
            let label = format!("{boundary}, {share}: {}", step.name);
            let split = share == "all" || step.name.starts_with("decode");
            let units = if step.name == "prefill" { 3 } else { 1 };
            assert_eq!(step.sent.len(), units * remote.len(), "{label}");
            assert!(step.sent.iter().all(|&(layer, _, masked)| remote.contains(&layer) && masked == split), "{label}: {:?}", step.sent);
            // Every visit of a complete layer runs on the card with the step's own routes, and writes what the step goes on with.
            let cores = step.card.iter().filter(|launch| launch.1 == 'c').collect::<Vec<_>>();
            for layer in WHOLE {
                let own = cores.iter().filter(|launch| launch.3 == Some(layer)).collect::<Vec<_>>();
                assert_eq!(own.len(), units * visits.iter().filter(|visit| **visit == layer).count(), "{label}: layer {layer}");
                assert!(own.iter().all(|launch| !launch.4.contains("the card's routes")), "{label}: layer {layer}: {own:?}");
            }
            assert_eq!(cores.iter().any(|launch| launch.3.is_some_and(|layer| remote.contains(&layer))), split, "{label}: {cores:?}");
        }
        assert_eq!(filled, pinned, "{boundary}, {share}");
    }
    println!("{RAN}");
    Ok(())
}
