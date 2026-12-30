//! The path a launch with the drafter takes after its plan, in one go on the CPU fixture library: admission with the
//! drafter, the engine of one card, the drafter attached to it, and the engine's owners reconciled against the plan.
//! The snapshots are those the plan command's test plans (`cuteafd_loader_lfm3::families::lfm3::testing`): the
//! published target and drafter as headers over an all-zero payload.
use super::{admission, draft, engine::Engine, prefix::{Placement, Prefix, Snapshots}, serve::{drafter_report, reconcile_runtime_inventory, sidecar_owner_accounting}};
use crate::shared::{prefix::{budget::HostMemory, HostCopyEngine, PrefixArgs}, token_io::SelectPlacement};
use anyhow::{Context, Result};
use clap::Parser;
use cuteafd_core::WindowedPlaneKvLayout as Ring;
use cuteafd_engine::prefix::{After, PrefixCache, PrefixConfig, PrefixFamily, SnapshotKind};
use cuteafd_ffi::{native_library_lifetime_fixture::Fixture, NativeLibrary};
use cuteafd_loader_lfm3::families::lfm3::{cache::KvFormats, draft::{DraftRequest, Drafter}, programs, testing, Config};
use cuteafd_loader_placement::{placement, placement::planner as p, plan::Checkpoint};

#[derive(Parser)]
struct Cli {
    #[command(flatten)]
    prefix: PrefixArgs,
}

/// Every ring format `DRAFT_KV_CACHE` can name: the plan charges the format that is set and the engine allocates it,
/// ring by ring, and the formats differ in bytes, so one cannot stand in for another.
#[test]
fn the_engine_keeps_the_drafter_the_plan_admitted_owner_by_owner() -> Result<()> {
    let rings = [Ring::Fp8, Ring::Bf16, Ring::I8].map(|format| Ok((format, planned_and_kept(format, 4, 64)?)))
        .into_iter().collect::<Result<Vec<_>>>()?;
    let bytes = |format: Ring| rings.iter().find(|(ring, _)| *ring == format).unwrap().1;
    assert!(bytes(Ring::Fp8) != bytes(Ring::Bf16) && bytes(Ring::I8) != bytes(Ring::Bf16)
        && bytes(Ring::I8) != bytes(Ring::Fp8), "{rings:?}");
    // #1542: 128 verify rows and CONCURRENCY=64 (32-sequence native draft batch) reconcile every owner byte-exact.
    let wide_rings = planned_and_kept(Ring::Fp8, 64, 128)?;
    assert_eq!(wide_rings, bytes(Ring::Fp8) * 16, "64 context slots scale the FP8 draft rings 16x from 4 slots");
    Ok(())
}

/// The server names the drafter it runs, with its card and its admitted bytes, and has nothing to warn about.
fn reports_the_drafter(plan: &p::ResolvedPlan, weights: u64) -> Result<()> {
    use crate::shared::draft::report::{resolve_serving, Kind, Placement, Rank};
    let layout = drafter_report(&[0], plan)?;
    assert_eq!((layout.kind, layout.placement, layout.lead), (Kind::Dflash2, Some(Placement::Whole), Some(Rank::CudaRank(0))));
    let owners: u64 = plan.facts.allocations.iter().filter(|owner| owner.view.is_none()
        && owner.category == cuteafd_core::memory_layout::Category::Drafter
        && owner.lifetime.contains(p::Phase::Ready, plan.facts.phase_order))
        .map(|owner| owner.bytes).sum();
    let [bytes] = layout.arena_bytes[..] else { anyhow::bail!("one card: {:?}", layout.arena_bytes) };
    assert!(owners > weights && (owners..owners + (32 << 20)).contains(&bytes), "{bytes} reported, {owners} admitted");
    let draft = cuteafd_bench::report::Setting { name: "draft".into(), value: Some("/hf/LFM3-1.7B-DFlash2".into()),
        default: None, source: "cli".into() };
    let mut context = cuteafd_bench::context::ServerContext { family: Some("lfm3".into()), settings: vec![draft],
        ..Default::default() };
    assert!(resolve_serving(&context, None).1.is_some(), "a start that publishes nothing is warned about");
    context.drafter = Some(layout.clone());
    assert_eq!(resolve_serving(&context, None), (layout, None));
    // The start itself publishes it.
    assert!(include_str!("serve.rs").split("mod tests {").next().unwrap()
        .contains("report::publish(drafter_report(&devices, &admitted.plan)?)"));
    Ok(())
}

/// A launch with the drafter up to its engine.
struct Launch<'e, 'a> {
    library: &'a NativeLibrary,
    drafter: &'e Drafter,
    admitted: &'e admission::Admitted,
    engine: &'e Engine<'a>,
}

/// Admission and engine with the drafter's rings stored as `kv_cache`, a context and a pool of so many tokens and the prefix cache of
/// `flags`, for `test`. With `bytes` the fixture's memory is real and copies move its bytes.
fn launch<T>(kv_cache: Ring, slots: usize, head_rows: usize, [context, pool]: [u64; 2], flags: &[&str], bytes: bool,
    test: impl FnOnce(Launch<'_, '_>) -> Result<T>) -> Result<T> {
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    if bytes { fixture.immediate_copies(&library)?; } else { fixture.extent_only(&library)?; }
    fixture.quiet_events(&library, true)?;
    fixture.configure_memory(&library, 0, 96usize << 30)?;
    fixture.configure_device_flags(&library, 0)?;
    let root = tempfile::tempdir_in(fixture.directory())?;
    let (target, snapshot) = (root.path().join("target"), root.path().join("drafter"));
    testing::write_target(&target);
    testing::write_drafter(&snapshot, &cuteafd_loader_plan::draft_physical::lfm3_drafter_config());
    let manifest = programs::synthetic_drafter_manifest(head_rows, 4096);
    fixture.register_programs(&library, manifest["programs"].as_array().context("programs")?)?;
    fixture.accept_program_launches(&library)?;
    let scratch = manifest["programs"].as_array().context("programs")?.iter()
        .filter(|entry| entry["name"].as_str().is_some_and(|name| name.starts_with("lfm3_tp1_")))
        .filter_map(|entry| entry["scratch_bytes_at_capacity"]["scratch"].as_u64()).max().context("native scratch")? as usize;
    let programs = library.programs()?.with_manifest_value(manifest)?;

    let checkpoint = Checkpoint::open(&target)?;
    let cfg = Config::parse(&checkpoint)?;
    let formats = KvFormats::default();
    let mut prefix = Cli::try_parse_from(["lfm3"].iter().chain(flags))?.prefix;
    prefix.resolve_entries(slots);
    let drafter = Drafter::open_at(&cfg, &target, &DraftRequest { snapshot: &snapshot, ranks: 1, context_slots: slots,
        sequences: cuteafd_loader_lfm3::families::lfm3::draft::batch_sequences(slots), fp8: None, kv_cache,
        prefix_rings: prefix.keeps_draft_for("lfm3"), sms: library.sm_count()? })?;
    let graphs = [placement::graph_reserve::disabled(0)];
    let admitted = cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| admission::solve(&checkpoint,
        admission::Settings { formats, context: p::Context::pinned(context), pool: Some(pool), slots, rows: 256,
            head_rows, prefix: &prefix, selector: SelectPlacement::Device, graphs: &graphs, drafter: Some(&drafter) },
        &[(90 << 30, 96 << 30)], None, HostMemory { total: 128 << 30, available: 96 << 30 }, scratch))?;

    let mut engine = Engine::open(&programs, &checkpoint, &[0], formats, &admitted.capacity, false)?;
    // Static sidecar admission must follow the actual vocabulary handle, even with graphs
    // disabled. Neither the plan nor attaching a recorded drafter initializes cuBLAS.
    let sidecar = |engine: &Engine<'_>| {
        sidecar_owner_accounting(&admitted.plan, &graphs, &engine.ranks[0], None, None)
    };
    assert!(!sidecar(&engine).pre_primary_cublas_initialized);
    // Recorded: the weights' payload is not read. A real load then runs the drafter once on zeros, which allocates
    // its workspace and the staging of its ordered uploads; the fixture computes nothing, so both are made directly.
    crate::shared::experts::rtx::dense::recording(|| engine.attach_drafter(&programs, &drafter, false))?;
    assert!(!sidecar(&engine).pre_primary_cublas_initialized);
    let lead = &engine.ranks[0];
    lead.stream.device.run(|| {
        let common = &lead.spec.as_ref().context("drafter attached")?.drafter;
        *common.workspace.borrow_mut() = Some(common.workspace(drafter.capacity.max_batch_sequences)?);
        common.prime_metadata()
    })?;
    let accounting = sidecar(&engine);
    assert!(accounting.pre_primary_cublas_initialized);
    assert_eq!((accounting.device, accounting.other_bytes), (0, 0));
    assert_eq!(accounting.pre_primary_baseline_bytes, accounting.total_bytes());
    test(Launch { library: &library, drafter: &drafter, admitted: &admitted, engine: &engine })
}

/// Admission, engine, drafter and reconciliation with the drafter's rings stored as `kv_cache`; the bytes of its ten
/// rings, which are the same in the plan and on the card.
fn planned_and_kept(kv_cache: Ring, slots: usize, head_rows: usize) -> Result<u64> {
    let entries = slots.to_string();
    launch(kv_cache, slots, head_rows, [8192, 32768], &["--host-cache-bytes", "0", "--prefix-cache-entries", &entries], false, reconciled)
}

fn reconciled(Launch { drafter, admitted, engine, .. }: Launch<'_, '_>) -> Result<u64> {
    reports_the_drafter(&admitted.plan, drafter.weight_bytes())?;
    let receipts = engine.inventory(&[0])?.receipts;
    let planned = &admitted.plan.facts.allocations;
    reconcile_runtime_inventory(planned, &receipts)?;

    // Not only the same owners: each drafter owner the engine keeps on the card has the plan's bytes, and together
    // they are the bulk of what the drafter adds.
    let kept: Vec<_> = receipts.iter().map(|receipt| &receipt.allocation)
        .filter(|owner| owner.view.is_none() && owner.location.domain == p::Domain::Device
            && (owner.id.starts_with("lfm3.draft.") || owner.id.starts_with("lfm3/draft/") || owner.id.contains("lfm3.r0.conv-")))
        .collect();
    assert!(kept.len() > 10, "{:?}", kept.iter().map(|owner| &owner.id).collect::<Vec<_>>());
    for owner in &kept {
        let id = owner.id.strip_prefix("lfm3.retained.").unwrap_or(&owner.id);
        let admitted = planned.iter().find(|planned| planned.id == id && planned.view.is_none())
            .with_context(|| format!("{id} is kept and not planned"))?;
        assert_eq!((admitted.bytes, admitted.location), (owner.bytes, owner.location), "{id}");
    }
    for name in ["lfm3/draft/0", "lfm3.draft.layer.0.k_ring", "lfm3.draft.taps", "lfm3.retained.lfm3.r0.conv-replay",
        "lfm3.retained.lfm3.r0.conv-commit"] {
        assert!(kept.iter().any(|owner| owner.id == name), "{name} in {:?}", kept.iter().map(|owner| &owner.id).collect::<Vec<_>>());
    }
    let bytes: u64 = kept.iter().map(|owner| owner.bytes).sum();
    assert!(bytes > drafter.weight_bytes(), "{bytes} against {} of weights", drafter.weight_bytes());

    // Drift is found in both directions and by bytes.
    let drift = |change: &dyn Fn(&mut Vec<p::Allocation>)| {
        let mut planned = planned.clone();
        change(&mut planned);
        reconcile_runtime_inventory(&planned, &receipts).unwrap_err().to_string()
    };
    let ring = "lfm3.draft.layer.0.k_ring";
    assert!(drift(&|plan| plan.retain(|owner| owner.id != ring)).contains(ring), "kept and not admitted");
    assert!(drift(&|plan| plan.iter_mut().filter(|owner| owner.id == ring).for_each(|owner| owner.bytes += 4096)).contains(ring));
    assert!(drift(&|plan| plan.iter_mut().filter(|owner| owner.id == "lfm3.r0.conv-replay").for_each(|owner| owner.bytes *= 2))
        .contains("conv-replay"));
    assert!(drift(&|plan| { let mut extra = plan.iter().find(|owner| owner.id == ring).unwrap().clone();
        extra.id = "lfm3.draft.layer.9.k_ring".into(); plan.push(extra); }).contains("layer.9.k_ring"), "admitted and not kept");
    let ring_bytes = |owners: &mut dyn Iterator<Item = &p::Allocation>| owners
        .filter(|owner| owner.view.is_none() && owner.id.starts_with("lfm3.draft.layer.") && owner.id.ends_with("_ring"))
        .map(|owner| owner.bytes).collect::<Vec<_>>();
    let (in_plan, on_card) = (ring_bytes(&mut planned.iter()), ring_bytes(&mut kept.iter().copied()));
    assert_eq!(in_plan.len(), 10, "K and V rings of five layers");
    assert_eq!(in_plan.iter().sum::<u64>(), on_card.iter().sum::<u64>());
    assert_eq!(on_card.len(), 10);
    Ok(in_plan.iter().sum())
}

/// 64 requests draft in batches of 32: every owner of the drafter is planned and kept with the same bytes, and the rings
/// are those of 64 slots.
#[test]
fn the_engine_keeps_what_the_plan_admitted_at_64_requests() -> Result<()> {
    assert_eq!(planned_and_kept(Ring::Fp8, 64, 64)?, planned_and_kept(Ring::Fp8, 4, 64)? * 16);
    Ok(())
}

/// Bytes that differ by request, ring and place, and are never zero.
fn pattern(request: usize, bytes: usize) -> Vec<u8> {
    (0..bytes).map(|i| ((i * 7 + (i >> 11) * 13 + request * 101) % 251) as u8 + 1).collect()
}

/// One card's prefix cache as the server makes it, and the drafter's rings behind it.
struct Rings<'e, 'a> {
    library: &'a NativeLibrary,
    engine: &'e Engine<'a>,
    prefix: Prefix<'a>,
    cache: Snapshots<'a>,
}

impl Rings<'_, '_> {
    fn write(&self, slot: usize, bytes: &[u8]) -> Result<()> {
        let mut at = 0;
        for plane in self.prefix.drafter.as_ref().context("drafter")?.gqa_window_planes(slot)? {
            self.library.copy_h2d(plane, &bytes[at..at + plane.bytes])?;
            at += plane.bytes;
        }
        anyhow::ensure!(at == bytes.len(), "{at} ring bytes");
        Ok(())
    }

    fn read(&self, slot: usize) -> Result<Vec<u8>> {
        self.prefix.copies.read(&self.prefix.drafter.as_ref().context("drafter")?.gqa_window_planes(slot)?)
    }

    /// The drafter's record of `slot` once it has read `rows` in one run. The fixture has none of its kernels; what its
    /// updates write into the record is tested beside `RingSpans`.
    fn has_read(&self, slot: usize, rows: std::ops::Range<usize>) -> Result<()> {
        self.prefix.drafter.as_ref().context("drafter")?.restore_context(slot, Some((rows.start, rows.end)), || Ok(()))
    }

    fn cold(&mut self, slot: usize, rows: usize) -> Result<Placement> {
        let mut placement = self.cache.admit_cold(&self.prefix, rows, rows, |pages| Placement { pages, slot, len: 0 })?.placement;
        placement.len = rows;
        Ok(placement)
    }

    /// Marks the request `tokens` in `placement` and ends it.
    fn mark(&mut self, tokens: &[u32], placement: &Placement) -> Result<()> {
        assert!(self.cache.capture(&self.prefix, SnapshotKind::Turn, tokens, placement, After::from_logits(&[1.0, 0.0], true))?);
        Ok(self.cache.release(&self.prefix, &placement.pages)?)
    }

    /// Takes every snapshot off the card, so that the next hit finds its pages in main memory too.
    fn leave_the_card(&mut self) -> Result<()> {
        self.cache.clear(&self.prefix)?;
        self.cache.tick();
        Ok(())
    }

    /// A follow-up of `tokens` in `slot`: where it goes on, and whether its mark came from main memory.
    fn follow_up(&mut self, tokens: &[u32], slot: usize) -> Result<(Placement, bool)> {
        let next = tokens.iter().copied().chain([7, 8, 9]).collect::<Vec<_>>();
        let admitted = self.cache.admit(&self.prefix, &next, next.len() + 64, false, |pages| Placement { pages, slot, len: 0 })?;
        assert_eq!((admitted.resume, admitted.placement.len), (tokens.len(), tokens.len()));
        Ok((admitted.placement, admitted.source.context("source")?.host))
    }
}

/// A server with `prefix_draft` whose memory is real, with a host tier or without one.
fn with_rings(kv_cache: Ring, head_rows: usize, host_tier: bool, prefix_draft: &str, test: impl FnOnce(&mut Rings<'_, '_>, usize, &admission::Admitted) -> Result<()>)
    -> Result<()> {
    with_rings_and_pool(kv_cache, head_rows, [8192, 16384], host_tier, prefix_draft, test)
}

fn with_rings_and_pool(kv_cache: Ring, head_rows: usize, size: [u64; 2], host_tier: bool, prefix_draft: &str,
    test: impl FnOnce(&mut Rings<'_, '_>, usize, &admission::Admitted) -> Result<()>) -> Result<()> {
    // Main memory is taken in chunks of 256 MiB: 128,000 rows need four, and their mark a fifth.
    let host_bytes = if size[0] > 8192 { "2147483648" } else { "1073741824" };
    launch(kv_cache, 3, head_rows, size, &["--prefix-cache-entries", "8", "--host-cache-bytes", if host_tier { host_bytes } else { "0" }, "--host-cache-min-tokens", "1",
        "--prefix-draft", prefix_draft], true, |Launch { library, drafter, admitted, engine }| {
        let prefix = engine.prefix()?;
        let cache = &engine.ranks[0].cache;
        let owners = std::iter::once(cache.paged.clone()).chain(cache.marks.iter().cloned()).collect();
        assert_eq!(admitted.host.is_some(), host_tier);
        let host = admitted.host.clone().map(|config| HostCopyEngine::registered_owned(library, owners).map(|copy| (config, copy))).transpose()?;
        let snapshots = PrefixCache::new(prefix.layout(), PrefixConfig { entries: 8, mark_slots: admitted.capacity.marks,
            keep_logits: true, min_tokens: 1 }, host)?;
        test(&mut Rings { library, engine, prefix, cache: snapshots }, drafter.mark_rings, admitted)
    })
}

/// #1583: a follow-up has the rings its snapshot was made of, byte for byte, from the card and from main memory, in every
/// ring format: without a host tier the marks stay on the card, with one they are in main memory. The plan counts them in each mark, and every other request's rings stay as they are.
#[test]
fn a_follow_up_has_the_rings_of_its_snapshot_from_card_and_main_memory() -> Result<()> {
    for (host_tier, (format, head_rows, ring_bytes)) in [false, true].into_iter().flat_map(|tier| [(Ring::Fp8, 64, 10_813_440), (Ring::Bf16, 64, 20_971_520), (Ring::I8, 64, 11_141_120),
        (Ring::Fp8, 128, 10_813_440)].map(|case| (tier, case))) {
        with_rings(format, head_rows, host_tier, if host_tier { "auto" } else { "on" }, |rings, mark_rings, admitted| {
            assert_eq!(mark_rings, ring_bytes, "{format:?}");
            let layout = &rings.engine.ranks[0].cache.layout;
            assert_eq!((admitted.capacity.mark_rings, layout.mark_rings), (mark_rings, mark_rings));
            let planned = admitted.plan.facts.allocations.iter().find(|owner| owner.id == "lfm3.r0.marks").context("marks owner")?;
            assert_eq!(planned.bytes as usize, admitted.capacity.marks * layout.mark_bytes);
            assert_eq!(rings.prefix.layout().mark_bytes, layout.mark_bytes);

            // Shorter than the sliding window, longer than it, and longer than the rings.
            for (turn, len) in [75, 700, 2500].into_iter().enumerate() {
                let tokens: Vec<u32> = (0..len as u32).map(|token| token + 1000 * turn as u32).collect();
                let (kept, others) = (pattern(turn, mark_rings), pattern(9, mark_rings));
                let source = rings.cold(0, len)?;
                rings.has_read(0, 0..len)?;
                rings.write(0, &kept)?;
                rings.write(2, &others)?;
                rings.mark(&tokens, &source)?;
                // The slot goes to another request: its rings are written over, and it does not inherit their record.
                let next = rings.cold(0, 64)?;
                assert_eq!(rings.prefix.ring_span(&next, len)?, None);
                rings.write(0, &others)?;
                rings.cache.release(&rings.prefix, &next.pages)?;
                for pages_too in if host_tier { &[false, true][..] } else { &[false] } {
                    if *pages_too { rings.leave_the_card()?; }
                    rings.write(1, &others)?;
                    let (placement, host) = rings.follow_up(&tokens, 1)?;
                    assert_eq!(host, host_tier, "{format:?} at {len}");
                    assert_eq!(rings.prefix.ring_span(&placement, len)?, Some((len.saturating_sub(2048), len)));
                    assert!(rings.read(1)? == kept, "{format:?} at {len}, host {host_tier}, pages {pages_too}: other ring bytes");
                    assert!(rings.read(0)? == others && rings.read(2)? == others, "a restore wrote another request's rings");
                    // It drafts from the kept rows on, once a row of its own has come in.
                    let mut seq = crate::shared::draft::state::DraftState::default();
                    draft::restored(&mut seq, len, rings.prefix.ring_span(&placement, len)?);
                    assert_eq!((seq.ready, seq.valid_from), (false, len.saturating_sub(2048)));
                    seq.extend(len, Some(7));
                    assert_eq!((seq.ready, seq.valid_from), (true, len.saturating_sub(2048)));
                    rings.cache.release(&rings.prefix, &placement.pages)?;
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// A mark whose request has rows the drafter has not read, has no drafter, or is past the drafter's last position is
/// kept without rings (#1589): its follow-up starts cold and never finds rows of someone else.
#[test]
fn a_mark_the_drafter_has_not_read_up_to_has_no_rings() -> Result<()> {
    for host_tier in [false, true] { with_rings(Ring::Fp8, 64, host_tier, "on", |rings, mark_rings, _| {
        let others = pattern(9, mark_rings);
        let positions = rings.engine.ranks[0].spec.as_ref().context("drafter")?.positions;
        assert_eq!(positions, 128_000);
        assert_eq!(draft::prefill_context(0, positions - 2, 5, positions).len(), 2, "rows from {positions} on are not read");
        // Read up to a row before the mark, nothing, only the rows after a gap, or all.
        let len = 300;
        for (turn, (read, kept)) in [(Some(0..len - 1), None), (None, None), (Some(120..len), Some((120, len))), (Some(0..len), Some((0, len)))]
            .into_iter().enumerate() {
            let tokens: Vec<u32> = (0..len as u32).map(|token| token + 1000 * turn as u32).collect();
            // The request before it in this slot had read exactly as far.
            let before = rings.cold(0, len)?;
            rings.has_read(0, 0..len)?;
            rings.cache.release(&rings.prefix, &before.pages)?;
            let source = rings.cold(0, len)?;
            if let Some(rows) = read { rings.has_read(0, rows)?; }
            rings.write(0, &pattern(turn, mark_rings))?;
            assert_eq!(rings.prefix.ring_span(&source, len)?, kept);
            rings.mark(&tokens, &source)?;
            for pages_too in if host_tier { &[false, true][..] } else { &[false] } {
                if *pages_too { rings.leave_the_card()?; }
                rings.has_read(1, 0..len)?;
                rings.write(1, &others)?;
                let (placement, host) = rings.follow_up(&tokens, 1)?;
                assert_eq!((host, rings.prefix.ring_span(&placement, len)?), (host_tier, kept));
                assert!(rings.read(1)? == if kept.is_some() { pattern(turn, mark_rings) } else { others.clone() });
                if kept.is_none() {
                    let mut seq = crate::shared::draft::state::DraftState::default();
                    draft::restored(&mut seq, len, None);
                    seq.extend(len, Some(7));
                    assert_eq!((seq.ready, seq.valid_from), (true, len), "cold from the restored row on");
                    // Its own rows after the restore make the next mark whole from there.
                    rings.has_read(1, len..len + 40)?;
                    assert_eq!(rings.prefix.ring_span(&placement, len + 40)?, Some((len, len + 40)));
                }
                rings.cache.release(&rings.prefix, &placement.pages)?;
            }
        }
        Ok(())
    })?; }
    Ok(())
}

/// The drafter reads rows up to 127,999. A mark at 128,000 still has its rings. One a row later has none: the target
/// comes back as it was, and the drafter starts cold, with no block left that it could draft.
#[test]
fn a_mark_past_the_drafters_last_position_restores_the_target_alone() -> Result<()> {
    for host_tier in [false, true] {
        with_rings_and_pool(Ring::Fp8, 64, [131_072, 163_840], host_tier, "on", |rings, mark_rings, _| {
            let spec = rings.engine.ranks[0].spec.as_ref().context("drafter")?;
            let (positions, block) = (spec.positions, spec.block());
            let cache = std::rc::Rc::clone(&rings.engine.ranks[0].cache);
            for (turn, (len, kept)) in [(128_000, Some((125_952, 128_000))), (128_001, None)].into_iter().enumerate() {
                let tokens: Vec<u32> = (0..len as u32).map(|token| token % 1000 + 1000 * turn as u32).collect();
                let source = rings.cold(0, len)?;
                // What the last prefill call, of 2,048 rows and more, gives the drafter to read.
                let rows = draft::prefill_context(0, 125_000, len - 125_000, positions);
                assert_eq!(rows.last().context("rows")?.position, 127_999);
                rings.has_read(0, rows[0].position..128_000)?;
                rings.write(0, &pattern(turn, mark_rings))?;
                let state = |slot: usize| -> Result<Vec<_>> { cache.layout.mark_copies(slot, len)?.into_iter()
                    .map(|(live, _)| crate::shared::prefix::view(cache.live.buffer, live.start, live.len())).collect() };
                for (n, part) in state(0)?.into_iter().enumerate() { rings.library.copy_h2d(part, &pattern(turn + n, part.bytes))?; }
                let target = rings.prefix.copies.read(&state(0)?)?;
                rings.mark(&tokens, &source)?;
                for pages_too in if host_tier { &[false, true][..] } else { &[false] } {
                    if *pages_too { rings.leave_the_card()?; }
                    // Another request in that slot had read just as far.
                    rings.has_read(1, 125_952..len)?;
                    rings.write(1, &pattern(9, mark_rings))?;
                    let (placement, host) = rings.follow_up(&tokens, 1)?;
                    assert_eq!((host, rings.prefix.ring_span(&placement, len)?), (host_tier, kept), "at {len}, pages {pages_too}");
                    assert!(rings.prefix.copies.read(&state(1)?)? == target, "another target state at {len}");
                    assert!(rings.read(1)? == pattern(if kept.is_some() { turn } else { 9 }, mark_rings), "other ring bytes at {len}");
                    let mut seq = crate::shared::draft::state::DraftState::default();
                    draft::restored(&mut seq, len, rings.prefix.ring_span(&placement, len)?);
                    assert_eq!((seq.ready, seq.valid_from), (false, kept.map_or(len, |(first, _)| first)));
                    assert_eq!(cuteafd_loader_lfm3::families::lfm3::draft::drafts_at(len, block, positions), 0);
                    rings.cache.release(&rings.prefix, &placement.pages)?;
                }
                rings.cache.clear(&rings.prefix)?;
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// `KV_TIER=host-ddr5` moves whole marks, and with them the rings and what they hold.
#[test]
fn a_vaulted_snapshot_brings_its_rings_back() -> Result<()> {
    use crate::shared::kv_paging::{build_shared_kv_tier_runtime, BeginRestoreOutcome, EvictStepResult, RestoreCompletion};
    use cuteafd_engine::{prefix::{RestoreCandidate, RestoreContext, RestorePlan}, reserve::{KvReserve, ReserveConfig}};
    with_rings(Ring::Fp8, 64, true, "auto", |rings, mark_rings, admitted| {
        let args = Cli::try_parse_from(["lfm3", "--prefix-cache-entries", "8", "--host-cache-bytes", "1073741824", "--kv-tier", "host-ddr5"])?.prefix;
        let cache = &rings.engine.ranks[0].cache;
        let owners = std::iter::once(cache.paged.clone()).chain(cache.marks.iter().cloned()).collect();
        let copy = HostCopyEngine::registered_owned(rings.library, owners)?;
        let host = HostCopyEngine::prepare_for_kv_tier(args.kv_tier, Some((admitted.host.clone().context("host tier")?, copy)))?;
        rings.cache = PrefixCache::new(rings.prefix.layout(), PrefixConfig { entries: 8, mark_slots: admitted.capacity.marks,
            keep_logits: true, min_tokens: 1 }, host)?;
        let mut tier = build_shared_kv_tier_runtime(&args, &rings.prefix, &mut rings.cache)?.context("KV tier")?;
        for (turn, read) in [Some(0..700), None].into_iter().enumerate() {
            let tokens: Vec<u32> = (0..700).map(|token| token + 1000 * turn as u32).collect();
            let source = rings.cold(0, tokens.len())?;
            rings.write(0, &pattern(turn, mark_rings))?;
            if let Some(rows) = read.clone() { rings.has_read(0, rows)?; }
            rings.mark(&tokens, &source)?;
            let pages = rings.prefix.layout().pages;
            let mut left = EvictStepResult::InProgress;
            for _ in 0..32 {
                left = tier.ensure_free_pages(&mut rings.cache, &rings.prefix, pages, None)?;
                if left != EvictStepResult::InProgress { break; }
                tier.poll_and_step(&mut rings.cache, &rings.prefix)?;
            }
            assert_eq!(left, EvictStepResult::Sufficient);

            // The slot it comes back in has the rings and the record of another request.
            rings.write(1, &pattern(9, mark_rings))?;
            rings.has_read(1, 0..700)?;
            let query: Vec<u32> = tokens.iter().copied().chain([7]).collect();
            let hit = tier.match_vaulted_prefix(&query, &[], true, &rings.prefix.record_format(), None).context("vaulted snapshot")?;
            let mut reserve = KvReserve::new(ReserveConfig::new(64, 0, -1, 1024).unwrap(), 64);
            let lease = reserve.lease(query.len(), 16, 1, 1024).unwrap();
            let BeginRestoreOutcome::Admitted { conversation_id, mut placement, .. } = tier.begin_vaulted_restore(&mut rings.cache,
                &rings.prefix, &mut reserve, &[], &lease, None, false, hit.snapshot_id, |pages| Placement { pages, slot: 1, len: 0 })?
                else { anyhow::bail!("not admitted") };
            let mut ready = None;
            for _ in 0..8 {
                ready = tier.poll_and_step(&mut rings.cache, &rings.prefix)?.completions.into_iter().next();
                if ready.is_some() { break; }
            }
            let Some(RestoreCompletion::Ready { resume, meta, .. }) = ready else { anyhow::bail!("no restore") };
            let plan = RestorePlan::under(rings.cache.layout().reuse(), RestoreCandidate { common: resume, snapshot_end: resume,
                target_end: query.len(), resume, media: &[], saved_media: &[] });
            tier.apply_ready_restore(conversation_id, &mut rings.cache, &rings.prefix, &mut placement, meta.as_ref(), &plan,
                &RestoreContext { native_tokens: &query, media: &[], approximate_from: None })?;
            assert_eq!((resume, rings.prefix.ring_span(&placement, 700)?), (700, read.as_ref().map(|rows| (rows.start, rows.end))));
            assert!(rings.read(1)? == pattern(if read.is_some() { turn } else { 9 }, mark_rings));
            rings.cache.release(&rings.prefix, &placement.pages)?;
        }
        Ok(())
    })
}

/// `PREFIX_DRAFT=off`, and `auto` without a host tier: marks, their plan, their owners and the snapshots' identity are
/// those of the target alone.
#[test]
fn without_prefix_draft_marks_are_those_of_the_target() -> Result<()> {
    let marks = |flags: &[&str]| launch(Ring::Fp8, 4, 64, [8192, 32768], flags, false, |Launch { drafter, admitted, engine, .. }| {
        let owned = admitted.plan.facts.allocations.iter().find(|owner| owner.id == "lfm3.r0.marks").map_or(0, |owner| owner.bytes);
        let prefix = engine.prefix()?;
        Ok((drafter.mark_rings, admitted.capacity.marks, owned as usize, prefix.layout().mark_bytes,
            prefix.record_format() == engine.ranks[0].cache.layout.identity))
    });
    let entries = ["--prefix-cache-entries", "4"];
    let with = |more: &[&'static str]| [&entries[..], more].concat();
    let host = ["--host-cache-bytes", "1073741824"];
    let off = marks(&with(&["--host-cache-bytes", "0", "--prefix-draft", "off"]))?;
    let (0, slots, owned, target, true) = off else { panic!("{off:?}") };
    assert_eq!(owned, slots * target);
    assert_eq!(marks(&with(&["--host-cache-bytes", "0"]))?, off, "auto without a host tier");
    let off_host = marks(&with(&[&host[..], &["--prefix-draft", "off"]].concat()))?;
    assert_eq!((off_host.0, off_host.3, off_host.4), (0, target, true));
    // On: every mark grows by the rings, on the card alone and with the host tier.
    for more in [vec!["--host-cache-bytes", "0", "--prefix-draft", "on"], host.to_vec(), [&host[..], &["--prefix-draft", "on"]].concat()] {
        let (rings, slots, owned, mark, same) = marks(&with(&more))?;
        assert_eq!((rings, mark, owned, same), (10_813_440, target + rings, slots * mark, false), "{more:?}");
    }
    assert_eq!(marks(&["--prefix-cache-entries", "0", "--host-cache-bytes", "0", "--prefix-draft", "on"])?.0, 0, "no entries, no marks");
    Ok(())
}
