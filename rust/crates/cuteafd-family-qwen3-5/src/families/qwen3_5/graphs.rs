//! Captures borrow only engine-owned weights, state and planes. Uploads and tap
//! scatters remain ordered eager work outside each complete layer segment.
use super::*;
use crate::shared::decode_graph::{GraphBank, GraphOwner, device::{self, Basis, Cycle, Preference, Site}};
use cuteafd_loader_qwen3_5::{serving_capacity::qwen35_graphs, serving_capacity::qwen35_graphs::Geometry};
use std::{cell::{Cell, RefCell}, rc::Rc};

pub struct GraphBypass {
    ready: Rc<Cell<bool>>,
    previous: bool,
}

impl Drop for GraphBypass {
    fn drop(&mut self) { self.ready.set(self.previous); }
}

impl GraphBypass {
    fn new(ready: &Rc<Cell<bool>>) -> Self {
        Self { previous: ready.replace(false), ready: ready.clone() }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct Key {
    segment: usize,
    rows: usize,
    table_stride: usize,
    spec: bool,
}

impl Key {
    fn for_step(segment: usize, step: &Step) -> Self {
        // Dense Qwen captures the actual rows, never a rounded row bucket.
        // Width promotion will require its own measured reserve inventory.
        Self { segment, rows: step.rows, table_stride: step.table_stride, spec: step.speculative }
    }
}

type Executable<'a> = GraphOwner<'a, ()>;

pub(super) struct Graphs<'a> {
    bank: RefCell<GraphBank<Key, Executable<'a>>>,
    variant: String,
    pub(super) enabled: bool,
    capture_ready: Rc<Cell<bool>>,
    warming: std::cell::Cell<bool>,
}

impl<'a> Graphs<'a> {
    pub(super) fn new(device: Device<'a>, variant: String, enabled: bool) -> Result<Self> {
        let reserve = qwen35_graphs::configured_reserve(&variant, enabled)?;
        let mut bank = GraphBank::new();
        bank.attach_device(device.library, device.id, reserve.bytes, Site {
            name: "qwen3_5.segment", cycle: Cycle::Other, preference: Preference::Adaptive,
            bootstrap: qwen35_graphs::BOOTSTRAP_BYTES, basis: Basis::Bytes,
            spans_devices: super::super::graph_sites::spans("qwen3_5.segment", false),
        })?;
        device::set_reserve_policy(device.id, reserve)?;
        tracing::warn!(%variant, reserve = reserve.bytes,
            "Dense Qwen graph cache uses uncalibrated byte basis");
        if enabled && qwen35_graphs::layout(&variant).is_none() {
            tracing::info!(%variant, reserve = reserve.bytes, source = reserve.source,
                "Dense Qwen layout has no trace inventory: unpinned lazy capture within the family × ranks envelope");
        }
        Ok(Self { bank: RefCell::new(bank), variant,
            enabled,
            capture_ready: Rc::new(Cell::new(false)), warming: std::cell::Cell::new(false) })
    }

    pub(super) fn cycle(&self, speculative: bool) {
        self.bank.borrow_mut().cache_cycle(if self.warming.get() { Cycle::Other }
            else if speculative { Cycle::Verify } else { Cycle::Decode });
    }

    pub(super) fn prefill(&self) { self.bank.borrow_mut().cache_cycle(Cycle::Prefill); }
}

// Traces cover the compiled envelope. Only prewarm exact keys that the
// scheduler can submit under this launch's (possibly narrower) row budget.
fn prewarm_entries(variant: &str, decode: DecodeShape) -> impl Iterator<Item = Geometry> + use<> {
    qwen35_graphs::layout(variant).into_iter()
        .flat_map(|layout| layout.entries.iter().copied())
        .filter(move |entry| decode.exact_graph_rows().contains(&entry.rows))
}

// Pair opposite widths to keep each graph working set bounded. Every
// schedule consumes the same window with a suffix after its last commit.
fn head_schedules(rows: usize, width: usize) -> Result<Vec<Vec<usize>>> {
    ensure!(matches!(width, 64 | 128), "unsupported dense head sweep width {width}");
    let mut schedules = Vec::new();
    for start in (1..=width / 2).step_by(13) {
        let mut steps: Vec<_> = (start..=(start + 12).min(width / 2))
            .flat_map(|n| [width + 1 - n, n]).collect();
        let used = steps.iter().sum::<usize>();
        ensure!(rows > used, "dense head sweep requires more than {used} real window rows");
        steps.extend((used..rows).step_by(width).map(|i| (rows - i).min(width)));
        schedules.push(steps);
    }
    Ok(schedules)
}

fn logits_sha256(digest: &[u8]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_cpu_decode_exact_graph_keys_keep_shipping_guard() {
        use cuteafd_loader_qwen3_5::placement::families::qwen3_5::decode::DecodeShape;
        for budget in [64, 65, 96, 128] {
            let shape = DecodeShape::for_rows(budget).unwrap();
            let mut keys = std::collections::HashSet::new();
            for rows in shape.exact_graph_rows() {
                let step = Step { rows, capacity: shape.capacity().rows(), table_stride: 1,
                    splits: 1, speculative: true };
                assert_eq!(Key::for_step(0, &step).rows, rows);
                assert!(keys.insert(Key::for_step(0, &step)));
                // CPU geometry is not permission to launch an M128 step.
                assert_eq!(step.validate(DecodeCapacity::M64).is_ok(), budget == 64);
                assert!(step.validate(shape.capacity()).is_ok());
            }
            assert_eq!(keys.len(), budget);
        }
    }

    #[test]
    fn dense_prewarm_skips_unreachable_trace_rows_without_rounding_the_budget() {
        let variant = "h5120-l64-bf16-kvfp8-rtx1";
        let trace = &qwen35_graphs::layout(variant).unwrap().entries;
        assert!(trace.iter().any(|entry| entry.rows == 17));
        assert!(trace.iter().any(|entry| entry.rows > 17));
        for budget in [1, 17, 64] {
            let decode = DecodeShape::for_rows(budget).unwrap();
            let expected = trace.iter().copied().filter(|entry| entry.rows <= budget);
            assert!(prewarm_entries(variant, decode).eq(expected));
        }
    }

    #[test]
    fn exact_head_sweep_covers_every_width_on_both_published_windows() {
        for width in [64, 128] {
            for rows in [2448, 1974] {
                let passes = head_schedules(rows, width).unwrap();
                for steps in &passes {
                    assert_eq!(steps.iter().sum::<usize>(), rows);
                    assert!(steps.iter().all(|n| (1..=width).contains(n)));
                }
                assert!((1..=width).all(|n| passes.iter().any(|steps| steps.contains(&n))));
            }
            assert!(head_schedules(13 * (width + 1), width).is_err());
        }
    }

    #[test]
    fn golden_digest_line_is_stable_and_machine_readable() {
        assert_eq!(logits_sha256(&[0, 1, 15, 16, 255]), "00010f10ff");
        assert!(include_str!("graphs.rs").contains("dense graph golden: logits_sha256={} rows={}"));
    }

    #[test]
    fn diagnostic_counts_settle_before_sampling_both_sides() {
        let source = include_str!("graphs.rs");
        let counts = source.rsplit_once("pub fn diagnostic_graph_counts(").unwrap().1
            .split_once("pub(super) fn graph_layer(").unwrap().0;
        assert!(counts.find("self.drain()").unwrap() < counts.find("cycles.poll()").unwrap());
        assert!(counts.find("cycles.poll()").unwrap() < counts.find("device::snapshots()").unwrap());
        assert!(counts.contains("row.pending_capture == 0") && counts.contains("cycle.segments_launched"));
        assert!(counts.contains("self.devices()") && counts.contains("devices.contains(&row.device)"));
        let source = include_str!("serve.rs");
        let check = source.split_once("pub fn check_diagnostic_graph_bypass(").unwrap().1
            .split_once("pub fn new(").unwrap().0;
        assert!(check.find("reset_slot(0)").unwrap() < check.find("diagnostic_graph_counts()").unwrap());
        assert!(check.find("diagnostic_graph_counts()").unwrap() < check.find("self.score_device(").unwrap());
        assert!(check.rfind("reset_slot(0)").unwrap() < check.rfind("diagnostic_graph_counts()").unwrap());
        assert!(check.find("self.score_device(").unwrap() < check.rfind("reset_slot(0)").unwrap());
    }

    #[test]
    fn diagnostic_bypass_restores_on_error_nested_calls_and_unwind() {
        let ready = Rc::new(Cell::new(true));
        let fail = || -> Result<()> {
            let _outer = GraphBypass::new(&ready);
            assert!(!ready.get());
            {
                let _inner = GraphBypass::new(&ready);
                assert!(!ready.get());
            }
            assert!(!ready.get());
            anyhow::bail!("diagnostic failure")
        };
        assert!(fail().is_err());
        assert!(ready.get());
        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _bypass = GraphBypass::new(&ready);
            assert!(!ready.get());
            panic!("diagnostic unwind");
        })).is_err());
        assert!(ready.get());
        ready.set(false);
        drop(GraphBypass::new(&ready));
        assert!(!ready.get());
    }
}

impl DenseEngine<'_> {
    /// Only used across the synchronous single-lane diagnostic submission, with
    /// no await or callback that can start another serving round on this engine.
    pub fn bypass_graphs(&self) -> GraphBypass {
        GraphBypass::new(&self.graphs.capture_ready)
    }

    /// Qualification only. Capture totals settle on event-completed boundaries,
    /// not at enqueue; sample both sides of the diagnostic at such a boundary.
    pub fn diagnostic_graph_counts(&self) -> Result<Vec<(i32, u64, u64, u64)>> {
        self.drain()?;
        if let Some(cycles) = self.graph_cycles.borrow_mut().as_mut() { cycles.poll()?; }
        let devices = self.devices();
        let counts = device::snapshots().into_iter().filter(|row| devices.contains(&row.device)).map(|row| {
            ensure!(row.pending_capture == 0, "dense diagnostic graph accounting not settled on device {}", row.device);
            let (captures, hits, launches) = row.cycles.values().fold((0, 0, 0), |(captures, hits, launches), cycle|
                (captures + cycle.captures, hits + cycle.hits, launches + cycle.segments_launched));
            Ok((row.device, captures, hits, launches))
        }).collect::<Result<Vec<_>>>()?;
        ensure!(counts.len() == devices.len(), "dense diagnostic graph accounting missing an owned device");
        Ok(counts)
    }

    pub(super) fn graph_layer(&self, index: usize, step: &Step) -> Result<()> {
        self.enter_layer(index, step.rows)?;
        let rank = self.homes.layers[index].owner;
        let segment = || self.owner_stream(rank).device.run(|| self.layer_blocks(index)
            .run(index, &self.weights.layers[index], self.owner_planes(rank),
                self.kv[index].as_ref().map(|allocation| allocation.buffer), step));
        if !self.graphs.enabled || !self.graphs.capture_ready.get() { return segment(); }
        let stream = self.owner_stream(rank);
        let _device = stream.device.enter()?;
        let graphs = if rank == 0 { &self.graphs } else { &self.peer.as_ref().expect("admitted graph owner").graphs };
        let key = Key::for_step(index, step);
        let library = stream.device.library;
        let cached = graphs.bank.borrow_mut().cached_launch(&key).map(|exec| exec.raw);
        if let Some(raw) = cached {
            // SAFETY: all captured pointers retain the same engine-owned backing.
            return unsafe { crate::shared::decode_graph::launch(&library, raw, stream.raw, graphs.bank.borrow().launch_tally()) };
        }
        let pinned = qwen35_graphs::layout(&graphs.variant).is_some_and(|layout|
            layout.traced && layout.entries.iter().any(|entry|
                entry.pin && entry.rows == key.rows && entry.table_stride == key.table_stride && entry.spec == key.spec));
        let Some(mut ticket) = graphs.bank.borrow_mut().cache_ticket(&key, pinned, None) else {
            return segment();
        };
        // SAFETY: blocks only enqueue launches over persistent engine storage.
        if let Err(error) = unsafe { crate::shared::decode_graph::begin_capture(&library, stream.raw, &ticket) } {
            if graphs.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                tracing::warn!(%error, "Dense Qwen capture unavailable; eager fallback");
            }
            return segment();
        }
        let captured = segment();
        // SAFETY: ends capture on the same stream even when enqueue failed.
        let ended = unsafe { crate::shared::decode_graph::end_capture(&library, stream.raw, &mut ticket) };
        if let Err(error) = captured {
            graphs.bank.borrow_mut().cache_ticket_failed(ticket, ended.as_ref().err().unwrap_or(&error));
            if let Ok((raw, ..)) = ended {
                // SAFETY: this executable has never been launched.
                unsafe { let _ = library.cuda_graph_exec_destroy(raw); }
            }
            return Err(error);
        }
        let (raw, nodes, width, spans, inspection) = match ended {
            Ok(info) => info,
            Err(error) => {
                if graphs.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, "Dense Qwen instantiate unavailable; eager fallback");
                }
                return segment();
            }
        };
        // SAFETY: engine field order drains the stream, then drops graphs before backing.
        let exec = unsafe { GraphOwner::new(library, stream.device.id, raw, ())? };
        // Unknown topology or a singleton is not useful enough to retain.
        if inspection.is_some() || nodes < 2 {
            drop(exec);
            drop(ticket);
            return segment();
        }
        graphs.bank.borrow_mut().cache_commit(key, exec, ticket, nodes as u64, width, spans);
        // SAFETY: successful insertion retains the executable until a drained boundary.
        unsafe { crate::shared::decode_graph::launch(&library, raw, stream.raw, graphs.bank.borrow().launch_tally()) }
    }

    pub(super) fn begin_graph_cycle(&self) -> Result<()> {
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        // SAFETY: rank-local graph operands are persistent engine storage.
        unsafe { cycles.begin_persistent(|visit| {
            visit(self.stream.device.id, "qwen3_5.segment", false, &mut *self.graphs.bank.borrow_mut())?;
            if let Some(peer) = &self.peer { visit(peer.stream.device.id, "qwen3_5.segment", false, &mut *peer.graphs.bank.borrow_mut())?; }
            Ok(())
        }) }
    }
    pub(super) fn graph_completed(&self) -> Result<()> {
        let mut cycles = self.graph_cycles.borrow_mut();
        let Some(cycles) = cycles.as_mut() else { return Ok(()) };
        self.graphs.bank.borrow_mut().cache_tick();
        if let Some(peer) = &self.peer { peer.graphs.bank.borrow_mut().cache_tick(); }
        // SAFETY: all rank launches for the successful verify have been submitted.
        unsafe { cycles.complete()?; }
        if self.graphs.warming.get() {
            // Startup resets scratch state and samples capture growth between shapes.
            let wait = std::time::Instant::now();
            self.drain()?;
            cycles.record_drain(wait.elapsed());
            cycles.poll()?;
        }
        Ok(())
    }

    /// Qualification only: compare identical decode shapes without changing the
    /// eager evaluate path or rebuilding the engine's captured backing.
    pub fn golden_decode_graphs(&mut self, tokens: &[u32], positions: &[usize], chunk: usize, exact_head_sweep: Option<usize>)
        -> Result<Option<(f64, f64)>> {
        use crate::shared::speculation::target::{AcceptedPrefix, BlockVerifyTarget, VerifyRequest, VerifyRow};
        use sha2::{Digest, Sha256};
        if exact_head_sweep.is_some() {
            ensure!(self.graphs.enabled && self.peer.is_none() && !self.has_bms()
                && TargetHead::configured() == TargetHead::Exact,
                "dense exact head sweep requires single-rank graphs, non-BMS KV and exact target head");
        }
        if !self.graphs.enabled { return Ok(None); }
        ensure!(chunk > 0, "dense graph golden requires a nonzero chunk");
        let sweep = exact_head_sweep.is_some();
        let ready = self.graphs.capture_ready.get();
        let id = self.stream.device.id;
        let counts = |engine: &Self| -> Result<(u64, u64)> {
            if sweep {
                let (_, captures, hits, _) = engine.diagnostic_graph_counts()?.into_iter()
                    .find(|row| row.0 == id).context("missing exact head golden device counters")?;
                return Ok((captures, hits));
            }
            let hits = device::snapshots().iter().filter(|row| row.device == id)
                .flat_map(|row| row.cycles.values()).map(|cycle| cycle.hits).sum();
            Ok((0, hits))
        };
        let schedules = if let Some(width) = exact_head_sweep {
            ensure!(self.decode_rows() == width && self.head_rows() == width,
                "requested width {width}, admitted decode={} head={}", self.decode_rows(), self.head_rows());
            head_schedules(tokens.len(), width)?
        } else { vec![Vec::new()] };
        let layers = self.cfg.attention.len() as u64;
        let score = |engine: &mut Self, capturing: bool, speculative: bool, schedule: &[usize]| -> Result<(f64, Vec<u8>)> {
            engine.reset_slot(0)?;
            engine.graphs.capture_ready.set(capturing);
            let mut nll = 0.0;
            let mut scored = 0;
            let mut hashed = 0;
            let mut digest = Sha256::new();
            let vocab = engine.cfg.vocab;
            let consumer = crate::shared::probe::CallbackRows::new(|position, values: &[f32]| {
                ensure!(position == hashed && values.len() == vocab, "incomplete dense graph logits at row {hashed}");
                hashed += 1;
                for value in values { digest.update(value.to_le_bytes()); }
                if positions.binary_search(&(position + 1)).is_ok() {
                    nll += crate::shared::golden_scores::scored_nll(values, &[tokens[position + 1]], vocab)?;
                    scored += 1;
                }
                Ok(())
            });
            let mut first = 0;
            let mut steps = schedule.iter();
            while first < tokens.len() {
                let mut n = if sweep { *steps.next().context("incomplete head schedule")? }
                    else { chunk.min(64).min(tokens.len() - first) };
                if engine.has_bms() {
                    n = n.min(cuteafd_core::max_verify_drafts(first) + 1);
                }
                let piece = &tokens[first..first + n];
                let rows = piece.iter().enumerate().map(|(offset, &token)| VerifyRow {
                    slot: 0, position: first + offset, token: Some(token) }).collect::<Vec<_>>();
                let request = VerifyRequest { rows: &rows, tap_sites: &[] };
                let logits = if speculative {
                    let mark = engine.checkpoint(&[0])?;
                    let logits = engine.verify(&mark, request)?.logits;
                    engine.commit(&mark, &[AcceptedPrefix { slot: 0, rows: n }])?;
                    logits
                } else { engine.decode_device(&[0], request)? };
                ensure!(logits.rows == n, "dense graph physical width changed");
                if engine.has_bms() {
                    let end = first + n;
                    let identity_pages: Vec<u32> = (0..end.div_ceil(64) as u32).collect();
                    let pages = if engine.slots[0].pages.is_empty() { &identity_pages[..] } else { &engine.slots[0].pages[..] };
                    let seals = crate::shared::bms_seal::commit_seals(0, pages, 64, first, end)?;
                    if !seals.is_empty() { engine.commit_bms(&seals)?; }
                }
                crate::shared::probe::ScoringRows { consumer: &consumer, position: first }
                    .record(engine.stream.device.library, 0, &logits)?;
                first += n;
            }
            drop(consumer);
            ensure!(hashed == tokens.len(), "incomplete dense graph logit digest");
            ensure!(scored == positions.len() && scored > 0, "dense graph scoring rows incomplete");
            Ok((nll / scored as f64, digest.finalize().to_vec()))
        };
        let result: Result<(f64, f64, u64)> = (|| {
            let singleton = if sweep {
                let (_, digest) = score(self, false, false, &vec![1; tokens.len()])?;
                println!("dense exact head singleton: logits_sha256={} rows={}", logits_sha256(&digest), tokens.len());
                Some(digest)
            } else { None };
            let mut reference = None;
            let mut hits = 0;
            for speculative in [false, true].into_iter().take(if sweep { 2 } else { 1 }) {
                for (pass, schedule) in schedules.iter().enumerate() {
                    // Each independent window starts from a fresh slot. Retaining all
                    // preceding width/stride/spec keys can evict the very graphs
                    // being warmed here. Retire only after a completed measurement,
                    // never between warm-up and replay or before startup prewarm.
                    if sweep && reference.is_some() {
                        self.diagnostic_graph_counts()?;
                        self.graphs.bank.borrow_mut().cache_clear_drained();
                    }
                    let (off, off_digest) = score(self, false, speculative, schedule)?;
                    if let Some(expected) = &singleton {
                        ensure!(&off_digest == expected, "dense exact head pass {pass} spec={speculative} differs from singleton");
                    }
                    // Warm every shape so capture-only execution cannot pass.
                    let (_, warm_digest) = score(self, true, speculative, schedule)?;
                    ensure!(off_digest == warm_digest, "dense graph warm/off decode logits are not byte-identical");
                    let (captures, before) = counts(self)?;
                    let (on, on_digest) = score(self, true, speculative, schedule)?;
                    let (after_captures, after) = counts(self)?;
                    let replays = after.checked_sub(before).context("dense replay counters regressed")?;
                    ensure!(off_digest == on_digest, "dense graph-on/off decode logits are not byte-identical");
                    ensure!(replays > 0, "dense graph golden measured pass did not replay any executable");
                    if sweep {
                        ensure!(replays == schedule.len() as u64 * layers,
                            "exact head measured pass {pass} spec={speculative}: {replays} replays for {} steps x {layers} layers",
                            schedule.len());
                        ensure!(captures == after_captures,
                            "exact head measured pass {pass} spec={speculative}: captures changed {captures} -> {after_captures}");
                        println!("dense exact head pass={pass} spec={speculative} active={schedule:?} hits={replays} captures={}",
                            after_captures - captures);
                    }
                    hits += replays;
                    reference.get_or_insert((off, on, on_digest));
                }
            }
            let (off, on, digest) = reference.context("empty dense graph schedule")?;
            println!("dense graph golden: logits_sha256={} rows={}", logits_sha256(&digest), tokens.len());
            Ok((off, on, hits))
        })();
        self.graphs.capture_ready.set(ready);
        let (off, on, replays) = result?;
        println!("dense graph decode: byte-identical off/warm-on/measured-on logits over {} rows; {replays} measured replay hits",
            tokens.len());
        self.reset_slot(0)?;
        Ok(Some((off, on)))
    }

    pub fn warm_decode_graphs(&mut self) -> Result<()> {
        if !self.graphs.enabled { return Ok(()); }
        // Every dense Qwen site is rank-local: `GRAPH_PREWARM=off` opens lazy
        // capture without a startup pass (#2303).
        let Some(_startup) = crate::shared::decode_graph::sites::startup(
            super::super::graph_sites::spans("qwen3_5.segment", false)) else {
            self.graphs.capture_ready.set(true);
            if let Some(peer) = &self.peer { peer.graphs.capture_ready.set(true); }
            return Ok(());
        };
        let entries = prewarm_entries(&self.graphs.variant, self.decode);
        self.graphs.warming.set(true);
        if let Some(peer) = &self.peer { peer.graphs.warming.set(true); }
        let result = (|| {
            let request = [crate::shared::speculation::target::VerifyRow { slot: 0, position: 0, token: Some(0) }];
            let plan = rows::Rows::new(self.decode.capacity(), &crate::shared::speculation::target::VerifyRequest {
                rows: &request, tap_sites: &[] }, self.cfg.attention.len(), self.cfg.vocab,
                &[(0, self.slots[0].clone())], self.cfg.max_context, self.pool_tokens)?;
            self.verify_rows(plan, 1, &[], true)?;
            self.verification.pending = None;
            self.reset_slot(0)?;
            for id in self.devices() { device::observe_device(self.stream.device.library, id)?; }
            self.graphs.capture_ready.set(true);
            if let Some(peer) = &self.peer { peer.graphs.capture_ready.set(true); }
            for Geometry { rows, table_stride, spec, .. } in entries {
                if table_stride * 64 > self.cfg.max_context { continue; }
                let position = (table_stride - 1) * 64;
                if position + rows > self.cfg.max_context || position + rows > self.pool_tokens { continue; }
                // Prewarm through real device lengths; restore all recurrence
                // afterwards so startup leaves exactly the fresh-engine state.
                self.slots[0].position = position;
                let request = (0..rows).map(|offset| crate::shared::speculation::target::VerifyRow {
                    slot: 0, position: position + offset, token: Some(0) }).collect::<Vec<_>>();
                let plan = rows::Rows::new(self.decode.capacity(), &crate::shared::speculation::target::VerifyRequest {
                    rows: &request, tap_sites: &[] }, self.cfg.attention.len(), self.cfg.vocab,
                    &[(0, self.slots[0].clone())], self.cfg.max_context, self.pool_tokens)?;
                self.verify_rows(plan, rows, &[], spec)?;
                self.verification.pending = None;
                self.reset_slot(0)?;
            }
            Ok(())
        })();
        self.graphs.warming.set(false);
        if let Some(peer) = &self.peer { peer.graphs.warming.set(false); }
        result
    }
}
