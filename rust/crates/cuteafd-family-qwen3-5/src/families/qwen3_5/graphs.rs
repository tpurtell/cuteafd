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
                assert_eq!(step.validate().is_ok(), budget == 64);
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
    pub fn golden_decode_graphs(&mut self, tokens: &[u32], positions: &[usize], chunk: usize)
        -> Result<Option<(f64, f64)>> {
        use crate::shared::speculation::target::{VerifyRequest, VerifyRow};
        use sha2::{Digest, Sha256};
        if !self.graphs.enabled { return Ok(None); }
        ensure!(chunk > 0, "dense graph golden requires a nonzero chunk");
        let ready = self.graphs.capture_ready.get();
        let id = self.stream.device.id;
        let replay_hits = || device::snapshots().iter().filter(|row| row.device == id)
            .flat_map(|row| row.cycles.values()).map(|cycle| cycle.hits).sum::<u64>();
        let mut score = |capturing: bool| -> Result<(f64, Vec<u8>)> {
            self.reset_slot(0)?;
            self.graphs.capture_ready.set(capturing);
            let mut nll = 0.0;
            let mut scored = 0;
            let mut digest = Sha256::new();
            let vocab = self.cfg.vocab;
            let consumer = crate::shared::probe::CallbackRows::new(|position, values: &[f32]| {
                for value in values { digest.update(value.to_le_bytes()); }
                if positions.binary_search(&(position + 1)).is_ok() {
                    nll += crate::shared::golden_scores::scored_nll(values, &[tokens[position + 1]], vocab)?;
                    scored += 1;
                }
                Ok(())
            });
            let mut first = 0;
            let max_step = chunk.min(64);
            while first < tokens.len() {
                let mut n = max_step.min(tokens.len() - first);
                if self.has_bms() {
                    n = n.min(cuteafd_core::max_verify_drafts(first) + 1);
                }
                let piece = &tokens[first..first + n];
                let rows = piece.iter().enumerate().map(|(offset, &token)| VerifyRow {
                    slot: 0, position: first + offset, token: Some(token) }).collect::<Vec<_>>();
                let logits = self.decode_device(&[0], VerifyRequest { rows: &rows, tap_sites: &[] })?;
                if self.has_bms() {
                    let end = first + n;
                    let identity_pages: Vec<u32> = (0..end.div_ceil(64) as u32).collect();
                    let pages = if self.slots[0].pages.is_empty() { &identity_pages[..] } else { &self.slots[0].pages[..] };
                    let seals = crate::shared::bms_seal::commit_seals(0, pages, 64, first, end)?;
                    if !seals.is_empty() { self.commit_bms(&seals)?; }
                }
                crate::shared::probe::ScoringRows { consumer: &consumer, position: first }
                    .record(self.stream.device.library, 0, &logits)?;
                first += n;
            }
            drop(consumer);
            ensure!(scored == positions.len() && scored > 0, "dense graph scoring rows incomplete");
            Ok((nll / scored as f64, digest.finalize().to_vec()))
        };
        let result: Result<(f64, f64, u64)> = (|| {
            let (off, off_digest) = score(false)?;
            // A short window may touch each stride only once. Warm every shape
            // before measuring so capture-only execution cannot pass this oracle.
            let (_, warm_digest) = score(true)?;
            ensure!(off_digest == warm_digest, "dense graph warm/off decode logits are not byte-identical");
            let before = replay_hits();
            let (on, on_digest) = score(true)?;
            let after = replay_hits();
            ensure!(off_digest == on_digest, "dense graph-on/off decode logits are not byte-identical");
            ensure!(after > before, "dense graph golden measured pass did not replay any executable");
            println!("dense graph golden: logits_sha256={} rows={}", logits_sha256(&on_digest), tokens.len());
            Ok((off, on, after - before))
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
            let plan = rows::Rows::new(&crate::shared::speculation::target::VerifyRequest {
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
                let plan = rows::Rows::new(&crate::shared::speculation::target::VerifyRequest {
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
