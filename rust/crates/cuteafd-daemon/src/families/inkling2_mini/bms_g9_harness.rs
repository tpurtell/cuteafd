//! Direct private G9 runtime qualification. No hardware entry point: a later
//! separately reviewed grant wrapper must construct the sealed PrivateRuntime.
use super::{
    CUTS, Panel, Placement, Precision, PrivateRuntime, QualificationEvent, ROWS, Rows, append,
    compare, expected_prefill, persist_and_compare_trace, rank, runtime_global_slots,
};
use crate::families::inkling2_mini::{
    bms_host_qualification::{self as contract, Observation, PageBytes},
    cache::MiniPrefix,
};
use crate::shared::prefix::{HostCopyEngine, PrefixArgs};
use anyhow::{Context, Result, ensure};
use cuteafd_engine::prefix::{
    Admitted, After, PrefixCache, PrefixFamily, PrefixStats, SnapshotKind,
};
use cuteafd_ffi::memory_ledger::{self as ledger, AllocationRecord, Space};
use cuteafd_hostcache::{copy::Stream, snapshot::Key};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet},
    fs::OpenOptions,
    io::{BufWriter, Write},
    path::Path,
    rc::Rc,
    time::{Duration, Instant},
};

const INPUTS: [(&str, usize, &str); 4] = [
    (
        "a06",
        2041,
        "1b0fc6dbbd01b9e458a85487f9cd7c5f526e64b35864db9b338a2aa9f8b5a318",
    ),
    (
        "b00",
        11324,
        "0c8bfe40085694c5b63990eed07bc20ece951b915b65af74a7578e44f2108d1b",
    ),
    (
        "a08",
        5166,
        "85f34b3de1372581b3b8ec4b475495dc53307459426e4796167028b585131783",
    ),
    (
        "a07",
        2045,
        "df07b2fb6cde4b1dc083ceef2e08c21e46bf797aedfe868d3e0beeb2953fe4ee",
    ),
];
const WINDOWS_SHA: &str = "e8e134272ec9bcf6993a5d4efc2fd95500d25f656f815ec6946ffe37b16c3fa6";
const CAPACITY: usize = 2048;

fn write_json(path: &Path, value: &Value) -> Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer_pretty(&mut file, value)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    Ok(())
}

fn raw_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

pub(super) fn load_inputs(root: &Path, panel: &Panel) -> Result<Vec<(&'static str, Vec<u32>)>> {
    let raw = std::fs::read(root.join("windows.json"))?;
    ensure!(
        format!("{:x}", Sha256::digest(&raw)) == WINDOWS_SHA,
        "G9 authentic window tokens changed"
    );
    let windows: Value = serde_json::from_slice(&raw)?;
    let list = windows["windows"]
        .as_array()
        .context("G9 windows missing")?;
    let mut result = Vec::new();
    for (name, len, sha) in INPUTS {
        let matches = list.iter().filter(|v| v["id"] == name).collect::<Vec<_>>();
        ensure!(
            matches.len() == 1,
            "G9 missing/duplicate authentic panel {name}"
        );
        let window = matches[0];
        ensure!(
            window["media"].is_null() || window["media"].as_array().is_some_and(Vec::is_empty),
            "G9 unexpected media in {name}"
        );
        let mut ids: Vec<u32> = serde_json::from_value(window["tokens"].clone())?;
        ensure!(
            ids.len() == len && ids.iter().all(|&id| (id as usize) < super::VOCAB),
            "G9 authentic panel extent differs {name}"
        );
        if name == "a06" {
            ensure!(
                ids == panel.window.tokens,
                "G9 A06 manifest/window disagreement"
            );
        }
        ids.truncate(ROWS);
        let mut digest = Sha256::new();
        for id in &ids {
            digest.update(id.to_le_bytes());
        }
        ensure!(
            format!("{:x}", digest.finalize()) == sha,
            "G9 authentic prefix changed {name}"
        );
        result.push((name, ids));
    }
    let common = |a: usize, b: usize| {
        result[a]
            .1
            .iter()
            .zip(&result[b].1)
            .take_while(|(x, y)| x == y)
            .count()
    };
    ensure!(
        common(0, 1) == 1
            && common(0, 2) == 813
            && common(0, 3) == 817
            && common(1, 2) == 1
            && common(1, 3) == 1
            && common(2, 3) == 813,
        "G9 fillers must be distinct sealed prefixes"
    );
    Ok(result)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Cold,
    Device,
    Host,
}
impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Cold => "cold",
            Self::Device => "device",
            Self::Host => "host",
        }
    }
}

fn placement(units: Vec<u32>) -> Placement {
    // PrefixCache owns binding/reset, never call bind_slot on an admitted request.
    Placement {
        units,
        slot: 0,
        len: 0,
        state_len: 0,
        media: None,
    }
}
type Cache<'a> = PrefixCache<HostCopyEngine<'a>>;

struct State {
    mark: Vec<u8>,
    pages: Vec<PageBytes>,
}
fn observe_mark(event: Observation, restored: bool, len: usize, path: &Path) -> Result<State> {
    let Observation::Mark {
        restored: actual,
        slot,
        len: actual_len,
        bytes,
        pages,
    } = event
    else {
        anyhow::bail!("G9 expected actual arena mark observation")
    };
    ensure!(
        actual == restored && actual_len == len,
        "G9 mark observation frontier/site differs"
    );
    raw_file(&path.with_extension("mark.raw"), &bytes)?;
    persist_pages(&path.with_extension("pages.raw"), &pages)?;
    write_json(
        &path.with_extension("mark.json"),
        &json!({"restored":actual,
        "slot":slot,"len":len,"bytes":bytes.len()}),
    )?;
    Ok(State { mark: bytes, pages })
}
fn persist_pages(path: &Path, pages: &[PageBytes]) -> Result<()> {
    let mut f = BufWriter::new(OpenOptions::new().write(true).create_new(true).open(path)?);
    let mut meta = Vec::new();
    for p in pages {
        let mut lengths = Vec::new();
        for plane in &p.planes {
            f.write_all(plane)?;
            lengths.push(plane.len());
        }
        meta.push(json!({"physical":p.physical,"plane_bytes":lengths}));
    }
    f.flush()?;
    f.get_ref().sync_all()?;
    write_json(&path.with_extension("json"), &json!(meta))
}
fn exact_state(a: &State, b: &State, len: usize) -> Result<()> {
    ensure!(
        a.mark == b.mark && a.pages.len() == len.div_ceil(64) && b.pages.len() == a.pages.len(),
        "G9 exact active mark or page count differs at {len}"
    );
    for (index, (x, y)) in a.pages.iter().zip(&b.pages).enumerate() {
        let bytes = contract::semantic_bytes(len, index)?;
        ensure!(
            x.planes.len() == 8 && y.planes.len() == 8,
            "G9 missing global planes"
        );
        for (visit, (p, q)) in x.planes.iter().zip(&y.planes).enumerate() {
            ensure!(
                p.len() == 74880 && q.len() == 74880 && p[..bytes] == q[..bytes],
                "G9 semantic bytes differ at logical {index}, visit {visit}, cut {len}"
            );
        }
    }
    Ok(())
}

fn colors(cache: &Cache<'_>) -> Value {
    let pool = cache.pool();
    json!((0..pool.capacity() as u32).map(|id|json!({
        "page":id,"generation":pool.generation(id),"refs":pool.refs(id),"owner":pool.owner(id)
    })).collect::<Vec<_>>())
}
fn ledger_rows(values: &[AllocationRecord]) -> Value {
    json!(
        values
            .iter()
            .map(|r| json!({"address":r.address,"space":r.key.space.label(),
        "device":r.key.device,"bytes":r.bytes,"owner":r.key.tag.owner}))
            .collect::<Vec<_>>()
    )
}
fn same_live(a: &[AllocationRecord], b: &[AllocationRecord]) -> bool {
    a == b
}

struct Arm<'a> {
    family: MiniPrefix<'a>,
    plain: MiniPrefix<'a>,
    cache: Cache<'a>,
    active: Option<Placement>,
    observer: Rc<RefCell<Vec<Observation>>>,
    original: Vec<AllocationRecord>,
    original_snapshot: ledger::Snapshot,
    physical: i32,
    host: bool,
}
impl<'a> Arm<'a> {
    fn create(
        runtime: &PrivateRuntime<'a>,
        args: &PrefixArgs,
        host: bool,
        path: &Path,
    ) -> Result<Self> {
        let observer = Rc::new(RefCell::new(Vec::new()));
        let sink = observer.clone();
        let plain = MiniPrefix::for_execution(&runtime.execution);
        let family = plain
            .clone()
            .with_qualification_observer(Rc::new(move |event| {
                sink.borrow_mut().push(event);
                Ok(())
            }))?;
        let physical = runtime.execution.requests.decode.stream.device.id;
        let original = ledger::allocations();
        let original_snapshot = ledger::snapshot();
        let cache = contract::cache_for(runtime, &family, args, host)?;
        let eager = ledger::allocations();
        if host {
            let receipts = contract::pinned_receipts(runtime, &cache)?;
            let registered = contract::check_registered_snapshots(
                &family,
                cache.host_engine().context("G9 host engine absent")?,
                runtime.execution.requests.cache.mark_slots(),
            )?;
            let delta = eager
                .iter()
                .filter(|row| !original.contains(row))
                .copied()
                .collect::<Vec<_>>();
            let added = delta.iter().map(|r| r.address).collect::<BTreeSet<_>>();
            ensure!(
                original.iter().all(|r| eager.contains(r))
                    && delta.len() == receipts.len()
                    && added.len() == delta.len()
                    && receipts.iter().all(|r| delta
                        .iter()
                        .any(|q| q.address == r.address as usize
                            && q.key.space == Space::Pinned
                            && q.bytes as u64 == r.allocation.bytes)),
                "G9 eager host receipts and actual ledger differ"
            );
            let mapping = contract::mapping_bytes(
                &original_snapshot,
                &ledger::snapshot(),
                physical,
                receipts.len(),
            )?;
            let metrics = cache.stats().host.context("G9 host metrics absent")?;
            let config = cache
                .host_config()
                .context("G9 actual host config absent")?;
            ensure!(
                metrics.quota_bytes == config.bytes && metrics.bytes_used == 0,
                "G9 newly allocated slabs must have zero live occupancy"
            );
            write_json(
                &path.join("eager-owners.json"),
                &json!({
                    "quota":config.bytes,"chunk_bytes":config.chunk_bytes,
                    "physical_pinned":receipts.iter().map(|r|r.allocation.bytes).sum::<u64>(),
                    "live_bytes_used":metrics.bytes_used,
                    "pinned_receipts":receipts.iter().map(|r|json!({"id":r.allocation.id,
                        "address":r.address,"bytes":r.allocation.bytes})).collect::<Vec<_>>(),
                    "actual_added_ledger":ledger_rows(&delta),
                    "measured_device_pinned_mapping_bytes":mapping,
                "w32_registered_snapshots":registered,
                    "prepublic_gaps":["measured mapping not admitted","four driver-stream-slabs absent","/v1/memory"],
                    "copy_queues":cache.host_engine().context("host engine")?.terminal_fixture_streams()
                        .iter().map(|(id,ptr)| json!({"device":id,"stream":*ptr as usize})).collect::<Vec<_>>()
                }),
            )?;
        } else {
            ensure!(
                same_live(&original, &eager),
                "G9 device-only cache unexpectedly allocated backing"
            );
        }
        Ok(Self {
            family,
            plain,
            cache,
            active: None,
            observer,
            original,
            original_snapshot,
            physical,
            host,
        })
    }
    fn cold(&mut self) -> Result<()> {
        ensure!(self.active.is_none(), "G9 placement already active");
        let before = self.cache.stats();
        let Admitted {
            placement,
            resume,
            source,
            after,
        } = self
            .cache
            .admit_cold(&self.plain, ROWS, CAPACITY, placement)?;
        self.active = Some(placement);
        let now = self.cache.stats();
        ensure!(
            resume == 0
                && source.is_none()
                && after.is_none()
                && now.lookups == before.lookups
                && now.hits == before.hits,
            "G9 cold admission unexpectedly did a token lookup"
        );
        Ok(())
    }
    fn release(&mut self) -> Result<()> {
        if let Some(p) = self.active.as_mut() {
            self.plain.drain().map_err(|e| anyhow::anyhow!("{e}"))?;
            self.plain.discard(p).map_err(|e| anyhow::anyhow!("{e}"))?;
            self.plain.drain().map_err(|e| anyhow::anyhow!("{e}"))?;
            self.cache.release(&self.plain, &p.units)?;
            self.active = None;
        }
        Ok(())
    }
    fn mark(
        &mut self,
        session: &str,
        kind: SnapshotKind,
        ids: &[u32],
        path: &Path,
        observed: bool,
    ) -> Result<Option<State>> {
        ensure!(
            self.observer.borrow().is_empty(),
            "G9 pending observer events"
        );
        let p = self.active.as_ref().context("G9 no active request")?;
        self.cache.capture_session(Some(session.into()));
        let family = if observed { &self.family } else { &self.plain };
        ensure!(
            self.cache
                .capture(family, kind, &ids[..p.len], p, After::default())?,
            "G9 cache capture skipped"
        );
        if !observed {
            return Ok(None);
        }
        let mut events = std::mem::take(&mut *self.observer.borrow_mut());
        ensure!(
            events.len() == 1,
            "G9 capture must observe exactly one real mark"
        );
        Ok(Some(observe_mark(events.remove(0), false, p.len, path)?))
    }
    fn target_key(&mut self, session: &str, ids: &[u32]) -> Result<Option<Key>> {
        let host = self.cache.host_mut().context("G9 host absent")?;
        let keys = host
            .resident_payloads()
            .filter(|(meta, _, payload)| {
                meta.tokens.as_slice() == ids && payload.session.as_deref() == Some(session)
            })
            .map(|(_, key, _)| key)
            .collect::<Vec<_>>();
        ensure!(keys.len() <= 1, "G9 duplicate target host snapshot");
        Ok(keys.first().copied())
    }
    fn wait_store(
        &mut self,
        before: &PrefixStats,
        session: &str,
        ids: &[u32],
        idle_marks: bool,
    ) -> Result<Key> {
        let limit = Duration::from_nanos(
            self.cache
                .host_config()
                .context("host config")?
                .copy_budget_ns,
        );
        let started = Instant::now();
        loop {
            self.cache.tick();
            let after = self.cache.stats();
            contract::clean_host_delta(before, &after)?;
            if let Some(key) = self.target_key(session, ids)? {
                let b = before.host.context("before host metrics")?;
                let a = after.host.context("after host metrics")?;
                // A promoted old entry may still hold its staging mark; this
                // new capture must return its own mark before teardown.
                let new_mark_returned = self.cache.host_mark_keys().contains(&key);
                if a.stores_completed == b.stores_completed + 1 && new_mark_returned {
                    if idle_marks {
                        contract::store_committed(before, &after, true)?;
                    }
                    ensure!(
                        self.cache.settled()
                            && after.marks_lost == 0
                            && after.marks_in_use + after.marks_on_host
                                == after.entries_prompt + after.entries_turn,
                        "G9 mark conservation after actual store"
                    );
                    return Ok(key);
                }
            }
            ensure!(
                started.elapsed() < limit,
                "G9 actual host store missed completion deadline"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
    }
    fn append_a06(
        &mut self,
        runtime: &mut PrivateRuntime<'a>,
        panel: &Panel,
        end: usize,
        rows: &mut Rows,
    ) -> Result<()> {
        append(
            runtime,
            panel,
            self.active.as_mut().context("G9 append absent placement")?,
            end,
            rows,
        )
    }
    fn filler(
        &mut self,
        runtime: &mut PrivateRuntime<'a>,
        name: &str,
        ids: &[u32],
        path: &Path,
    ) -> Result<BTreeSet<u32>> {
        self.cold()?;
        let p = self
            .active
            .as_mut()
            .context("G9 filler missing placement")?;
        let expected = expected_prefill(p, ROWS, &runtime_global_slots(runtime)?)?;
        rank(runtime)?.start_qualification_trace();
        let mut next = 1;
        let executed = runtime.prefill_bounded(p, ids, &mut |seq, pos, logits| {
            ensure!(
                seq == 0 && pos == next && logits.vocab == super::VOCAB && logits.rows > 0,
                "G9 filler actual row order differs"
            );
            next += logits.rows;
            Ok(())
        });
        let actual = rank(runtime)?.qualification_trace()?;
        let trace = persist_and_compare_trace(
            &path.join(format!("filler-{name}-trace.json")),
            &expected,
            &actual,
        );
        executed?;
        trace?;
        ensure!(
            next == ROWS + 1 && p.len == ROWS && p.state_len == ROWS,
            "G9 incomplete genuine filler"
        );
        self.plain.drain().map_err(|e| anyhow::anyhow!("{e}"))?;
        let touched = p.units[..ROWS.div_ceil(64)]
            .iter()
            .copied()
            .collect::<BTreeSet<_>>();
        let before = self.cache.stats();
        write_json(
            &path.join(format!("filler-{name}-written.json")),
            &json!({
            "cold_candidate":null,"chosen_length":0,"rows":ROWS,"written":touched,
            "colors":colors(&self.cache),"before_capture":before}),
        )?;
        self.mark(name, SnapshotKind::Prompt, ids, &path.join("unused"), false)?;
        self.release()?;
        let key = self.wait_store(&before, name, ids, true)?;
        write_json(
            &path.join(format!("filler-{name}-landed.json")),
            &json!({
            "key":format!("{key:?}"),"stats":self.cache.stats(),"colors":colors(&self.cache)}),
        )?;
        Ok(touched)
    }
    fn restore(
        &mut self,
        ids: &[u32],
        cut: usize,
        session: &str,
        target: Option<Key>,
        seed: &State,
        before_pages: &[PageBytes],
        written: &BTreeSet<u32>,
        path: &Path,
    ) -> Result<State> {
        ensure!(
            self.active.is_none() && self.observer.borrow().is_empty(),
            "G9 restore while active"
        );
        let before = self.cache.stats();
        let mut device_absent = false;
        let mut target_resident = false;
        let selected = if let Some(key) = target {
            device_absent = !self.cache.host_mark_keys().contains(&key);
            target_resident = self.target_key(session, &ids[..cut])? == Some(key);
            let hit = self
                .cache
                .host_mut()
                .context("G9 host absent")?
                .peek(ids)
                .context("G9 no candidate")?;
            ensure!(
                device_absent
                    && target_resident
                    && hit.key == key
                    && hit.frontier == cut
                    && hit.common == cut
                    && hit.kind == SnapshotKind::Prompt,
                "G9 target not evicted or selected host candidate incorrect"
            );
            json!({"key":format!("{:?}",hit.key),"frontier":hit.frontier,"common":hit.common,
                "device_absent":device_absent,"resident":target_resident})
        } else {
            ensure!(
                self.cache.peek(ids, false) == cut,
                "G9 expected exact device candidate"
            );
            json!({"device_candidate_length":cut})
        };
        write_json(
            &path.join("selected.json"),
            &json!({"selected":selected,"stats":before,
            "colors":colors(&self.cache)}),
        )?;
        let admitted = self
            .cache
            .admit(&self.family, ids, CAPACITY, false, placement)?;
        self.active = Some(admitted.placement);
        let after = self.cache.stats();
        let mut events = std::mem::take(&mut *self.observer.borrow_mut());
        write_json(
            &path.join("admitted.json"),
            &json!({"stats":after,"source":admitted.source,
            "resume":admitted.resume,"colors":colors(&self.cache)}),
        )?;
        if target.is_some() {
            ensure!(
                events.len() == 2,
                "G9 host restore requires actual H2D then mark observations"
            );
            let Observation::HostRestored(dest) = events.remove(0) else {
                anyhow::bail!("G9 missing actual pre-COW host destination");
            };
            persist_pages(&path.join("promoted-pre-cow.raw"), &dest)?;
            contract::prove_promoted_pages(cut, &seed.pages, &dest, before_pages, written)?;
            contract::full_promotion(
                self.cache.layout(),
                cut,
                session,
                admitted.resume,
                admitted.source.as_ref(),
                &before,
                &after,
                device_absent,
                target_resident,
            )?;
        } else {
            let source = admitted.source.as_ref().context("G9 device fallback")?;
            ensure!(
                events.len() == 1
                    && admitted.resume == cut
                    && source.frontier == cut
                    && source.session.as_deref() == Some(session)
                    && source.kind == SnapshotKind::Prompt
                    && !source.host
                    && !source.partial
                    && source.plan.exact()
                    && source.plan.restores_mark()
                    && source.approximate_from.is_none()
                    && after.device_hits == before.device_hits + 1
                    && after.host_promotions == before.host_promotions
                    && after.hit_tokens == before.hit_tokens + cut as u64
                    && after.restore_failures == before.restore_failures,
                "G9 actual device hit failed"
            );
        }
        let restored = observe_mark(events.remove(0), true, cut, &path.join("restored"))?;
        exact_state(seed, &restored, cut)?;
        Ok(restored)
    }
    fn finish(mut self, path: &Path) -> Result<()> {
        // On a failed arm also drain and clear. Never move raw pointers out of
        // the engine's retained owners. Existing terminal drains fail-stop.
        self.release()?;
        self.cache.clear(&self.plain)?;
        self.cache.tick();
        self.plain.drain().map_err(|e| anyhow::anyhow!("{e}"))?;
        if let Some(host) = self.cache.host_engine_mut() {
            host.synchronize(Stream::Store)?;
            host.synchronize(Stream::Restore)?;
        }
        self.cache.tick();
        ensure!(
            self.cache.settled()
                && self.cache.stats().pages_free == self.cache.pool().capacity()
                && self.cache.stats().marks_in_use == 0
                && self.cache.stats().marks_lost == 0
                && self.cache.stats().quarantined == 0,
            "G9 live page/mark/copy ownership after clear"
        );
        write_json(
            &path.join("before-drop.json"),
            &json!({"stats":self.cache.stats(),"colors":colors(&self.cache)}),
        )?;
        drop(self.cache);
        drop(self.family);
        drop(self.plain);
        let retired = ledger::allocations();
        ensure!(
            same_live(&self.original, &retired),
            "G9 cache backing did not return to original ledger"
        );
        if self.host {
            contract::mapping_retired(&self.original_snapshot, &ledger::snapshot(), self.physical)?;
        }
        write_json(
            &path.join("cache-retired.json"),
            &json!({"original_ledger_restored":true,
            "measured_mapping_retired":self.host,"rows":ledger_rows(&retired)}),
        )
    }
}

fn arm_result<T>(result: Result<T>, cleanup: Result<()>) -> Result<T> {
    match (result, cleanup) {
        (Ok(value), Ok(())) => Ok(value),
        (Err(e), Ok(())) => Err(e),
        (Ok(_), Err(e)) => Err(e.context("G9 cache cleanup")),
        (Err(e), Err(cleanup)) => {
            Err(e.context(format!("G9 cache cleanup also failed: {cleanup:#}")))
        }
    }
}

struct ArmResult {
    prefix: State,
    final_state: State,
}

fn run_arm<'a>(
    runtime: &mut PrivateRuntime<'a>,
    args: &PrefixArgs,
    panel: &Panel,
    inputs: &[(&str, Vec<u32>)],
    mode: Mode,
    cut: usize,
    end: usize,
    path: &Path,
    cold: Option<&ArmResult>,
) -> Result<ArmResult> {
    std::fs::create_dir(path)?;
    let ids = &inputs[0].1;
    let session = format!("a06-{cut}-{end}");
    let mut arm = Arm::create(runtime, args, mode == Mode::Host, path)?;
    let result = (|| {
        arm.cold()?;
        let mut rows = Rows::new(&path.join("logits.raw"), 0)?;
        arm.append_a06(runtime, panel, cut, &mut rows)?;
        let before = arm.cache.stats();
        let prefix = arm
            .mark(
                &session,
                SnapshotKind::Prompt,
                ids,
                &path.join("prefix"),
                true,
            )?
            .context("prefix mark")?;
        if let Some(cold) = cold {
            exact_state(&cold.prefix, &prefix, cut)?;
        }
        if mode != Mode::Cold {
            arm.release()?;
            let mut target = None;
            let mut written = BTreeSet::new();
            let mut prior = Vec::new();
            if mode == Mode::Host {
                let key = arm.wait_store(&before, &session, &ids[..cut], true)?;
                ensure!(
                    arm.cache.host_mark_keys().contains(&key),
                    "G9 target mark not resident"
                );
                let target_colors = (0..arm.cache.pool().capacity() as u32)
                    .filter(|&id| arm.cache.pool().refs(id) > 0)
                    .map(|id| (id, arm.cache.pool().generation(id)))
                    .collect::<BTreeMap<_, _>>();
                ensure!(
                    target_colors.len() == cut.div_ceil(64),
                    "G9 retained target page count differs"
                );
                write_json(
                    &path.join("target-landed.json"),
                    &json!({"key":format!("{key:?}"),
                    "stats":arm.cache.stats(),"colors":colors(&arm.cache)}),
                )?;
                for (name, tokens) in &inputs[1..] {
                    // A filler must finish its actual 2040-row prefill/capture
                    // and drain before checking eviction and omitting later fillers.
                    written.extend(arm.filler(runtime, name, tokens, path)?);
                    ensure!(
                        arm.cache.stats().lookups == before.lookups
                            && arm.cache.stats().hits == before.hits,
                        "G9 filler refreshed target lookup"
                    );
                    if !arm.cache.host_mark_keys().contains(&key) {
                        ensure!(
                            arm.target_key(&session, &ids[..cut])? == Some(key)
                                && arm.cache.stats().evictions > before.evictions
                                && target_colors
                                    .iter()
                                    .any(|(page, generation)| written.contains(page)
                                        && arm.cache.pool().generation(*page) != *generation),
                            "G9 evicted target not resident or no physical overwrite"
                        );
                        break;
                    }
                }
                ensure!(
                    !arm.cache.host_mark_keys().contains(&key),
                    "G9 bounded fillers failed eviction"
                );
                // Read every physical destination candidate prior to actual promotion.
                let all = (0..arm.cache.pool().capacity() as u32).collect::<Vec<_>>();
                prior = runtime.execution.requests.cache.qualification_pages(&all)?;
                persist_pages(&path.join("before-promotion.raw"), &prior)?;
                target = Some(key);
            }
            // All observations use the actual PrefixCache admission/restore;
            // no hand-picked mark slot or physical page list.
            arm.restore(ids, cut, &session, target, &prefix, &prior, &written, path)?;
        }
        if end == 1538 {
            let p = arm.active.as_ref().context("G9 probe placement absent")?;
            let trace = expected_prefill(p, end, &runtime_global_slots(runtime)?)?;
            ensure!(
                arm.family.write_frontier(cut) == 1536
                    && arm.family.write_frontier(end) == 1536
                    && trace.len() == 8
                    && trace
                        .iter()
                        .all(|e| matches!(e, QualificationEvent::Writer { rows: 1, .. })),
                "G9 independent one-step probe would seal the open page"
            );
        }
        arm.append_a06(runtime, panel, end, &mut rows)?;
        rows.file.flush()?;
        rows.file.get_ref().sync_all()?;
        drop(rows);
        let before_final = arm.cache.stats();
        let final_session = format!("{session}-final");
        let final_state = arm
            .mark(
                &final_session,
                SnapshotKind::Turn,
                ids,
                &path.join("final"),
                true,
            )?
            .context("G9 final mark")?;
        if let Some(cold) = cold {
            exact_state(&cold.final_state, &final_state, end)?;
        }
        arm.release()?;
        if mode == Mode::Host {
            arm.wait_store(&before_final, &final_session, &ids[..end], false)?;
        }
        Ok(ArmResult {
            prefix,
            final_state,
        })
    })();
    arm_result(result, arm.finish(path))
}

/// Entry wrapper deliberately absent. A separate authorized test-only entry
/// must supply the exact reconciled runtime, sealed checkpoint/role/precision
/// and storage/grant guards. This phase cannot execute CUDA from libtest.
#[allow(dead_code)]
pub(super) fn qualify_g9<'a>(
    mut runtime: PrivateRuntime<'a>,
    args: &PrefixArgs,
    panel: &Panel,
    precision: &Precision,
    checkpoint: &str,
    reference: &Path,
    output: &Path,
) -> Result<()> {
    ensure!(
        runtime.solved.solved().pool_tokens == 4096
            && runtime.solved.solved().served_context() == 2048
            && runtime.execution.graphs.is_none()
            && runtime.execution.draft.is_none()
            && runtime.receipt.breakdown.other_bytes == 0,
        "G9 requires fresh private admitted runtime"
    );
    let addresses = runtime
        .receipt
        .backings
        .iter()
        .map(|r| r.address as usize)
        .collect::<BTreeSet<_>>();
    let inputs = load_inputs(reference, panel)?;
    std::fs::create_dir(output)?;
    write_json(
        &output.join("runtime-owners.json"),
        &json!({
            "backings":runtime.receipt.backings.iter().map(|r|json!({"id":r.allocation.id,
                "location":format!("{:?}",r.allocation.location),"address":r.address,"bytes":r.allocation.bytes})).collect::<Vec<_>>(),
            "typed":runtime.receipt.typed_owners,"other_bytes":runtime.receipt.breakdown.other_bytes,
            "scope":"private; not /v1/memory or Ready"
        }),
    )?;
    let result = (|| {
        // Fresh unsplit baseline; no old Gate1 raw logits serve as oracle.
        let unsplit = output.join("unsplit");
        std::fs::create_dir(&unsplit)?;
        let mut arm = Arm::create(&runtime, args, false, &unsplit)?;
        let baseline = (|| {
            arm.cold()?;
            let mut rows = Rows::new(&unsplit.join("logits.raw"), 0)?;
            arm.append_a06(&mut runtime, panel, ROWS, &mut rows)?;
            rows.file.flush()?;
            rows.file.get_ref().sync_all()?;
            arm.release()?;
            Ok(())
        })();
        arm_result(baseline, arm.finish(&unsplit))?;
        let oracle = panel.verdict(
            precision,
            checkpoint,
            &unsplit.join("logits.raw"),
            "g9-unsplit",
        )?;
        write_json(&unsplit.join("official.json"), &oracle)?;
        ensure!(
            official_pass(&oracle),
            "G9 unsplit official generated verdict failed"
        );
        let mut cross_hold = false;
        for (cut, end) in CUTS.into_iter().map(|c| (c, ROWS)).chain([(1537, 1538)]) {
            let dir = output.join(format!("cut-{cut}-end-{end}"));
            std::fs::create_dir(&dir)?;
            let cold_path = dir.join("cold");
            let cold = run_arm(
                &mut runtime,
                args,
                panel,
                &inputs,
                Mode::Cold,
                cut,
                end,
                &cold_path,
                None,
            )?;
            for mode in [Mode::Device, Mode::Host] {
                let path = dir.join(mode.name());
                let _ = run_arm(
                    &mut runtime,
                    args,
                    panel,
                    &inputs,
                    mode,
                    cut,
                    end,
                    &path,
                    Some(&cold),
                )?;
                let all = compare(
                    &cold_path.join("logits.raw"),
                    &path.join("logits.raw"),
                    0,
                    end,
                    0,
                )?;
                let resumed = compare(
                    &cold_path.join("logits.raw"),
                    &path.join("logits.raw"),
                    cut,
                    end - cut,
                    cut,
                )?;
                write_json(
                    &path.join("matched.json"),
                    &json!({"all":all,"resumed":resumed}),
                )?;
                ensure!(
                    all["byte_equal"] == true && resumed["byte_equal"] == true,
                    "G9 strict raw matched oracle failed"
                );
                if end == ROWS {
                    let official = panel.verdict(
                        precision,
                        checkpoint,
                        &path.join("logits.raw"),
                        mode.name(),
                    )?;
                    write_json(&path.join("official.json"), &official)?;
                    ensure!(
                        official_pass(&official),
                        "G9 restored generated official gate failed"
                    );
                }
            }
            if end == ROWS {
                let official = panel.verdict(
                    precision,
                    checkpoint,
                    &cold_path.join("logits.raw"),
                    "g9-cold",
                )?;
                write_json(&cold_path.join("official.json"), &official)?;
                ensure!(
                    official_pass(&official),
                    "G9 cold official generated gate failed"
                );
                let cross = compare(
                    &unsplit.join("logits.raw"),
                    &cold_path.join("logits.raw"),
                    0,
                    ROWS,
                    0,
                )?;
                let delta = |key: &str| -> Result<f64> {
                    Ok(official["verdict"]["generated"][key]
                        .as_f64()
                        .context("cold metric")?
                        - oracle["verdict"]["generated"][key]
                            .as_f64()
                            .context("unsplit metric")?)
                };
                let top1 = delta("top1")?;
                let kl = delta("kl")?;
                let accepted = cross_shape_known(cut, &cross, top1, kl);
                write_json(
                    &dir.join("cross-shape.json"),
                    &json!({"cross":cross,
                    "generated_top1_delta":top1,"generated_kl_delta":kl,
                    "known_gate1_disposition":accepted}),
                )?;
                if cut == 1536 {
                    ensure!(accepted, "G9 aligned unsplit diverged");
                } else if !accepted {
                    cross_hold = true;
                }
            }
        }
        ensure!(
            !cross_hold,
            "G9 off-boundary cross-shape profile changed; HOLD for master"
        );
        Ok(())
    })();
    runtime.execution.terminate();
    drop(runtime);
    ensure!(
        !ledger::allocations()
            .iter()
            .any(|r| addresses.contains(&r.address)),
        "G9 runtime backing survived retirement"
    );
    write_json(
        &output.join("runtime-retired.json"),
        &json!({"all_reconciled_addresses_retired":true}),
    )?;
    result
}

fn official_pass(value: &Value) -> bool {
    value["verdict"]["pass"] == true && value["manifest_verdict"]["pass"] == true
}

fn cross_shape_known(cut: usize, cross: &Value, top1: f64, kl: f64) -> bool {
    if cross["byte_equal"] == true {
        return true;
    }
    // #16317 cleared only the prior exact off-boundary profile; if this new
    // fresh solve changes it, escalate rather than relax same-shape equality.
    let (top, old_kl, max) = match cut {
        1537 => (0.0, 0.00033793848798981466, 25.0711727142334),
        1599 => {
            // exact values read from prior sealed actual summary (see test)
            (
                -0.012820512820512775,
                -0.00025471375233051836,
                23.89607048034668,
            )
        }
        _ => return false,
    };
    cross["different_rows"] == 504
        && cross["max_absolute_logit_difference"].as_f64() == Some(max)
        && top1 == top
        && kl == old_kl
}

#[test]
#[ignore = "authentic reference store; CPU-only"]
fn authentic_g9_fillers_and_exact_first_2040() -> Result<()> {
    let root =
        std::env::var_os("CUTEAFD_MINI_A06_REFERENCE").context("provide sealed reference")?;
    let root = Path::new(&root);
    let panel = Panel::load(root)?;
    let ids = load_inputs(root, &panel)?;
    assert_eq!(
        ids.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
        ["a06", "b00", "a08", "a07"]
    );
    assert!(ids.iter().all(|(_, v)| v.len() == 2040));
    Ok(())
}
#[test]
fn g9_probe_schedule_reads_open_page_without_seal() -> Result<()> {
    let ordered = super::ordered_global_slots(&super::fixture_config()?)?;
    let mut p = placement((0..32).collect());
    p.len = 1537;
    p.state_len = 1537;
    let trace = expected_prefill(&p, 1538, &ordered)?;
    assert_eq!(
        trace,
        ordered
            .iter()
            .map(|&layer| QualificationEvent::Writer { layer, rows: 1 })
            .collect::<Vec<_>>()
    );
    Ok(())
}
#[test]
fn g9_cross_shape_does_not_accept_new_unexplained_profile() {
    let aligned = json!({"byte_equal":true});
    assert!(cross_shape_known(1536, &aligned, 0., 0.));
    let known = json!({"byte_equal":false,"different_rows":504,"max_absolute_logit_difference":25.0711727142334});
    assert!(cross_shape_known(1537, &known, 0., 0.00033793848798981466));
    assert!(!cross_shape_known(1536, &known, 0., 0.00033793848798981466));
    assert!(!cross_shape_known(1537, &known, 0., 0.001));
    let known1599 = json!({"byte_equal":false,"different_rows":504,"max_absolute_logit_difference":23.89607048034668});
    assert!(cross_shape_known(
        1599,
        &known1599,
        -0.012820512820512775,
        -0.00025471375233051836
    ));
}
