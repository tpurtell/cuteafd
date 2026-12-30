//! Randomised scheduler sequences over the mark simulator (`#1521`): fixed seeds, small pools, a
//! store that takes from zero to thousands of polls and may fail, and clients that leave at any
//! tick. The scheduler thread drives the clients itself (once per tick), so a sequence repeats.
//!
//! Every sequence also runs with the tier off. A request that nobody cancels must produce the
//! tokens its prompt length implies; the simulator checks every KV and mark byte of each prefill
//! and decode; pages, marks and vault slots must all be back at the end.
//!
//! `CUTEAFD_KV_TIER_RANDOM_SEED` and `_COUNT` run more sequences, `_DELAY` allows longer stores
//! (400 polls, up to 4,000), and `_ONE=<seed>` prints and repeats one.
use super::*;
use std::cell::Cell;
use std::time::Duration;

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .map_or(default, |v| v.parse().expect("a number"))
}

/// Sequences that once cut a reply short: a finished conversation waiting for its snapshot held
/// the pages that others needed (`#53410` 1), and a cancelled restore did while its copies landed.
const CUT_A_REPLY: [u64; 7] = [
    1_000_256, 1_000_494, 1_000_684, 2_000_036, 2_000_289, 4_000_081, 4_000_495,
];

#[derive(Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `low..=high`.
    fn range(&mut self, low: usize, high: usize) -> usize {
        low + (self.next() % (high - low + 1) as u64) as usize
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.next() % 100 < percent
    }
    fn pick<T: Copy>(&mut self, of: &[T]) -> T {
        of[self.range(0, of.len() - 1)]
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ask {
    /// The history so far and a new user message.
    Next,
    /// The last prompt again.
    Again,
    /// The first `tenths` tenths of the history and a new user message.
    Branch { tenths: usize },
}

#[derive(Clone, Copy, Debug)]
struct Turn {
    ask: Ask,
    user: usize,
    output: usize,
    /// Ticks between the previous reply and this prompt.
    think: usize,
    /// The client leaves this many ticks after sending.
    cancel: Option<usize>,
}

#[derive(Clone, Debug)]
struct Conversation {
    /// Rows of a system prompt that other conversations may share.
    system: usize,
    start: usize,
    turns: Vec<Turn>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Faults {
    None,
    /// One ticket in a hundred fails or is refused; no DMA is left behind.
    Rare,
    /// The first of these faults takes the vault down.
    Down,
}

#[derive(Clone, Debug)]
struct Script {
    seed: u64,
    pages: usize,
    marks: usize,
    slots: usize,
    entries: usize,
    prefill_rows: usize,
    point_gap: usize,
    paged: bool,
    bms: bool,
    /// Prefill one chunk per decode step instead of the whole prompt first.
    share: bool,
    vault_slots: usize,
    mark_vault_slots: usize,
    units: usize,
    polls: usize,
    seal_delay: usize,
    fetch_delay: usize,
    faults: Faults,
    /// The engine fails at this tick.
    fatal: Option<usize>,
    conversations: Vec<Conversation>,
}

impl Script {
    fn random(seed: u64, common: bool) -> Self {
        let mut r = Rng(seed.wrapping_mul(0xA076_1D64_78BD_642F));
        let paged = r.chance(25);
        let slots = r.range(1, 4);
        let entries = r.range(1, 6);
        let systems = [0, r.range(20, 200), r.range(64, 130)];
        let longest = number("CUTEAFD_KV_TIER_RANDOM_DELAY", 400) as usize;
        let delays = [0, 0, 1, 7, 12, 40, 200, 1500, 4000];
        let system = common.then(|| r.range(64, 400));
        let peers = if common { r.range(3, 7) } else { r.range(1, 6) };
        let mut conversations: Vec<_> = (0..peers)
            .map(|_| {
                let start = if r.chance(50) { 0 } else { r.range(0, 200) };
                let turns = (0..r.range(1, 4))
                    .map(|_| Turn {
                        ask: match r.range(0, 9) {
                            0..=6 => Ask::Next,
                            7 => Ask::Again,
                            _ => Ask::Branch {
                                tenths: r.range(1, 9),
                            },
                        },
                        user: if r.chance(30) {
                            r.range(1, 8)
                        } else {
                            r.range(1, 260)
                        },
                        output: match r.range(0, 9) {
                            0..=3 => r.range(1, 8),
                            4..=7 => r.range(8, 90),
                            _ => r.range(90, 500),
                        },
                        think: if r.chance(50) { 0 } else { r.range(1, 120) },
                        cancel: r.chance(15).then(|| {
                            if r.chance(40) {
                                r.range(0, 3)
                            } else {
                                r.range(0, 120)
                            }
                        }),
                    })
                    .collect();
                Conversation {
                    system: system.unwrap_or_else(|| r.pick(&systems)),
                    start,
                    turns,
                }
            })
            .collect();
        if let Some(system) = system {
            // Publish a system-only Prompt before siblings branch from it.
            for c in &mut conversations {
                c.start += 12;
                for t in &mut c.turns {
                    t.user = t.user.min(120);
                }
                for _ in 0..2 {
                    c.turns.push(Turn {
                        ask: Ask::Next,
                        user: r.range(1, 80),
                        output: r.range(1, 60),
                        think: r.range(0, 60),
                        cancel: r.chance(15).then(|| r.range(0, 30)),
                    });
                }
            }
            conversations.insert(0, Conversation {
                system,
                start: 0,
                turns: vec![Turn { ask: Ask::Next, user: 0, output: 2, think: 0, cancel: None }],
            });
        }
        Self {
            seed,
            pages: if common { r.range(12, 32) } else { r.range(8, 28) },
            marks: entries * 2 + r.range(0, 4),
            slots,
            entries,
            prefill_rows: r.pick(&[64, 128, 192, 512]),
            point_gap: r.pick(&[0, 0, 64, 128, 192]),
            paged,
            bms: !paged && r.chance(25),
            share: r.chance(70),
            vault_slots: r.pick(&[3, 8, 16, 64, 128]),
            mark_vault_slots: r.pick(&[1, 3, 8, 64]),
            units: r.range(1, 4),
            polls: r.pick(&[1, 2, 8]),
            seal_delay: r.pick(&delays).min(longest),
            fetch_delay: r.pick(&delays[..7]).min(longest),
            faults: if r.chance(20) {
                r.pick(&[Faults::Rare, Faults::Rare, Faults::Down])
            } else {
                Faults::None
            },
            fatal: r.chance(5).then(|| r.range(1, 300)),
            conversations,
        }
    }

    /// Most prompt and output rows of one request: it fits the pool alone.
    fn rows(&self) -> usize {
        (self.pages - 2) * PAGE_ROWS - 8
    }
}

#[derive(Default)]
struct VaultCounts {
    reserved: Cell<i64>,
    /// Component legs submitted since the last tick, and the most of any tick.
    seals_now: Cell<usize>,
    seals_peak: Cell<usize>,
    submits: Cell<u64>,
    injected: Cell<u64>,
    fetch_faults: Cell<u64>,
    /// No client is left: finish what is on the way soon.
    hurry: Cell<bool>,
    late: RefCell<Option<String>>,
}

enum Waiting {
    Seal(VaultStoreReq),
    Fetch(VaultFetchReq),
}

/// A vault whose copies run at the *end* of their delay, so that a page handed on too early gives
/// wrong bytes instead of passing.
struct SlowVault {
    inner: HostDdr5Vault,
    sim: Arc<MarkSimState>,
    counts: Rc<VaultCounts>,
    script: Script,
    waiting: BTreeMap<u64, (Waiting, usize, bool)>,
    done: BTreeMap<u64, VaultStatus>,
    next: u64,
}

impl SlowVault {
    fn admit(&mut self, work: Waiting, delay: usize) -> Result<BackingTicket, KvPagingError> {
        if let TierHealth::Down { quiescent, reason } = self.inner.health() {
            return Err(KvPagingError::TierDown {
                tier: self.inner.tier(),
                quiescent: *quiescent,
                reason: reason.clone(),
            });
        }
        let n = self.counts.submits.get();
        self.counts.submits.set(n + 1);
        let mut r = Rng(self.script.seed ^ n.wrapping_mul(0xD6E8_FEB8_6659_FD93));
        let mut fail = false;
        let down = self.script.faults == Faults::Down;
        let forced = number("CUTEAFD_KV_TIER_RANDOM_FAULTS", 0);
        let percent = if forced > 0 && !down { forced } else if down { 3 } else { 1 };
        if self.script.faults != Faults::None && r.chance(percent) {
            self.counts.injected.set(self.counts.injected.get() + 1);
            if down || matches!(work, Waiting::Fetch(_)) {
                self.counts
                    .fetch_faults
                    .set(self.counts.fetch_faults.get() + 1);
            }
            if !down && r.chance(50) {
                return Err(KvPagingError::Rejected("injected".into()));
            }
            fail = true;
        }
        let delay = if delay == 0 {
            0
        } else {
            r.range(delay / 2, delay)
        };
        let id = self.next;
        self.next += 1;
        self.waiting.insert(id, (work, delay, fail));
        Ok(BackingTicket::Host(id))
    }
}

impl BackingVault for SlowVault {
    fn tier(&self) -> BackingTier {
        self.inner.tier()
    }
    fn health(&self) -> &TierHealth {
        self.inner.health()
    }
    fn vault_count(&self) -> usize {
        self.inner.vault_count()
    }
    fn vault_layout(&self, vault_id: u32) -> Result<KvVaultLayout, KvPagingError> {
        self.inner.vault_layout(vault_id)
    }
    fn vault_geometry(&self, vault_id: u32) -> Result<VaultComponentGeometry, KvPagingError> {
        self.inner.vault_geometry(vault_id)
    }
    fn vault_capacity(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.inner.vault_capacity(vault_id)
    }
    fn vault_free_slots(&self, vault_id: u32) -> Result<u32, KvPagingError> {
        self.inner.vault_free_slots(vault_id)
    }
    fn destination_address_space(&self, device_id: u32) -> u64 {
        self.inner.destination_address_space(device_id)
    }
    fn reserve_slot(&mut self, vault_id: u32) -> Result<(u32, u64), KvPagingError> {
        let slot = self.inner.reserve_slot(vault_id)?;
        self.counts.reserved.set(self.counts.reserved.get() + 1);
        Ok(slot)
    }
    fn release_slot(
        &mut self,
        vault_id: u32,
        slot: u32,
        generation: u64,
    ) -> Result<(), KvPagingError> {
        self.inner.release_slot(vault_id, slot, generation)?;
        self.counts.reserved.set(self.counts.reserved.get() - 1);
        Ok(())
    }
    fn submit_seal(&mut self, req: &VaultStoreReq) -> Result<BackingTicket, KvPagingError> {
        for range in &req.bank_ranges {
            self.sim
                .assert_page_drained((range.addr as usize / PAGE_STRIDE) as u32, "submit_seal");
        }
        self.counts.seals_now.set(self.counts.seals_now.get() + 1);
        self.admit(Waiting::Seal(req.clone()), self.script.seal_delay)
    }
    fn submit_fetch(&mut self, req: &VaultFetchReq) -> Result<BackingTicket, KvPagingError> {
        for &(_, range) in &req.dst_ranges {
            self.sim
                .assert_page_drained((range.addr as usize / PAGE_STRIDE) as u32, "submit_fetch");
        }
        self.admit(Waiting::Fetch(req.clone()), self.script.fetch_delay)
    }
    fn drive(&mut self) -> Result<(), KvPagingError> {
        let hurry = self.counts.hurry.get();
        let mut due = Vec::new();
        for (&id, (_, left, _)) in &mut self.waiting {
            if *left == 0 || hurry {
                due.push(id);
            } else {
                *left -= 1;
            }
        }
        for id in due {
            let (work, _, fail) = self.waiting.remove(&id).unwrap();
            if fail || !self.inner.health().is_active() {
                if self.script.faults == Faults::Down {
                    self.inner.mark_down(true, "injected".into());
                }
                self.done.insert(
                    id,
                    VaultStatus::Failed {
                        quiescent: true,
                        reason: "injected".into(),
                    },
                );
                continue;
            }
            // The slot must still be the one the ticket was made for.
            let ticket = match &work {
                Waiting::Seal(req) => self.inner.submit_seal(req),
                Waiting::Fetch(req) => self.inner.submit_fetch(req),
            };
            let status = ticket.map_err(|e| e.to_string()).and_then(|ticket| {
                self.inner.drive().map_err(|e| e.to_string())?;
                match self.inner.poll_ticket(ticket) {
                    VaultStatus::Failed { reason, .. } => Err(reason),
                    status => Ok(status),
                }
            });
            match status {
                Ok(status) => {
                    self.done.insert(id, status);
                }
                Err(reason) => {
                    *self.counts.late.borrow_mut() =
                        Some(format!("a copy on its way lost its vault slot: {reason}"));
                    self.done.insert(
                        id,
                        VaultStatus::Failed {
                            quiescent: true,
                            reason,
                        },
                    );
                }
            }
        }
        Ok(())
    }
    fn poll_ticket(&mut self, ticket: BackingTicket) -> VaultStatus {
        let BackingTicket::Host(id) = ticket else {
            return VaultStatus::Closed;
        };
        if self.waiting.contains_key(&id) {
            return VaultStatus::Pending;
        }
        self.done.remove(&id).unwrap_or(VaultStatus::Closed)
    }
    fn has_pending_work(&self) -> bool {
        !self.waiting.is_empty()
    }
    fn mark_down(&mut self, quiescent: bool, reason: String) {
        self.inner.mark_down(quiescent, reason);
    }
}

struct SlowServingVault(SlowVault);

impl<E: cuteafd_hostcache::copy::CopyEngine, M> ServingVault<E, M> for SlowServingVault {
    fn backing_tier(&self) -> BackingTier {
        self.0.tier()
    }
    fn access_vault(
        &mut self,
        _cache: &mut PrefixCache<E, M>,
        f: &mut dyn FnMut(&mut dyn BackingVault),
    ) -> Result<(), KvPagingError> {
        f(&mut self.0);
        Ok(())
    }
}

type Events = mpsc::UnboundedReceiver<std::result::Result<InferenceChunk, NativeFailure>>;

struct Live {
    conversation: usize,
    turn: usize,
    prompt: String,
    output: usize,
    events: Events,
    text: String,
    sent: usize,
    cancel: Option<usize>,
}

/// The clients of a script, stepped once per scheduler tick.
struct Clients {
    script: Script,
    live: Vec<Live>,
    /// Per conversation: its history, last prompt, next turn and the tick that turn is due.
    state: Vec<(String, String, usize, usize)>,
    tick: usize,
    /// The last tick in which a client got something or sent something.
    moved: usize,
    hits: BTreeMap<(usize, usize), usize>,
    problem: Option<String>,
    finish: Option<cuteafd_api::openai::InferenceFinishReason>,
}

fn reply(prompt: usize, output: usize) -> String {
    (0..output)
        .map(|i| {
            (if i == 0 {
                65 + prompt % 26
            } else {
                97 + (prompt + i) % 26
            }) as u8 as char
        })
        .collect()
}

fn system_prompt(rows: usize) -> String {
    make_prompt(3, rows)
}

impl Clients {
    fn new(script: &Script) -> Self {
        let state = script
            .conversations
            .iter()
            .map(|c| (system_prompt(c.system), String::new(), 0, c.start))
            .collect();
        Self {
            script: script.clone(),
            live: Vec::new(),
            state,
            tick: 0,
            moved: 0,
            hits: BTreeMap::new(),
            problem: None,
            finish: None,
        }
    }

    fn fail(&mut self, what: String) {
        self.problem.get_or_insert(what);
    }

    /// Read what arrived; a finished or cancelled request makes room for its next turn.
    fn read(&mut self, injected_fetch: bool, over: bool) {
        let mut live = std::mem::take(&mut self.live);
        live.retain_mut(|l| {
            let mut ended = false;
            let mut failed = None;
            loop {
                match l.events.try_recv() {
                    Ok(Ok(InferenceChunk::Ready { prompt_usage, .. })) => {
                        self.hits.insert(
                            (l.conversation, l.turn),
                            prompt_usage.prompt_cache_hit_tokens,
                        );
                    }
                    Ok(Ok(InferenceChunk::Text { content, .. })) => {
                        self.moved = self.tick;
                        l.text.push_str(&content);
                    }
                    Ok(Ok(InferenceChunk::Finish { finish_reason })) => {
                        self.finish = Some(finish_reason);
                        ended = true;
                    }
                    Ok(Ok(InferenceChunk::Token { .. })) => {}
                    Ok(Err(error)) => failed = Some(format!("{error:?}")),
                    Err(mpsc::error::TryRecvError::Empty) => break,
                    Err(mpsc::error::TryRecvError::Disconnected) => {
                        if !ended && failed.is_none() {
                            failed = Some("its channel closed without a finish".into());
                        }
                        break;
                    }
                }
            }
            let who = format!("conversation {} turn {}", l.conversation, l.turn);
            if let Some(error) = failed {
                let expected = (injected_fetch && error.contains("restore failed"))
                    || (over
                        && self.script.fatal.is_some()
                        && (error.contains("engine failure") || error.contains("shutting down")));
                if !expected {
                    self.fail(format!("{who} failed: {error}"));
                }
            } else if ended {
                // A prompt that ends where a turn ended takes its first token from that turn's
                // logits, where the simulator writes small letters.
                let want = reply(l.prompt.len(), l.output).to_ascii_lowercase();
                if l.text.to_ascii_lowercase() != want {
                    self.fail(format!(
                        "{who} (prompt {}) gave {} of {} tokens{} at tick {}, {:?}",
                        l.prompt.len(),
                        l.text.len(),
                        l.output,
                        if want.starts_with(&l.text.to_ascii_lowercase()) {
                            ""
                        } else {
                            ", and other ones"
                        },
                        self.tick,
                        self.finish
                    ));
                }
            } else if l.cancel.is_some_and(|after| self.tick >= l.sent + after) {
                if !reply(l.prompt.len(), l.output)
                    .to_ascii_lowercase()
                    .starts_with(&l.text.to_ascii_lowercase())
                {
                    self.fail(format!("{who} gave other tokens before its client left"));
                }
            } else {
                return true;
            }
            let (history, _, next, due) = &mut self.state[l.conversation];
            *history = format!("{}{}", l.prompt, l.text);
            *next = l.turn + 1;
            let think = self.script.conversations[l.conversation]
                .turns
                .get(*next)
                .map_or(0, |t| t.think);
            *due = self.tick + think;
            false
        });
        self.live = live;
    }

    fn send(&mut self, tx: &mpsc::Sender<NativeRequest>) {
        let busy: BTreeSet<usize> = self.live.iter().map(|l| l.conversation).collect();
        let waiting = |c: usize, state: &(String, String, usize, usize)| {
            !busy.contains(&c) && state.2 < self.script.conversations[c].turns.len()
        };
        let mut due: Vec<usize> = (0..self.state.len())
            .filter(|&c| waiting(c, &self.state[c]) && self.state[c].3 <= self.tick)
            .collect();
        if due.is_empty() && self.live.is_empty() {
            // The scheduler would sleep: nothing happens before the next prompt.
            due.extend(
                (0..self.state.len())
                    .filter(|&c| waiting(c, &self.state[c]))
                    .min_by_key(|&c| self.state[c].3),
            );
        }
        for c in due {
            let turn = self.state[c].2;
            let Turn {
                ask,
                user,
                output,
                cancel,
                ..
            } = self.script.conversations[c].turns[turn];
            let user = make_prompt((c * 31 + turn * 7 + 11) as u8, user);
            let (history, last, ..) = &self.state[c];
            let mut prompt = match ask {
                Ask::Again if !last.is_empty() => last.clone(),
                Ask::Branch { tenths } => {
                    format!("{}{user}", &history[..history.len() * tenths / 10])
                }
                _ => format!("{history}{user}"),
            };
            let output = output.min(self.script.rows() / 2);
            if prompt.len() + output > self.script.rows() {
                prompt = format!(
                    "{}{user}",
                    system_prompt(self.script.conversations[c].system)
                );
                prompt.truncate(self.script.rows() - output);
            }
            self.state[c].1 = prompt.clone();
            let (request, events) = native_request(&prompt, output);
            if tx.try_send(request).is_err() {
                self.fail("the scheduler no longer takes prompts".into());
                return;
            }
            self.moved = self.tick;
            self.live.push(Live {
                conversation: c,
                turn,
                prompt,
                output,
                events,
                text: String::new(),
                sent: self.tick,
                cancel,
            });
        }
    }

    /// Send what is due, or close the queue behind the last prompt.
    fn step(&mut self, tx: &Mutex<Option<mpsc::Sender<NativeRequest>>>, counts: &VaultCounts) {
        let mut tx = tx.lock().unwrap();
        if let Some(sender) = tx.as_ref() {
            self.send(sender);
        }
        if self.done() {
            counts.hurry.set(true);
            tx.take();
        }
    }

    fn done(&self) -> bool {
        self.live.is_empty()
            && self
                .state
                .iter()
                .zip(&self.script.conversations)
                .all(|(s, c)| s.2 >= c.turns.len())
    }
}

#[derive(Debug, Default)]
struct Report {
    ticks: usize,
    hits: BTreeMap<(usize, usize), usize>,
    deadlock_breaks: u64,
    tier: KvTierServingStats,
    injected: u64,
}

/// One script against a library that every script shares.
struct Bench<'a> {
    library: &'a NativeLibrary,
    head: CuteafdDeviceBuffer,
    stream: *mut std::ffi::c_void,
    tokenizer: &'a Path,
}

impl Bench<'_> {
    fn run(&self, script: &Script, tier_on: bool) -> Result<Report, String> {
        // A failed scheduler marks its engine for good: keep that inside this run.
        let _health =
            crate::shared::api::scope_engine_health(crate::shared::api::EngineHealth::new());
        let sim = MarkSimState::new(script.pages, script.marks, script.slots);
        let telemetry = Arc::new(Mutex::new(KvTierServingStats::default()));
        let counts = Rc::new(VaultCounts::default());
        let wake = Arc::new(tokio::sync::Notify::new());
        let (tx, mut rx) = mpsc::channel(64);
        let tx = Arc::new(Mutex::new(Some(tx)));
        let clients = Rc::new(RefCell::new(Clients::new(script)));
        let builder: MarkRuntimeBuilder<'_> = if tier_on {
            let (sim, telemetry, counts, wake) = (
                Arc::clone(&sim),
                Arc::clone(&telemetry),
                Rc::clone(&counts),
                Arc::clone(&wake),
            );
            let script = script.clone();
            Box::new(move |_, _, _| {
                let layout = |bytes: usize| {
                    KvVaultLayout::new(
                        script.vault_slots as u64,
                        1,
                        plain_page(PAGE_ROWS as u64, bytes as u64),
                        1,
                    )
                };
                let layouts = [layout(LATENT_ROW_BYTES)?, layout(INDEX_ROW_BYTES)?];
                let vault = SlowVault {
                    inner: HostDdr5Vault::new(&layouts, true, Some(Arc::clone(&sim.kv_mem)))?,
                    sim: Arc::clone(&sim),
                    counts: Rc::clone(&counts),
                    script: script.clone(),
                    waiting: BTreeMap::new(),
                    done: BTreeMap::new(),
                    next: 1,
                };
                let mut runtime = KvTierRuntime::new(
                    KvTierConfig {
                        mode: KvTierMode::HostDdr5,
                        native_unit_rows: PAGE_ROWS as u16,
                        max_restore_units_per_step: script.units,
                        max_evict_units_per_step: script.units,
                    },
                    Box::new(SlowServingVault(vault)),
                    None,
                    Box::new(MarkDualBankMapper::new()),
                    None,
                    WakeSignal::new(),
                    Arc::clone(&wake),
                    Arc::new(AtomicBool::new(false)),
                )?
                .with_max_poll_rounds_per_step(script.polls)
                .with_telemetry_observer(Arc::clone(&telemetry));
                if !script.paged {
                    runtime = runtime
                        .with_mark_vault(Box::new(sim.make_mark_vault(script.mark_vault_slots)));
                }
                Ok(Some(runtime))
            })
        } else {
            Box::new(|_, _, _| Ok(None))
        };
        let mut backend = make_backend(
            self.library,
            self.head,
            self.stream,
            script.pages,
            script.marks,
            2048,
            script.prefill_rows,
            script.slots,
            if script.bms {
                OpenPageRows::CarriedByMark
            } else {
                OpenPageRows::NoBmsPages
            },
            Arc::clone(&sim),
            builder,
        );
        backend.paged = script.paged;
        backend.decode_check_rows = 16;
        backend.on_tick = Some({
            let (clients, counts, tx) = (Rc::clone(&clients), Rc::clone(&counts), Arc::clone(&tx));
            let (wake, telemetry) = (Arc::clone(&wake), Arc::clone(&telemetry));
            let script = script.clone();
            Rc::new(move |cache, _| {
                let mut c = clients.borrow_mut();
                c.tick += 1;
                counts
                    .seals_peak
                    .set(counts.seals_peak.get().max(counts.seals_now.replace(0)));
                let pool = cache.pool();
                let held = (0..script.pages as u32)
                    .filter(|&p| pool.refs(p) > 0)
                    .count();
                if held + pool.free() != script.pages {
                    c.fail(format!(
                        "{held} pages held and {} free of {}",
                        pool.free(),
                        script.pages
                    ));
                }
                let steps = telemetry.lock().unwrap().max_eviction_steps_per_tick;
                if steps > 1 || counts.seals_peak.get() > 2 * script.units {
                    let peak = counts.seals_peak.get();
                    c.fail(format!(
                        "{steps} eviction steps and {peak} stores in one tick"
                    ));
                }
                if let Some(late) = counts.late.borrow_mut().take() {
                    c.fail(late);
                }
                c.read(counts.fetch_faults.get() > 0, false);
                if script.fatal.is_some_and(|at| c.tick >= at) {
                    anyhow::bail!("injected engine failure");
                }
                // Longer than any chain of stores one request can have to wait for.
                let chain = if number("CUTEAFD_KV_TIER_RANDOM_FAULTS", 0) > 0 { 40 * script.pages } else { 30 };
                if c.tick - c.moved > 5_000 + chain * script.seal_delay.max(script.fetch_delay) {
                    let waits: Vec<_> = c
                        .live
                        .iter()
                        .map(|l| {
                            (
                                l.conversation,
                                l.turn,
                                l.prompt.len(),
                                l.text.len(),
                                l.output,
                            )
                        })
                        .collect();
                    let (tick, moved) = (c.tick, c.moved);
                    c.fail(format!("no token since tick {moved} of {tick}; (conversation, turn, prompt, tokens, of) \
                        {waits:?}, {} tickets in all, {} faults, {} pages free, {:?}",
                        counts.submits.get(), counts.injected.get(), cache.pool().free(), telemetry.lock().unwrap()));
                }
                if let Some(problem) = &c.problem {
                    anyhow::bail!("{problem}");
                }
                c.step(&tx, &counts);
                wake.notify_one();
                Ok(())
            })
        });
        backend.on_idle = Some({
            // A request may end (a failed restore) in the tick that then goes to sleep.
            let (clients, counts, tx) = (Rc::clone(&clients), Rc::clone(&counts), Arc::clone(&tx));
            Rc::new(move || {
                let mut c = clients.borrow_mut();
                c.read(counts.fetch_faults.get() > 0, false);
                c.step(&tx, &counts);
            })
        });
        backend.on_shutdown = Some({
            let (clients, script) = (Rc::clone(&clients), script.clone());
            Rc::new(move |cache, family| {
                let mut c = clients.borrow_mut();
                if script.fatal.is_none() && c.problem.is_none() {
                    let kept = cache.snapshot_only_page_ids().len();
                    let free = cache.pool().free();
                    if kept + free != script.pages {
                        c.fail(format!(
                            "at the end: {kept} pages in snapshots, {free} free of {}",
                            script.pages
                        ));
                    }
                    cache.clear(family)?;
                    let (free, marks) = (cache.pool().free(), cache.mark_arena_free());
                    if free != script.pages || marks != cache.mark_arena_slots() {
                        c.fail(format!(
                            "lost for good: {} pages, {} marks",
                            script.pages - free,
                            cache.mark_arena_slots() - marks
                        ));
                    }
                }
                Ok(())
            })
        });
        let mut prefix = make_prefix_args(
            script.entries,
            if tier_on {
                KvTierModeArg::HostDdr5
            } else {
                KvTierModeArg::Off
            },
        );
        prefix.prefix_cache_min_tokens = 1;
        prefix.prefix_point_gap = script.point_gap;
        prefix.reserve.kv_decode_reserve_chunk = PAGE_ROWS;
        let stats = Mutex::new(serde_json::Value::Null);
        let mut media =
            MediaAdmission::new(EmbeddingCache::new(0), crate::shared::qwen::Encoder::Off, 4);
        let (over, watch) = std::sync::mpsc::channel::<()>();
        let result = std::thread::scope(|scope| {
            // A lost request leaves the scheduler asleep in its queue; closing the queue ends it.
            let guard = Arc::clone(&tx);
            scope.spawn(move || {
                if watch
                    .recv_timeout(Duration::from_secs(60))
                    .is_err_and(|e| e == std::sync::mpsc::RecvTimeoutError::Timeout)
                {
                    guard.lock().unwrap().take();
                }
            });
            let result = schedule(
                &backend,
                self.tokenizer,
                &mut rx,
                &stats,
                script.slots,
                Drafts::None,
                Default::default(),
                Vec::new(),
                DecodeShareArgs {
                    decode_share: if script.share { 1e-9 } else { 0.0 },
                },
                &prefix,
                LoopAbortConfig {
                    run: 0,
                    copies: 8,
                    fast_span: 0,
                    fast_copies: 8,
                },
                SelectPlacement::Host,
                &mut media,
                None,
                None,
                || Ok(()),
            );
            drop(over);
            result
        });
        drop(rx);
        let mut c = clients.borrow_mut();
        c.read(counts.fetch_faults.get() > 0, true);
        if script.fatal.is_none() {
            if let Err(error) = &result {
                c.fail(format!("the scheduler stopped: {error:#}"));
            }
            if !c.done() {
                let left: Vec<_> = c
                    .live
                    .iter()
                    .map(|l| (l.conversation, l.turn, l.text.len()))
                    .collect();
                c.fail(format!(
                    "requests without an end (conversation, turn, tokens): {left:?}"
                ));
            }
        } else if !c.live.is_empty() {
            c.fail("a client heard nothing about the engine failure".into());
        }
        let tier = telemetry.lock().unwrap().clone();
        if tier_on && c.problem.is_none() && script.fatal.is_none() {
            // A vault that went down is given up as a whole, with its slots.
            if counts.reserved.get() != 0 && tier.primary_active {
                c.fail(format!(
                    "{} vault slots still taken after shutdown ({} faults), {tier:?}",
                    counts.reserved.get(),
                    counts.injected.get()
                ));
            }
            if tier.marks.as_ref().is_some_and(|m| m.used_slots != 0) {
                c.fail(format!(
                    "vault marks still taken after shutdown: {:?}",
                    tier.marks
                ));
            }
            if !tier.shutdown_completed {
                c.fail("the tier did not shut down".into());
            }
        }
        let breaks = stats.lock().unwrap()["kv_reserve"]["deadlock_breaks"]
            .as_u64()
            .unwrap_or(0);
        if let Some(problem) = c.problem.take() {
            return Err(format!("{problem} ({breaks} deadlock breaks)"));
        }
        Ok(Report {
            ticks: c.tick,
            hits: std::mem::take(&mut c.hits),
            deadlock_breaks: breaks,
            tier,
            injected: counts.injected.get(),
        })
    }

    /// Both runs of a script, or what is wrong with it.
    fn check(&self, script: &Script) -> Result<(Report, Report), String> {
        let off = self
            .run(script, false)
            .map_err(|e| format!("tier off: {e}"))?;
        let on = self
            .run(script, true)
            .map_err(|e| format!("tier on: {e}"))?;
        if on.deadlock_breaks > off.deadlock_breaks {
            return Err(format!(
                "{} deadlock breaks, {} with the tier off",
                on.deadlock_breaks, off.deadlock_breaks
            ));
        }
        Ok((off, on))
    }

    /// The smallest script found that still fails.
    fn shrink(&self, mut script: Script) -> (Script, String) {
        // The same kind of failure: the message up to its first number.
        let kind = |why: &str| {
            why.chars()
                .take_while(|c| !c.is_ascii_digit())
                .collect::<String>()
                + if why.contains("still taken") {
                    "taken"
                } else {
                    ""
                }
        };
        let mut why = self
            .check(&script)
            .err()
            .unwrap_or_else(|| "does not repeat".into());
        let started = std::time::Instant::now();
        while started.elapsed() < Duration::from_secs(90) {
            let mut better = None;
            for candidate in smaller(&script) {
                if let Err(error) = self.check(&candidate) {
                    if kind(&error) == kind(&why) {
                        better = Some((candidate, error));
                        break;
                    }
                }
            }
            match better {
                Some((s, e)) => (script, why) = (s, e),
                None => break,
            }
        }
        (script, why)
    }
}

fn smaller(script: &Script) -> Vec<Script> {
    let mut out = Vec::new();
    let mut with = |change: &dyn Fn(&mut Script)| {
        let mut s = script.clone();
        change(&mut s);
        if format!("{s:?}") != format!("{script:?}") {
            out.push(s);
        }
    };
    let n = script.conversations.len();
    for c in 0..n {
        if n > 1 {
            with(&|s| {
                s.conversations.remove(c);
            });
        }
        let turns = script.conversations[c].turns.len();
        if turns > 1 {
            with(&|s| {
                s.conversations[c].turns.pop();
            });
            with(&|s| {
                s.conversations[c].turns.remove(0);
            });
        }
    }
    with(&|s| s.faults = Faults::None);
    with(&|s| s.fatal = None);
    with(&|s| s.bms = false);
    with(&|s| s.point_gap = 0);
    with(&|s| s.share = false);
    with(&|s| s.fetch_delay = 0);
    with(&|s| s.seal_delay = 0);
    with(&|s| s.seal_delay /= 2);
    with(&|s| s.vault_slots = 128);
    with(&|s| s.mark_vault_slots = 64);
    with(&|s| s.units = 4);
    with(&|s| s.polls = 8);
    with(&|s| s.prefill_rows = 512);
    with(&|s| s.slots = (s.slots - 1).max(1));
    with(&|s| s.entries = (s.entries - 1).max(1));
    with(&|s| s.pages += 4 * usize::from(s.pages < 24));
    for c in 0..n {
        with(&|s| s.conversations[c].start = 0);
        with(&|s| s.conversations[c].start /= 2);
        with(&|s| s.conversations[c].system = 0);
        for t in 0..script.conversations[c].turns.len() {
            with(&|s| s.conversations[c].turns[t].ask = Ask::Next);
            with(&|s| s.conversations[c].turns[t].cancel = None);
            with(&|s| s.conversations[c].turns[t].think = 0);
            with(&|s| s.conversations[c].turns[t].output = 1);
            with(&|s| {
                s.conversations[c].turns[t].output = (s.conversations[c].turns[t].output / 2).max(1)
            });
            with(&|s| s.conversations[c].turns[t].user = 1);
            with(&|s| {
                s.conversations[c].turns[t].user = (s.conversations[c].turns[t].user / 2).max(1)
            });
        }
    }
    out
}

#[test]
fn random_sequences_keep_every_token_page_and_mark() -> anyhow::Result<()> {
    check_random_sequences(false)
}

#[test]
fn random_common_system_prompt_keeps_every_token_page_and_mark() -> anyhow::Result<()> {
    check_random_sequences(true)
}

fn check_random_sequences(common: bool) -> anyhow::Result<()> {
    let first = number("CUTEAFD_KV_TIER_RANDOM_SEED", 1_521_000);
    let count = number("CUTEAFD_KV_TIER_RANDOM_COUNT", 40);
    let one = std::env::var("CUTEAFD_KV_TIER_RANDOM_ONE")
        .ok()
        .map(|v| v.parse::<u64>().expect("a seed"));
    let fixture = Fixture::build_for_tests()?;
    let library = fixture.load()?;
    fixture.configure_memory(&library, 0, 1 << 30)?;
    fixture.immediate_copies(&library)?;
    let device = Device {
        library: &library,
        id: 0,
    };
    let stream = DeviceStream::new(device)?;
    let head = Allocation::new(
        device,
        4 * TEST_VOCAB * 4,
        Tag::workspace("test/random-head"),
    )?;
    let dir = exact_byte_tokenizer();
    let bench = Bench {
        library: &library,
        head: head.buffer,
        stream: stream.raw,
        tokenizer: dir.path(),
    };

    let started = std::time::Instant::now();
    let mut failures = Vec::new();
    let mut sum: BTreeMap<&str, u64> = BTreeMap::new();
    let mut worse: Vec<(i64, u64)> = Vec::new();
    let seeds: Vec<u64> = match one {
        Some(seed) => vec![seed],
        None => CUT_A_REPLY
            .into_iter()
            .chain(first..first + count)
            .collect(),
    };
    for seed in seeds {
        let script = Script::random(seed, common);
        if one.is_some() {
            println!("{script:#?}");
        }
        let mut script = script;
        if number("CUTEAFD_KV_TIER_RANDOM_FAULTS", 0) > 0 && script.faults != Faults::Down {
            script.faults = Faults::Rare;
        }
        match bench.check(&script) {
            Ok((off, on)) => {
                if script.paged {
                    for (name, n) in [
                        ("paged: hit tokens", on.hits.values().sum::<usize>() as u64),
                        ("paged: hit tokens, tier off", off.hits.values().sum::<usize>() as u64),
                        ("paged: vault writes", on.tier.accounting.vault_writes_submitted),
                        ("paged: restores", on.tier.accounting.restores_completed),
                        ("paged: clean drops", on.tier.accounting.card_clean_drops),
                    ] {
                        *sum.entry(name).or_default() += n;
                    }
                }
                let t = &on.tier;
                for (name, n) in [
                    ("ticks", on.ticks as u64),
                    ("vaulted", t.marks.as_ref().map_or(0, |m| m.captures)),
                    ("restored", t.marks.as_ref().map_or(0, |m| m.restores)),
                    ("clean drops", t.accounting.card_clean_drops),
                    ("prompts skipped", t.prompt_captures_skipped_blocked),
                    (
                        "turns dropped for pages",
                        t.deferred_captures_dropped_pressure,
                    ),
                    ("injected faults", on.injected),
                    ("deadlock breaks", on.deadlock_breaks),
                    ("deadlock breaks, tier off", off.deadlock_breaks),
                    ("hit tokens", on.hits.values().sum::<usize>() as u64),
                    (
                        "hit tokens, tier off",
                        off.hits.values().sum::<usize>() as u64,
                    ),
                ] {
                    *sum.entry(name).or_default() += n;
                }
                let gain = on.hits.values().sum::<usize>() as i64
                    - off.hits.values().sum::<usize>() as i64;
                worse.push((gain, seed));
                if one.is_some() {
                    println!("off {:?}\non {:?}\n{t:?}", off.hits, on.hits);
                }
            }
            Err(error) => {
                if failures.len() < 40 {
                    println!("seed {seed}: {error}");
                }
                failures.push(seed);
                if failures.len() <= number("CUTEAFD_KV_TIER_RANDOM_SHRINK", 1) as usize {
                    let (small, why) = bench.shrink(script);
                    println!("smallest sequence for seed {seed}: {why}\n{small:#?}");
                }
            }
        }
    }
    worse.sort();
    println!(
        "seeds {first}..{}: {:?}, {sum:?}",
        first + count,
        started.elapsed()
    );
    println!(
        "fewest hits against tier off (tokens, seed): {:?}",
        &worse[..worse.len().min(8)]
    );
    assert!(
        failures.is_empty(),
        "{} failing seeds: {failures:?}",
        failures.len()
    );
    Ok(())
}
