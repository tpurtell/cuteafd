//! Rank-local target and dSpark decode/verify sections on the shared bounded ARC controller.
//! Only persistent, already-uploaded operands may be captured; Spark and P2P
//! collectives, CPU metadata staging, H2D uploads, host selectors and prefix
//! publication remain outside capture.
use crate::shared::{
    decode_graph::{
        self, ProjectionThreshold, check_bucket_thresholds,
        device::{self, Basis, Cycle, Preference, Site},
        GraphBank, GraphOwner,
    },
    memory::device::Stream,
};
use anyhow::{Result, ensure};
use cuteafd_ffi::ernie55_flash::dspark::{MEMBERS, WIDTH};
use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
    rc::Rc,
};

pub(super) const SITES: &decode_graph::sites::Table = &[(
    "ernie55_flash.target_section",
    decode_graph::sites::Scope::Local,
    "forward.rs, executor.rs, stage.rs, proposal.rs: rank-local decode/verify sections \
     (HcaLocal, HcaSpark, HcaPre, HcaPostLocal, HcaPostSpark, HcaProduce, HcaFinish, \
     HcaPostAndRoute, MlaPre, MlaPostLocal, MlaPostSpark, MlaPost, FfnLand, Tail, \
     DraftOne, DraftAttend, DraftOutput, DraftRoute, DraftPrepare, DraftSelect) captured on \
     each rank's exclusive stream; prefill, scoring, pre-layer H2D metadata uploads, token \
     embed, non-deferred commit_hca, mla.select, dSpark tap/project/prepare/publish, \
     WaveIo upload/collect, TP2 PeerExchange/F32Meet/Handoff and Spark exchange send/land \
     stay outside capture",
)];

fn spans() -> bool {
    decode_graph::sites::spans(SITES, "ernie55_flash.target_section", false)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Section {
    /// TP1 deferred-HCA whole layer (`prev_ffn?` + attention + `mhc_post_pre` + dense/route [+ EXL3]).
    HcaLocal,
    HcaSpark,
    /// TP1/TP2 non-deferred HCA pre-commit (`prev_ffn?` -> `mhc_post_pre`/`mhc_pre` + `hca_input` + `hca_read`).
    HcaPre,
    /// TP1 non-deferred HCA post-commit (`vha_partial..o_proj` + `mhc_post_pre` + dense/route [+ EXL3]).
    HcaPostLocal,
    HcaPostSpark,
    /// TP2 deferred-HCA producer (`prev_ffn?` -> `mhc_post_pre`/`mhc_pre` + `hca_input` + `hca_read` + `vha_partial`).
    HcaProduce,
    /// TP2 HCA post-VHA reduce (`hca_vha_apply + hca_output`).
    HcaFinish,
    /// TP2 post-attention FFN frontend (`[o_proj egress]` + `mhc_post_pre` + dense/route [+ EXL3]).
    HcaPostAndRoute,
    /// MLA attention pre-select (`prev_ffn?` -> `mhc_post_pre`/`mhc_pre` + owner projections/pack/absorb/indexer).
    MlaPre,
    /// TP1 MLA attention post-select fused with `mhc_post_pre` and FFN frontend.
    MlaPostLocal,
    MlaPostSpark,
    /// TP2 MLA owner post-select (`mla.attention..o_proj`) before `peer.push`.
    MlaPost,
    /// Post-FFN completion (`[w2 egress] + latent_finish + moe_post`).
    FfnLand,
    /// Terminal head preparation (`prev_ffn? + copy + head_features`); live-row projection/finish are eager.
    Tail,
    /// TP1 bundled dSpark complete wave (`embed + 3 stages + 7-step proposal`).
    DraftOne,
    /// TP2 bundled dSpark rank-local segments around `F32Meet`/`Handoff`.
    DraftAttend,
    DraftOutput,
    DraftRoute,
    DraftPrepare,
    DraftSelect,
}

impl Section {
    /// Maximum layer/step index for bundled dSpark sections (`None` for target sections).
    pub(crate) const fn draft_max_layers(self) -> Option<usize> {
        match self {
            Self::DraftAttend | Self::DraftOutput | Self::DraftRoute => Some(3),
            Self::DraftSelect => Some(WIDTH),
            Self::DraftOne | Self::DraftPrepare => Some(1),
            Self::HcaLocal
            | Self::HcaSpark
            | Self::HcaPre
            | Self::HcaPostLocal
            | Self::HcaPostSpark
            | Self::HcaProduce
            | Self::HcaFinish
            | Self::HcaPostAndRoute
            | Self::MlaPre
            | Self::MlaPostLocal
            | Self::MlaPostSpark
            | Self::MlaPost
            | Self::FfnLand
            | Self::Tail => None,
        }
    }

    pub(crate) const fn is_draft(self) -> bool {
        self.draft_max_layers().is_some()
    }

    /// Whether every operation of this target section has a qualified
    /// `*_live` twin. Live buckets capture only these with the step header
    /// bound; every other section (HCA, tail, dSpark) captures its exact
    /// programs at bucket rows, exactly like the padded ladder.
    pub(crate) const fn live(self) -> bool {
        matches!(self, Self::MlaPre | Self::MlaPostLocal | Self::MlaPostSpark | Self::MlaPost | Self::FfnLand)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Key {
    pub layer: usize,
    pub rows: usize,
    pub section: Section,
    /// True when the preceding layer's deferred FFN finish is fused into this section's start.
    pub prev_ffn: bool,
}

impl Key {
    pub(crate) const fn new(layer: usize, rows: usize, section: Section, prev_ffn: bool) -> Self {
        Self { layer, rows, section, prev_ffn }
    }
}

pub(crate) const TARGET_BASE_BUCKETS: [usize; 6] = [1, 4, 8, 16, 32, 64];
/// Target EXL3 `Exl3RowPolicy::Nearest` switches.
const EXL3_EDGES: [usize; 3] = [1, 16, 80];
pub(crate) const DSPARK_BASE_BUCKETS: [usize; 5] = [1, 2, 4, 8, 16];

/// Compute target decode/verify row buckets up to `head_rows`, merging any
/// native projection crossovers below `head_rows` so padding never straddles a kernel boundary.
pub(crate) fn row_buckets(head_rows: usize, thresholds: &[usize]) -> Result<Vec<usize>> {
    ensure!(head_rows > 0, "ERNIE decode row capacity must be positive");
    let mut buckets: Vec<usize> = TARGET_BASE_BUCKETS
        .into_iter()
        .chain(thresholds.iter().copied())
        .chain(std::iter::once(head_rows))
        .filter(|&b| b > 0 && b <= head_rows)
        .collect();
    buckets.sort_unstable();
    buckets.dedup();
    Ok(buckets)
}

/// The padded family ladder, aligned to every projection route threshold and
/// the target EXL3 `Exl3RowPolicy::Nearest` switches ([`EXL3_EDGES`]).
pub(crate) fn validate_target_buckets(
    head_rows: usize,
    linear_thresholds: &[usize],
    has_exl3: bool,
) -> Result<Vec<usize>> {
    let mut all_thresholds = linear_thresholds.to_vec();
    let mut checks: Vec<ProjectionThreshold> = linear_thresholds
        .iter()
        .copied()
        .filter(|&t| t > 0 && t < head_rows)
        .map(|skinny_rows| ProjectionThreshold {
            name: "ernie55.linear",
            skinny_rows,
        })
        .collect();
    if has_exl3 {
        for edge in EXL3_EDGES {
            if edge < head_rows {
                all_thresholds.push(edge);
                checks.push(ProjectionThreshold {
                    name: "ernie55.exl3",
                    skinny_rows: edge,
                });
            }
        }
    }
    let buckets = row_buckets(head_rows, &all_thresholds)?;
    check_bucket_thresholds(&buckets, &checks)?;
    Ok(buckets)
}

/// Live mode uses the shared ladder, not ERNIE's legacy expanded projection
/// ladder. Sections without live twins (HCA, the tail and its resident EXL3
/// experts) capture their exact programs at these bucket rows, so the ladder
/// must not straddle a projection or EXL3 route edge either. The native HCA
/// exact-row dispatch uses its decode route through row 64; wider ERNIE
/// decode remains unqualified until the strict route audit passes.
pub(crate) fn validate_live_target_buckets(
    head_rows: usize, linear_thresholds: &[usize], has_exl3: bool,
) -> Result<Vec<usize>> {
    ensure!((1..=64).contains(&head_rows), "ERNIE live decode capacity exceeds the exact HCA decode route");
    let buckets: Vec<usize> = crate::shared::decode_graph::zero_waste_row_buckets(head_rows)
        .iter().copied().filter(|&rows| rows < head_rows)
        .chain(std::iter::once(head_rows)).collect();
    let mut checks: Vec<_> = linear_thresholds.iter().copied()
        .filter(|&skinny_rows| skinny_rows > 0 && skinny_rows < head_rows)
        .map(|skinny_rows| ProjectionThreshold { name: "ernie55.linear", skinny_rows })
        .collect();
    if has_exl3 {
        checks.extend(EXL3_EDGES.into_iter().filter(|&edge| edge < head_rows)
            .map(|skinny_rows| ProjectionThreshold { name: "ernie55.exl3", skinny_rows }));
    }
    check_bucket_thresholds(&buckets, &checks)?;
    Ok(buckets)
}

#[test]
fn live_target_buckets_use_shared_ladder_and_reject_straddled_routes() {
    assert_eq!(validate_live_target_buckets(64, &[1, 8, 16, 32, 48], true).unwrap(),
        [1, 4, 8, 16, 32, 48, 64]);
    assert_eq!(validate_live_target_buckets(17, &[8, 16], true).unwrap(), [1, 4, 8, 16, 17]);
    assert!(validate_live_target_buckets(64, &[17], false).is_err());
    assert!(validate_live_target_buckets(65, &[], false).is_err());
    // The shared ladder holds the EXL3 edges below 64 (1 and 16): never straddled.
    for head_rows in 1..=64 {
        assert!(validate_live_target_buckets(head_rows, &[], true).is_ok(), "{head_rows}");
    }
}

/// ERNIE cleared bitwise spec==decode + ABBA qualification for zero-waste live buckets
/// (#314: both MC K8 compact cards), so unset/`auto` go live when every twin, ABI
/// symbol and route threshold is present and keep the padded ladder otherwise.
pub(crate) const LIVE_QUALIFIED: bool = true;

/// The live ladder a rank captures, or `None` for the padded family ladder
/// ([`validate_target_buckets`]). Shared resolver order: `off` and graphs that will
/// not capture (`--decode-graphs false`, or a zero reserve on every rank) keep the
/// padded ladder; unqualified `auto` keeps it without probing; qualified `auto` probes
/// and keeps it on a context-split launch, a straddled route threshold or any `missing`
/// live program, where `on` fails closed.
pub(crate) fn resolve_live_bucket_decision(
    mode: decode_graph::DecodeGraphBuckets, graphs: decode_graph::DecodeGraphState,
    context_split: bool, head_rows: usize, linear_thresholds: &[usize], has_exl3: bool,
    missing: impl FnOnce(&[usize]) -> Vec<String>,
) -> Result<(Option<Vec<usize>>, decode_graph::BucketResolution)> {
    use decode_graph::{DecodeGraphBuckets, LiveDecodeRequirements, resolve_bucket_resolution};
    let buckets = validate_live_target_buckets(head_rows, linear_thresholds, has_exl3);
    let decision = resolve_bucket_resolution(
        "ernie55_flash", mode, graphs, buckets.as_deref().unwrap_or(&[]), None,
        || {
            if mode == DecodeGraphBuckets::Auto && !LIVE_QUALIFIED {
                return LiveDecodeRequirements::ineligible("ERNIE live buckets await physical qualification");
            }
            if context_split {
                return LiveDecodeRequirements::ineligible("ERNIE context-split live exchange is unqualified");
            }
            LiveDecodeRequirements::checked(Vec::new(),
                buckets.as_deref().map(missing).unwrap_or_default())
        },
        |_| buckets.as_ref().map(|_| ()).map_err(|e| anyhow::anyhow!("{e:#}")),
    )?;
    Ok((if decision.active() { Some(buckets?) } else { None }, decision))
}
#[cfg(test)]
fn resolve_live_buckets(
    mode: decode_graph::DecodeGraphBuckets, graphs: decode_graph::DecodeGraphState,
    context_split: bool, head_rows: usize, linear_thresholds: &[usize], has_exl3: bool,
    missing: impl FnOnce(&[usize]) -> Vec<String>,
) -> Result<Option<Vec<usize>>> {
    Ok(resolve_live_bucket_decision(mode, graphs, context_split, head_rows, linear_thresholds, has_exl3, missing)?.0)
}

#[test]
fn live_buckets_resolve_qualified_auto_live_and_fail_on_closed() {
    use decode_graph::{DecodeGraphBuckets::{Auto, Off, On}, DecodeGraphState::{Captured, NoReserve, Off as Eager}};
    let edges = [8, 16, 32, 48];
    let none = |_: &[usize]| Vec::new();
    let ladder = vec![1, 4, 8, 16, 32, 48, 64];
    assert!(LIVE_QUALIFIED);
    // Qualified auto goes live with every twin and keeps the padded ladder without one.
    assert_eq!(resolve_live_buckets(Auto, Captured, false, 64, &edges, true, none).unwrap(), Some(ladder.clone()));
    assert_eq!(resolve_live_buckets(Auto, Captured, false, 64, &edges, true, |_| vec!["x_live".into()]).unwrap(), None);
    // Off never probes.
    let probe = |_: &[usize]| -> Vec<String> { panic!("off must not probe") };
    assert_eq!(resolve_live_buckets(Off, Captured, false, 64, &edges, true, probe).unwrap(), None);
    assert_eq!(resolve_live_buckets(On, Captured, false, 64, &edges, true, none).unwrap(), Some(ladder.clone()));
    // Every bucket is probed for its exact route's live programs.
    let seen = std::cell::RefCell::new(Vec::new());
    resolve_live_buckets(On, Captured, false, 64, &edges, true, |b| { seen.borrow_mut().extend_from_slice(b); Vec::new() }).unwrap();
    assert_eq!(*seen.borrow(), ladder);
    // On fails closed: eager decode, an all-zero reserve, context-split, a missing twin,
    // a straddled route edge, a decode capacity past the HCA decode route.
    for (graphs, split, rows, edges, missing, needle) in [
        (Eager, false, 64, &edges[..], None, "--decode-graphs true"),
        (NoReserve, false, 64, &edges[..], None, "GPU_GRAPH_RESERVE"),
        (Captured, true, 64, &edges[..], None, "context-split"),
        (Captured, false, 64, &edges[..], Some("ernie55f_router_live"), "ernie55f_router_live"),
        (Captured, false, 64, &[8, 24][..], None, "24"),
        (Captured, false, 96, &edges[..], None, "HCA decode route"),
    ] {
        let err = resolve_live_buckets(On, graphs, split, rows, edges, true,
            |_| missing.map(|m: &str| vec![m.to_owned()]).unwrap_or_default()).unwrap_err();
        assert!(format!("{err:#}").contains(needle), "{needle}: {err:#}");
        // Qualified auto keeps the padded ladder where on fails closed.
        assert_eq!(resolve_live_buckets(Auto, graphs, split, rows, edges, true,
            |_| missing.map(|m: &str| vec![m.to_owned()]).unwrap_or_default()).unwrap(), None, "{needle}");
    }
}

/// Planner/engine agreement on the graph reserve. Admission charges ERNIE's
/// one measured census (`ernie55_graphs::reserve_policy`) whatever
/// `DECODE_GRAPH_BUCKETS` asks, and the engine resolves every mode against
/// that admitted reserve: `on` and qualified `auto` go live on it, `off` keeps
/// the padded ladder, and none runs decode eagerly. The census bounds live
/// buckets because they capture the padded walk's own section keys, one
/// graph each (`live_buckets_replay_every_non_live_section_and_count_eager_tails`),
/// on a ladder that adds at most the 48 rung.
#[test]
fn every_bucket_mode_resolves_on_the_admitted_census_reserve() -> Result<()> {
    use cuteafd_loader::{placement::AttentionPlacement,
        serving_capacity::ernie55_graphs::{ErnieGraphLayout, reserve_policy}};
    use decode_graph::{DecodeGraphBuckets::{Auto, Off, On}, DecodeGraphState};
    cuteafd_core::memory_policy::MemoryPolicy::default().scoped(|| -> Result<()> {
        for (gpus, sparks) in [(1, 2), (2, 0)] {
            let layout = ErnieGraphLayout::resolve(gpus, sparks, AttentionPlacement::Layers);
            ensure!(layout.is_some(), "measured ERNIE layout {gpus} RTX + {sparks} Sparks");
            let reserve = (0..gpus).map(|rank| reserve_policy(layout, gpus, rank, true))
                .collect::<Result<Vec<_>, _>>()?;
            ensure!(reserve.iter().all(|policy| policy.source == "working-set reserve" && policy.bytes > 0));
            let state = DecodeGraphState::effective(true, reserve.iter().copied());
            assert_eq!(state, DecodeGraphState::Captured);
            for (mode, live) in [(Off, false), (Auto, true), (On, true)] {
                let resolved = resolve_live_buckets(mode, state, false, 64, &[], true, |_| Vec::new())?;
                assert_eq!(resolved.is_some(), live, "{mode:?} {gpus} RTX");
            }
        }
        Ok(())
    })?;
    let padded = validate_target_buckets(64, &[], true)?;
    let live = validate_live_target_buckets(64, &[], true)?;
    assert_eq!(live.iter().filter(|rung| !padded.contains(rung)).collect::<Vec<_>>(), [&48]);
    Ok(())
}

pub(crate) fn bucket_rows(rows: usize, buckets: &[usize]) -> usize {
    buckets.iter().copied().find(|&b| b >= rows).unwrap_or(rows)
}

/// Member-count buckets for bundled dSpark (`1..=16` members, `rows = members * 7`).
/// Each linear threshold `T` adds `members = T / 7` (`m <= T/7` stays `<= T`,
/// `(T/7 + 1) * 7 > T`) so padding never straddles a stage projection boundary.
pub(crate) fn dspark_row_buckets(thresholds: &[usize]) -> Result<Vec<usize>> {
    let mut buckets: Vec<usize> = DSPARK_BASE_BUCKETS
        .into_iter()
        .chain(
            thresholds
                .iter()
                .copied()
                .filter(|&t| t >= WIDTH && t < MEMBERS * WIDTH)
                .map(|t| (t / WIDTH).clamp(1, MEMBERS)),
        )
        .collect();
    buckets.sort_unstable();
    buckets.dedup();
    // Validate in the discrete member domain (`m * WIDTH`): a batch of `m` members
    // padded to `bucket_m` cannot cross inclusive threshold `t` iff `!(prev_m < t / WIDTH < bucket_m)`.
    let checks: Vec<ProjectionThreshold> = thresholds
        .iter()
        .copied()
        .filter(|&t| t >= WIDTH && t < MEMBERS * WIDTH)
        .map(|skinny_rows| ProjectionThreshold {
            name: "ernie55.dspark",
            skinny_rows: skinny_rows / WIDTH,
        })
        .collect();
    check_bucket_thresholds(&buckets, &checks)?;
    Ok(buckets)
}

pub(crate) fn capture_cycle(cycle: Cycle) -> bool {
    matches!(cycle, Cycle::Decode | Cycle::Verify)
}

#[derive(Clone, Copy)]
struct Limits {
    layers: usize,
    rows: usize,
    slots: usize,
}
impl Limits {
    fn validate(self, key: Key) -> Result<()> {
        // Sections capture the serialized decode unit on slot 0; further ordinary slots are eager prefill units.
        ensure!(self.slots >= 1, "ERNIE graph bank expects an ordinary decode unit");
        if let Some(max_layer) = key.section.draft_max_layers() {
            ensure!(
                key.rows > 0 && key.rows <= MEMBERS && key.layer < max_layer,
                "ERNIE draft graph section geometry"
            );
        } else {
            ensure!(
                key.rows > 0 && key.rows <= self.rows && key.layer < self.layers,
                "ERNIE graph section geometry"
            );
        }
        Ok(())
    }
}

pub(crate) struct TargetGraphs<'a> {
    bank: RefCell<GraphBank<Key, GraphOwner<'a, ()>>>,
    stream: Rc<Stream<'a>>,
    touched: RefCell<HashSet<Key>>,
    eager: RefCell<HashSet<Key>>,
    cycle: Cell<Cycle>,
    first_touch_pending: Cell<bool>,
    rank: usize,
    limits: Limits,
    buckets: Vec<usize>,
    draft_buckets: RefCell<Vec<usize>>,
    live_buckets: RefCell<Option<Vec<usize>>>,
}

impl<'a> TargetGraphs<'a> {
    pub fn new(
        stream: Rc<Stream<'a>>,
        rank: usize,
        layers: usize,
        rows: usize,
        slots: usize,
        buckets: Vec<usize>,
    ) -> Result<Self> {
        ensure!(!buckets.is_empty() && buckets.last().copied() == Some(rows),
            "ERNIE target buckets must end at decode head capacity");
        Ok(Self {
            bank: RefCell::new(GraphBank::with_family("ernie55_flash")),
            stream,
            touched: RefCell::new(HashSet::new()),
            eager: RefCell::new(HashSet::new()),
            cycle: Cell::new(Cycle::Other),
            first_touch_pending: Cell::new(false),
            rank,
            limits: Limits { layers, rows, slots },
            buckets,
            draft_buckets: RefCell::new(DSPARK_BASE_BUCKETS.to_vec()),
            live_buckets: RefCell::new(None),
        })
    }

    pub fn set_draft_buckets(&self, buckets: Vec<usize>) -> Result<()> {
        ensure!(
            !buckets.is_empty() && buckets.last().copied() == Some(MEMBERS),
            "ERNIE draft buckets must cover up to {MEMBERS} members"
        );
        *self.draft_buckets.borrow_mut() = buckets;
        Ok(())
    }

    pub fn attach(&self, policy: cuteafd_loader::placement::graph_reserve::Resolved) -> Result<()> {
        // Decode and verify capture on slot 0 only; further slots are eager prefill units.
        ensure!(
            self.limits.slots >= 1 && !self.bank.borrow().cache_attached(),
            "ERNIE private graph bank requires a fresh serialized decode unit"
        );
        let d = self.stream.device;
        self.bank.borrow_mut().attach_device(
            d.library,
            d.id,
            policy.bytes,
            Site {
                name: "ernie55_flash.target_section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: spans(),
            },
        )?;
        device::set_reserve_policy(d.id, policy)
    }

    pub fn attached(&self) -> bool {
        self.bank.borrow().cache_attached()
    }
    pub fn active(&self) -> bool {
        capture_cycle(self.cycle.get()) && self.attached()
    }
    pub(super) fn live_active(&self) -> bool {
        self.live_buckets.borrow().is_some()
    }

    /// Set only before graph attachment or any capture, after all consumer
    /// bindings/owner admission have passed. Do not mutate a live bank's keys.
    pub(super) fn configure_live_buckets(&self, buckets: Vec<usize>) -> Result<()> {
        ensure!(!self.attached() && self.touched.borrow().is_empty()
            && !buckets.is_empty() && buckets.last() == self.buckets.last(),
            "ERNIE live bucket configuration after attachment or inconsistent capacity");
        *self.live_buckets.borrow_mut() = Some(buckets);
        Ok(())
    }

    pub fn bucket_rows(&self, rows: usize) -> usize {
        if self.attached() {
            let live = self.live_buckets.borrow();
            bucket_rows(rows, live.as_deref().unwrap_or(&self.buckets))
        } else {
            rows
        }
    }
    pub fn draft_bucket_rows(&self, members: usize) -> usize {
        if self.attached() {
            bucket_rows(members, &self.draft_buckets.borrow())
        } else {
            members
        }
    }
    pub fn target_buckets(&self) -> Vec<usize> {
        self.live_buckets.borrow().clone().unwrap_or_else(|| self.buckets.clone())
    }
    pub fn cycle(&self, cycle: Cycle) {
        self.cycle.set(cycle);
        self.bank.borrow_mut().cache_cycle(cycle);
    }
    pub fn first_touch_pending(&self) -> bool {
        self.first_touch_pending.get()
    }
    pub fn needs_boundary(&self) -> bool {
        self.bank.borrow().cache_needs_boundary()
    }
    pub fn observed(&self) {
        self.first_touch_pending.set(false);
    }
    pub fn tick(&self) {
        self.bank.borrow_mut().cache_tick();
    }
    pub fn visit(&self, visit: &mut device::GraphVisitor<'_>) -> Result<()> {
        visit(
            self.stream.device.id,
            "ernie55_flash.target_section",
            spans(),
            &mut *self.bank.borrow_mut(),
        )
    }

    /// Enqueue one section against the admitted ARC controller. First touch is
    /// eager so lazy CUDA modules/workspaces initialize before any later capture;
    /// outer step boundary drains when `first_touch_pending` is set, matching Hy4-flash.
    ///
    /// # Safety
    /// The enclosing target owner pins all captured buffers until its graph
    /// owner drains and drops. Work enqueues only rank-local operations on the
    /// same stream, with identical pointer identity and scalar geometry for
    /// a given key. No host state or externally visible commit during capture.
    pub unsafe fn run(&self, key: Key, mut work: impl FnMut() -> Result<()>) -> Result<()> {
        if !capture_cycle(self.cycle.get()) || !self.bank.borrow().cache_attached() {
            return work();
        }
        self.limits.validate(key)?;
        let stream = &self.stream;
        if self.eager.borrow().contains(&key) {
            return self.eager(work);
        }
        if self.touched.borrow_mut().insert(key) {
            self.first_touch_pending.set(true);
            return work();
        }
        let cached = self.bank.borrow_mut().cached_launch(&key).map(|g| g.raw);
        if let Some(raw) = cached {
            // SAFETY: caller retains persistent operand identity and stream.
            return stream.device.run(|| unsafe {
                decode_graph::launch(
                    stream.device.library,
                    raw,
                    stream.raw,
                    self.bank.borrow().launch_tally(),
                )
            });
        }
        let Some(mut ticket) = self.bank.borrow_mut().cache_ticket(&key, false, None) else {
            return work();
        };
        stream.device.run(|| {
            let lib = stream.device.library;
            // SAFETY: the caller guarantees a rank-local ordered section.
            if let Err(error) = unsafe { decode_graph::begin_capture(lib, stream.raw, &ticket) } {
                if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                    tracing::warn!(%error, ?key, "ERNIE capture unavailable; running eagerly");
                }
                return work();
            }
            let result = work();
            // SAFETY: this scope owns the capture on the retained stream.
            let captured = unsafe { decode_graph::end_capture(lib, stream.raw, &mut ticket) };
            if let Err(error) = result {
                self.bank
                    .borrow_mut()
                    .cache_ticket_failed(ticket, captured.as_ref().err().unwrap_or(&error));
                if let Ok((raw, ..)) = captured {
                    // SAFETY: failed capture was never launched.
                    unsafe {
                        let _ = lib.cuda_graph_exec_destroy(raw);
                    }
                }
                return Err(error);
            }
            let (raw, nodes, width, spans_devices, inspection_error) = match captured {
                Ok(topology) => topology,
                Err(error) => {
                    if self.bank.borrow_mut().cache_ticket_failed(ticket, &error) {
                        tracing::warn!(%error, ?key, "ERNIE graph instantiate unavailable; running eagerly");
                    }
                    return work();
                }
            };
            // SAFETY: containing target keeps captured allocations alive.
            let graph = unsafe { GraphOwner::new(lib, stream.device.id, raw, ())? };
            if !retain(nodes, !spans_devices && inspection_error.is_none()) {
                self.eager.borrow_mut().insert(key);
                drop(graph);
                drop(ticket);
                return work();
            }
            self.bank
                .borrow()
                .census_capture_key("target_section", self.rank as i32, None, &key, raw);
            self.bank
                .borrow_mut()
                .cache_commit(key, graph, ticket, nodes as u64, width, spans_devices);
            // SAFETY: the graph was admitted and retained with its live operands.
            unsafe {
                decode_graph::launch(
                    lib,
                    raw,
                    stream.raw,
                    self.bank.borrow().launch_tally(),
                )
            }
        })
    }

    pub unsafe fn draft_run(
        &self,
        layer: usize,
        members: usize,
        section: Section,
        prev_ffn: bool,
        work: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        debug_assert!(section.is_draft());
        unsafe { self.run(Key::new(layer, members, section, prev_ffn), work) }
    }

    /// One target section and the work that ends it: the resident expert
    /// dispatch and local landing, or the TP1 head. Unless the section is
    /// [`Section::live`] under live buckets, this is the padded ladder's
    /// single bucket graph with both parts captured at bucket rows, exactly
    /// as before live rows; that includes [`Section::Tail`] and its TP1 head
    /// in every mode. A live section runs its frontend through `live_section`
    /// (live twins in a bucket graph); its `tail` has no live counterpart and
    /// runs eagerly after it at the actual rows.
    ///
    /// # Safety
    /// As [`Self::run`], for the section and its tail.
    pub(super) unsafe fn run_then(
        &self,
        key: Key,
        actual_rows: usize,
        live_section: impl FnOnce(&mut dyn FnMut(usize) -> Result<()>) -> Result<()>,
        mut section: impl FnMut(usize) -> Result<()>,
        mut tail: impl FnMut(usize) -> Result<()>,
    ) -> Result<()> {
        if !self.live_active() || !key.section.live() {
            return unsafe { self.run(key, || { section(key.rows)?; tail(key.rows) }) };
        }
        ensure!((1..=key.rows).contains(&actual_rows), "ERNIE live section rows");
        live_section(&mut section)?;
        self.eager(|| tail(actual_rows))
    }

    /// Runs work a decode/verify step keeps outside every graph, counting
    /// it in the device's eager runs like any other eager section.
    fn eager(&self, work: impl FnOnce() -> Result<()>) -> Result<()> {
        if self.active() {
            self.bank.borrow_mut().cache_eager();
        }
        work()
    }

    pub fn drain(&self) -> Result<()> {
        self.stream.drain()?;
        self.bank.borrow_mut().cache_clear_drained();
        Ok(())
    }

    #[cfg(test)]
    pub(super) fn attach_for_test(&self, device: i32, reserve: u64) -> Result<()> {
        self.bank.borrow_mut().attach_device_for_test(
            device,
            reserve,
            Site {
                name: "ernie55_flash.target_section",
                cycle: Cycle::Other,
                preference: Preference::Adaptive,
                bootstrap: 2 << 20,
                basis: Basis::Bytes,
                spans_devices: spans(),
            },
        )
    }
}

fn retain(nodes: usize, local_and_inspected: bool) -> bool {
    local_and_inspected && nodes >= 2
}

impl Drop for TargetGraphs<'_> {
    fn drop(&mut self) {
        decode_graph::fatal_drain(self.drain(), "ERNIE target graph owner teardown");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_site_is_rank_local_and_not_prewarmed() {
        decode_graph::sites::testing::assert_classified("ernie55_flash", SITES);
        assert!(!decode_graph::sites::testing::assert_off_transitions(
            SITES,
            "ernie55_flash.target_section",
            false
        ));
    }

    #[test]
    fn graph_cycles_geometry_and_retain_are_fail_closed() -> Result<()> {
        for cycle in [Cycle::Decode, Cycle::Verify] {
            assert!(capture_cycle(cycle));
        }
        for cycle in [Cycle::Other, Cycle::Prefill, Cycle::Wave] {
            assert!(!capture_cycle(cycle));
        }
        assert!(!retain(0, true));
        assert!(!retain(1, true));
        assert!(!retain(8, false));
        assert!(retain(2, true));

        let k = Key::new(4, 8, Section::HcaLocal, false);
        let limits = Limits { layers: 5, rows: 64, slots: 1 };
        limits.validate(k)?;
        for invalid in [
            Key::new(5, 8, Section::HcaLocal, false),
            Key::new(4, 65, Section::HcaLocal, false),
            Key::new(4, 0, Section::HcaLocal, false),
            Key::new(3, 1, Section::DraftAttend, false),
            Key::new(7, 1, Section::DraftSelect, false),
            Key::new(1, 1, Section::DraftOne, false),
            Key::new(0, 17, Section::DraftOne, false),
        ] {
            assert!(limits.validate(invalid).is_err(), "{invalid:?}");
        }
        // Draft buckets allow up to MEMBERS even when target decode head_rows < 16.
        let small = Limits { layers: 5, rows: 8, slots: 1 };
        small.validate(Key::new(0, 16, Section::DraftOne, true))?;
        small.validate(Key::new(2, 16, Section::DraftRoute, false))?;
        small.validate(Key::new(6, 16, Section::DraftSelect, false))?;
        Ok(())
    }

    #[test]
    fn row_bucketing_collapses_key_space_and_respects_all_projection_thresholds() -> Result<()> {
        assert_eq!(validate_target_buckets(64, &[], true)?, vec![1, 4, 8, 16, 32, 64]);
        assert_eq!(
            validate_target_buckets(64, &[8, 16, 32, 48], true)?,
            vec![1, 4, 8, 16, 32, 48, 64]
        );
        assert_eq!(validate_target_buckets(32, &[8, 16, 32, 48], false)?, vec![1, 4, 8, 16, 32]);
        let b = validate_target_buckets(64, &[], true)?;
        for (actual, expect) in [(1, 1), (2, 4), (4, 4), (5, 8), (8, 8), (9, 16), (16, 16), (17, 32), (32, 32), (33, 64), (64, 64)] {
            assert_eq!(bucket_rows(actual, &b), expect);
        }
        assert_eq!(dspark_row_buckets(&[])?, vec![1, 2, 4, 8, 16]);
        assert_eq!(dspark_row_buckets(&[8, 16, 32, 48])?, vec![1, 2, 4, 6, 8, 16]);
        assert_eq!(dspark_row_buckets(&[16, 32, 64])?, vec![1, 2, 4, 8, 9, 16]);
        // Key space check derived from the real ERNIE 5.5 Flash config & Section limits:
        // enumerate every valid TP1 K8 key across target buckets + dSpark buckets and verify
        // bucketing shrinks the 64-row unbucketed key space by >10x.
        let cfg = cuteafd_loader::families::ernie55_flash::Ernie55FlashConfig::from_hf(
            &serde_json::from_str(include_str!(
                "../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"
            ))?,
        )?;
        let limits = Limits { layers: cfg.layers, rows: 64, slots: 1 };
        let spark_layers = 3usize;
        let mut per_bucket = 0usize;
        let mut bucketed_keys = HashSet::new();
        for &rows in &b {
            let mut count = 0usize;
            for layer in 0..cfg.layers {
                let is_spark = layer >= cfg.first_dense && layer < cfg.first_dense + spark_layers;
                if cfg.mla_owner(layer, 1).is_some() {
                    let pre = Key::new(layer, rows, Section::MlaPre, layer > 0);
                    let post = Key::new(
                        layer,
                        rows,
                        if is_spark { Section::MlaPostSpark } else { Section::MlaPostLocal },
                        false,
                    );
                    limits.validate(pre)?;
                    limits.validate(post)?;
                    bucketed_keys.insert(pre);
                    bucketed_keys.insert(post);
                    count += 2;
                } else {
                    let sec = Key::new(
                        layer,
                        rows,
                        if is_spark { Section::HcaSpark } else { Section::HcaLocal },
                        layer > 0,
                    );
                    limits.validate(sec)?;
                    bucketed_keys.insert(sec);
                    count += 1;
                }
                if is_spark {
                    let land = Key::new(layer, rows, Section::FfnLand, false);
                    limits.validate(land)?;
                    bucketed_keys.insert(land);
                    count += 1;
                }
            }
            let tail = Key::new(cfg.layers - 1, rows, Section::Tail, true);
            limits.validate(tail)?;
            bucketed_keys.insert(tail);
            count += 1;
            per_bucket = count;
        }
        let draft_buckets = dspark_row_buckets(&[])?;
        for &m in &draft_buckets {
            let k = Key::new(0, m, Section::DraftOne, false);
            limits.validate(k)?;
            bucketed_keys.insert(k);
        }
        let unbucketed_keys = per_bucket * 64 + MEMBERS;
        assert_eq!(bucketed_keys.len(), per_bucket * b.len() + draft_buckets.len());
        assert!(
            bucketed_keys.len() * 10 < unbucketed_keys,
            "expected >10x key reduction: bucketed={} vs unbucketed={unbucketed_keys}",
            bucketed_keys.len(),
        );
        Ok(())
    }

    /// The decode keys an RTX expert prefix runs, from the executor's own walk
    /// (`unit_graph_keys`). Every layer keeps one attention section of its own
    /// placement; the deferred FFN bit and the dSpark-tap landings follow the
    /// placement.
    #[test]
    fn decode_keys_follow_the_executor_walk() -> Result<()> {
        use super::super::executor::spark::{SparkExecutor, unit_ffns};
        let cfg = cuteafd_loader::families::ernie55_flash::Ernie55FlashConfig::from_hf(
            &serde_json::from_str(include_str!(
                "../../../../cuteafd-loader/src/families/ernie55_flash/fixtures/config.json"
            ))?,
        )?;
        let limits = Limits { layers: cfg.layers, rows: 64, slots: 1 };
        let routed = cfg.routed_layers();
        let taps = 40..=42usize;
        let count_of = |keys: &[Key], sections: &[Section]| keys.iter().filter(|k| sections.contains(&k.section)).count();
        for deferred in [true, false] {
            for count in [0, 9, 18, 30, 41] {
                let local = &routed[..count];
                let keys = SparkExecutor::unit_graph_keys(&cfg, |layer| local.contains(&layer), true, deferred, 8);
                for &key in &keys { limits.validate(key)?; }
                assert_eq!(keys.iter().collect::<HashSet<_>>().len(), keys.len(), "a key runs once per step");
                // One attention section per layer, of the layer's own placement.
                for layer in 0..cfg.layers {
                    let spark = layer >= cfg.first_dense && !local.contains(&layer);
                    let own: Vec<_> = keys.iter().filter(|k| k.layer == layer && k.section != Section::FfnLand
                        && k.section != Section::Tail).map(|k| k.section).collect();
                    let expected = match (cfg.mla_owner(layer, 1).is_some(), deferred, spark) {
                        (true, _, false) => vec![Section::MlaPre, Section::MlaPostLocal],
                        (true, _, true) => vec![Section::MlaPre, Section::MlaPostSpark],
                        (false, true, false) => vec![Section::HcaLocal],
                        (false, true, true) => vec![Section::HcaSpark],
                        (false, false, false) => vec![Section::HcaPre, Section::HcaPostLocal],
                        (false, false, true) => vec![Section::HcaPre, Section::HcaPostSpark],
                    };
                    assert_eq!(own, expected, "layer {layer} count {count}");
                }
                let spark_sections = [Section::MlaPostSpark, Section::HcaSpark, Section::HcaPostSpark];
                let local_sections = [Section::MlaPostLocal, Section::HcaLocal, Section::HcaPostLocal];
                assert_eq!(count_of(&keys, &spark_sections), routed.len() - count);
                assert_eq!(count_of(&keys, &local_sections), cfg.first_dense + count);
                // Landings: exactly the taps whose FFN went to a Spark.
                let lands: Vec<_> = keys.iter().filter(|k| k.section == Section::FfnLand).map(|k| k.layer).collect();
                let remote_taps: Vec<_> = taps.clone().filter(|tap| !local.contains(tap)).collect();
                assert_eq!(lands, remote_taps, "count {count}");
                // The deferred FFN bit: set after a Spark (or dense) layer unless a tap landed it.
                let (walk, tail) = unit_ffns(cfg.layers, cfg.first_dense, |layer| local.contains(&layer), true);
                for layer in 1..cfg.layers {
                    let before = layer - 1;
                    let pending = (before < cfg.first_dense || !local.contains(&before)) && !taps.contains(&before);
                    assert_eq!(walk[layer].prev.is_some(), pending, "layer {layer} count {count}");
                }
                // The last layer is a tap: the tail never finishes a deferred FFN.
                assert!(tail.is_none() && keys.last() == Some(&Key::new(0, 8, Section::Tail, false)));
            }
        }
        // No draft, no tap landings.
        assert!(SparkExecutor::unit_graph_keys(&cfg, |l| routed[..18].contains(&l), false, true, 8)
            .iter().all(|k| k.section != Section::FfnLand));
        Ok(())
    }

    #[test]
    fn graph_key_distinguishes_sections_layers_rows_and_prev_ffn() {
        let k = Key::new(5, 8, Section::HcaLocal, false);
        let variants = [
            Key::new(6, 8, Section::HcaLocal, false),
            Key::new(5, 16, Section::HcaLocal, false),
            Key::new(5, 8, Section::HcaSpark, false),
            Key::new(5, 8, Section::HcaLocal, true),
        ];
        assert!(variants.into_iter().all(|other| other != k));
        assert_eq!(HashSet::<Key>::from_iter(variants.into_iter().chain([k])).len(), 5);
    }

    /// The CPU fake DSO's event trace of one key over its first-touch,
    /// capture and post-capture steps. `C` is a section operation, `J` a
    /// tail operation, `G` the end of a capture. `dev` is the pre-live form:
    /// one `run` whose closure enqueues the section and then its tail.
    #[test]
    fn run_then_keeps_dev_capture_unless_live_and_runs_live_tails_at_actual_rows() -> Result<()> {
        use crate::shared::memory::{Tag, device::Allocation};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };
        let stream = Rc::new(Stream::new(device)?);
        let plane = Allocation::new(device, 64, Tag::workspace("test/ernie-run-then"))?;
        let other = Allocation::new(device, 64, Tag::workspace("test/ernie-run-then"))?;
        let key = Key::new(3, 8, Section::MlaPostLocal, false);
        let actual = 5;
        #[derive(Clone, Copy, PartialEq)]
        enum Form { Dev, Off, Live }
        let trace = |form: Form| -> Result<(Vec<String>, Vec<(char, usize)>)> {
            let graphs = TargetGraphs::new(stream.clone(), 0, 43, 64, 1, TARGET_BASE_BUCKETS.to_vec())?;
            if form == Form::Live {
                graphs.configure_live_buckets(vec![1, 4, 8, 16, 32, 48, 64])?;
            }
            graphs.attach_for_test(-5502, 64 << 20)?;
            graphs.cycle(Cycle::Decode);
            let rows = RefCell::new(Vec::new());
            let section = |n: usize| -> Result<()> {
                rows.borrow_mut().push(('C', n));
                // SAFETY: fake-DSO host allocations outlive the drained stream.
                unsafe { library.copy_d2d_async(plane.buffer, other.buffer, 16, stream.raw) }
            };
            let tail = |n: usize| -> Result<()> {
                rows.borrow_mut().push(('J', n));
                let mut host = [0u8; 16];
                // SAFETY: as above; the fixture copies immediately.
                unsafe { library.copy_d2h_async(&mut host, plane.buffer, stream.raw) }
            };
            let mut steps = Vec::new();
            for _ in 0..3 {
                let before = fixture.events()?.len();
                // SAFETY: rank-local ordered fixture section with retained operands.
                unsafe {
                    match form {
                        Form::Dev => graphs.run(key, || { section(key.rows)?; tail(key.rows) })?,
                        _ => graphs.run_then(key, actual, |live| graphs.run(key, || live(key.rows)),
                            section, tail)?,
                    }
                }
                steps.push(fixture.events()?[before..].chars().filter(|c| "CJG".contains(*c)).collect());
            }
            graphs.drain()?;
            Ok((steps, rows.into_inner()))
        };
        let (dev, dev_rows) = trace(Form::Dev)?;
        assert!(dev[1].contains('G') && dev[1].find('J') < dev[1].find('G'), "dev captures the tail: {dev:?}");
        // Unset, auto and off: the same launches, captures and rows as dev.
        assert_eq!(trace(Form::Off)?, (dev.clone(), dev_rows.clone()));
        assert!(dev_rows.iter().all(|&(_, n)| n == key.rows));
        // Live: the tail never enters a capture and covers only actual rows.
        let (live, live_rows) = trace(Form::Live)?;
        assert!(live[1].contains('G') && !live[1][..live[1].find('G').unwrap()].contains('J'), "{live:?}");
        assert!(live.iter().all(|step| step.ends_with('J') && step.matches('J').count() == 1), "{live:?}");
        assert!(live_rows.iter().all(|&(op, n)| n == if op == 'J' { actual } else { key.rows }));
        Ok(())
    }

    /// One decode step's sections on the CPU fake DSO, as the executor runs
    /// them (`run_target_section`, `run_section_then`, `draft_run`), with the
    /// executor's step boundary: live buckets run off's work step for step and
    /// at steady state replay a captured graph for every section that is not
    /// [`Section::live`], its tail and the dSpark draft included. Only a live
    /// section's tail stays eager, and the device counts each such run.
    #[test]
    fn live_buckets_replay_every_non_live_section_and_count_eager_tails() -> Result<()> {
        use crate::shared::memory::{Tag, device::Allocation};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        // ERNIE keeps only graphs of two or more nodes (`retain`).
        fixture.configure_capture_nodes(&library, 2)?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };
        let stream = Rc::new(Stream::new(device)?);
        let plane = Allocation::new(device, 64, Tag::workspace("test/ernie-live-replay"))?;
        let other = Allocation::new(device, 64, Tag::workspace("test/ernie-live-replay"))?;
        let actual = 5;
        const STEPS: usize = 8;
        // (key, ends with a tail): the max card's HCA and MLA layers, a TP1
        // local MLA layer, the terminal tail with its TP1 head (as
        // `finish_tail_tp1`) and a draft section.
        let step: [(Key, bool); 8] = [
            (Key::new(0, 8, Section::HcaProduce, false), false),
            (Key::new(0, 8, Section::HcaFinish, false), false),
            (Key::new(0, 8, Section::HcaPostAndRoute, false), true),
            (Key::new(7, 8, Section::MlaPre, true), false),
            (Key::new(7, 8, Section::MlaPost, false), false),
            (Key::new(14, 8, Section::MlaPostLocal, false), true),
            (Key::new(0, 8, Section::Tail, true), true),
            (Key::new(0, 4, Section::DraftOne, false), false),
        ];
        type Row = (Section, char, usize);
        let trace = |live: bool, id: i32| -> Result<(Vec<String>, Vec<Vec<Row>>, u64)> {
            let graphs = TargetGraphs::new(stream.clone(), 0, 43, 64, 1, TARGET_BASE_BUCKETS.to_vec())?;
            if live {
                graphs.configure_live_buckets(vec![1, 4, 8, 16, 32, 48, 64])?;
            }
            graphs.attach_for_test(id, 64 << 20)?;
            graphs.cycle(Cycle::Decode);
            let rows = RefCell::new(Vec::new());
            let (mut steps, mut step_rows) = (Vec::new(), Vec::new());
            for _ in 0..STEPS {
                let before = fixture.events()?.len();
                for &(key, ends) in &step {
                    let section = |n: usize| -> Result<()> {
                        rows.borrow_mut().push((key.section, 'C', n));
                        // SAFETY: fake-DSO host allocations outlive the drained stream.
                        unsafe { library.copy_d2d_async(plane.buffer, other.buffer, 16, stream.raw) }
                    };
                    let tail = |n: usize| -> Result<()> {
                        rows.borrow_mut().push((key.section, 'J', n));
                        let mut host = [0u8; 16];
                        // SAFETY: as above; the fixture copies immediately.
                        unsafe { library.copy_d2h_async(&mut host, plane.buffer, stream.raw) }
                    };
                    // SAFETY: rank-local ordered fixture sections with retained operands.
                    unsafe {
                        if key.section.is_draft() {
                            graphs.draft_run(key.layer, key.rows, key.section, key.prev_ffn, || section(key.rows))?;
                        } else if ends {
                            graphs.run_then(key, actual, |live| graphs.run(key, || live(key.rows)), section, tail)?;
                        } else {
                            graphs.run(key, || section(key.rows))?;
                        }
                    }
                }
                steps.push(fixture.events()?[before..].chars().filter(|c| "CJG".contains(*c)).collect());
                step_rows.push(rows.take());
                // The executor's step boundary (`backend.rs`): settle captures, then first touch.
                graphs.tick();
                stream.drain()?;
                graphs.observed();
            }
            graphs.drain()?;
            let eager = device::snapshots().into_iter().find(|row| row.device == id)
                .and_then(|row| row.cycles.get(&Cycle::Decode).map(|c| c.eager_runs)).unwrap_or(0);
            Ok((steps, step_rows, eager))
        };
        let (off, off_rows, off_eager) = trace(false, -5503)?;
        let (live, live_rows, live_eager) = trace(true, -5504)?;
        // Off: every section and tail at bucket rows (draft members at 4), and
        // from some step on nothing runs outside its replayed graph.
        assert!(off_rows.iter().flatten().all(|&(section, _, n)| n == if section.is_draft() { 4 } else { 8 }));
        // (The fake DSO replays a graph's copies, so its trace shows captures,
        // `G`; a closure that runs is the work outside a replay.)
        assert!(off.iter().any(|step| step.contains('G')) && off_rows[STEPS - 2..].iter().all(Vec::is_empty), "{off_rows:?}");
        // Live runs off's work step for step, except the live section's tail:
        // it leaves that section's graph and runs at actual rows on every step.
        let live_tail = (Section::MlaPostLocal, 'J', actual);
        for (step, (live_step, off_step)) in live_rows.iter().zip(&off_rows).enumerate() {
            assert_eq!(live_step.iter().filter(|&&row| row == live_tail).count(), 1, "step {step}: {live_step:?}");
            let strip = |rows: &[Row]| -> Vec<Row> {
                rows.iter().copied().filter(|&(section, op, _)| !(section == Section::MlaPostLocal && op == 'J')).collect()
            };
            assert_eq!(strip(live_step), strip(off_step), "step {step}");
        }
        assert_eq!(live.iter().map(|step| step.matches('G').count()).sum::<usize>(),
            off.iter().map(|step| step.matches('G').count()).sum::<usize>(), "the same captures");
        assert!(live_rows[STEPS - 2..].iter().all(|step| step[..] == [live_tail]), "{live_rows:?}");
        // The TP1 head (Tail's tail) is captured at bucket rows in both modes.
        let head = |rows: &[Vec<Row>]| -> Vec<Row> {
            rows.iter().flatten().copied().filter(|&(section, op, _)| section == Section::Tail && op == 'J').collect()
        };
        assert!(!head(&live_rows).is_empty() && head(&live_rows) == head(&off_rows)
            && head(&live_rows).iter().all(|&(_, _, n)| n == 8), "{live_rows:?}");
        // The device counts each of those eager runs, and nothing else differs.
        assert_eq!((off_eager, live_eager), (0, STEPS as u64));
        Ok(())
    }

    #[test]
    fn first_touch_does_not_stall_later_unseen_keys_before_boundary() -> Result<()> {
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = crate::shared::memory::device::Device { library: &library, id: 0 };
        let stream = Rc::new(Stream::new(device)?);
        let graphs = TargetGraphs::new(stream, 0, 43, 64, 1, vec![1, 4, 8, 16, 32, 64])?;
        graphs.attach_for_test(-5501, 64 << 20)?;
        graphs.cycle(Cycle::Verify);
        // Simulate layer 0 touching & marking first_touch_pending: subsequent
        // unseen keys in the same verify step still mark touched independently
        // rather than stalling behind a shared FirstTouchGate flag, and are NOT
        // stuck eager when a pre-existing key already failed first touch.
        let mut ran = 0usize;
        for layer in 0..43 {
            let key = Key::new(layer, 8, Section::HcaLocal, layer > 1);
            unsafe {
                graphs.run(key, || {
                    ran += 1;
                    Ok(())
                })?;
            }
        }
        assert_eq!(ran, 43);
        assert!(graphs.first_touch_pending());
        assert_eq!(graphs.touched.borrow().len(), 43);
        assert!(graphs.eager.borrow().is_empty());
        // Outer boundary clears first_touch_pending and subsequent unseen keys
        // in other sections remain independently tracked.
        graphs.observed();
        assert!(!graphs.first_touch_pending());
        unsafe {
            graphs.run(Key::new(0, 8, Section::DraftOne, false), || {
                ran += 1;
                Ok(())
            })?;
        }
        assert_eq!(ran, 44);
        assert!(graphs.first_touch_pending());
        graphs.drain()?;
        Ok(())
    }
}
