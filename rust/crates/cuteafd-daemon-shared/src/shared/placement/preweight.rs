//! Live pre-weight Spark baseline for any family.
//!
//! Every Spark worker answers a bootstrap rendezvous with its allocatable
//! memory after its CUDA context binds and before expert weights load. Each
//! sample carries the worker's session, which the later `WorkerSelection`
//! binds, so a restarted or swapped worker is refused at load. There is no
//! forecast or inventory fallback: without a live sample there is no budget.
use anyhow::{ensure, Context, Result};
use cuteafd_core::NodeRole;
use cuteafd_loader_placement::{placement::planner::Baseline, placement::planner::Budget, placement::planner::Device, placement::planner::Domain, placement::planner::Location, placement::planner::Phase};
use cuteafd_transport::worker_selection::{PreweightMemorySample, PreweightSamplePhase};
use std::sync::OnceLock;
use std::time::Duration;

/// The raw readings of a sample taken after a worker's retained media owners started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PostMedia {
    pub physical_bytes: u64,
    /// Allocatable free after the CUDA context bound, before media encoders.
    pub pre_media_free: u64,
    /// Allocatable free after media encoders started.
    pub post_media_free: u64,
    /// The media reservation the worker reported.
    pub media_reserved_bytes: u64,
}

/// A family's retained media owner on one physical Spark rank. `reconcile` maps that
/// rank's post-media sample to the `Phase::Load` free baseline the family's
/// recipe expects (its recipe charges the media owners itself).
#[derive(Clone, Copy)]
pub struct MediaOwner<'a> {
    pub rank: usize,
    /// Exact `Phase::Load`-live planned Spark vision bytes (`weights + scratch + SM121 BLAS +
    /// SM121 driver page tables`), published for two-interval qualification reconciliation.
    pub planned_vision_bytes: Option<u64>,
    /// Exact native vision ledger (`weights + scratch`) minimum reservation.
    pub planned_native_ledger_bytes: Option<u64>,
    /// Exact SM121 cuBLAS allowance on this media rank.
    pub planned_blas_bytes: Option<u64>,
    /// Exact SM121 driver page tables allowance on this media rank.
    pub planned_vision_driver_page_tables_bytes: Option<u64>,
    pub reconcile: &'a dyn Fn(PostMedia) -> Result<u64>,
}

/// Planned SM121 Spark sidecar owner(s) on one physical Spark rank.
///
/// Unlike a family's [`MediaOwner`] (whose vision/audio tower is also charged inside the
/// family's own `Recipe`), Spark sidecars are loaded into `expertd-native` before
/// `PreweightMemorySample` is taken and are NOT charged by any primary family's `Recipe`.
/// Reconciling a `PostMediaPreweight` sample on a sidecar rank therefore NEVER adds
/// `planned_total_bytes` back into `admitted_free_bytes`:
/// - Sidecar-only expert rank: `admitted_free = min(pre_media_free - planned_total_bytes, post_media_free)`
/// - Vision/audio + sidecar rank: `admitted_free = min(pre_media_free - planned_total_bytes, post_media_free + M_vision)`
///
/// This reserves unmaterialized lazy cuBLAS / RPC queue bytes without double-deducting
/// already-resident sidecar allocations or exceeding live `post_media_free`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SidecarPreweightOwner {
    pub rank: usize,
    /// Total admitted SM121 sidecar bytes on this rank (native ledger + SM121 page tables +
    /// cuBLAS allowances + measured RPC/queue buffers).
    pub planned_total_bytes: u64,
    /// Minimum native CUDA reservation reported in `media_reserved_bytes` by `start_sidecars()`.
    pub planned_native_ledger_bytes: u64,
    /// SM121 cuBLAS allowance charged to sidecars on this rank (`0` when no BLAS sidecar is present).
    pub planned_blas_bytes: u64,
    /// Optional human-readable sidecar labels (e.g. `["qwen3-asr"]`) for diagnostics.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sidecar_names: Vec<String>,
}

impl SidecarPreweightOwner {
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.rank < 8,
            "Spark sidecar pre-weight owner rank {} exceeds max 8 Spark ranks",
            self.rank
        );
        ensure!(
            self.planned_native_ledger_bytes > 0,
            "spark{} sidecar pre-weight owner must declare nonzero planned_native_ledger_bytes",
            self.rank
        );
        let min_total = self
            .planned_native_ledger_bytes
            .checked_add(self.planned_blas_bytes)
            .with_context(|| format!("spark{} sidecar pre-weight owner byte overflow", self.rank))?;
        ensure!(
            self.planned_total_bytes >= min_total,
            "spark{} sidecar planned_total_bytes ({}) is smaller than native ledger ({}) + BLAS ({})",
            self.rank,
            self.planned_total_bytes,
            self.planned_native_ledger_bytes,
            self.planned_blas_bytes
        );
        Ok(())
    }
}

/// Unified pre-weight retained owner on one physical Spark rank: vision/audio media,
/// sidecar(s) without a vision/audio encoder, or both co-hosted on the same rank.
pub enum PreweightOwner<'a> {
    Media(MediaOwner<'a>),
    Sidecar(SidecarPreweightOwner),
    MediaAndSidecar {
        media: MediaOwner<'a>,
        sidecar: SidecarPreweightOwner,
    },
}

impl PreweightOwner<'_> {
    pub fn rank(&self) -> usize {
        match self {
            Self::Media(media) => media.rank,
            Self::Sidecar(sidecar) => sidecar.rank,
            Self::MediaAndSidecar { media, .. } => media.rank,
        }
    }
}

static SIDECAR_PREWEIGHT_OWNERS: OnceLock<Vec<SidecarPreweightOwner>> = OnceLock::new();

fn canonicalize_sidecar_owners(owners: &[SidecarPreweightOwner]) -> Result<Vec<SidecarPreweightOwner>> {
    let mut seen = std::collections::BTreeSet::new();
    let mut normalized = Vec::with_capacity(owners.len());
    for owner in owners {
        owner.validate()?;
        ensure!(
            seen.insert(owner.rank),
            "duplicate Spark sidecar pre-weight owner for rank {}",
            owner.rank
        );
        normalized.push(owner.clone());
    }
    normalized.sort_by_key(|owner| owner.rank);
    Ok(normalized)
}

fn install_sidecar_preweight_owners_into(
    cell: &OnceLock<Vec<SidecarPreweightOwner>>,
    owners: &[SidecarPreweightOwner],
) -> Result<()> {
    let normalized = canonicalize_sidecar_owners(owners)?;
    if let Some(current) = cell.get() {
        ensure!(
            *current == normalized,
            "Spark sidecar pre-weight owners already installed with different plan"
        );
        return Ok(());
    }
    match cell.set(normalized) {
        Ok(()) => Ok(()),
        Err(requested) => {
            let current = cell.get().expect("Spark sidecar pre-weight owners installed");
            ensure!(
                *current == requested,
                "Spark sidecar pre-weight owners already installed with different plan"
            );
            Ok(())
        }
    }
}

/// Install planned per-rank Spark sidecar pre-weight owners once at coordinator startup so
/// every pre-weight family (including callers such as `Qwen4 FITQ 2` that pass empty vision
/// `media: &[]`) reconciles `PostMediaPreweight` samples on sidecar-bearing ranks cleanly.
pub fn install_sidecar_preweight_owners(owners: &[SidecarPreweightOwner]) -> Result<()> {
    install_sidecar_preweight_owners_into(&SIDECAR_PREWEIGHT_OWNERS, owners)
}

/// Installed sidecar pre-weight owner for physical Spark `rank`, if any.
pub fn sidecar_preweight_owner_for_rank(rank: usize) -> Option<SidecarPreweightOwner> {
    SIDECAR_PREWEIGHT_OWNERS
        .get()
        .and_then(|owners| owners.iter().find(|owner| owner.rank == rank).cloned())
}

fn installed_sidecar_preweight_owners() -> &'static [SidecarPreweightOwner] {
    SIDECAR_PREWEIGHT_OWNERS.get().map_or(&[], Vec::as_slice)
}

/// Session-bound per-rank pre-weight witness published into `memory_reconciliation_provenance`
/// so the shared two-interval qualification checker joins the exact pre-media -> post-media
/// interval and the post-media worker baseline -> ready interval without private receipts.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct PreweightRankWitness {
    pub rank: usize,
    pub session_id: u64,
    pub arch: String,
    pub physical_bytes: u64,
    pub logical_bytes: u64,
    pub reserve_bytes: u64,
    pub phase: String,
    pub admitted_free_bytes: u64,
    pub sampled_free_bytes: u64,
    pub pre_media_free_bytes: Option<u64>,
    pub media_reserved_bytes: u64,
    pub planned_vision_bytes: Option<u64>,
    pub planned_native_ledger_bytes: Option<u64>,
    pub planned_blas_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planned_vision_driver_page_tables_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planned_sidecar_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planned_sidecar_native_ledger_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub planned_sidecar_blas_bytes: Option<u64>,
    pub source: String,
}

/// Single-interval reconciliation report for a `--sidecar-only` Spark worker (`experts == false &&
/// engram == false`), validated directly from its `PostMediaPreweight` sample without `WorkerSelection`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SidecarOnlyReconcileReport {
    pub witness: PreweightRankWitness,
    /// Observed Interval 1 UMA drop (`pre_media_free - post_media_free`).
    pub interval1_consumed_bytes: i128,
    /// Remaining allocatable headroom after planned sidecar owners:
    /// `min(pre_media_free - planned_total_bytes, post_media_free)`.
    pub remaining_free_bytes: u64,
    /// Worker-reported unaccounted ledger bytes (guaranteed `0` on `Ok`).
    pub other_bytes: u64,
}

fn reconcile_sidecar_only_rank(
    rank: usize,
    sample: &PreweightMemorySample,
    sidecar: &SidecarPreweightOwner,
) -> Result<(u64, u64)> {
    sidecar.validate()?;
    let pre_media_free = sample
        .pre_media_free_bytes
        .with_context(|| format!("spark{rank} post-media sample lacks its pre-media reading"))?;
    ensure!(
        sample.physical_bytes > 0
            && pre_media_free > 0
            && pre_media_free < sample.physical_bytes
            && sample.free_bytes > 0
            && sample.free_bytes < sample.physical_bytes,
        "spark{rank} post-sidecar sample bounds invalid (pre_media={pre_media_free}, post_media={}, physical={})",
        sample.free_bytes,
        sample.physical_bytes
    );
    ensure!(
        sample.media_reserved_bytes >= sidecar.planned_native_ledger_bytes
            && sample.media_reserved_bytes <= sidecar.planned_total_bytes,
        "spark{rank} post-sidecar media_reserved_bytes ({} B) outside planned sidecar envelope [{} B, {} B]",
        sample.media_reserved_bytes,
        sidecar.planned_native_ledger_bytes,
        sidecar.planned_total_bytes
    );
    let pre_after_sidecar = pre_media_free
        .checked_sub(sidecar.planned_total_bytes)
        .with_context(|| {
            format!(
                "spark{rank} pre-media headroom ({pre_media_free} B) cannot fit planned sidecar owners ({} B)",
                sidecar.planned_total_bytes
            )
        })?;
    ensure!(
        pre_after_sidecar > 0,
        "spark{rank} pre-media headroom ({pre_media_free} B) leaves zero memory after planned sidecar owners ({} B)",
        sidecar.planned_total_bytes
    );
    let admitted_free = pre_after_sidecar.min(sample.free_bytes);
    Ok((pre_media_free, admitted_free))
}

/// Reconcile one `--sidecar-only` Spark worker's [`PreweightMemorySample`] over its single
/// startup interval (`pre_media_free -> post_media_free`) without requiring `WorkerSelection`.
///
/// Fails closed on non-`sm_121` arch, non-`PostMediaPreweight` phase, missing `pre_media_free`,
/// nonzero `other_bytes`, non-positive `bound_bytes`, out-of-envelope `media_reserved_bytes`, or
/// observed drop `pre_media_free - post_media_free` outside
/// `[media_reserved_bytes - bound_bytes, owner.planned_total_bytes + bound_bytes]`.
pub fn reconcile_sidecar_only_sample(
    sample: &PreweightMemorySample,
    expected_world: usize,
    owner: &SidecarPreweightOwner,
    other_bytes: u64,
    cap: Option<u64>,
    reserve: u64,
    bound_bytes: u64,
) -> Result<SidecarOnlyReconcileReport> {
    owner.validate()?;
    ensure!(
        bound_bytes > 0,
        "sidecar-only reconciliation bound_bytes must be positive (> 0)"
    );
    ensure!(
        other_bytes == 0,
        "spark{} sidecar-only worker carries forbidden nonzero other_bytes ({other_bytes})",
        owner.rank
    );
    sample.validate(owner.rank, expected_world)?;
    let expected_arch = NodeRole::Expert.expected_cuda_arch();
    ensure!(
        sample.arch == expected_arch,
        "spark{} reports {} ({}); Spark sidecar workers must be {expected_arch}",
        owner.rank,
        sample.arch,
        sample.device_name
    );
    ensure!(
        sample.phase == PreweightSamplePhase::PostMediaPreweight,
        "spark{} sidecar-only worker sampled in {:?} (expected PostMediaPreweight)",
        owner.rank,
        sample.phase
    );
    if let Some(cap) = cap {
        ensure!(
            cap > 0 && cap <= sample.physical_bytes,
            "SPARK_MEMORY_CAP ({cap}) exceeds spark{} physical capacity ({})",
            owner.rank,
            sample.physical_bytes
        );
    }
    let (pre_media_free, remaining_free_bytes) = reconcile_sidecar_only_rank(owner.rank, sample, owner)?;
    let occupied = sample
        .physical_bytes
        .checked_sub(remaining_free_bytes)
        .context("sidecar-only remaining free exceeds physical capacity")?;
    let logical_bytes = cap.unwrap_or(sample.physical_bytes);
    ensure!(
        logical_bytes
            .checked_sub(occupied)
            .and_then(|free| free.checked_sub(reserve))
            .is_some(),
        "spark{} sidecar-only usage ({occupied} B) plus reserve ({reserve} B) exceeds logical memory cap ({logical_bytes} B)",
        owner.rank
    );
    let consumed = i128::from(pre_media_free) - i128::from(sample.free_bytes);
    let bound = i128::from(bound_bytes);
    ensure!(
        consumed <= i128::from(owner.planned_total_bytes) + bound,
        "spark{} sidecar-only Interval 1 drop ({consumed} B) exceeds planned sidecar bytes ({} B) + bound ({bound} B), pre={pre_media_free} post={} source={:?}",
        owner.rank,
        owner.planned_total_bytes, sample.free_bytes, sample.source
    );
    ensure!(
        consumed >= i128::from(sample.media_reserved_bytes) - bound,
        "spark{} sidecar-only Interval 1 drop ({consumed} B) falls short of reported media_reserved_bytes ({} B) beyond bound ({bound} B), pre={pre_media_free} post={} source={:?}",
        owner.rank,
        sample.media_reserved_bytes, sample.free_bytes, sample.source
    );
    let witness = PreweightRankWitness {
        rank: owner.rank,
        session_id: sample.session_id,
        arch: sample.arch.clone(),
        physical_bytes: sample.physical_bytes,
        logical_bytes,
        reserve_bytes: reserve,
        phase: "post_media_preweight".into(),
        admitted_free_bytes: remaining_free_bytes,
        sampled_free_bytes: sample.free_bytes,
        pre_media_free_bytes: Some(pre_media_free),
        media_reserved_bytes: sample.media_reserved_bytes,
        planned_vision_bytes: None,
        planned_native_ledger_bytes: None,
        planned_blas_bytes: None,
        planned_vision_driver_page_tables_bytes: None,
        planned_sidecar_bytes: Some(owner.planned_total_bytes),
        planned_sidecar_native_ledger_bytes: Some(owner.planned_native_ledger_bytes),
        planned_sidecar_blas_bytes: Some(owner.planned_blas_bytes),
        source: format!(
            "{} [sidecar-only reconciled pre-media={pre_media_free}, post-media={}, media_reserved={}, sidecar_planned={}]",
            sample.source, sample.free_bytes, sample.media_reserved_bytes, owner.planned_total_bytes
        ),
    };
    Ok(SidecarOnlyReconcileReport {
        witness,
        interval1_consumed_bytes: consumed,
        remaining_free_bytes,
        other_bytes: 0,
    })
}

/// Validated live pre-weight samples of every Spark rank, in peer order.
#[derive(Debug)]
pub struct SparkPreweight {
    samples: Vec<PreweightMemorySample>,
}

impl SparkPreweight {
    /// Probe every peer's bootstrap listener (`IP:port`, rank order).
    pub fn probe(peers: &[String], timeout: Duration) -> Result<Self> {
        ensure!(!peers.is_empty(), "Spark pre-weight baseline needs a live worker per rank; no peers given");
        let addrs = peers.iter().enumerate().map(|(rank, peer)| peer.parse::<std::net::SocketAddr>()
            .with_context(|| format!("spark{rank} peer {peer:?} must be IP:port")))
            .collect::<Result<Vec<_>>>()?;
        Self::from_samples(cuteafd_transport::worker_selection::probe_preweight_memory(&addrs, timeout)?)
    }

    /// Construct a validated pre-weight set from live expert-rank samples (fails closed if empty).
    pub fn from_samples(samples: Vec<PreweightMemorySample>) -> Result<Self> {
        ensure!(!samples.is_empty(), "Spark pre-weight baseline has no live measurement; refusing to budget Sparks");
        let arch = NodeRole::Expert.expected_cuda_arch();
        let world = samples.len();
        let mut sessions = std::collections::BTreeSet::new();
        for (rank, sample) in samples.iter().enumerate() {
            sample.validate(rank, world)?;
            ensure!(sample.arch == arch,
                "spark{rank} reports {} ({}); Spark expert workers must be {arch}", sample.arch, sample.device_name);
            ensure!(sessions.insert(sample.session_id),
                "spark{rank} repeats worker session {:#018x}", sample.session_id);
        }
        Ok(Self { samples })
    }

    /// Explicit empty pre-weight set for a 0-expert-Spark topology (e.g. an RTX-only primary
    /// that attaches `--sidecar-only` Spark ranks reconciled via [`reconcile_sidecar_only_sample`]).
    ///
    /// Unlike [`Self::probe`] / [`Self::from_samples`], which fail closed on empty input, this
    /// constructor explicitly opts into `expert_ranks == 0`.
    pub fn empty_for_zero_expert_ranks() -> Self {
        Self { samples: Vec::new() }
    }

    /// Physical ceilings for enumerating tower candidates before reconciling
    /// their owners. Admission must use the sampled budgets below.
    pub fn physical_bytes(&self) -> Vec<u64> {
        self.samples.iter().map(|sample| sample.physical_bytes).collect()
    }

    /// Worker sessions in rank order, for `WorkerSelection::with_expected_worker_sessions`.
    pub fn sessions(&self) -> Vec<u64> {
        self.samples.iter().map(|sample| sample.session_id).collect()
    }

    /// One `Phase::Load` sampled budget per rank. `cap` is `SPARK_MEMORY_CAP`,
    /// `reserve` the named Spark reserve. Every rank named in `media` (or holding an installed
    /// Spark sidecar pre-weight owner) must carry a `PostMediaPreweight` sample, and every other
    /// rank must carry `PreMediaPreweight`.
    #[cfg(any(test, feature = "test-support"))]
    pub fn budgets(&self, ranks: usize, media: &[MediaOwner<'_>], cap: Option<u64>, reserve: u64)
        -> Result<Vec<Budget>> {
        Ok(self.budgets_with_witness(ranks, media, cap, reserve)?.0)
    }

    /// Strict per-rank `Phase::Load` sampled budget construction, automatically merging any
    /// coordinator-installed [`SidecarPreweightOwner`]s (for ranks `< ranks`) with the family's
    /// vision/audio `media` owners and returning session-bound [`PreweightRankWitness`] records.
    ///
    /// Callers with zero vision/audio encoders (`media: &[]`)
    /// reconcile sidecar-bearing expert ranks cleanly without hitting unexpected-post-media errors.
    /// When `ranks == 0` on [`Self::empty_for_zero_expert_ranks`], returns `(vec![], vec![])`.
    pub fn budgets_with_witness(
        &self,
        ranks: usize,
        media: &[MediaOwner<'_>],
        cap: Option<u64>,
        reserve: u64,
    ) -> Result<(Vec<Budget>, Vec<PreweightRankWitness>)> {
        self.budgets_with_witness_and_sidecars(
            ranks,
            media,
            installed_sidecar_preweight_owners(),
            cap,
            reserve,
        )
    }

    fn budgets_with_witness_and_sidecars(
        &self,
        ranks: usize,
        media: &[MediaOwner<'_>],
        sidecars: &[SidecarPreweightOwner],
        cap: Option<u64>,
        reserve: u64,
    ) -> Result<(Vec<Budget>, Vec<PreweightRankWitness>)> {
        ensure!(
            self.samples.len() == ranks,
            "Spark pre-weight baseline measured {} ranks, plan needs {ranks}",
            self.samples.len()
        );
        let mut seen_media = std::collections::BTreeSet::new();
        for owner in media {
            ensure!(
                owner.rank < ranks,
                "Spark media owner rank {} outside {ranks} measured ranks",
                owner.rank
            );
            ensure!(
                seen_media.insert(owner.rank),
                "duplicate Spark media owner for rank {}",
                owner.rank
            );
        }
        let mut seen_sidecars = std::collections::BTreeSet::new();
        let mut active_sidecars: Vec<SidecarPreweightOwner> = Vec::new();
        for sidecar in sidecars {
            sidecar.validate()?;
            ensure!(
                seen_sidecars.insert(sidecar.rank),
                "duplicate Spark sidecar pre-weight owner for rank {}",
                sidecar.rank
            );
            if sidecar.rank < ranks {
                active_sidecars.push(sidecar.clone());
            }
        }
        let mut unified: Vec<PreweightOwner<'_>> = Vec::with_capacity(media.len() + active_sidecars.len());
        for m in media {
            if let Some(pos) = active_sidecars.iter().position(|sc| sc.rank == m.rank) {
                let sidecar = active_sidecars.remove(pos);
                unified.push(PreweightOwner::MediaAndSidecar { media: *m, sidecar });
            } else {
                unified.push(PreweightOwner::Media(*m));
            }
        }
        for sidecar in active_sidecars {
            unified.push(PreweightOwner::Sidecar(sidecar));
        }
        self.budgets_with_owners(ranks, &unified, cap, reserve)
    }

    /// Strict per-rank `Phase::Load` sampled budget construction using explicit unified
    /// [`PreweightOwner`] declarations (media encoders, sidecar-only owners, or both co-hosted).
    /// Cleanly handles `ranks == 0` when `self.samples.is_empty()` and `owners.is_empty()`.
    pub fn budgets_with_owners(
        &self,
        ranks: usize,
        owners: &[PreweightOwner<'_>],
        cap: Option<u64>,
        reserve: u64,
    ) -> Result<(Vec<Budget>, Vec<PreweightRankWitness>)> {
        ensure!(
            self.samples.len() == ranks,
            "Spark pre-weight baseline measured {} ranks, plan needs {ranks}",
            self.samples.len()
        );
        let mut seen_owners = std::collections::BTreeSet::new();
        for owner in owners {
            if let PreweightOwner::MediaAndSidecar { media, sidecar } = owner {
                ensure!(
                    media.rank == sidecar.rank,
                    "Spark pre-weight owner rank mismatch: media rank {} != sidecar rank {}",
                    media.rank,
                    sidecar.rank
                );
            }
            let rank = owner.rank();
            ensure!(
                rank < ranks,
                "Spark pre-weight owner rank {rank} outside {ranks} measured ranks"
            );
            ensure!(
                seen_owners.insert(rank),
                "duplicate Spark pre-weight owner for rank {rank}"
            );
            match owner {
                PreweightOwner::Sidecar(sidecar)
                | PreweightOwner::MediaAndSidecar { sidecar, .. } => sidecar.validate()?,
                PreweightOwner::Media(_) => {}
            }
        }
        let mut budgets = Vec::with_capacity(ranks);
        let mut witnesses = Vec::with_capacity(ranks);
        for (rank, sample) in self.samples.iter().enumerate() {
            let owner = owners.iter().find(|owner| owner.rank() == rank);
            let (
                free,
                source,
                phase_name,
                planned_vision,
                planned_native,
                planned_blas,
                planned_driver_page_tables,
                planned_sidecar,
                planned_sidecar_native,
                planned_sidecar_blas,
            ) = match (sample.phase, owner) {
                (PreweightSamplePhase::PreMediaPreweight, None) => (
                    sample.free_bytes,
                    sample.source.clone(),
                    "pre_media_preweight",
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                ),
                (PreweightSamplePhase::PreMediaPreweight, Some(PreweightOwner::Media(_))) => {
                    anyhow::bail!(
                        "spark{rank} is a selected media owner, but sampled before media owners loaded \
                         (missing PostMediaPreweight sample)"
                    )
                }
                (PreweightSamplePhase::PreMediaPreweight, Some(PreweightOwner::Sidecar(_))) => {
                    anyhow::bail!(
                        "spark{rank} is a selected sidecar owner, but sampled before sidecars loaded \
                         (missing PostMediaPreweight sample)"
                    )
                }
                (
                    PreweightSamplePhase::PreMediaPreweight,
                    Some(PreweightOwner::MediaAndSidecar { .. }),
                ) => anyhow::bail!(
                    "spark{rank} is a selected media+sidecar owner, but sampled before pre-weight owners loaded \
                     (missing PostMediaPreweight sample)"
                ),
                (PreweightSamplePhase::PostMediaPreweight, None) => anyhow::bail!(
                    "spark{rank} sampled after media/sidecar owners ({} B reserved) but the plan puts no media or sidecar owner there",
                    sample.media_reserved_bytes
                ),
                (PreweightSamplePhase::PostMediaPreweight, Some(PreweightOwner::Media(owner))) => {
                    let pre_media_free = sample.pre_media_free_bytes
                        .with_context(|| format!("spark{rank} post-media sample lacks its pre-media reading"))?;
                    let free = (owner.reconcile)(PostMedia {
                        physical_bytes: sample.physical_bytes,
                        pre_media_free,
                        post_media_free: sample.free_bytes,
                        media_reserved_bytes: sample.media_reserved_bytes,
                    })?;
                    (
                        free,
                        format!(
                            "{} [reconciled pre-media={pre_media_free}, post-media={}, media_reserved={}]",
                            sample.source, sample.free_bytes, sample.media_reserved_bytes
                        ),
                        "post_media_preweight",
                        owner.planned_vision_bytes,
                        owner.planned_native_ledger_bytes,
                        owner.planned_blas_bytes,
                        owner.planned_vision_driver_page_tables_bytes,
                        None,
                        None,
                        None,
                    )
                }
                (PreweightSamplePhase::PostMediaPreweight, Some(PreweightOwner::Sidecar(sidecar))) => {
                    let (pre_media_free, free) = reconcile_sidecar_only_rank(rank, sample, sidecar)?;
                    (
                        free,
                        format!(
                            "{} [reconciled pre-media={pre_media_free}, post-media={}, media_reserved={}, sidecar_planned={}]",
                            sample.source, sample.free_bytes, sample.media_reserved_bytes, sidecar.planned_total_bytes
                        ),
                        "post_media_preweight",
                        None,
                        None,
                        None,
                        None,
                        Some(sidecar.planned_total_bytes),
                        Some(sidecar.planned_native_ledger_bytes),
                        Some(sidecar.planned_blas_bytes),
                    )
                }
                (
                    PreweightSamplePhase::PostMediaPreweight,
                    Some(PreweightOwner::MediaAndSidecar { media, sidecar }),
                ) => {
                    let pre_media_free = sample.pre_media_free_bytes
                        .with_context(|| format!("spark{rank} post-media sample lacks its pre-media reading"))?;
                    ensure!(
                        sample.physical_bytes > 0
                            && pre_media_free > 0
                            && pre_media_free < sample.physical_bytes
                            && sample.free_bytes > 0
                            && sample.free_bytes < sample.physical_bytes,
                        "spark{rank} post-media+sidecar sample bounds invalid (pre_media={pre_media_free}, post_media={}, physical={})",
                        sample.free_bytes,
                        sample.physical_bytes
                    );
                    let pre_after_sidecar = pre_media_free
                        .checked_sub(sidecar.planned_total_bytes)
                        .with_context(|| {
                            format!(
                                "spark{rank} pre-media headroom ({pre_media_free} B) cannot fit planned sidecar owners ({} B)",
                                sidecar.planned_total_bytes
                            )
                        })?;
                    ensure!(
                        pre_after_sidecar > 0,
                        "spark{rank} pre-media headroom ({pre_media_free} B) leaves zero memory after planned sidecar owners ({} B)",
                        sidecar.planned_total_bytes
                    );
                    let vision_reserved = sample
                        .media_reserved_bytes
                        .checked_sub(sidecar.planned_native_ledger_bytes)
                        .with_context(|| {
                            format!(
                                "spark{rank} post-media+sidecar media_reserved_bytes ({} B) is smaller than sidecar native ledger ({} B)",
                                sample.media_reserved_bytes,
                                sidecar.planned_native_ledger_bytes
                            )
                        })?;
                    if let Some(vis_native) = media.planned_native_ledger_bytes {
                        let min_total_reserved = vis_native
                            .checked_add(sidecar.planned_native_ledger_bytes)
                            .context("Spark combined native ledger overflow")?;
                        ensure!(
                            sample.media_reserved_bytes >= min_total_reserved,
                            "spark{rank} media_reserved_bytes ({} B) is smaller than combined vision+sidecar native ledger ({min_total_reserved} B)",
                            sample.media_reserved_bytes
                        );
                    }
                    if let Some(vis_total) = media.planned_vision_bytes {
                        let max_total_reserved = vis_total
                            .checked_add(sidecar.planned_total_bytes)
                            .context("Spark combined planned media+sidecar overflow")?;
                        ensure!(
                            sample.media_reserved_bytes <= max_total_reserved,
                            "spark{rank} media_reserved_bytes ({} B) exceeds combined planned vision+sidecar envelope ({max_total_reserved} B)",
                            sample.media_reserved_bytes
                        );
                    }
                    let free = (media.reconcile)(PostMedia {
                        physical_bytes: sample.physical_bytes,
                        pre_media_free: pre_after_sidecar,
                        post_media_free: sample.free_bytes,
                        media_reserved_bytes: vision_reserved,
                    })?;
                    (
                        free,
                        format!(
                            "{} [reconciled pre-media={pre_media_free}, post-media={}, media_reserved={}, sidecar_planned={}]",
                            sample.source, sample.free_bytes, sample.media_reserved_bytes, sidecar.planned_total_bytes
                        ),
                        "post_media_preweight",
                        media.planned_vision_bytes,
                        media.planned_native_ledger_bytes,
                        media.planned_blas_bytes,
                        media.planned_vision_driver_page_tables_bytes,
                        Some(sidecar.planned_total_bytes),
                        Some(sidecar.planned_native_ledger_bytes),
                        Some(sidecar.planned_blas_bytes),
                    )
                }
            };
            if let Some(cap) = cap {
                ensure!(cap > 0 && cap <= sample.physical_bytes,
                    "SPARK_MEMORY_CAP ({cap}) exceeds spark{rank} physical capacity ({})", sample.physical_bytes);
            }
            let logical_bytes = cap.unwrap_or(sample.physical_bytes);
            budgets.push(Budget {
                id: format!("spark{rank}"),
                locations: vec![Location { device: Device::Spark(u8::try_from(rank)?), domain: Domain::Managed }],
                physical_bytes: sample.physical_bytes,
                logical_bytes,
                headroom: reserve,
                baseline: Baseline::Sampled { free, phase: Phase::Load, source: source.clone() },
            });
            witnesses.push(PreweightRankWitness {
                rank,
                session_id: sample.session_id,
                arch: sample.arch.clone(),
                physical_bytes: sample.physical_bytes,
                logical_bytes,
                reserve_bytes: reserve,
                phase: phase_name.into(),
                admitted_free_bytes: free,
                sampled_free_bytes: sample.free_bytes,
                pre_media_free_bytes: sample.pre_media_free_bytes,
                media_reserved_bytes: sample.media_reserved_bytes,
                planned_vision_bytes: planned_vision,
                planned_native_ledger_bytes: planned_native,
                planned_blas_bytes: planned_blas,
                planned_vision_driver_page_tables_bytes: planned_driver_page_tables,
                planned_sidecar_bytes: planned_sidecar,
                planned_sidecar_native_ledger_bytes: planned_sidecar_native,
                planned_sidecar_blas_bytes: planned_sidecar_blas,
                source,
            });
        }
        Ok((budgets, witnesses))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use cuteafd_transport::worker_selection::{generate_worker_session_id, receive_worker_selection_with_preweight,
        PreweightProbeOnly};

    /// GB10 CUDA total (`placement::inventory::ARCH_CONTEXTS` sm_121).
    const GB10: u64 = 130_594_156_544;
    const FREE: [u64; 2] = [124_017_000_448, 123_480_129_536];

    pub(crate) fn sample(rank: usize, world: usize, session_id: u64, arch: (u32, u32)) -> PreweightMemorySample {
        PreweightMemorySample { rank, world, session_id, device_id: 0, device_name: "NVIDIA GB10".into(),
            arch: format!("sm_{}{}", arch.0, arch.1), sm_major: arch.0, sm_minor: arch.1,
            phase: PreweightSamplePhase::PreMediaPreweight, physical_bytes: GB10, free_bytes: FREE[rank % 2],
            pre_media_free_bytes: None, media_reserved_bytes: 0, source: format!("live spark{rank} fixture") }
    }

    fn fixture() -> Vec<PreweightMemorySample> {
        vec![sample(0, 2, 0x11, (12, 1)), sample(1, 2, 0x22, (12, 1))]
    }

    fn budget(rank: u8, logical: u64, reserve: u64, free: u64, source: &str) -> Budget {
        Budget { id: format!("spark{rank}"), locations: vec![Location { device: Device::Spark(rank), domain: Domain::Managed }],
            physical_bytes: GB10, logical_bytes: logical, headroom: reserve,
            baseline: Baseline::Sampled { free, phase: Phase::Load, source: source.into() } }
    }

    #[test]
    fn arch_comes_from_the_expert_node_role() {
        assert_eq!(NodeRole::Expert.expected_cuda_arch(), "sm_121");
        let preweight = SparkPreweight::from_samples(fixture()).unwrap();
        assert_eq!(preweight.sessions(), vec![0x11, 0x22]);
        // A coherent SM120 card is a valid sample but not a Spark expert worker.
        let mut rtx = fixture();
        rtx[1] = sample(1, 2, 0x22, (12, 0));
        let error = SparkPreweight::from_samples(rtx).unwrap_err().to_string();
        assert!(error.contains("spark1 reports sm_120") && error.contains("must be sm_121"), "{error}");
        // The arch label must agree with the compute capability it claims.
        let mut forged = fixture();
        forged[0].arch = "sm_121".into();
        forged[0].sm_minor = 0;
        assert!(SparkPreweight::from_samples(forged).is_err());
    }

    #[test]
    fn missing_or_short_measurements_refuse() {
        let error = SparkPreweight::from_samples(vec![]).unwrap_err().to_string();
        assert!(error.contains("no live measurement"), "{error}");
        assert!(SparkPreweight::probe(&[], Duration::from_secs(1)).is_err());
        assert!(SparkPreweight::probe(&["rhea".into()], Duration::from_secs(1)).is_err());
        let preweight = SparkPreweight::from_samples(fixture()).unwrap();
        let error = preweight.budgets(3, &[], None, 0).unwrap_err().to_string();
        assert!(error.contains("measured 2 ranks, plan needs 3"), "{error}");
        // Rank order, world, sessions and readings are all part of the measurement.
        let mut swapped = fixture();
        swapped.swap(0, 1);
        assert!(SparkPreweight::from_samples(swapped).is_err());
        let mut repeated = fixture();
        repeated[1].session_id = 0x11;
        assert!(SparkPreweight::from_samples(repeated).is_err());
        let mut idle_as_total = fixture();
        idle_as_total[0].free_bytes = GB10;
        assert!(SparkPreweight::from_samples(idle_as_total).is_err());
    }

    #[test]
    fn budgets_are_the_exact_sampled_load_baseline() {
        let preweight = SparkPreweight::from_samples(fixture()).unwrap();
        let reserve = 64 << 20;
        assert_eq!(preweight.budgets(2, &[], None, reserve).unwrap(), vec![
            budget(0, GB10, reserve, FREE[0], "live spark0 fixture"),
            budget(1, GB10, reserve, FREE[1], "live spark1 fixture")]);
        let cap = 118 << 30;
        assert_eq!(preweight.budgets(2, &[], Some(cap), 0).unwrap(), vec![
            budget(0, cap, 0, FREE[0], "live spark0 fixture"),
            budget(1, cap, 0, FREE[1], "live spark1 fixture")]);
        assert!(preweight.budgets(2, &[], Some(GB10 + 1), 0).is_err());
        assert!(preweight.budgets(2, &[], Some(0), 0).is_err());
    }

    #[test]
    fn post_media_samples_reconcile_only_on_selected_media_ranks_and_require_post_media_phase() {
        let mut samples = vec![
            sample(0, 3, 0x11, (12, 1)),
            sample(1, 3, 0x22, (12, 1)),
            sample(2, 3, 0x33, (12, 1)),
        ];
        let reserved = 3 << 30;
        let pre = FREE[0];
        // Selected media owner is nonzero rank 2 (ranks 0 and 1 stay PreMediaPreweight).
        samples[2].phase = PreweightSamplePhase::PostMediaPreweight;
        samples[2].pre_media_free_bytes = Some(pre);
        samples[2].free_bytes = pre - reserved;
        samples[2].media_reserved_bytes = reserved;
        let preweight = SparkPreweight::from_samples(samples).unwrap();
        let seen = std::cell::Cell::new(None);
        let reconcile = |media: PostMedia| -> Result<u64> {
            seen.set(Some(media));
            Ok(media.post_media_free + media.media_reserved_bytes)
        };
        let owner = |rank, f: &'static dyn Fn(PostMedia) -> Result<u64>| MediaOwner {
            rank,
            planned_vision_bytes: Some(reserved + (128 << 20)),
            planned_native_ledger_bytes: Some(reserved),
            planned_blas_bytes: Some(128 << 20),
            planned_vision_driver_page_tables_bytes: None,
            reconcile: f,
        };
        let owner2 = MediaOwner {
            rank: 2,
            planned_vision_bytes: Some(reserved + (128 << 20)),
            planned_native_ledger_bytes: Some(reserved),
            planned_blas_bytes: Some(128 << 20),
            planned_vision_driver_page_tables_bytes: None,
            reconcile: &reconcile,
        };
        let (budgets, witnesses) = preweight.budgets_with_witness(3, &[owner2], None, 64 << 20).unwrap();
        assert_eq!(seen.get(), Some(PostMedia { physical_bytes: GB10, pre_media_free: pre,
            post_media_free: pre - reserved, media_reserved_bytes: reserved }));
        assert_eq!(budgets[0], budget(0, GB10, 64 << 20, FREE[0], "live spark0 fixture"));
        assert_eq!(budgets[1], budget(1, GB10, 64 << 20, FREE[1], "live spark1 fixture"));
        assert_eq!(budgets[2], budget(2, GB10, 64 << 20, pre, &format!(
            "live spark2 fixture [reconciled pre-media={pre}, post-media={}, media_reserved={reserved}]", pre - reserved)));
        assert_eq!(witnesses[0].phase, "pre_media_preweight");
        assert_eq!(witnesses[0].session_id, 0x11);
        assert_eq!(witnesses[2].phase, "post_media_preweight");
        assert_eq!(witnesses[2].session_id, 0x33);
        assert_eq!(witnesses[2].pre_media_free_bytes, Some(pre));
        assert_eq!(witnesses[2].sampled_free_bytes, pre - reserved);
        assert_eq!(witnesses[2].admitted_free_bytes, pre);

        // Unexpected post-media sample (no media owner declared) fails closed.
        assert!(preweight.budgets(3, &[], None, 0).is_err());
        // Wrong rank declared (rank 0 lacks PostMediaPreweight AND rank 2 has unexpected PostMediaPreweight).
        assert!(preweight.budgets(3, &[MediaOwner {
            rank: 0, planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
            planned_vision_driver_page_tables_bytes: None,
            reconcile: &reconcile,
        }], None, 0).is_err());
        // Selected media rank that returned PreMediaPreweight fails closed even when no unexpected PostMedia exists.
        let all_pre = SparkPreweight::from_samples(fixture()).unwrap();
        assert!(all_pre.budgets(2, &[MediaOwner {
            rank: 1, planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
            planned_vision_driver_page_tables_bytes: None,
            reconcile: &reconcile,
        }], None, 0).is_err());
        // Duplicate or out-of-range media ranks fail closed.
        let dup_fn = &|m: PostMedia| Ok(m.post_media_free + m.media_reserved_bytes);
        assert!(preweight.budgets(3, &[owner(2, dup_fn), owner(2, dup_fn)], None, 0).is_err());
        assert!(preweight.budgets(3, &[owner(3, dup_fn)], None, 0).is_err());
        // Reconciler refusal propagates.
        let refuse = |_: PostMedia| -> Result<u64> { anyhow::bail!("media ledger refuses") };
        assert!(preweight.budgets(3, &[MediaOwner {
            rank: 2, planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
            planned_vision_driver_page_tables_bytes: None,
            reconcile: &refuse,
        }], None, 0).is_err());
    }

    #[test]
    fn live_rendezvous_yields_session_bound_budgets_and_refuses_non_spark_workers() -> Result<()> {
        let serve = |arch: (u32, u32), world: usize| -> Result<(Vec<String>, Vec<u64>, Vec<std::thread::JoinHandle<Result<()>>>)> {
            let mut peers = Vec::new();
            let mut sessions = Vec::new();
            let mut workers = Vec::new();
            for rank in 0..world {
                let listener = std::net::TcpListener::bind("127.0.0.1:0")?;
                peers.push(listener.local_addr()?.to_string());
                let session = generate_worker_session_id();
                sessions.push(session);
                workers.push(std::thread::spawn(move || -> Result<()> {
                    let (stream, _) = listener.accept()?;
                    let error = receive_worker_selection_with_preweight(&stream, rank, world, Some(session),
                        Duration::from_secs(3), Some(|| Ok(sample(rank, world, session, arch)))).unwrap_err();
                    ensure!(error.is::<PreweightProbeOnly>(), "unexpected worker error: {error:#}");
                    Ok(())
                }));
            }
            Ok((peers, sessions, workers))
        };
        let (peers, sessions, workers) = serve((12, 1), 2)?;
        let preweight = SparkPreweight::probe(&peers, Duration::from_secs(3))?;
        for worker in workers { worker.join().unwrap()?; }
        assert_eq!(preweight.sessions(), sessions);
        assert_eq!(preweight.budgets(2, &[], None, 0)?, vec![
            budget(0, GB10, 0, FREE[0], "live spark0 fixture"),
            budget(1, GB10, 0, FREE[1], "live spark1 fixture")]);

        let (peers, _, workers) = serve((12, 0), 1)?;
        let error = SparkPreweight::probe(&peers, Duration::from_secs(3)).unwrap_err().to_string();
        for worker in workers { worker.join().unwrap()?; }
        assert!(error.contains("must be sm_121"), "{error}");
        Ok(())
    }

    #[test]
    fn sidecar_only_expert_rank_reconciles_with_empty_media_like_qwen4_fitq2() -> Result<()> {
        // Mirrors Qwen4 FITQ 2 (`qwen4/mod.rs:3382`), which passes `media: &[]` while Spark
        // rank 1 hosts a sidecar (Qwen3-ASR) and NO vision/audio encoder.
        let asr_native = 2_625_000_000u64;
        let asr_blas = 226_183_168u64; // 151.32 MiB init + 64.38 MiB thread
        let asr_total = 2_941_000_000u64; // native + page tables + BLAS + 54.93 MiB RPC cap
        let sidecar = SidecarPreweightOwner {
            rank: 1,
            planned_total_bytes: asr_total,
            planned_native_ledger_bytes: asr_native,
            planned_blas_bytes: asr_blas,
            sidecar_names: vec!["qwen3-asr".into()],
        };
        let pre1 = FREE[1];
        // Lazy BLAS: worker only consumed native ledger so far (`pre1 - asr_native > pre1 - asr_total`).
        let mut lazy_samples = fixture();
        lazy_samples[1].phase = PreweightSamplePhase::PostMediaPreweight;
        lazy_samples[1].pre_media_free_bytes = Some(pre1);
        lazy_samples[1].free_bytes = pre1 - asr_native;
        lazy_samples[1].media_reserved_bytes = asr_native;
        let preweight_lazy = SparkPreweight::from_samples(lazy_samples)?;

        // Without sidecar owner, `PostMediaPreweight` still fails closed.
        assert!(preweight_lazy.budgets_with_witness_and_sidecars(2, &[], &[], None, 0).is_err());

        // With sidecar owner and empty `media: &[]` (Qwen4 FITQ 2 pattern), reconciles cleanly:
        // admitted_free = min(pre1 - asr_total, post1) = pre1 - asr_total (preserves lazy BLAS/RPC,
        // deducts sidecar EXACTLY ONCE, never adds sidecar back onto expert budget).
        let (budgets, witnesses) = preweight_lazy.budgets_with_witness_and_sidecars(
            2,
            &[],
            std::slice::from_ref(&sidecar),
            None,
            64 << 20,
        )?;
        assert_eq!(budgets[0].baseline, Baseline::Sampled { free: FREE[0], phase: Phase::Load, source: "live spark0 fixture".into() });
        match budgets[1].baseline {
            Baseline::Sampled { free, phase, .. } => {
                assert_eq!(phase, Phase::Load);
                assert_eq!(free, pre1 - asr_total);
            }
            _ => panic!("expected sampled baseline"),
        }
        assert_eq!(witnesses[1].phase, "post_media_preweight");
        assert_eq!(witnesses[1].admitted_free_bytes, pre1 - asr_total);
        assert_eq!(witnesses[1].sampled_free_bytes, pre1 - asr_native);
        assert_eq!(witnesses[1].pre_media_free_bytes, Some(pre1));
        assert_eq!(witnesses[1].media_reserved_bytes, asr_native);
        assert_eq!(witnesses[1].planned_vision_bytes, None);
        assert_eq!(witnesses[1].planned_sidecar_bytes, Some(asr_total));
        assert_eq!(witnesses[1].planned_sidecar_native_ledger_bytes, Some(asr_native));
        assert_eq!(witnesses[1].planned_sidecar_blas_bytes, Some(asr_blas));

        // Eager/heavier live drop (`pre1 - post1 > asr_total`): admitted_free clamps down to live
        // `post_media_free` so experts NEVER over-admit past live free memory.
        let mut heavier_samples = fixture();
        let actual_drop = asr_total + (16 << 20);
        heavier_samples[1].phase = PreweightSamplePhase::PostMediaPreweight;
        heavier_samples[1].pre_media_free_bytes = Some(pre1);
        heavier_samples[1].free_bytes = pre1 - actual_drop;
        heavier_samples[1].media_reserved_bytes = asr_native;
        let preweight_heavier = SparkPreweight::from_samples(heavier_samples)?;
        let (_, witnesses_heavier) = preweight_heavier.budgets_with_owners(
            2,
            &[PreweightOwner::Sidecar(sidecar.clone())],
            None,
            0,
        )?;
        assert_eq!(witnesses_heavier[1].admitted_free_bytes, pre1 - actual_drop);

        // Sidecar rank returning PreMediaPreweight fails closed.
        let all_pre = SparkPreweight::from_samples(fixture())?;
        assert!(all_pre.budgets_with_owners(2, &[PreweightOwner::Sidecar(sidecar.clone())], None, 0).is_err());

        // Under-reported media_reserved_bytes (< planned_native_ledger_bytes) fails closed.
        let mut under_reserved = fixture();
        under_reserved[1].phase = PreweightSamplePhase::PostMediaPreweight;
        under_reserved[1].pre_media_free_bytes = Some(pre1);
        under_reserved[1].free_bytes = pre1 - asr_native;
        under_reserved[1].media_reserved_bytes = asr_native - 1;
        assert!(SparkPreweight::from_samples(under_reserved)?
            .budgets_with_owners(2, &[PreweightOwner::Sidecar(sidecar)], None, 0)
            .is_err());
        Ok(())
    }

    #[test]
    fn combined_media_and_sidecar_on_same_rank_deducts_each_once() -> Result<()> {
        let vis_native = 2_500_000_000u64;
        let vis_blas = 230_000_000u64;
        let vis_dpt = 10_000_000u64;
        let vis_total = vis_native + vis_blas + vis_dpt;
        let sc_native = 2_625_000_000u64;
        let sc_blas = 67_508_224u64; // shared BLAS init
        let sc_total = 2_782_000_000u64;
        let pre = FREE[0];

        // Lazy case: both vision and sidecar reserved native ledgers, lazy BLAS/RPC not yet materialized.
        let mut samples = fixture();
        samples[0].phase = PreweightSamplePhase::PostMediaPreweight;
        samples[0].pre_media_free_bytes = Some(pre);
        samples[0].free_bytes = pre - vis_native - sc_native;
        samples[0].media_reserved_bytes = vis_native + sc_native;
        let preweight = SparkPreweight::from_samples(samples)?;

        let reconcile_vision = |m: PostMedia| -> Result<u64> {
            ensure!(m.media_reserved_bytes >= vis_native);
            Ok(m.pre_media_free.min(m.post_media_free.saturating_add(vis_total)))
        };
        let media = MediaOwner {
            rank: 0,
            planned_vision_bytes: Some(vis_total),
            planned_native_ledger_bytes: Some(vis_native),
            planned_blas_bytes: Some(vis_blas),
            planned_vision_driver_page_tables_bytes: Some(vis_dpt),
            reconcile: &reconcile_vision,
        };
        let sidecar = SidecarPreweightOwner {
            rank: 0,
            planned_total_bytes: sc_total,
            planned_native_ledger_bytes: sc_native,
            planned_blas_bytes: sc_blas,
            sidecar_names: vec!["qwen3-asr".into()],
        };
        let (_, witnesses) = preweight.budgets_with_witness_and_sidecars(
            2,
            &[media],
            std::slice::from_ref(&sidecar),
            None,
            0,
        )?;
        // admitted_free = min(pre - sc_total, post + vis_total) = pre - sc_total.
        // Once Qwen4's solver charges `vis_total`, effective expert free = pre - sc_total - vis_total
        // (each owner deducted EXACTLY ONCE).
        assert_eq!(witnesses[0].admitted_free_bytes, pre - sc_total);
        assert_eq!(witnesses[0].admitted_free_bytes - vis_total, pre - sc_total - vis_total);
        assert_eq!(witnesses[0].planned_vision_bytes, Some(vis_total));
        assert_eq!(witnesses[0].planned_vision_driver_page_tables_bytes, Some(vis_dpt));
        assert_eq!(witnesses[0].planned_sidecar_bytes, Some(sc_total));
        Ok(())
    }

    #[test]
    fn zero_expert_ranks_passes_cleanly_even_with_sidecar_only_spark_owners() -> Result<()> {
        let empty = SparkPreweight::empty_for_zero_expert_ranks();
        assert!(empty.sessions().is_empty());

        // `expert_ranks == 0` with empty media returns `(vec![], vec![])`.
        let (budgets, witnesses) = empty.budgets_with_witness(0, &[], None, 0)?;
        assert!(budgets.is_empty());
        assert!(witnesses.is_empty());

        // Installed sidecar owner on physical Spark rank 0 (`--sidecar-only`) is filtered out of
        // the 0-expert-rank budget call rather than triggering an out-of-range error.
        let sidecar0 = SidecarPreweightOwner {
            rank: 0,
            planned_total_bytes: 2_941_000_000,
            planned_native_ledger_bytes: 2_625_000_000,
            planned_blas_bytes: 226_183_168,
            sidecar_names: vec!["qwen3-asr".into()],
        };
        let (budgets, witnesses) = empty.budgets_with_witness_and_sidecars(
            0,
            &[],
            std::slice::from_ref(&sidecar0),
            None,
            0,
        )?;
        assert!(budgets.is_empty());
        assert!(witnesses.is_empty());

        // Requesting >0 expert ranks from an empty pre-weight set still fails closed.
        assert!(empty.budgets_with_witness(1, &[], None, 0).is_err());
        // Explicit out-of-range owner in `budgets_with_owners` still fails closed.
        assert!(empty.budgets_with_owners(0, &[PreweightOwner::Sidecar(sidecar0)], None, 0).is_err());
        Ok(())
    }

    #[test]
    fn sidecar_only_single_interval_reconcile_validates_drop_and_fails_closed() -> Result<()> {
        let asr_native = 2_625_000_000u64;
        let asr_blas = 226_183_168u64;
        let asr_total = 2_941_000_000u64;
        let bound = 50u64 << 20;
        let owner = SidecarPreweightOwner {
            rank: 0,
            planned_total_bytes: asr_total,
            planned_native_ledger_bytes: asr_native,
            planned_blas_bytes: asr_blas,
            sidecar_names: vec!["qwen3-asr".into()],
        };
        let pre = FREE[0];
        let mut valid = sample(0, 1, 0x77, (12, 1));
        valid.phase = PreweightSamplePhase::PostMediaPreweight;
        valid.pre_media_free_bytes = Some(pre);
        valid.free_bytes = pre - asr_native;
        valid.media_reserved_bytes = asr_native;

        let report = reconcile_sidecar_only_sample(&valid, 1, &owner, 0, None, 0, bound)?;
        assert_eq!(report.other_bytes, 0);
        assert_eq!(report.interval1_consumed_bytes, i128::from(asr_native));
        assert_eq!(report.remaining_free_bytes, pre - asr_total);
        assert_eq!(report.witness.phase, "post_media_preweight");
        assert_eq!(report.witness.admitted_free_bytes, pre - asr_total);
        assert_eq!(report.witness.planned_vision_bytes, None);
        assert_eq!(report.witness.planned_sidecar_bytes, Some(asr_total));

        // Nonzero `other_bytes` fails closed.
        assert!(reconcile_sidecar_only_sample(&valid, 1, &owner, 1, None, 0, bound).is_err());
        // Zero tolerance bound fails closed.
        assert!(reconcile_sidecar_only_sample(&valid, 1, &owner, 0, None, 0, 0).is_err());
        // Missing `pre_media_free_bytes` fails closed.
        let mut missing_pre = valid.clone();
        missing_pre.pre_media_free_bytes = None;
        assert!(reconcile_sidecar_only_sample(&missing_pre, 1, &owner, 0, None, 0, bound).is_err());
        // `PreMediaPreweight` phase fails closed.
        let pre_only = sample(0, 1, 0x77, (12, 1));
        assert!(reconcile_sidecar_only_sample(&pre_only, 1, &owner, 0, None, 0, bound).is_err());
        // Excess unaccounted drop (> planned_total_bytes + bound) fails closed.
        let mut excess_drop = valid.clone();
        excess_drop.free_bytes = pre - asr_total - bound - 1;
        let err = reconcile_sidecar_only_sample(&excess_drop, 1, &owner, 0, None, 0, bound).unwrap_err();
        assert!(err.to_string().contains(&format!("pre={pre} post={} source={:?}", excess_drop.free_bytes, excess_drop.source)));
        // Drop right at boundary (planned_total_bytes + bound) passes and clamps remaining to post_media_free.
        let mut at_bound_drop = valid.clone();
        at_bound_drop.free_bytes = pre - asr_total - bound;
        let bound_report = reconcile_sidecar_only_sample(&at_bound_drop, 1, &owner, 0, None, 0, bound)?;
        assert_eq!(bound_report.remaining_free_bytes, at_bound_drop.free_bytes);
        // Under-drop (< media_reserved_bytes - bound) fails closed.
        let mut short_drop = valid.clone();
        short_drop.free_bytes = pre - (asr_native - bound - 1);
        let err = reconcile_sidecar_only_sample(&short_drop, 1, &owner, 0, None, 0, bound).unwrap_err();
        assert!(err.to_string().contains(&format!("pre={pre} post={} source={:?}", short_drop.free_bytes, short_drop.source)));
        // Non-SM121 worker fails closed.
        let mut rtx = valid.clone();
        rtx.arch = "sm_120".into();
        rtx.sm_minor = 0;
        assert!(reconcile_sidecar_only_sample(&rtx, 1, &owner, 0, None, 0, bound).is_err());

        // `Budget::available()` parity: occupied + reserve must not exceed `cap.unwrap_or(physical)`.
        let occupied = valid.physical_bytes - (pre - asr_total);
        // Exact boundary passes (reserve == remaining_free_bytes, no cap).
        reconcile_sidecar_only_sample(&valid, 1, &owner, 0, None, pre - asr_total, bound)?;
        // Reserve 1 byte over remaining_free_bytes fails closed.
        let err = reconcile_sidecar_only_sample(&valid, 1, &owner, 0, None, pre - asr_total + 1, bound).unwrap_err();
        assert!(format!("{err:#}").contains("exceeds logical memory cap"), "{err:#}");
        // Exact SPARK_MEMORY_CAP boundary passes (cap == occupied + reserve).
        let small_reserve = 512 << 20;
        reconcile_sidecar_only_sample(&valid, 1, &owner, 0, Some(occupied + small_reserve), small_reserve, bound)?;
        // SPARK_MEMORY_CAP 1 byte below occupied + reserve fails closed.
        let err = reconcile_sidecar_only_sample(
            &valid,
            1,
            &owner,
            0,
            Some(occupied + small_reserve - 1),
            small_reserve,
            bound,
        )
        .unwrap_err();
        assert!(format!("{err:#}").contains("exceeds logical memory cap"), "{err:#}");
        Ok(())
    }

    #[test]
    fn install_sidecar_preweight_owners_is_idempotent_and_fails_closed_on_conflict() -> Result<()> {
        let cell = OnceLock::new();
        let o0 = SidecarPreweightOwner {
            rank: 0,
            planned_total_bytes: 2_941_000_000,
            planned_native_ledger_bytes: 2_625_000_000,
            planned_blas_bytes: 226_183_168,
            sidecar_names: vec!["qwen3-asr".into()],
        };
        let o2 = SidecarPreweightOwner {
            rank: 2,
            planned_total_bytes: 3_043_000_000,
            planned_native_ledger_bytes: 2_998_000_000,
            planned_blas_bytes: 0, // LFM3: 0 B cuBLAS
            sidecar_names: vec!["lfm3".into()],
        };
        // Duplicate rank or invalid owner fails closed before installing.
        assert!(install_sidecar_preweight_owners_into(&cell, &[o0.clone(), o0.clone()]).is_err());
        let mut invalid = o0.clone();
        invalid.planned_total_bytes = invalid.planned_native_ledger_bytes - 1;
        assert!(install_sidecar_preweight_owners_into(&cell, &[invalid]).is_err());
        assert!(cell.get().is_none());

        install_sidecar_preweight_owners_into(&cell, &[o2.clone(), o0.clone()])?;
        // Order-insensitive idempotent reinstall passes.
        install_sidecar_preweight_owners_into(&cell, &[o0.clone(), o2.clone()])?;
        // Conflicting bytes fail closed.
        let mut changed = o2;
        changed.planned_total_bytes += 1;
        assert!(install_sidecar_preweight_owners_into(&cell, &[o0, changed]).is_err());
        Ok(())
    }
}
