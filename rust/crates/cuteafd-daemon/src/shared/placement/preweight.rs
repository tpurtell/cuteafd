//! Live pre-weight Spark baseline for any family.
//!
//! Every Spark worker answers a bootstrap rendezvous with its allocatable
//! memory after its CUDA context binds and before expert weights load. Each
//! sample carries the worker's session, which the later `WorkerSelection`
//! binds, so a restarted or swapped worker is refused at load. There is no
//! forecast or inventory fallback: without a live sample there is no budget.
use anyhow::{ensure, Context, Result};
use cuteafd_core::NodeRole;
use cuteafd_loader::placement::planner::{Baseline, Budget, Device, Domain, Location, Phase};
use cuteafd_transport::worker_selection::{PreweightMemorySample, PreweightSamplePhase};
use std::time::Duration;

/// The raw readings of a sample taken after a worker's retained media owners started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PostMedia {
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
pub(crate) struct MediaOwner<'a> {
    pub rank: usize,
    /// Exact `Phase::Load`-live planned Spark vision bytes (`weights + scratch + SM121 BLAS`),
    /// published for two-interval qualification reconciliation.
    pub planned_vision_bytes: Option<u64>,
    /// Exact native vision ledger (`weights + scratch`) minimum reservation.
    pub planned_native_ledger_bytes: Option<u64>,
    /// Exact SM121 cuBLAS allowance on this media rank.
    pub planned_blas_bytes: Option<u64>,
    pub reconcile: &'a dyn Fn(PostMedia) -> Result<u64>,
}

/// Session-bound per-rank pre-weight witness published into `memory_reconciliation_provenance`
/// so the shared two-interval qualification checker joins the exact pre-media -> post-media
/// interval and the post-media worker baseline -> ready interval without private receipts.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct PreweightRankWitness {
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
    pub source: String,
}

/// Validated live pre-weight samples of every Spark rank, in peer order.
#[derive(Debug)]
pub(crate) struct SparkPreweight {
    samples: Vec<PreweightMemorySample>,
}

impl SparkPreweight {
    /// Probe every peer's bootstrap listener (`IP:port`, rank order).
    pub(crate) fn probe(peers: &[String], timeout: Duration) -> Result<Self> {
        ensure!(!peers.is_empty(), "Spark pre-weight baseline needs a live worker per rank; no peers given");
        let addrs = peers.iter().enumerate().map(|(rank, peer)| peer.parse::<std::net::SocketAddr>()
            .with_context(|| format!("spark{rank} peer {peer:?} must be IP:port")))
            .collect::<Result<Vec<_>>>()?;
        Self::from_samples(cuteafd_transport::worker_selection::probe_preweight_memory(&addrs, timeout)?)
    }

    fn from_samples(samples: Vec<PreweightMemorySample>) -> Result<Self> {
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

    /// Worker sessions in rank order, for `WorkerSelection::with_expected_worker_sessions`.
    pub(crate) fn sessions(&self) -> Vec<u64> {
        self.samples.iter().map(|sample| sample.session_id).collect()
    }

    /// One `Phase::Load` sampled budget per rank. `cap` is `SPARK_MEMORY_CAP`,
    /// `reserve` the named Spark reserve. Every rank named in `media` must carry a
    /// `PostMediaPreweight` sample, and every other rank must carry `PreMediaPreweight`.
    #[allow(dead_code)]
    pub(crate) fn budgets(&self, ranks: usize, media: &[MediaOwner<'_>], cap: Option<u64>, reserve: u64)
        -> Result<Vec<Budget>> {
        Ok(self.budgets_with_witness(ranks, media, cap, reserve)?.0)
    }

    /// Same strict per-rank budget construction as [`Self::budgets`], also returning the
    /// session-bound [`PreweightRankWitness`] records for reconciliation provenance.
    pub(crate) fn budgets_with_witness(
        &self,
        ranks: usize,
        media: &[MediaOwner<'_>],
        cap: Option<u64>,
        reserve: u64,
    ) -> Result<(Vec<Budget>, Vec<PreweightRankWitness>)> {
        ensure!(self.samples.len() == ranks,
            "Spark pre-weight baseline measured {} ranks, plan needs {ranks}", self.samples.len());
        let mut seen_media = std::collections::BTreeSet::new();
        for owner in media {
            ensure!(owner.rank < ranks,
                "Spark media owner rank {} outside {ranks} measured ranks", owner.rank);
            ensure!(seen_media.insert(owner.rank),
                "duplicate Spark media owner for rank {}", owner.rank);
        }
        let mut budgets = Vec::with_capacity(ranks);
        let mut witnesses = Vec::with_capacity(ranks);
        for (rank, sample) in self.samples.iter().enumerate() {
            let owner = media.iter().find(|owner| owner.rank == rank);
            let (free, source, phase_name, planned_vision, planned_native, planned_blas) = match (sample.phase, owner) {
                (PreweightSamplePhase::PreMediaPreweight, None) => (
                    sample.free_bytes,
                    sample.source.clone(),
                    "pre_media_preweight",
                    None,
                    None,
                    None,
                ),
                (PreweightSamplePhase::PreMediaPreweight, Some(_)) => anyhow::bail!(
                    "spark{rank} is a selected media owner, but sampled before media owners loaded \
                     (missing PostMediaPreweight sample)"
                ),
                (PreweightSamplePhase::PostMediaPreweight, None) => anyhow::bail!(
                    "spark{rank} sampled after media owners ({} B reserved) but the plan puts no media there",
                    sample.media_reserved_bytes
                ),
                (PreweightSamplePhase::PostMediaPreweight, Some(owner)) => {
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
                source,
            });
        }
        Ok((budgets, witnesses))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_transport::worker_selection::{generate_worker_session_id, receive_worker_selection_with_preweight,
        PreweightProbeOnly};

    /// GB10 CUDA total (`placement::inventory::ARCH_CONTEXTS` sm_121).
    const GB10: u64 = 130_594_156_544;
    const FREE: [u64; 2] = [124_017_000_448, 123_480_129_536];

    fn sample(rank: usize, world: usize, session_id: u64, arch: (u32, u32)) -> PreweightMemorySample {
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
            reconcile: f,
        };
        let owner2 = MediaOwner {
            rank: 2,
            planned_vision_bytes: Some(reserved + (128 << 20)),
            planned_native_ledger_bytes: Some(reserved),
            planned_blas_bytes: Some(128 << 20),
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
            reconcile: &reconcile,
        }], None, 0).is_err());
        // Selected media rank that returned PreMediaPreweight fails closed even when no unexpected PostMedia exists.
        let all_pre = SparkPreweight::from_samples(fixture()).unwrap();
        assert!(all_pre.budgets(2, &[MediaOwner {
            rank: 1, planned_vision_bytes: None, planned_native_ledger_bytes: None, planned_blas_bytes: None,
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
}
