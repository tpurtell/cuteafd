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

/// A family's retained media owner on one Spark rank. `reconcile` maps that
/// rank's post-media sample to the `Phase::Load` free baseline the family's
/// recipe expects (its recipe charges the media owners itself).
pub(crate) struct MediaOwner<'a> {
    pub rank: usize,
    pub reconcile: &'a dyn Fn(PostMedia) -> Result<u64>,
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
    /// `reserve` the named Spark reserve. A post-media sample is admitted only
    /// on the rank `media` names.
    pub(crate) fn budgets(&self, ranks: usize, media: Option<MediaOwner<'_>>, cap: Option<u64>, reserve: u64)
        -> Result<Vec<Budget>> {
        ensure!(self.samples.len() == ranks,
            "Spark pre-weight baseline measured {} ranks, plan needs {ranks}", self.samples.len());
        self.samples.iter().enumerate().map(|(rank, sample)| {
            let (free, source) = match sample.phase {
                PreweightSamplePhase::PreMediaPreweight => (sample.free_bytes, sample.source.clone()),
                PreweightSamplePhase::PostMediaPreweight => {
                    let owner = media.as_ref().filter(|owner| owner.rank == rank).with_context(|| format!(
                        "spark{rank} sampled after media owners ({} B reserved) but the plan puts no media there",
                        sample.media_reserved_bytes))?;
                    let pre_media_free = sample.pre_media_free_bytes
                        .with_context(|| format!("spark{rank} post-media sample lacks its pre-media reading"))?;
                    let free = (owner.reconcile)(PostMedia { physical_bytes: sample.physical_bytes, pre_media_free,
                        post_media_free: sample.free_bytes, media_reserved_bytes: sample.media_reserved_bytes })?;
                    (free, format!("{} [reconciled pre-media={pre_media_free}, post-media={}, media_reserved={}]",
                        sample.source, sample.free_bytes, sample.media_reserved_bytes))
                }
            };
            if let Some(cap) = cap {
                ensure!(cap > 0 && cap <= sample.physical_bytes,
                    "SPARK_MEMORY_CAP ({cap}) exceeds spark{rank} physical capacity ({})", sample.physical_bytes);
            }
            Ok(Budget {
                id: format!("spark{rank}"),
                locations: vec![Location { device: Device::Spark(u8::try_from(rank)?), domain: Domain::Managed }],
                physical_bytes: sample.physical_bytes,
                logical_bytes: cap.unwrap_or(sample.physical_bytes),
                headroom: reserve,
                baseline: Baseline::Sampled { free, phase: Phase::Load, source },
            })
        }).collect()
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
        let error = preweight.budgets(3, None, None, 0).unwrap_err().to_string();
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
        assert_eq!(preweight.budgets(2, None, None, reserve).unwrap(), vec![
            budget(0, GB10, reserve, FREE[0], "live spark0 fixture"),
            budget(1, GB10, reserve, FREE[1], "live spark1 fixture")]);
        let cap = 118 << 30;
        assert_eq!(preweight.budgets(2, None, Some(cap), 0).unwrap(), vec![
            budget(0, cap, 0, FREE[0], "live spark0 fixture"),
            budget(1, cap, 0, FREE[1], "live spark1 fixture")]);
        assert!(preweight.budgets(2, None, Some(GB10 + 1), 0).is_err());
        assert!(preweight.budgets(2, None, Some(0), 0).is_err());
    }

    #[test]
    fn post_media_samples_reconcile_only_on_the_media_rank() {
        let mut samples = fixture();
        let reserved = 3 << 30;
        let pre = FREE[0];
        samples[0].phase = PreweightSamplePhase::PostMediaPreweight;
        samples[0].pre_media_free_bytes = Some(pre);
        samples[0].free_bytes = pre - reserved;
        samples[0].media_reserved_bytes = reserved;
        let preweight = SparkPreweight::from_samples(samples).unwrap();
        let seen = std::cell::Cell::new(None);
        let reconcile = |media: PostMedia| -> Result<u64> {
            seen.set(Some(media));
            Ok(media.post_media_free + media.media_reserved_bytes)
        };
        let budgets = preweight.budgets(2, Some(MediaOwner { rank: 0, reconcile: &reconcile }), None, 0).unwrap();
        assert_eq!(seen.get(), Some(PostMedia { physical_bytes: GB10, pre_media_free: pre,
            post_media_free: pre - reserved, media_reserved_bytes: reserved }));
        assert_eq!(budgets[0], budget(0, GB10, 0, pre, &format!(
            "live spark0 fixture [reconciled pre-media={pre}, post-media={}, media_reserved={reserved}]", pre - reserved)));
        assert_eq!(budgets[1], budget(1, GB10, 0, FREE[1], "live spark1 fixture"));
        // Without a media owner on that rank the sample is mislabeled for Phase::Load.
        assert!(preweight.budgets(2, None, None, 0).is_err());
        assert!(preweight.budgets(2, Some(MediaOwner { rank: 1, reconcile: &reconcile }), None, 0).is_err());
        let refuse = |_: PostMedia| -> Result<u64> { anyhow::bail!("media ledger refuses") };
        assert!(preweight.budgets(2, Some(MediaOwner { rank: 0, reconcile: &refuse }), None, 0).is_err());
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
        assert_eq!(preweight.budgets(2, None, None, 0)?, vec![
            budget(0, GB10, 0, FREE[0], "live spark0 fixture"),
            budget(1, GB10, 0, FREE[1], "live spark1 fixture")]);

        let (peers, _, workers) = serve((12, 0), 1)?;
        let error = SparkPreweight::probe(&peers, Duration::from_secs(3)).unwrap_err().to_string();
        for worker in workers { worker.join().unwrap()?; }
        assert!(error.contains("must be sm_121"), "{error}");
        Ok(())
    }
}
