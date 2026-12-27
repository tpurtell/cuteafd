//! Shared test fixtures for `cuteafd-daemon` unit tests.
use crate::shared::prefill_share::{Chunk, PrefillQueue, StepPrompt};
use anyhow::Result;
use cuteafd_api::openai::{probe::{Probe, ProbeSpec}, NativeRequest};
use cuteafd_engine::prefix::{plan_points, PointPlan, PointPolicy};
use cuteafd_engine::reserve::{KvReserve, Lease, ReserveConfig};

/// Runs a family's queued prompts through [`PrefillQueue::round_steps`], as its scheduler does, with
/// `advance` (its next chunk ran) in place of the engine, and checks the steps each probe was given.
pub fn check_reported_prefill_steps<P: StepPrompt>(
    prompt: impl Fn(NativeRequest, Vec<u32>, usize, PointPlan, Lease) -> P, advance: impl Fn(&mut P),
) {
    const CAP: usize = 1024;
    let run = |prompts: &[(usize, usize)]| -> Vec<Vec<usize>> {
        let mut queue = PrefillQueue::new(0.0);
        let (events, _open) = tokio::sync::mpsc::unbounded_channel();
        let probes = prompts.iter().map(|&(resume, len)| {
            let probe = Probe::new(ProbeSpec::default());
            let job = NativeRequest { ignore_eos: false, min_tokens: 0, prefill_timing: None, image_groups: Vec::new(),
                prefix_cache_source: Default::default(), finish_detail: Default::default(), literal_spans: Vec::new(),
                prompt: String::new(), constraint: None, images: Vec::new(), media: Vec::new(), audio: Vec::new(),
                max_tokens: 1, sampling: Default::default(), stop_token_ids: Vec::new(), events: events.clone(),
                usage: None, probe: Some(probe.clone()) };
            let plan = plan_points(resume, len, CAP, &[], 0, 0, PointPolicy { gap: 0, boundaries: 0, per_request: 0 });
            let lease = KvReserve::new(ReserveConfig::new(16_384, 0, -1, 1 << 20).unwrap(), 64)
                .lease(len, 1, 1, usize::MAX).unwrap();
            queue.push(prompt(job, vec![1; len], resume, plan, lease));
            probe
        }).collect::<Vec<_>>();
        while !queue.is_empty() {
            let finished = queue.round_steps(CAP, 8, &Default::default(), |_, _| true, |group| group.iter_mut().map(|p| {
                if p.chunk_rows() > 0 { advance(p); }
                Ok(if p.chunk_rows() == 0 { Chunk::Done } else { Chunk::More })
            }).collect());
            assert!(finished.iter().all(|(_, result)| result.is_ok()));
        }
        probes.iter().map(|probe| probe.record().prefill_steps).collect()
    };
    assert_eq!(run(&[(0, 300)]), [[300]], "alone");
    assert_eq!(run(&[(0, 300), (0, 200)]), [[500], [500]], "packed");
    assert_eq!(run(&[(0, 2500)]), [[1024, 1024, 452]], "split");
    assert_eq!(run(&[(0, 1100), (0, 300)]), [vec![1024, 376], vec![376]], "split, its rest packed");
    assert_eq!(run(&[(1000, 1300), (0, 200)]), [[500], [500]], "after a restore, packed");
    assert_eq!(run(&[(1000, 1300)]), [[300]], "after a restore, alone");
    assert_eq!(run(&[(700, 700)]), [[0usize; 0]], "restored whole");
}
