use super::*;
use nest_push::plan::{Dim, Steps};

fn spec(rank: u32) -> RankSpec {
    RankSpec { rank, host: format!("host-{rank}"), arena_bytes: 1 << 36 }
}

fn path(layer: u32, chunk: u32) -> String {
    format!("hf-home/hub/models--org--Model-EXL3-K4-MC/snapshots/{:040x}/\
        shared-layer-{layer:03}-experts-{:03}-{:03}-0001.safetensors", 0x6e3b_u64, chunk * 8, chunk * 8 + 8)
}

/// Ergo's witness placement: 4 Sparks hold a quarter of the experts (8 of 32
/// shards) of 49 layers; 2 RTX ranks hold TP2 halves of all 32 shards of 14
/// onboarded layers, so they read the same files.
fn ergo_plan() -> Plan {
    let patterns = vec![Pattern { run: 256, dims: vec![Dim { steps: Steps::Count(16), src_stride: 512,
        dst_stride: 256 }] }, Pattern { run: 128, dims: vec![] }];
    let (mut files, mut entries) = (Vec::new(), Vec::new());
    let mut file = |name: String| files.iter().position(|f| f == &name).unwrap_or_else(|| {
        files.push(name);
        files.len() - 1
    }) as u32;
    for spark in 0..4u32 {
        for layer in 15..64 {
            for chunk in spark * 8..spark * 8 + 8 {
                entries.push(Entry { file: file(path(layer, chunk)), pattern: 0, src_base: 4096,
                    dst_base: u64::from(layer * 1000 + chunk) * 8192, rank: spark });
            }
        }
    }
    for rtx in 4..6u32 {
        for layer in 1..15 {
            for chunk in 0..32 {
                entries.push(Entry { file: file(path(layer, chunk)), pattern: 1, src_base: u64::from(rtx - 4) * 128,
                    dst_base: u64::from(layer * 32 + chunk) * 128, rank: rtx });
            }
        }
    }
    Plan { files, patterns, entries }
}

/// Every part's entries, in group-wide terms.
fn delivered(parts: &[Part]) -> Vec<(u32, String, Pattern, u64, u64)> {
    let mut entries = parts.iter().flat_map(|part| part.plan.entries.iter().map(|entry| (
        part.ranks[entry.rank as usize], part.plan.files[entry.file as usize].clone(),
        part.plan.patterns[entry.pattern as usize].clone(), entry.src_base, entry.dst_base))).collect::<Vec<_>>();
    entries.sort_by(|a, b| (a.0, &a.1, a.4).cmp(&(b.0, &b.1, b.4)));
    entries
}

#[test]
fn ergo_manifest_splits_by_rank_into_create_requests_under_the_limit() -> io::Result<()> {
    let plan = ergo_plan();
    let ranks = (0..6).map(spec).collect::<Vec<_>>();
    assert_eq!(plan.files.len(), 4 * 49 * 8 + 14 * 32);
    let whole = create_bytes(&ranks, &plan.files);
    // The witness's one Create request: past a 212,992-byte default socket
    // send buffer (EMSGSIZE) and the hub's 128 KiB receive buffer.
    assert!(whole > 212_992, "{whole}");
    let parts = split(ranks.clone(), &plan, proto::MAX_MSG)?;
    // Sparks pack in pairs; both RTX ranks share one part and its files once.
    assert_eq!(parts.iter().map(|part| part.ranks.clone()).collect::<Vec<_>>(), [vec![0, 1], vec![2, 3], vec![4, 5]]);
    assert_eq!(parts[2].plan.files.len(), 14 * 32);
    for part in &parts {
        assert!(create_bytes(&part.specs, &part.plan.files) <= proto::MAX_MSG);
        assert_eq!(part.specs.iter().map(|spec| spec.rank).collect::<Vec<_>>(), [0, 1]);
        for (spec, &rank) in part.specs.iter().zip(&part.ranks) {
            assert_eq!((spec.host.as_str(), spec.arena_bytes), (ranks[rank as usize].host.as_str(), 1 << 36));
        }
        // Only the patterns this part's entries use.
        assert_eq!(part.plan.patterns.len(), 1);
    }
    let mut want = plan.entries.iter().map(|entry| (entry.rank, plan.files[entry.file as usize].clone(),
        plan.patterns[entry.pattern as usize].clone(), entry.src_base, entry.dst_base)).collect::<Vec<_>>();
    want.sort_by(|a, b| (a.0, &a.1, a.4).cmp(&(b.0, &b.1, b.4)));
    assert!(delivered(&parts) == want, "parts must carry exactly the planned entries");
    Ok(())
}

#[test]
fn a_manifest_that_fits_stays_one_unchanged_group() -> io::Result<()> {
    let plan = ergo_plan();
    let ranks = (0..6).map(spec).collect::<Vec<_>>();
    let parts = split(ranks.clone(), &plan, usize::MAX)?;
    assert_eq!(parts, [Part { ranks: (0..6).collect(), specs: ranks, plan }]);
    Ok(())
}

#[test]
fn a_rank_past_the_limit_gets_a_part_of_its_own() -> io::Result<()> {
    // Every Spark's 392 files, and the RTX ranks' 448, pass this limit alone.
    let plan = ergo_plan();
    let limit = 50_000;
    let parts = split((0..6).map(spec).collect(), &plan, limit)?;
    assert_eq!(parts.iter().map(|part| part.ranks.clone()).collect::<Vec<_>>(),
        (0..6).map(|rank| vec![rank]).collect::<Vec<_>>());
    for part in &parts {
        assert!(create_bytes(&part.specs, &part.plan.files) > limit);
        assert_eq!(part.specs.iter().map(|spec| spec.rank).collect::<Vec<_>>(), [0]);
    }
    let mut want = plan.entries.iter().map(|entry| (entry.rank, plan.files[entry.file as usize].clone(),
        plan.patterns[entry.pattern as usize].clone(), entry.src_base, entry.dst_base)).collect::<Vec<_>>();
    want.sort_by(|a, b| (a.0, &a.1, a.4).cmp(&(b.0, &b.1, b.4)));
    assert!(delivered(&parts) == want, "parts must carry exactly the planned entries");
    Ok(())
}

/// The Ergo witness's rank 0 (issue 240): 1600 files, a 248 KB `Create`.
fn rank0_plan() -> (Vec<RankSpec>, Plan) {
    let files = (1..51).flat_map(|layer| (0..32).map(move |chunk| path(layer, chunk))).collect::<Vec<_>>();
    let entries = (0..files.len() as u32).map(|file| Entry { file, pattern: 0, src_base: 4096,
        dst_base: u64::from(file) * 128, rank: 0 }).collect();
    (vec![spec(0)], Plan { files, patterns: vec![Pattern { run: 128, dims: vec![] }], entries })
}

#[test]
fn a_lone_rank_past_the_limit_stays_one_unchanged_group() -> io::Result<()> {
    let (ranks, plan) = rank0_plan();
    assert_eq!(plan.files.len(), 1600);
    let bytes = create_bytes(&ranks, &plan.files);
    assert!(bytes > 200_000 && bytes > proto::MAX_MSG, "{bytes}");
    let parts = split(ranks.clone(), &plan, proto::MAX_MSG)?;
    assert_eq!(parts, [Part { ranks: vec![0], specs: ranks, plan }]);
    Ok(())
}

#[test]
fn entries_outside_the_group_or_plan_are_refused() {
    let mut plan = ergo_plan();
    plan.entries[0].rank = 6;
    assert!(split((0..6).map(spec).collect(), &plan, usize::MAX).unwrap_err().to_string()
        .contains("rank 6 outside the group"));
    let mut plan = ergo_plan();
    plan.entries[0].pattern = 2;
    assert!(split((0..6).map(spec).collect(), &plan, usize::MAX).is_err());
    assert!(split(vec![spec(1)], &Plan { files: vec![], patterns: vec![], entries: vec![] }, usize::MAX).is_err());
}

#[test]
fn a_group_without_ranks_is_refused_not_split_into_an_empty_part() {
    // Even a file list past the limit must not become a part with no ranks.
    let files = (1..64).flat_map(|layer| (0..32).map(move |chunk| path(layer, chunk))).collect::<Vec<_>>();
    for plan in [Plan { files, patterns: vec![], entries: vec![] },
        Plan { files: vec![], patterns: vec![], entries: vec![] }] {
        let error = split(vec![], &plan, proto::MAX_MSG).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(error.to_string(), "push group has no ranks");
    }
}
