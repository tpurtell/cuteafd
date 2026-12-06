//! Push group setup under the SparkNest control message limit.
//!
//! sparknestd takes a group's whole file manifest in its one `Create`
//! request: one SEQPACKET message, read into a `proto::MAX_MSG` buffer. A
//! larger request fails at the socket with EMSGSIZE (os error 90) or is
//! truncated by the hub. A plan whose `Create` would not fit is therefore
//! split by destination rank into parts that each fit. Every part is its own
//! hub group, with its ranks numbered 0.. within it and only the files,
//! patterns and entries those ranks read; a rank joins exactly one part.
//! `Patterns` and `Entries` are already batched below the limit by the client.

use nest_push::{
    plan::{Entry, Pattern, Plan},
    proto::{self, RankSpec, Request},
};
use std::{collections::BTreeSet, io};

#[cfg(test)]
mod tests;

/// One hub group of a split push setup.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Part {
    /// Group-wide rank of each part rank, in order.
    pub ranks: Vec<u32>,
    /// The part's ranks, renumbered 0.. as the hub requires.
    pub specs: Vec<RankSpec>,
    pub plan: Plan,
}

/// A single rank's source manifest cannot fit one `Create` request.
#[derive(Debug, thiserror::Error)]
#[error("rank {rank}'s source manifest of {files} files makes a {bytes}-byte push Create request, \
    over the {limit}-byte SparkNest push message limit (a larger SEQPACKET message fails with \
    EMSGSIZE, os error 90)")]
pub struct ManifestTooLarge {
    pub rank: u32,
    pub files: usize,
    pub bytes: usize,
    pub limit: usize,
}

/// The encoded size of the `Create` request for `specs` and `files`.
pub(super) fn create_bytes(specs: &[RankSpec], files: &[String]) -> usize {
    proto::encode(&Request::Create { version: proto::VERSION, ranks: specs.to_vec(), files: files.to_vec() })
        .len()
}

/// Split `plan` into parts whose `Create` requests each encode to at most
/// `limit` bytes. A plan that fits stays one part, unchanged. Ranks are packed
/// greedily in order, so co-located ranks that share sources stay together.
pub(super) fn split(ranks: Vec<RankSpec>, plan: &Plan, limit: usize) -> io::Result<Vec<Part>> {
    let invalid = |message: String| io::Error::new(io::ErrorKind::InvalidInput, message);
    if ranks.is_empty() {
        return Err(invalid("push group has no ranks".into()));
    }
    for (index, spec) in ranks.iter().enumerate() {
        if spec.rank as usize != index {
            return Err(invalid(format!("push rank {} is listed at position {index}", spec.rank)));
        }
    }
    let mut reads = vec![BTreeSet::new(); ranks.len()];
    for entry in &plan.entries {
        let files = reads.get_mut(entry.rank as usize)
            .ok_or_else(|| invalid(format!("push entry for rank {} outside the group", entry.rank)))?;
        if entry.file as usize >= plan.files.len() || entry.pattern as usize >= plan.patterns.len() {
            return Err(invalid("push entry names a file or pattern outside the plan".into()));
        }
        files.insert(entry.file);
    }
    if create_bytes(&ranks, &plan.files) <= limit {
        return Ok(vec![Part { ranks: (0..ranks.len() as u32).collect(), specs: ranks, plan: plan.clone() }]);
    }
    let names = |files: &BTreeSet<u32>| files.iter().map(|&file| plan.files[file as usize].clone())
        .collect::<Vec<_>>();
    let renumbered = |members: &[usize]| members.iter().enumerate().map(|(local, &rank)| RankSpec {
        rank: local as u32, ..ranks[rank].clone() }).collect::<Vec<_>>();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let (mut members, mut files) = (Vec::new(), BTreeSet::new());
    for (rank, read) in reads.iter().enumerate() {
        let mut candidate = members.clone();
        candidate.push(rank);
        let union = files.union(read).copied().collect::<BTreeSet<_>>();
        if create_bytes(&renumbered(&candidate), &names(&union)) <= limit {
            (members, files) = (candidate, union);
            continue;
        }
        let bytes = create_bytes(&renumbered(&[rank]), &names(read));
        if bytes > limit {
            return Err(io::Error::new(io::ErrorKind::InvalidInput,
                ManifestTooLarge { rank: rank as u32, files: read.len(), bytes, limit }));
        }
        groups.push(std::mem::replace(&mut members, vec![rank]));
        files = read.clone();
    }
    groups.push(members);
    Ok(groups.into_iter().map(|members| part(plan, &members, renumbered(&members))).collect())
}

/// The part of `plan` read by `members`, with file, pattern and rank ids
/// renumbered in their group-wide order.
fn part(plan: &Plan, members: &[usize], specs: Vec<RankSpec>) -> Part {
    let local = |rank: u32| members.iter().position(|&member| member == rank as usize);
    let entries = plan.entries.iter().filter(|entry| local(entry.rank).is_some()).collect::<Vec<_>>();
    let files = entries.iter().map(|entry| entry.file).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>();
    let patterns = entries.iter().map(|entry| entry.pattern).collect::<BTreeSet<_>>().into_iter()
        .collect::<Vec<_>>();
    let index = |ids: &[u32], id: u32| ids.binary_search(&id).expect("id collected from these entries") as u32;
    Part {
        ranks: members.iter().map(|&rank| rank as u32).collect(),
        specs,
        plan: Plan {
            files: files.iter().map(|&file| plan.files[file as usize].clone()).collect(),
            patterns: patterns.iter().map(|&pattern| plan.patterns[pattern as usize].clone())
                .collect::<Vec<Pattern>>(),
            entries: entries.into_iter().map(|entry| Entry {
                file: index(&files, entry.file),
                pattern: index(&patterns, entry.pattern),
                rank: local(entry.rank).expect("entry filtered to members") as u32,
                ..entry.clone()
            }).collect(),
        },
    }
}
