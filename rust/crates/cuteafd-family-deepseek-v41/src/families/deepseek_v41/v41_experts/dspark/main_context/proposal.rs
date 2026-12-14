//! Bind produced context to canonical request groups and accepted prefixes.
use super::DsparkMainContext;
use crate::families::deepseek_v41::v41_backbone_router::ExpertRow;
use crate::families::deepseek_v41::v41_dspark_cache::{DsparkWindow, WindowChunk, WindowLease};
use anyhow::{ensure, Result};
use cuteafd_ffi::CuteafdDeviceBuffer;

struct Group {
    request: u64,
    position: u64,
    source: u32,
    rows: u32,
}
fn groups(rows: &[ExpertRow]) -> Result<Vec<Group>> {
    ensure!(
        !rows.is_empty() && rows.len() <= 4096,
        "invalid main proposal rows"
    );
    let mut groups: Vec<Group> = Vec::new();
    for (index, row) in rows.iter().enumerate() {
        if let Some(last) = groups.last_mut().filter(|g| g.request == row.request_id) {
            ensure!(
                last.position.checked_add(u64::from(last.rows)) == Some(row.position),
                "main proposal positions are not contiguous"
            );
            last.rows += 1;
        } else {
            ensure!(
                groups.len() < cuteafd_core::V41_MAX_REQUESTS && groups.iter().all(|g| g.request != row.request_id),
                "main proposal repeats a request or exceeds the request limit"
            );
            groups.push(Group {
                request: row.request_id,
                position: row.position,
                source: index as u32,
                rows: 1,
            });
        }
    }
    Ok(groups)
}
fn validate_acceptance(groups: &[Group], accepted: &[u32]) -> Result<()> {
    ensure!(
        groups.len() == accepted.len(),
        "main acceptance count differs from request count"
    );
    ensure!(
        groups.iter().zip(accepted).all(|(g, &n)| n <= g.rows),
        "main acceptance exceeds proposed prefix"
    );
    Ok(())
}

/// Host publication plan shared by packed prefill and decode. Zero prefixes stay
/// in the plan so every request's GPU lease is validated before any publication.
#[derive(Debug, PartialEq, Eq)]
pub struct MainCommitGroup {
    pub request: u64,
    pub position: u64,
    pub source: u32,
    pub tokens: u32,
}

fn commit_plan(groups: &[Group], lease_counts: [usize; 3], accepted: &[u32])
    -> Result<Vec<MainCommitGroup>> {
    validate_acceptance(groups, accepted)?;
    ensure!(lease_counts.iter().all(|&n| n == groups.len()),
        "main proposal lease count differs");
    Ok(groups.iter().zip(accepted).map(|(group, &tokens)| MainCommitGroup {
        request: group.request,
        position: group.position,
        source: group.source,
        tokens,
    }).collect())
}

/// Holds exclusive producer ownership until publication or discard. The caller
/// must also prevalidate its target-cache/engram transaction before publication.
pub struct MainProposal<'p, 'w, 'a> {
    main: &'p mut DsparkMainContext<'w, 'a>,
    batch: u64,
    groups: Vec<Group>,
}
impl<'w, 'a> DsparkMainContext<'w, 'a> {
    pub fn prepare_commit_plan(rows: &[ExpertRow], lease_counts: [usize; 3],
        accepted: &[u32]) -> Result<Vec<MainCommitGroup>> {
        commit_plan(&groups(rows)?, lease_counts, accepted)
    }

    /// # Safety
    /// Rows and input belong to the given completed target batch. Input obeys
    /// execute_input's device, finite-value and exclusive-access contract.
    pub unsafe fn execute_rows<'p>(
        &'p mut self,
        input: CuteafdDeviceBuffer,
        batch: u64,
        rows: &[ExpertRow],
    ) -> Result<MainProposal<'p, 'w, 'a>> {
        self.ready = None;
        let groups = groups(rows)?;
        let positions = rows.iter().map(|r| r.position).collect::<Vec<_>>();
        unsafe {
            self.execute_input(input, &positions)?;
        }
        Ok(MainProposal {
            main: self,
            batch,
            groups,
        })
    }
}
impl MainProposal<'_, '_, '_> {
    pub fn output(&self) -> Result<CuteafdDeviceBuffer> {
        self.main.output()
    }
    #[cfg(test)]
    pub fn kv_output(&self, stage: usize) -> Result<CuteafdDeviceBuffer> {
        self.main.kv_output(stage)
    }

    /// Validation failures preserve the proposal for correction; starting a GPU
    /// commit consumes it. Zero acceptance leaves the corresponding rings alone.
    /// # Safety
    /// Windows are on this producer's device. Reserved readers of disjoint slots
    /// may remain active; no unreserved raw consumer may overlap written slots. The
    /// caller owns the matching target transaction and must revoke its requests
    /// if a later operation fails after these caches have advanced.
    pub unsafe fn commit(
        &mut self,
        batch: u64,
        windows: &mut [&mut DsparkWindow<'_>; 3],
        leases: [&[WindowLease]; 3],
        accepted: &[u32],
    ) -> Result<()> {
        let chunks = self.validate_commit(batch, windows, leases, accepted)?;
        if chunks[0].is_empty() {
            self.main.ready = None;
            return Ok(());
        }
        unsafe {
            self.main
                .commit(windows, [&chunks[0], &chunks[1], &chunks[2]])
        }
    }
    /// Check publication without consuming the proposal or changing a cache.
    pub fn validate_commit(
        &self,
        batch: u64,
        windows: &[&mut DsparkWindow<'_>; 3],
        leases: [&[WindowLease]; 3],
        accepted: &[u32],
    ) -> Result<[Vec<WindowChunk>; 3]> {
        ensure!(self.batch == batch, "foreign main proposal batch");
        let rows = self
            .main
            .ready
            .ok_or_else(|| anyhow::anyhow!("main proposal consumed"))?;
        let plan = commit_plan(&self.groups, leases.map(|l| l.len()), accepted)?;
        commit_chunks(&plan, rows, windows.each_ref().map(|w| &**w), leases)
    }
}
pub fn prepare_commit_rows(rows: &[ExpertRow], windows: [&DsparkWindow<'_>; 3],
    leases: [&[WindowLease]; 3], accepted: &[u32]) -> Result<[Vec<WindowChunk>; 3]> {
    let plan = DsparkMainContext::prepare_commit_plan(rows, leases.map(|l| l.len()), accepted)?;
    commit_chunks(&plan, rows.len() as u32, windows, leases)
}
fn commit_chunks(groups: &[MainCommitGroup], rows: u32, windows: [&DsparkWindow<'_>; 3],
    leases: [&[WindowLease]; 3]) -> Result<[Vec<WindowChunk>; 3]> {
        let mut chunks: [Vec<WindowChunk>; 3] = std::array::from_fn(|_| Vec::new());
        for stage in 0..3 {
            for (i, group) in groups.iter().enumerate() {
                let lease = leases[stage][i];
                ensure!(
                    windows[stage].request_id(lease)? == group.request,
                    "main proposal cache request differs"
                );
                let end = windows[stage].committed_end(lease)?;
                ensure!(
                    end.is_none_or(|end| end == group.position),
                    "main proposal cache position changed"
                );
                ensure!(
                    end == windows[0].committed_end(leases[0][i])?,
                    "main proposal stage ends differ"
                );
                if group.tokens != 0 {
                    chunks[stage].push(WindowChunk {
                        lease,
                        position: group.position,
                        source_row: group.source,
                        tokens: group.tokens,
                    });
                }
            }
            if !chunks[stage].is_empty() {
                windows[stage].validate_write(&chunks[stage], rows)?;
            }
        }
        Ok(chunks)
}
impl Drop for MainProposal<'_, '_, '_> {
    fn drop(&mut self) {
        self.main.ready = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn row(request_id: u64, position: u64) -> ExpertRow {
        ExpertRow {
            request_id,
            position,
            kind: cuteafd_transport::ExpertV2SourceKind::MtpVerify,
        }
    }
    #[test]
    fn main_proposal_covers_every_request() {
        for members in [33, 51, 64] {
            let rows: Vec<_> = (0..members)
                .flat_map(|id| [row(id as u64, 7), row(id as u64, 8)]).collect();
            let accepted = vec![2; members];
            let plan = DsparkMainContext::prepare_commit_plan(&rows, [members; 3], &accepted).unwrap();
            assert_eq!(plan.len(), members);
            assert_eq!(plan.last().unwrap().source, (2 * (members - 1)) as u32);
            assert_eq!(plan.last().unwrap().tokens, 2);
            assert!(DsparkMainContext::prepare_commit_plan(&rows, [members - 1; 3], &accepted).is_err());
        }
        let too_many: Vec<_> = (0..=cuteafd_core::V41_MAX_REQUESTS)
            .map(|id| row(id as u64, 0)).collect();
        assert!(DsparkMainContext::prepare_commit_plan(&too_many,
            [cuteafd_core::V41_MAX_REQUESTS + 1; 3],
            &[1; cuteafd_core::V41_MAX_REQUESTS + 1]).is_err());
    }
    #[test]
    fn main_prefixes_keep_flattened_offsets_and_reject_ambiguous_rows() {
        let plan = groups(&[row(8, 10), row(8, 11), row(9, 2)]).unwrap();
        assert_eq!((plan[0].source, plan[0].rows, plan[1].source), (0, 2, 2));
        validate_acceptance(&plan, &[1, 0]).unwrap();
        validate_acceptance(&plan, &[0, 0]).unwrap();
        assert!(validate_acceptance(&plan, &[3, 0]).is_err());
        assert!(validate_acceptance(&plan, &[1]).is_err());
        assert!(groups(&[row(8, 10), row(8, 12)]).is_err());
        assert!(groups(&[row(8, 10), row(9, 2), row(8, 11)]).is_err());
        assert!(groups(&[row(8, u64::MAX), row(8, 0)]).is_err());
    }
}
