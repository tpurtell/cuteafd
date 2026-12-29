//! Experimental one-request M2AF transport. There is no LLM protocol fallback.
mod driver;
mod loader;
pub mod roce_m2af;
pub mod tcp_m2af;
mod wire;

use anyhow::{ensure, Result};
use cuteafd_core::unqualified_work::warn_unqualified_work;
pub use driver::Driver;
pub use loader::{Load, Weights};
pub use roce_m2af::{
    negotiate_m2af_transport_mode, open_real_roce_m2af_lane, probe_roce_ibverbs_runtime,
    AdaptiveCqWaitPolicy, DynamicLibIbverbs, M2afLaneMrLayout, MockVerbsEndpoint, PinnedLaneBuffer,
    RealIbverbsEndpoint, RoceBootstrapHello, RoceDeviceConfig, RoceLaneTelemetry, RoceM2afLane,
    RoceRcEndpointOps,
};
pub use tcp_m2af::{
    M2afSparkHandler, M2afTransportMode, MoeWaveReply, MoeWaveRequest, SparkAttentionRequest,
    SparkWorkerInfo, TcpM2afClient, TcpM2afWorkerServer, WorkerServerStats,
};
use magi2_core::{
    memory_ledger::plan_waves, DeviceRank, HeadAssignment, M2afFrameKind as Kind,
    M2afHeader as Header, WaveSchedule,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, net::TcpStream};
pub use wire::Client;

#[derive(Clone, Serialize, Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Session {
    pub session: u64,
    pub request_id: u64,
    pub valid_tokens: u32,
    pub steps: u16,
    pub wave_rows: u32,
    pub rtx_count: u8,
    pub spark_count: u8,
    pub heads_rtx: u8,
}
pub struct Plan {
    config: Session,
    assignment: HeadAssignment,
    schedule: WaveSchedule,
    digest: [u8; 32],
}
impl Session {
    /// Use the same validated shard-header digest on each endpoint.
    pub fn plan(&self, header_digest: &str) -> Result<Plan> {
        ensure!(
            self.session != 0 && self.steps != 0 && self.valid_tokens != 0,
            "empty session"
        );
        ensure!(
            (1..=2).contains(&self.rtx_count)
                && (self.rtx_count as u32..=16384).contains(&self.wave_rows),
            "unsupported aggregate wave geometry"
        );
        ensure!(
            header_digest.len() == 64 && header_digest.bytes().all(|b| b.is_ascii_hexdigit()),
            "invalid header digest"
        );
        let assignment = self.assignment()?;
        let schedule = plan_waves(self.valid_tokens.into(), self.rtx_count, self.wave_rows)?;
        ensure!(
            schedule.max_rows_per_wave <= 16384,
            "wave exceeds kernel offset limits"
        );
        let digest = Sha256::digest(serde_json::to_vec(&("M2AF/1", self, header_digest))?).into();
        Ok(Plan {
            config: self.clone(),
            assignment,
            schedule,
            digest,
        })
    }
    pub fn assignment(&self) -> Result<HeadAssignment> {
        Ok(HeadAssignment::heterogeneous(
            self.rtx_count,
            self.heads_rtx,
            self.spark_count,
        )?)
    }
}
impl Plan {
    pub fn schedule(&self) -> &WaveSchedule {
        &self.schedule
    }
    pub fn assignment(&self) -> &HeadAssignment {
        &self.assignment
    }
    fn link(&self, owner: u8, origin: u8) -> Result<Frames> {
        let mask = self.assignment.head_mask_for(DeviceRank::Spark(owner));
        ensure!(mask != 0 && origin < self.config.rtx_count, "invalid link");
        let rows: Vec<_> = self
            .schedule
            .slices
            .iter()
            .filter_map(|s| {
                let i = usize::from(origin);
                let n = s.per_rtx_rows[i];
                (n > 0).then_some((s.per_rtx_starts[i], n))
            })
            .collect();
        ensure!(!rows.is_empty(), "origin has no live rows");
        let max_bytes = rows.iter().map(|&(_, n)| n).max().unwrap() * mask.count_ones() * 1024;
        Ok(Frames {
            origin,
            owner,
            mask,
            rows,
            max_bytes,
            session: self.config.clone(),
            digest: self.digest,
        })
    }
}

struct Frames {
    origin: u8,
    owner: u8,
    mask: u16,
    rows: Vec<(u32, u32)>,
    max_bytes: u32,
    session: Session,
    digest: [u8; 32],
}
impl Frames {
    fn count(&self) -> u64 {
        self.rows.len() as u64 * 36 * u64::from(self.session.steps)
    }
    fn at(&self, seq: u64) -> Result<Header> {
        ensure!(seq < self.count(), "session exhausted");
        let l = seq / self.rows.len() as u64;
        let (start, n) = self.rows[seq as usize % self.rows.len()];
        Ok(Header::new(
            Kind::Request,
            self.session.session,
            seq,
            (l / 36) as u16,
            2 + (l % 36) as u16,
            self.origin,
            self.owner,
            self.mask,
            start,
            n,
            u64::from_le_bytes(self.digest[..8].try_into()?),
            self.session.request_id,
        )?)
    }
}

/// One owner process per Spark. Peers are keyed by RTX origin and opened on
/// its selected RoCE v2 subnet. The finite schedule skips empty rank tails.
pub fn serve(
    plan: &Plan,
    owner: u8,
    weights: &Weights<'_>,
    driver: &mut Driver<'_>,
    peers: BTreeMap<u8, TcpStream>,
) -> Result<()> {
    ensure!(
        plan.config.plan(&weights.header_digest)?.digest == plan.digest
            && weights.mask == plan.assignment.head_mask_for(DeviceRank::Spark(owner)),
        "worker checkpoint/plan mismatch"
    );
    ensure!(
        driver.capacity >= plan.schedule.max_rows_per_wave,
        "insufficient wave admission"
    );
    warn_unqualified_work(
        "m2af",
        "magi2",
        &format!("owner={owner} mask={:#06x}", weights.mask),
        "experimental MAGI-2 transport and W4A4 kernel",
    );
    let mut links = Vec::new();
    for (origin, socket) in peers {
        let link = wire::Link::open(driver, socket, plan.link(owner, origin)?, true)?;
        links.push((origin, link));
    }
    let expected = plan.schedule.slices[0]
        .per_rtx_rows
        .iter()
        .filter(|n| **n > 0)
        .count();
    ensure!(links.len() == expected, "missing origin");
    let mut generation = 0u64;
    let mut spans = Vec::with_capacity(2);
    for step in 0..plan.config.steps {
        for layer in 2..=37 {
            for wave in &plan.schedule.slices {
                spans.clear();
                for (origin, link) in &mut links {
                    let i = *origin as usize;
                    if wave.per_rtx_rows[i] == 0 {
                        continue;
                    }
                    let (hdr, span) = link.request(driver)?;
                    ensure!(
                        (hdr.step, hdr.layer, hdr.row_start, hdr.live_rows)
                            == (step, layer, wave.per_rtx_starts[i], wave.per_rtx_rows[i]),
                        "wrong origin wave"
                    );
                    spans.push(span);
                }
                let desc = weights.descriptor(layer, &spans)?;
                // SAFETY: successful receives transfer exclusive RX/TX slot ownership.
                // The immutable packed weight image lives through ordered completion.
                unsafe { driver.execute(desc, weights.mask, generation)? };
                for (origin, link) in &mut links {
                    if wave.per_rtx_rows[*origin as usize] > 0 {
                        link.reply(driver)?;
                    }
                }
                generation += 1;
            }
        }
    }
    for (_, link) in &mut links {
        link.finish()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample(valid_tokens: u32) -> Plan {
        Session {
            session: 47,
            request_id: 3,
            valid_tokens,
            steps: 2,
            wave_rows: 8192,
            rtx_count: 2,
            heads_rtx: 4,
            spark_count: 6,
        }
        .plan(&"a".repeat(64))
        .unwrap()
    }
    #[test]
    fn rotate_across_layers_and_steps() {
        let p = sample(57001);
        let f = p.link(0, 0).unwrap();
        assert_eq!(f.mask, 0x30);
        assert_eq!(f.at(0).unwrap().slot, 0);
        assert_eq!(f.at(3).unwrap().slot, 0);
        assert_eq!(f.at(f.rows.len() as u64).unwrap().layer, 3);
        assert_eq!(f.at(f.count() - 1).unwrap().step, 1);
        assert!(f.at(f.count()).is_err());
        assert_eq!(f.rows.iter().map(|r| r.1).sum::<u32>(), 28501);
        assert_eq!(
            p.link(0, 1).unwrap().rows.iter().map(|r| r.1).sum::<u32>(),
            28500
        );
        assert!(sample(1).link(0, 1).is_err());
    }
}
