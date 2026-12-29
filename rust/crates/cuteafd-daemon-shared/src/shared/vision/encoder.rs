//! Shared local/remote vision encoder wrapper and placement helpers used by GLM 5.x and GLM 5.3 Flash.
use anyhow::{Context, Result};
use cuteafd_engine::media::EncodeJob;
use cuteafd_loader_plan::plan::MediaMode;
use std::sync::Arc;

pub fn local_vision_gpu(mode: MediaMode, device: i32, split_device: Option<i32>) -> Result<i32> {
    // Explicit CLI indices name CUDA devices; only defaults use logical ranks.
    if let MediaMode::Rtx(Some(gpu)) = mode {
        return Ok(i32::try_from(gpu)?);
    }
    let rank = cuteafd_loader_plan::plan::encoder::rtx_encoder_gpu(
        mode,
        false,
        1 + usize::from(split_device.is_some()),
    );
    Ok(if rank == 0 {
        device
    } else {
        split_device.context("vision peer GPU")?
    })
}

pub struct RemoteVision {
    pub addresses: Vec<std::net::SocketAddr>,
    pub plan_hash: [u8; 32],
    pub revision: String,
    pub physical_ranks: Option<Vec<usize>>,
}

impl RemoteVision {
    pub fn capacity_peers(&self, experts: Option<&str>) -> Vec<String> {
        let mut peers = experts
            .unwrap_or("")
            .split(',')
            .filter(|peer| !peer.is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>();
        for (index, address) in self.addresses.iter().enumerate() {
            let rank = self.physical_ranks.as_ref().map_or(index, |ranks| ranks[index]);
            peers.resize(peers.len().max(rank + 1), String::new());
            peers[rank] = address.to_string();
        }
        peers
    }

    pub fn revision(&self) -> &str {
        &self.revision
    }

    pub fn plan_hash(&self) -> [u8; 32] {
        self.plan_hash
    }

    /// Connects every replica with the coordinator's expected handshake.
    pub fn connect(
        self,
        expected: crate::shared::vision::remote::EncoderHandshake,
    ) -> Result<Encoder> {
        Ok(Encoder::Remote(
            crate::shared::vision::remote::RemoteEncoder::connect(
                self.addresses,
                expected,
                std::time::Duration::from_secs(60),
            )?,
        ))
    }

    pub fn placement(
        &self,
        mode: MediaMode,
    ) -> Result<(cuteafd_loader_plan::plan::encoder::EncoderKind, Vec<usize>)> {
        use cuteafd_loader_plan::plan::encoder::EncoderKind;
        if let Some(ranks) = &self.physical_ranks {
            return Ok((EncoderKind::Spark { rank: ranks[0] }, ranks[1..].to_vec()));
        }
        // A single resolved tower needs no expert world; replica indices must be explicit.
        let MediaMode::Spark(Some(rank)) = mode else {
            anyhow::bail!("remote Flash encoder requires planner-resolved physical Spark ranks");
        };
        anyhow::ensure!(
            rank < 8 && self.addresses.len() == 1,
            "remote Flash encoder replicas require --vision-peer-ranks"
        );
        Ok((EncoderKind::Spark { rank }, vec![]))
    }

    /// The planner-resolved Spark encoder endpoints from their CLI values (any serve family).
    pub fn from_parts(
        vision: MediaMode,
        peers: Option<&str>,
        plan_hash: Option<&str>,
        revision: Option<&str>,
    ) -> Result<Option<Self>> {
        let Some(peers) = peers else {
            anyhow::ensure!(
                plan_hash.is_none() && revision.is_none(),
                "encoder plan hash/revision require --vision-peers"
            );
            return Ok(None);
        };
        anyhow::ensure!(
            matches!(vision, MediaMode::Auto | MediaMode::Spark(_)),
            "--vision-peers requires Spark/auto vision placement"
        );
        let addresses = peers
            .split(',')
            .map(|peer| peer.trim().parse().context("vision peer must be an IP:port"))
            .collect::<Result<Vec<_>>>()?;
        anyhow::ensure!((1..=8).contains(&addresses.len()), "vision needs 1..8 replicas");
        let plan_hash = crate::shared::vision::worker::parse_plan_hash(
            plan_hash.context("--vision-peers requires --encoder-plan-hash")?,
        )?;
        let revision = revision
            .context("--vision-peers requires --encoder-revision")?
            .to_owned();
        anyhow::ensure!(!revision.is_empty(), "encoder revision must not be empty");
        Ok(Some(Self {
            addresses,
            plan_hash,
            revision,
            physical_ranks: None,
        }))
    }

    /// Parse Spark encoder endpoints plus optional physical Spark rank indices.
    pub fn from_parts_with_ranks(
        vision: MediaMode,
        peers: Option<&str>,
        peer_ranks: Option<&str>,
        plan_hash: Option<&str>,
        revision: Option<&str>,
    ) -> Result<Option<Self>> {
        let mut remote = Self::from_parts(vision, peers, plan_hash, revision)?;
        if let Some(ranks) = peer_ranks {
            let remote = remote
                .as_mut()
                .context("--vision-peer-ranks requires --vision-peers")?;
            let ranks = ranks
                .split(',')
                .map(|rank| {
                    rank.trim()
                        .parse::<usize>()
                        .context("vision peer rank must be a physical Spark index")
                })
                .collect::<Result<Vec<_>>>()?;
            anyhow::ensure!(
                ranks.len() == remote.addresses.len(),
                "vision peer rank/endpoint counts differ"
            );
            let unique = ranks
                .iter()
                .copied()
                .collect::<std::collections::BTreeSet<_>>();
            anyhow::ensure!(
                unique.len() == ranks.len() && ranks.iter().all(|&rank| rank < 8),
                "vision peer ranks must be distinct physical indices in 0..8"
            );
            if let MediaMode::Spark(Some(primary)) = vision {
                anyhow::ensure!(
                    ranks[0] == primary,
                    "vision primary differs from the first physical peer rank"
                );
            }
            remote.physical_ranks = Some(ranks);
        }
        Ok(remote)
    }
}

pub enum Encoder {
    Local(crate::shared::vision::local::LocalEncoder),
    Remote(crate::shared::vision::remote::RemoteEncoder),
    Off,
}

impl Encoder {
    pub fn gpu_turn(&self) -> Option<Arc<crate::shared::gpu_turn::GpuTurn>> {
        match self {
            Self::Local(client) => client.gpu_turn(),
            _ => None,
        }
    }

    pub fn health_handle(&self) -> Option<Arc<std::sync::atomic::AtomicBool>> {
        match self {
            Self::Remote(client) => Some(client.health_handle()),
            Self::Local(client) => Some(client.health_handle()),
            Self::Off => None,
        }
    }

    pub fn available(&self) -> bool {
        match self {
            Self::Remote(client) => client.healthy(),
            Self::Local(client) => client.healthy(),
            Self::Off => false,
        }
    }
}

impl cuteafd_engine::media::EncoderClient for Encoder {
    fn submit(
        &mut self,
        job: EncodeJob,
    ) -> std::result::Result<cuteafd_engine::media::EncoderTicket, cuteafd_engine::media::MediaError>
    {
        use cuteafd_engine::media::MediaError;
        match self {
            Self::Local(client) => client.submit(job),
            Self::Remote(client) => client.submit(job),
            Self::Off => Err(MediaError::Encoder("encoder not loaded".into())),
        }
    }

    fn poll(
        &mut self,
        ticket: cuteafd_engine::media::EncoderTicket,
    ) -> Option<
        std::result::Result<cuteafd_engine::media::EncodeOutput, cuteafd_engine::media::MediaError>,
    > {
        match self {
            Self::Local(client) => client.poll(ticket),
            Self::Remote(client) => client.poll(ticket),
            Self::Off => None,
        }
    }

    fn cancel(&mut self, ticket: cuteafd_engine::media::EncoderTicket) {
        match self {
            Self::Local(client) => client.cancel(ticket),
            Self::Remote(client) => client.cancel(ticket),
            Self::Off => (),
        }
    }
}

impl crate::shared::qwen::scheduler::Encoder for Encoder {
    fn available(&self) -> bool {
        self.available()
    }

    fn gpu_turn(&self) -> Option<Arc<crate::shared::gpu_turn::GpuTurn>> {
        self.gpu_turn()
    }
}

pub fn failure(error: cuteafd_engine::media::MediaError) -> cuteafd_api::openai::NativeFailure {
    match error {
        cuteafd_engine::media::MediaError::Encoder(_) => {
            cuteafd_api::openai::NativeFailure::Unavailable("vision encoder unavailable".into())
        }
        error @ (cuteafd_engine::media::MediaError::QueueFull
        | cuteafd_engine::media::MediaError::CacheFull { .. }) => {
            cuteafd_api::openai::NativeFailure::Unavailable(error.to_string())
        }
        error => cuteafd_api::openai::NativeFailure::BadRequest(error.to_string()),
    }
}

#[cfg(test)]
mod gpu_turn_tests {
    use super::Encoder;

    #[test]
    fn vision_encoder_off_does_not_attach_to_process_gpu_turn() {
        let _lock = crate::shared::gpu_turn::test_process_gpu_turn_lock();
        let primary_turn = std::sync::Arc::new(crate::shared::gpu_turn::GpuTurn::new());
        let _guard = crate::shared::gpu_turn::install_process_paired_turn(primary_turn);
        assert!(
            Encoder::Off.gpu_turn().is_none(),
            "vision Encoder::Off must never fall back to the process-wide primary GpuTurn"
        );
    }
}
