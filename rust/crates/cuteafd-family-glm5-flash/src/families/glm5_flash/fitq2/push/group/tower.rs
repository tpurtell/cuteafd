//! One card receives the bundled tower after the target group drains.
//! The serving thread retains the Contribution and commits only after both groups succeed.
use super::*;
use crate::shared::{
    experts::rtx::{
        dense::{self, HostStaging},
        push::{CoordinatorPush, PushPolicy, ring_bytes},
    },
    vision::TowerSpec,
};
use cuteafd_loader_plan::plan::encoder::EncoderKind;

#[derive(Clone, Copy)]
pub(super) struct Tower {
    pub(super) rank: usize,
    pub(super) staging: HostStaging,
}

impl Tower {
    pub(super) fn plan(
        view: &CheckpointView,
        encoders: &[EncoderPlacement],
    ) -> Result<Option<Self>> {
        let encoder = match encoders {
            [] => return Ok(None),
            [encoder] => encoder,
            _ => anyhow::bail!("GLM Flash push expects one resolved encoder placement"),
        };
        let rank = match encoder.kind {
            EncoderKind::Rtx { gpu } => gpu,
            // Remote encoder replicas read their own mounts.
            EncoderKind::Off | EncoderKind::Spark { .. } => return Ok(None),
            _ => anyhow::bail!("unknown GLM Flash tower placement"),
        };
        let spec = TowerSpec::glm_flash_view(view, 4096)?;
        ensure!(
            spec.native.weight_bytes == encoder.weights,
            "GLM Flash RTX tower differs from admission"
        );
        Ok(Some(Self {
            rank,
            staging: spec.push_host_staging()?,
        }))
    }

    pub(super) fn host_bytes(self) -> Result<usize> {
        // Unlike target post-Done transforms, vision widens during consumption.
        ring_bytes()?
            .checked_add(self.staging.bytes()?)
            .context("GLM Flash tower staging overflow")
    }

    pub(super) fn validate(
        tower: Option<Self>,
        devices: &[Device<'_>],
        media: &Records,
    ) -> Result<()> {
        ensure!(
            media.host_operands.is_empty()
                && media.peer_copies.is_empty()
                && media.finishes.is_empty(),
            "unexpected GLM Flash tower records"
        );
        let Some(tower) = tower else {
            ensure!(
                media.operands.is_empty() && media.steps.is_empty() && media.media.is_empty(),
                "unexpected GLM Flash RTX tower"
            );
            return Ok(());
        };
        let device = devices.get(tower.rank).context("GLM Flash RTX tower outside the launch's cards")?.id;
        ensure!(
            media.media.len() == 1
                && !media.operands.is_empty()
                && media.operands.iter().all(|o| o.device == device)
                && media.steps.iter().all(|s| s.device == device),
            "missing or misplaced GLM Flash RTX tower"
        );
        Ok(())
    }

    pub(super) fn land(
        self,
        view: &CheckpointView,
        device: Device<'_>,
        media: Records,
    ) -> Result<()> {
        let policy = PushPolicy::for_snapshot(view.snapshot())?;
        let (push, dense) = policy
            .plan(|| {
                let dense = dense::plan_records(view.snapshot(), media, &[device], 0)?;
                ensure!(
                    dense.0.len() == 1 && dense.0[0].host_staging == self.staging,
                    "GLM Flash tower staging changed after admission"
                );
                Ok((
                    CoordinatorPush::prepare_alone_view(view, None, 1, None)?,
                    dense,
                ))
            })?
            .context("GLM Flash tower requires push delivery")?;
        let (received, ()) = push.receive_with(vec![device], None, 0, Some(Ok(dense)), || ());
        policy
            .committed(received)?
            .context("GLM Flash tower failed to commit")?;
        Ok(())
    }
}
