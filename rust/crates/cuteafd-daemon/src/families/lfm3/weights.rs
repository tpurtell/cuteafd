//! Rank-local native checkpoint mounts, with one immutable device arena.
use crate::shared::{
    experts::rtx::dense::{DenseLoad, Job, Operand, Rect, Step},
    memory::{
        device::{Allocation, Device, Stream},
        weight_arena::DeviceWeightArena,
    },
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_loader::{
    families::lfm3::{weights::RankWeights, Config, ModelWeights},
    plan::Checkpoint,
    shared::dense_read::MountLoad,
};

pub struct Weights<'a> {
    arena: DeviceWeightArena<'a>,
}

impl<'a> Weights<'a> {
    pub fn get(&self, name: &str) -> Result<Allocation<'a>> {
        let view = self
            .arena
            .layout()
            .view(name)
            .with_context(|| format!("LFM3 weight {name} is absent"))?;
        self.arena.view(name, view.bytes())
    }

    pub fn load(
        device: Device<'a>,
        checkpoint: &Checkpoint,
        rank: usize,
        world: usize,
        stream: &Stream<'a>,
    ) -> Result<Self> {
        ensure!(
            device.id == stream.device.id,
            "LFM3 loading stream belongs to another GPU"
        );
        let cfg = Config::parse(checkpoint)?;
        let native = ModelWeights::open(&cfg, checkpoint)?.rank_weights(checkpoint, rank, world)?;
        let RankWeights {
            sources,
            slices,
            arena: layout,
        } = native;
        let arena = DeviceWeightArena::new(device, layout, ArenaTag::weights("lfm3/target"))?;
        let mut operands = Vec::with_capacity(sources.len());
        let mut receipt = MountLoad::default();
        for (name, members) in sources {
            let extent = arena
                .layout()
                .view(&name)
                .context("missing LFM3 arena view")?
                .bytes();
            let buffer = arena.view(&name, extent)?.buffer;
            let mut at = 0;
            let mut lands = Vec::new();
            for member in members {
                for span in &slices[&member] {
                    let rect = Rect::tensor(
                        checkpoint,
                        &member,
                        Some(span.rows.clone()),
                        Some(span.columns.clone()),
                    )?;
                    ensure!(
                        span.stride == rect.row_bytes,
                        "{member}: checkpoint stride changed"
                    );
                    let size = rect.bytes();
                    lands.push((rect, at));
                    at += size;
                }
            }
            ensure!(
                at == extent,
                "{name}: mounted sources do not cover the resident view"
            );
            let operand = Operand {
                device: device.id,
                buffer,
                lands,
                bytes: extent,
            };
            receipt.merge(operand.mount_load()?);
            operands.push(operand);
        }
        // Calibrated FC1 quantizes its input once for gate and up. Enforce the
        // kernel's bitwise identity contract before submitting either matrix.
        let mut checks = Vec::with_capacity(cfg.layer_types.len());
        for layer in 0..cfg.layer_types.len() {
            let rects = ["w1", "w3"]
                .into_iter()
                .map(|proj| {
                    Rect::tensor(
                        checkpoint,
                        &format!("model.layers.{layer}.feed_forward.{proj}.input_scale"),
                        None,
                        None,
                    )
                })
                .collect::<Result<Vec<_>>>()?;
            let step = Step {
                device: device.id,
                rects,
                jobs: vec![Job::Equal {
                    at: 0,
                    with: 4,
                    bytes: 4,
                }],
            };
            receipt.merge(step.mount_load()?);
            checks.push(step);
        }
        let mount = DenseLoad::mount(device.library);
        mount.admit_mount(receipt)?;
        for check in checks {
            mount.step(check, stream.raw)?;
        }
        for operand in operands {
            mount.operand(operand)?;
        }
        Ok(Self { arena })
    }
}
