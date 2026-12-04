//! Rank-local native checkpoint mounts, with one immutable device arena.
use crate::shared::{
    experts::rtx::dense::{DenseLoad, Job, Operand, Rect, Step},
    memory::{
        device::{Allocation, Device, Stream},
        receipts::Inventory,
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

pub enum Operator<'a> {
    Conv {
        projection: Allocation<'a>,
        taps: Allocation<'a>,
        output: Allocation<'a>,
    },
    Gqa {
        sliding: bool,
        q: Allocation<'a>,
        k: Allocation<'a>,
        v: Allocation<'a>,
        q_norm: Allocation<'a>,
        k_norm: Allocation<'a>,
        gate: Allocation<'a>,
        output: Allocation<'a>,
    },
}
pub struct Block<'a> {
    pub operator: Operator<'a>,
    pub pre: Allocation<'a>,
    pub post: Allocation<'a>,
    pub ffn_pre: Allocation<'a>,
    pub ffn_post: Allocation<'a>,
    pub ffn: [Allocation<'a>; 6],
}
pub struct Target<'a> {
    pub embed: Allocation<'a>,
    pub final_norm: Allocation<'a>,
    pub blocks: Vec<Block<'a>>,
}

impl<'a> Target<'a> {
    pub fn inventory(&self, inv: &mut Inventory<'_>, rank: usize) -> Result<()> {
        self.embed.inventory(inv, &format!("r{rank}.embed"))?;
        self.final_norm.inventory(inv, &format!("r{rank}.final_norm"))?;
        for (layer, block) in self.blocks.iter().enumerate() {
            let prefix = format!("r{rank}.l{layer}");
            match &block.operator {
                Operator::Conv { projection, taps, output } => {
                    projection.inventory(inv, &format!("{prefix}.conv.in_proj"))?;
                    taps.inventory(inv, &format!("{prefix}.conv.conv"))?;
                    output.inventory(inv, &format!("{prefix}.conv.out_proj"))?;
                }
                Operator::Gqa { q, k, v, q_norm, k_norm, gate, output, .. } => {
                    q.inventory(inv, &format!("{prefix}.attn.q_proj"))?;
                    k.inventory(inv, &format!("{prefix}.attn.k_proj"))?;
                    v.inventory(inv, &format!("{prefix}.attn.v_proj"))?;
                    q_norm.inventory(inv, &format!("{prefix}.attn.q_norm"))?;
                    k_norm.inventory(inv, &format!("{prefix}.attn.k_norm"))?;
                    gate.inventory(inv, &format!("{prefix}.attn.gate_proj"))?;
                    output.inventory(inv, &format!("{prefix}.attn.o_proj"))?;
                }
            }
            block.pre.inventory(inv, &format!("{prefix}.pre"))?;
            block.post.inventory(inv, &format!("{prefix}.post"))?;
            block.ffn_pre.inventory(inv, &format!("{prefix}.ffn_pre"))?;
            block.ffn_post.inventory(inv, &format!("{prefix}.ffn_post"))?;
            for (slot, alloc) in block.ffn.iter().enumerate() {
                alloc.inventory(inv, &format!("{prefix}.ffn.{slot}"))?;
            }
        }
        Ok(())
    }
}
impl<'a> Weights<'a> {
    /// The resolved views retain their shared device backing independently.
    pub fn target(&self, cfg: &Config) -> Result<Target<'a>> {
        use cuteafd_loader::families::lfm3::Layer;
        let mut blocks = Vec::with_capacity(cfg.layer_types.len());
        for (index, kind) in cfg.layer_types.iter().enumerate() {
            let get = |name: &str| self.get(&format!("model.layers.{index}.{name}.weight"));
            let scale = |name: &str| {
                self.get(&format!(
                    "model.layers.{index}.feed_forward.{name}.weight_scale"
                ))
            };
            let operator = match kind {
                Layer::Conv => Operator::Conv {
                    projection: get("conv.in_proj")?,
                    taps: get("conv.conv")?,
                    output: get("conv.out_proj")?,
                },
                _ => Operator::Gqa {
                    sliding: *kind == Layer::SlidingAttention,
                    q: get("self_attn.q_proj")?,
                    k: get("self_attn.k_proj")?,
                    v: get("self_attn.v_proj")?,
                    q_norm: get("self_attn.q_norm")?,
                    k_norm: get("self_attn.k_norm")?,
                    gate: get("self_attn.gate_proj")?,
                    output: get("self_attn.o_proj")?,
                },
            };
            blocks.push(Block {
                operator,
                pre: get("operator_norm")?,
                post: get("post_operator_norm")?,
                ffn_pre: get("ffn_norm")?,
                ffn_post: get("post_ffn_norm")?,
                ffn: [
                    get("feed_forward.w1")?,
                    scale("w1")?,
                    get("feed_forward.w3")?,
                    scale("w3")?,
                    get("feed_forward.w2")?,
                    scale("w2")?,
                ],
            });
        }
        Ok(Target {
            embed: self.get("model.embed_tokens.weight")?,
            final_norm: self.get("model.embedding_norm.weight")?,
            blocks,
        })
    }
}
