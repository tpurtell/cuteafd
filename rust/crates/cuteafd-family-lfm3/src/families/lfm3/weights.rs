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
use cuteafd_engine::elastic::{LaunchGate, LaunchKind};
use cuteafd_ffi::{CuteafdDeviceBuffer, CuteafdHostBuffer, NativeLibrary, PinnedBytes};
use cuteafd_loader_lfm3::{families::lfm3::weights::RankWeights, families::lfm3::Config, families::lfm3::ModelWeights};
use cuteafd_loader_placement::{plan::Checkpoint, serving_capacity::WeightArenaLayout, shared::dense_read::MountLoad};
use std::ffi::c_void;
use std::rc::Rc;
use std::sync::Arc;

/// Default H2D chunk size for elastic sidecar weight uploads (32 MiB per chunk, yielding
/// ~57.8 GB/s on SM120 while letting `LaunchGate` preempt between chunks).
pub const ELASTIC_H2D_CHUNK_BYTES: usize = 32 << 20;

/// Pinned host mirror of LFM3's packed rank-0 weights (`Space::Pinned`, tagged
/// `sidecar/lfm3/host-weights`). Loaded once at startup and streamed into `sidecar_va["lfm3"]`
/// in 32 MiB chunks under a generation-bound `LaunchGate` guard on each cold wake.
pub struct PinnedWeightMirror {
    layout: WeightArenaLayout,
    pinned: PinnedBytes,
}

impl PinnedWeightMirror {
    /// Compute LFM3's exact packed weight arena layout from checkpoint headers on CPU (0 GPU memory).
    pub fn plan_layout(checkpoint: &Checkpoint, rank: usize, world: usize) -> Result<WeightArenaLayout> {
        let cfg = Config::parse(checkpoint)?;
        let native = ModelWeights::open(&cfg, checkpoint)?.rank_weights(checkpoint, rank, world)?;
        Ok(native.arena)
    }

    /// Load LFM3's packed weights ONCE from checkpoint shards into a pinned host mirror
    /// (`Space::Pinned`, `sidecar/lfm3/host-weights`) and enforce FC1 `w1`/`w3` `input_scale`
    /// bitwise equality on CPU.
    pub fn load(
        library: &NativeLibrary,
        checkpoint: &Checkpoint,
        rank: usize,
        world: usize,
    ) -> Result<Self> {
        let cfg = Config::parse(checkpoint)?;
        let RankWeights {
            sources,
            slices,
            arena: layout,
        } = ModelWeights::open(&cfg, checkpoint)?.rank_weights(checkpoint, rank, world)?;
        let mut pinned = library.pinned_bytes(
            layout.bytes(),
            crate::shared::memory::Tag::weights("sidecar/lfm3/host-weights"),
        )?;
        let dst = pinned.bytes_mut();
        for (name, members) in sources {
            let view = layout
                .view(&name)
                .with_context(|| format!("missing LFM3 arena view {name}"))?;
            let view_start = view.offset();
            let extent = view.bytes();
            let mut at = 0usize;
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
                    rect.read(&mut dst[view_start + at..view_start + at + size])?;
                    at += size;
                }
            }
            ensure!(
                at == extent,
                "{name}: mounted sources ({at} B) do not cover resident pinned view ({extent} B)"
            );
        }
        // Calibrated FC1 quantizes its input once for gate and up. Enforce bitwise identity on CPU.
        for layer in 0..cfg.layer_types.len() {
            let r1 = Rect::tensor(
                checkpoint,
                &format!("model.layers.{layer}.feed_forward.w1.input_scale"),
                None,
                None,
            )?;
            let r3 = Rect::tensor(
                checkpoint,
                &format!("model.layers.{layer}.feed_forward.w3.input_scale"),
                None,
                None,
            )?;
            ensure!(
                r1.bytes() == 4 && r3.bytes() == 4,
                "LFM3 layer {layer} w1/w3 input_scale must be 4 bytes"
            );
            let mut b1 = [0u8; 4];
            let mut b3 = [0u8; 4];
            r1.read(&mut b1)?;
            r3.read(&mut b3)?;
            ensure!(
                b1 == b3,
                "LFM3 layer {layer} w1/w3 input_scale mismatch ({b1:?} != {b3:?})"
            );
        }
        Ok(Self { layout, pinned })
    }

    pub fn layout(&self) -> &WeightArenaLayout {
        &self.layout
    }

    pub fn bytes(&self) -> usize {
        self.layout.bytes()
    }

    /// Stream the pinned weight mirror into `dst_base` inside `sidecar_va["lfm3"]` in
    /// `chunk_bytes` (default 32 MiB) chunks on `stream`, acquiring a fresh generation-bound
    /// `LaunchGate::try_enter(expected_gen, LaunchKind::Waking)` guard for EVERY chunk and
    /// checking both `deadline` and `stop_flag` before each chunk!
    #[allow(clippy::too_many_arguments)]
    pub fn upload_chunked_under_gate(
        &self,
        library: &NativeLibrary,
        device_id: i32,
        dst_base: CuteafdDeviceBuffer,
        stream: *mut c_void,
        gate: &Arc<LaunchGate>,
        expected_gen: u64,
        chunk_bytes: usize,
        deadline: std::time::Instant,
        stop_flag: &std::sync::atomic::AtomicBool,
    ) -> Result<()> {
        let total = self.layout.bytes();
        ensure!(
            dst_base.device_id == device_id
                && !dst_base.ptr.is_null()
                && dst_base.bytes >= total
                && chunk_bytes > 0,
            "invalid LFM3 elastic H2D upload target (dst_bytes={}, total={total}, chunk={chunk_bytes})",
            dst_base.bytes
        );
        let src_host = self.pinned.buffer();
        ensure!(
            !src_host.ptr.is_null() && src_host.bytes >= total,
            "LFM3 pinned weight mirror buffer smaller than layout ({} < {total})",
            src_host.bytes
        );
        let mut offset = 0usize;
        while offset < total {
            if stop_flag.load(std::sync::atomic::Ordering::Acquire) {
                anyhow::bail!("LFM3 H2D chunk aborted by sidecar shutdown at offset {offset}/{total}");
            }
            if std::time::Instant::now() >= deadline {
                anyhow::bail!("LFM3 H2D staging timed out before chunk at offset {offset}/{total}");
            }
            let len = (total - offset).min(chunk_bytes);
            // Register-first-then-check generation-bound guard per 32 MiB chunk (`claude #4679 B2`).
            let _guard = gate
                .try_enter(expected_gen, LaunchKind::Waking)
                .map_err(|e| anyhow::anyhow!("LFM3 H2D chunk aborted by LaunchGate: {e}"))?;
            let src_chunk = CuteafdHostBuffer {
                ptr: (src_host.ptr as usize + offset) as *mut c_void,
                bytes: len,
                flags: src_host.flags,
            };
            let dst_chunk = CuteafdDeviceBuffer {
                ptr: (dst_base.ptr as usize + offset) as *mut c_void,
                bytes: len,
                ..dst_base
            };
            // SAFETY: `_guard` prevents `cuMemUnmap(sidecar_va)` while this async H2D memcpy
            // is enqueued, `self.pinned` outlives the fenced wake stream, and bounds were verified.
            unsafe {
                library.copy_host_buffer_h2d_async(dst_chunk, src_chunk, len, stream)?;
            }
            offset += len;
        }
        Ok(())
    }
}

pub struct Weights<'a> {
    arena: DeviceWeightArena<'a>,
}

impl<'a> Weights<'a> {
    /// Construct LFM3 weight views over a fixed slice of `sidecar_va["lfm3"]` with ZERO GPU
    /// allocations and ZERO GPU memory touches while `Cold`.
    pub fn from_external_backing(
        device: Device<'a>,
        backing: Rc<Allocation<'a>>,
        layout: WeightArenaLayout,
    ) -> Result<Self> {
        let arena = DeviceWeightArena::from_external_backing(
            device,
            backing,
            layout,
            ArenaTag::weights("lfm3/target"),
        )?;
        Ok(Self { arena })
    }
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
        qkvg: Allocation<'a>,
        q_norm: Allocation<'a>,
        k_norm: Allocation<'a>,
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
                Operator::Gqa { qkvg, q_norm, k_norm, output, .. } => {
                    qkvg.inventory(inv, &format!("{prefix}.attn.qkvg_proj"))?;
                    q_norm.inventory(inv, &format!("{prefix}.attn.q_norm"))?;
                    k_norm.inventory(inv, &format!("{prefix}.attn.k_norm"))?;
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
        use cuteafd_loader_lfm3::families::lfm3::Layer;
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
                    qkvg: get("self_attn.qkvg_proj")?,
                    q_norm: get("self_attn.q_norm")?,
                    k_norm: get("self_attn.k_norm")?,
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
