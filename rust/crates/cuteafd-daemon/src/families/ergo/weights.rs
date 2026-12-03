//! Checkpoint-backed coordinator operands. Both mount and startup push replay
//! these records into the identical E1 arena views.
use crate::shared::{
    dense_trellis::{CoreWeightLayout, CoreWeights},
    experts::rtx::{
        dense::{self, DenseLoad, Job, Operand, Rect, Step},
        push::PushPolicy,
    },
    fp8_linear::Fp8Scales,
    memory::{
        device::{Allocation, Device},
        weight_arena::DeviceWeightArena,
        DeviceAllocation, HostLanding, ResidentWeight,
    },
    native_attention::{attention_records_rows, AttentionRecord},
};
use anyhow::{ensure, Context, Result};
use cuteafd_core::{memory_layout::ArenaTag, DType};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::{
    families::ergo::{
        core::{self, CoreSplit, NativeLayout},
        weight_layout::{GlobalLayout, LayerLayout},
        ErgoConfig,
    },
    placement::planner::EmbeddingHome,
    plan::{checkpoint::ProjectionStorage, Checkpoint},
};
use std::{collections::BTreeMap, ffi::c_void, ops::Range};

pub(crate) enum Projection<'a> {
    Bf16(Allocation<'a>),
    BlockFp8 {
        values: Allocation<'a>,
        scales: Allocation<'a>,
    },
    Trellis(CoreWeights<'a>),
}

pub(crate) struct Layer<'a> {
    pub operands: BTreeMap<&'static str, Allocation<'a>>,
    pub matrices: BTreeMap<&'static str, Projection<'a>>,
}

pub(crate) struct RankWeights<'a> {
    pub embedding: Option<ResidentWeight<'a>>,
    pub final_norm: Allocation<'a>,
    pub head: Option<Projection<'a>>,
    pub layers: Vec<Layer<'a>>,
}

fn exact_rect(checkpoint: &Checkpoint, name: &str, dtype: DType, shape: &[usize]) -> Result<Rect> {
    let header = checkpoint
        .header(name)
        .with_context(|| format!("missing {name}"))?;
    ensure!(
        header.dtype == dtype && header.shape == shape,
        "{name}: expected {dtype:?} {shape:?}, found {:?} {:?}",
        header.dtype,
        header.shape
    );
    Rect::tensor(checkpoint, name, None, None)
}

fn qkv_bands(cfg: &ErgoConfig, rank: usize, ranks: usize) -> Result<[Range<usize>; 3]> {
    ensure!(
        matches!(ranks, 1 | 2)
            && rank < ranks
            && cfg.heads % ranks == 0
            && cfg.kv_heads % ranks == 0,
        "invalid Ergo QKV head split"
    );
    let q = cfg.heads * cfg.head_dim;
    let kv = cfg.kv_heads * cfg.head_dim;
    Ok([(0, q), (q, kv), (q + kv, kv)].map(|(base, total)| {
        let width = total / ranks;
        base + rank * width..base + (rank + 1) * width
    }))
}

fn part(buffer: Buffer, offset: usize, bytes: usize) -> Result<Buffer> {
    ensure!(
        offset
            .checked_add(bytes)
            .is_some_and(|end| end <= buffer.bytes),
        "weight band outside owner"
    );
    Ok(Buffer {
        ptr: buffer.ptr.wrapping_byte_add(offset),
        bytes,
        ..buffer
    })
}

/// Staging is a bounded K stripe packed in checkpoint [K,N] order. Its
/// destination stride uses the whole rank-local K even for a partial stripe.
fn input_major_records(
    checkpoint: &Checkpoint,
    source: &str,
    dtype: DType,
    layout: &NativeLayout,
    values: Buffer,
    scales: Option<Buffer>,
) -> Result<Vec<AttentionRecord>> {
    let [n, k] = layout.shape;
    ensure!(
        layout.rank < layout.ranks && matches!(layout.ranks, 1 | 2),
        "invalid native rank"
    );
    let (n0, full_n) = if layout.split == CoreSplit::Output {
        (n * layout.rank, n * layout.ranks)
    } else {
        (0, n)
    };
    let (k0, full_k) = if layout.split == CoreSplit::Input {
        (k * layout.rank, k * layout.ranks)
    } else {
        (0, k)
    };
    ensure!(
        n % 128 == 0 && k % 128 == 0 && layout.fp8 == scales.is_some(),
        "invalid input-major rank owner"
    );
    let mut records = Vec::new();
    let mut plane =
        |name: &str, ty: DType, element: usize, block: usize, dst: Buffer| -> Result<()> {
            let whole = exact_rect(
                checkpoint,
                name,
                ty.clone(),
                &[full_k / block, full_n / block],
            )?;
            let local = Rect {
                rows: k0 / block..(k0 + k) / block,
                cols: n0 / block * element..(n0 + n) / block * element,
                ..whole
            };
            let unit = if ty == DType::Bf16 { 128 } else { 1 };
            for (rects, span) in dense::windows(&[local], unit)? {
                let job = if ty == DType::Bf16 {
                    Job::InputMajorBf16 {
                        n,
                        k,
                        k0: span.start,
                        rows: span.len(),
                        dst,
                        scales,
                    }
                } else {
                    Job::TransposeWindow {
                        n: n / block,
                        k: k / block,
                        k0: span.start,
                        rows: span.len(),
                        element,
                        dst,
                    }
                };
                records.push(AttentionRecord::Step(Step {
                    device: dst.device_id,
                    rects,
                    jobs: vec![job],
                }));
            }
            Ok(())
        };
    match dtype {
        DType::Bf16 => plane(source, dtype, 2, 1, values)?,
        DType::F8E4M3 => {
            ensure!(
                !checkpoint.converts_to_fp8(source),
                "refuse repeated FP8 conversion"
            );
            let selected = checkpoint.projection(&layout.stem)?;
            let grid =
                cuteafd_loader::formats::native_attention::fp8_scale(&selected, &layout.stem)?;
            plane(source, dtype, 1, 1, values)?;
            plane(
                &grid.meta.name,
                DType::F32,
                4,
                128,
                scales.context("missing E4M3 scale grid")?,
            )?;
        }
        _ => anyhow::bail!("{source}: unsupported input-major storage {dtype:?}"),
    }
    Ok(records)
}

fn native_records(
    checkpoint: &Checkpoint,
    cfg: &ErgoConfig,
    layout: &NativeLayout,
    values: Buffer,
    scales: Option<Buffer>,
) -> Result<Vec<AttentionRecord>> {
    let selected = checkpoint.projection(&layout.stem)?;
    let ProjectionStorage::Native { ref dtype, .. } = selected.storage else {
        anyhow::bail!("expected native {}", layout.stem)
    };
    let name = if checkpoint.contains_tensor(&layout.stem) {
        layout.stem.clone()
    } else {
        format!("{}.weight", layout.stem)
    };
    if core::source_input_major(&layout.stem) {
        return input_major_records(checkpoint, &name, dtype.clone(), layout, values, scales);
    }
    let mode = checkpoint.projection_view(&layout.stem);
    let role = core::fp8_role(cfg, &name);
    if layout.stem.ends_with(".attention.wqkv") {
        let bands = qkv_bands(cfg, layout.rank, layout.ranks)?;
        let k = layout.shape[1];
        let mut out = Vec::new();
        let mut start = 0;
        for rows in bands {
            let local = NativeLayout {
                shape: [rows.len(), k],
                ..layout.clone()
            };
            let width = k * if layout.fp8 { 1 } else { 2 };
            let plane = part(values, start * width, rows.len() * width)?;
            let grid = scales
                .map(|s| {
                    part(
                        s,
                        start / 128 * (k / 128) * 4,
                        rows.len() / 128 * (k / 128) * 4,
                    )
                })
                .transpose()?;
            start += rows.len();
            out.extend(attention_records_rows(
                &checkpoint.snapshot,
                &selected,
                mode,
                &local,
                role,
                Fp8Scales::Amax,
                plane,
                grid,
                &name,
                Some(rows),
            )?);
        }
        ensure!(start == layout.shape[0], "fused QKV owner extent");
        Ok(out)
    } else {
        attention_records_rows(
            &checkpoint.snapshot,
            &selected,
            mode,
            layout,
            role,
            Fp8Scales::Amax,
            values,
            scales,
            &name,
            None,
        )
    }
}

struct Mount<'a, 'm> {
    cfg: &'m ErgoConfig,
    checkpoint: &'m Checkpoint,
    device: Device<'a>,
    rank: usize,
    ranks: usize,
    arena: &'m DeviceWeightArena<'a>,
    dense: &'m DenseLoad<'a>,
    stream: *mut c_void,
}

impl<'a> Mount<'a, '_> {
    fn land(&self, name: &str, rect: Rect) -> Result<Allocation<'a>> {
        let bytes = rect.bytes();
        let owner = self.arena.view(name, bytes)?;
        self.dense.operand(Operand {
            device: self.device.id,
            buffer: owner.buffer,
            lands: vec![(rect, 0)],
            bytes,
        })?;
        Ok(owner)
    }

    fn native(&self, layout: &NativeLayout) -> Result<Projection<'a>> {
        let extents = layout.allocation_extents()?;
        let (v, s) = match extents.as_slice() {
            &[v] if !layout.fp8 => (v, 0),
            &[v, s] if layout.fp8 => (v, s),
            _ => anyhow::bail!("{}: invalid native allocation extents", layout.stem),
        };
        let values = self
            .arena
            .view(&format!("{}.values", layout.stem), v.try_into()?)?;
        let scales = layout
            .fp8
            .then(|| {
                self.arena
                    .view(&format!("{}.scales", layout.stem), usize::try_from(s)?)
            })
            .transpose()?;
        for record in native_records(
            self.checkpoint,
            self.cfg,
            layout,
            values.buffer,
            scales.as_ref().map(|s| s.buffer),
        )? {
            match record {
                AttentionRecord::Operand(a) => self.dense.operand(a)?,
                AttentionRecord::Step(s) => self.dense.step(s, self.stream)?,
            }
        }
        Ok(match scales {
            Some(scales) => Projection::BlockFp8 { values, scales },
            None => Projection::Bf16(values),
        })
    }

    fn trellis(
        &self,
        layout: &cuteafd_loader::formats::trellis_core::CoreWeightLayout,
    ) -> Result<Projection<'a>> {
        let bands = layout
            .stem
            .ends_with(".attention.wqkv")
            .then(|| qkv_bands(self.cfg, self.rank, self.ranks))
            .transpose()?;
        let weights = CoreWeightLayout::from_shared(layout.clone()).load_recorded_bands(
            self.device,
            self.checkpoint,
            self.dense,
            self.stream,
            bands.as_ref().map(|b| b.as_slice()),
            |name, bytes| self.arena.view(name, bytes),
        )?;
        Ok(Projection::Trellis(weights))
    }

    fn layer(&self, index: usize, layout: &LayerLayout) -> Result<Layer<'a>> {
        let prefix = format!("layers.{index}");
        let cfg = self.cfg;
        let mut operands = BTreeMap::new();
        let mut matrices = BTreeMap::new();
        for (&name, &bytes) in &layout.operands {
            if name.starts_with("gate.") {
                continue;
            }
            let (leaf, shape) = match name {
                "attn.q_norm" => ("attention.q_norm.weight", vec![cfg.head_dim]),
                "attn.k_norm" => ("attention.k_norm.weight", vec![cfg.head_dim]),
                "norm.attention" => ("attention_norm.weight", vec![cfg.hidden]),
                "norm.post_attention" => ("post_attention_norm.weight", vec![cfg.hidden]),
                "norm.ffn" => ("ffn_norm.weight", vec![cfg.hidden]),
                "norm.post_ffn" => ("post_ffn_norm.weight", vec![cfg.hidden]),
                "moe.router_bias" => ("feed_forward.router_bias", vec![cfg.experts]),
                "moe.expert_output_norm" => (
                    "feed_forward.expert_output_norm.scale",
                    vec![cfg.experts, cfg.hidden],
                ),
                "moe.shared_expert_output_norm" => (
                    "feed_forward.shared_expert_output_norm.scale",
                    vec![cfg.hidden],
                ),
                "moe.router" => {
                    let stem = format!("{prefix}.feed_forward.gate_kernel");
                    let owner = self.arena.view(&format!("{prefix}.{name}"), bytes)?;
                    let shape = NativeLayout {
                        stem: stem.clone(),
                        shape: [cfg.experts, cfg.hidden],
                        fp8: false,
                        rank: 0,
                        ranks: 1,
                        split: CoreSplit::Whole,
                    };
                    for record in input_major_records(
                        self.checkpoint,
                        &stem,
                        DType::Bf16,
                        &shape,
                        owner.buffer,
                        None,
                    )? {
                        let AttentionRecord::Step(step) = record else {
                            anyhow::bail!("missing router transpose")
                        };
                        self.dense.step(step, self.stream)?;
                    }
                    operands.insert(name, owner);
                    continue;
                }
                _ => anyhow::bail!("unclassified Ergo operand {prefix}.{name}"),
            };
            let rect = exact_rect(
                self.checkpoint,
                &format!("{prefix}.{leaf}"),
                DType::F32,
                &shape,
            )?;
            ensure!(rect.bytes() == bytes, "{prefix}.{name}: owner size");
            operands.insert(name, self.land(&format!("{prefix}.{name}"), rect)?);
        }
        for (leaf, b, r) in [
            (
                "post_attention_residual.scale",
                "gate.attention.b",
                "gate.attention.r",
            ),
            ("post_ffn_residual.scale", "gate.ffn.b", "gate.ffn.r"),
        ] {
            let source = exact_rect(
                self.checkpoint,
                &format!("{prefix}.{leaf}"),
                DType::F32,
                &[cfg.hidden],
            )?;
            let branch = self.arena.view(&format!("{prefix}.{b}"), source.bytes())?;
            let residual = self.arena.view(&format!("{prefix}.{r}"), source.bytes())?;
            self.dense.step(
                Step {
                    device: self.device.id,
                    rects: vec![source],
                    jobs: vec![Job::ErgoResidual {
                        branch: branch.buffer,
                        residual: residual.buffer,
                    }],
                },
                self.stream,
            )?;
            operands.insert(b, branch);
            operands.insert(r, residual);
        }
        ensure!(
            operands.len() == layout.operands.len(),
            "Ergo rank operand census"
        );
        for (&name, native) in &layout.native {
            matrices.insert(name, self.native(native)?);
        }
        for (&name, core) in &layout.core {
            ensure!(
                matrices.insert(name, self.trellis(core)?).is_none(),
                "duplicate rank matrix {name}"
            );
        }
        Ok(Layer { operands, matrices })
    }
}

impl<'a> RankWeights<'a> {
    pub(crate) fn load(
        device: Device<'a>,
        cfg: &ErgoConfig,
        checkpoint: &Checkpoint,
        rank: usize,
        ranks: usize,
        global: &GlobalLayout,
        layers: &[&LayerLayout],
        home: EmbeddingHome,
        arena: &DeviceWeightArena<'a>,
        dense: &DenseLoad<'a>,
        stream: *mut c_void,
    ) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2)
                && rank < ranks
                && layers.len() == cfg.layers
                && matches!(home, EmbeddingHome::Device(0) | EmbeddingHome::HostPinned),
            "Ergo coordinator rank owners"
        );
        device.run(|| {
            let mount = Mount {
                cfg,
                checkpoint,
                device,
                rank,
                ranks,
                arena,
                dense,
                stream,
            };
            let embedding = if rank == 0 {
                let rect = exact_rect(
                    checkpoint,
                    "tok_embeddings.weight",
                    DType::F32,
                    &[cfg.vocab_size, cfg.hidden],
                )?;
                ensure!(
                    rect.bytes() == global.embedding,
                    "Ergo FP32 embedding extent"
                );
                Some(match home {
                    EmbeddingHome::HostPinned => {
                        checkpoint.require_untied_embedding("tok_embeddings.weight")?;
                        let mut owner = ResidentWeight::new(
                            device.library,
                            global.embedding,
                            true,
                            ArenaTag::embedding("ergo/embedding"),
                        )?;
                        let ResidentWeight::Host {
                            ref mut storage, ..
                        } = owner
                        else {
                            unreachable!()
                        };
                        dense::host_operand(
                            dense::HostOperand {
                                device: device.id,
                                landing: HostLanding::new(storage),
                                rect,
                            },
                            PushPolicy::for_snapshot(&checkpoint.snapshot)?,
                        )?;
                        owner
                    }
                    _ => ResidentWeight::Device(DeviceAllocation::from_allocation(
                        mount.land("embedding.table", rect)?,
                    )),
                })
            } else {
                None
            };
            let final_norm = mount.land(
                "global.final_norm",
                exact_rect(checkpoint, "norm.weight", DType::F32, &[cfg.hidden])?,
            )?;
            let head = if rank + 1 < ranks {
                None
            } else if let Some(layout) = &global.head {
                Some(mount.trellis(layout)?)
            } else if let Some(layout) = &global.head_native {
                Some(mount.native(layout)?)
            } else {
                Some(Projection::Bf16(mount.land(
                    "global.head",
                    exact_rect(
                        checkpoint,
                        "output.weight",
                        DType::Bf16,
                        &[cfg.vocab_size, cfg.hidden],
                    )?,
                )?))
            };
            let layers = layers
                .iter()
                .enumerate()
                .map(|(i, layout)| mount.layer(i, layout))
                .collect::<Result<_>>()?;
            Ok(Self {
                embedding,
                final_norm,
                head,
                layers,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{os::unix::fs::FileExt, path::PathBuf};

    #[test]
    #[ignore = "reads installed official checkpoint headers and selected payload words"]
    fn official_rank_records_cover_vendor_qkv_bands_and_input_major_shared_weights() -> Result<()> {
        let path = PathBuf::from(std::env::var("ERGO_MXFP4_SNAPSHOT")?);
        let cfg = ErgoConfig::read(&path)?;
        let cp = Checkpoint::open(&path)?;
        let inventory = core::CoreInventory::from_checkpoint(&cfg, &cp)?;
        for ranks in [1, 2] {
            for layer in 0..cfg.layers {
                for (rank, layout) in LayerLayout::ranks(&cfg, layer, ranks, &inventory)?
                    .iter()
                    .enumerate()
                {
                    for matrix in layout.native.values() {
                        let owner = Buffer {
                            bytes: matrix.bytes()?.try_into()?,
                            ..Default::default()
                        };
                        let records = native_records(&cp, &cfg, matrix, owner, None)?;
                        if matrix.stem.ends_with(".wqkv") {
                            let q = cfg.heads / ranks * cfg.head_dim;
                            let kv = cfg.kv_heads / ranks * cfg.head_dim;
                            let full_q = cfg.hidden;
                            let full_kv = cfg.kv_heads * cfg.head_dim;
                            let mut consumed = 0;
                            for (record, (base, rows)) in records.iter().zip([
                                (rank * q, q),
                                (full_q + rank * kv, kv),
                                (full_q + full_kv + rank * kv, kv),
                            ]) {
                                let AttentionRecord::Operand(op) = record else {
                                    anyhow::bail!("QKV must land unchanged")
                                };
                                let [(rect, 0)] = op.lands.as_slice() else {
                                    anyhow::bail!("QKV band")
                                };
                                assert_eq!(rect.rows, base..base + rows);
                                assert_eq!(rect.cols, 0..cfg.hidden * 2);
                                assert_eq!(op.buffer.ptr as usize, consumed);
                                if layer == 0 {
                                    let mut actual = vec![0; rect.width()];
                                    rect.sub(0..1).read(&mut actual)?;
                                    let meta = cp.header(&rect.name).unwrap();
                                    let mut expected = vec![0; cfg.hidden * 2];
                                    std::fs::File::open(path.join(&cp.weight_map[&rect.name]))?
                                        .read_exact_at(
                                            &mut expected,
                                            meta.byte_offset + (base * cfg.hidden * 2) as u64,
                                        )?;
                                    assert_eq!(actual, expected);
                                }
                                consumed += op.bytes;
                            }
                            assert_eq!(records.len(), 3);
                            assert_eq!(consumed, owner.bytes);
                        }
                        if core::source_input_major(&matrix.stem) {
                            let mut placed = 0;
                            let [n, k] = matrix.shape;
                            for record in records {
                                let AttentionRecord::Step(s) = record else {
                                    anyhow::bail!("shared matrix needs transpose")
                                };
                                let [Job::InputMajorBf16 { k0, rows, .. }] = &s.jobs[..] else {
                                    anyhow::bail!("missing transpose")
                                };
                                assert_eq!(*k0, placed);
                                let r = &s.rects[0];
                                let (col, row) = if matrix.split == CoreSplit::Output {
                                    (rank * n, 0)
                                } else {
                                    (0, rank * k)
                                };
                                assert_eq!(r.cols, col * 2..(col + n) * 2);
                                assert_eq!(r.rows, row + placed..row + placed + rows);
                                placed += rows;
                            }
                            assert_eq!(placed, k);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}
