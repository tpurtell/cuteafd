//! Per-rank Ergo coordinator weight layout and globals, shared between planner and runtime.
//!
//! Head-split TP2 splits attention queries (32 Q / 4 KV per GPU), dense layer 0
//! up/down, and MoE shared experts (`shared_up_proj` Output, `shared_down_proj` Input).
//! Embeddings stay whole on GPU 0 (or on `Location::PINNED` under `HostPinned`), and
//! routed per-expert output norm scales (`[256, 8192]` F32) reside once on GPU 0
//! where Spark/TP partial combine runs.
use super::{
    core::{CoreInventory, CoreSplit, NativeLayout, PREFIX},
    ErgoConfig,
};
use crate::{
    formats::{dense_trellis::TrellisSide, trellis_core::CoreWeightLayout},
    placement::planner::EmbeddingHome,
};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

/// Complete resident coordinator arena for one rank (`0` or `1`).
pub fn coordinator_arena(
    rank: usize,
    ranks: usize,
    global: &GlobalLayout,
    layers: &[&LayerLayout],
    embedding: EmbeddingHome,
) -> Result<crate::serving_capacity::WeightArenaLayout> {
    ensure!(matches!(ranks, 1 | 2) && rank < ranks, "Ergo arena rank {rank} of {ranks}");
    let mut tensors = vec![("global.final_norm".to_owned(), global.final_norm)];
    if rank == 0 && embedding == EmbeddingHome::Device(0) {
        tensors.push(("embedding.table".into(), global.embedding));
    }
    if rank + 1 == ranks {
        if let Some(head) = &global.head {
            tensors.extend(head.arena_tensors(&head.stem)?);
        } else if let Some(head) = &global.head_native {
            let extents = head.allocation_extents()?;
            tensors.push((format!("{}.values", head.stem), usize::try_from(extents[0])?));
            if head.fp8 {
                tensors.push((format!("{}.scales", head.stem), usize::try_from(extents[1])?));
            }
        } else {
            tensors.push(("global.head".into(), global.head_bf16));
        }
    }
    for (layer, layout) in layers.iter().enumerate() {
        tensors.extend(
            layout
                .operands
                .iter()
                .map(|(name, bytes)| (format!("layers.{layer}.{name}"), *bytes)),
        );
        for core in layout.core.values() {
            tensors.extend(core.arena_tensors(&core.stem)?);
        }
        for native in layout.native.values() {
            let [n, k] = native.shape;
            tensors.push((
                format!("{}.values", native.stem),
                n.checked_mul(k)
                    .and_then(|bytes| bytes.checked_mul(if native.fp8 { 1 } else { 2 }))
                    .context("Ergo native arena values overflow")?,
            ));
            if native.fp8 {
                tensors.push((
                    format!("{}.scales", native.stem),
                    n.div_ceil(128)
                        .checked_mul(k.div_ceil(128))
                        .and_then(|bytes| bytes.checked_mul(4))
                        .context("Ergo native arena scales overflow")?,
                ));
            }
        }
    }
    crate::serving_capacity::WeightArenaLayout::new(format!("ergo/coordinator/{rank}"), tensors)
}

/// One rank's operands of one layer: fixed non-quantized tensors plus EXL3 or native core projections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerLayout {
    pub operands: BTreeMap<&'static str, usize>,
    pub core: BTreeMap<&'static str, CoreWeightLayout>,
    pub native: BTreeMap<&'static str, NativeLayout>,
}

impl LayerLayout {
    pub fn bytes(&self) -> Result<usize> {
        let native = self
            .native
            .values()
            .map(|layout| {
                layout
                    .bytes()
                    .and_then(|bytes| usize::try_from(bytes).context("Ergo native weight extent"))
            })
            .collect::<Result<Vec<_>>>()?;
        self.operands
            .values()
            .copied()
            .chain(self.core.values().map(|c| c.bytes))
            .chain(native)
            .try_fold(0usize, |n, b| n.checked_add(b).context("Ergo layer weight extent overflow"))
    }

    pub fn ranks(cfg: &ErgoConfig, layer: usize, ranks: usize, core: &CoreInventory) -> Result<Vec<Self>> {
        ensure!(
            layer < cfg.layers
                && matches!(ranks, 1 | 2)
                && cfg.heads % ranks == 0
                && cfg.kv_heads % ranks == 0,
            "Ergo layer layout: layer {layer} of {}, ranks {ranks}",
            cfg.layers
        );
        let (h, d) = (cfg.hidden, cfg.head_dim);
        let q = cfg.heads * d / ranks;
        let qkv_rows = (cfg.heads + 2 * cfg.kv_heads) * d / ranks;
        let root = format!("{PREFIX}{layer}");
        (0..ranks)
            .map(|rank| {
                let mut operands = BTreeMap::new();
                let mut cores = BTreeMap::new();
                let mut native = BTreeMap::new();
                let mut matrix = |name: &'static str,
                                  stem: &str,
                                  n: usize,
                                  k: usize,
                                  split: Option<CoreSplit>|
                 -> Result<()> {
                    match core.projections.get(&format!("{root}.{stem}")) {
                        Some(projection) => {
                            ensure!(
                                Some(projection.split) == split,
                                "{root}.{stem}: inventory split {:?} differs from layout {:?}",
                                projection.split,
                                split
                            );
                            let side = match (split, ranks) {
                                (Some(CoreSplit::Input), 2) => TrellisSide::Input,
                                _ => TrellisSide::Output,
                            };
                            let (r, w) = if split.is_some() && ranks == 2 {
                                (rank, 2)
                            } else {
                                (0, 1)
                            };
                            cores.insert(name, CoreWeightLayout::new(projection, side, r, w)?);
                        }
                        None => {
                            if let Some(projection) = core.native.get(&format!("{root}.{stem}")) {
                                ensure!(
                                    Some(projection.split) == split,
                                    "Ergo native projection split differs from layout"
                                );
                                native.insert(
                                    name,
                                    NativeLayout {
                                        stem: format!("{root}.{stem}"),
                                        shape: [n, k],
                                        fp8: projection.fp8,
                                        rank,
                                        ranks,
                                        split: projection.split,
                                    },
                                );
                            } else {
                                operands.insert(name, n * k * 2);
                            }
                        }
                    }
                    Ok(())
                };
                matrix("attn.wqkv", "attention.wqkv", qkv_rows, h, Some(CoreSplit::Output))?;
                matrix("attn.wo", "attention.wo", h, q, Some(CoreSplit::Input))?;
                if cfg.dense[layer] {
                    matrix(
                        "ffn.up",
                        "feed_forward.up",
                        cfg.dense_intermediate / ranks,
                        h,
                        Some(CoreSplit::Output),
                    )?;
                    matrix(
                        "ffn.down",
                        "feed_forward.down",
                        h,
                        cfg.dense_intermediate / ranks,
                        Some(CoreSplit::Input),
                    )?;
                } else {
                    matrix(
                        "moe.shared_up",
                        "feed_forward.shared_up_proj",
                        cfg.shared_intermediate / ranks,
                        h,
                        Some(CoreSplit::Output),
                    )?;
                    matrix(
                        "moe.shared_down",
                        "feed_forward.shared_down_proj",
                        h,
                        cfg.shared_intermediate / ranks,
                        Some(CoreSplit::Input),
                    )?;
                    operands.insert("moe.router", cfg.hidden * cfg.experts * 2);
                    operands.insert("moe.router_bias", cfg.experts * 4);
                    operands.insert("moe.shared_expert_output_norm", h * 4);
                    if rank == 0 {
                        operands.insert("moe.expert_output_norm", cfg.experts * h * 4);
                    }
                }
                operands.insert("attn.q_norm", d * 4);
                operands.insert("attn.k_norm", d * 4);
                for norm in [
                    "norm.attention",
                    "norm.ffn",
                    "norm.post_attention",
                    "norm.post_ffn",
                ] {
                    operands.insert(norm, h * 4);
                }
                for gate in [
                    "gate.attention.b",
                    "gate.attention.r",
                    "gate.ffn.b",
                    "gate.ffn.r",
                ] {
                    operands.insert(gate, h * 4);
                }
                Ok(Self {
                    operands,
                    core: cores,
                    native,
                })
            })
            .collect()
    }
}

pub fn native_mount_load<'a>(
    layouts: impl IntoIterator<Item = &'a NativeLayout>,
) -> Result<crate::shared::dense_read::MountLoad> {
    use crate::shared::dense_read::{MountLoad, ReadBatch, STEP_BYTES};
    let mut mount = MountLoad::default();
    for layout in layouts {
        let [n, k] = layout.shape;
        let source_k = k
            .checked_mul(if layout.split == CoreSplit::Input {
                layout.ranks
            } else {
                1
            })
            .context("Ergo native source width overflow")?;
        let batch = ReadBatch::new(
            n,
            source_k.checked_mul(2).context("Ergo native row overflow")?,
            k.checked_mul(2).context("Ergo native packed row overflow")?,
            STEP_BYTES,
        )?;
        let mut load = MountLoad::read(batch);
        if layout.fp8 {
            load.pinned_tables = cuteafd_ffi::programs::fp8_load_table_bytes(batch.rows, 1)? as u64;
        }
        mount.merge(load);
    }
    Ok(mount)
}

/// Global weights: F32 tok_embeddings (`8.000 GiB`), F32 final norm, and the BF16/FP8/EXL3 head.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlobalLayout {
    pub embedding: usize,
    pub final_norm: usize,
    pub head: Option<CoreWeightLayout>,
    pub head_native: Option<NativeLayout>,
    pub head_bf16: usize,
}

impl GlobalLayout {
    pub fn new(cfg: &ErgoConfig, core: &CoreInventory) -> Result<Self> {
        let head = core
            .get_weight(super::core::HEAD)
            .map(|p| CoreWeightLayout::new(p, TrellisSide::Output, 0, 1))
            .transpose()?;
        let head_native = core.native.get(super::core::HEAD).map(|p| NativeLayout {
            stem: super::core::HEAD.into(),
            shape: p.shape,
            fp8: p.fp8,
            rank: 0,
            ranks: 1,
            split: CoreSplit::Whole,
        });
        Ok(Self {
            embedding: cfg.vocab_size * cfg.hidden * 4,
            final_norm: cfg.hidden * 4,
            head_bf16: if head.is_some() || head_native.is_some() {
                0
            } else {
                cfg.vocab_size * cfg.hidden * 2
            },
            head,
            head_native,
        })
    }

    pub fn head_bytes(&self) -> usize {
        self.head
            .as_ref()
            .map(|h| h.bytes)
            .or_else(|| {
                self.head_native
                    .as_ref()
                    .map(|h| h.bytes().expect("validated head extent") as usize)
            })
            .unwrap_or(self.head_bf16)
    }

    pub fn stored_head_outputs(&self, logical: usize) -> usize {
        self.head
            .as_ref()
            .map(|h| h.shape[0])
            .or_else(|| self.head_native.as_ref().map(|h| h.shape[0]))
            .unwrap_or(logical)
    }
}

pub type ProjectionKey = (usize, usize, usize, &'static str, usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum ProjectionOutput {
    Bf16,
    F32,
}

pub fn projection_key(layout: &CoreWeightLayout) -> ProjectionKey {
    (
        layout.shape[1],
        layout.shape[0],
        match layout.side {
            TrellisSide::Output => 1,
            TrellisSide::Input => 2,
        },
        match layout.codebook {
            crate::formats::exl3_storage::Exl3Codebook::Mcg => "mcg",
            crate::formats::exl3_storage::Exl3Codebook::Mul1 => "mul1",
        },
        layout.bits,
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeRequest {
    pub layout: NativeLayout,
    pub output: ProjectionOutput,
}

impl NativeRequest {
    pub fn new(layout: NativeLayout) -> Self {
        let output = if layout.ranks > 1 && layout.split == CoreSplit::Input {
            ProjectionOutput::F32
        } else {
            ProjectionOutput::Bf16
        };
        Self { layout, output }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankProjections {
    pub programs: BTreeMap<(ProjectionKey, ProjectionOutput), usize>,
    pub scratch: Option<crate::formats::trellis_core::ProjectionScratchLayout>,
    pub native: Vec<NativeRequest>,
    pub native_rows: usize,
    pub native_head: Option<NativeLayout>,
    pub native_programs: crate::placement::planner::native_attention::NativePrograms,
}

impl RankProjections {
    pub fn include_native_programs(&self, programs: &mut crate::placement::inventory::ProgramSet) {
        if self.native_programs.programs.is_empty() {
            return;
        }
        programs.names.extend(self.native_programs.programs.iter().cloned());
        programs.names.sort();
        programs.names.dedup();
    }

    pub fn validate_native_owners(
        &self,
        actual: &[NativeRequest],
        rows: usize,
    ) -> Result<(), crate::placement::planner::Refusal> {
        let invalid = |detail: &str| {
            crate::placement::planner::Refusal::InvalidFact(format!(
                "Ergo native owner contract: {detail}"
            ))
        };
        if rows != self.native_rows {
            return Err(invalid("row ceiling differs from admission"));
        }
        let by_stem = |owners: &[NativeRequest]| -> Result<BTreeMap<String, NativeRequest>> {
            let mut map = BTreeMap::new();
            for owner in owners {
                ensure!(
                    map.insert(owner.layout.stem.clone(), owner.clone()).is_none(),
                    "duplicate Ergo native owner {}",
                    owner.layout.stem
                );
            }
            Ok(map)
        };
        let expected = by_stem(&self.native).map_err(|_| invalid("duplicate admitted owner"))?;
        let actual = by_stem(actual).map_err(|_| invalid("duplicate actual owner"))?;
        if expected != actual {
            return Err(invalid(
                "shape, storage, output or ownership differs from admission",
            ));
        }
        Ok(())
    }
}

pub fn projections_with_manifest(
    cfg: &ErgoConfig,
    core: &CoreInventory,
    ranks: usize,
    rows: usize,
    manifest: Option<&crate::placement::inventory::ProgramsManifest>,
) -> Result<Vec<RankProjections>> {
    use crate::placement::planner::native_attention::{NativeProgram, NativePrograms};
    ensure!(
        rows > 0 && rows <= i32::MAX as usize,
        "Ergo projection row ceiling outside signed launch domain"
    );
    let mut out = vec![
        RankProjections {
            programs: BTreeMap::new(),
            scratch: None,
            native: Vec::new(),
            native_rows: rows,
            native_head: None,
            native_programs: NativePrograms::resolve(&[], rows, manifest)?,
        };
        ranks
    ];
    for layer in 0..cfg.layers {
        for (rank, layout) in LayerLayout::ranks(cfg, layer, ranks, core)?
            .into_iter()
            .enumerate()
        {
            for weight in layout.native.values() {
                out[rank].native.push(NativeRequest::new(weight.clone()));
            }
            for weight in layout.core.values() {
                let dtype = if weight.side == TrellisSide::Input {
                    ProjectionOutput::F32
                } else {
                    ProjectionOutput::Bf16
                };
                *out[rank]
                    .programs
                    .entry((projection_key(weight), dtype))
                    .or_insert(rows) = rows;
            }
        }
    }
    let global = GlobalLayout::new(cfg, core)?;
    if let Some(head) = global.head {
        out[ranks - 1]
            .programs
            .insert((projection_key(&head), ProjectionOutput::F32), rows.min(64));
    }
    out[ranks - 1].native_head = global.head_native;
    for rank in &mut out {
        let requests = rank
            .native
            .iter()
            .map(|request| NativeProgram {
                layout: &request.layout,
                output: match request.output {
                    ProjectionOutput::Bf16 => cuteafd_ffi::draft_projection::ProjectionOutput::Bf16,
                    ProjectionOutput::F32 => cuteafd_ffi::draft_projection::ProjectionOutput::F32,
                },
            })
            .collect::<Vec<_>>();
        rank.native_programs = NativePrograms::resolve(&requests, rows, manifest)?;
        if let Some(head) = &rank.native_head {
            let selected = NativePrograms::resolve(
                &[NativeProgram {
                    layout: head,
                    output: cuteafd_ffi::draft_projection::ProjectionOutput::F32,
                }],
                64,
                manifest,
            )?;
            rank.native_programs.programs.extend(selected.programs);
            rank.native_programs.programs.sort();
            rank.native_programs.programs.dedup();
            rank.native_programs.fp8_scratch_bytes =
                rank.native_programs.fp8_scratch_bytes.max(selected.fp8_scratch_bytes);
        }
        let mut merged: Option<crate::formats::trellis_core::ProjectionScratchLayout> = None;
        for (&((k, n, side, _, bits), _), &program_rows) in &rank.programs {
            let fused =
                crate::formats::trellis_core::ProjectionScratchLayout::has_fused_k8_route(
                    k, n, side, bits,
                );
            let mut layout =
                crate::formats::trellis_core::ProjectionScratchLayout::new_with_fused(
                    k, n, program_rows, fused,
                )?;
            layout.rows = rows;
            match &mut merged {
                Some(m) => m.merge(&layout)?,
                None => merged = Some(layout),
            }
        }
        rank.scratch = merged;
    }
    Ok(out)
}
