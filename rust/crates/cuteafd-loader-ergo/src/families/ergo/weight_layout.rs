//! Per-rank Ergo coordinator weight layout and globals, shared between planner and runtime.
//!
//! Head-split TP2 splits attention queries (32 Q / 4 KV per GPU), dense layer 0
//! up/down, and MoE shared experts (`shared_up_proj` Output, `shared_down_proj` Input).
//! Embeddings stay whole on GPU 0 (or on `Location::PINNED` under `HostPinned`).
//! Routed per-expert output norm scales (`[256, 8192]` F32) reside on each rank
//! that combines routed partials: GPU 0 (onboarded TP partials) and the Spark
//! home, the rank whose intake the Spark replies land in.
use super::{
    core::{CoreInventory, CoreSplit, NativeLayout, PREFIX},
    ErgoConfig,
};
use cuteafd_loader_io::{formats::dense_trellis::TrellisSide};
use cuteafd_loader_placement::formats::{
    trellis_core::CoreWeightLayout,
    mul1_prefill::{self, Dense, Output, OwnerLayout, Precision},
};
use cuteafd_loader_placement::placement::planner::EmbeddingHome;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

/// Complete resident coordinator arena for one rank (`0` or `1`).
pub fn coordinator_arena(
    rank: usize,
    ranks: usize,
    global: &GlobalLayout,
    layers: &[&LayerLayout],
    embedding: EmbeddingHome,
) -> Result<cuteafd_loader_placement::serving_capacity::WeightArenaLayout> {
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
    cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(format!("ergo/coordinator/{rank}"), tensors)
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

    /// Layouts with the Spark home on GPU 0.
    pub fn ranks(cfg: &ErgoConfig, layer: usize, ranks: usize, core: &CoreInventory) -> Result<Vec<Self>> {
        Self::ranks_with_spark_home(cfg, layer, ranks, core, 0)
    }

    /// Layouts whose Spark replies land and combine on rank `spark_home`.
    pub fn ranks_with_spark_home(cfg: &ErgoConfig, layer: usize, ranks: usize, core: &CoreInventory,
        spark_home: usize) -> Result<Vec<Self>> {
        ensure!(
            layer < cfg.layers
                && spark_home < ranks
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
                    if rank == 0 || rank == spark_home {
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

/// Routed expert sources (EXL3 per-expert members, MXFP4 stacked planes) load
/// through Spark or RTX expert owners, never the coordinator dense mount reader.
fn routed_expert_source(name: &str) -> bool {
    name.strip_prefix(PREFIX)
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(_, leaf)| {
            leaf.starts_with("feed_forward.experts.")
                || matches!(
                    leaf,
                    "feed_forward.up_proj"
                        | "feed_forward.up_proj_scale"
                        | "feed_forward.down_proj"
                        | "feed_forward.down_proj_scale"
                )
        })
}

/// Header-bounded reused staging of the shared windowed mount reader for every
/// non-expert source a coordinator rank reads: the embedding, norms, router and
/// EXL3 compact trellis members, which no native layout covers (a compact core
/// view has no native layouts at all). Planner and serve-ergo both merge it into
/// [`rank_mount_load`].
pub fn target_mount_load(
    checkpoint: &cuteafd_loader_placement::plan::checkpoint::Checkpoint,
    gpus: usize,
) -> Result<cuteafd_loader_placement::shared::dense_read::MountLoad> {
    cuteafd_loader_placement::shared::dense_read::MountLoad::from_headers(
        checkpoint
            .tensors
            .iter()
            .map(|t| &t.meta)
            .filter(|h| !routed_expert_source(&h.name)),
        gpus,
    )
}

/// One coordinator rank's admitted dense mount receipt: its native layouts'
/// windows merged with the header-bounded target sources.
pub fn rank_mount_load<'a>(
    layouts: impl IntoIterator<Item = &'a NativeLayout>,
    target: cuteafd_loader_placement::shared::dense_read::MountLoad,
) -> Result<cuteafd_loader_placement::shared::dense_read::MountLoad> {
    let mut mount = native_mount_load(layouts)?;
    mount.merge(target);
    Ok(mount)
}

pub fn native_mount_load<'a>(
    layouts: impl IntoIterator<Item = &'a NativeLayout>,
) -> Result<cuteafd_loader_placement::shared::dense_read::MountLoad> {
    use cuteafd_loader_placement::{shared::dense_read::MountLoad, shared::dense_read::ReadBatch, shared::dense_read::STEP_BYTES};
    let mut mount = MountLoad::default();
    for layout in layouts {
        let [n, k] = layout.shape;
        let input_major = super::core::source_input_major(&layout.stem);
        let batch = if input_major {
            let source_n = n
                .checked_mul(if layout.split == CoreSplit::Output {
                    layout.ranks
                } else {
                    1
                })
                .context("Ergo input-major native source width overflow")?;
            ReadBatch::new(
                k,
                source_n.checked_mul(2).context("Ergo native row overflow")?,
                n.checked_mul(2).context("Ergo native packed row overflow")?,
                STEP_BYTES,
            )?
        } else {
            let source_k = k
                .checked_mul(if layout.split == CoreSplit::Input {
                    layout.ranks
                } else {
                    1
                })
                .context("Ergo native source width overflow")?;
            ReadBatch::new(
                n,
                source_k.checked_mul(2).context("Ergo native row overflow")?,
                k.checked_mul(2).context("Ergo native packed row overflow")?,
                STEP_BYTES,
            )?
        };
        let mut load = MountLoad::read(batch);
        if layout.fp8 {
            load.pinned_tables = cuteafd_ffi::programs::fp8_load_table_bytes(batch.rows, 1)? as u64;
        }
        mount.merge(load);
    }
    Ok(mount)
}

/// Shard and orient a 2-byte-per-element (`BF16`) source matrix into canonical
/// output-major `[n_local, k_local]` row-major order. When `source_input_major`
/// is true (`[K_full, N_full]` on disk), slicing selects `[rank]` along the
/// output axis (`split == Output`) or input axis (`split == Input`) and
/// transposes into `[n_local, k_local]`.
pub fn shard_and_transpose_bf16(
    src: &[u8],
    file_rows: usize,
    file_cols: usize,
    source_input_major: bool,
    split: CoreSplit,
    rank: usize,
    ranks: usize,
) -> Result<Vec<u8>> {
    ensure!(matches!(ranks, 1 | 2) && rank < ranks, "invalid Ergo shard rank {rank} of {ranks}");
    let expected = file_rows
        .checked_mul(file_cols)
        .and_then(|n| n.checked_mul(2))
        .context("BF16 source matrix extent overflow")?;
    ensure!(src.len() == expected, "BF16 source matrix length {} != expected {expected}", src.len());
    let (n_full, k_full) = if source_input_major {
        (file_cols, file_rows)
    } else {
        (file_rows, file_cols)
    };
    let (n_local, n_off, k_local, k_off) = match split {
        CoreSplit::Whole => (n_full, 0, k_full, 0),
        CoreSplit::Output => {
            ensure!(n_full % ranks == 0, "output dim {n_full} does not divide TP{ranks}");
            let w = n_full / ranks;
            (w, rank * w, k_full, 0)
        }
        CoreSplit::Input => {
            ensure!(k_full % ranks == 0, "input dim {k_full} does not divide TP{ranks}");
            let w = k_full / ranks;
            (n_full, 0, w, rank * w)
        }
    };
    let mut dst = vec![0u8; n_local * k_local * 2];
    for row in 0..n_local {
        for col in 0..k_local {
            let (fr, fc) = if source_input_major {
                (k_off + col, n_off + row)
            } else {
                (n_off + row, k_off + col)
            };
            let s = (fr * file_cols + fc) * 2;
            let d = (row * k_local + col) * 2;
            dst[d..d + 2].copy_from_slice(&src[s..s + 2]);
        }
    }
    Ok(dst)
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
        layout.codebook.marker(),
        layout.bits,
    )
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeRequest {
    pub layout: NativeLayout,
    pub output: ProjectionOutput,
    pub source_input_major: bool,
}

impl NativeRequest {
    pub fn new(layout: NativeLayout) -> Self {
        let output = if layout.ranks > 1 && layout.split == CoreSplit::Input {
            ProjectionOutput::F32
        } else {
            ProjectionOutput::Bf16
        };
        let source_input_major = super::core::source_input_major(&layout.stem);
        Self {
            layout,
            output,
            source_input_major,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankProjections {
    prefill: Option<OwnerLayout>,
    pub programs: BTreeMap<(ProjectionKey, ProjectionOutput), usize>,
    pub scratch: Option<cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout>,
    pub trellis_programs: Vec<String>,
    pub native: Vec<NativeRequest>,
    pub native_rows: usize,
    pub head_rows: usize,
    pub native_head: Option<NativeLayout>,
    pub native_programs: cuteafd_loader_placement::placement::planner::native_attention::NativePrograms,
}

impl RankProjections {
    pub fn prefill(&self) -> Option<&OwnerLayout> { self.prefill.as_ref() }

    pub fn chain_rows(&self) -> usize {
        match self.prefill.as_ref().map(|owner| owner.precision) {
            Some(Precision::A8) => self.head_rows,
            _ => self.native_rows,
        }
    }


    pub fn include_native_programs(&self, programs: &mut cuteafd_loader_placement::placement::inventory::ProgramSet) {
        programs.names.extend(self.native_programs.programs.iter().cloned());
        programs.names.extend(self.trellis_programs.iter().cloned());
        if let Some(owner) = &self.prefill {
            programs.names.extend(owner.programs().into_iter().map(|name| format!("dense_trellis_k6_{name}")));
        }
        programs.names.sort();
        programs.names.dedup();
    }

    pub fn validate_native_owners(
        &self,
        actual: &[NativeRequest],
        rows: usize,
    ) -> Result<(), cuteafd_loader_placement::placement::planner::Refusal> {
        let invalid = |detail: &str| {
            cuteafd_loader_placement::placement::planner::Refusal::InvalidFact(format!(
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
    manifest: Option<&cuteafd_loader_placement::placement::inventory::ProgramsManifest>,
) -> Result<Vec<RankProjections>> {
    projections_with_manifest_for_decode_rows(
        cfg,
        core,
        ranks,
        rows,
        cuteafd_loader_plan::plan::decode_rows::DEFAULT_DECODE_ROWS as usize,
        manifest,
    )
}

pub fn projections_with_manifest_for_decode_rows(
    cfg: &ErgoConfig,
    core: &CoreInventory,
    ranks: usize,
    rows: usize,
    decode_rows: usize,
    manifest: Option<&cuteafd_loader_placement::placement::inventory::ProgramsManifest>,
) -> Result<Vec<RankProjections>> {
    projections_for_target(cfg, core, ranks, rows, decode_rows, manifest, None)
}

/// The private qualification path uses the installed package and the actual
/// rank's SM count. No default launch or decode policy selects this owner.
pub struct TargetPrefill<'a> {
    pub sms: usize,
    pub precision: Precision,
    pub package: &'a serde_json::Value,
}

pub fn projections_for_target(
    cfg: &ErgoConfig,
    core: &CoreInventory,
    ranks: usize,
    rows: usize,
    decode_rows: usize,
    manifest: Option<&cuteafd_loader_placement::placement::inventory::ProgramsManifest>,
    target: Option<TargetPrefill<'_>>,
) -> Result<Vec<RankProjections>> {
    use cuteafd_loader_placement::{placement::planner::native_attention::NativeProgram, placement::planner::native_attention::NativePrograms};
    ensure!(
        rows > 0 && rows <= i32::MAX as usize,
        "Ergo projection row ceiling outside signed launch domain"
    );
    ensure!(
        (1..=super::lane::MAX_DECODE_ROWS).contains(&decode_rows),
        "Ergo decode projection rows {decode_rows} outside 1..={}",
        super::lane::MAX_DECODE_ROWS
    );
    let head_rows = rows.min(decode_rows);
    let mut body = Vec::new();
    if target.is_some() {
        ensure!(ranks == 1 && core.complete(cfg), "Ergo MUL1 prefill requires a compact TP1 target");
    }
    let mut out = vec![
        RankProjections {
            prefill: None,
            programs: BTreeMap::new(),
            scratch: None,
            trellis_programs: Vec::new(),
            native: Vec::new(),
            native_rows: rows,
            head_rows,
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
                if target.is_some() {
                    ensure!(weight.codebook == cuteafd_loader_io::Exl3Codebook::Mul1
                        && matches!(weight.bits, 6 | 8) && weight.side == TrellisSide::Output && weight.ranks == 1,
                        "{}: Ergo target prefill requires TP1 MUL1 K6/K8 over H128", weight.stem);
                    body.push(Dense::new(weight.shape[1], weight.shape[0], weight.bits, 1, Output::Bf16)?);
                }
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
    if let Some(target) = target {
        let owner = OwnerLayout::new(body, rows, target.sms, target.precision)?;
        ensure!(mul1_prefill::package_has(target.package, &owner), "Ergo target requires SM120 MUL1 prefill exports");
        out[0].prefill = Some(owner);
        // The head is added separately below. Only A8 covers every body
        // prefill row. A16 still needs full capacity on the static chain.
        let chain_rows = out[0].chain_rows();
        for capacity in out[0].programs.values_mut() { *capacity = chain_rows; }
    }
    // Plain official BF16 heads use the global.head arena slot. Their execution
    // still requires the same ordered BF16->F32 projection on the last rank.
    let plain_head = (global.head_bf16 != 0).then(|| NativeLayout {
        stem: super::core::HEAD.to_owned(), shape: [cfg.vocab_size, cfg.hidden], fp8: false,
        rank: 0, ranks: 1, split: CoreSplit::Whole,
    });
    if let Some(head) = global.head {
        out[ranks - 1]
            .programs
            .insert((projection_key(&head), ProjectionOutput::F32), head_rows);
    }
    out[ranks - 1].native_head = global.head_native;
    for (index, rank) in out.iter_mut().enumerate() {
        let mut requests = rank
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
        // The replicated router stays BF16 in every core view.
        let router = NativeLayout {
            stem: "feed_forward.gate_kernel".into(), shape: [cfg.experts, cfg.hidden], fp8: false,
            rank: 0, ranks: 1, split: CoreSplit::Whole,
        };
        requests.push(NativeProgram { layout: &router, output: cuteafd_ffi::draft_projection::ProjectionOutput::F32 });
        let schedule = cuteafd_ffi::draft_projection::ProjectionSchedule::Static;
        rank.native_programs = NativePrograms::resolve_scheduled(&requests, rows, manifest, schedule)?;
        let head = rank.native_head.as_ref().or_else(|| {
            if index + 1 == ranks { plain_head.as_ref() } else { None }
        });
        if let Some(head) = head {
            let selected = NativePrograms::resolve_static_decode(
                &[NativeProgram {
                    layout: head,
                    output: cuteafd_ffi::draft_projection::ProjectionOutput::F32,
                }],
                head_rows,
                manifest,
            )?;
            rank.native_programs.programs.extend(selected.programs);
            rank.native_programs.programs.sort();
            rank.native_programs.programs.dedup();
            rank.native_programs.fp8_scratch_bytes =
                rank.native_programs.fp8_scratch_bytes.max(selected.fp8_scratch_bytes);
        }
        let mut merged: Option<cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout> = None;
        for (&((k, n, side, book, bits), output), &program_rows) in &rank.programs {
            use cuteafd_ffi::dense_trellis::{DenseTrellisGeometry, TrellisDType};
            if let Some(manifest) = manifest {
                let geometry = DenseTrellisGeometry {
                    input: k, output: n, side, bits, rows: program_rows,
                    input_dtype: TrellisDType::Bf16,
                    output_dtype: match output {
                        ProjectionOutput::Bf16 => TrellisDType::Bf16,
                        ProjectionOutput::F32 => TrellisDType::F32,
                    },
                };
                rank.trellis_programs.extend(manifest.static_trellis(geometry, book)?);
            }
            let mut layout =
                cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout::new_static(k, n, program_rows)?;
            layout.rows = rank.chain_rows();
            match &mut merged {
                Some(m) => m.merge(&layout)?,
                None => merged = Some(layout),
            }
        }
        rank.trellis_programs.sort();
        rank.trellis_programs.dedup();
        rank.scratch = merged;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    #[ignore = "requires the official MXFP4 snapshot and SM120 core AOT manifest"]
    fn official_core_binds_exact_static_rank_owners() -> Result<()> {
        use cuteafd_loader_placement::placement::inventory::ProgramsManifest;
        use cuteafd_loader_placement::plan::Checkpoint;
        let snapshot = std::path::PathBuf::from(std::env::var("ERGO_MXFP4_SNAPSHOT")?);
        let cfg = ErgoConfig::read(&snapshot)?;
        let inventory = CoreInventory::from_checkpoint(&cfg, &Checkpoint::open(&snapshot)?)?;
        let mut json: serde_json::Value = serde_json::from_slice(
            &std::fs::read(std::env::var("ERGO_CORE_MANIFEST")?)?)?;
        let manifest = ProgramsManifest::from_manifest(&json)?;
        for ranks in [1, 2] {
            let owners = projections_with_manifest(&cfg, &inventory, ranks, 2752, Some(&manifest))?;
            let head = "draft_bf16_k8192_n262144_f32_static";
            for (rank, owner) in owners.iter().enumerate() {
                assert_eq!(owner.native_programs.resolution,
                    cuteafd_loader_placement::placement::planner::native_attention::NativeResolution::Exact);
                assert!(owner.native_programs.programs.iter().all(|s| s.ends_with("_static")));
                assert!(owner.native_programs.programs.iter().any(|s| s == "draft_bf16_k8192_n256_f32_static"));
                assert_eq!(owner.native_programs.programs.iter().any(|s| s == head), rank + 1 == ranks);
            }
        }
        let router = json["programs"].as_array_mut().context("programs")?.iter_mut()
            .find(|entry| entry["name"] == "draft_bf16_k8192_n256_f32_static").context("router")?;
        router["geometry"].as_object_mut().context("geometry")?.remove("tiles_by_rows");
        assert!(projections_with_manifest(&cfg, &inventory, 2, 2752,
            Some(&ProgramsManifest::from_manifest(&json)?)).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires the official MXFP4 snapshot and actual SM120 static trellis AOT exports"]
    fn official_geometry_resolves_both_static_compact_widths() -> Result<()> {
        use cuteafd_loader_placement::placement::inventory::ProgramsManifest;
        use cuteafd_loader_placement::plan::Checkpoint;
        use cuteafd_ffi::dense_trellis::{DenseTrellisGeometry, TrellisDType, validate_static_package_geometry_bits};
        let snapshot = std::path::PathBuf::from(std::env::var("ERGO_MXFP4_SNAPSHOT")?);
        let cfg = ErgoConfig::read(&snapshot)?;
        let checkpoint = Checkpoint::open(&snapshot)?;
        let _official = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        let json: serde_json::Value = serde_json::from_slice(
            &std::fs::read(std::env::var("ERGO_STATIC_TRELLIS_MANIFEST")?)?)?;
        let manifest = ProgramsManifest::from_manifest(&json)?;
        let mut selected = BTreeSet::new();
        for (name, shape) in super::super::core::expected(&cfg) {
            let stem = name.strip_suffix(".weight").unwrap_or(&name);
            let split = super::super::core::split(&cfg, stem).context("official matrix split")?;
            for ranks in [1, 2] {
                let (k, n, side) = match (split, ranks) {
                    (CoreSplit::Output, 2) => (shape[1], shape[0] / 2, 1),
                    (CoreSplit::Input, 2) => (shape[1] / 2, shape[0], 2),
                    _ => (shape[1], shape[0], 1),
                };
                let head = stem == super::super::core::HEAD;
                let output_dtype = if side == 2 || head { TrellisDType::F32 } else { TrellisDType::Bf16 };
                for bits in [6, 8] {
                    for rows in [1, 17, 64, if head { 64 } else { 4096 }] {
                        let geometry = DenseTrellisGeometry { input:k, output:n, side, bits, rows,
                            input_dtype:TrellisDType::Bf16, output_dtype };
                        let names = manifest.static_trellis(geometry, "mul1")?;
                        assert_eq!(names, validate_static_package_geometry_bits(&json,
                            k, n, side, bits, "mul1", rows, output_dtype)?);
                        selected.insert(names[1].clone());
                    }
                }
            }
        }
        assert_eq!(selected.len(), 20);
        for field in ["schedule", "decode_route_thresholds", "exact_row_cap"] {
            let mut bad = json.clone();
            let name = selected.iter().next().unwrap();
            let spec = bad["programs"].as_array_mut().context("programs")?.iter_mut()
                .find(|p| p["name"].as_str() == Some(name)).context("static program")?;
            let g = spec["geometry"].clone();
            spec["geometry"].as_object_mut().context("geometry")?.remove(field);
            let malformed = ProgramsManifest::from_manifest(&bad)?;
            let input = g["input_features"].as_u64().unwrap() as usize;
            let output = g["output_features"].as_u64().unwrap() as usize;
            let side = g["sharded_side"].as_u64().unwrap() as usize;
            let bits = g["bits"].as_u64().unwrap() as usize;
            let output_dtype = if side == 2 || output == cfg.vocab_size { TrellisDType::F32 } else { TrellisDType::Bf16 };
            assert!(malformed.static_trellis(DenseTrellisGeometry { input, output, side, bits, rows: 1,
                input_dtype:TrellisDType::Bf16, output_dtype }, "mul1").is_err());
        }
        Ok(())
    }

    #[test]
    fn input_major_shared_weights_shard_and_transpose_exact_on_nonsquare_shapes() -> Result<()> {
        // Non-square geometry: H = 128, I_s = 256 -> shared_up [128, 256], shared_down [256, 128].
        let h = 128usize;
        let is = 256usize;
        let encode = |rows: usize, cols: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(rows * cols * 2);
            for r in 0..rows {
                for c in 0..cols {
                    let v = ((r * 257 + c * 17 + 1) & 0xffff) as u16;
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            out
        };
        let check_tp = |src: &[u8], file_rows: usize, file_cols: usize, split: CoreSplit, ranks: usize| -> Result<()> {
            for rank in 0..ranks {
                let got = shard_and_transpose_bf16(src, file_rows, file_cols, true, split, rank, ranks)?;
                let (n_local, n_off, k_local, k_off) = match split {
                    CoreSplit::Whole => (file_cols, 0, file_rows, 0),
                    CoreSplit::Output => (file_cols / ranks, rank * (file_cols / ranks), file_rows, 0),
                    CoreSplit::Input => (file_cols, 0, file_rows / ranks, rank * (file_rows / ranks)),
                };
                assert_eq!(got.len(), n_local * k_local * 2);
                for n in 0..n_local {
                    for k in 0..k_local {
                        let s_idx = ((k_off + k) * file_cols + (n_off + n)) * 2;
                        let g_idx = (n * k_local + k) * 2;
                        assert_eq!(got[g_idx..g_idx + 2], src[s_idx..s_idx + 2], "rank={rank} ({n},{k})");
                    }
                }
            }
            Ok(())
        };

        let up_src = encode(h, is);
        check_tp(&up_src, h, is, CoreSplit::Output, 1)?;
        check_tp(&up_src, h, is, CoreSplit::Output, 2)?;

        let down_src = encode(is, h);
        check_tp(&down_src, is, h, CoreSplit::Input, 1)?;
        check_tp(&down_src, is, h, CoreSplit::Input, 2)?;

        let gate_src = encode(h, 16);
        check_tp(&gate_src, h, 16, CoreSplit::Whole, 1)?;

        // native_mount_load reads columns on input-major Output split and rows on Input split.
        let mut up_layout = NativeLayout {
            stem: "layers.1.feed_forward.shared_up_proj".into(),
            shape: [is / 2, h],
            fp8: false,
            rank: 0,
            ranks: 2,
            split: CoreSplit::Output,
        };
        let up_mount = native_mount_load([&up_layout])?;
        assert_eq!(
            up_mount,
            cuteafd_loader_placement::shared::dense_read::MountLoad::read(
                cuteafd_loader_placement::shared::dense_read::ReadBatch::new(h, is * 2, is, cuteafd_loader_placement::shared::dense_read::STEP_BYTES)?
            )
        );

        up_layout.stem = "layers.1.feed_forward.shared_down_proj".into();
        up_layout.shape = [h, is / 2];
        up_layout.split = CoreSplit::Input;
        let down_mount = native_mount_load([&up_layout])?;
        assert_eq!(
            down_mount,
            cuteafd_loader_placement::shared::dense_read::MountLoad::read(
                cuteafd_loader_placement::shared::dense_read::ReadBatch::new(is / 2, h * 2, h * 2, cuteafd_loader_placement::shared::dense_read::STEP_BYTES)?
            )
        );
        let _ = BTreeSet::<String>::new();
        Ok(())
    }

    #[test]
    fn mount_receipt_covers_device_embedding_and_bf16_head_reads() -> Result<()> {
        use cuteafd_loader_placement::{shared::dense_read::MountLoad, shared::dense_read::ReadBatch, shared::dense_read::STEP_BYTES};
        // A SparkNest snapshot admits only the Device(0) embedding, a full-row
        // F32 mount land validated against this rank's native receipt.
        let dir = tempfile::tempdir()?;
        crate::plan::testing::write_ergo_mxfp4_snapshot(dir.path());
        let input = cuteafd_loader_plan::plan::PlanInput::open_with_families(dir.path(), crate::FAMILIES)?;
        let cfg = crate::families::ergo::ErgoConfig::from_hf(&input.checkpoint().config)?;
        let core = CoreInventory::from_checkpoint(&cfg, input.checkpoint())?;
        let global = GlobalLayout::new(&cfg, &core)?;
        let row = |dtype_bytes: usize| MountLoad::read(ReadBatch::new(cfg.vocab_size,
            cfg.hidden * dtype_bytes, cfg.hidden * dtype_bytes, STEP_BYTES).unwrap());
        for gpus in [1usize, 2] {
            for rank in 0..gpus {
                let layouts = (0..cfg.layers).map(|layer| LayerLayout::ranks(&cfg, layer, gpus, &core)
                    .map(|ranks| ranks[rank].clone())).collect::<Result<Vec<_>>>()?;
                let receipt = native_mount_load(layouts.iter().flat_map(|l| l.native.values())
                    .chain((rank + 1 == gpus).then_some(global.head_native.as_ref()).flatten()))?;
                if rank == 0 { receipt.validate(row(4))?; }
                if rank + 1 == gpus && global.head.is_none() && global.head_native.is_none() {
                    receipt.validate(row(2))?;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn expert_output_norms_follow_every_combining_rank() -> Result<()> {
        // GPU 0 combines onboarded TP partials; the Spark home combines Spark
        // replies. A GPU 1 home adds the norms there and moves nothing else.
        let cfg = crate::families::ergo::ErgoConfig::from_hf(&crate::plan::testing::ergo_config())?;
        let core = CoreInventory::default();
        let routed = cfg.dense.iter().position(|dense| !dense).context("routed layer")?;
        let norm = |layouts: &[LayerLayout]| layouts.iter()
            .map(|rank| rank.operands.contains_key("moe.expert_output_norm")).collect::<Vec<_>>();
        let home0 = LayerLayout::ranks_with_spark_home(&cfg, routed, 2, &core, 0)?;
        let home1 = LayerLayout::ranks_with_spark_home(&cfg, routed, 2, &core, 1)?;
        assert_eq!(home0, LayerLayout::ranks(&cfg, routed, 2, &core)?);
        assert_eq!((norm(&home0), norm(&home1)), (vec![true, false], vec![true, true]));
        assert_eq!(home1[1].bytes()? - home0[1].bytes()?, cfg.experts * cfg.hidden * 4);
        assert_eq!(home1[0], home0[0]);
        assert!(LayerLayout::ranks_with_spark_home(&cfg, routed, 1, &core, 1).is_err());
        Ok(())
    }
}

#[test]
#[ignore = "reads installed Ergo MC K6/K8 headers and the corresponding SM120 AOT manifest"]
fn installed_ergo_mul1_prefill_is_tp1_body_only() -> Result<()> {
    use cuteafd_loader_placement::plan::checkpoint::{Checkpoint, CheckpointView, CoreView};
    use mul1_prefill::{COUNTERS, ROUTE_MIN_ROWS, SCRATCH};
    let snapshot = std::path::PathBuf::from(std::env::var("CUTEAFD_DEPLOYMENT_TEST_HF_HOME")?)
        .join("hub/models--wrldsuksgo2mars--Ergo-EXL3-K4-MC/snapshots/d3406adb334406347a1360670d5501c3f89fb84d");
    let package: serde_json::Value = serde_json::from_slice(
        &std::fs::read(std::env::var("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS")?)?,
    )?;
    let names: std::collections::BTreeSet<_> = package["programs"].as_array().unwrap().iter()
        .map(|entry| entry["name"].as_str().unwrap()).collect();
    let manifest = cuteafd_loader_placement::placement::inventory::ProgramsManifest::from_manifest(&package)?;
    for view in [CoreView::K6Compact, CoreView::K8Compact] {
        let checkpoint = Checkpoint::open_view(&CheckpointView::select(&snapshot, view)?)?;
        let cfg = ErgoConfig::from_hf(&checkpoint.config)?;
        let core = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        // The placement kit exports the shared MUL1 programs without the
        // Ergo static chains and router. Keep testing the installed MUL1
        // package there. A partial Ergo export must still fail resolution.
        let router = cuteafd_ffi::draft_projection::ProjectionSchedule::Static.name(
            cuteafd_ffi::draft_projection::ProjectionOutput::F32, cfg.hidden, cfg.experts);
        let has_ergo = names.contains(router.as_str())
            || names.iter().any(|name| name.starts_with("dense_trellis_k6_trellis_ergo_"));
        let static_manifest = has_ergo.then_some(&manifest);
        let rows = ROUTE_MIN_ROWS;
        let decode = 64;
        let qualified = |ranks, precision, package| projections_for_target(&cfg, &core,
            ranks, rows, decode, static_manifest, Some(TargetPrefill { sms: 188, precision, package }));
        let base = projections_with_manifest_for_decode_rows(&cfg, &core, 1, rows, decode, static_manifest)?.remove(0);
        let a8 = qualified(1, Precision::A8, &package)?.remove(0);
        let a16 = qualified(1, Precision::A16, &package)?.remove(0);
        assert!(qualified(2, Precision::A8, &package).is_err());
        assert!(qualified(1, Precision::A8, &serde_json::Value::Null).is_err());
        for plan in [&a8, &a16] {
            if has_ergo {
                assert_eq!(plan.native_programs.resolution,
                    cuteafd_loader_placement::placement::planner::native_attention::NativeResolution::Exact);
                assert!(!plan.trellis_programs.is_empty());
            }
            for stem in plan.prefill().unwrap().programs() {
                assert!(names.contains(format!("dense_trellis_k6_{stem}").as_str()), "{stem}");
            }
        }
        assert!(base.prefill().is_none());
        assert_eq!(a16.programs, base.programs);
        assert_eq!(a16.scratch, base.scratch);
        assert_eq!(a8.chain_rows(), decode);
        assert!(a8.programs.values().all(|&capacity| capacity == decode));
        assert!(a8.scratch.as_ref().unwrap().bytes()? < base.scratch.as_ref().unwrap().bytes()?);
        let owner = a8.prefill().unwrap();
        assert_eq!(owner.bytes()?.iter().map(|item| item.0).collect::<Vec<_>>(), [SCRATCH, COUNTERS]);
        for &matrix in &owner.matrices {
            assert_ne!(matrix.n, cfg.vocab_size);
            assert!(owner.runs(matrix, 1));
            assert!(!a16.prefill().unwrap().runs(matrix, 1));
        }
    }
    Ok(())
}
