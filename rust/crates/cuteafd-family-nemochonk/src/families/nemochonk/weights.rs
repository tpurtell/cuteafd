//! NemoChonk per-rank trunk core & MTP core weight arenas (`DeviceWeightArena`),
//! matching `cuteafd-loader-nemochonk`'s `trunk_core_regions` / `mtp_core_regions`
//! byte-for-byte (`other_bytes == 0`).
//!
//! Core Views:
//! - `CoreNumericsMode::Bf16` (`CORE_VIEW=original`, default): loads BF16 core
//!   weights as stored, ignoring `*.qscale_weight` (`0 B` resident).
//! - `CoreNumericsMode::Mxfp8W8A8` (`CORE_VIEW=fp8-compact`, opt-in on plain Nano):
//!   quantizes each `qscale_weight`-paired BF16 linear `[N, K]` on load into
//!   persistent row-major OCP FP8 E4M3FN (`[N, K]` u8) + UE8M0 (`[N, K/32]` u8),
//!   matching `ops.py:quantize_weight_to_mxfp8` bitwise and NEVER retaining any
//!   dense BF16 weight copy!
//! - `CoreNumericsMode::Fp8Block128` (`CORE_VIEW=fp8-compact` on MC checkpoints):
//!   quantizes each keep-list BF16 linear `[N, K]` on the GPU via `attention_records`
//!   into persistent row-major E4M3 + FP32 128x128 block scales (zero BF16 copy).
//! - `CoreNumericsMode::Exl3Compact { bits }` (`CORE_VIEW=k8-compact|k6-compact` on MC):
//!   loads packed dense trellis shards (`trellis` + `suh` + `svh`, plus `fitq_srow` inside
//!   the FITQ payload plane) straight into `DeviceWeightArena` via `shared::dense_trellis`.
//! - `CoreNumericsMode::Fitq2Native { bits }` (native FITQ 2.0 single quantized core, `fq6`
//!   default or `plain8`): plans exact quantized `DeviceWeightArena` extents via
//!   `fitq2_core_region_plan` (zero BF16 dequantization), while live dense/routed weight
//!   staging fails closed until shared streaming load-time restaging (`#1061`) lands.
use crate::shared::{
    dense_trellis::{CoreWeightLayout as SharedTrellisLayout, CoreWeights},
    experts::rtx::dense::{DenseLoad, Job, Operand, Rect, Step, STEP_BYTES},
    fp8_linear::Fp8Scales,
    memory::{
        device::{Allocation, Device},
        weight_arena::DeviceWeightArena,
    },
    native_attention::{attention_records, AttentionRecord},
    token_io::{EmbedPlacement, EmbedSource, TokenEmbedding},
};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::{memory_layout::ArenaTag, DType};
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader_io::formats::{
    dense_trellis::TrellisSide,
    exl3_storage::Exl3Codebook,
};
use cuteafd_loader_nemochonk::families::nemochonk::{
    cache,
    config::{BlockFfn, BlockMixer, CoreNumericsMode, NemoChonkConfig},
    core,
    fitq2::Fitq2Catalog,
    weights::{self, Part, Share},
};
use cuteafd_loader_placement::{
    formats::{
        native_attention::{Fp8Role, NativeLayout},
        trellis_core::{CoreProjection, CoreSplit, CoreWeightLayout},
    },
    plan::{
        checkpoint::{Checkpoint, CheckpointTensor, CheckpointView, CoreView},
        fitq_prefill,
    },
    serving_capacity::WeightArenaLayout,
};
use std::collections::{BTreeMap, BTreeSet};

const TAG: ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable> =
    ArenaTag::weights("nemochonk/target");
pub(super) const MTP_TAG: ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable> =
    ArenaTag::drafter_weights("nemochonk/mtp");

pub fn headers(checkpoint: &Checkpoint) -> Vec<(String, Vec<usize>, u64)> {
    checkpoint
        .tensors
        .iter()
        .map(|t| (t.meta.name.clone(), t.meta.shape.clone(), t.meta.byte_length))
        .collect()
}

/// Core linear weight representation: plain BF16 (`original` or unquantized linears),
/// persistent OCP MXFP8 E4M3FN + UE8M0 (plain Nano `fp8-compact`), persistent block-128
/// E4M3 + FP32 scales (MC `fp8-compact`), or packed EXL3/FITQ dense trellis (`k8`/`k6-compact`).
#[derive(Debug, Clone, Copy)]
pub enum LinearWeight {
    Bf16 {
        weight: Buffer,
        k: usize,
        n: usize,
    },
    Mxfp8 {
        payload: Buffer,
        scales: Buffer,
        k: usize,
        n: usize,
    },
    BlockFp8 {
        values: Buffer,
        scales: Buffer,
        k: usize,
        n: usize,
    },
    Trellis {
        index: usize,
        k: usize,
        n: usize,
    },
}

impl LinearWeight {
    pub const fn dims(self) -> (usize, usize) {
        match self {
            Self::Bf16 { k, n, .. }
            | Self::Mxfp8 { k, n, .. }
            | Self::BlockFp8 { k, n, .. }
            | Self::Trellis { k, n, .. } => (k, n),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct WideConnWeights {
    pub read_logit: Buffer,
    pub write_logit: Buffer,
    pub retention_logit: Buffer,
}

#[derive(Debug, Clone, Copy)]
pub enum GdpQkv {
    Fused(Buffer),
    Split {
        wq: LinearWeight,
        wk: LinearWeight,
        wv: LinearWeight,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct GdpWeights {
    pub qkv: GdpQkv,
    pub wo_gate: LinearWeight,
    pub w_decay: Buffer,
    pub w_beta: Buffer,
    pub wo: LinearWeight,
    pub conv_w: Buffer,
    pub a_log: Buffer,
    pub dt_bias: Buffer,
    pub o_norm: Buffer,
}

#[derive(Debug, Clone, Copy)]
pub struct IndexerWeights {
    pub q_input_norm_w: Buffer,
    pub q_input_norm_b: Buffer,
    pub wq_b: LinearWeight,
    pub wk: Buffer,
    pub k_norm_w: Buffer,
    pub k_norm_b: Buffer,
    pub weights_proj: Buffer,
}

#[derive(Debug, Clone, Copy)]
pub struct DsaWeights {
    pub wq: LinearWeight,
    pub wk: LinearWeight,
    pub wv: LinearWeight,
    pub wo: LinearWeight,
    pub indexer: Option<IndexerWeights>,
}

#[derive(Debug, Clone, Copy)]
pub struct ClampedFfnWeights {
    pub w1: LinearWeight,
    pub w2: LinearWeight,
}

#[derive(Debug, Clone, Copy)]
pub struct MoeCoreWeights {
    pub gate: Buffer,
    pub router_biases: Buffer,
    pub down_proj: Buffer,
    pub latent_norm: Buffer,
    pub up_proj: Buffer,
    pub shortcut_reader: Option<Buffer>,
    pub shortcut_norm: Option<Buffer>,
    pub shared: ClampedFfnWeights,
}

#[derive(Debug, Clone, Copy)]
pub struct MtpCoreWeights {
    pub norm_e: Buffer,
    pub norm_h: Buffer,
    pub linear: LinearWeight,
    pub attention_norm: Buffer,
    pub dsa: DsaWeights,
    pub ffn_norm: Buffer,
    pub moe: MoeCoreWeights,
    pub final_norm: Buffer,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Cut {
    Whole,
    Rows { rank: usize, ranks: usize },
    Cols { rank: usize, ranks: usize },
}

fn cut_for(
    cfg: &NemoChonkConfig,
    name: &str,
    shape: &[usize],
    rank: usize,
    ranks: usize,
) -> Cut {
    if ranks <= 1 {
        return Cut::Whole;
    }
    let Some(part) = weights::part(cfg, name) else {
        return Cut::Whole;
    };
    if weights::share(cfg, part, ranks) != Some(Share::Split) {
        return Cut::Whole;
    }
    // `Rect::tensor` stores 1D tensors as 1 row of `total_bytes`, so 1D split tensors
    // (`decay.A_log`, `decay.dt_bias`, `o_norm.weight`) slice along columns.
    if shape.len() <= 1 {
        return Cut::Cols { rank, ranks };
    }
    match part {
        Part::Gdp { .. } if name.ends_with(".attention.wo.weight") => Cut::Cols { rank, ranks },
        Part::DenseFfn { .. }
            if name.ends_with(".ffn.ffn.w2.weight")
                || name.ends_with(".ffn.ffn.w2.qscale_weight") =>
        {
            Cut::Cols { rank, ranks }
        }
        Part::SharedExpert { .. }
            if name.ends_with(".shared_experts.w2.weight")
                || name.ends_with(".shared_experts.w2.qscale_weight") =>
        {
            Cut::Cols { rank, ranks }
        }
        Part::Gdp { .. } | Part::DenseFfn { .. } | Part::SharedExpert { .. } => {
            Cut::Rows { rank, ranks }
        }
        _ => Cut::Whole,
    }
}

fn rect_with_cut(checkpoint: &Checkpoint, name: &str, cut: Cut) -> Result<Rect> {
    let whole = Rect::tensor(checkpoint, name, None, None)?;
    let total = whole.rows.end;
    Ok(match cut {
        Cut::Whole => whole,
        Cut::Rows { rank, ranks } => {
            ensure!(
                total % ranks == 0,
                "{name}: {total} rows do not split evenly across {ranks} ranks"
            );
            whole.sub(rank * total / ranks..(rank + 1) * total / ranks)
        }
        Cut::Cols { rank, ranks } => {
            ensure!(
                whole.row_bytes % ranks == 0,
                "{name}: {} row bytes do not split evenly across {ranks} ranks",
                whole.row_bytes
            );
            let width = whole.row_bytes / ranks;
            Rect {
                cols: rank * width..(rank + 1) * width,
                ..whole
            }
        }
    })
}

fn sliced_2d_shape(shape: &[usize], cut: Cut, name: &str) -> Result<[usize; 2]> {
    ensure!(
        shape.len() == 2,
        "{name}: expected 2D shape for MXFP8 slice, got {shape:?}"
    );
    Ok(match cut {
        Cut::Whole => [shape[0], shape[1]],
        Cut::Rows { ranks, .. } => {
            ensure!(
                shape[0] % ranks == 0,
                "{name}: {} rows do not split across {ranks} ranks",
                shape[0]
            );
            [shape[0] / ranks, shape[1]]
        }
        Cut::Cols { ranks, .. } => {
            ensure!(
                shape[1] % ranks == 0,
                "{name}: {} cols do not split across {ranks} ranks",
                shape[1]
            );
            [shape[0], shape[1] / ranks]
        }
    })
}

/// GDP input projections are row-sharded. The output projection consumes the
/// same rank-local value channels as the gate produces, then reduces in FP32.
fn gdp_projection_widths(cfg: &NemoChonkConfig, ranks: usize) -> Result<([usize; 3], usize)> {
    let g = &cfg.gdp;
    ensure!(
        matches!(ranks, 1 | 2) && g.n_qk_heads % ranks == 0 && g.n_v_heads % ranks == 0,
        "NemoChonk GDP heads do not split across {ranks} ranks"
    );
    Ok(([g.q_dim(), g.k_dim(), g.v_dim()].map(|width| width / ranks), g.out_dim() / ranks))
}

/// Fail-closed guard refusing live native FITQ 2.0 dense and routed weight mounting until
/// shared streaming load-time restaging (`#1061`, covering `fq6`, `fq4`, and `plain8` with
/// zero extra resident memory) lands.
pub fn check_fitq2_weight_staging_supported(
    checkpoint: &Checkpoint,
    core_mode: CoreNumericsMode,
) -> Result<()> {
    if core_mode.is_fitq2_native()
        || checkpoint.view.as_ref().is_some_and(|v| v.fitq2().is_some())
    {
        bail!(
            "NemoChonk native FITQ 2.0 dense and routed weight staging requires shared streaming staging (#1061)"
        );
    }
    Ok(())
}

/// Pure-CPU NemoChonk native FITQ 2.0 core arena layout plan for trunk (`is_mtp == false`)
/// or MTP (`is_mtp == true`), matching `header_inventory_for` byte-for-byte (`other_bytes == 0`).
pub fn fitq2_core_region_plan(
    cfg: &NemoChonkConfig,
    view: &CheckpointView,
    rank: usize,
    ranks: usize,
    is_mtp: bool,
) -> Result<(CoreNumericsMode, WeightArenaLayout, Fitq2Catalog)> {
    let slice_ranks = if is_mtp { 1 } else { ranks };
    let catalog = Fitq2Catalog::open(cfg, view, slice_ranks)?;
    let mode = catalog.core_mode;
    let fp8_core = BTreeMap::new();
    let (arena_id, regions) = if is_mtp {
        (
            "nemochonk.mtp.weights".to_owned(),
            weights::mtp_core_regions_with_compact(
                cfg,
                &catalog.exact_tensors,
                mode,
                &catalog.core_projections,
                &fp8_core,
            )?,
        )
    } else {
        (
            format!("nemochonk.r{rank}.weights"),
            weights::trunk_core_regions_with_compact(
                cfg,
                &catalog.exact_tensors,
                mode,
                rank,
                ranks,
                &catalog.core_projections,
                &fp8_core,
            )?,
        )
    };
    let layout = WeightArenaLayout::new(arena_id, regions)?;
    Ok((mode, layout, catalog))
}

pub struct RankWeights<'a> {
    pub rank: usize,
    pub ranks: usize,
    pub core_mode: CoreNumericsMode,
    dim: usize,
    vocab_size: usize,
    arena: DeviceWeightArena<'a>,
    views: BTreeMap<String, Allocation<'a>>,
    trellis: Vec<CoreWeights<'a>>,
    trellis_index: BTreeMap<String, usize>,
    fp8_shapes: BTreeMap<String, [usize; 2]>,
    pub embedding: Option<TokenEmbedding<'a>>,
}

fn compact_maps(
    checkpoint: &Checkpoint,
    cfg: &NemoChonkConfig,
    core_mode: CoreNumericsMode,
    ranks: usize,
) -> Result<(BTreeMap<String, CoreProjection>, BTreeMap<String, [usize; 2]>)> {
    let has_mtp = cfg.mtp.is_some() && checkpoint.contains_tensor("mtp_linear.weight");
    let compact_core = if core_mode.is_trellis() {
        let codebook =
            fitq_prefill::declared_codebook(&checkpoint.config).unwrap_or(Exl3Codebook::Mcg);
        core::compact_projections(cfg, checkpoint, has_mtp, codebook, ranks)?
    } else {
        BTreeMap::new()
    };
    let fp8_core = if core_mode.is_block_fp8() {
        core::fp8_projections(cfg, checkpoint, has_mtp)?
    } else {
        BTreeMap::new()
    };
    Ok((compact_core, fp8_core))
}

impl<'a> RankWeights<'a> {
    pub fn load(
        device: Device<'a>,
        checkpoint: &Checkpoint,
        cfg: &NemoChonkConfig,
        core_mode: CoreNumericsMode,
        rank: usize,
        ranks: usize,
    ) -> Result<Self> {
        ensure!(
            matches!(ranks, 1 | 2) && rank < ranks,
            "NemoChonk mounts 1 or 2 coordinator ranks (got rank {rank} of {ranks})"
        );
        check_fitq2_weight_staging_supported(checkpoint, core_mode)?;
        let hdrs = headers(checkpoint);
        let (compact_core, fp8_core) = compact_maps(checkpoint, cfg, core_mode, ranks)?;
        let regions = weights::trunk_core_regions_with_compact(
            cfg,
            &hdrs,
            core_mode,
            rank,
            ranks,
            &compact_core,
            &fp8_core,
        )?;
        let layout = WeightArenaLayout::new(format!("nemochonk.r{rank}.weights"), regions.clone())?;
        Self::mount(
            device,
            checkpoint,
            cfg,
            core_mode,
            rank,
            ranks,
            false,
            &compact_core,
            &fp8_core,
            regions,
            layout,
            TAG,
        )
    }

    pub fn load_mtp(
        device: Device<'a>,
        checkpoint: &Checkpoint,
        cfg: &NemoChonkConfig,
        core_mode: CoreNumericsMode,
        ranks: usize,
    ) -> Result<Self> {
        check_fitq2_weight_staging_supported(checkpoint, core_mode)?;
        let hdrs = headers(checkpoint);
        let (compact_core, fp8_core) = compact_maps(checkpoint, cfg, core_mode, 1)?;
        let regions = weights::mtp_core_regions_with_compact(
            cfg,
            &hdrs,
            core_mode,
            &compact_core,
            &fp8_core,
        )?;
        ensure!(!regions.is_empty(), "NemoChonk checkpoint has no MTP core weights");
        let layout = WeightArenaLayout::new("nemochonk.mtp.weights", regions.clone())?;
        // MTP runs whole on `head_rank(ranks)`, so its own weights are never TP-split (`slice_ranks = 1`).
        Self::mount(
            device,
            checkpoint,
            cfg,
            core_mode,
            weights::head_rank(ranks),
            1,
            true,
            &compact_core,
            &fp8_core,
            regions,
            layout,
            MTP_TAG,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn mount(
        device: Device<'a>,
        checkpoint: &Checkpoint,
        cfg: &NemoChonkConfig,
        core_mode: CoreNumericsMode,
        rank: usize,
        ranks: usize,
        is_mtp: bool,
        compact_core: &BTreeMap<String, CoreProjection>,
        fp8_core: &BTreeMap<String, [usize; 2]>,
        regions: Vec<(String, usize)>,
        layout: WeightArenaLayout,
        tag: ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>,
    ) -> Result<Self> {
        check_fitq2_weight_staging_supported(checkpoint, core_mode)?;
        let hdrs = headers(checkpoint);
        let qscale_stems: BTreeSet<String> = weights::qscale_stems(&hdrs)
            .into_iter()
            .map(str::to_owned)
            .collect();
        let by_name: BTreeMap<&str, &CheckpointTensor> = checkpoint
            .tensors
            .iter()
            .map(|t| (t.meta.name.as_str(), t))
            .collect();

        let embedding = regions
            .iter()
            .find(|(name, _)| name == "tok_embeddings.weight")
            .map(|(name, _)| {
                let tensor = require_dtype(&by_name, name, DType::Bf16)?;
                EmbedSource::new(&checkpoint.snapshot, &tensor.shard, &tensor.meta, cfg.dim)
            })
            .transpose()?;

        let region_names: BTreeSet<&str> = regions.iter().map(|(n, _)| n.as_str()).collect();
        let mut owned_trellis_stems = Vec::new();
        let mut trellis_region_names = BTreeSet::new();
        if core_mode.is_trellis() {
            for (stem, proj) in compact_core {
                let trellis_name = format!("{stem}.trellis");
                if !region_names.contains(trellis_name.as_str()) {
                    continue;
                }
                let wl = if is_mtp {
                    CoreWeightLayout::new(proj, TrellisSide::Output, 0, 1)?
                } else {
                    let p = weights::part(cfg, &format!("{stem}.weight"))
                        .with_context(|| format!("{stem}: compact core stem lacks Part"))?;
                    match weights::share_for_mode(cfg, p, ranks, core_mode)
                        .with_context(|| format!("{stem}: compact core stem lacks Share"))?
                    {
                        weights::Share::Split => core::weight_layout(proj, rank, ranks)?,
                        weights::Share::Whole(_) | weights::Share::Replicated => {
                            CoreWeightLayout::new(proj, TrellisSide::Output, 0, 1)?
                        }
                    }
                };
                for (rname, _) in wl.arena_tensors(stem)? {
                    trellis_region_names.insert(rname);
                }
                owned_trellis_stems.push((stem.clone(), wl));
            }
        }

        let arena = DeviceWeightArena::new(device, layout, tag)?;
        device.run(|| {
            let mount_views = |dense: &DenseLoad<'a>| -> Result<(
                BTreeMap<String, Allocation<'a>>,
                Vec<CoreWeights<'a>>,
                BTreeMap<String, usize>,
                BTreeMap<String, [usize; 2]>,
            )> {
                let mut views = BTreeMap::new();
                for (name, bytes) in &regions {
                    if name == "tok_embeddings.weight" || trellis_region_names.contains(name) {
                        continue;
                    }
                    let view = arena.view(name, *bytes)?;
                    views.insert(name.clone(), view);
                }
                let mut handled = BTreeSet::new();
                let mut trellis = Vec::with_capacity(owned_trellis_stems.len());
                let mut trellis_index = BTreeMap::new();
                let mut fp8_shapes = BTreeMap::new();

                // 0. Load packed dense EXL3/FITQ MC core weights straight into `arena`.
                for (stem, wl) in &owned_trellis_stems {
                    let loaded = SharedTrellisLayout::from_shared(wl.clone()).load_recorded_with(
                        device,
                        checkpoint,
                        dense,
                        std::ptr::null_mut(),
                        |name, bytes| arena.view(name, bytes),
                    )?;
                    let idx = trellis.len();
                    trellis.push(loaded);
                    trellis_index.insert(stem.clone(), idx);
                }

                // 0b. Under MC `fp8-compact` (`Fp8Block128`), quantize every keep-list BF16 linear
                //     on GPU straight into its admitted E4M3 + FP32 128x128 block-scale arena slots.
                if core_mode == CoreNumericsMode::Fp8Block128 {
                    for (stem, &shape) in fp8_core {
                        let [fp8_name, scale_name] = core::fp8_arena_names(stem);
                        let (Some(v_view), Some(s_view)) =
                            (views.get(&fp8_name), views.get(&scale_name))
                        else {
                            continue;
                        };
                        ensure!(
                            checkpoint.converts_to_fp8(&format!("{stem}.weight")),
                            "{stem}.weight: MC fp8-compact does not mark this projection for FP8"
                        );
                        let nl = NativeLayout {
                            stem: stem.clone(),
                            shape,
                            fp8: true,
                            rank: 0,
                            ranks: 1,
                            split: CoreSplit::Whole,
                        };
                        let records = attention_records(
                            &checkpoint.snapshot,
                            &checkpoint.projection(stem)?,
                            CoreView::Fp8Compact,
                            &nl,
                            Fp8Role::exact("NemoChonk keep-list projection", true),
                            Fp8Scales::Amax,
                            v_view.buffer,
                            Some(s_view.buffer),
                        )?;
                        for record in records {
                            match record {
                                AttentionRecord::Operand(operand) => dense.operand(operand)?,
                                AttentionRecord::Step(step) => {
                                    dense.step(step, std::ptr::null_mut())?
                                }
                            }
                        }
                        handled.insert(fp8_name);
                        handled.insert(scale_name);
                        fp8_shapes.insert(stem.clone(), shape);
                    }
                }

                // 1. Handle fused GDP `wqkv.weight`, widened `conv_w`, widened `decay.{A_log,dt_bias}`.
                for block in &cfg.blocks {
                    if !block.is_gdp() {
                        continue;
                    }
                    let sub = block.mixer_sublayer;
                    let wqkv_name = format!("layers.{sub}.attention.wqkv.weight");
                    if let Some(view) = views.get(&wqkv_name) {
                        let q_name = format!("layers.{sub}.attention.wq.weight");
                        let k_name = format!("layers.{sub}.attention.wk.weight");
                        let v_name = format!("layers.{sub}.attention.wv.weight");
                        let qt = require_dtype(&by_name, &q_name, DType::Bf16)?;
                        let kt = require_dtype(&by_name, &k_name, DType::Bf16)?;
                        let vt = require_dtype(&by_name, &v_name, DType::Bf16)?;
                        let rq = rect_with_cut(
                            checkpoint,
                            &q_name,
                            cut_for(cfg, &q_name, &qt.meta.shape, rank, ranks),
                        )?;
                        let rk = rect_with_cut(
                            checkpoint,
                            &k_name,
                            cut_for(cfg, &k_name, &kt.meta.shape, rank, ranks),
                        )?;
                        let rv = rect_with_cut(
                            checkpoint,
                            &v_name,
                            cut_for(cfg, &v_name, &vt.meta.shape, rank, ranks),
                        )?;
                        let q_b = rq.bytes();
                        let k_b = rk.bytes();
                        let total = q_b + k_b + rv.bytes();
                        ensure!(total == view.buffer.bytes, "{wqkv_name}: fused size mismatch");
                        dense.operand(Operand {
                            device: device.id,
                            buffer: view.buffer,
                            lands: vec![(rq, 0), (rk, q_b), (rv, q_b + k_b)],
                            bytes: total,
                        })?;
                        handled.insert(wqkv_name);
                    }
                    let conv_name = format!("layers.{sub}.attention.conv_w");
                    if let Some(view) = views.get(&conv_name) {
                        let members = [
                            format!("layers.{sub}.attention.q_conv1d.weight"),
                            format!("layers.{sub}.attention.k_conv1d.weight"),
                            format!("layers.{sub}.attention.v_conv1d.weight"),
                        ];
                        let member_refs: Vec<&str> = members.iter().map(String::as_str).collect();
                        let rects = bf16_widen_rects_for(
                            checkpoint,
                            &by_name,
                            cfg,
                            &member_refs,
                            rank,
                            ranks,
                        )?;
                        widen_rects_to_f32(dense, device, &rects, view.buffer, &conv_name)?;
                        handled.insert(conv_name);
                    }
                    for tail in ["decay.A_log", "decay.dt_bias"] {
                        let dname = format!("layers.{sub}.attention.{tail}");
                        if let Some(view) = views.get(&dname) {
                            let rects = bf16_widen_rects_for(
                                checkpoint,
                                &by_name,
                                cfg,
                                &[dname.as_str()],
                                rank,
                                ranks,
                            )?;
                            widen_rects_to_f32(dense, device, &rects, view.buffer, &dname)?;
                            handled.insert(dname);
                        }
                    }
                }

                // 2. Under Ask #301 `fp8-compact`, quantize every `qscale_weight`-paired linear
                //    into persistent row-major E4M3FN + UE8M0 (never retaining BF16 weight).
                if core_mode == CoreNumericsMode::Mxfp8W8A8 {
                    for stem in &qscale_stems {
                        let w_name = format!("{stem}.weight");
                        let s_name = format!("{stem}.qscale_weight");
                        let (Some(w_view), Some(s_view)) = (views.get(&w_name), views.get(&s_name)) else {
                            continue;
                        };
                        let w_entry = require_dtype(&by_name, &w_name, DType::Bf16)?;
                        let s_entry = require_dtype(&by_name, &s_name, DType::F32)?;
                        let w_cut = cut_for(cfg, &w_name, &w_entry.meta.shape, rank, ranks);
                        let s_cut = cut_for(cfg, &s_name, &s_entry.meta.shape, rank, ranks);
                        ensure!(
                            w_cut == s_cut,
                            "{stem}: MXFP8 weight cut {w_cut:?} differs from qscale_weight cut {s_cut:?}"
                        );
                        let raw_w = read_rect_bytes(checkpoint, &w_name, w_cut)?;
                        let raw_s = read_rect_bytes(checkpoint, &s_name, s_cut)?;
                        let w_shape = sliced_2d_shape(&w_entry.meta.shape, w_cut, &w_name)?;
                        let s_shape = sliced_2d_shape(&s_entry.meta.shape, s_cut, &s_name)?;
                        let (q_e4m3, e8m0) = quantize_bf16_weight_to_mxfp8(
                            &raw_w,
                            &w_shape,
                            &raw_s,
                            &s_shape,
                            stem,
                        )?;
                        ensure!(
                            q_e4m3.len() == w_view.buffer.bytes && e8m0.len() == s_view.buffer.bytes,
                            "{stem}: MXFP8 quantized extent mismatch"
                        );
                        device.library.copy_h2d(w_view.buffer, &q_e4m3)?;
                        device.library.copy_h2d(s_view.buffer, &e8m0)?;
                        handled.insert(w_name);
                        handled.insert(s_name);
                    }
                }

                // 3. Remaining plain BF16 / F32 tensors load verbatim (with TP2 cut when split).
                for (name, view) in &views {
                    if handled.contains(name) {
                        continue;
                    }
                    let entry = require_dtype(&by_name, name, expected_plain_dtype(name))?;
                    let cut = cut_for(cfg, name, &entry.meta.shape, rank, ranks);
                    let rect = rect_with_cut(checkpoint, name, cut)?;
                    ensure!(
                        rect.bytes() == view.buffer.bytes,
                        "{name}: checkpoint bytes {} != arena view {}",
                        rect.bytes(),
                        view.buffer.bytes
                    );
                    let bytes = rect.bytes();
                    dense.operand(Operand {
                        device: device.id,
                        buffer: view.buffer,
                        lands: vec![(rect, 0)],
                        bytes,
                    })?;
                }
                Ok((views, trellis, trellis_index, fp8_shapes))
            };

            let dense = DenseLoad::mount(device.library);
            let (embedding, (views, trellis, trellis_index, fp8_shapes)) = match embedding {
                Some(source) => {
                    let (table, mounted) = TokenEmbedding::load_with(
                        device.library,
                        source,
                        EmbedPlacement::Gpu,
                        || mount_views(&dense),
                        |_, bytes| arena.view("tok_embeddings.weight", bytes),
                    )?;
                    (Some(table), mounted)
                }
                None => (None, mount_views(&dense)?),
            };
            Ok(Self {
                rank,
                ranks,
                core_mode,
                dim: cfg.dim,
                vocab_size: cfg.vocab_size,
                arena,
                views,
                trellis,
                trellis_index,
                fp8_shapes,
                embedding,
            })
        })
    }

    pub fn layout(&self) -> &WeightArenaLayout {
        self.arena.layout()
    }

    pub fn trellis_weights(&self) -> &[CoreWeights<'a>] {
        &self.trellis
    }

    pub fn trellis_weight(&self, idx: usize) -> Result<&CoreWeights<'a>> {
        self.trellis
            .get(idx)
            .with_context(|| format!("NemoChonk rank {} lacks trellis weight #{idx}", self.rank))
    }

    pub fn head_trellis_index(&self) -> Option<usize> {
        self.trellis_index.get("output").copied()
    }

    pub fn fp8_trunk_body_shapes(&self) -> Vec<(usize, usize)> {
        let mut shapes: Vec<(usize, usize)> = self
            .fp8_shapes
            .iter()
            .filter(|(stem, _)| stem.as_str() != "output" && !stem.starts_with("mtp_layers."))
            .map(|(_, &[n, k])| (k, n))
            .collect();
        shapes.sort_unstable();
        shapes.dedup();
        shapes
    }

    pub fn fp8_mtp_body_shapes(&self) -> Vec<(usize, usize)> {
        let mut shapes: Vec<(usize, usize)> = self
            .fp8_shapes
            .iter()
            .filter(|(stem, _)| stem.starts_with("mtp_layers."))
            .map(|(_, &[n, k])| (k, n))
            .collect();
        shapes.sort_unstable();
        shapes.dedup();
        shapes
    }

    pub fn has_fp8_head(&self) -> bool {
        self.fp8_shapes.contains_key("output")
    }

    pub fn get(&self, name: &str) -> Result<Buffer> {
        Ok(self
            .views
            .get(name)
            .with_context(|| format!("NemoChonk rank {} lacks weight {name}", self.rank))?
            .buffer)
    }

    fn linear(&self, stem: &str, k: usize, n: usize) -> Result<LinearWeight> {
        if let Some(&index) = self.trellis_index.get(stem) {
            return Ok(LinearWeight::Trellis { index, k, n });
        }
        if self.core_mode == CoreNumericsMode::Fp8Block128 && self.fp8_shapes.contains_key(stem) {
            let [fp8_name, scale_name] = core::fp8_arena_names(stem);
            return Ok(LinearWeight::BlockFp8 {
                values: self.get(&fp8_name)?,
                scales: self.get(&scale_name)?,
                k,
                n,
            });
        }
        let w = self.get(&format!("{stem}.weight"))?;
        let s_name = format!("{stem}.qscale_weight");
        if self.core_mode == CoreNumericsMode::Mxfp8W8A8 {
            if let Some(s) = self.views.get(&s_name) {
                return Ok(LinearWeight::Mxfp8 {
                    payload: w,
                    scales: s.buffer,
                    k,
                    n,
                });
            }
        }
        Ok(LinearWeight::Bf16 { weight: w, k, n })
    }

    pub fn head(&self) -> Result<LinearWeight> {
        self.linear("output", self.dim, self.vocab_size)
    }

    pub fn final_norm(&self) -> Result<Buffer> {
        self.get("norm.weight")
    }

    pub fn wide_readout(&self) -> Result<Buffer> {
        self.get("wide_residual_readout.read_logit")
    }

    pub fn attention_norm(&self, sublayer: usize) -> Result<Buffer> {
        self.get(&format!("layers.{sublayer}.attention_norm.weight"))
    }

    pub fn attention_conn(&self, sublayer: usize) -> Result<WideConnWeights> {
        self.wide_conn(&format!("layers.{sublayer}.attention_connection"))
    }

    pub fn ffn_norm(&self, sublayer: usize) -> Result<Buffer> {
        self.get(&format!("layers.{sublayer}.ffn_norm.weight"))
    }

    pub fn ffn_conn(&self, sublayer: usize) -> Result<WideConnWeights> {
        self.wide_conn(&format!("layers.{sublayer}.ffn_connection"))
    }

    fn wide_conn(&self, prefix: &str) -> Result<WideConnWeights> {
        Ok(WideConnWeights {
            read_logit: self.get(&format!("{prefix}.reader.read_logit"))?,
            write_logit: self.get(&format!("{prefix}.writer.write_logit"))?,
            retention_logit: self.get(&format!("{prefix}.writer.discount.retention_logit"))?,
        })
    }

    pub fn gdp(&self, cfg: &NemoChonkConfig, sublayer: usize) -> Result<GdpWeights> {
        let a = format!("layers.{sublayer}.attention");
        let d = cfg.dim;
        let ([q, k, v], out) = gdp_projection_widths(cfg, self.ranks)?;
        let qkv = if let Some(fused) = self.views.get(&format!("{a}.wqkv.weight")) {
            GdpQkv::Fused(fused.buffer)
        } else {
            GdpQkv::Split {
                wq: self.linear(&format!("{a}.wq"), d, q)?,
                wk: self.linear(&format!("{a}.wk"), d, k)?,
                wv: self.linear(&format!("{a}.wv"), d, v)?,
            }
        };
        Ok(GdpWeights {
            qkv,
            wo_gate: self.linear(&format!("{a}.wo_gate"), d, out)?,
            w_decay: self.get(&format!("{a}.w_decay.weight"))?,
            w_beta: self.get(&format!("{a}.w_beta.weight"))?,
            wo: self.linear(&format!("{a}.wo"), out, d)?,
            conv_w: self.get(&format!("{a}.conv_w"))?,
            a_log: self.get(&format!("{a}.decay.A_log"))?,
            dt_bias: self.get(&format!("{a}.decay.dt_bias"))?,
            o_norm: self.get(&format!("{a}.o_norm.weight"))?,
        })
    }

    pub fn dsa(&self, cfg: &NemoChonkConfig, sublayer: usize, has_indexer: bool) -> Result<DsaWeights> {
        let d = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let a = format!("layers.{sublayer}.attention");
        let indexer = if has_indexer {
            Some(self.indexer(&format!("{a}.indexer"), d, cfg.dsa.n_heads, cfg.dsa.head_dim)?)
        } else {
            None
        };
        Ok(DsaWeights {
            wq: self.linear(&format!("{a}.wq"), d, q_dim)?,
            wk: self.linear(&format!("{a}.wk"), d, kv_dim)?,
            wv: self.linear(&format!("{a}.wv"), d, kv_dim)?,
            wo: self.linear(&format!("{a}.wo"), q_dim, d)?,
            indexer,
        })
    }

    fn indexer(
        &self,
        prefix: &str,
        dim: usize,
        n_heads: usize,
        head_dim: usize,
    ) -> Result<IndexerWeights> {
        Ok(IndexerWeights {
            q_input_norm_w: self.get(&format!("{prefix}.q_input_norm.weight"))?,
            q_input_norm_b: self.get(&format!("{prefix}.q_input_norm.bias"))?,
            wq_b: self.linear(&format!("{prefix}.wq_b"), dim, n_heads * head_dim)?,
            wk: self.get(&format!("{prefix}.wk.weight"))?,
            k_norm_w: self.get(&format!("{prefix}.k_norm.weight"))?,
            k_norm_b: self.get(&format!("{prefix}.k_norm.bias"))?,
            weights_proj: self.get(&format!("{prefix}.weights_proj.weight"))?,
        })
    }

    pub fn dense_ffn(&self, cfg: &NemoChonkConfig, sublayer: usize) -> Result<ClampedFfnWeights> {
        let p = format!("layers.{sublayer}.ffn.ffn");
        let inter = cfg.hidden_dim / self.ranks;
        Ok(ClampedFfnWeights {
            w1: self.linear(&format!("{p}.w1"), cfg.dim, inter)?,
            w2: self.linear(&format!("{p}.w2"), inter, cfg.dim)?,
        })
    }

    pub fn moe_core(&self, cfg: &NemoChonkConfig, sublayer: usize) -> Result<MoeCoreWeights> {
        let p = format!("layers.{sublayer}");
        let total_shared_w = cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts;
        let split_shared = self.ranks <= 1
            || (!(self.core_mode.is_trellis() || self.core_mode.is_block_fp8())
                || cuteafd_loader_nemochonk::families::nemochonk::core::shared_expert_splits_h128(
                    cfg, self.ranks,
                ));
        let shared_w = if split_shared {
            total_shared_w / self.ranks
        } else {
            total_shared_w
        };
        Ok(MoeCoreWeights {
            gate: self.get(&format!("{p}.gate.weight"))?,
            router_biases: self.get(&format!("{p}.router_biases"))?,
            down_proj: self.get(&format!("{p}.routed_expert_down_proj.weight"))?,
            latent_norm: self.get(&format!("{p}.routed_expert_norm.weight"))?,
            up_proj: self.get(&format!("{p}.routed_expert_up_proj.weight"))?,
            shortcut_reader: cfg
                .moe
                .shortcut_moe_pos1
                .then(|| self.get(&format!("{p}.shortcut_moe_reader.read_logit")))
                .transpose()?,
            shortcut_norm: cfg
                .moe
                .shortcut_moe_pos1
                .then(|| self.get(&format!("{p}.shortcut_moe_pre_norm.weight")))
                .transpose()?,
            shared: ClampedFfnWeights {
                w1: self.linear(&format!("{p}.shared_experts.w1"), cfg.dim, shared_w)?,
                w2: self.linear(&format!("{p}.shared_experts.w2"), shared_w, cfg.dim)?,
            },
        })
    }

    pub fn mtp_core(&self, cfg: &NemoChonkConfig) -> Result<MtpCoreWeights> {
        let mtp = cfg.mtp.as_ref().context("NemoChonk config lacks mtp")?;
        let d = cfg.dim;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let shared_w = cfg.moe.expert_hidden_dim * cfg.moe.num_shared_experts;
        let p = "mtp_layers.0";
        let a = "mtp_layers.0.attention";
        Ok(MtpCoreWeights {
            norm_e: self.get("mtp_norm_e.weight")?,
            norm_h: self.get("mtp_norm_h.weight")?,
            linear: self.linear("mtp_linear", 2 * d, d)?,
            attention_norm: self.get(&format!("{p}.attention_norm.weight"))?,
            dsa: DsaWeights {
                wq: self.linear(&format!("{a}.wq"), d, q_dim)?,
                wk: self.linear(&format!("{a}.wk"), d, kv_dim)?,
                wv: self.linear(&format!("{a}.wv"), d, kv_dim)?,
                wo: self.linear(&format!("{a}.wo"), q_dim, d)?,
                indexer: Some(self.indexer(
                    &format!("{a}.indexer"),
                    d,
                    mtp.dsa.n_heads,
                    mtp.dsa.head_dim,
                )?),
            },
            ffn_norm: self.get(&format!("{p}.ffn_norm.weight"))?,
            moe: MoeCoreWeights {
                gate: self.get(&format!("{p}.gate.weight"))?,
                router_biases: self.get(&format!("{p}.router_biases"))?,
                down_proj: self.get(&format!("{p}.routed_expert_down_proj.weight"))?,
                latent_norm: self.get(&format!("{p}.routed_expert_norm.weight"))?,
                up_proj: self.get(&format!("{p}.routed_expert_up_proj.weight"))?,
                shortcut_reader: None,
                shortcut_norm: mtp
                    .shortcut_moe
                    .then(|| self.get(&format!("{p}.shortcut_moe_pre_norm.weight")))
                    .transpose()?,
                shared: ClampedFfnWeights {
                    w1: self.linear(&format!("{p}.shared_experts.w1"), d, shared_w)?,
                    w2: self.linear(&format!("{p}.shared_experts.w2"), shared_w, d)?,
                },
            },
            final_norm: self.get("mtp_norm.weight")?,
        })
    }

    /// Validate that every rank-owned block operand resolves cleanly in this arena.
    pub fn validate_trunk(&self, cfg: &NemoChonkConfig, ranks: usize) -> Result<()> {
        ensure!(
            self.ranks == ranks && self.rank < ranks,
            "NemoChonk trunk weights rank/ranks ({}/{}) differs from {ranks}",
            self.rank,
            self.ranks
        );
        let _ = (self.final_norm()?, self.wide_readout()?);
        if self.rank == 0 {
            ensure!(self.embedding.is_some(), "NemoChonk rank 0 lacks tok_embeddings");
        }
        if self.rank == weights::head_rank(ranks) {
            let _ = self.head()?;
        }
        for block in &cfg.blocks {
            let m = block.mixer_sublayer;
            let _ = (self.attention_norm(m)?, self.attention_conn(m)?);
            match block.mixer {
                BlockMixer::Gdp => {
                    let _ = self.gdp(cfg, m)?;
                }
                BlockMixer::Dsa { has_indexer, .. } => {
                    if cache::dsa_owner(cfg, block.block_idx, ranks) == Some(self.rank) {
                        let _ = self.dsa(cfg, m, has_indexer)?;
                    }
                }
            }
            match block.ffn {
                BlockFfn::None => {}
                BlockFfn::Dense { sublayer } => {
                    let _ = (self.ffn_norm(sublayer)?, self.ffn_conn(sublayer)?, self.dense_ffn(cfg, sublayer)?);
                }
                BlockFfn::Moe { sublayer } => {
                    let _ = (self.ffn_norm(sublayer)?, self.ffn_conn(sublayer)?, self.moe_core(cfg, sublayer)?);
                }
            }
        }
        Ok(())
    }
}

fn expected_plain_dtype(name: &str) -> DType {
    if name.ends_with(".router_biases") {
        DType::F32
    } else {
        DType::Bf16
    }
}

fn require_dtype<'c>(
    by_name: &BTreeMap<&'c str, &'c CheckpointTensor>,
    name: &str,
    expected: DType,
) -> Result<&'c CheckpointTensor> {
    let tensor = *by_name
        .get(name)
        .with_context(|| format!("NemoChonk checkpoint lacks {name}"))?;
    ensure!(
        tensor.meta.dtype == expected,
        "{name}: expected {expected:?} safetensors header, found {:?}",
        tensor.meta.dtype
    );
    Ok(tensor)
}

/// Validate that every source tensor for BF16->FP32 widening (`Job::Widen`) has a strict
/// `DType::Bf16` safetensors header before constructing any `Rect` or issuing any widening job.
#[cfg(test)]
fn bf16_widen_rects(
    checkpoint: &Checkpoint,
    by_name: &BTreeMap<&str, &CheckpointTensor>,
    members: &[&str],
) -> Result<Vec<Rect>> {
    let mut rects = Vec::with_capacity(members.len());
    for &name in members {
        require_dtype(by_name, name, DType::Bf16)?;
        rects.push(Rect::tensor(checkpoint, name, None, None)?);
    }
    Ok(rects)
}

fn bf16_widen_rects_for(
    checkpoint: &Checkpoint,
    by_name: &BTreeMap<&str, &CheckpointTensor>,
    cfg: &NemoChonkConfig,
    members: &[&str],
    rank: usize,
    ranks: usize,
) -> Result<Vec<Rect>> {
    let mut rects = Vec::with_capacity(members.len());
    for &name in members {
        let entry = require_dtype(by_name, name, DType::Bf16)?;
        let cut = cut_for(cfg, name, &entry.meta.shape, rank, ranks);
        rects.push(rect_with_cut(checkpoint, name, cut)?);
    }
    Ok(rects)
}

fn widen_rects_to_f32(
    dense: &DenseLoad<'_>,
    device: Device<'_>,
    rects: &[Rect],
    dst: Buffer,
    label: &str,
) -> Result<()> {
    let mut jobs = Vec::with_capacity(rects.len());
    let (mut at, mut out) = (0usize, 0usize);
    for rect in rects {
        let widened = rect.bytes() * 2;
        jobs.push(Job::Widen {
            at,
            bytes: rect.bytes(),
            dst: crate::shared::prefix::view(dst, out, widened)?,
        });
        at += rect.bytes();
        out += widened;
    }
    ensure!(
        out == dst.bytes && at <= STEP_BYTES,
        "{label}: widened extent {out} != {} or staging {at} > {STEP_BYTES}",
        dst.bytes
    );
    dense.step(
        Step {
            device: device.id,
            rects: rects.to_vec(),
            jobs,
        },
        std::ptr::null_mut(),
    )
}

fn read_rect_bytes(checkpoint: &Checkpoint, name: &str, cut: Cut) -> Result<Vec<u8>> {
    let rect = rect_with_cut(checkpoint, name, cut)?;
    let mut out = vec![0u8; rect.bytes()];
    rect.read(&mut out)?;
    Ok(out)
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Exact IEEE-754 F32 -> OCP Float8 E4M3FN conversion (round-to-nearest-even,
/// saturating to `[-448.0, 448.0]`), matching `torch.float8_e4m3fn` bitwise.
#[inline]
pub fn f32_to_e4m3fn(val: f32) -> u8 {
    const E4M3_MAX: f32 = 448.0;
    if val.is_nan() {
        return 0x7F;
    }
    let clamped = val.clamp(-E4M3_MAX, E4M3_MAX);
    let bits = clamped.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits == 0 {
        return sign;
    }
    let f32_exp = ((abs_bits >> 23) & 0xFF) as i32;
    let f32_mant = abs_bits & 0x007F_FFFF;
    // Unbiased exponent = f32_exp - 127; E4M3 bias = 7 => biased E4M3 exp = f32_exp - 120.
    let e4_exp = f32_exp - 120;
    if e4_exp >= 1 {
        // Normal E4M3 value: keep top 3 of 23 mantissa bits, round-to-nearest-even on lower 20 bits.
        let top = f32_mant >> 20;
        let rem = f32_mant & 0x000F_FFFF;
        let half = 0x0008_0000;
        let round_up = rem > half || (rem == half && (top & 1) == 1);
        let mut exp_u = e4_exp as u32;
        let mut mant_u = top + u32::from(round_up);
        if mant_u == 8 {
            mant_u = 0;
            exp_u += 1;
        }
        // Saturate finite max 448.0 (`exp=15, mant=6`).
        if exp_u > 15 || (exp_u == 15 && mant_u > 6) {
            return sign | 0x7E;
        }
        return sign | (((exp_u << 3) | mant_u) as u8);
    }
    // Subnormal E4M3 value: magnitude = sig * 2^(f32_exp - 127 - 23), unit = 2^-9.
    // Shift right by (1 - e4_exp) + 20 = 21 - e4_exp from 24-bit significand `(1 << 23) | f32_mant`.
    let shift = 21 - e4_exp;
    if shift >= 26 {
        return sign;
    }
    let sig = 0x0080_0000u32 | f32_mant;
    let q = sig >> shift;
    let mask = (1u32 << shift) - 1;
    let rem = sig & mask;
    let half = 1u32 << (shift - 1);
    let round_up = rem > half || (rem == half && (q & 1) == 1);
    let mag = q + u32::from(round_up);
    if mag >= 8 {
        // Rounds up into smallest normal `exp=1, mant=0` (`0x08`).
        return sign | 0x08;
    }
    sign | (mag as u8)
}

/// Ask #301 load-time BF16 + FP32 `qscale_weight` -> OCP MXFP8 E4M3FN `[N, K]` + UE8M0 `[N, K/32]`,
/// matching `python/reference/families/nemochonk/ops.py:quantize_weight_to_mxfp8` bitwise.
pub fn quantize_bf16_weight_to_mxfp8(
    raw_weight_bf16: &[u8],
    weight_shape: &[usize],
    raw_scale_f32: &[u8],
    scale_shape: &[usize],
    stem: &str,
) -> Result<(Vec<u8>, Vec<u8>)> {
    ensure!(
        weight_shape.len() == 2 && scale_shape.len() == 2,
        "{stem}: expected 2D weight & qscale_weight, got {weight_shape:?} and {scale_shape:?}"
    );
    let (n, k) = (weight_shape[0], weight_shape[1]);
    let (sn, sk) = (scale_shape[0], scale_shape[1]);
    ensure!(
        sn == n && k % 32 == 0 && sk == k / 32,
        "{stem}: weight {weight_shape:?} incompatible with block-32 qscale_weight {scale_shape:?}"
    );
    ensure!(
        raw_weight_bf16.len() == n * k * 2 && raw_scale_f32.len() == sn * sk * 4,
        "{stem}: raw weight/scale byte extents mismatch shape"
    );

    let mut payload = vec![0u8; n * k];
    let mut scales = vec![0u8; sn * sk];

    for row in 0..n {
        for blk in 0..sk {
            let s_idx = row * sk + blk;
            let s_bits = u32::from_le_bytes(
                raw_scale_f32[s_idx * 4..s_idx * 4 + 4]
                    .try_into()
                    .unwrap(),
            );
            ensure!(
                (s_bits & 0x807F_FFFF) == 0,
                "{stem}: qscale_weight[{row},{blk}] (0x{s_bits:08x}) is not a positive power of 2"
            );
            let exp = (s_bits >> 23) & 0xFF;
            ensure!(
                (1..=254).contains(&exp),
                "{stem}: qscale_weight[{row},{blk}] exponent {exp} outside UE8M0 [1, 254]"
            );
            scales[s_idx] = exp as u8;
            let scale_f32 = f32::from_bits(s_bits);
            let base = (row * k + blk * 32) * 2;
            let out_base = row * k + blk * 32;
            for j in 0..32 {
                let w_bits = u16::from_le_bytes([raw_weight_bf16[base + j * 2], raw_weight_bf16[base + j * 2 + 1]]);
                let val = bf16_to_f32(w_bits) / scale_f32;
                payload[out_base + j] = f32_to_e4m3fn(val);
            }
        }
    }
    Ok((payload, scales))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e4m3fn_to_f32(code: u8) -> f32 {
        let sign = if (code & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
        let exp = ((code >> 3) & 0x0F) as i32;
        let mant = (code & 0x07) as f32;
        if exp == 0 {
            sign * mant * 2.0f32.powi(-9)
        } else {
            sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
        }
    }

    #[test]
    fn e4m3fn_conversion_matches_ocp_round_to_nearest_even_and_clamping() {
        // Exact round-trip for every finite E4M3FN code (0x00..=0x7E and 0x80..=0xFE).
        for sign in [0u8, 0x80u8] {
            for mag in 0u8..=0x7Eu8 {
                let code = sign | mag;
                let f = e4m3fn_to_f32(code);
                if mag == 0 {
                    assert_eq!(f32_to_e4m3fn(f) & 0x7F, 0);
                } else {
                    assert_eq!(f32_to_e4m3fn(f), code, "code=0x{code:02x} f={f}");
                }
            }
        }
        // Overflow saturation to +-448.0 (`0x7E` / `0xFE`).
        assert_eq!(f32_to_e4m3fn(500.0), 0x7E);
        assert_eq!(f32_to_e4m3fn(-9999.0), 0xFE);
        assert_eq!(f32_to_e4m3fn(f32::INFINITY), 0x7E);
        assert_eq!(f32_to_e4m3fn(f32::NEG_INFINITY), 0xFE);
        // Ties to even: halfway between 1.0 (0x38) and 1.125 (0x39) is 1.0625 -> rounds to even 0x38.
        assert_eq!(f32_to_e4m3fn(1.0625), 0x38);
        // Halfway between 1.125 (0x39) and 1.25 (0x3A) is 1.1875 -> rounds to even 0x3A.
        assert_eq!(f32_to_e4m3fn(1.1875), 0x3A);
        // Subnormal tie-to-even: halfway between 0 and 2^-9 is 2^-10 -> rounds to even 0x00.
        assert_eq!(f32_to_e4m3fn(2.0f32.powi(-10)), 0x00);
        // Halfway between 1*2^-9 (0x01) and 2*2^-9 (0x02) -> rounds to even 0x02.
        assert_eq!(f32_to_e4m3fn(1.5 * 2.0f32.powi(-9)), 0x02);
        // Subnormal rounding up into smallest normal 0x08 (2^-6 = 8*2^-9).
        assert_eq!(f32_to_e4m3fn(7.5 * 2.0f32.powi(-9)), 0x08);
    }

    #[test]
    fn mxfp8_weight_quantizer_packs_e4m3_and_ue8m0_and_rejects_bad_scales() -> Result<()> {
        let mut raw_w = Vec::new();
        for j in 0..32usize {
            let v = (j as f32 - 16.0) * 0.25;
            let bf16 = (v.to_bits() >> 16) as u16;
            raw_w.extend_from_slice(&bf16.to_le_bytes());
        }
        let scale = 0.5f32; // 2^-1 -> exp = 126
        let raw_s = scale.to_le_bytes();
        let (q, s) = quantize_bf16_weight_to_mxfp8(&raw_w, &[1, 32], &raw_s, &[1, 1], "test")?;
        assert_eq!(s, vec![126u8]);
        assert_eq!(q.len(), 32);
        for j in 0..32usize {
            let expected = (j as f32 - 16.0) * 0.25;
            let reconstructed = e4m3fn_to_f32(q[j]) * 0.5;
            assert!((reconstructed - expected).abs() < 1e-6, "j={j}");
        }
        // Non-power-of-two scale is rejected fail-closed.
        let bad_s = 0.75f32.to_le_bytes();
        assert!(quantize_bf16_weight_to_mxfp8(&raw_w, &[1, 32], &bad_s, &[1, 1], "bad").is_err());
        Ok(())
    }

    #[test]
    fn bf16_widen_rects_rejects_f32_headers_before_widening() -> Result<()> {
        use cuteafd_loader_io::SafetensorsTensorMetadata;
        let shard = "consolidated-0001-of-0001.safetensors".to_owned();
        let meta = |name: &str, dtype: DType, shape: Vec<usize>, byte_length: u64| CheckpointTensor {
            shard: shard.clone(),
            meta: SafetensorsTensorMetadata {
                name: name.to_owned(),
                dtype,
                shape,
                byte_offset: 0,
                byte_length,
            },
        };
        let mut tensors = vec![
            meta("layers.0.attention.q_conv1d.weight", DType::Bf16, vec![3072, 4], 3072 * 4 * 2),
            meta("layers.0.attention.k_conv1d.weight", DType::Bf16, vec![9216, 4], 9216 * 4 * 2),
            meta("layers.0.attention.v_conv1d.weight", DType::F32, vec![4608, 4], 4608 * 4 * 4),
            meta("layers.0.attention.decay.A_log", DType::F32, vec![24], 24 * 4),
            meta("layers.0.attention.decay.dt_bias", DType::Bf16, vec![24], 24 * 2),
            meta("layers.0.router_biases", DType::F32, vec![512], 512 * 4),
        ];
        tensors.sort_by(|a, b| a.meta.name.cmp(&b.meta.name));
        let weight_map: BTreeMap<String, String> = tensors
            .iter()
            .map(|t| (t.meta.name.clone(), shard.clone()))
            .collect();
        let checkpoint = Checkpoint {
            view: None,
            snapshot: std::path::PathBuf::from("/nonexistent"),
            config: serde_json::json!({}),
            quantize_config: None,
            weight_map,
            tensors,
            missing_shards: Vec::new(),
            shard_bytes: 0,
        };
        let by_name: BTreeMap<&str, &CheckpointTensor> = checkpoint
            .tensors
            .iter()
            .map(|t| (t.meta.name.as_str(), t))
            .collect();

        // BF16 decay tensor succeeds.
        let ok_rects = bf16_widen_rects(&checkpoint, &by_name, &["layers.0.attention.decay.dt_bias"])?;
        assert_eq!(ok_rects.len(), 1);
        assert_eq!(ok_rects[0].bytes(), 48);

        // F32 decay.A_log fails closed with a clear dtype error.
        let err_a = bf16_widen_rects(&checkpoint, &by_name, &["layers.0.attention.decay.A_log"])
            .unwrap_err()
            .to_string();
        assert!(
            err_a.contains("Bf16") && err_a.contains("F32") && err_a.contains("decay.A_log"),
            "unexpected dtype error: {err_a}"
        );

        // Mixed conv1d group with one F32 member fails closed before issuing any widening job.
        let err_conv = bf16_widen_rects(
            &checkpoint,
            &by_name,
            &[
                "layers.0.attention.q_conv1d.weight",
                "layers.0.attention.k_conv1d.weight",
                "layers.0.attention.v_conv1d.weight",
            ],
        )
        .unwrap_err()
        .to_string();
        assert!(
            err_conv.contains("Bf16") && err_conv.contains("F32") && err_conv.contains("v_conv1d"),
            "unexpected conv dtype error: {err_conv}"
        );

        // Plain dtype helper enforces F32 on router_biases and BF16 elsewhere.
        assert_eq!(expected_plain_dtype("layers.0.router_biases"), DType::F32);
        assert_eq!(expected_plain_dtype("layers.0.gate.weight"), DType::Bf16);
        assert!(require_dtype(&by_name, "layers.0.router_biases", DType::F32).is_ok());
        assert!(require_dtype(&by_name, "layers.0.router_biases", DType::Bf16).is_err());
        Ok(())
    }

    #[test]
    fn gdp_rank_widths_match_loaded_slices_and_bound_projections() -> Result<()> {
        use crate::families::nemochonk::{options::tests::{flash_config, nano_config}, programs};
        use cuteafd_ffi::nemochonk::NemoChonkProjectionOutput::{Bf16, F32};

        for cfg in [nano_config(), flash_config()] {
            let g = &cfg.gdp;
            let d = cfg.dim;
            let layer = cfg.blocks.iter().find(|b| b.is_gdp()).unwrap().mixer_sublayer;
            for ranks in [1, 2] {
                let ([q, k, v], out) = gdp_projection_widths(&cfg, ranks)?;
                let bound = programs::geometry(&cfg, ranks)?.bf16_projection_shapes();
                assert!(bound.contains(&(d, q + k + v, Bf16)));
                assert!(bound.contains(&(d, out, Bf16)));
                assert!(bound.contains(&(out, d, if ranks == 2 { F32 } else { Bf16 })));
                for (stem, full, local) in [
                    ("wq", [g.q_dim(), d], [q, d]),
                    ("wk", [g.k_dim(), d], [k, d]),
                    ("wv", [g.v_dim(), d], [v, d]),
                    ("wo_gate", [g.out_dim(), d], [out, d]),
                    ("wo", [d, g.out_dim()], [d, out]),
                ] {
                    let name = format!("layers.{layer}.attention.{stem}.weight");
                    for rank in 0..ranks {
                        let cut = cut_for(&cfg, &name, &full, rank, ranks);
                        assert_eq!(sliced_2d_shape(&full, cut, &name)?, local, "{name}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn tp2_cut_classification_covers_gdp_1d_and_2d_dense_shared_dsa_and_mtp() -> Result<()> {
        let cfg = crate::families::nemochonk::options::tests::nano_config();
        // GDP 2D row-splits vs wo col-split vs 1D col-splits
        assert_eq!(
            cut_for(&cfg, "layers.0.attention.wq.weight", &[3072, 3072], 1, 2),
            Cut::Rows { rank: 1, ranks: 2 }
        );
        assert_eq!(
            cut_for(&cfg, "layers.0.attention.wk.weight", &[9216, 3072], 0, 2),
            Cut::Rows { rank: 0, ranks: 2 }
        );
        assert_eq!(
            cut_for(&cfg, "layers.0.attention.wo.weight", &[3072, 1536], 1, 2),
            Cut::Cols { rank: 1, ranks: 2 }
        );
        assert_eq!(
            cut_for(&cfg, "layers.0.attention.decay.A_log", &[24], 1, 2),
            Cut::Cols { rank: 1, ranks: 2 }
        );
        assert_eq!(
            cut_for(&cfg, "layers.0.attention.o_norm.weight", &[1536], 0, 2),
            Cut::Cols { rank: 0, ranks: 2 }
        );
        // Dense FFN (sublayer 1) w1 rows, w2 cols (both weight & qscale_weight)
        assert_eq!(
            cut_for(&cfg, "layers.1.ffn.ffn.w1.weight", &[12288, 3072], 0, 2),
            Cut::Rows { rank: 0, ranks: 2 }
        );
        assert_eq!(
            cut_for(&cfg, "layers.1.ffn.ffn.w1.qscale_weight", &[12288, 96], 1, 2),
            Cut::Rows { rank: 1, ranks: 2 }
        );
        assert_eq!(
            cut_for(&cfg, "layers.1.ffn.ffn.w2.weight", &[3072, 12288], 1, 2),
            Cut::Cols { rank: 1, ranks: 2 }
        );
        assert_eq!(
            cut_for(&cfg, "layers.1.ffn.ffn.w2.qscale_weight", &[3072, 384], 0, 2),
            Cut::Cols { rank: 0, ranks: 2 }
        );
        // Shared expert (sublayer 5) w1 rows, w2 cols
        assert_eq!(
            cut_for(&cfg, "layers.5.shared_experts.w1.weight", &[4096, 3072], 0, 2),
            Cut::Rows { rank: 0, ranks: 2 }
        );
        assert_eq!(
            cut_for(&cfg, "layers.5.shared_experts.w2.weight", &[3072, 4096], 1, 2),
            Cut::Cols { rank: 1, ranks: 2 }
        );
        // Whole-owned DSA, replicated latent/router, and whole MTP are never split
        assert_eq!(
            cut_for(&cfg, "layers.5.attention.wq.weight", &[4096, 3072], 0, 2),
            Cut::Whole
        );
        assert_eq!(
            cut_for(&cfg, "layers.5.routed_expert_down_proj.weight", &[768, 3072], 1, 2),
            Cut::Whole
        );
        assert_eq!(
            cut_for(&cfg, "mtp_layers.0.shared_experts.w1.weight", &[4096, 3072], 1, 2),
            Cut::Whole
        );
        assert_eq!(
            sliced_2d_shape(&[3072, 12288], Cut::Cols { rank: 1, ranks: 2 }, "w2")?,
            [3072, 6144]
        );
        assert_eq!(
            sliced_2d_shape(&[12288, 3072], Cut::Rows { rank: 0, ranks: 2 }, "w1")?,
            [6144, 3072]
        );
        Ok(())
    }

    /// Independently compute exact per-rank core arena regions straight from raw
    /// `fitq_manifest.json` JSON records and physical safetensors part lengths — without
    /// calling `Fitq2Catalog`, `CoreProjection`, `CoreWeightLayout`, or
    /// `trunk/mtp_core_regions_with_compact` — so any byte-formula bug is caught non-circularly.
    fn independent_manifest_core_regions(
        cfg: &NemoChonkConfig,
        raw_manifest: &serde_json::Value,
        manifest: &cuteafd_loader_io::formats::fitq2::Manifest,
        core_mode: CoreNumericsMode,
        rank: usize,
        ranks: usize,
        is_mtp: bool,
    ) -> Result<BTreeMap<String, usize>> {
        let tensors = raw_manifest["tensors"]
            .as_object()
            .context("raw fitq_manifest.json lacks tensors object")?;
        let mut expected = BTreeMap::new();
        let mut gdp_conv: BTreeMap<usize, usize> = BTreeMap::new();

        for (name, rec_json) in tensors {
            let kind = rec_json["kind"]
                .as_str()
                .with_context(|| format!("{name}: missing kind"))?;
            if kind == "signs" {
                continue;
            }
            if name.contains(".experts.") || weights::is_vision_tensor(name) {
                continue;
            }
            let Some(part) = weights::part(cfg, name) else {
                bail!("{name}: unexpected manifest record outside NemoChonk parts");
            };
            if is_mtp {
                if part != Part::MtpCore {
                    continue;
                }
            } else if !weights::is_trunk_core(part) {
                continue;
            }
            let share = if is_mtp {
                Share::Whole(rank)
            } else {
                let Some(sh) = weights::share_for_mode(cfg, part, ranks, core_mode) else {
                    continue;
                };
                sh
            };
            if let Share::Whole(owner) = share {
                if owner != rank {
                    continue;
                }
            }

            let phys_rec = manifest
                .records
                .get(name)
                .with_context(|| format!("{name}: missing parsed manifest record"))?;

            match kind {
                "packed" | "plain8" => {
                    let shape = rec_json["shape"]
                        .as_array()
                        .context("linear shape must be array")?;
                    ensure!(shape.len() == 2, "{name}: expected 2D shape");
                    let n = usize::try_from(shape[0].as_u64().context("shape[0]")?)?;
                    let k = usize::try_from(shape[1].as_u64().context("shape[1]")?)?;

                    let full_tile_bytes = if kind == "plain8" {
                        let bytes = n * k;
                        ensure!(
                            phys_rec.parts["u8"].byte_length == bytes as u64,
                            "{name}: raw u8 part length mismatch"
                        );
                        bytes
                    } else {
                        let words_per_tile = match rec_json["code"].as_str() {
                            Some("fq6") => 48usize,
                            other => bail!("{name}: unexpected core packed code {other:?}"),
                        };
                        let bytes = (k / 16) * (n / 16) * words_per_tile * 4;
                        ensure!(
                            phys_rec.parts["streams"].byte_length == bytes as u64,
                            "{name}: raw streams part length mismatch"
                        );
                        bytes
                    };
                    ensure!(
                        phys_rec.parts["s_row"].byte_length == (4 * n) as u64,
                        "{name}: raw FP32 s_row length != 4 * N"
                    );
                    ensure!(
                        phys_rec.parts["out_signs"].byte_length == (n / 8) as u64,
                        "{name}: raw out_signs bitset length != N / 8"
                    );

                    let (local_n, local_k, local_tiles) = if is_mtp || share != Share::Split {
                        (n, k, full_tile_bytes)
                    } else {
                        let is_input_split = name.ends_with(".attention.wo.weight")
                            || name.ends_with(".ffn.ffn.w2.weight")
                            || name.ends_with(".shared_experts.w2.weight");
                        if is_input_split {
                            (n, k / ranks, full_tile_bytes / ranks)
                        } else {
                            (n / ranks, k, full_tile_bytes / ranks)
                        }
                    };

                    let stem = name.strip_suffix(".weight").unwrap_or(name);
                    // Exact native resident extents: tiles + 4*N FP32 s_row, 2*K F16 input signs, 2*N F16 output signs.
                    let trellis_bytes = local_tiles + 4 * local_n;
                    let suh_bytes = 2 * local_k;
                    let svh_bytes = 2 * local_n;
                    assert!(expected.insert(format!("{stem}.trellis"), trellis_bytes).is_none());
                    assert!(expected.insert(format!("{stem}.suh"), suh_bytes).is_none());
                    assert!(expected.insert(format!("{stem}.svh"), svh_bytes).is_none());
                }
                "exact" => {
                    let shape = rec_json["shape"]
                        .as_array()
                        .context("exact shape must be array")?;
                    let elem_bytes: usize = match rec_json["dtype"].as_str() {
                        Some("U8" | "I8" | "F8_E4M3" | "F8_E5M2") => 1,
                        Some("BF16" | "F16" | "I16" | "U16") => 2,
                        Some("F32" | "I32" | "U32") => 4,
                        Some("I64" | "U64" | "F64") => 8,
                        other => bail!("{name}: unsupported exact dtype {other:?}"),
                    };
                    let mut raw_bytes = elem_bytes;
                    for d in shape {
                        raw_bytes *= usize::try_from(d.as_u64().context("shape dim")?)?;
                    }
                    ensure!(
                        phys_rec.parts["data"].byte_length == raw_bytes as u64,
                        "{name}: raw data part length {} != {raw_bytes}",
                        phys_rec.parts["data"].byte_length
                    );
                    let div = if !is_mtp && share == Share::Split { ranks } else { 1 };
                    if !is_mtp {
                        if let Part::Gdp { block } = part {
                            let sub = cfg.blocks[block].mixer_sublayer;
                            if let Some(tail) = name.strip_prefix(&format!("layers.{sub}.attention.")) {
                                if matches!(tail, "q_conv1d.weight" | "k_conv1d.weight" | "v_conv1d.weight") {
                                    *gdp_conv.entry(sub).or_insert(0) += (raw_bytes * 2) / div;
                                    continue;
                                }
                                if matches!(tail, "decay.A_log" | "decay.dt_bias") {
                                    assert!(expected.insert(name.clone(), (raw_bytes * 2) / div).is_none());
                                    continue;
                                }
                            }
                        }
                    }
                    assert!(expected.insert(name.clone(), raw_bytes / div).is_none());
                }
                other => bail!("{name}: unexpected manifest record kind {other:?}"),
            }
        }
        for (sub, bytes) in gdp_conv {
            assert!(expected
                .insert(format!("layers.{sub}.attention.conv_w"), bytes)
                .is_none());
        }
        Ok(expected)
    }

    /// Assert that `layout` matches `independent_regions` region-for-region, unpadded payload
    /// total, and 256-byte-aligned backing extent (zero unaccounted / "other" bytes).
    fn assert_arena_matches_independent(
        layout: &WeightArenaLayout,
        independent: &BTreeMap<String, usize>,
        label: &str,
    ) {
        assert_eq!(
            layout.views().len(),
            independent.len(),
            "{label}: region count mismatch"
        );
        for (name, &want_bytes) in independent {
            let view = layout
                .view(name)
                .unwrap_or_else(|| panic!("{label}: missing region {name}"));
            assert_eq!(
                view.bytes(),
                want_bytes,
                "{label}: region {name} bytes {} != independent {want_bytes}",
                view.bytes()
            );
        }
        let independent_payload_sum: usize = independent.values().sum();
        assert_eq!(
            layout.payload_bytes(),
            independent_payload_sum,
            "{label}: payload_bytes != independent manifest sum"
        );
        // Recompute 256-byte-aligned backing span directly from the ordered views to prove
        // padding is strictly inter-region alignment and zero bytes are unaccounted.
        let mut ordered: Vec<_> = layout.views().values().copied().collect();
        ordered.sort_by_key(|v| v.offset());
        let mut cursor = 0usize;
        for v in ordered {
            cursor = (cursor + WeightArenaLayout::ALIGNMENT - 1)
                & !(WeightArenaLayout::ALIGNMENT - 1);
            assert_eq!(v.offset(), cursor, "{label}: unexpected alignment gap");
            cursor += v.bytes();
        }
        assert_eq!(
            layout.bytes(),
            cursor,
            "{label}: backing bytes {} != aligned region span {cursor}",
            layout.bytes()
        );
    }

    #[test]
    fn fitq2_native_arena_plan_matches_independent_manifest_bytes_and_refuses_staging_until_1061() -> Result<()> {
        use cuteafd_loader_nemochonk::{
            placement::families::nemochonk as recipe,
            plan::families::nemochonk::{
                header_inventory,
                tests::{
                    nano_params_json, tiny_params_json, write_fitq2_nemochonk_snapshot_with_sha,
                    Fitq2FixtureOpts,
                },
            },
        };
        use cuteafd_loader_placement::{
            family_options::NemoChonkKvFormats,
            placement::planner as p,
            plan::checkpoint::{Checkpoint, CheckpointView, CoreView},
        };
        use cuteafd_loader_plan::plan::{MediaMode, PlanInput};
        use sha2::{Digest, Sha256};

        let sha = |bytes: &[u8]| format!("{:x}", Sha256::digest(bytes));

        // 1. Both `fq6` and `plain8`, TP1 & TP2, trunk & MTP:
        //    - Live staging fails closed explicitly naming `#1061` (no family-local staging!).
        //    - BOTH `fitq2_core_region_plan` AND `header_inventory` match an independent raw
        //      `fitq_manifest.json` byte walk (tiles + 4N FP32 s_row + 2K + 2N F16 signs + exact).
        for (core_code, want_bits) in [("fq6", 6u8), ("plain8", 8u8)] {
            let dir = tempfile::tempdir()?;
            let opts = Fitq2FixtureOpts {
                core_code,
                include_mtp: true,
                populate_payloads: false,
                ..Default::default()
            };
            let cfg = write_fitq2_nemochonk_snapshot_with_sha(
                dir.path(),
                &tiny_params_json(),
                &opts,
                &sha,
            );
            let view = CheckpointView::select(dir.path(), CoreView::Original)?;
            let checkpoint = Checkpoint::open_view(&view)?;
            let manifest = view.fitq2().expect("FITQ 2.0 manifest");
            let raw_manifest: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(dir.path().join("fitq_manifest.json"))?,
            )?;
            let input = PlanInput::open_view_with_families(&view, cuteafd_loader_nemochonk::FAMILIES)?;

            // Live weight mounting must fail closed naming #1061 (both via mode and via FITQ2 view).
            let mode = CoreNumericsMode::Fitq2Native { bits: want_bits };
            for check_mode in [mode, CoreNumericsMode::Bf16] {
                let err = check_fitq2_weight_staging_supported(&checkpoint, check_mode)
                    .expect_err("native FITQ 2.0 weight staging must fail closed until #1061");
                let msg = err.to_string();
                assert!(
                    msg.contains("#1061") && msg.contains("shared streaming staging"),
                    "{core_code} {check_mode:?}: expected #1061 refusal, got: {msg}"
                );
            }

            // Non-circular arena verification across TP1 & TP2 trunk + MTP.
            for ranks in [1usize, 2] {
                let inv = header_inventory(&cfg, &input, true, ranks, 0)?;
                for rank in 0..ranks {
                    let independent = independent_manifest_core_regions(
                        &cfg,
                        &raw_manifest,
                        manifest,
                        mode,
                        rank,
                        ranks,
                        false,
                    )?;
                    let (plan_mode, plan_layout, _) =
                        fitq2_core_region_plan(&cfg, &view, rank, ranks, false)?;
                    assert_eq!(plan_mode, mode);
                    let label = format!("{core_code} TP{ranks} r{rank} trunk");
                    assert_arena_matches_independent(&plan_layout, &independent, &format!("{label} plan"));
                    assert_arena_matches_independent(&inv.targets[rank], &independent, &format!("{label} inv"));
                    assert_eq!(
                        plan_layout.bytes(),
                        inv.targets[rank].bytes(),
                        "{label}: plan vs inventory aligned bytes"
                    );
                }

                let head = weights::head_rank(ranks);
                let independent_mtp = independent_manifest_core_regions(
                    &cfg,
                    &raw_manifest,
                    manifest,
                    mode,
                    head,
                    1,
                    true,
                )?;
                let (mtp_mode, mtp_layout, _) =
                    fitq2_core_region_plan(&cfg, &view, head, 1, true)?;
                assert_eq!(mtp_mode, mode);
                let (inv_mtp_core, _) = inv.mtp.as_ref().expect("MTP inventory");
                let label = format!("{core_code} TP{ranks} MTP");
                assert_arena_matches_independent(&mtp_layout, &independent_mtp, &format!("{label} plan"));
                assert_arena_matches_independent(inv_mtp_core, &independent_mtp, &format!("{label} inv"));
                assert_eq!(
                    mtp_layout.bytes(),
                    inv_mtp_core.bytes(),
                    "{label}: MTP plan vs inventory aligned bytes"
                );
            }
        }

        // 2. Non-FITQ2 checkpoints pass `check_fitq2_weight_staging_supported`.
        let non_fitq2 = Checkpoint {
            view: None,
            snapshot: std::path::PathBuf::from("/nonexistent"),
            config: serde_json::json!({}),
            quantize_config: None,
            weight_map: BTreeMap::new(),
            tensors: Vec::new(),
            missing_shards: Vec::new(),
            shard_bytes: 0,
        };
        check_fitq2_weight_staging_supported(&non_fitq2, CoreNumericsMode::Bf16)?;

        // 3. Full Nano FITQ 2.0 `recipe::solve` verifies `other_bytes == 0` AND admitted
        //    `nemochonk.r0.weights` / `nemochonk.mtp.weights` match the independent manifest walk!
        let nano_dir = tempfile::tempdir()?;
        let nano_cfg = write_fitq2_nemochonk_snapshot_with_sha(
            nano_dir.path(),
            &nano_params_json(),
            &Fitq2FixtureOpts {
                core_code: "fq6",
                include_mtp: true,
                populate_payloads: false,
                ..Default::default()
            },
            &sha,
        );
        let nano_view = CheckpointView::select(nano_dir.path(), CoreView::Original)?;
        let nano_manifest = nano_view.fitq2().expect("Nano FITQ 2.0 manifest");
        let nano_raw: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(nano_dir.path().join("fitq_manifest.json"))?,
        )?;
        let nano_input =
            PlanInput::open_view_with_families(&nano_view, cuteafd_loader_nemochonk::FAMILIES)?;
        let nano_inv = header_inventory(&nano_cfg, &nano_input, true, 1, 0)?;
        let nano_mode = CoreNumericsMode::Fitq2Native { bits: 6 };
        let ind_trunk = independent_manifest_core_regions(
            &nano_cfg,
            &nano_raw,
            nano_manifest,
            nano_mode,
            0,
            1,
            false,
        )?;
        let ind_mtp = independent_manifest_core_regions(
            &nano_cfg,
            &nano_raw,
            nano_manifest,
            nano_mode,
            0,
            1,
            true,
        )?;
        let (_, nano_trunk_plan, _) =
            fitq2_core_region_plan(&nano_cfg, &nano_view, 0, 1, false)?;
        let (_, nano_mtp_plan, _) = fitq2_core_region_plan(&nano_cfg, &nano_view, 0, 1, true)?;
        assert_arena_matches_independent(&nano_trunk_plan, &ind_trunk, "Nano fq6 trunk plan");
        assert_arena_matches_independent(&nano_inv.targets[0], &ind_trunk, "Nano fq6 trunk inv");
        assert_arena_matches_independent(&nano_mtp_plan, &ind_mtp, "Nano fq6 MTP plan");
        assert_arena_matches_independent(
            &nano_inv.mtp.as_ref().expect("Nano MTP").0,
            &ind_mtp,
            "Nano fq6 MTP inv",
        );

        let settings = recipe::Settings {
            context: p::Context::resolve(262_144, Some(262_144)),
            pool: Some(262_144),
            target: None,
            slots: 16,
            marks: 2,
            decode_rows: 64,
            device_sampling: true,
            prefill: p::PrefillShape { rows: 4096, waves: 1 },
            kv: NemoChonkKvFormats::DEFAULT,
            onboard: p::Pin::Auto,
            mtp: true,
            vision: MediaMode::Off,
            vision_replicas: 1,
            vision_peer_ranks: None,
            media_cache_bytes: 0,
            graphs: false,
            host_prefix: None,
            replies: Default::default(),
            weight_limit: None,
            peer_diagnostics: false,
            rtx_expert_workspace: None,
            mtp_expert_workspace: None,
            fitq_prefill: fitq_prefill::Request::Auto,
            trellis_scratch: None,
            head_trellis_scratch: None,
            mtp_trellis_scratch: None,
            spark_exl3_workspaces: None,
        };
        let budgets = vec![
            recipe::planned_budget(0, 96u64 << 30),
            p::Budget {
                id: "host".into(),
                locations: vec![p::Location::HOST, p::Location::PINNED],
                physical_bytes: 256u64 << 30,
                logical_bytes: 256u64 << 30,
                headroom: 26u64 << 30,
                baseline: p::Baseline::Sampled {
                    free: 200u64 << 30,
                    phase: p::Phase::Load,
                    source: "test".into(),
                },
            },
        ];
        let (solved, _, _) = recipe::solve(&nano_cfg, &nano_inv, &settings, budgets)
            .map_err(|r| anyhow::anyhow!("{r}"))?;
        let rtx0_items = solved.items(p::Location::coordinator(0)).unwrap();
        let other_bytes: u64 = rtx0_items
            .iter()
            .filter(|i| i.group.eq_ignore_ascii_case("other"))
            .map(|i| i.bytes)
            .sum();
        assert_eq!(other_bytes, 0, "Nano FITQ 2.0 rtx0 must have other_bytes == 0");
        let trunk_alloc = solved
            .facts
            .allocations
            .iter()
            .find(|a| a.id == "nemochonk.r0.weights" && a.view.is_none())
            .expect("admitted nemochonk.r0.weights backing allocation");
        let mtp_alloc = solved
            .facts
            .allocations
            .iter()
            .find(|a| a.id == "nemochonk.mtp.weights" && a.view.is_none())
            .expect("admitted nemochonk.mtp.weights backing allocation");
        assert_eq!(trunk_alloc.bytes, nano_trunk_plan.bytes() as u64);
        assert_eq!(mtp_alloc.bytes, nano_mtp_plan.bytes() as u64);
        Ok(())
    }
}
