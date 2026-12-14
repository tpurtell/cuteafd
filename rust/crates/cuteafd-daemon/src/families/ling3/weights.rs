//! One coordinator rank's Ling-3.2-flash target weights: one packed
//! [`DeviceWeightArena`] over the loader's [`target_regions`], the same list the
//! placement charges as `ling3.r{g}.weights`.
//!
//! Native FP8 E4M3 bytes and their FP32 128x128 grids land unchanged from the
//! checkpoint through the shared dense records (never dequantized). Fused
//! operands are adjacent placements: MLA `w_qkv_a` lands `q_a` then `kv_a`
//! rows and zeroes the pad rows to a whole 128-row block, its grid the two
//! grids back to back; KDA q|k|v depthwise taps widen BF16 -> F32 into the
//! core's `[3 x channels, K]`; MLA `kv_b` splits per head on the GPU into
//! `w_uk|s_uk|w_uv|s_uv` (`Job::AbsorbFp8`, bytes unchanged). On a pair each
//! rank keeps the loader's share (`weights::share`): KDA heads and FFN
//! neurons by rows, output projections by K, MLA layers whole on their owner,
//! the embedding on rank 0 and the vocabulary head on the last rank.
use crate::shared::experts::rtx::dense::{DenseLoad, Job, Operand, Rect, Step, STEP_BYTES};
use crate::shared::memory::{device::{Allocation, Device}, weight_arena::DeviceWeightArena};
use crate::shared::token_io::{EmbedPlacement, EmbedSource, TokenEmbedding};
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::ArenaTag;
use cuteafd_ffi::CuteafdDeviceBuffer as Buffer;
use cuteafd_loader::families::ling3::{
    weights::{self, Cut, Fill, Region},
    Ling3Attention, Ling3Config,
};
use cuteafd_loader::plan::checkpoint::Checkpoint;
use cuteafd_loader::serving_capacity::WeightArenaLayout;
use std::collections::BTreeMap;

const TAG: ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable> = ArenaTag::weights("ling3/target");
pub(super) const MTP_TAG: ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable> = ArenaTag::drafter_weights("ling3/mtp");

/// Header `(name, shape, bytes)` of every checkpoint tensor, in checkpoint order.
pub(crate) fn headers(checkpoint: &Checkpoint) -> Vec<(String, Vec<usize>, u64)> {
    checkpoint.tensors.iter().map(|t| (t.meta.name.clone(), t.meta.shape.clone(), t.meta.byte_length)).collect()
}

/// The rank's regions and the arena layout the placement charged for them.
pub(crate) fn arena(cfg: &Ling3Config, headers: &[(String, Vec<usize>, u64)], rank: usize, ranks: usize)
    -> Result<(Vec<Region>, WeightArenaLayout)> {
    let regions = weights::target_regions(cfg, headers, rank, ranks)?;
    let layout = WeightArenaLayout::new(format!("ling3.r{rank}.weights"),
        regions.iter().map(|region| (region.name.clone(), region.bytes)))?;
    Ok((regions, layout))
}

/// The NextN layer's regions and the arena layout the placement charged for them.
pub(crate) fn mtp_arena(cfg: &Ling3Config, headers: &[(String, Vec<usize>, u64)], ranks: usize)
    -> Result<(Vec<Region>, WeightArenaLayout)> {
    let regions = weights::mtp_regions(cfg, headers, ranks)?;
    ensure!(!regions.is_empty(), "Ling checkpoint has no NextN layer {}", cfg.mtp_layer());
    let layout = WeightArenaLayout::new("ling3.mtp.weights", regions.iter().map(|r| (r.name.clone(), r.bytes)))?;
    Ok((regions, layout))
}

/// Native FP8 values and their FP32 128x128 grid.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Fp8 {
    pub values: Buffer,
    pub scales: Buffer,
}

/// One KDA layer's operands on this rank.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KdaWeights {
    /// q, k, v, f, g member projections (`[d, hidden]` each).
    pub members: [Fp8; 5],
    pub o: Fp8,
    /// BF16 `b_proj` `[heads, hidden]`.
    pub beta: Buffer,
    pub conv: Buffer,
    pub a_log: Buffer,
    pub dt_bias: Buffer,
    pub norm: Buffer,
}

/// `g_proj` `[heads, hidden]` as stored: BF16 in the target's MLA layers, native FP8 in the
/// NextN layer.
#[derive(Debug, Clone, Copy)]
pub(crate) enum GateWeights {
    Bf16(Buffer),
    Fp8(Fp8),
}

/// One whole-owned MLA layer's operands.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaWeights {
    pub qkv_a: Fp8,
    pub q_norm: Buffer,
    pub kv_norm: Buffer,
    pub q_b: Fp8,
    pub uk: Fp8,
    pub uv: Fp8,
    pub gate: GateWeights,
    pub dense: Fp8,
}

/// A dense FFN or shared expert on this rank.
#[derive(Debug, Clone, Copy)]
pub(crate) struct FfnWeights {
    pub gate: Fp8,
    pub up: Fp8,
    pub down: Fp8,
}

/// The BF16 router weight `[experts, hidden]` and its FP32 selection bias.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RouterWeights {
    pub weight: Buffer,
    pub bias: Buffer,
}

/// The NextN glue, every operand BF16 (the release stores `eh_proj` without a scale).
#[derive(Debug, Clone, Copy)]
pub(crate) struct NextnWeights {
    pub enorm: Buffer,
    pub hnorm: Buffer,
    /// `[hidden, 2 x hidden]`: the embedding half first (`Numerics.mtp_concat` `embed_first`).
    pub eh_proj: Buffer,
    pub final_norm: Buffer,
}

pub(crate) struct RankWeights<'a> {
    pub rank: usize,
    arena: DeviceWeightArena<'a>,
    views: BTreeMap<String, Allocation<'a>>,
    /// The token table (rank 0).
    pub embedding: Option<TokenEmbedding<'a>>,
}

fn layer_prefix(layer: usize) -> String { format!("{}{layer}", weights::LAYERS) }

impl<'a> RankWeights<'a> {
    /// Mount rank `rank`'s regions on `device`.
    pub(crate) fn load(device: Device<'a>, checkpoint: &Checkpoint, cfg: &Ling3Config, rank: usize, ranks: usize)
        -> Result<Self> {
        let headers = headers(checkpoint);
        let (regions, layout) = arena(cfg, &headers, rank, ranks)?;
        Self::mount(device, checkpoint, cfg, rank, regions, layout, TAG)
    }

    /// The native NextN arena (`ling3.mtp.weights`) on the head rank of `ranks`: layer 72 in its
    /// source dtypes, fused like a target MLA layer, its own retired scope (`DraftLoad`).
    pub(crate) fn load_mtp(device: Device<'a>, checkpoint: &Checkpoint, cfg: &Ling3Config, ranks: usize)
        -> Result<Self> {
        let (regions, layout) = mtp_arena(cfg, &headers(checkpoint), ranks)?;
        Self::mount(device, checkpoint, cfg, weights::head_rank(ranks), regions, layout, MTP_TAG)
    }

    fn mount(device: Device<'a>, checkpoint: &Checkpoint, cfg: &Ling3Config, rank: usize, regions: Vec<Region>,
        layout: WeightArenaLayout, tag: ArenaTag<cuteafd_core::memory_layout::arena_class::Immutable>) -> Result<Self> {
        let embedding = regions.iter().find(|region| region.name == weights::EMBEDDING).map(|region| {
            let tensor = checkpoint.tensors.iter().find(|t| t.meta.name == region.name).context("Ling embedding header")?;
            EmbedSource::new(&checkpoint.snapshot, &tensor.shard, &tensor.meta, cfg.hidden)
        }).transpose()?;
        let arena = DeviceWeightArena::new(device, layout, tag)?;
        device.run(|| {
            let mount = |dense: &DenseLoad<'a>| -> Result<BTreeMap<String, Allocation<'a>>> {
                let mut views = BTreeMap::new();
                for region in regions.iter().filter(|region| region.name != weights::EMBEDDING) {
                    let view = arena.view(&region.name, region.bytes)?;
                    fill(dense, device, checkpoint, cfg, region, view.buffer)
                        .with_context(|| format!("mounting Ling weight {}", region.name))?;
                    views.insert(region.name.clone(), view);
                }
                Ok(views)
            };
            let dense = DenseLoad::mount(device.library);
            let (embedding, views) = match embedding {
                Some(source) => {
                    let (table, views) = TokenEmbedding::load_with(device.library, source, EmbedPlacement::Gpu,
                        || mount(&dense), |_, bytes| arena.view(weights::EMBEDDING, bytes))?;
                    (Some(table), views)
                }
                None => (None, mount(&dense)?),
            };
            Ok(Self { rank, arena, views, embedding })
        })
    }

    pub(crate) fn layout(&self) -> &WeightArenaLayout { self.arena.layout() }

    pub(crate) fn get(&self, name: &str) -> Result<Buffer> {
        Ok(self.views.get(name).with_context(|| format!("Ling rank {} holds no weight {name}", self.rank))?.buffer)
    }

    fn fp8(&self, stem: &str) -> Result<Fp8> {
        Ok(Fp8 { values: self.get(&format!("{stem}.weight"))?, scales: self.get(&format!("{stem}.weight_scale_inv"))? })
    }

    pub(crate) fn input_norm(&self, layer: usize) -> Result<Buffer> {
        self.get(&format!("{}.input_layernorm.weight", layer_prefix(layer)))
    }

    pub(crate) fn post_norm(&self, layer: usize) -> Result<Buffer> {
        self.get(&format!("{}.post_attention_layernorm.weight", layer_prefix(layer)))
    }

    pub(crate) fn final_norm(&self) -> Result<Buffer> { self.get(weights::FINAL_NORM) }

    /// The BF16 vocabulary head (head rank only).
    pub(crate) fn head(&self) -> Result<Buffer> { self.get(weights::HEAD) }

    pub(crate) fn kda(&self, cfg: &Ling3Config, layer: usize) -> Result<KdaWeights> {
        ensure!(cfg.attention.get(layer) == Some(&Ling3Attention::Kda), "Ling layer {layer} is not KDA");
        let a = format!("{}.attention", layer_prefix(layer));
        let member = |name: &str| self.fp8(&format!("{a}.{name}_proj"));
        Ok(KdaWeights {
            members: [member("q")?, member("k")?, member("v")?, member("f")?, member("g")?],
            o: member("o")?,
            beta: self.get(&format!("{a}.b_proj.weight"))?,
            conv: self.get(&weights::conv_name(&a))?,
            a_log: self.get(&format!("{a}.A_log"))?,
            dt_bias: self.get(&format!("{a}.dt_bias"))?,
            norm: self.get(&format!("{a}.o_norm.weight"))?,
        })
    }

    pub(crate) fn mla(&self, cfg: &Ling3Config, layer: usize) -> Result<MlaWeights> {
        ensure!(cfg.attention.get(layer) == Some(&Ling3Attention::Mla) || layer == cfg.mtp_layer(),
            "Ling layer {layer} is not MLA");
        let a = format!("{}.attention", layer_prefix(layer));
        let [uk, s_uk, uv, s_uv] = self.kv_b(cfg, &a)?;
        Ok(MlaWeights {
            qkv_a: Fp8 { values: self.get(&weights::qkv_a_name(&a))?, scales: self.get(&weights::qkv_a_scale_name(&a))? },
            q_norm: self.get(&format!("{a}.q_a_layernorm.weight"))?,
            kv_norm: self.get(&format!("{a}.kv_a_layernorm.weight"))?,
            q_b: self.fp8(&format!("{a}.q_b_proj"))?,
            uk: Fp8 { values: uk, scales: s_uk },
            uv: Fp8 { values: uv, scales: s_uv },
            gate: if self.views.contains_key(&format!("{a}.g_proj.weight_scale_inv")) {
                GateWeights::Fp8(self.fp8(&format!("{a}.g_proj"))?)
            } else { GateWeights::Bf16(self.get(&format!("{a}.g_proj.weight"))?) },
            dense: self.fp8(&format!("{a}.dense"))?,
        })
    }

    fn kv_b(&self, cfg: &Ling3Config, a: &str) -> Result<[Buffer; 4]> {
        let region = self.get(&weights::kv_b_name(a))?;
        let mut offset = 0;
        let parts = weights::kv_b_split_bytes(cfg).map(|bytes| {
            let part = crate::shared::prefix::view(region, offset, bytes);
            offset += bytes;
            part
        });
        let [uk, s_uk, uv, s_uv] = parts;
        Ok([uk?, s_uk?, uv?, s_uv?])
    }

    /// The dense FFN (`layer < first_dense`) or the MoE layer's shared expert.
    pub(crate) fn ffn(&self, cfg: &Ling3Config, layer: usize) -> Result<FfnWeights> {
        let m = format!("{}.mlp", layer_prefix(layer));
        let stem = if layer < cfg.first_dense { m } else { format!("{m}.shared_experts") };
        Ok(FfnWeights { gate: self.fp8(&format!("{stem}.gate_proj"))?, up: self.fp8(&format!("{stem}.up_proj"))?,
            down: self.fp8(&format!("{stem}.down_proj"))? })
    }

    /// The NextN glue of the MTP arena: `enorm`, `hnorm`, BF16 `eh_proj` and `final_layernorm`.
    pub(crate) fn nextn(&self, cfg: &Ling3Config) -> Result<NextnWeights> {
        let m = layer_prefix(cfg.mtp_layer());
        Ok(NextnWeights { enorm: self.get(&format!("{m}.enorm.weight"))?, hnorm: self.get(&format!("{m}.hnorm.weight"))?,
            eh_proj: self.get(&format!("{m}.eh_proj.weight"))?, final_norm: self.get(&format!("{m}.final_layernorm.weight"))? })
    }

    pub(crate) fn router(&self, layer: usize) -> Result<RouterWeights> {
        let m = format!("{}.mlp.gate", layer_prefix(layer));
        Ok(RouterWeights { weight: self.get(&format!("{m}.weight"))?, bias: self.get(&format!("{m}.expert_bias"))? })
    }
}

/// A header's rectangle under `cut`.
fn rect(checkpoint: &Checkpoint, name: &str, cut: Cut) -> Result<Rect> {
    let whole = Rect::tensor(checkpoint, name, None, None)?;
    let total = whole.rows.end;
    Ok(match cut {
        Cut::Whole => whole,
        Cut::Rows { rank, ranks } => {
            ensure!(total % ranks == 0, "{name}: {total} rows do not split over {ranks} ranks");
            whole.sub(rank * total / ranks..(rank + 1) * total / ranks)
        }
        Cut::Cols { rank, ranks } => {
            ensure!(whole.row_bytes % ranks == 0, "{name}: {} row bytes do not split over {ranks} ranks", whole.row_bytes);
            let width = whole.row_bytes / ranks;
            Rect { cols: rank * width..(rank + 1) * width, ..whole }
        }
    })
}

fn land(dense: &DenseLoad<'_>, device: Device<'_>, buffer: Buffer, lands: Vec<(Rect, usize)>) -> Result<()> {
    let bytes = lands.iter().map(|(rect, at)| at + rect.bytes()).max().unwrap_or(0);
    dense.operand(Operand { device: device.id, buffer, lands, bytes })
}

/// Fill `region` into its arena view `buffer`.
fn fill(dense: &DenseLoad<'_>, device: Device<'_>, checkpoint: &Checkpoint, cfg: &Ling3Config, region: &Region,
    buffer: Buffer) -> Result<()> {
    ensure!(buffer.bytes == region.bytes, "{}: arena view differs from its region", region.name);
    match &region.fill {
        Fill::Tensor { name, cut } => {
            let rect = rect(checkpoint, name, *cut)?;
            ensure!(rect.bytes() == region.bytes, "{name}: share of {} bytes, region {}", rect.bytes(), region.bytes);
            land(dense, device, buffer, vec![(rect, 0)])
        }
        Fill::QkvA { q_a, kv_a, pad } => {
            let (q, kv) = (rect(checkpoint, q_a, Cut::Whole)?, rect(checkpoint, kv_a, Cut::Whole)?);
            let filled = q.bytes() + kv.bytes();
            ensure!(filled + pad * cfg.hidden == region.bytes, "{}: q_a + kv_a + pad rows", region.name);
            if *pad > 0 {
                // The pad rows' output columns are never read; zero keeps them finite.
                device.library.cuda_zero_bytes(crate::shared::prefix::view(buffer, filled, pad * cfg.hidden)?,
                    pad * cfg.hidden)?;
            }
            let q_bytes = q.bytes();
            land(dense, device, buffer, vec![(q, 0), (kv, q_bytes)])
        }
        Fill::QkvAScale { q_a, kv_a } => {
            let (q, kv) = (rect(checkpoint, q_a, Cut::Whole)?, rect(checkpoint, kv_a, Cut::Whole)?);
            ensure!(q.bytes() + kv.bytes() == region.bytes, "{}: q_a and kv_a grids", region.name);
            let q_bytes = q.bytes();
            land(dense, device, buffer, vec![(q, 0), (kv, q_bytes)])
        }
        Fill::Conv { members, cut } => {
            let rects = members.iter().map(|name| rect(checkpoint, name, *cut)).collect::<Result<Vec<_>>>()?;
            let mut jobs = Vec::new();
            let (mut at, mut out) = (0, 0);
            for rect in &rects {
                let widened = rect.bytes() * 2;
                jobs.push(Job::Widen { at, bytes: rect.bytes(), dst: crate::shared::prefix::view(buffer, out, widened)? });
                at += rect.bytes();
                out += widened;
            }
            ensure!(out == region.bytes && at <= STEP_BYTES, "{}: widened taps differ from the region", region.name);
            dense.step(Step { device: device.id, rects, jobs }, std::ptr::null_mut())
        }
        Fill::KvB { weight, scale } => {
            let (heads, lat, nope, v) = (cfg.heads, cfg.kv_lora_rank, cfg.qk_nope_dim, cfg.v_head_dim);
            let grid = rect(checkpoint, scale, Cut::Whole)?;
            let values = rect(checkpoint, weight, Cut::Whole)?;
            let head_rows = nope + v;
            let head_bytes = head_rows * values.row_bytes;
            ensure!(values.row_bytes == lat && values.rows.end == heads * head_rows, "{weight}: per-head kv_b rows");
            let [uk, s_uk, uv, s_uv] = weights::kv_b_split_bytes(cfg);
            ensure!(uk + s_uk + uv + s_uv == region.bytes, "{}: kv_b split extents", region.name);
            let per_step = (STEP_BYTES - grid.bytes()) / head_bytes;
            ensure!(per_step > 0, "{weight}: one head exceeds the staging window");
            let part = |base: usize, per_head: usize, first: usize, count: usize|
                crate::shared::prefix::view(buffer, base + first * per_head, count * per_head);
            for first in (0..heads).step_by(per_step) {
                let count = per_step.min(heads - first);
                let rows = values.sub(first * head_rows..(first + count) * head_rows);
                let staged = rows.bytes();
                dense.step(Step { device: device.id, rects: vec![rows, grid.clone()], jobs: vec![Job::AbsorbFp8 {
                    at: 0, grid_at: staged, grid_bytes: grid.bytes(), row0: first * head_rows, heads: count, nope, v, lat,
                    uk: part(0, uk / heads, first, count)?, uk_scale: part(uk, s_uk / heads, first, count)?,
                    uv: part(uk + s_uk, uv / heads, first, count)?,
                    uv_scale: part(uk + s_uk + uv, s_uv / heads, first, count)? }] }, std::ptr::null_mut())?;
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Ling3Config { super::super::options::tests::config() }

    /// Release-shaped headers of every coordinator tensor (FP8 block grids, BF16 norms, routers).
    pub(crate) fn release_headers(cfg: &Ling3Config) -> Vec<(String, Vec<usize>, u64)> {
        let mut out = Vec::new();
        let fp8 = |out: &mut Vec<_>, name: String, n: usize, k: usize| {
            out.push((format!("{name}.weight"), vec![n, k], (n * k) as u64));
            out.push((format!("{name}.weight_scale_inv"), vec![n.div_ceil(128), k / 128],
                (n.div_ceil(128) * (k / 128) * 4) as u64));
        };
        let (h, d) = (cfg.hidden, cfg.kda_width());
        out.push((weights::EMBEDDING.into(), vec![cfg.vocab, h], (cfg.vocab * h * 2) as u64));
        out.push((weights::HEAD.into(), vec![cfg.vocab, h], (cfg.vocab * h * 2) as u64));
        out.push((weights::FINAL_NORM.into(), vec![h], (h * 2) as u64));
        for layer in 0..cfg.layers {
            let b = layer_prefix(layer);
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                out.push((format!("{b}.{norm}.weight"), vec![h], (h * 2) as u64));
            }
            let a = format!("{b}.attention");
            if cfg.attention[layer] == Ling3Attention::Kda {
                for proj in ["q_proj", "k_proj", "v_proj", "f_proj", "g_proj"] { fp8(&mut out, format!("{a}.{proj}"), d, h); }
                fp8(&mut out, format!("{a}.o_proj"), h, d);
                out.push((format!("{a}.b_proj.weight"), vec![cfg.heads, h], (cfg.heads * h * 2) as u64));
                for conv in ["q_conv1d", "k_conv1d", "v_conv1d"] {
                    out.push((format!("{a}.{conv}.weight"), vec![d, 1, 4], (d * 8) as u64));
                }
                out.push((format!("{a}.A_log"), vec![cfg.heads], (cfg.heads * 4) as u64));
                out.push((format!("{a}.dt_bias"), vec![d], (d * 4) as u64));
                out.push((format!("{a}.o_norm.weight"), vec![128], 256));
            } else {
                fp8(&mut out, format!("{a}.q_a_proj"), cfg.q_lora_rank, h);
                fp8(&mut out, format!("{a}.kv_a_proj_with_mqa"), 576, h);
                fp8(&mut out, format!("{a}.q_b_proj"), cfg.heads * 192, cfg.q_lora_rank);
                fp8(&mut out, format!("{a}.kv_b_proj"), cfg.heads * 256, 512);
                fp8(&mut out, format!("{a}.dense"), h, cfg.heads * 128);
                out.push((format!("{a}.g_proj.weight"), vec![cfg.heads, h], (cfg.heads * h * 2) as u64));
                out.push((format!("{a}.q_a_layernorm.weight"), vec![1536], 3072));
                out.push((format!("{a}.kv_a_layernorm.weight"), vec![512], 1024));
            }
            let m = format!("{b}.mlp");
            let (stem, width) = if layer < cfg.first_dense { (m.clone(), cfg.dense_intermediate) }
                else { (format!("{m}.shared_experts"), cfg.shared_intermediate) };
            for (proj, n, k) in [("gate_proj", width, h), ("up_proj", width, h), ("down_proj", h, width)] {
                fp8(&mut out, format!("{stem}.{proj}"), n, k);
            }
            if layer >= cfg.first_dense {
                out.push((format!("{m}.gate.weight"), vec![cfg.experts, h], (cfg.experts * h * 2) as u64));
                out.push((format!("{m}.gate.expert_bias"), vec![cfg.experts], (cfg.experts * 4) as u64));
            }
        }
        out.sort();
        out
    }

    /// The mounted arena is the placement's `ling3.r{g}.weights` extent, byte for byte,
    /// on one GPU and on each rank of a pair; every operand the layers bind has a region.
    #[test]
    fn arena_is_the_placement_target_and_holds_every_layer_operand() -> Result<()> {
        let cfg = cfg();
        let headers = release_headers(&cfg);
        for ranks in [1usize, 2] {
            let mut total = 0u64;
            for rank in 0..ranks {
                let (regions, layout) = arena(&cfg, &headers, rank, ranks)?;
                let planned = WeightArenaLayout::new(format!("ling3.r{rank}.weights"),
                    weights::target_regions(&cfg, &headers, rank, ranks)?.into_iter().map(|r| (r.name, r.bytes)))?;
                assert_eq!((layout.bytes(), layout.views()), (planned.bytes(), planned.views()));
                total += regions.iter().map(|r| r.bytes as u64).sum::<u64>();
                let has = |name: &str| regions.iter().any(|r| r.name == name);
                for layer in 0..cfg.layers {
                    let a = format!("{}.attention", layer_prefix(layer));
                    match cfg.attention[layer] {
                        Ling3Attention::Kda => {
                            assert!(has(&weights::conv_name(&a)) && has(&format!("{a}.q_proj.weight")));
                            assert!(!has(&format!("{a}.q_conv1d.weight")));
                        }
                        Ling3Attention::Mla => {
                            let owner = cuteafd_loader::families::ling3::cache::mla_owner(&cfg, layer, ranks) == Some(rank);
                            assert_eq!(has(&weights::qkv_a_name(&a)), owner, "layer {layer}");
                            assert_eq!(has(&weights::kv_b_name(&a)), owner);
                        }
                    }
                }
                assert_eq!(has(weights::EMBEDDING), rank == 0);
                assert_eq!(has(weights::HEAD), rank == ranks - 1);
            }
            if ranks == 1 {
                // Native FP8 lands unchanged; only the 9 qkv_a pads, the 63 F32 conv
                // widenings and the 9 kv_b scale broadcasts are larger than the headers.
                let headers_total: u64 = headers.iter().map(|(_, _, b)| *b).sum();
                let conv = 63 * 3 * 8192 * 4 * 2;
                let pad = 9 * 64 * 4096;
                let scales = 9 * (64 * 512 * 2 * 4 + 64 * 128 * 8 * 4 - 128 * 4 * 4);
                assert_eq!(total, headers_total + conv + pad + scales);
            }
        }
        Ok(())
    }
}
