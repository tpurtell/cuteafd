//! Header-native Kimi core trellis inventory. Source bytes and resident bytes
//! differ: a TP shard replicates the opposite-side H128 sign/scale vector.
use super::config::KimiK3Config;
use cuteafd_loader_placement::plan::checkpoint::Checkpoint;
use cuteafd_loader_placement::{formats::native_attention::Fp8Role, formats::native_attention::NativeLayout, formats::native_attention::NativeProjection};
pub use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::CoreSplit, formats::trellis_core::ProjectionScratchLayout, formats::trellis_core::ProjectionStorageLayout};
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;

pub const NATIVE_CORE_WIDTHS: &[usize] = &[4, 6, 8];
pub const FP8_DRAFT_HEAD_GROUP: &str = "Kimi FP8 draft head scratch";
pub const K6_DRAFT_HEAD_GROUP: &str = "Kimi K6 draft head scratch";
pub const HEAD_STEM: &str = "language_model.lm_head";

pub fn fp8_role(stem: &str) -> Fp8Role {
    let axis = split(stem).or_else(|| dense_ffn_split(stem));
    if stem == HEAD_STEM { return Fp8Role::exact("vocabulary head", true); }
    if stem.ends_with(".self_attn.kv_a_proj_with_mqa") {
        return Fp8Role::padded("MLA KV-A", axis.is_some(), 128);
    }
    let role = if stem.contains(".self_attn.") { "attention projection" }
        else if stem.contains(".shared_experts.") { "shared FFN projection" }
        else if stem.contains(".routed_expert_") { "routed latent projection" }
        else if stem.contains(".mlp.") { "dense FFN projection" }
        else { "non-core" };
    Fp8Role::exact(role, axis.is_some())
}

fn dense_ffn_split(stem: &str) -> Option<CoreSplit> {
    let (layer, leaf) = stem.strip_prefix("language_model.model.layers.")?.split_once('.')?;
    layer.parse::<usize>().ok()?;
    match leaf {
        "mlp.gate_proj" | "mlp.up_proj" => Some(CoreSplit::Output),
        "mlp.down_proj" => Some(CoreSplit::Input),
        _ => None,
    }
}

pub fn native_layout(stem: &str, p: &NativeProjection, rank: usize, ranks: usize) -> Result<NativeLayout> {
    ensure!(ranks > 0 && rank < ranks, "{stem}: invalid TP rank");
    let [mut n, mut k] = if p.fp8 { fp8_role(stem).stored_shape(p.shape)? } else { p.shape };
    match p.split {
        CoreSplit::Output => { ensure!(n % ranks == 0, "{stem}: uneven output split"); n /= ranks; }
        CoreSplit::Input => { ensure!(k % ranks == 0, "{stem}: uneven input split"); k /= ranks; }
        CoreSplit::Whole => ensure!(ranks == 1, "{stem}: whole projection cannot be split"),
    }
    ensure!(!p.fp8 || n % 128 == 0 && k % 128 == 0, "{stem}: TP slice breaks FP8 blocks");
    Ok(NativeLayout { stem: stem.into(), shape: [n, k], fp8: p.fp8, rank, ranks, split: p.split })
}

/// Only this explicit list can replace a BF16 core matrix. Everything else
/// (including layer-zero dense FFN, kv_b, KDA recurrence, router and embedding)
/// retains its checkpoint-native precision.
pub fn split(stem: &str) -> Option<CoreSplit> {
    if stem == "language_model.lm_head" { return Some(CoreSplit::Whole); }
    let rest = stem.strip_prefix("language_model.model.layers.")?;
    let (layer, leaf) = rest.split_once('.')?;
    let layer = layer.parse::<usize>().ok()?;
    match leaf {
        "self_attn.q_proj" | "self_attn.k_proj" | "self_attn.v_proj" |
        "self_attn.g_proj" | "self_attn.q_b_proj" => Some(CoreSplit::Output),
        "self_attn.o_proj" => Some(CoreSplit::Input),
        "self_attn.q_a_proj" | "self_attn.kv_a_proj_with_mqa" => Some(CoreSplit::Whole),
        "block_sparse_moe.shared_experts.gate_proj" | "block_sparse_moe.shared_experts.up_proj" if layer > 0 => Some(CoreSplit::Output),
        "block_sparse_moe.shared_experts.down_proj" if layer > 0 => Some(CoreSplit::Input),
        "block_sparse_moe.routed_expert_down_proj" | "block_sparse_moe.routed_expert_up_proj" if layer > 0 => Some(CoreSplit::Whole),
        _ => None,
    }
}

/// Named split-stage outputs retained beside the fused lane's existing arena.
/// Arena stages live within one unit's hook (`unit` rows); the peer meet
/// planes are row planes of the whole call (`rows`, windowed per unit).
pub fn intermediate_extents(rows: usize, unit: usize) -> Result<BTreeMap<&'static str, usize>> {
    intermediate_extents_for_ranks(rows, unit, 2)
}

pub fn intermediate_extents_for_ranks(rows: usize, unit: usize, ranks: usize) -> Result<BTreeMap<&'static str, usize>> {
    ensure!(matches!(ranks, 1 | 2), "Kimi K6 physical rank count");
    [("K6 q",12288/ranks,2),("K6 k",12288/ranks,2),("K6 v",12288/ranks,2),("K6 gate",12288,2),
        ("K6 q_a",1536,2),("K6 kv_a",640,2),("K6 q_b",18432,2),("K6 normalized",12288,2),
        ("K6 FFN gate",6144/ranks,2),("K6 FFN up",6144/ranks,2),("K6 attention partial",7168,2),
        ("K6 FFN partial",7168,2),("K6 reduced",7168,4)].into_iter()
        .map(|(name,width,element)| {
            let rows = if super::allocation::CORE_MEET_PLANES.contains(&name) { rows } else { unit };
            Ok((name,rows.checked_mul(width*element).context("K6 lane intermediate overflow")?))
        })
        .collect()
}

/// Split entrypoints can need separate scratch larger than the fused plane.
pub fn lane_extents(rows: usize, unit: usize, base_kda: usize, base_mla: usize,
    split_kda: usize, split_mla: usize) -> Result<BTreeMap<&'static str, usize>> {
    lane_extents_for_ranks(rows, unit, base_kda, base_mla, split_kda, split_mla, 2)
}

pub fn lane_extents_for_ranks(rows: usize, unit: usize, base_kda: usize, base_mla: usize,
    split_kda: usize, split_mla: usize, ranks: usize) -> Result<BTreeMap<&'static str, usize>> {
    let mut extents=intermediate_extents_for_ranks(rows, unit, ranks)?;
    if split_kda>base_kda {extents.insert("K6 KDA scratch",split_kda);}
    if split_mla>base_mla {extents.insert("K6 MLA scratch",split_mla);}
    Ok(extents)
}

/// Inert installed-package inspection, with no CUDA load or payload read.
pub fn package_lane_extents(manifest: &serde_json::Value, rows: usize, unit: usize) -> Result<BTreeMap<&'static str,usize>> {
    package_lane_extents_for_ranks(manifest, rows, unit, 2)
}

pub fn package_lane_extents_for_ranks(manifest: &serde_json::Value, rows: usize, unit: usize,
    ranks: usize) -> Result<BTreeMap<&'static str,usize>> {
    package_lane_extents_with_dsa(manifest, rows, unit, ranks, false, None, 64)
}

pub fn package_lane_extents_for_config(manifest: &serde_json::Value, cfg: &KimiK3Config, rows: usize,
    unit: usize, ranks: usize) -> Result<BTreeMap<&'static str,usize>> {
    package_lane_extents_with_dsa(manifest, rows, unit, ranks, cfg.dsa.is_some(), None, 64)
}

pub fn package_lane_extents_with_base(manifest: &serde_json::Value, cfg: &KimiK3Config,
    rows: usize, unit: usize, ranks: usize, base: &super::allocation::NativeLaneLayout)
    -> Result<BTreeMap<&'static str, usize>> {
    package_lane_extents_with_dsa(manifest, rows, unit, ranks, cfg.dsa.is_some(),
        Some((base.operands["KDA scratch"], base.operands["MLA producer scratch"])), base.decode_rows)
}

fn package_lane_extents_with_dsa(manifest: &serde_json::Value, rows: usize, unit: usize,
    ranks: usize, dsa: bool, live_base: Option<(usize, usize)>, decode_rows: usize) -> Result<BTreeMap<&'static str,usize>> {
    ensure!(matches!(ranks, 1 | 2), "Kimi K6 package physical rank count");
    let programs=manifest["programs"].as_array().context("Kimi K6 package program list")?;
    let scratch=|name: &str| -> Result<usize> {
        let entries=programs.iter().filter(|p|p["name"]==name).collect::<Vec<_>>();
        ensure!(entries.len()==1,"Kimi K6 package requires exactly one {name}");
        let scratch=entries[0]["scratch_bytes_at_capacity"].as_object().context("Kimi program scratch map")?;
        scratch.values().try_fold(0usize,|sum,value|sum.checked_add(usize::try_from(value.as_u64()?).ok()?))
            .context("Kimi package scratch extent")
    };
    let family = if dsa { "kimik31" } else { "kimik3" };
    let split_prefix = if dsa { "kimik31_" } else { "" };
    let decode_cap = super::decode_capacity(decode_rows);
    let mut base_kda=0;let mut split_kda=0;let mut base_mla=0;let mut split_mla=0;
    for capacity in [decode_cap, 4096] {
        let kda_prefix = if ranks == 1 { "kda_fused_h96".into() } else { format!("{family}_kda") };
        base_kda=base_kda.max(scratch(&format!("{kda_prefix}_m{capacity}"))?);
        split_kda=split_kda.max(scratch(&format!("kda_core_h{}_m{capacity}", 96 / ranks))?);
        for heads in [48,96] {
            base_mla=base_mla.max(scratch(&format!("kimik3_mla_stock_query_h{heads}_m{capacity}"))?);
        }
    }
    for stride in [576,640] {for cache in ["","_fp8"] {
        split_mla=split_mla.max(scratch(&format!("{split_prefix}mla_rank_norm_kv{stride}{cache}_m4096"))?);
    }}
    let (base_kda, base_mla) = live_base.unwrap_or((base_kda, base_mla));
    lane_extents_for_ranks(rows,unit,base_kda,base_mla,split_kda,split_mla,ranks)
}

pub fn exchange_recv_bytes(rows: usize) -> Result<usize> {
    ensure!((1..=4096).contains(&rows), "Kimi exchange row capacity");
    Ok((rows * 7168 * 2).max(256))
}

impl CoreInventory {
    pub fn has_split_core(&self) -> bool { !self.projections.is_empty() || !self.native.is_empty() }

    /// Header-only equivalent of [`Self::has_split_core`] from a selected [`CheckpointView`],
    /// used by pre-stop settings-only checks without reading safetensors shard payloads.
    /// Fails closed (`Ok(false)`) when a plain snapshot carries neither an index nor safetensors.
    pub fn view_has_split_core(view: &cuteafd_loader_placement::plan::checkpoint::CheckpointView) -> Result<bool> {
        if !view.fp8_tensors().is_empty() {
            return Ok(true);
        }
        let is_core_trellis = |name: &str| {
            !name.contains(".experts.")
                && (name.starts_with("language_model.model.") || name.starts_with("language_model.lm_head."))
                && name.strip_suffix(".trellis").is_some_and(|stem| split(stem).is_some())
        };
        if let Some(weight_map) = view.weight_map() {
            return Ok(weight_map.keys().any(|name| is_core_trellis(name)));
        }
        let has_safetensors = std::fs::read_dir(view.snapshot())
            .map(|entries| entries.filter_map(Result::ok).any(|entry| {
                entry.path().extension().and_then(|ext| ext.to_str()) == Some("safetensors")
            }))
            .unwrap_or(false);
        if !has_safetensors {
            return Ok(false);
        }
        let checkpoint = Checkpoint::open_view(view)?;
        Ok(checkpoint.tensors.iter().any(|tensor| is_core_trellis(&tensor.meta.name)))
    }

    pub fn compact_head(&self) -> bool { self.projections.contains_key(HEAD_STEM) || self.native.contains_key(HEAD_STEM) }

    pub fn fp8_head(&self) -> Result<Option<NativeLayout>> {
        self.native.get(HEAD_STEM).map(|p| native_layout(HEAD_STEM, p, 0, 1)).transpose()
    }

    /// All native body projection routes that placement may select, resolved before allocation.
    /// Tuple fields are (K, N, FP8 storage, F32 TP2 partial output).
    pub fn native_geometries(&self, ranks: usize) -> Result<Vec<(usize, usize, bool, bool)>> {
        Ok(self.native_layouts(ranks)?.iter().map(|layout| (layout.shape[1], layout.shape[0], layout.fp8,
            layout.ranks == 2 && layout.split == CoreSplit::Input))
            .collect::<std::collections::BTreeSet<_>>().into_iter().collect())
    }

    pub fn native_layouts(&self, ranks: usize)
        -> Result<Vec<cuteafd_loader_placement::formats::native_attention::NativeLayout>> {
        ensure!(matches!(ranks, 1 | 2), "Kimi native attention physical rank count");
        let mut layouts = Vec::new();
        for (stem, projection) in &self.native {
            if stem == HEAD_STEM { continue; }
            let mla = stem.ends_with(".q_b_proj") || (stem.contains(".self_attn.") && stem.rsplit_once('.').is_some_and(|(group, _)| {
                let qa = format!("{group}.q_a_proj");
                self.projections.contains_key(&qa) || self.native.contains_key(&qa)
            }));
            let worlds: &[usize] = if ranks == 1 || projection.split == CoreSplit::Whole { &[1] }
                else if mla { &[1, 2] } else { &[2] };
            for &world in worlds {
                layouts.push(native_layout(stem, projection, 0, world)?);
            }
        }
        Ok(layouts)
    }

    /// Serialized native records reuse one mapped BF16 source and quant table.
    /// Partial input-column reads also retain a full-width host row window.
    pub fn native_mount_load(&self, ranks: usize) -> Result<cuteafd_loader_placement::shared::dense_read::MountLoad> {
        use cuteafd_loader_placement::{shared::dense_read::MountLoad, shared::dense_read::ReadBatch, shared::dense_read::STEP_BYTES};
        ensure!(matches!(ranks, 1 | 2), "Kimi native mount physical rank count");
        let mut owner = MountLoad::default();
        for projection in self.native.values() {
            for world in [1, ranks] {
                let [n, k] = projection.shape;
                let (rows, cols) = match projection.split {
                    CoreSplit::Output => (n / world, k),
                    CoreSplit::Input => (n, k / world),
                    CoreSplit::Whole => (n, k),
                };
                let row_bytes = k.checked_mul(2).context("Kimi native source row overflow")?;
                let width = cols.checked_mul(2).context("Kimi native source slice overflow")?;
                if projection.fp8 {
                    let per = (cuteafd_ffi::push_ring::DEFAULT_SLOT_BYTES / width / 128).max(1) * 128;
                    let batch_rows = rows.min(per);
                    let mut load = MountLoad::read(ReadBatch::new(batch_rows, row_bytes, width, usize::MAX)?);
                    load.pinned_tables = cuteafd_ffi::programs::fp8_load_table_bytes(batch_rows, 128)? as u64;
                    owner.merge(load);
                } else {
                    owner.merge(MountLoad::read(ReadBatch::new(rows, row_bytes, width, STEP_BYTES)?));
                }
            }
        }
        Ok(owner)
    }

    pub fn native_attention_split(&self, ranks: usize) -> bool {
        ranks == 2 && self.native.values().any(|p| p.split == CoreSplit::Input)
    }

    /// True when TP2 peer receive slots must hold full F32 `[rows, 7168]` partials
    /// (native split attention or native EXLR8 v4 K2 shared experts whose F32 partials
    /// are summed across TP2 ranks before `down_tp2_egress`).
    pub fn needs_f32_peer_receive(&self, ranks: usize) -> bool {
        self.native_attention_split(ranks) || (ranks == 2 && self.shared_pmul_k2)
    }

    /// Named lane scratch stages for native EXLR8 v4 K2 shared experts, sized directly
    /// from `pmul_k2_contract.py::workspace_bytes` (`rot = 2*M*K`, `partial = 4*M*N`)
    /// plus disjoint TP1/TP2 F32 reduction & egress planes. Zero dequant weight cache.
    pub fn shared_k2_stages(&self, rows: usize, unit: usize, ranks: usize)
        -> Result<BTreeMap<&'static str, usize>> {
        ensure!(matches!(ranks, 1 | 2), "Kimi shared K2 physical rank count");
        if !self.shared_pmul_k2 {
            return Ok(BTreeMap::new());
        }
        let width = cuteafd_ffi::pmul_k2::INTERMEDIATE / ranks;
        let hidden = cuteafd_ffi::pmul_k2::HIDDEN;
        let mut stages = BTreeMap::new();
        // Phase-arena transient operands during the FFN phase on the lane stream.
        stages.insert("shared k2 rot", unit.checked_mul(hidden * 2).context("shared K2 rot overflow")?);
        stages.insert("shared k2 gate", unit.checked_mul(width * 2).context("shared K2 gate overflow")?);
        stages.insert("shared k2 up", unit.checked_mul(width * 2).context("shared K2 up overflow")?);
        // Exchange-visible / F32 meet planes outside the phase arena.
        stages.insert("shared k2 partial", rows.checked_mul(hidden * 4).context("shared K2 partial overflow")?);
        stages.insert("shared k2 egress", unit.checked_mul(hidden * 4).context("shared K2 egress overflow")?);
        if ranks == 2 {
            stages.insert("shared k2 summed", unit.checked_mul(hidden * 4).context("shared K2 summed overflow")?);
        }
        Ok(stages)
    }

    /// Native output projections retain unrotated F32 until the TP meet.
    /// Compact K6 keeps its original BF16 transformed-basis planes unchanged.
    pub fn native_attention_stages(&self, rows: usize, ranks: usize)
        -> Result<BTreeMap<&'static str, usize>> {
        ensure!(matches!(ranks, 1 | 2), "Kimi native attention physical rank count");
        if !self.native_attention_split(ranks) { return Ok(BTreeMap::new()); }
        let bytes = rows.checked_mul(7168 * 4).context("Kimi native attention partial overflow")?;
        let mut stages = BTreeMap::new();
        if self.native.iter().any(|(stem, p)| stem.contains(".self_attn.") && p.split == CoreSplit::Input) {
            stages.insert("native attention F32 partial", bytes);
        }
        if self.native.iter().any(|(stem, p)| !stem.contains(".self_attn.") && p.split == CoreSplit::Input) {
            stages.insert("native FFN F32 partial", bytes);
        }
        Ok(stages)
    }

    pub fn has_dense_fp8_ffn(&self) -> bool { self.native.keys().any(|stem| dense_ffn_split(stem).is_some()) }

    pub fn split_stages(&self, mut stages: BTreeMap<&'static str, usize>, unit: usize, ranks: usize, dense_width: usize)
        -> BTreeMap<&'static str, usize> {
        if self.has_dense_fp8_ffn() {
            for name in ["K6 FFN gate", "K6 FFN up"] { stages.insert(name, unit * (dense_width / ranks) * 2); }
        }
        stages
    }

    pub fn native_programs(&self, unit: usize, decode_rows: usize, ranks: usize,
        manifest: Option<&cuteafd_loader_placement::placement::inventory::ProgramsManifest>)
        -> Result<cuteafd_loader_placement::placement::planner::native_attention::NativePrograms> {
        use cuteafd_loader_placement::{placement::planner::native_attention::NativeProgram, placement::planner::native_attention::NativePrograms};
        use cuteafd_ffi::draft_projection::ProjectionOutput;
        let layouts = self.native_layouts(ranks)?;
        let requests = layouts.iter().map(|layout| NativeProgram { layout,
            output: if layout.ranks == 2 && layout.split == CoreSplit::Input {
                ProjectionOutput::F32
            } else { ProjectionOutput::Bf16 } }).collect::<Vec<_>>();
        let mut programs = NativePrograms::resolve_steps(&requests, decode_rows, unit.max(64), manifest)?;
        if let Some(head) = self.fp8_head()? {
            programs.merge(NativePrograms::resolve(&[NativeProgram { layout: &head, output: ProjectionOutput::F32 }], 64, manifest)?);
        }
        Ok(programs)
    }

    pub fn native_package_stages(&self, manifest: &serde_json::Value, rows: usize, unit: usize,
        ranks: usize) -> Result<BTreeMap<&'static str, usize>> {
        let manifest = cuteafd_loader_placement::placement::inventory::ProgramsManifest::from_manifest(manifest)?;
        self.native_stages_from_manifest(&manifest, rows, unit, 64, ranks)
    }

    pub fn native_stages_from_manifest(&self, manifest: &cuteafd_loader_placement::placement::inventory::ProgramsManifest,
        rows: usize, unit: usize, decode_rows: usize, ranks: usize) -> Result<BTreeMap<&'static str, usize>> {
        let mut stages = self.native_attention_stages(rows, ranks)?;
        let native = self.native_programs(unit, decode_rows, ranks, Some(manifest))?;
        if native.fp8_scratch_bytes != 0 {
            stages.insert("native attention FP8 scratch", usize::try_from(native.fp8_scratch_bytes)?);
        }
        Ok(stages)
    }

    pub fn attention_receive_bytes(&self, rows: usize, ranks: usize) -> Result<usize> {
        let base = exchange_recv_bytes(rows)?;
        Ok(if self.needs_f32_peer_receive(ranks) { base * 2 } else { base })
    }

    pub fn native_attention_receive_demand(&self, rows: usize, rank: u8, ranks: usize)
        -> Result<cuteafd_loader_placement::placement::Demand> {
        use cuteafd_core::memory_layout::{Basis, Category};
        let bytes = self.attention_receive_bytes(rows, ranks)? - exchange_recv_bytes(rows)?;
        let group = if self.native_attention_split(ranks) {
            "Kimi native attention F32 peer receive"
        } else {
            "Kimi shared K2 F32 peer receive"
        };
        Ok(cuteafd_loader_placement::placement::Demand::new(rank, Category::Workspace,
            group, bytes as u64, Basis::Exact))
    }
}

#[derive(Debug,Clone,PartialEq,Eq)]
pub struct CoreCharges {
    pub projection: Vec<Option<ProjectionScratchLayout>>,
    pub stages: BTreeMap<&'static str,usize>,
    pub stage_bytes: usize,
    pub native_stage_bytes: usize,
    pub receive: usize,
}
impl CoreCharges {
    /// `rows` lane rows of `unit`-row units: projections and the peer
    /// receive serve one unit's launch; meet planes span the lane.
    pub fn from_package(cfg: &KimiK3Config, core: &CoreInventory, rows: usize, unit: usize,
        manifest: &serde_json::Value) -> Result<Self> {
        Self::from_package_for_ranks(cfg, core, rows, unit, manifest, 2)
    }

    pub fn from_package_for_ranks(cfg: &KimiK3Config, core: &CoreInventory, rows: usize, unit: usize,
        manifest: &serde_json::Value, ranks: usize) -> Result<Self> {
        let native = cuteafd_loader_placement::placement::inventory::ProgramsManifest::from_manifest(manifest)?;
        Self::from_package_with_native(cfg, core, rows, unit, manifest, &native, ranks)
    }

    pub fn from_package_with_native(cfg: &KimiK3Config, core: &CoreInventory, rows: usize, unit: usize,
        manifest: &serde_json::Value, native: &cuteafd_loader_placement::placement::inventory::ProgramsManifest,
        ranks: usize) -> Result<Self> {
        Self::from_package_with_native_rows(cfg, core, rows, unit, manifest, native, ranks, 64)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_package_with_native_rows(cfg: &KimiK3Config, core: &CoreInventory, rows: usize, unit: usize,
        manifest: &serde_json::Value, native: &cuteafd_loader_placement::placement::inventory::ProgramsManifest,
        ranks: usize, decode_rows: usize) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2), "Kimi K6 charge physical rank count");
        let mut stages = if !core.has_split_core() { BTreeMap::new() }
            else { core.split_stages(package_lane_extents_with_dsa(manifest, rows, unit, ranks, cfg.dsa.is_some(), None, decode_rows)?, unit, ranks, cfg.dense_intermediate) };
        let native_stages = core.native_stages_from_manifest(native, rows, unit, decode_rows, ranks)?;
        let native_stage_bytes = native_stages.values().sum::<usize>();
        stages.extend(native_stages);
        let stage_bytes = if stages.is_empty() { 0 } else {
            let mut base = super::allocation::NativeLaneLayout::for_ranks_with_decode_rows(cfg, rows, unit, super::COMPILED_CONTEXT,
                super::allocation::NativeScratch::from_manifest_for_config_rows(manifest, cfg, ranks, decode_rows)?, ranks, decode_rows)?;
            if cfg.dsa.is_some() {
                base = base.with_sparse_mla_rows(cfg.heads, super::allocation::sparse_mla_chunk_rows(manifest, decode_rows)?)?
                    .with_dsa(cfg, super::allocation::DsaScratch::from_manifest_rows(manifest, decode_rows)?)?;
            }
            base.clone().with_core_stages(stages.clone())?.bytes()?.checked_sub(base.bytes()?)
                .context("Kimi core stage charge underflow")?
        };
        Ok(Self {
            projection: projection_scratch_for_ranks_rows(cfg,core,unit,&manifest["families"]["dense_trellis_k6"],ranks,decode_rows)?,
            stages, stage_bytes, native_stage_bytes,
            receive: if ranks == 2 { exchange_recv_bytes(unit)? } else { 0 },
        })
    }
    pub fn demands(&self) -> Result<Vec<cuteafd_loader_placement::placement::Demand>> {
        use cuteafd_core::memory_layout::{Basis,Category};
        let mut demands = Vec::new();
        for (gpu, projection) in self.projection.iter().enumerate() {
            demands.push(cuteafd_loader_placement::placement::Demand::new(gpu as u8,Category::Workspace,
                "Kimi K6 projection scratch",projection.as_ref().map_or(Ok(0),|layout|layout.bytes())? as u64,Basis::Exact));
            demands.push(cuteafd_loader_placement::placement::Demand::new(gpu as u8,Category::Workspace,
                "Kimi K6 split-stage operands",(self.stage_bytes - self.native_stage_bytes) as u64,Basis::Exact));
            for (name, bytes) in &self.stages {
                if name.starts_with("native ") {
                    demands.push(cuteafd_loader_placement::placement::Demand::new(gpu as u8, Category::Workspace,
                        format!("Kimi {name}"), *bytes as u64, Basis::Exact));
                }
            }
            if self.receive != 0 {
                demands.push(cuteafd_loader_placement::placement::Demand::new(gpu as u8,Category::Workspace,
                    "Kimi K6 peer receive",self.receive as u64,Basis::Exact));
            }
        }
        Ok(demands)
    }
}

/// The package selects native projection geometry. Headers select projections; no second export table.
pub fn projection_scratch(cfg: &KimiK3Config, core: &CoreInventory, rows: usize,
    metadata: &serde_json::Value) -> Result<[Option<ProjectionScratchLayout>; 2]> {
    let layouts = projection_scratch_for_ranks(cfg, core, rows, metadata, 2)?;
    Ok(layouts.try_into().expect("validated pair scratch inventory"))
}

pub fn projection_scratch_for_ranks(cfg: &KimiK3Config, core: &CoreInventory, rows: usize,
    metadata: &serde_json::Value, ranks: usize) -> Result<Vec<Option<ProjectionScratchLayout>>> {
    projection_scratch_for_ranks_rows(cfg, core, rows, metadata, ranks, 64)
}

pub fn projection_scratch_for_ranks_rows(cfg: &KimiK3Config, core: &CoreInventory, rows: usize,
    metadata: &serde_json::Value, ranks: usize, decode_rows: usize) -> Result<Vec<Option<ProjectionScratchLayout>>> {
    ensure!(matches!(ranks, 1 | 2), "Kimi K6 physical rank count");
    if core.projections.is_empty() { return Ok(vec![None; ranks]); }
    core.validate_runtime_groups(cfg)?;
    ensure!(metadata["abi_version"] == 1, "Kimi K6 row-policy ABI");
    let policies = metadata["row_policies"].as_array().context("Kimi K6 row-policy list")?;
    let mut combined: Vec<Option<ProjectionScratchLayout>> = vec![None; ranks];
    for projection in core.projections.values() {
        let head = projection.stem == "language_model.lm_head";
        let mla = projection.stem.contains(".self_attn.") && projection.stem
            .strip_prefix("language_model.model.layers.").and_then(|s| s.split_once('.'))
            .and_then(|(layer,_)| layer.parse::<usize>().ok()).is_some_and(|layer|
                cfg.attention[layer] == super::config::KimiAttention::Mla);
        let worlds: &[usize] = if ranks == 1 || projection.split == CoreSplit::Whole { &[1] }
            else if mla { &[1,2] } else { &[2] };
        for &world in worlds {
            let (mut n, mut k) = (projection.stored_outputs, projection.shape[1]);
            let side = if world == 1 || projection.split != CoreSplit::Input {1} else {2};
            if world == 2 { if side == 1 { n /= 2; } else { k /= 2; } }
            let book = projection.codebook.marker();
            let matching = policies.iter().filter(|p| p["input_features"] == k && p["output_features"] == n
                && p["sharded_side"] == side && p["codebook"] == book
                && p.get("bits").and_then(serde_json::Value::as_u64).unwrap_or(6) == projection.bits as u64).collect::<Vec<_>>();
            ensure!(matching.len() == 1, "{}: expected one K{} row policy for K{k}/N{n}/side{side}/{book}, found {}",
                projection.stem, projection.bits, matching.len());
            let policy = matching[0];
            let has_fused = policy.get("fused_program").and_then(serde_json::Value::as_str).is_some();
            let mut layout = ProjectionScratchLayout::new_with_fused(k,n,if head {rows.min(64)} else {rows}, has_fused)?;
            if let Some(grouped) = policy.get("grouped") {
                let groups = grouped["groups"].as_u64().and_then(|v| usize::try_from(v).ok())
                    .context("Kimi K6 grouped row-policy groups")?;
                layout.merge(&ProjectionScratchLayout::grouped(k, n, rows, groups)?)?;
            }
            // The last physical owner projects vocabulary; body projections run on every owner.
            for target in combined.iter_mut().skip(if head { ranks - 1 } else { 0 }) {
                if let Some(combined) = target {
                    if !head { combined.rows = rows; }
                    let mut required = layout.clone();
                    // A body owner has full-row storage; a head-only owner stays bounded.
                    required.rows = combined.rows;
                    combined.merge(&required)?;
                } else { *target = Some(layout.clone()); }
            }
        }
    }
    Ok(combined)
}

pub fn draft_fp8_head_demand(core: &CoreInventory, manifest: &cuteafd_loader_placement::placement::inventory::ProgramsManifest)
    -> Result<Option<cuteafd_loader_placement::placement::Demand>> {
    use cuteafd_loader_placement::{placement::planner::native_attention::NativeProgram, placement::planner::native_attention::NativePrograms};
    use cuteafd_core::memory_layout::{Basis, Category};
    let Some(head) = core.fp8_head()? else { return Ok(None) };
    let native = NativePrograms::resolve(&[NativeProgram { layout: &head,
        output: cuteafd_ffi::draft_projection::ProjectionOutput::F32 }], 64, Some(manifest))?;
    Ok(Some(cuteafd_loader_placement::placement::Demand::new(1, Category::Drafter,
        FP8_DRAFT_HEAD_GROUP, native.fp8_scratch_bytes, Basis::Exact)))
}

/// The drafter's own K6 vocabulary-head scratch at its `rows` (<= 64) head
/// rows, or `None` when the head is BF16. The drafter projects through the
/// target's K6 head on its bridge stream; the target lane scratch is never shared.
pub fn draft_head_scratch(core: &CoreInventory, rows: usize, metadata: &serde_json::Value)
    -> Result<Option<ProjectionScratchLayout>> {
    let Some(head) = core.projections.get("language_model.lm_head") else { return Ok(None) };
    ensure!((1..=64).contains(&rows), "Kimi K6 draft head rows outside 1..=64");
    ensure!(metadata["abi_version"] == 1, "Kimi K6 row-policy ABI");
    let (n, k) = (head.stored_outputs, head.shape[1]);
    let book = head.codebook.marker();
    let policies = metadata["row_policies"].as_array().context("Kimi K6 row-policy list")?;
    let matching = policies.iter().filter(|p| p["input_features"] == k && p["output_features"] == n
        && p["sharded_side"] == 1 && p["codebook"] == book
        && p.get("bits").and_then(serde_json::Value::as_u64).unwrap_or(6) == head.bits as u64).collect::<Vec<_>>();
    ensure!(matching.len() == 1, "lm_head: expected one K{} row policy for K{k}/N{n}/{book}, found {}", head.bits, matching.len());
    let has_fused = matching[0].get("fused_program").and_then(serde_json::Value::as_str).is_some();
    Ok(Some(ProjectionScratchLayout::new_with_fused(k, n, rows, has_fused)?))
}

/// Admission charge of [`draft_head_scratch`] on the head rank (GPU1).
pub fn draft_head_demand(core: &CoreInventory, rows: usize, metadata: &serde_json::Value)
    -> Result<Option<cuteafd_loader_placement::placement::Demand>> {
    use cuteafd_core::memory_layout::{Basis, Category};
    Ok(draft_head_scratch(core, rows, metadata)?.map(|layout| layout.bytes().map(|bytes|
        cuteafd_loader_placement::placement::Demand::new(1, Category::Drafter, K6_DRAFT_HEAD_GROUP, bytes as u64, Basis::Exact)))
        .transpose()?)
}

#[derive(Debug, Default, Clone)]
pub struct CoreInventory {
    pub selected_core_view: Option<cuteafd_loader_placement::plan::checkpoint::CoreView>,
    pub projections: BTreeMap<String, CoreProjection>,
    pub native: BTreeMap<String, cuteafd_loader_placement::formats::native_attention::NativeProjection>,
    /// Native EXLR8 v4 K2 `pmul1x-f16` shared experts on MoE layers `1..93`.
    pub shared_pmul_k2: bool,
}

impl CoreInventory {
    /// Expected logical shapes come from the family geometry, not a side file.
    /// Both native MCG and MUL1 keep their own unpacked H128 vectors.
    pub fn from_checkpoint(cfg: &KimiK3Config, checkpoint: &Checkpoint,
        expected: &BTreeMap<String, Vec<usize>>) -> Result<Self> {
        checkpoint.validate_fp8_roles("Kimi", |name| {
            let Some(stem) = name.strip_suffix(".weight") else { return Fp8Role::exact("non-core", false); };
            let mut role = fp8_role(stem);
            role.supported &= expected.contains_key(name);
            role
        })?;
        let projections = cuteafd_loader_placement::formats::trellis_core::read_projections(checkpoint, expected,
            |name| !name.contains(".experts.")
                && (name.starts_with("language_model.model.") || name.starts_with("language_model.lm_head.")),
            |stem| split(stem).map(|split| cuteafd_loader_placement::formats::trellis_core::CoreContract {
                family: "Kimi", widths: NATIVE_CORE_WIDTHS, split, view_varying: true, padded_outputs: stem.ends_with(".self_attn.kv_a_proj_with_mqa")
                    && expected.get(&format!("{stem}.weight")).is_some_and(|shape|
                        shape.first() == Some(&(cfg.kv_lora_rank + cfg.qk_rope_dim))),
            }))?;
        // Plain BF16 checkpoints may be incomplete. Only require weights
        // consumed by FP8 conversion or a mixed attention group here.
        let require_weight = |name: &str| -> Result<()> {
            if let Some(reason) = checkpoint.unavailable_tensor(name) {
                anyhow::bail!("Kimi K3 checkpoint: {reason}");
            }
            Ok(())
        };
        let mut native = BTreeMap::new();
        for (name, shape) in expected {
            let Some(stem) = name.strip_suffix(".weight") else { continue; };
            if checkpoint.converts_to_fp8(name) {
                require_weight(name)?;
                let actual = &checkpoint.header(name).context("validated Kimi FP8 header disappeared")?.shape;
                ensure!(actual == shape, "{name}: Kimi FP8 expected {shape:?}, found {actual:?}");
                let axis = split(stem).or_else(|| dense_ffn_split(stem)).context("Kimi FP8 split missing")?;
                let projection = NativeProjection { shape: [shape[0], shape[1]], split: axis, fp8: true };
                native_layout(stem, &projection, 0, if axis == CoreSplit::Whole { 1 } else { 2 })?;
                native.insert(stem.into(), projection);
                continue;
            }
            if !stem.contains(".self_attn.") || split(stem).is_none()
                || projections.contains_key(stem) || !checkpoint.contains_tensor(name) { continue; }
            let group = stem.rsplit_once('.').context("Kimi attention group")?.0;
            if !projections.keys().any(|s| s.rsplit_once('.').is_some_and(|(parent, _)| parent == group)) {
                continue;
            }
            require_weight(name)?;
            let selected = checkpoint.projection(stem)?;
            let cuteafd_loader_placement::plan::checkpoint::ProjectionStorage::Native { dtype, shape: actual } = selected.storage else { continue; };
            ensure!(stem.ends_with(".o_proj") || stem.ends_with(".q_b_proj"),
                "{stem}: Kimi native mixed attention only supports q_b_proj/o_proj; grouped inputs require K6");
            ensure!(actual == *shape && shape.len() == 2 && dtype == cuteafd_core::DType::Bf16,
                "{stem}: Kimi native attention requires BF16 {shape:?}, found {dtype:?} {actual:?}");
            native.insert(stem.into(), cuteafd_loader_placement::formats::native_attention::NativeProjection {
                shape: [shape[0], shape[1]], split: split(stem).unwrap(),
                fp8: false });
        }
        let selected_core_view = checkpoint.view.as_ref().filter(|v| v.is_mc() || v.mode() == cuteafd_loader_placement::plan::checkpoint::CoreView::Fp8Compact).map(|v| v.mode());
        let shared_pmul_k2 = checkpoint.is_native_exlr8_v4();
        let inventory = Self { selected_core_view, projections, native, shared_pmul_k2 };
        inventory.validate_runtime_groups(cfg)?;
        Ok(inventory)
    }

    /// Attention dispatches each validated projection independently. Shared
    /// FFNs and latent projections retain their existing whole-group contract.
    pub fn validate_runtime_groups(&self,cfg:&KimiK3Config)->Result<()> {
        for layer in 0..cfg.layers {
            let root=format!("language_model.model.layers.{layer}");
            let attention:&[&str]=match cfg.attention[layer] {
                super::config::KimiAttention::Kda=>&["q_proj","k_proj","v_proj","g_proj","o_proj"],
                super::config::KimiAttention::Mla=>&["q_a_proj","kv_a_proj_with_mqa","q_b_proj","g_proj","o_proj"],
            };
            let stems = attention.iter().map(|leaf| format!("{root}.self_attn.{leaf}")).collect::<Vec<_>>();
            let staged = stems.iter().any(|stem| self.projections.contains_key(stem) || self.native.contains_key(stem));
            ensure!(!staged || stems.iter().all(|stem| self.projections.contains_key(stem) || self.native.contains_key(stem)),
                "Kimi attention group lacks a validated per-projection operand: {root}.self_attn");
            let ffn = if cfg.dense[layer] { format!("{root}.mlp") } else { format!("{root}.block_sparse_moe.shared_experts") };
            self.complete_group(if cfg.dense[layer] { "dense FFN" } else { "shared FFN" },
                ["gate_proj","up_proj","down_proj"].iter().map(|leaf|format!("{ffn}.{leaf}")))?;
            if !cfg.dense[layer] {
                self.complete_group("latent",["routed_expert_down_proj","routed_expert_up_proj"].iter()
                    .map(|leaf|format!("{root}.block_sparse_moe.{leaf}")))?;
            }
        }
        Ok(())
    }
    fn complete_group(&self,group:&str,stems:impl IntoIterator<Item=String>)->Result<()> {
        let (native,bf16):(Vec<_>,Vec<_>)=stems.into_iter().partition(|stem|self.get_weight(stem).is_some() || self.native.contains_key(stem));
        ensure!(native.is_empty() || bf16.is_empty(),
            "Kimi {group} mixes staged and fused storage; only whole-group fallback is supported; staged: {}; BF16: {}",
            native.join(", "),bf16.join(", "));
        Ok(())
    }

    pub fn get_weight(&self, weight: &str) -> Option<&CoreProjection> {
        self.projections.get(weight.strip_suffix(".weight").unwrap_or(weight))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn k31_runtime_groups_do_not_gate_selected_view_or_head_width() -> Result<()> {
        use cuteafd_loader_placement::plan::checkpoint::CoreView;
        let cfg = KimiK3Config::from_hf(&super::super::config::tests::k31_config())?;
        let mut core = CoreInventory::default();
        for view in [CoreView::Original, CoreView::K6Compact, CoreView::K8Compact, CoreView::Fp8Compact] {
            core.selected_core_view = Some(view);
            for bits in [6, 8] {
                core.projections.insert("head".into(), CoreProjection { stem: "head".into(), bits,
                    codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg,
                    shape: [128, 128], stored_outputs: 128, split: CoreSplit::Whole, source_bytes: 0 });
                core.validate_runtime_groups(&cfg)?;
            }
        }
        Ok(())
    }

    #[test]
    fn bf16_keep_list_is_not_an_implicit_all_linear_rule() {
        for leaf in ["self_attn.kv_b_proj", "self_attn.f_a_proj", "self_attn.f_b_proj", "self_attn.b_proj",
            "self_attn.q_conv1d", "self_attn.k_conv1d", "self_attn.v_conv1d", "self_attn.o_norm",
            "block_sparse_moe.gate", "block_sparse_moe.routed_expert_norm", "mlp.gate_proj", "mlp.up_proj",
            "mlp.down_proj", "input_layernorm", "self_attention_res_proj", "mlp_res_proj"] {
            assert_eq!(split(&format!("language_model.model.layers.0.{leaf}")), None, "{leaf}");
        }
        for stem in ["language_model.model.embed_tokens", "language_model.model.norm", "vision_tower.proj", "mm_projector.proj"] {
            assert_eq!(split(stem), None);
        }
    }

    #[test]
    fn native_layouts_cover_mla_ownership_and_only_physical_kda_shards() -> Result<()> {
        use cuteafd_loader_placement::formats::native_attention::NativeProjection;
        let mla = "language_model.model.layers.3.self_attn";
        let kda = "language_model.model.layers.0.self_attn";
        let qa = format!("{mla}.q_a_proj");
        let core = CoreInventory { projections: BTreeMap::from([(qa.clone(), CoreProjection {
            stem: qa, shape: [1536, 7168], stored_outputs: 1536, bits: 6,
            codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg,
            split: CoreSplit::Whole, source_bytes: 0 })]),
            native: BTreeMap::from([
                (format!("{mla}.q_b_proj"), NativeProjection { shape: [18432, 1536], fp8: false, split: CoreSplit::Output }),
                (format!("{mla}.o_proj"), NativeProjection { shape: [7168, 12288], fp8: false, split: CoreSplit::Input }),
                (format!("{kda}.o_proj"), NativeProjection { shape: [7168, 12288], fp8: false, split: CoreSplit::Input }),
            ]), ..Default::default() };
        for ranks in [1, 2] {
            let layouts = core.native_layouts(ranks)?;
            assert_eq!(layouts.len(), if ranks == 1 { 3 } else { 5 });
            for layout in &layouts {
                assert_eq!(layout.rank, 0);
                assert!(!layout.fp8);
                let whole = layout.ranks == 1;
                let qb = layout.stem.ends_with(".q_b_proj");
                assert_eq!(layout.shape, if qb {
                    [if whole { 18432 } else { 9216 }, 1536]
                } else { [7168, if whole { 12288 } else { 6144 }] });
                if layout.stem.starts_with(kda) { assert_eq!(layout.ranks, ranks); }
            }
            let shapes = core.native_geometries(ranks)?;
            assert_eq!(shapes.len(), if ranks == 1 { 2 } else { 4 });
            assert!(shapes.iter().all(|(_, _, fp8, _)| !fp8));
            assert_eq!(shapes.iter().filter(|(_, _, _, partial)| *partial).count(), usize::from(ranks == 2));
        }
        assert!(core.native_layouts(3).is_err());
        Ok(())
    }

    #[test]
    fn native_stages_validate_selected_capacity_precision_and_exact_scratch() -> Result<()> {
        use cuteafd_loader_placement::formats::native_attention::NativeProjection;
        use cuteafd_ffi::draft_projection::ProjectionOutput;
        for fp8 in [false, true] { for ranks in [1, 2] { for unit in [64, 2752] {
            let core = CoreInventory { native: BTreeMap::from([
                ("language_model.model.layers.0.self_attn.o_proj".into(),
                    NativeProjection { shape: [7168, 12288], fp8, split: CoreSplit::Input }),
                ("language_model.model.layers.3.self_attn.q_b_proj".into(),
                    NativeProjection { shape: [18432, 1536], fp8, split: CoreSplit::Output }),
            ]), ..Default::default() };
            let entries = core.native_geometries(ranks)?.into_iter().map(|(k, n, _, partial)| {
                let output = if partial { ProjectionOutput::F32 } else { ProjectionOutput::Bf16 };
                if fp8 {
                    let capacity = if unit <= 64 { 64 } else { 4096 };
                    let suffix = if partial { "_f32" } else { "" };
                    serde_json::json!({"name":format!("native_attention_n{n}_k{k}_m{capacity}{suffix}"),
                        "capacity_rows":capacity, "pointers":[{"name":"x"},{"name":"weight"},{"name":"scales"},{"name":"out"},{"name":"scratch"}],
                        "scalars":[{"type":"int32"}], "scratch_bytes_at_capacity":{"scratch":8192},
                        "geometry":{"input_features":k,"output_features":n,"output_dtype":output.torch_dtype(),
                            "max_rows":capacity,"decode_rows":64,"scale_block":128,"storage":"row_major_e4m3",
                            "reduction":"canonical_fp8_gemv64_w8a16"}})
                } else {
                    serde_json::json!({"name":output.program_name(k,n),"capacity_rows":4096,
                        "pointers":[{"name":"x"},{"name":"w"},{"name":"out"}],"scalars":[{"type":"int32"}],
                        "scratch_bytes_at_capacity":{},"geometry":{"width":k,"outputs":n,
                            "output_dtype":output.torch_dtype(),"reduction":"ordered_k16",
                            "tiles_by_rows":[[4096,1,4,16,64,6]]}})
                }
            }).collect::<Vec<_>>();
            let manifest = serde_json::json!({"programs":entries});
            let stages = core.native_package_stages(&manifest, 8256, unit, ranks)?;
            assert_eq!(stages.get("native attention FP8 scratch").copied().unwrap_or(0), if fp8 { 8192 } else { 0 });
            assert_eq!(stages.get("native attention F32 partial").copied().unwrap_or(0),
                if ranks == 2 { 8256 * 7168 * 4 } else { 0 });
            let mut missing = manifest.clone();
            missing["programs"].as_array_mut().unwrap().pop();
            assert!(core.native_package_stages(&missing, 8256, unit, ranks).is_err());
            let mut wrong = manifest.clone();
            wrong["programs"][0]["geometry"]["output_dtype"] = serde_json::json!("torch.float16");
            assert!(core.native_package_stages(&wrong, 8256, unit, ranks).is_err());
            if fp8 {
                let other = if unit <= 64 { 2752 } else { 64 };
                assert!(core.native_package_stages(&manifest, 8256, other, ranks).is_err());
            }
        } } }
        Ok(())
    }

    #[test]
    fn runtime_groups_allow_bf16_kda_fallback_but_name_partial_groups() -> Result<()> {
        let cfg=KimiK3Config::from_hf(&crate::plan::testing::kimi_k3_config())?;
        let mut core=CoreInventory::default();
        core.validate_runtime_groups(&cfg)?;
        let mut add=|leaf:&str| {
            let stem=format!("language_model.model.layers.1.{leaf}");
            core.projections.insert(stem.clone(),CoreProjection {stem:stem.clone(),bits:6,
                codebook:cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg,shape:[128,128],stored_outputs:128,
                split:split(&stem).unwrap(),source_bytes:0});
        };
        for leaf in ["gate_proj","up_proj","down_proj"] {add(&format!("block_sparse_moe.shared_experts.{leaf}"));}
        // No KDA projections selected: the unchanged fused BF16 attention is valid.
        core.validate_runtime_groups(&cfg)?;
        for (layer,leaves) in [(1,vec!["self_attn.q_proj"]),
            (3,vec!["self_attn.q_a_proj"]),
            (2,vec!["block_sparse_moe.shared_experts.gate_proj"]),
            (2,vec!["block_sparse_moe.routed_expert_down_proj"])] {
            let mut partial=core.clone();
            let stem=format!("language_model.model.layers.{layer}.{}",leaves[0]);
            partial.projections.insert(stem.clone(),CoreProjection {stem:stem.clone(),bits:6,
                codebook:cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg,shape:[128,128],stored_outputs:128,
                split:split(&stem).unwrap(),source_bytes:0});
            let error=partial.validate_runtime_groups(&cfg).unwrap_err().to_string();
            assert!(if leaves[0].starts_with("self_attn.") {
                error.contains("validated per-projection")
            } else {
                error.contains("only whole-group fallback") && error.contains(&stem) && error.contains("BF16:")
            }, "{error}");
        }
        Ok(())
    }

    #[test]
    fn tp_bytes_include_the_replicated_opposite_rotation() {
        for split in [CoreSplit::Output, CoreSplit::Input, CoreSplit::Whole] {
            let p = CoreProjection { stem: "test".into(), bits: 6, codebook: cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mcg, shape: [12288,7168], stored_outputs: 12288,
                split, source_bytes: 66099204 };
            let (s, r) = p.residency();
            assert_eq!(p.resident_bytes(2).unwrap(), s / 2 + r);
            assert_eq!(p.resident_bytes(1).unwrap(), s + r);
            assert!(p.resident_bytes(3).is_err());
            if split != CoreSplit::Whole { assert!(p.resident_bytes(2).unwrap() > (p.source_bytes - 4) / 2); }
        }
    }
}

#[cfg(test)]
mod scratch_admission_tests {
    use super::*;
    #[test]
    fn production_merged_scratch_includes_grouped_owners_once() -> Result<()> {
        for (rows,expected) in [(2048,612_368_864),(4096,931_135_968)] {
            let mut layout=ProjectionScratchLayout::grouped(7168,6144,rows,4)?;
            // Hook-local owners use the unit ceiling, not the in-flight wave span.
            assert_eq!(layout.extents["rotated"],rows*57_344);
            assert_eq!(layout.extents["accumulator"],rows*98_304);
            for (k,n) in [(7168,6144),(6144,7168),(7168,3072),(3072,7168),(7168,3584),
                (3584,7168),(7168,1536),(7168,640),(1536,18432),(1536,9216),
                (7168,12288),(12288,7168)] {
                layout.merge(&ProjectionScratchLayout::new(k,n,rows)?)?;
            }
            let body=layout.bytes()?;
            let mut head=ProjectionScratchLayout::new(7168,163840,64)?;
            head.rows=rows;
            layout.merge(&head)?;
            assert_eq!(layout.bytes()?,expected+cuteafd_loader_placement::formats::trellis_core::ROTATED_ALIGN);
            assert_eq!(layout.bytes()? - body,204_832_768);
            assert_eq!(layout.extents["partial"],293_601_280);
        }
        Ok(())
    }
    #[test]
    fn whole_lane_retains_full_kda_and_shared_ffn_operands() -> Result<()> {
        let cfg = KimiK3Config::from_hf(&crate::plan::testing::kimi_k3_config())?;
        let scratch = super::super::allocation::NativeScratch { kda: 1024, mla: [4096; 3] };
        for (rows, unit) in [(64, 64), (8256, 2752)] {
            let stages = intermediate_extents_for_ranks(rows, unit, 1)?;
            for name in ["K6 q", "K6 k", "K6 v"] { assert_eq!(stages[name], unit * 12288 * 2); }
            assert_eq!(stages["K6 FFN gate"], unit * 6144 * 2);
            let whole = super::super::allocation::NativeLaneLayout::for_ranks(&cfg, rows, unit,
                1_048_576, scratch, 1)?;
            let half = super::super::allocation::NativeLaneLayout::new(&cfg, rows, unit, 1_048_576, scratch)?;
            assert_eq!(whole.operands["KDA normalized"], 2 * half.operands["KDA normalized"]);
            assert_eq!(whole.operands["gate-up"], 2 * half.operands["gate-up"]);
            assert_eq!(whole.operands["activated"], 2 * half.operands["activated"]);
            let native = whole.with_core_stages(stages)?;
            assert!(native.bytes()? > half.bytes()?);
            assert!(native.core_phases().iter().flatten().all(|name| native.operands.contains_key(name)));
        }
        assert!(intermediate_extents_for_ranks(64, 64, 0).is_err());
        assert!(super::super::allocation::NativeLaneLayout::for_ranks(&cfg, 64, 64,
            1_048_576, scratch, 3).is_err());
        Ok(())
    }

    #[test]
    fn retained_partials_are_bf16_but_meet_accumulates_f32() -> Result<()> {
        for (rows,unit) in [(1,1),(64,64),(4096,4096),(8192,4096),(8256,2752)] {
            let stages=intermediate_extents(rows,unit)?;
            for name in ["K6 attention partial","K6 FFN partial"] {
                assert_eq!(stages[name],rows*7168*2);
            }
            assert_eq!(stages["K6 reduced"],rows*7168*4);
            assert_eq!(stages["K6 FFN gate"],unit*3072*2);
            assert_eq!(exchange_recv_bytes(unit)?,unit*7168*2);
            let delta=lane_extents(rows,unit,1024,4096,2048,2048)?;
            let cfg=KimiK3Config::from_hf(&crate::plan::testing::kimi_k3_config())?;
            let base=super::super::allocation::NativeLaneLayout::new(&cfg,rows,unit,1_048_576,
                super::super::allocation::NativeScratch{kda:1024,mla:[4096;3]})?;
            let native=base.clone().with_core_stages(delta)?;
            for name in super::super::allocation::CORE_MEET_PLANES {
                assert!(!native.arena_offsets.contains_key(name),"retained meet plane must not alias scratch");
            }
            let owners=native.bytes()?;
            // The three retained row planes alone require 2 + 2 + 4 bytes per element.
            assert!(owners>=base.bytes()?+rows*7168*8);
        }
        assert!(exchange_recv_bytes(0).is_err());
        assert!(exchange_recv_bytes(4097).is_err());
        Ok(())
    }
    #[test]
    fn native_scratch_bounds_partials_and_removes_materialized_weights() -> Result<()> {
        for rows in [1,8,16,63,64,129,130,4096] {
            let layout=ProjectionScratchLayout::new(7168,6144,rows)?;
            assert_eq!(layout.extents["partial"],rows.min(129)*7*6144*4);
            assert_eq!(layout.extents.len(),5);
            assert_eq!(layout.storage()?.owners["route arena"],layout.extents["partial"]);
            assert_eq!(exchange_recv_bytes(rows)?,rows*7168*2);
        }
        assert!(ProjectionScratchLayout::new(7168,6144,0).is_err());
        let grouped=ProjectionScratchLayout::grouped(7168,6144,4096,4)?;
        assert_eq!(grouped.extents["rotated"],4*4096*7168*2);
        assert_eq!(grouped.extents["table"],32);
        assert_eq!(grouped.extents["partial"],4*129*7*6144*4);
        assert_eq!(grouped.extents["accumulator"],4*4096*6144*4);
        let mut merged=ProjectionScratchLayout::new(7168,6144,4096)?;
        merged.merge(&grouped)?;
        assert_eq!(merged,grouped);
        assert!(ProjectionScratchLayout::grouped(7168,6144,8,2).is_err());
        Ok(())
    }
}

#[cfg(test)]
mod draft_head_tests {
    use super::*;
    use crate::families::kimi_k3::weight_layout::GlobalLayout;
    use cuteafd_loader_io::formats::dense_trellis::TrellisSide;

    /// The published native head geometry: K7168/N163840.
    fn head_policy(book: &str) -> serde_json::Value {
        serde_json::json!({"abi_version": 1, "row_policies": [{"input_features": 7168, "output_features": 163840,
            "sharded_side": 1, "codebook": book}]})
    }

    /// Real-geometry K6 core (every core projection K6, the head included, as the
    /// published Core-K6 checkpoint ships). Neither TP2 rank holds a BF16 head:
    /// rank 0 keeps the BF16 embedding, rank 1 holds only the K6 head, and a
    /// drafter must own a K6 head scratch on rank 1 instead of borrowing one.
    #[test]
    fn k6_head_has_no_bf16_operand_on_either_rank_and_charges_the_drafter() -> Result<()> {
        let dir = tempfile::tempdir()?;
        crate::plan::testing::write_kimi_core_snapshot(dir.path(), false);
        let checkpoint = Checkpoint::open(dir.path())?;
        let cfg = KimiK3Config::from_hf(&checkpoint.config)?;
        let core = crate::plan::families::kimi::core_inventory(&checkpoint)?;
        let head = &core.projections["language_model.lm_head"];
        assert_eq!((head.bits, head.shape, head.stored_outputs), (6, [163840, 7168], 163840));
        let pair = GlobalLayout::pair_with_core(&cfg, &core)?;
        assert!(pair.iter().all(|rank| !rank.operands.contains_key("head")));
        assert!(pair[0].operands.contains_key("embedding") && pair[0].core_head.is_none());
        let resident = pair[1].core_head.as_ref().context("rank 1 K6 head")?;
        assert_eq!((resident.rank, resident.ranks, resident.side), (0, 1, TrellisSide::Output));
        let book = head.codebook.marker();
        // C8 x block 8: the drafter's head rows.
        let demand = draft_head_demand(&core, 64, &head_policy(book))?.context("K6 draft head demand")?;
        let expected = ProjectionScratchLayout::new(7168, 163840, 64)?.bytes()?;
        assert_eq!((demand.gpu, demand.bytes), (1, expected as u64));
        assert!(draft_head_demand(&core, 65, &head_policy(book)).is_err());
        assert!(draft_head_demand(&core, 64, &head_policy(if book == "mcg" { "mul1" } else { "mcg" })).is_err());
        assert!(draft_head_demand(&CoreInventory::default(), 64, &head_policy(book))?.is_none());
        let mut head_only=core.clone();
        head_only.projections.retain(|stem,_| stem=="language_model.lm_head");
        for rows in [1,64,256,4096] {
            let layouts=projection_scratch(&cfg,&head_only,rows,&head_policy(book))?;
            assert!(layouts[0].is_none());
            let expected=ProjectionScratchLayout::new(7168,163840,rows.min(64))?;
            assert_eq!(layouts[1].as_ref().map(|p|(&p.extents,p.rows)),Some((&expected.extents,expected.rows)));
        }
        Ok(())
    }

    #[test]
    fn view_has_split_core_matches_checkpoint_core_storage() -> Result<()> {
        use cuteafd_loader_placement::{plan::checkpoint::CheckpointView, plan::checkpoint::CoreView};
        // Compact K6 core snapshot (single-file safetensors): true, matching CoreInventory.
        let compact_dir = tempfile::tempdir()?;
        crate::plan::testing::write_kimi_core_snapshot(compact_dir.path(), false);
        let compact_view = CheckpointView::select(compact_dir.path(), CoreView::Original)?;
        assert!(CoreInventory::view_has_split_core(&compact_view)?);
        let compact_cp = Checkpoint::open_view(&compact_view)?;
        assert!(crate::plan::families::kimi::core_inventory(&compact_cp)?.has_split_core());

        // Plain K3 indexed BF16 core (only routed experts have .trellis): false.
        let bf16_idx_dir = tempfile::tempdir()?;
        std::fs::write(bf16_idx_dir.path().join("config.json"),
            serde_json::to_vec(&crate::plan::testing::kimi_k3_config())?)?;
        std::fs::write(bf16_idx_dir.path().join("model.safetensors.index.json"), serde_json::to_vec(&serde_json::json!({
            "weight_map": {
                "language_model.model.layers.0.self_attn.q_proj.weight": "model-00001.safetensors",
                "language_model.model.layers.1.block_sparse_moe.experts.0.gate_proj.trellis": "model-00002.safetensors",
            }
        }))?)?;
        let bf16_view = CheckpointView::select(bf16_idx_dir.path(), CoreView::Original)?;
        assert!(!CoreInventory::view_has_split_core(&bf16_view)?);

        // Plain K3 indexed compact core (core projection carries .trellis): true.
        let k6_idx_dir = tempfile::tempdir()?;
        std::fs::write(k6_idx_dir.path().join("config.json"),
            serde_json::to_vec(&crate::plan::testing::kimi_k3_config())?)?;
        std::fs::write(k6_idx_dir.path().join("model.safetensors.index.json"), serde_json::to_vec(&serde_json::json!({
            "weight_map": {
                "language_model.model.layers.0.self_attn.q_proj.trellis": "model-00001.safetensors",
            }
        }))?)?;
        let k6_view = CheckpointView::select(k6_idx_dir.path(), CoreView::Original)?;
        assert!(CoreInventory::view_has_split_core(&k6_view)?);

        // Config-only directory with no index or safetensors: fails closed (false).
        let bare_dir = tempfile::tempdir()?;
        std::fs::write(bare_dir.path().join("config.json"),
            serde_json::to_vec(&crate::plan::testing::kimi_k3_config())?)?;
        let bare_view = CheckpointView::select(bare_dir.path(), CoreView::Original)?;
        assert!(!CoreInventory::view_has_split_core(&bare_view)?);
        Ok(())
    }
}
