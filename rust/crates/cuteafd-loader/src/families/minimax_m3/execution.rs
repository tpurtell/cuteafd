//! Exact MSA program and backing inventory shared by admission and execution.
//! Whole-layer and TP2 heads geometry; neither chooses a placement policy.
use super::MiniMaxM3Config;
use crate::placement::{
    inventory::ProgramEntry,
    planner::{Allocation, ByteCurve, Component, Lifetime, Location, Refusal},
};
use cuteafd_core::memory_layout::Category;
use cuteafd_core::{BmsLaunchRows, BmsMarkSegment, BmsPreparedSealBanks, BmsStaging, GqaBmsKvLayout,
    Rht128ArenaIdentity, Rht128LayerIdentity, Rht128LayerSpec, Rht128TablePlan,
    KV_BMS_LAUNCH_ROWS_OWNER, KV_BMS_SEAL_LIST_OWNER, KV_BMS_STAGING_OWNER};
use cuteafd_ffi::{
    minimax_m3::{KvLayout, Layout, Mode},
    programs::ProgramSpec,
};

/// Selected by numerical qualification, never inferred from topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WirePrecision { Bf16, F32 }
impl WirePrecision {
    /// Qualified by #2074: BF16 exceeded 0.002 NLL delta and missed 99.5% top-1 agreement.
    pub const DEFAULT: Self = Self::F32;
    pub fn bytes(self) -> usize { match self { Self::Bf16 => 2, Self::F32 => 4 } }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Normalization { Local }

/// Roles exclusively borrow one serial dense owner. The broadcast carries the
/// FP32 residual; normalization always runs locally into dense.activation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExecutionRole { WholeAttention, PartialFfn }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RoleDescriptor {
    pub role: ExecutionRole,
    pub residual_bytes: u64,
    pub normalization: Normalization,
}

/// Retained attention planes, without another residual or dense allocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttentionLayout { pub rows: u32 }
impl AttentionLayout {
    pub fn new(cfg: &MiniMaxM3Config, rows: u32) -> Result<Self, Refusal> {
        UnitLayout::new(cfg, rows)?;
        Ok(Self { rows })
    }
    pub fn buffers(self) -> Vec<(&'static str, u64)> {
        UnitLayout { rows: self.rows }.buffers().into_iter().filter(|(name, _)|
            matches!(*name, "query" | "key" | "value" | "index_query" | "index_key")).collect()
    }
    pub fn components(self, prefix: &str, rank: u8, maximum: u64) -> Result<Vec<Component>, Refusal> {
        components(self.buffers(), prefix, rank, Lifetime::TARGET, maximum, Category::Workspace)
    }
}

/// Reused across all layers on both ranks. .ffn preserves the BF16 whole-output
/// boundary before each rank adds it to its identical FP32 residual.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PartialFfnLayout { pub rank: u8, pub rows: u32 }
impl PartialFfnLayout {
    pub fn new(cfg: &MiniMaxM3Config, rank: u8, rows: u32) -> Result<Self, Refusal> {
        UnitLayout::new(cfg, rows)?;
        if rank > 1 { return Err(Refusal::InvalidFact("MiniMax partial FFN requires TP2 rank".into())); }
        Ok(Self { rank, rows })
    }
    pub fn buffers(self) -> Vec<(&'static str, u64)> {
        [("residual", 6144 * 4), ("gate", 6144 * 2), ("up", 6144 * 2),
            ("ffn", 6144 * 2), ("routed", 6144 * 2)].into_iter()
            .map(|(name, stride)| (name, u64::from(self.rows) * stride)).collect()
    }
    pub fn descriptor(self) -> RoleDescriptor {
        RoleDescriptor { role: ExecutionRole::PartialFfn,
            residual_bytes: u64::from(self.rows) * 6144 * 4, normalization: Normalization::Local }
    }
    pub fn components(self, prefix: &str, maximum: u64) -> Result<Vec<Component>, Refusal> {
        components(self.buffers(), prefix, self.rank, Lifetime::TARGET, maximum, Category::Workspace)
    }
}

/// Routing planes on GPU0. GPU1 receives exact selected IDs/weights instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouterLayout { pub rows: u32 }
impl RouterLayout {
    pub fn new(rows: u32) -> Result<Self, Refusal> {
        UnitMetadata::new(rows)?;
        Ok(Self { rows })
    }
    pub fn buffers(self) -> Vec<(&'static str, u64)> {
        [("logits", 128 * 4), ("route_ids", 4 * 4), ("route_weights", 4 * 4)]
            .into_iter().map(|(name, stride)| (name, u64::from(self.rows) * stride)).collect()
    }
    pub fn components(self, prefix: &str, rank: u8, maximum: u64) -> Result<Vec<Component>, Refusal> {
        components(self.buffers(), prefix, rank, Lifetime::TARGET, maximum, Category::Workspace)
    }
}

/// GPU1 receives selected routes only for onboarded layers, ordered on the
/// existing split control sequence. No router weights, logits or extra flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RouteReceiveLayout { pub rows: u32 }
impl RouteReceiveLayout {
    pub fn new(rows: u32) -> Result<Self, Refusal> {
        UnitMetadata::new(rows)?;
        Ok(Self { rows })
    }
    pub fn buffers(self) -> Vec<(&'static str, u64)> {
        [("route_ids", 4 * 4), ("route_weights", 4 * 4)].into_iter()
            .map(|(name, stride)| (name, u64::from(self.rows) * stride)).collect()
    }
    pub fn components(self, prefix: &str, maximum: u64) -> Result<Vec<Component>, Refusal> {
        components(self.buffers(), prefix, 1, Lifetime::TARGET, maximum, Category::Transport)
    }
}

/// Independent wire and FP32 meeting storage per decode/prefill slot. Existing
/// GEMM scratch stages into local; neither wire plane aliases the meeting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitLayout { pub rows: u32, pub wire: WirePrecision }
impl SplitLayout {
    pub fn new(rows: u32, wire: WirePrecision) -> Result<Self, Refusal> {
        UnitMetadata::new(rows)?;
        Ok(Self { rows, wire })
    }
    /// Ready/consumed events are created before the first launch.
    pub fn events(self) -> usize { 2 }
    pub fn buffers(self) -> Vec<(&'static str, u64)> {
        let count = u64::from(self.rows) * 6144;
        vec![("local", count * self.wire.bytes() as u64), ("receive", count * self.wire.bytes() as u64),
            ("meeting", count * 4), ("control", 256), ("abort", 256)]
    }
    pub fn components(self, prefix: &str, rank: u8, maximum: u64) -> Result<Vec<Component>, Refusal> {
        components(self.buffers(), prefix, rank, Lifetime::TARGET, maximum, Category::Workspace)
    }
}

/// Producer scratch is separate from dense activations and MSA scoring scratch.
/// Every concurrently queued execution owner gets its own instance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProducerPrograms {
    pub layouts: [cuteafd_ffi::minimax_m3::producers::ProducerLayout; 5],
}
impl ProducerPrograms {
    pub fn resolve(manifest: &serde_json::Value, rows: u32) -> Result<(Self, Vec<ProgramSpec>), Refusal> {
        Self::resolve_kinds(manifest, rows, false)
    }
    pub fn resolve_heads(manifest: &serde_json::Value, rows: u32) -> Result<(Self, Vec<ProgramSpec>), Refusal> {
        Self::resolve_kinds(manifest, rows, true)
    }
    fn resolve_kinds(manifest: &serde_json::Value, rows: u32, heads: bool) -> Result<(Self, Vec<ProgramSpec>), Refusal> {
        use cuteafd_ffi::minimax_m3::producers::Kind;
        Self::resolve_selected(manifest, rows, if heads { Kind::HEADS } else { Kind::ALL })
    }
    pub fn resolve_split(manifest: &serde_json::Value, rows: u32) -> Result<(Self, Vec<ProgramSpec>), Refusal> {
        use cuteafd_ffi::minimax_m3::producers::Kind;
        Self::resolve_selected(manifest, rows, [Kind::NormRope { heads: 64 }, Kind::NormRope { heads: 4 },
            Kind::Index, Kind::Oai { width: 1536 }, Kind::Oai { width: 6144 }])
    }
    fn resolve_selected(manifest: &serde_json::Value, rows: u32,
        kinds: [cuteafd_ffi::minimax_m3::producers::Kind; 5]) -> Result<(Self, Vec<ProgramSpec>), Refusal> {
        use cuteafd_ffi::minimax_m3::producers::validate_producer_entry;
        let entries = manifest["programs"].as_array()
            .ok_or_else(|| Refusal::InvalidFact("MiniMax PROGRAMS.json has no program list".into()))?;
        let mut specs = Vec::new();
        let mut layouts = Vec::new();
        for kind in kinds {
            let missing = |detail| Refusal::MissingExport { export: kind.name().into(),
                geometry: "MiniMax native norm/partial-NeoX/index/OAI producers".into(), context: 0, detail };
            let mut found = entries.iter().filter(|entry| entry["name"] == kind.name());
            let entry = found.next().ok_or_else(|| missing("absent from PROGRAMS.json".into()))?;
            if found.next().is_some() { return Err(missing("duplicate program".into())); }
            let parsed = ProgramEntry::from_manifest(entry).map_err(|e| missing(e.to_string()))?;
            let layout = validate_producer_entry(&parsed.spec, entry).map_err(|e| missing(e.to_string()))?;
            if rows == 0 || rows > layout.rows {
                return Err(missing(format!("compiled rows={}, requested rows={rows}", layout.rows)));
            }
            layouts.push(layout);
            specs.push(parsed.spec);
        }
        Ok((Self { layouts: layouts.try_into().expect("five producers") }, specs))
    }
    pub fn workspace(&self) -> Vec<(&'static str, u64)> {
        self.layouts.iter().filter(|layout| layout.scratch() != 0)
            .map(|layout| (layout.kind.name(), layout.scratch())).collect()
    }
    pub fn workspace_components(&self, prefix: &str, rank: u8, lifetime: Lifetime,
        maximum_pages: u64) -> Result<Vec<Component>, Refusal> {
        components(self.workspace(), prefix, rank, lifetime, maximum_pages, Category::Workspace)
    }
}

/// Stateless forward kernels add no private scratch owner. Their outputs live
/// in the lane/unit activation owners; gather reuses the MSA prefill staging.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForwardPrograms {
    pub layouts: [cuteafd_ffi::minimax_m3::forward::ForwardLayout; 3],
    pub gather: cuteafd_ffi::index_cache::Layout,
}
impl ForwardPrograms {
    pub fn resolve(manifest: &serde_json::Value, rows: u32) -> Result<(Self, Vec<ProgramSpec>), Refusal> {
        Self::resolve_with_layout(manifest, rows, false, KvLayout::Fp8)
    }
    pub fn resolve_heads(manifest: &serde_json::Value, rows: u32) -> Result<(Self, Vec<ProgramSpec>), Refusal> {
        Self::resolve_with_layout(manifest, rows, true, KvLayout::Fp8)
    }
    pub fn resolve_with_layout(manifest: &serde_json::Value, rows: u32, heads: bool,
        kv_layout: KvLayout) -> Result<(Self, Vec<ProgramSpec>), Refusal> {
        use cuteafd_ffi::minimax_m3::forward::{Kind, validate_entry};
        let entries = manifest["programs"].as_array()
            .ok_or_else(|| Refusal::InvalidFact("MiniMax PROGRAMS.json has no program list".into()))?;
        let mut specs = Vec::new();
        let mut layouts = Vec::new();
        let mut gather = None;
        let kinds = if heads { Kind::HEADS } else { Kind::ALL };
        for name in kinds.map(|kind| kind.export_name(kv_layout)).into_iter()
            .chain(["minimax_index_cache_gather".into()]) {
            let missing = |detail| Refusal::MissingExport { export: name.clone(),
                geometry: "MiniMax residual norm/FP32 router/paged KV and bounded index staging".into(), context: 0, detail };
            let mut found = entries.iter().filter(|entry| entry["name"] == name);
            let entry = found.next().ok_or_else(|| missing("absent from PROGRAMS.json".into()))?;
            if found.next().is_some() { return Err(missing("duplicate program".into())); }
            let parsed = ProgramEntry::from_manifest(entry).map_err(|e| missing(e.to_string()))?;
            let capacity = if name == "minimax_index_cache_gather" {
                let layout = cuteafd_ffi::index_cache::validate_entry(&parsed.spec, entry)
                    .map_err(|e| missing(e.to_string()))?;
                gather = Some(layout);
                layout.rows as u32
            } else {
                let layout = validate_entry(&parsed.spec, entry).map_err(|e| missing(e.to_string()))?;
                layouts.push(layout);
                layout.rows
            };
            if rows == 0 || rows > capacity {
                return Err(missing(format!("compiled rows={capacity}, requested rows={rows}")));
            }
            specs.push(parsed.spec);
        }
        Ok((Self { layouts: layouts.try_into().expect("three forward kernels"),
            gather: gather.expect("bounded gather") }, specs))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MsaPrograms {
    pub layouts: [Layout; 4],
}
impl MsaPrograms {
    pub fn resolve(
        cfg: &MiniMaxM3Config,
        manifest: &serde_json::Value,
        decode_rows: u32,
        prefill_rows: u32,
        max_context: u32,
    ) -> Result<(Self, Vec<ProgramSpec>), Refusal> {
        Self::resolve_with_layout(cfg, manifest, decode_rows, prefill_rows, max_context, false, KvLayout::Fp8)
    }
    pub fn resolve_heads(cfg: &MiniMaxM3Config, manifest: &serde_json::Value,
        decode_rows: u32, prefill_rows: u32, max_context: u32,
    ) -> Result<(Self, Vec<ProgramSpec>), Refusal> {
        Self::resolve_with_layout(cfg, manifest, decode_rows, prefill_rows, max_context, true, KvLayout::Fp8)
    }
    pub fn resolve_with_layout(cfg: &MiniMaxM3Config, manifest: &serde_json::Value,
        decode_rows: u32, prefill_rows: u32, max_context: u32, heads: bool, kv_layout: KvLayout,
    ) -> Result<(Self, Vec<ProgramSpec>), Refusal> {
        let bad = |message: &str| Refusal::InvalidFact(message.into());
        if (
            cfg.heads,
            cfg.kv_heads,
            cfg.head_dim,
            cfg.msa.index_heads,
            cfg.msa.index_dim,
            cfg.msa.block,
            cfg.msa.topk_blocks,
            cfg.msa.local_blocks,
        ) != (64, 4, 128, 4, 128, 128, 16, 1)
            || cfg.sparse.iter().any(|enabled| !enabled)
        {
            return Err(bad("MiniMax native MSA requires 64Q/4KV/D128, independent 4x128 index heads, top16/block128/local1 on every layer"));
        }
        if max_context == 0
            || max_context as usize > cfg.max_position
            || decode_rows == 0
            || prefill_rows == 0
            || prefill_rows > 4096
        {
            return Err(bad("MiniMax MSA requested row or context capacity"));
        }
        let expected = [
            (Mode::IndexDecode, decode_rows, max_context.div_ceil(64)),
            (Mode::IndexPrefill, prefill_rows, max_context.div_ceil(64)),
            (Mode::AttentionDecode, decode_rows, decode_rows),
            (Mode::AttentionExtend, prefill_rows, decode_rows.min(64)),
        ];
        let entries = manifest["programs"]
            .as_array()
            .ok_or_else(|| bad("MiniMax PROGRAMS.json has no program list"))?;
        let mut specs = Vec::new();
        let mut layouts = Vec::new();
        for (mode, rows, extent) in expected {
            let name = mode.export_name(heads, decode_rows, kv_layout);
            let refusal = |detail| Refusal::MissingExport {
                export: name.clone(),
                geometry: if heads { "MiniMax native MSA 32Q/2KV/D128, top16/block128" }
                    else { "MiniMax native MSA 64Q/4KV/D128, top16/block128" }.into(),
                context: u64::from(max_context),
                detail,
            };
            let mut found = entries.iter().filter(|entry| entry["name"] == name);
            let entry = found
                .next()
                .ok_or_else(|| refusal("absent from PROGRAMS.json".into()))?;
            if found.next().is_some() {
                return Err(refusal("duplicate program".into()));
            }
            let parsed = ProgramEntry::from_manifest(entry).map_err(|e| refusal(e.to_string()))?;
            let layout = cuteafd_ffi::minimax_m3::validate_entry(&parsed.spec, entry)
                .map_err(|e| refusal(e.to_string()))?;
            if layout.kv_heads() != if heads { 2 } else { 4 } {
                return Err(refusal("compiled head geometry differs".into()));
            }
            if layout.rows < rows || layout.extent < extent {
                return Err(refusal(format!(
                    "compiled capacities rows={} extent={}, requested rows={rows} extent={extent}",
                    layout.rows, layout.extent
                )));
            }
            // The compiled selection head stride is layout.rows, even for a
            // smaller live row count. Owners use that stride, not the request.
            layouts.push(layout);
            specs.push(parsed.spec);
        }
        if layouts[0].rows != layouts[2].rows || layouts[1].rows != layouts[3].rows {
            return Err(bad(
                "MiniMax index/attention compiled selection strides differ",
            ));
        }
        Ok((
            Self {
                layouts: layouts.try_into().expect("four MSA modes"),
            },
            specs,
        ))
    }

    /// One serial execution owner. Independent lanes/prefill slots call this
    /// separately; scratch is never shared between simultaneously queued owners.
    pub fn workspace(&self, prefill: bool) -> Vec<(&'static str, u64)> {
        let [index, attention] = if prefill {
            [self.layouts[1], self.layouts[3]]
        } else {
            [self.layouts[0], self.layouts[2]]
        };
        let rows = u64::from(index.rows);
        let batch = u64::from(attention.extent);
        let h = u64::from(index.kv_heads());
        let q = u64::from(attention.query_heads());
        let mut buffers = vec![
            ("index.query", rows * h * 128),
            ("index.scales", rows * h * 4),
            ("index.produced_keys", rows * 128),
            ("index.produced_scales", rows * 4),
            ("selections", rows * h * 64),
            ("index.scratch", index.scratch),
            ("attention.query", rows * q * 256),
            ("attention.key", rows * h * 256),
            ("attention.output", rows * q * 256),
            ("attention.lse", rows * q * 4),
            ("attention.scratch", attention.scratch),
            ("attention.k_descale", batch * h * 4),
            ("attention.v_descale", batch * h * 4),
            ("attention.query_offsets", (batch + 1) * 4),
        ];
        if prefill {
            // Contiguous scorer reads a 256-row padded K extent, including
            // request-alignment gaps. This is separate from the paged KV pool.
            let tokens = (u64::from(index.extent) * 64).div_ceil(256) * 256;
            buffers.extend([
                ("index.keys", tokens * 128),
                ("index.key_scales", tokens * 4),
                ("index.starts", rows * 4),
                ("index.ends", rows * 4),
            ]);
        }
        buffers
    }

    pub fn workspace_components(
        &self,
        prefix: &str,
        rank: u8,
        prefill: bool,
        lifetime: Lifetime,
        maximum_pages: u64,
    ) -> Result<Vec<Component>, Refusal> {
        components(
            self.workspace(prefill),
            prefix,
            rank,
            lifetime,
            maximum_pages,
            Category::Workspace,
        )
    }
}

/// Retained arithmetic outputs for one in-flight shared prefill unit. Dense
/// quantization and MSA scratch are separate owners, not repeated charges here.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitLayout { pub rows: u32 }
impl UnitLayout {
    pub fn new(cfg: &MiniMaxM3Config, rows: u32) -> Result<Self, Refusal> {
        if rows == 0 || rows > 4096 || (cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim,
            cfg.dense_intermediate, cfg.shared_intermediate, cfg.experts, cfg.topk)
                != (6144, 64, 4, 128, 12288, 3072, 128, 4)
            || cfg.routed_scale != 2.0 || cfg.rms_norm_eps != 1e-6
            || cfg.swiglu_alpha != 1.702 || cfg.swiglu_limit != 7.0 {
            return Err(Refusal::InvalidFact("MiniMax native unit arithmetic geometry".into()));
        }
        Ok(Self { rows })
    }
    pub fn buffers(self) -> Vec<(&'static str, u64)> {
        let rows = u64::from(self.rows);
        [("residual", 6144 * 4), ("query", 8192 * 2), ("key", 512 * 2),
            ("value", 512 * 2), ("index_query", 512 * 2), ("index_key", 128 * 2),
            ("gate", 12288 * 2), ("up", 12288 * 2), ("ffn", 6144 * 2),
            ("routed", 6144 * 2), ("combined", 6144 * 2), ("logits", 128 * 4), ("route_ids", 4 * 4),
            ("route_weights", 4 * 4)].into_iter().map(|(name, stride)| (name, rows * stride)).collect()
    }
    pub fn components(self, prefix: &str, rank: u8, lifetime: Lifetime,
        maximum_pages: u64) -> Result<Vec<Component>, Refusal> {
        if self.rows == 0 || self.rows > 4096 {
            return Err(Refusal::InvalidFact("MiniMax native unit row capacity".into()));
        }
        components(self.buffers(), prefix, rank, lifetime, maximum_pages, Category::Workspace)
    }
}

/// One TP2 rank executes every layer, owning two paired KV/index groups and
/// their 32 query heads. Shared index keys and the residual remain replicated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadsLayout {
    rank: u8,
    rows: u32,
    layers: u32,
}
impl HeadsLayout {
    pub fn new(cfg: &MiniMaxM3Config, rank: u8, rows: u32) -> Result<Self, Refusal> {
        cfg.release_geometry().map_err(|error| Refusal::InvalidFact(error.to_string()))?;
        UnitLayout::new(cfg, rows)?;
        if rank > 1 {
            return Err(Refusal::InvalidFact("MiniMax heads requires TP2 rank 0 or 1".into()));
        }
        Ok(Self { rank, rows, layers: cfg.layers as u32 })
    }
    pub fn rank(self) -> u8 { self.rank }
    pub fn rows(self) -> u32 { self.rows }
    pub fn layers(self) -> u32 { self.layers }
    pub fn query_head_offset(self) -> u32 { u32::from(self.rank) * self.query_heads() }
    pub fn query_heads(self) -> u32 { 32 }
    pub fn kv_head_offset(self) -> u32 { u32::from(self.rank) * self.kv_heads() }
    pub fn kv_heads(self) -> u32 { 2 }
    // Checkpoint index head h selects the blocks consumed by KV group h.
    pub fn index_head_offset(self) -> u32 { self.kv_head_offset() }
    pub fn index_heads(self) -> u32 { self.kv_heads() }
    pub fn dense_neuron_offset(self) -> u32 { u32::from(self.rank) * self.dense_neurons() }
    pub fn dense_neurons(self) -> u32 { 6144 }
    pub fn shared_neuron_offset(self) -> u32 { u32::from(self.rank) * self.shared_neurons() }
    pub fn shared_neurons(self) -> u32 { 1536 }

    /// Unit arithmetic only; compiled MSA/producer/dense scratch is separate.
    /// One FP32 local partial serves both reductions. Native BF16 routed outputs
    /// are promoted before the fixed-order FFN fold.
    pub fn buffers(self) -> Vec<(&'static str, u64)> {
        let rows = u64::from(self.rows);
        [("residual", 6144 * 4), ("query", 4096 * 2), ("key", 256 * 2),
            ("value", 256 * 2), ("index_query", 256 * 2), ("index_key", 128 * 2),
            ("gate", 6144 * 2), ("up", 6144 * 2), ("ffn", 6144 * 2),
            ("routed", 6144 * 2), ("reduction", 6144 * 4), ("logits", 128 * 4),
            ("route_ids", 4 * 4), ("route_weights", 4 * 4)]
            .into_iter().map(|(name, stride)| (name, rows * stride)).collect()
    }
    pub fn components(self, prefix: &str, lifetime: Lifetime,
        maximum_pages: u64) -> Result<Vec<Component>, Refusal> {
        components(self.buffers(), prefix, self.rank, lifetime, maximum_pages, Category::Workspace)
    }

    /// One serialized sequence per physical rank, shared by decode/prefill.
    /// Both parity slots cover the largest unit; no per-unit receive backing.
    pub fn serialized_peer_rows(decode_rows: u32, prefill_rows: u32) -> Result<[u32; cuteafd_core::HEAD_REDUCTION_PARITY_SLOTS], Refusal> {
        UnitMetadata::new(decode_rows)?;
        UnitMetadata::new(prefill_rows)?;
        Ok([decode_rows.max(prefill_rows); cuteafd_core::HEAD_REDUCTION_PARITY_SLOTS])
    }

    /// Exact shared receive slots and the abort word allocated by PeerExchange.
    pub fn peer_buffers(slot_rows: &[u32], diagnostics: bool) -> Result<Vec<(String, u64)>, Refusal> {
        let mut out = Vec::new();
        for (slot, &rows) in slot_rows.iter().enumerate() {
            UnitMetadata::new(rows)?;
            out.push((format!("recv.{slot}"), u64::from(rows) * 6144 * 4));
        }
        let largest = out.iter().map(|(_, bytes)| *bytes).max()
            .ok_or_else(|| Refusal::InvalidFact("MiniMax heads peer exchange has no slots".into()))?;
        let storage = crate::serving_capacity::PeerStorageLayout::new(
            slot_rows.len(), largest as usize, diagnostics)
            .map_err(|error| Refusal::InvalidFact(error.to_string()))?;
        out.push(("control".into(), storage.control_bytes as u64));
        out.push(("abort".into(), 256));
        if storage.progress_bytes != 0 {
            out.push(("progress".into(), storage.progress_bytes as u64));
        }
        Ok(out)
    }
    pub fn peer_components(rank: u8, slot_rows: &[u32], diagnostics: bool,
        prefix: &str, maximum_pages: u64) -> Result<Vec<Component>, Refusal> {
        components(Self::peer_buffers(slot_rows, diagnostics)?, prefix, rank,
            Lifetime::TARGET, maximum_pages, Category::Transport)
    }
}

/// Embedding/final-norm and shared vocabulary-head storage for bounded scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadLayout { pub rows: u32, pub vocab: u32 }
impl HeadLayout {
    pub fn new(cfg: &MiniMaxM3Config, rows: u32) -> Result<Self, Refusal> {
        if rows == 0 || rows > 4096 || cfg.hidden != 6144 || cfg.vocab_size != 200064 {
            return Err(Refusal::InvalidFact("MiniMax target head geometry".into()));
        }
        Ok(Self { rows, vocab: cfg.vocab_size as u32 })
    }
    pub fn buffers(self) -> Vec<(&'static str, u64)> {
        let rows = u64::from(self.rows);
        vec![("tokens", rows * 4), ("normalized", rows * 6144 * 2),
            ("logits", rows * u64::from(self.vocab) * 4),
            ("workspace", cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE as u64)]
    }
    pub fn components(self, prefix: &str, rank: u8, maximum_pages: u64) -> Result<Vec<Component>, Refusal> {
        components(self.buffers(), prefix, rank, Lifetime::TARGET, maximum_pages, Category::Workspace)
    }
}

/// One immutable unit's request metadata. Shared page tables belong to MsaCache;
/// positions/causal extents differ by unit and must not alias a sibling slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct UnitMetadata { pub rows: u32, pub requests: u32 }
impl UnitMetadata {
    pub fn new(rows: u32) -> Result<Self, Refusal> {
        Self::for_requests(rows, 1)
    }
    pub fn for_requests(rows: u32, requests: u32) -> Result<Self, Refusal> {
        if rows == 0 || rows > 4096 || requests == 0 || requests > rows {
            return Err(Refusal::InvalidFact("MiniMax metadata row/request capacity".into()));
        }
        Ok(Self { rows, requests })
    }
    /// Row cursor shared by the rowwise metadata planes. Each segment's
    /// i32 and i64 views retain the AOT ABI's 16-byte base alignment.
    pub fn segment_row(self, cursor: u32) -> Result<u32, Refusal> {
        let row = cursor.checked_add(3).ok_or(Refusal::Overflow("MiniMax metadata row"))? / 4 * 4;
        if row >= self.metadata_rows() {
            return Err(Refusal::InvalidFact("MiniMax metadata segment row exceeds owner".into()));
        }
        Ok(row)
    }
    pub fn metadata_rows(self) -> u32 {
        if self.requests == 1 { self.rows }
        else { (self.rows + 3 * (self.requests - 1)).div_ceil(4) * 4 }
    }
    /// Per-segment length and local [0, rows] offset block base.
    pub fn segment_offset(self, segment: u32) -> Result<u64, Refusal> {
        if segment >= self.requests {
            return Err(Refusal::InvalidFact("MiniMax metadata segment exceeds owner".into()));
        }
        Ok(u64::from(segment) * 16)
    }
    pub fn buffers(self) -> Vec<(&'static str, u64)> {
        let rows = u64::from(self.metadata_rows());
        let requests = u64::from(self.requests);
        let (lengths, offsets) = if self.requests == 1 { (4, 8) }
            else { (requests * 16, requests * 16) };
        vec![("positions", rows * 8), ("slots", rows * 8),
            ("causal_lengths", rows * 4), ("cache_lengths", lengths),
            ("query_offsets", offsets)]
    }
    pub fn components(self, prefix: &str, rank: u8, maximum_pages: u64) -> Result<Vec<Component>, Refusal> {
        Self::for_requests(self.rows, self.requests)?;
        components(self.buffers(), prefix, rank, Lifetime::TARGET, maximum_pages, Category::Workspace)
    }
}

/// Native producers read one interleaved [positions, cos32 + sin32] FP32 table.
/// This is intentionally not the shared two-plane BF16 rotary representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MsaRope { pub positions: u32 }
impl MsaRope {
    pub fn new(cfg: &MiniMaxM3Config, positions: u32) -> Result<Self, Refusal> {
        if positions == 0 || u64::from(positions) > cfg.max_position as u64
            || cfg.rotary_dim != 64 || cfg.rope_theta != 10_000_000.0 {
            return Err(Refusal::InvalidFact("MiniMax FP32 partial rotary geometry".into()));
        }
        Ok(Self { positions })
    }
    pub fn buffers(self) -> Vec<(&'static str, u64)> {
        vec![("cos_sin", u64::from(self.positions) * 64 * 4)]
    }
    pub fn components(self, prefix: &str, rank: u8, maximum_pages: u64) -> Result<Vec<Component>, Refusal> {
        components(self.buffers(), prefix, rank, Lifetime::TARGET, maximum_pages, Category::Workspace)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MsaCache {
    pub layers: u32,
    pub pool_pages: u32,
    pub requests: u32,
    pub table_width: u32,
    kv_heads: u32,
    max_context: u32,
    pub kv_layout: KvLayout,
}
impl MsaCache {
    pub fn new(
        layers: u32,
        pool_pages: u32,
        requests: u32,
        max_context: u32,
    ) -> Result<Self, Refusal> {
        Self::with_layout(layers, pool_pages, requests, max_context, KvLayout::Fp8)
    }

    /// Explicit physical layout for the native K/V page owners. The caller
    /// must separately validate that writer and reader exports share it.
    pub fn with_layout(layers: u32, pool_pages: u32, requests: u32,
        max_context: u32, kv_layout: KvLayout) -> Result<Self, Refusal> {
        if [layers, pool_pages, requests, max_context].contains(&0)
            || [pool_pages, requests, max_context]
                .iter()
                .any(|&n| n > i32::MAX as u32)
        {
            return Err(Refusal::InvalidFact(
                "MiniMax MSA cache needs positive signed-int32 extents".into(),
            ));
        }
        Ok(Self {
            layers,
            pool_pages,
            requests,
            table_width: max_context.div_ceil(64).div_ceil(4) * 4,
            kv_heads: 4,
            max_context,
            kv_layout,
        })
    }
    pub fn for_heads(layout: &HeadsLayout, pool_pages: u32, requests: u32,
        max_context: u32) -> Result<Self, Refusal> {
        Self::for_heads_with_layout(layout, pool_pages, requests, max_context, KvLayout::Fp8)
    }
    pub fn for_heads_with_layout(layout: &HeadsLayout, pool_pages: u32, requests: u32,
        max_context: u32, kv_layout: KvLayout) -> Result<Self, Refusal> {
        let mut cache = Self::with_layout(layout.layers(), pool_pages, requests, max_context, kv_layout)?;
        cache.kv_heads = layout.kv_heads();
        Ok(cache)
    }
    pub fn kv_heads(self) -> u32 { self.kv_heads }
    /// One page of each plane: 64 K and V rows (with a BMS page's block headers) and the index.
    pub fn page_planes(self) -> [(&'static str, u64); 3] {
        let [k, v] = self.kv_layout.page_bytes(self.kv_heads as usize).map(|bytes| bytes as u64);
        [("keys", k), ("values", v), ("index", 8448)]
    }
    pub fn buffers(self) -> Result<Vec<(String, u64)>, Refusal> {
        let mut out = Vec::new();
        for layer in 0..self.layers {
            for (name, stride) in self.page_planes() {
                let bytes = u64::from(self.pool_pages)
                    .checked_mul(stride)
                    .filter(|&n| n <= isize::MAX as u64)
                    .ok_or(Refusal::Overflow("MiniMax MSA cache"))?;
                out.push((format!("layer.{layer}.{name}"), bytes));
            }
        }
        for name in ["page_table", "decode_table"] {
            out.push((name.into(), u64::from(self.requests) * u64::from(self.table_width) * 4));
        }
        out.push(("lengths".into(), u64::from(self.requests) * 4));
        Ok(out)
    }
    pub fn components(
        self,
        prefix: &str,
        rank: u8,
        maximum_pages: u64,
    ) -> Result<Vec<Component>, Refusal> {
        components(
            self.buffers()?,
            prefix,
            rank,
            Lifetime::TARGET,
            maximum_pages,
            Category::Kv,
        )
    }
}

/// One rank's Design B BMS owners (RFC #402 C4, C6, C8): the open-page staging of every
/// request slot and BMS layer, the seal list and the launch rows, plus each exact mark
/// slot's open-page segment. Every MiniMax layer is a BMS layer of its rank; every owner
/// is named and sized here once, for admission and allocation alike.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MsaBms {
    pub layout: GqaBmsKvLayout,
    /// KV heads this rank stores.
    pub kv_heads: u32,
    /// BMS layers this rank stores.
    pub layers: u32,
    /// Request slots.
    pub slots: u32,
    /// Decode/verify rows of one step (at most one seal block).
    pub decode_rows: u32,
    /// The widest launch's rows (prefill unit or decode step).
    pub launch_rows: u32,
    /// Maximum rows of one whole call, not just one packed unit.
    pub prefill_span_rows: usize,
    /// Positional mark slots carrying an open-page segment (0: paged reuse, no marks).
    pub marks: u32,
}

/// Bytes of one row's `i32` staging slot in a BMS writer's per-row table.
pub const BMS_SLOT_BYTES: u64 = 4;

impl MsaBms {
    /// The BMS owners of a rank storing `layers` layers of `cache`'s geometry; `None` for
    /// every K1 record. Refuses a decode step wider than one seal block.
    pub fn new(cache: &MsaCache, layers: u32, decode_rows: u32, launch_rows: u32, marks: u32) -> Result<Option<Self>, Refusal> {
        let Some(layout) = cache.kv_layout.bms() else { return Ok(None) };
        // Each admitted slot can append up to the admitted context in one call.
        // The pool cardinality is a separate planner variable, not the call bound.
        let prefill_span_rows = (cache.requests as usize).checked_mul(cache.max_context as usize)
            .ok_or(Refusal::Overflow("MiniMax BMS prefill span"))?;
        let bms = Self { layout, kv_heads: cache.kv_heads, layers, slots: cache.requests,
            decode_rows, launch_rows, prefill_span_rows, marks };
        bms.buffers()?;
        Ok(Some(bms))
    }
    /// BF16 channels one token of one layer stages on this rank (`C`): `[K | V]` for
    /// `i4m`/`i4mr`, `[V]` for `i8:i4m`/`i8:i4mr`.
    pub fn channels(self) -> usize { self.layout.channels(self.kv_heads as usize, 128, 128) }
    /// BF16 channels of one sealed plane (`Cp = kv_heads x 128`): MiniMax pages are planar, and
    /// each plane with means seals as its own one-plane page, reading its `Cp` channels at
    /// [`Self::plane_offset`] inside each `C`-channel row.
    pub fn plane_channels(self) -> usize { self.kv_heads as usize * 128 }
    /// Sealed planes per layer: K and V for `i4m`/`i4mr`, V alone for `i8:i4m`/`i8:i4mr`.
    pub fn planes(self) -> usize { self.channels() / self.plane_channels() }
    /// The first channel of sealed plane `plane` inside a staged (and launch) row.
    pub fn plane_offset(self, plane: usize) -> usize { plane * self.plane_channels() }
    /// The open-page staging, row-major like every GQA family's: `[slot][layer][64][C]`.
    pub fn staging(self) -> Result<BmsStaging, Refusal> {
        BmsStaging::new(self.slots as usize, self.layers as usize, self.channels(), self.decode_rows as usize)
            .map_err(bms_refusal)
    }
    pub fn seal_banks(self) -> Result<BmsPreparedSealBanks, Refusal> {
        BmsPreparedSealBanks::new(self.slots as usize, self.prefill_span_rows).map_err(bms_refusal)
    }
    /// The launch rows, `[rows][C]` like the staging rows.
    pub fn launch(self) -> BmsLaunchRows { BmsLaunchRows { rows: self.launch_rows as usize, channels: self.channels() } }
    pub fn segment(self) -> Result<BmsMarkSegment, Refusal> { Ok(self.staging()?.mark_segment()) }
    /// `(name, bytes, owner)` of each device owner: `bms.open_pages`, `bms.seal_list`,
    /// `bms.launch_rows` and, with exact marks, `bms.marks`.
    pub fn buffers(self) -> Result<Vec<(&'static str, u64, &'static str)>, Refusal> {
        let staging = self.staging()?.owner().map_err(bms_refusal)?;
        let list = self.seal_banks()?.owner().map_err(bms_refusal)?;
        let rows = self.launch().owner().map_err(bms_refusal)?;
        let mut out = vec![("bms.open_pages", staging.bytes, KV_BMS_STAGING_OWNER),
            ("bms.seal_list", list.bytes, KV_BMS_SEAL_LIST_OWNER),
            ("bms.launch_rows", rows.bytes, KV_BMS_LAUNCH_ROWS_OWNER)];
        if self.marks > 0 {
            let segment = self.segment()?.checked_bytes().ok_or(Refusal::Overflow("MiniMax BMS mark segment"))?;
            let bytes = u64::try_from(segment).ok().and_then(|bytes| bytes.checked_mul(u64::from(self.marks)))
                .ok_or(Refusal::Overflow("MiniMax BMS marks"))?;
            out.push(("bms.marks", bytes, "kv bms mark segments"));
        }
        Ok(out)
    }
    /// A metadata owner's per-row staging-slot table (`metadata.bms_slots`).
    pub fn slot_table_bytes(metadata: UnitMetadata) -> u64 { u64::from(metadata.metadata_rows()) * BMS_SLOT_BYTES }

    /// Static per-rank `RHT_128` sign-table plan over global HF layer indices `owned_layers`.
    /// Unrotated formats plan to `0` bytes; `i4mr` plans `512 B` per owned layer (`k_signs` +
    /// `v_signs`, 128-dim each, 256-byte slice aligned); `i8:i4mr` is refused fail-closed.
    pub fn rht128_table_plan(
        model_layers: usize,
        owned_layers: impl IntoIterator<Item = usize>,
        kv_layout: KvLayout,
    ) -> Result<Rht128TablePlan, Refusal> {
        if model_layers == 0 {
            return Err(Refusal::InvalidFact("MiniMax RHT_128 requires positive model layers".into()));
        }
        if kv_layout == KvLayout::Bms(GqaBmsKvLayout::I8I4mr) {
            return Err(Refusal::InvalidFact("MiniMax does not support i8:i4mr rotated BMS KV".into()));
        }
        let bms = kv_layout.bms();
        let mut owned_set = std::collections::BTreeSet::new();
        for layer in owned_layers {
            if layer >= model_layers {
                return Err(Refusal::InvalidFact(format!(
                    "MiniMax RHT_128 layer {layer} out of range for {model_layers} layers"
                )));
            }
            if !owned_set.insert(layer) {
                return Err(Refusal::InvalidFact(format!(
                    "MiniMax RHT_128 duplicate owned layer {layer}"
                )));
            }
        }
        let specs: Vec<_> = (0..model_layers)
            .map(|layer| {
                if owned_set.contains(&layer) {
                    Rht128LayerSpec::from_bms_layout(layer, bms, 128, 128)
                } else {
                    Rht128LayerSpec::unrotated(layer)
                }
            })
            .collect();
        Rht128TablePlan::new(&specs).map_err(|error| Refusal::InvalidFact(format!("MiniMax RHT_128 plan: {error}")))
    }

    /// Canonical per-rank [`Rht128ArenaIdentity`] descriptors covering every global HF layer
    /// `0..model_layers` across 1×RTX, 2×RTX `Heads` (co-owned layers), or 2×RTX `Layers`.
    pub fn rht128_arena_identities(
        model_layers: usize,
        rank_layers: &[Vec<usize>],
        heads: bool,
        kv_layout: KvLayout,
    ) -> Result<Vec<Rht128ArenaIdentity>, Refusal> {
        if model_layers == 0 || rank_layers.is_empty() {
            return Err(Refusal::InvalidFact("MiniMax RHT_128 identity requires positive layers and ranks".into()));
        }
        let world_size = rank_layers.len();
        let kv_heads = if heads { 2usize } else { 4usize };
        let rotated = kv_layout == KvLayout::Bms(GqaBmsKvLayout::I4mr);
        let mut arenas = Vec::with_capacity(world_size);
        for (rank, owned) in rank_layers.iter().enumerate() {
            let plan = Self::rht128_table_plan(model_layers, owned.iter().copied(), kv_layout)?;
            let owned_set: std::collections::BTreeSet<usize> = owned.iter().copied().collect();
            let mut layers = Vec::with_capacity(model_layers);
            for layer in 0..model_layers {
                if owned_set.contains(&layer) {
                    if rotated {
                        layers.push(Rht128LayerIdentity::owned_rotated(layer, Some(128), Some(128), kv_heads));
                    } else {
                        layers.push(Rht128LayerIdentity::owned_unrotated(layer));
                    }
                } else {
                    let owner_rank = rank_layers.iter().position(|r| r.contains(&layer)).ok_or_else(|| {
                        Refusal::InvalidFact(format!("MiniMax RHT_128 global layer {layer} has no owning rank"))
                    })?;
                    layers.push(Rht128LayerIdentity::foreign(layer, owner_rank));
                }
            }
            arenas.push(
                Rht128ArenaIdentity::from_plan(rank, world_size, model_layers, layers, &plan)
                    .map_err(|error| Refusal::InvalidFact(format!("MiniMax RHT_128 identity: {error}")))?,
            );
        }
        Ok(arenas)
    }

    /// Canonical prefix-identity digest over all ranks (`None` for unrotated layouts, `Some` for `i4mr`).
    pub fn rht128_prefix_digest(
        model_layers: usize,
        rank_layers: &[Vec<usize>],
        heads: bool,
        kv_layout: KvLayout,
    ) -> Result<Option<[u8; 32]>, Refusal> {
        let arenas = Self::rht128_arena_identities(model_layers, rank_layers, heads, kv_layout)?;
        cuteafd_core::rht128_identity_digest(&arenas)
            .map_err(|error| Refusal::InvalidFact(format!("MiniMax RHT_128 identity: {error}")))
    }
}

fn bms_refusal(error: cuteafd_core::BmsError) -> Refusal {
    Refusal::InvalidFact(format!("MiniMax BMS pages: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    fn manifest() -> Value {
        serde_json::from_str(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/minimax_msa_programs.json"
        ))
        .unwrap()
    }
    fn cfg() -> MiniMaxM3Config {
        MiniMaxM3Config::from_hf(
            &serde_json::from_str(include_str!("fixtures/config.json")).unwrap(),
        )
        .unwrap()
    }
    #[test]
    fn k3_msa_cache_has_independent_key_value_pages_and_prefix_identity() {
        use cuteafd_core::GqaPlaneIntKvLayout::*;
        // Frozen K1 plane layout, D128. Sizes differ for i8:i4; FP8
        // retains the original page-scoped descales and byte extents.
        for (layout, k, v) in [(KvLayout::Fp8, 528, 528), (KvLayout::Bf16, 1024, 1024),
            (KvLayout::Integer(I8), 544, 544), (KvLayout::Integer(I8I4), 544, 288),
            (KvLayout::Integer(I4), 288, 288)] {
            let cache = MsaCache::with_layout(2, 17, 4, 1024, layout).unwrap();
            assert_eq!(cache.page_planes(), [("keys", 64*k), ("values", 64*v), ("index", 8448)]);
            let buffers: std::collections::BTreeMap<_, _> = cache.buffers().unwrap().into_iter().collect();
            assert_eq!(buffers["layer.0.keys"], 17*64*k);
            assert_eq!(buffers["layer.1.values"], 17*64*v);
            assert_eq!(buffers["layer.1.index"], 17*8448);
            assert_eq!(layout.records(4).record_bytes(), Some((k+v) as usize));
            for other in [KvLayout::Fp8, KvLayout::Bf16, KvLayout::Integer(I8), KvLayout::Integer(I8I4), KvLayout::Integer(I4)] {
                assert_eq!(layout.records(4) == other.records(4), layout == other);
            }
        }
        // Rank-local physical rows are independently aligned. TP2 must
        // not simply divide the whole four-head stride in half.
        let heads = HeadsLayout::new(&cfg(), 0, 64).unwrap();
        let cache = MsaCache::for_heads_with_layout(&heads, 17, 4, 1024, KvLayout::Integer(I8I4)).unwrap();
        assert_eq!(cache.page_planes(), [("keys", 17408), ("values", 9216), ("index", 8448)]);
    }

    #[test]
    fn heads_layout_partitions_paired_queries_index_groups_and_ffn_neurons() {
        let cfg = cfg();
        let ranks = [HeadsLayout::new(&cfg, 0, 17).unwrap(), HeadsLayout::new(&cfg, 1, 17).unwrap()];
        for (rank, layout) in ranks.into_iter().enumerate() {
            assert_eq!((layout.rank(), layout.rows(), layout.layers()), (rank as u8, 17, 60));
            assert_eq!((layout.query_heads(), layout.kv_heads(), layout.index_heads()), (32, 2, 2));
            assert_eq!(layout.index_head_offset(), layout.kv_head_offset());
            for local_kv in 0..layout.kv_heads() {
                let global_kv = layout.kv_head_offset() + local_kv;
                for local_query in local_kv * 16..(local_kv + 1) * 16 {
                    assert_eq!((layout.query_head_offset() + local_query) / 16, global_kv);
                }
            }
        }
        let ranges = |start: fn(HeadsLayout) -> u32, count: fn(HeadsLayout) -> u32| {
            ranks.into_iter().flat_map(|layout| start(layout)..start(layout) + count(layout)).collect::<Vec<_>>()
        };
        assert_eq!(ranges(HeadsLayout::query_head_offset, HeadsLayout::query_heads), (0..64).collect::<Vec<_>>());
        assert_eq!(ranges(HeadsLayout::kv_head_offset, HeadsLayout::kv_heads), (0..4).collect::<Vec<_>>());
        assert_eq!(ranges(HeadsLayout::index_head_offset, HeadsLayout::index_heads), (0..4).collect::<Vec<_>>());
        assert_eq!(ranges(HeadsLayout::dense_neuron_offset, HeadsLayout::dense_neurons), (0..12288).collect::<Vec<_>>());
        assert_eq!(ranges(HeadsLayout::shared_neuron_offset, HeadsLayout::shared_neurons), (0..3072).collect::<Vec<_>>());
        for (rank, rows) in [(2, 1), (0, 0), (1, 4097)] {
            assert!(HeadsLayout::new(&cfg, rank, rows).is_err());
        }
        let mut wrong = cfg.clone(); wrong.msa.index_heads = 2;
        assert!(HeadsLayout::new(&wrong, 0, 1).is_err());
    }

    #[test]
    fn heads_cache_halves_only_kv_and_retains_all_layers_and_one_shared_index() {
        for rank in 0..2 {
            let layout = HeadsLayout::new(&cfg(), rank, 64).unwrap();
            for context in [63, 64, 65, 270, 1048576] {
                let whole = MsaCache::new(60, 17, 16, context).unwrap();
                let local = MsaCache::for_heads(&layout, 17, 16, context).unwrap();
                assert_eq!((whole.kv_heads(), local.kv_heads()), (4, 2));
                assert_eq!(local.table_width, whole.table_width);
                let whole = whole.buffers().unwrap().into_iter().collect::<std::collections::BTreeMap<_, _>>();
                let local = local.buffers().unwrap().into_iter().collect::<std::collections::BTreeMap<_, _>>();
                assert_eq!(whole.len(), local.len());
                for (name, bytes) in &whole {
                    let split_kv = name.ends_with(".keys") || name.ends_with(".values");
                    assert_eq!(local[name], if split_kv { 17 * 17408 } else { *bytes }, "{name}");
                }
                assert_eq!(local["layer.59.keys"], 17 * 17408);
                assert_eq!(local["layer.59.values"], 17 * 17408);
                assert_eq!(local["layer.59.index"], 17 * 8448);
            }
        }
    }

    #[test]
    fn heads_unit_inventory_has_one_fp32_partial_and_exact_allocation_tails() {
        use crate::placement::planner::ComponentKind;
        for rows in [1, 64, 4096] {
            let layout = HeadsLayout::new(&cfg(), 1, rows).unwrap();
            let buffers = layout.buffers().into_iter().collect::<std::collections::BTreeMap<_, _>>();
            let rows = u64::from(rows);
            for (name, stride) in [("query", 8192), ("key", 512), ("value", 512),
                ("index_query", 512), ("index_key", 256), ("gate", 12288), ("up", 12288),
                ("residual", 24576), ("reduction", 24576), ("routed", 12288), ("logits", 512)] {
                assert_eq!(buffers[name], rows * stride, "{name}");
            }
            assert!(!buffers.contains_key("combined"));
            let mut components = layout.components("minimax.heads.unit", Lifetime::TARGET, 17).unwrap();
            assert_eq!(components.len(), buffers.len());
            assert!(components.iter().all(|component| matches!(component.kind, ComponentKind::Allocation { .. })));
            crate::placement::planner::fixed_request_tails(&mut components, 17, &[]).unwrap();
            assert_eq!(components.len(), buffers.len() + buffers.values().filter(|&&bytes| bytes > 1 << 20).count());
            for (name, bytes) in &buffers {
                let id = format!("minimax.heads.unit.{name}");
                assert_eq!(components.iter().filter(|component| matches!(&component.kind,
                    ComponentKind::Allocation { template, .. } if template.id == id
                        && template.bytes == *bytes && template.location == Location::coordinator(1)
                        && template.view.is_none())).count(), 1);
                assert_eq!(components.iter().filter(|component| matches!(&component.kind,
                    ComponentKind::AllocationGranularity(tail) if tail.id == format!("{id}.tail")))
                    .count(), usize::from(*bytes > 1 << 20));
            }
        }
    }

    #[test]
    fn serialized_heads_slots_follow_shared_sequence_count_and_maximum_extent() {
        for (decode, prefill) in [(1, 2752), (64, 16), (16, 4096)] {
            let rows = HeadsLayout::serialized_peer_rows(decode, prefill).unwrap();
            assert_eq!(rows.len(), cuteafd_core::HEAD_REDUCTION_PARITY_SLOTS);
            assert_eq!(rows, [decode.max(prefill); 2]);
            let buffers = HeadsLayout::peer_buffers(&rows, false).unwrap();
            let received = buffers.iter().filter(|(name, _)| name.starts_with("recv.")).collect::<Vec<_>>();
            assert_eq!(received.len(), cuteafd_core::HEAD_REDUCTION_PARITY_SLOTS);
            assert!(received.iter().all(|(_, bytes)| *bytes == u64::from(decode.max(prefill)) * 6144 * 4));
        }
        assert!(HeadsLayout::serialized_peer_rows(0, 16).is_err());
        assert!(HeadsLayout::serialized_peer_rows(16, 4097).is_err());
    }

    #[test]
    fn heads_peer_slots_are_fp32_reused_by_both_reductions_and_count_flags_once() {
        for diagnostics in [false, true] {
            let rows = [64, 2048, 4096];
            let buffers = HeadsLayout::peer_buffers(&rows, diagnostics).unwrap()
                .into_iter().collect::<std::collections::BTreeMap<_, _>>();
            let storage = crate::serving_capacity::PeerStorageLayout::new(3, 4096 * 6144 * 4, diagnostics).unwrap();
            for (slot, rows) in rows.into_iter().enumerate() {
                assert_eq!(buffers[&format!("recv.{slot}")], u64::from(rows) * 6144 * 4);
            }
            assert_eq!(buffers["control"], storage.control_bytes as u64);
            assert_eq!(buffers["abort"], 256);
            assert_eq!(buffers.get("progress").copied().unwrap_or(0), storage.progress_bytes as u64);
            assert_eq!(buffers.len(), 5 + usize::from(diagnostics));
            for rank in 0..2 {
                assert!(HeadsLayout::peer_components(rank, &rows, diagnostics, "minimax.heads.peer", 17).is_ok());
            }
        }
        for rows in [vec![], vec![0], vec![4097]] {
            assert!(HeadsLayout::peer_buffers(&rows, false).is_err());
        }
        assert!(HeadsLayout::peer_components(2, &[1], false, "minimax.heads.peer", 17).is_err());
    }

    #[test]
    fn decode_table_has_a_distinct_admitted_backing_without_reordering_canonical_rows() {
        for requests in [1, 3, 16, 64] {
            for context in [270, 1048576] {
                let cache = MsaCache::new(1, 5, requests, context).unwrap();
                let buffers = cache.buffers().unwrap().into_iter().collect::<std::collections::BTreeMap<_, _>>();
                let bytes = u64::from(requests) * u64::from(cache.table_width) * 4;
                assert_eq!(buffers["page_table"], bytes);
                assert_eq!(buffers["decode_table"], bytes);
                let mut components = cache.components("minimax.cache.0", 0, 5).unwrap();
                use crate::placement::planner::{ComponentKind, fixed_request_tails};
                assert!(components.iter().all(|component| matches!(component.kind, ComponentKind::Allocation { .. })));
                fixed_request_tails(&mut components, 5, &[]).unwrap();
                for name in ["page_table", "decode_table"] {
                    let id = format!("minimax.cache.0.{name}");
                    assert_eq!(components.iter().filter(|component| matches!(&component.kind,
                        ComponentKind::Allocation { template, .. } if template.id == id
                            && template.bytes == bytes && template.view.is_none())).count(), 1);
                    // Small allocations share driver blocks, so only large owners have a tail.
                    assert_eq!(components.iter().filter(|component| matches!(&component.kind,
                        ComponentKind::AllocationGranularity(tail) if tail.id == format!("{id}.tail"))).count(),
                        usize::from(bytes > 1 << 20));
                }
            }
        }
    }

    #[test]
    fn packed_metadata_keeps_segment_views_aligned_and_decode_contiguous() {
        assert_eq!(UnitMetadata::new(17).unwrap().buffers(), vec![("positions", 136),
            ("slots", 136), ("causal_lengths", 68),
            ("cache_lengths", 4), ("query_offsets", 8)]);
        for requests in 2..=64 {
            let layout = UnitMetadata::for_requests(64, requests).unwrap();
            let buffers = layout.buffers().into_iter().collect::<std::collections::BTreeMap<_, _>>();
            let mut cursor = 0;
            for segment in 0..requests {
                let row = layout.segment_row(cursor).unwrap();
                assert_eq!((row * 4) % 16, 0);
                assert_eq!((row * 8) % 16, 0);
                cursor = row + if segment + 1 == requests { 65 - requests } else { 1 };
                let block = layout.segment_offset(segment).unwrap();
                assert_eq!(block % 16, 0);
                assert!(block + 16 <= buffers["query_offsets"]);
                assert!(block + 16 <= buffers["cache_lengths"]);
            }
            assert!(cursor <= layout.metadata_rows());
            assert!(buffers["query_offsets"] >= u64::from(requests + 1) * 4);
            assert!(buffers["cache_lengths"] >= u64::from(requests) * 4);
            assert_eq!(buffers["positions"], u64::from(layout.metadata_rows()) * 8);
            assert!(!buffers.contains_key("key_descale") && !buffers.contains_key("batch_ids"));
            assert!(layout.segment_offset(requests).is_err());
            assert!(layout.segment_row(layout.metadata_rows()).is_err());
        }
        for (rows, requests) in [(0, 1), (4097, 1), (64, 0), (64, 65)] {
            assert!(UnitMetadata::for_requests(rows, requests).is_err());
        }
    }
    #[test]
    fn head_inventory_has_one_owner_per_native_allocation() {
        let config = cfg();
        let head = HeadLayout::new(&config, 1024).unwrap();
        assert_eq!(head.buffers(), vec![("tokens", 4096), ("normalized", 1024 * 6144 * 2),
            ("logits", 1024 * 200064 * 4),
            ("workspace", cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE as u64)]);
        assert!(HeadLayout::new(&config, 0).is_err());
        assert!(HeadLayout::new(&config, 4097).is_err());
        let mut wrong = config.clone(); wrong.vocab_size -= 1;
        assert!(HeadLayout::new(&wrong, 1024).is_err());
    }

    #[test]
    fn forward_inventory_validates_all_kernels_without_private_scratch() {
        let manifest: Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/minimax_forward_programs.json")).unwrap();
        let (programs, specs) = ForwardPrograms::resolve(&manifest, 2048).unwrap();
        assert_eq!(specs.len(), 4);
        assert_eq!(programs.gather.rows, 4096);
        assert!(specs.iter().all(|spec| spec.scratch.is_empty()));
        assert!(ForwardPrograms::resolve(&manifest, 0).is_err());
        assert!(ForwardPrograms::resolve(&manifest, 4097).is_err());
        for i in 0..4 {
            let mut bad = manifest.clone(); bad["programs"].as_array_mut().unwrap().remove(i);
            assert!(ForwardPrograms::resolve(&bad, 1).is_err());
            let mut bad = manifest.clone(); bad["programs"].as_array_mut().unwrap().push(manifest["programs"][i].clone());
            assert!(ForwardPrograms::resolve(&bad, 1).is_err());
            for field in ["dtype", "shape", "role"] {
                let mut bad = manifest.clone(); bad["programs"][i]["pointers"][0][field] = json!("wrong");
                assert!(ForwardPrograms::resolve(&bad, 1).is_err());
            }
        }
    }
    #[test]
    fn producer_inventory_charges_each_scratch_owner_once() {
        let manifest: Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/minimax_producer_programs.json")).unwrap();
        let (programs, specs) = ProducerPrograms::resolve(&manifest, 2048).unwrap();
        assert_eq!(specs.len(), 5);
        assert_eq!(programs.workspace(), vec![
            ("minimax_norm_rope_h64", 4096 * 64 * 256),
            ("minimax_norm_rope_h4", 4096 * 4 * 256),
            ("minimax_index_producer", 4096 * 2304),
        ]);
        let mut components = programs.workspace_components("minimax.producer.0", 0, Lifetime::TARGET, 16).unwrap();
        use crate::placement::planner::{ComponentKind, fixed_request_tails};
        assert!(components.iter().all(|component| matches!(component.kind, ComponentKind::Allocation { .. })));
        fixed_request_tails(&mut components, 16, &[]).unwrap();
        assert!(components.iter().any(|c| matches!(&c.kind,
            ComponentKind::AllocationGranularity(tail)
                if tail.id == "minimax.producer.0.minimax_index_producer.tail")));
        assert_eq!(components.iter().filter(|c| matches!(&c.kind,
            ComponentKind::Allocation { .. })).count(), 3);
        assert!(ProducerPrograms::resolve(&manifest, 4097).is_err());
        assert!(ProducerPrograms::resolve(&manifest, 0).is_err());
        let mut bad = manifest.clone(); bad["programs"].as_array_mut().unwrap().pop();
        assert!(ProducerPrograms::resolve(&bad, 1).is_err());
        let mut bad = manifest.clone(); bad["programs"].as_array_mut().unwrap().push(manifest["programs"][0].clone());
        assert!(ProducerPrograms::resolve(&bad, 1).is_err());
        let mut bad = manifest.clone(); bad["programs"][2]["pointers"][5]["dtype"] = json!("int32");
        assert!(ProducerPrograms::resolve(&bad, 1).is_err());
    }
    fn narrow_manifest() -> Value {
        let mut manifest = manifest();
        for entry in manifest["programs"].as_array_mut().unwrap() {
            let name = entry["name"].as_str().unwrap();
            let mode = [Mode::IndexDecode, Mode::IndexPrefill, Mode::AttentionDecode, Mode::AttentionExtend]
                .into_iter().find(|m| m.name() == name).unwrap();
            let index = matches!(mode, Mode::IndexDecode | Mode::IndexPrefill);
            let extent = entry["geometry"][if index { "max_pages" } else { "max_batch" }].as_u64().unwrap() as u32;
            let rows = entry["capacity_rows"].as_u64().unwrap() as u32;
            let layout = Layout::for_heads(mode, rows, extent).unwrap();
            entry["name"] = layout.name().into();
            if index { entry["geometry"]["heads"] = 2.into(); }
            else { entry["geometry"]["query_heads"] = 32.into(); entry["geometry"]["kv_heads"] = 2.into(); entry["geometry"]["record_bytes"] = 272.into(); entry["geometry"]["scale_offset"] = 16384.into(); entry["geometry"]["scale_stride"] = 16.into(); }
            entry["scratch_bytes_at_capacity"]["scratch"] = layout.scratch.into();
            for p in entry["pointers"].as_array_mut().unwrap() {
                let shape = p["shape"].as_str().unwrap();
                p["shape"] = if p["name"] == "scratch" { format!("[{}]", layout.scratch) }
                    else if p["name"] == "q2k_indices" { shape.replacen("[4,", "[2,", 1) }
                    else { shape.replace(",4]", ",2]").replace(",4,128]", ",2,128]").replace(",528]", ",272]")
                        .replace("[rows,64", "[rows,32") }.into();
            }
        }
        manifest
    }

    #[test]
    fn mixed_target_manifest_resolves_exact_writer_and_readers_without_fp8_fallback() {
        use cuteafd_core::GqaPlaneIntKvLayout::*;
        // Clone the repository's pinned FP8 ABI metadata, changing only the
        // frozen integer compiler's reported record shapes and fields.
        for (heads, i8_bytes, i4_bytes) in [(false, 544, 288), (true, 272, 144)] {
            let base = if heads { narrow_manifest() } else { manifest() };
            let mut combined = base.clone();
            let forward: Value = serde_json::from_str(include_str!(
                "../../../../cuteafd-ffi/tests/fixtures/minimax_forward_programs.json")).unwrap();
            let mut forward = forward;
            if heads {
                let writer = forward["programs"].as_array_mut().unwrap().iter_mut()
                    .find(|entry| entry["name"] == "minimax_kv_pack").unwrap();
                writer["name"] = "minimax_kv_pack_h2".into();
                writer["geometry"]["heads"] = 2.into();
                writer["geometry"]["record_bytes"] = 272.into();
                writer["geometry"]["scale_offset"] = 16384.into();
                for p in writer["pointers"].as_array_mut().unwrap() {
                    p["shape"] = p["shape"].as_str().unwrap().replace("[rows,4,128]", "[rows,2,128]")
                        .replace("[pages,64,528]", "[pages,64,272]").into();
                }
            }
            let base_writer = forward.clone();
            for (record, key, value) in [(I8, i8_bytes, i8_bytes), (I8I4, i8_bytes, i4_bytes), (I4, i4_bytes, i4_bytes)] {
                for (source, dest) in [(&base, &mut combined), (&base_writer, &mut forward)] {
                    for entry in source["programs"].as_array().unwrap().iter().filter(|entry|
                        KvLayout::record_export(entry["name"].as_str().unwrap()) == Some(KvLayout::Fp8)) {
                        let mut entry = entry.clone();
                        let name = format!("{}{}", entry["name"].as_str().unwrap(), record.program_suffix());
                        entry["name"] = name.into();
                        let geometry = entry["geometry"].as_object_mut().unwrap();
                        geometry.remove("scale_offset");
                        geometry.remove("scale_stride");
                        geometry.insert("record_bytes".into(), key.into());
                        geometry.insert("value_record_bytes".into(), value.into());
                        geometry.insert("kv_format".into(), record.label().into());
                        let prefix = if entry["op"] == "minimax_kv_pack" { "pages" } else { "pool_pages" };
                        for p in entry["pointers"].as_array_mut().unwrap() {
                            if p["name"] == "key_cache" { p["shape"] = format!("[{prefix},64,{key}]").into(); }
                            if p["name"] == "value_cache" { p["shape"] = format!("[{prefix},64,{value}]").into(); }
                        }
                        dest["programs"].as_array_mut().unwrap().push(entry);
                    }
                }
            }
            for layout in [KvLayout::Fp8, KvLayout::Integer(I8), KvLayout::Integer(I8I4), KvLayout::Integer(I4)] {
                let (msa, specs) = MsaPrograms::resolve_with_layout(&cfg(), &combined, 16, 2048, 2049, heads, layout).unwrap();
                let (_, writer) = ForwardPrograms::resolve_with_layout(&forward, 2048, heads, layout).unwrap();
                assert_eq!(msa.layouts[0].kv_layout, KvLayout::Fp8); // independent index cache
                assert_eq!(msa.layouts[1].kv_layout, KvLayout::Fp8);
                assert_eq!(msa.layouts[2].kv_layout, layout);
                assert_eq!(msa.layouts[3].kv_layout, layout);
                assert_eq!(specs[2].name, Mode::AttentionDecode.export_name(heads, 16, layout));
                assert_eq!(specs[3].name, Mode::AttentionExtend.export_name(heads, 16, layout));
                assert!(writer.iter().any(|spec| KvLayout::record_export(&spec.name) == Some(layout)));
                if layout != KvLayout::Fp8 {
                    assert!(matches!(MsaPrograms::resolve_with_layout(&cfg(), &base, 16, 2048, 2049, heads, layout),
                        Err(Refusal::MissingExport { .. })));
                    assert!(matches!(ForwardPrograms::resolve_with_layout(&base_writer, 2048, heads, layout),
                        Err(Refusal::MissingExport { .. })));
                }
            }
        }
    }

    #[test]
    fn narrow_resolve_refuses_absent_exports_without_whole_fallback() {
        assert!(matches!(MsaPrograms::resolve_heads(&cfg(), &manifest(), 16, 2048, 2049),
            Err(Refusal::MissingExport { export, .. }) if export == "minimax_index_decode_h2"));
        let producer: Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/minimax_producer_programs.json")).unwrap();
        assert!(matches!(ProducerPrograms::resolve_heads(&producer, 2048),
            Err(Refusal::MissingExport { export, .. }) if export == "minimax_norm_rope_h32"));
        let forward: Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/minimax_forward_programs.json")).unwrap();
        assert!(matches!(ForwardPrograms::resolve_heads(&forward, 2048),
            Err(Refusal::MissingExport { export, .. }) if export == "minimax_kv_pack_h2"));
    }

    #[test]
    fn narrow_workspace_uses_compiled_scratch_and_head_strides_with_replicated_index_keys() {
        let narrow = narrow_manifest();
        let (programs, specs) = MsaPrograms::resolve_heads(&cfg(), &narrow, 16, 2048, 2049).unwrap();
        assert_eq!(specs.len(), 4);
        assert!(programs.layouts.iter().all(|l| l.kv_heads() == 2 && l.query_heads() == 32));
        assert!(matches!(MsaPrograms::resolve(&cfg(), &narrow, 16, 2048, 2049), Err(Refusal::MissingExport { .. })));
        for prefill in [false, true] {
            let narrow = programs.workspace(prefill).into_iter().collect::<std::collections::BTreeMap<_, _>>();
            let (whole, _) = MsaPrograms::resolve(&cfg(), &manifest(), 16, 2048, 2049).unwrap();
            let whole = whole.workspace(prefill).into_iter().collect::<std::collections::BTreeMap<_, _>>();
            for name in ["index.query", "index.scales", "selections", "attention.query", "attention.key",
                "attention.output", "attention.lse", "attention.k_descale", "attention.v_descale"] {
                assert_eq!(narrow[name] * 2, whole[name], "{name}");
            }
            for name in ["index.produced_keys", "index.produced_scales", "attention.query_offsets"] {
                assert_eq!(narrow[name], whole[name], "replicated {name}");
            }
            let index = if prefill { programs.layouts[1] } else { programs.layouts[0] };
            let attention = if prefill { programs.layouts[3] } else { programs.layouts[2] };
            assert_eq!(narrow["index.scratch"], index.scratch);
            assert_eq!(narrow["attention.scratch"], attention.scratch);
            assert_ne!(narrow["index.scratch"] * 2, whole["index.scratch"]);
            assert_ne!(narrow["attention.scratch"] * 2, whole["attention.scratch"]);
            if prefill {
                assert_eq!(narrow["index.keys"], whole["index.keys"]);
                assert_eq!(narrow["index.key_scales"], whole["index.key_scales"]);
            }
            for rank in 0..2 {
                let components = programs.workspace_components("minimax.heads.msa", rank, prefill,
                    Lifetime::TARGET, 16).unwrap();
                assert_eq!(components.len(), narrow.len());
                assert!(components.iter().all(|c| matches!(&c.kind,
                    crate::placement::planner::ComponentKind::Allocation { template, .. }
                        if template.location == Location::coordinator(rank) && template.view.is_none())));
            }
        }
        for i in 0..4 {
            let mut bad = narrow.clone(); bad["programs"].as_array_mut().unwrap().remove(i);
            assert!(matches!(MsaPrograms::resolve_heads(&cfg(), &bad, 16, 2048, 2049), Err(Refusal::MissingExport { .. })));
            let mut bad = narrow.clone(); bad["programs"].as_array_mut().unwrap().push(narrow["programs"][i].clone());
            assert!(matches!(MsaPrograms::resolve_heads(&cfg(), &bad, 16, 2048, 2049), Err(Refusal::MissingExport { .. })));
        }
    }

    #[test]
    fn executable_inventory_requires_every_mode_and_exact_selection_strides() {
        let manifest = manifest();
        let (programs, specs) = MsaPrograms::resolve(&cfg(), &manifest, 16, 2048, 2049).unwrap();
        assert_eq!(specs.len(), 4);
        assert_eq!(programs.layouts[0].rows, 64);
        assert_eq!(programs.layouts[1].rows, 4096);
        let mut broken = manifest.clone();
        broken["programs"].as_array_mut().unwrap().pop();
        assert!(matches!(
            MsaPrograms::resolve(&cfg(), &broken, 16, 2048, 2049),
            Err(Refusal::MissingExport { .. })
        ));
        let mut broken = manifest.clone();
        broken["programs"]
            .as_array_mut()
            .unwrap()
            .push(manifest["programs"][0].clone());
        assert!(MsaPrograms::resolve(&cfg(), &broken, 16, 2048, 2049).is_err());
        for field in ["shape", "dtype", "role"] {
            let mut broken = manifest.clone();
            broken["programs"][0]["pointers"][0][field] = json!("wrong");
            assert!(MsaPrograms::resolve(&cfg(), &broken, 16, 2048, 2049).is_err());
        }
        assert!(MsaPrograms::resolve(&cfg(), &manifest, 65, 2048, 2049).is_err());
        assert!(MsaPrograms::resolve(&cfg(), &manifest, 16, 4097, 2049).is_err());
        assert!(MsaPrograms::resolve(&cfg(), &manifest, 16, 2048, 1048577).is_err());
        let mut config = cfg();
        config.heads = 32;
        assert!(MsaPrograms::resolve(&config, &manifest, 16, 2048, 2049).is_err());
    }

    #[test]
    fn wide_128_decode_selects_m128_stems_while_keeping_extend_batch_64() {
        let mut wide = manifest();
        for (src_name, dst_name, mode, heads) in [
            ("minimax_index_decode", "minimax_index_decode_m128", Mode::IndexDecode, 4u32),
            ("minimax_attention_decode", "minimax_attention_decode_m128", Mode::AttentionDecode, 4u32),
        ] {
            let mut entry = wide["programs"].as_array().unwrap().iter()
                .find(|e| e["name"] == src_name).unwrap().clone();
            let extent = if mode == Mode::IndexDecode {
                entry["geometry"]["max_pages"].as_u64().unwrap() as u32
            } else { 128 };
            let layout = Layout::new(mode, 128, extent).unwrap();
            entry["name"] = json!(dst_name);
            entry["capacity_rows"] = json!(128);
            entry["geometry"]["max_rows"] = json!(128);
            if mode == Mode::AttentionDecode { entry["geometry"]["max_batch"] = json!(128); }
            entry["scratch_bytes_at_capacity"]["scratch"] = json!(layout.scratch);
            for p in entry["pointers"].as_array_mut().unwrap() {
                if p["name"] == "q2k_indices" { p["shape"] = json!(format!("[{heads},128,16]")); }
                if p["name"] == "scratch" { p["shape"] = json!(format!("[{}]", layout.scratch)); }
            }
            wide["programs"].as_array_mut().unwrap().push(entry);
        }
        let (programs, specs) = MsaPrograms::resolve(&cfg(), &wide, 128, 2048, 2049).unwrap();
        assert_eq!(specs[0].name, "minimax_index_decode_m128");
        assert_eq!(specs[2].name, "minimax_attention_decode_m128");
        assert_eq!(specs[3].name, "minimax_attention_extend");
        assert_eq!(programs.layouts[0].rows, 128);
        assert_eq!(programs.layouts[2].rows, 128);
        assert_eq!(programs.layouts[3].extent, 64);
        let (_, narrow_specs) = MsaPrograms::resolve(&cfg(), &wide, 64, 2048, 2049).unwrap();
        assert_eq!(narrow_specs[0].name, "minimax_index_decode");
        assert_eq!(narrow_specs[2].name, "minimax_attention_decode");
    }
    #[test]
    fn owners_keep_compiled_strides_padding_and_independent_backing_tails() {
        let (programs, _) = MsaPrograms::resolve(&cfg(), &manifest(), 16, 2048, 2049).unwrap();
        let decode = programs
            .workspace(false)
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!(decode["selections"], 64 * 256);
        assert_eq!(decode["index.scratch"], 25202688);
        let prefill = programs
            .workspace(true)
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!(prefill["selections"], 4096 * 256);
        assert_eq!(prefill["index.keys"], 1048576 * 128);
        assert_eq!(prefill["index.key_scales"], 1048576 * 4);
        assert_eq!(prefill["index.scratch"], 539197952);
        let mut components = programs
            .workspace_components("minimax.prefill.0", 0, true, Lifetime::TARGET, 16)
            .unwrap();
        use crate::placement::planner::{ComponentKind, fixed_request_tails};
        assert_eq!(components.len(), prefill.len());
        assert!(components.iter().all(|component| matches!(component.kind, ComponentKind::Allocation { .. })));
        fixed_request_tails(&mut components, 16, &[]).unwrap();
        assert!(components.len() > prefill.len());
        assert!(components.iter().any(|c| matches!(&c.kind,
            crate::placement::planner::ComponentKind::AllocationGranularity(tail)
                if tail.id == "minimax.prefill.0.index.scratch.tail")));
        assert!(programs
            .workspace_components("", 0, true, Lifetime::TARGET, 16)
            .is_err());
    }
    #[test]
    fn cache_charges_planar_kv_and_packed_index_once_per_layer() {
        for (context, width) in [
            (127, 4),
            (128, 4),
            (129, 4),
            (2048, 32),
            (2049, 36),
            (1048576, 16384),
        ] {
            let cache = MsaCache::new(60, 17, 16, context).unwrap();
            assert_eq!(cache.table_width, width);
            let buffers = cache
                .buffers()
                .unwrap()
                .into_iter()
                .collect::<std::collections::BTreeMap<_, _>>();
            let globals = ["page_table", "decode_table", "lengths"];
            assert_eq!(buffers.len(), cache.layers as usize * 3 + globals.len());
            assert_eq!(buffers["layer.59.keys"], 17 * 33792);
            assert_eq!(buffers["layer.0.values"], 17 * 33792);
            assert_eq!(buffers["layer.17.index"], 17 * 8448);
            assert_eq!(buffers["page_table"], 16 * u64::from(width) * 4);
            assert_eq!(buffers["lengths"], 16 * 4);
            assert!(!cache.components("minimax.cache", 0, 17).unwrap().is_empty());
        }
        assert!(MsaCache::new(0, 1, 1, 128).is_err());
        assert!(MsaCache::new(1, u32::MAX, 1, 128).is_err());
    }

    #[test]
    fn bms_cache_charges_header_pages_and_exact_named_staging_owners() {
        use cuteafd_core::{BmsLaunchRows, BmsMarkSegment, BmsPageLayout, BmsPreparedSealBanks, BmsStaging, GqaBmsKvLayout,
            GqaPlaneIntKvLayout};
        use cuteafd_ffi::minimax_m3::KvLayout;
        for layout in GqaBmsKvLayout::ALL {
            let cache = MsaCache::with_layout(60, 17, 16, 4096, KvLayout::Bms(layout)).unwrap();
            // Pool slope: one 64-row page of each plane is the BMS page stride, headers included.
            let [key, value] = BmsPageLayout::gqa_planes(layout, 4, 128, 64);
            assert_eq!(cache.page_planes(), [("keys", key.stride() as u64), ("values", value.stride() as u64), ("index", 8448)]);
            let buffers = cache.buffers().unwrap().into_iter().collect::<std::collections::BTreeMap<_, _>>();
            assert_eq!(buffers["layer.59.keys"], 17 * key.stride() as u64);
            assert_eq!(buffers["layer.0.values"], 17 * value.stride() as u64);
            for (kv_heads, layers, marks) in [(4, 60, 0), (4, 30, 3), (2, 60, 5)] {
                let cache = MsaCache { kv_heads, ..cache };
                let bms = MsaBms::new(&cache, layers, 64, 4096, marks).unwrap().unwrap();
                let channels = if layout.key_means() { 2 } else { 1 } * kv_heads as usize * 128;
                assert_eq!(bms.channels(), channels);
                // Row-major `[slot][layer][64][C]`, each row `[K | V]` (`[V]` for `i8:i4m`): a
                // sealed plane reads its `Cp` channels at its offset in every row.
                let planes = channels / (kv_heads as usize * 128);
                assert_eq!(bms.planes(), planes);
                assert_eq!((0..planes).map(|plane| bms.plane_offset(plane)).collect::<Vec<_>>(),
                    (0..planes).map(|plane| plane * kv_heads as usize * 128).collect::<Vec<_>>());
                let staging = BmsStaging::new(16, layers as usize, channels, 64).unwrap();
                assert_eq!(bms.staging().unwrap(), staging);
                let segment = BmsMarkSegment { channels, layers: layers as usize };
                assert_eq!(bms.segment().unwrap(), segment);
                let mut expected = vec![
                    ("bms.open_pages", staging.owner().unwrap().bytes, cuteafd_core::KV_BMS_STAGING_OWNER),
                    ("bms.seal_list", BmsPreparedSealBanks::new(16, 16 * 4096).unwrap().owner().unwrap().bytes, cuteafd_core::KV_BMS_SEAL_LIST_OWNER),
                    ("bms.launch_rows", BmsLaunchRows { rows: 4096, channels }.owner().unwrap().bytes,
                        cuteafd_core::KV_BMS_LAUNCH_ROWS_OWNER)];
                assert_eq!(staging.owner().unwrap().bytes, 16 * layers as u64 * 64 * channels as u64 * 2);
                if marks > 0 {
                    expected.push(("bms.marks", u64::from(marks) * segment.checked_bytes().unwrap() as u64, "kv bms mark segments"));
                }
                assert_eq!(bms.buffers().unwrap(), expected);
            }
            // A decode step wider than one seal block has no BMS staging.
            assert!(MsaBms::new(&cache, 60, 65, 4096, 0).is_err());
        }
        // Existing records: no BMS owner, pages of 64 records.
        for kv in [KvLayout::Fp8, KvLayout::Bf16, KvLayout::Integer(GqaPlaneIntKvLayout::I8),
            KvLayout::Integer(GqaPlaneIntKvLayout::I8I4), KvLayout::Integer(GqaPlaneIntKvLayout::I4)] {
            let cache = MsaCache::with_layout(60, 17, 16, 4096, kv).unwrap();
            assert!(MsaBms::new(&cache, 60, 128, 4096, 3).unwrap().is_none());
            let [k, v] = kv.plane_bytes(4).map(|bytes| 64 * bytes as u64);
            assert_eq!(cache.page_planes(), [("keys", k), ("values", v), ("index", 8448)]);
        }
        assert_eq!(MsaCache::new(60, 17, 16, 4096).unwrap().page_planes(), [("keys", 33792), ("values", 33792), ("index", 8448)]);
        assert_eq!(MsaBms::slot_table_bytes(UnitMetadata::for_requests(4096, 4).unwrap()),
            u64::from(UnitMetadata::for_requests(4096, 4).unwrap().metadata_rows()) * 4);
    }

    #[test]
    fn exact_marks_carry_each_ranks_bms_segment_and_k1_marks_none() {
        use cuteafd_core::{prefix::HostCacheGeometry, BmsMarkSegment, GqaBmsKvLayout};
        use cuteafd_ffi::minimax_m3::KvLayout;
        let cfg = cfg();
        for layout in GqaBmsKvLayout::ALL {
            let wide = if layout.key_means() { 2 } else { 1 };
            let kv = KvLayout::Bms(layout);
            let whole = super::super::admission::bms_mark_segments(&cfg, kv, false, 1);
            assert_eq!(whole, [BmsMarkSegment { channels: wide * 512, layers: 60 }]);
            let layers = super::super::admission::bms_mark_segments(&cfg, kv, false, 2);
            assert_eq!(layers, [BmsMarkSegment { channels: wide * 512, layers: 30 }; 2]);
            let heads = super::super::admission::bms_mark_segments(&cfg, kv, true, 2);
            assert_eq!(heads, [BmsMarkSegment { channels: wide * 256, layers: 60 }; 2]);
            for segments in [whole, layers, heads] {
                let draft = HostCacheGeometry { unit_rows: 64, page_bytes: 1 << 20, mark_bytes: 4096, draft_bytes: 0,
                    draft_page_bytes: 0 };
                let geometry = segments.iter().try_fold(draft, |geometry, &segment| geometry.with_bms_marks(segment)).unwrap();
                let grown: usize = segments.iter().map(|segment| segment.checked_bytes().unwrap()).sum();
                assert_eq!(geometry.mark_bytes, 4096 + grown as u64, "the mark grows by exactly every rank's segment");
            }
        }
        for kv in [KvLayout::Fp8, KvLayout::Bf16, KvLayout::Integer(cuteafd_core::GqaPlaneIntKvLayout::I4)] {
            assert!(super::super::admission::bms_mark_segments(&cfg, kv, false, 2).is_empty());
        }
    }

    #[test]
    fn msa_bms_rht128_plans_global_layer_tables_and_distinguishes_topologies() {
        use cuteafd_core::{GqaBmsKvLayout::*, Rht128Role};
        let all60: Vec<usize> = (0..60).collect();
        let rank0: Vec<usize> = (0..30).collect();
        let rank1: Vec<usize> = (30..60).collect();

        // Unrotated formats plan to 0 bytes; i8:i4mr is refused fail-closed.
        for unrot in [KvLayout::Fp8, KvLayout::Bf16, KvLayout::Bms(I4m), KvLayout::Bms(I8I4m)] {
            assert_eq!(MsaBms::rht128_table_plan(60, all60.clone(), unrot).unwrap().total_bytes(), 0);
            assert_eq!(MsaBms::rht128_prefix_digest(60, &[all60.clone()], false, unrot).unwrap(), None);
        }
        assert!(MsaBms::rht128_table_plan(60, all60.clone(), KvLayout::Bms(I8I4mr)).is_err());

        // 1xRTX / 2xRTX Heads: 60 layers x (256 B K + 256 B V) = 30,720 B; 2xRTX Layers: 30 layers = 15,360 B/rank.
        let p_whole = MsaBms::rht128_table_plan(60, all60.clone(), KvLayout::Bms(I4mr)).unwrap();
        let p_r0 = MsaBms::rht128_table_plan(60, rank0.clone(), KvLayout::Bms(I4mr)).unwrap();
        let p_r1 = MsaBms::rht128_table_plan(60, rank1.clone(), KvLayout::Bms(I4mr)).unwrap();
        assert_eq!(p_whole.total_bytes(), 30_720);
        assert_eq!(p_r0.total_bytes(), 15_360);
        assert_eq!(p_r1.total_bytes(), 15_360);
        assert_ne!(p_r0.host_bytes_sha256(), p_r1.host_bytes_sha256(), "rank 1 uses global layers 30..60, not 0..30");

        // Foreign layers on rank 1 (0..30) are explicitly unrotated (0 B) and never resolve K/V pointers.
        let off5 = p_r1.layer_offsets(5).unwrap();
        assert_eq!((off5.k_offset, off5.v_offset), (None, None));
        // Verify global-layer seed immunity on rank 1 layer 35 (matches global layer 35, not local index 5).
        let img = p_r1.materialize_host_bytes();
        let off35 = p_r1.layer_offsets(35).unwrap();
        let read_words = |off: usize| -> Vec<u32> {
            img[off..off + 16].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        assert_eq!(read_words(off35.k_offset.unwrap()), cuteafd_core::rht128_sign_words(35, Rht128Role::K, 128).unwrap());
        assert_eq!(read_words(off35.v_offset.unwrap()), cuteafd_core::rht128_sign_words(35, Rht128Role::V, 128).unwrap());
        assert_ne!(read_words(off35.k_offset.unwrap()), cuteafd_core::rht128_sign_words(5, Rht128Role::K, 128).unwrap());

        // Prefix digests are distinct across 1xRTX, 2xRTX Heads, and 2xRTX Layers.
        let d_single = MsaBms::rht128_prefix_digest(60, &[all60.clone()], false, KvLayout::Bms(I4mr)).unwrap().unwrap();
        let d_heads = MsaBms::rht128_prefix_digest(60, &[all60.clone(), all60.clone()], true, KvLayout::Bms(I4mr)).unwrap().unwrap();
        let d_layers = MsaBms::rht128_prefix_digest(60, &[rank0, rank1], false, KvLayout::Bms(I4mr)).unwrap().unwrap();
        assert_ne!(d_single, d_heads);
        assert_ne!(d_single, d_layers);
        assert_ne!(d_heads, d_layers);
    }
}

fn components<S: AsRef<str>>(
    buffers: Vec<(S, u64)>,
    prefix: &str,
    rank: u8,
    lifetime: Lifetime,
    maximum_pages: u64,
    category: Category,
) -> Result<Vec<Component>, Refusal> {
    if prefix.is_empty() || rank > 1 || maximum_pages == 0 {
        return Err(Refusal::InvalidFact(
            "invalid MiniMax MSA owner identity".into(),
        ));
    }
    let mut out = Vec::new();
    for (name, bytes) in buffers {
        if bytes == 0 || bytes > isize::MAX as u64 {
            return Err(Refusal::Overflow("MiniMax MSA owner"));
        }
        let allocation = Allocation::buffer(
            format!("{prefix}.{}", name.as_ref()),
            Location::coordinator(rank),
            bytes,
            lifetime,
            category,
            "MiniMax native MSA",
        );
        out.push(Component::allocation(
            allocation,
            ByteCurve::fixed(bytes, maximum_pages),
            false,
            maximum_pages,
        ));
    }
    Ok(out)
}
