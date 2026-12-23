//! Device-bound native programs and residual scheduling for the coordinator.
//! The unbound operation backend still refuses with its owning work item
//! (#273), never substitute arithmetic.
use super::block::{MixSite, Ops, Routes};
use anyhow::{bail, ensure, Context, Result};
use cuteafd_ffi::{programs::Programs, Bf16Add, KimiExpertInput, KimiFfn, KimiFfnBatch,
    KimiKda, KimiKdaCommit, KimiLatent, KimiMlaMode, KimiPrefixMode, KimiResidual,
    KimiResidualBatch, KimiResidualSite, KimiRmsNorm, KimiRouter};
use crate::shared::{memory::{device::{Allocation, Device, DeviceOwner, Stream}, Tag}, prefix::view};
use cuteafd_ffi::{CuteafdDeviceBuffer, programs::VocabularyHead};
use std::rc::Rc;
use super::weights::GlobalWeights;
use cuteafd_core::memory_layout::{Basis, Category};
use cuteafd_loader_kimi_k3::{families::kimi_k3::config::KimiAttention, families::kimi_k3::config::KimiK3Config, families::kimi_k3::records::DraftKv, families::kimi_k3::records::KvFormats};
use cuteafd_loader_placement::placement::Demand;
use std::collections::BTreeMap;

/// A device-resident batch: `rows` BF16 rows of `width` in one plane.
#[derive(Clone, Copy, Debug)]
pub struct Plane {
    pub ptr: *mut std::ffi::c_void,
    pub rows: usize,
    pub width: usize,
}

/// TP2 publications keep native, transformed-basis, and shared-K2 F32 arithmetic distinct.
#[derive(Clone, Copy)]
pub(super) enum CorePartial {
    K6Bf16(CuteafdDeviceBuffer),
    NativeF32(CuteafdDeviceBuffer),
    /// Native EXLR8 v4 K2 shared-expert `down_tp2_core` F32 partial `[rows, 7168]`.
    /// Travels in full F32 on the wire and is summed in F32 across ranks BEFORE `down_tp2_egress`.
    SharedK2F32(CuteafdDeviceBuffer),
}
/// Native/K6 partials narrow to BF16 on the wire; SharedK2 stays full F32 for pre-egress sum.
#[derive(Clone, Copy)]
pub(super) enum CoreWire {
    K6Bf16(CuteafdDeviceBuffer),
    NativeBf16(CuteafdDeviceBuffer),
    SharedK2F32(CuteafdDeviceBuffer),
}

pub(super) enum CoreMeet {
    Native { peer_bf16: CuteafdDeviceBuffer },
    K6 { local: CuteafdDeviceBuffer, peer: CuteafdDeviceBuffer },
    SharedK2F32 { local: CuteafdDeviceBuffer, peer: CuteafdDeviceBuffer },
}

#[derive(Clone, Copy)]
pub(super) struct CoreShape {
    pub(super) elements: usize,
    pub(super) bf16_bytes: usize,
    f32_bytes: usize,
}

impl CoreShape {
    pub(super) fn new(rows: usize) -> Result<Self> {
        ensure!(rows > 0, "empty Kimi peer partial");
        let elements = rows.checked_mul(7168).context("Kimi peer element count overflow")?;
        let f32_bytes = elements.checked_mul(size_of::<f32>()).context("Kimi F32 partial size overflow")?;
        Ok(Self { elements, bf16_bytes: elements * size_of::<u16>(), f32_bytes })
    }
}

impl CorePartial {
    pub(super) fn validate(self, shape: CoreShape, device: i32) -> Result<()> {
        let (buffer, bytes) = match self {
            Self::K6Bf16(buffer) => (buffer, shape.bf16_bytes),
            Self::NativeF32(buffer) | Self::SharedK2F32(buffer) => (buffer, shape.f32_bytes),
        };
        ensure!(!buffer.ptr.is_null(), "Kimi local partial pointer is null");
        ensure!(buffer.device_id == device, "Kimi local partial on wrong device");
        ensure!(buffer.bytes == bytes, "Kimi local partial extent changed");
        Ok(())
    }

    /// Interpret the receive slot according to the publishing rank's basis.
    pub(super) fn wire_in(self, shape: CoreShape, slot: CuteafdDeviceBuffer) -> Result<CoreWire> {
        Ok(match self {
            Self::K6Bf16(_) => CoreWire::K6Bf16(view(slot, 0, shape.bf16_bytes)?),
            Self::NativeF32(_) => CoreWire::NativeBf16(view(slot, 0, shape.bf16_bytes)?),
            Self::SharedK2F32(_) => CoreWire::SharedK2F32(view(slot, 0, shape.f32_bytes)?),
        })
    }

    pub(super) fn received(self, shape: CoreShape, wire: CoreWire, device: i32) -> Result<CoreMeet> {
        self.validate(shape, device)?;
        let (peer, expected_wire_bytes) = match wire {
            CoreWire::K6Bf16(b) | CoreWire::NativeBf16(b) => (b, shape.bf16_bytes),
            CoreWire::SharedK2F32(b) => (b, shape.f32_bytes),
        };
        ensure!(!peer.ptr.is_null(), "Kimi received partial pointer is null");
        ensure!(peer.device_id == device, "Kimi received partial on wrong device");
        ensure!(peer.bytes == expected_wire_bytes, "Kimi wire extent changed");
        match (self, wire) {
            (Self::NativeF32(_), CoreWire::NativeBf16(_)) => Ok(CoreMeet::Native { peer_bf16: peer }),
            (Self::K6Bf16(local), CoreWire::K6Bf16(_)) => Ok(CoreMeet::K6 { local, peer }),
            (Self::SharedK2F32(local), CoreWire::SharedK2F32(_)) => Ok(CoreMeet::SharedK2F32 { local, peer }),
            _ => bail!("Kimi peer partial precision/basis differs between ranks"),
        }
    }
}

/// The exported KDA programs (fork #29, exporter geometry `kimik3`, 48 heads
/// per TP2 rank): `kda_m{rows}` writes the head-local `o_norm(o, g)` output;
/// `o_proj` is not part of the program (`w_o` stays in the packed operand set
/// for the binding).
pub const KDA_PROGRAMS: [&str; 3] = ["kimik3_kda_m64", "kimik3_kda_m4096", "kimik3_kda_commit"];

/// Fixed-arena schedule for the fused residual update/mix/norm programs.
/// FFN output is folded into the next attention site (or the output site),
/// while a block-boundary FFN replaces the prefix with attention output.
pub fn residual_site(cfg: &KimiK3Config, site: MixSite) -> Result<KimiResidualSite> {
    ensure!(cfg.residual_block > 0 && cfg.max_residual_blocks() <= 8,
        "Kimi residual arena requires at most eight stored blocks");
    let (candidates, prefix, append) = match site {
        MixSite::Attention(layer) => {
            ensure!(layer < cfg.layers, "Kimi residual attention layer {layer} out of range");
            if layer == 0 { (1, KimiPrefixMode::Keep, true) }
            else { (layer.div_ceil(cfg.residual_block) + 1, KimiPrefixMode::Add,
                layer % cfg.residual_block == 0) }
        }
        MixSite::Ffn(layer) => {
            ensure!(layer < cfg.layers, "Kimi residual FFN layer {layer} out of range");
            (layer / cfg.residual_block + 2,
                if layer % cfg.residual_block == 0 { KimiPrefixMode::Replace } else { KimiPrefixMode::Add }, false)
        }
        MixSite::Output => (cfg.max_residual_blocks() + 1, KimiPrefixMode::Add, false),
    };
    Ok(KimiResidualSite { candidates, prefix, append })
}

/// Resolve each used residual specialization and both dense/shared FFNs once.
/// W9 supplies admitted allocations and TP2 projection slices to these calls.
pub struct W8<'a> {
    residuals: Vec<(KimiResidualSite, KimiResidual<'a>)>,
    streams: Vec<KimiResidual<'a>>,
    dense: KimiFfn<'a>,
    shared: KimiFfn<'a>,
    cfg: KimiK3Config,
}
impl<'a> W8<'a> {
    pub fn load(cfg: &KimiK3Config, programs: &'a Programs<'a>, mode: cuteafd_ffi::KimiFfnMode) -> Result<Self> {
        Self::load_for_ranks(cfg, programs, mode, 2)
    }

    pub fn load_for_ranks(cfg: &KimiK3Config, programs: &'a Programs<'a>,
        mode: cuteafd_ffi::KimiFfnMode, ranks: usize) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2), "Kimi W8 physical rank count");
        ensure!(cfg.hidden == 7168 && cfg.dense_intermediate == 33792
            && cfg.moe_intermediate * cfg.shared_experts == 6144,
            "unsupported Kimi W8 hidden/dense/shared geometry");
        let mut residuals = Vec::new();
        for site in (0..cfg.layers).flat_map(|l| [MixSite::Attention(l), MixSite::Ffn(l)])
            .chain(std::iter::once(MixSite::Output)) {
            let key = residual_site(cfg, site)?;
            if !residuals.iter().any(|(existing, _)| *existing == key) {
                residuals.push((key, KimiResidual::load(programs, key)?));
            }
        }
        let streams = (2..=cfg.max_residual_blocks() + 1)
            .map(|candidates| KimiResidual::load_stream(programs, candidates)).collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(Self { residuals, streams, dense: KimiFfn::load(programs, cfg.dense_intermediate / ranks, mode)?,
            shared: KimiFfn::load(programs, cfg.moe_intermediate * cfg.shared_experts / ranks, mode)?, cfg: cfg.clone() })
    }

    pub fn has_live(&self) -> bool {
        self.residuals.iter().all(|(_, program)| program.has_live())
            && self.dense.has_live()
            && self.shared.has_live()
    }

    pub fn missing_live(&self) -> Vec<String> {
        let mut missing = Vec::new();
        for (_, program) in &self.residuals {
            if !program.has_live() {
                missing.push(program.live_name().to_owned());
            }
        }
        missing.extend(self.dense.missing_live());
        missing.extend(self.shared.missing_live());
        missing.sort();
        missing.dedup();
        missing
    }

    pub fn residual(&self, cfg: &KimiK3Config, site: MixSite, batch: KimiResidualBatch,
        stream: *mut std::ffi::c_void) -> Result<()> {
        let key = residual_site(cfg, site)?;
        let (_, program) = self.residuals.iter().find(|(existing, _)| *existing == key)
            .ok_or_else(|| anyhow::anyhow!("unresolved Kimi residual site"))?;
        program.launch(batch, stream)?;
        Ok(())
    }

    /// # Safety
    /// When `live_rows_ptr` is non-null, it must point to a readable 4-byte aligned device `u32`
    /// on the operands' CUDA device (disjoint from writable buffers) valid through replay.
    pub unsafe fn residual_live(&self, cfg: &KimiK3Config, site: MixSite, batch: KimiResidualBatch,
        live_rows_ptr: *const u32, stream: *mut std::ffi::c_void) -> Result<()> {
        let key = residual_site(cfg, site)?;
        let (_, program) = self.residuals.iter().find(|(existing, _)| *existing == key)
            .ok_or_else(|| anyhow::anyhow!("unresolved Kimi residual site"))?;
        // SAFETY: caller upholds device, alignment, non-aliasing, and replay lifetime for `live_rows_ptr`.
        unsafe { program.launch_live(batch, live_rows_ptr, stream)?; }
        Ok(())
    }

    pub fn ffn(&self, layer: usize, batch: KimiFfnBatch,
        stream: *mut std::ffi::c_void) -> Result<()> {
        let dense = self.cfg.dense.get(layer).ok_or_else(|| anyhow::anyhow!("Kimi FFN layer out of range"))?;
        if *dense { self.dense.launch(batch, stream)?; } else { self.shared.launch(batch, stream)?; }
        Ok(())
    }

    /// # Safety
    /// When `live_rows_ptr` is non-null, it must point to a readable 4-byte aligned device `u32`
    /// on the operands' CUDA device (disjoint from writable buffers) valid through replay.
    pub unsafe fn ffn_live(&self, layer: usize, batch: KimiFfnBatch,
        live_rows_ptr: *const u32, stream: *mut std::ffi::c_void) -> Result<()> {
        let dense = self.cfg.dense.get(layer).ok_or_else(|| anyhow::anyhow!("Kimi FFN layer out of range"))?;
        // SAFETY: caller upholds device, alignment, non-aliasing, and replay lifetime for `live_rows_ptr`.
        unsafe {
            if *dense { self.dense.launch_live(batch, live_rows_ptr, stream)?; }
            else { self.shared.launch_live(batch, live_rows_ptr, stream)?; }
        }
        Ok(())
    }
}

/// Explicit packed-path catalogue. Attention keeps its singleton row geometry;
/// dense K6 stages remain conservatively bounded even inside attention producers.
fn packing_inventory(core: Option<&serde_json::Value>, native: &[String])
    -> Result<Vec<(String, crate::shared::prefill_packing::ProgramRows)>> {
    use crate::shared::prefill_packing::ProgramRows::{PackedRows, SequenceLocal};
    let mut inventory = BTreeMap::new();
    let mut add = |name: String, role| -> Result<()> {
        if let Some(previous) = inventory.insert(name, role) {
            ensure!(previous == role, "Kimi packed program has conflicting row roles");
        }
        Ok(())
    };
    for name in ["kimik3_kda_commit", "kimik3_kda_commit_m128",
        "kimik3_kda_m64", "kimik3_kda_m128", "kimik3_kda_m4096",
        "kda_commit_h96", "kda_commit_h96_m128",
        "kda_fused_h96_m64", "kda_fused_h96_m128", "kda_fused_h96_m4096", "kda_output_h96"] {
        add(name.into(), SequenceLocal)?;
    }
    for capacity in [64, 128, 4096] {
        add(format!("kimik3_mla_stock_qkv_m{capacity}"), SequenceLocal)?;
    }
    for heads in [48, 96] {
        let suffix = if heads == 48 { "" } else { "_h96" };
        for capacity in [64, 128, 4096] {
            add(format!("kimik3_mla_stock_query_h{heads}_m{capacity}"), SequenceLocal)?;
            add(format!("kimik3_mla_output{suffix}_m{capacity}"), SequenceLocal)?;
            add(format!("kda_core_h{heads}_m{capacity}"), SequenceLocal)?;
            add(format!("mla_query_h{heads}_m{capacity}"), SequenceLocal)?;
            add(format!("mla_gate_output_h{heads}_m{capacity}"), SequenceLocal)?;
            for cache in ["", "_fp8"] {
                for mode in if capacity <= 128 { &["decode", "verify"][..] } else { &["extend"][..] } {
                    add(format!("kimik3_dense_mla_{mode}{suffix}{cache}_m{capacity}"), SequenceLocal)?;
                }
            }
        }
    }
    for name in ["kimik31_kda_commit", "kimik31_kda_commit_m128", "kimik31_lse_combine2", "kimik31_dsa_candidate_merge"] {
        add(name.into(), SequenceLocal)?;
    }
    for capacity in [64, 128, 4096] {
        for stem in ["kda", "index_producer"] { add(format!("kimik31_{stem}_m{capacity}"), SequenceLocal)?; }
        let mode = if capacity <= 128 { "decode" } else { "prefill" };
        for stem in ["index_topk", "scored_index_topk"] {
            add(format!("kimik31_{stem}_{mode}_m{capacity}"), SequenceLocal)?;
        }
        for heads in [48, 96] {
            let suffix = if heads == 48 { "" } else { "_h96" };
            add(format!("kimik31_mla_output{suffix}_m{capacity}"), SequenceLocal)?;
            for stem in ["mla_query", "mla_gate_output"] {
                add(format!("kimik31_{stem}_h{heads}_m{capacity}"), SequenceLocal)?;
            }
            for cache in ["", "_fp8"] {
                add(format!("kimik31_sparse_mla{suffix}{cache}_m{capacity}"), SequenceLocal)?;
            }
        }
        for cache in ["", "_fp8"] { for begin in [0, 48] {
            add(format!("kimik31_sparse_mla_partial{cache}_h{begin}_m{capacity}"), SequenceLocal)?;
        }}
    }
    for cache in ["", "_fp8"] {
        add(format!("kimik3_mla_packed_rank_norm{cache}_m4096"), SequenceLocal)?;
        add(format!("kimik31_mla_packed_rank_norm{cache}_m4096"), SequenceLocal)?;
        for stride in [576, 640] {
            add(format!("mla_rank_norm_kv{stride}{cache}_m4096"), SequenceLocal)?;
            add(format!("kimik31_mla_rank_norm_kv{stride}{cache}_m4096"), SequenceLocal)?;
        }
        add(format!("kimik31_paged_staging_gather{cache}"), SequenceLocal)?;
    }
    add("kimik31_mla_draft_output_causal_h96_m64".into(), SequenceLocal)?;
    for cache in ["", "_fp8"] {
        add(format!("kimik31_mla_draft_producer_causal_h96{cache}_m64"), SequenceLocal)?;
        add(format!("kimik31_mla_draft_attention_causal_w1024{cache}_m64"), SequenceLocal)?;
    }
    add("kimik3_lse_combine2".into(), SequenceLocal)?;
    for cache in ["", "_fp8"] {
        add(format!("kimik3_paged_staging_gather{cache}"), SequenceLocal)?;
        for head in [0, 48] { for tile in [8, 16] { for cap in [64, 128] {
            add(format!("kimik3_mla_partial{cache}_h{head}_t{tile}_m{cap}"), SequenceLocal)?;
        }}}
    }
    // The drafter consumes each member's private context after packed target work.
    add("kimik3_mla_draft_output_m64".into(), SequenceLocal)?;
    for name in ["kimik3_mla_draft_output_fp8_weights_m64",
        "kimik3_mla_draft_producer_fp8_weights_m64", "kimik3_mla_draft_producer_fp8_weights_fp8_m64",
        "kimik31_mla_draft_output_fp8_weights_causal_h96_m64",
        "kimik31_mla_draft_producer_fp8_weights_causal_h96_m64",
        "kimik31_mla_draft_producer_fp8_weights_causal_h96_fp8_m64"] {
        add(name.into(), SequenceLocal)?;
    }
    add("kimik3_mla_draft_lse_combine2".into(), SequenceLocal)?;
    for cache in ["", "_fp8"] {
        add(format!("kimik3_mla_draft_producer{cache}_m64"), SequenceLocal)?;
        for mode in ["full", "w4096"] {
            add(format!("kimik3_mla_draft_attention_{mode}{cache}_m64"), SequenceLocal)?;
            add(format!("kimik3_mla_draft_partial_{mode}{cache}_m64"), SequenceLocal)?;
        }
    }
    add("kimik3_attn_res_c1_keep_append".into(), PackedRows)?;
    for candidates in 2..=9 { add(format!("kimik3_attn_res_stream_c{candidates}"), PackedRows)?; }
    for candidates in 2..=9 {
        add(format!("kimik3_attn_res_stream_c{candidates}"), PackedRows)?;
        for prefix in ["add", "replace", "keep"] {
            add(format!("kimik3_attn_res_c{candidates}_{prefix}"), PackedRows)?;
        }
        if candidates <= 8 { add(format!("kimik3_attn_res_c{candidates}_add_append"), PackedRows)?; }
    }
    for intermediate in [3072, 6144, 16896, 33792] {
        for stem in ["situ", "ffn_gate_up", "ffn_down"] {
            add(format!("kimik3_{stem}_i{intermediate}"), PackedRows)?;
        }
        add(format!("kimik3_ffn_gate_up_i{intermediate}_comp"), PackedRows)?;
    }
    for name in ["kimik3_rmsnorm_h3584", "kimik3_rmsnorm_h7168", "kimik3_latent_down",
        "kimik3_latent_up", "kimik3_router_scores", "kimik3_expert_input_quant"] {
        add(name.into(), PackedRows)?;
    }
    if let Some(core) = core {
        for name in cuteafd_ffi::dense_trellis::declared_manifest_programs(core)? {
            add(name, PackedRows)?;
        }
    }
    for name in native { add(name.clone(), PackedRows)?; }
    Ok(inventory.into_iter().collect())
}

fn packing_inventory_with_manifest<'a>(core: Option<&serde_json::Value>, native: &[String],
    entries: impl IntoIterator<Item = (&'a str, &'a serde_json::Value)>)
    -> Result<Vec<(String, crate::shared::prefill_packing::ProgramRows)>> {
    let mut catalogue = packing_inventory(core, native)?.into_iter().collect::<BTreeMap<_, _>>();
    if core.is_some() {
        for (name, geometry) in entries {
            if let Some(role) = crate::shared::prefill_packing::shared_trellis_egress_role(name, geometry) {
                catalogue.entry(name.to_owned()).or_insert(role);
            }
        }
    }
    Ok(catalogue.into_iter().collect())
}

fn packing_program(name: &str, core: bool) -> bool {
    // Decode-only zero-waste `*_live` twins never run in packed prefill.
    if name.ends_with("_live") {
        return false;
    }
    name.starts_with("kimik3_") || name.starts_with("kimik31_") || name.starts_with("kda_fused_")
        || matches!(name, "kda_commit_h96" | "kda_commit_h96_m128" | "kda_output_h96") || core && (name.starts_with("kda_core_")
        || name.starts_with("mla_rank_norm_") || name.starts_with("mla_query_")
        || name.starts_with("mla_gate_output_") || name.starts_with("dense_trellis_k6_"))
}

/// The exports a launch's packing catalogue must classify: all but the KV programs it leaves out.
fn packing_programs<'a>(names: impl Iterator<Item = &'a str>, core: bool, formats: KvFormats)
    -> impl Iterator<Item = &'a str> {
    let excluded = formats.excluded_programs();
    names.filter(move |name| packing_program(name, core) && !excluded.contains(*name))
}

fn classify_packing_inventory<'a>(names: impl IntoIterator<Item = &'a str>,
    catalogue: &'a [(String, crate::shared::prefill_packing::ProgramRows)])
    -> Result<Vec<(&'a str, crate::shared::prefill_packing::ProgramRows)>> {
    let names = names.into_iter().collect::<std::collections::BTreeSet<_>>();
    let inventory = catalogue.iter().filter(|(name, _)| names.contains(name.as_str()))
        .map(|(name, role)| (name.as_str(), *role)).collect::<Vec<_>>();
    crate::shared::prefill_packing::validate_program_inventory(names.iter().copied(), &inventory)?;
    Ok(inventory)
}

fn coordinator_packing_cap(programs: &Programs<'_>, core: bool, rows: usize, native: &[String], formats: KvFormats)
    -> Result<usize> {
    use crate::shared::prefill_packing::{ProgramRows, TRELLIS_EGRESS_PREFIX};
    let metadata = core.then(|| programs.family_metadata("dense_trellis_k6")).transpose()?;
    let egress = programs.names().filter(|name| core && name.starts_with(TRELLIS_EGRESS_PREFIX))
        .map(|name| Ok((name, &programs.spec(name)?.geometry))).collect::<Result<Vec<_>>>()?;
    let mut catalogue = packing_inventory_with_manifest(metadata, native, egress)?;
    // Every KV program is sequence-local, whatever record it stores.
    catalogue.extend(formats.programs().into_iter().filter(|(_, record)| record.int().is_some())
        .map(|(name, _)| (name, ProgramRows::SequenceLocal)));
    let inventory = classify_packing_inventory(packing_programs(programs.names(), core, formats)
        .chain(native.iter().map(String::as_str)), &catalogue)?;
    crate::shared::prefill_packing::coordinator_row_cap(programs, inventory, rows)
}

/// Build-time and cross-family check: validate every Kimi packed-path export in
/// `manifest` (including union `dense_trellis_k6` entries when present) against
/// the runtime packing catalogue. Returns `Ok(())` when the manifest carries no
/// Kimi programs (e.g., Spark or single-family non-Kimi builds).
pub fn validate_manifest_packing_inventory(manifest: &serde_json::Value) -> Result<()> {
    let programs = manifest["programs"].as_array().context("Kimi packing check: manifest has no programs")?;
    let entries = programs.iter().map(|program| {
        Ok((program["name"].as_str().context("Kimi packing check: program without a name")?, &program["geometry"]))
    }).collect::<Result<Vec<_>>>()?;
    if !entries.iter().any(|&(name, _)| name.starts_with("kimik3_") || name.starts_with("kimik31_")) {
        return Ok(());
    }
    let dense_core = manifest["families"].get("dense_trellis_k6");
    let has_dense_programs = entries.iter().any(|&(name, _)| name.starts_with("dense_trellis_k6_"));
    ensure!(!has_dense_programs || dense_core.is_some(),
        "Kimi packing check: manifest exports dense_trellis_k6_* programs without families.dense_trellis_k6 metadata");
    let modes: &[bool] = if dense_core.is_some() { &[false, true] } else { &[false] };
    for &core in modes {
        let metadata = dense_core.filter(|_| core);
        let catalogue = packing_inventory_with_manifest(metadata, &[], entries.iter().copied())?;
        for layout in [cuteafd_core::MlaKvLayout::Fp8, cuteafd_core::MlaKvLayout::Bf16] {
            let formats = KvFormats::new(layout, DraftKv::Absent)?;
            let required = packing_programs(entries.iter().map(|&(name, _)| name), core, formats)
                .collect::<std::collections::BTreeSet<_>>();
            ensure!(!required.is_empty(), "Kimi packing check: empty required set (core={core}, layout={layout})");
            classify_packing_inventory(required.iter().copied(), &catalogue)
                .with_context(|| format!("Kimi packing inventory mismatch (core={core}, layout={layout})"))?;
        }
    }
    Ok(())
}

/// Native module handles for one coordinator device. Load on each actual rank
/// before measuring its CUDA baseline; this allocates no family tensor storage.
/// The shared layer executor, not this table, owns cross-device ordering.
pub struct NativePrograms<'a> {
    pub source_programs: &'a Programs<'a>,
    pub device: Device<'a>,
    pub w8: W8<'a>,
    pub norm: KimiRmsNorm<'a>,
    pub kda: [KimiKda<'a>; 2],
    pub commit: KimiKdaCommit<'a>,
    pub mla: [MlaPrograms<'a>; 2],
    dsa: Option<DsaPrograms<'a>>,
    pub latent: KimiLatent<'a>,
    pub router: KimiRouter<'a>,
    pub wire: KimiExpertInput<'a>,
    pub add: Bf16Add<'a>,
    pub core:Option<super::core_runtime::CorePrograms<'a>>,
    pub shared_k2: Option<super::core_runtime::SharedPmulK2Executor<'a>>,
    pub packing_cap: usize,
    graph_core: cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat,
    ranks: usize,
    decode_rows: usize,
    scratch: NativeScratch,
    wire_grid: crate::shared::launch_grid::Fp8QuantizeGrid,
}

pub const SHARED_K2_LIVE_INELIGIBLE: &str =
    "Kimi native EXLR8 v4 K2 shared-expert FFN does not yet support zero-waste live-row decode graph buckets";

fn check_shared_k2_live_eligibility(shared_k2: bool, ineligible: &mut Vec<String>) {
    if shared_k2 {
        ineligible.push(SHARED_K2_LIVE_INELIGIBLE.to_owned());
    }
}

fn ensure_shared_k2_exact_rows(live_rows_ptr: *const u32) -> Result<()> {
    ensure!(live_rows_ptr.is_null(), "{SHARED_K2_LIVE_INELIGIBLE}");
    Ok(())
}

impl NativePrograms<'_> {
    pub fn graph_core(&self) -> cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat {
        self.graph_core
    }
    pub fn decode_rows(&self) -> usize { self.decode_rows }

    /// Probes zero-waste `*d_live_rows` bucketed decode graph readiness for this rank's loaded
    /// programs, optional split core, optional Context programs, and required native C ABI.
    pub fn live_decode_requirements(
        &self,
        context: Option<&super::context::Programs<'_>>,
        max_bucket_rows: usize,
    ) -> crate::shared::decode_graph::LiveDecodeRequirements {
        let mut ineligible = Vec::new();
        let mut missing = Vec::new();
        missing.extend(self.w8.missing_live());
        missing.extend(self.kda[0].missing_live());
        for mla in &self.mla {
            missing.extend(mla.decode.missing_live());
            missing.extend(mla.verify.missing_live());
        }
        if let Some(dsa) = &self.dsa {
            missing.extend(dsa.missing_live());
        }
        if let Some(ctx) = context {
            missing.extend(ctx.missing_live());
            for sym in self.device.library.missing_live_decode_abi([cuteafd_ffi::LiveDecodeAbiSymbol::CopyRows]) {
                missing.push(sym.to_owned());
            }
        }
        if let Some(core) = &self.core {
            let (core_ineligible, core_missing, core_abi) =
                core.live_decode_requirements(self.ranks, self.decode_rows, max_bucket_rows);
            ineligible.extend(core_ineligible);
            missing.extend(core_missing);
            for sym in self.device.library.missing_live_decode_abi(core_abi) {
                missing.push(sym.to_owned());
            }
        }
        check_shared_k2_live_eligibility(self.shared_k2.is_some(), &mut ineligible);
        ineligible.sort();
        ineligible.dedup();
        missing.sort();
        missing.dedup();
        crate::shared::decode_graph::LiveDecodeRequirements::checked(ineligible, missing)
    }

    pub fn projection_thresholds(&self, max_bucket_rows: usize)
        -> Result<Vec<crate::shared::decode_graph::ProjectionThreshold>> {
        match &self.core {
            Some(core) => core.projection_thresholds(max_bucket_rows),
            None => Ok(Vec::new()),
        }
    }
}

pub struct MlaPrograms<'a> {
    pub decode: super::mla::Mla<'a>,
    pub verify: super::mla::Mla<'a>,
    pub extend: super::mla::Mla<'a>,
}

struct DsaPrograms<'a> {
    producer: [cuteafd_ffi::KimiIndexProducer<'a>; 2],
    selector: [cuteafd_ffi::KimiIndexTopK<'a>; 2],
    scored: [cuteafd_ffi::KimiIndexTopK<'a>; 2],
    // A second binding only: reuses the existing charged DSA selector scratch
    // (prefill maximum742556672B), never allocates another buffer.
    diagnostic_decode: cuteafd_ffi::KimiIndexTopK<'a>,
    partial: [[cuteafd_ffi::KimiSparseMla<'a>; 2]; 2],
    merge: cuteafd_ffi::KimiCandidateMerge<'a>,
    scratch: cuteafd_loader_kimi_k3::families::kimi_k3::allocation::DsaScratch,
    row_chunk_size: usize,
}

impl<'a> DsaPrograms<'a> {
    fn load(programs: &'a Programs<'a>, format: cuteafd_core::MlaKvLayout, decode_rows: usize) -> Result<Self> {
        use cuteafd_ffi::{KimiIndexMode, KimiIndexProducer, KimiIndexTopK, KimiSparseMla};
        let decode_cap = cuteafd_loader_kimi_k3::families::kimi_k3::decode_capacity(decode_rows);
        let pages = cuteafd_loader_kimi_k3::families::kimi_k3::COMPILED_CONTEXT.div_ceil(64);
        let producer = [KimiIndexProducer::load(programs, decode_cap)?, KimiIndexProducer::load(programs, 4096)?];
        let selector = [KimiIndexTopK::load(programs, decode_cap, pages, KimiIndexMode::Decode, false)?,
            KimiIndexTopK::load(programs, 4096, pages, KimiIndexMode::Prefill, false)?];
        let scored = [KimiIndexTopK::load(programs, decode_cap, pages, KimiIndexMode::Decode, true)?,
            KimiIndexTopK::load(programs, 4096, pages, KimiIndexMode::Prefill, true)?];
        let diagnostic_decode = KimiIndexTopK::load(programs, decode_cap, pages, KimiIndexMode::Decode, true)?;
        diagnostic_decode.bind_admitted_pages(pages)?;
        let partial = [
            [KimiSparseMla::load(programs, 96, decode_cap, format, Some(0))?,
             KimiSparseMla::load(programs, 96, decode_cap, format, Some(48))?],
            [KimiSparseMla::load(programs, 96, 4096, format, Some(0))?,
             KimiSparseMla::load(programs, 96, 4096, format, Some(48))?],
        ];
        let scratch = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::DsaScratch {
            producer: producer.iter().map(|p| p.scratch_bytes()).max().unwrap(),
            selector: selector.iter().chain(scored.iter()).map(|p| p.scratch_bytes()).max().unwrap(),
        };
        Ok(Self { producer, selector, scored, diagnostic_decode, partial, row_chunk_size: KimiSparseMla::policy_chunk_size(programs)?,
            merge: cuteafd_ffi::KimiCandidateMerge::load(programs)?, scratch })
    }

    fn missing_live(&self) -> Vec<String> {
        let mut missing = Vec::new();
        missing.extend(self.producer[0].missing_live());
        missing.extend(self.selector[0].missing_live());
        missing.extend(self.scored[0].missing_live());
        for partial in &self.partial[0] {
            missing.extend(partial.missing_live());
        }
        missing.extend(self.merge.missing_live());
        missing
    }
}

/// Reusable native temporary storage for one serialized layer lane. These are
/// validated manifest requirements, not estimated total-engine allowances.
pub use cuteafd_loader_kimi_k3::families::kimi_k3::allocation::NativeScratch;

pub fn native_manifest(programs: &Programs<'_>) -> Result<cuteafd_loader_placement::placement::inventory::ProgramsManifest> {
    let specs = programs.names().map(|name| programs.spec(name)).collect::<Result<Vec<_>>>()?;
    Ok(cuteafd_loader_placement::placement::inventory::ProgramsManifest::from_specs(specs.into_iter())?)
}

pub fn resolve_native_programs(programs: &Programs<'_>,
    inventory: &cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory, rows: usize, ranks: usize)
    -> Result<cuteafd_loader_placement::placement::planner::native_attention::NativePrograms> {
    inventory.native_programs(rows, ranks, Some(&native_manifest(programs)?))
}

impl<'a> NativePrograms<'a> {
    pub fn load(device: Device<'a>, cfg: &KimiK3Config,
        programs: &'a Programs<'a>, ffn_mode: cuteafd_ffi::KimiFfnMode, cache_format: cuteafd_core::MlaKvLayout) -> Result<Self> {
        Self::load_with_core(device, cfg, programs, ffn_mode, cache_format, &Default::default(), 4096)
    }
    pub fn load_with_core(device: Device<'a>, cfg: &KimiK3Config, programs: &'a Programs<'a>,
        ffn_mode: cuteafd_ffi::KimiFfnMode, cache_format: cuteafd_core::MlaKvLayout,
        inventory: &cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory, rows: usize) -> Result<Self> {
        Self::load_for_ranks(device, cfg, programs, ffn_mode, cache_format, inventory, rows, 2)
    }

    pub fn load_for_ranks(device: Device<'a>, cfg: &KimiK3Config, programs: &'a Programs<'a>,
        ffn_mode: cuteafd_ffi::KimiFfnMode, cache_format: cuteafd_core::MlaKvLayout,
        inventory: &cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory, rows: usize, ranks: usize) -> Result<Self> {
        let native = device.run(|| resolve_native_programs(programs, inventory, rows, ranks))?;
        Self::load_resolved(device, cfg, programs, ffn_mode, cache_format, inventory, rows, ranks, &native)
    }

    pub fn load_resolved(device: Device<'a>, cfg: &KimiK3Config, programs: &'a Programs<'a>,
        ffn_mode: cuteafd_ffi::KimiFfnMode, cache_format: cuteafd_core::MlaKvLayout,
        inventory: &cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory, rows: usize, ranks: usize,
        native: &cuteafd_loader_placement::placement::planner::native_attention::NativePrograms) -> Result<Self> {
        // No caller of this wrapper has an MLA drafter; `startup` calls `load_resolved_rows`.
        Self::load_resolved_rows(device, cfg, programs, ffn_mode, KvFormats::new(cache_format, DraftKv::Absent)?,
            inventory, rows, ranks, native, 64)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn load_resolved_rows(device: Device<'a>, cfg: &KimiK3Config, programs: &'a Programs<'a>,
        ffn_mode: cuteafd_ffi::KimiFfnMode, formats: KvFormats,
        inventory: &cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory, rows: usize, ranks: usize,
        native: &cuteafd_loader_placement::placement::planner::native_attention::NativePrograms, decode_rows: usize) -> Result<Self> {
        use cuteafd_loader_placement::placement::planner::native_attention::NativeResolution;
        ensure!(matches!(ranks, 1 | 2) && (1..=128).contains(&decode_rows), "Kimi native program physical rank/decode count");
        let decode_cap = cuteafd_loader_kimi_k3::families::kimi_k3::decode_capacity(decode_rows);
        ensure!(device.id >= 0 && std::ptr::eq(device.library, programs.library()),
            "Kimi programs and device must share their native library");
        ensure!(native.resolution == NativeResolution::Exact, "Kimi live native programs require exact manifest resolution");
        let cache_format = formats.target();
        let packing_cap = coordinator_packing_cap(programs, !inventory.projections.is_empty(), rows, &native.programs, formats)?;
        device.run(|| {
            let heads = cfg.kda_heads / ranks;
            let load_kda = if cfg.dsa.is_some() { KimiKda::load_k31 } else { KimiKda::load_heads };
            let kda = [load_kda(programs, decode_cap, true, heads)?, load_kda(programs, 4096, false, heads)?];
            let dsa = cfg.dsa.map(|_| DsaPrograms::load(programs, cache_format, decode_rows)).transpose()?;
            // Admission can select owned MLA or explicit head split. Resolve
            // both before its measured baseline, never lazily after admission.
            let load_mla = |heads| -> Result<MlaPrograms<'a>> {
                Ok(MlaPrograms {
                    decode: super::mla::Mla::load(cfg, programs, heads, decode_cap, KimiMlaMode::Decode, cache_format)?,
                    verify: super::mla::Mla::load(cfg, programs, heads, decode_cap, KimiMlaMode::Verify, cache_format)?,
                    extend: super::mla::Mla::load(cfg, programs, heads, 4096, KimiMlaMode::Extend, cache_format)?,
                })
            };
            let mla = [load_mla(48)?, load_mla(96)?];
            let scratch = NativeScratch::combine(kda.each_ref().map(|p| p.scratch_bytes()),
                mla.iter().flat_map(|p| [p.decode.scratch_bytes(), p.verify.scratch_bytes(), p.extend.scratch_bytes()])
                    .chain(dsa.iter().flat_map(|dsa| dsa.partial.iter().flatten()
                        .map(|partial| [0, partial.scratch_bytes(), 0]))))?;
            let core = super::core_runtime::CorePrograms::load_for_ranks_rows(programs, cfg, inventory, rows, cache_format, ranks, decode_rows)?;
            let shared_k2 = inventory.shared_pmul_k2
                .then(|| super::core_runtime::SharedPmulK2Executor::load(programs, ranks))
                .transpose()?;
            ensure!(core.as_ref().map_or(0, |core| core.native_scratch) as u64 == native.fp8_scratch_bytes,
                "Kimi runtime native scratch differs from exact shared manifest charge");
            Ok(Self { device, source_programs: programs, w8: W8::load_for_ranks(cfg, programs, ffn_mode, ranks)?, norm: KimiRmsNorm::load(programs, cfg.hidden)?,
                kda, commit: if cfg.dsa.is_some() { KimiKdaCommit::load_k31_rows(programs, heads, decode_cap)? }
                    else { KimiKdaCommit::load_heads_rows(programs, heads, decode_cap)? }, mla, dsa, latent: KimiLatent::load(programs)?,
                router: KimiRouter::load(programs)?, wire: KimiExpertInput::load(programs)?,
                add: device.library.bf16_add()?, core, shared_k2, packing_cap, ranks, decode_rows, scratch,
                graph_core: cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat::from_inventory(inventory),
                wire_grid: crate::shared::launch_grid::Fp8QuantizeGrid::new(device.library.sm_count()?, None)? })
        })
    }

    pub fn scratch(&self) -> NativeScratch { self.scratch }

    pub(super) fn check_config(&self, cfg: &KimiK3Config) -> Result<()> {
        ensure!(*cfg == self.w8.cfg, "Kimi native programs differ from admitted checkpoint config");
        Ok(())
    }

    pub(super) fn check_inventory(&self, cfg: &KimiK3Config) -> Result<()> {
        super::admission::check_prefix(&self.w8.cfg, cfg)
    }

    /// `rows` lane rows of units of at most `unit` rows (the programs' launch capacity).
    pub fn lane_layout(&self, cfg: &KimiK3Config, rank: usize, rows: usize, unit: usize, max_context: usize, attention_heads: usize) -> Result<LaneLayout> {
        self.check_config(cfg)?;
        ensure!(rank < self.ranks, "Kimi lane rank outside physical owners");
        ensure!(self.mla.iter().all(|p| [p.decode.max_context(), p.verify.max_context(), p.extend.max_context()]
            .into_iter().all(|capacity| max_context <= capacity)), "Kimi lane context exceeds native programs");
        let mut layout=LaneLayout { base: cuteafd_loader_kimi_k3::families::kimi_k3::allocation::NativeLaneLayout::for_ranks_with_decode_rows(
            cfg, rows, unit, max_context, self.scratch, self.ranks, self.decode_rows)?, core: None };
        if let Some(dsa) = &self.dsa {
            layout.base = layout.base.with_sparse_mla_rows(attention_heads, dsa.row_chunk_size)?.with_dsa(cfg, dsa.scratch)?
                .with_live_projection_rows(attention_heads, self.ranks)?;
        }
        if let Some(core)=&self.core {
            layout.core=core.layouts[rank].clone();
            // Split producers consume the same named scratch planes as fused
            // producers; admission retains the larger exact requirement.
            let kda=core.kda.iter().map(|p|p.scratch_bytes()).max().unwrap_or(0);
            let mla=core.mla.values().map(|p|p.scratch_bytes()).max().unwrap_or(0);
            let mut stages = cuteafd_loader_kimi_k3::families::kimi_k3::core::lane_extents_for_ranks(rows, unit,
                layout.operands["KDA scratch"],layout.operands["MLA producer scratch"],kda,mla,self.ranks)?;
            stages = core.native_inventory.split_stages(stages, unit, self.ranks, cfg.dense_intermediate);
            stages.extend(core.native_inventory.native_attention_stages(rows, self.ranks)?);
            if core.native_scratch != 0 { stages.insert("native attention FP8 scratch", core.native_scratch); }
            if self.shared_k2.is_some() {
                let inv = cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory { shared_pmul_k2: true, ..Default::default() };
                stages.extend(inv.shared_k2_stages(rows, unit, self.ranks)?);
            }
            layout.base = layout.base.with_core_stages(stages)?;
            layout.bytes()?;
        } else if self.shared_k2.is_some() {
            let inv = cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory { shared_pmul_k2: true, ..Default::default() };
            layout.base = layout.base.with_core_stages(inv.shared_k2_stages(rows, unit, self.ranks)?)?;
            layout.bytes()?;
        }
        Ok(layout)
    }
}

/// Named storage for one lane, shared by its serialized layer operations.
/// Cache/state pools, prefix marks, head I/O and peer/expert exchange are separate
/// owners; these bytes must not be used as a total-engine allowance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaneLayout {
    base: cuteafd_loader_kimi_k3::families::kimi_k3::allocation::NativeLaneLayout,
    core: Option<crate::shared::dense_trellis::ProjectionLayout>,
}

impl std::ops::Deref for LaneLayout {
    type Target = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::NativeLaneLayout;
    fn deref(&self) -> &Self::Target { &self.base }
}
impl std::ops::DerefMut for LaneLayout {
    fn deref_mut(&mut self) -> &mut Self::Target { &mut self.base }
}

impl LaneLayout {
    pub fn new(cfg: &KimiK3Config, rows: usize, unit: usize, max_context: usize,
        scratch: NativeScratch) -> Result<Self> {
        Self::for_ranks(cfg, rows, unit, max_context, scratch, 2)
    }

    pub fn for_ranks(cfg: &KimiK3Config, rows: usize, unit: usize, max_context: usize,
        scratch: NativeScratch, ranks: usize) -> Result<Self> {
        Ok(Self { base: cuteafd_loader_kimi_k3::families::kimi_k3::allocation::NativeLaneLayout::for_ranks(
            cfg, rows, unit, max_context, scratch, ranks)?, core: None })
    }

    pub fn bytes(&self) -> Result<usize> {
        let base=self.arena_bytes.checked_add(self.core.as_ref().map_or(Ok(0),|core|core.bytes())?)
            .context("Kimi K6 lane scratch total overflow")?;
        self.operands.iter().filter(|(name, _)| !self.arena_offsets.contains_key(*name))
            .try_fold(base, |sum, (_, bytes)| sum.checked_add(*bytes)
                .ok_or_else(|| anyhow::anyhow!("Kimi lane total extent overflow")))
    }

    pub fn rows(&self) -> usize { self.rows }

    pub fn max_context(&self) -> usize { self.max_context }

    pub fn shaped_owner(&self, rank: u8, lane: usize)
        -> Result<cuteafd_loader_kimi_k3::placement::families::kimi::ShapedOwner> {
        let extra_requests = self.core.as_ref().map(|core| -> Result<Vec<usize>> {
            let layout = cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout {
                extents: core.extents.clone(), rows: core.rows };
            Ok(layout.storage()?.owners.values().copied().collect())
        }).transpose()?.unwrap_or_default();
        Ok(cuteafd_loader_kimi_k3::placement::families::kimi::ShapedOwner::Lane {
            rank, lane, layout: self.base.clone(), extra_requests })
    }

    pub fn resolve_context(&mut self, context: usize) -> Result<()> {
        self.base = self.base.with_served_context(context)?;
        Ok(())
    }

    pub fn demand(&self, rank: u8, lane: usize) -> Result<Demand> {
        ensure!(rank < 2 && lane < 2, "Kimi lane rank/index outside TP2 two-lane executor");
        Ok(Demand::new(rank, Category::Workspace, format!("Kimi lane {lane} native operands"),
            u64::try_from(self.bytes()?)?, Basis::Exact))
    }

    pub(super) fn allocate<'a>(&self, device: Device<'a>) -> Result<Lane<'a>> {
        self.allocate_on(device, Rc::new(Stream::new(device)?))
    }

    pub(super) fn allocate_on<'a>(&self, device: Device<'a>, stream: Rc<Stream<'a>>) -> Result<Lane<'a>> {
        ensure!(stream.device.id == device.id && std::ptr::eq(stream.device.library, device.library),
            "Kimi admitted lane stream differs from device");
        let arena = Allocation::new(device, self.arena_bytes, Tag::workspace("kimi/lane"))?;
        let operands = self.operands.iter().filter(|(name, _)| !self.arena_offsets.contains_key(*name))
            .map(|(name, bytes)| {
                let allocation = Allocation::new(device, *bytes, Tag::workspace("kimi/lane"))?;
                ensure!(allocation.buffer.bytes == *bytes && allocation.buffer.device_id == device.id,
                    "Kimi allocated lane operand {name} differs from admitted extent/device");
                Ok((*name, allocation))
            }).collect::<Result<BTreeMap<_, _>>>()?;
        let core = self.core.as_ref().map(|layout| layout.allocate(device, Tag::workspace("kimi/lane-projection"))).transpose()?;
        let lane = Lane { stream, operands, arena: Some(arena), layout: self.clone(), window: None, metadata_bank: 0, core };
        lane.prime_attention()?;
        Ok(lane)
    }
}

/// Stream drops first and drains queued work before any operand is released,
/// including cancellation/unwind. No allocation occurs during a lane launch.
pub struct Lane<'a> {
    pub stream: std::rc::Rc<Stream<'a>>,
    operands: BTreeMap<&'static str, Allocation<'a>>,
    arena: Option<Allocation<'a>>,
    layout: LaneLayout,
    window: Option<std::ops::Range<usize>>,
    metadata_bank: usize,
    core: Option<crate::shared::dense_trellis::ProjectionScratch<'a>>,
}

impl Drop for Lane<'_> {
    fn drop(&mut self) {
        // A shared state owner also retains the stream; do not defer the drain
        // until its last reference drops while these operands are freed now.
        self.stream.drain_or_abort("Kimi lane operands");
    }
}

fn subwave_extent(name: &str, bytes: usize, capacity: usize, window: &std::ops::Range<usize>)
    -> Result<(usize, usize)> {
    ensure!(capacity > 0 && window.start < window.end && window.end <= capacity,
        "Kimi sub-wave operand {name} differs from admitted row layout");
    if cuteafd_loader_kimi_k3::families::kimi_k3::allocation::HOOK_SCRATCH.contains(&name)
        || DSA_SCRATCH.contains(&name)
        || matches!(name, "native attention FP8 scratch" | "shared k2 summed" | "shared k2 egress")
        || name == cuteafd_loader_kimi_k3::families::kimi_k3::allocation::DECODE_STEP_HEADER {
        return Ok((0, bytes));
    }
    ensure!(bytes % capacity == 0, "Kimi row plane {name} stride differs from admission");
    let stride = bytes / capacity;
    Ok((window.start * stride, window.len() * stride))
}

impl Lane<'_> {
    pub fn buffer(&self, name: &str) -> Result<cuteafd_ffi::CuteafdDeviceBuffer> {
        if let Some(&offset) = self.layout.arena_offsets.get(name) {
            let arena = self.arena.as_ref().ok_or_else(|| anyhow::anyhow!("Kimi lane arena absent"))?;
            return view(arena.buffer, offset, self.layout.operands[name]);
        }
        let buffer = self.operands.get(name).map(|allocation| allocation.buffer)
            .ok_or_else(|| anyhow::anyhow!("unknown Kimi lane operand {name}"))?;
        if ATTENTION_METADATA.contains(&name) || DSA_METADATA.contains(&name) {
            let (offset, bytes) = self.layout.metadata_extent(name, self.metadata_bank)?;
            return view(buffer, offset, bytes);
        }
        match &self.window {
            Some(window) => {
                let (offset, bytes) = subwave_extent(name, self.layout.operands[name], self.layout.rows, window)?;
                view(buffer, offset, bytes)
            }
            _ => Ok(buffer),
        }
    }

    pub fn rows(&self) -> usize {
        self.window.as_ref().map_or(self.layout.rows, |window| window.len())
    }

    fn prime_attention(&self) -> Result<()> {
        for bank in 0..self.layout.metadata_banks() {
            for name in ATTENTION_METADATA.into_iter().chain(DSA_METADATA.into_iter()
                .filter(|name| self.layout.operands.contains_key(name))) {
                let (offset, bytes) = self.layout.metadata_extent(name, bank)?;
                let buffer = view(self.operands[name].buffer, offset, bytes)?;
                self.stream.device.run(|| {
                    // SAFETY: fresh admitted destinations and pinned sources stay
                    // live through the copy; all banks are primed before capture.
                    unsafe { self.stream.device.library.copy_h2d_ordered(buffer, &vec![0; buffer.bytes], self.stream.raw) }
                })?;
            }
        }
        if self.layout.operands.contains_key(cuteafd_loader_kimi_k3::families::kimi_k3::allocation::DECODE_STEP_HEADER) {
            let header = self.buffer(cuteafd_loader_kimi_k3::families::kimi_k3::allocation::DECODE_STEP_HEADER)?;
            let mut initial = vec![0u8; header.bytes];
            let step = cuteafd_ffi::DecodeStepHeader::new(1, 1, false)?;
            initial[..step.as_bytes().len()].copy_from_slice(step.as_bytes());
            self.stream.device.run(|| {
                // SAFETY: fixed admitted decode step header and exact lane stream
                // survive all captured bucketed graphs; reserve ordered staging here.
                unsafe { self.stream.device.library.copy_h2d_ordered(header, &initial, self.stream.raw) }
            })?;
        }
        if self.layout.operands.contains_key("DSA selector scratch") {
            let scratch = self.buffer("DSA selector scratch")?;
            self.stream.device.run(|| {
                // SAFETY: the admitted selector owner is fresh and retained by
                // this lane; initialize its persistent counters before capture.
                unsafe { self.stream.device.library.cuda_zero_bytes_async(scratch, scratch.bytes, self.stream.raw) }
            })?;
        }
        self.stream.drain()
    }

    fn upload_attention(&self, metadata: &AttentionRows) -> Result<()> {
        metadata.check_layout(&self.layout)?;
        self.stream.device.run(|| {
            for (name, bytes) in metadata.uploads().into_iter().chain(metadata.dsa.iter().flat_map(DsaRows::uploads)) {
                // SAFETY: this lane retains the fixed destination and stream;
                // shared staging retains the pinned source outside capture.
                // This is an ordered copy fence, not a compute drain.
                unsafe { self.stream.device.library.copy_h2d_ordered(self.buffer(name)?, bytes, self.stream.raw)?; }
            }
            Ok(())
        })
    }
}

/// Persistent engine owner, not a per-layer guard. Retain the exact admitted
/// weights/programs until teardown drains the lane; native enqueue never waits.
/// Metadata staging outside capture uses the shared ordered-copy source fence.
/// Peer ordering and complete Spark combination belong to the shared executor.
pub struct LocalLane<'a> {
    lane: Lane<'a>,
    programs: Rc<NativePrograms<'a>>,
    cfg: KimiK3Config,
    layers: Vec<Rc<super::weights::LayerWeights<'a>>>,
    global: Rc<GlobalWeights<'a>>,
    lane_index: usize,
    rank: usize,
    kda: Rc<super::state::KdaBank<'a>>,
    mla: Rc<super::mla::CacheBank<'a>>,
    attention: Option<AttentionShape>,
    graphs: Option<super::graphs::Graphs<'a>>,
    replay_enabled: bool,
    decode_buckets_active: bool,
    active_step_header: std::cell::Cell<Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>>,
    context: Option<(Rc<super::context::ContextOwner<'a>>, Rc<super::context::Programs<'a>>)>,
    context_pages: Vec<usize>,
    context_units: Vec<Option<ContextUnit>>,
    pub(super) capture: Option<Rc<super::golden::Capture>>,
    pub(super) dsa_dump: Option<Rc<super::dsa_dump::DsaDump>>,
    pub(super) dsa_scores: Option<Rc<super::score_dump::ScoreDump>>,
    pub(super) dsa_keys: Option<Rc<super::key_dump::KeyDump>>,
    /// `CUTEAFD_DIAG_SELECTION_DUMP` (diagnostic): the shared append-only
    /// selection dump, decode rows only, logical token ids.
    pub(super) selection_dump: Option<std::sync::Arc<crate::shared::selection_dump::SelectionDump>>,
}

#[derive(Clone, Copy)]
struct ContextUnit {
    shards: [usize; 2],
    commits: usize,
    commit_limit: usize,
}

impl Drop for LocalLane<'_> {
    fn drop(&mut self) {
        self.lane.stream.drain_or_abort("Kimi persistent local lane");
        // Every consumer has drained: retire this lane's executables and drop
        // the bank's records from the shared device cache.
        if let Some(graphs) = self.graphs.as_mut() { graphs.clear(); }
        drop(self.graphs.take());
    }
}

pub(super) fn layer_attention_resident(cfg: &KimiK3Config, layer: usize, lane_index: usize,
    weights: &super::weights::LayerWeights<'_>, kda: &super::state::KdaBank<'_>,
    mla: &super::mla::CacheBank<'_>) -> Result<(bool, bool, Option<bool>)> {
    use cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention;
    Ok(match cfg.attention.get(layer) {
        Some(KimiAttention::Kda) => (
            weights.kda().is_ok() || weights.is_core("kda.output") || weights.native.contains_key("kda.output"),
            kda.layer(layer, lane_index).is_ok(),
            None,
        ),
        Some(KimiAttention::Mla) => (
            (weights.mla().is_ok() || weights.is_core("mla.output") || weights.native.contains_key("mla.output"))
                && (cfg.dsa.is_none() || weights.indexer().is_ok()),
            mla.layer(layer).is_ok(),
            cfg.dsa.is_some().then(|| weights.indexer().is_ok() && mla.index(layer).is_ok()),
        ),
        None => bail!("Kimi attention census layer outside inventory"),
    })
}

impl<'a> LocalLane<'a> {
    pub(super) fn new(lane: Lane<'a>, programs: Rc<NativePrograms<'a>>, cfg: KimiK3Config,
        layers: Vec<Rc<super::weights::LayerWeights<'a>>>, global: Rc<GlobalWeights<'a>>,
        lane_index: usize, rank: usize, kda: Rc<super::state::KdaBank<'a>>, mla: Rc<super::mla::CacheBank<'a>>) -> Result<Self> {
        ensure!(rank < programs.ranks && kda.heads() == cfg.kda_heads / programs.ranks,
            "Kimi local rank/state outside physical admission");
        let device = lane.stream.device;
        ensure!(programs.device.id == device.id && std::ptr::eq(programs.device.library, device.library),
            "Kimi local programs differ from admitted lane device");
        programs.check_inventory(&cfg)?;
        ensure!(layers.len() == cfg.layers, "Kimi local layer inventory differs from admitted prefix");
        for weights in &layers { weights.check_device(device)?; }
        global.check_device(device)?;
        kda.check_reader(lane_index, &lane.stream)?;
        mla.check_reader(lane_index, &lane.stream)?;
        let banks = lane.layout.metadata_banks();
        Ok(Self { lane, programs, cfg, layers, global, lane_index, rank, kda, mla, attention: None, graphs: None,
            replay_enabled: true, decode_buckets_active: false,
            active_step_header: std::cell::Cell::new(None),
            context: None, context_pages: vec![0; banks], context_units: vec![None; banks],
            capture: None, dsa_dump: None, dsa_scores: None, dsa_keys: None, selection_dump: None })
    }

    pub fn bind_context(&mut self, owner: Rc<super::context::ContextOwner<'a>>,
        programs: Rc<super::context::Programs<'a>>) -> Result<()> {
        ensure!(self.context.is_none() && self.graphs.is_none() && self.mla.parity() && self.lane_index == 0,
            "Kimi context binding requires admitted parity cache on the single target lane before capture");
        owner.ranks[self.rank].check_reader(self.stream())?;
        ensure!(owner.ranks[self.rank].extent() == self.max_context(), "Kimi context binding extent differs");
        if let Some(dsa) = &self.programs.dsa {
            dsa.scored[0].bind_admitted_pages(owner.ranks[self.rank].compact_width())?;
        }
        self.context = Some((owner, programs));
        Ok(())
    }

    fn layer(&self, layer: usize) -> Result<&super::weights::LayerWeights<'a>> {
        self.layers.get(layer).map(Rc::as_ref).ok_or_else(|| anyhow::anyhow!("Kimi local layer outside inventory"))
    }

    pub fn plane(&self, name: &str, rows: usize, width: usize) -> Result<CuteafdDeviceBuffer> {
        ensure!((1..=self.lane.rows()).contains(&rows), "Kimi local rows exceed admitted lane");
        view(self.lane.buffer(name)?, 0, rows * width * 2)
    }

    pub fn stream(&self) -> &Rc<Stream<'a>> { &self.lane.stream }

    /// External scheduling/staging uses only the admitted lane's actual owners.
    pub fn buffer(&self, name: &str) -> Result<CuteafdDeviceBuffer> { self.lane.buffer(name) }

    pub(super) fn rows(&self) -> usize { self.lane.rows() }
    pub(super) fn decode_rows(&self) -> usize { self.programs.decode_rows }
    fn decode_cap(&self) -> usize { cuteafd_loader_kimi_k3::families::kimi_k3::decode_capacity(self.programs.decode_rows) }
    pub fn check_context_live_ready(&self) -> Result<()> {
        if let Some((context, _)) = &self.context {
            context.exchange.check_live_ready()?;
        }
        Ok(())
    }

    pub fn set_decode_buckets_active(&mut self, active: bool) -> Result<()> {
        ensure!(self.graph_untouched(), "Kimi decode graph bucket selection after graph capture");
        if active {
            self.check_context_live_ready()?;
        }
        self.decode_buckets_active = active;
        Ok(())
    }
    pub fn decode_buckets_active(&self) -> bool { self.decode_buckets_active }
    fn active_step_header(&self) -> Option<cuteafd_ffi::DecodeStepHeaderDeviceRef> { self.active_step_header.get() }
    fn live_rows_ptr(&self) -> *const u32 {
        self.active_step_header().map_or(std::ptr::null(), cuteafd_ffi::DecodeStepHeaderDeviceRef::live_rows_ptr)
    }
    fn with_step_header<T>(&mut self, header: cuteafd_ffi::DecodeStepHeaderDeviceRef, f: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let previous = self.active_step_header.replace(Some(header));
        let result = f(self);
        self.active_step_header.set(previous);
        result
    }
    fn step_header(&self) -> Result<cuteafd_ffi::DecodeStepHeaderDeviceRef> {
        let header = self.lane.buffer(cuteafd_loader_kimi_k3::families::kimi_k3::allocation::DECODE_STEP_HEADER)?;
        cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(header)
            .context("Kimi decode step header pointer/extent invalid")
    }
    pub fn decode_bucket_for(&self, rows: usize) -> Result<Option<usize>> {
        if !self.decode_buckets_active || self.lane.window.is_some() || rows == 0 || rows > self.decode_rows() {
            return Ok(None);
        }
        let max_rows = self.decode_rows().min(self.lane.layout.unit);
        ensure!(rows <= max_rows, "Kimi decode rows {rows} exceed lane unit capacity {max_rows}");
        Ok(Some(crate::shared::decode_graph::zero_waste_row_bucket(rows, max_rows)))
    }
    fn upload_step_header(&self, live_rows: usize, bucket_rows: usize, speculative: bool) -> Result<()> {
        let header = cuteafd_ffi::DecodeStepHeader::new(live_rows, bucket_rows, speculative)?;
        let destination = self.lane.buffer(cuteafd_loader_kimi_k3::families::kimi_k3::allocation::DECODE_STEP_HEADER)?;
        self.stream().device.run(|| {
            // SAFETY: fixed admitted decode step header and retained lane stream
            // outlive all bucketed replays; ordered staging owns the host source.
            unsafe { self.stream().device.library.copy_h2d_ordered(destination, header.as_bytes(), self.stream().raw) }
        })
    }
    pub(super) fn windowed(&self) -> bool { self.lane.window.is_some() }
    pub(super) fn lane_index(&self) -> usize { self.lane_index }
    pub(super) fn config(&self) -> &KimiK3Config { &self.cfg }
    pub(super) fn max_context(&self) -> usize { self.lane.layout.max_context() }
    pub(super) fn prefix_banks(&self) -> (Rc<super::state::KdaBank<'a>>, Rc<super::mla::CacheBank<'a>>) {
        (self.kda.clone(), self.mla.clone())
    }

    pub(super) fn attention_share(&self, layer: usize) -> Result<crate::shared::placement::layers::AttentionShare> {
        Ok(self.layer(layer)?.attention)
    }

    /// Report resident operands and banks, not just the intended placement.
    pub(super) fn attention_resident(&self, layer: usize) -> Result<(bool, bool, Option<bool>)> {
        layer_attention_resident(&self.cfg, layer, self.lane_index, self.layer(layer)?, &self.kda, &self.mla)
    }

    /// Copies a completed peer/local result into a fixed admitted operand.
    /// Producers must already be ordered on this exact lane stream.
    pub(super) fn adopt(&mut self, name: &str, source: CuteafdDeviceBuffer, rows: usize, width: usize) -> Result<()> {
        let destination = self.plane(name, rows, width)?;
        ensure!(source.device_id == destination.device_id && source.bytes >= destination.bytes,
            "Kimi adopted result device or extent differs from lane");
        io_disjoint(source, destination)?;
        self.stream().device.run(|| {
            // SAFETY: the shared executor retains the source and orders its
            // producer before this lane; destination is a retained lane plane.
            unsafe { self.stream().device.library.copy_d2d_async(
                destination, source, destination.bytes, self.stream().raw) }
        })
    }

    /// Cold diagnostic window reuse on the exact owner stream. The caller must
    /// order prior consumers before resetting; this never releases state storage.
    pub fn reset_cold_state(&self) -> Result<()> {
        self.stream().device.run(|| {
            for (layer, attention) in self.cfg.attention.iter().enumerate() {
                if *attention != cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Kda { continue; }
                for buffer in self.kda.slot(layer, 0)? {
                    // SAFETY: retained slot zero belongs to this lane and all
                    // previous work is ordered before this exact stream.
                    unsafe { self.stream().device.library.cuda_zero_bytes_async(buffer, buffer.bytes, self.stream().raw)?; }
                }
            }
            Ok(())
        })
    }

    /// Outside capture: replace metadata contents, never the admitted addresses.
    /// The scheduler retains pages/slots; graph keys include the KDA sequence
    /// count because it is a launch scalar, unlike the mutable table contents.
    pub fn stage_attention(&mut self, sequences: &[SequenceRows<'_>],
        pool: &cuteafd_engine::prefix::RefPagePool) -> Result<()> {
        self.stage_attention_mode(sequences, pool, false)
    }

    pub fn stage_attention_mode(&mut self, sequences: &[SequenceRows<'_>],
        pool: &cuteafd_engine::prefix::RefPagePool, speculative: bool) -> Result<()> {
        self.attention = None;
        self.lane.metadata_bank = 0;
        self.check_page_pool(pool)?;
        let limit = self.decode_rows();
        let mut metadata = AttentionRows::new_with_limit(sequences, self.lane.layout.unit, self.kda.slots(),
            self.lane.layout.max_context, limit, pool)?;
        if self.cfg.dsa.is_some() { metadata.add_dsa_with_limit(sequences, self.kda.slots(), self.lane.layout.max_context, limit, pool)?; }
        if let Some(bucket) = self.decode_bucket_for(metadata.rows)? {
            metadata.pad_to_bucket(bucket, limit)?;
            self.upload_step_header(metadata.rows, bucket, speculative)?;
        }
        self.upload_attention(&metadata)?;
        self.attention = Some(AttentionShape { rows: metadata.rows, sequences: metadata.sequences });
        Ok(())
    }

    fn check_page_pool(&self, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<()> {
        let reserved = pool.reserved().checked_mul(if pool.is_parity() { 2 } else { 1 });
        ensure!(pool.is_parity() == self.mla.parity()
            && reserved.and_then(|n| pool.capacity().checked_add(n)) == Some(self.mla.pages()),
            "Kimi page pool differs from admitted MLA ownership/extent");
        ensure!(!pool.is_parity() || self.context.is_some(), "Kimi parity metadata needs admitted context binding");
        Ok(())
    }

    fn upload_attention(&mut self, metadata: &AttentionRows) -> Result<()> {
        self.lane.upload_attention(metadata)?;
        let bank = self.lane.metadata_bank;
        self.context_units[bank] = None;
        self.context_pages[bank] = 0;
        if metadata.context.is_some() {
            if let Some(dsa) = &metadata.dsa {
                self.context.as_ref().context("Kimi index metadata without context")?.0.ranks[self.rank]
                    .upload("DSA merged lengths", bank, &dsa.selected_lengths, self.stream())?;
            }
        }
        if let Some(metadata) = &metadata.context {
            let (context, programs) = self.context.as_ref().context("Kimi parity metadata without context")?;
            let owner = &context.ranks[self.rank];
            if let Some(decode) = metadata.decode.as_ref()
                .filter(|_| metadata.gathered.is_none() || self.programs.dsa.is_some()) {
                let mut decode = decode[self.rank].clone();
                if metadata.gathered.is_none() {
                    if let Some(bucket) = self.decode_bucket_for(decode.rows)? {
                        decode.pad_live(bucket)?;
                    } else if self.programs.dsa.is_none() {
                        decode.pad(owner.decode().bucket(decode.rows)?)?;
                    }
                }
                for (name, bytes) in decode.uploads() { owner.upload(name, bank, bytes, self.stream())?; }
                if metadata.gathered.is_none() && self.programs.dsa.is_none() {
                    ensure!(bank == 0 && self.lane.window.is_none(),
                        "Kimi dense Context splits need the fixed decode metadata bank");
                    owner.upload("active splits", bank, &decode.active_splits_bytes(programs.sms)?, self.stream())?;
                }
                self.context_pages[bank] = decode.owned_pages;
            }
            if let Some(gathered) = &metadata.gathered {
                let unit = &gathered[self.rank];
                let width = owner.compact_width();
                let mut tables = vec![0u8; 2 * width * 4];
                for rank in 0..2 {
                    for (column, page) in unit.tables[rank].iter().enumerate() {
                        let offset = (rank * width + column) * 4;
                        tables[offset..offset + 4].copy_from_slice(&page.to_le_bytes());
                    }
                }
                let commits = metadata.commit_bytes(self.rank, self.mla.format())?;
                owner.upload("gather tables", bank, &tables, self.stream())?;
                owner.upload("commit blocks", bank, &commits, self.stream())?;
                self.context_units[bank] = Some(ContextUnit { shards: unit.tables.each_ref().map(Vec::len),
                    commits: unit.commit.counts[0], commit_limit: metadata.commit_limit });
            }
        }
        Ok(())
    }

    pub fn stage_context_member(&mut self, metadata: &AttentionRows, first: usize) -> Result<()> {
        self.select_subwave(Some(first..first + metadata.rows))?;
        self.lane.metadata_bank = 0;
        self.upload_attention(metadata)?;
        self.attention = Some(AttentionShape { rows: metadata.rows, sequences: 1 });
        Ok(())
    }

    pub fn context_member_rows(metadata: &AttentionRows) -> usize { metadata.rows }

    /// Attention alone selects member row views. Residual mixing and FFNs retain
    /// the packed shape; recurrent slots and MLA page tables never cross members.
    pub fn packed_attention(&self, sequences: &[SequenceRows<'_>],
        pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Vec<AttentionRows>> {
        self.check_page_pool(pool)?;
        let limit = self.decode_rows();
        let mut members = AttentionRows::packed_with_limit(sequences, self.lane.layout.unit, self.kda.slots(), self.max_context(), limit, pool)?;
        if self.cfg.dsa.is_some() {
            for (metadata, sequence) in members.iter_mut().zip(sequences) {
                metadata.add_dsa_with_limit(std::slice::from_ref(sequence), self.kda.slots(), self.max_context(), limit, pool)?;
            }
        }
        Ok(members)
    }

    pub fn attention_packed(&mut self, layer: usize, members: &[AttentionRows]) -> Result<()> {
        let saved = self.save_context_member();
        let result = (|| {
            let mut first = 0;
            for metadata in members {
                self.select_subwave(Some(first..first + metadata.rows))?;
                self.lane.metadata_bank = 0;
                self.upload_attention(metadata)?;
                self.attention = Some(AttentionShape { rows: metadata.rows, sequences: 1 });
                if self.context.is_some() && self.cfg.attention[layer]
                    == cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Mla {
                    self.context_gathered(layer, metadata.rows)?;
                } else { self.attention_body(layer, metadata.rows, false, 1)?; }
                first += metadata.rows;
            }
            Ok(())
        })();
        self.restore_context_member(saved);
        result
    }

    /// Stage immutable metadata in a disjoint admitted bank for every unit.
    /// Repeated layers only select views; they never upload or fence the host.
    pub fn stage_attention_units(&mut self, units: &[crate::shared::prefill_pipeline::Unit],
        sequence: &SequenceRows<'_>, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<()> {
        ensure!(!units.is_empty() && units.len() <= self.lane.layout.metadata_banks(),
            "Kimi attention units exceed admitted metadata banks");
        self.check_page_pool(pool)?;
        crate::shared::prefill_pipeline::with_cleanup(self, |local| {
            for (bank, unit) in units.iter().enumerate() {
                ensure!(unit.index == bank && unit.sequence == 0 && unit.rows.start < unit.rows.end
                    && unit.rows.end <= sequence.rows, "Kimi attention unit metadata extent");
                let member = [SequenceRows { slot: sequence.slot,
                    start: sequence.start + unit.rows.start, rows: unit.rows.len(), pages: sequence.pages }];
                let limit = local.decode_rows();
                let mut metadata = AttentionRows::build_with_limit(&member,
                    local.lane.layout.unit, local.kda.slots(), local.lane.layout.max_context, limit, pool, pool.is_parity())?;
                if local.cfg.dsa.is_some() { metadata.add_dsa_with_limit(&member, local.kda.slots(), local.max_context(), limit, pool)?; }
                local.lane.metadata_bank = bank;
                local.upload_attention(&metadata)?;
            }
            Ok(())
        }, |local| { local.lane.metadata_bank = 0; local.attention = None; Ok(()) })
    }

    fn check_startup_keys(&self, keys: &[super::graphs::Key], rank: usize) -> Result<()> {
        ensure!(self.graph_untouched() && keys.iter().all(|key|
            rank == self.rank && key.lane == self.lane_index && key.rank == rank && key.rows <= self.rows()),
            "Kimi startup graph keys differ from local binding");
        Ok(())
    }

    /// Startup-only state changes run before any executable is resident.
    fn graph_untouched(&self) -> bool {
        self.graphs.as_ref().is_none_or(super::graphs::Graphs::is_empty)
    }

    fn submit_startup_graph(&mut self, key: super::graphs::Key) -> Result<()> {
        use super::graphs::Op;
        match key.op {
            Op::Ffn(layer) => { self.ffn(layer, key.rows, false)?; }
            Op::Context { layer, speculative } => {
                if self.decode_bucket_for(key.rows)?.is_some() {
                    let header = self.step_header()?;
                    self.with_step_header(header, |lane| lane.context_step(layer, key.rows, speculative))?;
                } else {
                    self.context_step(layer, key.rows, speculative)?;
                }
            }
            Op::Attention { layer, speculative } => {
                self.attention = Some(AttentionShape { rows: key.rows, sequences: 1 });
                self.attention(layer, key.rows, speculative)?;
            }
        }
        Ok(())
    }

    /// Only KDA is qualified for eager startup execution. MLA/Context still
    /// capture without eager replay; their first-use bytes are not calibrated
    /// graph residency. All KDA readers drain before the engine restores state.
    pub fn prewarm_kda_graphs(&mut self, keys: &[super::graphs::Key], rank: usize) -> Result<()> {
        self.check_startup_keys(keys, rank)?;
        let staged = self.attention.take();
        let result = (|| {
            for &key in keys {
                let super::graphs::Op::Attention { layer, .. } = key.op else { continue; };
                if self.cfg.attention.get(layer) != Some(&KimiAttention::Kda) { continue; }
                let metadata = super::state::startup_metadata_with_limit(key.rows, 1, self.kda.slots(), self.decode_rows())?;
                let stream = self.stream().clone();
                let input = self.plane("normalized", key.rows, 7168)?;
                stream.device.run(|| {
                    // SAFETY: startup is exclusive and the exact serialized
                    // compute stream retains these admitted operands.
                    unsafe { stream.device.library.cuda_zero_bytes_async(input, input.bytes, stream.raw)?; }
                    for (name, words) in ["KDA slots", "KDA first"].into_iter().zip(&metadata) {
                        let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
                        // SAFETY: ordered upload retains its source through
                        // the copy; fixed metadata destinations outlive work.
                        unsafe { stream.device.library.copy_h2d_ordered(self.lane.buffer(name)?, &bytes, stream.raw)?; }
                    }
                    Ok(())
                })?;
                // First-touch only KDA with zero normalized input. The folded
                // residual must not mutate live residual history during warm-up.
                self.attention = Some(AttentionShape { rows: key.rows, sequences: 1 });
                if self.decode_bucket_for(key.rows)?.is_some() {
                    self.upload_step_header(key.rows, key.rows, key.op.speculative())?;
                    let header = self.step_header()?;
                    self.with_step_header(header, |lane| {
                        lane.attention_body(layer, key.rows, key.op.speculative(), 1)
                    })?;
                } else {
                    self.attention_body(layer, key.rows, key.op.speculative(), 1)?;
                }
            }
            Ok(())
        })();
        self.attention = staged;
        result
    }

    pub fn restore_startup_kda(&self) -> Result<()> {
        ensure!(self.graph_untouched(), "Kimi startup state restore after graph capture");
        self.kda.zero_startup_state()
    }

    pub fn graph_core(&self) -> cuteafd_loader_kimi_k3::serving_capacity::kimi_prewarm::KimiCoreFormat {
        self.programs.graph_core()
    }

    /// Attach this lane to its device's bounded cache and prewarm the pinned
    /// geometry. Returns how many executables were captured; a refusal only
    /// leaves that geometry lazy.
    pub fn warm_graphs(&mut self, keys: &[super::graphs::Key], rank: usize,
        reserve: u64, base_bytes: u64) -> Result<usize> {
        ensure!(!self.diagnostics_active() || self.eager_context_dsa_diagnostic(),
            "CUTEAFD_KIMI_DSA_DUMP/CUTEAFD_KIMI_DSA_SCORES refuse startup CUDA graph capture");
        self.check_startup_keys(keys, rank)?;
        let stream = self.stream().clone();
        let staged = self.attention.take();
        let mut graphs = super::graphs::Graphs::new();
        let result = graphs.attach(stream.device.library, stream.device.id, self.programs.ranks, rank, reserve, self.context.is_some())
            .and_then(|()| {
                if self.eager_context_dsa_diagnostic() { return Ok(0); }
                if self.decode_buckets_active {
                    graphs.prewarm_bucketed(&stream, keys, base_bytes, |key| self.submit_startup_graph(key))
                } else {
                    graphs.prewarm(&stream, self.programs.graph_core(), self.programs.ranks, keys,
                        |key| self.submit_startup_graph(key))
                }
            });
        self.attention = staged;
        let captured = result?;
        self.graphs = Some(graphs);
        Ok(captured)
    }

    /// Capture one explicit speculative row width (FFN, resident KDA/MLA Attention,
    /// and Context) sequentially without launching, for golden wide-batch verification.
    ///
    /// In zero-waste bucketed mode, routes through the atomic all-or-nothing bucketed
    /// verifier (`prewarm_bucketed_explicit_verify`): rejects widths already marked
    /// incomplete at startup, skips cleanly when already warmed (returning the resident
    /// executable count), and rolls back + errors on any partial refusal so golden
    /// verification cannot silently run eager.
    pub fn warm_explicit_verify_graphs(&mut self, rows: usize) -> Result<usize> {
        ensure!(rows >= 2 && rows <= self.decode_rows(),
            "Kimi explicit verify graph rows {rows} outside decode capacity {}", self.decode_rows());
        let rows = self.decode_bucket_for(rows)?.unwrap_or(rows);
        let mut keys = Vec::new();
        for layer in 0..self.cfg.layers {
            keys.push(super::graphs::Key { lane: self.lane_index, rank: self.rank, rows, op: super::graphs::Op::Ffn(layer) });
            match self.cfg.attention[layer] {
                KimiAttention::Kda => keys.push(super::graphs::Key {
                    lane: self.lane_index, rank: self.rank, rows,
                    op: super::graphs::Op::Attention { layer, speculative: true },
                }),
                KimiAttention::Mla if self.context.is_some() => keys.push(super::graphs::Key {
                    lane: self.lane_index, rank: self.rank, rows,
                    op: super::graphs::Op::Context { layer, speculative: true },
                }),
                KimiAttention::Mla if self.mla.layer(layer).is_ok() => keys.push(super::graphs::Key {
                    lane: self.lane_index, rank: self.rank, rows,
                    op: super::graphs::Op::Attention { layer, speculative: true },
                }),
                KimiAttention::Mla => {}
            }
        }
        let mut graphs = self.graphs.take().context("Kimi graphs must be attached before explicit prewarm")?;
        if self.decode_buckets_active {
            if graphs.bucket_width_incomplete(rows, true) {
                self.graphs = Some(graphs);
                anyhow::bail!(
                    "Kimi bucketed explicit verify width {rows} was marked incomplete during startup; \
                     refusing partial capture or silent eager fallback"
                );
            }
            if keys.iter().all(|key| graphs.cached(key)) {
                let stream = self.stream().clone();
                let result = graphs.prewarm_bucketed_explicit_verify(&stream, rows, &keys, |_| {
                    unreachable!("all bucketed verify keys are already cached")
                });
                self.graphs = Some(graphs);
                return result;
            }
        }
        let stream = self.stream().clone();
        let upload = (|| -> Result<()> {
            if self.decode_buckets_active {
                self.upload_step_header(rows, rows, true)?;
            }
            let metadata = super::state::startup_metadata_with_limit(rows, 1, self.kda.slots(), self.decode_rows())?;
            stream.device.run(|| {
                for (name, words) in ["KDA slots", "KDA first"].into_iter().zip(&metadata) {
                    let bytes = words.iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>();
                    // SAFETY: ordered upload retains its source through the copy;
                    // fixed metadata destinations outlive work.
                    unsafe { stream.device.library.copy_h2d_ordered(self.lane.buffer(name)?, &bytes, stream.raw)?; }
                }
                Ok(())
            })
        })();
        let staged = self.attention.take();
        let result = upload.and_then(|()| {
            if self.decode_buckets_active {
                let resident = graphs.prewarm_bucketed_explicit_verify(&stream, rows, &keys, |key| self.submit_startup_graph(key))?;
                ensure!(
                    resident == keys.len(),
                    "Kimi bucketed explicit verify width {rows} left {} of {} graphs uncached",
                    keys.len().saturating_sub(resident),
                    keys.len()
                );
                Ok(resident)
            } else {
                graphs.prewarm_explicit(&stream, &keys, |key| self.submit_startup_graph(key))
            }
        });
        self.attention = staged;
        self.graphs = Some(graphs);
        result
    }

    pub fn graph_cycle(&mut self, cycle: crate::shared::decode_graph::device::Cycle) {
        if let Some(graphs) = self.graphs.as_mut() { graphs.cycle(cycle); }
    }

    pub fn graph_needs_boundary(&self) -> bool {
        self.graphs.as_ref().is_some_and(super::graphs::Graphs::needs_boundary)
    }

    pub fn graph_tick(&mut self) {
        if let Some(graphs) = self.graphs.as_mut() { graphs.tick(); }
    }

    pub fn visit_graphs(&mut self, visit: &mut crate::shared::decode_graph::device::GraphVisitor<'_>) -> Result<()> {
        if let Some(graphs) = self.graphs.as_mut() { graphs.visit(visit)?; }
        Ok(())
    }

    pub fn graph_device(&self) -> Option<i32> {
        self.graphs.as_ref().filter(|graphs| graphs.attached()).map(super::graphs::Graphs::device)
    }

    pub fn incomplete_bucket_widths(&self) -> Vec<(usize, bool)> {
        self.graphs.as_ref().map_or_else(Vec::new, |graphs| {
            graphs.incomplete_bucket_widths().iter().copied().collect()
        })
    }

    pub fn mark_bucket_width_incomplete(&mut self, rows: usize, speculative: bool) -> usize {
        self.graphs.as_mut().map_or(0, |graphs| graphs.mark_bucket_width_incomplete(rows, speculative))
    }

    pub fn commit_kda(&self, tables: &[i32]) -> Result<()> {
        ensure!(!tables.is_empty() && tables.len() % 3 == 0 && tables.len() / 3 <= self.kda.slots(),
            "Kimi accepted replay table outside admission");
        let [state, conv, replay, table] = self.kda.commit_operands(self.lane_index)?;
        let bytes = tables.iter().flat_map(|value| value.to_le_bytes()).collect::<Vec<_>>();
        let layers = self.cfg.attention.iter().filter(|kind|
            **kind == cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Kda).count();
        let stream = self.stream();
        stream.device.run(|| {
            // SAFETY: ordered copy fence, not a compute drain. The admitted table
            // and replay remain live on the exact producer/commit stream.
            unsafe { stream.device.library.copy_h2d_ordered(table, &bytes, stream.raw)?; }
            self.programs.commit.launch(tables.len() / 3, layers, self.kda.slots(),
                state, conv, replay, table, stream.raw)?;
            Ok(())
        })
    }

    /// Views partition existing persistent row operands. Phase scratch and metadata
    /// are reused only on this exact serialized stream; no allocation is added.
    pub fn select_subwave(&mut self, window: Option<std::ops::Range<usize>>) -> Result<()> {
        ensure!(window.as_ref().is_none_or(|w| w.start < w.end && w.end <= self.lane.layout.rows),
            "Kimi sub-wave outside admitted storage");
        self.lane.window = window;
        Ok(())
    }

    pub fn clear_subwave(&mut self) {
        self.lane.window = None;
        self.lane.metadata_bank = 0;
    }

    pub fn select_core_view_unit(&mut self, bank: usize, rows: usize) -> Result<()> {
        self.lane.layout.metadata_extent("KDA slots", bank)?;
        ensure!(rows > 0 && rows <= self.lane.layout.unit, "Kimi attention unit rows");
        self.lane.metadata_bank = bank;
        self.attention = Some(AttentionShape { rows, sequences: 1 });
        Ok(())
    }

    pub fn enable_replay(&mut self, enabled: bool) { self.replay_enabled = enabled; }
    pub fn graph_replays(&self) -> u64 { self.graphs.as_ref().map_or(0, |graphs| graphs.replays()) }
    /// Diagnostic A/B only, before any graph is captured.
    pub fn set_grouped_kda(&self, enabled: bool) -> Result<()> {
        ensure!(self.graph_untouched(), "Kimi grouped KDA selection after graph capture");
        if let Some(core) = &self.programs.core { core.set_grouped(enabled); }
        Ok(())
    }

    pub fn context_dsa_diagnostic(&self) -> bool {
        self.context.is_some() && self.programs.dsa.is_some()
    }

    fn eager_context_dsa_diagnostic(&self) -> bool {
        self.context_dsa_diagnostic() && self.dsa_dump.is_some()
            && self.dsa_scores.is_none() && self.dsa_keys.is_none()
    }

    /// A diagnostic readback adds host-visible host copies inside the step,
    /// so it excludes every recorded stream.
    fn diagnostics_active(&self) -> bool {
        self.dsa_dump.is_some() || self.dsa_scores.is_some() || self.dsa_keys.is_some() || self.selection_dump.is_some()
    }

    /// Run one step body through the bounded graph cache: replay a resident
    /// executable, capture and launch a miss, or run the body eagerly. The
    /// body owns the whole recorded segment, so nested sites run eagerly.
    fn graph_step(&mut self, rows: usize, op: super::graphs::Op,
        body: impl FnMut(&mut Self) -> Result<()>) -> Result<()> {
        self.graph_step_mode(rows, op, op.speculative(), body)
    }

    fn graph_step_mode(&mut self, rows: usize, op: super::graphs::Op, step_speculative: bool,
        mut body: impl FnMut(&mut Self) -> Result<()>) -> Result<()> {
        if self.eager_context_dsa_diagnostic() {
            ensure!(self.graph_untouched(), "Kimi context DSA diagnostic requires an empty eager graph bank");
            return body(self);
        }
        if !super::graphs::replay_allowed(op, self.replay_enabled, self.lane.window.is_some())? {
            return body(self);
        }
        let Some(mut graphs) = self.graphs.take() else { return body(self) };
        if self.diagnostics_active() {
            self.graphs = Some(graphs);
            bail!("CUTEAFD_KIMI_DSA_DUMP/CUTEAFD_KIMI_DSA_SCORES/CUTEAFD_KIMI_DSA_KEYS refuse CUDA graph replay");
        }
        let stream = self.stream().clone();
        let key = super::graphs::Key { lane: self.lane_index, rank: self.rank, rows, op };
        let pinned = if self.decode_buckets_active {
            rows == 1
        } else {
            super::graphs::pinned(self.programs.graph_core(), self.programs.ranks, key)
        };
        // A golden capture records its own sites inside the body; a recorded
        // stream cannot contain those reads.
        let allow_capture = self.capture.is_none() && !self.diagnostics_active();
        let result = graphs.graph(&stream, key, step_speculative, allow_capture, pinned, || body(self));
        self.graphs = Some(graphs);
        result
    }

    /// Enqueue only rank-local attention. KDA and head-split MLA return a TP2
    /// partial; whole MLA returns the owner's complete delta. The shared layer
    /// executor owns the meet/publication and recurrent-slot ordering.
    pub fn attention(&mut self, layer: usize, rows: usize, speculative: bool) -> Result<CuteafdDeviceBuffer> {
        let shape = self.attention.ok_or_else(|| anyhow::anyhow!("Kimi attention metadata not staged"))?;
        ensure!(shape.rows == rows && (!speculative || rows <= self.decode_rows()), "Kimi attention staged row shape/speculation");
        let sequences = if self.cfg.attention[layer] == cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Kda {
            shape.sequences
        } else { 1 };
        // Speculative keys replay the verify programs (replay records, verify MLA);
        // slots, pages and frontiers are device metadata staged outside capture.
        ensure!(sequences > 0 && sequences <= rows && sequences <= self.kda.slots(),
            "Kimi attention sequence geometry");
        // Sequence layout is read from stable device slots/first tables; only
        // rows and the verify program change the recorded launch sequence.
        if let Some(bucket) = self.decode_bucket_for(rows)? {
            let header = self.step_header()?;
            self.with_step_header(header, |lane| {
                lane.graph_step(bucket, super::graphs::Op::Attention { layer, speculative }, |lane| {
                    if lane.lane.window.is_none() { lane.residual_body(MixSite::Attention(layer), bucket)?; }
                    lane.attention_body(layer, bucket, speculative, sequences)
                })
            })?;
            return self.attention_result(layer, rows);
        }
        self.graph_step(rows, super::graphs::Op::Attention { layer, speculative }, |lane| {
            if lane.lane.window.is_none() { lane.residual_body(MixSite::Attention(layer), rows)?; }
            lane.attention_body(layer, rows, speculative, sequences)
        })?;
        self.attention_result(layer, rows)
    }

    /// The recorded attention segment: enqueue only, host state already staged.
    fn attention_body(&mut self, layer: usize, rows: usize, speculative: bool, sequences: usize) -> Result<()> {
        let weights = self.layer(layer)?;
        if self.native_attention(layer)? { self.attention_core(layer, rows, speculative)?; return Ok(()) }
        let output = self.plane("attention output", rows, 7168)?;
        let device = self.lane.stream.device;
        let live = self.live_rows_ptr();
        match self.programs.w8.cfg.attention.get(layer) {
            Some(cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Kda) => {
                let [state, conv_state, replay] = self.kda.layer(layer, self.lane_index)?;
                let weights = weights.kda()?;
                let wide = rows > self.decode_rows();
                let batch = cuteafd_ffi::KimiKdaBatch { rows, sequences, state_slots: self.kda.slots(),
                    speculative, input: self.plane("normalized", rows, 7168)?, state, conv_state,
                    slots: self.lane.buffer("KDA slots")?, first: self.lane.buffer("KDA first")?,
                    normalized: self.lane.buffer("KDA normalized")?, output,
                    replay: (!wide).then_some(replay), scratch: self.lane.buffer("KDA scratch")? };
                // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
                // on `self.lane.stream.device`, disjoint from writable KDA buffers.
                device.run(|| { unsafe { self.programs.kda[usize::from(wide)].launch_live(weights, batch, live, self.lane.stream.raw)?; } Ok(()) })?;
            }
            Some(cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Mla) => {
                let programs = &self.programs.mla[usize::from(weights.attention == crate::shared::placement::layers::AttentionShare::Whole)];
                let wide = rows > self.decode_rows();
                let program = if wide { &programs.extend } else if speculative { &programs.verify } else { &programs.decode };
                let weights = weights.mla()?;
                let batch = cuteafd_ffi::KimiMlaBatch { rows, requests: if !wide { rows } else { 1 },
                    page_table_width: self.lane.layout.max_context.div_ceil(64), cache_pages: self.mla.pages(),
                    active_splits: program.splits(), x: self.plane("normalized", rows, 7168)?,
                    slots: self.lane.buffer("MLA slots")?, cache: self.mla.layer(layer)?,
                    page_table: self.lane.buffer("MLA page table")?, lengths: self.lane.buffer("MLA lengths")?,
                    query_offsets: self.lane.buffer("MLA query offsets")?, query: self.lane.buffer("MLA query")?,
                    q_resid: self.lane.buffer("MLA q residual")?, attention: self.lane.buffer("MLA attention")?,
                    lse: self.lane.buffer("MLA LSE")?, output,
                    producer_scratch: self.lane.buffer("MLA producer scratch")?,
                    attention_scratch: self.lane.buffer("MLA attention scratch")?,
                    output_scratch: self.lane.buffer("MLA output scratch")? };
                device.run(|| {
                    // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
                    // on `self.lane.stream.device`, disjoint from writable MLA buffers.
                    if self.programs.dsa.is_some() {
                        unsafe { program.produce_live(layer, weights, batch, live, self.lane.stream.raw)?; }
                        self.dsa_attention(layer, batch, speculative)?;
                        unsafe { program.output_live(layer, weights, batch, live, self.lane.stream.raw) }
                    } else { unsafe { program.forward_live(layer, weights, batch, live, self.lane.stream.raw) } }
                })?;
            }
            None => bail!("Kimi attention layer outside inventory"),
        }
        Ok(())
    }

    fn context_slot(&self, layer: usize) -> Result<crate::shared::peer_split::context::SlotBuffers> {
        use cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention;
        ensure!(self.cfg.attention.get(layer) == Some(&KimiAttention::Mla), "Kimi context requires MLA");
        let ordinal = self.cfg.attention[..layer].iter().filter(|&&kind| kind == KimiAttention::Mla).count();
        let owner = &self.context.as_ref().context("Kimi context not bound")?.0;
        owner.exchange.buffers(self.rank, crate::shared::peer_split::context::slot(ordinal, self.lane_index))
    }

    fn context_batch(&self, layer: usize, rows: usize, speculative: bool) -> Result<cuteafd_ffi::KimiMlaBatch> {
        ensure!((1..=self.decode_rows()).contains(&rows), "Kimi context decode batch rows");
        let owner = &self.context.as_ref().context("Kimi context not bound")?.0.ranks[self.rank];
        let bank = self.lane.metadata_bank;
        let bucketed = !self.live_rows_ptr().is_null();
        Ok(cuteafd_ffi::KimiMlaBatch { rows, requests: rows, page_table_width: owner.compact_width(),
            cache_pages: self.mla.local_pages(), active_splits: self.mla_program(layer, rows, speculative)?.splits(),
            x: if self.programs.dsa.is_some() || bucketed { self.plane("normalized", rows, 7168)? }
                else { owner.buffer("decode input")? }, slots: owner.metadata("context slots", bank)?,
            cache: self.mla.layer(layer)?, page_table: owner.metadata("compact page tables", bank)?,
            lengths: owner.metadata("shard lengths", bank)?, query_offsets: owner.metadata("context offsets", bank)?,
            query: self.lane.buffer("MLA query")?, q_resid: self.lane.buffer("MLA q residual")?,
            attention: self.lane.buffer("MLA attention")?, lse: self.lane.buffer("MLA LSE")?,
            output: if self.programs.dsa.is_some() || bucketed || self.native_f32_attention(layer)? { self.attention_result(layer, rows)? }
                else { owner.buffer("decode output")? }, producer_scratch: self.lane.buffer("MLA producer scratch")?,
            attention_scratch: self.lane.buffer("MLA attention scratch")?, output_scratch: self.lane.buffer("MLA output scratch")? })
    }

    fn context_dsa_score(&self, layer: usize, rows: usize, speculative: bool)
        -> Result<crate::shared::peer_split::attention::Candidates> {
        let dsa = self.programs.dsa.as_ref().context("Kimi Context index programs missing")?;
        let owner = &self.context.as_ref().context("Kimi context not bound")?.0.ranks[self.rank];
        let batch = self.context_batch(layer, rows, speculative)?;
        let weights = self.layer(layer)?.indexer()?;
        let cache = self.mla.index(layer)?;
        let query = self.lane.buffer("DSA query")?;
        let head_weights = self.lane.buffer("DSA head weights")?;
        let scores = owner.buffer("DSA global scores")?;
        let indices = owner.buffer("DSA global indices")?;
        let live = self.live_rows_ptr();
        let stream = self.stream();
        stream.device.run(|| {
            // Each rank owns its logical-page-parity half of the index cache:
            // peer slots are -1, which the producer skips.
            // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
            // on `stream.device`, disjoint from writable DSA buffers.
            unsafe {
                dsa.producer[0].launch_live(weights, cuteafd_ffi::KimiIndexBatch {
                    rows, cache_pages: self.mla.local_pages(), x: batch.x, q_resid: batch.q_resid,
                    positions: self.lane.buffer("DSA positions")?,
                    slots: owner.metadata("context slots", self.lane.metadata_bank)?,
                    cos_sin: weights.norm, cache, query_fp8: query, head_weights,
                    scratch: self.lane.buffer("DSA producer scratch")?,
                }, live, stream.raw)?;
                // Both ranks score their own half; the shared merge joins the two
                // disjoint runs into the global top-k.
                let width = owner.compact_width();
                dsa.scored[0].launch_live(cuteafd_ffi::KimiIndexSelection {
                    rows, cache_pages: self.mla.local_pages(),
                    // Context graph replay must not freeze the first request's live page count.
                    // Device shard lengths mask the admitted compact table on every step.
                    table_width: width, table_stride: width,
                    page_stride: 2, page_offset: self.rank,
                    query_fp8: query, head_weights, cache,
                    table: owner.metadata("compact page tables", self.lane.metadata_bank)?,
                    lengths: owner.metadata("shard lengths", self.lane.metadata_bank)?, indices, scores,
                    scratch: self.lane.buffer("DSA selector scratch")?,
                }, live, stream.raw)?;
            }
            Ok(())
        })?;
        Ok(crate::shared::peer_split::attention::Candidates { scores: scores.ptr, indices: indices.ptr })
    }

    fn context_dsa_produce_gathered(&self, layer: usize, batch: cuteafd_ffi::KimiMlaBatch) -> Result<()> {
        let dsa = self.programs.dsa.as_ref().context("Kimi gathered index programs missing")?;
        let owner = &self.context.as_ref().context("Kimi context not bound")?.0.ranks[self.rank];
        let weights = self.layer(layer)?.indexer()?;
        let stream = self.stream();
        stream.device.run(|| Ok(dsa.producer[usize::from(batch.rows > self.decode_rows())].launch(weights, cuteafd_ffi::KimiIndexBatch {
            rows: batch.rows, cache_pages: self.mla.local_pages(), x: batch.x, q_resid: batch.q_resid,
            positions: self.lane.buffer("DSA positions")?, slots: owner.metadata("context slots", self.lane.metadata_bank)?,
            cos_sin: weights.norm, cache: self.mla.index(layer)?, query_fp8: self.lane.buffer("DSA query")?,
            head_weights: self.lane.buffer("DSA head weights")?, scratch: self.lane.buffer("DSA producer scratch")?,
        }, stream.raw)?))
    }

    pub fn save_context_member(&self) -> ContextMemberView {
        ContextMemberView { window: self.lane.window.clone(), bank: self.lane.metadata_bank,
            attention: self.attention }
    }

    pub fn restore_context_member(&mut self, saved: ContextMemberView) {
        saved.restore(&mut self.lane.window, &mut self.lane.metadata_bank, &mut self.attention);
    }

    pub fn context_gathered_dsa(&self) -> bool {
        self.programs.dsa.is_some() && self.context_units[self.lane.metadata_bank].is_some()
    }

    /// The pair queues both ranks' publishes before either merge/ack wait.
    pub fn context_dsa_chunk(&self, layer: usize, first: usize, rows: usize, merge: bool) -> Result<()> {
        let dsa = self.programs.dsa.as_ref().context("Kimi gathered index programs missing")?;
        let (context, _) = self.context.as_ref().context("Kimi context not bound")?;
        let owner = &context.ranks[self.rank];
        let bank = self.lane.metadata_bank;
        let stream = self.stream();
        let width = owner.compact_width();
        let ordinal = self.cfg.attention[..layer].iter().filter(|&&kind| kind == KimiAttention::Mla).count();
        let slot = crate::shared::peer_split::context::slot(ordinal, self.lane_index);
        let table = view(owner.metadata("compact page tables", bank)?, first * width * 4, rows * width * 4)?;
        stream.device.run(|| {
            if !merge {
                let scores = view(owner.buffer("DSA global scores")?, first * 2048 * 4, rows * 2048 * 4)?;
                let indices = view(owner.buffer("DSA global indices")?, first * 2048 * 4, rows * 2048 * 4)?;
                dsa.scored[0].launch(cuteafd_ffi::KimiIndexSelection {
                    rows, cache_pages: self.mla.local_pages(), table_width: self.context_pages[bank].max(1), table_stride: width,
                    page_stride: 2, page_offset: self.rank,
                    query_fp8: view(self.lane.buffer("DSA query")?, first * 4096, rows * 4096)?,
                    head_weights: view(self.lane.buffer("DSA head weights")?, first * 32 * 4, rows * 32 * 4)?,
                    cache: self.mla.index(layer)?, table,
                    lengths: view(owner.metadata("shard lengths", bank)?, first * 4, rows * 4)?, indices, scores,
                    scratch: self.lane.buffer("DSA selector scratch")?,
                }, stream.raw)?;
                return context.exchange.push_candidates(self.rank, slot, scores.ptr, indices.ptr, rows);
            }
            let (scores, indices) = context.exchange.wait_candidates(self.rank, slot)?;
            let receive = |ptr| CuteafdDeviceBuffer { ptr, bytes: rows * 4096 * 4,
                device_id: stream.device.id, flags: 0 };
            dsa.merge.launch(cuteafd_ffi::KimiCandidateBatch {
                rows, table_stride: width, rank: self.rank, scores: receive(scores), indices: receive(indices),
                output_scores: view(owner.buffer("DSA merged scores")?, first * 2048 * 4, rows * 2048 * 4)?,
                output_indices: view(owner.buffer("DSA merged indices")?, first * 2048 * 4, rows * 2048 * 4)?,
                table, local_slots: owner.buffer("DSA local slots")?, local_lengths: owner.buffer("DSA local lengths")?,
            }, stream.raw)?;
            // Candidate receive storage has no consumed credit. A post-merge
            // query acknowledgement protects the next chunk from overwrite.
            context.exchange.push_query_width(self.rank, slot, self.lane.buffer("DSA query")?.ptr, 16, 1, 16)?;
            context.exchange.wait_query(self.rank, slot)?;
            Ok(())
        })
    }

    pub fn context_dsa_dump(&self, layer: usize, rows: usize) -> Result<()> {
        #[cfg(test)]
        if self.rank == 0 && self.context_dsa_diagnostic()
            && super::context::multirow_oracle::recording() {
            let owner = &self.context.as_ref().context("Kimi oracle needs Context")?.0.ranks[0];
            super::context::multirow_oracle::record(self.stream(), layer, rows,
                owner.buffer("DSA merged indices")?, owner.buffer("DSA merged scores")?)?;
        }
        let Some(dump) = self.dsa_dump.as_deref().filter(|_| self.rank == 0 && self.programs.dsa.is_some()) else {
            return Ok(());
        };
        let owner = &self.context.as_ref().context("Kimi context dump without owner")?.0.ranks[self.rank];
        let lengths = if self.context_units[self.lane.metadata_bank].is_some() {
            owner.metadata("DSA merged lengths", self.lane.metadata_bank)?
        } else { self.lane.buffer("DSA selected lengths")? };
        super::dsa_dump::record_selected(Some(dump), self.rank, self.stream(), layer, rows, || {
            Ok((self.lane.buffer("DSA positions")?, lengths, owner.buffer("DSA merged indices")?))
        })
    }

    fn context_dsa_merge(&self, rows: usize, scores: *mut std::ffi::c_void,
        indices: *mut std::ffi::c_void) -> Result<()> {
        let dsa = self.programs.dsa.as_ref().context("Kimi MLA has no indexer candidates")?;
        let owner = &self.context.as_ref().context("Kimi context not bound")?.0.ranks[self.rank];
        let live = self.live_rows_ptr();
        let stream = self.stream();
        let buffer = |ptr| CuteafdDeviceBuffer { ptr, bytes: rows * 4096 * 4,
            device_id: stream.device.id, flags: 0 };
        // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
        // on `stream.device`, disjoint from writable candidate-merge buffers.
        stream.device.run(|| Ok(unsafe { dsa.merge.launch_live(cuteafd_ffi::KimiCandidateBatch {
            rows, table_stride: owner.compact_width(), rank: self.rank,
            scores: buffer(scores), indices: buffer(indices),
            output_scores: owner.buffer("DSA merged scores")?, output_indices: owner.buffer("DSA merged indices")?,
            table: owner.metadata("compact page tables", self.lane.metadata_bank)?,
            local_slots: owner.buffer("DSA local slots")?, local_lengths: owner.buffer("DSA local lengths")?,
        }, live, stream.raw)? }))
    }

    fn context_partial(&self, layer: usize, rows: usize, speculative: bool, heads_rank: usize) -> Result<()> {
        ensure!(heads_rank < 2, "Kimi context partial head rank");
        let batch = self.context_batch(layer, rows, speculative)?;
        let (context, programs) = self.context.as_ref().context("Kimi context not bound")?;
        let owner = &context.ranks[self.rank];
        let slot = self.context_slot(layer)?;
        let live = self.live_rows_ptr();
        let stream = self.stream();
        let partial = owner.partial(heads_rank != self.rank, rows)?;
        let buffer = |ptr, bytes| CuteafdDeviceBuffer { ptr, bytes, device_id: stream.device.id, flags: 0 };
        if let Some(dsa) = &self.programs.dsa {
            // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
            // on `stream.device`, disjoint from writable partial outputs/scratch.
            return stream.device.run(|| Ok(unsafe { dsa.partial[0][heads_rank].launch_live(cuteafd_ffi::KimiSparseBatch {
                rows, cache_tokens: self.mla.local_pages() * 64,
                query: buffer(slot.query, rows * 96 * 576 * 2), cache: batch.cache,
                indices: owner.buffer("DSA local slots")?, lengths: owner.buffer("DSA local lengths")?,
                query_offsets: self.lane.buffer("DSA query offsets")?,
                output: buffer(partial.values, rows * 48 * 512 * 2), lse: buffer(partial.lse, rows * 48 * 4),
                scratch: owner.buffer("partial scratch")?,
            }, live, stream.raw)? }));
        }
        // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
        // on `stream.device`, disjoint from writable partial outputs/scratch.
        stream.device.run(|| Ok(unsafe { programs.partial(rows, heads_rank)?.launch_live(cuteafd_ffi::KimiMlaPartialBatch {
            rows, active_splits: owner.metadata("active splits", self.lane.metadata_bank)?,
            cache_pages: batch.cache_pages, page_table_width: batch.page_table_width,
            query: buffer(slot.query, rows * 96 * 576 * 2), cache: batch.cache,
            page_table: batch.page_table, lengths: batch.lengths, query_offsets: batch.query_offsets,
            attention: buffer(partial.values, rows * 48 * 512 * 2), lse: buffer(partial.lse, rows * 48 * 4),
            scratch: owner.buffer("partial scratch")? }, live, stream.raw)? }))
    }

    fn context_combine(&self, layer: usize, rows: usize, speculative: bool) -> Result<()> {
        let batch = self.context_batch(layer, rows, speculative)?;
        let (context, programs) = self.context.as_ref().context("Kimi context not bound")?;
        let slot = self.context_slot(layer)?;
        let own = context.ranks[self.rank].partial(false, rows)?;
        let received = crate::shared::peer_split::attention::Partial { values: slot.partial, lse: slot.lse };
        let [first, second] = crate::shared::peer_split::context::combine_order(self.rank, own, received);
        let live = self.live_rows_ptr();
        let stream = self.stream();
        stream.device.run(|| {
            if !live.is_null() {
                ensure!(live as usize % 4 == 0, "Kimi context combine unaligned live_rows_ptr");
                let combine = programs.combine_live.as_ref().context("Kimi context combine *_live program missing")?;
                let spec = combine.spec();
                ensure!(
                    rows <= usize::try_from(spec.capacity_rows).unwrap_or(0) && spec.scratch.is_empty(),
                    "Kimi context combine live export {} cannot execute {rows} rows without scratch (capacity_rows={}, scratch={:?})",
                    spec.name, spec.capacity_rows, spec.scratch
                );
                // SAFETY: startup validated the live no-sink h48 ABI, capacity, zero scratch, and aligned live_rows_ptr;
                // fixed owners retain both partials and output through this exact stream.
                unsafe { combine.launch(&[first.values, first.lse, second.values, second.lse,
                    batch.attention.ptr, batch.attention.ptr, live.cast_mut().cast()],
                    &[cuteafd_ffi::programs::Scalar::I32(rows as i32)], stream.raw) }
            } else {
                // SAFETY: startup validated the no-sink h48 ABI. Fixed owners
                // retain both partials and output through this exact stream.
                unsafe { programs.combine.launch(&[first.values, first.lse, second.values, second.lse,
                    batch.attention.ptr, batch.attention.ptr], &[cuteafd_ffi::programs::Scalar::I32(rows as i32)], stream.raw) }
            }
        })?;
        self.mla_output(layer, batch)
    }

    /// Enqueue the shared protocol, including its device-side exchange flags.
    /// Startup records these same commands; a replay miss submits them eagerly.
    fn context_step(&mut self, layer: usize, rows: usize, speculative: bool) -> Result<()> {
        use crate::shared::peer_split::attention::{Candidates, ContextKernels, Partial, Query};
        let context = self.context.as_ref().context("Kimi context not bound")?.0.clone();
        struct Bindings<'b, 'a> { local: &'b mut LocalLane<'a>, layer: usize, rows: usize, speculative: bool }
        impl ContextKernels for Bindings<'_, '_> {
            fn produce(&mut self) -> Result<Query> {
                let batch = self.local.context_batch(self.layer, self.rows, self.speculative)?;
                self.local.mla_produce(self.layer, batch)?;
                Ok(Query { values: self.local.lane.buffer("MLA query")?.ptr, row_pitch: 48 * 576 * 2, width: None })
            }
            fn score(&mut self) -> Result<Option<Candidates>> {
                if self.local.programs.dsa.is_none() { return Ok(None); }
                self.local.context_dsa_score(self.layer, self.rows, self.speculative).map(Some)
            }
            fn merge(&mut self, scores: *mut std::ffi::c_void, indices: *mut std::ffi::c_void) -> Result<()> {
                self.local.context_dsa_merge(self.rows, scores, indices)
            }
            fn partial(&mut self, query: *mut std::ffi::c_void, heads_rank: usize) -> Result<Partial> {
                ensure!(query == self.local.context_slot(self.layer)?.query, "Kimi context query pointer changed");
                self.local.context_partial(self.layer, self.rows, self.speculative, heads_rank)?;
                self.local.context.as_ref().unwrap().0.ranks[self.local.rank].partial(heads_rank != self.local.rank, self.rows)
            }
            fn combine(&mut self, partials: [Partial; 2]) -> Result<()> {
                let slot = self.local.context_slot(self.layer)?;
                let own = self.local.context.as_ref().unwrap().0.ranks[self.local.rank].partial(false, self.rows)?;
                let expected = crate::shared::peer_split::context::combine_order(self.local.rank, own,
                    Partial { values: slot.partial, lse: slot.lse });
                ensure!(partials.iter().zip(expected).all(|(a, b)| a.values == b.values && a.lse == b.lse),
                    "Kimi context fixed combine operands changed");
                self.local.context_combine(self.layer, self.rows, self.speculative)
            }
        }
        let rank = self.rank;
        let lane = self.lane_index;
        let ordinal = self.cfg.attention[..layer].iter().filter(|&&kind|
            kind == cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Mla).count();
        let live = self.live_rows_ptr();
        if !live.is_null() {
            // SAFETY: `live` is the lane's admitted persistent `DECODE_STEP_HEADER` on this
            // rank's device, initialized/updated strictly ordered before this step and disjoint
            // from ContextExchange destinations through completion and every CUDA graph replay.
            unsafe {
                crate::shared::peer_split::attention::context_decode_live(
                    &context.exchange, rank, ordinal, lane, rows, Some(live),
                    &mut Bindings { local: self, layer, rows, speculative },
                )
            }
        } else {
            crate::shared::peer_split::attention::context_decode(&context.exchange, rank, ordinal, lane, rows,
                &mut Bindings { local: self, layer, rows, speculative })
        }
    }

    pub fn context_decode(&mut self, layer: usize, rows: usize, speculative: bool) -> Result<()> {
        ensure!(self.lane.window.is_none() && self.lane.metadata_bank == 0,
            "Kimi context decode needs its fixed metadata bank");
        ensure!(self.graphs.is_some(), "Kimi context decode requires the graph cache");
        if let Some(bucket) = self.decode_bucket_for(rows)? {
            let header = self.step_header()?;
            return self.with_step_header(header, |lane| {
                lane.graph_step(bucket, super::graphs::Op::Context { layer, speculative },
                    |lane| lane.context_step(layer, bucket, speculative))
            });
        }
        if self.programs.dsa.is_some() {
            // Every DSA row is live. Startup and replay bind the same persistent
            // lane input and output. Selected partials use fixed native splits.
            return self.graph_step(rows, super::graphs::Op::Context { layer, speculative },
                |lane| lane.context_step(layer, rows, speculative));
        }
        let context = self.context.as_ref().context("Kimi context not bound")?.0.clone();
        let bucket = context.ranks[self.rank].decode().dispatch_rows(rows, speculative)?;
        let input = context.ranks[self.rank].buffer("decode input")?;
        let source = self.plane("normalized", rows, 7168)?;
        let stream = self.stream().clone();
        stream.device.run(|| {
            // SAFETY: fixed decode storage does not alias live normalized rows;
            // zeroing masks padded projections without touching KDA state.
            unsafe {
                stream.device.library.cuda_zero_bytes_async(input, input.bytes, stream.raw)?;
                stream.device.library.copy_d2d_async(input, source, rows * 7168 * 2, stream.raw)
            }
        })?;
        self.graph_step(bucket, super::graphs::Op::Context { layer, speculative },
            |lane| lane.context_step(layer, bucket, speculative))?;
        // Both replay and eager submission write the persistent F32 lane plane.
        if self.native_f32_attention(layer)? { return Ok(()); }
        let rank = self.rank;
        let output = context.ranks[rank].buffer("decode output")?;
        let destination = self.attention_result(layer, rows)?;
        stream.device.run(|| {
            // SAFETY: only live rows leave padded context storage. The fixed
            // output and retained lane destination are disjoint and stream-ordered.
            unsafe { stream.device.library.copy_d2d_async(destination, output, rows * 7168 * 2, stream.raw) }
        })
    }

    pub fn context_attention(&mut self, layer: usize, rows: usize, speculative: bool) -> Result<()> {
        if self.context_units[self.lane.metadata_bank].is_some() {
            ensure!(!speculative, "Kimi speculative context must use exact decode graphs");
            self.context_gathered(layer, rows)
        } else { self.context_decode(layer, rows, speculative) }
    }

    fn context_gathered(&self, layer: usize, rows: usize) -> Result<()> {
        ensure!(self.programs.dsa.is_none(), "Kimi gathered DSA must submit both ranks per chunk");
        self.context_gathered_stage(layer, rows, None)
    }

    pub fn context_gathered_stage(&self, layer: usize, rows: usize, prepare: Option<bool>) -> Result<()> {
        use crate::shared::peer_split::context::{gathered_prefill_with, GatheredKernels};
        let unit = self.context_units[self.lane.metadata_bank].context("Kimi gathered metadata not staged")?;
        let (context, programs) = self.context.as_ref().context("Kimi context not bound")?;
        let owner = &context.ranks[self.rank];
        let ordinal = self.cfg.attention[..layer].iter().filter(|&&kind|
            kind == cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Mla).count();
        let staging = owner.staging(ordinal % 2)?;
        let attention = &self.programs.mla[0].extend;
        let batch = cuteafd_ffi::KimiMlaBatch { rows, requests: 1,
            page_table_width: self.max_context().div_ceil(64), cache_pages: self.max_context().div_ceil(64),
            active_splits: attention.splits(), x: self.plane("normalized", rows, 7168)?,
            slots: self.lane.buffer("MLA slots")?, cache: staging, page_table: self.lane.buffer("MLA page table")?,
            lengths: self.lane.buffer("MLA lengths")?, query_offsets: self.lane.buffer("MLA query offsets")?,
            query: self.lane.buffer("MLA query")?, q_resid: self.lane.buffer("MLA q residual")?,
            attention: self.lane.buffer("MLA attention")?, lse: self.lane.buffer("MLA LSE")?,
            output: self.attention_result(layer, rows)?, producer_scratch: self.lane.buffer("MLA producer scratch")?,
            attention_scratch: self.lane.buffer("MLA attention scratch")?, output_scratch: self.lane.buffer("MLA output scratch")? };
        struct Bindings<'b, 'a> {
            local: &'b LocalLane<'a>, context: &'b super::context::ContextOwner<'a>,
            programs: &'b super::context::Programs<'a>, unit: ContextUnit, layer: usize,
            batch: cuteafd_ffi::KimiMlaBatch,
        }
        impl GatheredKernels for Bindings<'_, '_> {
            fn gather(&mut self, rank: usize) -> Result<()> {
                let pages = self.unit.shards[rank];
                if pages == 0 { return Ok(()); }
                let owner = &self.context.ranks[self.local.rank];
                let table = view(owner.metadata("gather tables", self.local.lane.metadata_bank)?,
                    rank * owner.compact_width() * 4, pages * 4)?;
                let pool = self.context.cache(rank, self.layer)?;
                let stream = self.local.stream();
                let gather = self.programs.gather.as_ref().context("Kimi DSA context requires selected-token prefill")?;
                stream.device.run(|| {
                    // SAFETY: both banks and the exact remote reader streams are
                    // retained by ContextOwner; prior owner commits were joined.
                    unsafe { gather.launch(&[pool.ptr, table.ptr, self.batch.cache.ptr],
                        &[cuteafd_ffi::programs::Scalar::I32((pages * 64) as i32),
                            cuteafd_ffi::programs::Scalar::I32(2), cuteafd_ffi::programs::Scalar::I32(rank as i32)], stream.raw) }
                })
            }
            fn produce(&mut self) -> Result<()> {
                self.local.mla_produce(self.layer, self.batch)?;
                if self.local.programs.dsa.is_some() { self.local.context_dsa_produce_gathered(self.layer, self.batch)?; }
                Ok(())
            }
            fn attention(&mut self) -> Result<()> {
                // Private capture runs only in an explicitly armed unit test,
                // after both producer/DSA merge phases, before scratch reuse.
                #[cfg(test)]
                if super::bms::capture::armed(self.layer, self.local.rank, self.batch.rows)? {
                    use crate::shared::placement::layers::AttentionShare;
                    let local = self.local;
                    let weights = local.layer(self.layer)?;
                    // ContextSplit retains two contiguous 48-head projection/UK shards,
                    // not two full-head owners. Bind the actual admitted rank-local shape.
                    let split = local.native_attention(self.layer)?;
                    let q_b_shape = if let Some(q_b) = weights.native.get("mla.q_b") {
                        ensure!(q_b.layout.rank==local.rank && q_b.layout.ranks==2
                            && q_b.layout.split==cuteafd_loader_placement::formats::trellis_core::CoreSplit::Output,
                            "Kimi capture native q_b shard identity");
                        q_b.layout.shape
                    } else if split {
                        let q_b=weights.core("mla.q_b")?;
                        ensure!(q_b.side==cuteafd_loader_io::formats::dense_trellis::TrellisSide::Output,
                            "Kimi capture K6 q_b output share");
                        q_b.shape
                    } else {
                        [weights.buffer("mla.q_b")?.bytes / (1536 * 2), 1536]
                    };
                    ensure!(local.mla.parity() && local.mla.format() == cuteafd_core::MlaKvLayout::Fp8
                        && weights.attention == AttentionShare::Split && self.batch.requests == 1
                        && local.cfg.heads == 96 && local.rank < 2
                        && q_b_shape == [48 * 192, 1536]
                        && weights.buffer("mla.uk")?.bytes == 48 * 512 * 128 * 2
                        && (split || weights.buffer("mla.q_b")?.bytes == 48 * 192 * 1536 * 2),
                        "Kimi private capture requires exact H48 FP8 Context gathered rank: rank={} parity={} format={:?} attention={:?} requests={} q_b_shape={q_b_shape:?}",
                        local.rank, local.mla.parity(), local.mla.format(), weights.attention, self.batch.requests);
                    let (packed, route, kv_stride) = if split {
                        // The pinned split RankPack emits the exact first
                        // rows*2112 BF16 bytes in this scratch; query and DSA
                        // own different scratch. No host projection or QDQ.
                        let stride = if let Some(kv) = weights.native.get("mla.kv_a") {
                            kv.layout.shape[0]
                        } else { weights.core("mla.kv_a")?.shape[0] };
                        (local.lane.buffer(if local.lane.layout.operands.contains_key("K6 MLA scratch") {
                            "K6 MLA scratch" } else { "MLA producer scratch" })?, "split-k6", stride)
                    } else {
                        // Stock qkv occupies scratch start, query uses the
                        // aligned following q_b region; preserve exact bytes.
                        (self.batch.producer_scratch, "stock-bf16", 576)
                    };
                    let selection = if local.programs.dsa.is_some() {
                        let owner = &self.context.ranks[local.rank];
                        Some((owner.buffer("DSA merged indices")?,
                            owner.metadata("DSA merged lengths", local.lane.metadata_bank)?))
                    } else { None };
                    super::bms::capture::record(local.stream(), local.rank, self.batch.rows,
                        super::bms::capture::Operands {
                            packed, q_norm: weights.buffer("mla.q_norm")?, kv_norm: weights.buffer("mla.kv_norm")?,
                            query: self.batch.query, q_resid: self.batch.q_resid, slots: self.batch.slots,
                            selection, route, kv_stride,
                            query_head_start: local.rank * 48, query_heads: 48,
                        })?;
                }
                if self.local.programs.dsa.is_some() {
                    let owner = &self.context.ranks[self.local.rank];
                    let stream = self.local.stream();
                    return stream.device.run(|| self.local.programs.mla[0].extend.selected(self.layer,
                        cuteafd_ffi::KimiSparseBatch {
                            rows: self.batch.rows, cache_tokens: self.batch.cache_pages * 64,
                            query: self.batch.query, cache: self.batch.cache, indices: owner.buffer("DSA merged indices")?,
                            lengths: owner.metadata("DSA merged lengths", self.local.lane.metadata_bank)?,
                            query_offsets: self.local.lane.buffer("DSA query offsets")?, output: self.batch.attention,
                            lse: self.batch.lse, scratch: self.batch.attention_scratch,
                        }, stream.raw));
                }
                let stream = self.local.stream();
                stream.device.run(|| self.local.programs.mla[0].extend.attention(self.layer, self.batch, stream.raw))
            }
            fn commit(&mut self) -> Result<()> {
                let count = self.unit.commits;
                if count == 0 { return Ok(()); }
                let blocks = self.context.ranks[self.local.rank]
                    .metadata("commit blocks", self.local.lane.metadata_bank)?;
                let list = |part: usize| -> Result<_> {
                    Ok(view(blocks, part * self.unit.commit_limit * 8, count * 8)?.ptr.cast_const())
                };
                let pool = self.context.cache(self.local.rank, self.layer)?;
                let stream = self.local.stream();
                stream.device.run(|| {
                    // SAFETY: shared GatheredPrefill validated owner-only new-row
                    // blocks; admitted lists, staging and cache survive this stream.
                    unsafe { stream.device.library.cuda_kv_cache_write_blocks_async(self.batch.cache.ptr, pool.ptr,
                        list(0)?, list(1)?, list(2)?, count, stream.raw) }
                })
            }
            fn output(&mut self) -> Result<()> { self.local.mla_output(self.layer, self.batch) }
        }
        let mut binding = Bindings { local: self, context, programs, unit, layer, batch };
        match prepare {
            Some(true) => { for rank in 0..2 { binding.gather(rank)?; } binding.produce() }
            Some(false) => { binding.attention()?; binding.commit()?; binding.output() }
            None => gathered_prefill_with(&mut binding),
        }
    }

    /// Diagnostic: a decode step's selected physical token slots, read back
    /// with the row positions, causal lengths and page table the selector
    /// used, as logical token ids (shared `CUTEAFD_DIAG_SELECTION_DUMP`). The
    /// drain and copies live in `shared::selection_dump::read_paged`; unset
    /// returns before touching the stream.
    fn dump_selection(&self, layer: usize, rows: usize, indices: CuteafdDeviceBuffer, table_width: usize) -> Result<()> {
        let Some(selection) = self.selection_dump.as_deref() else { return Ok(()) };
        crate::shared::selection_dump::read_paged(selection, self.stream(), layer, rows, 2048, table_width, 64,
            crate::shared::selection_dump::PagedBuffers { positions: self.lane.buffer("DSA positions")?,
                lengths: self.lane.buffer("DSA selected lengths")?, frontiers: self.lane.buffer("DSA lengths")?,
                table: self.lane.buffer("DSA page table")?, slots: indices })
    }

    fn mla_program(&self, layer: usize, rows: usize, speculative: bool) -> Result<&super::mla::Mla<'a>> {
        let programs = &self.programs.mla[usize::from(self.layer(layer)?.attention
            == crate::shared::placement::layers::AttentionShare::Whole)];
        Ok(if rows > self.decode_rows() { &programs.extend } else if speculative { &programs.verify } else { &programs.decode })
    }

    fn mla_produce(&self, layer: usize, batch: cuteafd_ffi::KimiMlaBatch) -> Result<()> {
        let weights = self.layer(layer)?;
        let live = self.live_rows_ptr();
        let stream = self.stream();
        stream.device.run(|| {
            if !self.native_attention(layer)? {
                // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
                // on `stream.device`, disjoint from writable MLA producer buffers.
                return unsafe { self.mla_program(layer, batch.rows, false)?.produce_live(layer, weights.mla()?, batch, live, stream.raw) };
            }
            self.mla_projected_produce(layer, batch)
        })
    }

    fn mla_split(&self, layer: usize, rows: usize) -> Result<&cuteafd_ffi::KimiMlaSplit<'a>> {
        let weights = self.layer(layer)?;
        let heads = if weights.attention == crate::shared::placement::layers::AttentionShare::Whole { 96 } else { 48 };
        let stride = if let Some(kv) = weights.native.get("mla.kv_a") { kv.layout.shape[0] }
            else { weights.core("mla.kv_a")?.shape[0] };
        self.programs.core.as_ref().context("Kimi compact programs not resolved")?.mla
            .get(&(heads, stride, if rows > self.decode_rows() { 4096 } else { self.decode_cap() })).context("Kimi MLA split shape not resolved")
    }

    fn mla_projected_produce(&self, layer: usize, batch: cuteafd_ffi::KimiMlaBatch) -> Result<()> {
        let weights = self.layer(layer)?;
        let split = self.mla_split(layer, batch.rows)?;
        let live = self.live_rows_ptr();
        let stream = self.stream().raw;
        let q_a = self.lane.buffer("K6 q_a")?;
        let kv_a = self.lane.buffer("K6 kv_a")?;
        self.compact_projection(layer, "mla.q_a", batch.rows, batch.x, q_a)?;
        self.compact_projection(layer, "mla.kv_a", batch.rows, batch.x, kv_a)?;
        // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
        // on this lane's device, disjoint from writable MLA split buffers.
        unsafe {
            split.rank_norm_live(cuteafd_ffi::KimiMlaRankBatch { rows: batch.rows, cache_pages: batch.cache_pages,
                q_a, kv_a, q_norm: weights.buffer("mla.q_norm")?, kv_norm: weights.buffer("mla.kv_norm")?,
                slots: batch.slots, q_resid: batch.q_resid, cache: batch.cache,
                scratch: self.lane.buffer(if self.lane.layout.operands.contains_key("K6 MLA scratch") {
                    "K6 MLA scratch" } else { "MLA producer scratch" })? }, live, stream)?;
        }
        let q_b = self.lane.buffer("K6 q_b")?;
        self.compact_projection(layer, "mla.q_b", batch.rows, batch.q_resid, q_b)?;
        // SAFETY: as above for `live` and admitted query operands.
        unsafe { split.query_live(batch.rows, q_b, weights.buffer("mla.uk")?, batch.query, live, stream)?; }
        Ok(())
    }

    fn mla_projected_gate(&self, layer: usize, batch: cuteafd_ffi::KimiMlaBatch, normalized: CuteafdDeviceBuffer) -> Result<()> {
        let gates = self.lane.buffer("K6 gate")?;
        self.compact_projection(layer, "mla.gate", batch.rows, batch.x, gates)?;
        // SAFETY: `self.live_rows_ptr()` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
        // on this lane's device, disjoint from writable gate-output storage.
        unsafe {
            self.mla_split(layer, batch.rows)?.gate_output_live(batch.rows, batch.attention,
                self.layer(layer)?.buffer("mla.uv")?, gates, normalized, self.live_rows_ptr(), self.stream().raw)?;
        }
        Ok(())
    }

    /// Ordinary placement shares physical page IDs between index and MLA.
    /// Context must instead merge global candidates into its independent local table.
    fn dsa_attention(&self, layer: usize, batch: cuteafd_ffi::KimiMlaBatch, speculative: bool) -> Result<()> {
        ensure!(!self.mla.parity(), "Kimi Context DSA requires its candidate merge");
        self.dsa_selected(layer, batch, speculative)
    }

    fn dsa_selected(&self, layer: usize, batch: cuteafd_ffi::KimiMlaBatch,
        speculative: bool) -> Result<()> {
        let programs = self.programs.dsa.as_ref().context("Kimi DSA programs not resolved")?;
        let unit = usize::from(batch.rows > self.decode_rows());
        let cache = self.mla.index(layer)?;
        let query = self.lane.buffer("DSA query")?;
        let head_weights = self.lane.buffer("DSA head weights")?;
        let indices = self.lane.buffer("DSA indices")?;
        let weights = self.layer(layer)?.indexer()?;
        // Scored-twin diagnostic: run the checkpoint's own scored selector
        // beside the live plain route so its retained sort values can be read
        // back. `DSA producer scratch` is dead for this step and large enough
        // for `rows * 2048 * 4`; `DSA scores` and `DSA selector scratch` are
        // separate admitted owners. Context has its own merged selection path.
        let scores_dump = self.dsa_scores.as_deref().filter(|dump| dump.enabled(layer));
        let table_width = self.lane.layout.max_context.div_ceil(64);
        let live = self.live_rows_ptr();
        let stream = self.stream();
        stream.device.run(|| {
            // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
            // on `stream.device`, disjoint from writable DSA producer/selector/sparse outputs.
            unsafe {
                programs.producer[unit].launch_live(weights, cuteafd_ffi::KimiIndexBatch {
                    rows: batch.rows, cache_pages: self.mla.pages(), x: batch.x, q_resid: batch.q_resid,
                    positions: self.lane.buffer("DSA positions")?, slots: self.lane.buffer("DSA slots")?,
                    // NoPE retains the producer's rotary pointer ABI without reading it.
                    cos_sin: weights.norm, cache, query_fp8: query, head_weights,
                    scratch: self.lane.buffer("DSA producer scratch")?,
                }, live, stream.raw)?;
                let selector = &programs.selector[unit];
                selector.launch_live(cuteafd_ffi::KimiIndexSelection {
                    rows: batch.rows, cache_pages: self.mla.pages(),
                    table_width: self.lane.layout.max_context.div_ceil(64),
                    table_stride: self.lane.layout.max_context.div_ceil(64),
                    page_stride: 1, page_offset: 0,
                    query_fp8: query, head_weights, cache, table: self.lane.buffer("DSA page table")?,
                    lengths: self.lane.buffer("DSA lengths")?, indices,
                    scores: indices,
                    scratch: self.lane.buffer("DSA selector scratch")?,
                }, live, stream.raw)?;
            }
            if scores_dump.is_some() {
                // SAFETY: writer aliases and extents checked by the selector
                // launch; the producer scratch view, `DSA scores` and the
                // selector scratch are disjoint from the live route's output,
                // and every operand is retained by this lane.
                let selector = if unit == 0 { &programs.diagnostic_decode } else { &programs.scored[unit] };
                selector.launch(cuteafd_ffi::KimiIndexSelection {
                    rows: batch.rows, cache_pages: self.mla.pages(),
                    table_width, table_stride: table_width,
                    page_stride: 1, page_offset: 0,
                    query_fp8: query, head_weights, cache, table: self.lane.buffer("DSA page table")?,
                    lengths: self.lane.buffer("DSA lengths")?,
                    indices: view(self.lane.buffer("DSA producer scratch")?,
                        0, batch.rows * super::score_dump::WIDTH * 4)?,
                    scores: self.lane.buffer("DSA scores")?,
                    scratch: self.lane.buffer("DSA selector scratch")?,
                }, stream.raw)?;
            }
            // SAFETY: as above for `live` and admitted sparse attention buffers.
            unsafe {
                self.mla_program(layer, batch.rows, speculative)?.selected_live(layer, cuteafd_ffi::KimiSparseBatch {
                    rows: batch.rows, cache_tokens: batch.cache_pages * 64,
                    query: batch.query, cache: batch.cache, indices,
                    lengths: self.lane.buffer("DSA selected lengths")?,
                    query_offsets: self.lane.buffer("DSA query offsets")?, output: batch.attention,
                    lse: batch.lse, scratch: batch.attention_scratch,
                }, live, stream.raw)
            }
        })?;
        super::dsa_dump::record_selected(self.dsa_dump.as_deref(), self.rank, stream, layer, batch.rows, || {
            Ok((self.lane.buffer("DSA positions")?, self.lane.buffer("DSA selected lengths")?, indices))
        })?;
        if self.rank == 0 && batch.rows <= self.decode_rows() {
            self.dump_selection(layer, batch.rows, indices, table_width)?;
        }
        if let Some(dump) = scores_dump {
            super::score_dump::record_scores(dump, self.rank, stream, layer, batch.rows, table_width,
                batch.rows <= self.decode_rows(), || Ok(super::score_dump::ScoreBuffers {
                    positions: self.lane.buffer("DSA positions")?,
                    lengths: self.lane.buffer("DSA selected lengths")?,
                    frontiers: self.lane.buffer("DSA lengths")?,
                    plain: indices,
                    twin: view(self.lane.buffer("DSA producer scratch")?,
                        0, batch.rows * super::score_dump::WIDTH * 4)?,
                    scores: self.lane.buffer("DSA scores")?,
                    table: self.lane.buffer("DSA page table")?,
                }))
        } else {
            Ok(())
        }?;
        // Key readback: the producer wrote each token's E4M3 codes and FP32
        // scale into this layer's index cache before the selector scored them,
        // so the stored page is exactly what the served score dequantized. The
        // lane stream is drained above; these are plain d2h copies of owners
        // the lane retains, with no writer aliased.
        if let Some(dump) = self.dsa_keys.as_deref().filter(|dump| dump.enabled(layer)) {
            super::key_dump::record_keys(dump, self.rank, stream, layer, batch.rows, table_width,
                batch.rows <= self.decode_rows(), self.mla.pages(), || Ok(super::key_dump::KeyBuffers {
                    positions: self.lane.buffer("DSA positions")?,
                    table: self.lane.buffer("DSA page table")?,
                    cache,
                }))?;
        }
        Ok(())
    }

    fn mla_output(&self, layer: usize, batch: cuteafd_ffi::KimiMlaBatch) -> Result<()> {
        let weights = self.layer(layer)?;
        let step_header = self.active_step_header();
        let live = self.live_rows_ptr();
        let stream = self.stream();
        stream.device.run(|| {
            if !self.native_attention(layer)? {
                // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
                // on `stream.device`, disjoint from writable MLA output buffers.
                return unsafe { self.mla_program(layer, batch.rows, false)?.output_live(layer, weights.mla()?, batch, live, stream.raw) };
            }
            let normalized = self.lane.buffer("K6 normalized")?;
            self.mla_projected_gate(layer, batch, normalized)?;
            if weights.native.contains_key("mla.output") {
                return self.native_projection(layer, "mla.output", batch.rows, normalized, batch.output);
            }
            let programs = self.programs.core.as_ref().context("Kimi compact programs not resolved")?;
            let scratch = self.lane.core.as_ref().context("K6 scratch not admitted")?;
            let weight = weights.core("mla.output")?;
            let projection = programs.projection(weight)?;
            if weights.attention == crate::shared::placement::layers::AttentionShare::Whole {
                projection.local_live(batch.rows, normalized, weight, scratch, batch.output, step_header, stream.raw)
            } else {
                let partial = projection.core_live(batch.rows, normalized, weight, scratch, step_header, stream.raw)?;
                retain_partial_live(&programs.narrow, partial, batch.output, batch.rows, 7168, live, stream.raw)
            }
        })
    }

    pub fn native_attention(&self,layer:usize)->Result<bool> {
        let weights=self.layer(layer)?;
        Ok(weights.is_core("kda.output") || weights.is_core("mla.output")
            || weights.native.contains_key("kda.output") || weights.native.contains_key("mla.output"))
    }
    pub fn native_ffn(&self,layer:usize)->Result<bool> {
        let weights = self.layer(layer)?;
        Ok(weights.is_core("ffn.down") || weights.native.contains_key("ffn.down") || weights.shared_k2.is_some())
    }
    fn shared_k2_ffn(&self, layer: usize) -> Result<bool> {
        Ok(self.layer(layer)?.shared_k2.is_some())
    }
    fn native_f32_ffn(&self, layer: usize) -> Result<bool> {
        Ok(self.layer(layer)?.native.get("ffn.down").is_some_and(|weight| weight.layout.ranks == 2))
    }
    fn native_f32_attention(&self, layer:usize)->Result<bool> {
        let weights = self.layer(layer)?;
        Ok(weights.attention == crate::shared::placement::layers::AttentionShare::Split
            && (weights.native.contains_key("kda.output") || weights.native.contains_key("mla.output")))
    }
    fn attention_result(&self,layer:usize,rows:usize)->Result<CuteafdDeviceBuffer> {
        if self.native_f32_attention(layer)? {
            view(self.lane.buffer("native attention F32 partial")?,0,rows*7168*4)
        } else if self.native_attention(layer)? && self.layer(layer)?.attention==crate::shared::placement::layers::AttentionShare::Split {
            view(self.lane.buffer("K6 attention partial")?,0,rows*7168*2)
        } else {self.plane("attention output",rows,7168)}
    }
    pub(super) fn core_partial(&self, layer:usize, ffn:bool, rows:usize)->Result<CorePartial> {
        if ffn && self.shared_k2_ffn(layer)? {
            Ok(CorePartial::SharedK2F32(self.ffn_result(layer, rows)?))
        } else if (ffn && self.native_f32_ffn(layer)?) || (!ffn && self.native_f32_attention(layer)?) {
            Ok(CorePartial::NativeF32(if ffn { self.ffn_result(layer,rows)? } else { self.attention_result(layer,rows)? }))
        } else {
            Ok(CorePartial::K6Bf16(if ffn { self.ffn_result(layer,rows)? } else { self.attention_result(layer,rows)? }))
        }
    }
    fn native_projection(&self, layer:usize, name:&str, rows:usize, input:CuteafdDeviceBuffer,
        output:CuteafdDeviceBuffer)->Result<()> {
        let weights = self.layer(layer)?.native.get(name).context("Kimi native projection absent")?;
        // SAFETY: `self.live_rows_ptr()` is null or the lane's admitted persistent
        // `DECODE_STEP_HEADER` on this lane's device, disjoint from writable outputs.
        unsafe {
            self.programs.core.as_ref().context("Kimi native programs not resolved")?.native_projection_live(weights, rows,
                input, output, if weights.layout.fp8 { Some(self.lane.buffer("native attention FP8 scratch")?) } else { None },
                self.live_rows_ptr(), self.stream().raw)?;
        }
        if let Some(capture) = &self.capture {
            let layout = &weights.layout;
            let partial = layout.ranks == 2 && layout.split == cuteafd_loader_placement::formats::trellis_core::CoreSplit::Input;
            let mut site = self.capture_site(layer, name, rows)?;
            site["native"] = serde_json::json!({"stem":layout.stem,"shape_nk":layout.shape,
                "fp8":layout.fp8,"rank":layout.rank,"ranks":layout.ranks,"split":format!("{:?}",layout.split)});
            capture.record(self.stream(), site, &[("input", input, layout.shape[1], "BF16"),
                ("output", output, layout.shape[0], if partial { "F32" } else { "BF16" })], None)?;
        }
        Ok(())
    }

    fn compact_projection(&self, layer: usize, name: &str, rows: usize, input: CuteafdDeviceBuffer,
        output: CuteafdDeviceBuffer) -> Result<()> {
        let weights = self.layer(layer)?;
        let step_header = self.active_step_header();
        if weights.native.contains_key(name) {
            return self.native_projection(layer, name, rows, input, output);
        }
        let programs = self.programs.core.as_ref().context("Kimi compact programs not resolved")?;
        let scratch = self.lane.core.as_ref().context("Kimi trellis scratch not admitted")?;
        let weight = weights.core(name)?;
        programs.projection(weight)?.local_live(rows, input, weight, scratch, output, step_header, self.stream().raw)
    }

    fn capture_site(&self, layer: usize, kind: &str, rows: usize) -> Result<serde_json::Value> {
        Ok(serde_json::json!({"layer":layer,"kind":kind,"rank":self.rank,"device":self.stream().device.id,
            "live_rows":rows,"unit_offset":self.lane.window.as_ref().map_or(0, |window| window.start),
            "attention_kind":format!("{:?}",self.cfg.attention[layer]),
            "attention_share":format!("{:?}",self.layer(layer)?.attention)}))
    }
    pub(super) fn ffn_result(&self,layer:usize,rows:usize)->Result<CuteafdDeviceBuffer> {
        if self.shared_k2_ffn(layer)? && self.kda.heads() == 48 { view(self.lane.buffer("shared k2 partial")?, 0, rows * 7168 * 4) }
        else if self.native_f32_ffn(layer)? { view(self.lane.buffer("native FFN F32 partial")?, 0, rows * 7168 * 4) }
        else if self.native_ffn(layer)? && self.kda.heads() == 48 {view(self.lane.buffer("K6 FFN partial")?,0,rows*7168*2)}
        else {self.plane("ffn output",rows,7168)}
    }
    fn attention_core(&self,layer:usize,rows:usize,speculative:bool)->Result<CuteafdDeviceBuffer> {
        use cuteafd_ffi::{KimiKdaCoreWeights,KimiKdaCoreBatch};
        use cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention;
        let weights=self.layer(layer)?;
        let programs=self.programs.core.as_ref().context("K6 programs not resolved before admission")?;
        let input=self.plane("normalized",rows,7168)?;
        let normalized=self.lane.buffer("K6 normalized")?;
        let shape=self.attention.context("Kimi attention metadata not staged")?;
        let step_header = self.active_step_header();
        let live = self.live_rows_ptr();
        let stream=self.stream();
        stream.device.run(|| {
            let output_name=match self.cfg.attention[layer] {
                KimiAttention::Kda=> {
                    let [state,conv_state,replay]=self.kda.layer(layer,self.lane_index)?;
                    let batch=KimiKdaCoreBatch{rows,sequences:shape.sequences,state_slots:self.kda.slots(),speculative,
                        input,q:self.lane.buffer("K6 q")?,k:self.lane.buffer("K6 k")?,v:self.lane.buffer("K6 v")?,
                        gate:self.lane.buffer("K6 gate")?,state,conv_state,slots:self.lane.buffer("KDA slots")?,
                        first:self.lane.buffer("KDA first")?,output:normalized,replay,scratch:self.lane.buffer(
                            if self.lane.layout.operands.contains_key("K6 KDA scratch") {"K6 KDA scratch"}else{"KDA scratch"})?};
                    let core_weights=KimiKdaCoreWeights{fab:weights.buffer("kda.fab")?,forget:weights.buffer("kda.forget")?,
                        convolution:weights.buffer("kda.conv")?,a_log:weights.buffer("kda.a_log")?,
                        dt_bias:weights.buffer("kda.dt_bias")?,norm:weights.buffer("kda.norm")?};
                    let recurrence = &programs.kda[usize::from(rows > self.decode_rows())];
                    if weights.native.contains_key("kda.q") {
                        for (name, output) in [("kda.q", batch.q), ("kda.k", batch.k),
                            ("kda.v", batch.v), ("kda.gate", batch.gate)] {
                            self.compact_projection(layer, name, rows, input, output)?;
                        }
                        // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
                        // on `stream.device`, disjoint from writable KDA core buffers.
                        unsafe { recurrence.launch_live(core_weights, batch, live, stream.raw)?; }
                    } else {
                        let scratch = self.lane.core.as_ref().context("Kimi trellis scratch not admitted")?;
                        let projected = |name| programs.projected(weights.core(name)?, scratch);
                        // SAFETY: `step_header` is `None` or the lane's admitted persistent `DECODE_STEP_HEADER`
                        // on `stream.device`, disjoint from writable KDA core buffers.
                        unsafe {
                            super::core_runtime::live_kda_projected(recurrence,
                                [projected("kda.q")?,projected("kda.k")?,projected("kda.v")?,projected("kda.gate")?],
                                programs.grouped(weights.core("kda.q")?),core_weights,batch,step_header,stream.raw)?;
                        }
                    }
                    "kda.output"
                }
                KimiAttention::Mla=> {
                    let whole=weights.attention==crate::shared::placement::layers::AttentionShare::Whole;
                    let legacy=&self.programs.mla[usize::from(whole)];
                    let wide=rows>self.decode_rows();
                    let attention=if wide {&legacy.extend}else if speculative {&legacy.verify}else{&legacy.decode};
                    let batch=cuteafd_ffi::KimiMlaBatch{rows,requests:if !wide {rows}else{1},
                        page_table_width:self.lane.layout.max_context.div_ceil(64),cache_pages:self.mla.pages(),
                        active_splits:attention.splits(),x:input,slots:self.lane.buffer("MLA slots")?,cache:self.mla.layer(layer)?,
                        page_table:self.lane.buffer("MLA page table")?,lengths:self.lane.buffer("MLA lengths")?,
                        query_offsets:self.lane.buffer("MLA query offsets")?,query:self.lane.buffer("MLA query")?,
                        q_resid:self.lane.buffer("MLA q residual")?,attention:self.lane.buffer("MLA attention")?,
                        lse:self.lane.buffer("MLA LSE")?,output:self.plane("attention output",rows,7168)?,
                        producer_scratch:self.lane.buffer("MLA producer scratch")?,
                        attention_scratch:self.lane.buffer("MLA attention scratch")?,output_scratch:self.lane.buffer("MLA output scratch")?};
                    self.mla_projected_produce(layer, batch)?;
                    if self.programs.dsa.is_some() { self.dsa_attention(layer, batch, speculative)?; }
                    // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
                    // on `stream.device`, disjoint from writable MLA attention buffers.
                    else { unsafe { attention.attention_live(layer,batch,live,stream.raw)?; } }
                    self.mla_projected_gate(layer, batch, normalized)?;
                    "mla.output"
                }
            };
            let output=self.attention_result(layer,rows)?;
            if weights.native.contains_key(output_name) {
                self.native_projection(layer, output_name, rows, normalized, output)?;
                return Ok(output);
            }
            let scratch = self.lane.core.as_ref().context("Kimi trellis scratch not admitted")?;
            let weight=weights.core(output_name)?;
            let projection=programs.projection(weight)?;
            if weights.attention==crate::shared::placement::layers::AttentionShare::Whole {
                projection.local_live(rows,normalized,weight,scratch,output,step_header,stream.raw)?;
            } else {
                let partial=projection.core_live(rows,normalized,weight,scratch,step_header,stream.raw)?;
                retain_partial_live(&programs.narrow,partial,output,rows,7168,live,stream.raw)?;
            }
            Ok(output)
        })
    }
    fn ffn_core(&self,layer:usize,rows:usize)->Result<CuteafdDeviceBuffer> {
        let weights=self.layer(layer)?;
        let programs=self.programs.core.as_ref().context("K6 programs not resolved")?;
        let scratch=self.lane.core.as_ref().context("K6 scratch not admitted")?;
        let projected=|name|programs.projected(weights.core(name)?,scratch);
        let output=self.ffn_result(layer,rows)?;
        let step_header = self.active_step_header();
        let live = self.live_rows_ptr();
        self.stream().device.run(|| {
            if self.kda.heads() == 96 {
                // SAFETY: `step_header` is `None` or the lane's admitted persistent `DECODE_STEP_HEADER`
                // on this lane's device, disjoint from writable FFN buffers.
                unsafe {
                    super::core_runtime::live_ffn_projected_local(projected("ffn.gate")?,projected("ffn.up")?,projected("ffn.down")?,
                        &programs.situ,&programs.copy,rows,self.plane("normalized",rows,7168)?,self.lane.buffer("K6 FFN gate")?,
                        self.lane.buffer("K6 FFN up")?,self.lane.buffer("gate-up")?,self.lane.buffer("activated")?,output,step_header,self.stream().raw)?;
                }
            } else {
                // SAFETY: `step_header` is `None` or the lane's admitted persistent `DECODE_STEP_HEADER`
                // on this lane's device, disjoint from writable FFN buffers.
                let partial=unsafe {
                    super::core_runtime::live_ffn_projected(projected("ffn.gate")?,projected("ffn.up")?,projected("ffn.down")?,
                        &programs.situ,&programs.copy,rows,self.plane("normalized",rows,7168)?,self.lane.buffer("K6 FFN gate")?,
                        self.lane.buffer("K6 FFN up")?,self.lane.buffer("gate-up")?,self.lane.buffer("activated")?,step_header,self.stream().raw)?
                };
                retain_partial_live(&programs.narrow,partial,output,rows,7168,live,self.stream().raw)?;
            }
            Ok(output)
        })
    }
    fn ffn_fp8(&self, layer: usize, rows: usize) -> Result<()> {
        let weights = self.layer(layer)?;
        let programs = self.programs.core.as_ref().context("Kimi compact programs not resolved")?;
        let stream = self.stream();
        let live = self.live_rows_ptr();
        let dense = self.cfg.dense[layer];
        let situ = if dense { programs.dense_situ.as_ref().context("Kimi dense FP8 SiLU not admitted")? } else { &programs.situ };
        let width = weights.native["ffn.gate"].layout.shape[0];
        stream.device.run(|| {
            let input = self.plane("normalized", rows, 7168)?;
            let gate = self.lane.buffer("K6 FFN gate")?;
            let up = self.lane.buffer("K6 FFN up")?;
            let gate_up = self.lane.buffer("gate-up")?;
            let activated = self.lane.buffer("activated")?;
            self.native_projection(layer, "ffn.gate", rows, input, gate)?;
            self.native_projection(layer, "ffn.up", rows, input, up)?;
            // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
            // on `stream.device`, disjoint from `gate_up` and `activated`; all buffers are
            // retained lane operands surviving stream drain and CUDA graph replay.
            unsafe {
                programs.copy.interleave_bf16_live(gate_up, gate, up, rows, width, live, stream.raw)?;
                situ.launch_live(rows, gate_up, activated, live, stream.raw)?;
            }
            self.native_projection(layer, "ffn.down", rows, activated, self.ffn_result(layer, rows)?)
        })
    }

    fn ffn_shared_k2(&self, layer: usize, rows: usize) -> Result<()> {
        ensure_shared_k2_exact_rows(self.live_rows_ptr())?;
        let weights = self.layer(layer)?;
        let shared = weights.shared_k2.as_ref().context("Kimi shared K2 weights absent")?;
        let exec = self.programs.shared_k2.as_ref().context("Kimi shared K2 executor not resolved")?;
        let stream = self.stream();
        let partial = view(self.lane.buffer("shared k2 partial")?, 0, rows * 7168 * 4)?;
        stream.device.run(|| {
            exec.ffn_partial(
                rows,
                self.plane("normalized", rows, 7168)?,
                shared,
                self.lane.buffer("shared k2 rot")?,
                self.lane.buffer("shared k2 gate")?,
                self.lane.buffer("shared k2 up")?,
                self.lane.buffer("gate-up")?,
                self.lane.buffer("activated")?,
                partial,
                stream.raw,
            )?;
            if self.kda.heads() == 96 {
                exec.finish_tp1(
                    rows,
                    partial,
                    shared,
                    self.lane.buffer("shared k2 egress")?,
                    self.plane("ffn output", rows, 7168)?,
                    stream.raw,
                )?;
            }
            Ok(())
        })
    }

    /// Native outputs narrow to BF16 on the wire, accumulate in F32 in rank
    /// order, and narrow once. K6 retains its BF16 transformed-basis meet and
    /// exactly one H128 egress. Shared K2 sums full F32 partials across TP2
    /// ranks BEFORE `down_tp2_egress`, then narrows once to BF16.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn reduce_core(&self,layer:usize,ffn:bool,rows:usize,meet:CoreMeet,
        exchange:&crate::shared::peer_split::PeerExchange<'_>,
        destination:&str,stream:*mut std::ffi::c_void)->Result<()> {
        let output=self.plane(destination,rows,7168)?;
        if let CoreMeet::SharedK2F32 { local, peer } = meet {
            ensure!(ffn, "SharedK2F32 peer meet applies only to shared FFN");
            let shared = self.layer(layer)?.shared_k2.as_ref().context("Kimi shared K2 weights absent")?;
            let exec = self.programs.shared_k2.as_ref().context("Kimi shared K2 executor not resolved")?;
            let summed = self.lane.buffer("shared k2 summed")?;
            let egress = self.lane.buffer("shared k2 egress")?;
            return exec.reduce_tp2(self.rank, rows, local, peer, shared, summed, egress, output, stream);
        }
        let programs=self.programs.core.as_ref().context("Kimi core programs not resolved")?;
        let reduced=self.lane.buffer("K6 reduced")?;
        match meet {
            CoreMeet::Native { peer_bf16 } => {
                let local_bf16 = self.plane(if ffn { "ffn output" } else { "attention output" }, rows, 7168)?;
                exchange.reduce_partial_narrow_on(self.rank, local_bf16, peer_bf16.ptr, reduced, output,
                    rows * 7168, stream)
            }
            CoreMeet::K6 { local, peer } => {
                let weights=self.layer(layer)?;
                let name=if ffn {"ffn.down"}else if self.cfg.attention[layer]==cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Kda {
                    "kda.output"
                }else{"mla.output"};
                let weight=weights.core(name)?;
                let (rank0,rank1)=if self.rank==0 {(local,peer)}else{(peer,local)};
                programs.projection(weight)?.reduced(&programs.core_add,rows,rank0,rank1,reduced,weight,output,stream)
            }
            CoreMeet::SharedK2F32 { .. } => unreachable!(),
        }
    }

    /// Seed only the mutable prefix from admitted embedded/delta rows. Slot 0
    /// is written by the first fused residual specialization, not a host copy.
    pub fn seed(&mut self, rows: usize) -> Result<()> {
        let source = self.plane("delta", rows, 7168)?;
        let prefix = view(self.lane.buffer("residual arena")?, 8 * self.lane.rows() * 7168 * 2, source.bytes)?;
        self.lane.stream.device.run(|| {
            // SAFETY: disjoint admitted allocations retained by this persistent owner.
            unsafe { self.lane.stream.device.library.copy_d2d_async(prefix, source, source.bytes, self.lane.stream.raw) }
        })
    }

    /// A decoder layer returns prefix plus its final FFN delta, before the
    /// model's output attention-residual mix or final normalization.
    pub fn terminal_residual(&mut self, rows: usize) -> Result<CuteafdDeviceBuffer> {
        let delta = self.plane("delta", rows, 7168)?;
        let prefix = view(self.lane.buffer("residual arena")?,
            8 * self.lane.rows() * 7168 * 2, delta.bytes)?;
        let output = self.plane("normalized", rows, 7168)?;
        self.lane.stream.device.run(|| {
            // SAFETY: the exact persistent lane owns all three disjoint planes.
            unsafe { self.programs.add.launch(prefix, delta, output, rows * 7168, self.lane.stream.raw) }
        })?;
        Ok(output)
    }

    /// Vendor DSpark/DFlash captures the next consumer's bank aggregate,
    /// not the unmixed decoder output and not its input RMSNorm result.
    pub fn draft_stream(&mut self, layer: usize, rows: usize) -> Result<CuteafdDeviceBuffer> {
        let site = super::block::draft_mix_site(&self.cfg, layer)?;
        let (score_weight, norm_weight) = match site {
            MixSite::Attention(next) => (self.layer(next)?.buffer("attention.score")?, self.layer(next)?.buffer("attention.norm")?),
            MixSite::Output => (self.global.buffer("output.score")?, self.global.buffer("output.norm")?),
            MixSite::Ffn(_) => unreachable!("a draft stream never consumes FFN weights"),
        };
        let candidates = residual_site(&self.cfg, site)?.candidates;
        let program = self.programs.w8.streams.get(candidates - 2).context("unresolved Kimi draft stream")?;
        let output = self.plane("normalized", rows, 7168)?;
        let batch = KimiResidualBatch { rows, arena_rows: self.lane.rows(), arena: self.lane.buffer("residual arena")?,
            delta: self.plane("delta", rows, 7168)?, score_weight, norm_weight, output };
        // This specialization neither advances prefix/bank state nor normalizes
        // the mixture. The following target consumer still runs exactly once.
        self.lane.stream.device.run(|| Ok(program.launch(batch, self.lane.stream.raw)?))?;
        Ok(output)
    }

    pub fn capture_post_ffn(&mut self, layer: usize, rows: usize) -> Result<()> {
        let capture = self.capture.clone();
        super::golden::Capture::after_ffn(capture.as_deref(), layer, |capture| {
            let output = self.terminal_residual(rows)?;
            capture.record(self.stream(), self.capture_site(layer, "post-ffn", rows)?,
                &[("residual", output, 7168, "BF16")], None)
        })
    }

    pub fn residual(&mut self, site: MixSite, rows: usize) -> Result<CuteafdDeviceBuffer> {
        self.residual_body(site, rows)?;
        self.plane("normalized", rows, 7168)
    }

    fn residual_body(&mut self, site: MixSite, rows: usize) -> Result<()> {
        let (score_weight, norm_weight) = match site {
            MixSite::Attention(layer) => (self.layer(layer)?.buffer("attention.score")?, self.layer(layer)?.buffer("attention.norm")?),
            MixSite::Ffn(layer) => (self.layer(layer)?.buffer("ffn.score")?, self.layer(layer)?.buffer("ffn.norm")?),
            MixSite::Output => (self.global.buffer("output.score")?, self.global.buffer("output.norm")?),
        };
        let output = self.plane("normalized", rows, 7168)?;
        let batch = KimiResidualBatch { rows, arena_rows: self.lane.rows(), arena: self.lane.buffer("residual arena")?,
            delta: self.plane("delta", rows, 7168)?, score_weight, norm_weight, output };
        let live = self.live_rows_ptr();
        // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
        // on `self.lane.stream.device`, disjoint from writable residual arena/output.
        self.lane.stream.device.run(|| unsafe { self.programs.w8.residual_live(&self.cfg, site, batch, live, self.lane.stream.raw) })?;
        if let Some(capture) = &self.capture {
            if let MixSite::Ffn(layer) = site {
                let prefix = view(self.lane.buffer("residual arena")?, 8 * self.lane.rows() * 7168 * 2, rows * 7168 * 2)?;
                capture.record(self.stream(), self.capture_site(layer, "post-attention", rows)?,
                    &[("prefix", prefix, 7168, "BF16"), ("normalized", output, 7168, "BF16")], None)?;
            }
        }
        Ok(())
    }

    /// Returns a TP2 partial. The shared executor meets both ranks before this
    /// partial can become the next fused residual's delta.
    pub fn ffn(&mut self, layer: usize, rows: usize, speculative: bool) -> Result<CuteafdDeviceBuffer> {
        if let Some(bucket) = self.decode_bucket_for(rows)? {
            let header = self.step_header()?;
            self.with_step_header(header, |lane| {
                lane.graph_step_mode(bucket, super::graphs::Op::Ffn(layer), speculative, |lane| {
                    if lane.cfg.dense[layer] { lane.residual_body(MixSite::Ffn(layer), bucket)?; }
                    lane.ffn_body(layer, bucket)
                })
            })?;
            return self.ffn_result(layer, rows);
        }
        self.graph_step_mode(rows, super::graphs::Op::Ffn(layer), speculative, |lane| {
            if lane.cfg.dense[layer] { lane.residual_body(MixSite::Ffn(layer), rows)?; }
            lane.ffn_body(layer, rows)
        })?;
        self.ffn_result(layer, rows)
    }

    fn ffn_body(&mut self, layer: usize, rows: usize) -> Result<()> {
        let weights = self.layer(layer)?;
        if weights.shared_k2.is_some() { return self.ffn_shared_k2(layer, rows); }
        if weights.native.contains_key("ffn.down") { return self.ffn_fp8(layer, rows); }
        if weights.is_core("ffn.down") { self.ffn_core(layer, rows)?; return Ok(()) }
        let output = self.plane("ffn output", rows, 7168)?;
        let batch = KimiFfnBatch { rows, input: self.plane("normalized", rows, 7168)?,
            gate_up_weight: weights.buffer("ffn.gate_up")?, down_weight: weights.buffer("ffn.down")?,
            gate_up: self.lane.buffer("gate-up")?, activated: self.lane.buffer("activated")?, output };
        let live = self.live_rows_ptr();
        // SAFETY: `live` is null or the lane's admitted persistent `DECODE_STEP_HEADER`
        // on `self.lane.stream.device`, disjoint from writable FFN buffers.
        self.lane.stream.device.run(|| unsafe { self.programs.w8.ffn_live(layer, batch, live, self.lane.stream.raw) })?;
        Ok(())
    }

    /// Route and quantize on this device; normal RouteStaging/SparkLane reads
    /// these admitted outputs. No CPU Vec<Routes> enters the operator hot path.
    pub fn route(&mut self, layer: usize, rows: usize, phase: cuteafd_ffi::expert_usage::UsagePhase,
        tally: Option<cuteafd_ffi::expert_usage::RouteTally<'_>>) -> Result<(cuteafd_ffi::KimiRoutes, CuteafdDeviceBuffer)> {
        let routes = self.route_only(layer, rows, phase, tally)?;
        let wire = self.latent_down(layer, rows)?;
        Ok((routes, wire))
    }

    /// Run router selection + route usage tally on this device (`route` stage of `shared::latent_moe`).
    pub fn route_only(&mut self, layer: usize, rows: usize, phase: cuteafd_ffi::expert_usage::UsagePhase,
        tally: Option<cuteafd_ffi::expert_usage::RouteTally<'_>>) -> Result<cuteafd_ffi::KimiRoutes> {
        let weights = self.layer(layer)?;
        ensure!(self.programs.w8.cfg.dense.get(layer) == Some(&false), "Kimi dense layer has no routes");
        let input = self.plane("normalized", rows, 7168)?;
        let routes = cuteafd_ffi::KimiRoutes { ids: view(self.lane.buffer("route ids")?, 0, rows * 16 * 4)?,
            weights: view(self.lane.buffer("route weights")?, 0, rows * 16 * 4)? };
        let logits = self.lane.buffer("router logits")?;
        let router = weights.buffer("router.weight")?;
        let bias = weights.buffer("router.bias")?;
        self.lane.stream.device.run(|| {
            self.programs.router.launch(phase, rows, input, router, bias, logits, routes, self.lane.stream.raw)?;
            // SAFETY: the canonical router just produced exactly rows complete top-k IDs
            // on this stream; routed selection is never part of a cached Kimi graph.
            unsafe { record_kimi_routes(tally, routes.ids.ptr, rows, self.lane.stream.raw)?; }
            Ok(())
        })?;
        if let Some(capture) = &self.capture {
            capture.record(self.stream(), self.capture_site(layer, "router", rows)?,
                &[("sigmoid_scores", logits, 896, "F32"), ("ids", routes.ids, 16, "U32"),
                    ("weights", routes.weights, 16, "F32")], Some(bias))?;
        }
        Ok(routes)
    }

    /// Run `routed_expert_down_proj` (7168 -> 3584) + FP8 K32 wire quantization (`latent_down` stage of `shared::latent_moe`).
    pub fn latent_down(&mut self, layer: usize, rows: usize) -> Result<CuteafdDeviceBuffer> {
        let weights = self.layer(layer)?;
        ensure!(self.programs.w8.cfg.dense.get(layer) == Some(&false), "Kimi dense layer has no routes");
        let input = self.plane("normalized", rows, 7168)?;
        let latent = self.plane("latent input", rows, 3584)?;
        let wire = view(self.lane.buffer("expert wire")?, 0, rows * KimiExpertInput::ROW_BYTES)?;
        self.lane.stream.device.run(|| {
            if weights.native.contains_key("latent.down") {
                self.native_projection(layer, "latent.down", rows, input, latent)?;
            } else if weights.is_core("latent.down") {
                let programs=self.programs.core.as_ref().context("K6 latent programs not resolved")?;
                let scratch=self.lane.core.as_ref().context("K6 latent scratch not admitted")?;
                let down=weights.core("latent.down")?;
                programs.projection(down)?.local(rows,input,down,scratch,latent,self.lane.stream.raw)?;
            } else {
                self.programs.latent.down(rows,input,weights.buffer("latent.down")?,latent,self.lane.stream.raw)?;
            }
            self.programs.wire.launch(rows, self.programs.wire_grid.blocks(rows, 3584), latent, wire, self.lane.stream.raw)?;
            Ok(())
        })?;
        Ok(wire)
    }

    /// Invoke only after all six Spark partials have been reduced into the
    /// admitted expert-combined plane and ordered before this lane's stream.
    pub fn latent_up(&mut self, layer: usize, rows: usize) -> Result<CuteafdDeviceBuffer> {
        let weights = self.layer(layer)?;
        let combined = self.plane("expert combined", rows, 3584)?;
        let normalized = self.plane("latent normalized", rows, 3584)?;
        let output = self.plane("routed output", rows, 7168)?;
        let norm_weight = weights.buffer("latent.norm")?;
        self.lane.stream.device.run(|| {
            if weights.native.contains_key("latent.up") {
                let programs = self.programs.core.as_ref().context("Kimi compact programs not resolved")?;
                programs.norm.launch(rows, combined, norm_weight, normalized, self.lane.stream.raw)?;
                self.native_projection(layer, "latent.up", rows, normalized, output)?;
            } else if weights.is_core("latent.up") {
                let programs=self.programs.core.as_ref().context("K6 latent programs not resolved")?;
                let scratch=self.lane.core.as_ref().context("K6 latent scratch not admitted")?;
                programs.norm.launch(rows,combined,norm_weight,normalized,self.lane.stream.raw)?;
                let up=weights.core("latent.up")?;
                programs.projection(up)?.local(rows,normalized,up,scratch,output,self.lane.stream.raw)?;
            } else {
                self.programs.latent.up(rows,combined,norm_weight,normalized,weights.buffer("latent.up")?,output,self.lane.stream.raw)?;
            }
            Ok(())
        })?;
        Ok(output)
    }

    /// Combine routed output with the executor's completed shared-FFN meet
    /// in `shared output`, rounding once before this can become residual delta.
    pub fn combine_moe(&mut self, rows: usize) -> Result<CuteafdDeviceBuffer> {
        let a = self.plane("routed output", rows, 7168)?;
        let b = self.plane("shared output", rows, 7168)?;
        let output = self.plane("combined output", rows, 7168)?;
        self.lane.stream.device.run(|| {
            // SAFETY: the persistent owner retains operands and stream; shared add rejects aliases.
            unsafe { self.programs.add.launch(a, b, output, rows * 7168, self.lane.stream.raw) }
        })?;
        Ok(output)
    }
}

/// A scheduler-owned sequence stretch. Pages come from the shared RefPagePool;
/// a copied partial tail must be private before any append targets it.
pub struct SequenceRows<'p> {
    pub slot: usize,
    pub start: usize,
    pub rows: usize,
    pub pages: &'p [u32],
}

use cuteafd_loader_kimi_k3::{families::kimi_k3::allocation::ATTENTION_METADATA, families::kimi_k3::allocation::DSA_METADATA, families::kimi_k3::allocation::DSA_SCRATCH};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AttentionShape {
    rows: usize,
    sequences: usize,
}

pub struct ContextMemberView {
    window: Option<std::ops::Range<usize>>,
    bank: usize,
    attention: Option<AttentionShape>,
}

impl ContextMemberView {
    fn restore(self, window: &mut Option<std::ops::Range<usize>>, bank: &mut usize,
        attention: &mut Option<AttentionShape>) {
        // Residual arenas use the enclosing packed width, not admitted capacity.
        *window = self.window;
        *bank = self.bank;
        *attention = self.attention;
    }
}

/// Host metadata is rebuilt outside capture, then copied into fixed lane buffers.
/// For <=64 rows, MLA treats each query as one request with its own visible
/// length, so the native request scalar depends only on rows, not partitions.
pub struct AttentionRows {
    rows: usize,
    sequences: usize,
    width: usize,
    kda_slots: Vec<u8>,
    kda_first: Vec<u8>,
    mla_slots: Vec<u8>,
    page_table: Vec<u8>,
    lengths: Vec<u8>,
    offsets: Vec<u8>,
    context: Option<ContextRows>,
    dsa: Option<DsaRows>,
}

/// Full-history index addressing never reuses Context's compact MLA table.
struct DsaRows {
    positions: Vec<u8>,
    slots: Vec<u8>,
    table: Vec<u8>,
    lengths: Vec<u8>,
    offsets: Vec<u8>,
    selected_lengths: Vec<u8>,
}

impl DsaRows {
    fn build(sequences: &[SequenceRows<'_>], rows: usize, width: usize) -> Result<Self> {
        Self::build_with_limit(sequences, rows, width, 64)
    }

    fn build_with_limit(sequences: &[SequenceRows<'_>], rows: usize, width: usize, decode_limit: usize) -> Result<Self> {
        ensure!((1..=4096).contains(&rows) && (1..=16384).contains(&width)
            && (1..=128).contains(&decode_limit)
            && !sequences.is_empty() && (rows <= decode_limit || sequences.len() == 1), "Kimi index metadata geometry");
        for sequence in sequences {
            let end = sequence.start.checked_add(sequence.rows).context("Kimi index position overflow")?;
            ensure!(sequence.rows > 0 && end <= width * 64 && sequence.pages.len() >= end.div_ceil(64),
                "Kimi index metadata context/pages too short");
        }
        let mut metadata = Self { positions: Vec::with_capacity(rows * 8), slots: Vec::with_capacity(rows * 8),
            table: vec![0; if rows <= decode_limit { rows * width * 4 } else { width * 4 }],
            lengths: Vec::with_capacity(rows * 4), offsets: Vec::with_capacity((rows + 1) * 4),
            selected_lengths: Vec::with_capacity(rows * 4) };
        metadata.offsets.extend_from_slice(&0i32.to_le_bytes());
        let mut row = 0;
        for sequence in sequences {
            let end = sequence.start.checked_add(sequence.rows).context("Kimi index position overflow")?;
            for offset in 0..sequence.rows {
                let position = sequence.start + offset;
                let page = *sequence.pages.get(position / 64).context("Kimi index page missing")?;
                let slot = i64::from(page) * 64 + (position % 64) as i64;
                metadata.positions.extend_from_slice(&(position as i64).to_le_bytes());
                metadata.slots.extend_from_slice(&slot.to_le_bytes());
                metadata.lengths.extend_from_slice(&((position + 1) as i32).to_le_bytes());
                metadata.selected_lengths.extend_from_slice(&((position + 1).min(2048) as i32).to_le_bytes());
                metadata.offsets.extend_from_slice(&((row + 1) as i32).to_le_bytes());
                if rows <= decode_limit || row == 0 {
                    let base = if rows <= decode_limit { row * width * 4 } else { 0 };
                    for (column, page) in sequence.pages[..end.div_ceil(64)].iter().enumerate() {
                        let at = base + column * 4;
                        metadata.table[at..at + 4].copy_from_slice(&page.to_le_bytes());
                    }
                }
                row += 1;
            }
        }
        ensure!(row == rows && (rows <= decode_limit || sequences.len() == 1), "Kimi index metadata row geometry");
        Ok(metadata)
    }

    fn uploads(&self) -> [(&'static str, &[u8]); 6] {
        [("DSA positions", &self.positions), ("DSA slots", &self.slots), ("DSA page table", &self.table),
            ("DSA lengths", &self.lengths), ("DSA query offsets", &self.offsets),
            ("DSA selected lengths", &self.selected_lengths)]
    }

    /// Pads inactive tail rows `live..bucket` with safe scalar sentinels (`slots = -1`,
    /// `lengths = 0`, `selected_lengths = 0`, monotonic singleton `cu_seqlens_q` `0..=bucket`)
    /// so bucketed DSA decode/verify graphs never read out-of-bounds or mutate live index state.
    /// `table` remains at `live * width * 4` bytes because tail rows have `lengths = 0` and
    /// `*live_rows_ptr = live` exits before indexing `table`, avoiding `64 KiB/row` dead H2D.
    fn pad_to_bucket(&mut self, live: usize, bucket: usize) -> Result<()> {
        ensure!(bucket >= live && self.lengths.len() == live * 4, "Kimi DSA bucket padding geometry");
        if bucket == live {
            return Ok(());
        }
        let extra = bucket - live;
        self.positions.reserve(extra * 8);
        self.slots.reserve(extra * 8);
        self.lengths.reserve(extra * 4);
        self.selected_lengths.reserve(extra * 4);
        for _ in live..bucket {
            self.positions.extend_from_slice(&0i64.to_le_bytes());
            self.slots.extend_from_slice(&(-1i64).to_le_bytes());
            self.lengths.extend_from_slice(&0i32.to_le_bytes());
            self.selected_lengths.extend_from_slice(&0i32.to_le_bytes());
        }
        self.offsets = (0..=bucket as i32).flat_map(i32::to_le_bytes).collect();
        Ok(())
    }
}

struct ContextRows {
    decode: Option<[super::context::DecodeRows; 2]>,
    gathered: Option<[crate::shared::peer_split::context::GatheredUnit; 2]>,
    commit_limit: usize,
}

impl ContextRows {
    fn commit_bytes(&self, rank: usize, format: cuteafd_core::MlaKvLayout) -> Result<Vec<u8>> {
        ensure!(!format.is_bms(), "Kimi BMS requires ordered full-page ContextSplit commit");
        let unit = self.gathered.as_ref().and_then(|units| units.get(rank))
            .context("Kimi commit needs gathered rank metadata")?;
        let mut bytes = Vec::with_capacity(unit.commit.table.len() * 8);
        for rows in &unit.commit.table {
            let offset = rows.checked_mul(format.record_bytes() as u64)
                .context("Kimi context commit byte offset overflow")?;
            bytes.extend_from_slice(&offset.to_le_bytes());
        }
        Ok(bytes)
    }
}

/// Shared safety boundary for uniform and parity MLA metadata. A context
/// descriptor may compact addresses only after page ownership and COW checks.
pub fn validate_sequence_pages(sequences: &[SequenceRows<'_>], capacity: usize,
    slots: usize, max_context: usize, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<usize> {
    validate_sequence_pages_with_limit(sequences, capacity, slots, max_context, 64, pool)
}

pub fn validate_sequence_pages_with_limit(sequences: &[SequenceRows<'_>], capacity: usize,
    slots: usize, max_context: usize, decode_limit: usize, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<usize> {
    ensure!((1..=4096).contains(&capacity) && (1..=128).contains(&decode_limit) && slots > 0 && (1..=1_048_576).contains(&max_context)
        && pool.page_rows() == 64, "Kimi row descriptor capacity/pages");
    ensure!(!sequences.is_empty() && sequences.len() <= slots, "Kimi row descriptor sequence count");
    let rows = sequences.iter().try_fold(0usize, |n, sequence|
        n.checked_add(sequence.rows).context("Kimi row descriptor overflow"))?;
    ensure!(rows > 0 && rows <= capacity && (rows <= decode_limit || sequences.len() == 1),
        "Kimi wide prefill requires one sequence and admitted rows");
    let reserved = pool.reserved() * if pool.is_parity() { 2 } else { 1 };
    let limit = pool.capacity().checked_add(reserved).context("Kimi pool extent overflow")?;
    let mut used_slots = std::collections::BTreeSet::new();
    let mut page_users = BTreeMap::<u32, bool>::new();
    for sequence in sequences {
        ensure!(sequence.rows > 0 && sequence.slot < slots && used_slots.insert(sequence.slot),
            "Kimi sequence slots repeat or exceed admission");
        let end = sequence.start.checked_add(sequence.rows).context("Kimi row position overflow")?;
        ensure!(end <= max_context && sequence.pages.len() >= end.div_ceil(64),
            "Kimi sequence context/pages too short");
        let mut unique = std::collections::BTreeSet::new();
        for (position, &page) in sequence.pages[..end.div_ceil(64)].iter().enumerate() {
            ensure!((page as usize) < limit && page as usize >= reserved && unique.insert(page),
                "Kimi sequence page outside pool or repeated");
            ensure!(!pool.is_parity() || page as usize % 2 == position % 2,
                "Kimi sequence page parity differs from logical owner");
            let writable = position >= sequence.start / 64;
            ensure!(pool.refs(page) > 0 && (!writable || pool.refs(page) == 1),
                "Kimi write requires an allocated private page (copy shared tails first)");
            if let Some(previous_writable) = page_users.insert(page, writable) {
                ensure!(!writable && !previous_writable, "Kimi requests alias a writable page");
            }
        }
    }
    Ok(rows)
}

impl AttentionRows {
    fn add_dsa_with_limit(&mut self, sequences: &[SequenceRows<'_>], slots: usize, extent: usize,
        decode_limit: usize, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<()> {
        self.dsa = Some(DsaRows::build_with_limit(sequences, self.rows, self.width, decode_limit)?);
        if let Some(context) = self.context.as_mut().filter(|context| context.gathered.is_some()) {
            context.decode = Some([
                super::context::DecodeRows::gathered(0, sequences, extent, slots, pool)?,
                super::context::DecodeRows::gathered(1, sequences, extent, slots, pool)?]);
        }
        Ok(())
    }

    #[cfg(test)]
    fn packed(sequences: &[SequenceRows<'_>], capacity: usize, slots: usize, max_context: usize,
        pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Vec<Self>> {
        Self::packed_with_limit(sequences, capacity, slots, max_context, 64, pool)
    }

    fn packed_with_limit(sequences: &[SequenceRows<'_>], capacity: usize, slots: usize, max_context: usize,
        decode_limit: usize, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Vec<Self>> {
        ensure!(!sequences.is_empty() && sequences.len() <= slots, "Kimi packed member count");
        let mut used = std::collections::BTreeSet::new();
        let mut pages = BTreeMap::<u32, bool>::new();
        let mut total = 0usize;
        let mut members = Vec::with_capacity(sequences.len());
        for sequence in sequences {
            ensure!(used.insert(sequence.slot), "Kimi packed recurrent slot repeats");
            total = total.checked_add(sequence.rows).context("Kimi packed rows overflow")?;
            ensure!(total <= capacity, "Kimi packed rows exceed admitted unit");
            let metadata = Self::build_with_limit(std::slice::from_ref(sequence), capacity, slots, max_context, decode_limit, pool, pool.is_parity())?;
            for (index, &page) in sequence.pages[..(sequence.start + sequence.rows).div_ceil(64)].iter().enumerate() {
                let writable = index >= sequence.start / 64;
                if let Some(previous) = pages.insert(page, writable) {
                    ensure!(!previous && !writable, "Kimi packed members alias a writable page");
                }
            }
            members.push(metadata);
        }
        Ok(members)
    }

    #[cfg(test)]
    fn new(sequences: &[SequenceRows<'_>], capacity: usize, slots: usize, max_context: usize,
        pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Self> {
        Self::new_with_limit(sequences, capacity, slots, max_context, 64, pool)
    }

    fn new_with_limit(sequences: &[SequenceRows<'_>], capacity: usize, slots: usize, max_context: usize,
        decode_limit: usize, pool: &cuteafd_engine::prefix::RefPagePool) -> Result<Self> {
        ensure!((1..=4096).contains(&capacity) && (1..=cuteafd_core::concurrency::state_slots(cuteafd_core::concurrency::MAX_CONCURRENCY) as usize).contains(&slots)
            && (1..=1_048_576).contains(&max_context), "Kimi row descriptor capacity");
        Self::build_with_limit(sequences, capacity, slots, max_context, decode_limit, pool, false)
    }

    #[cfg(test)]
    fn build(sequences: &[SequenceRows<'_>], capacity: usize, slots: usize, max_context: usize,
        pool: &cuteafd_engine::prefix::RefPagePool, gathered: bool) -> Result<Self> {
        Self::build_with_limit(sequences, capacity, slots, max_context, 64, pool, gathered)
    }

    fn build_with_limit(sequences: &[SequenceRows<'_>], capacity: usize, slots: usize, max_context: usize,
        decode_limit: usize, pool: &cuteafd_engine::prefix::RefPagePool, gathered: bool) -> Result<Self> {
        ensure!(pool.page_rows() == 64 && (!gathered || pool.is_parity()), "Kimi row ownership mode differs");
        let rows = validate_sequence_pages_with_limit(sequences, capacity, slots, max_context, decode_limit, pool)?;
        let gathered = pool.is_parity() && (gathered || rows > decode_limit);
        ensure!(!gathered || sequences.len() == 1, "Kimi gathered prefill isolates one member");
        let per_query = rows <= decode_limit && !gathered;
        let width = max_context.div_ceil(64);
        let requests = if per_query { rows } else { 1 };
        let commit_limit = capacity.div_ceil(64) + 1;
        let context = if !pool.is_parity() { None } else if gathered {
            let sequence = &sequences[0];
            let geometry = crate::shared::peer_split::context::GatheredPrefill {
                page_rows: 64, row_bytes: 1, extent: max_context };
            // Record width is bound when staging, not guessed by page metadata.
            let units = [geometry.unit(0, sequence.pages, sequence.start, sequence.start, rows, commit_limit)?,
                geometry.unit(1, sequence.pages, sequence.start, sequence.start, rows, commit_limit)?];
            Some(ContextRows { decode: None, gathered: Some(units), commit_limit })
        } else {
            Some(ContextRows { decode: Some([super::context::DecodeRows::with_decode_limit(0, sequences, max_context, slots, pool, decode_limit)?,
                super::context::DecodeRows::with_decode_limit(1, sequences, max_context, slots, pool, decode_limit)?]), gathered: None, commit_limit })
        };
        let mut metadata = Self { rows, sequences: sequences.len(), width,
            kda_slots: Vec::with_capacity(rows * 4), kda_first: Vec::with_capacity(rows * 4),
            mla_slots: Vec::with_capacity(rows * 8), page_table: vec![0; requests * width * 4],
            lengths: Vec::with_capacity(requests * 4), offsets: Vec::with_capacity((requests + 1) * 4), context,
            dsa: None };
        let mut row = 0;
        metadata.offsets.extend_from_slice(&0i32.to_le_bytes());
        for sequence in sequences {
            let end = sequence.start + sequence.rows;
            let pages = &sequence.pages[..end.div_ceil(64)];
            let first = row;
            for offset in 0..sequence.rows {
                metadata.kda_slots.extend_from_slice(&(sequence.slot as i32).to_le_bytes());
                metadata.kda_first.extend_from_slice(&(first as i32).to_le_bytes());
                let position = sequence.start + offset;
                let physical = if pool.is_parity() { position as i64 }
                    else { i64::from(pages[position / 64]) * 64 + (position % 64) as i64 };
                metadata.mla_slots.extend_from_slice(&physical.to_le_bytes());
                if per_query {
                    metadata.lengths.extend_from_slice(&((position + 1) as i32).to_le_bytes());
                    metadata.offsets.extend_from_slice(&((row + 1) as i32).to_le_bytes());
                    for (j, page) in pages.iter().enumerate() {
                        let at = (row * width + j) * 4;
                        let page = if pool.is_parity() { j as u32 } else { *page };
                        metadata.page_table[at..at + 4].copy_from_slice(&page.to_le_bytes());
                    }
                }
                row += 1;
            }
            if !per_query {
                metadata.lengths.extend_from_slice(&(end as i32).to_le_bytes());
                metadata.offsets.extend_from_slice(&(rows as i32).to_le_bytes());
                for (j, page) in pages.iter().enumerate() {
                    let page = if pool.is_parity() { j as u32 } else { *page };
                    metadata.page_table[j * 4..j * 4 + 4].copy_from_slice(&page.to_le_bytes());
                }
            }
        }
        Ok(metadata)
    }

    fn check_layout(&self, layout: &LaneLayout) -> Result<()> {
        ensure!(self.rows <= layout.unit && self.width == layout.max_context.div_ceil(64),
            "Kimi metadata differs from admitted row capacity/page stride");
        for (name, bytes) in self.uploads().into_iter().chain(self.dsa.iter().flat_map(DsaRows::uploads)) {
            let (_, capacity) = layout.metadata_extent(name, 0)?;
            ensure!(bytes.len() <= capacity, "Kimi metadata exceeds admitted operand {name}");
        }
        Ok(())
    }

    fn uploads(&self) -> [(&'static str, &[u8]); 6] {
        [("KDA slots", &self.kda_slots), ("KDA first", &self.kda_first), ("MLA slots", &self.mla_slots),
            ("MLA page table", &self.page_table), ("MLA lengths", &self.lengths), ("MLA query offsets", &self.offsets)]
    }

    /// Pads unpacked decode/verify attention tables from `self.rows` (live) to `bucket`,
    /// preserving `self.rows == live` while masking inactive tail rows `live..bucket`:
    /// - KDA: `slots = -1` pad sentinel (skips all state & replay writes) and `seq_first = row`
    ///   (keeps live rows contiguous with unchanged `seq_first`).
    /// - MLA: `slots = -1`, `lengths = 0`, monotonic singleton `cu_seqlens_q = 0..=bucket`
    ///   (`page_table` stays at `live * width * 4` bytes because tail rows have `lengths = 0`
    ///   and `*live_rows_ptr = live` exits early, avoiding `64 KiB/row` dead H2D).
    /// - DSA (when present): delegates to [`DsaRows::pad_to_bucket`].
    pub(super) fn pad_to_bucket(&mut self, bucket: usize, decode_limit: usize) -> Result<()> {
        let live = self.rows;
        ensure!(live > 0 && bucket >= live && bucket <= decode_limit,
            "Kimi attention bucket padding extent {live}..={bucket} (limit {decode_limit})");
        ensure!(self.lengths.len() == live * 4 && self.offsets.len() == (live + 1) * 4,
            "Kimi attention bucket padding requires unpacked per-query decode metadata");
        if bucket == live {
            return Ok(());
        }
        let extra = bucket - live;
        self.kda_slots.reserve(extra * 4);
        self.kda_first.reserve(extra * 4);
        self.mla_slots.reserve(extra * 8);
        self.lengths.reserve(extra * 4);
        for row in live..bucket {
            let masked = crate::shared::decode_graph::masked_row(row);
            self.kda_slots.extend_from_slice(&masked.state_slot.to_le_bytes());
            self.kda_first.extend_from_slice(&masked.seq_first.to_le_bytes());
            self.mla_slots.extend_from_slice(&masked.kv_slot.to_le_bytes());
            self.lengths.extend_from_slice(&masked.cache_length.to_le_bytes());
        }
        self.offsets = (0..=bucket as i32).flat_map(i32::to_le_bytes).collect();
        if let Some(dsa) = self.dsa.as_mut() {
            dsa.pad_to_bucket(live, bucket)?;
        }
        Ok(())
    }
}

/// Zero-waste `*live_rows_ptr` variant of [`crate::shared::dense_trellis::retain_partial`].
fn retain_partial_live(
    narrow: &cuteafd_ffi::F32Bf16Narrow<'_>,
    source: CuteafdDeviceBuffer,
    destination: CuteafdDeviceBuffer,
    rows: usize,
    width: usize,
    live_rows_ptr: *const u32,
    stream: *mut std::ffi::c_void,
) -> Result<()> {
    let count = rows.checked_mul(width).filter(|&n| n > 0).context("Kimi retained partial extent overflow")?;
    if live_rows_ptr.is_null() {
        return crate::shared::dense_trellis::retain_partial(narrow, source, destination, count, stream);
    }
    ensure!(live_rows_ptr as usize % 4 == 0, "Kimi retained partial unaligned live_rows_ptr");
    let input_bytes = count.checked_mul(4).context("Kimi retained partial F32 byte overflow")?;
    let output_bytes = count.checked_mul(2).context("Kimi retained partial BF16 byte overflow")?;
    ensure!(source.device_id >= 0 && destination.device_id == source.device_id,
        "Kimi retained partial device mismatch");
    for (buffer, bytes, alignment) in [(source, input_bytes, 4usize), (destination, output_bytes, 2usize)] {
        ensure!(buffer.flags == 0 && !buffer.ptr.is_null() && buffer.ptr as usize % alignment == 0
            && buffer.bytes >= bytes && (buffer.ptr as usize).checked_add(bytes).is_some(),
            "Kimi retained partial extent/alignment");
    }
    let src = source.ptr as usize;
    let dst = destination.ptr as usize;
    ensure!(src + input_bytes <= dst || dst + output_bytes <= src, "Kimi retained partial aliases accumulator");
    // SAFETY: checked distinct typed extents, device match, and aligned live_rows_ptr;
    // the serialized lane orders the producer and retains both owners until stream drain.
    unsafe { narrow.launch_live(source.ptr, destination.ptr, rows, width, live_rows_ptr, stream) }
}

/// Head handles/workspaces are lane-local: independent compute streams must
/// never enqueue concurrent work through the same cuBLAS handle or workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IoLayout {
    rank: usize,
    ranks: usize,
    rows: usize,
    decode_rows: usize,
    hidden: usize,
    vocab: usize,
    core_head: bool,
}

impl IoLayout {
    pub fn new(cfg: &KimiK3Config, rank: usize, rows: usize) -> Result<Self> {
        Self::for_ranks(cfg, rank, rows, &Default::default(), 2)
    }

    pub fn for_ranks(cfg: &KimiK3Config, rank: usize, rows: usize,
        core: &cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory, ranks: usize) -> Result<Self> {
        Self::for_ranks_rows(cfg, rank, rows, core, ranks, 64)
    }

    pub fn for_ranks_rows(cfg: &KimiK3Config, rank: usize, rows: usize,
        core: &cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory, ranks: usize, decode_rows: usize) -> Result<Self> {
        ensure!(cfg.hidden == 7168 && cfg.vocab_size == 163840, "Kimi native IO hidden/vocabulary geometry");
        ensure!(matches!(ranks, 1 | 2) && rank < ranks
            && (1..=cuteafd_loader_kimi_k3::families::kimi_k3::allocation::LANE_ROWS_MAX).contains(&rows)
            && (1..=128).contains(&decode_rows),
            "Kimi IO rank/row geometry");
        Ok(Self { rank, ranks, rows, decode_rows, hidden: cfg.hidden, vocab: cfg.vocab_size,
            core_head: rank == ranks - 1 && core.compact_head() })
    }

    pub fn with_core(cfg:&KimiK3Config,rank:usize,rows:usize,
        core:&cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory)->Result<Self> {
        Self::for_ranks(cfg, rank, rows, core, 2)
    }

    fn logit_rows(&self) -> usize {
        self.rows.min(self.decode_rows)
    }

    fn extents(&self) -> [usize; 3] {
        cuteafd_loader_kimi_k3::families::kimi_k3::allocation::io_extents_with_logits(
            self.vocab, self.rank, self.rows, self.logit_rows(), self.core_head, self.ranks).expect("validated token IO owners")
    }

    pub fn demand(&self, lane: usize) -> Result<Demand> {
        ensure!(lane < 2, "Kimi IO lane outside admission");
        Ok(Demand::new(self.rank as u8, Category::Workspace, format!("Kimi lane {lane} token IO"),
            self.extents().into_iter().sum::<usize>() as u64, Basis::Exact))
    }

    pub(super) fn allocate<'a>(&self, device: Device<'a>, stream: Rc<Stream<'a>>,
        weights: Rc<GlobalWeights<'a>>) -> Result<TokenIo<'a>> {
        ensure!(stream.device.id == device.id && std::ptr::eq(stream.device.library, device.library),
            "Kimi IO stream differs from admitted lane device");
        weights.check_device(device)?;
        ensure!((weights.core_head.is_some() || weights.fp8_head.is_some()) == self.core_head,"Kimi head storage differs from admitted IO format");
        if self.rank == 0 { weights.buffer("embedding")?; }
        if self.rank == self.ranks - 1 && !self.core_head { weights.buffer("head")?; }
        let [ids, logits, workspace] = self.extents();
        let allocate = |bytes| -> Result<Option<Allocation<'a>>> {
            if bytes == 0 { return Ok(None); }
            let allocation = Allocation::new(device, bytes, Tag::workspace("kimi/token-io"))?;
            ensure!(allocation.buffer.bytes == bytes && allocation.buffer.device_id == device.id,
                "Kimi IO allocation differs from admitted extent/device");
            Ok(Some(allocation))
        };
        let ids = allocate(ids)?;
        let logits = allocate(logits)?;
        let workspace = allocate(workspace)?;
        let head = workspace.as_ref().map(|workspace| device.own(|| {
            // SAFETY: lane-local workspace remains after the head and all stream readers drain.
            unsafe { device.library.vocabulary_head_rows(workspace.buffer.ptr, self.hidden as u32,
                self.rows.min(64) as u32, self.vocab as u32, crate::shared::target_head::TargetHead::configured().native_mode()) }
        })).transpose()?;
        Ok(TokenIo { stream, head, workspace, ids, logits, weights, layout: self.clone() })
    }
}

pub struct TokenIo<'a> {
    stream: Rc<Stream<'a>>,
    head: Option<DeviceOwner<'a, VocabularyHead<'a>>>,
    workspace: Option<Allocation<'a>>,
    ids: Option<Allocation<'a>>,
    logits: Option<Allocation<'a>>,
    weights: Rc<GlobalWeights<'a>>,
    layout: IoLayout,
}

impl Drop for TokenIo<'_> {
    fn drop(&mut self) { self.stream.drain_or_abort("Kimi token IO readers"); }
}

impl TokenIo<'_> {

    pub(super) fn check_lane(&self, local: &LocalLane<'_>, rank: usize) -> Result<()> {
        ensure!(self.layout.rank == rank && self.layout.rows == local.rows()
            && Rc::ptr_eq(&self.stream, local.stream()) && Rc::ptr_eq(&self.weights, &local.global),
            "Kimi token IO differs from exact admitted local lane/global owner");
        Ok(())
    }

    pub fn embed(&self, tokens: &[u32], output: CuteafdDeviceBuffer) -> Result<()> {
        ensure!(self.layout.rank == 0 && !tokens.is_empty() && tokens.len() <= self.layout.rows
            && tokens.iter().all(|&id| (id as usize) < self.layout.vocab), "Kimi embedding row/token outside admission");
        let bytes = tokens.len() * self.layout.hidden * 2;
        ensure!(output.device_id == self.stream.device.id && !output.ptr.is_null() && output.bytes >= bytes,
            "Kimi embedding output extent/device");
        let ids = self.ids.as_ref().ok_or_else(|| anyhow::anyhow!("Kimi entry token IDs absent"))?.buffer;
        let table = self.weights.buffer("embedding")?;
        let output = view(output, 0, bytes)?;
        io_disjoint(output, ids)?;
        io_disjoint(output, table)?;
        let data = tokens.iter().flat_map(|id| id.to_le_bytes()).collect::<Vec<_>>();
        self.stream.device.run(|| {
            // SAFETY: ordered staging retains host data; this owner retains IDs, table and stream.
            unsafe { self.stream.device.library.copy_h2d_ordered(ids, &data, self.stream.raw)?; }
            // SAFETY: checked IDs, table and output extents; caller retains output through the lane drain.
            unsafe { self.stream.device.library.cuda_embedding_lookup_bf16_async(table, ids, output,
                tokens.len(), self.layout.vocab, self.layout.hidden, self.stream.raw) }
        })
    }

    pub fn inject_media(&self,media:&cuteafd_engine::media::RequestMedia,start:usize,rows:usize,
        offset:usize,output:CuteafdDeviceBuffer,scratch:CuteafdDeviceBuffer)->Result<()> {
        let end=start.checked_add(rows).context("Kimi media span extent")?;
        if media.needed(start,end).next().is_none(){return Ok(());}
        let mut chunk=cuteafd_engine::media::MediaChunk::default();media.write_chunk(start,end,&mut chunk)?;
        let output=view(output,offset*self.layout.hidden*2,rows*self.layout.hidden*2)?;
        let ids=self.ids.as_ref().context("Kimi image injection IDs absent")?.buffer;
        crate::shared::vision::still::inject(&self.stream,&chunk,scratch,ids,output,rows,self.layout.hidden)
    }

    /// Wide scoring retains all admitted outputs, but reuses the ordinary
    /// 64-row head/scratch on the same stream for each output span.
    pub fn project(&self, input: CuteafdDeviceBuffer, rows: usize, local:&LocalLane<'_>) -> Result<CuteafdDeviceBuffer> {
        ensure!(self.layout.rank == self.layout.ranks - 1 && (1..=self.layout.logit_rows()).contains(&rows),
            "Kimi head rows exceed admitted IO capacity");
        self.check_lane(local,self.layout.rank)?;
        let logits = self.logits.as_ref().context("Kimi terminal logits absent")?.buffer;
        let output = view(logits, 0, rows * self.layout.vocab * 4)?;
        for first in (0..rows).step_by(64) {
            let count = (rows - first).min(64);
            let input = view(input, first * self.layout.hidden * 2, count * self.layout.hidden * 2)?;
            let output = view(output, first * self.layout.vocab * 4, count * self.layout.vocab * 4)?;
            self.project_span(input, output, count, local)?;
        }
        Ok(output)
    }

    fn project_span(&self, input: CuteafdDeviceBuffer, logits: CuteafdDeviceBuffer,
        rows: usize, local: &LocalLane<'_>) -> Result<()> {
        if let Some(weight) = &self.weights.fp8_head {
            let head = local.programs.core.as_ref().and_then(|programs| programs.fp8_head.as_ref())
                .context("Kimi block FP8 head not resolved")?;
            let scratch = local.lane.buffer("native attention FP8 scratch")?;
            return self.stream.device.run(|| head.launch(rows, input, weight, logits, scratch, self.stream.raw));
        }
        if let Some(weight)=&self.weights.core_head {
            let programs=local.programs.core.as_ref().context("K6 head programs not resolved")?;
            let scratch=local.lane.core.as_ref().context("K6 head scratch not admitted")?;
            self.stream.device.run(||programs.projection(weight)?.local(rows,input,weight,scratch,logits,self.stream.raw))?;
            return Ok(());
        }
        let head = self.head.as_ref().ok_or_else(|| anyhow::anyhow!("Kimi terminal head absent"))?;
        ensure!(input.device_id == self.stream.device.id && !input.ptr.is_null()
            && input.bytes >= rows * self.layout.hidden * 2, "Kimi head input extent/device");
        let weight = self.weights.buffer("head")?;
        let input = view(input, 0, rows * self.layout.hidden * 2)?;
        io_disjoint(input, logits)?;
        io_disjoint(input, weight)?;
        let workspace = self.workspace.as_ref().ok_or_else(|| anyhow::anyhow!("Kimi terminal head workspace absent"))?;
        io_disjoint(input, workspace.buffer)?;
        self.stream.device.run(|| {
            // SAFETY: checked live input and rank-local weight/logits; the lane-local handle
            // and workspace remain owned until the stream drains. Caller retains input.
            unsafe { crate::shared::target_head::launch(crate::shared::target_head::TargetHead::configured(),
                head.get(), input.ptr.cast_const(), weight.ptr.cast_const(), logits.ptr.cast(), rows, self.stream.raw) }
        })?;
        Ok(())
    }
}

fn io_disjoint(a: CuteafdDeviceBuffer, b: CuteafdDeviceBuffer) -> Result<()> {
    let start_a = a.ptr as usize;
    let start_b = b.ptr as usize;
    let end_a = start_a.checked_add(a.bytes).ok_or_else(|| anyhow::anyhow!("Kimi IO address overflow"))?;
    let end_b = start_b.checked_add(b.bytes).ok_or_else(|| anyhow::anyhow!("Kimi IO address overflow"))?;
    ensure!(a.device_id == b.device_id && start_a != 0 && start_b != 0
        && (end_a <= start_b || end_b <= start_a), "Kimi IO operands overlap or differ in device");
    Ok(())
}

/// Which export each op waits on.
pub const PENDING: &[(&str, &str)] = &[
    ("residual_mix", "W8 shared residual mixer"),
    ("norm", "W8/W9 RMSNorm at hidden 7168 (fused with the residual mix)"),
    ("kda", "W6 exports kimik3_kda_m64 (decode/verify, replay), kimik3_kda_m4096 (prefill) and kimik3_kda_commit; \
        their output is the head-local gated norm, then o_proj by columns and the TP2 partial-sum meet (W9 binding)"),
    ("mla", "W7 NoPE MLA producer/dense attention/gated output exports and mla::Mla caller; W9 binds owned cache/weights and TP2 meet"),
    ("dense_ffn", "W8 Situ dense FFN"),
    ("route", "W5 sigmoid router E896/K16, scale 1.0"),
    ("latent_down", "W9 BF16 GEMM 7168->3584"),
    ("experts", "W4 EXL3 kimik3:exl3-k23 packages + W5 reducer width 3584"),
    ("latent_up", "W9 RMSNorm(3584) + BF16 GEMM 3584->7168"),
    ("shared_ffn", "W8 Situ shared FFN (TP2 over intermediate 6144)"),
    ("add", "W9 BF16 add (fused into the next mix)"),
];

/// The not-yet-bound coordinator backend.
pub struct Pending;

fn pending<T>(op: &str) -> Result<T> {
    let owner = PENDING.iter().find(|(name, _)| *name == op).map_or("unassigned", |(_, owner)| owner);
    bail!("Kimi K3 {op}: no coordinator export bound yet ({owner}; #273)")
}

impl Ops for Pending {
    type Rows = Plane;
    fn residual_mix(&mut self, _: MixSite, _: &[&Plane], _: &Plane) -> Result<Plane> { pending("residual_mix") }
    fn norm(&mut self, _: Option<usize>, _: bool, _: &Plane) -> Result<Plane> { pending("norm") }
    fn kda(&mut self, _: usize, _: &Plane) -> Result<Plane> { pending("kda") }
    fn mla(&mut self, _: usize, _: &Plane) -> Result<Plane> { pending("mla") }
    fn dense_ffn(&mut self, _: usize, _: &Plane) -> Result<Plane> { pending("dense_ffn") }
    fn route(&mut self, _: usize, _: &Plane) -> Result<Vec<Routes>> { pending("route") }
    fn latent_down(&mut self, _: usize, _: &Plane) -> Result<Plane> { pending("latent_down") }
    fn experts(&mut self, _: usize, _: &Plane, _: &[Routes]) -> Result<Plane> { pending("experts") }
    fn latent_up(&mut self, _: usize, _: &Plane) -> Result<Plane> { pending("latent_up") }
    fn shared_ffn(&mut self, _: usize, _: &Plane) -> Result<Plane> { pending("shared_ffn") }
    fn add(&mut self, _: &Plane, _: &Plane) -> Result<Plane> { pending("add") }
}

#[cfg(test)]
mod packing_inventory_tests {
    use super::*;
    use crate::shared::prefill_packing::ProgramRows::{PackedRows, SequenceLocal};

    fn fp8() -> KvFormats { KvFormats::new(cuteafd_core::MlaKvLayout::Fp8, DraftKv::Absent).unwrap() }

    #[test]
    fn installed_kimi_programs_equal_runtime_required_packing_inventory() -> Result<()> {
        let path = cuteafd_core::paths::placement_inputs_manifest()
            .context("CuteAFD builds root unavailable")?;
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
        let programs = manifest["programs"].as_array().context("installed program inventory")?;
        let entries = programs.iter().map(|program| Ok((program["name"].as_str()
            .context("installed program name")?, &program["geometry"]))).collect::<Result<Vec<_>>>()?;
        for core in [false, true] {
            let metadata = core.then_some(&manifest["families"]["dense_trellis_k6"]);
            let catalogue = packing_inventory_with_manifest(metadata, &[], entries.iter().copied())?;
            let required = packing_programs(entries.iter().map(|&(name, _)| name), core, fp8())
                .collect::<std::collections::BTreeSet<_>>();
            ensure!(!required.is_empty(), "installed Kimi program group is empty");
            // The filter drops none of a BF16 or FP8 launch's record programs, and keeps unlisted ones.
            for format in [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8] {
                for name in cuteafd_loader_kimi_k3::families::kimi_k3::records::record_programs(format) {
                    assert!(!packing_program(&name, core) || required.contains(name.as_str()), "{name} (core={core})");
                }
            }
            assert!(classify_packing_inventory(packing_programs(entries.iter().map(|&(name, _)| name)
                .chain(["kimik31_sparse_mla_m64_i8"]), core, fp8()), &catalogue).is_err());
            let classified = classify_packing_inventory(required.iter().copied(), &catalogue)?;
            assert_eq!(required, classified.iter().map(|(name, _)| *name).collect(),
                "installed Kimi required/classified program sets differ (core={core})");
            let roles = classified.into_iter().collect::<BTreeMap<_, _>>();
            for candidates in 2..=9 {
                let name = format!("kimik3_attn_res_stream_c{candidates}");
                assert_eq!(roles.get(name.as_str()), Some(&PackedRows), "{name}");
                let missing = catalogue.iter().filter(|(entry, _)| entry != &name)
                    .cloned().collect::<Vec<_>>();
                assert!(classify_packing_inventory(required.iter().copied(), &missing).is_err(),
                    "an unclassified export must fail the gate: {name}");
            }
        }
        Ok(())
    }

    #[test]
    fn installed_kimi_packing_is_unchanged_by_integer_record_exports() -> Result<()> {
        let path = cuteafd_core::paths::placement_inputs_manifest()
            .context("CuteAFD builds root unavailable")?;
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
        // Without and with every integer-record program; `manifest` above is the publication.
        let (baseline, full) = cuteafd_loader_kimi_k3::plan::testing::kimi_record_manifests(&manifest);
        let entries = baseline["programs"].as_array().context("installed program inventory")?.iter()
            .map(|program| Ok((program["name"].as_str().context("installed program name")?, &program["geometry"])))
            .collect::<Result<Vec<_>>>()?;
        let published = entries.iter().map(|&(name, _)| name).collect::<Vec<_>>();
        let mixed = full["programs"].as_array().unwrap().iter()
            .map(|program| program["name"].as_str().unwrap()).collect::<Vec<_>>();
        for core in [false, true] {
            let metadata = core.then_some(&manifest["families"]["dense_trellis_k6"]);
            let catalogue = packing_inventory_with_manifest(metadata, &[], entries.iter().copied())?;
            assert!(classify_packing_inventory(packing_programs(mixed.iter().copied(), core, fp8()), &catalogue).is_ok(),
                "an integer record export stops a BF16 or FP8 launch (core={core})");
            assert_eq!(classify_packing_inventory(packing_programs(mixed.iter().copied(), core, fp8()), &catalogue)?,
                classify_packing_inventory(published.iter().copied().filter(|name| packing_program(name, core)),
                    &catalogue)?,
                "today's packing inventory changed (core={core})");
            // Without the exclusion, they do stop it; anything not listed still does.
            assert!(classify_packing_inventory(mixed.iter().copied().filter(|name| packing_program(name, core)),
                &catalogue).is_err());
            for name in ["kimik3_new_projection", "kimik3_dense_mla_decode_i2_m64", "kimik31_sparse_mla_m64_i8",
                "kimik3_mla_draft_producer_i4_m64"] {
                assert!(classify_packing_inventory(packing_programs(published.iter().copied().chain([name]), core, fp8()),
                    &catalogue).is_err(), "{name} (core={core})");
            }
        }
        Ok(())
    }

    /// What the real startup helpers read from one built library and its manifest, with no GPU.
    #[derive(Debug)]
    struct LibraryFacts {
        integer: std::collections::BTreeSet<String>,
        /// `coordinator_packing_cap` without and with a compact core.
        packing_caps: [usize; 2],
        charged: Vec<cuteafd_loader_placement::placement::ProgramSet>,
    }

    fn built_library_facts(library: &str, manifest: &str) -> Result<LibraryFacts> {
        let input = |key: &str| std::env::var_os(key).map(std::path::PathBuf::from)
            .with_context(|| format!("set {key} to a built Kimi library or its manifest"));
        // SAFETY: the caller names a trusted library and the manifest built with it; nothing is launched.
        let native = unsafe { cuteafd_ffi::NativeLibrary::load(input(library)?)? };
        // An explicit SM count: a CPU-only run has no device to ask.
        let programs = native.programs()?.with_manifest_for_sms(&input(manifest)?, 188)?;
        let listed = cuteafd_loader_kimi_k3::families::kimi_k3::records::integer_record_programs();
        let packing_caps = [coordinator_packing_cap(&programs, false, 4096, &[], fp8())?,
            coordinator_packing_cap(&programs, true, 4096, &[], fp8())?];
        let catalogue = packing_inventory(None, &[])?;
        assert!(classify_packing_inventory(packing_programs(programs.names().chain(["kimik3_new_projection"]), false, fp8()),
            &catalogue).is_err(), "an unlisted program (labelled test data) must still stop a launch");
        let mut charged = Vec::new();
        for is_k31 in [false, true] {
            for has_split_core in [false, true] {
                for gpus in [1usize, 2] {
                    for decode_rows in [64usize, 128] {
                        let set = super::super::startup::charged_programs(
                            fp8(),
                            programs.names(),
                            cuteafd_loader_kimi_k3::families::kimi_k3::records::ProgramChargeScope {
                                is_k31,
                                has_split_core,
                                gpus,
                                decode_rows,
                            },
                            &[],
                        )?;
                        for name in &set.names {
                            ensure!(programs.contains(name),
                                "selected Kimi program {name} is absent from built library for is_k31={is_k31} split={has_split_core} gpus={gpus} rows={decode_rows}");
                        }
                        charged.push(set);
                    }
                }
            }
        }
        Ok(LibraryFacts {
            integer: programs.names().filter(|name| listed.contains(*name)).map(str::to_owned).collect(),
            packing_caps,
            charged,
        })
    }

    /// Control only: shows that the helpers can read a real table without a GPU. It says nothing
    /// about integer exports, and not that startup calls the helpers.
    #[test]
    #[ignore = "control only: requires CUTEAFD_CONTROL_NATIVE_LIB and CUTEAFD_CONTROL_PROGRAM_MANIFEST of a built Kimi library; CPU only"]
    fn built_control_library_is_read_without_a_gpu() -> Result<()> {
        let control = built_library_facts("CUTEAFD_CONTROL_NATIVE_LIB", "CUTEAFD_CONTROL_PROGRAM_MANIFEST")?;
        assert!(control.integer.is_empty(), "a control library has no integer records: {:?}", control.integer);
        assert!(control.charged.iter().all(|set| !set.names.is_empty()), "no Kimi programs in the control library");
        println!("control: packing caps {:?}, charged (programs, bytes) {:?}", control.packing_caps,
            control.charged.iter().map(|set| (set.names.len(), set.module_bytes())).collect::<Vec<_>>());
        Ok(())
    }

    /// The mixed-set check for the exact library proposed for publishing, beside a control built
    /// from the same source without integer records. It does not show that startup calls the helpers.
    #[test]
    #[ignore = "requires the proposed mixed Kimi library and its control: CUTEAFD_{MIXED,CONTROL}_{NATIVE_LIB,PROGRAM_MANIFEST} and CUTEAFD_MIXED_MLA_RECORDS (e.g. i8,i4:i8); CPU only"]
    fn built_mixed_library_keeps_the_control_packing_and_charge() -> Result<()> {
        use cuteafd_core::MlaKvLayout;
        let records = std::env::var("CUTEAFD_MIXED_MLA_RECORDS").context("set CUTEAFD_MIXED_MLA_RECORDS")?
            .split(',').map(|record| Ok(record.parse::<MlaKvLayout>()?)).collect::<Result<Vec<_>>>()?;
        ensure!(!records.is_empty() && records.iter().all(|record| record.int().is_some()),
            "the mixed library must be checked for integer records, not {records:?}");
        let expected = records.iter().flat_map(|record|
            cuteafd_loader_kimi_k3::families::kimi_k3::records::record_programs(*record)).collect();
        let mixed = built_library_facts("CUTEAFD_MIXED_NATIVE_LIB", "CUTEAFD_MIXED_PROGRAM_MANIFEST")?;
        assert!(!mixed.integer.is_empty(), "the mixed library has no integer programs");
        assert_eq!(mixed.integer, expected, "the mixed library must export exactly the named records' programs");
        let control = built_library_facts("CUTEAFD_CONTROL_NATIVE_LIB", "CUTEAFD_CONTROL_PROGRAM_MANIFEST")?;
        assert!(control.integer.is_empty(), "a control library has no integer records: {:?}", control.integer);
        assert_eq!(mixed.packing_caps, control.packing_caps, "an integer record changed the packing cap");
        assert_eq!(mixed.charged, control.charged, "an integer record is charged");
        Ok(())
    }

    /// The installed package, and the same one with programs only V4.1 runs: one launch of at most 128 rows, two of any.
    fn with_v41_programs() -> Result<[serde_json::Value; 2]> {
        let path = cuteafd_core::paths::placement_inputs_manifest().context("CuteAFD builds root unavailable")?;
        let installed: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
        let mut package = installed.clone();
        let added = [("v41_wo_a_decode_k5_s8", 128, serde_json::json!({"bits": 5, "splits": 8})),
            ("v41_h128_ingress_bf16", 4096, serde_json::json!({})),
            ("v41_prefill_a16_k5_s1_bf16", 4096, serde_json::json!({"bits": 5, "side": 1, "out_f32": false}))];
        package["families"]["dense_trellis_k6"]["v41_programs"] = added.iter().map(|(name, ..)| *name).collect();
        let programs = package["programs"].as_array_mut().context("programs")?;
        programs.retain(|program| !program["name"].as_str().is_some_and(|name| name.starts_with("dense_trellis_k6_v41_")));
        let slice = programs.iter().find(|program| program["name"] == "dense_trellis_k6_trellis_v41_o_a_slice_mul1_k5")
            .context("slice program")?.clone();
        for (name, rows, geometry) in added {
            let mut program = slice.clone();
            program["name"] = format!("dense_trellis_k6_{name}").into();
            program["capacity_rows"] = rows.into();
            program["geometry"] = geometry;
            programs.push(program);
        }
        Ok([installed, package])
    }

    #[test]
    fn v41s_own_programs_change_neither_kimis_row_cap_nor_its_context() -> Result<()> {
        let cfg = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(
            &cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let mut seen = Vec::new();
        for package in with_v41_programs()? {
            fixture.register_programs(&library, package["programs"].as_array().context("programs")?)?;
            let planned = cuteafd_loader_kimi_k3::families::kimi_k3::context::ContextLayout::from_manifest_for_config_rows(
                &package, cuteafd_core::MlaKvLayout::Fp8, 262_144, 2752, 3, &cfg, 64)?;
            let programs = library.programs()?.with_manifest_value_for_sms(package, 188)?;
            let runtime = super::super::context::Programs::layout_rows(&programs,
                cuteafd_core::MlaKvLayout::Fp8, 262_144, 2752, 3, &cfg, 64)?;
            assert_eq!(runtime, planned);
            seen.push(([false, true].map(|core| coordinator_packing_cap(&programs, core, 4096, &[], fp8()).unwrap()), planned));
        }
        assert_eq!(seen[0], seen[1]);
        Ok(())
    }

    #[test]
    fn shared_trellis_egress_is_classified_without_a_kimi_policy() -> Result<()> {
        let core = serde_json::json!({"row_policies": []});
        let name = "dense_trellis_k6_trellis_output_n2304_f32";
        let mut geometry = serde_json::json!({"features": 2304, "output_dtype": "f32",
            "max_rows": 4096, "exact_row_cap": 2147483647});
        assert!(packing_program(name, true));
        let catalogue = packing_inventory_with_manifest(Some(&core), &[], [(name, &geometry)])?;
        assert_eq!(classify_packing_inventory([name], &catalogue)?, [(name, PackedRows)]);

        geometry["features"] = 2048.into();
        let catalogue = packing_inventory_with_manifest(Some(&core), &[], [(name, &geometry)])?;
        assert!(classify_packing_inventory([name], &catalogue).is_err());
        Ok(())
    }

    #[test]
    fn static_row_policies_are_classified_and_unlisted_or_malformed_static_exports_fail_closed() -> Result<()> {
        let ergo: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/plan/fixtures/ergo-sm120-static-trellis.json"
        ))?;
        let core = &ergo["families"]["dense_trellis_k6"];
        let entries = ergo["programs"].as_array().context("ergo fixture programs")?.iter()
            .map(|p| Ok((p["name"].as_str().context("ergo program name")?, &p["geometry"])))
            .collect::<Result<Vec<_>>>()?;
        let names: Vec<&str> = entries.iter().map(|&(name, _)| name).collect();
        assert!(names.contains(&"dense_trellis_k6_trellis_input_k32768_bf16"));
        assert_eq!(names.iter().filter(|name| name.starts_with("dense_trellis_k6_trellis_ergo_") && name.ends_with("_static")).count(), 20);

        let catalogue = packing_inventory_with_manifest(Some(core), &[], entries.iter().copied())?;
        let classified = classify_packing_inventory(names.iter().copied(), &catalogue)?;
        assert_eq!(classified.len(), names.len());
        assert!(classified.iter().all(|(_, role)| *role == PackedRows));

        // Fail closed when a static program is not declared in static_row_policies.
        assert!(classify_packing_inventory(
            names.iter().copied().chain(["dense_trellis_k6_trellis_ergo_unlisted_mul1_static"]),
            &catalogue
        ).is_err());

        // Fail closed when static_row_policies is absent (reproduces v9.0.0-rc1 bug if omitted).
        let without_static = serde_json::json!({"row_policies": []});
        let no_static_cat = packing_inventory_with_manifest(Some(&without_static), &[], entries.iter().copied())?;
        assert!(classify_packing_inventory(names.iter().copied(), &no_static_cat).is_err());

        // Fail closed on non-array static_row_policies.
        for bad in [serde_json::json!(null), serde_json::json!({}), serde_json::json!("bad")] {
            let malformed = serde_json::json!({"row_policies": [], "static_row_policies": bad});
            assert!(packing_inventory(Some(&malformed), &[]).is_err(), "accepted malformed static_row_policies {bad}");
        }

        // Fail closed if a static_row_policies entry declares fused, a8, or grouped programs.
        let mut with_fused = core.clone();
        with_fused["static_row_policies"][10]["fused_program"] = serde_json::json!("trellis_ergo_qkv_mul1_k8_fused");
        assert!(packing_inventory(Some(&with_fused), &[]).is_err());
        let mut with_grouped = core.clone();
        with_grouped["static_row_policies"][0]["grouped"] = serde_json::json!({
            "groups": 4, "max_rows": 4096,
            "native_input": "input_g4", "native_program": "core_g4", "output_program": "output_g4"
        });
        assert!(packing_inventory(Some(&with_grouped), &[]).is_err());
        let mut with_a8_decode = core.clone();
        with_a8_decode["static_row_policies"][0]["codebook"] = serde_json::json!("fitq_q4k6");
        with_a8_decode["static_row_policies"][0]["a8_decode_input"] = serde_json::json!("trellis_input_k8192_fitq_q4k6_a8_decode");
        with_a8_decode["static_row_policies"][0]["a8_decode_program"] = serde_json::json!("trellis_ergo_qkv_fitq_q4k6_a8_decode");
        assert!(packing_inventory(Some(&with_a8_decode), &[]).is_err());
        Ok(())
    }

    #[test]
    fn installed_kimi_programs_with_ergo_static_trellis_match_required_packing_inventory() -> Result<()> {
        let path = cuteafd_core::paths::placement_inputs_manifest()
            .context("CuteAFD builds root unavailable")?;
        let mut union: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
        let base_manifest = union.clone();
        let ergo: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../cuteafd-loader/src/plan/fixtures/ergo-sm120-static-trellis.json"
        ))?;
        // Merge Ergo's static_row_policies and static programs into the installed union
        // (matching a full release build even when placement-inputs omits Ergo).
        let existing: std::collections::BTreeSet<String> = union["programs"].as_array().context("programs")?.iter()
            .filter_map(|p| p["name"].as_str().map(str::to_owned)).collect();
        let merged = union["programs"].as_array_mut().context("programs mut")?;
        for entry in ergo["programs"].as_array().context("ergo programs")? {
            if let Some(name) = entry["name"].as_str() {
                if !existing.contains(name) {
                    merged.push(entry.clone());
                }
            }
        }
        union["families"]["dense_trellis_k6"]["static_row_policies"] =
            ergo["families"]["dense_trellis_k6"]["static_row_policies"].clone();

        validate_manifest_packing_inventory(&union)?;

        // Removing any static policy while keeping its exported program must fail closed.
        let mut broken = union.clone();
        broken["families"]["dense_trellis_k6"]["static_row_policies"].as_array_mut().unwrap().pop();
        assert!(validate_manifest_packing_inventory(&broken).is_err());

        // A Kimi manifest without dense_trellis_k6 programs or metadata must pass (core=false) without panicking.
        let mut kimi_only = union.clone();
        kimi_only["programs"].as_array_mut().unwrap()
            .retain(|p| !p["name"].as_str().unwrap_or("").starts_with("dense_trellis_k6_"));
        kimi_only["families"].as_object_mut().unwrap().remove("dense_trellis_k6");
        validate_manifest_packing_inventory(&kimi_only)?;
        Ok(())
    }

    #[test]
    fn installed_kimi_union_with_fitq_a8_decode_glimmer_live_and_nemochonk_split_head() -> Result<()> {
        let path = cuteafd_core::paths::placement_inputs_manifest()
            .context("CuteAFD builds root unavailable")?;
        let mut union: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)
            .with_context(|| format!("required installed PROGRAMS.json: {}", path.display()))?)?;
        let base_manifest = union.clone();

        let mut existing: std::collections::BTreeSet<String> = union["programs"]
            .as_array().context("programs")?.iter()
            .filter_map(|p| p["name"].as_str().map(str::to_owned))
            .collect();
        let mut new_programs = Vec::new();
        let mut push_program = |name: String, geometry: serde_json::Value| {
            if existing.insert(name.clone()) {
                new_programs.push(serde_json::json!({
                    "name": name,
                    "geometry": geometry,
                }));
            }
        };

        let policy_key = |row: &serde_json::Value| {
            (
                row["input_features"].as_u64(),
                row["output_features"].as_u64(),
                row["sharded_side"].as_u64(),
                row.get("bits").and_then(serde_json::Value::as_u64).unwrap_or(6),
                row["codebook"].as_str().map(str::to_owned),
            )
        };
        let upsert_policy = |policies: &mut Vec<serde_json::Value>, row: serde_json::Value| {
            let key = policy_key(&row);
            let mut merged = false;
            policies.retain_mut(|existing| {
                if policy_key(existing) != key {
                    return true;
                }
                if merged {
                    return false;
                }
                let dst = existing.as_object_mut().expect("row policy object");
                for (k, v) in row.as_object().expect("row policy object") {
                    dst.entry(k.clone()).or_insert_with(|| v.clone());
                }
                merged = true;
                true
            });
            if !merged {
                policies.push(row);
            }
        };

        // 1. Upsert Glimmer FITQ2-K6 row_policies + A8 decode + #1147 *_a8_decode_live twins.
        let glimmer_shapes: &[(&str, u64, u64, u64, &str)] = &[
            ("glimmer_q", 6656, 4096, 1, "bf16"),
            ("glimmer_kv", 6656, 256, 1, "bf16"),
            ("glimmer_o", 4096, 6656, 1, "bf16"),
            ("glimmer_mlp_gu", 6656, 19968, 1, "bf16"),
            ("glimmer_mlp_down", 19968, 6656, 1, "bf16"),
            ("glimmer_q_tp2", 6656, 2048, 1, "bf16"),
            ("glimmer_kv_tp2", 6656, 128, 1, "bf16"),
            ("glimmer_o_tp2", 2048, 6656, 2, "f32"),
            ("glimmer_mlp_gu_tp2", 6656, 9984, 1, "bf16"),
            ("glimmer_mlp_down_tp2", 9984, 6656, 2, "f32"),
        ];
        {
            let policies = union["families"]["dense_trellis_k6"]["row_policies"]
                .as_array_mut().context("row_policies mut")?;
            for &(shape, k, n, side, out_dtype) in glimmer_shapes {
                let native_input = format!("trellis_input_k{k}_bf16_fitq2");
                let native_program = format!("trellis_{shape}_fitq_q4k6");
                let output_program = format!("trellis_output_n{n}_{out_dtype}");
                let a8_program = format!("{native_program}_a8");
                let a8_decode_input = format!("trellis_input_k{k}_fitq_q4k6_a8_decode");
                let a8_decode_program = format!("{native_program}_a8_decode");
                upsert_policy(policies, serde_json::json!({
                    "shape": shape,
                    "input_features": k,
                    "output_features": n,
                    "sharded_side": side,
                    "codebook": "fitq_q4k6",
                    "native_input": native_input,
                    "native_program": native_program,
                    "output_program": output_program,
                    "a8_program": a8_program,
                    "a8_decode_input": a8_decode_input,
                    "a8_decode_program": a8_decode_program,
                }));
                let row = policies.iter()
                    .find(|p| policy_key(p) == (Some(k), Some(n), Some(side), 6, Some("fitq_q4k6".to_owned())))
                    .context("upserted glimmer policy")?;
                let native_input = row["native_input"].as_str().context("native_input")?.to_owned();
                let native_program = row["native_program"].as_str().context("native_program")?.to_owned();
                let output_program = row["output_program"].as_str().context("output_program")?.to_owned();
                let a8_program = row["a8_program"].as_str().context("a8_program")?.to_owned();
                let a8_decode_input = row["a8_decode_input"].as_str().context("a8_decode_input")?.to_owned();
                let a8_decode_program = row["a8_decode_program"].as_str().context("a8_decode_program")?.to_owned();
                push_program(format!("dense_trellis_k6_{native_input}"),
                    serde_json::json!({"features": k, "max_rows": 4096, "exact_row_cap": 2147483647}));
                push_program(format!("dense_trellis_k6_{native_program}"),
                    serde_json::json!({"bits": 6, "codebook": "fitq_q4k6", "exact_row_cap": 129, "decode_route_thresholds": []}));
                push_program(format!("dense_trellis_k6_{output_program}"),
                    serde_json::json!({"features": n, "output_dtype": out_dtype, "max_rows": 4096, "exact_row_cap": 2147483647}));
                push_program(format!("dense_trellis_k6_{a8_program}"),
                    serde_json::json!({"bits": 6, "codebook": "fitq_q4k6", "exact_row_cap": 4096, "decode_route_thresholds": []}));
                push_program(format!("dense_trellis_k6_{a8_decode_input}"),
                    serde_json::json!({"input_features": k, "codebook": "fitq_q4k6", "max_rows": 64, "exact_row_cap": 64}));
                push_program(format!("dense_trellis_k6_{a8_decode_input}_live"),
                    serde_json::json!({"input_features": k, "codebook": "fitq_q4k6", "max_rows": 64, "exact_row_cap": 64, "live_rows": true}));
                push_program(format!("dense_trellis_k6_{a8_decode_program}"),
                    serde_json::json!({"bits": 6, "codebook": "fitq_q4k6", "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": []}));
                push_program(format!("dense_trellis_k6_{a8_decode_program}_live"),
                    serde_json::json!({"bits": 6, "codebook": "fitq_q4k6", "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": [], "live_rows": true}));
            }

            // 2. Wire Qwen4MoE FITQ A8 decode onto matching FITQ row_policies (excluding LM head).
            let qwen4moe_geoms: &[(u64, u64, u64)] = &[
                (2048, 8192, 1), (2048, 4096, 1), (4096, 2048, 1),
                (2048, 512, 1), (2048, 640, 1), (512, 2048, 1), (2048, 2048, 1),
            ];
            for policy in policies.iter_mut() {
                let k = policy["input_features"].as_u64().unwrap_or(0);
                let n = policy["output_features"].as_u64().unwrap_or(0);
                let side = policy["sharded_side"].as_u64().unwrap_or(0);
                let book = policy["codebook"].as_str().unwrap_or("").to_owned();
                let bits = policy.get("bits").and_then(serde_json::Value::as_u64).unwrap_or(6);
                if !book.starts_with("fitq_") || !qwen4moe_geoms.contains(&(k, n, side)) {
                    continue;
                }
                let native = policy["native_program"].as_str().context("native_program")?.to_owned();
                let obj = policy.as_object_mut().context("row policy object")?;
                let a8_in = obj
                    .entry("a8_decode_input".to_owned())
                    .or_insert_with(|| serde_json::json!(format!("trellis_input_k{k}_{book}_a8_decode")))
                    .as_str()
                    .context("a8_decode_input")?
                    .to_owned();
                let a8_core = obj
                    .entry("a8_decode_program".to_owned())
                    .or_insert_with(|| serde_json::json!(format!("{native}_a8_decode")))
                    .as_str()
                    .context("a8_decode_program")?
                    .to_owned();
                push_program(format!("dense_trellis_k6_{a8_in}"),
                    serde_json::json!({"input_features": k, "codebook": book, "max_rows": 64, "exact_row_cap": 64}));
                push_program(format!("dense_trellis_k6_{a8_in}_live"),
                    serde_json::json!({"input_features": k, "codebook": book, "max_rows": 64, "exact_row_cap": 64, "live_rows": true}));
                push_program(format!("dense_trellis_k6_{a8_core}"),
                    serde_json::json!({"bits": bits, "codebook": book, "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": []}));
                push_program(format!("dense_trellis_k6_{a8_core}_live"),
                    serde_json::json!({"bits": bits, "codebook": book, "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": [], "live_rows": true}));
            }

            // 3. Add #1127 NemoChonk split LM head policies (5632x131072 and 3072x131072, F32 output).
            for (shape, k) in [("nemochonk_flash_lm_head_tp2", 5632u64), ("nemochonk_nano_lm_head_tp2", 3072u64)] {
                for (book, bits) in [("mcg", 6u64), ("mul1", 6), ("fitq_q4k6", 6), ("mcg", 8), ("mul1", 8), ("fitq_plain8", 8)] {
                    let suffix = if bits == 6 { "" } else { "_k8" };
                    let native_input = if book.starts_with("fitq_") {
                        format!("trellis_input_k{k}_bf16_fitq2")
                    } else {
                        format!("trellis_input_k{k}_bf16")
                    };
                    let native_program = format!("trellis_{shape}_{book}{suffix}");
                    let output_program = "trellis_output_n131072_f32".to_owned();
                    let mut row = serde_json::json!({
                        "shape": shape,
                        "input_features": k,
                        "output_features": 131072,
                        "sharded_side": 1,
                        "codebook": book,
                        "native_input": native_input,
                        "native_program": native_program,
                        "output_program": output_program,
                    });
                    if bits == 8 {
                        let fused = format!("trellis_{shape}_{book}_k8_fused");
                        row["bits"] = serde_json::json!(8);
                        row["fused_program"] = serde_json::json!(fused);
                    }
                    upsert_policy(policies, row);
                    let upserted = policies.iter()
                        .find(|p| policy_key(p) == (Some(k), Some(131072), Some(1), bits, Some(book.to_owned())))
                        .context("upserted nemochonk split head policy")?;
                    let native_input = upserted["native_input"].as_str().context("native_input")?.to_owned();
                    let native_program = upserted["native_program"].as_str().context("native_program")?.to_owned();
                    let output_program = upserted["output_program"].as_str().context("output_program")?.to_owned();
                    if let Some(fused) = upserted.get("fused_program").and_then(serde_json::Value::as_str) {
                        push_program(format!("dense_trellis_k6_{fused}"),
                            serde_json::json!({"bits": 8, "codebook": book, "exact_row_cap": 129, "decode_route_thresholds": []}));
                    }
                    push_program(format!("dense_trellis_k6_{native_input}"),
                        serde_json::json!({"features": k, "max_rows": 4096, "exact_row_cap": 2147483647}));
                    push_program(format!("dense_trellis_k6_{native_program}"),
                        serde_json::json!({"bits": bits, "codebook": book, "exact_row_cap": 129, "decode_route_thresholds": []}));
                    push_program(format!("dense_trellis_k6_{output_program}"),
                        serde_json::json!({"features": 131072, "output_dtype": "f32", "max_rows": 4096, "exact_row_cap": 2147483647}));
                }
            }
        }

        // 4. Upsert Qwen4MoE a8_decode_stacks (shared_gate_up + qkv_index) + joined act + #1147 live twins.
        let stack_key = |row: &serde_json::Value| {
            (
                row["input_features"].as_u64(),
                row["output_widths"].clone(),
                row["bits"].as_u64(),
                row["codebook"].as_str().map(str::to_owned),
            )
        };
        let mut stacks: Vec<serde_json::Value> = union["families"]["dense_trellis_k6"]
            .get("a8_decode_stacks")
            .and_then(serde_json::Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut upsert_stack = |row: serde_json::Value| -> Result<(String, String, String)> {
            let key = stack_key(&row);
            let idx = if let Some(idx) = stacks.iter().position(|s| stack_key(s) == key) {
                idx
            } else {
                stacks.push(row);
                stacks.len() - 1
            };
            let retained = &stacks[idx];
            Ok((
                retained["input_program"].as_str().context("stack input_program")?.to_owned(),
                retained["core_program"].as_str().context("stack core_program")?.to_owned(),
                retained["output_program"].as_str().context("stack output_program")?.to_owned(),
            ))
        };
        for (book, bits, suffix) in [("fitq_q4k6", 6u64, ""), ("fitq_plain8", 8u64, "_k8")] {
            let (sg_in, sg_core, sg_out) = upsert_stack(serde_json::json!({
                "stack": cuteafd_ffi::dense_trellis::SHARED_GATE_UP_STACK,
                "input_features": cuteafd_ffi::dense_trellis::SHARED_GATE_UP_INPUT,
                "output_widths": cuteafd_ffi::dense_trellis::SHARED_GATE_UP_WIDTHS,
                "bits": bits, "codebook": book,
                "input_program": format!("trellis_input_k2048_{book}_a8_decode"), "input_owner": 8192,
                "core_program": format!("trellis_qwen4moe_shared_gate_up_{book}{suffix}_a8_decode"),
                "output_program": "trellis_output_qwen4moe_shared_gate_up",
            }))?;
            push_program(format!("dense_trellis_k6_{sg_in}"),
                serde_json::json!({"input_features": 2048, "codebook": book, "max_rows": 64, "exact_row_cap": 64}));
            push_program(format!("dense_trellis_k6_{sg_in}_live"),
                serde_json::json!({"input_features": 2048, "codebook": book, "max_rows": 64, "exact_row_cap": 64, "live_rows": true}));
            push_program(format!("dense_trellis_k6_{sg_core}"),
                serde_json::json!({"bits": bits, "codebook": book, "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": []}));
            push_program(format!("dense_trellis_k6_{sg_core}_live"),
                serde_json::json!({"bits": bits, "codebook": book, "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": [], "live_rows": true}));
            push_program(format!("dense_trellis_k6_{sg_out}"),
                serde_json::json!({"features": 1024, "widths": [512, 512], "output_dtype": "bf16", "max_rows": 64, "exact_row_cap": 64}));
            push_program(format!("dense_trellis_k6_{sg_out}_live"),
                serde_json::json!({"features": 1024, "widths": [512, 512], "output_dtype": "bf16", "max_rows": 64, "exact_row_cap": 64, "live_rows": true}));

            let (qkv_in, qkv_core, qkv_out) = upsert_stack(serde_json::json!({
                "stack": "qkv_index", "input_features": 2048, "output_widths": [8192, 512, 512, 640],
                "bits": bits, "codebook": book,
                "input_program": format!("trellis_input_qwen4moe_qkv_index_{book}_a8_decode"), "input_owner": 9856,
                "core_program": format!("trellis_qwen4moe_qkv_index_{book}{suffix}_a8_decode"),
                "output_program": "trellis_output_qwen4moe_qkv_index",
            }))?;
            push_program(format!("dense_trellis_k6_{qkv_in}"),
                serde_json::json!({"input_features": 2048, "output_features": 9856, "codebook": book, "max_rows": 64, "exact_row_cap": 64}));
            push_program(format!("dense_trellis_k6_{qkv_in}_live"),
                serde_json::json!({"input_features": 2048, "output_features": 9856, "codebook": book, "max_rows": 64, "exact_row_cap": 64, "live_rows": true}));
            push_program(format!("dense_trellis_k6_{qkv_core}"),
                serde_json::json!({"bits": bits, "codebook": book, "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": []}));
            push_program(format!("dense_trellis_k6_{qkv_core}_live"),
                serde_json::json!({"bits": bits, "codebook": book, "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": [], "live_rows": true}));
            push_program(format!("dense_trellis_k6_{qkv_out}"),
                serde_json::json!({"features": 9856, "widths": [8192, 512, 512, 640], "output_dtype": "bf16", "max_rows": 64, "exact_row_cap": 64}));
            push_program(format!("dense_trellis_k6_{qkv_out}_live"),
                serde_json::json!({"features": 9856, "widths": [8192, 512, 512, 640], "output_dtype": "bf16", "max_rows": 64, "exact_row_cap": 64, "live_rows": true}));
        }
        push_program(cuteafd_ffi::dense_trellis::SHARED_GATE_UP_JOINED_ACT.to_owned(),
            serde_json::json!({"hidden": 2048, "inter": 512}));
        push_program(format!("{}_live", cuteafd_ffi::dense_trellis::SHARED_GATE_UP_JOINED_ACT),
            serde_json::json!({"hidden": 2048, "inter": 512, "live_rows": true}));
        union["families"]["dense_trellis_k6"]["a8_decode_stacks"] = serde_json::json!(stacks);
        union["programs"].as_array_mut().context("programs mut")?.extend(new_programs);

        // Full union passes both packing inventory AND decode-bucket validation cleanly.
        validate_manifest_packing_inventory(&union)?;
        super::super::context::validate_manifest_decode_buckets(&union)?;

        // Seed a matching stack and Qwen4MoE row policy with non-default A8 stems to prove retained
        // declarations drive exported names (and their _live twins) rather than synthesized defaults.
        {
            let mut seeded = base_manifest.clone();
            let custom_qwen_in = "custom_qwen4moe_k2048_a8_in";
            let custom_qwen_core = "custom_qwen4moe_2048x8192_a8_core";
            let custom_qkv_in = "custom_qkv_index_a8_in";
            let custom_qkv_core = "custom_qkv_index_a8_core";
            let custom_qkv_out = "custom_qkv_index_a8_out";
            let seeded_policies = seeded["families"]["dense_trellis_k6"]["row_policies"]
                .as_array_mut()
                .context("seeded row_policies")?;
            let qwen_row = seeded_policies
                .iter_mut()
                .find(|p| {
                    policy_key(p)
                        == (Some(2048), Some(8192), Some(1), 6u64, Some("fitq_q4k6".to_owned()))
                })
                .context("seeded qwen4moe 2048x8192 fitq_q4k6 policy")?;
            let qwen_obj = qwen_row.as_object_mut().context("seeded qwen4moe object")?;
            qwen_obj.insert("a8_decode_input".to_owned(), serde_json::json!(custom_qwen_in));
            qwen_obj.insert("a8_decode_program".to_owned(), serde_json::json!(custom_qwen_core));
            seeded["families"]["dense_trellis_k6"]["a8_decode_stacks"] = serde_json::json!([{
                "stack": "qkv_index",
                "input_features": 2048,
                "output_widths": [8192, 512, 512, 640],
                "bits": 6,
                "codebook": "fitq_q4k6",
                "input_program": custom_qkv_in,
                "input_owner": 9856,
                "core_program": custom_qkv_core,
                "output_program": custom_qkv_out,
            }]);

            let mut seeded_names: std::collections::BTreeSet<String> = seeded["programs"]
                .as_array()
                .context("seeded programs")?
                .iter()
                .filter_map(|p| p["name"].as_str().map(str::to_owned))
                .collect();
            let mut seeded_new = Vec::new();
            let mut push_seeded = |name: String, geometry: serde_json::Value| {
                if seeded_names.insert(name.clone()) {
                    seeded_new.push(serde_json::json!({
                        "name": name,
                        "geometry": geometry,
                    }));
                }
            };
            let retained_qwen = seeded["families"]["dense_trellis_k6"]["row_policies"]
                .as_array()
                .unwrap()
                .iter()
                .find(|p| {
                    policy_key(p)
                        == (Some(2048), Some(8192), Some(1), 6u64, Some("fitq_q4k6".to_owned()))
                })
                .unwrap();
            let rq_in = retained_qwen["a8_decode_input"].as_str().unwrap().to_owned();
            let rq_core = retained_qwen["a8_decode_program"].as_str().unwrap().to_owned();
            assert_eq!(rq_in, custom_qwen_in);
            assert_eq!(rq_core, custom_qwen_core);
            push_seeded(format!("dense_trellis_k6_{rq_in}"), serde_json::json!({"input_features": 2048, "codebook": "fitq_q4k6", "max_rows": 64, "exact_row_cap": 64}));
            push_seeded(format!("dense_trellis_k6_{rq_in}_live"), serde_json::json!({"input_features": 2048, "codebook": "fitq_q4k6", "max_rows": 64, "exact_row_cap": 64, "live_rows": true}));
            push_seeded(format!("dense_trellis_k6_{rq_core}"), serde_json::json!({"bits": 6, "codebook": "fitq_q4k6", "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": []}));
            push_seeded(format!("dense_trellis_k6_{rq_core}_live"), serde_json::json!({"bits": 6, "codebook": "fitq_q4k6", "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": [], "live_rows": true}));

            let mut seeded_stacks = seeded["families"]["dense_trellis_k6"]["a8_decode_stacks"]
                .as_array()
                .unwrap()
                .clone();
            let default_qkv = serde_json::json!({
                "stack": "qkv_index",
                "input_features": 2048,
                "output_widths": [8192, 512, 512, 640],
                "bits": 6,
                "codebook": "fitq_q4k6",
                "input_program": "trellis_input_qwen4moe_qkv_index_fitq_q4k6_a8_decode",
                "input_owner": 9856,
                "core_program": "trellis_qwen4moe_qkv_index_fitq_q4k6_a8_decode",
                "output_program": "trellis_output_qwen4moe_qkv_index",
            });
            let idx = seeded_stacks
                .iter()
                .position(|s| stack_key(s) == stack_key(&default_qkv))
                .unwrap_or_else(|| {
                    seeded_stacks.push(default_qkv);
                    seeded_stacks.len() - 1
                });
            let rs_in = seeded_stacks[idx]["input_program"].as_str().unwrap().to_owned();
            let rs_core = seeded_stacks[idx]["core_program"].as_str().unwrap().to_owned();
            let rs_out = seeded_stacks[idx]["output_program"].as_str().unwrap().to_owned();
            assert_eq!((rs_in.as_str(), rs_core.as_str(), rs_out.as_str()), (custom_qkv_in, custom_qkv_core, custom_qkv_out));
            push_seeded(format!("dense_trellis_k6_{rs_in}"), serde_json::json!({"input_features": 2048, "output_features": 9856, "codebook": "fitq_q4k6", "max_rows": 64, "exact_row_cap": 64}));
            push_seeded(format!("dense_trellis_k6_{rs_in}_live"), serde_json::json!({"input_features": 2048, "output_features": 9856, "codebook": "fitq_q4k6", "max_rows": 64, "exact_row_cap": 64, "live_rows": true}));
            push_seeded(format!("dense_trellis_k6_{rs_core}"), serde_json::json!({"bits": 6, "codebook": "fitq_q4k6", "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": []}));
            push_seeded(format!("dense_trellis_k6_{rs_core}_live"), serde_json::json!({"bits": 6, "codebook": "fitq_q4k6", "max_rows": 64, "exact_row_cap": 64, "decode_route_thresholds": [], "live_rows": true}));
            push_seeded(format!("dense_trellis_k6_{rs_out}"), serde_json::json!({"features": 9856, "widths": [8192, 512, 512, 640], "output_dtype": "bf16", "max_rows": 64, "exact_row_cap": 64}));
            push_seeded(format!("dense_trellis_k6_{rs_out}_live"), serde_json::json!({"features": 9856, "widths": [8192, 512, 512, 640], "output_dtype": "bf16", "max_rows": 64, "exact_row_cap": 64, "live_rows": true}));
            seeded["families"]["dense_trellis_k6"]["a8_decode_stacks"] = serde_json::json!(seeded_stacks);
            seeded["programs"].as_array_mut().unwrap().extend(seeded_new);

            for stem in [custom_qwen_in, custom_qwen_core, custom_qkv_in, custom_qkv_core, custom_qkv_out] {
                assert!(seeded_names.contains(&format!("dense_trellis_k6_{stem}")));
                assert!(seeded_names.contains(&format!("dense_trellis_k6_{stem}_live")));
            }
            validate_manifest_packing_inventory(&seeded)?;
        }

        // Fail closed: dropping a8_decode declaration from a Glimmer policy while its program remains exported.
        // Also re-upsert the same Glimmer policy onto a clone (simulating an installed manifest that already
        // contains Glimmer) to prove no duplicate row can shadow the negative mutation.
        let glimmer_q_key = (Some(6656), Some(4096), Some(1), 6u64, Some("fitq_q4k6".to_owned()));
        let mut with_reupserted_glimmer = union.clone();
        upsert_policy(
            with_reupserted_glimmer["families"]["dense_trellis_k6"]["row_policies"].as_array_mut().unwrap(),
            serde_json::json!({
                "shape": "glimmer_q", "input_features": 6656, "output_features": 4096,
                "sharded_side": 1, "codebook": "fitq_q4k6",
                "native_input": "trellis_input_k6656_bf16_fitq2",
                "native_program": "trellis_glimmer_q_fitq_q4k6",
                "output_program": "trellis_output_n4096_bf16",
                "a8_program": "trellis_glimmer_q_fitq_q4k6_a8",
                "a8_decode_input": "trellis_input_k6656_fitq_q4k6_a8_decode",
                "a8_decode_program": "trellis_glimmer_q_fitq_q4k6_a8_decode",
            }),
        );
        for mut dropped_glimmer_a8 in [union.clone(), with_reupserted_glimmer] {
            let mut matches: Vec<_> = dropped_glimmer_a8["families"]["dense_trellis_k6"]["row_policies"]
                .as_array_mut().unwrap().iter_mut()
                .filter(|p| policy_key(p) == glimmer_q_key)
                .collect();
            assert_eq!(matches.len(), 1, "expected exactly one glimmer_q fitq_q4k6 row policy");
            let glimmer_q = matches[0].as_object_mut().unwrap();
            assert!(glimmer_q.remove("a8_decode_input").is_some(), "glimmer_q must declare a8_decode_input");
            let removed_core = glimmer_q.remove("a8_decode_program")
                .and_then(|v| v.as_str().map(str::to_owned))
                .expect("glimmer_q must declare a8_decode_program");
            let err = format!("{:#}", validate_manifest_packing_inventory(&dropped_glimmer_a8).unwrap_err());
            let removed_quoted = format!("\"dense_trellis_k6_{removed_core}\"");
            let (required_part, classified_part) = err.split_once(", classified ")
                .unwrap_or_else(|| panic!("expected required/classified diff in Kimi inventory error, got: {err}"));
            assert!(
                err.contains("Kimi packing inventory mismatch")
                    && required_part.contains(&removed_quoted)
                    && !classified_part.contains(&removed_quoted),
                "dropping glimmer_q a8_decode must fail Kimi packing check naming {removed_quoted}, got: {err}"
            );
        }

        // Fail closed: dropping shared_gate_up from a8_decode_stacks while joined act & stack programs remain exported.
        let mut dropped_shared_stack = union.clone();
        let mut dropped_shared_programs = std::collections::BTreeSet::new();
        dropped_shared_stack["families"]["dense_trellis_k6"]["a8_decode_stacks"]
            .as_array_mut().unwrap()
            .retain(|s| {
                if s["stack"] == cuteafd_ffi::dense_trellis::SHARED_GATE_UP_STACK {
                    for field in ["input_program", "core_program", "output_program"] {
                        if let Some(stem) = s[field].as_str() {
                            dropped_shared_programs.insert(format!("dense_trellis_k6_{stem}"));
                            dropped_shared_programs.insert(format!("dense_trellis_k6_{stem}_live"));
                        }
                    }
                    false
                } else {
                    true
                }
            });
        let err = format!("{:#}", validate_manifest_packing_inventory(&dropped_shared_stack).unwrap_err());
        assert!(
            err.contains("Kimi packing inventory mismatch")
                && err.contains(cuteafd_ffi::dense_trellis::SHARED_GATE_UP_JOINED_ACT),
            "dropping shared_gate_up stack must fail Kimi packing check, got: {err}"
        );

        // Fail closed: exporting qwen4moe_shared_act_joined without any shared_gate_up stack.
        let remaining_declared = cuteafd_ffi::dense_trellis::declared_manifest_programs(
            &dropped_shared_stack["families"]["dense_trellis_k6"],
        )?;
        let mut stray_joined = dropped_shared_stack.clone();
        stray_joined["programs"].as_array_mut().unwrap().retain(|p| {
            let name = p["name"].as_str().unwrap_or("");
            let base = name.strip_suffix("_live").unwrap_or(name);
            !(dropped_shared_programs.contains(name) && !remaining_declared.contains(base))
        });
        let err = format!("{:#}", validate_manifest_packing_inventory(&stray_joined).unwrap_err());
        let (required_part, classified_part) = err.split_once(", classified ")
            .unwrap_or_else(|| panic!("expected required/classified diff in Kimi inventory error, got: {err}"));
        assert!(
            err.contains("Kimi packing inventory mismatch")
                && required_part.contains(cuteafd_ffi::dense_trellis::SHARED_GATE_UP_JOINED_ACT)
                && !classified_part.contains(cuteafd_ffi::dense_trellis::SHARED_GATE_UP_JOINED_ACT),
            "stray joined act must fail Kimi packing check, got: {err}"
        );

        // Fail closed: unexpected non-live Kimi or dense_trellis_k6 programs.
        for bad_name in [
            "kimik3_unexpected_packed_op",
            "kimik31_unexpected_packed_op",
            "dense_trellis_k6_trellis_glimmer_unlisted_fitq_q4k6_a8_decode",
            "dense_trellis_k6_trellis_nemochonk_unlisted_lm_head_tp2_fitq_q4k6",
        ] {
            let mut unexpected = union.clone();
            unexpected["programs"].as_array_mut().unwrap().push(serde_json::json!({
                "name": bad_name,
                "geometry": {}
            }));
            assert!(validate_manifest_packing_inventory(&unexpected).is_err(),
                "unclassified program {bad_name} must fail closed");
        }

        // Fail closed: a required Kimi program missing from the packing catalogue.
        let entries = union["programs"].as_array().unwrap().iter()
            .map(|p| (p["name"].as_str().unwrap(), &p["geometry"])).collect::<Vec<_>>();
        let catalogue = packing_inventory_with_manifest(
            Some(&union["families"]["dense_trellis_k6"]), &[], entries.iter().copied())?;
        let required = packing_programs(entries.iter().map(|&(name, _)| name), true, fp8())
            .collect::<std::collections::BTreeSet<_>>();
        assert!(required.contains("kimik3_router_scores"));
        let missing_kimi: Vec<_> = catalogue.iter()
            .filter(|(name, _)| name != "kimik3_router_scores").cloned().collect();
        assert!(classify_packing_inventory(required.iter().copied(), &missing_kimi).is_err(),
            "missing required Kimi program must fail closed");
        Ok(())
    }

    #[test]
    fn context_draft_exports_are_sequence_local_in_both_target_inventories() -> Result<()> {
        let draft = ["kimik3_mla_draft_partial_full_m64", "kimik3_mla_draft_partial_full_fp8_m64",
            "kimik3_mla_draft_partial_w4096_m64", "kimik3_mla_draft_partial_w4096_fp8_m64",
            "kimik3_mla_draft_lse_combine2"];
        let core = serde_json::json!({"row_policies": []});
        for metadata in [None, Some(&core)] {
            let catalogue = packing_inventory(metadata, &[])?;
            let inventory = classify_packing_inventory(draft, &catalogue)?;
            assert_eq!(inventory.len(), draft.len());
            for (name, role) in inventory {
                assert!(packing_program(name, metadata.is_some()));
                assert_eq!(role, SequenceLocal, "{name}");
                let missing = catalogue.iter().filter(|(entry, _)| entry != name)
                    .cloned().collect::<Vec<_>>();
                assert!(classify_packing_inventory(draft, &missing).is_err(), "{name}");
            }
        }
        Ok(())
    }

    #[test]
    fn packed_coordinator_catalogue_classifies_k6_and_rejects_new_programs() -> Result<()> {
        let core = serde_json::json!({"row_policies": [
            {"shape":"shared", "input_features":7168,
             "output_features":3072, "sharded_side":1, "codebook":"mcg",
             "native_input":"input", "native_program":"core", "output_program":"output",
             "grouped":{"groups":4, "max_rows":4096, "native_input":"input_g4",
                 "native_program":"core_g4", "output_program":"output_g4"}},
            {"shape":"shared", "input_features":7168, "bits":8,
             "output_features":3072, "sharded_side":1, "codebook":"mcg",
             "native_input":"input", "native_program":"core_k8", "output_program":"output",
             "fused_program":"fused", "fused_f32_program":"fused_f32"},
            {"shape":"shared", "input_features":7168, "bits":8,
             "output_features":3072, "sharded_side":1, "codebook":"fitq_plain8",
             "native_input":"input", "native_program":"core_fitq8", "output_program":"output",
             "a8_program":"core_a8"}]});
        let catalogue = packing_inventory(Some(&core), &[])?;
        let inventory = classify_packing_inventory(catalogue.iter().map(|(name, _)| name.as_str()), &catalogue)?;
        let roles = inventory.iter().copied().collect::<BTreeMap<_, _>>();
        for name in ["kimik3_router_scores", "kimik3_ffn_gate_up_i16896", "kimik3_rmsnorm_h7168",
            "dense_trellis_k6_input", "dense_trellis_k6_core", "dense_trellis_k6_core_k8",
            "dense_trellis_k6_core_fitq8", "dense_trellis_k6_core_a8",
            "dense_trellis_k6_output", "dense_trellis_k6_fused", "dense_trellis_k6_fused_f32",
            "dense_trellis_k6_input_g4", "dense_trellis_k6_core_g4", "dense_trellis_k6_output_g4"] {
            assert_eq!(roles[name], PackedRows, "{name}");
        }
        for name in ["kimik3_kda_m64", "kimik3_kda_m4096", "kda_core_h48_m4096",
            "kimik3_dense_mla_extend_h96_fp8_m4096", "mla_rank_norm_kv640_fp8_m4096",
            "mla_query_h96_m4096", "kimik3_mla_draft_attention_full_m64",
            "kimik3_lse_combine2", "kimik3_mla_partial_fp8_h48_t8_m64",
            "kimik3_mla_partial_fp8_h48_t16_m64", "kimik3_paged_staging_gather",
            "kimik31_kda_commit", "kimik31_kda_m64", "kimik31_index_producer_m4096",
            "kimik31_index_topk_decode_m64", "kimik31_scored_index_topk_prefill_m4096",
            "kimik3_mla_stock_qkv_m4096", "kimik3_mla_stock_query_h96_m4096", "kimik31_mla_packed_rank_norm_fp8_m4096", "kimik31_sparse_mla_h96_m64",
            "kimik31_sparse_mla_partial_fp8_h48_m4096", "kimik31_dsa_candidate_merge",
            "kimik31_mla_query_h96_m64", "kimik31_mla_rank_norm_kv576_fp8_m4096"] {
            assert_eq!(roles[name], SequenceLocal, "{name}");
        }
        for name in ["kimik3_new_projection", "dense_trellis_k6_new_projection", "mla_query_new"] {
            assert!(packing_program(name, true));
            assert!(classify_packing_inventory(inventory.iter().map(|(name, _)| *name)
                .chain(std::iter::once(name)), &catalogue).is_err());
        }
        let missing = catalogue.iter().filter(|(name, _)| name != "kimik3_router_scores")
            .cloned().collect::<Vec<_>>();
        assert!(classify_packing_inventory(inventory.iter().map(|(name, _)| *name), &missing).is_err());
        assert!(!packing_program("glm_stage_router", true));
        assert!(!packing_program("dense_trellis_k6_core", false));
        Ok(())
    }

    #[test]
    fn native_packing_uses_only_resolver_selected_names() -> Result<()> {
        use cuteafd_loader_kimi_k3::{families::kimi_k3::core::CoreInventory, families::kimi_k3::core::CoreSplit};
        use cuteafd_loader_placement::formats::native_attention::NativeProjection;
        for fp8 in [false, true] { for ranks in [1, 2] { for rows in [64, 2752] {
            let core = CoreInventory { native: BTreeMap::from([
                ("language_model.model.layers.0.self_attn.o_proj".into(),
                    NativeProjection { shape: [7168, 12288], fp8, split: CoreSplit::Input }),
                ("language_model.model.layers.3.self_attn.q_b_proj".into(),
                    NativeProjection { shape: [18432, 1536], fp8, split: CoreSplit::Output }),
            ]), ..Default::default() };
            let native = core.native_programs(rows, ranks, None)?;
            let catalogue = packing_inventory(None, &native.programs)?;
            let classified = classify_packing_inventory(native.programs.iter().map(String::as_str), &catalogue)?;
            assert_eq!(classified.len(), native.programs.len());
            assert!(classified.iter().all(|(_, role)| *role == PackedRows));
            assert!(native.programs.iter().all(|name| !packing_program(name, true)));
            let unrelated = "native_attention_n8192_k4096_m64";
            assert!(!catalogue.iter().any(|(name, _)| name == unrelated));
            assert!(classify_packing_inventory(native.programs.iter().map(String::as_str)
                .chain([unrelated]), &catalogue).is_err());
            if fp8 {
                let unselected = core.native_programs(if rows == 64 { 2752 } else { 64 }, ranks, None)?;
                assert!(unselected.programs.iter().all(|name| !catalogue.iter().any(|(selected, _)| selected == name)));
                assert_eq!(native.programs.iter().filter(|name| name.ends_with("_f32")).count(), usize::from(ranks == 2));
            }
        } } }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_ffi::programs::VOCABULARY_HEAD_WORKSPACE;
    use cuteafd_loader_kimi_k3::{families::kimi_k3::allocation::SCRATCH_PHASES, families::kimi_k3::allocation::ARENA_ALIGNMENT};

    fn i32_metadata(bytes: &[u8]) -> Vec<i32> {
        bytes.chunks_exact(4).map(|value| i32::from_le_bytes(value.try_into().unwrap())).collect()
    }

    // Opaque device descriptors: these tests exercise the actual publication/receive
    // contract without allocating memory or submitting work to a CUDA stream.
    fn descriptor(address: usize, bytes: usize, device_id: i32) -> CuteafdDeviceBuffer {
        CuteafdDeviceBuffer { ptr: address as *mut _, bytes, device_id, flags: 0 }
    }

    #[test]
    fn native_partial_accepts_the_published_bf16_wire() -> Result<()> {
        use cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory;
        use cuteafd_loader_placement::{formats::native_attention::NativeProjection, formats::trellis_core::CoreSplit};
        let mut inventory = CoreInventory::default();
        for (stem, input) in [("language_model.model.layers.0.self_attn.o_proj", 12288),
            ("language_model.model.layers.1.block_sparse_moe.shared_experts.down_proj", 6144)] {
            inventory.native.insert(stem.into(), NativeProjection {
                shape: [7168, input], split: CoreSplit::Input, fp8: true });
        }
        let hidden = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?.hidden;
        let capacity = inventory.attention_receive_bytes(4096, 2)?;
        assert_eq!(capacity, 117_440_512);
        for rows in 1..=4096 {
            let shape = CoreShape::new(rows)?;
            let stages = inventory.native_attention_stages(rows, 2)?;
            assert!(inventory.native_attention_stages(rows, 1)?.is_empty());
            for stage in ["native attention F32 partial", "native FFN F32 partial"] {
                let partials = [0, 1].map(|device| CorePartial::NativeF32(descriptor(0x1000, stages[stage], device)));
                for rank in 0..2 {
                    let slot = descriptor(0x1000_0000, capacity, rank as i32);
                    let expected = rows * hidden * std::mem::size_of::<u16>();
                    assert_eq!(stages[stage], rows * hidden * std::mem::size_of::<f32>());
                    let wire = partials[1 - rank].wire_in(shape, slot)?;
                    let CoreMeet::Native { peer_bf16 } = partials[rank].received(shape, wire, rank as i32)?
                        else { bail!("native projection used trellis reduction"); };
                    assert_eq!((peer_bf16.ptr, peer_bf16.bytes, peer_bf16.device_id),
                        (slot.ptr, expected, rank as i32));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn peer_partial_rejects_invalid_sizes_ranks_and_bases() -> Result<()> {
        assert!(CoreShape::new(0).is_err(), "accepted zero rows");
        assert!(CoreShape::new((usize::MAX / 7168) + 1).is_err(), "accepted element overflow");
        assert!(CoreShape::new(usize::MAX / 7168 / size_of::<f32>() + 1).is_err(), "accepted F32 byte overflow");
        for rows in [1, 1321, 2752, 4096] {
            let shape = CoreShape::new(rows)?;
            let bf16_bytes = rows * 7168 * std::mem::size_of::<u16>();
            for rank in [0, 1] {
                let slot = descriptor(0x1000_0000, bf16_bytes, rank);
                for native in [false, true] {
                    let local_stride = if native { size_of::<f32>() } else { size_of::<u16>() };
                    let local = descriptor(0x1000, rows * 7168 * local_stride, rank);
                    let partial = if native { CorePartial::NativeF32 } else { CorePartial::K6Bf16 };
                    let wire = if native { CoreWire::NativeBf16 } else { CoreWire::K6Bf16 };
                    let valid = partial(local);
                    for bytes in [local.bytes - local_stride, local.bytes + local_stride] {
                        assert!(partial(CuteafdDeviceBuffer { bytes, ..local }).received(shape, wire(slot), rank).is_err(),
                            "accepted wrong local extent");
                    }
                    for bytes in [bf16_bytes - 2, bf16_bytes + 2, rows * 7168 * size_of::<f32>()] {
                        assert!(valid.received(shape, wire(CuteafdDeviceBuffer { bytes, ..slot }), rank).is_err(),
                            "accepted wrong wire extent");
                    }
                    assert!(partial(CuteafdDeviceBuffer { device_id: 1 - rank, ..local })
                        .received(shape, wire(slot), rank).is_err(), "accepted swapped local rank");
                    assert!(valid.received(shape, wire(CuteafdDeviceBuffer { device_id: 1 - rank, ..slot }), rank)
                        .is_err(), "accepted swapped receive rank");
                    assert!(valid.wire_in(shape, CuteafdDeviceBuffer { bytes: bf16_bytes - 2, ..slot })
                        .is_err(), "accepted short receive slot");
                    let wrong_basis = if native { CoreWire::K6Bf16(slot) } else { CoreWire::NativeBf16(slot) };
                    assert!(valid.received(shape, wrong_basis, rank).is_err(), "accepted wrong wire basis");
                    if !native {
                        let CoreMeet::K6 { local: kept, peer } = valid.received(shape, wire(slot), rank)?
                            else { bail!("trellis projection used native reduction"); };
                        assert_eq!((kept.ptr, peer.ptr, kept.bytes, peer.bytes),
                            (local.ptr, slot.ptr, bf16_bytes, bf16_bytes));
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    fn subwave_views_partition_persistent_rows_and_preserve_residual_planes() -> Result<()> {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        for (rows, unit, waves) in [(4096, 1408, 1), (8192, 4096, 2), (8256, 2752, 3), (8192, 2048, 4)] {
            let mut layout = LaneLayout::new(&cfg, rows, unit, 1_048_576, NativeScratch { kda: 16, mla: [16; 3] })?;
            layout.base=layout.base.with_core_stages(cuteafd_loader_kimi_k3::families::kimi_k3::core::
                lane_extents(rows,unit,16,16,16,16)?)?;
            let windows = crate::shared::prefill_pipeline::prefill_units(rows, unit, waves, 256)?;
            for name in cuteafd_loader_kimi_k3::families::kimi_k3::allocation::CORE_MEET_PLANES {
                let element=if name=="K6 reduced" {4}else{2};
                assert_eq!(layout.operands[name],rows*7168*element);
                for window in &windows {
                    assert_eq!(subwave_extent(name,layout.operands[name],rows,window)?,
                        (window.start*7168*element,window.len()*7168*element));
                }
            }
            assert_eq!(windows.len(), if waves == 1 { 3 } else { waves });
            for (&name, &bytes) in &layout.operands {
                if layout.arena_offsets.contains_key(name) || ATTENTION_METADATA.contains(&name) { continue; }
                if cuteafd_loader_kimi_k3::families::kimi_k3::allocation::HOOK_SCRATCH.contains(&name)
                    || name == cuteafd_loader_kimi_k3::families::kimi_k3::allocation::DECODE_STEP_HEADER {
                    for window in &windows {
                        assert_eq!(subwave_extent(name, bytes, layout.rows, window)?, (0, bytes));
                    }
                    // Negative control: row-plane addressing must not be used for scratch.
                    if bytes >= rows {
                        assert_ne!(subwave_extent(name, bytes, layout.rows, &windows[1])?,
                            (windows[1].start * bytes / rows, windows[1].len() * bytes / rows));
                    }
                    continue;
                }
                let mut end = 0;
                for window in &windows {
                    let (offset, len) = subwave_extent(name, bytes, layout.rows, window)?;
                    assert_eq!(offset, end, "{name} views overlap or leave a gap");
                    assert_eq!(offset % 16, 0, "{name} alignment");
                    if name == "residual arena" {
                        let plane_bytes = window.len() * 7168 * 2;
                        assert_eq!(len, 9 * plane_bytes);
                        assert_eq!(offset + 8 * plane_bytes + plane_bytes, offset + len);
                    }
                    end = offset + len;
                }
                assert_eq!(end, bytes, "{name} admission extent changed");
            }
        }
        assert!(subwave_extent("invalid", 4095, 4096, &(0..256)).is_err());
        Ok(())
    }

    #[test]
    fn native_subwaves_keep_fp8_scratch_whole_and_slice_f32_rows() -> Result<()> {
        for window in [0..2752, 2752..5504, 5504..8256] {
            assert_eq!(subwave_extent("native attention FP8 scratch", 1_048_592, 8256, &window)?,
                (0, 1_048_592));
            assert_eq!(subwave_extent("native attention F32 partial", 8256 * 7168 * 4, 8256, &window)?,
                (window.start * 7168 * 4, window.len() * 7168 * 4));
        }
        Ok(())
    }

    #[test]
    fn three_wave_metadata_preserves_exact_unpadded_tail_rows() -> Result<()> {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let layout = LaneLayout::new(&cfg, 8256, 2752, 16384, NativeScratch { kda: 16, mla: [16; 3] })?;
        for rows in [65usize, 1375, 1376, 2751, 2752] {
            let start = 63;
            let mut pool = cuteafd_engine::prefix::RefPagePool::with_reserved(256, 64, 1);
            let pages = pool.alloc((start + rows).div_ceil(64))?;
            let metadata = AttentionRows::new(&[SequenceRows { slot: 0, start, rows, pages: &pages }],
                2752, 1, 16384, &pool)?;
            metadata.check_layout(&layout)?;
            assert_eq!(metadata.rows, rows);
            assert_eq!(metadata.kda_slots.len(), rows * 4);
            assert_eq!(metadata.kda_first.len(), rows * 4);
            assert_eq!(metadata.mla_slots.len(), rows * 8);
            assert_eq!(i32_metadata(&metadata.offsets), [0, rows as i32]);
            assert_eq!(i32_metadata(&metadata.lengths), [(start + rows) as i32]);
            let physical = metadata.mla_slots.chunks_exact(8).map(|value|
                i64::from_le_bytes(value.try_into().unwrap())).collect::<Vec<_>>();
            for (offset, slot) in physical.into_iter().enumerate() {
                let position = start + offset;
                assert_eq!(slot, i64::from(pages[position / 64]) * 64 + (position % 64) as i64);
            }
        }
        Ok(())
    }

    #[test]
    fn unit_metadata_banks_match_individual_staging_including_decode_sized_tail() -> Result<()> {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let layout = LaneLayout::new(&cfg, 8256, 2752, 16384, NativeScratch { kda: 16, mla: [16; 3] })?;
        for span in [65usize, 2048, 2752, 5505, 8256] {
            let mut pool = cuteafd_engine::prefix::RefPagePool::new(256, 64);
            let pages = pool.alloc((span + 63).div_ceil(64))?;
            let windows = crate::shared::prefill_pipeline::prefill_units(span, 2752, 3, 256)?;
            let mut banks = ATTENTION_METADATA.into_iter().map(|name|
                (name, vec![0xa5; layout.operands[name]])).collect::<BTreeMap<_, _>>();
            let mut expected = Vec::new();
            for (bank, window) in windows.iter().enumerate() {
                let metadata = AttentionRows::new(&[SequenceRows { slot: 0, start: 63 + window.start,
                    rows: window.len(), pages: &pages }], 2752, 1, 16384, &pool)?;
                metadata.check_layout(&layout)?;
                for (name, bytes) in metadata.uploads() {
                    let (offset, capacity) = layout.metadata_extent(name, bank)?;
                    assert!(bytes.len() <= capacity);
                    banks.get_mut(name).unwrap()[offset..offset + bytes.len()].copy_from_slice(bytes);
                }
                expected.push(metadata);
            }
            for (bank, metadata) in expected.iter().enumerate() {
                for (name, bytes) in metadata.uploads() {
                    let (offset, _) = layout.metadata_extent(name, bank)?;
                    assert_eq!(&banks[name][offset..offset + bytes.len()], bytes);
                }
            }
            if span == 5505 {
                assert_eq!(expected.last().unwrap().rows, 1);
                assert_eq!(i32_metadata(&expected.last().unwrap().offsets), [0, 1]);
                // Negative control: a shared bank overwrites the first unit's lengths.
                let tail = &expected.last().unwrap().lengths;
                let mut shared = expected[0].lengths.clone();
                shared[..tail.len()].copy_from_slice(tail);
                assert_ne!(shared, expected[0].lengths);
            }
        }
        Ok(())
    }

    #[test]
    fn k31_index_metadata_keeps_full_physical_history_and_per_query_causality() -> Result<()> {
        for parity in [false, true] {
            let mut pool = if parity { cuteafd_engine::prefix::RefPagePool::parity(16, 64, 0) }
                else { cuteafd_engine::prefix::RefPagePool::new(16, 64) };
            if parity { pool.alloc_for(0..16)?; } else { pool.alloc(16)?; }
            let pages = [14, 9, 4, 3, 12, 5, 6, 7];
            for (start, rows) in [(0, 1), (63, 4), (127, 64), (255, 128)] {
                let sequences = [SequenceRows { slot: 0, start, rows, pages: &pages }];
                let base = AttentionRows::build(&sequences, 128, 2, 512, &pool, parity)?;
                let dsa = DsaRows::build(&sequences, rows, 8)?;
                let slots = dsa.slots.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
                assert_eq!(slots, (start..start + rows).map(|position|
                    i64::from(pages[position / 64]) * 64 + (position % 64) as i64).collect::<Vec<_>>());
                assert_eq!(i32_metadata(&dsa.lengths), (start + 1..=start + rows).map(|n| n as i32).collect::<Vec<_>>());
                assert_eq!(i32_metadata(&dsa.offsets), (0..=rows as i32).collect::<Vec<_>>());
                let physical = &i32_metadata(&dsa.table)[..(start + rows).div_ceil(64)];
                assert_eq!(physical, &pages[..physical.len()].iter().map(|p| *p as i32).collect::<Vec<_>>());
                if parity { assert_ne!(dsa.table, base.page_table); }
            }
        }
        let pages = [100, 7, 22, 19];
        let sequences = [SequenceRows { slot: 0, start: 2047, rows: 1, pages: &pages }];
        assert!(DsaRows::build(&sequences, 1, 8).is_err());
        let pages = (0..40).collect::<Vec<_>>();
        let dsa = DsaRows::build(&[SequenceRows { slot: 0, start: 2047, rows: 4, pages: &pages }], 4, 40)?;
        assert_eq!(i32_metadata(&dsa.selected_lengths), [2048; 4]);
        Ok(())
    }

    #[test]
    fn k31_gathered_index_tables_keep_causal_decode_tails_in_independent_banks() -> Result<()> {
        use cuteafd_loader_kimi_k3::{families::kimi_k3::allocation::DsaScratch, families::kimi_k3::config::KimiDsaConfig};
        let mut cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        cfg.dsa = Some(KimiDsaConfig { heads: 32, head_dim: 128, topk: 2048 });
        let mut layout = LaneLayout::new(&cfg, 5505, 2752, 8192, NativeScratch { kda: 16, mla: [16; 3] })?;
        layout.base = layout.base.with_dsa(&cfg, DsaScratch { producer: 16, selector: 16 })?;
        let mut pool = cuteafd_engine::prefix::RefPagePool::parity(128, 64, 0);
        pool.alloc_for(0..128)?;
        let pages = (0..128).map(|page| (((page / 2) * 37) % 64) * 2 + page % 2).collect::<Vec<u32>>();
        assert_eq!(pages.iter().copied().collect::<std::collections::BTreeSet<_>>().len(), pages.len());
        let windows = crate::shared::prefill_pipeline::prefill_units(5505, 2752, 3, 128)?;
        let mut banks = DSA_METADATA.map(|name| (name, vec![0xa5; layout.operands[name]]))
            .into_iter().collect::<BTreeMap<_, _>>();
        let mut expected = Vec::new();
        for (bank, window) in windows.iter().enumerate() {
            let start = 63 + window.start;
            let rows = window.len();
            let sequences = [SequenceRows { slot: 0, start, rows, pages: &pages }];
            let mut metadata = AttentionRows::build(&sequences, 2752, 1, 8192, &pool, true)?;
            let dsa = DsaRows::build(&sequences, rows, 128)?;
            assert_eq!(dsa.table.len(), if rows <= 64 { rows * 128 * 4 } else { 128 * 4 });
            let lengths = i32_metadata(&dsa.lengths);
            let table = i32_metadata(&dsa.table);
            for row in 0..rows {
                assert_eq!(lengths[row], (start + row + 1) as i32);
                let offset = if rows <= 64 { row * 128 } else { 0 };
                assert_eq!(&table[offset..offset + (start + rows).div_ceil(64)],
                    &pages[..(start + rows).div_ceil(64)].iter().map(|page| *page as i32).collect::<Vec<_>>());
            }
            let logical = metadata.mla_slots.chunks_exact(8)
                .map(|value| i64::from_le_bytes(value.try_into().unwrap())).collect::<Vec<_>>();
            assert_eq!(logical, (start as i64..(start + rows) as i64).collect::<Vec<_>>());
            assert_ne!(dsa.table, metadata.page_table);
            metadata.dsa = Some(dsa);
            metadata.check_layout(&layout)?;
            for (name, bytes) in metadata.dsa.as_ref().unwrap().uploads() {
                let (offset, capacity) = layout.metadata_extent(name, bank)?;
                assert!(bytes.len() <= capacity);
                banks.get_mut(name).unwrap()[offset..offset + bytes.len()].copy_from_slice(bytes);
            }
            expected.push(metadata);
        }
        assert_eq!(expected.last().unwrap().rows, 1);
        for (bank, metadata) in expected.iter().enumerate() {
            for (name, bytes) in metadata.dsa.as_ref().unwrap().uploads() {
                let (offset, _) = layout.metadata_extent(name, bank)?;
                assert_eq!(&banks[name][offset..offset + bytes.len()], bytes);
            }
        }
        Ok(())
    }

    #[test]
    fn packed_attention_metadata_matches_singletons_and_rejects_member_aliases() -> Result<()> {
        let mut pool = cuteafd_engine::prefix::RefPagePool::with_reserved(32, 64, 1);
        let pages = [pool.alloc(3)?, pool.alloc(3)?, pool.alloc(1)?];
        let mut sequences = [SequenceRows { slot: 2, start: 63, rows: 65, pages: &pages[0] },
            SequenceRows { slot: 0, start: 3, rows: 127, pages: &pages[1] },
            SequenceRows { slot: 1, start: 0, rows: 3, pages: &pages[2] }];
        let members = AttentionRows::packed(&sequences, 256, 4, 256, &pool)?;
        for (member, sequence) in members.iter().zip(&sequences) {
            let alone = AttentionRows::new(std::slice::from_ref(sequence), 256, 4, 256, &pool)?;
            assert_eq!(member.uploads(), alone.uploads());
            assert!(i32_metadata(&member.kda_first).iter().all(|&first| first == 0));
            assert!(i32_metadata(&member.kda_slots).iter().all(|&slot| slot == sequence.slot as i32));
        }
        sequences[2].slot = 2;
        assert!(AttentionRows::packed(&sequences, 256, 4, 256, &pool).is_err());
        sequences[2].slot = 1;
        sequences[2].pages = &pages[0];
        assert!(AttentionRows::packed(&sequences, 256, 4, 256, &pool).is_err());
        sequences[2].pages = &pages[2];
        assert!(AttentionRows::packed(&sequences, 194, 4, 256, &pool).is_err());
        Ok(())
    }

    #[test]
    fn attention_rows_keep_mla_shape_independent_of_sequence_partition() -> Result<()> {
        let mut pool = cuteafd_engine::prefix::RefPagePool::with_reserved(8, 64, 1);
        let a = pool.alloc(2)?;
        let b = pool.alloc(1)?;
        let metadata = AttentionRows::new(&[
            SequenceRows { slot: 3, start: 63, rows: 3, pages: &a },
            SequenceRows { slot: 1, start: 7, rows: 2, pages: &b },
        ], 64, 4, 256, &pool)?;
        assert_eq!((metadata.rows, metadata.sequences, metadata.width), (5, 2, 4));
        assert_eq!(i32_metadata(&metadata.kda_slots), [3, 3, 3, 1, 1]);
        assert_eq!(i32_metadata(&metadata.kda_first), [0, 0, 0, 3, 3]);
        assert_eq!(i32_metadata(&metadata.lengths), [64, 65, 66, 8, 9]);
        assert_eq!(i32_metadata(&metadata.offsets), [0, 1, 2, 3, 4, 5]);
        let physical = metadata.mla_slots.chunks_exact(8).map(|value|
            i64::from_le_bytes(value.try_into().unwrap())).collect::<Vec<_>>();
        assert_eq!(physical, [i64::from(a[0]) * 64 + 63, i64::from(a[1]) * 64,
            i64::from(a[1]) * 64 + 1, i64::from(b[0]) * 64 + 7, i64::from(b[0]) * 64 + 8]);
        let table = i32_metadata(&metadata.page_table);
        for row in 0..3 { assert_eq!(&table[row * 4..row * 4 + 4], &[a[0] as i32, a[1] as i32, 0, 0]); }
        for row in 3..5 { assert_eq!(&table[row * 4..row * 4 + 4], &[b[0] as i32, 0, 0, 0]); }
        let cfg = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(
            &cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let layout = LaneLayout::new(&cfg, 64, 64, 256, NativeScratch { kda: 16, mla: [16; 3] })?;
        metadata.check_layout(&layout)?;
        for (name, bytes) in metadata.uploads() { assert!(bytes.len() <= layout.operands[name]); }
        let narrow = LaneLayout::new(&cfg, 64, 64, 128, NativeScratch { kda: 16, mla: [16; 3] })?;
        assert!(metadata.check_layout(&narrow).is_err());
        let short = LaneLayout::new(&cfg, 4, 4, 256, NativeScratch { kda: 16, mla: [16; 3] })?;
        assert!(metadata.check_layout(&short).is_err());
        let single = AttentionRows::new(&[SequenceRows { slot: 0, start: 60, rows: 5, pages: &a }],
            64, 4, 256, &pool)?;
        assert_eq!(single.page_table.len(), metadata.page_table.len());
        assert_eq!(single.offsets, metadata.offsets);
        assert_eq!(single.lengths.len(), metadata.lengths.len());
        Ok(())
    }

    #[test]
    fn attention_rows_allow_shared_full_prefix_but_reject_shared_writes() -> Result<()> {
        let mut pool = cuteafd_engine::prefix::RefPagePool::new(8, 64);
        let prefix = pool.alloc(1)?;
        pool.share(&prefix);
        let a = [prefix[0], pool.alloc(1)?[0]];
        let b = [prefix[0], pool.alloc(1)?[0]];
        let rows = [SequenceRows { slot: 0, start: 64, rows: 1, pages: &a },
            SequenceRows { slot: 1, start: 64, rows: 1, pages: &b }];
        assert!(AttentionRows::new(&rows, 64, 2, 128, &pool).is_ok());
        assert!(AttentionRows::new(&[SequenceRows { slot: 0, start: 63, rows: 1, pages: &a }],
            64, 2, 128, &pool).is_err());
        let aliased = [SequenceRows { slot: 0, start: 64, rows: 1, pages: &a },
            SequenceRows { slot: 1, start: 64, rows: 1, pages: &a }];
        assert!(AttentionRows::new(&aliased, 64, 2, 128, &pool).is_err());
        Ok(())
    }

    #[test]
    fn parity_rows_separate_logical_gathered_history_from_compact_decode() -> Result<()> {
        let mut pool = cuteafd_engine::prefix::RefPagePool::parity(16, 64, 0);
        pool.alloc_for(0..16)?;
        let pages = [14, 9, 4, 3, 12, 5, 6, 7];
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let lane = LaneLayout::new(&cfg, 384, 128, 512, NativeScratch { kda: 16, mla: [16; 3] })?;
        for start in [0, 63, 64, 127, 255] { for rows in [1, 4, 64, 65, 128] {
            let sequences = [SequenceRows { slot: 1, start, rows, pages: &pages }];
            let metadata = AttentionRows::build(&sequences, 128, 2, 512, &pool, true)?;
            metadata.check_layout(&lane)?;
            assert_eq!(i32_metadata(&metadata.lengths), [(start + rows) as i32]);
            assert_eq!(i32_metadata(&metadata.offsets), [0, rows as i32]);
            assert_eq!(i32_metadata(&metadata.kda_slots), vec![1; rows]);
            assert_eq!(i32_metadata(&metadata.kda_first), vec![0; rows]);
            let logical = metadata.mla_slots.chunks_exact(8).map(|b|
                i64::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
            assert_eq!(logical, (start as i64..(start + rows) as i64).collect::<Vec<_>>());
            let visible_pages = (start + rows).div_ceil(64);
            assert_eq!(&i32_metadata(&metadata.page_table)[..visible_pages],
                &(0..visible_pages as i32).collect::<Vec<_>>());
            let context = metadata.context.as_ref().unwrap();
            assert!(context.decode.is_none());
            let gathered = context.gathered.as_ref().unwrap();
            for rank in 0..2 {
                let unit = &gathered[rank];
                assert_eq!(unit.history_pages, start.div_ceil(64));
                for owner in 0..2 {
                    let expected = pages[..start.div_ceil(64)].iter().skip(owner).step_by(2)
                        .map(|page| page >> 1).collect::<Vec<_>>();
                    assert_eq!(unit.tables[owner], expected);
                }
                let count = unit.commit.counts[0];
                let limit = context.commit_limit;
                let mut copied = 0;
                for block in 0..count {
                    let first = unit.commit.table[block] as usize;
                    let destination = unit.commit.table[limit + block] as usize;
                    let count = unit.commit.table[2 * limit + block] as usize;
                    assert!(first >= start && first + count <= start + rows);
                    assert_eq!(first / 64 % 2, rank);
                    assert_eq!(destination, (pages[first / 64] >> 1) as usize * 64 + first % 64);
                    copied += count;
                }
                assert_eq!(copied, (start..start + rows).filter(|position| position / 64 % 2 == rank).count());
                for format in [cuteafd_core::MlaKvLayout::Bf16, cuteafd_core::MlaKvLayout::Fp8] {
                    let scaled = context.commit_bytes(rank, format)?;
                    assert_eq!(scaled.len(), 3 * limit * 8);
                    for (actual, expected) in scaled.chunks_exact(8).zip(&unit.commit.table) {
                        assert_eq!(u64::from_le_bytes(actual.try_into().unwrap()),
                            expected * format.record_bytes() as u64);
                    }
                }
            }
            if rows <= 64 {
                let decode = AttentionRows::new(&sequences, 128, 2, 512, &pool)?;
                assert!(decode.context.as_ref().unwrap().gathered.is_none());
                assert!(decode.context.as_ref().unwrap().decode.is_some());
                assert_eq!(i32_metadata(&decode.lengths).len(), rows);
            }
        }}
        let packed = AttentionRows::packed(&[
            SequenceRows { slot: 0, start: 62, rows: 3, pages: &pages },
            SequenceRows { slot: 1, start: 64, rows: 1, pages: &[0, 1] },
        ], 128, 2, 512, &pool)?;
        for member in packed {
            assert!(member.context.as_ref().unwrap().gathered.is_some());
            assert_eq!(i32_metadata(&member.offsets), [0, member.rows as i32]);
        }
        assert!(AttentionRows::packed(&[
            SequenceRows { slot: 0, start: 62, rows: 3, pages: &pages },
            SequenceRows { slot: 1, start: 64, rows: 1, pages: &pages },
        ], 128, 2, 512, &pool).is_err());
        Ok(())
    }

    #[test]
    fn attention_rows_validate_slots_pool_pages_and_wide_prefill() -> Result<()> {
        let mut pool = cuteafd_engine::prefix::RefPagePool::with_reserved(8, 64, 1);
        let pages = pool.alloc(3)?;
        for (slot, start, rows, ids) in [(0, 0, 0, pages.as_slice()), (2, 0, 1, &pages[..1]),
            (0, 127, 2, pages.as_slice()), (0, 64, 1, &pages[..1]), (0, usize::MAX, 1, pages.as_slice()),
            (0, 0, 1, &[0][..]), (0, 0, 1, &[7][..]), (0, 0, 1, &[8][..]),
            (0, 63, 2, &[pages[0], pages[0]][..])] {
            assert!(AttentionRows::new(&[SequenceRows { slot, start, rows, pages: ids }],
                128, 2, 128, &pool).is_err());
        }
        let repeated = [SequenceRows { slot: 0, start: 0, rows: 1, pages: &pages[..1] },
            SequenceRows { slot: 0, start: 0, rows: 1, pages: &pages[1..2] }];
        assert!(AttentionRows::new(&repeated, 64, 2, 128, &pool).is_err());
        let wide = AttentionRows::new(&[SequenceRows { slot: 0, start: 1, rows: 65, pages: &pages }],
            128, 2, 128, &pool)?;
        assert_eq!((wide.rows, wide.sequences, wide.width), (65, 1, 2));
        assert_eq!(i32_metadata(&wide.lengths), [66]);
        assert_eq!(i32_metadata(&wide.offsets), [0, 65]);
        let multi_wide = [SequenceRows { slot: 0, start: 0, rows: 64, pages: &pages[..1] },
            SequenceRows { slot: 1, start: 0, rows: 1, pages: &pages[1..2] }];
        assert!(AttentionRows::new(&multi_wide, 128, 2, 128, &pool).is_err());
        let parity = cuteafd_engine::prefix::RefPagePool::parity(8, 64, 0);
        let sequence = [SequenceRows { slot: 0, start: 0, rows: 1, pages: &pages }];
        assert!(AttentionRows::new(&sequence, 64, 2, 128, &parity).is_err());
        let wrong_rows = cuteafd_engine::prefix::RefPagePool::new(8, 32);
        assert!(AttentionRows::new(&sequence, 64, 2, 128, &wrong_rows).is_err());
        assert!(AttentionRows::new(&[], 64, 2, 128, &pool).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIFETIME_FIXTURE_DIR; CPU-only fake DSO"]
    fn attention_uploads_reuse_primed_storage_and_retain_sources() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 1 };
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let mut layout = LaneLayout::new(&cfg, 64, 64, 128, NativeScratch { kda: 16, mla: [16; 3] })?;
        layout.operands.retain(|name, _| ATTENTION_METADATA.contains(name));
        layout.arena_offsets.clear();
        layout.arena_bytes = 0;
        let operands = device.run(|| layout.operands.iter().map(|(&name, &bytes)|
            Ok((name, Allocation::new(device, bytes, crate::shared::memory::TEST)?))).collect::<Result<BTreeMap<_, _>>>())?;
        let lane = Lane { stream: Rc::new(Stream::new(device)?), operands, arena: None, layout,
            window: None, metadata_bank: 0, core: None };
        lane.prime_attention()?;
        let primed = fixture.events()?;
        assert_eq!(primed.matches('C').count(), 6);
        assert_eq!(primed.matches('A').count(), 6);
        let mut pool = cuteafd_engine::prefix::RefPagePool::new(4, 64);
        let pages = pool.alloc(2)?;
        let a = AttentionRows::new(&[SequenceRows { slot: 0, start: 63, rows: 2, pages: &pages }],
            64, 2, 128, &pool)?;
        let b = AttentionRows::new(&[SequenceRows { slot: 1, start: 62, rows: 2, pages: &pages }],
            64, 2, 128, &pool)?;
        let pointers = ATTENTION_METADATA.map(|name| lane.buffer(name).unwrap().ptr);
        lane.upload_attention(&a)?;
        lane.upload_attention(&b)?;
        // The fixture defers DMA until a fence: staging B completes A's copy,
        // but must not overwrite A's pinned source before that completion.
        for (name, bytes) in a.uploads() {
            let buffer = lane.buffer(name)?;
            // SAFETY: CPU fake DSO allocated ordinary host memory and the
            // previous ordered-copy fence initialized exactly these bytes.
            let actual = unsafe { std::slice::from_raw_parts(buffer.ptr.cast::<u8>(), bytes.len()) };
            assert_eq!(actual, bytes);
        }
        let reused = fixture.events()?;
        assert_eq!(reused.matches('C').count(), 6);
        assert_eq!(reused.matches('A').count(), 6);
        assert_eq!(reused.matches('D').count(), 6);
        assert_eq!(ATTENTION_METADATA.map(|name| lane.buffer(name).unwrap().ptr), pointers);
        let mut wrong = b;
        wrong.width += 1;
        assert!(lane.upload_attention(&wrong).is_err());
        assert_eq!(fixture.events()?, reused, "reject bad stride before any upload");
        wrong.width -= 1;
        fixture.finish_ordered_uploads(&library)?;
        for (name, bytes) in wrong.uploads() {
            let buffer = lane.buffer(name)?;
            // SAFETY: the fixture's explicit completion initialized these live buffers.
            let actual = unsafe { std::slice::from_raw_parts(buffer.ptr.cast::<u8>(), bytes.len()) };
            assert_eq!(actual, bytes);
        }
        Ok(())
    }

    #[test]
    fn k31_index_uploads_retain_sources_and_graph_pointers_across_unit_banks() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_loader_kimi_k3::{families::kimi_k3::allocation::DsaScratch, families::kimi_k3::config::KimiDsaConfig};
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 1 };
        let mut cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        cfg.dsa = Some(KimiDsaConfig { heads: 32, head_dim: 128, topk: 2048 });
        let mut layout = LaneLayout::new(&cfg, 130, 65, 512, NativeScratch { kda: 16, mla: [16; 3] })?;
        layout.base = layout.base.with_dsa(&cfg, DsaScratch { producer: 16, selector: 16 })?;
        layout.operands.retain(|name, _| ATTENTION_METADATA.contains(name) || DSA_METADATA.contains(name));
        layout.arena_offsets.clear();
        layout.arena_bytes = 0;
        let operands = device.run(|| layout.operands.iter().map(|(&name, &bytes)|
            Ok((name, Allocation::new(device, bytes, crate::shared::memory::TEST)?))).collect::<Result<BTreeMap<_, _>>>())?;
        let mut lane = Lane { stream: Rc::new(Stream::new(device)?), operands,
            arena: None, layout, window: None, metadata_bank: 0, core: None };
        lane.prime_attention()?;
        let mut pool = cuteafd_engine::prefix::RefPagePool::parity(8, 64, 0);
        pool.alloc_for(0..8)?;
        let pages = [6, 5, 2, 7, 4, 1, 0, 3];
        let mut expected = Vec::new();
        let mut pointers = Vec::new();
        for (bank, start, rows) in [(0, 63, 65), (1, 128, 1)] {
            let sequences = [SequenceRows { slot: 0, start, rows, pages: &pages }];
            let mut metadata = AttentionRows::build(&sequences, 65, 1, 512, &pool, true)?;
            metadata.dsa = Some(DsaRows::build(&sequences, rows, 8)?);
            lane.metadata_bank = bank;
            pointers.push(DSA_METADATA.map(|name| lane.buffer(name).unwrap().ptr));
            lane.upload_attention(&metadata)?;
            expected.push(metadata);
        }
        fixture.finish_ordered_uploads(&library)?;
        let staged = fixture.events()?;
        for (bank, metadata) in expected.iter().enumerate() {
            lane.metadata_bank = bank;
            assert_eq!(DSA_METADATA.map(|name| lane.buffer(name).unwrap().ptr), pointers[bank]);
            for (name, bytes) in metadata.uploads().into_iter().chain(metadata.dsa.as_ref().unwrap().uploads()) {
                let buffer = lane.buffer(name)?;
                // SAFETY: the fake DSO allocates host memory; its ordered-copy
                // fence completed every source before these reads.
                let actual = unsafe { std::slice::from_raw_parts(buffer.ptr.cast::<u8>(), bytes.len()) };
                assert_eq!(actual, bytes);
            }
        }
        assert_ne!(pointers[0], pointers[1]);
        assert_eq!(fixture.events()?, staged, "reading retained graph views launches no work");
        Ok(())
    }

    #[test]
    fn packed_context_member_restore_preserves_residual_stride_for_k3_and_k31() {
        for sequences in [1usize, 4] {
            for packed in [1usize, 2, 5, 7, 8, 32, 256] {
                let original = Some(0..packed);
                let shape = Some(AttentionShape { rows: packed, sequences: sequences.min(packed) });
                let saved = ContextMemberView { window: original.clone(), bank: 2, attention: shape };
                let (mut window, mut bank, mut attention) = (Some(0..1), 0, None);
                // K3 and K3.1 both restore through the same helper.
                saved.restore(&mut window, &mut bank, &mut attention);
                assert_eq!(window, original);
                assert_eq!(bank, 2);
                assert_eq!(attention, shape);
                let arena_rows = window.as_ref().map_or(256, |w| w.len());
                assert_eq!(8 * arena_rows * 7168 * 2, 8 * packed * 7168 * 2);
            }
        }
        let layers = include_str!("layers.rs");
        assert!(layers.contains("map(LocalLane::save_context_member)"));
        assert!(layers.contains("local.restore_context_member(saved)"));
        let source = include_str!("device.rs").split("\n#[cfg(test)]\nmod ").next().unwrap();
        let k3 = source.split("pub fn attention_packed").nth(1).unwrap()
            .split("/// Stage immutable metadata").next().unwrap();
        assert!(k3.contains("let saved = self.save_context_member()"));
        assert!(k3.contains("self.restore_context_member(saved)"));
    }

    #[test]
    fn persistent_local_lane_never_drains_per_operator_and_keeps_device_routes() {
        let source = include_str!("device.rs").split("\n#[cfg(test)]\nmod ").next().unwrap();
        let owner = source.split("pub struct LocalLane").nth(1).unwrap().split("/// Head handles").next().unwrap();
        assert!(owner.contains("programs: Rc<NativePrograms"));
        assert!(owner.contains("layers: Vec<Rc<super::weights::LayerWeights"));
        assert!(owner.contains("kda: Rc<super::state::KdaBank"));
        assert!(owner.contains("mla: Rc<super::mla::CacheBank"));
        assert!(owner.contains("kda.check_reader(lane_index, &lane.stream)?"));
        assert!(owner.contains("mla.check_reader(lane_index, &lane.stream)?"));
        assert!(owner.contains("drain_or_abort(\"Kimi persistent local lane\")"));
        let methods = owner.split("impl<'a> LocalLane").nth(1).unwrap();
        for forbidden in [".drain(", "drain_or_abort", ".wait(", "synchronize", "Allocation::new", "sm_count()"] {
            assert!(!methods.contains(forbidden), "operator path contains {forbidden}");
        }
        assert!(methods.contains("Result<(cuteafd_ffi::KimiRoutes, CuteafdDeviceBuffer)>"));
        assert!(methods.contains("wire_grid.blocks(rows, 3584)"));
        assert!(!methods.contains("Result<Vec<Routes>>"));
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIFETIME_FIXTURE_DIR; CPU-only fake DSO"]
    fn lane_destruction_drains_before_operands_with_retained_stream() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 1 };
        let stream = Rc::new(Stream::new(device)?);
        let lane = Lane { stream: stream.clone(),
            operands: BTreeMap::from([("delta", Allocation::new(device, 16, crate::shared::memory::TEST)?)]),
            arena: Some(Allocation::new(device, 32, crate::shared::memory::TEST)?),
            layout: LaneLayout { base: cuteafd_loader_kimi_k3::families::kimi_k3::allocation::NativeLaneLayout {
                rows: 1, unit: 1, decode_rows: 64, max_context: 64, operands: BTreeMap::from([("delta", 16)]),
                arena_offsets: BTreeMap::new(), arena_bytes: 32 }, core: None }, window: None, metadata_bank: 0, core: None };
        assert!(!fixture.events()?.contains('d'));
        drop(lane);
        let events = fixture.events()?;
        let first_free = events.find('d').ok_or_else(|| anyhow::anyhow!("lane released no storage"))?;
        assert_eq!(events[..first_free].matches('S').count(), 1,
            "lane teardown must drain even when another owner retains its stream: {events}");
        assert_eq!(events.matches('d').count(), 2);
        drop(stream);
        Ok(())
    }

    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIFETIME_FIXTURE_DIR; CPU-only fake DSO"]
    fn entry_token_io_retains_weights_and_drains_before_storage() -> Result<()> {
        use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
        use cuteafd_core::{DType, TensorInfo, TensorRole};
        use cuteafd_loader_io::LoadedTensor;
        use super::super::weights::GlobalLayout;
        let fixture = Fixture::build()?;
        let library = fixture.load()?;
        let device = Device { library: &library, id: 1 };
        let mut cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        cfg.hidden = 4;
        cfg.vocab_size = 8;
        let layout = GlobalLayout::pair(&cfg)?;
        let packed = layout[0].pack(&cfg, |name| Ok(LoadedTensor {
            info: TensorInfo { name: name.into(), file: "test".into(), dtype: DType::Bf16,
                shape: vec![8, 4], byte_offset: 0, byte_length: 64, role: TensorRole::Other,
                layer_id: None, expert_id: None, is_quantization_metadata: false },
            source_path: "test".into(), bytes: vec![0; 64], elapsed_micros: 0, sha256: String::new(),
        }))?;
        let weights = Rc::new(super::super::weights::coordinator_golden_tests::baseline_global(
            device, &layout[0], packed)?);
        let weak = Rc::downgrade(&weights);
        let stream = Rc::new(Stream::new(device)?);
        let io = IoLayout { rank: 0, ranks: 2, rows: 16, decode_rows: 64, hidden: 4, vocab: 8, core_head:false }
            .allocate(device, stream.clone(), weights.clone())?;
        drop(weights);
        drop(stream);
        assert!(weak.upgrade().is_some());
        assert!(!fixture.events()?.contains('d'));
        drop(io);
        assert!(weak.upgrade().is_none());
        let events = fixture.events()?;
        let first_free = events.find('d').ok_or_else(|| anyhow::anyhow!("token IO released no storage"))?;
        assert_eq!(events[..first_free].matches('S').count(), 2, "lane drains before IDs/weights free: {events}");
        assert_eq!(events.matches('d').count(), 2, "one IDs and one embedding allocation: {events}");
        Ok(())
    }

    #[test]
    fn token_io_rejects_aliases_other_devices_and_wrapping_addresses() -> Result<()> {
        let buffer = |ptr, bytes, device_id| CuteafdDeviceBuffer {
            ptr: ptr as *mut std::ffi::c_void, bytes, device_id, flags: 0,
        };
        let a = buffer(4096usize, 128, 0);
        io_disjoint(a, buffer(4224, 64, 0))?;
        io_disjoint(buffer(4000, 96, 0), a)?;
        for other in [a, buffer(4200, 64, 0), buffer(4095, 2, 0), buffer(8192, 64, 1),
            buffer(0, 64, 0), buffer(usize::MAX - 16, 32, 0)] {
            assert!(io_disjoint(a, other).is_err());
            assert!(io_disjoint(other, a).is_err());
        }
        Ok(())
    }

    #[test]
    fn head_output_extent_is_independent_of_prefill_span() -> Result<()> {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        for ranks in [1, 2] {
            for rank in 0..ranks {
                let decode = IoLayout::for_ranks(&cfg, rank, 64, &Default::default(), ranks)?;
                for rows in [64, 512, 4096, 8256] {
                    let prefill = IoLayout::for_ranks(&cfg, rank, rows, &Default::default(), ranks)?;
                    assert_eq!(prefill.logit_rows(), 64);
                    assert_eq!(prefill.extents()[1], decode.extents()[1]);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn token_io_extents_are_native_bounded_and_lane_private() -> Result<()> {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        for rows in [1, 16, 64, 4096, 8192, 8256] {
            let entry = IoLayout::new(&cfg, 0, rows)?;
            let terminal = IoLayout::new(&cfg, 1, rows)?;
            assert_eq!(entry.extents(), [rows * 4, 0, 0]);
            assert_eq!(terminal.extents(), [0, rows.min(64) * 163840 * 4, VOCABULARY_HEAD_WORKSPACE]);
            for rank in [&entry, &terminal] {
                assert_ne!(rank.demand(0)?.group, rank.demand(1)?.group);
                assert_eq!(rank.demand(0)?.bytes, rank.extents().into_iter().sum::<usize>() as u64);
                assert!(rank.demand(2).is_err());
            }
        }
        assert!(IoLayout::new(&cfg, 0, 8192).is_ok(), "token ids span a two-unit lane");
        for (rank, rows) in [(2, 1), (0, 0), (1, 8257)] {
            assert!(IoLayout::new(&cfg, rank, rows).is_err());
        }
        let source = include_str!("device.rs").split("\n#[cfg(test)]\nmod ").next().unwrap();
        assert!(source.contains(".vocabulary_head_rows("));
        assert!(source.contains("crate::shared::target_head::launch("));
        assert!(!source.contains(".vocab_head_rows("));
        Ok(())
    }


    #[test]
    fn native_head_reuses_layer_scratch_and_drops_only_legacy_head_workspace() -> Result<()> {
        use cuteafd_loader_kimi_k3::{families::kimi_k3::core::CoreInventory, families::kimi_k3::core::CoreProjection, families::kimi_k3::core::CoreSplit};
        use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
        let cfg=KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let stem="language_model.lm_head".to_owned();
        let core=CoreInventory { selected_core_view: None, shared_pmul_k2: false, native: BTreeMap::new(), projections:BTreeMap::from([(stem.clone(),CoreProjection{stem,bits:6,
            codebook:Exl3Codebook::Mcg,shape:[cfg.vocab_size,cfg.hidden],stored_outputs:cfg.vocab_size,
            source_bytes:0,split:CoreSplit::Whole})])};
        for rows in [1,8,64,4096] {
            assert_eq!(IoLayout::with_core(&cfg,0,rows,&core)?,IoLayout::new(&cfg,0,rows)?);
            let native=IoLayout::with_core(&cfg,1,rows,&core)?;
            assert_eq!(native.extents(),[0,rows.min(64)*cfg.vocab_size*4,0]);
            assert_eq!(IoLayout::new(&cfg,1,rows)?.demand(0)?.bytes-native.demand(0)?.bytes,
                VOCABULARY_HEAD_WORKSPACE as u64);
        }
        Ok(())
    }

    #[test]
    fn single_owner_token_io_combines_entry_and_terminal_extents() -> Result<()> {
        use cuteafd_loader_kimi_k3::{families::kimi_k3::core::CoreInventory, families::kimi_k3::core::CoreProjection, families::kimi_k3::core::CoreSplit};
        use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let stem = "language_model.lm_head".to_owned();
        let core = CoreInventory { selected_core_view: None, shared_pmul_k2: false, native: BTreeMap::new(), projections: BTreeMap::from([(stem.clone(), CoreProjection {
            stem, bits: 6, codebook: Exl3Codebook::Mcg, shape: [cfg.vocab_size, cfg.hidden],
            stored_outputs: cfg.vocab_size, source_bytes: 0, split: CoreSplit::Whole })]) };
        for rows in [1, 64, 8256] {
            for inventory in [&CoreInventory::default(), &core] {
                let whole = IoLayout::for_ranks(&cfg, 0, rows, inventory, 1)?;
                let pair = [IoLayout::with_core(&cfg, 0, rows, inventory)?,
                    IoLayout::with_core(&cfg, 1, rows, inventory)?];
                assert_eq!(whole.extents(), [rows * 4, rows.min(64) * cfg.vocab_size * 4,
                    if inventory.projections.is_empty() { VOCABULARY_HEAD_WORKSPACE } else { 0 }]);
                assert_eq!(whole.demand(0)?.gpu, 0);
                assert_eq!(whole.demand(0)?.bytes, pair.iter().map(|io| io.demand(0).unwrap().bytes).sum::<u64>());
            }
        }
        for (rank, ranks) in [(1, 1), (0, 0), (0, 3)] {
            assert!(IoLayout::for_ranks(&cfg, rank, 64, &core, ranks).is_err());
        }
        Ok(())
    }

    #[test]
    fn fused_residual_schedule_matches_every_layer_and_output_frontier() {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config()).unwrap();
        let mut stored = 0;
        for layer in 0..cfg.layers {
            let attention = residual_site(&cfg, MixSite::Attention(layer)).unwrap();
            assert_eq!(attention.candidates, stored + 1);
            assert_eq!(attention.prefix, if layer == 0 { KimiPrefixMode::Keep } else { KimiPrefixMode::Add });
            assert_eq!(attention.append, layer % cfg.residual_block == 0);
            if attention.append { stored += 1; }
            let ffn = residual_site(&cfg, MixSite::Ffn(layer)).unwrap();
            assert_eq!(ffn.candidates, stored + 1);
            assert_eq!(ffn.prefix, if attention.append { KimiPrefixMode::Replace } else { KimiPrefixMode::Add });
            assert!(!ffn.append);
        }
        let output = residual_site(&cfg, MixSite::Output).unwrap();
        assert_eq!(output.candidates, 9);
        assert_eq!(output.prefix, KimiPrefixMode::Add);
        assert!(!output.append);
        assert!(residual_site(&cfg, MixSite::Attention(cfg.layers)).is_err());
        assert!(residual_site(&cfg, MixSite::Ffn(cfg.layers)).is_err());
    }

    #[test]
    fn owned_mla_and_kda_keep_replicated_stored_residuals_bit_equal() -> Result<()> {
        use cuteafd_loader_kimi_k3::{families::kimi_k3::config::KimiAttention, families::kimi_k3::reference::bf16};
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let embedding = (0..32).map(|i| bf16((i as f32 - 15.0) / 13.0)).collect::<Vec<_>>();
        let mut prefixes = [embedding.clone(), embedding.clone()];
        let mut stored: [Vec<Vec<f32>>; 2] = [vec![], vec![]];
        let mut hidden = embedding;
        let mut expected_stored = vec![];
        let mut previous_ffn = vec![0.0; hidden.len()];
        let bits = |row: &[f32]| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let add = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| bf16(a + b)).collect::<Vec<_>>();
        let apply = |prefix: &mut Vec<f32>, blocks: &mut Vec<Vec<f32>>, site: KimiResidualSite, delta: &[f32]| {
            *prefix = match site.prefix {
                KimiPrefixMode::Keep => prefix.clone(),
                KimiPrefixMode::Add => add(prefix, delta),
                KimiPrefixMode::Replace => delta.to_vec(),
            };
            if site.append { blocks.push(prefix.clone()); }
            assert_eq!(site.candidates, blocks.len() + usize::from(!site.append));
        };
        let mut mla_ordinal = 0;
        for layer in 0..cfg.layers {
            let attention = residual_site(&cfg, MixSite::Attention(layer))?;
            for rank in 0..2 { apply(&mut prefixes[rank], &mut stored[rank], attention, &previous_ffn); }
            if layer % cfg.residual_block == 0 { expected_stored.push(hidden.clone()); }
            for rank in 0..2 {
                assert_eq!(bits(&prefixes[rank]), bits(&hidden), "attention prefix layer {layer} rank {rank}");
                assert_eq!(stored[rank].iter().map(|row| bits(row)).collect::<Vec<_>>(),
                    expected_stored.iter().map(|row| bits(row)).collect::<Vec<_>>());
            }
            let partials: [Vec<f32>; 2] = std::array::from_fn(|rank| (0..hidden.len())
                .map(|i| bf16(((layer * 17 + i * 3 + rank * 5) % 61) as f32 / 29.0 - 1.0)).collect());
            let attended = match cfg.attention[layer] {
                KimiAttention::Kda => {
                    // Both ranks use the same operand order at the TP2 meet.
                    let result = add(&partials[0], &partials[1]);
                    [result.clone(), result]
                }
                KimiAttention::Mla => {
                    let owner = mla_ordinal % 2;
                    mla_ordinal += 1;
                    let mut local = [vec![f32::NAN; hidden.len()], vec![f32::NAN; hidden.len()]];
                    local[owner] = partials[owner].clone();
                    // Model the shared after-attention hop: only the attended
                    // BF16 delta moves, never the prefix or stored arena slots.
                    local[1 - owner] = local[owner].clone();
                    local
                }
            };
            let ffn_site = residual_site(&cfg, MixSite::Ffn(layer))?;
            for rank in 0..2 { apply(&mut prefixes[rank], &mut stored[rank], ffn_site, &attended[rank]); }
            let expected_prefix = if layer % cfg.residual_block == 0 { attended[0].clone() }
                else { add(&hidden, &attended[0]) };
            for rank in 0..2 {
                assert_eq!(bits(&prefixes[rank]), bits(&expected_prefix), "FFN prefix layer {layer} rank {rank}");
                assert_eq!(stored[rank].iter().map(|row| bits(row)).collect::<Vec<_>>(),
                    expected_stored.iter().map(|row| bits(row)).collect::<Vec<_>>());
            }
            previous_ffn = (0..hidden.len()).map(|i| bf16(((layer + i * 7) % 37) as f32 / 31.0 - 0.5)).collect();
            hidden = add(&expected_prefix, &previous_ffn);
        }
        let output = residual_site(&cfg, MixSite::Output)?;
        for rank in 0..2 {
            apply(&mut prefixes[rank], &mut stored[rank], output, &previous_ffn);
            assert_eq!(bits(&prefixes[rank]), bits(&hidden));
        }
        assert_eq!(mla_ordinal, 24);
        assert_eq!(stored[0].iter().map(|row| bits(row)).collect::<Vec<_>>(),
            stored[1].iter().map(|row| bits(row)).collect::<Vec<_>>());
        Ok(())
    }

    #[test]
    fn native_scratch_uses_each_manifest_peak_and_checks_total_overflow() -> Result<()> {
        let scratch = NativeScratch::combine([1024, 4096],
            [[256, 1024, 4096], [512, 2048, 2048], [128, 8192, 1024]])?;
        assert_eq!(scratch, NativeScratch { kda: 4096, mla: [512, 8192, 4096] });
        assert_eq!(scratch.bytes()?, 16_896);
        assert!(NativeScratch::combine([usize::MAX, 1], [[1, 0, 0]]).is_err());
        assert!(NativeScratch::combine([0, 0], [[0, usize::MAX, 1]]).is_err());
        Ok(())
    }

    #[test]
    fn lane_layout_uses_native_extents_without_hidden_engine_allowances() -> Result<()> {
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let scratch = NativeScratch { kda: 4096, mla: [512, 0, 1024] };
        for rows in [1, 16, 4096] {
            let layout = LaneLayout::new(&cfg, rows, (rows).min(4096), 1_048_576, scratch)?;
            assert_eq!(layout.operands["residual arena"], KimiResidual::arena_bytes(rows)?);
            assert_eq!(layout.operands["gate-up"], rows * 2 * 16896 * 2);
            assert_eq!(layout.metadata_extent("MLA page table", 0)?.1, rows.min(64) * 16384 * 4);
            assert_eq!(layout.operands["KDA normalized"], rows * 6144 * 2);
            assert_eq!(layout.operands["MLA query"], rows * 96 * 576 * 2);
            assert_eq!(layout.operands["expert wire"], rows * KimiExpertInput::ROW_BYTES);
            assert_eq!(layout.operands["MLA attention scratch"], 16);
            let separate = layout.operands.iter().filter(|(name, _)| !layout.arena_offsets.contains_key(*name))
                .map(|(_, bytes)| bytes).sum::<usize>();
            assert_eq!(layout.bytes()?, separate + layout.arena_bytes);
            assert!(layout.bytes()? < layout.operands.values().sum::<usize>());
            for phase in SCRATCH_PHASES {
                for (i, &a) in phase.iter().enumerate() {
                    let start = layout.arena_offsets[a];
                    assert_eq!(start % ARENA_ALIGNMENT, 0);
                    assert!(start + layout.operands[a] <= layout.arena_bytes);
                    for &b in &phase[..i] {
                        assert!(start >= layout.arena_offsets[b] + layout.operands[b]);
                    }
                }
            }
            for name in ATTENTION_METADATA.into_iter().chain(["residual arena", "delta", "normalized",
                "attention output", "ffn output", "shared output", "routed output", "combined output",
                "route ids", "route weights", "expert wire", "expert combined", "latent normalized"]) {
                assert!(!layout.arena_offsets.contains_key(name), "persistent/cross-stream operand {name}");
            }
            assert_eq!(layout.demand(1, 0)?.bytes, layout.bytes()? as u64);
            assert!(layout.demand(2, 0).is_err());
            assert!(layout.demand(0, 2).is_err());
        }
        for (rows, context) in [(0, 1), (8257, 1), (1, 0), (1, 1_048_577)] {
            assert!(LaneLayout::new(&cfg, rows, (rows).min(4096), context, scratch).is_err());
        }
        // Shared lanes include the rounded three-wave span; units stay at most 4096 rows.
        assert!(LaneLayout::new(&cfg, 8192, 4096, 1_048_576, scratch).is_ok());
        assert!(LaneLayout::new(&cfg, 8192, 4097, 1_048_576, scratch).is_err());
        assert!(LaneLayout::new(&cfg, 1, 1, 1, NativeScratch { kda: usize::MAX, mla: [0; 3] }).is_err());
        Ok(())
    }

    /// Vector-clock model: host enqueue order is not a completion dependency.
    /// A phase's consumers retain all of its views conservatively until the last
    /// native stage, even when an individual stage only touches a subset.
    #[test]
    fn phase_arena_layer_sequences_require_stream_order_or_event_join() -> Result<()> {
        struct Use { phase: usize, clock: [usize; 2] }
        struct Schedule<'l> {
            layout: &'l LaneLayout,
            clocks: [[usize; 2]; 2],
            uses: Vec<Use>,
        }
        impl Schedule<'_> {
            fn kernel(&mut self, stream: usize, phase: Option<usize>) -> Result<()> {
                self.clocks[stream][stream] += 1;
                let clock = self.clocks[stream];
                if let Some(phase) = phase {
                    for prior in &self.uses {
                        let ordered = prior.clock.iter().zip(clock).all(|(&a, b)| a <= b);
                        for &a in SCRATCH_PHASES[prior.phase] {
                            for &b in SCRATCH_PHASES[phase] {
                                let start_a = self.layout.arena_offsets[a];
                                let start_b = self.layout.arena_offsets[b];
                                let overlap = start_a < start_b + self.layout.operands[b]
                                    && start_b < start_a + self.layout.operands[a];
                                ensure!(!overlap || ordered, "unordered arena reuse: {a} -> {b}");
                            }
                        }
                    }
                    self.uses.push(Use { phase, clock });
                }
                Ok(())
            }
            fn record(&self, stream: usize) -> [usize; 2] { self.clocks[stream] }
            fn wait(&mut self, stream: usize, event: [usize; 2]) {
                for (clock, completed) in self.clocks[stream].iter_mut().zip(event) {
                    *clock = (*clock).max(completed);
                }
            }
        }
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        for rows in [1, 4, 16, 64, 4096] {
            let layout = LaneLayout::new(&cfg, rows, (rows).min(4096), 1_048_576,
                NativeScratch { kda: 4096, mla: [1024, 8192, 4096] })?;
            let make = || Schedule { layout: &layout, clocks: [[0; 2]; 2], uses: Vec::new() };
            // Walk every layer, including both attention kinds, dense and routed
            // FFNs. All actual arena-consuming launches use the retained lane stream.
            let mut serial = make();
            for layer in 0..cfg.layers {
                serial.kernel(0, None)?; // attention residual mix
                match cfg.attention[layer] {
                    cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Kda => {
                        serial.kernel(0, Some(0))?; // recurrent producer
                        serial.kernel(0, Some(0))?; // normalized output projection consumer
                    }
                    cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Mla => {
                        for _ in 0..3 { serial.kernel(0, Some(1))?; } // producer, attention, output
                    }
                }
                serial.kernel(0, None)?; // attention publication + FFN residual mix
                if !cfg.dense[layer] { serial.kernel(0, None)?; } // route/down/wire + expert enqueue/reduce
                for _ in 0..3 { serial.kernel(0, Some(2))?; } // gate-up, activation, down
                if !cfg.dense[layer] { serial.kernel(0, None)?; } // intake/reduce/latent-up/combine
            }
            // A consumer on a second stream extends the old phase lifetime.
            // Waiting only for its producer does not permit arena reuse.
            for attention in [0, 1] {
                let mut asynchronous = make();
                asynchronous.kernel(0, Some(attention))?;
                let produced = asynchronous.record(0);
                asynchronous.wait(1, produced);
                asynchronous.kernel(1, Some(attention))?;
                assert!(asynchronous.kernel(0, Some(2)).is_err());
                let consumed = asynchronous.record(1);
                asynchronous.wait(0, consumed);
                asynchronous.kernel(0, Some(2))?;

                let mut early_reuse = make();
                early_reuse.kernel(0, Some(attention))?;
                assert!(early_reuse.kernel(1, Some(2)).is_err());
                early_reuse.wait(1, early_reuse.record(0));
                early_reuse.kernel(1, Some(2))?;
            }
        }
        // Production has no second-stream arena user; peer/intake operands are
        // separate. Keep the native launch stream contract visible to this guard.
        let source = include_str!("device.rs").split("\n#[cfg(test)]\nmod ").next().unwrap();
        let operators = source.split("pub fn attention(&mut self").nth(1).unwrap()
            .split("/// A scheduler-owned sequence stretch").next().unwrap();
        assert!(!operators.contains("Stream::new"));
        assert!(!operators.contains("peer.stream"));
        assert!(operators.contains("self.lane.stream.raw"));
        Ok(())
    }

    #[test]
    fn core_stage_arena_preserves_bf16_offsets_and_full_prefill_capacity() -> Result<()> {
        use cuteafd_loader_kimi_k3::{families::kimi_k3::allocation::CORE_MEET_PLANES, families::kimi_k3::core::lane_extents};
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        // Installed-package peaks; the split KDA recurrence is larger than fused.
        let scratch = NativeScratch { kda: 629_464_064,
            mla: [168_296_448, 101_056_512, 201_326_592] };
        for (rows, unit) in [(1, 1), (4, 4), (16, 16), (63, 63), (64, 64), (4096, 4096), (8192, 4096), (8256, 2752), (8192, 2048)] {
            for larger in [false, true] {
                let split = if larger { 630_905_856 } else { scratch.kda };
                let stages = lane_extents(rows, unit, scratch.kda, scratch.mla[0], split, 0)?;
                let base = LaneLayout::new(&cfg, rows, unit, 1_048_576, scratch)?;
                let shared = base.base.clone().with_core_stages(stages.clone())?;
                for (&name, &offset) in &base.arena_offsets {
                    assert_eq!(shared.arena_offsets[name], offset, "BF16 offset {name}");
                }
                assert_eq!(shared.rows, rows);
                for name in CORE_MEET_PLANES {
                    assert!(!shared.arena_offsets.contains_key(name));
                    let element_bytes = if name == "K6 reduced" { 4 } else { 2 };
                    assert_eq!(shared.operands[name], rows * 7168 * element_bytes);
                }
                for phase in shared.core_phases() {
                    for (i, &a) in phase.iter().enumerate() {
                        let start = shared.arena_offsets[a];
                        assert_eq!(start % ARENA_ALIGNMENT, 0);
                        assert!(start + shared.operands[a] <= shared.arena_bytes);
                        for &b in &phase[..i] {
                            assert!(start + shared.operands[a] <= shared.arena_offsets[b]
                                || shared.arena_offsets[b] + shared.operands[b] <= start,
                                "live overlap {a} / {b}");
                        }
                    }
                }
                if unit == 4096 && larger {
                    // Hook-local scratch serves one unit: the 8192-row lane
                    // keeps the 4096-row arena; only row planes double.
                    assert_eq!(base.arena_bytes, 1_340_473_344);
                    assert_eq!(shared.arena_bytes, base.arena_bytes);
                    // Two retained BF16 planes and the ordered F32 sum over the lane.
                    let meets = rows * 7168 * (2 + 2 + 4);
                    let old = stages.values().sum::<usize>();
                    let added = shared.bytes()? - base.bytes()?;
                    assert_eq!(old - meets, 1_554_701_312 - 352_321_536);
                    assert_eq!(added, meets);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn captured_core_phases_require_lane_order_and_fenced_peer_meets() -> Result<()> {
        use cuteafd_loader_kimi_k3::{families::kimi_k3::allocation::CORE_MEET_PLANES, families::kimi_k3::core::lane_extents};
        struct Schedule<'a> {
            layout: &'a cuteafd_loader_kimi_k3::families::kimi_k3::allocation::NativeLaneLayout,
            clocks: [[usize; 2]; 2],
            uses: Vec<(&'static str, [usize; 2])>,
        }
        impl Schedule<'_> {
            fn overlap(&self, a: &str, b: &str) -> bool {
                match (self.layout.arena_offsets.get(a), self.layout.arena_offsets.get(b)) {
                    (Some(&a0), Some(&b0)) => a0 < b0 + self.layout.operands[b]
                        && b0 < a0 + self.layout.operands[a],
                    (None, None) => a == b,
                    _ => false,
                }
            }
            fn kernel(&mut self, stream: usize, operands: &[&'static str]) -> Result<()> {
                self.clocks[stream][stream] += 1;
                let clock = self.clocks[stream];
                for &(prior, finished) in &self.uses {
                    let ordered = finished.iter().zip(clock).all(|(&a, b)| a <= b);
                    for &next in operands {
                        ensure!(ordered || !self.overlap(prior, next),
                            "unfenced captured reuse {prior} -> {next}");
                    }
                }
                self.uses.extend(operands.iter().map(|&name| (name, clock)));
                Ok(())
            }
            fn wait(&mut self, stream: usize, event: [usize; 2]) {
                for (clock, finished) in self.clocks[stream].iter_mut().zip(event) {
                    *clock = (*clock).max(finished);
                }
            }
            fn meet(&mut self, partial: &'static str) -> Result<()> {
                // Protocol::producers joins the exact lane before peer.push;
                // Protocol::consumer joins reduction before the next lane node.
                self.kernel(0, &[partial])?;
                self.wait(1, self.clocks[0]);
                self.kernel(1, &[partial, "K6 reduced"])?;
                self.wait(0, self.clocks[1]);
                Ok(())
            }
        }
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        for (rows, unit) in [(1, 1), (4, 4), (16, 16), (64, 64), (4096, 4096), (8192, 4096), (8256, 2752), (8192, 2048)] {
            let scratch = NativeScratch { kda: 629_464_064,
                mla: [168_296_448, 101_056_512, 201_326_592] };
            let layout = LaneLayout::new(&cfg, rows, unit, 1_048_576, scratch)?.base.with_core_stages(
                lane_extents(rows, unit, scratch.kda, scratch.mla[0], 630_905_856, 0)?)?;
            let phases = layout.core_phases();
            let make = || Schedule { layout: &layout, clocks: [[0; 2]; 2], uses: Vec::new() };
            let mut captured = make();
            for layer in 0..cfg.layers {
                // Mixed checkpoints retain fused BF16 captures between K6 ones.
                if layer % 2 == 0 {
                    let phase = usize::from(cfg.attention[layer]
                        == cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Mla);
                    captured.kernel(0, SCRATCH_PHASES[phase])?;
                } else {
                    let range = if cfg.attention[layer]
                        == cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiAttention::Kda { 0..3 } else { 3..7 };
                    for phase in &phases[range] { captured.kernel(0, phase)?; }
                    captured.meet("K6 attention partial")?;
                }
                for phase in &phases[7..] { captured.kernel(0, phase)?; }
                captured.meet("K6 FFN partial")?;
            }
            for phase in &phases {
                let mut missing_producer = make();
                missing_producer.kernel(0, phase)?;
                assert!(missing_producer.kernel(1, phase).is_err());
                missing_producer.wait(1, missing_producer.clocks[0]);
                missing_producer.kernel(1, phase)?;
                // An exchange-stream reader extends the phase lifetime until
                // its consumer event is joined, not merely host-enqueued.
                assert!(missing_producer.kernel(0, phase).is_err());
                missing_producer.wait(0, missing_producer.clocks[1]);
                missing_producer.kernel(0, phase)?;
            }
            let mut parallel = make();
            parallel.kernel(1, &CORE_MEET_PLANES)?;
            for phase in &phases { parallel.kernel(0, phase)?; }
        }
        // The captured helper functions propagate the caller's lane stream;
        // exchange reduction touches only the retained, non-arena meet planes.
        let source = include_str!("core_runtime.rs");
        let projected = source.split("pub fn kda_projected").nth(1).unwrap()
            .split("pub struct CorePrograms").next().unwrap();
        assert!(!projected.contains("Stream::new") && !projected.contains("peer.stream"));
        assert!(projected.contains("core.launch(weights,batch,stream)"));
        assert!(projected.contains("situ.launch(rows,gate_up,activated,stream)"));
        let layers = include_str!("layers.rs").split("#[cfg(test)]").next().unwrap();
        assert!(layers.contains("cuda_stream_wait_event"));
        let bindings = include_str!("layers.rs").split("fn meet_core").nth(1).unwrap()
            .split("fn transfer").next().unwrap();
        let compact: String = bindings.split_whitespace().collect();
        let mut remaining = compact.as_str();
        for step in ["exchange.wait(rank,self.lane)?", "exchange.on(rank,||self.local[rank].reduce_core(",
            "exchange.stream(rank)))?", "self.protocol.consumer(self.lane,rank)?"] {
            (_, remaining) = remaining.split_once(step)
                .with_context(|| format!("missing or out-of-order core meet step {step}"))?;
        }
        Ok(())
    }

    #[test]
    fn unbound_ops_name_their_work_item() {
        let cfg = cuteafd_loader_kimi_k3::families::kimi_k3::config::KimiK3Config::from_hf(
            &cuteafd_loader_placement::plan::testing::kimi_k3_config()).unwrap();
        let plane = Plane { ptr: std::ptr::null_mut(), rows: 1, width: cfg.hidden };
        let error = super::super::block::forward(&cfg, &mut Pending, plane, cfg.layers).unwrap_err().to_string();
        // Layer 0 runs no attention mix: the first op is its input norm.
        assert!(error.contains("Kimi K3 norm") && error.contains("#273"), "{error}");
        let error = Pending.kda(0, &plane).unwrap_err().to_string();
        assert!(error.contains("W6"), "{error}");
    }
}

/// # Safety
/// `ids` contains exactly `rows * topk` canonical selections on `stream`.
unsafe fn record_kimi_routes(tally: Option<cuteafd_ffi::expert_usage::RouteTally<'_>>,
    ids: *const std::ffi::c_void, rows: usize, stream: *mut std::ffi::c_void) -> Result<()> {
    if let Some(tally) = tally {
        // SAFETY: the caller owns real, unpadded router rows until this stream completes.
        unsafe { tally.record(ids, rows, None, u32::MAX, true, stream)?; }
    }
    Ok(())
}

#[cfg(test)]
mod expert_usage_tests {
    use super::*;
    use cuteafd_ffi::expert_usage::{ExpertUsage, UsageDevice, UsagePhase};
    use cuteafd_core::expert_usage::{Geometry, Reader};
    use std::ffi::c_void;

    #[test]
    fn disabled_usage_never_touches_cuda_or_invalid_route_operands() -> Result<()> {
        let captures = cuteafd_ffi::graph_captures();
        // SAFETY: the absent tally returns before any device, pointer or stream access.
        unsafe { record_kimi_routes(None, std::ptr::null(), usize::MAX, std::ptr::null_mut())?; }
        assert_eq!(cuteafd_ffi::graph_captures(), captures);
        Ok(())
    }

    #[test]
    #[ignore = "requires two CUDA GPUs and matching CUTEAFD_NATIVE_LIB"]
    fn kimi_expert_usage_known_routes_packed_verify_phase_replay_and_warmup() -> Result<()> {
        struct Fixture<'a> {
            library: &'a cuteafd_ffi::NativeLibrary, device: i32, stream: *mut c_void,
            graph: *mut c_void, buffers: Vec<CuteafdDeviceBuffer>,
        }
        impl Fixture<'_> {
            fn upload(&mut self, words: &[u32]) -> Result<CuteafdDeviceBuffer> {
                let bytes = words.iter().flat_map(|v| v.to_ne_bytes()).collect::<Vec<_>>();
                let buffer = self.library.alloc_device_buffer(bytes.len(), crate::shared::memory::TEST)?;
                self.buffers.push(buffer);
                self.library.copy_h2d(buffer, &bytes)?;
                Ok(buffer)
            }
        }
        impl Drop for Fixture<'_> {
            fn drop(&mut self) {
                let _ = self.library.cuda_set_device(self.device);
                // SAFETY: private fixture owners remain live until their stream drains.
                unsafe {
                    if self.library.cuda_stream_synchronize(self.stream).is_err() { std::process::abort(); }
                    if !self.graph.is_null() { let _ = self.library.cuda_graph_exec_destroy(self.graph); }
                    for buffer in &mut self.buffers { let _ = self.library.free_device_buffer(buffer); }
                    let _ = self.library.cuda_stream_destroy(self.stream);
                }
            }
        }
        // SAFETY: retain the matching native library through fixture and telemetry teardown.
        let library = unsafe { cuteafd_ffi::NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let reader = Reader::default();
        reader.configure(true, false).map_err(anyhow::Error::msg)?;
        let geometry = Geometry { layers: 3, experts: 896, topk: 16, routed_layers: vec![1, 2] };
        let usage = ExpertUsage::new(&library, geometry.clone(),
            &[UsageDevice { logical: 0, cuda: 0 }, UsageDevice { logical: 1, cuda: 1 }], reader.clone())?;
        for rank in 0..2 {
            for suffix in ["counters", "snapshot", "pinned"] {
                let name = cuteafd_core::expert_usage::device_owner(rank, suffix);
                let owners = cuteafd_ffi::memory_ledger::allocations().into_iter()
                    .filter(|owner| owner.key.owner == Some(name.as_str())).collect::<Vec<_>>();
                ensure!(owners.len() == 1 && owners[0].bytes == geometry.table_bytes().unwrap(),
                    "Kimi native allocation differs from Recipe owner {name}");
            }
        }
        // Each device is a canonical producer on a different routed-layer ordinal.
        for device in 0..2 {
            library.cuda_set_device(device)?;
            let layer = device as usize + 1;
            let mut fixture = Fixture { library: &library, device, stream: library.cuda_stream_create()?,
                graph: std::ptr::null_mut(), buffers: vec![] };
            let logits = (0..4).flat_map(|row| (0..896).map(move |expert| {
                let selected = if row == 3 { expert >= 880 } else { (row * 16..row * 16 + 16).contains(&expert) };
                if selected { 4.0f32.to_bits() } else { (-4.0f32).to_bits() }
            })).collect::<Vec<_>>();
            let logits = fixture.upload(&logits)?;
            let bias = fixture.upload(&[0; 896])?;
            let ids = fixture.upload(&[0; 64])?;
            let weights = fixture.upload(&[0; 64])?;
            let route = || {
                // SAFETY: four full E896/K16 router rows, live on this fixture's GPU/stream.
                unsafe { library.router_select(logits.ptr, bias.ptr, std::ptr::null(), std::ptr::null(),
                    ids.ptr, weights.ptr, 4, 896, 16, 1.0, true, fixture.stream) }
            };
            // Kimi's cached graphs exclude routing/tally. Warm and capture replays count nothing.
            route()?;
            // SAFETY: all graph operands outlive this private stream and executable.
            unsafe {
                library.cuda_graph_begin_capture(fixture.stream)?;
                route()?;
                fixture.graph = library.cuda_graph_end_capture_for_test(fixture.stream)?;
                library.cuda_graph_launch(fixture.graph, fixture.stream)?;
            }
            let captures = cuteafd_ffi::graph_captures();
            // Two packed members contain 2+1 real rows; the fourth router row is padding.
            // SAFETY: both member views are canonical full top-k rows on this stream.
            unsafe {
                record_kimi_routes(Some(usage.routes(device, layer, UsagePhase::Prefill)?), ids.ptr, 2, fixture.stream)?;
                record_kimi_routes(Some(usage.routes(device, layer, UsagePhase::Prefill)?),
                    ids.ptr.cast::<u32>().add(32).cast(), 1, fixture.stream)?;
            }
            for _ in 0..3 {
                // Reuse the same executable after switching phase; include rejected verify rows.
                // SAFETY: graph IDs, counters, and stream remain live until the join.
                unsafe {
                    library.cuda_graph_launch(fixture.graph, fixture.stream)?;
                    record_kimi_routes(Some(usage.routes(device, layer, UsagePhase::Decode)?), ids.ptr, 3, fixture.stream)?;
                }
            }
            // SAFETY: this fixture owns and drains its private stream.
            unsafe { library.cuda_stream_synchronize(fixture.stream)?; }
            ensure!(captures == cuteafd_ffi::graph_captures(), "phase switch recaptured a graph");
        }
        std::thread::sleep(std::time::Duration::from_millis(1500));
        let value = reader.snapshot();
        ensure!(value["error"].is_null(), "snapshot failed: {value}");
        let total = &value["windows"]["total"];
        for (phase, multiplicity) in [("prefill_routed_rows", 1), ("decode_routed_rows", 3)] {
            let actual = total[phase].as_array().context("usage total array missing")?;
            let expected = (0..3 * 896).map(|cell| {
                if cell / 896 > 0 && cell % 896 < 48 { multiplicity } else { 0 }
            }).collect::<Vec<u64>>();
            ensure!(*actual == expected.iter().map(|n| serde_json::json!(n)).collect::<Vec<_>>(),
                "canonical producers/packed/padding/warm-up/verify phase mismatch: {value}");
            ensure!(expected.iter().sum::<u64>() == 2 * 3 * 16 * multiplicity, "rows x top-k mismatch");
        }
        Ok(())
    }

    #[test]
    fn shared_k2_tp2_partial_wire_and_meet_are_full_f32_and_refuse_bf16_basis() -> Result<()> {
        use cuteafd_loader_kimi_k3::families::kimi_k3::core::CoreInventory;
        let cfg = KimiK3Config::from_hf(&cuteafd_loader_placement::plan::testing::kimi_k3_config())?;
        let mut core = CoreInventory::default();
        core.shared_pmul_k2 = true;
        assert!(core.needs_f32_peer_receive(2));
        assert!(!core.needs_f32_peer_receive(1));

        // TP2 lane layout includes shared K2 partial, summed, egress, and phase-arena rot/gate/up.
        let scratch = NativeScratch { kda: 4096, mla: [512, 0, 1024] };
        let base = cuteafd_loader_kimi_k3::families::kimi_k3::allocation::NativeLaneLayout::for_ranks(
            &cfg, 8256, 2752, 1_048_576, scratch, 2,
        )?
        .with_core_stages(core.shared_k2_stages(8256, 2752, 2)?)?;
        assert_eq!(base.operands["shared k2 partial"], 8256 * 7168 * 4);
        assert_eq!(base.operands["shared k2 summed"], 2752 * 7168 * 4);
        assert_eq!(base.operands["shared k2 egress"], 2752 * 7168 * 4);
        assert!(base.arena_offsets.contains_key("shared k2 rot"));
        assert!(base.arena_offsets.contains_key("shared k2 gate"));
        assert!(base.arena_offsets.contains_key("shared k2 up"));

        // Full F32 wire bytes on TP2 before down_egress; rejects mixing BF16/K6 and SharedK2F32.
        let shape = CoreShape::new(16)?;
        let f32_slot = CuteafdDeviceBuffer {
            ptr: 0x1000 as *mut std::ffi::c_void,
            bytes: shape.f32_bytes,
            device_id: 0,
            flags: 0,
        };
        let bf16_slot = CuteafdDeviceBuffer {
            ptr: 0x2000 as *mut std::ffi::c_void,
            bytes: shape.bf16_bytes,
            device_id: 0,
            flags: 0,
        };
        let k2_partial = CorePartial::SharedK2F32(f32_slot);
        let k6_partial = CorePartial::K6Bf16(bf16_slot);
        let k2_wire = k2_partial.wire_in(shape, f32_slot)?;
        let k6_wire = k6_partial.wire_in(shape, f32_slot)?;
        assert!(matches!(k2_wire, CoreWire::SharedK2F32(buf) if buf.bytes == 16 * 7168 * 4));
        assert!(matches!(
            k2_partial.received(shape, k2_wire, 0)?,
            CoreMeet::SharedK2F32 { local, peer } if local.bytes == 16 * 7168 * 4 && peer.bytes == 16 * 7168 * 4
        ));
        assert!(k2_partial.received(shape, k6_wire, 0).is_err());
        assert!(k6_partial.received(shape, k2_wire, 0).is_err());
        Ok(())
    }

    #[test]
    fn attention_rows_pad_to_bucket_masks_kda_mla_and_dsa_tail_rows() -> Result<()> {
        let mut pool = cuteafd_engine::prefix::RefPagePool::with_reserved(64, 64, 1);
        let p0 = pool.alloc(2)?;
        let p1 = pool.alloc(2)?;
        let seqs = [
            SequenceRows { slot: 2, start: 10, rows: 3, pages: &p0 },
            SequenceRows { slot: 5, start: 70, rows: 2, pages: &p1 },
        ];
        let mut metadata = AttentionRows::new_with_limit(&seqs, 64, 16, 256, 64, &pool)?;
        metadata.add_dsa_with_limit(&seqs, 16, 256, 64, &pool)?;
        let orig_kda_slots = metadata.kda_slots.clone();
        let orig_kda_first = metadata.kda_first.clone();
        let orig_mla_slots = metadata.mla_slots.clone();
        let orig_page_table = metadata.page_table.clone();
        let orig_lengths = metadata.lengths.clone();
        let orig_dsa = metadata.dsa.as_ref().unwrap();
        let orig_dsa_pos = orig_dsa.positions.clone();
        let orig_dsa_slots = orig_dsa.slots.clone();
        let orig_dsa_table = orig_dsa.table.clone();
        let orig_dsa_lens = orig_dsa.lengths.clone();
        let orig_dsa_sel = orig_dsa.selected_lengths.clone();

        // Pad 5 live rows (3 + 2 across 2 sequences) up to zero-waste bucket 8.
        let bucket = crate::shared::decode_graph::zero_waste_row_bucket(5, 64);
        assert_eq!(bucket, 8);
        metadata.pad_to_bucket(bucket, 64)?;
        assert_eq!(metadata.rows, 5, "live row count must remain unchanged");

        let i32s = |bytes: &[u8]| bytes.chunks_exact(4).map(|b| i32::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();
        let i64s = |bytes: &[u8]| bytes.chunks_exact(8).map(|b| i64::from_le_bytes(b.try_into().unwrap())).collect::<Vec<_>>();

        // Live prefix is byte-identical.
        assert_eq!(&metadata.kda_slots[..orig_kda_slots.len()], &orig_kda_slots[..]);
        assert_eq!(&metadata.kda_first[..orig_kda_first.len()], &orig_kda_first[..]);
        assert_eq!(&metadata.mla_slots[..orig_mla_slots.len()], &orig_mla_slots[..]);
        assert_eq!(&metadata.page_table[..orig_page_table.len()], &orig_page_table[..]);
        assert_eq!(&metadata.lengths[..orig_lengths.len()], &orig_lengths[..]);

        // KDA tail sentinels: slots = -1 (skips state/replay writes), seq_first = row (live seq_first stays contiguous).
        assert_eq!(i32s(&metadata.kda_slots), [2, 2, 2, 5, 5, -1, -1, -1]);
        assert_eq!(i32s(&metadata.kda_first), [0, 0, 0, 3, 3, 5, 6, 7]);
        // MLA tail sentinels: slots = -1, lengths = 0, monotonic singleton cu_seqlens_q;
        // page_table stays at live row extent (no dead 64 KiB/row H2D padding).
        assert_eq!(&i64s(&metadata.mla_slots)[5..], &[-1, -1, -1]);
        assert_eq!(&i32s(&metadata.lengths)[5..], &[0, 0, 0]);
        assert_eq!(metadata.page_table.len(), orig_page_table.len());
        assert_eq!(i32s(&metadata.offsets), [0, 1, 2, 3, 4, 5, 6, 7, 8]);

        // DSA tail sentinels: slots = -1, positions = 0, lengths = 0, selected_lengths = 0, monotonic singleton offsets;
        // dsa.table stays at live row extent (no dead 64 KiB/row H2D padding).
        let dsa = metadata.dsa.as_ref().unwrap();
        assert_eq!(&dsa.positions[..orig_dsa_pos.len()], &orig_dsa_pos[..]);
        assert_eq!(&dsa.slots[..orig_dsa_slots.len()], &orig_dsa_slots[..]);
        assert_eq!(&dsa.table[..orig_dsa_table.len()], &orig_dsa_table[..]);
        assert_eq!(&dsa.lengths[..orig_dsa_lens.len()], &orig_dsa_lens[..]);
        assert_eq!(&dsa.selected_lengths[..orig_dsa_sel.len()], &orig_dsa_sel[..]);
        assert_eq!(&i64s(&dsa.positions)[5..], &[0, 0, 0]);
        assert_eq!(&i64s(&dsa.slots)[5..], &[-1, -1, -1]);
        assert_eq!(&i32s(&dsa.lengths)[5..], &[0, 0, 0]);
        assert_eq!(&i32s(&dsa.selected_lengths)[5..], &[0, 0, 0]);
        assert_eq!(dsa.table.len(), orig_dsa_table.len());
        assert_eq!(i32s(&dsa.offsets), [0, 1, 2, 3, 4, 5, 6, 7, 8]);

        // Refuses invalid bucket bounds and wide non-per-query prefill metadata.
        assert!(metadata.pad_to_bucket(4, 64).is_err());
        assert!(metadata.pad_to_bucket(65, 64).is_err());
        let p_wide = pool.alloc(2)?;
        let mut wide = AttentionRows::new_with_limit(
            &[SequenceRows { slot: 0, start: 0, rows: 65, pages: &p_wide }], 128, 16, 256, 64, &pool)?;
        assert!(wide.pad_to_bucket(65, 128).is_err());
        Ok(())
    }

    #[test]
    fn packing_program_ignores_decode_only_live_twins_and_keeps_unknown_non_live_fail_closed() {
        for name in [
            "kimik3_attn_res_c2_add_live",
            "kimik3_kda_m64_live",
            "kimik31_sparse_mla_fp8_m64_live",
            "kda_core_h48_m64_live",
            "mla_query_h48_m64_live",
            "dense_trellis_k6_trellis_fused_live",
        ] {
            assert!(!packing_program(name, false), "{name} core=false");
            assert!(!packing_program(name, true), "{name} core=true");
        }
        assert!(packing_program("kimik3_unknown_prefill_op", false));
        assert!(packing_program("kda_core_unknown_op", true));
    }

    #[test]
    fn kimi_decode_graph_buckets_resolution_and_tail_capture_contract() -> Result<()> {
        use crate::shared::decode_graph::{
            BucketedTailCapturePolicy, DecodeGraphBuckets, LiveDecodeRequirements,
            ProjectionThreshold, check_bucket_thresholds, resolve_decode_graph_buckets,
            zero_waste_row_buckets,
        };
        let buckets_64 = zero_waste_row_buckets(64);
        let buckets_128 = zero_waste_row_buckets(128);
        // Kimi K6 trellis thresholds [8, 16, 32, 48] (plus 64 at wide 128 via two-stripe 64+64)
        // align cleanly with the 64 and 128 ladders; a wide ladder omitting 64 fails closed.
        let k6_thresholds = [8, 16, 32, 48].map(|skinny_rows| ProjectionThreshold {
            name: "kimi.trellis",
            skinny_rows,
        });
        let k6_wide_thresholds = [8, 16, 32, 48, 64].map(|skinny_rows| ProjectionThreshold {
            name: "kimi.trellis",
            skinny_rows,
        });
        check_bucket_thresholds(buckets_64, &k6_thresholds)?;
        check_bucket_thresholds(buckets_128, &k6_wide_thresholds)?;
        assert!(check_bucket_thresholds(&[1, 4, 8, 16, 32, 48, 96, 128], &k6_wide_thresholds).is_err());
        // A straddling threshold (e.g. 24) fails closed on On and falls back on Auto.
        let bad = |b: &[usize]| check_bucket_thresholds(b, &[ProjectionThreshold { name: "kimi.trellis", skinny_rows: 24 }]);
        let ok = |b: &[usize]| check_bucket_thresholds(b, &k6_thresholds);
        let ok_wide = |b: &[usize]| check_bucket_thresholds(b, &k6_wide_thresholds);
        let ready = || LiveDecodeRequirements::checked(Vec::new(), Vec::new());

        assert!(resolve_decode_graph_buckets("kimi_k3", DecodeGraphBuckets::Auto, true, buckets_64, ready, ok)?);
        assert!(resolve_decode_graph_buckets("kimi_k3", DecodeGraphBuckets::On, true, buckets_128, ready, ok_wide)?);
        assert!(!resolve_decode_graph_buckets("kimi_k3", DecodeGraphBuckets::Auto, true, buckets_64, ready, bad)?);
        assert!(resolve_decode_graph_buckets("kimi_k3", DecodeGraphBuckets::On, true, buckets_64, ready, bad).is_err());

        // Missing live programs or non-fused K6 > 128-row two-stripe ceiling: Auto -> false, On -> fail closed.
        let missing = || LiveDecodeRequirements::checked(Vec::new(), vec!["kimik3_kda_m64_live".into()]);
        assert!(!resolve_decode_graph_buckets("kimi_k3", DecodeGraphBuckets::Auto, true, buckets_64, missing, ok)?);
        let err = resolve_decode_graph_buckets("kimi_k3", DecodeGraphBuckets::On, true, buckets_64, missing, ok).unwrap_err();
        assert!(format!("{err:#}").contains("kimik3_kda_m64_live"));

        let missing_fp8 = || LiveDecodeRequirements::checked(Vec::new(), vec!["native_attention_n7168_k6144_m4096_f32_live".into()]);
        assert!(!resolve_decode_graph_buckets("kimi_k3", DecodeGraphBuckets::Auto, true, buckets_64, missing_fp8, ok)?);
        let err = resolve_decode_graph_buckets("kimi_k3", DecodeGraphBuckets::On, true, buckets_64, missing_fp8, ok).unwrap_err();
        assert!(format!("{err:#}").contains("native_attention_n7168_k6144_m4096_f32_live"));

        let k6_wide_cap = || LiveDecodeRequirements::ineligible("Kimi non-fused trellis live decode supports at most 128 rows (requested 256)");
        assert!(!resolve_decode_graph_buckets("kimi_k3", DecodeGraphBuckets::Auto, true, buckets_128, k6_wide_cap, ok_wide)?);
        let err = resolve_decode_graph_buckets("kimi_k3", DecodeGraphBuckets::On, true, buckets_128, k6_wide_cap, ok_wide).unwrap_err();
        assert!(format!("{err:#}").contains("at most 128 rows"));

        // Native FP8 GEMV64 -> W8A16 TMA crossover (64) aligns cleanly with the wide 128 ladder.
        let native_fp8_thresholds = [
            ProjectionThreshold { name: "kimi.native_fp8", skinny_rows: 64 },
        ];
        check_bucket_thresholds(buckets_128, &native_fp8_thresholds)?;

        // Kimi keeps router, latent_up, taps, lm_head, and drafters outside the bucketed graph.
        BucketedTailCapturePolicy::ExactRowOutsideGraph.validate("kimi_k3 tail", None)?;
        Ok(())
    }

    #[test]
    fn shared_k2_live_buckets_fall_back_on_auto_and_fail_closed_on_on() -> Result<()> {
        use crate::shared::decode_graph::{
            DecodeGraphBuckets, LiveDecodeRequirements, effective_zero_waste_row_buckets,
        };
        let mut none_ineligible = Vec::new();
        check_shared_k2_live_eligibility(false, &mut none_ineligible);
        assert!(none_ineligible.is_empty());

        let shared_k2_req = || {
            let mut ineligible = Vec::new();
            check_shared_k2_live_eligibility(true, &mut ineligible);
            LiveDecodeRequirements::checked(ineligible, Vec::new())
        };
        let ok_thresholds = |_: &[usize]| Ok(());

        for max_rows in [64usize, 128] {
            let buckets = effective_zero_waste_row_buckets(max_rows);
            for qualified in [false, true] {
                assert!(!super::super::startup::resolve_decode_graph_buckets_mode(
                    DecodeGraphBuckets::Off,
                    qualified,
                    true,
                    &buckets,
                    shared_k2_req,
                    ok_thresholds,
                )?);
                assert!(!super::super::startup::resolve_decode_graph_buckets_mode(
                    DecodeGraphBuckets::Auto,
                    qualified,
                    true,
                    &buckets,
                    shared_k2_req,
                    ok_thresholds,
                )?);
                let err = super::super::startup::resolve_decode_graph_buckets_mode(
                    DecodeGraphBuckets::On,
                    qualified,
                    true,
                    &buckets,
                    shared_k2_req,
                    ok_thresholds,
                )
                .unwrap_err();
                assert!(format!("{err:#}").contains(SHARED_K2_LIVE_INELIGIBLE), "{err:#}");
            }
        }

        // Defense-in-depth guard inside ffn_shared_k2 refuses non-null live_rows_ptr.
        ensure_shared_k2_exact_rows(std::ptr::null())?;
        let sentinel: u32 = 1;
        let err = ensure_shared_k2_exact_rows(&sentinel as *const u32).unwrap_err();
        assert!(format!("{err:#}").contains(SHARED_K2_LIVE_INELIGIBLE), "{err:#}");

        // PMUL K2 shared exports never enter Kimi's packed-prefill program inventory.
        for name in [
            "kimi_pmul1x_k2_shared_gate_up_tp2_core",
            "kimi_pmul1x_k2_shared_gate_up_tp2_core_live",
            "kimi_pmul1x_k2_shared_down_full_egress",
            "kimi_pmul1x_k2_shared_down_full_egress_live",
        ] {
            assert!(!packing_program(name, false), "{name} core=false");
            assert!(!packing_program(name, true), "{name} core=true");
        }
        Ok(())
    }
}
