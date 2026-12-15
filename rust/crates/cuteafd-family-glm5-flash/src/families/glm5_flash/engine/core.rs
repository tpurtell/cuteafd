//! Native projections share the neutral K6 owners; only Flash stage wiring lives here.
use super::*;
use crate::shared::{dense_trellis::{CoreHead, CoreWeights, Projection, ProjectionLayout, ProjectionScratch, codebook, retain_partial},
    memory::{device::{Allocation, Device}, Tag}};
use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, dense_trellis::TrellisDType, Bf16F32Add, F32Bf16Narrow};
use cuteafd_loader_glm5_flash::{families::glm5_flash::core_admission::CoreCharges, families::glm5_flash::core_admission::CoreRankLayout, families::glm5_flash::core_admission::CoreStageLayout, families::glm5_flash::core_admission::route_stage_names, families::glm5_flash::core_admission::fp8_projection_name, families::glm5_flash::core_admission::fp8_projection_prefix};
use std::collections::BTreeMap;

type Key = (usize, usize, usize, &'static str, usize);
fn key(w: &CoreWeights<'_>) -> Key {
    (w.shape[1], w.shape[0], if w.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input { 2 } else { 1 }, codebook(w), w.width())
}
fn rows(value: Scalar) -> Result<usize> {
    match value { Scalar::I32(n) if n > 0 => Ok(n as usize), _ => anyhow::bail!("Flash K6 positive row count") }
}
fn ffn_key(layer: &GlmfLayer<'_>, projection: &str) -> String {
    format!("mlp.{}{projection}_proj", if layer.dense { "" } else { "shared_experts." })
}
pub(super) fn native_ffn(layer: &GlmfLayer<'_>) -> bool { layer.core.contains_key(&ffn_key(layer, "down")) || layer.attention_native.contains_key(&ffn_key(layer, "down")) }
/// Split trellis FFN down-projections carry a post-reduction `svh` Hadamard
/// egress and must reduce rank 0 + rank 1 before egress. Linear native
/// BF16/FP8 FFN down-projections (`attention_native`) have no egress transform,
/// so each rank writes its BF16 partial directly into `w.delta` / `w.shared`
/// and lets the regular FFN exchange (`meet_ffn` / `tp2_publish`) sum once.
pub(super) fn split_trellis_ffn(layer: &GlmfLayer<'_>) -> bool { layer.split && layer.core.contains_key(&ffn_key(layer, "down")) }
pub(super) fn stage_attention(layer: &GlmfLayer<'_>) -> bool {
    layer.attention_native.keys().any(|name| name.starts_with("self_attn.")) || layer.core.contains_key(match layer.attention {
        GlmNextAttention::Kda => "self_attn.q_proj", GlmNextAttention::Mla => "self_attn.q_a_proj",
    })
}
fn native_attention(layer: &GlmfLayer<'_>) -> bool {
    layer.core.get("self_attn.o_proj").is_some_and(|w|
        w.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input)
        || layer.attention_share.split() && layer.attention_native.contains_key("self_attn.o_proj")
}
fn rank_order<T>(rank: usize, local: T, peer: T) -> (T, T) {
    if rank == 0 { (local, peer) } else { (peer, local) }
}
fn retained_bytes(rows: usize, hidden: usize) -> Result<usize> {
    rows.checked_mul(hidden).and_then(|n| n.checked_mul(2)).context("Flash K6 retained extent overflow")
}

struct Scratch<'a> { projection: Option<ProjectionScratch<'a>>, rows: usize, stages: BTreeMap<&'static str, Allocation<'a>> }
impl Scratch<'_> {
    fn stage(&self, name: &str) -> Result<Buffer> { Ok(self.stages.get(name).context("Flash K6 stage")?.buffer) }
}
pub(super) struct Rank<'a> {
    projections: BTreeMap<Key, Projection<'a>>,
    bf16: cuteafd_ffi::draft_projection::DraftProjections<'a>,
    scratch: [Option<Rc<Scratch<'a>>>; 2],
    add: Bf16F32Add<'a>,
    bf16_add: cuteafd_ffi::Bf16Add<'a>,
    narrow: F32Bf16Narrow<'a>,
}
pub(super) struct Slot<'a> {
    scratch: Rc<Scratch<'a>>,
    retained: [Allocation<'a>; 3],
    lane: usize,
}
impl Slot<'_> {
    pub fn stage(&self, name: &str) -> Result<Buffer> { self.scratch.stage(name) }
}
impl<'a> Rank<'a> {
    fn new(engine: &GlmfEngine<'a>, rank: usize, admission: &CoreRankLayout, layers: &[GlmfLayer<'_>]) -> Result<Self> {
        let device = Device { library: engine.library, id: if rank == 0 { engine.device } else { engine.peer()?.device } };
        let mut projections = BTreeMap::new();
        for weights in layers.iter().flat_map(|l| l.core.values()) {
            let k = key(weights);
            if projections.contains_key(&k) { continue; }
            let mut p = Projection::load_geometry_bits(engine.programs, k.0, k.1, k.2, k.4, k.3,
                engine.prefill_rows.max(engine.decode_rows), TrellisDType::Bf16)?;
            ProjectionLayout::new(&p.program, engine.prefill_rows.max(engine.decode_rows))?;
            // FITQ_PREFILL=int8: every FITQ body projection binds its fused A8 prefill program.
            if engine.fitq_prefill.dense() && weights.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Fitq {
                p.program.bind_a8(engine.programs)
                    .with_context(|| format!("FITQ_PREFILL=int8 for {k:?}; FITQ_PREFILL=exact keeps A16 prefill"))?;
            }
            projections.insert(k, p);
        }
        let allocate = |index: usize| -> Result<Option<Rc<Scratch<'a>>>> {
            let Some(stages) = &admission.stages else {
                ensure!(projections.is_empty(), "Flash native body not admitted"); return Ok(None);
            };
            let rows = if index == 0 { engine.decode_rows } else { engine.prefill_rows };
            let expected = if index == 0 { admission.decode.as_ref() } else { admission.prefill.as_ref() };
            let mut actual: Option<cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout> = None;
            for weights in layers.iter().flat_map(|l| l.core.values()) {
                use cuteafd_loader_placement::formats::trellis_core::ProjectionScratchLayout;
                let program = &projections[&key(weights)].program;
                // The prefill slot carries the bound A8 programs' capacity scratch (decode never
                // does) and never runs their exact core; any slot that does run the exact core
                // holds the split-K partial for every row it writes (every row for FITQ).
                let next = match program.a8_scratch_bytes().filter(|_| index == 1) {
                    Some(bytes) => ProjectionScratchLayout::new_with_fused(
                        weights.shape[1], weights.shape[0], rows, program.has_fused())?.with_a8(bytes)?,
                    None => ProjectionScratchLayout::for_exact_core(weights.shape[1], weights.shape[0], rows,
                        program.has_fused(), &program.policy().codebook, weights.width())?,
                };
                if let Some(actual) = &mut actual { actual.merge(&next)?; } else { actual = Some(next); }
            }
            ensure!(actual.as_ref() == expected, "Flash loaded/admitted projection scratch mismatch");
            let projection = expected.map(|layout| ProjectionLayout { rows: layout.rows, extents: layout.extents.clone() }
                .allocate(device, crate::shared::memory::Tag::workspace("glmf/native-projection"))).transpose()?;
            let whole = engine.weights.layers.iter().chain(engine.peer.iter().flat_map(|p| p.layers.iter()))
                .any(|l| l.attention == GlmNextAttention::Mla && !l.attention_share.split());
            let owned = cuteafd_loader_glm5_flash::families::glm5_flash::core_admission::owned_mla(
                &engine.cfg, layers.len(), engine.ranks(), whole);
            let mut stage_bytes = 0;
            for name in route_stage_names(&engine.cfg, engine.ranks(), owned, index == 0, engine.decode_rows) {
                stage_bytes = stage_bytes.max(engine.programs.spec(&name)?.scratch.get("scratch").copied().unwrap_or(0) as usize);
            }
            for layer in layers {
                for weight in layer.attention_native.values().filter(|w| w.layout.fp8) {
                    let prefix = fp8_projection_prefix(&weight.layout);
                    let caps = if index == 0 { vec![64, engine.decode_rows] } else { vec![4096] };
                    for cap in caps {
                        let name = fp8_projection_name(prefix, weight.layout.shape, cap);
                        stage_bytes = stage_bytes.max(engine.programs.spec(&name)?.scratch.get("scratch").copied().unwrap_or(0) as usize);
                    }
                }
            }
            let actual_stage = CoreStageLayout::new(&engine.cfg, rows, engine.ranks(), owned, stage_bytes)?;
            ensure!(stages[index] == actual_stage,
                "Flash K6 loaded/admitted stage extents mismatch");
            let stages = actual_stage.extents.iter()
                .map(|(&n, &b)| Ok((n, Allocation::new(device, b, Tag::workspace("glmf/core-stages"))?)))
                .collect::<Result<_>>()?;
            Ok(Some(Rc::new(Scratch { projection, stages, rows })))
        };
        let shapes = layers.iter().flat_map(|l| l.attention_native.values())
            .filter(|w| !w.layout.fp8).map(|w| (w.layout.shape[1], w.layout.shape[0])).collect::<Vec<_>>();
        let bf16 = cuteafd_ffi::draft_projection::DraftProjections::load(engine.programs, &shapes,
            engine.prefill_rows.max(engine.decode_rows))?;
        Ok(Self { scratch: [allocate(0)?, allocate(1)?], projections, bf16,
            add: engine.library.bf16_f32_add()?, bf16_add: engine.library.bf16_add()?, narrow: engine.library.f32_bf16_narrow()? })
    }
    fn slot(&self, engine: &GlmfEngine<'a>, rank: usize, rows: usize, decode: bool, lane: usize) -> Result<Option<Slot<'a>>> {
        let Some(scratch) = &self.scratch[usize::from(!decode)] else { return Ok(None); };
        let device = Device { library: engine.library, id: if rank == 0 { engine.device } else { engine.peer()?.device } };
        ensure!(rows == scratch.rows, "Flash K6 retained slot capacity differs from scratch");
        let bytes = retained_bytes(rows, engine.cfg.hidden)?;
        let allocate = |width| Allocation::new(device, bytes * width, Tag::workspace("glmf/core-retained"));
        Ok(Some(Slot { scratch: scratch.clone(), retained: [allocate(1)?, allocate(1)?, allocate(2)?], lane }))
    }

    pub(super) fn projections_thresholds(&self, max_rows: usize) -> Result<Vec<ProjectionThreshold>> {
        use cuteafd_ffi::dense_trellis::TrellisRoute;
        let mut out = Vec::new();
        for (&(_, _, side, _, _), projection) in &self.projections {
            let route = if side == 2 { TrellisRoute::Core } else { TrellisRoute::Local };
            for edge in projection.program.decode_route_thresholds(route, max_rows)? {
                out.push(ProjectionThreshold { name: "dense_trellis", skinny_rows: edge });
            }
        }
        Ok(out)
    }

    pub(super) fn live_decode_requirements(&self, decode_rows: usize) -> LiveDecodeRequirements {
        let mut ineligible = Vec::new();
        let mut missing = Vec::new();
        for projection in self.projections.values() {
            for requirement in classify_trellis_live_requirements(&projection.program, decode_rows) {
                match requirement {
                    LiveRequirement::Missing(program) => missing.push(program),
                    LiveRequirement::Ineligible(reason) => ineligible.push(reason),
                }
            }
        }
        LiveDecodeRequirements { ineligible, missing }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum LiveRequirement {
    Missing(String),
    Ineligible(String),
}

/// Classifies a bound dense-trellis projection for zero-waste `*d_live_rows` bucket admission
/// up to `decode_rows`.
///
/// - Non-fused projections (for example K6 or non-fused K8) return `Ineligible` with an honest
///   reason instead of a fabricated `*_live` program name.
/// - Fused K8 projections require their fused `*_live` twin covering `decode_rows`.
/// - K-split (`side == 2`) fused K8 projections also execute `core_reduce()` ->
///   `Projection::reduced_live()` -> `DenseTrellisDispatch::reduce_output_live()` inside
///   bucketed decode capture, so they independently require the standalone
///   `trellis_output_*_live` twin covering `decode_rows` (#571).
pub(super) fn classify_trellis_live_requirements(
    program: &cuteafd_ffi::dense_trellis::DenseTrellisDispatch<'_>,
    decode_rows: usize,
) -> Vec<LiveRequirement> {
    let policy = program.policy();
    let Some(fused_name) = policy.fused_program_for(TrellisDType::Bf16) else {
        return vec![LiveRequirement::Ineligible(format!(
            "{}: no fused K8 *_live trellis (K{} projection)",
            policy.shape, policy.bits
        ))];
    };
    let mut requirements = Vec::new();
    if !program.fused_live_covers(decode_rows) {
        let live_name = cuteafd_ffi::live_program_name(fused_name);
        match program.fused_live_max_rows() {
            Some(cap) if cap < decode_rows => requirements.push(LiveRequirement::Missing(format!(
                "{live_name} (capacity {cap} below required bucket {decode_rows})"
            ))),
            _ => requirements.push(LiveRequirement::Missing(live_name)),
        }
    }
    if policy.side == 2 {
        for missing_out in program.missing_output_live_for(decode_rows) {
            requirements.push(LiveRequirement::Missing(missing_out));
        }
    }
    requirements
}

impl<'a> GlmfEngine<'a> {
    pub fn bind_core(&mut self, admission: Option<CoreCharges>) -> Result<()> {
        ensure!(self.core.is_empty() && self.core_admission.is_none(), "Flash K6 bound twice");
        let loaded = self.weights.layers.iter().chain(self.peer.iter().flat_map(|p| p.layers.iter()))
            .any(|l| !l.core.is_empty() || !l.attention_native.is_empty())
            || matches!(self.weights.head, GlmfHead::K6(_) | GlmfHead::BlockFp8 { .. });
        if !loaded { ensure!(admission.is_none(), "Flash K6 admission without weights"); return Ok(()); }
        if self.weights.layers.iter().any(|l| l.core.contains_key("self_attn.q_proj")) {
            ensure!(self.kda_state == KdaState::F32 && !self.kda_output_shard,
                "native Flash K6 requires F32 recurrent stages and core-reduced output projection");
        }
        let admitted = admission.as_ref().context("Flash K6 requires exact scratch admission")?;
        ensure!(admitted.ranks.len() == self.ranks(), "Flash K6 admitted rank count");
        for name in &admitted.programs { self.programs.spec(name)?; }
        for rank in 0..self.ranks() {
            self.on(rank, || self.programs.load_matching(|name| admitted.programs.iter().any(|n|
                n == name || name.strip_suffix("_live") == Some(n.as_str()))))?;
            let layers = if rank == 0 { &self.weights.layers } else { &self.peer()?.layers };
            let layout = &admitted.ranks[rank];
            ensure!(layout.retained_rows == if layout.stages.is_none() { 0 } else {
                self.decode_rows + self.prefill_rows * self.prefill_waves }, "Flash K6 retained slots differ from admission");
            if self.ranks() == 2 {
                let prefix = self.prefill_rows.max(self.decode_rows) * self.cfg.hidden * self.partial_bytes();
                let suffix = self.exchange()?.slot_bytes().checked_sub(prefix).context("Flash K6 exchange prefix")?;
                let rows = self.prefill_rows.max(self.decode_rows);
                let expected_suffix = if admitted.ranks.iter().flat_map(|r| &r.body)
                    .any(|w| w.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input)
                    || self.weights.layers.iter().chain(self.peer.iter().flat_map(|p| p.layers.iter()))
                        .any(|l| l.attention_native.values().any(|w| w.layout.ranks > 1 && w.layout.split == cuteafd_loader_placement::formats::trellis_core::CoreSplit::Input)) {
                    rows * self.cfg.hidden * 2
                } else { 0 };
                ensure!(suffix == expected_suffix, "Flash K6 exchange slot suffix differs from admission");
                let allocated = if suffix == 0 { 0 } else {
                    cuteafd_loader_glm5_flash::families::glm5_flash::core_admission::receive_suffix_bytes(
                        rows, self.cfg.hidden, self.prefill_waves, self.kda_output_shard)?
                };
                ensure!(layout.receive_suffix == allocated, "Flash K6 receive suffix differs from admission");
            } else { ensure!(layout.receive_suffix == 0, "single-rank Flash K6 has no receive suffix"); }
            self.core.push(Some(self.on(rank, || Rank::new(self, rank, layout, layers))?));
        }
        if let GlmfHead::K6(weights) = &self.weights.head {
            let layout = admitted.ranks[0].target_head.as_ref().context("Flash K6 target head not admitted")?;
            self.core_head = Some(CoreHead::new(self.programs, weights, layout.rows,
                Device { library: self.library, id: self.device }, self.stream, layout,
                crate::shared::memory::Tag::workspace("glmf/target-head-projection"))?);
        }
        self.core_admission = admission;
        Ok(())
    }
    pub fn bind_draft_core_head(&mut self) -> Result<()> {
        if let (Some(drafter), GlmfHead::K6(weights)) = (&self.drafter, &self.weights.head) {
            let rows = drafter.block().checked_mul(drafter.max_batch_sequences()).context("Flash K6 draft rows overflow")?;
            let layout = self.core_admission.as_ref().and_then(|a| a.ranks[0].draft_head.as_ref())
                .context("Flash K6 draft head scratch not admitted")?;
            self.draft_core_head = Some(CoreHead::new(self.programs, weights, rows,
                Device { library: self.library, id: self.device }, self.stream, layout,
                crate::shared::memory::Tag::drafter_workspace("glmf/draft-head-projection"))?);
        }
        // A packed head's drafter reads the coarse plane in scratch of its own (admitted beside the
        // drafter's scratch); the drafter launches it on its own stream.
        if let (Some(drafter), GlmfHead::Packed { .. }) = (&self.drafter, &self.weights.head) {
            let rows = drafter.block().checked_mul(drafter.max_batch_sequences()).context("packed draft rows overflow")?;
            let library = self.library;
            Device { library, id: self.device }.run(|| self.weights.head.bind_draft(library, rows))?;
        }
        Ok(())
    }
    pub(super) fn core_slot(&self, rank: usize, w: &mut Workspace<'a>, decode: bool, lane: usize) -> Result<()> {
        if let Some(Some(core)) = self.core.get(rank) { w.core = core.slot(self, rank, w.rows, decode, lane)?; }
        Ok(())
    }
    fn core_rank(&self, rank: usize) -> Result<&Rank<'a>> { self.core.get(rank).and_then(Option::as_ref).context("Flash K6 programs not bound") }
    fn core_buffer(ptr: *mut c_void, bytes: usize, device: i32) -> Buffer { Buffer { ptr, bytes, device_id: device, flags: 0 } }
    fn core_received(&self, rank: usize, slot: usize, rows: usize) -> Result<Buffer> {
        let exchange = self.exchange()?;
        let prefix = self.prefill_rows.max(self.decode_rows) * self.cfg.hidden * self.partial_bytes();
        let bytes = rows * self.cfg.hidden * 2;
        ensure!(prefix + bytes <= exchange.slot_bytes(), "Flash K6 receive suffix not admitted");
        Ok(Self::core_buffer(exchange.recv(rank, slot)?.wrapping_byte_add(prefix), bytes, exchange.device(rank)))
    }
    fn core_linear(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, name: &str,
        input: Buffer, output: Buffer, rows: usize, plane: usize, cap: &str) -> Result<()> {
        if let Some(weights) = layer.attention_native.get(name) {
            let [n,k] = weights.layout.shape;
            ensure!(input.bytes >= rows*k*2 && output.bytes >= rows*n*2, "Flash native projection operand extent");
            let output = if plane == 0 && weights.layout.ranks > 1 && weights.layout.split == cuteafd_loader_placement::formats::trellis_core::CoreSplit::Input {
                ensure!(n == self.cfg.hidden, "Flash native retained projection extent");
                let retained = w.core.as_ref().context("Flash native retained slot")?.retained[plane].buffer;
                ensure!(retained.bytes >= retained_bytes(rows, self.cfg.hidden)?, "Flash native retained rows exceed slot");
                retained
            } else { output };
            return self.on(rank, || {
                if weights.layout.fp8 {
                    let prefix = fp8_projection_prefix(&weights.layout);
                    let capacity = if is_decode(cap) { if cap == "m128" { 128 } else { 64 } } else { 4096 };
                    let a8 = if name.starts_with("mlp.") { self.fp8_prefill.ffn }
                        else if layer.attention == GlmNextAttention::Kda {
                            self.fp8_prefill.kda_bits & if name.ends_with("o_proj") { 2 } else { 1 } != 0
                        } else { self.fp8_prefill.mla };
                    let name = fp8_projection_name(prefix, weights.layout.shape, capacity);
                    let live_ptr = self.active_live_rows(rank);
                    let scratch = w.core.as_ref().context("Flash FP8 slot")?.stage("scratch")?;
                    let scales = weights.scales.as_ref().context("Flash FP8 scales")?.buffer;
                    if !live_ptr.is_null() {
                        ensure!(is_decode(cap),
                            "bucketed decode capture requires a decode FP8 projection (got cap={cap} for {name})");
                    }
                    let (resolved, use_live) = resolve_live_program(self.programs, &name, live_ptr)?;
                    if use_live {
                        let program = self.programs.program(&resolved,
                            &["x", "weight", "scales", "out", "scratch", "live_rows_ptr"])?;
                        // SAFETY: admitted native rank slices, output, stage workspace and
                        // live_rows_ptr remain live on this stream throughout graph replay.
                        return unsafe { program.launch(&[input.ptr, weights.values.buffer.ptr, scales.ptr,
                            output.ptr, scratch.ptr, live_ptr.cast_mut().cast()],
                            &self.fp8_scalars(Scalar::I32(i32::try_from(rows)?), cap, true),
                            self.stream_of(rank)) };
                    }
                    let program = self.programs.program(&resolved, &["x", "weight", "scales", "out", "scratch"])?;
                    // SAFETY: admitted native rank slices, output and stage workspace
                    // remain live on this stream throughout graph replay.
                    return unsafe { program.launch(&[input.ptr, weights.values.buffer.ptr, scales.ptr,
                        output.ptr, scratch.ptr], &self.fp8_scalars(Scalar::I32(i32::try_from(rows)?),
                            cap, is_decode(cap) || a8), self.stream_of(rank)) };
                }
                ensure!(self.active_live_rows(rank).is_null(),
                    "bucketed decode capture requires a *_live BF16 projection for {name}");
                // SAFETY: selected rank slice and retained stage buffers cover the
                // checked BF16 geometry and remain live throughout graph replay.
                unsafe { self.core_rank(rank)?.bf16.launch(input.ptr, weights.values.buffer.ptr, output.ptr,
                    rows, k, n, self.stream_of(rank))?; }
                Ok(())
            });
        }
        let weights = layer.core.get(name).with_context(|| format!("Flash K6 missing {name}"))?;
        let core = self.core_rank(rank)?;
        let projection = core.projections.get(&key(weights)).context("Flash K6 unbound geometry")?;
        let slot = w.core.as_ref().context("Flash K6 row slot not admitted")?;
        let step_header = self.active_step_header(rank);
        if step_header.is_some() {
            ensure!(projection.program.fused_live_covers(rows),
                "bucketed decode capture requires a fused *_live trellis program covering {rows} rows for {name}");
        }
        // FITQ A8 prefill: chosen by phase (the prefill program capacity), never by row count;
        // decode, verify and live graphs keep the exact route.
        let a8 = !is_decode(cap) && step_header.is_none() && projection.has_a8();
        self.on(rank, || {
            if weights.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input {
                ensure!(plane < 2 && weights.shape[0] == self.cfg.hidden, "Flash K6 retained projection extent");
                let bytes = retained_bytes(rows, self.cfg.hidden)?;
                ensure!(bytes <= slot.retained[plane].buffer.bytes, "Flash K6 retained rows exceed slot");
                if let Some(header) = step_header {
                    let result = projection.core_live(rows, input, weights, slot.scratch.projection.as_ref().context("Flash trellis scratch absent")?, Some(header), self.stream_of(rank))?;
                    // SAFETY: result and retained slot are checked disjoint rank-local buffers; header is live on this stream.
                    unsafe { self.core_rank(rank)?.narrow.launch_live(result.ptr, slot.retained[plane].buffer.ptr,
                        rows, self.cfg.hidden, header.live_rows_ptr(), self.stream_of(rank)) }
                } else {
                    let scratch = slot.scratch.projection.as_ref().context("Flash trellis scratch absent")?;
                    let result = if a8 { projection.core_a8(rows, input, weights, scratch, self.stream_of(rank))? }
                        else { projection.core(rows, input, weights, scratch, self.stream_of(rank))? };
                    retain_partial(&self.core_rank(rank)?.narrow, result, slot.retained[plane].buffer,
                        rows * self.cfg.hidden, self.stream_of(rank))
                }
            } else if step_header.is_none() {
                let scratch = slot.scratch.projection.as_ref().context("Flash trellis scratch absent")?;
                if a8 { projection.local_a8(rows, input, weights, scratch, output, self.stream_of(rank)) }
                else { projection.local(rows, input, weights, scratch, output, self.stream_of(rank)) }
            } else {
                projection.local_live(rows, input, weights, slot.scratch.projection.as_ref().context("Flash trellis scratch absent")?, output, step_header, self.stream_of(rank))
            }
        })
    }
    fn core_stage(&self, rank: usize, split: bool, name: &str, pointers: &[(&str, *mut c_void)], scalars: &[Scalar]) -> Result<()> {
        let prefix = if split { "glmf2_stage" } else { "glmf_stage" };
        let live_ptr = self.active_live_rows(rank);
        self.on(rank, || {
            let full = format!("{prefix}_{name}");
            let mut ptr_names: Vec<&str> = pointers.iter().map(|p| p.0).collect();
            let mut ptr_vals: Vec<*mut c_void> = pointers.iter().map(|p| p.1).collect();
            let (resolved, use_live) = resolve_live_program(self.programs, &full, live_ptr)?;
            if use_live {
                ptr_names.push("live_rows_ptr");
                ptr_vals.push(live_ptr.cast_mut().cast());
            }
            let program = self.programs.program(&resolved, &ptr_names)?;
            // SAFETY: each caller binds preserved operands and admitted buffers on the program's current rank.
            unsafe { program.launch(&ptr_vals, scalars, self.stream_of(rank)) }
        })
    }
    fn core_publish(&self, rank: usize, w: &Workspace<'_>, at: usize, rows: usize, plane: usize) -> Result<()> {
        let slot = w.core.as_ref().context("Flash K6 retained slot")?;
        self.record_exchange(rank, "main", at, true);
        self.exchange()?.push_to(rank, at, slot.retained[plane].buffer.ptr,
            self.core_received(1 - rank, at, rows)?.ptr, rows * self.cfg.hidden * 2)
    }
    fn core_reduce(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, name: &str,
        at: usize, rows: usize, plane: usize, output: Buffer) -> Result<()> {
        let slot = w.core.as_ref().context("Flash K6 retained slot")?;
        let local = slot.retained[plane].buffer;
        let peer = self.core_received(rank, at, rows)?;
        let (first, second) = rank_order(rank, local, peer);
        let core = self.core_rank(rank)?;
        let step_header = self.active_step_header(rank);
        let live_ptr = step_header.map_or(std::ptr::null(), cuteafd_ffi::DecodeStepHeaderDeviceRef::live_rows_ptr);
        if layer.attention_native.contains_key(name) {
            if !live_ptr.is_null() {
                // SAFETY: both rank-ordered BF16 partials, output and live_ptr are live on
                // this rank's stream after the exchange wait, through graph replay.
                return self.on(rank, || unsafe { core.bf16_add.launch_live(first, second, output,
                    rows, self.cfg.hidden, live_ptr, self.stream_of(rank)) });
            }
            // SAFETY: both rank-ordered BF16 partials and the output are live on
            // this rank's stream after the exchange wait, through graph replay.
            return self.on(rank, || unsafe { core.bf16_add.launch(first, second, output,
                rows * self.cfg.hidden, self.stream_of(rank)) });
        }
        let weights = &layer.core[name];
        if step_header.is_some() {
            return self.on(rank, || core.projections[&key(weights)].reduced_live(&core.add, rows, first, second,
                slot.retained[2].buffer, weights, output, step_header, self.stream_of(rank)));
        }
        self.on(rank, || core.projections[&key(weights)].reduced(&core.add, rows, first, second,
            slot.retained[2].buffer, weights, output, self.stream_of(rank)))
    }
    pub(super) fn core_publish_attention(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, at: usize,
        rows: usize) -> Result<bool> {
        if !native_attention(layer) { return Ok(false); }
        self.core_publish(rank, w, at, rows, 0)?;
        Ok(true)
    }
    pub(super) fn core_reduce_attention(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, at: usize,
        rows: usize) -> Result<*mut c_void> {
        let output = w.sum.as_ref().context("Flash K6 split sum")?.buffer;
        self.core_reduce(rank, w, layer, "self_attn.o_proj", at, rows, 0, output)?;
        Ok(output.ptr)
    }
    pub(super) fn core_attention_meet(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, at: usize,
        rows: usize) -> Result<Option<*mut c_void>> {
        if !native_attention(layer) { return Ok(None); }
        self.core_publish(rank, w, at, rows, 0)?;
        self.exchange_wait(self.exchange()?, "main", rank, at)?;
        let output = w.sum.as_ref().context("Flash K6 split sum")?.buffer;
        self.core_reduce(rank, w, layer, "self_attn.o_proj", at, rows, 0, output)?;
        Ok(Some(output.ptr))
    }
    /// Rank-local portion of [`Self::core_ffn`] (`gate`, `up`, `swiglu`, `down`) with no peer exchange.
    pub(super) fn core_ffn_local(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, cap: &str,
        output: *mut c_void, count: Scalar) -> Result<()> {
        let rows = rows(count)?;
        let slot = w.core.as_ref().context("Flash K6 FFN slot")?;
        let s = &slot.scratch;
        let (gate, up, hidden, scratch) = (s.stage("gate")?, s.stage("up")?, s.stage("hidden")?, s.stage("scratch")?);
        self.core_linear(rank, w, layer, &ffn_key(layer, "gate"), w.x.buffer, gate, rows, 1, cap)?;
        self.core_linear(rank, w, layer, &ffn_key(layer, "up"), w.x.buffer, up, rows, 1, cap)?;
        let gate_key = ffn_key(layer, "gate");
        let inter = layer.core.get(&gate_key).map(|w| w.shape[0])
            .or_else(|| layer.attention_native.get(&gate_key).map(|w| w.layout.shape[0]))
            .context("Flash FFN gate extent")?;
        self.core_stage(rank, layer.split, &format!("swiglu_i{inter}_{cap}"), &[("gate", gate.ptr), ("up", up.ptr),
            ("hidden", hidden.ptr), ("scratch", scratch.ptr)], &[count])?;
        let output = Self::core_buffer(output, rows * self.cfg.hidden * 2, w.x.buffer.device_id);
        let key = ffn_key(layer, "down");
        self.core_linear(rank, w, layer, &key, hidden, output, rows, 1, cap)
    }
    pub(super) fn core_publish_ffn(&self, rank: usize, w: &Workspace<'_>, index: usize, rows: usize) -> Result<()> {
        let slot = w.core.as_ref().context("Flash K6 FFN slot")?;
        let at = super::slot(index, true, slot.lane);
        // `core_received` is disjoint from `exchange.recv` (target 0); tag target 1 so
        // pipelined 1->0 `core_publish_ffn` + `tp2_publish`/`exchange_push` on `at` stay distinct.
        self.record_exchange_target(rank, "main", at, 1, true);
        self.exchange()?.push_to(rank, at, slot.retained[1].buffer.ptr,
            self.core_received(1 - rank, at, rows)?.ptr, rows * self.cfg.hidden * 2)
    }
    /// Zero Rank 1's shared/dense FFN output buffer without waiting on Rank 0:
    /// only Rank 0 contributes the reduced split-core FFN partial.
    pub(super) fn core_zero_ffn(&self, rank: usize, w: &Workspace<'_>, output: *mut c_void, rows: usize) -> Result<()> {
        ensure!(rank == 1, "core_zero_ffn is rank-1 only");
        let output = Self::core_buffer(output, rows * self.cfg.hidden * 2, w.x.buffer.device_id);
        // SAFETY: only rank 0 contributes the fully transformed shared/dense result.
        self.on(rank, || unsafe { self.library.cuda_zero_bytes_async(output, output.bytes, self.stream_of(rank)) })
    }
    /// Rank 0 consumes Rank 1's `core_publish_ffn` partial and reduces `rank 0 + rank 1` into `output`.
    pub(super) fn core_finish_ffn(&self, w: &Workspace<'_>, layer: &GlmfLayer<'_>, index: usize,
        output: *mut c_void, rows: usize) -> Result<()> {
        let slot = w.core.as_ref().context("Flash K6 FFN slot")?;
        let at = super::slot(index, true, slot.lane);
        self.exchange_wait_target(self.exchange()?, "main", 0, at, 1)?;
        let output = Self::core_buffer(output, rows * self.cfg.hidden * 2, w.x.buffer.device_id);
        let key = ffn_key(layer, "down");
        self.core_reduce(0, w, layer, &key, at, rows, 1, output)
    }
    pub(super) fn core_ffn(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, cap: &str,
        output: *mut c_void, count: Scalar) -> Result<()> {
        let rows = rows(count)?;
        let slot = w.core.as_ref().context("Flash K6 FFN slot")?;
        let s = &slot.scratch;
        let (gate, up, hidden, scratch) = (s.stage("gate")?, s.stage("up")?, s.stage("hidden")?, s.stage("scratch")?);
        self.core_linear(rank, w, layer, &ffn_key(layer, "gate"), w.x.buffer, gate, rows, 1, cap)?;
        self.core_linear(rank, w, layer, &ffn_key(layer, "up"), w.x.buffer, up, rows, 1, cap)?;
        let gate_key = ffn_key(layer, "gate");
        let inter = layer.core.get(&gate_key).map(|w| w.shape[0])
            .or_else(|| layer.attention_native.get(&gate_key).map(|w| w.layout.shape[0]))
            .context("Flash FFN gate extent")?;
        self.core_stage(rank, layer.split, &format!("swiglu_i{inter}_{cap}"), &[("gate", gate.ptr), ("up", up.ptr),
            ("hidden", hidden.ptr), ("scratch", scratch.ptr)], &[count])?;
        let output = Self::core_buffer(output, rows * self.cfg.hidden * 2, w.x.buffer.device_id);
        let key = ffn_key(layer, "down");
        self.core_linear(rank, w, layer, &key, hidden, output, rows, 1, cap)?;
        if split_trellis_ffn(layer) {
            // The suffix is disjoint from the following BF16 routed/dense publication.
            let index = self.weights.layers.iter().position(|l| std::ptr::eq(l, layer))
                .or_else(|| self.peer.as_ref().and_then(|p| p.layers.iter().position(|l| std::ptr::eq(l, layer))))
                .context("Flash K6 FFN layer owner")?;
            let at = super::slot(index, true, slot.lane);
            self.core_publish(rank, w, at, rows, 1)?;
            self.exchange_wait(self.exchange()?, "main", rank, at)?;
            if rank == 0 { self.core_reduce(rank, w, layer, &key, at, rows, 1, output)?; }
            else {
                // SAFETY: only rank 0 contributes the fully transformed shared/dense result.
                self.on(rank, || unsafe { self.library.cuda_zero_bytes_async(output, output.bytes, self.stream_of(rank)) })?;
            }
        }
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn core_kda(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, count: Scalar,
        first: usize, cap: &str, spec: bool, [conv, state, replay]: [*mut c_void; 3]) -> Result<()> {
        let rows = rows(count)?;
        let s = &w.core.as_ref().context("Flash K6 KDA slot")?.scratch;
        let (q,k,v,out,scratch) = (s.stage("q")?,s.stage("k")?,s.stage("v")?,s.stage("values")?,s.stage("scratch")?);
        let input = Self::core_buffer(row_at(&w.x, first, self.cfg.hidden * 2), rows*self.cfg.hidden*2, w.x.buffer.device_id);
        for (name, output) in [("q",q),("k",k),("v",v)] {
            self.core_linear(rank,w,layer,&format!("self_attn.{name}_proj"),input,output,rows,0,cap)?;
        }
        self.core_stage(rank,layer.attention_share.split(),&format!("kda_core_{cap}"),&[
            ("x",input.ptr),("q",q.ptr),("k",k.ptr),("v",v.ptr),("gate",q.ptr),("w_fab",layer.ptr("w_aux")?),
            ("w_f",layer.ptr("w_fg")?),("conv_w",layer.ptr("conv_w")?),("a_log",layer.ptr("a_log")?),
            ("dt_bias",layer.ptr("dt_bias")?),("o_norm",layer.ptr("o_norm")?),("conv_state",conv),("state",state),
            ("slots",row_at(&w.kda_slots,first,4)),("seq_first",row_at(&w.seq_first,first,4)),("out",out.ptr),
            ("replay",replay),("scratch",scratch.ptr)],&[count,Scalar::I32(i32::from(spec))])?;
        let destination = Self::core_buffer(w.delta.buffer.ptr.wrapping_byte_add(first*self.cfg.hidden*2),
            rows*self.cfg.hidden*2,w.x.buffer.device_id);
        self.core_linear(rank,w,layer,"self_attn.o_proj",out,destination,rows,0,cap)
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn core_mla_producer(&self, rank: usize, w: &Workspace<'_>, index: usize, layer: &GlmfLayer<'_>, count: Scalar,
        cap: &str, cache: *mut c_void, decode: bool) -> Result<()> {
        let rows = rows(count)?;
        let s = &w.core.as_ref().context("Flash K6 MLA slot")?.scratch;
        let (q,k,scratch) = (s.stage("q")?,s.stage("k")?,s.stage("scratch")?);
        self.core_linear(rank,w,layer,"self_attn.q_a_proj",w.x.buffer,q,rows,0,cap)?;
        self.core_linear(rank,w,layer,"self_attn.kv_a_proj_with_mqa",w.x.buffer,k,rows,0,cap)?;
        // Every rank writes the same MLA latent record, independent of its query heads; over BMS
        // pages the fused writer also stages each row's latent.
        let mut norm = vec![("q_a",q.ptr),("kv_a",k.ptr),
            ("q_a_norm",layer.ptr("q_a_norm")?),("kv_a_norm",layer.ptr("kv_a_norm")?),
            ("kv_slots",w.kv_slots.buffer.ptr),("q_resid",w.q_resid.buffer.ptr),("kv_cache",cache),("scratch",scratch.ptr)];
        let mut scalars = vec![count];
        self.bms_writer(index, decode, &mut norm, &mut scalars)?;
        self.core_stage(rank,false,&format!("rank_norm_{cap}"),&norm,&scalars)?;
        self.core_linear(rank,w,layer,"self_attn.q_b_proj",w.q_resid.buffer,q,rows,0,cap)?;
        self.core_stage(rank,layer.attention_share.split(),&format!("absorb_{cap}"),&[("a",q.ptr),
            ("w",layer.ptr("w_uk")?),("out",w.query.buffer.ptr)],&[count])
    }
    pub(super) fn core_mla_output(&self, rank: usize, w: &Workspace<'_>, layer: &GlmfLayer<'_>, count: Scalar, cap: &str) -> Result<()> {
        let rows = rows(count)?;
        let values = w.core.as_ref().context("Flash K6 MLA slot")?.scratch.stage("values")?;
        self.core_stage(rank,layer.attention_share.split(),&format!("values_{cap}"),&[("a",w.latent.buffer.ptr),
            ("w",layer.ptr("w_uv")?),("out",values.ptr)],&[count])?;
        self.core_linear(rank,w,layer,"self_attn.o_proj",values,w.delta.buffer,rows,0,cap)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_tp2_cores_reduce_in_rank_order_before_one_egress() -> Result<()> {
        let narrow = |x: f32| {
            let bits = x.to_bits();
            f32::from_bits(bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) & 0xffff0000)
        };
        let transform = |mut x: Vec<f32>| {
            for width in [1, 2, 4, 8, 16, 32, 64] {
                for block in (0..128).step_by(width * 2) {
                    for offset in 0..width {
                        let (a, b) = (x[block + offset], x[block + offset + width]);
                        x[block + offset] = a + b;
                        x[block + offset + width] = a - b;
                    }
                }
            }
            x.into_iter().map(|x| narrow(x / 16.0)).collect::<Vec<_>>()
        };
        let first = (0..128).map(|n| ((n * 37 % 257) as f32 - 128.0) / 29.0).collect::<Vec<_>>();
        let second = (0..128).map(|n| ((n * 61 % 251) as f32 - 125.0) / 31.0).collect::<Vec<_>>();
        let reference = transform(first.iter().zip(&second).map(|(a,b)| narrow(*a) + narrow(*b)).collect());
        for rank in 0..2 {
            let (a,b) = if rank == 0 { (&first,&second) } else { (&second,&first) };
            let (a,b) = rank_order(rank,a,b);
            assert!(std::ptr::eq(a,&first) && std::ptr::eq(b,&second));
            assert_eq!(transform(a.iter().zip(b).map(|(a,b)| narrow(*a) + narrow(*b)).collect()), reference);
        }
        let lossy = transform(first).iter().zip(transform(second)).map(|(a,b)| narrow(a+b)).collect::<Vec<_>>();
        assert_ne!(lossy, reference, "fixture must detect premature BF16 egress");
        assert_eq!(retained_bytes(4096,4096)?, 4096*4096*2);
        assert!(retained_bytes(usize::MAX,4096).is_err());
        Ok(())
    }

    #[test]
    fn native_slots_retain_both_producers_and_one_shared_contribution() {
        let source = include_str!("core.rs");
        let allocate = source.split("fn slot(&self").nth(1).unwrap().split("impl<'a> GlmfEngine").next().unwrap();
        assert!(allocate.contains("retained: [allocate(1)?, allocate(1)?, allocate(2)?]"));
        let linear = source.split("fn core_linear(").nth(1).unwrap().split("fn core_stage(").next().unwrap();
        assert!(linear.find("projection.core(").unwrap() < linear.find("retain_partial(").unwrap());
        assert!(linear.contains("slot.retained[plane].buffer"));
        let reduce = source.split("fn core_reduce(").nth(1).unwrap().split("fn core_attention_meet(").next().unwrap();
        assert!(reduce.contains("rank_order(rank, local, peer)") && reduce.contains("slot.retained[2].buffer"));
        let ffn = source.split("fn core_ffn(").nth(1).unwrap().split("fn core_kda(").next().unwrap();
        assert!(ffn.contains("if rank == 0 { self.core_reduce") && ffn.contains("cuda_zero_bytes_async"));
        assert!(ffn.find("self.core_publish(").unwrap() < ffn.find("self.exchange_wait(").unwrap());
    }

    #[test]
    fn fitq_a8_is_prefill_phase_only_and_bound_by_policy() {
        let source = include_str!("core.rs");
        let linear = source.split("fn core_linear(").nth(1).unwrap().split("fn core_stage(").next().unwrap();
        // Phase (the prefill program capacity) picks A8, never the row count; decode, verify
        // and bucketed live graphs always take the exact route.
        assert!(linear.contains("let a8 = !is_decode(cap) && step_header.is_none() && projection.has_a8();"));
        assert!(!linear.split("let a8 =").nth(1).unwrap().lines().next().unwrap().contains("rows"));
        for call in ["projection.core_a8(", "projection.local_a8("] {
            assert_eq!(linear.matches(call).count(), 1, "{call}");
            let before = linear.split(call).next().unwrap();
            assert!(before.trim_end().ends_with("if a8 {"), "{call} must be guarded by the phase decision");
        }
        assert!(!linear.contains("core_live_a8") && !linear.contains("local_live_a8"));
        // Only FITQ_PREFILL=int8 binds the A8 programs, and only for FITQ weights; the prefill
        // slot (index 1) alone charges their scratch.
        let new = source.split("fn new(engine: &GlmfEngine<'a>").nth(1).unwrap().split("fn slot(").next().unwrap();
        assert!(new.contains("if engine.fitq_prefill.dense() && weights.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Fitq {"));
        assert!(new.contains("program.a8_scratch_bytes().filter(|_| index == 1)"));
    }

    #[test]
    fn linear_native_ffn_skips_pre_egress_core_exchange() {
        let source = include_str!("core.rs");
        let linear = source.split("fn core_linear(").nth(1).unwrap().split("fn core_stage(").next().unwrap();
        assert!(linear.contains("if plane == 0 && weights.layout.ranks > 1"),
            "attention_native FFN down_proj must write directly to output instead of retained[1]");
        let ffn = source.split("fn core_ffn(").nth(1).unwrap().split("fn core_kda(").next().unwrap();
        assert!(ffn.contains("if split_trellis_ffn(layer)"),
            "only trellis core FFN down_proj needs pre-egress core exchange");
        let local_graph = include_str!("local_graph.rs");
        assert!(local_graph.contains("let split_core_ffn = core::split_trellis_ffn(layer0);"),
            "local decode graph must skip core_publish_ffn for linear attention_native FFNs");
    }

    #[test]
    fn priming_enqueues_both_native_peers_before_synchronizing() {
        let source = include_str!("../engine.rs");
        let prime = source.split("fn prime_tp2(").nth(1).unwrap().split("fn check_tp2_routes(").next().unwrap();
        let loops = prime.split("for rank in 0..2 {").collect::<Vec<_>>();
        assert_eq!(loops.len(), 4);
        assert!(loops[2].contains("self.ffn_on("));
        assert!(!loops[2].contains("cuda_stream_synchronize"));
        assert!(loops[3].contains("cuda_stream_synchronize"));
    }

    #[test]
    fn target_and_drafter_bind_independent_scratch_owners() -> Result<()> {
        let stream = std::ptr::without_provenance_mut::<c_void>(1);
        let foreign = std::ptr::without_provenance_mut::<c_void>(2);
        let mut calls = 0;
        for rows in [1,8,64] {
            crate::shared::dense_trellis::head_launch(64,stream,rows,stream,|| { calls += 1; Ok(()) })?;
        }
        for (rows, actual) in [(0,stream),(65,stream),(1,foreign)] {
            assert!(crate::shared::dense_trellis::head_launch(64,stream,rows,actual,|| -> Result<()> {
                panic!("invalid head call reached reusable scratch")
            }).is_err());
        }
        assert_eq!(calls,3);
        let source = include_str!("core.rs");
        let bind = source.split("fn bind_draft_core_head(").nth(1).unwrap().split("fn core_slot(").next().unwrap();
        assert!(bind.contains("self.draft_core_head = Some(CoreHead::new("));
        assert!(bind.contains("draft_head.as_ref()"));
        Ok(())
    }

    #[test]
    fn runtime_dense_core_selects_mul1_and_mcg_programs_by_weight_codebook() -> Result<()> {
        use cuteafd_loader_io::{formats::dense_trellis::TrellisSide, formats::exl3_storage::Exl3Codebook};
        use serde_json::json;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };

        let (k, n, side, rows) = (128usize, 256usize, 1usize, 64usize);
        let mut entries = Vec::new();
        let mut policies = Vec::new();
        for bits in [6usize, 8] {
            for book in ["mcg", "mul1", Exl3Codebook::Fitq.native_name(bits)] {
                let shape = format!("glmf_test_k{bits}_{book}");
                let routes = [format!("input_{shape}"), format!("core_{shape}"), format!("output_{shape}")];
                policies.push(json!({"shape": shape, "input_features": k, "output_features": n,
                    "sharded_side": side, "bits": bits, "codebook": book,
                    "native_input": routes[0], "native_program": routes[1], "output_program": routes[2]}));
                let geometries = [
                    json!({"features": k, "input_dtype": "bf16", "max_rows": 4096}),
                    json!({"abi_version": 1, "input_features": k, "output_features": n, "bits": bits,
                        "codebook": book, "sharded_side": side, "rotation_count": 1, "max_rows": 4096,
                        "split_k_blocks": 8, "splits": 1, "ctas_per_sm": 4}),
                    json!({"features": n, "output_dtype": "bf16", "max_rows": 4096}),
                ];
                let pointers = [
                    vec!["input", "suh", "rotated", "input_block_scales"],
                    vec!["rotated_inputs", "payload", "input_block_scales", "partial", "output"],
                    vec!["input", "svh", "output"],
                ];
                for i in 0..3 {
                    entries.push(json!({"name": format!("dense_trellis_k6_{}", routes[i]), "capacity_rows": 4096,
                        "geometry": geometries[i],
                        "pointers": pointers[i].iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                        "scalars": vec![json!({"type": "int32"}); if i == 1 { 3 } else { 2 }],
                        "scratch_bytes_at_capacity": if i == 1 { json!({"partial": 4096 * n * 4}) } else { json!({}) }}));
                }
            }
        }
        fixture.register_programs(&library, &entries)?;
        let dir = tempfile::tempdir()?;
        let write_manifest = |name: &str, keep: Option<&str>| -> Result<std::path::PathBuf> {
            let path = dir.path().join(name);
            let filtered: Vec<_> = policies.iter()
                .filter(|p| keep.is_none_or(|b| p["codebook"].as_str() == Some(b)))
                .cloned().collect();
            std::fs::write(&path, serde_json::to_vec(&json!({
                "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": filtered}},
                "programs": entries,
            }))?)?;
            Ok(path)
        };
        let dual_programs = library.programs()?.with_manifest(&write_manifest("dual.json", None)?)?;
        let mcg_only = library.programs()?.with_manifest(&write_manifest("mcg.json", Some("mcg"))?)?;

        let make_weights = |bits: usize, book: Exl3Codebook| -> Result<CoreWeights<'_>> {
            Ok(CoreWeights {
                rotation: 128,
                payload: Allocation::new(device, n * k * bits / 8, crate::shared::memory::TEST)?,
                suh: Allocation::new(device, k * 2, crate::shared::memory::TEST)?,
                svh: Allocation::new(device, n * 2, crate::shared::memory::TEST)?,
                shape: [n, k], side: TrellisSide::Output, bits, codebook: book,
            })
        };

        for bits in [6usize, 8] {
            let mul1_w = make_weights(bits, Exl3Codebook::Mul1)?;
            let mcg_w = make_weights(bits, Exl3Codebook::Mcg)?;
            let mul1_key = key(&mul1_w);
            let mcg_key = key(&mcg_w);
            assert_eq!(mul1_key.3, "mul1");
            assert_eq!(mcg_key.3, "mcg");
            assert_ne!(mul1_key, mcg_key);

            let mul1_proj = Projection::load_geometry_bits(&dual_programs,
                mul1_key.0, mul1_key.1, mul1_key.2, mul1_key.4, mul1_key.3, rows, TrellisDType::Bf16)?;
            let mcg_proj = Projection::load_geometry_bits(&dual_programs,
                mcg_key.0, mcg_key.1, mcg_key.2, mcg_key.4, mcg_key.3, rows, TrellisDType::Bf16)?;

            assert_eq!(mul1_proj.program.policy().codebook, "mul1");
            assert_eq!(mul1_proj.program.policy().native, format!("dense_trellis_k6_core_glmf_test_k{bits}_mul1"));
            assert_eq!(mcg_proj.program.policy().codebook, "mcg");
            assert_eq!(mcg_proj.program.policy().native, format!("dense_trellis_k6_core_glmf_test_k{bits}_mcg"));

            // Mismatched weight codebook must be rejected at launch time on both core() and core_into().
            let scratch = ProjectionLayout::new(&mul1_proj.program, rows)?
                .allocate(device, crate::shared::memory::TEST)?;
            let input = Allocation::new(device, rows * k * 2, crate::shared::memory::TEST)?;
            let accum = Allocation::new(device, rows * n * 4, crate::shared::memory::TEST)?;
            assert!(mul1_proj.core(1, input.buffer, &mcg_w, &scratch, std::ptr::null_mut()).is_err());
            assert!(mcg_proj.core(1, input.buffer, &mul1_w, &scratch, std::ptr::null_mut()).is_err());
            assert!(mul1_proj.core_into(1, input.buffer, &mcg_w, &scratch, accum.buffer, std::ptr::null_mut()).is_err());
            assert!(mcg_proj.core_into(1, input.buffer, &mul1_w, &scratch, accum.buffer, std::ptr::null_mut()).is_err());

            // FITQ weights select only their own width-bound program, and it refuses other codebooks.
            let fitq_key = key(&CoreWeights { codebook: Exl3Codebook::Fitq, ..make_weights(bits, Exl3Codebook::Mcg)? });
            assert_eq!(fitq_key.3, Exl3Codebook::Fitq.native_name(bits));
            let fitq_proj = Projection::load_geometry_bits(&dual_programs,
                fitq_key.0, fitq_key.1, fitq_key.2, fitq_key.4, fitq_key.3, rows, TrellisDType::Bf16)?;
            assert_eq!(fitq_proj.program.policy().codebook, fitq_key.3);
            assert!(fitq_proj.core(1, input.buffer, &mul1_w, &scratch, std::ptr::null_mut()).is_err());
            assert!(Projection::load_geometry_bits(&mcg_only,
                fitq_key.0, fitq_key.1, fitq_key.2, fitq_key.4, fitq_key.3, rows, TrellisDType::Bf16).is_err());

            // Missing mul1 policy in PROGRAMS.json must fail closed, never fall back to mcg.
            assert!(Projection::load_geometry_bits(&mcg_only,
                mul1_key.0, mul1_key.1, mul1_key.2, mul1_key.4, mul1_key.3, rows, TrellisDType::Bf16).is_err());
        }
        Ok(())
    }

    #[test]
    fn trellis_live_requirement_reports_honest_non_fused_reason_instead_of_made_up_program_name() -> Result<()> {
        use serde_json::json;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        let (k, n, side, rows) = (128usize, 256usize, 1usize, 64usize);

        let mut entries = Vec::new();
        let mut policies = Vec::new();
        // 1) K6 projection (no fused_program possible),
        // 2) non-fused K8 projection (fused_program: None),
        // 3) fused K8 projection missing *_live,
        // 4) fused K8 projection with *_live present.
        let specs: [(&str, usize, &str, Option<&str>, bool); 4] = [
            ("glmf_live_k6", 6, "mcg", None, false),
            ("glmf_live_k8_unfused", 8, "mcg", None, false),
            ("glmf_live_k8_fused_missing", 8, "mul1", Some("fused_k8_missing"), false),
            ("glmf_live_k8_fused_present", 8, "mul1", Some("fused_k8_present"), true),
        ];
        for (idx, &(shape, bits, book, fused, with_live)) in specs.iter().enumerate() {
            let out_n = n + idx * 128; // distinct (k, n, side, bits, book) per policy
            let routes = [format!("input_{shape}"), format!("core_{shape}"), format!("output_{shape}")];
            let mut policy = json!({
                "shape": shape, "input_features": k, "output_features": out_n,
                "sharded_side": side, "bits": bits, "codebook": book,
                "native_input": routes[0], "native_program": routes[1], "output_program": routes[2],
            });
            if let Some(f) = fused {
                policy["fused_program"] = json!(f);
            }
            policies.push(policy);
            let geometries = [
                json!({"features": k, "input_dtype": "bf16", "max_rows": 4096}),
                json!({"abi_version": 1, "input_features": k, "output_features": out_n, "bits": bits,
                    "codebook": book, "sharded_side": side, "rotation_count": 1, "max_rows": 4096,
                    "split_k_blocks": 8, "splits": 1, "ctas_per_sm": 4}),
                json!({"features": out_n, "output_dtype": "bf16", "max_rows": 4096}),
            ];
            let pointers = [
                vec!["input", "suh", "rotated", "input_block_scales"],
                vec!["rotated_inputs", "payload", "input_block_scales", "partial", "output"],
                vec!["input", "svh", "output"],
            ];
            for i in 0..3 {
                entries.push(json!({"name": format!("dense_trellis_k6_{}", routes[i]), "capacity_rows": 4096,
                    "geometry": geometries[i],
                    "pointers": pointers[i].iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                    "scalars": vec![json!({"type": "int32"}); if i == 1 { 3 } else { 2 }],
                    "scratch_bytes_at_capacity": if i == 1 { json!({"partial": 4096 * out_n * 4}) } else { json!({}) }}));
            }
            if let Some(f) = fused {
                let fused_scratch = cuteafd_ffi::dense_trellis::fused_scratch_bytes(64, k, out_n)?;
                let fused_geom = json!({
                    "abi_version": 1, "fused_transform": true,
                    "input_features": k, "output_features": out_n,
                    "bits": bits, "codebook": book, "sharded_side": side, "max_rows": 64,
                    "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16",
                    "output_dtype": "bf16", "ctas_per_sm": 4, "exact_row_cap": 64,
                    "decode_route_thresholds": [],
                });
                let fused_ptrs = vec!["x", "payload", "suh", "svh", "scratch", "output"];
                entries.push(json!({"name": format!("dense_trellis_k6_{f}"), "capacity_rows": 64,
                    "geometry": fused_geom,
                    "pointers": fused_ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                    "scalars": vec![json!({"type": "int32"}); 2],
                    "scratch_bytes_at_capacity": json!({"scratch": fused_scratch})}));
                if with_live {
                    let mut live_ptrs = fused_ptrs.clone();
                    live_ptrs.push("live_rows_ptr");
                    let mut live_geom = fused_geom.clone();
                    live_geom["live_rows"] = json!(true);
                    entries.push(json!({"name": format!("dense_trellis_k6_{f}_live"), "capacity_rows": 64,
                        "geometry": live_geom,
                        "pointers": live_ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                        "scalars": vec![json!({"type": "int32"}); 2],
                        "scratch_bytes_at_capacity": json!({"scratch": fused_scratch})}));
                }
            }
        }
        fixture.register_programs(&library, &entries)?;
        let dir = tempfile::tempdir()?;
        let manifest = dir.path().join("manifest.json");
        std::fs::write(&manifest, serde_json::to_vec(&json!({
            "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": policies}},
            "programs": entries,
        }))?)?;
        let programs = library.programs()?.with_manifest(&manifest)?;

        // K6 projection: reports honest ineligibility reason, NOT made-up dense_trellis_k6_*_live.
        let k6 = Projection::load_geometry_bits(&programs, k, n, side, 6, "mcg", rows, TrellisDType::Bf16)?;
        assert_eq!(
            classify_trellis_live_requirements(&k6.program, 64),
            vec![LiveRequirement::Ineligible("glmf_live_k6: no fused K8 *_live trellis (K6 projection)".into())]
        );

        // Non-fused K8 projection: reports honest ineligibility reason, NOT made-up program name.
        let k8_unfused = Projection::load_geometry_bits(&programs, k, n + 128, side, 8, "mcg", rows, TrellisDType::Bf16)?;
        assert_eq!(
            classify_trellis_live_requirements(&k8_unfused.program, 64),
            vec![LiveRequirement::Ineligible("glmf_live_k8_unfused: no fused K8 *_live trellis (K8 projection)".into())]
        );

        // Fused K8 projection missing *_live: reports exact missing fused *_live program name.
        let k8_missing = Projection::load_geometry_bits(&programs, k, n + 256, side, 8, "mul1", rows, TrellisDType::Bf16)?;
        assert_eq!(
            classify_trellis_live_requirements(&k8_missing.program, 64),
            vec![LiveRequirement::Missing("dense_trellis_k6_fused_k8_missing_live".into())]
        );

        // Fused K8 side=1 projection with *_live present: eligible without output_live.
        let k8_present = Projection::load_geometry_bits(&programs, k, n + 384, side, 8, "mul1", rows, TrellisDType::Bf16)?;
        assert!(classify_trellis_live_requirements(&k8_present.program, 64).is_empty());
        // Narrow fused_live (cap 64) requested at wide decode_rows=128 reports capacity shortfall.
        assert_eq!(
            classify_trellis_live_requirements(&k8_present.program, 128),
            vec![LiveRequirement::Missing(
                "dense_trellis_k6_fused_k8_present_live (capacity 64 below required bucket 128)".into()
            )]
        );
        Ok(())
    }

    /// Regression test for #571 (GLM Flash 2x RTX TP2 first-decode failure after #554 Phase 1):
    /// - 1x RTX (`side == 1`) fused K8 runs `fused_local_live` (egress is fused) and admits
    ///   bucketed decode even when `trellis_output_*_live` is absent.
    /// - 2x RTX TP2 (`side == 2`) fused K8 runs `fused_raw_live` followed by `core_reduce()` ->
    ///   `Projection::reduced_live()` -> `DenseTrellisDispatch::reduce_output_live()`, which
    ///   requires `trellis_output_*_live` with capacity >= `decode_rows`.
    ///   When `trellis_output_*_live` is absent (or undersized), admission MUST report it missing
    ///   so `DECODE_GRAPH_BUCKETS=auto` cleanly stays exact-row and `on` fails closed at startup,
    ///   rather than activating buckets and failing on the first decode step.
    #[test]
    fn tp2_fused_k8_requires_output_live_and_1x_fused_k8_does_not() -> Result<()> {
        use crate::shared::decode_graph::{
            check_bucket_thresholds, resolve_decode_graph_buckets, zero_waste_row_buckets,
            DecodeGraphBuckets, LiveDecodeRequirements,
        };
        use cuteafd_loader_io::{formats::dense_trellis::TrellisSide, formats::exl3_storage::Exl3Codebook};
        use serde_json::json;

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };

        let (k, n, max_rows, default_fused_cap) = (128usize, 256usize, 128usize, 129usize);

        let ptrs = |names: &[&str]| names.iter().map(|p| json!({"name": p})).collect::<Vec<_>>();
        let build_manifest = |with_fused_live: bool, unfused_cap: usize, output_live_cap: Option<usize>, fused_cap: usize| -> Result<Vec<serde_json::Value>> {
            let fused_scratch = cuteafd_ffi::dense_trellis::fused_scratch_bytes(fused_cap, k, n)?;
            let mut entries = Vec::new();
            let mut policies = Vec::new();
            let out_stem = format!("trellis_output_n{n}_bf16");
            let in_stem = format!("trellis_input_k{k}_bf16");
            entries.push(json!({
                "name": format!("dense_trellis_k6_{in_stem}"), "capacity_rows": unfused_cap,
                "geometry": {"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": unfused_cap},
                "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales"]),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
            }));
            entries.push(json!({
                "name": format!("dense_trellis_k6_{out_stem}"), "capacity_rows": unfused_cap,
                "geometry": {"features": n, "output_dtype": "bf16", "max_rows": unfused_cap},
                "pointers": ptrs(&["input", "svh", "output"]),
                "scalars": [{"type": "int32"}, {"type": "int32"}],
                "scratch_bytes_at_capacity": {},
            }));
            if let Some(live_cap) = output_live_cap {
                entries.push(json!({
                    "name": format!("dense_trellis_k6_{out_stem}_live"), "capacity_rows": live_cap,
                    "geometry": {"features": n, "output_dtype": "bf16", "max_rows": live_cap, "live_rows": true},
                    "pointers": ptrs(&["input", "svh", "output", "live_rows_ptr"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                }));
            }
            for (side, shape) in [(1usize, "glmf_kda_o"), (2usize, "glmf_kda_o_tp2")] {
                for book in ["mul1", Exl3Codebook::Fitq.native_name(8)] {
                    let core_stem = format!("trellis_{shape}_{book}_k8");
                    let fused_stem = format!("{core_stem}_fused");
                    policies.push(json!({
                        "shape": shape, "input_features": k, "output_features": n,
                        "sharded_side": side, "bits": 8, "codebook": book,
                        "native_input": in_stem, "native_program": core_stem,
                        "output_program": out_stem, "fused_program": fused_stem,
                    }));
                    entries.push(json!({
                        "name": format!("dense_trellis_k6_{core_stem}"), "capacity_rows": unfused_cap,
                        "geometry": {
                            "abi_version": 1, "input_features": k, "output_features": n, "bits": 8,
                            "codebook": book, "sharded_side": side, "rotation_count": 1, "max_rows": unfused_cap,
                            "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4,
                        },
                        "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]),
                        "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                        "scratch_bytes_at_capacity": {"partial": unfused_cap * n * 4},
                    }));
                    let fused_odt = if side == 2 { "raw_f32" } else { "bf16" };
                    let fused_ptrs: &[&str] = if side == 2 {
                        &["x", "payload", "suh", "scratch", "output"]
                    } else {
                        &["x", "payload", "suh", "svh", "scratch", "output"]
                    };
                    let fused_geom = json!({
                        "abi_version": 1, "fused_transform": true,
                        "input_features": k, "output_features": n, "bits": 8,
                        "codebook": book, "sharded_side": side, "max_rows": fused_cap,
                        "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16",
                        "output_dtype": fused_odt, "ctas_per_sm": 4, "exact_row_cap": fused_cap,
                        "decode_route_thresholds": [],
                    });
                    entries.push(json!({
                        "name": format!("dense_trellis_k6_{fused_stem}"), "capacity_rows": fused_cap,
                        "geometry": fused_geom,
                        "pointers": fused_ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                        "scalars": [{"type": "int32"}, {"type": "int32"}],
                        "scratch_bytes_at_capacity": {"scratch": fused_scratch},
                    }));
                    if with_fused_live {
                        let mut live_ptrs: Vec<&str> = fused_ptrs.to_vec();
                        live_ptrs.push("live_rows_ptr");
                        let mut live_geom = fused_geom.clone();
                        live_geom["live_rows"] = json!(true);
                        entries.push(json!({
                            "name": format!("dense_trellis_k6_{fused_stem}_live"), "capacity_rows": fused_cap,
                            "geometry": live_geom,
                            "pointers": live_ptrs.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                            "scalars": [{"type": "int32"}, {"type": "int32"}],
                            "scratch_bytes_at_capacity": {"scratch": fused_scratch},
                        }));
                    }
                }
            }
            Ok(vec![json!({
                "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": policies}},
                "programs": entries,
            })])
        };

        const READY: u32 = 2.0f32.to_bits();
        static LIVE_ADD_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        unsafe extern "C" fn spy_bf16_f32_add_live(
            _a: *const u16, _b: *const u16, dst: *mut f32, _rows: u32, _width: u32,
            _sms: i32, _live_rows_ptr: *const u32, _stream: *mut std::ffi::c_void,
        ) -> i32 {
            LIVE_ADD_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            // SAFETY: caller validated `dst` holds at least `rows * width` f32 elements.
            unsafe { *dst = f32::from_bits(READY); }
            0
        }

        let load_programs_with_caps = |with_fused_live: bool, unfused_cap: usize, output_live_cap: Option<usize>, fused_cap: usize| -> Result<cuteafd_ffi::programs::Programs<'_>> {
            let manifest_val = build_manifest(with_fused_live, unfused_cap, output_live_cap, fused_cap)?.pop().unwrap();
            let entries = manifest_val["programs"].as_array().unwrap();
            fixture.register_programs(&library, entries)?;
            for (idx, entry) in entries.iter().enumerate() {
                let name = entry["name"].as_str().unwrap_or("");
                let tag = if name.contains("trellis_output_") && name.ends_with("_live") {
                    b'O'
                } else if name.contains("trellis_output_") && !name.contains("_live") {
                    b'o'
                } else if name.ends_with("_fused_live") {
                    b'F'
                } else {
                    b'x'
                };
                fixture.register_reply(&library, idx as u32, READY, tag)?;
            }
            library.programs()?.with_manifest_value(manifest_val)
        };
        let load_programs = |with_fused_live: bool, with_output_live: bool| -> Result<cuteafd_ffi::programs::Programs<'_>> {
            load_programs_with_caps(with_fused_live, 4096, with_output_live.then_some(4096), default_fused_cap)
        };

        let req_of = |proj: &Projection<'_>, decode_rows: usize| -> LiveDecodeRequirements {
            let mut ineligible = Vec::new();
            let mut missing = Vec::new();
            for req in classify_trellis_live_requirements(&proj.program, decode_rows) {
                match req {
                    LiveRequirement::Missing(m) => missing.push(m),
                    LiveRequirement::Ineligible(i) => ineligible.push(i),
                }
            }
            LiveDecodeRequirements { ineligible, missing }
        };

        let aligned64 = |b: &[usize]| check_bucket_thresholds(b, &glmf_projection_thresholds(64));
        let buckets64 = zero_waste_row_buckets(64);
        let mut add = library.bf16_f32_add()?;
        add.with_live_for_test(spy_bf16_f32_add_live);
        let clear = |b: cuteafd_ffi::CuteafdDeviceBuffer| cuteafd_ffi::CuteafdDeviceBuffer { flags: 0, ..b };
        let header_alloc = Allocation::new(device, 16, crate::shared::memory::TEST)?;
        let step_header = cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(clear(header_alloc.buffer))?;
        let rank0 = Allocation::new(device, 64 * n * 2, crate::shared::memory::TEST)?;
        let rank1 = Allocation::new(device, 64 * n * 2, crate::shared::memory::TEST)?;
        let reduced = Allocation::new(device, 64 * n * 4, crate::shared::memory::TEST)?;
        let output = Allocation::new(device, 64 * n * 2, crate::shared::memory::TEST)?;
        let input = Allocation::new(device, 64 * k * 2, crate::shared::memory::TEST)?;
        // 1.0bf16 + 1.0bf16 = 2.0f32 (bits == READY) so exact C++ bf16_f32_add_async satisfies fixture readiness.
        device.run(|| library.copy_h2d(rank0.buffer, &0x3f80u16.to_ne_bytes()))?;
        device.run(|| library.copy_h2d(rank1.buffer, &0x3f80u16.to_ne_bytes()))?;
        device.run(|| library.copy_h2d(input.buffer, &READY.to_ne_bytes()))?;
        let dispatch_events = |since: usize| -> Result<String> {
            Ok(fixture.events()?[since..].chars().filter(|c| matches!(c, 'F' | 'O' | 'o')).collect())
        };

        let make_weights = |side: TrellisSide, book: Exl3Codebook| -> Result<(CoreWeights<'_>, (u64, u64, u64))> {
            let tail = if book == Exl3Codebook::Fitq { 2 * n } else { 0 };
            let mut weights = CoreWeights {
                rotation: 128,
                payload: Allocation::new(device, n * k + tail, crate::shared::memory::TEST)?,
                suh: Allocation::new(device, k * 2, crate::shared::memory::TEST)?,
                svh: Allocation::new(device, n * 2, crate::shared::memory::TEST)?,
                shape: [n, k], side, bits: 8, codebook: book,
            };
            let saved = (weights.payload.buffer.flags, weights.suh.buffer.flags, weights.svh.buffer.flags);
            weights.payload.buffer.flags = 0;
            weights.suh.buffer.flags = 0;
            weights.svh.buffer.flags = 0;
            Ok((weights, saved))
        };
        let restore_weights = |weights: &mut CoreWeights<'_>, saved: (u64, u64, u64)| {
            (weights.payload.buffer.flags, weights.suh.buffer.flags, weights.svh.buffer.flags) = saved;
        };

        // Case 1 (#571 exact repro): fused_live present, trellis_output_*_live ABSENT.
        let progs_no_out = load_programs(true, false)?;
        for book in [Exl3Codebook::Mul1, Exl3Codebook::Fitq] {
            let book_name = book.native_name(8);
            // 1x RTX (side=1): fused_local_live does not need output_live -> buckets active & local_live runs.
            let tp1 = Projection::load_geometry_bits(&progs_no_out, k, n, 1, 8, book_name, max_rows, TrellisDType::Bf16)?;
            assert!(classify_trellis_live_requirements(&tp1.program, 64).is_empty(), "{book_name} tp1@64");
            assert!(classify_trellis_live_requirements(&tp1.program, 128).is_empty(), "{book_name} tp1@128");
            assert!(resolve_decode_graph_buckets(
                "glm5_flash", DecodeGraphBuckets::Auto, true, buckets64, || req_of(&tp1, 64), aligned64
            )?);
            let (mut tp1_w, tp1_saved) = make_weights(TrellisSide::Output, book)?;
            let mut tp1_scratch = ProjectionLayout::new(&tp1.program, max_rows)?.allocate(device, crate::shared::memory::TEST)?;
            for buf in tp1_scratch.buffers.values_mut() {
                buf.flags = 0;
            }
            let before_ev = fixture.events()?.len();
            tp1.local_live(8, clear(input.buffer), &tp1_w, &tp1_scratch, clear(output.buffer), Some(step_header), std::ptr::null_mut())?;
            assert_eq!(dispatch_events(before_ev)?, "F", "{book_name} 1x local_live must launch fused_live");
            restore_weights(&mut tp1_w, tp1_saved);

            // 2x RTX TP2 (side=2): missing output_live MUST be reported at admission so Auto stays exact-row
            // and On fails closed at startup (never activating buckets to crash on first decode step rows=8).
            let tp2 = Projection::load_geometry_bits(&progs_no_out, k, n, 2, 8, book_name, max_rows, TrellisDType::Bf16)?;
            let expected_out_live = format!("dense_trellis_k6_trellis_output_n{n}_bf16_live");
            assert_eq!(
                classify_trellis_live_requirements(&tp2.program, 64),
                vec![LiveRequirement::Missing(expected_out_live.clone())],
                "{book_name} tp2 must require output_live"
            );
            assert!(
                !resolve_decode_graph_buckets(
                    "glm5_flash", DecodeGraphBuckets::Auto, true, buckets64, || req_of(&tp2, 64), aligned64
                )?,
                "{book_name} tp2 Auto must disable buckets when output_live is absent"
            );
            let err = resolve_decode_graph_buckets(
                "glm5_flash", DecodeGraphBuckets::On, true, buckets64, || req_of(&tp2, 64), aligned64
            ).unwrap_err();
            assert!(err.to_string().contains(&expected_out_live), "{book_name}: {err:#}");

            // Prove exact runtime behavior: live reduced_live(Some(header)) at rows=8 fails closed with
            // the exact #571 error and zero launches, while exact-row fallback reduced_live(None) launches exact egress.
            let (mut tp2_w, tp2_saved) = make_weights(TrellisSide::Input, book)?;
            let before_add = LIVE_ADD_CALLS.load(std::sync::atomic::Ordering::SeqCst);
            let before_ev = fixture.events()?.len();
            let live_err = tp2.reduced_live(
                &add, 8, clear(rank0.buffer), clear(rank1.buffer), clear(reduced.buffer), &tp2_w, clear(output.buffer),
                Some(step_header), std::ptr::null_mut(),
            ).unwrap_err();
            assert!(live_err.to_string().contains("trellis output _live twin unavailable"), "{live_err:#}");
            assert_eq!(LIVE_ADD_CALLS.load(std::sync::atomic::Ordering::SeqCst), before_add);
            assert_eq!(dispatch_events(before_ev)?, "");
            let before_ev = fixture.events()?.len();
            tp2.reduced_live(
                &add, 8, clear(rank0.buffer), clear(rank1.buffer), clear(reduced.buffer), &tp2_w, clear(output.buffer),
                None, std::ptr::null_mut(),
            )?;
            assert_eq!(dispatch_events(before_ev)?, "o", "{book_name} exact reduced_live(None) must launch exact output");
            restore_weights(&mut tp2_w, tp2_saved);
        }

        // Case 2: BOTH fused_live AND trellis_output_*_live missing -> both reported for side=2.
        let progs_neither = load_programs(false, false)?;
        let tp2_neither = Projection::load_geometry_bits(&progs_neither, k, n, 2, 8, "mul1", max_rows, TrellisDType::Bf16)?;
        assert_eq!(
            classify_trellis_live_requirements(&tp2_neither.program, 64),
            vec![
                LiveRequirement::Missing("dense_trellis_k6_trellis_glmf_kda_o_tp2_mul1_k8_fused_live".into()),
                LiveRequirement::Missing(format!("dense_trellis_k6_trellis_output_n{n}_bf16_live")),
            ]
        );

        // Case 3a: Real manifest with matched exact+live output capacity 64 loaded through the
        // production loader (`Projection::load_geometry_bits` -> `load_unfused_live`) using the
        // canonical `trellis_output_*_live` name: admits buckets at 64, falls back to exact-row
        // (`Auto`) and fails closed (`On`) at 128 with explicit capacity shortfall.
        let aligned128 = |b: &[usize]| check_bucket_thresholds(b, &glmf_projection_thresholds(128));
        let buckets128 = zero_waste_row_buckets(128);
        let progs_cap64 = load_programs_with_caps(true, 64, Some(64), 64)?;
        let tp2_cap64 = Projection::load_geometry_bits(&progs_cap64, k, n, 2, 8, "mul1", 64, TrellisDType::Bf16)?;
        assert!(tp2_cap64.program.has_output_live() && tp2_cap64.program.output_live_covers(64));
        assert!(classify_trellis_live_requirements(&tp2_cap64.program, 64).is_empty());
        assert!(resolve_decode_graph_buckets(
            "glm5_flash", DecodeGraphBuckets::Auto, true, buckets64, || req_of(&tp2_cap64, 64), aligned64
        )?);
        assert!(!tp2_cap64.program.output_live_covers(128));
        assert_eq!(
            classify_trellis_live_requirements(&tp2_cap64.program, 128),
            vec![
                LiveRequirement::Missing(
                    "dense_trellis_k6_trellis_glmf_kda_o_tp2_mul1_k8_fused_live (capacity 64 below required bucket 128)".into()
                ),
                LiveRequirement::Missing(format!(
                    "dense_trellis_k6_trellis_output_n{n}_bf16_live (capacity 64 below required bucket 128)"
                )),
            ]
        );
        assert!(!resolve_decode_graph_buckets(
            "glm5_flash", DecodeGraphBuckets::Auto, true, buckets128, || req_of(&tp2_cap64, 128), aligned128
        )?);
        let err_cap64 = resolve_decode_graph_buckets(
            "glm5_flash", DecodeGraphBuckets::On, true, buckets128, || req_of(&tp2_cap64, 128), aligned128
        ).unwrap_err();
        assert!(
            err_cap64.to_string().contains(&format!(
                "dense_trellis_k6_trellis_output_n{n}_bf16_live (capacity 64 below required bucket 128)"
            )),
            "{err_cap64:#}"
        );

        // Case 3b: Mismatched canonical `trellis_output_*_live` capacity (64 vs exact 4096) fails
        // closed at load time inside `load_unfused_live` (`validate_live_twin`).
        let progs_mismatched = load_programs_with_caps(true, 4096, Some(64), default_fused_cap)?;
        let load_err = match Projection::load_geometry_bits(&progs_mismatched, k, n, 2, 8, "mul1", max_rows, TrellisDType::Bf16) {
            Ok(_) => anyhow::bail!("expected mismatched output_live capacity to fail closed at load"),
            Err(err) => err,
        };
        assert!(load_err.to_string().contains("capacity differs from"), "{load_err:#}");

        // Case 4: BOTH fused_live (cap 129) AND trellis_output_*_live (cap 4096) present ->
        // 2x RTX TP2 admits buckets (Auto and On) and executes reduced_live at rows=8 and rows=64!
        let progs_full = load_programs(true, true)?;
        for book in [Exl3Codebook::Mul1, Exl3Codebook::Fitq] {
            let book_name = book.native_name(8);
            let tp2_full = Projection::load_geometry_bits(&progs_full, k, n, 2, 8, book_name, max_rows, TrellisDType::Bf16)?;
            assert!(classify_trellis_live_requirements(&tp2_full.program, 64).is_empty(), "{book_name} full@64");
            assert!(classify_trellis_live_requirements(&tp2_full.program, 128).is_empty(), "{book_name} full@128");
            // Zero rows and rows exceeding the projection limit fail closed even when output_live capacity is 4096.
            assert!(!tp2_full.program.output_live_covers(0) && !tp2_full.program.missing_output_live_for(0).is_empty());
            assert!(!tp2_full.program.output_live_covers(max_rows + 1) && !tp2_full.program.missing_output_live_for(max_rows + 1).is_empty());
            assert!(!classify_trellis_live_requirements(&tp2_full.program, max_rows + 1).is_empty());
            assert!(resolve_decode_graph_buckets(
                "glm5_flash", DecodeGraphBuckets::Auto, true, buckets64, || req_of(&tp2_full, 64), aligned64
            )?);
            assert!(resolve_decode_graph_buckets(
                "glm5_flash", DecodeGraphBuckets::On, true, buckets64, || req_of(&tp2_full, 64), aligned64
            )?);
            let (mut tp2_w, tp2_saved) = make_weights(TrellisSide::Input, book)?;
            for rows in [8usize, 64] {
                let before_add = LIVE_ADD_CALLS.load(std::sync::atomic::Ordering::SeqCst);
                let before_ev = fixture.events()?.len();
                tp2_full.reduced_live(
                    &add, rows, clear(rank0.buffer), clear(rank1.buffer), clear(reduced.buffer), &tp2_w, clear(output.buffer),
                    Some(step_header), std::ptr::null_mut(),
                )?;
                assert_eq!(LIVE_ADD_CALLS.load(std::sync::atomic::Ordering::SeqCst), before_add + 1);
                assert_eq!(dispatch_events(before_ev)?, "O", "{book_name} reduced_live({rows}) must launch output_live");
            }
            restore_weights(&mut tp2_w, tp2_saved);
        }
        Ok(())
    }

    /// Compatibility regression test for #571 + #554 Phase 2 (`TRELLIS_LIVE_WIDE_ADMITTED = true`):
    /// verifies that GLM-5.3-Flash 2x RTX TP2 (`side == 2`) fused K8 + `trellis_output_*_live`
    /// behaves cleanly across both `<= 64` and wide `65..=128` buckets when `TRELLIS_LIVE_WIDE_ADMITTED`
    /// is enabled (including when a union package also exports 64-row unfused `*_live` twins):
    /// - Wide fused K8 (cap 129) + canonical `trellis_output_*_live` (cap 4096) admits 1..=64 and
    ///   65..=128, emits no spurious 64-row unfused stripe threshold, and executes `core_live` (F)
    ///   + `reduced_live` (add_live + single `O`) at `[8, 64, 96, 128]`.
    /// - Missing `trellis_output_*_live` stays fail-closed at wide 128 (zero launches on
    ///   `reduced_live(Some(header))`), even when union unfused `*_live` twins are present.
    /// - Narrow fused K8 (cap 64) + union unfused 64-row `core_live` STILL fails closed at 128 in
    ///   `classify_trellis_live_requirements` because GLM-5.3-Flash requires `fused_live_covers(rows)`.
    #[test]
    fn tp2_output_live_twin_compatible_with_wide_admitted_across_64_and_128() -> Result<()> {
        use crate::shared::decode_graph::{
            check_bucket_thresholds, resolve_decode_graph_buckets, zero_waste_row_buckets,
            DecodeGraphBuckets, LiveDecodeRequirements,
        };
        use cuteafd_ffi::dense_trellis::{TrellisRoute, TRELLIS_LIVE_WIDE_ADMITTED};
        use cuteafd_loader_io::{formats::dense_trellis::TrellisSide, formats::exl3_storage::Exl3Codebook};
        use serde_json::json;

        assert!(TRELLIS_LIVE_WIDE_ADMITTED, "Phase 2 requires TRELLIS_LIVE_WIDE_ADMITTED == true");

        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 30)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };

        let (k, n, max_rows) = (128usize, 256usize, 128usize);
        let ptrs = |names: &[&str]| names.iter().map(|p| json!({"name": p})).collect::<Vec<_>>();
        const READY: u32 = 2.0f32.to_bits();
        static WIDE_LIVE_ADD_CALLS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        unsafe extern "C" fn spy_wide_bf16_f32_add_live(
            _a: *const u16, _b: *const u16, dst: *mut f32, _rows: u32, _width: u32,
            _sms: i32, _live_rows_ptr: *const u32, _stream: *mut std::ffi::c_void,
        ) -> i32 {
            WIDE_LIVE_ADD_CALLS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            // SAFETY: caller validated `dst` holds at least `rows * width` f32 elements.
            unsafe { *dst = f32::from_bits(READY); }
            0
        }

        let load_union_programs = |fused_cap: usize, with_output_live: bool, with_unfused_core_live: bool|
            -> Result<cuteafd_ffi::programs::Programs<'_>>
        {
            let fused_scratch = cuteafd_ffi::dense_trellis::fused_scratch_bytes(fused_cap, k, n)?;
            let out_stem = format!("trellis_output_n{n}_bf16");
            let in_stem = format!("trellis_input_k{k}_bf16");
            let mut entries = vec![
                json!({
                    "name": format!("dense_trellis_k6_{in_stem}"), "capacity_rows": 4096,
                    "geometry": {"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096},
                    "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                }),
                json!({
                    "name": format!("dense_trellis_k6_{out_stem}"), "capacity_rows": 4096,
                    "geometry": {"features": n, "output_dtype": "bf16", "max_rows": 4096},
                    "pointers": ptrs(&["input", "svh", "output"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                }),
            ];
            if with_unfused_core_live {
                entries.push(json!({
                    "name": format!("dense_trellis_k6_{in_stem}_live"), "capacity_rows": 4096,
                    "geometry": {"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096, "live_rows": true},
                    "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales", "live_rows_ptr"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                }));
            }
            if with_output_live {
                entries.push(json!({
                    "name": format!("dense_trellis_k6_{out_stem}_live"), "capacity_rows": 4096,
                    "geometry": {"features": n, "output_dtype": "bf16", "max_rows": 4096, "live_rows": true},
                    "pointers": ptrs(&["input", "svh", "output", "live_rows_ptr"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {},
                }));
            }
            let mut policies = Vec::new();
            for book in ["mul1", Exl3Codebook::Fitq.native_name(8)] {
                let core_stem = format!("trellis_glmf_kda_o_tp2_{book}_k8");
                let fused_stem = format!("{core_stem}_fused");
                policies.push(json!({
                    "shape": "glmf_kda_o_tp2", "input_features": k, "output_features": n,
                    "sharded_side": 2, "bits": 8, "codebook": book,
                    "native_input": in_stem, "native_program": core_stem,
                    "output_program": out_stem, "fused_program": fused_stem,
                }));
                entries.push(json!({
                    "name": format!("dense_trellis_k6_{core_stem}"), "capacity_rows": 4096,
                    "geometry": {
                        "abi_version": 1, "input_features": k, "output_features": n, "bits": 8,
                        "codebook": book, "sharded_side": 2, "rotation_count": 1, "max_rows": 4096,
                        "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4,
                        "decode_route_thresholds": [8, 16, 32, 48],
                    },
                    "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"partial": 4096 * n * 4},
                }));
                if with_unfused_core_live {
                    entries.push(json!({
                        "name": format!("dense_trellis_k6_{core_stem}_live"), "capacity_rows": 64,
                        "geometry": {
                            "abi_version": 1, "input_features": k, "output_features": n, "bits": 8,
                            "codebook": book, "sharded_side": 2, "rotation_count": 1, "max_rows": 64,
                            "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16", "ctas_per_sm": 4,
                            "decode_route_thresholds": [8, 16, 32, 48], "live_rows": true,
                        },
                        "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output", "live_rows_ptr"]),
                        "scalars": [{"type": "int32"}, {"type": "int32"}, {"type": "int32"}],
                        "scratch_bytes_at_capacity": {"partial": 64 * n * 4},
                    }));
                }
                let fused_geom = json!({
                    "abi_version": 1, "fused_transform": true,
                    "input_features": k, "output_features": n, "bits": 8,
                    "codebook": book, "sharded_side": 2, "max_rows": fused_cap,
                    "split_k_blocks": 8, "splits": 1, "input_dtype": "bf16",
                    "output_dtype": "raw_f32", "ctas_per_sm": 4, "exact_row_cap": fused_cap,
                    "decode_route_thresholds": [],
                });
                entries.push(json!({
                    "name": format!("dense_trellis_k6_{fused_stem}"), "capacity_rows": fused_cap,
                    "geometry": fused_geom,
                    "pointers": ptrs(&["x", "payload", "suh", "scratch", "output"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": fused_scratch},
                }));
                let mut live_geom = fused_geom;
                live_geom["live_rows"] = json!(true);
                entries.push(json!({
                    "name": format!("dense_trellis_k6_{fused_stem}_live"), "capacity_rows": fused_cap,
                    "geometry": live_geom,
                    "pointers": ptrs(&["x", "payload", "suh", "scratch", "output", "live_rows_ptr"]),
                    "scalars": [{"type": "int32"}, {"type": "int32"}],
                    "scratch_bytes_at_capacity": {"scratch": fused_scratch},
                }));
            }
            fixture.register_programs(&library, &entries)?;
            for (idx, entry) in entries.iter().enumerate() {
                let name = entry["name"].as_str().unwrap_or("");
                let tag = if name.contains("trellis_output_") && name.ends_with("_live") {
                    b'O'
                } else if name.ends_with("_fused_live") {
                    b'F'
                } else if name.contains("trellis_input_") && name.ends_with("_live") {
                    b'i'
                } else if name.ends_with("_live") {
                    b'c'
                } else {
                    b'x'
                };
                fixture.register_reply(&library, idx as u32, READY, tag)?;
            }
            library.programs()?.with_manifest_value(json!({
                "families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": policies}},
                "programs": entries,
            }))
        };

        let req_of = |proj: &Projection<'_>, decode_rows: usize| -> LiveDecodeRequirements {
            let mut ineligible = Vec::new();
            let mut missing = Vec::new();
            for req in classify_trellis_live_requirements(&proj.program, decode_rows) {
                match req {
                    LiveRequirement::Missing(m) => missing.push(m),
                    LiveRequirement::Ineligible(i) => ineligible.push(i),
                }
            }
            LiveDecodeRequirements { ineligible, missing }
        };

        let mut add = library.bf16_f32_add()?;
        add.with_live_for_test(spy_wide_bf16_f32_add_live);
        let clear = |b: cuteafd_ffi::CuteafdDeviceBuffer| cuteafd_ffi::CuteafdDeviceBuffer { flags: 0, ..b };
        let header_alloc = Allocation::new(device, 16, crate::shared::memory::TEST)?;
        let step_header = cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(clear(header_alloc.buffer))?;
        let rank0 = Allocation::new(device, max_rows * n * 2, crate::shared::memory::TEST)?;
        let rank1 = Allocation::new(device, max_rows * n * 2, crate::shared::memory::TEST)?;
        let reduced = Allocation::new(device, max_rows * n * 4, crate::shared::memory::TEST)?;
        let output = Allocation::new(device, max_rows * n * 2, crate::shared::memory::TEST)?;
        let input = Allocation::new(device, max_rows * k * 2, crate::shared::memory::TEST)?;
        device.run(|| library.copy_h2d(rank0.buffer, &0x3f80u16.to_ne_bytes()))?;
        device.run(|| library.copy_h2d(rank1.buffer, &0x3f80u16.to_ne_bytes()))?;
        device.run(|| library.copy_h2d(input.buffer, &READY.to_ne_bytes()))?;
        let dispatch_events = |since: usize| -> Result<String> {
            Ok(fixture.events()?[since..].chars().filter(|c| matches!(c, 'F' | 'O' | 'i' | 'c')).collect())
        };

        let buckets64 = zero_waste_row_buckets(64);
        let buckets128 = zero_waste_row_buckets(128);
        let aligned64 = |b: &[usize]| check_bucket_thresholds(b, &glmf_projection_thresholds(64));
        let aligned128 = |b: &[usize]| check_bucket_thresholds(b, &glmf_projection_thresholds(128));

        // 1. Wide fused K8 (cap 129) + trellis_output_*_live (cap 4096) + union 64-row unfused twins:
        //    admits 1..=64 and 65..=128 cleanly, emits no spurious 64-row stripe edge, and executes
        //    fused_raw_live ('F') + reduced_live ('O') across [8, 64, 96, 128].
        let progs_wide = load_union_programs(129, true, true)?;
        for book in [Exl3Codebook::Mul1, Exl3Codebook::Fitq] {
            let book_name = book.native_name(8);
            let tp2 = Projection::load_geometry_bits(&progs_wide, k, n, 2, 8, book_name, max_rows, TrellisDType::Bf16)?;
            assert!(classify_trellis_live_requirements(&tp2.program, 64).is_empty(), "{book_name} @64");
            assert!(classify_trellis_live_requirements(&tp2.program, 128).is_empty(), "{book_name} @128");
            for rows in [1usize, 8, 64, 65, 96, 128] {
                assert!(tp2.program.fused_live_covers(rows), "{book_name} fused_live_covers({rows})");
                assert!(tp2.program.output_live_covers(rows), "{book_name} output_live_covers({rows})");
                assert!(tp2.program.missing_output_live_for(rows).is_empty(), "{book_name} missing_output_live_for({rows})");
                assert!(tp2.program.live_covers(TrellisRoute::Core, rows), "{book_name} live_covers({rows})");
                assert!(tp2.program.missing_live(TrellisRoute::Core, rows).is_empty(), "{book_name} missing_live({rows})");
            }
            assert!(!tp2.program.output_live_covers(0) && !tp2.program.missing_output_live_for(0).is_empty());
            assert!(!tp2.program.output_live_covers(129) && !tp2.program.missing_output_live_for(129).is_empty());
            assert!(tp2.program.decode_route_thresholds(TrellisRoute::Core, 64)?.is_empty());
            assert!(tp2.program.decode_route_thresholds(TrellisRoute::Core, 128)?.is_empty());
            assert!(resolve_decode_graph_buckets(
                "glm5_flash", DecodeGraphBuckets::On, true, buckets64, || req_of(&tp2, 64), aligned64
            )?);
            assert!(resolve_decode_graph_buckets(
                "glm5_flash", DecodeGraphBuckets::On, true, buckets128, || req_of(&tp2, 128), aligned128
            )?);

            let tail = if book == Exl3Codebook::Fitq { 2 * n } else { 0 };
            let mut weights = CoreWeights {
                rotation: 128,
                payload: Allocation::new(device, n * k + tail, crate::shared::memory::TEST)?,
                suh: Allocation::new(device, k * 2, crate::shared::memory::TEST)?,
                svh: Allocation::new(device, n * 2, crate::shared::memory::TEST)?,
                shape: [n, k], side: TrellisSide::Input, bits: 8, codebook: book,
            };
            let saved = (weights.payload.buffer.flags, weights.suh.buffer.flags, weights.svh.buffer.flags);
            weights.payload.buffer.flags = 0;
            weights.suh.buffer.flags = 0;
            weights.svh.buffer.flags = 0;
            let mut scratch = ProjectionLayout::new(&tp2.program, max_rows)?.allocate(device, crate::shared::memory::TEST)?;
            for buf in scratch.buffers.values_mut() {
                buf.flags = 0;
            }
            for rows in [8usize, 64, 96, 128] {
                let before_ev = fixture.events()?.len();
                tp2.core_live(rows, clear(input.buffer), &weights, &scratch, Some(step_header), std::ptr::null_mut())?;
                assert_eq!(dispatch_events(before_ev)?, "F", "{book_name} core_live({rows}) must stay fused");
                let before_add = WIDE_LIVE_ADD_CALLS.load(std::sync::atomic::Ordering::SeqCst);
                let before_ev = fixture.events()?.len();
                tp2.reduced_live(
                    &add, rows, clear(rank0.buffer), clear(rank1.buffer), clear(reduced.buffer),
                    &weights, clear(output.buffer), Some(step_header), std::ptr::null_mut(),
                )?;
                assert_eq!(WIDE_LIVE_ADD_CALLS.load(std::sync::atomic::Ordering::SeqCst), before_add + 1);
                assert_eq!(dispatch_events(before_ev)?, "O", "{book_name} reduced_live({rows}) must launch output_live");
            }
            (weights.payload.buffer.flags, weights.suh.buffer.flags, weights.svh.buffer.flags) = saved;
        }

        // 2. Missing trellis_output_*_live stays fail-closed at wide 128 even when fused_live (129)
        //    and union unfused core_live (64) are present under TRELLIS_LIVE_WIDE_ADMITTED = true.
        let progs_no_out = load_union_programs(129, false, true)?;
        let tp2_no_out = Projection::load_geometry_bits(&progs_no_out, k, n, 2, 8, "mul1", max_rows, TrellisDType::Bf16)?;
        let expected_out_live = format!("dense_trellis_k6_trellis_output_n{n}_bf16_live");
        assert_eq!(
            classify_trellis_live_requirements(&tp2_no_out.program, 128),
            vec![LiveRequirement::Missing(expected_out_live.clone())]
        );
        assert!(!resolve_decode_graph_buckets(
            "glm5_flash", DecodeGraphBuckets::Auto, true, buckets128, || req_of(&tp2_no_out, 128), aligned128
        )?);
        let err_no_out = resolve_decode_graph_buckets(
            "glm5_flash", DecodeGraphBuckets::On, true, buckets128, || req_of(&tp2_no_out, 128), aligned128
        ).unwrap_err();
        assert!(err_no_out.to_string().contains(&expected_out_live), "{err_no_out:#}");
        let mut weights = CoreWeights {
            rotation: 128,
            payload: Allocation::new(device, n * k, crate::shared::memory::TEST)?,
            suh: Allocation::new(device, k * 2, crate::shared::memory::TEST)?,
            svh: Allocation::new(device, n * 2, crate::shared::memory::TEST)?,
            shape: [n, k], side: TrellisSide::Input, bits: 8, codebook: Exl3Codebook::Mul1,
        };
        let saved = (weights.payload.buffer.flags, weights.suh.buffer.flags, weights.svh.buffer.flags);
        weights.payload.buffer.flags = 0;
        weights.suh.buffer.flags = 0;
        weights.svh.buffer.flags = 0;
        for rows in [64usize, 128] {
            let before_add = WIDE_LIVE_ADD_CALLS.load(std::sync::atomic::Ordering::SeqCst);
            let before_ev = fixture.events()?.len();
            let err = tp2_no_out.reduced_live(
                &add, rows, clear(rank0.buffer), clear(rank1.buffer), clear(reduced.buffer),
                &weights, clear(output.buffer), Some(step_header), std::ptr::null_mut(),
            ).unwrap_err();
            assert!(err.to_string().contains("trellis output _live twin unavailable"), "rows={rows}: {err:#}");
            assert_eq!(WIDE_LIVE_ADD_CALLS.load(std::sync::atomic::Ordering::SeqCst), before_add);
            assert_eq!(dispatch_events(before_ev)?, "");
        }
        (weights.payload.buffer.flags, weights.suh.buffer.flags, weights.svh.buffer.flags) = saved;

        // 3. Narrow fused K8 (cap 64) + union unfused 64-row core_live + output_live (4096):
        //    under TRELLIS_LIVE_WIDE_ADMITTED = true, generic `live_covers(Core, 128)` is true via
        //    two-stripe unfused core above fused_max=64, yet GLM-5.3-Flash admission STILL fails
        //    closed at 128 because `core_linear` enforces `fused_live_covers(rows)`.
        let progs_narrow_fused = load_union_programs(64, true, true)?;
        let tp2_narrow = Projection::load_geometry_bits(&progs_narrow_fused, k, n, 2, 8, "mul1", max_rows, TrellisDType::Bf16)?;
        assert!(tp2_narrow.program.live_covers(TrellisRoute::Core, 128));
        assert!(tp2_narrow.program.output_live_covers(128));
        assert!(classify_trellis_live_requirements(&tp2_narrow.program, 64).is_empty());
        assert_eq!(
            classify_trellis_live_requirements(&tp2_narrow.program, 128),
            vec![LiveRequirement::Missing(
                "dense_trellis_k6_trellis_glmf_kda_o_tp2_mul1_k8_fused_live (capacity 64 below required bucket 128)".into()
            )]
        );
        Ok(())
    }

    /// A FITQ package in format 2 with every rotation 128 wide, from its files to the launches of a whole engine over the
    /// stub library: a K6 and a K8 matrix load the bytes of format 1.0 and run the same programs on them, exact, INT8
    /// and as a live decode graph.
    #[test]
    fn fitq_signs_in_rows_of_128_load_and_launch_like_flat_signs() -> Result<()> {
        use crate::shared::{dense_trellis::CoreWeightLayout, experts::rtx::dense::DenseLoad, memory::{device::Stream, TEST},
            placement::layers::AttentionShare, token_io::{EmbedPlacement, EmbedSource}};
        use cuteafd_loader_glm5_flash::{families::glm5_flash::{core::CoreInventory, GlmNextConfig},
            serving_capacity::{GlmfCoreScratch, GlmfScratchOptions, GlmfStepShape}};
        use cuteafd_loader_io::formats::{dense_trellis::TrellisSide,
            exl3_storage::{Exl3Codebook, FITQ_FORMAT_KEY, FITQ_FORMAT_ROTATION, FITQ_Q4K6}};
        use cuteafd_loader_placement::{formats::trellis_core::ProjectionScratchLayout, placement::*,
            plan::{testing, Checkpoint}};
        use serde_json::json;
        use std::os::unix::fs::FileExt;
        const K: usize = 4096;
        const N: usize = 8192;
        const ROWS: usize = 64;
        const NAME: &str = "self_attn.q_proj";
        let stem = format!("model.language_model.layers.0.{NAME}");
        let group = [("q", N, K), ("k", N, K), ("v", N, K), ("o", K, N)]
            .map(|(leaf, n, k)| (format!("model.language_model.layers.0.self_attn.{leaf}_proj"), n, k));
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 0, 1 << 40)?;
        fixture.configure_device_flags(&library, 0)?;
        fixture.immediate_copies(&library)?;
        let device = Device { library: &library, id: 0 };

        // Per code its input, core and output (`I` `C` `O`), its INT8 program (`A`), and for K8 the fused one and its live twin (`F` `L`).
        let (mut entries, mut tags, mut policies) = (Vec::new(), Vec::new(), Vec::new());
        let entry = |name: &str, pointers: &[&str], scalars: usize, scratch: serde_json::Value, cap: usize, geometry: serde_json::Value|
            json!({"name": format!("dense_trellis_k6_{name}"), "capacity_rows": cap, "geometry": geometry,
                "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                "scalars": vec![json!({"type": "int32"}); scalars], "scratch_bytes_at_capacity": scratch});
        entries.push(entry("input", &["input", "suh", "rotated", "input_block_scales"], 2, json!({}), 4096,
            json!({"features": K, "input_dtype": "bf16", "max_rows": 4096})));
        entries.push(entry("output", &["input", "svh", "output"], 2, json!({}), 4096,
            json!({"features": N, "output_dtype": "bf16", "max_rows": 4096})));
        tags.extend(['I', 'O']);
        for (key, bits) in [(FITQ_Q4K6, 6), (8, 8)] {
            let book = Exl3Codebook::Fitq.native_name(key);
            let geometry = json!({"abi_version": 1, "input_features": K, "output_features": N, "bits": bits, "codebook": book,
                "sharded_side": 1, "max_rows": 4096, "ctas_per_sm": 4});
            let with = |more: serde_json::Value| {
                let mut geometry = geometry.clone();
                geometry.as_object_mut().unwrap().extend(more.as_object().unwrap().clone());
                geometry
            };
            let (core, a8) = (format!("core_{book}"), format!("core_{book}_a8"));
            entries.push(entry(&core, &["rotated_inputs", "payload", "input_block_scales", "partial", "output"], 3,
                json!({"partial": 4096 * K.div_ceil(1024) * N * 4}), 4096,
                with(json!({"rotation_count": 1, "split_k_blocks": 8, "splits": K.div_ceil(1024)}))));
            entries.push(entry(&a8, &["x", "suh", "payload", "scratch", "output"], 2,
                json!({"scratch": cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, K)?}), 4096,
                with(json!({"rotation_count": 1, "exact_row_cap": 4096, "input_dtype": "bf16", "activation_precision": "int8_k128",
                    "fused_h128_ingress": true}))));
            tags.extend(['C', 'A']);
            let mut policy = json!({"shape": format!("fixture_{book}"), "input_features": K, "output_features": N, "sharded_side": 1,
                "bits": bits, "codebook": book, "native_input": "input", "native_program": core, "output_program": "output",
                "a8_program": a8});
            if bits == 8 {
                policy["fused_program"] = json!("fused");
                for (name, live) in [("fused", false), ("fused_live", true)] {
                    let mut geometry = with(json!({"fused_transform": true, "max_rows": ROWS, "split_k_blocks": 8, "splits": K.div_ceil(1024),
                        "input_dtype": "bf16", "output_dtype": "bf16", "exact_row_cap": ROWS, "decode_route_thresholds": []}));
                    let mut pointers = vec!["x", "payload", "suh", "svh", "scratch", "output"];
                    if live { geometry["live_rows"] = json!(true); pointers.push("live_rows_ptr"); }
                    entries.push(entry(name, &pointers, 2,
                        json!({"scratch": cuteafd_ffi::dense_trellis::fused_scratch_bytes(ROWS, K, N)?}), ROWS, geometry));
                    tags.push(if live { 'L' } else { 'F' });
                }
            }
            policies.push(policy);
        }
        // The step programs a workspace's sizes come from.
        for name in ["mhc_pre", "mhc_post_pre_m4096", "kda_m4096", "mla_producer_m4096", "sparse_mla_prefill_m4096", "o_m4096",
            "ffn_i2048_m4096", "ffn_i12288_m4096", "index_producer_m4096", "index_topk_prefill_m4096"] {
            entries.push(json!({"name": format!("glmf_{name}"), "capacity_rows": 4096, "geometry": {}, "pointers": [], "scalars": [],
                "scratch_bytes_at_capacity": {}}));
        }
        fixture.register_programs(&library, &entries)?;
        fixture.accept_program_launches(&library)?;
        let manifest = json!({"families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": policies}}, "programs": entries});
        let programs = library.programs()?.with_manifest_value(manifest)?;

        let modes = [LayerMode::Whole { gpu: 0, ffn: FfnMode::Split }];
        let spec = HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: 32, rows: 8, lanes: 1, entry_gpu: 0, head_gpu: 0,
            terminal: TerminalHome::Replicated };
        let execution = LayerExecutionPlan::new(&Placement { pool_tokens: 0, pool_limits: PoolLimits(vec![]),
            attention_placement: AttentionPlacement::Layers, attention_by_kind: vec![], peer_row_bytes: 0, onboard_layers: 0,
            max_pool_tokens_no_onboard: None, layers: modes.iter().map(|&mode| LayerAssignment { mode, experts: ExpertHome::Dense }).collect(),
            movables: vec![], expert_ranges: vec![], residual: residual_homes(&modes, &spec)?, tp2: None, draft_experts: None,
            items: vec![], hops: plan_hops(&modes, &spec)? }, spec)?;

        for (key, decode) in [(FITQ_Q4K6, "ICO"), (8, "F")] {
            let mut seen = Vec::new();
            for rows in [false, true] {
                let label = format!("{} rows={rows}", Exl3Codebook::Fitq.native_name(key));
                let mut hf = testing::glm5_flash_config(1);
                hf["text_config"]["layer_types"] = json!(["linear_attention"]);
                hf["quantization_config"] = json!({"quant_method": "exl3", "bits": 4, "codebook": "fitq"});
                let mut tensors = group.iter().flat_map(|(stem, n, k)| testing::exl3_codebook(stem, *n, *k, key, "fitq")).collect::<Vec<_>>();
                if rows {
                    hf["quantization_config"][FITQ_FORMAT_KEY] = json!(FITQ_FORMAT_ROTATION);
                    for (name, _, shape) in &mut tensors {
                        if name.ends_with(".suh") || name.ends_with(".svh") { *shape = vec![shape[0] / 128, 128]; }
                    }
                }
                let root = tempfile::tempdir()?;
                testing::write_snapshot(root.path(), &hf, &tensors, None);
                let mut checkpoint = Checkpoint::open(root.path())?;
                let codes = group.iter().map(|(stem, ..)| (stem.clone(), json!({"codebook": Exl3Codebook::Fitq.native_name(key)})))
                    .collect::<serde_json::Map<_, _>>();
                checkpoint.quantize_config = Some(json!({"tensor_storage": codes}));
                for tensor in checkpoint.tensors.iter().filter(|t| t.meta.name.starts_with(&stem)) {
                    let name = &tensor.meta.name;
                    let halves = |value: &dyn Fn(u64) -> u16| (0..tensor.meta.byte_length / 2).flat_map(|i| value(i).to_le_bytes()).collect::<Vec<_>>();
                    let bytes = if name.ends_with(".fitq") { Exl3Codebook::Fitq.marker_value(key).to_le_bytes().to_vec() }
                        else if name.ends_with(".fitq_srow") { halves(&|i| 0x3c00 + (i % 911) as u16) }
                        // Signs that repeat in no block, so a misplaced row shows.
                        else if name.ends_with("uh") || name.ends_with("vh") { halves(&|i| 0x3c00 | (u16::from(i * i % 8191 % 3 == 0) << 15)) }
                        else { (0..tensor.meta.byte_length).map(|i| (i.wrapping_mul(17) % 251) as u8).collect() };
                    std::fs::File::options().write(true).open(root.path().join(&tensor.shard))?.write_all_at(&bytes, tensor.meta.byte_offset)?;
                }
                let cfg = GlmNextConfig::from_hf(&hf)?;
                let inventory = CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
                let loaded = CoreWeightLayout::new(&inventory.projections[&stem], TrellisSide::Output, 0, 1)?
                    .load_recorded(device, &checkpoint, &DenseLoad::mount(&library), std::ptr::null_mut())?;
                assert_eq!((loaded.bits, loaded.rotation), (key, 128), "{label}");
                let operands = [("payload", loaded.payload.buffer), ("suh", loaded.suh.buffer), ("svh", loaded.svh.buffer)];
                let bytes = operands.iter().map(|(_, buffer)| {
                    let mut bytes = vec![0; buffer.bytes];
                    device.run(|| library.copy_d2h_quiescent(&mut bytes, *buffer))?;
                    Ok(bytes)
                }).collect::<Result<Vec<_>>>()?;
                let projection = |a8: bool| -> Result<Projection<'_>> {
                    let k = super::key(&loaded);
                    let mut projection = Projection::load_geometry_bits(&programs, k.0, k.1, k.2, k.4, k.3, ROWS, TrellisDType::Bf16)?;
                    if a8 { projection.program.bind_a8(&programs)?; }
                    Ok(projection)
                };
                let projections = [false, true].into_iter().map(|a8| Ok((a8, projection(a8)?))).collect::<Result<Vec<_>>>()?;
                let k = super::key(&loaded);
                let mut layer = GlmfLayer::for_live_admission_test(GlmNextAttention::Kda, true, false, AttentionShare::Whole,
                    Default::default(), Default::default());
                layer.core.insert(NAME.into(), loaded);
                let weights = GlmfWeights { layers: vec![layer], norm: DeviceAllocation::from_allocation(Allocation::new(device, 256, TEST)?),
                    head: GlmfHead::Bf16(DeviceAllocation::from_allocation(Allocation::new(device, 256, TEST)?)) };
                let table = tempfile::NamedTempFile::new()?;
                table.as_file().set_len((cfg.hidden * 2) as u64)?;
                let (embedding, ()) = TokenEmbedding::load(&library, EmbedSource { path: table.path().to_owned(), offset: 0, vocab: 1,
                    hidden: cfg.hidden, snapshot: None, tensor_name: "embed".into() }, EmbedPlacement::Gpu, || Ok(()))?;
                let mut engine = GlmfEngine::new(&library, &programs, cfg.clone(), weights, Rc::new(Stream::new(device)?), 1024, ROWS, 1,
                    ROWS, UNIT_PAGES, 1, embedding, IndexCache::Keys, KdaState::F32, DECODE_ROWS, None, None, false, &execution,
                    StepExperts { local_fp8: false, spark: false, tp2: false })?;
                let plan = StepPlan { library: &library, programs: &programs, cfg: &cfg, scratch: GlmfScratchOptions::default(),
                    native: GlmfCoreScratch::default(), native_head: false, target_head: Default::default(), decode_rows: DECODE_ROWS, shared_records: 0,
                    shape: GlmfStepShape { lead: true, split: false, tp2_experts: false, local_experts: false, spark: false, partial_bytes: 2,
                        output_shard: false, table_pages: 1, table_pool_pages: 1 } };
                let mut w = plan.slots(0, ROWS, 1)?.pop().unwrap();
                let input = Allocation::new(device, ROWS * K * 2, TEST)?;
                let output = Allocation::new(device, ROWS * N * 2, TEST)?;
                let header = Allocation::new(device, 16, TEST)?;
                for (a8, projection) in projections {
                    let layout = ProjectionScratchLayout::for_exact_core(K, N, ROWS, projection.program.has_fused(),
                        Exl3Codebook::Fitq.native_name(key), cuteafd_loader_io::formats::exl3_storage::core_width(key))?
                        .with_a8(cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, K)?)?;
                    let retained = || Allocation::new(device, 256, TEST);
                    w.core = Some(Slot { scratch: Rc::new(Scratch { rows: ROWS, stages: BTreeMap::new(),
                        projection: Some(ProjectionLayout { rows: layout.rows, extents: layout.extents }.allocate(device, TEST)?) }),
                        retained: [retained()?, retained()?, retained()?], lane: 0 });
                    engine.core.clear();
                    engine.core.push(Some(Rank { projections: BTreeMap::from([(k, projection)]), scratch: [None, None],
                        bf16: cuteafd_ffi::draft_projection::DraftProjections::load(&programs, &[], ROWS)?,
                        add: library.bf16_f32_add()?, bf16_add: library.bf16_add()?, narrow: library.f32_bf16_narrow()? }));
                    let known = operands.iter().copied().chain([("input", input.buffer), ("output", output.buffer)]).collect::<Vec<_>>();
                    let launches = |rows: usize, cap: &str| -> Result<Vec<(char, Vec<&str>)>> {
                        fixture.record_program_launches(&library)?;
                        engine.core_linear(0, &w, &engine.weights.layers[0], NAME, input.buffer, output.buffer, rows, 0, cap)?;
                        Ok(fixture.program_launches(&library)?.into_iter().map(|l| (tags[l.index as usize], l.ptrs.iter().map(|&p|
                            known.iter().find(|(_, b)| b.ptr as usize == p).map_or("scratch", |(name, _)| *name)).collect())).collect())
                    };
                    let mut all = Vec::new();
                    for (rows, cap, expected) in [(1, "m64", decode), (3, "m64", decode), (ROWS, "m64", decode),
                        (ROWS, "m4096", if a8 { "AO" } else { decode })] {
                        let got = launches(rows, cap)?;
                        assert_eq!(got.iter().map(|l| l.0).collect::<String>(), expected, "{label} {rows} rows {cap}, INT8 {a8}");
                        for (name, _) in operands { assert_eq!(got.iter().filter(|l| l.1.contains(&name)).count(), 1, "{label}: {name}"); }
                        all.push(got);
                    }
                    if key == 8 {
                        let _live = engine.enter_live_rows(0, cuteafd_ffi::DecodeStepHeaderDeviceRef::from_buffer(header.buffer)?);
                        let got = launches(8, "m64")?;
                        assert_eq!(got.iter().map(|l| l.0).collect::<String>(), "L", "{label}");
                        all.push(got);
                    }
                    seen.push((rows, bytes.clone(), all));
                }
            }
            let (flat, stated) = seen.split_at(2);
            for (flat, stated) in flat.iter().zip(stated) {
                assert!(!flat.0 && stated.0 && flat.1 == stated.1, "K{key}: loaded bytes differ");
                assert_eq!(flat.2, stated.2, "K{key}");
            }
        }
        Ok(())
    }
}
