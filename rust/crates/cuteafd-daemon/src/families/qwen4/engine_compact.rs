//! The MC compact (K8/K6 trellis) core of a Qwen4 MoE engine (#610).
//!
//! A compact layer runs its keep-list projections through the shared dense trellis programs
//! and everything between them through the compact-core stage programs:
//!
//! - GDN: trellis `in_proj_qkv` and `in_proj_z` -> `qwen4moe_gdn_projected_{cap}` (the b|a
//!   projection, conv, recurrence and gated norm over BF16 `w_ba`) -> trellis `out_proj`
//!   into `delta`.
//! - Attention: trellis `q`/`k`/`v`/`index_qk` -> `qwen4moe_attn_pack` into the step scratch
//!   prefix `attn_post` reads; after the unchanged post, index and sparse reader,
//!   `qwen4moe_attn_gate` -> trellis `o_proj` into `delta`.
//! - Shared expert: trellis `gate`/`up` -> `qwen4moe_shared_act` (SwiGLU and the BF16 gate
//!   logit) -> trellis `down` -> `qwen4moe_shared_gate` into `shared`.
//! - LM head: the trellis head (F32 logits) in spans of its admitted rows.
//!
//! Each rank holds one [`Projection`] per `(K, N, codebook, bits)` of its layers, and a decode
//! and a prefill slot of projection scratch and named stage planes, each exactly the extents
//! `QwenMoe` admitted (checked before allocation). Every projection is whole (side 1).
//! FITQ_PREFILL=int8 binds each FITQ projection's fused A8 program, run by the prefill slot
//! only: the route depends on the phase, never on the row count. Compact views run exact-row
//! decode graphs; bucketed live graphs are not qualified for them.
use super::*;
use crate::shared::dense_trellis::{codebook, CoreHead, CoreWeights, Projection, ProjectionLayout, ProjectionScratch};
use cuteafd_ffi::{dense_trellis::TrellisDType, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader::families::qwen4::core_admission::{CoreCharges, CoreStageLayout};
use cuteafd_loader::formats::{exl3_storage::Exl3Codebook, trellis_core::ProjectionScratchLayout};
use std::collections::BTreeMap;

/// `(K, N, codebook, bits)` of a whole trellis projection.
type Key = (usize, usize, &'static str, usize);

fn key(w: &CoreWeights<'_>) -> Key {
    (w.shape[1], w.shape[0], codebook(w), w.bits)
}

fn row_count(rows: Scalar) -> Result<usize> {
    match rows {
        Scalar::I32(n) if n > 0 => Ok(n as usize),
        _ => anyhow::bail!("Qwen4 MoE compact core needs a positive I32 row count"),
    }
}

/// One phase's (decode `[0]`, prefill `[1]`) projection scratch and stage planes on a rank.
struct Slot<'a> {
    projection: ProjectionScratch<'a>,
    stages: BTreeMap<&'static str, Allocation<'a>>,
    rows: usize,
}

impl Slot<'_> {
    fn stage(&self, name: &str) -> Result<*mut c_void> {
        Ok(self.stages.get(name).with_context(|| format!("compact stage plane {name} not admitted"))?.buffer.ptr)
    }
}

struct Rank<'a> {
    projections: BTreeMap<Key, Projection<'a>>,
    slots: [Slot<'a>; 2],
}

pub(super) struct CompactCore<'a> {
    ranks: Vec<Rank<'a>>,
    /// The target's trellis LM head and its admitted row capacity.
    head: CoreHead<'a>,
    head_rows: usize,
    /// The external drafter's own scratch over the same head weights.
    draft_head: Option<CoreHead<'a>>,
}

impl<'a> Qwen4Engine<'a> {
    /// Binds the admitted compact core: loads `programs` (the dense trellis programs charged
    /// as each rank's pending code), then each rank's projections and exactly the admitted
    /// scratch and stage planes. A non-compact engine requires `charges` to be `None`.
    pub(crate) fn bind_compact_core(&mut self, charges: Option<CoreCharges>, programs: &[String],
        fitq_prefill: cuteafd_loader::plan::fitq_prefill::Policy) -> Result<()> {
        ensure!(self.compact.is_none(), "Qwen4 MoE compact core bound twice");
        let compact = self.weights.layers.iter().any(Qwen4Layer::compact);
        ensure!(compact == charges.is_some() && compact == matches!(self.weights.head, Qwen4Head::Trellis(_))
            && self.weights.layers.iter().all(|layer| layer.compact() == compact),
            "Qwen4 MoE compact weights, head and admission disagree");
        let Some(charges) = charges else { return Ok(()) };
        ensure!(charges.ranks.len() == self.gdn_banks.len(), "Qwen4 MoE compact admitted rank count");
        ensure!(charges.programs.iter().all(|name| programs.contains(name)),
            "Qwen4 MoE compact programs differ from the loaded-code charge");
        ensure!(!self.bucketed && self.weights.mtp.is_none(),
            "Qwen4 MoE compact views run exact-row decode graphs without native MTP");
        let mut ranks = Vec::with_capacity(self.gdn_banks.len());
        for rank in 0..self.gdn_banks.len() {
            let bank = &self.gdn_banks[rank];
            let (device, bank_programs) = (bank.device, bank.programs);
            let (loaded, _) = device.run(|| bank_programs.load_matching(|name| programs.iter().any(|n| n == name)))?;
            tracing::info!(rank, loaded, "Qwen4 MoE compact trellis programs loaded");
            let layers = self.weights.layers.iter().enumerate()
                .filter(|(index, _)| self.state_map.layers[*index].owner == rank).map(|(_, layer)| layer).collect::<Vec<_>>();
            ranks.push(device.run(|| self.compact_rank(rank, device, bank_programs, &layers, &charges, fitq_prefill))?);
        }
        let Qwen4Head::Trellis(weights) = &self.weights.head else { unreachable!("checked above") };
        let device = self.gdn_banks[0].device;
        let stream = self.gdn_banks[0].stream;
        let target = charges.ranks[0].target_head.as_ref().context("Qwen4 MoE trellis head scratch not admitted")?;
        let head = CoreHead::new(self.gdn_banks[0].programs, weights, target.rows, device, stream, target,
            Tag::workspace("qwen4moe/compact-target-head"))?;
        let draft_head = charges.draft_head.as_ref().map(|layout| CoreHead::new(self.gdn_banks[0].programs, weights,
            layout.rows, device, stream, layout, Tag::drafter_workspace("qwen4moe/compact-draft-head"))).transpose()?;
        self.compact = Some(CompactCore { ranks, head, head_rows: target.rows, draft_head });
        Ok(())
    }

    fn compact_rank(&self, rank: usize, device: Device<'a>, programs: &'a Programs<'a>, layers: &[&Qwen4Layer<'a>],
        charges: &CoreCharges, fitq_prefill: cuteafd_loader::plan::fitq_prefill::Policy) -> Result<Rank<'a>> {
        let admitted = &charges.ranks[rank];
        let body_rows = self.prefill_rows.max(self.decode_rows);
        let mut projections = BTreeMap::new();
        for weights in layers.iter().flat_map(|layer| layer.trellis_projections().map(|(_, w)| w)) {
            let k = key(weights);
            if projections.contains_key(&k) { continue; }
            let mut projection = Projection::load_geometry_bits(programs, k.0, k.1, 1, k.3, k.2, body_rows,
                TrellisDType::Bf16)?;
            if fitq_prefill.dense() && weights.codebook == Exl3Codebook::Fitq {
                projection.program.bind_a8(programs)
                    .with_context(|| format!("FITQ_PREFILL=int8 for {k:?}; FITQ_PREFILL=exact keeps A16 prefill"))?;
            }
            projections.insert(k, projection);
        }
        let mut admitted_body = admitted.body.iter().map(|w| (w.shape[1], w.shape[0], w.codebook.native_name(w.bits), w.bits))
            .collect::<Vec<_>>();
        admitted_body.sort_unstable();
        admitted_body.dedup();
        ensure!(admitted_body == projections.keys().copied().collect::<Vec<_>>(),
            "Qwen4 MoE rank {rank} compact projections differ from admission");
        let slot = |index: usize| -> Result<Slot<'a>> {
            let rows = if index == 0 { self.decode_rows } else { self.prefill_rows };
            let mut actual: Option<ProjectionScratchLayout> = None;
            for (&(k, n, book, bits), projection) in &projections {
                let program = &projection.program;
                // The prefill slot carries the bound A8 programs' scratch (decode never runs them).
                let next = match program.a8_scratch_bytes().filter(|_| index == 1) {
                    Some(bytes) => ProjectionScratchLayout::new_with_fused(k, n, rows, program.has_fused())?.with_a8(bytes)?,
                    None => ProjectionScratchLayout::for_exact_core(k, n, rows, program.has_fused(), book, bits)?,
                };
                match &mut actual { Some(actual) => actual.merge(&next)?, None => actual = Some(next) }
            }
            let projection = actual.context("Qwen4 MoE compact rank without projections")?;
            ensure!(projection == admitted.projections[index],
                "Qwen4 MoE rank {rank} loaded/admitted compact projection scratch differs");
            let stages = CoreStageLayout::new(&self.cfg, rows)?;
            ensure!(stages == admitted.stages[index], "Qwen4 MoE rank {rank} loaded/admitted compact stage planes differ");
            let phase = if index == 0 { "decode" } else { "prefill" };
            let projection = ProjectionLayout { rows: projection.rows, extents: projection.extents }
                .allocate(device, Tag::workspace("qwen4moe/compact-projection"))?;
            let stages = stages.extents.iter().map(|(&name, &bytes)| Ok((name,
                Allocation::new(device, bytes, Tag::workspace(if phase == "decode" { "qwen4moe/compact-decode-stages" }
                    else { "qwen4moe/compact-prefill-stages" }))?))).collect::<Result<_>>()?;
            Ok(Slot { projection, stages, rows })
        };
        Ok(Rank { slots: [slot(0)?, slot(1)?], projections })
    }

    fn compact_core(&self) -> Result<&CompactCore<'a>> {
        self.compact.as_ref().context("Qwen4 MoE compact core not bound")
    }

    /// The executing rank's projections and the workspace phase's slot.
    fn compact_slot(&self, w: &Workspace<'_>) -> Result<(&Rank<'a>, &Slot<'a>)> {
        let rank = self.compact_core()?.ranks.get(self.active_owner.get()).context("Qwen4 MoE compact rank")?;
        let slot = &rank.slots[usize::from(!w.decode)];
        ensure!(w.rows <= slot.rows, "Qwen4 MoE {}-row workspace exceeds its {}-row compact slot", w.rows, slot.rows);
        Ok((rank, slot))
    }

    fn buffer(&self, ptr: *mut c_void, bytes: usize) -> Buffer {
        Buffer { ptr, bytes, device_id: self.gdn_banks[self.active_owner.get()].device.id, flags: 0 }
    }

    /// `output = input @ W^T` through `layer`'s trellis projection `name` (BF16 rows).
    fn compact_linear(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, name: &str, input: *mut c_void,
        output: *mut c_void, rows: usize) -> Result<()> {
        ensure!(self.live_rows_ptr.get().is_null(), "Qwen4 MoE compact projections run exact-row graphs only");
        let weights = layer.trellis(name)?;
        let (rank, slot) = self.compact_slot(w)?;
        let projection = rank.projections.get(&key(weights)).with_context(|| format!("trellis {name} not bound"))?;
        let [n, k] = weights.shape;
        let (input, output) = (self.buffer(input, rows * k * 2), self.buffer(output, rows * n * 2));
        // FITQ A8 prefill: chosen by phase (the prefill slot), never by row count.
        if !w.decode && projection.has_a8() {
            projection.local_a8(rows, input, weights, &slot.projection, output, self.execution_stream())
        } else {
            projection.local(rows, input, weights, &slot.projection, output, self.execution_stream())
        }
    }

    /// One compact GDN layer; leaves its out-projection in `delta`.
    pub(super) fn compact_gdn(&self, w: &Workspace<'_>, index: usize, layer: &Qwen4Layer<'_>, rows: Scalar,
        cap: &str, spec: bool) -> Result<()> {
        let n = row_count(rows)?;
        let h = self.cfg.hidden;
        let (_, slot) = self.compact_slot(w)?;
        let (qkv, z, values) = (slot.stage("qkv")?, slot.stage("z")?, slot.stage("values")?);
        let x = w.live(&w.x, h * 2);
        self.compact_linear(w, layer, "qkv", x, qkv, n)?;
        self.compact_linear(w, layer, "z", x, z, n)?;
        let [conv, state, replay] = self.gdn_pools(index)?;
        let mut pointers = vec![("x", x), ("qkv", qkv), ("z", z), ("w_ba", layer.ptr("w_ba")?),
            ("conv_w", layer.ptr("conv_w")?), ("a_log", layer.ptr("a_log")?), ("dt_bias", layer.ptr("dt_bias")?),
            ("norm_w", layer.ptr("norm_w")?), ("conv_state", conv), ("state", state),
            ("slots", w.row_table(&w.slots, 4)), ("seq_first", w.first_table()), ("out", values)];
        let decode = Self::is_decode_cap(cap);
        if decode { pointers.push(("replay", replay)); }
        pointers.push(("scratch", w.scratch.buffer.ptr));
        let name = format!("{}gdn_projected_{cap}", prefix(self.cfg.architecture));
        if decode {
            self.run(&name, &pointers, &[rows, Scalar::I32(i32::from(spec))])?;
        } else {
            ensure!(!spec, "speculative steps take the decode programs");
            self.run(&name, &pointers, &[rows])?;
        }
        self.compact_linear(w, layer, "out", values, w.live(&w.delta, h * 2), n)
    }

    /// A compact attention layer's `q | k | v | index_qk` rows packed into the step scratch
    /// prefix, where `attn_post` reads the fused projection's output.
    pub(super) fn compact_attention_input(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, rows: Scalar) -> Result<()> {
        let n = row_count(rows)?;
        ensure!(w.scratch.buffer.bytes >= n * self.cfg.attn_in_width() * 2,
            "Qwen4 MoE step scratch below the packed attention projection");
        let (_, slot) = self.compact_slot(w)?;
        let x = w.live(&w.x, self.cfg.hidden * 2);
        let planes = [("q", slot.stage("qkv")?), ("k", slot.stage("k")?), ("v", slot.stage("v")?),
            ("index_qk", slot.stage("index_qk")?)];
        for (name, plane) in planes { self.compact_linear(w, layer, name, x, plane, n)?; }
        let mut pointers = planes.to_vec();
        pointers.push(("proj", w.scratch.buffer.ptr));
        self.run(&format!("{}attn_pack", prefix(self.cfg.architecture)), &pointers, &[rows])
    }

    /// The gated attention rows through the trellis `o_proj` into `delta`.
    pub(super) fn compact_attention_output(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, rows: Scalar) -> Result<()> {
        let n = row_count(rows)?;
        let (_, slot) = self.compact_slot(w)?;
        let values = slot.stage("values")?;
        self.run(&format!("{}attn_gate", prefix(self.cfg.architecture)), &[("attn", w.attn.buffer.ptr),
            ("gate", w.gate.buffer.ptr), ("out", values)], &[rows])?;
        self.compact_linear(w, layer, "o", values, w.live(&w.delta, self.cfg.hidden * 2), n)
    }

    /// The shared expert and its sigmoid gate into `shared`.
    pub(super) fn compact_shared(&self, w: &Workspace<'_>, layer: &Qwen4Layer<'_>, rows: Scalar) -> Result<()> {
        let n = row_count(rows)?;
        let h = self.cfg.hidden;
        let (_, slot) = self.compact_slot(w)?;
        let (gate, up, hidden) = (slot.stage("gate")?, slot.stage("up")?, slot.stage("hidden")?);
        let (down, logit) = (slot.stage("down")?, slot.stage("logit")?);
        let x = w.live(&w.x, h * 2);
        self.compact_linear(w, layer, "shared.gate", x, gate, n)?;
        self.compact_linear(w, layer, "shared.up", x, up, n)?;
        let namespace = prefix(self.cfg.architecture);
        self.run(&format!("{namespace}shared_act"), &[("x", x), ("gate", gate), ("up", up),
            ("w_gate", layer.ptr("shared.w_gate")?), ("hidden", hidden), ("logit", logit),
            ("scratch", w.scratch.buffer.ptr)], &[rows])?;
        self.compact_linear(w, layer, "shared.down", hidden, down, n)?;
        self.run(&format!("{namespace}shared_gate"), &[("logit", logit), ("down", down),
            ("out", w.live(&w.shared, h * 2))], &[rows])
    }

    /// F32 logits of `rows` head inputs at `x` through the trellis head, in spans of its
    /// admitted rows, into the workspace's logits rows from `w.logit_offset`.
    pub(super) fn compact_logits(&self, w: &Workspace<'_>, weights: &CoreWeights<'_>, x: *mut c_void, rows: usize)
        -> Result<()> {
        let core = self.compact_core()?;
        let (h, vocab) = (self.cfg.hidden, self.cfg.vocab_size);
        // The target head's own scratch is admitted for `head_rows` (the decode width; not prefill:
        // one F32 vocabulary row is ~1 MB), separate from the drafter's head scratch; the program
        // is validated for the widest of the two. Any row count runs as spans of at most that many.
        for span in compact_head_spans(rows, core.head_rows)? {
            let (first, n) = (span.start, span.len());
            let input = self.buffer(x.cast::<u8>().wrapping_add(first * h * 2).cast(), n * h * 2);
            let output = Self::region(&w.logits, (w.logit_offset.get() + first) * vocab * 4, n * vocab * 4);
            core.head.launch(weights, input, output, n, self.execution_stream())?;
        }
        Ok(())
    }

    /// The external drafter's view of the trellis head (its own admitted scratch).
    pub(crate) fn compact_draft_head(&self) -> Result<crate::shared::speculation::dflash::TargetHead<'_>> {
        let Qwen4Head::Trellis(weights) = &self.weights.head else { anyhow::bail!("Qwen4 MoE head is not trellis") };
        let head = self.compact_core()?.draft_head.as_ref().context("Qwen4 MoE trellis draft head scratch not admitted")?;
        Ok(head.target(weights))
    }
}

/// Contiguous spans covering `rows` logits rows, none wider than the admitted head capacity.
fn compact_head_spans(rows: usize, head_rows: usize) -> Result<impl Iterator<Item = std::ops::Range<usize>>> {
    crate::shared::probe::head_spans(rows, head_rows)
}

#[cfg(test)]
mod tests {
    #[test]
    fn trellis_head_spans_never_exceed_the_admitted_head_rows() {
        // Prefill logits (up to the 4096-row prefill capacity) and verify rows above the 64-row
        // decode head: every span fits the head's scratch, and the spans cover each row once.
        for (rows, cap) in [(1, 64), (64, 64), (65, 64), (127, 64), (4096, 64), (4096, 128), (3, 1)] {
            let spans: Vec<_> = super::compact_head_spans(rows, cap).unwrap().collect();
            assert!(spans.iter().all(|s| !s.is_empty() && s.len() <= cap), "{rows} rows, capacity {cap}");
            assert_eq!(spans.first().unwrap().start, 0);
            assert_eq!(spans.last().unwrap().end, rows);
            assert!(spans.windows(2).all(|p| p[0].end == p[1].start));
        }
        assert!(super::compact_head_spans(4, 0).is_err(), "a zero-row head capacity is refused");
        let source = include_str!("engine_compact.rs");
        let logits = source.split("fn compact_logits(").nth(1).unwrap().split("fn compact_draft_head(").next().unwrap();
        assert!(logits.contains("compact_head_spans(rows, core.head_rows)"),
            "trellis logits launch only spans bounded by the admitted head rows");
    }

    #[test]
    fn fitq_a8_is_prefill_phase_only_and_projections_run_exact_rows() {
        let source = include_str!("engine_compact.rs");
        let linear = source.split("fn compact_linear(").nth(1).unwrap().split("fn compact_gdn(").next().unwrap();
        assert!(linear.contains("if !w.decode && projection.has_a8()"), "A8 is chosen by the prefill phase");
        assert!(!linear.contains("rows <") && !linear.contains("rows >"), "the route never reads the row count");
        assert!(linear.contains("live_rows_ptr.get().is_null()"), "compact projections refuse live graphs");
        let rank = source.split("fn compact_rank(").nth(1).unwrap().split("fn compact_core(").next().unwrap();
        assert!(rank.contains("fitq_prefill.dense() && weights.codebook == Exl3Codebook::Fitq"));
        assert!(rank.contains("== admitted.projections[index]") && rank.contains("== admitted.stages[index]"),
            "every slot is the admitted extent before it allocates");
    }
}
