//! One coordinator rank's Muse Spark layer step on the device: the bound
//! programs, this rank's packed layer weights and K6 projections, the lane's
//! planes, the rotary table and the KV storage, launched in the order of
//! `block::forward_layer` on the rank's lane stream.
//!
//! Head-split TP2: attention runs on this rank's heads; o_proj's F32 core is
//! retained as F32 (`o_core`), exchanged with the peer ([`PeerExchange`]),
//! and the two cores are added in rank order in F32 (`o_reduced`) before the
//! one egress (the shared K-split rule); everything else is whole on each
//! rank. The routed experts go through [`SparkExperts`] on rank 0 (the Spark
//! link's device), which leaves the combined expert rows in `combined`; rank
//! 0 pushes them to rank 1, which projects straight from its receive slot.
//! Every exchange lands in the peer's round-robin receive slots
//! (`cuteafd_loader::families::muse_spark::tp2::RECEIVE_SLOTS`, proven by its
//! interleaving model).
use super::{core::CorePrograms, experts::SparkExperts, lane::LaneViews, programs, step::StepMetadata,
    weights::LayerWeights};
use cuteafd_loader::families::muse_spark::tp2::Channel;
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::{programs::{Program, Programs, Scalar}, CuteafdDeviceBuffer as Buffer};
use cuteafd_loader::families::muse_spark::{MuseAttention, MuseSparkConfig};
use crate::shared::bms_seal::{BmsPageSealer, PrefillSealer};
use std::{collections::BTreeMap, ffi::c_void};

/// One rank's end of the TP2 exchange (implemented over the shared
/// `PeerExchange`, one receive slot per [`Channel`] as the interleaving model in
/// `cuteafd_loader::families::muse_spark::tp2` proves): every call queues on
/// this rank's stream only, and the host enqueues both ranks in the same order.
pub(crate) trait PeerExchange {
    /// This rank's `local` to the peer's `channel` slot, then a wait for the
    /// peer's part of the same exchange; returns the received part's view.
    fn swap(&mut self, channel: Channel, local: Buffer) -> Result<Buffer>;
    /// Partial-sum swap: narrows `local_f32` once into `narrow_bf16`, sends
    /// `count * 2` BF16 bytes on the wire, waits, and returns the received BF16 view.
    fn swap_partial(&mut self, channel: Channel, local_f32: Buffer, narrow_bf16: Buffer, count: usize) -> Result<Buffer>;
    /// Rank-ordered F32 accumulation of BF16 `local` and `peer` into `sum_f32`
    /// followed by one RNE narrow into `output_bf16`.
    fn reduce_partial_narrow(&self, local: Buffer, peer: Buffer, sum_f32: Buffer, output_bf16: Buffer,
        count: usize) -> Result<()>;
    /// Bound BF16->F32 partial-sum kernel for K6 reduction before H128 egress.
    fn bf16_f32_add(&self) -> Result<&cuteafd_ffi::Bf16F32Add<'_>>;
    /// One-way push of `rows` rows of `row_bytes` (source pitch `pitch`) from
    /// `source` into the peer's `channel` slot, packed.
    fn send(&mut self, channel: Channel, source: Buffer, rows: usize, row_bytes: usize, pitch: usize) -> Result<()>;
    /// Wait for the peer's one-way push on `channel`; returns its packed view.
    fn receive(&mut self, channel: Channel, bytes: usize) -> Result<Buffer>;
}

/// The shared TP2 helper a rank's K6 post-egress narrowing launches.
pub(crate) struct Tp2Ops<'a> {
    pub narrow: cuteafd_ffi::F32Bf16Narrow<'a>,
}

/// A rank's view of one layer's KV storage.
#[derive(Debug, Clone, Copy)]
pub(crate) enum LayerKv {
    /// Full (NoPE): the layer's paged K|V records, and its open-page operands when the pages
    /// are BMS.
    Paged { cache: Buffer, bms: Option<BmsLayer> },
    /// Sliding: every sequence's ring of this layer.
    Ring { ring: Buffer },
}

/// A BMS full layer's open-page operands on one rank (RFC #402 C4).
#[derive(Debug, Clone, Copy)]
pub(crate) struct BmsLayer {
    /// Its index among the full (BMS) layers: its staging layer and its seal planes.
    pub index: usize,
    /// Its open-page staging from request slot 0 on.
    pub staging: Buffer,
    /// The launch's packed BF16 BMS rows, which the prefill seals read a whole page from.
    pub rows: Buffer,
    /// The staging's geometry (the writer's strides, [`crate::shared::bms_kernels::writer_scalars`]).
    pub layout: cuteafd_core::BmsStaging,
}

/// The attention route a step's rows read through: a prefill unit's `prefill` program, every
/// decode and verify step's `decode` program at any width. BMS pages need it (spec == decode:
/// a verify row must read the raw-decode realization a plain decode row reads).
pub(crate) const fn attention_route(prefill: bool) -> &'static str { if prefill { "prefill" } else { "decode" } }

/// One full layer's attention between its BMS prefill seals (RFC #402 C4), on the rank's
/// stream: the pages its unit completes below the call's last page before it, the call's final
/// page after it. `seals`: the unit's seals, the rank's sealer and the layer's BMS index.
pub(crate) fn sealed_attention(seals: Option<(&PrefillSealer, &dyn BmsPageSealer, usize)>,
    attention: impl FnOnce() -> Result<()>) -> Result<()> {
    if let Some((seals, sealer, layer)) = seals { seals.before_attention(sealer, layer)?; }
    attention()?;
    if let Some((seals, sealer, layer)) = seals { seals.after_attention(sealer, layer)?; }
    Ok(())
}

/// [`RankPrograms::probe`] over spec lookups (`exact`, `live` for an optional twin).
/// BMS writers and readers have no twins and `bind_with_formats` never looks one up:
/// neither does this, so a BMS launch never fails over a twin's spec (#693 R1).
fn probe_specs<'s>(exact: impl Fn(&str) -> Result<&'s cuteafd_ffi::programs::ProgramSpec>,
    live: impl Fn(&str) -> Result<Option<&'s cuteafd_ffi::programs::ProgramSpec>>, ranks: usize,
    full: cuteafd_core::GqaRowServingLayout, sliding: cuteafd_core::GqaRowServingLayout, max_rows: usize)
    -> Result<super::live_rows::Probe> {
    let prefix = programs::prefix(ranks)?;
    let mut probe = super::live_rows::Probe::default();
    for name in programs::SECTION_STEMS.iter().filter_map(|stem| programs::name_for_formats(prefix, stem, full, sliding)) {
        let spec = exact(&name)?;
        probe.program_edges.extend(super::live_rows::program_edges(&spec.geometry, max_rows));
        let live_name = cuteafd_ffi::live_program_name(&name);
        let twin = if full.bms_layout().is_some() { None } else { live(&live_name)? };
        match twin {
            Some(twin) => cuteafd_ffi::validate_live_twin(spec, twin, &[])?,
            None => probe.missing.push(live_name),
        }
    }
    Ok(probe)
}

/// Bound programs of one rank, by stem (`muse_` or `muse2_` resolved).
pub(crate) struct RankPrograms<'a> {
    bound: BTreeMap<String, Program<'a>>,
    /// Zero-waste `{name}_live` twins of the section programs (#649), when exported.
    live: BTreeMap<String, Program<'a>>,
    prefix: &'static str,
    full_format: cuteafd_core::GqaRowServingLayout,
    sliding_format: cuteafd_core::GqaRowServingLayout,
    exact_cap: usize,
    full_decode_splits: programs::AttentionSplitContract,
    swa_decode_splits: programs::AttentionSplitContract,
}

impl<'a> RankPrograms<'a> {
    pub(crate) fn bind(programs: &'a Programs<'a>, ranks: usize,
        format: cuteafd_core::GqaRowKvLayout) -> Result<Self> {
        Self::bind_with_formats(programs, ranks, format.into(), format.into())
    }

    pub(crate) fn bind_with_formats(programs: &'a Programs<'a>, ranks: usize,
        full: cuteafd_core::GqaRowServingLayout, sliding: cuteafd_core::GqaRowServingLayout) -> Result<Self> {
        use crate::shared::prefill_packing::{coordinator_row_cap, ProgramRows};
        let inventory = programs::required_with_formats(ranks, full, sliding)?;
        let exact_cap = coordinator_row_cap(programs, inventory.iter().map(|(name, _)| {
            let role = if name.contains("attention_full_") || name.contains("attention_swa_") || name.contains("_swa_commit") {
                ProgramRows::SequenceLocal
            } else { ProgramRows::PackedRows };
            (name.as_str(), role)
        }), usize::MAX)?;
        let prefix = programs::prefix(ranks)?;
        let validate_split = |stem: &str| -> Result<programs::AttentionSplitContract> {
            let name = programs::name_for_formats(prefix, stem, full, sliding)
                .with_context(|| format!("unknown Muse attention stem {stem}"))?;
            programs::validate_attention_splits(&name, stem, &programs.spec(&name)?.geometry)
        };
        let full_decode_splits = validate_split("attention_full_decode")?;
        let swa_decode_splits = validate_split("attention_swa_decode")?;
        validate_split("attention_full_prefill")?;
        validate_split("attention_swa_prefill")?;
        let bound: BTreeMap<String, Program<'a>> = programs::bind_with_formats(programs, ranks, full, sliding)?.into_iter().collect();
        // BMS writers and readers have no twins (`live_rows::ineligible`): bind none for them.
        let mut live = BTreeMap::new();
        if full.bms_layout().is_none() {
            for stem in programs::SECTION_STEMS {
                let name = programs::name_for_formats(prefix, stem, full, sliding)
                    .with_context(|| format!("unknown Muse section stem {stem}"))?;
                let exact = bound.get(&name).with_context(|| format!("Muse section program {name} not bound"))?;
                let live_name = cuteafd_ffi::live_program_name(&name);
                if let Some(spec) = programs.spec_optional(&live_name)? {
                    cuteafd_ffi::validate_live_twin(exact.spec(), spec, &[])?;
                    let mut pointers = exact.spec().pointers.iter().map(String::as_str).collect::<Vec<_>>();
                    pointers.push(cuteafd_ffi::LIVE_ROWS_POINTER);
                    live.insert(name, programs.program(&live_name, &pointers)?);
                }
            }
        }
        Ok(Self { bound, live, prefix, full_format: full, sliding_format: sliding, exact_cap, full_decode_splits,
            swa_decode_splits })
    }

    /// Admission's view of [`Self::missing_live`] and [`Self::route_edges`], read from the
    /// package specs before anything binds (#693): the section twins a bucketed decode
    /// lacks and the route edges below `max_rows` the section programs declare. A twin
    /// spec that `bind_with_formats` would refuse fails here too.
    pub(crate) fn probe(programs: &Programs<'_>, ranks: usize, full: cuteafd_core::GqaRowServingLayout,
        sliding: cuteafd_core::GqaRowServingLayout, max_rows: usize) -> Result<super::live_rows::Probe> {
        probe_specs(|name| programs.spec(name), |name| programs.spec_optional(name), ranks, full, sliding, max_rows)
    }

    /// The full-layer KV serving format these programs were bound for.
    pub(crate) fn full_format(&self) -> cuteafd_core::GqaRowServingLayout { self.full_format }

    /// The section twins a bucketed decode needs and the package lacks.
    pub(crate) fn missing_live(&self) -> Vec<String> {
        programs::SECTION_STEMS.iter().filter_map(|stem|
            programs::name_for_formats(self.prefix, stem, self.full_format, self.sliding_format))
            .filter(|name| !self.live.contains_key(name)).map(|name| cuteafd_ffi::live_program_name(&name)).collect()
    }

    /// Route edges below `max_rows` the section programs declare (`live_rows::program_edges`).
    pub(crate) fn route_edges(&self, max_rows: usize) -> Vec<usize> {
        let mut edges = programs::SECTION_STEMS.iter().filter_map(|stem|
            programs::name_for_formats(self.prefix, stem, self.full_format, self.sliding_format))
            .filter_map(|name| self.bound.get(&name))
            .flat_map(|program| super::live_rows::program_edges(&program.spec().geometry, max_rows)).collect::<Vec<_>>();
        edges.sort_unstable();
        edges.dedup();
        edges
    }

    pub(crate) fn packed_cap(&self) -> usize { self.exact_cap }
    pub(crate) fn full_decode_splits(&self) -> programs::AttentionSplitContract { self.full_decode_splits }
    pub(crate) fn swa_decode_splits(&self) -> programs::AttentionSplitContract { self.swa_decode_splits }

    /// A geometry-free (`muse_`) or per-heads (`muse_`/`muse2_`) program.
    fn get(&self, stem: &str) -> Result<&Program<'a>> {
        let name = programs::name_for_formats(self.prefix, stem, self.full_format, self.sliding_format)
            .with_context(|| format!("unknown Muse program stem {stem}"))?;
        self.bound.get(&name).with_context(|| format!("Muse program {name} not bound"))
    }

    /// Launches `stem`'s program; inside a bucketed section (`live_rows::current`
    /// non-null) its `{name}_live` twin with the live header appended, never the
    /// exact program.
    ///
    /// # Safety
    /// Every buffer is a live device allocation of the documented extent on the
    /// current device, retained until `stream` reaches the launch; a live header
    /// outlives every replay of the capture that records it.
    pub(crate) unsafe fn launch(&self, stem: &str, buffers: &[Buffer], scalars: &[Scalar], stream: *mut c_void) -> Result<()> {
        let mut pointers: Vec<*mut c_void> = buffers.iter().map(|b| b.ptr).collect();
        let live_rows = super::live_rows::current();
        if live_rows.is_null() {
            // SAFETY: forwarded from the caller; counts and scalar kinds are checked by `launch`.
            return unsafe { self.get(stem)?.launch(&pointers, scalars, stream) };
        }
        let name = programs::name_for_formats(self.prefix, stem, self.full_format, self.sliding_format)
            .with_context(|| format!("unknown Muse program stem {stem}"))?;
        let program = self.live.get(&name).with_context(|| format!(
            "bucketed Muse section requires {} (refusing exact-row fallback)", cuteafd_ffi::live_program_name(&name)))?;
        pointers.push(live_rows.cast_mut().cast());
        // SAFETY: as above, plus the trailing live header outlives every replay.
        unsafe { program.launch(&pointers, scalars, stream) }
    }
}

/// One rank's device state for the layer chain.
#[derive(Clone, Copy)]
pub(crate) struct RankDevice<'a, 'w> {
    pub library: &'a cuteafd_ffi::NativeLibrary,
    pub cfg: &'w MuseSparkConfig,
    pub programs: &'w RankPrograms<'a>,
    pub core: &'w CorePrograms<'a>,
    pub layers: &'w [LayerWeights<'a>],
    pub lane: &'w LaneViews,
    /// Dedicated per-rank attention split-K scratch sized by `decode_rows`.
    pub attention_scratch: Buffer,
    /// The shared half-width rotary table (cos, sin) [positions, 32].
    pub rope: (Buffer, Buffer),
    pub kv: &'w [LayerKv],
    pub ranks: usize,
    /// This GPU's rank (0 holds the Spark link under TP2) and the TP2 helpers.
    pub rank: usize,
    pub tp2: Option<&'w Tp2Ops<'a>>,
    /// The wire quantizer's device-sized grid (cached at startup).
    pub wire_grid: crate::shared::launch_grid::Fp8QuantizeGrid,
    pub stream: *mut c_void,
    pub graphs: Option<&'w super::graphs::Graphs<'a>>,
    /// This rank's BMS page seal (a BMS full format only).
    pub sealer: Option<&'w dyn BmsPageSealer>,
}

/// One step's device metadata planes (copied from [`StepMetadata`] before the layers).
#[derive(Debug, Clone)]
pub(crate) struct StepPlanes {
    pub rows: usize,
    pub positions: Buffer,
    pub ring_slots: Buffer,
    pub seq_first: Buffer,
    /// Full layers' record slots (`page_slots`) and SWA records' (`step_slots`).
    pub page_slots: Buffer,
    pub step_slots: Buffer,
    pub page_table: Buffer,
    pub table_stride: usize,
    /// Prefill (one sequence, shared table row) or decode/verify.
    pub prefill: bool,
    /// The step's requests and kind (each Spark wave's reply regions).
    pub wave: super::experts::WaveStep,
    pub trace: Option<crate::shared::activation_trace::RowTrace>,
    pub segments: Vec<(std::ops::Range<usize>, Vec<i32>)>,
    /// BMS full pages: each row's open-page staging slot (`-1`: not staged).
    pub staging_slots: Option<Buffer>,
    /// A BMS prefill unit's page seals, around each full layer's attention.
    pub seals: Option<PrefillSealer>,
    /// Rows every metadata plane (the page table included) holds: the decode
    /// bank's admitted decode width, a prefill unit's own rows.
    pub capacity: usize,
}

impl StepPlanes {
    /// These planes at `rows >= self.rows` (a bucket rung): the same addresses with
    /// row extents widened inside the bank's admitted capacity. A bucketed section
    /// launches at the rung; its live twins read and write the live rows only.
    pub(crate) fn widened(&self, rows: usize) -> Result<std::borrow::Cow<'_, Self>> {
        if rows == self.rows { return Ok(std::borrow::Cow::Borrowed(self)); }
        ensure!(!self.prefill && rows > self.rows && rows <= self.capacity && self.segments.is_empty()
            && self.staging_slots.is_none() && self.trace.is_none(),
            "Muse step of {} rows cannot widen to {rows} (capacity {})", self.rows, self.capacity);
        let widen = |plane: Buffer, width: usize| Buffer { bytes: rows * width, ..plane };
        Ok(std::borrow::Cow::Owned(Self { rows, positions: widen(self.positions, 8), ring_slots: widen(self.ring_slots, 8),
            seq_first: widen(self.seq_first, 4), page_slots: widen(self.page_slots, 8), step_slots: widen(self.step_slots, 8),
            page_table: widen(self.page_table, self.table_stride * 4), table_stride: self.table_stride, prefill: false,
            wave: self.wave.clone(), trace: None, segments: Vec::new(), staging_slots: None, seals: None,
            capacity: self.capacity }))
    }

    pub(crate) fn check(&self, meta: &StepMetadata) -> Result<()> {
        ensure!(self.rows == meta.positions.len() && self.table_stride == meta.table_stride
            && self.positions.bytes >= self.rows * 8 && self.ring_slots.bytes >= self.rows * 8
            && self.seq_first.bytes >= self.rows * 4 && self.page_slots.bytes >= self.rows * 8
            && self.step_slots.bytes >= self.rows * 8 && self.page_table.bytes >= meta.page_table.len() * 4
            && self.staging_slots.is_none_or(|plane| plane.bytes >= self.rows * 4)
            && self.staging_slots.is_some() == meta.staging_slots.is_some(),
            "Muse step planes differ from the step metadata");
        Ok(())
    }
}

fn rows_i32(rows: usize) -> Result<Scalar> { Ok(Scalar::I32(i32::try_from(rows)?)) }

impl RankDevice<'_, '_> {
    /// One graph section of `layer` at `rows` live rows (`stride`: the attention
    /// table pitch), launched by `launch` at the rows it is given. A `bucketable`
    /// section of a bucketed rank captures and replays at the bucket rung with the
    /// rank's live header in scope (`live_rows`); every other section, and every
    /// step wider than the bucket width, keeps its exact-row key.
    fn section(&self, layer: usize, rows: usize, stride: usize, section: super::graphs::Section, bucketable: bool,
        mut launch: impl FnMut(usize) -> Result<()>) -> Result<()> {
        let Some(graphs) = self.graphs else { return launch(rows) };
        match graphs.bucket(rows).filter(|_| bucketable) {
            Some((rung, header)) => {
                let _live = super::live_rows::scope(Some(header));
                graphs.run(super::graphs::Key { layer, rows: rung, stride, section, bucketed: true }, self.stream,
                    || launch(rung))
            }
            None => graphs.run(super::graphs::Key { layer, rows, stride, section, bucketed: false }, self.stream,
                || launch(rows)),
        }
    }

    /// [`Self::section`] over a step's planes, widened to the rows it launches at.
    fn segment(&self, layer: usize, step: &StepPlanes, section: super::graphs::Section, bucketable: bool,
        mut launch: impl FnMut(&StepPlanes) -> Result<()>) -> Result<()> {
        if step.prefill || step.trace.is_some() || self.graphs.is_none() { return launch(step); }
        let stride = if section == super::graphs::Section::Attention { step.table_stride } else { 0 };
        self.section(layer, step.rows, stride, section, bucketable, |rows| launch(&*step.widened(rows)?))
    }

    /// Diagnostic readback at the producer, before another unit can reuse scratch.
    fn trace(&self, step: &StepPlanes, layer: usize, components: &[(&str, usize)]) -> Result<()> {
        let Some(trace) = &step.trace else { return Ok(()) };
        ensure!(self.ranks == 1, "Muse activation readback requires the single-RTX diagnostic layout");
        if self.rank != 0 || !trace.includes(layer) { return Ok(()) }
        // SAFETY: this rank owns the live stream; readbacks occur only after its producers drain.
        unsafe { self.library.cuda_stream_synchronize(self.stream)?; }
        for &(name, stride) in components {
            let row = trace.row(self.lane.rows(name, step.rows)?, stride)?;
            if name == "route_weights" {
                crate::shared::activation_trace::write_f32(self.library, &trace.directory, layer, name, row, self.stream)?;
            } else {
                crate::shared::activation_trace::write_device(self.library, &trace.directory, layer, name, row, self.stream)?;
            }
        }
        Ok(())
    }

    fn weights(&self, layer: usize) -> Result<&LayerWeights<'_>> {
        self.layers.get(layer).with_context(|| format!("Muse rank holds no layer {layer}"))
    }

    /// A projection that is K6 core or BF16, output BF16.
    fn project(&self, layer: usize, name: &str, rows: usize, input: Buffer, output: Buffer) -> Result<()> {
        let weights = self.weights(layer)?;
        if let Some(core) = weights.core(name) {
            return self.core.local(rows, input, core, output, self.stream);
        }
        if let Some(native) = weights.native(name) {
            return self.core.native(rows, input, native, output, self.stream);
        }
        // BF16 checkpoint projections (gate_proj): the exported BF16 projection.
        ensure!(name == "attn.gate", "Muse BF16 projection {name} has no program");
        // SAFETY: lane planes and resident weights are live and sized by admission.
        unsafe { self.programs.launch("gate_proj", &[input, weights.buffer(name)?, output],
            &[rows_i32(rows)?], self.stream) }
    }

    /// `norm` over `x` into `out` (weightless norms take no weight).
    pub(crate) fn norm(&self, layer: usize, stem: &str, weight: Option<&str>, rows: usize, x: Buffer, out: Buffer)
        -> Result<()> {
        let mut buffers = vec![x];
        if let Some(name) = weight { buffers.push(self.weights(layer)?.buffer(name)?); }
        buffers.push(out);
        // SAFETY: as `project`.
        unsafe { self.programs.launch(stem, &buffers, &[rows_i32(rows)?], self.stream) }
    }

    /// Attention of one layer for the step's rows: q/k/v/gate projections,
    /// q/k norm (+RoPE on sliding) writing q and each row's K|V record, the
    /// attention route, the output gate and o_proj into `attended`.
    pub(crate) fn attention(&self, layer: usize, step: &StepPlanes, peer: Option<&mut (dyn PeerExchange + '_)>)
        -> Result<()> {
        if self.ranks == 1 {
            return self.segment(layer, step, super::graphs::Section::Attention, true, |step| {
                self.attention_prefix(layer, step)?;
                self.project(layer, "attn.o", step.rows, self.lane.rows("gated", step.rows)?,
                    self.lane.rows("attended", step.rows)?)
            });
        }
        self.attention_prepare(layer, step)?;
        self.attention_exchange(layer, step.rows, peer.context("Muse TP2 o_proj needs the peer exchange")?)
    }

    pub(crate) fn attention_prepare(&self, layer: usize, step: &StepPlanes) -> Result<()> {
        self.segment(layer, step, super::graphs::Section::Attention, true, |step| self.attention_prefix(layer, step))
    }

    pub(crate) fn attention_exchange(&self, layer: usize, rows: usize, peer: &mut dyn PeerExchange) -> Result<()> {
        let gated = self.lane.rows("gated", rows)?;
        let attended = self.lane.rows("attended", rows)?;
        let weights = self.weights(layer)?;
        match (self.ranks, weights.core("attn.o")) {
            (1, Some(core)) => self.core.local(rows, gated, core, attended, self.stream),
            (2, Some(core)) => self.k_split(Channel::Attention, rows, gated, core, attended, peer),
            (1, None) => self.project(layer, "attn.o", rows, gated, attended),
            (2, None) => self.native_k_split(Channel::Attention, rows, gated,
                weights.native("attn.o").context("Muse TP2 o_proj owner absent")?, attended, peer),
            _ => anyhow::bail!("Muse attention needs one or two coordinator ranks"),
        }
    }

    fn attention_prefix(&self, layer: usize, step: &StepPlanes) -> Result<()> {
        let rows = step.rows;
        let lane = self.lane;
        let normed = lane.rows("normed", rows)?;
        self.norm(layer, "input_norm", Some("norm.input"), rows, lane.rows("hidden", rows)?, normed)?;
        // v lands in the `attention` plane ([rows, H_q, 64] >= [rows, H_kv, 64]): qk_norm copies it
        // into the record before the attention overwrites the plane with its output (same stream).
        for (name, plane) in [("attn.q", "q_raw"), ("attn.k", "k_raw"), ("attn.v", "attention"), ("attn.gate", "gate")] {
            self.project(layer, name, rows, normed, lane.rows(plane, rows)?)?;
        }
        let v = lane.rows("attention", rows)?;
        let full = self.cfg.attention[layer] == MuseAttention::Full;
        let (kv_dst, slots, bms) = match (self.kv.get(layer).context("Muse layer KV absent")?, full) {
            (LayerKv::Paged { cache, bms }, true) => (*cache, step.page_slots, *bms),
            (LayerKv::Ring { .. }, false) => (lane.rows("kv_step", rows)?, step.step_slots, None),
            _ => anyhow::bail!("Muse layer {layer} KV kind differs from its attention"),
        };
        let q = lane.rows("q", rows)?;
        let qk = if full { "qk_norm_nope_full" } else { "qk_norm_rope_swa" };
        let mut writer = vec![lane.rows("q_raw", rows)?, lane.rows("k_raw", rows)?, v, step.positions,
            self.rope.0, self.rope.1, slots, q, kv_dst];
        // A BMS writer also stages each row into its request's open page and leaves the launch's
        // BF16 rows for the prefill seals (`bms_kernels::WRITER_POINTERS`).
        if let Some(bms) = bms {
            writer.extend([bms.staging, step.staging_slots.context("Muse BMS step without staging slots")?, bms.rows]);
        }
        let mut scalars = vec![rows_i32(rows)?];
        if let Some(bms) = bms { scalars.extend(crate::shared::bms_kernels::writer_scalars(bms.layout, step.prefill)?); }
        // SAFETY: as `project`; record writes precede the attention on this stream.
        unsafe { self.programs.launch(qk, &writer, &scalars, self.stream)?; }
        // Decode has no seal-list consumer; every BMS prefill must use the
        // prepared scope, never silently fall back to a missing/legacy owner.
        if bms.is_some() && step.prefill {
            ensure!(step.seals.is_some() && self.sealer.is_some(), "Muse BMS prefill lacks prepared seals");
        }
        let seals = match (bms, &step.seals) {
            (Some(bms), Some(seals)) => Some((seals, self.sealer.context("Muse BMS prefill without its rank's sealer")?,
                bms.index)),
            _ => None,
        };
        sealed_attention(seals, || self.attention_routes(layer, step, full, q))
    }

    /// The attention route of every member of the step, then the output gate.
    fn attention_routes(&self, layer: usize, step: &StepPlanes, full: bool, q: Buffer) -> Result<()> {
        let rows = step.rows;
        let lane = self.lane;
        let out = lane.rows("attention", rows)?;
        let scratch = self.attention_scratch;
        let route = attention_route(step.prefill);
        let full_splits = self.programs.full_decode_splits();
        let swa_splits = self.programs.swa_decode_splits();
        let segments = if step.segments.is_empty() { vec![(0..rows, Vec::new())] } else { step.segments.clone() };
        for (range, table) in &segments {
            let required_scratch = if step.prefill {
                1024
            } else {
                let splits = if full { full_splits.max_splits } else { swa_splits.max_splits };
                cuteafd_loader::families::muse_spark::lane::attention_scratch_bytes(
                    self.cfg.heads / self.ranks, range.len(), splits)?
            };
            ensure!(!scratch.ptr.is_null() && scratch.bytes >= required_scratch,
                "Muse attention scratch {} B below required {} B ({route}, rows={})",
                scratch.bytes, required_scratch, range.len());
            let slice = |buffer: Buffer, stride: usize| Buffer {
                ptr: buffer.ptr.cast::<u8>().wrapping_add(range.start * stride).cast(),
                bytes: range.len() * stride, ..buffer };
            let q = slice(q, q.bytes / rows);
            let out = slice(out, out.bytes / rows);
            let positions = slice(step.positions, 8);
            let ring_slots = slice(step.ring_slots, 8);
            let seq_first = slice(step.seq_first, 4);
            // SAFETY: ordered H2D owns pinned staging and fences its prior copy
            // before reuse; table is copied, not borrowed by the async transfer.
            unsafe {
                if !table.is_empty() && full {
                    self.library.copy_h2d_ordered(step.page_table, super::engine::bytes_of(table), self.stream)?;
                }
                match self.kv[layer] {
                    LayerKv::Paged { cache, .. } => {
                        let mut scalars = vec![rows_i32(range.len())?, Scalar::I32(i32::try_from(step.table_stride)?)];
                        // Pass exact compiled grid depth (`max_splits`) so captured graphs and eager
                        // decode launches never launch shallower than any row's split count (which writes NaN).
                        if !step.prefill { scalars.push(Scalar::I32(i32::try_from(full_splits.max_splits)?)); }
                        self.programs.launch(&format!("attention_full_{route}"), &[q, cache, positions,
                            step.page_table, out, scratch], &scalars, self.stream)?;
                    }
                    LayerKv::Ring { ring } => {
                        let records = lane.rows("kv_step", rows)?;
                        let kv_step = slice(records, records.bytes / rows);
                        self.programs.launch(&format!("attention_swa_{route}"), &[q, kv_step, ring, positions,
                            ring_slots, seq_first, out, scratch], &[rows_i32(range.len())?], self.stream)?;
                        self.programs.launch("swa_commit", &[kv_step, ring, ring_slots, seq_first],
                            &[rows_i32(range.len())?], self.stream)?;
                    }
                }
            }
        }
        // SAFETY: member writes precede the packed rowwise gate on this stream.
        unsafe {
            self.programs.launch("attention_output", &[out, lane.rows("gate", rows)?, lane.rows("gated", rows)?],
                &[rows_i32(rows)?], self.stream)?;
        }
        Ok(())
    }

    /// `out = bf16(alpha * residual + beta * x)` with the layer's site gate.
    pub(crate) fn residual_gate(&self, layer: usize, site: &str, rows: usize, residual: Buffer, x: Buffer, out: Buffer)
        -> Result<()> {
        let weights = self.weights(layer)?;
        let (alpha, beta) = (weights.buffer(&format!("gate.{site}.alpha"))?, weights.buffer(&format!("gate.{site}.beta"))?);
        // SAFETY: as `project`.
        unsafe { self.programs.launch("residual_gate", &[residual, x, alpha, beta, out], &[rows_i32(rows)?], self.stream) }
    }

    /// The K-split rule on a TP2 pair: each rank narrows its F32 core once into
    /// `output`, swaps BF16 partials on `channel`, accumulates in rank order in
    /// F32 (`o_reduced`), applies the one H128/svh egress into `o_core`, and
    /// narrows once into `output`. Identical bits on both ranks across all phases.
    fn k_split(&self, channel: Channel, rows: usize, input: Buffer, core: &crate::shared::dense_trellis::CoreWeights<'_>,
        output: Buffer, peer: &mut dyn PeerExchange) -> Result<()> {
        let ops = self.tp2.context("Muse TP2 needs the shared narrow helper")?;
        let accumulator = self.core.core(rows, input, core, self.stream)?;
        let local = self.lane.rows("o_core", rows)?;
        let count = rows.checked_mul(self.cfg.hidden).context("Muse K-split reduction extent")?;
        // `output` is dead until the post-egress narrow writes it; reuse as the BF16 wire buffer.
        let received = peer.swap_partial(channel, accumulator, output, count)?;
        let (rank0, rank1) = if self.rank == 0 { (output, received) } else { (received, output) };
        self.core.reduced(peer.bf16_f32_add()?, rows, rank0, rank1,
            self.lane.rows("o_reduced", rows)?, core, local, self.stream)?;
        crate::shared::dense_trellis::retain_partial(&ops.narrow, local, output, count, self.stream)
    }

    fn native_k_split(&self, channel: Channel, rows: usize, input: Buffer, weight: &super::weights::NativeWeights<'_>,
        output: Buffer, peer: &mut dyn PeerExchange) -> Result<()> {
        use cuteafd_loader::formats::trellis_core::CoreSplit;
        ensure!(weight.layout.ranks == 2 && weight.layout.rank == self.rank
            && weight.layout.split == CoreSplit::Input && weight.layout.shape[0] == self.cfg.hidden,
            "Muse native TP2 projection differs from admitted input split");
        let local = self.lane.rows("o_core", rows)?;
        self.core.native(rows, input, weight, local, self.stream)?;
        let reduced = self.lane.rows("o_reduced", rows)?;
        let count = rows.checked_mul(self.cfg.hidden).context("Muse native TP2 reduction extent")?;
        let received = peer.swap_partial(channel, local, output, count)?;
        peer.reduce_partial_narrow(output, received, reduced, output, count)
    }

    /// `rows` rows of `width` bytes from `source` (pitch `source_pitch`) into
    /// `destination` (pitch `destination_pitch`), on this stream.
    fn copy_rows(&self, destination: Buffer, destination_pitch: usize, source: Buffer, source_pitch: usize,
        width: usize, rows: usize) -> Result<()> {
        // SAFETY: lane planes and receive slots are live allocations of this device,
        // ordered on this stream (a received slot behind its wait).
        unsafe { self.library.copy_d2d_2d_async(destination, destination_pitch, source, source_pitch, width, rows,
            self.stream) }
    }

    fn attention_residual(&self, layer: usize, rows: usize) -> Result<()> {
        let lane = self.lane;
        let normed = lane.rows("normed", rows)?;
        self.norm(layer, "post_attn_norm", None, rows, lane.rows("attended", rows)?, normed)?;
        self.residual_gate(layer, "attention", rows, lane.rows("hidden", rows)?, normed,
            lane.rows("residual", rows)?)?;
        self.norm(layer, "pre_ffn_norm", Some("norm.pre_ffn"), rows, lane.rows("residual", rows)?, normed)
    }

    /// The MoE frontend: FP32 router + selection on the pre-feedforward-normed
    /// rows, and pre_expert_proj + its centered norm into `expert_input`.
    pub(crate) fn moe_frontend(&self, layer: usize, rows: usize) -> Result<()> {
        let lane = self.lane;
        let weights = self.weights(layer)?;
        let normed = lane.rows("normed", rows)?;
        let logits = lane.rows("router_logits", rows)?;
        // SAFETY: as `project`.
        unsafe {
            self.programs.launch("router", &[normed, weights.buffer("moe.router")?, logits], &[rows_i32(rows)?], self.stream)?;
            self.programs.launch("route_select", &[logits, weights.buffer("moe.bias")?, lane.rows("route_ids", rows)?,
                lane.rows("route_weights", rows)?], &[rows_i32(rows)?], self.stream)?;
        }
        // pre_expert_proj into `combined` (E wide, free until this layer's experts land), then its
        // centered norm into `expert_input`, the plane the Spark path quantizes for the wire.
        let staged = lane.rows("combined", rows)?;
        self.project(layer, "moe.pre_expert", rows, normed, staged)?;
        self.norm(layer, "pre_expert_norm", Some("moe.pre_expert_norm"), rows, staged, lane.rows("expert_input", rows)?)
    }

    /// TP2 Spark layer frontend: the router on both ranks (whole, tiny); this
    /// rank's half of pre_expert_proj (output split over E) into `expert_half`;
    /// rank 1 pushes it to rank 0, which assembles the full row in `combined`
    /// (its half left, rank 1's right) and runs the centered norm (full rows) into
    /// `expert_input`. Only rank 0 holds the Spark link.
    fn moe_frontend_split(&self, layer: usize, rows: usize, peer: &mut dyn PeerExchange) -> Result<()> {
        self.moe_frontend_halves(layer, rows, peer, false)
    }

    /// The split frontend; `both`: an onboarded layer, whose experts run on both
    /// GPUs, so the halves are swapped and both assemble the full expert input.
    fn moe_frontend_halves(&self, layer: usize, rows: usize, peer: &mut dyn PeerExchange, both: bool) -> Result<()> {
        self.frontend_prepare(layer, rows)?;
        self.frontend_exchange(layer, rows, peer, both)
    }

    pub(crate) fn frontend_prepare(&self, layer: usize, rows: usize) -> Result<()> {
        let lane = self.lane;
        self.section(layer, rows, 0, super::graphs::Section::Frontend, true, |rows| {
            if self.graphs.is_some() { self.attention_residual(layer, rows)?; }
            let weights = self.weights(layer)?;
            let normed = lane.rows("normed", rows)?;
            let logits = lane.rows("router_logits", rows)?;
            // SAFETY: resident weights and lane operands are retained by the rank.
            unsafe {
                self.programs.launch("router", &[normed, weights.buffer("moe.router")?, logits], &[rows_i32(rows)?], self.stream)?;
                self.programs.launch("route_select", &[logits, weights.buffer("moe.bias")?, lane.rows("route_ids", rows)?,
                    lane.rows("route_weights", rows)?], &[rows_i32(rows)?], self.stream)?;
            }
            self.project(layer, "moe.pre_expert", rows, normed, lane.rows("expert_half", rows)?)
        })
    }

    pub(crate) fn frontend_exchange(&self, layer: usize, rows: usize, peer: &mut dyn PeerExchange, both: bool) -> Result<()> {
        let lane = self.lane;
        let half = lane.rows("expert_half", rows)?;
        let half_bytes = self.cfg.expert_hidden;
        let received = if both { peer.swap(Channel::ExpertInput, half)? } else {
            if self.rank == 1 { return peer.send(Channel::ExpertInput, half, rows, half_bytes, half_bytes); }
            peer.receive(Channel::ExpertInput, rows * half_bytes)?
        };
        // Rank order: rank 0's half is the left columns on both GPUs.
        let (left, right_half) = if self.rank == 0 { (half, received) } else { (received, half) };
        let staged = lane.rows("combined", rows)?;
        let full = 2 * half_bytes;
        self.copy_rows(staged, full, left, half_bytes, half_bytes, rows)?;
        let right = Buffer { ptr: staged.ptr.cast::<u8>().wrapping_add(half_bytes).cast(), ..staged };
        self.copy_rows(right, full, right_half, half_bytes, half_bytes, rows)?;
        self.norm(layer, "pre_expert_norm", Some("moe.pre_expert_norm"), rows, staged, lane.rows("expert_input", rows)?)
    }

    /// The expert-width rows onto the shared FP8 K32 Spark wire (`expert_wire`,
    /// 4224-byte rows: values then the UE8M0 scales), read by `SparkExperts::send`.
    pub(crate) fn expert_wire(&self, rows: usize) -> Result<()> {
        let wire = self.lane.rows("expert_wire", rows)?;
        let scales = Buffer { ptr: wire.ptr.cast::<u8>().wrapping_add(self.cfg.expert_hidden).cast(), ..wire };
        // SAFETY: as `project`; scale_mma is unused in wire mode (the exporter's contract).
        unsafe {
            self.programs.launch("expert_input_quant", &[self.lane.rows("expert_input", rows)?, wire, scales, wire],
                &[rows_i32(rows)?, Scalar::I32(i32::try_from(self.wire_grid.blocks(rows, self.cfg.expert_hidden))?)],
                self.stream)
        }
    }

    /// The MoE backend after the experts landed: post_expert_proj of `combined` into `moe`.
    pub(crate) fn moe_backend(&self, layer: usize, rows: usize) -> Result<()> {
        self.project(layer, "moe.post_expert", rows, self.lane.rows("combined", rows)?, self.lane.rows("moe", rows)?)
    }

    /// TP2 backend: post_expert_proj K-split over E. Rank 0 (which combined)
    /// pushes the right half of `combined` to rank 1 and packs its own left
    /// half into `expert_half`; each rank's half core is swapped and reduced in
    /// rank order into `moe` on both.
    fn moe_backend_split(&self, layer: usize, rows: usize, peer: &mut dyn PeerExchange) -> Result<()> {
        self.moe_backend_halves(layer, rows, peer, false)
    }

    /// The K-split backend; `both`: an onboarded layer, where both ranks
    /// combined the full rows, so each packs its own half locally (no
    /// `Combined` exchange).
    pub(crate) fn moe_backend_halves(&self, layer: usize, rows: usize, peer: &mut dyn PeerExchange, both: bool) -> Result<()> {
        let lane = self.lane;
        let half_bytes = self.cfg.expert_hidden;
        let full = 2 * half_bytes;
        let input = if both {
            let combined = lane.rows("combined", rows)?;
            let own = Buffer { ptr: combined.ptr.cast::<u8>().wrapping_add(self.rank * half_bytes).cast(), ..combined };
            let half = lane.rows("expert_half", rows)?;
            self.copy_rows(half, half_bytes, own, full, half_bytes, rows)?;
            half
        } else if self.rank == 0 {
            let combined = lane.rows("combined", rows)?;
            let right = Buffer { ptr: combined.ptr.cast::<u8>().wrapping_add(half_bytes).cast(), ..combined };
            peer.send(Channel::Combined, right, rows, half_bytes, full)?;
            let half = lane.rows("expert_half", rows)?;
            self.copy_rows(half, half_bytes, combined, full, half_bytes, rows)?;
            half
        } else {
            peer.receive(Channel::Combined, rows * half_bytes)?
        };
        let weights = self.weights(layer)?;
        let output = lane.rows("moe", rows)?;
        if let Some(core) = weights.core("moe.post_expert") {
            self.k_split(Channel::Moe, rows, input, core, output, peer)
        } else {
            self.native_k_split(Channel::Moe, rows, input,
                weights.native("moe.post_expert").context("Muse TP2 post_expert owner absent")?, output, peer)
        }
    }

    /// `muse_tp_combine_*` for one landed wave into `combined`: the layer's
    /// post_expert_norm and the step's routing weights over every holder's
    /// partials, read in place through the wave's `rank_regions` tables.
    /// `tables` is the fixed device copy of [`CombineTables::image`], written
    /// on this stream before the launch (graph-capturable: contents change,
    /// addresses do not). Empty regions are skipped (`combine_plan`).
    ///
    /// [`CombineTables::image`]: super::experts::CombineTables::image
    pub(crate) fn combine(&self, layer: usize, rows: usize, ranks: usize, tables: Buffer,
        layout: super::experts::CombineTables,
        plan: &cuteafd_loader::families::muse_spark::replies::ReplyPlan) -> Result<()> {
        ensure!((1..=super::experts::MAX_RANKS).contains(&ranks) && tables.bytes >= layout.bytes()
            && plan.rows() == rows, "Muse combine geometry");
        let norm = self.weights(layer)?.buffer("moe.post_expert_norm")?;
        let (weights, out) = (self.lane.rows("route_weights", rows)?, self.lane.rows("combined", rows)?);
        for (stem, table, map, region) in super::experts::combine_plan(layout, plan) {
            let at = |offset: usize, bytes: usize| Buffer { ptr: tables.ptr.cast::<u8>().wrapping_add(offset).cast(),
                bytes, ..tables };
            // SAFETY: as `project`; the tables were uploaded on this stream before
            // this launch and every rank region they name is a landed, unconsumed plane.
            unsafe {
                self.programs.launch(stem, &[at(table, ranks * 8), at(map, region * 4), weights, norm, out],
                    &[Scalar::I32(i32::try_from(ranks)?), rows_i32(region)?, rows_i32(rows)?], self.stream)?;
            }
        }
        Ok(())
    }

    /// One decoder layer, in `block::forward_layer` order, on `hidden` (in place):
    /// [`Self::layer_front`] then [`Self::layer_back`] around the Spark wave.
    /// `experts`: the Spark path on rank 0 (absent on rank 1 of a TP2 pair).
    pub(crate) fn layer(&self, layer: usize, step: &StepPlanes, mut experts: Option<&mut (dyn SparkExperts + '_)>,
        mut peer: Option<&mut (dyn PeerExchange + '_)>) -> Result<()> {
        let wave = self.layer_front(layer, step, experts.as_mut().map(|e| &mut **e as &mut dyn SparkExperts),
            peer.as_mut().map(|p| &mut **p as &mut dyn PeerExchange))?;
        self.layer_back(layer, step, wave, experts, peer)
    }

    /// The layer up to the Spark wave: input norm, attention, the gated
    /// attention residual (into `residual`), the pre-feedforward norm, the MoE
    /// frontend (split on a pair), the wire and the send (rank 0). Everything
    /// the back half reads is a span plane (`residual`, `hidden`, the routes,
    /// the wire) or written by the land: other units' hooks may run between.
    pub(crate) fn layer_front(&self, layer: usize, step: &StepPlanes, experts: Option<&mut (dyn SparkExperts + '_)>,
        mut peer: Option<&mut (dyn PeerExchange + '_)>) -> Result<Option<super::experts::Wave>> {
        if self.ranks == 1 && self.graphs.is_some() {
            let eager = Self { graphs: None, ..*self };
            self.segment(layer, step, super::graphs::Section::Attention, true, |step| {
                eager.attention(layer, step, None)?;
                eager.attention_residual(layer, step.rows)?;
                eager.moe_frontend(layer, step.rows)?;
                eager.expert_wire(step.rows)
            })?;
            return Ok(Some(experts.context("Muse single rank needs Spark experts")?
                .send(layer, &step.wave, self.wave_sources(step.rows)?)?));
        }
        let rows = step.rows;
        self.attention(layer, step, peer.as_mut().map(|p| &mut **p as &mut dyn PeerExchange))?;
        if self.ranks == 1 || self.graphs.is_none() { self.attention_residual(layer, rows)?; }
        self.trace(step, layer, &[("residual", self.cfg.hidden * 2)])?;
        match (self.ranks, self.rank, experts) {
            (1, 0, Some(experts)) => {
                self.segment(layer, step, super::graphs::Section::Frontend, true, |step| {
                    self.moe_frontend(layer, step.rows)?;
                    self.expert_wire(step.rows)
                })?;
                self.trace(step, layer, &[("route_ids", self.cfg.topk * 4), ("route_weights", self.cfg.topk * 4)])?;
                Ok(Some(experts.send(layer, &step.wave, self.wave_sources(rows)?)?))
            }
            (2, rank, experts) if (rank == 0) == experts.is_some() => {
                self.moe_frontend_split(layer, rows, peer.context("Muse TP2 needs the peer exchange")?)?;
                match experts {
                    Some(experts) => {
                        self.trace(step, layer, &[("route_ids", self.cfg.topk * 4), ("route_weights", self.cfg.topk * 4)])?;
                        self.expert_wire(rows)?;
                        Ok(Some(experts.send(layer, &step.wave, self.wave_sources(rows)?)?))
                    }
                    None => Ok(None),
                }
            }
            _ => anyhow::bail!("Muse rank {} of {} with the wrong expert path", self.rank, self.ranks),
        }
    }

    /// An onboarded layer (its experts on the RTXs), whole within one hook: the
    /// front half up to the frontend (halves swapped on a pair), the wire, this
    /// GPU's partials (`Exl3Tp2::enqueue_partials`, all rows BF16), the
    /// partials swap on a pair, the combine with ranks 2 (own, peer in rank
    /// order) or 1, then the back half.
    pub(crate) fn layer_local(&self, layer: usize, step: &StepPlanes, onboarded: &mut super::onboard::OnboardedExperts<'_>,
        mut peer: Option<&mut (dyn PeerExchange + '_)>) -> Result<()> {
        if self.ranks == 1 && self.graphs.is_some() {
            let eager = Self { graphs: None, ..*self };
            let own = onboarded.own_rows(self.cfg, step.rows);
            onboarded.tables_for(self.library, &[own.ptr as u64], self.stream)?;
            // The shared EXL3 executor has no live route: the whole layer keeps exact rows.
            return self.segment(layer, step, super::graphs::Section::Attention, false,
                |step| eager.layer_local(layer, step, onboarded, None));
        }
        let rows = step.rows;
        ensure!(onboarded.holds(layer), "Muse layer {layer} is not onboarded on rank {}", self.rank);
        self.attention(layer, step, peer.as_mut().map(|p| &mut **p as &mut dyn PeerExchange))?;
        if self.ranks == 1 || self.graphs.is_none() { self.attention_residual(layer, rows)?; }
        self.trace(step, layer, &[("residual", self.cfg.hidden * 2)])?;
        match peer.as_mut() {
            Some(peer) => self.moe_frontend_halves(layer, rows, &mut **peer, true)?,
            None => self.moe_frontend(layer, rows)?,
        }
        self.trace(step, layer, &[("route_ids", self.cfg.topk * 4), ("route_weights", self.cfg.topk * 4)])?;
        self.expert_wire(rows)?;
        self.local_partials(layer, rows, onboarded)?;
        let planes = self.local_exchange(rows, onboarded, peer.as_mut().map(|p| &mut **p as &mut dyn PeerExchange))?;
        self.local_combine(layer, rows, onboarded, &planes)?;
        self.trace(step, layer, &[("combined", self.cfg.expert_hidden * 2)])?;
        match peer {
            Some(peer) => self.moe_backend_halves(layer, rows, peer, true)?,
            None => self.moe_backend(layer, rows)?,
        }
        self.finish_residual(layer, step)
    }

    pub(crate) fn local_partials(&self, layer: usize, rows: usize, onboarded: &mut super::onboard::OnboardedExperts<'_>) -> Result<()> {
        let [ids, weights, wire] = self.wave_sources(rows)?;
        // Identity epilogue maps are initialized once, outside graph capture.
        let plan = cuteafd_transport::PartialReplyPlan { wide: cuteafd_transport::PartialWire::Nvfp4, regions: vec![0; rows] };
        let own = onboarded.own_rows(self.cfg, rows);
        // The shared EXL3 executor has no live route: onboarded experts keep exact rows.
        self.section(layer, rows, 0, super::graphs::Section::LocalExperts, false, |rows| {
            // SAFETY: resident executor scratch, immutable maps and lane inputs
            // remain live until the backend's joined terminal drain.
            unsafe {
                onboarded.executor.enqueue_partials(layer, rows, wire.ptr,
                    crate::shared::experts::rtx::Routes { ids: ids.ptr, weights: weights.ptr },
                    &mut onboarded.epilogue, &plan, own, self.stream)
            }
        })
    }

    pub(crate) fn local_exchange(&self, rows: usize, onboarded: &super::onboard::OnboardedExperts<'_>,
        peer: Option<&mut dyn PeerExchange>) -> Result<Vec<u64>> {
        let own = onboarded.own_rows(self.cfg, rows);
        Ok(match peer {
            Some(peer) => {
                let received = peer.swap(Channel::Partials, own)?;
                let (rank0, rank1) = if self.rank == 0 { (own, received) } else { (received, own) };
                vec![rank0.ptr as u64, rank1.ptr as u64]
            }
            None => vec![own.ptr as u64],
        })
    }

    pub(crate) fn local_combine(&self, layer: usize, rows: usize, onboarded: &mut super::onboard::OnboardedExperts<'_>,
        planes: &[u64]) -> Result<()> {
        onboarded.tables_for(self.library, planes, self.stream)?;
        let reply = cuteafd_loader::families::muse_spark::replies::ReplyPlan { bf16_rows: (0..rows as u32).collect(),
            wide_rows: Vec::new(), other_rows: Vec::new(), wide: cuteafd_loader::families::muse_spark::replies::PartialFormat::Nvfp4 };
        self.combine(layer, rows, planes.len(), onboarded.tables.buffer, onboarded.layout, &reply)
    }

    pub(crate) fn finish_residual(&self, layer: usize, step: &StepPlanes) -> Result<()> {
        let lane = self.lane;
        self.segment(layer, step, super::graphs::Section::Residual, true, |step| {
            let rows = step.rows;
            self.norm(layer, "post_ffn_norm", Some("norm.post_ffn"), rows, lane.rows("moe", rows)?, lane.rows("normed", rows)?)?;
            self.residual_gate(layer, "ffn", rows, lane.rows("residual", rows)?, lane.rows("normed", rows)?, lane.rows("hidden", rows)?)
        })?;
        self.trace(step, layer, &[("hidden", self.cfg.hidden * 2)])
    }

    /// The wave's staging sources from this lane (the unit's slot views): route
    /// ids, route weights and the FP8 K32 wire.
    pub(crate) fn wave_sources(&self, rows: usize) -> Result<[Buffer; 3]> {
        Ok([self.lane.rows("route_ids", rows)?, self.lane.rows("route_weights", rows)?, self.lane.rows("expert_wire", rows)?])
    }

    /// The layer after the Spark wave: land and combine (rank 0), the MoE
    /// backend (K-split on a pair), the post-feedforward norm and the gated
    /// residual back into `hidden`.
    pub(crate) fn layer_back(&self, layer: usize, step: &StepPlanes, wave: Option<super::experts::Wave>,
        experts: Option<&mut (dyn SparkExperts + '_)>, peer: Option<&mut (dyn PeerExchange + '_)>) -> Result<()> {
        let (rows, lane) = (step.rows, self.lane);
        if let (Some(wave), Some(experts)) = (wave, experts) {
            let landed = experts.land(wave)?;
            self.combine(layer, rows, landed.ranks, landed.tables, landed.layout, &landed.plan)?;
            experts.consumed(wave)?;
        } else {
            ensure!(self.rank == 1 && wave.is_none(), "Muse rank {} lands without its wave", self.rank);
        }
        self.trace(step, layer, &[("combined", self.cfg.expert_hidden * 2)])?;
        if self.ranks == 2 {
            self.moe_backend_split(layer, rows, peer.context("Muse TP2 needs the peer exchange")?)?;
        }
        self.segment(layer, step, super::graphs::Section::Residual, true, |step| {
            let rows = step.rows;
            let (moe, normed) = (lane.rows("moe", rows)?, lane.rows("normed", rows)?);
            let (residual, hidden) = (lane.rows("residual", rows)?, lane.rows("hidden", rows)?);
            if self.ranks == 1 { self.moe_backend(layer, rows)?; }
            self.norm(layer, "post_ffn_norm", Some("norm.post_ffn"), rows, moe, normed)?;
            self.residual_gate(layer, "ffn", rows, residual, normed, hidden)
        })?;
        self.trace(step, layer, &[("hidden", self.cfg.hidden * 2)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader::families::muse_spark::lane::LanePlanes;

    /// #693 R1: admission's spec probe never looks up a twin on BMS full pages (their
    /// writers and readers have none), so a twin spec error cannot fail a BMS launch; on
    /// other formats it reads twins and route edges as `bind_with_formats` binds them.
    #[test]
    fn spec_probe_skips_twin_lookups_on_bms_pages() {
        use cuteafd_core::GqaRowServingLayout::{I4m, I8};
        use cuteafd_ffi::programs::ProgramSpec;
        let spec = |name: String, live: bool| {
            let mut pointers = vec!["x".to_owned()];
            if live { pointers.push(cuteafd_ffi::LIVE_ROWS_POINTER.to_owned()); }
            let mut geometry = serde_json::json!({"tiles_by_rows": [[8, [64, 64]], [16, [64, 128]]]});
            if live { geometry["live_rows"] = true.into(); }
            ProgramSpec { name, pointers, scalar_kinds: vec![0], scratch: Default::default(), capacity_rows: 64, geometry }
        };
        let names = programs::SECTION_STEMS.iter()
            .filter_map(|stem| programs::name_for_formats(programs::prefix(1).unwrap(), stem, I8, I8)).collect::<Vec<_>>();
        let bms = programs::SECTION_STEMS.iter()
            .filter_map(|stem| programs::name_for_formats(programs::prefix(1).unwrap(), stem, I4m, I8)).collect::<Vec<_>>();
        let exact: BTreeMap<String, ProgramSpec> = names.iter().chain(&bms)
            .map(|name| (name.clone(), spec(name.clone(), false))).collect();
        let twins: BTreeMap<String, ProgramSpec> = names.iter().skip(1)
            .map(|name| { let live = cuteafd_ffi::live_program_name(name); (live.clone(), spec(live, true)) }).collect();
        let lookup = |name: &str| exact.get(name).with_context(|| format!("no {name}"));
        let probe = probe_specs(lookup, |name| Ok(twins.get(name)), 1, I8, I8, 64).unwrap();
        assert_eq!(probe.missing, [cuteafd_ffi::live_program_name(&names[0])]);
        assert!(probe.program_edges.iter().all(|&rows| rows == 8 || rows == 16) && !probe.program_edges.is_empty());
        // BMS: every twin is missing without one lookup (a failing lookup would fail the launch).
        let probe = probe_specs(lookup, |name| anyhow::bail!("record ABI differs for {name}"), 1, I4m, I8, 64).unwrap();
        assert_eq!(probe.missing, bms.iter().map(|name| cuteafd_ffi::live_program_name(name)).collect::<Vec<_>>());
        // Elsewhere a twin lookup error still fails, as binding would.
        assert!(probe_specs(lookup, |name| anyhow::bail!("record ABI differs for {name}"), 1, I8, I8, 64).is_err());
    }

    /// One launch-rows scratch serves every full layer: each layer's writer launch precedes its
    /// seals (`attention_prefix`), and [`sealed_attention`] enqueues the launch-row seals before
    /// its attention returns, so they precede the next layer's writer. A 130-row call from 0:
    /// pages 0 and 1 seal from launch rows, the open tail stays staged.
    #[test]
    fn bms_layer_seals_precede_the_next_layers_writer() -> Result<()> {
        use crate::shared::bms_seal::{assert_layer_seal_order, LoggingSealer};
        let log = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        let sealer = LoggingSealer(log.clone());
        let mut seals = PrefillSealer::default();
        seals.member(0, &[7, 8, 9], 64, 0..130, 130, 0)?;
        for layer in 0..3 {
            log.borrow_mut().push(format!("write {layer}"));
            sealed_attention(Some((&seals, &sealer as &dyn BmsPageSealer, layer)), || {
                log.borrow_mut().push(format!("attend {layer}"));
                Ok(())
            })?;
        }
        assert_layer_seal_order(&log.borrow(), 3);
        let source = include_str!("device.rs");
        let prefix = source.split_once("    fn attention_prefix(").unwrap().1.split_once("\n    }\n").unwrap().0;
        let writer = prefix.find("self.programs.launch(qk, &writer, &scalars, self.stream)").unwrap();
        assert!(writer < prefix.find("sealed_attention(seals, ").unwrap(), "the writer precedes its layer's seals");
        Ok(())
    }

    /// Every plane a launch passes is at least its program operand's extent at
    /// the step's rows (rank heads under TP2): `[rows, ...]` operands by row bytes.
    #[test]
    fn launch_planes_cover_each_operand_extent() -> Result<()> {
        let cfg = MuseSparkConfig::from_hf(&cuteafd_loader::plan::testing::muse_spark_config())?;
        for ranks in [1usize, 2] {
            let planes = LanePlanes::new(&cfg, ranks, 2752)?;
            let row = |name: &str| planes.planes[name] / planes.rows;
            let (h, e, d) = (cfg.hidden, cfg.expert_hidden, cfg.head_dim);
            let (hq, hkv) = (cfg.heads / ranks, cfg.kv_heads / ranks);
            // (plane, the widest operand row bytes it is passed as)
            for (plane, needed) in [
                ("q_raw", hq * d * 2), ("k_raw", hkv * d * 2), ("q", hq * d * 2),
                // v (H_kv) then the attention output (H_q) share the attention plane.
                ("attention", (hq * d * 2).max(hkv * d * 2)),
                ("gate", hq * d * 2), ("gated", hq * d * 2),
                ("kv_step", cuteafd_loader::families::muse_spark::cache::DEFAULT_KV.record_bytes(hkv, d)),
                ("attended", h * 2), ("hidden", h * 2), ("normed", h * 2), ("residual", h * 2),
                ("router_logits", cfg.experts * 4), ("route_ids", cfg.topk * 4), ("route_weights", cfg.topk * 4),
                // pre_expert_proj stages in `combined` (E wide) before the experts land there.
                ("combined", e * 2), ("expert_input", e * 2), ("moe", h * 2),
                ("expert_wire", e + e / 32), ("token_ids", 4),
            ] {
                assert!(row(plane) >= needed, "rank layout {ranks}: plane {plane} {} < {needed}", row(plane));
            }
            if ranks == 2 {
                for (plane, needed) in [("o_core", h * 4), ("o_reduced", h * 4), ("expert_half", e)] {
                    assert!(row(plane) >= needed, "TP2 plane {plane} {} < {needed}", row(plane));
                }
            }
            for (plane, needed) in [("hidden", h * 2)] {
                assert!(row(plane) >= needed, "rank layout {ranks}: plane {plane} {} < {needed}", row(plane));
            }
            // Dedicated attention split scratch covers full decode (max_splits=32), SWA decode (2 splits),
            // and prefill placeholder (1 KiB) at admitted decode row budgets without sizing to prefill rows.
            for decode_rows in [64usize, 128] {
                let scratch = cuteafd_loader::families::muse_spark::lane::attention_scratch_for_rank(
                    &cfg, ranks, decode_rows, cuteafd_loader::families::muse_spark::lane::ATTENTION_DECODE_MAX_SPLITS)?;
                assert!(scratch >= cuteafd_loader::families::muse_spark::lane::attention_scratch_bytes(hq, decode_rows, 32)?);
                assert!(scratch >= cuteafd_loader::families::muse_spark::lane::attention_scratch_bytes(hq, decode_rows, 2)?);
                assert!(scratch >= 1024);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod weight_tests {
    /// Every layer operand the device layer reads by name is one the admitted
    /// layout packs (plain operand or K6 core), for one GPU and a pair; the
    /// release publication's gate_proj is BF16, everything projected else K6.
    #[test]
    fn device_reads_only_packed_layer_operands() -> anyhow::Result<()> {
        let dir = tempfile::tempdir()?;
        cuteafd_loader::plan::testing::write_muse_spark_snapshot(dir.path(), &[]);
        let checkpoint = cuteafd_loader::plan::Checkpoint::inventory(dir.path())?;
        let cfg = cuteafd_loader::families::muse_spark::MuseSparkConfig::from_hf(&checkpoint.config)?;
        let core = cuteafd_loader::families::muse_spark::core::CoreInventory::from_checkpoint(&cfg, &checkpoint)?;
        let read = ["moe.router", "moe.bias", "moe.pre_expert_norm", "moe.post_expert_norm", "norm.input", "norm.pre_ffn",
            "norm.post_ffn", "gate.attention.alpha", "gate.attention.beta", "gate.ffn.alpha", "gate.ffn.beta"];
        let projected = ["attn.q", "attn.k", "attn.v", "attn.gate", "attn.o", "moe.pre_expert", "moe.post_expert"];
        for ranks in [1, 2] {
            for layer in [0, 1, 61] {
                for layout in cuteafd_loader::families::muse_spark::weight_layout::LayerLayout::ranks(&cfg, layer, ranks, &core)? {
                    for name in read { assert!(layout.operands.contains_key(name), "{name} not packed (ranks {ranks})"); }
                    for name in projected {
                        assert!(layout.core.contains_key(name) || (name == "attn.gate" && layout.operands.contains_key(name)),
                            "{name} not packed (ranks {ranks})");
                    }
                }
            }
        }
        Ok(())
    }
}
