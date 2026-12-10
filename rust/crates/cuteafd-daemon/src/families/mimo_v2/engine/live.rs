//! Local graph boundaries for MiMo Pro. Transport, taps and experts consume exact extents.
use super::*;
use crate::shared::decode_graph::{
    check_bucket_thresholds, padded_to, resolve_decode_graph_buckets_with_preflight, BucketReason, zero_waste_row_bucket,
    zero_waste_row_buckets, DecodeGraphBuckets, DecodeGraphState, LiveDecodeRequirements, ProjectionThreshold,
};
use cuteafd_ffi::{DecodeStepHeader, LiveDecodeAbiRequirements};

/// MiMo V2.6 Pro bucketed decode graphs have cleared the #300 qualification
/// (bitwise `on == off` 10/10 with drafts on and off, lossless C1/C5, and the
/// paired-median ABBA card bar), so `auto` resolves like `on` when everything
/// it needs is present and like `off` otherwise ([`decide`]).
pub(crate) const QUALIFIED: bool = true;

/// The mode MiMo resolves: `auto` on an unqualified build stays exact-row and
/// probes nothing.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !QUALIFIED => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// One decode layer as the bucket requirements see it. Startup, before the
/// weights load, does not know the o_proj format or whether the layer's routed
/// experts take quantized input: `None` then requires both twins.
pub(crate) struct LiveLayer {
    pub attention: MimoAttention,
    pub dense: bool,
    pub split: bool,
    pub o_fp8: Option<bool>,
    pub expert_quant: Option<bool>,
}

/// Everything the MiMo bucket decision reads: whether graphs capture, why the
/// launch cannot bucket, the `*_live` programs and the native live ABI it needs.
/// Startup gathers them before any module loads ([`super::super::EngineArgs::binds_live_twins`])
/// and the placed engine gathers them again ([`MimoEngine::resolve_buckets`]). The
/// startup facts are never weaker: the same graph layout and reserve, every
/// layer's twins for both o_proj formats and quantized expert input, the
/// embedding gather symbol, and the debug shapes (expert window, skipped
/// experts, layer cap) ineligible. So a startup `auto` that binds resolves `on`.
pub(crate) struct LiveFacts {
    pub graphs: DecodeGraphState,
    /// Boot decode capacity: the ladder's top rung and the decode-capacity route edge.
    pub decode: MimoDecodeCapacity,
    pub ineligible: Vec<String>,
    pub required: std::collections::BTreeSet<String>,
    pub abi: LiveDecodeAbiRequirements,
}

/// The `*_live` program names `layers` launch inside bucketed segments at the boot
/// decode capacity `decode` (`_m64` / `_m128`): `family` for whole-rank programs,
/// `split_family` for head-split layers, and the head-split norm when `head_split`.
pub(crate) fn required_programs(family: &str, split_family: Option<&str>, kv: MimoKvFormats,
    layers: &[LiveLayer], head_split: bool, decode: MimoDecodeCapacity) -> std::collections::BTreeSet<String> {
    let name = |stem: &str, split: bool| format!("{}_{stem}_live", if split { split_family.unwrap_or(family) } else { family });
    let cap = decode.program_cap();
    let mut required = std::collections::BTreeSet::new();
    for l in layers {
        let k = kind(l.attention);
        let tag = kv.record_layout(l.attention).program_tag();
        for stem in [format!("{k}_qkv_projection_{cap}"), format!("{k}_qkv_post{tag}"),
            format!("{k}_attention{tag}_decode_{cap}")] {
            required.insert(name(&stem, l.split));
        }
        if l.o_fp8 != Some(false) { required.insert(name(&format!("o_w8_{cap}"), l.split)); }
        if l.o_fp8 != Some(true) { required.insert(name(&format!("o_{cap}"), l.split)); }
        if l.dense {
            required.insert(name(&format!("ffn_{cap}"), l.split));
        } else {
            required.insert(name("router_scores", false));
            if l.expert_quant != Some(false) { required.insert(name("expert_input_quant", false)); }
        }
    }
    required.insert(name("norm", false));
    if head_split { required.insert(name("norm_head_split", false)); }
    required
}

/// What `facts` needs that the loaded build lacks: native live ABI symbols, and
/// required programs that are missing or lack the trailing `live_rows_ptr` ABI.
pub(crate) fn missing_live(facts: &LiveFacts, programs: &Programs<'_>, library: &NativeLibrary) -> Vec<String> {
    let mut missing = library.missing_live_decode_abi(facts.abi).into_iter().map(str::to_owned).collect::<Vec<_>>();
    for name in &facts.required {
        match programs.spec_optional(name) {
            Ok(Some(spec)) if spec.pointers.last().map(String::as_str) == Some("live_rows_ptr")
                && spec.geometry["live_rows"].as_bool() == Some(true) => (),
            Ok(Some(_)) => missing.push(format!("{name} has an incompatible live-row ABI")),
            Ok(None) => missing.push(name.clone()),
            Err(err) => missing.push(format!("{name}: {err:#}")),
        }
    }
    missing
}

/// The one MiMo bucket decision, as the landed families resolve theirs: `off`
/// stays exact-row without probing; `on` fails closed unless graphs capture
/// (`--decode-graphs true` and a non-zero reserve on some rank), the launch is
/// eligible, nothing is `missing` and the route thresholds sit on the ladder;
/// a qualified `auto` checks the same and falls back to exact-row instead of failing.
pub(crate) fn decide(requested: DecodeGraphBuckets, facts: &LiveFacts,
    missing: impl FnOnce(&LiveFacts) -> Vec<String>) -> Result<bool> {
    resolve(requested, facts.graphs, facts.decode, || if facts.ineligible.is_empty() {
        LiveDecodeRequirements::checked(Vec::new(), missing(facts))
    } else {
        LiveDecodeRequirements::checked(facts.ineligible.clone(), Vec::new())
    })
}

/// The shared resolver over MiMo's ladder (up to the boot capacity) and route thresholds.
pub(crate) fn resolve(requested: DecodeGraphBuckets, graphs: impl Into<DecodeGraphState>, decode: MimoDecodeCapacity,
    requirements: impl FnOnce() -> LiveDecodeRequirements) -> Result<bool> {
    resolve_decode_graph_buckets_with_preflight("mimo_v2", requested, graphs,
        zero_waste_row_buckets(decode.rows()), (effective_mode(requested) != requested).then_some(BucketReason::FamilyUnqualified),
        requirements, |buckets| check_thresholds(buckets, decode))
}

/// Route edges a bucket may never straddle; the FP8 decode GEMV covers the whole boot
/// capacity ([`super::fp8_decode_rows`]), so its edge is the ladder's top rung.
fn check_thresholds(buckets: &[usize], decode: MimoDecodeCapacity) -> Result<()> {
    check_bucket_thresholds(buckets, &[
        ProjectionThreshold { name: "MiMo W8 GEMV", skinny_rows: 8 },
        ProjectionThreshold { name: "MiMo W8 decode", skinny_rows: 16 },
        ProjectionThreshold { name: "MiMo output/router", skinny_rows: 32 },
        ProjectionThreshold { name: "MiMo decode capacity", skinny_rows: decode.rows() },
    ])
}

/// Why a boot capacity cannot bucket: the wide `_m128` `*_live` twins are unqualified, so
/// `DECODE_ROWS` above 64 keeps exact-row graphs (`auto` falls back, `on` fails closed),
/// as the other wide-decode families do until their live parity receipt.
pub(crate) fn wide_live_ineligible(decode: MimoDecodeCapacity) -> Option<String> {
    (decode != MimoDecodeCapacity::M64).then(|| format!(
        "MiMo DECODE_ROWS={} live decode buckets are unqualified (the {}_live twins have no bitwise receipt); \
         wide decode stays exact-row", decode.rows(), decode.program_cap()))
}

impl StepTables {
    pub(super) fn pad_to(&self, bucket: usize) -> Result<Self> {
        padded_to(self, self.positions.len(), bucket, self.decode, |out, n| {
            out.positions.reserve(n);
            out.slots.reserve(n);
            out.ring_slots.reserve(n);
            out.seq_first.reserve(n);
            out.page_table.reserve(n * out.table_stride);
        }, |out, _, mask| {
            // Position zero is valid in the rank-local RoPE window. The live mask
            // exits attention before reading this row. Both persistent stores skip -1.
            out.positions.push(0);
            out.slots.push(mask.kv_slot);
            out.ring_slots.push(mask.pool_slot);
            out.seq_first.push(mask.seq_first);
            out.page_table.resize(out.page_table.len() + out.table_stride, 0);
        })
    }

    fn step_header(&self, bucket: usize) -> Result<DecodeStepHeader> {
        let spec = self.seq_first.iter().enumerate().any(|(row, &first)| row != first as usize);
        DecodeStepHeader::new(self.positions.len(), bucket, spec)
    }
}

impl Workspace<'_> {
    pub(super) fn header_ptr(&self) -> *const u32 {
        debug_assert!(self.decode);
        self.ids.buffer.ptr.cast::<u8>().wrapping_add(self.ids.buffer.bytes - 16).cast()
    }
}

impl MimoEngine<'_> {
    /// Records the requested bucket mode before the head split attaches and the
    /// graph cache registers its sites: the peer's twin preload and the
    /// rank-local (non-spanning) bucketed site follow it. Exact-row unless
    /// startup bound the twins (`bind`, [`super::super::EngineArgs::binds_live_twins`]).
    pub(crate) fn request_buckets(&mut self, mode: DecodeGraphBuckets, bind: bool) {
        self.bucket_mode = effective_mode(mode);
        self.bucketed = bind;
    }

    /// Resolves the bucket mode through [`decide`] once experts, TP2 and the head
    /// split are placed, on this engine's own [`LiveFacts`]. A bound launch (`on`,
    /// or an `auto` startup found complete) resolves as `on`: its preload and graph
    /// sites are bucketed, so `on` fails closed here on eager decode, a zero graph
    /// reserve on every rank (`policies`, as the cache attached), a non-Pro
    /// geometry, a non-resident layer, a missing `*_live` program or ABI symbol,
    /// or a route threshold off the ladder. An unbound launch resolves as `off`.
    pub(crate) fn resolve_buckets(&mut self,
        policies: &[cuteafd_loader::placement::graph_reserve::Resolved]) -> Result<()> {
        if self.bucket_mode != DecodeGraphBuckets::Off {
            tracing::info!(family = self.family, mode = ?self.bucket_mode, bound = self.bucketed,
                "MiMo decode graph buckets requested");
        }
        let facts = self.live_facts(policies);
        let mode = if self.bucketed { DecodeGraphBuckets::On } else { DecodeGraphBuckets::Off };
        let auto = self.bucket_mode == DecodeGraphBuckets::Auto;
        let active = decide(mode, &facts, |facts| missing_live(facts, self.programs, self.library))
            .map_err(|error| if auto {
                error.context("MiMo startup found everything DECODE_GRAPH_BUCKETS=auto needs, but the placed \
                    engine does not: the startup facts must never be weaker than the engine's")
            } else { error })?;
        ensure!(active == self.bucketed,
            "MiMo decode graph buckets resolved {active} after startup bound {}", self.bucketed);
        Ok(())
    }

    /// This placed engine's [`LiveFacts`]: the reserve the graph cache attached
    /// with, and exactly the twins and live ABI its layers launch.
    fn live_facts(&self, policies: &[cuteafd_loader::placement::graph_reserve::Resolved]) -> LiveFacts {
        let mut ineligible = Vec::new();
        if self.family != "mimop" {
            ineligible.push("only the MiMo V2.6 Pro geometry exports live programs".to_string());
        }
        if !self.graphable() {
            ineligible.push("decode graph needs resident layers and routed experts".to_string());
        }
        if let Some(bms) = self.kv_cache.full.bms_layout().filter(|b| b.rotated()) {
            ineligible.push(format!(
                "rotated BMS KV format {} requires exact-row execution (live_rows=False)",
                bms.label()
            ));
        }
        ineligible.extend(wide_live_ineligible(self.decode));
        let layers = self.weights.layers.iter().enumerate().map(|(index, l)| LiveLayer {
            attention: l.attention, dense: l.dense, split: l.split, o_fp8: Some(l.has("w_o_fp8")),
            expert_quant: Some(!self.tp2_layer(index) && !self.rtx_local_layer(index) && !self.expert_bf16_input(true)),
        }).collect::<Vec<_>>();
        LiveFacts {
            graphs: DecodeGraphState::effective(self.decode_graphs, policies.iter().copied()),
            decode: self.decode,
            ineligible,
            required: required_programs(self.family, self.split_family, self.kv_cache, &layers, self.peer.is_some(), self.decode),
            abi: LiveDecodeAbiRequirements {
                router_select: self.weights.layers.iter().any(|l| !l.dense),
                embed_gather_bf16: self.embedding.device_gather() && self.embedding.supports_live_gather(),
                ..Default::default()
            },
        }
    }

    pub(super) fn graph_rows(&self, live: usize) -> usize {
        if self.bucketed { zero_waste_row_bucket(live, self.decode_rows()) } else { live }
    }

    pub(super) fn put_step_ids(&self, w: &Workspace<'_>, tokens: &[u32], tables: &StepTables) -> Result<()> {
        let bucket = self.graph_rows(tokens.len());
        ensure!(tables.positions.len() == tokens.len() && bucket <= w.rows, "MiMo header/ids extent");
        let offset = w.ids.buffer.bytes - 16;
        ensure!(bucket * 4 <= offset && offset % 16 == 0, "MiMo header overlaps ids or is unaligned");
        let mut payload = vec![0u8; w.ids.buffer.bytes];
        payload[..tokens.len() * 4].copy_from_slice(bytes_of(tokens));
        payload[offset..].copy_from_slice(tables.step_header(bucket)?.as_bytes());
        self.put(&w.ids, &payload)
    }

    /// [`MimoEngine::run_on`] inside a bucketed segment: the `{name}_live` twin with
    /// the step header as its trailing `live_rows_ptr` (never a silent exact fallback).
    pub(super) fn run_live_on(&self, rank: usize, name: &str, mut names: Vec<&str>,
        pointers: &[(&str, *mut c_void)], scalars: &[Scalar]) -> Result<()> {
        let live_ptr = self.live_ptr.get();
        let (name, uses_header) = crate::shared::decode_graph::resolve_live_program(self.programs, name, live_ptr)?;
        let mut raw: Vec<*mut c_void> = pointers.iter().map(|(_, p)| *p).collect();
        if uses_header {
            names.push("live_rows_ptr");
            raw.push(live_ptr.cast_mut().cast());
        }
        let program = self.programs.program(&name, &names)?;
        // SAFETY: as in `run_on`; the header is this rank's persistent decode workspace word.
        self.on(rank, || unsafe { program.launch(&raw, scalars, self.stream_of(rank)) })
            .with_context(|| format!("{name} with {scalars:?}"))
    }

    /// Bind the device address only while recording or eagerly issuing this local segment.
    fn local_graph(&self, rank: usize, w: &Workspace<'_>, key: GraphKey, body: impl Fn() -> Result<()>) -> Result<()> {
        struct Restore<'a>(&'a Cell<*const u32>, *const u32);
        impl Drop for Restore<'_> {
            fn drop(&mut self) { self.0.set(self.1); }
        }
        self.graph(rank, key, || {
            let _restore = Restore(&self.live_ptr, self.live_ptr.replace(w.header_ptr()));
            body()
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn live_layer(&self, index: usize, previous: Previous, w: &Workspace<'_>, w1: Option<&Workspace<'_>>,
        tables: &StepTables, live: usize, gather: bool, head: bool,
        reduction: Option<&crate::shared::spark_waves::ReplyReduction<'_>>, bf16_input: bool) -> Result<()> {
        let layers = &self.weights.layers;
        let last = index == layers.len();
        let bucket = self.graph_rows(live);
        let rows = Scalar::I32(bucket as i32);
        let exact = Scalar::I32(live as i32);
        let bytes = live * self.cfg.hidden * 2;
        if previous == Previous::First {
            if gather {
                let device = crate::shared::peer_split::RankDevice { device: self.device, stream: self.stream };
                // SAFETY: header, token ids and residual are persistent buffers on the lead stream.
                unsafe {
                    if self.embedding.supports_live_gather() {
                        self.embedding.gather_live(w.ids.buffer.ptr, std::ptr::null(), bucket, 1, std::ptr::null(),
                            w.h.buffer.ptr, w.header_ptr(), device)?;
                    } else {
                        self.embedding.gather(w.ids.buffer.ptr, std::ptr::null(), live, 1, std::ptr::null(),
                            w.h.buffer.ptr, None, device)?;
                    }
                }
            }
            if let Some(peer) = w1 {
                self.exchange()?.push_to(0, DIRECT, w.h.buffer.ptr, peer.h.buffer.ptr, bytes)?;
                self.wait(1, DIRECT)?;
            }
        }
        if matches!(previous, Previous::Planes(_)) {
            // SAFETY: land() has ordered exactly this wave's BF16 partials on the lead stream.
            unsafe { reduction.context("MiMo decode wave planes")?.launch(self.library, w.zero_plane.buffer.ptr.cast(),
                w.delta.buffer.ptr.cast(), live, self.stream)?; }
        }
        let before = index.checked_sub(1);
        if let (Some(before), Some(_)) = (before, w1) {
            let ffn = slot(before, true, true);
            match previous {
                Previous::Dense => {
                    self.wait(0, ffn)?;
                    if !last { self.wait(1, ffn)?; }
                }
                Previous::Tp2 => {
                    self.tp2_post(0, before, 0, w, live)?;
                    if let Some(peer) = w1.filter(|_| !last) { self.tp2_post(1, before, 0, peer, live)?; }
                }
                Previous::Planes(_) | Previous::Delta if !last => {
                    self.push(0, ffn, w.delta.buffer.ptr, bytes)?;
                    self.wait(1, ffn)?;
                }
                _ => (),
            }
        }
        // The previous residual must be published to exact-row draft taps before the
        // post-attention norm updates it. Each attention segment owns only its local GPU.
        let attended = slot(index, false, true);
        for (rank, ws) in std::iter::once(w).chain(w1.filter(|_| !last)).enumerate() {
            let layer = if rank == 0 { layers.get(index) } else { self.peer.as_ref().and_then(|p| p.layers.get(index)) };
            let weight = match layer { Some(l) => l.ptr("input_norm")?, None => self.weights.norm.buffer.ptr };
            let (deltas, first, second) = match (previous, before, w1.is_some()) {
                (Previous::First, ..) => (0, ws.delta.buffer.ptr, ws.delta.buffer.ptr),
                (Previous::Dense, Some(i), true) => (2, ws.delta.buffer.ptr, self.recv(rank, slot(i, true, true))),
                (Previous::Delta | Previous::Planes(_), Some(i), true) if rank == 1 =>
                    (1, self.recv(1, slot(i, true, true)), ws.delta.buffer.ptr),
                _ => (1, ws.delta.buffer.ptr, ws.delta.buffer.ptr),
            };
            let tap = before.and_then(|i| self.drafter.as_ref()
                .filter(|draft| rank == 0 && draft.tap_index(i).is_some()).map(|draft| (draft, i)));
            if last || tap.is_some() {
                self.norm_full(rank, ws, weight, deltas, exact, first, second)?;
            }
            if let Some((draft, i)) = tap {
                let n = live.min(super::super::dflash::TAP_ROWS);
                draft.tap(i, ws.h.buffer.ptr, live - n, n)?;
            }
            let Some(layer) = layer else {
                if head { self.launch_head(w, live, live, true)?; self.select_greedy(w, live)?; }
                continue;
            };
            let mut key = GraphKey::new(index, bucket, tables.table_stride, previous, Some(layer.attention), false);
            key.stage = GraphStage::Attention;
            let kv = if rank == 0 { self.kv[index].buffer.ptr } else {
                self.peer.as_ref().context("MiMo head split")?.kv[index].buffer.ptr
            };
            self.local_graph(rank, ws, key, || {
                if tap.is_none() { self.norm_full(rank, ws, weight, deltas, rows, first, second)?; }
                self.attention_on(rank, ws, kv, layer, rows, self.decode.program_cap(), tables, None)?;
                if w1.is_none() { self.live_ffn(rank, index, ws, layer, bucket, false, bf16_input)?; }
                Ok(())
            })?;
            if w1.is_some() { self.push(rank, attended, ws.delta.buffer.ptr, bytes)?; }
        }
        if last || w1.is_none() { return Ok(()); }
        // Both attention sends are already queued before any wait or graph-cache miss.
        for (rank, ws) in std::iter::once(w).chain(w1).enumerate() {
            let layer = if rank == 0 { &layers[index] } else { &self.peer.as_ref().context("MiMo head split")?.layers[index] };
            self.wait(rank, attended)?;
            if rank == 1 && !layer.dense && !self.tp2_layer(index) {
                // This rank has no FFN for a Spark or owner-local layer. Avoid
                // an executable containing only its post-attention residual norm.
                self.norm_on(rank, ws, layer.ptr("post_norm")?, 2, exact, self.recv(rank, attended))?;
                continue;
            }
            let mut key = GraphKey::new(index, bucket, 0, previous, None, false);
            key.stage = GraphStage::FeedForward;
            self.local_graph(rank, ws, key, || self.live_ffn(rank, index, ws, layer, bucket, true, bf16_input))?;
            if layer.dense && (rank == 1 || index + 1 < layers.len()) {
                self.push(rank, slot(index, true, true), ws.delta.buffer.ptr, bytes)?;
            }
        }
        Ok(())
    }

    fn live_ffn(&self, rank: usize, index: usize, w: &Workspace<'_>, l: &MimoLayer<'_>,
        bucket: usize, split: bool, bf16_input: bool) -> Result<()> {
        let rows = Scalar::I32(bucket as i32);
        let second = if split { self.recv(rank, slot(index, false, true)) } else { w.delta.buffer.ptr };
        self.norm_on(rank, w, l.ptr("post_norm")?, if split { 2 } else { 1 }, rows, second)?;
        if l.dense {
            self.dense_ffn(rank, w, l, rows, self.decode.program_cap(), true)
        } else {
            let bf16 = self.tp2_layer(index) || self.rtx_local_layer(index) || bf16_input;
            self.moe_front_on_accounted(rank, index, w, l, bucket, true, bf16, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(graphs: DecodeGraphState) -> LiveFacts {
        let layers = [MimoAttention::Full, MimoAttention::Sliding].map(|attention| LiveLayer {
            attention, dense: attention == MimoAttention::Full, split: false, o_fp8: None, expert_quant: None });
        LiveFacts { graphs, decode: MimoDecodeCapacity::M64, ineligible: Vec::new(),
            required: required_programs("mimop", None, MimoKvFormats::default(), &layers, false, MimoDecodeCapacity::M64),
            abi: LiveDecodeAbiRequirements { router_select: true, embed_gather_bf16: true, ..Default::default() } }
    }

    /// Startup binding and engine resolution share [`decide`]: qualified `auto` resolves
    /// `on` only when everything is present and otherwise starts exactly like `off`;
    /// only an explicit `on` fails closed.
    #[test]
    fn auto_resolves_on_only_when_complete_and_never_fails_where_off_starts() -> Result<()> {
        use cuteafd_loader::placement::graph_reserve::disabled;
        assert!(QUALIFIED);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto), DecodeGraphBuckets::Auto);
        let nothing_missing = |_: &LiveFacts| Vec::new();
        let twin_missing = |_: &LiveFacts| vec!["mimop_norm_live".to_string()];
        let unprobed = |_: &LiveFacts| -> Vec<String> { panic!("this decision must not probe live programs") };
        let zero = DecodeGraphState::effective(true, [disabled(0), disabled(1)]);
        assert_eq!(zero, DecodeGraphState::NoReserve);

        // Auto with everything present (twins, ABI, graphs capturing on a non-zero reserve) resolves on.
        assert!(decide(DecodeGraphBuckets::Auto, &facts(DecodeGraphState::Captured), nothing_missing)?);
        // Auto with GPU_GRAPH_RESERVE=0 and the twins present starts as off (binds nothing).
        assert!(!decide(DecodeGraphBuckets::Auto, &facts(zero), unprobed)?);
        // Auto with graphs off, a missing twin or symbol, or an ineligible launch also starts as off.
        assert!(!decide(DecodeGraphBuckets::Auto, &facts(DecodeGraphState::Off), unprobed)?);
        assert!(!decide(DecodeGraphBuckets::Auto, &facts(DecodeGraphState::Captured), twin_missing)?);
        let mut flash = facts(DecodeGraphState::Captured);
        flash.ineligible.push("only the MiMo V2.6 Pro geometry exports live programs".into());
        assert!(!decide(DecodeGraphBuckets::Auto, &flash, unprobed)?);
        // Off never probes and never binds.
        for graphs in [DecodeGraphState::Captured, zero, DecodeGraphState::Off] {
            assert!(!decide(DecodeGraphBuckets::Off, &facts(graphs), unprobed)?);
        }

        // Explicit on with a zero reserve fails closed, as do eager decode, a missing twin
        // and an ineligible geometry; with everything present it resolves on.
        let error = decide(DecodeGraphBuckets::On, &facts(zero), nothing_missing).unwrap_err().to_string();
        assert!(error.contains("GPU_GRAPH_RESERVE"), "{error}");
        let error = decide(DecodeGraphBuckets::On, &facts(DecodeGraphState::Off), nothing_missing).unwrap_err().to_string();
        assert!(error.contains("--decode-graphs true"), "{error}");
        let error = decide(DecodeGraphBuckets::On, &facts(DecodeGraphState::Captured), twin_missing).unwrap_err().to_string();
        assert!(error.contains("mimop_norm_live"), "{error}");
        assert!(decide(DecodeGraphBuckets::On, &flash, nothing_missing).is_err());
        assert!(decide(DecodeGraphBuckets::On, &facts(DecodeGraphState::Captured), nothing_missing)?);
        Ok(())
    }

    /// Startup facts are never weaker than a placed engine's: with the o_proj format and
    /// expert input unknown, startup requires every twin any placement launches.
    #[test]
    fn startup_requires_every_twin_any_placement_needs() {
        let layer = |attention, dense, o_fp8, expert_quant| LiveLayer { attention, dense, split: true, o_fp8, expert_quant };
        let kv = MimoKvFormats::default();
        let startup = required_programs("mimop", Some("mimop2"), kv,
            &[layer(MimoAttention::Full, true, None, None), layer(MimoAttention::Sliding, false, None, None)], true,
            MimoDecodeCapacity::M64);
        for o_fp8 in [false, true] {
            for expert_quant in [false, true] {
                let placed = required_programs("mimop", Some("mimop2"), kv, &[
                    layer(MimoAttention::Full, true, Some(o_fp8), Some(expert_quant)),
                    layer(MimoAttention::Sliding, false, Some(o_fp8), Some(expert_quant))], true, MimoDecodeCapacity::M64);
                assert!(placed.is_subset(&startup), "{placed:?} not within {startup:?}");
            }
        }
        for name in ["mimop2_o_w8_m64_live", "mimop2_o_m64_live", "mimop_expert_input_quant_live",
            "mimop_router_scores_live", "mimop2_ffn_m64_live", "mimop_norm_live", "mimop_norm_head_split_live"] {
            assert!(startup.contains(name), "{name}");
        }
    }

    /// The exact-row (`off` / unqualified `auto`) launch path is dev's: every bucketed
    /// deviation in `engine.rs` sits behind one of these guards, and the exact segment,
    /// peer, attention, FFN, norm and TP2 bodies never name the live path.
    #[test]
    fn exact_row_path_is_unchanged_behind_explicit_bucket_guards() {
        let engine = include_str!("../engine.rs");
        let source = engine.split("\n#[cfg(test)]\nmod tests").next().unwrap();
        let guards = source.lines().filter(|line| line.contains("self.bucketed") || line.contains("live_ptr")
            || line.contains("live_layer(") || line.contains("put_step_ids(") || line.contains("pad_to("))
            .map(str::trim).filter(|line| !line.starts_with("//")).collect::<Vec<_>>();
        assert_eq!(guards, [
            "live_ptr: Cell<*const u32>,",
            "decode_graphs: false, bucket_mode: crate::shared::decode_graph::DecodeGraphBuckets::Off, bucketed: false, live_ptr: Cell::new(std::ptr::null()), graphs: RefCell::new(crate::shared::decode_graph::GraphBank::new()),",
            "self.programs.load_matching(|name| selected.contains(name) && self.kv_cache.preloads(name, self.bucketed))?;",
            "if !self.live_ptr.get().is_null() {",
            "let media = media.filter(|request| !self.bucketed || !request.spans().is_empty());",
            "let padded = (graphed && self.bucketed && t != self.graph_rows(t))",
            ".then(|| tables.pad_to(self.graph_rows(t))).transpose()?;",
            "if graphed && self.bucketed { self.put_step_ids(w, tokens, tables)?; }",
            "if !self.bucketed { self.put(&w.ids, tokens)?; }",
            "if self.bucketed {",
            "self.live_layer(index, previous, w, w1, tables, t, gather, head, reduction.as_ref(), bf16_input)?;",
            "if !self.bucketed && index < layers.len() { self.peer_segment(index, w1, tables, t)?; }",
            "spans_devices: super::graph_sites::spans(\"mimo_v2.segment\", self.ranks() > 1 && !self.bucketed),",
            "!self.bucketed && self.graph_layout.as_ref().is_some_and(|layout| layout.pinned.contains(&rows))",
            "super::graph_sites::spans(\"mimo_v2.segment\", self.ranks() > 1 && !self.bucketed)) else {",
            "if self.bucketed {",
            "if self.bucketed { self.put_step_ids(workspace, &vec![0; t], &tables) }",
            "if !self.bucketed && actual != layout.executables_per_rank[rank] {",
            "if self.live_ptr.get().is_null() {",
            "self.cfg.routed_scale as f32, true, self.live_ptr.get(), self.stream_of(rank))",
        ], "a new bucketed deviation must be guarded and listed here");
        let body = |start: &str, end: &str| source.split_once(start).unwrap().1.split_once(end).unwrap().0;
        for (start, end) in [("fn decode_segment(", "/// Rank 1's decode segment"),
            ("fn peer_segment(", "/// Classifies this step's graph hits"),
            ("fn attention_part(", "/// The dense SwiGLU MLP"), ("fn dense_ffn(", "/// `[rows, fp8_rows]`"),
            ("fn norm_full(", "/// Copies this step's last-layer rows")] {
            let text = body(start, end);
            for live in ["bucketed", "live_ptr", "_live", "graph_rows", "header_ptr", "step_header"] {
                assert!(!text.contains(live), "{start} names {live}");
            }
        }
        let tp2 = include_str!("tp2.rs");
        assert!(!tp2.contains("_live") && !tp2.contains("bucketed") && !tp2.contains("header_ptr"),
            "TP2 sums stay exact and eager");
        // The exact-row graph key keeps dev's identity: one stage for every exact segment.
        assert!(source.contains("Self { stage: GraphStage::Exact, layer, rows,"));
    }

    /// Fake native library: with no header bound, `run_on` launches the exact program with
    /// exactly its operands; inside a bucketed segment it launches the `_live` twin with the
    /// header appended, and never silently falls back to the exact program.
    #[test]
    fn run_on_binds_the_exact_program_unless_a_bucketed_segment_records() -> Result<()> {
        use crate::shared::memory::device::Stream;
        use crate::shared::token_io::{EmbedPlacement, EmbedSource, TokenEmbedding};
        use serde_json::json;
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.configure_memory(&library, 5, 1 << 30)?;
        library.cuda_set_device(5)?;
        fixture.immediate_copies(&library)?;
        let exact = ["residual", "delta0", "delta1", "weight", "out"];
        let entry = |name: &str, pointers: &[&str]| json!({"name": name, "capacity_rows": 64,
            "geometry": {"hidden": 4096},
            "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
            "scalars": [{"name": "rows", "type": "int32"}, {"name": "deltas", "type": "int32"}],
            "scratch_bytes_at_capacity": {}});
        let live = [&exact[..], &["live_rows_ptr"]].concat();
        // The fixture config is the V2 Flash geometry: its programs are `mimo_*`.
        let entries = vec![entry("mimo_norm", &exact), entry("mimo_norm_live", &live),
            entry("mimo_norm_head_split", &exact)];
        fixture.register_programs(&library, &entries)?;
        fixture.register_reply(&library, 0, 0x6e6f726d, b'n')?;
        fixture.register_reply(&library, 1, 0x6e6f726d, b'N')?;
        fixture.register_reply(&library, 2, 0x6e6f726d, b'h')?;
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("PROGRAMS.json");
        std::fs::write(&path, serde_json::to_vec(&json!({"programs": entries}))?)?;
        let programs = library.programs()?.with_manifest(&path)?;
        let stream = Stream::new(Device { library: &library, id: 5 })?;
        let mut cfg = MimoV2Config::from_hf(&cuteafd_loader::plan::testing::mimo_flash_config())?;
        cfg.layers = 0;
        cfg.attention.clear();
        cfg.dense.clear();
        cfg.vocab_size = 1;
        let embedding_path = dir.path().join("embedding.bin");
        std::fs::write(&embedding_path, vec![0u8; cfg.hidden * 2])?;
        let (embedding, ()) = TokenEmbedding::load(&library, EmbedSource {
            path: embedding_path, offset: 0, vocab: 1, hidden: cfg.hidden, snapshot: None,
            tensor_name: "test.live-dispatch.embedding".into(),
        }, EmbedPlacement::Host, || Ok(()))?;
        let weights = MimoWeights { layers: vec![],
            norm: DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?,
            head: crate::families::mimo_v2::head::MimoHead::Bf16(DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?),
            output_fp8: false };
        let engine = MimoEngine::new(&library, &programs, cfg, weights, Rc::new(stream),
            64, 64, 16384, 1, 1, embedding, MimoKvFormats::default(), MimoPrefillOutput::AllRows, MimoDecodeCapacity::M64)?;
        // Plain device storage on the engine's GPU; the stub reads the ready word from operand 0.
        fixture.configure_device_flags(&library, 0)?;
        let operand = DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?;
        let header = DeviceAllocation::new(&library, 256, crate::shared::memory::TEST)?;
        // SAFETY: the stub's device storage is host memory of at least 256 bytes.
        unsafe { operand.buffer.ptr.cast::<u32>().write(0x6e6f726d) };
        let pointers = exact.map(|name| (name, operand.buffer.ptr));
        let scalars = [Scalar::I32(16), Scalar::I32(0)];
        let before = fixture.events()?.len();
        engine.run_on(0, false, "mimo_norm", &pointers, &scalars)?;
        engine.live_ptr.set(header.buffer.ptr.cast_const().cast());
        engine.run_on(0, false, "mimo_norm", &pointers, &scalars)?;
        let error = engine.run_on(0, false, "mimo_norm_head_split", &pointers, &scalars).unwrap_err();
        assert!(format!("{error:#}").contains("mimo_norm_head_split_live"), "{error:#}");
        engine.live_ptr.set(std::ptr::null());
        engine.run_on(0, false, "mimo_norm", &pointers, &scalars)?;
        engine.run_on(0, false, "mimo_norm_head_split", &pointers, &scalars)?;
        let events = fixture.events()?;
        let launched = events[before..].chars().filter(|c| "nNh".contains(*c)).collect::<String>();
        assert_eq!(launched, "nNnh", "exact, twin, exact, exact: {events}");
        Ok(())
    }

    #[test]
    fn every_bucket_preserves_routes_slots_and_verify_members() -> Result<()> {
        let ladder = zero_waste_row_buckets(DECODE_ROWS);
        check_thresholds(ladder, MimoDecodeCapacity::M64)?;
        for edge in [8, 16, 32] {
            let crossed = ladder.iter().copied().filter(|&rung| rung != edge).collect::<Vec<_>>();
            assert!(check_thresholds(&crossed, MimoDecodeCapacity::M64).is_err());
        }
        for live in 1..=DECODE_ROWS {
            let mut tables = graph_prewarm_tables(live, 2);
            for row in 0..live {
                tables.slots[row] = (row * 13) as i64;
                tables.ring_slots[row] = (row * 3) as i64;
                tables.seq_first[row] = (row / 2 * 2) as i32;
                tables.page_table[2 * row..2 * row + 2].copy_from_slice(&[7, 42]);
            }
            tables.slots[0] = -1;
            tables.ring_slots[0] = -1;
            let bucket = zero_waste_row_bucket(live, DECODE_ROWS);
            let padded = tables.pad_to(bucket)?;
            assert_eq!(&padded.slots[..live], tables.slots.as_slice());
            assert_eq!(&padded.ring_slots[..live], tables.ring_slots.as_slice());
            assert_eq!(&padded.page_table[..2 * live], tables.page_table.as_slice());
            assert_eq!(&padded.seq_first[..live], tables.seq_first.as_slice());
            for row in live..bucket {
                assert_eq!((padded.slots[row], padded.ring_slots[row], padded.seq_first[row]), (-1, -1, row as i32));
                assert_eq!(&padded.page_table[2 * row..2 * row + 2], &[0, 0]);
            }
            assert_eq!(tables.step_header(bucket)?, DecodeStepHeader::new(live, bucket, live > 1)?);
            assert_eq!(graph_prewarm_tables(live, 2).step_header(bucket)?.flags, 0);
        }
        Ok(())
    }

    /// #438: the 128-row capacity keys its ladder to 128 (rungs 96 and 128 past 64) with the
    /// FP8 decode edge at 128, names the `_m128` twins, and stays exact-row until they are
    /// qualified: `auto` falls back without probing, `on` fails closed naming the reason.
    #[test]
    fn wide_capacity_ladder_twins_and_exact_row_policy() -> Result<()> {
        use cuteafd_loader::serving_capacity::decode_graph_buckets::effective_zero_waste_row_buckets;
        let wide = MimoDecodeCapacity::M128;
        let ladder = zero_waste_row_buckets(wide.rows());
        check_thresholds(ladder, wide)?;
        assert_eq!(ladder.last(), Some(&128));
        assert!(ladder.contains(&64) && ladder.contains(&96));
        assert_eq!(effective_zero_waste_row_buckets(128).last(), Some(&128));
        for (live, bucket) in [(64, 64), (65, 96), (96, 96), (97, 128), (128, 128)] {
            assert_eq!(zero_waste_row_bucket(live, wide.rows()), bucket, "{live}");
        }
        // The m64 ladder can never reach a 65-row step; the capacity edge is the top rung.
        assert_eq!(zero_waste_row_buckets(DECODE_ROWS).last(), Some(&64));
        for edge in [8, 16, 32] {
            let crossed = ladder.iter().copied().filter(|&rung| rung != edge).collect::<Vec<_>>();
            assert!(check_thresholds(&crossed, wide).is_err(), "{edge}");
        }
        let layers = [MimoAttention::Full, MimoAttention::Sliding].map(|attention| LiveLayer {
            attention, dense: attention == MimoAttention::Full, split: false, o_fp8: None, expert_quant: None });
        let required = required_programs("mimop", None, MimoKvFormats::default(), &layers, false, wide);
        for name in ["mimop_full_qkv_projection_m128_live", "mimop_swa_attention_kvint8_decode_m128_live",
            "mimop_o_w8_m128_live", "mimop_o_m128_live", "mimop_ffn_m128_live"] {
            assert!(required.contains(name), "{name} in {required:?}");
        }
        assert!(!required.iter().any(|name| name.contains("_m64")), "{required:?}");
        assert!(wide_live_ineligible(MimoDecodeCapacity::M64).is_none());
        let reason = wide_live_ineligible(wide).unwrap();
        assert!(reason.contains("DECODE_ROWS=128") && reason.contains("m128_live"), "{reason}");
        let facts = LiveFacts { graphs: DecodeGraphState::Captured, decode: wide, ineligible: vec![reason],
            required, abi: Default::default() };
        let unprobed = |_: &LiveFacts| -> Vec<String> { panic!("wide decode must not probe live programs") };
        assert!(!decide(DecodeGraphBuckets::Auto, &facts, unprobed)?);
        let error = decide(DecodeGraphBuckets::On, &facts, |_| Vec::new()).unwrap_err().to_string();
        assert!(error.contains("DECODE_ROWS=128"), "{error}");
        Ok(())
    }

    #[test]
    fn rotated_i8_i4mr_enforces_exact_only_bucket_policy_and_public_cli_gate() -> Result<()> {
        #[cfg(feature = "bms-rht128-candidate")]
        use cuteafd_core::{GqaBmsKvLayout, MimoServingKvLayout};
        let facts = LiveFacts {
            graphs: DecodeGraphState::Captured,
            decode: MimoDecodeCapacity::M64,
            ineligible: vec![
                "rotated BMS KV format i8:i4mr requires exact-row execution (live_rows=False)".to_string(),
            ],
            required: Default::default(),
            abi: Default::default(),
        };
        // Explicit DECODE_GRAPH_BUCKETS=on refuses rotated BMS fail-closed.
        let err = decide(DecodeGraphBuckets::On, &facts, |_| Vec::new())
            .expect_err("DECODE_GRAPH_BUCKETS=on must fail closed on i8:i4mr")
            .to_string();
        assert!(err.contains("i8:i4mr") && err.contains("live_rows=False"), "{err}");
        // DECODE_GRAPH_BUCKETS=auto cleanly resolves to exact-row (false/off).
        assert!(!decide(DecodeGraphBuckets::Auto, &facts, |_| Vec::new())?);
        assert!(!decide(DecodeGraphBuckets::Off, &facts, |_| Vec::new())?);
        // Public CLI parser gates i8:i4mr behind bms-rht128-candidate and keeps i4mr refused everywhere.
        #[cfg(not(feature = "bms-rht128-candidate"))]
        assert!(crate::families::mimo_v2::parse_full_kv("i8:i4mr").is_err(), "i8:i4mr stays fail-closed publicly");
        #[cfg(feature = "bms-rht128-candidate")]
        assert_eq!(
            crate::families::mimo_v2::parse_full_kv("i8:i4mr").unwrap(),
            MimoServingKvLayout::Bms(GqaBmsKvLayout::I8I4mr),
        );
        assert!(crate::families::mimo_v2::parse_full_kv("i4mr").is_err(), "i4mr stays refused everywhere");
        Ok(())
    }
}
