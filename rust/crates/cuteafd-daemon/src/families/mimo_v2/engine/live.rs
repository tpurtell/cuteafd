//! Local graph boundaries for MiMo Pro. Transport, taps and experts consume exact extents.
use super::*;
use crate::shared::decode_graph::{
    check_bucket_thresholds, padded_to, resolve_decode_graph_buckets, zero_waste_row_bucket,
    zero_waste_row_buckets, DecodeGraphBuckets, DecodeGraphState, LiveDecodeRequirements, ProjectionThreshold,
};
use cuteafd_ffi::{DecodeStepHeader, LiveDecodeAbiRequirements};

/// MiMo V2.6 Pro bucketed decode graphs have cleared the #300 qualification
/// (bitwise `on == off` 10/10 with drafts on and off, lossless C1/C5, and the
/// paired-median ABBA card bar), so `auto` binds the twins when the build
/// exports them on a graphed launch ([`live_requested`]).
pub(crate) const QUALIFIED: bool = true;

/// The mode MiMo resolves: `auto` on an unqualified build stays exact-row and
/// probes nothing.
pub(crate) fn effective_mode(requested: DecodeGraphBuckets) -> DecodeGraphBuckets {
    match requested {
        DecodeGraphBuckets::Auto if !QUALIFIED => DecodeGraphBuckets::Off,
        mode => mode,
    }
}

/// Whether this launch preloads and binds the MiMo `*_live` twins, decided
/// before any module loads because the preload, the admission charge and the
/// graph sites all follow it: an effective `on`, or a qualified `auto` on an
/// `eligible` launch (the build exports this geometry's twins and decode graphs
/// replay every layer, [`super::super::EngineArgs::binds_live_twins`]). A bound
/// launch resolves bucketed graphs or fails startup closed
/// ([`MimoEngine::resolve_buckets`]); `off` and an unbound `auto` never load a
/// twin module and keep dev's exact-row module set and launches.
pub(crate) fn live_requested(requested: DecodeGraphBuckets, eligible: bool) -> bool {
    match effective_mode(requested) {
        DecodeGraphBuckets::On => true,
        DecodeGraphBuckets::Auto => eligible,
        DecodeGraphBuckets::Off => false,
    }
}

/// Whether the program set exports the `*_live` twins of `family` (the V2.6 Pro
/// geometry only): the `mimo` live-rows namespace exports all of them or none.
pub(crate) fn twins_exported<'a>(family: &str, mut names: impl Iterator<Item = &'a str>) -> bool {
    family == "mimop" && names.any(|name| name == "mimop_norm_live")
}

/// The pure bucket decision: unqualified `auto` and `off` stay exact-row without
/// probing; `on` fails closed unless graphs capture (`--decode-graphs true` and a
/// non-zero reserve on some rank), `requirements` holds and the route thresholds
/// sit on the ladder.
pub(crate) fn resolve(requested: DecodeGraphBuckets, graphs: impl Into<DecodeGraphState>,
    requirements: impl FnOnce() -> LiveDecodeRequirements) -> Result<bool> {
    resolve_decode_graph_buckets("mimo_v2", effective_mode(requested), graphs,
        zero_waste_row_buckets(DECODE_ROWS), requirements, check_thresholds)
}

fn check_thresholds(buckets: &[usize]) -> Result<()> {
    check_bucket_thresholds(buckets, &[
        ProjectionThreshold { name: "MiMo W8 GEMV", skinny_rows: 8 },
        ProjectionThreshold { name: "MiMo W8 decode", skinny_rows: 16 },
        ProjectionThreshold { name: "MiMo output/router", skinny_rows: 32 },
        ProjectionThreshold { name: "MiMo decode capacity", skinny_rows: 64 },
    ])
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
    /// startup bound the twins (`bind`, [`live_requested`]).
    pub(crate) fn request_buckets(&mut self, mode: DecodeGraphBuckets, bind: bool) {
        self.bucket_mode = effective_mode(mode);
        self.bucketed = bind;
    }

    /// Resolves the requested mode through the shared resolver once experts,
    /// TP2 and the head split are placed. `on` fails closed on eager decode, a
    /// zero graph reserve on every rank (`policies`, as the cache attached), a
    /// non-Pro geometry, a non-resident layer, a missing `*_live` program or
    /// ABI symbol, or a route threshold off the ladder.
    pub(crate) fn resolve_buckets(&mut self,
        policies: &[cuteafd_loader::placement::graph_reserve::Resolved]) -> Result<()> {
        if self.bucket_mode != DecodeGraphBuckets::Off {
            tracing::info!(family = self.family, mode = ?self.bucket_mode, "MiMo decode graph buckets requested");
        }
        let graphs = DecodeGraphState::effective(self.decode_graphs, policies.iter().copied());
        // A bound launch resolves as `on`: its preload and graph sites are bucketed,
        // so it cannot fall back to exact-row graphs and fails closed instead. An
        // unbound launch resolves as `off` and keeps dev's exact-row graphs.
        let mode = if self.bucketed { DecodeGraphBuckets::On } else { DecodeGraphBuckets::Off };
        let auto = self.bucket_mode == DecodeGraphBuckets::Auto;
        let active = resolve(mode, graphs, || self.bucket_requirements()).map_err(|error| if auto {
            error.context("DECODE_GRAPH_BUCKETS=auto bound the MiMo *_live twins this build exports; \
                set DECODE_GRAPH_BUCKETS=off to run exact-row graphs")
        } else { error })?;
        ensure!(active == self.bucketed,
            "MiMo decode graph buckets resolved {active} after startup bound {}", self.bucketed);
        Ok(())
    }

    fn bucket_requirements(&self) -> LiveDecodeRequirements {
        if self.family != "mimop" {
            return LiveDecodeRequirements::ineligible("only the MiMo V2.6 Pro geometry exports live programs");
        }
        if !self.graphable() {
            return LiveDecodeRequirements::ineligible("decode graph needs resident layers and routed experts");
        }
        let mut required = std::collections::BTreeSet::new();
        for (index, l) in self.weights.layers.iter().enumerate() {
            let k = kind(l.attention);
            let tag = self.kv_cache.record_layout(l.attention).program_tag();
            for stem in [format!("{k}_qkv_projection_m64"), format!("{k}_qkv_post{tag}"),
                format!("{k}_attention{tag}_decode_m64"),
                if l.has("w_o_fp8") { "o_w8_m64".into() } else { "o_m64".into() }] {
                required.insert(self.program_name(&format!("mimo_{stem}_live"), l.split));
            }
            if l.dense {
                required.insert(self.program_name("mimo_ffn_m64_live", l.split));
            } else {
                required.insert(self.program_name("mimo_router_scores_live", false));
                if !self.tp2_layer(index) && !self.rtx_local_layer(index) && !self.expert_bf16_input(true) {
                    required.insert(self.program_name("mimo_expert_input_quant_live", false));
                }
            }
        }
        required.insert(self.program_name("mimo_norm_live", false));
        if self.peer.is_some() { required.insert(self.program_name("mimo_norm_head_split_live", false)); }
        let abi = LiveDecodeAbiRequirements {
            router_select: self.weights.layers.iter().any(|l| !l.dense),
            embed_gather_bf16: self.embedding.device_gather() && self.embedding.supports_live_gather(),
            ..Default::default()
        };
        let mut missing = self.library.missing_live_decode_abi(abi).into_iter().map(str::to_owned).collect::<Vec<_>>();
        for name in required {
            match self.programs.spec_optional(&name) {
                Ok(Some(spec)) if spec.pointers.last().map(String::as_str) == Some("live_rows_ptr")
                    && spec.geometry["live_rows"].as_bool() == Some(true) => (),
                Ok(Some(_)) => missing.push(format!("{name} has an incompatible live-row ABI")),
                Ok(None) => missing.push(name),
                Err(err) => missing.push(format!("{name}: {err:#}")),
            }
        }
        LiveDecodeRequirements::checked(Vec::new(), missing)
    }

    pub(super) fn graph_rows(&self, live: usize) -> usize {
        if self.bucketed { zero_waste_row_bucket(live, DECODE_ROWS) } else { live }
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
                self.attention_on(rank, ws, kv, layer, rows, "m64", tables)?;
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
            self.dense_ffn(rank, w, l, rows, "m64", true)
        } else {
            let bf16 = self.tp2_layer(index) || self.rtx_local_layer(index) || bf16_input;
            self.moe_front_on_accounted(rank, index, w, l, bucket, true, bf16, false)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_binds_eligible_launches_off_stays_exact_and_on_fails_closed() -> Result<()> {
        use cuteafd_loader::placement::graph_reserve::disabled;
        assert!(QUALIFIED);
        assert_eq!(effective_mode(DecodeGraphBuckets::Auto), DecodeGraphBuckets::Auto);
        assert_eq!(effective_mode(DecodeGraphBuckets::Off), DecodeGraphBuckets::Off);
        // `on` always binds the twins, qualified `auto` only on an eligible launch, `off` never.
        for eligible in [false, true] {
            assert!(live_requested(DecodeGraphBuckets::On, eligible));
            assert_eq!(live_requested(DecodeGraphBuckets::Auto, eligible), eligible);
            assert!(!live_requested(DecodeGraphBuckets::Off, eligible));
        }
        // Only the V2.6 Pro geometry exports twins; a build without the namespace has none.
        assert!(twins_exported("mimop", ["mimop_norm", "mimop_norm_live"].into_iter()));
        assert!(!twins_exported("mimop", ["mimop_norm", "mimop2_norm"].into_iter()));
        assert!(!twins_exported("mimof", ["mimof_norm", "mimop_norm_live"].into_iter()));
        // Unbound launches resolve as `off`: exact-row, nothing probed.
        let unprobed = || -> LiveDecodeRequirements { panic!("exact-row modes never probe live programs") };
        for graphs in [DecodeGraphState::Captured, DecodeGraphState::NoReserve, DecodeGraphState::Off] {
            assert!(!resolve(DecodeGraphBuckets::Off, graphs, unprobed)?);
        }
        let ready = || LiveDecodeRequirements::checked(Vec::new(), Vec::new());
        assert!(resolve(DecodeGraphBuckets::On, true, ready)?);
        let error = resolve(DecodeGraphBuckets::On, false, ready).unwrap_err().to_string();
        assert!(error.contains("--decode-graphs true"), "{error}");
        // A zero reserve on every rank runs decode eagerly: `on` must not report active.
        let zero = DecodeGraphState::effective(true, [disabled(0), disabled(1)]);
        let error = resolve(DecodeGraphBuckets::On, zero, ready).unwrap_err().to_string();
        assert!(error.contains("GPU_GRAPH_RESERVE"), "{error}");
        let missing = || LiveDecodeRequirements::checked(Vec::new(), vec!["mimop_norm_live".into()]);
        let error = resolve(DecodeGraphBuckets::On, true, missing).unwrap_err().to_string();
        assert!(error.contains("mimop_norm_live"), "{error}");
        let flash = || LiveDecodeRequirements::ineligible("only the MiMo V2.6 Pro geometry exports live programs");
        assert!(resolve(DecodeGraphBuckets::On, true, flash).is_err());
        Ok(())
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
            64, 64, 16384, 1, 1, embedding, MimoKvFormats::default(), MimoPrefillOutput::AllRows)?;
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
        check_thresholds(ladder)?;
        for edge in [8, 16, 32] {
            let crossed = ladder.iter().copied().filter(|&rung| rung != edge).collect::<Vec<_>>();
            assert!(check_thresholds(&crossed).is_err());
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
}
