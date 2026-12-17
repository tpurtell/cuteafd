//! Rank-local exact-row decode/verify graph executor (`glm5.decode_local`) with
//! graphed local/TP2 MoE FFN and one-layer-ahead Rank-1 pipelining (#2609).
//!
//! Every `PeerExchange` and `ContextExchange` push/wait runs on the host outside
//! `replay_on`, and whenever `replay_on` runs every queued wait on either GPU
//! already has its matching push queued on the peer. Each captured CUDA graph
//! is strictly single-device (`Scope::Local`, `spans_devices = false`), so
//! runtime lazy capture and cold-donor `cudaGraphExecUpdate` stay safe after
//! readiness (#1878, #2460) and match eager arithmetic bit for bit.

use super::*;

impl<'a> GlmEngine<'a> {
    fn local_rank_layer(&self, rank: usize, index: usize) -> Result<&GlmLayer<'a>> {
        if rank == 0 {
            Ok(&self.weights.layers[index])
        } else {
            Ok(&self.peer()?.layers[index])
        }
    }

    fn local_key(layer: usize, sub: u8, rows: usize, tables: &StepTables,
        reads_page_table: bool, previous: Previous, head: bool) -> GraphKey {
        GraphKey {
            layer,
            sub,
            rows,
            table_width: tables.table_width,
            table_stride: tables.table_stride,
            previous,
            head,
        }
        .normalized(reads_page_table)
    }

    /// Stage Rank 1's Phase-0 (`sub = 0`) attention and outgoing push for layer `index`
    /// one layer ahead of Rank 0, keeping every exchange push/wait outside capture and
    /// leaving zero unmatched waits during every `replay_on`.
    ///
    /// Precondition: for `index == 0`, Rank 0 has already queued `DIRECT`; for
    /// `index > 0`, Rank 0 has already queued `ffn[index - 1]` push.
    #[allow(clippy::too_many_arguments)]
    fn local_stage_rank1_attention(&self, index: usize, previous: Previous, w1: &Workspace<'_>,
        ranked: &RankedTables<'_>, actual_rows: usize, graph_rows: usize,
        header1: Option<cuteafd_ffi::DecodeStepHeaderDeviceRef>) -> Result<()> {
        let tables1 = &ranked[1];
        let layer1 = self.local_rank_layer(1, index)?;
        let exchange = self.exchange()?;
        let is_context = self.context_kv();
        let rows = Scalar::I32(graph_rows as i32);
        let graph_cap = decode_cap(graph_rows);

        if index == 0 {
            exchange.wait(1, DIRECT)?;
        } else {
            exchange.wait(1, slot(index - 1, true, 0))?;
        }

        let key1 = Self::local_key(index, 0, graph_rows, tables1, layer1.full_indexer, previous, false);
        self.replay_on(1, key1, || {
            let _live = header1.map(|ptr| self.enter_live_rows(1, ptr));
            if index == 0 {
                self.norm_full(1, w1, layer1.ptr("input_norm")?, 0, rows,
                    w1.delta.buffer.ptr, w1.delta.buffer.ptr)?;
            } else {
                let before = index - 1;
                let prev_layer = self.local_rank_layer(1, before)?;
                if self.tp2_layer(before) {
                    self.tp2_norm(1, w1, layer1.ptr("input_norm")?, before, 0, rows)?;
                } else {
                    let ffn = slot(before, true, 0);
                    let received = self.recv(1, ffn)?;
                    let (first, second) = if prev_layer.dense {
                        (w1.delta.buffer.ptr, received)
                    } else {
                        (received, w1.shared.buffer.ptr)
                    };
                    self.ffn_norm(1, before, 0, w1, prev_layer, layer1.ptr("input_norm")?,
                        rows, first, second)?;
                }
            }
            if is_context {
                self.context_local_produce_score(1, w1, index, layer1, rows, graph_rows, graph_cap, tables1)
            } else {
                self.attention_unit(1, w1, index, layer1, rows, graph_cap, ranked, 0)
            }
        })?;

        if is_context {
            let cslot = self.context_local_slot(index);
            self.context_local_push_query(1, w1, index, cslot, actual_rows)?;
            if layer1.full_indexer {
                self.context_local_push_candidates(1, cslot, actual_rows)?;
            }
        } else {
            self.publish_projection(1, index, 0, w1, layer1, "o", actual_rows)?;
        }
        Ok(())
    }

    /// Rank-local decode/verify layers (`glm5.decode_local`, `Scope::Local`), supporting both
    /// exact-row graphs (`bucketed == false`) and zero-waste `*d_live_rows` bucketed decode graphs
    /// (`bucketed == true`, `[1, 4, 8, 16, 32, 48, 64]`).
    ///
    /// Under `bucketed == true`:
    /// - Captured rank-local segments run with `graph_rows = bucket_rows` and an active
    ///   `DecodeStepHeader.live_rows` pointer (`enter_live_rows`), so padded rows execute zero
    ///   wasted compute or KV/index/route writes.
    /// - Single-GPU (`w1.is_none()`) captures row-independent Spark reply reduction
    ///   (`ReplyReduction::launch`, when `graph_rows <= reduction.capacity()`) inside each
    ///   non-tapped layer's `sub = 0` graph (with `waves.consumed` published right after replay;
    ///   rows `t..graph_rows` written to `w.delta` are ignored by the `*d_live_rows`-guarded
    ///   `input_norm` that follows).
    /// - All `PeerExchange` / `ContextExchange` pushes and waits, drafter taps, LM head
    ///   (including ML4 `cuda_logits_softcap_f32_async`), greedy selection (`ExactRowOutsideGraph`),
    ///   onboarded `Whole`/`TP2` routed experts, `waves.consumed`, and tapped/tail/2-GPU Spark
    ///   reductions run outside capture at exact `actual_rows`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn decode_layers_local(&self, w: &Workspace<'_>, w1: Option<&Workspace<'_>>,
        ranked: &RankedTables<'_>, actual_rows: usize, bucket_rows: usize, bucketed: bool,
        experts: &mut Option<(&mut SparkLink<'_>, &tokio::runtime::Runtime)>,
        gather: bool, head: bool) -> Result<()> {
        let tables = &ranked[0];
        let t = actual_rows;
        let graph_rows = if bucketed { bucket_rows } else { t };
        let exact_rows = Scalar::I32(t as i32);
        let graph_scalar = Scalar::I32(graph_rows as i32);
        let graph_cap = decode_cap(graph_rows);
        let exact_cap = decode_cap(t);
        let layers = &self.weights.layers;
        let bytes = t * self.cfg.hidden * 2;
        let header0 = if bucketed { Some(w.step_header_ref()?) } else { None };
        let header1 = match (bucketed, w1) {
            (true, Some(w1)) => Some(w1.step_header_ref()?),
            _ => None,
        };

        // Single-GPU path: 100% rank-0 local.
        let Some(w1) = w1 else {
            let gather_in_graph = gather && (!bucketed || self.embedding.supports_live_gather());
            if gather && !gather_in_graph && !layers.is_empty() {
                // SAFETY: `ids` holds `t` token ids; `h` holds `t` rows on GPU 0's stream.
                unsafe {
                    self.embedding.gather(w.ids.buffer.ptr, std::ptr::null(), t, 1,
                        std::ptr::null(), w.h.buffer.ptr, None,
                        RankDevice { device: self.device, stream: self.stream })?;
                }
            }
            let reduction = match (experts.as_mut(), &self.skip) {
                (_, Some(_)) | (None, None) => None,
                (Some((transport, _)), None) => {
                    let waves = transport.exchange()?;
                    ensure!(waves.waves() == 1, "GLM decode graphs bake one return slot's planes");
                    let r = waves.reduction(0)?;
                    if !bucketed || graph_rows <= r.capacity() { Some(r) } else { None }
                }
            };
            let mut previous = Previous::First;
            for index in 0..=layers.len() {
                let layer = layers.get(index);
                if bucketed {
                    let Some(layer) = layer else {
                        // ExactRowOutsideGraph: reduce pending Spark planes (if any), final norm,
                        // last tap, LM head (+ ML4 softcap), and greedy selection run outside
                        // bucketed capture at exact `t` rows.
                        if let Previous::Planes(_) = previous {
                            let (transport, _) = experts.as_mut()
                                .context("bucketed Spark tail reduction requires Spark transport")?;
                            // SAFETY: slot 0 landed on GPU 0's stream; shared and delta are live views.
                            unsafe {
                                transport.exchange()?.reduce(0, w.shared.buffer.ptr.cast(),
                                    w.delta.buffer.ptr.cast(), t, self.stream)?;
                            }
                        }
                        let deltas = if matches!(previous, Previous::First) { 0 } else { 1 };
                        self.run(&self.family_program("norm"), &[("residual", w.h.buffer.ptr),
                            ("delta0", w.delta.buffer.ptr), ("delta1", w.delta.buffer.ptr),
                            ("weight", self.weights.norm.buffer.ptr), ("out", w.x.buffer.ptr)],
                            &[exact_rows, Scalar::I32(deltas)])?;
                        if let (Some(drafter), Some(prev)) = (&self.drafter, index.checked_sub(1)) {
                            drafter.tap(prev, w.h.buffer.ptr, 0, t)?;
                        }
                        if head {
                            self.launch_head(w, t, t)?;
                            self.select_greedy(w, t)?;
                        }
                        break;
                    };
                    // `w.h` is overwritten in place by `post_norm`; on the ~5 drafter-tapped
                    // layers, keep the drafter tap strictly outside bucketed capture
                    // (`ExactRowOutsideGraph`): reduce any pending Spark planes at exact `t`,
                    // run the 1-node `input_norm` + exact-row tap eagerly, then capture
                    // `attention + post_norm + ffn/moe_front` as `sub = 1` at `graph_rows`.
                    let tapped_prev = index.checked_sub(1).is_some_and(|prev| {
                        self.drafter.as_ref().is_some_and(|d| d.cfg.taps.contains(&prev))
                    });
                    if tapped_prev {
                        if let Previous::Planes(_) = previous {
                            let (transport, _) = experts.as_mut()
                                .context("bucketed Spark tap reduction requires Spark transport")?;
                            // SAFETY: slot 0 landed on GPU 0's stream; shared and delta are live views.
                            unsafe {
                                transport.exchange()?.reduce(0, w.shared.buffer.ptr.cast(),
                                    w.delta.buffer.ptr.cast(), t, self.stream)?;
                            }
                        }
                        let deltas = if matches!(previous, Previous::First) { 0 } else { 1 };
                        self.run(&self.family_program("norm"), &[("residual", w.h.buffer.ptr),
                            ("delta0", w.delta.buffer.ptr), ("delta1", w.delta.buffer.ptr),
                            ("weight", layer.ptr("input_norm")?), ("out", w.x.buffer.ptr)],
                            &[exact_rows, Scalar::I32(deltas)])?;
                        if let Some(drafter) = &self.drafter {
                            drafter.tap(index - 1, w.h.buffer.ptr, 0, t)?;
                        }
                    }
                    let sub = u8::from(tapped_prev);
                    let key_prev = if tapped_prev { Previous::Delta } else { previous };
                    let key = Self::local_key(index, sub, graph_rows, tables,
                        layer.full_indexer, key_prev, false);
                    {
                        let _range = crate::shared::probe::verify_timing::range(Some(self.library), || {
                            if layer.dense { format!("L{index} attention+dense") }
                            else if self.local_layer(index) { format!("L{index} attention+local_moe") }
                            else { format!("L{index} attention+router") }
                        });
                        self.replay_on(0, key, || {
                            let _live = header0.map(|ptr| self.enter_live_rows(0, ptr));
                            if !tapped_prev {
                                if let Previous::Planes(_) = previous {
                                    // SAFETY: landed decode slot 0 and workspace outlive graph replay;
                                    // `ReplyReduction::launch` is row-independent across `[0..graph_rows)`
                                    // and `graph_rows <= reduction.capacity()`.
                                    unsafe {
                                        reduction.as_ref().context("bucketed Spark reduction")?
                                            .launch(self.library, w.shared.buffer.ptr.cast(),
                                                w.delta.buffer.ptr.cast(), graph_rows, self.stream)?;
                                    }
                                }
                                if index == 0 && gather_in_graph {
                                    // SAFETY: `ids` holds `t` ids, `h` holds `graph_rows` rows, and
                                    // `header0` points to GPU 0's `DecodeStepHeader.live_rows`.
                                    unsafe {
                                        self.embedding.gather_live(w.ids.buffer.ptr, std::ptr::null(),
                                            graph_rows, 1, std::ptr::null(), w.h.buffer.ptr,
                                            header0.context("bucketed gather live_rows_ptr")?.live_rows_ptr(),
                                            RankDevice { device: self.device, stream: self.stream })?;
                                    }
                                }
                                let deltas = if matches!(previous, Previous::First) { 0 } else { 1 };
                                self.run(&self.family_program("norm"), &[("residual", w.h.buffer.ptr),
                                    ("delta0", w.delta.buffer.ptr), ("delta1", w.delta.buffer.ptr),
                                    ("weight", layer.ptr("input_norm")?), ("out", w.x.buffer.ptr)],
                                    &[graph_scalar, Scalar::I32(deltas)])?;
                            }
                            self.attention_unit(0, w, index, layer, graph_scalar, graph_cap, ranked, 0)?;
                            self.run(&self.family_program("norm"), &[("residual", w.h.buffer.ptr),
                                ("delta0", w.delta.buffer.ptr), ("delta1", w.delta.buffer.ptr),
                                ("weight", layer.ptr("post_norm")?), ("out", w.x.buffer.ptr)],
                                &[graph_scalar, Scalar::I32(1)])?;
                            if layer.dense {
                                self.ffn(w, layer, self.cfg.dense_intermediate, graph_cap, w.delta.buffer.ptr, graph_scalar)
                            } else {
                                self.moe_front(index, w, layer, graph_rows, graph_cap)
                            }
                        })?;
                    }
                    if !tapped_prev {
                        if let (Previous::Planes(_), None, Some((transport, _))) = (previous, &self.skip, experts.as_mut()) {
                            transport.exchange()?.consumed(0, self.stream)?;
                        }
                    }
                    previous = if layer.dense {
                        Previous::Delta
                    } else if self.local_layer(index) {
                        // Whole routed experts run outside bucketed capture at exact `t` rows.
                        self.whole_ffn_local(index, w, t, exact_cap)?;
                        Previous::Delta
                    } else if self.skip.is_some() {
                        let ranks = self.moe_skip(w, index, layer, t, exact_cap)?;
                        self.reduce(self.skip.as_ref().context("skip intake")?.pointers(), w, ranks, t)?;
                        Previous::Delta
                    } else {
                        let _range = crate::shared::probe::verify_timing::range(Some(self.library),
                            || format!("L{index} experts exchange {t}/{t}"));
                        let (transport, _) = experts.as_mut()
                            .with_context(|| format!("layer {index} is an MoE layer; pass Spark peers for its routed experts"))?;
                        let waves = transport.exchange()?;
                        if t <= self.spark_decode_rows && reduction.is_some() {
                            let wave_slot = self.moe_exchange(w, index, layer, t, exact_cap, true, waves)?;
                            ensure!(wave_slot == 0, "GLM decode graphs bake return slot 0");
                            Previous::Planes(waves.ranks())
                        } else if t <= self.spark_decode_rows {
                            let wave_slot = self.moe_exchange(w, index, layer, t, exact_cap, true, waves)?;
                            // SAFETY: the wave landed on GPU 0's stream; shared and delta are live views.
                            unsafe {
                                waves.reduce(wave_slot, w.shared.buffer.ptr.cast(),
                                    w.delta.buffer.ptr.cast(), t, self.stream)?;
                            }
                            Previous::Delta
                        } else {
                            self.moe_exchange_and_reduce(w, index, layer, t, exact_cap, true, waves)?;
                            Previous::Delta
                        }
                    };
                    crate::shared::console::layer_mark(index);
                    continue;
                }
                let segment = || -> Result<()> {
                    if index == 0 && gather_in_graph {
                        // SAFETY: the step's ids are in `ids` before replay; `h` holds its rows.
                        unsafe {
                            self.embedding.gather(w.ids.buffer.ptr, std::ptr::null(), t, 1,
                                std::ptr::null(), w.h.buffer.ptr, None,
                                RankDevice { device: self.device, stream: self.stream })?;
                        }
                    }
                    if let Previous::Planes(ranks) = previous {
                        if let Some(reduction) = &reduction {
                            // SAFETY: landed decode slot and workspace outlive graph replay.
                            unsafe {
                                reduction.launch(self.library, w.shared.buffer.ptr.cast(),
                                    w.delta.buffer.ptr.cast(), t, self.stream)?;
                            }
                        } else {
                            self.reduce(self.skip.as_ref().context("skip intake")?.pointers(), w, ranks, t)?;
                        }
                    }
                    let weight = match layer {
                        Some(layer) => layer.ptr("input_norm")?,
                        None => self.weights.norm.buffer.ptr,
                    };
                    let deltas = if matches!(previous, Previous::First) { 0 } else { 1 };
                    self.run(&self.family_program("norm"), &[("residual", w.h.buffer.ptr),
                        ("delta0", w.delta.buffer.ptr), ("delta1", w.delta.buffer.ptr),
                        ("weight", weight), ("out", w.x.buffer.ptr)],
                        &[exact_rows, Scalar::I32(deltas)])?;
                    if let (Some(drafter), Some(prev)) = (&self.drafter, index.checked_sub(1)) {
                        drafter.tap(prev, w.h.buffer.ptr, 0, t)?;
                    }
                    let Some(layer) = layer else {
                        if head {
                            self.launch_head(w, t, t)?;
                            self.select_greedy(w, t)?;
                        }
                        return Ok(());
                    };
                    self.attention_unit(0, w, index, layer, exact_rows, exact_cap, ranked, 0)?;
                    self.run(&self.family_program("norm"), &[("residual", w.h.buffer.ptr),
                        ("delta0", w.delta.buffer.ptr), ("delta1", w.delta.buffer.ptr),
                        ("weight", layer.ptr("post_norm")?), ("out", w.x.buffer.ptr)],
                        &[exact_rows, Scalar::I32(1)])?;
                    if layer.dense {
                        self.ffn(w, layer, self.cfg.dense_intermediate, exact_cap, w.delta.buffer.ptr, exact_rows)
                    } else if self.local_layer(index) {
                        self.moe_front(index, w, layer, t, exact_cap)?;
                        self.whole_ffn_local(index, w, t, exact_cap)
                    } else {
                        self.moe_front(index, w, layer, t, exact_cap)
                    }
                };
                let key = Self::local_key(index, 0, t, tables,
                    layer.is_some_and(|l| l.full_indexer), previous, head && layer.is_none());
                {
                    let _range = crate::shared::probe::verify_timing::range(Some(self.library), || match layer {
                        Some(layer) if layer.dense => format!("L{index} attention+dense"),
                        Some(_) if self.local_layer(index) => format!("L{index} attention+local_moe"),
                        Some(_) => format!("L{index} attention+router"),
                        None => "head".into(),
                    });
                    if layer.is_none() && !head {
                        segment()?;
                    } else {
                        self.replay_on(0, key, segment)?;
                    }
                }
                if let (Previous::Planes(_), None, Some((transport, _))) = (previous, &self.skip, experts.as_mut()) {
                    transport.exchange()?.consumed(0, self.stream)?;
                }
                previous = match layer {
                    None => break,
                    Some(layer) if layer.dense || self.local_layer(index) => Previous::Delta,
                    Some(layer) if self.skip.is_some() => Previous::Planes(
                        self.moe_skip(w, index, layer, t, exact_cap)?),
                    Some(layer) => {
                        let _range = crate::shared::probe::verify_timing::range(Some(self.library),
                            || format!("L{index} experts exchange {t}/{t}"));
                        let (transport, _) = experts.as_mut()
                            .with_context(|| format!("layer {index} is an MoE layer; pass Spark peers for its routed experts"))?;
                        let waves = transport.exchange()?;
                        if t <= self.spark_decode_rows {
                            self.moe_exchange(w, index, layer, t, exact_cap, true, waves)?;
                            Previous::Planes(waves.ranks())
                        } else {
                            self.moe_exchange_and_reduce(w, index, layer, t, exact_cap, true, waves)?;
                            Previous::Delta
                        }
                    }
                };
                crate::shared::console::layer_mark(index);
            }
            return Ok(());
        };

        // Two-GPU rank-local pipelined path (`heads` / `context`).
        let exchange = self.exchange()?;
        let is_context = self.context_kv();
        if !layers.is_empty() {
            if gather {
                // SAFETY: `ids` holds `t` token ids; `h` holds `t` rows on GPU 0's stream.
                unsafe {
                    self.embedding.gather(w.ids.buffer.ptr, std::ptr::null(), t, 1,
                        std::ptr::null(), w.h.buffer.ptr, None,
                        RankDevice { device: self.device, stream: self.stream })?;
                }
            }
            exchange.push_to(0, DIRECT, w.h.buffer.ptr, w1.h.buffer.ptr, bytes)?;
            self.local_stage_rank1_attention(0, Previous::First, w1, ranked, t, graph_rows, header1)?;
        }

        let mut prev_r0 = Previous::First;
        for index in 0..layers.len() {
            let layer0 = &layers[index];
            let layer1 = self.local_rank_layer(1, index)?;
            let last = index + 1 == layers.len();
            let att_slot = slot(index, false, 0);
            let ffn_slot = slot(index, true, 0);

            // 1. Rank 0 Phase 0 (`sub = 0`): wait for prev FFN (Rank 1 already pushed it) and run attention.
            if let Some(before) = index.checked_sub(1) {
                exchange.wait(0, slot(before, true, 0))?;
            }
            let key0 = Self::local_key(index, 0, graph_rows, tables, layer0.full_indexer, prev_r0, false);
            self.replay_on(0, key0, || {
                let _live = header0.map(|ptr| self.enter_live_rows(0, ptr));
                if index == 0 {
                    self.norm_full(0, w, layer0.ptr("input_norm")?, 0, graph_scalar,
                        w.delta.buffer.ptr, w.delta.buffer.ptr)?;
                } else {
                    let before = index - 1;
                    if self.tp2_layer(before) {
                        self.tp2_norm(0, w, layer0.ptr("input_norm")?, before, 0, graph_scalar)?;
                    } else {
                        let prev_ffn = slot(before, true, 0);
                        self.ffn_norm(0, before, 0, w, &layers[before], layer0.ptr("input_norm")?,
                            graph_scalar, w.delta.buffer.ptr, self.recv(0, prev_ffn)?)?;
                    }
                    if !bucketed {
                        if let Some(drafter) = &self.drafter {
                            drafter.tap(before, w.h.buffer.ptr, 0, t)?;
                        }
                    }
                }
                if is_context {
                    self.context_local_produce_score(0, w, index, layer0, graph_scalar, graph_rows, graph_cap, tables)
                } else {
                    self.attention_unit(0, w, index, layer0, graph_scalar, graph_cap, ranked, 0)
                }
            })?;
            // Under bucketed capture (`ExactRowOutsideGraph`), `sub = 0` never modifies `w.h`
            // after `input_norm`, so tapping `w.h` right after `sub = 0` at exact `t` rows is
            // bit-identical and avoids splitting the segment.
            if bucketed {
                if let (Some(drafter), Some(before)) = (&self.drafter, index.checked_sub(1)) {
                    drafter.tap(before, w.h.buffer.ptr, 0, t)?;
                }
            }

            // 2. Finish attention exchange (Rank 1 already pushed query/candidates or `o`).
            if is_context {
                let cslot = self.context_local_slot(index);
                self.context_local_push_query(0, w, index, cslot, t)?;
                if layer0.full_indexer {
                    self.context_local_push_candidates(0, cslot, t)?;

                    let (ps1, pi1) = self.context_local_wait_candidates(1, cslot)?;
                    let aq1 = self.context_local_wait_query(1, cslot)?;
                    let key1 = Self::local_key(index, 1, graph_rows, &ranked[1], true, Previous::First, false);
                    self.replay_on(1, key1, || {
                        let _live = header1.map(|ptr| self.enter_live_rows(1, ptr));
                        self.context_local_merge_and_partials(1, w1, index, graph_scalar, graph_rows, graph_cap, &ranked[1], ps1, pi1, aq1)
                    })?;
                    self.context_local_push_partial(1, cslot, t)?;

                    let (ps0, pi0) = self.context_local_wait_candidates(0, cslot)?;
                    let aq0 = self.context_local_wait_query(0, cslot)?;
                    let key0 = Self::local_key(index, 1, graph_rows, tables, true, Previous::First, false);
                    self.replay_on(0, key0, || {
                        let _live = header0.map(|ptr| self.enter_live_rows(0, ptr));
                        self.context_local_merge_and_partials(0, w, index, graph_scalar, graph_rows, graph_cap, tables, ps0, pi0, aq0)
                    })?;
                    self.context_local_push_partial(0, cslot, t)?;
                } else {
                    // Shared-indexer layer: overlap peer partial P2P with own partial compute
                    // (two kernels total, avoids <=2-node GRAPH_TOO_SMALL; runs eagerly at exact `t`).
                    let aq1 = self.context_local_wait_query(1, cslot)?;
                    self.context_local_partial(1, w1, index, exact_rows, t, exact_cap, aq1, 0)?;
                    self.context_local_push_partial(1, cslot, t)?;
                    self.context_local_partial(1, w1, index, exact_rows, t, exact_cap, aq1, 1)?;

                    let aq0 = self.context_local_wait_query(0, cslot)?;
                    self.context_local_partial(0, w, index, exact_rows, t, exact_cap, aq0, 1)?;
                    self.context_local_push_partial(0, cslot, t)?;
                    self.context_local_partial(0, w, index, exact_rows, t, exact_cap, aq0, 0)?;
                }

                // Multi-kernel o_proj (K6/K8/native) exceeds 2 nodes and captures cleanly.
                let graph_combine = layer0.core.contains_key("o")
                    || layer0.attention_native.contains_key("o")
                    || !layer0.native_projections.is_empty();
                let recv1 = self.context_local_wait_partial(1, cslot)?;
                if graph_combine {
                    let key1 = Self::local_key(index, 2, graph_rows, &ranked[1], false, Previous::First, false);
                    self.replay_on(1, key1, || {
                        let _live = header1.map(|ptr| self.enter_live_rows(1, ptr));
                        self.context_local_combine_out(1, w1, layer1, graph_scalar, graph_rows, graph_cap, recv1)
                    })?;
                } else {
                    self.context_local_combine_out(1, w1, layer1, exact_rows, t, exact_cap, recv1)?;
                }
                self.publish_projection(1, index, 0, w1, layer1, "o", t)?;

                let recv0 = self.context_local_wait_partial(0, cslot)?;
                if graph_combine {
                    let key0 = Self::local_key(index, 2, graph_rows, tables, false, Previous::First, false);
                    self.replay_on(0, key0, || {
                        let _live = header0.map(|ptr| self.enter_live_rows(0, ptr));
                        self.context_local_combine_out(0, w, layer0, graph_scalar, graph_rows, graph_cap, recv0)
                    })?;
                } else {
                    self.context_local_combine_out(0, w, layer0, exact_rows, t, exact_cap, recv0)?;
                }
                self.publish_projection(0, index, 0, w, layer0, "o", t)?;
            } else {
                self.publish_projection(0, index, 0, w, layer0, "o", t)?;
            }

            // 3. Post-attention + FFN + FFN pushes (Rank 1 first so GPU 1 stays ahead of GPU 0).
            if layer0.dense {
                exchange.wait(1, att_slot)?;
                let key1 = Self::local_key(index, 3, graph_rows, &ranked[1], false, Previous::First, false);
                self.replay_on(1, key1, || {
                    let _live = header1.map(|ptr| self.enter_live_rows(1, ptr));
                    self.projection_norm(1, index, 0, w1, layer1, "o", layer1.ptr("post_norm")?,
                        graph_scalar, w1.delta.buffer.ptr, self.recv(1, att_slot)?)?;
                    self.ffn_on(1, w1, layer1, self.cfg.dense_intermediate, graph_cap, w1.delta.buffer.ptr, graph_scalar)
                })?;
                self.publish_projection(1, index, 0, w1, layer1, "down", t)?;

                exchange.wait(0, att_slot)?;
                let key0 = Self::local_key(index, 3, graph_rows, tables, false, Previous::First, false);
                self.replay_on(0, key0, || {
                    let _live = header0.map(|ptr| self.enter_live_rows(0, ptr));
                    self.projection_norm(0, index, 0, w, layer0, "o", layer0.ptr("post_norm")?,
                        graph_scalar, w.delta.buffer.ptr, self.recv(0, att_slot)?)?;
                    self.ffn(w, layer0, self.cfg.dense_intermediate, graph_cap, w.delta.buffer.ptr, graph_scalar)
                })?;
                if !last {
                    self.publish_projection(0, index, 0, w, layer0, "down", t)?;
                }
            } else if self.tp2_layer(index) && self.tp2_routes_replicated() {
                let pair = self.tp2.as_ref().context("TP2 experts")?;
                exchange.wait(1, att_slot)?;
                let key1 = Self::local_key(index, 3, graph_rows, &ranked[1], false, Previous::First, false);
                self.replay_on(1, key1, || {
                    let _live = header1.map(|ptr| self.enter_live_rows(1, ptr));
                    self.projection_norm(1, index, 0, w1, layer1, "o", layer1.ptr("post_norm")?,
                        graph_scalar, w1.delta.buffer.ptr, self.recv(1, att_slot)?)?;
                    self.shared_on_local(1, index, w1, layer1, graph_scalar, graph_cap)?;
                    self.moe_front_on(1, index, w1, layer1, graph_rows, graph_cap)?;
                    if !bucketed {
                        self.tp2_rank_local(pair, 1, index, 0, w1, t)?;
                    }
                    Ok(())
                })?;
                if bucketed {
                    self.tp2_rank_local(pair, 1, index, 0, w1, t)?;
                }
                self.tp2_publish(pair, 1, index, 0, w1, t)?;

                exchange.wait(0, att_slot)?;
                let key0 = Self::local_key(index, 3, graph_rows, tables, false, Previous::First, false);
                self.replay_on(0, key0, || {
                    let _live = header0.map(|ptr| self.enter_live_rows(0, ptr));
                    self.projection_norm(0, index, 0, w, layer0, "o", layer0.ptr("post_norm")?,
                        graph_scalar, w.delta.buffer.ptr, self.recv(0, att_slot)?)?;
                    self.moe_front_on(0, index, w, layer0, graph_rows, graph_cap)?;
                    self.shared_on_local(0, index, w, layer0, graph_scalar, graph_cap)?;
                    if !bucketed {
                        self.tp2_rank_local(pair, 0, index, 0, w, t)?;
                    }
                    Ok(())
                })?;
                if bucketed {
                    self.tp2_rank_local(pair, 0, index, 0, w, t)?;
                }
                if !last {
                    self.tp2_publish(pair, 0, index, 0, w, t)?;
                }
            } else if self.tp2_layer(index) {
                // Broadcast-route or route-checking TP2 fallback (eager at exact `t` rows).
                exchange.wait(0, att_slot)?;
                exchange.wait(1, att_slot)?;
                self.projection_norm(0, index, 0, w, layer0, "o", layer0.ptr("post_norm")?,
                    exact_rows, w.delta.buffer.ptr, self.recv(0, att_slot)?)?;
                self.projection_norm(1, index, 0, w1, layer1, "o", layer1.ptr("post_norm")?,
                    exact_rows, w1.delta.buffer.ptr, self.recv(1, att_slot)?)?;
                self.moe_front(index, w, layer0, t, exact_cap)?;
                self.shared_on(1, index, w1, layer1, exact_rows, exact_cap)?;
                self.tp2_pair(index, 0, w, w1, t, exact_cap)?;
            } else {
                // Spark or skip MoE: Rank 1 finishes shared FFN & pushes immediately,
                // while Rank 0 runs router + Spark exchange + reduction.
                exchange.wait(1, att_slot)?;
                let key1 = Self::local_key(index, 3, graph_rows, &ranked[1], false, Previous::First, false);
                self.replay_on(1, key1, || {
                    let _live = header1.map(|ptr| self.enter_live_rows(1, ptr));
                    self.projection_norm(1, index, 0, w1, layer1, "o", layer1.ptr("post_norm")?,
                        graph_scalar, w1.delta.buffer.ptr, self.recv(1, att_slot)?)?;
                    self.shared_on_local(1, index, w1, layer1, graph_scalar, graph_cap)
                })?;
                exchange.push(1, ffn_slot, w1.shared.buffer.ptr, bytes)?;
                if !last {
                    if let Some(l2) = self.peer()?.l2.as_ref() {
                        self.on(1, || l2.issue(self.library, index, self.stream_of(1)))?;
                    }
                }

                exchange.wait(0, att_slot)?;
                let key0 = Self::local_key(index, 3, graph_rows, tables, false, Previous::First, false);
                self.replay_on(0, key0, || {
                    let _live = header0.map(|ptr| self.enter_live_rows(0, ptr));
                    self.projection_norm(0, index, 0, w, layer0, "o", layer0.ptr("post_norm")?,
                        graph_scalar, w.delta.buffer.ptr, self.recv(0, att_slot)?)?;
                    self.moe_front(index, w, layer0, graph_rows, graph_cap)
                })?;
                if self.skip.is_some() {
                    let ranks = self.moe_skip(w, index, layer0, t, exact_cap)?;
                    self.reduce(self.skip.as_ref().context("skip intake")?.pointers(), w, ranks, t)?;
                } else {
                    let _range = crate::shared::probe::verify_timing::range(Some(self.library),
                        || format!("L{index} experts exchange {t}/{t}"));
                    let (transport, _) = experts.as_mut()
                        .with_context(|| format!("layer {index} is an MoE layer; pass Spark peers for its routed experts"))?;
                    let waves = transport.exchange()?;
                    if t <= self.spark_decode_rows {
                        let wave_slot = self.moe_exchange(w, index, layer0, t, exact_cap, true, waves)?;
                        // SAFETY: the wave landed on GPU 0's stream; shared and delta are live views.
                        unsafe {
                            waves.reduce(wave_slot, w.shared.buffer.ptr.cast(),
                                w.delta.buffer.ptr.cast(), t, self.stream)?;
                        }
                    } else {
                        self.moe_exchange_and_reduce(w, index, layer0, t, exact_cap, true, waves)?;
                    }
                }
                if !last {
                    exchange.push(0, ffn_slot, w.delta.buffer.ptr, bytes)?;
                }
            }

            // 4. Pipeline Rank 1 one layer ahead: Rank 0 has already queued `ffn[index]`.
            let next_prev = if layer0.dense || self.tp2_layer(index) {
                Previous::Delta
            } else {
                Previous::Planes(0)
            };
            if !last {
                self.local_stage_rank1_attention(index + 1, next_prev, w1, ranked, t, graph_rows, header1)?;
            }
            prev_r0 = next_prev;
            crate::shared::console::layer_mark(index);
        }

        // 5. Terminal tail on Rank 0: wait for Rank 1's last FFN push, run final norm + tap + head.
        if let Some(last) = layers.len().checked_sub(1) {
            exchange.wait(0, slot(last, true, 0))?;
        }
        let tail_key = Self::local_key(layers.len(), 0, t, tables, false, prev_r0, head);
        let tail_segment = || -> Result<()> {
            if let Some(last) = layers.len().checked_sub(1) {
                if self.tp2_layer(last) {
                    self.tp2_norm(0, w, self.weights.norm.buffer.ptr, last, 0, exact_rows)?;
                } else {
                    let last_ffn = slot(last, true, 0);
                    self.ffn_norm(0, last, 0, w, &layers[last], self.weights.norm.buffer.ptr,
                        exact_rows, w.delta.buffer.ptr, self.recv(0, last_ffn)?)?;
                }
                if let Some(drafter) = &self.drafter {
                    drafter.tap(last, w.h.buffer.ptr, 0, t)?;
                }
            } else {
                self.norm_full(0, w, self.weights.norm.buffer.ptr, 0, exact_rows,
                    w.delta.buffer.ptr, w.delta.buffer.ptr)?;
            }
            if head {
                self.launch_head(w, t, t)?;
                self.select_greedy(w, t)?;
            }
            Ok(())
        };
        // Under bucketed capture (`ExactRowOutsideGraph`), final norm + tap + LM head (+ ML4
        // softcap) + greedy selection always run outside capture at exact `t` rows.
        if bucketed || !head {
            tail_segment()?;
        } else {
            self.replay_on(0, tail_key, tail_segment)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::shared::peer_split::order::{self, host::{check_host, HostSchedule}};

    #[test]
    fn local_decode_captures_contain_no_peer_or_context_exchanges() {
        let source = include_str!("local_graph.rs");
        let body = source.split_once("#[cfg(test)]").unwrap().0;
        let mut count = 0usize;
        for part in body.split("self.replay_on(").skip(1) {
            let Some((_, after_arrow)) = part.split_once("|| {") else { continue };
            count += 1;
            let closure = after_arrow.split_once("})?;").unwrap().0;
            for forbidden in [
                "exchange.push", "exchange.wait", "exchange.push_to", "publish_projection",
                "tp2_publish", "tp2_pair", "push_query", "wait_query", "push_candidates",
                "wait_candidates", "push_partial", "wait_partial", "meet_shared_core",
                "core_zero_shared", "shared_on(", "moe_exchange", "moe_skip",
            ] {
                assert!(!closure.contains(forbidden),
                    "rank-local capture closure #{count} unexpectedly contains {forbidden}");
            }
        }
        assert!(count >= 10, "expected rank-local inline replay_on sites in local_graph.rs, found {count}");
        assert!(!body.contains("split_core_down"),
            "MoE local decode graph must keep each rank's shared partial in w.shared without split_core_down");
    }

    #[test]
    fn single_gpu_bucketed_captures_spark_reduction_and_keeps_drafter_tap_outside() {
        let source = include_str!("local_graph.rs");
        let body = source.split_once("#[cfg(test)]").unwrap().0;
        let single_gpu = body.split_once("let Some(w1) = w1 else {").unwrap().1
            .split_once("return Ok(());").unwrap().0;
        let bucketed = single_gpu.split_once("if bucketed {").unwrap().1
            .split_once("let segment = || -> Result<()>").unwrap().0;
        let before_replay = bucketed.split_once("self.replay_on(0, key, || {").unwrap().0;
        let closure = bucketed.split_once("self.replay_on(0, key, || {").unwrap().1
            .split_once("\n                        })?;").unwrap().0;
        let after_replay = bucketed.split_once("\n                        })?;").unwrap().1;
        // ExactRowOutsideGraph: drafter tap runs eagerly outside capture at exact `t` rows
        // (with eager Spark plane reduction before input_norm when the tapped layer was Spark MoE).
        assert!(before_replay.contains("if tapped_prev {"),
            "single-GPU bucketed must split sub=1 to keep drafter taps ExactRowOutsideGraph");
        assert!(before_replay.contains("drafter.tap(index - 1, w.h.buffer.ptr, 0, t)?"),
            "single-GPU bucketed drafter tap must run outside capture at exact t rows");
        assert!(before_replay.contains("bucketed Spark tap reduction requires Spark transport"),
            "tapped_prev must reduce pending Spark planes before eager input_norm + tap");
        assert!(!closure.contains("drafter.tap("),
            "single-GPU bucketed replay_on must not capture drafter.tap under ExactRowOutsideGraph");
        // Non-tapped sub=0 captures row-independent Spark reply reduction, with `consumed` outside capture.
        assert!(closure.contains("reduction.as_ref()") && closure.contains(".launch("),
            "single-GPU bucketed replay_on must capture Spark reply reduction");
        assert!(after_replay.contains("if !tapped_prev {")
            && after_replay.contains("transport.exchange()?.consumed(0, self.stream)?"),
            "single-GPU bucketed path must publish slot 0 consumption outside capture only when not eagerly reduced");
        assert!(bucketed.contains("bucketed Spark tail reduction requires Spark transport"),
            "single-GPU bucketed ExactRowOutsideGraph tail must reduce pending Spark planes");
    }

    #[test]
    fn pipelined_local_decode_schedule_is_deadlock_free_at_every_capture_point() {
        use super::slot;
        use crate::shared::peer_split::DIRECT;

        #[derive(Clone, Copy)]
        enum Mode { Dense, Tp2Replicated, Spark }

        let layers = [
            (Mode::Dense, true),
            (Mode::Dense, false),
            (Mode::Tp2Replicated, true),
            (Mode::Tp2Replicated, false),
            (Mode::Spark, true),
            (Mode::Spark, false),
            (Mode::Tp2Replicated, true),
        ];

        for is_context in [false, true] {
            let mut s = HostSchedule::default();
            let capture_point = |s: &mut HostSchedule, label: &str| {
                // Worst-case cudaGraphInstantiate / cudaGraphExecUpdate may sync either GPU:
                // every queued wait on both streams must already be matched.
                s.sync(0, format!("capture {label} sync gpu0"));
                s.sync(1, format!("capture {label} sync gpu1"));
            };
            let stage_r1 = |s: &mut HostSchedule, index: usize, full_indexer: bool| {
                if index == 0 {
                    s.wait(1, "main", DIRECT, "L0 direct");
                } else {
                    s.wait(1, "main", slot(index - 1, true, 0), format!("L{index} r1 wait prev ffn"));
                }
                capture_point(s, &format!("L{index} r1 sub0"));
                if is_context {
                    let cs = index % 2;
                    s.push(1, "ctx_q", cs, format!("L{index} r1 push q"));
                    if full_indexer { s.push(1, "ctx_c", cs, format!("L{index} r1 push cand")); }
                } else {
                    s.push(1, "main", slot(index, false, 0), format!("L{index} r1 push o"));
                }
            };

            // Run two consecutive steps to prove cross-step parity slot safety as well.
            for step in 0..2 {
                s.push(0, "main", DIRECT, format!("step{step} direct"));
                stage_r1(&mut s, 0, layers[0].1);

                for (index, &(mode, full_indexer)) in layers.iter().enumerate() {
                    let last = index + 1 == layers.len();
                    let att = slot(index, false, 0);
                    let ffn = slot(index, true, 0);
                    if index > 0 {
                        s.wait(0, "main", slot(index - 1, true, 0), format!("step{step} L{index} r0 wait prev ffn"));
                    }
                    capture_point(&mut s, &format!("step{step} L{index} r0 sub0"));

                    if is_context {
                        let cs = index % 2;
                        s.push(0, "ctx_q", cs, format!("step{step} L{index} r0 push q"));
                        if full_indexer {
                            s.push(0, "ctx_c", cs, format!("step{step} L{index} r0 push cand"));
                            s.wait(1, "ctx_c", cs, format!("step{step} L{index} r1 wait cand"));
                            s.wait(1, "ctx_q", cs, format!("step{step} L{index} r1 wait q"));
                            capture_point(&mut s, &format!("step{step} L{index} r1 sub1"));
                            s.push(1, "ctx_p", cs, format!("step{step} L{index} r1 push partial"));

                            s.wait(0, "ctx_c", cs, format!("step{step} L{index} r0 wait cand"));
                            s.wait(0, "ctx_q", cs, format!("step{step} L{index} r0 wait q"));
                            capture_point(&mut s, &format!("step{step} L{index} r0 sub1"));
                            s.push(0, "ctx_p", cs, format!("step{step} L{index} r0 push partial"));
                        } else {
                            s.wait(1, "ctx_q", cs, format!("step{step} L{index} r1 wait q"));
                            s.push(1, "ctx_p", cs, format!("step{step} L{index} r1 push partial"));
                            s.wait(0, "ctx_q", cs, format!("step{step} L{index} r0 wait q"));
                            s.push(0, "ctx_p", cs, format!("step{step} L{index} r0 push partial"));
                        }
                        s.wait(1, "ctx_p", cs, format!("step{step} L{index} r1 wait partial"));
                        capture_point(&mut s, &format!("step{step} L{index} r1 sub2"));
                        s.push(1, "main", att, format!("step{step} L{index} r1 push o"));

                        s.wait(0, "ctx_p", cs, format!("step{step} L{index} r0 wait partial"));
                        capture_point(&mut s, &format!("step{step} L{index} r0 sub2"));
                        s.push(0, "main", att, format!("step{step} L{index} r0 push o"));
                    } else {
                        s.push(0, "main", att, format!("step{step} L{index} r0 push o"));
                    }

                    match mode {
                        Mode::Dense => {
                            s.wait(1, "main", att, format!("step{step} L{index} r1 wait o"));
                            capture_point(&mut s, &format!("step{step} L{index} r1 dense"));
                            s.push(1, "main", ffn, format!("step{step} L{index} r1 push dense"));

                            s.wait(0, "main", att, format!("step{step} L{index} r0 wait o"));
                            capture_point(&mut s, &format!("step{step} L{index} r0 dense"));
                            if !last {
                                s.push(0, "main", ffn, format!("step{step} L{index} r0 push dense"));
                            }
                        }
                        Mode::Tp2Replicated => {
                            s.wait(1, "main", att, format!("step{step} L{index} r1 wait o"));
                            capture_point(&mut s, &format!("step{step} L{index} r1 tp2"));
                            s.push(1, "main", ffn, format!("step{step} L{index} r1 push tp2"));

                            s.wait(0, "main", att, format!("step{step} L{index} r0 wait o"));
                            capture_point(&mut s, &format!("step{step} L{index} r0 tp2"));
                            if !last {
                                s.push(0, "main", ffn, format!("step{step} L{index} r0 push tp2"));
                            }
                        }
                        Mode::Spark => {
                            s.wait(1, "main", att, format!("step{step} L{index} r1 wait o"));
                            capture_point(&mut s, &format!("step{step} L{index} r1 spark shared"));
                            s.push(1, "main", ffn, format!("step{step} L{index} r1 push shared"));
                            s.wait(0, "main", att, format!("step{step} L{index} r0 wait o"));
                            capture_point(&mut s, &format!("step{step} L{index} r0 spark front"));
                            if !last {
                                s.push(0, "main", ffn, format!("step{step} L{index} r0 push spark"));
                            }
                        }
                    }

                    if !last {
                        stage_r1(&mut s, index + 1, layers[index + 1].1);
                    }
                }

                let last = layers.len() - 1;
                s.wait(0, "main", slot(last, true, 0), format!("step{step} tail r0 wait last ffn"));
                capture_point(&mut s, &format!("step{step} tail"));
            }

            assert_eq!(check_host(&s), Ok(()), "deadlock for context={is_context}");
            assert_eq!(order::check_submission_faults(&s.streams()), Ok(()),
                "submission fault for context={is_context}");
        }
    }
}
