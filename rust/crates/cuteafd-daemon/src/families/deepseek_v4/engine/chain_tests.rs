//! Prefill mHC chaining ([`Close::Chain`] / [`Pre::Fused`]) over the shared executor's schedule,
//! and the engine's launch sites that carry it.
use super::{chained_close, chained_pre, Close, Pre, StepPhase};
use crate::shared::prefill_pipeline::{prefill_schedule, sequence_units, FfnRoute, Step, Unit};

const CAP: usize = 2752;

/// One rank's mHC launches per unit, as the prefill hooks issue them, plus each slot's
/// `attn_in` owner (unit, layer) and the workspace-wide `y` a shared buffer would hold.
#[derive(Default)]
struct Trace {
    launches: Vec<Vec<String>>,
    attn_in: Vec<Option<(usize, usize)>>,
    /// Attentions whose fused input a workspace-wide buffer would have lost to another unit.
    clobbered: usize,
}

impl Trace {
    fn new(units: &[Unit], waves: usize) -> Self {
        Self { launches: vec![Vec::new(); units.len()], attn_in: vec![None; waves], clobbered: 0 }
    }

    fn attention(&mut self, unit: &Unit, layer: usize, shared_y: &mut Option<(usize, usize)>) {
        let launches = &mut self.launches[unit.index];
        match chained_pre(layer, &unit.layers) {
            Pre::Run => {
                launches.push(format!("mhc_pre {layer}"));
                self.attn_in[unit.slot] = Some((unit.index, layer));
            }
            Pre::Fused => {
                assert_eq!(self.attn_in[unit.slot], Some((unit.index, layer)),
                    "unit {} layer {layer}: slot {} holds another input", unit.index, unit.slot);
                if *shared_y != Some((unit.index, layer)) { self.clobbered += 1; }
            }
        }
        // The attention-side post_pre then writes the workspace-wide FFN input.
        *shared_y = None;
        launches.push(format!("attention {layer}"));
        launches.push(format!("mhc_post_pre_m{CAP} ffn {layer}"));
    }

    fn close(&mut self, unit: &Unit, layer: usize, shared_y: &mut Option<(usize, usize)>) {
        let launches = &mut self.launches[unit.index];
        match chained_close(layer, &unit.layers, StepPhase::Prefill) {
            Close::Chain { phase } => {
                assert_eq!(phase, StepPhase::Prefill);
                launches.push(format!("mhc_post_pre_m{CAP} attn {}", layer + 1));
                self.attn_in[unit.slot] = Some((unit.index, layer + 1));
                *shared_y = Some((unit.index, layer + 1));
            }
            Close::Post => launches.push(format!("mhc_post {layer}")),
        }
    }
}

/// Runs the executor's schedule through the hooks' chaining decisions on `ranks` GPUs (a head
/// split's rank 1 receives the same `close` and `pre` as rank 0).
fn trace(units: &[Unit], routes: &[FfnRoute], waves: usize, ranks: usize) -> Vec<Trace> {
    let mut traces: Vec<Trace> = (0..ranks).map(|_| Trace::new(units, waves)).collect();
    let mut shared_y = vec![None; ranks];
    for step in prefill_schedule(routes, units, waves).unwrap() {
        for (rank, trace) in traces.iter_mut().enumerate() {
            match step {
                Step::Attention { layer, unit } => trace.attention(&units[unit], layer, &mut shared_y[rank]),
                Step::Local { layer, unit } | Step::Land { layer, unit } =>
                    trace.close(&units[unit], layer, &mut shared_y[rank]),
                Step::End { unit } => trace.launches[unit].push("head".into()),
                Step::Begin { .. } | Step::Send { .. } | Step::Commit { .. } => {}
            }
        }
    }
    traces
}

fn expected(layers: std::ops::Range<usize>) -> Vec<String> {
    let mut out = vec![format!("mhc_pre {}", layers.start)];
    for layer in layers.clone() {
        out.push(format!("attention {layer}"));
        out.push(format!("mhc_post_pre_m{CAP} ffn {layer}"));
        out.push(if layer + 1 < layers.end { format!("mhc_post_pre_m{CAP} attn {}", layer + 1) }
            else { format!("mhc_post {layer}") });
    }
    out.push("head".into());
    out
}

#[test]
fn only_the_first_attended_layer_runs_its_pre_and_only_the_last_closes_with_post() {
    let all = 0..43;
    assert_eq!(chained_pre(0, &all), Pre::Run);
    assert_eq!(chained_pre(1, &all), Pre::Fused);
    assert_eq!(chained_pre(42, &all), Pre::Fused);
    assert_eq!(chained_close(0, &all, StepPhase::Prefill), Close::Chain { phase: StepPhase::Prefill });
    assert_eq!(chained_close(41, &all, StepPhase::Prefill), Close::Chain { phase: StepPhase::Prefill });
    assert_eq!(chained_close(42, &all, StepPhase::Prefill), Close::Post);
    // A partial replay's suffix: its first layer runs its own pre, its last closes with post.
    let suffix = 19..43;
    assert_eq!(chained_pre(19, &suffix), Pre::Run);
    assert_eq!(chained_pre(20, &suffix), Pre::Fused);
    assert_eq!(chained_close(42, &suffix, StepPhase::Prefill), Close::Post);
    let prefix = 0..19;
    assert_eq!(chained_close(18, &prefix, StepPhase::Prefill), Close::Post);
    // One layer: its own pre, then post.
    assert_eq!((chained_pre(5, &(5..6)), chained_close(5, &(5..6), StepPhase::Prefill)), (Pre::Run, Close::Post));
}

#[test]
fn every_fused_attention_reads_its_own_units_chained_input_across_waves_and_splits() {
    for layers in [1, 2, 43, 61] {
        // All Spark, a local (RTX expert) prefix like the min layout's 0..18, all local.
        for local in [0, 2, 19.min(layers), layers] {
            let routes: Vec<_> = (0..layers).map(|l| if l < local { FfnRoute::Local } else { FfnRoute::Spark }).collect();
            for waves in [1, 2, 3] {
                for span in [100, 2752, 8192, 8257] {
                    let units = sequence_units(span, CAP, waves, layers).unwrap();
                    for ranks in [1, 2] {
                        let traces = trace(&units, &routes, waves, ranks);
                        for trace in &traces {
                            for unit in &units {
                                assert_eq!(trace.launches[unit.index], expected(unit.layers.clone()),
                                    "{layers} layers/{local} local/{waves} waves/span {span}/unit {}", unit.index);
                            }
                        }
                        // Both ranks issue the same fused launches.
                        assert!(traces.iter().all(|t| t.launches == traces[0].launches));
                    }
                }
            }
        }
    }
}

#[test]
fn interleaved_waves_need_the_per_lane_attention_input() {
    // Negative control for the per-lane `attn_in`: with several units in flight, another
    // unit's attention runs between a unit's chained close and its next attention, so a
    // workspace-wide input would be overwritten. One wave never interleaves.
    let (layers, local) = (43, 19);
    let routes: Vec<_> = (0..layers).map(|l| if l < local { FfnRoute::Local } else { FfnRoute::Spark }).collect();
    let single = sequence_units(8192, CAP, 1, layers).unwrap();
    assert_eq!(trace(&single, &routes, 1, 1)[0].clobbered, 0);
    let waves = sequence_units(8192, CAP, 3, layers).unwrap();
    assert!(waves.len() > 1);
    assert!(trace(&waves, &routes, 3, 1)[0].clobbered > 0);
}

#[test]
fn a_partial_suffix_replay_runs_its_first_pre_and_chains_the_rest() {
    let layers = 43;
    let routes = vec![FfnRoute::Spark; layers];
    let mut units = sequence_units(8192, CAP, 3, layers).unwrap();
    for unit in &mut units { unit.layers = 19..layers; }
    let traces = trace(&units, &routes, 3, 2);
    for unit in &units {
        assert_eq!(traces[0].launches[unit.index], expected(19..layers));
    }
}

fn body<'a>(source: &'a str, first: &str, next: &str) -> &'a str {
    source.split_once(first).expect(first).1.split_once(next).expect(next).0
}

#[test]
fn prefill_hooks_pass_one_close_and_pre_to_both_ranks_and_decode_stays_unchained() {
    let engine = include_str!("../engine.rs");
    let prefill = include_str!("prefill.rs");
    let packing = include_str!("packing.rs");
    // Prefill: one decision per unit step, given to rank 0 and rank 1 alike.
    let post = body(prefill, "    fn post(&mut self,", "\n    }\n}");
    assert!(post.contains("let close = chained_close(layer, &unit.layers, super::StepPhase::Prefill);"));
    assert!(post.contains("ranks, None, rows, layer, close)?;"));
    assert!(post.contains("e.peer_post(layer, &w1.slots[unit.slot], unit.slot, w1, rows, close)?;"));
    let attention = body(prefill, "    fn attention(&mut self,", "    fn local_ffn(");
    assert!(attention.contains("let pre = chained_pre(layer, &unit.layers);"));
    assert!(attention.contains("e.packed_attention(layer, pre, members, self.w, self.w1)"));
    assert!(attention.contains("unit.slot, self.w, rows, super::StepPhase::Prefill, pre)?;"));
    assert!(attention.contains("e.peer_front(layer, tables, &w1.slots[unit.slot], unit.slot, w1, rows, super::StepPhase::Prefill, pre)"));
    assert!(attention.contains("self.w, rows, super::StepPhase::Prefill, pre)\n"));
    let packed = body(packing, "pub(super) fn packed_attention(", "\n    }\n}");
    assert_eq!(packed.matches(", super::StepPhase::Prefill, pre)?;").count(), 2);
    assert!(packing.contains("attn_in: rows(&self.attn_in, h * 2)"));
    // Decode (graphs and the tail) and the drafter keep standalone pre and post.
    let step = body(engine, "fn step_inner(", "/// The step's token embeddings");
    assert_eq!(step.matches("Close::Post)?;").count(), 2);
    assert_eq!(step.matches("Pre::Run)?;").count(), 2);
    assert!(!step.contains("Close::Chain") && !step.contains("Pre::Fused"));
    let peer_segment = body(engine, "fn peer_segment(", "fn post(");
    assert!(peer_segment.contains("Close::Post)?;") && peer_segment.contains("Pre::Run)"));
    let dspark = include_str!("dspark.rs");
    assert_eq!(dspark.matches("Close::Post)?;").count(), 2);
    assert!(!dspark.contains("Close::Chain"));
}

#[test]
fn every_close_routes_through_close_on_and_fused_inputs_live_in_the_lane() {
    let engine = include_str!("../engine.rs");
    let tp2 = include_str!("tp2.rs");
    // No FFN close launches mHC post directly: rank 0, the head split's ranks and TP2 all
    // use close_on, which owns the post/post_pre choice.
    let close = body(engine, "    fn close_on(", "\n    }\n");
    assert_eq!(engine.matches("\"mhc_post\"").count(), 1);
    assert!(close.contains("\"mhc_post\""));
    assert!(!tp2.contains("\"mhc_post\""));
    for (source, call) in [(engine, "self.close_on(0, w, lane, x, layer, rows, close)"),
        (engine, "self.close_on(0, w, lane, w.sum.buffer.ptr, layer, rows, close)"),
        (engine, "self.close_on(1, w, lane, w.sum.buffer.ptr, layer, rows, close)"),
        (tp2, "self.close_on(rank, w, lane, w.sum.buffer.ptr, layer, Scalar::I32(rows as i32), close)")] {
        assert_eq!(source.matches(call).count(), 1, "{call}");
    }
    // The chained post_pre runs the next layer's attention pre on this rank's weights into the lane.
    for operand in ["(\"fn\", next.ptr(\"attn.fn\")?)", "(\"norm\", next.ptr(\"attn.norm\")?)",
        "(\"residual\", b.buffer.ptr)", "(\"residual_out\", a.buffer.ptr)", "(\"y\", lane.attn_in.buffer.ptr)",
        "(\"post\", lane.post.buffer.ptr)", "(\"comb\", lane.comb.buffer.ptr)", "self.kernel_rows(phase)",
        "if rank == 0 { &self.weights.layers } else { &self.peer()?.layers }"] {
        assert!(close.contains(operand), "{operand}");
    }
    // The attention pre runs only under Pre::Run; every attention input reads the lane's copy.
    let produce = body(engine, "    fn attention_produce(", "\n    }\n");
    assert!(produce.contains("if pre == Pre::Run {"));
    assert_eq!(produce.matches("lane.attn_in.buffer.ptr").count(), 2);
    assert!(!produce.contains("w.y.buffer"));
    for method in ["    fn compress_records(", "    fn index_produce("] {
        let body = body(engine, method, "\n    }\n");
        assert!(body.contains("(\"hidden\", lane.attn_in.buffer.ptr)") && !body.contains("w.y.buffer"), "{method}");
    }
    let context = include_str!("context.rs");
    assert_eq!(context.matches("self.phase, self.pre)?;").count(), 1);
    assert!(context.contains("self.attention_produce(rank, layer, weights, lane, w, rows, phase, pre)?;"));
}
