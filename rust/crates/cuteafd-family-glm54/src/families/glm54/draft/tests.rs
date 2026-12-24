use super::*;
use crate::families::glm54::schedule::{Buf, Kernel, Op, Schedule, Value, Weight};
use cuteafd_loader_glm54::families::glm54::{draft::{check_stream, StreamStep}, testing, GlmLoopConfig, LayerPlan};
use cuteafd_loader_plan::draft_physical::GlmDflashConfig;

/// What the launches of a step do to the stream. The FFN of a layer reaches it with the first launch that adds
/// `Delta` after that layer; the final norm writes elsewhere, and only the head reads that.
fn stream(schedule: &Schedule) -> Vec<StreamStep> {
    let mut steps = Vec::new();
    let mut layer = 0;
    let boundaries = [26, 54, 82];
    let mut loops = boundaries.iter();
    for op in &schedule.ops {
        match op {
            Op::Program { kernel: Kernel::LoopBoundary, scalars, .. } => {
                if scalars[1] == Value::Fixed(1) { steps.push(StreamStep::Layer(layer)); layer += 1; }
                steps.push(StreamStep::Boundary(*loops.next().expect("three boundaries")));
            }
            Op::Program { kernel: Kernel::Norm, pointers, scalars } => {
                let after_ffn = pointers.iter().any(|(_, buf)| matches!(buf, Buf::Weight(Weight::InputNorm(_) | Weight::FinalNorm)));
                if after_ffn && scalars[1] == Value::Fixed(1) { steps.push(StreamStep::Layer(layer)); layer += 1; }
            }
            &Op::Tap { boundary } => steps.push(StreamStep::Tap(boundary)),
            Op::Head => steps.push(StreamStep::FinalNorm),
            _ => {}
        }
    }
    steps
}

#[test]
fn a_step_feeds_the_drafter_the_states_it_was_trained_on() {
    let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
    let plan = LayerPlan::new(&cfg);
    let config = GlmDflashConfig::from_value(&testing::drafter_config()).unwrap();
    let taps = DraftTaps::new(&plan, &config).unwrap();
    let schedule = || Schedule::new(&cfg, &plan, taps.boundaries());
    check_stream(&plan, &taps, &stream(&schedule())).unwrap();

    let at = |schedule: &Schedule, wanted: &dyn Fn(&Op) -> bool| schedule.ops.iter().rposition(wanted).unwrap();
    let tap = |boundary: usize| move |op: &Op| matches!(op, Op::Tap { boundary: b } if *b == boundary);
    // The tap at 82 moved before the blend: it would read the output of layer 81.
    let mut early = schedule();
    let tapped = at(&early, &tap(82));
    let op = early.ops.remove(tapped);
    let blend = at(&early, &|op| matches!(op, Op::Program { kernel: Kernel::LoopBoundary, .. }));
    early.ops.insert(blend, op);
    let error = check_stream(&plan, &taps, &stream(&early)).unwrap_err().to_string();
    assert!(error.contains("Tap(82)"), "{error}");
    // A tap before the launch that adds the FFN, a tap of the next layer and a missing one.
    let mut unfinished = schedule();
    let tapped = at(&unfinished, &tap(94));
    unfinished.ops.swap(tapped - 1, tapped);
    check_stream(&plan, &taps, &stream(&unfinished)).unwrap_err();
    check_stream(&plan, &taps, &stream(&Schedule::new(&cfg, &plan, &[82, 89, 94, 100, 106]))).unwrap_err();
    check_stream(&plan, &taps, &stream(&Schedule::new(&cfg, &plan, &[82, 88, 94, 100]))).unwrap_err();
}

#[test]
fn a_boundary_the_drafter_does_not_read_is_an_error() {
    let plan = LayerPlan::new(&GlmLoopConfig::from_hf(&testing::config()).unwrap());
    let taps = DraftTaps::new(&plan, &GlmDflashConfig::from_value(&testing::drafter_config()).unwrap()).unwrap();
    assert_eq!([82, 88, 94, 100, 106].map(|boundary| layer(&taps, boundary).unwrap()), [81, 87, 93, 99, 105]);
    for boundary in [0, 54, 81, 105] {
        assert!(layer(&taps, boundary).unwrap_err().to_string().contains(&format!("not at {boundary}")));
    }
}
