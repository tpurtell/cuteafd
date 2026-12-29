use super::*;
use crate::families::glm54::testing::{self, drafter_config};
use cuteafd_loader_placement::placement::planner::Location;
use serde_json::{json, Value};
use std::io::Write;
use StreamStep::{Boundary, FinalNorm, Layer, Tap};

fn target() -> (GlmLoopConfig, LayerPlan) {
    let cfg = GlmLoopConfig::from_hf(&testing::config()).unwrap();
    let plan = LayerPlan::new(&cfg);
    (cfg, plan)
}

/// The published drafter with its own config and tensor header, and no data behind it.
fn snapshot(edit: impl FnOnce(&mut Value, &mut Value)) -> tempfile::TempDir {
    let mut header: Value = serde_json::from_str(include_str!("../../../../tests/428b7939-dflash2-header.json")).unwrap();
    let mut config = drafter_config();
    edit(&mut config, &mut header);
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("config.json"), config.to_string()).unwrap();
    let end = header.as_object().unwrap().values().map(|t| t["data_offsets"][1].as_u64().unwrap()).max().unwrap();
    let header = header.to_string();
    let mut file = std::fs::File::create(dir.path().join("model.safetensors")).unwrap();
    file.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
    file.write_all(header.as_bytes()).unwrap();
    file.set_len(8 + header.len() as u64 + end).unwrap();
    dir
}

fn request(snapshot: &Path, home: DraftHome) -> DraftRequest<'_> {
    DraftRequest { snapshot, home, context_slots: 20, sequences: 16, fp8: None, kv_cache: WindowedPlaneKvLayout::Fp8, sms: 188 }
}

fn open(edit: impl FnOnce(&mut Value, &mut Value), home: DraftHome) -> Result<LoopDrafter> {
    let (cfg, plan) = target();
    let dir = snapshot(edit);
    LoopDrafter::open(&cfg, &plan, &request(dir.path(), home))
}

fn taps() -> DraftTaps {
    DraftTaps::new(&target().1, &GlmDflashConfig::from_value(&drafter_config()).unwrap()).unwrap()
}

#[test]
fn the_published_drafter_reads_five_states_of_the_coda() {
    let taps = taps();
    assert_eq!(taps.boundaries(), [82, 88, 94, 100, 106]);
    assert_eq!((0..=106).filter_map(|boundary| taps.at(boundary)).collect::<Vec<_>>(), [81, 87, 93, 99, 105]);
    // Logical layers count both cycles: the first tap is where the second cycle ends, not at physical layer 82.
    let plan = target().1;
    assert_eq!(plan.cycles.last().unwrap().logical.end, 82);
    assert_eq!(plan.layers[82].physical, 54);
}

/// The stream as numbers: what each layer adds, the gate and the final norm depend on their input, so a state taken
/// at another place has another value.
struct Stream { h: f64, input: f64, beta: f64 }

impl Stream {
    fn new() -> Self { Self { h: 1.0, input: 0.0, beta: 0.0 } }
    fn layer(&mut self, physical: usize) { self.h += 0.01 * (self.h + physical as f64).sin(); }
    fn boundary(&mut self, plan: &LayerPlan, at: usize) {
        if plan.cycles.iter().any(|cycle| cycle.logical.end == at) { self.h = self.input + self.beta * (self.h - self.input); }
        if let Some(cycle) = plan.cycles.iter().find(|cycle| cycle.logical.start == at) {
            self.input = self.h;
            self.beta = 1.0 / (1.0 + (-self.h * (cycle.cycle + 1) as f64).exp());
        }
    }
}

/// How the drafter's own runtime collects its input: vLLM PR 77252 (435c10a3342b), `glm_loop/amd/model.py` 299-314.
/// The region is entered, which blends, before the state is stored; the last one is stored before the norm.
fn reference(plan: &LayerPlan, ids: &[usize]) -> Vec<f64> {
    let (mut stream, mut states) = (Stream::new(), Vec::new());
    for layer in &plan.layers {
        stream.boundary(plan, layer.logical);
        if ids.contains(&layer.logical) { states.push(stream.h); }
        stream.layer(layer.physical);
    }
    if ids.contains(&plan.layers.len()) { states.push(stream.h); }
    states
}

fn run(plan: &LayerPlan, steps: &[StreamStep]) -> Vec<f64> {
    let (mut stream, mut states) = (Stream::new(), Vec::new());
    for step in steps {
        match *step {
            Layer(logical) => stream.layer(plan.layers[logical].physical),
            Boundary(at) => stream.boundary(plan, at),
            Tap(_) => states.push(stream.h),
            FinalNorm => stream.h = stream.h.tanh(),
        }
    }
    states
}

fn step(plan: &LayerPlan) -> Vec<StreamStep> {
    let mut steps = Vec::new();
    for logical in 0..106 {
        if [26, 54, 82].contains(&logical) { steps.push(Boundary(logical)); }
        if [82, 88, 94, 100].contains(&logical) { steps.push(Tap(logical)); }
        steps.push(Layer(logical));
    }
    assert_eq!(plan.layers.len(), 106);
    steps.extend([Tap(106), FinalNorm]);
    steps
}

#[test]
fn a_tap_in_the_wrong_place_reads_another_state_and_is_caught() {
    let (_, plan) = target();
    let (taps, good) = (taps(), step(&plan));
    let ids: Vec<usize> = drafter_config()["aux_hidden_state_layer_ids"].as_array().unwrap().iter()
        .map(|id| id.as_u64().unwrap() as usize).collect();
    let expected = reference(&plan, &ids);
    assert_eq!(expected.len(), 5);
    assert_eq!(run(&plan, &good), expected);
    check_stream(&plan, &taps, &good).unwrap();

    let swap = |a: StreamStep, b: StreamStep| {
        let mut steps = good.clone();
        let (a, b) = (steps.iter().position(|s| *s == a).unwrap(), steps.iter().position(|s| *s == b).unwrap());
        steps.swap(a, b);
        steps
    };
    let without = |step: StreamStep| good.iter().copied().filter(|s| *s != step).collect::<Vec<_>>();
    for (mistake, steps) in [
        ("82 before the blend: the output of layer 81", swap(Boundary(82), Tap(82))),
        ("106 after the final norm", swap(Tap(106), FinalNorm)),
        ("88 after layer 88", swap(Tap(88), Layer(88))),
        ("the second cycle not blended", without(Boundary(82))),
        ("the first cycle not blended", without(Boundary(54))),
        ("the loop run once", good.iter().copied().filter(|s| !matches!(s, Layer(54..=81))).collect()),
        ("a tap left out", without(Tap(94))),
    ] {
        assert_ne!(run(&plan, &steps), expected, "{mistake}");
        check_stream(&plan, &taps, &steps).expect_err(mistake);
    }
    // Physical layer 54 is logical layer 82: counting physical layers would end the model at 78.
    let short = LayerPlan { layers: plan.layers[..78].to_vec(), ..plan.clone() };
    let error = DraftTaps::new(&short, &GlmDflashConfig::from_value(&drafter_config()).unwrap()).unwrap_err().to_string();
    assert!(error.contains("[82, 88, 94, 100, 106]") && error.contains("78 layers"), "{error}");
}

#[test]
fn the_drafter_has_one_owner_for_every_byte() {
    for (fp8, matrices) in [(None, 1), (Some(false), 2)] {
        let (cfg, plan) = target();
        let dir = snapshot(|_, _| {});
        let drafter = LoopDrafter::open(&cfg, &plan, &DraftRequest { fp8, ..request(dir.path(), DraftHome::Gpu0) }).unwrap();
        assert_eq!(drafter.representation, if fp8.is_none() { GlmDraftRepresentation::Fp8Only } else { GlmDraftRepresentation::Bf16Only });
        // The matrices by hand: fc, then per layer q, k, v, o, gate, up, down and both convolutions, then the selector.
        let h = 6144u64;
        let weights = 5 * h * h + 5 * (2 * h * h + 2 * 768 * h + 3 * 12288 * h + 2 * 1536 * h) + 256 * h;
        let scales = if matrices == 1 { weights / 128 * 4 } else { 0 };
        // BF16 in either case: the norms, the base kernels and the two codebooks. The norms of q and k have 128
        // bytes and take the smallest allocation.
        let plain = 2 * (2 * h + 5 * (2 * h + 2 * 4 * h) + 2 * 154880 * 256) + 5 * 2 * 256;
        assert_eq!(drafter.weights.iter().map(|(_, bytes)| *bytes as u64).sum::<u64>(),
            weights * matrices + scales + plain);
        assert_eq!(drafter.layout.resident_weights().0, weights * matrices + scales + plain);
        if fp8.is_none() {
            let expected_w8a16 = GlmDflashPhysicalLayout::read_tp_with_config(dir.path(), &drafter.config,
                drafter.representation, drafter.capacity, 188, 0, drafter.kv_cache, 0, 1).unwrap().owner_bytes("fp8_workspace").unwrap();
            let wrong_w8a8 = GlmDflashPhysicalLayout::read_tp_with_config(dir.path(), &drafter.config,
                drafter.representation, drafter.capacity, 188, 2, drafter.kv_cache, 0, 1).unwrap().owner_bytes("fp8_workspace").unwrap();
            assert_eq!(drafter.layout.owner_bytes("fp8_workspace").unwrap(), expected_w8a16);
            assert_ne!(expected_w8a16, wrong_w8a8);
        } else {
            assert!(drafter.layout.owner_bytes("fp8_workspace").is_err());
        }
        // Five states of 2048 rows, and per context a window of 2048 keys and values in each layer.
        assert_eq!(drafter.layout.owner_bytes("taps").unwrap(), 2048 * 5 * 6144 * 2);
        let record = WindowedPlaneKvLayout::Fp8.plane_record_bytes(12, 64);
        for layer in 0..5 {
            for plane in ["k_ring", "v_ring"] {
                assert_eq!(drafter.layout.owner_bytes(&format!("layer.{layer}.{plane}")).unwrap(), 20 * 2048 * record);
            }
        }
        let mut names: Vec<_> = drafter.layout.owners().iter().map(|owner| &owner.id).collect();
        let owners = names.len();
        names.sort();
        names.dedup();
        assert_eq!(names.len(), owners);
        assert!(drafter.bridge.is_empty());
    }
}

#[test]
fn a_drafter_on_the_second_gpu_also_pays_for_the_exchange() {
    let near = open(|_, _| {}, DraftHome::Gpu0).unwrap();
    let far = open(|_, _| {}, DraftHome::Gpu1).unwrap();
    assert_eq!(near.layout, far.layout);
    let on = |gpu| far.bridge.iter().filter(|demand| demand.gpu == gpu).map(|demand| demand.bytes).sum::<u64>();
    // GPU 0 collects the five states, and holds 128 rows of input, states and logits for the target's head.
    assert!(on(0) > 2048 * 5 * 6144 * 2 + 2 * 128 * 6144 * 2 + 128 * 154880 * 4, "{}", on(0));
    assert!(on(1) > 0 && on(1) < 1 << 20, "{}", on(1));
    let moved = far.layout.allocations("draft", Location::coordinator(1));
    assert!(moved.iter().all(|owner| owner.location != Location::coordinator(0)));
}

#[test]
fn a_drafter_that_does_not_fit_is_refused_by_name() {
    let refused = |edit: &dyn Fn(&mut Value, &mut Value)| format!("{:#}", open(edit, DraftHome::Gpu0).unwrap_err());
    let unnamed = refused(&|config, _| { config.as_object_mut().unwrap().remove("speculators_config"); });
    assert!(unnamed.contains("does not name its target") && unnamed.contains(MODEL), "{unnamed}");
    for (edit, expected) in [
        (&(|c: &mut Value, _: &mut Value| c["speculators_config"]["verifier"]["architectures"] = json!(["GlmMoeDsaForCausalLM"]))
            as &dyn Fn(&mut Value, &mut Value), "GlmMoeDsaForCausalLM"),
        (&|c, _| c["speculators_model_type"] = json!("dspark"), "not \"dspark\""),
        (&|c, _| c["aux_hidden_state_layer_ids"] = json!([82, 88, 94, 100, 107]), "GLM-5.4 runs 106 layers"),
        (&|c, _| c["aux_hidden_state_layer_ids"] = json!([88, 82, 94, 100, 106]), "in rising order"),
        (&|c, _| c["mask_token_id"] = json!(154880), "mask token 154880"),
        (&|c, _| c["transformer_layer_config"]["hidden_size"] = json!(4096), "hidden size 4096"),
        (&|_, h| { h.as_object_mut().unwrap().remove("fc.weight"); }, "fc.weight"),
        (&|_, h| h["fc.weight"]["shape"] = json!([6144, 36864]), "fc.weight"),
    ] {
        let error = refused(edit);
        assert!(error.contains(expected), "{expected}: {error}");
    }
}

/// incoai/GLM-5.3-DFlash2 at 425aa615, with its published config. Width, vocabulary and mask token are GLM-5.4's.
#[test]
fn the_drafter_of_glm53_is_refused() {
    let glm53: Value = serde_json::from_str(include_str!("../../../../tests/425aa615-glm53-dflash2-config.json")).unwrap();
    let (ours, theirs) = (GlmDflashConfig::from_value(&drafter_config()).unwrap(), GlmDflashConfig::from_value(&glm53).unwrap());
    assert_eq!((ours.hidden, ours.vocab, ours.mask_token), (theirs.hidden, theirs.vocab, theirs.mask_token));
    let refused = |edit: &dyn Fn(&mut Value)| {
        let mut config = glm53.clone();
        edit(&mut config);
        format!("{:#}", open(|c, _| *c = config, DraftHome::Gpu0).unwrap_err())
    };
    let error = refused(&|_| {});
    assert!(error.contains("a target of 78 layers, and GLM-5.4 runs 106") && error.contains(MODEL), "{error}");
    // The other checks hold without the layer count: first by the missing name, then by the states of GLM-5.3 in a
    // config that names GLM-5.4.
    let error = refused(&|c| { c.as_object_mut().unwrap().remove("num_target_layers"); });
    assert!(error.contains("does not name its target"), "{error}");
    let states: Vec<usize> = theirs.taps.iter().map(|layer| layer + 1).collect();
    let error = refused(&|c| { *c = drafter_config(); c["aux_hidden_state_layer_ids"] = json!(states); });
    assert!(error.contains("[6, 20, 34, 48, 62, 76]") && error.contains("78 layers without a loop"), "{error}");
    open(|_, _| {}, DraftHome::Gpu0).unwrap();
}

#[test]
fn context_slots_must_cover_concurrency() {
    assert_eq!(resolve_context_slots(16, 16, None).unwrap(), 20);
    assert_eq!(resolve_context_slots(16, 32, None).unwrap(), 40);
    assert_eq!(resolve_context_slots(24, 16, None).unwrap(), 24);
    assert_eq!(resolve_context_slots(16, 16, Some(16)).unwrap(), 16);
    assert_eq!(resolve_context_slots(16, 32, Some(32)).unwrap(), 32);

    let err = resolve_context_slots(8, 16, Some(15)).unwrap_err().to_string();
    assert!(err.contains("DRAFT_CONTEXT_SLOTS") && err.contains("--draft-context-slots") && err.contains("at least 16"), "{err}");

    let err = check_context_slots(20, 32).unwrap_err().to_string();
    assert!(err.contains("DRAFT_CONTEXT_SLOTS") && err.contains("--draft-context-slots") && err.contains("at least 32"), "{err}");
}
