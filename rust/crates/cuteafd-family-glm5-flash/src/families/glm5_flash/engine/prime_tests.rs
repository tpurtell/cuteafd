//! What startup launches of the routed experts, on one card and on two, over the stub library.

use super::*;
use cuteafd_loader_glm5_flash::placement::families::glm5_flash::target_attention_plan;
use crate::shared::{memory::{device::{Allocation, Device, Stream}, TEST}, placement::layers::AttentionShare,
    token_io::{EmbedPlacement, EmbedSource}};
use cuteafd_ffi::{expert_usage::UsagePhase, native_library_lifetime_fixture::Fixture};
use cuteafd_loader_placement::placement::*;
use serde_json::json;

const LAYERS: [usize; 2] = [1, 2];
const ROWS: usize = 2752;
/// What a lane of INT8 decode and 2752-row prefill binds.
const CAPACITIES: [usize; 7] = [1, 16, 64, 256, 1024, 2048, ROWS];

/// A lane whose layers each have a set of programs of their own, as two expert packages on one card.
struct TwoSets<'a> {
    shard: RtxShard,
    partial: PartialDtype,
    output: Allocation<'a>,
    ran: Rc<RefCell<Vec<(usize, usize)>>>,
    event: unsafe extern "C" fn(std::ffi::c_char),
}

impl RtxExpertLayer for TwoSets<'_> {
    fn shard(&self) -> RtxShard { self.shard }
    fn partial(&self) -> PartialDtype { self.partial }
    fn uses_fp8_input(&self) -> bool { true }
    fn layers(&self) -> &[usize] { &LAYERS }
    fn prime_layers(&self) -> Vec<usize> { LAYERS.to_vec() }
    fn prime_steps(&self, rows: usize) -> Vec<(UsagePhase, usize)> {
        CAPACITIES.map(|capacity| (UsagePhase::Prefill, capacity.min(rows))).to_vec()
    }
    fn device(&self) -> i32 { self.output.device.id }
    fn workspace_bytes(&self) -> usize { self.output.buffer.bytes }
    fn output(&self) -> *mut c_void { self.output.buffer.ptr }
    unsafe fn enqueue(&mut self, layer: usize, rows: usize, input: ExpertInput, _: Routes, _: *mut c_void,
        _: &mut dyn FnMut()) -> Result<()> {
        ensure!(matches!(input, ExpertInput::Fp8K32(_)), "FP8 rows");
        self.ran.borrow_mut().push((layer, rows));
        // SAFETY: the fixture's export takes any character.
        unsafe { (self.event)(b'e' as std::ffi::c_char); }
        Ok(())
    }
}

fn layer<'a>(device: Device<'a>, dense: bool) -> Result<GlmfLayer<'a>> {
    let mut operands = std::collections::HashMap::new();
    for name in ["gate", "gate.bias", "w_gate_up_fp8", "w_gate_up_scale", "w_down_fp8", "w_down_scale",
        "attn.fn", "attn.scale", "attn.base", "input_norm", "ffn.fn", "ffn.scale", "ffn.base", "post_norm",
        "w_in", "w_fg", "conv_w", "a_log", "dt_bias", "o_norm", "w_o"] {
        operands.insert(name, DeviceAllocation::from_allocation(Allocation::new(device, 256, TEST)?));
    }
    Ok(GlmfLayer::for_live_admission_test(GlmNextAttention::Kda, dense, false, AttentionShare::Whole, operands, Default::default()))
}

fn layers<'a>(device: Device<'a>, dense: &[bool]) -> Result<Vec<GlmfLayer<'a>>> {
    dense.iter().map(|&dense| layer(device, dense)).collect()
}

/// The first layer is dense, the others have experts.
const DENSE: [bool; 3] = [true, false, false];

/// The size of a fixture's engine and of its steps.
pub(super) struct Shape { pub layers: usize, pub context: usize, pub unit_rows: usize, pub waves: usize, pub page_units: usize, pub slots: usize,
    pub experts: StepExperts }

pub(crate) fn fixture_engine<'a>(library: &'a NativeLibrary, programs: &'a Programs<'a>, tp2: bool) -> Result<GlmfEngine<'a>> {
    shaped_engine(library, programs, Shape { layers: DENSE.len(), context: 1024, unit_rows: ROWS, waves: 1, page_units: 1, slots: 1,
        experts: StepExperts { local_fp8: false, spark: false, tp2 } })
}

/// An engine whose first layer is dense, without experts.
pub(super) fn shaped_engine<'a>(library: &'a NativeLibrary, programs: &'a Programs<'a>, shape: Shape) -> Result<GlmfEngine<'a>> {
    let mut hf = cuteafd_loader_placement::plan::testing::glm5_flash_config(shape.layers);
    hf["text_config"]["layer_types"] = json!(vec!["linear_attention"; shape.layers]);
    let cfg = GlmNextConfig::from_hf(&hf)?;
    let modes = vec![LayerMode::Whole { gpu: 0, ffn: FfnMode::Split }; shape.layers];
    let spec = HopSpec { storage: HopStorage::ReceiveSlots, row_bytes: 32, rows: 8, lanes: 1, entry_gpu: 0, head_gpu: 0,
        terminal: TerminalHome::Replicated };
    let execution = LayerExecutionPlan::new(&Placement { pool_tokens: 0, pool_limits: PoolLimits(vec![]),
        attention_placement: AttentionPlacement::Layers, attention_by_kind: vec![], peer_row_bytes: 0, onboard_layers: 0,
        max_pool_tokens_no_onboard: None, layers: modes.iter().map(|&mode| LayerAssignment { mode, experts: ExpertHome::Dense }).collect(),
        movables: vec![], expert_ranges: vec![], residual: residual_homes(&modes, &spec)?, tp2: None, draft_experts: None,
        items: vec![], hops: plan_hops(&modes, &spec)? }, spec)?;
    let table = tempfile::NamedTempFile::new()?;
    table.as_file().set_len((cfg.hidden * 2) as u64)?;
    let (embedding, ()) = TokenEmbedding::load(library, EmbedSource { path: table.path().to_owned(), offset: 0, vocab: 1,
        hidden: cfg.hidden, snapshot: None, tensor_name: "embed".into() }, EmbedPlacement::Gpu, || Ok(()))?;

    let device = Device { library, id: 0 };
    let small = || Ok::<_, anyhow::Error>(DeviceAllocation::from_allocation(Allocation::new(device, 256, TEST)?));
    let dense = (0..shape.layers).map(|layer| layer == 0).collect::<Vec<_>>();
    let weights = GlmfWeights { layers: layers(device, &dense)?, norm: small()?, head: GlmfHead::Bf16(small()?) };
    GlmfEngine::new(library, programs, cfg, weights, Rc::new(Stream::new(device)?), shape.context, shape.unit_rows, shape.waves,
        shape.unit_rows * shape.waves, UNIT_PAGES * shape.page_units, shape.slots, embedding, IndexCache::Keys, KdaState::F32, DECODE_ROWS,
        target_attention_plan(None, None)?, None, None, false, &execution, shape.experts)
}

/// Startup launches every program each set binds, so that none is loaded inside a graph capture. On two
/// cards both shared experts, which may wait for each other, are queued before either card is drained.
#[test]
fn startup_launches_every_set_of_expert_programs_on_one_card_and_two() -> Result<()> {
    // One card warms up only lanes of FP32 sums, which its decode graphs record.
    // There the expert cache may have completed the lane's layers, which then run prefill units too.
    for (cards, by_cache, partial) in [(1, false, PartialDtype::F32), (1, true, PartialDtype::F32), (2, false, PartialDtype::F32),
        (2, false, PartialDtype::Bf16)] {
        let fixture = Fixture::build_for_tests()?;
        let library = fixture.load()?;
        for id in 0..2 { fixture.configure_memory(&library, id, 1 << 40)?; }
        fixture.configure_device_flags(&library, 0)?;
        fixture.peer_ordering_model(&library)?;
        let program = |name: &str, pointers: &[&str], scalars: usize| json!({"name": format!("glmf_{name}"), "capacity_rows": 4096,
            "geometry": {}, "pointers": pointers.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
            "scalars": vec![json!({"type": "int32"}); scalars], "scratch_bytes_at_capacity": {}});
        let mut entries = vec![program("router_scores", &["x", "w", "logits"], 1),
            program("expert_input_quant", &["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"], 2),
            program("ffn_i2048_m4096", &["x", "w_gate_up_fp8", "w_gate_up_scale", "w_down_fp8", "w_down_scale", "out", "scratch"], 2)];
        entries.push(program("add", &["a", "b", "out"], 1));
        // The other step programs a workspace's sizes come from.
        entries.push(program("mhc_pre", &[], 0));
        for (cap, mode) in [("m64", "decode"), ("m4096", "prefill")] {
            for name in ["mhc_post_pre", "kda", "mla_producer", "o", "ffn_i12288", "index_producer"] {
                entries.push(program(&format!("{name}_{cap}"), &[], 0));
            }
            for name in ["sparse_mla", "index_topk"] { entries.push(program(&format!("{name}_{mode}_{cap}"), &[], 0)); }
        }
        entries.push(program("ffn_i2048_m64", &[], 0));
        fixture.register_programs(&library, &entries)?;
        fixture.accept_program_launches(&library)?;
        let programs = library.programs()?.with_manifest_value(json!({"families": {}, "programs": entries}))?;

        let devices = [0, 1].map(|id| Device { library: &library, id });
        let mut engine = fixture_engine(&library, &programs, cards == 2)?;
        let cfg = engine.cfg.clone();
        let ran = [0, 1].map(|_| Rc::new(RefCell::new(Vec::new())));
        let lane = |card: usize, shard| -> Result<Box<dyn RtxExpertLayer + '_>> { Ok(Box::new(TwoSets { shard, partial,
            output: Allocation::new(devices[card], ROWS * cfg.hidden * 4, TEST)?, ran: ran[card].clone(),
            event: Fixture::event_emitter(&library)? })) };
        // SAFETY: every operand of the sums is the fixture's host memory.
        let combine = || unsafe { FusedCombine::from_host_kernels_for_tests(&library, ExchangeDtype::Bf16) };
        if cards == 1 {
            let lane = Rc::new(LocalLane { experts: RefCell::new(lane(0, RtxShard::Whole)?), combine: combine() });
            if by_cache {
                engine.install_test_static_partial(devices[0], None)?;
                let partial = engine.static_partial.as_mut().context("no cache")?;
                (partial.lane, partial.layers) = (lane, LAYERS.map(|layer| (layer, (0, true))).into());
            } else { engine.local = Some((LAYERS.to_vec(), Experts::LocalNative(lane))); }
        } else {
            let stream_owner = Rc::new(Stream::new(devices[1])?);
            let ranks = [RankDevice { device: 0, stream: engine.stream }, RankDevice { device: 1, stream: stream_owner.raw }];
            let caches = devices[1].run(|| Caches::new(&library, &cfg, &[], UNIT_PAGES, 1, 1, cfg.kda_heads, IndexCache::Keys, KdaState::F32,
                DECODE_ROWS, None, false))?;
            engine.peer = Some(GlmfPeer { device: 1, stream: stream_owner.raw, stream_owner, layers: layers(devices[1], &DENSE)?, caches,
                decode_workspace: RefCell::new(None), prefill_slots: RefCell::new(Vec::new()),
                graphs: RefCell::new(GraphBank::with_family("glm5_flash")), l2: None });
            engine.tp2 = Some(Tp2Experts { layers: LAYERS.to_vec(), ranks: [RefCell::new(lane(0, RtxShard::Tp2 { rank: 0 })?),
                RefCell::new(lane(1, RtxShard::Tp2 { rank: 1 })?)], combine: combine(),
                routes: devices[0].run(|| PeerExchange::new_abortable(&library, ranks, 2, 256, 256))?, source: Cell::new(RouteSource::Replicated),
                checking: Cell::new(false), checks: Default::default(), interval: 0, steps: Cell::new(0), schedule: RefCell::new(None),
                unit_checks: RefCell::new(None) });
        }

        fixture.record_program_launches(&library)?;
        fixture.trace_program_launches(&library)?;
        let before = fixture.events()?.len();
        engine.prime_tp2()?;
        let steps: String = fixture.events()?[before..].chars().filter(|event| "kes".contains(*event)).collect();
        let every: Vec<_> = LAYERS.into_iter().flat_map(|layer| CAPACITIES.map(|rows| (layer, rows))).collect();
        for (card, ran) in ran.iter().enumerate() {
            let expected = if card < cards { &every[..] } else { &[] };
            assert_eq!(*ran.borrow(), expected, "card {card} of {cards}, {partial:?}");
        }
        // `k` is a step program: the router and the shared expert, later the input's quantization and the sum of BF16 rows
        // with the shared expert's. `e` is an expert launch, `s` drains a card.
        let add = usize::from(partial == PartialDtype::Bf16);
        let experts = format!("k{}{}s", "e".repeat(every.len()), "k".repeat(add));
        assert_eq!(steps, format!("{}{}", "kk".repeat(cards), experts.repeat(cards)), "{cards} cards, {partial:?}");
        let devices: Vec<i32> = fixture.program_launches(&library)?.iter().map(|launch| launch.device).collect();
        let expected = if cards == 1 { vec![0; 3] } else { [vec![0, 0, 1, 1], vec![0; 1 + add], vec![1; 1 + add]].concat() };
        assert_eq!(devices, expected, "{cards} cards, {partial:?}");
    }
    Ok(())
}
