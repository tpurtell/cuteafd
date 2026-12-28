//! The launches of one step, as data. [`Schedule::new`] turns the 72 layers into the list that a decode step and a
//! prefill unit both run; the engine launches it, and the tests read it. What differs from step to step is in the
//! uploaded tables and in [`Shape`], never in here.
//!
//! On two GPUs both run the same list, each on its own stream. A KDA layer and every MLP are split: each GPU has half of
//! the heads with their state and half of the MLP, and only halves of outputs are exchanged. An MLA layer is whole on
//! the GPU that owns its records, as [`MlaOwners`] says; the other one skips its launches and gets the output.
use crate::shared::bms_kernels::WRITER_POINTERS;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{MlaKvLayout, KV_BMS_MLA_CHANNELS};
use cuteafd_loader_ling33::families::ling33::{cache::{MlaOwners, PAGE_ROWS}, Ling33Attention, Ling33Config};
use std::{collections::BTreeSet, ops::Range};

/// A weight matrix that a row plane is multiplied with, in whatever form the package stores it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Matrix {
    // Kimi Delta Attention. `Q`, `K` and `V` are the projections in front of the short convolutions.
    Q,
    K,
    V,
    /// `f_proj`: the decay of the state.
    Decay,
    /// `g_proj` of a KDA layer: the gate of its output norm.
    OutGate,
    /// `b_proj`: one logit per head.
    Beta,
    // Gated sparse MLA.
    QA,
    KvA,
    QB,
    /// `g_proj` of an MLA layer: one logit per head.
    HeadGate,
    /// `o_proj` of a KDA layer, `dense` of an MLA layer.
    O,
    // The dense MLP of layers 0..4, the shared expert of the others.
    Gate,
    Up,
    Down,
}

/// A weight that a program takes as an operand, unencoded. Its region in the weight arena has T2's operand name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Weight {
    InputNorm(usize),
    PostNorm(usize),
    FinalNorm,
    /// FP32 `[32]`, once per card: the frequencies of the M-RoPE pairs.
    InvFreq,
    Router(usize),
    /// FP32.
    RouterBias(usize),
    // Kimi Delta Attention.
    /// `conv_w`: the three convolutions `q | k | v` in FP32, `[3 * width, 4]`.
    ConvW(usize),
    /// FP32.
    ALog(usize),
    /// FP32.
    DtBias(usize),
    ONorm(usize),
    // Gated sparse MLA.
    QNorm(usize),
    KvNorm(usize),
    /// `w_kc_t`: `w_kc` as `[heads, 512, 128]`.
    KeyUp(usize),
    /// `w_vc_t`: `w_vc` as `[heads, 128, 512]`.
    ValueUp(usize),
    /// `indexer.wq_b`, which the index producer multiplies itself.
    IndexQ(usize),
    /// `indexer.w_ikw`: `wk`, `weights_proj` and `wk_gate` one behind the other, `[288, 4096]`.
    IndexKw(usize),
    IndexNorm(usize),
    IndexNormBias(usize),
    /// `indexer.wk_gate_ape`.
    IndexApe(usize),
}

/// A buffer by what it holds. Row planes belong to the decode workspace or to one prefill slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Buf {
    // Uploaded for every step.
    /// Time, height and width of each row for the M-RoPE, three 64-bit numbers.
    Positions3d,
    /// Index of each row in its own sequence: pages, blocks and causality. Never a RoPE position.
    SeqPositions,
    /// Where each row's record goes: page and row in it.
    KvSlots,
    /// Where the index key of the block goes that a row belongs to: index page and block in it.
    PoolSlots,
    /// The sequence slot of each row's recurrent state and open block, and the first row of its sequence in the step.
    KdaSlots,
    SeqFirst,
    /// The record pages of each row's sequence, and its index pages with the number of complete blocks.
    PageTable,
    PoolTable,
    PoolLengths,
    /// For every index page of the pool, which one of its sequence it is. Kept on the card and updated when a page is given out.
    PoolLogical,
    // Row planes that live through a step.
    Hidden,
    Input,
    Delta,
    Shared,
    RouteIds,
    RouteWeights,
    /// The experts' input: FP8 rows, each with its exponents behind the values.
    Wire,
    /// The exponents of the first row of `Wire`.
    WireScales,
    // Row planes that a later layer writes again. Kimi Delta Attention first.
    KdaQ,
    KdaK,
    KdaV,
    KdaDecay,
    KdaGate,
    KdaBeta,
    KdaOut,
    // Gated sparse MLA.
    QA,
    KvA,
    QueryResidual,
    QueryRaw,
    Query,
    IndexFp8,
    IndexWeights,
    /// The blocks an indexer selects, then the records they and the open block stand for.
    Pools,
    Indices,
    Lengths,
    Attention,
    GateLogits,
    Values,
    // Feed-forward.
    Gate,
    Up,
    Activated,
    RouterLogits,
    // Program scratch: contents never outlive a launch.
    Scratch,
    TopkScratch,
    /// The recurrent state and the convolution's last inputs of all sequences, for the `n`-th KDA layer, and what a step
    /// keeps of its rows until they are accepted.
    KdaState(usize),
    KdaConv(usize),
    KdaReplay(usize),
    /// The same for the `n`-th MLA layer: every sequence's open block, and a step's rows of it.
    Tails(usize),
    IndexReplay(usize),
    /// Records and index keys of the `n`-th MLA layer.
    Records(usize),
    IndexKeys(usize),
    /// BMS records: the BF16 rows of every request's open page for the `n`-th MLA layer, the slot in there of each row of a
    /// step, and the rows of a prefill unit, from which its full pages are sealed. All layers share the last two.
    OpenRows(usize),
    OpenSlots,
    LaunchRows,
    Weight(Weight),
    /// Two GPUs: this GPU's half of an output, before both are added.
    Half,
}

impl Buf {
    /// The contents are still read after the part of a layer that wrote them ([`Layer`]). Other prefill units run in
    /// between, so every unit has such a buffer of its own; all others are shared.
    pub fn outlives_part(self) -> bool {
        matches!(self, Self::Hidden | Self::Input | Self::Delta | Self::Shared | Self::RouteIds | Self::RouteWeights
            | Self::Wire | Self::WireScales)
    }
}

/// Programs from the manifest. `programs.rs` has their names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kernel {
    /// Adds what is pending to the residual stream and normalizes it.
    Norm,
    /// Convolutions, recurrence and output norm of a KDA layer.
    Kda,
    RankPack,
    Absorb,
    /// The indexer's query and head weights, and the key of every block a row completes.
    IndexProducer,
    IndexTopk,
    IndexExpand,
    Attention,
    /// Values of the attended latents, times the gate of each head.
    GateValues,
    /// SwiGLU product at the width of a dense MLP or of a shared expert, and the shared expert's of layers that clamp.
    SwigluDense,
    SwigluShared,
    SwigluClamped,
    RouterScores,
    /// The experts' BF16 rows in FP8.
    ExpertInput,
}

/// A scalar of a program. Row counts and table shapes come from the [`Shape`] of the launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Value {
    Rows,
    /// 1 while the rows of a step may still be rejected: states and open blocks are then left as they are.
    Spec,
    /// The split plan of the decode attention, the same for every step of a deployment.
    PlanRows,
    /// The model has no YaRN: 1.
    RopeScale,
    /// Entries from one row's page table to the next; 0 means that all rows share one.
    PageStride,
    PoolWidth,
    PoolStride,
    /// Numbers between the open rows of two request slots, and between two launch rows, which only prefill writes.
    OpenStride(i64),
    LaunchStride,
    /// Blocks of the launch that quantizes the experts' input.
    QuantizeBlocks,
    Fixed(i32),
}

/// How two halves become an output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Join {
    /// Those of an encoded matrix, which are transformed after they are added.
    Matrix { layer: usize, matrix: Matrix },
    /// With Spark experts, GPU 0 adds the reply and GPU 1 contributes `Shared` directly.
    Experts { layer: usize },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    Program { kernel: Kernel, pointers: Vec<(&'static str, Buf)>, scalars: Vec<Value> },
    /// `output = input * matrix`.
    Project { layer: usize, matrix: Matrix, input: Buf, output: Buf },
    /// Several matrices over one input, which one launch may do.
    ProjectStack { layer: usize, matrices: Vec<Matrix>, input: Buf, outputs: Vec<Buf> },
    /// Top experts and their weights from the router's logits.
    SelectRoutes { layer: usize },
    /// Starts the routed experts on `Wire`: a request to the Sparks, or nothing on an RTX.
    SendExperts { layer: usize },
    /// `Delta` = routed experts + `Shared`. On two GPUs each contributes a part at the next join.
    LandExperts { layer: usize },
    /// Token rows into `Hidden`, image rows included.
    Embed,
    /// `Hidden` is complete before layer `boundary`. Drafters copy it here.
    Tap { boundary: usize },
    /// Vocabulary logits of the requested rows of `Input`.
    Head,
    /// Only with BMS records: turns the pages that a prefill unit completes in the `n`-th MLA layer into their final form.
    /// Before the attention those that are full; `after` it the page with which the call ends. A decode step seals nothing
    /// here, because its rows may still be rejected.
    Seal { n: usize, after: bool },
    // Two GPUs.
    /// `Hidden` of GPU 0 on GPU 1.
    Share,
    /// This GPU's half of the product with an encoded matrix that is split by its inputs, for [`Join::Matrix`].
    ProjectHalf { layer: usize, matrix: Matrix, input: Buf, output: Buf },
    /// Combine the two GPUs' parts into `output`.
    Join { join: Join, output: Buf },
    /// `Delta` of the GPU that owns an MLA layer onto the other one.
    Hand { owner: usize },
}

impl Op {
    /// The host, the Sparks or the other GPU take part, so no graph can hold it.
    pub fn joins(&self) -> bool {
        matches!(self, Self::SendExperts { .. } | Self::LandExperts { .. } | Self::Embed | Self::Tap { .. } | Self::Head | Self::Share
            | Self::Join { .. } | Self::Hand { .. })
    }

    /// Takes the widths of the step's tables as scalars. They grow with the longest sequence, so no graph holds such a launch.
    pub fn reads_widths(&self) -> bool {
        matches!(self, Self::Program { scalars, .. } if scalars.iter().any(|value| matches!(value, Value::PageStride | Value::PoolWidth | Value::PoolStride)))
    }

    /// Only GPU 0 has the embedding, the last norm, the head and the drafter's states.
    pub fn lead_only(&self) -> bool {
        match self {
            Self::Embed | Self::Tap { .. } | Self::Head => true,
            Self::Program { pointers, .. } => pointers.iter().any(|&(_, buf)| buf == Buf::Weight(Weight::FinalNorm)),
            _ => false,
        }
    }

    /// A prefill unit runs it once for each of its sequences: the prefill programs of these kernels take the rows and the
    /// tables of one, or count a sequence's first row from the first row of the launch.
    pub fn per_sequence(&self) -> bool {
        matches!(self, Self::Program { kernel: Kernel::Kda | Kernel::IndexProducer | Kernel::IndexTopk | Kernel::IndexExpand, .. })
    }

    /// Writes state that a step's rows must not change before they are accepted.
    pub fn speculates(&self) -> bool {
        matches!(self, Self::Program { scalars, .. } if scalars.contains(&Value::Spec))
    }
}

/// A weight as [`Schedule::reads_after`] lists it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Read {
    Weight(Weight),
    Matrix(usize, Matrix),
    Head,
}

/// A page table: `width` columns in use, and `stride` entries from one row's table to the next; 0 means that all
/// rows share one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Table {
    /// In entries, from the start of the buffer.
    pub offset: usize,
    pub width: usize,
    pub stride: usize,
}

impl Table {
    /// The kernels look a page up without checking the table. `entries` are there for `rows` rows.
    pub fn check(&self, name: &str, rows: usize, entries: usize) -> Result<()> {
        let Self { offset, width, stride } = *self;
        ensure!(width > 0, "Ling-3.3's {name} table has no columns");
        ensure!(stride == 0 || stride >= width, "Ling-3.3's {name} table has {width} columns, and its rows are only {stride} apart");
        let end = rows.saturating_sub(1).checked_mul(stride).and_then(|last| last.checked_add(offset)?.checked_add(width))
            .with_context(|| format!("Ling-3.3's {name} table: overflow"))?;
        ensure!(end <= entries, "Ling-3.3's {name} table ends at entry {end} for {rows} rows, and has {entries}");
        Ok(())
    }
}

/// What one launch works on: rows `first..first + rows` of every row plane, and its tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub first: usize,
    pub rows: usize,
    /// Whether the rows may still be rejected.
    pub spec: bool,
    /// Record pages, and index pages.
    pub pages: Table,
    pub pools: Table,
}

/// Part of the list that belongs together: a layer up to its FFN, or the FFN. The prefill executor calls for these
/// one by one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layer {
    pub layer: usize,
    /// Routed experts; otherwise a dense MLP.
    pub routed: bool,
    /// From the end of the layer before, its norm included, to the router's selection or the end of a dense MLP.
    pub front: Range<usize>,
    /// Shared expert, after the experts were sent.
    pub shared: Range<usize>,
    /// The experts' answer.
    pub land: Range<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    pub ops: Vec<Op>,
    /// For each of `ops`, the one GPU that runs it; `None` if all do.
    only: Vec<Option<usize>>,
    pub layers: Vec<Layer>,
    /// Before the first layer.
    pub entry: Range<usize>,
    /// After the last: final norm, last tap, head.
    pub exit: Range<usize>,
}

fn program(kernel: Kernel, pointers: &[(&'static str, Buf)], scalars: &[Value]) -> Op {
    Op::Program { kernel, pointers: pointers.to_vec(), scalars: scalars.to_vec() }
}

struct Builder<'c> {
    cfg: &'c Ling33Config,
    gpus: usize,
    owners: MlaOwners,
    kv: MlaKvLayout,
    ops: Vec<Op>,
    only: Vec<Option<usize>>,
    /// The GPU that alone runs what is pushed now.
    on: Option<usize>,
}

impl Builder<'_> {
    fn push(&mut self, op: Op) {
        self.only.push(if op.lead_only() { Some(0) } else { self.on });
        self.ops.push(op);
    }

    fn add_norm(&mut self, deltas: i32, weight: Weight) {
        self.push(program(Kernel::Norm, &[("residual", Buf::Hidden), ("delta0", Buf::Delta), ("delta1", Buf::Delta),
            ("weight", Buf::Weight(weight)), ("out", Buf::Input)], &[Value::Rows, Value::Fixed(deltas)]));
    }

    fn project(&mut self, layer: usize, matrix: Matrix, input: Buf, output: Buf) {
        self.push(Op::Project { layer, matrix, input, output });
    }

    /// A matrix split by its inputs: both GPUs' halves make the output.
    fn project_whole(&mut self, layer: usize, matrix: Matrix, input: Buf, output: Buf) {
        if self.gpus == 1 { return self.project(layer, matrix, input, output); }
        self.push(Op::ProjectHalf { layer, matrix, input, output: Buf::Half });
        self.push(Op::Join { join: Join::Matrix { layer, matrix }, output });
    }

    /// `n` counts the KDA layers.
    fn kda(&mut self, layer: usize, n: usize) {
        let weight = |w: fn(usize) -> Weight| Buf::Weight(w(layer));
        // The INT8 kernels take two or four matrices. Decay and OutGate are BF16, leaving V on its own.
        self.push(Op::ProjectStack { layer, matrices: vec![Matrix::Q, Matrix::K], input: Buf::Input,
            outputs: vec![Buf::KdaQ, Buf::KdaK] });
        self.project(layer, Matrix::V, Buf::Input, Buf::KdaV);
        self.project(layer, Matrix::Decay, Buf::Input, Buf::KdaDecay);
        self.project(layer, Matrix::OutGate, Buf::Input, Buf::KdaGate);
        self.project(layer, Matrix::Beta, Buf::Input, Buf::KdaBeta);
        self.push(program(Kernel::Kda, &[("q", Buf::KdaQ), ("k", Buf::KdaK), ("v", Buf::KdaV), ("decay", Buf::KdaDecay),
            ("gate", Buf::KdaGate), ("beta", Buf::KdaBeta), ("conv_w", weight(Weight::ConvW)), ("a_log", weight(Weight::ALog)),
            ("dt_bias", weight(Weight::DtBias)), ("o_norm", weight(Weight::ONorm)), ("conv_state", Buf::KdaConv(n)),
            ("state", Buf::KdaState(n)), ("slots", Buf::KdaSlots), ("seq_first", Buf::SeqFirst), ("out", Buf::KdaOut),
            ("replay", Buf::KdaReplay(n)), ("scratch", Buf::Scratch)], &[Value::Rows, Value::Spec]));
        self.project_whole(layer, Matrix::O, Buf::KdaOut, Buf::Delta);
    }

    /// `n` counts the MLA layers. The layer is whole on one GPU.
    fn mla(&mut self, layer: usize, n: usize) {
        let weight = |w: fn(usize) -> Weight| Buf::Weight(w(layer));
        let rope = [("positions", Buf::Positions3d), ("inv_freq", Buf::Weight(Weight::InvFreq))];
        let owner = (self.gpus == 2).then_some(self.owners.card(n, self.gpus));
        self.on = owner;
        self.project(layer, Matrix::QA, Buf::Input, Buf::QA);
        self.project(layer, Matrix::KvA, Buf::Input, Buf::KvA);
        let mut writer = program(Kernel::RankPack, &[("q_a", Buf::QA), ("kv_a", Buf::KvA), ("q_norm", weight(Weight::QNorm)),
            ("kv_norm", weight(Weight::KvNorm)), ("slots", Buf::KvSlots), rope[0], rope[1], ("q_resid", Buf::QueryResidual),
            ("kv_cache", Buf::Records(n))], &[Value::Rows, Value::RopeScale]);
        if let (true, Op::Program { pointers, scalars, .. }) = (self.kv.is_bms(), &mut writer) {
            pointers.extend(WRITER_POINTERS.iter().copied().zip([Buf::OpenRows(n), Buf::OpenSlots, Buf::LaunchRows]));
            // A request slot has the open pages of all MLA layers of this GPU.
            let layers = (0..self.cfg.mla_layers().len()).filter(|&other| self.owners.card(other, self.gpus) == self.owners.card(n, self.gpus)).count();
            scalars.splice(1..1, [Value::OpenStride((layers * PAGE_ROWS * KV_BMS_MLA_CHANNELS) as i64), Value::LaunchStride]);
        }
        self.push(writer);
        self.project(layer, Matrix::QB, Buf::QueryResidual, Buf::QueryRaw);
        self.push(program(Kernel::Absorb, &[("q_raw", Buf::QueryRaw), ("w_kc_t", weight(Weight::KeyUp)), rope[0], rope[1],
            ("query", Buf::Query)], &[Value::Rows, Value::RopeScale]));
        self.push(program(Kernel::IndexProducer, &[("x", Buf::Input), ("q_resid", Buf::QueryResidual),
            ("positions_3d", Buf::Positions3d), rope[1], ("pool_slots", Buf::PoolSlots), ("seq_positions", Buf::SeqPositions),
            ("kda_slots", Buf::KdaSlots), ("seq_first", Buf::SeqFirst), ("w_iq", weight(Weight::IndexQ)),
            ("w_ikw", weight(Weight::IndexKw)), ("k_norm_w", weight(Weight::IndexNorm)), ("k_norm_b", weight(Weight::IndexNormBias)),
            ("ape", weight(Weight::IndexApe)), ("tails", Buf::Tails(n)), ("replay", Buf::IndexReplay(n)),
            ("index_cache", Buf::IndexKeys(n)), ("q_fp8", Buf::IndexFp8), ("head_weights", Buf::IndexWeights),
            ("scratch", Buf::Scratch)], &[Value::Rows, Value::Spec]));
        self.push(program(Kernel::IndexTopk, &[("q_fp8", Buf::IndexFp8), ("weights", Buf::IndexWeights),
            ("index_k_cache", Buf::IndexKeys(n)), ("page_table", Buf::PoolTable), ("cache_lengths", Buf::PoolLengths),
            ("output_indices", Buf::Pools), ("scratch", Buf::TopkScratch)], &[Value::Rows, Value::PoolWidth, Value::PoolStride]));
        self.push(program(Kernel::IndexExpand, &[("positions", Buf::SeqPositions), ("pools", Buf::Pools),
            ("pool_logical", Buf::PoolLogical), ("page_table", Buf::PageTable), ("indices", Buf::Indices),
            ("lengths", Buf::Lengths)], &[Value::Rows, Value::PageStride]));
        if self.kv.is_bms() { self.push(Op::Seal { n, after: false }); }
        self.push(program(Kernel::Attention, &[("q", Buf::Query), ("kv_cache", Buf::Records(n)), ("indices", Buf::Indices),
            ("lengths", Buf::Lengths), ("out", Buf::Attention), ("scratch", Buf::Scratch)], &[Value::Rows, Value::PlanRows]));
        if self.kv.is_bms() { self.push(Op::Seal { n, after: true }); }
        self.project(layer, Matrix::HeadGate, Buf::Input, Buf::GateLogits);
        self.push(program(Kernel::GateValues, &[("attn", Buf::Attention), ("w_vc_t", weight(Weight::ValueUp)),
            ("g_logits", Buf::GateLogits), ("out", Buf::Values)], &[Value::Rows]));
        self.project(layer, Matrix::O, Buf::Values, Buf::Delta);
        self.on = None;
        if let Some(owner) = owner { self.push(Op::Hand { owner }); }
    }

    /// A dense MLP, or the shared expert, whose halves are added together with those of the routed experts.
    fn mlp(&mut self, layer: usize, kernel: Kernel, output: Buf) {
        self.push(Op::ProjectStack { layer, matrices: vec![Matrix::Gate, Matrix::Up], input: Buf::Input,
            outputs: vec![Buf::Gate, Buf::Up] });
        // The program that clamps calls its output `out`.
        let product = if kernel == Kernel::SwigluClamped { "out" } else { "hidden" };
        self.push(program(kernel, &[("gate", Buf::Gate), ("up", Buf::Up), (product, Buf::Activated)], &[Value::Rows]));
        if output == Buf::Shared { self.project(layer, Matrix::Down, Buf::Activated, output) }
        else { self.project_whole(layer, Matrix::Down, Buf::Activated, output) }
    }
}

impl Schedule {
    /// The list that each of `gpus` GPUs runs. `taps`: the boundaries whose hidden states a drafter reads, as numbers
    /// of layers. Without BMS records, and with the MLA layers by turns.
    pub fn new(cfg: &Ling33Config, gpus: usize, taps: &[usize]) -> Self { Self::over(cfg, gpus, MlaOwners::ByTurns, taps, MlaKvLayout::Fp8) }

    /// As [`Self::new`], for the `owners` of the MLA layers and the records `kv`: with BMS pages the list also writes the rows of open pages, and seals.
    pub fn over(cfg: &Ling33Config, gpus: usize, owners: MlaOwners, taps: &[usize], kv: MlaKvLayout) -> Self {
        assert!(matches!(gpus, 1 | 2), "Ling-3.3 runs on one or two GPUs");
        let mut b = Builder { cfg, gpus, owners, kv, ops: Vec::new(), only: Vec::new(), on: None };
        b.push(Op::Embed);
        if gpus == 2 { b.push(Op::Share); }
        let entry = 0..b.ops.len();
        let mut layers = Vec::new();
        let (mut kda, mut mla) = (0, 0);
        for layer in 0..cfg.layers {
            let front = b.ops.len();
            // The FFN output of the layer before is still to be added.
            b.add_norm(i32::from(layer > 0), Weight::InputNorm(layer));
            if taps.contains(&layer) { b.push(Op::Tap { boundary: layer }); }
            match cfg.attention[layer] {
                Ling33Attention::Kda => { b.kda(layer, kda); kda += 1; }
                Ling33Attention::SparseMla => { b.mla(layer, mla); mla += 1; }
            }
            b.add_norm(1, Weight::PostNorm(layer));
            let routed = cfg.is_moe(layer);
            if routed {
                b.push(program(Kernel::RouterScores, &[("x", Buf::Input), ("w", Buf::Weight(Weight::Router(layer))),
                    ("out", Buf::RouterLogits)], &[Value::Rows]));
                b.push(Op::SelectRoutes { layer });
                // The program has a fourth pointer that it does not use.
                b.push(program(Kernel::ExpertInput, &[("source_ptr", Buf::Input), ("values_ptr", Buf::Wire),
                    ("scale_rows_ptr", Buf::WireScales), ("scale_mma_ptr", Buf::Scratch)], &[Value::Rows, Value::QuantizeBlocks]));
            } else {
                b.mlp(layer, Kernel::SwigluDense, Buf::Delta);
            }
            let front = front..b.ops.len();
            let (mut shared, mut land) = (front.end..front.end, front.end..front.end);
            if routed {
                b.push(Op::SendExperts { layer });
                shared.start = b.ops.len();
                let clamped = b.cfg.shared_limits[layer] != 0.0;
                b.mlp(layer, if clamped { Kernel::SwigluClamped } else { Kernel::SwigluShared }, Buf::Shared);
                shared.end = b.ops.len();
                b.push(Op::LandExperts { layer });
                if gpus == 2 { b.push(Op::Join { join: Join::Experts { layer }, output: Buf::Delta }); }
                land = shared.end..b.ops.len();
            }
            layers.push(Layer { layer, routed, front, shared, land });
        }
        let exit = b.ops.len();
        b.add_norm(1, Weight::FinalNorm);
        if taps.contains(&cfg.layers) { b.push(Op::Tap { boundary: cfg.layers }); }
        b.push(Op::Head);
        let exit = exit..b.ops.len();
        Self { ops: b.ops, only: b.only, layers, entry, exit }
    }

    /// Whether units seal the pages of BMS records.
    pub fn bms(&self) -> bool { self.ops.iter().any(|op| matches!(op, Op::Seal { .. })) }

    /// Whether GPU `gpu` runs launch `at`.
    pub fn runs_on(&self, at: usize, gpu: usize) -> bool { self.only[at].is_none_or(|only| only == gpu) }

    /// The weights that are read after the experts of `layer`, up to the next ones, in order: what a prefetch may load
    /// while those experts run.
    pub fn reads_after(&self, layer: usize) -> Vec<Read> {
        let range = self.layers.get(layer + 1).map_or(self.exit.clone(), |next| next.front.clone());
        let mut out = Vec::new();
        for op in &self.ops[range] {
            match op {
                Op::Program { pointers, .. } => out.extend(pointers.iter().filter_map(|&(_, buf)| match buf {
                    Buf::Weight(weight) => Some(Read::Weight(weight)),
                    _ => None,
                })),
                &Op::Project { layer, matrix, .. } | &Op::ProjectHalf { layer, matrix, .. } => out.push(Read::Matrix(layer, matrix)),
                Op::ProjectStack { layer, matrices, .. } => out.extend(matrices.iter().map(|&matrix| Read::Matrix(*layer, matrix))),
                Op::Head => out.push(Read::Head),
                _ => {}
            }
        }
        out
    }

    /// Whether launch `at` is a send of experts that are on the cards: nothing is sent, and nothing is launched for it.
    pub fn sends_nothing(&self, at: usize, on_cards: &BTreeSet<usize>) -> bool {
        matches!(self.ops[at], Op::SendExperts { layer } if on_cards.contains(&layer))
    }

    /// What a graph can hold, in order: the runs of launches between two joins, and between the launches that take the widths of
    /// the tables. The experts of the layers `on_cards` are not sent anywhere, so their send ends no run.
    pub fn sections(&self, on_cards: &BTreeSet<usize>) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut start = 0;
        for (at, op) in self.ops.iter().enumerate() {
            if !(op.joins() && !self.sends_nothing(at, on_cards) || op.reads_widths()) { continue; }
            if start < at { out.push(start..at); }
            start = at + 1;
        }
        if start < self.ops.len() { out.push(start..self.ops.len()); }
        out
    }
}

#[cfg(test)]
#[path = "layers_tests.rs"]
mod tests;
