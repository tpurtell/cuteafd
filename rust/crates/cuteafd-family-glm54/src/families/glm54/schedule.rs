//! The launches of one step, as data. [`Schedule::new`] turns the layer plan into the list that a decode step and a
//! prefill unit both run; the engine launches it eagerly or records it into graphs, and the tests run it on a
//! machine of hashes. What differs from step to step is in the uploaded tables and in [`Shape`], never in here.
//!
//! On two GPUs both run the same list, each on its own stream, with half of the heads and of every MLP and with every
//! other page. Then decode and prefill have lists of their own ([`Phase`]). Residual, routes and selections of rows are
//! the same on both, so only halves are exchanged. A wait comes after every push that the other GPU needs to get that
//! far, and a receive buffer is written again only after an exchange that follows its last use.
use crate::shared::bms_kernels::WRITER_POINTERS;
use anyhow::{ensure, Context, Result};
use cuteafd_core::KV_BMS_MLA_CHANNELS;
use cuteafd_loader_glm54::families::glm54::{cache::bms_banks, window::PAGE_ROWS, GlmLoopConfig, KvBank, LayerPlan, LogicalLayer, TopK};
use std::{collections::BTreeSet, ops::Range};

/// A weight matrix that a row plane is multiplied with, in whatever form the package stores it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Matrix {
    QA,
    KvA,
    QB,
    O,
    /// The indexer's query projection.
    IndexQ,
    /// The indexer's key projection and head weights, joined in BF16: 128 + 32 outputs.
    IndexKw,
    /// The indexer's key projection alone, when stored as a native FITQ matrix (`[128, 6144]`).
    IndexK,
    /// The indexer's head weights alone (`[32, 6144]` BF16), paired with an encoded [`Self::IndexK`].
    IndexWeights,
    Gate,
    Up,
    Down,
}

/// A weight that a program takes as an operand. Layers are physical ones.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Weight {
    InputNorm(usize),
    PostNorm(usize),
    FinalNorm,
    QNorm(usize),
    KvNorm(usize),
    /// `kv_b`'s key and value halves.
    KeyUp(usize),
    ValueUp(usize),
    IndexNorm(usize),
    IndexNormBias(usize),
    Router(usize),
    LoopGate(usize),
    LoopGateBias(usize),
}

/// A buffer by what it holds. Row planes belong to the decode workspace or to one prefill slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Buf {
    // Uploaded once: the 1D RoPE table, the axis of each frequency pair, and 0, 1, 2, ...
    CosSin,
    Axes,
    RowIndex,
    // Uploaded for every step.
    /// Absolute token index: pages, causality and windows. Never a RoPE position.
    Positions,
    RopePositions,
    HistorySlots,
    WindowSlots,
    PageTable,
    CacheLengths,
    TopkLengths,
    WindowTable,
    // Row planes that live through a step.
    CosSinRows,
    Hidden,
    CycleInput,
    Beta,
    /// Index rows of the second cycle for the `n`-th selection of the first, and their lengths.
    LoopRows(usize),
    LoopLengths(usize),
    /// The latest selection of an indexer.
    Topk,
    // Row planes that a later layer writes again.
    Input,
    Delta,
    Stage,
    RankRows,
    QueryResidual,
    Query,
    IndexQuery,
    IndexKw,
    IndexFp8,
    IndexWeights,
    Attention,
    Values,
    Gate,
    Up,
    Activated,
    RouterLogits,
    RouteIds,
    RouteWeights,
    /// The experts' input: FP8 rows, each with its exponents behind the values.
    Wire,
    /// The exponents of the first row of `Wire`.
    WireScales,
    Shared,
    // Program scratch: contents never outlive a launch.
    Scratch,
    TopkScratch,
    /// BMS records: the BF16 rows of every request's open page for one bank, the slot in there of each row of a step, and
    /// the BF16 rows of a prefill unit. Windows are banks behind the history.
    OpenRows(usize),
    OpenSlots,
    LaunchRows,
    /// A layer's records: history pages, and in looped layers the window pages behind them.
    Records(usize),
    /// Keys of the `n`-th indexer.
    IndexKeys(usize),
    Weight(Weight),
    // Two GPUs. `slot` is one of two places that layers take in turn.
    /// This GPU's half of an output, before both are added.
    Half,
    /// The queries of all heads, and in them the place of this GPU's heads.
    Queries { slot: usize },
    OwnQueries { slot: usize },
    /// This GPU's best positions with their scores, and those of both GPUs side by side.
    Scores,
    Picks,
    AllScores { slot: usize },
    AllPicks { slot: usize },
    /// What this GPU's rows give for one half of the heads, and the logarithm of their weight.
    HeadPart(Heads),
    HeadMass(Heads),
    /// The same for this GPU's heads, from the rows of GPU `gpu`.
    PartOf { gpu: usize, slot: usize },
    MassOf { gpu: usize, slot: usize },
    /// All pages of a prefill unit's sequence, for one layer.
    StagedRecords,
    StagedKeys,
}

/// Half of the attention heads, as a GPU sees them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Heads { Own, Peer }

/// The two lists of a deployment on two GPUs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Phase {
    /// Every GPU attends to its own pages for all heads.
    Decode,
    /// Every GPU gathers all pages of the sequence and attends for its own heads.
    Prefill,
}

/// What the GPUs send each other in the middle of a layer's attention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Swap { Queries, Candidates, Heads }

/// The receive buffer of a join. Units overlap, so it is not the layer that decides: between two uses of a buffer lies
/// the join in the other one, which the peer sends only after it has read this one.
#[derive(Debug, Default)]
pub struct Turns(std::cell::Cell<usize>);

impl Turns {
    pub fn next(&self) -> usize { self.0.replace(1 - self.0.get()) }
}

/// How two halves become an output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Join {
    /// Those of an encoded matrix, which are transformed after they are added.
    Matrix { layer: usize, matrix: Matrix },
    /// With Spark experts, GPU 0 adds the reply and GPU 1 contributes `Shared` directly.
    Experts { physical: usize },
}

impl Buf {
    /// The contents are still read after the part of a layer that wrote them ([`Layer`]). Other prefill units run in
    /// between, so every unit has such a buffer of its own; all others are shared.
    pub fn outlives_part(self) -> bool {
        matches!(self, Self::CosSinRows | Self::Hidden | Self::CycleInput | Self::Beta | Self::LoopRows(_)
            | Self::LoopLengths(_) | Self::Topk | Self::Input | Self::Delta | Self::RouteIds | Self::RouteWeights
            | Self::Wire | Self::WireScales | Self::Shared)
    }
}

/// Programs from the manifest. `programs.rs` has their names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kernel {
    RopeRows,
    Norm,
    LoopBoundary,
    RankPack,
    Absorb,
    QueryRope,
    IndexPost,
    IndexTopk,
    LoopIndices,
    /// Attention over one bank, 2048 candidates.
    Attention,
    /// Attention over both banks, 2048 + 128 candidates.
    LoopAttention,
    /// Two GPUs: a GPU's own best positions, the choice among those of both, attention of half of the heads over a
    /// GPU's own rows in either width, and the sum of two such parts.
    ScoredTopk,
    Merge,
    Partial(Heads),
    LoopPartial(Heads),
    Combine,
    Values,
    /// SwiGLU product at the width of a dense MLP or of a shared expert.
    SwigluDense,
    SwigluShared,
    RouterScores,
    /// The experts' BF16 rows in FP8.
    ExpertInput,
}

/// A scalar of a program. Row counts and table shapes come from the [`Shape`] of the launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Value {
    Rows,
    /// The split plan of the decode attention, the same for every step of a deployment.
    PlanRows,
    TableWidth,
    TableStride,
    WindowWidth,
    WindowStride,
    /// Which of the two GPUs this is.
    Gpu,
    /// History pages of the longest sequence, which sizes the program's scratch.
    AdmittedPages,
    /// Numbers between the open rows of two request slots, and between two launch rows, which only prefill writes.
    OpenStride(i64),
    LaunchStride,
    /// Blocks of the launch that quantizes the experts' input.
    QuantizeBlocks,
    Fixed(i32),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    Program { kernel: Kernel, pointers: Vec<(&'static str, Buf)>, scalars: Vec<Value> },
    /// `output = input * matrix`.
    Project { layer: usize, matrix: Matrix, input: Buf, output: Buf },
    /// Two matrices over one input, which one launch may do.
    ProjectPair { layer: usize, matrices: [Matrix; 2], input: Buf, outputs: [Buf; 2] },
    /// The rows of `Stage` into columns `columns` of `target` (`RankRows` or `IndexKw`).
    PackRows { target: Buf, columns: Range<usize> },
    /// Top experts and their weights from the router's logits.
    SelectRoutes { layer: usize },
    /// Starts the routed experts on `Wire`: a request to the Sparks, or nothing on an RTX. The experts are those of
    /// `physical`, which a looped layer calls once per cycle; `logical` tells the calls apart.
    SendExperts { logical: usize, physical: usize },
    /// `Delta` = routed experts + `Shared`. On two GPUs each contributes a part at the next join.
    LandExperts { logical: usize, physical: usize },
    /// Token rows into `Hidden`, image rows included.
    Embed,
    /// `Hidden` is complete before logical layer `boundary`: with the FFN output of the layer before it, and at the
    /// end of a cycle with the blend. Drafters copy it here.
    Tap { boundary: usize },
    /// Vocabulary logits of the requested rows of `Input`.
    Head,
    /// Only in prefill with BMS records: turns the unit's pages of a bank into their final form. Before the attention those
    /// that are complete; `after` the last one that reads it, the page with which a call ends.
    Seal { bank: usize, second: bool, after: bool },
    // Two GPUs.
    /// `Hidden` of GPU 0 on GPU 1. Afterwards each has seen all that the other had queued before.
    Share,
    /// This GPU's half of the product with an encoded matrix that is split by its inputs, for [`Join::Matrix`].
    ProjectHalf { layer: usize, matrix: Matrix, input: Buf, output: Buf },
    Push { swap: Swap, slot: usize },
    Wait { swap: Swap, slot: usize },
    /// Combine the two GPUs' parts into `output`.
    Join { join: Join, output: Buf },
    /// The pages of the unit's sequence into the staging buffer. The second cycle reads the records that the first has
    /// written, so with those of the unit itself, and its own window.
    Gather { bank: usize, keys: Option<usize>, second: bool },
    /// The unit's rows from the staging buffer into the pages that this GPU owns.
    Store { bank: usize, keys: Option<usize>, second: bool },
}

impl Op {
    /// The host, the Sparks or the other GPU take part, so no graph can hold it.
    pub fn joins(&self) -> bool {
        matches!(self, Self::SendExperts { .. } | Self::LandExperts { .. } | Self::Embed | Self::Tap { .. } | Self::Head | Self::Share
            | Self::Seal { .. } | Self::Push { .. } | Self::Wait { .. } | Self::Join { .. } | Self::Gather { .. } | Self::Store { .. })
    }

    /// The width of the page table is part of the launch.
    pub fn reads_table(&self) -> bool {
        matches!(self, Self::Program { scalars, .. } if scalars.iter().any(|value| matches!(value, Value::TableWidth | Value::TableStride)))
    }

    /// Only GPU 0 has the embedding, the last norm, the head and the drafter's states.
    pub fn lead_only(&self) -> bool {
        match self {
            Self::Embed | Self::Tap { .. } | Self::Head => true,
            Self::Program { pointers, .. } => pointers.iter().any(|&(_, buf)| buf == Buf::Weight(Weight::FinalNorm)),
            _ => false,
        }
    }

    /// Reads a page table, of which a prefill unit has one per sequence.
    pub fn per_sequence(&self) -> bool {
        matches!(self, Self::Program { kernel: Kernel::IndexTopk | Kernel::LoopIndices, .. })
    }
}

/// A weight as [`Schedule::reads_after`] lists it. Layers are physical ones.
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
    /// The kernels look a page up without checking the table: they divide by its width, and read behind a list that is too
    /// short. `entries` are there for `rows` rows.
    pub fn check(&self, name: &str, rows: usize, entries: usize) -> Result<()> {
        let Self { offset, width, stride } = *self;
        ensure!(width > 0, "GLM-5.4's {name} table has no columns");
        ensure!(stride == 0 || stride >= width, "GLM-5.4's {name} table has {width} columns, and its rows are only {stride} apart");
        let end = rows.saturating_sub(1).checked_mul(stride).and_then(|last| last.checked_add(offset)?.checked_add(width))
            .with_context(|| format!("GLM-5.4's {name} table: overflow"))?;
        ensure!(end <= entries, "GLM-5.4's {name} table ends at entry {end} for {rows} rows, and has {entries}");
        Ok(())
    }
}

/// What one launch works on: rows `first..first + rows` of every row plane, and its tables.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Shape {
    pub first: usize,
    pub rows: usize,
    pub history: Table,
    pub window: Table,
}

/// Part of the list that belongs together: a logical layer up to its FFN, or the FFN. The prefill executor calls
/// for these one by one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Layer {
    pub logical: usize,
    pub physical: usize,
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
    cfg: &'c GlmLoopConfig,
    /// On two GPUs.
    phase: Option<Phase>,
    /// The list seals the pages of BMS records.
    seals: bool,
    /// Physical layers whose `indexer.wk` is natively FITQ-encoded (run separately from `weights_proj`).
    encoded_index_k: &'c BTreeSet<usize>,
    ops: Vec<Op>,
    /// Logical layers whose selection a later cycle uses, in order.
    kept: Vec<usize>,
    /// History banks, and those that the second pass reads again.
    histories: usize,
    reread: Vec<usize>,
}

impl Builder<'_> {
    fn add_norm(&mut self, deltas: i32, weight: Weight) {
        self.ops.push(program(Kernel::Norm, &[("residual", Buf::Hidden), ("delta0", Buf::Delta), ("delta1", Buf::Delta),
            ("weight", Buf::Weight(weight)), ("out", Buf::Input)], &[Value::Rows, Value::Fixed(deltas)]));
    }

    fn project(&mut self, layer: usize, matrix: Matrix, input: Buf, output: Buf) {
        self.ops.push(Op::Project { layer, matrix, input, output });
    }

    /// A matrix split by its inputs: both GPUs' halves make the output.
    fn project_whole(&mut self, layer: usize, matrix: Matrix, input: Buf, output: Buf) {
        if self.phase.is_none() { return self.project(layer, matrix, input, output); }
        self.ops.push(Op::ProjectHalf { layer, matrix, input, output: Buf::Half });
        self.ops.push(Op::Join { join: Join::Matrix { layer, matrix }, output });
    }

    fn attention(&mut self, layer: &LogicalLayer) {
        let p = layer.physical;
        let slot = layer.logical % 2;
        let weight = |w: fn(usize) -> Weight| Buf::Weight(w(p));
        let rope = [("positions", Buf::RowIndex), ("cos_sin", Buf::CosSinRows)];
        // A window layer writes its records into its own pages of the buffer of the layer it is paired with.
        let (bank, slots, second) = match layer.kv {
            KvBank::History { bank } => (bank, Buf::HistorySlots, false),
            KvBank::Window { history, .. } => (history, Buf::WindowSlots, true),
        };
        // The rows of a page that is still open lie next to the banks in BF16, by banks of their own: the windows follow the
        // history.
        let open = match layer.kv { KvBank::History { bank } => bank, KvBank::Window { bank, .. } => self.histories + bank };
        let indexer = match layer.topk { TopK::Indexer { bank } => Some(bank), TopK::From { .. } => None };
        let staged = self.phase == Some(Phase::Prefill);
        let records = if staged { Buf::StagedRecords } else { Buf::Records(bank) };
        let query = if self.phase == Some(Phase::Decode) { Buf::OwnQueries { slot } } else { Buf::Query };
        if staged { self.ops.push(Op::Gather { bank, keys: indexer, second }); }
        let q = self.cfg.q_lora_rank;
        self.project(p, Matrix::QA, Buf::Input, Buf::Stage);
        self.ops.push(Op::PackRows { target: Buf::RankRows, columns: 0..q });
        self.project(p, Matrix::KvA, Buf::Input, Buf::Stage);
        self.ops.push(Op::PackRows { target: Buf::RankRows, columns: q..q + self.cfg.kv_lora_rank + self.cfg.qk_rope_head_dim });
        let mut writer = program(Kernel::RankPack, &[("qkv", Buf::RankRows), ("q_norm", weight(Weight::QNorm)),
            ("kv_norm", weight(Weight::KvNorm)), rope[0], ("slots", slots), rope[1], ("q_resid", Buf::QueryResidual),
            ("cache", records)], &[Value::Rows]);
        if let (true, Op::Program { pointers, scalars, .. }) = (self.cfg.kv_cache.is_bms(), &mut writer) {
            pointers.extend(WRITER_POINTERS.iter().copied().zip([Buf::OpenRows(open), Buf::OpenSlots, Buf::LaunchRows]));
            scalars.extend([Value::OpenStride((bms_banks(self.cfg) * PAGE_ROWS * KV_BMS_MLA_CHANNELS) as i64), Value::LaunchStride]);
        }
        self.ops.push(writer);
        self.project(p, Matrix::QB, Buf::QueryResidual, Buf::Stage);
        self.ops.push(program(Kernel::Absorb,
            &[("a", Buf::Stage), ("w", weight(Weight::KeyUp)), ("out", query)], &[Value::Rows]));
        self.ops.push(program(Kernel::QueryRope,
            &[("q", Buf::Stage), rope[0], rope[1], ("query", query)], &[Value::Rows]));
        if self.phase == Some(Phase::Decode) { self.ops.push(Op::Push { swap: Swap::Queries, slot }); }
        if let Some(bank) = indexer {
            let keys = if staged { Buf::StagedKeys } else { Buf::IndexKeys(bank) };
            self.project(p, Matrix::IndexQ, Buf::QueryResidual, Buf::IndexQuery);
            if self.encoded_index_k.contains(&p) {
                let k_dim = self.cfg.index_head_dim;
                self.project(p, Matrix::IndexK, Buf::Input, Buf::Stage);
                self.ops.push(Op::PackRows { target: Buf::IndexKw, columns: 0..k_dim });
                self.project(p, Matrix::IndexWeights, Buf::Input, Buf::Stage);
                self.ops.push(Op::PackRows { target: Buf::IndexKw, columns: k_dim..k_dim + self.cfg.index_heads });
            } else {
                self.project(p, Matrix::IndexKw, Buf::Input, Buf::IndexKw);
            }
            self.ops.push(program(Kernel::IndexPost, &[("iq", Buf::IndexQuery), ("kw", Buf::IndexKw), rope[0],
                ("slots", Buf::HistorySlots), rope[1], ("k_weight", weight(Weight::IndexNorm)),
                ("k_bias", weight(Weight::IndexNormBias)), ("q_fp8", Buf::IndexFp8), ("head_weights", Buf::IndexWeights),
                ("cache", keys)], &[Value::Rows]));
            if self.phase == Some(Phase::Decode) {
                self.ops.push(program(Kernel::ScoredTopk, &[("q", Buf::IndexFp8), ("weights", Buf::IndexWeights), ("cache", keys),
                    ("table", Buf::PageTable), ("lengths", Buf::CacheLengths), ("indices", Buf::Picks), ("scores", Buf::Scores),
                    ("scratch", Buf::TopkScratch)], &[Value::Rows, Value::TableWidth, Value::TableStride, Value::Fixed(2), Value::Gpu,
                    Value::AdmittedPages]));
                self.ops.push(Op::Push { swap: Swap::Candidates, slot });
                self.ops.push(Op::Wait { swap: Swap::Candidates, slot });
                // Both ranks push queries before candidates. Wait for both here so the merge, saved loop indices
                // and peer-head partial can run in one local decode graph, before the next push.
                self.ops.push(Op::Wait { swap: Swap::Queries, slot });
                // Both choose the same positions, and each keeps those on its own pages.
                self.ops.push(program(Kernel::Merge, &[("scores", Buf::AllScores { slot }), ("indices", Buf::AllPicks { slot }),
                    ("out_scores", Buf::Scores), ("out_indices", Buf::Picks), ("table", Buf::PageTable), ("local_slots", Buf::Topk),
                    ("local_lengths", Buf::TopkLengths)], &[Value::Rows, Value::TableStride, Value::Gpu]));
            } else {
                self.ops.push(program(Kernel::IndexTopk, &[("q_fp8", Buf::IndexFp8), ("weights", Buf::IndexWeights),
                    ("index_k_cache", keys), ("page_table", Buf::PageTable), ("cache_lengths", Buf::CacheLengths),
                    ("output_indices", Buf::Topk), ("scratch", Buf::TopkScratch)],
                    &[Value::Rows, Value::TableWidth, Value::TableStride]));
            }
            if let Some(n) = self.kept.iter().position(|&logical| logical == layer.logical) {
                self.ops.push(program(Kernel::LoopIndices, &[("topk", Buf::Topk), ("topk_lengths", Buf::TopkLengths),
                    ("positions", Buf::Positions), ("window_pages", Buf::WindowTable), ("indices", Buf::LoopRows(n)),
                    ("lengths", Buf::LoopLengths(n))], &[Value::Rows, Value::WindowWidth, Value::WindowStride]));
            }
        }
        let (kernel, indices, lengths) = match (layer.kv, layer.topk) {
            (KvBank::Window { .. }, TopK::From { logical }) => {
                let n = self.kept.iter().position(|&kept| kept == logical).expect("the plan's own selection");
                (Kernel::LoopAttention, Buf::LoopRows(n), Buf::LoopLengths(n))
            }
            // The selection of the latest indexer, this layer's own included, is still in place.
            _ => (Kernel::Attention, Buf::Topk, Buf::TopkLengths),
        };
        if self.phase == Some(Phase::Decode) {
            let part = |heads| program(if kernel == Kernel::Attention { Kernel::Partial(heads) } else { Kernel::LoopPartial(heads) },
                // One bank holds the records of both cycles, so the programs' second one has no rows.
                &[("q", Buf::Queries { slot }), ("cache", records), ("indices", indices), ("lengths", lengths), ("extra_cache", records),
                    ("extra_indices", indices), ("extra_lengths", lengths), ("out", Buf::HeadPart(heads)), ("lse", Buf::HeadMass(heads)),
                    ("scratch", Buf::Scratch)], &[Value::Rows]);
            if indexer.is_none() { self.ops.push(Op::Wait { swap: Swap::Queries, slot }); }
            self.ops.extend([part(Heads::Peer), Op::Push { swap: Swap::Heads, slot },
                part(Heads::Own), Op::Wait { swap: Swap::Heads, slot },
                // The operands stand in the same order on both GPUs. The model has no sink, so nothing reads that one.
                program(Kernel::Combine, &[("o0", Buf::PartOf { gpu: 0, slot }), ("l0", Buf::MassOf { gpu: 0, slot }),
                    ("o1", Buf::PartOf { gpu: 1, slot }), ("l1", Buf::MassOf { gpu: 1, slot }), ("sink", Buf::Scratch),
                    ("out", Buf::Attention)], &[Value::Rows])]);
        } else {
            if self.seals { self.ops.push(Op::Seal { bank, second, after: false }); }
            self.ops.push(program(kernel, &[("q", query), ("kv_cache", records), ("indices", indices),
                ("lengths", lengths), ("out", Buf::Attention), ("scratch", Buf::Scratch)], &[Value::Rows, Value::PlanRows]));
        }
        if self.seals {
            // The second pass still reads the page with which the first one has ended, and must find it as the first did.
            if second || !self.reread.contains(&bank) { self.ops.push(Op::Seal { bank, second: false, after: true }); }
            if second { self.ops.push(Op::Seal { bank, second, after: true }); }
        }
        // Before the join: whoever has waited for that finds the rows stored.
        if staged { self.ops.push(Op::Store { bank, keys: indexer, second }); }
        self.ops.push(program(Kernel::Values,
            &[("a", Buf::Attention), ("w", weight(Weight::ValueUp)), ("out", Buf::Values)], &[Value::Rows]));
        self.project_whole(p, Matrix::O, Buf::Values, Buf::Delta);
    }

    /// A dense MLP, or the shared expert, whose halves are added together with those of the routed experts.
    fn mlp(&mut self, layer: usize, kernel: Kernel, output: Buf) {
        self.ops.push(Op::ProjectPair { layer, matrices: [Matrix::Gate, Matrix::Up], input: Buf::Input,
            outputs: [Buf::Gate, Buf::Up] });
        self.ops.push(program(kernel, &[("gate", Buf::Gate), ("up", Buf::Up), ("hidden", Buf::Activated)], &[Value::Rows]));
        if output == Buf::Shared { self.project(layer, Matrix::Down, Buf::Activated, output) }
        else { self.project_whole(layer, Matrix::Down, Buf::Activated, output) }
    }
}

impl Schedule {
    /// Decode one native draft layer from fused embedding/hidden rows through the shared head.
    /// The first pass owns the index bank. Later passes only read its compacted selection.
    pub(super) fn mtp_step(cfg: &GlmLoopConfig, pair: bool, reuse: bool) -> Vec<Op> {
        let layer = LogicalLayer { logical: 0, physical: cfg.layers,
            region: cuteafd_loader_glm54::families::glm54::Region::Coda,
            kv: KvBank::History { bank: 0 },
            topk: if reuse { TopK::From { logical: 0 } } else { TopK::Indexer { bank: 0 } } };
        let plan = LayerPlan { layers: vec![layer], cycles: vec![], history_banks: 1, window_banks: 0, index_banks: 1 };
        let list = Self::build(cfg, &plan, &[], pair.then_some(Phase::Decode), false, &BTreeSet::new());
        // Fused rows already occupy Hidden on rank zero. Retain the TP2 broadcast and RoPE rows.
        // All routed experts are local. There is no send between the router and shared MLP.
        let mut ops: Vec<_> = list.ops.into_iter().skip(1).filter(|op| !matches!(op, Op::SendExperts { .. })).collect();
        // The predictor has one open bank per slot, separate from both target cycles.
        for op in &mut ops {
            if let Op::Program { kernel: Kernel::RankPack, scalars, .. } = op {
                for scalar in scalars {
                    if let Value::OpenStride(n) = scalar { *n = (PAGE_ROWS * KV_BMS_MLA_CHANNELS) as i64; }
                }
            }
        }
        ops
    }

    /// The one list of a single GPU. `taps`: the boundaries whose hidden states a drafter reads, as numbers of logical
    /// layers.
    pub fn new(cfg: &GlmLoopConfig, plan: &LayerPlan, taps: &[usize]) -> Self {
        Self::new_with_encoded_index_k(cfg, plan, taps, &BTreeSet::new())
    }

    pub fn new_with_encoded_index_k(cfg: &GlmLoopConfig, plan: &LayerPlan, taps: &[usize], encoded_index_k: &BTreeSet<usize>) -> Self {
        Self::build(cfg, plan, taps, None, false, encoded_index_k)
    }

    /// The same for prefill: with BMS records it also seals the pages that a unit completes. Decode steps seal theirs after the
    /// rows are accepted, see [`super::bms::Bms::seal_committed`].
    pub fn prefill(cfg: &GlmLoopConfig, plan: &LayerPlan, taps: &[usize]) -> Self {
        Self::prefill_with_encoded_index_k(cfg, plan, taps, &BTreeSet::new())
    }

    pub fn prefill_with_encoded_index_k(cfg: &GlmLoopConfig, plan: &LayerPlan, taps: &[usize], encoded_index_k: &BTreeSet<usize>) -> Self {
        Self::build(cfg, plan, taps, None, cfg.kv_cache.is_bms(), encoded_index_k)
    }

    /// The list that both of two GPUs run in `phase`.
    pub fn pair(cfg: &GlmLoopConfig, plan: &LayerPlan, taps: &[usize], phase: Phase) -> Self {
        Self::pair_with_encoded_index_k(cfg, plan, taps, phase, &BTreeSet::new())
    }

    pub fn pair_with_encoded_index_k(cfg: &GlmLoopConfig, plan: &LayerPlan, taps: &[usize], phase: Phase, encoded_index_k: &BTreeSet<usize>) -> Self {
        Self::build(cfg, plan, taps, Some(phase), false, encoded_index_k)
    }

    fn build(cfg: &GlmLoopConfig, plan: &LayerPlan, taps: &[usize], phase: Option<Phase>, seals: bool, encoded_index_k: &BTreeSet<usize>) -> Self {
        let mut kept = plan.layers.iter().filter(|layer| matches!(layer.kv, KvBank::Window { .. }))
            .filter_map(|layer| match layer.topk { TopK::From { logical } => Some(logical), TopK::Indexer { .. } => None })
            .collect::<Vec<_>>();
        kept.sort_unstable();
        kept.dedup();
        let reread = plan.layers.iter().filter_map(|layer| match layer.kv { KvBank::Window { history, .. } => Some(history), KvBank::History { .. } => None }).collect();
        let mut b = Builder { cfg, phase, seals, encoded_index_k, ops: Vec::new(), kept, histories: plan.history_banks, reread };
        b.ops.push(Op::Embed);
        if phase.is_some() { b.ops.push(Op::Share); }
        b.ops.push(program(Kernel::RopeRows, &[("rope_positions", Buf::RopePositions), ("axes", Buf::Axes),
            ("cos_sin", Buf::CosSin), ("cos_sin_rows", Buf::CosSinRows)], &[Value::Rows]));
        let entry = 0..b.ops.len();
        let mut layers = Vec::new();
        for layer in &plan.layers {
            let (logical, physical) = (layer.logical, layer.physical);
            let front = b.ops.len();
            // The FFN output of the layer before is still to be added.
            let mut pending = i32::from(logical > 0);
            let starts = plan.cycles.iter().position(|cycle| cycle.logical.start == logical);
            let ends = plan.cycles.iter().position(|cycle| cycle.logical.end == logical);
            if starts.is_some() || ends.is_some() {
                // The gate that starts; the program ignores it when none does.
                let gate = starts.or(ends).expect("one of the two");
                let phase = match (ends, starts) { (None, _) => 0, (Some(_), Some(_)) => 1, (Some(_), None) => 2 };
                b.ops.push(program(Kernel::LoopBoundary, &[("residual", Buf::Hidden), ("delta0", Buf::Delta),
                    ("delta1", Buf::Delta), ("cycle_input", Buf::CycleInput), ("beta", Buf::Beta),
                    ("gate_w", Buf::Weight(Weight::LoopGate(gate))), ("gate_b", Buf::Weight(Weight::LoopGateBias(gate)))],
                    &[Value::Rows, Value::Fixed(pending), Value::Fixed(phase)]));
                pending = 0;
            }
            b.add_norm(pending, Weight::InputNorm(physical));
            if taps.contains(&logical) { b.ops.push(Op::Tap { boundary: logical }); }
            b.attention(layer);
            b.add_norm(1, Weight::PostNorm(physical));
            let routed = cfg.is_moe(physical);
            if routed {
                b.ops.push(program(Kernel::RouterScores, &[("x", Buf::Input),
                    ("w", Buf::Weight(Weight::Router(physical))), ("logits", Buf::RouterLogits)], &[Value::Rows]));
                b.ops.push(Op::SelectRoutes { layer: physical });
                // The program has a fourth pointer that it does not use.
                b.ops.push(program(Kernel::ExpertInput, &[("source_ptr", Buf::Input), ("values_ptr", Buf::Wire),
                    ("scale_rows_ptr", Buf::WireScales), ("scale_mma_ptr", Buf::Scratch)], &[Value::Rows, Value::QuantizeBlocks]));
            } else {
                b.mlp(physical, Kernel::SwigluDense, Buf::Delta);
            }
            let front = front..b.ops.len();
            let (mut shared, mut land) = (front.end..front.end, front.end..front.end);
            if routed {
                b.ops.push(Op::SendExperts { logical, physical });
                shared.start = b.ops.len();
                b.mlp(physical, Kernel::SwigluShared, Buf::Shared);
                shared.end = b.ops.len();
                b.ops.push(Op::LandExperts { logical, physical });
                if phase.is_some() { b.ops.push(Op::Join { join: Join::Experts { physical }, output: Buf::Delta }); }
                land = shared.end..b.ops.len();
            }
            layers.push(Layer { logical, physical, routed, front, shared, land });
        }
        let exit = b.ops.len();
        b.add_norm(1, Weight::FinalNorm);
        if taps.contains(&plan.layers.len()) { b.ops.push(Op::Tap { boundary: plan.layers.len() }); }
        b.ops.push(Op::Head);
        let exit = exit..b.ops.len();
        Self { ops: b.ops, layers, entry, exit }
    }

    /// The weights that are read after the experts of logical layer `logical`, up to the next ones, in order: what a
    /// prefetch may load while those experts run. Layer 53 is followed by layer 26 after the first cycle and by layer
    /// 54 after the second, so a physical layer number does not say what comes next.
    pub fn reads_after(&self, logical: usize) -> Vec<Read> {
        let range = self.layers.get(logical + 1).map_or(self.exit.clone(), |next| next.front.clone());
        let mut out = Vec::new();
        for op in &self.ops[range] {
            match op {
                Op::Program { pointers, .. } => out.extend(pointers.iter().filter_map(|&(_, buf)| match buf {
                    Buf::Weight(weight) => Some(Read::Weight(weight)),
                    _ => None,
                })),
                &Op::Project { layer, matrix, .. } | &Op::ProjectHalf { layer, matrix, .. } => out.push(Read::Matrix(layer, matrix)),
                &Op::ProjectPair { layer, matrices, .. } => out.extend(matrices.map(|matrix| Read::Matrix(layer, matrix))),
                Op::Head => out.push(Read::Head),
                _ => {}
            }
        }
        out
    }

    /// Whether units seal the pages of BMS records.
    pub fn seals(&self) -> bool { self.ops.iter().any(|op| matches!(op, Op::Seal { .. })) }

    /// The runs of launches between two joins, in order: what a graph can hold.
    pub fn sections(&self) -> Vec<Range<usize>> { Self::local_ranges(&self.ops) }

    pub(super) fn local_ranges(ops: &[Op]) -> Vec<Range<usize>> {
        let mut out = Vec::new();
        let mut start = 0;
        for (at, op) in ops.iter().enumerate() {
            if !op.joins() { continue; }
            if start < at { out.push(start..at); }
            start = at + 1;
        }
        if start < ops.len() { out.push(start..ops.len()); }
        out
    }
}

#[cfg(test)]
#[path = "schedule_tests.rs"]
mod tests;
