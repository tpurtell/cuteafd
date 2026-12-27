//! The manifest's names for the launches of a [`Schedule`], and the scalars each one takes.
use super::layers::{Buf, Kernel, Op, Schedule, Shape, Table, Value};
use crate::shared::launch_grid::Fp8QuantizeGrid;
use anyhow::{ensure, Context, Result};
use cuteafd_core::{MlaKvLayout, KV_BMS_MLA_CHANNELS};
use cuteafd_ffi::{ling33::{self as attested, Kind}, programs::{BoundProgram, Programs, Scalar}, projected_kda::StateDtype, LIVE_ROWS_POINTER};
use cuteafd_loader_ling33::families::ling33::Ling33Config;
use std::collections::BTreeMap;
use std::ffi::c_void;

/// A decode step runs in a row bucket: its programs take the bucket and read the rows that count from the card. They are
/// the plain programs' twins.
pub const LIVE: &str = "_live";
/// Row capacity of the prefill programs.
pub const PREFILL_CAPACITY: usize = 4096;

/// Which export of a program runs. It belongs to a deployment, never to a step: plain and speculative decoding must
/// give the same bits, so the number of rows chooses nothing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Route {
    /// `capacity` is 64, or 128 if the deployment decodes more than 64 rows at a time.
    Decode { capacity: usize },
    Prefill,
}

impl Route {
    pub fn decode(decode_rows: usize) -> Result<Self> {
        ensure!((1..=128).contains(&decode_rows), "Ling-3.3 decodes 1 to 128 rows at a time, not {decode_rows}");
        Ok(Self::Decode { capacity: if decode_rows > 64 { 128 } else { 64 } })
    }

    pub fn capacity(self) -> usize { match self { Self::Decode { capacity } => capacity, Self::Prefill => PREFILL_CAPACITY } }
    fn mode(self) -> &'static str { match self { Self::Decode { .. } => "decode", Self::Prefill => "prefill" } }
}

/// The GPU that programs are bound for, and what a deployment fixes for all of them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rank {
    pub gpus: usize,
    pub gpu: usize,
    pub kv: MlaKvLayout,
    pub state: StateDtype,
}

/// The programs Ling-3.3-flash takes over from Ling-3.2-flash as they are: activations, router logits and the experts'
/// input. One GPU of two has those of half the width.
fn inherited(rank: Rank) -> &'static str { if rank.gpus == 2 { "ling32" } else { "ling3" } }

/// Whether decode runs the twin of `kernel` that counts its rows on the card. The programs that write or read BMS records
/// have none, and neither has the one that quantizes the experts' input.
fn twin(kernel: Kernel, route: Route, rank: Rank) -> bool {
    let records = matches!(kernel, Kernel::RankPack | Kernel::Attention);
    route != Route::Prefill && kernel != Kernel::ExpertInput && !(rank.kv.is_bms() && records)
}

/// The name of `kernel` on one GPU, or on one of two. An MLA layer is whole on its GPU, so its programs have all heads.
pub fn name(cfg: &Ling33Config, kernel: Kernel, route: Route, rank: Rank) -> String {
    let (m, mode, kv) = (route.capacity(), route.mode(), rank.kv.program_tag());
    let heads = cfg.heads;
    let old = inherited(rank);
    let name = match kernel {
        Kernel::Norm => format!("ling33_add_rmsnorm_h{}", cfg.hidden),
        Kernel::Kda => format!("{}_kda_core_m{m}{}", if rank.gpus == 2 { "ling332" } else { "ling33" }, rank.state.name_suffix()),
        Kernel::RankPack => format!("ling33_mla_rank_norm_pack_{kv}"),
        Kernel::Absorb => format!("ling33_mla_q_absorb_bf16_h{heads}_{mode}"),
        Kernel::IndexProducer => format!("ling33_index_producer_c_m{m}"),
        Kernel::IndexTopk => format!("ling33_index_topk_{mode}_m{m}"),
        Kernel::IndexExpand => "ling33_index_expand".into(),
        Kernel::Attention => format!("ling33_sparse_mla_{mode}_h{heads}_{kv}_m{m}"),
        Kernel::GateValues => format!("ling33_mla_gate_uv_bf16_h{heads}_{mode}"),
        Kernel::SwigluDense => format!("{old}_swiglu_split_i{}", cfg.dense_intermediate / rank.gpus),
        Kernel::SwigluShared => format!("{old}_swiglu_split_i{}", cfg.shared_intermediate / rank.gpus),
        Kernel::SwigluClamped => format!("{old}_post_silu_split_w{}_c10", cfg.shared_intermediate / rank.gpus),
        Kernel::RouterScores => format!("{old}_bf16_projection_k{}_n{}_f32_comp", cfg.hidden, cfg.experts),
        Kernel::ExpertInput => format!("{old}_expert_input_quant"),
    };
    if twin(kernel, route, rank) { name + LIVE } else { name }
}

/// The commit of a step's accepted rows: KDA states and open blocks of all layers in one launch.
pub fn commit_name(route: Route, rank: Rank) -> String {
    format!("{}_kda_commit_c_m{}{}", if rank.gpus == 2 { "ling332" } else { "ling33" }, route.capacity(), rank.state.name_suffix())
}

/// Every program that GPU `rank.gpu` binds from the launch list: both routes, and the commit.
pub fn names(cfg: &Ling33Config, schedule: &Schedule, decode_rows: usize, rank: Rank) -> Result<std::collections::BTreeSet<String>> {
    let decode = Route::decode(decode_rows)?;
    let mut out = std::collections::BTreeSet::from([commit_name(decode, rank)]);
    for (at, op) in schedule.ops.iter().enumerate() {
        let Op::Program { kernel, .. } = op else { continue };
        if schedule.runs_on(at, rank.gpu) { out.extend([decode, Route::Prefill].map(|route| name(cfg, *kernel, route, rank))); }
    }
    Ok(out)
}

/// What a program of Ling-3.3-flash's own must attest. The inherited ones are checked where they come from.
fn kind(kernel: Kernel) -> Option<Kind> {
    Some(match kernel {
        Kernel::Norm => Kind::Norm,
        Kernel::Kda => Kind::KdaCore,
        Kernel::RankPack => Kind::RankPack,
        Kernel::Absorb => Kind::Absorb,
        Kernel::IndexProducer => Kind::IndexProducer,
        Kernel::IndexTopk => Kind::IndexTopk,
        Kernel::IndexExpand => Kind::IndexExpand,
        Kernel::Attention => Kind::Attention,
        Kernel::GateValues => Kind::GateValues,
        Kernel::SwigluDense | Kernel::SwigluShared | Kernel::SwigluClamped | Kernel::RouterScores | Kernel::ExpertInput => return None,
    })
}

/// A program of the launch list as one GPU binds it.
struct Wanted<'s> {
    kernel: Kernel,
    name: String,
    /// In the list's order, with the rows that count behind them for a twin.
    operands: Vec<&'static str>,
    scalars: &'s [Value],
}

/// The programs GPU `rank.gpu` binds for `route`, each kernel once.
fn wanted<'s>(cfg: &Ling33Config, schedule: &'s Schedule, route: Route, rank: Rank) -> Vec<Wanted<'s>> {
    let mut out = Vec::<Wanted<'s>>::new();
    for (at, op) in schedule.ops.iter().enumerate() {
        let Op::Program { kernel, pointers, scalars } = op else { continue };
        if out.iter().any(|known| known.kernel == *kernel) || !schedule.runs_on(at, rank.gpu) { continue; }
        let name = name(cfg, *kernel, route, rank);
        let live = name.ends_with(LIVE).then_some(LIVE_ROWS_POINTER);
        out.push(Wanted { kernel: *kernel, operands: pointers.iter().map(|&(operand, _)| operand).chain(live).collect(), name, scalars });
    }
    out
}

impl Wanted<'_> {
    /// Refuses a manifest whose operands have another order, a program built for other arithmetic or sizes, and one that
    /// takes other scalars than the list gives it: a launch would refuse those only at the first step.
    fn bind<'a>(&self, programs: &Programs<'a>, route: Route) -> Result<BoundProgram<'a>> {
        let name = &self.name;
        let program = programs.bound(name, &self.operands).with_context(|| format!("binding {name}"))?;
        if let Some(kind) = kind(self.kernel) { attested::check(kind, program.spec())?; }
        let table = Table { offset: 0, width: 1, stride: 1 };
        let given = scalars(self.scalars, &Shape { first: 0, rows: 1, spec: false, pages: table, pools: table }, route, 1, 1)?;
        let kinds = given.iter().map(|scalar| match scalar { Scalar::I32(_) => b'i', Scalar::I64(_) => b'l', Scalar::F32(_) => b'f' });
        ensure!(kinds.eq(program.spec().scalar_kinds.iter().copied()),
            "{name} takes scalars of kinds {:?}, and the launch list gives it {given:?}", String::from_utf8_lossy(&program.spec().scalar_kinds));
        Ok(program)
    }
}

/// Every program of GPU `rank.gpu` that does not bind, and why. [`Bound::new`] and [`Commit::bind`] stop at the first one; the
/// check of a build's list of programs wants all of them.
pub fn refused(programs: &Programs<'_>, cfg: &Ling33Config, schedule: &Schedule, decode_rows: usize, rank: Rank) -> Result<Vec<String>> {
    let decode = Route::decode(decode_rows)?;
    let mut out = Vec::new();
    for route in [decode, Route::Prefill] {
        out.extend(wanted(cfg, schedule, route, rank).iter().filter_map(|wanted| wanted.bind(programs, route).err()));
    }
    out.extend(Commit::bind(programs, decode, rank).err());
    Ok(out.iter().map(|error| format!("{error:#}")).collect())
}

/// Bytes of scratch that the launches of one GPU take. Refuses programs that take more than the plan's `scratch`, or that
/// replay other than the plan's `replay` bytes a KDA layer and `capacity` rows.
pub fn check_plan(decode: &Bound<'_>, prefill: &Bound<'_>, commit: &Commit<'_>, scratch: usize, replay: usize, capacity: usize) -> Result<usize> {
    let taken = decode.scratch_bytes().max(prefill.scratch_bytes()) as usize;
    ensure!(taken <= scratch, "Ling-3.3's programs take {taken} bytes of scratch, the plan has {scratch}");
    ensure!(decode.kda_replay_bytes()? == replay && commit.replay_bytes == replay && commit.replay_rows == capacity,
        "Ling-3.3's programs replay {} bytes a KDA layer, the plan has {replay}", commit.replay_bytes);
    Ok(taken)
}

/// The scalars of one launch. `plan_rows` belongs to the decode attention alone; its prefill export has none.
pub fn scalars(values: &[Value], shape: &Shape, route: Route, plan_rows: usize, quantize_blocks: usize) -> Result<Vec<Scalar>> {
    let int = |n: usize| i32::try_from(n).map(Scalar::I32).context("Ling-3.3 launch scalar past 32 bits");
    values.iter().filter(|value| !(route == Route::Prefill && **value == Value::PlanRows)).map(|value| match *value {
        Value::Rows => int(shape.rows),
        Value::Spec => Ok(Scalar::I32(i32::from(shape.spec))),
        Value::PlanRows => int(plan_rows),
        Value::RopeScale => Ok(Scalar::F32(1.0)),
        Value::PageStride => int(shape.pages.stride),
        Value::PoolWidth => int(shape.pools.width),
        Value::PoolStride => int(shape.pools.stride),
        Value::OpenStride(numbers) => Ok(Scalar::I64(numbers)),
        Value::LaunchStride => Ok(Scalar::I64(if route == Route::Prefill { KV_BMS_MLA_CHANNELS as i64 } else { 0 })),
        Value::QuantizeBlocks => int(quantize_blocks),
        Value::Fixed(value) => Ok(Scalar::I32(value)),
    }).collect()
}

/// The operands of [`Commit::launch`], in the program's order.
pub const COMMIT_POINTERS: [&str; 6] = ["state", "conv_state", "replay", "tables", "tails", "index_replay"];

/// The bound commit program.
pub struct Commit<'a> {
    program: BoundProgram<'a>,
    /// Bytes of one KDA layer's replay rows.
    pub replay_bytes: usize,
    /// Rows of one MLA layer's replay.
    pub replay_rows: usize,
}

/// How many of everything a commit goes over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommitGrid {
    pub sequences: usize,
    pub kda_layers: usize,
    pub slots: usize,
    pub mla_layers: usize,
}

impl<'a> Commit<'a> {
    pub fn bind(programs: &Programs<'a>, route: Route, rank: Rank) -> Result<Self> {
        let name = commit_name(route, rank);
        let program = programs.bound(&name, &COMMIT_POINTERS).with_context(|| format!("binding {name}"))?;
        attested::check(Kind::KdaCommit, program.spec())?;
        let (replay_bytes, replay_rows) = (attested::kda_replay_bytes(program.spec())?, attested::number(program.spec(), "replay_rows")?);
        ensure!(replay_rows == route.capacity(), "{name} replays {replay_rows} rows, and a step has up to {}", route.capacity());
        Ok(Self { program, replay_bytes, replay_rows })
    }

    /// Makes the first `keep` rows of every sequence in `tables` (`[3, sequences]`: slot, first row, rows kept) final.
    ///
    /// # Safety
    /// `pointers` are the operands in the order of [`COMMIT_POINTERS`], of the extents the program documents for `grid`, on the
    /// device the program was bound on, and they stay valid until `stream` has passed this launch. The step that wrote
    /// the replay rows is queued on `stream` before.
    pub unsafe fn launch(&self, pointers: [*mut c_void; 6], grid: CommitGrid, stream: *mut c_void) -> Result<()> {
        let int = |n: usize| i32::try_from(n).map(Scalar::I32);
        ensure!(grid.sequences > 0 && grid.sequences <= grid.slots, "a commit of {} sequences in {} slots", grid.sequences, grid.slots);
        // SAFETY: the caller's contract.
        unsafe { self.program.launch(&pointers, &[int(grid.sequences)?, int(grid.kda_layers)?, int(grid.slots)?, int(grid.mla_layers)?], stream) }
    }
}

/// The programs of one route, bound with the operands the schedule gives them.
pub struct Bound<'a> {
    route: Route,
    hidden: usize,
    quantize: Fp8QuantizeGrid,
    programs: BTreeMap<Kernel, BoundProgram<'a>>,
    /// The split plan of the decode attention.
    plan_rows: usize,
}

impl<'a> Bound<'a> {
    pub fn new(programs: &Programs<'a>, cfg: &Ling33Config, schedule: &Schedule, route: Route, rank: Rank,
        quantize: Fp8QuantizeGrid) -> Result<Self> {
        let mut bound = BTreeMap::new();
        for wanted in wanted(cfg, schedule, route, rank) { bound.insert(wanted.kernel, wanted.bind(programs, route)?); }
        let plan_rows = match (route, bound.get(&Kernel::Attention)) {
            (Route::Decode { .. }, Some(attention)) => attested::number(attention.spec(), "attention_plan_capacity_rows")?,
            _ => 0,
        };
        Ok(Self { route, hidden: cfg.hidden, quantize, programs: bound, plan_rows })
    }

    /// Bytes the largest launch takes as `scratch`, from the programs' own metadata.
    pub fn scratch_bytes(&self) -> u64 {
        self.programs.values().flat_map(|program| program.spec().scratch.values().copied()).max().unwrap_or(0)
    }

    /// Bytes of one KDA layer's replay rows.
    pub fn kda_replay_bytes(&self) -> Result<usize> {
        attested::kda_replay_bytes(self.programs.get(&Kernel::Kda).context("Ling-3.3's KDA core is not bound")?.spec())
    }

    /// # Safety
    /// `address` gives live memory of the extents the program documents for `shape.rows` rows, on the device the
    /// programs were bound on, and it stays valid until `stream` has passed this launch. `live` is there for decode and
    /// lies there too.
    pub unsafe fn launch(&self, op: &Op, shape: &Shape, address: impl Fn(Buf) -> Result<*mut c_void>, live: Option<*const u32>,
        stream: *mut c_void) -> Result<()> {
        let Op::Program { kernel, pointers, scalars: values } = op else { anyhow::bail!("{op:?} is no program") };
        let program = self.programs.get(kernel).with_context(|| format!("Ling-3.3 {kernel:?} is not bound"))?;
        ensure!((1..=self.route.capacity()).contains(&shape.rows), "{} takes up to {} rows, not {}",
            program.spec().name, self.route.capacity(), shape.rows);
        ensure!(live.is_some() == (self.route != Route::Prefill), "{}: only decode counts its rows on the card", program.spec().name);
        ensure!(!shape.spec || self.route != Route::Prefill, "{}: the rows of a prefill unit are final", program.spec().name);
        let live = live.filter(|_| program.spec().name.ends_with(LIVE)).map(|rows| Ok(rows.cast_mut().cast()));
        let pointers = pointers.iter().map(|&(_, buf)| address(buf)).chain(live).collect::<Result<Vec<_>>>()?;
        let scalars = scalars(values, shape, self.route, self.plan_rows, self.quantize.blocks(shape.rows, self.hidden))?;
        // SAFETY: the caller's contract.
        unsafe { program.launch(&pointers, &scalars, stream) }
    }
}

#[cfg(test)]
#[path = "programs_tests.rs"]
mod tests;
