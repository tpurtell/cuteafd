//! The manifest's names for the launches of a [`Schedule`], and the scalars each one takes.
use super::schedule::{Buf, Heads, Kernel, Op, Schedule, Shape, Value};
use crate::shared::launch_grid::Fp8QuantizeGrid;
use anyhow::{ensure, Context, Result};
use cuteafd_core::KV_BMS_MLA_CHANNELS;
use cuteafd_ffi::{programs::{BoundProgram, Programs, Scalar}, LIVE_ROWS_POINTER};
use cuteafd_loader_glm54::families::glm54::{programs::LIVE, window::PAGE_ROWS, GlmLoopConfig};
use std::collections::BTreeMap;
use std::ffi::c_void;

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
        ensure!((1..=128).contains(&decode_rows), "GLM-5.4 decodes 1 to 128 rows at a time, not {decode_rows}");
        Ok(Self::Decode { capacity: if decode_rows > 64 { 128 } else { 64 } })
    }

    fn capacity(self) -> usize { match self { Self::Decode { capacity } => capacity, Self::Prefill => 4096 } }
    /// Decode runs the twins that read from the card how many rows of the bucket count. The programs of BMS records have none,
    /// and a step of such a deployment has no rows but its own.
    fn twin(self, cfg: &GlmLoopConfig, kernel: Kernel) -> &'static str {
        let records = matches!(kernel, Kernel::RankPack | Kernel::Attention | Kernel::LoopAttention | Kernel::Partial(_) | Kernel::LoopPartial(_));
        if self == Self::Prefill || cfg.kv_cache.is_bms() && records { "" } else { LIVE }
    }
    fn mode(self) -> &'static str { match self { Self::Decode { .. } => "decode", Self::Prefill => "prefill" } }
}

/// The GPU that programs are bound for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rank {
    pub gpus: usize,
    pub gpu: usize,
    /// Two GPUs: the split plan of the partial attention programs, which the manifest has one of, and the pages that the
    /// longest sequence may have.
    pub splits: usize,
    pub admitted_pages: usize,
}

impl Rank {
    /// The only one.
    pub const ONE: Self = Self { gpus: 1, gpu: 0, splits: 0, admitted_pages: 0 };
}

/// The name of `kernel` on one GPU, or on one of two.
pub fn name(cfg: &GlmLoopConfig, kernel: Kernel, route: Route, rank: Rank) -> String {
    let (m, mode, kv) = (route.capacity(), route.mode(), cfg.kv_cache.fp8_base_program_suffix(true));
    // Programs over a GPU's own heads or its part of an MLP.
    let share = if rank.gpus == 2 { "glm54_tp2" } else { "glm54" };
    // Queries that go right into the rows of all heads.
    let rows = if rank.gpus == 2 && route != Route::Prefill { "_context" } else { "" };
    let part = |family: &str, heads| {
        let first = if (heads == Heads::Own) == (rank.gpu == 0) { 0 } else { cfg.heads / 2 };
        format!("{family}_sparse_mla_partial_h{first}_s{}{kv}_m{m}", rank.splits)
    };
    let name: String = match kernel {
        Kernel::RopeRows => "glm54_mrope_rows".into(),
        Kernel::Norm => "glm54_norm".into(),
        Kernel::LoopBoundary => "glm54_loop_boundary".into(),
        Kernel::LoopIndices => "glm54_loop_indices".into(),
        Kernel::RankPack => format!("{share}_stage_rank_pack{kv}_m{m}"),
        Kernel::Absorb => format!("{share}_stage_absorb_bf16{rows}_m{m}"),
        Kernel::QueryRope => format!("{share}_stage_query_rope{rows}_m{m}"),
        Kernel::IndexPost => format!("glm54_stage_index_post_m{m}"),
        Kernel::IndexTopk => format!("glm54_index_topk_{mode}_m{m}"),
        Kernel::Attention => format!("{share}_sparse_mla_{mode}{kv}_m{m}"),
        Kernel::LoopAttention => format!("{share}_loop_sparse_mla_{mode}{kv}_m{m}"),
        Kernel::ScoredTopk => format!("glm54_scored_index_topk_decode_m{m}"),
        Kernel::Merge => "glm54_dsa_candidate_merge".into(),
        Kernel::Partial(heads) => part("glm54", heads),
        Kernel::LoopPartial(heads) => part("glm54_loop", heads),
        Kernel::Combine => "glm54_lse_combine2".into(),
        Kernel::Values => format!("{share}_stage_values_bf16_m{m}"),
        Kernel::SwigluDense => format!("{share}_stage_swiglu_i{}", cfg.dense_intermediate / rank.gpus),
        Kernel::SwigluShared => format!("{share}_stage_swiglu_i{}", cfg.moe_intermediate * cfg.shared_experts / rank.gpus),
        Kernel::RouterScores if m == 128 => "glm54_router_scores_m128".into(),
        Kernel::RouterScores => "glm54_router_scores".into(),
        Kernel::ExpertInput => "glm54_expert_input_quant".into(),
    };
    name + route.twin(cfg, kernel)
}

/// The scalars of one launch. `plan_rows` belongs to the decode attention alone; its prefill export has none.
pub fn scalars(values: &[Value], shape: &Shape, route: Route, rank: Rank, quantize_blocks: usize) -> Result<Vec<Scalar>> {
    let int = |n: usize| i32::try_from(n).map(Scalar::I32).context("GLM-5.4 launch scalar past 32 bits");
    values.iter().filter(|value| !(route == Route::Prefill && **value == Value::PlanRows)).map(|value| match *value {
        Value::Rows => int(shape.rows),
        Value::PlanRows => int(route.capacity()),
        Value::TableWidth => int(shape.history.width),
        Value::TableStride => int(shape.history.stride),
        Value::WindowWidth => int(shape.window.width),
        Value::WindowStride => int(shape.window.stride),
        Value::Gpu => int(rank.gpu),
        Value::AdmittedPages => int(rank.admitted_pages),
        Value::QuantizeBlocks => int(quantize_blocks),
        Value::OpenStride(numbers) => Ok(Scalar::I64(numbers)),
        Value::LaunchStride => Ok(Scalar::I64(if route == Route::Prefill { KV_BMS_MLA_CHANNELS as i64 } else { 0 })),
        Value::Fixed(value) => Ok(Scalar::I32(value)),
    }).collect()
}

/// The programs of one route, bound with the operands the schedule gives them.
pub struct Bound<'a> {
    route: Route,
    rank: Rank,
    hidden: usize,
    quantize: Fp8QuantizeGrid,
    programs: BTreeMap<Kernel, BoundProgram<'a>>,
    /// Two GPUs: copies of all pages of a sequence, for records and for index keys.
    gather: Option<[BoundProgram<'a>; 2]>,
}

impl<'a> Bound<'a> {
    pub fn new(programs: &Programs<'a>, cfg: &GlmLoopConfig, schedule: &Schedule, route: Route,
        rank: Rank, quantize: Fp8QuantizeGrid) -> Result<Self> {
        let mut bound = BTreeMap::new();
        for op in &schedule.ops {
            let Op::Program { kernel, pointers, .. } = op else { continue };
            // The one launch of GPU 0 alone runs a program that both have.
            if bound.contains_key(kernel) { continue; }
            let name = name(cfg, *kernel, route, rank);
            let live = name.ends_with(LIVE).then_some(LIVE_ROWS_POINTER);
            let operands = pointers.iter().map(|&(operand, _)| operand).chain(live).collect::<Vec<_>>();
            // Refuses a manifest whose operands have another order.
            bound.insert(*kernel, programs.bound(&name, &operands).with_context(|| format!("binding {name}"))?);
        }
        let gather = if schedule.ops.iter().any(|op| matches!(op, Op::Gather { .. })) {
            let bind = |name: String| programs.bound(&name, &["pool", "table", "staging"]).with_context(|| format!("binding {name}"));
            Some([bind(format!("glm54_paged_staging_gather_kv{}", cfg.kv_cache.fp8_base_program_suffix(true)))?,
                bind("glm54_paged_staging_gather_index".into())?])
        } else { None };
        Ok(Self { route, rank, hidden: cfg.hidden, quantize, programs: bound, gather })
    }

    /// Bytes the largest launch takes as `scratch`, from the programs' own metadata.
    pub fn scratch_bytes(&self) -> u64 {
        self.programs.values().flat_map(|program| program.spec().scratch.values().copied()).max().unwrap_or(0)
    }

    /// Copies the `pages` pages that `table` lists from `pool` to every other place of `staging`, from place `first` on.
    ///
    /// # Safety
    /// The buffers hold these pages and places, `pool` on either GPU, until `stream` has passed the launch.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gather(&self, keys: bool, pool: *mut c_void, table: *mut c_void, staging: *mut c_void, pages: usize, first: usize,
        stream: *mut c_void) -> Result<()> {
        let program = &self.gather.as_ref().context("GLM-5.4 gathers pages in prefill on two GPUs only")?[usize::from(keys)];
        let int = |n: usize| i32::try_from(n).map(Scalar::I32);
        // SAFETY: the caller's contract.
        unsafe { program.launch(&[pool, table, staging], &[int(pages * PAGE_ROWS)?, Scalar::I32(2), int(first)?], stream) }
    }

    /// # Safety
    /// `address` gives live memory of the extents the program documents for `shape.rows` rows, on the device the
    /// programs were bound on, and it stays valid until `stream` has passed this launch. `live` is there for decode and
    /// lies there too.
    pub unsafe fn launch(&self, op: &Op, shape: &Shape, address: impl Fn(Buf) -> Result<*mut c_void>, live: Option<*const u32>,
        stream: *mut c_void) -> Result<()> {
        let Op::Program { kernel, pointers, scalars: values } = op else { anyhow::bail!("{op:?} is no program") };
        let program = self.programs.get(kernel).with_context(|| format!("GLM-5.4 {kernel:?} is not bound"))?;
        ensure!((1..=self.route.capacity()).contains(&shape.rows), "{} takes up to {} rows, not {}",
            program.spec().name, self.route.capacity(), shape.rows);
        ensure!(live.is_some() == (self.route != Route::Prefill), "{}: only decode counts its rows on the card", program.spec().name);
        let live = live.filter(|_| program.spec().name.ends_with(LIVE)).map(|rows| Ok(rows.cast_mut().cast()));
        let pointers = pointers.iter().map(|&(_, buf)| address(buf)).chain(live).collect::<Result<Vec<_>>>()?;
        let scalars = scalars(values, shape, self.route, self.rank, self.quantize.blocks(shape.rows, self.hidden))?;
        // SAFETY: the caller's contract.
        unsafe { program.launch(&pointers, &scalars, stream) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::families::glm54::schedule::Table;
    use cuteafd_loader_glm54::families::glm54::{testing, LayerPlan};

    fn cfg() -> GlmLoopConfig { GlmLoopConfig::from_hf(&testing::config()).unwrap() }

    #[test]
    fn the_row_count_of_a_step_chooses_no_program() {
        assert_eq!(Route::decode(1).unwrap(), Route::decode(64).unwrap());
        assert_eq!(Route::decode(65).unwrap(), Route::decode(128).unwrap());
        assert!(Route::decode(0).is_err() && Route::decode(129).is_err());
        let route = Route::decode(64).unwrap();
        let table = Table { offset: 0, width: 64, stride: 64 };
        let plan = |rows| format!("{:?}", scalars(&[Value::PlanRows], &Shape { first: 0, rows, history: table, window: table }, route, Rank::ONE, 0).unwrap());
        assert_eq!(plan(1), plan(64));
    }

    #[test]
    fn a_table_that_the_kernels_would_misread_is_refused() {
        let check = |offset, width, stride, rows, entries| Table { offset, width, stride }.check("window", rows, entries).map_err(|error| error.to_string());
        for (table, rows, entries) in [((0, 4, 4), 64, 256), ((7, 5, 0), 2752, 12), ((0, 4, 6), 2, 10), ((0, 1, 0), 1, 1), ((0, 5, 5), 3, 15)] {
            check(table.0, table.1, table.2, rows, entries).unwrap();
            assert!(check(table.0, table.1, table.2, rows, entries - 1).unwrap_err().contains("ends at entry"), "{table:?}");
        }
        assert!(check(0, 0, 0, 1, 9).unwrap_err().contains("no columns"));
        assert!(check(0, 5, 4, 3, 12).is_err());
        assert!(check(1, 4, 0, 1, 4).is_err() && check(0, 4, usize::MAX, 3, 12).unwrap_err().contains("overflow"));
        for stride in 1..4 { assert!(check(0, 4, stride, 2, 99).unwrap_err().contains("apart"), "{stride}"); }
    }

    #[test]
    fn both_routes_name_every_program_once() {
        let cfg = cfg();
        let schedule = Schedule::new(&cfg, &LayerPlan::new(&cfg), &[]);
        for (route, attention) in [(Route::decode(64).unwrap(), "glm54_loop_sparse_mla_decode_m64_live"),
            (Route::decode(128).unwrap(), "glm54_loop_sparse_mla_decode_m128_live"), (Route::Prefill, "glm54_loop_sparse_mla_prefill_m4096")] {
            let names = schedule.ops.iter().filter_map(|op| match op { Op::Program { kernel, .. } => Some((*kernel, name(&cfg, *kernel, route, Rank::ONE))), _ => None })
                .collect::<BTreeMap<_, _>>();
            assert_eq!(names[&Kernel::LoopAttention], attention);
            assert_eq!(names.values().collect::<std::collections::BTreeSet<_>>().len(), names.len());
        }
    }

    #[test]
    fn scalars_follow_the_shape() {
        let cfg = cfg();
        let schedule = Schedule::new(&cfg, &LayerPlan::new(&cfg), &[]);
        let shape = Shape { first: 0, rows: 7, history: Table { offset: 0, width: 3, stride: 0 }, window: Table { offset: 0, width: 5, stride: 0 } };
        let of = |wanted: Kernel, route| schedule.ops.iter().find_map(|op| match op {
            Op::Program { kernel, scalars: values, .. } if *kernel == wanted => Some(format!("{:?}", scalars(values, &shape, route, Rank::ONE, 21).unwrap())), _ => None }).unwrap();
        assert_eq!(of(Kernel::IndexTopk, Route::Prefill), "[I32(7), I32(3), I32(0)]");
        assert_eq!(of(Kernel::LoopIndices, Route::Prefill), "[I32(7), I32(5), I32(0)]");
        assert_eq!(of(Kernel::ExpertInput, Route::Prefill), "[I32(7), I32(21)]");
        assert_eq!(of(Kernel::LoopAttention, Route::Prefill), "[I32(7)]");
        assert_eq!(of(Kernel::LoopAttention, Route::decode(64).unwrap()), "[I32(7), I32(64)]");
    }
}
