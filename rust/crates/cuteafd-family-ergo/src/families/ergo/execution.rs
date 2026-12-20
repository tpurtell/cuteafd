//! Mounted Ergo rank execution over the shared scheduler and SparkLink. One
//! persistent lane stream per rank, native projection/attention and shared
//! expert operations. No layer-level host synchronization.
use super::{
    core::{Branch, ProjectionId, RankCore},
    draft::{MountedDraft, TapPlane, tap_before},
    exchange::{Exchange, Origin, Sent},
    graphs::{JoinedGraphs, Key, Section},
    operators::{CoordinatorCombine, Reply},
    prefix::{Placement, RankCache},
    scheduler::{Execution, DraftState, Shape, VerifyMode},
    storage::{BmsStep, LaneStorage, Metadata, Sequence, StepStorage},
    weights::RankWeights,
};
use crate::shared::{
    bms_kernels::{bind_seals, staging_slot_stride, SealOwner, SealPlane, SealPrograms},
    launch_grid::Fp8QuantizeGrid,
    memory::{
        Tag,
        device::{Allocation, Device, Stream},
    },
    peer_split::{DIRECT, PeerExchange, RankDevice},
    prefill_packing::{self, Limits, MemberOutcome},
    prefill_pipeline::{FfnRoute, Unit},
    prefix::view,
    qwen::scheduler::{PrefillSeq, Verified},
    rope::Table,
    spark_intake::SparkLink,
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer, NativeLibrary,
    ergo::{bms_post, bms_reader, AttentionFullBatch, HEAD_DIM, SwaCommitBatch, TpCombineBatch},
    programs::{Program, Programs, Scalar},
};
use cuteafd_loader_ergo::families::ergo::{
    ErgoAttention, ErgoConfig, lane::StepTables, replies::ErgoPhases, tp2::{Channel, channel_slot_base},
};
use cuteafd_transport::ExpertV2SourceKind;
use std::{cell::Cell, ffi::c_void, ops::Range, rc::Rc};

pub struct Rank<'a> {
    pub stream: Stream<'a>,
    pub core: RankCore<'a>,
    pub weights: RankWeights<'a>,
    pub lane: LaneStorage<'a>,
    pub step: StepStorage<'a>,
    pub rope: Rc<Table<'a>>,
}
impl Rank<'_> {
    fn device(&self) -> Device<'_> {
        self.stream.device
    }
    fn raw(&self) -> *mut c_void {
        self.stream.raw
    }
    fn p(&self, name: &str, wave: usize) -> Result<Buffer> {
        self.lane.plane(name, wave)
    }
    fn m(&self, name: &str, bank: usize) -> Result<Buffer> {
        self.step.plane(bank, name)
    }
}

/// Which `(wave, layer)` FFN pre-norm the Spark home's `normed` plane holds.
/// `normed` is lane scratch shared by every wave (not a `LanePlanes::SPAN`
/// plane), so the shared expert may reuse the router's pre-norm only when that
/// wave's send was the last section enqueued. Pipelined prefill units run other
/// waves' attention and sends between a send and its land and overwrite the
/// plane (#675); decode, verify and packed prefill land right after the send.
///
/// The execution enqueues through these four steps only: `segment` and the eager
/// head are [`Self::section`]s, `send`'s RouteQuant segment is [`Self::route`],
/// `land` asks [`Self::reusable`] before its own sections, and the shared and
/// dense FFN frontends run [`Self::frontend`].
#[derive(Default)]
struct FfnPreNorm(Cell<Option<(usize, usize)>>);
impl FfnPreNorm {
    /// Enqueues work that may write `normed` (any rank, wave or kind); clears the record.
    fn section<T>(&self, enqueue: impl FnOnce() -> Result<T>) -> Result<T> {
        self.0.set(None);
        enqueue()
    }
    /// Enqueues `send`'s RouteQuant (the pre-norm of `wave`'s residual for `layer`
    /// into `normed`, the router and the wire quantizer), then records it.
    fn route(&self, wave: usize, layer: usize, route_quant: impl FnOnce() -> Result<()>) -> Result<()> {
        route_quant()?;
        self.0.set(Some((wave, layer)));
        Ok(())
    }
    /// Whether `land` may skip the pre-norm; consumes the record either way.
    fn reusable(&self, wave: usize, layer: usize) -> bool {
        self.0.take() == Some((wave, layer))
    }
    /// The FFN frontend: the pre-norm into `normed` unless `normed_ready`, then the up projection.
    fn frontend(normed_ready: bool, pre_norm: impl FnOnce() -> Result<()>,
        up: impl FnOnce() -> Result<()>) -> Result<()> {
        if !normed_ready {
            pre_norm()?;
        }
        up()
    }
}

struct Quantizer<'a> {
    program: Program<'a>,
    /// The `ergo_attention_expert_input_quant_live` twin, loaded by
    /// [`Self::bind_live`] only once bucketed decode resolves active.
    live: Option<Program<'a>>,
    grid: Fp8QuantizeGrid,
}
impl<'a> Quantizer<'a> {
    const POINTERS: [&'static str; 4] = ["source_ptr", "values_ptr", "scale_rows_ptr", "scale_mma_ptr"];
    fn load(programs: &'a Programs<'a>, device: Device<'a>) -> Result<Self> {
        device.run(|| {
            let p = programs.program("ergo_attention_expert_input_quant", &Self::POINTERS)?;
            let geometry = &p.spec().geometry;
            ensure!(
                geometry.get("hidden").and_then(|v| v.as_u64()) == Some(8192)
                    && geometry.get("row_bytes").and_then(|v| v.as_u64()) == Some(8448)
                    && geometry.get("amax_floor").and_then(|v| v.as_f64()) == Some(1e-4)
                    && p.spec().scalar_kinds == b"ii",
                "Ergo wire quantizer ABI"
            );
            Ok(Self {
                program: p,
                live: None,
                grid: Fp8QuantizeGrid::new(device.library.sm_count()?, None)?,
            })
        })
    }
    /// The twin a bucketed section needs and the package does not export (manifest only).
    fn missing_live(&self) -> Option<String> {
        let name = cuteafd_ffi::live_program_name(&self.program.spec().name);
        (!matches!(self.program.sibling_spec(&name), Ok(Some(_)))).then_some(name)
    }
    /// Loads the validated twin on the quantizer's device.
    fn bind_live(&mut self) -> Result<()> {
        if self.live.is_some() {
            return Ok(());
        }
        let name = cuteafd_ffi::live_program_name(&self.program.spec().name);
        let spec = self.program.sibling_spec(&name)?.with_context(|| format!("bucketed Ergo decode requires {name}"))?;
        cuteafd_ffi::validate_live_twin(self.program.spec(), spec, &[])?;
        let mut names = Self::POINTERS.to_vec();
        names.push(cuteafd_ffi::LIVE_ROWS_POINTER);
        self.live = Some(self.program.load_sibling(&name, &names)?);
        Ok(())
    }
    fn run(&self, rank: &Rank<'_>, rows: usize, wave: usize) -> Result<()> {
        let x = rank.p("normed", wave)?;
        let wire = rank.p("expert_wire", wave)?;
        ensure!(
            rows > 0 && rows <= 4096 && x.bytes >= rows * 8192 * 2 && wire.bytes >= rows * 8448,
            "Ergo wire extent"
        );
        let live = super::live_rows::current();
        rank.device().run(|| {
            // SAFETY: quantizer's wire-row ABI uses the interleaved scale
            // pointer H bytes into the wire and does not use scale_mma_ptr.
            let scales = unsafe { wire.ptr.cast::<u8>().add(8192).cast() };
            let scalars = [Scalar::I32(rows as i32), Scalar::I32(self.grid.blocks(rows, 8192) as i32)];
            if live.is_null() {
                // SAFETY: as above.
                return unsafe { self.program.launch(&[x.ptr, wire.ptr, scales, wire.ptr], &scalars, rank.raw()) };
            }
            // A bucketed section quantizes only the live rows the wire ships.
            let program = self.live.as_ref().context(
                "bucketed Ergo decode requires ergo_attention_expert_input_quant_live (refusing exact-row fallback)")?;
            let pointers = [x.ptr, wire.ptr, scales, wire.ptr, live.cast_mut().cast()];
            // SAFETY: as above, plus the rank's step header outlives every replay.
            unsafe { program.launch(&pointers, &scalars, rank.raw()) }
        })
    }
}

pub fn preload_wire(programs: &Programs<'_>, device: Device<'_>) -> Result<()> {
    Quantizer::load(programs, device).map(|_| ())
}

#[derive(Clone, Copy)]
struct PackedSegment {
    first: usize,
    rows: usize,
}

/// Exact TP1 programs bound once on the rank device. The ordinary attention
/// owner continues to handle SWA and the public serving layouts.
struct BmsAttention<'a> {
    writer: bms_post::Writer<'a>,
    reader: bms_reader::Reader<'a>,
    seals: SealPrograms<'a>,
    commit_layers: Vec<Vec<SealPlane>>,
}

impl<'a> BmsAttention<'a> {
    fn load(device: Device<'a>, programs: &'a Programs<'a>, layout: cuteafd_core::GqaBmsKvLayout,
        cache: &RankCache<'_>) -> Result<Self> {
        let owner = SealOwner::Rows { layout, kv_heads: 8, k_dim: 128, v_dim: 128 };
        Ok(Self {
            writer: bms_post::Writer::load(programs, layout)?,
            reader: bms_reader::Reader::load(programs, layout)?,
            seals: bind_seals(device, programs, "ergo", layout.program_suffix(), owner)?,
            commit_layers: cache.bms_commit_planes(owner)?,
        })
    }

    /// # Safety
    /// Consume only a successful decode step, on its upload and writer stream.
    /// Retain the mounted cache and bank through completion or terminal drain.
    unsafe fn commit(&self, step: BmsStep, stream: *mut c_void) -> Result<()> {
        if let Some(plan) = step.commit {
            // SAFETY: step metadata checked every destination and slot. All
            // full layers share the same dense staging stride and pool size.
            unsafe { plan.launch(&self.seals, &self.commit_layers, staging_slot_stride(step.staging)?, stream)? };
        }
        Ok(())
    }

    /// # Safety
    /// Keep the rank, cache, wave and uploaded bank alive on this stream
    /// until all launches finish. The step must belong to this writer.
    unsafe fn launch(
        &self,
        writer: &bms_post::Batch,
        step: &BmsStep,
        out: Buffer,
        stream: *mut c_void,
    ) -> Result<()> {
        let reader = bms_reader::Batch {
            shape: bms_reader::Shape {
                layout: writer.layout,
                rows: writer.post.rows,
                table_stride: step.table_stride,
                pages: writer.pages,
                bank: writer.bank,
            },
            q: writer.post.query,
            kv: writer.post.cache,
            positions: writer.post.positions,
            page_table: step.page_table,
            out,
            staging: writer.staging,
            staging_slots: writer.staging_slots,
            launch_rows: writer.launch_rows,
        };
        // Check even the reader's device and output before mutating KV.
        self.reader.validate(&reader)?;
        ensure!(writer.pages == step.pool_pages, "Ergo BMS seal pool differs from step");
        let prepared = step.seals.as_ref().map(|seals| -> Result<_> {
            let planes = self.seals.owner.layer_planes(writer.staging.ptr, writer.launch_rows.ptr, &[writer.post.cache])?;
            Ok((seals, planes, staging_slot_stride(writer.bank)?))
        }).transpose()?;
        // SAFETY: upload checked unique writable pages and both seal groups.
        // The validated writer owns this layer's staging, pool and packed
        // rows through the reader and final seal, all on one rank stream.
        unsafe {
            self.writer.launch(writer, stream)?;
            match prepared {
                Some((seals, planes, stride)) => seals.around_attention(&self.seals, planes, stride,
                    stream, || self.reader.launch(&reader, stream)),
                None => self.reader.launch(&reader, stream),
            }
        }
    }
}

struct Work {
    bms_step: Option<BmsStep>,
    rows: usize,
    live_rows: usize,
    bank: usize,
    origins: Vec<Origin>,
    shared_table: bool,
    kind: ExpertV2SourceKind,
    segments: Vec<PackedSegment>,
}

pub struct Mounted<'r, 'a> {
    library: &'a NativeLibrary,
    cfg: &'r ErgoConfig,
    ranks: Vec<Rank<'a>>,
    caches: &'r [RankCache<'a>],
    shape: Shape,
    step: StepTables,
    physical_pages: usize,
    peer: Option<PeerExchange<'a>>,
    link: Option<SparkLink<'a>>,
    /// The Spark home: the rank that routes, sends and lands Spark waves and
    /// whose one combine launch reads every intake plane of the link.
    spark: usize,
    /// Spark wave tables on the Spark home; also the local combine tables
    /// when the Spark home is rank 0.
    exchange: Exchange<'a>,
    /// Rank 0's local combine tables when the Spark home is rank 1.
    local_exchange: Option<Exchange<'a>>,
    prefill_combine: Option<CoordinatorCombine<'a>>,
    decode_combine: Option<CoordinatorCombine<'a>>,
    quant: Option<Quantizer<'a>>,
    /// Per wave, the Spark home's `expert_wire` plane: FP8 requests are sent from it.
    request_planes: Vec<crate::shared::spark_waves::RequestPlane>,
    local: Vec<super::local::LocalRank<'a>>,
    local_combine: Option<CoordinatorCombine<'a>>,
    onboarded: usize,
    graphs: Option<JoinedGraphs<'a>>,
    /// Whether the banks capture: `--decode-graphs` and a nonzero reserve on some rank.
    graph_state: crate::shared::decode_graph::DecodeGraphState,
    graph_active: bool,
    selector_owners: Vec<cuteafd_loader_placement::placement::planner::Allocation>,
    head: Allocation<'a>,
    /// The dSpark drafter's tap and input owners (`None` with `SPECULATOR=off`).
    draft: Option<MountedDraft<'a>>,
    /// The resolved reply wires (RFC #573 section 1a).
    phases: ErgoPhases,
    /// The reply-reference host table, staging and gather; present iff a phase is referenced.
    reply_ref: Option<super::reply_ref::ReplyRefCombine<'a>>,
    bms: Option<BmsAttention<'a>>,
    works: Vec<Option<Work>>,
    terminal: Terminal,
    // Pair channels alternate by operation ordinal, not by wave or row count.
    attention_ordinal: u64,
    ffn_ordinal: u64,
    routed_ordinal: u64,
    route_ordinal: u64,
    partial_ordinal: u64,
    ffn_pre_norm: FfnPreNorm,
}

impl<'r, 'a> Mounted<'r, 'a> {
    /// Constructor for a topology with all routed layers on Sparks. Do not
    /// expose as serving until the allocating startup and worker qualification
    /// are wired. Every rank must already hold the admitted core and metadata.
    #[allow(clippy::too_many_arguments)]
    pub fn mount(
        programs: &'a [Programs<'a>],
        cfg: &'r ErgoConfig,
        ranks: Vec<Rank<'a>>,
        caches: &'r [RankCache<'a>],
        shape: Shape,
        step: StepTables,
        physical_pages: usize,
        link: Option<SparkLink<'a>>,
        spark: usize,
        local: Vec<super::local::LocalRank<'a>>,
        policy: ErgoPhases,
        placement_version: u64,
        graph_policies: Option<Vec<cuteafd_loader_placement::placement::graph_reserve::Resolved>>,
        selector_owners: Vec<cuteafd_loader_placement::placement::planner::Allocation>,
        is_exl3: bool,
        draft: Option<MountedDraft<'a>>,
        reply_ref: Option<super::reply_ref::ReplyRefCombine<'a>>,
    ) -> Result<Self> {
        // Contract C5: the staging and gather exist exactly when a Spark phase is referenced.
        ensure!(reply_ref.is_some() == (policy.reference() && link.is_some()),
            "Ergo reply-reference owners differ from the resolved phases");
        ensure!(
            matches!(ranks.len(), 1 | 2)
                && ranks.len() == caches.len()
                && programs.len() == ranks.len()
                && spark < ranks.len()
                && cfg.vocab_size == 262144
                && step.rows == shape.unit_rows
                && step.decode_rows == shape.decode_rows
                && step.stride >= shape.context.div_ceil(cuteafd_loader_ergo::families::ergo::cache::PAGE_ROWS as usize)
                && step.waves == shape.waves
                && ranks.iter().all(|rank| rank.step.layout() == step)
                && link
                    .as_ref()
                    .is_none_or(|link| link.device() == ranks[spark].stream.device.id
                        && link.capacity() as usize >= shape.unit_rows
                        && link.waves() == shape.waves),
            "Ergo mounted rank/transport extent"
        );
        let bms = match caches[0].bms_layout(step.staging, physical_pages)? {
            Some(layout) => {
                ensure!(ranks.len() == 1 && graph_policies.is_none() && draft.is_none()
                    && step.decode_rows <= cuteafd_core::KV_BMS_SEAL_ROWS
                    && step.stride <= physical_pages,
                    "Ergo BMS requires eager exact TP1 attention without speculation");
                Some(ranks[0].device().run(|| BmsAttention::load(ranks[0].stream.device, &programs[0], layout, &caches[0]))?)
            }
            None => {
                if ranks.len() == 2 {
                    caches[1].bms_layout(None, physical_pages)?;
                }
                None
            }
        };
        // SAFETY: a wave's `expert_wire` is written only by its RouteQuant on the Spark
        // home's stream, inside `send`, and the shared scheduler gives a unit nothing
        // between its send and its land, also after a failure. The lane's backing is a
        // field of this owner, whose drop runs `terminal_teardown` first: the link releases
        // its registrations after the streams drained, or the process aborts.
        let request_planes = if link.is_some() && cuteafd_core::ergo_expert_input() == cuteafd_core::ErgoExpertInput::Fp8 {
            (0..shape.waves).map(|wave| unsafe { ranks[spark].lane.request_plane("expert_wire", wave) })
                .collect::<Result<Vec<_>>>()?
        } else { Vec::new() };
        let onboarded = local.first().map_or(0, |owner| owner.layers());
        ensure!(
            (local.is_empty()
                || local.len() == ranks.len() && local.iter().all(|r| r.layers() == onboarded))
                && (onboarded == cfg.routed_layers() || link.is_some())
                && (onboarded < cfg.routed_layers() || link.is_none()),
            "Ergo local and remote owner coverage"
        );
        let library = programs[0].library();
        {
            let rank = &ranks[0];
            let ids = rank.p("token_ids", 0)?;
            rank.device()
                .run(|| unsafe { library.reserve_h2d_ordered(ids, rank.raw()) })?;
            if let Some(draft) = &draft {
                ensure!(
                    super::draft::TAP_LAYERS.iter().all(|&tap| tap + 1 < cfg.layers),
                    "Ergo dSpark taps need a layer after each tapped exit"
                );
                rank.device().run(|| unsafe {
                    library.reserve_h2d_ordered(draft.input.ids.buffer, rank.raw())
                })?;
            }
        }
        let peer = if ranks.len() == 2 {
            let attn_bytes = shape.unit_rows * Channel::Attention.row_bytes(cfg.hidden, cfg.topk);
            let moe_bytes = shape.unit_rows * Channel::Moe.row_bytes(cfg.hidden, cfg.topk);
            let routed_bytes = shape.unit_rows * Channel::RoutedOut.row_bytes(cfg.hidden, cfg.topk);
            let endpoints = std::array::from_fn(|i| RankDevice {
                device: ranks[i].stream.device.id,
                stream: ranks[i].raw(),
            });
            let mut sizes = vec![attn_bytes, attn_bytes, moe_bytes, moe_bytes, routed_bytes, routed_bytes];
            if onboarded > 0 {
                let route_bytes = shape.unit_rows * Channel::RouteIds.row_bytes(cfg.hidden, cfg.topk);
                let partial_bytes = shape.unit_rows * Channel::Partials.row_bytes(cfg.hidden, cfg.topk);
                sizes.extend([route_bytes, route_bytes, partial_bytes, partial_bytes]);
            }
            Some(PeerExchange::new_abortable_sized(
                library,
                endpoints,
                &sizes,
                shape.decode_rows * cfg.hidden * 4,
            )?)
        } else {
            None
        };
        let allocate = |r: &Rank<'a>| {
            Exchange::allocate(
                r.stream.device,
                shape.unit_rows,
                shape.decode_rows,
                shape.waves,
                policy,
                placement_version,
                r.raw(),
            )
        };
        let mut exchange = allocate(&ranks[spark])?;
        let mut local_exchange = (spark != 0).then(|| allocate(&ranks[0])).transpose()?;
        if onboarded > 0 {
            let tables = local_exchange.as_mut().unwrap_or(&mut exchange);
            if let Some(peer) = &peer {
                let p_base = channel_slot_base(Channel::Partials);
                tables.bind_local(&[
                    vec![
                        local[0].output().ptr as u64,
                        peer.recv_buffer(0, p_base)?.ptr as u64,
                    ],
                    vec![
                        local[0].output().ptr as u64,
                        peer.recv_buffer(0, p_base + 1)?.ptr as u64,
                    ],
                ])?;
            } else {
                tables.bind_local(&[vec![local[0].output().ptr as u64]])?;
            }
        }
        let r = &ranks[0];
        let s = &ranks[spark];
        let (prefill_combine, decode_combine, quant) = if link.is_some() {
            let programs = &programs[spark];
            let (prefill, decode, quant) = s.device().run(|| {
                Ok((
                    CoordinatorCombine::load(programs, Reply::spark(policy, true))?,
                    CoordinatorCombine::load(programs, Reply::spark(policy, false))?,
                    Quantizer::load(programs, s.stream.device)?,
                ))
            })?;
            (Some(prefill), Some(decode), Some(quant))
        } else {
            (None, None, None)
        };
        let local_combine = if onboarded > 0 {
            Some(
                r.device()
                    .run(|| CoordinatorCombine::load(&programs[0], Reply::LOCAL))?,
            )
        } else {
            None
        };
        let head_rank = ranks.last().context("Ergo head rank")?;
        let (stored, trimmed) = cuteafd_loader_ergo::families::ergo::lane::head_planes_for_rows(
            shape.decode_rows,
            cfg.vocab_size,
            cfg.vocab_size,
        )?;
        let head = Allocation::new(
            head_rank.stream.device,
            stored + trimmed,
            Tag::workspace("ergo/head-logits"),
        )?;
        let graph_state = crate::shared::decode_graph::DecodeGraphState::effective(
            graph_policies.is_some(), graph_policies.iter().flatten().copied());
        let graphs = graph_policies
            .map(|policies| {
                JoinedGraphs::new(
                    &ranks.iter().map(|r| r.stream.device).collect::<Vec<_>>(),
                    &ranks.iter().map(|r| r.raw()).collect::<Vec<_>>(),
                    policies,
                    shape.decode_rows,
                    is_exl3,
                )
            })
            .transpose()?;
        Ok(Self {
            library,
            cfg,
            ranks,
            caches,
            shape,
            step,
            physical_pages,
            peer,
            link,
            spark,
            exchange,
            local_exchange,
            prefill_combine,
            decode_combine,
            quant,
            request_planes,
            local,
            onboarded,
            local_combine,
            graphs,
            graph_state,
            graph_active: false,
            selector_owners,
            head,
            draft,
            phases: policy,
            reply_ref,
            bms,
            works: (0..shape.waves).map(|_| None).collect(),
            terminal: Terminal::Live,
            attention_ordinal: 0,
            ffn_ordinal: 0,
            routed_ordinal: 0,
            route_ordinal: 0,
            partial_ordinal: 0,
            ffn_pre_norm: FfnPreNorm::default(),
        })
    }
    /// Resolves `--decode-graph-buckets` for this mounted lane at startup,
    /// before the prewarm, through the shared resolver on the banks' graph
    /// state. `off` and `auto` above `live_rows::AUTO_MAX_ROWS` return before
    /// probing: no `*_live` module loads, the banks keep the padded ladder and
    /// every launch is the exact-row one; `auto` on an ineligible core or a
    /// missing twin falls back the same way after the probe. Only a resolved
    /// unset/`auto`/`on` binds the twins on each owner's device and switches the
    /// banks to the zero-waste ladder (`live_rows::ladder`, keyed by
    /// `graphs::bucket_rows`).
    pub fn resolve_live_rows(
        &mut self,
        mode: crate::shared::decode_graph::DecodeGraphBuckets,
        has_exl3: bool,
    ) -> Result<bool> {
        use super::live_rows;
        let decode_rows = self.shape.decode_rows;
        let active = live_rows::resolve(mode, live_rows::QUALIFIED, self.graph_state, decode_rows,
            has_exl3, || self.live_requirements())?;
        if active {
            self.bind_live_twins()?;
            self.graphs
                .as_mut()
                .context("Ergo live buckets without graph banks")?
                .use_live_ladder(live_rows::ladder(decode_rows))?;
        }
        Ok(active)
    }
    /// Loads every `_live` twin [`Self::live_requirements`] probed, each on its
    /// owner's device; any absent twin fails closed.
    fn bind_live_twins(&mut self) -> Result<()> {
        for r in &mut self.ranks {
            let device = r.stream.device;
            device.run(|| r.core.bind_live())?;
        }
        for (local, r) in self.local.iter_mut().zip(&self.ranks) {
            r.device().run(|| local.bind_live())?;
        }
        if let Some(combine) = self.local_combine.as_mut() {
            self.ranks[0].device().run(|| combine.bind_live())?;
        }
        if let Some(quant) = self.quant.as_mut() {
            self.ranks[self.spark].device().run(|| quant.bind_live())?;
        }
        Ok(())
    }
    /// What a bucketed decode step launches inside its sections and the
    /// admitted core or the package lacks. The Spark combine, embedding and
    /// head stay outside the graphs at exact live rows and need no twin.
    fn live_requirements(&self) -> crate::shared::decode_graph::LiveDecodeRequirements {
        let mut ineligible = Vec::new();
        let mut missing = Vec::new();
        for r in &self.ranks {
            ineligible.extend(r.core.live_ineligible());
            missing.extend(r.core.missing_live());
        }
        for local in &self.local {
            missing.extend(local.missing_live());
        }
        missing.extend(self.local_combine.as_ref().and_then(CoordinatorCombine::missing_live));
        missing.extend(self.quant.as_ref().and_then(Quantizer::missing_live));
        missing.sort();
        missing.dedup();
        crate::shared::decode_graph::LiveDecodeRequirements::checked(ineligible, missing)
    }
    /// Startup prewarm of every decode row bucket on scratch slots and pages,
    /// before the scheduler owns them (`GRAPH_PREWARM`, #2303). Ergo segments
    /// are rank-local, so `GRAPH_PREWARM=off` leaves them to first-use capture.
    /// Each bucket runs real decode steps (Spark replies included) until a
    /// whole pass adds no first touch or capture: TP2 slot parities alternate
    /// between passes, so one pass does not reach every key. Scratch rows are
    /// never committed (lengths stay zero) and no prefix mark is published.
    /// Reserves stay the admitted, unmeasured planning envelope.
    pub fn prewarm_graphs(&mut self) -> Result<()> {
        const MAX_PASSES: usize = 8;
        let Some(buckets) = self.graphs.as_ref().map(|g| g.buckets().to_vec()) else {
            return Ok(());
        };
        let Some(_startup) = crate::shared::decode_graph::sites::startup(super::graphs::spans())
        else {
            return Ok(());
        };
        // A scratch sequence starts at position 0, so it holds at most one
        // rollback step and never more than the served context.
        let per_slot = (cuteafd_loader_ergo::families::ergo::cache::SWA_RING_STEP as usize).min(self.shape.context);
        let page_rows = cuteafd_loader_ergo::families::ergo::cache::PAGE_ROWS as usize;
        let started = std::time::Instant::now();
        let mut warmed = Vec::with_capacity(buckets.len());
        for &rows in &buckets {
            let Some(layout) = prewarm_scratch(rows, &buckets, per_slot, self.shape.slots.min(self.physical_pages), page_rows) else {
                tracing::debug!(rows, per_slot, slots = self.shape.slots, "Ergo graph bucket unreachable; not prewarmed");
                continue;
            };
            let pages = layout.last().map_or(0, |(_, p)| p.end);
            ensure!(
                pages <= self.physical_pages,
                "Ergo graph prewarm bucket {rows} needs {pages} scratch pages"
            );
            let tokens: Vec<Vec<u32>> = layout.iter().map(|&(n, _)| vec![0; n]).collect();
            let mut placements = layout
                .iter()
                .enumerate()
                .map(|(slot, (_, p))| -> Result<Placement> {
                    Ok(Placement { slot, pages: p.clone().map(u32::try_from).collect::<Result<_, _>>()?, len: 0 })
                })
                .collect::<Result<Vec<_>>>()?;
            let mut passes = 0;
            loop {
                ensure!(passes < MAX_PASSES, "Ergo graph prewarm of {rows} rows still capturing after {MAX_PASSES} passes");
                let before = self.graphs.as_ref().map_or(0, JoinedGraphs::progress);
                let sequences: Vec<_> = placements
                    .iter_mut()
                    .zip(&tokens)
                    .map(|(p, t)| (p, t.as_slice()))
                    .collect();
                let _ = self.verify(&sequences, VerifyMode::Decode)?;
                self.complete()?;
                passes += 1;
                if self.graphs.as_ref().map_or(0, JoinedGraphs::progress) == before {
                    break;
                }
            }
            ensure!(placements.iter().all(|p| p.len == 0), "Ergo graph prewarm committed scratch rows");
            tracing::debug!(rows, passes, "Ergo decode graph bucket prewarmed");
            warmed.push(rows);
        }
        self.drain_ranks()?;
        tracing::info!(buckets = ?warmed, elapsed = ?started.elapsed(), "Ergo decode graph prewarm completed on scratch state");
        Ok(())
    }
    pub fn start_reserve_census(&mut self, layout: impl FnOnce() -> serde_json::Value) -> Result<()> {
        self.drain_ranks()?;
        self.graphs.as_mut().context("Ergo graph owner absent")?
            .start_reserve_census(layout())
    }

    /// Terminal teardown: release peer and Spark wait words, then drain
    /// every bound stream before graph storage is cleared.
    fn terminal_teardown(&mut self) -> Result<()> {
        if let Some(graphs) = &mut self.graphs {
            graphs.abandon();
        }
        self.graph_active = false;
        // Release peer and Spark wait words before draining bound streams.
        if let Some(peer) = &self.peer {
            peer.publish_abort()?;
        }
        if let Some(link) = &mut self.link {
            link.terminal_quiesce()?;
        }
        self.drain_ranks()?;
        if let Some(link) = &mut self.link {
            link.terminal_drain_copies()?;
            link.terminal_release()?;
        }
        if let Some(graphs) = &mut self.graphs {
            // Rank streams and Spark consumers drained above. Complete
            // the opt-in observation before clearing graph ownership.
            graphs.finish_reserve_census();
            // SAFETY: rank streams and Spark consumers drained above.
            unsafe {
                graphs.clear_drained()?;
            }
        }
        if let Some(peer) = &self.peer {
            peer.finish_terminal(true);
        }
        Ok(())
    }
    /// Drains every rank stream, then the reply-reference gathers that wait on them.
    fn drain_ranks(&self) -> Result<()> {
        for r in &self.ranks {
            r.stream.drain()?;
        }
        self.reply_ref.as_ref().map_or(Ok(()), |reply_ref| reply_ref.drain())
    }
    fn segment(
        &self,
        rank: usize,
        layer: usize,
        wave: usize,
        section: Section,
        mut run: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        // A segment is rank-local work: it enqueues on its rank's device. The
        // scheduler thread runs under the head GPU, so a segment that inherited
        // the caller's device would launch rank 0's kernels on GPU 1. Every
        // segment, eager or captured, prefill or decode, enters the rank's
        // device scope here, once, through the shared `Device::run`.
        // A bucketed decode section launches every kernel's live form against
        // this rank's step header, eager first touch and captured replay alike.
        self.ffn_pre_norm.section(|| {
            let _live = self.live_scope(rank)?;
            let owner = self.ranks.get(rank).context("Ergo segment rank outside owners")?;
            owner.device().run(|| {
                if !self.graph_active {
                    return run();
                }
                let work = self.work(wave)?;
                // Decode and verify share a persistent bank and always use slot zero.
                // Prefill/scoring pointers or page-table pitch cannot alias this key.
                ensure!(
                    wave == 0 && work.bank == self.step.decode_bank() && !work.shared_table,
                    "Ergo decode graph segment outside stable metadata bank"
                );
                let key = Key {
                    layer,
                    rows: work.rows,
                    table_stride: self.step.stride,
                    section,
                };
                let graphs = self
                    .graphs
                    .as_ref()
                    .context("Ergo graph cycle lacks owner")?;
                // SAFETY: only rank-local kernels over the stable bank and owned
                // planes; all peer waits, transport and host uploads stay outside.
                unsafe { graphs.run(rank, key, owner.raw(), &mut run) }
            })
        })
    }
    /// Rank 0's local combine tables: its own exchange when the Spark home is rank 1.
    fn local_tables(&self) -> &Exchange<'a> {
        self.local_exchange.as_ref().unwrap_or(&self.exchange)
    }
    /// Whether this cycle runs zero-waste `*d_live_rows` bucketed sections.
    fn live_step(&self) -> bool {
        self.graph_active && self.graphs.as_ref().is_some_and(JoinedGraphs::live)
    }
    /// The live-row scope of `rank`'s sections on a bucketed step: its step
    /// header's `*d_live_rows`, stable for every capture and replay.
    fn live_scope(&self, rank: usize) -> Result<Option<super::live_rows::Scope>> {
        if !self.live_step() {
            return Ok(None);
        }
        let owner = self.ranks.get(rank).context("Ergo segment rank outside owners")?;
        Ok(Some(super::live_rows::scope(owner.step.live_rows_ptr()?)))
    }
    /// The live row count TP2 pushes ship on a bucketed step (`None`: every row).
    fn push_live(&self, wave: usize) -> Result<Option<usize>> {
        Ok(self.live_step().then_some(self.work(wave)?.live_rows))
    }
    fn work(&self, wave: usize) -> Result<&Work> {
        self.works
            .get(wave)
            .and_then(Option::as_ref)
            .context("Ergo wave is not live")
    }
    fn begin(
        &mut self,
        wave: usize,
        bank: usize,
        sequences: &[Sequence<'_>],
        tokens: &[u32],
        pad_to: Option<usize>,
        kind: ExpertV2SourceKind,
        shared: bool,
    ) -> Result<()> {
        ensure!(
            wave < self.works.len() && self.works[wave].is_none(),
            "Ergo wave reused before retire"
        );
        let mut metadata = Metadata::build(
            &self.step,
            sequences,
            self.caches[0].layout_ring_rows(),
            self.shape.slots,
            self.physical_pages,
            self.shape.context,
            shared,
        )?;
        let live_rows = metadata.rows();
        ensure!(
            live_rows == tokens.len() && tokens.iter().all(|&t| (t as usize) < self.cfg.vocab_size),
            "Ergo token extent/ID"
        );
        let rows = pad_to.unwrap_or(live_rows);
        ensure!(rows >= live_rows, "Ergo bucket rows below live rows");
        ensure!(self.step.staging.is_none() || pad_to.is_none(), "Ergo BMS requires exact rows");
        // A bucketed live step embeds, ships and reads only its live rows; the
        // padded metadata stays as a second guard behind the live kernels.
        let live = pad_to.is_some() && self.live_step();
        let mut padded_tokens;
        let upload_tokens = if rows > live_rows && !live {
            metadata.pad_to(rows)?;
            padded_tokens = Vec::with_capacity(rows);
            padded_tokens.extend_from_slice(tokens);
            padded_tokens.resize(rows, 0);
            &padded_tokens[..]
        } else {
            tokens
        };
        let rank = &self.ranks[0];
        // Check sealing and writable ownership before enqueueing even the
        // token upload. Preserve ordinary ranks' token-first upload order.
        let bms_step = if self.bms.is_some() {
            Some(rank.step.upload(bank, &metadata, rank.raw())?.context("Ergo BMS upload absent")?)
        } else {
            None
        };
        // Only rank zero owns embedding; ordered upload source is reserved
        // once and can be reused only after the bound stream reaches it.
        let input = rank.p("token_ids", wave)?;
        let bytes: Vec<_> = upload_tokens.iter().flat_map(|t| t.to_ne_bytes()).collect();
        rank.device()
            .run(|| unsafe { self.library.copy_h2d_reserved(input, &bytes, rank.raw()) })?;
        if bms_step.is_none() {
            for r in &self.ranks {
                r.step.upload(bank, &metadata, r.raw())?;
            }
        }
        if live {
            ensure!(bank == self.step.decode_bank(), "Ergo live step outside the decode bank");
            let header = cuteafd_ffi::DecodeStepHeader::new(live_rows, rows,
                kind == ExpertV2SourceKind::MtpVerify)?;
            for r in &self.ranks {
                r.step.upload_header(&header, r.raw())?;
            }
        }
        let embedded = if live { live_rows } else { rows };
        rank.core.embed(
            &rank.weights,
            embedded,
            input,
            rank.p("residual", wave)?,
            rank.raw(),
        )?;
        if let Some(peer) = &self.peer {
            self.direct(peer, wave, "residual", embedded * self.cfg.hidden * 4)?;
        }
        // Spark origins are the live rows only: graph-bucket padding stays on
        // the coordinator and never reaches the wire or the expert workers.
        let origins: Vec<_> = sequences
            .iter()
            .flat_map(|s| {
                (s.start..s.start + s.rows).map(|p| Origin {
                    request: s.slot as u64,
                    position: p as u64,
                })
            })
            .collect();
        ensure!(origins.len() == live_rows, "Ergo live origins differ from metadata rows");
        let mut seg_first = 0usize;
        let segments: Vec<_> = sequences
            .iter()
            .map(|s| {
                let seg = PackedSegment {
                    first: seg_first,
                    rows: s.rows,
                };
                seg_first += s.rows;
                seg
            })
            .collect();
        self.works[wave] = Some(Work {
            bms_step,
            rows,
            live_rows,
            bank,
            origins,
            shared_table: shared,
            kind,
            segments,
        });
        Ok(())
    }
    fn direct(
        &self,
        peer: &PeerExchange<'a>,
        wave: usize,
        plane: &str,
        bytes: usize,
    ) -> Result<()> {
        let src = self.ranks[0].p(plane, wave)?;
        let dst = self.ranks[1].p(plane, wave)?;
        ensure!(
            bytes <= src.bytes && bytes <= dst.bytes,
            "Ergo direct peer extent"
        );
        // Rank one signals that its previous read of this destination
        // completed. No signal/overwrite races on subsequent reused waves.
        peer.signal(1, DIRECT)?;
        peer.wait(0, DIRECT)?;
        peer.push_to(0, DIRECT, src.ptr, dst.ptr, bytes)?;
        peer.wait(1, DIRECT)
    }
    #[allow(clippy::too_many_arguments)]
    fn enqueue_attention(
        r: &Rank<'a>,
        kind: ExpertV2SourceKind,
        cache: &RankCache<'a>,
        layer: usize,
        wave: usize,
        rows: usize,
        bank: usize,
        decode_bank: usize,
        stride: usize,
        q_row_bytes: usize,
        segments: &[PackedSegment],
        shared: bool,
        full: bool,
        bms: Option<(&BmsAttention<'a>, &BmsStep)>,
    ) -> Result<()> {
        let residual = r.p("residual", wave)?;
        let norm = r.p("normed", wave)?;
        let qkv = r.p("qkv", wave)?;
        r.core.pre_norm(
            &r.weights,
            layer,
            Branch::Attention,
            rows,
            residual,
            norm,
            r.raw(),
        )?;
        r.core
            .project(kind, &r.weights, layer, ProjectionId::Qkv, rows, norm, qkv, r.raw())?;
        let kv = cache.layer(layer)?;
        let post = r.core.qkv_post(
            &r.weights,
            layer,
            rows,
            qkv,
            r.m("positions", bank)?,
            r.rope.cos.buffer,
            r.rope.sin.buffer,
            if full {
                r.m("page_slots", bank)?
            } else {
                r.m("step_slots", bank)?
            },
            r.p("q", wave)?,
            if full { kv } else { r.p("kv_step", wave)? },
        )?;
        let out = r.p("attention", wave)?;
        // Every post, attention and commit launch of a bucketed section skips
        // the rows at or above the live count: no KV, ring or output write.
        let live = super::live_rows::current();
        r.device().run(|| unsafe {
            if full {
                if let Some((programs, step)) = bms {
                    ensure!(live.is_null(), "Ergo BMS cannot launch bucketed attention");
                    // QKV projection has consumed normed. Reuse its BF16 plane
                    // for the packed K/V rows until attention finishes on the
                    // same rank stream, before any other wave can overwrite it.
                    let writer = cache.bms_post_batch(layer, post, step, norm)?;
                    return programs.launch(&writer, step, out, r.raw());
                }
                if shared && segments.len() > 1 {
                    ensure!(live.is_null(), "Ergo packed shared-table attention is prefill-only");
                    let page_table = r.m("page_table", decode_bank)?;
                    let mut batches = Vec::with_capacity(segments.len());
                    for (seg_idx, seg) in segments.iter().enumerate() {
                        let batch = AttentionFullBatch {
                            rows: seg.rows,
                            table_stride: stride,
                            shared_page_table: true,
                            q: view(post.query, seg.first * q_row_bytes, seg.rows * q_row_bytes)?,
                            kv,
                            positions: view(post.positions, seg.first * 8, seg.rows * 8)?,
                            page_table: view(page_table, seg_idx * stride * 4, stride * 4)?,
                            out: view(out, seg.first * q_row_bytes, seg.rows * q_row_bytes)?,
                        };
                        r.core.attention.validate_full(&batch)?;
                        batches.push(batch);
                    }
                    r.core.attention.full_post_only(&post, r.raw())?;
                    for batch in &batches {
                        r.core.attention.full_attention(batch, r.raw())?;
                    }
                    Ok(())
                } else {
                    r.core.attention.full_live(
                        &post,
                        r.m("page_table", bank)?,
                        stride,
                        shared,
                        out,
                        live,
                        r.raw(),
                    )
                }
            } else {
                r.core.attention.sliding_live(
                    &post,
                    kv,
                    r.m("ring_slots", bank)?,
                    r.m("seq_first", bank)?,
                    out,
                    live,
                    r.raw(),
                )?;
                r.core.attention.commit.launch_live(
                    &SwaCommitBatch {
                        rows,
                        kv_step: post.cache,
                        ring: kv,
                        ring_slots: r.m("ring_slots", bank)?,
                        seq_first: r.m("seq_first", bank)?,
                    },
                    live,
                    r.raw(),
                )
            }
        })
    }

    /// The `LayerExit` cast feeding this layer's attention on the head rank:
    /// the residual the pre-norm reads, into the wave's retained tap owner.
    /// Decode/verify (the decode bank) write only the decode owner, so its
    /// cast is a node of the captured section and its pointers never move.
    fn tap(&self, r: &Rank<'a>, layer: usize, wave: usize, rows: usize, bank: usize) -> Result<()> {
        let (Some(draft), Some(index)) = (&self.draft, tap_before(layer)) else {
            return Ok(());
        };
        let plane = if bank == self.step.decode_bank() { TapPlane::Decode } else { TapPlane::Prefill(wave) };
        draft.taps.cast(self.library, plane, index, r.p("residual", wave)?, rows, r.raw())
    }
    fn attn(&mut self, layer: usize, wave: usize) -> Result<()> {
        let work = self.work(wave)?;
        let (rows, bank, shared, segments, kind) =
            (work.rows, work.bank, work.shared_table, work.segments.clone(), work.kind);
        let decode_bank = self.step.decode_bank();
        let home = self.ranks.len() - 1;
        let q_row_bytes = (self.cfg.heads / self.ranks.len()) * HEAD_DIM * 2;
        let full = self.cfg.attention[layer] == ErgoAttention::Full;
        if self.ranks.len() == 1 {
            let r = &self.ranks[0];
            return self.segment(0, layer, wave, Section::Attention, || {
                self.tap(r, layer, wave, rows, bank)?;
                Self::enqueue_attention(
                    r,
                    kind,
                    &self.caches[0],
                    layer,
                    wave,
                    rows,
                    bank,
                    decode_bank,
                    self.step.stride,
                    q_row_bytes,
                    &segments,
                    shared,
                    full,
                    self.bms.as_ref().zip(work.bms_step.as_ref()),
                )?;
                r.core.project(
                    kind,
                    &r.weights,
                    layer,
                    ProjectionId::AttentionOut,
                    rows,
                    r.p("attention", wave)?,
                    r.p("attended", wave)?,
                    r.raw(),
                )?;
                r.core.finish_branch(
                    &r.weights,
                    layer,
                    Branch::Attention,
                    rows,
                    r.p("attended", wave)?,
                    r.p("residual", wave)?,
                    r.p("hidden", wave)?,
                    r.raw(),
                )
            });
        }
        for (i, r) in self.ranks.iter().enumerate() {
            self.segment(i, layer, wave, Section::AttentionProduce, || {
                if i == home {
                    self.tap(r, layer, wave, rows, bank)?;
                }
                Self::enqueue_attention(
                    r,
                    kind,
                    &self.caches[i],
                    layer,
                    wave,
                    rows,
                    bank,
                    decode_bank,
                    self.step.stride,
                    q_row_bytes,
                    &segments,
                    shared,
                    full,
                    None,
                )?;
                r.core.project(
                    kind,
                    &r.weights,
                    layer,
                    ProjectionId::AttentionOut,
                    rows,
                    r.p("attention", wave)?,
                    r.p("o_core", wave)?,
                    r.raw(),
                )
            })?;
        }
        let base = channel_slot_base(Channel::Attention);
        let parity = (self.attention_ordinal % 2) as usize;
        let slot = base + parity;
        self.attention_ordinal = self
            .attention_ordinal
            .checked_add(1)
            .context("Ergo exchange ordinal overflow")?;
        let section = Section::AttentionFinish(parity == 1);
        self.exchange_halves(layer, wave, ProjectionId::AttentionOut, slot, section, |r, attended| {
            r.core.finish_branch(
                &r.weights,
                layer,
                Branch::Attention,
                rows,
                attended,
                r.p("residual", wave)?,
                r.p("hidden", wave)?,
                r.raw(),
            )
        })?;
        Ok(())
    }

    /// Adds both ranks' FP32 halves of `id` in exchange slot `slot` and runs `finish` on each
    /// rank over its BF16 sum, in [`exchange_steps`] order. Returns the Spark home's sum, which
    /// in a sum-off-home exchange is its receive slot: valid until the channel's next exchange
    /// but one.
    fn exchange_halves(
        &self,
        layer: usize,
        wave: usize,
        id: ProjectionId,
        slot: usize,
        section: Section,
        finish: impl Fn(&Rank<'a>, Buffer) -> Result<()>,
    ) -> Result<Buffer> {
        let (half, reduced, out) = match id {
            ProjectionId::AttentionOut => ("o_core", "o_reduced", "attended"),
            ProjectionId::SharedDown => ("down_core", "down_reduced", "shared_out"),
            _ => anyhow::bail!("Ergo projection {id:?} has no halves to exchange"),
        };
        let (rows, kind) = {
            let w = self.work(wave)?;
            (w.rows, w.kind)
        };
        let live = self.push_live(wave)?;
        let bytes = |step: ExchangeStep| super::live_rows::push_bytes(live, rows, step.row_bytes(self.cfg.hidden));
        let peer = self.peer.as_ref().context("Ergo pair owner missing")?;
        let mut home_sum = self.ranks[self.spark].p(out, wave)?;
        for (i, step) in exchange_steps(sum_off_home(kind, self.route(layer), self.spark)) {
            let r = &self.ranks[i];
            match step {
                ExchangeStep::PushHalf => peer.push(i, slot, r.p(half, wave)?.ptr, bytes(step))?,
                ExchangeStep::Wait => peer.wait(i, slot)?,
                ExchangeStep::Sum => self.segment(i, layer, wave, section, || {
                    let own = r.p(half, wave)?;
                    let remote = peer.recv_buffer(i, slot)?;
                    let (a, b) = if i == 0 { (own, remote) } else { (remote, own) };
                    let sum = r.p(out, wave)?;
                    r.core.reduce(
                        &r.weights,
                        layer,
                        id,
                        rows,
                        a,
                        b,
                        r.p(reduced, wave)?,
                        r.p("hidden", wave)?,
                        sum,
                        r.raw(),
                    )?;
                    finish(r, sum)
                })?,
                ExchangeStep::PushSum => peer.push(i, slot, r.p(out, wave)?.ptr, bytes(step))?,
                ExchangeStep::TakeSum => {
                    home_sum = peer.recv_buffer(i, slot)?;
                    self.segment(i, layer, wave, section, || finish(r, home_sum))?;
                }
            }
        }
        Ok(home_sum)
    }

    fn next_ffn_slot(&mut self) -> Result<(usize, usize)> {
        let base = channel_slot_base(Channel::Moe);
        let parity = (self.ffn_ordinal % 2) as usize;
        self.ffn_ordinal = self
            .ffn_ordinal
            .checked_add(1)
            .context("Ergo FFN exchange ordinal overflow")?;
        Ok((base + parity, parity))
    }

    /// `normed_ready`: this rank's `send` wrote the FFN pre-norm of this wave's residual into
    /// `normed` (the router input) and no section ran since ([`FfnPreNorm::reusable`]), so the
    /// shared expert reads it as is. Otherwise recompute it: `normed` is shared by every wave.
    fn enqueue_ffn_frontend(r: &Rank<'a>, kind: ExpertV2SourceKind, layer: usize, wave: usize, rows: usize, up: ProjectionId,
        normed_ready: bool) -> Result<()> {
        let normed = r.p("normed", wave)?;
        let act = r.p("shared_up", wave)?;
        FfnPreNorm::frontend(
            normed_ready,
            || r.core.pre_norm(&r.weights, layer, Branch::Ffn, rows, r.p("residual", wave)?, normed, r.raw()),
            || {
                r.core.project(kind, &r.weights, layer, up, rows, normed, act, r.raw())?;
                r.core.relu_squared(rows, up, act, r.raw())
            },
        )
    }

    fn dense(&mut self, layer: usize, wave: usize) -> Result<()> {
        let work = self.work(wave)?;
        let (rows, kind) = (work.rows, work.kind);
        if self.ranks.len() == 1 {
            let r = &self.ranks[0];
            return self.segment(0, layer, wave, Section::DenseFfn, || {
                Self::enqueue_ffn_frontend(r, kind, layer, wave, rows, ProjectionId::DenseUp, false)?;
                let out = r.p("shared_out", wave)?;
                r.core.project(
                    kind,
                    &r.weights,
                    layer,
                    ProjectionId::DenseDown,
                    rows,
                    r.p("shared_up", wave)?,
                    out,
                    r.raw(),
                )?;
                r.core.finish_branch(
                    &r.weights,
                    layer,
                    Branch::Ffn,
                    rows,
                    out,
                    r.p("residual", wave)?,
                    r.p("hidden", wave)?,
                    r.raw(),
                )
            });
        }
        for (i, r) in self.ranks.iter().enumerate() {
            self.segment(i, layer, wave, Section::DenseProduce, || {
                Self::enqueue_ffn_frontend(r, kind, layer, wave, rows, ProjectionId::DenseUp, false)?;
                r.core.project(
                    kind,
                    &r.weights,
                    layer,
                    ProjectionId::DenseDown,
                    rows,
                    r.p("shared_up", wave)?,
                    r.p("down_core", wave)?,
                    r.raw(),
                )
            })?;
        }
        let (slot, parity) = self.next_ffn_slot()?;
        let nbytes = super::live_rows::push_bytes(self.push_live(wave)?, rows, self.cfg.hidden * 4);
        let peer = self.peer.as_ref().context("Ergo pair owner missing")?;
        for (i, r) in self.ranks.iter().enumerate() {
            peer.push(i, slot, r.p("down_core", wave)?.ptr, nbytes)?;
        }
        for (i, r) in self.ranks.iter().enumerate() {
            peer.wait(i, slot)?;
            self.segment(i, layer, wave, Section::DenseResidual(parity == 1), || {
                let own = r.p("down_core", wave)?;
                let remote = peer.recv_buffer(i, slot)?;
                let (a, b) = if i == 0 { (own, remote) } else { (remote, own) };
                let out = r.p("shared_out", wave)?;
                r.core.reduce(
                    &r.weights,
                    layer,
                    ProjectionId::DenseDown,
                    rows,
                    a,
                    b,
                    r.p("down_reduced", wave)?,
                    r.p("hidden", wave)?,
                    out,
                    r.raw(),
                )?;
                r.core.finish_branch(
                    &r.weights,
                    layer,
                    Branch::Ffn,
                    rows,
                    out,
                    r.p("residual", wave)?,
                    r.p("hidden", wave)?,
                    r.raw(),
                )
            })?;
        }
        Ok(())
    }

    fn send(&mut self, layer: usize, wave: usize) -> Result<Sent> {
        let work = self.work(wave)?;
        // Route and quantize the whole bucket inside the graph segment, but
        // ship only the leading live rows (row-major planes, rows `0..live`).
        // Router inputs are replicated on both ranks; the Spark home routes.
        let (rows, kind, origins) = (work.rows, work.kind, work.origins.clone());
        let r = &self.ranks[self.spark];
        let normed = r.p("normed", wave)?;
        let ids = r.p("route_ids", wave)?;
        let weights = r.p("route_weights", wave)?;
        let bf16_rows = cuteafd_core::ergo_expert_input() == cuteafd_core::ErgoExpertInput::Bf16;
        self.ffn_pre_norm.route(wave, layer, || self.segment(self.spark, layer, wave, Section::RouteQuant, || {
            r.core.pre_norm(
                &r.weights,
                layer,
                Branch::Ffn,
                rows,
                r.p("residual", wave)?,
                normed,
                r.raw(),
            )?;
            r.core.route(
                &r.weights,
                layer,
                rows,
                normed,
                r.p("router_logits", wave)?,
                ids,
                weights,
                r.raw(),
            )?;
            if bf16_rows { return Ok(()); }
            self.quant
                .as_ref()
                .context("Ergo remote quantizer absent")?
                .run(r, rows, wave)
        }))?;
        // BF16 requests ship the router's own input. Every wave shares `normed`, which is
        // safe: the send copies its sources in stream order, before later work rewrites it.
        let wire = if bf16_rows { normed } else { r.p("expert_wire", wave)? };
        let (lane, live) = (r.raw(), origins.len());
        // RFC #573 C7: a referenced unit forks its direction gather from right after RouteQuant
        // onto the return slot the send picks, for the live rows only.
        let referenced = Reply::spark(self.phases, kind == ExpertV2SourceKind::Prefill).reference();
        let mut reply_ref = if referenced {
            let reply_ref = self.reply_ref.as_mut().context("Ergo referenced phase without its staging")?;
            // SAFETY: `lane` is the unit's live stream on the Spark home.
            unsafe { reply_ref.route_ready(lane)? };
            Some(reply_ref)
        } else {
            None
        };
        // SAFETY: ids and weights are wave-private until the shared scheduler lands and
        // commits this unit; the FP8 wire is the wave's request plane; BF16 rows are
        // covered by the stream order above.
        let sent = unsafe {
            self.exchange.send(
                self.link
                    .as_mut()
                    .context("Ergo remote owner absent")?
                    .exchange()?,
                layer,
                kind,
                origins,
                [ids, weights, wire],
                // Decode requests stay staged, whatever their size.
                (!bf16_rows && kind == ExpertV2SourceKind::Prefill).then(|| &self.request_planes[wave]),
                lane,
            )
        }?;
        if let Some(reply_ref) = reply_ref.as_mut() {
            // SAFETY: `ids` is rewritten only by a later RouteQuant of this wave, ordered after
            // this unit's combine, which waits for the gather.
            unsafe { reply_ref.gather(sent.slot(), ids, live, layer)? };
        }
        Ok(sent)
    }

    fn enqueue_shared_and_combine_finish(
        &self,
        r: &Rank<'a>,
        layer: usize,
        wave: usize,
        rows: usize,
        shared: Buffer,
        routed_buf: Buffer,
    ) -> Result<()> {
        let hidden = r.p("hidden", wave)?;
        let residual = r.p("residual", wave)?;
        let moe = r.p("moe", wave)?;
        r.core.add_shared(
            &r.weights,
            layer,
            rows,
            shared,
            routed_buf,
            hidden,
            r.p("normed", wave)?,
            moe,
            r.raw(),
        )?;
        r.core.finish_branch(
            &r.weights,
            layer,
            Branch::Ffn,
            rows,
            moe,
            residual,
            hidden,
            r.raw(),
        )
    }

    fn land(&mut self, layer: usize, wave: usize, sent: Sent) -> Result<()> {
        // Read before this land's own sections clear it.
        let normed_ready = self.ffn_pre_norm.reusable(wave, layer);
        let (rows, live, kind) = {
            let w = self.work(wave)?;
            (w.rows, w.live_rows, w.kind)
        };
        let shared = if self.ranks.len() == 1 {
            let r = &self.ranks[0];
            self.segment(0, layer, wave, Section::SharedFfn, || {
                Self::enqueue_ffn_frontend(r, kind, layer, wave, rows, ProjectionId::SharedUp, normed_ready)?;
                r.core.project(
                    kind,
                    &r.weights,
                    layer,
                    ProjectionId::SharedDown,
                    rows,
                    r.p("shared_up", wave)?,
                    r.p("shared_out", wave)?,
                    r.raw(),
                )
            })?;
            r.p("shared_out", wave)?
        } else {
            for (i, r) in self.ranks.iter().enumerate() {
                self.segment(i, layer, wave, Section::SharedProduce, || {
                    Self::enqueue_ffn_frontend(r, kind, layer, wave, rows, ProjectionId::SharedUp,
                        normed_ready && i == self.spark)?;
                    r.core.project(
                        kind,
                        &r.weights,
                        layer,
                        ProjectionId::SharedDown,
                        rows,
                        r.p("shared_up", wave)?,
                        r.p("down_core", wave)?,
                        r.raw(),
                    )
                })?;
            }
            let (slot, parity) = self.next_ffn_slot()?;
            self.exchange_halves(layer, wave, ProjectionId::SharedDown, slot, Section::SharedFinish(parity == 1),
                |_, _| Ok(()))?
        };
        let r = &self.ranks[self.spark];
        let landed = self.exchange.land(
            self.link
                .as_mut()
                .context("Ergo remote owner absent")?
                .exchange()?,
            sent,
            r.raw(),
        )?;
        ensure!(landed.rows == live, "Ergo routed partial rows differ from live rows");
        let slot = landed.slot();
        let staging = if landed.reply.reference() {
            let reply_ref = self.reply_ref.as_ref().context("Ergo referenced reply without its staging")?;
            // SAFETY: the combine below runs on this lane.
            Some(unsafe { reply_ref.before_combine(r.raw(), slot)? })
        } else {
            None
        };
        let combine = if kind == ExpertV2SourceKind::Prefill {
            &self.prefill_combine
        } else {
            &self.decode_combine
        }
        .as_ref()
        .context("Ergo remote combine absent")?;
        let scale = r
            .weights
            .layers
            .get(layer)
            .context("Ergo routed layer outside mounted weights")?
            .operands
            .get("moe.expert_output_norm")
            .context("Ergo mounted routed layer missing expert output norm")?
            .buffer;
        let routed = r.p("routed_out", wave)?;
        let live_step = self.live_step();
        r.device().run(|| unsafe {
            combine.launch(
                &TpCombineBatch {
                    ranks: landed.ranks,
                    region_rows: live,
                    rows: live,
                    rank_regions: landed.rank_regions,
                    row_map: landed.row_map,
                    ids: r.p("route_ids", wave)?,
                    weights: r.p("route_weights", wave)?,
                    scale,
                    staging,
                    out: routed,
                },
                r.raw(),
            )?;
            if rows > live && !live_step {
                // Padded bucket rows got no Spark reply. Give them a fixed
                // zero routed output so the bucket-shaped graph replay reads
                // defined values; no live row reads a padded row. Live
                // sections never read past the live count, so they skip it.
                let row_bytes = self.cfg.hidden * 2;
                let tail = view(routed, live * row_bytes, (rows - live) * row_bytes)?;
                self.library.cuda_zero_bytes_async(tail, tail.bytes, r.raw())?;
            }
            Ok(())
        })?;
        if staging.is_some() {
            let lane = r.raw();
            let reply_ref = self.reply_ref.as_mut().context("Ergo referenced reply without its staging")?;
            // SAFETY: the referenced combine was enqueued on `lane` above.
            unsafe { reply_ref.after_combine(lane, slot)? };
        }
        self.exchange.consumed(
            self.link
                .as_mut()
                .context("Ergo remote owner absent")?
                .exchange()?,
            landed,
            r.raw(),
        )?;
        self.finish_moe(layer, wave, rows, shared)
    }

    fn local_moe(&mut self, layer: usize, wave: usize) -> Result<()> {
        ensure!(
            (1..=self.onboarded).contains(&layer),
            "Ergo local routed layer outside mounted arena"
        );
        let work = self.work(wave)?;
        let (rows, kind) = (work.rows, work.kind);
        if self.ranks.len() == 1 {
            let r = &self.ranks[0];
            let (rank_regions, row_map) = self.local_tables().local_tables(rows, 1, 0)?;
            let scale = r
                .weights
                .layers
                .get(layer)
                .context("Ergo routed layer outside mounted weights")?
                .operands
                .get("moe.expert_output_norm")
                .context("Ergo mounted routed layer missing expert output norm")?
                .buffer;
            let combine = self
                .local_combine
                .as_ref()
                .context("Ergo local combine absent")?;
            return self.segment(0, layer, wave, Section::LocalMoe, || {
                Self::enqueue_ffn_frontend(r, kind, layer, wave, rows, ProjectionId::SharedUp, false)?;
                r.core.project(
                    kind,
                    &r.weights,
                    layer,
                    ProjectionId::SharedDown,
                    rows,
                    r.p("shared_up", wave)?,
                    r.p("shared_out", wave)?,
                    r.raw(),
                )?;
                let normed = r.p("normed", wave)?;
                let ids = r.p("route_ids", wave)?;
                let weights = r.p("route_weights", wave)?;
                r.core.route(
                    &r.weights,
                    layer,
                    rows,
                    normed,
                    r.p("router_logits", wave)?,
                    ids,
                    weights,
                    r.raw(),
                )?;
                self.local[0].enqueue(layer, rows, normed, ids, r.raw())?;
                let routed = r.p("routed_out", wave)?;
                unsafe {
                    combine.launch(
                        &TpCombineBatch {
                            ranks: 1,
                            rows,
                            region_rows: rows,
                            rank_regions,
                            row_map,
                            ids,
                            weights,
                            scale,
                            staging: None,
                            out: routed,
                        },
                        r.raw(),
                    )?;
                }
                self.enqueue_shared_and_combine_finish(r, layer, wave, rows, r.p("shared_out", wave)?, routed)
            });
        }

        for (i, r) in self.ranks.iter().enumerate() {
            self.segment(i, layer, wave, Section::SharedProduce, || {
                Self::enqueue_ffn_frontend(r, kind, layer, wave, rows, ProjectionId::SharedUp, false)?;
                r.core.project(
                    kind,
                    &r.weights,
                    layer,
                    ProjectionId::SharedDown,
                    rows,
                    r.p("shared_up", wave)?,
                    r.p("down_core", wave)?,
                    r.raw(),
                )
            })?;
        }
        let (ffn_slot, ffn_parity) = self.next_ffn_slot()?;
        let pushed = self.push_live(wave)?;
        let nbytes = super::live_rows::push_bytes(pushed, rows, self.cfg.hidden * 4);
        let peer = self.peer.as_ref().context("Ergo pair owner missing")?;
        for (i, r) in self.ranks.iter().enumerate() {
            peer.push(i, ffn_slot, r.p("down_core", wave)?.ptr, nbytes)?;
        }
        for (i, r) in self.ranks.iter().enumerate() {
            peer.wait(i, ffn_slot)?;
            let own = r.p("down_core", wave)?;
            let remote = peer.recv_buffer(i, ffn_slot)?;
            let (a, b) = if i == 0 { (own, remote) } else { (remote, own) };
            let reduce_ffn = || {
                r.core.reduce(
                    &r.weights,
                    layer,
                    ProjectionId::SharedDown,
                    rows,
                    a,
                    b,
                    r.p("down_reduced", wave)?,
                    r.p("hidden", wave)?,
                    r.p("shared_out", wave)?,
                    r.raw(),
                )
            };
            if i == 0 {
                self.segment(0, layer, wave, Section::SharedFinishAndRoute(ffn_parity == 1), || {
                    reduce_ffn()?;
                    r.core.route(
                        &r.weights,
                        layer,
                        rows,
                        r.p("normed", wave)?,
                        r.p("router_logits", wave)?,
                        r.p("route_ids", wave)?,
                        r.p("route_weights", wave)?,
                        r.raw(),
                    )
                })?;
            } else {
                self.segment(1, layer, wave, Section::SharedFinish(ffn_parity == 1), reduce_ffn)?;
            }
        }
        let r_parity = (self.route_ordinal % 2) as usize;
        let r_slot = channel_slot_base(Channel::RouteIds) + r_parity;
        self.route_ordinal = self
            .route_ordinal
            .checked_add(1)
            .context("Ergo route ordinal overflow")?;
        peer.push(
            0,
            r_slot,
            self.ranks[0].p("route_ids", wave)?.ptr,
            super::live_rows::push_bytes(pushed, rows, self.cfg.topk * 4),
        )?;
        peer.wait(1, r_slot)?;

        for (i, rank) in self.ranks.iter().enumerate() {
            let (ids, slot_parity) = if i == 0 {
                (rank.p("route_ids", wave)?, false)
            } else {
                (peer.recv_buffer(1, r_slot)?, r_parity == 1)
            };
            self.segment(i, layer, wave, Section::LocalExperts(slot_parity), || {
                self.local[i].enqueue(layer, rows, rank.p("normed", wave)?, ids, rank.raw())
            })?;
        }
        let p_parity = (self.partial_ordinal % 2) as usize;
        let p_slot = channel_slot_base(Channel::Partials) + p_parity;
        self.partial_ordinal = self
            .partial_ordinal
            .checked_add(1)
            .context("Ergo partial ordinal overflow")?;
        peer.push(
            1,
            p_slot,
            self.local[1].output().ptr,
            super::live_rows::push_bytes(pushed, rows, self.cfg.topk * self.cfg.hidden * 2),
        )?;
        peer.wait(0, p_slot)?;

        let r0 = &self.ranks[0];
        let (rank_regions, row_map) = self.local_tables().local_tables(rows, 2, p_parity)?;
        let scale = r0
            .weights
            .layers
            .get(layer)
            .context("Ergo routed layer outside mounted weights")?
            .operands
            .get("moe.expert_output_norm")
            .context("Ergo mounted routed layer missing expert output norm")?
            .buffer;
        let combine = self
            .local_combine
            .as_ref()
            .context("Ergo local combine absent")?;
        let routed = r0.p("routed_out", wave)?;
        self.segment(0, layer, wave, Section::LocalCombineFinish(p_parity == 1), || {
            unsafe {
                combine.launch(
                    &TpCombineBatch {
                        ranks: 2,
                        rows,
                        region_rows: rows,
                        rank_regions,
                        row_map,
                        ids: r0.p("route_ids", wave)?,
                        weights: r0.p("route_weights", wave)?,
                        scale,
                        staging: None,
                        out: routed,
                    },
                    r0.raw(),
                )?;
            }
            self.enqueue_shared_and_combine_finish(r0, layer, wave, rows, r0.p("shared_out", wave)?, routed)
        })?;

        let ro_parity = (self.routed_ordinal % 2) as usize;
        let ro_slot = channel_slot_base(Channel::RoutedOut) + ro_parity;
        self.routed_ordinal = self
            .routed_ordinal
            .checked_add(1)
            .context("Ergo routed output ordinal overflow")?;
        peer.push(0, ro_slot, routed.ptr, super::live_rows::push_bytes(pushed, rows, self.cfg.hidden * 2))?;
        peer.wait(1, ro_slot)?;
        let r1 = &self.ranks[1];
        let remote_routed = peer.recv_buffer(1, ro_slot)?;
        self.segment(1, layer, wave, Section::Residual(ro_parity == 1), || {
            self.enqueue_shared_and_combine_finish(r1, layer, wave, rows, r1.p("shared_out", wave)?, remote_routed)
        })
    }

    /// `shared` is the Spark home's shared-expert output; the other rank's is its own plane.
    fn finish_moe(&mut self, layer: usize, wave: usize, rows: usize, shared: Buffer) -> Result<()> {
        if self.ranks.len() == 1 {
            let r = &self.ranks[0];
            return self.segment(0, layer, wave, Section::Residual(false), || {
                self.enqueue_shared_and_combine_finish(
                    r,
                    layer,
                    wave,
                    rows,
                    shared,
                    r.p("routed_out", wave)?,
                )
            });
        }
        let ro_parity = (self.routed_ordinal % 2) as usize;
        let ro_slot = channel_slot_base(Channel::RoutedOut) + ro_parity;
        self.routed_ordinal = self
            .routed_ordinal
            .checked_add(1)
            .context("Ergo routed output ordinal overflow")?;
        // The Spark home combined `routed_out`; the other rank receives it.
        let (home, other) = (self.spark, 1 - self.spark);
        let peer = self.peer.as_ref().context("Ergo pair owner missing")?;
        peer.push(
            home,
            ro_slot,
            self.ranks[home].p("routed_out", wave)?.ptr,
            super::live_rows::push_bytes(self.push_live(wave)?, rows, self.cfg.hidden * 2),
        )?;
        peer.wait(other, ro_slot)?;
        for (i, r) in self.ranks.iter().enumerate() {
            let (sum, routed) = if i == home {
                (shared, r.p("routed_out", wave)?)
            } else {
                (r.p("shared_out", wave)?, peer.recv_buffer(other, ro_slot)?)
            };
            self.segment(
                i,
                layer,
                wave,
                Section::Residual(i == other && ro_parity == 1),
                || self.enqueue_shared_and_combine_finish(r, layer, wave, rows, sum, routed),
            )?;
        }
        Ok(())
    }

    fn logits(&self, wave: usize, range: Range<usize>, exec_rows: Option<usize>) -> Result<DeviceLogits> {
        // A bucketed live step keeps the head outside its graphs at the exact
        // live rows (`live_rows::TAIL_CAPTURE_POLICY`).
        let tail_outside = self.live_step() && !super::live_rows::TAIL_CAPTURE_POLICY.captures_in_bucketed_graph();
        let exec_rows = exec_rows.filter(|_| !tail_outside);
        let work = self.work(wave)?;
        ensure!(
            !range.is_empty()
                && range.end <= work.live_rows
                && range.len() <= self.shape.decode_rows,
            "Ergo head batch extent"
        );
        let compute_rows = exec_rows.unwrap_or(range.len());
        ensure!(
            compute_rows >= range.len() && compute_rows <= self.shape.decode_rows,
            "Ergo head bucket extent"
        );
        if exec_rows.is_some() {
            ensure!(range.start == 0, "Ergo bucketed head requires origin slice");
        }
        let r = self.ranks.last().context("Ergo head rank")?;
        let residual = view(
            r.p("residual", wave)?,
            range.start * self.cfg.hidden * 4,
            compute_rows * self.cfg.hidden * 4,
        )?;
        let norm = r.p("normed", wave)?;
        let out = view(
            self.head.buffer,
            0,
            compute_rows * self.cfg.vocab_size * 4,
        )?;
        let head = || {
            r.core
                .final_norm(&r.weights, compute_rows, residual, norm, r.raw())?;
            r.core.project(
                ExpertV2SourceKind::Decode,
                &r.weights,
                0,
                ProjectionId::Head,
                compute_rows,
                norm,
                out,
                r.raw(),
            )
        };
        if tail_outside {
            // Eager on the head rank's device, no live pointer: exact programs.
            self.ffn_pre_norm.section(|| r.device().run(head))?;
        } else {
            self.segment(self.ranks.len() - 1, self.cfg.layers, wave, Section::Head, head)?;
        }
        Ok(DeviceLogits {
            ptr: out.ptr,
            rows: range.len(),
            vocab: self.cfg.vocab_size,
            stride: self.cfg.vocab_size,
            stream: r.raw(),
            greedy: None,
        })
    }
}

impl<'a> Execution<'a> for Mounted<'_, 'a> {
    type Ticket = Sent;
    fn library(&self) -> &'a NativeLibrary {
        self.library
    }
    fn require_live(&self) -> Result<()> {
        ensure!(self.terminal == Terminal::Live, "Ergo engine retired");
        if let Some(peer) = &self.peer {
            peer.require_live()?
        }
        if self.link.is_some() {
            crate::shared::spark_waves::healthy()?;
        }
        Ok(())
    }
    fn shutdown(&mut self) -> Result<()> {
        if let Some(done) = self.terminal.retire() {
            return done;
        }
        let result = self.terminal_teardown();
        self.terminal.finish(result)
    }
    fn cancel(&mut self, _: &Placement) -> Result<()> {
        if self.graph_active {
            if let Some(graphs) = &mut self.graphs {
                graphs.abandon();
            }
            self.graph_active = false;
        }
        for work in &mut self.works {
            work.take();
        }
        self.drain_ranks()
    }
    fn verify_bucket_rows(&self, rows: usize) -> usize {
        self.graphs
            .as_ref()
            .map_or(rows, |graphs| graphs.bucket_rows(rows))
    }
    fn verify_explore_bucket(&self, rows: usize) -> Option<usize> {
        self.graphs
            .as_ref()
            .filter(|graphs| graphs.attached())
            .map(|graphs| graphs.bucket_rows(rows))
    }
    fn coverage(&self) -> Option<Rc<crate::shared::decode_graph::census::LaunchCoverage>> {
        self.graphs.as_ref().map(JoinedGraphs::coverage)
    }
    fn selector_ready(&mut self, selector: &mut TokenSelector<'a>) -> Result<()> {
        super::ready::selector_ready(
            selector,
            &self
                .ranks
                .iter()
                .map(|r| r.stream.device.id)
                .collect::<Vec<_>>(),
            &self.selector_owners,
        )
    }
    fn route(&self, layer: usize) -> FfnRoute {
        if layer <= self.onboarded {
            FfnRoute::Local
        } else {
            FfnRoute::Spark
        }
    }
    fn begin_prefill_unit(&mut self, unit: &Unit, p: &Placement, tokens: &[u32], end: usize) -> Result<()> {
        let s = Sequence {
            call_end: Some(end),
            slot: p.slot,
            start: p.len + unit.rows.start,
            rows: tokens.len(),
            pages: &p.pages,
        };
        self.begin(
            unit.slot,
            unit.slot,
            &[s],
            tokens,
            None,
            ExpertV2SourceKind::Prefill,
            true,
        )
    }
    fn attention(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        self.attn(layer, unit.slot)
    }
    fn local_ffn(&mut self, layer: usize, unit: &Unit) -> Result<()> {
        if layer == 0 {
            self.dense(layer, unit.slot)
        } else {
            self.local_moe(layer, unit.slot)
        }
    }
    fn send_experts(&mut self, layer: usize, unit: &Unit) -> Result<Sent> {
        self.send(layer, unit.slot)
    }
    fn land_experts(&mut self, layer: usize, unit: &Unit, ticket: Sent) -> Result<()> {
        self.land(layer, unit.slot, ticket)
    }
    fn end_unit(&mut self, _: &Unit) -> Result<()> {
        Ok(())
    }
    fn head(&mut self, unit: &Unit, rows: Range<usize>) -> Result<DeviceLogits> {
        self.logits(unit.slot, rows, None)
    }
    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        ensure!(
            self.works[unit.slot].take().is_some(),
            "Ergo unit already retired"
        );
        Ok(())
    }
    fn packed_limits(&self) -> Limits {
        Limits {
            rows: self.shape.unit_rows,
            chunk_rows: self.shape.unit_rows,
            max_context: self.shape.context,
            taps: None,
        }
    }
    fn prefill_packed(
        &mut self,
        sequences: &mut [PrefillSeq<'_, Placement, DraftState>],
        on_logits: &mut dyn FnMut(usize, DeviceLogits) -> MemberOutcome,
    ) -> Result<Vec<Result<()>>> {
        ensure!(
            !self.graph_active,
            "Ergo packed prefill during active graph cycle"
        );
        ensure!(
            !sequences.is_empty()
                && sequences.len() <= self.shape.slots
                && sequences.len() <= self.step.decode_rows,
            "Ergo packed prefill sequence count outside admitted slots"
        );
        let chunks: Vec<_> = sequences
            .iter()
            .map(|s| (s.start, s.tokens.len()))
            .collect();
        let segments = prefill_packing::plan(&chunks, &self.packed_limits())?;
        let total_rows = segments.last().context("empty Ergo packed unit")?.end_row();
        let needs_head: Vec<bool> = sequences.iter().map(|s| s.next.is_none()).collect();
        let new_lens: Vec<usize> = sequences.iter().map(|s| s.start + s.tokens.len()).collect();
        let mut tokens = Vec::with_capacity(total_rows);
        for s in sequences.iter() {
            tokens.extend_from_slice(s.tokens);
        }
        let begin = {
            let metadata_seqs: Vec<_> = sequences
                .iter()
                .map(|s| Sequence {
                    call_end: None,
                    slot: s.placement.slot,
                    start: s.start,
                    rows: s.tokens.len(),
                    pages: &s.placement.pages,
                })
                .collect();
            self.begin(
                0,
                0,
                &metadata_seqs,
                &tokens,
                None,
                ExpertV2SourceKind::Prefill,
                true,
            )
        };
        if let Err(error) = begin {
            // No stream drain here: a queued Spark/peer wait may never be
            // released. The submission guard runs `shutdown`, which releases
            // the wait words before it drains.
            self.works[0].take();
            return Err(error);
        }
        let result = (|| -> Result<Vec<Result<()>>> {
            for layer in 0..self.cfg.layers {
                self.attn(layer, 0)?;
                if layer == 0 {
                    self.dense(layer, 0)?;
                } else if layer <= self.onboarded {
                    self.local_moe(layer, 0)?;
                } else {
                    let t = self.send(layer, 0)?;
                    self.land(layer, 0, t)?;
                }
            }
            let outcomes = prefill_packing::finish_members_selected(
                segments.len(),
                |i| needs_head[i],
                |i| {
                    let last = segments[i].end_row() - 1;
                    self.logits(0, last..last + 1, None)
                },
                on_logits,
            )?;
            ensure!(
                self.works[0].take().is_some(),
                "Ergo packed prefill work retired unexpectedly"
            );
            self.complete()?;
            Ok(outcomes)
        })();
        if result.is_ok() {
            for (s, &len) in sequences.iter_mut().zip(&new_lens) {
                s.placement.len = len;
            }
        } else {
            // Terminal: `shutdown` releases wait words, then drains.
            self.works[0].take();
        }
        result
    }
    fn verify(
        &mut self,
        sequences: &[(&mut Placement, &[u32])],
        mode: VerifyMode,
    ) -> Result<DeviceLogits> {
        let metadata: Vec<_> = sequences
            .iter()
            .map(|(p, t)| Sequence {
                call_end: None,
                slot: p.slot,
                start: p.len,
                rows: t.len(),
                pages: &p.pages,
            })
            .collect();
        let tokens: Vec<_> = sequences
            .iter()
            .flat_map(|(_, t)| t.iter().copied())
            .collect();
        let actual_rows = tokens.len();
        ensure!(
            !self.graph_active,
            "Ergo previous graph cycle not completed"
        );
        ensure!(self.bms.is_none() || mode != VerifyMode::Verify,
            "Ergo BMS speculative verify cannot commit staged rows");
        self.graph_active = self.graphs.is_some() && !mode.eager();
        let phase = match mode {
            VerifyMode::Decode => "decode",
            VerifyMode::Verify => "verify",
            VerifyMode::Score => "score",
        };
        let coverage = self.graphs.as_ref().map(JoinedGraphs::coverage);
        let _coverage_step = coverage
            .as_deref()
            .map(|g| g.step(phase, sequences.len(), actual_rows));
        let bucket = if self.graph_active {
            let graphs = self.graphs.as_mut().context("Ergo graph owner absent")?;
            let cycle = match mode {
                VerifyMode::Verify => crate::shared::decode_graph::device::Cycle::Verify,
                VerifyMode::Decode | VerifyMode::Score => {
                    crate::shared::decode_graph::device::Cycle::Decode
                }
            };
            let bucket = graphs.bucket_rows(actual_rows);
            graphs.begin_reserve_census_step(phase, sequences.len(), actual_rows)?;
            // SAFETY: the joined rank streams and banks are live and exclusive.
            unsafe {
                graphs.begin(cycle)?;
            }
            Some(bucket)
        } else {
            None
        };
        let result = (|| -> Result<DeviceLogits> {
            self.begin(
                0,
                self.step.decode_bank(),
                &metadata,
                &tokens,
                bucket,
                mode.source_kind(),
                false,
            )?;
            for layer in 0..self.cfg.layers {
                self.attn(layer, 0)?;
                if layer == 0 {
                    self.dense(layer, 0)?;
                } else if layer <= self.onboarded {
                    self.local_moe(layer, 0)?;
                } else {
                    let t = self.send(layer, 0)?;
                    self.land(layer, 0, t)?;
                }
            }
            let head = self.logits(0, 0..actual_rows, bucket)?;
            let work = self.works[0].take().context("Ergo decode work already retired")?;
            if let Some(bms) = &self.bms {
                let rank = &self.ranks[0];
                let step = work.bms_step.context("Ergo decode BMS metadata absent")?;
                // Only eager, non-speculative steps reach this site. A failed
                // layer/head skips every seal. Any error here is terminal via
                // Adapter::submit, before the scheduler advances any length.
                // SAFETY: all producers and the head were issued on this
                // rank stream. Mounted owns the planes through teardown.
                rank.device().run(|| unsafe { bms.commit(step, rank.raw()) })?;
            }
            Ok(head)
        })();
        if result.is_err() {
            if self.graph_active {
                if let Some(graphs) = &mut self.graphs {
                    graphs.abandon();
                }
                self.graph_active = false;
            }
            // Terminal: `shutdown` releases wait words, then drains.
            self.works[0].take();
        }
        result
    }
    fn accept(&mut self, verified: &[Verified<'_, Placement, DraftState, ()>]) -> Result<()> {
        // No data copy at acceptance: appended speculative rows occupy the
        // reserved per-sequence 64-row SWA ring tail and remain invisible past logical len.
        let step = cuteafd_loader_ergo::families::ergo::cache::SWA_RING_STEP as usize;
        ensure!(
            verified.iter().all(|v| v.rows.len() <= step),
            "Ergo accept exceeds reserved rollback tail"
        );
        Ok(())
    }
    fn draft_taps(&self, plane: TapPlane) -> Result<Vec<crate::shared::speculation::target::HiddenTap>> {
        self.draft.as_ref().context("Ergo serves no drafter")?.taps.taps(plane)
    }
    /// TP1: upload, embed and cast on the one rank stream, which is the
    /// drafter's. TP2: gather on rank 0, then a peer copy on the head rank's
    /// (drafter) stream ordered by a producer event; the next gather waits on
    /// the consumer event recorded after that copy.
    fn draft_input(&self, ids: &[u32], dst: Buffer, stream: *mut c_void) -> Result<()> {
        let draft = self.draft.as_ref().context("Ergo serves no drafter")?;
        let home = self.ranks.last().context("Ergo head rank")?;
        ensure!(stream == home.raw(), "Ergo draft input lands on the head rank stream");
        let (rows, hidden) = (ids.len(), self.cfg.hidden);
        let input = &draft.input;
        ensure!(
            rows > 0
                && rows * 4 <= input.ids.buffer.bytes
                && rows * hidden * 4 <= input.rows.buffer.bytes
                && dst.bytes >= rows * hidden * 2
                && dst.device_id == home.device().id
                && ids.iter().all(|&t| (t as usize) < self.cfg.vocab_size),
            "Ergo draft input extent, device or token ID"
        );
        let bytes: Vec<_> = ids.iter().flat_map(|t| t.to_ne_bytes()).collect();
        let f32 = view(input.rows.buffer, 0, rows * hidden * 4)?;
        let r = &self.ranks[0];
        r.device().run(|| {
            // SAFETY: rank-0 owners retained by the mount; the consumer event
            // (unrecorded before the first draft) orders reuse after the last copy.
            unsafe {
                if let Some(peer) = &input.peer {
                    self.library.cuda_stream_wait_event(r.raw(), peer.consumed.raw)?;
                }
                self.library.copy_h2d_reserved(input.ids.buffer, &bytes, r.raw())?;
            }
            r.core.embed(&r.weights, rows, input.ids.buffer, f32, r.raw())?;
            let target = input.peer.as_ref().map_or(dst, |peer| peer.bf16.buffer);
            // SAFETY: as above; `dst` is the drafter's retained input workspace.
            unsafe {
                self.library.cuda_f32_to_bf16_async(f32, view(target, 0, rows * hidden * 2)?, rows * hidden, r.raw())?;
                if let Some(peer) = &input.peer {
                    self.library.cuda_event_record(peer.produced.raw, r.raw())?;
                }
            }
            Ok(())
        })?;
        if let Some(peer) = &input.peer {
            home.device().run(|| unsafe {
                // SAFETY: both owners are retained; the copy is ordered after
                // the rank-0 gather and before the drafter reads `dst`.
                self.library.cuda_stream_wait_event(home.raw(), peer.produced.raw)?;
                self.library.copy_peer_async(view(dst, 0, rows * hidden * 2)?,
                    view(peer.bf16.buffer, 0, rows * hidden * 2)?, rows * hidden * 2, home.raw())?;
                self.library.cuda_event_record(peer.consumed.raw, home.raw())
            })?;
        }
        Ok(())
    }
    /// Ergo's own vocabulary head (BF16, FP8 or trellis) over the draft rows,
    /// in spans of at most the admitted head rows (≤ 128).
    fn draft_head(&self, hidden: *const c_void, logits: *mut f32, rows: usize, stream: *mut c_void) -> Result<()> {
        let r = self.ranks.last().context("Ergo head rank")?;
        ensure!(stream == r.raw(), "Ergo draft head runs on the head rank stream");
        let (width, vocab) = (self.cfg.hidden, self.cfg.vocab_size);
        let span = self.shape.decode_rows.min(cuteafd_loader_ergo::families::ergo::lane::MAX_DECODE_ROWS);
        let device_id = r.device().id;
        for first in (0..rows).step_by(span) {
            let count = (rows - first).min(span);
            let x = Buffer {
                ptr: hidden.cast::<u8>().wrapping_add(first * width * 2).cast_mut().cast(),
                bytes: count * width * 2,
                device_id,
                ..Default::default()
            };
            let out = Buffer {
                ptr: logits.wrapping_add(first * vocab).cast(),
                bytes: count * vocab * 4,
                device_id,
                ..Default::default()
            };
            r.core.project(ExpertV2SourceKind::Decode, &r.weights, 0, ProjectionId::Head, count, x, out, r.raw())?;
        }
        Ok(())
    }
    fn complete(&mut self) -> Result<()> {
        ensure!(
            self.works.iter().all(Option::is_none),
            "Ergo completion with live units"
        );
        if self.graph_active {
            let (first_touch, census) = {
                let graphs = self.graphs.as_mut().context("Ergo graph owner absent")?;
                let first_touch = graphs.first_touch_pending();
                // SAFETY: all accepted rank operations have been submitted;
                // the final graph event reports one joined outer cycle.
                unsafe {
                    graphs.complete()?;
                }
                self.graph_active = false;
                let census = graphs.reserve_census_active() ||
                    (crate::shared::decode_graph::census::enabled() && graphs.needs_boundary());
                (first_touch, census)
            };
            if first_touch || census {
                let started = std::time::Instant::now();
                self.drain_ranks()?;
                let waited = started.elapsed();
                let graphs = self.graphs.as_mut().context("Ergo graph owner absent")?;
                graphs.record_drain(waited);
                graphs.poll()?;
                graphs.observed();
                graphs.complete_reserve_census_step()?;
            }
        }
        Ok(())
    }
}
/// Scratch slot rows and page ranges for one prewarm bucket: rows fill slots
/// up to the per-step rollback limit, each slot on its own fresh pages.
fn scratch_layout(rows: usize, per_slot: usize, page_rows: usize) -> Vec<(usize, Range<usize>)> {
    let mut next = 0;
    (0..rows.div_ceil(per_slot))
        .map(|slot| {
            let n = per_slot.min(rows - slot * per_slot);
            let pages = next..next + n.div_ceil(page_rows);
            next = pages.end;
            (n, pages)
        })
        .collect()
}

/// Terminal lifecycle. Retirement (shutdown begun) is separate from a
/// completed drain: a failed teardown stays failed, so a later `shutdown` or
/// the owner's `Drop` reports it and takes the fatal fail-safe path instead
/// of a false `Ok` that would release storage still in use.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Terminal {
    Live,
    Retiring,
    Drained,
    Failed(String),
}
impl Terminal {
    /// Begin retirement. `Some` carries the outcome of an earlier teardown.
    fn retire(&mut self) -> Option<Result<()>> {
        match self {
            Self::Live => {
                *self = Self::Retiring;
                None
            }
            Self::Drained => Some(Ok(())),
            // Interrupted (unwound) or failed teardown: never report success.
            Self::Retiring => Some(Err(anyhow::anyhow!("Ergo terminal teardown did not complete"))),
            Self::Failed(error) => Some(Err(anyhow::anyhow!("Ergo terminal teardown failed: {error}"))),
        }
    }
    fn finish(&mut self, result: Result<()>) -> Result<()> {
        *self = match &result {
            Ok(()) => Self::Drained,
            Err(error) => Self::Failed(format!("{error:#}")),
        };
        result
    }
}

/// One step of a TP2 exchange of FP32 halves, on one rank's stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExchangeStep {
    /// Copy this rank's FP32 half into the other rank's receive slot.
    PushHalf,
    /// Hold this rank's stream until the other rank's push into the slot has landed.
    Wait,
    /// Add both halves, narrow once to BF16 and finish on the sum.
    Sum,
    /// Copy the BF16 sum into the other rank's receive slot.
    PushSum,
    /// Finish on the received BF16 sum.
    TakeSum,
}
impl ExchangeStep {
    /// Bytes per row a push copies.
    fn row_bytes(self, hidden: usize) -> usize {
        match self {
            Self::PushHalf => hidden * 4,
            Self::PushSum => hidden * 2,
            Self::Wait | Self::Sum | Self::TakeSum => 0,
        }
    }
}

/// The Spark home whose halves add on the other rank: prefill waves of Spark layers (#833).
/// Spark replies land in the home's memory meanwhile, and a copy of the other rank's FP32 half
/// into it takes enough of its PCIe link to make the network port pause.
fn sum_off_home(kind: ExpertV2SourceKind, route: FfnRoute, home: usize) -> Option<usize> {
    (kind == ExpertV2SourceKind::Prefill && route == FfnRoute::Spark).then_some(home)
}

/// Both ranks' steps in queue order. `None`: each rank sends its half and adds both.
/// `Some(home)`: only the other rank adds, and returns the BF16 sum, half the bytes of its half.
/// A rank's copy, the kernels before it and those after it share that rank's stream, so a plane
/// is final when its copy starts and is not rewritten before the copy ends. Each rank waits once
/// per exchange, so a receive slot is read before its next push, two exchanges later.
fn exchange_steps(sum_off_home: Option<usize>) -> [(usize, ExchangeStep); 6] {
    use ExchangeStep::{PushHalf, PushSum, Sum, TakeSum, Wait};
    match sum_off_home {
        None => [(0, PushHalf), (1, PushHalf), (0, Wait), (0, Sum), (1, Wait), (1, Sum)],
        Some(home) => {
            let other = 1 - home;
            [(home, PushHalf), (other, Wait), (other, Sum), (other, PushSum), (home, Wait), (home, TakeSum)]
        }
    }
}

/// Scratch sequences that pad to `bucket`: live rows fill up to `slots`
/// sequences of at most `per_slot` rows each and the step pads the rest.
/// `None` when no admitted live row count reaches this bucket.
fn prewarm_scratch(
    bucket: usize,
    buckets: &[usize],
    per_slot: usize,
    slots: usize,
    page_rows: usize,
) -> Option<Vec<(usize, Range<usize>)>> {
    let live = bucket.min(per_slot.checked_mul(slots)?);
    (live > 0 && super::graphs::bucket_rows(live, buckets) == bucket)
        .then(|| scratch_layout(live, per_slot, page_rows))
}

impl Drop for Mounted<'_, '_> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.shutdown(), "Ergo mounted owner drop");
    }
}

#[cfg(test)]
mod tests {
    use super::{ExchangeStep, exchange_steps, sum_off_home};
    use crate::shared::prefill_pipeline::FfnRoute;
    use cuteafd_transport::ExpertV2SourceKind;

    #[test]
    fn bms_attention_orders_packed_seals_and_decode_commits() -> anyhow::Result<()> {
        use super::*;
        use cuteafd_core::GqaRowServingLayout::{I4m, I8, I8I4m};
        use cuteafd_loader_ergo::families::ergo::{cache::ErgoCacheLayout, lane::LanePlanes};
        let fixture = cuteafd_ffi::native_library_lifetime_fixture::Fixture::build_for_tests()?;
        let library = fixture.load()?;
        fixture.immediate_copies(&library)?;
        fixture.configure_device_flags(&library, 0)?;
        let mut entries: Vec<serde_json::Value> = serde_json::from_str(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/ergo_bms_post_sm120.json"))?;
        entries.extend(serde_json::from_str::<Vec<serde_json::Value>>(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/ergo_bms_reader_sm120.json"))?);
        entries.extend(serde_json::from_str::<Vec<serde_json::Value>>(include_str!(
            "../../../../cuteafd-ffi/tests/fixtures/ergo_bms_seal_sm120.json"))?);
        fixture.register_programs(&library, &entries)?;
        fixture.accept_program_launches(&library)?;
        let programs = library.programs()?.with_manifest_value(serde_json::json!({"programs":entries}))?;
        let device = Device { library: &library, id: 0 };
        let stream = Stream::new(device)?;
        let mut cfg = ErgoConfig::from_hf(&cuteafd_loader_placement::plan::testing::ergo_config())?;
        cfg.layers = 8;
        cfg.attention.truncate(cfg.layers);
        let layer = cfg.attention.iter().rposition(|a| *a == ErgoAttention::Full).unwrap();
        let lane = LaneStorage::allocate(device, LanePlanes::new(&cfg, 1, 128)?)?;
        for full in [I4m, I8I4m] {
            let layout = ErgoCacheLayout::for_bms_writer(&cfg, full, I8, 2, 64)?;
            let cache = RankCache::allocate(device, &cfg, &layout, 2, 4)?;
            let tables = cuteafd_loader_ergo::placement::families::ergo::step_tables(128, 64, 256, 1, &layout)?;
            let storage = StepStorage::allocate(device, tables, stream.raw)?;
            let kernels = BmsAttention::load(device, &programs, cache.bms_layout(tables.staging, 4)?.unwrap(), &cache)?;
            let a = Sequence { slot: 1, start: 0, rows: 2, pages: &[3], call_end: None };
            let b = Sequence { slot: 0, rows: 1, pages: &[1], ..a };
            let build = |seqs: &[Sequence<'_>], prefill| {
                Metadata::build(&tables, seqs, cache.layout_ring_rows(), 2, 4, 256, prefill)
            };
            for invalid in [
                build(&[Sequence { rows: 65, pages: &[3, 2], ..a }], true)?,
                build(&[a, Sequence { pages: a.pages, ..b }], true)?,
                build(&[Sequence { start: 64, pages: &[0, 3], ..a }], true)?,
            ] {
                assert!(storage.upload(0, &invalid, stream.raw).is_err());
            }
            let decode = tables.decode_bank();
            for invalid in [
                build(&[Sequence { start: 64, pages: &[0, 3], ..a }], false)?,
                build(&[a, Sequence { start: 63, pages: a.pages, ..b }], false)?,
            ] {
                assert!(storage.upload(decode, &invalid, stream.raw).is_err());
            }
            // A resumed member finishes from staging. The second member
            // seals its interior page from launch rows starting at row one.
            let interior = Sequence { rows: 64, call_end: Some(65), ..b };
            let final_page = Sequence { start: 63, rows: 1, ..a };
            let full_layers: Vec<_> = cfg.attention.iter().enumerate()
                .filter_map(|(i, a)| (*a == ErgoAttention::Full).then_some(i)).collect();
            assert!(full_layers.len() >= 2);
            for (members, pairs) in [
                ([final_page, b], vec![1i32, 3]),
                ([Sequence { start: 62, ..a }, Sequence { start: 63, ..b }], vec![1, 0, 3, 1]),
            ] {
                let metadata = build(&members, false)?;
                let step = storage.upload(decode, &metadata, stream.raw)?.unwrap();
                let list = storage.plane(decode, "commit_seals")?;
                let mut data = vec![0u8; pairs.len() * 4];
                stream.copy_d2h(&mut data, view(list, 0, pairs.len() * 4)?)?;
                let count = pairs.len() / 2;
                assert_eq!(data, pairs.into_iter().flat_map(i32::to_le_bytes).collect::<Vec<_>>());
                fixture.record_program_launches(&library)?;
                for &layer in &full_layers {
                    let post = cuteafd_ffi::ergo::QkvPostBatch {
                        rows: metadata.rows(), qkv: lane.plane("qkv", 0)?,
                        q_weight: lane.plane("hidden", 0)?, k_weight: lane.plane("residual", 0)?,
                        cos: lane.plane("hidden", 0)?, sin: lane.plane("residual", 0)?,
                        query: lane.plane("q", 0)?, positions: Buffer::default(),
                        slots: Buffer::default(), cache: Buffer::default(),
                    };
                    let writer = cache.bms_post_batch(layer, post, &step, lane.plane("normed", 0)?)?;
                    // SAFETY: the fixture retains the mounted allocations through drain.
                    unsafe { kernels.launch(&writer, &step, lane.plane("attention", 0)?, stream.raw)? };
                }
                let n = full_layers.len();
                assert_eq!(fixture.program_launches(&library)?.len(), 2 * n);
                // SAFETY: all writers and readers succeeded on this rank stream.
                unsafe { kernels.commit(step, stream.raw)? };
                let launches = fixture.program_launches(&library)?;
                assert_eq!(launches.len(), 3 * n);
                let index = u32::from(full == I8I4m);
                for i in 0..n {
                    let post = &launches[2 * i];
                    let seal = &launches[2 * n + i];
                    assert_eq!((post.index, launches[2 * i + 1].index, seal.index), (index, 2 + index, 4 + index * 2));
                    assert_eq!(seal.ptrs, [post.ptrs[9], post.ptrs[8], list.ptr as usize, list.ptr as usize + count * 4]);
                    assert_eq!(seal.scalars, [post.scalars[1], 4, count as u64]);
                }
                stream.drain()?;
            }
            for (prefill, members, order) in [
                (true, [a, b], vec![0, 2]),
                (false, [a, b], vec![0, 2]),
                (true, [final_page, interior], vec![0, 5, 2, 4]),
                (true, [Sequence { call_end: Some(96), ..final_page }, interior], vec![0, 4, 5, 2]),
            ] {
                let bank = if prefill { 0 } else { tables.decode_bank() };
                let metadata = build(&members, prefill)?;
                let step = storage.upload(bank, &metadata, stream.raw)?.unwrap();
                let rows = metadata.rows() as u64;
                assert!(step.commit.is_none());
                if step.seals.is_none() {
                    let mut data = [0u8; 48];
                    stream.copy_d2h(&mut data, view(step.page_table, 0, 48)?)?;
                    assert_eq!(data, [3i32,-1,-1,-1,3,-1,-1,-1,1,-1,-1,-1]
                        .into_iter().flat_map(i32::to_ne_bytes).collect::<Vec<_>>().as_slice());
                } else {
                    let mut data = [0u8; 16];
                    stream.copy_d2h(&mut data, view(storage.plane(bank, "prefill_seals")?, 0, 16)?)?;
                    let pairs = if order[1] == 5 { [1i32, 1, 1, 3] } else { [1, 3, 1, 1] };
                    assert_eq!(data, pairs.into_iter().flat_map(i32::to_le_bytes).collect::<Vec<_>>().as_slice());
                }
                let post = cuteafd_ffi::ergo::QkvPostBatch {
                    rows: metadata.rows(), qkv: lane.plane("qkv", 0)?,
                    q_weight: lane.plane("hidden", 0)?, k_weight: lane.plane("residual", 0)?,
                    cos: lane.plane("hidden", 0)?, sin: lane.plane("residual", 0)?,
                    query: lane.plane("q", 0)?, positions: Buffer::default(),
                    slots: Buffer::default(), cache: Buffer::default(),
                };
                let writer = cache.bms_post_batch(layer, post, &step, lane.plane("normed", 0)?)?;
                fixture.record_program_launches(&library)?;
                // SAFETY: the recorder uses live rank allocations and reads no model data.
                unsafe {
                    assert!(kernels.launch(&writer, &step, Buffer::default(), stream.raw).is_err());
                    assert!(fixture.program_launches(&library)?.is_empty());
                    kernels.launch(&writer, &step, lane.plane("attention", 0)?, stream.raw)?;
                }
                let launches = fixture.program_launches(&library)?;
                let index = u32::from(full == I8I4m);
                let expected = order.iter().map(|&op| op + if op < 4 { index } else { 2 * index }).collect::<Vec<_>>();
                assert_eq!(launches.iter().map(|p| p.index).collect::<Vec<_>>(), expected);
                let post = &launches[0];
                let read = &launches[order.iter().position(|&op| op == 2).unwrap()];
                let bank_stride = layout.staging.unwrap().slot_bytes()? as u64 / 2;
                assert_eq!(post.scalars, [rows, bank_stride, if prefill { writer.bank.channels as u64 } else { 0 }]);
                assert_eq!(read.scalars, [rows, 4, bank_stride]);
                for (offset, (&op, seal)) in order.iter().zip(&launches).filter(|(op, _)| **op >= 4).enumerate() {
                    let list = storage.plane(bank, "prefill_seals")?.ptr as usize + offset * 8;
                    assert_eq!(seal.ptrs, [post.ptrs[if op == 4 { 9 } else { 11 }], post.ptrs[8], list, list + 4]);
                    assert_eq!(seal.scalars, if op == 4 { vec![bank_stride, 4, 1] } else { vec![4, 1] });
                }
                assert_eq!(read.ptrs[3], storage.plane(bank, "page_table")?.ptr as usize);
                for (write, query) in [(7,0), (8,1), (3,2), (9,5), (10,6), (11,7)] {
                    assert_eq!(post.ptrs[write], read.ptrs[query]);
                }
                stream.drain()?;
            }
        }
        Ok(())
    }

    /// F32 to BF16, nearest even, as the engine's one narrow per sum.
    fn narrow(value: f32) -> u32 {
        let bits = value.to_bits();
        (bits + 0x7fff + (bits >> 16 & 1)) >> 16
    }
    /// Rank `rank`'s FP32 half of exchange `k`, whose sums need rounding.
    fn half(k: usize, rank: usize, at: usize) -> f32 {
        let x = (k * 7919 + rank * 104_729 + at * 31 + 1) as f32;
        (x * 0.618_034).fract() * 3.0 - 1.5 + x * 1e-5
    }

    const HIDDEN: usize = 4;
    const SLOT_ROWS: usize = 3;
    const STALE: u32 = 0x7fc0_dead;
    /// Device operations of the two streams; a copy is two, so a reader can meet half of it.
    #[derive(Clone, Copy, Debug)]
    enum Op {
        Produce(usize),
        Copy { slot: usize, from_sum: bool, range: (usize, usize), last: bool },
        Wait(usize),
        Sum { slot: usize, rows: usize },
        /// The exchange's consumer reads its sum: a plane, or the receive slot.
        Use { k: usize, slot: Option<usize>, rows: usize },
    }
    #[derive(Clone, PartialEq, Eq, Hash)]
    struct Card {
        half: Vec<u32>,
        sum: Vec<u32>,
        recv: [Vec<u32>; 2],
        published: [usize; 2],
        taken: [usize; 2],
        at: usize,
    }

    /// Queues `exchanges` (sum-off-home choice, rows) with the engine's steps on two in-order
    /// streams, runs every order the two cards can execute them in, and checks on both cards
    /// that each consumer reads exactly `narrow(rank 0's half + rank 1's half)`. `Err` names
    /// the first wrong read or a deadlock.
    fn run_every_order(exchanges: &[(Option<usize>, usize)],
        steps: impl Fn(Option<usize>) -> Vec<(usize, ExchangeStep)>) -> Result<usize, String> {
        let mut streams: [Vec<Op>; 2] = Default::default();
        for (k, &(home, rows)) in exchanges.iter().enumerate() {
            let slot = k % 2;
            let mut taken = [None; 2];
            for stream in &mut streams {
                stream.push(Op::Produce(k));
            }
            for (rank, step) in steps(home) {
                let words = rows * step.row_bytes(HIDDEN) / if step == ExchangeStep::PushSum { 2 } else { 4 };
                match step {
                    ExchangeStep::PushHalf | ExchangeStep::PushSum => {
                        let from_sum = step == ExchangeStep::PushSum;
                        for (range, last) in [((0, words / 2), false), ((words / 2, words), true)] {
                            streams[rank].push(Op::Copy { slot, from_sum, range, last });
                        }
                    }
                    ExchangeStep::Wait => streams[rank].push(Op::Wait(slot)),
                    ExchangeStep::Sum => streams[rank].push(Op::Sum { slot, rows }),
                    ExchangeStep::TakeSum => {
                        taken[rank] = Some(slot);
                        streams[rank].push(Op::Use { k, slot: Some(slot), rows });
                    }
                }
            }
            // The shared expert's sum is read again after the Spark combine.
            for (stream, slot) in streams.iter_mut().zip(taken) {
                stream.push(Op::Use { k, slot, rows });
            }
        }
        let stale = || vec![STALE; SLOT_ROWS * HIDDEN];
        let card = Card { half: stale(), sum: stale(), recv: [stale(), stale()], published: [0; 2], taken: [0; 2], at: 0 };
        let mut open = vec![[card.clone(), card]];
        let mut seen = std::collections::HashSet::new();
        while let Some(cards) = open.pop() {
            if !seen.insert(cards.clone()) {
                continue;
            }
            let mut moved = false;
            for rank in 0..2 {
                let Some(&op) = streams[rank].get(cards[rank].at) else { continue };
                let mut next = cards.clone();
                let [a, b] = &mut next;
                let (me, peer) = if rank == 0 { (a, b) } else { (b, a) };
                me.at += 1;
                match op {
                    Op::Produce(k) => {
                        for (at, word) in me.half.iter_mut().enumerate() {
                            *word = half(k, rank, at).to_bits();
                        }
                        // The lane's scratch is free again once the exchange before is used.
                        me.sum = stale();
                    }
                    Op::Copy { slot, from_sum, range: (from, to), last } => {
                        let source = if from_sum { &me.sum } else { &me.half };
                        peer.recv[slot][from..to].copy_from_slice(&source[from..to]);
                        peer.published[slot] += usize::from(last);
                    }
                    Op::Wait(slot) => {
                        if me.published[slot] <= me.taken[slot] {
                            continue;
                        }
                        me.taken[slot] += 1;
                    }
                    Op::Sum { slot, rows } => {
                        for at in 0..rows * HIDDEN {
                            let (own, remote) = (f32::from_bits(me.half[at]), f32::from_bits(me.recv[slot][at]));
                            let (a, b) = if rank == 0 { (own, remote) } else { (remote, own) };
                            me.sum[at] = narrow(a + b);
                        }
                    }
                    Op::Use { k, slot, rows } => {
                        let sum = slot.map_or(&me.sum, |slot| &me.recv[slot]);
                        for at in 0..rows * HIDDEN {
                            let want = narrow(half(k, 0, at) + half(k, 1, at));
                            if sum[at] != want {
                                return Err(format!("exchange {k}, card {rank}, word {at}: {:#x}, not {want:#x}", sum[at]));
                            }
                        }
                    }
                }
                moved = true;
                open.push(next);
            }
            if !moved && (0..2).any(|rank| cards[rank].at < streams[rank].len()) {
                return Err(format!("both cards wait at {:?}", [cards[0].at, cards[1].at]));
            }
        }
        Ok(seen.len())
    }

    /// #833: both cards read the sum they read when each adds for itself, bit for bit, in every
    /// order their streams can run: one row, odd and full waves, a short last wave into a slot
    /// that held a longer one, and layers that keep the two-way exchange in between.
    #[test]
    fn sum_off_home_gives_both_cards_the_same_bits_in_every_stream_order() {
        let steps = |home| exchange_steps(home).to_vec();
        for home in [0, 1] {
            let (off, both) = (Some(home), None);
            for exchanges in [
                vec![(both, 3), (both, 3), (both, 2), (both, 1)],
                vec![(off, 3), (off, 3), (off, 2), (off, 1)],
                vec![(off, 1), (off, 3), (off, 1), (off, 3), (off, 2)],
                vec![(both, 3), (off, 3), (off, 2), (both, 2), (both, 1), (off, 1)],
                vec![(off, 3), (both, 3), (off, 3), (both, 1), (off, 1)],
            ] {
                assert!(run_every_order(&exchanges, steps).unwrap() > exchanges.len());
            }
            // The check sees what it is for: adding before the home's half has landed, taking
            // the sum before it has, and sending it before it is added.
            let broken = |edit: fn(&mut Vec<(usize, ExchangeStep)>, usize)| {
                run_every_order(&[(off, 3), (off, 3), (off, 2)], |choice| {
                    let mut steps = exchange_steps(choice).to_vec();
                    edit(&mut steps, home);
                    steps
                })
            };
            assert!(broken(|steps, home| steps.retain(|&s| s != (1 - home, ExchangeStep::Wait))).is_err());
            assert!(broken(|steps, home| steps.retain(|&s| s != (home, ExchangeStep::Wait))).is_err());
            assert!(broken(|steps, _| steps.swap(2, 3)).is_err());
            assert!(broken(|steps, _| steps.swap(0, 4)).unwrap_err().contains("wait"));
        }
    }

    /// #833: while Spark replies land in the home's memory, a prefill wave of a Spark layer
    /// copies one BF16 sum into it per exchange and no FP32 half. Decode and the layers with
    /// RTX experts keep the exchange in which each card adds.
    #[test]
    fn prefill_waves_of_spark_layers_send_no_f32_half_into_the_spark_home() {
        let into = |card: usize, kind, route, home| -> Vec<usize> {
            exchange_steps(sum_off_home(kind, route, home)).iter()
                .filter(|(from, _)| *from != card)
                .map(|(_, step)| step.row_bytes(8192)).filter(|&bytes| bytes > 0).collect()
        };
        for home in [0, 1] {
            let spark = (ExpertV2SourceKind::Prefill, FfnRoute::Spark, home);
            assert_eq!(into(home, spark.0, spark.1, spark.2), [8192 * 2]);
            assert_eq!(into(1 - home, spark.0, spark.1, spark.2), [8192 * 4]);
            for (kind, route) in [(ExpertV2SourceKind::Prefill, FfnRoute::Local),
                (ExpertV2SourceKind::Decode, FfnRoute::Spark), (ExpertV2SourceKind::Decode, FfnRoute::Local)] {
                for card in [0, 1] {
                    assert_eq!(into(card, kind, route, home), [8192 * 4]);
                }
                assert_eq!(exchange_steps(sum_off_home(kind, route, home)), exchange_steps(None));
            }
        }
        // Attention and the Spark layers' shared expert both go through these steps, the copies
        // run on the sending rank's stream (`PeerExchange::push_to`), and the residual reads
        // the sum the exchange returned.
        let source = include_str!("execution.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        let body = |name: &str| source.split(&format!("    fn {name}(")).nth(1).unwrap().split("\n    fn ").next().unwrap();
        for name in ["attn", "land"] {
            assert!(body(name).contains("self.exchange_halves(") && !body(name).contains("peer.push("), "{name}");
        }
        assert!(body("exchange_halves").contains("in exchange_steps(sum_off_home(kind, self.route(layer), self.spark))"));
        assert!(body("land").contains("self.finish_moe(layer, wave, rows, shared)"));
        assert!(body("finish_moe").contains("(shared, r.p(\"routed_out\", wave)?)"));
    }

    /// #833 on two cards: the real FP32 add, trellis output transform and narrow through the
    /// real peer exchange give both cards the bits the two-way exchange gives them.
    #[test]
    #[ignore = "requires CUTEAFD_NATIVE_LIB and CUTEAFD_PROGRAM_MANIFEST with the Ergo core programs, and two peer GPUs"]
    fn sum_off_home_matches_the_two_way_exchange_on_two_cards() -> anyhow::Result<()> {
        use crate::shared::{dense_trellis::Projection, peer_split::{PeerExchange, RankDevice},
            memory::{TEST, device::{Allocation, Device, Stream}}};
        use cuteafd_ffi::{CuteafdDeviceBuffer as Buffer, NativeLibrary, dense_trellis::TrellisDType};
        const N: usize = 8192;
        const ROWS: usize = 2752;
        // SAFETY: every owner below drops before the library.
        let library = unsafe { NativeLibrary::load(std::env::var("CUTEAFD_NATIVE_LIB")?)? };
        let manifest = std::path::PathBuf::from(std::env::var("CUTEAFD_PROGRAM_MANIFEST")?);
        let devices = [0, 1].map(|id| Device { library: &library, id });
        let programs = devices.iter().map(|d| d.run(|| library.programs()?.with_manifest(&manifest)))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let streams = devices.map(Stream::new).into_iter().collect::<anyhow::Result<Vec<_>>>()?;
        let peer = PeerExchange::new(&library, [0, 1].map(|i| RankDevice { device: i as i32, stream: streams[i].raw }),
            2, ROWS * N * 4, 64 * N * 4)?;
        let allocate = |i: usize, bytes| Allocation::new(devices[i], bytes, TEST);
        struct Ops<'a> {
            projection: Projection<'a>, add: cuteafd_ffi::F32Add<'a>, narrow: cuteafd_ffi::F32Bf16Narrow<'a>,
            svh: Allocation<'a>, half: Allocation<'a>, reduced: Allocation<'a>, egress: Allocation<'a>, sum: Allocation<'a>,
        }
        // Output scales in F16: 1 to 2, either sign.
        let svh: Vec<u8> = (0..N).flat_map(|i| (0x3c00u16 | (i * 37 % 1024) as u16 | ((i as u16 * 5 & 1) << 15)).to_le_bytes())
            .collect();
        let mut ops = Vec::new();
        for i in 0..2 {
            ops.push(devices[i].run(|| anyhow::Ok(Ops {
                projection: Projection::load_geometry_bits_static(&programs[i], 4096, N, 2, 8, "mul1", ROWS, TrellisDType::F32)?,
                add: library.f32_add()?, narrow: library.f32_bf16_narrow()?,
                svh: allocate(i, N * 2)?, half: allocate(i, ROWS * N * 4)?, reduced: allocate(i, ROWS * N * 4)?,
                egress: allocate(i, ROWS * N * 4)?, sum: allocate(i, ROWS * N * 2)?,
            }))?);
            devices[i].run(|| library.copy_h2d(ops[i].svh.buffer, &svh))?;
        }
        let mut slot = 0;
        let mut exchange = |rows: usize, home: Option<usize>| -> anyhow::Result<[Vec<u8>; 2]> {
            let mut sums: [Buffer; 2] = [ops[0].sum.buffer, ops[1].sum.buffer];
            for (i, step) in exchange_steps(home) {
                let (o, raw) = (&ops[i], streams[i].raw);
                match step {
                    ExchangeStep::PushHalf => peer.push(i, slot, o.half.buffer.ptr, rows * step.row_bytes(N))?,
                    ExchangeStep::PushSum => peer.push(i, slot, o.sum.buffer.ptr, rows * step.row_bytes(N))?,
                    ExchangeStep::Wait => peer.wait(i, slot)?,
                    ExchangeStep::TakeSum => sums[i] = peer.recv_buffer(i, slot)?,
                    ExchangeStep::Sum => {
                        let (own, remote) = (o.half.buffer, peer.recv_buffer(i, slot)?);
                        let (a, b) = if i == 0 { (own, remote) } else { (remote, own) };
                        devices[i].run(|| {
                            o.projection.program.reduce_f32_output(&o.add, rows, a, b, o.reduced.buffer, o.svh.buffer,
                                o.egress.buffer, raw)?;
                            // SAFETY: live disjoint planes of this card, ordered on its stream.
                            unsafe { o.narrow.launch(o.egress.buffer.ptr, o.sum.buffer.ptr, rows * N, raw) }
                        })?;
                    }
                }
            }
            slot = 1 - slot;
            let mut out = [vec![0; rows * N * 2], vec![0; rows * N * 2]];
            for i in 0..2 {
                streams[i].drain()?;
                devices[i].run(|| library.copy_d2h_quiescent(&mut out[i], Buffer { bytes: rows * N * 2, ..sums[i] }))?;
            }
            Ok(out)
        };
        for (k, rows) in [ROWS, 2687, 2688, 1, 3, 65, ROWS].into_iter().enumerate() {
            for (i, o) in ops.iter().enumerate() {
                let bytes: Vec<u8> = (0..rows * N).flat_map(|at| half(k, i, at).to_le_bytes()).collect();
                devices[i].run(|| library.copy_h2d(Buffer { bytes: bytes.len(), ..o.half.buffer }, &bytes))?;
            }
            let today = exchange(rows, None)?;
            assert!(today[0] == today[1], "{rows} rows: the cards differ in the two-way exchange");
            assert!(today[0].chunks(N * 2).all(|row| row.iter().any(|&b| b != 0)), "{rows} rows: an empty sum");
            for home in [0, 1] {
                let sums = exchange(rows, Some(home))?;
                for card in [0, 1] {
                    assert!(sums[card] == today[0], "{rows} rows, home {home}, card {card}");
                }
            }
            println!("{rows} rows: {} sum bytes equal on both cards, both homes", today[0].len());
        }
        Ok(())
    }

    /// Unset, `auto` and `off` run dev's exact launch path. Everything live
    /// hangs off one switch: `JoinedGraphs::use_live_ladder` (the only writer
    /// of `live`) and the twin binding run once, inside `resolve_live_rows`,
    /// after the shared resolver returned active, which off and unqualified
    /// auto never do (live_rows.rs). Without it `live_step()` is false, so no
    /// section enters a live scope (every `live_rows::current()` read is null:
    /// the exact programs, `unbound_ergo_twins_load_nothing_and_launch_exact`
    /// in the FFI), padded rows keep dev's metadata padding and zeroed routed
    /// tail, TP2 pushes ship every bucket row and the head stays in its graph.
    #[test]
    fn off_and_auto_keep_the_exact_launch_path() {
        let source = include_str!("execution.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        let graphs = include_str!("graphs.rs").split("\n#[cfg(test)]").next().unwrap();
        let method = |signature: &str| source.split(signature).nth(1).unwrap().split("\n    }\n").next().unwrap();
        // The one switch, set once and only after the resolver says active.
        assert_eq!(graphs.matches("self.live = true;").count(), 1);
        let ladder = graphs.split("pub fn use_live_ladder(").nth(1).unwrap().split("\n    }\n").next().unwrap();
        assert!(ladder.contains("self.live = true;") && ladder.contains("self.progress() == 0"));
        assert_eq!(source.matches(".use_live_ladder(").count(), 1);
        assert_eq!(source.matches("self.bind_live_twins()").count(), 1);
        assert_eq!(source.matches(".bind_live()").count(), 4);
        let resolve = method("pub fn resolve_live_rows(");
        let at = |needle: &str| resolve.find(needle).unwrap_or_else(|| panic!("{needle}"));
        assert!(at("live_rows::resolve(") < at("if active {")
            && at("if active {") < at("self.bind_live_twins()?")
            && at("self.bind_live_twins()?") < at(".use_live_ladder("));
        assert!(resolve.contains("self.graph_state"), "resolves on the banks' DecodeGraphState");
        let bind = method("fn bind_live_twins(");
        assert!(bind.contains("r.core.bind_live()") && bind.contains("local.bind_live()")
            && bind.contains("combine.bind_live()") && bind.contains("quant.bind_live()"));
        // Every live branch keys off live_step(), itself the banks' live switch.
        assert!(method("fn live_step(").contains("self.graph_active && self.graphs.as_ref().is_some_and(JoinedGraphs::live)"));
        assert_eq!(source.matches("live_rows::scope(").count(), 1);
        assert!(method("fn live_scope(").contains("if !self.live_step() {\n            return Ok(None);"));
        assert!(method("fn push_live(").contains("self.live_step().then_some("));
        assert!(source.contains("let live = pad_to.is_some() && self.live_step();"));
        assert!(source.contains("let upload_tokens = if rows > live_rows && !live {"));
        assert!(source.contains("let embedded = if live { live_rows } else { rows };"));
        assert!(source.contains("if rows > live && !live_step {"));
        assert!(source.contains("let tail_outside = self.live_step() && "));
        assert!(source.contains("self.segment(self.ranks.len() - 1, self.cfg.layers, wave, Section::Head, head)?;"));
        // A null live word is the exact push extent: every executed row.
        assert_eq!(super::super::live_rows::push_bytes(None, 48, 7), 48 * 7);
    }

    #[test]
    fn complete_has_no_unconditional_drain_and_no_single_partial_barrier() {
        let source = include_str!("execution.rs")
            .split("\n#[cfg(test)]\nmod tests")
            .next()
            .unwrap();
        let complete = source
            .split("    fn complete(&mut self)")
            .nth(1)
            .unwrap()
            .split("impl Drop for Mounted")
            .next()
            .unwrap();
        assert!(complete.contains("first_touch_pending()"));
        assert!(complete.contains("if first_touch || census"));
        assert_eq!(complete.matches("self.drain_ranks()").count(), 1);
        // Review #3020 I2: cancellation and teardown drain the gathers after the lanes they wait
        // on, and teardown before it clears any graph storage.
        let body = |name: &str| source.split(name).nth(1).unwrap().split("\n    fn ").next().unwrap();
        assert!(body("    fn drain_ranks(&self)").split("r.stream.drain()?").nth(1).unwrap().contains("reply_ref.drain()"));
        assert!(body("    fn cancel(&mut self").contains("self.drain_ranks()"));
        let teardown = body("    fn terminal_teardown(&mut self)");
        assert!(teardown.find("self.drain_ranks()?").unwrap() < teardown.find("clear_drained()").unwrap());
        assert!(teardown.find("terminal_quiesce()?").unwrap() < teardown.find("self.drain_ranks()?").unwrap());
        // The link's sessions register the lanes' request planes. Every drop of the owner
        // runs this teardown before any field is freed (or aborts), and the teardown releases
        // the link's registrations after the drain, so field order never decides it.
        assert!(teardown.find("self.drain_ranks()?").unwrap() < teardown.find("link.terminal_release()?").unwrap());
        let drop = source.split("impl Drop for Mounted").nth(1).unwrap().split("\n}\n").next().unwrap();
        assert!(drop.contains("fatal_drain(self.shutdown(), \"Ergo mounted owner drop\")"));
        assert!(!complete.contains("r.stream.drain()"));
        assert!(!source.contains("const PARTIAL: usize = 4"));
    }

    #[test]
    fn failed_terminal_teardown_never_reports_ok_and_drop_takes_the_fail_safe_path() {
        use super::Terminal;
        let mut terminal = Terminal::Live;
        assert!(terminal.retire().is_none(), "first shutdown runs the teardown");
        let failed = terminal.finish(Err(anyhow::anyhow!("Spark terminal quiesce timed out")));
        assert!(failed.is_err());
        // A later shutdown (scheduler `submit` cleanup, then the owners'
        // `Drop`) must keep the failure so `fatal_drain` aborts before any
        // captured storage drops, rather than skip it on a false Ok.
        for _ in 0..2 {
            let again = terminal.retire().expect("teardown already ran");
            assert!(again.unwrap_err().to_string().contains("Spark terminal quiesce timed out"));
        }
        assert_ne!(terminal, Terminal::Live);
        // A teardown that unwound before finishing is not drained either.
        let mut interrupted = Terminal::Live;
        assert!(interrupted.retire().is_none());
        assert!(interrupted.retire().unwrap().is_err());
        // Only a completed teardown is idempotently Ok.
        let mut drained = Terminal::Live;
        assert!(drained.retire().is_none());
        drained.finish(Ok(())).unwrap();
        assert!(drained.retire().unwrap().is_ok());

        let source = include_str!("execution.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        let shutdown = source.split("    fn shutdown(&mut self)").nth(1).unwrap().split("\n    fn ").next().unwrap();
        assert!(shutdown.contains("self.terminal.retire()") && shutdown.contains("self.terminal.finish(result)"));
        assert!(source.contains("ensure!(self.terminal == Terminal::Live, \"Ergo engine retired\")"));
        assert!(source.contains("fatal_drain(self.shutdown(), \"Ergo mounted owner drop\")"));
        assert!(include_str!("scheduler.rs").contains("self.execution.get_mut().shutdown(),"));
    }

    #[test]
    fn prewarm_scratch_layout_covers_each_bucket_within_slot_and_page_limits() {
        use super::scratch_layout;
        assert_eq!(scratch_layout(1, 64, 64), vec![(1, 0..1)]);
        assert_eq!(scratch_layout(64, 64, 64), vec![(64, 0..1)]);
        assert_eq!(scratch_layout(100, 64, 64), vec![(64, 0..1), (36, 1..2)]);
        assert_eq!(scratch_layout(128, 128, 64), vec![(128, 0..2)]);
        for rows in [1, 4, 8, 16, 32, 64, 128] {
            let layout = scratch_layout(rows, 64, 64);
            assert_eq!(layout.iter().map(|(n, _)| n).sum::<usize>(), rows);
            assert!(layout.iter().all(|(n, p)| *n <= 64 && p.len() == n.div_ceil(64)));
        }
        // A short served context caps every scratch sequence: 64 rows used to
        // land in one 64-row sequence past a 20-row context. Two slots reach
        // 40 live rows, which pad to the reachable 64-row bucket.
        use super::prewarm_scratch;
        let buckets = [1, 4, 8, 16, 32, 64];
        assert!(scratch_layout(32, 64, 64).iter().any(|(n, _)| *n > 20));
        for (bucket, slots, live) in [(32, 2, 32), (64, 2, 40), (64, 4, 64), (16, 1, 16), (32, 1, 20)] {
            let layout = prewarm_scratch(bucket, &buckets, 20, slots, 64).unwrap();
            assert!(layout.len() <= slots && layout.iter().all(|(n, _)| *n <= 20));
            assert_eq!(layout.iter().map(|(n, _)| n).sum::<usize>(), live);
        }
        // One 20-row slot pads to 32 at most: the 64-row bucket is skipped, not failed.
        assert!(prewarm_scratch(64, &buckets, 20, 1, 64).is_none());
        assert_eq!(prewarm_scratch(64, &buckets, 64, 1, 64).unwrap(), vec![(64, 0..1)]);
        // Wide decode buckets (96, 128) span two 64-row SWA rollback slots when slots >= 2,
        // and skip cleanly when only 1 slot is admitted (max 64 rows per sequence).
        let wide_buckets = [1, 4, 8, 16, 32, 64, 96, 128];
        assert!(prewarm_scratch(96, &wide_buckets, 64, 1, 64).is_none());
        assert!(prewarm_scratch(128, &wide_buckets, 64, 1, 64).is_none());
        assert_eq!(prewarm_scratch(96, &wide_buckets, 64, 2, 64).unwrap(), vec![(64, 0..1), (32, 1..2)]);
        assert_eq!(prewarm_scratch(128, &wide_buckets, 64, 2, 64).unwrap(), vec![(64, 0..1), (64, 1..2)]);
        // Rank-local prewarm honours GRAPH_PREWARM through the shared startup scope.
        let source = include_str!("execution.rs").split("\n#[cfg(test)]\nmod tests").next().unwrap();
        let prewarm = source.split("    pub fn prewarm_graphs(").nth(1).unwrap()
            .split("\n    fn ").next().unwrap();
        assert!(prewarm.contains("decode_graph::sites::startup(super::graphs::spans())"));
        assert!(prewarm.contains("VerifyMode::Decode") && prewarm.contains("self.complete()"));
        assert!(prewarm.contains(".min(self.shape.context)"), "scratch rows must respect the served context");
        assert!(!prewarm.contains("accept"), "prewarm must never commit scratch rows");
    }

    /// A Spark or peer failure after `land` leaves a device wait queued on a
    /// rank stream. Error paths must not synchronize those streams: only the
    /// terminal `shutdown` may drain, after releasing the peer and Spark words.
    #[test]
    fn error_paths_leave_draining_to_terminal_shutdown() {
        let source = include_str!("execution.rs")
            .split("\n#[cfg(test)]\nmod tests")
            .next()
            .unwrap();
        let body = |name: &str| {
            source
                .split(&format!("    fn {name}("))
                .nth(1)
                .unwrap()
                .split("\n    fn ")
                .next()
                .unwrap()
        };
        for name in ["prefill_packed", "verify"] {
            assert!(!body(name).contains("drain_ranks"), "{name} drains on its error path");
        }
        let shutdown = body("terminal_teardown");
        let drain = shutdown.find("self.drain_ranks()").unwrap();
        for release in ["peer.publish_abort()", "link.terminal_quiesce()"] {
            assert!(shutdown.find(release).unwrap() < drain, "{release} must precede the drain");
        }
        // The adapter routes every body failure to that terminal shutdown.
        let scheduler = include_str!("scheduler.rs");
        assert!(scheduler.contains("|| self.execution.borrow_mut().shutdown(),"));
    }

    /// Witness #6529: rank 0's TP2 local combine launched with the scheduler
    /// thread's head GPU (device 1) current. Every rank segment, eager or
    /// captured, enters its own rank's device scope once, before it branches,
    /// through the shared `Device::run`; each combine launch is inside a rank
    /// segment or that same device scope; and no Ergo code sets a device itself.
    #[test]
    fn every_rank_segment_and_combine_runs_on_its_rank_device() {
        let source = include_str!("execution.rs")
            .split("\n#[cfg(test)]\nmod tests")
            .next()
            .unwrap();
        let segment = source.split("    fn segment(").nth(1).unwrap().split("\n    fn ").next().unwrap();
        let scope = segment
            .find("let owner = self.ranks.get(rank).context(\"Ergo segment rank outside owners\")?;\n            owner.device().run(|| {")
            .expect("segment scopes the rank it names");
        let branch = segment.find("if !self.graph_active {").unwrap();
        assert!(scope < branch, "eager and captured segments share one rank device scope");
        assert_eq!(segment.matches("run()").count(), 1, "the only eager call is inside the scope");
        assert!(segment.contains("graphs.run(rank, key, owner.raw(), &mut run)"));
        let operators_src = crate::shared::source_paths::read_shared_source("experts/ergo_operators.rs");
        for (name, file) in [
            ("core.rs", include_str!("core.rs")), ("exchange.rs", include_str!("exchange.rs")),
            ("execution.rs", source), ("graphs.rs", include_str!("graphs.rs")),
            ("golden.rs", include_str!("golden.rs")), ("local.rs", include_str!("local.rs")),
            ("operators.rs", operators_src.as_str()), ("prefix.rs", include_str!("prefix.rs")),
            ("ready.rs", include_str!("ready.rs")),
            ("scheduler.rs", include_str!("scheduler.rs")), ("serve.rs", include_str!("serve.rs")),
            ("storage.rs", include_str!("storage.rs")), ("weights.rs", include_str!("weights.rs")),
        ] {
            let body = file.split("\n#[cfg(test)]\nmod tests").next().unwrap();
            assert!(!body.contains("cuda_set_device"), "{name} sets a CUDA device outside Device::run");
        }
        let graphs = include_str!("graphs.rs");
        assert!(graphs.contains(".device\n            .run(|| unsafe { owner.run(key, stream, segment) })"));
        let launches: Vec<_> = source.match_indices("combine.launch(").map(|(at, _)| at).collect();
        assert_eq!(launches.len(), 3, "remote, single-rank local and TP2 local combines");
        for at in launches {
            let before = &source[..at];
            let scope = ["self.segment(", ".device().run("].iter()
                .filter_map(|opener| before.rfind(opener)).max().unwrap();
            let function = before.rfind("\n    fn ").unwrap();
            assert!(scope > function, "combine launch at byte {at} has no rank device scope in its function");
        }
    }

    /// The values the shared expert consumes under the shared prefill order, with the
    /// execution's own `FfnPreNorm` steps over a simulated `normed` plane. Each hook enqueues
    /// exactly as the execution does: attention and local FFN are segments (sections that
    /// write `normed`), `send` is `route` over its RouteQuant segment, and `land` asks
    /// `reuse` before its SharedFfn segment runs `FfnPreNorm::frontend`. Returns, per land,
    /// what the shared expert's up projection read and its own wave's FFN pre-norm, which a
    /// serial run reads.
    fn shared_expert_inputs(tokens: usize, waves: usize, reuse: impl Fn(&super::FfnPreNorm, usize, usize) -> bool)
        -> Vec<((char, usize, usize), (char, usize, usize))> {
        use super::FfnPreNorm;
        use crate::shared::prefill_pipeline::{FfnRoute, Step, prefill_schedule, sequence_units};
        use std::cell::Cell;
        let mut routes = vec![FfnRoute::Local];
        routes.extend([FfnRoute::Spark; 5]);
        let units = sequence_units(tokens, 2752, waves, routes.len()).unwrap();
        let record = FfnPreNorm::default();
        // The lane's one `normed` plane: (what wrote it, wave, layer).
        let normed = Cell::new(('-', usize::MAX, usize::MAX));
        let mut consumed = Vec::new();
        for step in prefill_schedule(&routes, &units, waves).unwrap() {
            match step {
                // enqueue_attention's pre-norm; dense/local FFN pre-norm and router.
                Step::Attention { layer, unit } | Step::Local { layer, unit } => {
                    let wave = units[unit].slot;
                    let kind = if matches!(step, Step::Attention { .. }) { 'a' } else { 'l' };
                    record.section(|| Ok(normed.set((kind, wave, layer)))).unwrap();
                }
                Step::Send { layer, unit } => {
                    let wave = units[unit].slot;
                    record.route(wave, layer, || record.section(|| Ok(normed.set(('f', wave, layer))))).unwrap();
                }
                Step::Land { layer, unit } => {
                    let wave = units[unit].slot;
                    let ready = reuse(&record, wave, layer);
                    record.section(|| FfnPreNorm::frontend(ready,
                        || Ok(normed.set(('f', wave, layer))),
                        || Ok(consumed.push((normed.get(), ('f', wave, layer))))),
                    ).unwrap();
                    // SharedFinish / add_shared reuse `normed` as scratch.
                    record.section(|| Ok(normed.set(('s', wave, layer)))).unwrap();
                }
                Step::Begin { .. } | Step::End { .. } | Step::Commit { .. } => {}
            }
        }
        assert_eq!(consumed.len(), units.len() * 5);
        consumed
    }

    /// #675: `normed` is one plane for every wave. Prompts longer than one 2752-row unit
    /// (a08: 5836 tokens, a20: 14434) pipeline 3 waves, and their shared experts must read
    /// what a serial run reads. #596's unconditional reuse fed them another wave's
    /// activations; one unit (a00: 1873 tokens) keeps the reuse.
    #[test]
    fn pipelined_prefill_shared_expert_reads_its_own_wave_pre_norm() {
        use std::cell::Cell;
        let fixed = |r: &super::FfnPreNorm, wave, layer| r.reusable(wave, layer);
        for tokens in [1873, 5836, 14_434] {
            for waves in [1, 3] {
                for (read, own) in shared_expert_inputs(tokens, waves, fixed) {
                    assert_eq!(read, own, "{tokens} tokens, {waves} waves");
                }
            }
            // #596 (land passed a constant `true`): only one unit stays correct.
            let stale = shared_expert_inputs(tokens, 3, |_, _, _| true).into_iter().filter(|(read, own)| read != own).count();
            assert_eq!(stale == 0, tokens <= 2752, "{tokens} tokens: {stale} stale shared expert inputs under #596");
        }
        // A lone unit lands right after its send: every Spark layer reuses the router's pre-norm.
        let reused = Cell::new(0);
        shared_expert_inputs(1873, 3, |r, wave, layer| {
            let ok = r.reusable(wave, layer);
            reused.set(reused.get() + usize::from(ok));
            ok
        });
        assert_eq!(reused.get(), 5);
    }
}
