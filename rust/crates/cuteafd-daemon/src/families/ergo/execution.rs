//! Mounted Ergo rank execution over the shared scheduler and SparkLink. One
//! persistent lane stream per rank, native projection/attention and shared
//! expert operations. No layer-level host synchronization.
use super::{
    core::{Branch, ProjectionId, RankCore},
    exchange::{Exchange, Origin, Sent},
    graphs::{JoinedGraphs, Key, Section},
    operators::{CoordinatorCombine, Reply},
    prefix::{Placement, RankCache},
    scheduler::{Execution, NoDraft, Shape, VerifyMode},
    storage::{LaneStorage, Metadata, Sequence, StepStorage},
    weights::RankWeights,
};
use crate::shared::{
    launch_grid::Fp8QuantizeGrid,
    memory::{
        Tag,
        device::{Allocation, Device, Stream},
    },
    peer_split::{DIRECT, PeerExchange, RankDevice},
    prefill_pipeline::{FfnRoute, Unit},
    prefix::view,
    qwen::scheduler::Verified,
    rope::Table,
    spark_intake::SparkLink,
    token_io::{DeviceLogits, TokenSelector},
};
use anyhow::{Context, Result, ensure};
use cuteafd_ffi::{
    CuteafdDeviceBuffer as Buffer, NativeLibrary,
    ergo::{SwaCommitBatch, TpCombineBatch},
    programs::{Program, Programs, Scalar},
};
use cuteafd_loader::families::ergo::{
    ErgoAttention, ErgoConfig, lane::StepTables, replies::ErgoPartialPolicy,
};
use cuteafd_transport::ExpertV2SourceKind;
use std::{ffi::c_void, ops::Range, rc::Rc};

pub(crate) struct Rank<'a> {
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

struct Quantizer<'a> {
    program: Program<'a>,
    grid: Fp8QuantizeGrid,
}
impl<'a> Quantizer<'a> {
    fn load(programs: &'a Programs<'a>, device: Device<'a>) -> Result<Self> {
        device.run(|| {
            let p = programs.program(
                "ergo_attention_expert_input_quant",
                &[
                    "source_ptr",
                    "values_ptr",
                    "scale_rows_ptr",
                    "scale_mma_ptr",
                ],
            )?;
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
                grid: Fp8QuantizeGrid::new(device.library.sm_count()?, None)?,
            })
        })
    }
    fn run(&self, rank: &Rank<'_>, rows: usize, wave: usize) -> Result<()> {
        let x = rank.p("normed", wave)?;
        let wire = rank.p("expert_wire", wave)?;
        ensure!(
            rows > 0 && rows <= 4096 && x.bytes >= rows * 8192 * 2 && wire.bytes >= rows * 8448,
            "Ergo wire extent"
        );
        rank.device().run(|| {
            // SAFETY: quantizer's wire-row ABI uses the interleaved scale
            // pointer H bytes into the wire and does not use scale_mma_ptr.
            unsafe {
                self.program.launch(
                    &[
                        x.ptr,
                        wire.ptr,
                        wire.ptr.cast::<u8>().add(8192).cast(),
                        wire.ptr,
                    ],
                    &[
                        Scalar::I32(rows as i32),
                        Scalar::I32(self.grid.blocks(rows, 8192) as i32),
                    ],
                    rank.raw(),
                )
            }
        })
    }
}

pub(crate) fn preload_wire(programs: &Programs<'_>, device: Device<'_>) -> Result<()> {
    Quantizer::load(programs, device).map(|_| ())
}

struct Work {
    rows: usize,
    bank: usize,
    origins: Vec<Origin>,
    shared_table: bool,
    kind: ExpertV2SourceKind,
}

pub(crate) struct Mounted<'r, 'a> {
    library: &'a NativeLibrary,
    cfg: &'r ErgoConfig,
    ranks: Vec<Rank<'a>>,
    caches: &'r [RankCache<'a>],
    shape: Shape,
    step: StepTables,
    physical_pages: usize,
    peer: Option<PeerExchange<'a>>,
    link: Option<SparkLink<'a>>,
    exchange: Exchange<'a>,
    prefill_combine: Option<CoordinatorCombine<'a>>,
    decode_combine: Option<CoordinatorCombine<'a>>,
    quant: Option<Quantizer<'a>>,
    local: Vec<super::local::LocalRank<'a>>,
    local_combine: Option<CoordinatorCombine<'a>>,
    onboarded: usize,
    graphs: Option<JoinedGraphs<'a>>,
    graph_active: bool,
    selector_owners: Vec<cuteafd_loader::placement::planner::Allocation>,
    head: Allocation<'a>,
    works: Vec<Option<Work>>,
    stopped: bool,
    // Pair channels alternate by operation ordinal, not by wave or row count.
    attention_ordinal: u64,
    ffn_ordinal: u64,
}

impl<'r, 'a> Mounted<'r, 'a> {
    /// Constructor for a topology with all routed layers on Sparks. Do not
    /// expose as serving until the allocating startup and worker qualification
    /// are wired. Every rank must already hold the admitted core and metadata.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mount(
        programs: &'a Programs<'a>,
        cfg: &'r ErgoConfig,
        ranks: Vec<Rank<'a>>,
        caches: &'r [RankCache<'a>],
        shape: Shape,
        step: StepTables,
        physical_pages: usize,
        link: Option<SparkLink<'a>>,
        local: Vec<super::local::LocalRank<'a>>,
        policy: ErgoPartialPolicy,
        placement_version: u64,
        graph_policies: Option<Vec<cuteafd_loader::placement::graph_reserve::Resolved>>,
        selector_owners: Vec<cuteafd_loader::placement::planner::Allocation>,
    ) -> Result<Self> {
        ensure!(
            matches!(ranks.len(), 1 | 2)
                && ranks.len() == caches.len()
                && cfg.vocab_size == 262144
                && step.rows == shape.unit_rows
                && step.decode_rows == shape.decode_rows
                && step.stride >= shape.context.div_ceil(cuteafd_loader::families::ergo::cache::PAGE_ROWS as usize)
                && step.waves == shape.waves
                && ranks.iter().all(|rank| rank.step.layout() == step)
                && link
                    .as_ref()
                    .is_none_or(|link| link.device() == ranks[0].stream.device.id
                        && link.capacity() as usize >= shape.unit_rows
                        && link.waves() == shape.waves),
            "Ergo mounted rank/transport extent"
        );
        let onboarded = local.first().map_or(0, |owner| owner.layers());
        ensure!(
            (local.is_empty()
                || local.len() == ranks.len() && local.iter().all(|r| r.layers() == onboarded))
                && (onboarded == cfg.routed_layers() || link.is_some())
                && (onboarded < cfg.routed_layers() || link.is_none()),
            "Ergo local and remote owner coverage"
        );
        let library = programs.library();
        {
            let rank = &ranks[0];
            let ids = rank.p("token_ids", 0)?;
            rank.device()
                .run(|| unsafe { library.reserve_h2d_ordered(ids, rank.raw()) })?;
        }
        let peer = if ranks.len() == 2 {
            let bytes = cfg.hidden * shape.unit_rows * 4;
            let endpoints = std::array::from_fn(|i| RankDevice {
                device: ranks[i].stream.device.id,
                stream: ranks[i].raw(),
            });
            let mut sizes = vec![bytes; 4];
            if onboarded > 0 {
                sizes.push(shape.unit_rows * cfg.topk * cfg.hidden * 2);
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
        let r = &ranks[0];
        let mut exchange = Exchange::allocate(
            r.stream.device,
            shape.unit_rows,
            shape.decode_rows,
            shape.waves,
            policy,
            placement_version,
            r.raw(),
        )?;
        if onboarded > 0 {
            let mut addresses = vec![local[0].output().ptr as u64];
            if let Some(peer) = &peer {
                addresses.push(peer.recv_buffer(0, 4)?.ptr as u64);
            }
            exchange.bind_local(&addresses)?;
        }
        let (prefill_combine, decode_combine, quant) = if link.is_some() {
            let (prefill, decode, quant) = r.device().run(|| {
                Ok((
                    CoordinatorCombine::load(programs, Reply::spark(policy, true))?,
                    CoordinatorCombine::load(programs, Reply::spark(policy, false))?,
                    Quantizer::load(programs, r.stream.device)?,
                ))
            })?;
            (Some(prefill), Some(decode), Some(quant))
        } else {
            (None, None, None)
        };
        let local_combine = if onboarded > 0 {
            Some(
                r.device()
                    .run(|| CoordinatorCombine::load(programs, Reply::LOCAL))?,
            )
        } else {
            None
        };
        let head_rank = ranks.last().context("Ergo head rank")?;
        let (stored, trimmed) = cuteafd_loader::families::ergo::lane::head_planes_for_rows(
            shape.decode_rows,
            cfg.vocab_size,
            cfg.vocab_size,
        )?;
        let head = Allocation::new(
            head_rank.stream.device,
            stored + trimmed,
            Tag::workspace("ergo/head-logits"),
        )?;
        let graphs = graph_policies
            .map(|policies| {
                JoinedGraphs::new(
                    &ranks.iter().map(|r| r.stream.device).collect::<Vec<_>>(),
                    &ranks.iter().map(|r| r.raw()).collect::<Vec<_>>(),
                    policies,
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
            exchange,
            prefill_combine,
            decode_combine,
            quant,
            local,
            onboarded,
            local_combine,
            graphs,
            graph_active: false,
            selector_owners,
            head,
            works: (0..shape.waves).map(|_| None).collect(),
            stopped: false,
            attention_ordinal: 0,
            ffn_ordinal: 0,
        })
    }
    fn segment(
        &self,
        rank: usize,
        layer: usize,
        wave: usize,
        section: Section,
        mut run: impl FnMut() -> Result<()>,
    ) -> Result<()> {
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
        unsafe { graphs.run(rank, key, self.ranks[rank].raw(), run) }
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
        kind: ExpertV2SourceKind,
        shared: bool,
    ) -> Result<()> {
        ensure!(
            wave < self.works.len() && self.works[wave].is_none(),
            "Ergo wave reused before retire"
        );
        let metadata = Metadata::build(
            &self.step,
            sequences,
            self.caches[0].layout_ring_rows(),
            self.shape.slots,
            self.physical_pages,
            self.shape.context,
            shared,
        )?;
        let rows = metadata.rows();
        ensure!(
            rows == tokens.len() && tokens.iter().all(|&t| (t as usize) < self.cfg.vocab_size),
            "Ergo token extent/ID"
        );
        let rank = &self.ranks[0];
        // Only rank zero owns embedding; ordered upload source is reserved
        // once and can be reused only after the bound stream reaches it.
        let input = rank.p("token_ids", wave)?;
        let bytes: Vec<_> = tokens.iter().flat_map(|t| t.to_ne_bytes()).collect();
        rank.device()
            .run(|| unsafe { self.library.copy_h2d_reserved(input, &bytes, rank.raw()) })?;
        for r in &self.ranks {
            r.step.upload(bank, &metadata, r.raw())?;
        }
        rank.core.embed(
            &rank.weights,
            rows,
            input,
            rank.p("residual", wave)?,
            rank.raw(),
        )?;
        if let Some(peer) = &self.peer {
            self.direct(peer, wave, "residual", rows * self.cfg.hidden * 4)?;
        }
        let origins = sequences
            .iter()
            .flat_map(|s| {
                (s.start..s.start + s.rows).map(|p| Origin {
                    request: s.slot as u64,
                    position: p as u64,
                })
            })
            .collect();
        self.works[wave] = Some(Work {
            rows,
            bank,
            origins,
            shared_table: shared,
            kind,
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
    fn partial_project(
        &mut self,
        layer: usize,
        wave: usize,
        id: ProjectionId,
        input: &str,
        output: &str,
        attention: bool,
    ) -> Result<()> {
        let rows = self.work(wave)?.rows;
        if self.ranks.len() == 1 {
            let r = &self.ranks[0];
            return r.core.project(
                &r.weights,
                layer,
                id,
                rows,
                r.p(input, wave)?,
                r.p(output, wave)?,
                r.raw(),
            );
        }
        let (core, reduced, base, ordinal) = if attention {
            ("o_core", "o_reduced", 0, &mut self.attention_ordinal)
        } else {
            ("down_core", "down_reduced", 2, &mut self.ffn_ordinal)
        };
        let slot = base + (*ordinal % 2) as usize;
        *ordinal = ordinal
            .checked_add(1)
            .context("Ergo exchange ordinal overflow")?;
        let nbytes = rows * self.cfg.hidden * 4;
        let peer = self.peer.as_ref().context("Ergo pair owner missing")?;
        // Both pushes issue before either matching wait. Alternating two
        // slots makes the prior use retire before its next publication.
        for (i, r) in self.ranks.iter().enumerate() {
            let part = r.p(core, wave)?;
            r.core.project(
                &r.weights,
                layer,
                id,
                rows,
                r.p(input, wave)?,
                part,
                r.raw(),
            )?;
            peer.push(i, slot, part.ptr, nbytes)?;
        }
        for (i, r) in self.ranks.iter().enumerate() {
            peer.wait(i, slot)?;
            let own = r.p(core, wave)?;
            let remote = peer.recv_buffer(i, slot)?;
            let (a, b) = if i == 0 { (own, remote) } else { (remote, own) };
            r.core.reduce(
                &r.weights,
                layer,
                id,
                rows,
                a,
                b,
                r.p(reduced, wave)?,
                r.p("hidden", wave)?,
                r.p(output, wave)?,
                r.raw(),
            )?;
        }
        Ok(())
    }
    fn attn(&mut self, layer: usize, wave: usize) -> Result<()> {
        let work = self.work(wave)?;
        let (rows, bank, shared) = (work.rows, work.bank, work.shared_table);
        let full = self.cfg.attention[layer] == ErgoAttention::Full;
        for (i, r) in self.ranks.iter().enumerate() {
            self.segment(i, layer, wave, Section::Attention, || {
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
                r.core.project(
                    &r.weights,
                    layer,
                    ProjectionId::Qkv,
                    rows,
                    norm,
                    qkv,
                    r.raw(),
                )?;
                let cache = self.caches[i].layer(layer)?;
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
                    if full { cache } else { r.p("kv_step", wave)? },
                )?;
                let out = r.p("attention", wave)?;
                r.device().run(|| unsafe {
                    if full {
                        r.core.attention.full(
                            &post,
                            r.m("page_table", bank)?,
                            self.step.stride,
                            shared,
                            out,
                            r.raw(),
                        )
                    } else {
                        r.core.attention.sliding(
                            &post,
                            cache,
                            r.m("ring_slots", bank)?,
                            r.m("seq_first", bank)?,
                            out,
                            r.raw(),
                        )?;
                        // The physical 576-row ring includes the 64-row rollback
                        // tail. Decode never overwrites the last 512 committed rows.
                        // For long prefill, native commit skips superseded rows.
                        r.core.attention.commit.launch(
                            &SwaCommitBatch {
                                rows,
                                kv_step: post.cache,
                                ring: cache,
                                ring_slots: r.m("ring_slots", bank)?,
                                seq_first: r.m("seq_first", bank)?,
                            },
                            r.raw(),
                        )
                    }
                })
            })?;
        }
        self.partial_project(
            layer,
            wave,
            ProjectionId::AttentionOut,
            "attention",
            "attended",
            true,
        )?;
        for (i, r) in self.ranks.iter().enumerate() {
            self.segment(i, layer, wave, Section::AttentionResidual, || {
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
            })?;
        }
        Ok(())
    }
    fn up_down(&mut self, layer: usize, wave: usize, dense: bool) -> Result<()> {
        let rows = self.work(wave)?.rows;
        let (up, down) = if dense {
            (ProjectionId::DenseUp, ProjectionId::DenseDown)
        } else {
            (ProjectionId::SharedUp, ProjectionId::SharedDown)
        };
        // The shared expert runs at land, not send: non-span normed/up/out
        // scratch must not survive between a unit's routed send/land.
        for (i, r) in self.ranks.iter().enumerate() {
            self.segment(i, layer, wave, Section::Frontend, || {
                let normed = r.p("normed", wave)?;
                let act = r.p("shared_up", wave)?;
                r.core.pre_norm(
                    &r.weights,
                    layer,
                    Branch::Ffn,
                    rows,
                    r.p("residual", wave)?,
                    normed,
                    r.raw(),
                )?;
                r.core
                    .project(&r.weights, layer, up, rows, normed, act, r.raw())?;
                r.core.relu_squared(rows, up, act, r.raw())
            })?;
        }
        self.partial_project(layer, wave, down, "shared_up", "shared_out", false)
    }
    fn dense(&mut self, layer: usize, wave: usize) -> Result<()> {
        self.up_down(layer, wave, true)?;
        let rows = self.work(wave)?.rows;
        for (i, r) in self.ranks.iter().enumerate() {
            self.segment(i, layer, wave, Section::Residual, || {
                r.core.finish_branch(
                    &r.weights,
                    layer,
                    Branch::Ffn,
                    rows,
                    r.p("shared_out", wave)?,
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
        let (rows, kind, origins) = (work.rows, work.kind, work.origins.clone());
        let r = &self.ranks[0];
        let normed = r.p("normed", wave)?;
        let ids = r.p("route_ids", wave)?;
        let weights = r.p("route_weights", wave)?;
        self.segment(0, layer, wave, Section::Route, || {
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
            self.quant
                .as_ref()
                .context("Ergo remote quantizer absent")?
                .run(r, rows, wave)
        })?;
        let wire = r.p("expert_wire", wave)?;
        // SAFETY: the sources are wave-private until shared scheduler lands
        // and commits this unit; the global scratch is not a wire source.
        unsafe {
            self.exchange.send(
                self.link
                    .as_mut()
                    .context("Ergo remote owner absent")?
                    .exchange()?,
                layer,
                kind,
                origins,
                [ids, weights, wire],
                r.raw(),
            )
        }
    }
    fn land(&mut self, layer: usize, wave: usize, sent: Sent) -> Result<()> {
        let (rows, kind) = {
            let w = self.work(wave)?;
            (w.rows, w.kind)
        };
        // Queue independent shared expert before the device-side arrival wait.
        self.up_down(layer, wave, false)?;
        let r = &self.ranks[0];
        let landed = self.exchange.land(
            self.link
                .as_mut()
                .context("Ergo remote owner absent")?
                .exchange()?,
            sent,
            r.raw(),
        )?;
        ensure!(landed.rows == rows, "Ergo routed partial rows differ");
        let combine = if kind == ExpertV2SourceKind::Prefill {
            &self.prefill_combine
        } else {
            &self.decode_combine
        }
        .as_ref()
        .context("Ergo remote combine absent")?;
        let scale = r.weights.layers.get(layer).context("Ergo routed layer outside mounted weights")?
            .operands.get("moe.expert_output_norm")
            .context("Ergo mounted routed layer missing expert output norm")?.buffer;
        let routed = r.p("routed_out", wave)?;
        r.device().run(|| unsafe {
            combine.launch(
                &TpCombineBatch {
                    ranks: landed.ranks,
                    region_rows: rows,
                    rows,
                    rank_regions: landed.rank_regions,
                    row_map: landed.row_map,
                    ids: r.p("route_ids", wave)?,
                    weights: r.p("route_weights", wave)?,
                    scale,
                    out: routed,
                },
                r.raw(),
            )
        })?;
        self.exchange.consumed(
            self.link
                .as_mut()
                .context("Ergo remote owner absent")?
                .exchange()?,
            landed,
            r.raw(),
        )?;
        self.finish_moe(layer, wave, rows)
    }

    fn local_moe(&mut self, layer: usize, wave: usize) -> Result<()> {
        ensure!(
            (1..=self.onboarded).contains(&layer),
            "Ergo local routed layer outside mounted arena"
        );
        self.up_down(layer, wave, false)?;
        let rows = self.work(wave)?.rows;
        let r = &self.ranks[0];
        self.segment(0, layer, wave, Section::Route, || {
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
        if let Some(peer) = &self.peer {
            // Only rank zero decides routes, both shards consume the same IDs.
            self.direct(peer, wave, "route_ids", rows * self.cfg.topk * 4)?;
        }
        for (i, rank) in self.ranks.iter().enumerate() {
            self.segment(i, layer, wave, Section::LocalExperts, || {
                self.local[i].enqueue(
                    layer,
                    rows,
                    rank.p("normed", wave)?,
                    rank.p("route_ids", wave)?,
                    rank.raw(),
                )
            })?;
        }
        if let Some(peer) = &self.peer {
            const PARTIAL: usize = 4;
            // Rank zero's previous consumer is complete before rank one's
            // single receive slot is written again. Both rank streams retain
            // the immutable weights and partial buffers through this meet.
            peer.signal(0, PARTIAL)?;
            peer.wait(1, PARTIAL)?;
            peer.push(
                1,
                PARTIAL,
                self.local[1].output().ptr,
                rows * self.cfg.topk * self.cfg.hidden * 2,
            )?;
            peer.wait(0, PARTIAL)?;
        }
        let (rank_regions, row_map) = self.exchange.local_tables(rows, self.local.len())?;
        let scale = r.weights.layers.get(layer).context("Ergo routed layer outside mounted weights")?
            .operands.get("moe.expert_output_norm")
            .context("Ergo mounted routed layer missing expert output norm")?.buffer;
        let combine = self
            .local_combine
            .as_ref()
            .context("Ergo local combine absent")?;
        r.device().run(|| unsafe {
            combine.launch(
                &TpCombineBatch {
                    ranks: self.local.len(),
                    rows,
                    region_rows: rows,
                    rank_regions,
                    row_map,
                    ids: r.p("route_ids", wave)?,
                    weights: r.p("route_weights", wave)?,
                    scale,
                    out: r.p("routed_out", wave)?,
                },
                r.raw(),
            )
        })?;
        self.finish_moe(layer, wave, rows)
    }

    fn finish_moe(&self, layer: usize, wave: usize, rows: usize) -> Result<()> {
        if let Some(peer) = &self.peer {
            self.direct(peer, wave, "routed_out", rows * self.cfg.hidden * 2)?;
        }
        for (i, r) in self.ranks.iter().enumerate() {
            self.segment(i, layer, wave, Section::Residual, || {
                let hidden = r.p("hidden", wave)?;
                let residual = r.p("residual", wave)?;
                let moe = r.p("moe", wave)?;
                r.core.add_shared(
                    &r.weights,
                    layer,
                    rows,
                    r.p("shared_out", wave)?,
                    r.p("routed_out", wave)?,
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
            })?;
        }
        Ok(())
    }
    fn logits(&self, wave: usize, range: Range<usize>) -> Result<DeviceLogits> {
        ensure!(
            !range.is_empty()
                && range.end <= self.work(wave)?.rows
                && range.len() <= self.shape.decode_rows,
            "Ergo head batch extent"
        );
        let r = self.ranks.last().context("Ergo head rank")?;
        let residual = view(
            r.p("residual", wave)?,
            range.start * self.cfg.hidden * 4,
            range.len() * self.cfg.hidden * 4,
        )?;
        let norm = r.p("normed", wave)?;
        let out = view(self.head.buffer, 0, range.len() * self.cfg.vocab_size * 4)?;
        self.segment(
            self.ranks.len() - 1,
            self.cfg.layers,
            wave,
            Section::Head,
            || {
                r.core
                    .final_norm(&r.weights, range.len(), residual, norm, r.raw())?;
                r.core.project(
                    &r.weights,
                    0,
                    ProjectionId::Head,
                    range.len(),
                    norm,
                    out,
                    r.raw(),
                )
            },
        )?;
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
        ensure!(!self.stopped, "Ergo engine retired");
        if let Some(peer) = &self.peer {
            peer.require_live()?
        }
        if self.link.is_some() {
            crate::shared::spark_waves::healthy()?;
        }
        Ok(())
    }
    fn shutdown(&mut self) -> Result<()> {
        if self.stopped {
            return Ok(());
        }
        self.stopped = true;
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
        for rank in &self.ranks {
            rank.stream.drain()?;
        }
        if let Some(link) = &mut self.link {
            link.terminal_drain_copies()?;
            link.terminal_release()?;
        }
        if let Some(graphs) = &mut self.graphs {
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
    fn cancel(&mut self, _: &Placement) -> Result<()> {
        self.complete()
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
    fn begin_prefill_unit(&mut self, unit: &Unit, p: &Placement, tokens: &[u32]) -> Result<()> {
        let s = Sequence {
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
        self.logits(unit.slot, rows)
    }
    fn commit_unit(&mut self, unit: &Unit) -> Result<()> {
        ensure!(
            self.works[unit.slot].take().is_some(),
            "Ergo unit already retired"
        );
        Ok(())
    }
    fn verify(
        &mut self,
        sequences: &[(&mut Placement, &[u32])],
        mode: VerifyMode,
    ) -> Result<DeviceLogits> {
        let metadata: Vec<_> = sequences
            .iter()
            .map(|(p, t)| Sequence {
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
        ensure!(
            !self.graph_active,
            "Ergo previous graph cycle not completed"
        );
        self.graph_active = self.graphs.is_some() && !mode.eager();
        if self.graph_active {
            // SAFETY: the joined rank streams and banks are live and exclusive.
            unsafe {
                self.graphs
                    .as_mut()
                    .context("Ergo graph owner absent")?
                    .begin(crate::shared::decode_graph::device::Cycle::Decode)?;
            }
        }
        self.begin(
            0,
            self.step.decode_bank(),
            &metadata,
            &tokens,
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
        let head = self.logits(0, 0..tokens.len())?;
        self.works[0].take();
        Ok(head)
    }
    fn accept(&mut self, verified: &[Verified<'_, Placement, NoDraft, ()>]) -> Result<()> {
        // No data copy at acceptance: appended speculative rows occupy the
        // reserved 64-row ring tail and remain invisible past logical len.
        ensure!(
            verified.iter().all(|v| v.rows.len() <= 64),
            "Ergo accept exceeds reserved rollback tail"
        );
        Ok(())
    }
    fn complete(&mut self) -> Result<()> {
        ensure!(
            self.works.iter().all(Option::is_none),
            "Ergo completion with live units"
        );
        if self.graph_active {
            // SAFETY: all accepted rank operations have been submitted;
            // the final graph event reports one joined outer cycle.
            unsafe {
                self.graphs
                    .as_mut()
                    .context("Ergo graph owner absent")?
                    .complete()?;
            }
            self.graph_active = false;
        }
        for r in &self.ranks {
            r.stream.drain()?
        }
        Ok(())
    }
}
impl Drop for Mounted<'_, '_> {
    fn drop(&mut self) {
        crate::shared::decode_graph::fatal_drain(self.shutdown(), "Ergo mounted owner drop");
    }
}
