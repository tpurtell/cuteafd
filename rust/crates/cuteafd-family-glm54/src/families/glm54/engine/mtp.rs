//! Native draft iteration, from input fusion to vocabulary logits. The scheduler's exclusive
//! host borrow covers every step of a chain, so no target work can overwrite shared top-k.
use super::*;
mod cache;
mod graphs;
use graphs::Step;
use super::super::graphs::Pass;
use crate::shared::decode_graph::device::Cycle;
use cache::update_ops;
use cuteafd_engine::media::MediaChunk;
use crate::shared::{speculation::nextn::driver::{self, Catchup, Input}, token_io::{DeviceLogits, RowSelect, SelectBatch, TokenSelector}, vision::still};
use super::super::schedule::{Kernel, Matrix};
use crate::shared::memory::device::copy_device_ordered;
use super::super::{weights::mtp::MtpWeights, host::Host, schedule::Weight, owners};
use crate::shared::experts::rtx::{combine::{ExchangeDtype, FusedCombine}, exl3::{Exl3Lane, Exl3Tp2Weights},
    ExpertInput, Routes, RtxExpertLayer};
use cuteafd_loader_glm54::families::glm54::catalog::{layer_tensor, Operand};
use cuteafd_ffi::draft_projection::DraftProjections;
use cuteafd_loader_glm54::families::glm54::Glm54Inputs;
use cuteafd_loader_placement::placement::planner::{Location, ResolvedPlan};

struct Bank<'a> {
    core: Weights<'a>,
    experts: RefCell<Exl3Lane<'a>>,
    combine: FusedCombine<'a>,
    bms: Option<bms::Draft<'a>>,
    records: Rc<Allocation<'a>>,
    keys: Rc<Allocation<'a>>,
}

/// Same physical page IDs and parity as the target. The pending hidden is private to
/// each request and copied into its mark, even when its last page is full.
#[derive(Clone)]
pub(crate) struct MtpCache<'a> {
    pub banks: Vec<[Rc<Allocation<'a>>; 2]>,
    pub open: Option<OpenPages<'a>>,
    pub pending: Rc<Allocation<'a>>,
    pub slots: usize,
    pub pitch: usize,
}

pub(super) struct Native<'a> {
    pending: Rc<Allocation<'a>>,
    slots: usize,
    depth: usize,
    update: Step,
    banks: Vec<Bank<'a>>,
    fusion: DraftProjections<'a>,
    first: Step,
    next: Step,
}

impl Native<'_> {
    pub(super) fn owners(&self, out: &mut Vec<Owner>) -> Result<()> {
        let devices = self.banks.iter().map(|b| b.records.device.id).collect::<Vec<_>>();
        let receipts = owners::mtp_experts(&devices, |inventory| {
            for (rank, bank) in self.banks.iter().enumerate() {
                bank.experts.borrow().allocation_receipts(inventory, &rank.to_string())?;
            }
            Ok(())
        })?;
        for (rank, bank) in self.banks.iter().enumerate() {
            let backing = bank.core.owner()?;
            ensure!(receipts.contains(&backing), "draft core and experts do not share their backing");
            for (name, allocation) in [("kv", &bank.records), ("index", &bank.keys)] {
                out.push(Owner::device(format!("glm54.mtp.{rank}.{name}"), allocation.raw_buffer()));
            }
        }
        if let Some(bms) = &self.banks[0].bms {
            out.push(Owner::device("glm54.mtp.0.open", bms.open.allocation().raw_buffer()));
        }
        out.push(Owner::device("glm54.mtp.0.pending", self.pending.raw_buffer()));
        out.extend(receipts);
        Ok(())
    }
}

impl<'a> Engine<'a> {
    /// Only after admission with admission::gather_mtp, before the runtime inventory is reconciled.
    pub fn load_mtp(&mut self, programs: &'a Programs<'a>, launch: &Launch, inputs: &Glm54Inputs, solved: &ResolvedPlan,
        policy: crate::shared::draft::length::DraftLength) -> Result<()> {
        ensure!(self.mtp.is_none() && self.graphs.is_none() && self.cfg == inputs.cfg, "incompatible native MTP launch");
        let devices = self.gpus.iter().map(|gpu| gpu.stream.device).collect::<Vec<_>>();
        let plan = inputs.native_draft().context("native MTP is not planned")?;
        ensure!(plan.workspace.rows == self.layout.decode_rows, "native draft rows changed");
        ensure!(self.cfg.kv_cache.is_bms() == plan.open.is_some(), "native MTP staging mismatch");
        for rank in 0..devices.len() {
            for (name, bytes) in plan.expert_allocations() {
                let id = format!("glm54.mtp.{rank}.{name}");
                ensure!(solved.facts.allocations.iter().any(|a| a.id == id && a.bytes == bytes
                    && a.location == Location::coordinator(rank as u8) && a.view.is_none()), "{id} was not admitted");
            }
        }
        let h = self.cfg.hidden;
        ensure!(solved.facts.allocations.iter().any(|a| a.id == "glm54.mtp.0.pending" && a.bytes == plan.pending_bytes as u64
            && a.location == Location::coordinator(0) && a.view.is_none()), "native draft pending rows were not admitted");
        let pending = Rc::new(Allocation::new(devices[0], plan.pending_bytes, Tag::drafter_kv("glm54/mtp"))?);
        let fusion = devices[0].run(|| Ok(DraftProjections::load_base_only(programs, &[(2*h, h)], self.layout.decode_rows)?))?;
        let weights = MtpWeights::load(&devices, launch, inputs, solved)?;
        let banks = weights.into_iter().enumerate().map(|(rank, weights)| {
            let layout = &self.gpus[rank].cache.layout;
            let allocate = |name, bytes: usize| {
                let bytes = bytes.next_multiple_of(SM120_ALLOCATION_GRANULARITY_BYTES as usize);
                let id = format!("glm54.mtp.{rank}.{name}");
                ensure!(solved.facts.allocations.iter().any(|a| a.id == id && a.bytes == bytes as u64
                    && a.location == Location::coordinator(rank as u8) && a.view.is_none()), "{id} was not admitted");
                Allocation::new(devices[rank], bytes, Tag::drafter_kv("glm54/mtp")).map(Rc::new)
            };
            let package = launch.bank.card_dir();
            let mtp = Exl3Tp2Weights::appended_draft(devices[rank], &launch.view, &package, &plan.ranks[rank].experts,
                weights.experts, plan.workspace)?;
            let experts = RefCell::new(Exl3Lane::new(mtp.execution()?, &self.gpus[rank].stream));
            let combine = devices[rank].run(|| FusedCombine::new(devices[rank].library, ExchangeDtype::Bf16))?;
            let records = allocate("kv", layout.bank(0).len())?;
            let bms = plan.open.map(|staging| {
                let bytes = staging.bytes().map_err(|error| anyhow::anyhow!("{error:?}"))?;
                ensure!(devices.len() == 1 && solved.facts.allocations.iter().any(|a| a.id == "glm54.mtp.0.open"
                    && a.bytes == bytes && a.location == Location::coordinator(0) && a.view.is_none()), "native MTP open pages were not admitted");
                bms::Draft::bind(self.lead().bms.as_ref().context("missing target BMS")?, &self.lead().stream, programs, &self.cfg, layout,
                    self.prefill_rows, staging, records.clone())
            }).transpose()?;
            Ok(Bank { core: weights.core, experts, combine, records, bms, keys: allocate("index", layout.index_bank(0).len())? })
        }).collect::<Result<_>>()?;
        let front = |reuse| Schedule::mtp_step(&self.cfg, devices.len() == 2, reuse);
        let first = front(false);
        let update = update_ops(&first)?;
        self.mtp = Some(Native { banks, fusion, pending, slots: inputs.shape.sequences, depth: policy.effective(plan.depth),
            first: Step::new(Pass::First, first), next: Step::new(Pass::Reuse, front(true)), update: Step::new(Pass::Update, update) });
        Ok(())
    }

    pub(crate) fn has_mtp(&self) -> bool { self.mtp.is_some() }

    pub(crate) fn mtp_depth(&self) -> Option<usize> { self.mtp.as_ref().map(|native| native.depth) }

    pub(crate) fn mtp_cache(&self) -> Option<MtpCache<'a>> {
        self.mtp.as_ref().map(|native| MtpCache {
            banks: native.banks.iter().map(|b| [b.records.clone(), b.keys.clone()]).collect(),
            open: native.banks[0].bms.as_ref().map(|bms| bms.open.clone()),
            pending: native.pending.clone(), slots: native.slots, pitch: self.cfg.hidden * 2 })
    }

    fn mtp_frame(&self, spans: &[Span<'_>], live: usize, reuse: bool) -> Result<Frame> {
        let bucket = self.bucket(live);
        let geometry = WindowPages::new(&self.cfg, self.gpus.len());
        let tables = (0..self.gpus.len()).map(|rank| StepTables::mtp(&self.layout, geometry, spans, bucket, rank)).collect::<Result<_>>()?;
        self.count_rows(live, bucket)?;
        // Provisional rows must never overwrite BF16 staging, even across a page boundary.
        if let Some(bms) = &self.lead().bms { self.lead().upload(bms.pages.slots(true)?, bytes(&vec![-1i32; bucket]))?; }
        self.upload_frame(Frame { wave: 0, route: self.decode_route, tables, gathered: None, seals: None }, reuse)
    }

    /// Each span starts at the pending position and covers the requested depth.
    /// Process longest chains first so each later step reads exactly a prefix of
    /// both ranks' original top-k rows, local lengths and hidden feedback.
    pub(crate) fn mtp_chain(&self, host: &Host<'a>, spans: &[Span<'_>], anchors: &[u32],
        selector: &mut TokenSelector<'_>) -> Result<Vec<Vec<u32>>> {
        let native = self.mtp.as_ref().context("missing native MTP")?;
        let order = chain_order(spans, self.layout.decode_rows, native.depth)?;
        ensure!(anchors.len() == spans.len() && spans.iter().all(|s| s.slot < native.slots
            && s.start.checked_add(s.rows).is_some_and(|end| end <= self.layout.context && end.div_ceil(PAGE_ROWS) <= s.pages.len())),
            "native MTP outside request reservation");
        let mut out = vec![Vec::new(); spans.len()];
        let mut tokens: Vec<_> = order.iter().map(|&i| anchors[i]).collect();
        let lead = self.lead();
        let feedback = self.buffer(0, 0, Buf::CycleInput)?;
        lead.stream.device.run(|| {
            for (row, &i) in order.iter().enumerate() {
                self.copy_hidden(feedback, row, native.pending.buffer, spans[i].slot, 1)?;
            }
            Ok(())
        })?;
        for step in 0..spans[order[0]].rows {
            let live = order.partition_point(|&i| spans[i].rows > step);
            let rows: Vec<_> = order[..live].iter().map(|&i| Span { start: spans[i].start + step, rows: 1, ..spans[i] }).collect();
            let frame = self.mtp_frame(&rows, live, step > 0)?;
            lead.stream.device.run(|| native.fuse(self, 0, &tokens[..live], &frame.tables[0].positions[..live], &MediaChunk::default()))?;
            let pass = if step == 0 { &native.first } else { &native.next };
            pass.run(self, native, &frame, Cycle::Decode, || {
                let normalized = self.buffer(0, 0, Buf::Input)?;
                let next = order[..live].partition_point(|&i| spans[i].rows > step + 1);
                if next > 0 { self.copy_hidden(feedback, 0, normalized, 0, next)?; }
                host.project(self, normalized, self.logits()?, live, lead.stream.raw)
            })?;
            let vocab = self.cfg.vocab_size;
            let logits = DeviceLogits { ptr: self.logits()?.ptr, rows: live, vocab, stride: vocab, stream: lead.stream.raw, greedy: None };
            let batch = SelectBatch { rows: rows.iter().map(|s| RowSelect {
                sampling: cuteafd_core::TargetSamplingParams::greedy(), position: (s.start + 2) as u64,
                mask: None, logprob: false }).collect() };
            let selected = selector.select(&logits, &batch)?;
            ensure!(selected.len() == live, "native MTP selector row mismatch");
            for (row, selected) in selected.into_iter().enumerate() {
                // A non-finite draft only truncates that member. Its later feedback is ignored.
                if let Ok(token) = selected {
                    tokens[row] = token.token;
                    let proposal = &mut out[order[row]];
                    if proposal.len() == step { proposal.push(token.token); }
                }
            }
        }
        Ok(out)
    }
}

fn chain_order(spans: &[Span<'_>], capacity: usize, depth: usize) -> Result<Vec<usize>> {
    let mut slots = std::collections::BTreeSet::new();
    ensure!(!spans.is_empty() && spans.len() <= capacity && spans.iter().all(|s| slots.insert(s.slot) && (1..=depth).contains(&s.rows)),
        "invalid native MTP depth, slot or batch size");
    let mut order: Vec<_> = (0..spans.len()).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(spans[i].rows));
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_glm54::families::glm54::testing;

    #[test]
    fn native_mtp_mixed_depths_retain_their_step_zero_row() -> Result<()> {
        let rope = cuteafd_loader_io::media::rope::RopePositions::default();
        let mut spans: Vec<_> = [1, 4, 1, 2].into_iter().enumerate().map(|(slot, rows)|
            Span { slot, rows, start: 30, pages: &[0], rope: &rope }).collect();
        let order = chain_order(&spans, 4, 4)?;
        assert_eq!(order, [1, 3, 0, 2]);
        assert_eq!([0, 1, 2, 3].map(|step| order.partition_point(|&i| spans[i].rows > step)), [4, 2, 1, 1]);
        assert!(chain_order(&[], 4, 4).is_err() && chain_order(&spans, 3, 4).is_err() && chain_order(&spans, 4, 3).is_err());
        spans[3].slot = 0;
        assert!(chain_order(&spans, 4, 4).is_err());
        Ok(())
    }

    #[test]
    fn native_mtp_reuses_step_zero_but_still_writes_latent_kv() -> Result<()> {
        let cfg = GlmLoopConfig::from_hf(&testing::config())?;
        for pair in [false, true] {
            for reuse in [false, true] {
                let ops = Schedule::mtp_step(&cfg, pair, reuse);
                let count = |k| ops.iter().filter(|op| matches!(op, Op::Program { kernel, .. } if *kernel == k)).count();
                assert_eq!(count(Kernel::IndexPost), usize::from(!reuse));
                assert_eq!(count(Kernel::IndexTopk), usize::from(!reuse && !pair));
                assert_eq!(count(Kernel::ScoredTopk), usize::from(!reuse && pair));
                assert_eq!(count(Kernel::Merge), usize::from(!reuse && pair));
                assert_eq!(count(Kernel::RankPack), 1);
                assert_eq!(count(Kernel::RouterScores), 1);
                assert_eq!(count(Kernel::Attention) + count(Kernel::Combine), 1);
                assert!(ops.iter().any(|op| matches!(op, Op::Project { layer: 78, matrix: Matrix::QA, .. })));
                assert_eq!(count(Kernel::ExpertInput), 1);
                assert_eq!(count(Kernel::SwigluShared), 1);
                assert_eq!(count(Kernel::Norm), 3);
                assert_eq!(ops.iter().filter(|op| matches!(op, Op::LandExperts { physical: 78, .. })).count(), 1);
                assert!(matches!(ops.last(), Some(Op::Head)));
                assert!(!ops.iter().any(|op| matches!(op, Op::Embed | Op::Tap { .. })));
                for op in ops {
                    if let Op::Program { kernel: Kernel::Attention | Kernel::Partial(_), pointers, .. } = op {
                        assert!(pointers.contains(&("indices", Buf::Topk)));
                        assert!(pointers.contains(&("lengths", Buf::TopkLengths)));
                    }
                }
            }
        }
        Ok(())
    }
}

impl<'a> Bank<'a> {
    fn local(&self, engine: &Engine<'a>, gpu: &Gpu<'a>, frame: &Frame, op: &Op) -> Result<()> {
        engine.local_with(gpu, frame, op, &self.core, |buf| match buf {
            Buf::Weight(Weight::FinalNorm) => self.core.buffer(&layer_tensor(&engine.cfg, engine.cfg.layers, Operand::DraftHeadNorm)),
            Buf::Weight(weight) => self.core.weight(weight),
            Buf::OpenRows(0) => self.bms.as_ref().context("missing native BMS page")?.open.bank(0),
            Buf::OpenRows(_) => bail!("unexpected MTP open bank"),
            Buf::Records(0) => Ok(self.records.buffer),
            Buf::IndexKeys(0) => Ok(self.keys.buffer),
            Buf::Records(_) | Buf::IndexKeys(_) => bail!("unexpected MTP cache bank"),
            _ => engine.buffer(gpu.rank.gpu, 0, buf),
        })
    }

    fn land(&self, gpu: &Gpu<'_>, call: ExpertCall, hidden: usize) -> Result<()> {
        let mut experts = self.experts.borrow_mut();
        let routes = Routes { ids: call.route_ids.ptr, weights: call.route_weights.ptr };
        let stream = gpu.stream.raw;
        // SAFETY: the router, quantizer and shared expert have written these planes on
        // this rank's stream. The lane owns its FP32 output and the stream through drain.
        unsafe {
            experts.enqueue(call.physical, call.rows, ExpertInput::Fp8K32(call.input.ptr), routes, stream, &mut || ())?;
            self.combine.partial(experts.output().cast(), call.shared.ptr.cast(), call.out.ptr, call.rows, hidden, stream)
        }
    }
}

impl Native<'_> {
    /// All temporary planes precede their first attention use. The cycle input is free for
    /// recycling because a native draft has no loop boundary.
    fn fuse(&self, engine: &Engine<'_>, first: usize, tokens: &[u32], positions: &[i64], media: &MediaChunk) -> Result<()> {
        let gpu = engine.lead();
        let stream = gpu.stream.raw;
        let library = gpu.stream.device.library;
        let cfg = &engine.cfg;
        let (rows, h, pitch) = (tokens.len(), cfg.hidden, cfg.hidden * 2);
        let plane = |buf| view(engine.buffer(0, 0, buf)?, 0, rows * pitch);
        let embedding = plane(Buf::Input)?;
        let previous = view(engine.buffer(0, 0, Buf::CycleInput)?, first * pitch, rows * pitch)?;
        let normalized = plane(Buf::Delta)?;
        let hidden = plane(Buf::Hidden)?;
        let joined = view(engine.buffer(0, 0, Buf::Attention)?, 0, rows * 2 * pitch)?;
        let weight = |operand| self.banks[0].core.buffer(&layer_tensor(cfg, cfg.layers, operand));
        gpu.weights.embedding()?.embed(tokens, gpu.wave_buffer(0, "ids")?, 1, embedding, stream)?;
        still::inject(&gpu.stream, media, normalized, gpu.wave_buffer(0, "select")?, embedding, rows, h)?;
        for (row, &pos) in positions.iter().enumerate() {
            if pos == 0 {
                // SAFETY: the embedding is a private copy, written earlier on this stream.
                unsafe { library.cuda_zero_bytes_async(view(embedding, row*pitch, pitch)?, pitch, stream)?; }
            }
        }
        for (offset, source, norm) in [(0, embedding, Operand::DraftEmbeddingNorm), (pitch, previous, Operand::DraftHiddenNorm)] {
            let half = view(joined, offset, joined.bytes - offset)?;
            // SAFETY: the normalized rows and both source planes are disjoint. The pitched
            // copy writes one half of each BF16 row before the next norm reuses Delta.
            unsafe {
                library.glm_dflash_rmsnorm(source.ptr, weight(norm)?.ptr, normalized.ptr, rows, h, cfg.rms_norm_eps as f32, stream)?;
                library.copy_d2d_2d_async(half, pitch*2, normalized, pitch, pitch, rows, stream)?;
            }
        }
        // SAFETY: the checked BF16 join and hidden are distinct. The catalog checks [H,2H]
        // and the engine owns all three allocations through stream completion.
        unsafe { self.fusion.launch_checked(joined.ptr, weight(Operand::DraftInput)?.ptr, hidden, rows, 2*h, h, stream)?; }
        Ok(())
    }
}
