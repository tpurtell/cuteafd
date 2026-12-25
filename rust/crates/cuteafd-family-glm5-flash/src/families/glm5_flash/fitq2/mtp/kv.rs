//! Single-rank NoPE draft records. The target's slot and record arenas are never borrowed.
use super::super::super::engine::{DECODE_ROWS, SPARSE_TOPK};
use super::super::DraftBank;
use super::router::Router;
use super::*;
use crate::shared::experts::rtx::{
    ExchangeDtype, ExpertInput, FusedCombine, Routes, RtxExpertLayer, exl3::Exl3Tp2,
};
use crate::shared::memory::weight_arena::DeviceArena;
use cuteafd_core::PhysicalKvLayout;
use cuteafd_core::coordinator_programs::{AttentionReductionPlan, attention_plan_scratch};
use cuteafd_ffi::programs::{Program, Scalar};
use std::path::{Path, PathBuf};

const KV: &str = "glmf/draft/mtp/records";
const WORK: &str = "glmf/draft/mtp/rank-norm";

// Reuse the reader/UV scratch after o_proj. The family SwiGLU stage
// packs gate and up into a separate, export-sized scratch operand.
struct SharedLayout {
    plane: usize,
    packed: usize,
    bytes: usize,
}

impl SharedLayout {
    fn new(rows: usize, inter: usize, packed: usize) -> Result<Self> {
        let plane = rows
            .checked_mul(inter)
            .and_then(|n| n.checked_mul(2))
            .filter(|&n| n > 0 && inter.is_multiple_of(8))
            .context("invalid MTP shared FFN plane")?;
        ensure!(packed / 2 >= plane, "short MTP SwiGLU scratch");
        let bytes = plane
            .checked_mul(3)
            .and_then(|n| n.checked_add(packed))
            .context("MTP shared FFN workspace overflow")?;
        Ok(Self {
            plane,
            packed,
            bytes,
        })
    }

    fn views(&self, buffer: Buffer) -> Result<[Buffer; 4]> {
        Ok([
            view(buffer, 0, self.plane)?,
            view(buffer, self.plane, self.plane)?,
            view(buffer, 2 * self.plane, self.plane)?,
            view(buffer, 3 * self.plane, self.packed)?,
        ])
    }
}

struct SharedFfn<'a> {
    layout: SharedLayout,
    add: cuteafd_ffi::Bf16Add<'a>,
    swiglu: Program<'a>,
}

struct Storage {
    kv: WeightArenaLayout,
    work: WeightArenaLayout,
    capacity: usize,
    records: usize,
    index: Option<[usize; 2]>,
    slots: usize,
    indices: usize,
    lengths: usize,
    dense_limit: usize,
    q: usize,
    scratch: usize,
    query: usize,
    pitches: [usize; 3],
}

impl Storage {
    fn dense_limit(cfg: &GlmNextConfig) -> Result<usize> {
        cfg.index_kpool
            .checked_sub(1)
            .and_then(|tail| cfg.index_topk.checked_add(tail))
            .filter(|&n| cfg.index_topk > 0 && n <= SPARSE_TOPK)
            .context("invalid MTP dense selection limit")
    }

    fn plan(
        cfg: &GlmNextConfig,
        capacity: usize,
        rows: usize,
        scratch: usize,
        reduction: usize,
    ) -> Result<Self> {
        cfg.kv_cache.format().nope()?;
        ensure!(
            !cfg.kv_cache.is_bms(),
            "MTP BMS needs a staging and seal owner"
        );
        ensure!(
            cfg.kv_lora_rank == cuteafd_core::MLA_LATENT_DIMS,
            "invalid MTP NoPE latent width"
        );
        let page = cuteafd_core::KV_BMS_SEAL_ROWS;
        ensure!(
            rows > 0
                && capacity >= rows
                && capacity.is_multiple_of(page)
                && i32::try_from(capacity - 1).is_ok(),
            "invalid MTP record capacity"
        );
        let dense_limit = Self::dense_limit(cfg)?;
        let lengths = rows
            .checked_mul(size_of::<i32>())
            .context("MTP lengths overflow")?;
        let indices = lengths
            .checked_mul(SPARSE_TOPK)
            .context("MTP indices overflow")?;
        let records = (capacity / page)
            .checked_mul(cfg.records_bytes(page))
            .context("MTP KV overflow")?;
        let mut persistent = vec![("records".into(), records)];
        let index = if capacity > dense_limit {
            let [keys, pools] = index::cache_bytes(capacity)?;
            persistent.extend([("token_keys".into(), keys), ("pool_keys".into(), pools)]);
            Some([keys, pools])
        } else {
            None
        };
        let slots = rows
            .checked_mul(size_of::<i64>() * if index.is_some() { 3 } else { 1 })
            .context("MTP slot overflow")?;
        let q = rows
            .checked_mul(cfg.q_lora_rank)
            .and_then(|n| n.checked_mul(2))
            .context("MTP query overflow")?;
        ensure!(
            q.checked_add(
                rows.checked_mul(cfg.kv_lora_rank * 2)
                    .context("MTP KV rank overflow")?
            )
            .is_some_and(|n| n <= scratch),
            "short MTP rank scratch"
        );
        let pitch = |width: usize| {
            cfg.heads
                .checked_mul(width)
                .and_then(|n| n.checked_mul(2))
                .filter(|&n| n > 0)
                .context("invalid MTP head width")
        };
        let pitches = [
            pitch(cfg.qk_nope_dim)?,
            pitch(cfg.kv_lora_rank)?,
            pitch(cfg.v_head_dim)?,
        ];
        // Rank normalization, Q-B, the reader and UV use this plane in stream order.
        let scratch = scratch.max(reduction).max(
            rows.checked_mul(pitches[0].max(pitches[2]))
                .context("MTP head plane overflow")?,
        );
        let query = rows
            .checked_mul(pitches[1])
            .context("MTP absorbed query overflow")?;
        // Query stages one BF16 embedding per active row. The equally sized
        // latent plane stages the retained feedback row on chained steps.
        ensure!(pitches[1] / 2 >= cfg.hidden, "short MTP embedding plane");
        Ok(Self {
            pitches,
            query,
            kv: WeightArenaLayout::new(KV, persistent)?,
            index,
            work: WeightArenaLayout::new(
                WORK,
                [
                    ("slots".into(), slots),
                    ("q_resid".into(), q),
                    ("scratch".into(), scratch),
                    ("query".into(), query),
                    ("latent".into(), query),
                    ("indices".into(), indices),
                    ("lengths".into(), lengths),
                ],
            )?,
            capacity,
            records,
            dense_limit,
            indices,
            lengths,
            slots,
            q,
            scratch,
        })
    }

    fn bind<'a>(self, device: Device<'a>, kv: usize, work: usize) -> Result<Buffers<'a>> {
        ensure!(
            self.kv.bytes() == kv && self.work.bytes() == work,
            "MTP writer admission mismatch"
        );
        device.run(|| {
            let records = DeviceArena::new(device, self.kv, ArenaTag::drafter_kv(KV))?;
            let arena =
                workspace_arena(device.library, self.work, ArenaTag::drafter_workspace(WORK))?;
            Ok(Buffers {
                capacity: self.capacity,
                pitches: self.pitches,
                history: History::new(self.dense_limit, self.lengths / 4),
                latent: arena.view("latent", self.query)?,
                indices: arena.view("indices", self.indices)?,
                lengths: arena.view("lengths", self.lengths)?,
                query: arena.view("query", self.query)?,
                index: match self.index {
                    Some([keys, pools]) => Some([
                        records.view("token_keys", keys)?,
                        records.view("pool_keys", pools)?,
                    ]),
                    None => None,
                },
                records: records.view("records", self.records)?,
                slots: arena.view("slots", self.slots)?,
                q: arena.view("q_resid", self.q)?,
                scratch: arena.view("scratch", self.scratch)?,
            })
        })
    }
}

struct Buffers<'a> {
    capacity: usize,
    records: Allocation<'a>,
    index: Option<[Allocation<'a>; 2]>,
    slots: Allocation<'a>,
    q: Allocation<'a>,
    scratch: Allocation<'a>,
    history: History,
    indices: Allocation<'a>,
    lengths: Allocation<'a>,
    latent: Allocation<'a>,
    query: Allocation<'a>,
    pitches: [usize; 3],
}

/// One causal sequence. Only a successfully queued launch extends the
/// initialized prefix. Rejected suffixes can be overwritten on the same stream.
struct History {
    slots: Vec<i32>,
    // Logical start of the last successful output. Equal to slots.len()
    // while no residual rows are live, including after a partial launch.
    feedback_start: usize,
    limit: usize,
    indices: Vec<i32>,
    lengths: Vec<i32>,
}

impl History {
    fn new(limit: usize, rows: usize) -> Self {
        Self {
            slots: Vec::with_capacity(limit),
            feedback_start: 0,
            limit,
            indices: vec![-1; rows * SPARSE_TOPK],
            lengths: vec![0; rows],
        }
    }

    fn feedback(&self, keep: usize, residual: Buffer, pitch: usize) -> Result<Buffer> {
        ensure!(
            self.feedback_start < keep && keep <= self.slots.len(),
            "MTP retained prefix has no live feedback row"
        );
        let row = keep - self.feedback_start - 1;
        view(
            residual,
            row.checked_mul(pitch)
                .context("MTP feedback offset overflow")?,
            pitch,
        )
    }

    fn begin(&mut self, keep: usize, writes: &[i64]) -> Result<()> {
        self.prepare(keep, writes)?;
        self.slots.truncate(keep);
        self.feedback_start = keep;
        Ok(())
    }

    fn prepare(&self, keep: usize, writes: &[i64]) -> Result<()> {
        ensure!(
            !writes.is_empty() && writes.len() <= self.lengths.len(),
            "invalid MTP history row count"
        );
        ensure!(keep <= self.slots.len(), "uninitialized MTP prefix");
        ensure!(
            writes.len() <= self.limit - keep,
            "sparse MTP history awaits device validation"
        );
        for &slot in writes {
            let slot = i32::try_from(slot)?;
            ensure!(
                !self.slots[..keep].contains(&slot),
                "MTP write aliases retained prefix"
            );
        }
        Ok(())
    }

    // Only the small-cache and scattered dense paths need a host expansion.
    fn dense_indices(&mut self, writes: &[i64]) -> Result<()> {
        let keep = self.slots.len();
        ensure!(
            keep + writes.len() <= SPARSE_TOPK,
            "MTP dense expansion overflow"
        );
        for row in 0..writes.len() {
            let indices = &mut self.indices[row * SPARSE_TOPK..][..SPARSE_TOPK];
            indices[..keep].copy_from_slice(&self.slots[..keep]);
            for (dst, &src) in indices[keep..].iter_mut().zip(&writes[..=row]) {
                *dst = src as i32;
            }
            let count = keep + row + 1;
            indices[count..].fill(-1);
            self.lengths[row] = count as i32;
        }
        Ok(())
    }
}

impl Buffers<'_> {
    fn head_views(&self, rows: usize) -> Result<[Buffer; 3]> {
        let active = |buffer, pitch| {
            view(
                buffer,
                0,
                rows.checked_mul(pitch).context("MTP head size overflow")?,
            )
        };
        Ok([
            active(self.scratch.buffer, self.pitches[0])?,
            active(self.query.buffer, self.pitches[1])?,
            active(self.scratch.buffer, self.pitches[2])?,
        ])
    }

    fn check_slots(&self, slots: &[i64]) -> Result<()> {
        ensure!(
            !slots.is_empty() && slots.len() <= self.history.lengths.len(),
            "MTP slot table length"
        );
        for (i, &slot) in slots.iter().enumerate() {
            ensure!(
                slot >= 0 && (slot as u64) < self.capacity as u64 && !slots[..i].contains(&slot),
                "invalid or repeated MTP write slot {slot}"
            );
        }
        Ok(())
    }
}

/// Physical charges for MLA, input and the separate RTX scratch and output.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MlaBytes {
    pub input: usize,
    pub records: usize,
    pub writer: usize,
    pub experts: [usize; 2],
}

pub struct MlaProjection<'w, 'a> {
    bank: &'w DraftBank<'a>,
    package: PathBuf,
    requests: [usize; 2],
    input: InputProjection<'w, 'a>,
    writer: Program<'a>,
    producer: Option<index::Producer<'a>>,
    absorb: Program<'a>,
    values: Program<'a>,
    shared: SharedFfn<'a>,
    router: Router<'a>,
    reader: Program<'a>,
    plan: AttentionReductionPlan,
    storage: Storage,
}

impl<'w, 'a> MlaProjection<'w, 'a> {
    /// Bind the family rank norms, private record writer, absorption and decode reader.
    pub fn load(
        weights: &'w DenseWeights<'a>,
        target: &'w DenseWeights<'a>,
        cfg: &GlmNextConfig,
        programs: &'a Programs<'a>,
        package: &Path,
        rows: usize,
        capacity: usize,
        request: Request,
    ) -> Result<Self> {
        let input = InputProjection::load(weights, target, cfg, programs, rows, request)?;
        Self::from_input(weights, input, cfg, programs, package, rows, capacity)
    }

    pub(super) fn from_input(
        weights: &'w DenseWeights<'a>,
        input: InputProjection<'w, 'a>,
        cfg: &GlmNextConfig,
        programs: &'a Programs<'a>,
        package: &Path,
        rows: usize,
        capacity: usize,
    ) -> Result<Self> {
        ensure!(
            cfg.kv_cache == programs.mla_record() && !cfg.kv_cache.is_bms(),
            "MTP requires matching non-BMS MLA programs"
        );
        let cap = super::super::super::engine::decode_cap(rows);
        let name = format!("glmf_stage_rank_norm_{cap}");
        let device = input.weights.input_norm.device;
        let bank = weights.mtp_routed.as_ref().context("missing NextN bank")?;
        ensure!(
            bank.device().id == device.id && std::ptr::eq(bank.device().library, device.library),
            "NextN bank and input device differ"
        );
        let requests = bank.requests_for(package, rows, input.routed_decode)?;
        let writer = device.run(|| {
            programs.program(
                &name,
                &[
                    "q_a",
                    "kv_a",
                    "q_a_norm",
                    "kv_a_norm",
                    "kv_slots",
                    "q_resid",
                    "kv_cache",
                    "scratch",
                ],
            )
        })?;
        let spec = writer.spec();
        let g = &spec.geometry;
        ensure!(
            spec.capacity_rows as usize >= rows
                && g["max_rows"] == spec.capacity_rows
                && spec.scalar_kinds == [b'i']
                && g["stage"] == "rank_norm"
                && g["index_topk"] == cfg.index_topk
                && g["index_kpool"] == cfg.index_kpool
                && g["q_lora_rank"] == cfg.q_lora_rank
                && g["kv_lora_rank"] == cfg.kv_lora_rank
                && g["norm_eps"].as_f64() == Some(cfg.rms_norm_eps)
                && g["page_rows"] == cuteafd_core::KV_BMS_SEAL_ROWS,
            "incompatible MTP {name} geometry"
        );
        let scratch = usize::try_from(
            *spec
                .scratch
                .get("scratch")
                .context("missing MTP rank scratch")?,
        )?;
        let name = format!("glmf_sparse_mla_decode_{cap}");
        let reader = device.run(|| {
            programs.program(
                &name,
                &["q", "kv_cache", "indices", "lengths", "out", "scratch"],
            )
        })?;
        let spec = reader.spec();
        let g = &spec.geometry;
        ensure!(
            spec.capacity_rows as usize >= rows
                && spec.scalar_kinds == [b'i', b'i']
                && g["route"] == "decode"
                && g["max_rows"] == spec.capacity_rows
                && g["heads"] == cfg.heads
                && g["topk"] == SPARSE_TOPK
                && g["softmax_scale"].as_f64() == Some((cfg.qk_nope_dim as f64).powf(-0.5)),
            "incompatible MTP {name} geometry"
        );
        // FP8 is the default export and omits the record metadata.
        for export in [writer.spec(), reader.spec()] {
            let geometry = &export.geometry;
            if cfg.kv_cache != cuteafd_core::MlaKvLayout::Fp8
                || geometry.get("kv_cache").is_some()
                || geometry.get("record_bytes").is_some()
            {
                cuteafd_core::coordinator_programs::mla_record::check_mla_record_geometry(
                    &export.name,
                    cfg.kv_cache,
                    geometry,
                )?;
            }
        }
        let plan = AttentionReductionPlan::new(DECODE_ROWS, None, None)?;
        let reduction = attention_plan_scratch(g, plan)?.context("missing MTP reader recipe")?;
        ensure!(reduction > 0, "empty MTP reader scratch");
        let inter = cfg.moe_intermediate;
        let name = format!("glmf_stage_swiglu_i{inter}_{cap}");
        let swiglu =
            device.run(|| programs.program(&name, &["gate", "up", "hidden", "scratch"]))?;
        let spec = swiglu.spec();
        let g = &spec.geometry;
        ensure!(
            spec.capacity_rows as usize >= rows
                && spec.scalar_kinds == [b'i']
                && g["max_rows"] == spec.capacity_rows
                && g["stage"] == "swiglu"
                && g["inter"] == inter
                && g["swiglu_limit"].as_f64() == Some(cfg.swiglu_limit),
            "incompatible MTP {name} geometry"
        );
        let packed = usize::try_from(
            *spec
                .scratch
                .get("scratch")
                .context("missing MTP SwiGLU scratch")?,
        )?;
        let layout = SharedLayout::new(rows, inter, packed)?;
        let router = Router::load(device, programs, cfg, rows)?;
        let producer = (capacity > Storage::dense_limit(cfg)?)
            .then(|| index::Producer::load(programs, cfg, &input.weights, rows, capacity, cap))
            .transpose()?;
        let storage = Storage::plan(
            cfg,
            capacity,
            rows,
            scratch,
            usize::try_from(reduction)?
                .max(layout.bytes)
                .max(router.bytes)
                .max(producer.as_ref().map_or(0, |p| p.scratch)),
        )?;
        let shared = SharedFfn {
            layout,
            add: device.library.bf16_add()?,
            swiglu,
        };
        let head_stage = |stage: &str, dim: &str, width: usize| -> Result<_> {
            let name = format!("glmf_stage_{stage}_{cap}");
            let program = device.run(|| programs.program(&name, &["a", "w", "out"]))?;
            let spec = program.spec();
            let g = &spec.geometry;
            ensure!(
                spec.capacity_rows as usize >= rows
                    && spec.scalar_kinds == [b'i']
                    && g["max_rows"] == spec.capacity_rows
                    && g["stage"] == stage
                    && g["heads"] == cfg.heads
                    && g["kv_lora_rank"] == cfg.kv_lora_rank
                    && g[dim] == width,
                "incompatible MTP {name} geometry"
            );
            Ok(program)
        };
        let absorb = head_stage("absorb", "qk_nope_dim", cfg.qk_nope_dim)?;
        let values = head_stage("values", "v_head_dim", cfg.v_head_dim)?;
        Ok(Self {
            bank,
            package: package.to_owned(),
            requests,
            reader,
            plan,
            absorb,
            values,
            shared,
            router,
            input,
            writer,
            producer,
            storage,
        })
    }

    pub fn bytes(&self) -> MlaBytes {
        MlaBytes {
            input: self.input.workspace_bytes(),
            records: self.storage.kv.bytes(),
            writer: self.storage.work.bytes(),
            experts: self.requests,
        }
    }

    /// Reserve the slot and history uploaders outside capture, before any queued lane work.
    pub fn bind<'s>(
        self,
        admitted: MlaBytes,
        stream: &'s Stream<'a>,
    ) -> Result<MlaLane<'s, 'w, 'a>> {
        ensure!(admitted == self.bytes(), "MTP MLA admission mismatch");
        let device = self.input.weights.input_norm.device;
        ensure!(
            device.id == stream.device.id && std::ptr::eq(device.library, stream.device.library),
            "MTP upload stream device mismatch"
        );
        let experts = self.bank.execution_for(
            &self.package,
            self.input.rows,
            admitted.experts,
            self.input.routed_decode,
        )?;
        let combine = FusedCombine::new(device.library, ExchangeDtype::Bf16)?;
        let input = self.input.bind(admitted.input)?;
        let buffers = self
            .storage
            .bind(device, admitted.records, admitted.writer)?;
        // SAFETY: fresh destination on this device, no queued users. The lane
        // borrows this stream for every upload and writer launch.
        device.run(|| unsafe {
            if let Some(producer) = &self.producer {
                let dst = producer.selection.upload_buffer(buffers.scratch.buffer)?;
                device.library.reserve_h2d_ordered(dst, stream.raw)?;
            }
            for dst in [&buffers.slots, &buffers.indices, &buffers.lengths] {
                device.library.reserve_h2d_ordered(dst.buffer, stream.raw)?;
            }
            Ok(())
        })?;
        Ok(MlaLane {
            experts,
            combine,
            layer: self.bank.layer(),
            stream,
            reader: self.reader,
            plan: self.plan,
            absorb: self.absorb,
            values: self.values,
            shared: self.shared,
            router: self.router,
            input,
            writer: self.writer,
            producer: self.producer,
            buffers,
        })
    }
}

pub struct MlaLane<'s, 'w, 'a> {
    stream: &'s Stream<'a>,
    layer: usize,
    experts: Exl3Tp2<'a>,
    combine: FusedCombine<'a>,
    input: InputLane<'w, 'a>,
    writer: Program<'a>,
    producer: Option<index::Producer<'a>>,
    absorb: Program<'a>,
    values: Program<'a>,
    shared: SharedFfn<'a>,
    router: Router<'a>,
    reader: Program<'a>,
    plan: AttentionReductionPlan,
    buffers: Buffers<'a>,
}

/// Views of the active rows, valid until the next lane launch.
pub struct NextNOutput {
    /// BF16 [rows, hidden] before shared_head.norm, for feedback.
    pub hidden: Buffer,
    /// FP32 [rows, vocab] from the target's resident head.
    pub logits: Buffer,
}

impl MlaLane<'_, '_, '_> {
    /// Only slots successfully written on this lane are initialized.
    pub fn records(&self) -> Buffer {
        self.buffers.records.buffer
    }

    /// Append one draft token using the last retained row from the preceding
    /// launch. Rolling back beyond its outputs requires a fresh target input.
    ///
    /// # Safety
    /// The token id, slot and stream requirements of [Self::launch] apply.
    /// Even an invalid slot can leave a staging copy queued. Keep the lane
    /// alive through completion on every error path.
    pub unsafe fn launch_feedback(
        &mut self,
        keep: usize,
        slot: i64,
        token_ids: Buffer,
    ) -> Result<NextNOutput> {
        let pitch = self.input.weights.mla_sizes(1)?[0];
        let source =
            self.buffers
                .history
                .feedback(keep, self.input.planes.residual.buffer, pitch)?;
        let target = view(self.buffers.latent.buffer, 0, pitch)?;
        let device = self.buffers.latent.device;
        // SAFETY: both planes belong to this lane. The preceding reader has
        // retired latent, and the head left the pre-norm residual intact.
        // Stage it before the embedding norm overwrites residual row zero.
        device.run(|| unsafe {
            device
                .library
                .copy_d2d_async(target, source, pitch, self.stream.raw)
        })?;
        // SAFETY: target is disjoint from InputLane. Its norm consumes the
        // staged row before the next reader writes latent on this stream.
        unsafe { self.launch(keep, &[slot], token_ids, target) }
    }

    /// Retain the first `keep` records from the previous step, then append
    /// consecutive rows in logical order. Consume both outputs on this stream
    /// before lane reuse. Use [Self::launch_feedback] for chained steps.
    /// A partial launch error retires the suffix, preserving only the prefix.
    ///
    /// # Safety
    /// Supply one in-vocabulary device U32 id per slot and aligned BF16 target
    /// rows. Keep inputs disjoint from the lane and weights, except for the
    /// internal feedback row staged in latent. Release builds trust device values
    /// (the native gather zero-fills invalid ids). Order producers on
    /// the bound stream. Use one serialized stream outside capture. Keep
    /// the lane and inputs alive through completion even on partial launch errors.
    /// The caller owns slot retirement and must order all readers before overwrite.
    pub unsafe fn launch(
        &mut self,
        keep: usize,
        slots: &[i64],
        token_ids: Buffer,
        target: Buffer,
    ) -> Result<NextNOutput> {
        let stream = self.stream;
        let b = &mut self.buffers;
        b.check_slots(slots)?;
        let rows = slots.len();
        let [q_b, query, values] = b.head_views(rows)?;
        let latent = view(b.latent.buffer, 0, query.bytes)?;
        let logits = view(
            self.input.planes.logits.buffer,
            0,
            self.input.weights.logits_bytes(rows)?,
        )?;
        let w = &self.input.weights;
        let embedding = w.embedding_view(rows, token_ids, query)?;
        // This eager-only lane runs outside capture. Check active IDs on the
        // producer stream before retiring any history or launching the gather.
        #[cfg(debug_assertions)]
        {
            let mut bytes = vec![0u8; rows * size_of::<u32>()];
            stream.copy_d2h(&mut bytes, token_ids)?;
            let vocab = w.head.shape[0];
            for (row, &raw) in bytes.as_chunks::<4>().0.iter().enumerate() {
                let id = u32::from_ne_bytes(raw);
                ensure!(
                    (id as usize) < vocab,
                    "MTP token id {id} at row {row} outside vocabulary of size {vocab}"
                );
            }
        }
        b.history.begin(keep, slots)?;
        let count = Scalar::I32(i32::try_from(rows)?);
        let device = w.input_norm.device;
        // SAFETY: input and query live on the producer. The TP2 target has
        // already enabled peer reads and retains the table through the drain.
        device.run(|| unsafe {
            match &w.embedding {
                Embedding::Local(table) => device.library.cuda_embed_gather_bf16_async(
                    table.buffer.ptr,
                    w.head.shape[0],
                    w.hidden,
                    token_ids.ptr,
                    std::ptr::null(),
                    rows,
                    1,
                    std::ptr::null(),
                    embedding.ptr,
                    stream.raw,
                ),
                Embedding::Target(table) => table.gather(
                    token_ids.ptr,
                    std::ptr::null(),
                    rows,
                    1,
                    std::ptr::null(),
                    embedding.ptr,
                    None,
                    crate::shared::peer_split::RankDevice {
                        device: device.id,
                        stream: stream.raw,
                    },
                ),
            }
        })?;
        // SAFETY: query and latent are disjoint from InputLane storage.
        // External inputs remain live by the caller's contract.
        let inputs = unsafe {
            self.input
                .launch_mla_inputs(stream, rows, embedding, target)?
        };
        let w = &self.input.weights;
        let q_resid = view(b.q.buffer, 0, inputs.q_a.bytes)?;
        let normalized = view(self.input.planes.joined.buffer, 0, inputs.residual.bytes)?;
        // Rank normalization consumes both A projections before o_proj reuses
        // their space. The join always holds at least two full hidden planes.
        let delta = view(
            self.input.planes.joined.buffer,
            normalized.bytes,
            normalized.bytes,
        )?;
        let written = device.run(|| {
            // SAFETY: initialized i64 elements have no padding. The ordered
            // uploader stages the slice before returning and uses the full
            // admitted destination. All writer operands share this stream.
            unsafe {
                let upload = if let Some(producer) = &mut self.producer {
                    let upload = &mut producer.slots[..3 * rows];
                    index::tables(upload, keep, slots);
                    &upload[..]
                } else {
                    slots
                };
                let bytes = std::slice::from_raw_parts(upload.as_ptr().cast(), size_of_val(upload));
                device
                    .library
                    .copy_h2d_reserved(b.slots.buffer, bytes, stream.raw)?;
                self.writer.launch(
                    &[
                        inputs.q_a.ptr,
                        inputs.kv_a.ptr,
                        w.rank_norms[0].buffer.ptr,
                        w.rank_norms[1].buffer.ptr,
                        b.slots.buffer.ptr,
                        q_resid.ptr,
                        b.records.buffer.ptr,
                        b.scratch.buffer.ptr,
                    ],
                    &[count],
                    stream.raw,
                )?;
            }
            self.input.project(
                &self.input.q_b,
                w.q_b,
                rows,
                q_resid,
                q_b,
                stream,
                InputStep::Rotate,
            )?;
            // SAFETY: Q-B consumed q_resid and wrote the full active head rows
            // on this stream. UK and the disjoint query match the bound geometry.
            unsafe {
                self.absorb
                    .launch(&[q_b.ptr, w.uk.buffer.ptr, query.ptr], &[count], stream.raw)?;
            }
            // Both normalized inputs are still live. Stage the FP8 query
            // and FP32 head weights in latent until selection, before the
            // reader reuses it.
            let expanded = if let Some(producer) = &mut self.producer {
                let [keys, pools] = b.index.as_ref().context("missing MTP index cache")?;
                let bytes = size_of_val(slots);
                let key_slots = view(b.slots.buffer, bytes, bytes)?;
                let pool_slots = view(b.slots.buffer, 2 * bytes, bytes)?;
                let [iq, weights] = index::outputs(latent, rows, w.index_heads)?;
                let [w_iq, w_ik, norm, bias, ape] = w.index.map(|a| a.buffer.ptr);
                // SAFETY: logical slots are bounded by the retained prefix
                // plus the checked distinct writes. Every completed pool has
                // four contiguous keys. Absorption has retired scratch.
                unsafe {
                    producer.program.launch(
                        &[
                            normalized.ptr,
                            q_resid.ptr,
                            key_slots.ptr,
                            pool_slots.ptr,
                            w_iq,
                            w_ik,
                            norm,
                            bias,
                            ape,
                            keys.buffer.ptr,
                            pools.buffer.ptr,
                            iq.ptr,
                            weights.ptr,
                            b.scratch.buffer.ptr,
                        ],
                        &[count],
                        stream.raw,
                    )?;
                    producer.selection.launch(
                        stream,
                        &b.history.slots,
                        slots,
                        key_slots,
                        pools.buffer,
                        iq,
                        weights,
                        b.scratch.buffer,
                        b.indices.buffer,
                        b.lengths.buffer,
                    )?
                }
            } else {
                false
            };
            // SAFETY: both slices contain initialized i32s. The reserved uploads
            // and reader follow the writer on the bound stream. The scratch
            // plane is free after absorption and indexing on this stream.
            unsafe {
                if !expanded {
                    b.history.dense_indices(slots)?;
                    for (dst, src) in [
                        (b.indices.buffer, &b.history.indices[..rows * SPARSE_TOPK]),
                        (b.lengths.buffer, &b.history.lengths[..rows]),
                    ] {
                        let bytes =
                            std::slice::from_raw_parts(src.as_ptr().cast(), size_of_val(src));
                        device.library.copy_h2d_reserved(dst, bytes, stream.raw)?;
                    }
                }
                self.reader.launch(
                    &[
                        query.ptr,
                        b.records.buffer.ptr,
                        b.indices.buffer.ptr,
                        b.lengths.buffer.ptr,
                        latent.ptr,
                        b.scratch.buffer.ptr,
                    ],
                    &[count, Scalar::I32(self.plan.rows() as i32)],
                    stream.raw,
                )?;
            }
            // SAFETY: the reader has finished with scratch in stream order.
            // UV reads the disjoint latent rows and fills the active values.
            unsafe {
                self.values.launch(
                    &[latent.ptr, w.uv.buffer.ptr, values.ptr],
                    &[count],
                    stream.raw,
                )?;
            }
            self.input.project(
                &self.input.o,
                w.o,
                rows,
                values,
                delta,
                stream,
                InputStep::Rotate,
            )?;
            // The join no longer holds live MLA inputs. Reuse its two
            // halves for the sum and normalized FFN input, respectively.
            let residual = normalized;
            let normalized = delta;
            let shared = inputs.residual;
            let [gate, up, hidden, packed] = self.shared.layout.views(b.scratch.buffer)?;
            // SAFETY: all three H-wide planes are disjoint. The add reads
            // delta before RMSNorm overwrites it on this stream.
            unsafe {
                self.shared.add.launch(
                    inputs.residual,
                    delta,
                    residual,
                    residual.bytes / 2,
                    stream.raw,
                )?;
                device.library.glm_dflash_rmsnorm(
                    residual.ptr,
                    w.post_norm.buffer.ptr,
                    normalized.ptr,
                    rows,
                    w.hidden,
                    w.eps,
                    stream.raw,
                )?;
            }
            self.input
                .project_gate_up(stream, rows, normalized, gate, up)?;
            // SAFETY: the four disjoint views cover the bound program capacity.
            // The gate and up projections initialized the active rows above.
            unsafe {
                self.shared.swiglu.launch(
                    &[gate.ptr, up.ptr, hidden.ptr, packed.ptr],
                    &[count],
                    stream.raw,
                )?;
            }
            self.input.project(
                &self.input.shared[2],
                w.shared[2],
                rows,
                hidden,
                shared,
                stream,
                InputStep::Rotate,
            )?;
            // SparkInfer compile_glmf_expert_input_quant_aot uses wire_rows:
            // scale_mma_ptr is an unused ABI slot with no scale storage.
            // Pass the live, retired query pointer as in target scratch reuse.
            let [wire, route_ids, route_weights] =
                self.router
                    .launch(stream, w, rows, normalized, b.scratch.buffer, query)?;
            // SAFETY: router and bank share the checked GLM geometry. The
            // whole rank reads the FP8 K32 wire and both [rows, topk] tables
            // on this stream. No peer waits are involved.
            unsafe {
                self.experts.enqueue(
                    self.layer,
                    rows,
                    ExpertInput::Fp8K32(wire.ptr),
                    Routes {
                        ids: route_ids.ptr,
                        weights: route_weights.ptr,
                    },
                    stream.raw,
                    &mut || {},
                )?;
                // Match the whole RTX FFN: BF16(FP32(routed) + FP32(shared)).
                // The normalized plane retired at quantization. Then reuse
                // shared for the non-mHC residual sum, all three planes disjoint.
                self.combine.partial(
                    self.experts.output().cast(),
                    shared.ptr.cast(),
                    normalized.ptr,
                    rows,
                    w.hidden,
                    stream.raw,
                )?;
                self.shared.add.launch(
                    residual,
                    normalized,
                    shared,
                    shared.bytes / 2,
                    stream.raw,
                )?;
            }
            // Preserve the BF16 residual for feedback. The FFN sum has
            // retired on this stream, so its plane can hold normalized rows.
            // SAFETY: shared and normalized are disjoint active H-wide views.
            unsafe {
                device.library.glm_dflash_rmsnorm(
                    shared.ptr,
                    w.head_norm.buffer.ptr,
                    normalized.ptr,
                    rows,
                    w.hidden,
                    w.eps,
                    stream.raw,
                )?;
            }
            self.input.head.local(
                rows,
                normalized,
                w.head,
                &self.input.scratch,
                logits,
                stream.raw,
            )?;
            Ok(NextNOutput {
                hidden: shared,
                logits,
            })
        })?;
        b.history.slots.extend(slots.iter().map(|&s| s as i32));
        Ok(written)
    }
}

#[cfg(test)]
pub(super) fn check_storage(
    device: Device<'_>,
    cfg: &GlmNextConfig,
    residual: Buffer,
) -> Result<()> {
    // The reduced-width checkpoint exercises weight mounting. The family
    // writer requires the native 512-channel NoPE record.
    assert!(Storage::plan(cfg, 128, 3, 8192, 0).is_err());
    let mut cfg = cfg.clone();
    cfg.kv_lora_rank = cuteafd_core::MLA_LATENT_DIMS;
    let page = cuteafd_core::KV_BMS_SEAL_ROWS;
    let scratch = 3 * (cfg.q_lora_rank + cfg.kv_lora_rank) * 2;
    let mut bms = cfg.clone();
    bms.kv_cache = cuteafd_core::MlaKvLayout::I4m;
    assert!(Storage::plan(&bms, page, 3, scratch, 0).is_err());
    assert!(Storage::plan(&cfg, page - 1, 3, scratch, 0).is_err());
    assert!(Storage::plan(&cfg, 2 * page, 3, scratch - 1, 0).is_err());
    assert!(Storage::plan(&cfg, (usize::MAX / 2 / page) * page, 3, scratch, 0).is_err());
    let reduction = 1 << 22;
    let plane = 3 * cfg.moe_intermediate * 2;
    assert!(SharedLayout::new(3, cfg.moe_intermediate, plane * 2 - 1).is_err());
    assert!(SharedLayout::new(3, cfg.moe_intermediate, usize::MAX).is_err());
    assert!(SharedLayout::new(usize::MAX, cfg.moe_intermediate, plane * 2).is_err());
    let layout = SharedLayout::new(3, cfg.moe_intermediate, plane * 2)?;
    assert_eq!(layout.bytes, plane * 5);
    let reader = Storage::plan(&cfg, 2 * page, 3, scratch, reduction)?;
    assert_eq!(reader.scratch, reduction);
    let plan = || Storage::plan(&cfg, 2 * page, 3, scratch, layout.bytes);
    let storage = plan()?;
    let (kv, work) = (storage.kv.bytes(), storage.work.bytes());
    assert!(plan()?.bind(device, kv - 1, work).is_err());
    assert!(plan()?.bind(device, kv, work - 1).is_err());
    let mut b = storage.bind(device, kv, work)?;
    let pitch = cfg.hidden * 2;
    assert!(b.latent.buffer.bytes >= pitch);
    let mut oversized = cfg.clone();
    oversized.hidden = b.pitches[1] / 2 + 1;
    assert!(Storage::plan(&oversized, 2 * page, 3, scratch, layout.bytes).is_err());
    let h = &mut b.history;
    assert!(h.feedback(0, residual, pitch).is_err());
    h.begin(0, &[64, 3, 7])?;
    h.slots.extend([64, 3, 7]);
    for keep in 1..=3 {
        let src = h.feedback(keep, residual, pitch)?;
        assert_eq!(src.bytes, pitch);
        assert_eq!(src.ptr as usize, residual.ptr as usize + (keep - 1) * pitch);
    }
    assert!(h.feedback(4, residual, pitch).is_err());
    assert!(
        h.feedback(3, view(residual, 0, 3 * pitch - 1)?, pitch)
            .is_err()
    );
    // Invalid writes do not touch the previous output. Once a launch
    // begins, even a partial failure leaves only KV, never stale feedback.
    assert!(h.begin(2, &[3]).is_err());
    h.feedback(2, residual, pitch)?;
    h.begin(2, &[7])?;
    assert_eq!(h.slots, [64, 3]);
    assert!(h.feedback(2, residual, pitch).is_err());
    assert!(h.feedback(3, residual, pitch).is_err());
    h.slots.push(7);
    assert_eq!(h.feedback(3, residual, pitch)?.ptr, residual.ptr);
    assert!(h.feedback(2, residual, pitch).is_err());
    assert_eq!(b.records.buffer.bytes, cfg.records_bytes(2 * page));
    assert_eq!(b.indices.buffer.bytes, 3 * SPARSE_TOPK * 4);
    assert_eq!(b.lengths.buffer.bytes, 3 * 4);
    assert_eq!(b.latent.buffer.bytes, b.query.buffer.bytes);
    assert_eq!(b.q.buffer.bytes, 3 * cfg.q_lora_rank * 2);
    assert_eq!(
        b.scratch.buffer.bytes,
        scratch
            .max(layout.bytes)
            .max(3 * cfg.heads * cfg.qk_nope_dim.max(cfg.v_head_dim) * 2)
    );
    router::check_views(b.scratch.buffer, &cfg)?;
    let views = layout.views(b.scratch.buffer)?;
    assert_eq!(views.map(|v| v.bytes), [plane, plane, plane, 2 * plane]);
    for pair in views.windows(2) {
        assert_eq!(pair[0].ptr as usize + pair[0].bytes, pair[1].ptr as usize);
    }
    assert!(
        layout
            .views(view(b.scratch.buffer, 0, layout.bytes - 1)?)
            .is_err()
    );
    for rows in [1, 3] {
        let [qb, query, values] = b.head_views(rows)?;
        assert_eq!(values.ptr, qb.ptr);
        assert_eq!(values.bytes, rows * cfg.heads * cfg.v_head_dim * 2);
        assert_eq!(qb.bytes, rows * cfg.heads * cfg.qk_nope_dim * 2);
        assert_eq!(query.bytes, rows * cfg.heads * cfg.kv_lora_rank * 2);
        assert!(b.q.buffer.ptr as usize + b.q.buffer.bytes <= qb.ptr as usize);
        assert!(qb.ptr as usize + qb.bytes <= query.ptr as usize);
    }
    assert!(b.head_views(4).is_err());
    assert!(b.head_views(usize::MAX).is_err());
    assert_eq!(b.slots.buffer.bytes, 3 * size_of::<i64>() * 3);
    let [keys, pools] = b
        .index
        .as_ref()
        .expect("capacity exceeds the reduced dense limit");
    assert_eq!(
        [keys.buffer.bytes, pools.buffer.bytes],
        index::cache_bytes(2 * page)?
    );
    assert!(
        Storage::plan(&cfg, page, 3, scratch, layout.bytes)?
            .index
            .is_none()
    );
    let end = (2 * page) as i64;
    b.check_slots(&[end - 1])?;
    b.check_slots(&[end - 1, 0, page as i64])?;
    for slots in [&[][..], &[-1], &[end], &[0, 1, 0], &[0, 1, 2, 3]] {
        assert!(b.check_slots(slots).is_err());
    }
    Ok(())
}

#[test]
fn glmf_fitq2_mtp_causal_history() -> Result<()> {
    let mut h = History::new(2051, 3);
    assert!(h.prepare(0, &[]).is_err());
    assert!(h.prepare(0, &[1, 2, 3, 4]).is_err());
    assert!(h.prepare(1, &[4]).is_err());
    h.begin(0, &[64, 3, 256])?;
    h.dense_indices(&[64, 3, 256])?;
    assert_eq!(h.lengths, [1, 2, 3]);
    for (row, slots) in h.indices.chunks_exact(SPARSE_TOPK).enumerate() {
        assert_eq!(&slots[..=row], &[64, 3, 256][..=row]);
        assert!(slots[row + 1..].iter().all(|&s| s == -1));
    }
    h.slots.extend([64, 3, 256]);
    assert!(h.prepare(2, &[3]).is_err());
    h.begin(1, &[256])?;
    h.dense_indices(&[256])?;
    assert_eq!(&h.indices[..3], &[64, 256, -1]);
    h.slots.clear();
    h.slots.extend(0..2048);
    h.begin(2048, &[2048, 2049, 2050])?;
    h.dense_indices(&[2048, 2049, 2050])?;
    assert_eq!(h.lengths, [2049, 2050, 2051]);
    h.slots.push(2048);
    assert!(h.prepare(2049, &[2049, 2050, 2051]).is_err());
    Ok(())
}

// Stay within Flash's dense top-k while allowing multiple prefill units.
// This same bound drives both record admission and lane construction.
pub(super) const REPLAY_CAPACITY: usize = 2048;

pub(super) fn replay_bytes(
    cfg: &GlmNextConfig,
    card: &cuteafd_core::coordinator_programs::launch::CardManifest,
    input: usize,
    experts: [usize; 2],
) -> Result<MlaBytes> {
    let rows = 64;
    ensure!(
        cfg.kv_cache == cuteafd_core::MlaKvLayout::Fp8
            && REPLAY_CAPACITY <= Storage::dense_limit(cfg)?
    );
    let manifest = card.manifest();
    let exports = manifest["programs"].as_array().context("missing exports")?;
    let program = |name: &str| {
        exports
            .iter()
            .find(|e| e["name"] == name)
            .with_context(|| format!("missing {name}"))
    };
    let scratch = |name: &str| -> Result<usize> {
        Ok(usize::try_from(
            program(name)?["scratch_bytes_at_capacity"]["scratch"]
                .as_u64()
                .context("missing scratch")?,
        )?)
    };
    let plan = AttentionReductionPlan::new(DECODE_ROWS, None, None)?;
    let reduction =
        attention_plan_scratch(&program("glmf_sparse_mla_decode_m64")?["geometry"], plan)?
            .context("missing NextN reader")?;
    let shared = SharedLayout::new(
        rows,
        cfg.moe_intermediate,
        scratch(&format!("glmf_stage_swiglu_i{}_m64", cfg.moe_intermediate))?,
    )?;
    let storage = Storage::plan(
        cfg,
        REPLAY_CAPACITY,
        rows,
        scratch("glmf_stage_rank_norm_m64")?,
        usize::try_from(reduction)?
            .max(shared.bytes)
            .max(router::replay_bytes(cfg, rows)?),
    )?;
    Ok(MlaBytes {
        input,
        records: storage.kv.bytes(),
        writer: storage.work.bytes(),
        experts,
    })
}
