//! Ling-3.3-flash's official dSpark drafter on the shared MLA drafter: its four steps and its load.
//!
//! The drafter keeps rings, pages, window marks, tapped rows, the block's input, the landing and the weights its
//! structs have a place for. These steps hold the programs (`cuteafd_ffi::ling33_draft`) and what is left: the head
//! gate, the router, the routed experts, and the Markov and confidence heads.
//!
//! A block row has a ring row and a rotary position. The steps put the position on all three rotary axes; a shift
//! after an image is in the position the drafter hands over and never in the ring row.
use super::*;
use cuteafd_ffi::ling33_draft::{self as programs, Ling33Draft, Run};
use cuteafd_loader_plan::formats::dflash::{MlaDraftCacheBatch, MlaDraftRuntimeLayout};
use cuteafd_loader_plan::formats::ling33_dspark::Ling33DsparkConfig;

struct Ling33Layer<'a> {
    /// `attention.g_proj`: the head gate, read by the producer.
    head_gate: Dev<'a>,
    /// `mlp.gate.weight` and `mlp.gate.expert_bias` (F32).
    router: Dev<'a>,
    router_bias: Dev<'a>,
    /// The 128 routed experts: their gate, up and down matrices, expert after expert.
    gate: Dev<'a>,
    up: Dev<'a>,
    down: Dev<'a>,
}

pub struct Ling33Steps<'a> {
    programs: Ling33Draft<'a>,
    rotary_scale: f32,
    attention_scale: f32,
    layers: Vec<Ling33Layer<'a>>,
    markov_w1: Dev<'a>,
    markov_w2: Dev<'a>,
    confidence_weight: Dev<'a>,
    confidence_bias: Dev<'a>,
    /// One launch's head gate logits and routes; the routed experts' sum for all blocks; the head's scores.
    gate_logits: Dev<'a>,
    topk_ids: Dev<'a>,
    topk_weights: Dev<'a>,
    routed: Dev<'a>,
    confidence: Dev<'a>,
    confidence_raw: Dev<'a>,
}

fn bf16<'d, 'a>(weight: &'d DraftWeight<'a>) -> Result<&'d Dev<'a>> {
    match weight {
        DraftWeight::Bf16(owner) => Ok(owner),
        _ => anyhow::bail!("Ling-3.3's drafter runs its checkpoint's BF16 weights"),
    }
}

fn mla<'d, 'a>(drafter: &'d DflashDrafter<'a>, layer: usize) -> Result<&'d MlaAttention<'a>> {
    match &drafter.layers.get(layer).context("draft layer outside the drafter")?.attention {
        DraftAttention::Mla(attention) => Ok(attention),
        DraftAttention::Gqa(_) => anyhow::bail!("Ling-3.3's drafter has MLA layers"),
    }
}

fn mla_work<'d, 'a>(work: &'d Workspace<'a>) -> Result<&'d MlaWorkspace<'a>> {
    match &work.attention {
        AttentionWorkspace::Mla(attention) => Ok(attention),
        AttentionWorkspace::Gqa(_) => anyhow::bail!("Ling-3.3's drafter has an MLA workspace"),
    }
}

impl<'a> Ling33Steps<'a> {
    /// The chunk's rows of a `[rows, hidden]` buffer of all blocks.
    fn rows_of(buffer: &Dev<'_>, chunk: &MlaDraftCacheBatch, block: usize) -> Result<CuteafdDeviceBuffer> {
        let row = programs::HIDDEN * 2;
        draft_view(buffer.buffer, chunk.first_sequence * block * row, chunk.positions.len() * row)
    }

    /// One layer over a chunk: every launch in order, checked only or launched. The chunk's ring rows, positions,
    /// lengths, offsets and page table are staged by the caller before a launch.
    fn run_layer(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, layer: usize, chunk: &MlaDraftCacheBatch,
        run: Run) -> Result<()> {
        let block = drafter.cfg.block;
        let (rows, requests) = (chunk.positions.len(), chunk.lengths.len());
        ensure!(requests > 0 && block > 0 && rows % block == 0 && requests == rows / block && chunk.slots.len() == rows
            && chunk.query_offsets.len() == requests + 1 && requests.checked_mul(chunk.page_table_width) == Some(chunk.page_table.len()),
            "a draft launch of {rows} rows is not whole blocks of {requests} requests");
        let a = mla(drafter, layer)?;
        let own = self.layers.get(layer).context("draft layer outside Ling-3.3's steps")?;
        let shared = &drafter.layers[layer];
        let w = mla_work(work)?;
        let (h, n, delta, routed) = (Self::rows_of(&work.h, chunk, block)?, Self::rows_of(&work.n, chunk, block)?,
            Self::rows_of(&work.delta, chunk, block)?, Self::rows_of(&self.routed, chunk, block)?);
        let norm = |deltas, weight: &Dev<'_>| self.programs.add_norm(programs::AddNorm { residual: h, deltas,
            weight: weight.buffer, out: n }, rows, run);
        // The first layer starts from the block's input.
        if layer == 0 { norm([None, None], &shared.input_norm)?; }
        self.programs.producer(programs::Producer { x: n, slots: w.slots.buffer, positions: w.positions.buffer,
            inv_freq: w.inverse_frequencies.buffer, qkv_a: a.qkv_a.buffer, q_norm: a.q_norm.buffer,
            kv_norm: a.kv_norm.buffer, q_b: a.q_b.buffer, uk: a.uk.buffer, gate: own.head_gate.buffer,
            cache: a.cache.buffer, query: w.query.buffer,
            q_residual: w.q_residual.as_ref().context("Ling-3.3's drafter keeps the low-rank query rows")?.buffer,
            gate_logits: self.gate_logits.buffer, scratch: w.scratch.buffer }, rows, self.rotary_scale, run)?;
        self.programs.attention(programs::Attention { query: w.query.buffer, cache: a.cache.buffer,
            page_table: a.page_table.buffer, lengths: w.lengths.buffer, query_offsets: w.query_offsets.buffer,
            attention: w.attention.buffer, lse: w.lse.buffer, scratch: w.scratch.buffer }, rows, requests,
            chunk.page_table_width, self.attention_scale, run)?;
        self.programs.output(programs::Output { attention: w.attention.buffer, gate_logits: self.gate_logits.buffer,
            uv: a.uv.buffer, weight: a.output.buffer, out: delta, scratch: w.scratch.buffer }, rows, run)?;
        norm([Some(delta), None], &shared.post_norm)?;
        self.programs.router(programs::Router { x: n, gate: own.router.buffer, bias: own.router_bias.buffer,
            ids: self.topk_ids.buffer, weights: self.topk_weights.buffer, scratch: w.scratch.buffer }, rows, run)?;
        self.programs.moe(programs::Moe { x: n, ids: self.topk_ids.buffer, weights: self.topk_weights.buffer,
            gate: own.gate.buffer, up: own.up.buffer, down: own.down.buffer, out: routed, scratch: work.act.buffer },
            rows, run)?;
        self.programs.shared_ffn(programs::SharedFfn { x: n, gate_up: bf16(&shared.gate_up)?.buffer,
            down: bf16(&shared.down)?.buffer, out: delta, scratch: work.gate_up.buffer }, rows, run)?;
        // Into the next layer's norm, or after the last layer into the final one.
        let next = drafter.layers.get(layer + 1).map_or(&drafter.norm, |next| &next.input_norm);
        norm([Some(routed), Some(delta)], next)
    }
}

impl<'a> DraftSteps<'a> for Ling33Steps<'a> {
    fn score(&self) -> cuteafd_core::HeadScore { cuteafd_core::HeadScore::Probability }

    fn fuse(&self, drafter: &DflashDrafter<'a>, first: usize, rows: usize) -> Result<()> {
        let row = drafter.cfg.taps.len() * programs::HIDDEN * 2;
        self.programs.fuse(programs::Fuse { taps: draft_view(drafter.taps.buffer, first * row, rows * row)?,
            weight: bf16(&drafter.fc)?.buffer, norm: drafter.hidden_norm.buffer, context: drafter.fused_norm.buffer,
            scratch: drafter.fused.buffer }, rows, Run::Launch(drafter.stream))
    }

    fn write_context(&self, drafter: &DflashDrafter<'a>, context: &MlaContext<'a>, layer: usize, rows: usize) -> Result<()> {
        let a = mla(drafter, layer)?;
        let workspace = drafter.workspace.borrow();
        let w = mla_work(workspace.as_ref().context("Ling-3.3's drafter lost its admitted workspace")?)?;
        self.programs.context_kv(programs::ContextKv { context: drafter.fused_norm.buffer, qkv_a: a.qkv_a.buffer,
            kv_norm: a.kv_norm.buffer, slots: context.slots.buffer, positions: drafter.context_positions.buffer,
            inv_freq: w.inverse_frequencies.buffer, cache: a.cache.buffer, scratch: w.scratch.buffer }, rows,
            self.rotary_scale, Run::Launch(drafter.stream))
    }

    fn check_layer(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, layer: usize, chunk: &MlaDraftCacheBatch)
        -> Result<()> {
        self.run_layer(drafter, work, layer, chunk, Run::Check)
    }

    fn layer(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, layer: usize, chunk: &MlaDraftCacheBatch)
        -> Result<()> {
        let (a, w) = (mla(drafter, layer)?, mla_work(work)?);
        // One position a row from the drafter (its place in the sequence, shifted after an image), on all three axes.
        let positions = chunk.positions.iter().map(|&at| [at; 3]).collect::<Vec<Rotary>>();
        drafter.put(&w.positions, bytes_of(&positions))?;
        drafter.put(&w.slots, bytes_of(&chunk.slots))?;
        drafter.put(&w.lengths, bytes_of(&chunk.lengths))?;
        drafter.put(&w.query_offsets, bytes_of(&chunk.query_offsets))?;
        drafter.put(&a.page_table, bytes_of(&chunk.page_table))?;
        self.run_layer(drafter, work, layer, chunk, Run::Launch(drafter.stream))
    }

    fn head(&self, drafter: &DflashDrafter<'a>, work: &Workspace<'a>, sequences: usize) -> Result<Option<CuteafdDeviceBuffer>> {
        ensure!(drafter.valid_vocab == drafter.cfg.vocab, "Ling-3.3's Markov head takes the whole vocabulary");
        let (head, w) = (work.head()?, mla_work(work)?);
        let run = Run::Launch(drafter.stream);
        self.programs.markov(programs::Markov { logits: head.logits.buffer, w1: self.markov_w1.buffer,
            w2: self.markov_w2.buffer, anchors: head.anchors.buffer, drafts: head.tokens.buffer,
            scratch: w.scratch.buffer }, sequences, run)?;
        self.programs.confidence(programs::Confidence { hidden: work.n.buffer, w1: self.markov_w1.buffer,
            weight: self.confidence_weight.buffer, bias: self.confidence_bias.buffer, anchors: head.anchors.buffer,
            drafts: head.tokens.buffer, confidence: self.confidence.buffer, raw: self.confidence_raw.buffer },
            sequences, run)?;
        Ok(Some(self.confidence.buffer))
    }

    fn owners(&self) -> Vec<(String, &Dev<'a>)> {
        let mut owners = vec![("head.markov_w1".to_owned(), &self.markov_w1), ("head.markov_w2".into(), &self.markov_w2),
            ("head.confidence_weight".into(), &self.confidence_weight), ("head.confidence_bias".into(), &self.confidence_bias),
            ("step.gate_logits".into(), &self.gate_logits), ("step.topk_ids".into(), &self.topk_ids),
            ("step.topk_weights".into(), &self.topk_weights), ("step.routed".into(), &self.routed),
            ("step.confidence".into(), &self.confidence), ("step.confidence_raw".into(), &self.confidence_raw)];
        for (index, layer) in self.layers.iter().enumerate() {
            for (name, owner) in [("head_gate", &layer.head_gate), ("router", &layer.router),
                ("router_bias", &layer.router_bias), ("experts.gate", &layer.gate), ("experts.up", &layer.up),
                ("experts.down", &layer.down)] {
                owners.push((format!("layer.{index}.{name}"), owner));
            }
        }
        owners
    }
}

/// `source` with the dtype that the checkpoint's header has for each tensor.
fn typed_source<'s>(checkpoint: &Ling33DsparkConfig, source: &'s dyn Fn(&str, &[usize], DType) -> Result<crate::shared::experts::rtx::dense::Rect>)
    -> impl Fn(&str, &[usize]) -> Result<crate::shared::experts::rtx::dense::Rect> + 's {
    let dtypes: HashMap<String, DType> = checkpoint.checkpoint_tensors().into_iter().map(|(name, dtype, _)| (name, dtype)).collect();
    move |name, shape| source(name, shape, dtypes.get(name).with_context(|| format!("{name} is not a tensor of the drafter"))?.clone())
}

/// What a push of [`DflashDrafter::load_ling33_with`]'s weights stages in main memory, from the headers alone.
pub fn ling33_push_staging(checkpoint: &Ling33DsparkConfig, layout: &MlaDraftRuntimeLayout,
    source: &dyn Fn(&str, &[usize], DType) -> Result<crate::shared::experts::rtx::dense::Rect>)
    -> Result<crate::shared::experts::rtx::dense::HostStaging> {
    crate::shared::speculation::weights::mla_push_staging(layout.weight_destinations(), &checkpoint.draft_config()?.mla,
        &typed_source(checkpoint, source))
}

impl<'a> DflashDrafter<'a> {
    /// Ling-3.3-flash's official dSpark drafter, whole on the current card. `source(name, shape, dtype)` selects a
    /// tensor of `draft_model.safetensors` by the name, shape and dtype its header has; embedding and vocabulary head
    /// stay the target's. `layout` is the admitted [`MlaDraftRuntimeLayout::ling33`]; `allocate` hands out its weights.
    #[allow(clippy::too_many_arguments)]
    pub fn load_ling33_with(library: &'a NativeLibrary, programs: &'a cuteafd_ffi::programs::Programs<'a>,
        target_projection: TargetProjection, checkpoint: &Ling33DsparkConfig, stream: *mut c_void,
        layout: MlaDraftRuntimeLayout,
        source: &dyn Fn(&str, &[usize], DType) -> Result<crate::shared::experts::rtx::dense::Rect>,
        mut allocate: impl FnMut(i32, &str, usize) -> Result<Allocation<'a>>) -> Result<Self> {
        use crate::shared::experts::rtx::dense::DenseLoad;
        use cuteafd_core::coordinator_programs::MlaDraftKind;
        let _scope = cuteafd_ffi::memory_ledger::scope("drafter");
        let native = checkpoint.draft_config()?;
        ensure!(layout.kind() == MlaDraftKind::Ling33Dspark && native.kind == layout.kind(),
            "load_ling33 takes the layout of Ling-3.3's drafter");
        let expected = MlaDraftRuntimeLayout::ling33(checkpoint, layout.capacity(), layout.program().context,
            layout.paged_cache().target_tokens, library.sm_count()?, layout.cache_format())?;
        ensure!(expected == layout, "Ling-3.3 drafter checkpoint/runtime differs from the admitted layout");
        let cfg = DflashConfig::mla(&native);
        ensure!(cfg.drafts() == checkpoint.drafts_per_proposal() && cfg.block == programs::BLOCK
            && cfg.hidden == programs::HIDDEN && cfg.vocab == programs::VOCAB,
            "Ling-3.3 drafter config differs from its programs");
        let ling = Ling33Draft::load(programs, layout.cache_format())?;
        let ring = layout.cache().layers.iter().map(|layer| layer.rows_per_slot()).max().unwrap_or(0);
        ensure!(ling.max_context() >= ring, "Ling-3.3's attention addresses {} keys, a ring has {ring}", ling.max_context());
        // No GEMM of this kind runs through the shared projections.
        let projections = cuteafd_ffi::draft_projection::DraftProjections::load(programs, &[], 0)?;
        let mut owners = MlaDraftStorage::allocate_with(library, layout.clone(), &mut allocate)?.into_owners()?;
        let typed = typed_source(checkpoint, source);
        let dense = DenseLoad::mount(library);
        crate::shared::speculation::weights::mla_weights_into(&dense, layout.weight_destinations(), &native.mla,
            |name| Ok(owners.owners.get(name).context("draft weight owner missing")?.buffer), &typed, stream)?;
        let tensor = |owners: &mut AdmittedBuffers<Dev<'a>>, name: &str, shape: &[usize]| -> Result<Dev<'a>> {
            let id = format!("weight.{name}");
            let recipe = layout.weight_destinations().iter().find(|w| w.owner == id)
                .with_context(|| format!("draft tensor destination {id} missing"))?;
            ensure!(recipe.shape == shape, "draft tensor shape differs from recipe: {name}");
            owners.take(&id)
        };
        let m = &native.mla;
        let (h, heads, latent) = (m.hidden, m.heads, m.kv_rank + m.rope);
        let (experts, inter, shared) = (checkpoint.num_experts, checkpoint.moe_intermediate_size,
            checkpoint.shared_expert_intermediate_size);
        let mut layers = Vec::with_capacity(cfg.layers);
        let mut own = Vec::with_capacity(cfg.layers);
        for index in 0..cfg.layers {
            let p = format!("layers.{index}");
            let a = format!("{p}.attention");
            layers.push(DraftLayer {
                input_norm: tensor(&mut owners, &format!("{p}.input_layernorm.weight"), &[h])?,
                post_norm: tensor(&mut owners, &format!("{p}.post_attention_layernorm.weight"), &[h])?,
                body: LayerBody::Plain,
                attention: DraftAttention::Mla(MlaAttention { program: None,
                    qkv_a: tensor(&mut owners, &format!("{a}.qkv_a"), &[m.q_rank + latent, h])?,
                    q_norm: tensor(&mut owners, &format!("{a}.q_a_layernorm.weight"), &[m.q_rank])?,
                    kv_norm: tensor(&mut owners, &format!("{a}.kv_a_layernorm.weight"), &[m.kv_rank])?,
                    q_b: tensor(&mut owners, &format!("{a}.q_b_proj.weight"), &[heads * (m.nope + m.rope), m.q_rank])?,
                    uk: tensor(&mut owners, &format!("{a}.kv_b_proj.weight.uk"), &[heads, m.kv_rank, m.nope])?,
                    uv: tensor(&mut owners, &format!("{a}.kv_b_proj.weight.uv"), &[heads, m.value, m.kv_rank])?,
                    output: tensor(&mut owners, &format!("{a}.dense.weight"), &[h, heads * m.value])?,
                    fp8_scales: None,
                    cache: owners.take(&format!("layer.{index}.cache"))?,
                    page_table: owners.take(&format!("layer.{index}.page_table"))?,
                }),
                gate_up: DraftWeight::Bf16(tensor(&mut owners, &format!("{p}.mlp.shared_experts.gate_up"), &[2 * shared, h])?),
                down: DraftWeight::Bf16(tensor(&mut owners, &format!("{p}.mlp.shared_experts.down_proj.weight"), &[h, shared])?),
            });
            own.push(Ling33Layer {
                head_gate: tensor(&mut owners, &format!("{a}.g_proj.weight"), &[heads, h])?,
                router: tensor(&mut owners, &format!("{p}.mlp.gate.weight"), &[experts, h])?,
                router_bias: tensor(&mut owners, &format!("{p}.mlp.gate.expert_bias"), &[experts])?,
                gate: tensor(&mut owners, &format!("{p}.mlp.experts.gate"), &[experts, inter, h])?,
                up: tensor(&mut owners, &format!("{p}.mlp.experts.up"), &[experts, inter, h])?,
                down: tensor(&mut owners, &format!("{p}.mlp.experts.down"), &[experts, h, inter])?,
            });
        }
        let workspace = Workspace::admitted_mla(library, &cfg, layout.capacity().max_batch_sequences, target_projection,
            &layout, &mut owners)?;
        // The rotary table: 32 inverse frequencies, shared by the three axes' sections.
        let inverse = &native.rotary.inv_freq;
        ensure!(inverse.len() == m.rope / 2, "Ling-3.3's rotary plan has {} frequencies", inverse.len());
        library.copy_h2d(draft_view(mla_work(&workspace)?.inverse_frequencies.buffer, 0, inverse.len() * 4)?, bytes_of(inverse))?;
        let rank = checkpoint.markov_rank;
        let steps = Ling33Steps { programs: ling, rotary_scale: native.rotary.attention_factor,
            attention_scale: native.attention_scale(), layers: own,
            markov_w1: tensor(&mut owners, "markov_head.markov_w1.weight", &[cfg.vocab, rank])?,
            markov_w2: tensor(&mut owners, "markov_head.markov_w2.weight", &[cfg.vocab, rank])?,
            confidence_weight: tensor(&mut owners, "confidence_head.proj.weight", &[1, h + rank])?,
            confidence_bias: tensor(&mut owners, "confidence_head.proj.bias", &[1])?,
            gate_logits: owners.take("gate_logits")?, topk_ids: owners.take("topk_ids")?,
            topk_weights: owners.take("topk_weights")?, routed: owners.take("routed")?,
            confidence: owners.take("confidence")?, confidence_raw: owners.take("confidence_raw")? };
        let result = Self { library, stream,
            slots: layout.capacity().context_slots, max_sequences: layout.capacity().max_batch_sequences,
            fc: DraftWeight::Bf16(tensor(&mut owners, "target_proj.weight", &[h, cfg.taps.len() * h])?),
            context_fc: None, steps: Some(Box::new(steps)), physical: None, head_split: None, projections,
            nvfp4_linear: None,
            hidden_norm: tensor(&mut owners, "target_norm.weight", &[h])?,
            norm: tensor(&mut owners, "final_layernorm.weight", &[h])?,
            head_ops: DraftHeadOps::Steps, layers,
            taps: owners.take("taps")?, fused: owners.take("fused")?, fused_norm: owners.take("fused_norm")?,
            context_positions: owners.take("context_positions")?,
            context: DraftContext::Mla(MlaContext { cfg: native, state: RefCell::new(MlaPagedState::new(&layout)?),
                split: None, layout, slots: owners.take("context_slots")? }),
            mask_row: Vec::new(), mask_rows: None, markov_workspace: None,
            target_projection, workspace: RefCell::new(Some(workspace)), startup_primed: Cell::new(false),
            trace_features: Cell::new(false), policy_scores: Cell::new(false),
            representation: GlmDraftRepresentation::Bf16Only, fp8_workspace: None,
            head_mode: Cell::new(DraftHead::Exact), fp8_rows: Cell::new(fp8_linear::Fp8Rows::default()),
            fp8_admitted: fp8_linear::Fp8Rows::default(),
            timing: crate::shared::draft::timing::DraftTiming::from_env(library, "ling33-dspark")?,
            valid_vocab: cfg.vocab, cfg,
            round: std::cell::RefCell::new(crate::shared::memory::BlockingWait::new(library)),
        };
        // SAFETY: the weights' launches were queued on this live stream above.
        unsafe { library.cuda_stream_synchronize(stream)?; }
        owners.finish()?;
        Ok(result)
    }
}
