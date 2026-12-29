//! Exact owners of a Qwen4 MoE MC split core beside the step workspaces: a compact view
//! (`k8-compact`, `k6-compact`, #610) whose keep-list is trellis, or `fp8-compact` (#613) whose
//! keep-list is converted at load to block FP8. Per coordinator rank: the projection scratch
//! (dense trellis, or the native FP8 programs' one 256-byte plane) and the named BF16 stage
//! planes of its decode and prefill slots, and on rank 0 the LM head's scratch for the target
//! (and, with an external drafter, the drafter's own). Every layer is placed whole, so every
//! keep-list projection is one whole projection on its layer's owner. The runtime allocates
//! exactly these extents and checks them against what it binds.
use super::Qwen4Config;
use cuteafd_loader_io::{formats::dense_trellis::TrellisSide, formats::exl3_storage::Exl3Codebook};
use cuteafd_loader_placement::{formats::trellis_core::CoreProjection, formats::trellis_core::CoreWeightLayout, formats::trellis_core::ProjectionScratchLayout};
use cuteafd_loader_placement::formats::native_attention::NativeLayout;
use cuteafd_loader_placement::formats::mul1_prefill::{self, Dense, OwnerLayout, Output, Precision};
use cuteafd_loader_placement::plan::{fitq_decode::NoInt8, fitq_programs::Int8Programs, fitq_prefill::{CorePrecision, Policy}};
use cuteafd_ffi::{dense_trellis::A8StackKey, draft_projection::ProjectionOutput};
use anyhow::{ensure, Context, Result};
use std::collections::{BTreeMap, BTreeSet};

const LAYERS: &str = "model.language_model.layers.";

/// The target layer a keep-list stem belongs to (`None` for `lm_head`).
pub fn stem_layer(stem: &str) -> Option<usize> {
    stem.strip_prefix(LAYERS)?.split_once('.')?.0.parse().ok()
}

/// Matrices of a layer that INT8 decode runs in one launch (#1119), `(engine name, checkpoint leaf)` in the row order the
/// stage after them reads: the attention's packed `q | k | v | index_qk` rows and the shared expert's `gate | up`.
pub const A8_STACKS: [&[(&str, &str)]; 2] = [
    &[("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
        ("index_qk", "self_attn.indexer.index_qk_proj")],
    &[("shared.gate", "mlp.shared_expert.gate_proj"), ("shared.up", "mlp.shared_expert.up_proj")],
];

/// `qwen4moe_shared_act` on gate and up rows that already lie side by side, exported with the INT8 decode programs.
pub const A8_JOINED_ACT: &str = "dense_trellis_k6_qwen4moe_shared_act_joined";

/// The stack of whole FITQ matrices `(K, N, codebook, bits)` in row order; `None` unless all have one input width and one
/// code. [`check_stack_signs`] makes sure that a stack also has one vector of input signs.
pub fn a8_stack_key(matrices: &[(usize, usize, &str, usize)]) -> Option<A8StackKey> {
    let &(input, _, codebook, bits) = matrices.first()?;
    matrices.iter().all(|m| (m.0, m.2, m.3) == (input, codebook, bits))
        .then(|| A8StackKey::new(input, matrices.iter().map(|m| m.1).collect(), bits, codebook)).flatten()
}

/// Every stack of the layers in `body`, with its matrices in row order.
fn body_stacks<'b>(body: impl IntoIterator<Item = &'b CoreWeightLayout>) -> Vec<(A8StackKey, Vec<&'b CoreWeightLayout>)> {
    let matrices = body.into_iter().map(|w| (w.stem.as_str(), w)).collect::<BTreeMap<_, _>>();
    matrices.keys().filter_map(|first| {
        let stack = A8_STACKS.iter().find(|stack| first.ends_with(stack[0].1))?;
        let layer = first.strip_suffix(stack[0].1)?;
        let group = stack.iter().map(|(_, leaf)| matrices.get(format!("{layer}{leaf}").as_str()).copied()).collect::<Option<Vec<_>>>()?;
        let key = a8_stack_key(&group.iter().map(|w| (w.shape[1], w.shape[0], w.codebook.native_name(w.bits), w.width())).collect::<Vec<_>>())?;
        Some((key, group))
    }).collect()
}

fn stack_keys(body: &[CoreWeightLayout]) -> BTreeSet<A8StackKey> { body_stacks(body).into_iter().map(|(key, _)| key).collect() }

/// INT8 decode runs the matrices of a stack behind one input step, so they need one vector of input signs. FITQ 2.0
/// checkpoints store it as one `sign_in` record for all matrices of an input; INT8 decode of a stack with several is
/// refused, by the planner and the engine alike, before anything is priced. Matrices that run one by one, as those of
/// different codes do, may differ. `matrices`: `(matrix, sign_in record)`.
pub fn check_stack_signs(matrices: &[(CoreWeightLayout, &str)]) -> Result<()> {
    let signs = matrices.iter().map(|(w, sign)| (w.stem.as_str(), *sign)).collect::<BTreeMap<_, _>>();
    for (_, group) in body_stacks(matrices.iter().map(|(w, _)| w)) {
        let (first, sign) = (&group[0].stem, signs[group[0].stem.as_str()]);
        for other in &group[1..] {
            let own = signs[other.stem.as_str()];
            ensure!(own == sign, NoInt8(format!("{first} ({sign}) and {} ({own}) read the same input with different \
                sign_in records", other.stem)));
        }
    }
    Ok(())
}

/// How a split core view stores its keep-list.
#[derive(Debug, Clone, Copy)]
pub enum SplitCore<'c> {
    /// `k8-compact` / `k6-compact`: one whole trellis module per projection, by stem.
    Trellis(&'c BTreeMap<String, CoreProjection>),
    /// `fp8-compact`: every projection converted at load to row-major E4M3 with FP32 128x128
    /// block scales, stem to `[out, in]`.
    Fp8(&'c BTreeMap<String, [usize; 2]>),
}

/// One resident whole keep-list projection of a split core.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CoreWeight {
    Trellis(CoreWeightLayout),
    Fp8(NativeLayout),
}

impl CoreWeight {
    /// The logical `[out, in]` shape.
    pub fn shape(&self) -> [usize; 2] {
        match self { Self::Trellis(w) => w.shape, Self::Fp8(w) => w.shape }
    }
}

/// The native FP8 projection programs' one scratch plane (`native_attention_*`, block-128
/// W8A16): every exported stage declares exactly these bytes.
pub const FP8_SCRATCH_BYTES: usize = 256;

/// The fp8-compact projection scratch of a slot: one plane of [`FP8_SCRATCH_BYTES`].
pub fn fp8_scratch(rows: usize) -> ProjectionScratchLayout {
    ProjectionScratchLayout { rows, extents: BTreeMap::from([("fp8", FP8_SCRATCH_BYTES)]) }
}

/// The rows one block-FP8 LM head launch covers: the canonical GEMV stage of the decode width
/// (64, or 128 above 64 decode rows). Prefill logits and drafter blocks run in spans of it.
pub fn fp8_head_rows(decode_rows: usize) -> Result<usize> {
    Ok(cuteafd_ffi::native_attention::decode_capacity(decode_rows)?)
}

/// The compact core's stage programs (row-generic stages at 4096 rows; the GDN layer over
/// projected rows at each step capacity the engine launches).
pub fn stage_program_names(decode_rows: usize) -> Vec<String> {
    let mut names = vec!["qwen4moe_attn_pack".to_owned(), "qwen4moe_attn_gate".into(),
        "qwen4moe_shared_act".into(), "qwen4moe_shared_gate".into(), "qwen4moe_gdn_projected_m4096".into(),
        format!("qwen4moe_gdn_projected_m{}", super::decode_capacity(decode_rows))];
    names.sort();
    names
}

/// The BF16 row planes between a compact layer's trellis projections and its stages: the GDN
/// `qkv` (the attention `q` reuses it), `z`, the attention `k`/`v`/`index_qk`, the
/// out-projection input `values` (gated-norm GDN rows, gated attention rows), the shared
/// expert's `gate`/`up`/`hidden`/`down` rows and its BF16 gate `logit` per row.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreStageLayout {
    pub rows: usize,
    pub extents: BTreeMap<&'static str, usize>,
}

impl CoreStageLayout {
    pub fn new(cfg: &Qwen4Config, rows: usize) -> Result<Self> {
        ensure!((1..=4096).contains(&rows), "Qwen4 MoE compact stage rows {rows}");
        let bf16 = |width: usize| rows.checked_mul(width).and_then(|n| n.checked_mul(2))
            .context("Qwen4 MoE compact stage overflow");
        let width = |a: usize, b: usize| a.checked_mul(b).context("Qwen4 MoE compact stage width overflow");
        let attention = width(cfg.heads, cfg.head_dim)?;
        let kv = width(cfg.kv_heads, cfg.head_dim)?;
        let index_qk = width(cfg.index_heads.checked_add(1).context("Qwen4 MoE index heads overflow")?,
            cfg.index_head_dim)?;
        let shared = cfg.shared_intermediate;
        // The GDN widths from their own fields, checked (the shared helpers multiply unchecked).
        let gdn = cfg.gdn_geometry();
        let gdn_value = width(gdn.value_heads, gdn.value_dim)?;
        let gdn_conv = width(2, width(gdn.key_heads, gdn.key_dim)?)?.checked_add(gdn_value)
            .context("Qwen4 MoE compact stage width overflow")?;
        Ok(Self { rows, extents: BTreeMap::from([
            ("qkv", bf16(gdn_conv.max(width(2, attention)?))?),
            ("z", bf16(gdn_value)?),
            ("k", bf16(kv)?),
            ("v", bf16(kv)?),
            ("index_qk", bf16(index_qk)?),
            ("values", bf16(gdn_value.max(attention))?),
            ("gate", bf16(shared)?),
            ("up", bf16(shared)?),
            ("hidden", bf16(shared)?),
            ("down", bf16(cfg.hidden)?),
            ("logit", bf16(1)?),
        ]) })
    }

    pub fn bytes(&self) -> Result<usize> {
        self.extents.values().try_fold(0usize, |sum, &bytes| sum.checked_add(bytes))
            .context("Qwen4 MoE compact stage sum overflow")
    }
}

/// What a slot's projections run on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SlotScratch {
    /// The exact chain (input, core, output program) of every projection over one merged scratch.
    Chain(ProjectionScratchLayout),
    /// SM120 MUL1 prefill (#912 Track 2, #1025): one scratch and one counter buffer serve every matrix of the slot that
    /// some prefill unit routes ([`Dense::routes`]). At 16 bits `chain` keeps every matrix's exact chain for the units
    /// that don't route; INT8 routes every unit and has none. Prefill slots of a body that is all MUL1 over 128-wide
    /// rotations, when the package has the programs.
    Mul1 { owner: OwnerLayout, chain: Option<ProjectionScratchLayout> },
}

impl SlotScratch {
    /// The exact chain's merged projection scratch, of every matrix the slot runs on it.
    pub fn chain(&self) -> Option<&ProjectionScratchLayout> {
        match self { Self::Chain(layout) => Some(layout), Self::Mul1 { chain, .. } => chain.as_ref() }
    }
    /// The MUL1 prefill owner of the slot.
    pub fn mul1(&self) -> Option<&OwnerLayout> {
        match self { Self::Chain(_) => None, Self::Mul1 { owner, .. } => Some(owner) }
    }
}

/// One coordinator rank's split-core owners: its whole keep-list projections (all trellis or
/// all block FP8), and the decode (`[0]`) and prefill (`[1]`) slots' stage planes and
/// projection scratch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreRankLayout {
    pub body: Vec<CoreWeight>,
    /// The stacked INT8 decode launches the decode slot has programs and room for; empty when it decodes at 16 bits.
    pub a8_stacks: Vec<A8StackKey>,
    pub stages: [CoreStageLayout; 2],
    pub projections: [SlotScratch; 2],
    /// The LM head's target scratch (rank 0 only): the trellis head at the decode width, the
    /// block-FP8 head at its span ([`fp8_head_rows`]).
    pub target_head: Option<ProjectionScratchLayout>,
}

impl CoreRankLayout {
    /// Every independent device request of this rank, by name: each slot's projection
    /// storage owners and stage planes, then the target head's storage owners.
    pub fn requests(&self) -> Result<Vec<(String, u64)>> {
        let mut out = Vec::new();
        for (phase, (stages, projection)) in ["decode", "prefill"].into_iter()
            .zip(self.stages.iter().zip(&self.projections)) {
            if let Some(owner) = projection.mul1() {
                for (name, bytes) in owner.slot(projection.chain())?.owners {
                    out.push((format!("{phase}.{name}"), bytes as u64));
                }
            } else if let Some(chain) = projection.chain() {
                for (owner, bytes) in chain.storage()?.owners {
                    out.push((format!("{phase}.projection.{}", owner.replace(' ', "-")), bytes as u64));
                }
            }
            for (&stage, &bytes) in &stages.extents {
                out.push((format!("{phase}.stage.{stage}"), bytes as u64));
            }
        }
        if let Some(head) = &self.target_head {
            for (owner, bytes) in head.storage()?.owners {
                out.push((format!("target-head.{}", owner.replace(' ', "-")), bytes as u64));
            }
        }
        Ok(out)
    }
}

/// The split core's owners on every coordinator rank and the programs they bind: the dense
/// trellis programs (with any FITQ A8 prefill bundles), or the native FP8 projections.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreCharges {
    pub ranks: Vec<CoreRankLayout>,
    /// The head's scratch for an external drafter (rank 0): the trellis head at the drafter's
    /// block rows, the block-FP8 head at its span.
    pub draft_head: Option<ProjectionScratchLayout>,
    pub head: Option<CoreWeight>,
    pub programs: Vec<String>,
}

impl CoreCharges {
    /// The projection programs every rank loads: all of `core`'s geometries, and the MUL1 prefill programs of the whole
    /// body on a GPU of each SM count in `sms` (the routes depend on it), so that the owner of any rank binds from them.
    #[allow(clippy::too_many_arguments)]
    pub fn loaded_programs(cfg: &Qwen4Config, core: SplitCore<'_>, decode_rows: usize, prefill_rows: usize,
        draft_rows: Option<usize>, prefill: CorePrecision, sms: &[usize], manifest: &serde_json::Value) -> Result<Vec<String>> {
        ensure!(!sms.is_empty(), "Qwen4 MoE split core needs each rank's SM count");
        let mut programs = Vec::new();
        for &gpu in sms {
            for name in Self::from_package(cfg, core, &vec![0; cfg.layers], 1, decode_rows, prefill_rows, draft_rows, prefill,
                &[gpu], manifest)?.programs {
                if !programs.contains(&name) { programs.push(name); }
            }
        }
        Ok(programs)
    }

    /// `core` is the view's split keep-list (`super::core::compact_projections` or
    /// `super::core::fp8_projections`), `owners` the whole-layer owner of each loaded target
    /// layer. Decode slots hold `decode_rows`, prefill slots `prefill_rows`; `draft_rows` is
    /// the external drafter's head capacity. `prefill` says what the FITQ and the MUL1 dense cores run, and
    /// `sms` holds each rank's GPU SM count (the MUL1 prefill routes depend on it).
    #[allow(clippy::too_many_arguments)]
    pub fn from_package(cfg: &Qwen4Config, core: SplitCore<'_>, owners: &[usize],
        ranks: usize, decode_rows: usize, prefill_rows: usize, draft_rows: Option<usize>,
        prefill: CorePrecision, sms: &[usize], manifest: &serde_json::Value) -> Result<Self> {
        Self::from_package_with_routed(cfg, core, owners, ranks, decode_rows, prefill_rows, draft_rows, prefill,
            sms, manifest, Int8Programs::default())
    }

    /// Count the core and active routed exports together before allowing a retry at 16 bits.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn from_package_with_routed(cfg: &Qwen4Config, core: SplitCore<'_>, owners: &[usize],
        ranks: usize, decode_rows: usize, prefill_rows: usize, draft_rows: Option<usize>,
        prefill: CorePrecision, sms: &[usize], manifest: &serde_json::Value, routed: Int8Programs) -> Result<Self> {
        ensure!(sms.len() >= ranks && sms[..ranks].iter().all(|&sms| sms > 0), "Qwen4 MoE split core needs each rank's SM count");
        ensure!(matches!(ranks, 1 | 2) && !owners.is_empty() && owners.len() <= cfg.layers
            && owners.iter().all(|&rank| rank < ranks) && (0..ranks).all(|rank| owners.contains(&rank))
            && (1..=128).contains(&decode_rows) && (1..=4096).contains(&prefill_rows),
            "Qwen4 MoE split core admission geometry");
        let core = match core {
            SplitCore::Trellis(core) => core,
            SplitCore::Fp8(core) => return Self::from_fp8_package(cfg, core, owners, ranks, decode_rows,
                prefill_rows, draft_rows, manifest),
        };
        let mut bodies = vec![Vec::new(); ranks];
        let mut head = None;
        for (stem, projection) in core {
            match stem_layer(stem) {
                Some(layer) if layer < owners.len() => bodies[owners[layer]]
                    .push(CoreWeightLayout::new(projection, TrellisSide::Output, 0, 1)?),
                Some(_) => {}
                None if stem.starts_with("mtp.") => bodies[0]
                    .push(CoreWeightLayout::new(projection, TrellisSide::Output, 0, 1)?),
                None => {
                    ensure!(stem == "lm_head", "{stem}: not a Qwen4 MoE keep-list projection");
                    head = Some(CoreWeightLayout::new(projection, TrellisSide::Output, 0, 1)?);
                }
            }
        }
        ensure!(bodies.iter().all(|body| !body.is_empty()), "every Qwen4 MoE coordinator owns a compact layer");
        Self::trellis_charges(cfg, bodies, head, decode_rows, prefill_rows, draft_rows, prefill, sms, manifest, routed)
    }

    /// The whole draft shares the entry rank's two projection slots. Resolve the union
    /// before sizing them, including any prefill A8 programs needed by the feedback FCs.
    pub(super) fn with_fitq_mtp(&self, plan: &super::fitq2::MtpNative,
        decode_rows: usize, prefill_rows: usize, precision: CorePrecision, sms: &[usize], manifest: &serde_json::Value) -> Result<Self> {
        let trellis = |weight: &CoreWeight| match weight {
            CoreWeight::Trellis(w) => Ok(w.clone()),
            CoreWeight::Fp8(_) => anyhow::bail!("FITQ MTP requires a trellis target"),
        };
        ensure!(!self.ranks.is_empty() && self.ranks.len() == sms.len() && self.draft_head.is_none(),
            "FITQ MTP target ranks or head differ from admission");
        let mut bodies = self.ranks.iter().map(|rank| rank.body.iter().map(trellis).collect::<Result<Vec<_>>>())
            .collect::<Result<Vec<_>>>()?;
        if precision.fitq_decode == Policy::Int8 {
            check_stack_signs(&plan.dense().iter().map(|p| (p.core_weight_layout(), p.sign_in_record.as_str())).collect::<Vec<_>>())?;
        }
        bodies[0].extend(plan.dense().iter().map(|p| p.core_weight_layout()));
        Self::trellis_charges(plan.geometry(), bodies, self.head.as_ref().map(trellis).transpose()?,
            decode_rows, prefill_rows, None, precision, sms, manifest, Int8Programs::default())
    }

    #[allow(clippy::too_many_arguments)]
    fn trellis_charges(cfg: &Qwen4Config, bodies: Vec<Vec<CoreWeightLayout>>, head: Option<CoreWeightLayout>,
        decode_rows: usize, prefill_rows: usize, draft_rows: Option<usize>,
        prefill: CorePrecision, sms: &[usize], manifest: &serde_json::Value,
        mut int8: Int8Programs) -> Result<Self> {
        let fitq_prefill = prefill.fitq;
        let body_rows = prefill_rows.max(decode_rows);
        // The target head runs prefill logits in spans of `head_rows` (compact_logits): a prefill-wide
        // head would charge 4096 F32 vocabulary rows (~4 GB) of scratch for rows that never need it.
        let head_rows = decode_rows.max(draft_rows.unwrap_or(1));
        let mut programs = BTreeSet::new();
        let mut fused = BTreeSet::new();
        let (mut a8, mut a8_decode) = (BTreeMap::new(), BTreeMap::new());
        let mut missing = BTreeSet::new();
        let mut mul1_fused_head = false;
        for (weight, is_head) in bodies.iter().flatten().map(|w| (w, false)).chain(head.iter().map(|w| (w, true))) {
            if weight.codebook.is_fitq() { cuteafd_ffi::dense_trellis::validate_fitq_abi(manifest)?; }
            let book = weight.codebook.native_name(weight.bits);
            let [n, k] = weight.shape;
            if is_head && weight.codebook == Exl3Codebook::Mul1 {
                if let Some(full) = cuteafd_ffi::mul1_dense::manifest_has_mul1_decode(
                    manifest,
                    k,
                    n,
                    weight.width(),
                    1,
                    cuteafd_ffi::mul1_dense::Mul1Output::F32,
                )? {
                    programs.insert(full);
                    mul1_fused_head = true;
                    continue;
                }
            }
            let resolved = cuteafd_ffi::dense_trellis::validate_package_geometry_bits(manifest, k, n, 1,
                weight.width(), book, if is_head { head_rows } else { body_rows },
                if is_head { cuteafd_ffi::dense_trellis::TrellisDType::F32 }
                else { cuteafd_ffi::dense_trellis::TrellisDType::Bf16 })
                .with_context(|| {
                    let markers = bodies.iter().flatten().chain(head.iter())
                        .filter(|w| w.codebook.is_fitq()).map(|w| w.bits);
                    let hint = cuteafd_loader_placement::formats::fitq2::dense_codes_hint(
                        &manifest["families"]["dense_trellis_k6"], markers,
                    ).map(|text| format!(". {text}")).unwrap_or_default();
                    format!("{}: no installed dense trellis program ({book} K{k} N{n}){hint}", weight.stem)
                })?;
            if resolved.len() == 4 { fused.insert((k, n, weight.width(), book, is_head)); }
            programs.extend(resolved);
            // FITQ A8 prefill: a separate bundle, never part of the exact chain (the head never runs A8).
            if fitq_prefill.dense() && !is_head && weight.codebook.is_fitq() {
                let bundle = cuteafd_ffi::dense_trellis::validate_package_a8(manifest, k, n, 1, weight.width(),
                    book, body_rows)?.with_context(|| format!("int8 prefill: the package has no FITQ A8 prefill \
                        program for {} ({book} K{k} N{n}); use placement inputs exported with the A8 ABI or set \
                        EXL3_PREFILL=exact", weight.stem))?;
                a8.insert((k, n, weight.width(), book), bundle.scratch);
                programs.extend(bundle.programs);
            }
            // FITQ INT8 decode, likewise: the decode slot's core (the head decodes at 16 bits).
            if prefill.fitq_decode == Policy::Int8 && !is_head && weight.codebook.is_fitq() {
                let Some(bundle) = cuteafd_ffi::dense_trellis::validate_package_a8_decode(manifest, k, n, 1, weight.width(),
                    book, decode_rows)? else {
                    if missing.insert((k, n, weight.width(), book)) {
                        int8.missing(format!("this build has no int8 decode program for {} ({book} K{k} N{n})", weight.stem));
                    }
                    continue;
                };
                int8.found();
                a8_decode.insert((k, n, weight.width(), book), bundle.scratch);
                programs.extend(bundle.programs);
            }
        }
        let has_fused = |w: &CoreWeightLayout, is_head: bool|
            fused.contains(&(w.shape[1], w.shape[0], w.width(), w.codebook.native_name(w.bits), is_head));
        let projection = |body: &[CoreWeightLayout], rows: usize, prefill: bool| -> Result<ProjectionScratchLayout> {
            let mut result: Option<ProjectionScratchLayout> = None;
            for w in body {
                let book = w.codebook.native_name(w.bits);
                // Each phase has its own INT8 scratch; where an INT8 program replaces the exact
                // core, that phase never runs that core.
                let int8 = if prefill { &a8 } else { &a8_decode };
                let layout = match int8.get(&(w.shape[1], w.shape[0], w.width(), book)) {
                    Some(&bytes) => ProjectionScratchLayout::new_with_fused(w.shape[1], w.shape[0], rows,
                        has_fused(w, false))?.with_a8(bytes)?,
                    None => ProjectionScratchLayout::for_exact_core(w.shape[1], w.shape[0], rows,
                        has_fused(w, false), book, w.width())?,
                };
                match &mut result { Some(result) => result.merge(&layout)?, None => result = Some(layout) }
            }
            result.context("Qwen4 MoE compact rank without projections")
        };
        // The head's exact core at its capacity (FITQ splits every row at K > 1024);
        // SM120 MUL1 heads run fused ABI v16 decode over compact 64 KiB-aligned scratch.
        let head_scratch = |rows: usize| head.as_ref()
            .map(|h| {
                if mul1_fused_head {
                    cuteafd_loader_placement::formats::mul1_routes::Mul1DenseMatrix {
                        k: h.shape[1],
                        n: h.shape[0],
                        bits: h.width(),
                        side: 1,
                        output: cuteafd_ffi::mul1_dense::Mul1Output::F32,
                    }
                    .fused_decode_head_layout(rows)
                } else {
                    ProjectionScratchLayout::for_exact_core(h.shape[1], h.shape[0], rows, has_fused(h, true),
                        h.codebook.native_name(h.bits), h.width())
                }
            })
            .transpose();
        // A body all MUL1 over 128-wide rotations prefills on the shared MUL1 programs where the package has them: the
        // matrices some prefill unit routes ([`Dense::routes`]). At 16 bits the exact chain still serves every matrix in
        // the other units. A package without the programs keeps the exact chain at 16 bits; INT8 has no such fallback.
        let mut mul1_programs = BTreeSet::new();
        let precision = if prefill.mul1 == Policy::Int8 { Precision::A8 } else { Precision::A16 };
        let routed = |w: &CoreWeightLayout| -> Result<Option<Dense>> {
            let matrix = Dense::new(w.shape[1], w.shape[0], w.width(), 1, Output::Bf16)?;
            Ok(matrix.routes(precision, prefill_rows).then_some(matrix))
        };
        let mut mul1_route = |body: &[CoreWeightLayout], sms: usize| -> Result<Option<OwnerLayout>> {
            if body.iter().any(|w| w.codebook != Exl3Codebook::Mul1) { return Ok(None); }
            let matrices = body.iter().map(routed).filter_map(Result::transpose).collect::<Result<Vec<_>>>()?;
            if matrices.is_empty() { return Ok(None); }
            let layout = OwnerLayout::new(matrices, prefill_rows, sms, precision)?;
            if !mul1_prefill::package_has(manifest, &layout) {
                ensure!(precision == Precision::A16, "int8 prefill: the dense trellis package has no MUL1 A8 prefill \
                    programs for this core; use placement inputs exported with them or set EXL3_PREFILL=exact");
                return Ok(None);
            }
            mul1_programs.extend(layout.programs().into_iter().map(|name| format!("{}{name}", cuteafd_ffi::v41_core::PREFIX)));
            Ok(Some(layout))
        };
        let mut stacks = BTreeMap::new();
        if prefill.fitq_decode == Policy::Int8 {
            for key in bodies.iter().flat_map(|body| stack_keys(body)).collect::<BTreeSet<_>>() {
                let Some(bundle) = cuteafd_ffi::dense_trellis::package_a8_stack(manifest, &key, decode_rows)? else {
                    int8.missing(format!("this build has no stacked int8 decode program for K{} N{:?} ({})",
                        key.input(), key.widths(), key.codebook()));
                    continue;
                };
                int8.found();
                programs.extend(bundle.programs);
                if key.widths() == [cfg.shared_intermediate; 2] {
                    if !manifest["programs"].as_array().is_some_and(|all| all.iter().any(|p| p["name"] == A8_JOINED_ACT)) {
                        int8.missing(format!("this build lacks {A8_JOINED_ACT}, which reads the stacked gate and up rows"));
                    }
                    programs.insert(A8_JOINED_ACT.to_owned());
                }
                stacks.insert(key, bundle.scratch);
            }
        }
        int8.decode("qwen4moe")?;
        let ranks = bodies.into_iter().enumerate().map(|(rank, body)| -> Result<CoreRankLayout> {
            let a8_stacks = if stacks.is_empty() { BTreeSet::new() } else { stack_keys(&body) };
            let mut decode = projection(&body, decode_rows, false)?;
            for key in &a8_stacks { decode.cover_a8_stack(key.output(), stacks[key])?; }
            let prefill = match mul1_route(&body, sms[rank])? {
                Some(owner) => SlotScratch::Mul1 { chain: (owner.precision == Precision::A16)
                    .then(|| projection(&body, prefill_rows, true)).transpose()?, owner },
                None => SlotScratch::Chain(projection(&body, prefill_rows, true)?),
            };
            Ok(CoreRankLayout {
                stages: [CoreStageLayout::new(cfg, decode_rows)?, CoreStageLayout::new(cfg, prefill_rows)?],
                projections: [SlotScratch::Chain(decode), prefill],
                a8_stacks: a8_stacks.into_iter().collect(),
                target_head: if rank == 0 { head_scratch(decode_rows)? } else { None },
                body: body.into_iter().map(CoreWeight::Trellis).collect(),
            })
        }).collect::<Result<Vec<_>>>()?;
        let draft_head = draft_rows.map(head_scratch).transpose()?.flatten();
        programs.extend(mul1_programs);
        Ok(Self { ranks, draft_head, head: head.map(CoreWeight::Trellis), programs: programs.into_iter().collect() })
    }

    /// `fp8-compact`: each body projection binds the canonical block-128 W8A16 GEMV stage of
    /// the decode width (`m64`, or `m128` above 64 rows) for decode and verify, and its own
    /// capacity stage for prefill; the route is chosen by the phase, never by the row count.
    /// The F32 head runs spans of the decode GEMV stage. Every program declares the one
    /// 256-byte scratch plane, so each slot (and each head) charges exactly that.
    #[allow(clippy::too_many_arguments)]
    fn from_fp8_package(cfg: &Qwen4Config, core: &BTreeMap<String, [usize; 2]>, owners: &[usize],
        ranks: usize, decode_rows: usize, prefill_rows: usize, draft_rows: Option<usize>,
        manifest: &serde_json::Value) -> Result<Self> {
        use cuteafd_ffi::native_attention::{validate_decode_package_geometry, validate_package_geometry};
        let mut bodies = vec![Vec::new(); ranks];
        let mut head = None;
        for (stem, &shape) in core {
            let layout = super::weight_layout::fp8_weight(stem, shape);
            match stem_layer(stem) {
                Some(layer) if layer < owners.len() => bodies[owners[layer]].push(layout),
                Some(_) => {}
                None => {
                    ensure!(stem == "lm_head", "{stem}: not a Qwen4 MoE keep-list projection");
                    head = Some(layout);
                }
            }
        }
        ensure!(bodies.iter().all(|body| !body.is_empty()), "every Qwen4 MoE coordinator owns an fp8-compact layer");
        let head = head.context("Qwen4 MoE fp8-compact converts the LM head with the keep-list")?;
        let head_rows = fp8_head_rows(decode_rows)?;
        let checked = |stem: &str, phase: &str, resolved: std::result::Result<(String, usize),
            cuteafd_ffi::native_attention::NativeProjectionError>| -> Result<String> {
            let (name, scratch) = resolved.with_context(|| format!("{stem}: no installed native FP8 {phase}                 projection; export the placement inputs with the Qwen4 MoE native_attention shapes"))?;
            ensure!(scratch == FP8_SCRATCH_BYTES, "{name}: native FP8 scratch {scratch} B, admitted                 {FP8_SCRATCH_BYTES} B");
            Ok(name)
        };
        let mut programs = BTreeSet::new();
        for weight in bodies.iter().flatten() {
            let [n, k] = weight.shape;
            programs.insert(checked(&weight.stem, "decode",
                validate_decode_package_geometry(manifest, k, n, decode_rows, ProjectionOutput::Bf16))?);
            programs.insert(checked(&weight.stem, "prefill",
                validate_package_geometry(manifest, k, n, prefill_rows, ProjectionOutput::Bf16))?);
        }
        let [n, k] = head.shape;
        programs.insert(checked("lm_head", "head",
            validate_decode_package_geometry(manifest, k, n, head_rows, ProjectionOutput::F32))?);
        let ranks = bodies.into_iter().enumerate().map(|(rank, body)| -> Result<CoreRankLayout> {
            Ok(CoreRankLayout {
                stages: [CoreStageLayout::new(cfg, decode_rows)?, CoreStageLayout::new(cfg, prefill_rows)?],
                projections: [SlotScratch::Chain(fp8_scratch(decode_rows)), SlotScratch::Chain(fp8_scratch(prefill_rows))],
                target_head: (rank == 0).then(|| fp8_scratch(head_rows)),
                a8_stacks: Vec::new(),
                body: body.into_iter().map(CoreWeight::Fp8).collect(),
            })
        }).collect::<Result<Vec<_>>>()?;
        Ok(Self { ranks, draft_head: draft_rows.map(|_| fp8_scratch(head_rows)), head: Some(CoreWeight::Fp8(head)),
            programs: programs.into_iter().collect() })
    }

    /// Whether the keep-list is block FP8 (`fp8-compact`) rather than trellis.
    pub fn fp8(&self) -> bool {
        matches!(self.head, Some(CoreWeight::Fp8(_)))
    }

    /// The external drafter's head scratch requests, by name (rank 0).
    pub fn draft_requests(&self) -> Result<Vec<(String, u64)>> {
        let Some(head) = &self.draft_head else { return Ok(Vec::new()) };
        Ok(head.storage()?.owners.into_iter()
            .map(|(owner, bytes)| (format!("draft-head.{}", owner.replace(' ', "-")), bytes as u64)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Result<Qwen4Config> {
        let config = serde_json::from_str(include_str!("../../../../cuteafd-loader/tests/fixtures/qwen4_moe_text_config.json"))?;
        Ok(Qwen4Config::from_moe_hf(&config)?)
    }

    /// A layer stacks a group only when every matrix of it is there, in one FITQ code and one input width.
    #[test]
    fn stacks_need_a_whole_group_of_one_code() {
        let weight = |layer: &str, leaf: &str, n: usize, bits: usize, codebook| CoreWeightLayout { stem: format!("{layer}{leaf}"),
            side: TrellisSide::Output, rank: 0, ranks: 1, shape: [n, 2048], bytes: 0, bits, codebook };
        let attention = |layer: &str, bits: [usize; 4], book| A8_STACKS[0].iter().zip([8192, 512, 512, 640]).zip(bits)
            .map(|(((_, leaf), n), bits)| weight(layer, leaf, n, bits, book)).collect::<Vec<_>>();
        let widths = |body: &[CoreWeightLayout]| stack_keys(body).into_iter().map(|key| key.widths().to_vec()).collect::<Vec<_>>();
        let (fitq, q4k6) = (Exl3Codebook::FitqF32, cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6);
        let full = attention("model.language_model.layers.3.", [q4k6; 4], fitq);
        assert_eq!(widths(&full), [vec![8192, 512, 512, 640]]);
        assert_eq!(widths(&[full.clone(), attention("model.language_model.layers.7.", [q4k6; 4], fitq)].concat()).len(), 1, "one per shape");
        // `k_proj` of another layer never completes a group, and neither code nor codebook may differ.
        assert!(widths(&full[..3]).is_empty());
        let mut split = full.clone();
        split[1].stem = "model.language_model.layers.4.self_attn.k_proj".into();
        assert!(widths(&split).is_empty());
        assert!(widths(&attention("model.language_model.layers.3.", [q4k6, 8, q4k6, q4k6], fitq)).is_empty());
        assert!(widths(&attention("model.language_model.layers.3.", [q4k6; 4], Exl3Codebook::Mul1)).is_empty());
        let shared = A8_STACKS[1].iter().map(|(_, leaf)| weight("mtp.layers.0.", leaf, 512, q4k6, fitq)).collect::<Vec<_>>();
        assert_eq!(widths(&shared), [vec![512, 512]], "the draft layer's too");
    }

    /// Only matrices that run as one launch need one record, in the target and in the draft layer.
    #[test]
    fn int8_decode_needs_one_sign_record_per_stack() {
        let q4k6 = cuteafd_loader_io::formats::exl3_storage::FITQ_Q4K6;
        let leaves = A8_STACKS.iter().flat_map(|stack| stack.iter()).map(|(_, leaf)| *leaf).zip([8192, 512, 512, 640, 512, 512]);
        for layer in ["model.language_model.layers.3.", "mtp.layers.0."] {
            // `code`: matrix `.0` has the code `.1`; `sign`: that matrix has a record of its own.
            let with = |code: Option<(usize, usize)>, sign: Option<usize>| check_stack_signs(&leaves.clone().enumerate().map(|(i, (leaf, n))|
                (CoreWeightLayout { stem: format!("{layer}{leaf}"), side: TrellisSide::Output, rank: 0, ranks: 1, shape: [n, 2048], bytes: 0,
                    bits: code.filter(|code| code.0 == i).map_or(q4k6, |code| code.1), codebook: Exl3Codebook::FitqF32 },
                    if Some(i) == sign { "other" } else if i < 4 { "attention" } else { "mlp" })).collect::<Vec<_>>());
            with(None, None).unwrap();
            for (own, (leaf, _)) in leaves.clone().enumerate() {
                let error = with(None, Some(own)).unwrap_err();
                assert!(error.is::<NoInt8>(), "{error}");
                let error = error.to_string();
                assert!(error.contains(&format!("{layer}{leaf} (other)")) && error.contains("EXL3_DECODE=exact"), "{error}");
                // With another code the group runs one by one, whichever matrix has the record of its own.
                let group = if own < 4 { 0..4 } else { 4..6 };
                for coded in 0..6 { assert_eq!(with(Some((coded, 8)), Some(own)).is_ok(), group.contains(&coded), "{own} {coded}"); }
            }
        }
    }

    #[test]
    fn stages_cover_every_projection_and_stage_operand() -> Result<()> {
        let cfg = cfg()?;
        let stage = CoreStageLayout::new(&cfg, 64)?;
        let row = |name: &str| stage.extents[name] / 64 / 2;
        assert_eq!(row("qkv"), cfg.gdn_conv_width().max(2 * cfg.heads * cfg.head_dim));
        assert_eq!(row("z"), cfg.gdn_value_width());
        assert_eq!(row("values"), cfg.gdn_value_width().max(cfg.heads * cfg.head_dim));
        assert_eq!(row("index_qk"), (cfg.index_heads + 1) * cfg.index_head_dim);
        assert_eq!((row("gate"), row("down"), row("logit")), (cfg.shared_intermediate, cfg.hidden, 1));
        assert_eq!(stage.bytes()?, stage.extents.values().sum::<usize>());
        assert!(CoreStageLayout::new(&cfg, 0).is_err() && CoreStageLayout::new(&cfg, 4097).is_err());
        // Unbounded config dimensions are refused as an error, never a wrapped or panicking extent.
        for oversized in [Qwen4Config { heads: usize::MAX, ..cfg.clone() },
            Qwen4Config { kv_heads: usize::MAX / 2, ..cfg.clone() },
            Qwen4Config { index_heads: usize::MAX, ..cfg.clone() },
            Qwen4Config { shared_intermediate: usize::MAX / 2, ..cfg.clone() },
            Qwen4Config { gdn_value_heads: usize::MAX, ..cfg.clone() },
            Qwen4Config { gdn_key_heads: usize::MAX / 2, ..cfg.clone() }] {
            assert!(CoreStageLayout::new(&oversized, 64).is_err());
        }
        Ok(())
    }

    #[test]
    fn stems_name_their_layer_and_stage_programs_follow_the_decode_capacity() {
        assert_eq!(stem_layer("model.language_model.layers.17.linear_attn.in_proj_qkv"), Some(17));
        assert_eq!(stem_layer("lm_head"), None);
        let names = stage_program_names(64);
        assert!(names.contains(&"qwen4moe_gdn_projected_m64".to_owned())
            && names.contains(&"qwen4moe_gdn_projected_m4096".to_owned()) && names.len() == 6);
        assert!(stage_program_names(128).contains(&"qwen4moe_gdn_projected_m128".to_owned()));
    }

    #[test]
    fn mul1_lm_head_uses_fused_decode_and_realizes_exact_vram_savings() -> Result<()> {
        use cuteafd_ffi::mul1_dense::{
            fused_decode_policy, mul1_decode_full_name, mul1_decode_stem, Mul1Output,
            FUSED_DECODE_ABI_VERSION, FUSED_DECODE_POINTERS, FUSED_DECODE_ROWS,
            FUSED_DECODE_SCALARS,
        };
        use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
        use serde_json::json;

        let cfg = cfg()?;
        let (k, n) = (cfg.hidden, cfg.vocab_size);
        assert_eq!((k, n), (2048, 248320));
        let body_stem = "model.language_model.layers.0.mlp.shared_expert.down_proj";
        let (bk, bn) = (cfg.shared_intermediate, cfg.hidden);

        let build_core = |bits: usize, head_book: Exl3Codebook| {
            BTreeMap::from([
                (body_stem.to_owned(), CoreProjection {
                    stem: body_stem.to_owned(), bits, codebook: Exl3Codebook::Mul1,
                    shape: [bn, bk], stored_outputs: bn, split: CoreSplit::Whole,
                    source_bytes: 0,
                }),
                ("lm_head".to_owned(), CoreProjection {
                    stem: "lm_head".to_owned(), bits, codebook: head_book,
                    shape: [n, k], stored_outputs: n, split: CoreSplit::Whole,
                    source_bytes: 0,
                }),
            ])
        };
        let ptrs = |ps: &[&str]| ps.iter().map(|p| json!({"name": p})).collect::<Vec<_>>();
        let shape_entries = |shape: &str, sk: usize, sn: usize, bits: usize, book: &str, out_dt: &str| {
            let core_name = format!("trellis_{shape}_{book}{}", if bits == 8 { "_k8" } else { "" });
            let is_fitq = book.starts_with("fitq_");
            let in_name = if is_fitq {
                format!("trellis_input_k{sk}_bf16_fitq2")
            } else {
                format!("trellis_input_k{sk}_bf16")
            };
            let out_name = format!("trellis_output_n{sn}_{out_dt}");
            let mut in_geom = json!({"features": sk, "input_dtype": "bf16", "max_rows": 4096});
            if is_fitq {
                in_geom["k_order"] = json!("fitq2");
            }
            let mut policy = json!({
                "shape": shape, "input_features": sk, "output_features": sn,
                "sharded_side": 1, "bits": bits, "codebook": book,
                "native_program": core_name, "native_input": in_name, "output_program": out_name,
            });
            let mut progs = vec![
                json!({"name": format!("dense_trellis_k6_{core_name}"), "capacity_rows": 4096,
                    "geometry": {"abi_version": 1, "input_features": sk, "output_features": sn, "bits": bits,
                        "codebook": book, "sharded_side": 1, "rotation_count": 1, "max_rows": 4096,
                        "split_k_blocks": 8, "splits": sk.div_ceil(1024), "ctas_per_sm": 4},
                    "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]),
                    "scalars": [json!({"type": "int32"}), json!({"type": "int32"}), json!({"type": "int32"})],
                    "scratch_bytes_at_capacity": {"partial": 4096 * sk.div_ceil(1024) * sn * 4}}),
                json!({"name": format!("dense_trellis_k6_{in_name}"), "capacity_rows": 4096,
                    "geometry": in_geom,
                    "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales"]),
                    "scalars": [json!({"type": "int32"}), json!({"type": "int32"})],
                    "scratch_bytes_at_capacity": {}}),
                json!({"name": format!("dense_trellis_k6_{out_name}"), "capacity_rows": 4096,
                    "geometry": {"features": sn, "output_dtype": out_dt, "max_rows": 4096},
                    "pointers": ptrs(&["input", "svh", "output"]),
                    "scalars": [json!({"type": "int32"}), json!({"type": "int32"})],
                    "scratch_bytes_at_capacity": {}}),
            ];
            if bits == 8 {
                let fused = format!("trellis_{shape}_{book}_k8_fused");
                policy["fused_program"] = json!(fused);
                progs.push(json!({"name": format!("dense_trellis_k6_{fused}"), "capacity_rows": 129,
                    "geometry": {"abi_version": 1, "fused_transform": true, "input_features": sk, "output_features": sn,
                        "bits": 8, "codebook": book, "sharded_side": 1, "max_rows": 129, "split_k_blocks": 8,
                        "splits": sk.div_ceil(1024), "input_dtype": "bf16", "output_dtype": out_dt, "ctas_per_sm": 4,
                        "exact_row_cap": 129, "decode_route_thresholds": []},
                    "pointers": ptrs(&["x", "payload", "suh", "svh", "scratch", "output"]),
                    "scalars": [json!({"type": "int32"}), json!({"type": "int32"})],
                    "scratch_bytes_at_capacity": {"scratch": cuteafd_ffi::dense_trellis::fused_scratch_bytes(129, sk, sn).unwrap()}}));
            }
            (policy, progs)
        };
        let build_manifest = |bits: usize, head_book: &str, with_mul1: bool| {
            let (bp, mut progs) = shape_entries("qwen4moe_shared_down", bk, bn, bits, "mul1", "bf16");
            let (hp, hprogs) = shape_entries("qwen4moe_lm_head", k, n, bits, head_book, "f32");
            progs.extend(hprogs);
            let mut core_meta = json!({"abi_version": 1, "row_policies": [bp, hp]});
            if with_mul1 {
                let pol = fused_decode_policy(k, n, bits, 1, Mul1Output::F32).unwrap();
                let stem = mul1_decode_stem(k, n, bits, 1, Mul1Output::F32);
                let full = mul1_decode_full_name(k, n, bits, 1, Mul1Output::F32);
                core_meta["mul1_programs"] = json!([stem]);
                progs.push(json!({
                    "name": full, "capacity_rows": FUSED_DECODE_ROWS,
                    "geometry": {
                        "abi_version": FUSED_DECODE_ABI_VERSION, "v41_mul1_fused": true,
                        "input_features": k, "output_features": n, "bits": bits, "codebook": "mul1",
                        "sharded_side": 1, "output_dtype": "f32", "max_rows": FUSED_DECODE_ROWS,
                        "exact_row_cap": FUSED_DECODE_ROWS, "splits": pol.splits,
                        "k_granularity": pol.k_granularity, "pre_rot_thresh": pol.pre_rot_thresh,
                        "par_red_thresh": pol.par_red_thresh, "mma_mode": pol.mma_mode,
                        "x_rot_dtype": pol.x_rot_dtype(), "counters_zero_on_create": true,
                    },
                    "pointers": FUSED_DECODE_POINTERS.iter().map(|p| json!({"name": p})).collect::<Vec<_>>(),
                    "scalars": FUSED_DECODE_SCALARS.iter().map(|s| json!({"name": s, "type": "int32"})).collect::<Vec<_>>(),
                    "scratch_bytes_at_capacity": {
                        "x_rot": pol.x_rot_bytes(FUSED_DECODE_ROWS, k).unwrap(),
                        "partial": pol.partial_bytes(FUSED_DECODE_ROWS, n).unwrap(),
                        "counters": pol.counter_bytes(FUSED_DECODE_ROWS, n).unwrap(),
                    },
                }));
            }
            json!({"families": {"dense_trellis_k6": core_meta}, "programs": progs})
        };

        let exact = cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact;
        let owners = [0usize];
        for bits in [6usize, 8] {
            let core = build_core(bits, Exl3Codebook::Mul1);
            let legacy_m = build_manifest(bits, "mul1", false);
            let fused_m = build_manifest(bits, "mul1", true);
            for (decode_rows, min_saving_mib) in [(64usize, 181.8), (128, 363.7)] {
                let before = CoreCharges::from_package(&cfg, SplitCore::Trellis(&core), &owners, 1,
                    decode_rows, 2048, Some(decode_rows), CorePrecision::EXACT, &[188], &legacy_m)?;
                let after = CoreCharges::from_package(&cfg, SplitCore::Trellis(&core), &owners, 1,
                    decode_rows, 2048, Some(decode_rows), CorePrecision::EXACT, &[188], &fused_m)?;
                assert!(after.ranks[0].target_head.as_ref().unwrap().is_mul1_fused());
                assert!(after.draft_head.as_ref().unwrap().is_mul1_fused());
                assert!(after.programs.contains(&mul1_decode_full_name(k, n, bits, 1, Mul1Output::F32)));
                // Body projection scratch is 100% untouched.
                assert_eq!(after.ranks[0].projections, before.ranks[0].projections);

                let target_before = before.ranks[0].target_head.as_ref().unwrap().bytes()?;
                let target_after = after.ranks[0].target_head.as_ref().unwrap().bytes()?;
                let saving_mib = (target_before - target_after) as f64 / (1024.0 * 1024.0);
                assert!(saving_mib >= min_saving_mib, "qwen4moe K{bits} r{decode_rows}: {saving_mib:.2} MiB");

                let reqs = after.ranks[0].requests()?;
                assert!(reqs.iter().any(|(id, _)| id == "target-head.mul1_scratch"));
                assert!(reqs.iter().any(|(id, _)| id == "target-head.mul1_fixed"));
                let draft_reqs = after.draft_requests()?;
                assert!(draft_reqs.iter().any(|(id, _)| id == "draft-head.mul1_scratch"));
                assert!(draft_reqs.iter().any(|(id, _)| id == "draft-head.mul1_fixed"));
            }
            // MCG head stays strictly on the legacy path even when mul1_programs is present.
            let mcg_core = build_core(bits, Exl3Codebook::Mcg);
            let mcg_m = build_manifest(bits, "mcg", true);
            let mcg = CoreCharges::from_package(&cfg, SplitCore::Trellis(&mcg_core), &owners, 1, 64, 2048, None, CorePrecision::EXACT, &[188], &mcg_m)?;
            assert!(!mcg.ranks[0].target_head.as_ref().unwrap().is_mul1_fused());

            // Drifted mul1_programs entry fails closed.
            let mut bad = fused_m.clone();
            bad["programs"].as_array_mut().unwrap().last_mut().unwrap()["scratch_bytes_at_capacity"]["x_rot"] = json!(0);
            assert!(CoreCharges::from_package(&cfg, SplitCore::Trellis(&core), &owners, 1, 64, 2048, None, CorePrecision::EXACT, &[188], &bad).is_err());
        }
        Ok(())
    }
    /// A MUL1 body prefills on the shared MUL1 programs where the package states them: one owner per rank replaces the
    /// prefill slot's exact-chain scratch, and its programs join the loaded code. Without them the chain stays at 16
    /// bits; INT8 (`core:int8`) without its programs is refused. Decode slots and the head never change.
    #[test]
    fn mul1_bodies_prefill_on_the_shared_programs_where_the_package_has_them() -> Result<()> {
        use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
        use cuteafd_loader_placement::plan::fitq_prefill::Request;
        let cfg = cfg()?;
        let projection = |stem: &str, [n, k]: [usize; 2]| (stem.to_owned(), CoreProjection { stem: stem.to_owned(), bits: 6,
            codebook: Exl3Codebook::Mul1, shape: [n, k], stored_outputs: n, split: CoreSplit::Whole, source_bytes: 0 });
        let core = BTreeMap::from([
            projection("model.language_model.layers.0.linear_attn.in_proj_qkv", [8192, 2048]),
            projection("model.language_model.layers.0.linear_attn.out_proj", [2048, 4096]),
            projection("model.language_model.layers.0.mlp.shared_expert.down_proj", [2048, 512]),
            projection("lm_head", [cfg.vocab_size, 2048]),
        ]);
        let chain = cuteafd_loader_placement::plan::testing::qwen4_moe_compact_programs(&core);
        let mut routed = chain.clone();
        let names = ["v41_h128_ingress_bf16", "v41_staged_ingress", "v41_h128_quant_a8", "v41_mul1_unpack_k6_s1",
            "v41_prefill_unpacked_bf16", "v41_prefill_a16_k6_s1_bf16", "v41_prefill_a8_k6_s1_bf16"];
        routed["families"]["dense_trellis_k6"]["v41_programs"] = serde_json::json!(names);
        let charge = |manifest: &serde_json::Value, request: Request, prefill_rows: usize| CoreCharges::from_package(&cfg,
            SplitCore::Trellis(&core), &[0], 1, 64, prefill_rows, None, request.core_prefill(), &[188], manifest);
        // At 16 bits the wide matrices route from 1536 rows and the exact chain keeps every matrix for shorter units
        // (and the tall out_proj, K 4096 > N 2048, always); INT8 routes every matrix at every width.
        let a16_owner = OwnerLayout::new(vec![Dense::new(2048, 8192, 6, 1, Output::Bf16)?, Dense::new(512, 2048, 6, 1, Output::Bf16)?],
            4096, 188, Precision::A16)?;
        // A prefill unit narrower than [`mul1_prefill::ROUTE_MIN_ROWS`] never routes at 16 bits.
        assert!(matches!(charge(&routed, Request::Auto, 1024)?.ranks[0].projections[1], SlotScratch::Chain(_)));
        for prefill_rows in [2048, 4096] {
            let before = charge(&chain, Request::Auto, prefill_rows)?;
            let after = charge(&routed, Request::Auto, prefill_rows)?;
            assert!(matches!(before.ranks[0].projections[1], SlotScratch::Chain(_)));
            let SlotScratch::Mul1 { owner, chain: rest } = &after.ranks[0].projections[1] else { panic!("the prefill slot keeps the chain") };
            assert_eq!(*owner, OwnerLayout { capacity: prefill_rows, ..a16_owner.clone() });
            let SlotScratch::Chain(whole) = &before.ranks[0].projections[1] else { unreachable!() };
            assert_eq!(rest.as_ref(), Some(whole));
            assert_eq!((&after.ranks[0].projections[0], &after.ranks[0].target_head), (&before.ranks[0].projections[0], &before.ranks[0].target_head));
            assert!(owner.programs().iter().all(|name| after.programs.contains(&format!("dense_trellis_k6_{name}"))));
            assert!(!after.programs.iter().any(|name| name.contains("_a8_")), "A16 binds no INT8 program");
            let bytes = |charges: &CoreCharges| charges.ranks[0].requests().map(|requests| requests.iter()
                .filter(|(name, _)| name.starts_with("prefill.") && !name.starts_with("prefill.stage")).map(|(_, bytes)| *bytes).sum::<u64>());
            // One aligned slot serves both paths. Only counters are independent.
            let (chain_bytes, route_bytes) = (bytes(&before)?, bytes(&after)?);
            let separate = owner.bytes()?.iter().map(|(_, b)| *b as u64).sum::<u64>();
            assert_eq!(route_bytes, owner.slot(rest.as_ref())?.owners.iter().map(|(_, b)| *b as u64).sum::<u64>());
            assert!(route_bytes < chain_bytes + separate, "{prefill_rows} rows: route {route_bytes} B, chain {chain_bytes} B");
            assert!(after.ranks[0].requests()?.iter().any(|(name, _)| name == "prefill.mul1-prefill.counters"));
            // INT8 on the dense core only, as the cards report it; exact keeps the 16-bit route.
            let a8 = charge(&routed, "core:int8,rtx:exact".parse().map_err(anyhow::Error::msg)?, prefill_rows)?;
            let SlotScratch::Mul1 { owner, chain: None } = &a8.ranks[0].projections[1] else { panic!("INT8 prefill routes every matrix") };
            assert_eq!((owner.precision, owner.matrices.len()), (Precision::A8, 3));
            assert!(a8.programs.contains(&"dense_trellis_k6_v41_prefill_a8_k6_s1_bf16".to_owned()));
            assert_eq!(charge(&routed, Request::Exact, prefill_rows)?.ranks[0].projections[1], after.ranks[0].projections[1]);
            let refused = charge(&chain, "core:int8".parse().map_err(anyhow::Error::msg)?, prefill_rows).unwrap_err();
            assert!(format!("{refused:#}").contains("no MUL1 A8 prefill programs"), "{refused:#}");
        }
        // Every rank binds its owner's programs from the one loaded list: at 4096 rows the unpacked route's fill test
        // depends on the GPU's SM count, so the list holds the routes of each coordinator GPU.
        let programs = |sms: usize| CoreCharges::from_package(&cfg, SplitCore::Trellis(&core), &[0], 1, 64, 4096, None,
            Request::Auto.core_prefill(), &[sms], &routed).map(|charges| charges.programs);
        let full = programs(188)?;
        let (other, theirs) = (1..188).rev().find_map(|sms| programs(sms).ok().filter(|p| *p != full).map(|p| (sms, p)))
            .expect("a GPU whose SM count changes the routes");
        let loaded = |sms: &[usize]| CoreCharges::loaded_programs(&cfg, SplitCore::Trellis(&core), 64, 4096, None,
            Request::Auto.core_prefill(), sms, &routed);
        // With rank 0 on the smaller GPU, rank 0's routes alone leave out a program of rank 1's.
        let lacks = |list: &[String], of: &[String]| of.iter().any(|name| !list.contains(name));
        assert!(lacks(&theirs, &full) || lacks(&full, &theirs), "{other} SMs");
        let both = loaded(&[other, 188])?;
        assert!(!lacks(&both, &full) && !lacks(&both, &theirs), "{other} and 188 SMs");
        assert_eq!(both.len(), both.iter().collect::<std::collections::BTreeSet<_>>().len());
        assert_eq!(loaded(&[188, 188])?, full);
        assert!(loaded(&[]).is_err());
        // A package that misses one program the routes name keeps the chain.
        let mut partial = routed.clone();
        partial["families"]["dense_trellis_k6"]["v41_programs"] =
            serde_json::json!(names.iter().filter(|name| **name != "v41_prefill_a16_k6_s1_bf16").collect::<Vec<_>>());
        assert!(matches!(charge(&partial, Request::Auto, 4096)?.ranks[0].projections[1], SlotScratch::Chain(_)));
        Ok(())
    }
}
