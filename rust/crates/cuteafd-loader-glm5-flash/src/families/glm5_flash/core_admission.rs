//! Exact native K6 storage beside the Flash execution slots.
#[cfg(any(test, feature = "test-support"))]
#[doc(hidden)]
pub mod fixture;
use super::{core::CoreInventory, GlmNextConfig};
use cuteafd_loader_io::{formats::dense_trellis::TrellisSide};
use cuteafd_loader_placement::formats::fitq2::dense_codes_hint;
use cuteafd_loader_placement::{formats::trellis_core::CoreWeightLayout, formats::trellis_core::ProjectionScratchLayout};
use cuteafd_loader_placement::formats::mul1_prefill::{self, Dense, OwnerLayout, Output, Precision};
use cuteafd_loader_placement::plan::fitq_prefill::{CorePrecision, Policy};
use anyhow::{ensure, Context, Result};
use cuteafd_ffi::dense_trellis::{A8StackKey, FITQ_A8_DECODE_MAX_ROWS, package_a8_stack, validate_package_a8_decode_striped};
use cuteafd_loader_placement::plan::{fitq_decode::{NoInt8, Request}, fitq_programs::Int8Programs};

/// Routed INT8 requires all experts resident on RTX.
pub fn check_decode(request: Request, rows: usize, sparks: bool) -> Result<()> {
    request.check_dense_rows(rows)?;
    request.opt_in().check_routed_rows(rows)?;
    request.opt_in().check_spark_layers(sparks)
}

impl CoreInventory {
    /// Check before the no-body fast path in both layout selection and admission.
    pub fn check_decode_body(&self, policy: Policy) -> Result<()> {
        ensure!(!policy.dense() || self.runs_fitq(), NoInt8("this checkpoint's dense core has no FITQ matrices".into()));
        Ok(())
    }

    /// Whether the installed programs decode this core in INT8, with the MLA layers split over the cards and with whole
    /// ones on each. A build with only some of the programs is refused, and one with none says so with [`NoInt8`].
    pub fn check_int8_decode(&self, cfg: &GlmNextConfig, ranks: usize, decode_rows: usize, manifest: &serde_json::Value)
        -> Result<()> {
        self.check_decode_body(Policy::Int8)?;
        let whole = vec![0; cfg.layers];
        let owners = [None, Some(whole.as_slice())];
        self.int8_decode(cfg, cfg.layers, ranks, &owners[..ranks], decode_rows, manifest).map(drop)
    }

    /// The INT8 decode programs of every body matrix and stack under each of `owners`, the homes of the MLA layers.
    fn int8_decode(&self, cfg: &GlmNextConfig, layers: usize, ranks: usize, owners: &[Option<&[u8]>], decode_rows: usize,
        manifest: &serde_json::Value) -> Result<Int8Decode> {
        let mut found = Int8Decode { stacks: vec![BTreeMap::new(); ranks], ..Default::default() };
        let mut installed = Int8Programs::default();
        // Each missing program once, with the first matrix that needs it.
        let (mut missing, mut named) = (BTreeSet::new(), Vec::new());
        for (owners, layer) in owners.iter().flat_map(|owners| (0..layers).map(move |layer| (owners, layer))) {
            let owner = owners.and_then(|o| (cfg.attention[layer] == super::GlmNextAttention::Mla).then_some(o[layer]));
            for (rank, weights) in self.layer_weights(cfg, layer, ranks, owner)?.into_iter().enumerate() {
                for weight in weights.values() {
                    let key = decode_key(weight);
                    if found.scratch.contains_key(&key) || missing.contains(&key) { continue; }
                    let (k, n, side, bits, book) = key;
                    match validate_package_a8_decode_striped(manifest, k, n, side, bits, book, decode_rows)
                        .with_context(|| weight.stem.clone())? {
                        Some(bundle) => {
                            installed.found();
                            found.scratch.insert(key, bundle.scratch);
                            found.programs.extend(bundle.programs);
                        }
                        None => {
                            missing.insert(key);
                            named.push(format!("{} ({book} K{k} N{n} side {side})", weight.stem));
                        }
                    }
                }
                for group in STACK_GROUPS {
                    let Some(matrices) = group.iter().map(|&name| weights.get(name).map(|w|
                        (w.shape, w.width(), w.codebook.native_name(w.bits),
                            self.sign_in.get(&w.stem).filter(|_| w.side == TrellisSide::Output)))).collect::<Option<Vec<_>>>()
                        else { continue; };
                    let Some(key) = stack_key(&matrices)
                        .with_context(|| format!("GLM Flash layer {layer} group {group:?}"))? else { continue; };
                    if found.stacks[rank].contains_key(&key) { continue; }
                    match package_a8_stack(manifest, &key, decode_rows.min(FITQ_A8_DECODE_MAX_ROWS))
                        .with_context(|| format!("GLM Flash layer {layer} group {group:?}"))? {
                        Some(stack) => {
                            installed.found();
                            found.programs.extend(stack.programs);
                            found.stacks[rank].insert(key, stack.scratch);
                        }
                        None => {
                            let name = format!("the stack {} ({} N{})", group.join("+"), matrices[0].2, matrices[0].0[0]);
                            if !named.contains(&name) { named.push(name); }
                        }
                    }
                }
            }
        }
        if !named.is_empty() {
            installed.missing(format!("no INT8 decode program for the dense core: {}", named.join(", ")));
        }
        installed.decode("glmf")?;
        Ok(found)
    }
}

/// What tells the programs of a dense matrix apart: inputs, outputs, side, width and codebook.
type DecodeKey = (usize, usize, usize, usize, &'static str);

fn decode_key(w: &CoreWeightLayout) -> DecodeKey {
    (w.shape[1], w.shape[0], if w.side == TrellisSide::Input { 2 } else { 1 }, w.width(), w.codebook.native_name(w.bits))
}

/// The INT8 decode programs of a core: scratch bytes by matrix, and by stack on each rank.
#[derive(Default)]
struct Int8Decode {
    scratch: BTreeMap<DecodeKey, usize>,
    stacks: Vec<BTreeMap<A8StackKey, usize>>,
    programs: BTreeSet<String>,
}

pub const STACK_GROUPS: [&[&str]; 3] = [
    &["self_attn.q_proj", "self_attn.k_proj"],
    &["mlp.gate_proj", "mlp.up_proj"],
    &["mlp.shared_experts.gate_proj", "mlp.shared_experts.up_proj"],
];

/// Mixed codes run as singles. A homogeneous group must prove one input class.
/// All GLM stack members are output shards with the same local geometry, hence
/// the same single-projection input program. Staging unpacks the entire shared
/// sign_in record into each suh. The engine rechecks the resident bytes and
/// program identity with input_classes before binding the stack.
pub fn stack_key<T: Eq>(matrices: &[([usize; 2], usize, &str, Option<T>)]) -> Result<Option<A8StackKey>> {
    ensure!(matrices.len() == 2, "GLM Flash INT8 decode stacks are pairs");
    let (shape, bits, book, ref class) = matrices[0];
    if matrices.iter().any(|&(_, b, c, _)| (b, c) != (bits, book)) {
        return Ok(None);
    }
    let k = shape[1];
    ensure!(matrices.iter().all(|m| m.0 == shape), "GLM Flash stack shapes differ");
    ensure!(class.is_some() && matrices.iter().all(|m| &m.3 == class),
        NoInt8("matrices that share an INT8 decode launch need one sign_in record, with matching suh and program".into()));
    let widths = matrices.iter().map(|m| m.0[0]).collect();
    Ok(Some(A8StackKey::new(k, widths, bits, book).context("invalid GLM Flash INT8 stack geometry")?))
}

use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreStageLayout { pub extents: BTreeMap<&'static str, usize> }
impl CoreStageLayout {
    pub fn new(cfg: &GlmNextConfig, rows: usize, ranks: usize, owned: bool, scratch: usize) -> Result<Self> {
        ensure!((1..=4096).contains(&rows) && matches!(ranks, 1 | 2), "Flash K6 stage geometry");
        let d = cfg.kda_heads * cfg.kda_head_dim / ranks;
        let heads = cfg.heads / if owned { 1 } else { ranks };
        let inter = cfg.dense_intermediate.max(cfg.moe_intermediate) / ranks;
        let bf16 = |n: usize| rows.checked_mul(n).and_then(|n| n.checked_mul(2)).context("Flash K6 stage overflow");
        Ok(Self { extents: BTreeMap::from([
            ("q", bf16(d.max(heads * cfg.qk_nope_dim).max(cfg.q_lora_rank))?),
            ("k", bf16(d.max(cfg.kv_lora_rank))?), ("v", bf16(d)?),
            ("values", bf16(d.max(heads * cfg.v_head_dim))?),
            ("gate", bf16(inter)?), ("up", bf16(inter)?), ("hidden", bf16(inter)?),
            ("scratch", scratch.max(256)),
        ]) })
    }
    pub fn bytes(&self) -> Result<usize> {
        self.extents.values().try_fold(0usize, |n, &v| n.checked_add(v).context("Flash K6 stage sum overflow"))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreRankLayout {
    pub body: Vec<CoreWeightLayout>,
    pub stages: Option<[CoreStageLayout; 2]>,
    pub decode: Option<ProjectionScratchLayout>,
    /// The prefill slot's exact-chain scratch, of the matrices [`Self::mul1_prefill`] does not run.
    pub prefill: Option<ProjectionScratchLayout>,
    /// SM120 MUL1 prefill (#912 Track 2, #1025): one owner runs the matrices that route ([`Dense::routes`]) of a prefill
    /// slot whose body is all MUL1 over 128-wide rotations, when the package has the programs. Split-input matrices leave their raw F32 partial in the
    /// owner's result rows for the exchange.
    pub mul1_prefill: Option<OwnerLayout>,
    pub target_head: Option<ProjectionScratchLayout>,
    pub draft_head: Option<ProjectionScratchLayout>,
    pub retained_rows: usize,
    /// The rank's independent device requests behind [`Self::bytes`], in bytes: every
    /// projection scratch owner, every stage extent and every retained slot buffer.
    /// The receive suffix is a view inside the peer exchange slot that the transport
    /// charges, so it is none of them (their sum is `bytes(hidden) - receive_suffix`).
    pub allocations: Vec<u64>,
    pub receive_suffix: usize,
}
impl CoreRankLayout {
    /// The rank's own device requests: [`Self::bytes`] without the receive suffix,
    /// which is a view inside the peer exchange slot the transport charges. Exactly
    /// the sum of [`Self::allocations`], so admission charges this rank once.
    pub fn owned_bytes(&self, hidden: usize) -> Result<u64> {
        self.bytes(hidden)?.checked_sub(self.receive_suffix as u64)
            .context("Flash K6 owned extent below its receive suffix")
    }

    pub fn bytes(&self, hidden: usize) -> Result<u64> {
        let mut bytes = self.receive_suffix;
        for layout in self.decode.iter().chain(self.prefill.iter().filter(|_| self.mul1_prefill.is_none())).chain(&self.target_head).chain(&self.draft_head) {
            bytes = bytes.checked_add(layout.bytes()?).context("Flash K6 scratch sum overflow")?;
        }
        if let Some(owner) = &self.mul1_prefill {
            for (_, owned) in owner.slot(self.prefill.as_ref())?.owners { bytes = bytes.checked_add(owned).context("Flash K6 scratch sum overflow")?; }
        }
        if let Some(stages) = &self.stages { for stage in stages {
            bytes = bytes.checked_add(stage.bytes()?).context("Flash K6 stage sum overflow")?;
        } }
        let retained = self.retained_rows.checked_mul(hidden).and_then(|n| n.checked_mul(8))
            .context("Flash K6 retained rows overflow")?;
        Ok(bytes.checked_add(retained).context("Flash K6 allocation total overflow")? as u64)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoreCharges { pub ranks: Vec<CoreRankLayout>, pub programs: Vec<String> }

/// Whole MLA stages exist only when an admitted layer actually contains MLA.
pub fn owned_mla(cfg: &GlmNextConfig, layers: usize, ranks: usize, whole: bool) -> bool {
    ranks == 2 && whole && cfg.attention[..layers].contains(&super::GlmNextAttention::Mla)
}

pub fn receive_suffix_bytes(rows: usize, hidden: usize, waves: usize, output_shard: bool) -> Result<usize> {
    use crate::serving_capacity::glmf_graphs::{CORE_PARTIAL_BYTES, peer_slots};
    usize::try_from(peer_slots(1, output_shard) * CORE_PARTIAL_BYTES)?.checked_mul(waves)
        .and_then(|n| n.checked_mul(rows)).and_then(|n| n.checked_mul(hidden))
        .context("Flash K6 receive overflow")
}
impl CoreCharges {
    #[allow(clippy::too_many_arguments)]
    pub fn from_package(cfg: &GlmNextConfig, core: &CoreInventory, layers: usize, ranks: usize,
        owners: Option<&[u8]>, unit: usize, slots: usize, decode_rows: usize,
        draft_rows: Option<usize>, output_shard: bool, core_precision: CorePrecision, sms: &[usize],
        manifest: &serde_json::Value) -> Result<Self> {
        let fitq_prefill = core_precision.fitq;
        ensure!(sms.len() >= ranks && sms[..ranks].iter().all(|&sms| sms > 0), "Flash K6 admission needs each rank's SM count");
        ensure!(layers > 0 && layers <= cfg.layers && matches!(ranks, 1 | 2)
            && (1..=4096).contains(&unit) && (1..=4).contains(&slots)
            && (1..=128).contains(&decode_rows)
            && owners.is_none_or(|o| ranks == 2 && o.len() == layers), "Flash K6 admission geometry");
        let owned = owned_mla(cfg, layers, ranks, owners.is_some());
        core.check_decode_body(core_precision.fitq_decode)?;
        let int8 = core_precision.fitq_decode.dense();
        let mut bodies = vec![Vec::new(); ranks];
        let mut native_names = vec![[BTreeSet::new(), BTreeSet::new()]; ranks];
        let mut bf16_shapes = BTreeSet::new();
        let mut native_bodies = vec![false; ranks];
        let mut native_split = false;
        for layer in 0..layers {
            let owner = owners.and_then(|o| (cfg.attention[layer] == super::GlmNextAttention::Mla).then_some(o[layer]));
            for (rank, weights) in core.layer_weights(cfg, layer, ranks, owner)?.into_iter().enumerate() {
                bodies[rank].extend(weights.into_values());
            }
            for (rank, weights) in core.layer_native(cfg, layer, ranks, owner)?.into_iter().enumerate() {
                for weight in weights.values() {
                    native_bodies[rank] = true;
                    native_split |= weight.ranks > 1 && weight.split == super::core::CoreSplit::Input;
                    if !weight.fp8 {
                        bf16_shapes.insert((weight.shape[1], weight.shape[0]));
                        continue;
                    }
                    let prefix = fp8_projection_prefix(weight);
                    let decode_cap = if decode_rows > 64 { 128 } else { 64 };
                    for (index, caps) in [vec![64, decode_cap], vec![4096]].into_iter().enumerate() {
                        for cap in caps {
                            native_names[rank][index].insert(fp8_projection_name(prefix, weight.shape, cap));
                        }
                    }
                }
            }
        }
        let head = core.get_weight("lm_head").map(|p| CoreWeightLayout::new(p, TrellisSide::Output, 0, 1)).transpose()?;
        let mut programs = BTreeSet::new();
        for (k, n) in bf16_shapes {
            programs.insert(cuteafd_ffi::draft_projection::validate_package_geometry(
                manifest, k, n, unit.max(decode_rows))?);
        }
        let mut fused_keys = BTreeSet::new();
        let mut a8_bytes = BTreeMap::new();
        let mut prefill_keys = BTreeSet::new();
        let mut prefill_programs = Int8Programs::default();
        let mut mul1_fused_head = false;
        for weight in bodies.iter().flatten().chain(head.iter()) {
            if weight.codebook.is_fitq() { cuteafd_ffi::dense_trellis::validate_fitq_abi(manifest)?; }
            let book = weight.codebook.native_name(weight.bits);
            let side = if weight.side == TrellisSide::Input { 2 } else { 1 };
            let is_head = weight.stem == "lm_head";
            if is_head
                && weight.codebook == cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1
            {
                if let Some(full) = cuteafd_ffi::mul1_dense::manifest_has_mul1_decode(
                    manifest,
                    weight.shape[1],
                    weight.shape[0],
                    weight.width(),
                    side,
                    cuteafd_ffi::mul1_dense::Mul1Output::F32,
                )? {
                    programs.insert(full);
                    mul1_fused_head = true;
                    continue;
                }
            }
            let resolved = cuteafd_ffi::dense_trellis::validate_package_geometry_bits(manifest,
                weight.shape[1], weight.shape[0], side, weight.width(), book,
                if is_head { decode_rows.max(draft_rows.unwrap_or(1)) } else { unit.max(decode_rows) },
                if is_head { cuteafd_ffi::dense_trellis::TrellisDType::F32 }
                else { cuteafd_ffi::dense_trellis::TrellisDType::Bf16 })
                .with_context(|| {
                    let markers = core.projections.values().filter(|p| p.codebook.is_fitq()).map(|p| p.bits);
                    let hint = dense_codes_hint(&manifest["families"]["dense_trellis_k6"], markers)
                        .map(|hint| format!(". {hint}")).unwrap_or_default();
                    format!("{}: no installed dense trellis program ({book} K{} N{} side {side}){hint}",
                        weight.stem, weight.shape[1], weight.shape[0])
                })?;
            if resolved.len() == 4 {
                fused_keys.insert((weight.shape[1], weight.shape[0], side, weight.width(), book, is_head));
            }
            programs.extend(resolved);
            // FITQ A8 prefill: a separate typed bundle, never part of the exact chain's names.
            if fitq_prefill.dense() && !is_head && weight.codebook.is_fitq() {
                let key = (weight.shape[1], weight.shape[0], side, weight.width(), book);
                if prefill_keys.insert(key) {
                    if let Some(bundle) = prefill_programs.dense_prefill(manifest, key, unit.max(decode_rows))? {
                        a8_bytes.insert(key, bundle.scratch);
                        programs.extend(bundle.programs);
                    }
                }
            }
        }
        let int8_decode = if int8 { core.int8_decode(cfg, layers, ranks, &[owners], decode_rows, manifest)? }
            else { Int8Decode::default() };
        programs.extend(int8_decode.programs);
        if !prefill_keys.is_empty() {
            ensure!(prefill_programs.prefill()?, "int8 prefill: the package has no FITQ A8 prefill programs for \
                GLM Flash; use placement inputs exported with the A8 ABI or set EXL3_PREFILL=exact");
        }
        let entries = manifest["programs"].as_array().context("Flash K6 manifest programs")?;
        let lookup = |name: &str| -> Result<usize> {
            let matches = entries.iter().filter(|p| p["name"] == name).collect::<Vec<_>>();
            ensure!(matches.len() == 1, "Flash K6 requires one {name}");
            Ok(matches[0]["scratch_bytes_at_capacity"]["scratch"].as_u64().unwrap_or(0).try_into()?)
        };
        if core.native.get("lm_head").is_some_and(|head| head.fp8) {
            lookup("glmf_head_block_fp8")?;
            programs.insert("glmf_head_block_fp8".into());
        }
        let scratch = |rank: usize, decode: bool| -> Result<usize> {
            let mut bytes = 0;
            for name in route_stage_names(cfg, ranks, owned, decode, decode_rows).iter()
                .chain(native_names[rank][usize::from(!decode)].iter()) {
                bytes = bytes.max(lookup(name)?);
            }
            Ok(bytes)
        };
        if bodies.iter().any(|b| !b.is_empty()) || native_bodies.iter().any(|&b| b) {
            for decode in [true, false] {
                for name in route_stage_names(cfg, ranks, owned, decode, decode_rows) {
                    lookup(&name)?; programs.insert(name);
                }
            }
        }
        for name in native_names.iter().flatten().flatten() { lookup(name)?; programs.insert(name.clone()); }
        let has_fused = |w: &CoreWeightLayout| fused_keys.contains(&(
            w.shape[1], w.shape[0], if w.side == TrellisSide::Input { 2 } else { 1 },
            w.width(), w.codebook.native_name(w.bits), w.stem == "lm_head",
        ));
        let projection = |body: &[CoreWeightLayout], rows, prefill: bool| -> Result<Option<ProjectionScratchLayout>> {
            let mut result: Option<ProjectionScratchLayout> = None;
            for w in body {
                let book = w.codebook.native_name(w.bits);
                // The A8 scratch serves prefill only; decode slots never charge it. Where the A8
                // program replaces the exact core, prefill never runs that core; elsewhere the
                // exact core's split-K partial spans the rows it writes (every row for FITQ).
                let layout = match a8_bytes.get(&(w.shape[1], w.shape[0],
                    if w.side == TrellisSide::Input { 2 } else { 1 }, w.width(), book)).filter(|_| prefill) {
                    Some(&bytes) => ProjectionScratchLayout::new_with_fused(w.shape[1], w.shape[0], rows, has_fused(w))?
                        .with_a8(bytes)?,
                    None => ProjectionScratchLayout::for_exact_core(w.shape[1], w.shape[0], rows, has_fused(w), book, w.width())?,
                };
                let layout = if int8 && !prefill {
                    let bytes = *int8_decode.scratch.get(&decode_key(w)).context("missing GLM Flash INT8 decode scratch")?;
                    layout.with_a8_decode(bytes)?
                } else { layout };
                if let Some(result) = &mut result { result.merge(&layout)?; } else { result = Some(layout); }
            }
            Ok(result)
        };
        let head_scratch = |rows| head.as_ref().map(|h| {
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
                ProjectionScratchLayout::new_with_fused(h.shape[1], h.shape[0], rows, has_fused(h))
            }
        }).transpose();
        let split = ranks > 1 && (native_split || bodies.iter().flatten().any(|w| w.side == TrellisSide::Input));
        let retained_rows = decode_rows.checked_add(unit.checked_mul(slots).context("Flash K6 live rows overflow")?)
            .context("Flash K6 live rows overflow")?;
        let receive = receive_suffix_bytes(unit.max(decode_rows), cfg.hidden, slots, output_shard)?;
        // Retained slot buffers: `[rows, rows, 2 * rows]` of `hidden * 8` bytes, one slot
        // at the decode width and `slots` at the prefill width (`glmf/core-retained`).
        let retained = |rows: usize| -> Result<Vec<u64>> {
            let row = rows.checked_mul(cfg.hidden).and_then(|n| n.checked_mul(2))
                .context("Flash K6 retained row overflow")? as u64;
            Ok(vec![row, row, row.checked_mul(2).context("Flash K6 retained row overflow")?])
        };
        // A body all MUL1 over 128-wide rotations prefills on the shared MUL1 programs where the package has them. A
        // package without them keeps the exact chain at 16 bits; INT8 has no such fallback.
        // Of those, the matrices some prefill unit routes ([`Dense::routes`]). At 16 bits the exact chain still serves
        // every matrix in the shorter units, so the slot keeps its whole chain; INT8 routes every matrix at every width.
        let precision = if core_precision.mul1 == Policy::Int8 { Precision::A8 } else { Precision::A16 };
        let routed = |w: &CoreWeightLayout| -> Result<Option<Dense>> {
            let matrix = if w.side == TrellisSide::Input {
                Dense::new(w.shape[1], w.shape[0], w.width(), 2, Output::RawF32)?
            } else {
                Dense::new(w.shape[1], w.shape[0], w.width(), 1, Output::Bf16)?
            };
            Ok(matrix.routes(precision, unit).then_some(matrix))
        };
        let mul1_route = |body: &[CoreWeightLayout], sms: usize, programs: &mut BTreeSet<String>| -> Result<Option<OwnerLayout>> {
            if body.is_empty() || body.iter().any(|w| w.codebook != cuteafd_loader_io::formats::exl3_storage::Exl3Codebook::Mul1) { return Ok(None); }
            let matrices = body.iter().map(routed).filter_map(Result::transpose).collect::<Result<Vec<_>>>()?;
            if matrices.is_empty() { return Ok(None); }
            let layout = OwnerLayout::new(matrices, unit, sms, precision)?;
            if !mul1_prefill::package_has(manifest, &layout) {
                ensure!(precision == Precision::A16, "int8 prefill: the dense trellis package has no MUL1 A8 prefill \
                    programs for this core; use placement inputs exported with them or set EXL3_PREFILL=exact");
                return Ok(None);
            }
            programs.extend(layout.programs().into_iter().map(|name| format!("dense_trellis_k6_{name}")));
            Ok(Some(layout))
        };
        let mut layouts = Vec::new();
        for (rank, body) in bodies.into_iter().enumerate() {
            let active = !body.is_empty() || native_bodies[rank];
            let stages = if !active { None } else { Some([
                CoreStageLayout::new(cfg, decode_rows, ranks, owned, scratch(rank, true)?)?,
                CoreStageLayout::new(cfg, unit, ranks, owned, scratch(rank, false)?)?]) };
            let mul1_prefill = mul1_route(&body, sms[rank], &mut programs)?;
            let mut decode = projection(&body, decode_rows, false)?;
            for (key, &scratch) in int8_decode.stacks.get(rank).into_iter().flatten() {
                let slot = decode.as_mut().context("missing GLM Flash decode slot")?;
                slot.cover_joined_a8_decode_stack(slot.rows, key.output(), scratch)?;
            }
            let prefill = if mul1_prefill.as_ref().is_some_and(|owner| owner.precision == Precision::A8) {
                None
            } else { projection(&body, unit, true)? };
            let target_head = if rank == 0 { head_scratch(decode_rows)? } else { None };
            let draft_head = if rank == 0 { draft_rows.map(head_scratch).transpose()?.flatten() } else { None };
            let mut allocations = Vec::new();
            for layout in decode.iter().chain(prefill.iter().filter(|_| mul1_prefill.is_none())).chain(&target_head).chain(&draft_head) {
                allocations.extend(layout.storage()?.owners.values().map(|&bytes| bytes as u64));
            }
            if let Some(owner) = &mul1_prefill {
                allocations.extend(owner.slot(prefill.as_ref())?.owners.into_iter().map(|(_, bytes)| bytes as u64));
            }
            if let Some(stages) = &stages {
                allocations.extend(stages.iter().flat_map(|stage|
                    stage.extents.values().map(|&bytes| bytes as u64)));
            }
            if active {
                allocations.extend(retained(decode_rows)?);
                for _ in 0..slots { allocations.extend(retained(unit)?); }
            }
            layouts.push(CoreRankLayout {
                stages, decode, prefill, mul1_prefill, target_head, draft_head,
                retained_rows: if !active { 0 } else { retained_rows },
                allocations, receive_suffix: if split { receive } else { 0 }, body,
            });
        }
        let result = Self { ranks: layouts, programs: programs.into_iter().collect() };
        result.bytes(cfg.hidden)?;
        Ok(result)
    }
    /// Both placement profiles and pre-mount admission charge the same native
    /// requests. The exchange owner already covers the peer receive suffix.
    pub fn workspace(&self, hidden: usize, group: &str) -> Result<Vec<cuteafd_loader_placement::placement::ComponentDemand>> {
        use cuteafd_core::memory_layout::{Basis, Category};
        use cuteafd_loader_placement::placement::{ComponentDemand, WorkingSetComponent};
        self.ranks.iter().enumerate().map(|(rank, layout)| {
            let bytes = layout.owned_bytes(hidden)?;
            ensure!(layout.allocations.iter().sum::<u64>() == bytes, "GLM Flash core request sum differs");
            Ok(ComponentDemand::new(WorkingSetComponent::Always, rank as u8,
                Category::Workspace, group, bytes, Basis::Exact).with_requests(layout.allocations.clone()))
        }).collect()
    }

    /// Whether a core matrix is split at its input, so that the exchange between the cards carries its partials too.
    pub fn split_input(&self) -> bool { self.ranks.iter().any(|rank| rank.receive_suffix > 0) }

    pub fn bytes(&self, hidden: usize) -> Result<Vec<u64>> { self.ranks.iter().map(|r| r.bytes(hidden)).collect() }

    /// Each rank's independently allocated extent, exactly its [`Self::requests`] sum.
    pub fn owned_bytes(&self, hidden: usize) -> Result<Vec<u64>> { self.ranks.iter().map(|r| r.owned_bytes(hidden)).collect() }

    /// Each rank's independent device requests, paired with [`Self::bytes`] per rank.
    pub fn requests(&self) -> impl Iterator<Item = &[u64]> {
        self.ranks.iter().map(|rank| rank.allocations.as_slice())
    }
}

pub fn fp8_projection_prefix(layout: &super::core::NativeLayout) -> &'static str {
    if layout.ranks == 1 { "glmf_stage" } else { "glmf2_stage" }
}

pub fn fp8_projection_name(prefix: &str, [n, k]: [usize; 2], cap: usize) -> String {
    format!("{prefix}_fp8_linear_k{k}_n{n}_m{cap}")
}

/// Decode and prefill stages differ even when their live row counts coincide.
pub fn route_stage_names(cfg: &GlmNextConfig, ranks: usize, owned: bool, decode: bool, decode_rows: usize) -> Vec<String> {
    let mut names = stage_names(cfg, ranks, owned, if decode { "m64" } else { "m4096" });
    if decode && decode_rows > 64 { names.extend(stage_names(cfg, ranks, owned, "m128")); }
    names.sort(); names.dedup(); names
}

/// Stage package names are separate from the existing fused programs.
fn stage_names(cfg: &GlmNextConfig, ranks: usize, owned: bool, cap: &str) -> Vec<String> {
    // Rank normalization and the latent-cache writer have the same q/kv ranks,
    // epsilon and record geometry on every rank. Only the other stages depend
    // on the attention-head split. Preserve the capacity-specific scratch.
    let mut names = vec![format!("glmf_stage_rank_norm_{cap}")];
    for prefix in if ranks == 1 { vec!["glmf_stage"] } else if owned { vec!["glmf_stage", "glmf2_stage"] }
        else { vec!["glmf2_stage"] } {
        for stage in ["kda_core", "absorb", "values"] {
            names.push(format!("{prefix}_{stage}_{cap}"));
        }
    }
    let prefix = if ranks == 2 { "glmf2_stage" } else { "glmf_stage" };
    for inter in [cfg.dense_intermediate / ranks, cfg.moe_intermediate / ranks] {
        names.push(format!("{prefix}_swiglu_i{inter}_{cap}"));
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefill_uses_its_stage_route_even_at_decode_width() -> Result<()> {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45))?;
        let decode = route_stage_names(&cfg, 2, true, true, 64);
        let prefill = route_stage_names(&cfg, 2, true, false, 64);
        assert!(decode.iter().all(|n| n.ends_with("_m64")));
        assert!(prefill.iter().all(|n| n.ends_with("_m4096")));
        assert!(prefill.iter().any(|n| n.starts_with("glmf_stage_rank_norm")));
        assert!(prefill.iter().any(|n| n.starts_with("glmf2_stage_kda_core")));
        let wide = route_stage_names(&cfg, 1, false, true, 128);
        assert!(wide.iter().any(|n| n.ends_with("_m64")));
        assert!(wide.iter().any(|n| n.ends_with("_m128")));
        let full = CoreStageLayout::new(&cfg, 64, 2, true, 256)?;
        assert!(full.extents["values"] >= 64 * cfg.heads * cfg.v_head_dim * 2);
        Ok(())
    }

    /// The published package (or `CUTEAFD_DEPLOYMENT_TEST_PROGRAMS`) carries one fused A8
    /// prefill program for every GLM Flash FITQ dense core geometry except the LM head, at
    /// both TP sides, whose record matches the SparkInfer ABI and scratch formula (#491).
    #[test]
    fn published_fitq_core_geometries_carry_their_a8_prefill_program() -> Result<()> {
        let path = cuteafd_core::paths::placement_inputs_manifest().context("published placement inputs path")?;
        let manifest: serde_json::Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let policies = manifest["families"]["dense_trellis_k6"]["row_policies"].as_array()
            .context("dense_trellis_k6 row policies")?;
        let mut checked = std::collections::BTreeSet::new();
        for policy in policies.iter().filter(|p| p["codebook"].as_str().is_some_and(|b| b.starts_with("fitq"))) {
            let get = |key: &str| policy[key].as_u64().map(|v| v as usize).context("row policy integer");
            let (k, n, side, bits) = (get("input_features")?, get("output_features")?, get("sharded_side")?,
                policy.get("bits").map_or(Ok(6), |_| get("bits"))?);
            let book = policy["codebook"].as_str().unwrap();
            let shape = policy["shape"].as_str().context("row policy shape")?;
            let bundle = cuteafd_ffi::dense_trellis::validate_package_a8(&manifest, k, n, side, bits, book, 4096)?;
            if shape.ends_with("_lm_head") || shape.ends_with("_lm_head_tp2") {
                anyhow::ensure!(bundle.is_none(), "{shape}: the LM head never runs A8 prefill");
                continue;
            }
            if shape.starts_with("hy4f_kv_b_") || shape.starts_with("hy4_kv_b_") {
                anyhow::ensure!(bundle.is_none(), "{shape}: absorbed MLA kv_b runs once at load as BF16, never A8 prefill");
                continue;
            }
            let bundle = bundle.with_context(|| format!("{shape} {book}: no A8 prefill program"))?;
            anyhow::ensure!(bundle.capacity_rows == 4096
                && bundle.scratch == cuteafd_ffi::dense_trellis::fitq_a8_scratch_bytes(4096, k)?, "{shape} {book}");
            checked.insert((side, bits));
        }
        anyhow::ensure!([(1, 6), (2, 6), (1, 8), (2, 8)].iter().all(|key| checked.contains(key)),
            "FITQ A8 coverage by (side, bits): {checked:?}");
        Ok(())
    }

    #[test]
    fn rank_norm_writer_is_shared_without_changing_capacity_or_other_stages() -> Result<()> {
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45))?;
        for (ranks, owned, decode_rows) in [(1, false, 64), (1, false, 128), (2, false, 64), (2, true, 64)] {
            for decode in [true, false] {
                let names = route_stage_names(&cfg, ranks, owned, decode, decode_rows);
                let writers: Vec<_> = names.iter().filter(|n| n.contains("_rank_norm_"))
                    .map(String::as_str).collect();
                let expected = if !decode {
                    vec!["glmf_stage_rank_norm_m4096"]
                } else if decode_rows == 128 {
                    vec!["glmf_stage_rank_norm_m128", "glmf_stage_rank_norm_m64"]
                } else {
                    vec!["glmf_stage_rank_norm_m64"]
                };
                assert_eq!(writers, expected);
                let cap = if decode { "m64" } else { "m4096" };
                let split = format!("glmf2_stage_absorb_{cap}");
                let full = format!("glmf_stage_absorb_{cap}");
                assert_eq!(names.contains(&split), ranks == 2);
                assert_eq!(names.contains(&full), ranks == 1 || owned);
            }
        }
        Ok(())
    }

    #[test]
    fn exact_native_bytes_include_every_owner_and_no_retained_alias() -> Result<()> {
        let p = ProjectionScratchLayout::new(4096, 8192, 64)?;
        let cfg = GlmNextConfig::from_hf(&crate::plan::testing::glm5_flash_config(45))?;
        let stage = CoreStageLayout::new(&cfg, 64, 2, false, 4096)?;
        let rank = CoreRankLayout { body: vec![], mul1_prefill: None, stages: Some([stage.clone(), stage.clone()]),
            decode: Some(p.clone()), prefill: Some(p.clone()), target_head: Some(p.clone()), draft_head: Some(p.clone()),
            retained_rows: 64 + 3 * 4096, allocations: vec![], receive_suffix: 4 * 3 * 4096 * 4096 * 2 };
        assert_eq!(rank.bytes(4096)?, (4 * p.bytes()? + 2 * stage.bytes()? + rank.receive_suffix
            + rank.retained_rows * 4096 * 8) as u64);
        let mut overflow = rank; overflow.retained_rows = usize::MAX;
        assert!(overflow.bytes(4096).is_err());
        Ok(())
    }

    #[test]
    fn mul1_lm_head_uses_fused_decode_and_realizes_exact_vram_savings() -> Result<()> {
        use cuteafd_ffi::mul1_dense::{
            fused_decode_policy, mul1_decode_full_name, mul1_decode_stem, Mul1Output,
            FUSED_DECODE_ABI_VERSION, FUSED_DECODE_POINTERS, FUSED_DECODE_ROWS,
            FUSED_DECODE_SCALARS,
        };
        use cuteafd_loader_io::formats::exl3_storage::Exl3Codebook;
        use cuteafd_loader_placement::formats::trellis_core::{
            CoreProjection, CoreSplit, MUL1_FIXED_OWNER, MUL1_SCRATCH_OWNER,
        };
        use serde_json::json;

        let mut hf = crate::plan::testing::glm5_flash_config(45);
        hf["text_config"]["vocab_size"] = json!(154_880);
        let cfg = GlmNextConfig::from_hf(&hf)?;
        let (k, n) = (cfg.hidden, cfg.vocab_size);
        assert_eq!((k, n), (4096, 154880));

        let head_core = |bits: usize, codebook: Exl3Codebook| CoreInventory {
            projections: BTreeMap::from([(
                "lm_head".into(),
                CoreProjection {
                    stem: "lm_head".into(),
                    bits,
                    codebook,
                    shape: [n, k],
                    stored_outputs: n,
                    split: CoreSplit::Output,
                    source_bytes: 0,
                },
            )]),
            ..CoreInventory::default()
        };
        let ptrs = |ps: &[&str]| ps.iter().map(|p| json!({"name": p})).collect::<Vec<_>>();
        let legacy_manifest = |bits: usize, book: &str| {
            let core_name = format!("trellis_glmf_lm_head_{book}{}", if bits == 8 { "_k8" } else { "" });
            let is_fitq = book.starts_with("fitq_");
            let in_name = if is_fitq {
                format!("trellis_input_k{k}_bf16_fitq2")
            } else {
                format!("trellis_input_k{k}_bf16")
            };
            let out_name = format!("trellis_output_n{n}_f32");
            let mut in_geom = json!({"features": k, "input_dtype": "bf16", "max_rows": 4096});
            if is_fitq {
                in_geom["k_order"] = json!("fitq2");
            }
            let mut policy = json!({
                "shape": "glmf_lm_head", "input_features": k, "output_features": n,
                "sharded_side": 1, "bits": bits, "codebook": book,
                "native_program": core_name, "native_input": in_name, "output_program": out_name,
            });
            let mut programs = vec![
                json!({"name": format!("dense_trellis_k6_{core_name}"), "capacity_rows": 4096,
                    "geometry": {"abi_version": 1, "input_features": k, "output_features": n, "bits": bits,
                        "codebook": book, "sharded_side": 1, "rotation_count": 1, "max_rows": 4096,
                        "split_k_blocks": 8, "splits": k.div_ceil(1024), "ctas_per_sm": 4},
                    "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]),
                    "scalars": [json!({"type": "int32"}), json!({"type": "int32"}), json!({"type": "int32"})],
                    "scratch_bytes_at_capacity": {"partial": 4096 * k.div_ceil(1024) * n * 4}}),
                json!({"name": format!("dense_trellis_k6_{in_name}"), "capacity_rows": 4096,
                    "geometry": in_geom,
                    "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales"]),
                    "scalars": [json!({"type": "int32"}), json!({"type": "int32"})],
                    "scratch_bytes_at_capacity": {}}),
                json!({"name": format!("dense_trellis_k6_{out_name}"), "capacity_rows": 4096,
                    "geometry": {"features": n, "output_dtype": "f32", "max_rows": 4096},
                    "pointers": ptrs(&["input", "svh", "output"]),
                    "scalars": [json!({"type": "int32"}), json!({"type": "int32"})],
                    "scratch_bytes_at_capacity": {}}),
            ];
            if bits == 8 {
                let fused = format!("trellis_glmf_lm_head_{book}_k8_fused");
                policy["fused_program"] = json!(fused);
                programs.push(json!({"name": format!("dense_trellis_k6_{fused}"), "capacity_rows": 129,
                    "geometry": {"abi_version": 1, "fused_transform": true, "input_features": k, "output_features": n,
                        "bits": 8, "codebook": book, "sharded_side": 1, "max_rows": 129, "split_k_blocks": 8,
                        "splits": k.div_ceil(1024), "input_dtype": "bf16", "output_dtype": "f32", "ctas_per_sm": 4,
                        "exact_row_cap": 129, "decode_route_thresholds": []},
                    "pointers": ptrs(&["x", "payload", "suh", "svh", "scratch", "output"]),
                    "scalars": [json!({"type": "int32"}), json!({"type": "int32"})],
                    "scratch_bytes_at_capacity": {"scratch": cuteafd_ffi::dense_trellis::fused_scratch_bytes(129, k, n).unwrap()}}));
            }
            json!({"families": {"dense_trellis_k6": {"abi_version": 1, "row_policies": [policy]}}, "programs": programs})
        };
        let with_mul1 = |mut manifest: serde_json::Value, bits: usize| {
            let pol = fused_decode_policy(k, n, bits, 1, Mul1Output::F32).unwrap();
            let stem = mul1_decode_stem(k, n, bits, 1, Mul1Output::F32);
            let full = mul1_decode_full_name(k, n, bits, 1, Mul1Output::F32);
            manifest["families"]["dense_trellis_k6"]["mul1_programs"] = json!([stem]);
            manifest["programs"].as_array_mut().unwrap().push(json!({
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
            manifest
        };

        let exact = CorePrecision::EXACT;
        for bits in [6usize, 8] {
            let mul1_core = head_core(bits, Exl3Codebook::Mul1);
            let base = legacy_manifest(bits, "mul1");
            let fused_manifest = with_mul1(base.clone(), bits);
            for (decode_rows, min_saving_mib) in [(64usize, 189.0), (128, 378.0)] {
                let before = CoreCharges::from_package(&cfg, &mul1_core, cfg.layers, 1, None, 4096, 1, decode_rows, None, false, exact, &[188, 188], &base)?;
                let after = CoreCharges::from_package(&cfg, &mul1_core, cfg.layers, 1, None, 4096, 1, decode_rows, None, false, exact, &[188, 188], &fused_manifest)?;
                let head = after.ranks[0].target_head.as_ref().unwrap();
                assert!(head.is_mul1_fused());
                assert_eq!(after.programs, vec![mul1_decode_full_name(k, n, bits, 1, Mul1Output::F32)]);
                assert_eq!(after.ranks[0].allocations, vec![
                    head.extents[MUL1_FIXED_OWNER] as u64,
                    head.extents[MUL1_SCRATCH_OWNER] as u64,
                ]);
                let before_b = before.bytes(cfg.hidden)?[0];
                let after_b = after.bytes(cfg.hidden)?[0];
                let saving_mib = (before_b - after_b) as f64 / (1024.0 * 1024.0);
                assert!(saving_mib >= min_saving_mib, "glmf K{bits} r{decode_rows}: {saving_mib:.2} MiB");
            }
            // MCG head stays strictly on the legacy path even when mul1_programs is present.
            let mcg_core = head_core(bits, Exl3Codebook::Mcg);
            let mcg_manifest = with_mul1(legacy_manifest(bits, "mcg"), bits);
            let mcg = CoreCharges::from_package(&cfg, &mcg_core, cfg.layers, 1, None, 4096, 1, 64, None, false, exact, &[188, 188], &mcg_manifest)?;
            assert!(!mcg.ranks[0].target_head.as_ref().unwrap().is_mul1_fused());

            // Drifted mul1_programs entry fails closed (never disguised as a miss).
            let mut bad = fused_manifest.clone();
            bad["programs"].as_array_mut().unwrap().last_mut().unwrap()["geometry"]["mma_mode"] = json!("f16_f16_k128");
            assert!(CoreCharges::from_package(&cfg, &mul1_core, cfg.layers, 1, None, 4096, 1, 64, None, false, exact, &[188, 188], &bad).is_err());
        }
        Ok(())
    }
}
