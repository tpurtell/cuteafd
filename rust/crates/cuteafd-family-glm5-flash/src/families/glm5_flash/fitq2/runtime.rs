//! Bind the selected FITQ target to the admitted coordinator ranks.
use super::super::weights::{GlmfLayer, GlmfWeights};
use super::*;
use crate::shared::{
    experts::rtx::RtxExpertLayer, memory::DeviceAllocation, native_attention::NativeAttentionWeights,
    placement::layers::AttentionShare, token_io::TokenEmbedding,
};
use cuteafd_loader_glm5_flash::{
    families::glm5_flash::{GlmNextAttention, GlmNextConfig, core::CoreInventory},
    placement::families::glm5_flash::embedding_home,
    plan::families::glm5_flash::fitq2::EMBEDDING,
};
use cuteafd_loader_placement::{placement::{LayerMode, Placement}, plan::fitq_decode};
use std::collections::HashMap;

/// Same owners consumed by GlmfEngine::new, its peer and install_tp2. The
/// routed lanes already own their admitted scratch. Never call execution twice.
pub struct LocalTp2<'a> {
    pub model: GlmfWeights<'a>,
    pub peer: Vec<GlmfLayer<'a>>,
    pub embedding: TokenEmbedding<'a>,
    pub lanes: Option<[Box<dyn RtxExpertLayer + 'a>; 2]>,
}

pub(in crate::families::glm5_flash) struct Pending<'a> {
    view: &'a CheckpointView,
    pub(super) plans: Vec<DenseRank<'a>>,
    inventory: CoreInventory,
    package: std::path::PathBuf,
    table_bytes: u64,
    devices: [i32; 2],
    pub workers: Option<crate::shared::placement::SparkAdmission>,
    routing: Routing,
    pub(in crate::families::glm5_flash) push: Option<push::group::Group<'a>>,
}

/// Settle `EXL3_PREFILL` and `EXL3_DECODE` for this checkpoint and the installed programs. The answer replaces the
/// request in `args`, and settling it again changes nothing.
pub(in crate::families::glm5_flash) fn resolve_activations(
    args: &mut super::super::EngineArgs,
    view: &CheckpointView,
) -> Result<fitq_decode::Decision> {
    resolve_prefill_activations(args, view.fitq2().context("missing FITQ manifest")?.a8)?;
    use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::{resolve_decode, DecodeLaunch};
    let decision = resolve_decode(view, &DecodeLaunch {
        manifest: &args.manifest,
        experts: &args.native_lib,
        decode_rows: args.resolved_decode_rows(),
        bucketed_graphs: args.decode_graph_buckets == crate::shared::decode_graph::DecodeGraphBuckets::On,
    }, args.fitq_decode)?;
    args.fitq_decode = decision.decode.into();
    Ok(decision)
}

/// The reported `exl3-decode` setting and its default, which is what `auto` comes to with these programs.
pub(in crate::families::glm5_flash) fn reported_decode(
    args: &super::super::EngineArgs,
    view: &CheckpointView,
) -> (String, String) {
    let mut auto = super::super::EngineArgs { fitq_decode: fitq_decode::Request::AUTO, ..args.clone() };
    // Programs that can't be read don't stop a launch at 16 bits, which binds none of them.
    let default = resolve_activations(&mut auto, view).map_or(fitq_decode::Request::AUTO, |found| found.decode.into());
    (args.fitq_decode.to_string(), default.to_string())
}

fn resolve_prefill_activations(
    args: &mut super::super::EngineArgs,
    block: cuteafd_loader_io::formats::fitq2::A8Block,
) -> Result<()> {
    args.fitq_prefill = args.fitq_prefill
        .for_a8_block(block)?
        .for_decode_rows(u32::try_from(args.program_decode_rows())?)?;
    Ok(())
}

struct Routing {
    block: cuteafd_loader_io::formats::fitq2::A8Block,
    programs: cuteafd_loader_placement::formats::fitq2::Fitq2RoutedPrograms,
    rtx_a8: Option<bool>,
    spark_a8: Option<bool>,
}

impl Routing {
    // The GLM split planner uses one routed staging format for both homes.
    // Auto uses INT8 for slots only when every participating home ships it.
    fn policy(&self, request: cuteafd_loader_placement::plan::fitq_prefill::Request) -> Result<Policy> {
        use cuteafd_loader_io::Exl3Codebook;
        let codebook = Some(Exl3Codebook::FitqF32);
        let rtx = self.rtx_a8.map(|a8| request.routed_for(codebook, a8)).transpose()?;
        let Some(a8) = self.spark_a8 else {
            return rtx.context("missing FITQ routed program bank");
        };
        let spark = if self.programs.abi().is_paired() {
            request.routed_for_spark_tiers(codebook, self.programs.bits(), true, a8)?
        } else {
            request.routed_for_spark_slots(true, a8)?
        };
        Ok(if rtx == Some(Policy::Exact) {
            Policy::Exact
        } else {
            spark
        })
    }

    fn selection(&self, args: &super::super::EngineArgs) -> Result<RoutedPrograms> {
        let request = args.fitq_prefill;
        Ok(self.programs.rtx(self.policy(request)?, args.fitq_decode.opt_in().routed))
    }

    fn reported_prefill(&self, args: &super::super::EngineArgs, rtx: bool, sparks: bool) -> Result<(String, String)> {
        cuteafd_loader_placement::plan::fitq_prefill::reported(args.fitq_prefill, |request| {
            // reported() also evaluates an independent Auto default on explicit launches.
            let request = if self.block.require_a8().is_ok() {
                request
            } else {
                cuteafd_loader_placement::plan::fitq_prefill::Request::Exact
            };
            let request = request.for_decode_rows(u32::try_from(args.program_decode_rows())?)?;
            let routed = self.policy(request)?;
            let mut parts = vec![("core", request.fitq_core())];
            if rtx {
                parts.push(("rtx", routed));
            }
            if sparks {
                parts.push(("sparks", routed));
            }
            Ok(parts)
        })
    }
}

impl Pending<'_> {
    pub fn reported_prefill(&self, args: &super::super::EngineArgs, rtx: bool) -> Result<(String, String)> {
        self.routing.reported_prefill(args, rtx, self.workers.is_some())
    }
}

/// A head stored without output rotation becomes BF16 during mount. It
/// consumes the same BLAS workspace as a head stored directly in BF16.
pub(in crate::families::glm5_flash) fn blas_head(
    args: &super::super::EngineArgs,
    view: &CheckpointView,
) -> cuteafd_loader_placement::placement::planner::serving::BlasHead {
    let bf16 = cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::bf16_head(view);
    args.resolved_target_head().blas_head(bf16)
}

/// Resolve the actual installed coordinator package from the selected checkpoint.
/// The caller supplies the measured process and step-workspace demands, before
/// any legacy resident or routed inventory has been charged.
pub(in crate::families::glm5_flash) fn prepare_tp2<'a>(
    args: &super::super::EngineArgs,
    view: &'a CheckpointView,
    input: GlmfInputs<'_>,
    sms: usize,
    process: ProcessOwners,
) -> Result<(AdmittedGlmf, Pending<'a>)> {
    use crate::shared::experts::exl3::aot_layout_directory_for;
    use cuteafd_loader_io::Exl3Codebook;
    use cuteafd_loader_placement::placement::rtx_onboard::package_ships_a8;

    let block = view.fitq2().context("missing FITQ manifest")?.a8;
    let mut resolved = args.clone();
    resolve_activations(&mut resolved, view)?;
    let args = &resolved;
    super::super::check_options(args)?;
    let peer = args
        .split_device
        .context("GLM Flash FITQ target needs a second coordinator")?;
    ensure!(
        args.peers.as_deref().map_or(0, |p| p.split(',').count()) == input.spark_ranks
            && !args.skip_experts
            && args.expert_window.is_none()
            && args.experts_snapshot.as_deref().is_none_or(|p| p == view.snapshot())
            && args.token_io.embed_placement == crate::shared::token_io::EmbedPlacement::Gpu
            && args.layers.unwrap_or(input.cfg.layers) == input.layers
            && args.prefill_rows as u64 == input.prefill_rows
            && args.program_decode_rows() as u64 == input.decode_rows,
        "GLM Flash FITQ TP2 requires target experts, GPU embedding and matching startup dimensions"
    );
    ensure!(input.layers == input.cfg.layers, "GLM Flash FITQ TP2 startup requires a full target");
    // A split drafter has fixed owners on both cards. A whole one is movable in the solver, with card 0 as its only home.
    let split_draft = args.draft.is_some() && args.tp2_dflash;
    let whole_draft = args.draft.is_some() && !args.tp2_dflash;
    ensure!(
        input.speculation == args.draft.is_some()
            && process.draft_arenas.is_empty() == args.draft.is_none()
            && process.draft_tp2.is_empty() != split_draft
            && (input.drafter_bytes > 0) == whole_draft,
        "GLM Flash FITQ TP2 startup: the admitted drafter owners differ from the launch"
    );
    let cfg = input.cfg;
    let selected = GlmNextConfig::from_hf(&view.config()?)?.with_kv_cache(args.mla_kv_cache.glm_flash()?)?;
    ensure!(&selected == cfg, "FITQ launch configuration differs from checkpoint");
    validate_geometry(&input)?;
    let programs = routed_programs(view)?.context("missing FITQ routed programs")?;
    let package = aot_layout_directory_for(&args.native_lib, programs.bits(), Exl3Codebook::FitqF32, "rtx-tp2");
    use cuteafd_loader_placement::placement::Onboard;
    use cuteafd_loader_plan::plan::fitq_bank::pkg_root_has_spark_layouts;
    let world = input.spark_ranks;
    let needs_rtx = world == 0 || input.onboard != Onboard::Layers(0);
    let root = package.parent().context("missing FITQ package root")?;
    let installed = world > 0 && root.try_exists()? && pkg_root_has_spark_layouts(root, world)?;
    let spark_dirs: Vec<_> = (0..world)
        .filter(|_| installed)
        .map(|rank| root.join(format!("tp{world}-rank{rank}")))
        .collect();
    let spark_packages = spark_dirs.iter().map(|p| p.as_path()).collect::<Vec<_>>();
    let routing = Routing {
        block,
        programs,
        rtx_a8: needs_rtx
            .then(|| package_ships_a8(&package))
            .transpose()?,
        spark_a8: if world == 0 {
            None
        } else {
            // Remote packages validate their selected exports at worker startup.
            let mut ships = true;
            for dir in &spark_dirs {
                ships &= package_ships_a8(dir)?;
            }
            Some(ships)
        },
    };
    let policy = routing.selection(args)?;
    let decode = args.fitq_decode.opt_in();
    let headers = cuteafd_loader_plan::plan::files::open_coordinator_view_with_families(
        cuteafd_loader_glm5_flash::FAMILIES,
        view,
        false,
        false,
    )?;
    let table_bytes = cuteafd_loader_glm5_flash::families::glm5_flash::resident::embedding_bytes(&headers, cfg)?;
    let inventory = CoreInventory::for_decode(cfg, &headers, decode.core)?;
    inventory.check_decode_body(decode.core)?;
    let devices = [args.device, peer];
    #[cfg(any(test, feature = "dev-glmf-fitq2"))]
    let whole_draft = whole_draft || args.nextn.is_some();
    let draft_home = whole_draft.then_some(0);

    let push_mode = process.push_required.then_some(input.attention.mode);
    ensure!(push_mode.is_none() || world == 0, "GLM Flash FITQ push loading requires a target without Sparks");
    // Only for a pushed target. A mounted one takes a drafter, also one that is pushed itself.
    ensure!(
        push_mode.is_none() || !(split_draft || whole_draft),
        "GLM Flash FITQ push loading of the target does not take a drafter yet: load the package from a mounted copy, \
         or set SPECULATOR=off"
    );
    let (admitted, plans, workers) = if world == 0 {
        let local = |process: ProcessOwners| -> Result<_> {
            #[cfg(any(test, feature = "dev-glmf-fitq2"))]
            if let Some(nextn) = args.nextn {
                use cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::fitq2::admit_rtx_with_mtp;
                let mut process = process;
                mtp::qualification::charge(args.native_lib.parent().context("missing kit")?, &mut process, cfg, nextn)?;
                let rtx = local_rtx(view, &input, &devices, &package, policy)?;
                let (admitted, plans, draft) = admit_rtx_with_mtp(view, input, sms, rtx, process)?;
                ensure!(nextn.decode.for_a8_block(draft.a8_block())? == nextn.decode);
                tracing::info!(draft_bytes = draft.layout().bytes(), execution = ?nextn.bytes,
                    embedding = %embedding_home(&admitted.placement), "NextN admitted");
                return Ok((admitted, plans));
            }
            if push_mode.is_some() {
                use cuteafd_loader_glm5_flash::placement::families::glm5_flash::admission::fitq2::admit_rtx_push;
                let rtx = local_rtx(view, &input, &devices, &package, policy)?;
                let price = push::group::Price::new(view, &process.encoders)?;
                return admit_rtx_push(view, input, sms, rtx, process, &price);
            }
            admit_local(view, input, sms, &devices, &package, policy, process)
        };
        let (admitted, plans) = local(process)?;
        (admitted, plans, None)
    } else {
        let bank = if installed {
            SparkBank::Installed(&spark_packages)
        } else {
            SparkBank::Remote
        };
        solve_split(
            view,
            input,
            sms,
            &devices,
            needs_rtx.then_some(package.as_path()),
            bank,
            policy,
            process,
            needs_rtx,
        )?
    };
    validate_exact(view, cfg, &plans)?;
    ensure!(
        workers.is_some() == !admitted.working.spark_layers.is_empty()
            && admitted.solved.decisions.draft_home == draft_home
            && admitted.placement.layers.len() == cfg.layers
            && admitted.placement.tp2.is_some() == !admitted.working.rtx_layers.is_empty()
            && admitted.fitq2_workspace.is_some() == !admitted.working.rtx_layers.is_empty(),
        "expected GLM Flash FITQ TP2 target"
    );
    let push_group = push_mode
        .map(|mode| push::group::prepare(view, &admitted, devices, &package, &plans, mode))
        .transpose()?;
    Ok((
        admitted,
        Pending {
            view,
            plans,
            inventory,
            package,
            table_bytes,
            devices,
            workers,
            routing,
            push: push_group,
        },
    ))
}

// Raw operands bypass the packed attention planner. Check the record type and
// shape before loading. The runtime extent check also requires FP32 mHC views
// when the source was BF16.
pub(super) fn validate_exact(view: &CheckpointView, cfg: &GlmNextConfig, plans: &[DenseRank<'_>]) -> Result<()> {
    use cuteafd_core::DType::{Bf16, F32};
    use cuteafd_loader_io::formats::fitq2::Kind;
    let manifest = view.fitq2().context("missing GLM Flash FITQ manifest")?;
    let check = |name: &str, shape: &[usize], types: &[cuteafd_core::DType]| -> Result<()> {
        let record = manifest
            .records
            .get(name)
            .with_context(|| format!("missing FITQ operand {name}"))?;
        ensure!(
            record.kind == Kind::Exact
                && record.shape == shape
                && record
                    .parts
                    .get("data")
                    .is_some_and(|part| types.contains(&part.dtype) && part.shape == shape),
            "{name}: incompatible FITQ operand"
        );
        Ok(())
    };
    check("model.language_model.norm.weight", &[cfg.hidden], &[Bf16])?;
    for layer in 0..cfg.layers {
        raw_operands(cfg, layer, |_, name, shape, f32| {
            let types: &[_] = if f32 { &[F32, Bf16] } else { &[Bf16] };
            check(name, shape, types)?;
            if f32 && manifest.records[name].parts["data"].dtype == Bf16 {
                let bytes = shape.iter().product::<usize>() * 4;
                ensure!(
                    plans.len() == 2
                        && plans.iter().all(|plan| plan.packed().iter().any(|packed| {
                            let [part] = packed.parts.as_slice() else { return false };
                            packed.name == name
                                && packed.bytes == bytes
                                && part.widen
                                && part.heads.is_none()
                                && part.offset == 0
                                && part.bytes == bytes
                                && part.source.record_name == name
                                && part.source.dtype == Bf16
                                && part.source.shape == shape
                        })),
                    "{name}: both FITQ ranks must widen the BF16 operand to FP32 before binding"
                );
            }
            Ok(())
        })?;
    }
    Ok(())
}

// One list for header validation and runtime binding. A widened operand
// retains the source name and shape in the rank's packed target arena.
pub(super) fn raw_operands(
    cfg: &GlmNextConfig,
    layer: usize,
    mut visit: impl FnMut(&'static str, &str, &[usize], bool) -> Result<()>,
) -> Result<()> {
    let prefix = format!("model.language_model.layers.{layer}");
    let channels = cfg.hc_mult;
    ensure!(
        channels == super::super::engine::HC,
        "Flash mHC kernels require four channels"
    );
    let features = channels * (channels + 2);
    for (site, keys) in [
        ("attn", ["attn.fn", "attn.scale", "attn.base"]),
        ("ffn", ["ffn.fn", "ffn.scale", "ffn.base"]),
    ] {
        visit(
            keys[0],
            &format!("{prefix}.hc_{site}_fn"),
            &[features, channels * cfg.hidden],
            true,
        )?;
        visit(keys[1], &format!("{prefix}.hc_{site}_scale"), &[3], true)?;
        visit(keys[2], &format!("{prefix}.hc_{site}_base"), &[features], true)?;
    }
    visit(
        "input_norm",
        &format!("{prefix}.input_layernorm.weight"),
        &[cfg.hidden],
        false,
    )?;
    visit(
        "post_norm",
        &format!("{prefix}.post_attention_layernorm.weight"),
        &[cfg.hidden],
        false,
    )?;
    if !cfg.dense[layer] {
        visit(
            "gate",
            &format!("{prefix}.mlp.gate.weight"),
            &[cfg.experts, cfg.hidden],
            false,
        )?;
        visit(
            "gate.bias",
            &format!("{prefix}.mlp.gate.e_score_correction_bias"),
            &[cfg.experts],
            true,
        )?;
    }
    Ok(())
}

impl Pending<'_> {
    pub(in crate::families::glm5_flash) fn mount<'a>(
        self,
        cfg: &GlmNextConfig,
        admitted: &AdmittedGlmf,
        devices: &[Device<'a>],
        media: crate::shared::experts::rtx::dense::Records,
    ) -> Result<LocalTp2<'a>> {
        let Self {
            view,
            plans,
            inventory,
            package,
            table_bytes,
            devices: ordinals,
            push,
            ..
        } = self;
        ensure!(
            devices.iter().map(|device| device.id).eq(ordinals),
            "FITQ coordinator devices changed after admission"
        );
        let pushed = push.is_some();
        let (routed, target) = match push {
            Some(group) => group.deliver(devices, media, &plans)?,
            None => mount_selected(view, admitted, devices, Some(&package), &plans)?,
        };
        let placement = &admitted.placement;
        ensure!(
            target.iter().all(|rank| rank.mtp_routed.is_none()),
            "unexpected FITQ MTP rank"
        );
        let lanes: Option<[Box<dyn RtxExpertLayer + 'a>; 2]> = if admitted.working.rtx_layers.is_empty() {
            ensure!(routed.is_empty(), "unexpected GLM Flash TP2 lanes");
            None
        } else {
            let [left, right] = routed
                .try_into()
                .map_err(|_| anyhow::anyhow!("missing GLM Flash TP2 lanes"))?;
            Some([Box::new(left), Box::new(right)])
        };
        let mut ranks: [DenseWeights<'a>; 2] = target
            .try_into()
            .map_err(|_| anyhow::anyhow!("missing GLM Flash TP2 ranks"))?;
        let home = usize::from(embedding_home(placement));
        let embedding = if pushed {
            ensure!(!ranks[1 - home].exact.contains_key(EMBEDDING), "duplicate pushed embedding");
            let table = ranks[home].exact.remove(EMBEDDING).context("missing pushed embedding")?;
            TokenEmbedding::pushed_bf16(cfg.vocab_size, cfg.hidden, table)?
        } else {
            take_embedding(view, cfg, placement, &mut ranks)?
        };
        embedding.validate_residency(devices[home].id, table_bytes)?;
        let [mut lead, mut peer] = ranks;
        let norm = take(&mut lead, "model.language_model.norm.weight", Some(cfg.hidden * 2))?;
        let head = lead.head.take().context("missing FITQ target head")?;
        ensure!(peer.head.is_none(), "unexpected peer head");
        let body = layers(cfg, placement, &inventory, &mut lead, 0)?;
        let peer = layers(cfg, placement, &inventory, &mut peer, 1)?;
        Ok(LocalTp2 {
            model: GlmfWeights {
                layers: body,
                norm,
                head,
            },
            peer,
            embedding,
            lanes,
        })
    }
}

pub(super) fn take_embedding<'a>(
    view: &CheckpointView,
    cfg: &GlmNextConfig,
    placement: &Placement,
    ranks: &mut [DenseWeights<'a>; 2],
) -> Result<TokenEmbedding<'a>> {
    let rank = usize::from(embedding_home(placement));
    ensure!(
        !ranks[1 - rank].exact.contains_key(EMBEDDING),
        "duplicate FITQ embedding"
    );
    ranks[rank]
        .exact
        .remove(EMBEDDING)
        .context("missing FITQ embedding on admitted rank")?;
    let staged = ranks[rank]
        .staged_embedding
        .take()
        .context("missing staged FITQ embedding")?;
    TokenEmbedding::mounted_fitq2(view, [cfg.vocab_size, cfg.hidden], staged)
}

fn take<'a>(rank: &mut DenseWeights<'a>, name: &str, bytes: Option<usize>) -> Result<DeviceAllocation<'a>> {
    let owner = rank
        .exact
        .remove(name)
        .with_context(|| format!("missing FITQ operand {name}"))?;
    if let Some(expected) = bytes {
        ensure!(
            owner.buffer.bytes == expected,
            "{name}: FITQ operand has {} bytes, expected {expected} bytes",
            owner.buffer.bytes
        );
    }
    Ok(DeviceAllocation::from_allocation(owner))
}

fn layers<'a>(
    cfg: &GlmNextConfig,
    placement: &Placement,
    inventory: &CoreInventory,
    rank: &mut DenseWeights<'a>,
    index: usize,
) -> Result<Vec<GlmfLayer<'a>>> {
    let mut result = Vec::with_capacity(cfg.layers);
    for (layer, assignment) in placement.layers.iter().enumerate() {
        let attention = cfg.attention[layer];
        let dense = cfg.dense[layer];
        let share = AttentionShare::bind(assignment.mode, 2)?[index];
        let owner = match assignment.mode {
            LayerMode::Whole { gpu, .. } => Some(gpu),
            _ => None,
        };
        let prefix = format!("model.language_model.layers.{layer}");
        let mut operands = HashMap::new();
        raw_operands(cfg, layer, |key, name, shape, f32| {
            let bytes = shape.iter().product::<usize>() * if f32 { 4 } else { 2 };
            operands.insert(key, take(rank, name, Some(bytes))?);
            Ok(())
        })?;
        // DenseRank::prepared checks the packed shapes, dtypes and split extents.
        if share.present() {
            let keys: &[&'static str] = match attention {
                GlmNextAttention::Kda => &["w_aux", "w_fg", "conv_w", "a_log", "dt_bias", "o_norm"],
                GlmNextAttention::Mla => &[
                    "q_a_norm",
                    "kv_a_norm",
                    "w_iq",
                    "k_norm_w",
                    "k_norm_b",
                    "ape",
                    "w_ik",
                    "w_uk",
                    "w_uv",
                ],
            };
            for &key in keys {
                operands.insert(key, take(rank, &format!("{prefix}.{key}"), None)?);
            }
        }
        let core = rank
            .layers
            .remove(&layer)
            .with_context(|| format!("missing FITQ core {prefix}"))?;
        let expected = inventory.layer_weights(cfg, layer, 2, owner)?.swap_remove(index);
        ensure!(
            expected.len() == core.len()
                && expected
                    .iter()
                    .all(|(leaf, layout)| core.get(leaf).is_some_and(|w| w.shape == layout.shape
                        && w.bits == layout.bits
                        && w.side == layout.side
                        && w.codebook == layout.codebook)),
            "{prefix}: FITQ weights differ from rank {index} core inventory"
        );
        let mut attention_native = BTreeMap::new();
        for (leaf, layout) in inventory.layer_native(cfg, layer, 2, owner)?.swap_remove(index) {
            ensure!(
                !layout.fp8 && matches!(leaf.as_str(), "self_attn.q_a_proj" | "self_attn.kv_a_proj_with_mqa"),
                "{prefix}: unsupported native FITQ operand {leaf}"
            );
            let values = take(
                rank,
                &format!("{}.weight", layout.stem),
                Some(usize::try_from(layout.bytes()?)?),
            )?;
            attention_native.insert(
                leaf,
                NativeAttentionWeights {
                    layout,
                    values,
                    scales: None,
                },
            );
        }
        ensure!(
            core.len() + attention_native.len() == if share.present() { 7 } else { 3 },
            "{prefix}: incomplete FITQ layer"
        );
        result.push(GlmfLayer {
            attention,
            dense,
            split: true,
            attention_share: share,
            kda_channel: false,
            core,
            attention_native,
            operands,
            native: Default::default(),
            native_projections: Default::default(),
        });
    }
    ensure!(
        rank.exact.is_empty() && rank.layers.is_empty(),
        "unbound FITQ weights on rank {index}: {:?}",
        rank.exact.keys().next()
    );
    Ok(result)
}

#[test]
fn glmf_fitq2_target_activation_blocks() -> Result<()> {
    use super::super::draft_cli_tests::parse;
    use crate::shared::experts::rtx::exl3::fitq2::fixture::{write_rtx_decode, write_rtx_package};
    use cuteafd_loader_glm5_flash::placement::families::glm5_flash::fixture::inputs;
    use cuteafd_loader_io::formats::exl3_storage::FITQ_FQ_TIERS;
    use cuteafd_loader_placement::{
        formats::fitq2::ExpertTileOrder, placement::inventory, plan::checkpoint::CoreView,
    };

    let dir = tempfile::tempdir()?;
    super::admission_tests::checkpoint(dir.path())?;
    let geometry = cuteafd_core::ExpertGeometry::GLM5_FLASH;
    let kit = tempfile::tempdir()?;
    let name = cuteafd_loader_io::Exl3Codebook::FitqF32.package_name(geometry.family().unwrap(), &FITQ_FQ_TIERS);
    let package = kit.path().join("exl3").join(name).join("rtx-tp2");
    write_rtx_package(&package, geometry, 2, FITQ_FQ_TIERS, ExpertTileOrder::InputMajor, [12, 0], "fp32", true)?;
    write_rtx_decode(&package)?;
    use cuteafd_loader_glm5_flash::plan::families::glm5_flash::fitq2::set_activation_block;
    for (block, allowed) in [
        (None, true), (Some(128.into()), true),
        (Some(64.into()), false), (Some(serde_json::Value::Null), false),
    ] {
        set_activation_block(dir.path(), block)?;
        let view = CheckpointView::select(dir.path(), CoreView::Original)?;
        let cfg = GlmNextConfig::from_hf(&view.config()?)?;
        let routing = Routing {
            block: view.fitq2().unwrap().a8,
            programs: routed_programs(&view)?.unwrap(),
            rtx_a8: Some(true),
            spark_a8: None,
        };
        for (prefill, decode) in [
            ("auto", "auto"), ("exact", "exact"), ("int8", "exact"), ("core:int8", "exact"),
            ("core:exact,rtx:int8", "exact"), ("exact", "core:int8"), ("exact", "rtx:int8"), ("exact", "int8"),
        ] {
            let mut args = parse(&["--exl3-prefill", prefill, "--exl3-decode", decode]);
            args.native_lib = kit.path().join("native.so");
            if !allowed && (prefill.contains("int8") || decode.contains("int8")) {
                // Direct admission must reject before it even looks for a second GPU or installed programs.
                let input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
                let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
                let err = prepare_tp2(&args, &view, input, 188, process).err().context("accepted incompatible TP2")?;
                assert!(err.to_string().contains("a8_block_size=128"), "{err:#}");
            }
            let result = resolve_activations(&mut args, &view);
            if !allowed && (prefill.contains("int8") || decode.contains("int8")) {
                let err = result.expect_err("accepted incompatible activation block");
                assert!(err.to_string().contains("a8_block_size=128"), "{err:#}");
                continue;
            }
            if matches!(decode, "int8" | "core:int8") {
                let err = result.expect_err("a core without FITQ matrices ran INT8");
                assert!(err.to_string().contains("dense core has no FITQ matrices"), "{err:#}");
                continue;
            }
            result?;
            let policy = routing.selection(&args)?;
            let core = args.core_precision();
            let (actual, default) = routing.reported_prefill(&args, true, false)?;
            let auto = if allowed { "int8" } else { "exact" };
            assert_eq!(default, auto);
            assert_eq!(actual, match prefill { "auto" => auto, "core:int8" => "int8", other => other });
            assert_eq!(core.fitq == Policy::Int8, actual == "int8");
            assert_eq!(policy.prefill == Policy::Int8, actual.ends_with("int8"));
            assert_eq!(policy.decode == Policy::Int8, decode == "rtx:int8" || decode == "auto" && allowed);
            assert!(!core.fitq_decode.dense());

            let mut input = inputs(&cfg, 2, inventory::PRO_TOTAL_BYTES);
            input.spark_ranks = 0;
            input.prefill_lanes = 1;
            input.prefill_rows = 256;
            input.decode_rows = 64;
            input.drafter_bytes = 0;
            input.drafter_weights.0 = 0;
            input.expert_workspace = 0;
            input.tp2_workspace = [0; 2];
            let process = ProcessOwners::new((512 << 30, 512 << 30), 8 << 30);
            let (admitted, _) = admit_local(&view, input, 188, &[1, 0], &package, policy, process)?;
            let (workspace, ranks) = routed::prepare(&admitted, &[1, 0], &package)?;
            assert_eq!(ranks.len(), 2);
            assert_eq!(workspace.policy, policy);
            if policy.decode == Policy::Int8 {
                assert_eq!(workspace.policy.export(16), "m16-a8-decode");
                assert_eq!(workspace.policy.export(256), if policy.prefill == Policy::Int8 { "m256-a8" } else { "m256" });
            }
        }
    }
    Ok(())
}

#[test]
fn glmf_fitq2_slot_prefill_obeys_both_homes_and_decode_rows() -> Result<()> {
    use cuteafd_loader_io::formats::{exl3_storage::FITQ_Q4K6, fitq2::{A8Block, slots::SlotPrograms}};
    use cuteafd_loader_placement::formats::fitq2::Fitq2RoutedPrograms;
    use super::super::draft_cli_tests::parse;
    for ships in [true, false] {
        let routing = Routing {
            block: A8Block::Block(128),
            programs: Fitq2RoutedPrograms::Slots(SlotPrograms::for_codes([FITQ_Q4K6], true)?),
            rtx_a8: Some(true),
            spark_a8: Some(ships),
        };
        for rows in ["64", "128"] {
            let mut args = parse(&["--decode-rows", rows]);
            resolve_prefill_activations(&mut args, routing.block)?;
            assert!(args.core_precision().fitq.dense());
            assert_eq!(routing.selection(&args)?.prefill.dense(), ships);
            let expected = if ships { "int8" } else { "core:int8,rtx:exact,sparks:exact" };
            assert_eq!(routing.reported_prefill(&args, true, true)?, (expected.into(), expected.into()));
            args.fitq_prefill = "core:int8,rtx:exact".parse().unwrap();
            resolve_prefill_activations(&mut args, routing.block)?;
            assert_eq!(routing.selection(&args)?.prefill, Policy::Exact);
        }
    }
    Ok(())
}
