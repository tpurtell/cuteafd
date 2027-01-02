//! V4.1 CED ownership stays fixed; pool and local experts use shared admission.
use cuteafd_loader_placement::plan::fitq_decode::{self, Decode};
use crate::serving_capacity::v41_routes::{Precision, Step};
use cuteafd_loader_placement::plan::fitq_prefill::{Mode, Request};
use cuteafd_core::memory_layout::{Basis, Category};
use cuteafd_loader_placement::placement::*;
pub mod admission;
pub mod expert_cache;
pub mod owners;
pub mod resident;
pub mod streams;
pub mod weight_layout;

/// Exact expert allocation extents, supplied either by linked native info or
/// the corresponding published AOT manifest. No device-specific estimate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeWorkspace {
    pub scratch_bytes: u64,
    pub kernel_intermediate: u64,
}

impl NativeWorkspace {
    pub fn from_manifest(
        manifest: &serde_json::Value,
        role: &str,
        rows: u64,
        hidden: u64,
        intermediate: u64,
        experts: u64,
        topk: u64,
    ) -> anyhow::Result<Self> {
        use anyhow::{ensure, Context};
        ensure!(
            manifest["role"].as_str() == Some(role),
            "V4.1 expert manifest role mismatch"
        );
        for (key, expected) in [
            ("hidden", hidden),
            ("intermediate", intermediate),
            ("experts", experts),
            ("topk", topk),
        ] {
            ensure!(
                manifest["geometry"][key].as_u64() == Some(expected),
                "V4.1 expert manifest geometry mismatch: {key}"
            );
        }
        let capacities = expert_capacities(rows, role == "rtx_backbone")?;
        let variants = manifest["variants"]
            .as_array()
            .context("missing expert capacity variants")?;
        let mut scratch_bytes = 0;
        for capacity in capacities {
            let matching: Vec<_> = variants
                .iter()
                .filter(|v| v.get("requested_rows").unwrap_or(&v["capacity_rows"]).as_u64() == Some(capacity))
                .collect();
            ensure!(
                matching.len() == 1,
                "missing or duplicate V4.1 expert capacity {capacity}"
            );
            scratch_bytes = scratch_bytes.max(
                matching[0]["core_scratch_nbytes"]
                    .as_u64()
                    .context("missing exact V4.1 expert scratch extent")?,
            );
        }
        let kernel_intermediate = manifest["geometry"]["kernel_intermediate"]
            .as_u64()
            .context("missing expert resident width")?;
        ensure!(
            kernel_intermediate >= intermediate && kernel_intermediate % 32 == 0,
            "unsupported V4.1 expert resident width"
        );
        Ok(Self {
            scratch_bytes,
            kernel_intermediate,
        })
    }

    /// One lane's allocations, matching LocalExpertWave or OwnerPair (`OwnerPair::
    /// device_bytes_for` with `OwnerPolicy::native`): the TP2 owner keeps
    /// BF16 route planes on NVFP4 and FP32 token sums on MXFP4 (the shipped
    /// TP2 reducer sums routes; startup cross-checks the exact arena).
    pub fn lane_requests(
        self,
        rows: u64,
        hidden: u64,
        topk: u64,
        dual: bool,
        nvfp4: bool,
    ) -> anyhow::Result<Vec<u64>> {
        use anyhow::Context;
        let columns = if dual { if nvfp4 { topk.checked_mul(2).context("V4.1 expert route extent overflow")? } else { 4 } }
            else { 2 };
        let output = rows
            .checked_mul(hidden)
            .and_then(|n| n.checked_mul(columns))
            .context("V4.1 expert output overflow")?;
        let mut requests = vec![self.scratch_bytes, output];
        if dual { requests.extend(owner_workspace(rows, hidden, topk)?); }
        Ok(requests)
    }
}

/// Enumerate retained scratch specializations independently of numerical
/// dispatch: MXFP4/EXL3 use admitted reduction plans; NVFP4 keeps FirstCapacity.
pub fn expert_capacities(rows: u64, local: bool) -> anyhow::Result<Vec<u64>> {
    use anyhow::{ensure, Context};
    ensure!((1..=4096).contains(&rows), "invalid V4.1 expert capacity");
    let capacities = cuteafd_core::V41_TARGET_CAPACITIES;
    let compiled = capacities
        .into_iter()
        .find(|&n| n >= rows)
        .context("missing expert capacity")?;
    if local {
        ensure!(
            rows == compiled,
            "local expert rows must be a compiled capacity"
        );
        Ok(cuteafd_core::V41_DECODE_CAPACITIES.map(|n| n as u64)
            .into_iter()
            .filter(|&n| n < rows)
            .chain([rows])
            .collect())
    } else {
        Ok(capacities.into_iter().filter(|&n| n <= compiled).collect())
    }
}

/// The native packer's four resident planes, independent of staging format.
/// NVFP4 scales remain the checkpoint's calibrated K16 planes and vectors.
pub use cuteafd_loader_placement::{placement::shared_helpers::v41_resident_bytes as resident_bytes, placement::shared_helpers::v41_resident_planes as resident_planes};

pub fn expert_cost(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    layer: usize,
    world: usize,
    rank: usize,
    stored: u64,
) -> anyhow::Result<Bytes2> {
    use anyhow::{ensure, Context};
    ensure!(
        matches!(world, 1 | 2) && rank < world && layer < 40,
        "invalid V4.1 RTX expert selection"
    );
    if catalog.fitq2().is_some() {
        // The loader's ring is host memory, not a device packing allocation.
        return Ok(Bytes2 { resident: catalog.fitq2_rtx_layer_cost(layer, world, rank)?, staging: 0 });
    }
    if let Some(exl3) = catalog.exl3() {
        let resident = exl3.residency(cuteafd_loader_placement::V41Exl3Layer::Backbone(layer), world, rank)?.device_arena_layout()?.1;
        return Ok(Bytes2 { resident: resident as u64, staging: 0 });
    }
    let selection = if world == 1 {
        cuteafd_loader_placement::V41ExpertSelection::BackboneFull { layer, expert: 0 }
    } else {
        cuteafd_loader_placement::V41ExpertSelection::BackboneTp2 {
            layer,
            expert: 0,
            rank,
        }
    };
    let nvfp4 = catalog.nvfp4().is_some();
    let staging = if nvfp4 {
        catalog.nvfp4_expert_staging(selection)?.staging_bytes()
    } else {
        catalog.expert_staging(selection)?.staging_bytes()
    };
    let shape = catalog.routed_experts();
    let resident = if !nvfp4 && catalog.mxfp4_scale_codes() {
        cuteafd_loader_io::formats::scale_codes::expert_bytes(shape.experts as u64, shape.hidden as u64,
            shape.intermediate as u64 / world as u64).context("coded expert residency overflow")?
    } else {
        resident_bytes(shape.hidden as u64, stored, shape.experts as u64, nvfp4)?
    };
    Ok(Bytes2 { resident, staging: staging as u64 })
}

/// Plain `int8` on MUL1 has always selected only routed experts. Only an explicit
/// dense request can change the target, TP2 shared halves and dSpark main context.
pub fn dense_precision(prefill: Request) -> Precision {
    match prefill {
        Request::Parts { core: Mode::Int8, .. } => Precision::A8,
        _ => Precision::A16,
    }
}

/// Keep the checkpoint qualification gate ahead of both planner and worker selection.
pub fn launch_prefill(catalog: &cuteafd_loader_placement::OfficialV41Catalog, request: Request, decode: u32, sparks: usize)
    -> anyhow::Result<Request> {
    request.check_checkpoint(catalog.snapshot(), "deepseek_v41", catalog.trellis_codebook())?;
    if catalog.fitq2().is_some() {
        let manifest = catalog.selected_view().and_then(|view| view.fitq2())
            .ok_or_else(|| anyhow::anyhow!("missing V4.1 FITQ manifest"))?;
        return request.v41_fitq2_prefill().for_a8_block(manifest.a8)?.for_decode_rows(decode);
    }
    layout_prefill(request, decode, sparks)
}

fn layout_prefill(request: Request, decode: u32, sparks: usize) -> anyhow::Result<Request> {
    let routed = request.for_decode_rows(decode)?.for_v41_sparks(sparks)?;
    if dense_precision(request) == Precision::A16 { return Ok(routed); }
    // Preserve an explicit pair even when both modes are INT8.
    let routed = match routed {
        Request::Int8 => Mode::Int8,
        Request::Exact => Mode::Exact,
        Request::Auto => Mode::Auto,
        Request::Parts { .. } => anyhow::bail!("expected a resolved routed mode"),
    };
    Ok(Request::Parts { core: Mode::Int8, routed })
}

/// Native and A16 lanes use the coordinator's covering capacity. The INT8 ladder
/// covers its own live extent and sizes the output planes at that extent.
pub fn decode_expert_capacity(rows: u32, routed: fitq_decode::Policy) -> anyhow::Result<u32> {
    if routed == fitq_decode::Policy::Int8 {
        anyhow::ensure!((1..=fitq_decode::MAX_ROWS).contains(&rows), "invalid V4.1 routed INT8 decode width {rows}");
        return Ok(rows);
    }
    cuteafd_core::V41_TARGET_CAPACITIES.into_iter().find(|&c| c >= u64::from(rows))
        .map(|c| c as u32).ok_or_else(|| anyhow::anyhow!("V4.1 local expert decode capacity exceeds 4096 ({rows})"))
}

pub fn dual_attention_warning() -> cuteafd_core::unqualified_work::UnqualifiedWorkWarning {
    cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new("attention", "deepseek_v41", "tp2_heads",
        "Opt-in 32-head attention on each GPU with replicated KV awaits full-model qualification (#1595)")
}

pub fn mul1_decode_warning() -> cuteafd_core::unqualified_work::UnqualifiedWorkWarning {
    cuteafd_core::unqualified_work::UnqualifiedWorkWarning::new("routed_decode", "deepseek_v41", "mul1-int8",
        "Opt-in MUL1 INT8 decode and verify await full-model GPU qualification (#1543)")
}

/// Only an explicit routed request selects native MUL1 slots. Decode lanes run one launch each.
pub fn launch_decode(catalog: &cuteafd_loader_placement::OfficialV41Catalog, request: fitq_decode::Request,
    rows: u32, sparks: usize) -> anyhow::Result<Decode> {
    if catalog.fitq2().is_some() { return Ok(request.v41_fitq2()); }
    let decode = request.opt_in();
    if decode.int8() {
        anyhow::ensure!(!decode.core.routed() && catalog.exl3().is_some_and(|m|
            m.codebook() == cuteafd_loader_io::Exl3Codebook::Mul1),
            "V4.1 INT8 decode requires MUL1 routed experts and EXL3_DECODE=rtx:int8");
        decode.check_one_launch(rows as usize)?;
        anyhow::ensure!(sparks == 0 || (catalog.routed_experts().intermediate / 128) % sparks == 0,
            "V4.1 MUL1 INT8 decode does not support compact TP{sparks} expert slices");
    }
    Ok(decode)
}

/// Exact conditional expert owners: immutable checkpoint residency and two
/// independent serving lanes. Fixed target lanes stay in the baseline.
/// Expert costs per layer and the RTX expert workspace for `lanes` target
/// passes (two decode lanes plus any further prefill slot), each with its own
/// local or TP2 expert wave.
/// Per-layer expert costs, and the coordinator's expert workspaces: the
/// prefill slots' (one per slot on one RTX at the `rows` unit; one shared TP2
/// arena on two, planes at the `reserve`) and each of the `lanes` decode
/// lanes' at `decode_rows`. `prefill` is the launch's `EXL3_PREFILL`: int8 sizes the package's int8 programs.
#[allow(clippy::too_many_arguments)]
pub fn expert_inventory(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    programs: &std::path::Path,
    rows: u64,
    gpus: usize,
    sms: u32,
    slots: usize,
    reserve: u64,
    decode_rows: u64,
    lanes: u8,
    prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    decode_plan: owners::FitqDecode,
) -> anyhow::Result<(Vec<ExpertCost>, Vec<u64>)> {
    use anyhow::{ensure, Context};
    let prefill = prefill.for_decode_rows(u32::try_from(decode_rows)?)?;
    ensure!(matches!(gpus, 1 | 2), "V4.1 supports one or two RTX owners");
    ensure!((1..=4).contains(&slots) && rows <= reserve, "V4.1 runs one to four prefill slots in the reserve");
    // Slot arenas run live rows on the covering AOT capacity; decode lanes
    // at their compiled width.
    let slot_capacity = if gpus == 1 && catalog.fitq2().is_none() {
        u64::from(cuteafd_core::coordinator_programs::v41_aot_rows(u32::try_from(rows)?)
            .context("invalid V4.1 prefill rows")?)
    } else { rows };
    let decode_capacity = if gpus == 1 && catalog.fitq2().is_none() {
        u64::from(decode_expert_capacity(u32::try_from(decode_rows)?, decode_plan.modes.routed)?)
    } else { decode_rows };
    let (experts, slot) = expert_workspace(catalog, programs, slot_capacity, reserve, gpus, sms, decode_rows, Step::Prefill, prefill, &decode_plan)?;
    let (_, decode) = expert_workspace(catalog, programs, decode_capacity, decode_rows, gpus, sms, decode_rows, Step::Decode, prefill, &decode_plan)?;
    ensure!(matches!(lanes, 1 | 2), "V4.1 runs one or two decode lanes");
    let mut workspace = slot.repeat(if gpus == 1 { slots } else { 1 });
    workspace.extend(decode.repeat(usize::from(lanes)));
    Ok((experts, workspace))
}

/// Validate the installed slot bank and charge its retained capacities once.
pub(crate) fn fitq2_workspace(
    slots: &cuteafd_loader_placement::families::deepseek_v41::v41_catalog::fitq2::V41Fitq2Catalog,
    manifest: &std::path::Path, rows: u64, gpus: usize, programs: cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms,
) -> anyhow::Result<Vec<(String, u64)>> {
    use cuteafd_loader_placement::{
        serving_capacity::{Exl3Epilogue, Exl3WorkspaceAlign, Exl3WorkspaceLayout, exl3_rtx_output_bytes},
    };
    use cuteafd_loader_plan::plan::fitq_bank;
    let geometry = cuteafd_core::ExpertGeometry::DEEPSEEK_V41;
    let routed = slots.routed_programs()?;
    let codebook = cuteafd_loader_io::Exl3Codebook::FitqF32;
    let name = codebook.package_name("v41", routed.class.menu());
    let package = fitq_bank::package_root_beside(manifest, &name)?.join(format!("rtx-tp{gpus}"));
    let layout = fitq_bank::RoutedLayout {
        geometry, width: slots.rank_width(gpus, 0, false)?, experts: geometry.experts as usize,
        routed, spark: false,
    };
    let ladder = cuteafd_core::Exl3RowPolicy::for_geometry(geometry);
    let capacities = programs.capacities(ladder, usize::try_from(rows)?)?;
    let manifests = layout.input_major_manifests(&package, &capacities, programs)?;
    let physical = Exl3WorkspaceLayout::from_manifests_with_align(
        &manifests, !geometry.exl3_bf16_input(), Exl3Epilogue::Sum,
        Exl3WorkspaceAlign::for_rtx_geometry(geometry),
    )?;
    let mut requests = Exl3WorkspaceLayout::rtx_receipts(
        physical.owners.iter().map(|owner| (owner.name.as_str(), owner.bytes)), &capacities,
    )?;
    requests.push(("output".into(), exl3_rtx_output_bytes(rows, u64::from(geometry.hidden))?));
    Ok(requests)
}

/// Per-layer costs, and one expert workspace at `rows` (TP2: planes at `reserve`), for `step` on a server of
/// `decode_rows` decode rows.
#[allow(clippy::too_many_arguments)]
fn expert_workspace(
    catalog: &cuteafd_loader_placement::OfficialV41Catalog,
    programs: &std::path::Path,
    rows: u64,
    reserve: u64,
    gpus: usize,
    sms: u32,
    decode_rows: u64,
    step: Step,
    prefill: cuteafd_loader_placement::plan::fitq_prefill::Request,
    decode_plan: &owners::FitqDecode,
) -> anyhow::Result<(Vec<ExpertCost>, Vec<u64>)> {
    use anyhow::{ensure, Context};
    let shape = catalog.routed_experts();
    ensure!(
        shape.layers == 40 && shape.hidden == 5120,
        "unsupported V4.1 expert geometry"
    );
    let parent = programs
        .parent()
        .context("program manifest has no parent")?;
    let local = gpus == 1;
    let role = if local { "rtx_backbone" } else { "rtx_tp2" };
    // A compiled capacity on one RTX (the caller covers live rows); TP2 rows.
    let capacity = rows;
    let (stored, routed) = if catalog.exl3().is_some() || catalog.fitq2().is_some() {
        let owners = if let Some(slots) = catalog.fitq2() {
            let routed = cuteafd_loader_placement::plan::fitq_decode::RoutedPrograms {
                prefill: prefill.v41_fitq2_routed(), decode: decode_plan.modes.routed, c6_decode: false,
            };
            fitq2_workspace(slots, programs, capacity, gpus, routed)?
        } else {
            rtx_onboard::exl3_workspace_with_decode(catalog, Some(programs), capacity, gpus, prefill.routed(), decode_plan.modes)?
        };
        let mut requests = owners.into_iter().map(|(_, bytes)| bytes).collect::<Vec<_>>();
        // The package's owners and FP32 sums, then one RTX's BF16 output, or the shared pair's reducer: its BF16
        // output and one FP32 staging plane, as each card replies one sum per token (`PartialLayout::Tokens`).
        if local { requests.push(capacity * shape.hidden as u64 * 2); }
        else { requests.extend(owner_workspace(capacity, shape.hidden as u64, 1)?); }
        (0, requests)
    } else {
        catalog.routed_prefill(prefill.routed(), false)?;
        let format = if catalog.nvfp4().is_some() {
            "nvfp4"
        } else {
            "mxfp4"
        };
        let path = parent
            .join("V41_EXPERT_WORKSPACES")
            .join(format!("{format}_{role}.json"));
        let value =
            serde_json::from_slice(&std::fs::read(&path).with_context(|| {
                format!("missing exact workspace manifest {}", path.display())
            })?)?;
        let workspace = NativeWorkspace::from_manifest(
            &value,
            role,
            capacity,
            shape.hidden as u64,
            (shape.intermediate / gpus) as u64,
            shape.experts as u64,
            shape.topk as u64,
        )?;
        (
            workspace.kernel_intermediate,
            workspace.lane_requests(
                capacity,
                shape.hidden as u64,
                shape.topk as u64,
                !local,
                catalog.nvfp4().is_some(),
            )?,
        )
    };
    let lane = if local {
        routed
    } else {
        let fp8: serde_json::Value =
            serde_json::from_slice(&std::fs::read(parent.join("V41_FP8_AOT.json"))?)?;
        // Shared TP2 (its sums a plane at the reserve) and the peer inputs
        // and final output planes at the reserve (WP7 `tp2_ffn::Storage`).
        let programs = owners::NativePrograms::new(&fp8, sms)?.with_core(catalog.exl3_core(), false, decode_rows)?
            .with_prefill_precision(dense_precision(prefill))
            .with_fitq_decode(decode_plan.clone());
        let mut routed = routed;
        routed.extend(programs.shared_half_workspace(reserve, rows, step)?);
        routed.extend([
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(reserve * 10240)?,
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(reserve * 5280)?,
            reserve * 24,
            reserve * 24,
            reserve * 10240,
        ]);
        routed
    };
    // Prefill and decode share the same immutable expert arenas.
    if matches!(step, Step::Decode) { return Ok((Vec::new(), lane)); }
    Ok((expert_costs(catalog, gpus, stored)?, lane))
}

/// The shared solver consumes the same per-layer prefix costs for an offline
/// plan and a measured native start. Only native experts need a slab width.
pub fn expert_costs(catalog: &cuteafd_loader_placement::OfficialV41Catalog, ranks: usize, stored: u64)
    -> anyhow::Result<Vec<ExpertCost>> {
    anyhow::ensure!(matches!(ranks, 1 | 2), "invalid V4.1 expert owners");
    let local = ranks == 1;
    (0..catalog.routed_experts().layers)
        .map(|layer| {
            let mut cost = ExpertCost {
                whole: Bytes2::default(),
                half: [Bytes2::default(); 2],
                tp2: !local,
                whole_supported: true, spark_ok: true,
            };
            if local {
                cost.whole = expert_cost(catalog, layer, 1, 0, stored)?;
            } else {
                for rank in 0..2 {
                    cost.half[rank] = expert_cost(catalog, layer, 2, rank, stored)?;
                }
            }
            Ok(cost)
        })
        .collect()
}

/// Every device byte one draft stage's EXL3 experts own at `rows`: the package's workspace and FP32 sums
/// (`Exl3Tp2::workspace_bytes_for_selection`) plus the draft owner's planes around them (#887 WS5).
pub fn exl3_draft_arenas(catalog: &cuteafd_loader_placement::OfficialV41Catalog, programs: &std::path::Path,
    rows: u64, tp2: bool) -> anyhow::Result<owners::DraftArenas> {
    // Split experts never run the whole package, so it need not be installed; their price is the halves.
    let mut own = exl3_draft_scratch(catalog, programs, rows, if tp2 { 2 } else { 1 })?;
    own.push(rows * 5120 * 4);
    Ok(owners::DraftArenas::exl3(own.clone(), tp2.then_some(own), rows))
}

/// The drafter's request lanes, main contexts and windows with every allocation listed, from the packages beside the
/// `programs` manifest. `catalog` supplies the draft tensors ([`OfficialV41Catalog::draft`]), `native` is the target's.
/// `rows` is the prefill unit; the drafter always runs its full native block.
///
/// [`OfficialV41Catalog::draft`]: cuteafd_loader_placement::OfficialV41Catalog::draft
#[allow(clippy::too_many_arguments)]
pub fn draft_runtime(catalog: &cuteafd_loader_placement::OfficialV41Catalog, native: &owners::NativePrograms,
    programs: &std::path::Path, rows: u64, decode_rows: u64, requests: u64, lanes: u64, ranks: usize,
    head: resident::Fp8Head, tp2: bool) -> anyhow::Result<Vec<Demand>> {
    use anyhow::Context;
    anyhow::ensure!(catalog.fitq2().is_none(), cuteafd_loader_placement::families::deepseek_v41::v41_catalog::drafter::NOT_BUNDLED);
    let width = cuteafd_core::MAX_DSPARK_PROPOSALS as u64;
    if catalog.exl3().is_some() {
        let arenas = exl3_draft_arenas(catalog, programs, owners::draft_capacity(requests, lanes, width)?, tp2)?;
        return if tp2 { native.dspark_tp2_over(arenas, rows, decode_rows, requests, lanes, width, head) }
            else { native.dspark_over(&arenas.whole, rows, decode_rows, requests, lanes, width, ranks, head) };
    }
    let directory = programs.parent().context("program manifest has no parent")?;
    let manifest = |name: &str, what: &str| -> anyhow::Result<serde_json::Value> {
        Ok(serde_json::from_slice(&std::fs::read(directory.join(name))
            .with_context(|| format!("missing V4.1 {what} allocation manifest"))?)?)
    };
    let experts = manifest("V41_EXPERT_AOT.json", "dSpark coordinator")?;
    let native = native.native_draft();
    if !tp2 { return native.dspark(&experts, rows, decode_rows, requests, lanes, width, ranks, head); }
    let halves = manifest("V41_EXPERT_WORKSPACES/mxfp4_dspark_tp2.json", "TP2 dSpark")?;
    native.dspark_tp2(&experts, &halves, rows, decode_rows, requests, lanes, width, head)
}

/// Kernel scratch of the drafter's EXL3 experts at `rows`, from their own package: its routed
/// geometry (128 experts, top 3) and decoder tiers differ from the target's.
fn exl3_draft_scratch(catalog: &cuteafd_loader_placement::OfficialV41Catalog, programs: &std::path::Path,
    rows: u64, world: usize) -> anyhow::Result<Vec<u64>> {
    use anyhow::{ensure, Context};
    const FAMILY: &str = "v41_dspark";
    const TOP_K: u64 = 3;
    ensure!((1..=4096).contains(&rows) && matches!(world, 1 | 2), "invalid V4.1 EXL3 draft expert geometry");
    let exl3 = catalog.exl3().context("the drafter's routed experts are not EXL3")?;
    ensure!(exl3.experts.draft_stages > 0, "this catalog was opened without the drafter's routed experts");
    let shape = catalog.routed_experts();
    let roots = [programs.parent().context("program manifest has no parent")?.join("exl3"),
        inventory::image_lib(Some(programs)).join("exl3")];
    let layout = format!("rtx-tp{world}");
    let package = roots.iter().map(|root| root.join(exl3.draft_package_name(FAMILY)).join(&layout)).find(|path| path.is_dir())
        .with_context(|| exl3.codebook().missing_package_detail(FAMILY, exl3.draft_decoder_tiers(), &layout, &roots))?;
    let manifests = inventory::exl3_capacities(rows).into_iter().map(|capacity| {
        let value = rtx_onboard::routed_capacity_manifest(&package, exl3.codebook(), u32::try_from(capacity)?,
            cuteafd_loader_placement::plan::fitq_prefill::Policy::Exact)?;
        for (key, expected) in [("capacity", capacity), ("hidden", shape.hidden as u64), ("top_k", TOP_K),
            ("intermediate", (shape.intermediate / world) as u64), ("experts", shape.draft_experts as u64)] {
            ensure!(value[key].as_u64() == Some(expected), "{}/m{capacity}: {key} is not {expected}", package.display());
        }
        Ok(value)
    }).collect::<anyhow::Result<Vec<_>>>()?;
    let geometry = cuteafd_core::ExpertGeometry {
        topk: TOP_K as u32, experts: shape.draft_experts.try_into()?, layers: shape.draft_stages.try_into()?,
        ..shape.geometry()?
    };
    rtx_onboard::check_native_rtx_rank(&manifests, geometry, exl3.draft_decoder_tiers())
        .with_context(|| package.display().to_string())?;
    Ok(cuteafd_loader_placement::serving_capacity::Exl3WorkspaceLayout::from_manifests_with_align(
        &manifests,
        true,
        cuteafd_loader_placement::serving_capacity::Exl3Epilogue::Sum,
        cuteafd_loader_placement::serving_capacity::Exl3WorkspaceAlign::Align64K,
    )?
    .owners
    .into_iter()
    .map(|owner| owner.bytes)
    .collect())
}

/// The shared pair's reducer: one FP32 plane per reply column the peer sends, and the BF16 output.
pub fn owner_workspace(rows: u64, hidden: u64, topk: u64) -> anyhow::Result<[u64; 2]> {
    let plane = |bytes: u64| rows.checked_mul(hidden).and_then(|n| n.checked_mul(bytes))
        .ok_or_else(|| anyhow::anyhow!("V4.1 owner workspace overflow"));
    Ok([plane(topk.checked_mul(4).ok_or_else(|| anyhow::anyhow!("V4.1 owner route extent overflow"))?)?, plane(2)?])
}

/// The two TP2 FP8 projection plans keep each capacity's aligned arena, while
/// routed experts share a maximum-sized scratch arena across capacities.
pub fn shared_workspace(manifest: &serde_json::Value, rows: u64, sms: u32) -> anyhow::Result<u64> {
    Ok(owners::NativePrograms::new(manifest, sms)?.shared_half_workspace(rows, rows, Step::Decode)?.into_iter().sum())
}

/// Growth beyond the calibrated 48-row serving lanes. Keep verifier storage
/// independent of prefill rows and neural width; both target lanes retain it.
pub fn verify_workspace_growth(gpus: usize, rank: usize) -> u64 {
    assert!((1..=2).contains(&gpus) && rank < gpus);
    let extra_rows = cuteafd_core::V41_VERIFY_ROWS.saturating_sub(48) as u64;
    let sampler_row = 64 + 64 + 2 * 129280u64.div_ceil(32) * 4 + 2048 * 4 + 256 * (4 + 8) + 32;
    let normalization_row = 40960 + 16 + 10240 + 10240;
    let head_row = if gpus == 1 {
        normalization_row + 129280 * 4 + 8 + sampler_row
    } else {
        10240
            + 64640 * 4
            + if rank == 0 {
                8
            } else {
                24 + normalization_row + 129280 * 4 + sampler_row
            }
    };
    let sparse_row = 10 * 64 * 514 * 4 + 120;
    2 * extra_rows * (head_row + sparse_row)
}

/// Both target lanes reuse block inputs as their hop destinations. The full
/// mHC residual and incoming pre coefficients move, without an extra receive slot.
pub fn execution_hops(ranks: usize) -> HopSpec {
    HopSpec {
        storage: HopStorage::DirectInput,
        row_bytes: 4 * 5120 * 2 + 4 * 4,
        rows: 4096,
        lanes: 2,
        entry_gpu: 0,
        head_gpu: u8::from(ranks == 2),
        terminal: TerminalHome::AttentionOwner,
    }
}

/// All weights, lanes, graphs and prefix state are charged in the inventory's
/// baseline. Pool units include private tails supplied by the caller as fixed.
/// What the V4.1 dSpark drafter retains, measured from its own plan before
/// any payload is read. Runtime owners come from `owners::NativePrograms::dspark`
/// (request lanes, main context, windows) on the default native BF16 path;
/// EXL3 arenas and TP2 expert halves are sized from their packages.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DraftInventory {
    /// Auxiliary transformer weights plus the routed experts this rank owns
    /// beside the head (whole TP1 experts, or the GPU1 TP2 half).
    pub resident: u64,
    /// Request lanes, main contexts and windows on each rank (index = GPU).
    pub runtime: Vec<Demand>,
    /// Equal weight allocations the routed experts split into on each GPU: one EXL3 arena, or one per native stage.
    pub expert_arenas: u64,
    /// Prefix draft marks (`DRAFT_MARK_BYTES` per retained mark slot).
    pub marks: u64,
    /// `--tp2-dspark-experts`: GPU0's checkpoint expert halves; runtime is separate.
    pub peer_half: u64,
    /// Largest transient load staging on the home and on the peer half; the
    /// caller folds it into the full dSpark load-phase peak.
    pub staging: [u64; 2],
    /// Routed-expert bytes resident while that staging is live, [home, GPU0
    /// TP2 half]: experts load first, serially, before anything else.
    pub loading_experts: [u64; 2],
    /// The loaders' exact device load bound per GPU [home, GPU0 TP2 half]:
    /// max(experts + their staging, all retained weights). Runtime owners
    /// (lanes, windows, main contexts) are not part of loading.
    pub loader_peak: [u64; 2],
    /// The independently retired dense arena on the home GPU
    /// (`weight_layout::draft_layout`). Its extent is part of `resident`;
    /// admission charges it as one arena plus its tail and the remainder of
    /// `resident` as routed experts.
    pub dense: Option<cuteafd_loader_placement::serving_capacity::WeightArenaLayout>,
}

impl DraftInventory {
    /// The full dSpark load phase above a pre-draft sample: experts plus their
    /// transient staging on each GPU that loads them (`request.startup`).
    pub fn load_phase(&self, ranks: usize) -> Result<Vec<Demand>, PlacementError> {
        if !(1..=2).contains(&ranks) { return Err(PlacementError::Inventory("V4.1 dSpark draft ranks")); }
        let home = (ranks - 1) as u8;
        let peak = |gpu: usize| self.loading_experts[gpu].checked_add(self.staging[gpu])
            .map(|bytes| bytes.max(self.loader_peak[gpu]))
            .ok_or(PlacementError::Overflow("V4.1 dSpark load phase"));
        let mut phases = vec![Demand::new(home, Category::Staging, "dSpark load phase", peak(0)?, Basis::Exact)];
        if self.peer_half > 0 {
            phases.push(Demand::new(0, Category::Staging, "dSpark TP2 load phase", peak(1)?, Basis::Exact));
        }
        phases.retain(|d| d.bytes > 0);
        Ok(phases)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuteafd_loader_placement::{placement::planner::Lifetime, placement::planner::Location, placement::planner::Operation, placement::planner::Phase, placement::planner::PrefillShape, placement::planner::Refusal};
    use admission::{production_request, AdmittedV41, ProductionInput};

    #[test]
    fn dense_prefill_is_independent_of_the_spark_expert_mode() -> anyhow::Result<()> {
        for sparks in [0, 2] {
            for request in ["auto", "exact", "int8", "rtx:int8", "core:exact,rtx:int8"] {
                assert_eq!(dense_precision(layout_prefill(request.parse().unwrap(), 64, sparks)?), Precision::A16);
            }
            for routed in [Mode::Auto, Mode::Exact, Mode::Int8] {
                let request = Request::Parts { core: Mode::Int8, routed };
                let effective = layout_prefill(request, 64, sparks)?;
                assert_eq!(dense_precision(effective), Precision::A8);
                assert_eq!(effective.routed(), request.for_v41_sparks(sparks)?);
                assert!(layout_prefill(request, 256, sparks).is_err());
            }
        }
        assert!(layout_prefill("core:int8,rtx:int8".parse().unwrap(), 64, 4).is_err());
        Ok(())
    }

    fn config() -> serde_json::Value {
        serde_json::from_str(include_str!("../../../../cuteafd-loader/src/families/deepseek_v41/official-v41-config.json")).unwrap()
    }

    /// Synthetic routed-layer costs; `arena` owns the exact expected peak.
    fn cost(ranks: usize) -> ExpertCost {
        ExpertCost {
            whole: Bytes2 { resident: 200 << 20, staging: 32 << 20 },
            half: [Bytes2 { resident: 100 << 20, staging: 16 << 20 }; 2],
            tp2: ranks == 2,
            whole_supported: true,
            spark_ok: true,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn admit(config: &serde_json::Value, ranks: usize, owners: Vec<admission::Owner>,
        draft: Option<DraftInventory>, experts: Vec<ExpertCost>, onboard: Onboard,
        pool: Option<u64>, context: u64, concurrency: u64, turns: u64, replicated: bool,
        free: u64,
    ) -> Result<AdmittedV41, Refusal> {
        let total = 96 << 30;
        let geometry = crate::serving_capacity::deepseek_v41_cache_geometry(config, ranks).unwrap();
        let slopes = geometry.ranks.iter().map(|rank| rank.persistent_unit_bytes).collect::<Vec<_>>();
        let budgets = admission::live_budgets(&vec![(total, total, free); ranks], &vec![64 << 30; 4])?;
        let input = ProductionInput {
            blas: Vec::new(),
            expert_usage: false,
            config, gpus: ranks, context, pool: cuteafd_loader_placement::placement::prepare_pool(crate::plan::testing::pool_facts(&vec![total; ranks], context, pool, 512, &slopes)).unwrap(),
            prefill: PrefillShape { rows: 128, waves: 1 }, concurrency, retained_turns: turns,
            replicated, spark_ranks: 4, onboard_minimum: 0, onboard_counts: None,
            experts, workspace: Vec::new(), owners, weight_arenas: Vec::new(), startup: Vec::new(), allowances: Vec::new(), streams: None,
            draft, encoders: Vec::new(), media_cache_bytes: 0,
            resident_weight_limit: u64::MAX, spark_reply_formats: Default::default(),
            operation: Operation::Serving, budgets,
        };
        let request = production_request(context, pool, onboard, PrefillShape { rows: 128, waves: 1 },
            Operation::Serving, u64::MAX, Default::default());
        input.prepare()?.admit(request)
    }

    #[test]
    fn expert_usage_is_admitted_once_per_canonical_ced_router() -> anyhow::Result<()> {
        use cuteafd_loader_placement::{placement::planner::ComponentKind, placement::planner::Recipe};
        let config = config();
        for ranks in [1, 2] {
            for enabled in [false, true] {
                let prepared = ProductionInput {
                    blas: Vec::new(),
                    expert_usage: enabled, config: &config, gpus: ranks, context: 512,
                    pool: cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(512, Some(4096), 512)).unwrap(), prefill: PrefillShape { rows: 128, waves: 1 },
                    concurrency: 1, retained_turns: 0, replicated: false, spark_ranks: 4,
                    onboard_minimum: 0, onboard_counts: None, experts: vec![cost(ranks); 40],
                    workspace: Vec::new(), owners: Vec::new(), weight_arenas: Vec::new(), startup: Vec::new(), allowances: Vec::new(), streams: None,
                    draft: None, encoders: Vec::new(), media_cache_bytes: 0,
                    resident_weight_limit: u64::MAX, spark_reply_formats: Default::default(),
                    operation: Operation::Serving,
                    budgets: admission::production_budgets(&vec![(96 << 30, 96 << 30); ranks],
                        0, Some(crate::plan::testing::SimulatedHost::raptor().host_ram), 0, &vec![64 << 30; 4])?,
                }.prepare()?;
                let request = production_request(512, Some(4096), Onboard::Layers(0),
                    PrefillShape { rows: 128, waves: 1 }, Operation::Serving, u64::MAX, Default::default());
                let contract = prepared.recipe.prepare(&request)?;
                let mut found = std::collections::BTreeSet::new();
                for component in &contract.components {
                    let ComponentKind::Allocation { template, .. } = &component.kind else { continue; };
                    if !template.id.starts_with("expert-usage.") { continue; }
                    assert!(found.insert(template.id.clone()));
                    assert_eq!(component.bytes.at(1)?, component.bytes.at(contract.maximum_pages)?);
                    if template.id == "expert-usage.history" {
                        assert_eq!(template.location, Location::HOST);
                        assert_eq!(template.bytes, prepared.recipe.expert_usage.as_ref().unwrap()
                            .host_bytes(ranks).unwrap() as u64);
                    } else {
                        assert_eq!(template.bytes, 40 * 384 * 2 * 8);
                        let gpu = template.id.split('.').nth(1).unwrap().trim_start_matches("gpu").parse::<u8>()?;
                        assert!(usize::from(gpu) < ranks);
                        assert_eq!(template.location, if template.id.ends_with("pinned") {
                            Location::PINNED
                        } else { Location::coordinator(gpu) });
                    }
                }
                assert_eq!(found.len(), if enabled { ranks * 3 + 1 } else { 0 });
                let admitted = prepared.admit(request)?;
                assert_eq!(admitted.expert_usage.is_some(), enabled);
            }
        }
        Ok(())
    }

    #[test]
    fn expert_usage_geometry_comes_from_checkpoint_and_refuses_invalid_headers() {
        let mut config = config();
        let geometry = admission::expert_usage_geometry(&config).unwrap();
        assert_eq!((geometry.layers, geometry.experts, geometry.topk), (40, 384, 6));
        assert_eq!(geometry.routed_layers, (0..40).collect::<Vec<_>>());
        assert_eq!(admission::expert_usage_geometry(&config["text_config"]).unwrap(), geometry);
        for (key, value) in [("n_routed_experts", 0), ("num_experts_per_tok", 385), ("num_hidden_layers", 39)] {
            let old = config["text_config"][key].take();
            config["text_config"][key] = serde_json::json!(value);
            assert!(admission::expert_usage_geometry(&config).is_err(), "{key}");
            config["text_config"][key] = old;
        }
    }

    /// A plan charges the streams of the tower and the expert split it chose, not of every candidate (#899).
    #[test]
    fn stream_slabs_follow_the_chosen_tower_and_expert_split() -> anyhow::Result<()> {
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
        use super::streams::{ServingStreams, Solved, LATE_STREAM_SLABS, STREAM_SLABS};
        let config = config();
        let (mut seen, mut charged) = (0, std::collections::BTreeSet::new());
        for ranks in [1usize, 2] {
            let streams = ServingStreams { gpus: ranks, decode_lanes: 2, prefill_slots: 3, sparks: true, draft_lanes: 2,
                draft_pair: ranks == 2, dual_attention: false, projections: Default::default(), vision: None, host_cache: true, expert_usage: true };
            let kinds = [EncoderKind::Rtx { gpu: 0 }, EncoderKind::Spark { rank: 0 }, EncoderKind::Off];
            for first in 0..kinds.len() {
                for (sparks, count) in [(4, 0), (4, 7), (4, 40), (0, 40)] {
                    let mut kinds = kinds.to_vec();
                    kinds.rotate_left(first);
                    if sparks == 0 { kinds.retain(|kind| !matches!(kind, EncoderKind::Spark { .. })); }
                    let encoders = kinds.iter().cloned().map(|kind| EncoderPlacement {
                        replicas: if matches!(kind, EncoderKind::Spark { .. }) { vec![1] } else { vec![] },
                        kind, weights: 0, scratch: 333, reason: "stream proof".into(), shortfall: 0 }).collect();
                    let streams = ServingStreams { sparks: sparks > 0, ..streams };
                    let mut prepared = ProductionInput {
                        blas: Vec::new(), expert_usage: false, config: &config, gpus: ranks, context: 512,
                        pool: cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(512, Some(512), 512)).unwrap(),
                        prefill: PrefillShape { rows: 128, waves: 1 }, concurrency: 1, retained_turns: 0, replicated: false,
                        spark_ranks: sparks, onboard_minimum: 0, onboard_counts: None, experts: vec![cost(ranks); 40],
                        workspace: Vec::new(), owners: vec![], weight_arenas: vec![], startup: vec![], allowances: vec![],
                        streams: Some(streams), draft: None, encoders, media_cache_bytes: 0, resident_weight_limit: u64::MAX,
                        spark_reply_formats: Default::default(), operation: Operation::Serving,
                        budgets: admission::live_budgets(&vec![(96 << 30, 96 << 30, 96 << 30); ranks], &vec![64 << 30; sparks])?,
                    }.prepare()?;
                    let request = production_request(512, Some(512), Onboard::Layers(count),
                        PrefillShape { rows: 128, waves: 1 }, Operation::Serving, u64::MAX, Default::default());
                    if ranks == 2 && first == 0 && sparks == 0 {
                        use cuteafd_loader_placement::placement::planner::Recipe;
                        for replicated in [false, true] {
                            prepared.recipe.replicated = replicated;
                            prepared.recipe.streams = Some(ServingStreams { dual_attention: !replicated, ..streams });
                            assert!(matches!(prepared.recipe.prepare(&request), Err(Refusal::InvalidFact(reason))
                                if reason.contains("dual attention streams differ from cache replication")));
                        }
                        prepared.recipe.replicated = false;
                        prepared.recipe.streams = Some(streams);
                    }
                    let admitted = prepared.admit(request)?;
                    let vision = match kinds[admitted.solved.decisions.encoder.unwrap()] {
                        EncoderKind::Rtx { gpu } => Some(gpu), _ => None };
                    let slabs = admitted.solved.facts.allowances.iter().filter(|owner| owner.source.starts_with(STREAM_SLABS)
                        || owner.source.starts_with(LATE_STREAM_SLABS)).map(|owner| (owner.source.clone(), owner.bytes)).collect::<Vec<_>>();
                    let wanted = streams.allowances(Solved::new(count, 40, vision))?.into_iter()
                        .map(|owner| (owner.source, owner.bytes)).collect::<Vec<_>>();
                    assert_eq!(slabs, wanted, "{ranks} RTX {sparks} Sparks {count} layers {kinds:?}");
                    seen += 1;
                    charged.insert(wanted);
                }
            }
        }
        assert!(seen == 24 && charged.len() > 6, "{seen} {}", charged.len());
        Ok(())
    }

    #[test]
    fn all_onboarded_experts_allow_a_budgeted_spark_tower() {
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
        let config = config();
        let input = ProductionInput {
            blas: Vec::new(),
            expert_usage: false, config: &config, gpus: 2, context: 32768, pool: cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(32768, Some(32768), 512)).unwrap(),
            prefill: PrefillShape { rows: 128, waves: 1 }, concurrency: 1, retained_turns: 0,
            replicated: false, spark_ranks: 1, onboard_minimum: 0, onboard_counts: None,
            experts: vec![cost(2); 40], workspace: Vec::new(), owners: vec![], weight_arenas: Vec::new(), startup: vec![], allowances: vec![], streams: None,
            draft: None, encoders: vec![EncoderPlacement { kind: EncoderKind::Spark { rank: 0 },
                weights: 123456, scratch: 654321, replicas: vec![], reason: "tower only".into(), shortfall: 0 }],
            media_cache_bytes: 0, resident_weight_limit: u64::MAX, spark_reply_formats: Default::default(),
            operation: Operation::Serving,
            budgets: admission::live_budgets(&[(96 << 30, 96 << 30, 96 << 30); 2], &[64 << 30]).unwrap(),
        };
        let request = production_request(32768, Some(32768), Onboard::Layers(40),
            PrefillShape { rows: 128, waves: 1 }, Operation::Serving, u64::MAX, Default::default());
        let mut prepared = input.prepare().unwrap();
        prepared.recipe.vision_arena = Some(cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new(
            "v41/vision", [("tower".into(), 123456)]).unwrap());
        let admitted = prepared.admit(request).unwrap();
        assert!(admitted.spark.spark_layers.is_empty());
        let owners = admitted.solved.facts.allocations.iter().filter(|owner| owner.id.starts_with("v41.encoder.")).collect::<Vec<_>>();
        assert_eq!(owners.iter().map(|owner| owner.bytes).sum::<u64>(), 123456 + 654321);
        assert!(owners.iter().all(|owner| owner.location.device == cuteafd_loader_placement::placement::planner::Device::Spark(0)));
    }

    #[test]
    fn vision_arenas_preserve_choices_payload_and_physical_device_binding() -> anyhow::Result<()> {
        use cuteafd_loader_plan::{plan::encoder::EncoderKind, plan::encoder::EncoderPlacement};
        use cuteafd_loader_placement::{placement::planner::Activation, placement::planner::ComponentKind, placement::planner::CoordinatorDevices, placement::planner::Device, placement::planner::Domain, placement::planner::Recipe, placement::planner::allocation_granularity_forecast};
        let config = config();
        // Deliberately include alignment padding so Managed B cannot masquerade as P.
        let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("v41/vision",
            [("first".into(), (1 << 20) + 1), ("second".into(), 2)])?;
        let payload = arena.payload_bytes() as u64;
        let extent = arena.bytes() as u64;
        assert!(extent > payload);
        for physical in [&[1][..], &[1, 0][..]] {
            let devices = CoordinatorDevices::new(physical)?;
            let ranks = physical.len();
            let mut kinds = vec![EncoderKind::Rtx { gpu: 0 }, EncoderKind::Spark { rank: 0 }, EncoderKind::Off];
            if ranks == 2 { kinds.insert(1, EncoderKind::Rtx { gpu: 1 }); }
            for first in 0..kinds.len() {
                let mut ordered = kinds.clone();
                ordered.rotate_left(first);
                let encoders = ordered.iter().cloned().map(|kind| EncoderPlacement {
                    replicas: if matches!(kind, EncoderKind::Spark { .. }) { vec![1] } else { vec![] },
                    kind, weights: payload, scratch: 333, reason: "arena proof".into(), shortfall: 0,
                }).collect();
                let mut prepared = ProductionInput {
                    blas: Vec::new(),
                    expert_usage: false, config: &config, gpus: ranks, context: 512, pool: cuteafd_loader_placement::placement::prepare_pool(cuteafd_loader_placement::placement::PoolFacts::new(512, Some(512), 512)).unwrap(),
                    prefill: PrefillShape { rows: 128, waves: 1 }, concurrency: 1, retained_turns: 0,
                    replicated: false, spark_ranks: 4, onboard_minimum: 0, onboard_counts: None,
                    experts: vec![cost(ranks); 40], workspace: Vec::new(), owners: vec![], weight_arenas: vec![],
                    startup: vec![], allowances: vec![], streams: None, draft: None, encoders, media_cache_bytes: 0,
                    resident_weight_limit: u64::MAX, spark_reply_formats: Default::default(),
                    operation: Operation::Serving,
                    budgets: admission::live_budgets(&vec![(96 << 30, 96 << 30, 96 << 30); ranks],
                        &[64 << 30; 4])?,
                }.prepare()?;
                prepared.recipe.vision_arena = Some(arena.clone());
                let request = production_request(512, Some(512), Onboard::Layers(0),
                    PrefillShape { rows: 128, waves: 1 }, Operation::Serving, u64::MAX, Default::default());
                let contract = prepared.recipe.prepare(&request)?;
                for component in &contract.components {
                    let id = match &component.kind {
                        ComponentKind::Allocation { template, .. } => &template.id,
                        ComponentKind::ResidentWeight(claim) => &claim.id,
                        ComponentKind::AllocationGranularity(tail) => &tail.id,
                        _ => continue,
                    };
                    if let Some(suffix) = id.strip_prefix("v41.encoder.") {
                        let option: usize = suffix.split('.').next().unwrap().parse()?;
                        let clause = &component.activation.clauses[0];
                        assert_eq!(clause.len(), 1);
                        assert_eq!(component.activation, Activation::choice(clause[0].variable, option));
                    }
                }
                let admitted = prepared.admit(request)?;
                let selected = ordered.iter().position(|kind| *kind != EncoderKind::Off).unwrap();
                assert_eq!(admitted.solved.decisions.encoder, Some(selected));
                let handles = admitted.solved.facts.allocations.iter().filter(|owner|
                    owner.group.starts_with("cuBLAS handles:")
                        && owner.lifetime.contains(Phase::Ready, admitted.solved.facts.phase_order))
                    .collect::<Vec<_>>();
                // Spark media is covered by its existing measured overhead (#1568).
                assert_eq!(handles.len(), usize::from(matches!(ordered[selected], EncoderKind::Rtx { .. })));
                assert!(handles.iter().all(|owner| matches!(owner.location.device, Device::Coordinator(_))));
                let mapped = devices.remap_plan_weight_arenas(&admitted.solved)?;
                let roots = mapped.facts.allocations.iter().filter(|owner|
                    owner.id.starts_with("v41.encoder.") && owner.id.ends_with(".weights")).collect::<Vec<_>>();
                let expected_copies = match ordered[selected] {
                    EncoderKind::Off => 0, EncoderKind::Spark { .. } => 2, _ => 1,
                };
                assert_eq!(roots.len(), expected_copies);
                for (copy, root) in roots.iter().enumerate() {
                    assert_eq!(root.id, format!("v41.encoder.{selected}.{copy}.weights"));
                    assert_eq!((root.bytes, root.group.as_str()), (extent, "weight arena"));
                    assert_eq!(root.lifetime, Lifetime::RESIDENT);
                    assert!(root.view.is_none());
                    let claim = mapped.facts.resident_weights.iter().find(|claim| claim.id == root.id).unwrap();
                    assert_eq!(claim.weights.0, payload);
                    let tails = mapped.facts.allocation_granularity.iter().filter(|tail|
                        tail.backings.iter().any(|backing| backing.backing == root.id)).collect::<Vec<_>>();
                    match root.location.device {
                        Device::Coordinator(rank) => {
                            assert_eq!(devices.location(physical[usize::from(rank)])?, root.location);
                            assert_eq!(tails.len(), 1);
                            assert_eq!(tails[0].id, format!("{}.tail", root.id));
                            assert_eq!(tails[0].requests(), [extent]);
                            assert_eq!(tails[0].bytes()?, allocation_granularity_forecast(&[extent])?);
                        }
                        Device::Spark(rank) => {
                            assert_eq!(usize::from(rank), copy);
                            assert_eq!(root.location.domain, Domain::Managed);
                            assert!(tails.is_empty());
                        }
                        _ => panic!("unexpected tower location"),
                    }
                    let scratch = mapped.facts.allocations.iter().find(|owner|
                        owner.id == format!("v41.encoder.{selected}.{copy}.scratch")).unwrap();
                    assert_eq!((scratch.location, scratch.bytes), (root.location, 333));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn graph_reserve_is_one_post_ready_owner_per_card_of_any_size() {
        // Card size does not change a layout/rank's measured graph budget;
        // decode lane count scales the shared device's working-set reserve.
        // Every device has one canonical owner, never a second envelope.
        for ranks in [1, 2] {
            for gpu in 0..ranks {
                for lanes in [1u8, 2] {
                    let owner = admission::graph_allowance(ranks, gpu, lanes, 64, true, cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Off).unwrap();
                    assert_eq!(owner.location, Location::coordinator(gpu as u8));
                    assert_eq!(owner.lifetime, Lifetime { first: Phase::Ready, last: Phase::Growth });
                    assert_eq!(owner.source, format!("graph reserve: v41.graphs.{gpu}"));
                    let measured = cuteafd_loader_placement::placement::graph_reserve::v41_working_set(ranks, gpu, lanes, 64, false).unwrap();
                    assert_eq!(owner.bytes, cuteafd_loader_placement::placement::graph_reserve::resolve_working_set(None, None, None, gpu, measured).unwrap().bytes);
                    assert_eq!(owner.basis, Basis::Calibrated);
                }
                assert!(admission::graph_allowance(ranks, gpu, 2, 64, true, cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Off).unwrap().bytes
                    > admission::graph_allowance(ranks, gpu, 1, 64, true, cuteafd_loader_placement::serving_capacity::decode_graph_buckets::BucketsMode::Off).unwrap().bytes);
            }
        }
    }

    #[test]
    fn ced_ownership_and_tp2_loading_peak_are_preserved() -> anyhow::Result<()> {
        let config = config();
        let costs = vec![cost(2); 40];
        let admitted = admit(&config, 2, Vec::new(), None, costs.clone(), Onboard::Layers(3),
            Some(512), 512, 1, 0, false, 96 << 30)?;
        let placement = &admitted.placement;
        assert_eq!(placement.attention_placement, AttentionPlacement::Layers);
        assert_eq!(placement.onboard_layers, 3);
        for (layer, assignment) in placement.layers.iter().enumerate() {
            assert_eq!(assignment.mode, LayerMode::Whole { gpu: u8::from(layer >= 20), ffn: FfnMode::Owner });
            assert_eq!(assignment.experts, if layer < 3 { ExpertHome::RtxTp2 } else { ExpertHome::Spark });
        }
        let (peak, _) = admission::arena(3, 2, &costs, 0)?;
        assert_eq!(placement.tp2.expect("TP2 range").peak_bytes, peak);
        let plan = LayerExecutionPlan::new(placement, execution_hops(2))?;
        assert_eq!(plan.hops(), &[Hop { at: HopPoint::BeforeLayer(20), from: 0, to: 1,
            kind: HopKind::Boundary, storage: HopStorage::DirectInput, row_bytes: 40976 }]);
        assert_eq!(hop_buffer_bytes(plan.hops(), &plan.spec(), 2), Some(vec![0, 0]));
        assert_eq!(plan.homes()[40], ResidualHome::Owned(1));
        assert!(!placement.items.iter().flatten().any(|item| item.group == "residual hops"));
        let mut wrong_storage = placement.clone();
        wrong_storage.hops[0].storage = HopStorage::ReceiveSlots;
        assert_eq!(LayerExecutionPlan::new(&wrong_storage, execution_hops(2)), Err(LayerPlanError::Hops));
        Ok(())
    }

    #[test]
    fn exact_cache_owners_match_allocator_across_table_caps_and_replicas() -> anyhow::Result<()> {
        use cuteafd_core::memory_layout::Category;
        let config = config();
        for (ranks, replicated) in [(1, false), (2, false), (2, true)] {
            for (slots, turns) in [(1, 0), (16, 20), (17, 20), (32, 20), (64, 80), (3, 128), (64, 128)] {
                let tails = slots + 2 * turns;
                for physical in [tails + slots, 2047, 2048, 2049, 4095, 4096, 4097, 131072] {
                    let logical = physical - tails;
                    let admitted = admit(&config, ranks, Vec::new(), None, vec![cost(ranks); 40],
                        Onboard::Layers(0), Some(logical * 512), logical * 512, slots, turns, replicated, 96 << 30)?;
                    let exact = crate::serving_capacity::deepseek_v41_cache_bytes(
                        &config, ranks, slots, physical, replicated)?;
                    for gpu in 0..ranks {
                        // Tables and planes that grow with the pool carry their rounding; the fixed owner's is its tail.
                        let requests = &crate::serving_capacity::deepseek_v41_cache_requests(ranks, slots, replicated)[gpu];
                        assert_eq!(requests.iter().map(|request| request.count * request.at(physical)).sum::<u64>(), exact[gpu]);
                        assert_eq!(admitted.placement.items[gpu].iter()
                            .filter(|i| i.category == Category::Kv).map(|i| i.bytes).sum::<u64>(),
                            requests.iter().map(|request| request.planned(physical).unwrap()).sum::<u64>(), "ranks={ranks} replicas={replicated} slots={slots} groups={physical} gpu={gpu}");
                    }
                }
            }
        }
        Ok(())
    }

    /// V4.1 never clamps below its compiled context: an automatic pool that
    /// cannot hold the context is a typed shortfall, not a smaller plan.
    #[test]
    fn an_automatic_pool_below_the_context_is_refused_not_clamped() -> anyhow::Result<()> {
        let config = config();
        // Include 100MiB release padding so the remaining 64MiB still tests
        // the context shortfall, rather than exhausting the reserve itself.
        let padding = cuteafd_core::memory_policy::MemoryPolicy::current().release_padding();
        let cards = vec![(96u64 << 30, 96u64 << 30, (64 << 20) + padding); 2];
        let budgets = admission::live_budgets(&cards, &vec![1 << 30; 4])?;
        let input = ProductionInput {
            blas: Vec::new(),
            expert_usage: false,
            config: &config, gpus: 2, context: 262_144, pool: cuteafd_loader_placement::placement::prepare_pool(crate::plan::testing::pool_facts(&[96 << 30; 2], 262_144, None, 512,
                &crate::serving_capacity::deepseek_v41_cache_geometry(&config, 2)?.ranks.iter()
                    .map(|rank| rank.persistent_unit_bytes).collect::<Vec<_>>())).unwrap(),
            prefill: PrefillShape { rows: 128, waves: 1 }, concurrency: 1, retained_turns: 0,
            replicated: false, spark_ranks: 4, onboard_minimum: 0, onboard_counts: None,
            experts: vec![cost(2); 40], workspace: Vec::new(), owners: Vec::new(), weight_arenas: Vec::new(), startup: Vec::new(),
            allowances: Vec::new(), streams: None, draft: None, encoders: Vec::new(), media_cache_bytes: 0,
            resident_weight_limit: u64::MAX, spark_reply_formats: Default::default(),
            operation: Operation::Serving, budgets,
        };
        let request = production_request(262_144, None, Onboard::Layers(0),
            PrefillShape { rows: 128, waves: 1 }, Operation::Serving, u64::MAX, Default::default());
        assert!(matches!(input.prepare()?.admit(request),
            Err(Refusal::FullContextShortfall { context: 262_144, .. })));
        Ok(())
    }

    #[test]
    fn exact_cache_rejects_slots_outside_compiled_request_bank() {
        for slots in [0, cuteafd_core::V41_MAX_REQUESTS as u64 + 1] {
            assert!(crate::serving_capacity::deepseek_v41_cache_bytes(&config(), 1, slots, 2048, false).is_err());
        }
    }

    #[test]
    fn native_manifest_demands_use_exact_retained_variants_and_resident_width() {
        let mut manifest = serde_json::json!({"role":"rtx_tp2", "geometry": {
            "hidden":5120,"intermediate":1152,"kernel_intermediate":1280,"experts":256,"topk":6},
            "variants": ([1,16,64,256,1024,4096].map(|c| serde_json::json!({
                "capacity_rows":c,"core_scratch_nbytes":if c == 16 { 99999 } else { c * 7 }})))});
        let demand = NativeWorkspace::from_manifest(&manifest,"rtx_tp2", 81,5120,1152,256,6).unwrap();
        assert_eq!(demand, NativeWorkspace { scratch_bytes:99999, kernel_intermediate:1280 });
        assert_eq!(demand.lane_requests(81,5120,6,true,false).unwrap().iter().sum::<u64>(),99999+81*5120*(4+26));
        assert_eq!(demand.lane_requests(81,5120,6,true,true).unwrap().iter().sum::<u64>(),99999+81*5120*(12+26));
        assert_eq!(demand.lane_requests(81,5120,6,false,false).unwrap().iter().sum::<u64>(),99999+81*5120*2);
        manifest["variants"][2]["requested_rows"] = 64.into();
        manifest["variants"][2]["capacity_rows"] = 96.into();
        assert_eq!(NativeWorkspace::from_manifest(&manifest,"rtx_tp2",81,5120,1152,256,6).unwrap(), demand);
        manifest["variants"][2]["requested_rows"] = 79.into();
        assert!(NativeWorkspace::from_manifest(&manifest,"rtx_tp2",81,5120,1152,256,6).is_err());
        manifest["variants"][2]["requested_rows"] = 64.into();
        let duplicate = manifest["variants"][2].clone();
        manifest["variants"].as_array_mut().unwrap().push(duplicate);
        assert!(NativeWorkspace::from_manifest(&manifest,"rtx_tp2",81,5120,1152,256,6).is_err());
        assert!(NativeWorkspace::from_manifest(&manifest,"rtx_backbone",256,5120,1152,256,6).is_err());
        assert_eq!(expert_capacities(4096,true).unwrap(), [1,16,64,4096]);
        assert_eq!(expert_capacities(81,false).unwrap(), [1,16,64,256]);
        assert!(expert_capacities(81,true).is_err());
        assert!(expert_capacities(4097,false).is_err());
        assert!(owner_workspace(1,1,u64::MAX).is_err());
        assert!(resident_planes(128,u64::MAX-31,true).is_err());
        assert_eq!(resident_bytes(5120,576,256,true).unwrap(),
            resident_planes(5120,576,true).unwrap().iter().sum::<u64>()*256+256*16);
    }

    #[test]
    fn shared_fp8_capacity_scratch_is_a_sum_not_a_maximum() {
        let variants = [(5120,1152),(1152,5120)].into_iter().flat_map(|(k,n)|
            [1,16,64,256,1024,4096].map(|c| serde_json::json!({"capacity":c,"input_dim":k,
                "output_dim":n,"label":format!("shared_{k}_{n}_m{c}"),"scratch_bytes":c+1}))).collect::<Vec<_>>();
        let manifest = serde_json::json!({"variants":variants});
        assert_eq!(shared_workspace(&manifest,257,188).unwrap(),
            2*(256+256+256+1280)+16+257*((3*1152+5120)*2+5120*4)
                + cuteafd_core::aligned_device::aligned_64k_pad_u64(257 * 1152 * 2));
        let mut bad = manifest.clone();
        bad["variants"].as_array_mut().unwrap().remove(0);
        assert!(shared_workspace(&bad,257,188).is_err());
    }

    #[test]
    fn the_drafter_charges_both_gpus_before_the_pool() -> anyhow::Result<()> {
        let config = config();
        let inventory = DraftInventory { resident: 6 << 30,
            runtime: vec![Demand::new(1, Category::Drafter, "dSpark request lanes", 1 << 30, Basis::Formula)],
            marks: 0, peer_half: 2 << 30, staging: [1 << 30, 1 << 29],
            loading_experts: [4 << 30, 2 << 30], loader_peak: [0; 2], dense: None, expert_arenas: 1 };
        let free = 8 << 30;
        let base = admit(&config, 2, Vec::new(), None, vec![cost(2); 40], Onboard::Layers(4),
            None, 512, 1, 0, false, free)?;
        let with = admit(&config, 2, Vec::new(), Some(inventory), vec![cost(2); 40],
            Onboard::Layers(4), None, 512, 1, 0, false, free)?;
        assert_eq!(cuteafd_loader_plan::placement::draft::home(&with.placement), Some(1));
        assert!(with.placement.pool_tokens < base.placement.pool_tokens,
            "the drafter's bytes come out of the pool, not after it");
        Ok(())
    }

    #[test]
    fn dspark_load_phase_is_experts_plus_staging_or_the_loader_check() {
        let mut d = DraftInventory { staging: [1 << 30, 1 << 29], loading_experts: [6 << 30, 2 << 30],
            peer_half: 2 << 30, ..Default::default() };
        let phase = |d: &DraftInventory| d.load_phase(2).unwrap().iter().map(|p| (p.gpu, p.bytes)).collect::<Vec<_>>();
        assert_eq!(phase(&d), [(1, 7 << 30), (0, (2 << 30) + (1 << 29))]);
        d.loader_peak = [9 << 30, 0];
        assert_eq!(phase(&d), [(1, 9 << 30), (0, (2 << 30) + (1 << 29))]);
        d.peer_half = 0;
        assert_eq!(d.load_phase(1).unwrap()[0].gpu, 0);
    }

    /// Deterministic planner parity proof for #29156: exact non-zero 2 MiB-multiple buffers in
    /// V4.1 EXL3 MAX (`v41-flash-1214-exl3-max.config`) and Official MAX (`v41-flash-1214-max.config`)
    /// drop the `+64 KiB` pad, eliminating 2 MiB CUDA block-boundary spills and recovering planned
    /// KV `pool_tokens` cleanly on fixed synthetic budgets.
    #[test]
    fn v41_exact_2m_alignment_recovers_block_slack_and_pool_tokens() -> anyhow::Result<()> {
        use cuteafd_core::aligned_device::{is_exact_2m_multiple_u64, DEVICE_ALIGN_64K_PAD_U64};
        use cuteafd_loader_placement::{
            formats::trellis_core::{CoreProjection, CoreSplit},
            placement::planner::independent_backing_slack,
            serving_capacity::{Exl3Epilogue, Exl3WorkspaceAlign, Exl3WorkspaceLayout},
        };
        use std::collections::BTreeMap;

        const MIB: u64 = 1 << 20;
        // Build a minimal valid V41_FP8_AOT manifest covering every V4.1 dense geometry.
        let shapes = [
            (5120u64, 1280u64), (1280, 32768), (32768, 8192), (8192, 5120),
            (5120, 2304), (2304, 5120), (5120, 1152), (1152, 5120),
            (5120, 512), (1280, 4096), (6144, 25600), (15360, 5120),
        ];
        let mut variants = Vec::new();
        for (k, n) in shapes {
            let narrow = k == 5120 && matches!(n, 1280 | 512);
            for c in [1u64, 16, 64, 80, 256, 1024, 4096] {
                let single_decode = narrow && matches!(c, 1 | 16 | 80);
                variants.push(serde_json::json!({
                    "capacity": c, "input_dim": k, "output_dim": n,
                    "label": format!("v41_{k}_{n}_m{c}"), "scratch_bytes": c + 1,
                    "expected_m": if single_decode || (!narrow && c <= 80) { 16 } else { c },
                    "split_k_slices": if single_decode { 4 } else { 1 },
                    "all_rows": single_decode || (!narrow && c <= 80),
                    "decode_only": false,
                }));
                if narrow && matches!(c, 64 | 256) {
                    variants.push(serde_json::json!({
                        "capacity": c, "input_dim": k, "output_dim": n,
                        "label": format!("v41_{k}_{n}_m{c}_decode"), "scratch_bytes": c + 257,
                        "expected_m": 16, "split_k_slices": 4, "all_rows": true,
                        "decode_only": true,
                    }));
                }
            }
        }
        let fp8_manifest = serde_json::json!({"variants": variants});

        let exl3_core = owners::tests::exl3_core();
        let native_programs = owners::NativePrograms::new(&fp8_manifest, 188)?;
        let exl3_programs = owners::NativePrograms::new(&fp8_manifest, 188)?.with_core(&exl3_core, true, 64)?;

        let physical_bytes_per_gpu = |demands: &[Demand]| -> anyhow::Result<[u64; 2]> {
            let mut totals = [0u64; 2];
            for rank in 0..2 {
                let mut total = 0u64;
                for d in demands.iter().filter(|d| usize::from(d.gpu) == rank) {
                    total += d.bytes + independent_backing_slack(d.requests.iter().copied())?;
                }
                totals[rank] = total;
            }
            Ok(totals)
        };
        let pad_exact_2m = |demands: &[Demand], targets: &[(&str, &[u64])]| -> Vec<Demand> {
            demands.iter().map(|d| {
                let Some((_, sizes)) = targets.iter().find(|(g, _)| *g == d.group) else {
                    return d.clone();
                };
                let mut remaining: Vec<u64> = sizes.to_vec();
                let mut requests = d.requests.clone();
                for req in &mut requests {
                    if let Some(pos) = remaining.iter().position(|&s| s == *req) {
                        assert!(is_exact_2m_multiple_u64(*req), "expected 2 MiB multiple in {}", d.group);
                        *req += DEVICE_ALIGN_64K_PAD_U64;
                        remaining.swap_remove(pos);
                    }
                }
                assert!(remaining.is_empty(), "missing exact-2MiB requests {remaining:?} in {}", d.group);
                Demand::listed(d.gpu, d.category, d.group.clone(), requests, d.basis)
            }).collect()
        };

        let config = config();

        // 1) EXL3 MAX (`v41-flash-1214-exl3-max.config`): 2x RTX, decode=64, lanes=2, reserve=2048, unit=2048, slots=1.
        let exl3_ws_manifest = |rows: u64| serde_json::json!({
            "capacity": rows, "hidden": 5120, "trellis_lut": {"bytes": 32},
            "buffers": {
                "rotation_gate": {"bytes": rows * 10240, "allocation": "rotation_gate", "dtype": "torch.float16", "zero_on_create": false},
                "fc1_scratch": {"bytes": rows * 4096, "allocation": "fc1_scratch", "dtype": "torch.float32", "zero_on_create": false},
                "fc2_scratch": {"bytes": rows * 2048, "allocation": "fc2_scratch", "dtype": "torch.float32", "zero_on_create": false},
                "fc1": {"bytes": rows * 8192, "allocation": "fc1", "dtype": "torch.float16", "zero_on_create": false},
                "activated": {"bytes": rows * 4096, "allocation": "activated", "dtype": "torch.float16", "zero_on_create": false},
                "packed_route_indices": {"bytes": rows * 24, "allocation": "packed_route_indices", "dtype": "torch.int32", "zero_on_create": false},
                "workspace": {"bytes": 64, "allocation": "workspace", "dtype": "torch.int32", "zero_on_create": true}
            }
        });
        let exl3_ws_manifests = [exl3_ws_manifest(1), exl3_ws_manifest(64), exl3_ws_manifest(2048)];
        let exl3_ws_requests: Vec<u64> = Exl3WorkspaceLayout::from_manifests_with_align(
            &exl3_ws_manifests, true, Exl3Epilogue::Sum, Exl3WorkspaceAlign::Align64K,
        )?.owners.into_iter().map(|o| o.bytes).collect();

        let mut exl3_recovered = exl3_programs.target(64, 2, 2048, 2048, 2, 1, 64, resident::Fp8Head::Packed, false)?;
        exl3_recovered.extend(exl3_programs.dspark_over(&[], 2048, 64, 64, 2, 5, 2, resident::Fp8Head::Packed)?
            .into_iter().filter(|d| d.group == "dSpark main context"));
        for rank in 0..2u8 {
            let mut routed = exl3_ws_requests.clone();
            routed.push(cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(2048 * 10240)?);
            routed.push(cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(2048 * 5280)?);
            exl3_recovered.push(Demand::listed(rank, Category::Workspace, "exl3 routed workspace", routed, Basis::Formula));
        }
        // Every exact-2-MiB buffer that `1c90bb9530` unconditionally padded by +64 KiB:
        // - lane {0,1} backbone: 64*65536 = 4 MiB (x1 each)
        // - prefill slots lane: 2048*10240 (20 MiB), 2048*65536 (128 MiB), 2048*16384 (32 MiB)
        // - prefill slots index: 2048*10240 (20 MiB)
        // - dSpark main context (gpu1): 2048*10240 (20 MiB)
        // - exl3 routed workspace: 5 shared (20/8/4/16/8 MiB) + m2048 wire (20 MiB) + PeerInputs values (20 MiB) = 7
        let exl3_padded = pad_exact_2m(&exl3_recovered, &[
            ("lane 0 backbone", &[64 * 65536]),
            ("lane 1 backbone", &[64 * 65536]),
            ("prefill slots lane", &[2048 * 10240, 2048 * 65536, 2048 * 16384]),
            ("prefill slots index", &[2048 * 10240]),
            ("dSpark main context", &[2048 * 10240]),
            ("exl3 routed workspace", &[
                2048 * 10240, 2048 * 4096, 2048 * 2048, 2048 * 8192, 2048 * 4096,
                2048 * 10240, 2048 * 10240,
            ]),
        ]);
        let exl3_phys_rec = physical_bytes_per_gpu(&exl3_recovered)?;
        let exl3_phys_pad = physical_bytes_per_gpu(&exl3_padded)?;
        assert_eq!(exl3_phys_pad[0] - exl3_phys_rec[0], 13 * 2 * MIB, "EXL3 MAX gpu0 recovers 26 MiB");
        assert_eq!(exl3_phys_pad[1] - exl3_phys_rec[1], 14 * 2 * MIB, "EXL3 MAX gpu1 recovers 28 MiB");

        let to_owners = |demands: &[Demand]| demands.iter().map(admission::Owner::from_demand).collect::<Vec<_>>();
        let exl3_free = exl3_phys_rec[0].max(exl3_phys_rec[1]) + (6 << 30);
        let exl3_admit_rec = admit(&config, 2, to_owners(&exl3_recovered), None, vec![cost(2); 40],
            Onboard::Layers(0), None, 262_144, 64, 0, false, exl3_free)?;
        let exl3_admit_pad = admit(&config, 2, to_owners(&exl3_padded), None, vec![cost(2); 40],
            Onboard::Layers(0), None, 262_144, 64, 0, false, exl3_free)?;
        assert!(
            exl3_admit_rec.placement.pool_tokens > exl3_admit_pad.placement.pool_tokens,
            "EXL3 MAX pool_tokens must recover: {} vs {}",
            exl3_admit_rec.placement.pool_tokens, exl3_admit_pad.placement.pool_tokens
        );

        // 2) Official MAX (`v41-flash-1214-max.config`): 2x RTX, decode=64, lanes=2, reserve=8256, unit=2752, slots=3.
        let official_recovered = native_programs.target(64, 2, 8256, 2752, 2, 3, 64, resident::Fp8Head::Packed, false)?;
        let official_padded = pad_exact_2m(&official_recovered, &[
            ("lane 0 backbone", &[64 * 65536]),
            ("lane 1 backbone", &[64 * 65536]),
            ("prefill slots lane", &[8256 * 65536]),
        ]);
        let off_phys_rec = physical_bytes_per_gpu(&official_recovered)?;
        let off_phys_pad = physical_bytes_per_gpu(&official_padded)?;
        assert_eq!(off_phys_pad[0] - off_phys_rec[0], 3 * 2 * MIB, "Official MAX gpu0 recovers 6 MiB");
        assert_eq!(off_phys_pad[1] - off_phys_rec[1], 3 * 2 * MIB, "Official MAX gpu1 recovers 6 MiB");

        let off_probe_free = off_phys_rec[0].max(off_phys_rec[1]) + (6 << 30);
        let off_probe = admit(&config, 2, to_owners(&official_recovered), None, vec![cost(2); 40],
            Onboard::Layers(0), None, 262_144, 64, 0, false, off_probe_free)?;
        let min_rtx_slack = off_probe.solved.phases.iter()
            .filter(|p| p.budget.starts_with("rtx"))
            .map(|p| p.available.saturating_sub(p.owned + p.opaque))
            .min()
            .expect("rtx phases");
        // Set the synthetic card budget tightly on the recovered pool's exact boundary so +6 MiB of
        // spurious 2 MiB block spills forces a KV step drop.
        let off_tight_free = off_probe_free - min_rtx_slack;
        let off_admit_rec = admit(&config, 2, to_owners(&official_recovered), None, vec![cost(2); 40],
            Onboard::Layers(0), None, 262_144, 64, 0, false, off_tight_free)?;
        let off_admit_pad = admit(&config, 2, to_owners(&official_padded), None, vec![cost(2); 40],
            Onboard::Layers(0), None, 262_144, 64, 0, false, off_tight_free)?;
        assert_eq!(off_admit_rec.placement.pool_tokens, off_probe.placement.pool_tokens);
        assert!(
            off_admit_rec.placement.pool_tokens > off_admit_pad.placement.pool_tokens,
            "Official MAX pool_tokens must recover: {} vs {}",
            off_admit_rec.placement.pool_tokens, off_admit_pad.placement.pool_tokens
        );
        Ok(())
    }
}
