//! Allocation-owner geometry for the default native V4.1 executor.
//! Projection scratch is read from the same AOT manifest as the linked native
//! library. Lanes own separate arenas; immutable weights and cache banks do not.
use anyhow::{ensure, Context, Result};
use cuteafd_core::memory_layout::{Basis, Category, ItemLifetime};
use serde_json::Value;
use cuteafd_loader_placement::{placement::Demand, placement::ProgramSet};
use super::resident::Fp8Head;
use crate::serving_capacity::v41_routes::{self, DecodePrograms, Matrix, Rows, Step};
use cuteafd_loader_placement::formats::trellis_core::{CoreWeightLayout, ProjectionScratchLayout};

/// One input kernel can own the arrival counters of a wider projection in
/// another family. Read its full extent from this build, never infer it from N.
/// A wave can rebind to another codebook, so retain the maximum per shape.
#[derive(Clone, Default)]
pub struct FitqDecode {
    pub(super) modes: cuteafd_loader_placement::plan::fitq_decode::Decode,
    prefill: std::collections::BTreeMap<[usize; 2], usize>,
    scratch: std::collections::BTreeMap<[usize; 2], usize>,
}

impl FitqDecode {
    pub fn routed_only(modes: cuteafd_loader_placement::plan::fitq_decode::Decode) -> Self {
        Self { modes, ..Self::default() }
    }

    pub fn resolve(catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        request: cuteafd_loader_placement::plan::fitq_decode::Request, package: &Value,
        layout: &super::weight_layout::TargetLayout, rows: usize) -> Result<Self> {
        use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
        use cuteafd_loader_placement::plan::fitq_decode::Policy;
        let mut plan = Self::default();
        request.check_checkpoint(catalog.snapshot(), "deepseek_v41", catalog.trellis_codebook())?;
        let manifest = catalog.selected_view().and_then(|view| view.fitq2()).context("missing V4.1 FITQ activation policy")?;
        let decode = request.v41_fitq2();
        cuteafd_loader_placement::plan::fitq_decode::Request::from(decode).for_a8_block(manifest.a8)?;
        decode.check_dense_rows(rows)?;
        decode.check_routed_rows(rows)?;
        plan.modes = decode;
        if decode.core == Policy::Exact { return Ok(plan); }
        let mut missing = Vec::new();
        for weight in layout.fitq2_core(catalog.exl3_core(), None)? {
            if weight.stem == "head" { continue; }
            let [n, k] = weight.shape;
            let side = if weight.side == TrellisSide::Input { 2 } else { 1 };
            let book = weight.codebook.native_name(weight.bits);
            let bundle = cuteafd_ffi::dense_trellis::validate_package_a8_decode_striped(
                package, k, n, side, weight.width(), book, rows.min(v41_routes::DECODE_ROWS),
            ).map_err(anyhow::Error::from).and_then(|pair| pair.context("row policy names no INT8 pair"));
            let bundle = match bundle {
                Ok(bundle) => bundle,
                Err(error) => {
                    missing.push(format!("{} {k}x{n} side {side} {book} ({error:#})", weight.stem));
                    continue;
                }
            };
            let bytes = plan.scratch.entry(weight.shape).or_default();
            *bytes = (*bytes).max(bundle.scratch);
        }
        ensure!(missing.is_empty(), "missing or invalid V4.1 FITQ INT8 decode programs: {}. Set EXL3_DECODE=exact for 16-bit decode",
            missing.join("; "));
        ensure!(!plan.scratch.is_empty(), "missing V4.1 FITQ dense decode matrices");
        Ok(plan)
    }

    /// Validate the active TP geometry before measuring loaded module residency.
    pub fn with_prefill(mut self, precision: v41_routes::Precision, package: &Value,
        layout: &super::weight_layout::TargetLayout, catalog: &cuteafd_loader_placement::OfficialV41Catalog,
        rows: usize) -> Result<Self> {
        self.prefill.clear();
        if precision == v41_routes::Precision::A16 { return Ok(self); }
        let mut missing = Vec::new();
        for weight in layout.fitq2_core(catalog.exl3_core(), None)? {
            if weight.stem == "head" { continue; }
            let [n, k] = weight.shape;
            let side = if weight.side == cuteafd_loader_io::formats::dense_trellis::TrellisSide::Input { 2 } else { 1 };
            let book = weight.codebook.native_name(weight.bits);
            let bundle = cuteafd_ffi::dense_trellis::validate_package_a8(
                package, k, n, side, weight.width(), book, rows,
            ).map_err(anyhow::Error::from).and_then(|entry| entry.context("row policy names no INT8 program"));
            let bundle = match bundle {
                Ok(bundle) => bundle,
                Err(error) => {
                    missing.push(format!("{} {k}x{n} side {side} {book} ({error:#})", weight.stem));
                    continue;
                }
            };
            let bytes = self.prefill.entry(weight.shape).or_default();
            *bytes = (*bytes).max(bundle.scratch);
        }
        ensure!(missing.is_empty(), "missing or invalid V4.1 FITQ INT8 prefill programs: {}. Set EXL3_PREFILL=exact for 16-bit prefill",
            missing.join("; "));
        ensure!(!self.prefill.is_empty(), "missing V4.1 FITQ dense prefill matrices");
        Ok(self)
    }

    pub fn prefill_workspace(&self, layout: &CoreWeightLayout) -> Result<Option<usize>> {
        if self.prefill.is_empty() || layout.stem == "head" { return Ok(None); }
        self.prefill.get(&layout.shape).copied().map(Some)
            .with_context(|| format!("{}: unpriced V4.1 FITQ INT8 prefill shape {:?}", layout.stem, layout.shape))
    }

    pub fn workspace(&self, layout: &CoreWeightLayout) -> Result<Option<usize>> {
        if self.scratch.is_empty() || layout.stem == "head" { return Ok(None); }
        self.scratch.get(&layout.shape).copied().map(Some)
            .with_context(|| format!("{}: unpriced V4.1 FITQ INT8 decode shape {:?}", layout.stem, layout.shape))
    }

    /// Merged FITQ 2.0 dense projection scratch layout shared by `owners.rs` admission and
    /// `v41_core_matrix.rs` runtime allocation so `plan == runtime` holds to the exact byte.
    pub fn merged_scratch(&self,
        layouts: &[&CoreWeightLayout],
        rows: usize,
        step: Step,
    ) -> Result<ProjectionScratchLayout> {
        ensure!(!layouts.is_empty(), "FITQ 2.0 dense scratch requires at least one layout");
        let effective_rows = if step == Step::Decode {
            rows.min(v41_routes::DECODE_ROWS)
        } else {
            rows
        };
        let mut merged: Option<ProjectionScratchLayout> = None;
        for layout in layouts {
            ensure!(
                layout.codebook.is_fitq(),
                "{}: expected FITQ 2.0 codebook, got {}",
                layout.stem,
                layout.codebook.marker()
            );
            let [n, k] = layout.shape;
            let workspace = if step == Step::Decode { self.workspace(layout)? } else { None };
            let prefill = if step == Step::Prefill { self.prefill_workspace(layout)? } else { None };
            let part = if let Some(bytes) = prefill {
                ProjectionScratchLayout::for_a8_prefill_exact_decode(k, n,
                    rows.min(v41_routes::DECODE_ROWS), rows, true,
                    layout.codebook.native_name(layout.bits), layout.width(), bytes)?
            } else if let Some(bytes) = workspace {
                ProjectionScratchLayout::for_a8_decode(effective_rows, n, bytes)?
            } else {
                ProjectionScratchLayout::for_exact_core(k, n, effective_rows, true,
                    layout.codebook.native_name(layout.bits), layout.width())?
            };
            match &mut merged {
                Some(acc) => acc.merge(&part)?,
                None => merged = Some(part),
            }
        }
        merged.context("missing FITQ 2.0 merged scratch layout")
    }

    /// Exact device allocation request list for one FITQ 2.0 dense owner (`ProjectionScratch`
    /// 64 KiB-aligned packed backing, plus the three `wo_a` staging buffers when the owner runs
    /// grouped `wo_a` slices).
    pub fn owner_requests(&self,
        layouts: &[&CoreWeightLayout],
        rows: usize,
        step: Step,
    ) -> Result<Vec<u64>> {
        let effective_rows = if step == Step::Decode {
            rows.min(v41_routes::DECODE_ROWS)
        } else {
            rows
        };
        let merged = self.merged_scratch(layouts, rows, step)?;
        let mut requests = vec![u64::try_from(merged.packed_aligned_64k_bytes()?)?];
        if layouts.iter().any(|layout| layout.stem.contains(".slice.")) {
            requests.extend([
                (effective_rows as u64).checked_mul(65536).context("FITQ 2.0 wo_a inv_rope overflow")?,
                (effective_rows as u64).checked_mul(8192).context("FITQ 2.0 wo_a slice_in overflow")?,
                (effective_rows as u64).checked_mul(2048).context("FITQ 2.0 wo_a slice_out overflow")?,
            ]);
        }
        Ok(requests)
    }
}

/// Refuse a `PROGRAMS.json` package that lacks any of the six native `#1405` `fq6` vision AOT
/// programs (`fitq2_fq6_vision_k{K}_n{N}_r128_a8_{bias|nobias}`) required when V4.1 FITQ 2.0
/// vision is enabled, or whose manifest metadata violates the runtime `Fitq2Fq6VisionProgram`
/// contract (`abi_version == 1`, `geometry.max_rows == capacity_rows >= min_rows`, exact geometry
/// match, and unique non-ambiguous selection). One error names every failing geometry.
pub fn require_fitq2_vision_programs(package: &Value, capacity: usize) -> Result<()> {
    use cuteafd_ffi::fitq2_vision::{geometry_matches_value, program_name, Fitq2Fq6VisionSpec};
    ensure!(capacity > 0, "V4.1 FITQ 2.0 vision capacity must be positive");
    let entries = package["programs"]
        .as_array()
        .context("PROGRAMS.json is missing its programs array")?;
    let aligner_rows = capacity.div_ceil(9);
    let mut errors = Vec::new();
    let entry_valid = |entry: &Value, want: Fitq2Fq6VisionSpec| -> bool {
        let g = &entry["geometry"];
        let geom_ok = geometry_matches_value(g, want);
        let abi_ok = g["abi_version"].as_u64() == Some(1);
        let cap_ok = entry["capacity_rows"]
            .as_u64()
            .is_some_and(|cap| cap >= want.min_rows as u64 && g["max_rows"].as_u64() == Some(cap));
        geom_ok && abi_ok && cap_ok
    };
    for &(k, n, aligner, has_bias) in &super::resident::V41_VISION_FQ6_GEOMETRIES {
        let min_rows = if aligner { aligner_rows } else { capacity };
        let want = Fitq2Fq6VisionSpec {
            k,
            n,
            rot_in: 128,
            min_rows,
            precision: "a8",
            has_bias,
        };
        let canonical = program_name(want);
        let canonical_entries: Vec<&Value> = entries
            .iter()
            .filter(|entry| entry["name"].as_str() == Some(canonical.as_str()))
            .collect();
        match canonical_entries.as_slice() {
            [only] => {
                if !entry_valid(only, want) {
                    errors.push(format!(
                        "{canonical} failed geometry/ABI/capacity validation \
                         (expected abi_version=1, K={k}, N={n}, rot_in=128, precision=a8, \
                         has_bias={has_bias}, capacity_rows==max_rows>={min_rows})"
                    ));
                }
            }
            many if !many.is_empty() => {
                errors.push(format!("duplicate canonical vision program {canonical} ({} entries)", many.len()));
            }
            _ => {
                let geom_matches: Vec<&Value> = entries
                    .iter()
                    .filter(|entry| geometry_matches_value(&entry["geometry"], want))
                    .collect();
                match geom_matches.as_slice() {
                    [] => errors.push(format!(
                        "{canonical} (K={k}, N={n}, rot_in=128, precision=a8, has_bias={has_bias}, min_rows={min_rows})"
                    )),
                    [only] => {
                        if !entry_valid(only, want) {
                            let found_name = only["name"].as_str().unwrap_or("<unnamed>");
                            errors.push(format!(
                                "{found_name} (for {canonical}) failed ABI/capacity validation \
                                 (expected abi_version=1 and capacity_rows==max_rows>={min_rows})"
                            ));
                        }
                    }
                    many => {
                        let names: Vec<&str> = many
                            .iter()
                            .map(|e| e["name"].as_str().unwrap_or("<unnamed>"))
                            .collect();
                        errors.push(format!(
                            "ambiguous vision programs for {canonical} (K={k}, N={n}, has_bias={has_bias}): {names:?}"
                        ));
                    }
                }
            }
        }
    }
    if !errors.is_empty() {
        anyhow::bail!(
            "the PROGRAMS.json package failed native #1405 FITQ 2.0 fq6 vision gate: {}",
            errors.join(", ")
        );
    }
    Ok(())
}

const BLAS: u64 = 4 << 20;
const VOCAB: u64 = 129280;

/// Sealed WIP artifacts sit beside the library; installed images keep their
/// manifests in share/, including when the library is a host-ISA variant.
pub fn native_manifest(library: &std::path::Path, name: &str) -> Result<Value> {
    let path = native_manifest_path(library, name)?;
    serde_json::from_slice(&std::fs::read(&path)
        .with_context(|| format!("reading V4.1 native manifest {}", path.display()))?)
        .with_context(|| format!("parsing V4.1 native manifest {}", path.display()))
}

/// Where [`native_manifest`] finds `name`.
pub fn native_manifest_path(library: &std::path::Path, name: &str) -> Result<std::path::PathBuf> {
    let directory = library.parent().context("V4.1 native library has no parent")?;
    let candidates = [Some(directory.join(name)),
        directory.parent().map(|root| root.join("share").join(name)),
        directory.parent().and_then(std::path::Path::parent)
            .map(|root| root.join("share").join(name))];
    candidates.into_iter().flatten().find(|path| path.is_file())
        .with_context(|| format!("missing V4.1 native manifest {name} beside the library or in its image share directory"))
}

const COMPRESSOR_WORKSPACE: u64 = 4 << 20;

/// One retained encoder-suffix row: the layer-19 residual (40960 B) and its
/// pre-norm scales (16 B). The runtime's `EncoderSuffix` sizes rows with it.
pub const ENCODER_SUFFIX_ROW_BYTES: u64 = 40960 + 16;
/// Rows of one prompt's retained suffix: the decoder replay's final window.
pub const ENCODER_SUFFIX_ROWS: u64 = 128;
/// The packed arena's rows, bounded by the resolved boot request count.
pub fn packed_suffix_rows(unit: u64, concurrency: u64) -> u64 {
    unit.min(concurrency * ENCODER_SUFFIX_ROWS)
}
/// The prefill slots' encoder suffix storage: the packed arena plus one
/// prompt suffix per request slot (`concurrency`), every one allocated at
/// startup. Prompts mid-encoder (several interleave under the decode share)
/// each hold one; a request slot holds at most one prompt.
pub fn encoder_suffix_bytes(unit: u64, concurrency: u64) -> u64 {
    encoder_suffix_requests(unit, concurrency).into_iter().sum()
}
/// [`encoder_suffix_bytes`] as the residual and scale buffers of the packed arena and of every prompt.
fn encoder_suffix_requests(unit: u64, concurrency: u64) -> Vec<u64> {
    std::iter::once(packed_suffix_rows(unit, concurrency)).chain((0..concurrency).map(|_| ENCODER_SUFFIX_ROWS))
        .flat_map(|rows| [rows * 40960, rows * 16]).collect()
}

/// Row strides of the target embedding's buffers, and of one Engram upload region.
const EMBEDDING: [u64; 5] = [4, 40960, 16, 10240, 4];
/// `(inputs, outputs)` of a whole shared expert: w1 and w3, then w2.
const SHARED_FFN: [(u64, u64); 2] = [(5120, 2304), (2304, 5120)];

const ENGRAM_ROWS: [u64; 4] = [24 * 256, 24 * 8, 24 * 512, 1];
const _: () = assert!(ENGRAM_ROWS[0] + ENGRAM_ROWS[1] + ENGRAM_ROWS[2] + ENGRAM_ROWS[3]
    == cuteafd_loader_placement::ENGRAM_DEVICE_ROW_BYTES as u64);

/// Rows of a decode lane's private owners: the compiled cover of the widest
/// decode/verify step (`V41_VERIFY_ROWS`).
pub const DECODE_LANE_ROWS: u64 = cuteafd_core::V41_VERIFY_ROWS as u64;
const _: () = assert!(cuteafd_core::V41_VERIFY_ROWS as u64 == DECODE_LANE_ROWS);

/// The attention GPU of `layer` on two RTX (the encoder/decoder map: layers
/// 0..20 on GPU0, 20..40 on GPU1).
fn v41_attention_gpu(layer: usize) -> usize { usize::from(layer >= 20) }

/// `rows` of each plane in `strides`, every plane its own allocation.
fn planes(rows: u64, strides: &[u64]) -> impl Iterator<Item = u64> + '_ { strides.iter().map(move |stride| rows * stride) }

/// Full-head sparse attention storage (64 heads) for units of `unit` rows,
/// with batched decode split scratch sized to `unit.min(decode_rows)`.
pub fn sparse64(unit: u64, decode_rows: u64) -> Vec<u64> {
    sparse_planes(unit, decode_rows, 64)
}

fn sparse_planes(unit: u64, decode_rows: u64, heads: u64) -> Vec<u64> {
    planes(unit, &[heads * 1024, heads * 1024, 8, 80])
        .chain(planes(unit.min(decode_rows), &[10 * heads * 514 * 4, 120])).collect()
}

/// Source index selection (`IndexSelectionWave::sizes`): every buffer holds `unit` rows, the selected ids and
/// candidate blocks `reserve` rows.
fn index_selection(reserve: u64, unit: u64) -> Vec<u64> {
    const WIDTH: u64 = 16384;
    const BLOCKS: u64 = WIDTH / 8;
    let topk = |candidates: u64, k: u64| candidates.div_ceil(2 * k) * k * 8 * 2;
    planes(unit, &[48, 8, 8, WIDTH * 8, WIDTH * 4, BLOCKS * 4, BLOCKS * 8, 4096, topk(WIDTH, 512), 16384,
        topk(BLOCKS, 2048)]).chain(planes(reserve, &[2048, 8192])).collect()
}

/// Source and follower index-selection owners. Selected IDs survive later
/// attention hooks in both owners; only source candidate blocks span the reserve.
/// Shared with the runtime so admission and allocation use one retention formula.
pub fn index_selection_storage_bytes(reserve: u64, unit: u64) -> Result<[u64; 2]> {
    ensure!((1..=4096).contains(&unit) && unit <= reserve && reserve <= 8256,
        "invalid V4.1 index selection geometry");
    Ok([index_selection(reserve, unit).into_iter().sum(), index_follower(reserve, unit).into_iter().sum()])
}
fn index_follower(reserve: u64, unit: u64) -> [u64; 2] { [reserve * 2048, unit * 8192] }

/// Single-RTX cache execution retains a per-layer descriptor/destination table.
/// Placed two-RTX producers use their own publication storage instead.
pub fn window_batch_bytes(rows: u64) -> Result<u64> {
    ensure!((1..=4096).contains(&rows), "invalid V4.1 window batch rows");
    Ok(40 * (64 + rows * 8 + cuteafd_core::V41_MAX_REQUESTS as u64 * 16))
}

/// Coordinator-owned Spark wave planes: each rank's intake and the wave's reduce output.
/// Pinned intake belongs to its own domain.
pub fn transport_bytes(rows: u64, ranks: usize) -> Result<u64> { Ok(transport_requests(rows, ranks)?.into_iter().sum()) }
fn transport_requests(rows: u64, ranks: usize) -> Result<Vec<u64>> {
    ensure!((1..=4096).contains(&rows) && (1..=cuteafd_core::MAX_SPARK_WORLD).contains(&ranks),
        "invalid V4.1 transport geometry");
    let mut requests = cuteafd_loader_placement::serving_capacity::spark_intake_requests(1, ranks as u64, rows, 5120);
    requests.push(rows * 5120 * 2);
    Ok(requests)
}

/// Every Spark transport (PLAN "Prefill contract"): each of the `lanes`
/// decode lanes' links at the decode width ([`transport_bytes`] of
/// `decode_rows`), each of the `slots` prefill slots' reduce output at the
/// unit `rows` (slot 0's FFN owner also holds the link), and the one prefill
/// link's intake: every rank's partial-sum plane over its `slots` return slots.
/// Without Sparks (`ranks` 0) nothing is linked and only the waves' outputs remain.
pub fn transports(decode_rows: u64, lanes: u64, rows: u64, ranks: usize, slots: usize,
    format: cuteafd_core::SparkReplyFormat) -> Result<Vec<u64>> {
    ensure!((1..=4).contains(&slots), "invalid V4.1 prefill slots");
    ensure!((1..=2).contains(&lanes), "invalid V4.1 decode lanes");
    ensure!((1..=4096).contains(&decode_rows) && (1..=4096).contains(&rows), "invalid V4.1 transport rows");
    let mut requests = vec![rows * 5120 * 2; slots];
    for _ in 0..lanes {
        if ranks == 0 { requests.push(decode_rows * 5120 * 2); }
        else { requests.extend(transport_requests(decode_rows, ranks)?); }
    }
    requests.extend(cuteafd_loader_placement::serving_capacity::prefill_return_requests_with_format(
        slots as u64, rows, ranks as u64, 5120, format)?);
    Ok(requests)
}

/// Single-RTX vocabulary packing peak above the pre-weight sample. The whole
/// target arena (final head copy included) is allocated before any payload, so
/// the peak is its extent B plus the head conversion's transient source, the
/// same bound `TargetArenas::new` checks before allocating. Every lane and slot
/// owner, transport, draft, vision and mark allocates after it.
pub fn vocabulary_load_phase(arena: &cuteafd_loader_placement::serving_capacity::WeightArenaLayout,
    head: super::resident::Fp8Head) -> Result<Demand> {
    let transient = super::weight_layout::TargetLayout::vocabulary_transient_bytes(head, 1)? as u64;
    let bytes = (arena.bytes() as u64).checked_add(transient).context("V4.1 vocabulary phase overflow")?;
    Ok(Demand::new(0, Category::Staging, "vocabulary packing", bytes, Basis::Formula))
}

/// BF16 sources coexist with all push destinations and workspaces until the
/// group commits. Charge them during Load, never as retained target weights.
pub fn packed_head_load_owners(layouts: &[cuteafd_loader_placement::serving_capacity::WeightArenaLayout])
    -> Result<Vec<super::admission::Owner>> {
    use cuteafd_loader_placement::{placement::planner::Lifetime, placement::planner::Phase};
    if !layouts.iter().any(|layout| layout.view("head.packed12").is_some()) { return Ok(Vec::new()); }
    let heads = layouts.iter().filter(|layout| layout.view("head.packed12").is_some()).collect::<Vec<_>>();
    let bytes = super::weight_layout::TargetLayout::vocabulary_transient_bytes(Fp8Head::Packed, heads.len())? as u64;
    Ok(heads.iter().enumerate()
        .map(|(rank, _)| super::admission::Owner::charged(rank as u8, Category::Staging,
            "vocabulary BF16 push source", bytes).split(1)
            .with_lifetime(Lifetime { first: Phase::Load, last: Phase::Load })).collect())
}

/// Retained device target weights as one demand per arena (extent B, resident
/// B), replacing the per-tensor `resident_headers` device items. Load phases,
/// the pre-draft sample and admission all see the arena exactly where the
/// payload used to be; `ProductionInput::weight_arenas` carries the layouts.
pub fn target_arena_demands(layout: &super::weight_layout::TargetLayout) -> Vec<Demand> {
    layout.ranks.iter().enumerate().map(|(rank, arena)| arena_demand(rank as u8, arena)).collect()
}

/// One arena's placeholder demand (extent B, resident B): every load phase and
/// sum sees it where the payload was. `ProductionInput` binds it by arena ID to
/// its layout and charges the shared root, logical claim and tail.
pub fn arena_demand(gpu: u8, arena: &cuteafd_loader_placement::serving_capacity::WeightArenaLayout) -> Demand {
    Demand::new(gpu, Category::Weights, format!("{WEIGHT_ARENA_PREFIX}{}", arena.id()),
        arena.bytes() as u64, Basis::Exact)
        .with_resident_weights(cuteafd_loader_placement::placement::ResidentWeights(arena.bytes() as u64))
}

/// Arena demands are named `weight arena:<layout id>`.
pub const WEIGHT_ARENA_PREFIX: &str = "weight arena:";

/// The device weight items the arenas replace: everything `resident_headers`
/// places on a coordinator GPU (a host-placed embedding stays a host owner).
pub fn is_arena_weight(item: &cuteafd_core::memory_layout::Item) -> bool {
    matches!(item.category, Category::Weights | Category::Embedding | Category::Tables)
}

/// Serving lanes allocated after the dual-RTX draft loader drains. Setup is
/// admission slack, not an allocation live at ready; transports are resident.
pub fn deferred_owners(ranks: usize, transport: Vec<u64>) -> Result<Vec<Demand>> {
    ensure!(matches!(ranks, 1 | 2), "invalid V4.1 coordinator ranks");
    let mut demands = Vec::new();
    if !transport.is_empty() {
        demands.push(Demand::listed((ranks - 1) as u8, Category::Transport,
            "target/prefill transports", transport, Basis::Formula));
    }
    if ranks == 2 {
        for gpu in 0..2 {
            demands.push(Demand::new(gpu, Category::Reserved, "expert setup headroom",
                64 << 20, Basis::Formula).with_lifetime(ItemLifetime::PostReadyReserve));
        }
    }
    Ok(demands)
}

/// Shared pre-weight admission inventory. Only `before_draft` coexists with the
/// transient draft load: one RTX has transports but no snapshots/vision yet;
/// two RTX have snapshots/vision but no transports or setup allocation yet.
pub struct TargetOwners {
    pub fixed: Vec<Demand>,
    before_draft: Vec<Demand>,
    ranks: usize,
}

impl TargetOwners {
    pub fn new(weights: Vec<Demand>, target: Vec<Demand>, ranks: usize,
        transport: Vec<u64>, snapshot_slots: u64) -> Result<Self> {
        ensure!(matches!(ranks, 1 | 2), "invalid V4.1 coordinator ranks");
        let mut fixed = weights;
        fixed.extend(target);
        ensure!(fixed.iter().all(|d| usize::from(d.gpu) < ranks
            && d.lifetime == ItemLifetime::ReadyResident), "invalid V4.1 target owners");
        let mut before_draft = fixed.clone();
        let deferred = deferred_owners(ranks, transport)?;
        let snapshots = super::resident::prefix_arena_bytes(snapshot_slots, false, ranks)?
            .into_iter().enumerate().map(|(gpu, bytes)| Demand::listed(gpu as u8,
                Category::Prefix, "target snapshot arenas", vec![bytes], Basis::Formula))
            .collect::<Vec<_>>();
        if ranks == 1 { before_draft.extend(deferred.iter().cloned()); }
        else { before_draft.extend(snapshots.iter().cloned()); }
        fixed.extend(deferred);
        fixed.extend(snapshots);
        Ok(Self { fixed, before_draft, ranks })
    }

    pub fn add_vision(&mut self, demand: Demand) -> Result<()> {
        ensure!(usize::from(demand.gpu) < self.ranks
            && demand.lifetime == ItemLifetime::ReadyResident, "invalid V4.1 vision owner");
        if self.ranks == 2 { self.before_draft.push(demand.clone()); }
        self.fixed.push(demand);
        Ok(())
    }

    pub fn draft_load_phases(&self, draft: &super::DraftInventory) -> Result<Vec<Demand>> {
        let mut phases = draft.load_phase(self.ranks)?;
        for phase in &mut phases {
            phase.bytes = self.before_draft.iter().filter(|d| d.gpu == phase.gpu)
                .try_fold(phase.bytes, |sum, d| sum.checked_add(d.bytes)
                    .context("V4.1 draft loading coexistence overflow"))?;
        }
        Ok(phases)
    }
}

/// All compressor/index plans borrow the serving thread's Lt pool. dSpark's
/// Markov GEMM lives only beside the terminal; vocabulary plans join that pool.
pub fn blas_owners(ranks: usize, head: cuteafd_loader_placement::placement::planner::serving::BlasHead,
    dspark: bool) -> Result<Vec<cuteafd_loader_placement::placement::planner::serving::BlasOwners>> {
    use cuteafd_loader_placement::{placement::planner::Activation, placement::planner::Lifetime, placement::planner::Location, placement::planner::Phase, placement::planner::serving::BlasOwners};
    ensure!(matches!(ranks, 1 | 2), "invalid V4.1 BLAS owners");
    let mut owners = (0..ranks).map(|gpu| BlasOwners {
        name: format!("V4.1 compressor, index and vocabulary owner{gpu}"),
        process: "coordinator".into(), thread: "v41/blas/serve".into(),
        location: Location::coordinator(gpu as u8), gemm: head.gemm(), lt: true,
        lifetime: Lifetime::RESIDENT, activation: Activation::always(),
    }).collect::<Vec<_>>();
    if dspark {
        owners.push(BlasOwners { name: "V4.1 dSpark Markov and terminal".into(),
            process: "coordinator".into(), thread: "v41/blas/serve".into(),
            location: Location::coordinator((ranks - 1) as u8), gemm: true, lt: false,
            lifetime: Lifetime { first: Phase::DraftLoad, last: Phase::Growth },
            activation: Activation::always() });
    }
    Ok(owners)
}

/// Each layer owner has a separate TP2 projection wave. Both GPUs contribute
/// an FP8 shard to each wave, but only its owner receives the full gather.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SplitProjection { QueryB, OutputB }

impl SplitProjection {
    pub fn geometry(self) -> (usize, usize) {
        match self { Self::QueryB => (1280, 32768), Self::OutputB => (8192, 5120) }
    }
    pub fn name(self) -> &'static str { match self { Self::QueryB => "wq_b", Self::OutputB => "wo_b" } }
    pub fn rank_requests(self, unit: u64, scratch: u64) -> [u64; 4] {
        let (k, n) = self.geometry();
        [scratch, 16, unit * k as u64 * 2, unit * n as u64]
    }
    pub fn gather_bytes(self, unit: u64) -> u64 { unit * self.geometry().1 as u64 * 2 }
    pub fn group(self) -> &'static str {
        match self { Self::QueryB => "TP2 query projection", Self::OutputB => "TP2 output projection" }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProjectionSplit {
    pub query: bool,
    pub output: bool,
}

impl ProjectionSplit {
    pub fn enabled(self) -> impl Iterator<Item = SplitProjection> {
        self.query.then_some(SplitProjection::QueryB).into_iter()
            .chain(self.output.then_some(SplitProjection::OutputB))
    }
}

pub struct NativePrograms<'a> {
    dual_attention: bool,
    projections: ProjectionSplit,
    fitq_decode: FitqDecode,
    manifest: &'a Value,
    sms: u32,
    /// EXL3 matrices by the official `(inputs, outputs)` a stage projects: every distinct module
    /// that runs it. Their scratch and programs replace the FP8 ones.
    trellis: std::collections::BTreeMap<(u64, u64), Vec<CoreWeightLayout>>,
    /// What the EXL3 matrices of every owner decode with.
    decode: DecodePrograms,
    prefill_precision: v41_routes::Precision,
}

impl<'a> NativePrograms<'a> {
    pub fn new(manifest: &'a Value, sms: u32) -> Result<Self> {
        ensure!(sms > 0, "V4.1 native plans require physical SM count");
        Ok(Self { manifest, sms, dual_attention: false, projections: ProjectionSplit::default(), fitq_decode: FitqDecode::default(), trellis: Default::default(), decode: DecodePrograms::of_server(0),
            prefill_precision: v41_routes::Precision::A16 })
    }

    /// These programs for a drafter in the official FP8 and MXFP4 storage, whatever the target beside it stores: its
    /// matrices have the target's shapes, so the target's EXL3 or FITQ modules would otherwise price them.
    pub fn native_draft(&self) -> Self {
        Self { trellis: Default::default(), fitq_decode: FitqDecode::default(), ..*self }
    }

    pub fn with_projections(mut self, projections: ProjectionSplit) -> Self {
        self.projections = projections;
        self
    }

    fn add_projections(&self, out: &mut Vec<Demand>, prefix: &str, ranks: usize, rank: usize, unit: u64) -> Result<()> {
        for kind in self.projections.enabled() {
            ensure!(ranks == 2 && self.trellis.is_empty(), "TP2 projections require a two-card native FP8 backbone");
            let (k, n) = kind.geometry();
            let (k, n) = (k as u64, n as u64);
            // RankStorage uses general (not decode-only) plans on both paths.
            // Preserve allocation boundaries for allocator rounding. The two
            // directions share neither alpha nor the per-rank input/output.
            let scratch = self.scratch(unit, k, n / 2)?;
            let mut requests = kind.rank_requests(unit, scratch).to_vec();
            requests.extend_from_within(..);
            requests.push(kind.gather_bytes(unit));
            out.push(Demand::listed(rank as u8, Category::Workspace,
                format!("{prefix} {}", kind.group()), requests, Basis::Formula));
        }
        Ok(())
    }

    /// Select the resident sparse workspace only. Replicated weights, cache
    /// and graph admission have independent owners.
    pub fn with_dual_attention(mut self, enabled: bool) -> Self {
        self.dual_attention = enabled;
        self
    }

    #[allow(clippy::too_many_arguments)]
    fn add_sparse(&self, out: &mut Vec<Demand>, lane: &mut Vec<u64>, prefix: &str,
        ranks: usize, rank: usize, unit: u64, decode_rows: u64) -> Result<()> {
        if !self.dual_attention {
            lane.extend(sparse64(unit, decode_rows));
            return Ok(());
        }
        ensure!(ranks == 2, "dual sparse attention requires two RTX ranks");
        // Each rank is source once and peer once. Both halves have their own
        // metadata, replay bounds and descriptors. Only the source gathers.
        let mut requests = sparse_planes(unit, decode_rows, 32);
        requests.extend_from_within(..);
        requests.push(unit * 64 * 1024);
        // PeerAttentionInputs: private window, four compressor proposals
        // (values and scales separately) and selected ids.
        requests.extend(planes(unit, &[512, 16]));
        for _ in 0..4 { requests.extend(planes(unit, &[256, 32])); }
        requests.push(unit * 2048);
        out.push(Demand::listed(rank as u8, Category::Workspace,
            format!("{prefix} dual attention"), requests, Basis::Formula));
        out.push(Demand::listed(rank as u8, Category::Transport,
            format!("{prefix} dual attention sink"), vec![128], Basis::Formula));
        Ok(())
    }

    pub fn with_fitq_decode(mut self, decode: FitqDecode) -> Self {
        self.fitq_decode = decode;
        self
    }

    /// Run the matrices in `core` as EXL3; every other projection stays FP8. Without the `drafter` its modules
    /// need neither scratch nor programs. The server's `decode_rows` choose the programs all of them decode with.
    pub fn with_core(mut self, core: &super::weight_layout::CoreModules, drafter: bool, decode_rows: u64) -> Result<Self> {
        self.decode = DecodePrograms::of_server(usize::try_from(decode_rows)?);
        use cuteafd_loader_placement::families::deepseek_v41::v41_catalog::exl3::core_layout;
        use cuteafd_loader_placement::formats::trellis_core::CoreSplit;
        for module in core.values().filter(|module| drafter || !module.stem.starts_with("mtp.")) {
            let [n, k] = module.shape.map(|extent| extent as u64);
            let mut add = |key, ranks| -> Result<()> {
                let layout = core_layout(module, 0, ranks)?;
                let layouts = self.trellis.entry(key).or_default();
                let is_draft = layout.stem.starts_with("mtp.");
                if !layouts.iter().any(|seen| (seen.stem.starts_with("mtp."), seen.shape, seen.side, seen.bits, seen.codebook)
                    == (is_draft, layout.shape, layout.side, layout.bits, layout.codebook)) { layouts.push(layout); }
                Ok(())
            };
            // A grouped matrix runs its groups in turn over one scratch set.
            add(if module.stem.contains(".slice.") { (8 * k, 8 * n) } else { (k, n) }, 1)?;
            // The drafter's dense modules run whole on the decoder card; only its routed experts have halves.
            if module.stem.starts_with("mtp.") { continue; }
            match module.split {
                CoreSplit::Output => add((k, n / 2), 2)?,
                CoreSplit::Input => add((k / 2, n), 2)?,
                CoreSplit::Whole if module.stem == "head" => add((k, n / 2), 2)?,
                CoreSplit::Whole => {}
            }
        }
        Ok(self)
    }

    /// Matching dense `CoreWeightLayout`s for an owner (`draft == true` for `mtp.*`, `false` for
    /// backbone/head); `None` when the owner runs native FP8/BF16.
    fn core_layouts(&self, draft: bool, matrices: &[(u64, u64)]) -> Result<Option<Vec<&CoreWeightLayout>>> {
        let mut found = Vec::new();
        for matrix in matrices {
            let Some(layouts) = self.trellis.get(matrix) else { continue };
            let matching: Vec<_> = layouts.iter().filter(|layout| layout.stem.starts_with("mtp.") == draft).collect();
            if !matching.is_empty() { found.push(matching); }
        }
        ensure!(found.is_empty() || found.len() == matrices.len(), "one owner with FP8 and EXL3/FITQ matrices: {matrices:?}");
        if found.is_empty() {
            Ok(None)
        } else {
            Ok(Some(found.into_iter().flatten().collect()))
        }
    }

    fn exl3(&self, draft: bool, matrices: &[(u64, u64)]) -> Result<Option<Vec<Matrix>>> {
        let Some(layouts) = self.core_layouts(draft, matrices)? else { return Ok(None) };
        Ok(Some(layouts.into_iter().map(Matrix::of).collect::<Result<Vec<_>>>()?))
    }

    /// Scratch of the owner that runs `matrices` one after another: the `fp8` kernels' own, the
    /// FITQ 2.0 shared `ProjectionScratch` (+ `wo_a` slice buffers), or the MUL1 `v41_routes`
    /// shared scratch.
    fn owner_scratch(&self, draft: bool, rows: Rows, matrices: &[(u64, u64)], fp8: impl FnOnce() -> Result<Vec<u64>>) -> Result<Vec<u64>> {
        let Some(layouts) = self.core_layouts(draft, matrices)? else { return fp8() };
        let any_fitq = layouts.iter().any(|layout| layout.codebook.is_fitq());
        let all_fitq = layouts.iter().all(|layout| layout.codebook.is_fitq());
        ensure!(any_fitq == all_fitq, "one owner mixes FITQ 2.0 and MUL1 dense matrices: {matrices:?}");
        if all_fitq {
            let (max_rows, step) = if rows.prefill > 0 {
                (rows.prefill.max(rows.decode), Step::Prefill)
            } else {
                (rows.decode, Step::Decode)
            };
            return self.fitq_decode.owner_requests(&layouts, max_rows, step);
        }
        let exl3 = layouts.into_iter().map(Matrix::of).collect::<Result<Vec<_>>>()?;
        Ok(v41_routes::owner_bytes(&exl3, rows, self.sms as usize)?.map(|bytes| bytes as u64).to_vec())
    }

    /// Resolve both package requirements and scratch against the same dense prefill mode.
    /// Routed-expert precision alone never changes a dense owner.
    pub fn with_prefill_precision(mut self, precision: v41_routes::Precision) -> Self {
        self.prefill_precision = precision;
        self
    }

    fn rows(&self, rows: usize, step: Step) -> Rows {
        Rows::of(rows, step, self.decode).with_prefill_precision(self.prefill_precision)
    }

    /// Refuse to plan owners for another server than [`Self::with_core`] chose the decode programs of.
    fn check_server(&self, decode_rows: u64) -> Result<()> {
        ensure!(self.trellis.is_empty() || DecodePrograms::of_server(decode_rows as usize) == self.decode,
            "V4.1 owners at {decode_rows} decode rows, but their EXL3 matrices were planned to decode with the {:?} programs", self.decode);
        Ok(())
    }

    pub fn is_exl3(&self, k: u64, n: u64) -> bool { self.trellis.contains_key(&(k, n)) }

    /// Scratch of one FP8 kernel.
    pub fn scratch(&self, rows: u64, k: u64, n: u64) -> Result<u64> {
        ProgramSet::v41_fp8(self.manifest, &[(k, n)], rows, self.sms)?.scratch
            .into_iter().try_fold(0u64, |sum, (_, bytes)| sum.checked_add(bytes)
                .context("V4.1 projection arena overflow"))
    }
    pub fn decode_scratch(&self, rows: u64, k: u64, n: u64) -> Result<u64> {
        ProgramSet::v41_fp8_decode(self.manifest, &[(k, n)], rows, self.sms)?.scratch
            .into_iter().try_fold(0u64, |sum, (_, bytes)| sum.checked_add(bytes)
                .context("V4.1 decode projection arena overflow"))
    }

    /// The programs only V4.1 has that its MUL1 EXL3 matrices run on this GPU (fused decode in <= 128-row pieces and prefill/`wo_a` programs).
    /// Standalone FITQ 2.0 dense projections use standard `dense_trellis_k6` programs rather than MUL1 `v41_core` programs.
    fn own_programs(&self) -> Result<std::collections::BTreeSet<String>> {
        let mut own = std::collections::BTreeSet::new();
        for layout in self.trellis.values().flatten() {
            if layout.codebook.is_fitq() {
                continue;
            }
            // The drafter takes its context from a prefill unit, through the main projection and the KV ones; its other
            // matrices only draft. The vocabulary always counts as decode (`head_scratch`).
            let prefill = match layout.stem.as_str() {
                "head" => 0,
                stem if stem.starts_with("mtp.") && !stem.ends_with(".main_proj") && !stem.ends_with(".attn.wkv") => 0,
                _ => v41_routes::MAX_ROWS,
            };
            own.extend(Matrix::of(layout)?.package_programs(Rows { prefill, ..self.rows(cuteafd_core::V41_VOCAB_ROWS, Step::Decode) }, self.sms as usize));
        }
        Ok(own)
    }

    /// Refuse a package without the dense EXL3 or FITQ 2.0 programs of every matrix. One error names everything it lacks.
    pub fn require_trellis_programs(&self, package: &Value) -> Result<()> {
        self.require_programs(package, self.trellis.values().flatten(), v41_routes::MAX_ROWS)
    }

    /// A FITQ target uses only one shared FFN width per deployment. Validate
    /// the active side and covering row count, exactly as the device preload does.
    pub fn require_fitq2_target(&self, package: &Value, layout: &super::weight_layout::TargetLayout,
        core: &super::weight_layout::CoreModules, unit: usize, decode: usize) -> Result<()> {
        let active = layout.fitq2_core(core, None)?;
        self.require_programs(package, &active, unit.max(decode.min(v41_routes::DECODE_ROWS)))
    }

    fn require_programs<'b>(&self, package: &Value, layouts: impl IntoIterator<Item = &'b CoreWeightLayout>,
        rows: usize) -> Result<()> {
        use cuteafd_ffi::dense_trellis::{validate_package_geometry_bits, TrellisDType};
        use cuteafd_loader_io::formats::dense_trellis::TrellisSide;
        use std::collections::{BTreeMap, BTreeSet};
        let mut missing = Vec::new();
        let mut fitq_markers = Vec::new();
        for layout in layouts {
            if layout.codebook.is_fitq() {
                let [n, k] = layout.shape;
                let side = if layout.side == TrellisSide::Input { 2 } else { 1 };
                let dtype = if layout.stem == "head" { TrellisDType::F32 } else { TrellisDType::Bf16 };
                let book = layout.codebook.native_name(layout.bits);
                fitq_markers.push(layout.bits);
                let limit = if layout.stem == "head" { rows.min(v41_routes::DECODE_ROWS) } else { rows };
                if let Err(error) = validate_package_geometry_bits(package, k, n, side, layout.width(), book, limit, dtype) {
                    missing.push(format!("{k}x{n} K{} {book}{} ({error})", layout.width(),
                        if side == 2 { " input half" } else { "" }));
                }
                continue;
            }
            let Matrix::Dense { k, n, side, f32, .. } = Matrix::of(layout)? else { continue };
            let dtype = if f32 { TrellisDType::F32 } else { TrellisDType::Bf16 };
            if let Err(error) = validate_package_geometry_bits(package, k, n, side, layout.bits,
                layout.codebook.marker(), 4096, dtype) {
                missing.push(format!("{k}x{n} K{} {}{} ({error})", layout.width(), layout.codebook.marker(),
                    if side == 2 { " input half" } else { "" }));
            }
        }
        let own = self.own_programs()?;
        let missing_v41 = if own.is_empty() {
            Vec::new()
        } else {
            cuteafd_ffi::v41_core::missing(package, &own)?
        };
        let missing_v41_set: BTreeSet<&str> = missing_v41.iter().map(String::as_str).collect();
        let by_name: BTreeMap<&str, &Value> = package["programs"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|program| program["name"].as_str().map(|name| (name, program)))
            .collect();
        let mut checked_fused = BTreeSet::new();
        for layout in self.trellis.values().flatten() {
            if layout.codebook.is_fitq() {
                continue;
            }
            let Some(fused) = Matrix::of(layout)?.fused_decode_program() else { continue };
            if !checked_fused.insert(fused.clone()) || missing_v41_set.contains(fused.as_str()) {
                continue;
            }
            let full = format!("{}{fused}", cuteafd_ffi::v41_core::PREFIX);
            let want = v41_routes::FUSED_DECODE_ROWS as u64;
            let cap_ok = by_name.get(full.as_str()).is_some_and(|entry| {
                entry["capacity_rows"].as_u64() == Some(want)
                    && entry["geometry"]["exact_row_cap"].as_u64() == Some(want)
            });
            if !cap_ok {
                missing.push(format!("{fused} (expected capacity_rows={want} and geometry.exact_row_cap={want})"));
            }
        }
        missing.extend(missing_v41);
        if !missing.is_empty() {
            let hint = (!fitq_markers.is_empty())
                .then(|| cuteafd_loader_placement::formats::fitq2::dense_codes_hint(
                    &package["families"]["dense_trellis_k6"],
                    fitq_markers,
                ))
                .flatten();
            let detail = match hint {
                Some(hint) => format!("{}; {hint}", missing.join(", ")),
                None => missing.join(", "),
            };
            anyhow::bail!("the dense_trellis_k6 package lacks V4.1 dense programs: {detail}");
        }
        Ok(())
    }

    fn shared_ffn(&self, rows: u64, step: Step) -> Result<Vec<u64>> {
        let mut requests = self.owner_scratch(false, self.rows(rows as usize, step), &SHARED_FFN,
            || Ok(vec![self.scratch(rows, 5120, 2304)?, self.scratch(rows, 2304, 5120)?, 4]))?;
        requests.extend(self.shared_ffn_planes(rows)?);
        Ok(requests)
    }
    fn shared_ffn_planes(&self, rows: u64) -> Result<[u64; 3]> {
        Ok([rows * 2304 * 2, rows * 2304 * 2, cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(rows * 2304 * 2)?])
    }

    /// One card's shared-expert half scratch at `rows`.
    pub(super) fn shared_half(&self, rows: u64, step: Step) -> Result<Vec<u64>> {
        self.owner_scratch(false, self.rows(rows as usize, step), &[(5120, 1152), (1152, 5120)],
            || Ok(vec![self.scratch(rows, 5120, 1152)?, self.scratch(rows, 1152, 5120)?, 16]))
    }

    /// One card's shared-expert half workspace (`v41_backbone_shared::tp2::Storage`): rank scratch
    /// and intermediates at `unit` rows, final sums at `reserve` rows.
    pub fn shared_half_workspace(&self, reserve: u64, unit: u64, step: Step) -> Result<Vec<u64>> {
        ensure!((1..=4096).contains(&unit) && unit <= reserve && reserve <= 8256,
            "invalid V4.1 shared-expert half geometry");
        let mut requests = self.shared_half(unit, step)?;
        requests.extend([
            unit * 1152 * 2,
            unit * 1152 * 2,
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(unit * 1152 * 2)?,
        ]);
        requests.extend([unit * 10240, unit * 10240, reserve * 10240]);
        Ok(requests)
    }

    /// Attention query: both up projections and the planes around them. A decode lane's FP8 `wq_a` runs decode programs.
    fn attention_query(&self, rows: u64, step: Step) -> Result<Vec<u64>> {
        let mut requests = self.owner_scratch(false, self.rows(rows as usize, step), &[(5120, 1280), (1280, 32768)], || {
            let mut scratch = vec![4, if step == Step::Decode { self.decode_scratch(rows, 5120, 1280)? }
                else { self.scratch(rows, 5120, 1280)? }];
            if !self.projections.query { scratch.push(self.scratch(rows, 1280, 32768)?); }
            Ok(scratch)
        })?;
        requests.extend([
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(rows * 10240)?,
            rows * 2560,
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(rows * 2560)?,
            rows * 65536,
            rows * 8,
            rows * 256,
        ]);
        Ok(requests)
    }

    /// Attention output: scratch at the `unit`, planes at the `reserve`.
    fn attention_output(&self, reserve: u64, unit: u64, step: Step) -> Result<Vec<u64>> {
        let mut requests = self.owner_scratch(false, self.rows(unit as usize, step), &[(32768, 8192), (8192, 5120)],
            || {
                let mut scratch = vec![4, self.scratch(unit, 32768, 8192)?];
                if !self.projections.output { scratch.push(self.scratch(unit, 8192, 5120)?); }
                Ok(scratch)
            })?;
        requests.extend([
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(reserve * 65536)?,
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(reserve * 16384)?,
            reserve * 10240,
            reserve * 8,
            reserve * 256,
        ]);
        Ok(requests)
    }

    /// One compressor over `sources`, each naming whether it compresses row pairs (2, 8 and 14) or single
    /// rows (20): its workspace and unit planes, then each source's records at the `reserve` and its carry.
    /// When layers 2/8/14 store `indexer.wk` as FITQ 2.0 packed projections, adds their shared scratch.
    fn compressor(&self, reserve: u64, unit: u64, sources: &[bool], step: Step) -> Result<Vec<u64>> {
        if sources.is_empty() { return Ok(Vec::new()); }
        let mut requests = vec![COMPRESSOR_WORKSPACE];
        requests.extend(planes(unit, &[10240, 8, 256, 256, 256, 1024]));
        if sources.contains(&true) {
            requests.push(unit * 8);
            if self.is_exl3(512, 128) {
                requests.extend(self.owner_scratch(false, self.rows(unit as usize, step), &[(512, 128)], || Ok(Vec::new()))?);
            }
        }
        for &paired in sources {
            requests.extend(planes(reserve, &[256, 32, 64, 4, 8]));
            requests.extend(planes(unit, if paired { &[2048, 2048] } else { &[1024] }));
        }
        Ok(requests)
    }

    fn engram_gate_scratch(&self, rows: u64, step: Step) -> Result<usize> {
        if let Some(layouts) = self.core_layouts(false, &[(6144, 25600)])? {
            if layouts.iter().all(|layout| layout.codebook.is_fitq()) {
                return self.fitq_decode.merged_scratch(&layouts, rows as usize, step)?
                    .packed_rotated_first_bytes();
            }
        }
        Ok(self.scratch(rows, 6144, 25600)? as usize)
    }

    fn index_query(&self, rows: u64, step: Step) -> Result<Vec<u64>> {
        let mut requests = self.owner_scratch(false, self.rows(rows as usize, step), &[(1280, 4096)], || Ok(vec![self.scratch(rows, 1280, 4096)?, 4]))?;
        requests.push(COMPRESSOR_WORKSPACE);
        requests.extend([
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(rows * 2560)?,
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(rows * 10240)?,
            rows * 8,
            rows * 256,
            rows * 8192,
            rows * 64,
            rows * 2048,
            rows * 128,
            rows * 64,
        ]);
        Ok(requests)
    }

    /// The arena of one drafter projection, with its FP8 kernel's scratch.
    fn projection(&self, rows: u64, k: u64, n: u64, owned_input: bool) -> Result<u64> {
        let scratch = if self.is_exl3(k, n) { None } else { Some(self.scratch(rows, k, n)? as usize) };
        Ok(crate::serving_capacity::v41_workspace::projection(rows as usize, k as usize, n as usize, scratch, owned_input)?
            .bytes() as u64)
    }

    /// A window producer's arena, with its FP8 kernel's scratch, or the owner scratch of the EXL3 one beside it.
    fn window(&self, reserve: u64, unit: u64, layers: usize, step: Step) -> Result<Vec<u64>> {
        let (k, n) = (5120, 512);
        let scratch = if self.is_exl3(k, n) { None } else {
            Some(if step == Step::Decode { self.decode_scratch(unit, k, n)? } else { self.scratch(unit, k, n)? } as usize)
        };
        let mut requests = vec![crate::serving_capacity::v41_workspace::window(reserve as usize, unit as usize,
            &(0..layers).collect::<Vec<_>>(), scratch)?.bytes() as u64];
        requests.extend(self.owner_scratch(false, self.rows(unit as usize, step), &[(k, n)], || Ok(Vec::new()))?);
        Ok(requests)
    }

    /// One lane's main context: its commits of up to `decode` rows, and for the first lane the prefill units of `prefill`.
    fn main_context(&self, lane: Rows) -> Result<Vec<u64>> {
        let rows = lane.decode.max(lane.prefill) as u64;
        let mut requests = vec![self.projection(rows, 15360, 5120, true)?];
        requests.extend(self.owner_scratch(true, lane, &[(15360, 5120), (5120, 512)], || Ok(Vec::new()))?);
        requests.extend([cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES as u64; 3]);
        requests.extend([
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(rows * 10240)?,
            rows * 256,
            rows * 8,
            rows * 1024,
            rows * 1024,
            rows * 1024,
        ]);
        requests.extend([self.projection(rows, 5120, 512, false)?; 3]);
        Ok(requests)
    }

    /// The vocabulary GEMVs' split-K over 128-wide K blocks (gemv_tiles.cuh).
    fn vocabulary_splits(&self, rows: u64, n: u64) -> Result<u64> {
        ensure!((1..=4096).contains(&rows) && matches!(n, 64640 | VOCAB),
            "invalid V4.1 vocabulary shape");
        let tiles = n / 16;
        let blocks = 5120 / 128;
        let wanted = (u64::from(self.sms) * 16).div_ceil(tiles).clamp(1, blocks);
        Ok(blocks.div_ceil(blocks.div_ceil(wanted)))
    }

    /// `cuteafd_fp8_w8a16_workspace`: the row-64 base plus runtime-SM split-K.
    pub fn vocabulary_scratch(&self, rows: u64, n: u64) -> Result<u64> {
        let splits = self.vocabulary_splits(rows, n)?;
        let k = 5120u64;
        let align = |bytes: u64| bytes.div_ceil(256) * 256;
        Ok(align(2 * 64 * 4) + align(k.div_ceil(256) * 64 * 4) + align(k * 64 * 2)
            + if splits > 1 { align(splits * rows.min(64) * n * 4) } else { 0 })
    }

    /// `cuteafd_packed_head_workspace`: the row-64 B fragments plus runtime-SM split-K.
    pub fn packed_vocabulary_scratch(&self, rows: u64, n: u64) -> Result<u64> {
        self.vocabulary_splits(rows, n)?;
        Ok(cuteafd_core::packed_head::workspace_bytes(rows, 5120, n, u64::from(self.sms)))
    }

    /// Scratch of one projection through `mode`'s resident copy of the vocabulary.
    /// An EXL3 one decodes wherever it is, so a prompt's first token comes from the programs of all the others.
    pub fn head_scratch(&self, mode: Fp8Head, rows: u64, n: u64) -> Result<Vec<u64>> {
        match mode {
            Fp8Head::Exl3 => self.owner_scratch(false, self.rows(rows as usize, Step::Decode), &[(5120, n)], || anyhow::bail!("missing EXL3 vocabulary module")),
            Fp8Head::Packed => Ok(vec![self.packed_vocabulary_scratch(rows, n)?]),
            _ => Ok(vec![self.vocabulary_scratch(rows, n)?]),
        }
    }

    /// The prefill slots' one storage set per GPU (`row_window` contract,
    /// #744 WP5/WP6): row planes at the `reserve` rows, scratch at the `unit`
    /// cap, every component as the runtime's `storage_bytes` (asserted equal
    /// by the daemon's plan == runtime test), plus slot 0's verify-width target
    /// head and each of the `slots` slot passes' window batch table. Excludes
    /// local expert / TP2 FFN arenas.
    pub fn prefill_slots(&self, reserve: u64, unit: u64, decode_rows: u64, ranks: usize, slots: usize, concurrency: u64,
        head_mode: Fp8Head, window_batch: bool) -> Result<Vec<Demand>> {
        cuteafd_core::concurrency::validate("deepseek_v41", concurrency)?;
        ensure!((1..=4096).contains(&unit) && unit <= reserve && reserve <= 8256
            && (1..=cuteafd_core::V41_VOCAB_ROWS as u64).contains(&decode_rows)
            && matches!(ranks, 1 | 2)
            && (1..=4).contains(&slots) && (!window_batch || ranks == 1),
            "invalid V4.1 prefill slot geometry");
        self.check_server(decode_rows)?;
        let (r, u) = (reserve, unit);
        let mut out = Vec::new();
        for rank in 0..ranks {
            let add = |out: &mut Vec<Demand>, group: &str, requests| out.push(Demand::listed(
                rank as u8, Category::Workspace, format!("prefill slots {group}"), requests, Basis::Formula));
            let placed = ranks == 2;
            // LaneStorage (WP7): HC boundaries, query, output, shared, sparse, router.
            let mut lane = vec![crate::serving_capacity::v41_workspace::hc(r as usize)?.bytes() as u64; 2];
            lane.extend(self.attention_query(u, Step::Prefill)?);
            lane.extend(self.attention_output(r, u, Step::Prefill)?);
            if !placed {
                lane.extend(self.shared_ffn(u, Step::Prefill)?);
                lane.extend([
                    cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(r * 10240)?,
                    r * 10240,
                ]);
            }
            self.add_projections(&mut out, "prefill slots", ranks, rank, u)?;
            self.add_sparse(&mut out, &mut lane, "prefill slots", ranks, rank, u, decode_rows)?;
            lane.push(cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(crate::serving_capacity::v41_router_planes::layout(r as usize).1 as u64)?);
            add(&mut out, "lane", lane);
            // Cache producers: window storage and the source compressor storage(s).
            let windows = if placed { (0..40).filter(|&l| v41_attention_gpu(l) == rank).count() as u64 } else { 40 };
            let mut producers = if windows == 0 { vec![0] } else { self.window(r, u, windows as usize, Step::Prefill)? };
            // Compression ratio two at sources 2, 8 and 14; one at 20.
            let sources = [2usize, 8, 14, 20].into_iter()
                .filter(|&l| !placed || v41_attention_gpu(l) == rank).map(|l| l != 20).collect::<Vec<_>>();
            producers.extend(self.compressor(r, u, &sources, Step::Prefill)?);
            if window_batch { producers.extend(vec![window_batch_bytes(u)?; slots]); }
            add(&mut out, "cache producers", producers);
            // Index lane (query, source selection, reindex follower on source 20's GPU).
            let owns_index = !placed || [2usize, 8, 14, 20, 24, 28, 32, 36].iter().any(|&l| v41_attention_gpu(l) == rank);
            if owns_index {
                let mut index = self.index_query(u, Step::Prefill)?;
                index.extend(index_selection(r, u));
                if !placed || v41_attention_gpu(20) == rank { index.extend(index_follower(r, u)); }
                add(&mut out, "index", index);
            }
            if !placed || rank == 0 {
                add(&mut out, "encoder suffix", encoder_suffix_requests(unit, concurrency));
                add(&mut out, "embedding", planes(u, &EMBEDDING).collect());
            }
            // Engram: reserve row planes on each gate GPU (layers 1, 14), gates' scratch at the unit.
            let gates = [1usize, 14].iter().filter(|&&l| !placed || v41_attention_gpu(l) == rank).count();
            if gates > 0 {
                add(&mut out, "engram rows", planes(r, &ENGRAM_ROWS).collect());
                let engram_scratch = self.engram_gate_scratch(u, Step::Prefill)?;
                add(&mut out, "engram gates", vec![crate::serving_capacity::v41_workspace::engram(
                    u as usize, engram_scratch)?.bytes() as u64; gates]);
            }
            if rank == ranks - 1 { add(&mut out, "target taps", vec![r * 30720]); }
            // Only slot 0 runs its target head; slots 1.. only run encoder units and allocate no head buffers.
            add(&mut out, "target heads", self.head(ranks, rank, head_mode, cuteafd_core::V41_VERIFY_ROWS as u64)?);
        }
        Ok(out)
    }

    /// One pass's target head on `rank` at `head_rows` rows, with the [`Self::head_scratch`]
    /// its logits need when they project through `head_mode`'s resident copy.
    fn head(&self, ranks: usize, rank: usize, head_mode: Fp8Head, head_rows: u64) -> Result<Vec<u64>> {
        const NORMALIZATION: [u64; 4] = [40960, 16, 10240, 10240];
        // `TargetSamplingWave::allocate`: parameters, masks, scratch, histogram, then the per-row results.
        const MASK: u64 = VOCAB.div_ceil(32) * 4;
        const SAMPLER: [u64; 15] = [64, MASK, 64, MASK, 2048 * 4, 4, 4, 4, 4, 4, 4, 256 * 4, 256 * 8, 4, 4];
        let mut requests = vec![BLAS];
        if ranks == 1 {
            requests.extend(planes(head_rows, &[VOCAB * 4, 4, 4]));
        } else {
            requests.extend([
                cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(head_rows * 10240)?,
                head_rows * (VOCAB / 2 * 4),
                head_rows * 8,
            ]);
            // The decoder card merges both candidate sets and assembles the full logits.
            if rank == 1 { requests.extend(planes(head_rows, &[8, 8, VOCAB * 4])); }
        }
        if rank == ranks - 1 {
            let mut norm: Vec<u64> = planes(head_rows, &NORMALIZATION).collect();
            if ranks == 1 {
                norm[3] = cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(norm[3])?;
            }
            requests.extend(norm.into_iter().chain(planes(head_rows, &SAMPLER)));
        }
        if head_mode.target() { requests.extend(self.head_scratch(head_mode, head_rows, VOCAB / ranks as u64)?); }
        Ok(requests)
    }

    /// Every target owner but the conditional local expert / TP2 FFN arenas,
    /// weights, cache/prefix banks, vision and Spark transports: the `lanes`
    /// decode lanes, private at `decode_rows`, and the prefill slots' storage
    /// ([`Self::prefill_slots`]).
    #[allow(clippy::too_many_arguments)]
    pub fn target(&self, decode_rows: u64, lanes: u8, reserve: u64, unit: u64, ranks: usize, slots: usize,
        concurrency: u64, head_mode: Fp8Head, window_batch: bool) -> Result<Vec<Demand>> {
        let mut out = self.decode_lanes(decode_rows, lanes, ranks, head_mode, window_batch)?;
        out.extend(self.prefill_slots(reserve, unit, decode_rows, ranks, slots, concurrency, head_mode, window_batch)?);
        Ok(out)
    }

    /// The `lanes` decode lanes (one or two), every owner private at `rows`.
    pub fn decode_lanes(&self, rows: u64, lanes: u8, ranks: usize, head_mode: Fp8Head,
        window_batch: bool) -> Result<Vec<Demand>> {
        ensure!((1..=cuteafd_core::V41_VOCAB_ROWS as u64).contains(&rows) && matches!(ranks, 1 | 2) && matches!(lanes, 1 | 2)
            && (!window_batch || ranks == 1), "invalid V4.1 target owner geometry");
        self.check_server(rows)?;
        let mut out = Vec::new();
        for rank in 0..ranks {
            for lane in 0..lanes {
                let add = |out: &mut Vec<Demand>, group: &str, requests| out.push(Demand::listed(
                    rank as u8, Category::Workspace, format!("lane {lane} {group}"), requests, Basis::Formula));
                let mut backbone = vec![crate::serving_capacity::v41_workspace::hc(rows as usize)?.bytes() as u64; 2];
                backbone.extend(self.attention_query(rows, Step::Decode)?);
                backbone.extend(self.attention_output(rows, rows, Step::Decode)?);
                self.add_projections(&mut out, &format!("lane {lane}"), ranks, rank, rows)?;
                self.add_sparse(&mut out, &mut backbone, &format!("lane {lane}"), ranks, rank, rows, rows)?;
                backbone.push(cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(crate::serving_capacity::v41_router_planes::layout(rows as usize).1 as u64)?);
                if ranks == 1 {
                    backbone.extend(self.shared_ffn(rows, Step::Decode)?);
                    backbone.extend([
                        cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(rows * 10240)?,
                        rows * 10240,
                    ]);
                }
                add(&mut out, "backbone", backbone);
                // One shared window producer scratch per pass and GPU; each of
                // the GPU's window layers keeps only its proposal and commit
                // destinations until the accepted rows commit.
                let mut producers = self.window(rows, rows, if ranks == 1 { 40 } else { 20 }, Step::Decode)?;
                if rank == 0 { for _ in 0..3 { producers.extend(self.compressor(rows, rows, &[true], Step::Decode)?); } }
                if rank == ranks - 1 { producers.extend(self.compressor(rows, rows, &[false], Step::Decode)?); }
                add(&mut out, "cache producers", producers);
                if window_batch {
                    add(&mut out, "window batch table", vec![window_batch_bytes(rows)?]);
                }
                let mut index = self.index_query(rows, Step::Decode)?;
                index.extend(index_selection(rows, rows));
                if rank == ranks - 1 { index.extend(index_follower(rows, rows)); }
                add(&mut out, "index", index);
                if rank == 0 {
                    add(&mut out, "embedding", planes(rows, &EMBEDDING).collect());
                    // Each live unit owns one upload region, reused by L1/L14.
                    // Keep it distinct from gate scratch so admission can assert
                    // k * unit_rows exactly, without charging the upload twice.
                    add(&mut out, "engram rows", planes(rows, &ENGRAM_ROWS).collect());
                    let engram_scratch = self.engram_gate_scratch(rows, Step::Decode)?;
                    add(&mut out, "engram gates", vec![crate::serving_capacity::v41_workspace::engram(
                        rows as usize, engram_scratch)?.bytes() as u64; 2]);
                }
                if rank == ranks - 1 { add(&mut out, "target taps", vec![rows * 30720]); }
                add(&mut out, "target head", self.head(ranks, rank, head_mode, rows)?);
            }
        }
        Ok(out)
    }

    /// Decoder-local default dSpark: request chains are independent by lane
    /// (`lanes`: the resolved decode lanes); main-context producers and
    /// committed windows are shared across them. `experts` is the published
    /// coordinator (not RTX backbone) manifest.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark(&self, experts: &Value, rows: u64, decode_rows: u64, requests: u64, lanes: u64, width: u64,
        ranks: usize, head_mode: Fp8Head) -> Result<Vec<Demand>> {
        let capacity = draft_capacity(requests, lanes, width)?;
        let whole = DraftArenas::native_whole(native_draft_scratch(experts, capacity)?, capacity);
        self.dspark_over(&whole, rows, decode_rows, requests, lanes, width, ranks, head_mode)
    }

    /// [`Self::dspark`] whose routed experts own the `expert` allocations per stage ([`DraftArenas::whole`]).
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_over(&self, expert: &[u64], rows: u64, decode_rows: u64, requests: u64, lanes: u64, width: u64,
        ranks: usize, head_mode: Fp8Head) -> Result<Vec<Demand>> {
        self.drafter([&[], expert], rows, decode_rows, requests, lanes, width, ranks, head_mode)
    }

    /// The drafter's owners around its routed experts, whose stages allocate `experts` on the peer and the decoder.
    #[allow(clippy::too_many_arguments)]
    fn drafter(&self, experts: [&[u64]; 2], rows: u64, decode_rows: u64, requests: u64, lanes: u64, width: u64,
        ranks: usize, head_mode: Fp8Head) -> Result<Vec<Demand>> {
        ensure!((1..=4096).contains(&rows) && (1..=cuteafd_core::V41_VOCAB_ROWS as u64).contains(&decode_rows)
            && (1..=cuteafd_core::V41_MAX_REQUESTS as u64).contains(&requests)
            && matches!(lanes, 1 | 2)
            && matches!(width, 5 | 7) && matches!(ranks, 1 | 2), "invalid V4.1 draft owners");
        self.check_server(decode_rows)?;
        let members = cuteafd_core::v41_draft_members(requests.div_ceil(lanes) as usize, width as usize) as u64;
        let live = members * width;
        let capacity = draft_capacity(requests, lanes, width)?;
        let decoder = ranks - 1;
        // One stage's FFN, router, mHC sets and attention on the decoder card.
        let mut stage = experts[1].to_vec();
        // EXL3 stages of one lane run one after another over one scratch; FP8 kernels keep their own.
        let dense = [(5120, 1280), (1280, 32768), (5120, 512), (32768, 8192), (8192, 5120), SHARED_FFN[0], SHARED_FFN[1]];
        let shared = match self.exl3(true, &dense)? {
            Some(_) => { stage.extend(self.shared_ffn_planes(capacity)?); self.owner_scratch(true, self.rows(capacity as usize, Step::Decode), &dense, || Ok(Vec::new()))? }
            None => {
                stage.extend(self.shared_ffn(capacity, Step::Decode)?);
                stage.extend([self.scratch(capacity, 32768, 8192)?, 4]);
                Vec::new()
            }
        };
        stage.push(capacity * 128 * 4);
        stage.extend([crate::serving_capacity::v41_workspace::hc(capacity as usize)?.bytes() as u64; 2]);
        stage.extend([live * 1024, live * 8, cuteafd_core::V41_READ_DESCRIPTOR_BYTES as u64]);
        stage.extend([
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(capacity * 65536)?,
            capacity * 256,
        ]);
        for (k, n) in [(8192, 5120), (5120, 1280), (1280, 32768), (5120, 512)] {
            stage.push(self.projection(capacity, k, n, true)?);
        }
        let mut out = Vec::new();
        let mut add = |rank, group, requests| out.push(Demand::listed(rank as u8, Category::Drafter,
            group, requests, Basis::Formula));
        for rank in 0..ranks {
            // The vocabulary workspace, and with two cards each shard's input, logits and candidates.
            let mut lane = vec![BLAS];
            if ranks == 2 {
                lane.extend([
                    cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(live * 10240)?,
                    live * (VOCAB / 2 * 4),
                    live * 8,
                ]);
                if rank == decoder { lane.extend([live * 8; 2]); }
            }
            if head_mode.draft() { lane.extend(self.head_scratch(head_mode, live, VOCAB / ranks as u64)?); }
            if rank == decoder {
                lane.extend(stage.repeat(3));
                lane.extend(&shared);
                lane.push(members * 4);
                // Terminal, then the Markov step with its own GEMM workspace, then the confidence head.
                lane.extend([
                    live * (VOCAB * 4),
                    live * (VOCAB * 4),
                    cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(live * 10240)?,
                    live * 40960,
                    live * 16,
                ]);
                lane.extend(planes(members, &[(width + 1) * 4, 4, 16]));
                lane.push(BLAS);
                lane.extend(planes(members, &[4, 512, VOCAB * 4]));
                lane.extend(planes(live, &[10240, 512, 4]));
            } else {
                lane.extend(experts[0].repeat(3));
            }
            add(rank, "dSpark request lanes", lane.repeat(lanes as usize));
        }
        let commits = self.rows(decode_rows as usize, Step::Decode);
        let mut main = self.main_context(Rows { prefill: rows as usize, ..commits })?;
        if lanes > 1 { main.extend(self.main_context(commits)?); }
        add(decoder, "dSpark main context", main);
        add(decoder, "dSpark windows", [rows * 1024, requests * 128 * 528,
            cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES as u64].repeat(3));
        Ok(out)
    }

    /// Replace each full draft FFN by its native TP2 fork/join owners. The
    /// scratch maximum covers every installed variant the runtime retains.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_tp2(&self, experts: &Value, halves: &Value, rows: u64, decode_rows: u64, requests: u64, lanes: u64,
        width: u64, head_mode: Fp8Head) -> Result<Vec<Demand>> {
        let capacity = draft_capacity(requests, lanes, width)?;
        let full = native_draft_scratch(experts, capacity)?;
        ensure!(halves["role"] == "dspark_tp2" && halves["input_format"] == "fp8_k32",
            "invalid V4.1 TP2 draft expert manifest role/input");
        for (key, expected) in [("hidden", 5120), ("intermediate", 1152),
            ("kernel_intermediate", 1152), ("experts", 128), ("topk", 3)] {
            ensure!(halves["geometry"][key].as_u64() == Some(expected),
                "V4.1 TP2 draft expert geometry mismatch: {key}");
        }
        let cover = [1u64, 16, 80, 256, 1024, 4096].into_iter().find(|&c| c >= capacity)
            .context("V4.1 TP2 draft capacity out of range")?;
        let variants = halves["variants"].as_array().context("missing V4.1 TP2 draft variants")?;
        let mut scratch = 0;
        for cap in [1, 16, 80, 256, 1024, 4096].into_iter().filter(|&c| c <= cover) {
            let matching: Vec<_> = variants.iter().filter(|v| v["capacity_rows"].as_u64() == Some(cap)).collect();
            ensure!(matching.len() == 1, "missing or duplicate V4.1 TP2 draft capacity {cap}");
            scratch = scratch.max(matching[0]["core_scratch_nbytes"].as_u64()
                .context("missing V4.1 TP2 draft scratch")?);
        }
        self.dspark_tp2_over(DraftArenas::native_tp2([full, scratch], capacity), rows, decode_rows, requests, lanes, width, head_mode)
    }

    /// [`Self::dspark_tp2`] over the expert arenas `experts`.
    #[allow(clippy::too_many_arguments)]
    pub fn dspark_tp2_over(&self, experts: DraftArenas, rows: u64, decode_rows: u64, requests: u64, lanes: u64,
        width: u64, head_mode: Fp8Head) -> Result<Vec<Demand>> {
        let DraftArenas { halves: [peer, home], .. } = &experts;
        self.drafter([peer, home], rows, decode_rows, requests, lanes, width, 2, head_mode)
    }
}

/// Device allocations one draft stage's routed experts own at a compiled capacity: kernel scratch and planes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DraftArenas {
    /// Whole experts on the decoder card.
    pub whole: Vec<u64>,
    /// `[peer, decoder]` of the TP2 halves; empty when the experts are whole.
    pub halves: [Vec<u64>; 2],
}
impl DraftArenas {
    /// The decoder card's BF16 rows, routes and shared expert around every stage.
    const ROOT: [u64; 4] = [10240, 12, 12, 10240];
    /// FP8 K32 input and routes the peer card receives.
    const PEER: [u64; 3] = [5280, 12, 12];

    fn root_planes(rows: u64) -> [u64; 4] {
        [
            cuteafd_core::aligned_device::aligned_64k_backing_bytes_u64(rows * Self::ROOT[0]),
            rows * Self::ROOT[1],
            rows * Self::ROOT[2],
            rows * Self::ROOT[3],
        ]
    }
    fn peer_planes(rows: u64) -> [u64; 3] {
        [
            cuteafd_core::aligned_device::aligned_64k_backing_bytes_u64(rows * Self::PEER[0]),
            rows * Self::PEER[1],
            rows * Self::PEER[2],
        ]
    }

    /// EXL3 experts at `rows` compiled rows. `whole` and `half` are what one card's experts own: the package
    /// workspace and one FP32 sum per token (`Exl3Tp2::workspace_bytes_for_selection`). The planes around them are the
    /// FP8 K32 input and routes; the decoder card adds its BF16 rows, and with halves the peer's reply, the sum and
    /// the output. The planner and the drafter's runtime budget both price from here.
    pub fn exl3(whole: Vec<u64>, half: Option<Vec<u64>>, rows: u64) -> Self {
        let wire = cuteafd_core::aligned_device::aligned_64k_backing_bytes_u64(rows * 5280);
        let whole_out = whole.iter().copied()
            .chain(Self::root_planes(rows))
            .chain([wire, rows * 10240])
            .collect();
        let halves = half.map_or_else(Default::default, |half| [
            half.iter().copied().chain(Self::peer_planes(rows)).collect(),
            half.iter().copied()
                .chain(Self::root_planes(rows))
                .chain([wire, rows * 5120 * 4, rows * 10240, rows * 10240])
                .collect(),
        ]);
        Self { whole: whole_out, halves }
    }
    /// The native kernel's scratch, its staged rows and routes, the shared expert and the output.
    fn native_whole(scratch: u64, rows: u64) -> Vec<u64> {
        std::iter::once(scratch).chain(planes(rows, &[10240, 12, 12, 10240, 10240])).collect()
    }
    fn native_tp2([full, half]: [u64; 2], rows: u64) -> Self {
        let wire = cuteafd_core::aligned_device::aligned_64k_backing_bytes_u64(rows * 5280);
        Self { whole: Self::native_whole(full, rows),
            halves: [std::iter::once(half).chain(Self::peer_planes(rows)).collect(),
                std::iter::once(half).chain(Self::root_planes(rows))
                    .chain([wire, rows * 3 * 5120 * 4, rows * 10240]).collect()] }
    }
}

/// The compiled draft capacity one lane's live rows select.
pub fn draft_capacity(requests: u64, lanes: u64, width: u64) -> Result<u64> {
    ensure!(requests > 0 && matches!(lanes, 1 | 2) && matches!(width, 5 | 7), "invalid V4.1 draft owners");
    let live = cuteafd_core::v41_draft_members(requests.div_ceil(lanes) as usize, width as usize) as u64 * width;
    let (legacy, wide) = (cuteafd_core::V41_DRAFT_LEGACY_ROWS as u64, cuteafd_core::V41_DRAFT_WIDE_ROWS as u64);
    Ok([16, 40, legacy].into_iter().find(|&rows| live <= rows).unwrap_or(wide))
}

/// Kernel scratch of the native MXFP4 draft experts at `capacity`.
fn native_draft_scratch(experts: &Value, capacity: u64) -> Result<u64> {
    ensure!(experts["role"].as_str() == Some("coordinator"), "dSpark expert manifest role mismatch");
    ensure!(experts["input_format"].as_str() == Some("bf16"),
        "dSpark owner inventory requires the native BF16 coordinator input");
    for (key, expected) in [("hidden", 5120), ("intermediate", 2304),
        ("kernel_intermediate", 2304), ("experts", 128), ("topk", 3)] {
        ensure!(experts["geometry"][key].as_u64() == Some(expected), "dSpark expert geometry mismatch: {key}");
    }
    let variants = experts["variants"].as_array().context("missing dSpark expert variants")?;
    let matching: Vec<_> = variants.iter().filter(|v|
        v.get("requested_rows").unwrap_or(&v["capacity_rows"]).as_u64() == Some(capacity)).collect();
    ensure!(matching.len() == 1, "missing or duplicate dSpark expert capacity {capacity}");
    matching[0]["core_scratch_nbytes"].as_u64().context("missing dSpark expert scratch")
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    #[test]
    fn fitq_decode_stripes_share_only_the_compiled_workspace() -> Result<()> {
        use cuteafd_ffi::dense_trellis::fitq_a8_decode_scratch_bytes;
        let bytes = fitq_a8_decode_scratch_bytes(64, 5120, 2304)?;
        let second = fitq_a8_decode_scratch_bytes(64, 1280, 32768)?;
        for rows in [1, 64, 65, 128] {
            let mut layout = ProjectionScratchLayout::for_a8_decode(rows, 1280, bytes)?;
            layout.merge(&ProjectionScratchLayout::for_a8_decode(rows, 32768, second)?)?;
            let storage = layout.storage()?;
            assert_eq!(storage.owners.len(), 2);
            assert_eq!(storage.owners["a8_decode"], bytes.max(second));
            assert_eq!(storage.owners["accumulator"], rows * 32768 * 4);
            assert_eq!(layout.packed_rotated_first_bytes()?, bytes.max(second) + rows * 32768 * 4);
        }
        Ok(())
    }

    fn total(requests: &[u64]) -> u64 { requests.iter().sum() }
    use serde_json::json;

    fn manifest() -> Value {
        let matrices = [(5120, 1280), (1280, 32768), (32768, 8192), (8192, 5120),
            (1280, 16384), (8192, 2560), (5120, 2304), (2304, 5120), (5120, 512), (1280, 4096),
            (6144, 25600), (15360, 5120), (5120, 1152), (1152, 5120)];
        let mut variants = Vec::new();
        for (k, n) in matrices {
            let narrow = k == 5120 && matches!(n, 1280 | 512);
            for rows in [1, 16, 64, 80, 256, 1024, 4096] {
                let single_decode = narrow && matches!(rows, 1 | 16 | 80);
                variants.push(json!({
                    "capacity": rows, "input_dim": k, "output_dim": n,
                    "label": format!("matrix_{k}_{n}_{rows}"), "scratch_bytes": rows + 1,
                    "expected_m": if single_decode || (!narrow && rows <= 80) { 16 } else { rows },
                    "split_k_slices": if single_decode { 4 } else { 1 },
                    "all_rows": single_decode || (!narrow && rows <= 80),
                    "decode_only": false,
                }));
                if narrow && matches!(rows, 64 | 256) {
                    variants.push(json!({
                        "capacity": rows, "input_dim": k, "output_dim": n,
                        "label": format!("matrix_{k}_{n}_{rows}_decode"), "scratch_bytes": rows + 257,
                        "expected_m": 16, "split_k_slices": 4, "all_rows": true,
                        "decode_only": true,
                    }));
                }
            }
        }
        json!({"variants": variants})
    }

    fn experts() -> Value {
        json!({"role":"coordinator", "input_format":"bf16", "geometry":{
            "hidden":5120, "intermediate":2304, "kernel_intermediate":2304,
            "experts":128, "topk":3}, "variants": ([16, 40, 80, 256].map(|rows|
                json!({"capacity_rows":rows, "core_scratch_nbytes":rows * 7})))})
    }

    fn owner(demands: &[Demand], rank: u8, group: &str) -> u64 {
        demands.iter().find(|d| d.gpu == rank && d.group == group).unwrap().bytes
    }

    /// The planes per row around an EXL3 stage's experts, as the drafter's owners allocate them (#887 WS5a).
    #[test]
    fn exl3_draft_arenas_add_the_drafter_planes_to_each_card() {
        for rows in [1, 80, 128, 448, 1024] {
            let root_pad = cuteafd_core::aligned_device::aligned_64k_pad_u64(rows * 10240);
            let wire_pad = cuteafd_core::aligned_device::aligned_64k_pad_u64(rows * 5280);
            let whole = DraftArenas::exl3(vec![7_000], None, rows);
            assert_eq!(
                (total(&whole.whole), whole.halves),
                (7_000 + rows * 36_024 + root_pad + wire_pad, Default::default())
            );
            assert_eq!(
                DraftArenas::exl3(vec![7_000], Some(vec![5_000]), rows).halves.map(|half| total(&half)),
                [5_000 + rows * 5_304 + wire_pad, 5_000 + rows * 66_744 + root_pad + wire_pad]
            );
        }
    }

    /// Every dense matrix of a layer and a drafter stage in EXL3.
    pub fn exl3_core() -> super::super::weight_layout::CoreModules {
        use cuteafd_loader_placement::formats::trellis_core::{CoreProjection, CoreSplit};
        let slices = |prefix: &str| (0..8).map(|slice| (format!("{prefix}.wo_a.slice.{slice}"), [1024, 4096], CoreSplit::Whole)).collect::<Vec<_>>();
        let block = |prefix: &str| [("attn.wq_a", [1280, 5120], CoreSplit::Whole), ("attn.wq_b", [32768, 1280], CoreSplit::Whole),
            ("attn.wkv", [512, 5120], CoreSplit::Whole), ("attn.wo_b", [5120, 8192], CoreSplit::Whole),
            ("ffn.shared_experts.w1", [2304, 5120], CoreSplit::Output), ("ffn.shared_experts.w2", [5120, 2304], CoreSplit::Input)]
            .map(|(name, shape, split)| (format!("{prefix}.{name}"), shape, split)).into_iter().chain(slices(&format!("{prefix}.attn")))
            .collect::<Vec<_>>();
        block("layers.0").into_iter().chain(block("mtp.0")).chain([
            ("layers.2.attn.indexer.wq_b".into(), [4096, 1280], CoreSplit::Whole),
            ("mtp.0.main_proj".into(), [5120, 15360], CoreSplit::Whole), ("head".into(), [129280, 5120], CoreSplit::Whole)])
            .map(|(stem, shape, split)| {
                let bits = if stem == "head" || stem.contains(".indexer.") { 6 } else if stem.starts_with("mtp.") { 4 } else { 5 };
                (stem.clone(), CoreProjection { stem, shape, stored_outputs: shape[0], bits,
                    codebook: cuteafd_loader_io::Exl3Codebook::Mul1, split, source_bytes: 0 })
            }).collect()
    }

    /// Every owner swaps its FP8 kernels' scratch and scalar for the one scratch its EXL3 matrices share, with the counters
    /// beside it. The drafter's three stages share theirs per lane.
    #[test]
    fn every_owner_charges_one_exl3_scratch() -> Result<()> {
        let manifest = manifest();
        let native = NativePrograms::new(&manifest, 188)?;
        let exl3 = NativePrograms::new(&manifest, 188)?.with_core(&exl3_core(), true, 64)?;
        let dense = |k, n, bits, side| Matrix::Dense { k, n, bits, side, f32: false };
        let charged = |matrices: &[Matrix], rows| v41_routes::owner_bytes(matrices, rows, 188).unwrap().iter().sum::<usize>() as i64;
        // Every owner here of up to 128 rows decodes, every wider one prefills.
        let shared = |matrices: &[Matrix], rows: u64| charged(matrices, Rows::of(rows as usize, if rows <= 128 { Step::Decode } else { Step::Prefill }, DecodePrograms::Fused));
        let fp8 = |matrices: &[(u64, u64)], rows: u64| matrices.iter().map(|&(k, n)| native.scratch(rows, k, n).unwrap() as i64).sum::<i64>();
        let (query, output) = ([dense(5120, 1280, 5, 1), dense(1280, 32768, 5, 1)], [Matrix::WoA { bits: 5 }, dense(8192, 5120, 5, 1)]);
        let ffn = [dense(5120, 2304, 5, 1), dense(2304, 5120, 5, 1)];
        for ranks in [1, 2] {
            let lanes = |programs: &NativePrograms| programs.decode_lanes(64, 1, ranks, Fp8Head::Packed, false);
            let slots = |programs: &NativePrograms| programs.prefill_slots(4096, 2048, 64, ranks, 2, 16, Fp8Head::Packed, false);
            let draft = |programs: &NativePrograms| programs.dspark_over(&[], 2048, 64, 16, 1, 5, ranks, Fp8Head::Packed);
            let grown = |demands: &dyn Fn(&NativePrograms) -> Result<Vec<Demand>>, rank, group: &str| -> Result<i64> {
                Ok(owner(&demands(&exl3)?, rank, group) as i64 - owner(&demands(&native)?, rank, group) as i64)
            };
            for rank in 0..ranks as u8 {
                for (rows, group, demands) in [(64, "lane 0", &lanes as &dyn Fn(&NativePrograms) -> Result<Vec<Demand>>), (2048, "prefill slots", &slots)] {
                    let mut own = shared(&query, rows) + shared(&output, rows) - fp8(&[(5120, 1280), (1280, 32768), (32768, 8192), (8192, 5120)], rows) - 8;
                    if rows == 64 { own += fp8(&[(5120, 1280)], 64) - native.decode_scratch(64, 5120, 1280)? as i64; }
                    if ranks == 1 { own += shared(&ffn, rows) - fp8(&SHARED_FFN, rows) - 4; }
                    assert_eq!(grown(demands, rank, &format!("{group} {}", if rows == 64 { "backbone" } else { "lane" }))?, own, "{ranks} RTX {group}");
                    assert_eq!(grown(demands, rank, &format!("{group} index"))?,
                        shared(&[dense(1280, 4096, 6, 1)], rows) - fp8(&[(1280, 4096)], rows) - 4, "{ranks} RTX {group} index");
                    let window = |scratch: Option<u64>| crate::serving_capacity::v41_workspace::window(if rows == 64 { 64 } else { 4096 }, rows as usize,
                        &(0..40 / ranks).collect::<Vec<_>>(), scratch.map(|bytes| bytes as usize)).map(|layout| layout.bytes() as i64);
                    let scratch = if rows == 64 { native.decode_scratch(64, 5120, 512)? } else { native.scratch(rows, 5120, 512)? };
                    assert_eq!(grown(demands, rank, &format!("{group} cache producers"))?,
                        window(None)? + shared(&[dense(5120, 512, 5, 1)], rows) - window(Some(scratch))?, "{ranks} RTX {group} window");
                }
            }
            let rows = draft_capacity(16, 1, 5)?;
            let mtp = |matrices: &[(usize, usize)]| matrices.iter().map(|&(k, n)| dense(k, n, 4, 1)).collect::<Vec<_>>();
            let arena = |rows: u64, k: u64, n: u64, owned| -> i64 {
                native.projection(rows, k, n, owned).unwrap() as i64 - exl3.projection(rows, k, n, owned).unwrap() as i64 };
            let lane = [mtp(&[(5120, 1280), (1280, 32768), (5120, 512), (8192, 5120), (5120, 2304), (2304, 5120)]), vec![Matrix::WoA { bits: 4 }]].concat();
            let stage = fp8(&[(32768, 8192), (5120, 2304), (2304, 5120)], rows) + 8
                + [(8192, 5120), (5120, 1280), (1280, 32768), (5120, 512)].map(|(k, n)| arena(rows, k, n, true)).iter().sum::<i64>();
            assert_eq!(grown(&draft, ranks as u8 - 1, "dSpark request lanes")?, shared(&lane, rows) - 3 * stage, "{ranks} RTX drafter");
            assert_eq!(grown(&draft, ranks as u8 - 1, "dSpark main context")?, charged(&mtp(&[(15360, 5120), (5120, 512)]),
                Rows { prefill: 2048, ..Rows::lane(64, Step::Decode) })
                - arena(2048, 15360, 5120, true) - 3 * arena(2048, 5120, 512, false), "{ranks} RTX main context");
        }
        assert_eq!(total(&exl3.shared_half(2048, Step::Prefill)?) as i64, shared(&[dense(5120, 1152, 5, 1), dense(1152, 5120, 5, 2)], 2048));
        assert_eq!(total(&native.shared_half(2048, Step::Prefill)?) as i64, fp8(&[(5120, 1152), (1152, 5120)], 2048) + 16);
        // Both EXL3 heads, whole and halved, up to the widest verify step and draft lane.
        for n in [VOCAB, VOCAB / 2] {
            let head = Matrix::Dense { k: 5120, n: n as usize, bits: 6, side: 1, f32: true };
            for rows in [64, 224] {
                assert_eq!(total(&exl3.head_scratch(Fp8Head::Exl3, rows, n)?) as i64, charged(&[head], Rows::of(rows as usize, Step::Decode, DecodePrograms::Fused)));
            }
        }
        let mut mixed = exl3_core();
        mixed.retain(|stem, _| !stem.contains("wo_b"));
        assert!(NativePrograms::new(&manifest, 188)?.with_core(&mixed, true, 64)?.attention_output(64, 64, Step::Decode).is_err(), "half an owner in EXL3");
        Ok(())
    }

    /// Heads decode up to `V41_VOCAB_ROWS` (256) rows; the widest draft lane proposes 224. All decode widths 1..=256 run
    /// fused decode in bounded <=128-row pieces (while explicit `DecodePrograms::Exact` stays available for PR 1 comparison).
    /// A package without a program that a matrix needs is refused.
    #[test]
    fn heads_decode_every_row_and_a_package_without_a_program_is_refused() -> Result<()> {
        let draft = cuteafd_core::v41_draft_members(cuteafd_core::V41_MAX_REQUESTS, 7) * 7;
        assert!(v41_routes::DECODE_ROWS < draft && draft <= cuteafd_core::V41_VOCAB_ROWS);
        let manifest = manifest();
        for sms in [170, 188] {
            let exl3 = NativePrograms::new(&manifest, sms)?.with_core(&exl3_core(), true, 128)?;
            let own = exl3.own_programs()?;
            for n in [VOCAB, VOCAB / 2] {
                let [head] = exl3.exl3(false, &[(5120, n)])?.context("head")?[..] else { anyhow::bail!("one head per width") };
                let fused = head.fused_decode_program().expect("fused decode head program");
                assert!(own.contains(&fused));
                for rows in [1, 64, v41_routes::FUSED_DECODE_ROWS, 129, draft, 255, cuteafd_core::V41_VOCAB_ROWS] {
                    let decode = Rows::lane(rows, Step::Decode);
                    assert!(head.exact_scratch(decode)?.is_none() && head.programs(decode, sms as usize).contains(&fused));
                    assert!(head.scratch_bytes(decode, sms as usize)? <= head.scratch_bytes(Rows::lane(v41_routes::FUSED_DECODE_ROWS, Step::Decode), sms as usize)?);
                    if rows >= v41_routes::FUSED_DECODE_ROWS {
                        assert_eq!(head.scratch_bytes(decode, sms as usize)?, head.scratch_bytes(Rows::lane(v41_routes::FUSED_DECODE_ROWS, Step::Decode), sms as usize)?);
                    }
                    let exact = Rows::of(rows, Step::Decode, DecodePrograms::Exact);
                    assert!(head.exact_scratch(exact)?.is_some() && head.programs(exact, sms as usize).is_empty());
                }
            }
            assert_eq!(own.iter().filter(|name| name.ends_with("_f32")).count(), 2, "the vocabulary only decodes: {own:?}");
            let mut base_policies = Vec::new();
            let mut base_entries = Vec::new();
            let mut seen_shapes = std::collections::BTreeSet::new();
            let int = |count: usize| vec![json!({"type": "int32"}); count];
            let ptrs = |names: &[&str]| names.iter().map(|name| json!({"name": name})).collect::<Vec<_>>();
            for layout in exl3.trellis.values().flatten() {
                let Matrix::Dense { k, n, bits, side, f32 } = Matrix::of(layout)? else { continue };
                let codebook = layout.codebook.marker();
                if !seen_shapes.insert((k, n, side, bits, codebook, f32)) { continue; }
                let idx = seen_shapes.len();
                let dtype = if f32 { "f32" } else { "bf16" };
                let stem = |step: &str| format!("{step}_{idx}_{dtype}");
                base_entries.push(json!({"name": format!("dense_trellis_k6_{}", stem("in")), "capacity_rows": 4096,
                    "pointers": ptrs(&["input", "suh", "rotated", "input_block_scales"]), "scalars": int(2),
                    "scratch_bytes_at_capacity": {},
                    "geometry": {"features": k, "input_dtype": "bf16", "output_dtype": "bf16", "max_rows": 4096}}));
                base_entries.push(json!({"name": format!("dense_trellis_k6_{}", stem("core")), "capacity_rows": 4096,
                    "pointers": ptrs(&["rotated_inputs", "payload", "input_block_scales", "partial", "output"]), "scalars": int(3),
                    "scratch_bytes_at_capacity": {"partial": 4096 * k.div_ceil(1024) * n * 4},
                    "geometry": {"abi_version": 1, "input_features": k, "output_features": n, "bits": bits, "codebook": codebook,
                        "sharded_side": side, "rotation_count": 1, "max_rows": 4096, "split_k_blocks": 8,
                        "splits": k.div_ceil(1024), "input_dtype": "bf16", "ctas_per_sm": 4}}));
                base_entries.push(json!({"name": format!("dense_trellis_k6_{}", stem("out")), "capacity_rows": 4096,
                    "pointers": ptrs(&["input", "svh", "output"]), "scalars": int(2), "scratch_bytes_at_capacity": {},
                    "geometry": {"features": n, "output_dtype": dtype, "max_rows": 4096}}));
                base_policies.push(json!({"shape": format!("g{idx}"), "input_features": k, "output_features": n,
                    "sharded_side": side, "bits": bits, "codebook": codebook,
                    "native_input": stem("in"), "native_program": stem("core"), "output_program": stem("out")}));
            }
            let entry_for = |name: &str, cap: Option<u64>, exact_cap: Option<u64>| {
                let mut entry = json!({"name": format!("dense_trellis_k6_{name}")});
                if name.starts_with("v41_mul1_decode_") {
                    if let Some(c) = cap { entry["capacity_rows"] = json!(c); }
                    if let Some(ec) = exact_cap { entry["geometry"] = json!({"exact_row_cap": ec}); }
                }
                entry
            };
            let cap = v41_routes::FUSED_DECODE_ROWS as u64;
            let build_pkg = |without: &str, override_name: Option<&str>, bad_cap: Option<u64>, bad_exact: Option<u64>| {
                let mut programs = base_entries.clone();
                programs.extend(own.iter().filter(|name| *name != without).map(|name| {
                    if override_name == Some(name.as_str()) {
                        entry_for(name, bad_cap, bad_exact)
                    } else {
                        entry_for(name, Some(cap), Some(cap))
                    }
                }));
                json!({"families": {"dense_trellis_k6": {"abi_version": 1, "v41_programs": own, "row_policies": base_policies}},
                    "programs": programs})
            };
            let complete = build_pkg("", None, None, None);
            assert!(cuteafd_ffi::v41_core::missing(&complete, &own)?.is_empty());
            exl3.require_trellis_programs(&complete)?;
            for name in &own {
                let error = format!("{:#}", exl3.require_trellis_programs(&build_pkg(name, None, None, None)).unwrap_err());
                assert!(error.contains(name), "{error}");
            }
            // Keeping every program name but supplying legacy 64-row fused metadata on the complete fixture must fail placement.
            let fused_head = exl3.exl3(false, &[(5120, VOCAB)])?.context("head")?[0]
                .fused_decode_program()
                .expect("fused decode head program");
            for (bad_cap, bad_exact) in [(Some(64), Some(64)), (Some(64), Some(cap)), (Some(cap), Some(64)), (None, None)] {
                let stale = build_pkg("", Some(&fused_head), bad_cap, bad_exact);
                let error = format!("{:#}", exl3.require_trellis_programs(&stale).unwrap_err());
                assert!(error.contains(&fused_head) && error.contains("capacity_rows=128"), "{error}");
            }
        }
        Ok(())
    }

    /// A real export missing just the V4.1 inverse-RoPE quantizer still serves A16.
    /// Generic MUL1 INT8 programs alone must never qualify that package for A8.
    #[test]
    fn real_export_requires_the_dense_int8_wo_a_quantizer() -> Result<()> {
        let Some(path) = std::env::var_os("CUTEAFD_DEPLOYMENT_TEST_PROGRAMS").filter(|p| !p.is_empty()) else {
            return Ok(());
        };
        let mut package: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        let quant = "v41_wo_a_quant_a8";
        let full = format!("{}{quant}", cuteafd_ffi::v41_core::PREFIX);
        let manifest = manifest();
        let core = exl3_core();
        let owners = NativePrograms::new(&manifest, 188)?.with_core(&core, true, 64)?;
        let int8 = NativePrograms::new(&manifest, 188)?.with_core(&core, true, 64)?
            .with_prefill_precision(v41_routes::Precision::A8);
        let entries = package["programs"].as_array().context("programs")?;
        if entries.iter().any(|entry| entry["name"] == full) {
            int8.require_trellis_programs(&package)?;
        }
        package["programs"].as_array_mut().unwrap().retain(|entry| entry["name"] != full);
        package["families"]["dense_trellis_k6"]["v41_programs"].as_array_mut().context("v41_programs")?
            .retain(|stem| stem != quant);
        owners.require_trellis_programs(&package)?;
        let refused = int8.require_trellis_programs(&package).unwrap_err();
        assert!(format!("{refused:#}").contains(quant), "{refused:#}");
        Ok(())
    }

    #[test]
    fn dense_int8_prices_its_own_programs_and_keeps_decode_unchanged() -> Result<()> {
        let manifest = manifest();
        let mut a8 = std::collections::BTreeSet::new();
        for (sms, bits) in [(170, 3), (188, 4)] {
            let mut core = exl3_core();
            for (_, module) in core.iter_mut().filter(|(stem, _)| stem.starts_with("mtp.")) { module.bits = bits; }
            let base = NativePrograms::new(&manifest, sms)?.with_core(&core, true, 64)?;
            let decode = base.attention_output(64, 64, Step::Decode)?;
            let a16 = base.attention_output(2048, 2048, Step::Prefill)?;
            let int8 = base.with_prefill_precision(v41_routes::Precision::A8);
            assert_eq!(decode, int8.attention_output(64, 64, Step::Decode)?);
            let planned = int8.attention_output(2048, 2048, Step::Prefill)?;
            assert_ne!(planned[..2], a16[..2]);
            assert_eq!(planned[2..], a16[2..]);
            let matrices = [Matrix::WoA { bits: 5 }, Matrix::Dense { k: 8192, n: 5120, bits: 5, side: 1, f32: false }];
            let rows = Rows::lane(2048, Step::Prefill).with_prefill_precision(v41_routes::Precision::A8);
            assert_eq!(planned[..2], v41_routes::owner_bytes(&matrices, rows, sms as usize)?.map(|v| v as u64));
            let names = int8.own_programs()?;
            assert!(!names.iter().any(|name| name.contains("_a16_") || name.contains("unpacked")));
            a8.extend(names.into_iter().filter(|name| name.contains("_a8")));
        }
        assert_eq!(a8, "v41_h128_quant_a8 v41_wo_a_quant_a8 v41_prefill_a8_k5_wo_a
            v41_prefill_a8_k3_s1_bf16 v41_prefill_a8_k4_s1_bf16 v41_prefill_a8_k5_s1_bf16
            v41_prefill_a8_k5_s2_bf16 v41_prefill_a8_k6_s1_bf16".split_whitespace().map(String::from).collect());
        Ok(())
    }

    /// What the two checkpoints (K4 and K3 drafter) need together is what the dense exporter states, name by name:
    /// `test_v41s_own_programs_are_stated_and_compiled_on_sm120_only` holds the same two lists. The default stays A16.
    #[test]
    fn the_checkpoints_need_exactly_the_exported_programs() -> Result<()> {
        let manifest = manifest();
        let mut needed = std::collections::BTreeSet::new();
        for (sms, draft_bits) in [(170, 4), (170, 3), (188, 4), (188, 3)] {
            let mut core = exl3_core();
            for (_, module) in core.iter_mut().filter(|(stem, _)| stem.starts_with("mtp.")) { module.bits = draft_bits; }
            needed.extend(NativePrograms::new(&manifest, sms)?.with_core(&core, true, 64)?.own_programs()?);
        }
        assert_eq!(needed, "
            v41_mul1_decode_k3_s1_i1280_o32768_bf16 v41_mul1_decode_k3_s1_i15360_o5120_bf16 v41_mul1_decode_k3_s1_i2304_o5120_bf16
            v41_mul1_decode_k3_s1_i5120_o1280_bf16 v41_mul1_decode_k3_s1_i5120_o2304_bf16 v41_mul1_decode_k3_s1_i5120_o512_bf16
            v41_mul1_decode_k3_s1_i8192_o5120_bf16 v41_mul1_decode_k4_s1_i1280_o32768_bf16 v41_mul1_decode_k4_s1_i15360_o5120_bf16
            v41_mul1_decode_k4_s1_i2304_o5120_bf16 v41_mul1_decode_k4_s1_i5120_o1280_bf16 v41_mul1_decode_k4_s1_i5120_o2304_bf16
            v41_mul1_decode_k4_s1_i5120_o512_bf16 v41_mul1_decode_k4_s1_i8192_o5120_bf16 v41_mul1_decode_k5_s1_i1280_o32768_bf16
            v41_mul1_decode_k5_s1_i2304_o5120_bf16 v41_mul1_decode_k5_s1_i5120_o1152_bf16 v41_mul1_decode_k5_s1_i5120_o1280_bf16
            v41_mul1_decode_k5_s1_i5120_o2304_bf16 v41_mul1_decode_k5_s1_i5120_o512_bf16 v41_mul1_decode_k5_s1_i8192_o5120_bf16
            v41_mul1_decode_k5_s2_i1152_o5120_bf16 v41_mul1_decode_k6_s1_i1280_o4096_bf16 v41_mul1_decode_k6_s1_i5120_o129280_f32
            v41_mul1_decode_k6_s1_i5120_o64640_f32
            v41_h128_ingress_bf16 v41_mul1_unpack_k3_s1 v41_mul1_unpack_k4_s1 v41_mul1_unpack_k5_s1 v41_mul1_unpack_k5_s2 v41_mul1_unpack_k6_s1
            v41_prefill_a16_k3_s1_bf16 v41_prefill_a16_k4_s1_bf16 v41_prefill_a16_k5_s1_bf16 v41_prefill_a16_k5_s2_bf16 v41_prefill_a16_k5_wo_a
            v41_prefill_a16_k6_s1_bf16 v41_prefill_unpacked_bf16 v41_staged_ingress v41_wo_a_decode_k3_s8 v41_wo_a_decode_k4_s8 v41_wo_a_decode_k5_s8
            v41_wo_a_ingress_bf16 v41_wo_a_staged_ingress
            ".split_whitespace().map(String::from).collect());
        Ok(())
    }

    /// Real V4.1 EXL3 owners across decode row budgets `8, 64, 65, 128, 129, 255, 256`: all select fused decode in
    /// bounded `<=128`-row pieces with exact scratch, non-zero dedicated counters, and cap-128 scratch ceiling on wide
    /// `129/255/256` servers.
    #[test]
    fn fused_decode_owners_cover_8_to_256_decode_rows_in_bounded_128_row_pieces() -> Result<()> {
        let manifest = manifest();
        let sms = 188usize;
        let native = NativePrograms::new(&manifest, sms as u32)?;
        let dense = |k, n, bits, side, f32| Matrix::Dense { k, n, bits, side, f32 };
        let query = [dense(5120, 1280, 5, 1, false), dense(1280, 32768, 5, 1, false)];
        let output = [Matrix::WoA { bits: 5 }, dense(8192, 5120, 5, 1, false)];
        let ffn = [dense(5120, 2304, 5, 1, false), dense(2304, 5120, 5, 1, false)];
        let ffn_half = [dense(5120, 1152, 5, 1, false), dense(1152, 5120, 5, 2, false)];
        let window_m = [dense(5120, 512, 5, 1, false)];
        let index_m = [dense(1280, 4096, 6, 1, false)];
        let main_ctx_m = [dense(15360, 5120, 4, 1, false), dense(5120, 512, 4, 1, false)];
        let head_m = |ranks| [dense(5120, (VOCAB / ranks as u64) as usize, 6, 1, true)];
        let owner_sum = |mats: &[Matrix], rows: u64| -> Result<u64> {
            Ok(v41_routes::owner_bytes(mats, Rows::lane(rows as usize, Step::Decode), sms)?.into_iter().sum::<usize>() as u64)
        };

        for rows in [8u64, 64, 65, 128, 129, 255, 256] {
            let exl3 = NativePrograms::new(&manifest, sms as u32)?.with_core(&exl3_core(), true, rows)?;
            let decode = Rows::lane(rows as usize, Step::Decode);
            for mats in [&query[..], &output[..], &ffn[..], &ffn_half[..], &window_m[..], &index_m[..], &main_ctx_m[..]] {
                let cnt = v41_routes::fused_decode_counter_bytes(mats, decode);
                assert!(cnt > 0, "rows={rows} {mats:?} must allocate fused-decode counters");
                assert_eq!(v41_routes::fixed_bytes(mats, decode, sms), v41_routes::fused_decode_counters_offset(sms) + cnt);
                for &m in mats {
                    if matches!(m, Matrix::Dense { .. }) {
                        assert!(m.uses_fused_decode(decode) && m.exact_scratch(decode)?.is_none());
                        assert_eq!(m.piece(decode), (rows as usize).min(v41_routes::FUSED_DECODE_ROWS));
                    }
                }
                if rows > v41_routes::FUSED_DECODE_ROWS as u64 {
                    assert_eq!(owner_sum(mats, rows)?, owner_sum(mats, v41_routes::FUSED_DECODE_ROWS as u64)?,
                        "rows={rows} {mats:?} wide decode must reuse cap=128 scratch+counters");
                }
            }
            for ranks in [1usize, 2] {
                let exl3_lanes = exl3.decode_lanes(rows, 1, ranks, Fp8Head::Exl3, false)?;
                let native_lanes = native.decode_lanes(rows, 1, ranks, Fp8Head::Off, false)?;
                let fp8 = |mats: &[(u64, u64)]| -> Result<i64> {
                    mats.iter().try_fold(0i64, |sum, &(k, n)| Ok(sum + native.scratch(rows, k, n)? as i64))
                };
                for rank in 0..ranks as u8 {
                    let mut expected_backbone_delta = owner_sum(&query, rows)? as i64
                        + owner_sum(&output, rows)? as i64
                        - fp8(&[(1280, 32768), (32768, 8192), (8192, 5120)])?
                        - native.decode_scratch(rows, 5120, 1280)? as i64 - 8;
                    if ranks == 1 {
                        expected_backbone_delta += owner_sum(&ffn, rows)? as i64 - fp8(&SHARED_FFN)? - 4;
                    }
                    assert_eq!(
                        owner(&exl3_lanes, rank, "lane 0 backbone") as i64
                            - owner(&native_lanes, rank, "lane 0 backbone") as i64,
                        expected_backbone_delta,
                        "rows={rows} ranks={ranks} rank={rank} backbone"
                    );
                    assert_eq!(
                        owner(&exl3_lanes, rank, "lane 0 index") as i64
                            - owner(&native_lanes, rank, "lane 0 index") as i64,
                        owner_sum(&index_m, rows)? as i64 - native.scratch(rows, 1280, 4096)? as i64 - 4,
                        "rows={rows} ranks={ranks} rank={rank} index"
                    );
                    let window_base = |scratch: Option<u64>| crate::serving_capacity::v41_workspace::window(
                        rows as usize, rows as usize, &(0..40 / ranks).collect::<Vec<_>>(), scratch.map(|b| b as usize),
                    ).map(|l| l.bytes() as i64);
                    let wkv_fp8 = native.decode_scratch(rows, 5120, 512)?;
                    assert_eq!(
                        owner(&exl3_lanes, rank, "lane 0 cache producers") as i64
                            - owner(&native_lanes, rank, "lane 0 cache producers") as i64,
                        window_base(None)? + owner_sum(&window_m, rows)? as i64 - window_base(Some(wkv_fp8))?,
                        "rows={rows} ranks={ranks} rank={rank} cache producers"
                    );
                    assert_eq!(
                        owner(&exl3_lanes, rank, "lane 0 target head")
                            - owner(&native_lanes, rank, "lane 0 target head"),
                        owner_sum(&head_m(ranks), rows)?,
                        "rows={rows} ranks={ranks} rank={rank} target head"
                    );
                }
                assert_eq!(total(&exl3.head_scratch(Fp8Head::Exl3, rows, VOCAB / ranks as u64)?), owner_sum(&head_m(ranks), rows)?);
            }
            assert_eq!(total(&exl3.shared_half(rows, Step::Decode)?), owner_sum(&ffn_half, rows)?);
            let exl3_main = total(&exl3.main_context(decode)?);
            let native_main = total(&native.main_context(decode)?);
            let arena_delta = (native.projection(rows, 15360, 5120, true)? as i64 - exl3.projection(rows, 15360, 5120, true)? as i64)
                + 3 * (native.projection(rows, 5120, 512, false)? as i64 - exl3.projection(rows, 5120, 512, false)? as i64);
            assert_eq!(exl3_main as i64 - native_main as i64, owner_sum(&main_ctx_m, rows)? as i64 - arena_delta, "rows={rows} main_context");
        }
        // Verify exact head owner savings at DECODE_ROWS=128 vs explicit Exact decode:
        // TP1 head: 398,524,672 + 776 -> 1,376,512 + 1,028 (-397,147,908 B = -378.75 MiB);
        // TP2 head: 199,950,592 + 776 -> 67,567,616 + 130,304 (-132,253,448 B = -126.13 MiB/rank).
        for (ranks, expected_fused_scratch, expected_exact_scratch) in [
            (1usize, 1_310_976usize, 398_459_136usize),
            (2usize, 67_502_080usize, 199_885_056usize),
        ] {
            let head = head_m(ranks);
            let fused = v41_routes::owner_bytes(&head, Rows::lane(128, Step::Decode), sms)?;
            let exact = v41_routes::owner_bytes(&head, Rows::of(128, Step::Decode, DecodePrograms::Exact), sms)?;
            assert_eq!(v41_routes::scratch_bytes(&head, Rows::lane(128, Step::Decode), sms)?, expected_fused_scratch);
            assert_eq!(v41_routes::scratch_bytes(&head, Rows::of(128, Step::Decode, DecodePrograms::Exact), sms)?, expected_exact_scratch);
            assert!(fused[0] < exact[0], "TP{ranks} head fused scratch must be smaller than exact");
        }
        Ok(())
    }

    #[test]
    fn blas_pools_follow_compressors_and_decoder_markov_not_lanes() -> Result<()> {
        use cuteafd_loader_placement::placement::planner::serving::BlasHead;
        for ranks in [1, 2] {
            for head in [BlasHead::Native, BlasHead::Gemm, BlasHead::TensorLt] {
                let target = blas_owners(ranks, head, false)?;
                assert_eq!(target.len(), ranks);
                assert!(target.iter().all(|owner| owner.lt && owner.gemm == head.gemm()));
                let draft = blas_owners(ranks, head, true)?;
                assert_eq!(draft.len(), ranks + 1);
                assert_eq!(draft.last().unwrap().location, cuteafd_loader_placement::placement::planner::Location::coordinator((ranks - 1) as u8));
                assert!(draft.last().unwrap().gemm);
            }
        }
        Ok(())
    }

    #[test]
    fn packed_push_source_coexists_with_all_load_owners_on_each_gpu() -> Result<()> {
        use cuteafd_loader_placement::{placement::planner::Lifetime, placement::planner::Phase};
        use cuteafd_loader_placement::serving_capacity::WeightArenaLayout;
        assert!(packed_head_load_owners(&[])?.is_empty());
        for ranks in [1, 2] {
            let layouts = (0..ranks).map(|rank| WeightArenaLayout::new(format!("v41/target/gpu{rank}"),
                super::super::weight_layout::head_requests(129280 / ranks, Fp8Head::Packed)?))
                .collect::<Result<Vec<_>>>()?;
            let owners = packed_head_load_owners(&layouts)?;
            assert_eq!(owners.len(), ranks);
            for (rank, owner) in owners.iter().enumerate() {
                assert_eq!(owner.location, cuteafd_loader_placement::placement::planner::Location::coordinator(rank as u8));
                assert_eq!(owner.bytes, (129280 / ranks * 10240) as u64);
                assert_eq!(owner.resident, 0);
                assert_eq!(owner.category, Category::Staging);
                assert_eq!(owner.lifetime, Lifetime { first: Phase::Load, last: Phase::Load });
                assert!(layouts[rank].view("head.bf16").is_none());
            }
        }
        Ok(())
    }

    #[test]
    fn vocabulary_phase_charges_only_the_resident_weights_before_any_lane() -> Result<()> {
        let demand = |group: &str, bytes| Demand::new(0, Category::Workspace, group, bytes, Basis::Formula);
        let weights = vec![demand("attention", 100), demand("engram-projections", 20),
            demand("embedding", 50), demand("lm_head", 300), demand("norm", 10)];
        let target = vec![demand("lane 0 backbone", 40), demand("lane 0 engram", 30),
            demand("lane 0 window batch table", 5), demand("lane 0 target head", 60),
            demand("lane 0 target taps", 70), demand("lane 1 backbone", 80)];
        let _ = (&weights, &target);
        // The whole target arena exists before the head converts; only the
        // mode's transient source sits beside it. Lanes and slots come after.
        let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("v41/target/gpu0",
            [("head.fp8.payload".to_string(), 3 << 20), ("norm.weight".to_string(), 10)])?;
        for (head, transient) in [(Fp8Head::All, 16 * 10240), (Fp8Head::Off, 0), (Fp8Head::Draft, 0),
            (Fp8Head::Packed, 129280 * 10240)] {
            let phase = vocabulary_load_phase(&arena, head)?;
            assert_eq!(phase.bytes, arena.bytes() as u64 + transient, "{head:?}");
            assert_eq!(phase.category, Category::Staging);
        }
        for ranks in 1..=cuteafd_core::MAX_SPARK_WORLD {
            assert_eq!(transport_bytes(1024, ranks)?, ranks as u64 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(1024 * 10240)?
                + 1024 * 10240);
        }
        assert!(transport_bytes(0, 4).is_err());
        assert!(transport_bytes(4097, 4).is_err());
        assert!(transport_bytes(1024, 0).is_err());
        assert!(transport_bytes(1024, cuteafd_core::MAX_SPARK_WORLD + 1).is_err());
        Ok(())
    }

    #[test]
    fn transport_backing_pads_decode_ranges_and_the_whole_prefill_reserve() -> Result<()> {
        for ranks in 1..=cuteafd_core::MAX_SPARK_WORLD {
            for decode_rows in [64, 80] {
                let decode = ranks as u64 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(decode_rows * 10240)?
                    + decode_rows * 10240;
                assert_eq!(transport_bytes(decode_rows, ranks)?, decode);
                let outputs = 3 * 2752 * 10240;
                assert_eq!(total(&transports(decode_rows, 2, 2752, ranks, 3, cuteafd_core::SparkReplyFormat::Bf16)?),
                    2 * decode + outputs + ranks as u64 * cuteafd_core::serving_capacity::spark_intake_allocation_bytes(3 * 2752 * 10240)?);
            }
        }
        Ok(())
    }

    #[test]
    fn startup_and_ready_fixture_pins_single_and_dual_allocation_order() -> Result<()> {
        use super::super::DraftInventory;
        use super::super::resident::Fp8Head;
        let demand = |gpu, group: &str, bytes| Demand::new(gpu, Category::Workspace,
            group, bytes, Basis::Formula);
        // A synthetic allocation trace, independent of the composition helper:
        // weights=170 (then the head packs), lanes and slots after it.
        let weights = vec![demand(0, "attention", 100), demand(0, "engram-projections", 20),
            demand(0, "embedding", 50), demand(0, "lm_head", 682_598_400), demand(0, "norm", 10)];
        let target = vec![demand(0, "lane 0 backbone", 40), demand(0, "lane 0 engram", 30),
            demand(0, "lane 0 window batch table", 5), demand(0, "lane 0 target head", 60),
            demand(0, "lane 0 target taps", 70), demand(0, "lane 1 backbone", 80)];
        let _ = (&weights, &target);
        let arena = cuteafd_loader_placement::serving_capacity::WeightArenaLayout::new("v41/target/gpu0",
            [("weights".to_string(), 170), ("head.fp8.payload".to_string(), 682_598_400)])?;
        let vocabulary = vocabulary_load_phase(&arena, Fp8Head::All)?;
        assert_eq!(vocabulary.bytes, arena.bytes() as u64 + 16 * 10240);
        let draft = DraftInventory { resident: 600, loading_experts: [500, 0],
            staging: [200, 0], loader_peak: [600, 0], marks: 50,
            runtime: vec![demand(0, "draft runtime", 70)], ..Default::default() };
        let mut single = TargetOwners::new(weights, target, 1, vec![200], 2)?;
        single.add_vision(demand(0, "vision", 300))?;
        let snapshots_2 = super::super::resident::prefix_arena_bytes(2, false, 1)?[0];
        // Transport already exists. Vision, target snapshots, draft runtime and
        // marks allocate after draft weights, and cannot enter this phase.
        assert_eq!(single.draft_load_phases(&draft)?[0].bytes, 682_599_765);
        assert_eq!(
            single.fixed.iter().map(|d| d.bytes).sum::<u64>(),
            682_599_365 + snapshots_2
        );
        assert!(single.fixed.iter().all(|d| d.lifetime == ItemLifetime::ReadyResident));
        assert_eq!(super::super::admission::draft_owners(&draft, 1)?.iter().map(|o| o.bytes).sum::<u64>(), 720);

        let mut dual = TargetOwners::new(vec![demand(0, "weights", 100), demand(1, "weights", 200)],
            vec![demand(0, "target", 30), demand(1, "target", 40)], 2, vec![200], 2)?;
        dual.add_vision(demand(0, "vision", 300))?;
        let split = DraftInventory { resident: 600, peer_half: 400,
            loading_experts: [500, 300], staging: [200, 150], loader_peak: [600, 400],
            ..Default::default() };
        let phases = dual.draft_load_phases(&split)?;
        // Decoder weights/lanes + draft only: later transport (200) and both
        // 64 MiB setup reserves are absent. GPU0 also has vision and snapshots.
        assert_eq!(phases.iter().map(|d| (d.gpu, d.bytes)).collect::<Vec<_>>(),
            vec![(1, 940), (0, 880 + snapshots_2)]);
        let totals = |lifetime| (0..2).map(|gpu| dual.fixed.iter()
            .filter(|d| d.gpu == gpu && d.lifetime == lifetime).map(|d| d.bytes).sum::<u64>())
            .collect::<Vec<_>>();
        assert_eq!(totals(ItemLifetime::ReadyResident), vec![430 + snapshots_2, 440]);
        assert_eq!(totals(ItemLifetime::PostReadyReserve), vec![67_108_864; 2]);
        // Renaming owners must not change their structural phase membership.
        for owner in &mut dual.fixed { owner.group = "renamed".into(); }
        assert_eq!(dual.draft_load_phases(&split)?, phases);
        assert!(TargetOwners::new(vec![demand(2, "bad", 1)], vec![], 2, vec![], 0).is_err());
        let overflow = TargetOwners::new(vec![demand(0, "overflow", u64::MAX)], vec![], 1, vec![], 0)?;
        assert!(overflow.draft_load_phases(&draft).is_err());
        Ok(())
    }

    #[test]
    fn native_manifest_uses_the_matching_artifact_layout_and_refuses_bad_json() -> Result<()> {
        let root = tempfile::tempdir()?;
        let lib = root.path().join("lib");
        let share = root.path().join("share");
        let variant = lib.join("x86-64-v4");
        std::fs::create_dir_all(&variant)?;
        std::fs::create_dir(&share)?;
        let name = "V41_FP8_AOT.json";
        assert!(native_manifest(&lib.join("native.so"), name).is_err());
        std::fs::write(share.join(name), br#"{"source":"installed"}"#)?;
        for directory in [&lib, &variant] {
            assert_eq!(native_manifest(&directory.join("native.so"), name)?["source"], "installed");
        }
        std::fs::write(lib.join(name), br#"{"source":"sealed"}"#)?;
        assert_eq!(native_manifest(&lib.join("native.so"), name)?["source"], "sealed");
        std::fs::write(lib.join(name), b"invalid")?;
        assert!(native_manifest(&lib.join("native.so"), name).is_err());
        Ok(())
    }

    #[test]
    fn encoder_suffix_admission_scales_with_boot_c_not_global_ceiling() -> Result<()> {
        let manifest = manifest();
        let programs = NativePrograms::new(&manifest, 188)?;
        for ranks in [1, 2] {
            for concurrency in [16, 33, 64] {
                let owners = programs.prefill_slots(8256, 2752, DECODE_LANE_ROWS, ranks, 3, concurrency,
                    Fp8Head::Off, ranks == 1)?;
                let expected = (2752u64.min(concurrency * 128) + concurrency * 128) * 40976;
                assert_eq!(owner(&owners, 0, "prefill slots encoder suffix"), expected);
                assert!(!owners.iter().any(|d| d.gpu != 0 && d.group.ends_with("encoder suffix")));
                if concurrency == 16 { assert_eq!(expected, 167837696); }
                if concurrency == 64 { assert_eq!(expected, 448441344); }
            }
        }
        for unit in [64, 256, 2048, 2752, 4096] {
            assert_eq!(encoder_suffix_bytes(unit, 16), (unit.min(2048) + 2048) * 40976);
            assert_eq!(packed_suffix_rows(unit, 33), unit.min(33 * 128));
            assert_eq!(packed_suffix_rows(unit, 64), unit.min(64 * 128));
        }
        Ok(())
    }

    #[test]
    fn split_projections_replace_only_full_scratch_and_share_prefill_storage() -> Result<()> {
        let mut manifest = manifest();
        for (query, output) in [(true, false), (false, true), (true, true)] {
            let split = ProjectionSplit { query, output };
            let native = NativePrograms::new(&manifest, 188)?;
            let sharded = NativePrograms::new(&manifest, 188)?.with_projections(split);
            assert!(sharded.decode_lanes(64, 1, 1, Fp8Head::Off, false).is_err());
            assert!(NativePrograms::new(&manifest, 188)?.with_core(&exl3_core(), false, 64)?
                .with_projections(split).decode_lanes(64, 1, 2, Fp8Head::Off, false).is_err());
            for lanes in [1, 2] {
                let target = |p: &NativePrograms<'_>| p.target(80, lanes, 8256, 4096, 2, 4, 16, Fp8Head::Off, false);
                let base = target(&native)?;
                let plan = target(&sharded)?;
                assert_eq!(plan.len() - base.len(), 2 * (lanes as usize + 1) * split.enabled().count());
                for gpu in 0..2 {
                    for (prefix, component, rows) in (0..lanes).map(|lane| (format!("lane {lane}"), "backbone", 80))
                        .chain(std::iter::once(("prefill slots".to_string(), "lane", 4096))) {
                        let mut removed = 0;
                        for (on, label, k, n) in [(query, "query", 1280, 32768), (output, "output", 8192, 5120)] {
                            if !on { continue; }
                            let group = format!("{prefix} TP2 {label} projection");
                            let demand = plan.iter().find(|d| d.gpu == gpu && d.group == group).unwrap();
                            let half = [native.scratch(rows, k, n / 2)?, 16, rows * k * 2, rows * n];
                            assert_eq!(demand.requests, [half.as_slice(), &half, &[rows * n * 2]].concat());
                            removed += native.scratch(rows, k, n)?;
                        }
                        let group = &format!("{prefix} {component}");
                        assert_eq!(owner(&base, gpu, group) - owner(&plan, gpu, group), removed);
                    }
                }
            }
        }
        manifest["variants"].as_array_mut().unwrap().retain(|v| v["output_dim"] != 2560);
        let native = NativePrograms::new(&manifest, 188)?;
        native.decode_lanes(64, 1, 2, Fp8Head::Off, false)?;
        assert!(native.with_projections(ProjectionSplit { query: false, output: true })
            .decode_lanes(64, 1, 2, Fp8Head::Off, false).is_err());
        Ok(())
    }

    #[test]
    fn target_is_two_decode_lanes_and_one_prefill_slot_set() -> Result<()> {
        let manifest = manifest();
        let programs = NativePrograms::new(&manifest, 188)?;
        for ranks in [1, 2] {
            let target = programs.target(80, 2, 8256, 4096, ranks, 4, 16, Fp8Head::Off, ranks == 1)?;
            for rank in 0..ranks as u8 {
                // Decode lanes are identical, private, at decode width.
                for group in ["backbone", "index", "target head"] {
                    assert_eq!(owner(&target, rank, &format!("lane 0 {group}")),
                        owner(&target, rank, &format!("lane 1 {group}")), "{group}");
                }
                // One slot set per GPU; only slot 0 allocates a verify-width target head (#911).
                assert_eq!(owner(&target, rank, "prefill slots target heads"),
                    total(&programs.head(ranks, rank as usize, Fp8Head::Off, DECODE_LANE_ROWS)?));
                assert!(owner(&target, rank, "prefill slots lane") > owner(&target, rank, "lane 0 backbone"));
            }
            // The packed arena plus one prompt suffix per request slot.
            assert_eq!(owner(&target, 0, "prefill slots encoder suffix"), (2048 + 16 * 128) * (40960 + 16));
            assert!(!target.iter().any(|d| d.gpu != 0 && d.group.ends_with("encoder suffix")));
            let small = programs.prefill_slots(256, 64, DECODE_LANE_ROWS, ranks, 2, 16, Fp8Head::Off, ranks == 1)?;
            assert_eq!(owner(&small, 0, "prefill slots encoder suffix"), (64 + 16 * 128) * (40960 + 16));
            let one = programs.prefill_slots(256, 64, DECODE_LANE_ROWS, ranks, 2, 1, Fp8Head::Off, ranks == 1)?;
            assert_eq!(owner(&one, 0, "prefill slots encoder suffix"), (64 + 128) * (40960 + 16));
            assert!(programs.prefill_slots(256, 64, DECODE_LANE_ROWS, ranks, 2, 0, Fp8Head::Off, ranks == 1).is_err());
            assert!(target.iter().all(|d| d.category == Category::Workspace));
            assert!(!target.iter().any(|d| d.group.starts_with("lane 2")), "decode lanes only");
            // Engram planes live with the gates (layers 1 and 14, GPU0 on two RTX).
            assert!(!target.iter().any(|d| d.gpu != 0 && d.group.contains("engram")));
            // The slot set's rows scale with the reserve, its scratch with the unit.
            let narrow = programs.prefill_slots(8256, 2048, DECODE_LANE_ROWS, ranks, 4, 16, Fp8Head::Off, ranks == 1)?;
            let short = programs.prefill_slots(4224, 2048, DECODE_LANE_ROWS, ranks, 4, 16, Fp8Head::Off, ranks == 1)?;
            for rank in 0..ranks as u8 {
                assert!(owner(&narrow, rank, "prefill slots lane") > owner(&short, rank, "prefill slots lane"));
            }
            let fp8 = programs.target(80, 2, 8256, 4096, ranks, 4, 16, Fp8Head::All, ranks == 1)?;
            let packed = programs.target(80, 2, 8256, 4096, ranks, 4, 16, Fp8Head::Packed, ranks == 1)?;
            let draft = programs.target(80, 2, 8256, 4096, ranks, 4, 16, Fp8Head::Draft, ranks == 1)?;
            for rank in 0..ranks as u8 {
                for group in ["lane 0 target head", "lane 1 target head"] {
                    assert_eq!(owner(&fp8, rank, group) - owner(&target, rank, group), 660992);
                    // The exact copy's GEMV packs BF16 activations unscaled: no row scales or maxima.
                    assert_eq!(owner(&packed, rank, group) - owner(&target, rank, group), 655360);
                    assert_eq!(owner(&draft, rank, group), owner(&target, rank, group));
                }
                // Only slot 0 holds a target head and its copy scratch (slots 1.. run encoder units only).
                assert_eq!(owner(&packed, rank, "prefill slots target heads")
                    - owner(&target, rank, "prefill slots target heads"), 655360);
                assert_eq!(owner(&fp8, rank, "prefill slots target heads")
                    - owner(&target, rank, "prefill slots target heads"), 660992);
                assert_eq!(owner(&draft, rank, "prefill slots target heads"),
                    owner(&target, rank, "prefill slots target heads"));
            }
        }
        assert!(programs.target(0, 2, 8256, 4096, 1, 2, 16, Fp8Head::All, false).is_err());
        assert!(programs.target(80, 2, 8256, 4097, 2, 2, 16, Fp8Head::All, false).is_err());
        assert!(programs.target(80, 2, 8256, 4096, 3, 2, 16, Fp8Head::All, false).is_err());
        assert!(programs.target(80, 2, 8256, 4096, 2, 2, 16, Fp8Head::All, true).is_err());
        assert!(programs.prefill_slots(2048, 4096, DECODE_LANE_ROWS, 1, 2, 16, Fp8Head::Off, false).is_err(), "unit wider than the reserve");
        let off = programs.target(80, 2, 8256, 4096, 1, 4, 16, Fp8Head::Off, false)?;
        let on = programs.target(80, 2, 8256, 4096, 1, 4, 16, Fp8Head::Off, true)?;
        assert_eq!(on.iter().map(|d| d.bytes).sum::<u64>() - off.iter().map(|d| d.bytes).sum::<u64>(),
            2 * window_batch_bytes(80)? + 4 * window_batch_bytes(4096)?);
        for rows in [1, 80, 256, 1024, 4096] {
            assert_eq!(window_batch_bytes(rows)?, 40 * (64 + cuteafd_core::V41_MAX_REQUESTS as u64 * 16 + 8 * rows));
        }
        assert!(window_batch_bytes(0).is_err());
        assert!(window_batch_bytes(4097).is_err());
        Ok(())
    }

    /// One decode lane charges exactly lane 0's owners, its one Spark link
    /// and its draft chain: the second lane's bytes return to the pool.
    #[test]
    fn one_decode_lane_charges_only_lane_zero() -> Result<()> {
        let manifest = manifest();
        let programs = NativePrograms::new(&manifest, 188)?;
        let sum = |demands: &[Demand], prefix: &str| demands.iter()
            .filter(|d| d.group.starts_with(prefix)).map(|d| d.bytes).sum::<u64>();
        for ranks in [1, 2] {
            let two = programs.decode_lanes(80, 2, ranks, Fp8Head::Off, ranks == 1)?;
            let one = programs.decode_lanes(80, 1, ranks, Fp8Head::Off, ranks == 1)?;
            assert!(one.iter().all(|d| d.group.starts_with("lane 0 ")), "{one:?}");
            assert_eq!(sum(&one, "lane 0 "), sum(&two, "lane 0 "));
            assert_eq!(sum(&two, "lane 1 "), sum(&two, "lane 0 "));
            let full = programs.target(80, 2, 8256, 4096, ranks, 4, 16, Fp8Head::Off, ranks == 1)?;
            let single = programs.target(80, 1, 8256, 4096, ranks, 4, 16, Fp8Head::Off, ranks == 1)?;
            assert_eq!(sum(&full, "") - sum(&single, ""), sum(&two, "lane 1 "));
            assert!(programs.decode_lanes(80, 0, ranks, Fp8Head::Off, false).is_err());
            assert!(programs.decode_lanes(80, 3, ranks, Fp8Head::Off, false).is_err());
        }
        let format = cuteafd_core::SparkReplyFormat::Bf16;
        assert_eq!(total(&transports(DECODE_LANE_ROWS, 2, 4096, 6, 2, format)?)
            - total(&transports(DECODE_LANE_ROWS, 1, 4096, 6, 2, format)?), transport_bytes(DECODE_LANE_ROWS, 6)?);
        assert!(transports(DECODE_LANE_ROWS, 0, 4096, 6, 2, format).is_err());
        // One lane drafts every request in one chain: no second main context.
        let experts = experts();
        for ranks in [1, 2] {
            let decoder = (ranks - 1) as u8;
            // A native drafter costs the same beside a quantized target; the target's own programs do not price it.
            let mut target_core = exl3_core();
            target_core.retain(|stem, _| !stem.starts_with("mtp."));
            let quantized = NativePrograms::new(&manifest, 188)?.with_core(&target_core, true, DECODE_LANE_ROWS)?;
            let draft = |programs: &NativePrograms| programs.dspark(&experts, 1024, DECODE_LANE_ROWS, 16, 1, 7, ranks, Fp8Head::Off);
            assert_eq!(draft(&quantized.native_draft())?, draft(&programs)?, "{ranks} cards");
            assert_ne!(draft(&quantized)?, draft(&programs)?, "{ranks} cards: the shapes no longer meet, and this test proves nothing");
            let one = programs.dspark(&experts, 1024, DECODE_LANE_ROWS, 16, 1, 7, ranks, Fp8Head::Off)?;
            let two = programs.dspark(&experts, 1024, DECODE_LANE_ROWS, 16, 2, 7, ranks, Fp8Head::Off)?;
            assert_eq!(owner(&two, decoder, "dSpark main context") - owner(&one, decoder, "dSpark main context"),
                total(&programs.main_context(Rows::lane(DECODE_LANE_ROWS as usize, Step::Decode))?));
            assert_eq!(owner(&one, decoder, "dSpark windows"), owner(&two, decoder, "dSpark windows"));
            // A lane is capped at the member limit.
            assert!(programs.dspark(&experts, 1024, DECODE_LANE_ROWS, cuteafd_core::V41_MAX_REQUESTS as u64 + 1, 1, 7, ranks,
                Fp8Head::Off).is_err());
            // Wider decode rows grow lane 1's main context and decode-lane owners.
            let wide_two = programs.dspark(&experts, 1024, 128, 16, 2, 7, ranks, Fp8Head::Off)?;
            assert_eq!(owner(&wide_two, decoder, "dSpark main context") - owner(&one, decoder, "dSpark main context"),
                total(&programs.main_context(Rows::lane(128, Step::Decode))?));
            let lane64 = programs.decode_lanes(64, 1, ranks, Fp8Head::Packed, ranks == 1)?;
            let lane128 = programs.decode_lanes(128, 1, ranks, Fp8Head::Packed, ranks == 1)?;
            let lane256 = programs.decode_lanes(256, 1, ranks, Fp8Head::Packed, ranks == 1)?;
            assert!(sum(&lane128, "lane 0 ") > sum(&lane64, "lane 0 "));
            assert!(sum(&lane256, "lane 0 ") > sum(&lane128, "lane 0 "));
            assert!(programs.decode_lanes(257, 1, ranks, Fp8Head::Packed, false).is_err());
        }
        Ok(())
    }

    #[test]
    fn native_seven_draft_rows_select_the_wide_capacity_before_admission() {
        for (requests, rows) in [(1, 16), (2, 16), (4, 16), (8, 40), (16, 80),
            (17, 80), (23, 256), (32, 256), (64, 256)] {
            let lanes = if requests == 1 { 1 } else { 2 };
            assert_eq!(draft_capacity(requests, lanes, 7).unwrap(), rows, "C{requests}: seven-position lanes");
        }
        // One lane carries every request's seven positions.
        for (requests, rows) in [(2, 16), (4, 40), (8, 80), (16, 256), (32, 256)] {
            assert_eq!(draft_capacity(requests, 1, 7).unwrap(), rows, "C{requests}: one seven-position lane");
        }
    }

    #[test]
    fn draft_chains_are_lane_local_but_windows_and_producers_are_shared() -> Result<()> {
        let manifest = manifest();
        let programs = NativePrograms::new(&manifest, 188)?;
        let experts = experts();
        for ranks in [1, 2] {
            let one = programs.dspark(&experts, 1024, DECODE_LANE_ROWS, 1, 1, 5, ranks, Fp8Head::Off)?;
            let two = programs.dspark(&experts, 1024, DECODE_LANE_ROWS, 2, 2, 5, ranks, Fp8Head::Off)?;
            let decoder = (ranks - 1) as u8;
            for rank in 0..ranks as u8 {
                assert_eq!(owner(&two, rank, "dSpark request lanes"),
                    2 * owner(&one, rank, "dSpark request lanes"));
            }
            assert_eq!(owner(&two, decoder, "dSpark main context")
                - owner(&one, decoder, "dSpark main context"), total(&programs.main_context(Rows::lane(DECODE_LANE_ROWS as usize, Step::Decode))?));
            assert_eq!(owner(&two, decoder, "dSpark windows")
                - owner(&one, decoder, "dSpark windows"), 3 * 128 * 528);
            let lanes_packed = programs.dspark(&experts, 1024, DECODE_LANE_ROWS, 2, 2, 5, ranks, Fp8Head::Packed)?;
            for rank in 0..ranks as u8 {
                assert_eq!(owner(&lanes_packed, rank, "dSpark request lanes") - owner(&two, rank, "dSpark request lanes"),
                    2 * programs.packed_vocabulary_scratch(5, VOCAB / ranks as u64)?);
            }
            for requests in [1, 4, 16, 17, 32, 64] {
                for width in [5, 7] {
                    let demands = programs.dspark(&experts, 1024, DECODE_LANE_ROWS, requests, 2, width, ranks, Fp8Head::All)?;
                    assert!(demands.iter().all(|d| d.category == Category::Drafter));
                    assert_eq!(owner(&demands, decoder, "dSpark windows"),
                        3 * (requests * 128 * 528 + 1024 * 1024 + cuteafd_core::V41_WRITE_DESCRIPTOR_BYTES as u64));
                }
            }
        }
        for (key, value) in [("input_format", json!("fp8")), ("role", json!("rtx_backbone"))] {
            let mut bad = experts.clone();
            bad[key] = value;
            assert!(programs.dspark(&bad, 256, DECODE_LANE_ROWS, 1, 1, 5, 1, Fp8Head::Off).is_err());
        }
        let mut bad = experts.clone();
        bad["geometry"]["kernel_intermediate"] = 2560.into();
        assert!(programs.dspark(&bad, 256, DECODE_LANE_ROWS, 1, 1, 5, 1, Fp8Head::Off).is_err());
        let mut duplicate = experts.clone();
        let variant = duplicate["variants"][0].clone();
        duplicate["variants"].as_array_mut().unwrap().push(variant);
        assert!(programs.dspark(&duplicate, 256, DECODE_LANE_ROWS, 1, 1, 5, 1, Fp8Head::Off).is_err());
        Ok(())
    }

    #[test]
    fn tp2_draft_owners_charge_each_stage_fork_join_at_the_covering_capacity() -> Result<()> {
        let fp8 = manifest();
        let programs = NativePrograms::new(&fp8, 188)?;
        let experts = experts();
        let mut halves = json!({"role":"dspark_tp2", "input_format":"fp8_k32", "geometry":{
            "hidden":5120, "intermediate":1152, "kernel_intermediate":1152, "experts":128, "topk":3},
            "variants": ([1, 16, 80, 256].map(|rows| json!({"capacity_rows":rows, "core_scratch_nbytes":rows * 11}))) });
        for requests in [1u64, 2, 16, 32, 64] {
            for width in [5, 7] {
                let lanes = if requests == 1 { 1 } else { 2 };
                let live = cuteafd_core::v41_draft_members(requests.div_ceil(lanes) as usize, width as usize) as u64 * width;
                let capacity = if live <= 16 { 16 } else if live <= 40 { 40 } else if live <= 80 { 80 } else { 256 };
                let cover = if capacity <= 16 { 16 } else if capacity <= 80 { 80 } else { 256 };
                let full = programs.dspark(&experts, 1024, DECODE_LANE_ROWS, requests, lanes, width, 2, Fp8Head::All)?;
                let split = programs.dspark_tp2(&experts, &halves, 1024, DECODE_LANE_ROWS, requests, lanes, width, Fp8Head::All)?;
                let root_pad = cuteafd_core::aligned_device::aligned_64k_pad_u64(capacity * 10240);
                let wire_pad = cuteafd_core::aligned_device::aligned_64k_pad_u64(capacity * 5280);
                let scratch = cover * 11;
                assert_eq!(owner(&split, 0, "dSpark request lanes") - owner(&full, 0, "dSpark request lanes"),
                    lanes * 3 * (scratch + capacity * 5304 + wire_pad));
                assert_eq!(owner(&split, 1, "dSpark request lanes"),
                    owner(&full, 1, "dSpark request lanes") - lanes * 3 * capacity * (7 + 30744)
                        + lanes * 3 * (scratch + capacity * 97464 + root_pad + wire_pad));
                for group in ["dSpark main context", "dSpark windows"] {
                    assert_eq!(owner(&split, 1, group), owner(&full, 1, group));
                }
            }
        }
        halves["variants"].as_array_mut().unwrap().remove(1);
        assert!(programs.dspark_tp2(&experts, &halves, 1024, DECODE_LANE_ROWS, 1, 1, 5, Fp8Head::All).is_err());
        Ok(())
    }

    #[test]
    fn vocabulary_workspace_matches_native_alignment_and_physical_sm_split() -> Result<()> {
        let manifest = manifest();
        for sms in [170, 188] {
            let programs = NativePrograms::new(&manifest, sms)?;
            for rows in [1, 16, 64, 80, 4096] {
                for n in [64640, VOCAB] {
                    assert_eq!(programs.vocabulary_scratch(rows, n)?, 512 + 5120 + 655360);
                    assert_eq!(programs.packed_vocabulary_scratch(rows, n)?, 655360);
                    assert_eq!(programs.head_scratch(Fp8Head::Packed, rows, n)?, [655360]);
                    assert_eq!(programs.head_scratch(Fp8Head::All, rows, n)?, [512 + 5120 + 655360]);
                }
            }
            assert!(programs.vocabulary_scratch(0, VOCAB).is_err());
            assert!(programs.vocabulary_scratch(4097, VOCAB).is_err());
            assert!(programs.vocabulary_scratch(64, u64::MAX).is_err());
            assert!(programs.packed_vocabulary_scratch(0, VOCAB).is_err());
            assert!(programs.packed_vocabulary_scratch(64, 4096).is_err());
        }
        let programs = NativePrograms::new(&manifest, 1024)?;
        assert_eq!(programs.vocabulary_scratch(64, 64640)?, 660992 + 5 * 64 * 64640 * 4);
        assert_eq!(programs.packed_vocabulary_scratch(64, 64640)?, 655360 + 5 * 64 * 64640 * 4);
        assert_eq!(programs.packed_vocabulary_scratch(3, 64640)?, 655360 + 5 * 3 * 64640 * 4);
        assert!(NativePrograms::new(&manifest, 0).is_err());
        Ok(())
    }

    /// Only prefill slot 0 allocates a target head across every head format and topology (#911).
    /// Pin the exact 1-GPU and 2-GPU byte savings at 64 rows against a 3-slot charge.
    #[test]
    fn prefill_slots_charge_only_slot_zero_target_head_across_formats() -> Result<()> {
        let manifest = manifest();
        let programs = NativePrograms::new(&manifest, 188)?;
        let rows = DECODE_LANE_ROWS;
        assert_eq!(rows, 64);

        // Exact 1-head device bytes at 64 rows without head_scratch (Off/Draft/Exl3 base, including 64 KiB align pad).
        const BASE_1GPU: u64 = 44_088_832; // 2 idle heads saved = 88,177,664 B (~88.2 MB / 84.1 MiB)
        const BASE_2GPU: [u64; 2] = [21_463_552, 61_293_056]; // 2 idle heads saved = 42,927,104 B / 122,586,112 B
        const PACKED_SCRATCH: u64 = 655_360;
        const FP8_SCRATCH: u64 = 660_992;

        for (mode, scratch) in [
            (Fp8Head::Off, 0u64),
            (Fp8Head::Draft, 0u64),
            (Fp8Head::Packed, PACKED_SCRATCH),
            (Fp8Head::All, FP8_SCRATCH),
        ] {
            for ranks in [1usize, 2] {
                let expected: Vec<u64> = if ranks == 1 {
                    vec![BASE_1GPU + scratch]
                } else {
                    vec![BASE_2GPU[0] + scratch, BASE_2GPU[1] + scratch]
                };
                for slots in 1..=4usize {
                    let demands = programs.prefill_slots(8256, 2752, rows, ranks, slots, 16, mode, ranks == 1)?;
                    for rank in 0..ranks {
                        let charged = owner(&demands, rank as u8, "prefill slots target heads");
                        let single = total(&programs.head(ranks, rank, mode, rows)?);
                        assert_eq!(charged, single, "{mode:?} ranks={ranks} slots={slots} gpu={rank}");
                        assert_eq!(charged, expected[rank], "{mode:?} ranks={ranks} slots={slots} gpu={rank}");
                        // Savings for default 3 prefill slots vs charging all 3 slots:
                        if slots == 3 {
                            let saved = 3 * single - charged;
                            assert_eq!(saved, 2 * expected[rank], "{mode:?} ranks={ranks} gpu={rank}");
                        }
                    }
                }
            }
        }
        assert_eq!(2 * BASE_1GPU, 88_177_664);
        assert_eq!(2 * BASE_2GPU[0], 42_927_104);
        assert_eq!(2 * BASE_2GPU[1], 122_586_112);

        // EXL3 head: slot 0 carries base + EXL3 CoreScratch; slots 1.. carry neither.
        let home = tempfile::tempdir()?;
        let catalog = cuteafd_loader_placement::read_official_v41_catalog(
            &cuteafd_loader_placement::plan::testing::write_v41_exl3_hub(
                home.path(),
                cuteafd_loader_placement::plan::testing::V41_EXL3_MIN,
            ),
        )?;
        let exl3 = NativePrograms::new(&manifest, 188)?.with_core(catalog.exl3_core(), false, rows)?;
        for ranks in [1usize, 2] {
            let base = if ranks == 1 { vec![BASE_1GPU] } else { BASE_2GPU.to_vec() };
            for slots in 1..=4usize {
                let demands = exl3.prefill_slots(8256, 2752, rows, ranks, slots, 16, Fp8Head::Exl3, ranks == 1)?;
                for rank in 0..ranks {
                    let charged = owner(&demands, rank as u8, "prefill slots target heads");
                    let single = total(&exl3.head(ranks, rank, Fp8Head::Exl3, rows)?);
                    let scratch = total(&exl3.head_scratch(Fp8Head::Exl3, rows, VOCAB / ranks as u64)?);
                    assert!(scratch > 0);
                    assert_eq!(charged, single);
                    assert_eq!(charged, base[rank] + scratch);
                    // Savings relative to be0d79e42c (3 * base + 1 * scratch) at 3 slots:
                    if slots == 3 {
                        assert_eq!(3 * base[rank] + scratch - charged, 2 * base[rank]);
                    }
                }
            }
        }
        Ok(())
    }
}
