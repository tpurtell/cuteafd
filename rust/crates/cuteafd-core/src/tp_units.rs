//! Checkpoint-independent tensor-parallel ownership of aligned intermediate units.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, ops::Range};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum UnitRule {
    Contiguous,
    LayerRotation,
    Rotated,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum UnitMapError {
    #[error("TP unit geometry needs positive experts/unit, whole intermediate units, and nonempty contiguous ranks")]
    Geometry,
    #[error("TP unit, expert or rank is outside the geometry")]
    Index,
}

/// All valid FITQ 2.0 Spark world sizes (`1..=8`), independent of family or checkpoint.
pub const FITQ_SPARK_WORLDS: [usize; crate::MAX_SPARK_WORLD] = [1, 2, 3, 4, 5, 6, 7, 8];

/// Universal FITQ 2.0 Spark layout split: `tp = gcd(world, intermediate / 128)`, `ep = world / tp`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitqSparkSplit {
    pub world: usize,
    pub ep: usize,
    pub tp: usize,
    pub width: usize,
}

impl FitqSparkSplit {
    /// Physical rank coordinates `(ep_rank, tp_rank)` = `(rank / tp, rank % tp)`.
    pub fn rank_coords(self, rank: usize) -> Result<(usize, usize), UnitMapError> {
        if rank >= self.world {
            return Err(UnitMapError::Index);
        }
        Ok((rank / self.tp, rank % self.tp))
    }
}

const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Compute the universal FITQ 2.0 Spark `(ep, tp, width)` split from `world` (`1..=8`) and
/// `intermediate` (positive multiple of 128): `tp = gcd(world, intermediate / 128)`, `ep = world / tp`.
pub fn fitq_spark_split(world: usize, intermediate: usize) -> Result<FitqSparkSplit, UnitMapError> {
    if !(1..=crate::MAX_SPARK_WORLD).contains(&world)
        || intermediate == 0
        || intermediate % 128 != 0
    {
        return Err(UnitMapError::Geometry);
    }
    let blocks = intermediate / 128;
    let tp = gcd_usize(world, blocks);
    let ep = world / tp;
    let width = intermediate / tp;
    Ok(FitqSparkSplit { world, ep, tp, width })
}

/// EP ownership of one global expert.
///
/// - `ep == 1`: all experts `[0..total_experts)` on group `0`.
/// - `ep == 2`: contiguous halves (`first = ceil(total_experts / 2)`: group `0` holds `0..first`,
///   group `1` holds `first..total_experts`), preserving existing `dev` EP2 layouts bit-identically.
/// - `ep >= 3`: interleaved (`ep_rank = expert % ep`, `local = expert / ep`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FitqExpertSlot {
    pub ep_rank: usize,
    pub local: usize,
    pub group_size: usize,
}

/// Real expert count held by EP group `ep_rank`.
///
/// The first `total_experts % ep` groups receive `ceil(total_experts / ep)` experts and the
/// remaining groups receive `floor(total_experts / ep)` (for both `ep == 2` contiguous halves
/// and `ep >= 3` interleaved groups). Fails closed if any group would be empty.
pub fn fitq_ep_group_size(
    total_experts: usize,
    ep: usize,
    ep_rank: usize,
) -> Result<usize, UnitMapError> {
    if total_experts == 0 || ep == 0 || ep > total_experts {
        return Err(UnitMapError::Geometry);
    }
    if ep_rank >= ep {
        return Err(UnitMapError::Index);
    }
    let base = total_experts / ep;
    let extra = total_experts % ep;
    Ok(base + usize::from(ep_rank < extra))
}

/// Upper-limit expert count compiled into FITQ 2.0 slot programs for `(total_experts, ep)`:
/// `ceil(total_experts / ep)`.
pub fn fitq_ep_compiled_experts(total_experts: usize, ep: usize) -> Result<usize, UnitMapError> {
    if total_experts == 0 || ep == 0 || ep > total_experts {
        return Err(UnitMapError::Geometry);
    }
    Ok(total_experts.div_ceil(ep))
}

/// Single authoritative mapping from global expert `expert` to its EP group, local index, and
/// group size:
/// - `ep == 1`: `(0, expert)`
/// - `ep == 2`: contiguous halves (`0..first` -> group `0`, `first..total_experts` -> group `1`,
///   where `first = ceil(total_experts / 2)`)
/// - `ep >= 3`: interleaved (`ep_rank = expert % ep`, `local = expert / ep`).
pub fn fitq_expert_group(
    expert: usize,
    total_experts: usize,
    ep: usize,
) -> Result<FitqExpertSlot, UnitMapError> {
    if total_experts == 0 || ep == 0 || ep > total_experts {
        return Err(UnitMapError::Geometry);
    }
    if expert >= total_experts {
        return Err(UnitMapError::Index);
    }
    let (ep_rank, local) = if ep == 2 {
        let first = total_experts.div_ceil(2);
        if expert < first {
            (0, expert)
        } else {
            (1, expert - first)
        }
    } else {
        (expert % ep, expert / ep)
    };
    let group_size = fitq_ep_group_size(total_experts, ep, ep_rank)?;
    Ok(FitqExpertSlot { ep_rank, local, group_size })
}

/// Inverse mapping: global expert index for `(ep_rank, local)`.
///
/// Matches [`fitq_expert_group`]: contiguous halves for `ep == 2`, interleaved `ep_rank + local * ep`
/// for `ep == 1` and `ep >= 3`.
pub fn fitq_ep_global_expert(
    total_experts: usize,
    ep: usize,
    ep_rank: usize,
    local: usize,
) -> Result<usize, UnitMapError> {
    let group_size = fitq_ep_group_size(total_experts, ep, ep_rank)?;
    if local >= group_size {
        return Err(UnitMapError::Index);
    }
    if ep == 2 {
        Ok(if ep_rank == 0 {
            local
        } else {
            total_experts.div_ceil(2) + local
        })
    } else {
        Ok(ep_rank + local * ep)
    }
}

/// Host route translation for one global expert id in EP group `ep_rank` of `ep` groups.
///
/// Delegates to [`fitq_expert_group`] as the single source of truth: returns `local as i32` when
/// `route` is a valid global expert in `0..total_experts` owned by `ep_rank` (contiguous halves
/// for `ep == 2`, interleaved for `ep >= 3`), and `-1` otherwise (foreign or already masked).
#[inline]
pub fn fitq_ep_translate_route(
    route: i32,
    total_experts: usize,
    ep: usize,
    ep_rank: usize,
) -> i32 {
    let Ok(expert) = usize::try_from(route) else {
        return -1;
    };
    match fitq_expert_group(expert, total_experts, ep) {
        Ok(slot) if slot.ep_rank == ep_rank => slot.local as i32,
        _ => -1,
    }
}

/// Per-family default auto-selected FITQ 2.0 Spark counts (the even-split counts each family
/// allowed prior to `#1505`; not every entry in this table has a live hardware run yet — consult
/// each model's docs for measured layouts).
///
/// Automatic Spark-count selection (`SPARK_COUNT` unset) stays within this table so launches do
/// not silently pick newly added uneven/EP layouts. Explicit `SPARK_COUNT=1..=8` is always
/// admitted on every FITQ 2.0 family and emits a structured `[UNQUALIFIED_WORK]` warning when
/// outside this table (never refusal).
pub fn fitq_auto_spark_worlds(
    family: &str,
    intermediate: Option<usize>,
) -> Option<&'static [usize]> {
    match family {
        "glm5_flash" => Some(&[1, 2, 4, 8]),
        "qwen4_moe" => Some(&[1, 2, 4, 8]),
        "hy4_flash" => Some(&[1, 2, 4]),
        "glm54" => Some(&[2, 4]),
        "ling33" => Some(&[1, 2, 4]),
        "nemochonk" => match intermediate {
            // NemoChonk Flash (`expert_hidden_dim = 7168`, U = 56) allowed 7 Sparks prior to #1505;
            // NemoChonk Nano (`expert_hidden_dim = 4096`) and any other width allow [1, 2, 4, 8].
            Some(7168) => Some(&[1, 2, 4, 7, 8]),
            _ => Some(&[1, 2, 4, 8]),
        },
        _ => None,
    }
}

/// Returns `true` when `sparks` is `0` (local RTX), `family` is outside the FITQ 2.0 auto table,
/// or `sparks` is in [`fitq_auto_spark_worlds`] for `(family, intermediate)`.
pub fn fitq_spark_world_is_auto(
    family: &str,
    intermediate: Option<usize>,
    sparks: usize,
) -> bool {
    if sparks == 0 {
        return true;
    }
    fitq_auto_spark_worlds(family, intermediate).is_none_or(|worlds| worlds.contains(&sparks))
}

/// Structured `[UNQUALIFIED_WORK]` warning emitted when a FITQ 2.0 launch uses a Spark count
/// outside [`fitq_auto_spark_worlds`]. Returns `None` for counts in the default auto table or
/// `sparks == 0`. Never silently drops the warning if `fitq_spark_split` fails (falls back to an
/// explicit `{sparks}xSpark/I{intermediate}` cell label).
pub fn fitq_unqualified_spark_world_warning(
    family: &'static str,
    intermediate: usize,
    sparks: usize,
) -> Option<crate::unqualified_work::UnqualifiedWorkWarning> {
    if fitq_spark_world_is_auto(family, Some(intermediate), sparks) {
        return None;
    }
    let cell = match fitq_spark_split(sparks, intermediate) {
        Ok(split) => format!("{sparks}xSpark/EP{}xTP{}", split.ep, split.tp),
        Err(_) => format!("{sparks}xSpark/I{intermediate}"),
    };
    Some(crate::unqualified_work::UnqualifiedWorkWarning::new(
        "fitq2_spark_world",
        family,
        cell,
        "FITQ 2.0 Spark world outside default auto-selected counts (explicit SPARK_COUNT); not yet hardware-qualified",
    ))
}

/// Checkpoint-provenanced export coverage, shared by planner and wire admission.
pub fn spark_package_entry(key: &str) -> &'static serde_json::Value {
    static DATA: std::sync::OnceLock<serde_json::Value> = std::sync::OnceLock::new();
    &DATA.get_or_init(|| serde_json::from_str(include_str!(
        "../../../../scripts/build/spark-package-ranges.json")).expect("checked package ranges"))["entries"][key]
}

/// Native microscale/storage blocks, independent of a world's ownership policy.
/// An ownership unit may combine these blocks, never split one.
pub fn native_format_unit(format: &str) -> usize {
    match format {
        "nvfp4" | "nvfp4a4" => 16,
        "mxfp4" | "mxfp8" => 32,
        _ => 128,
    }
}

/// Checkpoint-native source units and explicitly exported exact-storage worlds.
/// The same JSON record is consumed by Python package/export tooling.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub struct NativeLayout {
    pub unit_columns: usize,
    pub legacy_unit_columns: usize,
    pub coverage_unit_columns: usize,
    pub storage_alignment: usize,
    pub exact_worlds: Vec<usize>,
}

impl NativeLayout {
    pub fn exact_storage(&self, world: usize) -> bool { self.exact_worlds.contains(&world) }

    pub fn ownership_unit(&self, intermediate: usize, world: usize) -> usize {
        if !self.exact_storage(world) { return self.legacy_unit_columns; }
        if self.unit_columns == 16 { nvfp4_ownership_unit(intermediate, world) }
        else { self.unit_columns }
    }
}

/// Minimize the slowest exact rank, not total bytes or the average rank.
/// Coarse alignment costs from the Astra paired curves (2026-11-16):
/// builds/nvfp4-duel-astra/results/paired-summary.json, fork PR #360.
/// These are an integer heuristic, not fitted absolute latency predictions.
pub fn nvfp4_ownership_unit(intermediate: usize, world: usize) -> usize {
    [16usize, 32, 64, 128].into_iter()
        .filter(|&unit| world > 0 && world <= 8 && intermediate % unit == 0 && intermediate / unit >= world)
        .min_by_key(|&unit| {
            let units = intermediate / unit;
            let cost = |width: usize| width as u128 * if width % 128 == 0 { 100 }
                else if width % 64 == 0 { 103 } else if width % 32 == 0 { 106 } else { 112 };
            let low = units / world * unit;
            let high = units.div_ceil(world) * unit;
            (cost(low).max(cost(high)), std::cmp::Reverse(unit))
        }).unwrap_or(16)
}

pub fn native_layout(family: &str, format: &str) -> NativeLayout {
    let format = if format.starts_with("exl3") { "exl3" } else { format.strip_suffix("a4").unwrap_or(format) };
    serde_json::from_value(spark_package_entry(&format!("{family}:{format}"))["native_layout"].clone())
        .expect("package native layout policy")
}

/// Additive width-keyed native ABI roles never encode Spark count or rank.
pub const NATIVE_WIDTH_ROLE_BASE: u32 = 65536;

pub fn native_width_role(width: usize) -> Option<u32> {
    (width > 0 && width % 32 == 0 && width <= 8192)
        .then(|| NATIVE_WIDTH_ROLE_BASE + width as u32)
}

pub fn native_role_width(role: u32) -> Option<usize> {
    let width = role.checked_sub(NATIVE_WIDTH_ROLE_BASE)? as usize;
    (native_width_role(width) == Some(role)).then_some(width)
}

/// Executable identity and resident geometry, independent of source ownership.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeArtifact {
    pub role: u32,
    pub logical: usize,
    pub stored: usize,
    pub name: String,
}

/// One world's distinct adjacent artifacts. Equal worlds retain their ABI names.
pub fn native_spark_artifacts(hidden: usize, intermediate: usize, world: usize)
    -> Result<Vec<NativeArtifact>, UnitMapError> {
    let unit = crate::mxfp4_layouts::ownership_unit(intermediate, world);
    if !(2..=crate::MAX_SPARK_WORLD).contains(&world) || intermediate == 0
        || intermediate % unit != 0 || intermediate / unit < world {
        return Err(UnitMapError::Geometry);
    }
    let units = intermediate / unit;
    let unequal = units % world != 0;
    let mut widths = vec![units.div_ceil(world) * unit];
    if unequal { widths.push(units / world * unit); }
    widths.into_iter().map(|logical| {
        let role = if unequal { native_width_role(logical).ok_or(UnitMapError::Geometry)? }
            else { match world { 2 => 5, 3 => 6, 4 => 1, 6 => 7, 8 => 8,
                _ => return Err(UnitMapError::Geometry) } };
        let stored = crate::mxfp4_layouts::stored_width(hidden, logical).ok_or(UnitMapError::Geometry)?;
        let name = if unequal { format!("spark_w{logical}") }
            else if world == 4 { "spark".to_owned() } else { format!("spark_tp{world}") };
        Ok(NativeArtifact { role, logical, stored, name })
    }).collect()
}

/// Descriptor ABI and stored columns determine code, not rank identity.
pub fn package_width_keys(intermediate: usize, unit: usize, world: usize,
    exl3: bool, native: bool, nvfp4: bool) -> Vec<(bool, usize)> {
    let unit = if native && !exl3 && !nvfp4 { crate::mxfp4_layouts::ownership_unit(intermediate, world) } else { unit };
    if !(1..=crate::MAX_SPARK_WORLD).contains(&world) || unit == 0 || intermediate == 0
        || intermediate % unit != 0 || intermediate / unit < world { return vec![]; }
    let units = intermediate / unit;
    if exl3 && units % world != 0 { return vec![(true, units.div_ceil(world) * unit)]; }
    if nvfp4 && intermediate % (128 * world) != 0 {
        return vec![(false, (units.div_ceil(world) * unit).div_ceil(128) * 128)];
    }
    let mut widths = vec![(false, units / world * unit)];
    if units % world != 0 { widths.push((false, units.div_ceil(world) * unit)); }
    widths
}

pub fn spark_package_worlds(family: &str, format: &str) -> Vec<usize> {
    let format = if format.starts_with("exl3") { "exl3" } else { format.strip_suffix("a4").unwrap_or(format) };
    let entry = spark_package_entry(&format!("{family}:{format}"));
    let seeds = entry["worlds"].as_array().map(|items| items.iter()
        .filter_map(|item| item.as_u64().map(|n| n as usize)).collect::<Vec<_>>()).unwrap_or_default();
    if entry["deprecated"].as_bool() == Some(true) { return seeds; }
    let intermediate = entry["intermediate"].as_u64().unwrap_or(0) as usize;
    let exl3 = format == "exl3";
    let native = matches!(family, "v41" | "dsv4f" | "dsv4p") && !exl3;
    let unit = native_layout(family, format).coverage_unit_columns;
    let available = seeds.into_iter().flat_map(|world|
        package_width_keys(intermediate, unit, world, exl3, native, false)).collect::<std::collections::BTreeSet<_>>();
    (1..=crate::MAX_SPARK_WORLD).filter(|&world| {
        let needed = package_width_keys(intermediate, unit, world, exl3, native, false);
        !needed.is_empty()
            && needed.iter().all(|key| available.contains(key))
    }).collect()
}

/// Exact-even ownership stays contiguous; uneven units balance across layers
/// (native K32) or experts and layers (H128).
pub fn balanced_rule(unit_columns: usize, units: usize, world: usize) -> UnitRule {
    if world != 0 && units != 0 && units % world == 0 {
        UnitRule::Contiguous
    } else if unit_columns == 32 {
        UnitRule::LayerRotation
    } else {
        UnitRule::Rotated
    }
}

/// Fixed-width kernels keep one contiguous source range per layer. Exact-even
/// native-unit splits do not rotate, preserving their original arithmetic.
pub fn layer_rule(units: usize, world: usize) -> UnitRule {
    if world != 0 && units != 0 && units % world == 0 {
        UnitRule::Contiguous
    } else {
        UnitRule::LayerRotation
    }
}

/// Ownership of unit-major packages that store whole units of each present expert
/// behind a compact first-unit lookup: exact-even splits stay contiguous, uneven
/// splits rotate by layer, and worlds wider than an expert's units rotate across
/// experts so every rank still holds whole units.
pub fn unit_lookup_rule(units: usize, world: usize) -> UnitRule {
    if world > units { UnitRule::Rotated } else { layer_rule(units, world) }
}

/// A rank map packed for a compact first-unit lookup: present experts each own
/// `units_per_present` consecutive slots in global expert order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactUnits {
    pub units_per_present: usize,
    /// Per global expert, its first packed slot, or -1 when the rank holds none of it.
    pub first_unit: Vec<i16>,
}

impl CompactUnits {
    pub fn owned_units(&self) -> usize {
        self.first_unit.iter().filter(|&&first| first >= 0).count() * self.units_per_present
    }
}

/// One adjacent exact shard, rotated by layer only when native units do not
/// divide evenly. Logical and resident columns are the same interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerShard {
    pub first: usize,
    pub width: usize,
}

impl LayerShard {
    pub fn new(intermediate: usize, unit: usize, layer: usize, world: usize, rank: usize)
        -> Result<Self, UnitMapError> {
        if unit == 0 || intermediate == 0 || intermediate % unit != 0
            || world == 0 || world > intermediate / unit {
            return Err(UnitMapError::Geometry);
        }
        if rank >= world { return Err(UnitMapError::Index); }
        let units = intermediate / unit;
        let (base, extra) = (units / world, units % world);
        let canonical = if layer_rule(units, world) == UnitRule::LayerRotation {
            ((rank as u128 + world as u128 - (layer % world) as u128) % world as u128) as usize
        } else { rank };
        Ok(Self {
            first: (canonical * base + canonical.min(extra)) * unit,
            width: (base + usize::from(canonical < extra)) * unit,
        })
    }

    pub fn source_range(self) -> Range<usize> { self.first..self.first + self.width }
}

/// Owner of unit `u` of expert `e` in layer `layer`. All arithmetic is integer
/// and independent of checkpoint payloads, traffic, and installed packages.
pub fn unit_owner(
    rule: UnitRule,
    units: usize,
    expert: usize,
    unit: usize,
    layer: usize,
    world: usize,
) -> Result<usize, UnitMapError> {
    if units == 0 || world == 0 || (world > units && rule != UnitRule::Rotated) {
        return Err(UnitMapError::Geometry);
    }
    if unit >= units {
        return Err(UnitMapError::Index);
    }
    // Reduce before multiplying, including for callers using unbounded expert IDs.
    let modular_sum = |a: usize, b: usize| ((a as u128 + b as u128) % world as u128) as usize;
    if rule == UnitRule::Rotated {
        let expert_offset = ((units as u128 * expert as u128) % world as u128) as usize;
        return Ok(modular_sum(modular_sum(expert_offset, unit), layer));
    }
    let (base, extra) = (units / world, units % world);
    let cut = extra * (base + 1);
    let rank = if unit < cut {
        unit / (base + 1)
    } else {
        extra + (unit - cut) / base
    };
    Ok(if rule == UnitRule::LayerRotation {
        modular_sum(rank, layer)
    } else {
        rank
    })
}

/// A rank's complete unit map, packed in ascending source-column order per expert.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankUnits {
    pub layer: usize,
    pub rank: usize,
    pub world: usize,
    pub unit_columns: usize,
    pub units_per_expert: usize,
    pub rule: UnitRule,
    pub experts: Vec<Vec<usize>>,
}

impl RankUnits {
    pub fn new(
        rule: UnitRule,
        experts: usize,
        intermediate: usize,
        unit_columns: usize,
        layer: usize,
        world: usize,
        rank: usize,
    ) -> Result<Self, UnitMapError> {
        if experts == 0
            || unit_columns == 0
            || intermediate == 0
            || intermediate % unit_columns != 0
            || world == 0
            || (world > intermediate / unit_columns && rule != UnitRule::Rotated)
        {
            return Err(UnitMapError::Geometry);
        }
        if rank >= world {
            return Err(UnitMapError::Index);
        }
        let units_per_expert = intermediate / unit_columns;
        let experts = (0..experts)
            .map(|expert| {
                (0..units_per_expert)
                    .filter(|&unit| {
                        unit_owner(rule, units_per_expert, expert, unit, layer, world) == Ok(rank)
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            layer,
            rank,
            world,
            unit_columns,
            units_per_expert,
            rule,
            experts,
        })
    }

    pub fn column_ranges(&self, expert: usize) -> Result<Vec<Range<usize>>, UnitMapError> {
        let units = self.experts.get(expert).ok_or(UnitMapError::Index)?;
        let mut ranges: Vec<Range<usize>> = Vec::new();
        for &unit in units {
            let start = unit * self.unit_columns;
            if let Some(range) = ranges.last_mut().filter(|range| range.end == start) {
                range.end += self.unit_columns;
            } else {
                ranges.push(start..start + self.unit_columns);
            }
        }
        Ok(ranges)
    }

    pub fn width_classes(&self) -> BTreeMap<usize, Vec<usize>> {
        let mut classes = BTreeMap::<usize, Vec<usize>>::new();
        for (expert, units) in self.experts.iter().enumerate() {
            classes
                .entry(units.len() * self.unit_columns)
                .or_default()
                .push(expert);
        }
        classes
    }

    pub fn resident_units(&self) -> usize {
        self.experts.iter().map(Vec::len).sum()
    }

    /// The compact first-unit lookup of this map. Refuses a rank whose present
    /// experts own different unit counts: one static program serves one count.
    pub fn compact_first_units(&self) -> Result<CompactUnits, UnitMapError> {
        let units_per_present = self.experts.iter().map(Vec::len).find(|&len| len > 0)
            .ok_or(UnitMapError::Geometry)?;
        let mut offset = 0usize;
        let first_unit = self.experts.iter().map(|units| {
            if units.is_empty() { return Ok(-1); }
            if units.len() != units_per_present { return Err(UnitMapError::Geometry); }
            let first = i16::try_from(offset).map_err(|_| UnitMapError::Geometry)?;
            offset += units.len();
            Ok(first)
        }).collect::<Result<Vec<_>, _>>()?;
        Ok(CompactUnits { units_per_present, first_unit })
    }

    /// Canonical little-endian seal of geometry and source units, not host paths.
    pub fn fingerprint(&self) -> String {
        let mut hash = Sha256::new();
        hash.update(b"cuteafd-tp-units-v1");
        for value in [
            self.layer,
            self.rank,
            self.world,
            self.unit_columns,
            self.units_per_expert,
            self.experts.len(),
        ] {
            hash.update((value as u64).to_le_bytes());
        }
        for units in &self.experts {
            hash.update((units.len() as u64).to_le_bytes());
            for &unit in units {
                hash.update((unit as u64).to_le_bytes());
            }
        }
        format!("{:x}", hash.finalize())
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn nvfp4_minimax_rank_alignment_and_unchanged_mxfp4() {
        for (intermediate, world, unit, expected) in [
            (3072, 5, 128, vec![640, 640, 640, 640, 512]),
            (2304, 4, 64, vec![576; 4]), (640, 4, 32, vec![160; 4]),
        ] {
            assert_eq!(super::nvfp4_ownership_unit(intermediate, world), unit);
            let widths: Vec<_> = (0..world).map(|rank|
                super::LayerShard::new(intermediate, unit, 0, world, rank).unwrap().width).collect();
            assert_eq!(widths, expected);
            assert_eq!(widths.iter().sum::<usize>(), intermediate);
        }
        assert_eq!(crate::mxfp4_layouts::ownership_unit(2304, 4), 32);
        for layer in 0..4 { for rank in 0..4 {
            let shard = super::LayerShard::new(2304, 32, layer, 4, rank).unwrap();
            assert_eq!((shard.first, shard.width), (rank * 576, 576));
        }}
    }

    use super::*;

    #[test]
    fn compact_first_units_pack_present_experts_and_refuse_mixed_counts() {
        // 256 experts of four 128-column units: TP1/2/4 contiguous, TP3 layer-rotated, TP5+ rotated.
        let rules: Vec<_> = (1..=8).map(|world| unit_lookup_rule(4, world)).collect();
        assert_eq!(rules, [UnitRule::Contiguous, UnitRule::Contiguous, UnitRule::LayerRotation,
            UnitRule::Contiguous, UnitRule::Rotated, UnitRule::Rotated, UnitRule::Rotated, UnitRule::Rotated]);
        for layer in 0..3 {
            let counts: Vec<_> = (0..3).map(|rank| {
                let map = RankUnits::new(unit_lookup_rule(4, 3), 256, 512, 128, layer, 3, rank).unwrap();
                let compact = map.compact_first_units().unwrap();
                assert_eq!(compact.owned_units(), map.resident_units());
                assert_eq!(compact.first_unit[1], compact.units_per_present as i16);
                compact.units_per_present
            }).collect();
            assert_eq!(counts.iter().sum::<usize>(), 4);
            assert_eq!(counts[layer % 3], 2, "layer {layer}: {counts:?}");
        }
        let six = RankUnits::new(unit_lookup_rule(4, 6), 256, 512, 128, 0, 6, 1).unwrap().compact_first_units().unwrap();
        assert_eq!((six.units_per_present, six.owned_units()), (1, 171));
        assert!(six.first_unit.iter().any(|&first| first < 0));
        // A per-expert rotation at TP3 gives one rank both 1- and 2-unit experts.
        let mixed = RankUnits::new(UnitRule::Rotated, 256, 512, 128, 0, 3, 0).unwrap();
        assert_eq!(mixed.compact_first_units(), Err(UnitMapError::Geometry));
    }

    #[test]
    fn every_unit_has_one_owner_and_each_expert_is_balanced() {
        for rule in [
            UnitRule::Contiguous,
            UnitRule::LayerRotation,
            UnitRule::Rotated,
        ] {
            for (experts, intermediate, unit) in
                [(256, 2048, 128), (384, 2048, 32), (512, 640, 128)]
            {
                for world in 2..=6.min(intermediate / unit) {
                    for layer in [0, 3, 40, 77] {
                        let maps = (0..world)
                            .map(|rank| {
                                RankUnits::new(
                                    rule,
                                    experts,
                                    intermediate,
                                    unit,
                                    layer,
                                    world,
                                    rank,
                                )
                                .unwrap()
                            })
                            .collect::<Vec<_>>();
                        let total_units = intermediate / unit;
                        let mut owned = Vec::with_capacity(total_units);
                        for expert in 0..experts {
                            owned.clear();
                            let mut min_count = usize::MAX;
                            let mut max_count = 0usize;
                            for map in &maps {
                                let slice = &map.experts[expert];
                                owned.extend_from_slice(slice);
                                min_count = min_count.min(slice.len());
                                max_count = max_count.max(slice.len());
                            }
                            owned.sort_unstable();
                            assert_eq!(owned.len(), total_units);
                            assert!(owned.iter().enumerate().all(|(idx, &u)| u == idx));
                            assert!(max_count - min_count <= 1);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn prototype_map_fingerprints() {
        // The Python prototype independently computes these complete maps.
        for (rule, experts, intermediate, unit, layer, world, rank, expected) in [
            (UnitRule::Contiguous, 256, 2048, 128, 40, 6, 4,
                "79b5adba7abcd261e5647d3009a1e22b4596cad2dfd2526188b2f3ff9bdb0050"),
            (UnitRule::LayerRotation, 384, 2048, 32, 77, 6, 1,
                "f5b8719aad670d16f996bd88d91d6c654f50aad555dba8993a1df5fd14105f77"),
            (UnitRule::Rotated, 256, 2048, 128, 3, 6, 0,
                "1211457b2cd49f09d118754400217a0db80d3a537958c2996bd6b89e3cefecd3"),
            (UnitRule::Rotated, 512, 640, 128, 77, 4, 3,
                "f44725d538ecc935c4f32fb1321229f5296415b6c6493892f03e02f2c898cfbe"),
        ] {
            assert_eq!(RankUnits::new(rule, experts, intermediate, unit, layer, world, rank)
                .unwrap().fingerprint(), expected);
        }
    }

    #[test]
    fn fixed_prototype_vectors_and_rotated_reference() {
        for (e, u, layer, world) in [
            (0, 0, 3, 6),
            (7, 15, 40, 6),
            (255, 9, 77, 4),
            (256, 5, 40, 6),
        ] {
            assert_eq!(
                unit_owner(UnitRule::Rotated, 16, e, u, layer, world).unwrap(),
                (16 * e + u + layer) % world
            );
        }
        let rank = RankUnits::new(UnitRule::Rotated, 256, 2048, 128, 3, 6, 0).unwrap();
        assert_eq!(rank.experts[0], [3, 9, 15]);
        assert_eq!(
            rank.column_ranges(0).unwrap(),
            [384..512, 1152..1280, 1920..2048]
        );
        assert_eq!(
            rank.width_classes().keys().copied().collect::<Vec<_>>(),
            [256, 384]
        );
        for unit in [128, 32] {
            let widths = (0..6)
                .map(|r| {
                    RankUnits::new(UnitRule::Contiguous, 384, 2048, unit, 40, 6, r)
                        .unwrap()
                        .resident_units()
                        * unit
                        / 384
                })
                .collect::<Vec<_>>();
            assert_eq!(
                widths,
                if unit == 128 {
                    vec![384, 384, 384, 384, 256, 256]
                } else {
                    vec![352, 352, 352, 352, 320, 320]
                }
            );
        }
    }

    #[test]
    fn rotation_balances_memory_and_seals_source_columns() {
        let totals = (0..6)
            .map(|rank| {
                (0..6)
                    .map(|layer| {
                        RankUnits::new(UnitRule::LayerRotation, 384, 2048, 32, layer, 6, rank)
                            .unwrap()
                            .resident_units()
                    })
                    .sum::<usize>()
            })
            .collect::<Vec<_>>();
        assert!(totals.iter().all(|&total| total == 384 * 64));
        let maps = (0..6)
            .map(|rank| RankUnits::new(UnitRule::Rotated, 256, 2048, 128, 3, 6, rank).unwrap())
            .collect::<Vec<_>>();
        let totals = maps
            .iter()
            .map(RankUnits::resident_units)
            .collect::<Vec<_>>();
        assert_eq!(totals.iter().sum::<usize>(), 256 * 16);
        assert!(totals.iter().max().unwrap() - totals.iter().min().unwrap() <= 1);
        assert_ne!(maps[0].fingerprint(), maps[1].fingerprint());
    }

    #[test]
    fn even_balanced_maps_are_identical_to_contiguous() {
        for (intermediate, world) in [(2048, 2), (2048, 4), (2304, 3),
            (2304, 6), (1536, 6), (3072, 6)] {
            for unit in [32, 128] {
                for layer in [0, 3, 40, 77] {
                    for rank in 0..world {
                        let expected = RankUnits::new(UnitRule::Contiguous, 8,
                            intermediate, unit, layer, world, rank).unwrap();
                        let rule = balanced_rule(unit, intermediate / unit, world);
                        let actual = RankUnits::new(rule, 8, intermediate,
                            unit, layer, world, rank).unwrap();
                        assert_eq!(actual, expected);
                        assert_eq!(actual.fingerprint(), expected.fingerprint());
                        assert_eq!(actual.width_classes(), expected.width_classes());
                        for expert in 0..8 {
                            assert_eq!(actual.column_ranges(expert), expected.column_ranges(expert));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn exact_k32_layer_shards_cover_every_geometry_and_world() {
        let tables: &[(usize, &[&[usize]])] = &[
            (2304, &[&[1152, 1152], &[768, 768, 768], &[576; 4],
                &[480, 480, 448, 448, 448], &[384; 6],
                &[352, 352, 320, 320, 320, 320, 320], &[288; 8]]),
            (2048, &[&[1024, 1024], &[704, 672, 672], &[512; 4],
                &[416, 416, 416, 416, 384], &[352, 352, 352, 352, 320, 320],
                &[320, 288, 288, 288, 288, 288, 288], &[256; 8]]),
            (3072, &[&[1536, 1536], &[1024; 3], &[768; 4],
                &[640, 608, 608, 608, 608], &[512; 6],
                &[448, 448, 448, 448, 448, 416, 416], &[384; 8]]),
        ];
        for &(intermediate, table) in tables {
            for (index, &widths) in table.iter().enumerate() {
                let world = index + 2;
                let unequal = intermediate / 32 % world != 0;
                let mut totals = vec![0; world];
                for layer in 0..world {
                    let mut ranges = Vec::new();
                    for rank in 0..world {
                        let shard = LayerShard::new(intermediate, 32, layer, world, rank).unwrap();
                        let canonical = if unequal { (rank + world - layer) % world } else { rank };
                        assert_eq!(shard.width, widths[canonical]);
                        assert_eq!(shard.first, widths[..canonical].iter().sum::<usize>());
                        assert_eq!(shard.first % 32, 0);
                        assert_eq!(shard.width % 32, 0);
                        let map = RankUnits::new(layer_rule(intermediate / 32, world), 3,
                            intermediate, 32, layer, world, rank).unwrap();
                        for expert in 0..3 {
                            assert_eq!(map.column_ranges(expert).unwrap(), [shard.source_range()]);
                        }
                        totals[rank] += shard.width;
                        ranges.push(shard.source_range());
                    }
                    ranges.sort_by_key(|range| range.start);
                    assert_eq!(ranges[0].start, 0);
                    assert_eq!(ranges.last().unwrap().end, intermediate);
                    assert!(ranges.windows(2).all(|pair| pair[0].end == pair[1].start));
                }
                assert_eq!(totals, vec![intermediate; world]);
            }
        }
        for (intermediate, unit, world, rank) in [(0, 32, 2, 0), (2048, 0, 2, 0),
            (2047, 32, 2, 0), (32, 32, 2, 0), (2048, 32, 0, 0), (2048, 32, 2, 2)] {
            assert!(LayerShard::new(intermediate, unit, usize::MAX, world, rank).is_err());
        }
        assert_eq!(LayerShard::new(2048, 32, usize::MAX, 3, 1).unwrap(),
            LayerShard::new(2048, 32, usize::MAX % 3, 3, 1).unwrap());
    }

    #[test]
    fn native_world_artifacts_cover_rotated_shards_and_keep_equal_abi_ids() {
        for (hidden, intermediate) in [(5120, 2304), (4096, 2048), (7168, 3072)] {
            for world in 2..=8 {
                let artifacts = native_spark_artifacts(hidden, intermediate, world).unwrap();
                let unit = crate::mxfp4_layouts::ownership_unit(intermediate, world);
                let unequal = intermediate / unit % world != 0;
                assert_eq!(artifacts.len(), if unequal { 2 } else { 1 });
                for artifact in &artifacts {
                    assert_eq!(artifact.stored, crate::mxfp4_layouts::stored_width(hidden, artifact.logical).unwrap());
                    assert!(artifact.stored <= artifact.logical.div_ceil(128) * 128);
                    if unequal {
                        assert_eq!(native_role_width(artifact.role), Some(artifact.logical));
                        assert_eq!(artifact.name, format!("spark_w{}", artifact.logical));
                    } else {
                        let role = match world { 2 => 5, 3 => 6, 4 => 1, 6 => 7, 8 => 8, _ => unreachable!() };
                        assert_eq!(artifact.role, role);
                        assert_eq!(artifact.name, if world == 4 { "spark".to_owned() } else { format!("spark_tp{world}") });
                    }
                }
                for layer in [0, 1, 17, 63] {
                    for rank in 0..world {
                        let shard = LayerShard::new(intermediate, unit, layer, world, rank).unwrap();
                        assert_eq!(artifacts.iter().filter(|a| a.logical == shard.width).count(), 1);
                    }
                }
            }
        }
        for (hidden, intermediate, world) in [(255, 2304, 4), (5120, 0, 4),
            (5120, 2303, 4), (5120, 2304, 1), (5120, 2304, 9)] {
            assert!(native_spark_artifacts(hidden, intermediate, world).is_err());
        }
    }

    #[test]
    fn invalid_geometry_fails_closed() {
        for (i, u, n, r) in [
            (0, 32, 6, 0),
            (2048, 0, 6, 0),
            (2000, 128, 6, 0),
            (2048, 128, 0, 0),
            (640, 128, 6, 0),
            (2048, 128, 6, 6),
        ] {
            assert!(RankUnits::new(UnitRule::Contiguous, 384, i, u, 0, n, r).is_err());
        }
        assert_eq!(balanced_rule(32, 64, 6), UnitRule::LayerRotation);
        assert_eq!(balanced_rule(128, 16, 6), UnitRule::Rotated);
    }

    #[test]
    fn fitq_spark_split_matches_all_existing_worlds_and_covers_1_to_8() {
        // Test (a): every previously supported FITQ 2.0 world keeps its exact (ep, tp, width).
        let existing = [
            // GLM Flash (U = 16)
            (2048usize, 1usize, 1usize, 1usize, 2048usize),
            (2048, 2, 1, 2, 1024),
            (2048, 4, 1, 4, 512),
            (2048, 8, 1, 8, 256),
            // Qwen4 MoE (U = 4)
            (512, 1, 1, 1, 512),
            (512, 2, 1, 2, 256),
            (512, 4, 1, 4, 128),
            (512, 8, 2, 4, 128),
            // Hy4-flash / Hy4.1-flash (U = 12)
            (1536, 1, 1, 1, 1536),
            (1536, 2, 1, 2, 768),
            (1536, 4, 1, 4, 384),
            // GLM-5.4 (U = 16)
            (2048, 2, 1, 2, 1024),
            (2048, 4, 1, 4, 512),
            // Ling-3.3 (U = 10)
            (1280, 1, 1, 1, 1280),
            (1280, 2, 1, 2, 640),
            (1280, 4, 2, 2, 640),
            // NemoChonk Nano (U = 32) & Flash (U = 56)
            (4096, 1, 1, 1, 4096),
            (4096, 2, 1, 2, 2048),
            (4096, 4, 1, 4, 1024),
            (4096, 8, 1, 8, 512),
            (7168, 1, 1, 1, 7168),
            (7168, 2, 1, 2, 3584),
            (7168, 4, 1, 4, 1792),
            (7168, 7, 1, 7, 1024),
            (7168, 8, 1, 8, 896),
        ];
        for (intermediate, world, ep, tp, width) in existing {
            assert_eq!(
                fitq_spark_split(world, intermediate).unwrap(),
                FitqSparkSplit { world, ep, tp, width },
                "intermediate={intermediate} world={world}"
            );
        }

        // Exact new layouts across all 6 families from DESIGN.md §3.
        let new_layouts = [
            // GLM Flash / GLM-5.4 (U = 16)
            (2048, 3, 3, 1, 2048),
            (2048, 5, 5, 1, 2048),
            (2048, 6, 3, 2, 1024),
            (2048, 7, 7, 1, 2048),
            // Qwen4 MoE (U = 4)
            (512, 3, 3, 1, 512),
            (512, 5, 5, 1, 512),
            (512, 6, 3, 2, 256),
            (512, 7, 7, 1, 512),
            // Hy4-flash / Hy4.1-flash (U = 12)
            (1536, 3, 1, 3, 512),
            (1536, 5, 5, 1, 1536),
            (1536, 6, 1, 6, 256),
            (1536, 7, 7, 1, 1536),
            (1536, 8, 2, 4, 384),
            // Ling-3.3 (U = 10)
            (1280, 3, 3, 1, 1280),
            (1280, 5, 1, 5, 256),
            (1280, 6, 3, 2, 640),
            (1280, 7, 7, 1, 1280),
            (1280, 8, 4, 2, 640),
            // NemoChonk Nano (U = 32)
            (4096, 3, 3, 1, 4096),
            (4096, 5, 5, 1, 4096),
            (4096, 6, 3, 2, 2048),
            (4096, 7, 7, 1, 4096),
            // NemoChonk Flash (U = 56)
            (7168, 3, 3, 1, 7168),
            (7168, 5, 5, 1, 7168),
            (7168, 6, 3, 2, 3584),
        ];
        for (intermediate, world, ep, tp, width) in new_layouts {
            let split = fitq_spark_split(world, intermediate).unwrap();
            assert_eq!(split, FitqSparkSplit { world, ep, tp, width });
            assert_eq!(split.ep * split.tp, world);
            assert_eq!(split.width % 128, 0);
            for rank in 0..world {
                let (ep_rank, tp_rank) = split.rank_coords(rank).unwrap();
                assert_eq!(ep_rank * split.tp + tp_rank, rank);
                assert!(ep_rank < split.ep && tp_rank < split.tp);
            }
            assert_eq!(split.rank_coords(world), Err(UnitMapError::Index));
        }

        // Invalid geometries fail closed.
        for (world, intermediate) in [(0, 2048), (9, 2048), (4, 0), (4, 192)] {
            assert_eq!(fitq_spark_split(world, intermediate), Err(UnitMapError::Geometry));
        }
    }

    #[test]
    fn fitq_expert_group_ep2_contiguous_and_ep3_plus_interleaved_bijection() {
        // EP == 2 stays contiguous halves (preserving existing dev layouts bit-identically):
        // even E = 256 -> group 0 = 0..128, group 1 = 128..256.
        assert_eq!(fitq_ep_group_size(256, 2, 0).unwrap(), 128);
        assert_eq!(fitq_ep_group_size(256, 2, 1).unwrap(), 128);
        assert_eq!(fitq_expert_group(0, 256, 2).unwrap(), FitqExpertSlot { ep_rank: 0, local: 0, group_size: 128 });
        assert_eq!(fitq_expert_group(1, 256, 2).unwrap(), FitqExpertSlot { ep_rank: 0, local: 1, group_size: 128 });
        assert_eq!(fitq_expert_group(127, 256, 2).unwrap(), FitqExpertSlot { ep_rank: 0, local: 127, group_size: 128 });
        assert_eq!(fitq_expert_group(128, 256, 2).unwrap(), FitqExpertSlot { ep_rank: 1, local: 0, group_size: 128 });
        assert_eq!(fitq_expert_group(255, 256, 2).unwrap(), FitqExpertSlot { ep_rank: 1, local: 127, group_size: 128 });
        assert_eq!(fitq_ep_global_expert(256, 2, 0, 1).unwrap(), 1);
        assert_eq!(fitq_ep_global_expert(256, 2, 1, 0).unwrap(), 128);
        assert_eq!(fitq_ep_translate_route(127, 256, 2, 0), 127);
        assert_eq!(fitq_ep_translate_route(128, 256, 2, 0), -1);
        assert_eq!(fitq_ep_translate_route(127, 256, 2, 1), -1);
        assert_eq!(fitq_ep_translate_route(128, 256, 2, 1), 0);

        // Odd E = 255 on EP == 2: first = ceil(255/2) = 128 -> group 0 = 0..128 (128), group 1 = 128..255 (127).
        assert_eq!(fitq_ep_compiled_experts(255, 2).unwrap(), 128);
        assert_eq!(fitq_ep_group_size(255, 2, 0).unwrap(), 128);
        assert_eq!(fitq_ep_group_size(255, 2, 1).unwrap(), 127);
        assert_eq!(fitq_expert_group(127, 255, 2).unwrap(), FitqExpertSlot { ep_rank: 0, local: 127, group_size: 128 });
        assert_eq!(fitq_expert_group(128, 255, 2).unwrap(), FitqExpertSlot { ep_rank: 1, local: 0, group_size: 127 });
        assert_eq!(fitq_expert_group(254, 255, 2).unwrap(), FitqExpertSlot { ep_rank: 1, local: 126, group_size: 127 });
        assert_eq!(fitq_ep_global_expert(255, 2, 1, 126).unwrap(), 254);
        assert_eq!(fitq_ep_global_expert(255, 2, 1, 127), Err(UnitMapError::Index));
        assert_eq!(fitq_ep_translate_route(254, 255, 2, 1), 126);

        // Test (d): EP >= 3 is interleaved: 256 experts on EP5 (sizes 52, 51, 51, 51, 51).
        let sizes5: Vec<usize> = (0..5).map(|g| fitq_ep_group_size(256, 5, g).unwrap()).collect();
        assert_eq!(sizes5, vec![52, 51, 51, 51, 51]);
        assert_eq!(fitq_ep_compiled_experts(256, 5).unwrap(), 52);
        assert_eq!(fitq_expert_group(0, 256, 5).unwrap(), FitqExpertSlot { ep_rank: 0, local: 0, group_size: 52 });
        assert_eq!(fitq_expert_group(4, 256, 5).unwrap(), FitqExpertSlot { ep_rank: 4, local: 0, group_size: 51 });
        assert_eq!(fitq_expert_group(5, 256, 5).unwrap(), FitqExpertSlot { ep_rank: 0, local: 1, group_size: 52 });
        assert_eq!(fitq_expert_group(254, 256, 5).unwrap(), FitqExpertSlot { ep_rank: 4, local: 50, group_size: 51 });
        assert_eq!(fitq_expert_group(255, 256, 5).unwrap(), FitqExpertSlot { ep_rank: 0, local: 51, group_size: 52 });

        // 256 experts on EP7 (sizes 37, 37, 37, 37, 36, 36, 36).
        let sizes7: Vec<usize> = (0..7).map(|g| fitq_ep_group_size(256, 7, g).unwrap()).collect();
        assert_eq!(sizes7, vec![37, 37, 37, 37, 36, 36, 36]);
        assert_eq!(fitq_ep_compiled_experts(256, 7).unwrap(), 37);

        // Full bijection + route translation across every family expert count (and odd E) and EP in 1..=8.
        for total in [7usize, 255, 256, 288, 512] {
            for ep in 1..=8usize.min(total) {
                let compiled = fitq_ep_compiled_experts(total, ep).unwrap();
                let mut seen = vec![false; total];
                let mut group_counts = vec![0usize; ep];
                let first_half = total.div_ceil(2);
                for expert in 0..total {
                    let slot = fitq_expert_group(expert, total, ep).unwrap();
                    assert!(slot.ep_rank < ep);
                    assert!(slot.local < slot.group_size);
                    assert!(slot.group_size == compiled || slot.group_size + 1 == compiled);
                    if ep == 2 {
                        let want_ep = usize::from(expert >= first_half);
                        let want_local = if want_ep == 0 { expert } else { expert - first_half };
                        assert_eq!((slot.ep_rank, slot.local), (want_ep, want_local));
                    } else {
                        assert_eq!((slot.ep_rank, slot.local), (expert % ep, expert / ep));
                    }
                    assert_eq!(
                        fitq_ep_global_expert(total, ep, slot.ep_rank, slot.local).unwrap(),
                        expert
                    );
                    group_counts[slot.ep_rank] += 1;
                    assert!(!seen[expert]);
                    seen[expert] = true;

                    // Route translation: owns exactly one group; all other groups return -1.
                    for g in 0..ep {
                        let translated = fitq_ep_translate_route(expert as i32, total, ep, g);
                        if g == slot.ep_rank {
                            assert_eq!(translated, slot.local as i32);
                        } else {
                            assert_eq!(translated, -1);
                        }
                    }
                }
                assert!(seen.into_iter().all(|v| v));
                for g in 0..ep {
                    assert_eq!(group_counts[g], fitq_ep_group_size(total, ep, g).unwrap());
                    // No global expert ever maps to `group_size` (including the unused slot of a short group).
                    assert_eq!(fitq_ep_global_expert(total, ep, g, group_counts[g]), Err(UnitMapError::Index));
                    assert_eq!(fitq_ep_translate_route(-1, total, ep, g), -1);
                    assert_eq!(fitq_ep_translate_route(total as i32, total, ep, g), -1);
                }
            }
        }

        // Fail-closed bounds.
        assert_eq!(fitq_ep_group_size(0, 1, 0), Err(UnitMapError::Geometry));
        assert_eq!(fitq_ep_group_size(256, 0, 0), Err(UnitMapError::Geometry));
        assert_eq!(fitq_ep_group_size(4, 5, 0), Err(UnitMapError::Geometry));
        assert_eq!(fitq_ep_group_size(256, 5, 5), Err(UnitMapError::Index));
        assert_eq!(fitq_expert_group(256, 256, 5), Err(UnitMapError::Index));
    }

    #[test]
    fn fitq_ep2_matches_dev_contiguous_halves_and_ep3_plus_interleaves() {
        // Pin exact pre-#1505 dev EP2 contiguous-halves contract (Qwen4 MoE 8S EP2xTP4 E=256
        // and Ling-3.3 4S EP2xTP2 E=512): group 0 owns 0..E/2, group 1 owns E/2..E.
        for total in [256usize, 512] {
            let half = total / 2;
            for expert in 0..total {
                let dev_ep = expert / half;
                let dev_local = expert % half;
                let slot = fitq_expert_group(expert, total, 2).unwrap();
                assert_eq!((slot.ep_rank, slot.local, slot.group_size), (dev_ep, dev_local, half));
                assert_eq!(fitq_ep_global_expert(total, 2, dev_ep, dev_local).unwrap(), expert);
                assert_eq!(fitq_ep_translate_route(expert as i32, total, 2, dev_ep), dev_local as i32);
                assert_eq!(fitq_ep_translate_route(expert as i32, total, 2, 1 - dev_ep), -1);
            }
        }
        // Ling-3.3 8S EP4xTP2 (E=512): interleaved expert % 4, NOT contiguous 128-expert blocks.
        assert_eq!(fitq_ep_global_expert(512, 4, 1, 0).unwrap(), 1);
        assert_eq!(fitq_ep_global_expert(512, 4, 1, 1).unwrap(), 5);
        assert_eq!(fitq_expert_group(1, 512, 4).unwrap(), FitqExpertSlot { ep_rank: 1, local: 0, group_size: 128 });
        assert_eq!(fitq_ep_translate_route(1, 512, 4, 1), 0);
        assert_eq!(fitq_ep_translate_route(128, 512, 4, 1), -1);
    }

    #[test]
    fn fitq_auto_spark_worlds_table_matches_dev_and_warns_outside_auto() {
        let cases: &[(&'static str, usize, &[usize])] = &[
            ("glm5_flash", 2048, &[1, 2, 4, 8]),
            ("qwen4_moe", 512, &[1, 2, 4, 8]),
            ("hy4_flash", 1536, &[1, 2, 4]),
            ("glm54", 2048, &[2, 4]),
            ("ling33", 1280, &[1, 2, 4]),
            ("nemochonk", 4096, &[1, 2, 4, 8]),
            ("nemochonk", 7168, &[1, 2, 4, 7, 8]),
        ];
        for &(family, intermediate, allowed) in cases {
            assert_eq!(fitq_auto_spark_worlds(family, Some(intermediate)), Some(allowed));
            assert!(fitq_spark_world_is_auto(family, Some(intermediate), 0));
            assert!(fitq_unqualified_spark_world_warning(family, intermediate, 0).is_none());
            for sparks in 1..=8usize {
                let is_auto = allowed.contains(&sparks);
                assert_eq!(
                    fitq_spark_world_is_auto(family, Some(intermediate), sparks),
                    is_auto,
                    "{family} inter={intermediate} sparks={sparks}"
                );
                let warning = fitq_unqualified_spark_world_warning(family, intermediate, sparks);
                assert_eq!(warning.is_none(), is_auto, "{family} inter={intermediate} sparks={sparks}");
                if let Some(w) = warning {
                    let split = fitq_spark_split(sparks, intermediate).unwrap();
                    assert_eq!(w.area, "fitq2_spark_world");
                    assert_eq!(w.family, family);
                    assert_eq!(w.cell, format!("{sparks}xSpark/EP{}xTP{}", split.ep, split.tp));
                }
            }
        }
        // Only exact NemoChonk Flash intermediate 7168 gets 7-Spark auto selection (not 2688 or unaligned 897).
        assert_eq!(fitq_auto_spark_worlds("nemochonk", Some(2688)), Some(&[1, 2, 4, 8][..]));
        assert_eq!(fitq_auto_spark_worlds("nemochonk", Some(897)), Some(&[1, 2, 4, 8][..]));
        assert_eq!(fitq_auto_spark_worlds("nemochonk", None), Some(&[1, 2, 4, 8][..]));
        // Out-of-range worlds or non-128-aligned intermediates must still emit [UNQUALIFIED_WORK], never None.
        let oob = fitq_unqualified_spark_world_warning("glm54", 2048, 9)
            .expect("out-of-range world must emit fallback warning");
        assert_eq!(oob.cell, "9xSpark/I2048");
        let unaligned = fitq_unqualified_spark_world_warning("glm54", 2000, 3)
            .expect("non-128-aligned intermediate must emit fallback warning");
        assert_eq!(unaligned.cell, "3xSpark/I2000");

        assert_eq!(fitq_auto_spark_worlds("deepseek_v41", Some(2048)), None);
        assert!(fitq_spark_world_is_auto("deepseek_v41", Some(2048), 5));
    }
}
