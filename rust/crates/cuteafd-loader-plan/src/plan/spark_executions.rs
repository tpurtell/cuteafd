//! The one Spark execution admission API used by plan, serve and golden.
//!
//! A family descriptor supplies its decode lanes and admitted decode rows; the
//! installed Spark backend supplies the export ladder; the prefill shape
//! supplies the selected unit and wave count, fixed at startup. The prefill
//! owner covers that admitted unit, never an unused larger ladder shape or
//! the sum of buffered units; waves only buffer per-unit I/O.
use cuteafd_core::{ExecutionAdmissionError, SparkExecutions};

/// Fixed prefill shape: one owner at the covering export for `unit_rows`,
/// with `waves` independent units buffered in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillUnits {
    pub unit_rows: u32,
    pub waves: u8,
}

impl PrefillUnits {
    /// A resolved shape on the shared ladder. The static executor cannot
    /// repartition into a larger unit after startup, so no larger owner is needed.
    pub fn ladder(unit_rows: u64, waves: u64) -> Self {
        Self { unit_rows: u32::try_from(unit_rows).unwrap_or(u32::MAX),
            waves: u8::try_from(waves.max(1)).unwrap_or(u8::MAX) }
    }
}

/// Rows each of the family's decode compute owners admits (one owner per
/// decode lane the family can run, `Family::decode_lanes`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SparkDecode {
    pub rows: u32,
}

/// The installed Spark expert backend, which fixes the export ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SparkBackend {
    /// EXL3 trellis packages (capacities per the geometry's row policy).
    Exl3(cuteafd_core::Exl3RowPolicy),
    /// FP8/NVFP4/MXFP4 grouped packages (`fp8-*`).
    Fp8,
    /// Native V4.1 packages: main export plus m1/m80.
    Native,
    /// V4.1 target native packages use the verifier cover.
    V41,
}

const FP8_EXPORTS: [u32; 7] = [1, 16, 80, 128, 256, 1024, 4096];
/// Native mains are the serving AOT rows; m1/m80 are retained beside them.
const NATIVE_EXPORTS: [u32; 5] = [1, 80, 256, 1024, 4096];

impl SparkBackend {
    /// The backend a Spark worker loads for `catalog`, in the worker's own
    /// selection order (FP8-family, then EXL3, then native).
    pub fn for_catalog(catalog: &cuteafd_loader_placement::OfficialV41Catalog) -> anyhow::Result<Self> {
        let geometry = catalog.routed_experts().geometry()?;
        Ok(Self::for_formats(geometry,
            catalog.fp8().is_some(), catalog.exl3().is_some() || catalog.fitq2().is_some()))
    }

    pub fn for_formats(geometry: cuteafd_core::ExpertGeometry, fp8: bool, exl3: bool) -> Self {
        if fp8 { Self::Fp8 }
        else if exl3 { Self::Exl3(cuteafd_core::Exl3RowPolicy::for_geometry(geometry)) }
        else if geometry.same_shape(&cuteafd_core::ExpertGeometry::DEEPSEEK_V41) { Self::V41 }
        else { Self::Native }
    }

    /// Native MXFP4 backends share resident-header and execution-owner censuses.
    pub fn is_native_census(self) -> bool {
        matches!(self, Self::Native | Self::V41)
    }

    /// Rows in one Spark decode or verify request. The coordinator keeps its
    /// full live-row extent and dispatches consecutive slices to this owner.
    pub fn decode_handoff_rows(self, coordinator_rows: u32) -> u32 {
        match self {
            // Non-V4.1 Native MXFP4 (DeepSeek V4 Flash/Pro) exports [1, 80, 256, 1024, 4096];
            // above 80 rows it switches to the 256-row recipe (atomic FP32 on Pro, slice 32->128
            // on Flash). Keep decode handoffs <= 80 rows and chunk wider batches on the coordinator.
            Self::Native => coordinator_rows.min(80),
            _ => coordinator_rows,
        }
    }

    /// V4.1 native MXFP4 has a role-specific wide decode cover. Other worlds
    /// and NVFP4 still use their existing ladder, not an uncompiled m128.
    pub fn exports_for_world(self, world: usize, nvfp4: bool, decode_rows: u32) -> anyhow::Result<Vec<u32>> {
        if self != Self::V41 { return Ok(self.exports()); }
        if !nvfp4 && matches!(world, 4 | 6 | 8) {
            anyhow::ensure!(decode_rows <= cuteafd_core::V41_SPARK_MAX_DECODE_ROWS as u32,
                "V4.1 native MXFP4 Spark TP{world} DECODE_ROWS={decode_rows} exceeds the invariant decode recipe ({})",
                cuteafd_core::V41_SPARK_MAX_DECODE_ROWS);
            return Ok(cuteafd_core::mxfp4_layouts::native_export_capacities("v41", "spark").capacities);
        }
        Ok(self.exports())
    }

    /// World- and format-independent compiled exports. V4.1 callers with a known
    /// topology and format must use `exports_for_world` for the exact ladder.
    pub fn exports(self) -> Vec<u32> {
        match self {
            Self::Exl3(policy) => policy.capacities(4096).expect("4096 is a valid EXL3 extent"),
            Self::Fp8 => FP8_EXPORTS.to_vec(),
            Self::Native => NATIVE_EXPORTS.to_vec(),
            Self::V41 => cuteafd_core::V41_TARGET_CAPACITIES.map(|n| n as u32).to_vec(),
        }
    }

}

/// Admit the typed owners for `family` over the package's `exports` (an
/// installed manifest's capacities, or [`SparkBackend::exports`]). `decode_rows`
/// overrides the descriptor's decode extent only where the family's installed
/// coordinator package fixes it (e.g. a V4 manifest's `decode_rows`). `lanes`
/// is the resolved decode-lane count ([`super::decode_lanes::resolve`]): one
/// Spark decode execution per lane, at most what the family can run.
pub fn admit(family: &dyn crate::plan::Family, exports: &[u32], decode_rows: Option<u32>,
    prefill: PrefillUnits, lanes: u8) -> Result<SparkExecutions, ExecutionAdmissionError> {
    admit_support(family.spark_decode(), family.decode_lanes(), exports, decode_rows, prefill, lanes)
}

pub fn admit_support(spark_decode: Option<SparkDecode>, decode_lanes: crate::plan::decode_lanes::LaneSupport,
    exports: &[u32], decode_rows: Option<u32>, prefill: PrefillUnits, lanes: u8)
    -> Result<SparkExecutions, ExecutionAdmissionError> {
    let lanes = spark_decode.map_or(0, |_| lanes.clamp(1, decode_lanes.max_lanes()));
    let rows = decode_rows.or(spark_decode.map(|decode| decode.rows)).unwrap_or(0);
    SparkExecutions::admit(&vec![rows; usize::from(lanes)], prefill.unit_rows,
        prefill.unit_rows, prefill.waves, exports)
}

/// Static policy lookup for a family id (daemons know theirs by id).
pub fn policy(family: &str) -> anyhow::Result<&'static crate::plan::family_policy::FamilyPolicy> {
    crate::plan::family_policy::family_policy(family)
        .ok_or_else(|| anyhow::anyhow!("Spark execution admission requires a family descriptor for {family}"))
}

/// Admit `family` at its resolved prefill unit and wave count on the shared
/// ladder, with its default decode lanes. Plan, serve and golden all call this.
pub fn admit_family(family: &str, exports: &[u32], decode_rows: Option<u32>,
    unit_rows: u64, waves: u64) -> anyhow::Result<SparkExecutions> {
    let lanes = policy(family)?.decode_lanes.default_lanes(1);
    admit_family_lanes(family, exports, decode_rows, unit_rows, waves, lanes)
}

/// Cover a validated GLM Flash or FlashNext request with the linked m64 or m128 program.
pub const fn flash_program_decode_rows(rows: u64) -> u64 {
    if rows > 64 { 128 } else { 64 }
}

/// [`admit_family`] at a resolved decode-lane count (a family that runs one
/// or two lanes admits one Spark decode execution per resolved lane).
pub fn admit_family_lanes(family: &str, exports: &[u32], decode_rows: Option<u32>,
    unit_rows: u64, waves: u64, lanes: u8) -> anyhow::Result<SparkExecutions> {
    let p = policy(family)?;
    // GLM Flash's shared endpoint is sized by the coordinator program.
    // A raw verify limit (e.g. 96) is not the width of the decode owner.
    let decode_rows = match (family, decode_rows) {
        ("glm5_flash", Some(rows)) => {
            anyhow::ensure!((1..=128).contains(&rows), "GLM Flash Spark decode rows {rows} outside 1..=128");
            Some(flash_program_decode_rows(u64::from(rows)) as u32)
        }
        _ => decode_rows,
    };
    Ok(admit_support(p.spark_decode, p.decode_lanes, exports, decode_rows, PrefillUnits::ladder(unit_rows, waves), lanes)?)
}
