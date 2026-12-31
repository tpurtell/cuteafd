//! Match a FITQ 2.0 manifest to a family's expected tensors. The family assigns the roles,
//! shapes and allowed storage forms, including any extra limits on host decoding.
use super::code_name;
use anyhow::{bail, ensure, Context, Result};
use cuteafd_core::DType;
use cuteafd_loader_io::formats::{
    exl3_storage::{core_width, fitq_dense_code, FITQ_DENSE_WIDTHS},
    fitq2::{Bf16Rows, Kind, Manifest, Record},
};
use cuteafd_loader_placement::plan::checkpoint::CheckpointView;
use std::collections::{BTreeMap, BTreeSet};

pub const CORE_WIDTHS: &[usize] = FITQ_DENSE_WIDTHS;

/// How a checkpoint stores a tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stored {
    /// Unencoded, in the exact dtype the family requested.
    Exact(DType),
    /// Encoded in `code`, by its program marker (`fq6` is 1046). The programs read it as it is.
    Fitq { code: usize },
    /// 8 bits per value and one scale per row: the embedding, which the host decodes to BF16 rows.
    Int8Row,
    /// Encoded in FITQ without a native device kernel (`lm_head.weight` with `rot_out=1`, `kv_a`
    /// with `rot_out=64`, or 2D vision matrices with `rot_out=1`): decoded to BF16 rows at load.
    Decoded { code: usize, rot_in: usize, rot_out: usize },
    /// Native `#1405` packed `plain8` (`rot_in=128, rot_out=64`, e.g. `kv_a_proj_with_mqa`).
    /// Resident weights stay packed (`payload` + `suh` + `svh`) with zero BF16 weight cache.
    Plain8Rot64,
    /// Native `#1405` packed `fq6` vision linear (`rot_in in {16, 128}, rot_out=1`).
    /// Resident weights stay packed (`payload` + `suh`) with zero BF16 weight cache.
    NativeVisionFq6 { rot_in: usize },
    /// FP8 E4M3 with one FP32 scale per block, as a vendor's own checkpoint has it, or a package that kept it so.
    Fp8,
}

impl Stored {
    /// Whether the host/push loader decodes this tensor to BF16 rows at load.
    pub fn is_decoded(&self) -> bool {
        matches!(self, Self::Int8Row | Self::Decoded { .. })
    }

    /// Device-resident element dtype, `None` for a matrix that the programs read as it is stored.
    pub fn device_dtype(&self) -> Option<DType> {
        match self {
            Self::Exact(dtype) => Some(dtype.clone()),
            Self::Int8Row | Self::Decoded { .. } => Some(DType::Bf16),
            Self::Fitq { .. } | Self::Plain8Rot64 | Self::NativeVisionFq6 { .. } | Self::Fp8 => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor<Role> {
    pub role: Role,
    pub shape: Vec<usize>,
    pub stored: Stored,
}

/// The forms the programs take a tensor in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Forms {
    /// BF16 only.
    Bf16,
    F32,
    /// BF16 or `int8row`.
    Embedding,
    /// BF16, FITQ `rot_out=128`, or input-rotated FITQ (`rot_in=128, rot_out=1`, decoded to BF16).
    Head,
    /// BF16, or FITQ `Kind::Decoded` (decoded to BF16 at load via `Bf16Rows`).
    DecodedBf16,
    /// `kv_a_proj_with_mqa`: exact BF16, legacy decoded `plain8` (`rot_out=64`), or native `#1405`
    /// packed [`Kind::Plain8Rot64`] (zero BF16 cache).
    KvA,
    /// 2D vision GEMM: exact BF16, legacy decoded `fq6` (`rot_out=1`), or native `#1405` packed
    /// [`Kind::NativeVisionFq6`] (zero BF16 cache).
    VisionFq6,
    /// FITQ, or left in BF16.
    Core,
    /// FITQ only.
    Expert,
    /// BF16, or FP8 with block scales as the source has it.
    Bf16OrFp8,
    /// FP8 with block scales, only in a vendor's own checkpoint.
    Fp8,
}

/// A tensor that `config.json` calls for.
pub struct Expected<Role> {
    pub role: Role,
    pub shape: Vec<usize>,
    pub forms: Forms,
}

/// Read one tensor in a form allowed for its role. The manifest reader has already checked
/// that the host can decode the markers of input-rotated heads and other decoded matrices.
pub fn stored(family: &str, name: &str, record: &Record, forms: Forms) -> Result<Stored> {
    let unencoded = if forms == Forms::F32 { DType::F32 } else { DType::Bf16 };
    Ok(match (&record.kind, forms) {
        (Kind::Exact, Forms::Bf16 | Forms::F32 | Forms::Embedding | Forms::Head | Forms::DecodedBf16 | Forms::KvA | Forms::VisionFq6 | Forms::Bf16OrFp8 | Forms::Core) => {
            let found = &record.parts.get("data").with_context(|| format!("{name}: no data"))?.dtype;
            ensure!(*found == unencoded, "{name}: expected {unencoded:?}, found {found:?}");
            Stored::Exact(unencoded)
        }
        (Kind::Linear { marker, .. }, Forms::Core | Forms::Head | Forms::Expert) => {
            let code = *marker as usize;
            ensure!(forms == Forms::Expert || fitq_dense_code(code) && CORE_WIDTHS.contains(&core_width(code)),
                "{name}: no {family} program runs a dense matrix in {} (only fq0p5 to fq6 and plain8)", code_name(*marker));
            Stored::Fitq { code }
        }
        (Kind::InputRotated { marker, .. }, Forms::Head) =>
            Stored::Decoded { code: *marker as usize, rot_in: 128, rot_out: 1 },
        (Kind::Decoded { marker, rot_in, rot_out, .. }, Forms::DecodedBf16 | Forms::KvA | Forms::VisionFq6) =>
            Stored::Decoded { code: *marker as usize, rot_in: *rot_in, rot_out: *rot_out },
        (Kind::Plain8Rot64 { .. }, Forms::KvA) => Stored::Plain8Rot64,
        (Kind::NativeVisionFq6 { rot_in, .. }, Forms::VisionFq6) =>
            Stored::NativeVisionFq6 { rot_in: *rot_in },
        (Kind::Int8Row, Forms::Embedding) => Stored::Int8Row,
        (Kind::BlockFloat { .. }, Forms::Bf16OrFp8) => Stored::Fp8,
        (kind, _) => bail!("{name}: {family} has no program for this tensor stored as {kind:?}"),
    })
}

/// Match every record exactly once, those of signs and block scales aside, which belong to their matrices. Reports missing, extra and malformed tensors by name.
pub fn tensors<Role>(
    family: &str,
    manifest: &Manifest,
    mut expected: BTreeMap<String, Expected<Role>>,
    storage: impl Fn(&str, &Record, Forms) -> Result<Stored>,
) -> Result<BTreeMap<String, Tensor<Role>>> {
    let mut tensors = BTreeMap::new();
    let scales = manifest.records.values().filter_map(|record| match &record.kind {
        Kind::BlockFloat { scale } => Some(scale),
        _ => None,
    }).collect::<BTreeSet<_>>();
    for (name, record) in manifest.records.iter().filter(|(name, record)| record.kind != Kind::Signs && !scales.contains(name)) {
        let Expected { role, shape, forms } = expected.remove(name)
            .with_context(|| format!("{name} is not a tensor of {family}"))?;
        ensure!(record.shape == shape, "{name}: expected {shape:?}, found {:?}", record.shape);
        tensors.insert(name.clone(), Tensor { role, shape, stored: storage(name, record, forms)? });
    }
    if let Some(name) = expected.keys().next() {
        bail!("the package lacks {name} ({} tensors missing)", expected.len());
    }
    Ok(tensors)
}

pub fn get<'a, Role>(family: &str, tensors: &'a BTreeMap<String, Tensor<Role>>, name: &str) -> Result<&'a Tensor<Role>> {
    tensors.get(name).with_context(|| format!("{name} is not a tensor of {family}"))
}

/// Host decoding processes one matrix at a time. Charge the largest staging buffer needed.
pub fn decoded_host_bytes<'a, Role>(
    family: &str,
    tensors: &BTreeMap<String, Tensor<Role>>,
    view: &CheckpointView,
    names: impl IntoIterator<Item = &'a str>,
) -> Result<usize> {
    let manifest = view.fitq2().with_context(|| format!("{family} needs a FITQ 2.0 manifest"))?;
    let mut peak = 0usize;
    for name in names {
        let tensor = get(family, tensors, name)?;
        if !tensor.stored.is_decoded() {
            continue;
        }
        let record = manifest.records.get(name).with_context(|| format!("missing FITQ 2.0 record {name}"))?;
        let &[rows, cols] = tensor.shape.as_slice() else {
            bail!("{name}: decoded tensor is not a 2D matrix ({:?})", tensor.shape);
        };
        peak = peak.max(Bf16Rows::host_bytes(&record.kind, [rows, cols])?);
    }
    Ok(peak)
}
