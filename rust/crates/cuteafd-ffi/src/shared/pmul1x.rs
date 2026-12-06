//! Native Kimi PMUL1x K1.5, as specified by sparkinfer's pmul_contract.py.
use crate::{
    CuteafdDeviceBuffer, NativeLibrary,
    programs::{BoundProgram, Programs, Scalar},
};
use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, ffi::c_void, ops::Range};

mod artifacts;
pub use artifacts::ArtifactBytes;

pub(crate) const PREFIX: &str = "kimi_pmul1x_k1p5_";
const H: usize = 3584;
const E: usize = 896;
const K: usize = 16;
const U: usize = 24;
const INPUT_BYTES: usize = H + H / 32;
const PIN: &str = include_str!("../../../../../third_party/sparkinfer.lock.json");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Rtx,
    Spark,
}

impl Role {
    pub fn name(self) -> &'static str {
        match self {
            Self::Rtx => "coordinator",
            Self::Spark => "spark",
        }
    }
    pub fn output_row_bytes(self) -> usize {
        H * if self == Self::Rtx { 4 } else { 2 }
    }
    pub fn require_device(self, library: &NativeLibrary, device: i32) -> Result<()> {
        let info = library.cuda_device_info(device)?;
        ensure!(
            (info.compute_capability_major, info.compute_capability_minor) == (12, self.minor()),
            "PMUL1x role differs from device architecture"
        );
        Ok(())
    }
    fn dtype(self) -> &'static str {
        match self {
            Self::Rtx => "float32",
            Self::Spark => "bfloat16",
        }
    }
    fn minor(self) -> i32 {
        if self == Self::Rtx { 0 } else { 1 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Schedule {
    Decode,
    Prefill,
    Segments,
}

impl Schedule {
    pub const ALL: [Self; 3] = [Self::Decode, Self::Prefill, Self::Segments];
    pub fn max_rows(self) -> usize {
        match self {
            Self::Decode => 64,
            Self::Prefill => 4096,
            Self::Segments => 8192,
        }
    }
    fn groups(self) -> usize {
        match self {
            Self::Decode => 1024,
            Self::Prefill => 1920,
            Self::Segments => 2944,
        }
    }
    pub fn lanes(self) -> usize {
        if self == Self::Decode { 16 } else { 64 }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Prefill => "prefill",
            Self::Segments => "segments",
        }
    }
    pub fn names(self, role: Role) -> [String; 2] {
        ["group", "a16"].map(|stage| format!("{PREFIX}{}_{}_{stage}", role.name(), self.name()))
    }
}

/// One retained arena. Input, output, route IDs/weights and static rank tables belong to callers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Workspace {
    pub group_expert: Range<usize>,
    pub route_slots: Range<usize>,
    pub group_count: Range<usize>,
    pub activation: Range<usize>,
    pub intermediate: Range<usize>,
    pub fc2: Range<usize>,
    pub bytes: usize,
}

impl Workspace {
    pub fn new(schedule: Schedule, unit_limit: usize) -> Result<Self> {
        ensure!(
            (1..=U).contains(&unit_limit),
            "PMUL1x unit limit must be in 1..=24"
        );
        // The largest frozen extent fits 32 bits, even at 8192 rows and all 24 units.
        let rows = schedule.max_rows();
        let routes = rows * K;
        let groups = schedule.groups();
        let mut cursor = 0usize;
        let mut reserve = |len: usize| {
            let start = cursor.next_multiple_of(256);
            cursor = start + len;
            start..cursor
        };
        Ok(Self {
            group_expert: reserve(groups * 4),
            route_slots: reserve(groups * schedule.lanes() * 4),
            group_count: reserve(4),
            activation: reserve(rows * H * 2),
            intermediate: reserve(routes * unit_limit * 128 * 2),
            fc2: reserve(routes * H * 4),
            bytes: cursor.next_multiple_of(256),
        })
    }
}

fn geometry(role: Role, schedule: Schedule) -> Value {
    json!({
        "abi_version":1,"family":"kimi_k3","codec":"pmul1x-f16","width":"k1p5","activation":"situ4_25",
        "hidden":H,"intermediate":3072,"units":U,"top_k":K,"experts":E,"k_blocks":28,"fc1_passes":1,
        "input_format":"fp8_k32","input_row_bytes":INPUT_BYTES,"role":role.name(),"partial_dtype":role.dtype(),
        "sm":120+role.minor(),"schedule":schedule.name(),"max_rows":schedule.max_rows(),"max_groups":schedule.groups(),
        "group_rows":schedule.lanes(),"row_addresses":schedule==Schedule::Segments,"tile_bytes":48,"unit_bytes":86016,"ctas_per_sm":4
    })
}

fn group_names(schedule: Schedule) -> [&'static str; 7] {
    [
        "ids",
        if schedule == Schedule::Segments {
            "input_rows"
        } else {
            "x"
        },
        "signs_in",
        "group_expert",
        "route_slots",
        "group_count",
        "activation",
    ]
}

fn a16_names(schedule: Schedule) -> [&'static str; 12] {
    [
        "activation",
        "pointers",
        "group_expert",
        "route_slots",
        "group_count",
        "unit_count",
        "unit_map",
        "route_weights",
        "intermediate",
        "fc2",
        "signs_out",
        if schedule == Schedule::Segments {
            "output_rows"
        } else {
            "output"
        },
    ]
}

fn validate_entry(entry: &Value, role: Role, schedule: Schedule, a16: bool) -> Result<()> {
    let name = entry["name"]
        .as_str()
        .context("missing PMUL1x program name")?;
    ensure!(
        entry["card_plans"].is_null()
            && entry["geometry"] == geometry(role, schedule)
            && entry["capacity_rows"].as_u64() == Some(schedule.max_rows() as u64),
        "{name}: incompatible PMUL1x geometry, schedule or card plan"
    );
    let groups = format!("[{}]", schedule.groups());
    let slots = format!("[{},{}]", schedule.groups(), schedule.lanes());
    let intermediate = format!("[{},24,128]", schedule.max_rows() * K);
    let fc2 = format!("[{},3584]", schedule.max_rows() * K);
    let indirect = schedule == Schedule::Segments;
    let group = group_names(schedule);
    let core = a16_names(schedule);
    let inputs = if indirect {
        ("int64", "[rows]")
    } else {
        ("uint8", "[rows,3696]")
    };
    let outputs = if indirect {
        ("int64", "[rows]")
    } else {
        (role.dtype(), "[rows,3584]")
    };
    let group_specs = [
        ("int32", "[rows,16]", "in"),
        (inputs.0, inputs.1, "in"),
        ("int8", "[3584]", "in"),
        ("int32", groups.as_str(), "out"),
        ("int32", slots.as_str(), "out"),
        ("int32", "[1]", "out"),
        ("float16", "[rows,3584]", "out"),
    ];
    let core_specs = [
        ("float16", "[rows,3584]", "in"),
        ("int64", "[896,24,3,3]", "in"),
        ("int32", groups.as_str(), "in"),
        ("int32", slots.as_str(), "in"),
        ("int32", "[1]", "in"),
        ("int32", "[896]", "in"),
        ("int32", "[896,24]", "in"),
        ("float32", "[rows,16]", "in"),
        ("float16", intermediate.as_str(), "scratch"),
        ("float32", fc2.as_str(), "scratch"),
        ("int8", "[3584]", "in"),
        (outputs.0, outputs.1, "out"),
    ];
    let (names, specs) = if a16 {
        (&core[..], &core_specs[..])
    } else {
        (&group[..], &group_specs[..])
    };
    let ptrs = entry["pointers"]
        .as_array()
        .context("PMUL1x program missing pointer descriptors")?;
    ensure!(
        ptrs.len() == names.len(),
        "{name}: wrong PMUL1x pointer count"
    );
    for ((p, n), &(dtype, shape, mode)) in ptrs.iter().zip(names).zip(specs) {
        ensure!(
            p["name"] == *n && p["dtype"] == dtype && p["shape"] == shape && p["role"] == mode,
            "{name}: invalid PMUL1x pointer {n}"
        );
    }
    let scalars: &[&str] = if a16 {
        &["rows", "cta_limit", "unit_limit", "l2_bytes"]
    } else {
        &["rows", "cta_limit"]
    };
    ensure!(
        entry["scalars"]
            .as_array()
            .is_some_and(|v| v.len() == scalars.len()
                && v.iter()
                    .zip(scalars)
                    .all(|(s, n)| s["name"] == *n && s["type"] == "int32")),
        "{name}: invalid PMUL1x scalar descriptors"
    );
    let max = Workspace::new(schedule, U)?;
    let expected = if a16 {
        json!({"intermediate":max.intermediate.len(),"fc2":max.fc2.len()})
    } else {
        json!({})
    };
    ensure!(
        entry["scratch_bytes_at_capacity"] == expected,
        "{name}: invalid PMUL1x scratch sizes"
    );
    Ok(())
}

/// Source- and object-bound identity of one role's complete native inventory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RolePrograms {
    role: Role,
    seal: String,
    artifacts: artifacts::RoleArtifacts,
}

impl RolePrograms {
    /// Export sizes for the decode and prefill pairs, including the segments pair when selected.
    pub fn artifact_bytes(&self, segments: bool) -> ArtifactBytes {
        self.artifacts.selected(segments)
    }
    pub fn role(&self) -> Role {
        self.role
    }
    pub fn seal(&self) -> &str {
        &self.seal
    }
    pub fn names(&self) -> impl Iterator<Item = String> {
        let role = self.role;
        Schedule::ALL.into_iter().flat_map(move |s| s.names(role))
    }
    pub(crate) fn for_architecture(manifest: &Value) -> Result<Self> {
        let role = match manifest["capability"]
            .as_array()
            .and_then(|a| a.get(1))
            .and_then(Value::as_i64)
        {
            Some(0) => Role::Rtx,
            Some(1) => Role::Spark,
            _ => anyhow::bail!("unrecognized PMUL1x union architecture"),
        };
        Self::from_manifest(manifest, role)
    }

    pub fn from_manifest(manifest: &Value, role: Role) -> Result<Self> {
        let pin: Value = serde_json::from_str(PIN)?;
        let revision = manifest["sparkinfer_revision"]
            .as_str()
            .context("missing PMUL1x source revision")?;
        ensure!(
            manifest["schema"] == 1
                && manifest["capability"] == json!([12, role.minor()])
                && pin["revision"] == revision,
            "PMUL1x union source pin, schema or role architecture differs"
        );
        let mut selected = BTreeMap::new();
        for entry in manifest["programs"]
            .as_array()
            .context("missing union program inventory")?
        {
            let name = entry["name"].as_str().context("unnamed program in union")?;
            if name.starts_with(PREFIX) {
                ensure!(
                    selected.insert(name, entry).is_none(),
                    "duplicate PMUL1x program {name}"
                );
            }
        }
        let mut artifacts = artifacts::RoleArtifacts::default();
        let mut hash = Sha256::new();
        hash.update(b"cuteafd.pmul1x.role.v1\0");
        hash.update(revision.as_bytes());
        hash.update(role.name().as_bytes());
        for schedule in Schedule::ALL {
            for (stage, name) in schedule.names(role).into_iter().enumerate() {
                let entry = selected
                    .remove(name.as_str())
                    .with_context(|| format!("missing PMUL1x program {name}"))?;
                validate_entry(entry, role, schedule, stage == 1)?;
                let object = entry["object_sha256"]
                    .as_str()
                    .context("missing native object SHA256")?;
                ensure!(
                    object.len() == 64
                        && object
                            .bytes()
                            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)),
                    "{name}: invalid native object SHA256"
                );
                let symbol = entry["entry"]
                    .as_str()
                    .filter(|s| !s.is_empty() && !s.contains('\0'))
                    .context("missing PMUL1x native entry symbol")?;
                artifacts.record(schedule, entry).with_context(|| format!("native artifact sizes for {name}"))?;
                for field in [name.as_str(), symbol, object] {
                    hash.update(field.as_bytes());
                    hash.update([0]);
                }
            }
        }
        ensure!(
            selected.is_empty(),
            "unexpected PMUL1x role or schedule in native inventory"
        );
        Ok(Self {
            role,
            seal: format!("{:x}", hash.finalize()),
            artifacts,
        })
    }
}

/// A native group/core pair for one physical device and a fixed schedule.
pub struct KernelPair<'a> {
    library: &'a NativeLibrary,
    group: BoundProgram<'a>,
    a16: BoundProgram<'a>,
    role: Role,
    schedule: Schedule,
    device: i32,
    cta_limit: i32,
    l2: i32,
}

impl<'a> KernelPair<'a> {
    pub fn bind(programs: &Programs<'a>, role: Role, schedule: Schedule) -> Result<Self> {
        programs.pmul1x_role(role)?;
        let library = programs.library();
        let device = library.cuda_get_device()?;
        role.require_device(library, device)?;
        let cta_limit = i32::try_from(
            library
                .sm_count()?
                .checked_mul(4)
                .context("PMUL1x CTA count overflow")?,
        )?;
        let l2 = i32::try_from(library.l2_cache_bytes()?)?;
        ensure!(l2 > 0, "PMUL1x requires the current device's L2 size");
        let [group_name, a16_name] = schedule.names(role);
        Ok(Self {
            library,
            role,
            schedule,
            device,
            cta_limit,
            l2,
            group: programs.bound(&group_name, &group_names(schedule))?,
            a16: programs.bound(&a16_name, &a16_names(schedule))?,
        })
    }

    /// # Safety
    /// Buffers must be live on this device through both launches. For segments, each address
    /// in the input/output tables must reference one row of the role's FP8 K32 or output dtype.
    /// The caller retains and drains the stream even if the second launch reports an error.
    pub unsafe fn launch(
        &self,
        rows: usize,
        unit_limit: usize,
        group: [CuteafdDeviceBuffer; 7],
        a16: [CuteafdDeviceBuffer; 12],
        stream: *mut c_void,
    ) -> Result<()> {
        ensure!(
            rows <= self.schedule.max_rows(),
            "PMUL1x live rows exceed the admitted schedule"
        );
        let w = Workspace::new(self.schedule, unit_limit)?;
        if rows == 0 {
            return Ok(());
        }
        ensure!(
            self.library.cuda_get_device()? == self.device,
            "PMUL1x launched on a different device"
        );
        let indirect = self.schedule == Schedule::Segments;
        let io_in = if indirect { 8 } else { INPUT_BYTES };
        let io_out = if indirect {
            8
        } else {
            self.role.output_row_bytes()
        };
        let group_bytes = [
            rows * K * 4,
            rows * io_in,
            H,
            w.group_expert.len(),
            w.route_slots.len(),
            4,
            rows * H * 2,
        ];
        let a16_bytes = [
            rows * H * 2,
            E * U * 3 * 3 * 8,
            w.group_expert.len(),
            w.route_slots.len(),
            4,
            E * 4,
            E * U * 4,
            rows * K * 4,
            w.intermediate.len(),
            w.fc2.len(),
            H,
            rows * io_out,
        ];
        validate_buffers(&group, &group_bytes, 2, self.device)?;
        validate_buffers(&a16, &a16_bytes, 10, self.device)?;
        for (g, a) in [(3, 2), (4, 3), (5, 4), (6, 0)] {
            ensure!(
                group[g].ptr == a16[a].ptr,
                "PMUL1x stages disagree on group/intermediate buffers"
            );
        }
        let rows = Scalar::I32(i32::try_from(rows)?);
        let ctas = Scalar::I32(self.cta_limit);
        // SAFETY: roles, device and extents were checked; caller retains buffers through stream.
        unsafe {
            self.group
                .launch(&group.map(|b| b.ptr), &[rows, ctas], stream)?;
        }
        // SAFETY: the group writes precede the core on the same stream.
        unsafe {
            self.a16.launch(
                &a16.map(|b| b.ptr),
                &[
                    rows,
                    ctas,
                    Scalar::I32(i32::try_from(unit_limit)?),
                    Scalar::I32(self.l2),
                ],
                stream,
            )
        }
    }
}

fn validate_buffers<const N: usize>(
    buffers: &[CuteafdDeviceBuffer; N],
    bytes: &[usize; N],
    signs: usize,
    device: i32,
) -> Result<()> {
    for (i, (&b, &n)) in buffers.iter().zip(bytes).enumerate() {
        let addr = b.ptr as usize;
        let align = if i == signs { 4 } else { 16 };
        ensure!(
            addr != 0
                && addr % align == 0
                && addr.checked_add(n).is_some()
                && b.device_id == device
                && b.bytes >= n,
            "invalid PMUL1x operand {i} (need {n} aligned bytes on device {device})"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Operand descriptions emitted by frozen pmul_contract.py @22e77d1c, without native objects.
    fn signatures() -> [Value; 2] {
        serde_json::from_str(include_str!(
            "../../tests/fixtures/pmul1x_operand_specs.json"
        ))
        .unwrap()
    }

    #[test]
    fn frozen_pmul_signatures_reject_width_dtype_scratch_and_scalar_drift() -> Result<()> {
        let [core, group] = signatures();
        validate_entry(&core, Role::Rtx, Schedule::Decode, true)?;
        validate_entry(&group, Role::Spark, Schedule::Segments, false)?;
        assert!(validate_entry(&core, Role::Spark, Schedule::Decode, true).is_err());
        assert!(validate_entry(&group, Role::Spark, Schedule::Prefill, false).is_err());
        for (path, value) in [
            ("/pointers/1/shape", json!("[896,24,3]")),
            ("/pointers/11/dtype", json!("bfloat16")),
            ("/pointers/11/role", json!("in")),
            ("/scratch_bytes_at_capacity/intermediate", json!(0)),
            ("/geometry/codec", json!("e4m3")),
            ("/geometry/width", json!("k2")),
            ("/scalars/3/name", json!("physical_sms")),
            ("/scalars/0/type", json!("int64")),
        ] {
            let mut bad = core.clone();
            *bad.pointer_mut(path).unwrap() = value;
            assert!(
                validate_entry(&bad, Role::Rtx, Schedule::Decode, true).is_err(),
                "{path}"
            );
        }
        let mut bad = core.clone();
        bad["geometry"]["fc1_splits"] = json!(4);
        assert!(validate_entry(&bad, Role::Rtx, Schedule::Decode, true).is_err());
        let mut card = core;
        card["card_plans"] = json!([]);
        assert!(validate_entry(&card, Role::Rtx, Schedule::Decode, true).is_err());
        Ok(())
    }

    /// Check the native exporter's untouched role files before a linked engine union exists.
    #[test]
    #[ignore = "requires sealed native SM120 and SM121 export manifests"]
    fn pmul_source_exports_match_all_frozen_ffi_operands() -> Result<()> {
        let directory = std::path::PathBuf::from(std::env::var("CUTEAFD_PMUL_NATIVE_EXPORTS")?);
        let revision = std::env::var("CUTEAFD_PMUL_NATIVE_REVISION")?;
        for (role, arch) in [(Role::Rtx, "sm120"), (Role::Spark, "sm121")] {
            let path = directory.join(format!("manifest_{arch}.json"));
            let native: Value = serde_json::from_slice(&std::fs::read(path)?)?;
            ensure!(native["schema_version"] == 1 && native["arch"] == arch
                && native["role"] == role.name() && native["source_commit"] == revision,
                "native export role or source differs");
            let entries = native["programs"].as_array().context("native role programs")?;
            ensure!(entries.len() == 6, "incomplete native role");
            for schedule in Schedule::ALL {
                for (stage, name) in schedule.names(role).iter().enumerate() {
                    let entry = entries.iter().find(|entry| entry["name"] == name.as_str())
                        .with_context(|| format!("missing native export {name}"))?;
                    validate_entry(entry, role, schedule, stage == 1)?;
                    ensure!(entry["object_bytes"].as_u64().is_some_and(|bytes| bytes > 0)
                        && entry["cubin_bytes"].as_u64().is_some_and(|bytes| bytes > 0),
                        "empty native program {name}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn pmul_role_requires_native_code_for_all_schedules() -> Result<()> {
        let glm: Value = serde_json::from_str(include_str!(
            "../../tests/fixtures/exlr8_grouped_programs_sm121.json"
        ))?;
        let pin: Value = serde_json::from_str(PIN)?;
        let mut headers = json!({"schema":1,"capability":[12,1],"sparkinfer_revision":pin["revision"],
            "programs":glm["programs"]});
        assert!(
            format!(
                "{:#}",
                RolePrograms::from_manifest(&headers, Role::Spark).unwrap_err()
            )
            .contains("missing PMUL1x program")
        );
        assert!(RolePrograms::from_manifest(&headers, Role::Rtx).is_err());

        // Frozen native signatures carry no linked code. A bare signature cannot authorize a role.
        headers["capability"] = json!([12, 0]);
        let core = signatures()[0].clone();
        headers["programs"] = json!([core, core]);
        assert!(
            format!(
                "{:#}",
                RolePrograms::from_manifest(&headers, Role::Rtx).unwrap_err()
            )
            .contains("duplicate PMUL1x")
        );
        assert!(RolePrograms::from_manifest(&core, Role::Rtx).is_err());
        Ok(())
    }

    #[test]
    fn pmul_rank_workspaces_match_frozen_capacities() -> Result<()> {
        for (s, slots, activation, fc2) in [
            (Schedule::Decode, 65_536, 458_752, 14_680_064),
            (Schedule::Prefill, 491_520, 29_360_128, 939_524_096),
            (Schedule::Segments, 753_664, 58_720_256, 1_879_048_192),
        ] {
            for u in [1, 4, 12, 24] {
                let w = Workspace::new(s, u)?;
                assert_eq!(w.route_slots.len(), slots);
                assert_eq!(w.activation.len(), activation);
                assert_eq!(w.fc2.len(), fc2);
                assert_eq!(w.intermediate.len(), s.max_rows() * 16 * u * 256);
                let mut end = 0usize;
                for r in [
                    &w.group_expert,
                    &w.route_slots,
                    &w.group_count,
                    &w.activation,
                    &w.intermediate,
                    &w.fc2,
                ] {
                    assert_eq!(r.start, end.next_multiple_of(256));
                    end = r.end;
                }
                assert_eq!(w.bytes, end.next_multiple_of(256));
            }
            for u in [0, 25, usize::MAX] {
                assert!(Workspace::new(s, u).is_err());
            }
        }
        Ok(())
    }
}
