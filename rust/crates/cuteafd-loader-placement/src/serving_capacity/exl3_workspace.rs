//! Retained EXL3 capacity arenas, read from the matching exported manifests.
use super::{product, sum, CacheGeometryError};
use cuteafd_loader_io::formats::fitq2::slots::SLOT_SENTINEL_BYTES;
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

/// Alignment policy for retained EXL3 expert workspace buffers (#898 / #28352).
///
/// `Align64K` sizes each SM120 GEMM/activation buffer via `aligned_64k_raw_bytes_u64`
/// (`+0` for non-zero exact 2 MiB multiples, `+65_536 B` otherwise) so the exposed device
/// pointer satisfies `ptr % 65_536 == 0` while keeping every allocated byte accounted once
/// in `memory_ledger`. `Standard` preserves raw 256-byte `cudaMalloc` sizing for non-V4.1
/// families and Spark SM121 workers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum Exl3WorkspaceAlign {
    #[default]
    Standard,
    Align64K,
}

impl Exl3WorkspaceAlign {
    /// Enable 64 KiB alignment for V4.1 SM120 RTX target and dSpark EXL3 expert workspaces.
    pub fn for_rtx_geometry(geometry: cuteafd_core::ExpertGeometry) -> Self {
        let is_v41_dspark = geometry.hidden == 5120
            && geometry.experts == 128
            && geometry.topk == 3
            && geometry.intermediate == 2304
            && geometry.activation == cuteafd_core::ExpertActivation::SiluClamp10;
        if geometry.family() == Some("v41") || is_v41_dspark {
            Self::Align64K
        } else {
            Self::Standard
        }
    }

    pub fn align_buffer(self, name: &str) -> bool {
        self == Self::Align64K && exl3_buffer_align_64k(name)
    }

    pub fn physical_bytes(self, name: &str, logical_bytes: u64) -> Result<u64, CacheGeometryError> {
        if self.align_buffer(name) {
            cuteafd_core::aligned_device::aligned_64k_raw_bytes_u64(logical_bytes)
                .map_err(|err| invalid(name, &err.to_string()))
        } else {
            Ok(logical_bytes)
        }
    }
}

/// EXL3 workspace owners whose pointers feed SM120 GEMM/activation kernels and therefore take
/// 64 KiB interior alignment under [`Exl3WorkspaceAlign::Align64K`].
pub fn exl3_buffer_align_64k(name: &str) -> bool {
    matches!(
        name,
        "rotation_gate"
            | "rotation_up"
            | "fc1"
            | "activated"
            | "fc1_scratch"
            | "fc2_scratch"
            | "fc2"
            | "output"
            | "workspace"
            | "wire"
    )
}

/// RTX whole and TP2 executors both retain an F32 routed-output plane.
pub fn exl3_rtx_output_bytes(rows: u64, hidden: u64) -> Result<u64, CacheGeometryError> {
    product("EXL3 RTX output", &[rows.max(1), hidden, 4])
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3WorkspaceOwner {
    pub name: String,
    pub bytes: u64,
    /// Shared scratch must agree across capacities; physical requests are bytes.
    pub dtype: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3WorkspaceBinding {
    pub name: String,
    pub backing: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Exl3WorkspaceLayout {
    pub owners: Vec<Exl3WorkspaceOwner>,
    pub bindings: Vec<Exl3WorkspaceBinding>,
}

struct Buffer<'a> {
    bytes: u64,
    dtype: &'a str,
    allocation: &'a str,
    zero: bool,
}

fn invalid(name: &str, what: &str) -> CacheGeometryError {
    CacheGeometryError::ResidentTensor {
        name: format!("EXL3 workspace/{name}"),
        what: what.into(),
    }
}

impl Exl3WorkspaceLayout {
    /// Translate manifest owner names into the RTX executor's stable inventory IDs.
    /// Private native buffers are allocated in buffer-name order, then the LUT, then a
    /// slot-class binary's absent-slot guard: see cuteafd-daemon-shared/src/shared/experts/exl3/execution.rs
    /// (`Manifest.buffers: BTreeMap<String, Buffer>` and the allocation loop).
    pub fn rtx_receipts<'a>(owners: impl IntoIterator<Item = (&'a str, u64)>,
        capacities: &[u32]) -> Result<Vec<(String, u64)>, CacheGeometryError> {
        let mut next_storage = vec![0usize; capacities.len()];
        let mut last_storage = vec![None; capacities.len()];
        let mut lut_seen = vec![false; capacities.len()];
        let mut sentinel_seen = vec![false; capacities.len()];
        owners.into_iter().map(|(owner, bytes)| {
            let name = if owner == "output" {
                owner.to_owned()
            } else if let Some(shared) = owner.strip_prefix("shared.") {
                format!("execution.0.shared.{shared}.backing")
            } else {
                let (rows, kind) = owner.strip_prefix("capacity.").and_then(|n| n.split_once('.'))
                    .ok_or_else(|| invalid(owner, "RTX allocation lacks a capacity"))?;
                let index = capacities.iter().position(|&value| Some(value) == rows.parse().ok())
                    .ok_or_else(|| invalid(owner, "RTX capacity is not selected"))?;
                match kind {
                    "trellis_lut" => {
                        if lut_seen[index] {
                            return Err(invalid(owner, "duplicate RTX LUT allocation"));
                        }
                        lut_seen[index] = true;
                        let storage = next_storage[index];
                        next_storage[index] += 1;
                        format!("execution.{index}.storage.{storage}")
                    }
                    "slot_sentinel" => {
                        if !lut_seen[index] || sentinel_seen[index] {
                            return Err(invalid(owner, "an RTX slot sentinel follows its LUT once"));
                        }
                        sentinel_seen[index] = true;
                        let storage = next_storage[index];
                        next_storage[index] += 1;
                        format!("execution.{index}.storage.{storage}")
                    }
                    k if k.starts_with("storage.") => {
                        let name = k.strip_prefix("storage.").expect("matched prefix");
                        if name.is_empty() || lut_seen[index] || last_storage[index].is_some_and(|last| name <= last) {
                            return Err(invalid(owner, "RTX private allocations must follow buffer-name order before the LUT"));
                        }
                        last_storage[index] = Some(name);
                        let storage = next_storage[index];
                        next_storage[index] += 1;
                        format!("execution.{index}.storage.{storage}")
                    }
                    _ => return Err(invalid(owner, "RTX allocation kind is unknown")),
                }
            };
            Ok((name, bytes))
        }).collect()
    }

    /// The device allocations behind this layout, one by one: the driver rounds each of them, not their sum.
    pub fn requests(&self) -> Vec<u64> { self.owners.iter().map(|owner| owner.bytes).collect() }

    pub fn from_manifests(manifests: &[Value], fp8_k32: bool, epilogue: Exl3Epilogue) -> Result<Self, CacheGeometryError> {
        Self::from_manifests_with_align(manifests, fp8_k32, epilogue, Exl3WorkspaceAlign::Standard)
    }

    pub fn from_manifests_with_align(
        manifests: &[Value],
        fp8_k32: bool,
        epilogue: Exl3Epilogue,
        align: Exl3WorkspaceAlign,
    ) -> Result<Self, CacheGeometryError> {
        if manifests.is_empty() {
            return Err(invalid("manifests", "no capacity specializations"));
        }
        let mut shared = BTreeMap::<String, (u64, String)>::new();
        let mut capacities = BTreeSet::new();
        let mut owners = Vec::new();
        let mut states = Vec::new();
        for manifest in manifests {
            let rows = manifest["capacity"]
                .as_u64()
                .filter(|&n| n > 0)
                .ok_or_else(|| invalid("capacity", "missing or empty row extent"))?;
            if !capacities.insert(rows) {
                return Err(invalid("capacity", "duplicate retained specialization"));
            }
            let prefix = format!("capacity.{rows}");
            let buffers = manifest["buffers"]
                .as_object()
                .ok_or_else(|| invalid("buffers", "missing allocation map"))?;
            let mut state = BTreeMap::new();
            // serde_json preserves insertion order; the native executor parses
            // Manifest.buffers into a BTreeMap. Use that same order for receipts.
            let ordered = buffers.iter().collect::<BTreeMap<_, _>>();
            for (name, spec) in ordered {
                if name.is_empty() {
                    return Err(invalid("buffers", "empty buffer name"));
                }
                if name == "wire" {
                    return Err(invalid(name, "reserved shared wire decode buffer name"));
                }
                let buffer = Buffer {
                    bytes: spec["bytes"]
                        .as_u64()
                        .ok_or_else(|| invalid(name, "missing byte extent"))?,
                    dtype: spec["dtype"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| invalid(name, "missing dtype"))?,
                    allocation: spec["allocation"]
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| invalid(name, "missing allocation owner"))?,
                    zero: spec["zero_on_create"]
                        .as_bool()
                        .ok_or_else(|| invalid(name, "missing initialization policy"))?,
                };
                if !epilogue.allocates(buffer.allocation) { continue; }
                if name == buffer.allocation {
                    let bytes = buffer.bytes.max(16);
                    if buffer.zero {
                        owners.push(Exl3WorkspaceOwner {
                            name: format!("{prefix}.storage.{name}"),
                            bytes: align.physical_bytes(name, bytes)?,
                            dtype: buffer.dtype.into(),
                        });
                    } else {
                        let entry = shared
                            .entry(name.clone())
                            .or_insert((0, buffer.dtype.into()));
                        if entry.1 != buffer.dtype {
                            return Err(invalid(
                                name,
                                "shared capacity arena has conflicting dtypes",
                            ));
                        }
                        entry.0 = entry.0.max(bytes);
                    }
                }
                state.insert(name.as_str(), buffer);
            }
            owners.push(Exl3WorkspaceOwner {
                name: format!("{prefix}.trellis_lut"),
                bytes: manifest["trellis_lut"]["bytes"]
                    .as_u64()
                    .ok_or_else(|| invalid("trellis_lut", "missing asset extent"))?
                    .max(16),
                dtype: "bytes".into(),
            });
            // A #1053 slot-class binary binds every absent slot to one guard the executor
            // allocates right after the LUT (`experts/fitq2-slot-sentinel`).
            if !manifest["fitq2_slots"].is_null() || !manifest["exl3_slots"].is_null() {
                owners.push(Exl3WorkspaceOwner {
                    name: format!("{prefix}.slot_sentinel"),
                    bytes: SLOT_SENTINEL_BYTES as u64,
                    dtype: "bytes".into(),
                });
            }
            match manifest["input_format"].as_str() {
                Some("e4m3_k32") => (),
                None | Some("bf16") if fp8_k32 => {
                    let hidden = manifest["hidden"]
                        .as_u64()
                        .filter(|&n| n > 0)
                        .ok_or_else(|| invalid("hidden", "missing or empty hidden extent"))?;
                    let wire_bytes = product("EXL3 wire decode", &[rows, hidden, 2])?;
                    let entry = shared
                        .entry("wire".into())
                        .or_insert((0, "bytes".into()));
                    if entry.1 != "bytes" {
                        return Err(invalid("wire", "shared wire arena has conflicting dtype"));
                    }
                    entry.0 = entry.0.max(wire_bytes);
                }
                None | Some("bf16") => (),
                _ => return Err(invalid("input_format", "unknown wire representation")),
            }
            states.push((prefix, state));
        }
        for (name, (bytes, dtype)) in &shared {
            owners.push(Exl3WorkspaceOwner {
                name: format!("shared.{name}"),
                bytes: align.physical_bytes(name, *bytes)?,
                dtype: dtype.clone(),
            });
        }
        let mut names = BTreeSet::new();
        if owners
            .iter()
            .any(|owner| !names.insert(owner.name.as_str()))
        {
            return Err(invalid("buffers", "ambiguous physical owner identity"));
        }
        let mut bindings = Vec::new();
        for (prefix, state) in states {
            for (&name, buffer) in &state {
                let backing = state
                    .get(buffer.allocation)
                    .ok_or_else(|| invalid(name, "missing allocation owner"))?;
                if backing.allocation != buffer.allocation {
                    return Err(invalid(name, "binding must name a direct allocation owner"));
                }
                let (owner, bytes) = if backing.zero {
                    (
                        format!("{prefix}.storage.{}", buffer.allocation),
                        backing.bytes.max(16),
                    )
                } else {
                    (
                        format!("shared.{}", buffer.allocation),
                        shared[buffer.allocation].0,
                    )
                };
                if buffer.bytes > bytes {
                    return Err(invalid(name, "binding exceeds physical owner"));
                }
                // Empty kernel bindings retain their real floor-sized owner but
                // do not describe a nonempty memory region to reconcile.
                if buffer.bytes != 0 {
                    bindings.push(Exl3WorkspaceBinding {
                        name: format!("{prefix}.view.{name}"),
                        backing: owner,
                        bytes: buffer.bytes,
                    });
                }
            }
        }
        Ok(Self { owners, bindings })
    }

    /// Several expert packages bound on one lane, each given as its capacities' manifests: every shared scratch
    /// buffer once, as wide as the widest package needs it, and the private owners of every package, since two
    /// compiled programs never share counters, an accumulator or a LUT. One package is
    /// [`Self::from_manifests_with_align`] unchanged; with more, the private owners and views of package `n` are
    /// named `package.{n}.…`.
    pub fn from_packages_with_align(
        packages: &[&[Value]],
        fp8_k32: bool,
        epilogue: Exl3Epilogue,
        align: Exl3WorkspaceAlign,
    ) -> Result<Self, CacheGeometryError> {
        let mut layouts = packages.iter()
            .map(|manifests| Self::from_manifests_with_align(manifests, fp8_k32, epilogue, align))
            .collect::<Result<Vec<_>, _>>()?;
        if layouts.len() < 2 {
            return layouts.pop().ok_or_else(|| invalid("packages", "no expert package"));
        }
        let private = |n: usize, name: &str| match name.strip_prefix("shared.") {
            Some(_) => name.to_owned(),
            None => format!("package.{n}.{name}"),
        };
        let mut shared = BTreeMap::<String, (u64, String)>::new();
        let (mut owners, mut bindings) = (Vec::new(), Vec::new());
        for (n, layout) in layouts.into_iter().enumerate() {
            for owner in layout.owners {
                if owner.name.starts_with("shared.") {
                    let widest = shared.entry(owner.name.clone()).or_insert((0, owner.dtype.clone()));
                    if widest.1 != owner.dtype {
                        return Err(invalid(&owner.name, "expert packages share this scratch buffer with conflicting dtypes"));
                    }
                    widest.0 = widest.0.max(owner.bytes);
                } else {
                    owners.push(Exl3WorkspaceOwner { name: private(n, &owner.name), ..owner });
                }
            }
            bindings.extend(layout.bindings.into_iter().map(|binding| Exl3WorkspaceBinding {
                name: private(n, &binding.name), backing: private(n, &binding.backing), bytes: binding.bytes }));
        }
        owners.extend(shared.into_iter().map(|(name, (bytes, dtype))| Exl3WorkspaceOwner { name, bytes, dtype }));
        Ok(Self { owners, bindings })
    }

    pub fn bytes(&self) -> Result<u64, CacheGeometryError> {
        sum(
            "EXL3 capacity arenas",
            &self
                .owners
                .iter()
                .map(|owner| owner.bytes)
                .collect::<Vec<_>>(),
        )
    }

    /// Mutually exclusive shared scratch owners (`shared.*`, including `shared.wire`)
    /// in deterministic lexicographic order.
    pub fn shared_owners(&self) -> impl Iterator<Item = (&str, u64, &str)> {
        self.owners.iter().filter_map(|owner| {
            owner
                .name
                .strip_prefix("shared.")
                .map(|name| (name, owner.bytes, owner.dtype.as_str()))
        })
    }

    /// Capacity-private device bytes (`zero_on_create` state and `trellis_lut` per
    /// retained specialization) that can never alias shared scratch or segment arenas.
    pub fn private_bytes(&self) -> Result<u64, CacheGeometryError> {
        sum(
            "EXL3 private capacity state",
            &self
                .owners
                .iter()
                .filter(|owner| !owner.name.starts_with("shared."))
                .map(|owner| owner.bytes)
                .collect::<Vec<_>>(),
        )
    }

    /// Total device scratch bytes when this owner's shared scratch (`shared.*`)
    /// shares one backing slab with a serialized merged-wave segment arena
    /// (`segment_layout`, `segment_total`): capacity-private state plus the packed
    /// shared/segment slab.
    pub fn combined_with_segment(
        &self,
        segment_layout: &[(&str, u64, u64)],
        segment_total: u64,
    ) -> Result<u64, CacheGeometryError> {
        let shared_regions: Vec<(&str, u64)> = self
            .shared_owners()
            .map(|(name, bytes, _)| (name, bytes))
            .collect();
        let (_, slab_bytes) = cuteafd_core::spark_executions::pack_exl3_shared_with_segment(
            segment_layout,
            segment_total,
            &shared_regions,
        )
        .ok_or_else(|| invalid("segment_slab", "EXL3 shared scratch / segment arena packing overflow"))?;
        sum("EXL3 combined workspace and segment slab", &[self.private_bytes()?, slab_bytes])
    }

    pub fn allocations(
        &self,
        prefix: &str,
        location: crate::placement::planner::Location,
        lifetime: crate::placement::planner::Lifetime,
    ) -> Vec<crate::placement::planner::Allocation> {
        use crate::placement::planner::{Allocation, View};
        use cuteafd_core::memory_layout::Category;
        let allocation = |name: &str, bytes| {
            Allocation::buffer(
                format!("{prefix}.{name}"),
                location,
                bytes,
                lifetime,
                Category::Workspace,
                "EXL3 expert workspace",
            )
        };
        self.owners
            .iter()
            .map(|owner| allocation(&owner.name, owner.bytes))
            .chain(self.bindings.iter().map(|binding| {
                let mut view = allocation(&binding.name, binding.bytes);
                view.view = Some(View {
                    backing: format!("{prefix}.{}", binding.backing),
                    offset: 0,
                });
                view
            }))
            .collect()
    }
}



/// Exact physical device and pinned host owners of the checked rotated
/// Ergo partial-reply epilogue (`ergo_exl3_rot_partial_*`) for one Spark
/// execution owner (`capacity` rows, `buffered_units` queued FIFO slots).
///
/// Every allocation has one named owner charged once — zero `other_bytes`,
/// zero arbitrary margins, and exact per-slot independence across decode
/// and prefill phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErgoPartialOwners {
    pub capacity: u32,
    pub buffered_units: u8,
    /// Device row maps (`[3, capacity]` u32, written stream-ordered before each launch).
    pub row_maps_bytes: u64,
    /// Device per-FIFO-slot `u32` non-finite completion flags (`max(buffered_units * 4, 16)`).
    pub nonfinite_flags_bytes: u64,
    /// Immutable zeroed device word (`16` bytes) for stream-ordered D2D flag reset.
    pub nonfinite_zero_bytes: u64,
    /// Per-queued-unit pinned row-map staging (`3 * capacity * 4` bytes per FIFO slot).
    pub row_map_staging_per_unit_bytes: u64,
    /// Per-queued-unit pinned host non-finite completion status (`4` bytes per FIFO slot).
    pub nonfinite_status_per_unit_bytes: u64,
}

impl ErgoPartialOwners {
    pub fn new(capacity: u32, buffered_units: u8) -> Result<Self, CacheGeometryError> {
        if capacity == 0 || capacity > 4096 {
            return Err(invalid("ergo_partial.capacity", "capacity must be in 1..=4096"));
        }
        if !(1..=cuteafd_core::MAX_BUFFERED_PREFILL_UNITS).contains(&buffered_units) {
            return Err(invalid(
                "ergo_partial.buffered_units",
                "buffered_units must be in 1..=MAX_BUFFERED_PREFILL_UNITS",
            ));
        }
        let row_maps_bytes = product("Ergo partial row_maps", &[3, u64::from(capacity), 4])?;
        let nonfinite_flags_bytes =
            product("Ergo partial nonfinite_flags", &[u64::from(buffered_units), 4])?.max(16);
        Ok(Self {
            capacity,
            buffered_units,
            row_maps_bytes,
            nonfinite_flags_bytes,
            nonfinite_zero_bytes: 16,
            row_map_staging_per_unit_bytes: row_maps_bytes,
            nonfinite_status_per_unit_bytes: 4,
        })
    }

    pub fn device_bytes(&self) -> Result<u64, CacheGeometryError> {
        sum(
            "Ergo partial device owners",
            &[
                self.row_maps_bytes,
                self.nonfinite_flags_bytes,
                self.nonfinite_zero_bytes,
            ],
        )
    }

    pub fn pinned_bytes_per_unit(&self) -> Result<u64, CacheGeometryError> {
        sum(
            "Ergo partial pinned per-unit owners",
            &[
                self.row_map_staging_per_unit_bytes,
                self.nonfinite_status_per_unit_bytes,
            ],
        )
    }

    pub fn row_map_staging_total_bytes(&self) -> Result<u64, CacheGeometryError> {
        product(
            "Ergo partial row_map_staging",
            &[self.row_map_staging_per_unit_bytes, u64::from(self.buffered_units)],
        )
    }

    pub fn nonfinite_status_total_bytes(&self) -> Result<u64, CacheGeometryError> {
        product(
            "Ergo partial nonfinite_status",
            &[self.nonfinite_status_per_unit_bytes, u64::from(self.buffered_units)],
        )
    }

    pub fn pinned_bytes_total(&self) -> Result<u64, CacheGeometryError> {
        product(
            "Ergo partial pinned owners",
            &[self.pinned_bytes_per_unit()?, u64::from(self.buffered_units)],
        )
    }

    pub fn allocations(
        &self,
        prefix: &str,
        device: crate::placement::planner::Location,
        pinned: crate::placement::planner::Location,
        lifetime: crate::placement::planner::Lifetime,
    ) -> Result<Vec<crate::placement::planner::Allocation>, CacheGeometryError> {
        use crate::placement::planner::Allocation;
        use cuteafd_core::memory_layout::Category;
        let alloc = |name: &str, location, bytes| {
            Allocation::buffer(
                format!("{prefix}.{name}"),
                location,
                bytes,
                lifetime,
                Category::Workspace,
                "Ergo checked rotated partial-reply epilogue",
            )
        };
        Ok(vec![
            alloc("partial_row_maps", device, self.row_maps_bytes),
            alloc("partial_nonfinite_flags", device, self.nonfinite_flags_bytes),
            alloc("partial_nonfinite_zero", device, self.nonfinite_zero_bytes),
            alloc("partial_row_map_staging", pinned, self.row_map_staging_total_bytes()?),
            alloc("partial_nonfinite_status", pinned, self.nonfinite_status_total_bytes()?),
        ])
    }
}

/// The routed-expert epilogue a family's runtime executes after the EXL3 core.
///
/// The weighted top-k sum is its own native object; it reads the executor's
/// `output` owner. Families whose experts carry a per-expert output norm reply
/// unweighted per-expert partials instead, launch the core only and never read
/// that owner. Planner censuses and worker allocations must declare the same
/// epilogue, or admission and allocation disagree.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Exl3Epilogue {
    /// Core then the weighted top-k sum into the token output.
    #[default]
    Sum,
    /// Core only; the coordinator combines per-expert partial replies.
    PartialReplies,
}

/// The weighted token sum's allocation owner.
const OUTPUT_OWNER: &str = "output";

impl Exl3Epilogue {
    /// The epilogue the checkpoint's routed experts declare.
    pub fn for_catalog(catalog: &crate::OfficialV41Catalog) -> Self {
        if catalog.exl3().is_some() && catalog.per_expert_output_norm() {
            Self::PartialReplies
        } else {
            Self::Sum
        }
    }
    /// Whether `owner` is allocated for this epilogue.
    pub fn allocates(self, owner: &str) -> bool {
        self == Self::Sum || owner != OUTPUT_OWNER
    }
}

pub fn exl3_workspace_bytes(manifests: &[Value], fp8_k32: bool, epilogue: Exl3Epilogue)
    -> Result<u64, CacheGeometryError> {
    exl3_workspace_bytes_from_refs_with_align(manifests.iter(), fp8_k32, epilogue, Exl3WorkspaceAlign::Standard)
}

pub fn exl3_workspace_bytes_with_align(
    manifests: &[Value],
    fp8_k32: bool,
    epilogue: Exl3Epilogue,
    align: Exl3WorkspaceAlign,
) -> Result<u64, CacheGeometryError> {
    exl3_workspace_bytes_from_refs_with_align(manifests.iter(), fp8_k32, epilogue, align)
}

pub fn exl3_workspace_bytes_from_refs<'a>(manifests: impl IntoIterator<Item = &'a Value>,
    fp8_k32: bool, epilogue: Exl3Epilogue) -> Result<u64, CacheGeometryError> {
    exl3_workspace_bytes_from_refs_with_align(manifests, fp8_k32, epilogue, Exl3WorkspaceAlign::Standard)
}

pub fn exl3_workspace_bytes_from_refs_with_align<'a>(
    manifests: impl IntoIterator<Item = &'a Value>,
    fp8_k32: bool,
    epilogue: Exl3Epilogue,
    align: Exl3WorkspaceAlign,
) -> Result<u64, CacheGeometryError> {
    let invalid = |name: &str, what: &str| CacheGeometryError::ResidentTensor {
        name: format!("EXL3 workspace/{name}"), what: what.into(),
    };
    let mut manifests = manifests.into_iter().peekable();
    if manifests.peek().is_none() { return Err(invalid("manifests", "no capacity specializations")); }
    let mut shared = BTreeMap::<String, (u64, String)>::new();
    let mut private = Vec::new();
    for manifest in manifests {
        let buffers = manifest["buffers"].as_object().ok_or_else(|| invalid("buffers", "missing allocation map"))?;
        private.push(manifest["trellis_lut"]["bytes"].as_u64()
            .ok_or_else(|| invalid("trellis_lut", "missing asset extent"))?.max(16));
        if !manifest["fitq2_slots"].is_null() || !manifest["exl3_slots"].is_null() {
            private.push(SLOT_SENTINEL_BYTES as u64);
        }
        for (name, spec) in buffers {
            if name == "wire" { return Err(invalid(name, "reserved shared wire decode buffer name")); }
            let allocation = spec["allocation"].as_str().ok_or_else(|| invalid(name, "missing allocation owner"))?;
            if name != allocation || !epilogue.allocates(name) { continue; }
            let bytes = spec["bytes"].as_u64().ok_or_else(|| invalid(name, "missing byte extent"))?.max(16);
            let zero = spec["zero_on_create"].as_bool().ok_or_else(|| invalid(name, "missing initialization policy"))?;
            if zero {
                private.push(align.physical_bytes(name, bytes)?);
                continue;
            }
            let dtype = spec["dtype"].as_str().ok_or_else(|| invalid(name, "missing dtype"))?;
            let entry = shared.entry(name.clone()).or_insert((0, dtype.into()));
            if entry.1 != dtype { return Err(invalid(name, "shared capacity arena has conflicting dtypes")); }
            entry.0 = entry.0.max(bytes);
        }
        match manifest["input_format"].as_str() {
            Some("e4m3_k32") => (),
            None | Some("bf16") if fp8_k32 => {
                let rows = manifest["capacity"].as_u64().ok_or_else(|| invalid("capacity", "missing row extent"))?;
                let hidden = manifest["hidden"].as_u64().ok_or_else(|| invalid("hidden", "missing hidden extent"))?;
                let wire_bytes = product("EXL3 wire decode", &[rows, hidden, 2])?;
                let entry = shared.entry("wire".into()).or_insert((0, "bytes".into()));
                if entry.1 != "bytes" { return Err(invalid("wire", "shared wire arena has conflicting dtype")); }
                entry.0 = entry.0.max(wire_bytes);
            }
            None | Some("bf16") => (),
            _ => return Err(invalid("input_format", "unknown wire representation")),
        }
    }
    for (name, (bytes, _)) in shared {
        private.push(align.physical_bytes(&name, bytes)?);
    }
    sum("EXL3 capacity arenas", &private)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn aliases_share_scratch_but_capacity_state_and_wire_decode_stay_private() {
        let manifest = |rows, bytes| json!({"capacity": rows, "hidden": 8,
            "trellis_lut": {"bytes": 32}, "buffers": {
                "scratch": {"bytes": bytes, "allocation": "scratch", "dtype": "f16", "zero_on_create": false},
                "alias": {"bytes": 99999, "allocation": "scratch", "dtype": "f16", "zero_on_create": false},
                "state": {"bytes": 0, "allocation": "state", "dtype": "i32", "zero_on_create": true}}});
        let manifests = [manifest(1, 64), manifest(16, 1024)];
        let sum = |manifests, wire| exl3_workspace_bytes(manifests, wire, Exl3Epilogue::Sum);
        assert_eq!(sum(&manifests, true).unwrap(), 1024 + 2 * (32 + 16) + 16 * 8 * 2);
        assert_eq!(sum(&manifests, false).unwrap(), 1024 + 2 * (32 + 16));
        // A partial-reply epilogue launches the core only: the weighted sum's
        // output owner is never allocated, and every core owner is unchanged.
        let mut partial = manifests.clone();
        partial[0]["buffers"]["output"] = json!({"bytes": 64, "allocation": "output",
            "dtype": "bf16", "zero_on_create": false});
        partial[1]["buffers"]["output"] = json!({"bytes": 1024, "allocation": "output",
            "dtype": "bf16", "zero_on_create": false});
        assert_eq!(exl3_workspace_bytes(&partial, true, Exl3Epilogue::PartialReplies).unwrap(),
            1024 + 2 * (32 + 16) + 16 * 8 * 2);
        assert_eq!(exl3_workspace_bytes(&partial, true, Exl3Epilogue::Sum).unwrap(),
            1024 + 2 * (32 + 16) + 16 * 8 * 2 + 1024);
        let mut conflict = manifests.clone();
        conflict[1]["buffers"]["scratch"]["dtype"] = json!("f32");
        assert!(exl3_workspace_bytes(&conflict, true, Exl3Epilogue::Sum).is_err());
    }

    #[test]
    fn align_64k_adds_exact_pad_only_to_v41_activation_and_workspace_owners() {
        use cuteafd_core::aligned_device::{aligned_64k_pad_u64, DEVICE_ALIGN_64K_PAD_U64};
        let manifest = |rows: u64| json!({
            "capacity": rows, "hidden": 5120, "trellis_lut": {"bytes": 32},
            "buffers": {
                "rotation_gate": {"bytes": rows * 10240, "allocation": "rotation_gate", "dtype": "torch.float16", "zero_on_create": false},
                "fc1_scratch": {"bytes": rows * 4096, "allocation": "fc1_scratch", "dtype": "torch.float32", "zero_on_create": false},
                "fc2_scratch": {"bytes": rows * 2048, "allocation": "fc2_scratch", "dtype": "torch.float32", "zero_on_create": false},
                "packed_route_indices": {"bytes": rows * 24, "allocation": "packed_route_indices", "dtype": "torch.int32", "zero_on_create": false},
                "workspace": {"bytes": 64, "allocation": "workspace", "dtype": "torch.int32", "zero_on_create": true}
            }
        });
        let manifests = [manifest(1), manifest(64)];
        let std_layout = Exl3WorkspaceLayout::from_manifests_with_align(&manifests, true, Exl3Epilogue::Sum, Exl3WorkspaceAlign::Standard).unwrap();
        let aligned_layout = Exl3WorkspaceLayout::from_manifests_with_align(&manifests, true, Exl3Epilogue::Sum, Exl3WorkspaceAlign::Align64K).unwrap();
        // 4 aligned shared owners (rotation_gate, fc1_scratch, fc2_scratch, wire)
        // + 2 capacities * workspace = 4 + 2 = 6 aligned owners;
        // none are exact 2 MiB multiples at rows=64; packed_route_indices and trellis_lut stay unpadded.
        assert_eq!(
            aligned_layout.bytes().unwrap() - std_layout.bytes().unwrap(),
            6 * DEVICE_ALIGN_64K_PAD_U64
        );
        assert_eq!(
            exl3_workspace_bytes_with_align(&manifests, true, Exl3Epilogue::Sum, Exl3WorkspaceAlign::Align64K).unwrap(),
            aligned_layout.bytes().unwrap()
        );
        // At rows=512: fc1_scratch = 2 MiB (exact 2 MiB -> +0 pad), while rotation_gate (5 MiB),
        // fc2_scratch (1 MiB), shared wire (5 MiB), and 2x workspace keep +64 KiB pad.
        let manifests_2m = [manifest(1), manifest(512)];
        let std_2m = Exl3WorkspaceLayout::from_manifests_with_align(&manifests_2m, true, Exl3Epilogue::Sum, Exl3WorkspaceAlign::Standard).unwrap();
        let aligned_2m = Exl3WorkspaceLayout::from_manifests_with_align(&manifests_2m, true, Exl3Epilogue::Sum, Exl3WorkspaceAlign::Align64K).unwrap();
        assert_eq!(aligned_64k_pad_u64(512 * 4096), 0);
        assert_eq!(
            aligned_2m.bytes().unwrap() - std_2m.bytes().unwrap(),
            5 * DEVICE_ALIGN_64K_PAD_U64
        );
        assert_eq!(
            exl3_workspace_bytes_with_align(&manifests_2m, true, Exl3Epilogue::Sum, Exl3WorkspaceAlign::Align64K).unwrap(),
            aligned_2m.bytes().unwrap()
        );
        assert_eq!(Exl3WorkspaceAlign::for_rtx_geometry(cuteafd_core::ExpertGeometry::DEEPSEEK_V41), Exl3WorkspaceAlign::Align64K);
        assert_eq!(Exl3WorkspaceAlign::for_rtx_geometry(cuteafd_core::ExpertGeometry::GLM5), Exl3WorkspaceAlign::Standard);
        assert_eq!(Exl3WorkspaceAlign::for_rtx_geometry(cuteafd_core::ExpertGeometry::KIMI_K3), Exl3WorkspaceAlign::Standard);
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;
    use serde_json::json;

    fn manifest(rows: u64, bytes: u64) -> Value {
        json!({"capacity": rows, "hidden": 8, "trellis_lut": {"bytes": 7}, "buffers": {
            "scratch": {"bytes": bytes, "allocation": "scratch", "dtype": "f16", "zero_on_create": false},
            "alias": {"bytes": 32, "allocation": "scratch", "dtype": "f16", "zero_on_create": false},
            "state": {"bytes": 0, "allocation": "state", "dtype": "i32", "zero_on_create": true},
            "state_alias": {"bytes": 8, "allocation": "state", "dtype": "i32", "zero_on_create": false}}})
    }

    #[test]
    fn rtx_receipts_match_native_order_and_reject_unknown_owners() {
        // Insert another private buffer after state, but with an earlier
        // name. Native allocation is lexicographic regardless of JSON order.
        let mut first = manifest(1, 64);
        first["buffers"]["a_state"] = json!({"bytes": 32, "allocation": "a_state",
            "dtype": "i32", "zero_on_create": true});
        let manifests = [first, manifest(16, 1024)];
        let layout = Exl3WorkspaceLayout::from_manifests(&manifests, true, Exl3Epilogue::Sum).unwrap();
        let receipts = Exl3WorkspaceLayout::rtx_receipts(
            layout.owners.iter().map(|owner| (owner.name.as_str(), owner.bytes))
                .chain([("output", 512)]), &[1, 16]).unwrap();
        let expected = [
            ("execution.0.storage.0", 32), // a_state
            ("execution.0.storage.1", 16), // state
            ("execution.0.storage.2", 16), // trellis_lut
            ("execution.1.storage.0", 16),
            ("execution.1.storage.1", 16),
            ("execution.0.shared.scratch.backing", 1024),
            ("execution.0.shared.wire.backing", 256),
            ("output", 512),
        ].map(|(name, bytes)| (name.to_owned(), bytes));
        assert_eq!(receipts, expected);
        for bad in ["capacity.1.other", "capacity.1.wire", "capacity.4.storage.state", "capacity.1.storage."] {
            assert!(Exl3WorkspaceLayout::rtx_receipts([(bad, 32)], &[1, 16]).is_err(), "{bad}");
        }
        for bad in [
            ["capacity.1.storage.z", "capacity.1.storage.a"],
            ["capacity.1.trellis_lut", "capacity.1.storage.a"],
            ["capacity.1.trellis_lut", "capacity.1.trellis_lut"],
        ] {
            assert!(Exl3WorkspaceLayout::rtx_receipts(bad.map(|name| (name, 32)), &[1, 16]).is_err(), "{bad:?}");
        }
    }

    /// #1053 (a4): a slot-class binary's absent-slot guard is a 64 B private owner right after
    /// its LUT, receipted as the next storage index; a paired export has none.
    #[test]
    fn packages_share_the_widest_scratch_and_keep_their_private_owners() {
        let package = |scratch: u64, zeroed: u64, lut: u64| -> Vec<Value> {
            [1u64, 64].into_iter().map(|rows| serde_json::json!({"capacity": rows, "hidden": 8,
                "trellis_lut": {"bytes": lut}, "buffers": {
                    "scratch": {"bytes": scratch * rows, "dtype": "f16", "allocation": "scratch", "zero_on_create": false},
                    "workspace": {"bytes": zeroed, "dtype": "i32", "allocation": "workspace", "zero_on_create": true}}})).collect()
        };
        let plan = |packages: &[&[Value]]| Exl3WorkspaceLayout::from_packages_with_align(packages, true, Exl3Epilogue::Sum,
            Exl3WorkspaceAlign::Standard);
        let (plain, clamped) = (package(100, 48, 32), package(80, 64, 32));
        // One package is the plan of its manifests, names and order included.
        let one = Exl3WorkspaceLayout::from_manifests(&plain, true, Exl3Epilogue::Sum).unwrap();
        assert_eq!(plan(&[&plain]).unwrap(), one);
        // Two: scratch and wire once at the widest, both packages' counters and LUTs.
        let both = plan(&[&plain, &clamped]).unwrap();
        let owners: Vec<_> = both.owners.iter().map(|owner| (owner.name.as_str(), owner.bytes)).collect();
        assert_eq!(owners, [("package.0.capacity.1.storage.workspace", 48), ("package.0.capacity.1.trellis_lut", 32),
            ("package.0.capacity.64.storage.workspace", 48), ("package.0.capacity.64.trellis_lut", 32),
            ("package.1.capacity.1.storage.workspace", 64), ("package.1.capacity.1.trellis_lut", 32),
            ("package.1.capacity.64.storage.workspace", 64), ("package.1.capacity.64.trellis_lut", 32),
            ("shared.scratch", 6400), ("shared.wire", 64 * 8 * 2)]);
        let private = |layout: &Exl3WorkspaceLayout| layout.private_bytes().unwrap();
        let alone = plan(&[&clamped]).unwrap();
        assert_eq!(both.bytes().unwrap(), one.bytes().unwrap() + private(&alone));
        assert!(both.bytes().unwrap() > one.bytes().unwrap().max(alone.bytes().unwrap()));
        // Whichever comes first, the scratch is the widest one's.
        assert_eq!(plan(&[&clamped, &plain]).unwrap().bytes().unwrap(), both.bytes().unwrap());
        assert!(both.bindings.iter().any(|view| view.name == "package.1.capacity.64.view.workspace"
            && view.backing == "package.1.capacity.64.storage.workspace"));
        assert!(both.bindings.iter().any(|view| view.name == "package.1.capacity.64.view.scratch" && view.backing == "shared.scratch"));
        let mut other = clamped.clone();
        other[0]["buffers"]["scratch"]["dtype"] = "f32".into();
        other[1]["buffers"]["scratch"]["dtype"] = "f32".into();
        assert!(plan(&[&plain, &other]).unwrap_err().to_string().contains("conflicting dtypes"));
        assert!(plan(&[]).is_err());
    }

    #[test]
    fn slot_exports_plan_their_sentinel_after_the_lut() {
        let mut slot = manifest(1, 64);
        slot["fitq2_slots"] = json!({"slot_class": "M"});
        let manifests = [slot, manifest(16, 1024)];
        let layout = Exl3WorkspaceLayout::from_manifests(&manifests, false, Exl3Epilogue::Sum).unwrap();
        let paired = Exl3WorkspaceLayout::from_manifests(&[manifest(1, 64), manifest(16, 1024)], false,
            Exl3Epilogue::Sum).unwrap();
        assert_eq!(layout.bytes().unwrap(), paired.bytes().unwrap() + SLOT_SENTINEL_BYTES as u64);
        assert_eq!(exl3_workspace_bytes(&manifests, false, Exl3Epilogue::Sum).unwrap(), layout.bytes().unwrap());
        let receipts = Exl3WorkspaceLayout::rtx_receipts(
            layout.owners.iter().map(|owner| (owner.name.as_str(), owner.bytes)), &[1, 16]).unwrap();
        let expected = [
            ("execution.0.storage.0", 16), // state
            ("execution.0.storage.1", 16), // trellis_lut
            ("execution.0.storage.2", 64), // slot_sentinel
            ("execution.1.storage.0", 16),
            ("execution.1.storage.1", 16),
            ("execution.0.shared.scratch.backing", 1024),
        ].map(|(name, bytes)| (name.to_owned(), bytes));
        assert_eq!(receipts, expected);
        for bad in [
            &["capacity.1.slot_sentinel", "capacity.1.trellis_lut"][..],
            &["capacity.1.trellis_lut", "capacity.1.slot_sentinel", "capacity.1.slot_sentinel"],
            &["capacity.1.trellis_lut", "capacity.1.slot_sentinel", "capacity.1.storage.z"],
        ] {
            assert!(Exl3WorkspaceLayout::rtx_receipts(bad.iter().map(|&name| (name, 64)), &[1, 16]).is_err(),
                "{bad:?}");
        }
    }

    #[test]
    fn aliases_and_wire_decode_share_scratch_while_capacity_state_stays_private() {
        let manifests = [manifest(1, 64), manifest(16, 1024)];
        let layout = Exl3WorkspaceLayout::from_manifests(&manifests, true, Exl3Epilogue::Sum).unwrap();
        // Shared wire sizes to max capacity (16 * 8 * 2 = 256), not sum of capacities (17 * 16).
        assert_eq!(layout.bytes().unwrap(), 1024 + 2 * (16 + 16) + 16 * 8 * 2);
        assert_eq!(
            exl3_workspace_bytes(&manifests, false, Exl3Epilogue::Sum).unwrap(),
            1024 + 2 * (16 + 16)
        );
        assert_eq!(layout.owners.len(), 6);
        assert_eq!(layout.bindings.len(), 6);
        for binding in &layout.bindings {
            if binding.name.ends_with(".state_alias") {
                assert!(binding.backing.ends_with(".storage.state"));
                assert_eq!(binding.bytes, 8);
            } else {
                assert_eq!(binding.backing, "shared.scratch");
            }
        }
        assert!(
            layout
                .owners
                .iter()
                .any(|owner| owner.name == "capacity.1.storage.state" && owner.bytes == 16)
        );
        assert!(
            layout
                .owners
                .iter()
                .any(|owner| owner.name == "shared.wire" && owner.bytes == 256)
        );
        let mut native_wire = manifests.clone();
        native_wire[1]["input_format"] = json!("e4m3_k32");
        // Capacity 1 still needs a 16-byte shared wire decode buffer; capacity 16 reads wire directly.
        assert_eq!(
            exl3_workspace_bytes(&native_wire, true, Exl3Epilogue::Sum).unwrap(),
            layout.bytes().unwrap() - 256 + 16
        );
        // Combined with a segment arena whose scratch prefix fits shared.scratch + shared.wire.
        let seg_layout = [("rotation_gate", 0u64, 4096u64), ("workspace", 4096, 256)];
        assert_eq!(layout.combined_with_segment(&seg_layout, 4352).unwrap(), 4 * 16 + 4352);
        // A binding can use the maximum physical backing shared by capacities,
        // exactly as the execution constructor's bounds check permits.
        let mut larger_alias = manifests.clone();
        larger_alias[0]["buffers"]["alias"]["bytes"] = json!(512);
        Exl3WorkspaceLayout::from_manifests(&larger_alias, true, Exl3Epilogue::Sum).unwrap();
    }

    #[test]
    fn partial_replies_omit_output_owner_and_bindings() {
        let manifests = [manifest(1, 64), manifest(16, 1024)];
        let mut output = manifests.clone();
        for (manifest, bytes) in output.iter_mut().zip([64, 1024]) {
            manifest["buffers"]["output"] = json!({"bytes": bytes, "allocation": "output",
                "dtype": "bf16", "zero_on_create": false});
            manifest["buffers"]["output_alias"] = json!({"bytes": 32, "allocation": "output",
                "dtype": "bf16", "zero_on_create": false});
        }
        let baseline = Exl3WorkspaceLayout::from_manifests(&manifests, true, Exl3Epilogue::Sum).unwrap();
        let partial = Exl3WorkspaceLayout::from_manifests(&output, true, Exl3Epilogue::PartialReplies).unwrap();
        assert_eq!(partial, baseline);
        let summed = Exl3WorkspaceLayout::from_manifests(&output, true, Exl3Epilogue::Sum).unwrap();
        assert_eq!(summed.bytes().unwrap(), baseline.bytes().unwrap() + 1024);
        assert_eq!(summed.owners.len(), baseline.owners.len() + 1);
        assert_eq!(summed.bindings.len(), baseline.bindings.len() + 4);
    }

    #[test]
    fn malformed_capacity_owners_and_unbounded_bindings_refuse() {
        let originals = [manifest(1, 64), manifest(16, 1024)];
        let refuses = |manifests: &[Value]| {
            assert!(Exl3WorkspaceLayout::from_manifests(manifests, true, Exl3Epilogue::Sum).is_err())
        };
        refuses(&[]);
        refuses(&[originals[0].clone(), originals[0].clone()]);
        for (field, value) in [("allocation", json!("missing")), ("bytes", json!(1025))] {
            let mut bad = originals.clone();
            bad[0]["buffers"]["alias"][field] = value;
            refuses(&bad);
        }
        let mut bad = originals.clone();
        bad[1]["buffers"]["scratch"]["dtype"] = json!("f32");
        refuses(&bad);
        let mut bad = originals.clone();
        bad[0]["buffers"]["alias"]["allocation"] = json!("alias");
        bad[0]["buffers"]["scratch"]["allocation"] = json!("alias");
        bad[0]["buffers"]["state"]["allocation"] = json!("scratch");
        refuses(&bad);
        let mut bad = originals.clone();
        bad[0]["hidden"] = json!(u64::MAX);
        refuses(&bad);
        let mut bad = originals.clone();
        bad[0]["buffers"]["state_alias"]["bytes"] = json!(17);
        refuses(&bad);
        let mut bad = originals.clone();
        bad[0]["input_format"] = json!("unknown");
        refuses(&bad);
    }

    #[test]
    fn ergo_bf16_fc2_aliases_fp16_rotation_gate_with_single_physical_owner() {
        let ergo_manifest = |rows: u64, rot_bytes: u64| json!({
            "capacity": rows,
            "hidden": 8192,
            "trellis_lut": {"bytes": 16},
            "buffers": {
                "rotation_gate": {"bytes": rot_bytes, "allocation": "rotation_gate", "dtype": "torch.float16", "zero_on_create": false},
                "fc2": {"bytes": rot_bytes, "allocation": "rotation_gate", "dtype": "torch.bfloat16", "zero_on_create": false},
                "output": {"bytes": rows * 8192 * 2, "allocation": "output", "dtype": "torch.bfloat16", "zero_on_create": false},
                "workspace": {"bytes": 64, "allocation": "workspace", "dtype": "torch.int32", "zero_on_create": true}
            }
        });
        let manifests = [ergo_manifest(1, 131_072), ergo_manifest(80, 10_485_760)];
        let layout = Exl3WorkspaceLayout::from_manifests(&manifests, true, Exl3Epilogue::PartialReplies).unwrap();
        // Zero double-charge of fc2 -> rotation_gate and output is omitted!
        assert!(layout.owners.iter().all(|o| o.name != "shared.fc2" && o.name != "shared.output"));
        assert_eq!(layout.owners.iter().filter(|o| o.name == "shared.rotation_gate").count(), 1);
        assert_eq!(
            layout.bindings.iter().filter(|b| b.name.ends_with(".view.fc2") && b.backing == "shared.rotation_gate").count(),
            2
        );
        let expected_bytes = 10_485_760 + 2 * (64 + 16) + 80 * 8192 * 2;
        assert_eq!(layout.bytes().unwrap(), expected_bytes);

        // Owner dtype conflict across capacities still fails closed.
        let mut conflict = manifests.clone();
        conflict[1]["buffers"]["rotation_gate"]["dtype"] = json!("torch.bfloat16");
        assert!(Exl3WorkspaceLayout::from_manifests(&conflict, true, Exl3Epilogue::PartialReplies).is_err());

        // Oversized fc2 alias fails closed.
        let mut oversized = manifests.clone();
        oversized[1]["buffers"]["fc2"]["bytes"] = json!(10_485_761);
        assert!(Exl3WorkspaceLayout::from_manifests(&oversized, true, Exl3Epilogue::PartialReplies).is_err());
    }

    #[test]
    fn ergo_partial_owners_track_slot_and_phase_independence_with_zero_other_bytes() {
        let decode = ErgoPartialOwners::new(64, 1).unwrap();
        let prefill = ErgoPartialOwners::new(2752, 3).unwrap();
        assert_eq!(decode.row_maps_bytes, 3 * 64 * 4);
        assert_eq!(decode.nonfinite_flags_bytes, 16);
        assert_eq!(decode.nonfinite_zero_bytes, 16);
        assert_eq!(decode.device_bytes().unwrap(), 3 * 64 * 4 + 32);
        assert_eq!(decode.pinned_bytes_per_unit().unwrap(), 3 * 64 * 4 + 4);
        assert_eq!(decode.pinned_bytes_total().unwrap(), 3 * 64 * 4 + 4);

        assert_eq!(prefill.row_maps_bytes, 3 * 2752 * 4);
        assert_eq!(prefill.nonfinite_flags_bytes, 16);
        assert_eq!(prefill.nonfinite_zero_bytes, 16);
        assert_eq!(prefill.device_bytes().unwrap(), 3 * 2752 * 4 + 32);
        assert_eq!(prefill.pinned_bytes_per_unit().unwrap(), 3 * 2752 * 4 + 4);
        assert_eq!(prefill.pinned_bytes_total().unwrap(), 3 * (3 * 2752 * 4 + 4));

        let dev_loc = crate::placement::planner::Location {
            device: crate::placement::planner::Device::Spark(0),
            domain: crate::placement::planner::Domain::Managed,
        };
        let pin_loc = crate::placement::planner::Location::PINNED;
        let allocs = prefill.allocations("spark0.prefill", dev_loc, pin_loc, crate::placement::planner::Lifetime::RESIDENT).unwrap();
        assert_eq!(allocs.len(), 5);
        assert_eq!(allocs.iter().filter(|a| a.location == dev_loc).map(|a| a.bytes).sum::<u64>(), prefill.device_bytes().unwrap());
        assert_eq!(allocs.iter().filter(|a| a.location == pin_loc).map(|a| a.bytes).sum::<u64>(), prefill.pinned_bytes_total().unwrap());

        assert!(ErgoPartialOwners::new(0, 1).is_err());
        assert!(ErgoPartialOwners::new(4097, 1).is_err());
        assert!(ErgoPartialOwners::new(64, 0).is_err());
        assert!(ErgoPartialOwners::new(64, cuteafd_core::MAX_BUFFERED_PREFILL_UNITS + 1).is_err());
    }
}
