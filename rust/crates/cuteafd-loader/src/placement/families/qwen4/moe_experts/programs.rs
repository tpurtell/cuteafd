//! Offline rank-program receipts used to price native workspaces before linking a serving package.
use super::{ExpertArena, LayerUnits, HIDDEN, PACKAGE};
use crate::placement::planner::{Activation, Allocation, ByteCurve, Component, Contract, Device, Lifetime, Location};
use cuteafd_core::memory_layout::Category;
use cuteafd_ffi::qwen4_moe::{receipt_pointers, Declaration};
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};

#[derive(Debug, thiserror::Error)]
pub enum ProgramError {
    #[error("read {0}: {1}")]
    Io(PathBuf, #[source] std::io::Error),
    #[error("invalid native expert metadata: {0}")]
    Json(#[from] serde_json::Error),
    #[error("native expert digest mismatch: {0}")]
    Digest(PathBuf),
    #[error("unsupported native expert ABI or geometry: {0}")]
    Geometry(String),
    #[error("missing {name} SM{arch} capacity {capacity} with {owned} physical units")]
    Missing { name: String, arch: u32, capacity: usize, owned: usize },
    #[error("{0}: rank, unit map or first-unit lookup differs from native export")]
    Binding(String),
}

#[derive(Deserialize)]
struct Index {
    package: String,
    programs: Vec<Entry>,
}

#[derive(Deserialize)]
struct Entry {
    name: String,
    path: String,
    arch: u32,
    units: usize,
    owned_units: usize,
    max_rows: usize,
    bindings: usize,
    scratch_bytes: u64,
    sha256: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
struct RankBinding {
    world: usize,
    rank: usize,
    layer: usize,
    owned_units: usize,
    unit_map_fingerprint: String,
    first_unit_le_i16_sha256: String,
}

#[derive(Deserialize)]
struct Receipt {
    schema: String,
    name: String,
    arch: u32,
    geometry: Value,
    abi: Value,
    header: Value,
    scratch_bytes: BTreeMap<String, u64>,
    object_sha256: String,
    rank_bindings: Vec<RankBinding>,
}

type GeometryKey = (u32, usize, usize, usize); // SM, capacity, units per present expert, physical units
type RankKey = (usize, usize, usize); // world, rank, layer

#[derive(Debug)]
pub struct NativeProgram {
    object: PathBuf,
    object_sha256: String,
    header_sha256: String,
    symbol: String,
    declaration: Declaration,
    scratch_bytes: u64,
    bindings: BTreeMap<RankKey, RankBinding>,
}
impl NativeProgram {
    pub fn declaration(&self) -> &Declaration {
        &self.declaration
    }
    pub fn object(&self) -> &Path {
        &self.object
    }
    pub fn object_sha256(&self) -> &str {
        &self.object_sha256
    }
    pub fn scratch_bytes(&self) -> u64 {
        self.scratch_bytes
    }
}

#[derive(Debug)]
pub struct OfflinePrograms(BTreeMap<GeometryKey, NativeProgram>);

pub(in crate::placement::families::qwen4) struct UnionProgramRecord {
    pub arch: u32,
    pub max_rows: usize,
    pub units_per_expert: usize,
    pub owned_units: usize,
    pub scratch_bytes: u64,
    pub object_sha256: String,
    pub declaration: Declaration,
}

fn bytes(path: &Path) -> Result<Vec<u8>, ProgramError> {
    std::fs::read(path).map_err(|err| ProgramError::Io(path.into(), err))
}

fn verified(dir: &Path, leaf: &str, entry: &Entry) -> Result<Vec<u8>, ProgramError> {
    let path = dir.join(leaf);
    let value = bytes(&path)?;
    let digest = format!("{:x}", Sha256::digest(&value));
    if entry.sha256.get(leaf) != Some(&digest) {
        return Err(ProgramError::Digest(path));
    }
    Ok(value)
}

fn header_declares(header: &str, stem: &str, symbol: &str) -> bool {
    symbol.starts_with(&format!("_mlir_{stem}__"))
        && symbol.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        && header.contains(&format!("void {symbol}(void **args, int32_t num_args);"))
        && ["cuda_init", "cuda_load_to_device"]
            .iter()
            .all(|suffix| header.contains(&format!("void _mlir_{stem}_{suffix}(void **);")))
}

impl OfflinePrograms {
    #[cfg(test)]
    pub(in crate::placement::families::qwen4) fn remove_capacity_for_test(&mut self, arch: u32, capacity: usize) {
        self.0.retain(|&(sm, rows, _, _), _| sm != arch || rows != capacity);
    }

    /// Construct from verified production union-role manifest/sidecar records.
    /// Rank unit-map and first-unit lookup bindings are derived deterministically from the
    /// topology rule (`LayerUnits`) and validated against `(units_per_expert, owned_units)`.
    pub(in crate::placement::families::qwen4) fn from_union_records(
        records: Vec<UnionProgramRecord>,
    ) -> Result<Self, ProgramError> {
        if records.is_empty() {
            return Err(ProgramError::Geometry("empty union program set".into()));
        }
        // Precompute all deterministic (world, rank, layer) unit maps grouped by (units, owned_units).
        let mut topology_bindings: BTreeMap<(usize, usize), BTreeMap<RankKey, RankBinding>> = BTreeMap::new();
        for world in 1..=8 {
            for rank in 0..world {
                for layer in 0..41 {
                    let units_map = LayerUnits::new(super::ExpertHome::Spark { world, rank }, layer)
                        .map_err(|_| ProgramError::Geometry(format!("topology w{world} r{rank} l{layer}")))?;
                    let map = units_map.map();
                    let owned = map.resident_units();
                    let units = map.experts.iter().map(Vec::len).max().unwrap_or_default();
                    let lookup: Vec<u8> = units_map.first_unit().iter().flat_map(|v| v.to_le_bytes()).collect();
                    let binding = RankBinding {
                        world,
                        rank,
                        layer,
                        owned_units: owned,
                        unit_map_fingerprint: map.fingerprint(),
                        first_unit_le_i16_sha256: format!("{:x}", Sha256::digest(lookup)),
                    };
                    topology_bindings.entry((units, owned)).or_default().insert((world, rank, layer), binding);
                }
            }
        }
        let mut programs = BTreeMap::new();
        for rec in records {
            if !matches!(rec.arch, 120 | 121)
                || !matches!(rec.units_per_expert, 1 | 2 | 4)
                || !(1..=i32::MAX as usize).contains(&rec.max_rows)
                || !(1..=1024).contains(&rec.owned_units)
                || rec.scratch_bytes == 0
            {
                return Err(ProgramError::Geometry(format!(
                    "sm{}-r{}-u{}-n{}",
                    rec.arch, rec.max_rows, rec.units_per_expert, rec.owned_units
                )));
            }
            let bindings = topology_bindings
                .get(&(rec.units_per_expert, rec.owned_units))
                .ok_or_else(|| {
                    ProgramError::Geometry(format!(
                        "unsupported union geometry u{}-n{}",
                        rec.units_per_expert, rec.owned_units
                    ))
                })?;
            let mut cloned_bindings = BTreeMap::new();
            for (&k, b) in bindings {
                cloned_bindings.insert(
                    k,
                    RankBinding {
                        world: b.world,
                        rank: b.rank,
                        layer: b.layer,
                        owned_units: b.owned_units,
                        unit_map_fingerprint: b.unit_map_fingerprint.clone(),
                        first_unit_le_i16_sha256: b.first_unit_le_i16_sha256.clone(),
                    },
                );
            }
            let key = (rec.arch, rec.max_rows, rec.units_per_expert, rec.owned_units);
            let name = rec.declaration.name().to_owned();
            let program = NativeProgram {
                object: PathBuf::from(format!("{name}.o")),
                object_sha256: rec.object_sha256,
                header_sha256: String::new(),
                symbol: name,
                declaration: rec.declaration,
                scratch_bytes: rec.scratch_bytes,
                bindings: cloned_bindings,
            };
            if programs.insert(key, program).is_some() {
                return Err(ProgramError::Geometry(format!("duplicate union geometry {:?}", key)));
            }
        }
        Ok(Self(programs))
    }

    /// index_path names the trusted export inventory. The root holds unpacked offline objects.
    /// Validate the bounded geometry names and file identities once, before binding any layer.
    pub fn open(index_path: &Path, root: &Path) -> Result<Self, ProgramError> {
        let index: Index = serde_json::from_slice(&bytes(index_path)?)?;
        if index.package != PACKAGE || index.programs.is_empty() {
            return Err(ProgramError::Geometry(index.package));
        }
        let mut programs = BTreeMap::new();
        for e in index.programs {
            let key = (e.arch, e.max_rows, e.units, e.owned_units);
            if !matches!(e.arch, 120 | 121)
                || !matches!(e.units, 1 | 2 | 4)
                || !(1..=i32::MAX as usize).contains(&e.max_rows)
                || !(1..=1024).contains(&e.owned_units)
                || e.name != format!("qwen4moe_w8a8_h2048_i512_u{}", e.units)
                || e.path != format!("sm{}-r{}-u{}-n{}", e.arch, e.max_rows, e.units, e.owned_units)
            {
                return Err(ProgramError::Geometry(e.path));
            }
            let dir = root.join(&e.path);
            let receipt: Receipt = serde_json::from_slice(&verified(&dir, "receipt.json", &e)?)?;
            let object = format!("{}.o", e.name);
            verified(&dir, &object, &e)?;
            let header = verified(&dir, &format!("{}.h", e.name), &e)?;
            let symbol = receipt.header["symbol"].as_str().unwrap_or_default();
            if !header_declares(&String::from_utf8_lossy(&header), &e.name, symbol)
                || e.sha256.get(&object) != Some(&receipt.object_sha256)
            {
                return Err(ProgramError::Geometry(e.path));
            }
            let program = receipt.bindings(&e, dir.join(object))?;
            if programs.insert(key, program).is_some() {
                return Err(ProgramError::Geometry(e.path));
            }
        }
        Ok(Self(programs))
    }

    /// capacity is a statically selected program capacity. No live row count enters selection.
    pub fn bind(&self, layer: &LayerUnits, arch: u32, capacity: usize) -> Result<&NativeProgram, ProgramError> {
        let map = layer.map();
        let owned = map.resident_units();
        let units = map.experts.iter().map(Vec::len).max().unwrap_or_default();
        let p = self.0.get(&(arch, capacity, units, owned)).ok_or_else(|| ProgramError::Missing {
            name: layer.program().into(),
            arch,
            capacity,
            owned,
        })?;
        let lookup: Vec<u8> = layer.first_unit().iter().flat_map(|v| v.to_le_bytes()).collect();
        let binding = p.bindings.get(&(map.world, map.rank, map.layer));
        if !binding.is_some_and(|b| {
            b.unit_map_fingerprint == map.fingerprint()
                && b.first_unit_le_i16_sha256 == format!("{:x}", Sha256::digest(lookup))
        }) {
            return Err(ProgramError::Binding(p.object.display().to_string()));
        }
        Ok(p)
    }

    /// Export each object separately. Several geometries share the same generated linker symbols.
    /// The caller owns an empty private staging directory and publishes it only after success.
    pub fn write_source_declarations(&self, staging: &Path) -> anyhow::Result<()> {
        use anyhow::{ensure, Context};
        use std::fs;
        for ((arch, _, _, _), p) in &self.0 {
            let dir = staging.join(p.declaration.name());
            fs::create_dir(&dir)?;
            let stem = p.object.file_stem().and_then(|s| s.to_str()).context("expert object name")?;
            for (ext, expected) in [("o", &p.object_sha256), ("h", &p.header_sha256)] {
                let path = p.object.with_extension(ext);
                let data = bytes(&path)?;
                ensure!(format!("{:x}", Sha256::digest(&data)) == *expected, "changed export {}", path.display());
                fs::write(dir.join(format!("{stem}.{ext}")), data)?;
            }
            let manifest = json!({"programs":[p.declaration.record()]});
            fs::write(dir.join("dsv4_programs.json"), serde_json::to_vec_pretty(&manifest)?)?;
            let table = format!(
                concat!(
                    "#pragma once\n#include \"{stem}.h\"\n#define CUTEAFD_DSV4_CC_MINOR {minor}\n",
                    "#define CUTEAFD_DSV4_PROGRAMS {{\"{name}\", _mlir_{stem}_cuda_init, ",
                    "_mlir_{stem}_cuda_load_to_device, {symbol}, 12, \"i\", 0}}\n"
                ),
                stem = stem,
                minor = arch % 10,
                name = p.declaration.name(),
                symbol = p.symbol
            );
            fs::write(dir.join("dsv4_programs.h"), table)?;
        }
        Ok(())
    }
}

impl Receipt {
    fn bindings(self, e: &Entry, object: PathBuf) -> Result<NativeProgram, ProgramError> {
        let bad = || ProgramError::Geometry(e.path.clone());
        let g = &self.geometry;
        if self.schema != "qwen4moe.w8a8-rank-program.v1"
            || self.name != e.name
            || self.arch != e.arch
            || g["units_per_expert"] != e.units
            || g["owned_units"] != e.owned_units
            || g["max_rows"] != e.max_rows
            || self.header["argument_count"] != 14
            || self.scratch_bytes.get("scratch") != Some(&e.scratch_bytes)
            || e.scratch_bytes == 0
            || e.bindings == 0
            || self.rank_bindings.len() != e.bindings
        {
            return Err(bad());
        }
        let n = e.owned_units;
        let pointers = receipt_pointers(n);
        if self.abi["pointers"] != pointers
            || self.abi["scalars"] != json!([["rows", "int32"]])
            || self.abi["stream"] != "stream"
        {
            return Err(bad());
        }

        let mut bindings = BTreeMap::new();
        for b in self.rank_bindings {
            let key = (b.world, b.rank, b.layer);
            if b.owned_units != n || b.layer >= 41 {
                return Err(bad());
            }
            // Unit ownership depends on topology, independent of the physical role's SM.
            let rank = LayerUnits::new(super::ExpertHome::Spark { world: b.world, rank: b.rank }, b.layer)
                .map_err(|_| bad())?;
            let present = rank.map().experts.iter().filter(|units| !units.is_empty()).count();
            if rank.map().resident_units() != n || present * e.units != n || rank.program() != e.name {
                return Err(bad());
            }
            if bindings.insert(key, b).is_some() {
                return Err(bad());
            }
        }
        let declaration = Declaration::from_receipt(
            e.arch,
            g,
            e.sha256.get("receipt.json").ok_or_else(bad)?,
            &self.object_sha256,
            e.scratch_bytes,
        )
        .map_err(|_| bad())?;
        Ok(NativeProgram {
            object,
            object_sha256: self.object_sha256,
            header_sha256: e.sha256.get(&format!("{}.h", e.name)).ok_or_else(bad)?.clone(),
            symbol: self.header["symbol"].as_str().ok_or_else(bad)?.into(),
            declaration,
            scratch_bytes: e.scratch_bytes,
            bindings,
        })
    }
}

/// One serialized execution slot owns one maximum scratch and one BF16 rank reply across its layers.
/// Concurrent lanes or prefill units require distinct slots. A Spark slot is a receiving slot
/// (`ExpertSlot::received`): each launch writes into the caller's reply slot or the worker's own
/// output plane, so it owns no result plane and `output_bytes` is zero.
#[derive(Debug)]
pub struct SlotWorkspace {
    pub scratch_bytes: u64,
    pub output_bytes: u64,
    location: Location,
}
impl SlotWorkspace {
    pub fn for_arenas(
        programs: &OfflinePrograms,
        arenas: &[ExpertArena],
        arch: u32,
        capacity: usize,
    ) -> Result<Self, ProgramError> {
        if capacity == 0 {
            return Err(ProgramError::Geometry("zero expert slot capacity".into()));
        }
        let location = arenas.first().ok_or_else(|| ProgramError::Geometry("empty expert slot".into()))?.location;
        if !matches!((arch, location.device), (120, Device::Coordinator(_)) | (121, Device::Spark(_))) {
            return Err(ProgramError::Geometry(format!("SM{arch} at {location:?}")));
        }
        let mut scratch_bytes = 0;
        for arena in arenas {
            if arena.location != location {
                return Err(ProgramError::Geometry("mixed physical ranks in one slot".into()));
            }
            for layer in &arena.layers {
                scratch_bytes = scratch_bytes.max(programs.bind(layer, arch, capacity)?.scratch_bytes);
            }
        }
        if scratch_bytes == 0 {
            return Err(ProgramError::Geometry("expert slot has no bound layers".into()));
        }
        let output_bytes = match location.device {
            Device::Coordinator(_) => capacity as u64 * HIDDEN as u64 * 2,
            Device::Spark(_) | Device::Host => 0,
        };
        Ok(Self { scratch_bytes, output_bytes, location })
    }

    /// The caller supplies a unique physical slot ID and its scheduling lifetime.
    pub fn add_to_contract(&self, contract: &mut Contract, slot: &str, lifetime: Lifetime, activation: Activation) {
        for (suffix, bytes) in [("scratch", self.scratch_bytes), ("out", self.output_bytes)] {
            if bytes == 0 {
                continue;
            }
            let owner = Allocation::buffer(
                format!("{PACKAGE}.{slot}.{suffix}"),
                self.location,
                bytes,
                lifetime,
                Category::Workspace,
                format!("routed expert {suffix}"),
            );
            let mut component = Component::allocation(
                owner,
                ByteCurve::fixed(bytes, contract.maximum_pages),
                false,
                contract.maximum_pages,
            );
            component.activation = activation.clone();
            contract.components.push(component);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::placement::families::qwen4::moe_experts::{ExpertHome, ExpertSet};

    #[test]
    fn recorded_tp5_native_binding_requires_exact_rank_lookup_and_abi() -> anyhow::Result<()> {
        // Source ce57eebf: unmodified geometry, ABI, workspace, object identity and first binding
        // of sm120-r64-u1-n205. Only the other rank rows and the index binding count are trimmed.
        let fixture: Value =
            serde_json::from_str(include_str!("../../../../../tests/fixtures/qwen4_moe_fp8_native_excerpt.json"))?;
        let e: Entry = serde_json::from_value(fixture["entry"].clone())?;
        let parse = |v: Value| serde_json::from_value::<Receipt>(v)?.bindings(&e, PathBuf::from("offline.o"));
        let verified = parse(fixture["receipt"].clone())?;
        let p = OfflinePrograms(BTreeMap::from([((120, 64, 1, 205), verified)]));
        let rank = LayerUnits::new(ExpertHome::Spark { world: 5, rank: 0 }, 0)?;
        assert_eq!(p.bind(&rank, 120, 64)?.scratch_bytes(), 2_572_880);
        assert!(p.bind(&rank, 121, 64).is_err());
        assert!(p.bind(&rank, 120, 63).is_err());
        let mut wrong_lookup = fixture["receipt"].clone();
        wrong_lookup["rank_bindings"][0]["first_unit_le_i16_sha256"] = "incorrect".into();
        let wrong = OfflinePrograms(BTreeMap::from([((120, 64, 1, 205), parse(wrong_lookup)?)]));
        assert!(matches!(wrong.bind(&rank, 120, 64), Err(ProgramError::Binding(_))));
        let mut wrong_world = fixture["receipt"].clone();
        wrong_world["rank_bindings"][0]["world"] = 4.into();
        assert!(matches!(parse(wrong_world), Err(ProgramError::Geometry(_))));
        let mut wrong_dtype = fixture["receipt"].clone();
        wrong_dtype["abi"]["pointers"][5][1] = "uint8".into();
        assert!(matches!(parse(wrong_dtype), Err(ProgramError::Geometry(_))));
        let mut wrong_workspace = fixture["receipt"].clone();
        wrong_workspace["geometry"]["scratch_regions"]["down_out"][1] = 1.into();
        assert!(matches!(parse(wrong_workspace), Err(ProgramError::Geometry(_))));
        Ok(())
    }

    #[test]
    fn slot_owns_exact_exported_buffers_on_its_physical_device() -> anyhow::Result<()> {
        use crate::placement::planner::{ComponentKind, PhaseOrder};
        // First genuine rank binding of each linked native receipt, ce57eebf.
        let fixtures: Vec<Value> =
            serde_json::from_str(include_str!("../../../../../tests/fixtures/qwen4_moe_fp8_slot_receipts.json"))?;
        let mut programs = BTreeMap::new();
        for fixture in fixtures {
            let entry: Entry = serde_json::from_value(fixture["entry"].clone())?;
            let receipt: Receipt = serde_json::from_value(fixture["receipt"].clone())?;
            programs.insert(
                (entry.arch, entry.max_rows, entry.units, entry.owned_units),
                receipt.bindings(&entry, entry.path.clone().into())?,
            );
        }
        let programs = OfflinePrograms(programs);
        let geometry = crate::families::qwen4::config::Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../../tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        for (home, arch, scratch) in [
            (ExpertHome::Rtx { world: 1, rank: 0 }, 120, 3_562_064),
            (ExpertHome::Spark { world: 5, rank: 0 }, 121, 2_572_880),
        ] {
            let mut arenas = ExpertArena::assigned(&geometry, home, 0..1, false)?;
            assert!(matches!(
                SlotWorkspace::for_arenas(&programs, &arenas, 241 - arch, 64),
                Err(ProgramError::Geometry(_))
            ));
            assert!(matches!(SlotWorkspace::for_arenas(&programs, &arenas, arch, 0), Err(ProgramError::Geometry(_))));
            let slot = SlotWorkspace::for_arenas(&programs, &arenas, arch, 64)?;
            let mut contract = Contract {
                phase_order: PhaseOrder::TARGET_THEN_DRAFT,
                spark_reply_formats: None,
                resident_weight_limit: None,
                page_rows: 64,
                pool_page_multiple: 1,
                maximum_pages: 5,
                gpus: 1,
                variables: vec![],
                requires: vec![],
                components: vec![],
            };
            let activation = Activation::choice(1, 2);
            slot.add_to_contract(&mut contract, "decode0", Lifetime::TARGET, activation.clone());
            // A Spark slot receives into the caller's planes: scratch only, no phantom result plane.
            let owners: &[(&str, u64)] = if arch == 120 { &[("scratch", scratch), ("out", 262_144)] }
                else { &[("scratch", scratch)] };
            assert_eq!(slot.output_bytes, owners.get(1).map_or(0, |owner| owner.1));
            assert_eq!(contract.components.len(), owners.len());
            for (c, &(suffix, size)) in contract.components.iter().zip(owners) {
                let ComponentKind::Allocation { template, deferred, .. } = &c.kind else {
                    panic!("expected allocation")
                };
                assert!(!deferred);
                assert_eq!(template.id, format!("{PACKAGE}.decode0.{suffix}"));
                assert_eq!(template.group, format!("routed expert {suffix}"));
                assert_eq!(
                    (template.category, template.bytes, template.location, template.lifetime),
                    (Category::Workspace, size, arenas[0].location, Lifetime::TARGET)
                );
                assert_eq!(c.bytes, ByteCurve::fixed(size, 5));
                assert_eq!(c.activation, activation);
            }
            arenas[0].layers.clear();
            assert!(matches!(SlotWorkspace::for_arenas(&programs, &arenas, arch, 64), Err(ProgramError::Geometry(_))));
        }
        Ok(())
    }

    /// The widened package's expected role table (sparkinfer origin/work/agy/qwen4-wide-spark-267-fork
    /// 29eac503 inventories, reconciled by the #269 post-wide qualification kit's check.py into
    /// expected-role-ids.json, SHA-256 335984ca...). No pin is bumped: the linked role roots await
    /// integration, so the real-header study keeps the old roles' five missing TP5/4096 programs.
    #[test]
    fn widened_role_ids_cover_every_tp5_prefill_rank() -> anyhow::Result<()> {
        use base64::{engine::general_purpose::URL_SAFE_NO_PAD, Engine};
        use std::collections::{BTreeMap, BTreeSet};
        const KIT: &str = include_str!("../../../../../tests/fixtures/qwen4_moe_expected_role_ids.json");
        assert_eq!(format!("{:x}", Sha256::digest(KIT)),
            "335984ca5c7c77b600bef52e1296bc2e5796c50e42f3debf2ca1991b18d40431");
        let kit: Value = serde_json::from_str(KIT)?;
        let g = crate::families::qwen4::config::Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../../tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        for (role, arch) in [("coordinator", 120u32), ("spark", 121)] {
            let entry = &kit["roles"][role];
            assert_eq!(entry["sm"], arch);
            // Every expected table name is the receipt-derived routed name the linker binds.
            let mut table = BTreeMap::new();
            for row in entry["expected_table_rows"].as_array().unwrap() {
                let geometry = row["geometry"].as_str().unwrap();
                let key: Vec<usize> = geometry.strip_prefix(&format!("sm{arch}-r")).unwrap()
                    .split(['-', 'u', 'n']).filter(|part| !part.is_empty()).map(str::parse).collect::<Result<_, _>>()?;
                let receipt = row["receipt_sha256"].as_str().unwrap();
                let digest: Vec<u8> = (0..32).map(|i| u8::from_str_radix(&receipt[2 * i..2 * i + 2], 16)).collect::<Result<_, _>>()?;
                assert_eq!(row["table_name"], format!("qwen4moe_fp8_{}", URL_SAFE_NO_PAD.encode(digest)), "{geometry}");
                let old = row["old_role_contains"].as_bool().unwrap();
                assert!(table.insert((key[0], key[1], key[2]), old).is_none(), "{geometry}");
            }
            assert_eq!(table.len(), 32);
            assert_eq!(table.values().filter(|old| **old).count(), 13);
            // TP5/4096, zero onboard: each Spark rank holds every target layer and the MTP layer.
            let mut missing_old = BTreeSet::new();
            for rank in 0..5 {
                let arenas = ExpertArena::assigned(&g, ExpertHome::Spark { world: 5, rank }, 0..40, true)?;
                let layers: Vec<_> = arenas.iter().flat_map(|arena| &arena.layers).collect();
                assert_eq!(layers.len(), 41);
                for layer in layers {
                    let map = layer.map();
                    let key = (4096, map.experts.iter().map(Vec::len).max().unwrap_or_default(), map.resident_units());
                    let old = table.get(&key).unwrap_or_else(|| panic!("{role}: no widened program for {key:?}"));
                    if !old {
                        missing_old.insert(rank);
                    }
                    if map.layer == 0 {
                        assert_eq!(key, (4096, 1, if rank == 4 { 204 } else { 205 }));
                    }
                }
            }
            // The old roles lack a 4096 program on every one of the five Spark ranks.
            assert_eq!(missing_old.len(), 5, "{role}");
        }
        Ok(())
    }

    #[test]
    #[ignore = "set CUTEAFD_QWEN4_MOE_NATIVE_INDEX and CUTEAFD_QWEN4_MOE_NATIVE_ROOT to native offline exports"]
    fn exported_geometry_objects_bind_all_actual_rank_maps() -> anyhow::Result<()> {
        let index = std::env::var("CUTEAFD_QWEN4_MOE_NATIVE_INDEX")?;
        let root = std::env::var("CUTEAFD_QWEN4_MOE_NATIVE_ROOT")?;
        let p = OfflinePrograms::open(Path::new(&index), Path::new(&root))?;
        let g = crate::families::qwen4::config::Qwen4Config::from_moe_hf(&serde_json::from_str(include_str!(
            "../../../../../tests/fixtures/qwen4_moe_text_config.json"
        ))?)?;
        let mut selections = 0;
        for arch in [120, 121] {
            for world in 1..=8 {
                for rank in 0..world {
                    let home = ExpertHome::Spark { world, rank };
                    let arenas = [
                        ExpertArena::build(&g, home, ExpertSet::Target(0..40))?,
                        ExpertArena::build(&g, home, ExpertSet::Mtp)?,
                    ];
                    for capacity in [64, 128, 4096] {
                        for layer in arenas[0].layers.iter().chain(&arenas[1].layers) {
                            let expected = match (capacity, layer.program()) {
                                (64, "qwen4moe_w8a8_h2048_i512_u1") => 2_572_880,
                                (64, "qwen4moe_w8a8_h2048_i512_u2") => 2_902_608,
                                (64, "qwen4moe_w8a8_h2048_i512_u4") => 3_562_064,
                                (128, "qwen4moe_w8a8_h2048_i512_u1") => 5_141_712,
                                (128, "qwen4moe_w8a8_h2048_i512_u2") => 5_801_168,
                                (128, "qwen4moe_w8a8_h2048_i512_u4") => 7_120_080,
                                (4096, "qwen4moe_w8a8_h2048_i512_u1") => 164_409_296,
                                (4096, "qwen4moe_w8a8_h2048_i512_u2") => 185_511_888,
                                (4096, "qwen4moe_w8a8_h2048_i512_u4") => 227_717_072,
                                _ => unreachable!(),
                            };
                            assert_eq!(p.bind(layer, arch, capacity)?.scratch_bytes(), expected);
                            selections += 1;
                        }
                        if arch == 121 {
                            let slot = SlotWorkspace::for_arenas(&p, &arenas, arch, capacity)?;
                            assert_eq!(slot.output_bytes, capacity as u64 * 2 * 2048);
                        }
                    }
                    assert!(matches!(p.bind(&arenas[0].layers[0], arch, 256), Err(ProgramError::Missing { .. })));
                }
            }
        }
        assert_eq!(selections, 2952 * 3);
        let names: std::collections::BTreeSet<_> = p.0.values().map(|p| p.declaration().name()).collect();
        assert_eq!((p.0.len(), names.len()), (64, 64));
        let legacy: Value = serde_json::from_slice(&std::fs::read(
            cuteafd_core::paths::placement_inputs_manifest().expect("published placement inputs"),
        )?)?;
        let legacy = legacy["programs"].as_array().expect("published program records");
        assert!(!legacy.is_empty());
        assert!(legacy.iter().all(|r| !names.contains(r["name"].as_str().unwrap())));
        for p in p.0.values() {
            let stem = p.object.file_stem().unwrap().to_str().unwrap();
            let header = std::fs::read_to_string(p.object.with_extension("h"))?;
            for suffix in ["cuda_init", "cuda_load_to_device"] {
                let missing = header.replace(&format!("_mlir_{stem}_{suffix}("), "missing(");
                assert!(!header_declares(&missing, stem, &p.symbol));
            }
        }
        Ok(())
    }
}
