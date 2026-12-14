//! The KV records one launch stores and the programs it loads for them. The saved manifest is
//! checked before a program table can merge repeated names, then the whole table is checked
//! against it. BF16 and FP8 launches open and load their programs as before.

use super::draft;
use anyhow::{ensure, Context, Result};
use cuteafd_core::MlaKvLayout;
use cuteafd_ffi::{programs::{ProgramCapacities, Programs}, NativeLibrary};
use cuteafd_loader::families::kimi_k3::records::{DraftKv, KvFormats};
use sha2::{Digest, Sha256};
use std::{collections::{BTreeMap, HashMap}, path::Path};

/// The one choice of a start, from its target record and drafter options.
pub(super) fn formats(target: MlaKvLayout, draft: Option<&draft::Options>) -> Result<KvFormats> {
    KvFormats::new(target, draft.map_or(Ok(DraftKv::Absent), draft::Options::kv)?)
}

/// A manifest whose entries were checked for an integer launch.
pub(super) struct Checked {
    sha256: [u8; 32],
    manifest: serde_json::Value,
}

impl Checked {
    pub(super) fn manifest(&self) -> &serde_json::Value { &self.manifest }
    /// The checked contents' SHA-256, as a start's provenance report writes it.
    pub(super) fn sha256(&self) -> String { self.sha256.iter().map(|byte| format!("{byte:02x}")).collect() }

    fn read(path: &Path, formats: KvFormats) -> Result<Self> {
        let bytes = std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
        let manifest = serde_json::from_slice::<serde_json::Value>(&bytes)
            .with_context(|| format!("parsing {}", path.display()))?;
        formats.require_installed(&manifest).with_context(|| format!("checking {}", path.display()))?;
        Ok(Self { sha256: Sha256::digest(&bytes).into(), manifest })
    }

    /// [`open`] attaches this manifest itself, but a test's start opens its own table. Everything
    /// a table takes from a manifest must be the same, for both cards: it keeps both cards' plans.
    fn require_table(&self, programs: &Programs<'_>) -> Result<()> {
        [170, 188].into_iter().try_for_each(|sms| self.require_card(programs, sms))
    }

    fn require_card(&self, programs: &Programs<'_>, sms: u32) -> Result<()> {
        let mut manifest = self.manifest.clone();
        cuteafd_core::coordinator_programs::select_card_plans(&mut manifest, sms)?;
        // As `Programs` reads them.
        let capacity = |name: &str| manifest["capacities"][name].as_u64().and_then(|rows| usize::try_from(rows).ok());
        ensure!(programs.capacities() == ProgramCapacities { decode_rows: capacity("decode_rows"),
            prefill_rows: capacity("prefill_rows"), max_context: capacity("max_context") }, "program table: capacities differ");
        for (family, metadata) in manifest["families"].as_object().into_iter().flatten() {
            ensure!(programs.family_metadata(family)? == metadata, "program table: {family} metadata differs");
        }
        ensure!(manifest["families"].get("dense_trellis_k6").is_some() == programs.family_metadata("dense_trellis_k6").is_ok(),
            "program table: dense_trellis_k6 metadata differs");
        let entries = manifest["programs"].as_array().into_iter().flatten()
            .filter_map(|entry| Some((entry["name"].as_str()?, entry))).collect::<BTreeMap<_, _>>();
        ensure!(programs.names().count() == entries.len(), "program table: program count differs");
        for name in programs.names() {
            let entry = entries.get(name).with_context(|| format!("program table: {name} isn't in the checked manifest"))?;
            let spec = programs.spec_for_sms(name, sms.try_into()?)?;
            let pointers = entry["pointers"].as_array().into_iter().flatten()
                .map(|pointer| pointer["name"].as_str().unwrap_or_default().to_owned()).collect::<Vec<_>>();
            let scratch = entry["scratch_bytes_at_capacity"].as_object().into_iter().flatten()
                .filter_map(|(key, bytes)| Some((key.clone(), bytes.as_u64()?))).collect::<HashMap<_, _>>();
            ensure!(spec.pointers == pointers, "program table: {name} pointers differ");
            ensure!(u64::from(spec.capacity_rows) == entry["capacity_rows"].as_u64().unwrap_or(0),
                "program table: {name} capacity differs");
            ensure!(spec.geometry == entry["geometry"], "program table: {name} geometry differs");
            ensure!(spec.scratch == scratch, "program table: {name} scratch differs");
        }
        Ok(())
    }
}

/// A program table with the choice it was opened for. `startup::load_opened` takes both, so a
/// start can't use another choice's table.
pub(super) struct Opened<'a> {
    pub programs: Programs<'a>,
    formats: KvFormats,
    checked: Option<Checked>,
}

/// `library`'s programs with `path`'s manifest, checked first if `formats` has an integer record.
pub(super) fn open<'a>(library: &'a NativeLibrary, path: &Path, formats: KvFormats) -> Result<Opened<'a>> {
    let checked = formats.is_integer().then(|| Checked::read(path, formats)).transpose()?;
    let programs = table(library, path, checked.as_ref())?;
    Ok(Opened { programs, formats, checked })
}

/// `library`'s programs with the `checked` manifest itself, never read again. Without one, with
/// `path`'s.
fn table<'a>(library: &'a NativeLibrary, path: &Path, checked: Option<&Checked>) -> Result<Programs<'a>> {
    let programs = library.programs()?;
    match checked {
        Some(checked) => programs.with_manifest_value(checked.manifest.clone()),
        None => programs.with_manifest(path),
    }
}

impl Opened<'_> {
    /// Refuses a start whose own choice, manifest or table isn't the opened one. `path` is the
    /// start's manifest: each read of it must have the checked contents.
    pub(super) fn require_start(&self, path: &Path, formats: KvFormats) -> Result<Option<&Checked>> {
        ensure!(self.formats == formats && self.formats.programs() == formats.programs(),
            "Kimi programs were opened for {:?}, but this start stores {formats:?}", self.formats);
        ensure!(self.checked.is_some() == formats.is_integer(), "Kimi programs were opened without their manifest check");
        let Some(checked) = &self.checked else { return Ok(None) };
        ensure!(Checked::read(path, formats)?.sha256 == checked.sha256,
            "{} changed after its Kimi programs were opened", path.display());
        checked.require_table(&self.programs)?;
        Ok(Some(checked))
    }
}

/// The same checks for a test's start, which opens its own table. Serving can't skip [`open`].
#[cfg(test)]
pub(super) fn require_table(programs: &Programs<'_>, path: &Path, formats: KvFormats) -> Result<Option<Checked>> {
    if !formats.is_integer() { return Ok(None); }
    let checked = Checked::read(path, formats)?;
    checked.require_table(programs)?;
    Ok(Some(checked))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use cuteafd_core::PhysicalKvLayout;
    use cuteafd_ffi::native_library_lifetime_fixture::Fixture;
    use serde_json::{json, Value};

    /// `formats`' own KV programs, as their exporter records them, and one program of another kind.
    pub fn entries(formats: KvFormats) -> Vec<Value> {
        let entry = |name: &str, geometry: Value| json!({"name": name, "pointers": [{"name": "x"}], "scalars": [],
            "geometry": geometry, "capacity_rows": 64, "scratch_bytes_at_capacity": {"scratch": 16}});
        formats.programs().iter().map(|(name, record)| entry(name, if name.contains("_gather") {
            json!({"row_bytes": record.record_bytes(), "page_bytes": 64 * record.record_bytes()})
        } else { json!({"kv_cache": record.kernel_kv_cache(true)}) }))
            .chain([entry("kimik3_router_scores", json!({"experts": 896}))]).collect()
    }

    pub fn manifest(entries: &[Value]) -> Value {
        json!({"programs": entries, "capacities": {"decode_rows": 64},
            "families": {"dense_trellis_k6": {"abi_version": 1}, "other": {"a": 1}}})
    }

    pub fn write(path: &Path, manifest: &Value) { std::fs::write(path, manifest.to_string()).unwrap(); }

    fn integer() -> KvFormats { KvFormats::new(MlaKvLayout::I8, DraftKv::Mla(MlaKvLayout::I8)).unwrap() }

    /// Opens `saved` for `formats` with a library that has `library`'s programs.
    fn opened(formats: KvFormats, saved: &[Value], library: &[Value]) -> Result<()> {
        let fixture = Fixture::build_for_tests()?;
        let native = fixture.load()?;
        fixture.register_programs(&native, library)?;
        let path = fixture.directory().join("PROGRAMS.json");
        write(&path, &manifest(saved));
        open(&native, &path, formats)?.require_start(&path, formats).map(|_| ())
    }

    #[test]
    fn a_saved_manifest_must_list_each_program_once_before_its_table_is_built() {
        let formats = integer();
        let programs = entries(formats);
        opened(formats, &programs, &programs).unwrap();
        // A repeated entry in a missing one's place has the library's count and only its names,
        // whether or not it's a KV program.
        for (repeated, missing) in [(0, 1), (programs.len() - 1, 0), (0, programs.len() - 1)] {
            let mut saved = programs.clone();
            saved[missing] = programs[repeated].clone();
            let error = format!("{:#}", opened(formats, &saved, &programs).unwrap_err());
            assert!(error.contains("is listed more than once"), "{error}");
        }
        // A repeated program this launch doesn't use is refused, though none is missing.
        let saved = [&programs[..], &programs[programs.len() - 1..]].concat();
        let error = format!("{:#}", opened(formats, &saved, &programs).unwrap_err());
        assert!(error.contains("kimik3_router_scores is listed more than once"), "{error}");
        for missing in 0..programs.len() - 1 {
            let mut saved = programs.clone();
            let name = saved.remove(missing)["name"].as_str().unwrap().to_owned();
            // The library lacks it too, so only the check of this launch's sets can find it.
            let error = format!("{:#}", opened(formats, &saved, &saved).unwrap_err());
            assert!(error.contains("complete set of Kimi KV programs") && error.contains(&name), "{error}");
        }
    }

    #[test]
    fn a_table_takes_the_checked_manifest_even_if_the_file_changes() {
        let formats = integer();
        let programs = entries(formats);
        let fixture = Fixture::build_for_tests().unwrap();
        let native = fixture.load().unwrap();
        fixture.register_programs(&native, &programs).unwrap();
        let path = fixture.directory().join("PROGRAMS.json");
        write(&path, &manifest(&programs));
        let checked = Checked::read(&path, formats).unwrap();
        let mut other = manifest(&programs);
        other["programs"][0]["geometry"]["extra"] = 1.into();
        write(&path, &other);
        checked.require_table(&table(&native, &path, Some(&checked)).unwrap()).unwrap();
        // Reading the file again would have taken the changed contents.
        let error = checked.require_table(&table(&native, &path, None).unwrap()).unwrap_err().to_string();
        assert!(error.contains("geometry differs"), "{error}");
    }

    #[test]
    fn a_table_must_have_every_field_of_the_checked_manifest() {
        let formats = integer();
        let programs = entries(formats);
        let changed_from = |programs: &[Value], change: &dyn Fn(&mut Value)| {
            let mut other = manifest(programs);
            change(&mut other);
            let fixture = Fixture::build_for_tests().unwrap();
            let native = fixture.load().unwrap();
            fixture.register_programs(&native, programs).unwrap();
            let (path, read) = (fixture.directory().join("PROGRAMS.json"), fixture.directory().join("read.json"));
            write(&path, &manifest(programs));
            write(&read, &other);
            // The table came from other contents, and the file was the checked one before and after.
            let table = native.programs().unwrap().with_manifest(&read).unwrap();
            let checked = Checked::read(&path, formats).unwrap();
            let opened = Opened { programs: table, formats, checked: Some(checked) };
            let start = opened.require_start(&path, formats).map(|_| ()).map_err(|error| format!("{error:#}"));
            let direct = require_table(&opened.programs, &path, formats).map(|_| ()).map_err(|error| format!("{error:#}"));
            assert_eq!(start, direct);
            start
        };
        let changed = |change: &dyn Fn(&mut Value)| changed_from(&programs, change);
        changed(&|_| {}).unwrap();
        // A table keeps both cards' plans, so a difference in either one counts. The fixture has
        // 1 SM, so it uses plan 0 (170 SMs); plan 1 (188 SMs) is only the other card's.
        for index in [0, programs.len() - 1] {
            let mut planned = programs.clone();
            let entry = planned[index].clone();
            planned[index]["card_plans"] = [170, 188].map(|sms| json!({"sm_count": sms, "geometry": entry["geometry"],
                "scratch_bytes_at_capacity": entry["scratch_bytes_at_capacity"]})).into_iter().collect();
            changed_from(&planned, &|_| {}).unwrap();
            for card in [0, 1] {
                for (message, field, key) in [("geometry differs", "geometry", "extra"),
                    ("scratch differs", "scratch_bytes_at_capacity", "scratch")] {
                    let error = changed_from(&planned, &|manifest|
                        manifest["programs"][index]["card_plans"][card][field][key] = 32.into()).unwrap_err();
                    assert!(error.contains(message), "{index} {card}: {error}");
                }
            }
        }
        // The last entry isn't a KV program: everything the table holds must match.
        for index in [0, programs.len() - 1] {
            for (message, change) in [
                ("geometry differs", Box::new(|entry: &mut Value| entry["geometry"]["extra"] = 1.into()) as Box<dyn Fn(&mut Value)>),
                ("pointers differ", Box::new(|entry| entry["pointers"][0]["name"] = "y".into())),
                ("capacity differs", Box::new(|entry| entry["capacity_rows"] = 128.into())),
                ("scratch differs", Box::new(|entry| entry["scratch_bytes_at_capacity"]["scratch"] = 32.into())),
            ] {
                let error = changed(&|manifest| change(&mut manifest["programs"][index])).unwrap_err();
                assert!(error.contains(message), "{error}");
            }
        }
        for (message, change) in [
            ("capacities differ", Box::new(|manifest: &mut Value| manifest["capacities"]["max_context"] = 1.into()) as Box<dyn Fn(&mut Value)>),
            ("dense_trellis_k6 metadata differs", Box::new(|manifest| manifest["families"]["dense_trellis_k6"]["abi_version"] = 2.into())),
            ("other metadata differs", Box::new(|manifest| manifest["families"]["other"]["a"] = 2.into())),
        ] {
            let error = changed(&change).unwrap_err();
            assert!(error.contains(message), "{error}");
        }
    }

    #[test]
    fn a_bf16_or_fp8_start_opens_its_table_as_before() {
        let formats = KvFormats::new(MlaKvLayout::Fp8, DraftKv::Absent).unwrap();
        let programs = entries(integer());
        // Irrelevant integer geometry is not checked by a non-integer start.
        let mut saved = programs.clone();
        saved[0]["geometry"] = json!({"kv_cache": "other"});
        opened(formats, &saved, &programs).unwrap();

        // Unique names are required for every launch, independently of its KV format.
        saved[1] = saved[0].clone();
        let error = opened(formats, &saved, &programs).unwrap_err();
        assert!(error.to_string().contains("manifest lists repeated program"), "{error}");
    }
}
