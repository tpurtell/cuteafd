//! Exercise receipt validation directly. Corrupting an on-disk link alone
//! invalidates its address before any semantic check can run.
use super::*;

const DSO: &str = "libcuteafd_exl3.so";
const DIR: &str = "rtx-tp1/m1";
const PYDEF: &str = "src:python/tools/aot/package_exl3_aot.py|_compile_exl3_variant";
const MODULE: &str = "src:third_party/sparkinfer/b12x/__init__.py";

struct Case {
    image: InstalledExperts,
    plans: BTreeMap<String, Value>,
    receipts: Value,
    files: BTreeMap<String, Member>,
}

impl Case {
    fn new() -> io::Result<Self> {
        // Source observations from the installed V4.1 MUL1 m1 export. Use
        // local file bytes solely to exercise the Rust storage contract.
        let module = "3e2b674f96f34c294ceefe93babb993dd3dc775b9f39269c5de950634e4749cb";
        let definition = "24e38e60fbd2eba032320be3b315c341671b2f550ab9508a752a6dc42b333fe8";
        let tools = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let runtime = tools.join("Cargo.toml");
        let bytes = fs::metadata(&runtime)?.len();
        let sha256 = digest(File::open(&runtime)?)?;
        let image = InstalledExperts {
            family: "exl3",
            role: "coordinator",
            runtime,
            tools,
            settings: json!({"CUTLASS_DSL_VERSION":"4.4.2"}),
            toolchain: key("toolchain")?,
            bridge: key("packager")?,
            sources: SourceHashes::for_test((MODULE, module), (PYDEF, definition)),
        };
        let prediction = json!({"compute":[12,0],"capacity":1,"bits":[25,3]});
        let receipts = json!([{
            "schema":1, "directories":[DIR], "object_sha256":sha256, "files":{(DSO): sha256},
            "identity":{"recipe":"_compile_exl3_variant","prediction":prediction,
                        "static_environment":image.settings},
            "checks":{(format!("pydef|{PYDEF}")):definition,(format!("file|{MODULE}")):module}
        }]);
        let plans = BTreeMap::from([(DIR.to_owned(), prediction)]);
        let files = BTreeMap::from([(format!("{DIR}/{DSO}"), Member { bytes, sha256 })]);
        let case = Self {
            image,
            plans,
            receipts,
            files,
        };
        case.validate()?;
        Ok(case)
    }

    fn validate(&self) -> io::Result<()> {
        self.image.validate_exl3(
            &self.plans,
            &serde_json::to_vec(&self.receipts)?,
            Some(&self.files),
        )
    }
}

#[test]
fn compiler_checks_recipe_schema_and_settings_are_mandatory() -> io::Result<()> {
    for (pointer, wrong) in [
        ("/0/schema", json!(2)),
        ("/0/identity/recipe", json!("other")),
        ("/0/identity/static_environment", json!({})),
    ] {
        let mut case = Case::new()?;
        *case.receipts.pointer_mut(pointer).unwrap() = wrong;
        assert!(case.validate().is_err(), "{pointer}");
    }
    for missing in [format!("pydef|{PYDEF}"), format!("file|{MODULE}")] {
        let mut case = Case::new()?;
        case.receipts[0]["checks"]
            .as_object_mut()
            .unwrap()
            .remove(&missing)
            .unwrap();
        assert!(case.validate().is_err(), "{missing}");
    }
    Ok(())
}

#[test]
fn worker_prediction_must_match_admitted_destination() -> io::Result<()> {
    let mut case = Case::new()?;
    case.receipts[0]["identity"]["prediction"]["capacity"] = json!(16);
    assert!(case.validate().is_err());
    Ok(())
}

#[test]
fn package_must_match_worker_output_bytes() -> io::Result<()> {
    let mut case = Case::new()?;
    case.files.get_mut(&format!("{DIR}/{DSO}")).unwrap().sha256 = key("different")?;
    assert!(case.validate().is_err());
    Ok(())
}

#[test]
fn shared_destinations_and_files_require_exact_coverage() -> io::Result<()> {
    let mut case = Case::new()?;
    let other = "second/m1";
    case.plans.insert(other.into(), case.plans[DIR].clone());
    assert!(case.validate().is_err()); // missing destination
    let shared = case.plans.remove(other).unwrap();
    let first = &case.files[&format!("{DIR}/{DSO}")];
    case.files.insert(
        format!("{other}/{DSO}"),
        Member {
            bytes: first.bytes,
            sha256: first.sha256.clone(),
        },
    );
    assert!(case.validate().is_err()); // extra file
    case.plans.insert(other.into(), shared);
    case.receipts[0]["directories"] = json!([DIR, other]);
    case.validate()?;
    case.receipts[0]["directories"] = json!([DIR, other, DIR]);
    // A linked hit has no package file count to catch a duplicate.
    assert!(case
        .image
        .validate_exl3(&case.plans, &serde_json::to_vec(&case.receipts)?, None)
        .is_err());
    Ok(())
}

#[test]
fn installed_role_rejects_wrong_compute_before_compilation() -> io::Result<()> {
    let mut case = Case::new()?;
    let root = tempfile::tempdir()?;
    case.plans.get_mut(DIR).unwrap()["compute"] = json!([12, 1]);
    let result = case.image.resolve(
        root.path(),
        Path::new("/missing/python"),
        &serde_json::to_vec(&case.plans)?,
        &[],
    );
    assert_eq!(result.err().unwrap().kind(), io::ErrorKind::InvalidInput);
    Ok(())
}

#[test]
fn linked_hit_is_bound_to_packager_digest() -> io::Result<()> {
    let mut case = Case::new()?;
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let metadata = serde_json::to_vec(&case.plans)?;
    let python = Path::new("/missing/python");
    let (lookup, runtime) = PackageRequest {
        source_key: &case.image.toolchain,
        python,
        family: "exl3",
        role: case.image.role,
        metadata: &metadata,
        runtime: &case.image.runtime,
        tools: &case.image.tools,
        build_args: &[],
    }
    .identity()?;
    let receipt = serde_json::to_vec(&case.receipts)?;
    let address = key((
        "exl3 linked v1",
        &lookup,
        &case.image.bridge,
        digest(receipt.as_slice())?,
    ))?;
    let links = local_directory(l1, &["identities", &lookup[..2], &lookup])?;
    publish_record(l1, &links, &format!("{address}.link"), &receipt)?;
    resolve_group(
        l1,
        &address,
        |tree| {
            let package = tree.join("package");
            fs::create_dir_all(package.join(DIR))?;
            fs::copy(&case.image.runtime, package.join(DIR).join(DSO))?;
            let manifest =
                serde_json::to_vec(&json!({"files":case.files,"runtime":{"sha256":runtime}}))?;
            fs::write(package.join("manifest.json"), &manifest)?;
            fs::write(tree.join("manifest.sha256"), checksum(&address, &manifest))
        },
        |tree| verify(l1, tree, &address, &runtime),
    )?;
    assert_eq!(
        case.image.resolve(l1, python, &metadata, &[])?.group_key(),
        address
    );
    case.image.bridge = key("changed packager")?;
    assert!(case.image.resolve(l1, python, &metadata, &[]).is_err());
    Ok(())
}
