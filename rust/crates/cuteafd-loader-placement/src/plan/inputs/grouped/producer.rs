//! Recompute byte-producing code identities from the requested source checkout.
use super::*;

const ASSEMBLY_HELPERS: &[&str] = &[
    "scripts/build/import-pmul-aot.py",
    "scripts/build/package-pmul-programs.py",
    "scripts/qualify/deepseek_v41/inspect-cute-object.py",
    "scripts/build/kernel-records.py",
    "scripts/build/verify-sparkinfer-source.py",
];

pub(super) struct Producer {
    pub assembler: String,
    pub normalizer: String,
    packages: BTreeMap<String, String>,
    catalogs: BTreeMap<String, (String, Vec<String>)>,
}

impl Producer {
    pub fn load(root: &Path) -> Result<Self> {
        let dir = "scripts/lib/placement_groups";
        let mut files = BTreeMap::new();
        for entry in fs::read_dir(root.join(dir))? {
            let entry = entry?;
            let name = entry
                .file_name()
                .into_string()
                .map_err(|_| anyhow::anyhow!("invalid source name"))?;
            if name.ends_with(".py") {
                ensure!(
                    entry.file_type()?.is_file(),
                    "invalid placement producer file"
                );
                files.insert(format!("{dir}/{name}"), digest(&fs::read(entry.path())?));
            }
        }
        let mut normalizers = BTreeMap::new();
        for module in ["identity", "normalizer", "records"] {
            let name = format!("{dir}/{module}.py");
            let hash = files.get(&name).context("missing placement normalizer")?;
            normalizers.insert(name, hash);
        }
        let normalizer = key("normalizer", json!(normalizers))?;
        for &name in ASSEMBLY_HELPERS {
            let path = root.join(name);
            ensure!(
                path.symlink_metadata()?.is_file(),
                "invalid assembly helper {name}"
            );
            files.insert(name.into(), digest(&fs::read(path)?));
        }
        let assembler = key("assembler", json!(files))?;
        let jobs: Value =
            serde_json::from_slice(&fs::read(root.join("scripts/build/placement-jobs.json"))?)?;
        let mut packages = BTreeMap::new();
        let mut catalogs = BTreeMap::new();
        for scope in ["all", "v4"] {
            let specs: Vec<(String, String, Vec<String>)> =
                serde_json::from_value(jobs[scope].clone())?;
            for (name, exporter, args) in specs {
                let catalog = match (scope, name.as_str()) {
                    ("all", "programs") => Some("all"),
                    ("v4", "131072" | "1048576") => Some(name.as_str()),
                    _ => None,
                };
                if let Some(catalog) = catalog {
                    relative(&exporter)?;
                    ensure!(
                        !exporter.contains('/') && args.iter().all(|arg| !arg.contains('\0')),
                        "invalid generic worker command"
                    );
                    ensure!(
                        catalogs
                            .insert(catalog.to_owned(), (exporter, args))
                            .is_none(),
                        "duplicate catalog job"
                    );
                    continue;
                }
                let recipe = key("recipe", json!([exporter, args, name]))?;
                ensure!(
                    packages.insert(format!("{scope}/{name}"), recipe).is_none(),
                    "duplicate package job"
                );
            }
        }
        Ok(Self {
            assembler,
            normalizer,
            packages,
            catalogs,
        })
    }

    pub fn check_recipe(&self, job: &Job, files: &Files) -> Result<()> {
        let recipe = if let Some((scope, _)) = job.name.split_once("/programs/") {
            let (exporter, args) = self.catalogs.get(scope).context("unknown catalog scope")?;
            let projection =
                catalog_projection(&files["fragments/catalog.json"], &job.labels_xxh128)?;
            key(
                "recipe",
                json!({"exporter":exporter,"args":args,"projection":projection}),
            )?
        } else {
            self.packages
                .get(&job.name)
                .context("unknown package")?
                .clone()
        };
        ensure!(job.recipe_xxh128 == recipe, "wrong producer recipe");
        Ok(())
    }
}

// Catalog family metadata contains fractional parameters. Preserve binary64
// exactly in the integer-only identity format used by the producer.
fn tag_floats(value: &mut Value) -> Result<()> {
    match value {
        Value::Object(fields) => {
            ensure!(!fields.contains_key("$f64"), "reserved float tag");
            for item in fields.values_mut() {
                tag_floats(item)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                tag_floats(item)?;
            }
        }
        Value::Number(n) if n.is_f64() => {
            let bits = n.as_f64().context("invalid catalog float")?.to_bits();
            *value = json!({"$f64":format!("{bits:016x}")});
        }
        _ => (),
    }
    Ok(())
}

// Match the exporter's catalog-only pass. Object hashes, workspace sizes and
// measured plans remain covered by the fragment and RECORDS seals.
fn catalog_projection(bytes: &[u8], labels_xxh128: &str) -> Result<Value> {
    let mut catalog: Value = serde_json::from_slice(bytes)?;
    let programs = catalog
        .get_mut("programs")
        .and_then(Value::as_array_mut)
        .context("missing catalog entries")?;
    let mut objects = Vec::new();
    for entry in programs {
        let name = entry["name"].as_str().context("invalid catalog name")?;
        ensure!(
            !name.is_empty()
                && !name.starts_with("kimi_pmul1x_k1p5_")
                && entry.get("labels").is_none(),
            "unexpected measured catalog entry"
        );
        let labels = if let Some(cards) = entry.get("card_plans") {
            let cards = cards.as_array().context("invalid card plans")?;
            ensure!(cards.len() == 2, "incomplete card plans");
            let mut labels = Vec::new();
            for (card, sm) in cards.iter().zip([170, 188]) {
                let label = format!("{name}_sm{sm}");
                ensure!(
                    card["sm_count"] == sm && card["label"] == label,
                    "wrong card plan order"
                );
                labels.push(label);
            }
            labels
        } else {
            let label = match entry.get("object_file") {
                None => name,
                Some(file) => file
                    .as_str()
                    .and_then(|s| s.strip_suffix(".o"))
                    .context("invalid object filename")?,
            };
            vec![label.to_owned()]
        };
        objects.extend(labels.iter().map(|s| format!("{s}.o")));
        *entry = json!({"name":name,"labels":labels});
    }
    ensure!(
        key("labels", json!(objects))? == labels_xxh128,
        "catalog labels differ from request"
    );
    ensure!(
        catalog.as_object().is_some_and(|o| o.len() == 3)
            && catalog["families"].is_object()
            && catalog["family_capacities"].is_object(),
        "invalid catalog"
    );
    tag_floats(&mut catalog)?;
    Ok(catalog)
}

#[cfg(test)]
pub(super) fn copy_inputs(src: &Path) -> tempfile::TempDir {
    // Projected archive sources are read-only. Mutation tests need writable private copies.
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let modules = "scripts/lib/placement_groups";
    fs::create_dir_all(root.join(modules)).unwrap();
    fs::create_dir_all(root.join("scripts/build")).unwrap();
    for item in fs::read_dir(src.join(modules)).unwrap() {
        let item = item.unwrap();
        if item.path().extension().is_some_and(|ext| ext == "py") {
            let contents = fs::read(item.path()).unwrap();
            fs::write(root.join(modules).join(item.file_name()), contents).unwrap();
        }
    }
    for name in ASSEMBLY_HELPERS
        .iter()
        .copied()
        .chain(["scripts/build/placement-jobs.json"])
    {
        fs::create_dir_all(root.join(name).parent().unwrap()).unwrap();
        fs::write(root.join(name), fs::read(src.join(name)).unwrap()).unwrap();
    }
    temp
}

#[test]
fn source_changes_distinguish_assembly_from_normalization() {
    let src = std::env::var_os("CUTEAFD_GROUP_TEST_CHECKOUT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| cuteafd_core::paths::crate_manifest_dir("cuteafd-loader").join("../../.."));
    let temp = copy_inputs(&src);
    let root = temp.path();
    let before = Producer::load(root).unwrap();
    let change = |path: &str| {
        use std::io::Write;
        fs::OpenOptions::new()
            .append(true)
            .open(root.join(path))
            .unwrap()
            .write_all(b"\n")
            .unwrap();
        Producer::load(root).unwrap()
    };
    let mut previous = before;
    for path in ASSEMBLY_HELPERS.iter().copied().chain([
        "scripts/lib/placement_groups/catalog.py",
        "scripts/lib/placement_groups/assembly.py",
    ]) {
        let after = change(path);
        assert_ne!(previous.assembler, after.assembler, "{path}");
        assert_eq!(previous.normalizer, after.normalizer, "{path}");
        previous = after;
    }
    for module in ["normalizer", "records"] {
        let after = change(&format!("scripts/lib/placement_groups/{module}.py"));
        assert_ne!(previous.assembler, after.assembler);
        assert_ne!(previous.normalizer, after.normalizer);
        previous = after;
    }
}

#[test]
fn recipe_matches_catalog_only_names_and_labels() {
    let entries: Vec<Value> =
        serde_json::from_slice(include_bytes!("../../../../../cuteafd-loader/src/plan/fixtures/ergo-sm120-static-fp8.json"))
            .unwrap();
    let names: Vec<_> = entries
        .iter()
        .map(|e| e["name"].as_str().unwrap())
        .collect();
    let labels = key(
        "labels",
        json!(names.iter().map(|n| format!("{n}.o")).collect::<Vec<_>>()),
    )
    .unwrap();
    let programs: Vec<_> = names
        .iter()
        .map(|name| json!({"name":name,"labels":[name]}))
        .collect();
    let expected = json!({"families":{},"family_capacities":{},"programs":programs});
    let mut fragment = json!({"families":{},"family_capacities":{},"programs":entries});
    let check =
        |fragment: &Value| catalog_projection(&serde_json::to_vec(fragment).unwrap(), &labels);
    assert_eq!(check(&fragment).unwrap(), expected);
    fragment["programs"][0]["scratch_bytes_at_capacity"] = json!({});
    assert_eq!(check(&fragment).unwrap(), expected);
    fragment["programs"].as_array_mut().unwrap().reverse();
    assert!(check(&fragment).is_err());
}

#[test]
fn catalog_float_bits_are_distinct_from_integers() {
    let mut value: Value = serde_json::from_str(r#"[1,{"x":[1.0,-0.0,0.1]}]"#).unwrap();
    tag_floats(&mut value).unwrap();
    assert_eq!(
        value,
        json!([1,{"x":[{"$f64":"3ff0000000000000"},{"$f64":"8000000000000000"},{"$f64":"3fb999999999999a"}]}])
    );
    assert!(tag_floats(&mut value).is_err());
}
