//! Installed EXL3 and FP8 expert packages. Program receipts survive entry GC so a
//! linked hit needs neither the original objects nor a Python interpreter.
use super::*;
use crate::aot_lock::{local_directory, resolve_miss, CompileKind};
use crate::aot_pin::{pin_launch, Candidate};
use crate::aot_publish::{open_member_raw, resolve_tree};
use crate::aot_sources::SourceHashes;
use rustix::fs::{renameat, Dir, CWD};
use serde_json::{json, Value};
use std::collections::BTreeSet;
use std::io::Write;
use std::os::unix::fs::MetadataExt;
use uuid::Uuid;

fn key(value: impl serde::Serialize) -> io::Result<String> {
    digest(serde_json::to_vec(&value)?.as_slice())
}

pub struct InstalledExperts {
    family: &'static str,
    tools: PathBuf,
    runtime: PathBuf,
    role: &'static str,
    toolchain: String,
    settings: Value,
    sources: SourceHashes,
    bridge: String,
}

enum Plan {
    Fp8(BTreeMap<String, Program>),
    Exl3(BTreeMap<String, Value>),
}

struct Program {
    lookup: String,
    plan: Value,
    identity: Value,
    candidates: BTreeSet<String>,
    entry: Option<String>,
}

impl InstalledExperts {
    /// Load once from the immutable role image. The caller keeps its compiler
    /// environment fixed until resolution completes.
    pub fn load(image: &Path, family: &str) -> io::Result<Self> {
        let (family, bridge_name) = match family {
            "fp8" => ("fp8", "package_fp8_moe_aot.py"),
            "exl3" => ("exl3", "package_exl3_aot.py"),
            _ => return Err(invalid("expected EXL3 or FP8 expert family")),
        };
        let share = image.join("share");
        let facts: Value =
            serde_json::from_reader(File::open(share.join("AOT_TOOLCHAIN_IDENTITY.json"))?)?;
        let recipe: Value =
            serde_json::from_reader(File::open(share.join("aot-link-kit/link_recipe.json"))?)?;
        let role = match (
            facts["schema"].as_u64(),
            facts["arch_sm"].as_str(),
            facts["host_machine"].as_str(),
        ) {
            (Some(2), Some("sm_120f"), Some("x86_64")) => "coordinator",
            (Some(2), Some("sm_121"), Some("aarch64")) => "spark",
            _ => return Err(invalid("expected expert role link kit")),
        };
        for name in [
            "toolchain_key",
            "link_kit_sha256",
            "cute_dsl_runtime_sha256",
        ] {
            validate_key(facts[name].as_str().ok_or_else(|| invalid(name))?)?;
        }
        let runtime = PathBuf::from(
            recipe["libraries"]["cute_dsl_runtime"]["path"]
                .as_str()
                .ok_or_else(|| invalid("missing runtime"))?,
        );
        if !runtime.is_absolute()
            || digest(File::open(&runtime)?)? != facts["cute_dsl_runtime_sha256"]
        {
            return Err(invalid("expert installed runtime digest mismatch"));
        }
        let settings = serde_json::to_value(compiler_settings()?)?;
        let tools = image.join("python/tools/aot");
        // Bridge code is emitted outside program scopes. Changes here require
        // relinking, but leave individually replayable objects available.
        let bridge = digest(File::open(tools.join(bridge_name))?)?;
        Ok(Self {
            family,
            tools,
            runtime,
            role,
            bridge,
            toolchain: key((
                format!("{family} toolchain v1"),
                &facts["toolchain_key"],
                &facts["link_kit_sha256"],
                &settings,
            ))?,
            settings,
            sources: SourceHashes::parse(&fs::read(share.join("SOURCE_HASHES.json"))?)
                .map_err(io::Error::other)?,
        })
    }

    fn programs(
        role: &str,
        toolchain: &str,
        settings: &Value,
        metadata: &[u8],
    ) -> io::Result<BTreeMap<String, Program>> {
        let mut doc: Value = serde_json::from_slice(metadata)?;
        doc.sort_all_objects();
        let header = &doc["manifest"];
        let compute = if role == "spark" {
            json!([12, 1])
        } else {
            json!([12, 0])
        };
        if header["role"] != role
            || header["compute"] != compute
            || header["schema"] != "cuteafd.fp8moe-package.v1"
        {
            return Err(invalid("FP8 prediction does not match installed role"));
        }
        let mut out = BTreeMap::<String, Program>::new();
        for (name, rows) in doc["programs"]
            .as_object()
            .ok_or_else(|| invalid("missing FP8 programs"))?
        {
            let mut geometry = header["layouts"][name].clone();
            let layout = geometry
                .as_object_mut()
                .ok_or_else(|| invalid("missing FP8 layout"))?;
            // One width can appear in many TP layouts and capacity sets.
            for field in [
                "tp",
                "arithmetic_routes",
                "weight_read_grouping",
                "segments",
                "reply_producers",
                "capacities",
                "prefill_forms",
            ] {
                layout.remove(field);
            }
            for plan in rows
                .as_array()
                .ok_or_else(|| invalid("invalid FP8 programs"))?
            {
                let stem = plan["stem"]
                    .as_str()
                    .filter(|s| {
                        s.starts_with("fp8moe_")
                            && s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
                    })
                    .ok_or_else(|| invalid("invalid FP8 stem"))?;
                let mut identity = doc["identities"][stem].clone();
                if identity["exporter"] != "fp8_moe"
                    || identity["stem"] != stem
                    || identity["device"] != json!([compute[0], compute[1], header["sms"]])
                    || identity["geometry"] != header["geometry"]
                    || !identity["recipe"].is_object()
                    || identity["recipe"]["slice"] != geometry["slice"]
                    || identity.get("static_environment").is_some()
                    || ["capacity", "form", "segmented", "core_only"]
                        .iter()
                        .any(|field| identity[*field] != plan[*field])
                {
                    return Err(invalid(format!("invalid FP8 compiler identity for {stem}")));
                }
                identity["static_environment"] = settings.clone();
                let lookup = key((
                    "fp8 program v2",
                    &identity,
                    toolchain,
                    &header["geometry"],
                    &header["sms"],
                    &geometry,
                    plan,
                ))?;
                if let Some(previous) = out.insert(
                    stem.into(),
                    Program {
                        lookup: lookup.clone(),
                        plan: plan.clone(),
                        identity,
                        candidates: BTreeSet::new(),
                        entry: None,
                    },
                ) {
                    if previous.lookup != lookup {
                        return Err(invalid("conflicting FP8 stem"));
                    }
                }
            }
        }
        if out.is_empty() {
            return Err(invalid("empty FP8 demand"));
        }
        Ok(out)
    }

    fn validate(&self, program: &Program, bytes: &[u8]) -> io::Result<String> {
        let doc: Value = serde_json::from_slice(bytes)?;
        validate_record(program, &doc)?;
        members(&doc, program.plan["stem"].as_str().unwrap())?;
        self.sources
            .validate(&doc["checks"])
            .map_err(io::Error::other)?;
        // Identical checks can still yield different object bytes. Never
        // replace another package's receipt when rebuilding a lost object.
        key(("fp8 entry v1", &program.lookup, digest(bytes)?))
    }

    fn discover(&self, l1: &Path, program: &mut Program) -> io::Result<()> {
        let mut last_miss = None;
        visit_index(&program.index(l1)?, ".json", |index_key, bytes| {
            match self.validate(program, bytes) {
                Ok(found) if found == index_key => {
                    program.candidates.insert(found);
                }
                Ok(_) => last_miss = Some("FP8 receipt address mismatch".to_owned()),
                Err(error) => last_miss = Some(error.to_string()),
            }
            Ok(())
        })?;
        if program.candidates.is_empty() {
            if let Some(reason) = last_miss {
                eprintln!("[aot] {}: {reason}", program.plan["stem"]);
            }
        }
        Ok(())
    }

    fn snapshot(
        l1: &Path,
        scratch: &Path,
        programs: &mut BTreeMap<String, Program>,
    ) -> io::Result<()> {
        // GC can evict a program between discovery and pinning. Copy verified
        // bytes through open handles, treating lost members as compile misses.
        let reuse = scratch.join("reuse");
        fs::create_dir(&reuse)?;
        let entries = programs
            .values()
            .flat_map(|p| p.candidates.iter().map(String::as_str))
            .collect::<Vec<_>>();
        let pin = pin_launch(
            l1,
            &Uuid::new_v4().simple().to_string(),
            &[],
            &entries,
            || Ok::<_, io::Error>(()),
        )?;
        for (stem, program) in programs {
            for address in &program.candidates {
                let tree = l1.join("entries").join(&address[..2]).join(address);
                let dest = reuse.join(stem);
                fs::create_dir(&dest)?;
                match program.verify(l1, &tree, address, Some(&dest)) {
                    Ok(GroupValidity::Valid) => {
                        program.entry = Some(address.clone());
                        break;
                    }
                    Ok(GroupValidity::Damaged) => (),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => (),
                    Err(e) => return Err(e),
                }
                fs::remove_dir_all(dest)?;
            }
        }
        drop(pin);

        Ok(())
    }

    fn compile(
        &self,
        scratch: &Path,
        stage: &Path,
        request: &PackageRequest<'_>,
    ) -> io::Result<Vec<u8>> {
        let (flag, verifier, extra): (_, _, &[&str]) = match self.family {
            "exl3" => (
                "--record-exl3-inputs",
                "package_exl3_aot.py",
                &["--cuda-driver", "/usr/local/cuda/lib64/stubs/libcuda.so"],
            ),
            _ => ("--record-fp8-inputs", "package_fp8_moe_aot.py", &[]),
        };
        compile_package(
            scratch,
            stage,
            request.metadata,
            |prediction, work| {
                run(Command::new(request.python)
                    .arg(self.tools.join("cuteafd_aot_compile.py"))
                    .current_dir(&self.tools)
                    .args([self.family, flag, "--role", self.role, "--verify-metadata"])
                    .arg(prediction)
                    .arg("--stage-dir")
                    .arg(work)
                    .args(request.build_args)
                    .args(extra)
                    .args([
                        "--cxx",
                        "/usr/bin/g++",
                        "--cuda-include",
                        "/usr/local/cuda/include",
                        "--cuda-libdir",
                        "/usr/local/cuda/lib64",
                        "--runtime",
                    ])
                    .arg(&self.runtime))
            },
            |package, prediction| {
                run(Command::new(request.python)
                    .arg("-S")
                    .arg(self.tools.join(verifier))
                    .args(["verify", "--role", self.role, "--package"])
                    .arg(package)
                    .arg("--verify-metadata")
                    .arg(prediction))?;
                fs::read(package.join("manifest.json"))
            },
        )
    }

    fn publish_inputs(
        &self,
        l1: &Path,
        scratch: &Path,
        programs: &mut BTreeMap<String, Program>,
    ) -> io::Result<()> {
        for (stem, program) in programs {
            let dir = scratch.join("compile/objects").join(stem);
            if !dir.try_exists()? && program.entry.is_some() {
                continue;
            }
            let bytes = fs::read(dir.join("manifest.json"))?;
            let address = self.validate(program, &bytes)?;
            resolve_tree(
                l1,
                Candidate::Entry(&address),
                |tree| {
                    fs::rename(&dir, tree.join("package"))?;
                    fs::write(tree.join("manifest.sha256"), checksum(&address, &bytes))
                },
                |tree| program.verify(l1, tree, &address, None),
            )?;
            publish_record(
                scratch,
                &program.index(l1)?,
                &format!("{address}.json"),
                &bytes,
            )?;
            program.entry = Some(address);
        }

        Ok(())
    }

    // Each EXL3 worker links its own variant. Verify every destination
    // against its worker before publication, then replay the same immutable
    // receipts without opening Python or retaining intermediate objects.
    fn validate_exl3(
        &self,
        plans: &BTreeMap<String, Value>,
        bytes: &[u8],
        files: Option<&BTreeMap<String, Member>>,
    ) -> io::Result<()> {
        let receipts: Vec<Value> = serde_json::from_slice(bytes)?;
        let mut seen = BTreeSet::new();
        let mut file_count = 0;
        for doc in &receipts {
            let directories = doc["directories"]
                .as_array()
                .filter(|d| !d.is_empty())
                .ok_or_else(|| invalid("missing EXL3 destinations"))?;
            let object = doc["object_sha256"]
                .as_str()
                .ok_or_else(|| invalid("missing EXL3 DSO digest"))?;
            validate_key(object)?;
            let id = &doc["identity"];
            if doc["schema"] != 1
                || id["recipe"] != "_compile_exl3_variant"
                || id["static_environment"] != self.settings
                || !id["prediction"].is_object()
                || !compiler_checks(
                    doc,
                    "pydef|src:python/tools/aot/package_exl3_aot.py|_compile_exl3_variant",
                )
            {
                return Err(invalid("incomplete EXL3 worker receipt"));
            }
            let outputs = doc["files"]
                .as_object()
                .ok_or_else(|| invalid("missing EXL3 outputs"))?;
            if outputs.get("libcuteafd_exl3.so") != Some(&doc["object_sha256"]) {
                return Err(invalid("EXL3 DSO digest mismatch"));
            }
            for dir in directories {
                let name = dir
                    .as_str()
                    .ok_or_else(|| invalid("invalid EXL3 destination"))?;
                if !seen.insert(name) || plans.get(name) != Some(&id["prediction"]) {
                    return Err(invalid(format!("EXL3 worker mismatch for {name}")));
                }
                if let Some(files) = files {
                    file_count += outputs.len();
                    for (file, expected) in outputs {
                        let path = format!("{name}/{file}");
                        if files.get(&path).is_none_or(|m| m.sha256 != *expected) {
                            return Err(invalid(format!("EXL3 output mismatch for {path}")));
                        }
                    }
                }
            }
            self.sources
                .validate(&doc["checks"])
                .map_err(io::Error::other)?;
        }
        if seen.is_empty()
            || seen.len() != plans.len()
            || files.is_some_and(|files| files.len() != file_count)
        {
            return Err(invalid("incomplete EXL3 worker coverage"));
        }
        Ok(())
    }

    pub fn role(&self) -> &str {
        self.role
    }

    pub fn resolve(
        &self,
        l1: &Path,
        python: &Path,
        metadata: &[u8],
        options: &[String],
    ) -> io::Result<ResolvedPackage> {
        if !l1.is_absolute() || !self.tools.is_absolute() {
            return Err(invalid(
                "installed expert resolution requires absolute image and cache paths",
            ));
        }
        if recipe(options)?.len() != options.len() {
            return Err(invalid(
                "installed expert resolution uses the image link kit",
            ));
        }
        let request = PackageRequest {
            source_key: &self.toolchain,
            python,
            family: self.family,
            role: self.role,
            metadata,
            runtime: &self.runtime,
            tools: &self.tools,
            build_args: options,
        };
        let (lookup, runtime) = request.identity()?;
        let links = local_directory(l1, &["identities", &lookup[..2], &lookup])?;
        let group_key = |entries: &[String]| key(("fp8 linked v1", &lookup, &self.bridge, entries));
        let package = |group_key: String| {
            let package = l1
                .join("groups")
                .join(&group_key[..2])
                .join(&group_key)
                .join("package");
            ResolvedPackage {
                l1: l1.to_owned(),
                group_key,
                package,
                runtime_digest: runtime.clone(),
            }
        };
        let plan = if self.family == "exl3" {
            let plans: BTreeMap<String, Value> = serde_json::from_slice(metadata)?;
            let compute = if self.role == "coordinator" {
                json!([12, 0])
            } else {
                json!([12, 1])
            };
            if plans.is_empty() || plans.values().any(|v| v["compute"] != compute) {
                return Err(invalid("invalid installed EXL3 role or empty plan"));
            }
            Plan::Exl3(plans)
        } else {
            Plan::Fp8(Self::programs(
                self.role,
                &self.toolchain,
                &self.settings,
                metadata,
            )?)
        };
        let exl3_key =
            |bytes: &[u8]| key(("exl3 linked v1", &lookup, &self.bridge, digest(bytes)?));
        // Different installed releases can share an identity lock. Recheck
        // after acquiring it before choosing the final content address.
        let plan = std::cell::RefCell::new(plan);
        resolve_miss(
            l1,
            CompileKind::Identity,
            &lookup,
            || {
                let mut plan = plan.borrow_mut();
                if let Plan::Fp8(programs) = &mut *plan {
                    for program in programs.values_mut() {
                        self.discover(l1, program)?;
                    }
                }
                // Only try combinations actually linked for this request. A
                // receipt can validate after its input object has been evicted.
                let mut linked = BTreeSet::new();
                visit_index(&links, ".link", |address, bytes| {
                    let valid = match &*plan {
                        Plan::Exl3(plans) => {
                            exl3_key(bytes)? == address
                                && self
                                    .validate_exl3(plans, bytes, None)
                                    .inspect_err(|error| eprintln!("[aot] EXL3 {address}: {error}"))
                                    .is_ok()
                        }
                        Plan::Fp8(programs) => {
                            let Ok(entries) = serde_json::from_slice::<Vec<String>>(bytes) else {
                                return Ok(());
                            };
                            matches_link(programs, &entries) && group_key(&entries)? == address
                        }
                    };
                    if valid {
                        linked.insert(address.to_owned());
                    }
                    Ok(())
                })?;
                for address in linked {
                    let resolved = package(address);
                    match resolved.revalidate() {
                        Ok(()) => return Ok(Some(resolved)),
                        Err(e)
                            if matches!(
                                e.kind(),
                                io::ErrorKind::NotFound | io::ErrorKind::InvalidData
                            ) =>
                        {
                            continue
                        }
                        Err(e) => return Err(e),
                    }
                }
                Ok(None)
            },
            || {
                if std::env::var_os("CUTEAFD_AOT_OFFLINE").as_deref() == Some("1".as_ref()) {
                    let plan = plan.borrow();
                    let Plan::Fp8(programs) = &*plan else {
                        return Err(io::Error::other(format!(
                            "offline EXL3 package miss {} {lookup}",
                            self.role
                        )));
                    };
                    let first = programs
                        .iter()
                        .find(|(_, p)| p.candidates.is_empty())
                        .or_else(|| programs.first_key_value())
                        .unwrap()
                        .0;
                    return Err(io::Error::other(format!(
                        "offline FP8 package miss {} {first} {lookup}",
                        self.role
                    )));
                }
                with_scratch(l1, |scratch| {
                    let mut plan = plan.borrow_mut();
                    if let Plan::Fp8(programs) = &mut *plan {
                        Self::snapshot(l1, scratch, programs)?;
                    }
                    let stage = scratch.join("result");
                    fs::create_dir(&stage)?;

                    let manifest = self.compile(scratch, &stage, &request)?;
                    let (address, receipt) = match &mut *plan {
                        Plan::Exl3(plans) => {
                            let receipts = fs::read(scratch.join("compile/inputs.json"))?;
                            let files = serde_json::from_slice::<Manifest>(&manifest)?.files;
                            self.validate_exl3(plans, &receipts, Some(&files))?;
                            (exl3_key(&receipts)?, receipts)
                        }
                        Plan::Fp8(programs) => {
                            self.publish_inputs(l1, scratch, programs)?;
                            let entries = programs
                                .values()
                                .map(|p| {
                                    p.entry.clone().ok_or_else(|| invalid("missing FP8 entry"))
                                })
                                .collect::<io::Result<Vec<_>>>()?;
                            (group_key(&entries)?, serde_json::to_vec(&entries)?)
                        }
                    };
                    resolve_group(
                        l1,
                        &address,
                        |tree| {
                            fs::rename(stage.join("package"), tree.join("package"))?;
                            fs::write(tree.join("manifest.sha256"), checksum(&address, &manifest))
                        },
                        |tree| verify(l1, tree, &address, &runtime),
                    )?;
                    publish_record(scratch, &links, &format!("{address}.link"), &receipt)?;
                    Ok(package(address))
                })
            },
        )
    }
}

fn compiler_checks(doc: &Value, compiler: &str) -> bool {
    doc["checks"].as_object().is_some_and(|checks| {
        checks.get(compiler).is_some_and(Value::is_string)
            && checks.iter().any(|(k, v)| {
                k.starts_with("file|src:third_party/sparkinfer/b12x/")
                    && k.ends_with(".py")
                    && v.is_string()
            })
    })
}

fn validate_record(program: &Program, doc: &Value) -> io::Result<()> {
    let mut plan = doc["program"].clone();
    let stem = program.plan["stem"].as_str().unwrap();
    let fields = plan
        .as_object_mut()
        .ok_or_else(|| invalid("missing FP8 compiler record"))?;
    fields.remove("decode_recipe");
    let entry = fields.remove("entry");
    let id = &doc["identity"];
    const COMPILER: &str =
        "pydef|src:python/tools/aot/package_fp8_moe_aot.py|_compile_fp8_moe_program";
    if doc["schema"] != 1
        || plan != program.plan
        || !entry.is_some_and(|v| v.is_string())
        || id != &program.identity
        || !compiler_checks(doc, COMPILER)
    {
        return Err(invalid(format!("incomplete FP8 receipt for {stem}")));
    }
    Ok(())
}

fn matches_link(programs: &BTreeMap<String, Program>, entries: &[String]) -> bool {
    entries.len() == programs.len()
        && programs
            .values()
            .zip(entries)
            .all(|(p, address)| p.candidates.contains(address))
}

fn publish_record(scratch: &Path, index: &File, name: &str, bytes: &[u8]) -> io::Result<()> {
    let path = scratch.join("receipt");
    let mut file = File::create_new(&path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    renameat(CWD, &path, index, name)?;
    index.sync_all()
}

fn visit_index(
    index: &File,
    suffix: &str,
    mut visit: impl FnMut(&str, &[u8]) -> io::Result<()>,
) -> io::Result<()> {
    for item in Dir::read_from(index)? {
        let item = item?;
        let Ok(name) = item.file_name().to_str() else {
            continue;
        };
        let Some(index_key) = name
            .strip_suffix(suffix)
            .filter(|s| validate_key(s).is_ok())
        else {
            continue;
        };
        let mut file = match open_member_raw(index, Path::new(name), OFlags::NONBLOCK) {
            Err(rustix::io::Errno::LOOP) => continue,
            result => result?,
        };
        let meta = file.metadata()?;
        if !meta.is_file() || meta.nlink() != 1 {
            continue;
        }
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes)?;
        visit(index_key, &bytes)?;
    }
    Ok(())
}

fn members(doc: &Value, stem: &str) -> io::Result<BTreeMap<String, Member>> {
    let files: BTreeMap<String, Member> = serde_json::from_value(doc["files"].clone())?;
    if files.len() != 2
        || !files.contains_key(&format!("{stem}.h"))
        || !files
            .get(&format!("{stem}.o"))
            .is_some_and(|m| doc["object_sha256"] == m.sha256)
        || files
            .values()
            .any(|m| m.bytes == 0 || validate_key(&m.sha256).is_err())
    {
        return Err(invalid("invalid FP8 object or header record"));
    }
    Ok(files)
}

impl Program {
    fn index(&self, l1: &Path) -> io::Result<File> {
        local_directory(l1, &["identities", &self.lookup[..2], &self.lookup])
    }

    fn verify(
        &self,
        l1: &Path,
        tree: &Path,
        address: &str,
        copy: Option<&Path>,
    ) -> io::Result<GroupValidity> {
        let stem = self.plan["stem"].as_str().unwrap();
        inspect_tree(
            l1,
            tree,
            address,
            |bytes| {
                if key(("fp8 entry v1", &self.lookup, digest(bytes)?))? != address {
                    return Err(invalid("FP8 entry address mismatch"));
                }
                if let Some(dir) = copy {
                    fs::write(dir.join("manifest.json"), bytes)?;
                }
                members(&serde_json::from_slice(bytes)?, stem)
            },
            |name, mut file, bytes| {
                // inspect_tree checks the complete member map. Never copy
                // unexpected files, but let the mismatch trigger repair.
                let sha256 = if let Some(dir) =
                    copy.filter(|_| name == format!("{stem}.o") || name == format!("{stem}.h"))
                {
                    let path = dir.join(name);
                    io::copy(&mut file, &mut File::create_new(&path)?)?;
                    digest(File::open(path)?)?
                } else {
                    digest(file)?
                };
                Ok(Member { bytes, sha256 })
            },
        )
        .or_else(|error| {
            if crate::aot_publish::is_member_symlink(&error) {
                Ok(GroupValidity::Damaged)
            } else {
                Err(error)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Only the identity fields used by the resolver. The installed-image test
    // supplies the full GLM package and executes the real compiler.
    fn plan(layout: &str, tp: u32) -> Value {
        let stem = "fp8moe_glm_w512_m1";
        let program =
            json!({"stem":stem,"capacity":1,"form":"auto","segmented":false,"core_only":false});
        let mut identity = program.clone();
        identity["exporter"] = json!("fp8_moe");
        identity["geometry"] = json!("glm");
        identity["device"] = json!([12, 1, 48]);
        identity["recipe"] = json!({"slice":512,"weights":"fp8"});
        json!({
            "manifest":{"schema":"cuteafd.fp8moe-package.v1","role":"spark","compute":[12,1],
                "geometry":"glm","sms":48,"layouts":{layout:{"tp":tp,"slice":512}}},
            "programs":{layout:[program]}, "identities":{stem:identity}
        })
    }

    fn lookup(doc: &Value) -> io::Result<String> {
        let programs = InstalledExperts::programs(
            "spark",
            "toolchain",
            &json!({}),
            &serde_json::to_vec(doc)?,
        )?;
        Ok(programs["fp8moe_glm_w512_m1"].lookup.clone())
    }

    #[test]
    fn width_identity_shares_tp_but_distinguishes_compiler_inputs() -> io::Result<()> {
        let tp4 = lookup(&plan("tp4", 4))?;
        assert_eq!(tp4, lookup(&plan("tp5", 5))?);
        let mut exact = plan("tp5-w512", 5);
        assert_eq!(tp4, lookup(&exact)?);
        exact["identities"]["fp8moe_glm_w512_m1"]["recipe"]["weights"] = json!("mxfp8");
        assert_ne!(tp4, lookup(&exact)?);
        Ok(())
    }

    #[test]
    fn matching_plan_cannot_authorize_a_different_compiler_identity() -> io::Result<()> {
        let programs = InstalledExperts::programs(
            "spark",
            "toolchain",
            &json!({}),
            &serde_json::to_vec(&plan("tp4", 4))?,
        )?;
        let program = &programs["fp8moe_glm_w512_m1"];
        let mut record = json!({
            "schema":1, "program":program.plan, "identity":program.identity,
            "checks":{
                "pydef|src:python/tools/aot/package_fp8_moe_aot.py|_compile_fp8_moe_program":"definition",
                "file|src:third_party/sparkinfer/b12x/integration/cuteafd/fp8_moe.py":"source"
            }
        });
        record["program"]["entry"] = json!("cuteafd_fp8moe_glm_w512_m1");
        validate_record(program, &record)?;
        for (field, value) in [
            ("recipe", json!({"slice":512,"weights":"mxfp8"})),
            ("device", json!([12, 0, 188])),
            ("static_environment", json!({"PTXAS_FLAGS":"changed"})),
        ] {
            let mut other = record.clone();
            other["identity"][field] = value;
            assert!(validate_record(program, &other).is_err(), "{field}");
        }
        Ok(())
    }

    #[test]
    fn link_requires_the_exact_accepted_combination() -> io::Result<()> {
        let mut programs = InstalledExperts::programs(
            "spark",
            "toolchain",
            &json!({}),
            &serde_json::to_vec(&plan("tp4", 4))?,
        )?;
        let program = programs.values_mut().next().unwrap();
        program.candidates.extend(["second".into(), "first".into()]);
        assert!(matches_link(&programs, &["first".into()]));
        assert!(matches_link(&programs, &["second".into()]));
        assert!(!matches_link(&programs, &["stale".into()]));
        assert!(!matches_link(&programs, &[]));
        assert!(!matches_link(&programs, &["first".into(), "second".into()]));
        Ok(())
    }

    #[test]
    fn invalid_stage_a_identity_fails_before_discovery() {
        for (path, wrong) in [
            ("/manifest/role", json!("coordinator")),
            ("/manifest/compute", json!([12, 0])),
            ("/identities/fp8moe_glm_w512_m1/device", json!([12, 1, 49])),
            ("/identities/fp8moe_glm_w512_m1/recipe/slice", json!(384)),
            ("/identities/fp8moe_glm_w512_m1/capacity", json!(16)),
            ("/programs/tp4/0/form", json!("w8a8")),
            ("/identities", Value::Null),
        ] {
            let mut doc = plan("tp4", 4);
            *doc.pointer_mut(path).unwrap() = wrong;
            assert_eq!(
                lookup(&doc).unwrap_err().kind(),
                io::ErrorKind::InvalidInput,
                "{path}"
            );
        }
    }
}

#[cfg(test)]
mod exl3_tests;
