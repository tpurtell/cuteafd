//! SM120 object entries are linker inputs. Only a subsequent link can
//! produce a launch group, with a separate group key and lifetime.
use super::*;
use crate::aot_pin::Candidate;
use crate::aot_publish::resolve_tree;
use serde_json::Value;

mod link;
mod replay;
pub use link::{DenseGroup, PinnedDenseGroup};
pub use replay::InstalledDense;

#[derive(Clone, Copy)]
pub struct DenseObjectRequest<'a> {
    /// Caller-checked per-program recipe, source dependencies and toolchain.
    /// Include codegen settings (including lineinfo), never worklist membership.
    pub source_key: &'a str,
    pub python: &'a Path,
    pub tools: &'a Path,
    pub metadata: &'a [u8],
    pub program: &'a str,
    /// Worklist selectors for reconstructing the recipe on a miss. They
    /// never enter the lookup key. Any option changing dense codegen must
    /// also change the Stage A op, params or capacity_rows for that program.
    pub build_args: &'a [String],
}

/// Pin entry_key (not group_key) and revalidate inside pin_launch before linking.
#[derive(Debug)]
pub struct ResolvedObject {
    l1: PathBuf,
    key: String,
    directory: PathBuf,
    program: String,
    source_key: String,
    recorded_sha256: Option<String>,
}

impl ResolvedObject {
    pub fn entry_key(&self) -> &str {
        &self.key
    }
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    fn checked(&self, bytes: &[u8]) -> io::Result<ObjectManifest> {
        let manifest = checked_entry(bytes, &self.program, &self.source_key, &self.key)?;
        self.check_recorded_hash(&manifest.program)?;
        Ok(manifest)
    }

    fn check_recorded_hash(&self, program: &Value) -> io::Result<()> {
        if self
            .recorded_sha256
            .as_ref()
            .is_some_and(|hash| program["object_sha256"].as_str() != Some(hash.as_str()))
        {
            return Err(invalid("dense object disagrees with compiler inputs"));
        }
        Ok(())
    }

    fn verify(&self, tree: &Path) -> io::Result<GroupValidity> {
        verify_tree(&self.l1, tree, &self.key, |bytes| {
            Ok(self.checked(bytes)?.files)
        })
    }

    pub fn revalidate(&self) -> io::Result<()> {
        if self.verify(self.directory.parent().unwrap())? == GroupValidity::Damaged {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("damaged AOT object {}", self.key),
            ));
        }
        Ok(())
    }
}

#[derive(serde::Serialize, Deserialize)]
struct ObjectManifest {
    program: Value,
    files: BTreeMap<String, Member>,
}

fn coordinator_toolchain(identity: &Value) -> io::Result<(&str, &str)> {
    if identity["schema"] != 2
        || identity["host_machine"] != "x86_64"
        || identity["arch_sm"] != "sm_120f"
    {
        return Err(invalid("expected coordinator SM120 link kit"));
    }
    let field = |name: &str| -> io::Result<&str> {
        let value = identity[name].as_str().ok_or_else(|| invalid(name))?;
        validate_key(value)?;
        Ok(value)
    };
    Ok((field("link_kit_sha256")?, field("toolchain_key")?))
}

fn object_key(source_key: &str, plan: &mut Value) -> io::Result<String> {
    plan.sort_all_objects();
    let hash = Sha256::new()
        .chain_update(b"cuteafd dense object sm120 v1\0")
        .chain_update(source_key)
        .chain_update(serde_json::to_vec(plan)?);
    Ok(format!("{:x}", hash.finalize()))
}

fn members(name: &str) -> [String; 3] {
    [
        format!("{name}.o"),
        format!("{name}.h"),
        "dsv4_programs.h".into(),
    ]
}

fn verify_entry(
    l1: &Path,
    tree: &Path,
    key: &str,
    name: &str,
    source_key: &str,
) -> io::Result<GroupValidity> {
    verify_tree(l1, tree, key, |bytes| {
        Ok(checked_entry(bytes, name, source_key, key)?.files)
    })
}

fn checked_entry(
    bytes: &[u8],
    name: &str,
    source_key: &str,
    key: &str,
) -> io::Result<ObjectManifest> {
    let manifest: ObjectManifest = serde_json::from_slice(bytes)?;
    let files = &manifest.files;
    let required = members(name);
    if files.len() != required.len()
        || required.iter().any(|path| {
            files
                .get(path)
                .is_none_or(|m| m.bytes == 0 || validate_key(&m.sha256).is_err())
        })
        || manifest.program["object_sha256"].as_str() != Some(files[&required[0]].sha256.as_str())
    {
        return Err(io::Error::other("invalid dense AOT object manifest"));
    }
    verify_record(manifest.program.clone(), name, source_key, key)?;
    Ok(manifest)
}

// Both object and linked manifests must match the complete prediction,
// even when a modified manifest has a self-consistent checksum.
fn verify_record(mut program: Value, name: &str, source_key: &str, key: &str) -> io::Result<()> {
    if program["name"] != name
        || program["family"] != "dense_trellis_k6"
        || program["entry"]
            .as_str()
            .is_none_or(|s| s.trim().is_empty())
        || program["object_sha256"]
            .as_str()
            .is_none_or(|s| validate_key(s).is_err())
    {
        return Err(io::Error::other("invalid dense AOT program"));
    }
    let record = program
        .as_object_mut()
        .ok_or_else(|| invalid("expected dense record"))?;
    record.remove("entry");
    record.remove("object_sha256");
    if object_key(source_key, &mut program)? != key {
        return Err(io::Error::other("dense AOT prediction mismatch"));
    }
    Ok(())
}

impl DenseObjectRequest<'_> {
    fn identity(&self) -> io::Result<(String, Value)> {
        let metadata: Value =
            serde_json::from_slice(self.metadata).map_err(|e| invalid(e.to_string()))?;
        self.identity_from(&metadata)
    }

    fn identity_from(&self, metadata: &Value) -> io::Result<(String, Value)> {
        validate_key(self.source_key)?;
        const PREFIX: &str = "dense_trellis_k6_";
        if !self.program.starts_with(PREFIX)
            || self.program.len() == PREFIX.len()
            || self.program.len() >= 128
            || !self
                .program
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        {
            return Err(invalid("expected a dense_trellis_k6 program name"));
        }
        for token in self.build_args {
            let opt = token.split('=').next().unwrap();
            if opt.starts_with("--")
                && [
                    "--program",
                    "--record-dense-inputs",
                    "--output-dir",
                    "--compile-dense-program",
                    "--compare-programs",
                    "--capability",
                    "--only",
                    "--ergo-bms-only",
                    "--allow-nondeterministic-dsa-topk",
                ]
                .iter()
                .chain(OWNED)
                .chain(LINK)
                .any(|name| name.starts_with(opt))
            {
                return Err(invalid(format!("reserved dense AOT option {opt}")));
            }
        }
        if metadata["schema"] != 1 || metadata["capability"] != serde_json::json!([12, 0]) {
            return Err(invalid("expected SM120 Stage A metadata"));
        }
        let mut matches = metadata["programs"]
            .as_array()
            .ok_or_else(|| invalid("missing programs"))?
            .iter()
            .filter(|p| p["name"] == self.program);
        let mut plan = matches
            .next()
            .ok_or_else(|| invalid("missing dense prediction"))?
            .clone();
        if matches.next().is_some()
            || plan["family"] != "dense_trellis_k6"
            || ["entry", "object_sha256", "card_plans"]
                .iter()
                .any(|k| plan.get(*k).is_some())
        {
            return Err(invalid("expected one dense Stage A prediction"));
        }
        Ok((object_key(self.source_key, &mut plan)?, plan))
    }

    pub fn resolve(&self, l1: &Path) -> io::Result<ResolvedObject> {
        self.resolve_local(
            l1,
            std::env::var_os("CUTEAFD_AOT_OFFLINE").as_deref() == Some("1".as_ref()),
        )
    }

    // Derive the address without opening potentially evicted link inputs.
    // Only expose an object to the caller after successful resolution.
    fn object(&self, l1: &Path, key: String) -> ResolvedObject {
        ResolvedObject {
            l1: l1.to_owned(),
            directory: l1
                .join("entries")
                .join(&key[..2])
                .join(&key)
                .join("package"),
            key,
            program: self.program.into(),
            source_key: self.source_key.into(),
            recorded_sha256: None,
        }
    }

    fn resolve_local(&self, l1: &Path, offline: bool) -> io::Result<ResolvedObject> {
        let (key, plan) = self.identity()?;
        self.resolve_plan(l1, &key, plan, offline)?;
        Ok(self.object(l1, key))
    }

    fn compile(&self, prediction: &Path, work: &Path, record: bool) -> io::Result<()> {
        let mut command = Command::new(self.python);
        command
            .arg(self.tools.join("cuteafd_aot_compile.py"))
            .args(["dense", "--role", "coordinator", "--program", self.program])
            .arg("--verify-metadata")
            .arg(prediction)
            .arg("--stage-dir")
            .arg(work);
        if record {
            command
                .arg("--record-dense-inputs")
                .env_remove("CUTEAFD_SPARKINFER_SOURCE_DIR")
                .env_remove("CUTEAFD_SPARKINFER_LOCK_FILE");
        }
        run(command.args(self.build_args))
    }

    fn resolve_plan(&self, l1: &Path, key: &str, plan: Value, offline: bool) -> io::Result<()> {
        resolve_tree(
            l1,
            Candidate::Entry(key),
            |stage| {
                if offline {
                    return Err(io::Error::other(format!(
                        "offline AOT object miss {} {key}",
                        self.program
                    )));
                }
                compile(
                    l1,
                    stage,
                    self.metadata,
                    |prediction, work| self.compile(prediction, work, false),
                    |package, _| seal(package, self.program, plan),
                    key,
                )
            },
            |tree| verify_entry(l1, tree, key, self.program, self.source_key),
        )?;
        Ok(())
    }
}

fn verify_relocatable(file: &mut File) -> io::Result<()> {
    // The coordinator link kit consumes little-endian ELF64 ET_REL,
    // never an already linked library or a standalone device cubin.
    use std::io::Seek;
    let mut header = [0u8; 20];
    file.read_exact(&mut header)?;
    if &header[..6] != b"\x7fELF\x02\x01" || header[16..] != [1, 0, 62, 0] {
        return Err(invalid("expected a relocatable x86-64 dense object"));
    }
    file.rewind()?;
    Ok(())
}

// The exporter verifies the entire Stage A header and selected record. Keep
// only the compiled record: the rest of the union belongs to this launch.
fn seal(package: &Path, name: &str, mut plan: Value) -> io::Result<Vec<u8>> {
    let path = package.join("dsv4_programs.json");
    let compiled: Value = serde_json::from_reader(File::open(&path)?)?;
    if compiled["schema"] != 1 || compiled["capability"] != serde_json::json!([12, 0]) {
        return Err(invalid("expected SM120 Stage B metadata"));
    }
    let Some([record]) = compiled["programs"].as_array().map(Vec::as_slice) else {
        return Err(invalid("expected one compiled dense program"));
    };
    let object = format!("{name}.o");
    let mut files = BTreeMap::new();
    for filename in members(name) {
        let mut file = File::open(package.join(&filename))?;
        if filename == object {
            verify_relocatable(&mut file)?;
        }
        let bytes = file.metadata()?.len();
        if bytes == 0 {
            return Err(invalid(format!("empty dense artifact {filename}")));
        }
        files.insert(
            filename,
            Member {
                bytes,
                sha256: digest(file)?,
            },
        );
    }
    plan["entry"] = record["entry"].clone();
    plan["object_sha256"] = Value::String(files[&object].sha256.clone());
    if plan["entry"].as_str().is_none_or(|s| s.trim().is_empty()) || &plan != record {
        return Err(invalid("dense object or metadata disagrees with Stage B"));
    }
    fs::remove_file(path)?;
    let bytes = serde_json::to_vec(&ObjectManifest {
        program: plan,
        files,
    })?;
    fs::write(package.join("manifest.json"), &bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests;
