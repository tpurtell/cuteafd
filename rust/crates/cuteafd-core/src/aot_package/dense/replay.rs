//! Installed SM120 compiler. An identity (toolchain + Stage A program)
//! can have multiple recorded recipes across releases. Never use the
//! identity alone as an entry address.
use super::*;
use crate::aot_lock::{local_directory, resolve_miss, CompileKind};
use crate::aot_publish::open_member_raw;
use crate::aot_sources::SourceHashes;
use rustix::fs::{renameat, Dir, CWD};
use std::cell::Cell;
use std::io::Write;
use std::os::unix::fs::MetadataExt;

pub struct InstalledDense {
    image: PathBuf,
    tools: PathBuf,
    sources: SourceHashes,
    toolchain: String,
    static_environment: Value,
}

// Bump the Python input_receipt schema and "dense inputs v1" together
// for incompatible changes. Multiple releases can share this lookup.
#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct Receipt {
    schema: u32,
    identity: Value,
    checks: Value,
    object_sha256: String,
}

impl Receipt {
    fn open(dir: &File, name: &str) -> io::Result<File> {
        // d_type may be unknown or stale. Only a NOFOLLOW failure on this
        // single basename identifies a symlink receipt. Discovery can skip
        // invalid receipts, but the compiler must always produce a valid one.
        let file = match open_member_raw(dir, Path::new(name), OFlags::NONBLOCK) {
            Err(rustix::io::Errno::LOOP) => return Err(invalid("dense inputs file is a symlink")),
            result => result?,
        };
        let meta = file.metadata()?;
        if !meta.is_file() || meta.nlink() != 1 {
            return Err(invalid("expected private dense inputs file"));
        }
        Ok(file)
    }

    fn source_key(
        &mut self,
        sources: &SourceHashes,
        lookup: &str,
        plan: &Value,
    ) -> io::Result<String> {
        let id = &self.identity;
        let name = plan["name"]
            .as_str()
            .ok_or_else(|| invalid("missing name"))?;
        let device = id["device"].as_array().map(Vec::as_slice);
        let sm120 = matches!(device, Some([major, minor, count])
            if *major == 12 && *minor == 0 && count.as_u64().is_some_and(|n| n > 0));
        if self.schema != 1
            || id["exporter"] != "export_b12x_dsv4_aot.py"
            || id["family"] != plan["family"]
            || id["label"] != name
            || id["suffix"].as_str() != name.strip_prefix("dense_trellis_k6_")
            || !plan["op"].is_string()
            || id["op"] != plan["op"]
            || !plan["params"].is_object()
            || id["params"] != plan["params"]
            || !plan["capacity_rows"].is_u64()
            || id["capacity"] != plan["capacity_rows"]
            || id["diagnostic"] != false
            || id.get("plan_sms") != Some(&Value::Null)
            || !sm120
            || id["recipe"].as_array().is_none_or(Vec::is_empty)
            || !self.checks.as_object().is_some_and(|checks| {
                checks.iter().any(|(k, v)| {
                    k.starts_with("file|src:third_party/sparkinfer/b12x/")
                        && k.ends_with(".py")
                        && v.is_string()
                })
            })
        {
            return Err(invalid("dense compiler inputs disagree with prediction"));
        }
        validate_key(&self.object_sha256)?;
        sources.validate(&self.checks).map_err(io::Error::other)?;
        self.identity.sort_all_objects();
        self.checks.sort_all_objects();
        digest(
            serde_json::to_vec(&("dense inputs v1", lookup, &self.identity, &self.checks))?
                .as_slice(),
        )
    }

    fn object(
        &mut self,
        installed: &InstalledDense,
        l1: &Path,
        request: DenseObjectRequest<'_>,
        lookup: &str,
        plan: &Value,
    ) -> io::Result<ResolvedObject> {
        // Older recordings lack the native compiler inputs and table dependencies.
        if self.identity.get("static_environment") != Some(&installed.static_environment) {
            return Err(invalid("dense compiler environment mismatch"));
        }
        let source = self.source_key(&installed.sources, lookup, plan)?;
        let key = object_key(&source, &mut plan.clone())?;
        let mut object = DenseObjectRequest {
            source_key: &source,
            ..request
        }
        .object(l1, key);
        object.recorded_sha256 = Some(self.object_sha256.clone());
        Ok(object)
    }
}

impl ResolvedObject {
    // Validate the complete entry independently of the discovery receipt.
    // The entry can survive a crash between the two publication renames.
    fn verified_sha256(&self, tree: &Path) -> io::Result<Option<String>> {
        let mut sha = None;
        let validity = verify_tree(&self.l1, tree, &self.key, |bytes| {
            let entry = checked_entry(bytes, &self.program, &self.source_key, &self.key)?;
            sha = Some(entry.files[&format!("{}.o", self.program)].sha256.clone());
            Ok(entry.files)
        })?;
        Ok(if validity == GroupValidity::Valid {
            sha
        } else {
            None
        })
    }
}

impl InstalledDense {
    /// Load once per image, using the immutable indexes generated by its
    /// exporter interpreter. Keep the compiler environment fixed through
    /// resolution and use the same interpreter for all misses.
    pub fn load(image: &Path) -> io::Result<Self> {
        let share = image.join("share");
        let identity: Value =
            serde_json::from_reader(File::open(share.join("AOT_TOOLCHAIN_IDENTITY.json"))?)?;
        let (kit, toolchain) = coordinator_toolchain(&identity)?;
        // Native codegen knobs may be consumed without a Python env read.
        let mut settings = BTreeMap::new();
        for (name, value) in std::env::vars_os() {
            let key = name.as_encoded_bytes();
            if [
                "CUTE_DSL_",
                "CUTLASS_",
                "NVCC_",
                "PTXAS_",
                "TRITON_",
                "CUDA_",
            ]
            .iter()
            .any(|p| key.starts_with(p.as_bytes()))
                && !matches!(
                    name.to_str(),
                    Some(
                        "CUDA_VISIBLE_DEVICES"
                            | "CUDA_DEVICE_ORDER"
                            | "CUDA_HOME"
                            | "CUDA_PATH"
                            | "TRITON_CACHE_DIR"
                            | "CUTE_DSL_CACHE_DIR"
                            | "CUDA_MODULE_LOADING"
                    )
                )
            {
                settings.insert(
                    name.into_string()
                        .map_err(|_| invalid("invalid compiler setting"))?,
                    value
                        .into_string()
                        .map_err(|_| invalid("invalid compiler setting"))?,
                );
            }
        }
        Ok(Self {
            sources: SourceHashes::parse(&fs::read(share.join("SOURCE_HASHES.json"))?)
                .map_err(io::Error::other)?,
            image: image.to_owned(),
            tools: image.join("python/tools/aot"),
            static_environment: serde_json::to_value(&settings)?,
            toolchain: digest(
                serde_json::to_vec(&("dense toolchain v1", kit, toolchain, settings))?.as_slice(),
            )?,
        })
    }

    pub fn resolve(
        &self,
        l1: &Path,
        python: &Path,
        metadata: &[u8],
        program: &str,
        build_args: &[String],
    ) -> io::Result<ResolvedObject> {
        let request = self.request(python, metadata, program, build_args);
        let (lookup, plan) = request.identity()?;
        self.discover(l1, request, &lookup, &plan, true)
    }

    fn request<'a>(
        &'a self,
        python: &'a Path,
        metadata: &'a [u8],
        program: &'a str,
        build_args: &'a [String],
    ) -> DenseObjectRequest<'a> {
        DenseObjectRequest {
            python,
            tools: &self.tools,
            metadata,
            program,
            build_args,
            source_key: &self.toolchain,
        }
    }

    /// Replay compiler inputs before group lookup. Entry GC never invalidates
    /// a linked group. Missing or stale inputs at link time require a second
    /// discovery pass, after releasing the group lock and all entry pins.
    pub fn resolve_group<'a>(
        &'a self,
        l1: &'a Path,
        python: &'a Path,
        metadata: &'a [u8],
        programs: &'a [String],
        build_args: &'a [String],
        pin_id: &str,
    ) -> io::Result<(DenseGroup<'a>, PinnedDenseGroup)> {
        let requests: Vec<_> = programs
            .iter()
            .map(|name| self.request(python, metadata, name, build_args))
            .collect();
        link::retry_inputs(|need_entries| {
            let group =
                DenseGroup::discover(&self.image, l1, &requests, |request, lookup, plan| {
                    self.discover(l1, request, lookup, plan, need_entries)
                })?;
            let pinned = group.resolve(python, pin_id)?;
            Ok((group, pinned))
        })
    }

    fn discover(
        &self,
        l1: &Path,
        request: DenseObjectRequest<'_>,
        lookup: &str,
        plan: &Value,
        need_entry: bool,
    ) -> io::Result<ResolvedObject> {
        let program = request.program;
        let offline = std::env::var_os("CUTEAFD_AOT_OFFLINE").as_deref() == Some("1".as_ref());
        // Discovery precedes entry publication. The two hashes have distinct
        // domains. Neither entry maintenance nor GC acquires discovery locks.
        resolve_miss(
            l1,
            CompileKind::Identity,
            lookup,
            || {
                let index = local_directory(l1, &["identities", &lookup[..2], lookup])?;
                // Keep successful replay quiet across releases. On a miss
                // retain all reasons at debug level and summarize once.
                let mut skipped = 0;
                let mut last = String::new();
                let mut skip = |key: &str, reason: String| {
                    tracing::debug!(program, key, %reason, "skipping dense inputs");
                    skipped += 1;
                    last = format!("identities/{}/{lookup}/{key}.json: {reason}", &lookup[..2]);
                };
                for item in Dir::read_from(&index)? {
                    let item = item?;
                    let Ok(filename) = item.file_name().to_str() else {
                        continue;
                    };
                    let Some(key) = filename.strip_suffix(".json") else {
                        continue;
                    };
                    if validate_key(key).is_err() {
                        continue;
                    }
                    let file = match Receipt::open(&index, filename) {
                        Err(e)
                            if e.kind() == io::ErrorKind::InvalidInput
                                && e.raw_os_error().is_none() =>
                        {
                            skip(key, e.to_string());
                            continue;
                        }
                        result => result?,
                    };
                    let mut receipt: Receipt = match serde_json::from_reader(file) {
                        Ok(receipt) => receipt,
                        Err(error) if !error.is_io() => {
                            skip(key, error.to_string());
                            continue;
                        }
                        Err(error) => return Err(error.into()),
                    };
                    let object = match receipt.object(self, l1, request, lookup, plan) {
                        Ok(object) => object,
                        Err(error) => {
                            skip(key, error.to_string());
                            continue;
                        }
                    };
                    if object.entry_key() != key {
                        skip(key, "dense receipt address mismatch".into());
                        continue;
                    }
                    if !need_entry {
                        return Ok(Some(object));
                    }
                    let tree = object.directory.parent().unwrap();
                    match object.verified_sha256(tree) {
                        Ok(Some(sha)) if object.recorded_sha256.as_ref() == Some(&sha) => {
                            return Ok(Some(object))
                        }
                        Ok(Some(_)) => {
                            skip(key, "dense object disagrees with compiler inputs".into())
                        }
                        Ok(None) => skip(key, "damaged entry".into()),
                        Err(e) if e.kind() == io::ErrorKind::NotFound => {
                            skip(key, "missing entry".into())
                        }
                        Err(e) => return Err(e),
                    }
                }
                if skipped > 0 {
                    eprintln!("[aot] {program}: skipped {skipped} receipts, last {last}");
                }
                Ok(None)
            },
            || {
                if offline {
                    return Err(io::Error::other(format!(
                        "offline dense inputs miss {program} {lookup}"
                    )));
                }
                with_scratch(l1, |scratch| {
                    let manifest = compile_package(
                        scratch,
                        scratch,
                        request.metadata,
                        |prediction, work| request.compile(prediction, work, true),
                        |package, _| seal(package, program, plan.clone()),
                    )?;
                    let work = open_member(
                        &File::open(scratch)?,
                        Path::new("compile"),
                        OFlags::DIRECTORY,
                    )?;
                    let file = Receipt::open(&work, "inputs.json")?;
                    let mut receipt: Receipt = serde_json::from_reader(file)?;
                    let mut object = receipt.object(self, l1, request, lookup, plan)?;
                    let key = object.entry_key();
                    // Always bind the fresh compiler receipt to the fresh
                    // object before considering an earlier publication.
                    object.checked(&manifest)?;
                    let published = Cell::new(None);
                    resolve_tree(
                        l1,
                        Candidate::Entry(key),
                        |stage| {
                            fs::rename(scratch.join("package"), stage.join("package"))?;
                            fs::write(stage.join("manifest.sha256"), checksum(key, &manifest))
                        },
                        |tree| match object.verified_sha256(tree)? {
                            Some(sha) => {
                                published.set(Some(sha));
                                Ok(GroupValidity::Valid)
                            }
                            None => Ok(GroupValidity::Damaged),
                        },
                    )?;
                    // Capture the winner under its entry lock. Reopening
                    // the path here could race GC. Identical inputs can
                    // produce different object bytes across compilations.
                    receipt.object_sha256 = published
                        .into_inner()
                        .ok_or_else(|| invalid("missing published dense digest"))?;
                    let path = scratch.join("receipt.json");
                    let mut out = File::create_new(&path)?;
                    out.write_all(&serde_json::to_vec(&receipt)?)?;
                    out.sync_all()?;
                    let index = local_directory(l1, &["identities", &lookup[..2], lookup])?;
                    renameat(CWD, &path, &index, format!("{key}.json"))?;
                    index.sync_all()?;
                    object.recorded_sha256 = Some(receipt.object_sha256);
                    Ok(object)
                })
            },
        )
    }
}

#[test]
fn receipt_replaced_by_symlink_is_invalid_but_open_errors_propagate() -> io::Result<()> {
    use std::os::unix::fs::symlink;

    let root = tempfile::tempdir()?;
    let dir = File::open(root.path())?;
    let path = root.path().join(format!("{}.json", "a".repeat(64)));
    File::create_new(&path)?;
    let item = Dir::read_from(&dir)?
        .collect::<rustix::io::Result<Vec<_>>>()?
        .into_iter()
        .find(|item| item.file_name().to_bytes().ends_with(b".json"))
        .unwrap();
    let name = item.file_name().to_str().unwrap();
    Receipt::open(&dir, name)?;
    fs::rename(&path, root.path().join("original"))?;
    symlink("original", &path)?;
    let error = Receipt::open(&dir, name).unwrap_err();
    assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
    assert_eq!(error.raw_os_error(), None);
    fs::remove_file(path)?;
    assert_eq!(
        Receipt::open(&dir, name).unwrap_err().raw_os_error(),
        Some(libc::ENOENT)
    );
    Ok(())
}
