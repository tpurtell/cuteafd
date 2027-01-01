//! One demand-selected coordinator DSO. Publication and pinned delivery only.
use super::*;
use crate::aot_pin::{pin_launch, LaunchPin};
use rustix::fs::{
    openat, openat2, renameat_with, statx, AtFlags, Dir, Mode, RenameFlags, ResolveFlags,
    StatxFlags, CWD,
};
use serde_json::json;
use std::os::unix::fs::MetadataExt;

// Bump in lockstep with aot_link_kit.py whenever the Rust-written
// package or manifest format changes independently of the link kit.
const GROUP_FORMAT: &str = "cuteafd dense group sm120 v1";

/// Hold through the last consumer of the package. A process receiving
/// the path must obtain and revalidate its own pin before handoff.
#[must_use]
pub struct PinnedDenseGroup {
    package: PathBuf,
    _pin: LaunchPin,
}

impl PinnedDenseGroup {
    fn acquire(
        l1: &Path,
        key: &str,
        pin_id: &str,
        verify: impl FnOnce(&Path) -> io::Result<GroupValidity>,
    ) -> io::Result<Self> {
        let tree = l1.join("groups").join(&key[..2]).join(key);
        let pin = pin_launch(l1, pin_id, &[key], &[], || {
            if verify(&tree)? == GroupValidity::Damaged {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("damaged dense group {key} at {}", tree.display()),
                ));
            }
            Ok(())
        })?;
        Ok(PinnedDenseGroup {
            package: tree.join("package"),
            _pin: pin,
        })
    }

    pub fn package(&self) -> &Path {
        &self.package
    }
}

fn mount_id(dir: &File) -> io::Result<u64> {
    let stat = statx(dir, "", AtFlags::EMPTY_PATH, StatxFlags::MNT_ID)?;
    if stat.stx_mask & StatxFlags::MNT_ID.bits() == 0 {
        return Err(invalid("cannot verify dense stage mount"));
    }
    Ok(stat.stx_mnt_id)
}

fn empty_stage(l1: &Path, stage: &Path) -> io::Result<File> {
    let dir = File::from(openat2(
        CWD,
        stage,
        OFlags::DIRECTORY | OFlags::CLOEXEC,
        Mode::empty(),
        ResolveFlags::NO_SYMLINKS,
    )?);
    if mount_id(&dir)? != mount_id(&File::open(l1)?)? {
        return Err(invalid("dense stage must be on the L1 mount"));
    }
    for item in Dir::read_from(&dir)? {
        if !matches!(item?.file_name().to_bytes(), b"." | b"..") {
            return Err(invalid("dense stage must be empty"));
        }
    }
    Ok(dir)
}

impl ResolvedObject {
    fn snapshot(&self, build: &Path) -> io::Result<Value> {
        let mut program = None;
        let allowed = members(&self.program);
        let validity = inspect_tree(
            &self.l1,
            self.directory.parent().unwrap(),
            &self.key,
            |bytes| {
                let entry = checked_entry(bytes, &self.program, &self.source_key, &self.key)?;
                self.check_recorded_hash(&entry.program).map_err(|error| {
                    io::Error::new(error.kind(), Rediscover::StaleReceipt(self.key.clone()))
                })?;
                program = Some(entry.program);
                Ok(entry.files)
            },
            |member, mut source, size| {
                if !allowed.iter().any(|name| name == member) {
                    return Err(invalid("unexpected dense input"));
                }
                let path = if member == "dsv4_programs.h" {
                    build.join(format!("{}.table", self.program))
                } else {
                    build.join(member)
                };
                let mut file = File::options()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(path)?;
                let bytes = io::copy(&mut source, &mut file)?;
                if bytes != size {
                    return Err(invalid("dense input changed while copying"));
                }
                use std::io::Seek;
                file.rewind()?;
                if member.ends_with(".o") {
                    verify_relocatable(&mut file)?;
                }
                Ok(Member {
                    bytes,
                    sha256: digest(file)?,
                })
            },
        )?;
        if validity == GroupValidity::Damaged {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("damaged AOT object {}", self.key),
            ));
        }
        program.ok_or_else(|| invalid("missing dense record"))
    }
}

#[derive(Debug, thiserror::Error)]
enum Rediscover {
    #[error("dense entry {0} evicted before link")]
    Evicted(String),
    #[error("dense entry {0} changed since compiler inputs were recorded")]
    StaleReceipt(String),
    // The second pass verifies the entry, quarantines it and compiles again.
    #[error("unusable dense entry {0}: {1}")]
    Unusable(String, io::Error),
}

// Release publication locks before revisiting evicted, stale or damaged
// inputs. Compiler, linker and pin errors remain terminal.
pub(super) fn retry_inputs<T>(mut attempt: impl FnMut(bool) -> io::Result<T>) -> io::Result<T> {
    for pass in 0..3 {
        match attempt(pass != 0) {
            Err(e) if e.get_ref().is_some_and(|cause| cause.is::<Rediscover>()) => continue,
            result => return result,
        }
    }
    attempt(true)
}

/// Immutable DSO ownership. The launch keeps its Stage A bundle separately:
/// unrelated candidates must not change the linked group or its manifest.
pub struct DenseGroup<'a> {
    inputs: BTreeMap<String, ResolvedObject>,
    l1: &'a Path,
    image: &'a Path,
    stage_a_sha256: String,
    owner: Value,
    key: String,
}

impl<'a> DenseGroup<'a> {
    pub(super) fn discover<'r>(
        image: &'a Path,
        l1: &'a Path,
        requests: &[DenseObjectRequest<'r>],
        discover: impl Fn(DenseObjectRequest<'r>, &str, &Value) -> io::Result<ResolvedObject>,
    ) -> io::Result<Self> {
        let first = requests
            .first()
            .ok_or_else(|| invalid("empty dense group"))?;
        let metadata: Value = serde_json::from_slice(first.metadata)?;
        let mut sorted = BTreeMap::new();
        for request in requests {
            if !std::ptr::eq(request.metadata, first.metadata) && request.metadata != first.metadata
            {
                return Err(invalid("mixed dense Stage A bundles"));
            }
            let (key, plan) = request.identity_from(&metadata)?;
            if sorted
                .insert(request.program, (*request, key, plan))
                .is_some()
            {
                return Err(invalid("duplicate dense program owner"));
            }
        }
        // Validate the complete selection before the first possible compile.
        let sorted = sorted
            .into_iter()
            .map(|(name, (request, lookup, plan))| {
                Ok((name.to_owned(), discover(request, &lookup, &plan)?))
            })
            .collect::<io::Result<BTreeMap<_, _>>>()?;
        let identity: Value =
            serde_json::from_reader(File::open(image.join("share/AOT_TOOLCHAIN_IDENTITY.json"))?)?;
        let (kit, toolchain) = coordinator_toolchain(&identity)?;
        let entries: Vec<_> = sorted
            .iter()
            .map(|(name, input)| (name, input.entry_key()))
            .collect();
        let key = digest(
            serde_json::to_vec(&(GROUP_FORMAT, &entries, kit, toolchain, "sm_120f"))?.as_slice(),
        )?;
        let owner = json!({
            "group_key": key, "entries": entries, "arch_sm": "sm_120f",
            "link_kit_sha256": kit, "toolchain_key": toolchain,
            "library": format!("libcuteafd_launch_{key}.so"),
        });
        Ok(Self {
            inputs: sorted,
            stage_a_sha256: digest(first.metadata)?,
            l1,
            image,
            owner,
            key,
        })
    }

    pub fn group_key(&self) -> &str {
        &self.key
    }

    /// Bind the launch slice to this bundle independently of group reuse.
    pub fn stage_a_sha256(&self) -> &str {
        &self.stage_a_sha256
    }

    fn manifest(&self, programs: Vec<Value>) -> Value {
        let stems = |prefix: &str| {
            self.inputs
                .keys()
                .filter_map(|name| name.strip_prefix("dense_trellis_k6_"))
                .filter(|stem| stem.starts_with(prefix))
                .collect::<Vec<_>>()
        };
        json!({
            "schema": 1, "capability": [12, 0], "group": self.owner,
            "families": {"dense_trellis_k6": {
                "mul1_programs": stems("mul1_"), "v41_programs": stems("v41_"),
            }},
            "programs": programs,
        })
    }

    fn verify(&self, tree: &Path) -> io::Result<GroupValidity> {
        verify_tree(self.l1, tree, &self.key, |bytes| {
            let mut doc: Value = serde_json::from_slice(bytes)?;
            let files: BTreeMap<String, Member> = serde_json::from_value(
                doc.as_object_mut()
                    .and_then(|m| m.remove("files"))
                    .ok_or_else(|| invalid("missing dense files"))?,
            )?;
            let library = self.owner["library"].as_str().unwrap();
            if files.len() != 1
                || files
                    .get(library)
                    .is_none_or(|m| m.bytes == 0 || validate_key(&m.sha256).is_err())
            {
                return Err(invalid("invalid dense library"));
            }
            let Value::Array(programs) = doc["programs"].take() else {
                return Err(invalid("missing dense programs"));
            };
            doc["programs"] = json!([]);
            if programs.len() != self.inputs.len() || doc != self.manifest(Vec::new()) {
                return Err(invalid("dense group ownership mismatch"));
            }
            for (record, (name, input)) in programs.into_iter().zip(&self.inputs) {
                // A later build of the same inputs can have different object
                // bytes. The sealed DSO is bound to the inputs and its own
                // program records, independent of the current .o generation.
                verify_record(record, name, &input.source_key, input.entry_key())?;
            }
            Ok(files)
        })
        .map_err(|e| {
            if e.raw_os_error().is_some() {
                return e;
            }
            io::Error::new(
                e.kind(),
                format!("dense group {} at {}: {e}", self.key, tree.display()),
            )
        })
    }

    /// Pure Rust read-only package check. Never takes a compiler lock,
    /// quarantines content, or requires the original linker inputs.
    pub fn pin(&self, pin_id: &str) -> io::Result<PinnedDenseGroup> {
        PinnedDenseGroup::acquire(self.l1, &self.key, pin_id, |tree| self.verify(tree))
    }

    /// Warm launches take only the group pin after receipt replay.
    pub(super) fn resolve(&self, python: &Path, pin_id: &str) -> io::Result<PinnedDenseGroup> {
        if std::env::var_os("CUTEAFD_AOT_OFFLINE").as_deref() == Some("1".as_ref()) {
            return self.pin(pin_id).map_err(|e| {
                io::Error::new(e.kind(), format!("offline dense group {}: {e}", self.key))
            });
        }
        pin_or_publish(
            || self.pin(pin_id),
            || {
                resolve_group(
                    self.l1,
                    &self.key,
                    |stage| self.link(python, pin_id, stage),
                    |tree| self.verify(tree),
                )
            },
        )
    }

    // GC evicts whole entry directories. Probe roots under the same pin
    // that protects snapshot and link.
    pub(super) fn pin_inputs(&self, pin_id: &str) -> io::Result<LaunchPin> {
        let keys: Vec<_> = self
            .inputs
            .values()
            .map(ResolvedObject::entry_key)
            .collect();
        let root = File::open(self.l1)?;
        pin_launch(self.l1, pin_id, &[], &keys, || -> io::Result<()> {
            for input in self.inputs.values() {
                let entry = input
                    .directory
                    .parent()
                    .unwrap()
                    .strip_prefix(self.l1)
                    .map_err(io::Error::other)?;
                match openat2(
                    &root,
                    entry,
                    OFlags::DIRECTORY | OFlags::CLOEXEC,
                    Mode::empty(),
                    ResolveFlags::NO_SYMLINKS | ResolveFlags::NO_XDEV,
                ) {
                    Ok(_) => (),
                    Err(rustix::io::Errno::NOENT) => {
                        return Err(io::Error::new(
                            io::ErrorKind::NotFound,
                            Rediscover::Evicted(input.key.clone()),
                        ))
                    }
                    Err(e) => return Err(e.into()),
                }
            }
            Ok(())
        })
    }

    /// Link into a caller-owned private stage on the L1 filesystem. The
    /// caller owns the unique pin ID and cleanup of failed stages.
    pub(super) fn link(&self, python: &Path, pin_id: &str, stage: &Path) -> io::Result<()> {
        if std::env::var_os("CUTEAFD_AOT_OFFLINE").as_deref() == Some("1".as_ref()) {
            return Err(io::Error::other("offline cache mode forbids lazy linking"));
        }
        let l1 = self.l1;
        let stage = empty_stage(l1, stage)?;
        let _pin = self.pin_inputs(pin_id)?;
        with_scratch(l1, |build| {
            let mut programs = Vec::new();
            for input in self.inputs.values() {
                programs.push(input.snapshot(build).map_err(|e| {
                    let stale = e.get_ref().is_some_and(|cause| cause.is::<Rediscover>());
                    if stale
                        || e.raw_os_error().is_some()
                        || !matches!(
                            e.kind(),
                            io::ErrorKind::InvalidData
                                | io::ErrorKind::UnexpectedEof
                                | io::ErrorKind::InvalidInput
                        )
                    {
                        return e;
                    }
                    io::Error::new(e.kind(), Rediscover::Unusable(input.key.clone(), e))
                })?);
            }
            let mut manifest = self.manifest(programs);
            let prediction = build.join("dsv4_programs.json");
            let bytes = serde_json::to_vec(&manifest)?;
            fs::write(&prediction, &bytes)?;
            run(Command::new(python)
                .arg(self.image.join("scripts/build/aot_link_kit.py"))
                .arg("link-dense")
                .arg("--build")
                .arg(build))?;
            let scratch = File::open(build)?;
            let mut snapshot = Vec::new();
            open_member(&scratch, &prediction, OFlags::NONBLOCK)?.read_to_end(&mut snapshot)?;
            if snapshot != bytes {
                return Err(invalid("dense group manifest changed during link"));
            }
            let library = self.owner["library"].as_str().unwrap();
            let package = build.join("package");
            fs::create_dir(&package)?;
            fs::rename(build.join(library), package.join(library))?;
            let file = open_member(&File::open(&package)?, Path::new(library), OFlags::NONBLOCK)?;
            let meta = file.metadata()?;
            if !meta.is_file() || meta.nlink() != 1 || meta.len() == 0 {
                return Err(invalid("expected a private nonempty dense DSO"));
            }
            manifest["files"] = json!({(library): {
                "bytes": meta.len(), "sha256": digest(file)?
            }});
            let bytes = serde_json::to_vec(&manifest)?;
            fs::write(package.join("manifest.json"), &bytes)?;
            renameat_with(
                &scratch,
                "package",
                &stage,
                "package",
                RenameFlags::NOREPLACE,
            )?;
            use std::io::Write;
            let mut receipt = File::from(openat(
                &stage,
                "manifest.sha256",
                OFlags::WRONLY | OFlags::CREATE | OFlags::EXCL | OFlags::CLOEXEC,
                Mode::RUSR | Mode::WUSR,
            )?);
            receipt.write_all(checksum(&self.key, &bytes).as_bytes())
        })
    }
}

// An old hit can be evicted between release of the publication lock and
// acquisition of the launch pin. Bound retries even under repeated eviction.
// A verifier or linker error during publication is final.
fn pin_or_publish(
    pin: impl Fn() -> io::Result<PinnedDenseGroup>,
    mut publish: impl FnMut() -> io::Result<PathBuf>,
) -> io::Result<PinnedDenseGroup> {
    use io::ErrorKind::{InvalidData, NotFound};
    for _ in 0..3 {
        match pin() {
            Err(e) if matches!(e.kind(), NotFound | InvalidData) => {
                publish()?;
            }
            result => return result,
        }
    }
    pin()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_pin::with_gc_exclusion;
    use std::time::UNIX_EPOCH;

    #[test]
    fn repin_after_eviction_between_publication_and_handoff() -> io::Result<()> {
        // Exercise just the cache handoff with an actual SM120 manifest.
        // The dev-image test verifies the associated link and DSO checks.
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../cuteafd-loader/src/plan/fixtures/ergo-sm120-static-trellis.json");
        let key = digest(File::open(&manifest)?)?;
        let root = tempfile::tempdir()?;
        let l1 = root.path();
        let verify = |tree: &Path| -> io::Result<GroupValidity> {
            assert_eq!(
                digest(File::open(tree.join("package/manifest.json"))?)?,
                key
            );
            Ok(GroupValidity::Valid)
        };
        let pin = || PinnedDenseGroup::acquire(l1, &key, "starter", verify);
        let mut publications = 0;
        let guard = pin_or_publish(pin, || {
            let path = resolve_group(
                l1,
                &key,
                |stage| {
                    fs::create_dir(stage.join("package"))?;
                    fs::copy(&manifest, stage.join("package/manifest.json"))?;
                    Ok(())
                },
                verify,
            )?;
            publications += 1;
            if publications == 1 {
                with_gc_exclusion(l1, |gc| {
                    assert!(gc.may_evict(Candidate::Group(&key), UNIX_EPOCH));
                    fs::rename(&path, l1.join("evicted"))
                })?;
            }
            Ok(path)
        })?;
        assert_eq!(publications, 2);
        with_gc_exclusion(l1, |gc| {
            assert!(!gc.may_evict(Candidate::Group(&key), UNIX_EPOCH));
            assert!(guard.package().join("manifest.json").is_file());
            Ok(())
        })?;
        drop(guard);
        let _warm = pin_or_publish(pin, || panic!("warm pin must skip publication"))?;
        Ok(())
    }
}
