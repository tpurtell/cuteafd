//! One demand-selected coordinator DSO. No cache lookup/publication or activation.
use super::*;
use crate::aot_pin::pin_launch;
use rustix::fs::{
    openat, openat2, renameat_with, statx, AtFlags, Dir, Mode, RenameFlags, ResolveFlags,
    StatxFlags, CWD,
};
use serde_json::json;
use std::os::unix::fs::MetadataExt;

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

/// Immutable DSO ownership. The launch keeps its Stage A bundle separately:
/// unrelated candidates must not change the linked group or its manifest.
pub struct DenseGroup<'a> {
    objects: BTreeMap<&'a str, &'a ResolvedObject>,
    image: &'a Path,
    owner: Value,
    key: String,
}

impl<'a> DenseGroup<'a> {
    /// Use entries resolved against the same frozen Stage A bundle. Their
    /// per-program source keys must include this image's checked toolchain.
    pub fn new(image: &'a Path, objects: &'a [ResolvedObject]) -> io::Result<Self> {
        let first = objects
            .first()
            .ok_or_else(|| invalid("empty dense group"))?;
        let mut sorted = BTreeMap::new();
        for obj in objects {
            if obj.stage_a_sha256 != first.stage_a_sha256 {
                return Err(invalid("mixed dense Stage A bundles"));
            }
            if obj.l1 != first.l1 || sorted.insert(obj.program.as_str(), obj).is_some() {
                return Err(invalid("mixed L1 roots or duplicate dense program owner"));
            }
        }
        let identity: Value =
            serde_json::from_reader(File::open(image.join("share/AOT_TOOLCHAIN_IDENTITY.json"))?)?;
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
        let entries: Vec<_> = sorted
            .iter()
            .map(|(name, obj)| (*name, obj.entry_key()))
            .collect();
        let kit = field("link_kit_sha256")?;
        let toolchain = field("toolchain_key")?;
        let key = digest(serde_json::to_vec(&(&entries, kit, toolchain, "sm_120f"))?.as_slice())?;
        let owner = json!({
            "group_key": key, "entries": entries, "arch_sm": "sm_120f",
            "link_kit_sha256": kit, "toolchain_key": toolchain,
            "library": format!("libcuteafd_launch_{key}.so"),
        });
        Ok(Self {
            objects: sorted,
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
        &self.objects.values().next().unwrap().stage_a_sha256
    }

    fn manifest(&self, programs: Vec<Value>) -> Value {
        let stems = |prefix: &str| {
            self.objects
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

    /// Link into a caller-owned private stage on the L1 filesystem. The
    /// caller owns the unique pin ID and cleanup of failed stages.
    pub fn link(&self, python: &Path, pin_id: &str, stage: &Path) -> io::Result<()> {
        if std::env::var_os("CUTEAFD_AOT_OFFLINE").as_deref() == Some("1".as_ref()) {
            return Err(io::Error::other("offline cache mode forbids lazy linking"));
        }
        let l1 = &self.objects.values().next().unwrap().l1;
        let stage = empty_stage(l1, stage)?;
        let keys: Vec<_> = self.objects.values().map(|obj| obj.entry_key()).collect();
        with_scratch(l1, |build| {
            let mut programs = Vec::new();
            let _pin = pin_launch(l1, pin_id, &[], &keys, || -> io::Result<()> {
                for obj in self.objects.values() {
                    programs.push(obj.snapshot(build)?);
                }
                Ok(())
            })?;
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
