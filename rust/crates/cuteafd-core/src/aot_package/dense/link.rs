//! One demand-selected coordinator DSO. Publication and pinned delivery only.
use super::*;
use crate::aot_pin::{pin_launch, LaunchPin};
use serde_json::json;

/// Hold through the last consumer of the package. A process receiving
/// the path must obtain and revalidate its own pin before handoff.
#[must_use]
pub struct PinnedDenseGroup {
    package: PathBuf,
    _pin: LaunchPin,
}

impl PinnedDenseGroup {
    pub fn package(&self) -> &Path {
        &self.package
    }
}

/// Immutable DSO ownership. The launch keeps its Stage A bundle separately:
/// unrelated candidates must not change the linked group or its manifest.
pub struct DenseGroup<'a> {
    objects: BTreeMap<String, ResolvedObject>,
    l1: &'a Path,
    image: &'a Path,
    stage_a_sha256: String,
    owner: Value,
    key: String,
}

impl<'a> DenseGroup<'a> {
    /// Derive the entire demand before looking up either layer. Each
    /// per-program source key must include this image's checked toolchain.
    pub fn new(
        image: &'a Path,
        l1: &'a Path,
        requests: &[DenseObjectRequest<'_>],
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
            let (key, _) = request.identity_from(&metadata)?;
            let obj = request.object(l1, key);
            if sorted.insert(obj.program.clone(), obj).is_some() {
                return Err(invalid("duplicate dense program owner"));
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
            .map(|(name, obj)| (name, obj.entry_key()))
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
        let mul1: Vec<_> = self
            .objects
            .keys()
            .filter(|name| name.starts_with("dense_trellis_k6_mul1_"))
            .map(|name| name.trim_start_matches("dense_trellis_k6_"))
            .collect();
        json!({
            "schema": 1, "capability": [12, 0], "group": self.owner,
            "families": {"dense_trellis_k6": {"mul1_programs": mul1}},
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
            if programs.len() != self.objects.len() || doc != self.manifest(Vec::new()) {
                return Err(invalid("dense group ownership mismatch"));
            }
            for (record, (name, obj)) in programs.into_iter().zip(&self.objects) {
                verify_record(record, name, &obj.source_key, obj.entry_key())?;
            }
            Ok(files)
        })
    }

    /// Pure Rust read-only package check. Never takes a compiler lock,
    /// quarantines content, or requires the original linker inputs.
    pub fn pin(&self, pin_id: &str) -> io::Result<PinnedDenseGroup> {
        let tree = self.l1.join("groups").join(&self.key[..2]).join(&self.key);
        let pin = pin_launch(self.l1, pin_id, &[&self.key], &[], || {
            if self.verify(&tree)? == GroupValidity::Damaged {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("damaged dense group {}", self.key),
                ));
            }
            Ok(())
        })?;
        Ok(PinnedDenseGroup {
            package: tree.join("package"),
            _pin: pin,
        })
    }

    /// Publish on a miss from already compiled entries. Pin and recheck
    /// after releasing the group lock because GC may win the intervening race.
    pub fn resolve(&self, python: &Path, pin_id: &str) -> io::Result<PinnedDenseGroup> {
        if std::env::var_os("CUTEAFD_AOT_OFFLINE").as_deref() == Some("1".as_ref()) {
            return self.pin(pin_id).map_err(|e| {
                io::Error::new(e.kind(), format!("offline dense group {}: {e}", self.key))
            });
        }
        resolve_group(
            self.l1,
            &self.key,
            |stage| self.link(python, pin_id, stage),
            |tree| self.verify(tree),
        )?;
        self.pin(pin_id)
    }

    fn link(&self, python: &Path, pin_id: &str, stage: &Path) -> io::Result<()> {
        let l1 = self.l1;
        let keys: Vec<_> = self.objects.values().map(|obj| obj.entry_key()).collect();
        let _pin = pin_launch(l1, pin_id, &[], &keys, || {
            self.objects.values().try_for_each(|obj| obj.revalidate())
        })?;
        with_scratch(l1, |build| {
            let mut programs = Vec::new();
            for (name, obj) in &self.objects {
                let package = obj.directory();
                let manifest: ObjectManifest =
                    serde_json::from_reader(File::open(package.join("manifest.json"))?)?;
                for member in members(name) {
                    let path = if member == "dsv4_programs.h" {
                        build.join(format!("{name}.table"))
                    } else {
                        build.join(&member)
                    };
                    fs::copy(package.join(&member), &path)?;
                    let mut file = File::open(path)?;
                    if member.ends_with(".o") {
                        verify_relocatable(&mut file)?;
                    }
                    let expected = manifest
                        .files
                        .get(&member)
                        .ok_or_else(|| invalid("missing dense input"))?;
                    if digest(file)? != expected.sha256 {
                        return Err(invalid(format!("dense input changed: {member}")));
                    }
                }
                programs.push(manifest.program);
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
            if fs::read(prediction)? != bytes {
                return Err(invalid("dense group manifest changed during link"));
            }
            let library = self.owner["library"].as_str().unwrap();
            let target = build.join(library);
            let file = File::open(&target)?;
            manifest["files"] = json!({(library): {
                "bytes": file.metadata()?.len(), "sha256": digest(file)?
            }});
            let package = stage.join("package");
            fs::create_dir(&package)?;
            fs::rename(target, package.join(library))?;
            let bytes = serde_json::to_vec(&manifest)?;
            fs::write(package.join("manifest.json"), &bytes)?;
            fs::write(stage.join("manifest.sha256"), checksum(&self.key, &bytes))
        })
    }
}
