//! One demand-selected coordinator DSO. No cache lookup/publication or activation.
use super::*;
use crate::aot_pin::pin_launch;
use serde_json::json;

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

    /// Link into a caller-owned private stage on the L1 filesystem. The
    /// caller owns the unique pin ID and cleanup of failed stages.
    pub fn link(&self, python: &Path, pin_id: &str, stage: &Path) -> io::Result<()> {
        if std::env::var_os("CUTEAFD_AOT_OFFLINE").as_deref() == Some("1".as_ref()) {
            return Err(io::Error::other("offline cache mode forbids lazy linking"));
        }
        let l1 = &self.objects.values().next().unwrap().l1;
        let keys: Vec<_> = self.objects.values().map(|obj| obj.entry_key()).collect();
        let _pin = pin_launch(l1, pin_id, &[], &keys, || {
            self.objects.values().try_for_each(|obj| obj.revalidate())
        })?;
        with_scratch(l1, |build| {
            let mut programs = Vec::new();
            let mut mul1 = Vec::new();
            for (&name, obj) in &self.objects {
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
                if name.starts_with("dense_trellis_k6_mul1_") {
                    mul1.push(name.trim_start_matches("dense_trellis_k6_"));
                }
                programs.push(manifest.program);
            }
            let mut manifest = json!({
                "schema": 1, "capability": [12, 0], "group": self.owner,
                "families": {"dense_trellis_k6": {"mul1_programs": mul1}},
                "programs": programs,
            });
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
