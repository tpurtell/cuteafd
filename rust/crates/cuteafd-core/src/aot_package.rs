//! Resolve local expert packages, dense objects and linked groups before service startup.
//! The caller owns demand discovery, source checks, host/slot leases and launch pin lifetimes.
use crate::aot_lock::validate_key;
use crate::aot_publish::{open_member, resolve_group, walk_tree, with_scratch, GroupValidity};
use rustix::fs::OFlags;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::Command;

mod dense;
mod experts;
pub use dense::{DenseGroup, DenseObjectRequest, InstalledDense, PinnedDenseGroup, ResolvedObject};
pub use experts::InstalledExperts;

fn compiler_settings() -> io::Result<BTreeMap<String, String>> {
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
    Ok(settings)
}

pub struct PackageRequest<'a> {
    /// Current checked program entry keys, link kit, architecture and
    /// toolchain, hashed by the caller. Never a launch ID or a cache path.
    pub source_key: &'a str,
    pub python: &'a Path,
    pub family: &'a str,
    pub role: &'a str,
    pub metadata: &'a [u8],
    pub runtime: &'a Path,
    pub tools: &'a Path,
    pub build_args: &'a [String],
}

/// Pin this exact group_key, then call revalidate inside pin_launch.
#[derive(Debug)]
pub struct ResolvedPackage {
    l1: PathBuf,
    group_key: String,
    package: PathBuf,
    runtime_digest: String,
}

impl ResolvedPackage {
    pub fn group_key(&self) -> &str {
        &self.group_key
    }
    pub fn package(&self) -> &Path {
        &self.package
    }

    /// Read only. Never takes a compile lock or attempts recovery.
    pub fn revalidate(&self) -> io::Result<()> {
        if verify(
            &self.l1,
            self.package.parent().unwrap(),
            &self.group_key,
            &self.runtime_digest,
        )? == GroupValidity::Damaged
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("damaged AOT package {}", self.group_key),
            ));
        }
        Ok(())
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

// Mirror the Python parser's ownership rules, including abbreviated and
// --option=value spellings. Linker locations are forwarded unchanged, but
// their contents are already covered by the caller's source/toolchain key.
const OWNED: &[&str] = &[
    "--role",
    "--stage-dir",
    "--record-fp8-inputs",
    "--record-exl3-inputs",
    "--verify-metadata",
    "--output",
    "--build-dir",
    "--metadata-only",
    "--compare-package",
    "--runtime",
];
const LINK: &[&str] = &["--cuda-include", "--cuda-libdir", "--cuda-driver", "--cxx"];

fn recipe(args: &[String]) -> io::Result<Vec<&str>> {
    let mut recipe = Vec::new();
    let mut args = args.iter().map(String::as_str);
    while let Some(token) = args.next() {
        let (option, value) = token
            .split_once('=')
            .map_or((token, None), |(k, v)| (k, Some(v)));
        if option.starts_with("--") {
            if OWNED.iter().any(|name| name.starts_with(option)) {
                return Err(invalid(format!("reserved AOT option {option}")));
            }
            if LINK.contains(&option) {
                let path = value.or_else(|| args.next());
                if path.is_none_or(|p| p.is_empty() || p.starts_with('-')) {
                    return Err(invalid(format!("missing path for {option}")));
                }
                continue;
            }
            if LINK.iter().any(|name| name.starts_with(option)) {
                return Err(invalid(format!(
                    "use full linker option instead of {option}"
                )));
            }
        }
        recipe.push(token);
    }
    Ok(recipe)
}

impl PackageRequest<'_> {
    fn identity(&self) -> io::Result<(String, String)> {
        validate_key(self.source_key)?;
        if !matches!(self.family, "exl3" | "fp8") {
            return Err(invalid("expected exl3 or fp8"));
        }
        if !matches!(self.role, "spark" | "coordinator") {
            return Err(invalid("expected spark or coordinator"));
        }
        let semantic = recipe(self.build_args)?;
        let mut metadata: serde_json::Value = serde_json::from_slice(self.metadata)
            .map_err(|e| invalid(format!("invalid Stage A metadata: {e}")))?;
        if !metadata.is_object() {
            return Err(invalid("Stage A metadata must be an object"));
        }
        metadata.sort_all_objects();
        let runtime = digest(File::open(self.runtime)?)?;
        let mut hash = Sha256::new();
        hash.update(b"cuteafd expert package\0");
        hash.update(self.source_key);
        hash.update(&runtime);
        hash.update(serde_json::to_vec(&(
            self.family,
            self.role,
            semantic,
            metadata,
        ))?);
        Ok((format!("{:x}", hash.finalize()), runtime))
    }

    pub fn resolve(&self, l1: &Path) -> io::Result<ResolvedPackage> {
        self.resolve_local(
            l1,
            std::env::var_os("CUTEAFD_AOT_OFFLINE").as_deref() == Some("1".as_ref()),
        )
    }

    fn resolve_local(&self, l1: &Path, offline: bool) -> io::Result<ResolvedPackage> {
        let (key, runtime) = self.identity()?;
        let verifier = if self.family == "exl3" {
            "package_exl3_aot.py"
        } else {
            "package_fp8_moe_aot.py"
        };
        let group = resolve_group(
            l1,
            &key,
            |stage| {
                if offline {
                    return Err(io::Error::other(format!("offline AOT package miss {key}")));
                }
                compile(
                    l1,
                    stage,
                    self.metadata,
                    |prediction, work| {
                        run(Command::new(self.python)
                            .arg(self.tools.join("cuteafd_aot_compile.py"))
                            .arg(self.family)
                            .args(["--role", self.role, "--verify-metadata"])
                            .arg(prediction)
                            .arg("--stage-dir")
                            .arg(work)
                            .args(self.build_args)
                            .arg("--runtime")
                            .arg(self.runtime))
                    },
                    |package, prediction| {
                        let manifest = fs::read(package.join("manifest.json"))?;
                        // Verify the actual installed bytes, including copies and
                        // shared destinations, before binding them to this key.
                        run(Command::new(self.python)
                            .arg("-S")
                            .arg(self.tools.join(verifier))
                            .args(["verify", "--role", self.role, "--package"])
                            .arg(package)
                            .arg("--verify-metadata")
                            .arg(prediction))?;
                        Ok(manifest)
                    },
                    &key,
                )
            },
            |path| verify(l1, path, &key, &runtime),
        )?;
        Ok(ResolvedPackage {
            l1: l1.to_owned(),
            group_key: key,
            package: group.join("package"),
            runtime_digest: runtime,
        })
    }
}

fn compile(
    l1: &Path,
    stage: &Path,
    metadata: &[u8],
    run_compiler: impl FnOnce(&Path, &Path) -> io::Result<()>,
    seal: impl FnOnce(&Path, &Path) -> io::Result<Vec<u8>>,
    key: &str,
) -> io::Result<()> {
    with_scratch(l1, |scratch| {
        let manifest = compile_package(scratch, stage, metadata, run_compiler, seal)?;
        fs::write(stage.join("manifest.sha256"), checksum(key, &manifest))
    })
}

// A recorded dense compile discovers its final key only after Stage B.
fn compile_package(
    scratch: &Path,
    stage: &Path,
    metadata: &[u8],
    run_compiler: impl FnOnce(&Path, &Path) -> io::Result<()>,
    seal: impl FnOnce(&Path, &Path) -> io::Result<Vec<u8>>,
) -> io::Result<Vec<u8>> {
    let prediction = scratch.join("metadata.json");
    fs::write(&prediction, metadata)?;
    let mut permissions = prediction.metadata()?.permissions();
    permissions.set_readonly(true);
    fs::set_permissions(&prediction, permissions)?;
    let work = scratch.join("compile");
    run_compiler(&prediction, &work)?;
    let package = stage.join("package");
    fs::rename(work.join("package"), &package)?;
    let manifest = seal(&package, &prediction)?;
    if fs::read(prediction)? != metadata {
        return Err(io::Error::other(
            "admission snapshot changed during compilation",
        ));
    }
    Ok(manifest)
}

fn run(command: &mut Command) -> io::Result<()> {
    let status = command
        .env("CUDA_VISIBLE_DEVICES", "")
        .env("NVIDIA_VISIBLE_DEVICES", "void")
        .stdout(io::stderr())
        .status()?;
    if !status.success() {
        return Err(io::Error::other(format!(
            "AOT subprocess failed with {status}"
        )));
    }
    Ok(())
}

fn digest(mut file: impl Read) -> io::Result<String> {
    let mut hash = Sha256::new();
    io::copy(&mut file, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}

// The local L1 is trusted. Bind the Stage B verifier's result to both the
// exact admission request and the full manifest, including post-link fields.
// A hit then needs only Rust and the checksums in the existing package.
fn checksum(key: &str, manifest: &[u8]) -> String {
    format!(
        "{:x}",
        Sha256::new()
            .chain_update(key)
            .chain_update(manifest)
            .finalize()
    )
}

#[derive(Deserialize)]
struct Manifest {
    files: BTreeMap<String, Member>,
    runtime: Runtime,
}

#[derive(Deserialize)]
struct Runtime {
    sha256: String,
}

#[derive(Deserialize, serde::Serialize, PartialEq)]
struct Member {
    bytes: u64,
    sha256: String,
}

fn verify(l1: &Path, group: &Path, key: &str, runtime: &str) -> io::Result<GroupValidity> {
    verify_tree(l1, group, key, |manifest| {
        let parsed: Manifest = serde_json::from_slice(manifest)?;
        if parsed.runtime.sha256 != runtime {
            return Err(io::Error::other("AOT runtime digest mismatch"));
        }
        Ok(parsed.files)
    })
}

fn verify_tree(
    l1: &Path,
    group: &Path,
    key: &str,
    expected: impl FnOnce(&[u8]) -> io::Result<BTreeMap<String, Member>>,
) -> io::Result<GroupValidity> {
    inspect_tree(l1, group, key, expected, |_, file, bytes| {
        Ok(Member {
            bytes,
            sha256: digest(file)?,
        })
    })
}

// The linker can snapshot the exact regular files opened by walk_tree. The
// measured snapshot must match the complete receipt before it may be used.
fn inspect_tree(
    l1: &Path,
    group: &Path,
    key: &str,
    expected: impl FnOnce(&[u8]) -> io::Result<BTreeMap<String, Member>>,
    mut measure: impl FnMut(&str, &File, u64) -> io::Result<Member>,
) -> io::Result<GroupValidity> {
    use GroupValidity::{Damaged, Valid};
    // Trust only the host-provided L1. Reopen each component relative to
    // its parent even when called independently of publication by pin_launch.
    let mut dir = File::open(l1)?;
    for name in group.strip_prefix(l1).map_err(io::Error::other)? {
        dir = open_member(&dir, Path::new(name), OFlags::DIRECTORY)?;
    }
    let mut manifest = Vec::new();
    let mut receipt = Vec::new();
    let mut files = BTreeMap::new();
    let mut damaged = false;
    let mut empty_dir = false;
    walk_tree(
        &dir,
        Path::new(""),
        0,
        &mut |path, mut file, meta| {
            match path.to_str() {
                Some("package/manifest.json") => {
                    file.read_to_end(&mut manifest)?;
                }
                Some("manifest.sha256") => {
                    file.take(65).read_to_end(&mut receipt)?;
                }
                Some(name) if name.starts_with("package/") => {
                    let member = &name["package/".len()..];
                    files.insert(member.to_owned(), measure(member, file, meta.len())?);
                }
                _ => damaged = true,
            }
            Ok(())
        },
        &mut |_, empty| {
            empty_dir |= empty;
            Ok(())
        },
    )?;
    // Exact file equality plus no empty subtrees implies every directory
    // is a strict ancestor of a listed member or the package manifest.
    if damaged || empty_dir || manifest.is_empty() || receipt != checksum(key, &manifest).as_bytes()
    {
        return Ok(Damaged);
    }
    Ok(if files == expected(&manifest)? {
        Valid
    } else {
        Damaged
    })
}

#[cfg(test)]
mod tests;
