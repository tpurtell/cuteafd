//! Resolve one local expert package before service startup. The caller owns
//! demand discovery, source checks, host/slot leases and launch pinning.
use crate::aot_lock::validate_key;
use crate::aot_publish::{resolve_group, with_scratch, GroupValidity};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

pub struct PackageRequest<'a> {
    /// Current checked program entry keys, link kit, architecture and
    /// toolchain, hashed by the caller. Never a launch ID or a cache path.
    pub group_key: &'a str,
    pub family: &'a str,
    pub role: &'a str,
    pub metadata: &'a [u8],
    pub runtime: &'a Path,
    pub tools: &'a Path,
    pub build_args: &'a [String],
}

impl PackageRequest<'_> {
    /// Return the package directory. A different admission snapshot must
    /// never cause quarantine of an otherwise valid group.
    pub fn resolve(&self, l1: &Path) -> io::Result<PathBuf> {
        validate_key(self.group_key)?;
        let verifier = match self.family {
            "exl3" => "package_exl3_aot.py",
            "fp8" => "package_fp8_moe_aot.py",
            _ => return Err(io::Error::other("expected exl3 or fp8")),
        };
        if !matches!(self.role, "spark" | "coordinator") {
            return Err(io::Error::other("expected spark or coordinator"));
        }
        let runtime = digest(self.runtime)?;
        let mut hash = Sha256::new();
        hash.update(b"cuteafd expert package\0");
        hash.update(self.group_key);
        hash.update(&runtime);
        hash.update(Sha256::digest(self.metadata));
        hash.update(serde_json::to_vec(&(
            self.family,
            self.role,
            self.build_args,
        ))?);
        let key = format!("{:x}", hash.finalize());
        let group = resolve_group(
            l1,
            &key,
            |stage| {
                if std::env::var_os("CUTEAFD_AOT_OFFLINE").as_deref() == Some("1".as_ref()) {
                    return Err(io::Error::other(format!("offline AOT package miss {key}")));
                }
                with_scratch(l1, |scratch| {
                    let prediction = scratch.join("metadata.json");
                    fs::write(&prediction, self.metadata)?;
                    let mut permissions = prediction.metadata()?.permissions();
                    permissions.set_readonly(true);
                    fs::set_permissions(&prediction, permissions)?;
                    let work = scratch.join("compile");
                    run(Command::new("python3")
                        .arg(self.tools.join("cuteafd_aot_compile.py"))
                        .arg(self.family)
                        .args(["--role", self.role, "--verify-metadata"])
                        .arg(&prediction)
                        .arg("--stage-dir")
                        .arg(&work)
                        .args(self.build_args)
                        .arg("--runtime")
                        .arg(self.runtime))?;
                    let package = stage.join("package");
                    fs::rename(work.join("package"), &package)?;
                    let manifest = fs::read(package.join("manifest.json"))?;
                    // Verify the actual installed bytes, including copies and
                    // shared destinations, before binding them to this key.
                    run(Command::new("python3")
                        .arg("-S")
                        .arg(self.tools.join(verifier))
                        .args(["verify", "--role", self.role, "--package"])
                        .arg(&package)
                        .arg("--verify-metadata")
                        .arg(&prediction))?;
                    if fs::read(prediction)? != self.metadata {
                        return Err(io::Error::other(
                            "admission snapshot changed during compilation",
                        ));
                    }
                    fs::write(stage.join("manifest.sha256"), checksum(&key, &manifest))
                })
            },
            |path| verify(path, &key, &runtime),
        )?;
        Ok(group.join("package"))
    }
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

fn digest(path: &Path) -> io::Result<String> {
    let mut hash = Sha256::new();
    io::copy(&mut File::open(path)?, &mut hash)?;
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

#[derive(Deserialize)]
struct Member {
    bytes: u64,
    sha256: String,
}

fn verify(group: &Path, key: &str, runtime: &str) -> io::Result<GroupValidity> {
    use GroupValidity::{Damaged, Valid};
    let mut members = Vec::new();
    let mut dirs = vec![group.to_owned()];
    // Walk only actual entries. Never open a filename supplied by JSON.
    // An absent member is conclusive, a failed listing/read is not.
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let kind = entry.file_type()?;
            if kind.is_dir() {
                dirs.push(entry.path());
            } else if kind.is_file() {
                members.push(entry.path());
            } else {
                return Err(io::Error::other("unexpected AOT package entry"));
            }
        }
    }
    let package = group.join("package");
    let manifest = package.join("manifest.json");
    let receipt = group.join("manifest.sha256");
    if !members.contains(&manifest) || !members.contains(&receipt) {
        return Ok(Damaged);
    }
    let bytes = fs::read(&manifest)?;
    if fs::read(&receipt)? != checksum(key, &bytes).as_bytes() {
        return Ok(Damaged);
    }
    let parsed: Manifest = serde_json::from_slice(&bytes)?;
    if parsed.runtime.sha256 != runtime {
        return Err(io::Error::other("AOT runtime digest mismatch"));
    }
    if members.len() != parsed.files.len() + 2 {
        return Ok(Damaged);
    }
    for path in members {
        if path == manifest || path == receipt {
            continue;
        }
        let Some(spec) = path
            .strip_prefix(&package)
            .ok()
            .and_then(Path::to_str)
            .and_then(|name| parsed.files.get(name))
        else {
            return Ok(Damaged);
        };
        if path.metadata()?.len() != spec.bytes || digest(&path)? != spec.sha256 {
            return Ok(Damaged);
        }
    }
    Ok(Valid)
}
