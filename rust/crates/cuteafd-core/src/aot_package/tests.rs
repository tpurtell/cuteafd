use super::*;
use crate::aot_pin::{pin_launch, with_gc_exclusion, Candidate};
use std::os::unix::fs::symlink;
use std::time::UNIX_EPOCH;

fn request(l1: &Path) -> PackageRequest<'_> {
    PackageRequest {
        source_key: "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789",
        family: "fp8",
        role: "spark",
        metadata: br#"{"manifest":{"role":"spark","sms":48},"programs":{}}"#,
        runtime: Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")),
        python: Path::new("/nonexistent/python"),
        tools: l1,
        build_args: &[],
    }
}

#[test]
fn semantic_identity_ignores_linker_locations_and_json_format() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let mut req = request(root.path());
    let a = [
        "--geometry",
        "glm",
        "--cuda-driver=/a/cuda.so",
        "--cuda-include",
        "/a/i",
        "--cxx",
        "gcc",
        "--cuda-libdir=/a/lib",
    ]
    .map(String::from);
    let b = [
        "--cxx=/b/c++",
        "--cuda-libdir",
        "/b/lib",
        "--cuda-include=/b/i",
        "--cuda-driver",
        "/b/cuda.so",
        "--geometry",
        "glm",
    ]
    .map(String::from);
    req.build_args = &a;
    let id = req.identity()?;
    req.metadata = br#"{ "programs": {}, "manifest": {"sms":48,"role":"spark"} }"#;
    req.build_args = &b;
    assert_eq!(id, req.identity()?);
    let source = req.source_key;
    req.source_key = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
    assert_ne!(id, req.identity()?);
    req.source_key = source;
    let runtime = req.runtime;
    req.runtime = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"));
    assert_ne!(id.0, req.identity()?.0);
    req.runtime = runtime;
    req.role = "coordinator";
    assert_ne!(id, req.identity()?);
    req.role = "spark";
    req.family = "exl3";
    assert_ne!(id, req.identity()?);
    req.family = "fp8";
    req.build_args = &[];
    assert_ne!(id, req.identity()?);
    req.build_args = &a;
    req.metadata = br#"{"manifest":{"role":"spark","sms":49},"programs":{}}"#;
    assert_ne!(id, req.identity()?);
    for bad in ["[1]", "{", "null"] {
        req.metadata = bad.as_bytes();
        assert_eq!(
            req.resolve_local(root.path(), true).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }
    for option in [
        "--role",
        "--stage-dir",
        "--verify-meta",
        "--output",
        "--build-dir",
        "--metadata-only",
        "--compare-package",
        "--runtime=x",
        "--run",
        "--cuda-i",
        "--cxx",
    ] {
        let args = [option.to_string()];
        let bad = PackageRequest {
            build_args: &args,
            ..request(root.path())
        };
        assert_eq!(
            bad.resolve_local(root.path(), true).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }
    assert_eq!(fs::read_dir(root.path())?.count(), 0);
    Ok(())
}

#[test]
fn offline_miss_and_failed_compiler_leave_no_stage() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let req = request(root.path());
    assert!(req
        .resolve_local(root.path(), true)
        .unwrap_err()
        .to_string()
        .contains("offline AOT package miss"));
    assert_eq!(
        req.resolve_local(root.path(), false).unwrap_err().kind(),
        io::ErrorKind::NotFound
    );
    assert_eq!(fs::read_dir(root.path().join(".tmp"))?.count(), 0);
    Ok(())
}

// Exercise the storage contract directly on disk. Real compiled packages
// are exercised in python/tests/test_local_aot_package.py.
fn publish(l1: &Path, req: &PackageRequest<'_>) -> io::Result<ResolvedPackage> {
    let (key, runtime) = req.identity()?;
    resolve_group(
        l1,
        &key,
        |stage| {
            let payload = stage.join("package/tp2/library");
            fs::create_dir_all(payload.parent().unwrap())?;
            let size = fs::copy(req.runtime, &payload)?;
            let bytes = serde_json::to_vec(&serde_json::json!({
                "runtime": {"sha256": runtime},
                "files": {"tp2/library": {"bytes": size, "sha256": runtime}}
            }))?;
            fs::write(stage.join("package/manifest.json"), &bytes)?;
            fs::write(stage.join("manifest.sha256"), checksum(&key, &bytes))
        },
        |path| verify(l1, path, &key, &runtime),
    )?;
    req.resolve(l1)
}

#[test]
fn derived_pin_protects_from_eviction_and_damage_quarantine() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let req = request(l1);
    let resolved = publish(l1, &req)?;
    let key = resolved.group_key();
    assert_ne!(key, req.source_key);
    assert_eq!(
        resolved.package(),
        l1.join("groups").join(&key[..2]).join(key).join("package")
    );
    let pin = pin_launch(l1, "test", &[key], &[], || resolved.revalidate())?;
    let check_gc = |expected| {
        with_gc_exclusion(l1, |gc| {
            assert_eq!(gc.may_evict(Candidate::Group(key), UNIX_EPOCH), expected);
            Ok(())
        })
    };
    check_gc(false)?;
    fs::create_dir(resolved.package().join("exl3-bogus"))?;
    assert_eq!(
        resolved.revalidate().unwrap_err().kind(),
        io::ErrorKind::InvalidData
    );
    assert!(req
        .resolve_local(l1, true)
        .unwrap_err()
        .to_string()
        .contains("is pinned"));
    assert!(resolved.package().exists());
    drop(pin);
    check_gc(true)?;
    assert!(req
        .resolve_local(l1, true)
        .unwrap_err()
        .to_string()
        .contains("offline AOT package miss"));
    assert!(!resolved.package().exists());
    assert!(pin_launch(l1, "retry", &[key], &[], || resolved.revalidate()).is_err());
    Ok(())
}

#[test]
fn revalidation_classifies_damage_and_refuses_redirects() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let req = request(l1);
    let resolved = publish(l1, &req)?;
    let package = resolved.package();
    let group = package.parent().unwrap();
    let key = resolved.group_key();
    let runtime = &resolved.runtime_digest;
    let check = || verify(l1, group, key, runtime);
    assert!(verify(l1, group, key, "different").is_err());
    for path in [
        package.join("tp2/library"),
        package.join("manifest.json"),
        group.join("manifest.sha256"),
    ] {
        let original = fs::read(&path)?;
        fs::remove_file(&path)?;
        assert_eq!(check()?, GroupValidity::Damaged);
        symlink(req.runtime, &path)?;
        assert!(check().is_err());
        fs::remove_file(&path)?;
        let mut wrong = original.clone();
        wrong[0] ^= 1;
        fs::write(&path, wrong)?;
        assert_eq!(check()?, GroupValidity::Damaged);
        fs::write(&path, b"x")?;
        assert_eq!(check()?, GroupValidity::Damaged);
        fs::write(&path, original)?;
        resolved.revalidate()?;
    }
    for extra in [group.join("build"), package.join("tp2/extra")] {
        fs::write(&extra, b"stray")?;
        assert_eq!(check()?, GroupValidity::Damaged);
        fs::remove_file(extra)?;
    }
    let moved = l1.join("moved");
    fs::rename(group, &moved)?;
    symlink(&moved, group)?;
    assert!(resolved.revalidate().is_err());
    fs::remove_file(group)?;
    fs::rename(moved, group)?;
    let deep = package.join("d/".repeat(34));
    fs::create_dir_all(&deep)?;
    assert!(check().is_err());
    fs::remove_dir_all(package.join("d"))?;
    fs::write(package.join("manifest.json"), b"{")?;
    fs::write(group.join("manifest.sha256"), checksum(key, b"{"))?;
    assert!(check().is_err());
    assert!(req.resolve_local(l1, true).is_err());
    assert!(package.exists());
    Ok(())
}
