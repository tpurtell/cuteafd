use cuteafd_core::aot_pin::pin_launch;
use cuteafd_core::aot_publish::{resolve_group, GroupValidity};
use std::fs;
use std::io;
use std::os::unix::fs::{symlink, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Barrier,
};

const KEY: &str = "abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789";

fn group(root: &Path) -> PathBuf {
    root.join("groups/ab").join(KEY)
}

fn write_pair(stage: &Path) -> io::Result<()> {
    fs::write(stage.join("library.so"), b"complete")?;
    fs::write(stage.join("manifest.json"), b"{}")
}

fn verify_pair(path: &Path) -> io::Result<GroupValidity> {
    assert_eq!(fs::read(path.join("library.so"))?, b"complete");
    assert_eq!(fs::read(path.join("manifest.json"))?, b"{}");
    Ok(GroupValidity::Valid)
}

#[test]
fn concurrent_misses_publish_once_and_recheck_under_lock() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let start = Barrier::new(2);
    let compiles = AtomicUsize::new(0);
    let checks = AtomicUsize::new(0);
    let resolve = || {
        start.wait();
        resolve_group(
            l1,
            KEY,
            |stage| {
                compiles.fetch_add(1, Ordering::Relaxed);
                assert_eq!(stage.parent().unwrap(), l1.join(".tmp"));
                assert_eq!(stage.metadata()?.mode() & 0o777, 0o700);
                assert_eq!(stage.metadata()?.dev(), l1.metadata()?.dev());
                write_pair(stage)
            },
            |path| {
                checks.fetch_add(1, Ordering::Relaxed);
                assert_eq!(group(l1).try_exists()?, path == group(l1));
                verify_pair(path)
            },
        )
    };
    std::thread::scope(|scope| -> io::Result<()> {
        let first = scope.spawn(&resolve);
        assert_eq!(resolve()?, group(l1));
        assert_eq!(first.join().unwrap()?, group(l1));
        Ok(())
    })?;
    assert_eq!(compiles.into_inner(), 1);
    assert_eq!(checks.into_inner(), 2);
    verify_pair(&group(l1)).map(drop)
}

#[test]
fn failure_cleans_staging_and_allows_retry() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    fn fail<T>(_: &Path) -> io::Result<T> {
        Err(io::Error::other("rejected"))
    }
    assert!(resolve_group(l1, KEY, fail, verify_pair).is_err());
    assert!(resolve_group(l1, KEY, write_pair, fail).is_err());
    assert!(!group(l1).try_exists()?);
    assert!(fs::read_dir(l1.join(".tmp"))?.next().is_none());
    resolve_group(l1, KEY, write_pair, verify_pair)?;
    assert!(resolve_group(l1, KEY, |_| panic!("invalid hit must fail closed"), fail).is_err());
    verify_pair(&group(l1)).map(drop)
}

#[test]
fn collision_never_replaces_even_an_empty_directory() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let result = resolve_group(
        l1,
        KEY,
        |stage| {
            write_pair(stage)?;
            fs::create_dir(group(l1))
        },
        verify_pair,
    );
    assert!(result.is_err());
    assert!(fs::read_dir(group(l1))?.next().is_none());
    assert!(fs::read_dir(l1.join(".tmp"))?.next().is_none());
    Ok(())
}

#[test]
fn collision_validates_the_other_publishers_files() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let result = resolve_group(
        l1,
        KEY,
        |stage| {
            write_pair(stage)?;
            fs::create_dir(group(l1))?;
            fs::write(group(l1).join("library.so"), b"other")
        },
        |path| {
            if path == group(l1) {
                return Err(io::Error::other("unexpected library"));
            }
            verify_pair(path)
        },
    );
    assert_eq!(result.unwrap_err().to_string(), "unexpected library");
    assert_eq!(fs::read(group(l1).join("library.so"))?, b"other");
    Ok(())
}

#[test]
fn rejects_redirects_and_invalid_keys_before_publication() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    assert!(resolve_group(l1, ".", write_pair, verify_pair).is_err());
    assert!(resolve_group(
        l1,
        KEY,
        |stage| symlink(l1, stage.join("link")),
        |_| panic!()
    )
    .is_err());
    assert!(!group(l1).try_exists()?);
    fs::remove_dir(l1.join(".tmp"))?;
    symlink(l1, l1.join(".tmp"))?;
    assert!(resolve_group(l1, KEY, |_| panic!(), verify_pair).is_err());
    assert!(!group(l1).try_exists()?);
    Ok(())
}

#[test]
fn pinned_damage_waits_then_quarantines_before_compiling() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let path = resolve_group(l1, KEY, write_pair, verify_pair)?;
    let pin = pin_launch(l1, "live", &[KEY], &[], || verify_pair(&path).map(drop))?;
    fs::remove_file(path.join("manifest.json"))?;
    let verify = |dir: &Path| {
        if !dir.join("manifest.json").try_exists()? {
            return Ok(GroupValidity::Damaged);
        }
        verify_pair(dir)
    };
    let err = resolve_group(l1, KEY, |_| panic!(), verify).unwrap_err();
    assert!(err.to_string().contains(&path.display().to_string()));
    assert!(err.to_string().contains("pinned"));
    let original = path.metadata()?.ino();
    assert!(fs::read_dir(l1.join(".tmp"))?.next().is_none());
    drop(pin);
    resolve_group(
        l1,
        KEY,
        |stage| {
            fs::File::open(l1.join("pins"))?
                .try_lock()
                .map_err(io::Error::from)?;
            assert!(!path.try_exists()?);
            write_pair(stage)
        },
        verify,
    )?;
    let old = fs::read_dir(l1.join(".tmp"))?
        .next()
        .unwrap()?
        .path()
        .join(KEY);
    assert_eq!(old.metadata()?.ino(), original);
    assert_eq!(fs::read(old.join("library.so"))?, b"complete");
    verify_pair(&path).map(drop)
}

#[test]
fn empty_group_recovery_survives_failed_recompile() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    fs::create_dir_all(group(l1))?;
    let err = resolve_group(
        l1,
        KEY,
        |_| Err(io::Error::other("compile failed")),
        verify_pair,
    )
    .unwrap_err();
    assert_eq!(err.to_string(), "compile failed");
    assert!(!group(l1).try_exists()?);
    resolve_group(l1, KEY, write_pair, verify_pair)?;
    Ok(())
}

#[test]
fn hardlinks_allowed_only_on_hits_and_transient_errors_preserve_group() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let backup = l1.join("backup");
    fs::write(&backup, b"complete")?;
    let err = resolve_group(
        l1,
        KEY,
        |stage| fs::hard_link(&backup, stage.join("library.so")),
        |_| panic!(),
    )
    .unwrap_err();
    assert!(err.to_string().contains("library.so"));
    let path = resolve_group(l1, KEY, write_pair, verify_pair)?;
    fs::hard_link(path.join("library.so"), l1.join("copy"))?;
    let original = path.metadata()?.ino();
    let err = resolve_group::<io::Error>(
        l1,
        KEY,
        |_| panic!(),
        |_| Err(io::ErrorKind::Interrupted.into()),
    )
    .unwrap_err();
    assert_eq!(err.kind(), io::ErrorKind::Interrupted);
    assert_eq!(path.metadata()?.ino(), original);
    resolve_group(l1, KEY, |_| panic!(), verify_pair)?;
    assert!(fs::read_dir(l1.join(".tmp"))?.next().is_none());
    Ok(())
}

#[test]
fn replacement_during_verification_is_never_quarantined() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let path = resolve_group(l1, KEY, write_pair, verify_pair)?;
    let result = resolve_group::<io::Error>(
        l1,
        KEY,
        |_| panic!(),
        |dir| {
            fs::rename(dir, l1.join("old"))?;
            fs::create_dir(dir)?;
            write_pair(dir)?;
            Ok(GroupValidity::Damaged)
        },
    );
    assert!(result.is_err());
    assert!(fs::read_dir(l1.join(".tmp"))?.next().is_none());
    verify_pair(&path).map(drop)
}

// Runtime outputs of cuteafd_aot_compile.py under package/. The publisher
// treats contents as opaque and defers Stage B equivalence to the verifier.
const EXL3: &[&str] = &[
    "manifest.json",
    "rtx-tp1/m1/libcuteafd_exl3.so",
    "rtx-tp1/m1/v41_exl3.json",
    "rtx-tp1/m1/trellis_lut.bin",
];
const FP8: &[&str] = &["manifest.json", "tp2/libcuteafd_fp8moe.so"];

fn write_package(stage: &Path, files: &[&str]) -> io::Result<()> {
    for name in files {
        let path = stage.join(name);
        fs::create_dir_all(path.parent().unwrap())?;
        fs::write(path, name.as_bytes())?;
    }
    Ok(())
}

#[test]
fn nested_packages_publish_hit_and_recover_under_pins() -> io::Result<()> {
    for files in [EXL3, FP8] {
        let root = tempfile::tempdir()?;
        let l1 = root.path();
        let compile = |stage: &Path| write_package(stage, files);
        let verify = |dir: &Path| {
            for name in files {
                match fs::read(dir.join(name)) {
                    Ok(data) if data == name.as_bytes() => (),
                    Ok(_) => return Ok(GroupValidity::Damaged),
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {
                        return Ok(GroupValidity::Damaged)
                    }
                    Err(e) => return Err(e),
                }
            }
            Ok(GroupValidity::Valid)
        };
        let path = resolve_group(l1, KEY, compile, verify)?;
        fs::hard_link(path.join(files[1]), l1.join("copy"))?;
        assert_eq!(resolve_group(l1, KEY, |_| panic!(), verify)?, path);
        let pin = pin_launch(l1, "live", &[KEY], &[], || verify(&path).map(drop))?;
        fs::remove_file(path.join(files[1]))?;
        let err = resolve_group(l1, KEY, |_| panic!(), verify).unwrap_err();
        assert!(err.to_string().contains("pinned"));
        drop(pin);
        resolve_group(l1, KEY, compile, verify)?;
        assert_eq!(verify(&path)?, GroupValidity::Valid);
        let old = fs::read_dir(l1.join(".tmp"))?
            .next()
            .unwrap()?
            .path()
            .join(KEY);
        assert!(old.join(files[1]).parent().unwrap().is_dir());
        assert!(!old.join(files[1]).try_exists()?);
    }
    Ok(())
}

#[test]
fn directory_skeleton_has_no_payload() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let skeleton = |dir: &Path| fs::create_dir_all(dir.join("rtx-tp1/m1"));
    assert!(resolve_group(l1, KEY, skeleton, |_| panic!()).is_err());
    skeleton(&group(l1))?;
    resolve_group(l1, KEY, write_pair, verify_pair)?;
    Ok(())
}

#[test]
fn invalid_nested_entries_never_reach_verification() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let backup = l1.join("backup");
    fs::write(&backup, b"original")?;
    for kind in ["symlink", "fifo", "hardlink"] {
        let invalid = |dir: &Path| {
            write_package(dir, FP8)?;
            let path = dir.join("tp2/invalid");
            match kind {
                "symlink" => symlink(l1, path),
                "fifo" => rustix::fs::mkfifoat(
                    rustix::fs::CWD,
                    path,
                    rustix::fs::Mode::RUSR | rustix::fs::Mode::WUSR,
                )
                .map_err(io::Error::from),
                _ => fs::hard_link(&backup, path),
            }
        };
        let err = resolve_group(l1, KEY, invalid, |_| panic!()).unwrap_err();
        assert!(err.to_string().contains("tp2/invalid"));
        assert!(fs::read_dir(l1.join(".tmp"))?.next().is_none());
        assert!(!group(l1).try_exists()?);
        if kind != "hardlink" {
            invalid(&group(l1))?;
            assert!(resolve_group::<io::Error>(l1, KEY, |_| panic!(), |_| panic!()).is_err());
            assert!(group(l1).is_dir());
            fs::remove_dir_all(group(l1))?;
        }
    }
    assert_eq!(fs::read(backup)?, b"original");
    Ok(())
}

#[test]
fn compile_failure_cleans_partial_tree_without_following_redirects() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let outside = tempfile::tempdir()?;
    write_pair(outside.path())?;
    let error = resolve_group(
        l1,
        KEY,
        |stage| {
            write_package(stage, FP8)?;
            symlink(outside.path(), stage.join("tp2/redirect"))?;
            Err(io::Error::other("compiler failed"))
        },
        |_| panic!(),
    )
    .unwrap_err();
    assert_eq!(error.to_string(), "compiler failed");
    verify_pair(outside.path())?;
    assert!(fs::read_dir(l1.join(".tmp"))?.next().is_none());
    Ok(())
}

#[test]
fn package_depth_limit_rejects_and_cleans_first_excess_level() -> io::Result<()> {
    let root = tempfile::tempdir()?;
    let l1 = root.path();
    let nested = PathBuf::from("d/".repeat(32));
    let write = |dir: PathBuf| {
        fs::create_dir_all(&dir)?;
        write_pair(&dir)
    };
    let error = resolve_group(
        l1,
        KEY,
        |stage| write(stage.join(&nested).join("excess")),
        |_| panic!(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("nested too deeply"));
    assert!(error.to_string().ends_with("/excess"));
    assert!(fs::read_dir(l1.join(".tmp"))?.next().is_none());
    resolve_group(
        l1,
        KEY,
        |stage| write(stage.join(&nested)),
        |path| verify_pair(&path.join(&nested)),
    )?;
    verify_pair(&group(l1).join(nested)).map(drop)
}
