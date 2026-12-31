//! Local publication of immutable AOT objects and linked groups.

use crate::aot_lock::{local_directory, resolve_miss, CompileKind};
use crate::aot_pin::{with_gc_exclusion, Candidate};
use rustix::fs::{
    openat, openat2, renameat_with, statat, unlinkat, AtFlags, Dir, FileType, Mode, OFlags,
    RenameFlags, ResolveFlags,
};
use std::ffi::OsStr;
use std::fs::{File, Permissions};
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

#[derive(Debug, PartialEq, Eq)]
pub enum GroupValidity {
    Valid,
    /// Confirmed content damage only. Return Err for inconclusive checks,
    /// including verifier failures and system errors.
    Damaged,
}

/// Resolve a preliminary group miss under the per-key lock. The existing L1
/// root is host-owned and trusted. The compiler must finish all writes and
/// leave only the runtime package tree in the supplied private directory
/// (directories and private regular files, no build scratch or redirects).
/// The read-only verifier must check the complete group, including source
/// checks and Stage B metadata, both on a hit and before publication.
/// Empty or confirmed damaged groups are quarantined only if unpinned.
/// Never call this inside with_gc_exclusion (compile lock precedes pins).
///
/// A sync error after rename can leave a complete group visible. A retry
/// revalidates it and syncs the destination hierarchy before returning.
pub fn resolve_group<E: From<io::Error>>(
    l1: &Path,
    key: &str,
    compile: impl FnOnce(&Path) -> Result<(), E>,
    verify: impl Fn(&Path) -> Result<GroupValidity, E>,
) -> Result<PathBuf, E> {
    resolve_tree(l1, Candidate::Group(key), compile, verify)
}

/// Object entries use the identity lock and entry pins. Share staging,
/// no-replace publication and quarantine with linked groups.
pub(crate) fn resolve_tree<E: From<io::Error>>(
    l1: &Path,
    candidate: Candidate<'_>,
    compile: impl FnOnce(&Path) -> Result<(), E>,
    verify: impl Fn(&Path) -> Result<GroupValidity, E>,
) -> Result<PathBuf, E> {
    let (key, kind) = match candidate {
        Candidate::Group(key) => (key, CompileKind::Group),
        Candidate::Entry(key) => (key, CompileKind::Identity),
    };
    let namespace = kind.namespace();
    // resolve_miss validates key before either callback slices it.
    let destination = || l1.join(namespace).join(&key[..2]).join(key);
    let damaged_group = |shard: &File| -> Result<Option<File>, E> {
        let path = destination();
        let (dir, empty) = sync_group(&path, shard, false)?;
        if empty || verify(&path)? == GroupValidity::Damaged {
            return Ok(Some(dir));
        }
        sync_destination(l1, namespace, shard)?;
        Ok(None)
    };
    resolve_miss(
        l1,
        kind,
        key,
        || {
            let shard = local_directory(l1, &[namespace, &key[..2]])?;
            let path = destination();
            match statat(&shard, key, AtFlags::SYMLINK_NOFOLLOW) {
                Err(rustix::io::Errno::NOENT) => return Ok(None),
                Err(e) => return Err(member_error(&path, e).into()),
                Ok(_) => (),
            }
            if let Some(dir) = damaged_group(&shard)? {
                quarantine(l1, candidate, namespace, key, &shard, &path, &dir)?;
                return Ok(None);
            }
            Ok(Some(path))
        },
        || {
            let tmp = local_directory(l1, &[".tmp"])?;
            let shard = local_directory(l1, &[namespace, &key[..2]])?;
            let stage = tempfile::Builder::new()
                .prefix(&format!("{}-", std::process::id()))
                .rand_bytes(24)
                .permissions(Permissions::from_mode(0o700))
                .tempdir_in(l1.join(".tmp"))?
                .keep();
            // TempDir's recursive removal can cross a mount even if compile
            // fails or validation stops at an earlier malformed entry.
            let mut cleanup = StageCleanup {
                tmp: &tmp,
                path: Some(&stage),
            };
            compile(&stage)?;
            let (_, empty) = sync_group(&stage, &tmp, true)?;
            if empty || verify(&stage)? == GroupValidity::Damaged {
                return Err(io::Error::other(format!(
                    "empty or damaged staged AOT {namespace} path at {}",
                    stage.display()
                ))
                .into());
            }
            match renameat_with(
                &tmp,
                stage.file_name().unwrap(),
                &shard,
                key,
                RenameFlags::NOREPLACE,
            ) {
                Ok(()) => {
                    // Disarm cleanup before the old staging name can be reused.
                    cleanup.path = None;
                    sync_destination(l1, namespace, &shard)?;
                    tmp.sync_all()?;
                }
                Err(rustix::io::Errno::EXIST) => {
                    // A publisher outside this lock won. Trust only its own
                    // verified contents, never our verification of the loser.
                    if damaged_group(&shard)?.is_some() {
                        return Err(io::Error::other(format!(
                            "damaged AOT {namespace} path at {} after publication collision; retry resolution",
                            destination().display()
                        ))
                        .into());
                    }
                }
                Err(e) => return Err(io::Error::from(e).into()),
            }
            Ok(destination())
        },
    )
}

/// Keep compiler intermediates outside the publication tree. Apply the same
/// mount-confined cleanup on return or unwind. Abrupt process death leaves
/// an orphan for the age-based .tmp sweep.
pub(crate) fn with_scratch<T>(
    l1: &Path,
    build: impl FnOnce(&Path) -> io::Result<T>,
) -> io::Result<T> {
    let tmp = local_directory(l1, &[".tmp"])?;
    let scratch = tempfile::Builder::new()
        .prefix(&format!("{}-compiler-", std::process::id()))
        .rand_bytes(24)
        .permissions(Permissions::from_mode(0o700))
        .tempdir_in(l1.join(".tmp"))?
        .keep();
    let _cleanup = StageCleanup {
        tmp: &tmp,
        path: Some(&scratch),
    };
    build(&scratch)
}

const MAX_DEPTH: usize = 32;

struct StageCleanup<'a> {
    tmp: &'a File,
    path: Option<&'a Path>,
}

impl Drop for StageCleanup<'_> {
    fn drop(&mut self) {
        if let Some(path) = self.path {
            if let Err(error) = remove_stage_dir(self.tmp, path, 0) {
                tracing::warn!(path = %path.display(), %error, "could not remove AOT staging directory");
            }
        }
    }
}

pub(crate) fn remove_stage_dir(parent: &File, path: &Path, depth: usize) -> io::Result<()> {
    let dir = open_member(parent, path, OFlags::DIRECTORY)?;
    for entry in Dir::read_from(&dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if matches!(name.to_bytes(), b"." | b"..") {
            continue;
        }
        // Unlink leaves (including redirects) without opening their targets.
        // Clean the first rejected level too, but bound recursion on bad trees.
        match unlinkat(&dir, name, AtFlags::empty()) {
            Ok(()) => (),
            Err(rustix::io::Errno::ISDIR) if depth <= MAX_DEPTH => {
                let child = path.join(OsStr::from_bytes(name.to_bytes()));
                remove_stage_dir(&dir, &child, depth + 1)?;
            }
            Err(e) => return Err(e.into()),
        }
    }
    unlinkat(parent, path.file_name().unwrap(), AtFlags::REMOVEDIR)?;
    Ok(())
}

fn sync_destination(l1: &Path, namespace: &str, shard: &File) -> io::Result<()> {
    // A different key can have created either ancestor concurrently.
    shard.sync_all()?;
    local_directory(l1, &[namespace])?.sync_all()?;
    File::open(l1)?.sync_all()
}

fn quarantine(
    l1: &Path,
    candidate: Candidate<'_>,
    namespace: &str,
    key: &str,
    shard: &File,
    path: &Path,
    checked: &File,
) -> io::Result<()> {
    let tmp = local_directory(l1, &[".tmp"])?;
    let quarantine = tempfile::Builder::new()
        .prefix("damaged-")
        .rand_bytes(24)
        .permissions(Permissions::from_mode(0o700))
        .tempdir_in(l1.join(".tmp"))?;
    let target = File::open(quarantine.path())?;
    with_gc_exclusion(l1, |pins| {
        if pins.pinned(candidate) {
            return Err(io::Error::other(format!(
                "damaged AOT {namespace} path {} is pinned; retry after all users release it",
                path.display()
            )));
        }
        // Keep the inspected inode open through the move. GC may have run
        // between verification and the pin snapshot.
        let before = checked.metadata()?;
        let now = File::from(openat(
            shard,
            key,
            OFlags::DIRECTORY | OFlags::RDONLY | OFlags::NOFOLLOW | OFlags::CLOEXEC,
            Mode::empty(),
        )?)
        .metadata()?;
        if (now.dev(), now.ino()) != (before.dev(), before.ino()) {
            return Err(io::Error::other(format!(
                "AOT {namespace} path changed at {}",
                path.display()
            )));
        }
        renameat_with(shard, key, &target, key, RenameFlags::NOREPLACE)?;
        Ok(())
    })?;
    let _ = quarantine.keep();
    target.sync_all()?;
    tmp.sync_all()?;
    sync_destination(l1, namespace, shard)
}

fn sync_group(path: &Path, parent: &File, staging: bool) -> io::Result<(File, bool)> {
    let dir = open_member(parent, path, OFlags::DIRECTORY)?;
    let empty = walk_tree(
        &dir,
        path,
        0,
        &mut |path, file, meta| {
            if staging && meta.nlink() != 1 {
                return Err(io::Error::other(format!(
                    "expected a regular AOT cache file (private when staging) at {}",
                    path.display()
                )));
            }
            file.sync_all()
        },
        &mut |dir, _| dir.sync_all(),
    )?;
    Ok((dir, empty))
}

fn member_error(path: &Path, errno: rustix::io::Errno) -> io::Error {
    let error = io::Error::from(errno);
    if errno == rustix::io::Errno::XDEV {
        // Preserve the raw mount-boundary error for callers.
        return error;
    }
    io::Error::new(error.kind(), format!("{}: {error}", path.display()))
}

// Each path comes from the group key, tempfile or one directory entry. Resolve
// just its basename against the inspected parent. NO_XDEV also rejects bind
// mounts and works on OverlayFS where a regular file can report a different dev.
pub(crate) fn open_member(parent: &File, path: &Path, flags: OFlags) -> io::Result<File> {
    Ok(openat2(
        parent,
        path.file_name().unwrap(),
        OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | flags,
        Mode::empty(),
        ResolveFlags::NO_XDEV,
    )
    .map_err(|e| member_error(path, e))?
    .into())
}

// Count only regular files as payload. An empty directory skeleton after
// damage is equivalent to an empty group, even several levels down.
pub(crate) fn walk_tree(
    dir: &File,
    path: &Path,
    depth: usize,
    visit_file: &mut impl FnMut(&Path, &File, &std::fs::Metadata) -> io::Result<()>,
    visit_dir: &mut impl FnMut(&File, bool) -> io::Result<()>,
) -> io::Result<bool> {
    // Bound recursion and live directory descriptors for malformed trees.
    if depth > MAX_DEPTH {
        return Err(io::Error::other(format!(
            "AOT package nested too deeply at {}",
            path.display()
        )));
    }
    let mut empty = true;
    for entry in Dir::read_from(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        if matches!(name.to_bytes(), b"." | b"..") {
            continue;
        }
        let path = path.join(OsStr::from_bytes(name.to_bytes()));
        // Reject devices and FIFOs before opening them, even on hits.
        let stat =
            statat(dir, name, AtFlags::SYMLINK_NOFOLLOW).map_err(|e| member_error(&path, e))?;
        match FileType::from_raw_mode(stat.st_mode) {
            FileType::Directory => {
                let child = open_member(dir, &path, OFlags::DIRECTORY)?;
                empty &= walk_tree(&child, &path, depth + 1, visit_file, visit_dir)?;
            }
            FileType::RegularFile => {
                let file = open_member(dir, &path, OFlags::NONBLOCK)?;
                let meta = file.metadata()?;
                if !meta.is_file() {
                    return Err(io::Error::other(format!(
                        "expected a regular AOT cache file (private when staging) at {}",
                        path.display()
                    )));
                }
                visit_file(&path, &file, &meta)?;
                empty = false;
            }
            _ => {
                return Err(io::Error::other(format!(
                    "unexpected AOT cache entry at {}",
                    path.display()
                )))
            }
        }
    }
    visit_dir(dir, empty)?;
    Ok(empty)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_open_identifies_the_member() -> io::Result<()> {
        let root = tempfile::tempdir()?;
        let missing = root.path().join("missing");
        let error = sync_group(&missing, &File::open(root.path())?, false).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::NotFound);
        assert!(error.to_string().contains(&missing.display().to_string()));
        Ok(())
    }

    #[test]
    fn scratch_is_private_and_cleanup_never_follows_redirects() -> io::Result<()> {
        use std::os::unix::fs::symlink;

        let root = tempfile::tempdir()?;
        let sentinel = root.path().join("keep");
        std::fs::write(&sentinel, b"untouched")?;
        for fail in [false, true] {
            let result = with_scratch(root.path(), |scratch| {
                assert_eq!(scratch.metadata()?.mode() & 0o777, 0o700);
                std::fs::create_dir(scratch.join("build"))?;
                symlink(root.path(), scratch.join("build/link"))?;
                symlink("/proc", scratch.join("proc"))?;
                if fail {
                    return Err(io::Error::other("compile failed"));
                }
                Ok(())
            });
            assert_eq!(result.is_err(), fail);
            assert_eq!(std::fs::read(&sentinel)?, b"untouched");
            assert_eq!(std::fs::read_dir(root.path().join(".tmp"))?.count(), 0);
        }
        Ok(())
    }

    #[test]
    fn reject_foreign_mount_before_descending() -> io::Result<()> {
        // Exercise the actual mount boundary without needing mount privileges.
        let root = File::open("/")?;
        let procfs = Path::new("/proc");
        if root.metadata()?.dev() != procfs.metadata()?.dev() {
            let error = sync_group(procfs, &root, false).unwrap_err();
            assert_eq!(error.raw_os_error(), Some(libc::EXDEV));
        }
        Ok(())
    }
}
