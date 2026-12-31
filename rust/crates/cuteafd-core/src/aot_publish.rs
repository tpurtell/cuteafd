//! Local publication of immutable linked AOT groups (DSOs and slice manifest).

use crate::aot_lock::{local_directory, resolve_miss, CompileKind};
use crate::aot_pin::with_gc_exclusion;
use rustix::fs::{
    openat, openat2, renameat_with, statat, AtFlags, Dir, FileType, Mode, OFlags, RenameFlags,
    ResolveFlags,
};
use std::ffi::OsStr;
use std::fs::{self, File, Permissions};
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
    // resolve_miss validates key before either callback slices it.
    let destination = || l1.join("groups").join(&key[..2]).join(key);
    let damaged_group = |shard: &File| -> Result<Option<File>, E> {
        let path = destination();
        let (dir, empty) = sync_group(&path, shard, false)?;
        if empty || verify(&path)? == GroupValidity::Damaged {
            return Ok(Some(dir));
        }
        sync_destination(l1, shard)?;
        Ok(None)
    };
    resolve_miss(
        l1,
        CompileKind::Group,
        key,
        || {
            let shard = local_directory(l1, &["groups", &key[..2]])?;
            let path = destination();
            match fs::symlink_metadata(&path) {
                Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(e) => return Err(e.into()),
                Ok(_) => (),
            }
            if let Some(dir) = damaged_group(&shard)? {
                quarantine(l1, key, &shard, &path, &dir)?;
                return Ok(None);
            }
            Ok(Some(path))
        },
        || {
            let tmp = local_directory(l1, &[".tmp"])?;
            let shard = local_directory(l1, &["groups", &key[..2]])?;
            let mut stage = tempfile::Builder::new()
                .prefix(&format!("{}-", std::process::id()))
                .rand_bytes(24)
                .permissions(Permissions::from_mode(0o700))
                .tempdir_in(l1.join(".tmp"))?;
            compile(stage.path())?;
            let (_, empty) = sync_group(stage.path(), &tmp, true).inspect_err(|error| {
                if error.raw_os_error() == Some(libc::EXDEV) {
                    // Recursive cleanup must not descend into a foreign mount.
                    stage.disable_cleanup(true);
                }
            })?;
            if empty || verify(stage.path())? == GroupValidity::Damaged {
                return Err(io::Error::other(format!(
                    "empty or damaged staged AOT group at {}",
                    stage.path().display()
                ))
                .into());
            }
            match renameat_with(
                &tmp,
                stage.path().file_name().unwrap(),
                &shard,
                key,
                RenameFlags::NOREPLACE,
            ) {
                Ok(()) => {
                    // Disarm cleanup before the old staging name can be reused.
                    let _ = stage.keep();
                    sync_destination(l1, &shard)?;
                    tmp.sync_all()?;
                }
                Err(rustix::io::Errno::EXIST) => {
                    // A publisher outside this lock won. Trust only its own
                    // verified contents, never our verification of the loser.
                    if damaged_group(&shard)?.is_some() {
                        return Err(io::Error::other(format!(
                            "damaged AOT group at {} after publication collision; retry resolution",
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

fn sync_destination(l1: &Path, shard: &File) -> io::Result<()> {
    // A different key can have created either ancestor concurrently.
    shard.sync_all()?;
    local_directory(l1, &["groups"])?.sync_all()?;
    File::open(l1)?.sync_all()
}

fn quarantine(l1: &Path, key: &str, shard: &File, path: &Path, checked: &File) -> io::Result<()> {
    let tmp = local_directory(l1, &[".tmp"])?;
    let quarantine = tempfile::Builder::new()
        .prefix("damaged-")
        .rand_bytes(24)
        .permissions(Permissions::from_mode(0o700))
        .tempdir_in(l1.join(".tmp"))?;
    let target = File::open(quarantine.path())?;
    with_gc_exclusion(l1, |pins| {
        if pins.group_pinned(key) {
            return Err(io::Error::other(format!(
                "damaged AOT group {} is pinned; retry after all users release it",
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
                "AOT group changed at {}",
                path.display()
            )));
        }
        renameat_with(shard, key, &target, key, RenameFlags::NOREPLACE)?;
        Ok(())
    })?;
    let _ = quarantine.keep();
    target.sync_all()?;
    tmp.sync_all()?;
    sync_destination(l1, shard)
}

fn sync_group(path: &Path, parent: &File, staging: bool) -> io::Result<(File, bool)> {
    let dir = open_member(parent, path, OFlags::DIRECTORY)?;
    let empty = sync_tree(&dir, path, staging, 0)?;
    Ok((dir, empty))
}

// Each path comes from the group key, tempfile or one directory entry. Resolve
// just its basename against the inspected parent. NO_XDEV also rejects bind
// mounts and works on OverlayFS where a regular file can report a different dev.
fn open_member(parent: &File, path: &Path, flags: OFlags) -> io::Result<File> {
    Ok(openat2(
        parent,
        path.file_name().unwrap(),
        OFlags::RDONLY | OFlags::CLOEXEC | OFlags::NOFOLLOW | flags,
        Mode::empty(),
        ResolveFlags::NO_XDEV,
    )?
    .into())
}

// Count only regular files as payload. An empty directory skeleton after
// damage is equivalent to an empty group, even several levels down.
fn sync_tree(dir: &File, path: &Path, staging: bool, depth: usize) -> io::Result<bool> {
    // Bound recursion and live directory descriptors for malformed trees.
    if depth > 32 {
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
        let stat = statat(dir, name, AtFlags::SYMLINK_NOFOLLOW)?;
        match FileType::from_raw_mode(stat.st_mode) {
            FileType::Directory => {
                let child = open_member(dir, &path, OFlags::DIRECTORY)?;
                empty &= sync_tree(&child, &path, staging, depth + 1)?;
            }
            FileType::RegularFile => {
                let file = open_member(dir, &path, OFlags::NONBLOCK)?;
                let meta = file.metadata()?;
                if !meta.is_file() || (staging && meta.nlink() != 1) {
                    return Err(io::Error::other(format!(
                        "expected a regular AOT group file (private when staging) at {}",
                        path.display()
                    )));
                }
                file.sync_all()?;
                empty = false;
            }
            _ => {
                return Err(io::Error::other(format!(
                    "unexpected AOT group entry at {}",
                    path.display()
                )))
            }
        }
    }
    dir.sync_all()?;
    Ok(empty)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reject_foreign_mount_before_descending() -> io::Result<()> {
        // Exercise the actual mount boundary without needing mount privileges.
        let root = File::open("/")?;
        let procfs = Path::new("/proc");
        if root.metadata()?.dev() != procfs.metadata()?.dev() {
            let error = open_member(&root, procfs, OFlags::DIRECTORY).unwrap_err();
            assert_eq!(error.raw_os_error(), Some(libc::EXDEV));
        }
        Ok(())
    }
}
