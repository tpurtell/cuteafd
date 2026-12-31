//! Local publication of immutable linked AOT groups (DSOs and slice manifest).

use crate::aot_lock::{local_directory, resolve_miss, CompileKind};
use rustix::fs::{renameat_with, RenameFlags};
use std::fs::{self, File, Permissions};
use std::io;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::{Path, PathBuf};

/// Resolve a preliminary group miss under the per-key lock. The existing L1
/// root is host-owned and trusted. The compiler must finish all writes and
/// leave only regular files directly inside the supplied private directory.
/// The read-only verifier must check the complete group, including source
/// checks and Stage B metadata, both on a hit and before publication.
/// An invalid existing group is an error, never replaced in place.
///
/// A sync error after rename can leave a complete group visible. A retry
/// revalidates it and syncs the destination hierarchy before returning.
pub fn resolve_group<E: From<io::Error>>(
    l1: &Path,
    key: &str,
    compile: impl FnOnce(&Path) -> Result<(), E>,
    verify: impl Fn(&Path) -> Result<(), E>,
) -> Result<PathBuf, E> {
    // resolve_miss validates key before either callback slices it.
    let destination = || l1.join("groups").join(&key[..2]).join(key);
    let accept_existing = |shard: &File| -> Result<PathBuf, E> {
        let path = destination();
        sync_group(&path, shard)?;
        verify(&path)?;
        sync_destination(l1, shard)?;
        Ok(path)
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
            accept_existing(&shard).map(Some)
        },
        || {
            let tmp = local_directory(l1, &[".tmp"])?;
            let shard = local_directory(l1, &["groups", &key[..2]])?;
            let stage = tempfile::Builder::new()
                .prefix(&format!("{}-", std::process::id()))
                .rand_bytes(24)
                .permissions(Permissions::from_mode(0o700))
                .tempdir_in(l1.join(".tmp"))?;
            compile(stage.path())?;
            sync_group(stage.path(), &tmp)?;
            verify(stage.path())?;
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
                    return accept_existing(&shard);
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

fn sync_group(path: &Path, parent: &File) -> io::Result<()> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.is_dir() || meta.dev() != parent.metadata()?.dev() {
        return Err(io::Error::other("expected an AOT group directory on L1"));
    }
    let mut empty = true;
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let meta = entry.metadata()?;
        if !meta.is_file() || meta.nlink() != 1 {
            return Err(io::Error::other("expected private regular AOT group files"));
        }
        empty = false;
        File::open(entry.path())?.sync_all()?;
    }
    if empty {
        return Err(io::Error::other("empty AOT group"));
    }
    File::open(path)?.sync_all()
}
