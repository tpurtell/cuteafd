//! Explicit L1 maintenance. Count logical regular-file bytes of published
//! groups and entries together. No policy for blobs, staging, quarantine or L2.
//! Like publication, requires a trusted host-owned root and cooperating writers.
use crate::aot_lock::{
    acquire, check_local, private_file, retry_interrupted, validate_key, CompileKind, Locked,
};
use crate::aot_pin::{inspect_pins, Candidate};
use crate::aot_publish::{open_member, remove_stage_dir, walk_tree};
use rustix::fs::{
    mkdirat, openat2, renameat_with, unlinkat, AtFlags, Dir, Mode, OFlags, RenameFlags,
    ResolveFlags, CWD,
};
use std::cell::Cell;
use std::fs::File;
use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Component, Path};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

pub const DEFAULT_CAP_BYTES: u64 = 20 * 1024 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GcMode {
    DryRun,
    Apply,
}

#[derive(Default, Debug, serde::Serialize)]
pub struct Report {
    pub scanned_bytes: u64,
    pub selected_bytes: u64,
    pub selected_groups: Vec<String>,
    pub busy_groups: usize,
    pub selected_entries: Vec<String>,
    pub busy_entries: usize,
}

#[derive(PartialEq, Eq)]
struct Snapshot {
    key: String,
    device: u64,
    inode: u64,
    bytes: u64,
    newest: SystemTime,
}

fn directory(parent: &File, name: &str) -> io::Result<File> {
    open_member(parent, Path::new(name), OFlags::DIRECTORY)
}

fn names(dir: &File) -> io::Result<Vec<String>> {
    let mut names = Vec::new();
    for entry in Dir::read_from(dir)? {
        let entry = entry?;
        let name = entry.file_name().to_str().map_err(io::Error::other)?;
        if !matches!(name, "." | "..") {
            names.push(name.to_owned());
        }
    }
    Ok(names)
}

fn measure(dir: &File, key: &str) -> io::Result<Snapshot> {
    let meta = dir.metadata()?;
    let newest = Cell::new(meta.modified()?);
    let mut bytes = 0u64;
    walk_tree(
        dir,
        Path::new(key),
        0,
        &mut |path, _, file| {
            if file.nlink() != 1 {
                return Err(io::Error::other(format!(
                    "shared AOT payload at {}",
                    path.display()
                )));
            }
            bytes = bytes
                .checked_add(file.len())
                .ok_or_else(|| io::Error::other(format!("tree size overflow at {key}")))?;
            newest.set(newest.get().max(file.modified()?));
            Ok(())
        },
        &mut |child, _| {
            newest.set(newest.get().max(child.metadata()?.modified()?));
            Ok(())
        },
    )?;
    Ok(Snapshot {
        key: key.to_owned(),
        device: meta.dev(),
        inode: meta.ino(),
        bytes,
        newest: newest.get(),
    })
}

fn pin_directory(root: &File, create: bool) -> io::Result<Option<Locked>> {
    if create {
        match mkdirat(root, "pins", Mode::RWXU) {
            Ok(()) | Err(rustix::io::Errno::EXIST) => (),
            Err(e) => return Err(e.into()),
        }
    }
    let dir = match directory(root, "pins") {
        Err(e) if !create && e.kind() == io::ErrorKind::NotFound => return Ok(None),
        result => result?,
    };
    acquire(&dir, "pins", Duration::from_secs(2))?;
    Ok(Some(Locked(dir)))
}

// Allocate relative to the validated .tmp descriptor. Neither a previous
// crash nor PID reuse can cause us to adopt an existing directory.
fn detach(tmp: &File, shard: &File, key: &str) -> io::Result<(String, File)> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    loop {
        let name = format!(
            "gc-{key}-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        );
        match mkdirat(tmp, name.as_str(), Mode::RWXU) {
            Ok(()) => (),
            Err(rustix::io::Errno::EXIST) => continue,
            Err(e) => return Err(e.into()),
        }
        let parent = directory(tmp, &name)?;
        if let Err(e) = renameat_with(shard, key, &parent, key, RenameFlags::NOREPLACE) {
            let _ = unlinkat(tmp, name.as_str(), AtFlags::REMOVEDIR);
            return Err(e.into());
        }
        return Ok((name, parent));
    }
}

// Quarantine can win between listing a shard and opening one of its trees.
fn published(shard: &File, key: &str) -> io::Result<Option<File>> {
    match directory(shard, key) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        result => result.map(Some),
    }
}

/// Supply a canonical local L1 path without symlinks or parent components.
/// Oldest first, ties by key. The cap is best effort (young, active and busy
/// trees count toward it). A concurrent publication can await the next pass.
/// Errors can follow successful evictions. Never call while holding a pin mutex.
pub fn collect(l1: &Path, cap: u64, mode: GcMode) -> io::Result<Report> {
    if l1.components().any(|c| c == Component::ParentDir) {
        return Err(io::Error::other(format!(
            "ambiguous L1 path {}",
            l1.display()
        )));
    }
    let root = File::from(
        openat2(
            CWD,
            l1,
            OFlags::RDONLY | OFlags::DIRECTORY | OFlags::CLOEXEC,
            Mode::empty(),
            ResolveFlags::NO_SYMLINKS,
        )
        .map_err(|e| io::Error::other(format!("{}: {e}", l1.display())))?,
    );
    check_local(l1, &root)?;
    let mut report = Report::default();
    // Keep both directory locks through cleanup. A namespace that appears
    // after this snapshot will be inventoried by the next collector.
    let mut namespaces = Vec::new();
    for kind in [CompileKind::Group, CompileKind::Identity] {
        let dir = match directory(&root, kind.namespace()) {
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            result => result?,
        };
        retry_interrupted(|| dir.try_lock().map_err(io::Error::from))?;
        namespaces.push((kind, Locked(dir)));
    }
    // Reap historical launches even when the cache is already under cap.
    // Do not create a missing pin directory just for housekeeping.
    if mode == GcMode::Apply {
        if let Some(dir) = pin_directory(&root, false)? {
            inspect_pins(Some(dir), true, |_| Ok(()))?;
        }
    }
    let mut inventory = Vec::new();
    for &(kind, ref locked) in &namespaces {
        let namespace = kind.namespace();
        let parent = &locked.0;
        for prefix in names(parent)? {
            if prefix.len() != 2
                || !prefix
                    .bytes()
                    .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            {
                return Err(io::Error::other(format!(
                    "invalid AOT shard {namespace}/{prefix}"
                )));
            }
            let shard = directory(parent, &prefix)?;
            for key in names(&shard)? {
                validate_key(&key).map_err(|e| {
                    io::Error::new(e.kind(), format!("{namespace}/{prefix}/{key}: {e}"))
                })?;
                if !key.starts_with(&prefix) {
                    return Err(io::Error::other(format!(
                        "misplaced AOT tree {namespace}/{prefix}/{key}"
                    )));
                }
                let Some(dir) = published(&shard, &key)? else {
                    continue;
                };
                let tree = measure(&dir, &key)?;
                report.scanned_bytes = report
                    .scanned_bytes
                    .checked_add(tree.bytes)
                    .ok_or_else(|| io::Error::other("L1 size overflow"))?;
                inventory.push((kind, parent, tree));
            }
        }
    }
    // Stable sort breaks identical age/key ties in namespace order (group first).
    inventory.sort_by(|(_, _, a), (_, _, b)| (a.newest, &a.key).cmp(&(b.newest, &b.key)));
    for (kind, dir, tree) in inventory {
        if report.scanned_bytes - report.selected_bytes <= cap {
            break;
        }
        if tree.bytes == 0 {
            continue;
        }
        let outcome = consider(&root, dir, kind, &tree, mode).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("{}/{}/{}: {e}", l1.display(), kind.namespace(), tree.key),
            )
        })?;
        let (selected, busy) = match kind {
            CompileKind::Group => (&mut report.selected_groups, &mut report.busy_groups),
            CompileKind::Identity => (&mut report.selected_entries, &mut report.busy_entries),
        };
        match outcome {
            Outcome::Selected => {
                report.selected_bytes += tree.bytes;
                selected.push(tree.key);
            }
            Outcome::Busy => *busy += 1,
            Outcome::Skipped => (),
        }
    }
    Ok(report)
}

enum Outcome {
    Selected,
    Busy,
    Skipped,
}

fn consider(
    root: &File,
    dir: &File,
    kind: CompileKind,
    tree: &Snapshot,
    mode: GcMode,
) -> io::Result<Outcome> {
    let key = &tree.key;
    let prefix = &key[..2];
    // Publication always creates this permanent lock. Missing is ambiguous.
    let locks = directory(
        &directory(&directory(root, "locks")?, kind.lock_dir())?,
        prefix,
    )?;
    let writer = private_file(&locks, &format!("{key}.lock"), false)?;
    match retry_interrupted(|| writer.try_lock().map_err(io::Error::from)) {
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
            return Ok(Outcome::Busy);
        }
        result => result?,
    }
    let _writer = Locked(writer);
    let shard = directory(dir, prefix)?;
    let Some(checked) = published(&shard, key)? else {
        return Ok(Outcome::Skipped);
    };
    if measure(&checked, key)? != *tree {
        return Ok(Outcome::Skipped);
    }

    let mut outcome = Outcome::Skipped;
    let mut detached = None;
    inspect_pins(
        pin_directory(root, mode == GcMode::Apply)?,
        mode == GcMode::Apply,
        |pins| {
            let candidate = match kind {
                CompileKind::Group => Candidate::Group(key),
                CompileKind::Identity => Candidate::Entry(key),
            };
            if !pins.may_evict(candidate, tree.newest) {
                return Ok(());
            }
            if mode == GcMode::Apply {
                let tmp = directory(root, ".tmp")?;
                let current = directory(&shard, key)?.metadata()?;
                if (current.dev(), current.ino()) != (tree.device, tree.inode) {
                    return Err(io::Error::other("AOT tree changed before detach"));
                }
                let (name, parent) = detach(&tmp, &shard, key)?;
                detached = Some((tmp, name, parent));
            }
            outcome = Outcome::Selected;
            Ok(())
        },
    )?;
    if let Some((tmp, name, parent)) = detached {
        // Leave the pin mutex before syncing and removing the private tree.
        let cleanup = || -> io::Result<()> {
            let meta = directory(&parent, key)?.metadata()?;
            if (meta.dev(), meta.ino()) != (tree.device, tree.inode) {
                return Err(io::Error::other("detached AOT tree changed"));
            }
            shard.sync_all()?;
            parent.sync_all()?;
            tmp.sync_all()?;
            remove_stage_dir(&parent, Path::new(key), 0)?;
            unlinkat(&tmp, name.as_str(), AtFlags::REMOVEDIR)?;
            Ok(())
        };
        cleanup().map_err(|e| io::Error::new(e.kind(), format!(".tmp/{name}/{key}: {e}")))?;
    }
    Ok(outcome)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_pin::pin_launch;
    use crate::aot_publish::{resolve_group, resolve_tree, GroupValidity};

    #[test]
    fn shared_cap_with_independent_same_key_locks_and_pins() -> io::Result<()> {
        let temp = tempfile::tempdir()?;
        let root = temp.path();
        let key = "b".repeat(64);
        // Use the production publisher for both namespaces and their permanent locks.
        let publish = |candidate, hours: u64| {
            let path = resolve_tree(
                root,
                candidate,
                |stage| std::fs::write(stage.join("payload"), b"complete"),
                |_| Ok(GroupValidity::Valid),
            )?;
            let old = SystemTime::now() - Duration::from_secs(hours * 3600);
            File::open(path.join("payload"))?.set_modified(old)?;
            File::open(&path)?.set_modified(old)?;
            Ok::<_, io::Error>(path)
        };
        let entry = publish(Candidate::Entry(&key), 72)?;
        let group = publish(Candidate::Group(&key), 48)?;
        let preview = || collect(root, 8, GcMode::DryRun);
        let report = preview()?;
        assert_eq!(report.scanned_bytes, 16);
        assert_eq!(report.selected_entries, [key.as_str()]);
        assert!(report.selected_groups.is_empty());

        let entries = File::open(root.join("entries"))?;
        entries.lock()?;
        assert_eq!(preview().unwrap_err().kind(), io::ErrorKind::WouldBlock);
        entries.unlock()?;

        let writer = File::open(root.join(format!("locks/identity/bb/{key}.lock")))?;
        writer.lock()?;
        let busy = preview()?;
        assert_eq!((busy.busy_entries, busy.busy_groups), (1, 0));
        assert_eq!(busy.selected_groups, [key.as_str()]);
        writer.unlock()?;

        let pin = pin_launch(root, "entry", &[], &[&key], || Ok::<_, io::Error>(()))?;
        assert_eq!(preview()?.selected_groups, [key.as_str()]);
        drop(pin);
        let pin = pin_launch(root, "group", &[&key], &[], || Ok::<_, io::Error>(()))?;
        let applied = collect(root, 0, GcMode::Apply)?;
        assert_eq!(applied.selected_entries, [key.as_str()]);
        assert_eq!(applied.selected_bytes, 8);
        assert!(!entry.exists() && group.exists());
        drop(pin);

        // Re-publish a newer entry. The older group must now go first.
        let entry = publish(Candidate::Entry(&key), 36)?;
        let report = collect(root, 8, GcMode::Apply)?;
        assert_eq!(report.selected_groups, [key.as_str()]);
        assert!(entry.exists() && !group.exists());
        std::fs::remove_file(root.join(format!("locks/identity/bb/{key}.lock")))?;
        assert!(collect(root, 0, GcMode::Apply).is_err());
        assert!(entry.exists());
        Ok(())
    }

    #[test]
    fn skips_a_quarantined_or_replaced_inventory_item() -> io::Result<()> {
        let temp = tempfile::tempdir()?;
        let root = File::open(temp.path())?;
        let key = "a".repeat(64);
        let publish = || {
            resolve_group(
                temp.path(),
                &key,
                |stage| std::fs::write(stage.join("library.so"), b"complete"),
                |_| Ok(GroupValidity::Valid),
            )
        };
        let path = publish()?;
        let groups = directory(&root, "groups")?;
        let old = measure(&File::open(&path)?, &key)?;
        std::fs::rename(&path, temp.path().join(".tmp/quarantined"))?;
        assert!(matches!(
            consider(&root, &groups, CompileKind::Group, &old, GcMode::Apply)?,
            Outcome::Skipped
        ));
        publish()?;
        assert!(matches!(
            consider(&root, &groups, CompileKind::Group, &old, GcMode::Apply)?,
            Outcome::Skipped
        ));
        assert!(path.exists());
        Ok(())
    }
}
