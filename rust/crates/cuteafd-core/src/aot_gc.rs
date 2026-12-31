//! Explicit L1 maintenance. Count logical regular-file bytes of published
//! groups only. No policy for entries, blobs, staging, quarantine or L2.
//! Like publication, requires a trusted host-owned root and cooperating writers.
use crate::aot_lock::{
    acquire, check_local, private_file, retry_interrupted, validate_key, Locked,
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
}

#[derive(PartialEq, Eq)]
struct Group {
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

fn measure(dir: &File, key: &str) -> io::Result<Group> {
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
                .ok_or_else(|| io::Error::other(format!("group size overflow at {key}")))?;
            newest.set(newest.get().max(file.modified()?));
            Ok(())
        },
        &mut |child, _| {
            newest.set(newest.get().max(child.metadata()?.modified()?));
            Ok(())
        },
    )?;
    Ok(Group {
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

// Quarantine can win between listing a shard and opening one of its groups.
fn published(shard: &File, key: &str) -> io::Result<Option<File>> {
    match directory(shard, key) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        result => result.map(Some),
    }
}

/// Supply a canonical local L1 path without symlinks or parent components.
/// Oldest first, ties by key. The cap is best effort (young, active and busy
/// groups count toward it). A concurrent publication can await the next pass.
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
    // Serialize collectors without blocking unrelated publishers or launches.
    let groups = match directory(&root, "groups") {
        Err(e) if e.kind() == io::ErrorKind::NotFound => None,
        Err(e) => return Err(e),
        Ok(dir) => {
            retry_interrupted(|| dir.try_lock().map_err(io::Error::from))?;
            Some(Locked(dir))
        }
    };
    // Reap historical launches even when the cache is already under cap.
    // Do not create a missing pin directory just for housekeeping.
    if mode == GcMode::Apply {
        if let Some(dir) = pin_directory(&root, false)? {
            inspect_pins(Some(dir), true, |_| Ok(()))?;
        }
    }
    let Some(groups) = groups else {
        return Ok(report);
    };
    let mut inventory = Vec::new();
    for prefix in names(&groups.0)? {
        if prefix.len() != 2
            || !prefix
                .bytes()
                .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        {
            return Err(io::Error::other(format!(
                "invalid AOT shard groups/{prefix}"
            )));
        }
        let shard = directory(&groups.0, &prefix)?;
        for key in names(&shard)? {
            validate_key(&key)
                .map_err(|e| io::Error::new(e.kind(), format!("groups/{prefix}/{key}: {e}")))?;
            if !key.starts_with(&prefix) {
                return Err(io::Error::other(format!(
                    "misplaced AOT group groups/{prefix}/{key}"
                )));
            }
            let Some(dir) = published(&shard, &key)? else {
                continue;
            };
            let group = measure(&dir, &key)?;
            report.scanned_bytes = report
                .scanned_bytes
                .checked_add(group.bytes)
                .ok_or_else(|| io::Error::other("L1 size overflow"))?;
            inventory.push(group);
        }
    }
    inventory.sort_unstable_by(|a, b| (a.newest, &a.key).cmp(&(b.newest, &b.key)));
    for group in inventory {
        if report.scanned_bytes - report.selected_bytes <= cap {
            break;
        }
        if group.bytes == 0 {
            continue;
        }
        match consider(&root, &groups.0, &group, mode).map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("{} group {}: {e}", l1.display(), group.key),
            )
        })? {
            Outcome::Selected => {
                report.selected_bytes += group.bytes;
                report.selected_groups.push(group.key);
            }
            Outcome::Busy => report.busy_groups += 1,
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

fn consider(root: &File, groups: &File, group: &Group, mode: GcMode) -> io::Result<Outcome> {
    let key = &group.key;
    let prefix = &key[..2];
    // Publication always creates this permanent lock. Missing is ambiguous.
    let locks = directory(&directory(&directory(root, "locks")?, "group")?, prefix)?;
    let writer = private_file(&locks, &format!("{key}.lock"), false)?;
    match retry_interrupted(|| writer.try_lock().map_err(io::Error::from)) {
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
            return Ok(Outcome::Busy);
        }
        result => result?,
    }
    let _writer = Locked(writer);
    let shard = directory(groups, prefix)?;
    let Some(checked) = published(&shard, key)? else {
        return Ok(Outcome::Skipped);
    };
    if measure(&checked, key)? != *group {
        return Ok(Outcome::Skipped);
    }

    let mut outcome = Outcome::Skipped;
    let mut detached = None;
    inspect_pins(
        pin_directory(root, mode == GcMode::Apply)?,
        mode == GcMode::Apply,
        |pins| {
            if !pins.may_evict(Candidate::Group(key), group.newest) {
                return Ok(());
            }
            if mode == GcMode::Apply {
                let tmp = directory(root, ".tmp")?;
                let current = directory(&shard, key)?.metadata()?;
                if (current.dev(), current.ino()) != (group.device, group.inode) {
                    return Err(io::Error::other("AOT group changed before detach"));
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
            if (meta.dev(), meta.ino()) != (group.device, group.inode) {
                return Err(io::Error::other("detached AOT group changed"));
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
    use crate::aot_publish::{resolve_group, GroupValidity};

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
            consider(&root, &groups, &old, GcMode::Apply)?,
            Outcome::Skipped
        ));
        publish()?;
        assert!(matches!(
            consider(&root, &groups, &old, GcMode::Apply)?,
            Outcome::Skipped
        ));
        assert!(path.exists());
        Ok(())
    }
}
